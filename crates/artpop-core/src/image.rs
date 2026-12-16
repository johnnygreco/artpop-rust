//! Row-major f64 images and weighted stellar histograms.

use crate::error::{Error, ErrorCode, Result};
use crate::mem;
use crate::spatial::Coordinates;
use serde::{Deserialize, Serialize};

/// `data[y * width + x]`; FITS `NAXIS1 = width`, `NAXIS2 = height`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f64>,
}

impl Image {
    /// Spread a point over adjacent pixel centers. Return the signal inside
    /// and outside the image separately, preserving clipping at the edge.
    pub fn add_linear_point(&mut self, x: f64, y: f64, weight: f64) -> (f64, f64) {
        let (u, v) = (x.floor(), y.floor());
        let (dx, dy) = (x - u, y - v);
        let (mut inside, mut outside) = (0., 0.);
        for (ix, wx) in [(u, 1. - dx), (u + 1., dx)] {
            for (iy, wy) in [(v, 1. - dy), (v + 1., dy)] {
                let amount = weight * wx * wy;
                if ix >= 0. && iy >= 0. && ix < self.width as f64 && iy < self.height as f64 {
                    self.data[iy as usize * self.width + ix as usize] += amount;
                    inside += amount;
                } else {
                    outside += amount;
                }
            }
        }
        (inside, outside)
    }

    pub fn zeros(width: usize, height: usize) -> Image {
        Image { width, height, data: mem::zeroed_f64(width * height) }
    }

    pub fn new(width: usize, height: usize, data: Vec<f64>) -> Result<Image> {
        if width == 0 || height == 0 {
            return Err(Error::invalid("/shape", "Image dimensions must be positive."));
        }
        if data.len() != width * height {
            return Err(Error::new(ErrorCode::ShapeMismatch, "Image data length does not match width*height.")
                .with_details(serde_json::json!({ "width": width, "height": height, "values": data.len() })));
        }
        Ok(Image { width, height, data })
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.width + x]
    }

    pub fn sum(&self) -> f64 {
        // Pairwise summation keeps large-image totals accurate.
        pairwise_sum(&self.data)
    }

    pub fn min_max(&self) -> (f64, f64) {
        self.data.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)))
    }
}

/// Pairwise summation (leaves of at most 128 sequential additions, split at
/// the midpoint). Halves above [`PAIRWISE_PAR_MIN`] elements are summed on
/// separate threads; the addition tree, and therefore every bit of the
/// result, is identical to the sequential evaluation.
pub fn pairwise_sum(v: &[f64]) -> f64 {
    if v.len() <= 128 {
        let mut s = 0.0;
        for x in v {
            s += x;
        }
        s
    } else {
        let m = v.len() / 2;
        if v.len() >= PAIRWISE_PAR_MIN {
            let (a, b) = rayon::join(|| pairwise_sum(&v[..m]), || pairwise_sum(&v[m..]));
            a + b
        } else {
            pairwise_sum(&v[..m]) + pairwise_sum(&v[m..])
        }
    }
}

/// Smallest slice length whose two halves are summed concurrently.
pub const PAIRWISE_PAR_MIN: usize = 1 << 17;

/// Raw pointer that may be shared across threads; callers guarantee that
/// concurrent writes never alias (disjoint index windows).
struct SyncPtr<T>(*mut T);

unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// # Safety
    /// `i` must be in bounds and no other thread may write index `i`.
    #[inline]
    unsafe fn write(&self, i: usize, v: T) {
        unsafe { self.0.add(i).write(v) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InvalidPolicy {
    Error,
    Drop,
}

/// Linear sampling preserves the centroid of interior points by mixing the
/// four adjacent pixel phases. It can slightly broaden a sampled PSF.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointSampling {
    #[default]
    Nearest,
    Linear,
}

impl PointSampling {
    pub fn depositor(self, convention: Coordinates, w: usize, h: usize) -> Result<Depositor> {
        if self == Self::Linear && convention != Coordinates::PixelCentersV1 {
            return Err(Error::invalid("/render/point_sampling", "Linear deposition requires pixel-centers-v1."));
        }
        let mut d = Depositor::new(convention, w, h)?;
        d.sampling = self;
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deposit(
        self,
        convention: Coordinates,
        w: usize,
        h: usize,
        xs: &[f64],
        ys: &[f64],
        weights: Option<&[f64]>,
        selection: Option<&[bool]>,
        invalid: InvalidPolicy,
    ) -> Result<(Image, DepositStats)> {
        let mut d = self.depositor(convention, w, h)?;
        d.push_chunk(xs, ys, weights, selection, invalid)?;
        Ok(d.finish())
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct DepositStats {
    pub generated: u64,
    pub selected: u64,
    pub invalid: u64,
    pub outside: u64,
    pub deposited: u64,
    pub selected_signal: f64,
    pub deposited_signal: f64,
    pub outside_signal: f64,
    pub convention: &'static str,
    pub reduction: &'static str,
}

/// Pixel binning rule with per-image constants precomputed.
#[derive(Clone, Copy)]
struct Binner {
    #[cfg_attr(not(test), allow(dead_code))]
    convention: Coordinates,
    width: usize,
    height: usize,
    w_f: f64,
    h_f: f64,
    xmax: f64,
    ymax: f64,
    normx: f64,
    normy: f64,
}

impl Binner {
    fn new(convention: Coordinates, width: usize, height: usize) -> Binner {
        let (w_f, h_f) = (width as f64, height as f64);
        let (xmax, ymax) = (w_f - 1.0, h_f - 1.0);
        // fast-histogram: normx = nx / (xmax - xmin) with xmin = 0.
        Binner { convention, width, height, w_f, h_f, xmax, ymax, normx: w_f / (xmax - 0.0), normy: h_f / (ymax - 0.0) }
    }

    /// Pixel cell of a coordinate (None = outside); the oracle for tests.
    #[cfg(test)]
    fn cell(&self, x: f64, y: f64) -> Option<usize> {
        match self.convention {
            Coordinates::PixelCentersV1 => self.cell_centers(x, y),
            Coordinates::ArtPop012 => self.cell_legacy(x, y),
        }
    }

    #[inline(always)]
    fn xy_centers(&self, x: f64, y: f64) -> Option<(usize, usize)> {
        if x >= -0.5 && y >= -0.5 && x < self.w_f - 0.5 && y < self.h_f - 0.5 {
            // x + 0.5 is in [0, W): truncation equals floor (no libm call).
            let ix = (x + 0.5) as usize;
            let iy = (y + 0.5) as usize;
            (ix < self.width && iy < self.height).then_some((ix, iy))
        } else {
            None
        }
    }

    #[inline(always)]
    fn xy_legacy(&self, x: f64, y: f64) -> Option<(usize, usize)> {
        // ix = (int)((x - xmin) * normx), with the final-bin clamp.
        if x >= 0.0 && x < self.xmax && y >= 0.0 && y < self.ymax {
            let mut ix = ((x - 0.0) * self.normx) as usize;
            let mut iy = ((y - 0.0) * self.normy) as usize;
            if ix == self.width {
                ix -= 1;
            }
            if iy == self.height {
                iy -= 1;
            }
            Some((ix, iy))
        } else {
            None
        }
    }

    #[inline(always)]
    fn cell_centers(&self, x: f64, y: f64) -> Option<usize> {
        self.xy_centers(x, y).map(|(ix, iy)| iy * self.width + ix)
    }

    #[inline(always)]
    fn cell_legacy(&self, x: f64, y: f64) -> Option<usize> {
        self.xy_legacy(x, y).map(|(ix, iy)| iy * self.width + ix)
    }
}

/// The pixel `(ix, iy)` a point at `(x, y)` is deposited into by [`deposit`] (`None` when it is not deposited).
/// Anything that looks up per-pixel data for a star (e.g. dust maps) must use this rule so the two agree.
pub fn pixel_cell(convention: Coordinates, width: usize, height: usize, x: f64, y: f64) -> Option<(usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let b = Binner::new(convention, width, height);
    match convention {
        Coordinates::PixelCentersV1 => b.xy_centers(x, y),
        Coordinates::ArtPop012 => b.xy_legacy(x, y),
    }
}

/// Classify one block of stars into packed `(tile << 16) | local_idx` in `cells`
/// while simultaneously accumulating per-tile star counts in `tile_counts`.
/// Eliminates both the separate counting pass and any division by `tile_len`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn classify_tiled_block(
    bin_xy: impl Fn(f64, f64) -> Option<(usize, usize)>,
    width: usize,
    tile_row_shift: u32,
    tile_row_mask: usize,
    start: usize,
    chunk: &mut [std::mem::MaybeUninit<u32>],
    tile_counts: &mut [u32],
    xs: &[f64],
    ys: &[f64],
    weights: Option<&[f64]>,
    selection: Option<&[bool]>,
) -> Partial {
    let n = chunk.len();
    let (xs, ys) = (&xs[start..start + n], &ys[start..start + n]);
    let ws = weights.map(|w| &w[start..start + n]);
    let sel = selection.map(|s| &s[start..start + n]);
    let mut p = Partial::default();
    for k in 0..n {
        if let Some(s) = sel
            && !s[k]
        {
            chunk[k].write(NONE);
            continue;
        }
        let (x, y) = (xs[k], ys[k]);
        let w = match ws {
            Some(w) => w[k],
            None => 1.0,
        };
        p.selected += 1;
        if !x.is_finite() || !y.is_finite() || !w.is_finite() {
            p.invalid += 1;
            p.first_invalid.get_or_insert(start + k);
            chunk[k].write(INVALID);
            continue;
        }
        p.selected_signal += w;
        match bin_xy(x, y) {
            Some((ix, iy)) => {
                let t = iy >> tile_row_shift;
                let local = (iy & tile_row_mask) * width + ix;
                chunk[k].write(((t as u32) << 16) | (local as u32));
                tile_counts[t] += 1;
                p.deposited += 1;
                p.deposited_signal += w;
            }
            None => {
                chunk[k].write(NONE);
                p.outside += 1;
                p.outside_signal += w;
            }
        }
    }
    p
}

/// Classify one block of stars into `cells` (NONE = skipped or outside,
/// INVALID = non-finite). Monomorphized per binning rule; all inputs are
/// re-sliced to the block so the inner loop has no bounds checks.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn classify_block(
    bin: impl Fn(f64, f64) -> Option<usize>,
    start: usize,
    chunk: &mut [std::mem::MaybeUninit<u32>],
    xs: &[f64],
    ys: &[f64],
    weights: Option<&[f64]>,
    selection: Option<&[bool]>,
) -> Partial {
    let n = chunk.len();
    let (xs, ys) = (&xs[start..start + n], &ys[start..start + n]);
    let ws = weights.map(|w| &w[start..start + n]);
    let sel = selection.map(|s| &s[start..start + n]);
    let mut p = Partial::default();
    for k in 0..n {
        if let Some(s) = sel
            && !s[k]
        {
            chunk[k].write(NONE);
            continue;
        }
        let (x, y) = (xs[k], ys[k]);
        let w = match ws {
            Some(w) => w[k],
            None => 1.0,
        };
        p.selected += 1;
        if !x.is_finite() || !y.is_finite() || !w.is_finite() {
            p.invalid += 1;
            p.first_invalid.get_or_insert(start + k);
            chunk[k].write(INVALID);
            continue;
        }
        p.selected_signal += w;
        match bin(x, y) {
            Some(idx) => {
                chunk[k].write(idx as u32);
                p.deposited += 1;
                p.deposited_signal += w;
            }
            None => {
                chunk[k].write(NONE);
                p.outside += 1;
                p.outside_signal += w;
            }
        }
    }
    p
}

#[cfg(test)]
fn cell(convention: Coordinates, width: usize, height: usize, x: f64, y: f64) -> Option<usize> {
    Binner::new(convention, width, height).cell(x, y)
}

const NONE: u32 = u32::MAX;
const INVALID: u32 = u32::MAX - 1;

#[derive(Default)]
struct Partial {
    selected: u64,
    invalid: u64,
    outside: u64,
    deposited: u64,
    selected_signal: f64,
    deposited_signal: f64,
    outside_signal: f64,
    first_invalid: Option<usize>,
}

/// Streaming / wave-chunked star depositor that accumulates arbitrary numbers
/// of chunks into a row-major `f64` image with O(1) scratch memory (~7 MiB per
/// wave) and output bitwise identical to a serial loop over all stars in order.
pub struct Depositor {
    sampling: PointSampling,
    convention: Coordinates,
    binner: Binner,
    img: Image,
    stats: DepositStats,
    /// Power-of-two number of image rows per cache-sized tile (when `width <= 65536`),
    /// so tile index = `iy >> tile_row_shift` and local pixel index fits in `u16`.
    tile_rows: usize,
    tile_row_shift: u32,
    tile_row_mask: usize,
    tile_len: usize,
    tiles: usize,
    use_u16: bool,
    // Reusable L3-resident wave buffers (allocated lazily on first large wave).
    cells: Vec<u32>,
    sorted_u16: Vec<u16>,
    sorted_u32: Vec<u32>,
    sorted_w: Vec<f64>,
}

/// Stars processed per wave inside [`Depositor`]; 2M stars keeps `cells` (8 MiB)
/// and `sorted_u16` (4 MiB) = 12 MiB compact while avoiding excessive passes over
/// the image buffer on multi-million-star runs.
const WAVE_STARS: usize = 1 << 21; // 2,097,152 stars (32 * 65,536)
const CLASSIFY_BLOCK: usize = 1 << 16;

/// Compute largest power of two `<= x` (for `x >= 1`).
#[inline]
fn prev_pow2(x: usize) -> usize {
    1usize << (usize::BITS - 1 - x.leading_zeros())
}

impl Depositor {
    pub fn new(convention: Coordinates, width: usize, height: usize) -> Result<Depositor> {
        if width == 0 || height == 0 {
            return Err(Error::invalid("/shape", "Image dimensions must be positive."));
        }
        if convention == Coordinates::ArtPop012 && (width < 2 || height < 2) {
            return Err(Error::invalid("/geometry", "The artpop-0.1.2 histogram convention needs width > 1 and height > 1."));
        }
        if (width * height) as u64 >= INVALID as u64 {
            return Err(Error::new(ErrorCode::ResourceLimit, "Image is too large for 32-bit pixel indices."));
        }
        let mut img = Image::zeros(width, height);
        mem::prefault(&mut img.data);
        // Pick power-of-two `tile_rows` so `tile_rows * width <= 65_536` and
        // `tiles <= 65_534`, enabling packed `(tile << 16) | local_idx` with
        // zero divisions and a single fused classify+count pass.
        let candidate_rows = prev_pow2((32_768 / width.max(1)).max(1));
        let candidate_tiles = height.div_ceil(candidate_rows);
        let use_u16 = width <= 65_536 && candidate_rows * width <= 65_536 && candidate_tiles <= 65_534;
        let tile_rows = if use_u16 { candidate_rows } else { (32_768 / width).max(1) };
        let tile_row_shift = tile_rows.trailing_zeros();
        let tile_row_mask = tile_rows - 1;
        let tile_len = tile_rows * width;
        let tiles = height.div_ceil(tile_rows);
        let stats = DepositStats { convention: convention.name(), reduction: "tiled-stable-input-order-v1", ..Default::default() };
        Ok(Depositor {
            sampling: PointSampling::Nearest,
            convention,
            binner: Binner::new(convention, width, height),
            img,
            stats,
            tile_rows,
            tile_row_shift,
            tile_row_mask,
            tile_len,
            tiles,
            use_u16,
            cells: Vec::new(),
            sorted_u16: Vec::new(),
            sorted_u32: Vec::new(),
            sorted_w: Vec::new(),
        })
    }

    /// Accumulate a chunk of stars in input order.
    pub fn push_chunk(&mut self, xs: &[f64], ys: &[f64], weights: Option<&[f64]>, selection: Option<&[bool]>, invalid: InvalidPolicy) -> Result<()> {
        let n = xs.len();
        if ys.len() != n || weights.is_some_and(|w| w.len() != n) || selection.is_some_and(|s| s.len() != n) {
            return Err(Error::new(ErrorCode::ShapeMismatch, "x, y, weights, and selection must have equal lengths."));
        }
        if n == 0 {
            return Ok(());
        }
        if self.sampling == PointSampling::Linear {
            self.stats.reduction = "bilinear-input-order-v1";
            for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
                self.stats.generated += 1;
                if selection.is_some_and(|v| !v[i]) {
                    continue;
                }
                self.stats.selected += 1;
                let weight = weights.map_or(1., |v| v[i]);
                if !x.is_finite() || !y.is_finite() || !weight.is_finite() {
                    self.stats.invalid += 1;
                    if invalid == InvalidPolicy::Error {
                        return Err(Error::nonfinite("/positions", "Non-finite position or weight."));
                    }
                    continue;
                }
                self.stats.selected_signal += weight;
                if self.binner.xy_centers(x, y).is_none() {
                    self.stats.outside += 1;
                    self.stats.outside_signal += weight;
                    continue;
                }
                self.stats.deposited += 1;
                let (kept, lost) = self.img.add_linear_point(x, y, weight);
                self.stats.deposited_signal += kept;
                self.stats.outside_signal += lost;
            }
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < n {
            let end = (offset + WAVE_STARS).min(n);
            self.push_wave(&xs[offset..end], &ys[offset..end], weights.map(|w| &w[offset..end]), selection.map(|s| &s[offset..end]), invalid)?;
            offset = end;
        }
        Ok(())
    }

    fn push_wave(&mut self, xs: &[f64], ys: &[f64], weights: Option<&[f64]>, selection: Option<&[bool]>, invalid: InvalidPolicy) -> Result<()> {
        use rayon::prelude::*;
        let n = xs.len();
        let global_base = self.stats.generated as usize;
        let binner = self.binner;
        let convention = self.convention;
        let width = self.img.width;
        let height = self.img.height;
        let tiles = self.tiles;
        let tile_len = self.tile_len;
        let blocks = n.div_ceil(CLASSIFY_BLOCK);
        // Fast fused path when packed `(tile << 16) | local` applies and the
        // image + wave is large enough to benefit from tiled parallel reduction.
        let tiled_packed = self.use_u16 && tiles > 1 && width * height >= (1 << 16) && n >= (1 << 16);

        if self.cells.capacity() < n {
            self.cells = mem::with_capacity(n);
        }
        // SAFETY: classify writes every slot in 0..n before any read.
        let raw_slice: &mut [std::mem::MaybeUninit<u32>] =
            unsafe { std::slice::from_raw_parts_mut(self.cells.as_mut_ptr() as *mut std::mem::MaybeUninit<u32>, n) };
        let mut counts = if tiled_packed { vec![0u32; blocks * tiles] } else { Vec::new() };
        let partials: Vec<Partial> = if tiled_packed {
            let shift = self.tile_row_shift;
            let mask = self.tile_row_mask;
            raw_slice
                .par_chunks_mut(CLASSIFY_BLOCK)
                .zip(counts.par_chunks_mut(tiles))
                .enumerate()
                .map(|(b, (chunk, cnt))| match convention {
                    Coordinates::PixelCentersV1 => {
                        classify_tiled_block(|x, y| binner.xy_centers(x, y), width, shift, mask, b * CLASSIFY_BLOCK, chunk, cnt, xs, ys, weights, selection)
                    }
                    Coordinates::ArtPop012 => {
                        classify_tiled_block(|x, y| binner.xy_legacy(x, y), width, shift, mask, b * CLASSIFY_BLOCK, chunk, cnt, xs, ys, weights, selection)
                    }
                })
                .collect()
        } else {
            raw_slice
                .par_chunks_mut(CLASSIFY_BLOCK)
                .enumerate()
                .map(|(b, chunk)| match convention {
                    Coordinates::PixelCentersV1 => classify_block(|x, y| binner.cell_centers(x, y), b * CLASSIFY_BLOCK, chunk, xs, ys, weights, selection),
                    Coordinates::ArtPop012 => classify_block(|x, y| binner.cell_legacy(x, y), b * CLASSIFY_BLOCK, chunk, xs, ys, weights, selection),
                })
                .collect()
        };
        // SAFETY: every element in 0..n was initialized above.
        unsafe { self.cells.set_len(n) };

        let mut wave_deposited = 0u64;
        let mut first_invalid = None;
        for p in &partials {
            self.stats.selected += p.selected;
            self.stats.invalid += p.invalid;
            self.stats.outside += p.outside;
            self.stats.deposited += p.deposited;
            wave_deposited += p.deposited;
            self.stats.selected_signal += p.selected_signal;
            self.stats.deposited_signal += p.deposited_signal;
            self.stats.outside_signal += p.outside_signal;
            first_invalid = first_invalid.or(p.first_invalid);
        }
        self.stats.generated += n as u64;
        if let (Some(i), InvalidPolicy::Error) = (first_invalid, invalid) {
            let row = global_base + i;
            return Err(Error::nonfinite("/catalog", format!("Row {row} has a non-finite coordinate or weight."))
                .with_details(serde_json::json!({ "row": row, "alternatives": ["invalid: drop"] })));
        }
        if wave_deposited == 0 {
            return Ok(());
        }

        if tiled_packed {
            let mut starts = vec![0usize; tiles + 1];
            let mut offsets = vec![0usize; blocks * tiles];
            for t in 0..tiles {
                let mut o = starts[t];
                for b in 0..blocks {
                    offsets[b * tiles + t] = o;
                    o += counts[b * tiles + t] as usize;
                }
                starts[t + 1] = o;
            }
            let total = starts[tiles];
            if self.sorted_u16.capacity() < total {
                self.sorted_u16 = mem::with_capacity(total);
            }
            unsafe { self.sorted_u16.set_len(total) };
            if weights.is_some() {
                if self.sorted_w.capacity() < total {
                    self.sorted_w = mem::with_capacity(total);
                }
                unsafe { self.sorted_w.set_len(total) };
            }
            let sc = SyncPtr(self.sorted_u16.as_mut_ptr());
            let sw = weights.map(|_| SyncPtr(self.sorted_w.as_mut_ptr()));
            self.cells.par_chunks(CLASSIFY_BLOCK).enumerate().for_each(|(b, chunk)| {
                let mut fill: Vec<usize> = offsets[b * tiles..(b + 1) * tiles].to_vec();
                let w_block = weights.map(|w| &w[b * CLASSIFY_BLOCK..b * CLASSIFY_BLOCK + chunk.len()]);
                match (&sw, w_block) {
                    (Some(p), Some(wb)) => {
                        for (k, &c) in chunk.iter().enumerate() {
                            if c < INVALID {
                                let t = (c >> 16) as usize;
                                let pos = fill[t];
                                fill[t] = pos + 1;
                                unsafe {
                                    sc.write(pos, c as u16);
                                    p.write(pos, wb[k]);
                                }
                            }
                        }
                    }
                    _ => {
                        for &c in chunk {
                            if c < INVALID {
                                let t = (c >> 16) as usize;
                                let pos = fill[t];
                                fill[t] = pos + 1;
                                unsafe { sc.write(pos, c as u16) };
                            }
                        }
                    }
                }
            });
            let sorted_u16 = &self.sorted_u16;
            let sorted_w = &self.sorted_w;
            self.img.data.par_chunks_mut(tile_len).enumerate().for_each(|(t, tile)| {
                let range = starts[t]..starts[t + 1];
                if range.is_empty() {
                    return;
                }
                if weights.is_some() {
                    for (&c, &wv) in sorted_u16[range.clone()].iter().zip(&sorted_w[range]) {
                        tile[c as usize] += wv;
                    }
                } else {
                    for &c in &sorted_u16[range] {
                        tile[c as usize] += 1.0;
                    }
                }
            });
            return Ok(());
        }

        // Small wave, tiny image, or ultra-wide (>65536 px) image fallback.
        if wave_deposited < (1 << 18) || width * height < (1 << 18) || tiles <= 1 {
            match weights {
                Some(w) => {
                    for (&c, &wv) in self.cells.iter().zip(w.iter()) {
                        if c < INVALID {
                            self.img.data[c as usize] += wv;
                        }
                    }
                }
                None => {
                    for &c in &self.cells {
                        if c < INVALID {
                            self.img.data[c as usize] += 1.0;
                        }
                    }
                }
            }
            return Ok(());
        }
        let mut counts = vec![0u32; blocks * tiles];
        counts.par_chunks_mut(tiles).zip(self.cells.par_chunks(CLASSIFY_BLOCK)).for_each(|(cnt, chunk)| {
            for &c in chunk {
                if c < INVALID {
                    cnt[c as usize / tile_len] += 1;
                }
            }
        });
        let mut starts = vec![0usize; tiles + 1];
        let mut offsets = vec![0usize; blocks * tiles];
        for t in 0..tiles {
            let mut o = starts[t];
            for b in 0..blocks {
                offsets[b * tiles + t] = o;
                o += counts[b * tiles + t] as usize;
            }
            starts[t + 1] = o;
        }
        let total = starts[tiles];
        if self.sorted_u32.capacity() < total {
            self.sorted_u32 = mem::with_capacity(total);
        }
        unsafe { self.sorted_u32.set_len(total) };
        if weights.is_some() {
            if self.sorted_w.capacity() < total {
                self.sorted_w = mem::with_capacity(total);
            }
            unsafe { self.sorted_w.set_len(total) };
        }
        let sc = SyncPtr(self.sorted_u32.as_mut_ptr());
        let sw = weights.map(|_| SyncPtr(self.sorted_w.as_mut_ptr()));
        self.cells.par_chunks(CLASSIFY_BLOCK).enumerate().for_each(|(b, chunk)| {
            let mut fill: Vec<usize> = offsets[b * tiles..(b + 1) * tiles].to_vec();
            let w_block = weights.map(|w| &w[b * CLASSIFY_BLOCK..b * CLASSIFY_BLOCK + chunk.len()]);
            for (k, &c) in chunk.iter().enumerate() {
                if c < INVALID {
                    let t = c as usize / tile_len;
                    let pos = fill[t];
                    fill[t] = pos + 1;
                    unsafe {
                        sc.write(pos, c - (t * tile_len) as u32);
                        if let (Some(p), Some(wb)) = (&sw, w_block) {
                            p.write(pos, wb[k]);
                        }
                    }
                }
            }
        });
        let sorted_u32 = &self.sorted_u32;
        let sorted_w = &self.sorted_w;
        self.img.data.par_chunks_mut(tile_len).enumerate().for_each(|(t, tile)| {
            let range = starts[t]..starts[t + 1];
            if weights.is_some() {
                for (&c, &wv) in sorted_u32[range.clone()].iter().zip(&sorted_w[range]) {
                    tile[c as usize] += wv;
                }
            } else {
                for &c in &sorted_u32[range] {
                    tile[c as usize] += 1.0;
                }
            }
        });
        let _ = self.tile_rows;
        Ok(())
    }

    pub fn finish(self) -> (Image, DepositStats) {
        (self.img, self.stats)
    }

    /// Fused zero-allocation uniform RNG -> tiled histogram deposit: generates
    /// `(x, y)` from ChaCha8 in registers and classifies straight into packed
    /// `(tile << 16) | local_idx` without ever materializing `x` or `y` arrays.
    /// Produces output bitwise identical to `sample_uniform` + `deposit`.
    #[allow(clippy::too_many_arguments)]
    pub fn deposit_uniform_stream(
        convention: Coordinates,
        width: usize,
        height: usize,
        gen_coords: Coordinates,
        gen_width: usize,
        gen_height: usize,
        count: usize,
        seed: crate::rng::Seed,
        stage: &str,
        keys: &[&str],
    ) -> Result<(Image, DepositStats)> {
        use rayon::prelude::*;
        let mut dep = Depositor::new(convention, width, height)?;
        if count == 0 {
            return Ok(dep.finish());
        }
        if !dep.use_u16 || dep.tiles <= 1 || width * height < (1 << 16) || count < (1 << 16) {
            let pos = crate::spatial::sample_uniform(count, (gen_width, gen_height), gen_coords, crate::spatial::Draws { seed, stage, keys });
            dep.push_chunk(&pos.x, &pos.y, None, None, InvalidPolicy::Error)?;
            return Ok(dep.finish());
        }
        let (x0, x1) = gen_coords.frame(gen_width);
        let (y0, y1) = gen_coords.frame(gen_height);
        let binner = dep.binner;
        let shift = dep.tile_row_shift;
        let mask = dep.tile_row_mask;
        let tiles = dep.tiles;
        let tile_len = dep.tile_len;
        let n_blocks = count.div_ceil(CLASSIFY_BLOCK);
        const WAVE_BLOCKS: usize = 32; // 2M stars per wave -> 12 MiB scratch total
        let mut b0 = 0usize;
        while b0 < n_blocks {
            let b1 = (b0 + WAVE_BLOCKS).min(n_blocks);
            let blocks_in_wave = b1 - b0;
            let wave_n = (b1 * CLASSIFY_BLOCK).min(count) - b0 * CLASSIFY_BLOCK;
            if dep.cells.capacity() < wave_n {
                dep.cells = mem::with_capacity(wave_n);
            }
            let raw_slice: &mut [std::mem::MaybeUninit<u32>] =
                unsafe { std::slice::from_raw_parts_mut(dep.cells.as_mut_ptr() as *mut std::mem::MaybeUninit<u32>, wave_n) };
            let mut counts = vec![0u32; blocks_in_wave * tiles];
            let partials: Vec<Partial> = raw_slice
                .par_chunks_mut(CLASSIFY_BLOCK)
                .zip(counts.par_chunks_mut(tiles))
                .enumerate()
                .map(|(k, (chunk, cnt))| {
                    let bi = b0 + k;
                    let block = format!("block{bi}");
                    let mut all: Vec<&str> = Vec::with_capacity(keys.len() + 1);
                    all.extend_from_slice(keys);
                    all.push(&block);
                    let mut st = seed.stream(stage, &all);
                    let mut p = Partial::default();
                    let len = chunk.len();
                    p.selected = len as u64;
                    p.selected_signal = len as f64;
                    match convention {
                        Coordinates::PixelCentersV1 => {
                            for slot in chunk.iter_mut() {
                                let x = st.uniform_range(x0, x1);
                                let y = st.uniform_range(y0, y1);
                                if let Some((ix, iy)) = binner.xy_centers(x, y) {
                                    let t = iy >> shift;
                                    let local = (iy & mask) * width + ix;
                                    slot.write(((t as u32) << 16) | (local as u32));
                                    cnt[t] += 1;
                                    p.deposited += 1;
                                } else {
                                    slot.write(NONE);
                                    p.outside += 1;
                                }
                            }
                        }
                        Coordinates::ArtPop012 => {
                            for slot in chunk.iter_mut() {
                                let x = st.uniform_range(x0, x1);
                                let y = st.uniform_range(y0, y1);
                                if let Some((ix, iy)) = binner.xy_legacy(x, y) {
                                    let t = iy >> shift;
                                    let local = (iy & mask) * width + ix;
                                    slot.write(((t as u32) << 16) | (local as u32));
                                    cnt[t] += 1;
                                    p.deposited += 1;
                                } else {
                                    slot.write(NONE);
                                    p.outside += 1;
                                }
                            }
                        }
                    }
                    p.deposited_signal = p.deposited as f64;
                    p.outside_signal = p.outside as f64;
                    p
                })
                .collect();
            unsafe { dep.cells.set_len(wave_n) };
            for p in &partials {
                dep.stats.selected += p.selected;
                dep.stats.outside += p.outside;
                dep.stats.deposited += p.deposited;
                dep.stats.selected_signal += p.selected_signal;
                dep.stats.deposited_signal += p.deposited_signal;
                dep.stats.outside_signal += p.outside_signal;
            }
            dep.stats.generated += wave_n as u64;
            let mut starts = vec![0usize; tiles + 1];
            let mut offsets = vec![0usize; blocks_in_wave * tiles];
            for t in 0..tiles {
                let mut o = starts[t];
                for b in 0..blocks_in_wave {
                    offsets[b * tiles + t] = o;
                    o += counts[b * tiles + t] as usize;
                }
                starts[t + 1] = o;
            }
            let total = starts[tiles];
            if total > 0 {
                if dep.sorted_u16.capacity() < total {
                    dep.sorted_u16 = mem::with_capacity(total);
                }
                unsafe { dep.sorted_u16.set_len(total) };
                let sc = SyncPtr(dep.sorted_u16.as_mut_ptr());
                dep.cells.par_chunks(CLASSIFY_BLOCK).enumerate().for_each(|(b, chunk)| {
                    let mut fill: Vec<usize> = offsets[b * tiles..(b + 1) * tiles].to_vec();
                    for &c in chunk {
                        if c < INVALID {
                            let t = (c >> 16) as usize;
                            let pos = fill[t];
                            fill[t] = pos + 1;
                            unsafe { sc.write(pos, c as u16) };
                        }
                    }
                });
                let sorted_u16 = &dep.sorted_u16;
                dep.img.data.par_chunks_mut(tile_len).enumerate().for_each(|(t, tile)| {
                    let range = starts[t]..starts[t + 1];
                    for &c in &sorted_u16[range] {
                        tile[c as usize] += 1.0;
                    }
                });
            }
            b0 = b1;
        }
        Ok(dep.finish())
    }
}

/// Accumulate weights into pixels.
///
/// `pixel-centers-v1`: accept `[-0.5, W-0.5) x [-0.5, H-0.5)`, pixel index
/// `floor(x + 0.5)`. `artpop-0.1.2`: fast-histogram arithmetic with range
/// `[0, W-1)`, `ix = (int)(x * (W / (W-1)))`, final-bin clamp; the result is
/// the transposed histogram, i.e. also `[H, W]` row-major.
///
/// Every pixel adds its stars in input order starting from zero, so the image
/// is bitwise identical to a serial loop. Large inputs are processed in
/// L3-cache-sized waves using a stable `u16` tile-bucketed counting sort.
#[allow(clippy::too_many_arguments)]
pub fn deposit(
    convention: Coordinates,
    width: usize,
    height: usize,
    xs: &[f64],
    ys: &[f64],
    weights: Option<&[f64]>,
    selection: Option<&[bool]>,
    invalid: InvalidPolicy,
) -> Result<(Image, DepositStats)> {
    let mut dep = Depositor::new(convention, width, height)?;
    dep.push_chunk(xs, ys, weights, selection, invalid)?;
    Ok(dep.finish())
}

/// Overlap of a `model` image centered at `center` (pixel indices) within a
/// destination image: returns `(dst_x0, dst_y0, src_x0, src_y0, nx, ny)`.
pub fn overlap(dst: (usize, usize), src: (usize, usize), center: (i64, i64)) -> Option<(usize, usize, usize, usize, usize, usize)> {
    let x0 = center.0 - (src.0 as i64) / 2;
    let y0 = center.1 - (src.1 as i64) / 2;
    let dx0 = x0.max(0);
    let dy0 = y0.max(0);
    let dx1 = (x0 + src.0 as i64).min(dst.0 as i64);
    let dy1 = (y0 + src.1 as i64).min(dst.1 as i64);
    if dx1 <= dx0 || dy1 <= dy0 {
        return None;
    }
    Some((dx0 as usize, dy0 as usize, (dx0 - x0) as usize, (dy0 - y0) as usize, (dx1 - dx0) as usize, (dy1 - dy0) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_cell_matches_deposit() {
        for conv in [Coordinates::PixelCentersV1, Coordinates::ArtPop012] {
            for i in 0..400 {
                let (x, y) = (-0.7 + i as f64 * 0.0153, 0.37 + (i % 7) as f64 * 0.61);
                let (img, st) = deposit(conv, 5, 5, &[x], &[y], None, None, InvalidPolicy::Error).unwrap();
                match pixel_cell(conv, 5, 5, x, y) {
                    Some((ix, iy)) => assert_eq!(img.get(ix, iy), 1.0, "{conv:?} ({x}, {y})"),
                    None => assert_eq!(st.deposited, 0, "{conv:?} ({x}, {y})"),
                }
            }
        }
    }

    #[test]
    fn legacy_edges_match_fast_histogram_probe() {
        // docs/evidence/probes.json histogram_edges (5x5, y = 1).
        let cases = [(-0.01, None), (0.0, Some(0)), (0.79, Some(0)), (0.8, Some(1)), (1.0, Some(1)), (3.99, Some(4)), (4.0, None), (4.99, None), (5.0, None)];
        for (x, want) in cases {
            let (img, st) = deposit(Coordinates::ArtPop012, 5, 5, &[x], &[1.0], None, None, InvalidPolicy::Error).unwrap();
            match want {
                Some(ix) => assert_eq!(img.get(ix, 1), 1.0, "x={x}"),
                None => assert_eq!(st.deposited, 0, "x={x}"),
            }
        }
    }

    #[test]
    fn pixel_centers_accept_final_column_and_reject_edges() {
        let xs = [4.0, 4.49, 4.5, -0.5, -0.51, 2.0];
        let ys = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0];
        let (img, st) = deposit(Coordinates::PixelCentersV1, 5, 4, &xs, &ys, None, None, InvalidPolicy::Error).unwrap();
        assert_eq!(img.get(4, 0), 2.0);
        assert_eq!(img.get(0, 0), 1.0);
        assert_eq!(img.get(2, 3), 1.0);
        assert_eq!(st.outside, 2);
        assert_eq!(st.deposited, 4);
    }

    #[test]
    fn linear_deposition_tracks_phase_and_clips_at_edges() {
        for x in [0., 1.51, 2.49, 2.51] {
            let (img, stats) = PointSampling::Linear.deposit(Coordinates::PixelCentersV1, 5, 5, &[x], &[1.3], None, None, InvalidPolicy::Error).unwrap();
            let moment = |f: fn(usize) -> usize| img.data.iter().enumerate().map(|(i, v)| *v * f(i) as f64).sum::<f64>();
            assert!((moment(|i| i % 5) - x).abs() < 1e-12 && (moment(|i| i / 5) - 1.3).abs() < 1e-12);
            assert!((stats.deposited_signal - 1.).abs() < 1e-12);
        }
        let (_, s) = PointSampling::Linear.deposit(Coordinates::PixelCentersV1, 3, 3, &[-0.2], &[2.], None, None, InvalidPolicy::Error).unwrap();
        assert!((s.deposited_signal - 0.8).abs() < 1e-12);
    }

    #[test]
    fn tiled_parallel_deposit_is_bitwise_serial() {
        let (w, h) = (701, 503);
        let mut st = crate::rng::Seed(11).stream("t", &[]);
        let n = 600_000;
        let xs: Vec<f64> = (0..n).map(|_| st.uniform_range(-3.0, w as f64 + 2.0)).collect();
        let ys: Vec<f64> = (0..n).map(|_| st.uniform_range(-3.0, h as f64 + 2.0)).collect();
        let ws: Vec<f64> = (0..n).map(|_| 10f64.powf(st.uniform_range(-3.0, 3.0))).collect();
        for conv in [Coordinates::PixelCentersV1, Coordinates::ArtPop012] {
            let (img, stats) = deposit(conv, w, h, &xs, &ys, Some(&ws), None, InvalidPolicy::Error).unwrap();
            assert_eq!(stats.reduction, "tiled-stable-input-order-v1");
            let mut serial = vec![0.0; w * h];
            for i in 0..n {
                if let Some(c) = cell(conv, w, h, xs[i], ys[i]) {
                    serial[c] += ws[i];
                }
            }
            assert!(img.data.iter().zip(&serial).all(|(a, b)| a.to_bits() == b.to_bits()), "{conv:?}");
        }
    }

    #[test]
    fn parallel_pairwise_sum_is_bitwise_sequential() {
        fn sequential(v: &[f64]) -> f64 {
            if v.len() <= 128 {
                v.iter().fold(0.0, |s, x| s + x)
            } else {
                let m = v.len() / 2;
                sequential(&v[..m]) + sequential(&v[m..])
            }
        }
        let mut st = crate::rng::Seed(2).stream("sum", &[]);
        let v: Vec<f64> = (0..(3 << 17) + 777).map(|_| 10f64.powf(st.uniform_range(-8.0, 8.0))).collect();
        assert_eq!(pairwise_sum(&v).to_bits(), sequential(&v).to_bits());
    }

    #[test]
    fn invalid_rows_are_counted_or_rejected() {
        let xs = [1.0, f64::NAN];
        let ys = [1.0, 1.0];
        assert!(deposit(Coordinates::PixelCentersV1, 3, 3, &xs, &ys, None, None, InvalidPolicy::Error).is_err());
        let (img, st) = deposit(Coordinates::PixelCentersV1, 3, 3, &xs, &ys, None, None, InvalidPolicy::Drop).unwrap();
        assert_eq!((st.invalid, st.deposited, img.sum()), (1, 1, 1.0));
    }
}
