//! Display products: percentile-clipped PNG previews, RGB composites, and
//! SVG diagnostic plots. These never replace the f64 science data.

use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::image::Image;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Stretch {
    Linear,
    Sqrt,
    Log,
    Asinh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Colormap {
    Gray,
    GrayR,
    Viridis,
    Magma,
    Inferno,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// Row y = 0 at the bottom (Matplotlib `origin='lower'`, ArtPop default).
    Lower,
    Upper,
}

/// numpy `nanpercentile` with linear interpolation, computed in O(N) via introselect.
pub fn nanpercentile(values: &[f64], q: f64) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    Some(select_percentile(&mut v, q))
}

/// Compute two percentiles `(q_lo, q_hi)` (`q_lo <= q_hi`) in O(N) using a
/// single filtered buffer and `select_nth_unstable_by` (no full sort).
fn nanpercentiles_pair(values: &[f64], q_lo: f64, q_hi: f64) -> Option<(f64, f64)> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    let n = v.len();
    let p_hi = q_hi / 100.0 * (n - 1) as f64;
    let hi_lo = p_hi.floor() as usize;
    let hi_hi = p_hi.ceil() as usize;
    let (_, hi_a, hi_right) = v.select_nth_unstable_by(hi_lo, f64::total_cmp);
    let hi_a = *hi_a;
    let hi_val = if hi_hi == hi_lo {
        hi_a
    } else {
        let hi_b = hi_right.iter().copied().min_by(f64::total_cmp).unwrap_or(hi_a);
        hi_a + (hi_b - hi_a) * (p_hi - hi_lo as f64)
    };
    // Every element in `v[..=hi_lo]` is `<= hi_a`; `q_lo <= q_hi` so the lower
    // percentile indices lie inside `0..=hi_lo`.
    let p_lo = q_lo / 100.0 * (n - 1) as f64;
    let lo_lo = p_lo.floor() as usize;
    let lo_hi = p_lo.ceil() as usize;
    let prefix = &mut v[..=hi_lo];
    let (_, lo_a, lo_right) = prefix.select_nth_unstable_by(lo_lo, f64::total_cmp);
    let lo_a = *lo_a;
    let lo_val = if lo_hi == lo_lo {
        lo_a
    } else {
        let lo_b = lo_right.iter().copied().min_by(f64::total_cmp).unwrap_or(hi_a);
        lo_a + (lo_b - lo_a) * (p_lo - lo_lo as f64)
    };
    Some((lo_val, hi_val))
}

fn select_percentile(v: &mut [f64], q: f64) -> f64 {
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let (_, a, right) = v.select_nth_unstable_by(lo, f64::total_cmp);
    let a = *a;
    if hi == lo {
        a
    } else {
        let b = right.iter().copied().min_by(f64::total_cmp).unwrap_or(a);
        a + (b - a) * (pos - lo as f64)
    }
}

fn stretch(t: f64, s: Stretch) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match s {
        Stretch::Linear => t,
        Stretch::Sqrt => t.sqrt(),
        Stretch::Log => (1.0 + 1000.0 * t).ln() / 1001f64.ln(),
        Stretch::Asinh => (10.0 * t).asinh() / 10f64.asinh(),
    }
}

/// Polynomial fits of the perceptual colormaps (Matt Zucker, CC0).
#[allow(clippy::excessive_precision)]
fn colormap(t: f64, c: Colormap) -> [u8; 3] {
    let poly = |k: [[f64; 3]; 7]| -> [u8; 3] {
        let mut out = [0u8; 3];
        for ch in 0..3 {
            let mut v = k[6][ch];
            for i in (0..6).rev() {
                v = v * t + k[i][ch];
            }
            out[ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        out
    };
    match c {
        Colormap::Gray => {
            let g = (t * 255.0).round() as u8;
            [g, g, g]
        }
        Colormap::GrayR => {
            let g = ((1.0 - t) * 255.0).round() as u8;
            [g, g, g]
        }
        Colormap::Viridis => poly([
            [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
            [0.1050930431085774, 1.404613529898575, 1.384590162594685],
            [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
            [-4.634230498983486, -5.799100973351585, -19.33244095627987],
            [6.228269936347081, 14.17993336680509, 56.69055260068105],
            [4.776384997670288, -13.74514537774601, -65.35303263337234],
            [-5.435455855934631, 4.645852612178535, 26.3124352495832],
        ]),
        Colormap::Magma => poly([
            [-0.002136485053939582, -0.000749655052795221, -0.005386127855323933],
            [0.2516605407371642, 0.6775232436837668, 2.494026599312351],
            [8.353717279216625, -3.577719514958484, 0.3144679030132573],
            [-27.66873308576866, 14.26473078096533, -13.64921318813922],
            [52.17613981234068, -27.94360607168351, 12.94416944238394],
            [-50.76852536473588, 29.04658282127291, 4.23415299384598],
            [18.65570506591883, -11.48977351997711, -5.601961508734096],
        ]),
        Colormap::Inferno => poly([
            [0.0002189403691192265, 0.001651004631001012, -0.01948089843709184],
            [0.1065134194856116, 0.5639564367884091, 3.932712388889277],
            [11.60249308247187, -3.972853965665698, -15.9423941062914],
            [-41.70399613139459, 17.43639888205313, 44.35414519872813],
            [77.162935699427, -33.40235894210092, -81.80730925738993],
            [-71.31942824499214, 32.62606426397723, 73.20951985803202],
            [25.13112622477341, -12.24266895238567, -23.07032500287172],
        ]),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisplayOptions {
    pub percentile_low: f64,
    pub percentile_high: f64,
    pub stretch: Stretch,
    pub colormap: Colormap,
    pub origin: Origin,
    /// Maximum output side; larger images are block-averaged.
    pub max_size: usize,
}

impl Default for DisplayOptions {
    fn default() -> Self {
        DisplayOptions { percentile_low: 0.1, percentile_high: 99.9, stretch: Stretch::Linear, colormap: Colormap::GrayR, origin: Origin::Lower, max_size: 1024 }
    }
}

/// Block-average to fit within `max_size` (non-finite values ignored).
fn downsample(img: &Image, max_size: usize) -> (std::borrow::Cow<'_, Image>, usize) {
    use rayon::prelude::*;
    let f = img.width.max(img.height).div_ceil(max_size.max(1)).max(1);
    if f == 1 {
        return (std::borrow::Cow::Borrowed(img), 1);
    }
    let (w, h) = (img.width.div_ceil(f), img.height.div_ceil(f));
    let mut out = Image::zeros(w, h);
    out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y0 = y * f;
        let y1 = (y0 + f).min(img.height);
        for (x, dst) in row.iter_mut().enumerate() {
            let x0 = x * f;
            let x1 = (x0 + f).min(img.width);
            let (mut s, mut n) = (0.0, 0);
            for yy in y0..y1 {
                let src = &img.data[yy * img.width + x0..yy * img.width + x1];
                for &v in src {
                    if v.is_finite() {
                        s += v;
                        n += 1;
                    }
                }
            }
            *dst = if n > 0 { s / n as f64 } else { f64::NAN };
        }
    });
    (std::borrow::Cow::Owned(out), f)
}

fn encode_png(width: usize, height: usize, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(width * height);
    {
        let mut enc = png::Encoder::new(&mut buf, width as u32, height as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut w = enc.write_header().map_err(|e| Error::new(ErrorCode::IoError, format!("PNG encoding failed: {e}")))?;
        w.write_image_data(rgb).map_err(|e| Error::new(ErrorCode::IoError, format!("PNG encoding failed: {e}")))?;
    }
    Ok(buf)
}

#[derive(Debug, Clone, Serialize)]
pub struct PreviewInfo {
    pub width: usize,
    pub height: usize,
    pub block_factor: usize,
    pub vmin: f64,
    pub vmax: f64,
}

pub fn render_png(img: &Image, opts: &DisplayOptions) -> Result<(Vec<u8>, PreviewInfo)> {
    render_png_affine(img.width, img.height, &img.data, 0.0, 1.0, opts)
}

pub fn render_png_slice(width: usize, height: usize, data: &[f64], opts: &DisplayOptions) -> Result<(Vec<u8>, PreviewInfo)> {
    render_png_affine(width, height, data, 0.0, 1.0, opts)
}

/// Render a PNG preview applying `(v + add) * mul` on the fly during
/// downsampling/coloring (zero full-plane clone for calibrated raw counts).
pub fn render_png_affine(width: usize, height: usize, data: &[f64], add: f64, mul: f64, opts: &DisplayOptions) -> Result<(Vec<u8>, PreviewInfo)> {
    use rayon::prelude::*;
    if !(0.0..=100.0).contains(&opts.percentile_low) || !(0.0..=100.0).contains(&opts.percentile_high) || opts.percentile_low >= opts.percentile_high {
        return Err(Error::invalid("/percentiles", "Percentiles must satisfy 0 <= low < high <= 100."));
    }
    let f = width.max(height).div_ceil(opts.max_size.max(1)).max(1);
    let (dw, dh, downsampled): (usize, usize, Option<Vec<f64>>) = if f == 1 {
        (width, height, None)
    } else {
        let (w, h) = (width.div_ceil(f), height.div_ceil(f));
        let mut out = artpop_core::mem::zeroed_f64(w * h);
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let y0 = y * f;
            let y1 = (y0 + f).min(height);
            for (x, dst) in row.iter_mut().enumerate() {
                let x0 = x * f;
                let x1 = (x0 + f).min(width);
                let (mut s, mut n) = (0.0, 0);
                for yy in y0..y1 {
                    let src = &data[yy * width + x0..yy * width + x1];
                    for &v in src {
                        if v.is_finite() {
                            s += (v + add) * mul;
                            n += 1;
                        }
                    }
                }
                *dst = if n > 0 { s / n as f64 } else { f64::NAN };
            }
        });
        (w, h, Some(out))
    };
    let (vmin, vmax) = if let Some(ref ds) = downsampled {
        nanpercentiles_pair(ds, opts.percentile_low, opts.percentile_high).unwrap_or((0.0, 1.0))
    } else {
        let (lo_raw, hi_raw) = nanpercentiles_pair(data, opts.percentile_low, opts.percentile_high).unwrap_or((0.0, 1.0));
        if mul >= 0.0 { ((lo_raw + add) * mul, (hi_raw + add) * mul) } else { ((hi_raw + add) * mul, (lo_raw + add) * mul) }
    };
    let inv_span = if vmax > vmin { 1.0 / (vmax - vmin) } else { 1.0 };
    let mut rgb = vec![0u8; dw * dh * 3];
    let src_slice = downsampled.as_deref().unwrap_or(data);
    let need_affine = downsampled.is_none() && (add != 0.0 || mul != 1.0);
    rgb.par_chunks_mut(dw * 3).enumerate().for_each(|(row, out_row)| {
        let y = match opts.origin {
            Origin::Lower => dh - 1 - row,
            Origin::Upper => row,
        };
        let src = &src_slice[y * dw..(y + 1) * dw];
        for (x, &raw_v) in src.iter().enumerate() {
            let v = if need_affine { (raw_v + add) * mul } else { raw_v };
            let c = if v.is_finite() { colormap(stretch((v - vmin) * inv_span, opts.stretch), opts.colormap) } else { [255, 0, 255] };
            let o = x * 3;
            out_row[o..o + 3].copy_from_slice(&c);
        }
    });
    Ok((encode_png(dw, dh, &rgb)?, PreviewInfo { width: dw, height: dh, block_factor: f, vmin, vmax }))
}

/// Optional automatic white-balance strategy for `render_rgb_advanced`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WhiteBalance {
    /// Balance R, G, B so the median flux inside a circular region (native pixel coords) is neutral.
    Region { x: f64, y: f64, radius: f64 },
    /// Balance R, G, B by matching each channel's `q`-th positive percentile (e.g. 99.0).
    Percentile { q: f64 },
}

/// Optional HDR/tone-mapping enhancements for `render_rgb_advanced`.
/// When all optional fields are `None`, output matches `render_rgb` identically.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RgbAdvancedOptions {
    pub white_balance: Option<WhiteBalance>,
    /// Soft highlight roll-off threshold in `(0, 1)` (e.g. `0.70`) for dense cluster cores.
    pub hdr_highlight_rolloff: Option<f64>,
    /// Separable Gaussian sigma (output pixels) for chroma-only smoothing (luminance stays sharp).
    pub chroma_sigma: Option<f64>,
    /// Color saturation multiplier (default `1.0`).
    pub saturation: Option<f64>,
    /// Smoothly desaturate shadows below this luminance in `(0, 1)` (e.g. `0.16`) for clean dark sky.
    pub neutral_shadows: Option<f64>,
    /// Smoothly desaturate saturated star peaks above this luminance in `(0, 1)` (e.g. `0.88`) toward white.
    pub desaturate_cores: Option<f64>,
}

/// Lupton-style RGB composite: per-channel scaling, then a shared asinh
/// stretch of the summed intensity.
pub fn render_rgb(planes: [&Image; 3], scales: [f64; 3], q: f64, stretch_value: f64, minimum: f64, origin: Origin, max_size: usize) -> Result<(Vec<u8>, PreviewInfo)> {
    render_rgb_advanced(planes, scales, q, stretch_value, minimum, origin, max_size, &RgbAdvancedOptions::default())
}

/// Extended Lupton/HDR RGB composite with optional region/percentile white balancing,
/// linear-flux area downsampling before stretch, chroma smoothing, highlight roll-off,
/// neutral shadows, and bright-core desaturation.
#[allow(clippy::too_many_arguments)]
pub fn render_rgb_advanced(
    planes: [&Image; 3],
    scales: [f64; 3],
    q: f64,
    stretch_value: f64,
    minimum: f64,
    origin: Origin,
    max_size: usize,
    adv: &RgbAdvancedOptions,
) -> Result<(Vec<u8>, PreviewInfo)> {
    use rayon::prelude::*;
    let (w, h) = (planes[0].width, planes[0].height);
    if planes.iter().any(|p| p.width != w || p.height != h) {
        return Err(Error::new(ErrorCode::ShapeMismatch, "RGB planes must have identical shapes."));
    }
    let (d0, f) = downsample(planes[0], max_size);
    let (d1, _) = downsample(planes[1], max_size);
    let (d2, _) = downsample(planes[2], max_size);
    let (dw, dh) = (d0.width, d0.height);

    // Validate advanced options strictly rather than silently clamping invalid values.
    if let Some(sig) = adv.chroma_sigma
        && (!sig.is_finite() || sig < 0.0)
    {
        return Err(Error::invalid("/chroma_sigma", "chroma_sigma must be finite and nonnegative."));
    }
    if let Some(sat) = adv.saturation
        && (!sat.is_finite() || sat < 0.0)
    {
        return Err(Error::invalid("/saturation", "saturation must be finite and nonnegative."));
    }
    if let Some(knee) = adv.hdr_highlight_rolloff
        && !(knee.is_finite() && 0.0 < knee && knee < 1.0)
    {
        return Err(Error::invalid("/hdr_highlight_rolloff", "hdr_highlight_rolloff must lie strictly inside (0, 1)."));
    }
    if let Some(sh) = adv.neutral_shadows
        && !(sh.is_finite() && 0.0 < sh && sh < 1.0)
    {
        return Err(Error::invalid("/neutral_shadows", "neutral_shadows must lie strictly inside (0, 1)."));
    }
    if let Some(dt) = adv.desaturate_cores
        && !(dt.is_finite() && 0.0 < dt && dt < 1.0)
    {
        return Err(Error::invalid("/desaturate_cores", "desaturate_cores must lie strictly inside (0, 1)."));
    }

    // Optional automatic white balancing (multiplies caller-supplied `scales`).
    let mut eff_scales = scales;
    let mut wb_applied = true;
    if let Some(wb) = &adv.white_balance {
        let ds = [d0.as_ref(), d1.as_ref(), d2.as_ref()];
        let mut meds = [0.0f64; 3];
        match *wb {
            WhiteBalance::Region { x, y, radius } => {
                if !(radius > 0.0) || !x.is_finite() || !y.is_finite() || !radius.is_finite() {
                    return Err(Error::invalid("/white_balance", "Region white_balance requires finite x, y and positive radius."));
                }
                let cx = x / f as f64;
                let cy = y / f as f64;
                let r2 = (radius / f as f64).max(1.0).powi(2);
                let x0 = (cx - r2.sqrt()).floor().max(0.0) as usize;
                let x1 = ((cx + r2.sqrt()).ceil() as usize + 1).min(dw);
                let y0 = (cy - r2.sqrt()).floor().max(0.0) as usize;
                let y1 = ((cy + r2.sqrt()).ceil() as usize + 1).min(dh);
                for ch in 0..3 {
                    let mut vals = Vec::new();
                    for yy in y0..y1 {
                        let dy = yy as f64 - cy;
                        for xx in x0..x1 {
                            let dx = xx as f64 - cx;
                            if dx * dx + dy * dy <= r2 {
                                let v = ds[ch].get(xx, yy) - minimum;
                                if v.is_finite() {
                                    vals.push(v);
                                }
                            }
                        }
                    }
                    let med = nanpercentile(&vals, 50.0).unwrap_or(0.0);
                    meds[ch] = if med > 0.0 { med } else { vals.iter().copied().filter(|v| *v > 0.0).sum::<f64>() / vals.len().max(1) as f64 };
                }
            }
            WhiteBalance::Percentile { q: pq } => {
                if !(0.0 < pq && pq <= 100.0) {
                    return Err(Error::invalid("/white_balance/q", "Percentile white_balance q must be in (0, 100]."));
                }
                for ch in 0..3 {
                    let pos: Vec<f64> = ds[ch].data.iter().map(|v| v - minimum).filter(|v| v.is_finite() && *v > 0.0).collect();
                    meds[ch] = nanpercentile(&pos, pq).unwrap_or(0.0);
                }
            }
        }
        if meds.iter().all(|&m| m > 0.0 && m.is_finite()) {
            let mean = (meds[0] + meds[1] + meds[2]) / 3.0;
            for ch in 0..3 {
                eff_scales[ch] *= mean / meds[ch];
            }
        } else {
            wb_applied = false;
        }
    }

    let simple_mode = adv.hdr_highlight_rolloff.is_none()
        && adv.chroma_sigma.is_none()
        && adv.saturation.is_none()
        && adv.neutral_shadows.is_none()
        && adv.desaturate_cores.is_none();

    let mut rgb = vec![0u8; dw * dh * 3];
    let q_over_s = q / stretch_value;
    let inv_q = 1.0 / q;

    if simple_mode {
        rgb.par_chunks_mut(dw * 3).enumerate().for_each(|(row, out_row)| {
            let y = if origin == Origin::Lower { dh - 1 - row } else { row };
            let r0 = &d0.data[y * dw..(y + 1) * dw];
            let r1 = &d1.data[y * dw..(y + 1) * dw];
            let r2 = &d2.data[y * dw..(y + 1) * dw];
            for x in 0..dw {
                let v0 = (r0[x] * eff_scales[0] - minimum).max(0.0);
                let v1 = (r1[x] * eff_scales[1] - minimum).max(0.0);
                let v2 = (r2[x] * eff_scales[2] - minimum).max(0.0);
                let i = (v0 + v1 + v2) * (1.0 / 3.0);
                let fac = if i > 0.0 { (i * q_over_s).asinh() * inv_q / i } else { 0.0 };
                let p0 = v0 * fac;
                let p1 = v1 * fac;
                let p2 = v2 * fac;
                let inv_m = 1.0 / p0.max(p1).max(p2).max(1.0);
                let o = x * 3;
                out_row[o] = ((p0 * inv_m).clamp(0.0, 1.0) * 255.0).round() as u8;
                out_row[o + 1] = ((p1 * inv_m).clamp(0.0, 1.0) * 255.0).round() as u8;
                out_row[o + 2] = ((p2 * inv_m).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        });
        return Ok((encode_png(dw, dh, &rgb)?, PreviewInfo { width: dw, height: dh, block_factor: f, vmin: minimum, vmax: if wb_applied { f64::NAN } else { 0.0 } }));
    }

    // Advanced HDR / chroma-smoothed RGB pipeline.
    let chroma_planes: Option<[Image; 3]> = match adv.chroma_sigma {
        Some(sig) if sig > 0.0 => {
            let mk = |img: &Image, sc: f64| -> Result<Image> {
                let pos = Image { width: dw, height: dh, data: img.data.iter().map(|v| (v * sc - minimum).max(0.0)).collect() };
                artpop_core::psf::gaussian_blur(&pos, sig)
            };
            Some([mk(d0.as_ref(), eff_scales[0])?, mk(d1.as_ref(), eff_scales[1])?, mk(d2.as_ref(), eff_scales[2])?])
        }
        _ => None,
    };
    let sat_boost = adv.saturation.unwrap_or(1.0).max(0.0);
    let rolloff = adv.hdr_highlight_rolloff.map(|r| r.clamp(0.05, 0.98));
    let shad = adv.neutral_shadows.map(|s| s.clamp(0.01, 0.95));
    let desat = adv.desaturate_cores.map(|t| t.clamp(0.05, 0.99));

    rgb.par_chunks_mut(dw * 3).enumerate().for_each(|(row, out_row)| {
        let y = if origin == Origin::Lower { dh - 1 - row } else { row };
        let r0 = &d0.data[y * dw..(y + 1) * dw];
        let r1 = &d1.data[y * dw..(y + 1) * dw];
        let r2 = &d2.data[y * dw..(y + 1) * dw];
        let off = y * dw;
        for x in 0..dw {
            let v0 = (r0[x] * eff_scales[0] - minimum).max(0.0);
            let v1 = (r1[x] * eff_scales[1] - minimum).max(0.0);
            let v2 = (r2[x] * eff_scales[2] - minimum).max(0.0);
            let i = (v0 + v1 + v2) * (1.0 / 3.0);
            let mut lum = if i > 0.0 { (i * q_over_s).asinh() * inv_q } else { 0.0 };
            if let Some(knee) = rolloff
                && lum > knee
            {
                let span = (1.0 - knee).max(1e-6);
                lum = knee + span * ((lum - knee) / span).tanh();
            }
            lum = lum.clamp(0.0, 1.0);

            let (c0, c1, c2) = if let Some(ref cp) = chroma_planes {
                let s0 = cp[0].data[off + x];
                let s1 = cp[1].data[off + x];
                let s2 = cp[2].data[off + x];
                let ls = ((s0 + s1 + s2) * (1.0 / 3.0)).max(1e-12);
                (s0 / ls, s1 / ls, s2 / ls)
            } else if i > 0.0 {
                (v0 / i, v1 / i, v2 / i)
            } else {
                (1.0, 1.0, 1.0)
            };

            let mut wt = sat_boost;
            if let Some(sh) = shad {
                let t = ((lum - 0.02) / (sh - 0.02).max(1e-6)).clamp(0.0, 1.0);
                wt *= t * t * (3.0 - 2.0 * t);
            }
            if let Some(dt) = desat {
                let cd = ((lum - dt) / (1.0 - dt).max(1e-6)).clamp(0.0, 1.0).powf(1.3);
                wt *= 1.0 - 0.9 * cd;
            }
            let p0 = (lum * (1.0 + (c0 - 1.0) * wt)).max(0.0);
            let p1 = (lum * (1.0 + (c1 - 1.0) * wt)).max(0.0);
            let p2 = (lum * (1.0 + (c2 - 1.0) * wt)).max(0.0);
            let inv_m = 1.0 / p0.max(p1).max(p2).max(1.0);
            let o = x * 3;
            out_row[o] = ((p0 * inv_m).clamp(0.0, 1.0) * 255.0).round() as u8;
            out_row[o + 1] = ((p1 * inv_m).clamp(0.0, 1.0) * 255.0).round() as u8;
            out_row[o + 2] = ((p2 * inv_m).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    Ok((encode_png(dw, dh, &rgb)?, PreviewInfo { width: dw, height: dh, block_factor: f, vmin: minimum, vmax: if wb_applied { f64::NAN } else { 0.0 } }))
}

pub struct Series<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub label: String,
    pub color: &'a str,
    pub line: bool,
}

/// Minimal SVG scatter/line plot with axes, ticks, labels, and legend.
pub fn render_svg(series: &[Series], x_label: &str, y_label: &str, title: &str, invert_y: bool, log_x: bool, log_y: bool) -> Result<String> {
    let tx = |v: f64| if log_x { v.log10() } else { v };
    let ty = |v: f64| if log_y { v.log10() } else { v };
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for s in series {
        for (x, y) in s.x.iter().zip(s.y) {
            let (a, b) = (tx(*x), ty(*y));
            if a.is_finite() && b.is_finite() {
                x0 = x0.min(a);
                x1 = x1.max(a);
                y0 = y0.min(b);
                y1 = y1.max(b);
            }
        }
    }
    if !x0.is_finite() {
        return Err(Error::invalid("/data", "Nothing finite to plot."));
    }
    if x1 == x0 {
        x1 = x0 + 1.0;
    }
    if y1 == y0 {
        y1 = y0 + 1.0;
    }
    let (pw, ph, ml, mt) = (640.0, 480.0, 80.0, 40.0);
    let px = |v: f64| ml + (tx(v) - x0) / (x1 - x0) * pw;
    let py = |v: f64| {
        let t = (ty(v) - y0) / (y1 - y0);
        mt + if invert_y { t * ph } else { (1.0 - t) * ph }
    };
    let mut s = String::new();
    let _ = write!(s, r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" font-family="sans-serif" font-size="13">"#, pw + ml + 30.0, ph + mt + 70.0);
    let _ = write!(s, r#"<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="white" stroke="black" stroke-width="2"/>"#);
    for k in 0..=5 {
        let fx = x0 + (x1 - x0) * k as f64 / 5.0;
        let fy = y0 + (y1 - y0) * k as f64 / 5.0;
        let gx = ml + pw * k as f64 / 5.0;
        let gy = if invert_y { mt + ph * k as f64 / 5.0 } else { mt + ph * (1.0 - k as f64 / 5.0) };
        let lx = if log_x { format!("1e{fx:.2}") } else { format!("{fx:.4}") };
        let ly = if log_y { format!("1e{fy:.2}") } else { format!("{fy:.4}") };
        let _ = write!(s, r#"<line x1="{gx}" y1="{}" x2="{gx}" y2="{}" stroke="black"/><text x="{gx}" y="{}" text-anchor="middle">{lx}</text>"#, mt + ph, mt + ph - 8.0, mt + ph + 18.0);
        let _ = write!(s, r#"<line x1="{ml}" y1="{gy}" x2="{}" y2="{gy}" stroke="black"/><text x="{}" y="{}" text-anchor="end">{ly}</text>"#, ml + 8.0, ml - 6.0, gy + 4.0);
    }
    for (k, ser) in series.iter().enumerate() {
        if ser.line {
            let mut d = String::new();
            for (x, y) in ser.x.iter().zip(ser.y) {
                if tx(*x).is_finite() && ty(*y).is_finite() {
                    let _ = write!(d, "{}{:.2},{:.2} ", if d.is_empty() { "M" } else { "L" }, px(*x), py(*y));
                }
            }
            let _ = write!(s, r#"<path d="{d}" fill="none" stroke="{}" stroke-width="2"/>"#, ser.color);
        } else {
            let _ = write!(s, r#"<g fill="{}" fill-opacity="0.5">"#, ser.color);
            for (x, y) in ser.x.iter().zip(ser.y) {
                if tx(*x).is_finite() && ty(*y).is_finite() {
                    let _ = write!(s, r#"<circle cx="{:.2}" cy="{:.2}" r="1.5"/>"#, px(*x), py(*y));
                }
            }
            s.push_str("</g>");
        }
        let _ = write!(s, r#"<text x="{}" y="{}" fill="{}">{}</text>"#, ml + pw - 150.0, mt + 20.0 + 16.0 * k as f64, ser.color, xml_escape(&ser.label));
    }
    let _ = write!(s, r#"<text x="{}" y="{}" text-anchor="middle" font-size="15">{}</text>"#, ml + pw / 2.0, mt + ph + 45.0, xml_escape(x_label));
    let _ = write!(s, r#"<text x="20" y="{}" text-anchor="middle" font-size="15" transform="rotate(-90 20 {})">{}</text>"#, mt + ph / 2.0, mt + ph / 2.0, xml_escape(y_label));
    let _ = write!(s, r#"<text x="{}" y="25" text-anchor="middle" font-size="16">{}</text></svg>"#, ml + pw / 2.0, xml_escape(title));
    Ok(s)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_matches_numpy_linear() {
        let v = [1.0, 2.0, 3.0, 4.0, f64::NAN];
        assert_eq!(nanpercentile(&v, 50.0), Some(2.5));
        assert_eq!(nanpercentile(&v, 0.0), Some(1.0));
        assert_eq!(nanpercentile(&v, 100.0), Some(4.0));
    }

    #[test]
    fn png_is_bounded_and_oriented() {
        let mut img = Image::zeros(3000, 10);
        img.data[0] = 100.0;
        let (bytes, info) = render_png(&img, &DisplayOptions::default()).unwrap();
        assert!(info.width <= 1024 && info.block_factor == 3);
        assert_eq!(&bytes[1..4], b"PNG");
        let eq = Image::new(2, 2, vec![5.0; 4]).unwrap();
        assert!(render_png(&eq, &DisplayOptions::default()).is_ok());
    }
}
