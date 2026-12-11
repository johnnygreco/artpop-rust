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

fn encode_png_16(width: usize, height: usize, rgb16_be: &[u8]) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(width * height * 2);
    {
        let mut enc = png::Encoder::new(&mut buf, width as u32, height as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Sixteen);
        enc.set_compression(png::Compression::Fast);
        let mut w = enc.write_header().map_err(|e| Error::new(ErrorCode::IoError, format!("16-bit PNG encoding failed: {e}")))?;
        w.write_image_data(rgb16_be).map_err(|e| Error::new(ErrorCode::IoError, format!("16-bit PNG encoding failed: {e}")))?;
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

fn wb_stars_low() -> f64 {
    25.0
}
fn wb_stars_high() -> f64 {
    90.0
}
fn tame_radius_default() -> f64 {
    60.0
}
fn tame_strength_default() -> f64 {
    0.85
}

/// Target neutral magnitudes for [`WhiteBalance::Color`]: either keyed by bandpass or
/// channel role name (recommended, order-independent) or positional in input band order.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ColorMags {
    /// Bandpass or channel-role map (order-independent; recommended): e.g.
    /// `{"LSST_g": 0.95, "LSST_r": 0.35, "LSST_i": 0.0}` or `{"blue": 0.95, "green": 0.35, "red": 0.0}`.
    ByName(std::collections::BTreeMap<String, f64>),
    /// Positional magnitudes in input band order (`[red, green, blue]` in 3-band `{red, green, blue}` mode;
    /// `bands` array order in N-band `bands` mode).
    Positional(Vec<f64>),
}

/// Optional automatic white-balance strategy for `render_rgb_advanced` / `render_multiband_rgb`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WhiteBalance {
    /// Explicitly disable white balancing (overrides any preset's default white balance).
    None,
    /// Anchor neutral white at an explicit physical SED: pass target neutral magnitudes (or relative
    /// color offsets in mag). Prefer a bandpass/channel map (`{"LSST_g": 0.95, "LSST_r": 0.35, "LSST_i": 0.0}`
    /// or `{"blue": 0.95, "green": 0.35, "red": 0.0}`) so band order is never ambiguous; positional arrays
    /// follow `[red, green, blue]` in 3-band mode or `bands` order in N-band mode.
    Color { mags: ColorMags },
    /// Balance channels so the unresolved/typical light inside a circular region (native pixel coords) is neutral.
    Region {
        x: f64,
        y: f64,
        radius: f64,
        /// Optional odd median filter size (output pixels, e.g. `15`) applied before summing inside the region
        /// to reject bright giants and anchor white balance on the unresolved glow (`1` or omitted = raw pixel median).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        median_size: Option<usize>,
    },
    /// Balance channels on the median color of detected star peaks (25th–90th brightness percentile by default),
    /// measured on the (optionally PSF-matched) chroma bands.
    Stars {
        #[serde(default = "wb_stars_low")]
        percentile_low: f64,
        #[serde(default = "wb_stars_high")]
        percentile_high: f64,
    },
    /// Balance channels by matching each band's `q`-th positive percentile (e.g. 99.0).
    Percentile { q: f64 },
}

/// Native-pixel crop region `[x0..x0+width, y0..y0+height]` for `image.rgb`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CropRegion {
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
}

/// Optional bright-star halo desaturation (Rector / STScI practice for filter-mismatched outer PSF wings).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HaloTaming {
    /// Compact-halo brightness threshold (in units of `stretch`, e.g. `15.0`) above which halos are desaturated.
    pub threshold: f64,
    /// Desaturation Gaussian radius (output pixels) at threshold brightness (default `60.0`).
    #[serde(default = "tame_radius_default")]
    pub radius: f64,
    /// Fraction of chroma removed at star center in `(0, 1]` (default `0.85`).
    #[serde(default = "tame_strength_default")]
    pub strength: f64,
}

/// One input band for `render_multiband_rgb`.
#[derive(Debug, Clone, Copy)]
pub struct BandInput<'a> {
    pub image: &'a Image,
    pub scale: f64,
    /// Optional central wavelength in microns for log-wavelength chromatic hue assignment.
    pub wavelength_um: Option<f64>,
    /// Optional explicit hue in degrees `[0, 360)` overriding `hue_range` interpolation.
    pub hue_deg: Option<f64>,
    /// Optional exact native-pixel empty-sky 1σ noise (e.g. `calibration * sqrt(sky_counts + read_noise^2)`
    /// from an artificial observation manifest), immune to extended galaxy halos.
    pub known_sky_sigma: Option<f64>,
    /// Optional bandpass name (e.g. `"LSST_g"`, `"F062"`) used to resolve named [`ColorMags::ByName`] white balance.
    pub label: Option<&'a str>,
}

/// Diagnostics returned by `render_multiband_rgb`.
#[derive(Debug, Clone, Serialize)]
pub struct RgbDiagnostics {
    pub width: usize,
    pub height: usize,
    pub block_factor: usize,
    pub num_bands: usize,
    pub bit_depth: u8,
    pub band_rgb_weights: Vec<[f64; 3]>,
    pub effective_scales: Vec<f64>,
    pub sky_levels: Vec<f64>,
    pub sky_sigmas: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub psf_sigmas_px: Option<Vec<f64>>,
    pub white_balance_applied: bool,
    pub psf_match_applied: bool,
    pub tamed_halo_count: usize,
    pub resolved_stretch: f64,
    pub auto_stretch_applied: bool,
    /// `[p50, p90, p99, p99.9]` of rendered display luminance in `[0, 1]`.
    pub luma_percentiles: [f64; 4],
    /// Fraction of pixels near black (`luma <= 2/255`, ~`< 0.01`).
    pub black_fraction: f64,
    /// Fraction of pixels clipped strictly to pure zero RGB (`[0, 0, 0]`).
    pub zero_fraction: f64,
    /// Fraction of pixels saturated (`luma >= 253/255`).
    pub saturated_fraction: f64,
    /// High-pass 2D Laplacian MAD (`1.4826 * median(|L|)`) background sky RMS in display DN (`0..255`)
    /// measured over the darkest 40% of spatial tiles (immune to halo gradients and pixel-threshold bias).
    pub display_sky_rms_dn: f64,
}

/// Optional HDR/tone-mapping enhancements for `render_rgb_advanced` and `render_multiband_rgb`.
/// When all optional fields are `None` / `false`, 3-channel output matches `render_rgb` identically.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RgbAdvancedOptions {
    /// Optional `[blue_deg, red_deg]` hue endpoints for log-wavelength chromatic blending
    /// (e.g. `[240.0, 15.0]`). Defaults to identity RGB on 3-band mode and `[240.0, 15.0]` on N-band mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_range: Option<[f64; 2]>,
    /// Estimate and subtract per-band sky from the 2nd percentile of 16x16 block means on the full image.
    #[serde(default)]
    pub auto_sky: bool,
    /// Automatically calibrate scale-invariant asinh `stretch` from sky noise and signal percentiles.
    #[serde(default)]
    pub auto_stretch: bool,
    /// Black-point offset in units of measured luminance sky sigma (`black = black_sigma * sigma_L`, e.g. `0.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub black_sigma: Option<f64>,
    /// PSF-match narrower bands to the broadest band for chroma ONLY (luminance keeps full sharpness).
    #[serde(default)]
    pub psf_match_chroma: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white_balance: Option<WhiteBalance>,
    /// Malin diffuse-light HDR compression strength (`0` = off, `0.5`–`0.8` resolves dense cluster cores).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_diffuse_strength: Option<f64>,
    /// Smoothing scale (output pixels) for diffuse-light HDR model (default `40.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_diffuse_scale: Option<f64>,
    /// Percentile of diffuse-light model above which HDR compression engages (default `99.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_diffuse_ref_percentile: Option<f64>,
    /// Soft highlight roll-off threshold in `(0, 1)` (e.g. `0.70`) for dense cluster cores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_highlight_rolloff: Option<f64>,
    /// Separable Gaussian sigma (output pixels) for chroma-only smoothing (luminance stays sharp).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chroma_sigma: Option<f64>,
    /// Perceptual OKLab saturation multiplier (default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<f64>,
    /// Display gamma on stretched lightness (`> 1.0` brightens midtones, default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// Smoothly desaturate shadows below this luminance in `(0, 1)` (e.g. `0.12`) for clean dark sky.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neutral_shadows: Option<f64>,
    /// Smoothly desaturate saturated star peaks above this luminance in `(0, 1)` (e.g. `0.88`) toward white.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desaturate_cores: Option<f64>,
    /// Optional bright-star halo desaturation for stars with filter-mismatched outer PSF wings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tame_halos: Option<HaloTaming>,
    /// Optional native-pixel crop region applied after full-frame `auto_sky` and before downsampling/stretching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<CropRegion>,
    /// Output PNG channel bit depth: `8` (default) or `16` (48-bit RGB for downstream processing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bit_depth: Option<u8>,
}

/// Approximate central wavelength in microns for common astronomical filters
/// (used for log-wavelength chromatic ordering when explicit `wavelength_um` is omitted).
pub fn filter_wavelength_um(bandpass: &str) -> Option<f64> {
    let raw = bandpass.trim();
    let up = raw.to_ascii_uppercase();
    // Strip common observatory prefixes (`LSST_`, `SDSS_`, `BESSEL_`, `ROMAN_`, `WFIRST_`, `ACS_`, `WFC3_`, `JWST_`, `NIRCAM_`).
    let short = up
        .rsplit_once('_')
        .map(|(_, tail)| tail)
        .unwrap_or(up.as_str());
    match short {
        // Roman / WFIRST WFI
        "F062" | "R062" => Some(0.620),
        "F087" | "Z087" => Some(0.869),
        "F106" | "Y106" => Some(1.060),
        "F129" | "J129" => Some(1.293),
        "F146" | "W146" => Some(1.464),
        "F158" | "H158" => Some(1.577),
        "F184" => Some(1.842),
        "F213" | "K213" => Some(2.125),
        // Euclid
        "VIS" | "IE" => Some(0.715),
        "YE" => Some(1.081),
        "JE" => Some(1.367),
        "HE" => Some(1.771),
        // HST ACS / WFC3 common wide bands
        "F275W" => Some(0.271),
        "F336W" => Some(0.335),
        "F435W" | "F438W" => Some(0.433),
        "F475W" => Some(0.475),
        "F555W" => Some(0.536),
        "F606W" => Some(0.592),
        "F625W" => Some(0.631),
        "F775W" => Some(0.769),
        "F814W" => Some(0.805),
        "F850LP" => Some(0.903),
        "F105W" => Some(1.055),
        "F110W" => Some(1.153),
        "F125W" => Some(1.249),
        "F140W" => Some(1.392),
        "F160W" => Some(1.537),
        // JWST NIRCam wide/medium bands
        "F070W" => Some(0.704),
        "F090W" => Some(0.901),
        "F115W" => Some(1.154),
        "F150W" => Some(1.501),
        "F200W" => Some(1.989),
        "F277W" => Some(2.762),
        "F356W" => Some(3.568),
        "F410M" => Some(4.082),
        "F444W" => Some(4.421),
        // Optical UGrizY / Johnson-Cousins / 2MASS (handle lowercase `u/g/r/i/z/y` vs uppercase `U/B/V/R/I/J/H/K`)
        _ => match raw.rsplit_once('_').map(|(_, t)| t).unwrap_or(raw) {
            "u" => Some(0.367),
            "g" => Some(0.483),
            "r" => Some(0.622),
            "i" => Some(0.755),
            "z" => Some(0.869),
            "y" | "Y" => Some(0.971),
            "U" => Some(0.366),
            "B" => Some(0.438),
            "V" => Some(0.545),
            "R" => Some(0.641),
            "I" => Some(0.798),
            "J" => Some(1.235),
            "H" => Some(1.662),
            "K" | "Ks" | "KS" => Some(2.159),
            _ => None,
        },
    }
}

/// Fully saturated sRGB-linear color for hue `h_deg` in degrees `[0, 360)`.
fn hsv_hue_to_rgb(h_deg: f64) -> [f64; 3] {
    let h = h_deg.rem_euclid(360.0) / 60.0;
    let sector = h.floor() as i32;
    let f = h - sector as f64;
    let q = 1.0 - f;
    match sector {
        0 => [1.0, f, 0.0],
        1 => [q, 1.0, 0.0],
        2 => [0.0, 1.0, f],
        3 => [0.0, q, 1.0],
        4 => [f, 0.0, 1.0],
        _ => [1.0, 0.0, q],
    }
}

/// Compute per-band RGB chromatic weight vectors normalized so each RGB column sums to `1.0`
/// (equal flux across all bands renders exact neutral white).
fn compute_chromatic_weights(bands: &[BandInput<'_>], hue_range: Option<[f64; 2]>, identity_3band: bool) -> Result<Vec<[f64; 3]>> {
    let n = bands.len();
    if identity_3band && n == 3 && hue_range.is_none() && bands.iter().all(|b| b.hue_deg.is_none()) {
        // Classic 3-band order: [red, green, blue] -> identity RGB channels.
        return Ok(vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    let [h_blue, h_red] = hue_range.unwrap_or([240.0, 15.0]);
    if !h_blue.is_finite() || !h_red.is_finite() {
        return Err(Error::invalid("/hue_range", "hue_range endpoints must be finite degrees."));
    }
    // Fractional log-wavelength position in `[0, 1]` (0 = bluest, 1 = reddest).
    let fracs: Vec<f64> = if bands.iter().all(|b| b.wavelength_um.is_some_and(|w| w.is_finite() && w > 0.0)) {
        let lws: Vec<f64> = bands.iter().map(|b| b.wavelength_um.unwrap().ln()).collect();
        let lw_min = lws.iter().copied().fold(f64::INFINITY, f64::min);
        let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = lw_max - lw_min;
        if span > 1e-9 {
            lws.into_iter().map(|lw| (lw - lw_min) / span).collect()
        } else {
            (0..n).map(|i| i as f64 / (n - 1).max(1) as f64).collect()
        }
    } else if identity_3band && n == 3 {
        // Classic 3-band input order is [red, green, blue] => red is frac=1, green=0.5, blue=0.
        vec![1.0, 0.5, 0.0]
    } else {
        (0..n).map(|i| i as f64 / (n - 1).max(1) as f64).collect()
    };

    let mut cols: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut col_sum = [0.0f64; 3];
    for (i, b) in bands.iter().enumerate() {
        let h = match b.hue_deg {
            Some(hd) => {
                if !hd.is_finite() {
                    return Err(Error::invalid(&format!("/bands/{i}/hue_deg"), "hue_deg must be finite."));
                }
                hd
            }
            None => h_blue + fracs[i] * (h_red - h_blue),
        };
        let c = hsv_hue_to_rgb(h);
        for ch in 0..3 {
            col_sum[ch] += c[ch];
        }
        cols.push(c);
    }
    if col_sum.iter().any(|&s| s < 1e-6) {
        return Err(Error::invalid(
            "/hue_range",
            "Assigned band hues must span red, green, and blue components so neutral white is well-defined.",
        ));
    }
    for c in &mut cols {
        for ch in 0..3 {
            c[ch] /= col_sum[ch];
        }
    }
    Ok(cols)
}

/// Estimate true sky background from the 2nd percentile of `b x b` (`b = min(16, w, h)`)
/// block means across the FULL image (avoids measuring unresolved starlight in crowded cluster cores).
fn estimate_block_sky(img: &Image) -> f64 {
    let b = 16usize.min(img.width).min(img.height).max(1);
    let nx = img.width / b;
    let ny = img.height / b;
    if nx == 0 || ny == 0 {
        return nanpercentile(&img.data, 2.0).unwrap_or(0.0);
    }
    let mut means = Vec::with_capacity(nx * ny);
    for bj in 0..ny {
        let y0 = bj * b;
        for bi in 0..nx {
            let x0 = bi * b;
            let (mut s, mut n) = (0.0, 0usize);
            for yy in y0..y0 + b {
                let row = &img.data[yy * img.width + x0..yy * img.width + x0 + b];
                for &v in row {
                    if v.is_finite() {
                        s += v;
                        n += 1;
                    }
                }
            }
            if n > 0 {
                means.push(s / n as f64);
            }
        }
    }
    nanpercentile(&means, 2.0).unwrap_or(0.0)
}

/// Iterative upward 3-sigma MAD clipping toward the faint sky mode (matches `render_pretty.py:sky_stats`).
fn clipped_sky_sigma(data: &[f64]) -> (f64, f64) {
    let step = (data.len() / 500_000).max(1);
    let mut v: Vec<f64> = data.iter().step_by(step).copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let mut scratch = Vec::with_capacity(v.len());
    let mut med = select_percentile(&mut v, 50.0);
    let mad_of = |vals: &[f64], m: f64, buf: &mut Vec<f64>| -> f64 {
        buf.clear();
        buf.extend(vals.iter().map(|&x| (x - m).abs()));
        if buf.is_empty() { 0.0 } else { 1.4826 * select_percentile(buf, 50.0) }
    };
    for _ in 0..5 {
        let mad = mad_of(&v, med, &mut scratch);
        if !(mad > 0.0) {
            return (med, 0.0);
        }
        let cut = med + 3.0 * mad;
        let prev = v.len();
        v.retain(|&x| x < cut);
        if v.is_empty() || v.len() == prev {
            break;
        }
        med = select_percentile(&mut v, 50.0);
    }
    let sig = mad_of(&v, med, &mut scratch);
    (med, sig)
}

/// Halo-immune per-pixel sky noise estimator: computes the 5-point 2D Laplacian
/// `(I_l + I_r + I_u + I_d - 4 I_c) / sqrt(20)` over the darkest 50% of spatial
/// tiles and returns `1.4826 * median(|L|)`. Smooth galaxy halo gradients vanish
/// identically under the Laplacian, while tile selection avoids single-pixel
/// conditioning bias and MAD rejects embedded stars/galaxies.
fn highpass_sky_sigma(img: &Image) -> f64 {
    let (w, h) = (img.width, img.height);
    if w < 3 || h < 3 {
        return clipped_sky_sigma(&img.data).1;
    }
    let inv_sqrt20 = 1.0 / 20.0f64.sqrt();
    let b = 16usize.min(w / 2).min(h / 2);
    let (bx, by) = if b >= 3 { (w / b, h / b) } else { (0, 0) };
    let mut laps = Vec::new();
    if bx >= 2 && by >= 2 {
        let mut tiles: Vec<(f64, usize, usize)> = Vec::with_capacity(bx * by);
        for ty in 0..by {
            let y0 = ty * b;
            let y1 = (y0 + b).min(h);
            for tx in 0..bx {
                let x0 = tx * b;
                let x1 = (x0 + b).min(w);
                let (mut s, mut n) = (0.0, 0usize);
                for yy in y0..y1 {
                    let row = &img.data[yy * w + x0..yy * w + x1];
                    for &v in row {
                        if v.is_finite() {
                            s += v;
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    tiles.push((s / n as f64, tx, ty));
                }
            }
        }
        if !tiles.is_empty() {
            let keep = (tiles.len() / 2).max(1);
            tiles.select_nth_unstable_by(keep - 1, |a, b| a.0.total_cmp(&b.0));
            // Bound total sampled pixels for huge frames while keeping uniform coverage.
            let est_pix = keep * b * b;
            let stride = (est_pix / 500_000).max(1);
            laps.reserve(est_pix.min(500_000));
            let mut counter = 0usize;
            for &(_, tx, ty) in &tiles[..keep] {
                let y0 = (ty * b).max(1);
                let y1 = ((ty + 1) * b).min(h - 1);
                let x0 = (tx * b).max(1);
                let x1 = ((tx + 1) * b).min(w - 1);
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        counter += 1;
                        if !counter.is_multiple_of(stride) {
                            continue;
                        }
                        let c = row + x;
                        let (vc, vl, vr, vu, vd) = (img.data[c], img.data[c - 1], img.data[c + 1], img.data[c - w], img.data[c + w]);
                        if vc.is_finite() && vl.is_finite() && vr.is_finite() && vu.is_finite() && vd.is_finite() {
                            laps.push(((vl + vr + vu + vd - 4.0 * vc) * inv_sqrt20).abs());
                        }
                    }
                }
            }
        }
    }
    if laps.is_empty() {
        let interior = (w - 2) * (h - 2);
        let stride = (interior / 500_000).max(1);
        laps.reserve(interior.min(500_000));
        let mut counter = 0usize;
        for y in 1..h - 1 {
            let row = y * w;
            for x in 1..w - 1 {
                counter += 1;
                if !counter.is_multiple_of(stride) {
                    continue;
                }
                let c = row + x;
                let (vc, vl, vr, vu, vd) = (img.data[c], img.data[c - 1], img.data[c + 1], img.data[c - w], img.data[c + w]);
                if vc.is_finite() && vl.is_finite() && vr.is_finite() && vu.is_finite() && vd.is_finite() {
                    laps.push(((vl + vr + vu + vd - 4.0 * vc) * inv_sqrt20).abs());
                }
            }
        }
    }
    if laps.is_empty() {
        return 0.0;
    }
    1.4826 * select_percentile(&mut laps, 50.0)
}

/// Exact separable O(W*H) 2D maximum filter of odd window `size x size` with nearest-edge clamping.
fn maximum_filter_2d(img: &Image, size: usize) -> Image {
    use rayon::prelude::*;
    if size <= 1 {
        return img.clone();
    }
    let (w, h) = (img.width, img.height);
    let rad = size / 2;
    let mut tmp = vec![0.0f64; w * h];
    // Horizontal pass with monotonic deque.
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let src = &img.data[y * w..(y + 1) * w];
        let mut dq: std::collections::VecDeque<(usize, f64)> = std::collections::VecDeque::with_capacity(size + 1);
        // Prime window [0..=rad].
        for (i, &v) in src.iter().enumerate().take(rad.min(w - 1) + 1) {
            while dq.back().is_some_and(|&(_, bv)| bv <= v) {
                dq.pop_back();
            }
            dq.push_back((i, v));
        }
        for (x, dst) in out_row.iter_mut().enumerate() {
            let add = x + rad;
            if add < w && add > rad {
                let v = src[add];
                while dq.back().is_some_and(|&(_, bv)| bv <= v) {
                    dq.pop_back();
                }
                dq.push_back((add, v));
            }
            while dq.front().is_some_and(|&(idx, _)| idx + rad < x) {
                dq.pop_front();
            }
            *dst = dq.front().map_or(src[x], |&(_, v)| v);
        }
    });
    // Vertical pass over columns (parallel by column strips for cache locality).
    let mut out = vec![0.0f64; w * h];
    let mut col_tmp = vec![0.0f64; w * h];
    // Transpose -> horizontal pass -> transpose back keeps everything contiguous & rayon-parallel.
    for y in 0..h {
        for x in 0..w {
            col_tmp[x * h + y] = tmp[y * w + x];
        }
    }
    let mut col_out = vec![0.0f64; w * h];
    col_out.par_chunks_mut(h).enumerate().for_each(|(x, out_col)| {
        let src = &col_tmp[x * h..(x + 1) * h];
        let mut dq: std::collections::VecDeque<(usize, f64)> = std::collections::VecDeque::with_capacity(size + 1);
        for (i, &v) in src.iter().enumerate().take(rad.min(h - 1) + 1) {
            while dq.back().is_some_and(|&(_, bv)| bv <= v) {
                dq.pop_back();
            }
            dq.push_back((i, v));
        }
        for (y, dst) in out_col.iter_mut().enumerate() {
            let add = y + rad;
            if add < h && add > rad {
                let v = src[add];
                while dq.back().is_some_and(|&(_, bv)| bv <= v) {
                    dq.pop_back();
                }
                dq.push_back((add, v));
            }
            while dq.front().is_some_and(|&(idx, _)| idx + rad < y) {
                dq.pop_front();
            }
            *dst = dq.front().map_or(src[y], |&(_, v)| v);
        }
    });
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = col_out[x * h + y];
        }
    }
    Image { width: w, height: h, data: out }
}

/// Parallel 2D median filter of odd window `size x size` with nearest-edge clamping.
fn median_filter_2d(img: &Image, size: usize) -> Image {
    use rayon::prelude::*;
    if size <= 1 {
        return img.clone();
    }
    let (w, h) = (img.width, img.height);
    let rad = (size / 2) as isize;
    let mut out = vec![0.0f64; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let mut buf = Vec::with_capacity(size * size);
        let yi = y as isize;
        for (x, dst) in out_row.iter_mut().enumerate() {
            buf.clear();
            let xi = x as isize;
            for dy in -rad..=rad {
                let yy = (yi + dy).clamp(0, h as isize - 1) as usize;
                let row = &img.data[yy * w..(yy + 1) * w];
                for dx in -rad..=rad {
                    let xx = (xi + dx).clamp(0, w as isize - 1) as usize;
                    let v = row[xx];
                    if v.is_finite() {
                        buf.push(v);
                    }
                }
            }
            *dst = if buf.is_empty() {
                0.0
            } else {
                let mid = buf.len() / 2;
                let (_, med, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
                *med
            };
        }
    });
    Image { width: w, height: h, data: out }
}

/// Bilinear upsampling aligned on pixel centers `(x + 0.5) * src_w / dst_w - 0.5`.
fn zoom_bilinear(src: &Image, dst_w: usize, dst_h: usize) -> Image {
    use rayon::prelude::*;
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let (sw, sh) = (src.width, src.height);
    let sx_scale = sw as f64 / dst_w as f64;
    let sy_scale = sh as f64 / dst_h as f64;
    let mut out = vec![0.0f64; dst_w * dst_h];
    out.par_chunks_mut(dst_w).enumerate().for_each(|(y, row)| {
        let fy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;
        let r0 = &src.data[y0 * sw..(y0 + 1) * sw];
        let r1 = &src.data[y1 * sw..(y1 + 1) * sw];
        for (x, dst) in row.iter_mut().enumerate() {
            let fx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;
            let top = r0[x0] * (1.0 - wx) + r0[x1] * wx;
            let bot = r1[x0] * (1.0 - wx) + r1[x1] * wx;
            *dst = top * (1.0 - wy) + bot * wy;
        }
    });
    Image { width: dst_w, height: dst_h, data: out }
}

/// Block-average an image by integer factor `b` (ignoring non-finite pixels).
fn block_average(img: &Image, b: usize) -> Image {
    use rayon::prelude::*;
    if b <= 1 {
        return img.clone();
    }
    let nw = (img.width / b).max(1);
    let nh = (img.height / b).max(1);
    let mut out = vec![0.0f64; nw * nh];
    out.par_chunks_mut(nw).enumerate().for_each(|(j, row)| {
        let y0 = j * b;
        let y1 = (y0 + b).min(img.height);
        for (i, dst) in row.iter_mut().enumerate() {
            let x0 = i * b;
            let x1 = (x0 + b).min(img.width);
            let (mut s, mut n) = (0.0, 0usize);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let v = img.data[yy * img.width + xx];
                    if v.is_finite() {
                        s += v;
                        n += 1;
                    }
                }
            }
            *dst = if n > 0 { s / n as f64 } else { 0.0 };
        }
    });
    Image { width: nw, height: nh, data: out }
}

/// Measure Gaussian-equivalent PSF sigma (pixels) from peak / aperture-flux ratio of isolated stars
/// (matches `render_pretty.py:psf_sigma`).
fn measure_psf_sigma_from_peaks(img: &Image, peaks: &[(usize, usize)]) -> Option<f64> {
    let r = 4usize;
    let pad = 3usize;
    let margin = r + pad; // 7 px => 15x15 cutout
    let mut vals = Vec::with_capacity(peaks.len());
    let mut border = Vec::with_capacity(104);
    for &(px, py) in peaks {
        if px < margin || py < margin || px + margin >= img.width || py + margin >= img.height {
            continue;
        }
        border.clear();
        let x0 = px - margin;
        let y0 = py - margin;
        let side = 2 * margin + 1; // 15
        for dy in 0..side {
            let row = &img.data[(y0 + dy) * img.width + x0..(y0 + dy) * img.width + x0 + side];
            for (dx, &v) in row.iter().enumerate() {
                if (dy < 2 || dy >= side - 2 || dx < 2 || dx >= side - 2) && v.is_finite() {
                    border.push(v);
                }
            }
        }
        if border.is_empty() {
            continue;
        }
        let bg = select_percentile(&mut border, 50.0);
        let pk = img.get(px, py) - bg;
        if !(pk > 0.0 && pk.is_finite()) {
            continue;
        }
        let mut fl = 0.0;
        let r2 = (r * r) as isize;
        for dy in -(r as isize)..=(r as isize) {
            for dx in -(r as isize)..=(r as isize) {
                if dx * dx + dy * dy <= r2 {
                    let v = img.get((px as isize + dx) as usize, (py as isize + dy) as usize) - bg;
                    if v.is_finite() {
                        fl += v;
                    }
                }
            }
        }
        if fl > 0.0 {
            vals.push(fl / (2.0 * std::f64::consts::PI * pk));
        }
    }
    if vals.len() < 3 {
        return None;
    }
    let var = select_percentile(&mut vals, 50.0);
    (var > 0.0 && var.is_finite()).then_some(var.sqrt())
}

#[inline]
fn srgb_to_lin(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[inline]
fn lin_to_srgb(c: f64) -> f64 {
    let c = c.max(0.0);
    let s = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    s.clamp(0.0, 1.0)
}

/// Boost or reduce perceptual chroma in OKLab (preserves perceptual lightness, unlike HSV or linear RGB)
/// with Lupton hue-preserving highlight scaling if any linear channel exceeds `1.0`.
#[inline]
fn apply_oklab_saturation(srgb: [f64; 3], saturation: f64) -> [f64; 3] {
    let r = srgb_to_lin(srgb[0]);
    let g = srgb_to_lin(srgb[1]);
    let b = srgb_to_lin(srgb[2]);

    // Linear sRGB -> LMS (Björn Ottosson OKLab M1)
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();

    // LMS' -> OKLab (M2)
    let ok_l = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    let ok_a = (1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s) * saturation;
    let ok_b = (0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s) * saturation;

    // OKLab -> LMS' (exact M2^-1)
    let l2 = 0.999999998451 * ok_l + 0.396337792174 * ok_a + 0.215803758061 * ok_b;
    let m2 = 1.000000008882 * ok_l - 0.105561342324 * ok_a - 0.063854174772 * ok_b;
    let s2 = 1.000000054672 * ok_l - 0.089484182095 * ok_a - 1.291485537864 * ok_b;

    let l3 = l2 * l2 * l2;
    let m3 = m2 * m2 * m2;
    let s3 = s2 * s2 * s2;

    // LMS -> Linear sRGB (exact M1^-1)
    let mut lr = (4.076741661348 * l3 - 3.307711590408 * m3 + 0.230969928729 * s3).max(0.0);
    let mut lg = (-1.268438004092 * l3 + 2.609757400663 * m3 - 0.341319396310 * s3).max(0.0);
    let mut lb = (-0.004196086542 * l3 - 0.703418614459 * m3 + 1.707614700931 * s3).max(0.0);

    let mx = lr.max(lg).max(lb);
    if mx > 1.0 {
        let inv = 1.0 / mx;
        lr *= inv;
        lg *= inv;
        lb *= inv;
    }
    [lin_to_srgb(lr), lin_to_srgb(lg), lin_to_srgb(lb)]
}

/// Lupton-style RGB composite: per-channel scaling, then a shared asinh
/// stretch of the summed intensity.
pub fn render_rgb(planes: [&Image; 3], scales: [f64; 3], q: f64, stretch_value: f64, minimum: f64, origin: Origin, max_size: usize) -> Result<(Vec<u8>, PreviewInfo)> {
    render_rgb_advanced(planes, scales, q, stretch_value, minimum, origin, max_size, &RgbAdvancedOptions::default())
}

/// Extended Lupton/HDR 3-channel RGB composite (delegates to `render_multiband_rgb`).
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
    let inputs = [
        BandInput { image: planes[0], scale: scales[0], wavelength_um: None, hue_deg: None, known_sky_sigma: None, label: None },
        BandInput { image: planes[1], scale: scales[1], wavelength_um: None, hue_deg: None, known_sky_sigma: None, label: None },
        BandInput { image: planes[2], scale: scales[2], wavelength_um: None, hue_deg: None, known_sky_sigma: None, label: None },
    ];
    let (png, diag) = render_multiband_rgb(&inputs, true, q, stretch_value, minimum, origin, max_size, adv)?;
    Ok((
        png,
        PreviewInfo {
            width: diag.width,
            height: diag.height,
            block_factor: diag.block_factor,
            vmin: minimum,
            vmax: if diag.white_balance_applied { f64::NAN } else { 0.0 },
        },
    ))
}

/// Resolve [`ColorMags`] into one finite magnitude per input band in `bands_in` order.
fn resolve_color_mags(mags: &ColorMags, bands_in: &[BandInput<'_>], identity_3band: bool) -> Result<Vec<f64>> {
    let nb = bands_in.len();
    match mags {
        ColorMags::Positional(v) => {
            if v.len() != nb {
                return Err(Error::invalid(
                    "/white_balance/mags",
                    format!("Color white_balance mags length ({}) must match band count ({nb}).", v.len()),
                ));
            }
            if v.iter().any(|m| !m.is_finite()) {
                return Err(Error::invalid("/white_balance/mags", "Color white_balance mags must be finite."));
            }
            Ok(v.clone())
        }
        ColorMags::ByName(map) => {
            if map.len() != nb {
                return Err(Error::invalid(
                    "/white_balance/mags",
                    format!("Color white_balance map has {} entries; expected {nb} (one per input band).", map.len()),
                ));
            }
            for (k, &v) in map {
                if !v.is_finite() {
                    return Err(Error::invalid(&format!("/white_balance/mags/{k}"), "Color white_balance mags must be finite."));
                }
            }
            let roles = ["red", "green", "blue"];
            let mut out = Vec::with_capacity(nb);
            let mut used_keys: Vec<String> = Vec::with_capacity(nb);
            for (k, b) in bands_in.iter().enumerate() {
                let role_match = if identity_3band && nb == 3 {
                    map.iter().find(|(mk, _)| mk.eq_ignore_ascii_case(roles[k]))
                } else {
                    None
                };
                let label_match = b.label.and_then(|lbl| {
                    map.get_key_value(lbl)
                        .or_else(|| map.iter().find(|(mk, _)| artpop_core::filters::bands_match(mk, lbl)))
                });
                let Some((mk, &val)) = label_match.or(role_match) else {
                    let expected: Vec<String> = bands_in
                        .iter()
                        .enumerate()
                        .map(|(i, bi)| {
                            bi.label
                                .map(String::from)
                                .unwrap_or_else(|| if identity_3band && nb == 3 { roles[i].to_string() } else { format!("band_{i}") })
                        })
                        .collect();
                    return Err(Error::invalid(
                        "/white_balance/mags",
                        format!("Color white_balance map is missing an entry for band {k}; expected keys matching {expected:?}."),
                    ));
                };
                if used_keys.iter().any(|u| u == mk) {
                    return Err(Error::invalid("/white_balance/mags", format!("Key '{mk}' matched multiple input bands ambiguously.")));
                }
                used_keys.push(mk.clone());
                out.push(val);
            }
            Ok(out)
        }
    }
}

/// Presentation-grade multi-band (or 3-band) RGB composite implementing Rector et al. (2007, 2017),
/// Lupton et al. (2004), and STScI Webb/Roman imaging practice:
/// - linear-flux area downsampling before stretch
/// - optional full-frame 16x16 block sky estimation (`auto_sky`) and clipped sky noise
/// - optional N-band log-wavelength chromatic hue blending (`hue_range`)
/// - optional chroma-only PSF matching (`psf_match_chroma`)
/// - unbiased white balancing (`region` with optional median filter, `stars`, `percentile`)
/// - LRGB inverse-variance luminance + noise-regularized (`eps = 3 sigma_L`) smoothed chroma
/// - optional bright-star halo taming (`tame_halos`)
/// - optional Malin diffuse-light HDR compression (`hdr_diffuse_strength`) + soft highlight roll-off
/// - Lupton hue-preserving stretch, neutral shadows, bright-core desaturation, and perceptual OKLab saturation.
#[allow(clippy::too_many_arguments)]
pub fn render_multiband_rgb(
    bands_in: &[BandInput<'_>],
    identity_3band: bool,
    q: f64,
    stretch_value: f64,
    minimum: f64,
    origin: Origin,
    max_size: usize,
    adv: &RgbAdvancedOptions,
) -> Result<(Vec<u8>, RgbDiagnostics)> {
    use rayon::prelude::*;
    if bands_in.len() < 2 {
        return Err(Error::invalid("/bands", "RGB rendering requires at least 2 bands."));
    }
    let (w, h) = (bands_in[0].image.width, bands_in[0].image.height);
    if bands_in.iter().any(|b| b.image.width != w || b.image.height != h) {
        return Err(Error::new(ErrorCode::ShapeMismatch, "All RGB input planes must have identical shapes."));
    }
    if !(q > 0.0 && q.is_finite() && stretch_value > 0.0 && stretch_value.is_finite()) {
        return Err(Error::invalid("/q", "q and stretch must be finite and positive."));
    }
    if !minimum.is_finite() {
        return Err(Error::invalid("/minimum", "minimum must be finite."));
    }
    for (i, b) in bands_in.iter().enumerate() {
        if !(b.scale > 0.0 && b.scale.is_finite()) {
            return Err(Error::invalid(&format!("/scales/{i}"), "Band scales must be finite and positive."));
        }
        if let Some(wl) = b.wavelength_um
            && !(wl > 0.0 && wl.is_finite())
        {
            return Err(Error::invalid(&format!("/bands/{i}/wavelength_um"), "wavelength_um must be finite and positive."));
        }
    }

    // Strictly validate all advanced options before doing heavy image work.
    if let Some(bs) = adv.black_sigma
        && !bs.is_finite()
    {
        return Err(Error::invalid("/black_sigma", "black_sigma must be finite."));
    }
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
    if let Some(g) = adv.gamma
        && (!g.is_finite() || g <= 0.0)
    {
        return Err(Error::invalid("/gamma", "gamma must be finite and positive."));
    }
    if let Some(knee) = adv.hdr_highlight_rolloff
        && !(knee.is_finite() && 0.0 < knee && knee < 1.0)
    {
        return Err(Error::invalid("/hdr_highlight_rolloff", "hdr_highlight_rolloff must lie strictly inside (0, 1)."));
    }
    if let Some(hs) = adv.hdr_diffuse_strength
        && (!hs.is_finite() || hs < 0.0)
    {
        return Err(Error::invalid("/hdr_diffuse_strength", "hdr_diffuse_strength must be finite and nonnegative."));
    }
    let hdr_scale = adv.hdr_diffuse_scale.unwrap_or(40.0);
    if !(hdr_scale.is_finite() && hdr_scale > 0.0) {
        return Err(Error::invalid("/hdr_diffuse_scale", "hdr_diffuse_scale must be finite and positive."));
    }
    let hdr_ref_pct = adv.hdr_diffuse_ref_percentile.unwrap_or(99.0);
    if !(hdr_ref_pct.is_finite() && 0.0 < hdr_ref_pct && hdr_ref_pct <= 100.0) {
        return Err(Error::invalid("/hdr_diffuse_ref_percentile", "hdr_diffuse_ref_percentile must lie in (0, 100]."));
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
    if let Some(ref th) = adv.tame_halos {
        if !(th.threshold.is_finite() && th.threshold > 0.0) {
            return Err(Error::invalid("/tame_halos/threshold", "tame_halos.threshold must be finite and positive."));
        }
        if !(th.radius.is_finite() && th.radius > 0.0) {
            return Err(Error::invalid("/tame_halos/radius", "tame_halos.radius must be finite and positive."));
        }
        if !(th.strength.is_finite() && 0.0 < th.strength && th.strength <= 1.0) {
            return Err(Error::invalid("/tame_halos/strength", "tame_halos.strength must lie in (0, 1]."));
        }
    }
    let bit_depth = adv.bit_depth.unwrap_or(8);
    if bit_depth != 8 && bit_depth != 16 {
        return Err(Error::invalid("/bit_depth", "bit_depth must be 8 or 16."));
    }
    if let Some(c) = adv.crop
        && (c.width == 0 || c.height == 0 || c.x0.saturating_add(c.width) > w || c.y0.saturating_add(c.height) > h)
    {
        return Err(Error::invalid("/crop", format!("Crop [{}, {}..{}, {}] must be nonempty and lie inside {}x{}.", c.x0, c.y0, c.x0.saturating_add(c.width), c.y0.saturating_add(c.height), w, h)));
    }
    let resolved_color_mags: Option<Vec<f64>> = if let Some(ref wb) = adv.white_balance {
        match *wb {
            WhiteBalance::None => None,
            WhiteBalance::Color { ref mags } => Some(resolve_color_mags(mags, bands_in, identity_3band)?),
            WhiteBalance::Region { x, y, radius, median_size } => {
                if !(radius > 0.0) || !x.is_finite() || !y.is_finite() || !radius.is_finite() {
                    return Err(Error::invalid("/white_balance", "Region white_balance requires finite x, y and positive radius."));
                }
                if let Some(ms) = median_size
                    && (ms == 0 || ms > 101 || ms.is_multiple_of(2))
                {
                    return Err(Error::invalid("/white_balance/median_size", "median_size must be an odd integer in 1..=101."));
                }
                None
            }
            WhiteBalance::Stars { percentile_low, percentile_high } => {
                if !(percentile_low.is_finite()
                    && percentile_high.is_finite()
                    && 0.0 <= percentile_low
                    && percentile_low < percentile_high
                    && percentile_high <= 100.0)
                {
                    return Err(Error::invalid("/white_balance", "Stars white_balance requires 0 <= percentile_low < percentile_high <= 100."));
                }
                None
            }
            WhiteBalance::Percentile { q: pq } => {
                if !(pq.is_finite() && 0.0 < pq && pq <= 100.0) {
                    return Err(Error::invalid("/white_balance/q", "Percentile white_balance q must be in (0, 100]."));
                }
                None
            }
        }
    } else {
        None
    };

    let cols = compute_chromatic_weights(bands_in, adv.hue_range, identity_3band)?;
    let nb = bands_in.len();

    // Estimate true sky from the FULL uncropped image before cropping/downsampling when `auto_sky` is enabled.
    let sky_levels: Vec<f64> = if adv.auto_sky {
        bands_in.iter().map(|b| estimate_block_sky(b.image)).collect()
    } else {
        vec![0.0; nb]
    };

    // Optional native-pixel crop + linear-flux area downsampling before any nonlinear stretching.
    let mut f = 1usize;
    let mut ds_bands: Vec<Image> = Vec::with_capacity(nb);
    for (k, b) in bands_in.iter().enumerate() {
        let cropped: std::borrow::Cow<'_, Image> = if let Some(c) = adv.crop {
            let mut sub = Image::zeros(c.width, c.height);
            for yy in 0..c.height {
                let src = &b.image.data[(c.y0 + yy) * w + c.x0..(c.y0 + yy) * w + c.x0 + c.width];
                sub.data[yy * c.width..(yy + 1) * c.width].copy_from_slice(src);
            }
            std::borrow::Cow::Owned(sub)
        } else {
            std::borrow::Cow::Borrowed(b.image)
        };
        let (d, bf) = downsample(&cropped, max_size);
        if k == 0 {
            f = bf;
        }
        let sky = sky_levels[k];
        let mut owned = d.into_owned();
        if sky != 0.0 {
            for v in &mut owned.data {
                *v -= sky;
            }
        }
        ds_bands.push(owned);
    }
    let (dw, dh) = (ds_bands[0].width, ds_bands[0].height);
    let npix = dw * dh;
    let (crop_x0, crop_y0) = adv.crop.map_or((0.0, 0.0), |c| (c.x0 as f64, c.y0 as f64));

    let mut eff_scales: Vec<f64> = bands_in.iter().map(|b| b.scale).collect();
    let raw_sky_sigmas: Vec<f64> = ds_bands
        .iter()
        .enumerate()
        .map(|(k, b)| match bands_in[k].known_sky_sigma {
            Some(s) if s.is_finite() && s >= 0.0 => s / (f as f64),
            _ => highpass_sky_sigma(b),
        })
        .collect();
    let mut sky_sigmas: Vec<f64> = raw_sky_sigmas.iter().zip(&eff_scales).map(|(&s, &sc)| s * sc).collect();

    // Fast path for classic 3-band Lupton when no advanced/chromatic options are enabled.
    let simple_mode = identity_3band
        && nb == 3
        && bit_depth == 8
        && adv.hue_range.is_none()
        && bands_in.iter().all(|b| b.hue_deg.is_none())
        && !adv.auto_sky
        && !adv.auto_stretch
        && adv.black_sigma.is_none()
        && !adv.psf_match_chroma
        && adv.hdr_diffuse_strength.is_none()
        && adv.hdr_highlight_rolloff.is_none()
        && adv.chroma_sigma.is_none()
        && adv.saturation.is_none()
        && adv.gamma.is_none()
        && adv.neutral_shadows.is_none()
        && adv.desaturate_cores.is_none()
        && adv.tame_halos.is_none()
        && !matches!(adv.white_balance, Some(WhiteBalance::Region { median_size: Some(m), .. }) if m > 1)
        && !matches!(adv.white_balance, Some(WhiteBalance::Stars { .. }));

    let q_over_s = q / stretch_value;
    let inv_q = 1.0 / q;

    if simple_mode {
        let mut wb_applied = adv.white_balance.is_some() && !matches!(adv.white_balance, Some(WhiteBalance::None));
        if let Some(ref wb) = adv.white_balance
            && !matches!(wb, WhiteBalance::None)
        {
            let mut meds = [0.0f64; 3];
            match *wb {
                WhiteBalance::None => unreachable!(),
                WhiteBalance::Color { .. } => {
                    let ms = resolved_color_mags.as_ref().unwrap();
                    for ch in 0..3 {
                        meds[ch] = 10f64.powf(-0.4 * ms[ch]);
                    }
                }
                WhiteBalance::Region { x, y, radius, .. } => {
                    let cx = (x - crop_x0) / f as f64;
                    let cy = (y - crop_y0) / f as f64;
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
                                    let v = ds_bands[ch].get(xx, yy) - minimum;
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
                    for ch in 0..3 {
                        let pos: Vec<f64> = ds_bands[ch].data.iter().map(|v| v - minimum).filter(|v| v.is_finite() && *v > 0.0).collect();
                        meds[ch] = nanpercentile(&pos, pq).unwrap_or(0.0);
                    }
                }
                WhiteBalance::Stars { .. } => unreachable!(),
            }
            if meds.iter().all(|&m| m > 0.0 && m.is_finite()) {
                let mean = (meds[0] + meds[1] + meds[2]) / 3.0;
                for ch in 0..3 {
                    let k = mean / meds[ch];
                    eff_scales[ch] *= k;
                    sky_sigmas[ch] *= k;
                }
            } else {
                wb_applied = false;
            }
        }
        let mut rgb = vec![0u8; npix * 3];
        rgb.par_chunks_mut(dw * 3).enumerate().for_each(|(row, out_row)| {
            let y = if origin == Origin::Lower { dh - 1 - row } else { row };
            let r0 = &ds_bands[0].data[y * dw..(y + 1) * dw];
            let r1 = &ds_bands[1].data[y * dw..(y + 1) * dw];
            let r2 = &ds_bands[2].data[y * dw..(y + 1) * dw];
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
        let (luma_percentiles, black_fraction, zero_fraction, saturated_fraction, display_sky_rms_dn) = rgb_luma_stats(&rgb, dw, dh);
        let diag = RgbDiagnostics {
            width: dw,
            height: dh,
            block_factor: f,
            num_bands: 3,
            bit_depth: 8,
            band_rgb_weights: cols,
            effective_scales: eff_scales,
            sky_levels,
            sky_sigmas,
            psf_sigmas_px: None,
            white_balance_applied: wb_applied,
            psf_match_applied: false,
            tamed_halo_count: 0,
            resolved_stretch: stretch_value,
            auto_stretch_applied: false,
            luma_percentiles,
            black_fraction,
            zero_fraction,
            saturated_fraction,
            display_sky_rms_dn,
        };
        return Ok((encode_png(dw, dh, &rgb)?, diag));
    }

    // Build finite-masked raw sky-subtracted planes before artistic `scales` so white balance
    // does not cancel caller-supplied tint factors (e.g. `scales: [0.96, 1.0, 1.04]`).
    let mut valid = vec![true; npix];
    for b in &ds_bands {
        for (i, &v) in b.data.iter().enumerate() {
            if !v.is_finite() {
                valid[i] = false;
            }
        }
    }
    let raw_bands: Vec<Image> = ds_bands
        .into_iter()
        .map(|mut b| {
            for (i, v) in b.data.iter_mut().enumerate() {
                if !valid[i] {
                    *v = 0.0;
                }
            }
            b
        })
        .collect();

    // Optional PSF-matching of chroma bands ONLY (before white balancing so core/wing bias does not leak into WB).
    let mut psf_sigmas_px: Option<Vec<f64>> = None;
    let mut psf_match_applied = false;
    let cbands_raw: Vec<Image> = if adv.psf_match_chroma {
        // Normalize each band by its 99.5th positive percentile solely for isolated-star detection
        // so bands with different throughput scales contribute equally.
        let mut lsel = Image::zeros(dw, dh);
        let mut lsel_sig = 0.0f64;
        for (k, b) in raw_bands.iter().enumerate() {
            let pos: Vec<f64> = b.data.iter().enumerate().filter(|&(i, &v)| valid[i] && v > minimum).map(|(_, &v)| v - minimum).collect();
            let norm = nanpercentile(&pos, 99.5).unwrap_or(1.0).max(1e-12);
            let inv_norm = 1.0 / norm;
            lsel_sig += (raw_sky_sigmas[k] * inv_norm).powi(2);
            for (i, &v) in b.data.iter().enumerate() {
                if valid[i] {
                    lsel.data[i] += (v - minimum).max(0.0) * inv_norm;
                }
            }
        }
        let lsel_sig = lsel_sig.sqrt();
        let mx = maximum_filter_2d(&lsel, 11);
        let lsel_valid: Vec<f64> = lsel.data.iter().enumerate().filter(|&(i, _)| valid[i]).map(|(_, &v)| v).collect();
        let (lo, hi) = nanpercentiles_pair(&lsel_valid, 99.0, 99.9).unwrap_or((0.0, 0.0));
        let is_isolated = |x: usize, y: usize, v: f64| -> bool {
            // Estimate local box-border background so isolation is invariant to additive sky/diffuse pedestals.
            let mut border = [0.0f64; 64];
            let mut nb_b = 0usize;
            for xx in (x - 8)..=(x + 8) {
                border[nb_b] = lsel.data[(y - 8) * dw + xx];
                nb_b += 1;
                border[nb_b] = lsel.data[(y + 8) * dw + xx];
                nb_b += 1;
            }
            for yy in (y - 7)..=(y + 7) {
                border[nb_b] = lsel.data[yy * dw + (x - 8)];
                nb_b += 1;
                border[nb_b] = lsel.data[yy * dw + (x + 8)];
                nb_b += 1;
            }
            let bg = select_percentile(&mut border[..nb_b], 50.0);
            let peak_above = v - bg;
            if !(peak_above > 0.0) {
                return false;
            }
            let thresh = bg + 0.5 * peak_above;
            let mut cnt = 0usize;
            for yy in (y - 8)..=(y + 8) {
                let row = &lsel.data[yy * dw + (x - 8)..yy * dw + (x + 9)];
                for &rv in row {
                    if rv > thresh {
                        cnt += 1;
                        if cnt >= 25 {
                            return false;
                        }
                    }
                }
            }
            true
        };
        let mut iso = Vec::new();
        if dw > 16 && dh > 16 && hi > lo && lo > 0.0 {
            for y in 8..(dh - 8) {
                for x in 8..(dw - 8) {
                    let idx = y * dw + x;
                    let v = lsel.data[idx];
                    if valid[idx] && v == mx.data[idx] && v > lo && v < hi && is_isolated(x, y, v) {
                        iso.push((x, y));
                    }
                }
            }
        }
        // Fallback when extended light or a bright foreground halo covers >1% of a smaller frame:
        // select isolated 11x11 local maxima cleanly above 10 sigma of the sky noise.
        if iso.len() < 5 && dw > 16 && dh > 16 {
            let floor = (10.0 * lsel_sig).max(1e-9);
            let mut cand: Vec<(usize, usize, f64)> = Vec::new();
            for y in 8..(dh - 8) {
                for x in 8..(dw - 8) {
                    let idx = y * dw + x;
                    let v = lsel.data[idx];
                    if valid[idx] && v == mx.data[idx] && v > floor && is_isolated(x, y, v) {
                        cand.push((x, y, v));
                    }
                }
            }
            if cand.len() >= 5 {
                let mut pvs: Vec<f64> = cand.iter().map(|c| c.2).collect();
                let hi_pk = if cand.len() > 20 { select_percentile(&mut pvs, 98.0) } else { f64::INFINITY };
                iso = cand.into_iter().filter(|c| c.2 <= hi_pk).map(|(x, y, _)| (x, y)).collect();
            }
        }
        // Deterministically stride down to at most 3000 stars spanning the whole frame.
        if iso.len() > 3000 {
            let step = iso.len() / 3000;
            iso = iso.into_iter().step_by(step).take(3000).collect();
        }
        if iso.len() >= 5 {
            let sigs: Option<Vec<f64>> = raw_bands.iter().map(|b| measure_psf_sigma_from_peaks(b, &iso)).collect();
            if let Some(sigs) = sigs {
                let s_max = sigs.iter().copied().fold(0.0f64, f64::max);
                let mut blurred = Vec::with_capacity(nb);
                for (k, b) in raw_bands.iter().enumerate() {
                    let add_sig = (s_max * s_max - sigs[k] * sigs[k]).max(0.0).sqrt();
                    if add_sig > 0.05 {
                        blurred.push(artpop_core::psf::gaussian_blur(b, add_sig)?);
                    } else {
                        blurred.push(b.clone());
                    }
                }
                psf_sigmas_px = Some(sigs);
                psf_match_applied = true;
                blurred
            } else {
                raw_bands.clone()
            }
        } else {
            raw_bands.clone()
        }
    } else {
        raw_bands.clone()
    };

    // White balancing measured on (optionally PSF-matched) raw sky-subtracted bands,
    // multiplying into caller-supplied `eff_scales` so artistic tints in `scales` are preserved.
    let mut wb_applied = adv.white_balance.is_some() && !matches!(adv.white_balance, Some(WhiteBalance::None));
    if let Some(ref wb) = adv.white_balance
        && !matches!(wb, WhiteBalance::None)
    {
        let ratios: Option<Vec<f64>> = match *wb {
            WhiteBalance::None => unreachable!(),
            WhiteBalance::Color { .. } => {
                let rats: Vec<f64> = resolved_color_mags.as_ref().unwrap().iter().map(|&m| 10f64.powf(-0.4 * m)).collect();
                if rats.iter().all(|&r| r > 0.0 && r.is_finite()) { Some(rats) } else { None }
            }
            WhiteBalance::Region { x, y, radius, median_size } => {
                let cx = (x - crop_x0) / f as f64;
                let cy = (y - crop_y0) / f as f64;
                let r = (radius / f as f64).max(1.0);
                let r2 = r * r;
                let x0 = (cx - r).floor().max(0.0) as usize;
                let x1 = ((cx + r).ceil() as usize + 1).min(dw);
                let y0 = (cy - r).floor().max(0.0) as usize;
                let y1 = ((cy + r).ceil() as usize + 1).min(dh);
                let med_sz = median_size.unwrap_or(1);
                if x1 <= x0 || y1 <= y0 {
                    None
                } else if med_sz > 1 {
                    // Rector / render_pretty.py: median-filter bounding box first to reject bright giants,
                    // then balance total unresolved light flux ratios inside the circle.
                    let bw = x1 - x0;
                    let bh = y1 - y0;
                    let mut sm: Vec<Image> = Vec::with_capacity(nb);
                    for cb in &cbands_raw {
                        let mut sub = Image::zeros(bw, bh);
                        for yy in 0..bh {
                            let src = &cb.data[(y0 + yy) * dw + x0..(y0 + yy) * dw + x1];
                            let dst = &mut sub.data[yy * bw..(yy + 1) * bw];
                            for (d, &s) in dst.iter_mut().zip(src) {
                                *d = s - minimum;
                            }
                        }
                        sm.push(median_filter_2d(&sub, med_sz));
                    }
                    let mut sums = vec![0.0f64; nb];
                    let mut tot_sum = 0.0f64;
                    for yy in 0..bh {
                        let dy = (y0 + yy) as f64 - cy;
                        for xx in 0..bw {
                            let dx = (x0 + xx) as f64 - cx;
                            let gidx = (y0 + yy) * dw + (x0 + xx);
                            if valid[gidx] && dx * dx + dy * dy <= r2 {
                                let lidx = yy * bw + xx;
                                for k in 0..nb {
                                    let v = sm[k].data[lidx];
                                    sums[k] += v;
                                    tot_sum += v;
                                }
                            }
                        }
                    }
                    if tot_sum > 0.0 && sums.iter().all(|&s| s > 0.0 && s.is_finite()) {
                        Some(sums.into_iter().map(|s| s / tot_sum).collect())
                    } else {
                        None
                    }
                } else {
                    let mut meds = vec![0.0f64; nb];
                    for k in 0..nb {
                        let mut vals = Vec::new();
                        for yy in y0..y1 {
                            let dy = yy as f64 - cy;
                            for xx in x0..x1 {
                                let dx = xx as f64 - cx;
                                let idx = yy * dw + xx;
                                if valid[idx] && dx * dx + dy * dy <= r2 {
                                    vals.push(cbands_raw[k].data[idx] - minimum);
                                }
                            }
                        }
                        let med = nanpercentile(&vals, 50.0).unwrap_or(0.0);
                        meds[k] = if med > 0.0 { med } else { vals.iter().copied().filter(|v| *v > 0.0).sum::<f64>() / vals.len().max(1) as f64 };
                    }
                    if meds.iter().all(|&m| m > 0.0 && m.is_finite()) { Some(meds) } else { None }
                }
            }
            WhiteBalance::Stars { percentile_low, percentile_high } => {
                // Typical-star peak color measured on PSF-matched chroma bands (`render_pretty.py --wb stars`).
                // Normalize temporarily by 99.5th percentile for star-peak detection so bands with very
                // different flux zero points don't dominate `tot`, then compute true raw median peak ratios.
                let mut tot_det = Image::zeros(dw, dh);
                let mut tot_raw = Image::zeros(dw, dh);
                for cb in &cbands_raw {
                    let pos: Vec<f64> = cb.data.iter().enumerate().filter(|&(i, &v)| valid[i] && v > minimum).map(|(_, &v)| v - minimum).collect();
                    let norm = nanpercentile(&pos, 99.5).unwrap_or(1.0).max(1e-12);
                    let inv_norm = 1.0 / norm;
                    for i in 0..npix {
                        let v = (cb.data[i] - minimum).max(0.0);
                        tot_raw.data[i] += v;
                        tot_det.data[i] += v * inv_norm;
                    }
                }
                let (_, tot_det_sig) = clipped_sky_sigma(&tot_det.data);
                let mx = maximum_filter_2d(&tot_det, 5);
                let mut peak_indices = Vec::new();
                let mut peak_vals = Vec::new();
                // Reject empty-sky noise maxima so sparse fields never white-balance on sky noise!
                for snr in [8.0, 4.0, 0.0] {
                    peak_indices.clear();
                    peak_vals.clear();
                    let floor = (snr * tot_det_sig).max(0.0);
                    for (i, &is_valid) in valid.iter().enumerate() {
                        let v = tot_det.data[i];
                        if is_valid && v > floor && tot_raw.data[i] > 0.0 && v == mx.data[i] {
                            peak_indices.push(i);
                            peak_vals.push(v);
                        }
                    }
                    if peak_vals.len() >= 5 {
                        break;
                    }
                }
                if peak_vals.len() >= 3 {
                    let (lo, hi) = nanpercentiles_pair(&peak_vals, percentile_low, percentile_high).unwrap_or((0.0, 0.0));
                    let sel: Vec<usize> = peak_indices.into_iter().filter(|&i| tot_det.data[i] >= lo && tot_det.data[i] <= hi).collect();
                    if sel.len() >= 3 {
                        let mut rats = vec![0.0f64; nb];
                        for k in 0..nb {
                            let mut fracs: Vec<f64> = sel.iter().map(|&i| (cbands_raw[k].data[i] - minimum).max(0.0) / tot_raw.data[i]).collect();
                            rats[k] = select_percentile(&mut fracs, 50.0);
                        }
                        if rats.iter().all(|&r| r > 0.0 && r.is_finite()) { Some(rats) } else { None }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            WhiteBalance::Percentile { q: pq } => {
                let mut meds = vec![0.0f64; nb];
                for k in 0..nb {
                    let pos: Vec<f64> = cbands_raw[k].data.iter().enumerate().filter(|&(i, &v)| valid[i] && v > minimum).map(|(_, &v)| v - minimum).collect();
                    meds[k] = nanpercentile(&pos, pq).unwrap_or(0.0);
                }
                if meds.iter().all(|&m| m > 0.0 && m.is_finite()) { Some(meds) } else { None }
            }
        };

        if let Some(rats) = ratios {
            let mean = rats.iter().sum::<f64>() / nb as f64;
            for k in 0..nb {
                let fac = mean / rats[k];
                eff_scales[k] *= fac;
                sky_sigmas[k] = raw_sky_sigmas[k] * eff_scales[k];
            }
        } else {
            wb_applied = false;
        }
    }

    // Apply final `eff_scales` and `minimum` floor to both sharp luminance bands and chroma bands.
    let scaled: Vec<Image> = raw_bands
        .into_iter()
        .enumerate()
        .map(|(k, mut b)| {
            let sc = eff_scales[k];
            for (i, v) in b.data.iter_mut().enumerate() {
                *v = if valid[i] { *v * sc - minimum } else { 0.0 };
            }
            b
        })
        .collect();
    let cbands: Vec<Image> = cbands_raw
        .into_iter()
        .enumerate()
        .map(|(k, mut b)| {
            let sc = eff_scales[k];
            for (i, v) in b.data.iter_mut().enumerate() {
                *v = if valid[i] { *v * sc - minimum } else { 0.0 };
            }
            b
        })
        .collect();

    // Build raw linear RGB from PSF-matched chroma bands and chromatic hue weights.
    let mut rgb_planes = [Image::zeros(dw, dh), Image::zeros(dw, dh), Image::zeros(dw, dh)];
    for k in 0..nb {
        let w_rgb = cols[k];
        let src = &cbands[k].data;
        for ch in 0..3 {
            let wc = w_rgb[ch];
            if wc != 0.0 {
                let dst = &mut rgb_planes[ch].data;
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d += v.max(0.0) * wc;
                }
            }
        }
    }

    // Luminance from ALL sharp (unblurred) bands: inverse-variance weighted when sky noise is well-behaved.
    let min_sig = sky_sigmas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_sig = sky_sigmas.iter().copied().fold(0.0f64, f64::max);
    let lum_wts: Vec<f64> = if min_sig > 0.0 && max_sig.is_finite() && (max_sig / min_sig) < 1e4 {
        let inv2: Vec<f64> = sky_sigmas.iter().map(|&s| 1.0 / (s * s)).collect();
        let sum_inv2: f64 = inv2.iter().sum();
        inv2.into_iter().map(|w| w / sum_inv2).collect()
    } else {
        vec![1.0 / nb as f64; nb]
    };
    let sig_l = sky_sigmas
        .iter()
        .zip(&lum_wts)
        .map(|(&s, &w)| (w * s).powi(2))
        .sum::<f64>()
        .sqrt();

    let mut lum_plane = Image::zeros(dw, dh);
    for (k, &wk) in lum_wts.iter().enumerate() {
        for (d, &v) in lum_plane.data.iter_mut().zip(&scaled[k].data) {
            *d += wk * v;
        }
    }

    // Noise-regularized LRGB chroma: (gauss(rgb) + eps/3) / (gauss(I) + eps/3) -> (1, 1, 1) where no signal.
    let mut i_plane = Image::zeros(dw, dh);
    for idx in 0..npix {
        i_plane.data[idx] = ((rgb_planes[0].data[idx] + rgb_planes[1].data[idx] + rgb_planes[2].data[idx]) * (1.0 / 3.0)).max(0.0);
    }
    let (num_planes, den_plane) = match adv.chroma_sigma {
        Some(sig) if sig > 0.0 => (
            [
                artpop_core::psf::gaussian_blur(&rgb_planes[0], sig)?,
                artpop_core::psf::gaussian_blur(&rgb_planes[1], sig)?,
                artpop_core::psf::gaussian_blur(&rgb_planes[2], sig)?,
            ],
            artpop_core::psf::gaussian_blur(&i_plane, sig)?,
        ),
        _ => (rgb_planes, i_plane),
    };
    let eps_third = sig_l.max(1e-12); // eps = 3 * sig_l => eps / 3 = sig_l
    let mut chroma = [vec![1.0f64; npix], vec![1.0f64; npix], vec![1.0f64; npix]];
    for (ch, c_plane) in chroma.iter_mut().enumerate() {
        let num = &num_planes[ch].data;
        for ((dst, &nv), &dv) in c_plane.iter_mut().zip(num).zip(&den_plane.data) {
            *dst = (nv.max(0.0) + eps_third) / (dv.max(0.0) + eps_third);
        }
    }

    // Optional Malin diffuse-light HDR compression (`Lw /= (1 + model / ref)^strength`).
    let mut lw = Image::zeros(dw, dh);
    for i in 0..npix {
        lw.data[i] = lum_plane.data[i].max(0.0);
    }
    if let Some(hdr_str) = adv.hdr_diffuse_strength
        && hdr_str > 0.0
    {
        let blk = if dw >= 16 && dh >= 16 { 4 } else { 1 };
        let sm = block_average(&lw, blk);
        let med_sz = (9usize.min(sm.width).min(sm.height) | 1).max(1);
        let med = median_filter_2d(&sm, med_sz);
        let model_sm = artpop_core::psf::gaussian_blur(&med, (hdr_scale / blk as f64).max(0.5))?;
        let model = zoom_bilinear(&model_sm, dw, dh);
        let m_valid: Vec<f64> = model.data.iter().enumerate().filter(|&(i, _)| valid[i]).map(|(_, &v)| v).collect();
        let ref_val = nanpercentile(&m_valid, hdr_ref_pct).unwrap_or(0.0).max(0.0);
        if ref_val > 0.0 && ref_val.is_finite() {
            let inv_ref = 1.0 / ref_val;
            for i in 0..npix {
                let m = model.data[i].max(0.0);
                lw.data[i] /= (1.0 + m * inv_ref).powf(hdr_str);
            }
        }
    }

    let black_offset = adv.black_sigma.unwrap_or(0.0) * sig_l;
    let (resolved_stretch, auto_stretch_applied) = if adv.auto_stretch {
        compute_auto_stretch(&lw.data, &valid, black_offset, sig_l, q, stretch_value)
    } else {
        (stretch_value, false)
    };
    let q_over_s = q / resolved_stretch;

    // Optional bright-star halo taming (`render_pretty.py --tame-halos`).
    let mut tamed_halo_count = 0usize;
    if let Some(ref th) = adv.tame_halos {
        let mut lc = Image::zeros(dw, dh);
        let inv_s = 1.0 / resolved_stretch;
        for i in 0..npix {
            lc.data[i] = (lum_plane.data[i].max(0.0) * inv_s).min(200.0);
        }
        let blk = if dw >= 16 && dh >= 16 { 4 } else { 1 };
        let sm = block_average(&lc, blk);
        let med_sz = (9usize.min(sm.width).min(sm.height) | 1).max(1);
        let bg_sm = artpop_core::psf::gaussian_blur(&median_filter_2d(&sm, med_sz), (40.0 / blk as f64).max(1.0))?;
        let bg = zoom_bilinear(&bg_sm, dw, dh);
        let mut b_map = artpop_core::psf::gaussian_blur(&lc, 8.0)?;
        for i in 0..npix {
            b_map.data[i] -= bg.data[i];
        }
        let pk_max = maximum_filter_2d(&b_map, 31.min(dw).min(dh) | 1);
        let mut peaks = Vec::new();
        for y in 0..dh {
            for x in 0..dw {
                let idx = y * dw + x;
                let bv = b_map.data[idx];
                if valid[idx] && bv > th.threshold && bv == pk_max.data[idx] {
                    peaks.push((x, y, bv));
                }
            }
        }
        tamed_halo_count = peaks.len();
        if !peaks.is_empty() {
            let mut tame = vec![0.0f64; npix];
            for (px, py, bv) in peaks {
                let rad = th.radius * (bv / th.threshold).sqrt();
                let r_int = (3.0 * rad).ceil() as isize;
                let xa = (px as isize - r_int).max(0) as usize;
                let xb = (px as isize + r_int + 1).min(dw as isize) as usize;
                let ya = (py as isize - r_int).max(0) as usize;
                let yb = (py as isize + r_int + 1).min(dh as isize) as usize;
                let inv_r2 = 1.0 / (rad * rad);
                for yy in ya..yb {
                    let dy = yy as f64 - py as f64;
                    let dy2 = dy * dy;
                    let row = &mut tame[yy * dw + xa..yy * dw + xb];
                    for (j, dst) in row.iter_mut().enumerate() {
                        let dx = (xa + j) as f64 - px as f64;
                        let val = (-(dx * dx + dy2) * inv_r2).exp();
                        if val > *dst {
                            *dst = val;
                        }
                    }
                }
            }
            for i in 0..npix {
                let factor = 1.0 - th.strength * tame[i];
                for ch in &mut chroma {
                    ch[i] = 1.0 + (ch[i] - 1.0) * factor;
                }
            }
        }
    }

    // Stretch luminance, apply neutral shadows / bright-core desaturation / Lupton clip / OKLab saturation.
    let rolloff = adv.hdr_highlight_rolloff;
    let inv_gamma = adv.gamma.map(|g| 1.0 / g);
    let shad = adv.neutral_shadows;
    let desat = adv.desaturate_cores;
    let sat = adv.saturation.unwrap_or(1.0);
    let use_oklab = (sat - 1.0).abs() > 1e-9;

    let mut rgb = vec![0u8; npix * 3];
    let mut rgb16: Vec<u8> = if bit_depth == 16 { vec![0u8; npix * 6] } else { Vec::new() };
    if bit_depth == 16 {
        rgb.par_chunks_mut(dw * 3)
            .zip(rgb16.par_chunks_mut(dw * 6))
            .enumerate()
            .for_each(|(row, (out_row, out16_row))| {
                let y = if origin == Origin::Lower { dh - 1 - row } else { row };
                let off = y * dw;
                for x in 0..dw {
                    let idx = off + x;
                    let o = x * 3;
                    let o16 = x * 6;
                    if !valid[idx] {
                        out_row[o..o + 3].fill(0);
                        out16_row[o16..o16 + 6].fill(0);
                        continue;
                    }
                    let xv = (lw.data[idx] - black_offset).max(0.0);
                    let mut lum = if xv > 0.0 { (xv * q_over_s).asinh() * inv_q } else { 0.0 };
                    if let Some(knee) = rolloff
                        && lum > knee
                    {
                        let span = (1.0 - knee).max(1e-6);
                        lum = knee + span * ((lum - knee) / span).tanh();
                    }
                    lum = lum.clamp(0.0, 1.0);
                    if let Some(ig) = inv_gamma {
                        lum = lum.powf(ig);
                    }
                    let mut wt = 1.0;
                    if let Some(sh) = shad {
                        let t = (lum / sh).clamp(0.0, 1.0);
                        wt *= t * t;
                    }
                    if let Some(dt) = desat {
                        let cd = ((lum - dt) / (1.0 - dt).max(1e-6)).clamp(0.0, 1.0).powf(1.3);
                        wt *= 1.0 - 0.9 * cd;
                    }
                    let c0 = 1.0 + (chroma[0][idx] - 1.0) * wt;
                    let c1 = 1.0 + (chroma[1][idx] - 1.0) * wt;
                    let c2 = 1.0 + (chroma[2][idx] - 1.0) * wt;
                    let p0 = (lum * c0).max(0.0);
                    let p1 = (lum * c1).max(0.0);
                    let p2 = (lum * c2).max(0.0);
                    let inv_m = 1.0 / p0.max(p1).max(p2).max(1.0);
                    let mut disp = [(p0 * inv_m).clamp(0.0, 1.0), (p1 * inv_m).clamp(0.0, 1.0), (p2 * inv_m).clamp(0.0, 1.0)];
                    if use_oklab {
                        disp = apply_oklab_saturation(disp, sat);
                    }
                    out_row[o] = (disp[0] * 255.0).round() as u8;
                    out_row[o + 1] = (disp[1] * 255.0).round() as u8;
                    out_row[o + 2] = (disp[2] * 255.0).round() as u8;
                    for ch in 0..3 {
                        let v16 = (disp[ch] * 65535.0).round().clamp(0.0, 65535.0) as u16;
                        let be = v16.to_be_bytes();
                        out16_row[o16 + ch * 2] = be[0];
                        out16_row[o16 + ch * 2 + 1] = be[1];
                    }
                }
            });
    } else {
        rgb.par_chunks_mut(dw * 3).enumerate().for_each(|(row, out_row)| {
            let y = if origin == Origin::Lower { dh - 1 - row } else { row };
            let off = y * dw;
            for x in 0..dw {
                let idx = off + x;
                let o = x * 3;
                if !valid[idx] {
                    out_row[o] = 0;
                    out_row[o + 1] = 0;
                    out_row[o + 2] = 0;
                    continue;
                }
                let xv = (lw.data[idx] - black_offset).max(0.0);
                let mut lum = if xv > 0.0 { (xv * q_over_s).asinh() * inv_q } else { 0.0 };
                if let Some(knee) = rolloff
                    && lum > knee
                {
                    let span = (1.0 - knee).max(1e-6);
                    lum = knee + span * ((lum - knee) / span).tanh();
                }
                lum = lum.clamp(0.0, 1.0);
                if let Some(ig) = inv_gamma {
                    lum = lum.powf(ig);
                }

                let mut wt = 1.0;
                if let Some(sh) = shad {
                    let t = (lum / sh).clamp(0.0, 1.0);
                    wt *= t * t;
                }
                if let Some(dt) = desat {
                    let cd = ((lum - dt) / (1.0 - dt).max(1e-6)).clamp(0.0, 1.0).powf(1.3);
                    wt *= 1.0 - 0.9 * cd;
                }
                let c0 = 1.0 + (chroma[0][idx] - 1.0) * wt;
                let c1 = 1.0 + (chroma[1][idx] - 1.0) * wt;
                let c2 = 1.0 + (chroma[2][idx] - 1.0) * wt;
                let p0 = (lum * c0).max(0.0);
                let p1 = (lum * c1).max(0.0);
                let p2 = (lum * c2).max(0.0);
                let inv_m = 1.0 / p0.max(p1).max(p2).max(1.0);
                let mut disp = [(p0 * inv_m).clamp(0.0, 1.0), (p1 * inv_m).clamp(0.0, 1.0), (p2 * inv_m).clamp(0.0, 1.0)];
                if use_oklab {
                    disp = apply_oklab_saturation(disp, sat);
                }
                out_row[o] = (disp[0] * 255.0).round() as u8;
                out_row[o + 1] = (disp[1] * 255.0).round() as u8;
                out_row[o + 2] = (disp[2] * 255.0).round() as u8;
            }
        });
    }

    let (luma_percentiles, black_fraction, zero_fraction, saturated_fraction, display_sky_rms_dn) = rgb_luma_stats(&rgb, dw, dh);
    let diag = RgbDiagnostics {
        width: dw,
        height: dh,
        block_factor: f,
        num_bands: nb,
        bit_depth,
        band_rgb_weights: cols,
        effective_scales: eff_scales,
        sky_levels,
        sky_sigmas,
        psf_sigmas_px,
        white_balance_applied: wb_applied,
        psf_match_applied,
        tamed_halo_count,
        resolved_stretch,
        auto_stretch_applied,
        luma_percentiles,
        black_fraction,
        zero_fraction,
        saturated_fraction,
        display_sky_rms_dn,
    };
    let png = if bit_depth == 16 { encode_png_16(dw, dh, &rgb16)? } else { encode_png(dw, dh, &rgb)? };
    Ok((png, diag))
}

/// Calibrate a scale-invariant Lupton asinh `stretch` from sky noise and signal percentiles
/// so any object/zero-point renders cleanly without manual trial-and-error.
fn compute_auto_stretch(lw: &[f64], valid: &[bool], black_offset: f64, sig_l: f64, q: f64, fallback: f64) -> (f64, bool) {
    let thresh = (4.0 * sig_l).max(0.0);
    let mut sig_pos = Vec::new();
    let mut all_pos = Vec::new();
    for (i, &v) in lw.iter().enumerate() {
        if !valid[i] || !v.is_finite() {
            continue;
        }
        let x = v - black_offset;
        if x > 0.0 {
            all_pos.push(x);
            if x > thresh {
                sig_pos.push(x);
            }
        }
    }
    let sample = if sig_pos.len() >= 16 {
        &mut sig_pos
    } else if !all_pos.is_empty() {
        &mut all_pos
    } else {
        return (fallback, false);
    };
    let p_mid = select_percentile(sample, 75.0);
    let p_hi = select_percentile(sample, 99.5);
    if !(p_hi > 0.0 && p_hi.is_finite()) {
        return (fallback, false);
    }
    let s_hi = p_hi * q / (0.88 * q).sinh().max(1e-12);
    let s_mid = if p_mid > 0.0 { p_mid * q / (0.30 * q).sinh().max(1e-12) } else { s_hi };
    let mut s = (s_mid * s_hi).sqrt();
    if sig_l > 0.0 && sig_l.is_finite() {
        let sky_floor = 14.0 * sig_l;
        if s < sky_floor {
            s = sky_floor;
        }
    }
    if s > 0.0 && s.is_finite() { (s, true) } else { (fallback, false) }
}

/// Fast 256-bin histogram summary of rendered sRGB perceptual luminance (`[p50, p90, p99, p99.9]`,
/// near-black fraction, exact pure-zero fraction, saturated fraction, and high-pass background sky RMS in DN)
/// for automated visual QA.
fn rgb_luma_stats(rgb: &[u8], width: usize, height: usize) -> ([f64; 4], f64, f64, f64, f64) {
    let mut hist = [0u64; 256];
    let n = (rgb.len() / 3) as u64;
    if n == 0 {
        return ([0.0; 4], 0.0, 0.0, 0.0, 0.0);
    }
    let mut zero_count = 0u64;
    for px in rgb.as_chunks::<3>().0 {
        if px[0] == 0 && px[1] == 0 && px[2] == 0 {
            zero_count += 1;
        }
        let y = (0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64).round().clamp(0.0, 255.0) as usize;
        hist[y] += 1;
    }
    let pct_dn = |q: f64| -> usize {
        let target = ((q / 100.0) * (n - 1) as f64).round() as u64;
        let mut acc = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            if acc > target {
                return i;
            }
        }
        255
    };
    let pct = |q: f64| pct_dn(q) as f64 / 255.0;
    let black = (hist[0] + hist[1] + hist[2]) as f64 / n as f64;
    let zero = zero_count as f64 / n as f64;
    let sat = (hist[253] + hist[254] + hist[255]) as f64 / n as f64;

    // 2D 5-point Laplacian MAD sky noise RMS in display DN (0..255) over the darkest 40%
    // of spatial tiles: tile-level selection avoids the single-pixel center-conditioning bias
    // (~25–33% underestimation), and MAD rejects galaxy edges when empty sky is clipped flat.
    let mut display_sky_rms_dn = 0.0f64;
    if width >= 3 && height >= 3 && rgb.len() == width * height * 3 {
        let mean_luma = |idx: usize| -> f64 {
            let o = idx * 3;
            (rgb[o] as f64 + rgb[o + 1] as f64 + rgb[o + 2] as f64) * (1.0 / 3.0)
        };
        let inv_sqrt20 = 1.0 / 20.0f64.sqrt();
        let b = 16usize.min(width / 2).min(height / 2);
        let (bx, by) = if b >= 3 { (width / b, height / b) } else { (0, 0) };
        let mut laps = Vec::new();
        if bx >= 2 && by >= 2 {
            let mut tiles: Vec<(f64, usize, usize)> = Vec::with_capacity(bx * by);
            for ty in 0..by {
                let y0 = ty * b;
                let y1 = (y0 + b).min(height);
                for tx in 0..bx {
                    let x0 = tx * b;
                    let x1 = (x0 + b).min(width);
                    let mut s = 0.0;
                    let mut cnt = 0usize;
                    for yy in y0..y1 {
                        let row = yy * width;
                        for xx in x0..x1 {
                            s += mean_luma(row + xx);
                            cnt += 1;
                        }
                    }
                    tiles.push((s / cnt.max(1) as f64, tx, ty));
                }
            }
            let keep = ((tiles.len() as f64 * 0.40).ceil() as usize).clamp(1, tiles.len());
            tiles.select_nth_unstable_by(keep - 1, |a, b| a.0.total_cmp(&b.0));
            let est_pix = keep * b * b;
            let stride = (est_pix / 500_000).max(1);
            laps.reserve(est_pix.min(500_000));
            let mut counter = 0usize;
            for &(_, tx, ty) in &tiles[..keep] {
                let y0 = (ty * b).max(1);
                let y1 = ((ty + 1) * b).min(height - 1);
                let x0 = (tx * b).max(1);
                let x1 = ((tx + 1) * b).min(width - 1);
                for y in y0..y1 {
                    let row = y * width;
                    for x in x0..x1 {
                        counter += 1;
                        if !counter.is_multiple_of(stride) {
                            continue;
                        }
                        let c = row + x;
                        let lc = mean_luma(c);
                        let lap = (mean_luma(c - width) + mean_luma(c + width) + mean_luma(c - 1) + mean_luma(c + 1) - 4.0 * lc) * inv_sqrt20;
                        laps.push(lap.abs());
                    }
                }
            }
        }
        if laps.is_empty() {
            for y in 1..height - 1 {
                let row = y * width;
                for x in 1..width - 1 {
                    let c = row + x;
                    let lc = mean_luma(c);
                    let lap = (mean_luma(c - width) + mean_luma(c + width) + mean_luma(c - 1) + mean_luma(c + 1) - 4.0 * lc) * inv_sqrt20;
                    laps.push(lap.abs());
                }
            }
        }
        if !laps.is_empty() {
            display_sky_rms_dn = 1.4826 * select_percentile(&mut laps, 50.0);
        }
    }
    ([pct(50.0), pct(90.0), pct(99.0), pct(99.9)], black, zero, sat, display_sky_rms_dn)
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

    #[test]
    fn oklab_saturation_roundtrips_and_desaturates_preserving_neutral_axis() {
        let samples = [[0.85, 0.45, 0.20], [0.20, 0.55, 0.90], [0.50, 0.50, 0.50], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
        for c in samples {
            let id = apply_oklab_saturation(c, 1.0);
            for ch in 0..3 {
                assert!((id[ch] - c[ch]).abs() < 1e-6, "roundtrip mismatch for {c:?}: {id:?}");
            }
        }
        // saturation = 0 collapses any color to neutral gray (R == G == B) with nonzero lightness.
        let gray = apply_oklab_saturation([0.9, 0.35, 0.15], 0.0);
        assert!((gray[0] - gray[1]).abs() < 1e-5 && (gray[1] - gray[2]).abs() < 1e-5, "{gray:?}");
        assert!(gray[0] > 0.4 && gray[0] < 0.7, "{gray:?}");
        // saturation > 1 increases color spread while keeping hue order R > G > B.
        let boosted = apply_oklab_saturation([0.7, 0.5, 0.35], 1.4);
        assert!(boosted[0] > boosted[1] && boosted[1] > boosted[2], "{boosted:?}");
        assert!((boosted[0] - boosted[2]) > (0.7 - 0.35));
    }

    #[test]
    fn chromatic_weights_normalize_white_across_roman_bands() {
        let dummy = Image::zeros(4, 4);
        let filters = ["F062", "F087", "F106", "F129", "F158", "F184"];
        let bands: Vec<BandInput<'_>> = filters
            .iter()
            .map(|f| BandInput { image: &dummy, scale: 1.0, wavelength_um: filter_wavelength_um(f), hue_deg: None, known_sky_sigma: None, label: Some(f) })
            .collect();
        let wts = compute_chromatic_weights(&bands, Some([240.0, 15.0]), false).unwrap();
        assert_eq!(wts.len(), 6);
        // Each RGB column must sum to 1.0 so equal flux across all bands renders neutral white.
        for ch in 0..3 {
            let s: f64 = wts.iter().map(|w| w[ch]).sum();
            assert!((s - 1.0).abs() < 1e-12, "column {ch} sum = {s}");
        }
        // Bluest band (F062) is blue-dominant; reddest (F184 at 15 deg) is warm amber-orange (R > G > B = 0).
        assert!(wts[0][2] > wts[0][0] && wts[0][2] > wts[0][1]);
        assert!(wts[5][0] > wts[5][1] && wts[5][1] > 0.0 && wts[5][2] == 0.0);
    }

    #[test]
    fn multiband_rgb_full_pipeline_psf_match_wb_hdr_and_halos() {
        // Synthesize a 128x128 crowded star field in 4 Roman bands with:
        // - constant sky pedestal (different per band)
        // - narrower blue PSF (sigma=1.2) vs wider red PSF (sigma=2.0)
        // - smooth unresolved core glow + isolated stars + 1 ultra-bright foreground halo star.
        let (w, h) = (128, 128);
        let mk_band = |sky: f64, scale: f64, sig: f64, halo_mult: f64| -> Image {
            let mut img = Image::zeros(w, h);
            let mut st = artpop_core::rng::Seed(77).stream("rgb_test", &[]);
            for y in 0..h {
                for x in 0..w {
                    // Mild sky noise + central diffuse cluster glow.
                    let dx = x as f64 - 64.0;
                    let dy = y as f64 - 64.0;
                    let glow = 40.0 * scale * (-(dx * dx + dy * dy) / (2.0 * 14.0 * 14.0)).exp();
                    let noise = (st.uniform() - 0.5) * 0.2 * scale;
                    img.data[y * w + x] = sky + glow + noise;
                }
            }
            // Add isolated medium-bright stars on a 4x4 grid away from borders & core.
            let inv2s2 = 0.5 / (sig * sig);
            for gy in 0..4 {
                for gx in 0..4 {
                    let sx = 16.0 + gx as f64 * 32.0;
                    let sy = 16.0 + gy as f64 * 32.0;
                    if (sx - 64.0).abs() < 20.0 && (sy - 64.0).abs() < 20.0 {
                        continue;
                    }
                    let amp = 250.0 * scale / (2.0 * std::f64::consts::PI * sig * sig);
                    for y in 0..h {
                        for x in 0..w {
                            let r2 = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                            if r2 < 64.0 {
                                img.data[y * w + x] += amp * (-r2 * inv2s2).exp();
                            }
                        }
                    }
                }
            }
            // Add one saturated bright foreground star with a broad colored halo at (24, 102).
            for y in 0..h {
                for x in 0..w {
                    let r2 = (x as f64 - 24.0).powi(2) + (y as f64 - 102.0).powi(2);
                    img.data[y * w + x] += 1200.0 * halo_mult * scale * (-r2 / (2.0 * 6.0 * 6.0)).exp();
                }
            }
            img
        };
        let b0 = mk_band(10.0, 0.8, 1.2, 1.0);
        let b1 = mk_band(15.0, 1.2, 1.5, 1.2);
        let b2 = mk_band(20.0, 1.6, 1.8, 1.5);
        let b3 = mk_band(25.0, 2.0, 2.0, 2.2);
        let bands = [
            BandInput { image: &b0, scale: 1.0, wavelength_um: filter_wavelength_um("F062"), hue_deg: None, known_sky_sigma: None, label: Some("F062") },
            BandInput { image: &b1, scale: 1.0, wavelength_um: filter_wavelength_um("F106"), hue_deg: None, known_sky_sigma: None, label: Some("F106") },
            BandInput { image: &b2, scale: 1.0, wavelength_um: filter_wavelength_um("F158"), hue_deg: None, known_sky_sigma: None, label: Some("F158") },
            BandInput { image: &b3, scale: 1.0, wavelength_um: filter_wavelength_um("F184"), hue_deg: None, known_sky_sigma: None, label: Some("F184") },
        ];
        let adv = RgbAdvancedOptions {
            hue_range: Some([240.0, 15.0]),
            auto_sky: true,
            auto_stretch: false,
            black_sigma: Some(0.5),
            psf_match_chroma: true,
            white_balance: Some(WhiteBalance::Stars { percentile_low: 20.0, percentile_high: 90.0 }),
            hdr_diffuse_strength: Some(0.6),
            hdr_diffuse_scale: Some(20.0),
            hdr_diffuse_ref_percentile: Some(95.0),
            hdr_highlight_rolloff: Some(0.75),
            chroma_sigma: Some(0.7),
            saturation: Some(1.3),
            gamma: Some(1.05),
            neutral_shadows: Some(0.12),
            desaturate_cores: Some(0.88),
            tame_halos: Some(HaloTaming { threshold: 10.0, radius: 18.0, strength: 0.85 }),
            ..Default::default()
        };
        let (png, diag) = render_multiband_rgb(&bands, false, 10.0, 12.0, 0.0, Origin::Lower, 256, &adv).unwrap();
        assert_eq!(&png[1..4], b"PNG");
        assert_eq!((diag.width, diag.height, diag.num_bands), (w, h, 4));
        assert!(diag.white_balance_applied);
        assert!(diag.psf_match_applied);
        let sigs = diag.psf_sigmas_px.unwrap();
        // Measured PSF widths must increase monotonically from blue (1.2 px) to red (2.0 px).
        assert!(sigs[3] > sigs[0] + 0.3, "measured psf sigmas: {sigs:?}");
        // Sky levels recovered accurately near [10, 15, 20, 25].
        for (got, want) in diag.sky_levels.iter().zip([10.0, 15.0, 20.0, 25.0]) {
            assert!((got - want).abs() < 1.0, "sky got={got} want={want}");
        }
        // Bright foreground star halo detected and tamed.
        assert!(diag.tamed_halo_count >= 1, "tamed_halo_count={}", diag.tamed_halo_count);
        // White balance brings scale-0.8..2.0 bands back into inverse balance (b0 boosted relative to b3).
        assert!(diag.effective_scales[0] > diag.effective_scales[3] * 1.5, "{:?}", diag.effective_scales);

        // Also test median-filtered Region white balance + artistic scale tint preservation.
        let tinted_bands = [
            BandInput { image: &b0, scale: 0.90, wavelength_um: filter_wavelength_um("F062"), hue_deg: None, known_sky_sigma: None, label: Some("F062") },
            BandInput { image: &b1, scale: 1.00, wavelength_um: filter_wavelength_um("F106"), hue_deg: None, known_sky_sigma: None, label: Some("F106") },
            BandInput { image: &b2, scale: 1.10, wavelength_um: filter_wavelength_um("F158"), hue_deg: None, known_sky_sigma: None, label: Some("F158") },
        ];
        let adv_reg = RgbAdvancedOptions {
            auto_sky: true,
            white_balance: Some(WhiteBalance::Region { x: 64.0, y: 64.0, radius: 14.0, median_size: Some(7) }),
            saturation: Some(1.2),
            ..Default::default()
        };
        let (_, d_reg) = render_multiband_rgb(&tinted_bands, true, 8.0, 10.0, 0.0, Origin::Lower, 256, &adv_reg).unwrap();
        assert!(d_reg.white_balance_applied);
        // Raw flux ratio b2/b0 is 2.0, so pure WB would make eff[0]/eff[2] = 2.0;
        // with caller scales 0.90 / 1.10, eff[0]/eff[2] should be ~2.0 * (0.90 / 1.10) ~= 1.636.
        let ratio = d_reg.effective_scales[0] / d_reg.effective_scales[2];
        assert!((ratio - 2.0 * 0.90 / 1.10).abs() < 0.25, "ratio={ratio}, eff={:?}", d_reg.effective_scales);

        // Verify auto_stretch is scale-invariant across 8 orders of magnitude of flux calibration.
        let scale_img = |img: &Image, k: f64| Image { width: img.width, height: img.height, data: img.data.iter().map(|v| v * k).collect() };
        let b0_lo = scale_img(&b0, 1e-4);
        let b1_lo = scale_img(&b1, 1e-4);
        let b2_lo = scale_img(&b2, 1e-4);
        let b0_hi = scale_img(&b0, 1e+4);
        let b1_hi = scale_img(&b1, 1e+4);
        let b2_hi = scale_img(&b2, 1e+4);
        let adv_auto = RgbAdvancedOptions {
            hue_range: Some([240.0, 15.0]),
            auto_sky: true,
            auto_stretch: true,
            black_sigma: Some(0.5),
            white_balance: Some(WhiteBalance::Percentile { q: 99.0 }),
            hdr_diffuse_strength: Some(0.5),
            hdr_diffuse_scale: Some(20.0),
            saturation: Some(1.2),
            neutral_shadows: Some(0.12),
            ..Default::default()
        };
        let bands_lo = [
            BandInput { image: &b0_lo, scale: 1.0, wavelength_um: filter_wavelength_um("F062"), hue_deg: None, known_sky_sigma: None, label: Some("F062") },
            BandInput { image: &b1_lo, scale: 1.0, wavelength_um: filter_wavelength_um("F106"), hue_deg: None, known_sky_sigma: None, label: Some("F106") },
            BandInput { image: &b2_lo, scale: 1.0, wavelength_um: filter_wavelength_um("F184"), hue_deg: None, known_sky_sigma: None, label: Some("F184") },
        ];
        let bands_hi = [
            BandInput { image: &b0_hi, scale: 1.0, wavelength_um: filter_wavelength_um("F062"), hue_deg: None, known_sky_sigma: None, label: Some("F062") },
            BandInput { image: &b1_hi, scale: 1.0, wavelength_um: filter_wavelength_um("F106"), hue_deg: None, known_sky_sigma: None, label: Some("F106") },
            BandInput { image: &b2_hi, scale: 1.0, wavelength_um: filter_wavelength_um("F184"), hue_deg: None, known_sky_sigma: None, label: Some("F184") },
        ];
        let (png_lo, d_lo) = render_multiband_rgb(&bands_lo, false, 10.0, 5.0, 0.0, Origin::Lower, 256, &adv_auto).unwrap();
        let (png_hi, d_hi) = render_multiband_rgb(&bands_hi, false, 10.0, 5.0, 0.0, Origin::Lower, 256, &adv_auto).unwrap();
        assert!(d_lo.auto_stretch_applied && d_hi.auto_stretch_applied);
        let stretch_ratio = d_hi.resolved_stretch / d_lo.resolved_stretch;
        assert!((stretch_ratio / 1e8 - 1.0).abs() < 1e-6, "stretch_ratio={stretch_ratio}");
        assert_eq!(png_lo, png_hi, "auto_stretch PNG should be bit-identical across 8 orders of magnitude of flux scale");
        assert!(d_lo.luma_percentiles[2] > 0.25 && d_lo.saturated_fraction < 0.05, "luma={:?} sat={}", d_lo.luma_percentiles, d_lo.saturated_fraction);

        // Verify WhiteBalance::Stars ignores asymmetric empty-sky noise peaks on sparse star fields.
        let mut s_b = Image::zeros(w, h);
        let mut s_g = Image::zeros(w, h);
        let mut s_r = Image::zeros(w, h);
        let mut rng_state = 0x1234_5678_9abc_def0u64;
        let mut next_n = || -> f64 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng_state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        };
        for i in 0..(w * h) {
            s_b.data[i] = 0.05 * next_n();
            s_g.data[i] = 0.15 * next_n();
            s_r.data[i] = 0.40 * next_n(); // 8x noisier red sky
        }
        // Place 20 genuine neutral-white stars (equal flux in B, G, R)
        for k in 0..20 {
            let sx = 14.0 + ((k * 23) % (w - 28)) as f64;
            let sy = 14.0 + ((k * 37) % (h - 28)) as f64;
            for y in 0..h {
                for x in 0..w {
                    let r2 = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                    if r2 < 25.0 {
                        let gval = 25.0 * (-r2 / (2.0 * 1.4 * 1.4)).exp();
                        s_b.data[y * w + x] += gval;
                        s_g.data[y * w + x] += gval;
                        s_r.data[y * w + x] += gval;
                    }
                }
            }
        }
        let sparse_bands = [
            BandInput { image: &s_b, scale: 1.0, wavelength_um: filter_wavelength_um("LSST_g"), hue_deg: None, known_sky_sigma: None, label: Some("LSST_g") },
            BandInput { image: &s_g, scale: 1.0, wavelength_um: filter_wavelength_um("LSST_r"), hue_deg: None, known_sky_sigma: None, label: Some("LSST_r") },
            BandInput { image: &s_r, scale: 1.0, wavelength_um: filter_wavelength_um("LSST_i"), hue_deg: None, known_sky_sigma: None, label: Some("LSST_i") },
        ];
        let adv_sparse = RgbAdvancedOptions {
            auto_sky: true,
            auto_stretch: true,
            white_balance: Some(WhiteBalance::Stars { percentile_low: 25.0, percentile_high: 90.0 }),
            ..Default::default()
        };
        let (_, d_sp) = render_multiband_rgb(&sparse_bands, false, 10.0, 5.0, 0.0, Origin::Lower, 256, &adv_sparse).unwrap();
        assert!(d_sp.white_balance_applied);
        // True stars are neutral white; scales must stay close to 1.0 (not skewed 5x by noisy red sky).
        for sc in &d_sp.effective_scales {
            assert!((sc - 1.0).abs() < 0.15, "sky noise corrupted star WB: {:?}", d_sp.effective_scales);
        }
        assert!(d_sp.zero_fraction <= d_sp.black_fraction + 1e-12);
        assert!(d_sp.display_sky_rms_dn >= 0.0 && d_sp.display_sky_rms_dn.is_finite());

        // Negative minimum preserves two-sided sky noise above zero (zero_fraction < black_fraction, display_sky_rms_dn > 0).
        let adv_noise = RgbAdvancedOptions {
            auto_sky: true,
            auto_stretch: false,
            black_sigma: Some(0.0),
            ..Default::default()
        };
        let (_, d_noise) = render_multiband_rgb(&sparse_bands, false, 5.0, 0.8, -0.15, Origin::Lower, 256, &adv_noise).unwrap();
        assert!(d_noise.display_sky_rms_dn > 0.5, "expected measurable sky noise RMS, got {}", d_noise.display_sky_rms_dn);
        assert!(d_noise.zero_fraction < 0.05, "expected low zero clipping with negative minimum, got {}", d_noise.zero_fraction);

        // Validation guardrails.
        assert!(render_multiband_rgb(&bands[..1], false, 8.0, 5.0, 0.0, Origin::Lower, 256, &RgbAdvancedOptions::default()).is_err());
        let bad_hue = RgbAdvancedOptions { hue_range: Some([0.0, 30.0]), ..Default::default() }; // zero blue component
        assert!(render_multiband_rgb(&bands, false, 8.0, 5.0, 0.0, Origin::Lower, 256, &bad_hue).is_err());
        let bad_med = RgbAdvancedOptions {
            white_balance: Some(WhiteBalance::Region { x: 48.0, y: 48.0, radius: 10.0, median_size: Some(8) }),
            ..Default::default()
        };
        assert!(render_multiband_rgb(&bands, false, 8.0, 5.0, 0.0, Origin::Lower, 256, &bad_med).is_err());
    }

    #[test]
    fn halo_immune_sky_sigma_unbiased_display_rms_color_wb_crop_and_16bit() {
        let (w, h) = (160, 160);
        let true_sigma = 0.05;
        let mut st = artpop_core::rng::Seed(99).stream("halo_noise", &[]);
        // Gaussian sky noise + huge smooth elliptical galaxy halo spanning the whole frame!
        let mk_halo = |amp: f64, st: &mut artpop_core::rng::Stream| -> Image {
            let mut img = Image::zeros(w, h);
            for y in 0..h {
                for x in 0..w {
                    let r = ((x as f64 - 80.0).hypot(y as f64 - 80.0) / 55.0).max(0.05);
                    let halo = amp * (-2.0 * r).exp();
                    let noise = st.normal() * true_sigma;
                    img.data[y * w + x] = halo + noise;
                }
            }
            img
        };
        let b = mk_halo(4.0, &mut st);
        let g = mk_halo(7.0, &mut st);
        let r = mk_halo(10.0, &mut st);

        // Old clipped_sky_sigma gets inflated ~4x+ by the broad halo; highpass_sky_sigma stays within 10%!
        let old_sig = clipped_sky_sigma(&r.data).1;
        let hp_sig = highpass_sky_sigma(&r);
        assert!(old_sig > 3.0 * true_sigma, "expected broad halo to inflate clipped_sky_sigma: {old_sig}");
        assert!((hp_sig - true_sigma).abs() / true_sigma < 0.10, "hp_sig={hp_sig} true={true_sigma}");

        // Exact known_sky_sigma scales cleanly with block_factor = 2.
        let bands = [
            BandInput { image: &b, scale: 1.0, wavelength_um: filter_wavelength_um("LSST_g"), hue_deg: None, known_sky_sigma: Some(true_sigma), label: Some("LSST_g") },
            BandInput { image: &g, scale: 1.0, wavelength_um: filter_wavelength_um("LSST_r"), hue_deg: None, known_sky_sigma: Some(true_sigma), label: Some("LSST_r") },
            BandInput { image: &r, scale: 1.0, wavelength_um: filter_wavelength_um("LSST_i"), hue_deg: None, known_sky_sigma: Some(true_sigma), label: Some("LSST_i") },
        ];
        let adv_none = RgbAdvancedOptions {
            white_balance: Some(WhiteBalance::None),
            auto_sky: false,
            auto_stretch: false,
            ..Default::default()
        };
        let (_, d_none) = render_multiband_rgb(&bands, false, 8.0, 2.0, 0.0, Origin::Lower, 80, &adv_none).unwrap();
        assert!(!d_none.white_balance_applied);
        assert_eq!(d_none.block_factor, 2);
        assert_eq!(d_none.effective_scales, vec![1.0, 1.0, 1.0]);
        assert!((d_none.sky_sigmas[0] - true_sigma / 2.0).abs() < 1e-12);

        // Physical Color white balance: both positional [0.95, 0.35, 0.0] and order-independent ByName map
        // scale g/i by 10^(0.4 * 0.95) regardless of whether bands are [g, r, i] or 3-band [red=i, green=r, blue=g]!
        let adv_color = RgbAdvancedOptions {
            white_balance: Some(WhiteBalance::Color { mags: ColorMags::Positional(vec![0.95, 0.35, 0.0]) }),
            auto_sky: false,
            auto_stretch: false,
            ..Default::default()
        };
        let (_, d_col) = render_multiband_rgb(&bands, false, 8.0, 2.0, 0.0, Origin::Lower, 160, &adv_color).unwrap();
        assert!(d_col.white_balance_applied);
        let ratio_gi = d_col.effective_scales[0] / d_col.effective_scales[2];
        let expected_gi = 10f64.powf(0.4 * 0.95);
        assert!((ratio_gi - expected_gi).abs() < 1e-12, "ratio_gi={ratio_gi} expected={expected_gi}");

        let by_name = std::collections::BTreeMap::from([
            ("LSST_g".to_string(), 0.95),
            ("LSST_r".to_string(), 0.35),
            ("LSST_i".to_string(), 0.0),
        ]);
        let bands_rgb_order = [bands[2], bands[1], bands[0]]; // [red=i, green=r, blue=g]
        let adv_named = RgbAdvancedOptions {
            white_balance: Some(WhiteBalance::Color { mags: ColorMags::ByName(by_name) }),
            auto_sky: false,
            auto_stretch: false,
            ..Default::default()
        };
        let (_, d_named) = render_multiband_rgb(&bands_rgb_order, true, 8.0, 2.0, 0.0, Origin::Lower, 160, &adv_named).unwrap();
        assert!(d_named.white_balance_applied);
        // In [red=i, green=r, blue=g] order, blue (index 2) / red (index 0) must equal 10^(0.4 * 0.95)!
        let ratio_b_r = d_named.effective_scales[2] / d_named.effective_scales[0];
        assert!((ratio_b_r - expected_gi).abs() < 1e-12, "ratio_b_r={ratio_b_r} expected={expected_gi}");

        // Crop + 16-bit PNG output.
        let adv_crop16 = RgbAdvancedOptions {
            white_balance: Some(WhiteBalance::None),
            crop: Some(CropRegion { x0: 40, y0: 50, width: 64, height: 48 }),
            bit_depth: Some(16),
            ..Default::default()
        };
        let (png16, d16) = render_multiband_rgb(&bands, false, 8.0, 2.0, 0.0, Origin::Lower, 1024, &adv_crop16).unwrap();
        assert_eq!((d16.width, d16.height, d16.bit_depth), (64, 48, 16));
        assert_eq!(&png16[1..4], b"PNG");
        // PNG IHDR chunk starts at byte 8 (4 len + 4 "IHDR" + 4 w + 4 h + 1 bit_depth -> byte 24).
        assert_eq!(png16[24], 16, "expected 16-bit PNG header");

        // Unbiased display_sky_rms_dn: pure Gaussian noise with sigma = 3.0 DN -> recovered within 6%!
        let (gw, gh) = (256, 256);
        let mut rgb_test = vec![0u8; gw * gh * 3];
        let mut st2 = artpop_core::rng::Seed(123).stream("dn_rms", &[]);
        for px in rgb_test.as_chunks_mut::<3>().0 {
            let v = (30.0 + st2.normal() * 3.0).round().clamp(0.0, 255.0) as u8;
            px[0] = v;
            px[1] = v;
            px[2] = v;
        }
        let (_, _, _, _, rms) = rgb_luma_stats(&rgb_test, gw, gh);
        assert!((rms - 3.0).abs() < 0.20, "display_sky_rms_dn={rms}, expected ~3.0");

        // Clipped flat sky (0 DN) with a bright patch -> display_sky_rms_dn == 0 (not inflated by patch edges!).
        let mut rgb_clip = vec![0u8; gw * gh * 3];
        for y in 96..160 {
            for x in 96..160 {
                let o = (y * gw + x) * 3;
                rgb_clip[o] = 200;
                rgb_clip[o + 1] = 200;
                rgb_clip[o + 2] = 200;
            }
        }
        let (_, _, _, _, rms_clip) = rgb_luma_stats(&rgb_clip, gw, gh);
        assert_eq!(rms_clip, 0.0, "flat clipped sky should report 0.0 DN, got {rms_clip}");
    }
}
