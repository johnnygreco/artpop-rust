//! PSF generation and import.

use crate::codec::{image_member, image_member_owned, read_image};
use crate::ops::image::load_psf;
use crate::types::{ArtifactInput, Quantity};
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::image::Image;
use artpop_core::psf::{Discretization, KernelOptions, Profile, kernel};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PsfKind {
    Gaussian,
    Moffat,
}

fn size41() -> usize {
    41
}
fn alpha() -> f64 {
    4.765
}
fn center() -> Discretization {
    Discretization::Center
}
fn factor() -> usize {
    10
}
fn rel_tol() -> f64 {
    1e-10
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildRequest {
    pub kind: PsfKind,
    /// FWHM in an angular unit (with pixel_scale_arcsec) or in `pixel`.
    pub fwhm: Quantity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_scale_arcsec: Option<f64>,
    /// Odd kernel width (ArtPop default 41).
    #[serde(default = "size41")]
    pub width: usize,
    #[serde(default = "size41")]
    pub height: usize,
    /// Moffat power index (Trujillo et al. 2001 default 4.765).
    #[serde(default = "alpha")]
    pub alpha: f64,
    #[serde(default = "center")]
    pub mode: Discretization,
    /// Oversampling factor for `oversample`.
    #[serde(default = "factor")]
    pub factor: usize,
    /// Relative tolerance of `integrate` quadrature (Moffat).
    #[serde(default = "rel_tol")]
    pub integration_rel_tol: f64,
    /// Optional number of telescope spider-vane diffraction spokes (`2..=16`, e.g. `4` for Hubble, `6` for JWST/Roman).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spider_vanes: Option<usize>,
    /// Fraction of total PSF flux placed in the diffraction spikes in `(0, 0.5)` (default `0.03` when `spider_vanes` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spider_fraction: Option<f64>,
    /// Orientation angle of the first diffraction spoke in degrees counterclockwise from +x (default `0.0`; e.g. `45.0` for diagonal Hubble spikes).
    #[serde(default)]
    pub spider_angle_deg: f64,
}

fn apply_spider_spikes(k: &mut Image, vanes: Option<usize>, frac: Option<f64>, angle_deg: f64, pointer: &str) -> Result<Option<Value>> {
    let Some(n_vanes) = vanes else {
        if frac.is_some() {
            return Err(Error::invalid(&format!("{pointer}/spider_fraction"), "spider_fraction requires spider_vanes to be set."));
        }
        return Ok(None);
    };
    if !(2..=16).contains(&n_vanes) {
        return Err(Error::invalid(&format!("{pointer}/spider_vanes"), "spider_vanes must be between 2 and 16 (e.g. 4 for Hubble, 6 for Roman/JWST)."));
    }
    let f = frac.unwrap_or(0.03);
    if !(f.is_finite() && f > 0.0 && f < 0.5) {
        return Err(Error::invalid(&format!("{pointer}/spider_fraction"), "spider_fraction must lie strictly in (0, 0.5)."));
    }
    if !angle_deg.is_finite() {
        return Err(Error::nonfinite(&format!("{pointer}/spider_angle_deg"), "spider_angle_deg must be finite."));
    }
    let (w, h) = (k.width, k.height);
    let (cx, cy) = ((w / 2) as f64, (h / 2) as f64);
    let r_max = cx.min(cy).max(4.0);
    let base_rad = angle_deg.to_radians();
    let angles: Vec<(f64, f64, bool)> = if n_vanes.is_multiple_of(2) {
        let half = n_vanes / 2;
        (0..half)
            .map(|m| {
                let th = base_rad + (m as f64) * std::f64::consts::PI / (half as f64);
                (th.cos(), th.sin(), true)
            })
            .collect()
    } else {
        (0..n_vanes)
            .map(|m| {
                let th = base_rad + (m as f64) * std::f64::consts::TAU / (n_vanes as f64);
                (th.cos(), th.sin(), false)
            })
            .collect()
    };
    let sig_t = 0.60f64;
    let inv_2sig2 = 0.5 / (sig_t * sig_t);
    let mut spikes = vec![0.0f64; w * h];
    let mut sp_sum = 0.0f64;
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let dx = x as f64 - cx;
            let r2 = dx * dx + dy * dy;
            if r2 < 0.25 {
                continue;
            }
            let r = r2.sqrt();
            let taper = (-(r / (r_max * 0.88)).powi(4)).exp();
            let radial = 1.0 / (1.0 + (r / 4.5).powf(1.55));
            let inner = 1.0 - (-r2 / (2.0 * 1.8 * 1.8)).exp();
            let mut acc = 0.0f64;
            for &(ca, sa, bidir) in &angles {
                let along = dx * ca + dy * sa;
                if bidir || along > 0.0 {
                    let perp = -dx * sa + dy * ca;
                    acc += (-perp * perp * inv_2sig2).exp();
                }
            }
            let v = acc * radial * taper * inner;
            spikes[y * w + x] = v;
            sp_sum += v;
        }
    }
    if sp_sum > 0.0 {
        let inv_sp = 1.0 / sp_sum;
        let core_sum = k.sum();
        let inv_core = if core_sum > 0.0 { 1.0 / core_sum } else { 1.0 };
        let mut tot = 0.0f64;
        for (dst, &sv) in k.data.iter_mut().zip(&spikes) {
            let v = (1.0 - f) * (*dst * inv_core) + f * (sv * inv_sp);
            *dst = v;
            tot += v;
        }
        if tot > 0.0 {
            let inv_t = 1.0 / tot;
            for dst in &mut k.data {
                *dst *= inv_t;
            }
        }
    }
    Ok(Some(json!({ "vanes": n_vanes, "fraction": f, "angle_deg": angle_deg })))
}

/// An inline analytic PSF build request OR an existing imported PSF artifact (`"sha256:..."` or `{"artifact_id": "..."}`).
/// Custom `Deserialize` branches on string / `artifact_id` so invalid fields keep exact JSON paths.
#[derive(Debug, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum PsfSpec {
    Artifact(ArtifactInput),
    Build(BuildRequest),
}

impl<'de> Deserialize<'de> for PsfSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(deserializer)?;
        let is_artifact = v.is_string() || v.as_object().is_some_and(|m| m.contains_key("artifact_id"));
        if is_artifact {
            ArtifactInput::deserialize(v).map(PsfSpec::Artifact).map_err(serde::de::Error::custom)
        } else {
            BuildRequest::deserialize(v).map(PsfSpec::Build).map_err(serde::de::Error::custom)
        }
    }
}

/// Resolve an artifact or inline analytic PSF specification into `(psf_id, kernel, metadata)` and stage summary.
pub fn resolve_psf_spec(
    ctx: &Ctx,
    spec: PsfSpec,
    default_pixel_scale: Option<f64>,
    retain_psf: bool,
    pointer: &str,
    artifacts: &mut Vec<crate::store::ArtifactRef>,
) -> Result<((String, Image, Value), Value)> {
    match spec {
        PsfSpec::Artifact(a) => {
            let (k, meta) = load_psf(ctx, &a.artifact_id, &format!("{pointer}/artifact_id"))?;
            if let (Some(psf_ps), Some(geom_ps)) = (meta.get("pixel_scale_arcsec").and_then(Value::as_f64), default_pixel_scale)
                && psf_ps > 0.0
                && geom_ps > 0.0
                && ((psf_ps - geom_ps).abs() / geom_ps) > 0.02
            {
                ctx.warn(
                    "PSF_PIXEL_SCALE_MISMATCH",
                    format!(
                        "PSF {} pixel scale ({psf_ps:.5}\"/px) differs from source geometry ({geom_ps:.5}\"/px); use psf.transform (bin_factor) if this is an oversampled kernel.",
                        a.artifact_id
                    ),
                );
            }
            let stage = json!({ "psf_artifact_id": a.artifact_id, "width": k.width, "height": k.height, "kind": meta.get("kind") });
            Ok(((a.artifact_id, k, meta), stage))
        }
        PsfSpec::Build(mut p) => {
            if p.pixel_scale_arcsec.is_none() {
                p.pixel_scale_arcsec = default_pixel_scale;
            }
            let fwhm_pix = crate::units::fwhm_pixels(&p.fwhm, p.pixel_scale_arcsec, &format!("{pointer}/fwhm"))?;
            let profile = match p.kind {
                PsfKind::Gaussian => Profile::gaussian_from_fwhm(fwhm_pix),
                PsfKind::Moffat => Profile::moffat_from_fwhm(fwhm_pix, p.alpha),
            };
            if p.width as u64 * p.height as u64 > 25_000_000 {
                return Err(Error::new(ErrorCode::ResourceLimit, "PSF kernel is too large.").at(&format!("{pointer}/width")));
            }
            let opts = KernelOptions { mode: p.mode, factor: p.factor, rel_tol: p.integration_rel_tol, ..Default::default() };
            let (mut k, info) = kernel(&profile, p.width, p.height, &opts).map_err(|e| e.under(pointer))?;
            let spider = apply_spider_spikes(&mut k, p.spider_vanes, p.spider_fraction, p.spider_angle_deg, pointer)?;
            let (cx, cy) = (p.width / 2, p.height / 2);
            let meta = json!({
                "profile": profile,
                "kind": p.kind,
                "fwhm_pixels": fwhm_pix,
                "pixel_scale_arcsec": p.pixel_scale_arcsec,
                "mode": p.mode,
                "factor": p.factor,
                "width": p.width,
                "height": p.height,
                "origin": [cx, cy],
                "normalized": true,
                "prenormalization_sum": info.prenormalization_sum,
                "evaluations": info.evaluations,
                "spider": spider,
            });
            let peak = k.get(cx, cy);
            let sum = k.sum();
            let pid = if retain_psf {
                let r = ctx.put("psf", meta.clone(), vec![image_member_owned("kernel", k.clone(), "fraction")], vec![]).map_err(|e| e.under(pointer))?;
                let id = r.artifact_id.clone();
                artifacts.push(r);
                id
            } else {
                "ephemeral-psf".into()
            };
            let stage = json!({ "psf_artifact_id": pid, "fwhm_pixels": fwhm_pix, "profile": profile, "prenormalization_sum": info.prenormalization_sum, "peak": peak, "sum": sum, "spider": spider });
            Ok(((pid, k, meta), stage))
        }
    }
}

pub fn build(ctx: &Ctx, req: BuildRequest) -> Result<OpOutput> {
    let fwhm_pix = crate::units::fwhm_pixels(&req.fwhm, req.pixel_scale_arcsec, "/fwhm")?;
    let profile = match req.kind {
        PsfKind::Gaussian => Profile::gaussian_from_fwhm(fwhm_pix),
        PsfKind::Moffat => Profile::moffat_from_fwhm(fwhm_pix, req.alpha),
    };
    if req.width as u64 * req.height as u64 > 25_000_000 {
        return Err(Error::new(ErrorCode::ResourceLimit, "PSF kernel is too large.").at("/width"));
    }
    let opts = KernelOptions { mode: req.mode, factor: req.factor, rel_tol: req.integration_rel_tol, ..Default::default() };
    let (mut k, info) = kernel(&profile, req.width, req.height, &opts)?;
    let spider = apply_spider_spikes(&mut k, req.spider_vanes, req.spider_fraction, req.spider_angle_deg, "")?;
    let (cx, cy) = (req.width / 2, req.height / 2);
    let meta = json!({
        "profile": profile,
        "kind": req.kind,
        "fwhm_pixels": fwhm_pix,
        "pixel_scale_arcsec": req.pixel_scale_arcsec,
        "mode": req.mode,
        "factor": req.factor,
        "width": req.width,
        "height": req.height,
        "origin": [cx, cy],
        "normalized": true,
        "prenormalization_sum": info.prenormalization_sum,
        "evaluations": info.evaluations,
        "spider": spider,
    });
    let r = ctx.put("psf", meta, vec![image_member("kernel", &k, "fraction")], vec![])?;
    Ok(OpOutput::new(json!({ "psf_artifact_id": r.artifact_id, "fwhm_pixels": fwhm_pix, "profile": profile, "prenormalization_sum": info.prenormalization_sum, "peak": k.get(cx, cy), "sum": k.sum(), "spider": spider })).with(r))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitsInput {
    pub path: String,
    #[serde(default)]
    pub hdu: Option<usize>,
    #[serde(default)]
    pub extname: Option<String>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportRequest {
    #[serde(default)]
    pub fits: Option<FitsInput>,
    #[serde(default)]
    pub image: Option<ArtifactInput>,
    /// Small inline kernel `values_yx[y][x]`.
    #[serde(default)]
    pub values_yx: Option<Vec<Vec<f64>>>,
    /// Divide by the kernel sum (must be well away from zero).
    #[serde(default = "yes")]
    pub normalize: bool,
    /// Allow negative kernel values (generic image convolution only).
    #[serde(default)]
    pub allow_signed: bool,
}

/// Parse a numeric FITS header card value (e.g. `PIXELSCL= 0.11 / comment`).
fn parse_fits_card_f64(cards: &[String], key: &str) -> Option<f64> {
    for card in cards {
        let Some((lhs, rhs)) = card.split_once('=') else { continue };
        if lhs.trim().eq_ignore_ascii_case(key) {
            let val = rhs.split('/').next().unwrap_or("").trim();
            if let Ok(v) = val.parse::<f64>()
                && v.is_finite()
            {
                return Some(v);
            }
        }
    }
    None
}

pub fn import(ctx: &Ctx, req: ImportRequest) -> Result<OpOutput> {
    let (img, source, pixel_scale_arcsec, oversamp): (Image, Value, Option<f64>, Option<f64>) = match (&req.fits, &req.image, &req.values_yx) {
        (Some(f), None, None) => {
            let p = ctx.read_path(&f.path, "/fits/path")?;
            let r = artpop_io::fits::read_image(&p, f.hdu, f.extname.as_deref()).map_err(|e| e.at("/fits"))?;
            let ps = parse_fits_card_f64(&r.cards, "PIXELSCL").filter(|&v| v > 0.0);
            let os = parse_fits_card_f64(&r.cards, "OVERSAMP").filter(|&v| v > 0.0);
            (r.image, json!({ "fits": p, "hdu": r.hdu_index, "image_type": r.image_type }), ps, os)
        }
        (None, Some(a), None) => {
            let l = ctx.store().load(&a.artifact_id, "/image/artifact_id", &["image", "psf"])?;
            let member = if l.manifest.kind == "psf" { "kernel" } else { "image" };
            let ps = l.manifest.metadata.get("pixel_scale_arcsec").and_then(Value::as_f64);
            let os = l.manifest.metadata.get("oversamp").and_then(Value::as_f64);
            (read_image(&l, member)?, json!({ "artifact_id": a.artifact_id }), ps, os)
        }
        (None, None, Some(rows)) => {
            let h = rows.len();
            let w = rows.first().map_or(0, |r| r.len());
            if h == 0 || w == 0 || rows.iter().any(|r| r.len() != w) {
                return Err(Error::new(ErrorCode::ShapeMismatch, "values_yx must be a nonempty rectangular array.").at("/values_yx"));
            }
            (Image::new(w, h, rows.iter().flatten().copied().collect())?, json!({ "inline": true }), None, None)
        }
        _ => return Err(Error::invalid("", "Give exactly one of fits, image, or values_yx.")),
    };
    artpop_core::error::require_finite(&img.data, "/psf", "PSF")?;
    if !req.allow_signed && img.data.iter().any(|v| *v < 0.0) {
        return Err(Error::invalid("/allow_signed", "The PSF has negative values; set allow_signed for generic (non-physical) convolution."));
    }
    let sum = img.sum();
    let k = if req.normalize {
        if sum.abs() < 1.0 / 100.0 {
            return Err(Error::invalid("/normalize", "The kernel sum is too close to zero to normalize.").with_details(json!({ "sum": sum })));
        }
        Image { data: img.data.iter().map(|v| v / sum).collect(), ..img }
    } else {
        img
    };
    if k.width % 2 == 0 || k.height % 2 == 0 {
        ctx.warn("EVEN_KERNEL", "Even-sized kernels are centered at index size/2 (Astropy convention); odd sizes avoid half-pixel shifts.");
    }
    let meta = json!({
        "kind": "empirical",
        "width": k.width,
        "height": k.height,
        "origin": [k.width / 2, k.height / 2],
        "pixel_scale_arcsec": pixel_scale_arcsec,
        "oversamp": oversamp,
        "normalized": req.normalize,
        "prenormalization_sum": sum,
        "signed": k.data.iter().any(|v| *v < 0.0),
        "source": source,
    });
    let r = ctx.put("psf", meta, vec![image_member("kernel", &k, "fraction")], req.image.iter().map(|a| a.artifact_id.clone()).collect())?;
    Ok(OpOutput::new(json!({
        "psf_artifact_id": r.artifact_id,
        "width": k.width,
        "height": k.height,
        "pixel_scale_arcsec": pixel_scale_arcsec,
        "oversamp": oversamp,
        "prenormalization_sum": sum,
    })).with(r))
}

fn one_usize() -> usize {
    1
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransformRequest {
    /// Existing PSF artifact (e.g. an imported NASA GSFC oversampled or detector PSF).
    pub psf: ArtifactInput,
    /// Optional explicit Gaussian blur sigma in input PSF pixels (mutually exclusive with `target_fwhm_pixels`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gaussian_blur_sigma_pixels: Option<f64>,
    /// Optional target post-binning Gaussian FWHM in output pixels (solves for detector/drizzle blur automatically).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_fwhm_pixels: Option<f64>,
    /// Integer block-sum downsampling factor (e.g. `8` for 8x oversampled -> native detector pixels).
    #[serde(default = "one_usize")]
    pub bin_factor: usize,
    /// Optional centered crop `[width, height]` applied after binning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop_size: Option<[usize; 2]>,
    /// Re-normalize the transformed kernel to unit sum (default true).
    #[serde(default = "yes")]
    pub normalize: bool,
}

pub fn transform(ctx: &Ctx, req: TransformRequest) -> Result<OpOutput> {
    if req.gaussian_blur_sigma_pixels.is_some() && req.target_fwhm_pixels.is_some() {
        return Err(Error::invalid("/target_fwhm_pixels", "Give at most one of gaussian_blur_sigma_pixels or target_fwhm_pixels."));
    }
    let l = ctx.store().load(&req.psf.artifact_id, "/psf/artifact_id", &["psf"])?;
    let src = read_image(&l, "kernel")?;
    let src_ps = l.manifest.metadata.get("pixel_scale_arcsec").and_then(Value::as_f64);
    let out_ps = src_ps.map(|ps| ps * req.bin_factor as f64);
    let (applied_sigma, mut k) = if let Some(target) = req.target_fwhm_pixels {
        let (sig, binned) = artpop_core::psf::solve_blur_sigma_for_fwhm(&src, target, req.bin_factor)?;
        if sig == 0.0 {
            let native = artpop_core::psf::measure_gaussian_fwhm_pix(&binned);
            ctx.warn(
                "TARGET_UNREACHABLE",
                format!("Input PSF native post-bin FWHM ({native:.3} px) already meets or exceeds target_fwhm_pixels ({target:.3} px); applied blur sigma = 0."),
            );
        }
        (sig, binned)
    } else {
        let sig = req.gaussian_blur_sigma_pixels.unwrap_or(0.0);
        let blurred = artpop_core::psf::gaussian_blur(&src, sig)?;
        (sig, artpop_core::psf::block_sum_bin(&blurred, req.bin_factor)?)
    };
    if let Some([cw, ch]) = req.crop_size {
        k = artpop_core::psf::center_crop(&k, cw, ch)?;
    }
    let sum = k.sum();
    if req.normalize {
        if sum.abs() < 1.0 / 100.0 {
            return Err(Error::invalid("/normalize", "Transformed kernel sum is too close to zero to normalize.").with_details(json!({ "sum": sum })));
        }
        for v in &mut k.data {
            *v /= sum;
        }
    }
    let measured_fwhm = artpop_core::psf::measure_gaussian_fwhm_pix(&k);
    if k.width.is_multiple_of(2) || k.height.is_multiple_of(2) {
        ctx.warn("EVEN_KERNEL", "Transformed kernel has even dimensions; crop to an odd size to avoid half-pixel shifts.");
    }
    let meta = json!({
        "kind": "transformed",
        "source_psf_artifact_id": req.psf.artifact_id,
        "gaussian_blur_sigma_pixels": applied_sigma,
        "bin_factor": req.bin_factor,
        "pixel_scale_arcsec": out_ps,
        "width": k.width,
        "height": k.height,
        "origin": [k.width / 2, k.height / 2],
        "normalized": req.normalize,
        "prenormalization_sum": sum,
        "measured_fwhm_pixels": measured_fwhm,
    });
    let r = ctx.put("psf", meta, vec![image_member("kernel", &k, "fraction")], vec![req.psf.artifact_id.clone()])?;
    Ok(OpOutput::new(json!({
        "psf_artifact_id": r.artifact_id,
        "width": k.width,
        "height": k.height,
        "pixel_scale_arcsec": out_ps,
        "applied_blur_sigma_pixels": applied_sigma,
        "measured_fwhm_pixels": measured_fwhm,
        "prenormalization_sum": sum,
    })).with(r))
}
