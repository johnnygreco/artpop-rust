//! Ideal and artificial observations.
//!
//! Artificial observations persist only the two independent planes
//! (`source_counts` and `raw_counts`) and declare `image`,
//! `expected_variance_counts`, `expected_variance_calibrated`, and optional
//! `observed_variance_estimator` as exact affine-derived members — cutting RAM,
//! disk I/O, and hashing by 60% while keeping every plane bit-identical on read
//! and export.

use crate::codec::{SourceLoad, image_member_owned, read_image, read_source_columns};
use crate::ops::Timings;
use crate::ops::dust::Backend;
use crate::ops::image::{SmoothBackend, SmoothUnits, render_smooth, render_smooth_components};
use crate::ops::imager::InstrumentSpec;
use crate::ops::psf::{PsfSpec, ResolvedPsf, resolve_psf_spec};
use crate::ops::source::source_mask;
use crate::recipe::RecipeSource;
use crate::store::{AffineTransform, Member};
use crate::types::{ArtifactInput, Selection};
use crate::{Ctx, OpOutput};
use artpop_core::convolve::{Boundary, Method};
use artpop_core::error::{Error, Result};
use artpop_core::image::{Image, InvalidPolicy, deposit};
use artpop_core::imager;
use artpop_core::spatial::Coordinates;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn zpt27() -> f64 {
    27.0
}
fn wrap() -> Boundary {
    Boundary::Wrap
}
fn auto() -> Method {
    Method::Auto
}
fn yes() -> bool {
    true
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdealRequest {
    pub source: ArtifactInput,
    pub bandpass: String,
    /// Existing PSF artifact (`"sha256:..."` or `{"artifact_id": "..."}`) OR inline analytic PSF (`{"kind": "moffat"|"gaussian"|"diffraction", ...}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psf: Option<PsfSpec>,
    #[serde(default = "zpt27")]
    pub output_zpt: f64,
    #[serde(default = "wrap")]
    pub boundary: Boundary,
    #[serde(default = "auto")]
    pub convolution_method: Method,
    /// Histogram bins (default: the source's coordinate convention).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub histogram_convention: Option<Coordinates>,
    /// Discrete stars to include (smooth light is included only with `all`).
    #[serde(default)]
    pub selection: Selection,
    #[serde(default = "yes")]
    pub include_smooth: bool,
    /// Where Sérsic, spiral and disk smooth light is evaluated: `cpu` (canonical f64), `gpu` (f32) or `auto`.
    #[serde(default, skip_serializing_if = "Backend::is_cpu")]
    pub smooth_backend: Backend,
}

/// Estimate the brightest individual PSF cutoff *before* adding diffuse
/// light. Multiple points in one detector pixel act as a single source.
pub(super) fn point_edge_signal(points: &Image, psf: &Image, meta: &Value, screened_peak: Option<f64>) -> f64 {
    if psf.width < 3 || psf.height < 3 {
        return 0.0;
    }
    // Native reference stamps can have a rotated boundary inside the
    // enclosing grid. Analytic and imported stamps use the array edges.
    let mut edge = meta["boundary_peak"].as_f64().unwrap_or_default();
    for (y, row) in psf.data.chunks_exact(psf.width).enumerate() {
        if y == 0 || y + 1 == psf.height {
            edge = row.iter().fold(edge, |m, v| m.max(v.abs()));
        } else {
            edge = edge.max(row[0].abs()).max(row[psf.width - 1].abs());
        }
    }
    if edge == 0.0 {
        return 0.0;
    }
    let peak = screened_peak.unwrap_or_else(|| points.data.iter().copied().fold(0.0, f64::max));
    peak * edge / psf.sum().abs()
}

pub(super) fn warn_psf_edge(ctx: &Ctx, band: &str, signal: f64, sky: f64, read_noise: f64) {
    let noise = (sky + read_noise * read_noise).sqrt();
    if noise > 0.0 && signal >= noise {
        ctx.warn("PSF_EDGE_VISIBLE", format!(
            "{band}: the brightest point-source pixel contributes up to {:.1} times the background RMS at the PSF boundary. Inspect bright stars for abrupt edges and use a wider kernel with measured or modeled wings.",
            signal / noise
        ));
    }
}

struct Rendered {
    point_edge_signal: f64,
    image: Image,
    stats: Value,
    smooth: Vec<Value>,
    convolution: Value,
    inputs: Vec<String>,
    timings: Timings,
}

/// Deposit `weights` of the selected inside stars, add smooth light, convolve.
#[allow(clippy::too_many_arguments)]
fn render(
    ctx: &Ctx,
    s: &crate::codec::SourceData,
    source_id: &str,
    weights: &[f64],
    selection: &Selection,
    convention: Option<Coordinates>,
    smooth_units: Option<&SmoothUnits>,
    backend: Backend,
    band: &str,
    psf: Option<&ResolvedPsf>,
    boundary: Boundary,
    method: Method,
) -> Result<Rendered> {
    use rayon::prelude::*;
    let mut timings = Timings::start();
    let sel = source_mask(ctx, s, selection, "/selection")?;
    let mask: Vec<bool> = (0..s.len()).into_par_iter().with_min_len(1 << 15).map(|i| s.inside[i] && sel.as_ref().is_none_or(|m| m[i])).collect();
    let marked_outside = (0..s.len()).into_par_iter().with_min_len(1 << 15).filter(|i| !s.inside[*i] && sel.as_ref().is_none_or(|m| m[*i])).count();
    let conv = convention.unwrap_or(s.geometry.coordinates);
    let (mut img, st) = deposit(conv, s.geometry.width, s.geometry.height, &s.x, &s.y, Some(weights), Some(&mask), InvalidPolicy::Error)?;
    let mut stats = serde_json::to_value(&st).unwrap();
    stats["marked_outside_excluded"] = json!(marked_outside);
    timings.lap("deposit");
    let edge = if st.deposited > 0 && ctx.operation == "observe.artificial" {
        psf.map_or(0.0, |p| point_edge_signal(&img, &p.kernel, &p.metadata, None))
    } else {
        0.0
    };
    let mut smooth = Vec::new();
    if let Some(units) = smooth_units {
        if selection.is_all() {
            let backend = SmoothBackend::new(backend, "/smooth_backend")?;
            smooth = render_smooth(&backend, ctx.store(), s, band, None, units, &mut img)?;
            backend.warn(ctx);
        } else if !s.smooth.is_empty() {
            ctx.warn("SMOOTH_EXCLUDED", "Smooth (unresolved) light is excluded for star selections.");
        }
    }
    timings.lap("smooth");
    let mut inputs = vec![source_id.to_string()];
    let convolution = match psf {
        Some(p) => p.apply(&mut img, boundary, method, &mut inputs)?,
        None => Value::Null,
    };
    timings.lap("convolve");
    Ok(Rendered { point_edge_signal: edge, image: img, stats, smooth, convolution, inputs, timings })
}

/// Streaming render directly from a [`RecipeSource`] (zero full star arrays in RAM),
/// using the same PSF and boundary rules as a materialized source.
#[allow(clippy::too_many_arguments)]
fn render_recipe(
    ctx: &Ctx,
    rs: &RecipeSource,
    source_id: &str,
    band: &str,
    weight_scale: f64,
    convention: Option<Coordinates>,
    smooth_units: Option<&SmoothUnits>,
    backend: Backend,
    psf: Option<&ResolvedPsf>,
    boundary: Boundary,
    method: Method,
) -> Result<Rendered> {
    let mut timings = Timings::start();
    let bi = rs.band_index(band, "/bandpass")?;
    let conv = convention.unwrap_or(rs.geometry.coordinates);
    let (mut img, st, marked_outside) = rs.deposit_streaming(
        Some(bi),
        Some(weight_scale),
        conv,
        rs.geometry.width,
        rs.geometry.height,
        None,
        ctx.exec.max_grid_pixels,
        InvalidPolicy::Error,
        Default::default(),
    )?;
    let mut stats = serde_json::to_value(&st).unwrap();
    stats["marked_outside_excluded"] = json!(marked_outside);
    let mut has_points = st.deposited > 0;
    if let Some(overlay) = &rs.render_overlay {
        let extra = overlay.observe(ctx, &rs.geometry, band, weight_scale, conv, &mut img)?;
        has_points |= extra.deposited > 0;
        stats["inline_stars"] = json!(extra);
    }
    timings.lap("deposit");
    let edge =
        if has_points && ctx.operation == "observe.artificial" { psf.map_or(0.0, |p| point_edge_signal(&img, &p.kernel, &p.metadata, None)) } else { 0.0 };
    let mut smooth = Vec::new();
    if let Some(units) = smooth_units {
        let backend = SmoothBackend::new(backend, "/smooth_backend")?;
        smooth = render_smooth_components(&backend, ctx.store(), &rs.smooth, &rs.geometry, band, None, units, &mut img)?;
        backend.warn(ctx);
    }
    timings.lap("smooth");
    let mut inputs = vec![source_id.to_string()];
    let convolution = match psf {
        Some(p) => p.apply(&mut img, boundary, method, &mut inputs)?,
        None => Value::Null,
    };
    timings.lap("convolve");
    Ok(Rendered { point_edge_signal: edge, image: img, stats, smooth, convolution, inputs, timings })
}

pub fn ideal(ctx: &Ctx, mut req: IdealRequest) -> Result<OpOutput> {
    req.smooth_backend.check("/smooth_backend")?;
    super::psf::bind_reference(&mut req.psf, &req.bandpass).map_err(|e| e.under("/psf"))?;
    let t0 = std::time::Instant::now();
    let mut extra_arts = Vec::new();
    let l = ctx.store().load(&req.source.artifact_id, "/source/artifact_id", &["source"])?;
    RecipeSource::check_replay_limits(&l, &ctx.exec, ctx.exec.max_memory_bytes, "/source/artifact_id")?;
    let recipe = RecipeSource::try_load(ctx.store(), &l)?;
    if req.selection.is_all()
        && let Some(rs) = &recipe
    {
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let resolved_psf = match req.psf.take() {
            Some(spec) => Some(resolve_psf_spec(ctx, spec, rs.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
            None => None,
        };
        let units = SmoothUnits::Flux { zpt: req.output_zpt };
        let r = render_recipe(
            ctx,
            rs,
            &req.source.artifact_id,
            &req.bandpass,
            10f64.powf(0.4 * req.output_zpt),
            req.histogram_convention,
            req.include_smooth.then_some(&units),
            req.smooth_backend,
            resolved_psf.as_ref(),
            req.boundary,
            req.convolution_method,
        )?;
        let mut out = finish_ideal(ctx, &req, r, load_ms, &rs.magnitude_system, &rs.geometry)?;
        out.artifacts.extend(extra_arts);
        return Ok(out);
    }
    let load = SourceLoad::for_render(&req.bandpass, &req.selection);
    let s = match recipe {
        Some(rs) => rs.materialize(&load, ctx.exec.max_grid_pixels)?,
        None => read_source_columns(&l, &load)?,
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let resolved_psf = match req.psf.take() {
        Some(spec) => Some(resolve_psf_spec(ctx, spec, s.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
        None => None,
    };
    let scale = 10f64.powf(0.4 * req.output_zpt);
    let band_mags = s.band_column(&req.bandpass, "/bandpass")?;
    let mut flux = artpop_core::mem::zeroed_f64(band_mags.len());
    {
        use rayon::prelude::*;
        flux.par_chunks_mut(artpop_core::mem::PAR_CHUNK).zip(band_mags.par_chunks(artpop_core::mem::PAR_CHUNK)).for_each(|(o, m)| {
            artpop_core::fastmath::pow10_neg04_scaled_slice(m, scale, o);
        });
    }
    let units = SmoothUnits::Flux { zpt: req.output_zpt };
    let r = render(
        ctx,
        &s,
        &req.source.artifact_id,
        &flux,
        &req.selection,
        req.histogram_convention,
        req.include_smooth.then_some(&units),
        req.smooth_backend,
        &req.bandpass,
        resolved_psf.as_ref(),
        req.boundary,
        req.convolution_method,
    )?;
    let mut out = finish_ideal(ctx, &req, r, load_ms, &s.magnitude_system, &s.geometry)?;
    out.artifacts.extend(extra_arts);
    Ok(out)
}

fn finish_ideal(ctx: &Ctx, req: &IdealRequest, r: Rendered, load_ms: f64, magnitude_system: &str, geometry: &crate::types::Geometry) -> Result<OpOutput> {
    let unit = format!("flux (zpt={})", req.output_zpt);
    let meta = json!({
        "kind": "ideal",
        "bandpass": req.bandpass,
        "zpt": req.output_zpt,
        "magnitude_system": magnitude_system,
        "unit": unit,
        "width": r.image.width,
        "height": r.image.height,
        "geometry": geometry,
        "histogram": r.stats,
        "smooth_components": r.smooth,
        "convolution": r.convolution,
        "boundary": req.boundary,
        "planes": { "image": unit },
    });
    let sum = r.image.sum();
    let (width, height) = (r.image.width, r.image.height);
    let mut timings = r.timings;
    timings.0.insert(0, ("load_source", load_ms));
    let a = ctx.put("observation", meta, vec![image_member_owned("image", r.image, &unit)], r.inputs)?;
    timings.lap("store");
    Ok(OpOutput::new(json!({ "observation_artifact_id": a.artifact_id, "bandpass": req.bandpass, "zpt": req.output_zpt, "width": width, "height": height, "image_sum": sum, "histogram": r.stats, "smooth_components": r.smooth, "timings_ms": timings.json() })).with(a))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArtificialRequest {
    pub source: ArtifactInput,
    pub instrument: InstrumentSpec,
    pub bandpass: String,
    pub exposure_s: f64,
    /// Constant sky surface brightness (mag/arcsec^2); omit for no sky.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_sb_mag_arcsec2: Option<f64>,
    /// Existing PSF artifact (`"sha256:..."` or `{"artifact_id": "..."}`) OR inline analytic PSF (`{"kind": "moffat"|"gaussian"|"diffraction", ...}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psf: Option<PsfSpec>,
    #[serde(default = "zpt27")]
    pub output_zpt: f64,
    #[serde(default = "wrap")]
    pub boundary: Boundary,
    #[serde(default = "auto")]
    pub convolution_method: Method,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub histogram_convention: Option<Coordinates>,
    #[serde(default)]
    pub selection: Selection,
    #[serde(default = "yes")]
    pub include_smooth: bool,
    /// Where Sérsic, spiral and disk smooth light is evaluated: `cpu` (canonical f64), `gpu` (f32) or `auto`.
    #[serde(default, skip_serializing_if = "Backend::is_cpu")]
    pub smooth_backend: Backend,
    /// Also store ArtPop's `raw_counts + read_noise^2` estimator (may be negative).
    #[serde(default)]
    pub include_observed_variance: bool,
    /// Store ArtPop's per-star magnitude error estimate.
    #[serde(default)]
    pub include_magnitude_errors: bool,
}

#[allow(clippy::too_many_arguments)]
fn finish_artificial(
    ctx: &Ctx,
    req: &ArtificialRequest,
    r: Rendered,
    load_ms: f64,
    magnitude_system: &str,
    geometry: &crate::types::Geometry,
    inst: &artpop_core::imager::Instrument,
    seed: artpop_core::rng::Seed,
    star_counts_for_errors: Option<&[f64]>,
) -> Result<OpOutput> {
    let ArtificialRequest { ref bandpass, exposure_s, sky_sb_mag_arcsec2, output_zpt, boundary, include_observed_variance, .. } = *req;
    let mut expected = r.image;
    let mut timings = r.timings;
    timings.0.insert(0, ("load_source", load_ms));
    let clamped = imager::sanitize_expected(&mut expected)?;
    let sky = match sky_sb_mag_arcsec2 {
        Some(sb) => inst.sb_to_counts_per_pixel(sb, bandpass, exposure_s, geometry.pixel_scale("/source/geometry")?)?,
        None => 0.0,
    };
    warn_psf_edge(ctx, bandpass, r.point_edge_signal, sky, inst.read_noise);
    let raw = imager::realize_counts(&expected, sky, inst.read_noise, seed, bandpass)?;
    timings.lap("noise");
    let cal = inst.calibration_factor(bandpass, exposure_s, output_zpt)?;
    let rn2 = inst.read_noise * inst.read_noise;
    let unit = format!("flux (zpt={output_zpt})");
    let (expected_sum, raw_sum) = rayon::join(|| expected.sum(), || raw.sum());
    let (width, height) = (expected.width, expected.height);
    let shape = vec![height, width];

    let mut planes = json!({
        "image": unit,
        "source_counts": "counts",
        "raw_counts": "counts",
        "expected_variance_counts": "counts^2",
        "expected_variance_calibrated": format!("({unit})^2"),
    });
    let mut extra = Vec::new();
    if include_observed_variance {
        extra.push(Member::derived_f64(
            "observed_variance_estimator",
            "raw_counts",
            shape.clone(),
            Some("counts^2"),
            AffineTransform { add1: rn2, add2: 0.0, mul: 1.0 },
        ));
        planes["observed_variance_estimator"] = json!("counts^2 (ArtPop var_image; not guaranteed positive)");
    }
    if let Some(counts) = star_counts_for_errors {
        let e = imager::magnitude_errors(counts, sky, inst.read_noise);
        extra.push(Member::column("star_mag_error", &e, Some("mag")));
        planes["star_mag_error"] = json!("mag per source star (ArtPop estimate; no PSF fitting/confusion)");
    }
    let meta = json!({
        "kind": "artificial",
        "bandpass": bandpass,
        "zpt": output_zpt,
        "magnitude_system": magnitude_system,
        "unit": unit,
        "exposure_s": exposure_s,
        "sky_sb_mag_arcsec2": sky_sb_mag_arcsec2,
        "sky_counts": sky,
        "calibration": cal,
        "read_noise": inst.read_noise,
        "instrument": inst,
        "width": width,
        "height": height,
        "geometry": geometry,
        "histogram": r.stats,
        "smooth_components": r.smooth,
        "convolution": r.convolution,
        "boundary": boundary,
        "negative_residuals_clamped": clamped,
        "noise": { "poisson": artpop_core::rng::POISSON_ALGORITHM, "normal": artpop_core::rng::NORMAL_ALGORITHM, "blocks": artpop_core::rng::BLOCK_ALGORITHM, "streams": ["observe.shot_noise/<band>/block<k>", "observe.read_noise/<band>/block<k>"] },
        "planes": planes,
    });
    timings.lap("planes");

    // Persist only the 2 independent planes; the other 3–4 planes are
    // exact IEEE affine transforms derived on demand.
    let mut members = vec![
        Member::derived_f64("image", "raw_counts", shape.clone(), Some(&unit), AffineTransform { add1: -sky, add2: 0.0, mul: cal }),
        image_member_owned("source_counts", expected, "counts"),
        image_member_owned("raw_counts", raw, "counts"),
        Member::derived_f64("expected_variance_counts", "source_counts", shape.clone(), Some("counts^2"), AffineTransform { add1: sky, add2: rn2, mul: 1.0 }),
        Member::derived_f64(
            "expected_variance_calibrated",
            "source_counts",
            shape,
            Some(&format!("({unit})^2")),
            AffineTransform { add1: sky, add2: rn2, mul: cal * cal },
        ),
    ];
    members.extend(extra);
    let a = ctx.put("observation", meta, members, r.inputs)?;
    timings.lap("store");

    let res = json!({
        "observation_artifact_id": a.artifact_id,
        "bandpass": bandpass,
        "zpt": output_zpt,
        "exposure_s": exposure_s,
        "sky_counts": sky,
        "calibration": cal,
        "read_noise": inst.read_noise,
        "width": width,
        "height": height,
        "expected_source_counts": expected_sum,
        "raw_counts_sum": raw_sum,
        "histogram": r.stats,
        "smooth_components": r.smooth,
        "planes": planes,
        "timings_ms": timings.json(),
    });
    Ok(OpOutput::new(res).with(a))
}

fn observation_instrument(ctx: &Ctx, req: &ArtificialRequest, magnitude_system: &str) -> Result<artpop_core::imager::Instrument> {
    let inst = req.instrument.build(ctx, "/instrument")?;
    if !inst.magnitude_system.eq_ignore_ascii_case(magnitude_system) && magnitude_system != "unspecified" {
        return Err(Error::new(
            artpop_core::ErrorCode::UnitMismatch,
            format!("Source magnitudes are {} but the instrument expects {}.", magnitude_system, inst.magnitude_system),
        )
        .at("/instrument/magnitude_system"));
    }
    artpop_core::error::require_positive(req.exposure_s, "/exposure_s", "Exposure time")?;
    Ok(inst)
}

pub fn artificial(ctx: &Ctx, mut req: ArtificialRequest) -> Result<OpOutput> {
    req.smooth_backend.check("/smooth_backend")?;
    super::psf::bind_reference(&mut req.psf, &req.bandpass).map_err(|e| e.under("/psf"))?;
    let t0 = std::time::Instant::now();
    let mut extra_arts = Vec::new();
    let l = ctx.store().load(&req.source.artifact_id, "/source/artifact_id", &["source"])?;
    RecipeSource::check_replay_limits(&l, &ctx.exec, ctx.exec.max_memory_bytes, "/source/artifact_id")?;
    let recipe = RecipeSource::try_load(ctx.store(), &l)?;
    if req.selection.is_all()
        && !req.include_magnitude_errors
        && let Some(rs) = &recipe
    {
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let resolved_psf = match req.psf.take() {
            Some(spec) => Some(resolve_psf_spec(ctx, spec, rs.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
            None => None,
        };
        rs.band_index(&req.bandpass, "/bandpass")?;
        let inst = observation_instrument(ctx, &req, &rs.magnitude_system)?;
        let scale = inst.mag_count_scale(&req.bandpass, req.exposure_s)?;
        let seed = ctx.seed()?;
        let units = SmoothUnits::Counts { instrument: &inst, exposure_s: req.exposure_s, zpt: req.output_zpt };
        let r = render_recipe(
            ctx,
            rs,
            &req.source.artifact_id,
            &req.bandpass,
            scale,
            req.histogram_convention,
            req.include_smooth.then_some(&units),
            req.smooth_backend,
            resolved_psf.as_ref(),
            req.boundary,
            req.convolution_method,
        )?;
        let mut out = finish_artificial(ctx, &req, r, load_ms, &rs.magnitude_system, &rs.geometry, &inst, seed, None)?;
        out.artifacts.extend(extra_arts);
        return Ok(out);
    }
    let load = SourceLoad::for_render(&req.bandpass, &req.selection);
    let s = match recipe {
        Some(rs) => rs.materialize(&load, ctx.exec.max_grid_pixels)?,
        None => read_source_columns(&l, &load)?,
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let resolved_psf = match req.psf.take() {
        Some(spec) => Some(resolve_psf_spec(ctx, spec, s.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
        None => None,
    };
    let band_mags = s.band_column(&req.bandpass, "/bandpass")?;
    let inst = observation_instrument(ctx, &req, &s.magnitude_system)?;
    let seed = ctx.seed()?;
    let counts = inst.mag_to_counts(band_mags, &req.bandpass, req.exposure_s)?;
    let units = SmoothUnits::Counts { instrument: &inst, exposure_s: req.exposure_s, zpt: req.output_zpt };
    let r = render(
        ctx,
        &s,
        &req.source.artifact_id,
        &counts,
        &req.selection,
        req.histogram_convention,
        req.include_smooth.then_some(&units),
        req.smooth_backend,
        &req.bandpass,
        resolved_psf.as_ref(),
        req.boundary,
        req.convolution_method,
    )?;
    let mut out =
        finish_artificial(ctx, &req, r, load_ms, &s.magnitude_system, &s.geometry, &inst, seed, req.include_magnitude_errors.then_some(counts.as_slice()))?;
    out.artifacts.extend(extra_arts);
    Ok(out)
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Cutout {
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectRequest {
    pub artifact_id: String,
    /// Metadata fields to return (default: all scalar metadata).
    #[serde(default)]
    pub fields: Vec<String>,
    /// Plane for statistics/cutout.
    #[serde(default)]
    pub plane: Option<String>,
    #[serde(default)]
    pub statistics: bool,
    /// Bounded cutout (at most 10,000 pixels).
    #[serde(default)]
    pub cutout: Option<Cutout>,
}

pub fn inspect(ctx: &Ctx, req: InspectRequest) -> Result<OpOutput> {
    let l = ctx.store().load(&req.artifact_id, "/artifact_id", &["observation"])?;
    let mut all = l.manifest.metadata.clone();
    if let Value::Object(m) = &mut all {
        m.insert("planes_available".into(), json!(l.manifest.members.iter().map(|x| &x.name).collect::<Vec<_>>()));
    }
    let mut out = crate::ops::pick(all, &req.fields, "/fields")?;
    if req.statistics || req.cutout.is_some() {
        let plane = req.plane.clone().unwrap_or_else(|| "image".into());
        let img = read_image(&l, &plane).map_err(|e| e.at("/plane"))?;
        if req.statistics {
            use rayon::prelude::*;
            let (min, max, neg) = img
                .data
                .par_chunks(artpop_core::mem::PAR_CHUNK)
                .map(|ch| {
                    let (mut mn, mut mx, mut ng) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
                    for &v in ch {
                        mn = mn.min(v);
                        mx = mx.max(v);
                        if v < 0.0 {
                            ng += 1;
                        }
                    }
                    (mn, mx, ng)
                })
                .reduce(|| (f64::INFINITY, f64::NEG_INFINITY, 0), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2));
            let sum = img.sum();
            let n = img.data.len() as f64;
            let mean = sum / n;
            let var: f64 = img.data.par_chunks(artpop_core::mem::PAR_CHUNK).map(|ch| ch.iter().map(|v| (v - mean).powi(2)).sum::<f64>()).sum::<f64>() / n;
            out[format!("statistics:{plane}")] = json!({ "min": min, "max": max, "sum": sum, "mean": mean, "std": var.sqrt(), "negative_pixels": neg });
        }
        if let Some(c) = &req.cutout {
            if c.width * c.height > 10_000 || c.x0 + c.width > img.width || c.y0 + c.height > img.height || c.width == 0 || c.height == 0 {
                return Err(Error::invalid("/cutout", "Cutouts must lie inside the image and contain at most 10,000 pixels."));
            }
            let rows: Vec<Vec<f64>> = (c.y0..c.y0 + c.height).map(|y| (c.x0..c.x0 + c.width).map(|x| img.get(x, y)).collect()).collect();
            out["cutout"] = json!({ "plane": plane, "x0": c.x0, "y0": c.y0, "values_yx": rows });
        }
    }
    Ok(OpOutput::new(out))
}
