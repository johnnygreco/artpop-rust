//! Ideal and artificial observations.
//!
//! Artificial observations persist only the two independent planes
//! (`source_counts` and `raw_counts`) and declare `image`,
//! `expected_variance_counts`, `expected_variance_calibrated`, and optional
//! `observed_variance_estimator` as exact affine-derived members — cutting RAM,
//! disk I/O, and hashing by 60% while keeping every plane bit-identical on read
//! and export.

use crate::codec::{SourceLoad, image_member_owned, load_source_with, read_image};
use crate::ops::Timings;
use crate::ops::image::{SmoothUnits, load_psf, render_smooth, render_smooth_components};
use crate::ops::imager::InstrumentSpec;
use crate::ops::psf::{PsfSpec, resolve_psf_spec};
use crate::ops::source::source_mask;
use crate::recipe::{PreparedSpatial, RecipeSource};
use crate::store::{AffineTransform, Member};
use crate::types::{ArtifactInput, Selection};
use crate::{Ctx, OpOutput};
use artpop_core::convolve::{self, Boundary, Method};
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
    /// Existing PSF artifact (`"sha256:..."` or `{"artifact_id": "..."}`) OR inline analytic PSF (`{"kind": "moffat"|"gaussian", ...}`).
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
}

struct Rendered {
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
    band: &str,
    psf: Option<(&str, &Image, &Value)>,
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
    let mut smooth = Vec::new();
    if let Some(units) = smooth_units {
        if selection.is_all() {
            smooth = render_smooth(ctx.store(), s, band, None, units, &mut img)?;
        } else if !s.smooth.is_empty() {
            ctx.warn("SMOOTH_EXCLUDED", "Smooth (unresolved) light is excluded for star selections.");
        }
    }
    timings.lap("smooth");
    let mut inputs = vec![source_id.to_string()];
    let mut convolution = Value::Null;
    if let Some((pid, k, kmeta)) = psf {
        let (out, info) = convolve::convolve(&img, k, boundary, method, true)?;
        img = out;
        convolution = json!({ "psf_artifact_id": pid, "info": info, "psf": kmeta });
        inputs.push(pid.to_string());
    }
    timings.lap("convolve");
    Ok(Rendered { image: img, stats, smooth, convolution, inputs, timings })
}

/// Streaming render directly from a [`RecipeSource`] (zero full star arrays in RAM),
/// optionally reusing a prebuilt spatial table and in-memory PSF kernel.
#[allow(clippy::too_many_arguments)]
fn render_recipe(
    ctx: &Ctx,
    rs: &RecipeSource,
    source_id: &str,
    band: &str,
    weight_scale: f64,
    convention: Option<Coordinates>,
    smooth_units: Option<&SmoothUnits>,
    psf: Option<(&str, &Image, &Value)>,
    psf_ref: &Option<ArtifactInput>,
    prebuilt_spatial: Option<&PreparedSpatial>,
    boundary: Boundary,
    method: Method,
) -> Result<Rendered> {
    let mut timings = Timings::start();
    let bi = rs.band_index(band, "/bandpass")?;
    let conv = convention.unwrap_or(rs.geometry.coordinates);
    let (mut img, st, marked_outside) = rs.deposit_streaming(Some(bi), Some(weight_scale), conv, rs.geometry.width, rs.geometry.height, prebuilt_spatial, ctx.exec.max_grid_pixels, InvalidPolicy::Error)?;
    let mut stats = serde_json::to_value(&st).unwrap();
    stats["marked_outside_excluded"] = json!(marked_outside);
    timings.lap("deposit");
    let mut smooth = Vec::new();
    if let Some(units) = smooth_units {
        smooth = render_smooth_components(ctx.store(), &rs.smooth, &rs.geometry, band, None, units, &mut img)?;
    }
    timings.lap("smooth");
    let mut inputs = vec![source_id.to_string()];
    let mut convolution = Value::Null;
    if let Some((pid, k, kmeta)) = psf {
        let (out, info) = convolve::convolve(&img, k, boundary, method, true)?;
        img = out;
        convolution = json!({ "psf_artifact_id": pid, "info": info, "psf": kmeta });
        inputs.push(pid.to_string());
    } else if let Some(p) = psf_ref {
        let (k, kmeta) = load_psf(ctx, &p.artifact_id, "/psf/artifact_id")?;
        if let (Some(psf_ps), Some(geom_ps)) = (kmeta.get("pixel_scale_arcsec").and_then(Value::as_f64), rs.geometry.pixel_scale_arcsec)
            && psf_ps > 0.0
            && geom_ps > 0.0
            && ((psf_ps - geom_ps).abs() / geom_ps) > 0.02
        {
            ctx.warn(
                "PSF_PIXEL_SCALE_MISMATCH",
                format!(
                    "PSF {} pixel scale ({psf_ps:.5}\"/px) differs from source geometry ({geom_ps:.5}\"/px); use psf.transform (bin_factor) if this is an oversampled kernel.",
                    p.artifact_id
                ),
            );
        }
        let (out, info) = convolve::convolve(&img, &k, boundary, method, true)?;
        img = out;
        convolution = json!({ "psf_artifact_id": p.artifact_id, "info": info, "psf": kmeta });
        inputs.push(p.artifact_id.clone());
    }
    timings.lap("convolve");
    Ok(Rendered { image: img, stats, smooth, convolution, inputs, timings })
}

/// In-memory output returned to `simulate.run` so FITS/PNG exports can run
/// directly from RAM without re-reading artifacts from disk.
pub struct InMemoryObservation {
    pub output: OpOutput,
    pub metadata: Value,
    pub unit: String,
    pub source_counts: Option<Image>,
    pub raw_counts: Option<Image>,
    pub ideal_image: Option<Image>,
    pub sky: f64,
    pub cal: f64,
    pub rn2: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn ideal_from_recipe(
    ctx: &Ctx,
    rs: &RecipeSource,
    source_id: &str,
    bandpass: &str,
    psf: Option<(&str, &Image, &Value)>,
    psf_ref: &Option<ArtifactInput>,
    prebuilt_spatial: Option<&PreparedSpatial>,
    output_zpt: f64,
    boundary: Boundary,
    method: Method,
    histogram_convention: Option<Coordinates>,
    include_smooth: bool,
    load_ms: f64,
    retain_artifact: bool,
    keep_in_memory: bool,
) -> Result<InMemoryObservation> {
    let scale = 10f64.powf(0.4 * output_zpt);
    let units = SmoothUnits::Flux { zpt: output_zpt };
    let r = render_recipe(ctx, rs, source_id, bandpass, scale, histogram_convention, include_smooth.then_some(&units), psf, psf_ref, prebuilt_spatial, boundary, method)?;
    let unit = format!("flux (zpt={output_zpt})");
    let meta = json!({
        "kind": "ideal",
        "bandpass": bandpass,
        "zpt": output_zpt,
        "magnitude_system": rs.magnitude_system,
        "unit": unit,
        "width": r.image.width,
        "height": r.image.height,
        "geometry": rs.geometry,
        "histogram": r.stats,
        "smooth_components": r.smooth,
        "convolution": r.convolution,
        "boundary": boundary,
        "planes": { "image": unit },
    });
    let sum = r.image.sum();
    let (width, height) = (r.image.width, r.image.height);
    let mut timings = r.timings;
    timings.0.insert(0, ("load_source", load_ms));
    let (obs_id, art_ref, ideal_image) = if retain_artifact {
        let mem_img = keep_in_memory.then(|| r.image.clone());
        let a = ctx.put("observation", meta.clone(), vec![image_member_owned("image", r.image, &unit)], r.inputs)?;
        timings.lap("store");
        (Some(a.artifact_id.clone()), Some(a), mem_img)
    } else {
        (None, None, Some(r.image))
    };
    let mut res = json!({ "observation_artifact_id": obs_id, "bandpass": bandpass, "zpt": output_zpt, "width": width, "height": height, "image_sum": sum, "histogram": r.stats, "smooth_components": r.smooth, "timings_ms": timings.json() });
    if obs_id.is_none() {
        res.as_object_mut().unwrap().remove("observation_artifact_id");
    }
    let mut out = OpOutput::new(res);
    if let Some(a) = art_ref {
        out = out.with(a);
    }
    Ok(InMemoryObservation { output: out, metadata: meta, unit, source_counts: None, raw_counts: None, ideal_image, sky: 0.0, cal: 1.0, rn2: 0.0 })
}

pub fn ideal(ctx: &Ctx, mut req: IdealRequest) -> Result<OpOutput> {
    let t0 = std::time::Instant::now();
    let mut extra_arts = Vec::new();
    if req.selection.is_all() {
        let l = ctx.store().load(&req.source.artifact_id, "/source/artifact_id", &["source"])?;
        if let Some(rs) = RecipeSource::try_load(&l)? {
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let resolved_psf = match req.psf.take() {
                Some(spec) => Some(resolve_psf_spec(ctx, spec, rs.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
                None => None,
            };
            let psf_tuple = resolved_psf.as_ref().map(|(id, k, m)| (id.as_str(), k, m));
            let mut out = ideal_from_recipe(
                ctx,
                &rs,
                &req.source.artifact_id,
                &req.bandpass,
                psf_tuple,
                &None,
                None,
                req.output_zpt,
                req.boundary,
                req.convolution_method,
                req.histogram_convention,
                req.include_smooth,
                load_ms,
                true,
                false,
            )?
            .output;
            out.artifacts.extend(extra_arts);
            return Ok(out);
        }
    }
    let s = load_source_with(ctx, &req.source.artifact_id, "/source/artifact_id", &SourceLoad::for_render(&req.bandpass, &req.selection))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let resolved_psf = match req.psf.take() {
        Some(spec) => Some(resolve_psf_spec(ctx, spec, s.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
        None => None,
    };
    let psf_tuple = resolved_psf.as_ref().map(|(id, k, m)| (id.as_str(), k, m));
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
    let r = render(ctx, &s, &req.source.artifact_id, &flux, &req.selection, req.histogram_convention, req.include_smooth.then_some(&units), &req.bandpass, psf_tuple, req.boundary, req.convolution_method)?;
    let unit = format!("flux (zpt={})", req.output_zpt);
    let meta = json!({
        "kind": "ideal",
        "bandpass": req.bandpass,
        "zpt": req.output_zpt,
        "magnitude_system": s.magnitude_system,
        "unit": unit,
        "width": r.image.width,
        "height": r.image.height,
        "geometry": s.geometry,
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
    let mut out = OpOutput::new(json!({ "observation_artifact_id": a.artifact_id, "bandpass": req.bandpass, "zpt": req.output_zpt, "width": width, "height": height, "image_sum": sum, "histogram": r.stats, "smooth_components": r.smooth, "timings_ms": timings.json() })).with(a);
    out.artifacts.extend(extra_arts);
    Ok(out)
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
    /// Existing PSF artifact (`"sha256:..."` or `{"artifact_id": "..."}`) OR inline analytic PSF (`{"kind": "moffat"|"gaussian", ...}`).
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
    /// Also store ArtPop's `raw_counts + read_noise^2` estimator (may be negative).
    #[serde(default)]
    pub include_observed_variance: bool,
    /// Store ArtPop's per-star magnitude error estimate.
    #[serde(default)]
    pub include_magnitude_errors: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn artificial_from_recipe(
    ctx: &Ctx,
    rs: &RecipeSource,
    source_id: &str,
    instrument: &InstrumentSpec,
    bandpass: &str,
    exposure_s: f64,
    sky_sb_mag_arcsec2: Option<f64>,
    psf: Option<(&str, &Image, &Value)>,
    psf_ref: &Option<ArtifactInput>,
    prebuilt_spatial: Option<&PreparedSpatial>,
    output_zpt: f64,
    boundary: Boundary,
    method: Method,
    histogram_convention: Option<Coordinates>,
    include_smooth: bool,
    include_observed_variance: bool,
    load_ms: f64,
    retain_artifact: bool,
    keep_in_memory: bool,
) -> Result<InMemoryObservation> {
    rs.band_index(bandpass, "/bandpass")?;
    let inst = instrument.build(ctx, "/instrument")?;
    if !inst.magnitude_system.eq_ignore_ascii_case(&rs.magnitude_system) && rs.magnitude_system != "unspecified" {
        return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, format!("Source magnitudes are {} but the instrument expects {}.", rs.magnitude_system, inst.magnitude_system)).at("/instrument/magnitude_system"));
    }
    let scale = inst.mag_count_scale(bandpass, exposure_s)?;
    let seed = ctx.seed()?;
    let units = SmoothUnits::Counts { instrument: &inst, exposure_s, zpt: output_zpt };
    let r = render_recipe(ctx, rs, source_id, bandpass, scale, histogram_convention, include_smooth.then_some(&units), psf, psf_ref, prebuilt_spatial, boundary, method)?;
    finish_artificial(
        ctx,
        r,
        load_ms,
        &rs.magnitude_system,
        &rs.geometry,
        &inst,
        bandpass,
        exposure_s,
        sky_sb_mag_arcsec2,
        output_zpt,
        boundary,
        seed,
        include_observed_variance,
        None,
        retain_artifact,
        keep_in_memory,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_artificial(
    ctx: &Ctx,
    r: Rendered,
    load_ms: f64,
    magnitude_system: &str,
    geometry: &crate::types::Geometry,
    inst: &artpop_core::imager::Instrument,
    bandpass: &str,
    exposure_s: f64,
    sky_sb_mag_arcsec2: Option<f64>,
    output_zpt: f64,
    boundary: Boundary,
    seed: artpop_core::rng::Seed,
    include_observed_variance: bool,
    star_counts_for_errors: Option<&[f64]>,
    retain_artifact: bool,
    keep_in_memory: bool,
) -> Result<InMemoryObservation> {
    let mut expected = r.image;
    let mut timings = r.timings;
    timings.0.insert(0, ("load_source", load_ms));
    let clamped = imager::sanitize_expected(&mut expected)?;
    let sky = match sky_sb_mag_arcsec2 {
        Some(sb) => inst.sb_to_counts_per_pixel(sb, bandpass, exposure_s, geometry.pixel_scale("/source/geometry")?)?,
        None => 0.0,
    };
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
        extra.push(Member::derived_f64("observed_variance_estimator", "raw_counts", shape.clone(), Some("counts^2"), AffineTransform { add1: rn2, add2: 0.0, mul: 1.0 }));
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

    let (obs_id, art_ref, mem_expected, mem_raw) = if retain_artifact {
        let (me, mr) = if keep_in_memory { (Some(expected.clone()), Some(raw.clone())) } else { (None, None) };
        // Persist only the 2 independent planes; the other 3–4 planes are
        // exact IEEE affine transforms derived on demand.
        let mut members = vec![
            Member::derived_f64("image", "raw_counts", shape.clone(), Some(&unit), AffineTransform { add1: -sky, add2: 0.0, mul: cal }),
            image_member_owned("source_counts", expected, "counts"),
            image_member_owned("raw_counts", raw, "counts"),
            Member::derived_f64("expected_variance_counts", "source_counts", shape.clone(), Some("counts^2"), AffineTransform { add1: sky, add2: rn2, mul: 1.0 }),
            Member::derived_f64("expected_variance_calibrated", "source_counts", shape, Some(&format!("({unit})^2")), AffineTransform { add1: sky, add2: rn2, mul: cal * cal }),
        ];
        members.extend(extra);
        let a = ctx.put("observation", meta.clone(), members, r.inputs)?;
        timings.lap("store");
        (Some(a.artifact_id.clone()), Some(a), me, mr)
    } else {
        (None, None, Some(expected), Some(raw))
    };

    let mut res = json!({
        "observation_artifact_id": obs_id,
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
    if obs_id.is_none() {
        res.as_object_mut().unwrap().remove("observation_artifact_id");
    }
    let mut out = OpOutput::new(res);
    if let Some(a) = art_ref {
        out = out.with(a);
    }
    Ok(InMemoryObservation { output: out, metadata: meta, unit, source_counts: mem_expected, raw_counts: mem_raw, ideal_image: None, sky, cal, rn2 })
}

pub fn artificial(ctx: &Ctx, mut req: ArtificialRequest) -> Result<OpOutput> {
    let t0 = std::time::Instant::now();
    let mut extra_arts = Vec::new();
    if req.selection.is_all() && !req.include_magnitude_errors {
        let l = ctx.store().load(&req.source.artifact_id, "/source/artifact_id", &["source"])?;
        if let Some(rs) = RecipeSource::try_load(&l)? {
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let resolved_psf = match req.psf.take() {
                Some(spec) => Some(resolve_psf_spec(ctx, spec, rs.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
                None => None,
            };
            let psf_tuple = resolved_psf.as_ref().map(|(id, k, m)| (id.as_str(), k, m));
            let mut out = artificial_from_recipe(
                ctx,
                &rs,
                &req.source.artifact_id,
                &req.instrument,
                &req.bandpass,
                req.exposure_s,
                req.sky_sb_mag_arcsec2,
                psf_tuple,
                &None,
                None,
                req.output_zpt,
                req.boundary,
                req.convolution_method,
                req.histogram_convention,
                req.include_smooth,
                req.include_observed_variance,
                load_ms,
                true,
                false,
            )?
            .output;
            out.artifacts.extend(extra_arts);
            return Ok(out);
        }
    }
    let s = load_source_with(ctx, &req.source.artifact_id, "/source/artifact_id", &SourceLoad::for_render(&req.bandpass, &req.selection))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let resolved_psf = match req.psf.take() {
        Some(spec) => Some(resolve_psf_spec(ctx, spec, s.geometry.pixel_scale_arcsec, true, "/psf", &mut extra_arts)?.0),
        None => None,
    };
    let psf_tuple = resolved_psf.as_ref().map(|(id, k, m)| (id.as_str(), k, m));
    let band_mags = s.band_column(&req.bandpass, "/bandpass")?;
    let inst = req.instrument.build(ctx, "/instrument")?;
    if !inst.magnitude_system.eq_ignore_ascii_case(&s.magnitude_system) && s.magnitude_system != "unspecified" {
        return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, format!("Source magnitudes are {} but the instrument expects {}.", s.magnitude_system, inst.magnitude_system)).at("/instrument/magnitude_system"));
    }
    artpop_core::error::require_positive(req.exposure_s, "/exposure_s", "Exposure time")?;
    let seed = ctx.seed()?;
    let counts = inst.mag_to_counts(band_mags, &req.bandpass, req.exposure_s)?;
    let units = SmoothUnits::Counts { instrument: &inst, exposure_s: req.exposure_s, zpt: req.output_zpt };
    let r = render(ctx, &s, &req.source.artifact_id, &counts, &req.selection, req.histogram_convention, req.include_smooth.then_some(&units), &req.bandpass, psf_tuple, req.boundary, req.convolution_method)?;
    let mut out = finish_artificial(
        ctx,
        r,
        load_ms,
        &s.magnitude_system,
        &s.geometry,
        &inst,
        &req.bandpass,
        req.exposure_s,
        req.sky_sb_mag_arcsec2,
        req.output_zpt,
        req.boundary,
        seed,
        req.include_observed_variance,
        req.include_magnitude_errors.then_some(counts.as_slice()),
        true,
        false,
    )?
    .output;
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
