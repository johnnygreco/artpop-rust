//! Discovery, schemas, validation, estimates, and citations.

use crate::registry::{self, envelope_schema};
use crate::types::CountOrMass;
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CapabilitiesRequest {
    /// Restrict the operation list to one domain (e.g. "population").
    #[serde(default)]
    pub domain: Option<String>,
}

pub fn capabilities(ctx: &Ctx, req: CapabilitiesRequest) -> Result<OpOutput> {
    let ops: Vec<Value> = registry::all()
        .iter()
        .filter(|d| req.domain.as_deref().is_none_or(|x| d.domain() == x))
        .map(|d| {
            let (domain, action) = d.id.split_once('.').unwrap_or((d.id, ""));
            json!({
                "operation": d.id,
                "mcp_tool": d.mcp_name(),
                "cli": format!("artpop-rust {domain} {action} --input REQUEST.json"),
                "summary": d.summary,
                "effects": d.effects,
                "stochastic": d.stochastic,
                "cost": d.cost,
            })
        })
        .collect();
    let catalog = artpop_core::filters::catalog();
    let datasets = crate::ops::data::registered(ctx).unwrap_or_default();
    Ok(OpOutput::new(json!({
        "engine": "artpop-rust",
        "engine_version": artpop_core::ENGINE_VERSION,
        "schema_version": crate::SCHEMA_VERSION,
        "algorithm_profiles": [artpop_core::ALGORITHM_PROFILE],
        "upstream_reference": { "package": "ArtPop", "version": "0.1.2", "commit": "38a886906ed175d0205bf48b6dc03f54aeb4a81a" },
        "operations": ops,
        "operation_count": registry::all().len(),
        "algorithms": {
            "rng": artpop_core::rng::RNG_ALGORITHM,
            "uniform": artpop_core::rng::UNIFORM_ALGORITHM,
            "normal": artpop_core::rng::NORMAL_ALGORITHM,
            "poisson": artpop_core::rng::POISSON_ALGORITHM,
            "imf_sampling": ["tabulated_inverse", "analytic_inverse"],
            "mass_stopping": ["whole_batch", "nearest_target"],
            "grid_samplers": ["cdf", "alias"],
            "coordinate_conventions": ["pixel-centers-v1", "artpop-0.1.2"],
            "psf_profiles": ["gaussian", "moffat"],
            "psf_discretization": ["center", "linear_interp", "oversample", "integrate"],
            "convolution": { "boundaries": ["wrap", "fill"], "methods": ["auto", "direct", "fft"] },
            "interpolation": ["linear", "nearest", "nearest-up", "previous", "next", "zero", "slinear", "quadratic", "cubic", "integer spline order"],
            "spatial_models": ["sersic", "plummer", "king", "disk", "spiral", "constant", "ring", "gaussian", "sum"],
        },
        "limits": ctx.config().limits,
        "formats": {
            "import": ["csv", "fits", "mist .iso.cmd", "parsec cmd", "artpop-bundle-v1"],
            "export": ["fits", "csv", "json", "png", "svg", "artpop-bundle-v1"],
        },
        "native_libraries": { "cfitsio": artpop_io::fits::cfitsio_version() },
        "filters": { "systems": catalog.systems, "filter_count": catalog.filters.len() },
        "datasets": datasets,
        "data_dir": ctx.config().data_dir,
        "artifact_root": ctx.config().artifact_root,
    })))
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum SchemaSide {
    #[default]
    Input,
    Output,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SchemaRequest {
    pub operation: String,
    #[serde(default)]
    pub side: SchemaSide,
}

pub fn schema(_ctx: &Ctx, req: SchemaRequest) -> Result<OpOutput> {
    let d = registry::find(&req.operation).ok_or_else(|| Error::invalid("/operation", format!("Unknown operation '{}'.", req.operation)))?;
    let schema = match req.side {
        SchemaSide::Input => d.input_schema(),
        SchemaSide::Output => envelope_schema(),
    };
    Ok(OpOutput::new(json!({ "operation": d.id, "mcp_tool": d.mcp_name(), "side": req.side, "schema": schema, "example": example(d.id) })))
}

/// Executable request examples for discovery (used by `system.schema`, CLI
/// `--help`, `artpop-rust example`, and MCP schema resources).
pub fn example(id: &str) -> Value {
    let seed = json!({ "seed": "000000000000002a" });
    match id {
        "system.capabilities" => json!({ "schema_version": "1", "domain": "population" }),
        "system.schema" => json!({ "schema_version": "1", "operation": "population.build" }),
        "system.validate" => json!({ "schema_version": "1", "operation": "psf.build", "request": { "schema_version": "1", "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "pixel_scale_arcsec": 0.2 } }),
        "system.estimate" => json!({ "schema_version": "1", "operation": "population.build", "request": { "schema_version": "1", "isochrone": { "artifact_id": "sha256:..." }, "normalization": { "kind": "count", "value": 1000000 } } }),
        "system.citations" => json!({ "schema_version": "1", "artifact_ids": [] }),
        "data.list" => json!({ "schema_version": "1" }),
        "data.import" => json!({ "schema_version": "1", "path": "/path/to/MIST_v2.5_Roman" }),
        "data.fetch" => json!({ "schema_version": "1", "version": "2.5", "photometric_system": "Roman", "rotation": 0.4, "alpha_enhancements": [0.0, 0.4] }),
        "data.verify" => json!({ "schema_version": "1", "dataset_id": "mist-v2.5-Roman" }),
        "filters.list" => json!({ "schema_version": "1", "systems": ["LSST"] }),
        "filters.inspect" => json!({ "schema_version": "1", "filters": ["LSST_g", "LSST_r", "LSST_i"] }),
        "filters.convert" => json!({ "schema_version": "1", "filter": "LSST_i", "from": "AB", "to": "Vega", "values": [20.0, 22.0] }),
        "imf.evaluate" => json!({ "schema_version": "1", "imf": { "kind": "kroupa" }, "masses": [0.1, 0.5, 1.0, 10.0] }),
        "imf.integrate" => json!({ "schema_version": "1", "imf": { "kind": "kroupa" }, "m_min": 0.1, "m_max": 120.0, "moment": "mass" }),
        "imf.sample" => json!({ "schema_version": "1", "imf": { "kind": "kroupa" }, "count": 10000, "m_min": 0.08, "m_max": 120, "execution": seed }),
        "imf.build" => json!({ "schema_version": "1", "imf": { "kind": "kroupa" }, "target_initial_mass": { "value": 10000, "unit": "Msun" }, "execution": seed }),
        "isochrone.import" => json!({
            "schema_version": "1",
            "format": "csv",
            "path": "fixtures/lsst_feh_m1.00_10gyr_iso.csv",
            "magnitude_columns": { "LSST_g": "LSST_g", "LSST_r": "LSST_r", "LSST_i": "LSST_i" },
            "magnitude_system": "AB",
            "eep_column": "EEP"
        }),
        "isochrone.mist" => json!({ "schema_version": "1", "version": "2.5", "log_age_yr": 10.0, "feh": -1.5, "alpha_enhancement": 0.4, "photometric_systems": ["Roman"], "magnitude_system": "AB" }),
        "isochrone.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:..." }),
        "isochrone.integrated" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "imf": { "kind": "kroupa" }, "bands": ["LSST_g", "LSST_i"] }),
        "population.build" => json!({
            "schema_version": "1",
            "isochrone": { "kind": "mist", "version": "2.5", "rotation": 0.4, "alpha_enhancement": 0.0, "log_age_yr": 10.0, "feh": -1.0, "photometric_systems": ["LSST"], "magnitude_system": "AB" },
            "normalization": { "kind": "count", "value": 100000 },
            "imf": { "kind": "kroupa" },
            "distance": { "value": 5, "unit": "Mpc" },
            "execution": seed
        }),
        "population.compose" => json!({ "schema_version": "1", "populations": [{ "artifact_id": "sha256:..." }, { "artifact_id": "sha256:..." }] }),
        "population.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:..." }),
        "population.photometry" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "bands": ["LSST_g", "LSST_i"], "colors": [["LSST_g", "LSST_i"]] }),
        "population.query" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "columns": ["initial_mass", "current_mass", "LSST_g", "LSST_i"], "page": { "limit": 10 } }),
        "population.update" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "distance": { "value": 10, "unit": "Mpc" }, "extinction_mag": 0.1 }),
        "population.sample-fraction" => json!({
            "schema_version": "1",
            "isochrone": { "kind": "mist", "version": "2.5", "rotation": 0.4, "alpha_enhancement": 0.0, "log_age_yr": 10.0, "feh": -1.0, "photometric_systems": ["LSST"], "magnitude_system": "AB" },
            "mag_limit": { "magnitude": 28.0, "band": "LSST_i" },
            "distance": { "value": 5, "unit": "Mpc" }
        }),
        "population.phases" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "mode": "counts" }),
        "source.build" => json!({
            "schema_version": "1",
            "population": { "artifact_id": "sha256:..." },
            "spatial_model": { "kind": "sersic", "effective_radius": { "value": 250, "unit": "pc" }, "n": 0.8, "ellipticity": 0.3, "theta": { "value": 135, "unit": "deg" } },
            "geometry": { "width": 701, "height": 701, "pixel_scale_arcsec": 0.2 },
            "execution": seed
        }),
        "source.compose" => json!({
            "schema_version": "1",
            "sources": [{ "artifact_id": "sha256:..." }, { "artifact_id": "sha256:..." }]
        }),
        "source.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:..." }),
        "source.query" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "columns": ["x", "y", "LSST_i"], "page": { "limit": 10 } }),
        "spatial.grid-build" => json!({ "schema_version": "1", "weights_yx": [[0, 1], [2, 3]], "width": 2, "height": 2 }),
        "spatial.sample" => json!({ "schema_version": "1", "distribution": { "kind": "uniform" }, "count": 100000, "geometry": { "width": 501, "height": 501 }, "execution": seed }),
        "psf.build" => json!({ "schema_version": "1", "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "pixel_scale_arcsec": 0.2, "width": 41, "height": 41 }),
        "psf.import" => json!({ "schema_version": "1", "fits": { "path": "psf.fits", "extname": "DET_SAMP" }, "normalize": true }),
        "psf.transform" => json!({ "schema_version": "1", "psf": { "artifact_id": "sha256:..." }, "target_fwhm_pixels": 2.36, "bin_factor": 8, "normalize": true }),
        "filters.import" => json!({
            "schema_version": "1",
            "curves": [
                {
                    "name": "F062",
                    "path": "filters/F062.csv",
                    "wavelength_column": "wavelength",
                    "transmission_column": "effective_area",
                    "wavelength_unit": "Angstrom",
                    "transmission_kind": "effective_area_m2"
                }
            ],
            "magnitude_system": "AB"
        }),
        "image.histogram" => json!({ "schema_version": "1", "positions": { "artifact_id": "sha256:..." } }),
        "image.smooth" => json!({ "schema_version": "1", "source": { "artifact_id": "sha256:..." }, "bandpass": "LSST_i", "zpt": 27.0 }),
        "image.convolve" => json!({ "schema_version": "1", "image": { "artifact_id": "sha256:..." }, "psf": { "artifact_id": "sha256:..." } }),
        "image.combine" => json!({ "schema_version": "1", "images": [{ "artifact_id": "sha256:...", "coefficient": 1.0 }, { "artifact_id": "sha256:...", "coefficient": 1.0 }] }),
        "image.embed" => json!({ "schema_version": "1", "destination": { "shape": [512, 512] }, "source": { "artifact_id": "sha256:..." }, "center": [256, 256] }),
        "image.preview" => json!({ "schema_version": "1", "image": { "artifact_id": "sha256:..." }, "stretch": "asinh", "colormap": "magma" }),
        "image.rgb" => json!({
            "schema_version": "1",
            "bands": [
                { "image": "sha256:...", "bandpass": "LSST_g" },
                { "image": "sha256:...", "bandpass": "LSST_r" },
                { "image": "sha256:...", "bandpass": "LSST_i" }
            ],
            "preset": "galaxy",
            "destination": "./output/composite.png",
            "overwrite": true
        }),
        "plot.render" => json!({ "schema_version": "1", "kind": "cmd", "artifact_id": "sha256:...", "blue": "LSST_g", "red": "LSST_i", "band": "LSST_i" }),
        "observe.ideal" => json!({ "schema_version": "1", "source": { "artifact_id": "sha256:..." }, "bandpass": "LSST_i", "psf": { "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "width": 41, "height": 41 }, "output_zpt": 27.0 }),
        "observe.artificial" => json!({
            "schema_version": "1",
            "source": { "artifact_id": "sha256:..." },
            "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "read_noise_electrons": 4.0 },
            "bandpass": "LSST_i",
            "exposure_s": 900.0,
            "sky_sb_mag_arcsec2": 21.0,
            "psf": { "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "width": 41, "height": 41 },
            "boundary": "fill",
            "execution": seed
        }),
        "observation.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "statistics": true }),
        "simulate.run" => json!({
            "schema_version": "1",
            "population": {
                "isochrone": { "kind": "mist", "version": "2.5", "rotation": 0.4, "alpha_enhancement": 0.0, "log_age_yr": 10.0, "feh": -1.2, "photometric_systems": ["LSST"], "magnitude_system": "AB" },
                "normalization": { "kind": "current_mass", "value": 1e6, "unit": "Msun" },
                "imf": { "kind": "kroupa" },
                "distance": { "value": 5, "unit": "Mpc" },
                "mag_limit": { "magnitude": 28.5, "band": "LSST_i" }
            },
            "source": {
                "spatial_model": { "kind": "sersic", "effective_radius": { "value": 250, "unit": "pc" }, "n": 0.8, "ellipticity": 0.3, "theta": { "value": 135, "unit": "deg" } },
                "geometry": { "width": 800, "height": 800, "pixel_scale_arcsec": 0.2 }
            },
            "psf": { "kind": "moffat", "fwhm": { "value": 0.65, "unit": "arcsec" }, "width": 35, "height": 35 },
            "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "read_noise_electrons": 4.0 },
            "observations": [
                { "bandpass": "LSST_g", "exposure_s": 900, "sky_sb_mag_arcsec2": 22.2 },
                { "bandpass": "LSST_r", "exposure_s": 900, "sky_sb_mag_arcsec2": 21.2 },
                { "bandpass": "LSST_i", "exposure_s": 900, "sky_sb_mag_arcsec2": 20.4 }
            ],
            "render": { "kind": "artificial", "boundary": "fill", "output_zpt": 27.0 },
            "outputs": {
                "directory": "./output",
                "retain": [],
                "overwrite": true,
                "rgb": { "filename": "composite.png", "preset": "galaxy", "max_size": 1200 }
            },
            "execution": seed
        }),
        "artifact.list" => json!({ "schema_version": "1" }),
        "artifact.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:..." }),
        "artifact.import" => json!({ "schema_version": "1", "format": "fits", "path": "image.fits" }),
        "artifact.export" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "destination": "output/LSST_i_image.fits", "format": "fits", "plane": "image", "overwrite": true }),
        "job.submit" => json!({ "schema_version": "1", "operation": "imf.sample", "request": { "schema_version": "1", "count": 100000, "execution": seed } }),
        "job.status" | "job.cancel" | "job.result" => json!({ "schema_version": "1", "job_id": "job-..." }),
        _ => json!({ "schema_version": "1" }),
    }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidateRequest {
    pub operation: String,
    pub request: Value,
}

pub fn validate(ctx: &Ctx, mut req: ValidateRequest) -> Result<OpOutput> {
    let d = registry::find(&req.operation).ok_or_else(|| Error::invalid("/operation", format!("Unknown operation '{}'.", req.operation)))?;
    // Match CLI/MCP convenience: default missing `schema_version` inside nested `request` to `"1"`.
    if let Value::Object(ref mut m) = req.request {
        m.entry("schema_version".to_string()).or_insert_with(|| json!("1"));
    }
    let (obj, exec) = ctx.svc.prepare(req.request).map_err(|e| e.under("/request"))?;
    let resolved = (d.validate)(Value::Object(obj)).map_err(|e| e.under("/request"))?;
    let mut warnings = Vec::new();
    if d.stochastic && exec.seed.is_none() {
        warnings.push("This stochastic operation will fail without execution.seed.");
    }
    let mut full = resolved;
    if let Value::Object(m) = &mut full {
        m.insert("schema_version".into(), json!("1"));
        m.insert("execution".into(), serde_json::to_value(&exec).unwrap());
    }
    Ok(OpOutput::new(json!({ "operation": d.id, "valid": true, "resolved_request": full, "notes": warnings })))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EstimateRequest {
    pub operation: String,
    pub request: Value,
}

/// Best-effort exact population estimate when the referenced isochrone is available
/// locally (reads in memory without persisting any artifacts).
fn try_estimate_population(ctx: &Ctx, pop_val: &Value, max_stars: u64) -> Result<Value> {
    let req: crate::ops::population::BuildRequest =
        serde_json::from_value(pop_val.clone()).map_err(|e| Error::invalid("/request", e.to_string()))?;
    let (iso, _, _) = crate::ops::population::resolve_isochrone_opt(ctx, &req.isochrone, "/request/isochrone", false)?;
    let imf = req.imf.build()?;
    let distance_pc = crate::units::length_pc(&req.distance, "/request/distance")?;
    artpop_core::error::require_positive(distance_pc, "/request/distance/value", "Distance")?;
    let ext = req.extinction_mag.resolve(&iso.filters, "/request/extinction_mag")?;
    let (norm, norm_note) = crate::ops::population::resolve_normalization(&req.normalization, &iso, &imf, distance_pc, &ext, req.add_remnants, &req.remnant_model)?;
    let lim = req.mag_limit.as_ref().map(|m| artpop_core::population::MagLimit {
        magnitude: m.magnitude,
        band: m.band.clone(),
        frame: m.frame,
    });
    let est = artpop_core::population::estimate_population(
        &iso,
        &imf,
        norm,
        distance_pc,
        &ext,
        lim.as_ref(),
        req.resolved,
        req.add_remnants,
        &req.remnant_model,
        req.sampling.mode,
        max_stars,
    )?;
    let mut out = json!({
        "regime": est.regime,
        "mass_limit_msun": est.mass_limit_msun,
        "frac_num_sampled": est.frac_num_sampled,
        "frac_num_brighter_than_limit": est.frac_num_brighter_than_limit,
        "expected_draws": est.expected_draws,
        "expected_kept_stars": est.expected_kept_stars,
        "expected_unresolved_stars": est.expected_unresolved_stars,
        "bright_intervals_expected_draws": est.bright_intervals_expected_draws,
        "exceeds_max_stars": est.exceeds_max_stars,
        "max_stars": est.max_stars,
    });
    if let CountOrMass::Count { value } = req.normalization {
        out["minimum"] = json!(0);
        out["maximum"] = json!(value);
    }
    if est.exceeds_max_stars && est.bright_intervals_expected_draws <= max_stars && req.sampling.mode == artpop_core::population::SamplingMode::ArtPop012 {
        out["hint"] = json!(format!(
            "Exceeds max_stars ({max_stars}) under default artpop_012 mode (~{} draws), but sampling.mode = \"bright_intervals\" needs only ~{} draws.",
            est.expected_draws, est.bright_intervals_expected_draws
        ));
    }
    if let Some(note) = norm_note {
        out["target_total_mag"] = note;
    }
    Ok(out)
}

pub fn estimate(ctx: &Ctx, mut req: EstimateRequest) -> Result<OpOutput> {
    let d = registry::find(&req.operation).ok_or_else(|| Error::invalid("/operation", format!("Unknown operation '{}'.", req.operation)))?;
    // Match `system.validate` / CLI / MCP convenience: default missing nested `schema_version` to `"1"`.
    if let Value::Object(ref mut m) = req.request {
        m.entry("schema_version".to_string()).or_insert_with(|| json!("1"));
    }
    let (obj, exec) = ctx.svc.prepare(req.request).map_err(|e| e.under("/request"))?;
    let resolved = (d.validate)(Value::Object(obj)).map_err(|e| e.under("/request"))?;
    let mut est = json!({ "operation": d.id, "cost": d.cost, "stochastic": d.stochastic });
    let image_bytes = |w: u64, h: u64, planes: u64| w * h * 8 * planes;
    match d.id {
        "population.build" => {
            match try_estimate_population(ctx, &resolved, exec.max_stars) {
                Ok(exact) => {
                    let kept = exact["expected_kept_stars"].as_u64().unwrap_or(0);
                    est["exceeds_max_stars"] = exact["exceeds_max_stars"].clone();
                    est["stars"] = exact;
                    est["recipe_artifact_bytes_approximate"] = json!(65_536u64);
                    est["materialized_catalog_bytes_approximate"] = json!(kept.saturating_mul(8 * 12 + 12));
                }
                Err(reason) => {
                    ctx.warn("ESTIMATE_FALLBACK", format!("Using heuristic population estimate because exact isochrone analysis failed: {}", reason.message));
                    let norm: CountOrMass = serde_json::from_value(resolved["normalization"].clone()).map_err(|e| Error::invalid("/request/normalization", e.to_string()))?;
                    match norm {
                        CountOrMass::Count { value } => {
                            est["stars"] = json!({ "minimum": 0, "maximum": value });
                            est["exceeds_max_stars"] = json!(value > exec.max_stars);
                            est["catalog_bytes_upper_bound"] = json!(value * (8 * 12 + 12));
                        }
                        CountOrMass::CurrentMass { value, .. } => {
                            let n = (value / 0.25).ceil() as u64;
                            est["stars"] = json!({ "approximate": n, "note": "isochrone unavailable locally; pass an existing isochrone artifact or installed MIST grid for exact mag_limit-aware draw/keep counts" });
                            est["exceeds_max_stars"] = json!(n > exec.max_stars);
                            est["catalog_bytes_approximate"] = json!(n * (8 * 12 + 12));
                        }
                        CountOrMass::TotalMag { value, band, .. } => {
                            est["stars"] = json!({ "note": format!("total_mag ({band} = {value}) requires resolving the isochrone locally to estimate mass and star counts") });
                        }
                    }
                }
            }
        }
        "spatial.grid-build" | "spatial.sample" | "source.build" => {
            let w = resolved.get("width").or_else(|| resolved.pointer("/geometry/width")).and_then(Value::as_u64).unwrap_or(0);
            let h = resolved.get("height").or_else(|| resolved.pointer("/geometry/height")).and_then(Value::as_u64).unwrap_or(0);
            est["image_pixels"] = json!(w * h);
            est["grid_note"] = json!("Sérsic grids have side 2*ceil(r_eff_pixels*num_effective_radii)+1; each cell costs 8 bytes (16 with the alias sampler).");
            if d.id == "source.build"
                && let Some(pop_val) = resolved.get("population").filter(|v| v.is_object() && v.get("artifact_id").is_none())
            {
                match try_estimate_population(ctx, pop_val, exec.max_stars) {
                    Ok(exact) => {
                        est["exceeds_max_stars"] = exact["exceeds_max_stars"].clone();
                        est["stars"] = exact;
                    }
                    Err(reason) => {
                        ctx.warn("ESTIMATE_FALLBACK", format!("Skipped exact inline population estimate: {}", reason.message));
                    }
                }
            }
        }
        "observe.ideal" | "observe.artificial" | "image.convolve" | "image.histogram" => {
            est["note"] = json!("Image size follows the referenced source/image geometry; artificial observations store 2 f64 planes on disk and derive the other 3–4 planes via exact affine transforms.");
            if let (Some(w), Some(h)) = (resolved.pointer("/geometry/width").and_then(Value::as_u64), resolved.pointer("/geometry/height").and_then(Value::as_u64)) {
                est["image_bytes"] = json!(image_bytes(w, h, 1));
            }
        }
        "simulate.run" => {
            let w = resolved.pointer("/source/geometry/width").and_then(Value::as_u64).unwrap_or(0);
            let h = resolved.pointer("/source/geometry/height").and_then(Value::as_u64).unwrap_or(0);
            let nb = resolved.get("observations").and_then(Value::as_array).map_or(0, Vec::len) as u64;
            let planes_per_band = if resolved.pointer("/render/kind").and_then(Value::as_str) == Some("artificial") { 2 } else { 1 };
            est["image_pixels"] = json!(w * h);
            est["num_bands"] = json!(nb);
            est["working_image_bytes"] = json!(image_bytes(w, h, nb * planes_per_band));
            match try_estimate_population(ctx, &resolved["population"], exec.max_stars) {
                Ok(exact) => {
                    est["exceeds_max_stars"] = exact["exceeds_max_stars"].clone();
                    est["stars"] = exact;
                }
                Err(reason) => {
                    ctx.warn("ESTIMATE_FALLBACK", format!("Using heuristic population estimate because exact isochrone analysis failed: {}", reason.message));
                    if let Ok(norm) = serde_json::from_value::<CountOrMass>(resolved["population"]["normalization"].clone()) {
                        est["stars"] = match norm {
                            CountOrMass::Count { value } => json!({ "maximum": value }),
                            CountOrMass::CurrentMass { value, .. } => json!({ "approximate_total_before_mag_limit": (value / 0.30).ceil() as u64 }),
                            CountOrMass::TotalMag { value, band, .. } => json!({ "note": format!("total_mag ({band} = {value}) requires resolving the isochrone locally") }),
                        };
                    }
                }
            }
            est["note"] = json!("simulate.run uses streaming O(1)-RAM multi-band deposition; pass outputs.retain=[] with outputs.rgb to skip disk artifacts.");
        }
        _ => {}
    }
    est["limits"] = serde_json::to_value(&exec).unwrap();
    Ok(OpOutput::new(est))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CitationsRequest {
    /// Artifact IDs whose provenance should be summarized.
    #[serde(default)]
    pub artifact_ids: Vec<String>,
}

pub fn citations(ctx: &Ctx, req: CitationsRequest) -> Result<OpOutput> {
    let mut used = Vec::new();
    for (i, id) in req.artifact_ids.iter().enumerate() {
        let l = ctx.store().load(id, &format!("/artifact_ids/{i}"), &[])?;
        used.push(json!({ "artifact_id": id, "kind": l.manifest.kind, "created_by": l.manifest.created_by, "inputs": l.manifest.inputs }));
    }
    let provenance: Value = serde_json::from_str(artpop_core::filters::PROVENANCE_JSON).unwrap_or(Value::Null);
    Ok(OpOutput::new(json!({
        "references": [
            { "topic": "ArtPop", "citation": "Greco, J. P. & Danieli, S. 2022, ApJ, 941, 26 (ArtPop: A Stellar Population and Image Simulation Python Package)" },
            { "topic": "MIST isochrones", "citation": "Dotter, A. 2016, ApJS, 222, 8; Choi, J. et al. 2016, ApJ, 823, 102" },
            { "topic": "MESA", "citation": "Paxton, B. et al. 2011, 2013, 2015, ApJS" },
            { "topic": "Kroupa IMF", "citation": "Kroupa, P. 2001, MNRAS, 322, 231" },
            { "topic": "Salpeter IMF", "citation": "Salpeter, E. E. 1955, ApJ, 121, 161" },
            { "topic": "Scalo IMF", "citation": "Scalo, J. 1998, ASPC, 142, 201" },
            { "topic": "Remnant masses", "citation": "Renzini, A. & Ciotti, L. 1993, ApJ, 416, L49" },
            { "topic": "Filter definitions", "citation": "Fukugita, M. et al. 1996, AJ, 111, 1748" },
            { "topic": "Moffat alpha 4.765", "citation": "Trujillo, I. et al. 2001, MNRAS, 328, 977" },
            { "topic": "Poisson sampler (PTRS)", "citation": "Hörmann, W. 1993, Insurance: Mathematics and Economics, 12, 39" },
            { "topic": "FITS I/O", "citation": "Pence, W. 1999, ASPC, 172, 487 (CFITSIO)" },
            { "topic": "PARSEC isochrones", "citation": "Bressan, A. et al. 2012, MNRAS, 427, 127" },
        ],
        "bundled_data_provenance": provenance,
        "artifacts": used,
    })))
}
