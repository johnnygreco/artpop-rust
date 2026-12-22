//! Discovery, schemas, validation, estimates, and citations.

use crate::registry::{self, envelope_schema};
use crate::types::CountOrMass;
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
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
            let command = d.id.replace('.', " ");
            let input = if d.id == "simulate" { "REQUEST.json" } else { "--input REQUEST.json" };
            json!({
                "operation": d.id,
                "mcp_tool": d.mcp_name(),
                "cli": format!("artpop-rust {command} {input}"),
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
        "source_revision": option_env!("ARTPOP_BUILD_REVISION"),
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
            "psf_profiles": ["gaussian", "moffat", "diffraction", "reference"],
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
    Ok(OpOutput::new(
        json!({ "operation": d.id, "mcp_tool": d.mcp_name(), "side": req.side, "schema": schema, "example": example(d.id), "example_kind":example_kind(d.id) }),
    ))
}

pub struct SimulationExample {
    pub name: &'static str,
    pub purpose: &'static str,
    pub data: &'static str,
    json: &'static str,
}

impl SimulationExample {
    pub fn request(&self) -> Value {
        serde_json::from_str(self.json).expect("tested bundled simulation")
    }
}

// Keep names, help and the packaged files together. The first entry is the
// offline template returned by system.schema and the MCP schema resource.
macro_rules! simulation {
    ($name:literal, $purpose:literal, $data:literal) => {
        SimulationExample { name: $name, purpose: $purpose, data: $data, json: include_str!(concat!("../../../../examples/simulations/", $name, ".json")) }
    };
}
pub const SIMULATIONS: &[SimulationExample] = &[
    simulation!(
        "stars-and-galaxies-from-photometry",
        "Render point sources and Sérsic components from measured positions and magnitudes.",
        "Offline, no downloads."
    ),
    simulation!(
        "globular-cluster-with-roman-wfi",
        "Model a dense old cluster with a King profile and detector optics.",
        "Requires Roman MIST data and reference PSFs."
    ),
    simulation!(
        "dwarf-galaxy-from-stellar-population",
        "Sample a metal-poor population with a Sérsic profile and unresolved light.",
        "Requires LSST MIST data."
    ),
    simulation!("deep-field-with-background-galaxies", "Add generated foreground stars and background galaxies to a measured field.", "Offline, no downloads."),
    simulation!("open-cluster-with-rubin-lsst", "Combine a Plummer cluster with foreground extinction and a Galactic field.", "Requires LSST MIST data."),
];

/// Only promise no-setup execution for examples exercised in offline CI.
pub fn example_kind(id: &str) -> &'static str {
    match id {
        "simulate"
        | "source.catalog"
        | "imf.evaluate"
        | "imf.integrate"
        | "imf.sample"
        | "psf.build"
        | "filters.list"
        | "filters.inspect"
        | "system.capabilities"
        | "system.schema"
        | "dust.los-build"
        | "nebula.build" => "offline",
        _ => "template",
    }
}

/// Request templates for discovery (used by `system.schema`, CLI
/// `--help`, `--example`, and MCP schema resources).
pub fn example(id: &str) -> Value {
    let seed = json!({ "seed": "000000000000002a" });
    match id {
        "system.capabilities" => json!({ "schema_version": "1", "domain": "population" }),
        "system.schema" => json!({ "schema_version": "1", "operation": "population.build" }),
        "system.validate" => {
            json!({ "schema_version": "1", "operation": "psf.build", "request": { "schema_version": "1", "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "pixel_scale_arcsec": 0.2 } })
        }
        "system.estimate" => json!({ "schema_version": "1", "operation": "population.build", "request": example("population.build") }),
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
        "imf.build" => {
            json!({ "schema_version": "1", "imf": { "kind": "kroupa" }, "target_initial_mass": { "value": 10000, "unit": "Msun" }, "execution": seed })
        }
        "isochrone.import" => json!({
            "schema_version": "1",
            "format": "csv",
            "path": "fixtures/lsst_feh_m1.00_10gyr_iso.csv",
            "magnitude_columns": { "LSST_g": "LSST_g", "LSST_r": "LSST_r", "LSST_i": "LSST_i" },
            "magnitude_system": "AB",
            "eep_column": "EEP"
        }),
        "isochrone.mist" => {
            json!({ "schema_version": "1", "version": "2.5", "log_age_yr": 10.0, "feh": -1.5, "alpha_enhancement": 0.4, "photometric_systems": ["Roman"], "magnitude_system": "AB" })
        }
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
        "population.photometry" => {
            json!({ "schema_version": "1", "artifact_id": "sha256:...", "bands": ["LSST_g", "LSST_i"], "colors": [["LSST_g", "LSST_i"]] })
        }
        "population.query" => {
            json!({ "schema_version": "1", "artifact_id": "sha256:...", "columns": ["initial_mass", "current_mass", "LSST_g", "LSST_i"], "page": { "limit": 10 } })
        }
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
            "spatial_model": { "kind": "sersic", "effective_radius": { "value": 250, "unit": "pc" }, "sersic_index": 0.8, "ellipticity": 0.3, "position_angle": { "value": 135, "unit": "deg" } },
            "geometry": { "width": 701, "height": 701, "pixel_scale_arcsec": 0.2 },
            "execution": seed
        }),
        "source.catalog" => {
            let mut catalog = example("simulate")["catalog"].take();
            catalog["schema_version"] = json!("1");
            catalog
        }
        "simulate" => SIMULATIONS[0].request(),
        "source.compose" => json!({
            "schema_version": "1",
            "sources": [{ "artifact_id": "sha256:..." }, { "artifact_id": "sha256:..." }]
        }),
        "source.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:..." }),
        "source.query" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "columns": ["x_pixel", "y_pixel", "LSST_i"], "page": { "limit": 10 } }),
        // An edge-on Sb at 12 Mpc: bulge, thin and thick disks, a dust disk plus a turbulent ring. Runs offline.
        "dust.los-build" => json!({
            "schema_version": "1",
            "geometry": { "width": 1200, "height": 400, "pixel_scale_arcsec": 0.5 },
            "distance": { "value": 12, "unit": "Mpc" },
            "inclination_deg": 87.5,
            "position_angle_deg": 0,
            "stars": [
                { "kind": "sersic", "label": "bulge", "effective_radius_pc": 1500, "sersic_index": 1.5, "axis_ratio": 0.65 },
                { "kind": "disk", "label": "thin", "scale_length_pc": 5000, "scale_height_pc": 350, "outer_edge_pc": 16000, "edge_width_pc": 1000 },
                { "kind": "disk", "label": "thick", "scale_length_pc": 5000, "scale_height_pc": 1300, "outer_edge_pc": 16000, "edge_width_pc": 1500 }
            ],
            "dust": [
                { "kind": "exponential", "mass_msun": 3e7, "scale_length_pc": 7000, "scale_height_pc": 180, "inner_hole_pc": 2000, "outer_edge_pc": 17000 },
                { "kind": "ring", "mass_msun": 1e7, "radius_pc": 6000, "width_inner_pc": 1500, "width_outer_pc": 3000, "scale_height_pc": 150, "warp_pc": 40 }
            ],
            "turbulence": { "mach": 10, "outer_scale_pc": 800, "inner_scale_pc": 60, "rotation_speed_kms": 240 },
            "av_levels": [0, 0.25, 0.6, 1, 1.6, 2.4, 3.5, 5, 7, 10, 14, 20, 30, 45],
            "backend": "auto"
        }),
        // A moderately inclined Sc at 10 Mpc forming 3 Msun/yr along two arms. Runs offline.
        "nebula.build" => json!({
            "schema_version": "1",
            "geometry": { "width": 1000, "height": 1000, "pixel_scale_arcsec": 0.5 },
            "distance": { "value": 10, "unit": "Mpc" },
            "inclination_deg": 30,
            "star_formation_rate_msun_yr": 3,
            "star_formation": {
                "kind": "disk", "scale_length_pc": 3500, "inner_hole_pc": 600, "outer_edge_pc": 12000,
                "spiral": { "scale_radius_pc": 3500, "pitch_deg": 20, "arm_contrast": 0.9 }
            },
            "gas": { "density_cm3": 10, "oxygen_abundance": 8.6 },
            "bands": ["LSST_g", "LSST_r", "LSST_i"],
            "execution": seed
        }),
        "dust.map-build" => json!({
            "schema_version": "1",
            "av_levels": [0, 1, 3, 10],
            "light_images": [{ "artifact_id": "sha256:..." }, { "artifact_id": "sha256:..." }, { "artifact_id": "sha256:..." }, { "artifact_id": "sha256:..." }]
        }),
        "dust.inspect" => json!({ "schema_version": "1", "map": { "artifact_id": "sha256:..." }, "a_band_over_a_v": 0.36 }),
        "spatial.grid-build" => json!({ "schema_version": "1", "weights_yx": [[0, 1], [2, 3]], "width": 2, "height": 2 }),
        "spatial.sample" => {
            json!({ "schema_version": "1", "distribution": { "kind": "uniform" }, "count": 100000, "geometry": { "width": 501, "height": 501 }, "execution": seed })
        }
        "telescope.list" => json!({"schema_version":"1","instrument":"Roman_WFI"}),
        "telescope.fetch" => json!({"schema_version":"1","instrument":"Roman_WFI","filters":["F062","F106","F184"],"psfs":"both"}),
        "psf.build" => {
            json!({ "schema_version": "1", "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "pixel_scale_arcsec": 0.2, "width": 41, "height": 41 })
        }
        "psf.import" => json!({ "schema_version": "1", "fits": { "path": "psf.fits", "extname": "DET_SAMP" }, "normalize": true }),
        "psf.transform" => {
            json!({ "schema_version": "1", "psf": { "artifact_id": "sha256:..." }, "target_fwhm_pixels": 2.36, "bin_factor": 8, "normalize": true })
        }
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
        "imager.inspect" => json!({
            "schema_version": "1",
            "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "efficiency": 0.55, "read_noise_electrons": 5.0 }
        }),
        "imager.convert" => json!({
            "schema_version": "1",
            "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "efficiency": 0.55, "read_noise_electrons": 5.0 },
            "mode": "mag_counts",
            "band": "LSST_i",
            "values": [20.0, 24.0],
            "exposure_s": 900.0
        }),
        "image.histogram" => json!({ "schema_version": "1", "positions": { "artifact_id": "sha256:..." } }),
        "image.smooth" => json!({ "schema_version": "1", "source": { "artifact_id": "sha256:..." }, "bandpass": "LSST_i", "zpt": 27.0 }),
        "image.convolve" => json!({ "schema_version": "1", "image": { "artifact_id": "sha256:..." }, "psf": { "artifact_id": "sha256:..." } }),
        "image.combine" => {
            json!({ "schema_version": "1", "images": [{ "artifact_id": "sha256:...", "coefficient": 1.0 }, { "artifact_id": "sha256:...", "coefficient": 1.0 }] })
        }
        "image.embed" => {
            json!({ "schema_version": "1", "destination": { "shape": [512, 512] }, "source": { "artifact_id": "sha256:..." }, "center": [256, 256] })
        }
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
        "observe.ideal" => {
            json!({ "schema_version": "1", "source": { "artifact_id": "sha256:..." }, "bandpass": "LSST_i", "psf": { "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "width": 41, "height": 41 }, "output_zpt": 27.0 })
        }
        "observe.artificial" => json!({
            "schema_version": "1",
            "source": { "artifact_id": "sha256:..." },
            "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "efficiency": 0.55, "read_noise_electrons": 5.0 },
            "bandpass": "LSST_i",
            "exposure_s": 900.0,
            "sky_sb_mag_arcsec2": 21.0,
            "psf": { "kind": "moffat", "fwhm": { "value": 0.71, "unit": "arcsec" }, "width": 41, "height": 41 },
            "boundary": "fill",
            "execution": seed
        }),
        "observation.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:...", "statistics": true }),
        "artifact.list" => json!({ "schema_version": "1" }),
        "artifact.inspect" => json!({ "schema_version": "1", "artifact_id": "sha256:..." }),
        "artifact.import" => json!({ "schema_version": "1", "format": "fits", "path": "image.fits" }),
        "artifact.export" => {
            json!({ "schema_version": "1", "artifact_id": "sha256:...", "destination": "output/LSST_i_image.fits", "format": "fits", "plane": "image", "overwrite": true })
        }
        "job.submit" => json!({ "schema_version": "1", "operation": "imf.sample", "request": { "schema_version": "1", "count": 100000, "execution": seed } }),
        "job.status" | "job.cancel" | "job.result" => json!({ "schema_version": "1", "job_id": "job-..." }),
        "isochrone.interpolate" => json!({"schema_version":"1","artifact_id":"sha256:...","y_column":"LSST_i","x_values":[0.6,0.8]}),
        "isochrone.invert" => json!({"schema_version":"1","artifact_id":"sha256:...","band":"LSST_i","magnitudes":[4.,5.]}),
        "isochrone.magnitude-limit" => json!({"schema_version":"1","artifact_id":"sha256:...","band":"LSST_i","frac_num_sampled":0.1}),
        "isochrone.nearest" => json!({"schema_version":"1","artifact_id":"sha256:...","masses":[0.6,0.8]}),
        "isochrone.weights" | "artifact.clone" => json!({"schema_version":"1","artifact_id":"sha256:..."}),
        "population.surface-density" => {
            json!({"schema_version":"1","surface_brightness":23., "mean_mag":5.,"distance":{"value":5.,"unit":"Mpc"},"pixel_scale_arcsec":0.2})
        }
        "spatial.evaluate" => {
            json!({"schema_version":"1","model":{"kind":"plummer","x_pixel":0.,"y_pixel":0.,"amplitude":1.,"scale_radius_pixels":2.},"x_pixels":[0.,1.],"y_pixels":[0.,0.]})
        }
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
    let raw_inst_omitted_eff_kind = req
        .request
        .get("instrument")
        .and_then(Value::as_object)
        .filter(|m| !m.contains_key("efficiency"))
        .and_then(|m| m.get("kind").and_then(Value::as_str))
        .map(String::from);
    let (obj, exec) = ctx.svc.prepare(req.request).map_err(|e| e.under("/request"))?;
    let resolved = (d.validate)(Value::Object(obj)).map_err(|e| e.under("/request"))?;
    // Use the nested request's limits. This only reads input metadata and
    // tables, never samples a population, renders an image or writes artifacts.
    let nested =
        Ctx { svc: ctx.svc, exec: exec.clone(), operation: d.id, warnings: Default::default(), seed_used: Default::default(), data_ids: Default::default() };
    for field in ["backend", "smooth_backend"] {
        if resolved[field] == "gpu" {
            super::dust::Backend::Gpu.check(&format!("/request/{field}"))?;
        }
    }
    let mut plan = Value::Null;
    match d.id {
        "telescope.fetch" => {
            crate::parse_request::<super::telescope::FetchRequest>(resolved.clone(), "/request")?.preflight(&nested).map_err(|e| e.under("/request"))?
        }
        "psf.build" => {
            super::psf::preflight(&nested, &crate::parse_request(resolved.clone(), "/request")?, None).map_err(|e| e.under("/request"))?;
        }
        "psf.transform" => {
            super::psf::transform_input(&nested, &crate::parse_request(resolved.clone(), "/request")?).map_err(|e| e.under("/request"))?;
        }
        "source.catalog" => {
            let catalog: super::catalog::CatalogRequest = crate::parse_request(resolved.clone(), "/request")?;
            catalog.scan(&nested, exec.max_stars, exec.max_memory_bytes, true, true).map_err(|e| e.under("/request"))?;
        }
        "population.build" => {
            let pop = crate::parse_request(resolved.clone(), "/request")?;
            plan_population(&nested, &pop, &mut plan).map_err(|e| e.under("/request"))?;
        }
        "source.build" => super::source::preflight(&nested, crate::parse_request(resolved.clone(), "/request")?, &mut plan).map_err(|e| e.under("/request"))?,
        "dust.map-build" => {
            let (w, h) = super::dust::map_preflight(&nested, &crate::parse_request(resolved.clone(), "/request")?).map_err(|e| e.under("/request"))?;
            plan = json!({ "width": w, "height": h });
        }
        "dust.los-build" => {
            let (_, _, p) = super::dust::los_preflight(&nested, &crate::parse_request(resolved.clone(), "/request")?).map_err(|e| e.under("/request"))?;
            plan = json!({ "integrated_rows": [p.rows.0, p.rows.1], "rows_per_batch": p.batch_rows, "raw_row_bytes": p.row_bytes, "output_bytes": p.output_bytes });
        }
        "nebula.build" => {
            plan = super::nebula::preflight(&nested, &crate::parse_request(resolved.clone(), "/request")?).map_err(|e| e.under("/request"))?;
        }
        "simulate" => {
            plan = super::simulate::preflight(&nested, resolved.clone(), super::simulate::Action::Validate).map_err(|e| e.under("/request"))?;
        }
        _ => {}
    }
    let mut warnings = Vec::new();
    let needs_seed = match d.id {
        // Simulation preflight has already resolved the actual stochastic stages.
        "simulate" => false,
        "population.build" => resolved["resolved"] != false,
        "source.build" => resolved.get("uniform_surface_brightness").is_some() || resolved.get("population").is_some_and(|p| p["resolved"] != false),
        _ => d.stochastic,
    };
    if needs_seed && exec.seed.is_none() {
        warnings.push("This operation may need execution.seed. Supply a seed for sampling or detector noise.");
    }
    match raw_inst_omitted_eff_kind.as_deref() {
        Some("physical") | Some("bandpasses") => {
            warnings.push("instrument.efficiency was omitted and resolved to 1.0 (ideal 100% throughput, ArtPop 0.1.2 parity). Set instrument.efficiency explicitly or use kind=\"instrumental\" for realistic telescope SNR.");
        }
        Some("filter_curves") => {
            warnings.push("instrument.efficiency was omitted and resolved to 1.0 (physically exact for effective_area_m2 catalogs; ideal 100% throughput for dimensionless throughput curves — runtime execution checks the loaded filter catalog).");
        }
        _ => {}
    }
    let mut full = resolved;
    if let Value::Object(m) = &mut full {
        m.insert("schema_version".into(), json!("1"));
        m.insert("execution".into(), serde_json::to_value(&exec).unwrap());
    }
    let mut report = json!({"operation":d.id,"valid":true,"notes":warnings});
    if !ctx.exec.compact {
        report["resolved_request"] = full;
    }
    if !plan.is_null() {
        report["plan"] = plan;
    }
    ctx.warnings.borrow_mut().extend(nested.warnings.into_inner());
    Ok(OpOutput::new(report))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EstimateRequest {
    pub operation: String,
    pub request: Value,
}

/// Some(true/false) when local data determines whether a sampling table
/// is needed. An uncached magnitude cut leaves the grid cost conditional.
pub(super) fn plan_population(ctx: &Ctx, req: &super::population::BuildRequest, report: &mut Value) -> Result<Option<bool>> {
    let max_stars = ctx.exec.max_stars;
    let (imf, distance_pc) = req.parameters()?;
    let iso = match super::population::resolve_isochrone_opt(ctx, &req.isochrone, "/isochrone", false) {
        Ok((iso, _, _)) => iso,
        Err(reason)
            if reason.code == ErrorCode::ArtifactNotFound || (reason.code == ErrorCode::DataMissing && reason.details.get("fetch_request").is_some()) =>
        {
            ctx.warn("ESTIMATE_FALLBACK", format!("Local isochrone unavailable. Using a population estimate: {}", reason.message));
            let count = match &req.normalization {
                CountOrMass::Count { value } => {
                    report["stars"] = json!({"minimum":0,"maximum":value});
                    report["catalog_bytes_upper_bound"] = json!(value.saturating_mul(108));
                    Some(*value)
                }
                CountOrMass::CurrentMass { value, .. } => {
                    let n = (value / 0.30).ceil() as u64;
                    report["stars"] = json!({"approximate_total_before_mag_limit":n});
                    report["catalog_bytes_approximate"] = json!(n.saturating_mul(108));
                    Some(n)
                }
                CountOrMass::TotalMag { value, band, .. } => {
                    report["stars"] = json!({"note":format!("total_mag ({band} = {value}) requires resolving the isochrone locally")});
                    None
                }
            };
            if let Some(n) = count {
                report["exceeds_max_stars"] = json!(req.resolved && n > max_stars);
            }
            return Ok(req.mag_limit.is_none().then_some(req.resolved));
        }
        Err(e) => return Err(e),
    };
    let ext = req.extinction_mag.resolve(&iso.filters, "/extinction_mag")?;
    let (norm, norm_note) =
        crate::ops::population::resolve_normalization(&req.normalization, &iso, &imf, distance_pc, &ext, req.add_remnants, &req.remnant_model)?;
    let lim = req.magnitude_limit(&iso)?;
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
    let sampled = est.regime != artpop_core::population::SamplingRegime::Unresolved;
    // Retain the typed sampling decision for grid planning.
    report["exceeds_max_stars"] = out["exceeds_max_stars"].clone();
    report["stars"] = out;
    Ok(Some(sampled))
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
    let nested =
        Ctx { svc: ctx.svc, exec: exec.clone(), operation: d.id, warnings: Default::default(), seed_used: Default::default(), data_ids: Default::default() };
    if d.id == "simulate" {
        let summary = super::simulate::preflight(&nested, resolved.clone(), super::simulate::Action::Estimate).map_err(|e| e.under("/request"))?;

        if let Value::Object(fields) = summary {
            est.as_object_mut().unwrap().extend(fields);
        }
    }
    let image_bytes = |w: u64, h: u64, planes: u64| w * h * 8 * planes;
    match d.id {
        "population.build" => {
            let pop = crate::parse_request(resolved, "/request")?;
            plan_population(&nested, &pop, &mut est).map_err(|e| e.under("/request"))?;
            if let Some(kept) = est["stars"]["expected_kept_stars"].as_u64() {
                est["recipe_artifact_bytes_approximate"] = json!(65_536u64);
                est["materialized_catalog_bytes_approximate"] = json!(kept.saturating_mul(108));
            }
        }
        "source.catalog" => {
            let catalog: super::catalog::CatalogRequest = crate::parse_request(resolved, "/request")?;
            let (s, cost) = catalog.scan(ctx, exec.max_stars, exec.max_memory_bytes, true, true).map_err(|e| e.under("/request"))?;
            est["image_pixels"] = json!(s.geometry.width as u64 * s.geometry.height as u64);
            est["catalog_rows_retained"] = json!(cost.rows);
            est["working_catalog_bytes"] = json!(cost.bytes);
        }
        "spatial.grid-build" | "spatial.sample" | "source.build" => {
            let w = resolved.get("width").or_else(|| resolved.pointer("/geometry/width")).and_then(Value::as_u64).unwrap_or(0);
            let h = resolved.get("height").or_else(|| resolved.pointer("/geometry/height")).and_then(Value::as_u64).unwrap_or(0);
            est["image_pixels"] = json!(w * h);
            if d.id == "source.build" {
                super::source::preflight(&nested, crate::parse_request(resolved, "/request")?, &mut est).map_err(|e| e.under("/request"))?;
            }
        }
        "observe.ideal" | "observe.artificial" | "image.convolve" | "image.histogram" => {
            est["note"] = json!(
                "Image size follows the referenced source/image geometry; artificial observations store 2 f64 planes on disk and derive the other 3–4 planes via exact affine transforms."
            );
            if let (Some(w), Some(h)) =
                (resolved.pointer("/geometry/width").and_then(Value::as_u64), resolved.pointer("/geometry/height").and_then(Value::as_u64))
            {
                est["image_bytes"] = json!(image_bytes(w, h, 1));
            }
        }
        "simulate" => {
            est["note"] =
                json!("Star deposition uses bounded chunks. Allow additional memory for catalogs, sampling grids, optics, images and retained outputs.");
        }
        _ => {}
    }
    est["limits"] = serde_json::to_value(&exec).unwrap();
    ctx.warnings.borrow_mut().extend(nested.warnings.into_inner());
    ctx.data_ids.borrow_mut().extend(nested.data_ids.into_inner());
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
            // Dust model (docs/DUST_MODEL.md): dust maps, dust.los-build and dimming in source.build.
            { "topic": "Dust: mixed star-dust geometry", "citation": "Witt, A. N., Thronson, H. A. & Capuano, J. M. 1992, ApJ, 393, 611" },
            { "topic": "Dust: CCM89 extinction law", "citation": "Cardelli, J. A., Clayton, G. C. & Mathis, J. S. 1989, ApJ, 345, 245" },
            { "topic": "Dust: gas column per E(B-V) (dust_per_av_msun_pc2)", "citation": "Bohlin, R. C., Savage, B. D. & Drake, J. F. 1978, ApJ, 224, 132" },
            { "topic": "Dust: A_V/N_H and grain models (dust_per_av_msun_pc2)", "citation": "Draine, B. T. 2003, ARA&A, 41, 241; Weingartner, J. C. & Draine, B. T. 2001, ApJ, 548, 296; Draine, B. T. & Li, A. 2007, ApJ, 657, 810" },
            { "topic": "Dust: Sersic deprojection", "citation": "Prugniel, P. & Simien, F. 1997, A&A, 321, 111; Lima Neto, G. B., Gerbal, D. & Marquez, I. 1999, MNRAS, 309, 481" },
            { "topic": "Dust: thin and thick stellar disks", "citation": "Yoachim, P. & Dalcanton, J. J. 2006, AJ, 131, 226" },
            { "topic": "Dust: dust geometry in spiral galaxies", "citation": "Xilouris, E. M. et al. 1999, A&A, 344, 868; Bianchi, S. 2007, A&A, 471, 765" },
            { "topic": "Dust: dust ring of M104", "citation": "De Looze, I. et al. 2012, MNRAS, 419, 895" },
            { "topic": "Dust: log-normal turbulent density", "citation": "Padoan, P., Nordlund, A. & Jones, B. J. T. 1997, MNRAS, 288, 145" },
            { "topic": "Dust: turbulence forcing parameter", "citation": "Federrath, C., Klessen, R. S. & Schmidt, W. 2008, ApJ, 688, L79; Federrath, C. et al. 2010, A&A, 512, A81; Brunt, C. M. 2010, A&A, 513, A67" },
            { "topic": "Dust: density power spectrum", "citation": "Miville-Deschenes, M.-A. et al. 2010, A&A, 518, L104; Stanimirovic, S. & Lazarian, A. 2001, ApJ, 551, L53" },
            // Ionized gas (docs/NEBULAR_MODEL.md): nebula.build.
            { "topic": "Nebula: star formation rate and H-alpha", "citation": "Kennicutt, R. C. & Evans, N. J. 2012, ARA&A, 50, 531" },
            { "topic": "Nebula: recombination coefficients", "citation": "Draine, B. T. 2011, Physics of the Interstellar and Intergalactic Medium; Osterbrock, D. E. & Ferland, G. J. 2006, Astrophysics of Gaseous Nebulae and Active Galactic Nuclei" },
            { "topic": "Nebula: metal lines and oxygen abundance", "citation": "Curti, M. et al. 2020, MNRAS, 491, 944" },
            { "topic": "Nebula: two-photon continuum", "citation": "Nussbaumer, H. & Schmutz, W. 1984, A&A, 138, 495" },
            { "topic": "Nebula: ionizing output of aging clusters", "citation": "Tenorio-Tagle, G. et al. 2005, ApJ, 628, L13" },
            { "topic": "Nebula: cluster mass function", "citation": "Larsen, S. S. 2009, A&A, 494, 539; Gieles, M. 2009, MNRAS, 394, 2113" },
            { "topic": "Nebula: star cluster complexes", "citation": "Bastian, N. et al. 2005, A&A, 443, 79" },
            { "topic": "Nebula: H II region sizes", "citation": "Stromgren, B. 1939, ApJ, 89, 526; Spitzer, L. 1978, Physical Processes in the Interstellar Medium" },
            { "topic": "Nebula: diffuse ionized gas", "citation": "Belfiore, F. et al. 2022, A&A, 659, A26" },
            { "topic": "Nebula: ionized gas turbulence and layer height", "citation": "Hill, A. S. et al. 2008, ApJ, 686, 363" },
            { "topic": "Nebula: solar oxygen abundance", "citation": "Asplund, M. et al. 2009, ARA&A, 47, 481" },
        ],
        "bundled_data_provenance": provenance,
        "artifacts": used,
    })))
}
