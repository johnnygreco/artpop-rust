//! One observation pipeline for
//! synthesized populations, stored sources and observed catalogs.
//!
//! Stages pass their compact in-memory state (`RecipePopulation`, `RecipeSource`,
//! shared `PreparedSpatial`, PSF kernel, and observation planes) directly without
//! redundant disk round-trips, run multi-band observations & FITS/PNG exports
//! concurrently, and support `outputs.retain` to optionally skip persisting
//! intermediate artifacts when only final products/exports are needed.

use crate::codec::{SourceData, SourceLoad, read_source_columns};
use crate::ops::Timings;
use crate::ops::artifact::{export_fits_slice_in_memory, stream_recipe_population_csv, write_atomic};
use crate::ops::catalog::{self, CatalogRequest};
use crate::ops::dust::Backend;
use crate::ops::image::{RgbOverrideFields, RgbPreset, SmoothBackend, SmoothUnits, collect_rgb_warnings, render_smooth_components, resolve_rgb_options};
use crate::ops::imager::InstrumentSpec;
use crate::ops::population::{BuildRequest as PopulationRequest, MagFrame, build_recipe_population_opt, put_recipe_population};
pub use crate::ops::psf::PsfSpec;
use crate::ops::psf::{ResolvedPsf, resolve_psf_spec};
use crate::ops::source::{SpatialModelSpec, build_recipe_source, recipe_source_summary};
use crate::recipe::{PreparedSpatial, RecipePopulation, RecipeSource};
use crate::store::{AffineTransform, Bundle, Member};
use crate::types::Geometry;
use crate::{Ctx, OpOutput};
use artpop_core::convolve::{Boundary, Method};
use artpop_core::error::{Error, Result};
use artpop_core::image::{Image, InvalidPolicy};
use artpop_core::imager;
use artpop_core::spatial::OutsidePolicy;
use artpop_io::preview::{Colormap, DisplayOptions, Origin, Stretch};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;

fn retain_outside() -> OutsidePolicy {
    OutsidePolicy::RetainMarked
}
fn yes() -> bool {
    true
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceSpec {
    pub spatial_model: SpatialModelSpec,
    pub geometry: Geometry,
    /// Shift `[dx, dy]` in pixels relative to the frame model center (`((width - 1)/2, (height - 1)/2)`
    /// for `pixel-centers-v1`, or `(width/2, height/2)` for `artpop-0.1.2`); `+x` points right and `+y`
    /// points upward in `origin: "lower"` images (increasing row index).
    #[serde(default)]
    pub offset_pixels: [f64; 2],
    #[serde(default = "retain_outside")]
    pub outside: OutsidePolicy,
    #[serde(default)]
    pub label_type: Option<String>,
    #[serde(default = "yes")]
    pub smooth_light: bool,
    /// Optional foreground/field stars injected directly on top of the simulated source before PSF convolution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_stars: Option<crate::ops::source::InlineStarsInput>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationSpec {
    pub bandpass: String,
    /// Required for artificial observations.
    #[serde(default)]
    pub exposure_s: Option<f64>,
    #[serde(default)]
    pub sky_sb_mag_arcsec2: Option<f64>,
    /// Optional per-band PSF (imported artifact or analytic spec); overrides top-level `psf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psf: Option<PsfSpec>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RenderKind {
    Ideal,
    Artificial,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
pub enum OutputUnit {
    /// AB surface brightness per pixel solid angle.
    #[serde(rename = "MJy/sr")]
    MjySr,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenderSpec {
    pub kind: RenderKind,
    /// Default to zero padding for a telescope preset, wrap otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<Boundary>,
    /// Calibrated flux zero point (default 27). Mutually exclusive with output_unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_zpt: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_unit: Option<OutputUnit>,
    /// Linear deposition preserves interior point centroids but can slightly broaden the PSF.
    #[serde(default)]
    pub point_sampling: artpop_core::image::PointSampling,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExportKind {
    Fits,
    Png,
    Csv,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RetainKind {
    Isochrone,
    Population,
    Source,
    Psf,
    Observations,
}

fn default_rgb_filename() -> String {
    "composite.png".into()
}
fn default_rgb_preset() -> RgbPreset {
    RgbPreset::Galaxy
}
fn default_rgb_max_size() -> usize {
    1200
}
fn default_rgb_origin() -> Origin {
    Origin::Lower
}

/// Directly render a presentation-grade color RGB PNG from the simulated bands in memory
/// (no intermediate FITS files required).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulateRgbSpec {
    /// Output PNG filename inside `outputs.directory` (default: `"composite.png"`).
    #[serde(default = "default_rgb_filename")]
    pub filename: String,
    /// Named rendering preset. Explicit display options override the preset.
    #[serde(default = "default_rgb_preset")]
    pub preset: RgbPreset,
    /// Optional ordered subset of observed bandpasses to composite (default: all observations).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<Vec<String>>,
    /// Maximum output side in pixels (default: `1200`).
    #[serde(default = "default_rgb_max_size")]
    pub max_size: usize,
    /// Image vertical origin (`lower` FITS convention [default] or `upper`).
    #[serde(default = "default_rgb_origin")]
    pub origin: Origin,
    /// Optional per-band multiplicative flux scales (matching `bands` or `observations` order).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scales: Option<Vec<f64>>,
    #[serde(flatten)]
    pub options: RgbOverrideFields,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct OutputsSpec {
    /// Directory for exported files and replayable simulation.json (omit to keep artifacts only).
    #[serde(default)]
    pub directory: Option<String>,
    /// Keep all applicable stages by default. Use `[]` for exports only.
    /// A retained source or population also stores its dependencies.
    /// Without a directory, a requested RGB preview is always stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retain: Option<Vec<RetainKind>>,
    /// Extra files to write in the output directory. Defaults to FITS unless RGB is requested.
    #[serde(default)]
    pub export_formats: Vec<ExportKind>,
    /// Optional subset of FITS planes to export for artificial observations
    /// (e.g. `["image"]` for clean calibrated band FITS only; default exports `image`, `source_counts`, `raw_counts`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fits_planes: Option<Vec<String>>,
    /// Render a presentation-grade RGB composite PNG directly from the simulated bands (default: none).
    /// Include `fits` in `export_formats` to save the individual bands alongside the composite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb: Option<SimulateRgbSpec>,
    /// Also export variance planes for artificial observations.
    #[serde(default)]
    pub include_variance: bool,
    #[serde(default)]
    pub overwrite: bool,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("oneOf" = [
    {"required":["population","source"]}, {"required":["catalog"]}, {"required":["source_artifact_id"]}
], "dependentRequired" = {"population":["source"], "source":["population"]}))]
pub struct SimulationRequest {
    /// Stellar population synthesis. Also supply source.
    #[serde(default, deserialize_with = "crate::types::present_field", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "PopulationRequest")]
    pub population: Option<PopulationRequest>,
    /// Spatial distribution and image geometry for a population.
    #[serde(default, deserialize_with = "crate::types::present_field", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "SourceSpec")]
    pub source: Option<SourceSpec>,
    /// Observed photometry from inline sources or a CSV table.
    #[serde(default, deserialize_with = "crate::types::present_field", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CatalogRequest")]
    pub catalog: Option<Box<CatalogRequest>>,
    /// ID of a source previously built, composed or retained.
    #[serde(default, deserialize_with = "crate::types::present_field", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub source_artifact_id: Option<String>,
    /// Optional AB field stars, galaxies, CSV overlays and patchy foreground extinction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<super::field::FieldSpec>,
    /// Shared PSF (analytic, per-band reference or imported PSF artifact); `pixel_scale_arcsec` defaults to source geometry's.
    #[serde(default)]
    pub psf: Option<PsfSpec>,
    #[serde(default)]
    pub instrument: Option<InstrumentSpec>,
    /// Telescope calibration, sky, plate scale and per-band PSFs. Replaces instrument.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telescope: Option<super::telescope::Preset>,
    #[serde(default)]
    pub observations: Vec<ObservationSpec>,
    /// Telescope presets default to an artificial exposure and a zero-padded boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render: Option<RenderSpec>,
    /// Where Sérsic, spiral and disk smooth light is evaluated: `cpu` (canonical f64), `gpu` (f32) or `auto`.
    #[serde(default, skip_serializing_if = "Backend::is_cpu")]
    pub smooth_backend: Backend,
    #[serde(default)]
    pub outputs: OutputsSpec,
}

enum Input {
    Population(Box<(PopulationRequest, SourceSpec)>),
    Catalog(Box<CatalogRequest>),
    Stored(Box<crate::store::Loaded>),
}

struct Plan {
    field: Option<super::field::FieldSpec>,
    telescope: Option<super::telescope::Preset>,
    input: Input,
    psf: Option<PsfSpec>,
    instrument: Option<InstrumentSpec>,
    observations: Vec<ObservationSpec>,
    render: RenderSpec,
    smooth_backend: Backend,
    outputs: OutputsSpec,
}

enum PreparedSource {
    Recipe(Box<RecipeSource>, PreparedSpatial),
    Catalog(Box<SourceData>),
}

const REPLAY: &str = "simulation.json";

pub fn run(ctx: &Ctx, req: SimulationRequest) -> Result<OpOutput> {
    let directory = req.outputs.directory.as_ref().map(|raw| ctx.read_path(raw, "/outputs/directory")).transpose()?;
    let overwrite = req.outputs.overwrite;
    let mut resolved = if !ctx.exec.compact || directory.is_some() { json!(req) } else { Value::Null };
    let mut output = render_plan(ctx, req.plan(ctx)?, Action::Render)?;
    if let Some(dir) = directory {
        resolved["schema_version"] = json!(crate::SCHEMA_VERSION);
        resolved["execution"] = json!(ctx.exec);
        let path = dir.join(REPLAY);
        let data = serde_json::to_vec_pretty(&resolved).map_err(|e| Error::io(e.to_string()))?;
        write_atomic(&path, &data, overwrite)?;
        output.result["configuration_path"] = json!(path);
    }
    output.resolved = resolved;
    Ok(output)
}

fn resolve_render(render: Option<RenderSpec>, telescope: bool) -> Result<RenderSpec> {
    match render {
        Some(r) => Ok(r),
        None if telescope => {
            Ok(RenderSpec { kind: RenderKind::Artificial, boundary: None, output_zpt: None, output_unit: None, point_sampling: Default::default() })
        }
        None => Err(Error::invalid("/render", "Supply a render specification or telescope preset.")),
    }
}

impl SimulationRequest {
    pub(crate) fn bind_filters(&mut self) -> Result<()> {
        if let (Some(preset), Some(pop), Some(source)) = (&mut self.telescope, &mut self.population, &mut self.source) {
            preset.bind_columns(Some((pop, source)), &mut self.observations, &mut self.outputs, None)?;
        }
        Ok(())
    }

    fn plan(mut self, ctx: &Ctx) -> Result<Plan> {
        self.bind_filters()?;
        self.smooth_backend.preflight("/smooth_backend")?;
        let Self { population, source, catalog, source_artifact_id, field, psf, instrument, observations, render, smooth_backend, outputs, telescope } = self;
        let input = match (population, source, catalog, source_artifact_id) {
            (Some(pop), Some(source), None, None) => {
                if matches!(source.spatial_model, SpatialModelSpec::Positions { .. }) {
                    return Err(Error::invalid("/source/spatial_model", "Build explicit positions with source.build and supply source_artifact_id."));
                }
                Input::Population(Box::new((pop, source)))
            }
            (None, None, Some(catalog), None) => Input::Catalog(catalog),
            (None, None, None, Some(id)) => {
                let source = ctx.store().load(&id, "/source_artifact_id", &["source"])?;
                Input::Stored(Box::new(source))
            }
            _ => return Err(Error::invalid("", "Choose exactly one input: population with source, catalog, or source_artifact_id.")),
        };
        if !matches!(input, Input::Population(_)) {
            if outputs.export_formats.contains(&ExportKind::Csv) {
                return Err(Error::invalid("/outputs/export_formats", "Population CSV export requires a population model."));
            }
            if outputs.retain.as_ref().is_some_and(|v| v.iter().any(|k| matches!(k, RetainKind::Isochrone | RetainKind::Population))) {
                return Err(Error::invalid("/outputs/retain", "Catalog and stored inputs can retain source, psf and observations."));
            }
        }
        let render = resolve_render(render, telescope.is_some())?;
        Ok(Plan { field, input, psf, instrument, observations, render, smooth_backend, outputs, telescope })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    Render,
    Validate,
    Estimate,
}

pub(super) fn preflight(ctx: &Ctx, v: Value, action: Action) -> Result<Value> {
    let req: SimulationRequest = crate::parse_request(v, "")?;
    render_plan(ctx, req.plan(ctx)?, action).map(|out| out.result)
}

fn select_simulated_filters(population: &mut PopulationRequest, observations: &[ObservationSpec]) {
    // When an inline MIST isochrone omits `filters` and the isochrone artifact is not retained,
    // automatically restrict conversion to only the bands actually used by this simulation
    // (avoids MISSING_ZEROPOINT / mixed-system failures on unrelated columns like JWST NIRCAM_F140W or Gaia_G_MAW).
    if let crate::ops::population::IsochroneInput::Mist(ref mut m) = population.isochrone
        && m.filters.is_none()
    {
        let mut needed: Vec<String> = Vec::new();
        let mut push_band = |b: &str| {
            if !needed.iter().any(|x| artpop_core::filters::bands_match(x, b)) {
                needed.push(b.to_string());
            }
        };
        for obs in observations {
            push_band(&obs.bandpass);
        }
        if let Some(ref ml) = population.mag_limit {
            push_band(&ml.band);
        }
        if let crate::types::CountOrMass::TotalMag { ref band, .. } = population.normalization {
            push_band(band);
        }
        if let crate::types::Extinction::PerBand(ref map) = population.extinction_mag {
            for k in map.keys() {
                push_band(k);
            }
        }
        if !needed.is_empty() {
            m.filters = Some(needed);
        }
    }
}

fn prepare_population(
    ctx: &Ctx,
    population: &PopulationRequest,
    source: &SourceSpec,
    grid_budget: u64,
    retains: impl Fn(RetainKind) -> bool,
    stages: &mut serde_json::Map<String, Value>,
    artifacts: &mut Vec<crate::store::ArtifactRef>,
) -> Result<(PreparedSource, Option<String>, RecipePopulation, Option<String>)> {
    let persist_iso = retains(RetainKind::Isochrone) || retains(RetainKind::Population) || retains(RetainKind::Source);
    let (rp, iso_id, iso_ref) = build_recipe_population_opt(ctx, population, "component-0", persist_iso).map_err(|e| e.under("/population"))?;
    if retains(RetainKind::Isochrone)
        && let Some(i) = iso_ref
    {
        artifacts.push(i);
    }
    let pop_ref = if retains(RetainKind::Population) || retains(RetainKind::Source) {
        let r = put_recipe_population(ctx, &rp, iso_id.iter().cloned().collect()).map_err(|e| e.under("/population"))?;
        let id = r.artifact_id.clone();
        if retains(RetainKind::Population) {
            artifacts.push(r);
        }
        Some(id)
    } else {
        None
    };
    let mut pop_stage = json!({
        "filters": rp.filters,
        "magnitude_system": rp.magnitude_system,
        "num_components": rp.components.len(),
        "num_stars_discrete": rp.num_stars,
        "total_mass_msun": rp.components.iter().map(|c| c.total_mass).sum::<f64>(),
        "isochrone_artifact_id": iso_id,
    });
    if retains(RetainKind::Population) {
        pop_stage["population_artifact_id"] = json!(pop_ref);
    }
    stages.insert("population".into(), pop_stage);

    // 2. Source (build once in memory, retaining the prepared Sérsic/grid table
    //    to share across all band observations!).
    let (rs, prep_spatial) = build_recipe_source(
        ctx,
        &rp,
        pop_ref.as_deref(),
        &source.spatial_model,
        &source.geometry,
        source.offset_pixels,
        source.outside,
        source.label_type.as_deref(),
        source.smooth_light,
        None,
        grid_budget,
    )
    .map_err(|e| e.under("/source"))?;
    let mut src_stage = recipe_source_summary(&rs);
    let src_id = if retains(RetainKind::Source) {
        let (mut meta, members) = crate::recipe::source_recipe_bundle(
            &rs.geometry,
            &rs.bands,
            &rs.magnitude_system,
            rs.num_stars,
            rs.inside_count,
            rs.labels.as_ref(),
            &rs.smooth,
            &rs.components,
            rs.provenance.clone(),
            &rs.recipe,
            &rs.isochrones,
            rs.grid_weights.as_ref(),
        );
        if let Some(inline) = &source.inline_stars {
            meta["render_overlay"] = json!({"inline_stars":inline, "offset_pixels":source.offset_pixels, "outside":source.outside});
        }
        let r = ctx.put("source", meta, members, pop_ref.iter().cloned().collect()).map_err(|e| e.under("/source"))?;
        let id = r.artifact_id.clone();
        src_stage["source_artifact_id"] = json!(id);
        src_stage["population_artifact_id"] = json!(pop_ref);
        artifacts.push(r);
        Some(id)
    } else {
        None
    };
    stages.insert("source".into(), src_stage);

    Ok((PreparedSource::Recipe(Box::new(rs), prep_spatial), src_id, rp, pop_ref))
}

/// Read only the metadata needed for camera binding and early checks.
/// Native MIST columns and missing zero points can change the final system.
struct Photometry {
    bands: Option<Vec<String>>,
    system: Option<String>,
}

impl Input {
    fn photometry(&self, ctx: &Ctx) -> Result<Photometry> {
        use super::population::IsochroneInput;
        let (bands, system) = match self {
            Input::Population(build) => match &build.0.isochrone {
                IsochroneInput::Artifact(a) => {
                    let iso = ctx.store().load(&a.artifact_id, "/population/isochrone/artifact_id", &["isochrone"])?;
                    (Some(iso.meta("filters")?), Some(iso.meta("magnitude_system")?))
                }
                IsochroneInput::Mist(m) => {
                    let fixed = !m.magnitude_system.eq_ignore_ascii_case("native") && m.missing_zeropoint == super::isochrone::MissingZeropoint::Error;
                    (m.filters.clone(), fixed.then(|| m.magnitude_system.clone()))
                }
            },
            Input::Catalog(c) => {
                let bands = c
                    .sources
                    .as_ref()
                    .and_then(|r| r.first())
                    .map(|r| r.magnitudes().keys().cloned().collect())
                    .or_else(|| c.csv.as_ref().map(|v| v.magnitude_columns.keys().cloned().collect()));
                (bands, Some(c.magnitude_system.clone()))
            }
            Input::Stored(source) => (Some(source.meta("bands")?), Some(source.meta("magnitude_system")?)),
        };
        Ok(Photometry { bands, system })
    }
}

fn check_photometry(system: &str, field: bool, telescope: bool) -> Result<()> {
    if !system.eq_ignore_ascii_case("AB") {
        if field {
            return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, "A field requires a source in AB magnitudes.").at("/field"));
        }
        if telescope && system != "unspecified" {
            return Err(
                Error::new(artpop_core::ErrorCode::UnitMismatch, "Telescope calibrations use AB magnitudes. Supply source photometry in AB.").at("/telescope")
            );
        }
    }
    Ok(())
}

// Resolve band names before constructing per-band PSFs. MIST short names
// were expanded by bind_filters, so only bind against imported columns.
fn resolve_optics(ctx: &Ctx, req: &mut Plan, available: Option<&[String]>) -> Result<Option<Value>> {
    let mut telescope_stage = None;
    if let Some(telescope) = &mut req.telescope {
        if let Some(names) = available
            && !matches!(&req.input, Input::Population(p) if matches!(p.0.isochrone, super::population::IsochroneInput::Mist(_)))
        {
            let pop = match &mut req.input {
                Input::Population(build) => Some((&mut build.0, &mut build.1)),
                _ => None,
            };
            telescope.bind_columns(pop, &mut req.observations, &mut req.outputs, Some(names))?;
        }
        let (scale, stage) = telescope.apply(ctx, &mut req.observations, &mut req.instrument, req.psf.is_some())?;
        match &mut req.input {
            Input::Population(build) => {
                build.1.geometry.pixel_scale_arcsec.get_or_insert(scale);
            }
            Input::Catalog(c) => {
                c.geometry.pixel_scale_arcsec.get_or_insert(scale);
            }
            Input::Stored(_) => (),
        }
        if let Some(csv) = req.field.as_mut().and_then(|f| f.csv.as_mut()) {
            telescope.bind_field_csv(csv, &req.observations)?;
        }
        telescope_stage = Some(stage);
    }
    // A top-level reference is a template. Materialize it once per actual
    // observation, respecting any more specific per-band PSF override.
    let reference = if matches!(req.psf, Some(PsfSpec::Build(super::psf::BuildRequest::Reference(_)))) { req.psf.take() } else { None };
    for (i, obs) in req.observations.iter_mut().enumerate() {
        if obs.psf.is_none()
            && let Some(PsfSpec::Build(super::psf::BuildRequest::Reference(template))) = &reference
        {
            obs.psf = Some(PsfSpec::Build(super::psf::BuildRequest::Reference(template.clone())));
        }
        super::psf::bind_reference(&mut obs.psf, &obs.bandpass).map_err(|e| e.under(&format!("/observations/{i}/psf")))?;
    }
    Ok(telescope_stage)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Plane {
    Image,
    Source,
    Raw,
    Variance,
    CalibratedVariance,
}

impl Plane {
    fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Source => "source_counts",
            Self::Raw => "raw_counts",
            Self::Variance => "expected_variance_counts",
            Self::CalibratedVariance => "expected_variance_calibrated",
        }
    }

    fn filename(self, band: &str) -> String {
        format!("{band}_{}.fits", self.name())
    }
}

fn preview_name(band: &str) -> String {
    format!("{band}_preview.png")
}

struct ExportPlan {
    directory: Option<(String, PathBuf)>,
    planes: Vec<Plane>,
    preview: bool,
}

impl ExportPlan {
    fn resolve(ctx: &Ctx, req: &Plan) -> Result<Self> {
        let out = &req.outputs;
        let ideal = req.render.kind == RenderKind::Ideal;
        let mut planes = vec![Plane::Image];
        if !ideal {
            planes.extend([Plane::Source, Plane::Raw, Plane::Variance, Plane::CalibratedVariance]);
        }
        if let Some(names) = &out.fits_planes {
            if names.is_empty() {
                return Err(Error::invalid("/outputs/fits_planes", "Select at least one available FITS plane."));
            }
            for (i, name) in names.iter().enumerate() {
                if !planes.iter().any(|p| p.name() == name) || names[..i].contains(name) {
                    return Err(Error::invalid(&format!("/outputs/fits_planes/{i}"), format!("Unavailable or duplicate FITS plane '{name}'."))
                        .with_details(json!({"available":planes.iter().map(|p|p.name()).collect::<Vec<_>>()})));
                }
            }
            planes.retain(|p| names.iter().any(|name| name == p.name()));
        } else if !out.include_variance {
            planes.truncate(3);
        }
        if let Some(rgb) = &out.rgb
            && (rgb.filename.contains(['/', '\\', ':', '\0'])
                || rgb.filename.contains("..")
                || !std::path::Path::new(&rgb.filename).extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
        {
            return Err(Error::invalid("/outputs/rgb/filename", "Use a plain PNG filename ending in .png."));
        }
        let Some(raw) = &out.directory else {
            return Ok(Self { directory: None, planes: vec![], preview: false });
        };
        let dir = ctx.read_path(raw, "/outputs/directory")?;
        if !out.export_formats.contains(&ExportKind::Fits) {
            planes.clear();
        }
        let preview = out.export_formats.contains(&ExportKind::Png);
        let mut seen = std::collections::HashSet::new();
        let mut reserve = |name: String| -> Result<()> {
            if !seen.insert(name.to_lowercase()) {
                return Err(Error::invalid("/outputs", format!("Multiple outputs target '{name}'.")));
            }
            let path = dir.join(&name);
            if !out.overwrite && path.exists() {
                return Err(Error::new(artpop_core::ErrorCode::IoError, format!("Output file {} already exists.", path.display())).at("/outputs/overwrite"));
            }
            Ok(())
        };
        reserve(REPLAY.into())?;
        for obs in &req.observations {
            for p in &planes {
                reserve(p.filename(&obs.bandpass))?;
            }
            if preview {
                reserve(preview_name(&obs.bandpass))?;
            }
        }
        if let Some(rgb) = &out.rgb {
            reserve(rgb.filename.clone())?;
        }
        if out.export_formats.contains(&ExportKind::Csv) {
            reserve("population.csv".into())?;
        }
        Ok(Self { directory: Some((raw.clone(), dir)), planes, preview })
    }
}

type ResolvedRgb = (Vec<usize>, f64, f64, artpop_io::preview::RgbAdvancedOptions);

impl SimulateRgbSpec {
    fn band<'a, T>(&self, index: usize, name: &'a str, image: T, known_sky_sigma: Option<f64>) -> artpop_io::preview::BandInput<'a, T> {
        artpop_io::preview::BandInput {
            image,
            scale: self.scales.as_ref().map_or(1., |s| s[index]),
            wavelength_um: artpop_io::preview::filter_wavelength_um(name),
            hue_deg: None,
            known_sky_sigma,
            label: Some(name),
        }
    }

    fn identity(&self, count: usize, adv: &artpop_io::preview::RgbAdvancedOptions) -> bool {
        matches!(self.preset, RgbPreset::Lupton) && count == 3 && adv.hue_range.is_none()
    }
}

fn resolve_rgb(req: &Plan, geometry: &Geometry) -> Result<Option<ResolvedRgb>> {
    let rgb_resolved = if let Some(ref rgb) = req.outputs.rgb {
        let indices: Vec<usize> = match &rgb.bands {
            Some(bs) => {
                if bs.len() < 2 {
                    return Err(Error::invalid("/outputs/rgb/bands", "outputs.rgb.bands needs at least 2 bandpasses."));
                }
                let mut idxs = Vec::with_capacity(bs.len());
                for (bi, b) in bs.iter().enumerate() {
                    let pos = req
                        .observations
                        .iter()
                        .position(|o| o.bandpass == *b || artpop_core::filters::bands_match(&o.bandpass, b))
                        .ok_or_else(|| Error::invalid(&format!("/outputs/rgb/bands/{bi}"), format!("RGB band '{b}' is not in observations.")))?;
                    idxs.push(pos);
                }
                idxs
            }
            None => {
                if req.observations.len() < 2 {
                    return Err(Error::invalid("/outputs/rgb", "outputs.rgb requires at least 2 observed bands."));
                }
                (0..req.observations.len()).collect()
            }
        };
        if let Some(ref sc) = rgb.scales
            && sc.len() != indices.len()
        {
            return Err(Error::invalid("/outputs/rgb/scales", format!("outputs.rgb.scales length ({}) must match band count ({}).", sc.len(), indices.len())));
        }
        let (q, stretch, adv) = resolve_rgb_options(Some(rgb.preset), &rgb.options);
        artpop_io::preview::validate_multiband_rgb_options(q, stretch, rgb.options.minimum, Some((geometry.width, geometry.height)), &adv)
            .map_err(|e| e.under("/outputs/rgb"))?;
        let bands: Vec<_> = indices.iter().enumerate().map(|(bi, &idx)| rgb.band(bi, &req.observations[idx].bandpass, (), None)).collect();
        artpop_io::preview::validate_rgb_bands(&bands, rgb.identity(bands.len(), &adv), &adv).map_err(|e| e.under("/outputs/rgb"))?;
        Some((indices, q, stretch, adv))
    } else {
        None
    };
    Ok(rgb_resolved)
}

#[derive(Deserialize)]
pub(crate) struct Overlay {
    inline_stars: super::source::InlineStarsInput,
    offset_pixels: [f64; 2],
    outside: OutsidePolicy,
}

impl Overlay {
    fn inputs(&self) -> (&super::source::InlineStarsInput, [f64; 2], OutsidePolicy) {
        (&self.inline_stars, self.offset_pixels, self.outside)
    }

    pub(super) fn observe(
        &self,
        ctx: &Ctx,
        geometry: &Geometry,
        band: &str,
        scale: f64,
        conv: artpop_core::spatial::Coordinates,
        img: &mut Image,
    ) -> Result<artpop_core::image::DepositStats> {
        let obs = ObservationSpec { bandpass: band.into(), exposure_s: None, sky_sb_mag_arcsec2: None, psf: None };
        let stars = prepare_stars(ctx, &[obs], geometry, self.inputs())?;
        stars.deposit(img, conv, Default::default(), 0, scale)
    }
}

struct PreparedInline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    inside: Vec<bool>,
    band_mags: Vec<Vec<f64>>,
    total: usize,
    outside_marked: u64,
    outside_dropped: u64,
    magnitude_system: Option<String>,
    digest: String,
}
impl PreparedInline {
    fn deposit(
        &self,
        img: &mut Image,
        conv: artpop_core::spatial::Coordinates,
        sampling: artpop_core::image::PointSampling,
        bi: usize,
        scale: f64,
    ) -> Result<artpop_core::image::DepositStats> {
        let weights: Vec<_> = self.band_mags[bi].iter().map(|&m| scale * 10f64.powf(-0.4 * m)).collect();
        let (extra, stats) = sampling.deposit(conv, img.width, img.height, &self.xs, &self.ys, Some(&weights), Some(&self.inside), InvalidPolicy::Error)?;
        for (dst, amount) in img.data.iter_mut().zip(extra.data) {
            *dst += amount;
        }
        Ok(stats)
    }
}

fn prepare_inline(ctx: &Ctx, req: &Plan, geometry: &Geometry, source_spec: Option<&SourceSpec>) -> Result<Option<PreparedInline>> {
    let replay: Option<Overlay> = match &req.input {
        Input::Stored(l) if l.manifest.metadata.get("render_overlay").is_some() => Some(l.meta("render_overlay")?),
        _ => None,
    };
    let overlay = source_spec.and_then(|s| s.inline_stars.as_ref().map(|v| (v, s.offset_pixels, s.outside))).or_else(|| replay.as_ref().map(Overlay::inputs));
    overlay.map(|v| prepare_stars(ctx, &req.observations, geometry, v)).transpose()
}

fn prepare_stars(
    ctx: &Ctx,
    observations: &[ObservationSpec],
    geometry: &Geometry,
    (inl, offset, outside): (&super::source::InlineStarsInput, [f64; 2], OutsidePolicy),
) -> Result<PreparedInline> {
    if inl.stars.len() > ctx.config().limits.max_inline_values {
        return Err(Error::new(artpop_core::ErrorCode::ResourceLimit, "Inline stars exceed max_inline_values; use a CSV catalog.").at("/source/inline_stars"));
    }
    let mut xs = Vec::with_capacity(inl.stars.len());
    let mut ys = Vec::with_capacity(inl.stars.len());
    let mut inside = Vec::with_capacity(inl.stars.len());
    let mut band_mags: Vec<Vec<f64>> = vec![Vec::with_capacity(inl.stars.len()); observations.len()];
    let (mut outside_marked, mut outside_dropped) = (0u64, 0u64);
    let g = geometry;
    for (r, star) in inl.stars.iter().enumerate() {
        let sp = inl.star_pointer("/source/inline_stars", r);
        let x = star.x + offset[0];
        let y = star.y + offset[1];
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::nonfinite(&sp, "Inline star coordinate is not finite."));
        }
        let ins = g.coordinates.inside(x, y, g.width, g.height);
        if !ins {
            match outside {
                OutsidePolicy::Error => {
                    return Err(Error::new(artpop_core::ErrorCode::OutOfDomain, format!("Inline star {r} lies outside the frame.")).at("/source/outside"));
                }
                OutsidePolicy::Drop => {
                    outside_dropped += 1;
                    continue;
                }
                OutsidePolicy::RetainMarked => {
                    outside_marked += 1;
                }
            }
        }
        for (bi, obs) in observations.iter().enumerate() {
            let m = star
                .mags
                .get(&obs.bandpass)
                .or_else(|| star.mags.iter().find(|(k, _)| artpop_core::filters::bands_match(k, &obs.bandpass)).map(|(_, v)| v))
                .copied()
                .ok_or_else(|| {
                    Error::invalid(
                        &format!("{sp}/apparent_magnitudes"),
                        format!("Inline star {r} is missing magnitude for observed bandpass '{}'.", obs.bandpass),
                    )
                })?;
            if !m.is_finite() {
                return Err(Error::nonfinite(&format!("{sp}/apparent_magnitudes/{}", obs.bandpass), "Inline star magnitude must be finite."));
            }
            band_mags[bi].push(m);
        }
        xs.push(x);
        ys.push(y);
        inside.push(ins);
    }
    let digest = format!("sha256:{}", crate::store::sha256_hex(&serde_json::to_vec(&inl.stars).map_err(|e| Error::internal(e.to_string()))?));
    Ok(PreparedInline {
        xs,
        ys,
        inside,
        band_mags,
        total: inl.stars.len(),
        outside_marked,
        outside_dropped,
        magnitude_system: inl.magnitude_system.clone(),
        digest,
    })
}

fn resolve_units(req: &Plan, geometry: &Geometry, photometry: &Photometry) -> Result<(f64, String)> {
    let sampling = req.render.point_sampling;
    if sampling == artpop_core::image::PointSampling::Linear && geometry.coordinates != artpop_core::spatial::Coordinates::PixelCentersV1 {
        return Err(Error::invalid("/render/point_sampling", "Linear deposition requires pixel-centers-v1."));
    }
    let (output_zpt, unit) = match (req.render.output_zpt, req.render.output_unit) {
        (Some(_), Some(_)) => return Err(Error::invalid("/render/output_unit", "Choose output_unit or output_zpt.")),
        (_, Some(OutputUnit::MjySr)) => {
            if photometry.system.as_ref().is_some_and(|s| !s.eq_ignore_ascii_case("AB")) {
                return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, "MJy/sr requires AB magnitudes.").at("/render/output_unit"));
            }
            let omega = (geometry.pixel_scale("/source/geometry")? / 3600.).to_radians().powi(2);
            (2.5 * (3631. / (1e6 * omega)).log10(), String::from("MJy/sr"))
        }
        (z, None) => {
            let z = z.unwrap_or(27.);
            (z, format!("flux (zpt={z})"))
        }
    };
    if !output_zpt.is_finite() || !(10f64.powf(0.4 * output_zpt).is_normal()) {
        return Err(Error::invalid("/render/output_zpt", "Use a finite zero point with a representable flux scale."));
    }
    Ok((output_zpt, unit))
}

fn check_systems(source: Option<&str>, instrument: Option<&imager::Instrument>, overlay: Option<&PreparedInline>) -> Result<()> {
    let detector = instrument.map(|v| v.magnitude_system.as_str());
    if let (Some(system), Some(expected)) = (source, detector)
        && system != "unspecified"
        && !expected.eq_ignore_ascii_case(system)
    {
        return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, format!("Source magnitudes are {system} but the instrument expects {expected}."))
            .at("/instrument/magnitude_system"));
    }
    if let Some(system) = overlay.and_then(|v| v.magnitude_system.as_deref())
        && [source, detector].into_iter().flatten().any(|other| other != "unspecified" && !other.eq_ignore_ascii_case(system))
    {
        return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, "Inline star magnitude system differs from the scene.")
            .at("/source/inline_stars/magnitude_system"));
    }
    Ok(())
}

/// Resolved once before sampling, opening reference optics or publishing any files.
struct BandCalibration {
    scale: f64,
    sky: f64,
    calibration: f64,
}

struct Camera {
    inst_built: Option<imager::Instrument>,
    calibration: Vec<BandCalibration>,
    obs_seed: Option<artpop_core::rng::Seed>,
    boundary: Boundary,
    output_zpt: f64,
    unit: String,
    catalog_budget: u64,
    rgb_resolved: Option<ResolvedRgb>,
    exports: ExportPlan,
    field: Option<super::field::Field>,
    prepared_inline: Option<PreparedInline>,
    telescope_stage: Option<Value>,
    effective: Value,
}

fn render_plan(ctx: &Ctx, req: Plan, action: Action) -> Result<OpOutput> {
    let catalog = matches!(req.input, Input::Catalog(_));
    prepare_and_render(ctx, req, action).map_err(|mut e| {
        if catalog
            && let Some(path) = &mut e.path
            && path.starts_with("/source/geometry")
        {
            *path = path.replacen("/source/", "/catalog/", 1);
        }
        e
    })
}

fn prepare_and_render(ctx: &Ctx, mut req: Plan, action: Action) -> Result<OpOutput> {
    let validate_only = action != Action::Render;
    let photometry = req.input.photometry(ctx)?;
    let mut telescope_stage = resolve_optics(ctx, &mut req, photometry.bands.as_deref())?;
    if !req.outputs.retains(RetainKind::Isochrone)
        && let Input::Population(build) = &mut req.input
    {
        select_simulated_filters(&mut build.0, &req.observations);
    }
    let stored_geometry: Geometry;
    let (geometry, source_spec) = match &req.input {
        Input::Population(build) => (&build.1.geometry, Some(&build.1)),
        Input::Catalog(c) => (&c.geometry, None),
        Input::Stored(source) => {
            stored_geometry = source.meta("geometry")?;
            (&stored_geometry, None)
        }
    };
    if let Some(stage) = telescope_stage.as_mut() {
        stage["pixel_scale_arcsec"] = json!(geometry.pixel_scale("/source/geometry")?);
    }
    let (output_zpt, unit) = resolve_units(&req, geometry, &photometry)?;
    if req.observations.is_empty() {
        return Err(Error::invalid("/observations", "Give at least one observation."));
    }
    if req.render.kind == RenderKind::Artificial && req.instrument.is_none() {
        return Err(Error::invalid("/instrument", "Artificial observations need an instrument."));
    }
    if req.outputs.directory.is_none() && !req.outputs.export_formats.is_empty() {
        ctx.warn("EXPORTS_SKIPPED", "outputs.export_formats was given without outputs.directory; only artifacts were produced.");
    }
    if req.outputs.directory.is_some() && req.outputs.export_formats.is_empty() && req.outputs.rgb.is_none() {
        req.outputs.export_formats.push(ExportKind::Fits);
    }
    for (i, obs) in req.observations.iter().enumerate() {
        if obs.bandpass.trim().is_empty() || obs.bandpass.contains(['/', '\\', ':', '\0']) {
            return Err(Error::invalid(&format!("/observations/{i}/bandpass"), "Supply a nonempty band name without path separators."));
        }
        if req.render.kind == RenderKind::Artificial && !obs.exposure_s.is_some_and(|s| s > 0.0) {
            return Err(Error::invalid(&format!("/observations/{i}/exposure_s"), "Artificial observations need a positive exposure_s."));
        }
    }
    let exports = ExportPlan::resolve(ctx, &req)?;
    let want_rgb = req.outputs.rgb.is_some();
    let rgb_resolved = resolve_rgb(&req, geometry)?;
    geometry.validate("/source/geometry", ctx.config().limits.max_image_pixels)?;
    // All bands are deposited together. Artificial observations also
    // require a second image plane. Check this lower bound before loading
    // catalogs, sampling populations or building PSFs.
    let pixels = geometry.width as u64 * geometry.height as u64;
    let num_bands = req.observations.len() as u64;
    let planes = if req.render.kind == RenderKind::Artificial { 2 } else { 1 };
    let working_image_bytes = (pixels * 8 * planes).saturating_mul(num_bands);
    if working_image_bytes > ctx.exec.max_memory_bytes {
        return Err(Error::new(artpop_core::ErrorCode::ResourceLimit, "Band images exceed execution.max_memory_bytes.")
            .at("/source/geometry")
            .with_details(json!({"required_bytes":working_image_bytes,"max_memory_bytes":ctx.exec.max_memory_bytes})));
    }
    if source_spec.is_some_and(|s| s.offset_pixels.iter().any(|v| !v.is_finite())) {
        return Err(Error::nonfinite("/source/offset_pixels", "Offsets must be finite."));
    }
    // PSFs stay in memory together through the per-band render. Count a
    // shared kernel once and each independently built or loaded override.
    let kernel_bytes = |spec: &Option<PsfSpec>| match spec {
        Some(PsfSpec::Build(psf)) => super::psf::preflight(ctx, psf, geometry.pixel_scale_arcsec),
        Some(PsfSpec::Artifact(a)) => {
            let l = ctx.store().load(&a.artifact_id, "/artifact_id", &["psf"])?;
            Ok(l.meta::<u64>("width")?.saturating_mul(l.meta("height")?).saturating_mul(8))
        }
        None => Ok(0),
    };
    let mut psf_bytes = kernel_bytes(&req.psf).map_err(|e| e.under("/psf"))?;
    for (i, obs) in req.observations.iter().enumerate() {
        let bytes = kernel_bytes(&obs.psf).map_err(|e| e.under(&format!("/observations/{i}/psf")))?;
        psf_bytes = psf_bytes.saturating_add(bytes);
    }
    let available = (ctx.exec.max_memory_bytes - working_image_bytes).checked_sub(psf_bytes).ok_or_else(|| {
        Error::new(artpop_core::ErrorCode::ResourceLimit, "Band images and PSFs together exceed execution.max_memory_bytes.").at("/observations")
    })?;
    let calibrated = telescope_stage.is_some() && req.render.kind == RenderKind::Artificial;
    if let Some(system) = &photometry.system {
        check_photometry(system, req.field.is_some(), calibrated)?;
    }
    let field = req.field.take().map(|f| f.prepare(ctx, geometry, &req.observations, telescope_stage.as_ref(), validate_only, available)).transpose()?;
    let prepared_inline = prepare_inline(ctx, &req, geometry, source_spec)?;
    let field_bytes = field.as_ref().and_then(|f| f.info["working_bytes_estimate"].as_u64()).unwrap_or(0);
    let catalog_budget = available.saturating_sub(field_bytes);
    let stored_cost = match &req.input {
        Input::Stored(source) => {
            let cost = catalog::CatalogCost::stored(source, num_bands, catalog_budget)?;
            let bytes = RecipeSource::check_replay_limits(source, &ctx.exec, catalog_budget - cost.bytes, "/source_artifact_id")?;
            Some((cost, bytes))
        }
        _ => None,
    };

    let inst_built = if req.render.kind == RenderKind::Artificial { Some(req.instrument.as_ref().unwrap().build(ctx, "/instrument")?) } else { None };
    check_systems(photometry.system.as_deref(), inst_built.as_ref(), prepared_inline.as_ref())?;
    let calibration = req
        .observations
        .iter()
        .enumerate()
        .map(|(i, o)| match &inst_built {
            Some(inst) => {
                let path = format!("/observations/{i}");
                let exposure = o.exposure_s.unwrap();
                let scale = inst.mag_count_scale(&o.bandpass, exposure).map_err(|e| e.under(&path))?;
                let sky = match o.sky_sb_mag_arcsec2 {
                    Some(sb) => {
                        inst.sb_to_counts_per_pixel(sb, &o.bandpass, exposure, geometry.pixel_scale("/source/geometry")?).map_err(|e| e.under(&path))?
                    }
                    None => 0.,
                };
                let calibration = inst.calibration_factor(&o.bandpass, exposure, output_zpt).map_err(|e| e.under(&path))?;
                Ok(BandCalibration { scale, sky, calibration })
            }
            None => Ok(BandCalibration { scale: 10f64.powf(0.4 * output_zpt), sky: 0., calibration: 1. }),
        })
        .collect::<Result<Vec<_>>>()?;
    let obs_seed = if inst_built.is_some() { Some(ctx.seed()?) } else { None };
    if matches!(&req.input, Input::Population(p) if p.0.resolved) {
        ctx.seed()?;
    }
    let boundary = req.render.boundary.unwrap_or(if req.telescope.is_some() { Boundary::Fill } else { Boundary::Wrap });
    let effective = json!({"observations":req.observations,"render":req.render, "boundary": boundary, "output_zpt":output_zpt,"unit":unit,
        "geometry":geometry,"instrument":req.instrument,"psf":req.psf,"seed":ctx.exec.seed, "telescope":telescope_stage});
    if validate_only {
        let mut estimate = json!({
            "effective":effective,"image_pixels": pixels, "num_bands": num_bands,
            "working_image_bytes": working_image_bytes, "working_psf_bytes": psf_bytes,
            "working_field_bytes":field_bytes,
            "rgb_plane_bytes":if want_rgb {pixels*8*num_bands} else {0},
            "fits_pixels":pixels.saturating_mul(num_bands).saturating_mul(exports.planes.len() as u64),
        });
        let mut assets = Vec::new();
        for spec in req.observations.iter().map(|o| &o.psf).chain([&req.psf]) {
            if let Some(PsfSpec::Build(super::psf::BuildRequest::Reference(r))) = spec
                && let Some(asset) = r.requirement(ctx, geometry.pixel_scale_arcsec)?
                && !assets.contains(&asset)
            {
                assets.push(asset);
            }
        }
        estimate["reference_assets"] = json!(assets);
        estimate["field_size_arcsec"] = json!(geometry.pixel_scale_arcsec.map(|scale| [scale * geometry.width as f64, scale * geometry.height as f64]));
        match req.input {
            Input::Population(build) => {
                let (pop, source) = *build;
                if let super::population::IsochroneInput::Mist(m) = &pop.isochrone {
                    estimate["mist"] = super::isochrone::requirements(ctx, &m.into()).map_err(|e| e.under("/population/isochrone"))?;
                }
                let model = super::source::preflight_spatial(
                    ctx,
                    &source.spatial_model,
                    &source.geometry,
                    source.offset_pixels,
                    source.outside,
                    &pop,
                    catalog_budget,
                    &mut estimate,
                )
                .map_err(|e| if e.path.as_deref().is_some_and(|p| p.starts_with("/population")) { e } else { e.under("/source") })?;
                if action == Action::Estimate {
                    let characteristic = ["half_light_radius_pixels", "core_radius_pixels", "scale_radius_pixels", "scale_height_pixels"]
                        .iter()
                        .filter_map(|&k| model[k].as_f64())
                        .reduce(f64::min);
                    let (cx, cy) = source.geometry.coordinates.model_center(source.geometry.width, source.geometry.height);
                    let (x, y) = (cx + source.offset_pixels[0], cy + source.offset_pixels[1]);
                    let clearance = (x + 0.5).min(y + 0.5).min(source.geometry.width as f64 - x - 0.5).min(source.geometry.height as f64 - y - 0.5);
                    estimate["framing"] = json!({"center_pixels":[x,y],"nearest_edge_pixels":clearance,
                        "subpixel_scale":characteristic.map(|r|r<1.),
                        "scale_crosses_edge": (["half_light_radius_pixels","tidal_radius_pixels","scale_radius_pixels","scale_height_pixels"].iter()
                            .filter_map(|&k|model[k].as_f64()).reduce(f64::max).map(|r|r>clearance))});
                    estimate["spatial_model"] = model;
                }
            }
            Input::Catalog(c) => {
                let (_, cost) =
                    c.scan(ctx, ctx.exec.max_stars, catalog_budget, true, req.outputs.retains(RetainKind::Source)).map_err(|e| e.under("/catalog"))?;
                estimate["catalog_rows_retained"] = json!(cost.rows);
                estimate["working_catalog_bytes"] = json!(cost.bytes);
            }
            Input::Stored(_) => {
                let (cost, bytes) = stored_cost.unwrap();
                estimate["working_grid_bytes"] = json!(bytes);
                estimate["catalog_rows_retained"] = json!(cost.rows);
                estimate["working_catalog_bytes"] = json!(cost.bytes);
            }
        }
        if let Some(bands) = photometry.bands {
            for (i, obs) in req.observations.iter().enumerate() {
                if artpop_core::filters::find_band(&bands, &obs.bandpass).is_none() {
                    return Err(Error::unknown_filter(&format!("/observations/{i}/bandpass"), &obs.bandpass, &bands));
                }
            }
        }
        if let Some(f) = field {
            estimate["field"] = json!({"stars":f.info["stars"], "galaxies":f.info["galaxies"], "area_arcmin2":f.info["area_arcmin2"],
                "csv_rows":f.info["csv"]["rows"], "working_bytes_estimate":f.info["working_bytes_estimate"]});
        }
        return Ok(OpOutput::new(estimate));
    }

    execute_plan(
        ctx,
        req,
        Camera {
            inst_built,
            calibration,
            obs_seed,
            boundary,
            output_zpt,
            unit,
            catalog_budget,
            rgb_resolved,
            exports,
            field,
            prepared_inline,
            telescope_stage,
            effective,
        },
    )
}

impl OutputsSpec {
    fn retains(&self, k: RetainKind) -> bool {
        self.retain.as_ref().is_none_or(|v| v.contains(&k))
    }
}

impl PreparedSource {
    fn deposit(
        &self,
        ctx: &Ctx,
        geometry: &Geometry,
        band_specs: &[(usize, f64)],
        sampling: artpop_core::image::PointSampling,
    ) -> Result<Vec<(Image, artpop_core::image::DepositStats, usize)>> {
        match self {
            PreparedSource::Recipe(rs, prep) => rs.deposit_multi_band_streaming(
                band_specs,
                geometry.coordinates,
                geometry.width,
                geometry.height,
                Some(prep),
                ctx.exec.max_grid_pixels,
                InvalidPolicy::Error,
                sampling,
            ),
            PreparedSource::Catalog(s) => {
                let outside = s.inside.iter().filter(|&&v| !v).count();
                band_specs
                    .par_iter()
                    .map(|&(b, scale)| {
                        let weights: Vec<f64> = s.mags[b].iter().map(|m| scale * 10f64.powf(-0.4 * m)).collect();
                        let (image, stats) = sampling.deposit(
                            geometry.coordinates,
                            geometry.width,
                            geometry.height,
                            &s.x,
                            &s.y,
                            Some(&weights),
                            Some(&s.inside),
                            InvalidPolicy::Error,
                        )?;
                        Ok((image, stats, outside))
                    })
                    .collect()
            }
        }
    }
}

fn execute_plan(ctx: &Ctx, mut req: Plan, camera: Camera) -> Result<OpOutput> {
    let Camera {
        inst_built,
        calibration,
        obs_seed,
        boundary,
        output_zpt,
        unit,
        catalog_budget,
        rgb_resolved,
        exports,
        field,
        prepared_inline,
        telescope_stage,
        effective,
    } = camera;
    let retains = |k| req.outputs.retains(k);
    let sampling = req.render.point_sampling;
    let out_dir_path = exports.directory;
    let want_fits = !exports.planes.is_empty();
    let want_png = exports.preview;
    let want_rgb = req.outputs.rgb.is_some();
    let calibrated = telescope_stage.is_some() && inst_built.is_some();
    let mut artifacts = Vec::new();
    let mut stages = serde_json::Map::new();
    stages.insert("effective".into(), effective);

    if let Some(stage) = telescope_stage {
        stages.insert("telescope".into(), stage);
    }
    let is_scene = !matches!(req.input, Input::Population(_));
    let (prepared, src_id, population_output) = match req.input {
        Input::Population(build) => {
            let (pop, source) = *build;
            let (prepared, id, rp, pop_id) = prepare_population(ctx, &pop, &source, catalog_budget, retains, &mut stages, &mut artifacts)?;
            (prepared, id, Some((rp, pop_id)))
        }
        Input::Catalog(c) => {
            let (s, _) = c.scan(ctx, ctx.exec.max_stars, catalog_budget, false, retains(RetainKind::Source)).map_err(|e| e.under("/catalog"))?;
            let mut summary = catalog::summary(&s);
            let id = if retains(RetainKind::Source) {
                let a = super::source::put_source(ctx, s.clone(), vec![])?;
                summary["source_artifact_id"] = json!(a.artifact_id);
                artifacts.push(a.clone());
                Some(a.artifact_id)
            } else {
                None
            };
            stages.insert("source".into(), summary);
            (PreparedSource::Catalog(Box::new(s)), id, None)
        }
        Input::Stored(source) => {
            let id = source.manifest.artifact_id.clone();
            let (prepared, mut summary) = if let Some(rs) = RecipeSource::try_load(ctx.store(), &source)? {
                let prep = rs.recipe.spatial.prepare(rs.grid_weights.as_ref(), ctx.exec.max_grid_pixels)?;
                let summary = recipe_source_summary(&rs);
                (PreparedSource::Recipe(Box::new(rs), prep), summary)
            } else {
                let load = SourceLoad { bands: Some(req.observations.iter().map(|o| o.bandpass.clone()).collect()), ..Default::default() };
                let s = read_source_columns(&source, &load)?;
                let summary = catalog::summary(&s);
                (PreparedSource::Catalog(Box::new(s)), summary)
            };
            summary["source_artifact_id"] = json!(id);
            stages.insert("source".into(), summary);
            (prepared, Some(id), None)
        }
    };
    let (geometry, magnitude_system, bands, smooth_components) = match &prepared {
        PreparedSource::Recipe(s, _) => (&s.geometry, s.magnitude_system.as_str(), &s.bands, &s.smooth),
        PreparedSource::Catalog(s) => (&s.geometry, s.magnitude_system.as_str(), &s.bands, &s.smooth),
    };

    // A MIST request can resolve to native or mixed photometry. Always
    // inspect the actual system before fetching optics or adding AB light.
    check_photometry(magnitude_system, field.is_some(), calibrated)?;
    if let Some(f) = &field {
        stages.insert("field".into(), f.info.clone());
    }

    // 3. PSF(s): resolve shared PSF (analytic or imported artifact) plus any per-band overrides.
    let psf_in_mem: Option<ResolvedPsf> = match req.psf.take() {
        Some(spec) => {
            let (resolved, stage) = resolve_psf_spec(ctx, spec, geometry.pixel_scale_arcsec, retains(RetainKind::Psf), "/psf", &mut artifacts)?;
            stages.insert("psf".into(), stage);
            Some(resolved)
        }
        None => None,
    };
    let mut reference_stages = Vec::new();
    let mut per_band_psfs: Vec<Option<ResolvedPsf>> = Vec::with_capacity(req.observations.len());
    for (i, obs) in req.observations.iter_mut().enumerate() {
        let band_psf = match obs.psf.take() {
            Some(spec) => {
                let (resolved, stage) =
                    resolve_psf_spec(ctx, spec, geometry.pixel_scale_arcsec, retains(RetainKind::Psf), &format!("/observations/{i}/psf"), &mut artifacts)?;
                if stage["kind"] == "reference" {
                    reference_stages.push(json!({"bandpass":obs.bandpass,"psf":stage}));
                }
                Some(resolved)
            }
            None => None,
        };
        per_band_psfs.push(band_psf);
    }

    if !reference_stages.is_empty() {
        stages.insert("reference_psfs".into(), Value::Array(reference_stages));
    }
    let retain_obs = retains(RetainKind::Observations);

    // 4. Fused multi-band deposition (draws positions, masses, and isochrone
    //    brackets ONCE across all requested bands!) followed by parallel
    //    per-band smooth + convolve + noise + store + direct in-memory exports.
    if req.render.output_unit.is_some() && !magnitude_system.eq_ignore_ascii_case("AB") {
        return Err(Error::new(artpop_core::ErrorCode::UnitMismatch, "MJy/sr requires AB magnitudes.").at("/render/output_unit"));
    }
    check_systems(Some(magnitude_system), inst_built.as_ref(), prepared_inline.as_ref())?;
    let mut band_specs: Vec<(usize, f64)> = Vec::with_capacity(req.observations.len());
    for (i, obs) in req.observations.iter().enumerate() {
        let p = format!("/observations/{i}");
        let bi = artpop_core::filters::find_band(bands, &obs.bandpass).ok_or_else(|| Error::unknown_filter(&format!("{p}/bandpass"), &obs.bandpass, bands))?;
        let scale = calibration[i].scale;
        band_specs.push((bi, scale));
    }

    let t_dep = std::time::Instant::now();
    let mut deposited = prepared.deposit(ctx, geometry, &band_specs, sampling)?;
    // Optional foreground/field inline stars deposited directly on top of every band before PSF convolution.
    let mut inline_meta: Option<Value> = None;
    let mut inline_flux = vec![(0., 0.); band_specs.len()];
    if let Some(ref inl) = prepared_inline {
        let mut deposited_count = 0u64;
        if !inl.xs.is_empty() {
            for (bi, (img, _, _)) in deposited.iter_mut().enumerate() {
                let scale = band_specs[bi].1;
                let add_st = inl.deposit(img, geometry.coordinates, sampling, bi, scale)?;
                inline_flux[bi] = (add_st.selected_signal, add_st.deposited_signal);
                if bi == 0 {
                    deposited_count = add_st.deposited;
                }
            }
        }
        let info = json!({
            "count": inl.total,
            "deposited": deposited_count,
            "outside_marked": inl.outside_marked,
            "outside_dropped": inl.outside_dropped,
            "magnitude_system": inl.magnitude_system.as_deref().unwrap_or(magnitude_system),
            "digest": inl.digest,
        });
        stages.insert("inline_stars".into(), info.clone());
        if let Some(Value::Object(src_stage)) = stages.get_mut("source") {
            src_stage.insert("inline_stars".into(), info.clone());
        }
        inline_meta = Some(info);
    }
    let dep_ms_each = t_dep.elapsed().as_secs_f64() * 1000.0 / req.observations.len() as f64;

    let store = ctx.store();
    let psf_ref = psf_in_mem.as_ref();
    let per_band_ref = per_band_psfs.as_slice();
    let overwrite = req.outputs.overwrite;
    let render_kind = req.render.kind;

    let inline_meta_ref = inline_meta.as_ref();
    struct BandOutput {
        entry: Value,
        artifacts: Vec<crate::store::ArtifactRef>,
        rgb: Option<(String, Image, Option<f64>)>,
        edge: f64,
        sky: f64,
        read_noise: f64,
    }
    let backend = SmoothBackend::new(req.smooth_backend);
    let band_outputs: Result<Vec<BandOutput>> = req
        .observations
        .par_iter()
        .zip(deposited.into_par_iter())
        .enumerate()
        .map(|(i, (obs, (mut img, st, marked_outside)))| -> Result<BandOutput> {
            let p = format!("/observations/{i}");
            let mut timings = Timings::start();
            timings.0.push(("deposit", dep_ms_each));
            let mut stats = serde_json::to_value(&st).unwrap();
            stats["marked_outside_excluded"] = json!(marked_outside);

            let mut band_arts = Vec::new();
            let kernel = per_band_ref[i].as_ref().or(psf_ref);
            // Attribute the light already in this frame, before the common
            // extinction screen and PSF. Include source.inline_stars in the target.
            let mut target_signal = st.deposited_signal + inline_flux[i].1;
            let mut field_signal = 0.;
            if let Some(f) = &field {
                field_signal = f.points(i, &obs.bandpass, band_specs[i].1, sampling, &mut img)?;
            }
            let edge = if render_kind == RenderKind::Artificial && (st.deposited > 0 || inline_meta_ref.is_some() || field.is_some()) {
                kernel.map_or(0.0, |psf| {
                    let peak = field.as_ref().and_then(|f| f.screened_peak(i, &img));
                    super::observe::point_edge_signal(&img, &psf.kernel, &psf.metadata, peak)
                })
            } else { 0.0 };
            let units = match render_kind {
                RenderKind::Ideal => SmoothUnits::Flux { zpt: output_zpt },
                RenderKind::Artificial => SmoothUnits::Counts { instrument: inst_built.as_ref().unwrap(), exposure_s: obs.exposure_s.unwrap(), zpt: output_zpt },
            };
            let smooth = render_smooth_components(&backend, store, smooth_components, geometry, &obs.bandpass, None, &units, &mut img).map_err(|e| e.under(&p))?;
            target_signal += super::field::smooth_flux(&smooth);
            let selected_signal = st.selected_signal + inline_flux[i].0 + smooth.iter().filter_map(|v|v["intrinsic_total"].as_f64()).sum::<f64>();
            if let Some(f) = &field {
                field_signal += f.finish(store, i, &obs.bandpass, &units, &mut img).map_err(|e| e.under("/field"))?;
            }
            timings.lap("smooth");

            let mut inputs: Vec<_> = src_id.iter().cloned().collect();
            let convolution = match kernel {
                Some(psf) => psf.apply(&mut img, boundary, Method::Auto, &mut inputs).map_err(|e| e.under(&p))?,
                None => Value::Null,
            };
            timings.lap("convolve");

            let (oid, meta, mut summary, src_opt, raw_opt, ideal_opt, sky, cal, rn2) = match render_kind {
                RenderKind::Ideal => {
                    let sum = img.sum();
                    let (width, height) = (img.width, img.height);
                    let mut meta = json!({
                        "kind": "ideal",
                        "bandpass": obs.bandpass,
                        "zpt": output_zpt,
                        "magnitude_system": magnitude_system,
                        "unit": unit,
                        "width": width,
                        "height": height,
                        "geometry": geometry,
                        "histogram": stats,
                        "smooth_components": smooth,
                        "convolution": convolution,
                        "boundary": boundary,
                        "planes": { "image": unit },
                    });
                    if let Some(f) = &field {
                        meta["field"] = f.info.clone();
                    }
                    if let Some(im) = inline_meta_ref {
                        meta["inline_stars"] = im.clone();
                    }
                    let (oid, ideal_keep) = if retain_obs {
                        let shared = std::sync::Arc::new(img.data);
                        let (a, _) = store.put(Bundle {
                            kind: "observation",
                            created_by: "observe.ideal".into(),
                            inputs,
                            metadata: meta.clone(),
                            members: vec![Member::f64_shared("image", std::sync::Arc::clone(&shared), vec![height, width], Some(&unit))],
                        })?;
                        timings.lap("store");
                        let id = a.artifact_id.clone();
                        band_arts.push(a);
                        (Some(id), (want_fits || want_png || want_rgb).then_some((width, height, shared)))
                    } else {
                        (None, Some((width, height, std::sync::Arc::new(img.data))))
                    };
                    let mut res = json!({
                        "observation_artifact_id": oid,
                        "bandpass": obs.bandpass,
                        "zpt": output_zpt,
                        "width": width,
                        "height": height,
                        "image_sum": sum,
                        "histogram": stats,
                        "smooth_components": smooth,
                        "timings_ms": timings.json(),
                    });
                    if oid.is_none() {
                        res.as_object_mut().unwrap().remove("observation_artifact_id");
                    }
                    (oid, meta, res, None, None, ideal_keep, 0.0, 1.0, 0.0)
                }
                RenderKind::Artificial => {
                    let inst = inst_built.as_ref().unwrap();
                    let exposure_s = obs.exposure_s.unwrap();
                    let clamped = imager::sanitize_expected(&mut img).map_err(|e| e.under(&p))?;
                    let sky=calibration[i].sky;
                    let raw = imager::realize_counts(&img, sky, inst.read_noise, obs_seed.unwrap(), &obs.bandpass).map_err(|e| e.under(&p))?;
                    timings.lap("noise");
                    let cal=calibration[i].calibration;
                    let rn2 = inst.read_noise * inst.read_noise;
                    let (expected_sum, raw_sum) = rayon::join(|| img.sum(), || raw.sum());
                    let (width, height) = (img.width, img.height);
                    let shape = vec![height, width];
                    let planes = json!({
                        "image": unit,
                        "source_counts": "counts",
                        "raw_counts": "counts",
                        "expected_variance_counts": "counts^2",
                        "expected_variance_calibrated": format!("({unit})^2"),
                    });
                    let mut meta = json!({
                        "kind": "artificial",
                        "bandpass": obs.bandpass,
                        "zpt": output_zpt,
                        "magnitude_system": magnitude_system,
                        "unit": unit,
                        "exposure_s": exposure_s,
                        "sky_sb_mag_arcsec2": obs.sky_sb_mag_arcsec2,
                        "sky_counts": sky,
                        "calibration": cal,
                        "read_noise": inst.read_noise,
                        "instrument": inst,
                        "width": width,
                        "height": height,
                        "geometry": geometry,
                        "histogram": stats,
                        "smooth_components": smooth,
                        "convolution": convolution,
                        "boundary": boundary,
                        "negative_residuals_clamped": clamped,
                        "noise": { "poisson": artpop_core::rng::POISSON_ALGORITHM, "normal": artpop_core::rng::NORMAL_ALGORITHM, "blocks": artpop_core::rng::BLOCK_ALGORITHM, "streams": ["observe.shot_noise/<band>/block<k>", "observe.read_noise/<band>/block<k>"] },
                        "planes": planes,
                    });
                    if let Some(f) = &field {
                        meta["field"] = f.info.clone();
                    }
                    if let Some(im) = inline_meta_ref {
                        meta["inline_stars"] = im.clone();
                    }
                    timings.lap("planes");
                    let (oid, src_keep, raw_keep) = if retain_obs {
                        let src_arc = std::sync::Arc::new(img.data);
                        let raw_arc = std::sync::Arc::new(raw.data);
                        let members = vec![
                            Member::derived_f64("image", "raw_counts", shape.clone(), Some(&unit), AffineTransform { add1: -sky, add2: 0.0, mul: cal }),
                            Member::f64_shared("source_counts", std::sync::Arc::clone(&src_arc), shape.clone(), Some("counts")),
                            Member::f64_shared("raw_counts", std::sync::Arc::clone(&raw_arc), shape.clone(), Some("counts")),
                            Member::derived_f64("expected_variance_counts", "source_counts", shape.clone(), Some("counts^2"), AffineTransform { add1: sky, add2: rn2, mul: 1.0 }),
                            Member::derived_f64("expected_variance_calibrated", "source_counts", shape, Some(&format!("({unit})^2")), AffineTransform { add1: sky, add2: rn2, mul: cal * cal }),
                        ];
                        let (a, _) = store.put(Bundle { kind: "observation", created_by: "observe.artificial".into(), inputs, metadata: meta.clone(), members })?;
                        timings.lap("store");
                        let id = a.artifact_id.clone();
                        band_arts.push(a);
                        let (sk, rk) = if want_fits || want_png || want_rgb { (Some((width, height, src_arc)), Some((width, height, raw_arc))) } else { (None, None) };
                        (Some(id), sk, rk)
                    } else {
                        (None, Some((width, height, std::sync::Arc::new(img.data))), Some((width, height, std::sync::Arc::new(raw.data))))
                    };
                    let mut res = json!({
                        "observation_artifact_id": oid,
                        "bandpass": obs.bandpass,
                        "zpt": output_zpt,
                        "exposure_s": exposure_s,
                        "sky_counts": sky,
                        "calibration": cal,
                        "read_noise": inst.read_noise,
                        "width": width,
                        "height": height,
                        "psf_edge_counts": edge,
                        "expected_source_counts": expected_sum,
                        "raw_counts_sum": raw_sum,
                        "histogram": stats,
                        "smooth_components": smooth,
                        "planes": planes,
                        "timings_ms": timings.json(),
                    });
                    if oid.is_none() {
                        res.as_object_mut().unwrap().remove("observation_artifact_id");
                    }
                    (oid, meta, res, src_keep, raw_keep, None, sky, cal, rn2)
                }
            };

            // Totals cover selected target members only, before field extinction, PSF and detector noise.
            summary["target_before_psf"] = json!({
                "selected": selected_signal, "in_frame": target_signal, "difference": selected_signal-target_signal,
                "unit": if render_kind==RenderKind::Ideal {unit.as_str()} else {"counts"},
            });
            if let Some(ResolvedPsf { metadata: meta, .. }) = kernel {
                summary["fwhm_pixels"] = meta.get("measured_fwhm_pixels").or_else(||meta.get("fwhm_pixels")).cloned().unwrap_or_default();
            }
            if field.is_some() {
                let total = target_signal + field_signal;
                summary["field_flux_fraction_before_dust"] = json!((total > 0.).then(|| field_signal / total));
            }
            // Large field catalogs can have tens of thousands of profiles.
            // Keep complete per-object diagnostics in retained observations.
            if is_scene && smooth.len() > 100 {
                summary.as_object_mut().unwrap().remove("smooth_components");
                summary["num_smooth_components"] = json!(smooth.len());
                summary["smooth_flux_in_frame"] = json!(super::field::smooth_flux(&smooth));
            }
            let mut entry = json!({ "bandpass": obs.bandpass, "observation_artifact_id": oid, "summary": summary });
            if let Some((ref dir_raw, ref dir_path)) = out_dir_path {
                let mut files = exports.planes.par_iter().map(|&plane| {
                    let name = plane.filename(&obs.bandpass);
                    let (data, affine, units) = match plane {
                        Plane::Image if render_kind == RenderKind::Ideal => (ideal_opt.as_ref().unwrap(), None, unit.clone()),
                        Plane::Image => (raw_opt.as_ref().unwrap(), Some(AffineTransform { add1: -sky, add2: 0., mul: cal }), unit.clone()),
                        Plane::Source => (src_opt.as_ref().unwrap(), None, "counts".into()),
                        Plane::Raw => (raw_opt.as_ref().unwrap(), None, "counts".into()),
                        Plane::Variance | Plane::CalibratedVariance => {
                            let (mul, units) = if plane == Plane::Variance { (1., "counts^2".into()) } else { (cal*cal, format!("({unit})^2")) };
                            (src_opt.as_ref().unwrap(), Some(AffineTransform { add1: sky, add2: rn2, mul }), units)
                        }
                    };
                    export_fits_slice_in_memory(&dir_path.join(&name), overwrite, data.0, data.1, data.2.as_slice(), affine, oid.as_deref(), plane.name(), &units, &meta, false)?;
                    Ok(format!("{dir_raw}/{name}"))
                }).collect::<Result<Vec<_>>>()?;
                if want_png {
                    let opts = DisplayOptions { percentile_low: 0.1, percentile_high: 99.9, stretch: Stretch::Linear, colormap: Colormap::GrayR, origin: Origin::Lower, max_size: 1024 };
                    let (png, info) = match render_kind {
                        RenderKind::Ideal => {
                            let (w, h, ref data) = *ideal_opt.as_ref().unwrap();
                            artpop_io::preview::render_png_slice(w, h, data, &opts)?
                        }
                        RenderKind::Artificial => {
                            // Apply affine calibration inside PNG rendering without cloning the full raw plane!
                            let (w, h, ref rc) = *raw_opt.as_ref().unwrap();
                            artpop_io::preview::render_png_affine(w, h, rc, -sky, cal, &opts)?
                        }
                    };
                    let png_name = preview_name(&obs.bandpass);
                    write_atomic(&dir_path.join(&png_name), &png, overwrite)?;
                    if retain_obs
                        && let Some(ref obs_id) = oid
                    {
                        let pmeta = json!({ "source": { "artifact_id": obs_id, "plane": Value::Null }, "display": opts, "info": info, "media_type": "image/png" });
                        let (pr, _) = store.put(Bundle { kind: "preview", created_by: "image.preview".into(), inputs: vec![obs_id.clone()], metadata: pmeta, members: vec![Member::file("png", png, "image/png")] })?;
                        band_arts.push(pr);
                    }
                    files.push(format!("{dir_raw}/{png_name}"));
                }
                entry["exports"] = json!(files);
            }
            let rgb_plane = if want_rgb {
                let (cal_img, known_sig) = match render_kind {
                    RenderKind::Ideal => {
                        let (w, h, ref data) = *ideal_opt.as_ref().unwrap();
                        (Image { width: w, height: h, data: data.as_ref().clone() }, None)
                    }
                    RenderKind::Artificial => {
                        let (w, h, ref rc) = *raw_opt.as_ref().unwrap();
                        let mut data = rc.as_ref().clone();
                        AffineTransform { add1: -sky, add2: 0.0, mul: cal }.apply_slice_in_place(&mut data);
                        let sig = cal.abs() * (sky + rn2).max(0.0).sqrt();
                        (Image { width: w, height: h, data }, Some(sig))
                    }
                };
                Some((obs.bandpass.clone(), cal_img, known_sig))
            } else {
                None
            };
            Ok(BandOutput { entry, artifacts: band_arts, rgb: rgb_plane, edge, sky, read_noise: rn2.sqrt() })
        })
        .collect();
    backend.warn(ctx);

    let mut observations = Vec::with_capacity(req.observations.len());
    let mut rgb_planes: Vec<Option<(String, Image, Option<f64>)>> = Vec::with_capacity(req.observations.len());
    for (obs, band) in req.observations.iter().zip(band_outputs?) {
        super::observe::warn_psf_edge(ctx, &obs.bandpass, band.edge, band.sky, band.read_noise);
        observations.push(band.entry);
        artifacts.extend(band.artifacts);
        rgb_planes.push(band.rgb);
    }

    if field.is_some() {
        let dominant: Vec<_> = observations
            .iter()
            .filter_map(|obs| {
                let fraction = obs["summary"]["field_flux_fraction_before_dust"].as_f64()?;
                (fraction > 0.8).then(|| format!("{} ({:.1}%)", obs["bandpass"].as_str().unwrap(), 100. * fraction))
            })
            .collect();
        if !dominant.is_empty() {
            ctx.warn("FIELD_DOMINATES", format!(
                "The field supplies over 80% of the in-frame light before foreground extinction and convolution in {}. Check the target luminosity, bright-star counts and field magnitude limits.",
                dominant.join(", ")));
        }
    }

    let mut rgb_preview_id: Option<String> = None;
    let mut rgb_path_out: Option<String> = None;
    if let (Some(rgb_spec), Some((indices, q, stretch, adv))) = (&req.outputs.rgb, &rgb_resolved) {
        let mut band_names = Vec::with_capacity(indices.len());
        let mut band_inputs = Vec::with_capacity(indices.len());
        for (bi, &idx) in indices.iter().enumerate() {
            let (bp, img, known_sig) = rgb_planes[idx].as_ref().unwrap();
            band_names.push(bp.clone());
            band_inputs.push(rgb_spec.band(bi, bp, img, *known_sig));
        }
        let identity_3band = rgb_spec.identity(band_inputs.len(), adv);
        let (png, diag) = artpop_io::preview::render_multiband_rgb(
            &band_inputs,
            identity_3band,
            *q,
            *stretch,
            rgb_spec.options.minimum,
            rgb_spec.origin,
            rgb_spec.max_size.clamp(16, 8192),
            adv,
        )
        .map_err(|e| e.under("/outputs/rgb"))?;
        let rgb_scales: Vec<f64> = band_inputs.iter().map(|b| b.scale).collect();
        for (code, msg) in collect_rgb_warnings(&[], &rgb_scales, adv, &diag) {
            ctx.warn(code, msg);
        }
        let png_bytes = png.len();
        if let Some((ref dir_raw, ref dir_path)) = out_dir_path {
            let dest = dir_path.join(&rgb_spec.filename);
            write_atomic(&dest, &png, overwrite)?;
            rgb_path_out = Some(format!("{dir_raw}/{}", rgb_spec.filename));
        }
        if retain_obs || out_dir_path.is_none() {
            let obs_inputs: Vec<String> = indices.iter().filter_map(|&idx| observations[idx]["observation_artifact_id"].as_str().map(String::from)).collect();
            let pmeta = json!({
                "bands": band_names,
                "preset": rgb_spec.preset,
                "asinh_softening": diag.resolved_q,
                "stretch": diag.resolved_stretch,
                "minimum": rgb_spec.options.minimum,
                "origin": rgb_spec.origin,
                "advanced": adv,
                "diagnostics": diag,
                "media_type": "image/png"
            });
            let (pr, _) = store.put(Bundle {
                kind: "preview",
                created_by: "image.rgb".into(),
                inputs: obs_inputs,
                metadata: pmeta,
                members: vec![Member::file("png", png, "image/png")],
            })?;
            rgb_preview_id = Some(pr.artifact_id.clone());
            artifacts.push(pr);
        }
        stages.insert(
            "rgb".into(),
            json!({
                "path": rgb_path_out,
                "preview_artifact_id": rgb_preview_id,
                "bytes": png_bytes,
                "width": diag.width,
                "height": diag.height,
                "bands": band_names,
                "preset": rgb_spec.preset,
                "diagnostics": diag,
            }),
        );
    }

    if let Some((ref dir_raw, ref dir_path)) = out_dir_path
        && req.outputs.export_formats.contains(&ExportKind::Csv)
        && let Some((rp, _)) = &population_output
    {
        let mut cols = vec!["star_id".into(), "component".into(), "initial_mass".into(), "current_mass".into()];
        cols.extend(rp.filters.iter().cloned());
        stream_recipe_population_csv(&dir_path.join("population.csv"), req.outputs.overwrite, rp, &cols, MagFrame::Apparent)?;
        stages.insert("population_csv".into(), json!(format!("{dir_raw}/population.csv")));
    }

    stages.insert("observations".into(), json!(observations));
    let mut res = json!({
        "population_artifact_id": population_output.as_ref().filter(|_| retains(RetainKind::Population)).map(|(_, id)| id),
        "source_artifact_id": if retains(RetainKind::Source) { json!(src_id) } else { Value::Null },
        "psf_artifact_id": psf_in_mem.and_then(|psf| psf.artifact_id),
        "stages": stages,
    });
    if let Some(p) = rgb_path_out {
        res["rgb_path"] = json!(p);
    }
    if let Some(pid) = rgb_preview_id {
        res["rgb_preview_artifact_id"] = json!(pid);
    }
    let mut out = OpOutput::new(res);
    out.artifacts = artifacts;
    Ok(out)
}
