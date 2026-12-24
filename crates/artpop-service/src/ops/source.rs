//! Sources: positioned stars plus smooth (unresolved) light components.

use crate::codec::{
    Labels, SmoothComponent, SmoothProfile, SourceData, SourceLoad, label_json, load_population, load_positions, load_source, load_source_from_store,
    source_bundle,
};
use crate::ops::population::{BuildRequest as PopBuild, IsochroneInput, SamplingOptions, build_population, put_population_ref};
use crate::ops::spatial::{checked_grid, read_grid};
use crate::recipe::grid_bytes;
use crate::store::Member;
use crate::types::{ArtifactInput, CatalogInput, Extinction, Geometry, ImfSpec, MagLimitSpec, Page, Quantity, Selection};
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::image::InvalidPolicy;
use artpop_core::population::{self as pop, CutoffFrame, Population};
use artpop_core::spatial::{self, CategoricalMethod, Coordinates, Model, OutsidePolicy, Positions};
use indexmap::IndexMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn cdf() -> CategoricalMethod {
    CategoricalMethod::Cdf
}
fn ten() -> f64 {
    10.0
}
fn zero_deg() -> Quantity {
    Quantity::new(0.0, "deg")
}

fn two_arms() -> usize {
    2
}
fn pitch18() -> f64 {
    18.0
}
fn contrast075() -> f64 {
    0.75
}
fn taper015() -> f64 {
    0.15
}
fn six() -> f64 {
    6.0
}
fn inc90() -> f64 {
    90.0
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpatialModelSpec {
    /// Sérsic profile. Only discrete stars need a square grid of side `2 ceil(r_eff_pix * num_effective_radii) + 1`.
    Sersic {
        effective_radius: Quantity,
        #[serde(rename = "sersic_index")]
        n: f64,
        #[serde(default)]
        ellipticity: f64,
        /// Counterclockwise from +x.
        #[serde(default = "zero_deg")]
        #[serde(rename = "position_angle")]
        theta: Quantity,
        #[serde(default = "ten")]
        num_effective_radii: f64,
        #[serde(default = "cdf")]
        sampler: CategoricalMethod,
    },
    /// 3D Plummer radii projected onto the sky (physical length or angular radius).
    Plummer { scale_radius: Quantity },
    /// Empirical King (1962) profile: give `core_radius` (length or angle) plus
    /// either `tidal_radius` or `concentration = log10(r_t / r_c)`.
    King {
        core_radius: Quantity,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tidal_radius: Option<Quantity>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concentration: Option<f64>,
        #[serde(default)]
        ellipticity: f64,
        /// Counterclockwise from +x.
        #[serde(default = "zero_deg")]
        #[serde(rename = "position_angle")]
        theta: Quantity,
    },
    /// 3D axisymmetric exponential-radial × vertical thick disk projected at `inclination_deg`
    /// (`0` = face-on, `90` = edge-on; supports both continuous 3D discrete sampling and exact projected smooth light).
    Disk {
        /// Radial exponential scale length (physical length or angular radius).
        scale_radius: Quantity,
        /// Vertical scale height (physical length or angular radius).
        scale_height: Quantity,
        /// Inclination in degrees in `[0, 90]` (`0` = face-on, `90` = edge-on; default `90`).
        #[serde(default = "inc90")]
        inclination_deg: f64,
        /// Major-axis position angle counterclockwise from +x (default `0 deg`).
        #[serde(default = "zero_deg")]
        #[serde(rename = "position_angle")]
        theta: Quantity,
        /// Vertical profile: `sech2` (isothermal `sech^2(z / h_z)`, default) or `exponential` (`exp(-|z| / h_z)`).
        #[serde(default)]
        vertical_profile: spatial::VerticalProfile,
    },
    /// Exponential logarithmic-spiral disk (physical length or angle for `scale_radius`; supports both discrete sampling and smooth unresolved light).
    /// The exact center has azimuth 0. Versions up to 0.0.9 left it to rounding, so a spiral centered on a pixel can get
    /// a new artifact ID and different sampled star positions for the same seed.
    Spiral {
        scale_radius: Quantity,
        /// Number of spiral arms (default `2`).
        #[serde(default = "two_arms")]
        arms: usize,
        /// Pitch angle in degrees in `(2, 60]` (smaller = tighter wound; default `18`).
        #[serde(default = "pitch18")]
        pitch_deg: f64,
        /// Arm-to-interarm contrast in `[0, 1]` (default `0.75`).
        #[serde(default = "contrast075")]
        arm_contrast: f64,
        /// Disk inclination ellipticity `1 - b/a` in `[0, 1)` (default `0`).
        #[serde(default)]
        ellipticity: f64,
        /// Position angle counterclockwise from +x (default `0 deg`).
        #[serde(default = "zero_deg")]
        #[serde(rename = "position_angle")]
        theta: Quantity,
        /// Inner bulge cutout suppression radius in units of `scale_radius` (default `0.15`; `0` disables).
        #[serde(default = "taper015")]
        inner_taper: f64,
        /// Deterministic star-forming clump modulation along arms (`0` = smooth, `0.3–1.0` = clumpy knots; default `0`).
        #[serde(default)]
        clumpiness: f64,
        /// Truncation radius in units of `scale_radius` (default `6.0`).
        #[serde(default = "six")]
        num_scale_radii: f64,
        /// Optional radius in units of `scale_radius` inside which spiral arm contrast smoothly fades to zero (`0` = disabled; e.g. `0.4–0.8` removes central pinwheel swirl).
        #[serde(default)]
        arm_start_radius: f64,
        /// Optional arm flocculence / secondary spur branching in `[0, 1]` (`0` = smooth logarithmic arms; default `0`).
        #[serde(default)]
        flocculence: f64,
        #[serde(default = "cdf")]
        sampler: CategoricalMethod,
    },
    /// Uniform over the frame.
    Uniform,
    /// A stored probability grid (`spatial.grid-build`). Grids may be smaller than `geometry`
    /// (e.g. a compact stamp around one galaxy) and are centered at the frame center plus `offset_pixels`
    /// for both discrete star sampling and smooth unresolved light.
    Grid {
        grid: ArtifactInput,
        #[serde(default = "cdf")]
        sampler: CategoricalMethod,
    },
    /// Previously sampled positions (`spatial.sample`); count must match.
    Positions { positions: ArtifactInput },
}

fn retain() -> OutsidePolicy {
    OutsidePolicy::RetainMarked
}
fn error_invalid() -> InvalidPolicy {
    InvalidPolicy::Error
}
fn yes() -> bool {
    true
}
fn observed() -> CutoffFrame {
    CutoffFrame::Observed
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UniformSurfaceBrightness {
    pub isochrone: IsochroneInput,
    /// mag/arcsec^2 in `band`.
    pub surface_brightness: f64,
    pub band: String,
    pub distance: Quantity,
    #[serde(default)]
    pub imf: ImfSpec,
    #[serde(default)]
    pub extinction_mag: Extinction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mag_limit: Option<MagLimitSpec>,
    /// Whether `surface_brightness` includes extinction (`observed`, default) or not.
    #[serde(default = "observed")]
    pub surface_brightness_frame: CutoffFrame,
    #[serde(default = "yes")]
    pub add_remnants: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InlineStar {
    #[serde(rename = "x_pixel")]
    pub x: f64,
    #[serde(rename = "y_pixel")]
    pub y: f64,
    /// Apparent magnitude per band.
    #[serde(rename = "apparent_magnitudes")]
    pub mags: IndexMap<String, f64>,
}

/// Inline foreground/field star list.
/// Accepts either a bare list `[{"x_pixel": 100, "y_pixel": 100, "apparent_magnitudes": {"F062": 12.0}}]`
/// or an object `{"stars": [...], "magnitude_system": "AB"}`.
#[derive(Debug, Clone, Serialize)]
pub struct InlineStarsInput {
    pub stars: Vec<InlineStar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnitude_system: Option<String>,
    #[serde(skip)]
    pub from_bare_array: bool,
}

impl InlineStarsInput {
    /// JSON pointer prefix for star index `r` matching the caller's input form.
    pub fn star_pointer(&self, root: &str, idx: usize) -> String {
        if self.from_bare_array { format!("{root}/{idx}") } else { format!("{root}/stars/{idx}") }
    }
}

impl<'de> Deserialize<'de> for InlineStarsInput {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Obj {
            stars: Vec<InlineStar>,
            #[serde(default)]
            magnitude_system: Option<String>,
        }
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = InlineStarsInput;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an array `[{x_pixel, y_pixel, apparent_magnitudes}]` or `{\"stars\": [{x_pixel, y_pixel, apparent_magnitudes}], \"magnitude_system\": \"AB\"}` object")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> std::result::Result<Self::Value, A::Error> {
                let stars = Vec::<InlineStar>::deserialize(serde::de::value::SeqAccessDeserializer::new(seq))?;
                Ok(InlineStarsInput { stars, magnitude_system: None, from_bare_array: true })
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> std::result::Result<Self::Value, A::Error> {
                let Obj { stars, magnitude_system } = Obj::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(InlineStarsInput { stars, magnitude_system, from_bare_array: false })
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

impl JsonSchema for InlineStarsInput {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "InlineStarsInput".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let star_schema = generator.subschema_for::<InlineStar>();
        schemars::json_schema!({
            "description": "Inline star list: either a bare array `[{x_pixel, y_pixel, apparent_magnitudes}]` or `{\"stars\": [{x_pixel, y_pixel, apparent_magnitudes}], \"magnitude_system\": \"AB\"}`.",
            "anyOf": [
                { "type": "array", "items": star_schema },
                {
                    "type": "object",
                    "required": ["stars"],
                    "additionalProperties": false,
                    "properties": {
                        "stars": { "type": "array", "items": star_schema },
                        "magnitude_system": { "type": ["string", "null"], "default": null }
                    }
                }
            ]
        })
    }
}

/// Either an existing population artifact (`"sha256:..."` or `{"artifact_id": "..."}`) OR an inline `population.build` spec.
#[derive(Debug, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum PopulationInput {
    Artifact(ArtifactInput),
    Build(Box<PopBuild>),
}

impl<'de> Deserialize<'de> for PopulationInput {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(deserializer)?;
        let is_artifact = v.is_string() || v.as_object().is_some_and(|m| m.contains_key("artifact_id"));
        if is_artifact {
            ArtifactInput::deserialize(v).map(PopulationInput::Artifact).map_err(serde::de::Error::custom)
        } else {
            PopBuild::deserialize(v).map(|b| PopulationInput::Build(Box::new(b))).map_err(serde::de::Error::custom)
        }
    }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildRequest {
    /// Positions and apparent magnitudes from a CSV table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<CatalogInput>,
    /// Small inline star list (`[{"x_pixel": 100.0, "y_pixel": 100.0, "apparent_magnitudes": {"F062": 12.0}}]` or `{"stars": [...]}`), ideal for injecting bright foreground stars without a CSV file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_stars: Option<InlineStarsInput>,
    /// A population artifact OR inline `population.build` specification to place with `spatial_model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<PopulationInput>,
    /// Build the population from a constant surface brightness (uniform positions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_surface_brightness: Option<UniformSurfaceBrightness>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_model: Option<SpatialModelSpec>,
    pub geometry: Geometry,
    /// Shift `[dx, dy]` in pixels relative to the frame model center (`((width - 1)/2, (height - 1)/2)`
    /// for `pixel-centers-v1`, or `(width/2, height/2)` for `artpop-0.1.2`); `+x` points right and `+y`
    /// points upward in `origin: "lower"` images (increasing row index).
    #[serde(default)]
    pub offset_pixels: [f64; 2],
    #[serde(default = "retain")]
    pub outside: OutsidePolicy,
    /// Catalog rows with non-finite coordinates: `error` (default) or `drop`.
    #[serde(default = "error_invalid")]
    pub invalid: InvalidPolicy,
    /// Star labels: phases, component, eep, log_L, log_Teff, initial_mass, current_mass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_type: Option<String>,
    /// Carry unresolved light as smooth components (default true).
    #[serde(default = "yes")]
    pub smooth_light: bool,
    /// Per-pixel line-of-sight extinction distribution (a `dust_map` from `dust.map-build`): each resolved
    /// star draws its own `A_V` from its pixel, and smooth light is dimmed by the pixel's mean transmission.
    /// Adds to the population's uniform `extinction_mag`. Population sources only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dust: Option<crate::ops::dust::DustSpec>,
}

/// Store a source (consumed: its columns move into the artifact).
pub fn put_source(ctx: &Ctx, s: SourceData, inputs: Vec<String>) -> Result<crate::store::ArtifactRef> {
    let (meta, members) = source_bundle(s);
    ctx.put("source", meta, members, inputs)
}

fn source_summary(s: &SourceData) -> Value {
    json!({
        "geometry": s.geometry,
        "bands": s.bands,
        "magnitude_system": s.magnitude_system,
        "num_stars": s.len(),
        "inside": s.inside.iter().filter(|v| **v).count(),
        "outside_retained": s.inside.iter().filter(|v| !**v).count(),
        "labels": s.labels.as_ref().map(|l| &l.0),
        "smooth_components": s.smooth.iter().map(|c| json!({ "component_id": c.component_id, "label": c.label, "profile": c.profile, "apparent_mag": c.apparent_mag })).collect::<Vec<_>>(),
        "components": s.components,
        "provenance": s.provenance,
    })
}

fn check_input(ctx: &Ctx, req: &BuildRequest) -> Result<Option<SourceData>> {
    req.geometry.validate("/geometry", ctx.config().limits.max_image_pixels)?;
    let given =
        [req.catalog.is_some(), req.inline_stars.is_some(), req.population.is_some(), req.uniform_surface_brightness.is_some()].iter().filter(|b| **b).count();
    if given != 1 {
        return Err(Error::invalid("", "Give exactly one of catalog, inline_stars, population, or uniform_surface_brightness."));
    }
    if req.offset_pixels.iter().any(|v| !v.is_finite()) {
        return Err(Error::nonfinite("/offset_pixels", "Offsets must be finite."));
    }
    if req.catalog.is_some() || req.inline_stars.is_some() {
        if req.spatial_model.is_some() {
            return Err(Error::invalid("/spatial_model", "Catalog and inline star sources already have positions. Omit spatial_model."));
        }
        if req.dust.is_some() {
            return Err(Error::invalid("/dust", "Dust maps apply to population sources; catalog magnitudes are already observed."));
        }
        if let Some(cat) = &req.catalog {
            return catalog_source(ctx, cat, req).map(Some);
        }
        return inline_stars_source(ctx, req.inline_stars.as_ref().unwrap(), req).map(Some);
    }
    if req.spatial_model.is_none() && req.uniform_surface_brightness.is_none() {
        return Err(Error::invalid("/spatial_model", "A population source needs spatial_model."));
    }
    Ok(None)
}

/// Inspect the local isochrone without drawing stars or allocating grids.
#[allow(clippy::too_many_arguments)]
pub(super) fn preflight_spatial(
    ctx: &Ctx,
    model: &SpatialModelSpec,
    geometry: &Geometry,
    offset: [f64; 2],
    outside: OutsidePolicy,
    population: &PopBuild,
    budget: u64,
    report: &mut Value,
) -> Result<Value> {
    let sampled = super::system::plan_population(ctx, population, report).map_err(|e| e.under("/population"))?;
    let distance = crate::units::length_pc(&population.distance, "/population/distance")?;
    let (_, _, _, _, mut meta) = build_spatial_recipe(
        ctx,
        model,
        sampled.map(usize::from),
        geometry,
        (offset[0], offset[1]),
        outside,
        Some(distance),
        artpop_core::rng::Seed(0),
        None,
        &[],
        budget,
    )?;
    let bytes = meta.as_object_mut().and_then(|m| m.remove("working_grid_bytes")).unwrap_or(json!(0));
    if sampled.is_none() && bytes != 0 {
        report["grid_conditional_on_resolved_stars"] = json!(true);
    }
    report["working_grid_bytes"] = json!(bytes);
    Ok(meta)
}

pub(super) fn preflight(ctx: &Ctx, req: BuildRequest, report: &mut Value) -> Result<()> {
    check_input(ctx, &req)?;
    if let Some(d) = &req.dust {
        crate::ops::dust::check_map_shape(ctx, d, &req.geometry)?;
    }
    if let (Some(PopulationInput::Build(pop)), Some(model)) = (&req.population, &req.spatial_model) {
        let meta = preflight_spatial(ctx, model, &req.geometry, req.offset_pixels, req.outside, pop, ctx.exec.max_memory_bytes, report)?;
        report["spatial_model"] = meta;
    }
    Ok(())
}

pub fn build(ctx: &Ctx, req: BuildRequest) -> Result<OpOutput> {
    if let Some(s) = check_input(ctx, &req)? {
        let mut res = source_summary(&s);
        let r = put_source(ctx, s, vec![])?;
        res["source_artifact_id"] = json!(r.artifact_id);
        return Ok(OpOutput::new(res).with(r));
    }
    let mut out = OpOutput::default();
    let mut timings = crate::ops::Timings::start();
    let model = match (&req.spatial_model, &req.uniform_surface_brightness) {
        (Some(m), _) => m.clone(),
        (None, Some(_)) => SpatialModelSpec::Uniform,
        (None, None) => return Err(Error::invalid("/spatial_model", "A population source needs spatial_model.")),
    };
    // Fast compact recipe path: keep population and source as tiny (~50 KB)
    // self-contained recipes unless we are combining with pre-existing
    // materialized positions or a legacy materialized population.
    let maybe_recipe_pop: Option<(crate::recipe::RecipePopulation, String)> = if matches!(model, SpatialModelSpec::Positions { .. }) {
        None
    } else {
        match &req.population {
            Some(PopulationInput::Artifact(p)) => {
                let l = ctx.store().load(&p.artifact_id, "/population/artifact_id", &["population"])?;
                crate::recipe::RecipePopulation::try_load(&l)?.map(|rp| (rp, p.artifact_id.clone()))
            }
            Some(PopulationInput::Build(pop_req)) => {
                let (rp, iso_id, iso_ref) = crate::ops::population::build_recipe_population(ctx, pop_req, "component-0").map_err(|e| e.under("/population"))?;
                if let Some(i) = iso_ref {
                    out.artifacts.push(i);
                }
                let r = crate::ops::population::put_recipe_population(ctx, &rp, vec![iso_id]).map_err(|e| e.under("/population"))?;
                let id = r.artifact_id.clone();
                out.artifacts.push(r);
                Some((rp, id))
            }
            None => {
                let u = req.uniform_surface_brightness.as_ref().unwrap();
                let (rp, r, iso_ref) = uniform_recipe_population(ctx, u, &req.geometry)?;
                if let Some(i) = iso_ref {
                    out.artifacts.push(i);
                }
                let id = r.artifact_id.clone();
                out.artifacts.push(r);
                Some((rp, id))
            }
        }
    };
    if let Some((rp, pop_id)) = maybe_recipe_pop {
        timings.lap("load_population");
        let (rs, _prep) = build_recipe_source(
            ctx,
            &rp,
            Some(&pop_id),
            &model,
            &req.geometry,
            req.offset_pixels,
            req.outside,
            req.label_type.as_deref(),
            req.smooth_light,
            req.dust.as_ref(),
            ctx.exec.max_memory_bytes,
        )?;
        timings.lap("sample_and_assemble");
        let mut res = recipe_source_summary(&rs);
        let (meta, members) = crate::recipe::source_recipe_bundle(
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
        let mut inputs = vec![pop_id.clone()];
        inputs.extend(req.dust.as_ref().map(|d| d.map.artifact_id.clone()));
        let r = ctx.put("source", meta, members, inputs)?;
        timings.lap("store");
        res["timings_ms"] = timings.json();
        res["source_artifact_id"] = json!(r.artifact_id);
        res["population_artifact_id"] = json!(pop_id);
        out.result = res;
        return Ok(out.with(r));
    }

    let (population, pop_id) = match &req.population {
        Some(PopulationInput::Artifact(p)) => (load_population(ctx, &p.artifact_id, "/population/artifact_id")?, p.artifact_id.clone()),
        Some(PopulationInput::Build(pop_req)) => {
            let (p, iso_id, iso_ref) = build_population(ctx, pop_req, "component-0").map_err(|e| e.under("/population"))?;
            if let Some(i) = iso_ref {
                out.artifacts.push(i);
            }
            let r = put_population_ref(ctx, &p, vec![iso_id])?;
            let id = r.artifact_id.clone();
            out.artifacts.push(r);
            (p, id)
        }
        None => {
            let u = req.uniform_surface_brightness.as_ref().unwrap();
            let (p, r, iso_ref) = uniform_population(ctx, u, &req.geometry)?;
            if let Some(i) = iso_ref {
                out.artifacts.push(i);
            }
            let id = r.artifact_id.clone();
            out.artifacts.push(r);
            (p, id)
        }
    };
    timings.lap("load_population");
    let s = population_source(ctx, &population, &pop_id, &model, &req)?;
    timings.lap("sample_and_assemble");
    let mut res = source_summary(&s);
    let mut inputs = vec![pop_id.clone()];
    inputs.extend(req.dust.as_ref().map(|d| d.map.artifact_id.clone()));
    let r = put_source(ctx, s, inputs)?;
    timings.lap("store");
    res["timings_ms"] = timings.json();
    res["source_artifact_id"] = json!(r.artifact_id);
    res["population_artifact_id"] = json!(pop_id);
    out.result = res;
    Ok(out.with(r))
}

pub fn recipe_source_summary(rs: &crate::recipe::RecipeSource) -> Value {
    json!({
        "geometry": rs.geometry,
        "bands": rs.bands,
        "magnitude_system": rs.magnitude_system,
        "num_stars": rs.num_stars,
        "inside": rs.inside_count,
        "outside_retained": rs.num_stars.saturating_sub(rs.inside_count),
        "labels": rs.labels,
        "smooth_components": rs.smooth.iter().map(|c| json!({ "component_id": c.component_id, "label": c.label, "profile": c.profile, "apparent_mag": c.apparent_mag })).collect::<Vec<_>>(),
        "components": rs.components,
        "provenance": rs.provenance,
    })
}

pub type SpatialRecipeParts = (Option<crate::recipe::PositionsRecipe>, Option<spatial::WeightGrid>, Option<SmoothProfile>, Option<Model>, Value);

/// Resolve a radius quantity given in either angular units (`arcsec`, `arcmin`, `deg`, `mas`, `rad`)
/// or physical length (`pc`, `kpc`, ...) with an optional `distance_pc`.
fn radius_arcsec(q: &Quantity, distance_pc: Option<f64>, pointer: &str) -> Result<f64> {
    if let Ok(arcsec) = crate::units::angle_arcsec(q, pointer) {
        artpop_core::error::require_positive(arcsec, &format!("{pointer}/value"), "Angular radius")?;
        return Ok(arcsec);
    }
    let pc = crate::units::length_pc(q, pointer)?;
    artpop_core::error::require_positive(pc, &format!("{pointer}/value"), "Physical radius")?;
    let d = distance_pc
        .ok_or_else(|| Error::invalid("/distance", "Physical radii need a single distance (give distance, or specify the radius in arcsec/arcmin)."))?;
    Ok(spatial::angular_size_arcsec(pc, d))
}

#[allow(clippy::too_many_arguments)]
fn resolve_king_radii(
    core_radius: &Quantity,
    tidal_radius: &Option<Quantity>,
    concentration: Option<f64>,
    ellipticity: f64,
    theta: &Quantity,
    distance_pc: Option<f64>,
    ps: f64,
) -> Result<(f64, f64, f64, f64, f64)> {
    let rc_arcsec = radius_arcsec(core_radius, distance_pc, "/spatial_model/core_radius")?;
    let rt_arcsec = match (tidal_radius, concentration) {
        (Some(tr), None) => radius_arcsec(tr, distance_pc, "/spatial_model/tidal_radius")?,
        (None, Some(c)) => {
            if !(c.is_finite() && c > 0.0 && c <= 6.0) {
                return Err(Error::invalid("/spatial_model/concentration", "King concentration c = log10(r_t / r_c) must satisfy 0 < c <= 6."));
            }
            rc_arcsec * 10f64.powf(c)
        }
        _ => return Err(Error::invalid("/spatial_model", "King model requires exactly one of tidal_radius or concentration.")),
    };
    if rt_arcsec <= rc_arcsec {
        return Err(Error::invalid("/spatial_model/tidal_radius", "King tidal_radius must exceed core_radius."));
    }
    if !(0.0..1.0).contains(&ellipticity) {
        return Err(Error::invalid("/spatial_model/ellipticity", "Ellipticity must satisfy 0 <= ellipticity < 1."));
    }
    let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
    Ok((rc_arcsec, rt_arcsec, rc_arcsec / ps, rt_arcsec / ps, theta_rad))
}

/// Construct a [`crate::recipe::PositionsRecipe`] for Sersic, Plummer, Uniform,
/// or Grid models along with smooth-light profile metadata (no full position array).
#[allow(clippy::too_many_arguments)]
pub fn build_spatial_recipe(
    ctx: &Ctx,
    model: &SpatialModelSpec,
    count: Option<usize>,
    g: &Geometry,
    offset: (f64, f64),
    outside: OutsidePolicy,
    distance_pc: Option<f64>,
    seed: artpop_core::rng::Seed,
    stage: Option<&str>,
    keys: &[&str],
    grid_budget: u64,
) -> Result<SpatialRecipeParts> {
    // Preflight shares units, model checks and shape metadata. Avoid materializing large grids.
    let checking = stage.is_none();
    // Only an unavailable isochrone with a magnitude cut has an unknown count.
    // Its sampler may never be needed, so report its cost without rejecting it.
    let conditional = count.is_none();
    let n = count.unwrap_or_default();
    let stage = stage.unwrap_or_default();
    let coords = g.coordinates;
    let (dx, dy) = offset;
    let center = coords.model_center(g.width, g.height);
    let shape_center = (center.0 + dx, center.1 + dy);
    check_model_center(model, shape_center, g, n > 0, outside)?;
    let seed_hex = seed.to_hex();
    let keys_owned: Vec<String> = keys.iter().map(|s| (*s).to_string()).collect();
    Ok(match model {
        SpatialModelSpec::Sersic { effective_radius, n: sn, ellipticity, theta, num_effective_radii, sampler } => {
            let ps = g.pixel_scale("/geometry")?;
            let r_arcsec = radius_arcsec(effective_radius, distance_pc, "/spatial_model/effective_radius")?;
            let r_pc = distance_pc.map(|d| r_arcsec * d / 206_264.806_247_096_36);
            let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
            let r_pix = r_arcsec / ps;
            let (limit, budget) = if conditional { (u64::MAX, u64::MAX) } else { (ctx.exec.max_grid_pixels, grid_budget) };
            let side = sersic_sampling_side(r_pix, *num_effective_radii, n > 0 || conditional, limit)?;
            let bytes = side.map(|s| grid_bytes(s, s, Some(*sampler), limit, budget)).transpose()?.unwrap_or(0);
            // Validate Sersic parameters early (e.g. n <= 0 or ellip >= 1).
            let c = (side.unwrap_or(1) / 2) as f64;
            let grid_model = Model::Sersic { x0: c, y0: c, amplitude: 1.0, r_eff: r_pix, n: *sn, ellip: *ellipticity, theta: theta_rad };
            grid_model.validate("/spatial_model", 0)?;
            let shape = Model::Sersic { x0: shape_center.0, y0: shape_center.1, amplitude: 1.0, r_eff: r_pix, n: *sn, ellip: *ellipticity, theta: theta_rad };
            let rec = crate::recipe::PositionsRecipe::Sersic {
                seed_hex,
                stage: stage.into(),
                keys: keys_owned,
                count: n,
                r_eff_pix: r_pix,
                n: *sn,
                ellipticity: *ellipticity,
                theta_rad,
                num_effective_radii: *num_effective_radii,
                sampler: *sampler,
                offset: [dx, dy],
                outside,
            };
            (
                Some(rec),
                None,
                Some(SmoothProfile::Sersic { r_eff_arcsec: r_arcsec, n: *sn, ellip: *ellipticity, theta_rad }),
                Some(shape),
                json!({ "kind": "sersic", "working_grid_bytes": bytes, "half_light_radius_pc": r_pc, "half_light_radius_arcsec": r_arcsec, "half_light_radius_pixels": r_pix, "grid_side": side, "sampler": sampler, "truncation": if side.is_some() { "square grid (ArtPop sersic_xy)" } else { "analytic, clipped to frame" } }),
            )
        }
        SpatialModelSpec::Plummer { scale_radius } => {
            let ps = g.pixel_scale("/geometry")?;
            let a_arcsec = radius_arcsec(scale_radius, distance_pc, "/spatial_model/scale_radius")?;
            let a_pc = distance_pc.map(|d| a_arcsec * d / 206_264.806_247_096_36);
            let a_pix = a_arcsec / ps;
            artpop_core::error::require_positive(a_pix, "/scale_radius", "Plummer scale radius")?;
            let shape = Model::Plummer { x0: shape_center.0, y0: shape_center.1, amplitude: 1.0, scale_radius: a_pix };
            let rec = crate::recipe::PositionsRecipe::Plummer {
                seed_hex,
                stage: stage.into(),
                keys: keys_owned,
                count: n,
                scale_radius_pix: a_pix,
                offset: [dx, dy],
                outside,
            };
            (
                Some(rec),
                None,
                Some(SmoothProfile::Plummer { scale_radius_arcsec: a_arcsec }),
                Some(shape),
                json!({ "kind": "plummer", "scale_radius_pc": a_pc, "scale_radius_arcsec": a_arcsec, "scale_radius_pixels": a_pix }),
            )
        }
        SpatialModelSpec::King { core_radius, tidal_radius, concentration, ellipticity, theta } => {
            let ps = g.pixel_scale("/geometry")?;
            let (rc_arcsec, rt_arcsec, rc_pix, rt_pix, theta_rad) =
                resolve_king_radii(core_radius, tidal_radius, *concentration, *ellipticity, theta, distance_pc, ps)?;
            let shape = Model::King {
                x0: shape_center.0,
                y0: shape_center.1,
                amplitude: 1.0,
                core_radius: rc_pix,
                tidal_radius: rt_pix,
                ellip: *ellipticity,
                theta: theta_rad,
            };
            let rec = crate::recipe::PositionsRecipe::King {
                seed_hex,
                stage: stage.into(),
                keys: keys_owned,
                count: n,
                core_radius_pix: rc_pix,
                tidal_radius_pix: rt_pix,
                ellipticity: *ellipticity,
                theta_rad,
                offset: [dx, dy],
                outside,
            };
            (
                Some(rec),
                None,
                Some(SmoothProfile::King { core_radius_arcsec: rc_arcsec, tidal_radius_arcsec: rt_arcsec, ellip: *ellipticity, theta_rad }),
                Some(shape),
                json!({
                    "kind": "king",
                    "core_radius_arcsec": rc_arcsec,
                    "tidal_radius_arcsec": rt_arcsec,
                    "concentration": (rt_arcsec / rc_arcsec).log10(),
                    "core_radius_pixels": rc_pix,
                    "tidal_radius_pixels": rt_pix,
                    "ellipticity": ellipticity,
                }),
            )
        }
        SpatialModelSpec::Disk { scale_radius, scale_height, inclination_deg, theta, vertical_profile } => {
            let ps = g.pixel_scale("/geometry")?;
            let hr_arcsec = radius_arcsec(scale_radius, distance_pc, "/spatial_model/scale_radius")?;
            let hz_arcsec = radius_arcsec(scale_height, distance_pc, "/spatial_model/scale_height")?;
            let hr_pix = hr_arcsec / ps;
            let hz_pix = hz_arcsec / ps;
            let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
            if !(0.0..=90.0).contains(inclination_deg) {
                return Err(Error::invalid("/spatial_model/inclination_deg", "Disk inclination_deg must lie in [0, 90]."));
            }
            let shape = Model::Disk {
                x0: shape_center.0,
                y0: shape_center.1,
                amplitude: 1.0,
                scale_radius: hr_pix,
                scale_height: hz_pix,
                inclination_deg: *inclination_deg,
                theta: theta_rad,
                vertical_profile: *vertical_profile,
            };
            shape.validate("/spatial_model", 0)?;
            let rec = crate::recipe::PositionsRecipe::Disk {
                seed_hex,
                stage: stage.into(),
                keys: keys_owned,
                count: n,
                scale_radius_pix: hr_pix,
                scale_height_pix: hz_pix,
                inclination_deg: *inclination_deg,
                theta_rad,
                vertical_profile: *vertical_profile,
                offset: [dx, dy],
                outside,
            };
            (
                Some(rec),
                None,
                Some(SmoothProfile::Disk {
                    scale_radius_arcsec: hr_arcsec,
                    scale_height_arcsec: hz_arcsec,
                    inclination_deg: *inclination_deg,
                    theta_rad,
                    vertical_profile: *vertical_profile,
                }),
                Some(shape),
                json!({
                    "kind": "disk",
                    "scale_radius_arcsec": hr_arcsec,
                    "scale_height_arcsec": hz_arcsec,
                    "scale_radius_pixels": hr_pix,
                    "scale_height_pixels": hz_pix,
                    "inclination_deg": inclination_deg,
                    "vertical_profile": vertical_profile,
                }),
            )
        }
        SpatialModelSpec::Spiral {
            scale_radius,
            arms,
            pitch_deg,
            arm_contrast,
            ellipticity,
            theta,
            inner_taper,
            clumpiness,
            num_scale_radii,
            arm_start_radius,
            flocculence,
            sampler,
        } => {
            let ps = g.pixel_scale("/geometry")?;
            let r_arcsec = radius_arcsec(scale_radius, distance_pc, "/spatial_model/scale_radius")?;
            let r_pix = r_arcsec / ps;
            let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
            if !(*num_scale_radii > 0.0 && num_scale_radii.is_finite()) {
                return Err(Error::invalid("/spatial_model/num_scale_radii", "num_scale_radii must be positive and finite."));
            }
            let half = (r_pix * *num_scale_radii).ceil() as usize;
            let side = half.saturating_mul(2).saturating_add(1).max(3);
            let bytes = grid_bytes(side, side, (n > 0).then_some(*sampler), ctx.exec.max_grid_pixels, grid_budget)?;
            let bytes = if conditional { bytes.saturating_add(sampler.working_bytes(side * side)) } else { bytes };
            let c = (side / 2) as f64;
            let grid_model = Model::Spiral {
                x0: c,
                y0: c,
                amplitude: 1.0,
                scale_radius: r_pix,
                arms: *arms,
                pitch_deg: *pitch_deg,
                arm_contrast: *arm_contrast,
                ellip: *ellipticity,
                theta: theta_rad,
                inner_taper: *inner_taper,
                clumpiness: *clumpiness,
                outer_radius: *num_scale_radii,
                arm_start_radius: *arm_start_radius,
                flocculence: *flocculence,
            };
            grid_model.validate("/spatial_model", 0)?;
            if checking {
                return Ok((None, None, None, None, json!({"kind":"spiral","working_grid_bytes":bytes,"scale_radius_pixels":r_pix,"grid_side":side})));
            }
            let wg = spatial::WeightGrid::from_model(&grid_model, side, side, ctx.exec.max_grid_pixels)?;
            let (shape, total_weight) = place_spiral(grid_model, shape_center, &wg, coords)?;
            let rec = crate::recipe::PositionsRecipe::Grid {
                seed_hex,
                stage: stage.into(),
                keys: keys_owned,
                count: n,
                grid_width: wg.width,
                grid_height: wg.height,
                sampler: *sampler,
                offset: [dx, dy],
                outside,
            };
            (
                Some(rec),
                Some(wg),
                Some(SmoothProfile::Spiral { scale_radius_arcsec: r_arcsec, total_weight }),
                Some(shape),
                json!({
                    "kind": "spiral",
                    "scale_radius_arcsec": r_arcsec,
                    "scale_radius_pixels": r_pix,
                    "arms": arms,
                    "pitch_deg": pitch_deg,
                    "arm_contrast": arm_contrast,
                    "ellipticity": ellipticity,
                    "clumpiness": clumpiness,
                    "arm_start_radius": arm_start_radius,
                    "flocculence": flocculence,
                    "grid_side": side,
                    "sampler": sampler,
                }),
            )
        }
        SpatialModelSpec::Uniform => {
            if dx != 0.0 || dy != 0.0 {
                ctx.warn("OFFSET_IGNORED", "Offsets do not apply to a uniform distribution.");
            }
            let rec = crate::recipe::PositionsRecipe::Uniform { seed_hex, stage: stage.into(), keys: keys_owned, count: n };
            (Some(rec), None, Some(SmoothProfile::Constant), Some(Model::Constant { amplitude: 1.0 }), json!({ "kind": "uniform" }))
        }
        SpatialModelSpec::Grid { grid, sampler } => {
            let (loaded, _, bytes) = checked_grid(ctx, &grid.artifact_id, "/spatial_model/grid/artifact_id", Some(*sampler), count, grid_budget)?;
            if checking {
                return Ok((
                    None,
                    None,
                    None,
                    None,
                    json!({"kind":"grid","grid_artifact_id":grid.artifact_id,"grid_width":loaded.manifest.metadata["width"],
                     "grid_height":loaded.manifest.metadata["height"],"working_grid_bytes":bytes}),
                ));
            }
            let wg = read_grid(&loaded)?;
            let gmeta = loaded.manifest.metadata;
            let rec = crate::recipe::PositionsRecipe::Grid {
                seed_hex,
                stage: stage.into(),
                keys: keys_owned,
                count: n,
                grid_width: wg.width,
                grid_height: wg.height,
                sampler: *sampler,
                offset: [dx, dy],
                outside,
            };
            (
                Some(rec),
                Some(wg),
                Some(SmoothProfile::Grid { grid_artifact_id: grid.artifact_id.clone(), offset_pixels: [dx, dy] }),
                Some(Model::Constant { amplitude: 1.0 }),
                json!({ "kind": "grid", "grid_artifact_id": grid.artifact_id, "sampler": sampler, "grid": gmeta }),
            )
        }
        SpatialModelSpec::Positions { .. } => (None, None, None, None, Value::Null),
    })
}

/// Build a compact self-contained [`crate::recipe::RecipeSource`] together with
/// its prepared spatial sampler (reused across bands in `simulate`).
#[allow(clippy::too_many_arguments)]
pub fn build_recipe_source(
    ctx: &Ctx,
    rp: &crate::recipe::RecipePopulation,
    pop_id: Option<&str>,
    model: &SpatialModelSpec,
    g: &Geometry,
    offset_pixels: [f64; 2],
    outside: OutsidePolicy,
    label_type: Option<&str>,
    smooth_light: bool,
    dust_spec: Option<&crate::ops::dust::DustSpec>,
    grid_budget: u64,
) -> Result<(crate::recipe::RecipeSource, crate::recipe::PreparedSpatial)> {
    let n = rp.num_stars;
    let d0 = rp.components[0].distance_pc;
    let single = rp.components.iter().all(|c| (c.distance_pc - d0).abs() <= 1e-9 * d0);
    let seed = if n > 0 { ctx.seed()? } else { artpop_core::rng::Seed(0) };
    let dust_loaded = dust_spec.map(|d| crate::ops::dust::resolve(ctx, d, &rp.filters, g, seed)).transpose()?;
    let dust = dust_loaded.as_ref().map(|(r, _)| r.clone());
    // Storage policy and photometric bands change artifact IDs, never the spatial draw.
    let (rec_opt, grid_weights, profile, shape, model_meta) = build_spatial_recipe(
        ctx,
        model,
        Some(n),
        g,
        (offset_pixels[0], offset_pixels[1]),
        outside,
        if single { Some(d0) } else { None },
        seed,
        Some("source.position"),
        &[],
        grid_budget,
    )?;
    let spatial_rec = rec_opt.ok_or_else(|| Error::internal("Expected a spatial recipe."))?;
    // Validate label_type upfront so bad label names fail immediately.
    let labels = match label_type {
        None => None,
        Some("phases") => {
            if !rp.has_eep {
                return Err(Error::new(ErrorCode::DataMissing, "Phase labels need EEP values.").at("/label_type"));
            }
            Some(Labels::Categorical { name: "phase".into(), categories: pop::PHASE_LABELS.iter().map(|s| s.to_string()).collect() })
        }
        Some(name) => {
            match name {
                "star_id" | "component" | "initial_mass" | "current_mass" | "star_mass" => {}
                "eep" => {
                    if !rp.has_eep {
                        return Err(Error::new(ErrorCode::DataMissing, "This population has no eep column.").at("/label_type"));
                    }
                }
                "log_L" => {
                    if !rp.isochrones.iter().all(|i| i.log_l.is_some()) {
                        return Err(Error::new(ErrorCode::DataMissing, "This population has no log_L column.").at("/label_type"));
                    }
                }
                "log_Teff" => {
                    if !rp.isochrones.iter().all(|i| i.log_teff.is_some()) {
                        return Err(Error::new(ErrorCode::DataMissing, "This population has no log_Teff column.").at("/label_type"));
                    }
                }
                band => {
                    rp.filter_index(band, "/label_type")?;
                }
            }
            Some(Labels::Numeric { name: name.into() })
        }
    };
    let prep = spatial_rec.prepare(grid_weights.as_ref(), ctx.exec.max_grid_pixels)?;
    let (inside_count, outside_count) = spatial_rec.count_and_validate(&prep, g)?;
    if outside_count > 0 {
        ctx.warn("STARS_OUTSIDE_FRAME", format!("{outside_count} of {n} stars fall outside the frame (policy {outside:?})."));
    }
    let retained = if outside == OutsidePolicy::Drop { inside_count } else { n };
    let mut smooth = Vec::new();
    if smooth_light {
        for c in &rp.components {
            if c.unresolved.is_empty() {
                continue;
            }
            match (&profile, &shape) {
                (Some(pr), Some(sh)) => {
                    let mags: IndexMap<String, Option<f64>> = rp
                        .filters
                        .iter()
                        .enumerate()
                        .map(|(b, f)| {
                            let fl = c.unresolved.flux1_abs[b];
                            let m = if fl > 0.0 { Some(-2.5 * fl.log10() + c.distance_modulus() + c.extinction[b]) } else { None };
                            (f.clone(), m)
                        })
                        .collect();
                    smooth.push(SmoothComponent { integrate_pixels: false, component_id: c.id, label: c.label.clone(), profile: pr.clone(), shape: sh.clone(), apparent_mag: mags, dust: dust.clone() });
                }
                _ => ctx.warn("SMOOTH_LIGHT_SKIPPED", format!("Component {} has unresolved light but the {} model has no analytic smooth profile; render it with image.smooth or use sersic/plummer/uniform.", c.id, model_meta["kind"])),
            }
        }
    }
    let source_recipe = crate::recipe::SourceRecipe {
        pop_components: rp.components.clone(),
        pop_recipes: rp.recipes.clone(),
        spatial: spatial_rec,
        label_type: label_type.map(String::from),
        dust: dust.clone(),
    };
    let rs = crate::recipe::RecipeSource {
        render_overlay: None,
        geometry: g.clone(),
        bands: rp.filters.clone(),
        magnitude_system: rp.magnitude_system.clone(),
        num_stars: retained,
        inside_count,
        labels,
        smooth,
        components: rp.components.iter().map(|c| json!({ "id": c.id, "label": c.label, "distance_pc": c.distance_pc })).collect(),
        provenance: json!({ "kind": "population", "population_artifact_id": pop_id, "spatial_model": model_meta, "offset_pixels": offset_pixels, "outside_policy": outside, "generated": n, "outside": outside_count }),
        recipe: source_recipe,
        isochrones: rp.isochrones.clone(),
        grid_weights,
        dust: dust_loaded.map(|(r, m)| crate::ops::dust::LoadedDust::from_map(&r, m, &rp.filters)).transpose()?,
    };
    Ok((rs, prep))
}

fn uniform_recipe_population(
    ctx: &Ctx,
    u: &UniformSurfaceBrightness,
    g: &Geometry,
) -> Result<(crate::recipe::RecipePopulation, crate::store::ArtifactRef, Option<crate::store::ArtifactRef>)> {
    let ps = g.pixel_scale("/geometry")?;
    let (iso, _iso_id, _) = crate::ops::population::resolve_isochrone(ctx, &u.isochrone, "/uniform_surface_brightness/isochrone")?;
    let imf = u.imf.build()?;
    let b = iso.filter_index(&u.band).map_err(|e| e.at("/uniform_surface_brightness/band"))?;
    let mean_mag = iso.ssp_mag(&u.band, &imf, artpop_core::imf::Moment::Number)?;
    let d = crate::units::length_pc(&u.distance, "/uniform_surface_brightness/distance")?;
    let ext = u.extinction_mag.resolve(&iso.filters, "/uniform_surface_brightness/extinction_mag")?;
    let a = if u.surface_brightness_frame == CutoffFrame::Observed { ext[b] } else { 0.0 };
    let per_pix = pop::stars_per_pixel(u.surface_brightness, mean_mag + a, d, ps);
    let n = (per_pix * (g.width * g.height) as f64) as u64;
    if n == 0 {
        return Err(Error::domain("/uniform_surface_brightness/surface_brightness", "The surface brightness corresponds to zero stars in this frame."));
    }
    let preq = PopBuild {
        isochrone: u.isochrone.clone(),
        normalization: crate::types::CountOrMass::Count { value: n },
        imf: u.imf.clone(),
        distance: u.distance.clone(),
        extinction_mag: u.extinction_mag.clone(),
        mag_limit: u.mag_limit.clone(),
        resolved: true,
        add_remnants: u.add_remnants,
        remnant_model: Default::default(),
        mass_tolerance: 0.01,
        sampling: SamplingOptions::default(),
        label: Some("uniform".into()),
    };
    let (rp, iso_id, iso_ref) = crate::ops::population::build_recipe_population(ctx, &preq, "uniform-surface-brightness")?;
    let r = crate::ops::population::put_recipe_population(ctx, &rp, vec![iso_id])?;
    ctx.warn(
        "UNIFORM_SB_COUNT",
        format!("Uniform surface brightness implies {per_pix:.6} stars/pixel ({n} stars, mean absolute {} = {mean_mag:.4} with the selected IMF).", u.band),
    );
    Ok((rp, r, iso_ref))
}

fn inside_frame(coords: Coordinates, x: f64, y: f64, g: &Geometry) -> bool {
    coords.inside(x, y, g.width, g.height)
}

fn inline_stars_source(ctx: &Ctx, inl: &InlineStarsInput, req: &BuildRequest) -> Result<SourceData> {
    if inl.stars.is_empty() {
        return Err(Error::invalid("/inline_stars/stars", "Give at least one star."));
    }
    if inl.stars.len() > ctx.config().limits.max_inline_values {
        return Err(Error::new(ErrorCode::ResourceLimit, "Inline stars exceed max_inline_values; use a CSV catalog.").at("/inline_stars/stars"));
    }
    let bands: Vec<String> = inl.stars[0].mags.keys().cloned().collect();
    if bands.is_empty() {
        return Err(Error::invalid("/inline_stars/stars/0/apparent_magnitudes", "Each inline star must supply at least one band magnitude."));
    }
    let coords = req.geometry.coordinates;
    let mut s = SourceData {
        geometry: req.geometry.clone(),
        bands: bands.clone(),
        magnitude_system: inl.magnitude_system.clone().unwrap_or_else(|| "AB".into()),
        x: Vec::with_capacity(inl.stars.len()),
        y: Vec::with_capacity(inl.stars.len()),
        inside: Vec::with_capacity(inl.stars.len()),
        mags: vec![Vec::with_capacity(inl.stars.len()); bands.len()],
        component: Vec::with_capacity(inl.stars.len()),
        star_index: Vec::with_capacity(inl.stars.len()),
        labels: None,
        smooth: vec![],
        components: vec![json!({ "id": 0, "label": "inline_stars" })],
        provenance: json!({ "kind": "inline_stars", "rows": inl.stars.len() }),
    };
    let (mut invalid, mut dropped) = (0u64, 0u64);
    for (r, star) in inl.stars.iter().enumerate() {
        let sp = inl.star_pointer("/inline_stars", r);
        let (x, y) = (star.x + req.offset_pixels[0], star.y + req.offset_pixels[1]);
        if !x.is_finite() || !y.is_finite() {
            if req.invalid == InvalidPolicy::Error {
                return Err(Error::nonfinite(&sp, "Inline star coordinate is not finite."));
            }
            invalid += 1;
            continue;
        }
        let ins = inside_frame(coords, x, y, &req.geometry);
        if !ins {
            match req.outside {
                OutsidePolicy::Error => return Err(Error::new(ErrorCode::OutOfDomain, format!("Inline star {r} lies outside the frame.")).at("/outside")),
                OutsidePolicy::Drop => {
                    dropped += 1;
                    continue;
                }
                OutsidePolicy::RetainMarked => {}
            }
        }
        for (k, b) in bands.iter().enumerate() {
            let m = star
                .mags
                .get(b)
                .copied()
                .ok_or_else(|| Error::invalid(&format!("{sp}/apparent_magnitudes"), format!("Star {r} is missing magnitude for band '{b}'.")))?;
            if !m.is_finite() {
                return Err(Error::nonfinite(&format!("{sp}/apparent_magnitudes/{b}"), "Magnitude must be finite."));
            }
            s.mags[k].push(m);
        }
        if let Some(extra) = star.mags.keys().find(|k| !bands.contains(k)) {
            return Err(Error::invalid(
                &format!("{sp}/apparent_magnitudes/{extra}"),
                format!("Star {r} has extra band '{extra}' not present on star 0; every inline star must share the same band keys."),
            ));
        }
        s.x.push(x);
        s.y.push(y);
        s.inside.push(ins);
        s.component.push(0);
        s.star_index.push(r as u64);
    }
    s.provenance["invalid_dropped"] = json!(invalid);
    s.provenance["outside_dropped"] = json!(dropped);
    Ok(s)
}

fn catalog_source(ctx: &Ctx, cat: &CatalogInput, req: &BuildRequest) -> Result<SourceData> {
    let text = ctx.read_text(&cat.path, "/catalog/path")?;
    let t = artpop_io::csv::parse(&text, crate::types::delimiter(&cat.delimiter, "/catalog/delimiter")?).map_err(|e| e.under("/catalog"))?;
    let xs = t.require(&cat.x_pixel_column, "/catalog/x_pixel_column")?;
    let ys = t.require(&cat.y_pixel_column, "/catalog/y_pixel_column")?;
    if cat.magnitude_columns.is_empty() {
        return Err(Error::invalid("/catalog/magnitude_columns", "Map at least one band to a magnitude column."));
    }
    let mag_cols: Vec<&[f64]> = cat.magnitude_columns.iter().map(|(b, c)| t.require(c, &format!("/catalog/magnitude_columns/{b}"))).collect::<Result<_>>()?;
    let label_col = cat.label_column.as_ref().map(|c| t.require(c, "/catalog/label_column")).transpose()?;
    if t.rows() as u64 > ctx.exec.max_stars {
        return Err(Error::new(ErrorCode::ResourceLimit, "Catalog exceeds execution.max_stars.")
            .with_details(json!({ "rows": t.rows(), "max_stars": ctx.exec.max_stars })));
    }
    let coords = req.geometry.coordinates;
    let mut s = SourceData {
        geometry: req.geometry.clone(),
        bands: cat.magnitude_columns.keys().cloned().collect(),
        magnitude_system: cat.magnitude_system.clone().unwrap_or_else(|| "unspecified".into()),
        x: Vec::with_capacity(t.rows()),
        y: Vec::with_capacity(t.rows()),
        inside: Vec::with_capacity(t.rows()),
        mags: vec![Vec::with_capacity(t.rows()); mag_cols.len()],
        component: Vec::with_capacity(t.rows()),
        star_index: Vec::with_capacity(t.rows()),
        labels: cat.label_column.as_ref().map(|c| (Labels::Numeric { name: c.clone() }, Vec::new())),
        smooth: vec![],
        components: vec![json!({ "id": 0, "label": "catalog", "path": cat.path })],
        provenance: json!({ "kind": "catalog", "path": cat.path, "rows": t.rows() }),
    };
    let (mut invalid, mut dropped) = (0u64, 0u64);
    for r in 0..t.rows() {
        let (x, y) = (xs[r] + req.offset_pixels[0], ys[r] + req.offset_pixels[1]);
        if !x.is_finite() || !y.is_finite() {
            if req.invalid == InvalidPolicy::Error {
                return Err(Error::nonfinite("/catalog", format!("Catalog row {} has a non-finite coordinate.", r + 1))
                    .with_details(json!({ "row": r, "alternatives": ["invalid: drop"] })));
            }
            invalid += 1;
            continue;
        }
        let ins = inside_frame(coords, x, y, &req.geometry);
        if !ins {
            match req.outside {
                OutsidePolicy::Error => return Err(Error::new(ErrorCode::OutOfDomain, format!("Catalog row {} lies outside the frame.", r + 1)).at("/outside")),
                OutsidePolicy::Drop => {
                    dropped += 1;
                    continue;
                }
                OutsidePolicy::RetainMarked => {}
            }
        }
        s.x.push(x);
        s.y.push(y);
        s.inside.push(ins);
        for (k, col) in mag_cols.iter().enumerate() {
            s.mags[k].push(col[r]);
        }
        s.component.push(0);
        s.star_index.push(r as u64);
        if let (Some((_, v)), Some(lc)) = (s.labels.as_mut(), label_col) {
            v.push(lc[r]);
        }
    }
    if invalid > 0 {
        ctx.warn("INVALID_ROWS_DROPPED", format!("{invalid} catalog rows with non-finite coordinates were dropped."));
    }
    s.provenance["invalid_dropped"] = json!(invalid);
    s.provenance["outside_dropped"] = json!(dropped);
    Ok(s)
}

fn uniform_population(
    ctx: &Ctx,
    u: &UniformSurfaceBrightness,
    g: &Geometry,
) -> Result<(Population, crate::store::ArtifactRef, Option<crate::store::ArtifactRef>)> {
    let ps = g.pixel_scale("/geometry")?;
    let (iso, _iso_id, _) = crate::ops::population::resolve_isochrone(ctx, &u.isochrone, "/uniform_surface_brightness/isochrone")?;
    let imf = u.imf.build()?;
    let b = iso.filter_index(&u.band).map_err(|e| e.at("/uniform_surface_brightness/band"))?;
    let mean_mag = iso.ssp_mag(&u.band, &imf, artpop_core::imf::Moment::Number)?;
    let d = crate::units::length_pc(&u.distance, "/uniform_surface_brightness/distance")?;
    let ext = u.extinction_mag.resolve(&iso.filters, "/uniform_surface_brightness/extinction_mag")?;
    let a = if u.surface_brightness_frame == CutoffFrame::Observed { ext[b] } else { 0.0 };
    let per_pix = pop::stars_per_pixel(u.surface_brightness, mean_mag + a, d, ps);
    let n = (per_pix * (g.width * g.height) as f64) as u64;
    if n == 0 {
        return Err(Error::domain("/uniform_surface_brightness/surface_brightness", "The surface brightness corresponds to zero stars in this frame."));
    }
    let preq = PopBuild {
        isochrone: u.isochrone.clone(),
        normalization: crate::types::CountOrMass::Count { value: n },
        imf: u.imf.clone(),
        distance: u.distance.clone(),
        extinction_mag: u.extinction_mag.clone(),
        mag_limit: u.mag_limit.clone(),
        resolved: true,
        add_remnants: u.add_remnants,
        remnant_model: Default::default(),
        mass_tolerance: 0.01,
        sampling: SamplingOptions::default(),
        label: Some("uniform".into()),
    };
    let (p, iso_id, iso_ref) = build_population(ctx, &preq, "uniform-surface-brightness")?;
    let r = put_population_ref(ctx, &p, vec![iso_id])?;
    ctx.warn(
        "UNIFORM_SB_COUNT",
        format!("Uniform surface brightness implies {per_pix:.6} stars/pixel ({n} stars, mean absolute {} = {mean_mag:.4} with the selected IMF).", u.band),
    );
    Ok((p, r, iso_ref))
}

/// Normalize smooth spiral light over its full support at the detector's
/// subpixel phase. Clipping to the actual frame happens only during rendering.
fn place_spiral(mut model: Model, center: (f64, f64), grid: &spatial::WeightGrid, coords: spatial::Coordinates) -> Result<(Model, f64)> {
    let Model::Spiral { x0, y0, scale_radius, ellip, .. } = &mut model else { unreachable!() };
    let (dx, dy) = (center.0 - center.0.round(), center.1 - center.1.round());
    let integrate = coords == spatial::Coordinates::PixelCentersV1;
    let compact = integrate && *scale_radius * (1. - *ellip) <= 6.;
    let total = if !compact && dx == 0. && dy == 0. {
        grid.total
    } else {
        *x0 += dx;
        *y0 += dy;
        let prepared = model.prepare()?;
        let mut row = vec![0.; grid.width];
        let mut sum = 0.;
        for y in 0..grid.height {
            sum += if integrate { prepared.add_smooth_row_range(y as f64, 0, &mut row) } else { prepared.add_row_range(y as f64, 0, &mut row) };
        }
        artpop_core::error::require_positive(sum, "/spatial_model/scale_radius", "Sampled spiral weight")?;
        sum
    };
    if let Model::Spiral { x0, y0, .. } = &mut model {
        (*x0, *y0) = center;
    }
    Ok((model, total))
}

fn sersic_sampling_side(r_pix: f64, radii: f64, discrete: bool, max_pixels: u64) -> Result<Option<usize>> {
    artpop_core::error::require_positive(radii, "/spatial_model/num_effective_radii", "Number of effective radii")?;
    if !discrete {
        return Ok(None);
    }
    let side = spatial::sersic_grid_side(r_pix, radii)?;
    spatial::checked_pixels(side, side, max_pixels)?;
    Ok(Some(side))
}

fn check_model_center(model: &SpatialModelSpec, center: (f64, f64), g: &Geometry, sampled: bool, outside: OutsidePolicy) -> Result<()> {
    if matches!(model, SpatialModelSpec::Uniform | SpatialModelSpec::Grid { .. } | SpatialModelSpec::Positions { .. })
        || (!sampled && outside != OutsidePolicy::Error)
    {
        return Ok(());
    }
    let (x0, x1) = g.coordinates.frame(g.width);
    let (y0, y1) = g.coordinates.frame(g.height);
    if !(center.0 > x0 && center.0 < x1 && center.1 > y0 && center.1 < y1) {
        return Err(Error::invalid("/offset_pixels", format!("Source center ({}, {}) falls outside the image.", center.0, center.1)));
    }
    Ok(())
}

/// Sample `n` positions from a spatial model; also returns the matching
/// unit-amplitude smooth profile when the model has one.
#[allow(clippy::too_many_arguments)]
pub fn sample_spatial(
    ctx: &Ctx,
    model: &SpatialModelSpec,
    n: usize,
    g: &Geometry,
    offset: (f64, f64),
    outside: OutsidePolicy,
    distance_pc: Option<f64>,
    draws: Option<spatial::Draws>,
) -> Result<(Positions, Option<SmoothProfile>, Option<Model>, Value)> {
    let coords = g.coordinates;
    let (dx, dy) = offset;
    let center = coords.model_center(g.width, g.height);
    let shape_center = (center.0 + dx, center.1 + dy);
    check_model_center(model, shape_center, g, n > 0, outside)?;
    let req_outside = outside;
    let out: (Positions, Option<SmoothProfile>, Option<Model>, Value) = match model {
        SpatialModelSpec::Sersic { effective_radius, n: sn, ellipticity, theta, num_effective_radii, sampler } => {
            let ps = g.pixel_scale("/geometry")?;
            let r_arcsec = radius_arcsec(effective_radius, distance_pc, "/spatial_model/effective_radius")?;
            let r_pc = distance_pc.map(|d| r_arcsec * d / 206_264.806_247_096_36);
            let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
            let r_pix = r_arcsec / ps;
            let side = sersic_sampling_side(r_pix, *num_effective_radii, n > 0, ctx.exec.max_grid_pixels)?;
            let c = (side.unwrap_or(1) / 2) as f64;
            let grid_model = Model::Sersic { x0: c, y0: c, amplitude: 1.0, r_eff: r_pix, n: *sn, ellip: *ellipticity, theta: theta_rad };
            let pos = if n > 0 {
                let side = side.expect("a sampled Sérsic model has a grid");
                grid_bytes(side, side, Some(*sampler), ctx.exec.max_grid_pixels, ctx.exec.max_memory_bytes)?;
                let grid = spatial::WeightGrid::from_model(&grid_model, side, side, ctx.exec.max_grid_pixels).map_err(|e| e.under("/spatial_model"))?;
                spatial::sample_grid(&grid, *sampler, n, (g.width, g.height), (dx, dy), coords, req_outside, draws.unwrap())?
            } else {
                Positions::default()
            };
            let shape = Model::Sersic { x0: shape_center.0, y0: shape_center.1, amplitude: 1.0, r_eff: r_pix, n: *sn, ellip: *ellipticity, theta: theta_rad };
            (
                pos,
                Some(SmoothProfile::Sersic { r_eff_arcsec: r_arcsec, n: *sn, ellip: *ellipticity, theta_rad }),
                Some(shape),
                json!({ "kind": "sersic", "half_light_radius_pc": r_pc, "half_light_radius_arcsec": r_arcsec, "half_light_radius_pixels": r_pix, "grid_side": side, "sampler": sampler, "truncation": if side.is_some() { "square grid (ArtPop sersic_xy)" } else { "analytic, clipped to frame" } }),
            )
        }
        SpatialModelSpec::Plummer { scale_radius } => {
            let ps = g.pixel_scale("/geometry")?;
            let a_arcsec = radius_arcsec(scale_radius, distance_pc, "/spatial_model/scale_radius")?;
            let a_pc = distance_pc.map(|d| a_arcsec * d / 206_264.806_247_096_36);
            let a_pix = a_arcsec / ps;
            let pos = if n > 0 {
                spatial::sample_plummer(n, a_pix, (g.width, g.height), (dx, dy), coords, req_outside, draws.unwrap())?
            } else {
                Positions::default()
            };
            let shape = Model::Plummer { x0: shape_center.0, y0: shape_center.1, amplitude: 1.0, scale_radius: a_pix };
            (
                pos,
                Some(SmoothProfile::Plummer { scale_radius_arcsec: a_arcsec }),
                Some(shape),
                json!({ "kind": "plummer", "scale_radius_pc": a_pc, "scale_radius_arcsec": a_arcsec, "scale_radius_pixels": a_pix }),
            )
        }
        SpatialModelSpec::King { core_radius, tidal_radius, concentration, ellipticity, theta } => {
            let ps = g.pixel_scale("/geometry")?;
            let (rc_arcsec, rt_arcsec, rc_pix, rt_pix, theta_rad) =
                resolve_king_radii(core_radius, tidal_radius, *concentration, *ellipticity, theta, distance_pc, ps)?;
            let pos = if n > 0 {
                spatial::sample_king(n, rc_pix, rt_pix, *ellipticity, theta_rad, (g.width, g.height), (dx, dy), coords, req_outside, draws.unwrap())?
            } else {
                Positions::default()
            };
            let shape = Model::King {
                x0: shape_center.0,
                y0: shape_center.1,
                amplitude: 1.0,
                core_radius: rc_pix,
                tidal_radius: rt_pix,
                ellip: *ellipticity,
                theta: theta_rad,
            };
            (
                pos,
                Some(SmoothProfile::King { core_radius_arcsec: rc_arcsec, tidal_radius_arcsec: rt_arcsec, ellip: *ellipticity, theta_rad }),
                Some(shape),
                json!({
                    "kind": "king",
                    "core_radius_arcsec": rc_arcsec,
                    "tidal_radius_arcsec": rt_arcsec,
                    "concentration": (rt_arcsec / rc_arcsec).log10(),
                    "core_radius_pixels": rc_pix,
                    "tidal_radius_pixels": rt_pix,
                    "ellipticity": ellipticity,
                }),
            )
        }
        SpatialModelSpec::Disk { scale_radius, scale_height, inclination_deg, theta, vertical_profile } => {
            let ps = g.pixel_scale("/geometry")?;
            let hr_arcsec = radius_arcsec(scale_radius, distance_pc, "/spatial_model/scale_radius")?;
            let hz_arcsec = radius_arcsec(scale_height, distance_pc, "/spatial_model/scale_height")?;
            let hr_pix = hr_arcsec / ps;
            let hz_pix = hz_arcsec / ps;
            let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
            if !(0.0..=90.0).contains(inclination_deg) {
                return Err(Error::invalid("/spatial_model/inclination_deg", "Disk inclination_deg must lie in [0, 90]."));
            }
            let pos = if n > 0 {
                spatial::sample_disk(
                    n,
                    hr_pix,
                    hz_pix,
                    *inclination_deg,
                    theta_rad,
                    *vertical_profile,
                    (g.width, g.height),
                    (dx, dy),
                    coords,
                    req_outside,
                    draws.unwrap(),
                )?
            } else {
                Positions::default()
            };
            let shape = Model::Disk {
                x0: shape_center.0,
                y0: shape_center.1,
                amplitude: 1.0,
                scale_radius: hr_pix,
                scale_height: hz_pix,
                inclination_deg: *inclination_deg,
                theta: theta_rad,
                vertical_profile: *vertical_profile,
            };
            (
                pos,
                Some(SmoothProfile::Disk {
                    scale_radius_arcsec: hr_arcsec,
                    scale_height_arcsec: hz_arcsec,
                    inclination_deg: *inclination_deg,
                    theta_rad,
                    vertical_profile: *vertical_profile,
                }),
                Some(shape),
                json!({
                    "kind": "disk",
                    "scale_radius_arcsec": hr_arcsec,
                    "scale_height_arcsec": hz_arcsec,
                    "scale_radius_pixels": hr_pix,
                    "scale_height_pixels": hz_pix,
                    "inclination_deg": inclination_deg,
                    "vertical_profile": vertical_profile,
                }),
            )
        }
        SpatialModelSpec::Spiral {
            scale_radius,
            arms,
            pitch_deg,
            arm_contrast,
            ellipticity,
            theta,
            inner_taper,
            clumpiness,
            num_scale_radii,
            arm_start_radius,
            flocculence,
            sampler,
        } => {
            let ps = g.pixel_scale("/geometry")?;
            let r_arcsec = radius_arcsec(scale_radius, distance_pc, "/spatial_model/scale_radius")?;
            let r_pix = r_arcsec / ps;
            let theta_rad = crate::units::angle_rad(theta, "/spatial_model/position_angle")?;
            if !(*num_scale_radii > 0.0 && num_scale_radii.is_finite()) {
                return Err(Error::invalid("/spatial_model/num_scale_radii", "num_scale_radii must be positive and finite."));
            }
            let half = (r_pix * *num_scale_radii).ceil() as usize;
            let side = half.saturating_mul(2).saturating_add(1).max(3);
            grid_bytes(side, side, (n > 0).then_some(*sampler), ctx.exec.max_grid_pixels, ctx.exec.max_memory_bytes)?;
            let c = (side / 2) as f64;
            let grid_model = Model::Spiral {
                x0: c,
                y0: c,
                amplitude: 1.0,
                scale_radius: r_pix,
                arms: *arms,
                pitch_deg: *pitch_deg,
                arm_contrast: *arm_contrast,
                ellip: *ellipticity,
                theta: theta_rad,
                inner_taper: *inner_taper,
                clumpiness: *clumpiness,
                outer_radius: *num_scale_radii,
                arm_start_radius: *arm_start_radius,
                flocculence: *flocculence,
            };
            grid_model.validate("/spatial_model", 0)?;
            let wg = spatial::WeightGrid::from_model(&grid_model, side, side, ctx.exec.max_grid_pixels)?;
            let (shape, total_weight) = place_spiral(grid_model, shape_center, &wg, coords)?;
            let pos = if n > 0 {
                spatial::sample_grid(&wg, *sampler, n, (g.width, g.height), (dx, dy), coords, req_outside, draws.unwrap())?
            } else {
                Positions::default()
            };
            (
                pos,
                Some(SmoothProfile::Spiral { scale_radius_arcsec: r_arcsec, total_weight }),
                Some(shape),
                json!({
                    "kind": "spiral",
                    "scale_radius_arcsec": r_arcsec,
                    "scale_radius_pixels": r_pix,
                    "arms": arms,
                    "pitch_deg": pitch_deg,
                    "arm_contrast": arm_contrast,
                    "ellipticity": ellipticity,
                    "clumpiness": clumpiness,
                    "arm_start_radius": arm_start_radius,
                    "flocculence": flocculence,
                    "grid_side": side,
                    "sampler": sampler,
                }),
            )
        }
        SpatialModelSpec::Uniform => {
            if dx != 0.0 || dy != 0.0 {
                ctx.warn("OFFSET_IGNORED", "Offsets do not apply to a uniform distribution.");
            }
            let pos = if n > 0 { spatial::sample_uniform(n, (g.width, g.height), coords, draws.unwrap()) } else { Positions::default() };
            (pos, Some(SmoothProfile::Constant), Some(Model::Constant { amplitude: 1.0 }), json!({ "kind": "uniform" }))
        }
        SpatialModelSpec::Grid { grid, sampler } => {
            let (loaded, _, _) = checked_grid(ctx, &grid.artifact_id, "/spatial_model/grid/artifact_id", Some(*sampler), Some(n), ctx.exec.max_memory_bytes)?;
            let wg = read_grid(&loaded)?;
            let gmeta = loaded.manifest.metadata;
            let pos = if n > 0 {
                spatial::sample_grid(&wg, *sampler, n, (g.width, g.height), (dx, dy), coords, req_outside, draws.unwrap())?
            } else {
                Positions::default()
            };
            (
                pos,
                Some(SmoothProfile::Grid { grid_artifact_id: grid.artifact_id.clone(), offset_pixels: [dx, dy] }),
                Some(Model::Constant { amplitude: 1.0 }),
                json!({ "kind": "grid", "grid_artifact_id": grid.artifact_id, "sampler": sampler, "grid": gmeta }),
            )
        }
        SpatialModelSpec::Positions { positions } => {
            let (pos, pg) = load_positions(ctx, &positions.artifact_id, "/spatial_model/positions/artifact_id")?;
            if pos.generated as usize != n || pos.x.len() != n {
                return Err(Error::new(
                    ErrorCode::ShapeMismatch,
                    format!("Positions artifact has {} retained of {} generated; the population has {n} stars.", pos.x.len(), pos.generated),
                )
                .at("/spatial_model/positions"));
            }
            if pg.width != g.width || pg.height != g.height || pg.coordinates != g.coordinates {
                return Err(Error::new(ErrorCode::ShapeMismatch, "Positions were sampled for a different geometry.").at("/spatial_model/positions"));
            }
            (pos, None, None, json!({ "kind": "positions", "positions_artifact_id": positions.artifact_id }))
        }
    };
    Ok(out)
}

fn population_source(ctx: &Ctx, p: &Population, pop_id: &str, model: &SpatialModelSpec, req: &BuildRequest) -> Result<SourceData> {
    let g = &req.geometry;
    let n = p.num_stars();
    let d0 = p.components[0].distance_pc;
    let single = p.components.iter().all(|c| (c.distance_pc - d0).abs() <= 1e-9 * d0);
    let seed = if n > 0 { ctx.seed()? } else { artpop_core::rng::Seed(0) };
    let draws = if n > 0 { Some(spatial::Draws { seed, stage: "source.position", keys: &[] }) } else { None };
    let dust_loaded = req.dust.as_ref().map(|d| crate::ops::dust::resolve(ctx, d, &p.filters, g, seed)).transpose()?;
    let dust = dust_loaded.as_ref().map(|(r, _)| r.clone());
    let (positions, profile, shape, model_meta) =
        sample_spatial(ctx, model, n, g, (req.offset_pixels[0], req.offset_pixels[1]), req.outside, if single { Some(d0) } else { None }, draws)?;
    let (generated, outside) = (positions.generated, positions.outside_count());
    if outside > 0 {
        ctx.warn("STARS_OUTSIDE_FRAME", format!("{} of {} stars fall outside the frame (policy {:?}).", outside, generated, req.outside));
    }
    // Retained stars in population order (identity when nothing was dropped).
    let idx: Vec<usize> = match &positions.index {
        Some(v) => v.iter().map(|i| *i as usize).collect(),
        None => (0..positions.len()).collect(),
    };
    // Apparent magnitude of each placed star, bands in parallel.
    let mags: Vec<Vec<f64>> = {
        use rayon::prelude::*;
        (0..p.filters.len())
            .into_par_iter()
            .map(|b| {
                let offsets: Vec<f64> = (0..p.components.len()).map(|c| p.apparent_offset(c as u32, b)).collect();
                let (col, comp) = (&p.catalog.abs_mags[b], &p.catalog.component);
                let mut out = artpop_core::mem::zeroed_f64(idx.len());
                out.par_chunks_mut(artpop_core::mem::PAR_CHUNK).zip(idx.par_chunks(artpop_core::mem::PAR_CHUNK)).for_each(|(o, ix)| {
                    for (v, i) in o.iter_mut().zip(ix) {
                        *v = col[*i] + offsets[comp[*i] as usize];
                    }
                });
                out
            })
            .collect()
    };
    let mut mags = mags;
    if let Some((r, m)) = dust_loaded {
        let ld = crate::ops::dust::LoadedDust::from_map(&r, m, &p.filters)?;
        ld.add_extinction(g.coordinates, &positions.x, &positions.y, |j| idx[j] as u64, &mut mags);
    }
    let labels = match req.label_type.as_deref() {
        None => None,
        Some("phases") => {
            let eep = p.catalog.eep.as_ref().ok_or_else(|| Error::new(ErrorCode::DataMissing, "Phase labels need EEP values.").at("/label_type"))?;
            let cats: Vec<String> = pop::PHASE_LABELS.iter().map(|s| s.to_string()).collect();
            Some((
                Labels::Categorical { name: "phase".into(), categories: cats.clone() },
                idx.iter().map(|i| cats.iter().position(|c| c == pop::phase_label(eep[*i])).map_or(f64::NAN, |k| k as f64)).collect(),
            ))
        }
        Some(name) => {
            let col = crate::ops::population::population_numeric(p, name, crate::ops::population::MagFrame::Apparent, "/label_type")?;
            Some((Labels::Numeric { name: name.into() }, idx.iter().map(|i| col[*i]).collect()))
        }
    };
    let mut smooth = Vec::new();
    if req.smooth_light {
        for c in &p.components {
            if c.unresolved.is_empty() {
                continue;
            }
            match (&profile, &shape) {
                (Some(pr), Some(sh)) => {
                    let mags: IndexMap<String, Option<f64>> = p.filters.iter().enumerate().map(|(b, f)| (f.clone(), p.unresolved_apparent_mag(c.id, b))).collect();
                    smooth.push(SmoothComponent { integrate_pixels: false, component_id: c.id, label: c.label.clone(), profile: pr.clone(), shape: sh.clone(), apparent_mag: mags, dust: dust.clone() });
                }
                _ => ctx.warn("SMOOTH_LIGHT_SKIPPED", format!("Component {} has unresolved light but the {} model has no analytic smooth profile; render it with image.smooth or use sersic/plummer/uniform.", c.id, model_meta["kind"])),
            }
        }
    }
    let component = idx.iter().map(|i| p.catalog.component[*i]).collect();
    let Positions { x, y, inside, index, .. } = positions;
    // An empty star_index means identity (it is implied, never stored).
    let star_index = index.unwrap_or_default();
    Ok(SourceData {
        geometry: g.clone(),
        bands: p.filters.clone(),
        magnitude_system: p.magnitude_system.clone(),
        x,
        y,
        inside,
        mags,
        component,
        star_index,
        labels,
        smooth,
        components: p.components.iter().map(|c| json!({ "id": c.id, "label": c.label, "distance_pc": c.distance_pc })).collect(),
        provenance: json!({ "kind": "population", "population_artifact_id": pop_id, "spatial_model": model_meta, "offset_pixels": req.offset_pixels, "outside_policy": req.outside, "generated": generated, "outside": outside }),
    })
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComposeRequest {
    pub sources: Vec<ArtifactInput>,
    /// Keep every source's smooth components (default true); false keeps stars only (ArtPop `Source.__add__`).
    #[serde(default = "yes")]
    pub retain_smooth: bool,
}

pub fn compose(ctx: &Ctx, req: ComposeRequest) -> Result<OpOutput> {
    use rayon::prelude::*;
    if req.sources.len() < 2 {
        return Err(Error::invalid("/sources", "Composition needs at least two sources."));
    }
    // 1. Validate manifests in parallel first so geometry/system mismatches fail
    //    instantly and only common bands are materialized (skipping discarded child labels).
    struct MetaInfo {
        geometry: Geometry,
        bands: Vec<String>,
        magnitude_system: String,
        has_stored_star_index: bool,
    }
    let store = ctx.store();
    let max_grid_pixels = ctx.exec.max_grid_pixels;
    let metas: Vec<MetaInfo> = req
        .sources
        .par_iter()
        .enumerate()
        .map(|(i, s)| -> Result<MetaInfo> {
            let l = store.load(&s.artifact_id, &format!("/sources/{i}/artifact_id"), &["source"])?;
            Ok(MetaInfo {
                geometry: l.meta("geometry")?,
                bands: l.meta("bands")?,
                magnitude_system: l.meta("magnitude_system")?,
                has_stored_star_index: l.has("star_index"),
            })
        })
        .collect::<Result<_>>()?;
    let g0 = &metas[0].geometry;
    for (i, m) in metas.iter().enumerate().skip(1) {
        let g = &m.geometry;
        if g.width != g0.width || g.height != g0.height || g.coordinates != g0.coordinates || g.pixel_scale_arcsec != g0.pixel_scale_arcsec {
            return Err(
                Error::new(ErrorCode::ShapeMismatch, "Sources must share width, height, pixel scale, and coordinate convention.").at(&format!("/sources/{i}"))
            );
        }
        if m.magnitude_system != metas[0].magnitude_system {
            return Err(Error::new(ErrorCode::ModelAlignment, "Sources must share a magnitude system.").at(&format!("/sources/{i}")));
        }
    }
    // Preserve the first source's spelling and order. Use the same alias
    // resolution as observe.* for both point columns and smooth magnitudes.
    let mut bands = metas[0].bands.clone();
    for (i, m) in metas.iter().enumerate().skip(1) {
        let previous = bands.clone();
        bands.retain(|b| artpop_core::filters::find_band(&m.bands, b).is_some());
        if bands.is_empty() {
            return Err(Error::new(ErrorCode::ModelAlignment, format!("Source {i} has bands {:?}, none shared with {previous:?}.", m.bands))
                .at(&format!("/sources/{i}"))
                .with_details(json!({"common_before": previous, "source_bands": m.bands})));
        }
    }
    if metas.iter().any(|m| m.bands.len() != bands.len()) {
        ctx.warn("BANDS_INTERSECTED", format!("Only bands common to every source were kept: {bands:?}."));
    }
    // 2. Load/materialize every source in parallel (only common bands, no child labels;
    //    only load `star_index` for children that actually stored a non-identity index).
    let srcs: Vec<SourceData> = req
        .sources
        .par_iter()
        .enumerate()
        .map(|(i, s)| {
            let load_spec = SourceLoad { bands: Some(bands.clone()), component: true, star_index: metas[i].has_stored_star_index, labels: false };
            load_source_from_store(store, &s.artifact_id, &format!("/sources/{i}/artifact_id"), &load_spec, max_grid_pixels)
        })
        .collect::<Result<_>>()?;

    // 3. Validate all column lengths upfront (soundness guard before parallel copy),
    //    pre-compute disjoint star offsets & component bases, pre-allocate exact output buffers
    //    once, and copy star arrays in parallel (preserving per-child `star_index` semantics).
    let band_indices: Vec<Vec<usize>> = srcs.iter().map(|s| bands.iter().map(|b| s.band_index(b)).collect::<Result<Vec<_>>>()).collect::<Result<_>>()?;
    let mut star_offsets = Vec::with_capacity(srcs.len());
    let mut comp_bases = Vec::with_capacity(srcs.len());
    let mut total_stars = 0usize;
    let mut comp_base = 0u32;
    let mut any_outside = false;
    for (si, s) in srcs.iter().enumerate() {
        let len = s.len();
        if s.y.len() != len
            || s.inside.len() != len
            || s.component.len() != len
            || (metas[si].has_stored_star_index && s.star_index.len() != len)
            || band_indices[si].iter().any(|&bi| s.mags[bi].len() != len)
        {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Source {si} columns have inconsistent lengths.")));
        }
        star_offsets.push(total_stars);
        comp_bases.push(comp_base);
        total_stars += len;
        comp_base += s.components.len().max(1) as u32;
        if s.inside.iter().any(|v| !*v) {
            any_outside = true;
        }
    }

    let mut x = artpop_core::mem::zeroed_f64(total_stars);
    let mut y = artpop_core::mem::zeroed_f64(total_stars);
    let mut inside = vec![true; total_stars];
    let mut mags: Vec<Vec<f64>> = (0..bands.len()).map(|_| artpop_core::mem::zeroed_f64(total_stars)).collect();
    let mut component = vec![0u32; total_stars];
    let mut star_index = vec![0u64; total_stars];
    let mut label_vals = artpop_core::mem::zeroed_f64(total_stars);

    if total_stars > 0 {
        // SAFETY: all column lengths were verified above, and each source `si` writes strictly
        // to its disjoint slice `[star_offsets[si]..star_offsets[si] + len]`.
        struct SendPtr<T>(*mut T);
        unsafe impl<T> Sync for SendPtr<T> {}
        unsafe impl<T> Send for SendPtr<T> {}
        impl<T> SendPtr<T> {
            #[inline]
            fn ptr(&self) -> *mut T {
                self.0
            }
        }

        let x_ptr = SendPtr(x.as_mut_ptr());
        let y_ptr = SendPtr(y.as_mut_ptr());
        let ins_ptr = SendPtr(inside.as_mut_ptr());
        let comp_ptr = SendPtr(component.as_mut_ptr());
        let si_ptr = SendPtr(star_index.as_mut_ptr());
        let lab_ptr = SendPtr(label_vals.as_mut_ptr());
        let mag_ptrs: Vec<SendPtr<f64>> = mags.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();

        srcs.par_iter().enumerate().for_each(|(si, s)| {
            let len = s.len();
            if len == 0 {
                return;
            }
            let off = star_offsets[si];
            let cb = comp_bases[si];
            unsafe {
                std::ptr::copy_nonoverlapping(s.x.as_ptr(), x_ptr.ptr().add(off), len);
                std::ptr::copy_nonoverlapping(s.y.as_ptr(), y_ptr.ptr().add(off), len);
                if any_outside {
                    std::ptr::copy_nonoverlapping(s.inside.as_ptr(), ins_ptr.ptr().add(off), len);
                }
                let cdst = std::slice::from_raw_parts_mut(comp_ptr.ptr().add(off), len);
                for (d, &c) in cdst.iter_mut().zip(&s.component) {
                    *d = c + cb;
                }
                let sdst = std::slice::from_raw_parts_mut(si_ptr.ptr().add(off), len);
                if metas[si].has_stored_star_index {
                    std::ptr::copy_nonoverlapping(s.star_index.as_ptr(), sdst.as_mut_ptr(), len);
                } else {
                    for (r, d) in sdst.iter_mut().enumerate() {
                        *d = r as u64;
                    }
                }
                let ldst = std::slice::from_raw_parts_mut(lab_ptr.ptr().add(off), len);
                ldst.fill((si + 1) as f64);
                for (k, mp) in mag_ptrs.iter().enumerate() {
                    let bi = band_indices[si][k];
                    std::ptr::copy_nonoverlapping(s.mags[bi].as_ptr(), mp.ptr().add(off), len);
                }
            }
        });
    }

    let mut components = Vec::new();
    let mut smooth = Vec::new();
    for (si, s) in srcs.iter().enumerate() {
        let cb = comp_bases[si];
        for c in &s.components {
            let mut c = c.clone();
            c["id"] = json!(c["id"].as_u64().unwrap_or(0) as u32 + cb);
            c["source"] = json!(req.sources[si].artifact_id);
            components.push(c);
        }
        if req.retain_smooth {
            for sc in &s.smooth {
                let mut sc = sc.clone();
                sc.component_id += cb;
                sc.apparent_mag =
                    bands.iter().zip(&band_indices[si]).map(|(name, &idx)| (name.clone(), sc.apparent_mag.get(&s.bands[idx]).copied().flatten())).collect();
                smooth.push(sc);
            }
        } else if !s.smooth.is_empty() {
            ctx.warn("SMOOTH_DROPPED", format!("Source {si} smooth components were dropped (retain_smooth = false)."));
        }
    }

    let out = SourceData {
        geometry: g0.clone(),
        bands,
        magnitude_system: metas[0].magnitude_system.clone(),
        x,
        y,
        inside,
        mags,
        component,
        star_index,
        labels: Some((Labels::Numeric { name: "source".into() }, label_vals)),
        smooth,
        components,
        provenance: json!({ "kind": "scene", "sources": req.sources.iter().map(|s| &s.artifact_id).collect::<Vec<_>>(), "retain_smooth": req.retain_smooth }),
    };
    let mut res = source_summary(&out);
    let r = put_source(ctx, out, req.sources.iter().map(|s| s.artifact_id.clone()).collect())?;
    res["source_artifact_id"] = json!(r.artifact_id);
    Ok(OpOutput::new(res).with(r))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectRequest {
    pub artifact_id: String,
    #[serde(default)]
    pub fields: Vec<String>,
}

pub fn inspect(ctx: &Ctx, req: InspectRequest) -> Result<OpOutput> {
    // Metadata-only inspection: never reads star columns from disk.
    let l = ctx.store().load(&req.artifact_id, "/artifact_id", &["source"])?;
    let num_stars: usize = l.meta("num_stars")?;
    let inside: usize = l.meta("inside")?;
    let smooth: Vec<SmoothComponent> = l.meta("smooth_components")?;
    let summary = json!({
        "geometry": l.manifest.metadata.get("geometry").cloned().unwrap_or(Value::Null),
        "bands": l.manifest.metadata.get("bands").cloned().unwrap_or(Value::Null),
        "magnitude_system": l.manifest.metadata.get("magnitude_system").cloned().unwrap_or(Value::Null),
        "num_stars": num_stars,
        "inside": inside,
        "outside_retained": num_stars.saturating_sub(inside),
        "labels": l.manifest.metadata.get("labels").cloned().unwrap_or(Value::Null),
        "smooth_components": smooth.iter().map(|c| json!({ "component_id": c.component_id, "label": c.label, "profile": c.profile, "apparent_mag": c.apparent_mag })).collect::<Vec<_>>(),
        "components": l.manifest.metadata.get("components").cloned().unwrap_or(Value::Null),
        "provenance": l.manifest.metadata.get("provenance").cloned().unwrap_or(Value::Null),
    });
    Ok(OpOutput::new(crate::ops::pick(summary, &req.fields, "/fields")?))
}

/// Discrete-star mask for a source selection (None = all stars).
pub fn source_mask(ctx: &Ctx, s: &SourceData, sel: &Selection, pointer: &str) -> Result<Option<Vec<bool>>> {
    let n = s.len();
    Ok(match sel {
        Selection::All => None,
        Selection::Components { ids } => Some(s.component.iter().map(|c| ids.contains(c)).collect()),
        Selection::Labels { values } => {
            let (lab, v) = s.labels.as_ref().ok_or_else(|| Error::new(ErrorCode::DataMissing, "This source has no labels.").at(pointer))?;
            Some(v.iter().map(|x| values.contains(&label_json(lab, *x))).collect())
        }
        Selection::Phases { phases } => {
            let (lab, v) = s
                .labels
                .as_ref()
                .ok_or_else(|| Error::new(ErrorCode::DataMissing, "Phase selection needs a source built with label_type = phases.").at(pointer))?;
            if !matches!(lab, Labels::Categorical { name, .. } if name == "phase") {
                return Err(Error::new(ErrorCode::DataMissing, "Phase selection needs a source built with label_type = phases.").at(pointer));
            }
            // Aggregate phases map to their component labels.
            let expand = |p: &str| -> Vec<&'static str> {
                match p {
                    "giants" => vec!["RGB", "CHeB", "EAGB", "TPAGB"],
                    "AGB" => vec!["EAGB", "TPAGB"],
                    "all" => pop::PHASE_LABELS.to_vec(),
                    other => pop::PHASE_LABELS.iter().copied().filter(|x| *x == other).collect(),
                }
            };
            let wanted: Vec<&str> = phases.iter().flat_map(|p| expand(p)).collect();
            Some(v.iter().map(|x| matches!(label_json(lab, *x), Value::String(ref sv) if wanted.contains(&sv.as_str()))).collect())
        }
        Selection::Rows { start, stop, step } => {
            if *step == 0 {
                return Err(Error::invalid(pointer, "Row step must be positive."));
            }
            let mut m = vec![false; n];
            for i in (*start..stop.unwrap_or(n).min(n)).step_by(*step) {
                m[i] = true;
            }
            Some(m)
        }
        Selection::Mask { artifact_id } => {
            let l = ctx.store().load(artifact_id, pointer, &["mask"])?;
            let m = l.bools("mask")?;
            if m.len() != n {
                return Err(Error::new(ErrorCode::ShapeMismatch, "Mask length differs from the number of source stars.").at(pointer));
            }
            Some(m)
        }
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QueryOutput {
    #[default]
    Rows,
    Mask,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryRequest {
    pub artifact_id: String,
    /// x_pixel, y_pixel, inside, component, star_index, label, or band names.
    #[serde(default)]
    pub columns: Vec<String>,
    #[serde(default)]
    pub selection: Selection,
    #[serde(default)]
    pub output: QueryOutput,
    #[serde(default)]
    pub page: Page,
}

pub fn query(ctx: &Ctx, req: QueryRequest) -> Result<OpOutput> {
    let s = load_source(ctx, &req.artifact_id, "/artifact_id")?;
    let mask = source_mask(ctx, &s, &req.selection, "/selection")?;
    if req.output == QueryOutput::Mask {
        let m = mask.unwrap_or_else(|| vec![true; s.len()]);
        let count = m.iter().filter(|v| **v).count();
        let r = ctx.put(
            "mask",
            json!({ "target": req.artifact_id, "target_kind": "source", "selection": req.selection, "selected": count, "length": m.len() }),
            vec![Member::bools("mask", &m)],
            vec![req.artifact_id.clone()],
        )?;
        return Ok(OpOutput::new(json!({ "mask_artifact_id": r.artifact_id, "selected": count, "total": m.len() })).with(r));
    }
    let mut cols = req.columns.clone();
    if cols.is_empty() {
        cols = vec!["x_pixel".into(), "y_pixel".into(), "inside".into()];
        cols.extend(s.bands.iter().cloned());
    }
    let (start, limit) = req.page.resolve(ctx.config().limits.max_page_rows)?;
    let idx: Vec<usize> = (0..s.len()).filter(|i| mask.as_ref().is_none_or(|m| m[*i])).collect();
    let end = (start + limit).min(idx.len());
    let mut rows = Vec::new();
    for &r in &idx[start.min(end)..end] {
        let mut row = Vec::new();
        for (ci, c) in cols.iter().enumerate() {
            row.push(match c.as_str() {
                "x_pixel" => json!(s.x[r]),
                "y_pixel" => json!(s.y[r]),
                "inside" => json!(s.inside[r]),
                "component" => json!(s.component[r]),
                "star_index" => json!(s.star_index[r]),
                "label" => {
                    let (lab, v) =
                        s.labels.as_ref().ok_or_else(|| Error::new(ErrorCode::DataMissing, "This source has no labels.").at(&format!("/columns/{ci}")))?;
                    label_json(lab, v[r])
                }
                band => artpop_core::error::finite_or_null(s.mags[s.band_index(band).map_err(|e| e.at(&format!("/columns/{ci}")))?][r]),
            });
        }
        rows.push(row);
    }
    Ok(OpOutput::new(
        json!({ "columns": cols, "rows": rows, "selected": idx.len(), "start": start, "next_cursor": if end < idx.len() { json!(format!("row:{end}")) } else { Value::Null } }),
    ))
}

/// Surface brightness (mag/arcsec^2) and per-pixel flux amplitude at `zpt`
/// of a smooth component with total magnitude `m_tot` (ArtPop
/// `mag_to_image_amplitude`; Sérsic f_n evaluated in log space).
pub fn smooth_amplitude(profile: &SmoothProfile, m_tot: f64, zpt: f64, ps: f64, frame_pixels: f64) -> Result<(f64, f64)> {
    let flux = 10f64.powf(0.4 * (zpt - m_tot));
    Ok(match profile {
        SmoothProfile::Sersic { r_eff_arcsec, n, ellip, .. } => {
            let bn = artpop_core::special::sersic_bn(*n)?;
            let log10_fn = (artpop_core::special::ln_gamma(2.0 * n) + n.ln() + bn - 2.0 * n * bn.ln()) / std::f64::consts::LN_10;
            let r_circ = r_eff_arcsec * (1.0 - ellip).sqrt();
            let area = std::f64::consts::PI * r_circ * r_circ;
            let mu_e = m_tot + 2.5 * (2.0 * area).log10() + 2.5 * log10_fn;
            (mu_e, 10f64.powf(0.4 * (zpt - mu_e)) * ps * ps)
        }
        SmoothProfile::Plummer { scale_radius_arcsec } => {
            let area = std::f64::consts::PI * scale_radius_arcsec * scale_radius_arcsec;
            (zpt - 2.5 * (flux / area).log10(), flux / area * ps * ps)
        }
        SmoothProfile::King { core_radius_arcsec, tidal_radius_arcsec, ellip, .. } => {
            let area = spatial::king_effective_area(*core_radius_arcsec, *tidal_radius_arcsec, *ellip);
            (zpt - 2.5 * (flux / area).log10(), flux / area * ps * ps)
        }
        SmoothProfile::Disk { scale_radius_arcsec, .. } => {
            let area = 2.0 * std::f64::consts::PI * scale_radius_arcsec * scale_radius_arcsec;
            (zpt - 2.5 * (flux / area).log10(), flux / area * ps * ps)
        }
        SmoothProfile::Spiral { total_weight, .. } => {
            let amp = flux / total_weight.max(1e-30);
            (zpt - 2.5 * (amp / (ps * ps)).log10(), amp)
        }
        SmoothProfile::Constant | SmoothProfile::Grid { .. } => {
            let amp = flux / frame_pixels;
            (zpt - 2.5 * (amp / (ps * ps)).log10(), amp)
        }
    })
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmplitudeRequest {
    /// Source whose smooth component to use (with `component_id`)...
    #[serde(default)]
    pub source: Option<ArtifactInput>,
    #[serde(default)]
    pub component_id: Option<u32>,
    /// Alternatively supply a surface brightness profile with explicit units.
    #[serde(default)]
    pub profile: Option<SmoothProfile>,
    /// Total magnitude of the smooth component (default: the component's unresolved magnitude in `band`).
    #[serde(default)]
    pub total_mag: Option<f64>,
    #[serde(default)]
    pub band: Option<String>,
    #[serde(default = "zpt27")]
    pub zpt: f64,
    #[serde(default)]
    pub pixel_scale_arcsec: Option<f64>,
    /// Frame size in pixels for constant profiles.
    #[serde(default)]
    pub frame_pixels: Option<f64>,
}

fn zpt27() -> f64 {
    27.0
}

pub fn amplitude(ctx: &Ctx, req: AmplitudeRequest) -> Result<OpOutput> {
    let (profile, m_tot, ps, frame) = match (&req.source, &req.profile) {
        (Some(src), None) => {
            let s = load_source(ctx, &src.artifact_id, "/source/artifact_id")?;
            let cid = req.component_id.unwrap_or(0);
            let c = s
                .smooth
                .iter()
                .find(|c| c.component_id == cid)
                .ok_or_else(|| Error::invalid("/component_id", format!("Source has no smooth component {cid}.")))?;
            let m = match req.total_mag {
                Some(m) => m,
                None => {
                    let band = req.band.as_ref().ok_or_else(|| Error::invalid("/band", "Give band or total_mag."))?;
                    c.apparent_mag
                        .get(band)
                        .copied()
                        .flatten()
                        .ok_or_else(|| Error::unknown_filter("/band", band, &c.apparent_mag.keys().cloned().collect::<Vec<_>>()))?
                }
            };
            (c.profile.clone(), m, s.geometry.pixel_scale("/source")?, (s.geometry.width * s.geometry.height) as f64)
        }
        (None, Some(p)) => {
            let prof = p.clone();
            let m = req.total_mag.ok_or_else(|| Error::invalid("/total_mag", "total_mag is required with an explicit profile."))?;
            let ps = req.pixel_scale_arcsec.ok_or_else(|| Error::invalid("/pixel_scale_arcsec", "pixel_scale_arcsec is required with an explicit profile."))?;
            (prof, m, ps, req.frame_pixels.unwrap_or(f64::NAN))
        }
        _ => return Err(Error::invalid("/source", "Give exactly one of source or profile.")),
    };
    let (sb, amp) = smooth_amplitude(&profile, m_tot, req.zpt, ps, frame)?;
    let (sb_name, param) = match profile {
        SmoothProfile::Sersic { .. } => ("mu_e", "amplitude at r_eff"),
        SmoothProfile::Plummer { .. } | SmoothProfile::King { .. } => ("mu_0", "central amplitude"),
        SmoothProfile::Disk { .. } => ("mu_0_faceon", "face-on central surface brightness amplitude"),
        SmoothProfile::Constant => ("mu", "constant amplitude"),
        SmoothProfile::Spiral { .. } => ("mu_0", "unit-normalized spiral disk amplitude"),
        SmoothProfile::Grid { .. } => ("mu_mean", "mean amplitude across grid"),
    };
    Ok(OpOutput::new(
        json!({ "profile": profile, "total_mag": m_tot, "zpt": req.zpt, "surface_brightness_name": sb_name, "surface_brightness_mag_arcsec2": sb, "amplitude_flux_per_pixel": amp, "amplitude_parameter": param }),
    ))
}
