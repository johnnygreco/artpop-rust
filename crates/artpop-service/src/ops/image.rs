//! Image construction and manipulation: histograms, smooth light,
//! convolution, embedding, arithmetic, previews, and plots.

use crate::codec::{
    SmoothProfile, SourceData, SourceLoad, image_member, image_member_owned, load_isochrone, load_population, load_source, load_source_with, read_image,
};
use crate::ops::dust::Backend;
use crate::ops::population::{MagFrame, population_mask, population_numeric};
use crate::ops::source::{smooth_amplitude, source_mask};
use crate::store::Member;
use crate::types::{ArtifactInput, CatalogInput, Geometry, Selection};
use crate::{Ctx, OpOutput};
use artpop_core::convolve::{self, Boundary, Method};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::image::{DepositStats, Image, InvalidPolicy, deposit};
use artpop_core::imager::Instrument;
use artpop_core::spatial::Coordinates;
use artpop_io::preview::{Colormap, DisplayOptions, Origin, Series, Stretch};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// An image-like artifact plane.
/// Accepts either a bare `"sha256:..."` ID string (default plane) or `{"artifact_id": "sha256:...", "plane": "..."}`.
#[derive(Debug, Clone, Serialize)]
pub struct ImageRef {
    pub artifact_id: String,
    /// Observation plane (default `image`); ignored for image/psf/grid artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane: Option<String>,
}

impl<'de> Deserialize<'de> for ImageRef {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Obj {
            artifact_id: String,
            #[serde(default)]
            plane: Option<String>,
        }
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = ImageRef;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a `sha256:...` artifact ID string or `{\"artifact_id\": \"sha256:...\", \"plane\": \"image\"}` object")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(ImageRef { artifact_id: v.to_owned(), plane: None })
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(ImageRef { artifact_id: v, plane: None })
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> std::result::Result<Self::Value, A::Error> {
                let Obj { artifact_id, plane } = Obj::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(ImageRef { artifact_id, plane })
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

impl JsonSchema for ImageRef {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "ImageRef".into()
    }

    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "description": "Image or observation plane reference: bare `sha256:...` ID string or `{\"artifact_id\": \"sha256:...\", \"plane\": \"image\"}`.",
            "anyOf": [
                { "type": "string" },
                {
                    "type": "object",
                    "required": ["artifact_id"],
                    "additionalProperties": false,
                    "properties": {
                        "artifact_id": { "type": "string" },
                        "plane": { "type": ["string", "null"], "default": null }
                    }
                }
            ]
        })
    }
}

pub struct LoadedImage {
    pub image: Image,
    pub meta: Value,
    pub kind: String,
    pub unit: Option<String>,
}

pub fn load_image_ref(ctx: &Ctx, r: &ImageRef, pointer: &str) -> Result<LoadedImage> {
    let l = ctx.store().load(&r.artifact_id, &format!("{pointer}/artifact_id"), &["image", "observation", "psf", "spatial_grid"])?;
    let member = match l.manifest.kind.as_str() {
        "observation" => r.plane.clone().unwrap_or_else(|| "image".into()),
        "psf" => "kernel".into(),
        "spatial_grid" => "weights".into(),
        _ => "image".into(),
    };
    if !l.has(&member) {
        return Err(Error::invalid(&format!("{pointer}/plane"), format!("Artifact has no plane '{member}'."))
            .with_details(json!({ "available": l.manifest.members.iter().map(|m| &m.name).collect::<Vec<_>>() })));
    }
    let unit = l.info(&member)?.unit.clone();
    Ok(LoadedImage { image: read_image(&l, &member)?, meta: l.manifest.metadata.clone(), kind: l.manifest.kind.clone(), unit })
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Default)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightSpec {
    /// Count map (each star adds 1).
    #[default]
    Unit,
    /// A numeric catalog column.
    Column { column: String },
    /// Flux `10^(0.4 (zpt - mag))` from a band.
    MagnitudeFlux {
        band: String,
        #[serde(default = "zpt27")]
        zpt: f64,
    },
}

fn zpt27() -> f64 {
    27.0
}
fn err_invalid() -> InvalidPolicy {
    InvalidPolicy::Error
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistogramRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<CatalogInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ArtifactInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub positions: Option<ArtifactInput>,
    /// Required for catalogs; defaults to the source/positions geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<Geometry>,
    #[serde(default)]
    pub weights: WeightSpec,
    /// Bin convention (default: the geometry's coordinate convention).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<Coordinates>,
    #[serde(default)]
    pub selection: Selection,
    #[serde(default = "err_invalid")]
    pub invalid: InvalidPolicy,
}

/// x, y, weights, selection mask, geometry, unit, input artifact IDs.
type HistogramInputs = (Vec<f64>, Vec<f64>, Option<Vec<f64>>, Option<Vec<bool>>, Geometry, String, Vec<String>);

fn stats_json(st: &DepositStats) -> Value {
    serde_json::to_value(st).unwrap()
}

pub fn histogram(ctx: &Ctx, req: HistogramRequest) -> Result<OpOutput> {
    let given = [req.catalog.is_some(), req.source.is_some(), req.positions.is_some()].iter().filter(|b| **b).count();
    if given != 1 {
        return Err(Error::invalid("", "Give exactly one of catalog, source, or positions."));
    }
    // Streaming fast path for recipe-backed `positions` (e.g. 10M uniform positions).
    if let Some(p) = &req.positions {
        let l = ctx.store().load(&p.artifact_id, "/positions/artifact_id", &["positions"])?;
        if let Some((recipe, g, grid)) = crate::recipe::try_load_positions_recipe(&l)? {
            if !matches!(req.weights, WeightSpec::Unit) {
                return Err(Error::invalid("/weights", "Positions carry no magnitudes; use unit weights."));
            }
            let geometry = req.geometry.clone().unwrap_or(g.clone());
            geometry.validate("/geometry", ctx.config().limits.max_image_pixels)?;
            let conv = req.convention.unwrap_or(geometry.coordinates);
            let prep = recipe.prepare(grid.as_ref(), ctx.exec.max_grid_pixels)?;
            let (img, st, excluded) = recipe.deposit_unit(&prep, &g, conv, geometry.width, geometry.height, req.invalid)?;
            let mut diagnostics = stats_json(&st);
            diagnostics["excluded_by_mask"] = json!(excluded);
            let sum = img.sum();
            let meta = json!({ "width": geometry.width, "height": geometry.height, "unit": "count", "convention": conv, "geometry": geometry, "diagnostics": diagnostics, "sum": sum });
            let r = ctx.put("image", meta, vec![image_member_owned("image", img, "count")], vec![p.artifact_id.clone()])?;
            return Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "width": geometry.width, "height": geometry.height, "unit": "count", "convention": conv, "diagnostics": diagnostics, "sum": sum })).with(r));
        }
    }
    // Streaming fast path for recipe-backed `source` with Selection::All.
    if let Some(src) = &req.source
        && req.selection.is_all()
    {
        let l = ctx.store().load(&src.artifact_id, "/source/artifact_id", &["source"])?;
        if let Some(rs) = crate::recipe::RecipeSource::try_load(ctx.store(), &l)? {
            let (band_idx, weight_scale, unit) = match &req.weights {
                WeightSpec::Unit => (None, None, "count".to_string()),
                WeightSpec::MagnitudeFlux { band, zpt } => {
                    (Some(rs.band_index(band, "/weights/band")?), Some(10f64.powf(0.4 * zpt)), format!("flux (zpt={zpt})"))
                }
                WeightSpec::Column { .. } => return Err(Error::invalid("/weights", "Column weights apply to catalogs; use magnitude_flux for sources.")),
            };
            let geometry = req.geometry.clone().unwrap_or_else(|| rs.geometry.clone());
            geometry.validate("/geometry", ctx.config().limits.max_image_pixels)?;
            let conv = req.convention.unwrap_or(geometry.coordinates);
            let (img, st, excluded) = rs.deposit_streaming(
                band_idx,
                weight_scale,
                conv,
                geometry.width,
                geometry.height,
                None,
                ctx.exec.max_grid_pixels,
                req.invalid,
                Default::default(),
            )?;
            let mut diagnostics = stats_json(&st);
            diagnostics["excluded_by_mask"] = json!(excluded);
            let sum = img.sum();
            let meta = json!({ "width": geometry.width, "height": geometry.height, "unit": unit, "convention": conv, "geometry": geometry, "diagnostics": diagnostics, "sum": sum });
            let r = ctx.put("image", meta, vec![image_member_owned("image", img, &unit)], vec![src.artifact_id.clone()])?;
            return Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "width": geometry.width, "height": geometry.height, "unit": unit, "convention": conv, "diagnostics": diagnostics, "sum": sum })).with(r));
        }
    }
    let (xs, ys, weights, mask, geometry, unit, inputs): HistogramInputs;
    if let Some(cat) = &req.catalog {
        let g = req.geometry.clone().ok_or_else(|| Error::invalid("/geometry", "A catalog histogram needs geometry."))?;
        let text = ctx.read_text(&cat.path, "/catalog/path")?;
        let t = artpop_io::csv::parse(&text, crate::types::delimiter(&cat.delimiter, "/catalog/delimiter")?).map_err(|e| e.under("/catalog"))?;
        xs = t.require(&cat.x_pixel_column, "/catalog/x_pixel_column")?.to_vec();
        ys = t.require(&cat.y_pixel_column, "/catalog/y_pixel_column")?.to_vec();
        let (w, u) = match &req.weights {
            WeightSpec::Unit => (None, "count".to_string()),
            WeightSpec::Column { column } => (Some(t.require(column, "/weights/column")?.to_vec()), column.clone()),
            WeightSpec::MagnitudeFlux { band, zpt } => {
                let col = cat
                    .magnitude_columns
                    .get(band)
                    .ok_or_else(|| Error::unknown_filter("/weights/band", band, &cat.magnitude_columns.keys().cloned().collect::<Vec<_>>()))?;
                (Some(t.require(col, "/weights/band")?.iter().map(|m| 10f64.powf(0.4 * (zpt - m))).collect()), format!("flux (zpt={zpt})"))
            }
        };
        if !req.selection.is_all() {
            return Err(Error::invalid("/selection", "Selections apply to source inputs; filter the catalog instead."));
        }
        (weights, mask, geometry, unit, inputs) = (w, None, g, u, vec![]);
    } else if let Some(src) = &req.source {
        let mut load = SourceLoad::for_render("", &req.selection);
        load.bands = Some(match &req.weights {
            WeightSpec::MagnitudeFlux { band, .. } => vec![band.clone()],
            _ => vec![],
        });
        let s = load_source_with(ctx, &src.artifact_id, "/source/artifact_id", &load)?;
        let sel = source_mask(ctx, &s, &req.selection, "/selection")?;
        let m: Vec<bool> = (0..s.len()).map(|i| s.inside[i] && sel.as_ref().is_none_or(|v| v[i])).collect();
        let (w, u) = match &req.weights {
            WeightSpec::Unit => (None, "count".to_string()),
            WeightSpec::MagnitudeFlux { band, zpt } => {
                let col = s.band_column(band, "/weights/band")?;
                (Some(artpop_core::mem::par_map_f64(col, |m| 10f64.powf(0.4 * (zpt - m)))), format!("flux (zpt={zpt})"))
            }
            WeightSpec::Column { .. } => return Err(Error::invalid("/weights", "Column weights apply to catalogs; use magnitude_flux for sources.")),
        };
        let g = req.geometry.clone().unwrap_or(s.geometry.clone());
        let SourceData { x, y, .. } = s;
        xs = x;
        ys = y;
        (weights, mask, geometry, unit, inputs) = (w, Some(m), g, u, vec![src.artifact_id.clone()]);
    } else {
        let p = req.positions.as_ref().unwrap();
        let (pos, g) = crate::codec::load_positions(ctx, &p.artifact_id, "/positions/artifact_id")?;
        if !matches!(req.weights, WeightSpec::Unit) {
            return Err(Error::invalid("/weights", "Positions carry no magnitudes; use unit weights."));
        }
        xs = pos.x;
        ys = pos.y;
        (weights, mask, geometry, unit, inputs) = (None, Some(pos.inside), req.geometry.clone().unwrap_or(g), "count".into(), vec![p.artifact_id.clone()]);
    }
    geometry.validate("/geometry", ctx.config().limits.max_image_pixels)?;
    let conv = req.convention.unwrap_or(geometry.coordinates);
    let (img, st) = deposit(conv, geometry.width, geometry.height, &xs, &ys, weights.as_deref(), mask.as_deref(), req.invalid)?;
    drop((xs, ys, weights));
    let mut diagnostics = stats_json(&st);
    // Stars excluded before binning (outside-marked or unselected source stars).
    diagnostics["excluded_by_mask"] = json!(mask.as_ref().map_or(0, |m| m.iter().filter(|v| !**v).count()));
    let sum = img.sum();
    let meta = json!({ "width": geometry.width, "height": geometry.height, "unit": unit, "convention": conv, "geometry": geometry, "diagnostics": diagnostics, "sum": sum });
    let r = ctx.put("image", meta, vec![image_member_owned("image", img, &unit)], inputs)?;
    Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "width": geometry.width, "height": geometry.height, "unit": unit, "convention": conv, "diagnostics": diagnostics, "sum": sum })).with(r))
}

pub enum SmoothUnits<'a> {
    Flux { zpt: f64 },
    Counts { instrument: &'a Instrument, exposure_s: f64, zpt: f64 },
}

/// Backend for the smooth-light profiles of one request.
pub struct SmoothBackend {
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    requested: Backend,
    /// Why `auto` fell back to the CPU, reported once per request.
    fallback: std::sync::Mutex<Option<String>>,
    /// Rows per block and the first block whose GPU evaluation fails, for tests.
    #[cfg(all(test, feature = "gpu"))]
    fault: Option<(usize, usize)>,
}

impl SmoothBackend {
    /// The canonical f64 path.
    pub fn cpu() -> SmoothBackend {
        SmoothBackend::new(Backend::Cpu)
    }

    /// Check `requested` with [`Backend::check`] or [`Backend::preflight`] first.
    pub fn new(requested: Backend) -> SmoothBackend {
        SmoothBackend {
            requested,
            fallback: std::sync::Mutex::new(None),
            #[cfg(all(test, feature = "gpu"))]
            fault: None,
        }
    }

    /// An error for `gpu`; a note for `auto`, which continues on the CPU.
    #[cfg(feature = "gpu")]
    fn failed(&self, e: Error) -> Result<()> {
        if self.requested == Backend::Gpu {
            return Err(e);
        }
        self.fallback.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert(e.message);
        Ok(())
    }

    /// Emit the fallback warning, if any.
    pub fn warn(&self, ctx: &Ctx) {
        if let Some(m) = self.fallback.lock().unwrap_or_else(|p| p.into_inner()).take() {
            ctx.warn("GPU_UNAVAILABLE", format!("GPU smooth-light rendering failed, using the CPU: {m}"));
        }
    }
}

/// Add a source's smooth components in `band` to `image`; returns diagnostics.
pub fn render_smooth(
    backend: &SmoothBackend,
    store: &crate::store::Store,
    s: &SourceData,
    band: &str,
    components: Option<&[u32]>,
    units: &SmoothUnits,
    image: &mut Image,
) -> Result<Vec<Value>> {
    render_smooth_components(backend, store, &s.smooth, &s.geometry, band, components, units, image)
}

/// Add explicit smooth components in `band` to `image` (shared by materialized
/// and recipe-backed sources).
///
/// Evaluates every smooth component strictly inside its clipped support bounding
/// box and accumulates across parallel 64-row strips directly into `image.data`
/// (zero full-frame temporary allocations, deterministic pixel addition order
/// and deterministic `captured_in_frame` totals). A GPU backend evaluates the
/// supported profiles in blocks of rows; everything else is shared.
#[allow(clippy::too_many_arguments)]
pub fn render_smooth_components(
    backend: &SmoothBackend,
    store: &crate::store::Store,
    smooth: &[crate::codec::SmoothComponent],
    geometry: &Geometry,
    band: &str,
    components: Option<&[u32]>,
    units: &SmoothUnits,
    image: &mut Image,
) -> Result<Vec<Value>> {
    use rayon::prelude::*;
    let mut diag = Vec::new();
    if smooth.is_empty() {
        return Ok(diag);
    }
    let ps = geometry.pixel_scale("/source/geometry")?;
    let (width, height) = (image.width, image.height);
    let frame = (geometry.width * geometry.height) as f64;
    let zpt_val = match units {
        SmoothUnits::Flux { zpt } | SmoothUnits::Counts { zpt, .. } => *zpt,
    };

    enum ItemKind {
        Analytic { model: artpop_core::spatial::PreparedModel, integrate: bool },
        Grid { grid_idx: usize, scale: f64, dx_int: isize, dy_int: isize },
    }
    /// Dust dimming an item: map index, per-level transmissions and the map's integer offset in the image.
    struct ItemDust {
        map_idx: usize,
        trans: Vec<f64>,
        dx: isize,
        dy: isize,
    }
    struct ActiveItem {
        diag_idx: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
        kind: ItemKind,
        dust: Option<ItemDust>,
    }

    let mut grid_cache: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut loaded_grids: Vec<artpop_core::spatial::WeightGrid> = Vec::new();
    let mut dust_cache: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut dust_maps: Vec<artpop_core::dust::DustMap> = Vec::new();
    let mut items: Vec<ActiveItem> = Vec::new();
    // Integer placement of a frame-sized array (grid or dust map) in the output image.
    let place = |aw: usize, ah: usize, offset: [f64; 2]| -> (isize, isize) {
        let coords = geometry.coordinates;
        let sx = artpop_core::spatial::grid_shift(coords, aw, width) - offset[0];
        let sy = artpop_core::spatial::grid_shift(coords, ah, height) - offset[1];
        match coords {
            Coordinates::PixelCentersV1 => ((0.5 - sx).floor() as isize, (0.5 - sy).floor() as isize),
            Coordinates::ArtPop012 => ((-sx).floor() as isize, (-sy).floor() as isize),
        }
    };

    for c in smooth {
        if components.is_some_and(|ids| !ids.contains(&c.component_id)) {
            continue;
        }
        let Some(Some(m)) =
            c.apparent_mag.get(band).or_else(|| c.apparent_mag.iter().find(|(k, _)| artpop_core::filters::bands_match(k, band)).map(|(_, v)| v)).copied()
        else {
            diag.push(json!({ "component_id": c.component_id, "status": "no_flux_in_band" }));
            continue;
        };
        let item_dust = match c.dust.as_ref().and_then(|d| d.ratio(band).filter(|r| *r > 0.0).map(|r| (d, r))) {
            None => None,
            Some((d, ratio)) => {
                let map_idx = match dust_cache.get(&d.dust_map_artifact_id) {
                    Some(&i) => i,
                    None => {
                        dust_maps.push(crate::ops::dust::load_map(store, &d.dust_map_artifact_id, "/smooth/dust")?);
                        dust_cache.insert(d.dust_map_artifact_id.clone(), dust_maps.len() - 1);
                        dust_maps.len() - 1
                    }
                };
                let m = &dust_maps[map_idx];
                let (dx, dy) = place(m.width, m.height, [0.0, 0.0]);
                Some(ItemDust { map_idx, trans: m.transmissions(ratio), dx, dy })
            }
        };
        if let SmoothProfile::Grid { ref grid_artifact_id, offset_pixels } = c.profile {
            let grid_idx = if let Some(&idx) = grid_cache.get(grid_artifact_id) {
                idx
            } else {
                let (wg, _) = crate::ops::spatial::load_grid_from_store(store, grid_artifact_id, "/smooth/grid_artifact_id")?;
                let idx = loaded_grids.len();
                loaded_grids.push(wg);
                grid_cache.insert(grid_artifact_id.clone(), idx);
                idx
            };
            let wg = &loaded_grids[grid_idx];
            let intrinsic = match units {
                SmoothUnits::Flux { zpt } => 10f64.powf(0.4 * (zpt - m)),
                SmoothUnits::Counts { instrument, exposure_s, .. } => instrument.mag_to_counts(&[m], band, *exposure_s)?[0],
            };
            let scale = intrinsic / wg.total;
            let (dx_int, dy_int) = place(wg.width, wg.height, offset_pixels);
            let x0 = dx_int.max(0).min(width as isize) as usize;
            let x1 = (dx_int + wg.width as isize).max(0).min(width as isize) as usize;
            let y0 = dy_int.max(0).min(height as isize) as usize;
            let y1 = (dy_int + wg.height as isize).max(0).min(height as isize) as usize;
            let (sb, amp_flux) = smooth_amplitude(&c.profile, m, zpt_val, ps, frame)?;
            let diag_idx = diag.len();
            diag.push(json!({
                "component_id": c.component_id,
                "profile": "grid",
                "grid_artifact_id": grid_artifact_id,
                "total_mag": m,
                "surface_brightness_mag_arcsec2": sb,
                "amplitude": amp_flux,
                "intrinsic_total": intrinsic,
                "captured_in_frame": 0.0
            }));
            if let Some(d) = &c.dust {
                diag[diag_idx]["dust_map_artifact_id"] = json!(d.dust_map_artifact_id);
            }
            if x0 < x1 && y0 < y1 {
                items.push(ActiveItem { diag_idx, x0, x1, y0, y1, kind: ItemKind::Grid { grid_idx, scale, dx_int, dy_int }, dust: item_dust });
            }
            continue;
        }
        let (sb, amp_flux) = smooth_amplitude(&c.profile, m, zpt_val, ps, frame)?;
        let (amp, intrinsic) = match units {
            SmoothUnits::Flux { zpt } => (amp_flux, 10f64.powf(0.4 * (zpt - m))),
            SmoothUnits::Counts { instrument, exposure_s, .. } => {
                (instrument.sb_to_counts_per_pixel(sb, band, *exposure_s, ps)?, instrument.mag_to_counts(&[m], band, *exposure_s)?[0])
            }
        };
        let model = c.shape.scaled(amp);
        let prepared = model.prepare()?;
        let bbox = prepared.support_bbox(width, height);
        let profile_name = match c.profile {
            SmoothProfile::Sersic { .. } => "sersic",
            SmoothProfile::Plummer { .. } => "plummer",
            SmoothProfile::King { .. } => "king",
            SmoothProfile::Disk { .. } => "disk",
            SmoothProfile::Constant => "constant",
            SmoothProfile::Spiral { .. } => "spiral",
            SmoothProfile::Grid { .. } => "grid",
        };
        let diag_idx = diag.len();
        diag.push(json!({
            "component_id": c.component_id,
            "profile": profile_name,
            "total_mag": m,
            "surface_brightness_mag_arcsec2": sb,
            "amplitude": amp,
            "intrinsic_total": intrinsic,
            "captured_in_frame": 0.0
        }));
        if let Some(d) = &c.dust {
            diag[diag_idx]["dust_map_artifact_id"] = json!(d.dust_map_artifact_id);
        }
        if let Some((x0, x1, y0, y1)) = bbox {
            let integrate = c.integrate_pixels || geometry.coordinates == Coordinates::PixelCentersV1;
            items.push(ActiveItem { diag_idx, x0, x1, y0, y1, kind: ItemKind::Analytic { model: prepared, integrate }, dust: item_dust });
        }
    }

    if items.is_empty() || width == 0 || height == 0 {
        return Ok(diag);
    }

    /// An item's rows of the current block evaluated on the GPU, as multiples of `scale`.
    struct GpuRows {
        y0: usize,
        scale: f64,
        values: Vec<f32>,
    }

    // Add one item's contribution on row `y` into `dst` (the item's `x0..x1` span); returns its sum.
    let add_item = |it: &ActiveItem, gpu: Option<&GpuRows>, y: usize, dst: &mut [f64]| -> f64 {
        if let Some(g) = gpu {
            let src = &g.values[(y - g.y0) * dst.len()..][..dst.len()];
            let mut s = 0.0;
            for (d, &v) in dst.iter_mut().zip(src) {
                let v = f64::from(v) * g.scale;
                *d += v;
                s += v;
            }
            return s;
        }
        match it.kind {
            ItemKind::Analytic { integrate, model: ref pm } => {
                if integrate {
                    pm.add_smooth_row_range(y as f64, it.x0, dst)
                } else {
                    pm.add_row_range(y as f64, it.x0, dst)
                }
            }
            ItemKind::Grid { grid_idx, scale, dx_int, dy_int } => {
                let wg = &loaded_grids[grid_idx];
                let gy = (y as isize - dy_int) as usize;
                let gx0 = (it.x0 as isize - dx_int) as usize;
                let src = &wg.weights[gy * wg.width + gx0..gy * wg.width + gx0 + dst.len()];
                let mut s = 0.0;
                for (d, &w) in dst.iter_mut().zip(src) {
                    if w > 0.0 {
                        let v = w * scale;
                        *d += v;
                        s += v;
                    }
                }
                s
            }
        }
    };

    const STRIP_ROWS: usize = 64;
    let add_strips = |block_y0: usize, block: &mut [f64], gpu_rows: &[Option<GpuRows>]| -> Vec<Vec<(usize, f64)>> {
        block
            .par_chunks_mut(width * STRIP_ROWS)
            .enumerate()
            .map(|(strip_idx, strip_data)| {
                let sy0 = block_y0 + strip_idx * STRIP_ROWS;
                let n_rows = strip_data.len() / width;
                let sy1 = sy0 + n_rows;
                // Sparse partial sums avoid multiplying the full catalog size
                // by the number of strips for fields of compact sources.
                let mut active: Vec<(usize, f64)> = items.iter().enumerate().filter(|(_, it)| it.y0 < sy1 && it.y1 > sy0).map(|(idx, _)| (idx, 0.0)).collect();
                let mut tmp: Vec<f64> = Vec::new();
                for (r_off, row) in strip_data.chunks_exact_mut(width).enumerate() {
                    let y = sy0 + r_off;
                    for (idx, captured) in &mut active {
                        let it = &items[*idx];
                        if y < it.y0 || y >= it.y1 {
                            continue;
                        }
                        let Some(dz) = &it.dust else {
                            *captured += add_item(it, gpu_rows.get(*idx).and_then(Option::as_ref), y, &mut row[it.x0..it.x1]);
                            continue;
                        };
                        // Render undimmed into a scratch row, then apply each pixel's mean transmission.
                        tmp.clear();
                        tmp.resize(it.x1 - it.x0, 0.0);
                        add_item(it, gpu_rows.get(*idx).and_then(Option::as_ref), y, &mut tmp);
                        let map = &dust_maps[dz.map_idx];
                        let my = y as isize - dz.dy;
                        let in_y = my >= 0 && (my as usize) < map.height;
                        let mut s = 0.0;
                        for (i, (d, &v)) in row[it.x0..it.x1].iter_mut().zip(&tmp).enumerate() {
                            let mx = (it.x0 + i) as isize - dz.dx;
                            let t = if in_y && mx >= 0 && (mx as usize) < map.width {
                                map.pixel_transmission(mx as usize, my as usize, &dz.trans)
                            } else {
                                dz.trans[0]
                            };
                            let a = v * t;
                            *d += a;
                            s += a;
                        }
                        *captured += s;
                    }
                }
                active
            })
            .collect()
    };

    let mut totals = vec![0.0f64; items.len()];
    let mut add_totals = |strips: Vec<Vec<(usize, f64)>>| {
        for (idx, value) in strips.into_iter().flatten() {
            totals[idx] += value;
        }
    };
    #[cfg(not(feature = "gpu"))]
    let _ = backend;
    #[cfg(feature = "gpu")]
    let on_gpu = {
        use artpop_core::spatial::gpu::{self, GpuModel};
        // Tests that inject a failure use the GPU for any size.
        #[cfg(test)]
        let forced = backend.fault.is_some();
        #[cfg(not(test))]
        let forced = false;
        let mut on_gpu: Vec<Option<GpuModel>> = Vec::new();
        for it in &items {
            let pixels = (it.x1 - it.x0) * (it.y1 - it.y0);
            let model = match &it.kind {
                ItemKind::Analytic { model, integrate }
                    if (backend.requested == Backend::Gpu && gpu::supports(model))
                        || (backend.requested == Backend::Auto && ((forced && gpu::supports(model)) || gpu::worthwhile(model, *integrate, pixels))) =>
                {
                    Some(GpuModel::new(model, *integrate))
                }
                _ => None,
            };
            let model = match model {
                Some(Ok(g)) => Some(g),
                Some(Err(e)) => {
                    backend.failed(e)?;
                    on_gpu.clear();
                    break;
                }
                None => None,
            };
            on_gpu.push(model);
        }
        on_gpu
    };
    #[cfg(feature = "gpu")]
    if on_gpu.iter().any(Option::is_some) {
        let mut on_gpu = on_gpu;
        // Hold at most 64 MiB of GPU results (or one strip of rows) at a time.
        let n = on_gpu.iter().flatten().count();
        let block_rows = ((16 << 20) / (width * n) / STRIP_ROWS).max(1) * STRIP_ROWS;
        #[cfg(test)]
        let block_rows = backend.fault.map_or(block_rows, |f| f.0);
        let mut gpu_rows = vec![0usize; items.len()];
        for (b, block) in image.data.chunks_mut(width * block_rows).enumerate() {
            let y0 = b * block_rows;
            let y1 = y0 + block.len() / width;
            let mut rows: Vec<Option<GpuRows>> = Vec::with_capacity(items.len());
            for ((it, model), done) in items.iter().zip(&mut on_gpu).zip(&mut gpu_rows) {
                let ys = it.y0.clamp(y0, y1)..it.y1.clamp(y0, y1);
                let values = model.as_mut().filter(|_| !ys.is_empty()).map(|g| (g.amplitude(), g.eval(it.x0..it.x1, ys.clone())));
                #[cfg(test)]
                let values = match backend.fault {
                    Some((_, first)) if b >= first => values.map(|(a, _)| (a, Err(Error::new(ErrorCode::ResourceLimit, "Injected failure.")))),
                    _ => values,
                };
                rows.push(match values {
                    None => None,
                    Some((scale, Ok(values))) => {
                        *done += ys.len();
                        Some(GpuRows { y0: ys.start, scale, values })
                    }
                    Some((_, Err(e))) => {
                        // Finished rows stay; `auto` computes the item's remaining rows on the CPU.
                        backend.failed(e)?;
                        *model = None;
                        None
                    }
                });
            }
            add_totals(add_strips(y0, block, &rows));
        }
        for (it, rows) in items.iter().zip(gpu_rows).filter(|(_, rows)| *rows > 0) {
            let cpu = it.y1 - it.y0 - rows;
            diag[it.diag_idx]["backend"] = match cpu {
                0 => json!({ "kind": "gpu", "precision": "f32" }),
                _ => json!({ "kind": "mixed", "precision": "f32", "gpu_rows": rows, "cpu_rows": cpu }),
            };
        }
    } else {
        add_totals(add_strips(0, &mut image.data, &[]));
    }
    #[cfg(not(feature = "gpu"))]
    add_totals(add_strips(0, &mut image.data, &[]));
    for (idx, it) in items.iter().enumerate() {
        diag[it.diag_idx]["captured_in_frame"] = json!(totals[idx]);
    }
    Ok(diag)
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmoothRequest {
    pub source: ArtifactInput,
    pub bandpass: String,
    /// Output zero point (flux units) when no instrument is given.
    #[serde(default = "zpt27")]
    pub zpt: f64,
    /// Render expected counts instead of flux.
    #[serde(default)]
    pub instrument: Option<crate::ops::imager::InstrumentSpec>,
    #[serde(default)]
    pub exposure_s: Option<f64>,
    #[serde(default)]
    pub components: Option<Vec<u32>>,
    /// Where Sérsic, spiral and disk smooth light is evaluated: `cpu` (canonical f64), `gpu` (f32) or `auto`.
    #[serde(default, skip_serializing_if = "Backend::is_cpu")]
    pub backend: Backend,
}

pub fn smooth(ctx: &Ctx, req: SmoothRequest) -> Result<OpOutput> {
    let s = load_source(ctx, &req.source.artifact_id, "/source/artifact_id")?;
    s.band_index(&req.bandpass)?;
    let mut img = Image::zeros(s.geometry.width, s.geometry.height);
    let inst = req.instrument.as_ref().map(|i| i.build(ctx, "/instrument")).transpose()?;
    let (units, unit) = match &inst {
        Some(i) => (
            SmoothUnits::Counts {
                instrument: i,
                exposure_s: req.exposure_s.ok_or_else(|| Error::invalid("/exposure_s", "Counts need exposure_s."))?,
                zpt: req.zpt,
            },
            "counts".to_string(),
        ),
        None => (SmoothUnits::Flux { zpt: req.zpt }, format!("flux (zpt={})", req.zpt)),
    };
    req.backend.check("/backend")?;
    let backend = SmoothBackend::new(req.backend);
    let diag = render_smooth(&backend, ctx.store(), &s, &req.bandpass, req.components.as_deref(), &units, &mut img)?;
    backend.warn(ctx);
    if diag.is_empty() {
        ctx.warn("NO_SMOOTH_LIGHT", "The source has no smooth components; the image is zero.");
    }
    let meta = json!({ "width": img.width, "height": img.height, "unit": unit, "bandpass": req.bandpass, "zpt": req.zpt, "smooth_components": diag, "geometry": s.geometry });
    let sum = img.sum();
    let r = ctx.put("image", meta, vec![image_member_owned("image", img, &unit)], vec![req.source.artifact_id.clone()])?;
    Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "unit": unit, "smooth_components": diag, "sum": sum })).with(r))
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
pub struct ConvolveRequest {
    pub image: ImageRef,
    pub psf: ArtifactInput,
    /// `wrap` (ArtPop operational default) or `fill`.
    #[serde(default = "wrap")]
    pub boundary: Boundary,
    #[serde(default = "auto")]
    pub method: Method,
    #[serde(default = "yes")]
    pub normalize_kernel: bool,
}

pub fn load_psf(ctx: &Ctx, id: &str, pointer: &str) -> Result<(Image, Value)> {
    let l = ctx.store().load(id, pointer, &["psf"])?;
    Ok((read_image(&l, "kernel")?, l.manifest.metadata.clone()))
}

pub fn convolve(ctx: &Ctx, req: ConvolveRequest) -> Result<OpOutput> {
    let src = load_image_ref(ctx, &req.image, "/image")?;
    let (k, _) = load_psf(ctx, &req.psf.artifact_id, "/psf/artifact_id")?;
    let (out, info) = convolve::convolve(&src.image, &k, req.boundary, req.method, req.normalize_kernel)?;
    let unit = src.unit.unwrap_or_else(|| "unknown".into());
    let mut meta = src.meta.clone();
    if let Value::Object(m) = &mut meta {
        m.insert("convolution".into(), serde_json::to_value(&info).unwrap());
        m.insert("psf_artifact_id".into(), json!(req.psf.artifact_id));
        if src.kind == "observation" {
            m.insert("plane".into(), json!(req.image.plane.as_deref().unwrap_or("image")));
        }
        m.insert("unit".into(), json!(unit));
        m.insert("width".into(), json!(out.width));
        m.insert("height".into(), json!(out.height));
    }
    let r = ctx.put("image", meta, vec![image_member_owned("image", out, &unit)], vec![req.image.artifact_id.clone(), req.psf.artifact_id.clone()])?;
    Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "convolution": info })).with(r))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitsImageInput {
    pub path: String,
    #[serde(default)]
    pub hdu: Option<usize>,
    #[serde(default)]
    pub extname: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Destination {
    #[serde(default)]
    pub image: Option<ImageRef>,
    #[serde(default)]
    pub fits: Option<FitsImageInput>,
    /// Empty destination `[width, height]`.
    #[serde(default)]
    pub shape: Option<[usize; 2]>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EmbedMode {
    #[default]
    Add,
    Replace,
    SlicesOnly,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmbedRequest {
    pub destination: Destination,
    pub source: ImageRef,
    /// Destination pixel `[x, y]` receiving the source's center pixel `(w/2, h/2)`.
    pub center: [i64; 2],
    #[serde(default)]
    pub mode: EmbedMode,
}

pub fn embed(ctx: &Ctx, req: EmbedRequest) -> Result<OpOutput> {
    let src = load_image_ref(ctx, &req.source, "/source")?;
    let (mut dst, cards, dst_meta, inputs) = match (&req.destination.image, &req.destination.fits, &req.destination.shape) {
        (Some(r), None, None) => {
            let d = load_image_ref(ctx, r, "/destination/image")?;
            let cards = d.meta.get("fits_cards").cloned().unwrap_or(json!([]));
            (d.image, cards, json!({ "artifact_id": r.artifact_id }), vec![r.artifact_id.clone(), req.source.artifact_id.clone()])
        }
        (None, Some(f), None) => {
            let p = ctx.read_path(&f.path, "/destination/fits/path")?;
            let r = artpop_io::fits::read_image(&p, f.hdu, f.extname.as_deref()).map_err(|e| e.at("/destination/fits"))?;
            (r.image, json!(r.cards), json!({ "fits": p, "hdu": r.hdu_index }), vec![req.source.artifact_id.clone()])
        }
        (None, None, Some([w, h])) => (Image::zeros(*w, *h), json!([]), json!({ "shape": [w, h] }), vec![req.source.artifact_id.clone()]),
        _ => return Err(Error::invalid("/destination", "Give exactly one of image, fits, or shape.")),
    };
    let ov = artpop_core::image::overlap((dst.width, dst.height), (src.image.width, src.image.height), (req.center[0], req.center[1]));
    let total = src.image.sum();
    let Some((dx0, dy0, sx0, sy0, nx, ny)) = ov else {
        if req.mode == EmbedMode::SlicesOnly {
            return Ok(OpOutput::new(json!({ "overlap": null, "lost_fraction": 1.0 })));
        }
        return Err(Error::new(ErrorCode::OutOfDomain, "The source image does not overlap the destination.").at("/center"));
    };
    let slices = json!({ "destination": { "x": [dx0, dx0 + nx], "y": [dy0, dy0 + ny] }, "source": { "x": [sx0, sx0 + nx], "y": [sy0, sy0 + ny] } });
    let mut kept = 0.0;
    for j in 0..ny {
        for i in 0..nx {
            kept += src.image.get(sx0 + i, sy0 + j);
        }
    }
    let lost = if total != 0.0 { 1.0 - kept / total } else { 0.0 };
    if req.mode == EmbedMode::SlicesOnly {
        return Ok(OpOutput::new(json!({ "overlap": slices, "lost_fraction": lost })));
    }
    for j in 0..ny {
        for i in 0..nx {
            let v = src.image.get(sx0 + i, sy0 + j);
            let d = &mut dst.data[(dy0 + j) * dst.width + dx0 + i];
            *d = if req.mode == EmbedMode::Add { *d + v } else { v };
        }
    }
    if lost > 0.0 {
        ctx.warn("EMBED_CLIPPED", format!("{:.3}% of the source signal fell outside the destination.", lost * 100.0));
    }
    let meta = json!({ "width": dst.width, "height": dst.height, "unit": src.unit, "embed": { "center": req.center, "mode": req.mode, "overlap": slices, "lost_fraction": lost, "destination": dst_meta }, "fits_cards": cards, "wcs_note": "no reprojection performed" });
    let unit = src.unit.clone().unwrap_or_else(|| "unknown".into());
    let r = ctx.put("image", meta, vec![image_member("image", &dst, &unit)], inputs)?;
    Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "overlap": slices, "lost_fraction": lost })).with(r))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CombineTerm {
    pub artifact_id: String,
    #[serde(default)]
    pub plane: Option<String>,
    #[serde(default = "one")]
    pub coefficient: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CombineRequest {
    pub images: Vec<CombineTerm>,
    /// Permit different units/zero points/bands (generic arithmetic).
    #[serde(default)]
    pub allow_mixed_units: bool,
}

pub fn combine(ctx: &Ctx, req: CombineRequest) -> Result<OpOutput> {
    if req.images.is_empty() {
        return Err(Error::invalid("/images", "Give at least one image."));
    }
    let mut out: Option<Image> = None;
    let mut unit: Option<String> = None;
    let mut ident: Option<(Value, Value)> = None;
    for (i, t) in req.images.iter().enumerate() {
        let p = format!("/images/{i}");
        if !t.coefficient.is_finite() {
            return Err(Error::nonfinite(&format!("{p}/coefficient"), "Coefficients must be finite."));
        }
        let im = load_image_ref(ctx, &ImageRef { artifact_id: t.artifact_id.clone(), plane: t.plane.clone() }, &p)?;
        let id = (im.meta.get("bandpass").cloned().unwrap_or(Value::Null), im.meta.get("zpt").cloned().unwrap_or(Value::Null));
        if !req.allow_mixed_units && (unit.as_ref().is_some_and(|u| Some(u) != im.unit.as_ref()) || ident.as_ref().is_some_and(|x| *x != id)) {
            return Err(Error::new(ErrorCode::UnitMismatch, "Images differ in unit, band, or zero point; convert them first or set allow_mixed_units.").at(&p));
        }
        unit = unit.or(im.unit.clone());
        ident = ident.or(Some(id));
        match &mut out {
            None => out = Some(Image { data: im.image.data.iter().map(|v| v * t.coefficient).collect(), ..im.image }),
            Some(o) => {
                if o.width != im.image.width || o.height != im.image.height {
                    return Err(Error::new(ErrorCode::ShapeMismatch, "Images must share a shape.").at(&p));
                }
                for (a, b) in o.data.iter_mut().zip(&im.image.data) {
                    *a += t.coefficient * b;
                }
            }
        }
    }
    let img = out.unwrap();
    let unit = unit.unwrap_or_else(|| "unknown".into());
    let meta = json!({ "width": img.width, "height": img.height, "unit": unit, "combination": req.images.iter().map(|t| json!({ "artifact_id": t.artifact_id, "plane": t.plane, "coefficient": t.coefficient })).collect::<Vec<_>>(), "bandpass": ident.as_ref().map(|x| x.0.clone()), "zpt": ident.as_ref().map(|x| x.1.clone()) });
    let r = ctx.put("image", meta, vec![image_member("image", &img, &unit)], req.images.iter().map(|t| t.artifact_id.clone()).collect())?;
    Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "sum": img.sum() })).with(r))
}

fn p_lo() -> f64 {
    0.1
}
fn p_hi() -> f64 {
    99.9
}
fn linear() -> Stretch {
    Stretch::Linear
}
fn gray_r() -> Colormap {
    Colormap::GrayR
}
fn lower() -> Origin {
    Origin::Lower
}
fn max1024() -> usize {
    1024
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreviewRequest {
    pub image: ImageRef,
    /// ArtPop `show_image` defaults: [0.1, 99.9].
    #[serde(default = "p_lo")]
    pub percentile_low: f64,
    #[serde(default = "p_hi")]
    pub percentile_high: f64,
    #[serde(default = "linear")]
    pub stretch: Stretch,
    #[serde(default = "gray_r")]
    pub colormap: Colormap,
    #[serde(default = "lower")]
    pub origin: Origin,
    #[serde(default = "max1024")]
    pub max_size: usize,
}

pub fn preview(ctx: &Ctx, req: PreviewRequest) -> Result<OpOutput> {
    let im = load_image_ref(ctx, &req.image, "/image")?;
    let opts = DisplayOptions {
        percentile_low: req.percentile_low,
        percentile_high: req.percentile_high,
        stretch: req.stretch,
        colormap: req.colormap,
        origin: req.origin,
        max_size: req.max_size.clamp(16, 8192),
    };
    let (png, info) = artpop_io::preview::render_png(&im.image, &opts)?;
    let meta = json!({ "source": req.image, "display": opts, "info": info, "media_type": "image/png" });
    let r = ctx.put("preview", meta, vec![Member::file("png", png, "image/png")], vec![req.image.artifact_id.clone()])?;
    Ok(OpOutput::new(json!({ "preview_artifact_id": r.artifact_id, "width": info.width, "height": info.height, "block_factor": info.block_factor, "vmin": info.vmin, "vmax": info.vmax, "resource": format!("artpop://artifacts/{}/preview", r.artifact_id) })).with(r))
}

fn q8() -> f64 {
    8.0
}
fn stretch5() -> f64 {
    5.0
}
fn ones3() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

/// Named rendering presets for `image.rgb` (explicit request fields always override preset defaults).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RgbPreset {
    /// Mixed fields and wide wavelength baselines. Balance common bright apertures,
    /// preserve sharp luminance and soften extreme highlight colors.
    Balanced,
    /// Dense star clusters. Match color resolution and control bright stellar halos.
    Cluster,
    /// Galaxies and low surface brightness fields. Preserve faint sky variations and band colors.
    Galaxy,
    /// Wide multi-band mosaics with diffuse detail and bright stars.
    WideMosaic,
    /// Classic Lupton asinh stretch with identity RGB.
    Lupton,
}

/// One wavelength-ordered input band for N-band chromatic `image.rgb` rendering.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RgbBandInput {
    pub image: ImageRef,
    /// Optional bandpass name (e.g. `"F062"`, `"F158"`, `"LSST_g"`) used to infer wavelength when `wavelength_um` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandpass: Option<String>,
    /// Optional central wavelength in microns for log-wavelength hue assignment (overrides bandpass/metadata lookup).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wavelength_um: Option<f64>,
    /// Optional explicit hue in degrees `[0, 360)` overriding `hue_range` interpolation for this band.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_deg: Option<f64>,
    /// Optional multiplicative flux scale for this band (default `1.0`).
    #[serde(default = "one")]
    pub scale: f64,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RgbRequest {
    /// Red channel (classic 3-band mode; give all of `red`/`green`/`blue` OR `bands`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub red: Option<ImageRef>,
    /// Green channel (classic 3-band mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub green: Option<ImageRef>,
    /// Blue channel (classic 3-band mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blue: Option<ImageRef>,
    /// N-band chromatic mode (`>= 2` bands, one hue per filter spaced by log-wavelength).
    /// Mutually exclusive with `red`/`green`/`blue`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<Vec<RgbBandInput>>,
    /// Named preset. Explicit display options override the preset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<RgbPreset>,
    #[serde(default = "ones3")]
    pub scales: [f64; 3],
    #[serde(default = "lower")]
    pub origin: Origin,
    #[serde(default = "max1024")]
    pub max_size: usize,
    /// Optional output PNG file path written directly alongside the preview artifact (no extra `artifact.export` step needed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination: Option<String>,
    /// Overwrite `destination` if it already exists.
    #[serde(default)]
    pub overwrite: bool,
    #[serde(flatten)]
    pub options: RgbOverrideFields,
}

/// Shared override resolution for `image.rgb` and `simulate.outputs.rgb`.
///
/// Guarantees identical disable semantics (`0.0` disables optional thresholds/strengths;
/// `disable_white_balance` / `disable_tame_halos` disable preset defaults) and prevents a
/// preset's implicit negative `black_sigma` from double-lifting an explicit negative `minimum`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Default)]
pub struct RgbOverrideFields {
    /// Hue endpoints `[blue_deg, red_deg]` for chromatic blending (e.g. `[240.0, 15.0]` so red giants render
    /// warm amber-orange; defaults to `[240.0, 15.0]` for `bands` and identity RGB for 3-band mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_range: Option<[f64; 2]>,
    /// Lupton et al. (2004) asinh softening `Q` (Astropy default `8`). Stretch maps luminance
    /// `x = max(0, L - black_sigma * sigma_L)` where `L = sum_k w_k * (I_k * eff_scale_k - minimum)` via
    /// `lum = asinh(x * Q / stretch) / Q`, then optional soft highlight roll-off (`knee + (1 - knee) * tanh((lum - knee)/(1 - knee))` for `lum > knee`), clamped to `[0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(rename = "asinh_softening")]
    pub q: Option<f64>,
    /// Asinh linear stretch scale (default 5; presets enable `auto_stretch` when omitted). Smaller `stretch` brightens faint emission (`display_sky_rms_dn ~= 255 / (stretch / sigma_L)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stretch: Option<f64>,
    /// Flux floor subtracted from every scaled band before combining luminance (`I_k * eff_scale_k - minimum`; negative values e.g. `-1.8 * sigma_L` preserve two-sided sky grain).
    #[serde(default)]
    pub minimum: f64,
    /// Estimate and subtract per-band sky from the 2nd percentile of 16x16 block means on the full image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_sky: Option<bool>,
    /// Automatically calibrate scale-invariant asinh `stretch` from sky noise and signal percentiles
    /// (default `true` for `cluster`, `galaxy`, and `wide_mosaic` presets when `stretch` is omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_stretch: Option<bool>,
    /// Fit asinh Q and stretch together to preserve bright and faint structure.
    /// Explicit q, stretch or auto_stretch=false take precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_dynamic_range: Option<bool>,
    /// Black-point offset in units of measured luminance sky sigma (`black = black_sigma * sigma_L`).
    /// Positive values (e.g. `0.5`) clip faint sky to pure black for high cluster contrast; negative values
    /// (e.g. `-1.8`, default in `galaxy` preset) lift luminance before clamping to preserve natural two-sided sky grain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub black_sigma: Option<f64>,
    /// PSF-match narrower bands to the broadest band for chroma ONLY (luminance keeps full sharpness).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psf_match_chroma: Option<bool>,
    /// For color white balance, supply `reference_magnitudes` in band order or keyed by band name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white_balance: Option<artpop_io::preview::WhiteBalance>,
    /// Set `true` to disable white balancing from a preset (equivalent to `white_balance: {"kind": "none"}`).
    #[serde(default)]
    pub disable_white_balance: bool,
    /// Optional Malin diffuse-light HDR compression strength (`0` = off, `0.5`–`0.8` resolves crowded cluster cores).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_diffuse_strength: Option<f64>,
    /// Smoothing scale (output pixels) for the diffuse-light HDR model (default `40.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_diffuse_scale: Option<f64>,
    /// Percentile of the diffuse-light model above which HDR compression engages (default `99.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_diffuse_ref_percentile: Option<f64>,
    /// Optional soft tanh highlight roll-off knee in `(0, 1)` (e.g. `0.70` or `0.80`) applied to asinh-stretched luminance before clamping to `[0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdr_highlight_rolloff: Option<f64>,
    /// Optional Gaussian sigma (in output pixels) for chroma-only smoothing while preserving sharp luminance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chroma_sigma: Option<f64>,
    /// Optional perceptual OKLab saturation multiplier (default `1.0`, e.g. `1.25`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<f64>,
    /// Optional display gamma on stretched lightness (`> 1.0` brightens midtones, default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// Smoothly neutralize shadows below this luminance in `(0, 1)` (e.g. `0.12`) for clean dark sky.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neutral_shadows: Option<f64>,
    /// Smoothly desaturate bright star cores above this luminance in `(0, 1)` (e.g. `0.88`) toward white.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desaturate_cores: Option<f64>,
    /// Optional bright-star halo desaturation for stars with filter-mismatched outer PSF wings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tame_halos: Option<artpop_io::preview::HaloTaming>,
    /// Set `true` to disable bright-star halo taming enabled by a preset (e.g. `cluster` or `wide_mosaic`).
    #[serde(default)]
    pub disable_tame_halos: bool,
    /// Optional native-pixel crop region `{x0, y0, width, height}` applied after full-frame `auto_sky` and before downsampling/stretching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<artpop_io::preview::CropRegion>,
    /// Output PNG channel bit depth: `8` (default) or `16` (48-bit RGB for downstream processing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bit_depth: Option<u8>,
}

pub fn resolve_rgb_options(preset: Option<RgbPreset>, ov: &RgbOverrideFields) -> (f64, f64, artpop_io::preview::RgbAdvancedOptions) {
    let (def_q, def_stretch, base_adv) = resolve_rgb_preset(preset);
    let q = ov.q.unwrap_or(def_q);
    let stretch = ov.stretch.unwrap_or(def_stretch);

    // Passing `0.0` explicitly disables optional thresholds/strengths; negative values pass through to validation.
    let opt_zero_off = |explicit: Option<f64>, base: Option<f64>| -> Option<f64> {
        match explicit {
            Some(0.0) => None,
            Some(v) => Some(v),
            None => base,
        }
    };

    let resolved_wb = if ov.disable_white_balance {
        None
    } else {
        match &ov.white_balance {
            Some(artpop_io::preview::WhiteBalance::None) => None,
            Some(wb) => Some(wb.clone()),
            None => base_adv.white_balance,
        }
    };

    let resolved_tame = if ov.disable_tame_halos {
        None
    } else {
        match &ov.tame_halos {
            Some(th) if th.strength == 0.0 => None,
            Some(th) => Some(th.clone()),
            None => base_adv.tame_halos,
        }
    };

    // Do not compound a preset's implicit negative `black_sigma` on top of an explicit negative `minimum`
    // unless the caller explicitly passed `black_sigma`.
    let resolved_black_sigma = match ov.black_sigma {
        Some(bs) => Some(bs),
        None if ov.minimum < 0.0 && base_adv.black_sigma.is_some_and(|bs| bs < 0.0) => Some(0.0),
        None => base_adv.black_sigma,
    };

    let adaptive = ov.auto_dynamic_range.unwrap_or(base_adv.auto_dynamic_range) && ov.q.is_none() && ov.stretch.is_none();
    let adv = artpop_io::preview::RgbAdvancedOptions {
        hue_range: ov.hue_range.or(base_adv.hue_range),
        auto_sky: ov.auto_sky.unwrap_or(base_adv.auto_sky),
        auto_stretch: ov.auto_stretch.unwrap_or(ov.stretch.is_none() && (base_adv.auto_stretch || adaptive)),
        auto_dynamic_range: adaptive && ov.auto_stretch != Some(false),
        black_sigma: resolved_black_sigma,
        psf_match_chroma: ov.psf_match_chroma.unwrap_or(base_adv.psf_match_chroma),
        white_balance: resolved_wb,
        hdr_diffuse_strength: opt_zero_off(ov.hdr_diffuse_strength, base_adv.hdr_diffuse_strength),
        hdr_diffuse_scale: ov.hdr_diffuse_scale.or(base_adv.hdr_diffuse_scale),
        hdr_diffuse_ref_percentile: ov.hdr_diffuse_ref_percentile.or(base_adv.hdr_diffuse_ref_percentile),
        hdr_highlight_rolloff: opt_zero_off(ov.hdr_highlight_rolloff, base_adv.hdr_highlight_rolloff),
        chroma_sigma: opt_zero_off(ov.chroma_sigma, base_adv.chroma_sigma),
        saturation: ov.saturation.or(base_adv.saturation),
        gamma: ov.gamma.or(base_adv.gamma),
        neutral_shadows: opt_zero_off(ov.neutral_shadows, base_adv.neutral_shadows),
        desaturate_cores: opt_zero_off(ov.desaturate_cores, base_adv.desaturate_cores),
        tame_halos: resolved_tame,
        crop: ov.crop,
        bit_depth: ov.bit_depth,
    };
    (q, stretch, adv)
}

/// Resolve `RgbPreset` defaults merged with explicit overrides.
pub fn resolve_rgb_preset(preset: Option<RgbPreset>) -> (f64, f64, artpop_io::preview::RgbAdvancedOptions) {
    use artpop_io::preview::{HaloTaming, RgbAdvancedOptions, WhiteBalance};
    match preset {
        Some(RgbPreset::Balanced) => (
            4.5,
            5.0,
            RgbAdvancedOptions {
                hue_range: Some([218.0, 16.0]),
                auto_sky: true,
                auto_stretch: true,
                auto_dynamic_range: true,
                black_sigma: Some(-1.3),
                psf_match_chroma: true,
                white_balance: Some(WhiteBalance::Scene),
                hdr_highlight_rolloff: Some(0.82),
                chroma_sigma: Some(0.95),
                saturation: Some(0.86),
                neutral_shadows: Some(0.12),
                desaturate_cores: Some(0.53),
                tame_halos: Some(HaloTaming { max_coverage: Some(0.14), threshold: 3., radius: 22., strength: 0.87 }),
                ..RgbAdvancedOptions::default()
            },
        ),
        Some(RgbPreset::Cluster) => (
            10.0,
            12.0,
            RgbAdvancedOptions {
                hue_range: Some([218.0, 16.0]),
                auto_sky: true,
                auto_stretch: true,
                auto_dynamic_range: false,
                black_sigma: Some(0.5),
                psf_match_chroma: true,
                white_balance: Some(WhiteBalance::Stars { percentile_low: 25.0, percentile_high: 90.0 }),
                hdr_diffuse_strength: Some(0.5),
                hdr_diffuse_scale: Some(30.0),
                hdr_diffuse_ref_percentile: None,
                hdr_highlight_rolloff: None,
                chroma_sigma: Some(0.7),
                saturation: Some(1.12),
                gamma: None,
                neutral_shadows: Some(0.12),
                desaturate_cores: Some(0.88),
                tame_halos: Some(HaloTaming { max_coverage: None, threshold: 15.0, radius: 50.0, strength: 0.80 }),
                crop: None,
                bit_depth: None,
            },
        ),
        Some(RgbPreset::Galaxy) => (
            4.5,
            5.0,
            RgbAdvancedOptions {
                hue_range: Some([218.0, 16.0]),
                auto_sky: true,
                auto_stretch: true,
                auto_dynamic_range: false,
                black_sigma: Some(-1.8),
                psf_match_chroma: false,
                white_balance: None,
                hdr_diffuse_strength: None,
                hdr_diffuse_scale: None,
                hdr_diffuse_ref_percentile: None,
                hdr_highlight_rolloff: Some(0.80),
                chroma_sigma: Some(0.5),
                saturation: Some(1.15),
                gamma: None,
                neutral_shadows: Some(0.10),
                desaturate_cores: Some(0.90),
                tame_halos: None,
                crop: None,
                bit_depth: None,
            },
        ),
        Some(RgbPreset::WideMosaic) => (
            10.0,
            12.0,
            RgbAdvancedOptions {
                hue_range: Some([218.0, 16.0]),
                auto_sky: true,
                auto_stretch: true,
                auto_dynamic_range: false,
                black_sigma: Some(0.5),
                psf_match_chroma: true,
                white_balance: Some(WhiteBalance::Stars { percentile_low: 70.0, percentile_high: 96.0 }),
                hdr_diffuse_strength: Some(0.65),
                hdr_diffuse_scale: Some(40.0),
                hdr_diffuse_ref_percentile: None,
                hdr_highlight_rolloff: None,
                chroma_sigma: Some(0.8),
                saturation: Some(1.25),
                gamma: None,
                neutral_shadows: Some(0.14),
                desaturate_cores: Some(0.88),
                tame_halos: Some(HaloTaming { max_coverage: None, threshold: 15.0, radius: 60.0, strength: 0.85 }),
                crop: None,
                bit_depth: None,
            },
        ),
        Some(RgbPreset::Lupton) | None => (q8(), stretch5(), RgbAdvancedOptions::default()),
    }
}

fn infer_wavelength_um(explicit: Option<f64>, bandpass: Option<&str>, meta: &Value) -> Option<f64> {
    if explicit.is_some() {
        return explicit;
    }
    if let Some(bp) = bandpass
        && let Some(wl) = artpop_io::preview::filter_wavelength_um(bp)
    {
        return Some(wl);
    }
    meta.get("bandpass").and_then(|v| v.as_str()).and_then(artpop_io::preview::filter_wavelength_um)
}

/// Exact native-pixel empty-sky 1σ noise from an artificial observation's metadata
/// (`calibration * sqrt(sky_counts + read_noise^2)` for `"image"`, or `sqrt(...)` for `"raw_counts"`).
fn infer_known_sky_sigma(loaded: &LoadedImage, plane: Option<&str>) -> Option<f64> {
    if loaded.kind != "observation" || loaded.meta.get("kind").and_then(Value::as_str) != Some("artificial") {
        return None;
    }
    let plane_name = plane.unwrap_or("image");
    let sky = loaded.meta.get("sky_counts").and_then(Value::as_f64)?;
    let rn = loaded.meta.get("read_noise").and_then(Value::as_f64)?;
    let var_counts = sky + rn * rn;
    if !(var_counts >= 0.0 && var_counts.is_finite()) {
        return None;
    }
    match plane_name {
        "image" => {
            let cal = loaded.meta.get("calibration").and_then(Value::as_f64)?;
            let sig = cal.abs() * var_counts.sqrt();
            (sig.is_finite() && sig >= 0.0).then_some(sig)
        }
        "raw_counts" => Some(var_counts.sqrt()),
        _ => None,
    }
}

/// Lightweight per-band photometric calibration descriptor shared across `image.rgb`,
/// `simulate`, and the direct `artpop-rust rgb` CLI.
#[derive(Debug, Clone, Default)]
pub struct RgbBandCalibration {
    pub plane: Option<String>,
    pub unit: Option<String>,
    pub zpt: Option<f64>,
    pub magnitude_system: Option<String>,
}

fn parse_fits_card_value<'a>(cards: &'a [String], key_want: &str) -> Option<&'a str> {
    for card in cards {
        if let Some((lhs, rhs)) = card.split_once('=')
            && lhs.trim().eq_ignore_ascii_case(key_want)
        {
            let trimmed = rhs.trim();
            if let Some(rest) = trimmed.strip_prefix('\'')
                && let Some(end) = rest.find('\'')
            {
                return Some(rest[..end].trim());
            }
            return Some(trimmed.split('/').next().unwrap_or(trimmed).trim());
        }
    }
    None
}

impl RgbBandCalibration {
    /// Extract calibration descriptors from FITS header cards (`PLANE`, `BUNIT`, `ZPT`, `MAGSYS`).
    ///
    /// External FITS coadds without ArtPop/photometric cards stay unknown (no spurious warnings).
    pub fn from_fits_cards(cards: &[String]) -> Self {
        let plane = parse_fits_card_value(cards, "PLANE").filter(|s| !s.is_empty()).map(String::from);
        let unit = parse_fits_card_value(cards, "BUNIT").filter(|s| !s.is_empty()).map(String::from);
        let zpt = parse_fits_card_value(cards, "ZPT").and_then(|s| s.replace(['D', 'd'], "e").parse::<f64>().ok()).filter(|v| v.is_finite());
        let magnitude_system = parse_fits_card_value(cards, "MAGSYS").filter(|s| !s.is_empty()).map(String::from);
        Self { plane, unit, zpt, magnitude_system }
    }

    /// Extract calibration descriptors from an artifact's metadata (`observation`, processed `image`
    /// such as `image.convolve`, or imported FITS `image` carrying `fits_cards`).
    pub fn from_metadata(kind: &str, meta: &Value, requested_plane: Option<&str>, member_unit: Option<&str>) -> Self {
        let fits_cards: Vec<String> =
            meta.get("fits_cards").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect()).unwrap_or_default();
        let from_cards = if fits_cards.is_empty() { Self::default() } else { Self::from_fits_cards(&fits_cards) };

        let plane = if kind == "observation" {
            Some(requested_plane.unwrap_or("image").to_string())
        } else {
            meta.get("plane").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from).or(from_cards.plane)
        };
        let unit = member_unit
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
            .map(String::from)
            .or_else(|| meta.get("unit").and_then(Value::as_str).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown")).map(String::from))
            .or(from_cards.unit);
        let zpt = meta.get("zpt").and_then(Value::as_f64).filter(|v| v.is_finite()).or(from_cards.zpt);
        let magnitude_system = meta.get("magnitude_system").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from).or(from_cards.magnitude_system);

        Self { plane, unit, zpt, magnitude_system }
    }

    fn is_variance_plane(&self) -> bool {
        if let Some(ref p) = self.plane
            && matches!(p.as_str(), "expected_variance_counts" | "expected_variance_calibrated" | "observed_variance_estimator")
        {
            return true;
        }
        if let Some(ref u) = self.unit {
            let lower = u.trim().to_ascii_lowercase();
            // Match only explicit variance / squared-flux / squared-count units — NEVER valid
            // surface-brightness or flux-density units like `Jy/arcsec^2` or `erg/s/cm^2/Angstrom`.
            if lower == "counts^2" || lower.starts_with("counts^2 ") || (lower.starts_with("(flux") && lower.ends_with(")^2")) || lower.contains("variance") {
                return true;
            }
        }
        false
    }

    fn is_uncalibrated_counts(&self) -> bool {
        if self.is_variance_plane() {
            return false;
        }
        if let Some(ref p) = self.plane
            && matches!(p.as_str(), "raw_counts" | "source_counts")
        {
            return true;
        }
        if let Some(ref u) = self.unit
            && u.trim().eq_ignore_ascii_case("counts")
        {
            return true;
        }
        false
    }
}

/// Collect post-render RGB warnings (skipped WB/PSF, variance inputs, and calibration mismatches)
/// consistently across `image.rgb`, `simulate`, and `artpop-rust rgb`.
///
/// Calibration checks run after rendering using `diag.white_balance_applied` (so failed data-driven
/// WB still surfaces calibration problems, and fixed physical-SED `WhiteBalance::Color` — which
/// assumes calibrated flux rather than re-normalizing differing zero points — still gets checked).
/// Non-uniform positive `scales` suppress advisory calibration mismatch checks because the caller
/// explicitly rescaled channels (note: arbitrary artistic scaling therefore also suppresses them).
pub fn collect_rgb_warnings(
    bands: &[RgbBandCalibration],
    scales: &[f64],
    adv: &artpop_io::preview::RgbAdvancedOptions,
    diag: &artpop_io::preview::RgbDiagnostics,
) -> Vec<(&'static str, String)> {
    let mut warnings = Vec::new();
    if adv.white_balance.is_some() && !diag.white_balance_applied {
        warnings
            .push(("WHITE_BALANCE_SKIPPED", "white_balance could not find enough positive reference flux in all bands; fell back to explicit scales.".into()));
    }
    if adv.psf_match_chroma && !diag.psf_match_applied {
        warnings.push((
            "PSF_MATCH_SKIPPED",
            "psf_match_chroma could not find enough isolated unsaturated stars to measure PSF widths; left chroma bands unblurred.".into(),
        ));
    }

    if bands.is_empty() {
        return warnings;
    }

    // Variance / squared-unit planes do not represent surface-brightness flux regardless of WB/scales.
    let mut variance_labels: Vec<String> = Vec::new();
    for b in bands {
        if b.is_variance_plane() {
            let label = b.plane.as_deref().or(b.unit.as_deref()).unwrap_or("variance");
            if !variance_labels.iter().any(|x| x == label) {
                variance_labels.push(label.to_string());
            }
        }
    }
    if !variance_labels.is_empty() {
        warnings.push((
            "NON_FLUX_RGB_INPUTS",
            format!(
                "One or more RGB inputs are variance/squared-unit planes ({}) rather than flux images; rendering variance planes as RGB does not represent astrophysical color.",
                variance_labels.join(", ")
            ),
        ));
    }

    // Data-driven WB (`stars`, `region`, `percentile`) that actually succeeded empirically rescales
    // each channel from image flux. `WhiteBalance::Color` applies fixed theoretical magnitude offsets
    // and Scene clamps its gains, so both still need calibrated inputs.
    let data_driven_wb_applied = diag.white_balance_applied
        && !matches!(adv.white_balance, Some(artpop_io::preview::WhiteBalance::Color { .. } | artpop_io::preview::WhiteBalance::Scene));
    if data_driven_wb_applied || scales.len() < 2 {
        return warnings;
    }

    // True relative uniformity comparison across strictly positive scales (handles tiny scales like 1e-20).
    let min_s = scales.iter().copied().fold(f64::INFINITY, f64::min);
    let max_s = scales.iter().copied().fold(0.0_f64, f64::max);
    let uniform_scales = min_s > 0.0 && max_s.is_finite() && (max_s - min_s) <= 1e-9 * max_s;
    if !uniform_scales {
        return warnings;
    }

    let mut count_labels: Vec<String> = Vec::new();
    let mut zpts: Vec<f64> = Vec::new();
    let mut mag_systems: Vec<String> = Vec::new();
    for b in bands {
        if b.is_variance_plane() {
            continue;
        }
        if b.is_uncalibrated_counts() {
            let label = b.plane.as_deref().or(b.unit.as_deref()).unwrap_or("counts");
            if !count_labels.iter().any(|x| x == label) {
                count_labels.push(label.to_string());
            }
            continue;
        }
        if let Some(zpt) = b.zpt
            && zpt.is_finite()
        {
            zpts.push(zpt);
        }
        if let Some(ref ms) = b.magnitude_system
            && !ms.is_empty()
            && !ms.eq_ignore_ascii_case("unspecified")
            && !mag_systems.iter().any(|m| m.eq_ignore_ascii_case(ms))
        {
            mag_systems.push(ms.clone());
        }
    }

    if !count_labels.is_empty() {
        warnings.push((
            "UNCALIBRATED_RGB_INPUTS",
            format!(
                "One or more inputs use uncalibrated count plane(s) ({}) with uniform scales. Per-band throughput and exposure times can skew colors. Pass calibrated \"image\" flux planes at a shared output_zpt, supply explicit scales, or set a data-driven white_balance (\"percentile\", \"stars\", or \"region\").",
                count_labels.join(", ")
            ),
        ));
    }
    if zpts.len() >= 2 {
        let min_z = zpts.iter().copied().fold(f64::INFINITY, f64::min);
        let max_z = zpts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max_z - min_z > 1e-6 {
            let formatted: Vec<String> = zpts.iter().map(|z| format!("{z:.3}")).collect();
            warnings.push((
                "MIXED_BAND_ZEROPOINTS",
                format!(
                    "Calibrated inputs have different output zero points ([{}]) with uniform scales. The relative flux scale differs by 10^(0.4 * delta_zpt). Re-observe at a shared output_zpt, compensate via scales, or set a data-driven white_balance.",
                    formatted.join(", ")
                ),
            ));
        }
    }
    if mag_systems.len() >= 2 {
        warnings.push((
            "MIXED_MAGNITUDE_SYSTEMS",
            format!(
                "Inputs mix magnitude systems ({}) without data-driven white_balance and with uniform scales; channels do not share a common photometric reference spectrum.",
                mag_systems.join(", ")
            ),
        ));
    }
    warnings
}

struct RenderedRgb {
    png: Vec<u8>,
    diag: artpop_io::preview::RgbDiagnostics,
    adv: artpop_io::preview::RgbAdvancedOptions,
    inputs: Vec<String>,
    channels_meta: Value,
    warnings: Vec<(&'static str, String)>,
}

fn render_rgb_request(ctx: &Ctx, req: &RgbRequest, max_size: usize) -> Result<RenderedRgb> {
    let (q, stretch, adv) = resolve_rgb_options(req.preset, &req.options);
    artpop_io::preview::validate_multiband_rgb_options(q, stretch, req.options.minimum, None, &adv)?;
    let has_rgb = req.red.is_some() || req.green.is_some() || req.blue.is_some();
    let (loaded, planes, scales, wavelengths, hues, known_sigs, band_labels, identity_3band, inputs, channels_meta) = match (&req.bands, has_rgb) {
        (Some(_), true) => {
            return Err(Error::invalid("/bands", "Provide either `red`/`green`/`blue` OR `bands`, not both."));
        }
        (None, false) => {
            return Err(Error::invalid("", "Provide either `red`, `green`, and `blue` OR `bands` (>= 2 entries)."));
        }
        (None, true) => {
            let r_ref = req.red.as_ref().ok_or_else(|| Error::invalid("/red", "3-band mode requires red, green, and blue."))?;
            let g_ref = req.green.as_ref().ok_or_else(|| Error::invalid("/green", "3-band mode requires red, green, and blue."))?;
            let b_ref = req.blue.as_ref().ok_or_else(|| Error::invalid("/blue", "3-band mode requires red, green, and blue."))?;
            let r = load_image_ref(ctx, r_ref, "/red")?;
            let g = load_image_ref(ctx, g_ref, "/green")?;
            let b = load_image_ref(ctx, b_ref, "/blue")?;
            let planes = vec![r_ref.plane.as_deref(), g_ref.plane.as_deref(), b_ref.plane.as_deref()];
            let wls = vec![infer_wavelength_um(None, None, &r.meta), infer_wavelength_um(None, None, &g.meta), infer_wavelength_um(None, None, &b.meta)];
            let ks = vec![
                infer_known_sky_sigma(&r, r_ref.plane.as_deref()),
                infer_known_sky_sigma(&g, g_ref.plane.as_deref()),
                infer_known_sky_sigma(&b, b_ref.plane.as_deref()),
            ];
            let bls = vec![
                r.meta.get("bandpass").and_then(Value::as_str).map(String::from),
                g.meta.get("bandpass").and_then(Value::as_str).map(String::from),
                b.meta.get("bandpass").and_then(Value::as_str).map(String::from),
            ];
            let inputs = vec![r_ref.artifact_id.clone(), g_ref.artifact_id.clone(), b_ref.artifact_id.clone()];
            let cmeta = json!([r_ref, g_ref, b_ref]);
            (vec![r, g, b], planes, req.scales.to_vec(), wls, vec![None; 3], ks, bls, true, inputs, cmeta)
        }
        (Some(bands), false) => {
            if bands.len() < 2 {
                return Err(Error::invalid("/bands", "bands must contain at least 2 entries."));
            }
            if req.scales != [1.0, 1.0, 1.0] && bands.len() != 3 {
                return Err(Error::invalid("/scales", "In N-band mode with != 3 bands, set per-band `scale` inside `bands` rather than 3-element `scales`."));
            }
            let mut loaded = Vec::with_capacity(bands.len());
            let mut planes = Vec::with_capacity(bands.len());
            let mut scales = Vec::with_capacity(bands.len());
            let mut wls = Vec::with_capacity(bands.len());
            let mut hues = Vec::with_capacity(bands.len());
            let mut ks = Vec::with_capacity(bands.len());
            let mut bls = Vec::with_capacity(bands.len());
            let mut inputs = Vec::with_capacity(bands.len());
            for (i, b) in bands.iter().enumerate() {
                let im = load_image_ref(ctx, &b.image, &format!("/bands/{i}/image"))?;
                planes.push(b.image.plane.as_deref());
                wls.push(infer_wavelength_um(b.wavelength_um, b.bandpass.as_deref(), &im.meta));
                ks.push(infer_known_sky_sigma(&im, b.image.plane.as_deref()));
                bls.push(b.bandpass.clone().or_else(|| im.meta.get("bandpass").and_then(Value::as_str).map(String::from)));
                let mult = if bands.len() == 3 { req.scales[i] } else { 1.0 };
                scales.push(b.scale * mult);
                hues.push(b.hue_deg);
                inputs.push(b.image.artifact_id.clone());
                loaded.push(im);
            }
            let cmeta = serde_json::to_value(bands).unwrap_or(Value::Null);
            (loaded, planes, scales, wls, hues, ks, bls, false, inputs, cmeta)
        }
    };

    let calibrations: Vec<RgbBandCalibration> =
        loaded.iter().zip(planes.iter()).map(|(im, &pl)| RgbBandCalibration::from_metadata(&im.kind, &im.meta, pl, im.unit.as_deref())).collect();
    let band_inputs: Vec<artpop_io::preview::BandInput<'_>> = loaded
        .iter()
        .enumerate()
        .map(|(i, im)| artpop_io::preview::BandInput {
            image: &im.image,
            scale: scales[i],
            wavelength_um: wavelengths[i],
            hue_deg: hues[i],
            known_sky_sigma: known_sigs[i],
            label: band_labels[i].as_deref(),
        })
        .collect();
    let (png, diag) = artpop_io::preview::render_multiband_rgb(&band_inputs, identity_3band, q, stretch, req.options.minimum, req.origin, max_size, &adv)?;
    let warnings = collect_rgb_warnings(&calibrations, &scales, &adv, &diag);
    Ok(RenderedRgb { png, diag, adv, inputs, channels_meta, warnings })
}

pub fn rgb(ctx: &Ctx, req: RgbRequest) -> Result<OpOutput> {
    let dest_path = match &req.destination {
        Some(raw) => {
            let p = ctx.read_path(raw, "/destination")?;
            if p.exists() && !req.overwrite {
                return Err(Error::invalid("/destination", format!("{} exists; set overwrite to replace it.", p.display())));
            }
            Some(p)
        }
        None => None,
    };
    let rendered = render_rgb_request(ctx, &req, req.max_size.clamp(16, 8192))?;
    for (code, msg) in &rendered.warnings {
        ctx.warn(code, msg.clone());
    }
    let png_bytes = rendered.png.len();
    if let Some(ref p) = dest_path {
        crate::ops::artifact::write_atomic(p, &rendered.png, req.overwrite)?;
    }
    let meta = json!({
        "channels": rendered.channels_meta,
        "preset": req.preset,
        "scales": req.scales,
        "asinh_softening": rendered.diag.resolved_q,
        "stretch": rendered.diag.resolved_stretch,
        "minimum": req.options.minimum,
        "advanced": rendered.adv,
        "diagnostics": rendered.diag,
        "media_type": "image/png"
    });
    let a = ctx.put("preview", meta, vec![Member::file("png", rendered.png, "image/png")], rendered.inputs)?;
    let mut res = json!({
        "preview_artifact_id": a.artifact_id,
        "width": rendered.diag.width,
        "height": rendered.diag.height,
        "bytes": png_bytes,
        "diagnostics": rendered.diag
    });
    if let Some(p) = dest_path {
        res["destination"] = json!(p);
    }
    Ok(OpOutput::new(res).with(a))
}

/// Render a compact PNG directly in memory (without writing any artifact to disk)
/// for MCP inline preview fallback when the full-resolution preview exceeds the inline byte cap.
pub fn render_inline_png_ephemeral(svc: &crate::Service, op_id: &str, args: &Value, max_size: usize) -> Result<Vec<u8>> {
    let mut obj = match args {
        Value::Object(m) => m.clone(),
        _ => return Err(Error::invalid("", "Expected object request.")),
    };
    obj.remove("schema_version");
    obj.remove("execution");
    let ctx = crate::Ctx {
        svc,
        exec: crate::Execution {
            compact: true,
            algorithm_profile: artpop_core::ALGORITHM_PROFILE.into(),
            seed: None,
            max_stars: svc.config.limits.max_stars,
            max_grid_pixels: svc.config.limits.max_grid_pixels,
            max_memory_bytes: svc.config.limits.max_memory_bytes,
            idempotency_key: None,
        },
        operation: if op_id == "image.rgb" { "image.rgb" } else { "image.preview" },
        warnings: std::cell::RefCell::new(Vec::new()),
        seed_used: std::cell::RefCell::new(false),
        data_ids: std::cell::RefCell::new(Vec::new()),
    };
    if op_id == "image.rgb" {
        let req: RgbRequest = crate::parse_request(Value::Object(obj), "")?;
        Ok(render_rgb_request(&ctx, &req, max_size)?.png)
    } else {
        let req: PreviewRequest = crate::parse_request(Value::Object(obj), "")?;
        let im = load_image_ref(&ctx, &req.image, "/image")?;
        let opts = DisplayOptions {
            percentile_low: req.percentile_low,
            percentile_high: req.percentile_high,
            stretch: req.stretch,
            colormap: req.colormap,
            origin: req.origin,
            max_size,
        };
        Ok(artpop_io::preview::render_png(&im.image, &opts)?.0)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlotKind {
    /// Color (blue - red) vs magnitude for a population or isochrone.
    Cmd,
    /// log Teff vs log L.
    Hr,
    /// x vs y positions of a source.
    Spatial,
    /// IMF dN/dm on log axes.
    Imf,
}

fn max_points() -> usize {
    100_000
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlotRequest {
    pub kind: PlotKind,
    #[serde(default)]
    pub artifact_id: Option<String>,
    #[serde(default)]
    pub blue: Option<String>,
    #[serde(default)]
    pub red: Option<String>,
    /// Magnitude band on the y axis (CMD).
    #[serde(default)]
    pub band: Option<String>,
    #[serde(default)]
    pub magnitude_frame: MagFrame,
    #[serde(default)]
    pub selection: Selection,
    #[serde(default)]
    pub imf: crate::types::ImfSpec,
    #[serde(default = "max_points")]
    pub max_points: usize,
    #[serde(default)]
    pub title: Option<String>,
}

fn thin(v: Vec<f64>, max: usize) -> Vec<f64> {
    if v.len() <= max || max == 0 {
        return v;
    }
    let step = v.len().div_ceil(max);
    v.into_iter().step_by(step).collect()
}

pub fn plot(ctx: &Ctx, req: PlotRequest) -> Result<OpOutput> {
    let need = |o: &Option<String>, p: &str| o.clone().ok_or_else(|| Error::invalid(p, "This plot kind needs this field."));
    let title = req.title.clone().unwrap_or_default();
    let (svg, data_ref, desc) = match req.kind {
        PlotKind::Imf => {
            let imf = req.imf.build()?;
            let m: Vec<f64> = (0..400).map(|i| 10f64.powf(-2.0 + 4.1 * i as f64 / 399.0)).collect();
            let y: Vec<f64> = m.iter().map(|x| imf.raw(*x)).collect();
            let s = artpop_io::preview::render_svg(
                &[Series { x: &m, y: &y, label: imf.name.clone(), color: "#1f77b4", line: true }],
                "initial mass [Msun]",
                "dN/dm (raw)",
                &title,
                false,
                true,
                true,
            )?;
            (s, Value::Null, "imf")
        }
        PlotKind::Spatial => {
            let id = need(&req.artifact_id, "/artifact_id")?;
            let s = load_source(ctx, &id, "/artifact_id")?;
            let mask = source_mask(ctx, &s, &req.selection, "/selection")?;
            let pick = |v: &[f64]| -> Vec<f64> {
                thin(v.iter().enumerate().filter(|(i, _)| mask.as_ref().is_none_or(|m| m[*i])).map(|(_, x)| *x).collect(), req.max_points)
            };
            let (x, y) = (pick(&s.x), pick(&s.y));
            let svg = artpop_io::preview::render_svg(
                &[Series { x: &x, y: &y, label: "stars".into(), color: "#222222", line: false }],
                "x [pixel]",
                "y [pixel]",
                &title,
                false,
                false,
                false,
            )?;
            (svg, json!(id), "spatial")
        }
        PlotKind::Cmd | PlotKind::Hr => {
            let id = need(&req.artifact_id, "/artifact_id")?;
            let kind = ctx.store().load(&id, "/artifact_id", &["population", "isochrone"])?.manifest.kind;
            let (x, y, xl, yl, invert) = if kind == "population" {
                let p = load_population(ctx, &id, "/artifact_id")?;
                let mask = population_mask(ctx, &p, &req.selection, "/selection")?;
                let keep = |v: Vec<f64>| -> Vec<f64> {
                    thin(v.into_iter().enumerate().filter(|(i, _)| mask.as_ref().is_none_or(|m| m[*i])).map(|(_, x)| x).collect(), req.max_points)
                };
                if req.kind == PlotKind::Cmd {
                    let (b, r) = (need(&req.blue, "/blue")?, need(&req.red, "/red")?);
                    let band = req.band.clone().unwrap_or_else(|| r.clone());
                    let bb = population_numeric(&p, &b, req.magnitude_frame, "/blue")?;
                    let rr = population_numeric(&p, &r, req.magnitude_frame, "/red")?;
                    let mm = population_numeric(&p, &band, req.magnitude_frame, "/band")?;
                    (keep(bb.iter().zip(&rr).map(|(a, c)| a - c).collect()), keep(mm), format!("{b} - {r}"), band, true)
                } else {
                    (
                        keep(population_numeric(&p, "log_Teff", req.magnitude_frame, "/artifact_id")?),
                        keep(population_numeric(&p, "log_L", req.magnitude_frame, "/artifact_id")?),
                        "log Teff".into(),
                        "log L".into(),
                        false,
                    )
                }
            } else {
                let iso = load_isochrone(ctx, &id, "/artifact_id")?;
                let col = |n: &str, p: &str| iso.column(n).map(|c| c.to_vec()).ok_or_else(|| Error::invalid(p, format!("Isochrone has no column '{n}'.")));
                if req.kind == PlotKind::Cmd {
                    let (b, r) = (need(&req.blue, "/blue")?, need(&req.red, "/red")?);
                    let band = req.band.clone().unwrap_or_else(|| r.clone());
                    let (bb, rr, mm) = (col(&b, "/blue")?, col(&r, "/red")?, col(&band, "/band")?);
                    (bb.iter().zip(&rr).map(|(a, c)| a - c).collect(), mm, format!("{b} - {r}"), band, true)
                } else {
                    (col("log_Teff", "/artifact_id")?, col("log_L", "/artifact_id")?, "log Teff".into(), "log L".into(), false)
                }
            };
            let line = kind == "isochrone";
            let svg = artpop_io::preview::render_svg(
                &[Series { x: &x, y: &y, label: kind.clone(), color: "#1f77b4", line }],
                &xl,
                &yl,
                &title,
                invert,
                false,
                false,
            )?;
            // HR diagrams conventionally plot Teff decreasing to the right.
            let svg = if req.kind == PlotKind::Hr { svg.replacen("<svg ", "<svg data-x-axis=\"log Teff\" ", 1) } else { svg };
            (svg, json!(id), if req.kind == PlotKind::Cmd { "cmd" } else { "hr" })
        }
    };
    let meta = json!({ "kind": desc, "data": data_ref, "media_type": "image/svg+xml", "max_points": req.max_points });
    let r = ctx.put(
        "plot",
        meta,
        vec![Member::file("svg", svg.into_bytes(), "image/svg+xml")],
        data_ref.as_str().map(|s| vec![s.to_string()]).unwrap_or_default(),
    )?;
    Ok(OpOutput::new(json!({ "plot_artifact_id": r.artifact_id, "kind": desc })).with(r))
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::codec::SmoothComponent;
    use artpop_core::spatial::{Model, VerticalProfile};

    /// `auto` that loses the device after its first block reports a mixed component; before it, plain CPU light.
    #[test]
    fn auto_reports_the_backend_that_ran_when_the_gpu_fails() {
        if artpop_core::spatial::gpu::adapter().is_err() {
            return;
        }
        let (width, height) = (96, 256);
        let store = crate::store::Store::new(std::env::temp_dir().join("artpop-unused-store"));
        let geometry = Geometry { width, height, pixel_scale_arcsec: Some(1.0), coordinates: Coordinates::PixelCentersV1 };
        let component = SmoothComponent {
            component_id: 0,
            label: "disk".into(),
            profile: SmoothProfile::Disk {
                scale_radius_arcsec: 400.0,
                scale_height_arcsec: 90.0,
                inclination_deg: 60.0,
                theta_rad: 0.4,
                vertical_profile: VerticalProfile::Sech2,
            },
            integrate_pixels: true,
            shape: Model::Disk {
                x0: 48.2,
                y0: 127.6,
                amplitude: 1.0,
                scale_radius: 400.0,
                scale_height: 90.0,
                inclination_deg: 60.0,
                theta: 0.4,
                vertical_profile: VerticalProfile::Sech2,
            },
            apparent_mag: [("i".to_string(), Some(12.0))].into_iter().collect(),
            dust: None,
        };
        let render = |requested: Backend, fault| {
            let backend = SmoothBackend { fault, ..SmoothBackend::new(requested) };
            let mut image = Image::new(width, height, vec![0.0; width * height]).unwrap();
            let diag = render_smooth_components(
                &backend,
                &store,
                std::slice::from_ref(&component),
                &geometry,
                "i",
                None,
                &SmoothUnits::Flux { zpt: 27.0 },
                &mut image,
            );
            (diag, image.data, backend.fallback.into_inner().unwrap())
        };
        let (cpu, cpu_image, _) = render(Backend::Cpu, None);
        let cpu = cpu.unwrap();
        let (gpu, gpu_image, note) = render(Backend::Gpu, Some((64, usize::MAX)));
        assert_eq!((gpu.unwrap()[0]["backend"]["kind"].as_str(), note), (Some("gpu"), None));
        let (mixed, image, note) = render(Backend::Auto, Some((64, 1)));
        let mixed = mixed.unwrap();
        assert_eq!(mixed[0]["backend"], json!({ "kind": "mixed", "precision": "f32", "gpu_rows": 64, "cpu_rows": 192 }));
        assert_eq!(note.as_deref(), Some("Injected failure."));
        assert_eq!(image[..64 * width], gpu_image[..64 * width]);
        assert_eq!(image[64 * width..], cpu_image[64 * width..]);
        let sum: f64 = image.iter().sum();
        assert!((mixed[0]["captured_in_frame"].as_f64().unwrap() / sum - 1.0).abs() < 1e-12);
        // Nothing ran on the GPU: the CPU's image and metadata.
        let (none, image, note) = render(Backend::Auto, Some((64, 0)));
        assert_eq!((none.unwrap(), image), (cpu, cpu_image));
        assert!(note.is_some());
        assert_eq!(render(Backend::Gpu, Some((64, 1))).0.unwrap_err().message, "Injected failure.");
    }
}
