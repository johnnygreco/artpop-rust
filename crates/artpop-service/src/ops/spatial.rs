//! Spatial model evaluation, probability-grid construction, and sampling.

use crate::codec::{image_member, positions_bundle, read_image};
use crate::ops::dust::Backend;
use crate::ops::source::{SpatialModelSpec, sample_spatial};
use crate::store::Member;
use crate::types::{ArtifactInput, Geometry, Quantity};
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::image::Image;
use artpop_core::spatial::{self, CategoricalMethod, Model, OutsidePolicy, WeightGrid};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridSpec {
    pub width: usize,
    pub height: usize,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluateRequest {
    /// Model in pixel units.
    pub model: Model,
    #[serde(default)]
    #[serde(rename = "x_pixels")]
    pub x: Vec<f64>,
    #[serde(default)]
    #[serde(rename = "y_pixels")]
    pub y: Vec<f64>,
    /// Evaluate on integer pixels of this grid and store an image artifact.
    #[serde(default)]
    pub grid: Option<GridSpec>,
}

pub fn evaluate(ctx: &Ctx, req: EvaluateRequest) -> Result<OpOutput> {
    let m = req.model.prepare()?;
    if let Some(g) = &req.grid {
        let p = spatial::checked_pixels(g.width, g.height, ctx.config().limits.max_image_pixels)?;
        let mut data = Vec::with_capacity(p);
        for y in 0..g.height {
            for x in 0..g.width {
                data.push(m.eval(x as f64, y as f64));
            }
        }
        let img = Image::new(g.width, g.height, data)?;
        let (min, max) = img.min_max();
        let r = ctx.put(
            "image",
            json!({ "width": g.width, "height": g.height, "unit": "model", "model": req.model, "sum": img.sum() }),
            vec![image_member("image", &img, "model")],
            vec![],
        )?;
        return Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "sum": img.sum(), "min": min, "max": max })).with(r));
    }
    if req.x.len() != req.y.len() || req.x.is_empty() {
        return Err(Error::new(ErrorCode::ShapeMismatch, "Give equal-length, nonempty x and y (or a grid).").at("/x_pixels"));
    }
    if req.x.len() > ctx.config().limits.max_inline_values {
        return Err(Error::new(ErrorCode::ResourceLimit, "Too many points for an inline request; use grid.").at("/x_pixels"));
    }
    let v: Vec<Value> = req.x.iter().zip(&req.y).map(|(x, y)| artpop_core::error::finite_or_null(m.eval(*x, *y))).collect();
    Ok(OpOutput::new(json!({ "values": v })))
}

fn cdf() -> CategoricalMethod {
    CategoricalMethod::Cdf
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridBuildRequest {
    /// Row-major weights `weights_yx[y][x]` (up to `max_inline_values` cells; grids can be smaller than the target image frame and placed anywhere via `offset_pixels`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_yx: Option<Vec<Vec<f64>>>,
    /// Weights from an image artifact (e.g. `spatial.evaluate` or an imported FITS; can be a compact sub-frame cutout placed with `offset_pixels`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_image: Option<ArtifactInput>,
    /// Model in pixel units evaluated at integer pixels of the grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<Model>,
    pub width: usize,
    pub height: usize,
    /// Default categorical sampler stored with the grid.
    #[serde(default = "cdf")]
    pub sampler: CategoricalMethod,
    /// Where a Sérsic, spiral or disk `model` is evaluated: `cpu` (canonical f64), `gpu` (f32) or `auto`.
    #[serde(default, skip_serializing_if = "Backend::is_cpu")]
    pub backend: Backend,
}

/// Evaluate a model grid; also describes the backend when the GPU evaluated any of it.
fn model_grid(ctx: &Ctx, model: &Model, req: &GridBuildRequest) -> Result<(WeightGrid, Option<Value>)> {
    #[cfg(feature = "gpu")]
    if let (gpu @ 1.., cpu) = spatial::gpu::grid_terms(model)?
        && (req.backend == Backend::Gpu || (req.backend == Backend::Auto && spatial::gpu::grid_worthwhile(model, req.width * req.height)))
    {
        match spatial::gpu::weight_grid(model, req.width, req.height, ctx.exec.max_grid_pixels) {
            Ok(g) => {
                let backend = match cpu {
                    0 => json!({ "kind": "gpu", "precision": "f32" }),
                    _ => json!({ "kind": "mixed", "precision": "f32", "gpu_terms": gpu, "cpu_terms": cpu }),
                };
                return Ok((g, Some(backend)));
            }
            Err(e) if req.backend == Backend::Auto => ctx.warn("GPU_UNAVAILABLE", format!("GPU model evaluation failed, using the CPU: {}", e.message)),
            Err(e) => return Err(e),
        }
    }
    Ok((WeightGrid::from_model(model, req.width, req.height, ctx.exec.max_grid_pixels)?, None))
}

pub fn load_grid_from_store(store: &crate::store::Store, id: &str, pointer: &str) -> Result<(WeightGrid, Value)> {
    let l = store.load(id, pointer, &["spatial_grid"])?;
    let g = read_grid(&l)?;
    Ok((g, l.manifest.metadata.clone()))
}

pub(super) fn checked_grid(
    ctx: &Ctx,
    id: &str,
    pointer: &str,
    sampler: Option<CategoricalMethod>,
    count: Option<usize>,
    budget: u64,
) -> Result<(crate::store::Loaded, CategoricalMethod, u64)> {
    let l = ctx.store().load(id, pointer, &["spatial_grid"])?;
    let method = sampler.unwrap_or(l.meta("sampler")?);
    let (w, h) = (l.meta("width")?, l.meta("height")?);
    let sampled = count.is_some_and(|n| n > 0);
    let bytes = crate::recipe::grid_bytes(w, h, sampled.then_some(method), ctx.exec.max_grid_pixels, budget).map_err(|e| e.at(pointer))?;
    let bytes = if count.is_none() { bytes.saturating_add(method.working_bytes(w * h)) } else { bytes };
    Ok((l, method, bytes))
}

pub(super) fn read_grid(l: &crate::store::Loaded) -> Result<WeightGrid> {
    let img = read_image(l, "weights")?;
    WeightGrid::from_weights(img.width, img.height, img.data)
}

pub fn grid_build(ctx: &Ctx, req: GridBuildRequest) -> Result<OpOutput> {
    let given = [req.weights_yx.is_some(), req.weights_image.is_some(), req.model.is_some()].iter().filter(|b| **b).count();
    if given != 1 {
        return Err(Error::invalid("", "Give exactly one of weights_yx, weights_image, or model."));
    }
    spatial::checked_pixels(req.width, req.height, ctx.exec.max_grid_pixels)?;
    req.backend.check("/backend")?;
    let mut backend = None;
    let grid = if let Some(rows) = &req.weights_yx {
        if rows.len() != req.height || rows.iter().any(|r| r.len() != req.width) {
            return Err(Error::new(ErrorCode::ShapeMismatch, format!("weights_yx must have {} rows of {} values.", req.height, req.width)).at("/weights_yx"));
        }
        if req.width * req.height > ctx.config().limits.max_inline_values {
            return Err(Error::new(ErrorCode::ResourceLimit, "Inline weights are too large; use weights_image.").at("/weights_yx"));
        }
        WeightGrid::from_weights(req.width, req.height, rows.iter().flatten().copied().collect()).map_err(|e| e.under("/weights_yx"))?
    } else if let Some(a) = &req.weights_image {
        let l = ctx.store().load(&a.artifact_id, "/weights_image/artifact_id", &["image"])?;
        let img = read_image(&l, "image")?;
        if img.width != req.width || img.height != req.height {
            return Err(Error::new(ErrorCode::ShapeMismatch, "Image shape differs from width/height.").at("/weights_image"));
        }
        WeightGrid::from_weights(img.width, img.height, img.data)?
    } else {
        let (g, b) = model_grid(ctx, req.model.as_ref().unwrap(), &req).map_err(|e| e.under("/model"))?;
        backend = b;
        g
    };
    let img = Image::new(grid.width, grid.height, grid.weights.clone())?;
    let mut meta = json!({
        "width": grid.width,
        "height": grid.height,
        "total_weight": grid.total,
        "positive_cells": grid.positive_cells,
        "sampler": req.sampler,
        "layout": "row-major weights[y][x]",
        "model": req.model,
    });
    if let Some(b) = &backend {
        meta["backend"] = b.clone();
    }
    let inputs = req.weights_image.iter().map(|a| a.artifact_id.clone()).collect();
    let shape = vec![img.height, img.width];
    let r = ctx.put("spatial_grid", meta, vec![Member::f64_owned("weights", img.data, shape, None)], inputs)?;
    let mut result = json!({ "spatial_grid_artifact_id": r.artifact_id, "width": grid.width, "height": grid.height, "total_weight": grid.total, "positive_cells": grid.positive_cells, "bytes": grid.weights.len() * 8 });
    if let Some(b) = backend {
        result["backend"] = b;
    }
    Ok(OpOutput::new(result).with(r))
}

fn error_outside() -> OutsidePolicy {
    OutsidePolicy::RetainMarked
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleRequest {
    /// A stored probability grid...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<ArtifactInput>,
    /// ...or a distribution (sersic, plummer, uniform) in physical units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution: Option<SpatialModelSpec>,
    /// Distance for physical distributions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<Quantity>,
    pub count: u64,
    pub geometry: Geometry,
    /// Shift `[dx, dy]` in pixels relative to the frame model center (`((width - 1)/2, (height - 1)/2)`
    /// for `pixel-centers-v1`, or `(width/2, height/2)` for `artpop-0.1.2`); `+x` points right and `+y`
    /// points upward in `origin: "lower"` images (increasing row index).
    #[serde(default)]
    pub offset_pixels: [f64; 2],
    #[serde(default = "error_outside")]
    pub outside: OutsidePolicy,
    /// Override the grid's stored sampler.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<CategoricalMethod>,
}

pub fn sample(ctx: &Ctx, req: SampleRequest) -> Result<OpOutput> {
    req.geometry.validate("/geometry", u64::MAX)?;
    if req.count == 0 || req.count > ctx.exec.max_stars {
        return Err(Error::new(ErrorCode::ResourceLimit, "count must be between 1 and execution.max_stars.").at("/count"));
    }
    if req.offset_pixels.iter().any(|v| !v.is_finite()) {
        return Err(Error::nonfinite("/offset_pixels", "Offsets must be finite."));
    }
    let seed = ctx.seed()?;
    let n = req.count as usize;
    let offset = (req.offset_pixels[0], req.offset_pixels[1]);
    // Build a compact self-contained PositionsRecipe for Uniform, Plummer,
    // Sersic, and Grid distributions (validating outside policy & computing
    // exact retained/outside counts in O(1) RAM without writing 160+ MB to disk).
    let (recipe_opt, grid_opt, meta, inputs): (Option<crate::recipe::PositionsRecipe>, Option<WeightGrid>, Value, Vec<String>) =
        match (&req.grid, &req.distribution) {
            (Some(g), None) => {
                let (l, method, _) = checked_grid(ctx, &g.artifact_id, "/grid/artifact_id", req.sampler, Some(n), ctx.exec.max_memory_bytes)?;
                let grid = read_grid(&l)?;
                let rec = crate::recipe::PositionsRecipe::Grid {
                    seed_hex: seed.to_hex(),
                    stage: "spatial.sample".into(),
                    keys: vec![g.artifact_id.clone()],
                    count: n,
                    grid_width: grid.width,
                    grid_height: grid.height,
                    sampler: method,
                    offset: req.offset_pixels,
                    outside: req.outside,
                };
                let m = json!({ "kind": "grid", "grid_artifact_id": g.artifact_id, "sampler": method, "grid_shape": [grid.width, grid.height] });
                (Some(rec), Some(grid), m, vec![g.artifact_id.clone()])
            }
            (None, Some(d)) => {
                let dist = req.distance.as_ref().map(|q| crate::units::length_pc(q, "/distance")).transpose()?;
                let (rec, grid_w, _, _, m) = crate::ops::source::build_spatial_recipe(
                    ctx,
                    d,
                    Some(n),
                    &req.geometry,
                    offset,
                    req.outside,
                    dist,
                    seed,
                    Some("spatial.sample"),
                    &["distribution"],
                    ctx.exec.max_memory_bytes,
                )?;
                (rec, grid_w, m, vec![])
            }
            _ => return Err(Error::invalid("/grid", "Give exactly one of grid or distribution.")),
        };

    if let Some(recipe) = recipe_opt {
        let prep = recipe.prepare(grid_opt.as_ref(), ctx.exec.max_grid_pixels)?;
        let (inside, outside) = recipe.count_and_validate(&prep, &req.geometry)?;
        let retained = if req.outside == OutsidePolicy::Drop { inside } else { n };
        if outside > 0 && req.outside != OutsidePolicy::Error {
            ctx.warn("STARS_OUTSIDE_FRAME", format!("{outside} of {n} positions fall outside the frame (policy {:?}).", req.outside));
        }
        let mut m = meta.clone();
        m["outside_policy"] = json!(req.outside);
        m["offset_pixels"] = json!(req.offset_pixels);
        let (bm, members) = crate::recipe::positions_recipe_bundle(&recipe, &req.geometry, n as u64, retained, outside as u64, m, grid_opt.as_ref());
        let r = ctx.put("positions", bm, members, inputs)?;
        return Ok(OpOutput::new(
            json!({ "positions_artifact_id": r.artifact_id, "generated": n, "retained": retained, "outside": outside, "sampling": meta }),
        )
        .with(r));
    }

    // Fallback (e.g. SpatialModelSpec::Positions referenced inside distribution).
    let d = req.distribution.as_ref().unwrap();
    let dist = req.distance.as_ref().map(|q| crate::units::length_pc(q, "/distance")).transpose()?;
    let (positions, _, _, meta) =
        sample_spatial(ctx, d, n, &req.geometry, offset, req.outside, dist, Some(spatial::Draws { seed, stage: "spatial.sample", keys: &["distribution"] }))?;
    if positions.outside_count() > 0 && req.outside != OutsidePolicy::Error {
        ctx.warn(
            "STARS_OUTSIDE_FRAME",
            format!("{} of {} positions fall outside the frame (policy {:?}).", positions.outside_count(), positions.generated, req.outside),
        );
    }
    let mut m = meta.clone();
    m["outside_policy"] = json!(req.outside);
    m["offset_pixels"] = json!(req.offset_pixels);
    let (generated, retained, outside) = (positions.generated, positions.x.len(), positions.outside_count());
    let (bm, members) = positions_bundle(positions, &req.geometry, m);
    let r = ctx.put("positions", bm, members, inputs)?;
    Ok(OpOutput::new(json!({ "positions_artifact_id": r.artifact_id, "generated": generated, "retained": retained, "outside": outside, "sampling": meta }))
        .with(r))
}
