//! Dust: per-pixel line-of-sight extinction distributions applied to sources.
//!
//! `dust.map-build` turns per-level light images into a compact `dust_map` artifact
//! ([`artpop_core::dust::DustMap`]). `source.build` takes `dust: {map, extinction_law}`; every resolved
//! star then draws its own `A_V` from its pixel's distribution and smooth light is dimmed by the pixel's
//! mean transmission, so resolved and unresolved light see the same dust.

use crate::codec::read_image;
use crate::store::{Member, Store};
use crate::types::ArtifactInput;
use crate::{Ctx, OpOutput};
use artpop_core::dust::DustMap;
use artpop_core::error::{Error, ErrorCode, Result};
use indexmap::IndexMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;

pub const KIND: &str = "dust_map";

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MapBuildRequest {
    /// Extinction levels `A_V,k` in magnitudes, strictly increasing (2 to 64 levels).
    pub av_levels: Vec<f64>,
    /// One image artifact per level: the light (any linear unit) that sits behind `A_V,k`, e.g. FITS planes
    /// imported with `artifact.import`. Images must share the source frame's width and height.
    pub light_images: Vec<ArtifactInput>,
}

/// Checks shared by `dust.map-build` and `system.validate`: level and image counts, image shapes (from metadata,
/// without reading pixels) and the memory the build needs. Returns the frame size.
pub fn map_preflight(ctx: &Ctx, req: &MapBuildRequest) -> Result<(usize, usize)> {
    if !(2..=64).contains(&req.av_levels.len()) {
        return Err(Error::invalid("/av_levels", "Give 2 to 64 extinction levels."));
    }
    if req.light_images.len() != req.av_levels.len() {
        return Err(Error::new(ErrorCode::ShapeMismatch, "Give one light image per extinction level.").at("/light_images"));
    }
    DustMap::from_parts(1, 1, req.av_levels.clone(), 0, 0, vec![]).map_err(|e| e.under("/av_levels"))?;
    let mut shape = None;
    for (k, a) in req.light_images.iter().enumerate() {
        let p = format!("/light_images/{k}");
        let l = ctx.store().load(&a.artifact_id, &p, &["image"])?;
        let wh: (usize, usize) = (l.meta("width").map_err(|e| e.at(&p))?, l.meta("height").map_err(|e| e.at(&p))?);
        match shape {
            None => shape = Some(wh),
            Some(s) if s != wh => {
                return Err(Error::new(ErrorCode::ShapeMismatch, "All light images must have the same shape.").at(&p));
            }
            _ => {}
        }
    }
    let (w, h) = shape.expect("at least two images");
    let cells = artpop_core::spatial::checked_pixels(w, h, ctx.config().limits.max_image_pixels)? as u64;
    let nl = req.av_levels.len() as u64;
    // Every plane in f64 plus the quantized map.
    require_memory(ctx, cells * nl * 8 + cells * nl, "the light planes and the dust map")?;
    Ok((w, h))
}

/// `RESOURCE_LIMIT` unless `bytes` fits in `execution.max_memory_bytes`.
pub(super) fn require_memory(ctx: &Ctx, bytes: u64, what: &str) -> Result<()> {
    let budget = ctx.exec.max_memory_bytes;
    if bytes > budget {
        return Err(Error::new(ErrorCode::ResourceLimit, format!("Holding {what} needs {bytes} bytes, more than execution.max_memory_bytes ({budget})."))
            .with_details(json!({ "required_bytes": bytes, "available_bytes": budget })));
    }
    Ok(())
}

pub fn map_build(ctx: &Ctx, req: MapBuildRequest) -> Result<OpOutput> {
    let (w, h) = map_preflight(ctx, &req)?;
    let mut planes = Vec::with_capacity(req.light_images.len());
    for (k, a) in req.light_images.iter().enumerate() {
        let p = format!("/light_images/{k}");
        let l = ctx.store().load(&a.artifact_id, &p, &["image"])?;
        let img = read_image(&l, "image").map_err(|e| e.at(&p))?;
        if img.width != w || img.height != h {
            return Err(Error::new(ErrorCode::ShapeMismatch, "All light images must have the same shape.").at(&p));
        }
        planes.push(img);
    }
    let views: Vec<&[f64]> = planes.iter().map(|p| p.data.as_slice()).collect();
    let map = DustMap::from_light_planes(w, h, &req.av_levels, &views).map_err(|e| e.under("/light_images"))?;
    let totals: Vec<f64> = planes.iter().map(|p| p.data.iter().sum()).collect();
    let all: f64 = totals.iter().sum();
    let light_fraction: Vec<f64> = totals.iter().map(|t| if all > 0.0 { t / all } else { 0.0 }).collect();
    let summary = summarize(&map);
    let meta = json!({
        "width": w,
        "height": h,
        "av_levels": map.levels,
        "row_start": map.row_start,
        "rows": map.rows,
        "layout": "fractions[row - row_start][x][level], u8 quanta summing to 255",
        "light_fraction_per_level": light_fraction,
        "summary": summary,
    });
    let inputs = req.light_images.iter().map(|a| a.artifact_id.clone()).collect();
    let nl = map.levels.len();
    let shape = vec![map.rows, w, nl];
    let r = ctx.put(KIND, meta, vec![Member::u8_owned("fractions", map.fractions, shape)], inputs)?;
    Ok(OpOutput::new(json!({
        "dust_map_artifact_id": r.artifact_id,
        "width": w,
        "height": h,
        "levels": nl,
        "dusty_rows": [map.row_start, map.row_start + map.rows],
        "light_fraction_per_level": light_fraction,
        "summary": summary,
    }))
    .with(r))
}

fn summarize(m: &DustMap) -> serde_json::Value {
    let (mut max_av, mut sum_av, mut n) = (0.0f64, 0.0f64, 0usize);
    for r in 0..m.rows {
        for x in 0..m.width {
            let a = m.pixel_mean_av(x, m.row_start + r);
            max_av = max_av.max(a);
            sum_av += a;
            n += 1;
        }
    }
    json!({ "max_pixel_mean_av": max_av, "mean_av_in_dusty_rows": if n > 0 { sum_av / n as f64 } else { 0.0 } })
}

pub fn load_map(store: &Store, id: &str, pointer: &str) -> Result<DustMap> {
    let l = store.load(id, pointer, &[KIND])?;
    let (w, h): (usize, usize) = (l.meta("width")?, l.meta("height")?);
    DustMap::from_parts(w, h, l.meta("av_levels")?, l.meta("row_start")?, l.meta("rows")?, l.u8s("fractions")?)
}

/// How `A_band / A_V` is obtained for each band of a source.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExtinctionLaw {
    /// Explicit `A_band / A_V` per band (bands without an entry are not attenuated by the map).
    Ratios { a_band_over_a_v: IndexMap<String, f64> },
    /// Cardelli, Clayton & Mathis (1989) at each filter's effective wavelength.
    Ccm89 {
        #[serde(default = "rv_mw")]
        r_v: f64,
    },
}

fn rv_mw() -> f64 {
    3.1
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DustSpec {
    /// A `dust_map` artifact from `dust.map-build`, matching the source frame.
    pub map: ArtifactInput,
    pub extinction_law: ExtinctionLaw,
}

/// Resolved dust attached to a stored source and its smooth components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DustRef {
    pub dust_map_artifact_id: String,
    /// `A_band / A_V` per source band.
    pub a_band_over_a_v: IndexMap<String, f64>,
    /// Seed of the per-star level draws (16 hex digits).
    pub seed_hex: String,
}

impl DustRef {
    pub fn ratio(&self, band: &str) -> Option<f64> {
        self.a_band_over_a_v
            .get(band)
            .or_else(|| self.a_band_over_a_v.iter().find(|(k, _)| artpop_core::filters::bands_match(k, band)).map(|(_, v)| v))
            .copied()
    }
}

/// Validate a dust spec against a source frame and its bands.
/// Check that a dust map exists and matches the source frame, from its metadata only (`system.validate`).
pub fn check_map_shape(ctx: &Ctx, spec: &DustSpec, geometry: &crate::types::Geometry) -> Result<()> {
    let l = ctx.store().load(&spec.map.artifact_id, "/dust/map/artifact_id", &[KIND])?;
    let (w, h): (usize, usize) = (l.meta("width")?, l.meta("height")?);
    if w != geometry.width || h != geometry.height {
        return Err(Error::new(ErrorCode::ShapeMismatch, format!("Dust map is {w}x{h} but the source frame is {}x{}.", geometry.width, geometry.height))
            .at("/dust/map"));
    }
    Ok(())
}

pub fn resolve(ctx: &Ctx, spec: &DustSpec, bands: &[String], geometry: &crate::types::Geometry, seed: artpop_core::rng::Seed) -> Result<(DustRef, DustMap)> {
    let map = load_map(ctx.store(), &spec.map.artifact_id, "/dust/map/artifact_id")?;
    if map.width != geometry.width || map.height != geometry.height {
        return Err(Error::new(
            ErrorCode::ShapeMismatch,
            format!("Dust map is {}x{} but the source frame is {}x{}.", map.width, map.height, geometry.width, geometry.height),
        )
        .at("/dust/map"));
    }
    let mut ratios = IndexMap::new();
    match &spec.extinction_law {
        ExtinctionLaw::Ratios { a_band_over_a_v } => {
            for (k, v) in a_band_over_a_v {
                if !v.is_finite() || *v < 0.0 {
                    return Err(Error::invalid(&format!("/dust/extinction_law/a_band_over_a_v/{k}"), "Ratios must be finite and non-negative."));
                }
            }
            let mut missing = Vec::new();
            for b in bands {
                let r = a_band_over_a_v.get(b).or_else(|| a_band_over_a_v.iter().find(|(k, _)| artpop_core::filters::bands_match(k, b)).map(|(_, v)| v));
                match r {
                    Some(r) => {
                        ratios.insert(b.clone(), *r);
                    }
                    None => missing.push(b.as_str()),
                }
            }
            if !missing.is_empty() {
                ctx.warn("DUST_BAND_UNATTENUATED", format!("No A_band/A_V ratio for bands {}; the dust map does not dim them.", missing.join(", ")));
            }
        }
        ExtinctionLaw::Ccm89 { r_v } => {
            if !(r_v.is_finite() && *r_v > 0.0) {
                return Err(Error::invalid("/dust/extinction_law/r_v", "R_V must be positive."));
            }
            for b in bands {
                let info = artpop_core::filters::catalog()
                    .get(b)
                    .ok_or_else(|| Error::invalid("/dust/extinction_law", format!("Band {b} has no catalog wavelength; give explicit ratios.")))?;
                ratios.insert(b.clone(), artpop_core::dust::ccm89(info.lam_eff_angstrom, *r_v).map_err(|e| e.under("/dust"))?);
            }
        }
    }
    Ok((DustRef { dust_map_artifact_id: spec.map.artifact_id.clone(), a_band_over_a_v: ratios, seed_hex: seed.to_hex() }, map))
}

/// A dust map loaded for rendering, with per-band level transmissions.
#[derive(Debug, Clone)]
pub struct LoadedDust {
    pub map: Arc<DustMap>,
    pub seed: u64,
    /// `A_band / A_V` per source band index (0 for unattenuated bands).
    pub ratios: Vec<f64>,
}

impl LoadedDust {
    pub fn load(store: &Store, r: &DustRef, bands: &[String]) -> Result<LoadedDust> {
        LoadedDust::from_map(r, load_map(store, &r.dust_map_artifact_id, "/source/dust")?, bands)
    }

    pub fn from_map(r: &DustRef, map: DustMap, bands: &[String]) -> Result<LoadedDust> {
        let seed = artpop_core::rng::Seed::parse(&r.seed_hex, "/source/dust/seed_hex")?.0;
        Ok(LoadedDust { map: Arc::new(map), seed, ratios: bands.iter().map(|b| r.ratio(b).unwrap_or(0.0)).collect() })
    }

    /// Add each star's drawn extinction to materialized magnitudes (`mags[band][star]`; empty bands are
    /// skipped). `index(j)` is star `j`'s generated index, the key of its draw.
    pub fn add_extinction(
        &self,
        coords: artpop_core::spatial::Coordinates,
        xs: &[f64],
        ys: &[f64],
        index: impl Fn(usize) -> u64 + Sync,
        mags: &mut [Vec<f64>],
    ) {
        use rayon::prelude::*;
        let n = xs.len();
        let levels: Vec<u8> = (0..n)
            .into_par_iter()
            .map(|j| self.map.draw_level(self.map.pixel_of(coords, xs[j], ys[j]), artpop_core::dust::star_uniform(self.seed, index(j))) as u8)
            .collect();
        for (b, col) in mags.iter_mut().enumerate() {
            if col.len() != n || self.ratios[b] == 0.0 {
                continue;
            }
            let a: Vec<f64> = self.map.levels.iter().map(|l| l * self.ratios[b]).collect();
            col.par_iter_mut().zip(levels.par_iter()).for_each(|(m, &k)| *m += a[k as usize]);
        }
    }

    /// Per-level flux factors for a band index.
    pub fn transmissions(&self, band: usize) -> Vec<f64> {
        self.map.transmissions(self.ratios[band])
    }

    /// Draw levels for stars at `(xs, ys)` with generated indices `index0..`.
    pub fn levels_into(&self, coords: artpop_core::spatial::Coordinates, xs: &[f64], ys: &[f64], index0: u64, out: &mut [u8]) {
        for (i, ((x, y), o)) in xs.iter().zip(ys).zip(out.iter_mut()).enumerate() {
            let px = self.map.pixel_of(coords, *x, *y);
            *o = self.map.draw_level(px, artpop_core::dust::star_uniform(self.seed, index0 + i as u64)) as u8;
        }
    }

    /// Multiply weights by each star's drawn transmission.
    pub fn attenuate(&self, levels: &[u8], trans: &[f64], weights: &mut [f64]) {
        for (w, &k) in weights.iter_mut().zip(levels) {
            *w *= trans[k as usize];
        }
    }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectRequest {
    pub map: ArtifactInput,
    /// Optional `A_band / A_V` to report the frame-mean transmission for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a_band_over_a_v: Option<f64>,
}

pub fn inspect(ctx: &Ctx, req: InspectRequest) -> Result<OpOutput> {
    let m = load_map(ctx.store(), &req.map.artifact_id, "/map/artifact_id")?;
    let mut out = json!({
        "width": m.width,
        "height": m.height,
        "av_levels": m.levels,
        "dusty_rows": [m.row_start, m.row_start + m.rows],
        "summary": summarize(&m),
    });
    if let Some(r) = req.a_band_over_a_v {
        let t = m.transmissions(r);
        let mut s = 0.0;
        for y in m.row_start..m.row_start + m.rows {
            for x in 0..m.width {
                s += m.pixel_transmission(x, y, &t);
            }
        }
        out["mean_transmission_in_dusty_rows"] = json!(if m.rows > 0 { s / (m.rows * m.width) as f64 } else { 1.0 });
    }
    Ok(OpOutput::new(out))
}

// ------------------------------------------------------------------ dust.los-build

fn put_map(ctx: &Ctx, map: DustMap, mut meta: serde_json::Value, inputs: Vec<String>) -> Result<crate::store::ArtifactRef> {
    let summary = summarize(&map);
    let m = meta.as_object_mut().ok_or_else(|| Error::internal("dust map metadata must be an object"))?;
    m.insert("width".into(), json!(map.width));
    m.insert("height".into(), json!(map.height));
    m.insert("av_levels".into(), json!(map.levels));
    m.insert("row_start".into(), json!(map.row_start));
    m.insert("rows".into(), json!(map.rows));
    m.insert("layout".into(), json!("fractions[row - row_start][x][level], u8 quanta summing to 255"));
    m.insert("summary".into(), summary);
    let shape = vec![map.rows, map.width, map.levels.len()];
    ctx.put(KIND, meta, vec![Member::u8_owned("fractions", map.fractions, shape)], inputs)
}

fn default_levels() -> Vec<f64> {
    vec![0.0, 0.25, 0.6, 1.0, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0]
}
/// Dust surface density per magnitude of `A_V` (Msun pc^-2 mag^-1): `N_H / A_V = 1.87e21 cm^-2 mag^-1` (Bohlin, Savage &
/// Drake 1978 with `R_V = 3.1`; Draine 2003) times `m_H` is 15.1 Msun pc^-2, and Milky Way grain models have a dust-to-H
/// mass ratio of 0.01 (Weingartner & Draine 2001; Draine & Li 2007). See docs/DUST_MODEL.md.
fn dust_per_av() -> f64 {
    0.151
}
fn sech2_kind() -> VerticalKind {
    VerticalKind::Sech2
}
fn yes() -> bool {
    true
}
fn max_steps() -> usize {
    20_000
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum VerticalKind {
    Sech2,
    Gaussian,
}

/// A stellar component (light source) of the 3-D model.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LosStar {
    /// Oblate Sérsic spheroid (Prugniel-Simien deprojection); `axis_ratio` is intrinsic (short/long).
    Sersic { label: String, effective_radius_pc: f64, sersic_index: f64, axis_ratio: f64 },
    /// Exponential disk, sech² vertical profile, optional central hole and soft outer edge.
    Disk {
        label: String,
        scale_length_pc: f64,
        scale_height_pc: f64,
        #[serde(default)]
        inner_hole_pc: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outer_edge_pc: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edge_width_pc: Option<f64>,
    },
}

/// A dust component, normalized by its total dust mass.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LosDust {
    /// Ring: two-sided Gaussian in radius around `radius_pc`.
    Ring {
        mass_msun: f64,
        radius_pc: f64,
        width_inner_pc: f64,
        width_outer_pc: f64,
        scale_height_pc: f64,
        #[serde(default = "sech2_kind")]
        vertical: VerticalKind,
        /// Rms height warp (pc).
        #[serde(default)]
        warp_pc: f64,
        #[serde(default = "yes")]
        turbulent: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spiral: Option<LosSpiral>,
    },
    /// Exponential disk with optional central hole and sharp outer edge.
    Exponential {
        mass_msun: f64,
        scale_length_pc: f64,
        scale_height_pc: f64,
        #[serde(default)]
        inner_hole_pc: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outer_edge_pc: Option<f64>,
        #[serde(default = "sech2_kind")]
        vertical: VerticalKind,
        #[serde(default)]
        warp_pc: f64,
        #[serde(default = "yes")]
        turbulent: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spiral: Option<LosSpiral>,
    },
}

/// Spiral arms imposed on a dust component, conserving its mass (the azimuthal mean density is unchanged).
/// The arm phase matches the `spiral` spatial model: give the same `scale_radius_pc`, `arms` and `pitch_deg` as the
/// stellar spiral, and the same position angle (`position_angle_deg` here, `position_angle` there), and the dust
/// arms lie on the stellar arms. A positive `phase_offset_deg` moves the lanes to the arms' inner (concave) edge.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LosSpiral {
    /// Radial scale of the arm winding (pc): the stellar spiral's `scale_radius`.
    pub scale_radius_pc: f64,
    /// Number of arms, 1-12 (default `2`).
    #[serde(default = "two_arms")]
    pub arms: usize,
    /// Pitch angle in degrees in `(2, 60]` (default `18`).
    #[serde(default = "pitch18")]
    pub pitch_deg: f64,
    /// Arm contrast in `[0, 1]`: 0 leaves the layer smooth, 1 empties the inter-arm regions (default `0.8`).
    #[serde(default = "arm_contrast")]
    pub arm_contrast: f64,
    /// Full width at half maximum of an arm as a fraction of the arm spacing, in `[0.05, 1]` (default `0.2`).
    #[serde(default = "arm_width")]
    pub arm_width_fraction: f64,
    /// Azimuthal offset of the dust arms from the stellar arm crests (deg); positive = inner edge (default `0`).
    #[serde(default)]
    pub phase_offset_deg: f64,
    /// Radius in units of `scale_radius_pc` inside which the arms fade out (`0` = disabled, default).
    #[serde(default)]
    pub arm_start_radius: f64,
}

fn two_arms() -> usize {
    2
}
fn pitch18() -> f64 {
    18.0
}
fn arm_contrast() -> f64 {
    0.8
}
fn arm_width() -> f64 {
    0.2
}

pub(super) fn spiral_arms(s: &LosSpiral, a: impl Fn(f64) -> f64, p: &str) -> Result<artpop_core::dust_los::SpiralArms> {
    if !(1..=12).contains(&s.arms) {
        return Err(Error::invalid(&format!("{p}/arms"), "Spiral arms must be between 1 and 12."));
    }
    if !(s.pitch_deg > 2.0 && s.pitch_deg <= 60.0) {
        return Err(Error::invalid(&format!("{p}/pitch_deg"), "Spiral pitch_deg must lie in (2, 60]."));
    }
    if !(0.0..=1.0).contains(&s.arm_contrast) {
        return Err(Error::invalid(&format!("{p}/arm_contrast"), "Spiral arm_contrast must lie in [0, 1]."));
    }
    if !(0.05..=1.0).contains(&s.arm_width_fraction) {
        return Err(Error::invalid(&format!("{p}/arm_width_fraction"), "Spiral arm_width_fraction must lie in [0.05, 1]."));
    }
    if !(s.arm_start_radius >= 0.0 && s.arm_start_radius.is_finite() && s.phase_offset_deg.is_finite()) {
        return Err(Error::invalid(&format!("{p}/arm_start_radius"), "Spiral arm_start_radius must be non-negative and phase_offset_deg finite."));
    }
    let scale = a(positive(s.scale_radius_pc, &format!("{p}/scale_radius_pc"))?);
    Ok(artpop_core::dust_los::SpiralArms::new(
        s.arms as f64,
        s.pitch_deg,
        scale,
        s.phase_offset_deg.to_radians(),
        s.arm_width_fraction,
        s.arm_contrast,
        s.arm_start_radius * scale,
    ))
}

/// Turbulence forcing parameter `b`: 1/3 solenoidal to 1 compressive; 0.4 is a natural mixture (Federrath et al. 2010)
/// and close to the 0.48 measured in Taurus (Brunt 2010).
fn forcing() -> f64 {
    0.4
}
/// 3-D density power-spectrum index: between dust emission (2.7, Miville-Deschenes et al. 2010) and SMC HI density
/// (3.3, Stanimirovic & Lazarian 2001); 3 gives each octave equal variance.
fn beta() -> f64 {
    3.0
}
fn elong() -> f64 {
    8.0
}
fn shear_age() -> f64 {
    30.0
}
fn core_pc() -> f64 {
    1000.0
}
fn seed7() -> u64 {
    7
}

/// Supersonic turbulence: log-normal density with `sigma² = ln(1 + b² M²)` (Padoan, Nordlund & Jones 1997; Federrath et al. 2008), octaves from the outer to the inner
/// scale on a `k^-spectral_index` spectrum, stretched `elongation` times along the azimuthal field and wound up by
/// a flat rotation curve with a solid-body core for `shear_age_myr`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LosTurbulence {
    pub mach: f64,
    #[serde(default = "forcing")]
    pub forcing: f64,
    pub outer_scale_pc: f64,
    pub inner_scale_pc: f64,
    #[serde(default = "beta")]
    pub spectral_index: f64,
    #[serde(default = "elong")]
    pub elongation: f64,
    #[serde(default = "shear_age")]
    pub shear_age_myr: f64,
    pub rotation_speed_kms: f64,
    #[serde(default = "core_pc")]
    pub rotation_core_pc: f64,
    #[serde(default = "seed7")]
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Canonical f64 result on all CPU cores.
    #[default]
    Cpu,
    /// f32 GPU kernel (needs a build with `--features gpu`); fails if no GPU is available.
    Gpu,
    /// GPU when built in and available, otherwise CPU.
    Auto,
}

impl Backend {
    pub(crate) fn is_cpu(&self) -> bool {
        *self == Backend::Cpu
    }

    /// Reject an explicit `gpu` at `pointer` in builds without the feature.
    pub(crate) fn check(self, pointer: &str) -> Result<()> {
        if self == Backend::Gpu && cfg!(not(feature = "gpu")) {
            return Err(Error::invalid(pointer, "This build has no GPU support; rebuild artpop-rust with `--features gpu` or use backend cpu/auto."));
        }
        Ok(())
    }

    /// [`Backend::check`], and that an explicit `gpu` finds a working device. Run it while planning, before anything is stored.
    pub(crate) fn preflight(self, pointer: &str) -> Result<()> {
        self.check(pointer)?;
        #[cfg(feature = "gpu")]
        if self == Backend::Gpu {
            artpop_core::spatial::gpu::adapter().map_err(|e| e.at(pointer))?;
        }
        Ok(())
    }

    /// Check the backend fields of a resolved request for `system.validate` and `system.estimate`.
    pub(crate) fn check_request(request: &serde_json::Value) -> Result<()> {
        if request["backend"] == "gpu" {
            Backend::Gpu.check("/request/backend")?;
        }
        if request["smooth_backend"] == "gpu" {
            Backend::Gpu.preflight("/request/smooth_backend")?;
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LosBuildRequest {
    pub geometry: crate::types::Geometry,
    pub distance: crate::types::Quantity,
    /// Galaxy centre relative to the frame model centre, pixels.
    #[serde(default)]
    pub offset_pixels: [f64; 2],
    pub inclination_deg: f64,
    /// Major axis counterclockwise from +x.
    #[serde(default)]
    pub position_angle_deg: f64,
    pub stars: Vec<LosStar>,
    pub dust: Vec<LosDust>,
    /// Dust surface density per magnitude of face-on `A_V` (Milky Way dust, `R_V = 3.1`).
    #[serde(default = "dust_per_av")]
    pub dust_per_av_msun_pc2: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<LosTurbulence>,
    /// Horizontal scale of ring warps (pc), default the first ring's outer width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warp_scale_pc: Option<f64>,
    #[serde(default = "default_levels")]
    pub av_levels: Vec<f64>,
    /// Step along the line of sight inside the thin layers (pc). The default resolves every scale height, scale length,
    /// ring width, hole and edge the sight line crosses at this inclination, the bulge radius and the turbulence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_pc: Option<f64>,
    #[serde(default = "max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub backend: Backend,
}

pub(super) fn positive(v: f64, p: &str) -> Result<f64> {
    if v.is_finite() && v > 0.0 { Ok(v) } else { Err(Error::invalid(p, "Must be positive and finite.")) }
}

pub(super) fn non_negative(v: f64, p: &str) -> Result<f64> {
    if v.is_finite() && v >= 0.0 { Ok(v) } else { Err(Error::invalid(p, "Must be non-negative and finite.")) }
}

/// Maximum of a face-on radial dust profile (1 for rings and plain exponentials; lower with a central hole).
fn profile_peak(shape: &artpop_core::dust_los::DustShape, rmax: f64) -> f64 {
    let f = |r: f64| artpop_core::dust_los::dust_radial(shape, r);
    let n = 4000;
    let (mut best, mut at) = (f(0.0), 0usize);
    for i in 1..=n {
        let v = f(rmax * i as f64 / n as f64);
        if v > best {
            (best, at) = (v, i);
        }
    }
    // Golden-section refinement between the neighbouring samples.
    let (mut lo, mut hi) = (rmax * at.saturating_sub(1) as f64 / n as f64, rmax * (at + 1).min(n) as f64 / n as f64);
    for _ in 0..80 {
        let (m1, m2) = (hi - 0.618_033_988_75 * (hi - lo), lo + 0.618_033_988_75 * (hi - lo));
        if f(m1) < f(m2) { lo = m1 } else { hi = m2 }
    }
    best.max(f(0.5 * (lo + hi)))
}

/// Convert a request into the core model (arcsec units) and report derived quantities.
pub fn los_model(req: &LosBuildRequest) -> Result<(artpop_core::dust_los::LosModel, serde_json::Value)> {
    use artpop_core::dust_los::*;
    let dist = positive(crate::units::length_pc(&req.distance, "/distance")?, "/distance")?;
    let pc_per_as = dist * std::f64::consts::PI / 648000.0;
    let a = |pc: f64| pc / pc_per_as;
    let ps = req.geometry.pixel_scale("/geometry")?;
    let (cx, cy) = req.geometry.coordinates.model_center(req.geometry.width, req.geometry.height);
    let half = if req.geometry.coordinates == artpop_core::spatial::Coordinates::ArtPop012 { 0.5 } else { 0.0 };
    let inc = req.inclination_deg;
    if !(0.0..=90.0).contains(&inc) {
        return Err(Error::invalid("/inclination_deg", "Inclination must be between 0 and 90 degrees."));
    }
    let vert = |v: VerticalKind| if v == VerticalKind::Sech2 { Vertical::Sech2 } else { Vertical::Gaussian };
    let mut stars = Vec::new();
    for (k, s) in req.stars.iter().enumerate() {
        let p = format!("/stars/{k}");
        stars.push(match *s {
            LosStar::Sersic { effective_radius_pc, sersic_index, axis_ratio, .. } => {
                if !(0.2..=12.0).contains(&sersic_index) || !(axis_ratio > 0.0 && axis_ratio <= 1.0) {
                    return Err(Error::invalid(&p, "Sersic index must be 0.2-12 and axis ratio in (0, 1]."));
                }
                StarComponent::Sersic { re: a(positive(effective_radius_pc, &p)?), n: sersic_index, q: axis_ratio }
            }
            LosStar::Disk { scale_length_pc, scale_height_pc, inner_hole_pc, outer_edge_pc, edge_width_pc, .. } => {
                let edge = outer_edge_pc.map(|e| positive(e, &format!("{p}/outer_edge_pc"))).transpose()?;
                let width = edge_width_pc.map(|e| positive(e, &format!("{p}/edge_width_pc"))).transpose()?;
                StarComponent::Disk {
                    scale_length: a(positive(scale_length_pc, &format!("{p}/scale_length_pc"))?),
                    scale_height: a(positive(scale_height_pc, &format!("{p}/scale_height_pc"))?),
                    hole: a(non_negative(inner_hole_pc, &format!("{p}/inner_hole_pc"))?),
                    edge: edge.map_or(f64::INFINITY, a),
                    edge_width: a(width.unwrap_or(0.03 * edge.unwrap_or(0.0)).max(scale_height_pc)),
                }
            }
        });
    }
    let mut dust = Vec::new();
    let mut masses = Vec::new();
    for (k, d) in req.dust.iter().enumerate() {
        let p = format!("/dust/{k}");
        let (mass, shape, h, v, warp, turbulent, spiral) = match *d {
            LosDust::Ring { mass_msun, radius_pc, width_inner_pc, width_outer_pc, scale_height_pc, vertical, warp_pc, turbulent, spiral } => (
                mass_msun,
                DustShape::Ring { r0: a(positive(radius_pc, &p)?), s_in: a(positive(width_inner_pc, &p)?), s_out: a(positive(width_outer_pc, &p)?) },
                scale_height_pc,
                vertical,
                warp_pc,
                turbulent,
                spiral,
            ),
            LosDust::Exponential { mass_msun, scale_length_pc, scale_height_pc, inner_hole_pc, outer_edge_pc, vertical, warp_pc, turbulent, spiral } => (
                mass_msun,
                DustShape::Exponential {
                    scale_length: a(positive(scale_length_pc, &format!("{p}/scale_length_pc"))?),
                    hole: a(non_negative(inner_hole_pc, &format!("{p}/inner_hole_pc"))?),
                    edge: outer_edge_pc.map(|e| positive(e, &format!("{p}/outer_edge_pc"))).transpose()?.map_or(f64::INFINITY, a),
                },
                scale_height_pc,
                vertical,
                warp_pc,
                turbulent,
                spiral,
            ),
        };
        let spiral = spiral.map(|s| spiral_arms(&s, a, &format!("{p}/spiral"))).transpose()?;
        positive(mass, &format!("{p}/mass_msun"))?;
        // Face-on A_V at the profile peak from the mass: M = dust_per_av * integral(A_V dArea).
        let rmax = match shape {
            DustShape::Ring { r0, s_out, .. } => r0 + 10.0 * s_out,
            DustShape::Exponential { scale_length, edge, .. } => edge.min(40.0 * scale_length),
        };
        let f = |r: f64| std::f64::consts::TAU * r * dust_radial(&shape, r);
        let area_pc2 = artpop_core::special::integrate_gk15(&f, 0.0, rmax, 0.0, 1e-10, 40)? * pc_per_as * pc_per_as;
        let amplitude = mass / (positive(req.dust_per_av_msun_pc2, "/dust_per_av_msun_pc2")? * area_pc2);
        masses.push(json!({ "mass_msun": mass, "peak_face_on_av": amplitude * profile_peak(&shape, rmax) }));
        dust.push(DustComponent {
            amplitude,
            shape,
            scale_height: a(positive(h, &format!("{p}/scale_height_pc"))?),
            vertical: vert(v),
            warp: a(warp.max(0.0)),
            turbulent,
            spiral,
        });
    }
    // Reference radius and height for shear and normalization: the first ring, else the first dust disk.
    let (r_ref, h_ref) =
        dust.iter().find_map(|d| if let DustShape::Ring { r0, .. } = d.shape { Some((r0, d.scale_height)) } else { None }).unwrap_or_else(|| {
            match dust.first().map(|d| (&d.shape, d.scale_height)) {
                Some((DustShape::Exponential { scale_length, .. }, h)) => (2.0 * scale_length, h),
                _ => (1.0, 1.0),
            }
        });
    let mut derived = json!({ "pc_per_arcsec": pc_per_as, "dust": masses });
    let turbulence = match &req.turbulence {
        None => None,
        Some(t) => {
            let p = "/turbulence";
            let sigma = (1.0 + (t.forcing * t.mach).powi(2)).ln().sqrt();
            let oct = octaves(a(positive(t.outer_scale_pc, p)?), a(positive(t.inner_scale_pc, p)?), t.spectral_index, positive(t.elongation, p)?, t.seed);
            let (scale, shift) = normalization(&oct, sigma, r_ref, 3.0 * h_ref, t.seed);
            derived["turbulence"] =
                json!({ "sigma_ln": sigma, "octaves": oct.len(), "scales_pc": oct.iter().map(|o| pc_per_as / o.inv_lambda).collect::<Vec<_>>() });
            Some(Turbulence {
                octaves: oct,
                scale,
                shift,
                speed: t.rotation_speed_kms * 1.0227 / pc_per_as,
                core: a(t.rotation_core_pc),
                shear_time: t.shear_age_myr,
                r_ref,
            })
        }
    };
    let warp = if dust.iter().any(|d| d.warp > 0.0) {
        let first_width = req.dust.iter().find_map(|d| if let LosDust::Ring { width_outer_pc, .. } = d { Some(*width_outer_pc) } else { None });
        let scale = a(req.warp_scale_pc.or(first_width).unwrap_or(500.0));
        let oct = octaves(4.0 * scale, 2.0 * scale, 3.0, 4.0, req.turbulence.as_ref().map_or(7, |t| t.seed) + 101);
        let (norm, _) = normalization(&oct, 1.0, r_ref, 0.0, 11);
        Some(Warp { octaves: oct, norm })
    } else {
        None
    };
    let (si, ci) = inc.to_radians().sin_cos();
    let step = match req.step_pc {
        Some(s) => a(positive(s, "/step_pc")?),
        None => {
            // A step `ds` along the sight line moves `ds cos i` vertically and up to `ds sin i` radially. Resolve
            // every layer's scale height and every radial scale (scale lengths, ring widths, holes, edges) to a
            // quarter, the bulge's effective radius, and the smallest turbulent cell. Near edge-on the radial
            // terms set the step; near face-on the vertical ones do.
            let mut s = f64::INFINITY;
            let vert = |h: f64| 0.25 * h / ci.max(1e-6);
            let rad = |l: f64| if l > 0.0 && l.is_finite() { 0.25 * l / si.max(1e-6) } else { f64::INFINITY };
            for d in &dust {
                s = s.min(vert(d.scale_height));
                s = s.min(match d.shape {
                    DustShape::Ring { s_in, s_out, .. } => rad(s_in).min(rad(s_out)),
                    DustShape::Exponential { scale_length, hole, .. } => rad(scale_length).min(rad(hole)),
                });
            }
            for st in &stars {
                match *st {
                    StarComponent::Disk { scale_length, scale_height, hole, edge, edge_width } => {
                        s = s.min(vert(scale_height)).min(rad(scale_length)).min(rad(hole));
                        if edge.is_finite() {
                            s = s.min(rad(edge_width));
                        }
                    }
                    StarComponent::Sersic { re, .. } => s = s.min(0.25 * re),
                }
            }
            if let Some(t) = &turbulence {
                s = s.min(0.7 / t.octaves.last().map_or(f64::INFINITY, |o| o.inv_lambda));
            }
            s.max(0.02 * ps)
        }
    };
    derived["step_arcsec"] = json!(step);
    let m = LosModel {
        width: req.geometry.width,
        height: req.geometry.height,
        pixel_scale: ps,
        center: (cx + req.offset_pixels[0] - half, cy + req.offset_pixels[1] - half),
        inclination: inc.to_radians(),
        position_angle: req.position_angle_deg.to_radians(),
        stars,
        dust,
        turbulence,
        warp,
        levels: req.av_levels.clone(),
        step,
        max_steps: req.max_steps.clamp(1, 200_000),
    };
    m.validate()?;
    Ok((m, derived))
}

/// Run the line-of-sight pass on the requested backend; returns the raw rows and the backend used.
fn integrate(
    ctx: &Ctx,
    m: &artpop_core::dust_los::LosModel,
    backend: Backend,
    r0: usize,
    r1: usize,
) -> Result<(Vec<artpop_core::dust_los::RowRaw>, serde_json::Value)> {
    #[cfg(feature = "gpu")]
    {
        if backend != Backend::Cpu {
            match artpop_core::dust_los_gpu::integrate_rows_gpu(m, r0, r1) {
                Ok((rows, adapter)) => return Ok((rows, json!({ "kind": "gpu", "precision": "f32", "adapter": adapter }))),
                Err(e) if backend == Backend::Auto => ctx.warn("GPU_UNAVAILABLE", format!("GPU line-of-sight pass failed, using the CPU: {}", e.message)),
                Err(e) => return Err(e),
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = (ctx, backend);
    Ok((artpop_core::dust_los::integrate_rows_cpu(m, r0, r1)?, json!({ "kind": "cpu", "precision": "f64", "threads": rayon::current_num_threads() })))
}

/// Memory plan of a line-of-sight build: the finished outputs plus batches of raw rows.
pub struct LosPlan {
    pub rows: (usize, usize),
    pub batch_rows: usize,
    pub output_bytes: u64,
    pub row_bytes: u64,
}

/// Checks shared by `dust.los-build` and `system.validate`: the request converts to a valid model and the build fits
/// in `execution.max_memory_bytes` with raw rows processed in batches.
pub fn los_preflight(ctx: &Ctx, req: &LosBuildRequest) -> Result<(artpop_core::dust_los::LosModel, serde_json::Value, LosPlan)> {
    req.backend.check("/backend")?;
    req.geometry.validate("/geometry", ctx.config().limits.max_image_pixels)?;
    if req.stars.is_empty() {
        return Err(Error::invalid("/stars", "Give at least one stellar component."));
    }
    if req.dust.is_empty() {
        return Err(Error::invalid("/dust", "Give at least one dust component."));
    }
    let (m, derived) = los_model(req)?;
    let rows = artpop_core::dust_los::thin_rows(&m);
    let output_bytes = artpop_core::dust_los::output_bytes(&m);
    let row_bytes = artpop_core::dust_los::raw_row_bytes(&m);
    // Outputs are held once more while they are stored as artifacts; at least one raw row must fit beside them.
    let fixed = output_bytes.saturating_mul(2);
    require_memory(ctx, fixed.saturating_add(row_bytes), "the dust maps, light images and one row of the line-of-sight pass")?;
    let n = (rows.1 - rows.0).max(1);
    let batch_rows = (((ctx.exec.max_memory_bytes - fixed) / row_bytes.max(1)) as usize).clamp(1, n);
    Ok((m, derived, LosPlan { rows, batch_rows, output_bytes, row_bytes }))
}

pub fn los_build(ctx: &Ctx, req: LosBuildRequest) -> Result<OpOutput> {
    let t0 = std::time::Instant::now();
    let (m, mut derived, plan) = los_preflight(ctx, &req)?;
    let (r0, r1) = plan.rows;
    let mut acc = artpop_core::dust_los::Accumulator::new(&m)?;
    let mut backend = serde_json::Value::Null;
    let mut batches = 0;
    let mut y = r0;
    while y < r1 {
        let y1 = (y + plan.batch_rows).min(r1);
        // Once `auto` has fallen back to the CPU, keep the remaining batches there.
        let requested = if req.backend == Backend::Auto && backend["kind"] == "cpu" { Backend::Cpu } else { req.backend };
        let (raw, b) = integrate(ctx, &m, requested, y, y1)?;
        acc.add(y, &raw);
        backend = b;
        batches += 1;
        y = y1;
    }
    if backend.is_null() {
        backend = json!({ "kind": "cpu", "precision": "f64", "threads": rayon::current_num_threads() });
    }
    derived["batches"] = json!({ "count": batches, "rows_per_batch": plan.batch_rows, "raw_row_bytes": plan.row_bytes, "output_bytes": plan.output_bytes });
    let t_los = t0.elapsed().as_secs_f64();
    let out = acc.finish()?;
    // Artifact contents must not depend on the machine: thread counts and adapter names stay in the response only.
    let backend_meta = json!({ "kind": backend["kind"], "precision": backend["precision"] });
    let pc_per_as = derived["pc_per_arcsec"].as_f64().unwrap_or(1.0);
    let pix_area = m.pixel_scale * m.pixel_scale;
    let dust_in_frame = out.av_total.iter().sum::<f64>() * pix_area * pc_per_as * pc_per_as * req.dust_per_av_msun_pc2;
    let request = serde_json::to_value(&req).unwrap_or_default();
    let (w, h) = (m.width, m.height);
    let mut artifacts = Vec::new();
    let mut comps = Vec::new();
    for (k, (map, light)) in out.maps.into_iter().zip(out.light).enumerate() {
        let label = match &req.stars[k] {
            LosStar::Sersic { label, .. } | LosStar::Disk { label, .. } => label.clone(),
        };
        let total = artpop_core::dust_los::total_light(&m, k)?;
        let in_frame = light.iter().sum::<f64>() * pix_area;
        let t_mean = |ratio: f64| {
            let tr = map.transmissions(ratio);
            let mut s = 0.0;
            for y in map.row_start..map.row_start + map.rows {
                for x in 0..w {
                    s += light[y * w + x] * map.pixel_transmission(x, y, &tr);
                }
            }
            let outside: f64 = light[..map.row_start * w].iter().chain(&light[(map.row_start + map.rows) * w..]).sum();
            (s + outside) / light.iter().sum::<f64>().max(1e-300)
        };
        let tv = t_mean(1.0);
        let img = artpop_core::image::Image::new(w, h, light)?;
        let li = ctx.put(
            "image",
            json!({ "width": w, "height": h, "unit": "relative", "component": label, "los_build": request }),
            vec![crate::codec::image_member_owned("image", img, "relative")],
            vec![],
        )?;
        let mm = put_map(ctx, map, json!({ "component": label, "backend": backend_meta, "los_build": request }), vec![])?;
        comps.push(json!({
            "label": label,
            "dust_map_artifact_id": mm.artifact_id,
            "light_image_artifact_id": li.artifact_id,
            "light_fraction_in_frame": in_frame / total,
            "mean_v_transmission": tv,
        }));
        artifacts.push(mm);
        artifacts.push(li);
    }
    let av = artpop_core::image::Image::new(w, h, out.av_total)?;
    let (_, av_max) = av.min_max();
    let ai = ctx.put(
        "image",
        json!({ "width": w, "height": h, "unit": "mag A_V", "quantity": "total A_V through the galaxy", "los_build": request }),
        vec![crate::codec::image_member_owned("image", av, "mag")],
        vec![],
    )?;
    let mut res = json!({
        "components": comps,
        "av_total_image_artifact_id": ai.artifact_id,
        "max_av_through_galaxy": av_max,
        "dust_mass_in_frame_msun": dust_in_frame,
        "dusty_rows": [out.rows.0, out.rows.1],
        "integrated_rows": [r0, r1],
        "backend": backend,
        "derived": derived,
        "timings_s": { "line_of_sight": t_los, "total": t0.elapsed().as_secs_f64() },
    });
    if req.backend == Backend::Cpu {
        res["backend"]["canonical"] = json!(true);
    }
    artifacts.push(ai);
    let mut o = OpOutput::new(res);
    for a in artifacts {
        o = o.with(a);
    }
    Ok(o)
}
