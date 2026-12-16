//! Self-contained generative recipes for populations, positions, and sources.
//!
//! Large stochastic catalogs (millions of stars) are deterministic functions of
//! a tiny (~50 KB) embedded isochrone table plus exact `rust-v1` sampling and
//! spatial parameters. Storing the embedded isochrone and recipe in the
//! content-addressed bundle keeps every artifact 100% self-contained and
//! portable while shrinking disk footprints by 100–10,000× and letting
//! downstream operations (`population.photometry`, `population.query`,
//! `source.build`, `image.histogram`, `observe.ideal`, `observe.artificial`,
//! CSV export) stream stars in L2-cache-resident 65,536-star blocks with
//! O(1) working memory.

use crate::codec::{Labels, SmoothComponent};
use crate::store::{Loaded, Member};
use crate::types::{Geometry, Selection};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::fastmath;
use artpop_core::image::{DepositStats, Depositor, Image, InvalidPolicy};
use artpop_core::isochrone::{Isochrone, PreparedIsochrone};
use artpop_core::population::{self as pop, BandSums, Component, SspRecipe};
use artpop_core::rng::{BLOCK, Seed};
use artpop_core::spatial::{self, Categorical, CategoricalMethod, Coordinates, Draws, Model, OutsidePolicy, Positions, WeightGrid};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

// ---------------------------------------------------------------- embedded isochrone

/// Pack an `Isochrone`'s numeric columns into bundle members with `prefix`
/// (e.g. `"iso0:"`). Typically ~50–128 KiB, making the bundle self-contained.
pub fn embed_isochrone_members(prefix: &str, iso: &Isochrone) -> Vec<Member> {
    let mut members = vec![
        Member::column(&format!("{prefix}initial_mass"), &iso.initial_mass, Some("Msun")),
        Member::column(&format!("{prefix}current_mass"), &iso.current_mass, Some("Msun")),
    ];
    for (f, col) in iso.filters.iter().zip(&iso.mags) {
        members.push(Member::column(&format!("{prefix}mag:{f}"), col, Some("mag")));
    }
    if let Some(ref c) = iso.eep {
        members.push(Member::column(&format!("{prefix}eep"), c, None));
    }
    if let Some(ref c) = iso.log_l {
        members.push(Member::column(&format!("{prefix}log_L"), c, None));
    }
    if let Some(ref c) = iso.log_teff {
        members.push(Member::column(&format!("{prefix}log_Teff"), c, None));
    }
    members
}

/// Reconstruct an embedded `Isochrone` from a loaded bundle's prefixed members.
pub fn load_embedded_isochrone(l: &Loaded, prefix: &str, filters: &[String], magnitude_system: &str) -> Result<Isochrone> {
    let mut names = vec![format!("{prefix}initial_mass"), format!("{prefix}current_mass")];
    names.extend(filters.iter().map(|f| format!("{prefix}mag:{f}")));
    let mut cols = l.f64s_many(&names)?.into_iter();
    let initial_mass = cols.next().unwrap();
    let current_mass = cols.next().unwrap();
    let mags: Vec<Vec<f64>> = cols.collect();
    let opt = |suffix: &str| -> Result<Option<Vec<f64>>> {
        let k = format!("{prefix}{suffix}");
        if l.has(&k) { Ok(Some(l.f64s(&k)?)) } else { Ok(None) }
    };
    let iso = Isochrone {
        initial_mass,
        current_mass,
        filters: filters.to_vec(),
        mags,
        magnitude_system: magnitude_system.to_string(),
        eep: opt("eep")?,
        log_l: opt("log_L")?,
        log_teff: opt("log_Teff")?,
        extra: Vec::new(),
        metadata: Value::Null,
    };
    iso.validate()?;
    Ok(iso)
}

// ---------------------------------------------------------------- population recipe

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PopComponentRecipe {
    pub iso_prefix: String,
    pub recipe: SspRecipe,
}

/// Build bundle `(metadata, members)` for a compact self-contained population.
pub fn population_recipe_bundle(
    filters: &[String],
    magnitude_system: &str,
    components: &[Component],
    recipes: &[PopComponentRecipe],
    isochrones: &[Isochrone],
) -> (Value, Vec<Member>) {
    let num_stars: u64 = components.iter().map(|c| c.num_discrete).sum();
    let has_eep = isochrones.iter().all(|iso| iso.eep.is_some());
    let mut members = Vec::new();
    for (rec, iso) in recipes.iter().zip(isochrones) {
        members.extend(embed_isochrone_members(&rec.iso_prefix, iso));
    }
    let meta = json!({
        "filters": filters,
        "magnitude_system": magnitude_system,
        "num_stars": num_stars,
        "components": components,
        "has_eep": has_eep,
        "component_recipes": recipes,
    });
    (meta, members)
}

/// A loaded recipe-backed population (tiny embedded isochrones + exact recipes).
#[derive(Debug, Clone)]
pub struct RecipePopulation {
    pub filters: Vec<String>,
    pub magnitude_system: String,
    pub components: Vec<Component>,
    pub recipes: Vec<PopComponentRecipe>,
    pub isochrones: Vec<Isochrone>,
    pub num_stars: usize,
    pub has_eep: bool,
}

impl RecipePopulation {
    pub fn try_load(l: &Loaded) -> Result<Option<RecipePopulation>> {
        let Some(val) = l.manifest.metadata.get("component_recipes") else {
            return Ok(None);
        };
        let recipes: Vec<PopComponentRecipe> =
            serde_json::from_value(val.clone()).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Invalid component_recipes: {e}")))?;
        let filters: Vec<String> = l.meta("filters")?;
        let magnitude_system: String = l.meta("magnitude_system")?;
        let components: Vec<Component> = l.meta("components")?;
        let num_stars: usize = l.meta("num_stars")?;
        let has_eep: bool = l.meta("has_eep")?;
        if recipes.len() != components.len() {
            return Err(Error::new(ErrorCode::DataCorrupt, "Population recipes do not match component count."));
        }
        let isochrones: Vec<Isochrone> =
            recipes.iter().map(|r| load_embedded_isochrone(l, &r.iso_prefix, &filters, &magnitude_system)).collect::<Result<_>>()?;
        Ok(Some(RecipePopulation { filters, magnitude_system, components, recipes, isochrones, num_stars, has_eep }))
    }

    pub fn filter_index(&self, band: &str, pointer: &str) -> Result<usize> {
        artpop_core::filters::find_band(&self.filters, band).ok_or_else(|| Error::unknown_filter(pointer, band, &self.filters))
    }

    /// Compute apparent flux sums for multiple bands in O(1) RAM.
    pub fn band_sums_many(&self, bands: &[usize], selection: &Selection, mask: Option<&[bool]>, unresolved_components: &[u32]) -> Result<Vec<BandSums>> {
        let nb = bands.len();
        let mut totals =
            vec![
                BandSums { discrete_flux: 0.0, discrete_flux2: 0.0, discrete_count: 0.0, unresolved_flux: 0.0, unresolved_flux2: 0.0, unresolved_count: 0.0 };
                nb
            ];
        // Fast path: Selection::All or Selection::Components streams directly per component.
        let comp_filter: Option<&[u32]> = match selection {
            Selection::All => None,
            Selection::Components { ids } => Some(ids.as_slice()),
            _ => None,
        };
        let use_fast = matches!(selection, Selection::All | Selection::Components { .. });
        if use_fast {
            for (ci, (comp, (rec, iso))) in self.components.iter().zip(self.recipes.iter().zip(&self.isochrones)).enumerate() {
                let cid = ci as u32;
                let inc_unres = unresolved_components.contains(&cid);
                let selected_comp = comp_filter.is_none_or(|ids| ids.contains(&cid));
                if selected_comp {
                    let part = rec.recipe.band_sums_many(iso, comp, bands, inc_unres)?;
                    for (t, p) in totals.iter_mut().zip(part) {
                        t.discrete_flux += p.discrete_flux;
                        t.discrete_flux2 += p.discrete_flux2;
                        t.discrete_count += p.discrete_count;
                        t.unresolved_flux += p.unresolved_flux;
                        t.unresolved_flux2 += p.unresolved_flux2;
                        t.unresolved_count += p.unresolved_count;
                    }
                } else if inc_unres {
                    for (k, &bi) in bands.iter().enumerate() {
                        let off = comp.distance_modulus() + comp.extinction[bi];
                        let scale = 10f64.powf(-0.4 * off);
                        totals[k].unresolved_flux += comp.unresolved.flux1_abs[bi] * scale;
                        totals[k].unresolved_flux2 += comp.unresolved.flux2_abs[bi] * scale * scale;
                        totals[k].unresolved_count += comp.unresolved.expected_count;
                    }
                }
            }
            return Ok(totals);
        }

        // General selection (Phases / Rows / Mask): stream kept masses in blocks
        // and evaluate only selected stars in O(1) RAM.
        let mut global_idx = 0usize;
        for (ci, (comp, (rec, iso))) in self.components.iter().zip(self.recipes.iter().zip(&self.isochrones)).enumerate() {
            let cid = ci as u32;
            let cols: Vec<&[f64]> = bands.iter().map(|&b| iso.mags[b].as_slice()).collect();
            let prep = PreparedIsochrone::new(&iso.initial_mass, &cols);
            let offsets: Vec<f64> = bands.iter().map(|&b| comp.distance_modulus() + comp.extinction[b]).collect();
            let mut br = Vec::new();
            let mut mags = Vec::new();
            rec.recipe.stream_masses_ordered(iso, |ms| {
                let len = ms.len();
                let start = global_idx;
                global_idx += len;
                // Collect indices selected in this block.
                let sel_indices: Vec<usize> = match mask {
                    Some(m) => (0..len).filter(|&i| m[start + i]).collect(),
                    None => (0..len).collect(),
                };
                if sel_indices.is_empty() {
                    return Ok(());
                }
                let sub_ms: Vec<f64> = sel_indices.iter().map(|&i| ms[i]).collect();
                br.resize(sub_ms.len(), 0);
                mags.resize(sub_ms.len(), 0.0);
                prep.brackets_into(&sub_ms, &mut br);
                for (k, t) in totals.iter_mut().enumerate() {
                    prep.eval_column_into(k, &sub_ms, &br, &mut mags);
                    let (f, q) = fastmath::sum_flux_moments_uniform_offset(&mags, offsets[k]);
                    t.discrete_flux += f;
                    t.discrete_flux2 += q;
                    t.discrete_count += sub_ms.len() as f64;
                }
                Ok(())
            })?;
            if unresolved_components.contains(&cid) {
                for (k, &bi) in bands.iter().enumerate() {
                    let scale = 10f64.powf(-0.4 * offsets[k]);
                    totals[k].unresolved_flux += comp.unresolved.flux1_abs[bi] * scale;
                    totals[k].unresolved_flux2 += comp.unresolved.flux2_abs[bi] * scale * scale;
                    totals[k].unresolved_count += comp.unresolved.expected_count;
                }
            }
        }
        Ok(totals)
    }

    /// Stream `(component_id, initial_masses_slice)` across all components in exact star order.
    pub fn stream_components(&self, mut sink: impl FnMut(usize, &[f64]) -> Result<()>) -> Result<()> {
        for (ci, (rec, iso)) in self.recipes.iter().zip(&self.isochrones).enumerate() {
            rec.recipe.stream_masses_ordered(iso, |ms| sink(ci, ms))?;
        }
        Ok(())
    }

    /// Materialize a full `Population` when explicitly required (e.g. `plot.render` or legacy callers).
    pub fn materialize(&self) -> Result<pop::Population> {
        let nf = self.filters.len();
        let n = self.num_stars;
        let has_eep = self.isochrones.iter().all(|i| i.eep.is_some());
        let has_l = self.isochrones.iter().all(|i| i.log_l.is_some());
        let has_t = self.isochrones.iter().all(|i| i.log_teff.is_some());
        let mut initial_mass = artpop_core::mem::with_capacity(n);
        let mut current_mass = artpop_core::mem::with_capacity(n);
        let mut component = artpop_core::mem::with_capacity(n);
        let mut abs_mags: Vec<Vec<f64>> = (0..nf).map(|_| artpop_core::mem::with_capacity(n)).collect();
        let mut eep = has_eep.then(|| artpop_core::mem::with_capacity(n));
        let mut log_l = has_l.then(|| artpop_core::mem::with_capacity(n));
        let mut log_teff = has_t.then(|| artpop_core::mem::with_capacity(n));
        for (ci, (rec, iso)) in self.recipes.iter().zip(&self.isochrones).enumerate() {
            let mut cols: Vec<&[f64]> = vec![&iso.current_mass];
            cols.extend(iso.mags.iter().map(|c| c.as_slice()));
            if has_eep {
                cols.push(iso.eep.as_deref().unwrap());
            }
            if has_l {
                cols.push(iso.log_l.as_deref().unwrap());
            }
            if has_t {
                cols.push(iso.log_teff.as_deref().unwrap());
            }
            let prep = PreparedIsochrone::new(&iso.initial_mass, &cols);
            let mut br = Vec::new();
            let mut tmp = Vec::new();
            rec.recipe.stream_masses_ordered(iso, |ms| {
                let len = ms.len();
                initial_mass.extend_from_slice(ms);
                component.extend(std::iter::repeat_n(ci as u32, len));
                br.resize(len, 0);
                tmp.resize(len, 0.0);
                prep.brackets_into(ms, &mut br);
                prep.eval_column_into(0, ms, &br, &mut tmp);
                current_mass.extend_from_slice(&tmp);
                for (k, dst) in abs_mags.iter_mut().enumerate() {
                    prep.eval_column_into(1 + k, ms, &br, &mut tmp);
                    dst.extend_from_slice(&tmp);
                }
                let mut col_i = 1 + nf;
                if let Some(ref mut e) = eep {
                    prep.eval_column_into(col_i, ms, &br, &mut tmp);
                    e.extend_from_slice(&tmp);
                    col_i += 1;
                }
                if let Some(ref mut l) = log_l {
                    prep.eval_column_into(col_i, ms, &br, &mut tmp);
                    l.extend_from_slice(&tmp);
                    col_i += 1;
                }
                if let Some(ref mut t) = log_teff {
                    prep.eval_column_into(col_i, ms, &br, &mut tmp);
                    t.extend_from_slice(&tmp);
                }
                Ok(())
            })?;
        }
        Ok(pop::Population {
            filters: self.filters.clone(),
            magnitude_system: self.magnitude_system.clone(),
            components: self.components.clone(),
            catalog: pop::Catalog { star_id: None, component, initial_mass, current_mass, abs_mags, eep, log_l, log_teff },
        })
    }

    /// Evaluate a requested page of stars `[start..start+limit)` for `population.query`
    /// without materializing the entire population.
    pub fn query_page(
        &self,
        columns: &[String],
        frame: crate::ops::population::MagFrame,
        selection: &Selection,
        mask: Option<&[bool]>,
        start: usize,
        limit: usize,
    ) -> Result<(Vec<Vec<Value>>, usize)> {
        // Validate column names up front so errors have exact pointers.
        enum ColSpec {
            StarId,
            Component,
            InitialMass,
            CurrentMass,
            Eep,
            LogL,
            LogTeff,
            Phase,
            Band(usize),
        }
        let mut specs = Vec::with_capacity(columns.len());
        for (i, name) in columns.iter().enumerate() {
            let ptr = format!("/columns/{i}");
            specs.push(match name.as_str() {
                "star_id" => ColSpec::StarId,
                "component" => ColSpec::Component,
                "initial_mass" => ColSpec::InitialMass,
                "current_mass" | "star_mass" => ColSpec::CurrentMass,
                "eep" => {
                    if !self.has_eep {
                        return Err(Error::new(ErrorCode::DataMissing, "This population has no EEP column.").at(&ptr));
                    }
                    ColSpec::Eep
                }
                "log_L" => {
                    if !self.isochrones.iter().all(|x| x.log_l.is_some()) {
                        return Err(Error::new(ErrorCode::DataMissing, "This population has no log_L column.").at(&ptr));
                    }
                    ColSpec::LogL
                }
                "log_Teff" => {
                    if !self.isochrones.iter().all(|x| x.log_teff.is_some()) {
                        return Err(Error::new(ErrorCode::DataMissing, "This population has no log_Teff column.").at(&ptr));
                    }
                    ColSpec::LogTeff
                }
                "phase" => {
                    if !self.has_eep {
                        return Err(Error::new(ErrorCode::DataMissing, "Phases need EEP values.").at(&ptr));
                    }
                    ColSpec::Phase
                }
                band => ColSpec::Band(self.filter_index(band, &ptr)?),
            });
        }

        // Collect the page's `(star_id, component_id, initial_mass)` triples and total selected count.
        let mut page_stars: Vec<(usize, usize, f64)> = Vec::with_capacity(limit);
        let selected_total: usize = if matches!(selection, Selection::All | Selection::Components { .. }) && mask.is_none() {
            let comp_filter = match selection {
                Selection::Components { ids } => Some(ids.as_slice()),
                _ => None,
            };
            let mut total_sel = 0usize;
            let mut global_star_id = 0usize;
            let want_end = start + limit;
            for (ci, (comp, (rec, iso))) in self.components.iter().zip(self.recipes.iter().zip(&self.isochrones)).enumerate() {
                let cn = comp.num_discrete as usize;
                let keep_comp = comp_filter.is_none_or(|ids| ids.contains(&(ci as u32)));
                if keep_comp {
                    let sel_lo = total_sel;
                    let sel_hi = total_sel + cn;
                    if sel_hi > start && sel_lo < want_end {
                        let local_start = start.saturating_sub(sel_lo);
                        let local_end = (want_end - sel_lo).min(cn);
                        let ms = rec.recipe.slice_masses(iso, local_start, local_end - local_start)?;
                        for (k, m) in ms.into_iter().enumerate() {
                            page_stars.push((global_star_id + local_start + k, ci, m));
                        }
                    }
                    total_sel = sel_hi;
                }
                global_star_id += cn;
            }
            total_sel
        } else {
            let mut total_sel = 0usize;
            let mut global_idx = 0usize;
            let want_end = start + limit;
            self.stream_components(|ci, ms| {
                for &m in ms {
                    let gid = global_idx;
                    global_idx += 1;
                    if mask.is_none_or(|mk| mk[gid]) {
                        if total_sel >= start && total_sel < want_end {
                            page_stars.push((gid, ci, m));
                        }
                        total_sel += 1;
                    }
                }
                Ok(())
            })?;
            total_sel
        };

        // Evaluate only the columns needed for the <= 1,000 rows in `page_stars`.
        let mut rows = Vec::with_capacity(page_stars.len());
        for &(gid, ci, m) in &page_stars {
            let iso = &self.isochrones[ci];
            let comp = &self.components[ci];
            let mut row = Vec::with_capacity(specs.len());
            for sp in &specs {
                row.push(match sp {
                    ColSpec::StarId => json!(gid as u64),
                    ColSpec::Component => json!(ci as u32),
                    ColSpec::InitialMass => artpop_core::error::finite_or_null(m),
                    ColSpec::CurrentMass => artpop_core::error::finite_or_null(artpop_core::interp::np_interp(&iso.initial_mass, &iso.current_mass, m)),
                    ColSpec::Eep => artpop_core::error::finite_or_null(artpop_core::interp::np_interp(&iso.initial_mass, iso.eep.as_deref().unwrap(), m)),
                    ColSpec::LogL => artpop_core::error::finite_or_null(artpop_core::interp::np_interp(&iso.initial_mass, iso.log_l.as_deref().unwrap(), m)),
                    ColSpec::LogTeff => {
                        artpop_core::error::finite_or_null(artpop_core::interp::np_interp(&iso.initial_mass, iso.log_teff.as_deref().unwrap(), m))
                    }
                    ColSpec::Phase => json!(pop::phase_label(artpop_core::interp::np_interp(&iso.initial_mass, iso.eep.as_deref().unwrap(), m))),
                    ColSpec::Band(b) => {
                        let abs_m = artpop_core::interp::np_interp(&iso.initial_mass, &iso.mags[*b], m);
                        let val = match frame {
                            crate::ops::population::MagFrame::Absolute => abs_m,
                            crate::ops::population::MagFrame::Apparent => abs_m + comp.distance_modulus() + comp.extinction[*b],
                        };
                        artpop_core::error::finite_or_null(val)
                    }
                });
            }
            rows.push(row);
        }
        Ok((rows, selected_total))
    }

    /// Evaluate a single star's `eep` counts, paged labels, or full mask in O(1) RAM.
    pub fn stream_eep_blocks(&self, mut sink: impl FnMut(&[f64]) -> Result<()>) -> Result<()> {
        if !self.has_eep {
            return Err(Error::new(ErrorCode::DataMissing, "This population has no EEP values (requires MIST or an eep_column)."));
        }
        for (rec, iso) in self.recipes.iter().zip(&self.isochrones) {
            let eep_col = iso.eep.as_deref().unwrap();
            let cols = [eep_col];
            let prep = PreparedIsochrone::new(&iso.initial_mass, &cols);
            let mut br = Vec::new();
            let mut out = Vec::new();
            rec.recipe.stream_masses_ordered(iso, |ms| {
                br.resize(ms.len(), 0);
                out.resize(ms.len(), 0.0);
                prep.brackets_into(ms, &mut br);
                prep.eval_column_into(0, ms, &br, &mut out);
                sink(&out)
            })?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- positions recipe

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PositionsRecipe {
    Uniform {
        seed_hex: String,
        stage: String,
        keys: Vec<String>,
        count: usize,
    },
    Plummer {
        seed_hex: String,
        stage: String,
        keys: Vec<String>,
        count: usize,
        scale_radius_pix: f64,
        offset: [f64; 2],
        outside: OutsidePolicy,
    },
    King {
        seed_hex: String,
        stage: String,
        keys: Vec<String>,
        count: usize,
        core_radius_pix: f64,
        tidal_radius_pix: f64,
        ellipticity: f64,
        theta_rad: f64,
        offset: [f64; 2],
        outside: OutsidePolicy,
    },
    Disk {
        seed_hex: String,
        stage: String,
        keys: Vec<String>,
        count: usize,
        scale_radius_pix: f64,
        scale_height_pix: f64,
        inclination_deg: f64,
        theta_rad: f64,
        #[serde(default)]
        vertical_profile: spatial::VerticalProfile,
        offset: [f64; 2],
        outside: OutsidePolicy,
    },
    Sersic {
        seed_hex: String,
        stage: String,
        keys: Vec<String>,
        count: usize,
        r_eff_pix: f64,
        n: f64,
        ellipticity: f64,
        theta_rad: f64,
        num_effective_radii: f64,
        sampler: CategoricalMethod,
        offset: [f64; 2],
        outside: OutsidePolicy,
    },
    Grid {
        seed_hex: String,
        stage: String,
        keys: Vec<String>,
        count: usize,
        grid_width: usize,
        grid_height: usize,
        sampler: CategoricalMethod,
        offset: [f64; 2],
        outside: OutsidePolicy,
    },
}

/// Optional prebuilt categorical sampler + grid shape (shared across bands in
/// `simulate` so Sérsic grids are built once instead of once per band).
pub struct PreparedSpatial {
    pub cat: Option<Arc<Categorical>>,
    pub grid_shape: (usize, usize),
}

impl PositionsRecipe {
    pub fn generated_count(&self) -> usize {
        match *self {
            PositionsRecipe::Uniform { count, .. }
            | PositionsRecipe::Plummer { count, .. }
            | PositionsRecipe::King { count, .. }
            | PositionsRecipe::Disk { count, .. }
            | PositionsRecipe::Sersic { count, .. }
            | PositionsRecipe::Grid { count, .. } => count,
        }
    }

    pub fn outside_policy(&self) -> OutsidePolicy {
        match *self {
            PositionsRecipe::Uniform { .. } => OutsidePolicy::RetainMarked,
            PositionsRecipe::Plummer { outside, .. }
            | PositionsRecipe::King { outside, .. }
            | PositionsRecipe::Disk { outside, .. }
            | PositionsRecipe::Sersic { outside, .. }
            | PositionsRecipe::Grid { outside, .. } => outside,
        }
    }

    /// Build any categorical sampling table needed (e.g. Sérsic grid or supplied grid).
    pub fn prepare(&self, grid_weights: Option<&WeightGrid>, max_grid_pixels: u64) -> Result<PreparedSpatial> {
        match *self {
            PositionsRecipe::Sersic { r_eff_pix, n, ellipticity, theta_rad, num_effective_radii, sampler, count, .. } => {
                if count == 0 {
                    return Ok(PreparedSpatial { cat: None, grid_shape: (0, 0) });
                }
                let side = spatial::sersic_grid_side(r_eff_pix, num_effective_radii)?;
                let c = (side / 2) as f64;
                let model = Model::Sersic { x0: c, y0: c, amplitude: 1.0, r_eff: r_eff_pix, n, ellip: ellipticity, theta: theta_rad };
                let grid = WeightGrid::from_model(&model, side, side, max_grid_pixels)?;
                Ok(PreparedSpatial { cat: Some(Arc::new(Categorical::new(&grid, sampler))), grid_shape: (side, side) })
            }
            PositionsRecipe::Grid { grid_width, grid_height, sampler, count, .. } => {
                if count == 0 {
                    return Ok(PreparedSpatial { cat: None, grid_shape: (grid_width, grid_height) });
                }
                spatial::checked_pixels(grid_width, grid_height, max_grid_pixels)?;
                let g = grid_weights.ok_or_else(|| Error::new(ErrorCode::DataCorrupt, "Grid positions recipe is missing embedded weights."))?;
                Ok(PreparedSpatial { cat: Some(Arc::new(Categorical::new(g, sampler))), grid_shape: (grid_width, grid_height) })
            }
            _ => Ok(PreparedSpatial { cat: None, grid_shape: (0, 0) }),
        }
    }

    /// Fill raw (pre-outside-drop) logical block `bi` into `xs`/`ys` (`len <= rng::BLOCK`).
    pub fn fill_raw_block(&self, prep: &PreparedSpatial, geom: &Geometry, bi: usize, xs: &mut [f64], ys: &mut [f64]) -> Result<()> {
        match self {
            PositionsRecipe::Uniform { seed_hex, stage, keys, .. } => {
                let seed = Seed::parse(seed_hex, "/recipe/seed")?;
                let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
                spatial::sample_uniform_block((geom.width, geom.height), geom.coordinates, Draws { seed, stage, keys: &ks }, bi, xs, ys);
            }
            PositionsRecipe::Plummer { seed_hex, stage, keys, scale_radius_pix, offset, .. } => {
                let seed = Seed::parse(seed_hex, "/recipe/seed")?;
                let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
                spatial::sample_plummer_block(
                    *scale_radius_pix,
                    (geom.width, geom.height),
                    (offset[0], offset[1]),
                    geom.coordinates,
                    Draws { seed, stage, keys: &ks },
                    bi,
                    xs,
                    ys,
                );
            }
            PositionsRecipe::King { seed_hex, stage, keys, core_radius_pix, tidal_radius_pix, ellipticity, theta_rad, offset, .. } => {
                let seed = Seed::parse(seed_hex, "/recipe/seed")?;
                let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
                spatial::sample_king_block(
                    *core_radius_pix,
                    *tidal_radius_pix,
                    *ellipticity,
                    *theta_rad,
                    (geom.width, geom.height),
                    (offset[0], offset[1]),
                    geom.coordinates,
                    Draws { seed, stage, keys: &ks },
                    bi,
                    xs,
                    ys,
                );
            }
            PositionsRecipe::Disk {
                seed_hex, stage, keys, scale_radius_pix, scale_height_pix, inclination_deg, theta_rad, vertical_profile, offset, ..
            } => {
                let seed = Seed::parse(seed_hex, "/recipe/seed")?;
                let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
                spatial::sample_disk_block(
                    *scale_radius_pix,
                    *scale_height_pix,
                    *inclination_deg,
                    *theta_rad,
                    *vertical_profile,
                    (geom.width, geom.height),
                    (offset[0], offset[1]),
                    geom.coordinates,
                    Draws { seed, stage, keys: &ks },
                    bi,
                    xs,
                    ys,
                );
            }
            PositionsRecipe::Sersic { seed_hex, stage, keys, offset, .. } | PositionsRecipe::Grid { seed_hex, stage, keys, offset, .. } => {
                let seed = Seed::parse(seed_hex, "/recipe/seed")?;
                let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
                let cat = prep.cat.as_deref().expect("categorical sampler prepared");
                spatial::sample_categorical_block(
                    cat,
                    prep.grid_shape,
                    (geom.width, geom.height),
                    (offset[0], offset[1]),
                    geom.coordinates,
                    Draws { seed, stage, keys: &ks },
                    bi,
                    xs,
                    ys,
                );
            }
        }
        Ok(())
    }

    /// Count `(inside, outside)` across all `count` generated positions in
    /// parallel with O(1) RAM, enforcing `OutsidePolicy::Error`.
    pub fn count_and_validate(&self, prep: &PreparedSpatial, geom: &Geometry) -> Result<(usize, usize)> {
        let count = self.generated_count();
        if count == 0 {
            return Ok((0, 0));
        }
        if matches!(self, PositionsRecipe::Uniform { .. }) {
            // Every uniform draw in `[lo, hi)` is mathematically inside.
            return Ok((count, 0));
        }
        let n_blocks = count.div_ceil(BLOCK);
        let coords = geom.coordinates;
        let (w, h) = (geom.width, geom.height);
        let counts: Result<Vec<(usize, usize)>> = (0..n_blocks)
            .into_par_iter()
            .map_init(
                || (vec![0.0f64; BLOCK], vec![0.0f64; BLOCK]),
                |(xs, ys), bi| -> Result<(usize, usize)> {
                    let len = BLOCK.min(count - bi * BLOCK);
                    self.fill_raw_block(prep, geom, bi, &mut xs[..len], &mut ys[..len])?;
                    let mut ins = 0usize;
                    for i in 0..len {
                        if coords.inside(xs[i], ys[i], w, h) {
                            ins += 1;
                        }
                    }
                    Ok((ins, len - ins))
                },
            )
            .collect();
        let (mut inside, mut outside) = (0usize, 0usize);
        for (i, o) in counts? {
            inside += i;
            outside += o;
        }
        if outside > 0 && self.outside_policy() == OutsidePolicy::Error {
            return Err(Error::new(ErrorCode::OutOfDomain, format!("{outside} of {count} sampled positions fall outside the {w}x{h} frame."))
                .at("/outside")
                .with_details(json!({ "outside": outside, "generated": count, "alternatives": ["drop", "retain_marked"] })));
        }
        Ok((inside, outside))
    }

    /// Stream `(x, y)` directly into a `Depositor` (unit weights) in parallel
    /// waves with O(1) RAM — used by `image.histogram` on recipe-backed positions!
    pub fn deposit_unit(
        &self,
        prep: &PreparedSpatial,
        geom: &Geometry,
        conv: Coordinates,
        out_w: usize,
        out_h: usize,
        invalid: InvalidPolicy,
    ) -> Result<(Image, DepositStats, usize)> {
        if let PositionsRecipe::Uniform { seed_hex, stage, keys, count } = self {
            let seed = Seed::parse(seed_hex, "/recipe/seed")?;
            let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
            let (img, st) = Depositor::deposit_uniform_stream(conv, out_w, out_h, geom.coordinates, geom.width, geom.height, *count, seed, stage, &ks)?;
            return Ok((img, st, 0));
        }
        let mut dep = Depositor::new(conv, out_w, out_h)?;
        let count = self.generated_count();
        if count == 0 {
            let (img, st) = dep.finish();
            return Ok((img, st, 0));
        }
        let coords = geom.coordinates;
        let (gw, gh) = (geom.width, geom.height);
        let uniform = matches!(self, PositionsRecipe::Uniform { .. });
        let policy = self.outside_policy();
        let n_blocks = count.div_ceil(BLOCK);
        // Generate waves of 16 blocks (1M stars = 16 MiB) in parallel, then deposit.
        const WAVE_BLOCKS: usize = 16;
        let mut excluded_by_mask = 0usize;
        let mut wave_x = Vec::new();
        let mut wave_y = Vec::new();
        let mut wave_m = Vec::new();
        let mut b0 = 0usize;
        while b0 < n_blocks {
            let b1 = (b0 + WAVE_BLOCKS).min(n_blocks);
            let wave_len = (b1 * BLOCK).min(count) - b0 * BLOCK;
            wave_x.resize(wave_len, 0.0);
            wave_y.resize(wave_len, 0.0);
            let res: Result<()> = wave_x
                .par_chunks_mut(BLOCK)
                .zip(wave_y.par_chunks_mut(BLOCK))
                .enumerate()
                .try_for_each(|(k, (bx, by))| self.fill_raw_block(prep, geom, b0 + k, bx, by));
            res?;
            if uniform {
                dep.push_chunk(&wave_x, &wave_y, None, None, invalid)?;
            } else if policy == OutsidePolicy::Drop {
                let mut kx = Vec::with_capacity(wave_len);
                let mut ky = Vec::with_capacity(wave_len);
                for i in 0..wave_len {
                    if coords.inside(wave_x[i], wave_y[i], gw, gh) {
                        kx.push(wave_x[i]);
                        ky.push(wave_y[i]);
                    }
                }
                dep.push_chunk(&kx, &ky, None, None, invalid)?;
            } else {
                wave_m.resize(wave_len, false);
                wave_m.par_chunks_mut(BLOCK).zip(wave_x.par_chunks(BLOCK)).zip(wave_y.par_chunks(BLOCK)).for_each(|((bm, bx), by)| {
                    for ((m, &x), &y) in bm.iter_mut().zip(bx).zip(by) {
                        *m = coords.inside(x, y, gw, gh);
                    }
                });
                excluded_by_mask += wave_m.par_iter().filter(|v| !**v).count();
                dep.push_chunk(&wave_x, &wave_y, None, Some(&wave_m), invalid)?;
            }
            b0 = b1;
        }
        let (img, st) = dep.finish();
        Ok((img, st, excluded_by_mask))
    }

    /// Materialize full `Positions` (used when concrete vectors are explicitly requested).
    pub fn materialize(&self, prep: &PreparedSpatial, geom: &Geometry) -> Result<Positions> {
        let count = self.generated_count();
        if count == 0 {
            return Ok(Positions::default());
        }
        let mut xs = artpop_core::mem::zeroed_f64(count);
        let mut ys = artpop_core::mem::zeroed_f64(count);
        xs.par_chunks_mut(BLOCK).zip(ys.par_chunks_mut(BLOCK)).enumerate().try_for_each(|(bi, (bx, by))| self.fill_raw_block(prep, geom, bi, bx, by))?;
        if matches!(self, PositionsRecipe::Uniform { .. }) {
            return Ok(Positions { x: xs, y: ys, inside: vec![true; count], index: None, generated: count as u64 });
        }
        spatial::apply_outside(xs, ys, geom.coordinates, geom.width, geom.height, self.outside_policy())
    }
}

// ---------------------------------------------------------------- source recipe

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceRecipe {
    pub pop_components: Vec<Component>,
    pub pop_recipes: Vec<PopComponentRecipe>,
    pub spatial: PositionsRecipe,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_type: Option<String>,
    /// Per-pixel extinction distribution applied to every star at render time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dust: Option<crate::ops::dust::DustRef>,
}

/// Loaded compact recipe-backed source (tiny embedded isochrones + recipes).
pub struct RecipeSource {
    pub(crate) render_overlay: Option<crate::ops::simulate::Overlay>,
    pub geometry: Geometry,
    pub bands: Vec<String>,
    pub magnitude_system: String,
    pub num_stars: usize,
    pub inside_count: usize,
    pub labels: Option<Labels>,
    pub smooth: Vec<SmoothComponent>,
    pub components: Vec<Value>,
    pub provenance: Value,
    pub recipe: SourceRecipe,
    pub isochrones: Vec<Isochrone>,
    pub grid_weights: Option<WeightGrid>,
    pub dust: Option<crate::ops::dust::LoadedDust>,
}

/// Check dimensions before reading weights or allocating the categorical table.
pub(crate) fn grid_bytes(width: usize, height: usize, method: Option<CategoricalMethod>, limit: u64, budget: u64) -> Result<u64> {
    let cells = spatial::checked_pixels(width, height, limit)?;
    let required = (cells as u64).saturating_mul(8).saturating_add(method.map_or(0, |m| m.working_bytes(cells)));
    if required > budget {
        return Err(Error::new(ErrorCode::ResourceLimit, "Grid weights and sampling table exceed the available memory.")
            .with_details(json!({"cells":cells,"required_bytes":required,"available_bytes":budget})));
    }
    Ok(required)
}

impl RecipeSource {
    /// Count the work hidden by a compact source before reading any member
    /// arrays. Magnitude cuts can discard draws, and clipping can discard
    /// positions, so the number of stored stars alone is not a replay bound.
    pub(crate) fn check_replay_limits(source: &Loaded, exec: &crate::Execution, budget: u64, path: &str) -> Result<u64> {
        let limit = exec.max_stars;
        let mut grid = 0;
        let points: u64 = source.meta("num_stars")?;
        let smooth = source.manifest.metadata["smooth_components"].as_array().map_or(0, Vec::len);
        let mut required = points.saturating_add(smooth as u64);
        if source.manifest.metadata.get("source_recipe").is_some() {
            let recipe: SourceRecipe = source.meta("source_recipe")?;
            let draws = recipe.pop_recipes.iter().fold(0u64, |n, r| n.saturating_add(r.recipe.total_draws()));
            required = required.max(recipe.spatial.generated_count() as u64).max(draws);
            grid = match recipe.spatial {
                PositionsRecipe::Sersic { r_eff_pix, num_effective_radii, count, sampler, .. } if count > 0 => {
                    let side = spatial::sersic_grid_side(r_eff_pix, num_effective_radii)?;
                    grid_bytes(side, side, Some(sampler), exec.max_grid_pixels, budget)
                }
                PositionsRecipe::Grid { grid_width, grid_height, count, sampler, .. } => {
                    grid_bytes(grid_width, grid_height, (count > 0).then_some(sampler), exec.max_grid_pixels, budget)
                }
                _ => Ok(0),
            }
            .map_err(|e| e.at(path))?;
        }
        if required > limit {
            return Err(Error::new(ErrorCode::ResourceLimit, "Stored source replay exceeds execution.max_stars.")
                .at(path)
                .with_details(json!({"required":required,"max_stars":limit})));
        }
        Ok(grid)
    }

    pub fn try_load(store: &crate::store::Store, l: &Loaded) -> Result<Option<RecipeSource>> {
        let Some(val) = l.manifest.metadata.get("source_recipe") else {
            return Ok(None);
        };
        let recipe: SourceRecipe =
            serde_json::from_value(val.clone()).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Invalid source_recipe: {e}")))?;
        let geometry: Geometry = l.meta("geometry")?;
        let bands: Vec<String> = l.meta("bands")?;
        let magnitude_system: String = l.meta("magnitude_system")?;
        let num_stars: usize = l.meta("num_stars")?;
        let inside_count: usize = l.meta("inside")?;
        let labels: Option<Labels> = l.meta("labels")?;
        let smooth: Vec<SmoothComponent> = l.meta("smooth_components")?;
        let components: Vec<Value> = l.meta("components")?;
        let provenance = l.manifest.metadata.get("provenance").cloned().unwrap_or(Value::Null);
        let isochrones: Vec<Isochrone> =
            recipe.pop_recipes.iter().map(|r| load_embedded_isochrone(l, &r.iso_prefix, &bands, &magnitude_system)).collect::<Result<_>>()?;
        let grid_weights = if let PositionsRecipe::Grid { grid_width, grid_height, .. } = recipe.spatial {
            if l.has("grid_weights") {
                let w = l.f64s("grid_weights")?;
                Some(WeightGrid::from_weights(grid_width, grid_height, w)?)
            } else {
                None
            }
        } else {
            None
        };
        let dust = recipe.dust.as_ref().map(|d| crate::ops::dust::LoadedDust::load(store, d, &bands)).transpose()?;
        Ok(Some(RecipeSource {
            render_overlay: l.manifest.metadata.get("render_overlay").map(|_| l.meta("render_overlay")).transpose()?,
            geometry,
            bands,
            magnitude_system,
            num_stars,
            inside_count,
            labels,
            smooth,
            components,
            provenance,
            recipe,
            isochrones,
            grid_weights,
            dust,
        }))
    }

    pub fn band_index(&self, band: &str, pointer: &str) -> Result<usize> {
        artpop_core::filters::find_band(&self.bands, band).ok_or_else(|| Error::unknown_filter(pointer, band, &self.bands))
    }

    /// Stream `(x, y)` and weighted `flux`/`counts` (or unit weights) for `band`
    /// directly into a `Depositor` in L2/L3-cache-resident waves with O(1) RAM!
    ///
    /// `weight_scale`: `Some(scale)` computes `scale * 10^(-0.4 * apparent_mag)`
    /// (for ideal observations, `scale = 10^(0.4 * zpt)`; for artificial
    /// observations, `scale = instrument.mag_count_scale(band, exposure_s)`).
    /// `None` uses unit weights (count histogram).
    ///
    /// Returns `(image, deposit_stats, marked_outside_excluded)`.
    #[allow(clippy::too_many_arguments)]
    pub fn deposit_streaming(
        &self,
        band_idx: Option<usize>,
        weight_scale: Option<f64>,
        conv: Coordinates,
        out_w: usize,
        out_h: usize,
        prebuilt_spatial: Option<&PreparedSpatial>,
        max_grid_pixels: u64,
        invalid: InvalidPolicy,
        sampling: artpop_core::image::PointSampling,
    ) -> Result<(Image, DepositStats, usize)> {
        let owned_prep;
        let prep = match prebuilt_spatial {
            Some(p) => p,
            None => {
                owned_prep = self.recipe.spatial.prepare(self.grid_weights.as_ref(), max_grid_pixels)?;
                &owned_prep
            }
        };
        let mut dep = sampling.depositor(conv, out_w, out_h)?;
        let n_gen = self.recipe.spatial.generated_count();
        if n_gen == 0 {
            let (img, st) = dep.finish();
            return Ok((img, st, 0));
        }
        let coords = self.geometry.coordinates;
        let (gw, gh) = (self.geometry.width, self.geometry.height);
        let uniform = matches!(self.recipe.spatial, PositionsRecipe::Uniform { .. });
        let policy = self.recipe.spatial.outside_policy();

        // Fast path: single component without faint-star filtering => population
        // block `bi` aligns 1-to-1 with spatial block `bi`! Every block in a
        // parallel wave is 100% independent.
        let single_unfiltered = self.recipe.pop_recipes.len() == 1
            && self.recipe.pop_recipes[0].recipe.faint_filter.is_none()
            && matches!(self.recipe.pop_recipes[0].recipe.sampling, pop::RecipeSampling::Count { .. });

        let mut marked_outside = 0usize;
        if single_unfiltered {
            let pop_rec = &self.recipe.pop_recipes[0].recipe;
            let iso = &self.isochrones[0];
            let comp = &self.recipe.pop_components[0];
            let pop_seed = Seed::parse(&pop_rec.seed_hex, "/recipe/seed")?;
            let pop_sampler = pop_rec.sampler()?;
            let pop_keys = [pop_rec.stage_key.as_str()];
            let band_prep = band_idx.map(|bi| {
                let cols = [iso.mags[bi].as_slice()];
                let off = comp.distance_modulus() + comp.extinction[bi];
                (PreparedIsochrone::new(&iso.initial_mass, &cols), off)
            });
            let dust = self.dust.as_ref().zip(band_idx).map(|(d, bi)| (d, d.transmissions(bi)));

            let n_blocks = n_gen.div_ceil(BLOCK);
            const WAVE_BLOCKS: usize = 8; // 524,288 stars (~12 MiB working set -> L2-resident!)
            let mut wave_x = Vec::new();
            let mut wave_y = Vec::new();
            let mut wave_w = Vec::new();
            let mut wave_m = Vec::new();
            let mut b0 = 0usize;
            while b0 < n_blocks {
                let b1 = (b0 + WAVE_BLOCKS).min(n_blocks);
                let wave_len = (b1 * BLOCK).min(n_gen) - b0 * BLOCK;
                wave_x.resize(wave_len, 0.0);
                wave_y.resize(wave_len, 0.0);
                if weight_scale.is_some() {
                    wave_w.resize(wave_len, 0.0);
                }
                if !uniform {
                    wave_m.resize(wave_len, false);
                }
                let res: Result<()> = if let (Some(scale), Some((bp, off))) = (weight_scale, &band_prep) {
                    if uniform {
                        wave_x.par_chunks_mut(BLOCK).zip(wave_y.par_chunks_mut(BLOCK)).zip(wave_w.par_chunks_mut(BLOCK)).enumerate().try_for_each_init(
                            || (vec![0.0f64; BLOCK], vec![0u32; BLOCK], vec![0.0f64; BLOCK], vec![0u8; BLOCK]),
                            |(ms, br, mags, lv), (k, ((bx, by), bw))| -> Result<()> {
                                let bi = b0 + k;
                                let len = bx.len();
                                self.recipe.spatial.fill_raw_block(prep, &self.geometry, bi, bx, by)?;
                                pop_sampler.sample_block(pop_seed, "population.mass", &pop_keys, bi, &mut ms[..len]);
                                bp.brackets_into(&ms[..len], &mut br[..len]);
                                bp.eval_column_into(0, &ms[..len], &br[..len], &mut mags[..len]);
                                let eff_scale = scale * fastmath::pow10_neg04(*off);
                                fastmath::pow10_neg04_scaled_slice(&mags[..len], eff_scale, bw);
                                if let Some((d, trans)) = &dust {
                                    d.levels_into(coords, bx, by, (bi * BLOCK) as u64, &mut lv[..len]);
                                    d.attenuate(&lv[..len], trans, bw);
                                }
                                Ok(())
                            },
                        )
                    } else {
                        wave_x
                            .par_chunks_mut(BLOCK)
                            .zip(wave_y.par_chunks_mut(BLOCK))
                            .zip(wave_w.par_chunks_mut(BLOCK))
                            .zip(wave_m.par_chunks_mut(BLOCK))
                            .enumerate()
                            .try_for_each_init(
                                || (vec![0.0f64; BLOCK], vec![0u32; BLOCK], vec![0.0f64; BLOCK], vec![0u8; BLOCK]),
                                |(ms, br, mags, lv), (k, (((bx, by), bw), bm))| -> Result<()> {
                                    let bi = b0 + k;
                                    let len = bx.len();
                                    self.recipe.spatial.fill_raw_block(prep, &self.geometry, bi, bx, by)?;
                                    for i in 0..len {
                                        bm[i] = coords.inside(bx[i], by[i], gw, gh);
                                    }
                                    pop_sampler.sample_block(pop_seed, "population.mass", &pop_keys, bi, &mut ms[..len]);
                                    bp.brackets_into(&ms[..len], &mut br[..len]);
                                    bp.eval_column_into(0, &ms[..len], &br[..len], &mut mags[..len]);
                                    let eff_scale = scale * fastmath::pow10_neg04(*off);
                                    fastmath::pow10_neg04_scaled_slice(&mags[..len], eff_scale, bw);
                                    if let Some((d, trans)) = &dust {
                                        d.levels_into(coords, bx, by, (bi * BLOCK) as u64, &mut lv[..len]);
                                        d.attenuate(&lv[..len], trans, bw);
                                    }
                                    Ok(())
                                },
                            )
                    }
                } else if uniform {
                    wave_x
                        .par_chunks_mut(BLOCK)
                        .zip(wave_y.par_chunks_mut(BLOCK))
                        .enumerate()
                        .try_for_each(|(k, (bx, by))| self.recipe.spatial.fill_raw_block(prep, &self.geometry, b0 + k, bx, by))
                } else {
                    wave_x.par_chunks_mut(BLOCK).zip(wave_y.par_chunks_mut(BLOCK)).zip(wave_m.par_chunks_mut(BLOCK)).enumerate().try_for_each(
                        |(k, ((bx, by), bm))| -> Result<()> {
                            self.recipe.spatial.fill_raw_block(prep, &self.geometry, b0 + k, bx, by)?;
                            for i in 0..bx.len() {
                                bm[i] = coords.inside(bx[i], by[i], gw, gh);
                            }
                            Ok(())
                        },
                    )
                };
                res?;
                if uniform {
                    dep.push_chunk(&wave_x, &wave_y, weight_scale.map(|_| wave_w.as_slice()), None, invalid)?;
                } else if policy == OutsidePolicy::Drop {
                    // Stars outside the frame were dropped during source construction
                    // so they are not counted as marked_outside_excluded.
                    let mut kx = Vec::with_capacity(wave_len);
                    let mut ky = Vec::with_capacity(wave_len);
                    let mut kw = weight_scale.map(|_| Vec::with_capacity(wave_len));
                    for i in 0..wave_len {
                        if wave_m[i] {
                            kx.push(wave_x[i]);
                            ky.push(wave_y[i]);
                            if let Some(ref mut wv) = kw {
                                wv.push(wave_w[i]);
                            }
                        }
                    }
                    dep.push_chunk(&kx, &ky, kw.as_deref(), None, invalid)?;
                } else {
                    marked_outside += wave_m.par_iter().filter(|v| !**v).count();
                    dep.push_chunk(&wave_x, &wave_y, weight_scale.map(|_| wave_w.as_slice()), Some(&wave_m), invalid)?;
                }
                b0 = b1;
            }
            let (img, st) = dep.finish();
            return Ok((img, st, marked_outside));
        }

        // General path (batches, faint-star filtering, or multi-component):
        // stream kept masses in ordered chunks and pair with matching spatial positions.
        let mut spatial_cursor = SpatialCursor::new(&self.recipe.spatial, prep, &self.geometry);
        let mut bx = Vec::new();
        let mut by = Vec::new();
        let mut bm = Vec::new();
        let mut bw = Vec::new();
        let mut br = Vec::new();
        let mut mags = Vec::new();
        let mut lv = Vec::new();
        let mut gen_index = 0u64;
        let dust = self.dust.as_ref().zip(band_idx).map(|(d, bi)| (d, d.transmissions(bi)));
        for (ci, (comp, (rec, iso))) in self.recipe.pop_components.iter().zip(self.recipe.pop_recipes.iter().zip(&self.isochrones)).enumerate() {
            let _ = ci;
            let band_prep = band_idx.map(|bi| {
                let cols = [iso.mags[bi].as_slice()];
                let off = comp.distance_modulus() + comp.extinction[bi];
                (PreparedIsochrone::new(&iso.initial_mass, &cols), off)
            });
            rec.recipe.stream_masses_ordered(iso, |ms| {
                let len = ms.len();
                bx.resize(len, 0.0);
                by.resize(len, 0.0);
                spatial_cursor.next_n(&mut bx, &mut by)?;
                if let (Some(scale), Some((bp, off))) = (weight_scale, &band_prep) {
                    br.resize(len, 0);
                    mags.resize(len, 0.0);
                    bw.resize(len, 0.0);
                    bp.brackets_into(ms, &mut br);
                    bp.eval_column_into(0, ms, &br, &mut mags);
                    let eff_scale = scale * fastmath::pow10_neg04(*off);
                    fastmath::pow10_neg04_scaled_slice(&mags, eff_scale, &mut bw);
                    if let Some((d, trans)) = &dust {
                        lv.resize(len, 0);
                        d.levels_into(coords, &bx, &by, gen_index, &mut lv);
                        d.attenuate(&lv, trans, &mut bw);
                    }
                }
                gen_index += len as u64;
                if uniform {
                    dep.push_chunk(&bx, &by, weight_scale.map(|_| bw.as_slice()), None, invalid)?;
                } else if policy == OutsidePolicy::Drop {
                    let mut kx = Vec::with_capacity(len);
                    let mut ky = Vec::with_capacity(len);
                    let mut kw = weight_scale.map(|_| Vec::with_capacity(len));
                    for i in 0..len {
                        if coords.inside(bx[i], by[i], gw, gh) {
                            kx.push(bx[i]);
                            ky.push(by[i]);
                            if let Some(ref mut wv) = kw {
                                wv.push(bw[i]);
                            }
                        }
                    }
                    dep.push_chunk(&kx, &ky, kw.as_deref(), None, invalid)?;
                } else {
                    bm.resize(len, false);
                    for i in 0..len {
                        bm[i] = coords.inside(bx[i], by[i], gw, gh);
                        if !bm[i] {
                            marked_outside += 1;
                        }
                    }
                    dep.push_chunk(&bx, &by, weight_scale.map(|_| bw.as_slice()), Some(&bm), invalid)?;
                }
                Ok(())
            })?;
        }
        let (img, st) = dep.finish();
        Ok((img, st, marked_outside))
    }

    /// Fused multi-band streaming deposition: generates `(x, y)`, `initial_mass`,
    /// and isochrone brackets ONCE across all requested `(band_idx, weight_scale)`
    /// pairs and deposits into all band images simultaneously (O(1) star RAM).
    #[allow(clippy::too_many_arguments)]
    pub fn deposit_multi_band_streaming(
        &self,
        band_specs: &[(usize, f64)],
        conv: Coordinates,
        out_w: usize,
        out_h: usize,
        prebuilt_spatial: Option<&PreparedSpatial>,
        max_grid_pixels: u64,
        invalid: InvalidPolicy,
        sampling: artpop_core::image::PointSampling,
    ) -> Result<Vec<(Image, DepositStats, usize)>> {
        let nb = band_specs.len();
        if nb <= 1 {
            return band_specs
                .iter()
                .map(|&(bi, scale)| self.deposit_streaming(Some(bi), Some(scale), conv, out_w, out_h, prebuilt_spatial, max_grid_pixels, invalid, sampling))
                .collect();
        }
        let single_unfiltered = self.recipe.pop_recipes.len() == 1
            && self.recipe.pop_recipes[0].recipe.faint_filter.is_none()
            && matches!(self.recipe.pop_recipes[0].recipe.sampling, pop::RecipeSampling::Count { .. });
        if !single_unfiltered {
            // General fallback (batched/cutoff/multi-component): reuse streaming path per band.
            return band_specs
                .iter()
                .map(|&(bi, scale)| self.deposit_streaming(Some(bi), Some(scale), conv, out_w, out_h, prebuilt_spatial, max_grid_pixels, invalid, sampling))
                .collect();
        }
        let owned_prep;
        let prep = match prebuilt_spatial {
            Some(p) => p,
            None => {
                owned_prep = self.recipe.spatial.prepare(self.grid_weights.as_ref(), max_grid_pixels)?;
                &owned_prep
            }
        };
        let mut deps: Vec<Depositor> = (0..nb).map(|_| sampling.depositor(conv, out_w, out_h)).collect::<Result<_>>()?;
        let n_gen = self.recipe.spatial.generated_count();
        if n_gen == 0 {
            return Ok(deps
                .into_iter()
                .map(|d| {
                    let (img, st) = d.finish();
                    (img, st, 0)
                })
                .collect());
        }
        let coords = self.geometry.coordinates;
        let (gw, gh) = (self.geometry.width, self.geometry.height);
        let uniform = matches!(self.recipe.spatial, PositionsRecipe::Uniform { .. });
        let policy = self.recipe.spatial.outside_policy();

        let pop_rec = &self.recipe.pop_recipes[0].recipe;
        let iso = &self.isochrones[0];
        let comp = &self.recipe.pop_components[0];
        let pop_seed = Seed::parse(&pop_rec.seed_hex, "/recipe/seed")?;
        let pop_sampler = pop_rec.sampler()?;
        let pop_keys = [pop_rec.stage_key.as_str()];
        let cols: Vec<&[f64]> = band_specs.iter().map(|&(bi, _)| iso.mags[bi].as_slice()).collect();
        let prep_iso = PreparedIsochrone::new(&iso.initial_mass, &cols);
        let eff_scales: Vec<f64> = band_specs.iter().map(|&(bi, scale)| scale * fastmath::pow10_neg04(comp.distance_modulus() + comp.extinction[bi])).collect();
        let dust_trans: Option<Vec<Vec<f64>>> = self.dust.as_ref().map(|d| band_specs.iter().map(|&(bi, _)| d.transmissions(bi)).collect());

        let n_blocks = n_gen.div_ceil(BLOCK);
        const WAVE_BLOCKS: usize = 8; // 524,288 stars (~20 MiB working set)
        let mut wave_x = Vec::new();
        let mut wave_y = Vec::new();
        let mut wave_m = Vec::new();
        let mut wave_ws: Vec<Vec<f64>> = vec![Vec::new(); nb];
        let mut marked_outside = 0usize;
        let mut b0 = 0usize;

        while b0 < n_blocks {
            let b1 = (b0 + WAVE_BLOCKS).min(n_blocks);
            let wave_len = (b1 * BLOCK).min(n_gen) - b0 * BLOCK;
            wave_x.resize(wave_len, 0.0);
            wave_y.resize(wave_len, 0.0);
            if !uniform {
                wave_m.resize(wave_len, false);
            }
            for w in &mut wave_ws {
                w.resize(wave_len, 0.0);
            }
            // SAFETY: each parallel block `k` writes disjoint slice `k*BLOCK..` into each `wave_ws[b]`.
            struct WPtr(*mut f64);
            unsafe impl Sync for WPtr {}
            unsafe impl Send for WPtr {}
            let w_ptrs: Vec<WPtr> = wave_ws.iter_mut().map(|v| WPtr(v.as_mut_ptr())).collect();
            let res: Result<()> = if uniform {
                wave_x.par_chunks_mut(BLOCK).zip(wave_y.par_chunks_mut(BLOCK)).enumerate().try_for_each_init(
                    || (vec![0.0f64; BLOCK], vec![0u32; BLOCK], vec![0.0f64; BLOCK], vec![0u8; BLOCK]),
                    |(ms, br, mags, lv), (k, (bx, by))| -> Result<()> {
                        let bi = b0 + k;
                        let len = bx.len();
                        let start = k * BLOCK;
                        self.recipe.spatial.fill_raw_block(prep, &self.geometry, bi, bx, by)?;
                        pop_sampler.sample_block(pop_seed, "population.mass", &pop_keys, bi, &mut ms[..len]);
                        prep_iso.brackets_into(&ms[..len], &mut br[..len]);
                        if let Some(d) = &self.dust {
                            d.levels_into(coords, bx, by, (bi * BLOCK) as u64, &mut lv[..len]);
                        }
                        for (b_i, ptr) in w_ptrs.iter().enumerate() {
                            prep_iso.eval_column_into(b_i, &ms[..len], &br[..len], &mut mags[..len]);
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(start), len) };
                            fastmath::pow10_neg04_scaled_slice(&mags[..len], eff_scales[b_i], dst);
                            if let (Some(d), Some(dt)) = (&self.dust, &dust_trans) {
                                d.attenuate(&lv[..len], &dt[b_i], dst);
                            }
                        }
                        Ok(())
                    },
                )
            } else {
                wave_x.par_chunks_mut(BLOCK).zip(wave_y.par_chunks_mut(BLOCK)).zip(wave_m.par_chunks_mut(BLOCK)).enumerate().try_for_each_init(
                    || (vec![0.0f64; BLOCK], vec![0u32; BLOCK], vec![0.0f64; BLOCK], vec![0u8; BLOCK]),
                    |(ms, br, mags, lv), (k, ((bx, by), bm))| -> Result<()> {
                        let bi = b0 + k;
                        let len = bx.len();
                        let start = k * BLOCK;
                        self.recipe.spatial.fill_raw_block(prep, &self.geometry, bi, bx, by)?;
                        for i in 0..len {
                            bm[i] = coords.inside(bx[i], by[i], gw, gh);
                        }
                        pop_sampler.sample_block(pop_seed, "population.mass", &pop_keys, bi, &mut ms[..len]);
                        prep_iso.brackets_into(&ms[..len], &mut br[..len]);
                        if let Some(d) = &self.dust {
                            d.levels_into(coords, bx, by, (bi * BLOCK) as u64, &mut lv[..len]);
                        }
                        for (b_i, ptr) in w_ptrs.iter().enumerate() {
                            prep_iso.eval_column_into(b_i, &ms[..len], &br[..len], &mut mags[..len]);
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(start), len) };
                            fastmath::pow10_neg04_scaled_slice(&mags[..len], eff_scales[b_i], dst);
                            if let (Some(d), Some(dt)) = (&self.dust, &dust_trans) {
                                d.attenuate(&lv[..len], &dt[b_i], dst);
                            }
                        }
                        Ok(())
                    },
                )
            };
            res?;

            if uniform {
                deps.par_iter_mut().zip(wave_ws.par_iter()).try_for_each(|(d, w)| d.push_chunk(&wave_x, &wave_y, Some(w), None, invalid))?;
            } else if policy == OutsidePolicy::Drop {
                let mut kx = Vec::with_capacity(wave_len);
                let mut ky = Vec::with_capacity(wave_len);
                let mut kws: Vec<Vec<f64>> = (0..nb).map(|_| Vec::with_capacity(wave_len)).collect();
                for i in 0..wave_len {
                    if wave_m[i] {
                        kx.push(wave_x[i]);
                        ky.push(wave_y[i]);
                        for b_i in 0..nb {
                            kws[b_i].push(wave_ws[b_i][i]);
                        }
                    }
                }
                deps.par_iter_mut().zip(kws.par_iter()).try_for_each(|(d, w)| d.push_chunk(&kx, &ky, Some(w), None, invalid))?;
            } else {
                marked_outside += wave_m.par_iter().filter(|v| !**v).count();
                deps.par_iter_mut().zip(wave_ws.par_iter()).try_for_each(|(d, w)| d.push_chunk(&wave_x, &wave_y, Some(w), Some(&wave_m), invalid))?;
            }
            b0 = b1;
        }
        Ok(deps
            .into_iter()
            .map(|d| {
                let (img, st) = d.finish();
                (img, st, marked_outside)
            })
            .collect())
    }

    /// Materialize a `SourceData` (only requested columns; used by `source.query`,
    /// `source.compose`, `plot.render`, or selection-filtered `observe.*`).
    pub fn materialize(&self, load: &crate::codec::SourceLoad, max_grid_pixels: u64) -> Result<crate::codec::SourceData> {
        if self.render_overlay.is_some() {
            return Err(Error::invalid(
                "/source",
                "Inline stars are a render overlay and have no population rows. Use simulate or an unselected observation to preserve the full source.",
            ));
        }
        let wanted: Vec<bool> =
            self.bands.iter().map(|b| load.bands.as_ref().is_none_or(|w| w.iter().any(|q| artpop_core::filters::bands_match(b, q)))).collect();
        if self.num_stars == 0 || self.recipe.spatial.generated_count() == 0 {
            let labels = if load.labels { self.labels.as_ref().map(|lab| (lab.clone(), Vec::new())) } else { None };
            return Ok(crate::codec::SourceData {
                geometry: self.geometry.clone(),
                bands: self.bands.clone(),
                magnitude_system: self.magnitude_system.clone(),
                x: Vec::new(),
                y: Vec::new(),
                inside: Vec::new(),
                mags: vec![Vec::new(); self.bands.len()],
                component: Vec::new(),
                star_index: Vec::new(),
                labels,
                smooth: self.smooth.clone(),
                components: self.components.clone(),
                provenance: self.provenance.clone(),
            });
        }
        let prep = self.recipe.spatial.prepare(self.grid_weights.as_ref(), max_grid_pixels)?;
        let pos = self.recipe.spatial.materialize(&prep, &self.geometry)?;
        let n_ret = pos.len();
        let mut mags: Vec<Vec<f64>> = wanted.iter().map(|&w| if w { artpop_core::mem::with_capacity(n_ret) } else { Vec::new() }).collect();
        let mut component = if load.component { artpop_core::mem::with_capacity(n_ret) } else { Vec::new() };
        let mut label_vals = if load.labels && self.labels.is_some() { Some(artpop_core::mem::with_capacity(n_ret)) } else { None };

        // If `pos.index` is `Some(idx)`, only retained indices are included.
        let kept_lookup: Option<&[u64]> = pos.index.as_deref();
        let mut next_kept_pos = 0usize;
        let mut global_star = 0u64;
        let label_type = self.recipe.label_type.as_deref();
        let phase_cats: Vec<&str> = pop::PHASE_LABELS.to_vec();

        for (ci, (comp, (rec, iso))) in self.recipe.pop_components.iter().zip(self.recipe.pop_recipes.iter().zip(&self.isochrones)).enumerate() {
            let wanted_bands: Vec<usize> = wanted.iter().enumerate().filter(|(_, w)| **w).map(|(b, _)| b).collect();
            let mut cols: Vec<&[f64]> = wanted_bands.iter().map(|&b| iso.mags[b].as_slice()).collect();
            let label_col_idx: Option<usize> = if label_vals.is_some() {
                match label_type {
                    Some("phases") | Some("eep") => iso.eep.as_deref().map(|c| {
                        let i = cols.len();
                        cols.push(c);
                        i
                    }),
                    Some("current_mass") | Some("star_mass") => {
                        let i = cols.len();
                        cols.push(&iso.current_mass);
                        Some(i)
                    }
                    Some("log_L") => iso.log_l.as_deref().map(|c| {
                        let i = cols.len();
                        cols.push(c);
                        i
                    }),
                    Some("log_Teff") => iso.log_teff.as_deref().map(|c| {
                        let i = cols.len();
                        cols.push(c);
                        i
                    }),
                    Some(b) if self.bands.iter().any(|x| x == b) => {
                        let bi = self.bands.iter().position(|x| x == b).unwrap();
                        let i = cols.len();
                        cols.push(&iso.mags[bi]);
                        Some(i)
                    }
                    _ => None,
                }
            } else {
                None
            };
            let prep_iso = (!cols.is_empty()).then(|| PreparedIsochrone::new(&iso.initial_mass, &cols));
            let offsets: Vec<f64> = wanted_bands.iter().map(|&b| comp.distance_modulus() + comp.extinction[b]).collect();
            // Gather kept masses for this component in exact order, then interpolate all
            // requested columns in parallel across chunks (instead of single-threaded per chunk).
            let mut comp_ms: Vec<f64> = Vec::with_capacity((comp.num_discrete as usize).min(n_ret));
            let mut comp_gids: Vec<u64> =
                if label_vals.is_some() && label_type == Some("star_id") { Vec::with_capacity((comp.num_discrete as usize).min(n_ret)) } else { Vec::new() };
            let need_gids = label_vals.is_some() && label_type == Some("star_id");
            rec.recipe.stream_masses_ordered(iso, |ms| {
                if let Some(idx_list) = kept_lookup {
                    for &m in ms {
                        let gid = global_star;
                        global_star += 1;
                        if next_kept_pos < idx_list.len() && idx_list[next_kept_pos] == gid {
                            comp_ms.push(m);
                            if need_gids {
                                comp_gids.push(gid);
                            }
                            next_kept_pos += 1;
                        }
                    }
                } else {
                    let g0 = global_star;
                    global_star += ms.len() as u64;
                    comp_ms.extend_from_slice(ms);
                    if need_gids {
                        comp_gids.extend(g0..global_star);
                    }
                }
                Ok(())
            })?;
            let cn = comp_ms.len();
            if cn == 0 {
                continue;
            }
            if load.component {
                component.extend(std::iter::repeat_n(ci as u32, cn));
            }
            if let Some(ref pi) = prep_iso {
                const CHUNK: usize = 1 << 15; // 32,768 stars -> L2-resident brackets
                let n_chunks = cn.div_ceil(CHUNK);
                let base_lens: Vec<usize> = wanted_bands.iter().map(|&bi| mags[bi].len()).collect();
                for &bi in &wanted_bands {
                    let new_len = mags[bi].len() + cn;
                    mags[bi].resize(new_len, 0.0);
                }
                let lv_base = label_vals.as_ref().map_or(0, Vec::len);
                if let Some(ref mut lv) = label_vals {
                    lv.resize(lv_base + cn, 0.0);
                }
                // SAFETY: each parallel chunk `c` writes strictly disjoint slice `[c*CHUNK..]`
                // into each band's output vector and optional `label_vals`.
                struct MutPtr(*mut f64);
                unsafe impl Sync for MutPtr {}
                unsafe impl Send for MutPtr {}
                let band_ptrs: Vec<MutPtr> =
                    wanted_bands.iter().zip(&base_lens).map(|(&bi, &base)| MutPtr(unsafe { mags[bi].as_mut_ptr().add(base) })).collect();
                let lv_ptr: Option<MutPtr> = label_vals.as_mut().map(|lv| MutPtr(unsafe { lv.as_mut_ptr().add(lv_base) }));
                let label_band_off = label_type.and_then(|b| self.bands.iter().position(|x| x == b)).map(|bi| comp.distance_modulus() + comp.extinction[bi]);
                (0..n_chunks).into_par_iter().for_each_init(
                    || (vec![0u32; CHUNK], vec![0.0f64; CHUNK]),
                    |(br, tmp), c| {
                        let start = c * CHUNK;
                        let end = (start + CHUNK).min(cn);
                        let len = end - start;
                        let ms_ch = &comp_ms[start..end];
                        pi.brackets_into(ms_ch, &mut br[..len]);
                        for (k, ptr) in band_ptrs.iter().enumerate() {
                            pi.eval_column_into(k, ms_ch, &br[..len], &mut tmp[..len]);
                            let off = offsets[k];
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(start), len) };
                            for (d, &v) in dst.iter_mut().zip(&tmp[..len]) {
                                *d = v + off;
                            }
                        }
                        if let Some(ref lp) = lv_ptr {
                            let dst = unsafe { std::slice::from_raw_parts_mut(lp.0.add(start), len) };
                            match label_type {
                                Some("phases") => {
                                    pi.eval_column_into(label_col_idx.unwrap(), ms_ch, &br[..len], &mut tmp[..len]);
                                    for (d, &e) in dst.iter_mut().zip(&tmp[..len]) {
                                        *d = phase_cats.iter().position(|cat| *cat == pop::phase_label(e)).map_or(f64::NAN, |k| k as f64);
                                    }
                                }
                                Some("initial_mass") => dst.copy_from_slice(ms_ch),
                                Some("component") => dst.fill(ci as f64),
                                Some("star_id") => {
                                    for (d, &g) in dst.iter_mut().zip(&comp_gids[start..end]) {
                                        *d = g as f64;
                                    }
                                }
                                Some(_) if label_band_off.is_some() => {
                                    let off = label_band_off.unwrap();
                                    pi.eval_column_into(label_col_idx.unwrap(), ms_ch, &br[..len], &mut tmp[..len]);
                                    for (d, &v) in dst.iter_mut().zip(&tmp[..len]) {
                                        *d = v + off;
                                    }
                                }
                                Some(_) => {
                                    if let Some(lci) = label_col_idx {
                                        pi.eval_column_into(lci, ms_ch, &br[..len], dst);
                                    }
                                }
                                None => {}
                            }
                        }
                    },
                );
            } else if let Some(ref mut lv) = label_vals {
                match label_type {
                    Some("initial_mass") => lv.extend_from_slice(&comp_ms),
                    Some("component") => lv.extend(std::iter::repeat_n(ci as f64, cn)),
                    Some("star_id") => lv.extend(comp_gids.iter().map(|&g| g as f64)),
                    _ => {}
                }
            }
        }
        if let Some(d) = &self.dust {
            // Same key as rendering: the star's index in the generated sequence.
            d.add_extinction(self.geometry.coordinates, &pos.x, &pos.y, |j| kept_lookup.map_or(j as u64, |k| k[j]), &mut mags);
        }
        let labels = match (&self.labels, label_vals) {
            (Some(lab), Some(vals)) => Some((lab.clone(), vals)),
            _ => None,
        };
        let star_index = if load.star_index { pos.index.unwrap_or_else(|| (0..n_ret as u64).collect()) } else { Vec::new() };
        Ok(crate::codec::SourceData {
            geometry: self.geometry.clone(),
            bands: self.bands.clone(),
            magnitude_system: self.magnitude_system.clone(),
            x: pos.x,
            y: pos.y,
            inside: pos.inside,
            mags,
            component,
            star_index,
            labels,
            smooth: self.smooth.clone(),
            components: self.components.clone(),
            provenance: self.provenance.clone(),
        })
    }
}

/// Sequential block cursor over a [`PositionsRecipe`] for lockstep pairing with
/// arbitrary-length kept-mass chunks (e.g. faint-filtered or batched populations).
struct SpatialCursor<'a> {
    recipe: &'a PositionsRecipe,
    prep: &'a PreparedSpatial,
    geom: &'a Geometry,
    total: usize,
    block_idx: usize,
    offset_in_block: usize,
    buf_x: Vec<f64>,
    buf_y: Vec<f64>,
    buf_len: usize,
}

impl<'a> SpatialCursor<'a> {
    fn new(recipe: &'a PositionsRecipe, prep: &'a PreparedSpatial, geom: &'a Geometry) -> SpatialCursor<'a> {
        SpatialCursor {
            recipe,
            prep,
            geom,
            total: recipe.generated_count(),
            block_idx: 0,
            offset_in_block: 0,
            buf_x: Vec::new(),
            buf_y: Vec::new(),
            buf_len: 0,
        }
    }

    fn next_n(&mut self, dst_x: &mut [f64], dst_y: &mut [f64]) -> Result<()> {
        let mut written = 0usize;
        let need = dst_x.len();
        while written < need {
            if self.offset_in_block >= self.buf_len {
                let b_start = self.block_idx * BLOCK;
                let b_len = BLOCK.min(self.total.saturating_sub(b_start));
                if b_len == 0 {
                    return Err(Error::internal("Spatial cursor exhausted before population stars."));
                }
                self.buf_x.resize(b_len, 0.0);
                self.buf_y.resize(b_len, 0.0);
                self.recipe.fill_raw_block(self.prep, self.geom, self.block_idx, &mut self.buf_x, &mut self.buf_y)?;
                self.buf_len = b_len;
                self.offset_in_block = 0;
                self.block_idx += 1;
            }
            let avail = self.buf_len - self.offset_in_block;
            let take = avail.min(need - written);
            dst_x[written..written + take].copy_from_slice(&self.buf_x[self.offset_in_block..self.offset_in_block + take]);
            dst_y[written..written + take].copy_from_slice(&self.buf_y[self.offset_in_block..self.offset_in_block + take]);
            self.offset_in_block += take;
            written += take;
        }
        Ok(())
    }
}

/// Build bundle `(metadata, members)` for a compact self-contained source.
#[allow(clippy::too_many_arguments)]
pub fn source_recipe_bundle(
    geometry: &Geometry,
    bands: &[String],
    magnitude_system: &str,
    num_stars: usize,
    inside_count: usize,
    labels: Option<&Labels>,
    smooth: &[SmoothComponent],
    components: &[Value],
    provenance: Value,
    recipe: &SourceRecipe,
    isochrones: &[Isochrone],
    grid_weights: Option<&WeightGrid>,
) -> (Value, Vec<Member>) {
    let mut members = Vec::new();
    for (rec, iso) in recipe.pop_recipes.iter().zip(isochrones) {
        members.extend(embed_isochrone_members(&rec.iso_prefix, iso));
    }
    if let Some(g) = grid_weights {
        members.push(Member::f64("grid_weights", &g.weights, vec![g.height, g.width], None));
    }
    let meta = json!({
        "geometry": geometry,
        "bands": bands,
        "magnitude_system": magnitude_system,
        "num_stars": num_stars,
        "inside": inside_count,
        "labels": labels,
        "smooth_components": smooth,
        "components": components,
        "provenance": provenance,
        "source_recipe": recipe,
    });
    (meta, members)
}

/// Build bundle `(metadata, members)` for a compact self-contained positions artifact.
pub fn positions_recipe_bundle(
    recipe: &PositionsRecipe,
    geometry: &Geometry,
    generated: u64,
    retained: usize,
    outside: u64,
    sampling: Value,
    grid_weights: Option<&WeightGrid>,
) -> (Value, Vec<Member>) {
    let mut members = Vec::new();
    if let Some(g) = grid_weights {
        members.push(Member::f64("grid_weights", &g.weights, vec![g.height, g.width], None));
    }
    let meta = json!({
        "geometry": geometry,
        "generated": generated,
        "retained": retained,
        "outside": outside,
        "sampling": sampling,
        "positions_recipe": recipe,
    });
    (meta, members)
}

/// Try loading a `PositionsRecipe` (+ optional embedded `WeightGrid`) from a positions artifact.
pub fn try_load_positions_recipe(l: &Loaded) -> Result<Option<(PositionsRecipe, Geometry, Option<WeightGrid>)>> {
    let Some(val) = l.manifest.metadata.get("positions_recipe") else {
        return Ok(None);
    };
    let recipe: PositionsRecipe =
        serde_json::from_value(val.clone()).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Invalid positions_recipe: {e}")))?;
    let geom: Geometry = l.meta("geometry")?;
    let grid = if let PositionsRecipe::Grid { grid_width, grid_height, .. } = recipe {
        if l.has("grid_weights") {
            let w = l.f64s("grid_weights")?;
            Some(WeightGrid::from_weights(grid_width, grid_height, w)?)
        } else {
            None
        }
    } else {
        None
    };
    Ok(Some((recipe, geom, grid)))
}
