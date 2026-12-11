//! Stellar populations: discrete sampled stars plus unresolved moments.
//!
//! A population is a list of components (one per simple stellar population)
//! and a structure-of-arrays catalog of discrete stars. Each component keeps
//! its own distance, per-band extinction, and unresolved light as expected
//! count, current mass, and per-band first/second **absolute** flux moments
//! (flux at 10 pc, magnitude zero point 0). Apparent first moments scale by
//! `10^(-0.4 (DM + A_b))` and second moments by its square, so surface
//! brightness fluctuations respond to extinction consistently.

use crate::error::{Error, ErrorCode, Result};
use crate::imf::{self, Imf, Moment, SamplingAlgorithm, StoppingPolicy};
use crate::isochrone::{Isochrone, RemnantModel};
use crate::rng::Seed;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CutoffFrame {
    /// Apparent magnitude including extinction (rust-v1 default).
    Observed,
    /// Apparent magnitude without extinction (ArtPop 0.1.2 convention).
    IntrinsicApparent,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MagLimit {
    pub magnitude: f64,
    pub band: String,
    pub frame: CutoffFrame,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Normalization {
    Count { value: u64 },
    CurrentMass { value: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SamplingMode {
    /// ArtPop 0.1.2 parity: draw all live stars with `initial_mass >= mass_limit`
    /// and transfer evolved faint stars (e.g. post-AGB/WD tracks) to unresolved light.
    #[default]
    #[serde(rename = "artpop_012")]
    ArtPop012,
    /// Sample strictly from the initial-mass intervals whose stars are brighter than `mag_limit`
    /// (zero wasted draws on faint post-AGB/WD tracks; integrates all faint tracks analytically).
    BrightIntervals,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingRegime {
    /// Every star sampled individually.
    Discrete,
    /// Bright stars sampled; faint stars integrated.
    Partial,
    /// The limit is brighter than every star: everything is unresolved.
    Unresolved,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SampleFraction {
    pub regime: SamplingRegime,
    pub mass_limit: f64,
    pub frac_num_sampled: f64,
    pub frac_mass_sampled: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct Unresolved {
    /// Expected number of stars represented by the moments.
    pub expected_count: f64,
    pub current_mass: f64,
    /// Per band: sum of absolute fluxes, `Σ 10^(-0.4 M)`.
    pub flux1_abs: Vec<f64>,
    /// Per band: sum of squared absolute fluxes, `Σ 10^(-0.8 M)`.
    pub flux2_abs: Vec<f64>,
}

impl Unresolved {
    pub fn is_empty(&self) -> bool {
        self.expected_count == 0.0 && self.flux1_abs.iter().all(|f| *f == 0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Component {
    pub id: u32,
    pub label: String,
    /// Isochrone identity (artifact id and model metadata) for provenance.
    pub isochrone: serde_json::Value,
    pub imf: Imf,
    pub distance_pc: f64,
    /// Extinction in magnitudes for each population filter.
    pub extinction: Vec<f64>,
    pub mag_limit: Option<MagLimit>,
    pub sample_fraction: SampleFraction,
    pub normalization: Normalization,
    pub add_remnants: bool,
    pub remnant_model: RemnantModel,
    pub remnants_factor: f64,
    /// Formed mass including remnants (ArtPop `total_mass`).
    pub total_mass: f64,
    /// Current mass in living stars, discrete plus unresolved.
    pub live_star_mass: f64,
    /// Current mass of discrete stars.
    pub sampled_mass: f64,
    /// Sum of discrete initial masses (not the full formed mass).
    pub discrete_initial_mass: f64,
    pub num_discrete: u64,
    pub unresolved: Unresolved,
    /// Precomputed per-band discrete absolute flux sums `Σ 10^(-0.4 M)` and
    /// `Σ 10^(-0.8 M)` across all discrete stars of this component (empty if
    /// not populated by legacy builders); enables O(1) exact photometry!
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discrete_flux1_abs: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discrete_flux2_abs: Vec<f64>,
    pub sampling: serde_json::Value,
}

impl Component {
    pub fn distance_modulus(&self) -> f64 {
        5.0 * self.distance_pc.log10() - 5.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Catalog {
    /// Star identifiers; `None` means the identity `0..n` (never materialized).
    pub star_id: Option<Vec<u64>>,
    pub component: Vec<u32>,
    pub initial_mass: Vec<f64>,
    pub current_mass: Vec<f64>,
    /// Absolute magnitudes `[filter][star]`.
    pub abs_mags: Vec<Vec<f64>>,
    pub eep: Option<Vec<f64>>,
    pub log_l: Option<Vec<f64>>,
    pub log_teff: Option<Vec<f64>>,
}

impl Catalog {
    pub fn len(&self) -> usize {
        self.initial_mass.len()
    }

    /// Identifier of star `i`.
    #[inline]
    pub fn star_id_at(&self, i: usize) -> u64 {
        match &self.star_id {
            Some(v) => v[i],
            None => i as u64,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.initial_mass.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Population {
    pub filters: Vec<String>,
    pub magnitude_system: String,
    pub components: Vec<Component>,
    pub catalog: Catalog,
}

pub struct BuildSpec<'a> {
    pub isochrone: &'a Isochrone,
    pub isochrone_identity: serde_json::Value,
    pub normalization: Normalization,
    pub imf: Imf,
    pub distance_pc: f64,
    pub extinction: Vec<f64>,
    pub mag_limit: Option<MagLimit>,
    /// Sample individual stars (`true`, default) or build a purely unresolved smooth population (`false`).
    pub resolved: bool,
    pub add_remnants: bool,
    pub remnant_model: RemnantModel,
    pub mass_tolerance: f64,
    pub algorithm: SamplingAlgorithm,
    pub num_edges: usize,
    pub stopping: StoppingPolicy,
    pub mode: SamplingMode,
    pub max_stars: u64,
    pub label: String,
}

pub fn distance_modulus(distance_pc: f64) -> f64 {
    5.0 * distance_pc.log10() - 5.0
}

/// Convert a target integrated apparent magnitude `target_mag` in `band` into the
/// equivalent current stellar mass (Msun, including remnants if `add_remnants`).
#[allow(clippy::too_many_arguments)]
pub fn total_mag_to_current_mass(
    iso: &Isochrone,
    imf: &Imf,
    band: &str,
    target_mag: f64,
    frame: CutoffFrame,
    distance_pc: f64,
    extinction: &[f64],
    add_remnants: bool,
    remnant_model: &RemnantModel,
) -> Result<f64> {
    crate::error::require_positive(distance_pc, "/distance", "Distance")?;
    if !target_mag.is_finite() {
        return Err(Error::nonfinite("/normalization/value", "Target total magnitude must be finite."));
    }
    let b = iso.filter_index(band).map_err(|e| e.at("/normalization/band"))?;
    let shift = distance_modulus(distance_pc) + if frame == CutoffFrame::Observed { extinction[b] } else { 0.0 };
    let abs_target = target_mag - shift;
    let m_ssp_mass = iso.ssp_mag(band, imf, Moment::Mass)?;
    let (iso_lo, iso_hi) = (iso.m_min(), iso.m_max());
    let remnants_factor = if add_remnants {
        let without = iso.ssp_surviving_mass(imf, None, None, None)?.total;
        let with = iso.ssp_surviving_mass(imf, None, None, Some(remnant_model))?.total;
        without / with
    } else {
        1.0
    };
    let mass_loss = iso.ssp_surviving_mass(imf, Some(iso_lo), Some(iso_hi), None)?.total;
    let live_initial = 10f64.powf(0.4 * (m_ssp_mass - abs_target));
    let current_mass = live_initial * mass_loss / remnants_factor;
    if !(current_mass > 0.0 && current_mass.is_finite()) {
        return Err(Error::domain("/normalization/value", "Target total magnitude corresponds to a non-finite or non-positive stellar mass."));
    }
    Ok(current_mass)
}

/// Disjoint initial-mass intervals `[(a_0, b_0), ...]` where the linearly interpolated
/// isochrone magnitude in `limit.band` is `<= limit.magnitude - shift`.
pub fn bright_mass_intervals(iso: &Isochrone, limit: &MagLimit, distance_pc: f64, extinction: &[f64]) -> Result<Vec<(f64, f64)>> {
    let b = iso.filter_index(&limit.band).map_err(|e| e.at("/mag_limit/band"))?;
    let shift = distance_modulus(distance_pc) + if limit.frame == CutoffFrame::Observed { extinction[b] } else { 0.0 };
    let cutoff = limit.magnitude - shift;
    let mags = &iso.mags[b];
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    for i in 0..iso.len().saturating_sub(1) {
        let m0 = iso.initial_mass[i];
        let m1 = iso.initial_mass[i + 1];
        if !(m1 > m0) {
            continue;
        }
        let y0 = mags[i];
        let y1 = mags[i + 1];
        let b0 = y0 <= cutoff;
        let b1 = y1 <= cutoff;
        let seg = if b0 && b1 {
            Some((m0, m1))
        } else if b0 != b1 {
            let t = ((cutoff - y0) / (y1 - y0)).clamp(0.0, 1.0);
            let mx = m0 + t * (m1 - m0);
            if b0 && mx > m0 {
                Some((m0, mx))
            } else if b1 && m1 > mx {
                Some((mx, m1))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((a, b_hi)) = seg {
            if let Some(last) = intervals.last_mut()
                && (last.1 - a).abs() <= 1e-14 * a.abs().max(1.0)
            {
                last.1 = b_hi;
            } else {
                intervals.push((a, b_hi));
            }
        }
    }
    // Filter out degenerate sub-epsilon slivers (e.g. when `mag_limit` lands within
    // floating-point rounding of an isochrone node) so IMF tabulation cannot divide by zero.
    intervals.retain(|&(a, b_hi)| b_hi - a > 1e-12 * a.abs().max(1.0));
    Ok(intervals)
}

/// Per-row number-normalized IMF weights strictly OUTSIDE the bright mass intervals `bright`
/// (sums to `1 - frac_num_brighter`; covers both faint MS and faint post-AGB/WD tracks).
fn faint_imf_weights(iso: &Isochrone, imf: &Imf, bright: &[(f64, f64)]) -> Vec<f64> {
    let (lo, hi) = (iso.m_min(), iso.m_max());
    let norm = imf.number(lo, hi);
    let mini = &iso.initial_mass;
    let n = mini.len();
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let m1 = if i == 0 { lo } else { mini[i] - 0.5 * (mini[i] - mini[i - 1]) };
        let m2 = if i == n - 1 { mini[i] } else { mini[i] + 0.5 * (mini[i + 1] - mini[i]) };
        let cell_n = imf.number(m1, m2);
        let mut bright_n = 0.0;
        for &(a, b) in bright {
            let oa = m1.max(a);
            let ob = m2.min(b);
            if ob > oa {
                bright_n += imf.number(oa, ob);
            }
        }
        w.push(((cell_n - bright_n).max(0.0)) / norm);
    }
    w
}

/// IMF mass sampler supporting either one contiguous interval `[m_min, m_max]`
/// or a union of disjoint bright initial-mass intervals.
#[derive(Clone)]
pub enum MassSampler {
    Single(imf::Sampler),
    Multi {
        cum: Vec<f64>,
        samplers: Vec<imf::Sampler>,
    },
}

impl MassSampler {
    pub fn single(imf: &Imf, m_min: f64, m_max: f64, algorithm: SamplingAlgorithm, num_edges: usize) -> Result<Self> {
        Ok(MassSampler::Single(imf::Sampler::new(imf, m_min, m_max, algorithm, num_edges)?))
    }

    pub fn multi(imf: &Imf, intervals: &[(f64, f64)], algorithm: SamplingAlgorithm, num_edges: usize) -> Result<Self> {
        if intervals.len() == 1 {
            return Self::single(imf, intervals[0].0, intervals[0].1, algorithm, num_edges);
        }
        let weights: Vec<f64> = intervals.iter().map(|&(a, b)| imf.number(a, b)).collect();
        let total: f64 = weights.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return Err(Error::new(ErrorCode::NumericalConvergence, "Bright mass intervals have zero IMF weight."));
        }
        let mut cum = Vec::with_capacity(intervals.len());
        let mut acc = 0.0;
        let mut samplers = Vec::with_capacity(intervals.len());
        for (&(a, b), &w) in intervals.iter().zip(&weights) {
            acc += w / total;
            cum.push(acc);
            samplers.push(imf::Sampler::new(imf, a, b, algorithm, num_edges)?);
        }
        if let Some(last) = cum.last_mut() {
            *last = 1.0;
        }
        Ok(MassSampler::Multi { cum, samplers })
    }

    #[inline]
    pub fn quantile(&self, u: f64) -> f64 {
        match self {
            MassSampler::Single(s) => s.quantile(u),
            MassSampler::Multi { cum, samplers } => {
                let mut prev = 0.0;
                for (i, &c) in cum.iter().enumerate() {
                    if u < c || i + 1 == cum.len() {
                        let span = (c - prev).max(1e-30);
                        let u_loc = ((u - prev) / span).clamp(0.0, 1.0 - f64::EPSILON);
                        return samplers[i].quantile(u_loc);
                    }
                    prev = c;
                }
                samplers.last().unwrap().quantile(1.0 - f64::EPSILON)
            }
        }
    }

    pub fn sample_block(&self, seed: Seed, stage: &str, keys: &[&str], block_idx: usize, out: &mut [f64]) {
        match self {
            MassSampler::Single(s) => s.sample_block(seed, stage, keys, block_idx, out),
            MassSampler::Multi { .. } => {
                let block = format!("block{block_idx}");
                let mut all: Vec<&str> = Vec::with_capacity(keys.len() + 1);
                all.extend_from_slice(keys);
                all.push(&block);
                let mut st = seed.stream(stage, &all);
                for v in out.iter_mut() {
                    *v = self.quantile(st.uniform());
                }
            }
        }
    }

    pub fn sample(&self, n: usize, seed: Seed, stage: &str, keys: &[&str]) -> Vec<f64> {
        match self {
            MassSampler::Single(s) => s.sample(n, seed, stage, keys),
            MassSampler::Multi { .. } => {
                let mut out = crate::mem::zeroed_f64(n);
                crate::rng::par_blocks(seed, stage, keys, &mut out, |st, chunk| {
                    for v in chunk.iter_mut() {
                        *v = self.quantile(st.uniform());
                    }
                });
                out
            }
        }
    }
}

/// Pre-flight draw/keep estimate for a population build (used by `system.estimate`,
/// `population.sample-fraction`, and actionable `RESOURCE_LIMIT` diagnostics).
#[derive(Debug, Clone, Serialize)]
pub struct PopulationEstimate {
    pub regime: SamplingRegime,
    pub mass_limit_msun: f64,
    pub frac_num_sampled: f64,
    pub frac_mass_sampled: f64,
    pub frac_num_brighter_than_limit: f64,
    pub expected_draws: u64,
    pub expected_kept_stars: u64,
    pub expected_unresolved_stars: u64,
    pub bright_intervals_expected_draws: u64,
    pub exceeds_max_stars: bool,
    pub max_stars: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_population(
    iso: &Isochrone,
    imf: &Imf,
    normalization: Normalization,
    distance_pc: f64,
    extinction: &[f64],
    mag_limit: Option<&MagLimit>,
    resolved: bool,
    add_remnants: bool,
    remnant_model: &RemnantModel,
    mode: SamplingMode,
    max_stars: u64,
) -> Result<PopulationEstimate> {
    let (iso_lo, iso_hi) = (iso.m_min(), iso.m_max());
    let total_num_int = imf.number(iso_lo, iso_hi);
    let total_mass_int = imf.mass(iso_lo, iso_hi);
    let remnants_factor = if add_remnants {
        let without = iso.ssp_surviving_mass(imf, None, None, None)?.total;
        let with = iso.ssp_surviving_mass(imf, None, None, Some(remnant_model))?.total;
        without / with
    } else {
        1.0
    };
    let total_stars_expected: f64 = match normalization {
        Normalization::Count { value } => value as f64,
        Normalization::CurrentMass { value } => {
            let mass_loss = iso.ssp_surviving_mass(imf, Some(iso_lo), Some(iso_hi), None)?.total;
            let live_initial = value * remnants_factor / mass_loss;
            live_initial * total_num_int / total_mass_int
        }
    };
    if !resolved {
        return Ok(PopulationEstimate {
            regime: SamplingRegime::Unresolved,
            mass_limit_msun: iso_hi,
            frac_num_sampled: 0.0,
            frac_mass_sampled: 0.0,
            frac_num_brighter_than_limit: 0.0,
            expected_draws: 0,
            expected_kept_stars: 0,
            expected_unresolved_stars: total_stars_expected.round().min(u64::MAX as f64) as u64,
            bright_intervals_expected_draws: 0,
            exceeds_max_stars: false,
            max_stars,
        });
    }
    let frac = sample_fraction(iso, imf, mag_limit, distance_pc, extinction)?;
    let (frac_bright_num, frac_bright_mass) = match mag_limit {
        Some(lim) if frac.regime != SamplingRegime::Unresolved => {
            let ivs = bright_mass_intervals(iso, lim, distance_pc, extinction)?;
            let bn: f64 = ivs.iter().map(|&(a, b)| imf.number(a, b)).sum();
            let bm: f64 = ivs.iter().map(|&(a, b)| imf.mass(a, b)).sum();
            ((bn / total_num_int).clamp(0.0, 1.0), (bm / total_mass_int).clamp(0.0, 1.0))
        }
        Some(_) => (0.0, 0.0),
        None => (1.0, 1.0),
    };
    let artpop_draws_f = match normalization {
        Normalization::Count { value } => (value as f64 * frac.frac_num_sampled).floor(),
        Normalization::CurrentMass { .. } => {
            if frac.regime == SamplingRegime::Unresolved {
                0.0
            } else {
                total_stars_expected * frac.frac_num_sampled
            }
        }
    };
    let bright_draws_f = match normalization {
        Normalization::Count { value } => (value as f64 * frac_bright_num).floor(),
        Normalization::CurrentMass { .. } => {
            if frac.regime == SamplingRegime::Unresolved || frac_bright_num <= 0.0 {
                0.0
            } else {
                total_stars_expected * frac_bright_num
            }
        }
    };
    let _ = frac_bright_mass;
    let expected_draws = match mode {
        SamplingMode::ArtPop012 => artpop_draws_f.round().min(u64::MAX as f64) as u64,
        SamplingMode::BrightIntervals => bright_draws_f.round().min(u64::MAX as f64) as u64,
    };
    let expected_kept = bright_draws_f.round().min(u64::MAX as f64) as u64;
    let expected_unres = (total_stars_expected - bright_draws_f).max(0.0).round().min(u64::MAX as f64) as u64;
    let exceeds = match normalization {
        Normalization::Count { value } => value > max_stars && mode == SamplingMode::ArtPop012 || expected_draws > max_stars,
        Normalization::CurrentMass { .. } => expected_draws > max_stars,
    };
    Ok(PopulationEstimate {
        regime: frac.regime,
        mass_limit_msun: frac.mass_limit,
        frac_num_sampled: frac.frac_num_sampled,
        frac_mass_sampled: frac.frac_mass_sampled,
        frac_num_brighter_than_limit: frac_bright_num,
        expected_draws,
        expected_kept_stars: expected_kept,
        expected_unresolved_stars: expected_unres,
        bright_intervals_expected_draws: bright_draws_f.round().min(u64::MAX as f64) as u64,
        exceeds_max_stars: exceeds,
        max_stars,
    })
}

/// Fraction of stars (by number and by initial mass) brighter than the limit.
pub fn sample_fraction(iso: &Isochrone, imf: &Imf, limit: Option<&MagLimit>, distance_pc: f64, extinction: &[f64]) -> Result<SampleFraction> {
    let (lo, hi) = (iso.m_min(), iso.m_max());
    let full = SampleFraction { regime: SamplingRegime::Discrete, mass_limit: lo, frac_num_sampled: 1.0, frac_mass_sampled: 1.0 };
    let Some(limit) = limit else { return Ok(full) };
    let b = iso.filter_index(&limit.band).map_err(|e| e.at("/mag_limit/band"))?;
    let shift = distance_modulus(distance_pc) + if limit.frame == CutoffFrame::Observed { extinction[b] } else { 0.0 };
    let mags = &iso.mags[b];
    let (min, max) = mags.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, c), v| (a.min(*v), c.max(*v)));
    if limit.magnitude >= max + shift {
        return Ok(full);
    }
    if limit.magnitude <= min + shift {
        return Ok(SampleFraction { regime: SamplingRegime::Unresolved, mass_limit: hi, frac_num_sampled: 0.0, frac_mass_sampled: 0.0 });
    }
    if mags[0] + shift <= limit.magnitude {
        // The lowest-mass star on the isochrone is already brighter than `mag_limit`,
        // while faint post-AGB/WD tracks at higher mass still exceed `mag_limit`.
        // Keep `mass_limit = lo` so all bright main-sequence/giant stars are sampled
        // and only genuinely faint evolved stars transfer to the unresolved component.
        return Ok(SampleFraction {
            regime: SamplingRegime::Partial,
            mass_limit: lo,
            frac_num_sampled: 1.0,
            frac_mass_sampled: 1.0,
        });
    }
    let roots = iso.mag_to_mass(limit.magnitude - shift, &limit.band)?;
    let m_lim = roots.iter().map(|c| c.initial_mass).fold(f64::INFINITY, f64::min);
    Ok(SampleFraction {
        regime: SamplingRegime::Partial,
        mass_limit: m_lim,
        frac_num_sampled: imf.number(m_lim, hi) / imf.number(lo, hi),
        frac_mass_sampled: imf.mass(m_lim, hi) / imf.mass(lo, hi),
    })
}

/// Exact IMF-weighted fraction of live stars strictly brighter than `limit`
/// (unlike ArtPop's `sample_fraction`, excludes post-AGB/WD stars at `m > m_lim`
/// that become fainter than the magnitude cutoff again). Returns `(brightest_mag, faintest_mag, frac_num_brighter)`.
pub fn brighter_than_limit_stats(iso: &Isochrone, imf: &Imf, limit: &MagLimit, distance_pc: f64, extinction: &[f64]) -> Result<(f64, f64, f64)> {
    let b = iso.filter_index(&limit.band).map_err(|e| e.at("/mag_limit/band"))?;
    let shift = distance_modulus(distance_pc) + if limit.frame == CutoffFrame::Observed { extinction[b] } else { 0.0 };
    let mags = &iso.mags[b];
    let (min_m, max_m) = mags.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, c), &v| (a.min(v), c.max(v)));
    let brightest = min_m + shift;
    let faintest = max_m + shift;
    if limit.magnitude <= brightest {
        return Ok((brightest, faintest, 0.0));
    }
    if limit.magnitude >= faintest {
        return Ok((brightest, faintest, 1.0));
    }
    let total_n = imf.number(iso.m_min(), iso.m_max());
    if !(total_n > 0.0) {
        return Ok((brightest, faintest, 0.0));
    }
    let cutoff = limit.magnitude - shift;
    let mut bright_n = 0.0;
    for i in 0..iso.len().saturating_sub(1) {
        let m0 = iso.initial_mass[i];
        let m1 = iso.initial_mass[i + 1];
        if !(m1 > m0) {
            continue;
        }
        let y0 = mags[i];
        let y1 = mags[i + 1];
        let b0 = y0 <= cutoff;
        let b1 = y1 <= cutoff;
        if b0 && b1 {
            bright_n += imf.number(m0, m1);
        } else if b0 != b1 {
            let t = ((cutoff - y0) / (y1 - y0)).clamp(0.0, 1.0);
            let mx = m0 + t * (m1 - m0);
            if b0 && mx > m0 {
                bright_n += imf.number(m0, mx);
            } else if b1 && m1 > mx {
                bright_n += imf.number(mx, m1);
            }
        }
    }
    Ok((brightest, faintest, (bright_n / total_n).clamp(0.0, 1.0)))
}

#[allow(clippy::too_many_arguments)]
fn mass_limit_resource_error(
    spec: &BuildSpec,
    drawn: u64,
    target_mass: f64,
    realized_mass: f64,
    mean_mass: f64,
    frac: &SampleFraction,
) -> Error {
    let expected_total_draws = (target_mass / mean_mass).ceil().min(u64::MAX as f64) as u64;
    let est = estimate_population(
        spec.isochrone,
        &spec.imf,
        spec.normalization,
        spec.distance_pc,
        &spec.extinction,
        spec.mag_limit.as_ref(),
        spec.resolved,
        spec.add_remnants,
        &spec.remnant_model,
        spec.mode,
        spec.max_stars,
    )
    .ok();
    let expected_kept = est.as_ref().map_or(expected_total_draws, |e| e.expected_kept_stars);
    let bright_draws = est.as_ref().map_or(expected_total_draws, |e| e.bright_intervals_expected_draws);
    let wasted_faint_fraction = if expected_total_draws > 0 {
        (1.0 - expected_kept as f64 / expected_total_draws as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut suggestions: Vec<String> = Vec::new();
    if spec.mode == SamplingMode::ArtPop012 && wasted_faint_fraction > 0.15 {
        suggestions.push(format!(
            "Set sampling.mode = \"bright_intervals\" to skip ~{:.0}% faint evolved draws (HB/RC, lower AGB, post-AGB/WD; ~{bright_draws} draws instead of ~{expected_total_draws}).",
            wasted_faint_fraction * 100.0
        ));
    }
    suggestions.push("Use a brighter mag_limit (fewer discrete stars, more smooth unresolved light) or set resolved = false for smooth-only light.".into());
    if expected_total_draws > spec.max_stars {
        let slices = expected_total_draws.div_ceil(spec.max_stars).max(2);
        suggestions.push(format!(
            "Or split the mass into ~{slices} independent sub-components and combine with population.compose / source.compose."
        ));
    }
    let hint = suggestions.first().cloned().unwrap_or_default();
    Error::new(
        ErrorCode::ResourceLimit,
        format!("Reaching the target mass would exceed the configured star limit ({}). {hint}", spec.max_stars),
    )
    .with_details(serde_json::json!({
        "max_stars": spec.max_stars,
        "drawn": drawn,
        "target_mass": target_mass,
        "realized_mass": realized_mass,
        "expected_total_draws": expected_total_draws,
        "expected_kept_stars": expected_kept,
        "bright_intervals_expected_draws": bright_draws,
        "wasted_faint_fraction": wasted_faint_fraction,
        "frac_num_sampled": frac.frac_num_sampled,
        "suggestions": suggestions,
    }))
}

#[allow(clippy::too_many_arguments)]
fn build_to_mass_sampler(
    sampler: &MassSampler,
    target: f64,
    batch_size: u64,
    policy: StoppingPolicy,
    max_stars: u64,
    seed: Seed,
    stage: &str,
    keys: &[&str],
) -> Result<imf::BuildOutcome> {
    if let MassSampler::Single(s) = sampler {
        return imf::build_to_mass(s, target, batch_size, policy, max_stars, seed, stage, keys);
    }
    if !target.is_finite() || target < 0.0 {
        return Err(Error::invalid("/target_mass", "Target mass must be finite and nonnegative."));
    }
    let batch = batch_size.max(1);
    let mut masses: Vec<f64> = Vec::new();
    let mut total = 0.0;
    let mut draws = 0u64;
    let mut batches = 0u64;
    while total < target {
        if draws + batch > max_stars {
            return Err(Error::new(ErrorCode::ResourceLimit, "Reaching the target mass would exceed the configured star limit.")
                .with_details(serde_json::json!({ "max_stars": max_stars, "drawn": draws, "target_mass": target, "realized_mass": total })));
        }
        batches += 1;
        let start = masses.len();
        let label = format!("batch{batches}");
        let mut k: Vec<&str> = keys.to_vec();
        k.push(&label);
        let chunk = sampler.sample(batch as usize, seed, stage, &k);
        masses.extend_from_slice(&chunk);
        draws += batch;
        match policy {
            StoppingPolicy::WholeBatch => {
                total += crate::image::pairwise_sum(&masses[start..]);
            }
            StoppingPolicy::NearestTarget => {
                for i in start..masses.len() {
                    let next = total + masses[i];
                    if next >= target {
                        let include = (next - target).abs() <= (target - total).abs();
                        let cut = if include { i + 1 } else { i };
                        total = if include { next } else { total };
                        masses.truncate(cut);
                        return Ok(imf::BuildOutcome { realized_mass: total, masses, target_mass: target, draws, batch_size: batch, batches });
                    }
                    total = next;
                }
            }
        }
    }
    Ok(imf::BuildOutcome { realized_mass: total, masses, target_mass: target, draws, batch_size: batch, batches })
}

/// Build one simple stellar population; masses draw from the block streams
/// `("population.mass", key, ...)` of `seed`.
pub fn build(spec: &BuildSpec, seed: Seed, key: &str) -> Result<Population> {
    let iso = spec.isochrone;
    iso.validate()?;
    let nf = iso.filters.len();
    if spec.extinction.len() != nf {
        return Err(Error::new(ErrorCode::ShapeMismatch, "Extinction must have one value per isochrone filter."));
    }
    crate::error::require_positive(spec.distance_pc, "/distance", "Distance")?;
    crate::error::require_finite(&spec.extinction, "/extinction_mag", "extinction")?;
    if !(spec.mass_tolerance > 0.0) || !spec.mass_tolerance.is_finite() {
        return Err(Error::invalid("/mass_tolerance", "mass_tolerance must be a finite positive number."));
    }
    let (iso_lo, iso_hi) = (iso.m_min(), iso.m_max());
    let imf = &spec.imf;
    let remnants_factor = if spec.add_remnants {
        let without = iso.ssp_surviving_mass(imf, None, None, None)?.total;
        let with = iso.ssp_surviving_mass(imf, None, None, Some(&spec.remnant_model))?.total;
        without / with
    } else {
        1.0
    };
    let mut frac = if !spec.resolved {
        SampleFraction { regime: SamplingRegime::Unresolved, mass_limit: iso_hi, frac_num_sampled: 0.0, frac_mass_sampled: 0.0 }
    } else {
        sample_fraction(iso, imf, spec.mag_limit.as_ref(), spec.distance_pc, &spec.extinction)?
    };
    let use_bright_intervals = spec.resolved && spec.mode == SamplingMode::BrightIntervals && frac.regime == SamplingRegime::Partial;
    let bright_intervals: Option<Vec<(f64, f64)>> = if use_bright_intervals {
        let limit = spec.mag_limit.as_ref().expect("limit present");
        let ivs = bright_mass_intervals(iso, limit, spec.distance_pc, &spec.extinction)?;
        if ivs.is_empty() {
            frac = SampleFraction { regime: SamplingRegime::Unresolved, mass_limit: iso_hi, frac_num_sampled: 0.0, frac_mass_sampled: 0.0 };
            None
        } else {
            let bn: f64 = ivs.iter().map(|&(a, b)| imf.number(a, b)).sum();
            let bm: f64 = ivs.iter().map(|&(a, b)| imf.mass(a, b)).sum();
            frac.frac_num_sampled = (bn / imf.number(iso_lo, iso_hi)).clamp(0.0, 1.0);
            frac.frac_mass_sampled = (bm / imf.mass(iso_lo, iso_hi)).clamp(0.0, 1.0);
            frac.mass_limit = ivs[0].0;
            Some(ivs)
        }
    } else {
        None
    };
    let m_lim = frac.mass_limit;
    let mut sampling = serde_json::json!({
        "algorithm": spec.algorithm,
        "mode": spec.mode,
        "resolved": spec.resolved,
        "num_mass_edges": spec.num_edges,
        "mass_range": [m_lim, iso_hi],
    });
    if let Some(ref ivs) = bright_intervals {
        sampling["bright_intervals"] = serde_json::to_value(ivs).unwrap();
    }

    // Draw discrete initial masses.
    let mut initial: Vec<f64>;
    let mut num_integrated: f64;
    match spec.normalization {
        Normalization::Count { value } => {
            if value == 0 {
                return Err(Error::invalid("/normalization/value", "Star count must be positive."));
            }
            if spec.resolved && value > spec.max_stars && !use_bright_intervals {
                return Err(Error::new(ErrorCode::ResourceLimit, "Requested star count exceeds the configured limit.")
                    .with_details(serde_json::json!({ "requested": value, "max_stars": spec.max_stars })));
            }
            let n_sample = if frac.regime == SamplingRegime::Unresolved { 0 } else { (value as f64 * frac.frac_num_sampled) as u64 };
            if n_sample > spec.max_stars {
                return Err(Error::new(ErrorCode::ResourceLimit, "Requested discrete star count exceeds the configured limit.")
                    .with_details(serde_json::json!({ "requested_draws": n_sample, "max_stars": spec.max_stars })));
            }
            initial = if n_sample > 0 {
                let sampler = match &bright_intervals {
                    Some(ivs) => MassSampler::multi(imf, ivs, spec.algorithm, spec.num_edges)?,
                    None => MassSampler::single(imf, m_lim, iso_hi, spec.algorithm, spec.num_edges)?,
                };
                sampler.sample(n_sample as usize, seed, "population.mass", &[key])
            } else {
                Vec::new()
            };
            num_integrated = (value - n_sample) as f64;
            sampling["draws"] = n_sample.into();
        }
        Normalization::CurrentMass { value } => {
            crate::error::require_positive(value, "/normalization/value", "Total mass")?;
            let mass_loss = iso.ssp_surviving_mass(imf, Some(iso_lo), Some(iso_hi), None)?.total;
            let live_initial = value * remnants_factor / mass_loss;
            if frac.regime == SamplingRegime::Unresolved {
                initial = Vec::new();
                num_integrated = live_initial * imf.number(iso_lo, iso_hi) / imf.mass(iso_lo, iso_hi);
                sampling["draws"] = 0.into();
            } else {
                let target = live_initial * frac.frac_mass_sampled;
                let mean_mass = match &bright_intervals {
                    Some(ivs) => {
                        let bm: f64 = ivs.iter().map(|&(a, b)| imf.mass(a, b)).sum();
                        let bn: f64 = ivs.iter().map(|&(a, b)| imf.number(a, b)).sum();
                        bm / bn
                    }
                    None => imf.mean_mass(m_lim, iso_hi),
                };
                let batch = ((spec.mass_tolerance * target / mean_mass) as u64).max(1);
                let sampler = match &bright_intervals {
                    Some(ivs) => MassSampler::multi(imf, ivs, spec.algorithm, spec.num_edges)?,
                    None => MassSampler::single(imf, m_lim, iso_hi, spec.algorithm, spec.num_edges)?,
                };
                let out = build_to_mass_sampler(&sampler, target, batch, spec.stopping, spec.max_stars, seed, "population.mass", &[key]).map_err(|e| {
                    if e.code == ErrorCode::ResourceLimit {
                        let drawn = e.details.get("drawn").and_then(|v| v.as_u64()).unwrap_or(0);
                        let realized = e.details.get("realized_mass").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        mass_limit_resource_error(spec, drawn, target, realized, mean_mass, &frac)
                    } else {
                        e
                    }
                })?;
                sampling["target_initial_mass"] = target.into();
                sampling["realized_initial_mass"] = out.realized_mass.into();
                sampling["batch_size"] = out.batch_size.into();
                sampling["batches"] = out.batches.into();
                sampling["draws"] = out.draws.into();
                sampling["stopping"] = serde_json::to_value(spec.stopping).unwrap();
                sampling["mass_tolerance"] = spec.mass_tolerance.into();
                initial = out.masses;
                let n = initial.len() as f64;
                num_integrated = if frac.frac_num_sampled < 1.0 {
                    (n * (1.0 - frac.frac_num_sampled) / frac.frac_num_sampled).trunc()
                } else {
                    0.0
                };
            }
        }
    }

    // One bracket search per star for every interpolated column.
    let mut cols: Vec<&[f64]> = vec![&iso.current_mass];
    cols.extend(iso.mags.iter().map(|c| c.as_slice()));
    let optional: Vec<&Option<Vec<f64>>> = vec![&iso.eep, &iso.log_l, &iso.log_teff];
    cols.extend(optional.iter().filter_map(|c| c.as_deref()));
    let mut interpolated = iso.interp_columns(&cols, &initial)?.into_iter();
    let mut current = interpolated.next().unwrap();
    let mut abs_mags: Vec<Vec<f64>> = (0..nf).map(|_| interpolated.next().unwrap()).collect();
    let mut extra: Vec<Option<Vec<f64>>> = optional.iter().map(|c| c.as_ref().map(|_| interpolated.next().unwrap())).collect();

    let mut unresolved = Unresolved { flux1_abs: vec![0.0; nf], flux2_abs: vec![0.0; nf], ..Default::default() };
    let sampled_mass: f64;
    let total_mass: f64;
    if frac.regime != SamplingRegime::Discrete {
        if let Some(ref ivs) = bright_intervals {
            // BrightIntervals mode: every drawn star lies inside the bright intervals;
            // integrate the exact complementary faint tracks (MS + post-AGB/WD) analytically.
            let n_total = num_integrated + initial.len() as f64;
            let w = faint_imf_weights(iso, imf, ivs);
            let row_mass: f64 = iso.current_mass.iter().zip(&w).map(|(m, wi)| m * wi).sum();
            unresolved.current_mass = n_total * row_mass;
            unresolved.expected_count = num_integrated;
            for k in 0..nf {
                let col = &iso.mags[k];
                let f1: f64 = col.iter().zip(&w).map(|(m, wi)| 10f64.powf(-0.4 * m) * wi).sum();
                let f2: f64 = col.iter().zip(&w).map(|(m, wi)| 10f64.powf(-0.8 * m) * wi).sum();
                unresolved.flux1_abs[k] = n_total * f1;
                unresolved.flux2_abs[k] = n_total * f2;
            }
            sampled_mass = current.iter().sum();
            total_mass = (sampled_mass + unresolved.current_mass) / remnants_factor;
            sampling["evolved_faint_transferred"] = 0u64.into();
        } else if frac.regime == SamplingRegime::Unresolved {
            let n_total = num_integrated;
            let w = iso.imf_weights(imf, None, Some(iso_hi), Moment::Number)?;
            let row_mass: f64 = iso.current_mass.iter().zip(&w).map(|(m, wi)| m * wi).sum();
            unresolved.current_mass = n_total * row_mass;
            unresolved.expected_count = num_integrated;
            for k in 0..nf {
                let col = &iso.mags[k];
                let f1: f64 = col.iter().zip(&w).map(|(m, wi)| 10f64.powf(-0.4 * m) * wi).sum();
                let f2: f64 = col.iter().zip(&w).map(|(m, wi)| 10f64.powf(-0.8 * m) * wi).sum();
                unresolved.flux1_abs[k] = n_total * f1;
                unresolved.flux2_abs[k] = n_total * f2;
            }
            sampled_mass = 0.0;
            total_mass = unresolved.current_mass / remnants_factor;
            sampling["evolved_faint_transferred"] = 0u64.into();
        } else {
            let limit = spec.mag_limit.as_ref().expect("limit present");
            let b = iso.filter_index(&limit.band)?;
            let shift = distance_modulus(spec.distance_pc) + if limit.frame == CutoffFrame::Observed { spec.extinction[b] } else { 0.0 };
            // Evolved stars above the mass limit that are still fainter than the
            // limit join the unresolved component.
            let faint: Vec<bool> = abs_mags[b].iter().map(|m| m + shift > limit.magnitude).collect();
            let mut evolved_mass = 0.0;
            let mut evolved = 0u64;
            for (i, f) in faint.iter().enumerate() {
                if *f {
                    evolved += 1;
                    evolved_mass += current[i];
                    for (k, col) in abs_mags.iter().enumerate() {
                        unresolved.flux1_abs[k] += 10f64.powf(-0.4 * col[i]);
                        unresolved.flux2_abs[k] += 10f64.powf(-0.8 * col[i]);
                    }
                }
            }
            if evolved > 0 {
                let keep = |v: &mut Vec<f64>| {
                    let mut j = 0;
                    v.retain(|_| {
                        let k = !faint[j];
                        j += 1;
                        k
                    });
                };
                keep(&mut initial);
                keep(&mut current);
                for col in abs_mags.iter_mut().chain(extra.iter_mut().flatten()) {
                    keep(col);
                }
            }
            num_integrated += evolved as f64;
            let n_total = num_integrated + initial.len() as f64;
            let w = iso.imf_weights(imf, None, Some(iso_hi), Moment::Number)?;
            let arg = iso.nearest(m_lim).1;
            let row_mass: f64 = (0..arg).map(|r| iso.current_mass[r] * w[r]).sum();
            unresolved.current_mass = n_total * row_mass + evolved_mass;
            unresolved.expected_count = num_integrated;
            for k in 0..nf {
                let col = &iso.mags[k];
                let f1: f64 = (0..arg).map(|r| 10f64.powf(-0.4 * col[r]) * w[r]).sum();
                let f2: f64 = (0..arg).map(|r| 10f64.powf(-0.8 * col[r]) * w[r]).sum();
                unresolved.flux1_abs[k] += n_total * f1;
                unresolved.flux2_abs[k] += n_total * f2;
            }
            sampled_mass = current.iter().sum();
            total_mass = (sampled_mass + unresolved.current_mass) / remnants_factor;
            sampling["evolved_faint_transferred"] = evolved.into();
        }
    } else {
        sampled_mass = current.iter().sum();
        total_mass = sampled_mass / remnants_factor;
    }

    let n = initial.len();
    let mut extra = extra.into_iter();
    let catalog = Catalog {
        star_id: None,
        component: vec![0; n],
        eep: extra.next().unwrap(),
        log_l: extra.next().unwrap(),
        log_teff: extra.next().unwrap(),
        initial_mass: initial,
        current_mass: current,
        abs_mags,
    };
    let component = Component {
        id: 0,
        label: spec.label.clone(),
        isochrone: spec.isochrone_identity.clone(),
        imf: imf.clone(),
        distance_pc: spec.distance_pc,
        extinction: spec.extinction.clone(),
        mag_limit: spec.mag_limit.clone(),
        sample_fraction: frac,
        normalization: spec.normalization,
        add_remnants: spec.add_remnants,
        remnant_model: spec.remnant_model,
        remnants_factor,
        total_mass,
        live_star_mass: total_mass * remnants_factor,
        sampled_mass,
        discrete_initial_mass: catalog.initial_mass.iter().sum(),
        num_discrete: n as u64,
        unresolved,
        discrete_flux1_abs: Vec::new(),
        discrete_flux2_abs: Vec::new(),
        sampling,
    };
    Ok(Population { filters: iso.filters.clone(), magnitude_system: iso.magnitude_system.clone(), components: vec![component], catalog })
}

/// Photometric sums for one band.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct BandSums {
    pub discrete_flux: f64,
    pub discrete_flux2: f64,
    pub discrete_count: f64,
    pub unresolved_flux: f64,
    pub unresolved_flux2: f64,
    pub unresolved_count: f64,
}

impl BandSums {
    pub fn flux(&self) -> f64 {
        self.discrete_flux + self.unresolved_flux
    }
    pub fn total_mag(&self) -> f64 {
        -2.5 * self.flux().log10()
    }
    pub fn mean_mag(&self) -> f64 {
        -2.5 * (self.flux() / (self.discrete_count + self.unresolved_count)).log10()
    }
    pub fn sbf_mag(&self) -> f64 {
        -2.5 * ((self.discrete_flux2 + self.unresolved_flux2) / self.flux()).log10()
    }
}

impl Population {
    pub fn filter_index(&self, band: &str) -> Result<usize> {
        crate::filters::find_band(&self.filters, band).ok_or_else(|| Error::unknown_filter("/bands", band, &self.filters))
    }

    pub fn num_stars(&self) -> usize {
        self.catalog.len()
    }

    /// `DM + A_b` for a component and band.
    pub fn apparent_offset(&self, component: u32, band: usize) -> f64 {
        let c = &self.components[component as usize];
        c.distance_modulus() + c.extinction[band]
    }

    pub fn apparent_mags(&self, band: usize) -> Vec<f64> {
        use rayon::prelude::*;
        let offsets: Vec<f64> = (0..self.components.len()).map(|c| self.apparent_offset(c as u32, band)).collect();
        let (mags, comp) = (&self.catalog.abs_mags[band], &self.catalog.component);
        let mut out = crate::mem::zeroed_f64(mags.len());
        out.par_chunks_mut(crate::mem::PAR_CHUNK).zip(mags.par_chunks(crate::mem::PAR_CHUNK)).zip(comp.par_chunks(crate::mem::PAR_CHUNK)).for_each(|((o, m), c)| {
            for ((a, m), c) in o.iter_mut().zip(m).zip(c) {
                *a = m + offsets[*c as usize];
            }
        });
        out
    }

    /// Apparent flux sums; `selection` restricts discrete stars, and
    /// `unresolved_components` lists the components whose integrated light is added.
    pub fn band_sums(&self, band: usize, selection: Option<&[bool]>, unresolved_components: &[u32]) -> BandSums {
        let component = if self.components.len() > 1 { Some(self.catalog.component.as_slice()) } else { None };
        band_sums_from_columns(&self.components, band, &self.catalog.abs_mags[band], component, selection, unresolved_components)
    }

    /// Apparent integrated magnitude of one component's unresolved light.
    pub fn unresolved_apparent_mag(&self, component: u32, band: usize) -> Option<f64> {
        let c = &self.components[component as usize];
        let f = c.unresolved.flux1_abs[band];
        if f > 0.0 { Some(-2.5 * f.log10() + self.apparent_offset(component, band)) } else { None }
    }

    pub fn total_mass(&self) -> f64 {
        self.components.iter().map(|c| c.total_mass).sum()
    }

    pub fn live_star_mass(&self) -> f64 {
        self.components.iter().map(|c| c.live_star_mass).sum()
    }

    pub fn sampled_mass(&self) -> f64 {
        self.components.iter().map(|c| c.sampled_mass).sum()
    }

    /// New population with changed distance and/or extinction (no resampling).
    pub fn with_observing_conditions(&self, distance_pc: Option<f64>, extinction: Option<&[f64]>, components: Option<&[u32]>) -> Result<Population> {
        let mut out = self.clone();
        if let Some(d) = distance_pc {
            crate::error::require_positive(d, "/distance", "Distance")?;
        }
        if let Some(e) = extinction {
            if e.len() != self.filters.len() {
                return Err(Error::new(ErrorCode::ShapeMismatch, "Extinction must have one value per filter."));
            }
            crate::error::require_finite(e, "/extinction_mag", "extinction")?;
        }
        for c in &mut out.components {
            if components.is_some_and(|ids| !ids.contains(&c.id)) {
                continue;
            }
            if let Some(d) = distance_pc {
                c.distance_pc = d;
            }
            if let Some(e) = extinction {
                c.extinction = e.to_vec();
            }
        }
        Ok(out)
    }
}

/// [`Population::band_sums`] on raw columns: `abs_mags` holds absolute
/// magnitudes, `component` the component of each star (None = all component
/// 0). Fluxes `10^(-0.4 (M + DM + A))` are evaluated in parallel register-accumulated
/// chunks using [`crate::fastmath::pow10_neg04`] and reduced in deterministic
/// chunk order (no temporary array allocation, thread-count independent).
pub fn band_sums_from_columns(components: &[Component], band: usize, abs_mags: &[f64], component: Option<&[u32]>, selection: Option<&[bool]>, unresolved_components: &[u32]) -> BandSums {
    use rayon::prelude::*;
    let offsets: Vec<f64> = components.iter().map(|c| c.distance_modulus() + c.extinction[band]).collect();
    const CHUNK: usize = 1 << 14;
    let partials: Vec<(f64, f64, f64)> = abs_mags
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(k, mags)| {
            let base = k * CHUNK;
            if component.is_none() && selection.is_none() {
                let (f, q) = crate::fastmath::sum_flux_moments_uniform_offset(mags, offsets[0]);
                return (f, q, mags.len() as f64);
            }
            let (mut f, mut q, mut n) = (0.0, 0.0, 0.0);
            for (j, &mag) in mags.iter().enumerate() {
                if selection.is_some_and(|s| !s[base + j]) {
                    continue;
                }
                let off = match component {
                    Some(c) => offsets[c[base + j] as usize],
                    None => offsets[0],
                };
                let fl = crate::fastmath::pow10_neg04(mag + off);
                f += fl;
                q += fl * fl;
                n += 1.0;
            }
            (f, q, n)
        })
        .collect();
    let (mut f, mut q, mut n) = (0.0, 0.0, 0.0);
    for (pf, pq, pn) in partials {
        f += pf;
        q += pq;
        n += pn;
    }
    let (mut uf, mut uq, mut un) = (0.0, 0.0, 0.0);
    for &cid in unresolved_components {
        let c = &components[cid as usize];
        let scale = 10f64.powf(-0.4 * offsets[cid as usize]);
        uf += c.unresolved.flux1_abs[band] * scale;
        uq += c.unresolved.flux2_abs[band] * scale * scale;
        un += c.unresolved.expected_count;
    }
    BandSums { discrete_flux: f, discrete_flux2: q, discrete_count: n, unresolved_flux: uf, unresolved_flux2: uq, unresolved_count: un }
}

/// Compact deterministic recipe that reproduces a single-component SSP's
/// discrete stars bit-for-bit in L2-cache-sized streaming blocks (O(1) memory).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SspRecipe {
    pub seed_hex: String,
    pub stage_key: String,
    pub imf: Imf,
    pub algorithm: SamplingAlgorithm,
    pub num_edges: usize,
    pub m_lim: f64,
    pub iso_hi: f64,
    pub sampling: RecipeSampling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faint_filter: Option<FaintFilter>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bright_intervals: Option<Vec<(f64, f64)>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeSampling {
    Count { n_sample: u64 },
    Batches { batch_size: u64, batches: u64, final_batch_len: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FaintFilter {
    pub band_index: usize,
    pub limit_mag: f64,
    /// Build-time `DM + A_b` (or `DM` for `intrinsic_apparent`), frozen so
    /// subsequent `population.update` calls never alter star membership.
    pub build_shift: f64,
}

impl SspRecipe {
    /// Total raw draws before faint-star filtering.
    pub fn total_draws(&self) -> u64 {
        match self.sampling {
            RecipeSampling::Count { n_sample } => n_sample,
            RecipeSampling::Batches { batch_size, batches, final_batch_len } => {
                if batches == 0 {
                    0
                } else {
                    (batches - 1) * batch_size + final_batch_len
                }
            }
        }
    }

    /// Generate a list of `(keys, count)` logical segments that together cover
    /// every raw draw in exact star order. Each segment is subdivided into
    /// `rng::BLOCK` (65,536-star) deterministic blocks.
    pub fn segments(&self) -> Vec<(Vec<String>, usize)> {
        match self.sampling {
            RecipeSampling::Count { n_sample } => {
                if n_sample == 0 {
                    Vec::new()
                } else {
                    vec![(vec![self.stage_key.clone()], n_sample as usize)]
                }
            }
            RecipeSampling::Batches { batch_size, batches, final_batch_len } => (1..=batches)
                .map(|b| {
                    let len = if b == batches { final_batch_len } else { batch_size } as usize;
                    (vec![self.stage_key.clone(), format!("batch{b}")], len)
                })
                .collect(),
        }
    }

    /// Build the configured IMF sampler (uses the global `TabulatedInverse` cache).
    pub fn sampler(&self) -> Result<MassSampler> {
        match &self.bright_intervals {
            Some(ivs) if !ivs.is_empty() => MassSampler::multi(&self.imf, ivs, self.algorithm, self.num_edges),
            _ => MassSampler::single(&self.imf, self.m_lim, self.iso_hi, self.algorithm, self.num_edges),
        }
    }

    /// Stream discrete (kept) initial masses in exact star order, passing
    /// contiguous slices of up to `rng::BLOCK` stars to `sink`.
    /// When `faint_filter` is `None`, blocks are generated in parallel waves
    /// and handed to `sink` in deterministic block order with O(1) memory.
    pub fn stream_masses_ordered(&self, iso: &Isochrone, mut sink: impl FnMut(&[f64]) -> Result<()>) -> Result<()> {
        use rayon::prelude::*;
        if self.total_draws() == 0 {
            return Ok(());
        }
        let seed = Seed::parse(&self.seed_hex, "/recipe/seed")?;
        let sampler = self.sampler()?;
        let filter_prep = self.faint_filter.as_ref().map(|ff| {
            let cols = [iso.mags[ff.band_index].as_slice()];
            (crate::isochrone::PreparedIsochrone::new(&iso.initial_mass, &cols), ff.limit_mag, ff.build_shift)
        });
        const BLOCK: usize = crate::rng::BLOCK;
        const WAVE_BLOCKS: usize = 16; // 1M stars max per wave -> 8 MiB working set
        for (keys_owned, seg_len) in self.segments() {
            let keys: Vec<&str> = keys_owned.iter().map(String::as_str).collect();
            let n_blocks = seg_len.div_ceil(BLOCK);
            let mut b0 = 0usize;
            while b0 < n_blocks {
                let b1 = (b0 + WAVE_BLOCKS).min(n_blocks);
                let chunks: Vec<Vec<f64>> = (b0..b1)
                    .into_par_iter()
                    .map(|bi| {
                        let len = BLOCK.min(seg_len - bi * BLOCK);
                        let mut ms = vec![0.0; len];
                        sampler.sample_block(seed, "population.mass", &keys, bi, &mut ms);
                        if let Some((ref prep, lim, shift)) = filter_prep {
                            let mut br = vec![0u32; len];
                            let mut mags = vec![0.0; len];
                            prep.brackets_into(&ms, &mut br);
                            prep.eval_column_into(0, &ms, &br, &mut mags);
                            let mut kept = Vec::with_capacity(len);
                            for (m, mag) in ms.into_iter().zip(mags) {
                                if mag + shift <= lim {
                                    kept.push(m);
                                }
                            }
                            kept
                        } else {
                            ms
                        }
                    })
                    .collect();
                for ch in chunks {
                    if !ch.is_empty() {
                        sink(&ch)?;
                    }
                }
                b0 = b1;
            }
        }
        Ok(())
    }

    /// Generate a specific slice `[start..start+limit)` of kept discrete stars
    /// (`initial_mass`) without materializing the whole population.
    /// For unfiltered populations, jumps directly to the overlapping RNG blocks
    /// in O(limit) time and O(limit) memory even for 50M stars.
    pub fn slice_masses(&self, iso: &Isochrone, start: usize, limit: usize) -> Result<Vec<f64>> {
        if limit == 0 || self.total_draws() == 0 {
            return Ok(Vec::new());
        }
        let seed = Seed::parse(&self.seed_hex, "/recipe/seed")?;
        let sampler = self.sampler()?;
        const BLOCK: usize = crate::rng::BLOCK;
        if self.faint_filter.is_none() {
            let mut out = Vec::with_capacity(limit);
            let mut seg_start = 0usize;
            for (keys_owned, seg_len) in self.segments() {
                let seg_end = seg_start + seg_len;
                let want_end = start + limit;
                if seg_end <= start {
                    seg_start = seg_end;
                    continue;
                }
                if seg_start >= want_end {
                    break;
                }
                let local_lo = start.saturating_sub(seg_start);
                let local_hi = (want_end - seg_start).min(seg_len);
                let keys: Vec<&str> = keys_owned.iter().map(String::as_str).collect();
                let first_block = local_lo / BLOCK;
                let last_block = (local_hi - 1) / BLOCK;
                let mut buf = vec![0.0; BLOCK];
                for bi in first_block..=last_block {
                    let b_start = bi * BLOCK;
                    let b_len = BLOCK.min(seg_len - b_start);
                    sampler.sample_block(seed, "population.mass", &keys, bi, &mut buf[..b_len]);
                    let take_lo = local_lo.saturating_sub(b_start);
                    let take_hi = (local_hi - b_start).min(b_len);
                    out.extend_from_slice(&buf[take_lo..take_hi]);
                }
                seg_start = seg_end;
            }
            return Ok(out);
        }
        // Filtered population: stream blocks and stop as soon as we have collected [start..start+limit).
        let mut out = Vec::with_capacity(limit);
        let mut seen = 0usize;
        let want_end = start + limit;
        let _ = self.stream_masses_ordered(iso, |ch| {
            if seen >= want_end {
                return Ok(());
            }
            let next_seen = seen + ch.len();
            if next_seen > start {
                let lo = start.saturating_sub(seen);
                let hi = (want_end - seen).min(ch.len());
                out.extend_from_slice(&ch[lo..hi]);
            }
            seen = next_seen;
            Ok(())
        });
        Ok(out)
    }

    /// Compute apparent flux moments `(BandSums)` for multiple bands in ONE
    /// pass. When the component already carries exact precomputed discrete
    /// absolute flux sums (`discrete_flux1_abs` / `discrete_flux2_abs`), this
    /// runs in O(bands) time (~1 µs) with exact scaling by `10^(-0.4 (DM + A_b))`!
    pub fn band_sums_many(&self, iso: &Isochrone, comp: &Component, bands: &[usize], include_unresolved: bool) -> Result<Vec<BandSums>> {
        use rayon::prelude::*;
        let nb = bands.len();
        let offsets: Vec<f64> = bands.iter().map(|&b| comp.distance_modulus() + comp.extinction[b]).collect();
        if comp.discrete_flux1_abs.len() == iso.filters.len() && comp.discrete_flux2_abs.len() == iso.filters.len() {
            return Ok(bands
                .iter()
                .enumerate()
                .map(|(k, &bi)| {
                    let scale = 10f64.powf(-0.4 * offsets[k]);
                    let scale2 = scale * scale;
                    let (uf, uq, un) = if include_unresolved {
                        (comp.unresolved.flux1_abs[bi] * scale, comp.unresolved.flux2_abs[bi] * scale2, comp.unresolved.expected_count)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    BandSums {
                        discrete_flux: comp.discrete_flux1_abs[bi] * scale,
                        discrete_flux2: comp.discrete_flux2_abs[bi] * scale2,
                        discrete_count: comp.num_discrete as f64,
                        unresolved_flux: uf,
                        unresolved_flux2: uq,
                        unresolved_count: un,
                    }
                })
                .collect());
        }
        let mut totals = vec![(0.0f64, 0.0f64, 0.0f64); nb]; // (flux1, flux2, count)
        if self.total_draws() > 0 && nb > 0 {
            let seed = Seed::parse(&self.seed_hex, "/recipe/seed")?;
            let sampler = self.sampler()?;
            let mut cols: Vec<&[f64]> = bands.iter().map(|&b| iso.mags[b].as_slice()).collect();
            let filter_col = self.faint_filter.as_ref().map(|ff| {
                if let Some(pos) = bands.iter().position(|&b| b == ff.band_index) {
                    (pos, ff.limit_mag, ff.build_shift)
                } else {
                    let pos = cols.len();
                    cols.push(iso.mags[ff.band_index].as_slice());
                    (pos, ff.limit_mag, ff.build_shift)
                }
            });
            let prep = crate::isochrone::PreparedIsochrone::new(&iso.initial_mass, &cols);
            const BLOCK: usize = crate::rng::BLOCK;
            for (keys_owned, seg_len) in self.segments() {
                let keys: Vec<&str> = keys_owned.iter().map(String::as_str).collect();
                let n_blocks = seg_len.div_ceil(BLOCK);
                let block_sums: Vec<Vec<(f64, f64, f64)>> = (0..n_blocks)
                    .into_par_iter()
                    .map_init(
                        || (vec![0.0f64; BLOCK], vec![0u32; BLOCK], vec![0.0f64; BLOCK], vec![0.0f64; BLOCK]),
                        |(ms, br, mags, kept_ms), bi| {
                            let len = BLOCK.min(seg_len - bi * BLOCK);
                            sampler.sample_block(seed, "population.mass", &keys, bi, &mut ms[..len]);
                            prep.brackets_into(&ms[..len], &mut br[..len]);
                            let mut out = vec![(0.0f64, 0.0f64, 0.0f64); nb];
                            if let Some((fc, lim, shift)) = filter_col {
                                prep.eval_column_into(fc, &ms[..len], &br[..len], &mut mags[..len]);
                                let mut kept = 0usize;
                                for i in 0..len {
                                    if mags[i] + shift <= lim {
                                        kept_ms[kept] = ms[i];
                                        br[kept] = br[i];
                                        kept += 1;
                                    }
                                }
                                if kept == 0 {
                                    return out;
                                }
                                for (k, dst) in out.iter_mut().enumerate() {
                                    prep.eval_column_into(k, &kept_ms[..kept], &br[..kept], &mut mags[..kept]);
                                    let (f, q) = crate::fastmath::sum_flux_moments_uniform_offset(&mags[..kept], offsets[k]);
                                    *dst = (f, q, kept as f64);
                                }
                            } else {
                                for (k, dst) in out.iter_mut().enumerate() {
                                    prep.eval_column_into(k, &ms[..len], &br[..len], &mut mags[..len]);
                                    let (f, q) = crate::fastmath::sum_flux_moments_uniform_offset(&mags[..len], offsets[k]);
                                    *dst = (f, q, len as f64);
                                }
                            }
                            out
                        },
                    )
                    .collect();
                for bs in block_sums {
                    for (t, (f, q, n)) in totals.iter_mut().zip(bs) {
                        t.0 += f;
                        t.1 += q;
                        t.2 += n;
                    }
                }
            }
        }
        Ok(bands
            .iter()
            .enumerate()
            .map(|(k, &bi)| {
                let (f, q, n) = totals[k];
                let (uf, uq, un) = if include_unresolved {
                    let scale = 10f64.powf(-0.4 * offsets[k]);
                    (comp.unresolved.flux1_abs[bi] * scale, comp.unresolved.flux2_abs[bi] * scale * scale, comp.unresolved.expected_count)
                } else {
                    (0.0, 0.0, 0.0)
                };
                BandSums { discrete_flux: f, discrete_flux2: q, discrete_count: n, unresolved_flux: uf, unresolved_flux2: uq, unresolved_count: un }
            })
            .collect())
    }
}

/// Build an SSP's [`Component`] summary and [`SspRecipe`] in O(1) RAM by
/// streaming all star blocks through L2 cache (no full catalog allocation).
/// Every summary field (`total_mass`, `sampled_mass`, `num_discrete`,
/// `unresolved`, `sampling`) matches [`build`] accurately and deterministically.
pub fn build_streaming(spec: &BuildSpec, seed: Seed, key: &str) -> Result<(Component, SspRecipe)> {
    use rayon::prelude::*;
    let iso = spec.isochrone;
    iso.validate()?;
    let nf = iso.filters.len();
    if spec.extinction.len() != nf {
        return Err(Error::new(ErrorCode::ShapeMismatch, "Extinction must have one value per isochrone filter."));
    }
    crate::error::require_positive(spec.distance_pc, "/distance", "Distance")?;
    crate::error::require_finite(&spec.extinction, "/extinction_mag", "extinction")?;
    if !(spec.mass_tolerance > 0.0) || !spec.mass_tolerance.is_finite() {
        return Err(Error::invalid("/mass_tolerance", "mass_tolerance must be a finite positive number."));
    }
    let (iso_lo, iso_hi) = (iso.m_min(), iso.m_max());
    let imf = &spec.imf;
    let remnants_factor = if spec.add_remnants {
        let without = iso.ssp_surviving_mass(imf, None, None, None)?.total;
        let with = iso.ssp_surviving_mass(imf, None, None, Some(&spec.remnant_model))?.total;
        without / with
    } else {
        1.0
    };
    let mut frac = if !spec.resolved {
        SampleFraction { regime: SamplingRegime::Unresolved, mass_limit: iso_hi, frac_num_sampled: 0.0, frac_mass_sampled: 0.0 }
    } else {
        sample_fraction(iso, imf, spec.mag_limit.as_ref(), spec.distance_pc, &spec.extinction)?
    };
    let use_bright_intervals = spec.resolved && spec.mode == SamplingMode::BrightIntervals && frac.regime == SamplingRegime::Partial;
    let bright_intervals: Option<Vec<(f64, f64)>> = if use_bright_intervals {
        let limit = spec.mag_limit.as_ref().expect("limit present");
        let ivs = bright_mass_intervals(iso, limit, spec.distance_pc, &spec.extinction)?;
        if ivs.is_empty() {
            frac = SampleFraction { regime: SamplingRegime::Unresolved, mass_limit: iso_hi, frac_num_sampled: 0.0, frac_mass_sampled: 0.0 };
            None
        } else {
            let bn: f64 = ivs.iter().map(|&(a, b)| imf.number(a, b)).sum();
            let bm: f64 = ivs.iter().map(|&(a, b)| imf.mass(a, b)).sum();
            frac.frac_num_sampled = (bn / imf.number(iso_lo, iso_hi)).clamp(0.0, 1.0);
            frac.frac_mass_sampled = (bm / imf.mass(iso_lo, iso_hi)).clamp(0.0, 1.0);
            frac.mass_limit = ivs[0].0;
            Some(ivs)
        }
    } else {
        None
    };
    let m_lim = frac.mass_limit;
    let mut sampling = serde_json::json!({
        "algorithm": spec.algorithm,
        "mode": spec.mode,
        "resolved": spec.resolved,
        "num_mass_edges": spec.num_edges,
        "mass_range": [m_lim, iso_hi],
    });
    if let Some(ref ivs) = bright_intervals {
        sampling["bright_intervals"] = serde_json::to_value(ivs).unwrap();
    }

    let faint_filter = if frac.regime == SamplingRegime::Partial && bright_intervals.is_none() {
        let limit = spec.mag_limit.as_ref().expect("limit present");
        let b = iso.filter_index(&limit.band)?;
        let shift = distance_modulus(spec.distance_pc) + if limit.frame == CutoffFrame::Observed { spec.extinction[b] } else { 0.0 };
        Some(FaintFilter { band_index: b, limit_mag: limit.magnitude, build_shift: shift })
    } else {
        None
    };

    // Prepare `current_mass` + fast flux tables for all bands so exact discrete
    // absolute flux moments are accumulated while `ms` and `brackets` are hot
    // in L1/L2 cache (enabling O(1) exact `population.photometry`!).
    let mut prep_cols: Vec<&[f64]> = vec![&iso.current_mass];
    if faint_filter.is_some() {
        prep_cols.extend(iso.mags.iter().map(|c| c.as_slice()));
    }
    let prep = crate::isochrone::PreparedIsochrone::new(&iso.initial_mass, &prep_cols);
    let flux_tables: Vec<crate::isochrone::FluxColumnTable> = iso.mags.iter().map(|col| crate::isochrone::FluxColumnTable::new(&iso.initial_mass, col)).collect();

    #[derive(Default)]
    struct BlockAcc {
        kept_n: u64,
        kept_init: f64,
        kept_curr: f64,
        kept_f1: Vec<f64>,
        kept_f2: Vec<f64>,
        evolved_n: u64,
        evolved_init: f64,
        evolved_curr: f64,
        evolved_f1: Vec<f64>,
        evolved_f2: Vec<f64>,
    }

    let eval_segment = |sampler: &MassSampler, seg_keys: &[&str], seg_len: usize| -> BlockAcc {
        const BLOCK: usize = crate::rng::BLOCK;
        let n_blocks = seg_len.div_ceil(BLOCK);
        let blocks: Vec<BlockAcc> = (0..n_blocks)
            .into_par_iter()
            .map_init(
                || (vec![0.0f64; BLOCK], vec![0u32; BLOCK], vec![0.0f64; BLOCK], vec![0.0f64; BLOCK]),
                |(ms, br, curr, lmag), bi| {
                    let len = BLOCK.min(seg_len - bi * BLOCK);
                    sampler.sample_block(seed, "population.mass", seg_keys, bi, &mut ms[..len]);
                    prep.brackets_into(&ms[..len], &mut br[..len]);
                    if let Some(ref ff) = faint_filter {
                        prep.eval_column_into(0, &ms[..len], &br[..len], &mut curr[..len]);
                        prep.eval_column_into(1 + ff.band_index, &ms[..len], &br[..len], &mut lmag[..len]);
                        let mut acc = BlockAcc { kept_f1: vec![0.0; nf], kept_f2: vec![0.0; nf], evolved_f1: vec![0.0; nf], evolved_f2: vec![0.0; nf], ..Default::default() };
                        let mut kept_ms = Vec::with_capacity(len);
                        let mut kept_br = Vec::with_capacity(len);
                        let mut faint_ms = Vec::new();
                        let mut faint_br = Vec::new();
                        for i in 0..len {
                            if lmag[i] + ff.build_shift > ff.limit_mag {
                                acc.evolved_n += 1;
                                acc.evolved_init += ms[i];
                                acc.evolved_curr += curr[i];
                                faint_ms.push(ms[i]);
                                faint_br.push(br[i]);
                            } else {
                                acc.kept_n += 1;
                                acc.kept_init += ms[i];
                                acc.kept_curr += curr[i];
                                kept_ms.push(ms[i]);
                                kept_br.push(br[i]);
                            }
                        }
                        if !kept_ms.is_empty() {
                            for (k, ft) in flux_tables.iter().enumerate() {
                                let (f1, f2) = ft.sum_flux_moments(&kept_ms, &kept_br);
                                acc.kept_f1[k] = f1;
                                acc.kept_f2[k] = f2;
                            }
                        }
                        if !faint_ms.is_empty() {
                            for (k, ft) in flux_tables.iter().enumerate() {
                                let (f1, f2) = ft.sum_flux_moments(&faint_ms, &faint_br);
                                acc.evolved_f1[k] = f1;
                                acc.evolved_f2[k] = f2;
                            }
                        }
                        acc
                    } else {
                        let init_sum = crate::image::pairwise_sum(&ms[..len]);
                        let curr_sum = prep.sum_column(0, &ms[..len], &br[..len]);
                        let mut kept_f1 = vec![0.0; nf];
                        let mut kept_f2 = vec![0.0; nf];
                        for (k, ft) in flux_tables.iter().enumerate() {
                            let (f1, f2) = ft.sum_flux_moments(&ms[..len], &br[..len]);
                            kept_f1[k] = f1;
                            kept_f2[k] = f2;
                        }
                        BlockAcc { kept_n: len as u64, kept_init: init_sum, kept_curr: curr_sum, kept_f1, kept_f2, ..Default::default() }
                    }
                },
            )
            .collect();
        let mut total = BlockAcc {
            kept_f1: vec![0.0; nf],
            kept_f2: vec![0.0; nf],
            evolved_f1: if faint_filter.is_some() { vec![0.0; nf] } else { Vec::new() },
            evolved_f2: if faint_filter.is_some() { vec![0.0; nf] } else { Vec::new() },
            ..Default::default()
        };
        for b in blocks {
            total.kept_n += b.kept_n;
            total.kept_init += b.kept_init;
            total.kept_curr += b.kept_curr;
            for k in 0..nf {
                total.kept_f1[k] += b.kept_f1[k];
                total.kept_f2[k] += b.kept_f2[k];
            }
            total.evolved_n += b.evolved_n;
            total.evolved_init += b.evolved_init;
            total.evolved_curr += b.evolved_curr;
            for k in 0..total.evolved_f1.len() {
                total.evolved_f1[k] += b.evolved_f1[k];
                total.evolved_f2[k] += b.evolved_f2[k];
            }
        }
        total
    };

    let mut total_acc = BlockAcc { kept_f1: vec![0.0; nf], kept_f2: vec![0.0; nf], evolved_f1: vec![0.0; nf], evolved_f2: vec![0.0; nf], ..Default::default() };
    let mut num_integrated: f64;
    let recipe_sampling: RecipeSampling;

    match spec.normalization {
        Normalization::Count { value } => {
            if value == 0 {
                return Err(Error::invalid("/normalization/value", "Star count must be positive."));
            }
            if spec.resolved && value > spec.max_stars && !use_bright_intervals {
                return Err(Error::new(ErrorCode::ResourceLimit, "Requested star count exceeds the configured limit.")
                    .with_details(serde_json::json!({ "requested": value, "max_stars": spec.max_stars })));
            }
            let n_sample = if frac.regime == SamplingRegime::Unresolved { 0 } else { (value as f64 * frac.frac_num_sampled) as u64 };
            if n_sample > spec.max_stars {
                return Err(Error::new(ErrorCode::ResourceLimit, "Requested discrete star count exceeds the configured limit.")
                    .with_details(serde_json::json!({ "requested_draws": n_sample, "max_stars": spec.max_stars })));
            }
            if n_sample > 0 {
                let sampler = match &bright_intervals {
                    Some(ivs) => MassSampler::multi(imf, ivs, spec.algorithm, spec.num_edges)?,
                    None => MassSampler::single(imf, m_lim, iso_hi, spec.algorithm, spec.num_edges)?,
                };
                let seg = eval_segment(&sampler, &[key], n_sample as usize);
                total_acc.kept_n = seg.kept_n;
                total_acc.kept_init = seg.kept_init;
                total_acc.kept_curr = seg.kept_curr;
                total_acc.kept_f1 = seg.kept_f1;
                total_acc.kept_f2 = seg.kept_f2;
                total_acc.evolved_n = seg.evolved_n;
                total_acc.evolved_curr = seg.evolved_curr;
                if !seg.evolved_f1.is_empty() {
                    total_acc.evolved_f1 = seg.evolved_f1;
                    total_acc.evolved_f2 = seg.evolved_f2;
                }
            }
            num_integrated = (value - n_sample) as f64;
            sampling["draws"] = n_sample.into();
            recipe_sampling = RecipeSampling::Count { n_sample };
        }
        Normalization::CurrentMass { value } => {
            crate::error::require_positive(value, "/normalization/value", "Total mass")?;
            let mass_loss = iso.ssp_surviving_mass(imf, Some(iso_lo), Some(iso_hi), None)?.total;
            let live_initial = value * remnants_factor / mass_loss;
            if frac.regime == SamplingRegime::Unresolved {
                num_integrated = live_initial * imf.number(iso_lo, iso_hi) / imf.mass(iso_lo, iso_hi);
                sampling["draws"] = 0.into();
                recipe_sampling = RecipeSampling::Count { n_sample: 0 };
            } else {
                let target = live_initial * frac.frac_mass_sampled;
                let mean_mass = match &bright_intervals {
                    Some(ivs) => {
                        let bm: f64 = ivs.iter().map(|&(a, b)| imf.mass(a, b)).sum();
                        let bn: f64 = ivs.iter().map(|&(a, b)| imf.number(a, b)).sum();
                        bm / bn
                    }
                    None => imf.mean_mass(m_lim, iso_hi),
                };
                let batch = ((spec.mass_tolerance * target / mean_mass) as u64).max(1);
                let sampler = match &bright_intervals {
                    Some(ivs) => MassSampler::multi(imf, ivs, spec.algorithm, spec.num_edges)?,
                    None => MassSampler::single(imf, m_lim, iso_hi, spec.algorithm, spec.num_edges)?,
                };
                let mut total_init_drawn = 0.0f64;
                let mut draws = 0u64;
                let mut batches = 0u64;
                let mut final_batch_len = batch;
                while total_init_drawn < target {
                    if draws + batch > spec.max_stars {
                        return Err(mass_limit_resource_error(spec, draws, target, total_init_drawn, mean_mass, &frac));
                    }
                    batches += 1;
                    draws += batch;
                    let label = format!("batch{batches}");
                    let seg_keys = [key, label.as_str()];
                    match spec.stopping {
                        StoppingPolicy::WholeBatch => {
                            let seg = eval_segment(&sampler, &seg_keys, batch as usize);
                            total_init_drawn += seg.kept_init + seg.evolved_init;
                            total_acc.kept_n += seg.kept_n;
                            total_acc.kept_init += seg.kept_init;
                            total_acc.kept_curr += seg.kept_curr;
                            for k in 0..nf {
                                total_acc.kept_f1[k] += seg.kept_f1[k];
                                total_acc.kept_f2[k] += seg.kept_f2[k];
                            }
                            total_acc.evolved_n += seg.evolved_n;
                            total_acc.evolved_curr += seg.evolved_curr;
                            for k in 0..seg.evolved_f1.len() {
                                total_acc.evolved_f1[k] += seg.evolved_f1[k];
                                total_acc.evolved_f2[k] += seg.evolved_f2[k];
                            }
                            final_batch_len = batch;
                        }
                        StoppingPolicy::NearestTarget => {
                            let ms = sampler.sample(batch as usize, seed, "population.mass", &seg_keys);
                            let mut cut = ms.len();
                            for (i, &m) in ms.iter().enumerate() {
                                let next = total_init_drawn + m;
                                if next >= target {
                                    let include = (next - target).abs() <= (target - total_init_drawn).abs();
                                    cut = if include { i + 1 } else { i };
                                    total_init_drawn = if include { next } else { total_init_drawn };
                                    break;
                                }
                                total_init_drawn = next;
                            }
                            final_batch_len = cut as u64;
                            let seg = eval_segment(&sampler, &seg_keys, cut);
                            total_acc.kept_n += seg.kept_n;
                            total_acc.kept_init += seg.kept_init;
                            total_acc.kept_curr += seg.kept_curr;
                            for k in 0..nf {
                                total_acc.kept_f1[k] += seg.kept_f1[k];
                                total_acc.kept_f2[k] += seg.kept_f2[k];
                            }
                            total_acc.evolved_n += seg.evolved_n;
                            total_acc.evolved_curr += seg.evolved_curr;
                            for k in 0..seg.evolved_f1.len() {
                                total_acc.evolved_f1[k] += seg.evolved_f1[k];
                                total_acc.evolved_f2[k] += seg.evolved_f2[k];
                            }
                            if cut < ms.len() {
                                break;
                            }
                        }
                    }
                }
                sampling["target_initial_mass"] = target.into();
                sampling["realized_initial_mass"] = total_init_drawn.into();
                sampling["batch_size"] = batch.into();
                sampling["batches"] = batches.into();
                sampling["draws"] = draws.into();
                sampling["stopping"] = serde_json::to_value(spec.stopping).unwrap();
                sampling["mass_tolerance"] = spec.mass_tolerance.into();
                let drawn_final = if batches == 0 { 0 } else { (batches - 1) * batch + final_batch_len } as f64;
                num_integrated = if frac.frac_num_sampled < 1.0 {
                    (drawn_final * (1.0 - frac.frac_num_sampled) / frac.frac_num_sampled).trunc()
                } else {
                    0.0
                };
                recipe_sampling = RecipeSampling::Batches { batch_size: batch, batches, final_batch_len };
            }
        }
    }

    let mut unresolved = Unresolved { flux1_abs: vec![0.0; nf], flux2_abs: vec![0.0; nf], ..Default::default() };
    let sampled_mass = total_acc.kept_curr;
    let total_mass: f64;
    if frac.regime != SamplingRegime::Discrete {
        if let Some(ref ivs) = bright_intervals {
            let n_total = num_integrated + total_acc.kept_n as f64;
            let w = faint_imf_weights(iso, imf, ivs);
            let row_mass: f64 = iso.current_mass.iter().zip(&w).map(|(m, wi)| m * wi).sum();
            unresolved.current_mass = n_total * row_mass;
            unresolved.expected_count = num_integrated;
            for k in 0..nf {
                let col = &iso.mags[k];
                let f1: f64 = col.iter().zip(&w).map(|(m, wi)| 10f64.powf(-0.4 * m) * wi).sum();
                let f2: f64 = col.iter().zip(&w).map(|(m, wi)| 10f64.powf(-0.8 * m) * wi).sum();
                unresolved.flux1_abs[k] = n_total * f1;
                unresolved.flux2_abs[k] = n_total * f2;
            }
            total_mass = (sampled_mass + unresolved.current_mass) / remnants_factor;
            sampling["evolved_faint_transferred"] = 0u64.into();
        } else {
            for k in 0..nf {
                unresolved.flux1_abs[k] = total_acc.evolved_f1[k];
                unresolved.flux2_abs[k] = total_acc.evolved_f2[k];
            }
            num_integrated += total_acc.evolved_n as f64;
            let n_total = num_integrated + total_acc.kept_n as f64;
            let w = iso.imf_weights(imf, None, Some(iso_hi), Moment::Number)?;
            let arg = if frac.regime == SamplingRegime::Unresolved { iso.len() } else { iso.nearest(m_lim).1 };
            let row_mass: f64 = (0..arg).map(|r| iso.current_mass[r] * w[r]).sum();
            unresolved.current_mass = n_total * row_mass + total_acc.evolved_curr;
            unresolved.expected_count = num_integrated;
            for k in 0..nf {
                let col = &iso.mags[k];
                let f1: f64 = (0..arg).map(|r| 10f64.powf(-0.4 * col[r]) * w[r]).sum();
                let f2: f64 = (0..arg).map(|r| 10f64.powf(-0.8 * col[r]) * w[r]).sum();
                unresolved.flux1_abs[k] += n_total * f1;
                unresolved.flux2_abs[k] += n_total * f2;
            }
            total_mass = (sampled_mass + unresolved.current_mass) / remnants_factor;
            sampling["evolved_faint_transferred"] = total_acc.evolved_n.into();
        }
    } else {
        total_mass = sampled_mass / remnants_factor;
    }

    let component = Component {
        id: 0,
        label: spec.label.clone(),
        isochrone: spec.isochrone_identity.clone(),
        imf: imf.clone(),
        distance_pc: spec.distance_pc,
        extinction: spec.extinction.clone(),
        mag_limit: spec.mag_limit.clone(),
        sample_fraction: frac,
        normalization: spec.normalization,
        add_remnants: spec.add_remnants,
        remnant_model: spec.remnant_model,
        remnants_factor,
        total_mass,
        live_star_mass: total_mass * remnants_factor,
        sampled_mass,
        discrete_initial_mass: total_acc.kept_init,
        num_discrete: total_acc.kept_n,
        unresolved,
        discrete_flux1_abs: total_acc.kept_f1,
        discrete_flux2_abs: total_acc.kept_f2,
        sampling,
    };
    let recipe = SspRecipe {
        seed_hex: seed.to_hex(),
        stage_key: key.to_string(),
        imf: imf.clone(),
        algorithm: spec.algorithm,
        num_edges: spec.num_edges,
        m_lim,
        iso_hi,
        sampling: recipe_sampling,
        faint_filter,
        bright_intervals,
    };
    Ok((component, recipe))
}

/// Concatenate populations as components, preserving each component's
/// distance, extinction, unresolved moments, and identity.
pub fn compose(parts: &[(&Population, Option<String>)], require_equal_distance: bool) -> Result<Population> {
    let first = parts.first().ok_or_else(|| Error::invalid("/populations", "At least one population is required."))?.0;
    for (i, (p, _)) in parts.iter().enumerate() {
        if p.filters != first.filters {
            return Err(Error::new(ErrorCode::ModelAlignment, "Populations must share the same ordered filter set.")
                .at(&format!("/populations/{i}"))
                .with_details(serde_json::json!({ "expected": first.filters, "received": p.filters })));
        }
        if p.magnitude_system != first.magnitude_system {
            return Err(Error::new(ErrorCode::ModelAlignment, "Populations must share the same magnitude system.").at(&format!("/populations/{i}")));
        }
        if require_equal_distance {
            let d0 = first.components[0].distance_pc;
            if p.components.iter().any(|c| (c.distance_pc - d0).abs() > 1e-9 * d0) {
                return Err(Error::invalid(&format!("/populations/{i}"), "Population composition requires equal distances; compose sources into a scene for different distances."));
            }
        }
    }
    let nf = first.filters.len();
    let has = |f: fn(&Catalog) -> &Option<Vec<f64>>| parts.iter().all(|(p, _)| f(&p.catalog).is_some() || p.catalog.is_empty());
    let (keep_eep, keep_l, keep_t) = (has(|c| &c.eep), has(|c| &c.log_l), has(|c| &c.log_teff));
    let mut out = Population { filters: first.filters.clone(), magnitude_system: first.magnitude_system.clone(), components: Vec::new(), catalog: Catalog::default() };
    out.catalog.abs_mags = vec![Vec::new(); nf];
    out.catalog.eep = keep_eep.then(Vec::new);
    out.catalog.log_l = keep_l.then(Vec::new);
    out.catalog.log_teff = keep_t.then(Vec::new);
    for (p, label) in parts {
        let base = out.components.len() as u32;
        for c in &p.components {
            let mut nc = c.clone();
            nc.id = base + c.id;
            if let Some(l) = label {
                nc.label = if p.components.len() == 1 { l.clone() } else { format!("{l}/{}", c.label) };
            }
            out.components.push(nc);
        }
        let cat = &p.catalog;
        out.catalog.initial_mass.extend_from_slice(&cat.initial_mass);
        out.catalog.current_mass.extend_from_slice(&cat.current_mass);
        out.catalog.component.extend(cat.component.iter().map(|c| c + base));
        for k in 0..nf {
            out.catalog.abs_mags[k].extend_from_slice(&cat.abs_mags[k]);
        }
        for (dst, src) in [(&mut out.catalog.eep, &cat.eep), (&mut out.catalog.log_l, &cat.log_l), (&mut out.catalog.log_teff, &cat.log_teff)] {
            if let (Some(d), Some(s)) = (dst.as_mut(), src.as_ref()) {
                d.extend_from_slice(s);
            }
        }
    }
    out.catalog.star_id = None;
    Ok(out)
}

/// MIST evolutionary phases (selection by interpolated EEP).
pub const PHASES: [&str; 10] = ["PMS", "MS", "giants", "RGB", "CHeB", "AGB", "EAGB", "TPAGB", "postAGB", "WDCS"];
pub const PHASE_LABELS: [&str; 8] = ["PMS", "MS", "RGB", "CHeB", "EAGB", "TPAGB", "postAGB", "WDCS"];

pub fn in_phase(phase: &str, eep: f64) -> Result<bool> {
    Ok(match phase {
        "all" => true,
        "PMS" => eep < 202.0,
        "MS" => (202.0..454.0).contains(&eep),
        "giants" => (454.0..1409.0).contains(&eep),
        "RGB" => (454.0..=605.0).contains(&eep),
        "CHeB" => eep > 605.0 && eep < 707.0,
        "AGB" => (707.0..1409.0).contains(&eep),
        "EAGB" => (707.0..808.0).contains(&eep),
        "TPAGB" => (808.0..1409.0).contains(&eep),
        "postAGB" => (1409.0..=1710.0).contains(&eep),
        "WDCS" => eep > 1710.0,
        _ => {
            return Err(Error::invalid("/phase", format!("Unknown phase '{phase}'."))
                .with_details(serde_json::json!({ "available": ["all", "PMS", "MS", "giants", "RGB", "CHeB", "AGB", "EAGB", "TPAGB", "postAGB", "WDCS"] })));
        }
    })
}

pub fn phase_label(eep: f64) -> &'static str {
    PHASE_LABELS.iter().copied().find(|p| in_phase(p, eep).unwrap_or(false)).unwrap_or("")
}

/// Expected stars per pixel for a uniform surface brightness (ArtPop
/// `constant_sb_stars_per_pix`).
pub fn stars_per_pixel(sb: f64, mean_mag: f64, distance_pc: f64, pixel_scale_arcsec: f64) -> f64 {
    10f64.powf(0.4 * (mean_mag + distance_modulus(distance_pc) - sb)) * pixel_scale_arcsec * pixel_scale_arcsec
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isochrone::tests::fixture;

    fn spec(iso: &Isochrone, norm: Normalization) -> BuildSpec<'_> {
        BuildSpec {
            isochrone: iso,
            isochrone_identity: serde_json::json!({}),
            normalization: norm,
            imf: Imf::kroupa(),
            distance_pc: 10.0,
            extinction: vec![0.0; iso.filters.len()],
            mag_limit: None,
            resolved: true,
            add_remnants: true,
            remnant_model: RemnantModel::default(),
            mass_tolerance: 0.01,
            algorithm: SamplingAlgorithm::TabulatedInverse,
            num_edges: imf::DEFAULT_NUM_EDGES,
            stopping: StoppingPolicy::WholeBatch,
            mode: SamplingMode::ArtPop012,
            max_stars: 100_000_000,
            label: "ssp".into(),
        }
    }

    #[test]
    fn extinction_shifts_total_and_sbf_by_exactly_a() {
        let iso = fixture();
        let mut s = spec(&iso, Normalization::Count { value: 20_000 });
        s.mag_limit = Some(MagLimit { magnitude: 30.0, band: "LSST_i".into(), frame: CutoffFrame::IntrinsicApparent });
        s.distance_pc = 1.0e6;
        let p0 = build(&s, Seed(3), "0").unwrap();
        assert_eq!(p0.components[0].sample_fraction.regime, SamplingRegime::Partial);
        let a = vec![1.0; iso.filters.len()];
        let p1 = p0.with_observing_conditions(None, Some(&a), None).unwrap();
        let b = p0.filter_index("LSST_i").unwrap();
        let all = [0u32];
        let (s0, s1) = (p0.band_sums(b, None, &all), p1.band_sums(b, None, &all));
        assert!((s1.total_mag() - s0.total_mag() - 1.0).abs() < 1e-12);
        assert!((s1.sbf_mag() - s0.sbf_mag() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn mass_normalization_and_cutoff_regimes() {
        let iso = fixture();
        let s = spec(&iso, Normalization::CurrentMass { value: 1.0e4 });
        let p = build(&s, Seed(5), "0").unwrap();
        let c = &p.components[0];
        assert!(c.total_mass >= 1.0e4 * 0.97 && c.total_mass < 1.0e4 * 1.05, "{}", c.total_mass);
        let mut bright = spec(&iso, Normalization::Count { value: 1000 });
        bright.mag_limit = Some(MagLimit { magnitude: -20.0, band: "LSST_i".into(), frame: CutoffFrame::Observed });
        let pb = build(&bright, Seed(5), "0").unwrap();
        assert_eq!(pb.num_stars(), 0);
        assert_eq!(pb.components[0].sample_fraction.regime, SamplingRegime::Unresolved);
        assert!(pb.components[0].unresolved.flux1_abs[0] > 0.0);
    }

    #[test]
    fn composition_keeps_moments_in_either_order() {
        let iso = fixture();
        let mut s = spec(&iso, Normalization::Count { value: 5000 });
        let full = build(&s, Seed(1), "0").unwrap();
        s.mag_limit = Some(MagLimit { magnitude: 6.0, band: "LSST_i".into(), frame: CutoffFrame::Observed });
        let part = build(&s, Seed(2), "0").unwrap();
        for order in [[&full, &part], [&part, &full]] {
            let c = compose(&[(order[0], None), (order[1], None)], true).unwrap();
            assert_eq!(c.components.len(), 2);
            assert_eq!(c.num_stars(), full.num_stars() + part.num_stars());
            let b = c.filter_index("LSST_r").unwrap();
            let sum = c.band_sums(b, None, &[0, 1]).flux();
            let parts = full.band_sums(b, None, &[0]).flux() + part.band_sums(b, None, &[0]).flux();
            assert!((sum / parts - 1.0).abs() < 1e-12);
            assert!((c.total_mass() - full.total_mass() - part.total_mass()).abs() < 1e-9 * c.total_mass());
        }
    }

    #[test]
    fn chunked_band_sums_match_a_plain_loop() {
        let iso = fixture();
        let s = spec(&iso, Normalization::Count { value: 150_000 });
        let p = build(&s, Seed(12), "0").unwrap();
        let b = p.filter_index("LSST_g").unwrap();
        let sums = p.band_sums(b, None, &[0]);
        let (mut f, mut q) = (0.0, 0.0);
        let off = p.apparent_offset(0, b);
        for m in &p.catalog.abs_mags[b] {
            let fl = 10f64.powf(-0.4 * (m + off));
            f += fl;
            q += fl * fl;
        }
        assert!((sums.discrete_flux / f - 1.0).abs() < 1e-13, "{} vs {f}", sums.discrete_flux);
        assert!((sums.discrete_flux2 / q - 1.0).abs() < 1e-13, "{} vs {q}", sums.discrete_flux2);
        // Deterministic across calls.
        let sums2 = p.band_sums(b, None, &[0]);
        assert_eq!(sums.discrete_flux.to_bits(), sums2.discrete_flux.to_bits());
        assert_eq!(sums.discrete_flux2.to_bits(), sums2.discrete_flux2.to_bits());
        assert_eq!(sums.discrete_count, 150_000.0);
    }

    #[test]
    fn phase_boundaries() {
        assert_eq!(phase_label(201.999), "PMS");
        assert_eq!(phase_label(202.0), "MS");
        assert_eq!(phase_label(605.0), "RGB");
        assert_eq!(phase_label(605.0001), "CHeB");
        assert_eq!(phase_label(1409.0), "postAGB");
        assert_eq!(phase_label(1710.0), "postAGB");
        assert_eq!(phase_label(1710.5), "WDCS");
        assert!(in_phase("giants", 1408.9).unwrap() && !in_phase("giants", 1409.0).unwrap());
    }

    #[test]
    fn streaming_build_and_recipe_match_materialized() {
        let iso = fixture();
        let cases = [
            (Normalization::Count { value: 150_000 }, None, StoppingPolicy::WholeBatch),
            (Normalization::Count { value: 150_000 }, Some(MagLimit { magnitude: 29.0, band: "LSST_i".into(), frame: CutoffFrame::Observed }), StoppingPolicy::WholeBatch),
            (Normalization::CurrentMass { value: 2.0e4 }, None, StoppingPolicy::WholeBatch),
            (Normalization::CurrentMass { value: 2.0e4 }, Some(MagLimit { magnitude: 28.5, band: "LSST_i".into(), frame: CutoffFrame::Observed }), StoppingPolicy::NearestTarget),
        ];
        for (idx, (norm, mag_limit, stopping)) in cases.into_iter().enumerate() {
            let mut s = spec(&iso, norm);
            s.distance_pc = 3.0e6;
            s.mag_limit = mag_limit;
            s.stopping = stopping;
            let full = build(&s, Seed(42 + idx as u64), "c0").unwrap();
            let (comp, recipe) = build_streaming(&s, Seed(42 + idx as u64), "c0").unwrap();
            let fc = &full.components[0];
            assert_eq!(comp.num_discrete, fc.num_discrete, "case {idx}");
            assert!((comp.total_mass / fc.total_mass - 1.0).abs() < 1e-12, "case {idx}");
            assert!((comp.sampled_mass / fc.sampled_mass - 1.0).abs() < 1e-12, "case {idx}");
            assert!((comp.discrete_initial_mass / fc.discrete_initial_mass - 1.0).abs() < 1e-12, "case {idx}");
            // Exact star-by-star mass reproduction!
            let mut streamed = Vec::new();
            recipe.stream_masses_ordered(&iso, |ch| {
                streamed.extend_from_slice(ch);
                Ok(())
            }).unwrap();
            assert_eq!(streamed, full.catalog.initial_mass, "case {idx} masses differ");
            // Slice reproduction!
            if streamed.len() > 200 {
                let sl = recipe.slice_masses(&iso, 123, 77).unwrap();
                assert_eq!(sl, &streamed[123..200], "case {idx} slice differs");
            }
            // Multi-band photometry reproduction!
            let sums = recipe.band_sums_many(&iso, &comp, &[1, 3], true).unwrap();
            for (k, &bi) in [1usize, 3].iter().enumerate() {
                let ref_s = full.band_sums(bi, None, &[0]);
                assert!((sums[k].total_mag() - ref_s.total_mag()).abs() < 1e-11, "case {idx} band {bi}");
                assert!((sums[k].sbf_mag() - ref_s.sbf_mag()).abs() < 1e-11, "case {idx} band {bi}");
            }
        }
    }

    #[test]
    fn bright_intervals_avoids_faint_wd_overdraw_and_preserves_mass_and_photometry() {
        let iso = fixture();
        // Giant galaxy at 16.5 Mpc with mag_limit 1 mag below RGB tip: post-AGB/WD tracks
        // waste ~94% of ArtPop draws, while BrightIntervals draws ONLY bright giants.
        let mut s_art = spec(&iso, Normalization::CurrentMass { value: 1.0e9 });
        s_art.distance_pc = 16.5e6;
        s_art.mag_limit = Some(MagLimit { magnitude: 29.0, band: "LSST_i".into(), frame: CutoffFrame::Observed });
        s_art.max_stars = 50_000_000;
        let (c_art, _) = build_streaming(&s_art, Seed(101), "c0").unwrap();
        let art_draws = c_art.sampling["draws"].as_u64().unwrap();

        let mut s_bi = spec(&iso, Normalization::CurrentMass { value: 1.0e9 });
        s_bi.distance_pc = 16.5e6;
        s_bi.mag_limit = s_art.mag_limit.clone();
        s_bi.mode = SamplingMode::BrightIntervals;
        s_bi.max_stars = 50_000_000;
        let (c_bi, r_bi) = build_streaming(&s_bi, Seed(101), "c0").unwrap();
        let bi_draws = c_bi.sampling["draws"].as_u64().unwrap();
        assert!(bi_draws < art_draws / 5, "expected massive draw savings: bi={bi_draws} art={art_draws}");
        assert_eq!(c_bi.num_discrete, bi_draws, "zero wasted draws in BrightIntervals");
        // Kept discrete counts, total mass, and total magnitudes across bands match closely!
        assert!(((c_bi.num_discrete as f64 - c_art.num_discrete as f64) / c_art.num_discrete as f64).abs() < 0.05);
        assert!(((c_bi.total_mass - 1.0e9) / 1.0e9).abs() < 0.03, "mass={}", c_bi.total_mass);
        let sums_bi = r_bi.band_sums_many(&iso, &c_bi, &[1, 3], true).unwrap();
        let p_art = build(&s_art, Seed(101), "c0").unwrap();
        for (k, &bi) in [1usize, 3].iter().enumerate() {
            let ref_s = p_art.band_sums(bi, None, &[0]);
            assert!((sums_bi[k].total_mag() - ref_s.total_mag()).abs() < 0.03, "band {bi}: {} vs {}", sums_bi[k].total_mag(), ref_s.total_mag());
        }
        // Materialized build matches streaming build bit-for-bit in BrightIntervals mode!
        let p_bi = build(&s_bi, Seed(101), "c0").unwrap();
        assert_eq!(p_bi.num_stars() as u64, c_bi.num_discrete);
        let mut streamed = Vec::new();
        r_bi.stream_masses_ordered(&iso, |ch| {
            streamed.extend_from_slice(ch);
            Ok(())
        })
        .unwrap();
        assert_eq!(streamed, p_bi.catalog.initial_mass);

        // Actionable RESOURCE_LIMIT error when ArtPop012 exceeds cap.
        s_art.max_stars = bi_draws * 2; // too small for ArtPop012, plenty for BrightIntervals
        let err = build_streaming(&s_art, Seed(101), "c0").unwrap_err();
        assert_eq!(err.code, ErrorCode::ResourceLimit);
        assert!(err.details["wasted_faint_fraction"].as_f64().unwrap() > 0.5);
        assert!(err.details["bright_intervals_expected_draws"].as_u64().unwrap() < s_art.max_stars);
        assert!(err.message.contains("bright_intervals"), "{}", err.message);
    }

    #[test]
    fn smooth_only_resolved_false_and_total_mag_normalization() {
        let iso = fixture();
        let ext = vec![0.0; iso.filters.len()];
        let target_mag = 21.5;
        let eq_mass = total_mag_to_current_mass(&iso, &Imf::kroupa(), "LSST_r", target_mag, CutoffFrame::Observed, 16.5e6, &ext, true, &RemnantModel::default()).unwrap();
        let mut s = spec(&iso, Normalization::CurrentMass { value: eq_mass });
        s.distance_pc = 16.5e6;
        s.resolved = false;
        let (comp, rec) = build_streaming(&s, Seed(0), "c0").unwrap();
        assert_eq!(comp.num_discrete, 0);
        assert_eq!(comp.sample_fraction.regime, SamplingRegime::Unresolved);
        let r_idx = iso.filter_index("LSST_r").unwrap();
        let sums = rec.band_sums_many(&iso, &comp, &[r_idx], true).unwrap();
        assert!((sums[0].total_mag() - target_mag).abs() < 1e-11, "got={} want={target_mag}", sums[0].total_mag());
    }

    #[test]
    fn mag_limit_below_main_sequence_keeps_all_bright_stars() {
        let mut iso = fixture();
        let i_idx = iso.filter_index("LSST_i").unwrap();
        // In NIR bands (e.g. Roman F106/F184), hot white dwarfs at the top end of
        // the isochrone plunge far fainter than 0.1 Msun M dwarfs at mags[0].
        let ms_bottom_abs = iso.mags[i_idx][0];
        let tail_start = iso.len().saturating_sub(20);
        for (j, mag) in iso.mags[i_idx][tail_start..].iter_mut().enumerate() {
            *mag = ms_bottom_abs + 0.5 + 0.3 * j as f64;
        }
        let d_pc = 12_000.0; // 12 kpc globular cluster
        let shift = distance_modulus(d_pc);
        let ms_bottom = ms_bottom_abs + shift;
        let faintest_wd = iso.mags[i_idx].iter().copied().fold(f64::NEG_INFINITY, f64::max) + shift;
        assert!(faintest_wd > ms_bottom + 3.0);

        // Place mag_limit fainter than the lowest-mass MS star, yet brighter than the faintest WD star.
        let lim_mag = ms_bottom + 0.5 * (faintest_wd - ms_bottom);
        let lim = MagLimit { magnitude: lim_mag, band: "LSST_i".into(), frame: CutoffFrame::Observed };
        let ext = vec![0.0; iso.filters.len()];
        let frac = sample_fraction(&iso, &Imf::kroupa(), Some(&lim), d_pc, &ext).unwrap();
        assert_eq!(frac.regime, SamplingRegime::Partial);
        assert_eq!(frac.mass_limit, iso.m_min(), "mass_limit must stay at m_min, not jump onto WD tail");
        assert_eq!(frac.frac_num_sampled, 1.0);
        assert_eq!(frac.frac_mass_sampled, 1.0);

        let mut s_art = spec(&iso, Normalization::CurrentMass { value: 1.0e4 });
        s_art.distance_pc = d_pc;
        s_art.mag_limit = Some(lim.clone());
        let p_art = build(&s_art, Seed(42), "c0").unwrap();
        let (c_art, _) = build_streaming(&s_art, Seed(42), "c0").unwrap();

        let mut s_bi = spec(&iso, Normalization::CurrentMass { value: 1.0e4 });
        s_bi.distance_pc = d_pc;
        s_bi.mag_limit = Some(lim);
        s_bi.mode = SamplingMode::BrightIntervals;
        let p_bi = build(&s_bi, Seed(42), "c0").unwrap();

        assert_eq!(p_art.num_stars() as u64, c_art.num_discrete);
        assert!(p_art.num_stars() > 15_000, "all main-sequence stars must be retained discretely, got {}", p_art.num_stars());
        assert!(
            ((p_art.num_stars() as f64 - p_bi.num_stars() as f64) / p_bi.num_stars() as f64).abs() < 0.05,
            "ArtPop012 ({}) and BrightIntervals ({}) must agree when mag_limit is past MS bottom",
            p_art.num_stars(),
            p_bi.num_stars()
        );
        assert!(((p_art.components[0].total_mass - 1.0e4) / 1.0e4).abs() < 0.05);
    }
}
