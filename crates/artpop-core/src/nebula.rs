//! Star-forming regions: ionized gas powered by young clusters.
//!
//! The model follows ionizing photons. A star formation rate forms clusters with a Schechter mass function at a
//! uniform rate; each emits ionizing photons at a rate set by its mass and age. The photons that stay near the
//! cluster ionize an H II region whose size follows from the ambient density (Strömgren 1939; Spitzer 1978), and
//! the rest ionize a diffuse layer. Case B recombination turns absorbed photons into hydrogen lines and nebular
//! continuum, and the oxygen abundance sets the metal lines. `docs/NEBULAR_MODEL.md` derives and tests each step.
//!
//! Lengths are parsecs, times Myr, masses Msun, photon rates s^-1, densities cm^-3 and wavelengths vacuum Angstrom.

use crate::convolve::{Boundary, Method, convolve};
use crate::dust_los::{SpiralArms, fade, grad, hash};
use crate::error::{Error, ErrorCode, Result};
use crate::image::Image;
use crate::rng::{Seed, Stream};
use rayon::prelude::*;

pub const H: f64 = 6.626_070_15e-27;
pub const C_ANGSTROM: f64 = 2.997_924_58e18;
const K: f64 = 1.380_649e-16;
const M_H: f64 = 1.6735e-24;
pub const PC_CM: f64 = 3.085_677_581_491_367e18;
const KMS_PC_PER_MYR: f64 = 1.022_712;
/// Hydrogen Lyman limit (Hz).
const NU_LYMAN: f64 = 3.288_051e15;

// ------------------------------------------------------------------ recombination

/// Case B recombination coefficient (cm^3 s^-1); Draine (2011) eq. 14.6.
pub fn alpha_b(te: f64) -> f64 {
    let t = te / 1e4;
    2.54e-13 * t.powf(-0.8163 - 0.0208 * t.ln())
}

/// Effective recombination coefficients of H-alpha and H-beta; Draine (2011) eqs. 14.8 and 14.9.
fn alpha_eff(te: f64) -> (f64, f64) {
    let t = te / 1e4;
    (1.17e-13 * t.powf(-0.942 - 0.031 * t.ln()), 3.03e-14 * t.powf(-0.874 - 0.058 * t.ln()))
}

const HALPHA: f64 = 6564.61;
const HBETA: f64 = 4862.68;

/// H-beta energy (erg) per absorbed ionizing photon.
pub fn hbeta_per_photon(te: f64) -> f64 {
    alpha_eff(te).1 / alpha_b(te) * H * C_ANGSTROM / HBETA
}

/// H-alpha energy (erg) per absorbed ionizing photon (1.37e-12 erg at 10^4 K).
pub fn halpha_per_photon(te: f64) -> f64 {
    alpha_eff(te).0 / alpha_b(te) * H * C_ANGSTROM / HALPHA
}

// ------------------------------------------------------------------ lines

#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub name: String,
    pub wavelength_angstrom: f64,
    /// Energy flux relative to H-beta.
    pub over_hbeta: f64,
}

/// Abundance range of the strong-line calibrations.
pub const OXYGEN_RANGE: (f64, f64) = (7.6, 8.9);

fn poly(c: &[f64], x: f64) -> f64 {
    10f64.powf(c.iter().rev().fold(0.0, |s, k| s * x + k))
}

/// Emission lines relative to H-beta for electron temperature `te` and oxygen abundance `12 + log(O/H)`.
///
/// Hydrogen: case B (Osterbrock & Ferland 2006, table 4.4). Metals: the empirical R2, R3, N2 and S2 calibrations of
/// Curti et al. (2020). Doublets split by atomic physics ([O III], [N II]) or at the low-density limit ([S II]).
pub fn lines(te: f64, oxygen: f64) -> Vec<Line> {
    let ha = halpha_per_photon(te) / hbeta_per_photon(te);
    let x = oxygen - 8.69;
    let r2 = poly(&[0.435, -1.362, -5.655, -4.851, -0.478, 0.736], x);
    let r3 = poly(&[-0.277, -3.549, -3.593, -0.981], x);
    let n2 = ha * poly(&[-0.489, 1.513, -2.554, -5.293, -2.867], x);
    let s2 = ha * poly(&[-0.442, -0.360, -6.271, -8.339, -3.559], x);
    [
        ("[OII]3727", 3728.8, r2),
        ("Hdelta", 4102.89, 0.259),
        ("Hgamma", 4341.68, 0.468),
        ("Hbeta", HBETA, 1.0),
        ("[OIII]4959", 4960.30, r3 / 2.98),
        ("[OIII]5007", 5008.24, r3),
        ("HeI5876", 5877.25, 0.13),
        ("[NII]6548", 6549.86, n2 / 3.05),
        ("Halpha", HALPHA, ha),
        ("[NII]6584", 6585.27, n2),
        ("[SII]6716", 6718.29, s2 * 1.44 / 2.44),
        ("[SII]6731", 6732.67, s2 / 2.44),
        ("Padelta", 10052.1, 0.0555),
        ("Pagamma", 10941.1, 0.0904),
        ("Pabeta", 12821.6, 0.163),
        ("Paalpha", 18756.1, 0.339),
        ("Brgamma", 21661.2, 0.0278),
    ]
    .into_iter()
    .map(|(n, w, f)| Line { name: n.into(), wavelength_angstrom: w, over_hbeta: f })
    .collect()
}

// ------------------------------------------------------------------ nebular continuum

/// Singly ionized helium per hydrogen; its continuum is treated as hydrogenic.
const HE_PLUS: f64 = 0.1;

/// Free-bound photon-energy emission coefficient to levels `n >= 2` (erg cm^3 s^-1 Hz^-1): Kramers cross-sections in
/// the Milne relation. Recombinations to `n = 1` are reabsorbed in case B.
fn free_bound(nu: f64, te: f64) -> f64 {
    let kt = K * te;
    let ry = H * NU_LYMAN;
    let lambda3 = (H * H / (2.0 * std::f64::consts::PI * 9.109_383_7e-28 * kt)).powf(1.5);
    let c = C_ANGSTROM * 1e-8;
    let mut s = 0.0;
    for n in 2..=60 {
        let n = n as f64;
        let excess = H * nu - ry / (n * n);
        if excess < 0.0 {
            continue;
        }
        let sigma = 7.907e-18 * n * (NU_LYMAN / (n * n) / nu).powi(3);
        s += n * n * sigma * (-excess / kt).exp();
    }
    4.0 * std::f64::consts::PI * 2.0 * H * nu.powi(3) / (c * c) * lambda3 * s
}

/// Free-free emission coefficient with a constant Gaunt factor.
fn free_free(nu: f64, te: f64) -> f64 {
    const GAUNT: f64 = 1.15;
    6.842e-38 * te.powf(-0.5) * (-H * nu / (K * te)).exp() * GAUNT
}

/// Two-photon profile `A(y)` (s^-1) of Nussbaumer & Schmutz (1984), `y = nu / nu(Ly-alpha)`.
fn two_photon_profile(y: f64) -> f64 {
    let w = y * (1.0 - y);
    if w <= 0.0 {
        return 0.0;
    }
    let g = (4.0 * w).powf(0.8);
    202.0 * (w * (1.0 - g) + 0.88 * w.powf(1.53) * g)
}

/// Two-photon emission coefficient. About a third of case B recombinations pass through 2s (Draine 2011, section
/// 14.2.4); collisions to 2p compete above the critical density of 1880 cm^-3.
fn two_photon(nu: f64, te: f64, density: f64) -> f64 {
    let nu_a = 0.75 * NU_LYMAN;
    let f_2s = 0.328 * (te / 1e4).powf(0.115) / (1.0 + density / 1880.0);
    f_2s * alpha_b(te) * H * nu * two_photon_profile(nu / nu_a) / 8.2249 / nu_a
}

/// Nebular continuum energy per absorbed ionizing photon per Hz (erg Hz^-1) at a rest wavelength.
pub fn continuum_per_photon(wavelength_angstrom: f64, te: f64, density: f64) -> f64 {
    let nu = C_ANGSTROM / wavelength_angstrom;
    ((1.0 + HE_PLUS) * (free_bound(nu, te) + free_free(nu, te)) + two_photon(nu, te, density)) / alpha_b(te)
}

// ------------------------------------------------------------------ bandpasses

/// Relative throughput of a photon-counting band.
#[derive(Debug, Clone, PartialEq)]
pub enum Bandpass {
    /// Unit throughput within `width` of `center` (Angstrom).
    TopHat { center: f64, width: f64 },
    /// Tabulated throughput, linear between points and zero outside.
    Curve { wavelength: Vec<f64>, throughput: Vec<f64> },
}

impl Bandpass {
    pub fn range(&self) -> (f64, f64) {
        match self {
            Bandpass::TopHat { center, width } => (center - width / 2.0, center + width / 2.0),
            Bandpass::Curve { wavelength, .. } => (wavelength[0], wavelength[wavelength.len() - 1]),
        }
    }

    pub fn throughput(&self, w: f64) -> f64 {
        let (lo, hi) = self.range();
        if w < lo || w > hi {
            return 0.0;
        }
        match self {
            Bandpass::TopHat { .. } => 1.0,
            Bandpass::Curve { wavelength, throughput } => {
                let i = wavelength.partition_point(|x| *x <= w).clamp(1, wavelength.len() - 1);
                let f = (w - wavelength[i - 1]) / (wavelength[i] - wavelength[i - 1]);
                throughput[i - 1] + f * (throughput[i] - throughput[i - 1])
            }
        }
    }

    /// Intervals `[(λ0, T0), (λ1, T1)]` of linear throughput, without those that are zero throughout.
    fn intervals(&self) -> Vec<[(f64, f64); 2]> {
        let (lo, hi) = self.range();
        match self {
            Bandpass::TopHat { .. } => vec![[(lo, 1.0), (hi, 1.0)]],
            Bandpass::Curve { wavelength, throughput } => {
                let nodes: Vec<(f64, f64)> = wavelength.iter().copied().zip(throughput.iter().copied()).collect();
                nodes.windows(2).map(|w| [w[0], w[1]]).filter(|[a, b]| a.1 > 0.0 || b.1 > 0.0).collect()
            }
        }
    }
}

/// `integral T dlnλ` over the intervals of a band and the `T`-weighted mean of `f(λ)`. Every interval is integrated on
/// its own, so the result does not depend on how far a curve is padded with zeros.
fn band_mean(intervals: &[[(f64, f64); 2]], f: impl Fn(f64) -> f64) -> (f64, f64) {
    /// Longest step in `ln λ`, short enough for the recombination edges of the continuum.
    const STEP: f64 = 5e-4;
    let (mut s, mut t) = (0.0, 0.0);
    for [(w0, t0), (w1, t1)] in intervals {
        let span = (w1 / w0).ln();
        let n = (span / STEP).ceil().clamp(1.0, 10_000.0);
        let d = span / n;
        for i in 0..n as usize {
            // Two-point Gauss-Legendre.
            for g in [0.5 - 0.5 / 3f64.sqrt(), 0.5 + 0.5 / 3f64.sqrt()] {
                let w = w0 * ((i as f64 + g) * d).exp();
                let v = (t0 + (w - w0) / (w1 - w0) * (t1 - t0)) * 0.5 * d;
                t += v;
                s += v * f(w);
            }
        }
    }
    (t, s / t)
}

/// `[lines, continuum]` of a band and the share of each line.
pub type BandLight = ([f64; 2], Vec<(String, f64)>);

/// Band-averaged luminosity density per absorbed ionizing photon rate, as `[lines, continuum]` in erg Hz^-1. Divide by
/// `4 pi d_L^2` for the observed flux density.
///
/// `redshift` moves the spectrum through the band and `transmission(λ)` applies a screen at the rest wavelength.
pub fn band_per_photon(band: &Bandpass, lines: &[Line], te: f64, density: f64, redshift: f64, transmission: impl Fn(f64) -> Result<f64>) -> Result<BandLight> {
    let z1 = 1.0 + redshift;
    let hb = hbeta_per_photon(te);
    let intervals = band.intervals();
    // Validate the screen where the band transmits before using it inside the quadrature.
    if let (Some(a), Some(b)) = (intervals.first(), intervals.last()) {
        transmission(a[0].0 / z1)?;
        transmission(b[1].0 / z1)?;
    }
    // Rest-frame luminosity per unit frequency is squeezed into 1 + z fewer hertz: f_nu = (1 + z) L_nu(rest) / 4 pi d_L^2.
    let (norm, cont) = band_mean(&intervals, |w| z1 * continuum_per_photon(w / z1, te, density) * transmission(w / z1).unwrap_or(0.0));
    if !(norm > 0.0 && norm.is_normal() && cont.is_finite()) {
        return Err(Error::new(ErrorCode::InvalidParameter, "The band's integrated throughput must be positive and finite."));
    }
    let mut each = Vec::new();
    for l in lines {
        let w = l.wavelength_angstrom * z1;
        let t = band.throughput(w);
        if t > 0.0 && l.over_hbeta > 0.0 {
            // <f_nu> = integral(f_nu T dnu/nu) / integral(T dnu/nu); a line contributes F T / nu.
            each.push((l.name.clone(), l.over_hbeta * hb * transmission(l.wavelength_angstrom)? * t * w / C_ANGSTROM / norm));
        }
    }
    // An empty float sum is -0.0.
    Ok(([0.0 + each.iter().map(|e| e.1).sum::<f64>(), cont], each))
}

// ------------------------------------------------------------------ clusters and H II regions

/// Ionizing photons emitted over a cluster's life per Msun formed, in units of `yr s^-1`: the steady-state photon
/// rate per unit star formation rate, from `log SFR = log L(Halpha) - 41.27` (Kennicutt & Evans 2012; Kroupa IMF).
pub fn photons_per_sfr() -> f64 {
    10f64.powf(41.27) / 1.37e-12
}

/// Age (Myr) at which a coeval cluster's ionizing output starts to fall, and the power law it then follows
/// (Tenorio-Tagle et al. 2005).
pub const FADE_MYR: f64 = 3.5;
const FADE_INDEX: f64 = 5.0;

/// Ionizing photon rate per Msun (s^-1) of a coeval cluster of age `t` Myr. Its time integral is `photons_per_sfr`.
pub fn ionizing_rate_per_msun(t: f64) -> f64 {
    let q0 = photons_per_sfr() / (FADE_MYR * 1e6 * FADE_INDEX / (FADE_INDEX - 1.0));
    if t <= FADE_MYR { q0 } else { q0 * (t / FADE_MYR).powf(-FADE_INDEX) }
}

/// Strömgren radius (pc) for a photon rate and hydrogen density.
pub fn stromgren_radius(q: f64, density: f64, te: f64) -> f64 {
    (3.0 * q / (4.0 * std::f64::consts::PI * density * density * alpha_b(te))).cbrt() / PC_CM
}

/// Isothermal sound speed (km/s) of fully ionized gas (mean particle mass 0.61 m_H).
pub fn sound_speed(te: f64) -> f64 {
    (K * te / (0.61 * M_H)).sqrt() / 1e5
}

/// Radius (pc) of an H II region born with Strömgren radius `rs`: Spitzer's (1978) pressure-driven expansion, halted
/// where its thermal pressure meets the turbulent pressure of the surrounding gas.
pub fn expanded_radius(rs: f64, age_myr: f64, te: f64, ambient_dispersion_kms: f64) -> f64 {
    let ci = sound_speed(te);
    let r = rs * (1.0 + 7.0 * ci * KMS_PC_PER_MYR * age_myr / (4.0 * rs)).powf(4.0 / 7.0);
    let stall = if ambient_dispersion_kms > 0.0 { (ci / ambient_dispersion_kms).powf(4.0 / 3.0).max(1.0) } else { f64::INFINITY };
    r.min(rs * stall)
}

/// Schechter cluster mass function `dN/dM ~ M^-slope exp(-M / cutoff)` above `min`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassFunction {
    pub min: f64,
    pub cutoff: f64,
    pub slope: f64,
}

impl MassFunction {
    /// Cumulative number on a logarithmic mass grid, and the mean mass.
    fn table(&self) -> Result<(Vec<f64>, Vec<f64>, f64)> {
        const N: usize = 4000;
        let top = (20.0 * self.cutoff).max(self.min * 1.001);
        let d = (top / self.min).ln() / N as f64;
        let (mut m, mut cum) = (vec![self.min], vec![0.0]);
        let mut mass = 0.0;
        for i in 0..N {
            let mid = self.min * ((i as f64 + 0.5) * d).exp();
            let n = (mid / self.min).powf(1.0 - self.slope) * (-mid / self.cutoff).exp() * d;
            mass += n * mid;
            m.push(self.min * ((i + 1) as f64 * d).exp());
            cum.push(cum[i] + n);
        }
        let total = cum[N];
        let mean = mass / total;
        if !(total.is_normal() && mean.is_normal() && m[N].is_finite()) {
            return Err(Error::new(ErrorCode::OutOfDomain, "The cluster mass function cannot be evaluated over this mass range.").at("/clusters/min_msun"));
        }
        cum.iter_mut().for_each(|c| *c /= total);
        Ok((m, cum, mean))
    }

    pub fn mean(&self) -> Result<f64> {
        Ok(self.table()?.2)
    }
}

/// Draws a sky offset (pc).
pub type CellSampler = Box<dyn Fn(&mut Stream) -> (f64, f64) + Sync>;

/// Where stars form: an axisymmetric disk with optional spiral arms, or cells of a map.
pub enum Distribution {
    Disk {
        scale_length: f64,
        hole: f64,
        edge: f64,
        scale_height: f64,
        spiral: Option<SpiralArms>,
    },
    /// Sky offsets (pc) drawn from a weight map: cells `(x, y)` of size `cell` with cumulative weights.
    Map {
        cells: CellSampler,
    },
}

/// Groups that clusters form in, with a common origin in space and time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complexes {
    /// Range of stellar masses (Msun), with equal total mass per logarithmic interval as in molecular clouds.
    pub mass: (f64, f64),
    /// Radius (pc) holding 95% of the clusters of a 10^5 Msun complex in projection, 2.45 standard deviations.
    pub radius: f64,
}

impl Complexes {
    /// Mass at cumulative number `u` for `dN/dM ~ M^-2`, and the radius from `M ~ R^2.33` (Bastian et al. 2005).
    fn draw(&self, u: f64) -> (f64, f64) {
        let (lo, hi) = self.mass;
        let m = 1.0 / (1.0 / lo - u * (1.0 / lo - 1.0 / hi));
        (m, self.radius * (m / 1e5).powf(1.0 / 2.33))
    }
}

/// Time (Myr) over which a complex forms its clusters (Bastian et al. 2005: all younger than 10 Myr).
const COMPLEX_MYR: f64 = 10.0;

pub struct Model {
    /// Star formation rate (Msun/yr).
    pub sfr: f64,
    /// Oldest clusters followed (Myr).
    pub max_age: f64,
    pub masses: MassFunction,
    /// `None` places clusters independently.
    pub complexes: Option<Complexes>,
    /// Ambient hydrogen density and its log-normal scatter (dex).
    pub density: f64,
    pub density_scatter_dex: f64,
    pub ambient_dispersion_kms: f64,
    pub te: f64,
    /// Wind-cavity radius as a fraction of the region radius, reached at `FADE_MYR`.
    pub cavity: f64,
    /// Log-normal width of the density inside regions.
    pub sigma_ln: f64,
    pub diffuse_fraction: f64,
    pub distribution: Distribution,
    pub inclination: f64,
    pub position_angle: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Region {
    /// Sky offset from the galaxy centre (pc; position angle applied).
    pub x: f64,
    pub y: f64,
    pub mass: f64,
    pub age: f64,
    /// Ionizing photon rate emitted by the cluster now.
    pub q: f64,
    /// Radius of the ionized gas (pc).
    pub radius: f64,
    pub cavity: f64,
    pub seed: u32,
}

/// Most clusters one model may draw.
pub const MAX_CLUSTERS: usize = 5_000_000;

fn too_many_clusters(count: f64, max: usize) -> Error {
    Error::new(
        ErrorCode::ResourceLimit,
        format!("About {count:.2e} clusters would form, more than {:.0e}. Raise clusters.min_msun or lower max_age_myr.", max as f64),
    )
    .at("/clusters/min_msun")
}

/// Expected number of clusters; `RESOURCE_LIMIT` above [`MAX_CLUSTERS`].
pub fn expected_clusters(m: &Model) -> Result<f64> {
    let n = m.sfr * m.max_age * 1e6 / m.masses.mean()?;
    if n <= MAX_CLUSTERS as f64 { Ok(n) } else { Err(too_many_clusters(n, MAX_CLUSTERS)) }
}

/// Draw the clusters formed over the last `max_age` and the H II regions around them.
pub fn sample_regions(m: &Model, seed: Seed) -> Result<Vec<Region>> {
    sample_up_to(m, seed, MAX_CLUSTERS)
}

fn sample_up_to(m: &Model, seed: Seed, max: usize) -> Result<Vec<Region>> {
    let mut rng = seed.stream("nebula.clusters", &[]);
    let target = m.sfr * m.max_age * 1e6;
    let (masses, cum, _) = m.masses.table()?;
    let radial = match &m.distribution {
        Distribution::Disk { scale_length, hole, edge, .. } => Some(radial_table(*scale_length, *hole, *edge)),
        Distribution::Map { .. } => None,
    };
    let (sp, cp) = m.position_angle.sin_cos();
    let (si, ci) = m.inclination.sin_cos();
    let mut out = Vec::new();
    let mut formed = 0.0;
    // Current complex: in-plane position, age and the total mass at which it is complete.
    let (mut site, mut born, mut full) = ((0.0, 0.0), 0.0, 0.0);
    let mut spread = 0.0;
    loop {
        let mass = lookup(&cum, &masses, rng.uniform());
        // Stop at the total mass; the last cluster is kept when that lands closer to it.
        if formed + mass > target && (formed + mass - target > target - formed) {
            break;
        }
        if out.len() >= max {
            return Err(too_many_clusters(out.len() as f64 * target / formed, max));
        }
        formed += mass;
        if formed > full || out.is_empty() || m.complexes.is_none() {
            if let Some(c) = &m.complexes {
                let (mass_complex, radius) = c.draw(rng.uniform());
                full = formed - mass + mass_complex;
                spread = radius / 2.45;
            }
            born = m.max_age * rng.uniform();
            site = match &m.distribution {
                Distribution::Map { cells } => cells(&mut rng),
                Distribution::Disk { spiral, .. } => {
                    let (rs, rc) = radial.as_ref().expect("disk table");
                    let r = lookup(rc, rs, rng.uniform());
                    let phi = azimuth(spiral.as_ref(), r, &mut rng);
                    (r * phi.cos(), r * phi.sin())
                }
            };
        }
        let (mut age, mut at) = (born, site);
        if m.complexes.is_some() {
            // Reflection at both ends keeps the ages of all clusters uniform.
            let t = (born + COMPLEX_MYR * (rng.uniform() - 0.5)).rem_euclid(2.0 * m.max_age);
            age = t.min(2.0 * m.max_age - t);
            at = (site.0 + spread * rng.normal(), site.1 + spread * rng.normal());
        }
        let (x, y) = match &m.distribution {
            Distribution::Map { .. } => at,
            Distribution::Disk { scale_height, .. } => {
                let (u, v) = (at.0, at.1 * ci + scale_height * rng.normal() * si);
                (u * cp - v * sp, u * sp + v * cp)
            }
        };
        let density = m.density * 10f64.powf(m.density_scatter_dex * rng.normal());
        let q0 = mass * ionizing_rate_per_msun(0.0);
        let q = mass * ionizing_rate_per_msun(age);
        let rs = stromgren_radius(q0 * (1.0 - m.diffuse_fraction), density, m.te);
        // As the cluster fades its photons keep a smaller volume of the expanded gas ionized.
        let radius = expanded_radius(rs, age, m.te, m.ambient_dispersion_kms) * (q / q0).cbrt();
        let cavity = m.cavity * (age / FADE_MYR).min(1.0);
        out.push(Region { x, y, mass, age, q, radius, cavity, seed: rng.next_u64() as u32 });
        if formed >= target {
            break;
        }
    }
    Ok(out)
}

fn radial_table(scale_length: f64, hole: f64, edge: f64) -> (Vec<f64>, Vec<f64>) {
    let shape = crate::dust_los::DustShape::Exponential { scale_length, hole, edge };
    const N: usize = 4000;
    let rmax = edge.min(20.0 * scale_length);
    let (mut rs, mut cum) = (vec![0.0], vec![0.0]);
    for i in 0..N {
        let r = rmax * (i as f64 + 0.5) / N as f64;
        cum.push(cum[i] + r * crate::dust_los::dust_radial(&shape, r));
        rs.push(rmax * (i + 1) as f64 / N as f64);
    }
    let total = cum[N];
    cum.iter_mut().for_each(|c| *c /= total);
    (rs, cum)
}

/// Inverse of a cumulative table by linear interpolation.
fn lookup(cum: &[f64], values: &[f64], u: f64) -> f64 {
    let i = cum.partition_point(|c| *c <= u).clamp(1, cum.len() - 1);
    let w = cum[i] - cum[i - 1];
    values[i - 1] + if w > 0.0 { (u - cum[i - 1]) / w * (values[i] - values[i - 1]) } else { 0.0 }
}

fn azimuth(spiral: Option<&SpiralArms>, r: f64, rng: &mut Stream) -> f64 {
    let Some(s) = spiral else { return std::f64::consts::TAU * rng.uniform() };
    let peak = 1.0 - s.contrast + s.contrast * s.inv_mean;
    loop {
        let phi = std::f64::consts::TAU * rng.uniform();
        if rng.uniform() * peak.max(1.0) < s.factor(phi, r) {
            return phi;
        }
    }
}

// ------------------------------------------------------------------ images

/// Output frame: pixel size (pc) and the galaxy centre in pixels.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub pixel_pc: f64,
    pub center: (f64, f64),
}

impl Frame {
    fn pixel(&self, x: f64, y: f64) -> (f64, f64) {
        (self.center.0 + x / self.pixel_pc, self.center.1 + y / self.pixel_pc)
    }
}

/// Gradient noise with unit variance, in cells of unit size.
fn noise(x: f64, y: f64, z: f64, seed: u32) -> f64 {
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let (px, py, pz) = (x - fx, y - fy, z - fz);
    let (ix, iy, iz) = (fx as i32, fy as i32, fz as i32);
    let (u, v, w) = (fade(px), fade(py), fade(pz));
    let mut s = 0.0;
    for (dx, wx) in [(0, 1.0 - u), (1, u)] {
        for (dy, wy) in [(0, 1.0 - v), (1, v)] {
            for (dz, wz) in [(0, 1.0 - w), (1, w)] {
                s += wx * wy * wz * grad(hash(ix + dx, iy + dy, iz + dz, seed), px - dx as f64, py - dy as f64, pz - dz as f64);
            }
        }
    }
    s / NOISE_RMS
}
/// Rms of the un-normalized noise, measured by `noise_has_unit_variance`.
pub(crate) const NOISE_RMS: f64 = 0.2701;

/// Three Kolmogorov octaves of noise with unit variance (`P ~ k^-11/3`: amplitudes fall by `2^(-1/3)`).
fn kolmogorov(x: f64, y: f64, z: f64, seed: u32) -> f64 {
    let (mut s, mut f, mut a) = (0.0, 1.0, 0.698);
    for o in 0..3 {
        s += a * noise(f * x + 3.1, f * y + 9.7, f * z + 1.3, seed ^ (o + 1));
        f *= 2.0;
        a *= 0.794;
    }
    s
}

/// Regions with a radius below this many pixels are drawn as uniform shells without internal structure.
const RESOLVED_PIXELS: f64 = 2.0;
/// Smallest drawn radius in pixels.
const MIN_PIXELS: f64 = 0.6;
/// Largest radius of the uneven boundary relative to the region's radius.
pub(crate) const REACH: f64 = 1.6;
pub(crate) const DEPTH_STEPS: usize = 16;

/// One region on the pixel grid, in pixels.
#[derive(Debug, Clone, Copy)]
pub struct Blob {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    pub cavity: f64,
    /// Log-normal width of the internal density; zero draws a uniform shell.
    pub sigma: f64,
    pub seed: u32,
    scale: f64,
}

impl Blob {
    fn half(&self) -> f64 {
        self.r * if self.sigma > 0.0 { REACH } else { 1.0 } + 1.0
    }

    /// Emission measure through the region at a pixel centre, before normalization.
    fn value(&self, ix: f64, iy: f64) -> f64 {
        if self.sigma == 0.0 {
            // A shell of uniform density in closed form, averaged over the pixel when it is small.
            let n = (4.0 / self.r).ceil().clamp(1.0, 8.0) as usize;
            let mut s = 0.0;
            for j in 0..n {
                for i in 0..n {
                    let dx = (ix - self.cx + (i as f64 + 0.5) / n as f64 - 0.5) / self.r;
                    let dy = (iy - self.cy + (j as f64 + 0.5) / n as f64 - 0.5) / self.r;
                    let b2 = dx * dx + dy * dy;
                    s += (1.0 - b2).max(0.0).sqrt() - (self.cavity * self.cavity - b2).max(0.0).sqrt();
                }
            }
            return s / (n * n) as f64;
        }
        let (dx, dy) = ((ix - self.cx) / self.r, (iy - self.cy) / self.r);
        let b2 = dx * dx + dy * dy;
        if b2 >= REACH * REACH {
            return 0.0;
        }
        let zmax = (REACH * REACH - b2).sqrt();
        let step = 2.0 * zmax / DEPTH_STEPS as f64;
        let soft = self.r.min(20.0);
        let mut s = 0.0;
        for k in 0..DEPTH_STEPS {
            let z = -zmax + (k as f64 + 0.5) * step;
            let r = (b2 + z * z).sqrt().max(1e-6);
            // The ambient gas is as uneven as the gas inside: R ~ n^(-2/3) along each direction.
            let g = kolmogorov(dx / r, dy / r, z / r, self.seed ^ 8);
            let edge = (-2.0 / 3.0 * self.sigma * g.clamp(-2.0, 2.0)).exp().min(REACH - 0.05);
            let outer = ((edge - r) * soft + 0.5).clamp(0.0, 1.0);
            if outer == 0.0 {
                continue;
            }
            let inner = ((r - self.cavity * edge) * soft + 0.5).clamp(0.0, 1.0);
            let ln_n = kolmogorov(2.0 * dx, 2.0 * dy, 2.0 * z, self.seed);
            s += outer * inner * (2.0 * self.sigma * ln_n).exp();
        }
        s * step
    }
}

/// Samples of a blob at pixels `(x0 + i stride, y0 + j stride)`, row by row.
#[derive(Debug, Clone, Copy)]
pub struct Stamp {
    pub blob: usize,
    pub x0: i64,
    pub y0: i64,
    pub stride: usize,
    pub nx: usize,
    pub ny: usize,
}

impl Stamp {
    pub fn len(&self) -> usize {
        self.nx * self.ny
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Evaluates stamps: on the CPU in f64, or on a GPU in f32 (`nebula_gpu`).
pub trait Sampler {
    fn sample(&mut self, blobs: &[Blob], stamps: &[Stamp]) -> Result<Vec<Vec<f64>>>;
}

/// The canonical f64 path.
pub struct Cpu;

impl Sampler for Cpu {
    fn sample(&mut self, blobs: &[Blob], stamps: &[Stamp]) -> Result<Vec<Vec<f64>>> {
        let one = |s: &Stamp| {
            let b = &blobs[s.blob];
            let at = |o: i64, i: usize| (o + (i * s.stride) as i64) as f64;
            (0..s.ny).flat_map(|j| (0..s.nx).map(move |i| (i, j))).map(|(i, j)| b.value(at(s.x0, i), at(s.y0, j))).collect()
        };
        Ok(stamps.par_iter().map(one).collect())
    }
}

/// Blobs wider than this many pixels are normalized on a thinned lattice.
const FULL_LATTICE: f64 = 256.0;
const STAMP_SAMPLES: usize = 1 << 16;
/// Samples per batch: bounds memory, and keeps GPU submissions well under OS watchdog limits.
const BATCH_SAMPLES: usize = 1 << 21;

/// Run `f` over stamps in batches of at most about `BATCH_SAMPLES`.
fn batches(sampler: &mut dyn Sampler, blobs: &[Blob], stamps: &[Stamp], mut f: impl FnMut(&[Stamp], Vec<Vec<f64>>)) -> Result<()> {
    let mut start = 0;
    while start < stamps.len() {
        let (mut end, mut n) = (start, 0);
        while end < stamps.len() && (end == start || n + stamps[end].len() <= BATCH_SAMPLES) {
            n += stamps[end].len();
            end += 1;
        }
        let batch = &stamps[start..end];
        f(batch, sampler.sample(blobs, batch)?);
        start = end;
    }
    Ok(())
}

/// Add blobs of known flux to an image. Every blob is normalized by its own sum over the pixel lattice, so its flux
/// does not depend on the frame or the precision of the sampler. `captured` receives the flux of each blob that falls
/// inside the image.
fn draw(blobs: &[Blob], img: &mut Image, sampler: &mut dyn Sampler, mut captured: Option<&mut [f64]>) -> Result<()> {
    const ROWS: usize = 32;
    let (width, height) = (img.width, img.height);
    // Whole blobs give their sum and pixels at once; large ones need a thinned sum first.
    let (mut thin, mut stamps) = (Vec::new(), Vec::new());
    let mut whole = vec![false; blobs.len()];
    for (k, b) in blobs.iter().enumerate() {
        let h = b.half();
        let (x0, x1) = ((b.cx - h).ceil() as i64, (b.cx + h).floor() as i64);
        let (y0, y1) = ((b.cy - h).ceil() as i64, (b.cy + h).floor() as i64);
        if 2.0 * h <= FULL_LATTICE {
            whole[k] = true;
            stamps.push(Stamp { blob: k, x0, y0, stride: 1, nx: (x1 - x0 + 1) as usize, ny: (y1 - y0 + 1) as usize });
            continue;
        }
        let stride = (2.0 * h / FULL_LATTICE).ceil() as usize;
        thin.push(Stamp { blob: k, x0, y0, stride, nx: (x1 - x0) as usize / stride + 1, ny: (y1 - y0) as usize / stride + 1 });
        let (x0, x1, y0, y1) = (x0.max(0), x1.min(width as i64 - 1), y0.max(0), y1.min(height as i64 - 1));
        if x1 < x0 || y1 < y0 {
            continue;
        }
        let nx = (x1 - x0 + 1) as usize;
        let rows = (STAMP_SAMPLES / nx).max(1);
        for y in (y0..=y1).step_by(rows) {
            stamps.push(Stamp { blob: k, x0, y0: y, stride: 1, nx, ny: rows.min((y1 - y + 1) as usize) });
        }
    }
    let per_unit = |k: usize, sum: f64| if sum > 0.0 { blobs[k].scale / sum } else { 0.0 };
    let mut scale = vec![0.0; blobs.len()];
    batches(sampler, blobs, &thin, |batch, values| {
        for (s, v) in batch.iter().zip(&values) {
            scale[s.blob] = per_unit(s.blob, v.iter().sum::<f64>() * (s.stride * s.stride) as f64);
        }
    })?;
    batches(sampler, blobs, &stamps, |batch, values| {
        for (s, v) in batch.iter().zip(&values) {
            if whole[s.blob] {
                scale[s.blob] = per_unit(s.blob, v.iter().sum());
            }
        }
        if let Some(captured) = captured.as_deref_mut() {
            let inside = |(s, v): (&Stamp, &Vec<f64>)| {
                let clip = |o: i64, n: usize, end: usize| (-o).clamp(0, n as i64) as usize..(end as i64 - o).clamp(0, n as i64) as usize;
                let (xs, ys) = (clip(s.x0, s.nx, width), clip(s.y0, s.ny, height));
                if xs.is_empty() { 0.0 } else { ys.map(|j| v[j * s.nx..][xs.clone()].iter().sum::<f64>()).sum() }
            };
            let sums: Vec<f64> = batch.par_iter().zip(&values).map(inside).collect();
            for (s, sum) in batch.iter().zip(sums) {
                captured[s.blob] += scale[s.blob] * sum;
            }
        }
        // Row strips in parallel, blobs in a fixed order.
        img.data.par_chunks_mut(width * ROWS).enumerate().for_each(|(k, strip)| {
            let top = (k * ROWS) as i64;
            let bottom = top + (strip.len() / width) as i64;
            for (s, v) in batch.iter().zip(&values) {
                let (xa, xb) = (s.x0.max(0), (s.x0 + s.nx as i64).min(width as i64));
                if xa >= xb {
                    continue;
                }
                for y in s.y0.max(top)..(s.y0 + s.ny as i64).min(bottom) {
                    let from = (y - s.y0) as usize * s.nx + (xa - s.x0) as usize;
                    let to = ((y - top) * width as i64 + xa) as usize;
                    let n = (xb - xa) as usize;
                    for (o, v) in strip[to..to + n].iter_mut().zip(&v[from..from + n]) {
                        *o += scale[s.blob] * v;
                    }
                }
            }
        });
    })
}

fn blob(f: &Frame, x: f64, y: f64, radius_pc: f64, flux: f64) -> Blob {
    let (cx, cy) = f.pixel(x, y);
    Blob { cx, cy, r: (radius_pc / f.pixel_pc).max(MIN_PIXELS), cavity: 0.0, sigma: 0.0, seed: 0, scale: flux }
}

fn overlaps(f: &Frame, b: &Blob) -> bool {
    let h = b.half();
    b.cx + h > 0.0 && b.cy + h > 0.0 && b.cx - h < f.width as f64 - 1.0 && b.cy - h < f.height as f64 - 1.0
}

/// Regions in the frame, split into those with drawn internal structure and uniform shells.
fn region_blobs(m: &Model, regions: &[Region], f: &Frame) -> (Vec<Blob>, Vec<Blob>) {
    regions
        .iter()
        .map(|r| {
            let mut b = blob(f, r.x, r.y, r.radius, r.q * (1.0 - m.diffuse_fraction));
            b.cavity = r.cavity;
            b.seed = r.seed;
            if b.r >= RESOLVED_PIXELS {
                b.sigma = m.sigma_ln;
            }
            b
        })
        .filter(|b| overlaps(f, b))
        .partition(|b| b.sigma > 0.0)
}

/// Whether [`region_image`] has any work for its sampler. Uniform shells are always drawn on the CPU.
pub fn uses_sampler(m: &Model, regions: &[Region], f: &Frame) -> bool {
    !region_blobs(m, regions, f).0.is_empty()
}

/// Photon rate absorbed in H II regions, per pixel. `sampler` evaluates the resolved, turbulent regions.
pub fn region_image(m: &Model, regions: &[Region], f: &Frame, sampler: &mut dyn Sampler) -> Result<Image> {
    let (textured, shells) = region_blobs(m, regions, f);
    let mut img = Image::zeros(f.width, f.height);
    draw(&shells, &mut img, &mut Cpu, None)?;
    draw(&textured, &mut img, sampler, None)?;
    Ok(img)
}

/// Mass formed in clusters with ages in `[from, to)` Myr, per pixel, spread over associations of a given radius, and
/// the mean age of the mass inside the frame (zero without any).
pub fn cluster_image(regions: &[Region], ages: (f64, f64), radius_pc: f64, f: &Frame) -> Result<(Image, f64)> {
    let (blobs, age): (Vec<Blob>, Vec<f64>) = regions
        .iter()
        .filter(|r| r.age >= ages.0 && r.age < ages.1)
        .map(|r| (blob(f, r.x, r.y, radius_pc, r.mass), r.age))
        .filter(|(b, _)| overlaps(f, b))
        .unzip();
    let mut img = Image::zeros(f.width, f.height);
    let mut mass = vec![0.0; blobs.len()];
    draw(&blobs, &mut img, &mut Cpu, Some(&mut mass))?;
    let total: f64 = mass.iter().sum();
    let mean_age = if total > 0.0 { mass.iter().zip(&age).map(|(m, a)| m * a).sum::<f64>() / total } else { 0.0 };
    Ok((img, mean_age))
}

/// The diffuse layer that absorbs escaping photons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffuseLayer {
    /// Mean free path of ionizing photons (pc).
    pub mean_free_path: f64,
    /// Half-thickness of the absorbing layer (pc).
    pub half_thickness: f64,
}

/// Photon rate absorbed per unit projected area at offset `(u, v)` from a source of unit rate in the midplane, `v`
/// along the minor axis: `integral of exp(-s / mfp) / (4 pi mfp s^2) dl` along the sight line inside the layer.
fn diffuse_kernel(d: &DiffuseLayer, u: f64, v: f64, rho_min: f64, inclination: f64) -> f64 {
    let (si, ci) = inclination.sin_cos();
    // l = rho tan(theta) turns the integrand into exp(-rho / (mfp cos theta)) / rho.
    let rho = (u * u + v * v).sqrt().max(rho_min);
    let (lo, hi) = if ci > 1e-6 {
        (((-d.half_thickness - v * si) / ci / rho).atan(), ((d.half_thickness - v * si) / ci / rho).atan())
    } else if v.abs() < d.half_thickness {
        (-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2)
    } else {
        return 0.0;
    };
    const N: usize = 48;
    let dt = (hi - lo) / N as f64;
    let s: f64 = (0..N).map(|i| (-rho / (d.mean_free_path * (lo + (i as f64 + 0.5) * dt).cos().max(1e-9))).exp()).sum();
    s * dt / (4.0 * std::f64::consts::PI * d.mean_free_path * rho)
}

const DIFFUSE_GRID: f64 = 1024.0;

/// Photon rate absorbed in the diffuse layer, per pixel. Computed on a grid of at most about 1024 cells a side and
/// interpolated; the layer absorbs every escaping photon, so the kernel is normalized to one.
pub fn diffuse_image(m: &Model, d: &DiffuseLayer, regions: &[Region], f: &Frame) -> Result<Image> {
    let reach = 4.0 * d.mean_free_path;
    let pad = reach / f.pixel_pc;
    let (w, h) = (f.width as f64 + 2.0 * pad, f.height as f64 + 2.0 * pad);
    // Cell size in pixels.
    let cell = (w.max(h) / DIFFUSE_GRID).max(1.0);
    let (nx, ny) = ((w / cell).ceil() as usize + 1, (h / cell).ceil() as usize + 1);
    let mut src = Image::zeros(nx, ny);
    for r in regions {
        let (px, py) = f.pixel(r.x, r.y);
        let (gx, gy) = ((px + pad) / cell, (py + pad) / cell);
        let (fx, fy) = (gx.floor(), gy.floor());
        if fx < 0.0 || fy < 0.0 || fx as usize + 1 >= nx || fy as usize + 1 >= ny {
            continue;
        }
        let (tx, ty) = (gx - fx, gy - fy);
        let i = fy as usize * nx + fx as usize;
        let q = r.q * m.diffuse_fraction;
        src.data[i] += q * (1.0 - tx) * (1.0 - ty);
        src.data[i + 1] += q * tx * (1.0 - ty);
        src.data[i + nx] += q * (1.0 - tx) * ty;
        src.data[i + nx + 1] += q * tx * ty;
    }
    let cell_pc = cell * f.pixel_pc;
    let half = (reach / cell_pc).ceil() as usize;
    let side = 2 * half + 1;
    let (sp, cp) = m.position_angle.sin_cos();
    // Mean of 1/rho over the central square cell of side a is 3.5255 / a.
    let rho_min = cell_pc / 3.5255;
    let mut k = Image::zeros(side, side);
    k.data.par_chunks_mut(side).enumerate().for_each(|(j, row)| {
        for (i, o) in row.iter_mut().enumerate() {
            let (x, y) = ((i as f64 - half as f64) * cell_pc, (j as f64 - half as f64) * cell_pc);
            if x * x + y * y <= reach * reach {
                *o = diffuse_kernel(d, x * cp + y * sp, -x * sp + y * cp, rho_min, m.inclination);
            }
        }
    });
    let total: f64 = k.data.iter().sum();
    if !(total > 0.0) {
        return Err(Error::new(ErrorCode::OutOfDomain, "The diffuse layer is too thin to absorb photons at this pixel scale.").at("/diffuse"));
    }
    k.data.iter_mut().for_each(|v| *v /= total);
    let (coarse, _) = convolve(&src, &k, Boundary::Fill, Method::Fft, false)?;
    let mut img = Image::zeros(f.width, f.height);
    let per_pixel = 1.0 / (cell * cell);
    img.data.par_chunks_mut(f.width).enumerate().for_each(|(y, row)| {
        let gy = (y as f64 + pad) / cell;
        let (j, ty) = (gy.floor() as usize, gy.fract());
        for (x, o) in row.iter_mut().enumerate() {
            let gx = (x as f64 + pad) / cell;
            let (i, tx) = (gx.floor() as usize, gx.fract());
            let at = |a: usize, b: usize| coarse.data[b.min(ny - 1) * nx + a.min(nx - 1)];
            let v = (at(i, j) * (1.0 - tx) + at(i + 1, j) * tx) * (1.0 - ty) + (at(i, j + 1) * (1.0 - tx) + at(i + 1, j + 1) * tx) * ty;
            // FFT round-off can leave tiny negatives where no light reaches.
            *o = v.max(0.0) * per_pixel;
        }
    });
    Ok(img)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn model(sfr: f64) -> Model {
        Model {
            sfr,
            max_age: 10.0,
            masses: MassFunction { min: 100.0, cutoff: 2e5, slope: 2.0 },
            complexes: None,
            density: 10.0,
            density_scatter_dex: 0.3,
            ambient_dispersion_kms: 7.0,
            te: 8000.0,
            cavity: 0.5,
            sigma_ln: 0.67,
            diffuse_fraction: 0.37,
            distribution: Distribution::Disk { scale_length: 3000.0, hole: 0.0, edge: 12000.0, scale_height: 80.0, spiral: None },
            inclination: 0.4,
            position_angle: 0.7,
        }
    }

    #[test]
    fn recombination_matches_textbook_values() {
        assert!((halpha_per_photon(1e4) / 1.37e-12 - 1.0).abs() < 0.03, "{}", halpha_per_photon(1e4));
        assert!((halpha_per_photon(1e4) / hbeta_per_photon(1e4) - 2.86).abs() < 0.02);
        // Osterbrock & Ferland (2006): 3.04 at 5000 K and 2.75 at 20000 K.
        assert!((halpha_per_photon(5e3) / hbeta_per_photon(5e3) - 3.04).abs() < 0.05);
        assert!((halpha_per_photon(2e4) / hbeta_per_photon(2e4) - 2.75).abs() < 0.05);
    }

    #[test]
    fn free_bound_photons_add_up_to_case_b_recombinations() {
        // Every recombination to n >= 2 emits one free-bound photon, so the photon integral is alpha_B. The free-bound
        // formula knows nothing of the alpha_B fit; Kramers cross-sections (Gaunt factor 1) are good to several percent.
        for te in [6e3, 1e4, 1.5e4] {
            let (lo, hi) = (1e12f64.ln(), (NU_LYMAN * 3.0).ln());
            let n = 200_000;
            let d = (hi - lo) / n as f64;
            let s: f64 = (0..n).map(|i| free_bound((lo + (i as f64 + 0.5) * d).exp(), te) / H * d).sum();
            assert!((s / alpha_b(te) - 1.0).abs() < 0.12, "{te}: {}", s / alpha_b(te));
        }
        // Two photons per two-photon decay.
        let s: f64 = (0..10_000).map(|i| two_photon_profile((i as f64 + 0.5) / 1e4) / 1e4).sum();
        assert!((s / 8.2249 / 2.0 - 1.0).abs() < 0.01, "{s}");
    }

    #[test]
    fn metal_lines_follow_abundance() {
        let get = |o: f64, n: &str| lines(1e4, o).into_iter().find(|l| l.name == n).unwrap().over_hbeta;
        // Metal-poor gas is bright in [O III], metal-rich gas in [N II].
        assert!(get(8.1, "[OIII]5007") > 3.0 && get(8.8, "[OIII]5007") < 0.5);
        assert!(get(8.8, "[NII]6584") > 3.0 * get(8.1, "[NII]6584"));
        assert!((get(8.69, "[NII]6584") / get(8.69, "Halpha") - 10f64.powf(-0.489)).abs() < 1e-9);
    }

    #[test]
    fn band_average_of_a_line_is_exact() {
        // One line of luminosity L in a top hat gives <f_nu> = L lambda / (c ln(hi / lo)); half the throughput, half the light.
        let line = [Line { name: "x".into(), wavelength_angstrom: 5000.0, over_hbeta: 1.0 }];
        let b = Bandpass::TopHat { center: 5000.0, width: 1000.0 };
        let ([l, c], _) = band_per_photon(&b, &line, 1e4, 10.0, 0.0, |_| Ok(1.0)).unwrap();
        let want = hbeta_per_photon(1e4) * 5000.0 / C_ANGSTROM / (5500.0f64 / 4500.0).ln();
        assert!((l / want - 1.0).abs() < 1e-9 && c > 0.0);
        let curve = Bandpass::Curve { wavelength: vec![4500.0, 5000.0, 5500.0], throughput: vec![1.0, 0.5, 1.0] };
        let ([l2, _], _) = band_per_photon(&curve, &line, 1e4, 10.0, 0.0, |_| Ok(1.0)).unwrap();
        assert!((l2 / l - 0.5 / 0.75).abs() < 0.01, "{}", l2 / l);
        // A redshift can move the line out.
        assert_eq!(band_per_photon(&b, &line, 1e4, 10.0, 0.2, |_| Ok(1.0)).unwrap().0[0], 0.0);
    }

    #[test]
    fn zero_padding_does_not_change_a_band() {
        let all = lines(1e4, 8.69);
        let curve = |w: &[f64], t: &[f64]| Bandpass::Curve { wavelength: w.to_vec(), throughput: t.to_vec() };
        let light = |b: &Bandpass, screen: fn(f64) -> Result<f64>| band_per_photon(b, &all, 1e4, 10.0, 0.0, screen);
        let narrow = curve(&[6564.11, 6564.61, 6565.11], &[0.0, 1.0, 0.0]);
        let padded = curve(&[3282.305, 6564.11, 6564.61, 6565.11, 13129.22], &[0.0, 0.0, 1.0, 0.0, 0.0]);
        // The screen is undefined in the padding, where the band transmits nothing.
        let screen = |w: f64| if (6500.0..6600.0).contains(&w) { Ok(0.5) } else { Err(Error::domain("/x", "outside")) };
        let (a, b) = (light(&narrow, screen).unwrap(), light(&padded, screen).unwrap());
        assert_eq!(a, b);
        // A triangle of half-width h holds T dlnλ = h / λ.
        let want = 0.5 * halpha_per_photon(1e4) * HALPHA / C_ANGSTROM / (0.5 / HALPHA);
        assert!((a.0[0] / want - 1.0).abs() < 1e-6 && a.0[1] > 0.0, "{:?}", a.0);
        for t in [[0.0; 3], [0.0, f64::INFINITY, 0.0], [0.0, 1e-320, 0.0]] {
            assert_eq!(light(&curve(&[6564.11, 6564.61, 6565.11], &t), |_| Ok(1.0)).unwrap_err().code, ErrorCode::InvalidParameter);
        }
    }

    #[test]
    fn lines_and_continuum_redshift_together() {
        let all = lines(8e3, 8.69);
        let at = |z: f64| {
            let w: Vec<f64> = [5500.0, 5700.0, 6800.0, 7000.0].iter().map(|w| w * (1.0 + z)).collect();
            band_per_photon(&Bandpass::Curve { wavelength: w, throughput: vec![0.0, 1.0, 0.8, 0.0] }, &all, 8e3, 10.0, z, |_| Ok(1.0)).unwrap().0
        };
        let rest = at(0.0);
        for z in [0.01, 0.5] {
            let [l, c] = at(z);
            assert!((l / rest[0] / (1.0 + z) - 1.0).abs() < 1e-9 && (c / rest[1] / (1.0 + z) - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn cluster_sampling_is_bounded() {
        let mut m = model(3.0);
        let n = sample_regions(&m, Seed(3)).unwrap().len();
        assert_eq!(sample_up_to(&m, Seed(3), n).unwrap().len(), n);
        assert_eq!(sample_up_to(&m, Seed(3), n - 1).unwrap_err().code, ErrorCode::ResourceLimit);
        // Neither a vanishing minimum mass nor an overflowing table may slip past the count.
        for (min, cutoff, slope) in [(1e-110, 2e5, 4.0), (1e-300, 1e300, 2.0), (1.0, 1e308, 1.0)] {
            m.masses = MassFunction { min, cutoff, slope };
            let e = expected_clusters(&m).unwrap_err();
            assert_eq!(e.path.as_deref(), Some("/clusters/min_msun"), "{min}: {}", e.message);
        }
    }

    fn region(x: f64, radius: f64, mass: f64, age: f64) -> Region {
        Region { x, y: 0.0, mass, age, q: 1.0, radius, cavity: 0.0, seed: 1 }
    }

    #[test]
    fn region_without_turbulence_is_the_analytic_shell() {
        let mut m = model(1.0);
        m.sigma_ln = 0.0;
        let f = Frame { width: 141, height: 141, pixel_pc: 1.0, center: (70.0, 70.0) };
        for cavity in [0.0, 0.5] {
            let r = [Region { cavity, ..region(0.0, 60.0, 1.0, 1.0) }];
            assert!(!uses_sampler(&m, &r, &f));
            let img = region_image(&m, &r, &f, &mut Cpu).unwrap();
            assert!((img.sum() / 0.63 - 1.0).abs() < 1e-9);
            // Column through a unit-density shell of unit total emission.
            let volume = 4.0 / 3.0 * std::f64::consts::PI * 60f64.powi(3) * (1.0 - cavity * cavity * cavity);
            for x in [0usize, 12, 24, 36, 48, 57] {
                let chord = |r: f64| 2.0 * (r * r - (x * x) as f64).max(0.0).sqrt();
                let want = 0.63 * (chord(60.0) - chord(60.0 * cavity)) / volume;
                let got = img.data[70 * 141 + 70 + x];
                assert!((got / want - 1.0).abs() < 2e-3, "{cavity} at {x}: {}", got / want);
            }
        }
        m.sigma_ln = 0.5;
        assert!(uses_sampler(&m, &[region(0.0, 60.0, 1.0, 1.0)], &f));
        assert!(!uses_sampler(&m, &[region(0.0, 1.0, 1.0, 1.0)], &f));
    }

    #[test]
    fn cluster_age_counts_only_mass_inside_the_frame() {
        let f = Frame { width: 40, height: 40, pixel_pc: 1.0, center: (20.0, 20.0) };
        // The older cluster is far outside, then just outside: its bounding box touches the frame but no light falls in.
        for x in [500.0, 30.0] {
            let (img, age) = cluster_image(&[region(0.0, 0.0, 1e3, 1.0), region(x, 0.0, 1e5, 9.0)], (0.0, 10.0), 10.0, &f).unwrap();
            assert_eq!(age, 1.0, "{x}");
            assert!((img.sum() / 1e3 - 1.0).abs() < 1e-9);
        }
        // Centred on the last column, slightly more than half of it is inside.
        let (img, age) = cluster_image(&[region(0.0, 0.0, 1e3, 1.0), region(19.0, 0.0, 1e3, 9.0)], (0.0, 10.0), 10.0, &f).unwrap();
        let inside = img.sum() - 1e3;
        assert!((500.0..600.0).contains(&inside));
        assert!((age - (1e3 + 9.0 * inside) / (1e3 + inside)).abs() < 1e-9, "{age}");
    }

    #[test]
    fn steady_star_formation_recovers_the_halpha_calibration() {
        let n = 200_000;
        let d = 100.0 / n as f64;
        let s: f64 = (0..n).map(|i| ionizing_rate_per_msun((i as f64 + 0.5) * d) * d * 1e6).sum();
        assert!((s / photons_per_sfr() - 1.0).abs() < 1e-3);
        // A sampled galaxy scatters around it through its few most massive clusters.
        let r = sample_regions(&model(20.0), Seed(3)).unwrap();
        let q: f64 = r.iter().map(|r| r.q).sum();
        assert!((q / (20.0 * photons_per_sfr()) - 1.0).abs() < 0.1, "{}", q / (20.0 * photons_per_sfr()));
        let mass: f64 = r.iter().map(|r| r.mass).sum();
        assert!((mass / 2e8 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn regions_expand_from_the_stromgren_sphere_and_stall() {
        // Q = 1e49 in 100 cm^-3 gas at 1e4 K: 3.15 pc.
        let rs = stromgren_radius(1e49, 100.0, 1e4);
        assert!((rs - 3.15).abs() < 0.05, "{rs}");
        assert_eq!(expanded_radius(rs, 0.0, 1e4, 7.0), rs);
        assert!(expanded_radius(rs, 1.0, 1e4, 7.0) > 1.5 * rs);
        assert_eq!(expanded_radius(rs, 100.0, 1e4, 7.0), rs * (sound_speed(1e4) / 7.0).powf(4.0 / 3.0));
    }

    /// Maximum-likelihood slope of `dN/dL ~ L^-a` between `lo` and `hi`.
    fn power_law_slope(l: &[f64], lo: f64, hi: f64) -> f64 {
        let v: Vec<f64> = l.iter().filter(|l| (lo..hi).contains(*l)).map(|l| (l / lo).ln()).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let b = (hi / lo).ln();
        let expected = |a: f64| 1.0 / (a - 1.0) - b / (((a - 1.0) * b).exp() - 1.0);
        let (mut x, mut y) = (1.001, 5.0);
        for _ in 0..60 {
            let mid = 0.5 * (x + y);
            if expected(mid) > mean { x = mid } else { y = mid }
        }
        x
    }

    #[test]
    fn luminosity_function_breaks_where_the_smallest_clusters_fade() {
        // Above the luminosity of the smallest new cluster the slope is that of the cluster masses; below it only
        // fading clusters contribute, which gives 1 + 1/5. Lee et al. (2011) measure 2.25 and 1.42 in M51, with a
        // break at 10^37.1 erg/s that they attribute to ~1000 Msun clusters.
        // Clusters are followed long enough that even massive ones fade through the fitted range.
        let mut m = model(3.0);
        m.max_age = 40.0;
        let unit = 0.63 * halpha_per_photon(m.te);
        let l: Vec<f64> = sample_regions(&m, Seed(5)).unwrap().iter().map(|r| r.q * unit).collect();
        let knee = m.masses.min * ionizing_rate_per_msun(0.0) * unit;
        let (faint, bright) = (power_law_slope(&l, 0.02 * knee, 0.8 * knee), power_law_slope(&l, 1.5 * knee, 100.0 * knee));
        assert!((faint - 1.2).abs() < 0.05, "{faint}");
        assert!((bright - 2.0).abs() < 0.08, "{bright}");
        // 500 Msun puts the break where it is observed.
        assert!(((5.0 * knee).log10() - 37.1).abs() < 0.1, "{}", (5.0 * knee).log10());
    }

    #[test]
    fn complexes_group_clusters_and_keep_ages_uniform() {
        let mut m = model(3.0);
        m.max_age = 30.0;
        m.inclination = 0.0;
        if let Distribution::Disk { scale_height, .. } = &mut m.distribution {
            *scale_height = 0.0;
        }
        // Median distance to the next cluster drawn, and the mass-weighted age distribution.
        let step = |r: &[Region]| {
            let mut d: Vec<f64> = r.windows(2).map(|w| (w[0].x - w[1].x).hypot(w[0].y - w[1].y)).collect();
            d.sort_by(f64::total_cmp);
            d[d.len() / 2]
        };
        assert!(step(&sample_regions(&m, Seed(4)).unwrap()) > 2000.0);
        m.complexes = Some(Complexes { mass: (1e5, 1e5), radius: 140.0 });
        let r = sample_regions(&m, Seed(4)).unwrap();
        // Separation of two points of a 2-D Gaussian: median sigma * sqrt(4 ln 2).
        let want = 140.0 / 2.45 * (4.0 * 2f64.ln()).sqrt();
        assert!((step(&r) / want - 1.0).abs() < 0.05, "{} vs {want}", step(&r));
        for k in 0..3 {
            let n = r.iter().filter(|r| r.age >= 10.0 * k as f64 && r.age < 10.0 * (k + 1) as f64).count() as f64 / r.len() as f64;
            assert!((n - 1.0 / 3.0).abs() < 0.06, "{k}: {n}");
        }
    }

    #[test]
    fn noise_has_unit_variance() {
        let mut s = Seed(1).stream("t", &[]);
        let v: Vec<f64> = (0..200_000).map(|_| noise(50.0 * s.uniform(), 50.0 * s.uniform(), 50.0 * s.uniform(), 9)).collect();
        let var = v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
        assert!((var - 1.0).abs() < 0.03, "{var}");
    }

    #[test]
    fn images_conserve_photons_at_any_scale() {
        let m = model(0.3);
        let r = sample_regions(&m, Seed(7)).unwrap();
        let q: f64 = r.iter().map(|r| r.q).sum();
        let layer = DiffuseLayer { mean_free_path: 1900.0, half_thickness: 1000.0 };
        for pixel_pc in [30.0, 100.0] {
            let n = (70_000.0 / pixel_pc) as usize;
            let c = (n as f64 - 1.0) / 2.0;
            let f = Frame { width: n, height: n, pixel_pc, center: (c, c) };
            let near: f64 = region_image(&m, &r, &f, &mut Cpu).unwrap().data.iter().sum();
            assert!((near / (0.63 * q) - 1.0).abs() < 1e-6, "{pixel_pc}: {}", near / (0.63 * q));
            let far: f64 = diffuse_image(&m, &layer, &r, &f).unwrap().data.iter().sum();
            assert!((far / (0.37 * q) - 1.0).abs() < 0.01, "{pixel_pc}: {}", far / (0.37 * q));
            let mass: f64 = cluster_image(&r, (0.0, 1e9), 10.0, &f).unwrap().0.data.iter().sum();
            assert!((mass / r.iter().map(|r| r.mass).sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn regions_follow_the_spiral_arms() {
        let mut m = model(3.0);
        let arms = SpiralArms::new(2.0, 20.0, 3000.0, 0.0, 0.2, 1.0, 0.0);
        m.distribution = Distribution::Disk { scale_length: 3000.0, hole: 0.0, edge: 12000.0, scale_height: 0.0, spiral: Some(arms) };
        let (s, c) = m.position_angle.sin_cos();
        let r = sample_regions(&m, Seed(2)).unwrap();
        let on = r
            .iter()
            .filter(|r| {
                let (u, v) = (r.x * c + r.y * s, (-r.x * s + r.y * c) / m.inclination.cos());
                arms.factor(v.atan2(u), u.hypot(v)) > 1.0
            })
            .count() as f64;
        assert!(on / r.len() as f64 > 0.8, "{}", on / r.len() as f64);
    }

    #[test]
    fn edge_on_diffuse_layer_is_as_thick_as_asked() {
        let d = DiffuseLayer { mean_free_path: 1900.0, half_thickness: 500.0 };
        let i = std::f64::consts::FRAC_PI_2;
        assert!(diffuse_kernel(&d, 100.0, 499.0, 1.0, i) > 0.0);
        assert_eq!(diffuse_kernel(&d, 100.0, 501.0, 1.0, i), 0.0);
        // Face-on the kernel is round.
        assert!((diffuse_kernel(&d, 300.0, 0.0, 1.0, 0.0) - diffuse_kernel(&d, 0.0, 300.0, 1.0, 0.0)).abs() < 1e-20);
    }
}
