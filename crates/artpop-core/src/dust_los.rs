//! Line-of-sight dust build: integrate 3-D stellar and dust models through every sky pixel and record, per
//! stellar component, how its light is distributed over extinction levels (a [`DustMap`]).
//!
//! The galaxy frame is `(X, Y, Z)` with `Z` along the rotation axis. A sky offset `(x, y)` (arcsec, after
//! rotating by the position angle) maps onto the line of sight at depth `d` (positive towards the observer):
//! `X = x`, `Y = y cos i - d sin i`, `Z = y sin i + d cos i`. Dust is absorption-only; the column in front of
//! each point dims the light emitted there. The model and its sources are described in docs/DUST_MODEL.md.
//!
//! * Stellar components: a 3-D Sérsic spheroid (Prugniel-Simien deprojection, intrinsic axis ratio `q`) and an
//!   exponential disk with an optional central hole and outer edge (sech² vertical profile).
//! * Dust components: rings (two-sided Gaussian in radius) and exponential disks, sech² or Gaussian vertical
//!   profiles, normalized so `amplitude` is the face-on `A_V` at the profile peak. Rings may be warped.
//! * Turbulence: one log-normal field multiplies turbulent dust (mean exactly 1, so masses are kept). It is a
//!   sum of gradient-noise octaves on a power-law spectrum, stretched along the azimuthal field and wound by
//!   differential rotation; see [`Turbulence`].
//!
//! This f64 path is the canonical result. The optional `gpu` feature evaluates the same model in f32
//! (see `dust_los_gpu`), and both share [`assemble`].

use crate::dust::{DustMap, QUANTA};
use crate::error::{Error, Result};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Vertical {
    /// `sech²(z/h) / (2h)`.
    Sech2,
    /// Gaussian with standard deviation `h`.
    Gaussian,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StarComponent {
    /// Prugniel-Simien (1997) 3-D Sérsic: `s^-p exp(-b s^(1/n))`, `s = sqrt(X² + Y² + (Z/q)²) / re`, with
    /// `p = 1 - 0.6097/n + 0.05463/n²` (Lima Neto, Gerbal & Márquez 1999).
    Sersic { re: f64, n: f64, q: f64 },
    /// `exp(-R/l) (1 - exp(-(R/hole)³)) / (1 + exp((R - edge)/edge_width)) sech²(Z/h)`.
    Disk { scale_length: f64, scale_height: f64, hole: f64, edge: f64, edge_width: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum DustShape {
    /// `exp(-(R - r0)² / 2s²)` with `s = s_in` inside `r0` and `s_out` outside.
    Ring { r0: f64, s_in: f64, s_out: f64 },
    /// `exp(-R/l) (1 - exp(-(R/hole)³))`, cut at `edge`.
    Exponential { scale_length: f64, hole: f64, edge: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct DustComponent {
    /// Face-on `A_V` at the peak of `shape`.
    pub amplitude: f64,
    pub shape: DustShape,
    pub scale_height: f64,
    pub vertical: Vertical,
    /// Rms height of the warp (arcsec), 0 for a flat layer.
    pub warp: f64,
    pub turbulent: bool,
    /// Optional spiral-arm modulation of the layer (mass-conserving).
    pub spiral: Option<SpiralArms>,
}

/// Logarithmic spiral arms imposed on a dust layer.
///
/// The arm phase is that of the `spiral` spatial model, `psi = arms * (phi - phase - winding * ln(1 + 4 R / scale))`
/// in the disk plane, so a dust layer with the same scale, arm count, pitch and position angle as a stellar spiral
/// puts its arms on the stellar arms (`phase = 0`); a positive `phase` moves them to the inner (concave) edge.
/// Across the arms the density follows a von Mises profile `exp(kappa (cos psi - 1))`, normalized so that the
/// azimuthal mean of the modulation is exactly 1 at every radius: arms redistribute dust without changing its mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpiralArms {
    pub arms: f64,
    /// `cot(pitch)`.
    pub winding: f64,
    /// Radial scale of the log term (arcsec).
    pub scale: f64,
    /// Azimuthal offset from the stellar arm crest (radians).
    pub phase: f64,
    /// Von Mises concentration across the arm.
    pub kappa: f64,
    /// `1 / (e^-kappa I0(kappa))`: makes the azimuthal mean of the profile 1.
    pub inv_mean: f64,
    /// Arm contrast in `[0, 1]` (0: no arms, 1: no dust between arms).
    pub contrast: f64,
    /// Radius (arcsec) inside which the contrast fades to zero, 0 to disable.
    pub start: f64,
}

/// `e^-x I0(x)` for `x >= 0`: power series below 30, asymptotic expansion above (relative error < 1e-9).
pub fn bessel_i0e(x: f64) -> f64 {
    if x < 30.0 {
        let (q, mut term, mut sum) = (0.25 * x * x, 1.0, 1.0);
        for k in 1..200 {
            term *= q / (k * k) as f64;
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        sum * (-x).exp()
    } else {
        let t = 1.0 / (8.0 * x);
        (1.0 + t * (1.0 + t * (4.5 + t * (37.5 + t * (459.375 + t * 7441.875))))) / (std::f64::consts::TAU * x).sqrt()
    }
}

impl SpiralArms {
    /// `width_fraction` is the arm's full width at half maximum as a fraction of the arm spacing.
    pub fn new(arms: f64, pitch_deg: f64, scale: f64, phase: f64, width_fraction: f64, contrast: f64, start: f64) -> Self {
        let kappa = std::f64::consts::LN_2 / (1.0 - (std::f64::consts::PI * width_fraction).cos());
        SpiralArms { arms, winding: 1.0 / pitch_deg.to_radians().tan(), scale, phase, kappa, inv_mean: 1.0 / bessel_i0e(kappa), contrast, start }
    }

    /// Density factor at disk-plane azimuth `phi` and radius `r` (arcsec).
    pub fn factor(&self, phi: f64, r: f64) -> f64 {
        let psi = self.arms * (phi - self.phase - self.winding * (1.0 + 4.0 * r / self.scale).ln());
        let c = if self.start > 0.0 { self.contrast * (1.0 - (-(r / self.start).powi(2)).exp()) } else { self.contrast };
        1.0 - c + c * (self.kappa * (psi.cos() - 1.0)).exp() * self.inv_mean
    }
}

/// One octave of gradient noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Octave {
    pub inv_lambda: f64,
    pub elongation: f64,
    pub amplitude: f64,
    pub offset_r: f64,
    pub offset_z: f64,
}

/// Log-normal turbulent density `exp(scale G - shift)`, with
/// `G = sum_k a_k perlin(phi0 / 2pi, R / lam_k, z / lam_k)` and `phi0 = phi - (Omega(R) - Omega(r_ref)) t`.
#[derive(Debug, Clone, PartialEq)]
pub struct Turbulence {
    pub octaves: Vec<Octave>,
    pub scale: f64,
    pub shift: f64,
    /// Flat rotation speed (arcsec per Myr), solid-body core radius (arcsec), wind-up time (Myr).
    pub speed: f64,
    pub core: f64,
    pub shear_time: f64,
    pub r_ref: f64,
}

/// Smooth height warp shared by warped rings: `warp_k * norm * G_w(phi, R)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Warp {
    pub octaves: Vec<Octave>,
    pub norm: f64,
}

/// A depth interval `(near, far)` along the line of sight.
pub type Span = (f64, f64);

#[derive(Debug, Clone, PartialEq)]
pub struct LosModel {
    pub width: usize,
    pub height: usize,
    pub pixel_scale: f64,
    /// Galaxy centre in pixel coordinates (pixel centres at integers).
    pub center: (f64, f64),
    pub inclination: f64,
    /// Major axis counterclockwise from +x, radians.
    pub position_angle: f64,
    pub stars: Vec<StarComponent>,
    pub dust: Vec<DustComponent>,
    pub turbulence: Option<Turbulence>,
    pub warp: Option<Warp>,
    pub levels: Vec<f64>,
    /// Integration step along the line of sight inside the thin layers (arcsec).
    pub step: f64,
    pub max_steps: usize,
}

/// Per-row raw result: light per (component, pixel, level), line-of-sight light per (component, pixel) and the
/// total `A_V` through the galaxy per pixel.
#[derive(Debug, Clone, Default)]
pub struct RowRaw {
    pub levels: Vec<f64>,
    pub light: Vec<f64>,
    pub av: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct LosOutput {
    /// One dust map per stellar component.
    pub maps: Vec<DustMap>,
    /// Projected intrinsic light per stellar component (`width * height`, row-major, arbitrary units).
    pub light: Vec<Vec<f64>>,
    /// Total `A_V` through the galaxy per pixel.
    pub av_total: Vec<f64>,
    pub rows: (usize, usize),
}

const TAU: f64 = std::f64::consts::TAU;

// ------------------------------------------------------------------ noise (mirrored in the WGSL kernel)

#[inline]
pub fn hash(ix: i32, iy: i32, iz: i32, o: u32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(73856093) ^ (iy as u32).wrapping_mul(19349663) ^ (iz as u32).wrapping_mul(83492791) ^ o.wrapping_mul(2654435761);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846ca68b);
    h ^ (h >> 16)
}

#[inline]
pub(crate) fn grad(h: u32, x: f64, y: f64, z: f64) -> f64 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
}

#[inline]
pub(crate) fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Gradient noise periodic in `c` (cycles) with a per-radial-row number of cells, so cells keep one physical
/// size at every radius and the field stays continuous around the circle.
pub fn perlin(c: f64, y: f64, z: f64, off: f64, elong: f64, o: u32) -> f64 {
    let (fy, fz) = (y.floor(), z.floor());
    let (yf, zf) = (y - fy, z - fz);
    let (iy, iz) = (fy as i32, fz as i32);
    let (v, w) = (fade(yf), fade(zf));
    let mut r = [[0.0; 2]; 2];
    for (dy, row) in r.iter_mut().enumerate() {
        let per = ((TAU * ((iy + dy as i32) as f64 - off) / elong).round_ties_even() as i32).max(3);
        let x = c * per as f64;
        let fx = x.floor();
        let xf = x - fx;
        let ix0 = (fx as i32).rem_euclid(per);
        let ix1 = (ix0 + 1) % per;
        let u = fade(xf);
        for (dz, cell) in row.iter_mut().enumerate() {
            let (gy, gz) = (iy + dy as i32, iz + dz as i32);
            let a = grad(hash(ix0, gy, gz, o), xf, yf - dy as f64, zf - dz as f64);
            let b = grad(hash(ix1, gy, gz, o), xf - 1.0, yf - dy as f64, zf - dz as f64);
            *cell = a + u * (b - a);
        }
    }
    let z0 = r[0][0] + v * (r[1][0] - r[0][0]);
    let z1 = r[0][1] + v * (r[1][1] - r[0][1]);
    z0 + w * (z1 - z0)
}

/// Un-normalized field `G` at `(phi, R, z)`.
pub fn noise_field(phi: f64, r: f64, z: f64, octaves: &[Octave]) -> f64 {
    let c = phi / TAU;
    octaves
        .iter()
        .enumerate()
        .map(|(k, o)| o.amplitude * perlin(c, r * o.inv_lambda + o.offset_r, z * o.inv_lambda + o.offset_z, o.offset_r, o.elongation, k as u32 + 1))
        .sum()
}

/// Deterministic uniform deviates for octave offsets and normalization samples.
struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Octaves from `outer` down to `inner`, halving the scale, with amplitudes `(lam/outer)^((beta-3)/2)` for a 3-D
/// power spectrum `k^-beta`.
pub fn octaves(outer: f64, inner: f64, beta: f64, elongation: f64, seed: u64) -> Vec<Octave> {
    let mut rng = SplitMix(seed);
    let mut out = Vec::new();
    let mut lam = outer;
    while lam >= inner * 0.999 && out.len() < 16 {
        out.push(Octave {
            inv_lambda: 1.0 / lam,
            elongation,
            amplitude: (lam / outer).powf((beta - 3.0) / 2.0),
            offset_r: 1000.0 * rng.next(),
            offset_z: 1000.0 * rng.next(),
        });
        lam /= 2.0;
    }
    out
}

/// Sample `G` over an annulus around `r_ref` (`|z| < zmax`) and return `(std, ln mean exp(s G))` for the
/// requested log-width `sigma` as `(scale, shift)`. Summed gradient noise is not exactly Gaussian, so the
/// analytic shift `sigma²/2` would not conserve mass.
pub fn normalization(octaves: &[Octave], sigma: f64, r_ref: f64, zmax: f64, seed: u64) -> (f64, f64) {
    const N: usize = 200_000;
    let mut rng = SplitMix(seed ^ 0x5eed);
    let pts: Vec<(f64, f64, f64)> = (0..N).map(|_| (TAU * rng.next(), r_ref * (0.5 + 0.7 * rng.next()), zmax * (2.0 * rng.next() - 1.0))).collect();
    let g: Vec<f64> = pts.par_iter().map(|&(p, r, z)| noise_field(p, r, z, octaves)).collect();
    let mean = g.iter().sum::<f64>() / N as f64;
    let var = g.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / N as f64;
    let scale = if var > 0.0 { sigma / var.sqrt() } else { 0.0 };
    let shift = (g.iter().map(|v| (scale * v).exp()).sum::<f64>() / N as f64).ln();
    (scale, shift)
}

// ------------------------------------------------------------------ densities

#[inline]
fn sech2(x: f64) -> f64 {
    let c = x.abs().min(40.0).cosh();
    1.0 / (c * c)
}

#[inline]
fn vertical(v: Vertical, z: f64, h: f64) -> f64 {
    match v {
        Vertical::Sech2 => sech2(z / h) / (2.0 * h),
        Vertical::Gaussian => (-0.5 * (z / h).powi(2)).exp() / (2.5066282746310002 * h),
    }
}

pub fn dust_radial(s: &DustShape, r: f64) -> f64 {
    match *s {
        DustShape::Ring { r0, s_in, s_out } => {
            let w = if r < r0 { s_in } else { s_out };
            (-0.5 * ((r - r0) / w).powi(2)).exp()
        }
        DustShape::Exponential { scale_length, hole, edge } => {
            if r > edge {
                return 0.0;
            }
            let h = if hole > 0.0 { 1.0 - (-(r / hole).powi(3)).exp() } else { 1.0 };
            (-r / scale_length).exp() * h
        }
    }
}

fn disk_surface(scale_length: f64, hole: f64, edge: f64, edge_width: f64, r: f64) -> f64 {
    let h = if hole > 0.0 { 1.0 - (-(r / hole).powi(3)).exp() } else { 1.0 };
    let e = if edge.is_finite() { 1.0 / (1.0 + ((r - edge) / edge_width).min(700.0).exp()) } else { 1.0 };
    (-r / scale_length).exp() * h * e
}

/// Precomputed per-component constants.
#[derive(Debug, Clone)]
struct Prepared {
    sersic: Vec<(f64, f64, f64, f64, f64)>, // (re, inv_n, q, p, b) per component (unused for disks)
    r_floor: f64,
}

fn prepare(m: &LosModel) -> Result<Prepared> {
    let mut sersic = Vec::new();
    for s in &m.stars {
        sersic.push(match *s {
            StarComponent::Sersic { re, n, q } => (re, 1.0 / n, q, 1.0 - 0.6097 / n + 0.05463 / (n * n), crate::special::sersic_bn(n)?),
            StarComponent::Disk { .. } => (0.0, 0.0, 0.0, 0.0, 0.0),
        });
    }
    Ok(Prepared { sersic, r_floor: 0.25 * m.pixel_scale })
}

fn star_density(m: &LosModel, pp: &Prepared, k: usize, x: f64, y: f64, z: f64) -> f64 {
    match m.stars[k] {
        StarComponent::Sersic { .. } => {
            let (re, inv_n, q, p, b) = pp.sersic[k];
            let r = (x * x + y * y + (z / q).powi(2)).sqrt().max(pp.r_floor);
            let s = r / re;
            s.powf(-p) * (-b * s.powf(inv_n)).exp()
        }
        StarComponent::Disk { scale_length, scale_height, hole, edge, edge_width } => {
            disk_surface(scale_length, hole, edge, edge_width, (x * x + y * y).sqrt()) * sech2(z / scale_height)
        }
    }
}

impl LosModel {
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 || !(self.pixel_scale > 0.0) {
            return Err(Error::invalid("/geometry", "Frame must be non-empty with a positive pixel scale."));
        }
        if !(0.0..=std::f64::consts::FRAC_PI_2).contains(&self.inclination) {
            return Err(Error::invalid("/inclination", "Inclination must be between 0 and 90 degrees."));
        }
        if self.stars.is_empty() || self.stars.len() > 4 {
            return Err(Error::invalid("/stars", "Give between 1 and 4 stellar components."));
        }
        if self.dust.is_empty() || self.dust.len() > 8 {
            return Err(Error::invalid("/dust", "Give between 1 and 8 dust components."));
        }
        if !(self.step > 0.0) || self.max_steps == 0 {
            return Err(Error::invalid("/step", "The integration step must be positive."));
        }
        DustMap::from_parts(1, 1, self.levels.clone(), 0, 0, vec![])?;
        Ok(())
    }

    /// Rotated sky offset (arcsec) of a pixel centre.
    #[inline]
    pub fn sky(&self, ix: usize, iy: usize) -> (f64, f64) {
        let xs = (ix as f64 - self.center.0) * self.pixel_scale;
        let ys = (iy as f64 - self.center.1) * self.pixel_scale;
        let (s, c) = self.position_angle.sin_cos();
        (xs * c + ys * s, -xs * s + ys * c)
    }

    pub(crate) fn star_support(&self, k: usize) -> Option<(f64, f64)> {
        match self.stars[k] {
            StarComponent::Sersic { .. } => None,
            StarComponent::Disk { scale_length, scale_height, edge, edge_width, .. } => {
                let rmax = if edge.is_finite() { edge + 12.0 * edge_width } else { 14.0 * scale_length };
                Some((rmax, 12.0 * scale_height))
            }
        }
    }

    pub(crate) fn dust_support(&self, d: &DustComponent) -> (f64, f64) {
        let rmax = match d.shape {
            DustShape::Ring { r0, s_out, .. } => r0 + 6.0 * s_out,
            DustShape::Exponential { scale_length, edge, .. } => edge.min(16.0 * scale_length),
        };
        let z = match d.vertical {
            Vertical::Sech2 => 12.0 * d.scale_height,
            Vertical::Gaussian => 7.0 * d.scale_height,
        };
        (rmax, z + 4.0 * d.warp)
    }

    /// Depth interval `[lo, hi]` where a cylinder `R < rmax, |Z| < zmax` meets the sight line.
    fn interval(&self, x: f64, y: f64, rmax: f64, zmax: f64) -> Option<(f64, f64)> {
        let (si, ci) = self.inclination.sin_cos();
        if x.abs() >= rmax {
            return None;
        }
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        if ci > 1e-9 {
            lo = lo.max((-zmax - y * si) / ci);
            hi = hi.min((zmax - y * si) / ci);
        } else if (y * si).abs() >= zmax {
            return None;
        }
        let a = (rmax * rmax - x * x).sqrt();
        if si > 1e-9 {
            lo = lo.max((y * ci - a) / si);
            hi = hi.min((y * ci + a) / si);
        } else if (y * ci).abs() >= a {
            return None;
        }
        (hi > lo).then_some((lo, hi))
    }

    fn union(&self, x: f64, y: f64, sup: impl Iterator<Item = (f64, f64)>) -> Option<(f64, f64)> {
        sup.filter_map(|(r, z)| self.interval(x, y, r, z)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
    }

    /// Depth intervals of all dust, and of dust plus thin stellar disks.
    pub fn intervals(&self, x: f64, y: f64) -> (Option<Span>, Option<Span>) {
        let dust = self.union(x, y, self.dust.iter().map(|d| self.dust_support(d)));
        let thin = self.union(x, y, self.dust.iter().map(|d| self.dust_support(d)).chain((0..self.stars.len()).filter_map(|k| self.star_support(k))));
        (dust, thin)
    }

    fn sersic_far(&self) -> f64 {
        self.stars.iter().filter_map(|s| if let StarComponent::Sersic { re, .. } = s { Some(*re) } else { None }).fold(0.0, f64::max) * 40.0
    }
}

/// Dust density (`A_V` per arcsec) at a galaxy-frame point.
pub fn dust_density(m: &LosModel, x: f64, y: f64, z: f64) -> f64 {
    let r = (x * x + y * y).sqrt();
    let need_phi = m.warp.is_some() && m.dust.iter().any(|d| d.warp > 0.0);
    let phi = if need_phi || m.turbulence.is_some() || m.dust.iter().any(|d| d.spiral.is_some()) { y.atan2(x) } else { 0.0 };
    let gw = match (&m.warp, need_phi) {
        (Some(w), true) => w.norm * noise_field(phi, r, 0.0, &w.octaves),
        _ => 0.0,
    };
    let (mut smooth, mut turb) = (0.0, 0.0);
    for d in &m.dust {
        let rad = dust_radial(&d.shape, r);
        if rad < 1e-12 {
            continue;
        }
        let mut v = d.amplitude * rad * vertical(d.vertical, z - d.warp * gw, d.scale_height);
        if let Some(s) = &d.spiral {
            v *= s.factor(phi, r);
        }
        if d.turbulent { turb += v } else { smooth += v }
    }
    if turb > 1e-9
        && let Some(t) = &m.turbulence
    {
        let om = |rr: f64| t.speed / (rr * rr + t.core * t.core).sqrt();
        let phi0 = phi - (om(r) - om(t.r_ref)) * t.shear_time;
        turb *= (t.scale * noise_field(phi0, r, z, &t.octaves) - t.shift).exp();
    }
    smooth + turb
}

/// Integrate one pixel. `levels_out[k * nl + l]` gets component `k`'s light behind level `l` (unnormalized),
/// `light_out[k]` its line-of-sight light (thin components only) and the return value is the total `A_V`.
fn integrate_pixel(m: &LosModel, pp: &Prepared, ix: usize, iy: usize, levels_out: &mut [f64], light_out: &mut [f64]) -> f64 {
    let (x, y) = m.sky(ix, iy);
    let (dust_iv, thin_iv) = m.intervals(x, y);
    let nl = m.levels.len();
    let ns = m.stars.len();
    let (si, ci) = m.inclination.sin_cos();
    let Some((lo, hi)) = thin_iv else {
        return 0.0;
    };
    let has_dust = dust_iv.is_some();
    let n = (((hi - lo) / m.step).ceil() as usize).clamp(1, m.max_steps);
    let ds = (hi - lo) / n as f64;
    let top = *m.levels.last().unwrap();
    let deposit = |k: usize, l: f64, av: f64, out: &mut [f64]| {
        if l <= 0.0 {
            return;
        }
        let a = av.min(top);
        let mut j = m.levels.partition_point(|v| *v <= a).saturating_sub(1).min(nl - 2);
        if a < m.levels[0] {
            j = 0;
        }
        let t = ((a - m.levels[j]) / (m.levels[j + 1] - m.levels[j])).clamp(0.0, 1.0);
        out[k * nl + j] += l * (1.0 - t);
        out[k * nl + j + 1] += l * t;
    };
    let far = m.sersic_far();
    // Spheroid light in front of the thin layers (A_V = 0) and behind them (full column), geometric steps.
    let outer = |from: f64, sign: f64, f: &mut dyn FnMut(f64, f64)| {
        let (mut d, mut s) = (from, ds);
        let end = from + sign * far;
        while sign * (end - d) > 0.0 {
            let step = s.min(sign * (end - d));
            f(d + sign * 0.5 * step, step);
            d += sign * step;
            s = (s * 1.08).min(far / 40.0);
        }
    };
    let sersic_idx: Vec<usize> = (0..ns).filter(|&k| matches!(m.stars[k], StarComponent::Sersic { .. })).collect();
    if has_dust && !sersic_idx.is_empty() {
        outer(hi, 1.0, &mut |d, step| {
            let (yy, zz) = (y * ci - d * si, y * si + d * ci);
            for &k in &sersic_idx {
                deposit(k, star_density(m, pp, k, x, yy, zz) * step, 0.0, levels_out);
            }
        });
    }
    let mut av = 0.0;
    for i in 0..n {
        let d = hi - (i as f64 + 0.5) * ds;
        let (yy, zz) = (y * ci - d * si, y * si + d * ci);
        let dav = if has_dust { dust_density(m, x, yy, zz) * ds } else { 0.0 };
        let mid = av + 0.5 * dav;
        for (k, (star, lo_k)) in m.stars.iter().zip(light_out.iter_mut()).enumerate() {
            let l = star_density(m, pp, k, x, yy, zz) * ds;
            if !matches!(star, StarComponent::Sersic { .. }) {
                *lo_k += l;
            }
            if has_dust {
                deposit(k, l, mid, levels_out);
            }
        }
        av += dav;
    }
    if has_dust && !sersic_idx.is_empty() {
        outer(lo, -1.0, &mut |d, step| {
            let (yy, zz) = (y * ci - d * si, y * si + d * ci);
            for &k in &sersic_idx {
                deposit(k, star_density(m, pp, k, x, yy, zz) * step, av, levels_out);
            }
        });
    }
    av
}

/// Rows where some pixel's sight line meets the dust.
pub fn dusty_rows(m: &LosModel) -> (usize, usize) {
    let dusty = |iy: usize| {
        (0..m.width).any(|ix| {
            let (x, y) = m.sky(ix, iy);
            m.intervals(x, y).0.is_some()
        })
    };
    let first = (0..m.height).find(|&y| dusty(y));
    match first {
        None => (0, 0),
        Some(y0) => (y0, (0..m.height).rev().find(|&y| dusty(y)).unwrap() + 1),
    }
}

/// Rows with any thin (disk or dust) light or dust; the line-of-sight pass covers these.
pub fn thin_rows(m: &LosModel) -> (usize, usize) {
    let thin = |iy: usize| {
        (0..m.width).any(|ix| {
            let (x, y) = m.sky(ix, iy);
            m.intervals(x, y).1.is_some()
        })
    };
    match (0..m.height).find(|&y| thin(y)) {
        None => (0, 0),
        Some(y0) => (y0, (0..m.height).rev().find(|&y| thin(y)).unwrap() + 1),
    }
}

/// CPU line-of-sight pass over rows `r0..r1`.
pub fn integrate_rows_cpu(m: &LosModel, r0: usize, r1: usize) -> Result<Vec<RowRaw>> {
    let pp = prepare(m)?;
    let (ns, nl, w) = (m.stars.len(), m.levels.len(), m.width);
    Ok((r0..r1)
        .into_par_iter()
        .map(|iy| {
            let mut row = RowRaw { levels: vec![0.0; ns * w * nl], light: vec![0.0; ns * w], av: vec![0.0; w] };
            let mut lv = vec![0.0; ns * nl];
            let mut li = vec![0.0; ns];
            for ix in 0..w {
                lv.fill(0.0);
                li.fill(0.0);
                row.av[ix] = integrate_pixel(m, &pp, ix, iy, &mut lv, &mut li);
                for k in 0..ns {
                    row.levels[(k * w + ix) * nl..(k * w + ix + 1) * nl].copy_from_slice(&lv[k * nl..(k + 1) * nl]);
                    row.light[k * w + ix] = li[k];
                }
            }
            row
        })
        .collect())
}

/// Projected light of a Sérsic component: the 2-D profile with the projected axis ratio, rendered by the same
/// pixel integration as smooth Sérsic light elsewhere ([`crate::spatial::PreparedModel::add_smooth_row_range`]),
/// so steep cores keep their flux on even and odd grids. Units: surface brightness `I_e = 1` at `re`.
fn sersic_image(m: &LosModel, re: f64, n: f64, q: f64) -> Result<Vec<f64>> {
    let (si, ci) = m.inclination.sin_cos();
    let qp = (q * q * si * si + ci * ci).sqrt().clamp(1e-3, 1.0);
    let model = crate::spatial::Model::Sersic {
        x0: m.center.0,
        y0: m.center.1,
        amplitude: 1.0,
        r_eff: re / m.pixel_scale,
        n,
        ellip: 1.0 - qp,
        theta: m.position_angle,
    };
    let prepared = model.prepare()?;
    let mut out = vec![0.0; m.width * m.height];
    out.par_chunks_mut(m.width).enumerate().for_each(|(iy, row)| {
        prepared.add_smooth_row_range(iy as f64, 0, row);
    });
    Ok(out)
}

/// Total projected light of a component in the units of its image times arcsec² (for in-frame fractions).
pub fn total_light(m: &LosModel, k: usize) -> Result<f64> {
    match m.stars[k] {
        StarComponent::Sersic { re, n, q } => {
            let b = crate::special::sersic_bn(n)?;
            let (si, ci) = m.inclination.sin_cos();
            let qp = (q * q * si * si + ci * ci).sqrt();
            Ok(TAU * qp * re * re * n * b.exp() * crate::special::gamma(2.0 * n) / b.powf(2.0 * n))
        }
        StarComponent::Disk { scale_length, scale_height, hole, edge, edge_width } => {
            let rmax = if edge.is_finite() { edge + 20.0 * edge_width } else { 30.0 * scale_length };
            let f = |r: f64| TAU * r * disk_surface(scale_length, hole, edge, edge_width, r);
            Ok(crate::special::integrate_gk15(&f, 0.0, rmax, 0.0, 1e-10, 40)? * 2.0 * scale_height)
        }
    }
}

/// Bytes of one raw row of the line-of-sight pass (levels, line-of-sight light and `A_V`, f64).
pub fn raw_row_bytes(m: &LosModel) -> u64 {
    let (ns, nl, w) = (m.stars.len() as u64, m.levels.len() as u64, m.width as u64);
    (ns * w * nl + ns * w + w) * 8
}

/// Bytes held by a finished [`LosOutput`]: light images, the `A_V` image and the quantized dust maps.
pub fn output_bytes(m: &LosModel) -> u64 {
    let (ns, nl, w, h) = (m.stars.len() as u64, m.levels.len() as u64, m.width as u64, m.height as u64);
    let (d0, d1) = dusty_rows(m);
    (ns + 1) * w * h * 8 + ns * (d1 - d0) as u64 * w * nl
}

/// Builds a [`LosOutput`] from raw rows that arrive in batches (from the CPU or GPU pass), so the f64 per-level
/// light of the whole frame never has to be held at once.
pub struct Accumulator<'a> {
    m: &'a LosModel,
    d0: usize,
    d1: usize,
    light: Vec<Vec<f64>>,
    av_total: Vec<f64>,
    fractions: Vec<Vec<u8>>,
}

impl<'a> Accumulator<'a> {
    pub fn new(m: &'a LosModel) -> Result<Self> {
        let (ns, nl, w, h) = (m.stars.len(), m.levels.len(), m.width, m.height);
        let (d0, d1) = dusty_rows(m);
        let mut light = Vec::with_capacity(ns);
        for s in &m.stars {
            light.push(match *s {
                StarComponent::Sersic { re, n, q } => sersic_image(m, re, n, q)?,
                StarComponent::Disk { .. } => vec![0.0; w * h],
            });
        }
        // Pixels the pass never reaches keep all their light at level 0.
        let mut empty = vec![0u8; (d1 - d0) * w * nl];
        empty.par_chunks_mut(nl).for_each(|px| px[0] = QUANTA as u8);
        let fractions = vec![empty; ns];
        Ok(Accumulator { m, d0, d1, light, av_total: vec![0.0; w * h], fractions })
    }

    /// Add raw rows `r0..r0 + raw.len()`.
    pub fn add(&mut self, r0: usize, raw: &[RowRaw]) {
        let (nl, w) = (self.m.levels.len(), self.m.width);
        for (j, row) in raw.iter().enumerate() {
            let iy = r0 + j;
            self.av_total[iy * w..(iy + 1) * w].copy_from_slice(&row.av);
            for (k, s) in self.m.stars.iter().enumerate() {
                if matches!(s, StarComponent::Disk { .. }) {
                    self.light[k][iy * w..(iy + 1) * w].copy_from_slice(&row.light[k * w..(k + 1) * w]);
                }
            }
        }
        let (d0, d1) = (self.d0, self.d1);
        for (k, fr) in self.fractions.iter_mut().enumerate() {
            let lo = r0.max(d0);
            let hi = (r0 + raw.len()).min(d1);
            if lo >= hi {
                continue;
            }
            fr[(lo - d0) * w * nl..(hi - d0) * w * nl].par_chunks_mut(w * nl).enumerate().for_each(|(r, dst)| {
                let row = &raw[lo + r - r0];
                for ix in 0..w {
                    crate::dust::quantize_into(&row.levels[(k * w + ix) * nl..(k * w + ix + 1) * nl], &mut dst[ix * nl..(ix + 1) * nl]);
                }
            });
        }
    }

    pub fn finish(self) -> Result<LosOutput> {
        let (w, h, d0, d1) = (self.m.width, self.m.height, self.d0, self.d1);
        let maps = self.fractions.into_iter().map(|fr| DustMap::from_parts(w, h, self.m.levels.clone(), d0, d1 - d0, fr)).collect::<Result<Vec<_>>>()?;
        Ok(LosOutput { maps, light: self.light, av_total: self.av_total, rows: (d0, d1) })
    }
}

/// Assemble raw rows (from the CPU or GPU pass over `r0..r1`) into dust maps and light images.
pub fn assemble(m: &LosModel, r0: usize, raw: Vec<RowRaw>) -> Result<LosOutput> {
    let mut acc = Accumulator::new(m)?;
    acc.add(r0, &raw);
    acc.finish()
}

/// Canonical CPU build.
pub fn build_cpu(m: &LosModel) -> Result<LosOutput> {
    m.validate()?;
    let (r0, r1) = thin_rows(m);
    let raw = integrate_rows_cpu(m, r0, r1)?;
    assemble(m, r0, raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(turb: bool) -> LosModel {
        let t = turb.then(|| {
            let oct = octaves(2.0, 0.25, 3.0, 6.0, 7);
            let (scale, shift) = normalization(&oct, 1.0, 10.0, 1.5, 3);
            Turbulence { octaves: oct, scale, shift, speed: 0.5, core: 2.0, shear_time: 10.0, r_ref: 10.0 }
        });
        LosModel {
            width: 48,
            height: 32,
            pixel_scale: 0.5,
            center: (23.5, 15.5),
            inclination: 80f64.to_radians(),
            position_angle: 0.0,
            stars: vec![
                StarComponent::Sersic { re: 4.0, n: 2.0, q: 0.7 },
                StarComponent::Disk { scale_length: 5.0, scale_height: 0.5, hole: 0.0, edge: f64::INFINITY, edge_width: 1.0 },
            ],
            dust: vec![DustComponent {
                amplitude: 1.0,
                shape: DustShape::Ring { r0: 10.0, s_in: 1.0, s_out: 2.0 },
                scale_height: 0.4,
                vertical: Vertical::Sech2,
                warp: 0.0,
                turbulent: true,
                spiral: None,
            }],
            turbulence: t,
            warp: None,
            levels: vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0],
            step: 0.1,
            max_steps: 20_000,
        }
    }

    #[test]
    fn interval_matches_brute_force() {
        let m = model(false);
        for &(x, y) in &[(0.0, 0.3), (5.0, -1.0), (11.0, 0.5), (0.0, 3.0)] {
            let iv = m.interval(x, y, 12.0, 1.0);
            let (si, ci) = m.inclination.sin_cos();
            let inside = |d: f64| (x * x + (y * ci - d * si).powi(2)).sqrt() < 12.0 && (y * si + d * ci).abs() < 1.0;
            let hits: Vec<f64> = (-4000..4000).map(|i| i as f64 * 0.01).filter(|d| inside(*d)).collect();
            match iv {
                None => assert!(hits.is_empty()),
                Some((lo, hi)) => assert!((hits[0] - lo).abs() < 0.02 && (hits[hits.len() - 1] - hi).abs() < 0.02, "{lo} {hi} vs {:?}", (hits[0], hits.last())),
            }
        }
    }

    #[test]
    fn column_matches_analytic_for_smooth_dust() {
        // Exponential dust seen face-on: total A_V equals the face-on profile.
        let mut m = model(false);
        m.inclination = 0.0;
        m.dust = vec![DustComponent {
            amplitude: 2.0,
            shape: DustShape::Exponential { scale_length: 6.0, hole: 0.0, edge: f64::INFINITY },
            scale_height: 0.3,
            vertical: Vertical::Sech2,
            warp: 0.0,
            turbulent: false,
            spiral: None,
        }];
        let out = build_cpu(&m).unwrap();
        let (x, y) = m.sky(30, 20);
        let r = (x * x + y * y).sqrt();
        let got = out.av_total[20 * m.width + 30];
        assert!((got - 2.0 * (-r / 6.0f64).exp()).abs() < 1e-3, "{got}");
    }

    #[test]
    fn turbulence_has_unit_mean_and_maps_are_valid() {
        let m = model(true);
        let t = m.turbulence.as_ref().unwrap();
        let mut rng = SplitMix(99);
        let n = 50_000;
        let mean: f64 = (0..n)
            .map(|_| {
                let (p, r, z) = (TAU * rng.next(), 10.0 * (0.5 + 0.7 * rng.next()), 1.5 * (2.0 * rng.next() - 1.0));
                (t.scale * noise_field(p, r, z, &t.octaves) - t.shift).exp()
            })
            .sum::<f64>()
            / n as f64;
        assert!((mean - 1.0).abs() < 0.05, "{mean}");
        let out = build_cpu(&m).unwrap();
        assert_eq!(out.maps.len(), 2);
        assert!(out.rows.1 > out.rows.0);
        // The disk sits in the dust plane, so more of its light is dimmed than the spheroid's.
        let mean_t = |k: usize| {
            let mm = &out.maps[k];
            let tr = mm.transmissions(1.0);
            let mut s = 0.0;
            let mut wsum = 0.0;
            for y in 0..m.height {
                for x in 0..m.width {
                    let l = out.light[k][y * m.width + x];
                    s += l * mm.pixel_transmission(x, y, &tr);
                    wsum += l;
                }
            }
            s / wsum
        };
        assert!(mean_t(1) < mean_t(0), "{} {}", mean_t(1), mean_t(0));
        assert!(mean_t(1) < 0.99);
    }

    #[test]
    fn noise_is_periodic_and_continuous() {
        let oct = octaves(1.0, 1.0, 3.0, 4.0, 1);
        let a = noise_field(0.0, 7.3, 0.2, &oct);
        let b = noise_field(TAU - 1e-9, 7.3, 0.2, &oct);
        assert!((a - b).abs() < 1e-6);
    }

    #[test]
    fn total_light_matches_frame_sum_for_contained_disk() {
        let mut m = model(false);
        m.width = 400;
        m.height = 400;
        m.center = (199.5, 199.5);
        m.pixel_scale = 0.25;
        m.inclination = 30f64.to_radians();
        m.stars = vec![StarComponent::Disk { scale_length: 4.0, scale_height: 0.3, hole: 0.0, edge: 30.0, edge_width: 1.0 }];
        let out = build_cpu(&m).unwrap();
        let s: f64 = out.light[0].iter().sum::<f64>() * m.pixel_scale * m.pixel_scale;
        let t = total_light(&m, 0).unwrap();
        assert!((s / t - 1.0).abs() < 0.02, "{s} vs {t}");
    }

    #[test]
    fn spiral_arms_conserve_mass_and_follow_the_stellar_spiral() {
        // e^-x I0(x): series and asymptotic branches agree at the switch, and match known values.
        // Both branches (series below 30, asymptotic above) against 50-digit references.
        for (x, want) in [(29.999, 0.073_147_176_129_132_13), (30.001, 0.073_144_716_897_363_21), (45.0, 0.059_638_115_011_731_95)] {
            assert!((bessel_i0e(x) / want - 1.0).abs() < 1e-9, "{x}: {} vs {want}", bessel_i0e(x));
        }
        assert!((bessel_i0e(20.0) - 0.089_780_311_884_826).abs() < 1e-14);
        assert!((bessel_i0e(1.0) - 0.465_759_607_593_640_3).abs() < 1e-14);
        // The azimuthal mean of the modulation is 1 at every radius, for narrow and wide arms.
        for (width, contrast) in [(0.05, 1.0), (0.2, 0.8), (1.0, 0.5)] {
            let s = SpiralArms::new(2.0, 18.0, 30.0, 0.3, width, contrast, 10.0);
            for r in [0.5, 7.0, 40.0, 150.0] {
                let n = 20_000;
                let mean = (0..n).map(|i| s.factor(std::f64::consts::TAU * (i as f64 + 0.5) / n as f64 - std::f64::consts::PI, r)).sum::<f64>() / n as f64;
                assert!((mean - 1.0).abs() < 1e-9, "width {width} r {r}: mean {mean}");
            }
        }
        // Dust crests sit on the crests of the `spiral` spatial model with the same scale, arms and pitch.
        let scale = 40.0;
        let stars = crate::spatial::Model::Spiral {
            x0: 0.0,
            y0: 0.0,
            amplitude: 1.0,
            scale_radius: scale,
            arms: 2,
            pitch_deg: 20.0,
            arm_contrast: 1.0,
            ellip: 0.0,
            theta: 0.0,
            inner_taper: 0.0,
            clumpiness: 0.0,
            outer_radius: 0.0,
            arm_start_radius: 0.0,
            flocculence: 0.0,
        }
        .prepare()
        .unwrap();
        let dust = SpiralArms::new(2.0, 20.0, scale, 0.0, 0.2, 1.0, 0.0);
        for r in [20.0, 60.0, 120.0] {
            let (mut best_s, mut best_d) = ((f64::MIN, 0.0), (f64::MIN, 0.0));
            for i in 0..36_000 {
                let phi = std::f64::consts::TAU * i as f64 / 36_000.0 - std::f64::consts::PI;
                let (sv, dv) = (stars.eval(r * phi.cos(), r * phi.sin()), dust.factor(phi, r));
                if sv > best_s.0 {
                    best_s = (sv, phi);
                }
                if dv > best_d.0 {
                    best_d = (dv, phi);
                }
            }
            // Two arms: crests repeat every pi, compare modulo pi.
            let d = (best_s.1 - best_d.1).rem_euclid(std::f64::consts::PI);
            assert!(d.min(std::f64::consts::PI - d) < 2e-3, "r {r}: stellar crest {} vs dust {}", best_s.1, best_d.1);
        }
        // A positive phase offset moves the dust crest to smaller radius at fixed azimuth (the inner edge).
        let led = SpiralArms::new(2.0, 20.0, scale, 0.2, 0.2, 1.0, 0.0);
        // One crest in 25-40": phi = 1 rad, psi = -2 pi -> R = 10 (e^((1 + pi) / cot 20deg) - 1) = 35.2" (32" with 0.2 rad).
        let crest = |s: &SpiralArms| (0..15_000).map(|i| 25.0 + i as f64 * 0.001).max_by(|a, b| s.factor(1.0, *a).total_cmp(&s.factor(1.0, *b))).unwrap();
        assert!(crest(&led) < crest(&dust));
    }

    #[test]
    fn steep_bulges_keep_their_light_on_even_and_odd_grids() {
        // Review case: centred n = 4 bulge, effective radius 2.06 pixels, projected axis ratio 0.5.
        for size in [100usize, 101] {
            let c = (size as f64 - 1.0) / 2.0;
            let m = LosModel {
                width: size,
                height: size,
                pixel_scale: 1.0,
                center: (c, c),
                inclination: std::f64::consts::FRAC_PI_2,
                position_angle: 0.3,
                stars: vec![StarComponent::Sersic { re: 2.06, n: 4.0, q: 0.5 }],
                dust: vec![DustComponent {
                    amplitude: 1e-6,
                    shape: DustShape::Exponential { scale_length: 5.0, hole: 0.0, edge: f64::INFINITY },
                    scale_height: 0.5,
                    vertical: Vertical::Sech2,
                    warp: 0.0,
                    turbulent: false,
                    spiral: None,
                }],
                turbulence: None,
                warp: None,
                levels: vec![0.0, 1.0],
                step: 0.25,
                max_steps: 20_000,
            };
            let img = sersic_image(&m, 2.06, 4.0, 0.5).unwrap();
            let enclosed = img.iter().sum::<f64>() / total_light(&m, 0).unwrap();
            // The existing smooth renderer on the same frame.
            let prepared = crate::spatial::Model::Sersic { x0: c, y0: c, amplitude: 1.0, r_eff: 2.06, n: 4.0, ellip: 0.5, theta: 0.3 }.prepare().unwrap();
            let mut row = vec![0.0; size];
            let mut renderer = 0.0;
            for y in 0..size {
                row.fill(0.0);
                renderer += prepared.add_smooth_row_range(y as f64, 0, &mut row);
            }
            let renderer = renderer / total_light(&m, 0).unwrap();
            eprintln!("{size} x {size}: LOS bulge image encloses {:.2}% of the light, renderer {:.2}%", 100.0 * enclosed, 100.0 * renderer);
            assert!((enclosed - renderer).abs() < 1e-12, "{enclosed} vs {renderer}");
            assert!((enclosed - 0.997).abs() < 0.005, "{size}: {enclosed}");
        }
    }
}
