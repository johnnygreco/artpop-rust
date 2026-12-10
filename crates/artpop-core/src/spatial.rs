//! Spatial models, weighted probability grids, and position samplers.
//!
//! Grid weights are evaluated directly from integer pixel indices (no x/y mesh
//! arrays) and stored row-major as `w[y * width + x]`. Sampling is categorical
//! with replacement through a cumulative table (`cdf`, O(log P) per draw) or a
//! Vose alias table (`alias`, O(1) per draw); the method is explicit and part
//! of the provenance. The outside-frame policy is applied after every offset.

use crate::error::{Error, ErrorCode, Result};
use crate::fastmath;
use crate::mem;
use crate::rng::{Seed, par_blocks2};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Pixel coordinate convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, schemars::JsonSchema)]
pub enum Coordinates {
    /// Integer coordinates are pixel centers; frame `[-0.5, W-0.5)`; models
    /// center on `((W-1)/2, (H-1)/2)`.
    #[serde(rename = "pixel-centers-v1")]
    #[default]
    PixelCentersV1,
    /// ArtPop 0.1.2: centers at `W//2` (grid/smooth) or `W/2` (Plummer),
    /// uniform draws on `[0, W)`, histogram bins of width `(W-1)/W`.
    #[serde(rename = "artpop-0.1.2")]
    ArtPop012,
}

impl Coordinates {
    pub fn name(self) -> &'static str {
        match self {
            Coordinates::PixelCentersV1 => "pixel-centers-v1",
            Coordinates::ArtPop012 => "artpop-0.1.2",
        }
    }

    /// Center used by grid samplers and smooth models.
    pub fn model_center(self, width: usize, height: usize) -> (f64, f64) {
        match self {
            Coordinates::PixelCentersV1 => ((width as f64 - 1.0) / 2.0, (height as f64 - 1.0) / 2.0),
            Coordinates::ArtPop012 => ((width / 2) as f64, (height / 2) as f64),
        }
    }

    /// Frame bounds `[lo, hi)` for continuous positions.
    pub fn frame(self, size: usize) -> (f64, f64) {
        match self {
            Coordinates::PixelCentersV1 => (-0.5, size as f64 - 0.5),
            Coordinates::ArtPop012 => (0.0, size as f64),
        }
    }

    pub fn inside(self, x: f64, y: f64, width: usize, height: usize) -> bool {
        let (x0, x1) = self.frame(width);
        let (y0, y1) = self.frame(height);
        x.is_finite() && y.is_finite() && x >= x0 && x < x1 && y >= y0 && y < y1
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Model {
    /// Astropy `Sersic2D` (pixel units, theta counterclockwise in radians).
    Sersic { x0: f64, y0: f64, amplitude: f64, r_eff: f64, n: f64, ellip: f64, theta: f64 },
    /// ArtPop `Plummer2D`: `A / (1 + (r/a)^2)^2`.
    Plummer { x0: f64, y0: f64, amplitude: f64, scale_radius: f64 },
    /// Empirical King (1962) profile normalized to `amplitude` at `r = 0`, zero for `r >= tidal_radius`.
    King { x0: f64, y0: f64, amplitude: f64, core_radius: f64, tidal_radius: f64, ellip: f64, theta: f64 },
    /// Constant surface brightness.
    Constant { amplitude: f64 },
    /// Astropy `Ring2D`: amplitude for `r_in <= r <= r_in + width`.
    Ring { x0: f64, y0: f64, amplitude: f64, r_in: f64, width: f64 },
    /// Circular Gaussian.
    Gaussian { x0: f64, y0: f64, amplitude: f64, sigma: f64 },
    /// Exponential logarithmic-spiral disk (pixel units, `theta` counterclockwise in radians).
    Spiral {
        x0: f64,
        y0: f64,
        amplitude: f64,
        scale_radius: f64,
        arms: usize,
        pitch_deg: f64,
        arm_contrast: f64,
        ellip: f64,
        theta: f64,
        #[serde(default)]
        inner_taper: f64,
        #[serde(default)]
        clumpiness: f64,
        /// Optional smooth circular truncation radius in units of `scale_radius` (`0` = untapered).
        #[serde(default)]
        outer_radius: f64,
    },
    /// Sum of terms (bounded expression tree, no executable code).
    Sum { terms: Vec<Model> },
}

#[derive(Clone, Copy)]
enum SersicPower {
    Half,         // n = 0.5 -> z^(1/n) = z^2
    One,          // n = 1.0 -> z^(1/n) = sqrt(z^2)
    Two,          // n = 2.0 -> z^(1/n) = sqrt(sqrt(z^2))
    Four,         // n = 4.0 -> z^(1/n) = sqrt(sqrt(sqrt(z^2)))
    General(f64), // 0.5 / n -> (z^2)^(0.5 / n)
}

#[derive(Clone, Copy)]
enum PreparedKind {
    Sersic {
        x0: f64,
        y0: f64,
        amplitude: f64,
        neg_bn: f64,
        c_r: f64,
        s_r: f64,
        neg_s_b: f64,
        c_b: f64,
        pow: SersicPower,
    },
    Plummer {
        x0: f64,
        y0: f64,
        amplitude: f64,
        inv_a2: f64,
    },
    King {
        x0: f64,
        y0: f64,
        scale: f64,
        inv_sqrt_1_xt: f64,
        xt: f64,
        c_r: f64,
        s_r: f64,
        neg_s_b: f64,
        c_b: f64,
    },
    Constant {
        amplitude: f64,
    },
    Ring {
        x0: f64,
        y0: f64,
        amplitude: f64,
        r_in2: f64,
        r_out2: f64,
    },
    Gaussian {
        x0: f64,
        y0: f64,
        amplitude: f64,
        neg_inv_2s2: f64,
    },
    Spiral {
        x0: f64,
        y0: f64,
        amplitude: f64,
        arms: f64,
        winding: f64,
        arm_contrast: f64,
        inv_taper2: f64,
        clumpiness: f64,
        outer_radius: f64,
        c_r: f64,
        s_r: f64,
        neg_s_b: f64,
        c_b: f64,
    },
    Sum,
}

pub struct PreparedModel<'a> {
    #[allow(dead_code)]
    model: &'a Model,
    kind: PreparedKind,
    children: Vec<PreparedModel<'a>>,
}

impl Model {
    pub fn validate(&self, path: &str, depth: usize) -> Result<()> {
        if depth > 8 {
            return Err(Error::invalid(path, "Model expression is nested too deeply (maximum depth 8)."));
        }
        let finite = |vals: &[(&str, f64)]| -> Result<()> {
            for (name, v) in vals {
                if !v.is_finite() {
                    return Err(Error::nonfinite(&format!("{path}/{name}"), format!("{name} must be finite.")));
                }
            }
            Ok(())
        };
        match self {
            Model::Sersic { x0, y0, amplitude, r_eff, n, ellip, theta } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude), ("r_eff", *r_eff), ("n", *n), ("ellip", *ellip), ("theta", *theta)])?;
                crate::error::require_positive(*n, &format!("{path}/n"), "Sersic index")?;
                crate::error::require_positive(*r_eff, &format!("{path}/r_eff"), "Effective radius")?;
                if !(0.0..1.0).contains(ellip) {
                    return Err(Error::invalid(&format!("{path}/ellip"), "Ellipticity must satisfy 0 <= ellip < 1."));
                }
            }
            Model::Plummer { x0, y0, amplitude, scale_radius } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude)])?;
                crate::error::require_positive(*scale_radius, &format!("{path}/scale_radius"), "Scale radius")?;
            }
            Model::King { x0, y0, amplitude, core_radius, tidal_radius, ellip, theta } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude), ("core_radius", *core_radius), ("tidal_radius", *tidal_radius), ("ellip", *ellip), ("theta", *theta)])?;
                crate::error::require_positive(*core_radius, &format!("{path}/core_radius"), "King core radius")?;
                crate::error::require_positive(*tidal_radius, &format!("{path}/tidal_radius"), "King tidal radius")?;
                if *tidal_radius <= *core_radius {
                    return Err(Error::invalid(&format!("{path}/tidal_radius"), "King tidal_radius must exceed core_radius."));
                }
                if !(0.0..1.0).contains(ellip) {
                    return Err(Error::invalid(&format!("{path}/ellip"), "Ellipticity must satisfy 0 <= ellip < 1."));
                }
            }
            Model::Constant { amplitude } => finite(&[("amplitude", *amplitude)])?,
            Model::Ring { x0, y0, amplitude, r_in, width } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude)])?;
                crate::error::require_nonnegative(*r_in, &format!("{path}/r_in"), "Inner radius")?;
                crate::error::require_positive(*width, &format!("{path}/width"), "Ring width")?;
            }
            Model::Gaussian { x0, y0, amplitude, sigma } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude)])?;
                crate::error::require_positive(*sigma, &format!("{path}/sigma"), "Gaussian sigma")?;
            }
            Model::Spiral { x0, y0, amplitude, scale_radius, arms, pitch_deg, arm_contrast, ellip, theta, inner_taper, clumpiness, outer_radius } => {
                finite(&[
                    ("x0", *x0),
                    ("y0", *y0),
                    ("amplitude", *amplitude),
                    ("scale_radius", *scale_radius),
                    ("pitch_deg", *pitch_deg),
                    ("arm_contrast", *arm_contrast),
                    ("ellip", *ellip),
                    ("theta", *theta),
                    ("inner_taper", *inner_taper),
                    ("clumpiness", *clumpiness),
                    ("outer_radius", *outer_radius),
                ])?;
                crate::error::require_positive(*scale_radius, &format!("{path}/scale_radius"), "Spiral scale_radius")?;
                if *arms == 0 || *arms > 12 {
                    return Err(Error::invalid(&format!("{path}/arms"), "Spiral arms must be between 1 and 12."));
                }
                if !(*pitch_deg > 2.0 && *pitch_deg <= 60.0) {
                    return Err(Error::invalid(&format!("{path}/pitch_deg"), "Spiral pitch_deg must lie in (2, 60]."));
                }
                if !(0.0..=1.0).contains(arm_contrast) {
                    return Err(Error::invalid(&format!("{path}/arm_contrast"), "Spiral arm_contrast must lie in [0, 1]."));
                }
                if !(0.0..1.0).contains(ellip) {
                    return Err(Error::invalid(&format!("{path}/ellip"), "Ellipticity must satisfy 0 <= ellip < 1."));
                }
                if *inner_taper < 0.0 {
                    return Err(Error::invalid(&format!("{path}/inner_taper"), "Spiral inner_taper must be nonnegative."));
                }
                if *clumpiness < 0.0 {
                    return Err(Error::invalid(&format!("{path}/clumpiness"), "Spiral clumpiness must be nonnegative."));
                }
                if *outer_radius < 0.0 {
                    return Err(Error::invalid(&format!("{path}/outer_radius"), "Spiral outer_radius must be nonnegative."));
                }
            }
            Model::Sum { terms } => {
                if terms.is_empty() || terms.len() > 64 {
                    return Err(Error::invalid(&format!("{path}/terms"), "A sum needs between 1 and 64 terms."));
                }
                for (i, t) in terms.iter().enumerate() {
                    t.validate(&format!("{path}/terms/{i}"), depth + 1)?;
                }
            }
        }
        Ok(())
    }

    pub fn prepare(&self) -> Result<PreparedModel<'_>> {
        self.validate("/model", 0)?;
        self.prepare_inner()
    }

    fn prepare_inner(&self) -> Result<PreparedModel<'_>> {
        let (kind, children) = match *self {
            Model::Sersic { x0, y0, amplitude, r_eff, n, ellip, theta } => {
                let bn = crate::special::sersic_bn(n)?;
                let (s, c) = theta.sin_cos();
                let inv_r = 1.0 / r_eff;
                let inv_b = 1.0 / ((1.0 - ellip) * r_eff);
                let pow = if n == 1.0 {
                    SersicPower::One
                } else if n == 0.5 {
                    SersicPower::Half
                } else if n == 2.0 {
                    SersicPower::Two
                } else if n == 4.0 {
                    SersicPower::Four
                } else {
                    SersicPower::General(0.5 / n)
                };
                (
                    PreparedKind::Sersic { x0, y0, amplitude, neg_bn: -bn, c_r: c * inv_r, s_r: s * inv_r, neg_s_b: -s * inv_b, c_b: c * inv_b, pow },
                    Vec::new(),
                )
            }
            Model::Plummer { x0, y0, amplitude, scale_radius } => {
                (PreparedKind::Plummer { x0, y0, amplitude, inv_a2: 1.0 / (scale_radius * scale_radius) }, Vec::new())
            }
            Model::King { x0, y0, amplitude, core_radius, tidal_radius, ellip, theta } => {
                let (s, c) = theta.sin_cos();
                let inv_r = 1.0 / core_radius;
                let inv_b = 1.0 / ((1.0 - ellip) * core_radius);
                let ratio = tidal_radius / core_radius;
                let xt = ratio * ratio;
                let inv_sqrt_1_xt = 1.0 / (1.0 + xt).sqrt();
                let norm0 = 1.0 - inv_sqrt_1_xt;
                let scale = amplitude / (norm0 * norm0);
                (
                    PreparedKind::King { x0, y0, scale, inv_sqrt_1_xt, xt, c_r: c * inv_r, s_r: s * inv_r, neg_s_b: -s * inv_b, c_b: c * inv_b },
                    Vec::new(),
                )
            }
            Model::Constant { amplitude } => (PreparedKind::Constant { amplitude }, Vec::new()),
            Model::Ring { x0, y0, amplitude, r_in, width } => {
                let r_out = r_in + width;
                (PreparedKind::Ring { x0, y0, amplitude, r_in2: r_in * r_in, r_out2: r_out * r_out }, Vec::new())
            }
            Model::Gaussian { x0, y0, amplitude, sigma } => {
                (PreparedKind::Gaussian { x0, y0, amplitude, neg_inv_2s2: -0.5 / (sigma * sigma) }, Vec::new())
            }
            Model::Spiral { x0, y0, amplitude, scale_radius, arms, pitch_deg, arm_contrast, ellip, theta, inner_taper, clumpiness, outer_radius } => {
                let (s, c) = theta.sin_cos();
                let inv_r = 1.0 / scale_radius;
                let inv_b = 1.0 / ((1.0 - ellip) * scale_radius);
                let winding = 1.0 / pitch_deg.to_radians().tan();
                let inv_taper2 = if inner_taper > 0.0 { 1.0 / (inner_taper * inner_taper) } else { 0.0 };
                (
                    PreparedKind::Spiral {
                        x0,
                        y0,
                        amplitude,
                        arms: arms as f64,
                        winding,
                        arm_contrast,
                        inv_taper2,
                        clumpiness,
                        outer_radius,
                        c_r: c * inv_r,
                        s_r: s * inv_r,
                        neg_s_b: -s * inv_b,
                        c_b: c * inv_b,
                    },
                    Vec::new(),
                )
            }
            Model::Sum { ref terms } => {
                let children = terms.iter().map(|t| t.prepare_inner()).collect::<Result<_>>()?;
                (PreparedKind::Sum, children)
            }
        };
        Ok(PreparedModel { model: self, kind, children })
    }

    /// Return a copy with every amplitude multiplied by `factor`.
    pub fn scaled(&self, factor: f64) -> Model {
        let mut m = self.clone();
        match &mut m {
            Model::Sersic { amplitude, .. }
            | Model::Plummer { amplitude, .. }
            | Model::King { amplitude, .. }
            | Model::Constant { amplitude }
            | Model::Ring { amplitude, .. }
            | Model::Gaussian { amplitude, .. }
            | Model::Spiral { amplitude, .. } => *amplitude *= factor,
            Model::Sum { terms } => {
                for t in terms {
                    *t = t.scaled(factor);
                }
            }
        }
        m
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_spiral_uv(u: f64, v: f64, amplitude: f64, arms: f64, winding: f64, arm_contrast: f64, inv_taper2: f64, clumpiness: f64, outer_radius: f64) -> f64 {
    let r2 = u.mul_add(u, v * v);
    let r = r2.sqrt();
    if outer_radius > 0.0 && r >= outer_radius {
        return 0.0;
    }
    let phi = v.atan2(u);
    let psi = arms * (phi - winding * (1.0 + 4.0 * r).ln());
    let c1 = psi.cos();
    let c2 = 2.0 * c1 * c1 - 1.0;
    let arm = (1.0 + arm_contrast * (0.72 * c1 + 0.28 * c2)).max(0.0);
    let mut rad = fastmath::exp_f64(-r);
    if inv_taper2 > 0.0 {
        rad *= 1.0 - 0.75 * fastmath::exp_f64(-r2 * inv_taper2);
    }
    if outer_radius > 0.0 {
        // Smooth C2 rolloff to zero at `r == outer_radius` so discrete and smooth profiles match identically with zero box edge.
        let t = r / outer_radius;
        let fade = 1.0 - t * t;
        rad *= fade * fade;
    }
    let clump = if clumpiness > 0.0 {
        let ridge = c1.max(0.0);
        // Organic non-periodic multi-frequency superposition along the spiral ridge.
        let w = (3.0 * phi + 1.9 * r + 0.3).cos()
            + 0.75 * (5.0 * phi - 3.1 * r + 1.1).sin()
            + 0.55 * (9.0 * phi + 4.7 * r - 0.7).cos()
            + 0.40 * (14.0 * phi - 2.3 * r + 2.4).sin();
        let knot = (0.5 + 0.28 * w).clamp(0.0, 1.5);
        1.0 + clumpiness * ridge * ridge * knot
    } else {
        1.0
    };
    amplitude * rad * arm * clump
}

#[inline(always)]
fn sersic_z_pow(z2: f64, pow: SersicPower) -> f64 {
    match pow {
        SersicPower::Half => z2,
        SersicPower::One => z2.sqrt(),
        SersicPower::Two => z2.sqrt().sqrt(),
        SersicPower::Four => z2.sqrt().sqrt().sqrt(),
        SersicPower::General(half_inv_n) => z2.powf(half_inv_n),
    }
}

impl PreparedModel<'_> {
    #[inline(always)]
    pub fn eval(&self, x: f64, y: f64) -> f64 {
        match self.kind {
            PreparedKind::Sersic { x0, y0, amplitude, neg_bn, c_r, s_r, neg_s_b, c_b, pow } => {
                let dx = x - x0;
                let dy = y - y0;
                let u = dx.mul_add(c_r, dy * s_r);
                let v = dx.mul_add(neg_s_b, dy * c_b);
                let z2 = u.mul_add(u, v * v);
                amplitude * fastmath::exp_f64(neg_bn * (sersic_z_pow(z2, pow) - 1.0))
            }
            PreparedKind::Plummer { x0, y0, amplitude, inv_a2 } => {
                let dx = x - x0;
                let dy = y - y0;
                let d = 1.0 + (dx * dx + dy * dy) * inv_a2;
                amplitude / (d * d)
            }
            PreparedKind::King { x0, y0, scale, inv_sqrt_1_xt, xt, c_r, s_r, neg_s_b, c_b } => {
                let dx = x - x0;
                let dy = y - y0;
                let u = dx.mul_add(c_r, dy * s_r);
                let v = dx.mul_add(neg_s_b, dy * c_b);
                let x2 = u.mul_add(u, v * v);
                if x2 >= xt {
                    0.0
                } else {
                    let t = 1.0 / (1.0 + x2).sqrt() - inv_sqrt_1_xt;
                    scale * t * t
                }
            }
            PreparedKind::Constant { amplitude } => amplitude,
            PreparedKind::Ring { x0, y0, amplitude, r_in2, r_out2 } => {
                let dx = x - x0;
                let dy = y - y0;
                let rr = dx * dx + dy * dy;
                if rr >= r_in2 && rr <= r_out2 { amplitude } else { 0.0 }
            }
            PreparedKind::Gaussian { x0, y0, amplitude, neg_inv_2s2 } => {
                let dx = x - x0;
                let dy = y - y0;
                amplitude * fastmath::exp_f64((dx * dx + dy * dy) * neg_inv_2s2)
            }
            PreparedKind::Spiral { x0, y0, amplitude, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, c_r, s_r, neg_s_b, c_b } => {
                let dx = x - x0;
                let dy = y - y0;
                let u = dx.mul_add(c_r, dy * s_r);
                let v = dx.mul_add(neg_s_b, dy * c_b);
                eval_spiral_uv(u, v, amplitude, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius)
            }
            PreparedKind::Sum => self.children.iter().map(|c| c.eval(x, y)).sum(),
        }
    }

    /// Evaluate an entire integer row `x = 0..out.len()` at fixed `y`,
    /// hoisting all `y`-dependent terms out of the inner loop.
    #[inline]
    pub fn eval_row(&self, y: f64, out: &mut [f64]) {
        match self.kind {
            PreparedKind::Sersic { x0, y0, amplitude, neg_bn, c_r, s_r, neg_s_b, c_b, pow } => {
                let dy = y - y0;
                let u0 = dy * s_r - x0 * c_r;
                let v0 = dy * c_b - x0 * neg_s_b;
                match pow {
                    SersicPower::One => {
                        for (x, dst) in out.iter_mut().enumerate() {
                            let xf = x as f64;
                            let u = xf.mul_add(c_r, u0);
                            let v = xf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt();
                            *dst = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                        }
                    }
                    SersicPower::Half => {
                        for (x, dst) in out.iter_mut().enumerate() {
                            let xf = x as f64;
                            let u = xf.mul_add(c_r, u0);
                            let v = xf.mul_add(neg_s_b, v0);
                            let z2 = u.mul_add(u, v * v);
                            *dst = amplitude * fastmath::exp_f64(neg_bn * (z2 - 1.0));
                        }
                    }
                    SersicPower::Two => {
                        for (x, dst) in out.iter_mut().enumerate() {
                            let xf = x as f64;
                            let u = xf.mul_add(c_r, u0);
                            let v = xf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt().sqrt();
                            *dst = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                        }
                    }
                    SersicPower::Four => {
                        for (x, dst) in out.iter_mut().enumerate() {
                            let xf = x as f64;
                            let u = xf.mul_add(c_r, u0);
                            let v = xf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt().sqrt().sqrt();
                            *dst = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                        }
                    }
                    SersicPower::General(half_inv_n) => {
                        for (x, dst) in out.iter_mut().enumerate() {
                            let xf = x as f64;
                            let u = xf.mul_add(c_r, u0);
                            let v = xf.mul_add(neg_s_b, v0);
                            let z2 = u.mul_add(u, v * v);
                            *dst = amplitude * fastmath::exp_f64(neg_bn * (z2.powf(half_inv_n) - 1.0));
                        }
                    }
                }
            }
            PreparedKind::Plummer { x0, y0, amplitude, inv_a2 } => {
                let dy = y - y0;
                let base = 1.0 + dy * dy * inv_a2;
                for (x, dst) in out.iter_mut().enumerate() {
                    let dx = x as f64 - x0;
                    let d = dx.mul_add(dx * inv_a2, base);
                    *dst = amplitude / (d * d);
                }
            }
            PreparedKind::King { x0, y0, scale, inv_sqrt_1_xt, xt, c_r, s_r, neg_s_b, c_b } => {
                let dy = y - y0;
                let u0 = dy * s_r - x0 * c_r;
                let v0 = dy * c_b - x0 * neg_s_b;
                for (x, dst) in out.iter_mut().enumerate() {
                    let xf = x as f64;
                    let u = xf.mul_add(c_r, u0);
                    let v = xf.mul_add(neg_s_b, v0);
                    let x2 = u.mul_add(u, v * v);
                    *dst = if x2 >= xt {
                        0.0
                    } else {
                        let t = 1.0 / (1.0 + x2).sqrt() - inv_sqrt_1_xt;
                        scale * t * t
                    };
                }
            }
            PreparedKind::Constant { amplitude } => out.fill(amplitude),
            PreparedKind::Ring { x0, y0, amplitude, r_in2, r_out2 } => {
                let dy = y - y0;
                let dy2 = dy * dy;
                for (x, dst) in out.iter_mut().enumerate() {
                    let dx = x as f64 - x0;
                    let rr = dx.mul_add(dx, dy2);
                    *dst = if rr >= r_in2 && rr <= r_out2 { amplitude } else { 0.0 };
                }
            }
            PreparedKind::Gaussian { x0, y0, amplitude, neg_inv_2s2 } => {
                let dy = y - y0;
                let y_term = dy * dy * neg_inv_2s2;
                for (x, dst) in out.iter_mut().enumerate() {
                    let dx = x as f64 - x0;
                    *dst = amplitude * fastmath::exp_f64(dx.mul_add(dx * neg_inv_2s2, y_term));
                }
            }
            PreparedKind::Spiral { x0, y0, amplitude, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, c_r, s_r, neg_s_b, c_b } => {
                let dy = y - y0;
                let u0 = dy * s_r - x0 * c_r;
                let v0 = dy * c_b - x0 * neg_s_b;
                for (x, dst) in out.iter_mut().enumerate() {
                    let xf = x as f64;
                    let u = xf.mul_add(c_r, u0);
                    let v = xf.mul_add(neg_s_b, v0);
                    *dst = eval_spiral_uv(u, v, amplitude, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius);
                }
            }
            PreparedKind::Sum => {
                out.fill(0.0);
                let mut tmp = vec![0.0; out.len()];
                for child in &self.children {
                    child.eval_row(y, &mut tmp);
                    for (d, t) in out.iter_mut().zip(&tmp) {
                        *d += t;
                    }
                }
            }
        }
    }
}

/// Validated nonnegative weights on a `width x height` grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightGrid {
    pub width: usize,
    pub height: usize,
    pub weights: Vec<f64>,
    pub total: f64,
    pub positive_cells: usize,
}

pub fn checked_pixels(width: usize, height: usize, max_pixels: u64) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::invalid("/width", "Grid dimensions must be positive."));
    }
    let p = (width as u64).checked_mul(height as u64).ok_or_else(|| Error::new(ErrorCode::ResourceLimit, "Grid size overflows."))?;
    if p > max_pixels {
        return Err(Error::new(ErrorCode::ResourceLimit, format!("A {width}x{height} grid ({p} cells) exceeds the configured limit of {max_pixels} cells."))
            .with_details(serde_json::json!({ "cells": p, "max_grid_pixels": max_pixels, "bytes_estimate": p * 8 })));
    }
    Ok(p as usize)
}

impl WeightGrid {
    pub fn from_weights(width: usize, height: usize, weights: Vec<f64>) -> Result<WeightGrid> {
        if weights.len() != width * height {
            return Err(Error::new(ErrorCode::ShapeMismatch, "Weight count does not match width*height.")
                .with_details(serde_json::json!({ "expected": width * height, "received": weights.len() })));
        }
        let mut total = 0.0;
        let mut positive = 0;
        for (i, w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(Error::nonfinite("/weights", format!("Grid weight at cell {i} (x={}, y={}) is not finite.", i % width, i / width)));
            }
            if *w < 0.0 {
                return Err(Error::invalid("/weights", format!("Grid weight at cell {i} (x={}, y={}) is negative.", i % width, i / width)));
            }
            if *w > 0.0 {
                positive += 1;
            }
            total += w;
        }
        if !(total > 0.0) || !total.is_finite() {
            return Err(Error::new(ErrorCode::ZeroWeightGrid, "Probability grid has no positive (finite) total weight."));
        }
        Ok(WeightGrid { width, height, weights, total, positive_cells: positive })
    }

    /// Evaluate a model at every integer pixel `(x, y)` in parallel rows,
    /// validating finiteness/nonnegativity and reducing row sums in one pass.
    pub fn from_model(model: &Model, width: usize, height: usize, max_pixels: u64) -> Result<WeightGrid> {
        let p = checked_pixels(width, height, max_pixels)?;
        let prepared = model.prepare()?;
        let mut weights = mem::zeroed_f64(p);
        enum RowStatus {
            Ok { total: f64, positive: usize },
            NonFinite(usize),
            Negative(usize),
        }
        let statuses: Vec<RowStatus> = weights
            .par_chunks_mut(width)
            .enumerate()
            .map(|(y, row)| {
                prepared.eval_row(y as f64, row);
                let mut total = 0.0;
                let mut positive = 0usize;
                for (x, &w) in row.iter().enumerate() {
                    if !w.is_finite() {
                        return RowStatus::NonFinite(y * width + x);
                    }
                    if w < 0.0 {
                        return RowStatus::Negative(y * width + x);
                    }
                    if w > 0.0 {
                        positive += 1;
                    }
                    total += w;
                }
                RowStatus::Ok { total, positive }
            })
            .collect();
        let mut total = 0.0;
        let mut positive = 0usize;
        for st in statuses {
            match st {
                RowStatus::Ok { total: rt, positive: rp } => {
                    total += rt;
                    positive += rp;
                }
                RowStatus::NonFinite(i) => {
                    return Err(Error::nonfinite("/weights", format!("Grid weight at cell {i} (x={}, y={}) is not finite.", i % width, i / width)));
                }
                RowStatus::Negative(i) => {
                    return Err(Error::invalid("/weights", format!("Grid weight at cell {i} (x={}, y={}) is negative.", i % width, i / width)));
                }
            }
        }
        if !(total > 0.0) || !total.is_finite() {
            return Err(Error::new(ErrorCode::ZeroWeightGrid, "Probability grid has no positive (finite) total weight."));
        }
        Ok(WeightGrid { width, height, weights, total, positive_cells: positive })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CategoricalMethod {
    Cdf,
    Alias,
}

pub enum Categorical {
    Cdf {
        cdf: Vec<f64>,
        total: f64,
        /// `guide[k]` = first index with `cdf[i] > (k / G) * total` (search
        /// hint; draws are bitwise identical to full binary search).
        guide: Vec<u32>,
        guide_bins: usize,
        last_positive: usize,
    },
    Alias {
        prob: Vec<f64>,
        alias: Vec<u32>,
    },
}

impl Categorical {
    pub fn new(grid: &WeightGrid, method: CategoricalMethod) -> Categorical {
        match method {
            CategoricalMethod::Cdf => {
                let n = grid.weights.len();
                let mut cdf = mem::with_capacity(n);
                let mut acc = 0.0;
                let mut last_positive = 0;
                for (i, &w) in grid.weights.iter().enumerate() {
                    acc += w;
                    if w > 0.0 {
                        last_positive = i;
                    }
                    cdf.push(acc);
                }
                let total = cdf[n - 1];
                let guide_bins = n.clamp(1, 1 << 17); // up to 512 KiB guide table in L2/L3
                let inv_g = total / guide_bins as f64;
                let mut guide: Vec<u32> = (0..guide_bins + 1)
                    .into_par_iter()
                    .with_min_len(1024)
                    .map(|k| cdf.partition_point(|c| *c <= k as f64 * inv_g) as u32)
                    .collect();
                guide[guide_bins] = n as u32;
                Categorical::Cdf { cdf, total, guide, guide_bins, last_positive }
            }
            CategoricalMethod::Alias => {
                let n = grid.weights.len();
                let scale = n as f64 / grid.total;
                let mut prob: Vec<f64> = grid.weights.iter().map(|w| w * scale).collect();
                let mut alias = vec![0u32; n];
                let (mut small, mut large): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
                for (i, p) in prob.iter().enumerate() {
                    if *p < 1.0 { small.push(i) } else { large.push(i) }
                }
                while let (Some(s), Some(l)) = (small.pop(), large.last().copied()) {
                    alias[s] = l as u32;
                    prob[l] -= 1.0 - prob[s];
                    if prob[l] < 1.0 {
                        large.pop();
                        small.push(l);
                    }
                }
                for l in large {
                    prob[l] = 1.0;
                }
                for s in small {
                    // Numerical leftovers: only positive cells may self-select.
                    prob[s] = if grid.weights[s] > 0.0 { 1.0 } else { 0.0 };
                    if grid.weights[s] == 0.0 {
                        alias[s] = grid.weights.iter().position(|w| *w > 0.0).unwrap_or(0) as u32;
                    }
                }
                Categorical::Alias { prob, alias }
            }
        }
    }

    #[inline(always)]
    pub fn draw(&self, stream: &mut crate::rng::Stream) -> usize {
        match self {
            Categorical::Cdf { cdf, total, guide, guide_bins, last_positive } => {
                let u = stream.uniform();
                let t = u * *total;
                let g = *guide_bins;
                let k = ((u * g as f64) as usize).min(g - 1);
                let lo = guide[k.saturating_sub(1)] as usize;
                let hi = (guide[(k + 2).min(g)] as usize).min(cdf.len());
                (lo + cdf[lo..hi].partition_point(|c| *c <= t)).min(*last_positive)
            }
            Categorical::Alias { prob, alias } => {
                let n = prob.len();
                let i = ((stream.uniform() * n as f64) as usize).min(n - 1);
                if stream.uniform() < prob[i] { i } else { alias[i] as usize }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutsidePolicy {
    /// Remove positions outside the frame.
    Drop,
    /// Keep them, marked invalid; image accumulation excludes them.
    RetainMarked,
    /// Fail if any position falls outside.
    Error,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Positions {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub inside: Vec<bool>,
    /// Index of each retained position in the generated sequence; `None`
    /// means every generated position was retained (identity, not stored).
    pub index: Option<Vec<u64>>,
    pub generated: u64,
}

impl Positions {
    pub fn outside_count(&self) -> u64 {
        self.generated - self.inside.iter().filter(|v| **v).count() as u64
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Generated-sequence index of retained position `i`.
    #[inline]
    pub fn index_at(&self, i: usize) -> u64 {
        match &self.index {
            Some(v) => v[i],
            None => i as u64,
        }
    }

    /// The explicit index column (materialized for identity).
    pub fn index_column(&self) -> std::borrow::Cow<'_, [u64]> {
        match &self.index {
            Some(v) => std::borrow::Cow::Borrowed(v),
            None => std::borrow::Cow::Owned((0..self.len() as u64).collect()),
        }
    }
}

/// Apply offsets were already added; now enforce the outside policy.
pub fn apply_outside(xs: Vec<f64>, ys: Vec<f64>, coords: Coordinates, width: usize, height: usize, policy: OutsidePolicy) -> Result<Positions> {
    let n = xs.len();
    let inside: Vec<bool> = xs.par_iter().zip(ys.par_iter()).with_min_len(mem::PAR_CHUNK).map(|(x, y)| coords.inside(*x, *y, width, height)).collect();
    let outside = inside.par_iter().filter(|v| !**v).count();
    match policy {
        OutsidePolicy::Error if outside > 0 => Err(Error::new(ErrorCode::OutOfDomain, format!("{outside} of {n} sampled positions fall outside the {width}x{height} frame."))
            .at("/outside")
            .with_details(serde_json::json!({ "outside": outside, "generated": n, "alternatives": ["drop", "retain_marked"] }))),
        OutsidePolicy::Drop => {
            let mut p = Positions { generated: n as u64, ..Default::default() };
            let mut index = Vec::new();
            for i in 0..n {
                if inside[i] {
                    p.x.push(xs[i]);
                    p.y.push(ys[i]);
                    p.inside.push(true);
                    index.push(i as u64);
                }
            }
            p.index = if index.len() == n { None } else { Some(index) };
            Ok(p)
        }
        _ => Ok(Positions { x: xs, y: ys, inside, index: None, generated: n as u64 }),
    }
}

/// Offset of a grid within the image frame: the grid's cell `(gx, gy)`
/// maps to image coordinate `gx - shift_x`.
pub fn grid_shift(coords: Coordinates, grid_size: usize, image_size: usize) -> f64 {
    let d = grid_size as i64 - image_size as i64;
    match coords {
        Coordinates::PixelCentersV1 => d as f64 / 2.0,
        Coordinates::ArtPop012 => d.div_euclid(2) as f64,
    }
}

/// Random stream identity: draws come from block streams `(stage, keys..., block<k>)`.
#[derive(Clone, Copy)]
pub struct Draws<'a> {
    pub seed: Seed,
    pub stage: &'a str,
    pub keys: &'a [&'a str],
}

#[allow(clippy::too_many_arguments)]
pub fn sample_grid(grid: &WeightGrid, method: CategoricalMethod, count: usize, image: (usize, usize), offset: (f64, f64), coords: Coordinates, policy: OutsidePolicy, draws: Draws) -> Result<Positions> {
    let cat = Categorical::new(grid, method);
    sample_categorical(&cat, (grid.width, grid.height), count, image, offset, coords, policy, draws)
}

/// Sample positions from a prebuilt [`Categorical`] table, computing `(x, y)`
/// directly without an intermediate `cells` array.
#[allow(clippy::too_many_arguments)]
pub fn sample_categorical(cat: &Categorical, grid_shape: (usize, usize), count: usize, image: (usize, usize), offset: (f64, f64), coords: Coordinates, policy: OutsidePolicy, draws: Draws) -> Result<Positions> {
    let sx = grid_shift(coords, grid_shape.0, image.0) - offset.0;
    let sy = grid_shift(coords, grid_shape.1, image.1) - offset.1;
    let gw = grid_shape.0;
    let (mut xs, mut ys) = (mem::zeroed_f64(count), mem::zeroed_f64(count));
    par_blocks2(draws.seed, draws.stage, draws.keys, &mut xs, &mut ys, |st, cx, cy| {
        for (x, y) in cx.iter_mut().zip(cy.iter_mut()) {
            let k = cat.draw(st);
            *x = (k % gw) as f64 - sx;
            *y = (k / gw) as f64 - sy;
        }
    });
    apply_outside(xs, ys, coords, image.0, image.1, policy)
}

/// Draw one logical block `block_idx` of categorical grid positions into `xs`/`ys`.
#[allow(clippy::too_many_arguments)]
pub fn sample_categorical_block(cat: &Categorical, grid_shape: (usize, usize), image: (usize, usize), offset: (f64, f64), coords: Coordinates, draws: Draws, block_idx: usize, xs: &mut [f64], ys: &mut [f64]) {
    let sx = grid_shift(coords, grid_shape.0, image.0) - offset.0;
    let sy = grid_shift(coords, grid_shape.1, image.1) - offset.1;
    let gw = grid_shape.0;
    let block = format!("block{block_idx}");
    let mut all: Vec<&str> = Vec::with_capacity(draws.keys.len() + 1);
    all.extend_from_slice(draws.keys);
    all.push(&block);
    let mut st = draws.seed.stream(draws.stage, &all);
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        let k = cat.draw(&mut st);
        *x = (k % gw) as f64 - sx;
        *y = (k / gw) as f64 - sy;
    }
}

/// Projected Plummer positions from the 3D radius `a / sqrt(u^(-2/3) - 1)`
/// with isotropic directions (ArtPop `plummer_xy`).
pub fn sample_plummer(count: usize, scale_radius_pix: f64, image: (usize, usize), offset: (f64, f64), coords: Coordinates, policy: OutsidePolicy, draws: Draws) -> Result<Positions> {
    crate::error::require_positive(scale_radius_pix, "/scale_radius", "Plummer scale radius")?;
    let (cx, cy) = match coords {
        Coordinates::PixelCentersV1 => coords.model_center(image.0, image.1),
        Coordinates::ArtPop012 => (image.0 as f64 / 2.0, image.1 as f64 / 2.0),
    };
    let (ox, oy) = (cx + offset.0, cy + offset.1);
    let (mut xs, mut ys) = (mem::zeroed_f64(count), mem::zeroed_f64(count));
    par_blocks2(draws.seed, draws.stage, draws.keys, &mut xs, &mut ys, |st, bx, by| {
        fill_plummer(st, scale_radius_pix, ox, oy, bx, by);
    });
    apply_outside(xs, ys, coords, image.0, image.1, policy)
}

#[inline]
fn fill_plummer(st: &mut crate::rng::Stream, scale_radius_pix: f64, ox: f64, oy: f64, bx: &mut [f64], by: &mut [f64]) {
    for (x, y) in bx.iter_mut().zip(by.iter_mut()) {
        let s = st.uniform();
        // s^(-2/3) = 1 / cbrt(s^2); avoids general powf while matching to ~1 ULP.
        let r = scale_radius_pix / (1.0 / (s * s).cbrt() - 1.0).sqrt();
        let phi = st.uniform_range(0.0, std::f64::consts::TAU);
        let (sin_phi, cos_phi) = phi.sin_cos();
        // sin(acos(cos_t)) = sqrt(1 - cos_t^2), exact without acos/sin calls.
        let cos_t = 2.0 * st.uniform() - 1.0;
        let r_proj = r * (1.0 - cos_t * cos_t).max(0.0).sqrt();
        *x = r_proj * cos_phi + ox;
        *y = r_proj * sin_phi + oy;
    }
}

/// Draw one logical block `block_idx` of Plummer positions into `xs`/`ys`.
#[allow(clippy::too_many_arguments)]
pub fn sample_plummer_block(scale_radius_pix: f64, image: (usize, usize), offset: (f64, f64), coords: Coordinates, draws: Draws, block_idx: usize, xs: &mut [f64], ys: &mut [f64]) {
    let (cx, cy) = match coords {
        Coordinates::PixelCentersV1 => coords.model_center(image.0, image.1),
        Coordinates::ArtPop012 => (image.0 as f64 / 2.0, image.1 as f64 / 2.0),
    };
    let block = format!("block{block_idx}");
    let mut all: Vec<&str> = Vec::with_capacity(draws.keys.len() + 1);
    all.extend_from_slice(draws.keys);
    all.push(&block);
    let mut st = draws.seed.stream(draws.stage, &all);
    fill_plummer(&mut st, scale_radius_pix, cx + offset.0, cy + offset.1, xs, ys);
}

/// Exact King (1962) Eq. (18) cumulative integral `F(x)` for `x = (r/r_c)^2 <= x_t = (r_t/r_c)^2`.
#[inline]
fn king_cdf_unnorm(x: f64, xt: f64, inv_sqrt_1_xt: f64) -> f64 {
    (1.0 + x).ln() - 4.0 * ((1.0 + x).sqrt() - 1.0) * inv_sqrt_1_xt + x / (1.0 + xt)
}

/// Effective area factor of an elliptical King (1962) profile normalized to unit
/// central surface brightness: `total_flux = amplitude * king_effective_area(...)`.
pub fn king_effective_area(core_radius: f64, tidal_radius: f64, ellip: f64) -> f64 {
    let ratio = tidal_radius / core_radius;
    let xt = ratio * ratio;
    let inv_sqrt_1_xt = 1.0 / (1.0 + xt).sqrt();
    let norm0 = 1.0 - inv_sqrt_1_xt;
    std::f64::consts::PI * core_radius * core_radius * (1.0 - ellip) * king_cdf_unnorm(xt, xt, inv_sqrt_1_xt) / (norm0 * norm0)
}

/// Invert `F(x) = u * F(xt)` for `x in [0, xt]` using a small log-spaced bracket
/// table + bracketed Newton/bisection to ~1e-13 accuracy.
#[inline]
fn king_invert_x(u: f64, xt: f64, inv_sqrt_1_xt: f64, f_tot: f64) -> f64 {
    let target = u * f_tot;
    if target <= 0.0 {
        return 0.0;
    }
    if target >= f_tot {
        return xt;
    }
    // Initial guess via log-bisection in `s = ln(1 + x) in [0, ln(1 + xt)]`.
    let mut lo = 0.0f64;
    let mut hi = (1.0 + xt).ln();
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        let x = mid.exp_m1();
        if king_cdf_unnorm(x, xt, inv_sqrt_1_xt) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut x_lo = lo.exp_m1();
    let mut x_hi = hi.exp_m1().min(xt);
    let mut x = 0.5 * (x_lo + x_hi);
    for _ in 0..8 {
        let f = king_cdf_unnorm(x, xt, inv_sqrt_1_xt) - target;
        if f.abs() <= 1e-13 * f_tot {
            break;
        }
        if f < 0.0 {
            x_lo = x;
        } else {
            x_hi = x;
        }
        let t = 1.0 / (1.0 + x).sqrt() - inv_sqrt_1_xt;
        let df = t * t;
        let cand = if df > 1e-30 { x - f / df } else { 0.5 * (x_lo + x_hi) };
        x = if cand > x_lo && cand < x_hi { cand } else { 0.5 * (x_lo + x_hi) };
    }
    x
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_king(st: &mut crate::rng::Stream, rc: f64, rt: f64, ellip: f64, theta_rad: f64, ox: f64, oy: f64, bx: &mut [f64], by: &mut [f64]) {
    let ratio = rt / rc;
    let xt = ratio * ratio;
    let inv_sqrt_1_xt = 1.0 / (1.0 + xt).sqrt();
    let f_tot = king_cdf_unnorm(xt, xt, inv_sqrt_1_xt);
    let q = 1.0 - ellip;
    let (sin_t, cos_t) = theta_rad.sin_cos();
    for (x, y) in bx.iter_mut().zip(by.iter_mut()) {
        let u = st.uniform();
        let x2 = king_invert_x(u, xt, inv_sqrt_1_xt, f_tot);
        let r = rc * x2.sqrt();
        let phi = st.uniform_range(0.0, std::f64::consts::TAU);
        let (sin_p, cos_p) = phi.sin_cos();
        let x0 = r * cos_p;
        let y0 = r * sin_p * q;
        *x = x0 * cos_t - y0 * sin_t + ox;
        *y = x0 * sin_t + y0 * cos_t + oy;
    }
}

/// Exact continuous 2D empirical King (1962) sampling with optional ellipticity and rotation.
#[allow(clippy::too_many_arguments)]
pub fn sample_king(count: usize, core_radius_pix: f64, tidal_radius_pix: f64, ellip: f64, theta_rad: f64, image: (usize, usize), offset: (f64, f64), coords: Coordinates, policy: OutsidePolicy, draws: Draws) -> Result<Positions> {
    crate::error::require_positive(core_radius_pix, "/core_radius", "King core radius")?;
    crate::error::require_positive(tidal_radius_pix, "/tidal_radius", "King tidal radius")?;
    if tidal_radius_pix <= core_radius_pix {
        return Err(Error::invalid("/tidal_radius", "King tidal_radius must exceed core_radius."));
    }
    if !(0.0..1.0).contains(&ellip) {
        return Err(Error::invalid("/ellipticity", "Ellipticity must satisfy 0 <= ellipticity < 1."));
    }
    let (cx, cy) = coords.model_center(image.0, image.1);
    let (ox, oy) = (cx + offset.0, cy + offset.1);
    let (mut xs, mut ys) = (mem::zeroed_f64(count), mem::zeroed_f64(count));
    par_blocks2(draws.seed, draws.stage, draws.keys, &mut xs, &mut ys, |st, bx, by| {
        fill_king(st, core_radius_pix, tidal_radius_pix, ellip, theta_rad, ox, oy, bx, by);
    });
    apply_outside(xs, ys, coords, image.0, image.1, policy)
}

/// Draw one logical block `block_idx` of King positions into `xs`/`ys`.
#[allow(clippy::too_many_arguments)]
pub fn sample_king_block(core_radius_pix: f64, tidal_radius_pix: f64, ellip: f64, theta_rad: f64, image: (usize, usize), offset: (f64, f64), coords: Coordinates, draws: Draws, block_idx: usize, xs: &mut [f64], ys: &mut [f64]) {
    let (cx, cy) = coords.model_center(image.0, image.1);
    let block = format!("block{block_idx}");
    let mut all: Vec<&str> = Vec::with_capacity(draws.keys.len() + 1);
    all.extend_from_slice(draws.keys);
    all.push(&block);
    let mut st = draws.seed.stream(draws.stage, &all);
    fill_king(&mut st, core_radius_pix, tidal_radius_pix, ellip, theta_rad, cx + offset.0, cy + offset.1, xs, ys);
}

/// Draw one logical block `block_idx` of uniform positions into `xs`/`ys`.
pub fn sample_uniform_block(image: (usize, usize), coords: Coordinates, draws: Draws, block_idx: usize, xs: &mut [f64], ys: &mut [f64]) {
    let (x0, x1) = coords.frame(image.0);
    let (y0, y1) = coords.frame(image.1);
    let block = format!("block{block_idx}");
    let mut all: Vec<&str> = Vec::with_capacity(draws.keys.len() + 1);
    all.extend_from_slice(draws.keys);
    all.push(&block);
    let mut st = draws.seed.stream(draws.stage, &all);
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        *x = st.uniform_range(x0, x1);
        *y = st.uniform_range(y0, y1);
    }
}

pub fn sample_uniform(count: usize, image: (usize, usize), coords: Coordinates, draws: Draws) -> Positions {
    let (x0, x1) = coords.frame(image.0);
    let (y0, y1) = coords.frame(image.1);
    let (mut xs, mut ys) = (mem::zeroed_f64(count), mem::zeroed_f64(count));
    par_blocks2(draws.seed, draws.stage, draws.keys, &mut xs, &mut ys, |st, cx, cy| {
        for (x, y) in cx.iter_mut().zip(cy.iter_mut()) {
            *x = st.uniform_range(x0, x1);
            *y = st.uniform_range(y0, y1);
        }
    });
    let n = xs.len();
    Positions { x: xs, y: ys, inside: vec![true; n], index: None, generated: n as u64 }
}

/// Side of ArtPop's square Sérsic sampling grid: `2 ceil(r_pix * num_r_eff) + 1`.
pub fn sersic_grid_side(r_eff_pix: f64, num_r_eff: f64) -> Result<usize> {
    let half = (r_eff_pix * num_r_eff).ceil();
    if !half.is_finite() || !(0.0..=1.0e9).contains(&half) {
        return Err(Error::new(ErrorCode::ResourceLimit, "Sérsic sampling grid is unreasonably large.")
            .with_details(serde_json::json!({ "r_eff_pixels": r_eff_pix, "num_r_eff": num_r_eff })));
    }
    Ok(2 * half as usize + 1)
}

/// Angular size in arcsec of a physical length at a distance (both in pc).
pub fn angular_size_arcsec(length_pc: f64, distance_pc: f64) -> f64 {
    length_pc.atan2(distance_pc) * (180.0 / std::f64::consts::PI) * 3600.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_grid_preserves_axes() {
        // One hot cell at (x=1, y=3) on a 4x5 grid.
        let mut w = vec![0.0; 20];
        w[3 * 4 + 1] = 2.0;
        let g = WeightGrid::from_weights(4, 5, w).unwrap();
        for method in [CategoricalMethod::Cdf, CategoricalMethod::Alias] {
            let p = sample_grid(&g, method, 50, (4, 5), (0.0, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::Error, Draws { seed: Seed(1), stage: "p", keys: &[] }).unwrap();
            assert!(p.x.iter().all(|x| *x == 1.0) && p.y.iter().all(|y| *y == 3.0));
        }
    }

    #[test]
    fn invalid_grids_are_rejected() {
        assert_eq!(WeightGrid::from_weights(2, 1, vec![0.0, 0.0]).unwrap_err().code, ErrorCode::ZeroWeightGrid);
        assert_eq!(WeightGrid::from_weights(2, 1, vec![1.0, f64::NAN]).unwrap_err().code, ErrorCode::NonfiniteValue);
        assert_eq!(WeightGrid::from_weights(2, 1, vec![1.0, -1.0]).unwrap_err().code, ErrorCode::InvalidParameter);
    }

    #[test]
    fn fractional_offsets_and_outside_policy() {
        let g = WeightGrid::from_weights(5, 5, vec![1.0; 25]).unwrap();
        let p = sample_grid(&g, CategoricalMethod::Cdf, 1000, (5, 5), (0.5, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::RetainMarked, Draws { seed: Seed(2), stage: "p", keys: &[] }).unwrap();
        assert!(p.x.iter().all(|x| x.fract() == 0.5));
        // Column x = 4.5 is outside [-0.5, 4.5).
        let outside = p.x.iter().filter(|x| **x >= 4.5).count() as u64;
        assert_eq!(outside, p.outside_count());
        assert!(sample_grid(&g, CategoricalMethod::Cdf, 1000, (5, 5), (0.5, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::Error, Draws { seed: Seed(2), stage: "p", keys: &[] }).is_err());
        let d = sample_grid(&g, CategoricalMethod::Cdf, 1000, (5, 5), (0.5, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::Drop, Draws { seed: Seed(2), stage: "p", keys: &[] }).unwrap();
        assert_eq!(d.x.len() as u64 + outside, 1000);
    }

    #[test]
    fn categorical_frequencies() {
        let w = vec![1.0, 0.0, 3.0, 6.0];
        let g = WeightGrid::from_weights(4, 1, w.clone()).unwrap();
        for method in [CategoricalMethod::Cdf, CategoricalMethod::Alias] {
            let c = Categorical::new(&g, method);
            let mut st = Seed(9).stream("c", &[]);
            let mut counts = [0usize; 4];
            let n = 200_000;
            for _ in 0..n {
                counts[c.draw(&mut st)] += 1;
            }
            assert_eq!(counts[1], 0);
            for k in [0, 2, 3] {
                let p = w[k] / 10.0;
                let sd = (n as f64 * p * (1.0 - p)).sqrt();
                assert!((counts[k] as f64 - n as f64 * p).abs() < 6.0 * sd, "{method:?} {k} {counts:?}");
            }
        }
    }

    #[test]
    fn sersic_matches_astropy_value() {
        // astropy Sersic2D(amplitude=1, r_eff=5, n=1.5, x_0=0, y_0=0, ellip=0.3, theta=0.7)(3.0, -2.0)
        let m = Model::Sersic { x0: 0.0, y0: 0.0, amplitude: 1.0, r_eff: 5.0, n: 1.5, ellip: 0.3, theta: 0.7 };
        let v = m.prepare().unwrap().eval(3.0, -2.0);
        assert!((v - 0.9832393233479823).abs() < 1e-12, "{v}");
    }

    #[test]
    fn eval_row_matches_eval_and_cdf_guide_matches_binary_search() {
        for n in [0.5, 0.8, 1.0, 2.0, 4.0] {
            let m = Model::Sersic { x0: 30.0, y0: 30.0, amplitude: 2.5, r_eff: 8.0, n, ellip: 0.35, theta: 0.6 };
            let p = m.prepare().unwrap();
            let mut row = vec![0.0; 61];
            p.eval_row(17.0, &mut row);
            for (x, &v) in row.iter().enumerate() {
                let ref_v = p.eval(x as f64, 17.0);
                assert!((v - ref_v).abs() <= 1e-13 * ref_v.abs().max(1.0), "n={n} x={x}: {v} vs {ref_v}");
            }
        }
        let m = Model::Sersic { x0: 100.0, y0: 100.0, amplitude: 1.0, r_eff: 25.0, n: 1.0, ellip: 0.3, theta: 0.5 };
        let g = WeightGrid::from_model(&m, 201, 201, 1_000_000).unwrap();
        let cat = Categorical::new(&g, CategoricalMethod::Cdf);
        let Categorical::Cdf { ref cdf, total, last_positive, .. } = cat else { unreachable!() };
        let mut st_a = Seed(77).stream("cdf", &[]);
        let mut st_b = Seed(77).stream("cdf", &[]);
        for _ in 0..200_000 {
            let got = cat.draw(&mut st_a);
            let t = st_b.uniform() * total;
            let want = cdf.partition_point(|c| *c <= t).min(last_positive);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn king_model_integral_and_sampling() {
        let (rc, rt, ellip, theta) = (5.0, 50.0, 0.2, 0.4);
        let m = Model::King { x0: 60.0, y0: 60.0, amplitude: 3.0, core_radius: rc, tidal_radius: rt, ellip, theta };
        let prep = m.prepare().unwrap();
        assert!((prep.eval(60.0, 60.0) - 3.0).abs() < 1e-12);
        assert_eq!(prep.eval(60.0 + rt + 1.0, 60.0), 0.0);
        // eval_row matches eval across the full row.
        let mut row = vec![0.0; 121];
        prep.eval_row(47.0, &mut row);
        for (x, &v) in row.iter().enumerate() {
            assert!((v - prep.eval(x as f64, 47.0)).abs() <= 1e-13);
        }
        // Numerical 2D integral matches exact King (1962) analytic effective area.
        let g = WeightGrid::from_model(&m, 121, 121, 1_000_000).unwrap();
        let analytic = 3.0 * king_effective_area(rc, rt, ellip);
        assert!(((g.total - analytic) / analytic).abs() < 5e-3, "num={} analytic={}", g.total, analytic);
        // Continuous sampling respects tidal cutoff and recovers radial distribution.
        let pos = sample_king(50_000, rc, rt, 0.0, 0.0, (121, 121), (0.0, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::RetainMarked, Draws { seed: Seed(13), stage: "k", keys: &[] }).unwrap();
        let mut rs: Vec<f64> = pos.x.iter().zip(&pos.y).map(|(x, y)| (*x - 60.0).hypot(*y - 60.0)).collect();
        assert!(rs.iter().all(|&r| r <= rt + 1e-9));
        rs.sort_by(f64::total_cmp);
        let r_half = rs[rs.len() / 2];
        let xt = (rt / rc) * (rt / rc);
        let expected_r_half = rc * king_invert_x(0.5, xt, 1.0 / (1.0 + xt).sqrt(), king_cdf_unnorm(xt, xt, 1.0 / (1.0 + xt).sqrt())).sqrt();
        assert!((r_half - expected_r_half).abs() < 0.15, "r_half={r_half} expected={expected_r_half}");
    }
}
