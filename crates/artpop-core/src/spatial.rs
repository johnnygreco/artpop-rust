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

#[cfg(feature = "gpu")]
pub mod gpu;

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

/// Vertical density profile for 3D axisymmetric [`Model::Disk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerticalProfile {
    /// Isothermal vertical disk `sech^2(z / scale_height)` (van der Kruit & Searle 1981).
    #[default]
    Sech2,
    /// Exponential vertical disk `exp(-|z| / scale_height)`.
    Exponential,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Model {
    /// Astropy `Sersic2D` (pixel units, theta counterclockwise in radians).
    Sersic {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "half_light_radius_pixels")]
        r_eff: f64,
        #[serde(rename = "sersic_index")]
        n: f64,
        #[serde(rename = "ellipticity")]
        ellip: f64,
        #[serde(rename = "position_angle_rad")]
        theta: f64,
    },
    /// ArtPop `Plummer2D`: `A / (1 + (r/a)^2)^2`.
    Plummer {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "scale_radius_pixels")]
        scale_radius: f64,
    },
    /// Empirical King (1962) profile normalized to `amplitude` at `r = 0`, zero for `r >= tidal_radius`.
    King {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "core_radius_pixels")]
        core_radius: f64,
        #[serde(rename = "tidal_radius_pixels")]
        tidal_radius: f64,
        #[serde(rename = "ellipticity")]
        ellip: f64,
        #[serde(rename = "position_angle_rad")]
        theta: f64,
    },
    /// 3D axisymmetric exponential-radial × vertical thick disk projected at `inclination_deg`
    /// (`0` = face-on, `90` = edge-on; `theta` is major-axis PA counterclockwise from +x in radians).
    /// `amplitude` is the face-on central surface brightness (total flux `2 * pi * scale_radius^2 * amplitude` at every inclination).
    Disk {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "scale_radius_pixels")]
        scale_radius: f64,
        #[serde(rename = "scale_height_pixels")]
        scale_height: f64,
        inclination_deg: f64,
        #[serde(rename = "position_angle_rad")]
        theta: f64,
        #[serde(default)]
        vertical_profile: VerticalProfile,
    },
    /// Constant surface brightness.
    Constant { amplitude: f64 },
    /// Astropy `Ring2D`: amplitude for `r_in <= r <= r_in + width`.
    Ring {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "inner_radius_pixels")]
        r_in: f64,
        #[serde(rename = "width_pixels")]
        width: f64,
    },
    /// Circular Gaussian.
    Gaussian {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "sigma_pixels")]
        sigma: f64,
    },
    /// Exponential logarithmic-spiral disk (pixel units, `theta` counterclockwise in radians). The exact center has
    /// azimuth 0. Versions up to 0.0.9 left it to rounding, so a spiral centered on a pixel can get a new artifact ID
    /// and different sampled star positions for the same seed.
    Spiral {
        #[serde(rename = "x_pixel")]
        x0: f64,
        #[serde(rename = "y_pixel")]
        y0: f64,
        amplitude: f64,
        #[serde(rename = "scale_radius_pixels")]
        scale_radius: f64,
        arms: usize,
        pitch_deg: f64,
        arm_contrast: f64,
        #[serde(rename = "ellipticity")]
        ellip: f64,
        #[serde(rename = "position_angle_rad")]
        theta: f64,
        #[serde(default)]
        inner_taper: f64,
        #[serde(default)]
        clumpiness: f64,
        /// Optional smooth circular truncation radius in units of `scale_radius` (`0` = untapered).
        #[serde(default)]
        #[serde(rename = "num_scale_radii")]
        outer_radius: f64,
        /// Optional radius (in units of `scale_radius`) inside which spiral arm modulation smoothly fades to zero (`0` = disabled).
        #[serde(default)]
        arm_start_radius: f64,
        /// Optional arm flocculence / secondary spur branching in `[0, 1]` (`0` = smooth logarithmic arms).
        #[serde(default)]
        flocculence: f64,
    },
    /// Sum of terms (bounded expression tree, no executable code).
    Sum { terms: Vec<Model> },
}

#[derive(Clone, Copy)]
enum SersicPower {
    Half,         // n = 0.5 -> z^(1/n) = z^2
    One,          // n = 1.0 -> z^(1/n) = sqrt(z^2)
    Two,          // n = 2.0 -> z^(1/n) = sqrt(sqrt(z^2))
    Three,        // n = 3.0 -> z^(1/n) = cbrt(sqrt(z^2))
    Four,         // n = 4.0 -> z^(1/n) = sqrt(sqrt(sqrt(z^2)))
    General(f64), // 0.5 / n -> (z^2)^(0.5 / n)
}

#[derive(Clone, Copy)]
enum DiskProjection {
    FaceOn,
    EdgeOn,
    InclinedLow { inv_cos: f64, shift: f64, norm: f64 },
    InclinedHigh { inv_sin: f64, z_slope: f64, norm: f64 },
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
        half_x: f64,
        half_y: f64,
    },
    Plummer {
        x0: f64,
        y0: f64,
        amplitude: f64,
        scale_radius: f64,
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
        half_x: f64,
        half_y: f64,
    },
    Disk {
        x0: f64,
        y0: f64,
        amplitude: f64,
        scale_radius: f64,
        inv_hr: f64,
        inv_hz: f64,
        cos_t: f64,
        sin_t: f64,
        vertical_profile: VerticalProfile,
        proj: DiskProjection,
        half_x: f64,
        half_y: f64,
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
        r_out: f64,
    },
    Gaussian {
        x0: f64,
        y0: f64,
        amplitude: f64,
        sigma: f64,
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
        inv_arm_start2: f64,
        flocculence: f64,
        c_r: f64,
        s_r: f64,
        neg_s_b: f64,
        c_b: f64,
        half_x: f64,
        half_y: f64,
    },
    Sum,
}

/// Where [`PreparedModel::add_smooth_row_range`] integrates pixels: within `radius` of the center, refining cells
/// closer to it than 1.5 cell sides in `metric`.
struct Core {
    x0: f64,
    y0: f64,
    metric: [f64; 4],
    radius: f64,
    min_side: f64,
}

pub struct PreparedModel {
    kind: PreparedKind,
    children: Vec<PreparedModel>,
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
                crate::error::require_positive(*n, &format!("{path}/sersic_index"), "Sersic index")?;
                crate::error::require_positive(*r_eff, &format!("{path}/half_light_radius_pixels"), "Effective radius")?;
                if !(0.0..1.0).contains(ellip) {
                    return Err(Error::invalid(&format!("{path}/ellipticity"), "Ellipticity must satisfy 0 <= ellip < 1."));
                }
            }
            Model::Plummer { x0, y0, amplitude, scale_radius } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude)])?;
                crate::error::require_positive(*scale_radius, &format!("{path}/scale_radius_pixels"), "Scale radius")?;
            }
            Model::King { x0, y0, amplitude, core_radius, tidal_radius, ellip, theta } => {
                finite(&[
                    ("x0", *x0),
                    ("y0", *y0),
                    ("amplitude", *amplitude),
                    ("core_radius", *core_radius),
                    ("tidal_radius", *tidal_radius),
                    ("ellip", *ellip),
                    ("theta", *theta),
                ])?;
                crate::error::require_positive(*core_radius, &format!("{path}/core_radius_pixels"), "King core radius")?;
                crate::error::require_positive(*tidal_radius, &format!("{path}/tidal_radius_pixels"), "King tidal radius")?;
                if *tidal_radius <= *core_radius {
                    return Err(Error::invalid(&format!("{path}/tidal_radius_pixels"), "King tidal_radius must exceed core_radius."));
                }
                if !(0.0..1.0).contains(ellip) {
                    return Err(Error::invalid(&format!("{path}/ellipticity"), "Ellipticity must satisfy 0 <= ellip < 1."));
                }
            }
            Model::Disk { x0, y0, amplitude, scale_radius, scale_height, inclination_deg, theta, .. } => {
                finite(&[
                    ("x0", *x0),
                    ("y0", *y0),
                    ("amplitude", *amplitude),
                    ("scale_radius", *scale_radius),
                    ("scale_height", *scale_height),
                    ("inclination_deg", *inclination_deg),
                    ("theta", *theta),
                ])?;
                crate::error::require_positive(*scale_radius, &format!("{path}/scale_radius_pixels"), "Disk scale_radius")?;
                crate::error::require_positive(*scale_height, &format!("{path}/scale_height_pixels"), "Disk scale_height")?;
                if !(0.0..=90.0).contains(inclination_deg) {
                    return Err(Error::invalid(&format!("{path}/inclination_deg"), "Disk inclination_deg must lie in [0, 90]."));
                }
            }
            Model::Constant { amplitude } => finite(&[("amplitude", *amplitude)])?,
            Model::Ring { x0, y0, amplitude, r_in, width } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude)])?;
                crate::error::require_nonnegative(*r_in, &format!("{path}/inner_radius_pixels"), "Inner radius")?;
                crate::error::require_positive(*width, &format!("{path}/width_pixels"), "Ring width")?;
            }
            Model::Gaussian { x0, y0, amplitude, sigma } => {
                finite(&[("x0", *x0), ("y0", *y0), ("amplitude", *amplitude)])?;
                crate::error::require_positive(*sigma, &format!("{path}/sigma_pixels"), "Gaussian sigma")?;
            }
            Model::Spiral {
                x0,
                y0,
                amplitude,
                scale_radius,
                arms,
                pitch_deg,
                arm_contrast,
                ellip,
                theta,
                inner_taper,
                clumpiness,
                outer_radius,
                arm_start_radius,
                flocculence,
            } => {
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
                    ("arm_start_radius", *arm_start_radius),
                    ("flocculence", *flocculence),
                ])?;
                crate::error::require_positive(*scale_radius, &format!("{path}/scale_radius_pixels"), "Spiral scale_radius")?;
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
                    return Err(Error::invalid(&format!("{path}/ellipticity"), "Ellipticity must satisfy 0 <= ellip < 1."));
                }
                if *inner_taper < 0.0 {
                    return Err(Error::invalid(&format!("{path}/inner_taper"), "Spiral inner_taper must be nonnegative."));
                }
                if *clumpiness < 0.0 {
                    return Err(Error::invalid(&format!("{path}/clumpiness"), "Spiral clumpiness must be nonnegative."));
                }
                if *outer_radius < 0.0 {
                    return Err(Error::invalid(&format!("{path}/num_scale_radii"), "Spiral num_scale_radii must be nonnegative."));
                }
                if *arm_start_radius < 0.0 {
                    return Err(Error::invalid(&format!("{path}/arm_start_radius"), "Spiral arm_start_radius must be nonnegative."));
                }
                if !(0.0..=1.0).contains(flocculence) {
                    return Err(Error::invalid(&format!("{path}/flocculence"), "Spiral flocculence must lie in [0, 1]."));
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

    pub fn prepare(&self) -> Result<PreparedModel> {
        self.validate("/model", 0)?;
        self.prepare_inner()
    }

    fn prepare_inner(&self) -> Result<PreparedModel> {
        let (kind, children) = match *self {
            Model::Sersic { x0, y0, amplitude, r_eff, n, ellip, theta } => {
                let bn = crate::special::sersic_bn(n)?;
                let (s, c) = theta.sin_cos();
                let inv_r = 1.0 / r_eff;
                let q = 1.0 - ellip;
                let inv_b = 1.0 / (q * r_eff);
                let pow = if n == 1.0 {
                    SersicPower::One
                } else if n == 0.5 {
                    SersicPower::Half
                } else if n == 2.0 {
                    SersicPower::Two
                } else if n == 3.0 {
                    SersicPower::Three
                } else if n == 4.0 {
                    SersicPower::Four
                } else {
                    SersicPower::General(0.5 / n)
                };
                // Tight elliptical support containing >= 1 - 1e-8 of total Sérsic flux
                // (boundary surface brightness < 1e-10 of central peak).
                let x_cut = crate::special::gamma_p_inv(2.0 * n, 1.0 - 1e-8).unwrap_or(f64::INFINITY);
                let z_max = if x_cut.is_finite() { (x_cut / bn).powf(n) } else { f64::INFINITY };
                let (half_x, half_y) = if z_max.is_finite() {
                    let rx = z_max * r_eff;
                    (rx * (c * c + q * q * s * s).sqrt(), rx * (s * s + q * q * c * c).sqrt())
                } else {
                    (f64::INFINITY, f64::INFINITY)
                };
                (
                    PreparedKind::Sersic {
                        x0,
                        y0,
                        amplitude,
                        neg_bn: -bn,
                        c_r: c * inv_r,
                        s_r: s * inv_r,
                        neg_s_b: -s * inv_b,
                        c_b: c * inv_b,
                        pow,
                        half_x,
                        half_y,
                    },
                    Vec::new(),
                )
            }
            Model::Plummer { x0, y0, amplitude, scale_radius } => {
                (PreparedKind::Plummer { x0, y0, amplitude, scale_radius, inv_a2: 1.0 / (scale_radius * scale_radius) }, Vec::new())
            }
            Model::King { x0, y0, amplitude, core_radius, tidal_radius, ellip, theta } => {
                let (s, c) = theta.sin_cos();
                let q = 1.0 - ellip;
                let inv_r = 1.0 / core_radius;
                let inv_b = 1.0 / (q * core_radius);
                let ratio = tidal_radius / core_radius;
                let xt = ratio * ratio;
                let inv_sqrt_1_xt = 1.0 / (1.0 + xt).sqrt();
                let norm0 = 1.0 - inv_sqrt_1_xt;
                let scale = amplitude / (norm0 * norm0);
                let half_x = tidal_radius * (c * c + q * q * s * s).sqrt();
                let half_y = tidal_radius * (s * s + q * q * c * c).sqrt();
                (
                    PreparedKind::King {
                        x0,
                        y0,
                        scale,
                        inv_sqrt_1_xt,
                        xt,
                        c_r: c * inv_r,
                        s_r: s * inv_r,
                        neg_s_b: -s * inv_b,
                        c_b: c * inv_b,
                        half_x,
                        half_y,
                    },
                    Vec::new(),
                )
            }
            Model::Disk { x0, y0, amplitude, scale_radius, scale_height, inclination_deg, theta, vertical_profile } => {
                let (sin_t, cos_t) = theta.sin_cos();
                let (sin_i, cos_i) = inclination_deg.to_radians().sin_cos();
                let proj = if sin_i < 1e-6 {
                    DiskProjection::FaceOn
                } else if cos_i < 1e-6 {
                    DiskProjection::EdgeOn
                } else {
                    let tan_i = sin_i / cos_i;
                    if scale_height * tan_i <= 1.5 * scale_radius {
                        DiskProjection::InclinedLow { inv_cos: 1.0 / cos_i, shift: scale_height * tan_i, norm: amplitude / (2.0 * cos_i) }
                    } else {
                        DiskProjection::InclinedHigh {
                            inv_sin: 1.0 / sin_i,
                            z_slope: scale_radius / (scale_height * tan_i),
                            norm: amplitude * scale_radius / (2.0 * scale_height * sin_i),
                        }
                    }
                };
                let z_max = match vertical_profile {
                    VerticalProfile::Sech2 => 14.0,
                    VerticalProfile::Exponential => 24.0,
                };
                let half_maj = 24.0 * scale_radius;
                let half_min = 24.0 * scale_radius * cos_i + z_max * scale_height * sin_i;
                let half_x = half_maj * cos_t.abs() + half_min * sin_t.abs();
                let half_y = half_maj * sin_t.abs() + half_min * cos_t.abs();
                (
                    PreparedKind::Disk {
                        x0,
                        y0,
                        amplitude,
                        scale_radius,
                        inv_hr: 1.0 / scale_radius,
                        inv_hz: 1.0 / scale_height,
                        cos_t,
                        sin_t,
                        vertical_profile,
                        proj,
                        half_x,
                        half_y,
                    },
                    Vec::new(),
                )
            }
            Model::Constant { amplitude } => (PreparedKind::Constant { amplitude }, Vec::new()),
            Model::Ring { x0, y0, amplitude, r_in, width } => {
                let r_out = r_in + width;
                (PreparedKind::Ring { x0, y0, amplitude, r_in2: r_in * r_in, r_out2: r_out * r_out, r_out }, Vec::new())
            }
            Model::Gaussian { x0, y0, amplitude, sigma } => {
                (PreparedKind::Gaussian { x0, y0, amplitude, sigma, neg_inv_2s2: -0.5 / (sigma * sigma) }, Vec::new())
            }
            Model::Spiral {
                x0,
                y0,
                amplitude,
                scale_radius,
                arms,
                pitch_deg,
                arm_contrast,
                ellip,
                theta,
                inner_taper,
                clumpiness,
                outer_radius,
                arm_start_radius,
                flocculence,
            } => {
                let (s, c) = theta.sin_cos();
                let q = 1.0 - ellip;
                let inv_r = 1.0 / scale_radius;
                let inv_b = 1.0 / (q * scale_radius);
                let winding = 1.0 / pitch_deg.to_radians().tan();
                let inv_taper2 = if inner_taper > 0.0 { 1.0 / (inner_taper * inner_taper) } else { 0.0 };
                let inv_arm_start2 = if arm_start_radius > 0.0 { 1.0 / (arm_start_radius * arm_start_radius) } else { 0.0 };
                let r_bound = if outer_radius > 0.0 { outer_radius * scale_radius } else { 24.0 * scale_radius };
                let half_x = r_bound * (c * c + q * q * s * s).sqrt();
                let half_y = r_bound * (s * s + q * q * c * c).sqrt();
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
                        inv_arm_start2,
                        flocculence,
                        c_r: c * inv_r,
                        s_r: s * inv_r,
                        neg_s_b: -s * inv_b,
                        c_b: c * inv_b,
                        half_x,
                        half_y,
                    },
                    Vec::new(),
                )
            }
            Model::Sum { ref terms } => {
                let children = terms.iter().map(|t| t.prepare_inner()).collect::<Result<_>>()?;
                (PreparedKind::Sum, children)
            }
        };
        Ok(PreparedModel { kind, children })
    }

    /// Return a copy with every amplitude multiplied by `factor`.
    pub fn scaled(&self, factor: f64) -> Model {
        let mut m = self.clone();
        match &mut m {
            Model::Sersic { amplitude, .. }
            | Model::Plummer { amplitude, .. }
            | Model::King { amplitude, .. }
            | Model::Disk { amplitude, .. }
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

#[allow(clippy::excessive_precision)]
const GL16_X: [f64; 8] = [
    0.095012509837637440185,
    0.281603550779258913230,
    0.458016777657227386342,
    0.617876244402643748447,
    0.755404408355003033895,
    0.865631202387831743880,
    0.944575023073232576078,
    0.989400934991649932596,
];
#[allow(clippy::excessive_precision)]
const GL16_W: [f64; 8] = [
    0.189450610455068496285,
    0.182603415044923588867,
    0.169156519395002538189,
    0.149595988816576732081,
    0.124628971255533872052,
    0.095158511682492784810,
    0.062253523938647892863,
    0.027152459411754094852,
];

#[inline(always)]
fn eval_vertical_profile(u: f64, vp: VerticalProfile) -> f64 {
    let a = u.abs();
    match vp {
        VerticalProfile::Sech2 => {
            if a > 350.0 {
                0.0
            } else {
                let e = fastmath::exp_f64(-2.0 * a);
                let d = 1.0 + e;
                4.0 * e / (d * d)
            }
        }
        VerticalProfile::Exponential => fastmath::exp_f64(-a),
    }
}

#[inline]
fn gl16_integrate(a: f64, b: f64, f: &impl Fn(f64) -> f64) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for k in 0..8 {
        let dx = half * GL16_X[k];
        sum += GL16_W[k] * (f(mid - dx) + f(mid + dx));
    }
    sum * half
}

#[inline]
fn gl16_panels(lo: f64, hi: f64, cuts: &[f64], f: &impl Fn(f64) -> f64) -> f64 {
    let mut pts = [0.0f64; 10];
    let mut n = 0usize;
    pts[n] = lo;
    n += 1;
    for &c in cuts {
        if c.is_finite() && c > lo && c < hi && n + 1 < pts.len() {
            pts[n] = c;
            n += 1;
        }
    }
    pts[n] = hi;
    n += 1;
    for i in 1..n {
        let key = pts[i];
        let mut j = i;
        while j > 0 && pts[j - 1] > key {
            pts[j] = pts[j - 1];
            j -= 1;
        }
        pts[j] = key;
    }
    let mut sum = 0.0;
    for i in 0..n - 1 {
        let a = pts[i];
        let b = pts[i + 1];
        if b - a > 1e-13 * (1.0 + a.abs() + b.abs()) {
            sum += gl16_integrate(a, b, f);
        }
    }
    sum
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_disk_local(xm: f64, ym: f64, amplitude: f64, scale_radius: f64, inv_hr: f64, inv_hz: f64, vp: VerticalProfile, proj: DiskProjection) -> f64 {
    match proj {
        DiskProjection::FaceOn => amplitude * fastmath::exp_f64(-xm.hypot(ym) * inv_hr),
        DiskProjection::EdgeOn => {
            let xr = xm.abs() * inv_hr;
            if xr > 740.0 {
                return 0.0;
            }
            let fz = eval_vertical_profile(ym * inv_hz, vp);
            if fz == 0.0 {
                return 0.0;
            }
            amplitude * (scale_radius * inv_hz) * crate::special::x_bessel_k1(xr) * fz
        }
        DiskProjection::InclinedLow { inv_cos, shift, norm } => {
            let y0 = (ym * inv_cos).abs();
            let xm2 = xm * xm;
            let integrand = |u: f64| -> f64 {
                let fz = eval_vertical_profile(u, vp);
                let d1 = y0 - u * shift;
                let d2 = y0 + u * shift;
                let e1 = fastmath::exp_f64(-xm2.mul_add(1.0, d1 * d1).sqrt() * inv_hr);
                let e2 = fastmath::exp_f64(-xm2.mul_add(1.0, d2 * d2).sqrt() * inv_hr);
                fz * (e1 + e2)
            };
            let u_hi = match vp {
                VerticalProfile::Sech2 => 18.0,
                VerticalProfile::Exponential => 30.0,
            };
            // Split right at `u_star = |y0| / shift` (exact cusp of `|y0 - u*shift|` on minor axis `xm = 0`)
            // and bracket its radial width so GL16 achieves full precision everywhere.
            let u_star = y0 / shift;
            let w_u = (2.0 * scale_radius / shift).max(0.25);
            let cuts = [1.5, 5.0, u_star - w_u, u_star, u_star + w_u];
            norm * gl16_panels(0.0, u_hi, &cuts, &integrand)
        }
        DiskProjection::InclinedHigh { inv_sin, z_slope, norm } => {
            let xr = xm.abs() * inv_hr;
            if xr > 45.0 {
                return 0.0;
            }
            let xr2 = xr * xr;
            let z_base = ym * inv_hz * inv_sin;
            let v_max = (32.0 * (32.0 + 2.0 * xr)).sqrt();
            let integrand = |v: f64| -> f64 {
                let rad = fastmath::exp_f64(-(xr2 + v * v).sqrt());
                let fz = eval_vertical_profile(z_base - v * z_slope, vp);
                rad * fz
            };
            // Resolve both the radial peak around `v = 0` and the vertical peak/cusp around `v0 = z_base / z_slope`.
            let w_r = (2.0 + xr.sqrt()).min(v_max);
            let v0 = if z_slope > 1e-12 { z_base / z_slope } else { f64::NAN };
            let w_v = if z_slope > 1e-12 { (3.0 / z_slope).min(v_max) } else { f64::NAN };
            let cuts = [-w_r, 0.0, w_r, v0 - w_v, v0, v0 + w_v];
            norm * gl16_panels(-v_max, v_max, &cuts, &integrand)
        }
    }
}

/// Whether an offset from the model center (pixels) is zero up to rounding. The arms of a spiral meet at its center, so
/// the light there depends on an azimuth that rounding would otherwise pick. Every path uses azimuth 0 instead.
#[inline(always)]
fn at_center(dx: f64, dy: f64) -> bool {
    dx.abs() < 1e-9 && dy.abs() < 1e-9
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_spiral_uv(
    u: f64,
    v: f64,
    amplitude: f64,
    arms: f64,
    winding: f64,
    arm_contrast: f64,
    inv_taper2: f64,
    clumpiness: f64,
    outer_radius: f64,
    inv_arm_start2: f64,
    flocculence: f64,
) -> f64 {
    let r2 = u.mul_add(u, v * v);
    let r = r2.sqrt();
    if outer_radius > 0.0 && r >= outer_radius {
        return 0.0;
    }
    let phi = v.atan2(u);
    let log_r = (1.0 + 4.0 * r).ln();
    let psi = arms * (phi - winding * log_r);
    let c1 = psi.cos();
    let c2 = 2.0 * c1 * c1 - 1.0;
    let eff_contrast = if inv_arm_start2 > 0.0 { arm_contrast * (1.0 - fastmath::exp_f64(-r2 * inv_arm_start2)) } else { arm_contrast };
    let mut pattern = 0.72 * c1 + 0.28 * c2;
    if flocculence > 0.0 {
        // Deterministic secondary spur/branch & sheared flocculent wavelets along the disk.
        let psi_spur = (2.0 * arms) * (phi - 0.68 * winding * log_r) + 0.9;
        let psi_branch = (3.0 * arms) * (phi - 1.35 * winding * log_r) - 0.6;
        let shear = (2.3 * r - 4.0 * phi + 0.4).sin() * (5.0 * phi - 3.7 * winding * log_r + 1.2).cos();
        let spur = 0.50 * psi_spur.cos() + 0.30 * psi_branch.cos() + 0.40 * shear;
        pattern = (1.0 - 0.35 * flocculence) * pattern + (0.65 * flocculence) * spur;
    }
    let arm = (1.0 + eff_contrast * pattern).max(0.0);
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
        SersicPower::Three => z2.sqrt().cbrt(),
        SersicPower::Four => z2.sqrt().sqrt().sqrt(),
        SersicPower::General(half_inv_n) => z2.powf(half_inv_n),
    }
}

fn clip_bbox(x0: f64, y0: f64, half_x: f64, half_y: f64, width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let xa = if half_x.is_finite() { ((x0 - half_x).floor() as isize).clamp(0, width as isize) as usize } else { 0 };
    let xb = if half_x.is_finite() { ((x0 + half_x).ceil() as isize).saturating_add(1).clamp(0, width as isize) as usize } else { width };
    let ya = if half_y.is_finite() { ((y0 - half_y).floor() as isize).clamp(0, height as isize) as usize } else { 0 };
    let yb = if half_y.is_finite() { ((y0 + half_y).ceil() as isize).saturating_add(1).clamp(0, height as isize) as usize } else { height };
    if xa < xb && ya < yb { Some((xa, xb, ya, yb)) } else { None }
}

impl PreparedModel {
    /// Tight pixel bounding box `(x0, x1, y0, y1)` clipped to `[0, width) × [0, height)`
    /// outside which this model is zero or negligible (exact for King, Ring, and Spiral with
    /// `outer_radius > 0`; `< 1e-8` total flux tail for Sérsic, Gaussian, Disk, and untapered
    /// Spiral `outer_radius == 0` at `24 * scale_radius`; `< 1e-6` tail for Plummer).
    /// Returns `None` if the support does not intersect the frame.
    pub fn support_bbox(&self, width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
        match self.kind {
            PreparedKind::Sersic { x0, y0, half_x, half_y, .. }
            | PreparedKind::King { x0, y0, half_x, half_y, .. }
            | PreparedKind::Disk { x0, y0, half_x, half_y, .. }
            | PreparedKind::Spiral { x0, y0, half_x, half_y, .. } => clip_bbox(x0, y0, half_x, half_y, width, height),
            PreparedKind::Plummer { x0, y0, scale_radius, .. } => {
                let r = 1000.0 * scale_radius;
                clip_bbox(x0, y0, r, r, width, height)
            }
            PreparedKind::Ring { x0, y0, r_out, .. } => clip_bbox(x0, y0, r_out, r_out, width, height),
            PreparedKind::Gaussian { x0, y0, sigma, .. } => {
                let r = 9.0 * sigma;
                clip_bbox(x0, y0, r, r, width, height)
            }
            PreparedKind::Constant { .. } => {
                if width > 0 && height > 0 {
                    Some((0, width, 0, height))
                } else {
                    None
                }
            }
            PreparedKind::Sum => {
                let mut acc: Option<(usize, usize, usize, usize)> = None;
                for c in &self.children {
                    if let Some((x0, x1, y0, y1)) = c.support_bbox(width, height) {
                        acc = Some(match acc {
                            None => (x0, x1, y0, y1),
                            Some((ax0, ax1, ay0, ay1)) => (ax0.min(x0), ax1.max(x1), ay0.min(y0), ay1.max(y1)),
                        });
                    }
                }
                acc
            }
        }
    }

    #[inline(always)]
    pub fn eval(&self, x: f64, y: f64) -> f64 {
        match self.kind {
            PreparedKind::Sersic { x0, y0, amplitude, neg_bn, c_r, s_r, neg_s_b, c_b, pow, .. } => {
                let dx = x - x0;
                let dy = y - y0;
                let u = dx.mul_add(c_r, dy * s_r);
                let v = dx.mul_add(neg_s_b, dy * c_b);
                let z2 = u.mul_add(u, v * v);
                amplitude * fastmath::exp_f64(neg_bn * (sersic_z_pow(z2, pow) - 1.0))
            }
            PreparedKind::Plummer { x0, y0, amplitude, inv_a2, .. } => {
                let dx = x - x0;
                let dy = y - y0;
                let d = 1.0 + (dx * dx + dy * dy) * inv_a2;
                amplitude / (d * d)
            }
            PreparedKind::King { x0, y0, scale, inv_sqrt_1_xt, xt, c_r, s_r, neg_s_b, c_b, .. } => {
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
            PreparedKind::Disk { x0, y0, amplitude, scale_radius, inv_hr, inv_hz, cos_t, sin_t, vertical_profile, proj, .. } => {
                let dx = x - x0;
                let dy = y - y0;
                let xm = dx.mul_add(cos_t, dy * sin_t);
                let ym = (-dx).mul_add(sin_t, dy * cos_t);
                eval_disk_local(xm, ym, amplitude, scale_radius, inv_hr, inv_hz, vertical_profile, proj)
            }
            PreparedKind::Constant { amplitude } => amplitude,
            PreparedKind::Ring { x0, y0, amplitude, r_in2, r_out2, .. } => {
                let dx = x - x0;
                let dy = y - y0;
                let rr = dx * dx + dy * dy;
                if rr >= r_in2 && rr <= r_out2 { amplitude } else { 0.0 }
            }
            PreparedKind::Gaussian { x0, y0, amplitude, neg_inv_2s2, .. } => {
                let dx = x - x0;
                let dy = y - y0;
                amplitude * fastmath::exp_f64((dx * dx + dy * dy) * neg_inv_2s2)
            }
            PreparedKind::Spiral {
                x0,
                y0,
                amplitude,
                arms,
                winding,
                arm_contrast,
                inv_taper2,
                clumpiness,
                outer_radius,
                inv_arm_start2,
                flocculence,
                c_r,
                s_r,
                neg_s_b,
                c_b,
                ..
            } => {
                let dx = x - x0;
                let dy = y - y0;
                let (u, v) = if at_center(dx, dy) { (0.0, 0.0) } else { (dx.mul_add(c_r, dy * s_r), dx.mul_add(neg_s_b, dy * c_b)) };
                eval_spiral_uv(u, v, amplitude, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, inv_arm_start2, flocculence)
            }
            PreparedKind::Sum => self.children.iter().map(|c| c.eval(x, y)).sum(),
        }
    }

    /// Evaluate an entire integer row `x = 0..out.len()` at fixed `y`,
    /// hoisting all `y`-dependent terms out of the inner loop (direct overwrite,
    /// no read-modify-write or loop-carried sum dependency so LLVM vectorizes cleanly).
    #[inline]
    pub fn eval_row(&self, y: f64, out: &mut [f64]) {
        match self.kind {
            PreparedKind::Sersic { x0, y0, amplitude, neg_bn, c_r, s_r, neg_s_b, c_b, pow, .. } => {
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
                    SersicPower::Three => {
                        for (x, dst) in out.iter_mut().enumerate() {
                            let xf = x as f64;
                            let u = xf.mul_add(c_r, u0);
                            let v = xf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt().cbrt();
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
            _ => {
                out.fill(0.0);
                let _ = self.add_row_range(y, 0, out);
            }
        }
    }

    // Integrate in detector coordinates. A metric in minor-axis pixels keeps
    // refinement aligned with a rotated core. Unlike normalization after
    // sampling this preserves the flux lost at the image boundary.
    // The edge-on model is separable in its rotated frame. Integrate its
    // vertical profile analytically over the chord inside this detector
    // pixel, then integrate along the major axis. A thin ridge can otherwise
    // fall between quadrature nodes far from the center.
    fn projected_pixel(&self, dx: f64, dy: f64, c: f64, s: f64, r: f64, h: f64) -> f64 {
        let extent = match self.kind {
            PreparedKind::King { xt, .. } => xt.sqrt(),
            _ => 32.,
        };
        let mid = dx * c + dy * s;
        let half = 0.5 * (s.abs() + c.abs());
        let lo = (mid - half).max(-extent * r);
        let hi = (mid + half).min(extent * r);
        if lo >= hi || (dy * c - dx * s).abs() - half > extent * h {
            return 0.;
        }
        // Intersect x and y bounds at fixed major coordinate. If a bound
        // is parallel to the chord it was already handled by lo/hi.
        let bounds = |offset: f64, slope: f64| {
            if slope.abs() < 1e-15 {
                return (f64::NEG_INFINITY, f64::INFINITY);
            }
            let a = (offset - 0.5) / slope;
            let b = (offset + 0.5) / slope;
            (a.min(b), a.max(b))
        };
        let chord = |u: f64| {
            let (a, b) = bounds(dx - u * c, -s);
            let (d, e) = bounds(dy - u * s, c);
            let (low, high) = ((a.max(d) / h).max(-extent), (b.min(e) / h).min(extent));
            if high <= low {
                return 0.;
            }
            if let PreparedKind::Disk { proj, amplitude, vertical_profile, .. } = self.kind {
                let integral = |z: f64| match vertical_profile {
                    VerticalProfile::Exponential => -z.signum() * (-z.abs()).exp_m1(),
                    VerticalProfile::Sech2 => z.tanh(),
                };
                // Integrate physical height first. At inclination i the
                // detector minor coordinate is Y cos(i) + Z sin(i).
                // In scale units t=Y/r only one radial quadrature remains.
                let (slope, factor) = match proj {
                    DiskProjection::EdgeOn => return amplitude * r * crate::special::x_bessel_k1(u.abs() / r) * (integral(high) - integral(low)),
                    DiskProjection::InclinedLow { shift, .. } => (r / shift, r / shift),
                    DiskProjection::InclinedHigh { z_slope, .. } => (z_slope, 1.),
                    DiskProjection::FaceOn => unreachable!(),
                };
                let (z0, z1) = (low * factor, high * factor);
                let radial = |t: f64| {
                    let dz = integral(z1 - slope * t) - integral(z0 - slope * t);
                    dz * (-(u / r).hypot(t)).exp()
                };
                let cuts = [-12., -3., 0., 3., 12., z0 / slope, z1 / slope];
                return 0.5 * amplitude * r * gl16_panels(-32., 32., &cuts, &radial);
            }
            // Integrate the minor coordinate in scale units. These nodes
            // resolve the narrow ridge at every point along the major axis.
            let profile = |v: f64| match self.kind {
                PreparedKind::King { scale, inv_sqrt_1_xt, xt, .. } => {
                    let r2 = (u / r).powi(2) + v * v;
                    if r2 >= xt { 0. } else { scale * (1. / (1. + r2).sqrt() - inv_sqrt_1_xt).powi(2) }
                }
                _ => unreachable!(),
            };
            h * gl16_panels(low, high, &[-16., -4., -1., 0., 1., 4., 16.], &profile)
        };
        // Break at projected corners, the mid-plane crossings and the cusp.
        let diff = 0.5 * (c.abs() - s.abs());
        let cuts = [mid - diff, mid + diff, (dx - 0.5) / c, (dx + 0.5) / c, (dy - 0.5) / s, (dy + 0.5) / s, 0.];
        gl16_panels(lo, hi, &cuts, &chord)
    }

    /// Axes `(x0, y0, cos, sin, r, h)` of thin profiles that [`Self::projected_pixel`] integrates over every pixel.
    fn projected_axes(&self) -> Option<(f64, f64, f64, f64, f64, f64)> {
        match self.kind {
            PreparedKind::King { x0, y0, c_r, s_r, neg_s_b, c_b, .. } => {
                let minor = 1. / neg_s_b.hypot(c_b);
                let q = minor * c_r.hypot(s_r);
                let r = minor / q;
                (q < 0.08 && minor <= 6.).then_some((x0, y0, c_r * r, s_r * r, r, minor))
            }
            PreparedKind::Disk { x0, y0, scale_radius, cos_t, sin_t, proj, .. } => {
                let height = self.projected_height()?;
                (height.min(scale_radius) <= 6. && (matches!(proj, DiskProjection::EdgeOn) || height < 0.08 * scale_radius)).then_some((
                    x0,
                    y0,
                    cos_t,
                    sin_t,
                    scale_radius,
                    height,
                ))
            }
            _ => None,
        }
    }

    /// Scale of a disk along its projected minor axis (pixels).
    fn projected_height(&self) -> Option<f64> {
        let PreparedKind::Disk { scale_radius, inv_hz, proj, .. } = self.kind else { return None };
        Some(match proj {
            DiskProjection::FaceOn => scale_radius,
            DiskProjection::EdgeOn => 1. / inv_hz,
            DiskProjection::InclinedLow { inv_cos, .. } => scale_radius / inv_cos,
            DiskProjection::InclinedHigh { inv_sin, .. } => 1. / (inv_sin * inv_hz),
        })
    }

    /// Sharp central region whose pixels are integrated rather than point-sampled.
    fn core(&self) -> Option<Core> {
        let (x0, y0, minor, metric, radius) = match self.kind {
            PreparedKind::Sersic { x0, y0, c_r, s_r, neg_s_b, c_b, .. } => {
                let minor = 1.0 / neg_s_b.hypot(c_b);
                let q = minor * c_r.hypot(s_r);
                // Distances in the circularized profile, scaled to minor-axis
                // pixels. Bound the refinement work for nearly singular ellipses.
                let metric = [c_r * minor, s_r * minor, neg_s_b * minor, c_b * minor];
                return Some(Core { x0, y0, metric, radius: (8.0 / q.sqrt()).min(48.0), min_side: (minor * 1e-4).clamp(1e-20, 1e-6) });
            }
            PreparedKind::Plummer { x0, y0, scale_radius, .. } => (x0, y0, scale_radius, [0.5, 0., 0., 0.5], 12.),
            PreparedKind::Spiral { x0, y0, c_r, s_r, neg_s_b, c_b, .. } => {
                let minor = 1. / neg_s_b.hypot(c_b);
                let q = minor * c_r.hypot(s_r);
                // Winding arms need finer angular sampling than monotonic profiles.
                (x0, y0, minor, [c_r, s_r, neg_s_b, c_b].map(|x| x * minor * 0.1), (12. / q).min(128.))
            }
            PreparedKind::King { x0, y0, c_r, s_r, neg_s_b, c_b, .. } => {
                let minor = 1. / neg_s_b.hypot(c_b);
                let q = minor * c_r.hypot(s_r);
                (x0, y0, minor, [c_r, s_r, neg_s_b, c_b].map(|x| x * minor * 0.5), (12. / q).min(128.))
            }
            PreparedKind::Disk { x0, y0, scale_radius, cos_t, sin_t, .. } => {
                let height = self.projected_height()?;
                let minor = height.min(scale_radius);
                let a = 0.5 * minor / scale_radius;
                let b = 0.5 * minor / height;
                (x0, y0, minor, [a * cos_t, a * sin_t, -b * sin_t, b * cos_t], (12. * height.max(scale_radius) / minor).min(256.))
            }
            _ => return None,
        };
        (minor <= 6.0).then_some(Core { x0, y0, metric, radius, min_side: (minor * 0.1).max(1e-14) })
    }

    fn add_compact_row(&self, y: f64, start: usize, out: &mut [f64]) -> f64 {
        if let Some((x0, y0, c, s, r, h)) = self.projected_axes() {
            let mut sum = 0.;
            for (i, dst) in out.iter_mut().enumerate() {
                let value = self.projected_pixel((start + i) as f64 - x0, y - y0, c, s, r, h);
                *dst += value;
                sum += value;
            }
            return sum;
        }
        let Some(Core { x0, y0, metric, radius, min_side }) = self.core() else {
            return self.add_row_range(y, start, out);
        };
        if (y - y0).abs() > radius {
            return self.add_row_range(y, start, out);
        }
        let left = ((x0 - radius).ceil() as usize).saturating_sub(start).min(out.len());
        let right = ((x0 + radius + 1.).floor() as usize).saturating_sub(start).min(out.len());
        let mut total = self.add_row_range(y, start, &mut out[..left]) + self.add_row_range(y, start + right, &mut out[right..]);
        let eval = |dx, dy| self.eval(x0 + dx, y0 + dy);
        for (j, dst) in out[left..right].iter_mut().enumerate() {
            let dx = (start + left + j) as f64 - x0;
            let dy = y - y0;
            let value = Self::integrate_core(dx, dy, 1., min_side, metric, &eval);
            *dst += value;
            total += value;
        }
        total
    }

    /// Pixel-integrate sharp Sérsic cores when rendering smooth light.
    /// The point-evaluated model and discrete sampling grids stay unchanged.
    /// Away from the core retain the vectorizable row path.
    pub fn add_smooth_row_range(&self, y: f64, x_start: usize, out: &mut [f64]) -> f64 {
        let PreparedKind::Sersic { x0, y0, c_r, s_r, neg_s_b, c_b, amplitude, neg_bn, pow, .. } = self.kind else {
            return self.add_compact_row(y, x_start, out);
        };
        let Some(Core { metric, radius, min_side, .. }) = self.core() else { unreachable!() };
        if (y - y0).abs() > radius {
            return self.add_row_range(y, x_start, out);
        }
        let left = ((x0 - radius).ceil() as usize).saturating_sub(x_start).min(out.len());
        let right = ((x0 + radius + 1.0).floor() as usize).saturating_sub(x_start).min(out.len());
        let mut total = self.add_row_range(y, x_start, &mut out[..left]) + self.add_row_range(y, x_start + right, &mut out[right..]);
        // Work in offsets throughout. Adding subpixel displacements to a
        // large absolute coordinate can erase very compact profiles.
        let eval = |dx: f64, dy: f64| {
            let u = dx.mul_add(c_r, dy * s_r);
            let v = dx.mul_add(neg_s_b, dy * c_b);
            amplitude * fastmath::exp_f64(neg_bn * (sersic_z_pow(u.mul_add(u, v * v), pow) - 1.0))
        };
        for (j, dst) in out[left..right].iter_mut().enumerate() {
            let x = (x_start + left + j) as f64;
            let value = Self::integrate_core(x - x0, y - y0, 1.0, min_side, metric, &eval);
            *dst += value;
            total += value;
        }
        total
    }

    // Tensor-product two-point Gauss quadrature, recursively refining only
    // cells near the cusp. A fixed supersampling factor misses tiny profiles
    // between nodes and can overcount by orders of magnitude at integer centers.
    fn integrate_core(dx: f64, dy: f64, side: f64, min_side: f64, metric: [f64; 4], eval: &impl Fn(f64, f64) -> f64) -> f64 {
        let [a, b, c, d] = metric;
        let u = a * dx + b * dy;
        let v = c * dx + d * dy;
        if side > min_side && u * u + v * v < 2.25 * side * side && dx.abs().max(dy.abs()) < 64.0 * side {
            let h = side * 0.25;
            let mut integral = 0.0;
            for i in [-h, h] {
                for j in [-h, h] {
                    integral += Self::integrate_core(dx + i, dy + j, side * 0.5, min_side, metric, eval);
                }
            }
            integral
        } else {
            let h = side * (0.5 / 3.0_f64.sqrt());
            0.25 * side * side * (eval(dx - h, dy - h) + eval(dx + h, dy - h) + eval(dx - h, dy + h) + eval(dx + h, dy + h))
        }
    }

    /// Evaluate integer pixels `x = x_start..x_start + out.len()` at fixed `y`,
    /// accumulating `out[j] += val` in place (zero temporary allocations) and
    /// returning the sum of values added to `out`.
    #[inline]
    pub fn add_row_range(&self, y: f64, x_start: usize, out: &mut [f64]) -> f64 {
        let mut sum = 0.0;
        let x0_f = x_start as f64;
        match self.kind {
            PreparedKind::Sersic { x0, y0, amplitude, neg_bn, c_r, s_r, neg_s_b, c_b, pow, .. } => {
                let dy = y - y0;
                let u0 = dy * s_r + (x0_f - x0) * c_r;
                let v0 = dy * c_b + (x0_f - x0) * neg_s_b;
                match pow {
                    SersicPower::One => {
                        for (j, dst) in out.iter_mut().enumerate() {
                            let jf = j as f64;
                            let u = jf.mul_add(c_r, u0);
                            let v = jf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt();
                            let val = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                            *dst += val;
                            sum += val;
                        }
                    }
                    SersicPower::Half => {
                        for (j, dst) in out.iter_mut().enumerate() {
                            let jf = j as f64;
                            let u = jf.mul_add(c_r, u0);
                            let v = jf.mul_add(neg_s_b, v0);
                            let z2 = u.mul_add(u, v * v);
                            let val = amplitude * fastmath::exp_f64(neg_bn * (z2 - 1.0));
                            *dst += val;
                            sum += val;
                        }
                    }
                    SersicPower::Two => {
                        for (j, dst) in out.iter_mut().enumerate() {
                            let jf = j as f64;
                            let u = jf.mul_add(c_r, u0);
                            let v = jf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt().sqrt();
                            let val = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                            *dst += val;
                            sum += val;
                        }
                    }
                    SersicPower::Three => {
                        for (j, dst) in out.iter_mut().enumerate() {
                            let jf = j as f64;
                            let u = jf.mul_add(c_r, u0);
                            let v = jf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt().cbrt();
                            let val = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                            *dst += val;
                            sum += val;
                        }
                    }
                    SersicPower::Four => {
                        for (j, dst) in out.iter_mut().enumerate() {
                            let jf = j as f64;
                            let u = jf.mul_add(c_r, u0);
                            let v = jf.mul_add(neg_s_b, v0);
                            let z = u.mul_add(u, v * v).sqrt().sqrt().sqrt();
                            let val = amplitude * fastmath::exp_f64(neg_bn * (z - 1.0));
                            *dst += val;
                            sum += val;
                        }
                    }
                    SersicPower::General(half_inv_n) => {
                        for (j, dst) in out.iter_mut().enumerate() {
                            let jf = j as f64;
                            let u = jf.mul_add(c_r, u0);
                            let v = jf.mul_add(neg_s_b, v0);
                            let z2 = u.mul_add(u, v * v);
                            let val = amplitude * fastmath::exp_f64(neg_bn * (z2.powf(half_inv_n) - 1.0));
                            *dst += val;
                            sum += val;
                        }
                    }
                }
            }
            PreparedKind::Plummer { x0, y0, amplitude, inv_a2, .. } => {
                let dy = y - y0;
                let base = 1.0 + dy * dy * inv_a2;
                let dx0 = x0_f - x0;
                for (j, dst) in out.iter_mut().enumerate() {
                    let dx = dx0 + j as f64;
                    let d = dx.mul_add(dx * inv_a2, base);
                    let val = amplitude / (d * d);
                    *dst += val;
                    sum += val;
                }
            }
            PreparedKind::King { x0, y0, scale, inv_sqrt_1_xt, xt, c_r, s_r, neg_s_b, c_b, .. } => {
                let dy = y - y0;
                let u0 = dy * s_r + (x0_f - x0) * c_r;
                let v0 = dy * c_b + (x0_f - x0) * neg_s_b;
                for (j, dst) in out.iter_mut().enumerate() {
                    let jf = j as f64;
                    let u = jf.mul_add(c_r, u0);
                    let v = jf.mul_add(neg_s_b, v0);
                    let x2 = u.mul_add(u, v * v);
                    if x2 < xt {
                        let t = 1.0 / (1.0 + x2).sqrt() - inv_sqrt_1_xt;
                        let val = scale * t * t;
                        *dst += val;
                        sum += val;
                    }
                }
            }
            PreparedKind::Disk { x0, y0, amplitude, scale_radius, inv_hr, inv_hz, cos_t, sin_t, vertical_profile, proj, .. } => {
                let dy = y - y0;
                let dx0 = x0_f - x0;
                let xm0 = dx0.mul_add(cos_t, dy * sin_t);
                let ym0 = (-dx0).mul_add(sin_t, dy * cos_t);
                for (j, dst) in out.iter_mut().enumerate() {
                    let jf = j as f64;
                    let xm = jf.mul_add(cos_t, xm0);
                    let ym = jf.mul_add(-sin_t, ym0);
                    let val = eval_disk_local(xm, ym, amplitude, scale_radius, inv_hr, inv_hz, vertical_profile, proj);
                    *dst += val;
                    sum += val;
                }
            }
            PreparedKind::Constant { amplitude } => {
                for dst in out.iter_mut() {
                    *dst += amplitude;
                }
                sum = amplitude * out.len() as f64;
            }
            PreparedKind::Ring { x0, y0, amplitude, r_in2, r_out2, .. } => {
                let dy = y - y0;
                let dy2 = dy * dy;
                let dx0 = x0_f - x0;
                for (j, dst) in out.iter_mut().enumerate() {
                    let dx = dx0 + j as f64;
                    let rr = dx.mul_add(dx, dy2);
                    if rr >= r_in2 && rr <= r_out2 {
                        *dst += amplitude;
                        sum += amplitude;
                    }
                }
            }
            PreparedKind::Gaussian { x0, y0, amplitude, neg_inv_2s2, .. } => {
                let dy = y - y0;
                let y_term = dy * dy * neg_inv_2s2;
                let dx0 = x0_f - x0;
                for (j, dst) in out.iter_mut().enumerate() {
                    let dx = dx0 + j as f64;
                    let val = amplitude * fastmath::exp_f64(dx.mul_add(dx * neg_inv_2s2, y_term));
                    *dst += val;
                    sum += val;
                }
            }
            PreparedKind::Spiral {
                x0,
                y0,
                amplitude,
                arms,
                winding,
                arm_contrast,
                inv_taper2,
                clumpiness,
                outer_radius,
                inv_arm_start2,
                flocculence,
                c_r,
                s_r,
                neg_s_b,
                c_b,
                ..
            } => {
                let dy = y - y0;
                let u0 = dy * s_r + (x0_f - x0) * c_r;
                let v0 = dy * c_b + (x0_f - x0) * neg_s_b;
                for (j, dst) in out.iter_mut().enumerate() {
                    let jf = j as f64;
                    let (u, v) = if at_center(x0_f + jf - x0, dy) { (0.0, 0.0) } else { (jf.mul_add(c_r, u0), jf.mul_add(neg_s_b, v0)) };
                    let val = eval_spiral_uv(u, v, amplitude, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, inv_arm_start2, flocculence);
                    *dst += val;
                    sum += val;
                }
            }
            PreparedKind::Sum => {
                for child in &self.children {
                    sum += child.add_row_range(y, x_start, out);
                }
            }
        }
        sum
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
        return Err(Error::invalid("/width_pixels", "Grid dimensions must be positive."));
    }
    let p = (width as u64).checked_mul(height as u64).ok_or_else(|| Error::new(ErrorCode::ResourceLimit, "Grid size overflows."))?;
    if p > max_pixels {
        return Err(Error::new(ErrorCode::ResourceLimit, format!("A {width}x{height} grid ({p} cells) exceeds the configured limit of {max_pixels} cells."))
            .with_details(serde_json::json!({ "cells": p, "max_grid_pixels": max_pixels, "bytes_estimate": p.saturating_mul(8) })));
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

const MAX_GUIDE_BINS: usize = 1 << 17;

impl CategoricalMethod {
    /// Peak storage for building the sampler, excluding the input weights.
    pub fn working_bytes(self, cells: usize) -> u64 {
        let n = cells as u64;
        match self {
            Self::Cdf => n.saturating_mul(8).saturating_add(4 * (cells.clamp(1, MAX_GUIDE_BINS) as u64 + 1)),
            // Probabilities, alias indices, and the two classification stacks.
            Self::Alias => n.saturating_mul(12 + 2 * size_of::<usize>() as u64),
        }
    }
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
                let guide_bins = n.clamp(1, MAX_GUIDE_BINS); // up to 512 KiB guide table in L2/L3
                let inv_g = total / guide_bins as f64;
                let mut guide: Vec<u32> =
                    (0..guide_bins + 1).into_par_iter().with_min_len(1024).map(|k| cdf.partition_point(|c| *c <= k as f64 * inv_g) as u32).collect();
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
        OutsidePolicy::Error if outside > 0 => {
            Err(Error::new(ErrorCode::OutOfDomain, format!("{outside} of {n} sampled positions fall outside the {width}x{height} frame."))
                .at("/outside")
                .with_details(serde_json::json!({ "outside": outside, "generated": n, "alternatives": ["drop", "retain_marked"] })))
        }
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
pub fn sample_grid(
    grid: &WeightGrid,
    method: CategoricalMethod,
    count: usize,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    policy: OutsidePolicy,
    draws: Draws,
) -> Result<Positions> {
    let cat = Categorical::new(grid, method);
    sample_categorical(&cat, (grid.width, grid.height), count, image, offset, coords, policy, draws)
}

/// Sample positions from a prebuilt [`Categorical`] table, computing `(x, y)`
/// directly without an intermediate `cells` array.
#[allow(clippy::too_many_arguments)]
pub fn sample_categorical(
    cat: &Categorical,
    grid_shape: (usize, usize),
    count: usize,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    policy: OutsidePolicy,
    draws: Draws,
) -> Result<Positions> {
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
pub fn sample_categorical_block(
    cat: &Categorical,
    grid_shape: (usize, usize),
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    draws: Draws,
    block_idx: usize,
    xs: &mut [f64],
    ys: &mut [f64],
) {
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
pub fn sample_plummer(
    count: usize,
    scale_radius_pix: f64,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    policy: OutsidePolicy,
    draws: Draws,
) -> Result<Positions> {
    crate::error::require_positive(scale_radius_pix, "/scale_radius_pixels", "Plummer scale radius")?;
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
pub fn sample_plummer_block(
    scale_radius_pix: f64,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    draws: Draws,
    block_idx: usize,
    xs: &mut [f64],
    ys: &mut [f64],
) {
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
pub fn sample_king(
    count: usize,
    core_radius_pix: f64,
    tidal_radius_pix: f64,
    ellip: f64,
    theta_rad: f64,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    policy: OutsidePolicy,
    draws: Draws,
) -> Result<Positions> {
    crate::error::require_positive(core_radius_pix, "/core_radius_pixels", "King core radius")?;
    crate::error::require_positive(tidal_radius_pix, "/tidal_radius_pixels", "King tidal radius")?;
    if tidal_radius_pix <= core_radius_pix {
        return Err(Error::invalid("/tidal_radius_pixels", "King tidal_radius must exceed core_radius."));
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
pub fn sample_king_block(
    core_radius_pix: f64,
    tidal_radius_pix: f64,
    ellip: f64,
    theta_rad: f64,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    draws: Draws,
    block_idx: usize,
    xs: &mut [f64],
    ys: &mut [f64],
) {
    let (cx, cy) = coords.model_center(image.0, image.1);
    let block = format!("block{block_idx}");
    let mut all: Vec<&str> = Vec::with_capacity(draws.keys.len() + 1);
    all.extend_from_slice(draws.keys);
    all.push(&block);
    let mut st = draws.seed.stream(draws.stage, &all);
    fill_king(&mut st, core_radius_pix, tidal_radius_pix, ellip, theta_rad, cx + offset.0, cy + offset.1, xs, ys);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_disk(
    st: &mut crate::rng::Stream,
    scale_radius_pix: f64,
    scale_height_pix: f64,
    inclination_deg: f64,
    theta_rad: f64,
    vertical_profile: VerticalProfile,
    ox: f64,
    oy: f64,
    bx: &mut [f64],
    by: &mut [f64],
) {
    let (sin_i, cos_i) = inclination_deg.to_radians().sin_cos();
    let (sin_t, cos_t) = theta_rad.sin_cos();
    for (x, y) in bx.iter_mut().zip(by.iter_mut()) {
        // Exact 3D cylindrical exponential radius: R ~ Gamma(2, h_R).
        let u1 = st.uniform().max(1e-300);
        let u2 = st.uniform().max(1e-300);
        let r = -scale_radius_pix * (u1.ln() + u2.ln());
        let phi = st.uniform_range(0.0, std::f64::consts::TAU);
        let (sin_p, cos_p) = phi.sin_cos();
        // Exact vertical height inverse CDF.
        let u3 = st.uniform().clamp(1e-15, 1.0 - 1e-15);
        let z = match vertical_profile {
            VerticalProfile::Sech2 => 0.5 * scale_height_pix * (u3 / (1.0 - u3)).ln(),
            VerticalProfile::Exponential => {
                if u3 < 0.5 {
                    scale_height_pix * (2.0 * u3).ln()
                } else {
                    -scale_height_pix * (2.0 * (1.0 - u3)).ln()
                }
            }
        };
        let x_maj = r * cos_p;
        let y_min = r * sin_p * cos_i + z * sin_i;
        *x = x_maj * cos_t - y_min * sin_t + ox;
        *y = x_maj * sin_t + y_min * cos_t + oy;
    }
}

/// Exact continuous 3D axisymmetric exponential-radial × vertical thick-disk sampling
/// projected at `inclination_deg` (`0` = face-on, `90` = edge-on) and position angle `theta_rad`.
#[allow(clippy::too_many_arguments)]
pub fn sample_disk(
    count: usize,
    scale_radius_pix: f64,
    scale_height_pix: f64,
    inclination_deg: f64,
    theta_rad: f64,
    vertical_profile: VerticalProfile,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    policy: OutsidePolicy,
    draws: Draws,
) -> Result<Positions> {
    crate::error::require_positive(scale_radius_pix, "/scale_radius_pixels", "Disk scale radius")?;
    crate::error::require_positive(scale_height_pix, "/scale_height_pixels", "Disk scale height")?;
    if !(0.0..=90.0).contains(&inclination_deg) {
        return Err(Error::invalid("/inclination_deg", "Disk inclination_deg must lie in [0, 90]."));
    }
    let (cx, cy) = coords.model_center(image.0, image.1);
    let (ox, oy) = (cx + offset.0, cy + offset.1);
    let (mut xs, mut ys) = (mem::zeroed_f64(count), mem::zeroed_f64(count));
    par_blocks2(draws.seed, draws.stage, draws.keys, &mut xs, &mut ys, |st, bx, by| {
        fill_disk(st, scale_radius_pix, scale_height_pix, inclination_deg, theta_rad, vertical_profile, ox, oy, bx, by);
    });
    apply_outside(xs, ys, coords, image.0, image.1, policy)
}

/// Draw one logical block `block_idx` of projected 3D disk positions into `xs`/`ys`.
#[allow(clippy::too_many_arguments)]
pub fn sample_disk_block(
    scale_radius_pix: f64,
    scale_height_pix: f64,
    inclination_deg: f64,
    theta_rad: f64,
    vertical_profile: VerticalProfile,
    image: (usize, usize),
    offset: (f64, f64),
    coords: Coordinates,
    draws: Draws,
    block_idx: usize,
    xs: &mut [f64],
    ys: &mut [f64],
) {
    let (cx, cy) = coords.model_center(image.0, image.1);
    let block = format!("block{block_idx}");
    let mut all: Vec<&str> = Vec::with_capacity(draws.keys.len() + 1);
    all.extend_from_slice(draws.keys);
    all.push(&block);
    let mut st = draws.seed.stream(draws.stage, &all);
    fill_disk(&mut st, scale_radius_pix, scale_height_pix, inclination_deg, theta_rad, vertical_profile, cx + offset.0, cy + offset.1, xs, ys);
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
            let p = sample_grid(
                &g,
                method,
                50,
                (4, 5),
                (0.0, 0.0),
                Coordinates::PixelCentersV1,
                OutsidePolicy::Error,
                Draws { seed: Seed(1), stage: "p", keys: &[] },
            )
            .unwrap();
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
        let p = sample_grid(
            &g,
            CategoricalMethod::Cdf,
            1000,
            (5, 5),
            (0.5, 0.0),
            Coordinates::PixelCentersV1,
            OutsidePolicy::RetainMarked,
            Draws { seed: Seed(2), stage: "p", keys: &[] },
        )
        .unwrap();
        assert!(p.x.iter().all(|x| x.fract() == 0.5));
        // Column x = 4.5 is outside [-0.5, 4.5).
        let outside = p.x.iter().filter(|x| **x >= 4.5).count() as u64;
        assert_eq!(outside, p.outside_count());
        assert!(
            sample_grid(
                &g,
                CategoricalMethod::Cdf,
                1000,
                (5, 5),
                (0.5, 0.0),
                Coordinates::PixelCentersV1,
                OutsidePolicy::Error,
                Draws { seed: Seed(2), stage: "p", keys: &[] }
            )
            .is_err()
        );
        let d = sample_grid(
            &g,
            CategoricalMethod::Cdf,
            1000,
            (5, 5),
            (0.5, 0.0),
            Coordinates::PixelCentersV1,
            OutsidePolicy::Drop,
            Draws { seed: Seed(2), stage: "p", keys: &[] },
        )
        .unwrap();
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
    fn smooth_pixel_integrals_preserve_compact_flux_and_aperture_loss() {
        use std::f64::consts::PI;
        let sum = |m: Model| {
            let p = m.prepare().unwrap();
            (0..65).map(|y| p.add_smooth_row_range(y as f64, 0, &mut [0.; 65])).sum::<f64>()
        };
        for theta in [0., 0.15, 0.7, PI / 2.] {
            let king = sum(Model::King {
                x0: 32.,
                y0: 32.,
                amplitude: 1. / king_effective_area(2., 10., 0.9999),
                core_radius: 2.,
                tidal_radius: 10.,
                ellip: 0.9999,
                theta,
            });
            assert!((king - 1.).abs() < 0.001, "flattened King {theta}: {king}");
            for inclination_deg in [90., 89.999, 89.99] {
                let flux = sum(Model::Disk {
                    x0: 32.4,
                    y0: 32.49,
                    amplitude: 1. / (8. * PI),
                    scale_radius: 2.,
                    scale_height: 0.0001,
                    inclination_deg,
                    theta,
                    vertical_profile: VerticalProfile::Exponential,
                });
                assert!((flux - 1.).abs() < 0.001, "thin disk {theta} {inclination_deg} {flux}");
            }
        }
        for (dx, dy) in [(0., 0.), (0.25, -0.33), (0.5, 0.5)] {
            let (x0, y0) = (32. + dx, 32. + dy);
            for a in [0.01, 0.1, 0.326, 1.] {
                let plummer = |x0| Model::Plummer { x0, y0, amplitude: 1. / (PI * a * a), scale_radius: a };
                for (m, expected) in [(plummer(x0), 1.), (plummer(-0.5), 0.5)] {
                    let flux = sum(m);
                    assert!((flux - expected).abs() < 0.002, "Plummer {a} {dx} {dy} {flux}");
                }
                for theta in [0., 0.7] {
                    let flux = sum(Model::King {
                        x0,
                        y0,
                        amplitude: 1. / king_effective_area(a, 25. * a, 0.4),
                        core_radius: a,
                        tidal_radius: 25. * a,
                        ellip: 0.4,
                        theta,
                    });
                    assert!((flux - 1.).abs() < 0.005, "King {a} {theta} {dx} {dy} {flux}");
                    for vertical_profile in [VerticalProfile::Sech2, VerticalProfile::Exponential] {
                        let flux = sum(Model::Disk {
                            x0,
                            y0,
                            amplitude: 1. / (2. * PI * a * a),
                            scale_radius: a,
                            scale_height: a / 5.,
                            inclination_deg: 90.,
                            theta,
                            vertical_profile,
                        });
                        assert!((flux - 1.).abs() < 0.005, "disk {a} {theta} {dx} {dy} {vertical_profile:?} {flux}");
                    }
                }
            }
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
        let pos = sample_king(
            50_000,
            rc,
            rt,
            0.0,
            0.0,
            (121, 121),
            (0.0, 0.0),
            Coordinates::PixelCentersV1,
            OutsidePolicy::RetainMarked,
            Draws { seed: Seed(13), stage: "k", keys: &[] },
        )
        .unwrap();
        let mut rs: Vec<f64> = pos.x.iter().zip(&pos.y).map(|(x, y)| (*x - 60.0).hypot(*y - 60.0)).collect();
        assert!(rs.iter().all(|&r| r <= rt + 1e-9));
        rs.sort_by(f64::total_cmp);
        let r_half = rs[rs.len() / 2];
        let xt = (rt / rc) * (rt / rc);
        let expected_r_half = rc * king_invert_x(0.5, xt, 1.0 / (1.0 + xt).sqrt(), king_cdf_unnorm(xt, xt, 1.0 / (1.0 + xt).sqrt())).sqrt();
        assert!((r_half - expected_r_half).abs() < 0.15, "r_half={r_half} expected={expected_r_half}");
    }

    #[test]
    fn disk_model_flux_conservation_projection_and_sampling() {
        let (hr, hz) = (10.0, 2.0);
        let analytic_total = 2.0 * std::f64::consts::PI * hr * hr;
        // Total flux must be invariant across all inclinations from face-on (0°) to edge-on (90°),
        // and for both sech^2 and exponential vertical profiles!
        for vp in [VerticalProfile::Sech2, VerticalProfile::Exponential] {
            for &inc in &[0.0, 30.0, 60.0, 82.0, 85.0, 88.5, 90.0] {
                let m = Model::Disk {
                    x0: 150.0,
                    y0: 150.0,
                    amplitude: 1.0,
                    scale_radius: hr,
                    scale_height: hz,
                    inclination_deg: inc,
                    theta: 0.35,
                    vertical_profile: vp,
                };
                let g = WeightGrid::from_model(&m, 301, 301, 1_000_000).unwrap();
                assert!(((g.total - analytic_total) / analytic_total).abs() < 5e-3, "vp={vp:?} inc={inc}: num={} analytic={analytic_total}", g.total);
            }
        }
        // Check exact edge-on profile matches (|x|/h_R) K_1(|x|/h_R) * sech^2(y/h_z) and has constant vertical FWHM along major axis.
        let edge = Model::Disk {
            x0: 100.0,
            y0: 100.0,
            amplitude: 1.0,
            scale_radius: 15.0,
            scale_height: 2.5,
            inclination_deg: 90.0,
            theta: 0.0,
            vertical_profile: VerticalProfile::Sech2,
        }
        .prepare()
        .unwrap();
        let ratio_x0 = edge.eval(100.0, 102.5) / edge.eval(100.0, 100.0);
        let ratio_x45 = edge.eval(145.0, 102.5) / edge.eval(145.0, 100.0);
        let sech2_1 = 1.0 / (1.0f64.cosh().powi(2));
        assert!((ratio_x0 - sech2_1).abs() < 1e-12 && (ratio_x45 - sech2_1).abs() < 1e-12);
        // Continuous 3D sampling matches smooth marginal moments!
        let pos = sample_disk(
            200_000,
            hr,
            hz,
            90.0,
            0.0,
            VerticalProfile::Sech2,
            (301, 301),
            (0.0, 0.0),
            Coordinates::PixelCentersV1,
            OutsidePolicy::RetainMarked,
            Draws { seed: Seed(21), stage: "d", keys: &[] },
        )
        .unwrap();
        // For edge-on sech^2(z / h_z), E[|z|] = h_z * ln(2).
        let mean_abs_y: f64 = pos.y.iter().map(|&y| (y - 150.0).abs()).sum::<f64>() / pos.len() as f64;
        let expected_abs_y = hz * std::f64::consts::LN_2;
        assert!((mean_abs_y - expected_abs_y).abs() < 0.03, "got={mean_abs_y} want={expected_abs_y}");
        // For edge-on projected exp(-R/h_R), E[|x|] = (4/pi) * h_R.
        let mean_abs_x: f64 = pos.x.iter().map(|&x| (x - 150.0).abs()).sum::<f64>() / pos.len() as f64;
        let expected_abs_x = (4.0 / std::f64::consts::PI) * hr;
        assert!((mean_abs_x - expected_abs_x).abs() < 0.15, "got={mean_abs_x} want={expected_abs_x}");

        // Verify inclined quadrature accuracy against adaptive Gauss-Kronrod brute-force
        // line-of-sight integration on BOTH sides of the InclinedLow / InclinedHigh switch,
        // right on the minor axis (x = 0) and out in the faint wings!
        for &(hr_t, hz_t, inc_t, vp) in &[
            (20.0, 1.0, 86.0, VerticalProfile::Sech2),
            (20.0, 1.0, 88.0, VerticalProfile::Exponential),
            (10.0, 1.0, 84.0, VerticalProfile::Sech2),
            (10.0, 1.0, 86.0, VerticalProfile::Exponential),
            (15.0, 4.0, 80.0, VerticalProfile::Sech2),
            (15.0, 4.0, 80.0, VerticalProfile::Exponential),
        ] {
            let m = Model::Disk {
                x0: 0.0,
                y0: 0.0,
                amplitude: 1.0,
                scale_radius: hr_t,
                scale_height: hz_t,
                inclination_deg: inc_t,
                theta: 0.0,
                vertical_profile: vp,
            };
            let pm = m.prepare().unwrap();
            let (sin_i, cos_i) = inc_t.to_radians().sin_cos();
            let i0 = pm.eval(0.0, 0.0);
            for &(xm, ym) in &[(0.0, 0.0), (0.0, 2.0), (0.0, 6.0), (2.0, 3.0), (4.0, 5.0), (20.0, 4.0)] {
                let got = pm.eval(xm, ym);
                if got < 1e-5 * i0 {
                    continue;
                }
                let s0 = -ym * sin_i / cos_i;
                let span = (25.0 * hr_t / sin_i).max(25.0 * hz_t / cos_i).min(2000.0);
                let los = |s: f64| -> f64 {
                    let y3 = ym * cos_i - s * sin_i;
                    let z3 = ym * sin_i + s * cos_i;
                    let r = xm.hypot(y3);
                    let fz = eval_vertical_profile(z3 / hz_t, vp);
                    (-r / hr_t).exp() * fz / (2.0 * hz_t)
                };
                // Split at s = s0 (Z = 0) and s = ym * cos_i / sin_i (Y = 0) so adaptive GK15 is exact to ~1e-12.
                let s_y0 = ym * cos_i / sin_i;
                let mut pts = vec![s0 - span, s0, s0 + span];
                if s_y0 > s0 - span && s_y0 < s0 + span {
                    pts.push(s_y0);
                }
                pts.sort_by(f64::total_cmp);
                let mut want = 0.0;
                for w in pts.windows(2) {
                    if w[1] - w[0] > 1e-12 {
                        want += crate::special::integrate_gk15(&los, w[0], w[1], 1e-13 * i0, 1e-11, 25).unwrap();
                    }
                }
                let rel = ((got - want) / want).abs();
                assert!(rel < 1e-6, "hr={hr_t} hz={hz_t} inc={inc_t} vp={vp:?} ({xm},{ym}): got={got} want={want} rel={rel}");
            }
        }
    }

    #[test]
    fn spiral_center_does_not_depend_on_the_row_start() {
        for (x0, y0) in [(50.0, 50.0), (1234.0, 7.0), (50.0 + 1e-14, 50.0)] {
            for theta in [0.0, 0.4, 2.0, 4.0] {
                let m = Model::Spiral {
                    x0,
                    y0,
                    amplitude: 1.0,
                    scale_radius: 15.0,
                    arms: 3,
                    pitch_deg: 12.0,
                    arm_contrast: 0.9,
                    ellip: 0.3,
                    theta,
                    inner_taper: 0.0,
                    clumpiness: 0.0,
                    outer_radius: 0.0,
                    arm_start_radius: 0.0,
                    flocculence: 0.0,
                }
                .prepare()
                .unwrap();
                let x = x0.round() as usize;
                assert!((m.eval(x as f64, y0) - 1.9).abs() < 1e-12);
                for start in [0, 1, 13, x - 1, x] {
                    let mut row = vec![0.0; x + 5 - start];
                    m.add_row_range(y0, start, &mut row);
                    assert!((row[x - start] - 1.9).abs() < 1e-12, "x0={x0} theta={theta} start={start}: {}", row[x - start]);
                }
            }
        }
    }

    #[test]
    fn support_bbox_captures_full_flux_and_spiral_arm_start_suppresses_center() {
        let m = Model::Sersic { x0: 100.0, y0: 100.0, amplitude: 2.0, r_eff: 4.0, n: 1.5, ellip: 0.4, theta: 0.7 };
        let p = m.prepare().unwrap();
        let (x0, x1, y0, y1) = p.support_bbox(401, 401).unwrap();
        assert!((x1 - x0) < 300 && (y1 - y0) < 300, "expected tight bbox: ({x0}..{x1}, {y0}..{y1})");
        let full = WeightGrid::from_model(&m, 401, 401, 1_000_000).unwrap().total;
        let mut bbox_sum = 0.0;
        let mut row = vec![0.0; x1 - x0];
        for y in y0..y1 {
            row.fill(0.0);
            bbox_sum += p.add_row_range(y as f64, x0, &mut row);
        }
        assert!(((bbox_sum - full) / full).abs() < 1e-7, "bbox={bbox_sum} full={full}");

        // Spiral with arm_start_radius suppresses azimuthal arm contrast near the center.
        let sp = Model::Spiral {
            x0: 50.0,
            y0: 50.0,
            amplitude: 1.0,
            scale_radius: 20.0,
            arms: 2,
            pitch_deg: 18.0,
            arm_contrast: 0.85,
            ellip: 0.0,
            theta: 0.0,
            inner_taper: 0.0,
            clumpiness: 0.0,
            outer_radius: 6.0,
            arm_start_radius: 0.8,
            flocculence: 0.4,
        }
        .prepare()
        .unwrap();
        // At r = 0.05 * scale_radius (1 px), azimuthal variation should be tiny (< 2%).
        let v_a = sp.eval(51.0, 50.0);
        let v_b = sp.eval(50.0, 51.0);
        assert!(((v_a - v_b) / v_a.max(v_b)).abs() < 0.02, "v_a={v_a} v_b={v_b}");
        // At r = 2.0 * scale_radius (40 px), arm contrast should be strong.
        let vals: Vec<f64> = (0..36)
            .map(|k| {
                let a = (k as f64) * std::f64::consts::TAU / 36.0;
                sp.eval(50.0 + 40.0 * a.cos(), 50.0 + 40.0 * a.sin())
            })
            .collect();
        let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = vals.iter().copied().fold(0.0f64, f64::max);
        assert!(mx > 2.0 * mn, "expected strong arm contrast at r=2 h_R: min={mn} max={mx}");
    }
}
