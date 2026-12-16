//! Per-pixel dust extinction distributions.
//!
//! A [`DustMap`] stores, for every pixel of a frame, how a component's light is distributed over a fixed
//! set of extinction levels `A_V,k`: the fraction `f_k` of the pixel's light that sits behind a dust
//! column `A_V,k` along the line of sight. It is the light-weighted line-of-sight extinction distribution
//! of a 3-D model with stars and dust mixed, as produced by radiative-transfer or line-of-sight integration
//! codes (absorption only, no scattering).
//!
//! * A resolved star at pixel `p` draws its level from `f_k(p)` and is dimmed by `A_V,k * (A_band / A_V)`.
//! * Unresolved (smooth) light at pixel `p` is dimmed by the mean transmission
//!   `T_band(p) = sum_k f_k(p) 10^(-0.4 A_V,k A_band / A_V)`.
//!
//! Both use the same fractions, so stars and smooth light are attenuated consistently. Fractions are
//! stored as bytes that sum to exactly 255 per pixel (1/255 resolution), and only the band of rows that
//! contains dust is stored; every other pixel has all its light at the first level.

use crate::error::{Error, ErrorCode, Result};
use crate::spatial::Coordinates;

/// Number of fraction quanta per pixel.
pub const QUANTA: u32 = 255;

#[derive(Debug, Clone, PartialEq)]
pub struct DustMap {
    pub width: usize,
    pub height: usize,
    /// Extinction levels `A_V,k` in magnitudes, strictly increasing, starting at zero or above.
    pub levels: Vec<f64>,
    /// First stored row; rows outside `row_start..row_start + rows` have all light at level 0.
    pub row_start: usize,
    pub rows: usize,
    /// Fractions in quanta, layout `[row][x][level]` for the stored rows.
    pub fractions: Vec<u8>,
}

impl DustMap {
    /// Build a map from per-level light planes (`planes[k][y * width + x]` = light behind `levels[k]`).
    /// Each pixel is normalized by its total light; pixels without light get everything at level 0.
    pub fn from_light_planes(width: usize, height: usize, levels: &[f64], planes: &[&[f64]]) -> Result<DustMap> {
        check_levels(levels)?;
        if planes.len() != levels.len() {
            return Err(Error::new(
                ErrorCode::ShapeMismatch,
                format!("Give one light plane per extinction level ({} levels, {} planes).", levels.len(), planes.len()),
            ));
        }
        let n = width.checked_mul(height).ok_or_else(|| Error::invalid("", "Dust map is too large."))?;
        if planes.iter().any(|p| p.len() != n) {
            return Err(Error::new(ErrorCode::ShapeMismatch, format!("Every light plane must have width * height = {n} values.")));
        }
        for (k, p) in planes.iter().enumerate() {
            if p.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err(Error::invalid(&format!("/{k}"), "Light planes must be finite and non-negative."));
            }
        }
        let nl = levels.len();
        // Rows that hold any light behind a non-zero level.
        let dusty_row = |y: usize| (y * width..(y + 1) * width).any(|i| planes[1..].iter().any(|p| p[i] > 0.0));
        let first = (0..height).find(|&y| dusty_row(y));
        let (row_start, rows) = match first {
            None => (0, 0),
            Some(y0) => {
                let y1 = (0..height).rev().find(|&y| dusty_row(y)).unwrap();
                (y0, y1 - y0 + 1)
            }
        };
        let mut fractions = vec![0u8; rows * width * nl];
        let mut f = vec![0.0f64; nl];
        for r in 0..rows {
            for x in 0..width {
                let i = (row_start + r) * width + x;
                for (k, p) in planes.iter().enumerate() {
                    f[k] = p[i];
                }
                let dst = &mut fractions[(r * width + x) * nl..(r * width + x + 1) * nl];
                quantize_into(&f, dst);
            }
        }
        Ok(DustMap { width, height, levels: levels.to_vec(), row_start, rows, fractions })
    }

    /// Rebuild from stored parts (validates shape and per-pixel sums).
    pub fn from_parts(width: usize, height: usize, levels: Vec<f64>, row_start: usize, rows: usize, fractions: Vec<u8>) -> Result<DustMap> {
        check_levels(&levels)?;
        let nl = levels.len();
        if row_start + rows > height || fractions.len() != rows * width * nl {
            return Err(Error::new(ErrorCode::DataCorrupt, "Dust map fractions do not match its shape."));
        }
        if fractions.chunks_exact(nl).any(|px| px.iter().map(|&q| q as u32).sum::<u32>() != QUANTA) {
            return Err(Error::new(ErrorCode::DataCorrupt, "Dust map fractions must sum to 255 in every pixel."));
        }
        Ok(DustMap { width, height, levels, row_start, rows, fractions })
    }

    /// Pixel holding the continuous position `(x, y)`, if inside the frame.
    pub fn pixel_of(&self, coords: Coordinates, x: f64, y: f64) -> Option<(usize, usize)> {
        // The renderer's binning rule, so a star reads the dust of the pixel it lands in.
        crate::image::pixel_cell(coords, self.width, self.height, x, y)
    }

    /// Stored fractions of a pixel, or `None` when all its light is at level 0.
    #[inline]
    pub fn pixel(&self, ix: usize, iy: usize) -> Option<&[u8]> {
        if iy < self.row_start || iy >= self.row_start + self.rows {
            return None;
        }
        let nl = self.levels.len();
        let i = ((iy - self.row_start) * self.width + ix) * nl;
        Some(&self.fractions[i..i + nl])
    }

    /// Level drawn for a uniform deviate `u` in `[0, 1)` at a pixel (level 0 outside the frame).
    #[inline]
    pub fn draw_level(&self, pixel: Option<(usize, usize)>, u: f64) -> usize {
        let Some(fr) = pixel.and_then(|(ix, iy)| self.pixel(ix, iy)) else {
            return 0;
        };
        let target = (u * QUANTA as f64) as u32;
        let mut acc = 0u32;
        for (k, &q) in fr.iter().enumerate() {
            acc += q as u32;
            if target < acc {
                return k;
            }
        }
        fr.len() - 1
    }

    /// Per-level transmission for a band with extinction ratio `A_band / A_V`.
    pub fn transmissions(&self, ratio: f64) -> Vec<f64> {
        self.levels.iter().map(|a| 10f64.powf(-0.4 * a * ratio)).collect()
    }

    /// Mean transmission of a pixel given per-level transmissions from [`DustMap::transmissions`].
    #[inline]
    pub fn pixel_transmission(&self, ix: usize, iy: usize, trans: &[f64]) -> f64 {
        match self.pixel(ix, iy) {
            None => trans[0],
            Some(fr) => fr.iter().zip(trans).map(|(&q, t)| q as f64 * t).sum::<f64>() / QUANTA as f64,
        }
    }

    /// Light-weighted mean `A_V` of a pixel.
    pub fn pixel_mean_av(&self, ix: usize, iy: usize) -> f64 {
        match self.pixel(ix, iy) {
            None => self.levels[0],
            Some(fr) => fr.iter().zip(&self.levels).map(|(&q, a)| q as f64 * a).sum::<f64>() / QUANTA as f64,
        }
    }
}

fn check_levels(levels: &[f64]) -> Result<()> {
    if levels.len() < 2 || levels.len() > 64 {
        return Err(Error::invalid("/av_levels", "Give between 2 and 64 extinction levels."));
    }
    if levels.iter().any(|a| !a.is_finite() || *a < 0.0) || levels.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::invalid("/av_levels", "Extinction levels must be finite, non-negative and strictly increasing."));
    }
    Ok(())
}

/// Largest-remainder quantization of non-negative weights into bytes summing to [`QUANTA`].
pub fn quantize_into(w: &[f64], out: &mut [u8]) {
    let total: f64 = w.iter().sum();
    out.fill(0);
    if !(total > 0.0) {
        out[0] = QUANTA as u8;
        return;
    }
    let mut used = 0u32;
    let mut rem: Vec<(f64, usize)> = Vec::with_capacity(w.len());
    for (k, &v) in w.iter().enumerate() {
        let exact = v / total * QUANTA as f64;
        let q = exact.floor() as u32;
        out[k] = q as u8;
        used += q;
        rem.push((exact - q as f64, k));
    }
    // Ties go to the lower level, so the result is deterministic.
    rem.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, k) in rem.iter().take((QUANTA - used) as usize) {
        out[k] += 1;
    }
}

/// Uniform deviate in `[0, 1)` for star `index` under `seed`: a stateless hash, so any star's draw can be
/// reproduced without replaying the others (rendering streams stars in parallel blocks).
#[inline]
pub fn star_uniform(seed: u64, index: u64) -> f64 {
    let mut z = seed ^ 0x6475_7374_6d61_7031 ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Cardelli, Clayton & Mathis (1989) `A_lambda / A_V` for wavelength `lambda_angstrom`, valid 0.125-3.5 um
/// (infrared, optical/near-infrared and ultraviolet branches; the far-UV branch is not included).
pub fn ccm89(lambda_angstrom: f64, r_v: f64) -> Result<f64> {
    let x = 1.0e4 / lambda_angstrom;
    if !(0.3..=8.0).contains(&x) {
        return Err(Error::invalid("/extinction_law", format!("CCM89 covers 1250-33333 Angstrom; got {lambda_angstrom:.0} Angstrom.")));
    }
    let (a, b) = if x < 1.1 {
        (0.574 * x.powf(1.61), -0.527 * x.powf(1.61))
    } else if x < 3.3 {
        let y = x - 1.82;
        let a = 1.0 + 0.17699 * y - 0.50447 * y.powi(2) - 0.02427 * y.powi(3) + 0.72085 * y.powi(4) + 0.01979 * y.powi(5) - 0.77530 * y.powi(6)
            + 0.32999 * y.powi(7);
        let b = 1.41338 * y + 2.28305 * y.powi(2) + 1.07233 * y.powi(3) - 5.38434 * y.powi(4) - 0.62251 * y.powi(5) + 5.30260 * y.powi(6) - 2.09002 * y.powi(7);
        (a, b)
    } else {
        let (fa, fb) = if x >= 5.9 {
            let d = x - 5.9;
            (-0.04473 * d * d - 0.009779 * d.powi(3), 0.2130 * d * d + 0.1207 * d.powi(3))
        } else {
            (0.0, 0.0)
        };
        (1.752 - 0.316 * x - 0.104 / ((x - 4.67).powi(2) + 0.341) + fa, -3.090 + 1.825 * x + 1.206 / ((x - 4.62).powi(2) + 0.263) + fb)
    };
    Ok(a + b / r_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map_2x2() -> DustMap {
        // pixel (0,0): no light behind dust; (1,0): half behind A_V=2; (0,1): all behind A_V=2; (1,1): empty.
        let levels = [0.0, 2.0];
        let p0 = [1.0, 1.0, 0.0, 0.0];
        let p1 = [0.0, 1.0, 3.0, 0.0];
        DustMap::from_light_planes(2, 2, &levels, &[&p0, &p1]).unwrap()
    }

    #[test]
    fn fractions_sum_and_rows() {
        let m = map_2x2();
        assert_eq!((m.row_start, m.rows), (0, 2));
        assert_eq!(m.pixel(0, 0).unwrap(), &[255, 0]);
        assert_eq!(m.pixel(1, 0).unwrap(), &[128, 127]);
        assert_eq!(m.pixel(0, 1).unwrap(), &[0, 255]);
        assert_eq!(m.pixel(1, 1).unwrap(), &[255, 0]);
        let back = DustMap::from_parts(2, 2, m.levels.clone(), m.row_start, m.rows, m.fractions.clone()).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn rows_without_dust_are_not_stored() {
        let levels = [0.0, 1.0];
        let p0 = [1.0; 12];
        let mut p1 = [0.0; 12];
        p1[5] = 1.0; // row 1 of a 4x3 frame
        let m = DustMap::from_light_planes(4, 3, &levels, &[&p0, &p1]).unwrap();
        assert_eq!((m.row_start, m.rows), (1, 1));
        assert!(m.pixel(0, 0).is_none());
        assert_eq!(m.pixel_transmission(0, 2, &m.transmissions(1.0)), 1.0);
    }

    #[test]
    fn star_draws_match_smooth_transmission() {
        let m = map_2x2();
        let trans = m.transmissions(0.5);
        let n = 200_000u64;
        let mean: f64 = (0..n).map(|i| trans[m.draw_level(Some((1, 0)), star_uniform(7, i))]).sum::<f64>() / n as f64;
        let expect = m.pixel_transmission(1, 0, &trans);
        assert!((mean - expect).abs() < 3e-3, "{mean} vs {expect}");
        assert_eq!(m.draw_level(Some((0, 1)), 0.999), 1);
        assert_eq!(m.draw_level(None, 0.999), 0);
    }

    #[test]
    fn pixel_of_follows_coordinates() {
        let m = map_2x2();
        assert_eq!(m.pixel_of(Coordinates::PixelCentersV1, -0.4, 0.6), Some((0, 1)));
        assert_eq!(m.pixel_of(Coordinates::ArtPop012, 0.4, 0.6), Some((0, 1)));
        assert_eq!(m.pixel_of(Coordinates::ArtPop012, 0.4, 1.6), None); // not deposited by the legacy binner either
        assert_eq!(m.pixel_of(Coordinates::PixelCentersV1, 1.6, 0.0), None);
        // ArtPop 0.1.2 bins like fast-histogram: on a 5x5 frame a star at (1.8, 1) lands in, and reads dust from,
        // column 2 (review case).
        let m5 = DustMap::from_parts(5, 5, vec![0.0, 1.0], 0, 0, vec![]).unwrap();
        assert_eq!(m5.pixel_of(Coordinates::ArtPop012, 1.8, 1.0), Some((2, 1)));
        assert_eq!(m5.pixel_of(Coordinates::ArtPop012, 1.8, 1.0), crate::image::pixel_cell(Coordinates::ArtPop012, 5, 5, 1.8, 1.0));
    }

    #[test]
    fn ccm89_matches_published_values() {
        // V band (5500 A) is 1 by construction; 2.2 um (K) ~ 0.114 for R_V = 3.1.
        assert!((ccm89(5494.5, 3.1).unwrap() - 1.0).abs() < 0.01);
        assert!((ccm89(22000.0, 3.1).unwrap() - 0.114).abs() < 0.005);
        assert!(ccm89(500.0, 3.1).is_err());
    }

    #[test]
    fn invalid_levels_rejected() {
        let p = [1.0];
        assert!(DustMap::from_light_planes(1, 1, &[1.0, 0.5], &[&p, &p]).is_err());
        assert!(DustMap::from_light_planes(1, 1, &[0.0], &[&p]).is_err());
    }
}
