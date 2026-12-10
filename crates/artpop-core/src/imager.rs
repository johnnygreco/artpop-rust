//! Instrument conversions and detector noise.
//!
//! Exactly one calibration path is configured per instrument: physical band
//! properties (AB flux density, effective width/wavelength, aperture,
//! efficiency) or instrumental zero points (magnitude of 1 count/s). Sky
//! surface brightness is converted per pixel by multiplying by the pixel
//! area in both paths (ArtPop 0.1.2 omits it for zero points).

use crate::error::{Error, ErrorCode, Result};
use crate::fastmath;
use crate::image::Image;
use crate::mem;
use crate::rng::{BLOCK, MAX_POISSON_MEAN, PtrsParams, Seed};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Planck constant in erg s (CODATA 2018, exact; Astropy 6 default).
pub const H_ERG_S: f64 = 6.62607015e-27;
/// AB magnitude zero point: `f_nu = 10^(-0.4 (m + 48.6))` erg/s/cm^2/Hz.
pub const AB_ZERO: f64 = 48.6;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BandProperties {
    pub name: String,
    pub dlam_angstrom: f64,
    pub lam_eff_angstrom: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Calibration {
    Physical { bands: Vec<BandProperties>, diameter_m: f64, efficiency: f64 },
    Instrumental { zero_points: Vec<(String, f64)> },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Instrument {
    pub calibration: Calibration,
    pub read_noise: f64,
    pub magnitude_system: String,
}

pub fn fnu_from_ab(mag: f64) -> f64 {
    10f64.powf((mag + AB_ZERO) / -2.5)
}

impl Instrument {
    pub fn validate(&self) -> Result<()> {
        crate::error::require_nonnegative(self.read_noise, "/instrument/read_noise_electrons", "Read noise")?;
        match &self.calibration {
            Calibration::Physical { bands, diameter_m, efficiency } => {
                crate::error::require_positive(*diameter_m, "/instrument/diameter", "Aperture diameter")?;
                crate::error::require_positive(*efficiency, "/instrument/efficiency", "Efficiency")?;
                if bands.is_empty() {
                    return Err(Error::invalid("/instrument", "A physical instrument needs at least one band."));
                }
                for b in bands {
                    crate::error::require_positive(b.dlam_angstrom, "/instrument/bands", "Band width")?;
                    crate::error::require_positive(b.lam_eff_angstrom, "/instrument/bands", "Effective wavelength")?;
                }
                if !self.magnitude_system.eq_ignore_ascii_case("AB") {
                    return Err(Error::invalid("/instrument/magnitude_system", "Physical photon-count conversion requires AB magnitudes; convert Vega/ST magnitudes first."));
                }
            }
            Calibration::Instrumental { zero_points } => {
                if zero_points.is_empty() {
                    return Err(Error::invalid("/instrument/zero_points", "At least one instrumental zero point is required."));
                }
                for (b, z) in zero_points {
                    if !z.is_finite() {
                        return Err(Error::nonfinite(&format!("/instrument/zero_points/{b}"), "Zero points must be finite."));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn bands(&self) -> Vec<String> {
        match &self.calibration {
            Calibration::Physical { bands, .. } => bands.iter().map(|b| b.name.clone()).collect(),
            Calibration::Instrumental { zero_points } => zero_points.iter().map(|z| z.0.clone()).collect(),
        }
    }

    fn missing(&self, band: &str) -> Error {
        Error::unknown_filter("/bandpass", band, &self.bands())
    }

    pub fn area_cm2(&self) -> Option<f64> {
        match &self.calibration {
            Calibration::Physical { diameter_m, .. } => {
                let r = diameter_m * 100.0 / 2.0;
                Some(std::f64::consts::PI * r * r)
            }
            _ => None,
        }
    }

    /// Counts per unit `10^(-0.4 m)`, i.e. `counts(m) = factor * 10^(-0.4 m)`.
    fn count_factor(&self, band: &str, exptime: f64) -> Result<f64> {
        match &self.calibration {
            Calibration::Physical { bands, efficiency, .. } => {
                let b = bands
                    .iter()
                    .find(|b| b.name == band)
                    .or_else(|| bands.iter().find(|b| crate::filters::bands_match(&b.name, band)))
                    .ok_or_else(|| self.missing(band))?;
                let area = self.area_cm2().unwrap();
                Ok((b.dlam_angstrom / b.lam_eff_angstrom) * fnu_from_ab(0.0) / H_ERG_S * area * exptime * efficiency)
            }
            Calibration::Instrumental { zero_points } => {
                let z = zero_points
                    .iter()
                    .find(|z| z.0 == band)
                    .or_else(|| zero_points.iter().find(|z| crate::filters::bands_match(&z.0, band)))
                    .ok_or_else(|| self.missing(band))?
                    .1;
                Ok(10f64.powf(0.4 * z) * exptime)
            }
        }
    }

    /// Expected counts for each magnitude (ArtPop `mag_to_counts`).
    pub fn mag_to_counts(&self, mags: &[f64], band: &str, exptime: f64) -> Result<Vec<f64>> {
        crate::error::require_positive(exptime, "/exposure_s", "Exposure time")?;
        let factor = self.count_factor(band, exptime)?;
        let mut out = mem::zeroed_f64(mags.len());
        out.par_chunks_mut(mem::PAR_CHUNK).zip(mags.par_chunks(mem::PAR_CHUNK)).for_each(|(o, m)| {
            fastmath::pow10_neg04_scaled_slice(m, factor, o);
        });
        Ok(out)
    }

    /// Factor `F` such that `counts(m) = F * 10^(-0.4 * m)`, validated for
    /// positive exposure time (useful for streaming deposition without
    /// materializing a full counts array).
    pub fn mag_count_scale(&self, band: &str, exptime: f64) -> Result<f64> {
        crate::error::require_positive(exptime, "/exposure_s", "Exposure time")?;
        self.count_factor(band, exptime)
    }

    /// Counts per pixel for a surface brightness in mag/arcsec^2.
    pub fn sb_to_counts_per_pixel(&self, sb: f64, band: &str, exptime: f64, pixel_scale: f64) -> Result<f64> {
        crate::error::require_positive(pixel_scale, "/pixel_scale_arcsec", "Pixel scale")?;
        Ok(self.mag_to_counts(&[sb], band, exptime)?[0] * pixel_scale * pixel_scale)
    }

    /// Factor converting counts to flux at magnitude zero point `zpt`.
    pub fn calibration_factor(&self, band: &str, exptime: f64, zpt: f64) -> Result<f64> {
        crate::error::require_positive(exptime, "/exposure_s", "Exposure time")?;
        match &self.calibration {
            Calibration::Physical { .. } => {
                // ArtPop: 10^(0.4 zpt) 10^(0.4*48.6) / ((dlam/lam)/h) / t / area / eff.
                let f = self.count_factor(band, exptime)?;
                Ok(10f64.powf(0.4 * zpt) / f)
            }
            Calibration::Instrumental { zero_points } => {
                let z = zero_points
                    .iter()
                    .find(|z| z.0 == band)
                    .or_else(|| zero_points.iter().find(|z| crate::filters::bands_match(&z.0, band)))
                    .ok_or_else(|| self.missing(band))?
                    .1;
                Ok(10f64.powf(0.4 * (zpt - z)) / exptime)
            }
        }
    }
}

/// Validate expected counts: tiny negative FFT residuals are clamped to zero
/// (relative tolerance 1e-12 of the image maximum); material negatives fail.
pub fn sanitize_expected(img: &mut Image) -> Result<u64> {
    let max = img.data.par_iter().with_min_len(mem::PAR_CHUNK).map(|v| v.abs()).reduce(|| 0.0f64, f64::max);
    let tol = 1e-12 * max.max(f64::MIN_POSITIVE);
    // Fast parallel pass; on any problem, the sequential scan below reports
    // the first offending pixel exactly as before.
    let outcome: Vec<Option<u64>> = img
        .data
        .par_chunks_mut(mem::PAR_CHUNK)
        .map(|chunk| {
            let mut clamped = 0u64;
            for v in chunk.iter_mut() {
                if !v.is_finite() || (*v < 0.0 && -*v > tol) {
                    return None;
                }
                if *v < 0.0 {
                    *v = 0.0;
                    clamped += 1;
                }
            }
            Some(clamped)
        })
        .collect();
    if let Some(total) = outcome.iter().try_fold(0u64, |acc, c| c.map(|v| acc + v)) {
        return Ok(total);
    }
    for v in &img.data {
        if !v.is_finite() {
            return Err(Error::nonfinite("/source", "Expected counts contain a non-finite value."));
        }
        if *v < 0.0 && -*v > tol {
            return Err(Error::new(ErrorCode::OutOfDomain, "Expected counts are materially negative; use a nonnegative PSF for physical observations.")
                .with_details(serde_json::json!({ "value": *v, "tolerance": tol })));
        }
    }
    Err(Error::internal("Expected-count sanitization disagreed with its own scan."))
}

/// Poisson realization of `expected + sky` plus Gaussian read noise, drawn
/// in pixel blocks from the streams `observe.shot_noise/<band>` and
/// `observe.read_noise/<band>` (deterministic for any thread count).
///
/// Shot noise and read noise are fused into one pass over memory; pixels with
/// `expected == 0.0` reuse precomputed sky PTRS/multiplication parameters.
/// Every bit of the output is identical to the two-pass `rust-v1` definition.
pub fn realize_counts(expected: &Image, sky: f64, read_noise: f64, seed: Seed, band: &str) -> Result<Image> {
    crate::error::require_nonnegative(sky, "/sky_sb_mag_arcsec2", "Sky counts")?;
    let sky_ptrs = (sky >= 10.0).then(|| PtrsParams::new_full(sky));
    let sky_enlam = (sky > 0.0 && sky < 10.0).then(|| (-sky).exp());
    let mut out = mem::zeroed_f64(expected.data.len());
    let overflow: Vec<Option<usize>> = out
        .par_chunks_mut(BLOCK)
        .zip(expected.data.par_chunks(BLOCK))
        .enumerate()
        .map(|(k, (chunk, e))| {
            let block = format!("block{k}");
            let mut st_shot = seed.stream("observe.shot_noise", &[band, &block]);
            let mut st_read = (read_noise > 0.0).then(|| seed.stream("observe.read_noise", &[band, &block]));
            let draw_shot = |st: &mut crate::rng::Stream, ev: f64| -> Option<f64> {
                let lam = ev + sky;
                if lam > MAX_POISSON_MEAN {
                    return None;
                }
                let n = if ev == 0.0 {
                    if let Some(ref sp) = sky_ptrs {
                        st.poisson_ptrs_precomputed(sp)
                    } else if let Some(enlam) = sky_enlam {
                        st.poisson_small(enlam)
                    } else {
                        0
                    }
                } else {
                    st.poisson(lam)
                };
                Some(n as f64)
            };
            if let Some(ref mut sr) = st_read {
                let pairs = chunk.len() / 2;
                for p in 0..pairs {
                    let i0 = 2 * p;
                    let i1 = i0 + 1;
                    let Some(s0) = draw_shot(&mut st_shot, e[i0]) else { return Some(k * BLOCK + i0) };
                    let Some(s1) = draw_shot(&mut st_shot, e[i1]) else { return Some(k * BLOCK + i1) };
                    let (z0, z1) = sr.normal_pair_uncached();
                    chunk[i0] = s0 + read_noise * z0;
                    chunk[i1] = s1 + read_noise * z1;
                }
                if chunk.len() % 2 == 1 {
                    let last = chunk.len() - 1;
                    let Some(s) = draw_shot(&mut st_shot, e[last]) else { return Some(k * BLOCK + last) };
                    chunk[last] = s + read_noise * sr.normal();
                }
            } else {
                for (i, (v, &ev)) in chunk.iter_mut().zip(e.iter()).enumerate() {
                    let Some(s) = draw_shot(&mut st_shot, ev) else { return Some(k * BLOCK + i) };
                    *v = s;
                }
            }
            None
        })
        .collect();
    if let Some(i) = overflow.into_iter().flatten().min() {
        return Err(Error::new(ErrorCode::ResourceLimit, "Expected counts exceed the Poisson sampler's supported range.")
            .with_details(serde_json::json!({ "mean": expected.data[i] + sky, "maximum": MAX_POISSON_MEAN })));
    }
    Ok(Image { width: expected.width, height: expected.height, data: out })
}

/// ArtPop's per-star magnitude error estimate (no PSF fitting or confusion).
pub fn magnitude_errors(counts: &[f64], sky: f64, read_noise: f64) -> Vec<f64> {
    counts
        .iter()
        .map(|c| {
            let n_s = (read_noise * read_noise + sky + c).sqrt() / c;
            2.5 * (1.0 + n_s).log10()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lsst() -> Instrument {
        let c = crate::filters::catalog();
        let bands = c
            .system_filters("LSST")
            .unwrap()
            .into_iter()
            .map(|f| BandProperties { name: f.name.clone(), dlam_angstrom: f.dlam_angstrom, lam_eff_angstrom: f.lam_eff_angstrom })
            .collect();
        Instrument { calibration: Calibration::Physical { bands, diameter_m: 2.0 / std::f64::consts::PI.sqrt(), efficiency: 1.0 }, read_noise: 0.0, magnitude_system: "AB".into() }
    }

    #[test]
    fn physical_conversion_scales_and_inverts() {
        let inst = lsst();
        assert!((inst.area_cm2().unwrap() - 1.0e4).abs() < 1e-8);
        let c1 = inst.mag_to_counts(&[20.0], "LSST_i", 60.0).unwrap()[0];
        let c2 = inst.mag_to_counts(&[20.0], "LSST_i", 120.0).unwrap()[0];
        assert!((c2 / c1 - 2.0).abs() < 1e-14);
        // Calibrated flux of a star equals 10^(0.4 (zpt - m)).
        let cal = inst.calibration_factor("LSST_i", 60.0, 27.0).unwrap();
        assert!((c1 * cal / 10f64.powf(0.4 * 7.0) - 1.0).abs() < 1e-12);
        let s1 = inst.sb_to_counts_per_pixel(21.0, "LSST_i", 60.0, 0.2).unwrap();
        let s2 = inst.sb_to_counts_per_pixel(21.0, "LSST_i", 60.0, 0.4).unwrap();
        assert!((s2 / s1 - 4.0).abs() < 1e-12);
    }

    #[test]
    fn instrumental_zero_point_scales_sky_with_pixel_area() {
        let inst = Instrument { calibration: Calibration::Instrumental { zero_points: vec![("my_i".into(), 25.0)] }, read_noise: 0.0, magnitude_system: "AB".into() };
        assert!((inst.mag_to_counts(&[25.0], "my_i", 100.0).unwrap()[0] - 100.0).abs() < 1e-12);
        let a = inst.sb_to_counts_per_pixel(21.0, "my_i", 100.0, 0.2).unwrap();
        let b = inst.sb_to_counts_per_pixel(21.0, "my_i", 100.0, 0.4).unwrap();
        assert!((b / a - 4.0).abs() < 1e-12);
        assert_eq!(inst.mag_to_counts(&[1.0], "LSST_i", 1.0).unwrap_err().code, ErrorCode::UnknownFilter);
    }

    #[test]
    fn fused_realize_counts_is_bitwise_identical_to_two_pass() {
        let mut st = Seed(42).stream("img", &[]);
        let (w, h) = (257, 257); // spans 2 blocks with odd length
        let data: Vec<f64> = (0..w * h).map(|i| if i % 3 == 0 { 0.0 } else { st.uniform() * 500.0 }).collect();
        let expected = Image::new(w, h, data).unwrap();
        for &sky in &[0.0, 3.5, 40627.39] {
            for &rn in &[0.0, 4.0] {
                let got = realize_counts(&expected, sky, rn, Seed(99), "LSST_i").unwrap();
                // Reference two-pass implementation.
                let mut want = vec![0.0; w * h];
                crate::rng::par_blocks_zip(Seed(99), "observe.shot_noise", &["LSST_i"], &mut want, &expected.data, |s, ch, e| {
                    for (v, ev) in ch.iter_mut().zip(e) {
                        *v = s.poisson(ev + sky) as f64;
                    }
                });
                if rn > 0.0 {
                    crate::rng::par_blocks(Seed(99), "observe.read_noise", &["LSST_i"], &mut want, |s, ch| {
                        for v in ch.iter_mut() {
                            *v += rn * s.normal();
                        }
                    });
                }
                assert!(got.data.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "sky={sky} rn={rn}");
            }
        }
    }
}
