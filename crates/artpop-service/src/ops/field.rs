//! Optional sky context for a simulation. The retained target
//! stays reusable. The observation records the field recipe and any CSV digest.
use super::catalog::{CatalogRequest, CatalogSource, SceneCsv};
use super::image::{SmoothBackend, SmoothUnits, render_smooth_components};
use super::simulate::ObservationSpec;
use crate::{Ctx, codec::SourceData, store::Store, types::Geometry};
use artpop_core::{
    error::{Error, ErrorCode, Result},
    filters::find_band,
    image::{Image, InvalidPolicy},
    rng::{Seed, Stream},
    spatial::OutsidePolicy,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldPreset {
    /// Sparse foreground stars and many faint background galaxies.
    Deep,
    /// Dense stellar sightline with patchy extinction.
    Galactic,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldSpec {
    /// Illustrative priors only. With no preset, unspecified densities and extinction are zero.
    pub preset: Option<FieldPreset>,
    /// Optional independent seed. Defaults to execution.seed for generated fields.
    pub seed: Option<u64>,
    pub stars_per_arcmin2: Option<f64>,
    pub galaxies_per_arcmin2: Option<f64>,
    /// Bright and faint AB magnitudes at 750 nm. These bound the generated stars.
    pub star_mag_range: Option<[f64; 2]>,
    /// Bright and faint AB magnitudes at 750 nm for generated galaxies.
    pub galaxy_mag_range: Option<[f64; 2]>,
    /// Mean additional foreground extinction in V magnitudes across the image.
    pub dust_av: Option<f64>,
    /// Largest angular scale of fluctuations. Defaults to one third of the short side.
    pub dust_scale_arcsec: Option<f64>,
    /// Observed AB stars and galaxies in the same pixel coordinates as the target.
    /// Can be combined with generated objects. All objects lie behind the screen.
    pub csv: Option<SceneCsv>,
}

pub(super) struct Field {
    pub info: Value,
    seed: Seed,
    stars: usize,
    star_range: [f64; 2],
    waves: Vec<f64>,
    catalogs: Vec<SourceData>,
    av: Vec<f32>,
}

fn limit(msg: &str) -> Error {
    Error::new(ErrorCode::ResourceLimit, msg).at("/field")
}

impl FieldSpec {
    pub(super) fn prepare(
        mut self,
        ctx: &Ctx,
        g: &Geometry,
        obs: &[ObservationSpec],
        telescope: Option<&Value>,
        validate_only: bool,
        available_bytes: u64,
    ) -> Result<Field> {
        let (stars, galaxies, stellar_range, extinction) = match self.preset {
            Some(FieldPreset::Deep) => (4., 85., [15., 25.], 0.),
            Some(FieldPreset::Galactic) => (350., 0., [12., 23.], 0.6),
            None => (0., 0., [15., 25.], 0.),
        };
        let sr = self.star_mag_range.unwrap_or(stellar_range);
        let gr = self.galaxy_mag_range.unwrap_or([20., 28.]);
        for (path, [bright, faint]) in [("/field/star_mag_range", sr), ("/field/galaxy_mag_range", gr)] {
            if !(-20. <= bright && bright < faint && faint <= 60.) {
                return Err(Error::invalid(path, "Require -20 ≤ bright < faint ≤ 60 AB mag."));
            }
        }
        let scale = g.pixel_scale("/source/geometry")?;
        let area = g.width as f64 * g.height as f64 * (scale / 60.).powi(2);
        let count = |value: f64, path: &str| -> Result<usize> {
            if !(value >= 0. && area.is_finite()) {
                return Err(Error::invalid(path, "Require a finite field area and nonnegative surface density."));
            }
            Ok((area * value).round() as usize)
        };
        let stars_density = self.stars_per_arcmin2.unwrap_or(stars);
        let galaxy_density = self.galaxies_per_arcmin2.unwrap_or(galaxies);
        let stars = count(stars_density, "/field/stars_per_arcmin2")?;
        let galaxies = count(galaxy_density, "/field/galaxies_per_arcmin2")?;
        let total = (stars as u64).saturating_add(galaxies as u64);
        if total > ctx.exec.max_stars || galaxies > ctx.config().limits.max_inline_values {
            return Err(limit("Field exceeds max_stars or the generated galaxy limit. Reduce the density or field area."));
        }
        let av = self.dust_av.unwrap_or(extinction);
        let cell = self.dust_scale_arcsec.map_or(g.width.min(g.height) as f64 / 3., |v| v / scale);
        if !(0.0..=30.).contains(&av) {
            return Err(Error::invalid("/field/dust_av", "Mean V extinction must be in [0,30] mag."));
        }
        if !(cell > 0. && cell.is_finite()) || (self.dust_scale_arcsec.is_some() && (av == 0. || cell < 1.)) {
            return Err(Error::invalid("/field/dust_scale_arcsec", "Use a positive dust_av and an angular scale of at least one pixel."));
        }
        let synthetic = stars_density > 0. || galaxy_density > 0. || av > 0.;
        if !synthetic && self.csv.is_none() {
            return Err(Error::invalid("/field", "Supply a preset, positive object density, dust_av or an observed CSV."));
        }
        let pixels = (g.width * g.height) as u64;
        let dust_bytes = if av > 0. { 4 * pixels + 16 * (g.width as u64 + 2) } else { 0 };
        let galaxy_bytes = (galaxies as u64).saturating_mul(super::catalog::CatalogCost::row_bytes(obs.len() as u64, true));
        if dust_bytes.saturating_add(galaxy_bytes) > available_bytes || (av > 0. && pixels > ctx.exec.max_grid_pixels) {
            return Err(limit("Screen or generated galaxy storage exceeds max_memory_bytes or max_grid_pixels."));
        }
        if galaxies > 0 {
            for (i, band) in obs.iter().enumerate() {
                if obs[..i].iter().any(|b| artpop_core::filters::bands_match(&b.bandpass, &band.bandpass)) {
                    return Err(Error::invalid(
                        &format!("/observations/{i}/bandpass"),
                        "Generated galaxy catalogs require distinct filters, including aliases.",
                    ));
                }
            }
        }
        let waves = if synthetic {
            obs.iter()
                .enumerate()
                .map(|(i, o)| {
                    telescope
                        .and_then(|t| t["bands"][i]["pivot_nm"].as_f64())
                        .or_else(|| artpop_core::filters::catalog().get(&o.bandpass).map(|f| f.lam_eff_angstrom / 10.))
                        .or_else(|| artpop_io::preview::filter_wavelength_um(&o.bandpass).map(|u| u * 1000.))
                        .filter(|w| (100.0..=30000.).contains(w))
                        .ok_or_else(|| {
                            Error::invalid(
                                &format!("/observations/{i}/bandpass"),
                                "Generated field colors require a known filter. Use field.csv for custom bands.",
                            )
                        })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![]
        };
        let mut catalogs = vec![];
        let mut storage = dust_bytes.saturating_add(galaxy_bytes);
        if let Some(csv) = self.csv.take() {
            let (c, cost) = catalog_request(g, None, Some(csv))
                .scan(ctx, ctx.exec.max_stars - total, available_bytes.saturating_sub(storage), validate_only, false)
                .map_err(|e| e.under("/field"))?;
            for o in obs {
                if find_band(&c.bands, &o.bandpass).is_none() {
                    return Err(Error::unknown_filter("/field/csv/magnitude_columns", &o.bandpass, &c.bands));
                }
            }
            let extra = if cost.points == 0 { 0 } else { 8 * pixels * obs.len() as u64 };
            storage = storage.saturating_add(extra).saturating_add(cost.bytes);
            if storage > available_bytes {
                return Err(limit("Field CSV working planes exceed max_memory_bytes."));
            }
            catalogs.push(c);
        }
        let seed = match self.seed {
            Some(s) => Seed(s),
            None if !synthetic => Seed(0),
            None => ctx.seed()?,
        };
        let info = json!({
            "model": "field-v1", "settings": self, "area_arcmin2": area,
            "stars": stars, "galaxies": galaxies, "star_mag_range": sr,
            "galaxy_mag_range": gr, "dust_av": av, "dust_scale_arcsec": cell.max(1.) * scale,
            "wavelengths_nm": waves, "working_bytes_estimate": storage,
            "seed": synthetic.then(|| seed.to_hex()),
            "csv": catalogs.first().map(|s| &s.provenance)
        });
        if synthetic && !validate_only {
            ctx.warn(
                "ILLUSTRATIVE_FIELD",
                "Generated field counts, colors, galaxy sizes and extinction are illustrative. Use field.csv for measured AB photometry.",
            );
            if galaxies > 0 {
                let mut rng = seed.stream("field-galaxies-v1", &[]);
                let rows = (0..galaxies).map(|_| galaxy(&mut rng, g, obs, &waves, gr)).collect();
                catalogs.push(catalog_request(g, Some(rows), None).scan(ctx, galaxies as u64, galaxy_bytes, false, false).map_err(|e| e.under("/field"))?.0);
            }
        }
        let av = if !validate_only && av > 0. { screen(g, seed, cell.max(1.), av) } else { vec![] };
        Ok(Field { info, seed, stars, star_range: sr, waves, catalogs, av })
    }
}

fn catalog_request(g: &Geometry, rows: Option<Vec<CatalogSource>>, csv: Option<SceneCsv>) -> CatalogRequest {
    CatalogRequest { geometry: g.clone(), sources: rows, csv, magnitude_system: "AB".into(), outside: OutsidePolicy::RetainMarked }
}

// Inverse CDF for dN/dm proportional to 10^(slope*m).
fn magnitude(rng: &mut Stream, [lo, hi]: [f64; 2], slope: f64) -> f64 {
    let floor = 10f64.powf(slope * (lo - hi));
    hi + (floor + (1. - floor) * rng.uniform()).log10() / slope
}

fn galaxy(rng: &mut Stream, g: &Geometry, obs: &[ObservationSpec], waves: &[f64], range: [f64; 2]) -> CatalogSource {
    let m = magnitude(rng, range, 0.32);
    let red = rng.uniform() < 0.32;
    let alpha = if red { 1.5 } else { 0.4 } + 0.45 * rng.normal();
    // Smooth proxy continua in f_nu with a turnover in the near infrared.
    let color = |nm: f64| alpha * (nm.min(1600.) / 750.).log10() - 1.4 * (nm.max(1600.) / 1600.).log10();
    let (x0, x1) = g.coordinates.frame(g.width);
    let (y0, y1) = g.coordinates.frame(g.height);
    CatalogSource::Sersic {
        x_pixel: rng.uniform_range(x0, x1),
        y_pixel: rng.uniform_range(y0, y1),
        apparent_magnitudes: obs.iter().zip(waves).map(|(o, &w)| (o.bandpass.clone(), m - 2.5 * color(w))).collect(),
        half_light_radius_arcsec: (0.32 * 10f64.powf(-0.11 * (m - 24.) + 0.20 * rng.normal())).clamp(0.04, 2.5),
        sersic_index: if red { rng.uniform_range(2., 4.) } else { rng.uniform_range(0.7, 1.5) },
        axis_ratio: rng.uniform_range(if red { 0.5 } else { 0.22 }, 1.),
        position_angle_deg: rng.uniform_range(0., 180.),
    }
}

impl Field {
    // Replay the same independent stream per band. Memory remains constant even
    // for millions of stars, and adding a band never resamples the sky.
    pub(super) fn points(&self, i: usize, band: &str, scale: f64, sampling: artpop_core::image::PointSampling, image: &mut Image) -> Result<f64> {
        let mut flux = 0.;
        let mut rng = self.seed.stream("field-stars-v1", &[]);
        // A separate subpixel phase keeps the parent pixels, brightnesses
        // and colors identical across bands and point-sampling choices.
        let mut phase = self.seed.stream("field-star-phase-v1", &[]);
        for _ in 0..self.stars {
            let pixel = (rng.uniform() * image.data.len() as f64) as usize;
            let mag = magnitude(&mut rng, self.star_range, 0.19);
            let temp = (4600. * (0.30 * rng.normal()).exp()).clamp(2800., 18000.);
            let ratio = 750. / self.waves[i];
            let x = 1.438776877e7 / (750. * temp);
            let color = ratio.powi(3) * x.exp_m1() / (x * ratio).exp_m1();
            let signal = scale * 10f64.powf(-0.4 * mag) * color;
            match sampling {
                artpop_core::image::PointSampling::Nearest => {
                    image.data[pixel] += signal;
                    flux += signal;
                }
                artpop_core::image::PointSampling::Linear => {
                    let x = (pixel % image.width) as f64 + phase.uniform() - 0.5;
                    let y = (pixel / image.width) as f64 + phase.uniform() - 0.5;
                    flux += image.add_linear_point(x, y, signal).0;
                }
            }
        }
        for c in &self.catalogs {
            if c.x.is_empty() {
                continue;
            }
            let b = find_band(&c.bands, band).ok_or_else(|| Error::unknown_filter("/field", band, &c.bands))?;
            let weights: Vec<_> = c.mags[b].iter().map(|m| scale * 10f64.powf(-0.4 * m)).collect();
            let (extra, stats) =
                sampling.deposit(c.geometry.coordinates, image.width, image.height, &c.x, &c.y, Some(&weights), Some(&c.inside), InvalidPolicy::Error)?;
            flux += stats.deposited_signal;
            for (dst, src) in image.data.iter_mut().zip(extra.data) {
                *dst += src;
            }
        }
        Ok(flux)
    }

    fn screen_coefficient(&self, i: usize) -> f64 {
        -0.4 * std::f64::consts::LN_10 * (self.waves[i] / 550.).powf(-1.35)
    }

    // Measure point light before adding smooth sources. Skip exponentials
    // for empty (or already fainter) pixels, since dust only dims a source.
    pub(super) fn screened_peak(&self, i: usize, image: &Image) -> Option<f64> {
        if self.av.is_empty() {
            return None;
        }
        let k = self.screen_coefficient(i);
        Some(image.data.iter().zip(&self.av).fold(0.0_f64, |peak, (&v, &av)| if v > peak { peak.max(v * (k * f64::from(av)).exp()) } else { peak }))
    }

    pub(super) fn finish(&self, store: &Store, i: usize, band: &str, units: &SmoothUnits, image: &mut Image) -> Result<f64> {
        let mut flux = 0.;
        for c in &self.catalogs {
            // Field galaxies cover a few pixels each, far too little work for a GPU dispatch.
            let components = render_smooth_components(&SmoothBackend::cpu(), store, &c.smooth, &c.geometry, band, None, units, image)?;
            flux += smooth_flux(&components);
        }
        if !self.av.is_empty() {
            let k = self.screen_coefficient(i);
            for (v, &av) in image.data.iter_mut().zip(&self.av) {
                *v *= (k * f64::from(av)).exp();
            }
        }
        Ok(flux)
    }
}

pub(super) fn smooth_flux(components: &[Value]) -> f64 {
    components.iter().filter_map(|v| v["captured_in_frame"].as_f64()).sum()
}

// A correlated, positive extinction screen. Two lattice rows per octave avoid
// allocating large scratch grids. Normalize on this footprint, including crops
// smaller than a single coarse fluctuation.
fn screen(g: &Geometry, seed: Seed, mut cell: f64, mean: f64) -> Vec<f32> {
    let mut av = vec![0f32; g.width * g.height];
    let mut rng = seed.stream("field-dust-v1", &[]);
    let smooth = |t: f64| t * t * (3. - 2. * t);
    let mut amplitude = 0.8;
    for _ in 0..8 {
        let (dx, dy) = (rng.uniform(), rng.uniform());
        let size = (g.width as f64 / cell).ceil() as usize + 2;
        let mut row = || (0..size).map(|_| rng.normal()).collect::<Vec<_>>();
        let (mut a, mut b) = (row(), row());
        let mut last = 0;
        for (y, line) in av.chunks_exact_mut(g.width).enumerate() {
            let sy = y as f64 / cell + dy;
            if sy as usize != last {
                a = b;
                b = row();
                last = sy as usize;
            }
            let v = smooth(sy.fract());
            for (x, value) in line.iter_mut().enumerate() {
                let sx = x as f64 / cell + dx;
                let j = sx as usize;
                let u = smooth(sx.fract());
                let interp = |r: &[f64]| r[j] * (1. - u) + r[j + 1] * u;
                *value += (amplitude * ((1. - v) * interp(&a) + v * interp(&b))) as f32;
            }
        }
        amplitude *= 0.65;
        cell *= 0.5;
        if cell < 1. {
            break;
        }
    }
    let mut sum = 0.;
    for v in &mut av {
        *v = v.exp();
        sum += f64::from(*v);
    }
    let factor = (mean * av.len() as f64 / sum) as f32;
    for v in &mut av {
        *v *= factor;
    }
    av
}
