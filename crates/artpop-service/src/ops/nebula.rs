//! `nebula.build`: ionized gas around young clusters as a source.
//!
//! The physical inputs (star formation rate, cluster masses, gas density, temperature, oxygen abundance, photon
//! leakage) become H II regions and diffuse ionized gas through [`artpop_core::nebula`]. The result is an ordinary
//! source with smooth light, so it composes with stars, takes a dust map and renders through any telescope. The
//! clusters that ionize it are returned as grids by age, to place matching young stars.

use crate::codec::{SmoothComponent, SmoothProfile, SourceData};
use crate::ops::dust::{Backend, DustSpec, LosSpiral, non_negative, positive, require_memory, spiral_arms};
use crate::store::Member;
use crate::types::{ArtifactInput, Geometry, Quantity};
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::filters::MagSystem;
use artpop_core::image::Image;
use artpop_core::nebula::{self, Bandpass, DiffuseLayer, Distribution, Frame, MassFunction};
use artpop_core::spatial::{Categorical, CategoricalMethod, checked_pixels};
use indexmap::IndexMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn ab() -> String {
    "AB".into()
}
/// H II regions near solar abundance are cooler than 10^4 K.
fn electron_temperature() -> f64 {
    8000.0
}
/// Solar oxygen abundance (Asplund et al. 2009).
fn solar_oxygen() -> f64 {
    8.69
}
fn max_age() -> f64 {
    10.0
}
fn cluster_slope() -> f64 {
    2.0
}
/// Schechter cutoff of young clusters in spiral galaxies (Larsen 2009).
fn cluster_cutoff() -> f64 {
    2e5
}
fn cluster_min() -> f64 {
    100.0
}
/// Complexes in M51 hold 3-30 x 10^4 Msun within 85-240 pc (Bastian et al. 2005).
fn complex_mass() -> Option<[f64; 2]> {
    Some([3e4, 3e5])
}
fn complex_radius() -> f64 {
    140.0
}
fn association_radius() -> f64 {
    10.0
}
fn age_bins() -> Vec<f64> {
    vec![0.0, 3.5, 10.0]
}
fn density() -> f64 {
    10.0
}
fn density_scatter() -> f64 {
    0.3
}
fn ambient_dispersion() -> f64 {
    7.0
}
fn cavity() -> f64 {
    0.5
}
/// Ionized gas is mildly supersonic: Mach 1.4-2.4 (Hill et al. 2008).
fn mach() -> f64 {
    1.9
}
fn forcing() -> f64 {
    0.4
}
/// Median over 19 spirals (Belfiore et al. 2022).
fn diffuse_fraction() -> f64 {
    0.37
}
fn mean_free_path() -> f64 {
    1900.0
}
/// Scale height of the Milky Way's warm ionized layer, 1.0-1.8 kpc (Hill et al. 2008).
fn half_thickness() -> f64 {
    1000.0
}
fn r_v() -> f64 {
    3.1
}
fn gas_height() -> f64 {
    80.0
}
fn listed() -> usize {
    5
}

/// Where stars are forming.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StarFormation {
    /// Exponential disk, with optional central hole, outer edge and spiral arms.
    Disk {
        scale_length_pc: f64,
        /// Gaussian height of the star-forming layer (pc).
        #[serde(default = "gas_height")]
        scale_height_pc: f64,
        #[serde(default)]
        inner_hole_pc: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outer_edge_pc: Option<f64>,
        /// Spiral arms with the phase convention of `dust.los-build` and the `spiral` spatial model.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spiral: Option<LosSpiral>,
    },
    /// Star formation rate surface density on the sky: a `spatial_grid` with the frame's width and height, for
    /// example from an ultraviolet, infrared or gas map.
    Grid { grid: ArtifactInput },
}

/// Star clusters: masses follow `dN/dM ~ M^-slope exp(-M / cutoff_msun)` above `min_msun`, ages are uniform up to
/// `max_age_myr`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Clusters {
    pub min_msun: f64,
    pub cutoff_msun: f64,
    pub slope: f64,
    /// Oldest clusters followed. Their ionizing output is constant for 3.5 Myr, then falls as `t^-5`.
    pub max_age_myr: f64,
    /// Clusters form in complexes with stellar masses in this range, `dN/dM ~ M^-2`, within 10 Myr of each other
    /// (`null`: independently).
    pub complex_msun: Option<[f64; 2]>,
    /// Radius holding 95% of the clusters of a `10^5` Msun complex. Others follow `M ~ R^2.33`.
    pub complex_radius_pc: f64,
    /// Radius over which each cluster's stars are spread in the returned grids.
    pub association_radius_pc: f64,
    /// Edges of the age bins of the returned cluster grids, in Myr.
    pub age_bins_myr: Vec<f64>,
}

impl Default for Clusters {
    fn default() -> Self {
        Clusters {
            min_msun: cluster_min(),
            cutoff_msun: cluster_cutoff(),
            slope: cluster_slope(),
            max_age_myr: max_age(),
            complex_msun: complex_mass(),
            complex_radius_pc: complex_radius(),
            association_radius_pc: association_radius(),
            age_bins_myr: age_bins(),
        }
    }
}

/// Gas around the clusters. Each region starts as a Strömgren sphere in gas of this density and expands until its
/// pressure meets the ambient turbulence.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Gas {
    /// Ambient hydrogen density. Lower density gives larger, fainter regions.
    pub density_cm3: f64,
    /// Log-normal scatter of that density between regions (dex).
    pub density_scatter_dex: f64,
    /// Turbulent velocity dispersion of the ambient gas, which halts the expansion (`0`: never halted).
    pub ambient_dispersion_kms: f64,
    pub electron_temperature_k: f64,
    /// `12 + log(O/H)`, 7.6-8.9. Sets the metal lines.
    pub oxygen_abundance: f64,
    /// Mach number of the ionized gas. The density inside regions is log-normal with
    /// `sigma^2 = ln(1 + forcing^2 mach^2)`, as in the dust model (`0`: smooth regions).
    pub mach: f64,
    pub forcing: f64,
    /// Radius of the wind-blown cavity as a fraction of the region radius, reached at 3.5 Myr.
    pub cavity_fraction: f64,
}

impl Default for Gas {
    fn default() -> Self {
        Gas {
            density_cm3: density(),
            density_scatter_dex: density_scatter(),
            ambient_dispersion_kms: ambient_dispersion(),
            electron_temperature_k: electron_temperature(),
            oxygen_abundance: solar_oxygen(),
            mach: mach(),
            forcing: forcing(),
            cavity_fraction: cavity(),
        }
    }
}

/// Diffuse ionized gas powered by photons that leave the H II regions.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Diffuse {
    /// Fraction of ionizing photons absorbed outside H II regions (`0`: no diffuse gas).
    pub photon_fraction: f64,
    pub mean_free_path_pc: f64,
    /// Half-thickness of the absorbing layer.
    pub half_thickness_pc: f64,
}

impl Default for Diffuse {
    fn default() -> Self {
        Diffuse { photon_fraction: diffuse_fraction(), mean_free_path_pc: mean_free_path(), half_thickness_pc: half_thickness() }
    }
}

/// An emission line added to the spectrum, or replacing the model's line of the same name.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineInput {
    /// Model lines: `[OII]3727`, `Hdelta`, `Hgamma`, `Hbeta`, `[OIII]4959`, `[OIII]5007`, `HeI5876`, `[NII]6548`,
    /// `Halpha`, `[NII]6584`, `[SII]6716`, `[SII]6731`, `Padelta`, `Pagamma`, `Pabeta`, `Paalpha`, `Brgamma`.
    pub name: String,
    /// Vacuum rest wavelength; optional when replacing a model line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wavelength_angstrom: Option<f64>,
    /// Energy flux relative to H-beta.
    pub flux_over_hbeta: f64,
}

/// Throughput of a band, in any linear unit.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Throughput {
    pub wavelength_angstrom: Vec<f64>,
    pub throughput: Vec<f64>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildRequest {
    pub geometry: Geometry,
    /// Luminosity distance, also used for the pixel scale.
    pub distance: Quantity,
    /// Galaxy centre relative to the frame model centre, pixels.
    #[serde(default)]
    pub offset_pixels: [f64; 2],
    #[serde(default)]
    pub inclination_deg: f64,
    /// Major axis counterclockwise from +x.
    #[serde(default)]
    pub position_angle_deg: f64,
    /// Star formation rate averaged over `clusters.max_age_myr`, for a Kroupa IMF.
    pub star_formation_rate_msun_yr: f64,
    pub star_formation: StarFormation,
    #[serde(default)]
    pub clusters: Clusters,
    #[serde(default)]
    pub gas: Gas,
    #[serde(default)]
    pub diffuse: Diffuse,
    /// Bands to give magnitudes for. Use the names of the stellar source to compose them.
    pub bands: Vec<String>,
    /// Throughput curves by band. Bands without one use a top hat with the catalog's effective wavelength and width,
    /// which is good to a few percent for lines well inside the band.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub throughputs: IndexMap<String, Throughput>,
    #[serde(default = "ab")]
    pub magnitude_system: String,
    #[serde(default)]
    pub velocity_kms: f64,
    /// Extinction of the gas by its birth clouds, in magnitudes of `A_V`, applied line by line with the CCM89 law.
    /// Dust in the disk belongs in `dust`.
    #[serde(default)]
    pub birth_cloud_a_v: f64,
    #[serde(default = "r_v")]
    pub r_v: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<LineInput>,
    /// Dust map dimming the gas, as in `source.build`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dust: Option<DustSpec>,
    /// Number of regions to list, most luminous first.
    #[serde(default = "listed")]
    pub list_regions: usize,
    /// Where resolved H II regions are drawn.
    #[serde(default)]
    pub backend: Backend,
}

struct Plan {
    model: nebula::Model,
    layer: DiffuseLayer,
    frame: Frame,
    distance_pc: f64,
    lines: Vec<nebula::Line>,
    bands: Vec<BandLight>,
    expected_clusters: f64,
}

/// Light in one band per absorbed ionizing photon.
struct BandLight {
    name: String,
    /// Luminosity density over photon rate (erg Hz^-1).
    per_photon: f64,
    /// Magnitude offset from AB.
    offset: f64,
    /// Line fraction and shares, for the response.
    report: Value,
}

fn fraction(v: f64, p: &str) -> Result<f64> {
    if (0.0..1.0).contains(&v) { Ok(v) } else { Err(Error::invalid(p, "Must lie in [0, 1).")) }
}

/// Validate a request from metadata alone. The star formation map is not read: `build` puts it into `model.distribution`.
fn plan(ctx: &Ctx, req: &BuildRequest) -> Result<Plan> {
    crate::ops::dust::require_gpu_build(req.backend)?;
    let g = &req.geometry;
    g.validate("/geometry", ctx.config().limits.max_image_pixels)?;
    // The light and the clusters are stored as grids of the frame's size.
    let cells = checked_pixels(g.width, g.height, ctx.exec.max_grid_pixels).map_err(|e| e.at("/geometry"))?;
    let distance_pc = positive(crate::units::length_pc(&req.distance, "/distance")?, "/distance")?;
    let pixel_pc = g.pixel_scale("/geometry")? * distance_pc * std::f64::consts::PI / 648_000.0;
    if req.offset_pixels.iter().any(|v| !v.is_finite()) {
        return Err(Error::nonfinite("/offset_pixels", "Offsets must be finite."));
    }
    if !(0.0..=90.0).contains(&req.inclination_deg) {
        return Err(Error::invalid("/inclination_deg", "Inclination must be between 0 and 90 degrees."));
    }
    if !req.position_angle_deg.is_finite() {
        return Err(Error::nonfinite("/position_angle_deg", "Position angle must be finite."));
    }
    let (cx, cy) = g.coordinates.model_center(g.width, g.height);
    let half = if g.coordinates == artpop_core::spatial::Coordinates::ArtPop012 { 0.5 } else { 0.0 };
    let frame = Frame { width: g.width, height: g.height, pixel_pc, center: (cx + req.offset_pixels[0] - half, cy + req.offset_pixels[1] - half) };

    let c = &req.clusters;
    positive(c.min_msun, "/clusters/min_msun")?;
    if !(c.cutoff_msun.is_finite() && c.cutoff_msun > c.min_msun) {
        return Err(Error::invalid("/clusters/cutoff_msun", "The cutoff must exceed min_msun."));
    }
    if !(1.0..=4.0).contains(&c.slope) {
        return Err(Error::invalid("/clusters/slope", "The mass function slope must lie in [1, 4]."));
    }
    if !(1.0..=100.0).contains(&c.max_age_myr) {
        return Err(Error::invalid("/clusters/max_age_myr", "Follow clusters for 1 to 100 Myr."));
    }
    if let Some([lo, hi]) = c.complex_msun
        && !(lo > 0.0 && hi >= lo && hi.is_finite())
    {
        return Err(Error::invalid("/clusters/complex_msun", "Give a positive, increasing mass range."));
    }
    non_negative(c.complex_radius_pc, "/clusters/complex_radius_pc")?;
    positive(c.association_radius_pc, "/clusters/association_radius_pc")?;
    if c.age_bins_myr.len() > 17 || c.age_bins_myr.iter().any(|v| !(v.is_finite() && *v >= 0.0)) || c.age_bins_myr.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::invalid("/clusters/age_bins_myr", "Give up to 17 strictly increasing, non-negative bin edges."));
    }

    let s = &req.gas;
    positive(s.density_cm3, "/gas/density_cm3")?;
    if !(0.0..=1.5).contains(&s.density_scatter_dex) {
        return Err(Error::invalid("/gas/density_scatter_dex", "Scatter must lie in [0, 1.5] dex."));
    }
    non_negative(s.ambient_dispersion_kms, "/gas/ambient_dispersion_kms")?;
    if !(5e3..=2e4).contains(&s.electron_temperature_k) {
        return Err(Error::invalid("/gas/electron_temperature_k", "The recombination fits cover 5000 to 20000 K."));
    }
    let (olo, ohi) = nebula::OXYGEN_RANGE;
    if !(olo..=ohi).contains(&s.oxygen_abundance) {
        return Err(Error::invalid("/gas/oxygen_abundance", format!("The metal-line calibrations cover 12 + log(O/H) of {olo} to {ohi}.")));
    }
    if !(0.0..=10.0).contains(&s.mach) {
        return Err(Error::invalid("/gas/mach", "Mach number must lie in [0, 10]."));
    }
    if !(1.0 / 3.0 - 1e-3..=1.0).contains(&s.forcing) {
        return Err(Error::invalid("/gas/forcing", "Forcing runs from 1/3 (solenoidal) to 1 (compressive)."));
    }
    if !(0.0..=0.95).contains(&s.cavity_fraction) {
        return Err(Error::invalid("/gas/cavity_fraction", "The cavity fraction must lie in [0, 0.95]."));
    }
    fraction(req.diffuse.photon_fraction, "/diffuse/photon_fraction")?;
    let layer = DiffuseLayer {
        mean_free_path: positive(req.diffuse.mean_free_path_pc, "/diffuse/mean_free_path_pc")?,
        half_thickness: positive(req.diffuse.half_thickness_pc, "/diffuse/half_thickness_pc")?,
    };

    let distribution = match &req.star_formation {
        StarFormation::Disk { scale_length_pc, scale_height_pc, inner_hole_pc, outer_edge_pc, spiral } => Distribution::Disk {
            scale_length: positive(*scale_length_pc, "/star_formation/scale_length_pc")?,
            scale_height: non_negative(*scale_height_pc, "/star_formation/scale_height_pc")?,
            hole: non_negative(*inner_hole_pc, "/star_formation/inner_hole_pc")?,
            edge: outer_edge_pc.map(|e| positive(e, "/star_formation/outer_edge_pc")).transpose()?.unwrap_or(f64::INFINITY),
            spiral: spiral.as_ref().map(|s| spiral_arms(s, |pc| pc, "/star_formation/spiral")).transpose()?,
        },
        StarFormation::Grid { grid } => {
            let p = "/star_formation/grid/artifact_id";
            let l = ctx.store().load(&grid.artifact_id, p, &["spatial_grid"])?;
            let (w, h): (usize, usize) = (l.meta("width")?, l.meta("height")?);
            if (w, h) != (g.width, g.height) {
                return Err(Error::new(ErrorCode::ShapeMismatch, format!("The grid is {w}x{h} but the frame is {}x{}.", g.width, g.height)).at(p));
            }
            if req.offset_pixels != [0.0, 0.0] {
                return Err(Error::invalid("/offset_pixels", "A star formation grid already covers the frame. Omit offset_pixels."));
            }
            Distribution::Map { cells: Box::new(|_| (0.0, 0.0)) }
        }
    };
    let model = nebula::Model {
        sfr: positive(req.star_formation_rate_msun_yr, "/star_formation_rate_msun_yr")?,
        max_age: c.max_age_myr,
        masses: MassFunction { min: c.min_msun, cutoff: c.cutoff_msun, slope: c.slope },
        complexes: c.complex_msun.map(|[lo, hi]| nebula::Complexes { mass: (lo, hi), radius: c.complex_radius_pc }),
        density: s.density_cm3,
        density_scatter_dex: s.density_scatter_dex,
        ambient_dispersion_kms: s.ambient_dispersion_kms,
        te: s.electron_temperature_k,
        cavity: s.cavity_fraction,
        sigma_ln: (1.0 + (s.forcing * s.mach).powi(2)).ln().sqrt(),
        diffuse_fraction: req.diffuse.photon_fraction,
        distribution,
        inclination: req.inclination_deg.to_radians(),
        position_angle: req.position_angle_deg.to_radians(),
    };
    let expected_clusters = nebula::expected_clusters(&model)?;

    // Every image, held once more while it is stored.
    let images = 2 + (model.diffuse_fraction > 0.0) as u64 + c.age_bins_myr.len().saturating_sub(1) as u64;
    let mut bytes = (cells as u64).saturating_mul(8 * images);
    // Regions, their stamps and one batch of samples.
    bytes = bytes.saturating_add(expected_clusters as u64 * 300 + 50_000_000);
    if model.diffuse_fraction > 0.0 {
        // Transforms of the diffuse layer's grid, whose size is fixed.
        bytes = bytes.saturating_add(400_000_000);
    }
    if matches!(req.star_formation, StarFormation::Grid { .. }) {
        // The map's weights and the sampler built from them.
        bytes = bytes.saturating_add(cells as u64 * 8).saturating_add(CategoricalMethod::Cdf.working_bytes(cells));
    }
    require_memory(ctx, bytes, "the ionized gas and cluster images")?;

    let mut lines = nebula::lines(s.electron_temperature_k, s.oxygen_abundance);
    for (k, l) in req.lines.iter().enumerate() {
        let p = format!("/lines/{k}");
        non_negative(l.flux_over_hbeta, &format!("{p}/flux_over_hbeta"))?;
        let w = l.wavelength_angstrom.map(|w| positive(w, &format!("{p}/wavelength_angstrom"))).transpose()?;
        match (lines.iter_mut().find(|m| m.name == l.name), w) {
            (Some(m), w) => {
                m.over_hbeta = l.flux_over_hbeta;
                m.wavelength_angstrom = w.unwrap_or(m.wavelength_angstrom);
            }
            (None, Some(w)) => lines.push(nebula::Line { name: l.name.clone(), wavelength_angstrom: w, over_hbeta: l.flux_over_hbeta }),
            (None, None) => return Err(Error::invalid(&p, format!("'{}' is not a model line; give its wavelength_angstrom.", l.name))),
        }
    }

    if req.bands.is_empty() {
        return Err(Error::invalid("/bands", "Give at least one band."));
    }
    let system = MagSystem::parse(&req.magnitude_system, "/magnitude_system")?;
    let catalog = artpop_core::filters::catalog();
    if let Some(k) = req.throughputs.keys().find(|k| !req.bands.contains(k)) {
        return Err(Error::invalid(&format!("/throughputs/{k}"), "This band is not in bands."));
    }
    if !(req.velocity_kms.is_finite() && req.velocity_kms.abs() < 3e4) {
        return Err(Error::invalid("/velocity_kms", "Velocity must be below 30000 km/s."));
    }
    let redshift = req.velocity_kms / 299_792.458;
    non_negative(req.birth_cloud_a_v, "/birth_cloud_a_v")?;
    positive(req.r_v, "/r_v")?;
    let screen = |w: f64| -> Result<f64> {
        if req.birth_cloud_a_v == 0.0 {
            return Ok(1.0);
        }
        Ok(10f64.powf(-0.4 * req.birth_cloud_a_v * artpop_core::dust::ccm89(w, req.r_v).map_err(|e| e.at("/birth_cloud_a_v"))?))
    };
    let mut bands: Vec<BandLight> = Vec::new();
    for (k, name) in req.bands.iter().enumerate() {
        let p = format!("/bands/{k}");
        if bands.iter().any(|b| b.name == *name) {
            return Err(Error::invalid(&p, format!("Band {name} is repeated.")));
        }
        let pass = if let Some(t) = req.throughputs.get(name) {
            let curve = artpop_core::filters::FilterCurve {
                name: name.clone(),
                wavelength_angstrom: t.wavelength_angstrom.clone(),
                transmission: t.throughput.clone(),
            };
            curve.validate().map_err(|e| e.at(&format!("/throughputs/{name}")))?;
            Bandpass::Curve { wavelength: curve.wavelength_angstrom, throughput: curve.transmission }
        } else {
            let f = catalog.get(name).ok_or_else(|| Error::invalid(&p, format!("Band {name} is not in the filter catalog. Give its curve in throughputs.")))?;
            Bandpass::TopHat { center: f.lam_eff_angstrom, width: f.dlam_angstrom }
        };
        let offset = catalog.offset(name, MagSystem::AB, system).map_err(|e| e.at(&p))?;
        let (kind, at) = match pass {
            Bandpass::Curve { .. } => ("throughput", format!("/throughputs/{name}")),
            Bandpass::TopHat { .. } => ("top_hat", p),
        };
        let ([l, c], each) = nebula::band_per_photon(&pass, &lines, s.electron_temperature_k, s.density_cm3, redshift, screen).map_err(|e| e.at(&at))?;
        let share: serde_json::Map<String, Value> =
            each.iter().filter(|e| e.1 > 0.005 * (l + c)).map(|e| (e.0.clone(), json!((1e3 * e.1 / (l + c)).round() / 1e3))).collect();
        bands.push(BandLight {
            name: name.clone(),
            per_photon: l + c,
            offset,
            report: json!({ "line_fraction": l / (l + c), "line_shares": share, "bandpass": kind }),
        });
    }
    if let Some(d) = &req.dust {
        crate::ops::dust::check_map_shape(ctx, d, g)?;
    }
    Ok(Plan { model, layer, frame, distance_pc, lines, bands, expected_clusters })
}

/// Sampler of sky offsets (pc) from the star formation map.
fn read_map(ctx: &Ctx, grid: &ArtifactInput, f: Frame) -> Result<Distribution> {
    let l = ctx.store().load(&grid.artifact_id, "/star_formation/grid/artifact_id", &["spatial_grid"])?;
    let cells = Categorical::new(&crate::ops::spatial::read_grid(&l)?, CategoricalMethod::Cdf);
    let w = f.width;
    Ok(Distribution::Map {
        cells: Box::new(move |rng| {
            let i = cells.draw(rng);
            let (x, y) = ((i % w) as f64 + rng.uniform() - 0.5, (i / w) as f64 + rng.uniform() - 0.5);
            ((x - f.center.0) * f.pixel_pc, (y - f.center.1) * f.pixel_pc)
        }),
    })
}

/// Draw the H II regions on the requested backend; returns the image and the backend used. The GPU is opened only when
/// it has regions to draw.
fn region_image(ctx: &Ctx, p: &Plan, regions: &[nebula::Region], backend: Backend) -> Result<(Image, Value)> {
    #[cfg(feature = "gpu")]
    if backend != Backend::Cpu && nebula::uses_sampler(&p.model, regions, &p.frame) {
        let drawn =
            artpop_core::nebula_gpu::Gpu::new().and_then(|mut g| Ok((nebula::region_image(&p.model, regions, &p.frame, &mut g)?, g.adapter().to_string())));
        match drawn {
            Ok((img, adapter)) => return Ok((img, json!({ "kind": "gpu", "precision": "f32", "adapter": adapter }))),
            Err(e) if backend == Backend::Auto => ctx.warn("GPU_UNAVAILABLE", format!("Drawing H II regions on the GPU failed, using the CPU: {}", e.message)),
            Err(e) => return Err(e),
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = (ctx, backend);
    Ok((
        nebula::region_image(&p.model, regions, &p.frame, &mut nebula::Cpu)?,
        json!({ "kind": "cpu", "precision": "f64", "threads": rayon::current_num_threads() }),
    ))
}

/// Checks shared with `system.validate`.
pub fn preflight(ctx: &Ctx, req: &BuildRequest) -> Result<Value> {
    let p = plan(ctx, req)?;
    Ok(json!({ "expected_clusters": p.expected_clusters.round(), "pc_per_pixel": p.frame.pixel_pc }))
}

fn put_grid(ctx: &Ctx, img: Image, quantity: &str) -> Result<crate::store::ArtifactRef> {
    let (w, h) = (img.width, img.height);
    let meta = json!({
        "width": w,
        "height": h,
        "total_weight": img.sum(),
        "positive_cells": img.data.iter().filter(|v| **v > 0.0).count(),
        "sampler": CategoricalMethod::Cdf,
        "layout": "row-major weights[y][x]",
        "quantity": quantity,
    });
    ctx.put("spatial_grid", meta, vec![Member::f64_owned("weights", img.data, vec![h, w], None)], vec![])
}

pub fn build(ctx: &Ctx, req: BuildRequest) -> Result<OpOutput> {
    let mut timings = crate::ops::Timings::start();
    let seed = ctx.seed()?;
    let mut p = plan(ctx, &req)?;
    if let StarFormation::Grid { grid } = &req.star_formation {
        p.model.distribution = read_map(ctx, grid, p.frame)?;
    }
    let p = p;
    let m = &p.model;
    let mut regions = nebula::sample_regions(m, seed)?;
    timings.lap("sample_clusters");

    let four_pi_d2 = 4.0 * std::f64::consts::PI * (p.distance_pc * nebula::PC_CM).powi(2);
    let mags = |q: f64| -> IndexMap<String, Option<f64>> {
        p.bands
            .iter()
            .map(|b| {
                let flux = q * b.per_photon / four_pi_d2;
                (b.name.clone(), (flux > 0.0).then(|| -2.5 * flux.log10() - artpop_core::imager::AB_ZERO + b.offset))
            })
            .collect()
    };

    let band_names: Vec<String> = p.bands.iter().map(|b| b.name.clone()).collect();
    let dust = req.dust.as_ref().map(|d| crate::ops::dust::resolve(ctx, d, &band_names, &req.geometry, seed)).transpose()?.map(|(r, _)| r);
    let mut out = OpOutput::default();
    let mut smooth = Vec::new();
    let mut components = Vec::new();
    let mut parts = serde_json::Map::new();
    let mut inputs: Vec<String> = req.dust.iter().map(|d| d.map.artifact_id.clone()).collect();
    if let StarFormation::Grid { grid } = &req.star_formation {
        inputs.push(grid.artifact_id.clone());
    }
    // Intrinsic H-alpha energy per photon of the lines actually drawn, which `lines` may have replaced.
    let halpha = nebula::hbeta_per_photon(m.te) * p.lines.iter().find(|l| l.name == "Halpha").map_or(0.0, |l| l.over_hbeta);
    let mut add = |label: &str, img: Image| -> Result<()> {
        let q = img.sum();
        if q <= 0.0 {
            return Ok(());
        }
        let r = put_grid(ctx, img, "ionizing photons absorbed per second")?;
        let id = smooth.len() as u32;
        let apparent_mag = mags(q);
        parts.insert(label.into(), json!({ "grid_artifact_id": r.artifact_id, "halpha_luminosity_in_frame_erg_s": q * halpha, "apparent_mag": apparent_mag }));
        inputs.push(r.artifact_id.clone());
        smooth.push(SmoothComponent {
            component_id: id,
            label: label.into(),
            profile: SmoothProfile::Grid { grid_artifact_id: r.artifact_id.clone(), offset_pixels: [0.0, 0.0] },
            integrate_pixels: false,
            shape: artpop_core::spatial::Model::Constant { amplitude: 1.0 },
            apparent_mag,
            dust: dust.clone(),
        });
        components.push(json!({ "id": id, "label": label, "distance_pc": p.distance_pc }));
        out.artifacts.push(r);
        Ok(())
    };
    let (img, backend) = region_image(ctx, &p, &regions, req.backend)?;
    add("hii_regions", img)?;
    timings.lap("hii_regions");
    if m.diffuse_fraction > 0.0 {
        add("diffuse_ionized_gas", nebula::diffuse_image(m, &p.layer, &regions, &p.frame)?)?;
        timings.lap("diffuse_ionized_gas");
    }
    if smooth.is_empty() {
        return Err(Error::new(ErrorCode::OutOfDomain, "No ionized gas falls inside the frame.").at("/geometry"));
    }

    let mut clusters = Vec::new();
    for w in req.clusters.age_bins_myr.windows(2) {
        let (img, mean_age) = nebula::cluster_image(&regions, (w[0], w[1]), req.clusters.association_radius_pc, &p.frame)?;
        let mass = img.sum();
        if mass <= 0.0 {
            continue;
        }
        let r = put_grid(ctx, img, "initial cluster mass, Msun")?;
        clusters.push(json!({
            "age_myr": [w[0], w[1]],
            "log_age_yr": (mean_age * 1e6).log10(),
            "initial_mass_in_frame_msun": mass,
            "spatial_grid_artifact_id": r.artifact_id,
        }));
        out.artifacts.push(r);
    }
    timings.lap("clusters");

    let emitted: f64 = regions.iter().map(|r| r.q).sum();
    let count = regions.len();
    regions.sort_by(|a, b| b.q.total_cmp(&a.q));
    let near = 1.0 - m.diffuse_fraction;
    let brightest: Vec<Value> = regions
        .iter()
        .take(req.list_regions.min(ctx.config().limits.max_inline_values))
        .map(|r| {
            json!({
                "x_pixel": p.frame.center.0 + r.x / p.frame.pixel_pc,
                "y_pixel": p.frame.center.1 + r.y / p.frame.pixel_pc,
                "cluster_mass_msun": r.mass,
                "age_myr": r.age,
                "halpha_luminosity_erg_s": r.q * near * halpha,
                "radius_pc": r.radius,
            })
        })
        .collect();
    let derived = json!({
        "pc_per_pixel": p.frame.pixel_pc,
        "clusters": count,
        "ionizing_photons_per_s": emitted,
        "halpha_luminosity_erg_s": emitted * halpha,
        // The calibration of the star formation rate, whatever `lines` says.
        "case_b_halpha_luminosity_steady_state_erg_s": m.sfr * nebula::photons_per_sfr() * nebula::halpha_per_photon(m.te),
        "sound_speed_kms": nebula::sound_speed(m.te),
        "sigma_ln_density": m.sigma_ln,
    });
    // Record what drew the image, not `auto`. Adapter names and thread counts stay in the response.
    let mut request = serde_json::to_value(&req).unwrap_or_default();
    request["backend"] = backend["kind"].clone();
    let backend_meta = json!({ "kind": backend["kind"], "precision": backend["precision"] });
    let spectrum: serde_json::Map<String, Value> = p.bands.iter().map(|b| (b.name.clone(), b.report.clone())).collect();
    let lines: Value = p.lines.iter().map(|l| (l.name.clone(), json!(l.over_hbeta))).collect::<serde_json::Map<_, _>>().into();
    let source = SourceData {
        geometry: req.geometry.clone(),
        bands: band_names.clone(),
        magnitude_system: MagSystem::parse(&req.magnitude_system, "/magnitude_system")?.name().into(),
        x: vec![],
        y: vec![],
        inside: vec![],
        mags: vec![vec![]; band_names.len()],
        component: vec![],
        star_index: vec![],
        labels: None,
        smooth,
        components,
        provenance: json!({ "kind": "nebula", "request": request, "derived": derived, "backend": backend_meta }),
    };
    let r = crate::ops::source::put_source(ctx, source, inputs)?;
    timings.lap("store");
    out.result = json!({
        "source_artifact_id": r.artifact_id,
        "components": parts,
        "clusters": clusters,
        "derived": derived,
        "lines_over_hbeta": lines,
        "bands": spectrum,
        "brightest_regions": brightest,
        "backend": backend,
        "timings_ms": timings.json(),
    });
    Ok(out.with(r))
}
