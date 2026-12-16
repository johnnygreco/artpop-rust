//! Observed photometry and angular morphology, with no stellar-population model.
use crate::codec::{SmoothComponent, SmoothProfile, SourceData};
use crate::types::Geometry;
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::filters::{MagSystem, bands_match};
use artpop_core::spatial::{Model, OutsidePolicy};
use indexmap::IndexMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn one() -> f64 {
    1.0
}
fn ab() -> String {
    "AB".into()
}
fn retain() -> OutsidePolicy {
    OutsidePolicy::RetainMarked
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CatalogSource {
    PointSource(super::source::InlineStar),
    Sersic {
        x_pixel: f64,
        y_pixel: f64,
        /// Integrated apparent magnitudes over the entire profile, one per band.
        apparent_magnitudes: IndexMap<String, f64>,
        /// Positive semi-major half-light radius.
        #[schemars(extend("exclusiveMinimum"=0.0))]
        half_light_radius_arcsec: f64,
        #[serde(default = "one")]
        sersic_index: f64,
        /// Minor to major axis ratio.
        #[serde(default = "one")]
        #[schemars(range(min = 0.05, max = 1.0))]
        axis_ratio: f64,
        /// Counterclockwise from the positive x axis in image coordinates.
        #[serde(default)]
        position_angle_deg: f64,
    },
}

impl CatalogSource {
    pub(super) fn magnitudes(&self) -> &IndexMap<String, f64> {
        match self {
            Self::PointSource(star) => &star.mags,
            Self::Sersic { apparent_magnitudes, .. } => apparent_magnitudes,
        }
    }
}

// Keep streamed CSV values borrowed and avoid allocating a map for every star.
struct Profile {
    radius: f64,
    index: f64,
    ratio: f64,
    angle: f64,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneCsv {
    /// Columns type (point_source or sersic), x_pixel, y_pixel, and per-band magnitudes.
    /// Sérsic sources require half_light_radius_arcsec. Optional sersic_index, axis_ratio,
    /// position_angle_deg default to 1, 1, 0. Use zero for unused point-source shape columns.
    pub path: String,
    /// Band name to apparent magnitude column.
    pub magnitude_columns: IndexMap<String, String>,
    /// Comma or whitespace by default, or one explicit character.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delimiter: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("oneOf" = [{"required":["sources"]},{"required":["csv"]}]))]
pub struct CatalogRequest {
    pub geometry: Geometry,
    /// Inline point sources and Sérsic profiles. Supply sources or csv.
    #[serde(default, deserialize_with = "crate::types::present_field", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<CatalogSource>", length(min = 1))]
    pub sources: Option<Vec<CatalogSource>>,
    /// CSV or whitespace table for large scenes.
    #[serde(default, deserialize_with = "crate::types::present_field", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "SceneCsv")]
    pub csv: Option<SceneCsv>,
    /// Common magnitude system (AB, Vega or ST).
    #[serde(default = "ab")]
    pub magnitude_system: String,
    /// Off-frame centers default to retain_marked. Smooth wings inside the frame
    /// are rendered, while off-frame points are excluded from the histogram.
    #[serde(default = "retain")]
    pub outside: OutsidePolicy,
}

#[derive(Default)]
pub(super) struct CatalogCost {
    pub rows: usize,
    pub points: usize,
    pub bytes: u64,
}

impl CatalogCost {
    pub(super) fn row_bytes(bands: u64, smooth: bool) -> u64 {
        if smooth { 2048 + 2048 * bands } else { 64 + 24 * bands }
    }

    pub(super) fn stored(source: &crate::store::Loaded, bands: u64, budget: u64) -> Result<Self> {
        let points: u64 = source.meta("num_stars")?;
        let smooth = source.manifest.metadata["smooth_components"].as_array().map_or(0, Vec::len) as u64;
        let mut bytes = smooth.saturating_mul(Self::row_bytes(bands, true));
        // Recipe point positions are streamed. Materialized catalogs need all selected columns.
        if source.manifest.metadata.get("source_recipe").is_none() {
            bytes = bytes.saturating_add(points.saturating_mul(Self::row_bytes(bands, false)));
        }
        if bytes > budget {
            return Err(Error::new(ErrorCode::ResourceLimit, "Stored catalog exceeds the remaining execution.max_memory_bytes budget.")
                .at("/source/artifact_id")
                .with_details(json!({"catalog_bytes":bytes,"available_bytes":budget})));
        }
        Ok(Self { bytes, points: points as _, rows: points.saturating_add(smooth) as _ })
    }
}

impl CatalogRequest {
    pub fn prepare(self, ctx: &Ctx, max_rows: u64) -> Result<SourceData> {
        self.scan(ctx, max_rows, ctx.exec.max_memory_bytes, false, true).map(|v| v.0)
    }

    /// Validation walks exactly the same rows, without allocating the science columns.
    pub(super) fn scan(self, ctx: &Ctx, max_rows: u64, budget: u64, validate: bool, retain: bool) -> Result<(SourceData, CatalogCost)> {
        let mut cost = CatalogCost::default();
        self.geometry.validate("/geometry", ctx.config().limits.max_image_pixels)?;
        let system = MagSystem::parse(&self.magnitude_system, "/magnitude_system")?;
        let mut scene = SourceData {
            geometry: self.geometry,
            bands: Vec::new(),
            magnitude_system: system.name().into(),
            x: vec![],
            y: vec![],
            inside: vec![],
            mags: vec![],
            component: vec![],
            star_index: vec![],
            labels: None,
            smooth: vec![],
            components: vec![],
            provenance: json!({"kind": "observed_catalog"}),
        };
        let check_count = |count: usize, path: &str| {
            if count == 0 {
                return Err(Error::invalid(path, "Give at least one catalog source."));
            }
            if count as u64 > max_rows || count > u32::MAX as usize {
                return Err(Error::new(ErrorCode::ResourceLimit, "Catalog exceeds execution.max_stars.")
                    .at(path)
                    .with_details(json!({"rows": count, "max_stars": max_rows})));
            }
            Ok(())
        };
        let mut outside = 0;
        let mut dropped = 0;
        let mut add = |r: usize, x: f64, y: f64, mags: &IndexMap<String, f64>, profile: Option<Profile>, path: &str| -> Result<()> {
            let p = format!("{path}/{r}");
            if r == 0 {
                scene.bands = mags.keys().cloned().collect();
                if scene.bands.is_empty() {
                    return Err(Error::invalid(&format!("{p}/apparent_magnitudes"), "Supply at least one magnitude per object."));
                }
                for (i, b) in scene.bands.iter().enumerate() {
                    if b.trim().is_empty() || scene.bands[..i].iter().any(|a| bands_match(a, b)) {
                        return Err(Error::invalid(&format!("{p}/apparent_magnitudes"), format!("Empty or duplicate band (including aliases): '{b}'.")));
                    }
                }
                scene.mags = vec![Vec::new(); scene.bands.len()];
            }
            if mags.len() != scene.bands.len() || !scene.bands.iter().all(|b| mags.contains_key(b)) {
                return Err(Error::invalid(&format!("{p}/apparent_magnitudes"), "Every object must supply the same bands.")
                    .with_details(json!({"expected": scene.bands, "received": mags.keys().collect::<Vec<_>>()})));
            }
            for (b, &m) in mags {
                if !m.is_finite() {
                    return Err(Error::nonfinite(&format!("{p}/apparent_magnitudes/{b}"), "Apparent magnitude must be finite."));
                }
            }
            if !x.is_finite() || !y.is_finite() {
                return Err(Error::nonfinite(&p, "Catalog coordinates must be finite."));
            }
            if let Some(ref shape) = profile
                && (!shape.radius.is_finite() || shape.radius <= 0.0)
            {
                return Err(Error::invalid(&format!("{p}/half_light_radius_arcsec"), "A Sérsic source requires a positive finite half-light radius."));
            }
            let g = &scene.geometry;
            let inside = g.coordinates.inside(x, y, g.width, g.height);
            if !inside {
                outside += 1;
                match self.outside {
                    OutsidePolicy::Error => {
                        return Err(Error::new(ErrorCode::OutOfDomain, "Catalog center lies outside the frame.").at(&p));
                    }
                    OutsidePolicy::Drop => {
                        dropped += 1;
                        return Ok(());
                    }
                    OutsidePolicy::RetainMarked => {}
                }
            }
            let id = cost.rows as u32;
            cost.rows += 1;
            let bands = scene.bands.len() as u64;
            // Include vector growth, per-band weights and prepared smooth profiles.
            // Retaining a catalog also builds component manifests and a store bundle.
            let bytes = CatalogCost::row_bytes(bands, profile.is_some());
            cost.bytes = cost.bytes.saturating_add(if retain { bytes * 2 + 1536 } else { bytes });
            if cost.bytes > budget {
                return Err(Error::new(ErrorCode::ResourceLimit, "Catalog exceeds the remaining execution.max_memory_bytes budget.")
                    .at(&p)
                    .with_details(json!({"catalog_bytes":cost.bytes,"available_bytes":budget})));
            }
            match profile {
                None => {
                    cost.points += 1;
                    if validate {
                        return Ok(());
                    }
                    scene.x.push(x);
                    scene.y.push(y);
                    scene.inside.push(inside);
                    scene.star_index.push(r as u64);
                    scene.component.push(id);
                    for (b, col) in scene.bands.iter().zip(&mut scene.mags) {
                        col.push(mags[b]);
                    }
                }
                Some(Profile { radius: r_eff_arcsec, index: n, ratio: q, angle: theta_deg }) => {
                    // The central quadrature resolves the minor axis out to 1.5/q
                    // subcells, with a bounded refinement region of 64 subcells.
                    if !(0.05..=1.0).contains(&q) {
                        return Err(Error::invalid(&format!("{p}/axis_ratio"), "Pixel integration supports 0.05 <= axis_ratio <= 1."));
                    }
                    let r_eff = r_eff_arcsec / g.pixel_scale("/geometry")?;
                    let theta = theta_deg.to_radians();
                    let ellip = 1.0 - q;
                    let shape = Model::Sersic { x0: x, y0: y, amplitude: 1.0, r_eff, n, ellip, theta };
                    shape.validate(&p, 0)?;
                    if validate {
                        return Ok(());
                    }
                    scene.smooth.push(SmoothComponent {
                        component_id: id,
                        integrate_pixels: true,
                        label: format!("row-{r}"),
                        shape,
                        profile: SmoothProfile::Sersic { r_eff_arcsec, n, ellip, theta_rad: theta },
                        apparent_mag: mags.iter().map(|(b, &m)| (b.clone(), Some(m))).collect(),
                        dust: None,
                    });
                }
            }
            if retain {
                scene.components.push(json!({"id": id, "row": r}));
            }
            Ok(())
        };
        let count = match (self.sources, self.csv) {
            (Some(rows), None) => {
                let n = rows.len();
                check_count(n, "/sources")?;
                if n > ctx.config().limits.max_inline_values {
                    return Err(Error::new(ErrorCode::ResourceLimit, "Too many inline objects. Use csv.").at("/sources"));
                }
                for (i, row) in rows.into_iter().enumerate() {
                    let (x, y, profile) = match &row {
                        CatalogSource::PointSource(s) => (s.x, s.y, None),
                        CatalogSource::Sersic { x_pixel, y_pixel, half_light_radius_arcsec, sersic_index, axis_ratio, position_angle_deg, .. } => (
                            *x_pixel,
                            *y_pixel,
                            Some(Profile { radius: *half_light_radius_arcsec, index: *sersic_index, ratio: *axis_ratio, angle: *position_angle_deg }),
                        ),
                    };
                    add(i, x, y, row.magnitudes(), profile, "/sources")?;
                }
                n
            }
            (None, Some(csv)) => {
                use artpop_io::csv::Delimiter;
                use sha2::{Digest, Sha256};
                use std::io::{BufRead, BufReader, Read};
                let path = ctx.read_path(&csv.path, "/csv/path")?;
                let file = std::fs::File::open(&path).map_err(|e| {
                    let code = if e.kind() == std::io::ErrorKind::NotFound { ErrorCode::DataMissing } else { ErrorCode::IoError };
                    Error::new(code, format!("Cannot read {}: {e}", path.display())).at("/csv/path")
                })?;
                let mut input = BufReader::new(file);
                let mut hash = Sha256::new();
                let mut line = String::new();
                let mut line_no = 0;
                let cap = budget.min(1024 * 1024);
                macro_rules! read_line {
                    () => {{
                        line.clear();
                        let n = (&mut input).take(cap + 1).read_line(&mut line).map_err(|e| Error::io(e.to_string()).at("/csv/path"))?;
                        if n as u64 > cap {
                            return Err(Error::new(ErrorCode::ResourceLimit, "CSV line exceeds the working budget or 1 MiB.").at("/csv/path"));
                        }
                        hash.update(line.as_bytes());
                        line_no += 1;
                        n
                    }};
                }
                while read_line!() > 0 && line.trim().is_empty() {}
                let header = line.trim().trim_start_matches('#');
                let delimiter = crate::types::delimiter(&csv.delimiter, "/csv/delimiter")?.unwrap_or(if header.contains(',') {
                    Delimiter::Comma
                } else {
                    Delimiter::Whitespace
                });
                let table = artpop_io::csv::parse(&line, Some(delimiter)).map_err(|e| e.under("/csv"))?;
                let index = |key: &str| table.columns.iter().position(|k| k == key);
                let require = |key: &str, path: &str| table.require(key, path).map(|_| index(key).unwrap());
                let kind = require("type", "/csv/path")?;
                let (x, y) = (require("x_pixel", "/csv/path")?, require("y_pixel", "/csv/path")?);
                let (re, n, q, pa) = (index("half_light_radius_arcsec"), index("sersic_index"), index("axis_ratio"), index("position_angle_deg"));
                let bands = csv
                    .magnitude_columns
                    .iter()
                    .map(|(b, c)| {
                        if c == "type" {
                            return Err(Error::invalid(&format!("/csv/magnitude_columns/{b}"), "The type column is not photometry."));
                        }
                        require(c, &format!("/csv/magnitude_columns/{b}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut mags: IndexMap<String, f64> = csv.magnitude_columns.keys().map(|b| (b.clone(), 0.)).collect();
                let mut values = Vec::with_capacity(table.columns.len());
                let mut count = 0;
                while read_line!() > 0 {
                    let text = line.trim();
                    if text.is_empty() || text.starts_with('#') {
                        continue;
                    }
                    count += 1;
                    check_count(count, "/csv")?;
                    values.clear();
                    let mut extended = false;
                    let mut push = |token: &str| -> Result<()> {
                        if values.len() == kind {
                            extended = match token.trim() {
                                "point_source" => false,
                                "sersic" => true,
                                _ => return Err(Error::invalid("/csv/path", format!("Expected point_source or sersic on line {line_no}."))),
                            };
                            values.push(0.);
                            return Ok(());
                        }
                        let value = token
                            .trim()
                            .parse::<f64>()
                            .map_err(|_| Error::new(ErrorCode::DataCorrupt, format!("Invalid number on line {line_no}.")).at("/csv/path"))?;
                        values.push(value);
                        Ok(())
                    };
                    match delimiter {
                        Delimiter::Whitespace => text.split_whitespace().try_for_each(&mut push)?,
                        Delimiter::Comma => text.split(',').try_for_each(&mut push)?,
                        Delimiter::Char(c) => text.split(c).try_for_each(&mut push)?,
                    }
                    if values.len() != table.columns.len() {
                        return Err(Error::new(ErrorCode::DataCorrupt, format!("Wrong number of columns on line {line_no}.")).at("/csv/path"));
                    }
                    let radius = re.map_or(0., |i| values[i]);
                    if !extended && radius != 0. {
                        return Err(Error::invalid("/csv/path", format!("Point source on line {line_no} has a nonzero radius.")));
                    }
                    let profile = extended.then(|| Profile {
                        radius,
                        index: n.map_or(1., |i| values[i]),
                        ratio: q.map_or(1., |i| values[i]),
                        angle: pa.map_or(0., |i| values[i]),
                    });
                    for (m, &i) in mags.values_mut().zip(&bands) {
                        *m = values[i];
                    }
                    add(count - 1, values[x], values[y], &mags, profile, "/csv/rows")?;
                }
                check_count(count, "/csv")?;
                scene.provenance["csv_sha256"] = json!(crate::store::hex_encode(&hash.finalize()));
                scene.provenance["csv"] = json!(csv);
                count
            }
            _ => return Err(Error::invalid("", "Supply exactly one of sources or csv.")),
        };
        scene.provenance["rows"] = json!(count);
        scene.provenance["outside_centers"] = json!(outside);
        scene.provenance["outside_dropped"] = json!(dropped);
        scene.provenance["outside_policy"] = json!(self.outside);
        Ok((scene, cost))
    }
}

pub fn summary(s: &SourceData) -> Value {
    json!({
        "geometry": s.geometry, "bands": s.bands, "magnitude_system": s.magnitude_system,
        "num_stars": s.len(), "inside": s.inside.iter().filter(|&&v| v).count(),
        "num_smooth_components": s.smooth.len(), "provenance": s.provenance,
    })
}

pub fn build(ctx: &Ctx, req: CatalogRequest) -> Result<OpOutput> {
    let source = req.prepare(ctx, ctx.exec.max_stars)?;
    let mut result = summary(&source);
    let a = super::source::put_source(ctx, source, vec![])?;
    result["source_artifact_id"] = json!(a.artifact_id);
    Ok(OpOutput::new(result).with(a))
}
