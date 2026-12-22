//! Artifact listing, inspection, import, export, and aliasing.

use crate::codec::{LazyPopulation, SourceLoad, image_member, load_positions, load_source_with, positions_bundle};
use crate::ops::population::MagFrame;
use crate::store::{Manifest, Member, Store, sha256_hex};
use crate::types::{Geometry, Page};
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::spatial::Positions;
use artpop_io::csv::Column;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListRequest {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub page: Page,
}

fn brief(store: &Store, m: &Manifest) -> Value {
    let r = store.reference(m);
    json!({ "artifact_id": m.artifact_id, "kind": m.kind, "created_by": m.created_by, "bytes": r.bytes, "members": m.members.len(), "uri": r.uri })
}

pub fn list(ctx: &Ctx, req: ListRequest) -> Result<OpOutput> {
    let mut all = ctx.store().list()?;
    if let Some(k) = &req.kind {
        all.retain(|m| &m.kind == k);
    }
    let total_bytes: u64 = all.iter().map(|m| ctx.store().reference(m).bytes).sum();
    let (start, limit) = req.page.resolve(ctx.config().limits.max_page_rows)?;
    let end = (start + limit).min(all.len());
    let items: Vec<Value> = all[start.min(end)..end].iter().map(|m| brief(ctx.store(), m)).collect();
    Ok(OpOutput::new(
        json!({ "artifacts": items, "total": all.len(), "total_bytes": total_bytes, "next_cursor": if end < all.len() { json!(format!("row:{end}")) } else { Value::Null }, "retention": "kept until explicitly deleted from the artifact root" }),
    ))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectRequest {
    pub artifact_id: String,
}

pub fn inspect(ctx: &Ctx, req: InspectRequest) -> Result<OpOutput> {
    let l = ctx.store().load(&req.artifact_id, "/artifact_id", &[])?;
    let r = ctx.store().reference(&l.manifest);
    Ok(OpOutput::new(json!({ "manifest": l.manifest, "reference": r })))
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImportFormat {
    /// FITS image -> `image` artifact (header cards retained).
    Fits,
    /// CSV x/y -> `positions` artifact.
    CsvPositions,
    /// An exported `artpop-bundle-v1` directory.
    Bundle,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportRequest {
    pub format: ImportFormat,
    pub path: String,
    #[serde(default)]
    pub hdu: Option<usize>,
    #[serde(default)]
    pub extname: Option<String>,
    /// Geometry for positions.
    #[serde(default)]
    pub geometry: Option<Geometry>,
    #[serde(default)]
    pub x_pixel_column: Option<String>,
    #[serde(default)]
    pub y_pixel_column: Option<String>,
}

pub fn import(ctx: &Ctx, req: ImportRequest) -> Result<OpOutput> {
    let path = ctx.read_path(&req.path, "/path")?;
    match req.format {
        ImportFormat::Fits => {
            let f = artpop_io::fits::read_image(&path, req.hdu, req.extname.as_deref()).map_err(|e| e.at("/path"))?;
            let bunit = f
                .cards
                .iter()
                .find(|c| c.starts_with("BUNIT"))
                .and_then(|c| c.split('\'').nth(1))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "unknown".into());
            let finite = f.image.data.iter().filter(|v| v.is_finite()).count();
            if finite < f.image.data.len() {
                ctx.warn("NONFINITE_PIXELS", format!("{} pixels are not finite (e.g. BLANK).", f.image.data.len() - finite));
            }
            let meta = json!({ "width": f.image.width, "height": f.image.height, "unit": bunit, "fits_cards": f.cards, "source": { "path": path, "hdu": f.hdu_index, "image_type": f.image_type } });
            let r = ctx.put("image", meta, vec![image_member("image", &f.image, &bunit)], vec![])?;
            Ok(OpOutput::new(json!({ "image_artifact_id": r.artifact_id, "width": f.image.width, "height": f.image.height, "hdu": f.hdu_index, "header_cards": f.cards.len() })).with(r))
        }
        ImportFormat::CsvPositions => {
            let g = req.geometry.clone().ok_or_else(|| Error::invalid("/geometry", "Positions need geometry."))?;
            let text = ctx.read_text(&req.path, "/path")?;
            let t = artpop_io::csv::parse(&text, None)?;
            let x = t.require(req.x_pixel_column.as_deref().unwrap_or("x_pixel"), "/x_pixel_column")?.to_vec();
            let y = t.require(req.y_pixel_column.as_deref().unwrap_or("y_pixel"), "/y_pixel_column")?.to_vec();
            let inside: Vec<bool> = x.iter().zip(&y).map(|(a, b)| g.coordinates.inside(*a, *b, g.width, g.height)).collect();
            let n = x.len();
            let p = Positions { x, y, inside, index: None, generated: n as u64 };
            let outside = p.outside_count();
            let (meta, members) = positions_bundle(p, &g, json!({ "kind": "imported", "path": path }));
            let r = ctx.put("positions", meta, members, vec![])?;
            Ok(OpOutput::new(json!({ "positions_artifact_id": r.artifact_id, "rows": n, "outside": outside })).with(r))
        }
        ImportFormat::Bundle => {
            let mut deps = Vec::new();
            let (r, kind, same) = import_bundle(ctx, &path, &mut deps, 0)?;
            let mut out = OpOutput::new(
                json!({ "artifact_id": r.artifact_id, "kind": kind, "declared_id_matches": same, "dependencies": deps.iter().map(|d: &crate::store::ArtifactRef| &d.artifact_id).collect::<Vec<_>>() }),
            );
            for d in deps {
                out = out.with(d);
            }
            Ok(out.with(r))
        }
    }
}

/// Directory inside a bundle holding the bundles of artifacts it needs (e.g. the dust maps a source draws from).
pub const BUNDLE_DEPENDENCIES: &str = "dependencies";

/// Import one bundle directory, after the bundles in its `dependencies/` directory.
fn import_bundle(ctx: &Ctx, path: &Path, deps: &mut Vec<crate::store::ArtifactRef>, depth: usize) -> Result<(crate::store::ArtifactRef, &'static str, bool)> {
    if depth > 4 {
        return Err(Error::new(ErrorCode::DataCorrupt, "Bundle dependencies are nested too deeply."));
    }
    let dep_dir = path.join(BUNDLE_DEPENDENCIES);
    if dep_dir.is_dir() {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&dep_dir)
            .map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Cannot read {}: {e}", dep_dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir() && !p.is_symlink())
            .collect();
        dirs.sort();
        for d in dirs {
            let (r, _, _) = import_bundle(ctx, &d, deps, depth + 1)?;
            deps.push(r);
        }
    }
    let mtext =
        std::fs::read(path.join("manifest.json")).map_err(|e| Error::new(ErrorCode::DataMissing, format!("No manifest.json in {}: {e}", path.display())))?;
    let m: Manifest = serde_json::from_slice(&mtext).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Invalid manifest: {e}")))?;
    let mut members = Vec::new();
    for info in &m.members {
        if let (Some(src), Some(affine)) = (&info.derived_from, info.affine) {
            members.push(Member::derived_f64(&info.name, src, info.shape.clone(), info.unit.as_deref(), affine));
            continue;
        }
        if info.file.contains('/') || info.file.contains('\\') || info.file.contains("..") {
            return Err(Error::new(ErrorCode::DataCorrupt, "Bundle member path escapes the bundle."));
        }
        let b = std::fs::read(path.join(&info.file)).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Missing member {}: {e}", info.file)))?;
        if b.len() as u64 != info.bytes || sha256_hex(&b) != info.sha256 {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Member {} failed its digest check.", info.name)));
        }
        members.push(Member {
            name: info.name.clone(),
            dtype: info.dtype,
            shape: info.shape.clone(),
            unit: info.unit.clone(),
            media_type: info.media_type.clone(),
            bytes: b.into(),
            derived: None,
        });
    }
    let kind: &'static str = match m.kind.as_str() {
        "isochrone" => "isochrone",
        "population" => "population",
        "source" => "source",
        "psf" => "psf",
        "image" => "image",
        "observation" => "observation",
        "spatial_grid" => "spatial_grid",
        "positions" => "positions",
        "masses" => "masses",
        "filters" => "filters",
        "mask" => "mask",
        "preview" => "preview",
        "plot" => "plot",
        "dust_map" => "dust_map",
        other => return Err(Error::new(ErrorCode::UnsupportedFormat, format!("Unknown artifact kind '{other}'."))),
    };
    let (r, stored) =
        ctx.store().put(crate::store::Bundle { kind, created_by: m.created_by.clone(), inputs: m.inputs.clone(), metadata: m.metadata.clone(), members })?;
    let same = stored.artifact_id == m.artifact_id;
    if !same {
        ctx.warn("ID_RECOMPUTED", format!("Bundle declared {} but its content hashes to {} under this engine version.", m.artifact_id, stored.artifact_id));
    }
    Ok((r, kind, same))
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Fits,
    Csv,
    Json,
    Png,
    Svg,
    Bundle,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportRequest {
    pub artifact_id: String,
    pub destination: String,
    pub format: ExportFormat,
    /// Image plane for FITS (observation planes; default `image`).
    #[serde(default)]
    pub plane: Option<String>,
    /// Catalog columns for CSV.
    #[serde(default)]
    pub columns: Vec<String>,
    #[serde(default)]
    pub magnitude_frame: MagFrame,
    #[serde(default)]
    pub overwrite: bool,
}

/// Write `bytes` to `dest` atomically (temp file + rename).
pub fn write_atomic(dest: &Path, bytes: &[u8], overwrite: bool) -> Result<()> {
    if dest.exists() && !overwrite {
        return Err(Error::invalid("/destination", format!("{} exists; set overwrite to replace it.", dest.display())));
    }
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p).map_err(|e| Error::io(format!("Cannot create {}: {e}", p.display())))?;
    }
    let tmp = tmp_path(dest);
    std::fs::write(&tmp, bytes).map_err(|e| Error::io(format!("Cannot write {}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::io(format!("Cannot publish {}: {e}", dest.display()))
    })
}

/// Sink for [`write_atomic_streaming`]: buffered file writes plus a running digest.
pub struct AtomicSink {
    file: std::io::BufWriter<std::fs::File>,
    hasher: sha2::Sha256,
    path: PathBuf,
}

impl AtomicSink {
    pub fn push(&mut self, bytes: &[u8]) -> Result<()> {
        use sha2::Digest;
        use std::io::Write;
        let (written, ()) = rayon::join(|| self.file.write_all(bytes), || self.hasher.update(bytes));
        written.map_err(|e| Error::io(format!("Cannot write {}: {e}", self.path.display())))
    }
}

/// Write a file atomically from pieces produced by `fill` (temp file + rename),
/// returning the SHA-256 hex digest of the written bytes.
pub fn write_atomic_streaming(dest: &Path, overwrite: bool, fill: impl FnOnce(&mut AtomicSink) -> Result<()>) -> Result<String> {
    use sha2::Digest;
    use std::io::Write;
    if dest.exists() && !overwrite {
        return Err(Error::invalid("/destination", format!("{} exists; set overwrite to replace it.", dest.display())));
    }
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p).map_err(|e| Error::io(format!("Cannot create {}: {e}", p.display())))?;
    }
    let tmp = tmp_path(dest);
    let file = std::fs::File::create(&tmp).map_err(|e| Error::io(format!("Cannot write {}: {e}", tmp.display())))?;
    let mut sink = AtomicSink { file: std::io::BufWriter::with_capacity(1 << 20, file), hasher: sha2::Sha256::new(), path: tmp.clone() };
    let outcome = fill(&mut sink).and_then(|()| sink.file.flush().map_err(|e| Error::io(format!("Cannot write {}: {e}", tmp.display()))));
    if let Err(e) = outcome {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    drop(sink.file);
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::io(format!("Cannot publish {}: {e}", dest.display()))
    })?;
    let mut hex = String::with_capacity(64);
    for b in sink.hasher.finalize() {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

fn tmp_path(dest: &Path) -> PathBuf {
    let name = dest.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    dest.with_file_name(format!(".{name}.tmp-{}", uuid::Uuid::new_v4().simple()))
}

fn fits_key_str(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii() && !c.is_control()).take(68).collect()
}

pub fn export(ctx: &Ctx, req: ExportRequest) -> Result<OpOutput> {
    let l = ctx.store().load(&req.artifact_id, "/artifact_id", &[])?;
    let dest = ctx.read_path(&req.destination, "/destination")?;
    let kind = l.manifest.kind.clone();
    let meta = &l.manifest.metadata;
    // Digest of the bytes written, taken from memory instead of re-reading the file.
    let mut written_digest: Option<String> = None;
    let written: Value = match req.format {
        ExportFormat::Fits => {
            let member = match kind.as_str() {
                "observation" => req.plane.clone().unwrap_or_else(|| "image".into()),
                "image" => "image".into(),
                "psf" => "kernel".into(),
                "spatial_grid" => "weights".into(),
                _ => return Err(Error::new(ErrorCode::UnsupportedFormat, format!("{kind} artifacts cannot be exported as FITS images.")).at("/format")),
            };
            if !l.has(&member) {
                return Err(Error::invalid("/plane", format!("No plane '{member}'."))
                    .with_details(json!({ "available": l.manifest.members.iter().map(|m| &m.name).collect::<Vec<_>>() })));
            }
            let info = l.info(&member)?;
            if info.shape.len() != 2 {
                return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{member}' is not two-dimensional.")));
            }
            let (height, width) = (info.shape[0], info.shape[1]);
            let unit = info.unit.clone().unwrap_or_default();
            let (keys, cards) = fits_header(width, height, &unit, &member, Some(&req.artifact_id), meta);
            if dest.exists() && !req.overwrite {
                return Err(Error::invalid("/destination", format!("{} exists; set overwrite to replace it.", dest.display())));
            }
            if let Some(p) = dest.parent() {
                std::fs::create_dir_all(p).map_err(|e| Error::io(e.to_string()))?;
            }
            // The plane is streamed from the artifact into the FITS file: each
            // chunk is digest-verified, byte-swapped, hashed, and written while
            // the next one is read. The file is published only after the
            // member's digest has verified.
            let tmp = tmp_path(&dest);
            let streamed = (|| -> Result<String> {
                let mut writer = artpop_io::fits::ImageWriter::create(&tmp, width, height, &keys, &cards)?;
                l.stream_f64_bytes(&member, |chunk| writer.push_le_f64_bytes(chunk))?;
                writer.finish()
            })();
            let digest = streamed.inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })?;
            std::fs::rename(&tmp, &dest).map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                Error::io(format!("Cannot publish {}: {e}", dest.display()))
            })?;
            written_digest = Some(digest);
            json!({ "plane": member, "width": width, "height": height })
        }
        ExportFormat::Csv => {
            let (names, cols): (Vec<String>, Vec<Column<'_>>);
            let mut pop_storage: Option<artpop_core::population::Population> = None;
            let lazy_pop;
            let source;
            let positions;
            let masses;
            let iso;
            match kind.as_str() {
                "population" => {
                    if let Some(rp) = crate::recipe::RecipePopulation::try_load(&l)? {
                        let mut n = req.columns.clone();
                        if n.is_empty() {
                            n = vec!["star_id".into(), "component".into(), "initial_mass".into(), "current_mass".into()];
                            n.extend(rp.filters.iter().cloned());
                        }
                        // Stream compact recipe populations directly to CSV in O(1) RAM!
                        let digest = stream_recipe_population_csv(&dest, req.overwrite, &rp, &n, req.magnitude_frame)?;
                        written_digest = Some(digest);
                        let bytes = file_or_dir_bytes(&dest);
                        return Ok(OpOutput::new(
                            json!({ "artifact_id": req.artifact_id, "destination": dest, "format": req.format, "bytes": bytes, "sha256": written_digest, "details": { "rows": rp.num_stars, "columns": n } }),
                        ));
                    }
                    lazy_pop = LazyPopulation::load(ctx, &req.artifact_id, "/artifact_id")?;
                    let mut n = req.columns.clone();
                    if n.is_empty() {
                        n = vec!["star_id".into(), "component".into(), "initial_mass".into(), "current_mass".into()];
                        n.extend(lazy_pop.header.filters.iter().cloned());
                    }
                    cols = n
                        .iter()
                        .enumerate()
                        .map(|(i, c)| population_export_column(&lazy_pop, c, req.magnitude_frame, &format!("/columns/{i}")))
                        .collect::<Result<_>>()?;
                    names = n;
                    let _ = &mut pop_storage;
                }
                "source" => {
                    let mut n = req.columns.clone();
                    let load = SourceLoad {
                        bands: if n.is_empty() { None } else { Some(n.clone()) },
                        component: n.is_empty() || n.iter().any(|c| c == "component"),
                        star_index: n.iter().any(|c| c == "star_index"),
                        labels: n.iter().any(|c| c == "label"),
                    };
                    source = load_source_with(ctx, &req.artifact_id, "/artifact_id", &load)?;
                    let s = &source;
                    if n.is_empty() {
                        n = vec!["x_pixel".into(), "y_pixel".into(), "inside".into()];
                        n.extend(s.bands.iter().cloned());
                    }
                    cols = n
                        .iter()
                        .enumerate()
                        .map(|(i, c)| -> Result<Column<'_>> {
                            Ok(match c.as_str() {
                                "x_pixel" => Column::f64s(&s.x[..]),
                                "y_pixel" => Column::f64s(&s.y[..]),
                                "inside" => Column::bools(&s.inside[..]),
                                "component" => Column::u32s(&s.component[..]),
                                "star_index" => Column::u64s(&s.star_index[..]),
                                "label" => {
                                    let (lab, v) = s
                                        .labels
                                        .as_ref()
                                        .ok_or_else(|| Error::new(ErrorCode::DataMissing, "This source has no labels.").at(&format!("/columns/{i}")))?;
                                    match lab {
                                        crate::codec::Labels::Numeric { .. } => Column::f64s(&v[..]),
                                        crate::codec::Labels::Categorical { categories, .. } => {
                                            Column::Str(v.iter().map(|x| categories.get(*x as usize).cloned().unwrap_or_else(|| "nan".into())).collect())
                                        }
                                    }
                                }
                                band => Column::f64s(s.band_column(band, &format!("/columns/{i}"))?),
                            })
                        })
                        .collect::<Result<_>>()?;
                    names = n;
                }
                "positions" => {
                    positions = load_positions(ctx, &req.artifact_id, "/artifact_id")?.0;
                    let p = &positions;
                    let n = if req.columns.is_empty() { vec!["x_pixel".to_string(), "y_pixel".to_string()] } else { req.columns.clone() };
                    cols = n
                        .iter()
                        .enumerate()
                        .map(|(i, c)| -> Result<Column<'_>> {
                            Ok(match c.as_str() {
                                "x_pixel" => Column::f64s(&p.x[..]),
                                "y_pixel" => Column::f64s(&p.y[..]),
                                "inside" => Column::bools(&p.inside[..]),
                                "index" => Column::u64s(p.index_column()),
                                other => {
                                    return Err(Error::invalid(&format!("/columns/{i}"), format!("Unknown positions column '{other}'."))
                                        .with_details(json!({ "available": ["x_pixel", "y_pixel", "inside", "index"] })));
                                }
                            })
                        })
                        .collect::<Result<_>>()?;
                    names = n;
                }
                "masses" => {
                    masses = l.f64s("initial_mass")?;
                    names = vec!["initial_mass".into()];
                    cols = vec![Column::f64s(&masses[..])];
                }
                "isochrone" => {
                    iso = crate::codec::load_isochrone(ctx, &req.artifact_id, "/artifact_id")?;
                    let n = if req.columns.is_empty() { iso.column_names() } else { req.columns.clone() };
                    cols = n
                        .iter()
                        .enumerate()
                        .map(|(i, c)| iso.column(c).map(Column::f64s).ok_or_else(|| Error::invalid(&format!("/columns/{i}"), format!("Unknown column '{c}'."))))
                        .collect::<Result<_>>()?;
                    names = n;
                }
                _ => return Err(Error::new(ErrorCode::UnsupportedFormat, format!("{kind} artifacts have no CSV form.")).at("/format")),
            }
            let rows = cols.first().map_or(0, |c| c.len());
            // Rows are formatted in waves and each wave is written and hashed
            // while the next one is formatted.
            let digest = write_atomic_streaming(&dest, req.overwrite, |out| artpop_io::csv::write_columns_to(&names, &cols, |piece| out.push(piece)))?;
            written_digest = Some(digest);
            json!({ "rows": rows, "columns": names })
        }
        ExportFormat::Json => {
            let bytes = serde_json::to_vec_pretty(&l.manifest).unwrap();
            write_atomic(&dest, &bytes, req.overwrite)?;
            written_digest = Some(sha256_hex(&bytes));
            json!({ "content": "manifest" })
        }
        ExportFormat::Png | ExportFormat::Svg => {
            let (member, want) = if req.format == ExportFormat::Png { ("png", "preview") } else { ("svg", "plot") };
            if !l.has(member) {
                return Err(Error::new(
                    ErrorCode::UnsupportedFormat,
                    format!("Only {want} artifacts export as {member}; create one with image.preview / plot.render."),
                )
                .at("/format"));
            }
            let bytes = l.bytes(member)?;
            write_atomic(&dest, &bytes, req.overwrite)?;
            written_digest = Some(sha256_hex(&bytes));
            json!({ "member": member })
        }
        ExportFormat::Bundle => {
            // Replacing a whole directory could discard unrelated work. Only
            // reuse empty directories with explicit overwrite.
            if dest.exists() {
                if !req.overwrite || dest.is_symlink() || !dest.is_dir() {
                    return Err(Error::invalid("/destination", "Choose a fresh bundle directory."));
                }
                let mut files = std::fs::read_dir(&dest).map_err(|e| Error::io(e.to_string()))?;
                if files.next().is_some() {
                    return Err(Error::invalid("/destination", "Preserved a nonempty bundle directory. Choose a fresh destination."));
                }
            }
            let staging = tmp_path(&dest);
            let deps = write_bundle_dir(ctx, &l, &staging, 0).inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&staging);
            })?;
            if dest.exists() {
                std::fs::remove_dir(&dest).map_err(|e| Error::io(e.to_string()))?;
            }
            std::fs::rename(&staging, &dest).map_err(|e| Error::io(e.to_string()))?;
            json!({ "members": l.manifest.members.len(), "dependencies": deps })
        }
    };
    let bytes = file_or_dir_bytes(&dest);
    let sha = match written_digest {
        Some(d) if dest.is_file() => json!(d),
        _ if dest.is_file() => json!(sha256_hex(&std::fs::read(&dest).unwrap_or_default())),
        _ => Value::Null,
    };
    Ok(OpOutput::new(json!({ "artifact_id": req.artifact_id, "destination": dest, "format": req.format, "bytes": bytes, "sha256": sha, "details": written })))
}

/// Artifacts an artifact needs to be used on its own: the dust maps and light grids its metadata refers to.
fn bundle_dependencies(meta: &Value, out: &mut Vec<String>) {
    match meta {
        Value::Object(m) => {
            for (k, v) in m {
                if matches!(k.as_str(), "dust_map_artifact_id" | "grid_artifact_id")
                    && let Some(id) = v.as_str()
                    && !out.iter().any(|o| o == id)
                {
                    out.push(id.to_string());
                }
                bundle_dependencies(v, out);
            }
        }
        Value::Array(a) => a.iter().for_each(|v| bundle_dependencies(v, out)),
        _ => {}
    }
}

/// Write an artifact as a bundle directory (manifest, member files and `dependencies/`); returns the dependency IDs.
fn write_bundle_dir(ctx: &Ctx, l: &crate::store::Loaded, dir: &Path, depth: usize) -> Result<Vec<String>> {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(e.to_string()))?;
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&l.manifest).unwrap()).map_err(|e| Error::io(e.to_string()))?;
    for m in &l.manifest.members {
        if m.is_derived() {
            continue;
        }
        std::fs::write(dir.join(&m.file), l.bytes(&m.name)?).map_err(|e| Error::io(e.to_string()))?;
    }
    let mut deps = Vec::new();
    if depth < 4 {
        bundle_dependencies(&l.manifest.metadata, &mut deps);
    }
    for id in &deps {
        let dl = ctx.store().load(id, "/artifact_id", &[])?;
        let name = id.trim_start_matches("sha256:");
        write_bundle_dir(ctx, &dl, &dir.join(BUNDLE_DEPENDENCIES).join(name), depth + 1)?;
    }
    Ok(deps)
}

/// One population column for CSV export, read on demand. Apparent magnitudes
/// add each star's component offset exactly as `Population::apparent_mags`.
fn population_export_column<'a>(p: &'a LazyPopulation, name: &str, frame: MagFrame, pointer: &str) -> Result<Column<'a>> {
    let h = &p.header;
    let n = p.len();
    let l = &p.loaded;
    Ok(match name {
        "star_id" => Column::u64s(if l.has("star_id") { l.u64s("star_id")? } else { (0..n as u64).collect::<Vec<u64>>() }),
        "component" => Column::u32s(p.component()?.unwrap_or_else(|| vec![0; n])),
        "initial_mass" => Column::f64s(l.f64s("initial_mass")?),
        "current_mass" | "star_mass" => Column::f64s(l.f64s("current_mass")?),
        "eep" | "log_L" | "log_Teff" => {
            let member = if name == "eep" { "eep" } else { name };
            if !l.has(member) {
                return Err(Error::new(ErrorCode::DataMissing, format!("This population has no {name} column.")).at(pointer));
            }
            Column::f64s(l.f64s(member)?)
        }
        "phase" => {
            let eep = p.eep()?.ok_or_else(|| Error::new(ErrorCode::DataMissing, "Phases need EEP values.").at(pointer))?;
            Column::Str(eep.iter().map(|e| artpop_core::population::phase_label(*e).to_string()).collect())
        }
        band => {
            let b = h.filter_index(band, pointer)?;
            let mut col = p.abs_mags(b)?;
            if frame == MagFrame::Apparent {
                let offsets: Vec<f64> = h.components.iter().map(|c| c.distance_modulus() + c.extinction[b]).collect();
                match p.component()? {
                    Some(comp) => {
                        for (m, c) in col.iter_mut().zip(&comp) {
                            *m += offsets[*c as usize];
                        }
                    }
                    None => {
                        for m in col.iter_mut() {
                            *m += offsets[0];
                        }
                    }
                }
            }
            Column::f64s(col)
        }
    })
}

fn file_or_dir_bytes(p: &Path) -> u64 {
    if p.is_file() {
        return p.metadata().map(|m| m.len()).unwrap_or(0);
    }
    std::fs::read_dir(p).map(|rd| rd.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0)
}

type FitsKeys = Vec<(&'static str, artpop_io::fits::Key, &'static str)>;

fn fits_header(width: usize, height: usize, unit: &str, member: &str, artifact_id: Option<&str>, meta: &Value) -> (FitsKeys, Vec<String>) {
    use artpop_io::fits::Key;
    let mut keys: Vec<(&str, Key, &str)> =
        vec![("BUNIT", Key::Str(fits_key_str(unit)), "pixel unit"), ("PLANE", Key::Str(fits_key_str(member)), "artpop-rust plane")];
    if let Some(aid) = artifact_id {
        keys.push(("ARTPOPID", Key::Str(aid.trim_start_matches("sha256:").to_string()), "artifact SHA-256"));
    }
    keys.push(("ARTPOPV", Key::Str(format!("artpop-rust {}", artpop_core::ENGINE_VERSION)), "engine"));
    keys.push(("ALGPROF", Key::Str(artpop_core::ALGORITHM_PROFILE.into()), "algorithm profile"));
    if let Some(b) = meta.get("bandpass").and_then(Value::as_str) {
        keys.push(("BANDPASS", Key::Str(fits_key_str(b)), "filter"));
        keys.push(("FILTER", Key::Str(fits_key_str(b)), "filter bandpass"));
    }
    if let Some(ms) = meta.get("magnitude_system").and_then(Value::as_str) {
        keys.push(("MAGSYS", Key::Str(fits_key_str(ms)), "magnitude system"));
    }
    for (k, field, c) in [
        ("ZPT", "zpt", "magnitude zero point"),
        ("EXPTIME", "exposure_s", "exposure [s]"),
        ("SKYCNTS", "sky_counts", "sky counts per pixel"),
        ("CALIB", "calibration", "flux per count"),
        ("RDNOISE", "read_noise", "read noise [e-]"),
    ] {
        if let Some(v) = meta.get(field).and_then(Value::as_f64) {
            keys.push((k, Key::F64(v), c));
        }
    }
    if let Some(c) = meta.pointer("/geometry/coordinates").and_then(Value::as_str) {
        keys.push(("PIXCONV", Key::Str(c.into()), "pixel coordinate convention"));
    }
    let cards: Vec<String> = meta.get("fits_cards").and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or_default();
    if let Some(ps) = meta.pointer("/geometry/pixel_scale_arcsec").and_then(Value::as_f64)
        && ps > 0.0
        && ps.is_finite()
    {
        keys.push(("PIXSCALE", Key::F64(ps), "pixel scale [arcsec/pixel]"));
        let has_wcs = cards.iter().any(|c| c.starts_with("CTYPE1") || c.starts_with("CD1_1") || c.starts_with("CDELT1"));
        if !has_wcs {
            let deg = ps / 3600.0;
            keys.push(("WCSAXES", Key::I64(2), "synthetic tangent-plane WCS"));
            keys.push(("RADESYS", Key::Str("ICRS".into()), "synthetic coordinate reference frame"));
            keys.push(("CTYPE1", Key::Str("RA---TAN".into()), "tangent-plane RA"));
            keys.push(("CTYPE2", Key::Str("DEC--TAN".into()), "tangent-plane Dec"));
            keys.push(("CUNIT1", Key::Str("deg".into()), "axis 1 unit"));
            keys.push(("CUNIT2", Key::Str("deg".into()), "axis 2 unit"));
            keys.push(("CRPIX1", Key::F64((width as f64 + 1.0) * 0.5), "reference pixel X (1-based)"));
            keys.push(("CRPIX2", Key::F64((height as f64 + 1.0) * 0.5), "reference pixel Y (1-based)"));
            keys.push(("CRVAL1", Key::F64(0.0), "synthetic reference RA [deg]"));
            keys.push(("CRVAL2", Key::F64(0.0), "synthetic reference Dec [deg]"));
            keys.push(("CDELT1", Key::F64(-deg), "pixel scale along axis 1 [deg/pixel]"));
            keys.push(("CDELT2", Key::F64(deg), "pixel scale along axis 2 [deg/pixel]"));
        }
    }
    (keys, cards)
}

/// Export an in-memory f64 image slice (optionally applying an exact affine
/// transform on the fly in 2 MiB chunks) directly to FITS atomically.
#[allow(clippy::too_many_arguments)]
pub fn export_fits_slice_in_memory(
    dest: &Path,
    overwrite: bool,
    width: usize,
    height: usize,
    data: &[f64],
    affine: Option<crate::store::AffineTransform>,
    artifact_id: Option<&str>,
    member: &str,
    unit: &str,
    meta: &Value,
    compute_digest: bool,
) -> Result<String> {
    if dest.exists() && !overwrite {
        return Err(Error::invalid("/destination", format!("{} exists; set overwrite to replace it.", dest.display())));
    }
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p).map_err(|e| Error::io(e.to_string()))?;
    }
    let (keys, cards) = fits_header(width, height, unit, member, artifact_id, meta);
    let tmp = tmp_path(dest);
    let streamed = (|| -> Result<String> {
        let mut writer = artpop_io::fits::ImageWriter::create_with_digest(&tmp, width, height, &keys, &cards, compute_digest)?;
        const CHUNK_F64: usize = 1 << 18; // 2 MiB chunks (4 syscalls per 8 MiB plane)
        match affine {
            None => {
                for ch in data.chunks(CHUNK_F64) {
                    writer.push_f64s(ch)?;
                }
            }
            Some(af) => {
                let mut scratch = vec![0.0f64; CHUNK_F64.min(data.len())];
                for ch in data.chunks(CHUNK_F64) {
                    let s = &mut scratch[..ch.len()];
                    s.copy_from_slice(ch);
                    af.apply_slice_in_place(s);
                    writer.push_f64s(s)?;
                }
            }
        }
        writer.finish()
    })();
    let digest = streamed.inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::io(format!("Cannot publish {}: {e}", dest.display()))
    })?;
    Ok(digest)
}

#[allow(clippy::too_many_arguments)]
pub fn export_fits_in_memory(
    dest: &Path,
    overwrite: bool,
    image: &artpop_core::image::Image,
    affine: Option<crate::store::AffineTransform>,
    artifact_id: Option<&str>,
    member: &str,
    unit: &str,
    meta: &Value,
    compute_digest: bool,
) -> Result<String> {
    export_fits_slice_in_memory(dest, overwrite, image.width, image.height, &image.data, affine, artifact_id, member, unit, meta, compute_digest)
}

/// Stream a recipe-backed population directly to CSV in O(1) RAM (no full
/// catalog materialization).
pub fn stream_recipe_population_csv(dest: &Path, overwrite: bool, rp: &crate::recipe::RecipePopulation, names: &[String], frame: MagFrame) -> Result<String> {
    enum ColKind {
        StarId,
        Component,
        InitialMass,
        CurrentMass,
        Eep,
        LogL,
        LogTeff,
        Phase,
        Band(usize),
    }
    let mut kinds = Vec::with_capacity(names.len());
    for (i, c) in names.iter().enumerate() {
        let ptr = format!("/columns/{i}");
        kinds.push(match c.as_str() {
            "star_id" => ColKind::StarId,
            "component" => ColKind::Component,
            "initial_mass" => ColKind::InitialMass,
            "current_mass" | "star_mass" => ColKind::CurrentMass,
            "eep" => {
                if !rp.has_eep {
                    return Err(Error::new(ErrorCode::DataMissing, "This population has no eep column.").at(&ptr));
                }
                ColKind::Eep
            }
            "log_L" => {
                if !rp.isochrones.iter().all(|x| x.log_l.is_some()) {
                    return Err(Error::new(ErrorCode::DataMissing, "This population has no log_L column.").at(&ptr));
                }
                ColKind::LogL
            }
            "log_Teff" => {
                if !rp.isochrones.iter().all(|x| x.log_teff.is_some()) {
                    return Err(Error::new(ErrorCode::DataMissing, "This population has no log_Teff column.").at(&ptr));
                }
                ColKind::LogTeff
            }
            "phase" => {
                if !rp.has_eep {
                    return Err(Error::new(ErrorCode::DataMissing, "Phases need EEP values.").at(&ptr));
                }
                ColKind::Phase
            }
            band => ColKind::Band(rp.filter_index(band, &ptr)?),
        });
    }
    write_atomic_streaming(dest, overwrite, |out| {
        let mut header = names.join(",");
        header.push('\n');
        out.push(header.as_bytes())?;
        let mut global_star = 0u64;
        for (ci, (comp, (rec, iso))) in rp.components.iter().zip(rp.recipes.iter().zip(&rp.isochrones)).enumerate() {
            let mut iso_cols: Vec<&[f64]> = Vec::new();
            let mut col_map: Vec<Option<usize>> = Vec::with_capacity(kinds.len());
            for k in &kinds {
                let idx = match *k {
                    ColKind::CurrentMass => {
                        let i = iso_cols.len();
                        iso_cols.push(&iso.current_mass);
                        Some(i)
                    }
                    ColKind::Eep | ColKind::Phase => {
                        let i = iso_cols.len();
                        iso_cols.push(iso.eep.as_deref().unwrap());
                        Some(i)
                    }
                    ColKind::LogL => {
                        let i = iso_cols.len();
                        iso_cols.push(iso.log_l.as_deref().unwrap());
                        Some(i)
                    }
                    ColKind::LogTeff => {
                        let i = iso_cols.len();
                        iso_cols.push(iso.log_teff.as_deref().unwrap());
                        Some(i)
                    }
                    ColKind::Band(b) => {
                        let i = iso_cols.len();
                        iso_cols.push(&iso.mags[b]);
                        Some(i)
                    }
                    _ => None,
                };
                col_map.push(idx);
            }
            let prep = (!iso_cols.is_empty()).then(|| artpop_core::isochrone::PreparedIsochrone::new(&iso.initial_mass, &iso_cols));
            let mut br = Vec::new();
            rec.recipe.stream_masses_ordered(iso, |ms| {
                let len = ms.len();
                let mut evals: Vec<Vec<f64>> = vec![Vec::new(); iso_cols.len()];
                if let Some(ref pi) = prep {
                    br.resize(len, 0);
                    pi.brackets_into(ms, &mut br);
                    for (idx, dst) in evals.iter_mut().enumerate() {
                        dst.resize(len, 0.0);
                        pi.eval_column_into(idx, ms, &br, dst);
                    }
                }
                let star_ids: Vec<u64> = (global_star..global_star + len as u64).collect();
                let comp_ids: Vec<u32> = vec![ci as u32; len];
                global_star += len as u64;
                // Apply apparent offsets to band columns in place.
                for (k, mapped) in kinds.iter().zip(&col_map) {
                    if let (ColKind::Band(b), Some(ei)) = (k, mapped)
                        && frame == MagFrame::Apparent
                    {
                        let off = comp.distance_modulus() + comp.extinction[*b];
                        for v in &mut evals[*ei] {
                            *v += off;
                        }
                    }
                }
                let mut cols: Vec<Column<'_>> = Vec::with_capacity(kinds.len());
                for (k, mapped) in kinds.iter().zip(&col_map) {
                    cols.push(match k {
                        ColKind::StarId => Column::u64s(&star_ids[..]),
                        ColKind::Component => Column::u32s(&comp_ids[..]),
                        ColKind::InitialMass => Column::f64s(ms),
                        ColKind::Phase => {
                            let eeps = &evals[mapped.unwrap()];
                            Column::Str(eeps.iter().map(|e| artpop_core::population::phase_label(*e).to_string()).collect())
                        }
                        _ => Column::f64s(&evals[mapped.unwrap()][..]),
                    });
                }
                // Format rows of this block in parallel and write without repeating the header.
                let mut first = true;
                artpop_io::csv::write_columns_to(names, &cols, |piece| {
                    if first {
                        first = false;
                        return Ok(());
                    }
                    out.push(piece)
                })
            })?;
        }
        Ok(())
    })
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CloneRequest {
    pub artifact_id: String,
    /// Optional physical copy as a portable bundle directory.
    #[serde(default)]
    pub export_destination: Option<String>,
}

pub fn clone(ctx: &Ctx, req: CloneRequest) -> Result<OpOutput> {
    let l = ctx.store().load(&req.artifact_id, "/artifact_id", &[])?;
    let r = ctx.store().reference(&l.manifest);
    let mut res = json!({ "artifact_id": req.artifact_id, "alias": true, "note": "Artifacts are immutable and content-addressed; the alias is the same ID." });
    if let Some(d) = &req.export_destination {
        let out = export(
            ctx,
            ExportRequest {
                artifact_id: req.artifact_id.clone(),
                destination: d.clone(),
                format: ExportFormat::Bundle,
                plane: None,
                columns: vec![],
                magnitude_frame: MagFrame::Apparent,
                overwrite: false,
            },
        )?;
        res["export"] = out.result;
    }
    Ok(OpOutput::new(res).with(r))
}
