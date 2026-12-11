//! Model datasets: explicit registration, verification, and download.
//!
//! Supports MIST v2.5 (default, alpha-enhanced; Dotter et al. 2026) and MIST v1.2
//! (ArtPop 0.1.2 parity). A dataset is usable only after a manifest exists in
//! `<data_dir>/manifests/<dataset_id>.json` (written by `data.import` or
//! `data.fetch`). A directory without a manifest is never a cache hit.
//! Files are re-hashed against the manifest whenever they are read.

use crate::store::sha256_hex;
use crate::{Ctx, OpOutput};
use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::mist::{self, MistVersion};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Canonical MIST v2.5 archive directory (`<base>/<SYSTEM>.txz`).
pub const DEFAULT_MIST_V2_5_BASE_URL: &str = "https://mist.science/data/tarballs_v2.5/isos";

/// Default fast-mirror index URL hosting per-composition Zstd-compressed MIST v2.5 assets.
pub const DEFAULT_MIST_V2_5_MIRROR_INDEX_URL: &str =
    "https://github.com/johnnygreco/artpop-rust-mist-data/releases/download/v2.5-r1/mist-v2.5-index.json";

/// Curated hero photometric systems served by the default MIST v2.5 fast mirror
/// (`rotation = 0.4`, `[a/Fe] in {0.0, +0.4}`, full 15-point `[Fe/H]` grid).
pub const FAST_MIRROR_SYSTEMS: &[&str] = &[
    "LSST",
    "Roman",
    "HST_ACS_WFC",
    "JWST",
    "HSC",
    "UBVRIplus",
];
pub const FAST_MIRROR_ROTATIONS: &[f64] = &[0.4];
pub const FAST_MIRROR_AFES: &[f64] = &[0.0, 0.4];

/// Canonical MIST v1.2 archive directory (`<base>/MIST_v1.2_vvcrit<rot>_<SYSTEM>.txz`).
pub const DEFAULT_MIST_V1_2_BASE_URL: &str = "https://mist.science/data/tarballs_v1.2";

/// Default archive base URL (MIST v2.5).
pub const DEFAULT_MIST_BASE_URL: &str = DEFAULT_MIST_V2_5_BASE_URL;

fn resolve_mirror_index_url(req_override: &Option<String>) -> String {
    if let Some(u) = req_override {
        return u.clone();
    }
    if let Ok(u) = std::env::var("ARTPOP_MIST_MIRROR_URL")
        && !u.trim().is_empty()
    {
        return u.trim().to_string();
    }
    DEFAULT_MIST_V2_5_MIRROR_INDEX_URL.to_string()
}

/// Archive digests observed with `data.fetch` (dataset, SHA-256, bytes, date).
/// Used automatically when a request does not pin `expected_sha256`.
pub const PINNED_ARCHIVES: &[(&str, &str, u64, &str)] = &[
    ("mist-v1.2-vvcrit0.4-LSST", "3d80c4ded7b7f9677984d48ac3fa379b2e959f05029967cc24c332bcb410f4a1", 85_410_956, "2026-10-12"),
];

fn default_entry_rot() -> f64 {
    0.4
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
    pub feh: f64,
    #[serde(default)]
    pub afe: f64,
    #[serde(default = "default_entry_rot")]
    pub rotation: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub schema_version: String,
    pub dataset_id: String,
    pub provider: String,
    pub version: String,
    pub rotation: f64,
    pub alpha_enhancement: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rotations: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alpha_enhancements: Vec<f64>,
    pub photometric_system: String,
    pub root: PathBuf,
    pub files: Vec<FileEntry>,
    pub missing_artpop_grid_feh: Vec<f64>,
    pub complete: bool,
    pub registered_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_bytes: Option<u64>,
    pub manifest_id: String,
}

pub fn dataset_id(rotation: f64, system: &str) -> String {
    dataset_id_for(MistVersion::V1_2, rotation, system)
}

pub fn dataset_id_for(ver: MistVersion, rotation: f64, system: &str) -> String {
    match ver {
        MistVersion::V2_5 => format!("mist-v2.5-{system}"),
        MistVersion::V1_2 => format!("mist-v1.2-vvcrit{rotation:.1}-{system}"),
    }
}

fn data_dir(ctx: &Ctx, override_dir: &Option<String>, pointer: &str) -> Result<PathBuf> {
    if let Some(d) = override_dir {
        return ctx.read_path(d, pointer);
    }
    ctx.config().data_dir.clone().ok_or_else(|| {
        Error::new(ErrorCode::DataMissing, "No data directory is configured. Set ARTPOP_DATA_DIR, pass --data-dir, or give data_dir in the request.")
            .at(pointer)
    })
}

fn manifest_path(dir: &Path, id: &str) -> PathBuf {
    dir.join("manifests").join(format!("{id}.json"))
}

fn v2_5_missing_feh(files: &[FileEntry], rotations: &[f64], afes: &[f64]) -> Vec<f64> {
    let feh_grid = mist::feh_grid_for(MistVersion::V2_5);
    let mut missing = Vec::new();
    for &feh in &feh_grid {
        let ok = rotations.iter().all(|&rot| {
            afes.iter().all(|&afe| {
                !mist::has_grid_point(MistVersion::V2_5, feh, afe)
                    || files.iter().any(|e| (e.feh - feh).abs() < 1e-6 && (e.afe - afe).abs() < 1e-6 && (e.rotation - rot).abs() < 1e-6)
            })
        });
        if !ok {
            missing.push(feh);
        }
    }
    missing
}

/// Recompute MIST v2.5 completeness against the current `[Fe/H]` grid so manifests
/// written under older releases (which expected nonexistent `-2.75`/`-2.25` points)
/// upgrade cleanly on read without triggering a 1 GB re-download.
fn manifest_completeness(m: &DatasetManifest) -> (bool, Vec<f64>) {
    if m.version == "2.5" && !m.files.is_empty() {
        let rots = if m.rotations.is_empty() { vec![m.rotation] } else { m.rotations.clone() };
        let afes = if m.alpha_enhancements.is_empty() { vec![m.alpha_enhancement] } else { m.alpha_enhancements.clone() };
        let missing = v2_5_missing_feh(&m.files, &rots, &afes);
        return (missing.is_empty(), missing);
    }
    (m.complete, m.missing_artpop_grid_feh.clone())
}

pub fn registered(ctx: &Ctx) -> Result<Vec<Value>> {
    let Some(dir) = ctx.config().data_dir.clone() else { return Ok(vec![]) };
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("manifests")) {
        for e in rd.flatten() {
            if let Ok(m) = std::fs::read(e.path()).map_err(|_| ()).and_then(|b| serde_json::from_slice::<DatasetManifest>(&b).map_err(|_| ())) {
                let (complete, _) = manifest_completeness(&m);
                out.push(json!({
                    "dataset_id": m.dataset_id,
                    "version": m.version,
                    "photometric_system": m.photometric_system,
                    "rotation": m.rotation,
                    "rotations": if m.rotations.is_empty() { vec![m.rotation] } else { m.rotations },
                    "alpha_enhancements": if m.alpha_enhancements.is_empty() { vec![m.alpha_enhancement] } else { m.alpha_enhancements },
                    "complete": complete,
                    "files": m.files.len(),
                    "root": m.root,
                    "manifest_id": m.manifest_id,
                }));
            }
        }
    }
    out.sort_by(|a, b| a["dataset_id"].as_str().cmp(&b["dataset_id"].as_str()));
    Ok(out)
}

pub fn load_manifest(ctx: &Ctx, data_dir_override: &Option<String>, rotation: f64, system: &str, pointer: &str) -> Result<DatasetManifest> {
    load_manifest_for(ctx, data_dir_override, MistVersion::V1_2, rotation, system, pointer)
}

pub fn load_manifest_for(ctx: &Ctx, data_dir_override: &Option<String>, ver: MistVersion, rotation: f64, system: &str, pointer: &str) -> Result<DatasetManifest> {
    let id = dataset_id_for(ver, rotation, system);
    let dir = data_dir(ctx, data_dir_override, pointer)?;
    let p = manifest_path(&dir, &id);
    let bytes = std::fs::read(&p).map_err(|_| {
        let fetch_req = match ver {
            MistVersion::V2_5 => json!({
                "schema_version": "1",
                "version": "2.5",
                "photometric_system": system,
                "rotation": rotation,
                "alpha_enhancements": [0.0, 0.4]
            }),
            MistVersion::V1_2 => json!({ "schema_version": "1", "version": "1.2", "photometric_system": system, "rotation": rotation }),
        };
        let mut details = json!({
            "dataset_id": id,
            "version": ver.as_str(),
            "fetch_request": { "operation": "data.fetch", "request": fetch_req },
            "import_request": { "operation": "data.import", "request": { "schema_version": "1", "path": format!("/path/to/{}", mist::grid_directory_for(ver, rotation, system)) } },
        });
        // If a MIST v2.5 dataset is missing but an existing MIST v1.2 grid for the same system
        // is already registered, point the caller at `version: "1.2"` before suggesting a ~1 GB download.
        if ver == MistVersion::V2_5
            && let Some(v12_sys) = artpop_core::filters::catalog().canonical_system(system)
        {
            let v12_id = dataset_id_for(MistVersion::V1_2, rotation, v12_sys);
            if manifest_path(&dir, &v12_id).is_file() {
                details["existing_v1_2_dataset"] = json!(v12_id);
                details["use_v1_2_hint"] = json!(format!("MIST v1.2 dataset '{v12_id}' is already registered; pass version=\"1.2\" to use it without downloading MIST v2.5."));
            }
        }
        Error::new(ErrorCode::DataMissing, format!("MIST dataset {id} is not registered in {}.", dir.display()))
            .at(pointer)
            .with_details(details)
    })?;
    serde_json::from_slice(&bytes).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Dataset manifest {} is malformed: {e}", p.display())))
}

/// Read one registered file, verifying size and digest.
pub fn read_verified(m: &DatasetManifest, name: &str) -> Result<String> {
    read_verified_parse(m, name, |text| Ok(text.to_string()))
}

/// Read one registered file and parse it, verifying size and digest. The
/// digest is computed concurrently with `parse`; nothing parsed from a file
/// that fails verification is ever returned.
pub fn read_verified_parse<T: Send>(m: &DatasetManifest, name: &str, parse: impl FnOnce(&str) -> Result<T> + Send) -> Result<T> {
    let entry = m.files.iter().find(|f| f.name == name).ok_or_else(|| {
        Error::new(ErrorCode::DataMissing, format!("{name} is not part of dataset {}.", m.dataset_id))
            .with_details(json!({ "available": m.files.iter().map(|f| &f.name).collect::<Vec<_>>() }))
    })?;
    let p = m.root.join(name);
    let bytes = std::fs::read(&p).map_err(|e| Error::new(ErrorCode::DataMissing, format!("Cannot read {}: {e}", p.display())))?;
    let corrupt = || Error::new(ErrorCode::DataCorrupt, format!("{} does not match its registered size/digest; re-run data.verify, data.import, or data.fetch with force=true.", p.display()));
    if bytes.len() as u64 != entry.bytes {
        return Err(corrupt());
    }
    let (verified, parsed) = rayon::join(
        || sha256_hex(&bytes) == entry.sha256,
        || std::str::from_utf8(&bytes).map_err(|_| Error::new(ErrorCode::DataCorrupt, format!("{} is not UTF-8 text.", p.display()))).and_then(parse),
    );
    if !verified {
        return Err(corrupt());
    }
    parsed
}

fn parse_v1_2_dir_name(name: &str) -> Option<(f64, String)> {
    let rest = name.strip_prefix("MIST_v1.2_vvcrit")?;
    let (rot, system) = rest.split_once('_')?;
    Some((rot.parse().ok()?, system.to_string()))
}

fn parse_v2_5_dir_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("MIST_v2.5_")?;
    if rest.is_empty() { None } else { Some(rest.to_string()) }
}

fn header_matches_system(header_psys: &str, system: &str) -> bool {
    let hp = header_psys.to_ascii_lowercase();
    let sys = system.to_ascii_lowercase();
    if hp.starts_with(&sys) || hp.contains(&sys) {
        return true;
    }
    // Common MIST header display labels that differ slightly from archive identifiers.
    match system {
        "HST_ACS_WFC" | "HST_ACSWF" => hp.contains("acs/wfc"),
        "HST_ACS_HRC" | "HST_ACSHR" => hp.contains("acs/hrc"),
        "HST_WFC3" => hp.contains("wfc3"),
        "HST_WFPC2" => hp.contains("wfpc2"),
        "UBVRIplus" => hp.contains("ubv") || hp.contains("2mass"),
        "CFHTugriz" => hp.contains("cfht"),
        "SDSSugriz" => hp.contains("sdss"),
        "WashDDOuvby" => hp.contains("washington") || hp.contains("ddo51"),
        "SPITZER" => hp.contains("spitzer") || hp.contains("irac"),
        "SPLUS" => hp.contains("splus") || hp.contains("s-plus"),
        "PanSTARRS" => hp.contains("panstarrs") || hp.contains("pan-starrs"),
        "IPHAS" => hp.contains("iphas"),
        "NIRISS" => hp.contains("niriss"),
        _ => false,
    }
}

fn build_v2_5_manifest(root: &Path, system: String, mut files: Vec<FileEntry>, registered_by: &str) -> Result<DatasetManifest> {
    if files.is_empty() {
        return Err(Error::new(ErrorCode::DataMissing, format!("{} contains no MIST v2.5 isochrone files.", root.display())));
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    let mut rotations: Vec<f64> = Vec::new();
    let mut afes: Vec<f64> = Vec::new();
    for f in &files {
        if !rotations.iter().any(|&r| (r - f.rotation).abs() < 1e-6) {
            rotations.push(f.rotation);
        }
        if !afes.iter().any(|&a| (a - f.afe).abs() < 1e-6) {
            afes.push(f.afe);
        }
    }
    rotations.sort_by(f64::total_cmp);
    afes.sort_by(f64::total_cmp);

    let missing_feh = v2_5_missing_feh(&files, &rotations, &afes);
    let id = dataset_id_for(MistVersion::V2_5, rotations[0], &system);
    let mut m = DatasetManifest {
        schema_version: "1".into(),
        dataset_id: id,
        provider: "MIST".into(),
        version: "2.5".into(),
        rotation: rotations[0],
        alpha_enhancement: if afes.iter().any(|&a| a.abs() < 1e-6) { 0.0 } else { afes[0] },
        rotations,
        alpha_enhancements: afes,
        photometric_system: system,
        root: root.to_path_buf(),
        complete: missing_feh.is_empty(),
        missing_artpop_grid_feh: missing_feh,
        files,
        registered_by: registered_by.into(),
        source_url: None,
        archive_sha256: None,
        archive_bytes: None,
        manifest_id: String::new(),
    };
    m.manifest_id = content_id(&m);
    Ok(m)
}

/// Scan a MIST v2.5 (`MIST_v2.5_<SYSTEM>`) or v1.2 (`MIST_v1.2_vvcrit<rot>_<SYSTEM>`)
/// directory in parallel and build (but do not write) its manifest.
fn scan(root: &Path, registered_by: &str) -> Result<DatasetManifest> {
    use rayon::prelude::*;
    let name = root.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let mut entries: Vec<_> = std::fs::read_dir(root)
        .map_err(|e| Error::io(format!("Cannot list {}: {e}", root.display())))?
        .flatten()
        .collect();
    entries.sort_by_key(|e| e.file_name());

    // 1. MIST v1.2 directory (`MIST_v1.2_vvcrit<rot>_<SYSTEM>`).
    if let Some((rotation, raw_sys)) = parse_v1_2_dir_name(name) {
        let catalog = artpop_core::filters::catalog();
        let system = catalog
            .canonical_system(&raw_sys)
            .map(String::from)
            .ok_or_else(|| Error::invalid("/path", format!("Unknown photometric system '{raw_sys}'.")).with_details(json!({ "available": catalog.systems })))?;
        if !mist::ROTATIONS.contains(&rotation) {
            return Err(Error::invalid("/path", "MIST rotation must be 0.0 or 0.4."));
        }
        let iso_paths: Vec<(String, PathBuf)> = entries
            .into_iter()
            .filter_map(|e| {
                let fname = e.file_name().to_string_lossy().to_string();
                fname.ends_with(".iso.cmd").then_some((fname, e.path()))
            })
            .collect();
        if iso_paths.is_empty() {
            return Err(Error::new(ErrorCode::DataMissing, format!("{} contains no .iso.cmd files.", root.display())));
        }
        let mut files: Vec<FileEntry> = iso_paths
            .par_iter()
            .map(|(fname, p)| -> Result<FileEntry> {
                let bytes = std::fs::read(p).map_err(|err| Error::io(format!("Cannot read {}: {err}", p.display())))?;
                let head = std::str::from_utf8(&bytes[..bytes.len().min(4096)]).map_err(|_| Error::new(ErrorCode::DataCorrupt, format!("{fname} is not UTF-8.")))?;
                let h = mist::parse_header(head).map_err(|err| Error::new(ErrorCode::DataCorrupt, format!("{fname}: {}", err.message)))?;
                if (h.v_vcrit - rotation).abs() > 1e-6 || !header_matches_system(&h.photometric_system, &system) {
                    return Err(Error::new(ErrorCode::ModelAlignment, format!("{fname} header ({} v/vcrit={}) does not match the directory.", h.photometric_system, h.v_vcrit)));
                }
                Ok(FileEntry { name: fname.clone(), bytes: bytes.len() as u64, sha256: sha256_hex(&bytes), feh: h.feh, afe: h.afe, rotation: h.v_vcrit })
            })
            .collect::<Result<_>>()?;
        files.sort_by(|a, b| a.name.cmp(&b.name));
        let missing: Vec<f64> = mist::feh_grid()
            .into_iter()
            .filter(|f| !files.iter().any(|e| e.name == mist::file_name(*f, rotation, &system)))
            .collect();
        let id = dataset_id_for(MistVersion::V1_2, rotation, &system);
        let mut m = DatasetManifest {
            schema_version: "1".into(),
            dataset_id: id,
            provider: "MIST".into(),
            version: "1.2".into(),
            rotation,
            alpha_enhancement: 0.0,
            rotations: vec![rotation],
            alpha_enhancements: vec![0.0],
            photometric_system: system,
            root: root.to_path_buf(),
            complete: missing.is_empty(),
            missing_artpop_grid_feh: missing,
            files,
            registered_by: registered_by.into(),
            source_url: None,
            archive_sha256: None,
            archive_bytes: None,
            manifest_id: String::new(),
        };
        m.manifest_id = content_id(&m);
        return Ok(m);
    }

    // 2. MIST v2.5 directory (`MIST_v2.5_<SYSTEM>` or any dir containing `feh_*_full.iso.<SYSTEM>` files).
    let v25_paths: Vec<(String, PathBuf, String)> = entries
        .into_iter()
        .filter_map(|e| {
            let fname = e.file_name().to_string_lossy().to_string();
            let (_, _, _, sys) = mist::parse_v2_5_filename(&fname)?;
            Some((fname, e.path(), sys))
        })
        .collect();
    if v25_paths.is_empty() {
        return Err(Error::invalid(
            "/path",
            format!("'{name}' is neither a MIST v2.5 directory (`MIST_v2.5_<SYSTEM>` with `feh_*_full.iso.<SYSTEM>` files) nor a MIST v1.2 directory (`MIST_v1.2_vvcrit<rot>_<SYSTEM>`)."),
        ));
    }
    let inferred_sys = parse_v2_5_dir_name(name).unwrap_or_else(|| v25_paths[0].2.clone());
    let system = mist::canonical_v2_5_system(&inferred_sys)
        .map(String::from)
        .ok_or_else(|| Error::invalid("/path", format!("Unknown MIST v2.5 photometric system '{inferred_sys}'.")).with_details(json!({ "available": mist::V2_5_SYSTEMS })))?;

    let files: Vec<FileEntry> = v25_paths
        .par_iter()
        .map(|(fname, p, file_sys)| -> Result<FileEntry> {
            let can_file_sys = mist::canonical_v2_5_system(file_sys).unwrap_or(file_sys.as_str());
            if can_file_sys != system {
                return Err(Error::new(ErrorCode::ModelAlignment, format!("{fname} belongs to '{can_file_sys}', expected '{system}'.")));
            }
            let bytes = std::fs::read(p).map_err(|err| Error::io(format!("Cannot read {}: {err}", p.display())))?;
            let head = std::str::from_utf8(&bytes[..bytes.len().min(4096)]).map_err(|_| Error::new(ErrorCode::DataCorrupt, format!("{fname} is not UTF-8.")))?;
            let h = mist::parse_header(head).map_err(|err| Error::new(ErrorCode::DataCorrupt, format!("{fname}: {}", err.message)))?;
            if !h.mist_version.starts_with("2.5") {
                return Err(Error::new(ErrorCode::ModelAlignment, format!("{fname} header reports MIST version '{}', expected 2.5.", h.mist_version)));
            }
            if !header_matches_system(&h.photometric_system, &system) {
                return Err(Error::new(ErrorCode::ModelAlignment, format!("{fname} header ({}) does not match system '{system}'.", h.photometric_system)));
            }
            Ok(FileEntry { name: fname.clone(), bytes: bytes.len() as u64, sha256: sha256_hex(&bytes), feh: h.feh, afe: h.afe, rotation: h.v_vcrit })
        })
        .collect::<Result<_>>()?;

    build_v2_5_manifest(root, system, files, registered_by)
}

fn content_id(m: &DatasetManifest) -> String {
    let files: Vec<Value> = m.files.iter().map(|f| json!([f.name, f.bytes, f.sha256])).collect();
    format!("sha256:{}", sha256_hex(crate::store::canonical_json(&json!({ "dataset_id": m.dataset_id, "files": files })).as_bytes()))
}

fn write_manifest(dir: &Path, m: &DatasetManifest) -> Result<PathBuf> {
    let p = manifest_path(dir, &m.dataset_id);
    std::fs::create_dir_all(p.parent().unwrap()).map_err(|e| Error::io(e.to_string()))?;
    let tmp = p.with_extension(format!("json.tmp-{}", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(m).unwrap()).map_err(|e| Error::io(e.to_string()))?;
    std::fs::rename(&tmp, &p).map_err(|e| Error::io(e.to_string()))?;
    Ok(p)
}

fn summary(m: &DatasetManifest) -> Value {
    let (complete, missing_feh) = manifest_completeness(m);
    json!({
        "dataset_id": m.dataset_id,
        "manifest_id": m.manifest_id,
        "version": m.version,
        "photometric_system": m.photometric_system,
        "rotation": m.rotation,
        "rotations": if m.rotations.is_empty() { vec![m.rotation] } else { m.rotations.clone() },
        "alpha_enhancements": if m.alpha_enhancements.is_empty() { vec![m.alpha_enhancement] } else { m.alpha_enhancements.clone() },
        "root": m.root,
        "files": m.files.len(),
        "bytes": m.files.iter().map(|f| f.bytes).sum::<u64>(),
        "complete": complete,
        "missing_artpop_grid_feh": missing_feh,
    })
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListRequest {
    #[serde(default)]
    pub photometric_system: Option<String>,
}

pub fn list(ctx: &Ctx, req: ListRequest) -> Result<OpOutput> {
    let mut sets = registered(ctx)?;
    let catalog = artpop_core::filters::catalog();
    let matches_filter = |sys: &str, q: &str| -> bool {
        if sys.eq_ignore_ascii_case(q) {
            return true;
        }
        if let (Some(a), Some(b)) = (mist::canonical_v2_5_system(sys), mist::canonical_v2_5_system(q))
            && a == b
        {
            return true;
        }
        if let (Some(a), Some(b)) = (catalog.canonical_system(sys), catalog.canonical_system(q))
            && a == b
        {
            return true;
        }
        false
    };
    if let Some(s) = &req.photometric_system {
        sets.retain(|d| d["photometric_system"].as_str().is_some_and(|x| matches_filter(x, s)));
    }
    let mut remote: Vec<Value> = mist::V2_5_SYSTEMS
        .iter()
        .filter(|s| req.photometric_system.as_deref().is_none_or(|q| matches_filter(s, q)))
        .map(|s| {
            let mirrored = FAST_MIRROR_SYSTEMS.contains(s);
            let mut item = json!({
                "dataset_id": dataset_id_for(MistVersion::V2_5, 0.4, s),
                "version": "2.5",
                "photometric_system": s,
                "rotations": mist::ROTATIONS,
                "alpha_enhancements": mist::afe_grid_for(MistVersion::V2_5),
                "fast_mirror": mirrored,
            });
            if mirrored {
                item["fast_mirror_rotations"] = json!(FAST_MIRROR_ROTATIONS);
                item["fast_mirror_alpha_enhancements"] = json!(FAST_MIRROR_AFES);
            }
            item
        })
        .collect();
    for s in &catalog.systems {
        if req.photometric_system.as_deref().is_some_and(|q| !matches_filter(s, q)) {
            continue;
        }
        for &r in &mist::ROTATIONS {
            remote.push(json!({
                "dataset_id": dataset_id_for(MistVersion::V1_2, r, s),
                "version": "1.2",
                "photometric_system": s,
                "rotation": r,
            }));
        }
    }
    Ok(OpOutput::new(json!({
        "data_dir": ctx.config().data_dir,
        "default_mist_version": mist::DEFAULT_MIST_VERSION,
        "fast_mirror_index_url": resolve_mirror_index_url(&None),
        "fast_mirror_systems": FAST_MIRROR_SYSTEMS,
        "fast_mirror_rotations": FAST_MIRROR_ROTATIONS,
        "fast_mirror_alpha_enhancements": FAST_MIRROR_AFES,
        "registered": sets,
        "available_remote": remote,
    })))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportRequest {
    /// Existing MIST v2.5 (`MIST_v2.5_<SYSTEM>`) or v1.2 (`MIST_v1.2_vvcrit<rot>_<SYSTEM>`) directory.
    pub path: String,
    /// Data directory receiving the manifest (default: service data dir).
    #[serde(default)]
    pub data_dir: Option<String>,
}

pub fn import(ctx: &Ctx, req: ImportRequest) -> Result<OpOutput> {
    let root = ctx.read_path(&req.path, "/path")?;
    if !root.is_dir() {
        return Err(Error::new(ErrorCode::DataMissing, format!("{} is not a directory.", root.display())).at("/path"));
    }
    let dir = data_dir(ctx, &req.data_dir, "/data_dir")?;
    let m = scan(&root, "data.import")?;
    if !m.complete {
        ctx.warn("INCOMPLETE_GRID", format!("Missing grid metallicities: {:?}; isochrone.mist will fail for [Fe/H] needing them.", m.missing_artpop_grid_feh));
    }
    let p = write_manifest(&dir, &m)?;
    ctx.note_data(m.manifest_id.clone());
    let mut out = summary(&m);
    out["manifest_path"] = json!(p);
    Ok(OpOutput::new(out))
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VerifyRequest {
    pub dataset_id: String,
    #[serde(default)]
    pub data_dir: Option<String>,
}

pub fn verify(ctx: &Ctx, req: VerifyRequest) -> Result<OpOutput> {
    let dir = data_dir(ctx, &req.data_dir, "/data_dir")?;
    let p = manifest_path(&dir, &req.dataset_id);
    let m: DatasetManifest = serde_json::from_slice(&std::fs::read(&p).map_err(|_| Error::new(ErrorCode::DataMissing, format!("Dataset {} is not registered.", req.dataset_id)).at("/dataset_id"))?)
        .map_err(|e| Error::new(ErrorCode::DataCorrupt, e.to_string()))?;
    let mut missing = Vec::new();
    let mut corrupt = Vec::new();
    for f in &m.files {
        match std::fs::read(m.root.join(&f.name)) {
            Err(_) => missing.push(f.name.clone()),
            Ok(b) => {
                if b.len() as u64 != f.bytes || sha256_hex(&b) != f.sha256 {
                    corrupt.push(f.name.clone());
                }
            }
        }
    }
    ctx.note_data(m.manifest_id.clone());
    Ok(OpOutput::new(json!({ "dataset_id": m.dataset_id, "verified": missing.is_empty() && corrupt.is_empty(), "files_checked": m.files.len(), "missing": missing, "corrupt": corrupt })))
}

fn default_v25() -> String {
    mist::DEFAULT_MIST_VERSION.into()
}

/// Where `data.fetch` downloads MIST v2.5 files from.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FetchSource {
    /// Prefer the fast per-composition Zstd mirror when it covers all missing requested files;
    /// otherwise fall back to upstream `mist.science` tarballs (default).
    #[default]
    Auto,
    /// Require the fast per-composition Zstd mirror (fail instead of falling back to upstream `.txz`).
    Mirror,
    /// Download directly from upstream `mist.science` (or `base_url`) tarballs.
    Upstream,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FetchRequest {
    pub photometric_system: String,
    /// MIST grid version: `"2.5"` (default, alpha-enhanced; Dotter et al. 2026) or `"1.2"` (ArtPop 0.1.2 parity).
    #[serde(default = "default_v25", deserialize_with = "crate::types::deserialize_mist_version")]
    pub version: String,
    /// Rotation `v/v_crit` (`0.0` or `0.4`). For v2.5, omit to fetch both rotations;
    /// pass `0.4` to use the fast mirror and cut disk usage ~50%. For v1.2, defaults to `0.4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<f64>,
    /// Optional `[a/Fe]` subset for MIST v2.5 (e.g. `[0.0, 0.4]`; omit for all 5 values `-0.2..=+0.6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_enhancements: Option<Vec<f64>>,
    /// Optional `[Fe/H]` subset for MIST v2.5 (e.g. `[-1.5]` or `[-1.25, -1.0]`; omit for all 15 v2.5 grid values).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feh_values: Option<Vec<f64>>,
    /// Download source selection for MIST v2.5: `"auto"` (default, fast mirror with upstream fallback),
    /// `"mirror"` (require fast mirror), or `"upstream"` (direct from `mist.science` / `base_url`).
    #[serde(default)]
    pub source: FetchSource,
    /// Override the fast-mirror `mist-v2.5-index.json` URL (also configurable via `ARTPOP_MIST_MIRROR_URL`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror_index_url: Option<String>,
    /// Pinned archive SHA-256 for upstream `.txz` downloads (in `"auto"` mode, setting this targets
    /// upstream directly; incompatible with `source: "mirror"`, which verifies per-file index digests).
    #[serde(default)]
    pub expected_sha256: Option<String>,
    /// Override the upstream archive base URL (in `"auto"` mode, disables automatic mirror lookup
    /// unless `mirror_index_url` is also given or `source: "mirror"`).
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub data_dir: Option<String>,
    /// Maximum total extracted bytes (default 32 GiB for v2.5, 4 GiB for v1.2).
    #[serde(default)]
    pub max_extracted_bytes: Option<u64>,
    /// Re-download even if a verified manifest covering the requested slice is already registered.
    #[serde(default)]
    pub force: bool,
}

fn requested_v2_5_targets(rot_filter: Option<f64>, afe_filter: Option<&[f64]>, feh_filter: Option<&[f64]>) -> Vec<(f64, f64, f64)> {
    let rots: Vec<f64> = match rot_filter {
        Some(r) => vec![r],
        None => mist::ROTATIONS.to_vec(),
    };
    let afes: Vec<f64> = match afe_filter {
        Some(a) => a.to_vec(),
        None => mist::afe_grid_for(MistVersion::V2_5),
    };
    let fehs: Vec<f64> = match feh_filter {
        Some(f) => f.to_vec(),
        None => mist::feh_grid_for(MistVersion::V2_5),
    };
    let mut out: Vec<(f64, f64, f64)> = Vec::new();
    for &rot in &rots {
        for &afe in &afes {
            for &feh in &fehs {
                if !mist::has_grid_point(MistVersion::V2_5, feh, afe) {
                    continue;
                }
                if !out.iter().any(|&(ef, ea, er)| (ef - feh).abs() < 1e-6 && (ea - afe).abs() < 1e-6 && (er - rot).abs() < 1e-6) {
                    out.push((feh, afe, rot));
                }
            }
        }
    }
    out
}

fn manifest_covers_request(m: &DatasetManifest, ver: MistVersion, rot_filter: Option<f64>, afe_filter: Option<&[f64]>, feh_filter: Option<&[f64]>) -> bool {
    if m.files.is_empty() {
        return false;
    }
    match ver {
        MistVersion::V1_2 => {
            m.complete
                && m.files
                    .iter()
                    .all(|f| std::fs::metadata(m.root.join(&f.name)).is_ok_and(|meta| meta.is_file() && meta.len() == f.bytes))
        }
        MistVersion::V2_5 => {
            let targets = requested_v2_5_targets(rot_filter, afe_filter, feh_filter);
            if targets.is_empty() {
                return false;
            }
            targets.iter().all(|&(feh, afe, rot)| {
                m.files.iter().any(|f| {
                    (f.feh - feh).abs() < 1e-6
                        && (f.afe - afe).abs() < 1e-6
                        && (f.rotation - rot).abs() < 1e-6
                        && std::fs::metadata(m.root.join(&f.name)).is_ok_and(|meta| meta.is_file() && meta.len() == f.bytes)
                })
            })
        }
    }
}

fn clean_stale_staging(dir: &Path, id: &str) {
    let staging_root = dir.join("staging");
    let prefix = format!("{id}-");
    if let Ok(rd) = std::fs::read_dir(&staging_root) {
        for e in rd.flatten() {
            if let Some(name) = e.file_name().to_str()
                && name.starts_with(&prefix)
            {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct MirrorIndex {
    schema_version: String,
    mist_version: String,
    asset_base_url: String,
    systems: std::collections::BTreeMap<String, MirrorSystem>,
}

#[derive(Debug, Clone, Deserialize)]
struct MirrorSystem {
    files: Vec<MirrorFileEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct MirrorFileEntry {
    name: String,
    asset: String,
    feh: f64,
    afe: f64,
    rotation: f64,
    compressed_bytes: u64,
    compressed_sha256: String,
    bytes: u64,
    sha256: String,
}

enum MirrorOutcome {
    Fetched {
        entries: Vec<FileEntry>,
        index_url: String,
        compressed_bytes: u64,
    },
    Unavailable(String),
}

fn http_agent(recv_body_secs: Option<u64>) -> ureq::Agent {
    let mut b = ureq::config::Config::builder()
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_recv_response(Some(std::time::Duration::from_secs(60)));
    if let Some(secs) = recv_body_secs {
        b = b.timeout_recv_body(Some(std::time::Duration::from_secs(secs)));
    }
    ureq::Agent::new_with_config(b.build())
}

fn is_retryable_ureq_err(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::StatusCode(code) => *code == 429 || *code >= 500,
        ureq::Error::Timeout(_) | ureq::Error::Io(_) | ureq::Error::ConnectionFailed => true,
        _ => false,
    }
}

/// Read manifest entries whose files are currently present in `final_dir` with matching byte length.
/// (Size-only fast check; full SHA-256 verification runs on every read or via `data.verify` / `force=true`.)
fn read_existing_present_v2_5(dir: &Path, id: &str, final_dir: &Path) -> (std::collections::BTreeMap<String, FileEntry>, Option<PathBuf>) {
    let mut by_name = std::collections::BTreeMap::new();
    let mut replaced_import_root = None;
    if let Ok(existing_bytes) = std::fs::read(manifest_path(dir, id))
        && let Ok(existing_manifest) = serde_json::from_slice::<DatasetManifest>(&existing_bytes)
    {
        if existing_manifest.root != final_dir {
            replaced_import_root = Some(existing_manifest.root);
        } else if final_dir.is_dir() {
            for f in existing_manifest.files {
                if std::fs::metadata(final_dir.join(&f.name)).is_ok_and(|meta| meta.is_file() && meta.len() == f.bytes) {
                    by_name.insert(f.name.clone(), f);
                }
            }
        }
    }
    (by_name, replaced_import_root)
}

#[allow(clippy::too_many_arguments)]
fn commit_v2_5_entries(
    ctx: &Ctx,
    dir: &Path,
    id: &str,
    final_dir: &Path,
    extract_dir: &Path,
    grid_name: &str,
    system: String,
    new_entries: Vec<FileEntry>,
) -> Result<DatasetManifest> {
    let (mut by_name, replaced_import_root) = read_existing_present_v2_5(dir, id, final_dir);
    if let Some(old_root) = replaced_import_root {
        ctx.warn(
            "IMPORTED_ROOT_REPLACED",
            format!(
                "Existing manifest for {id} pointed to imported directory {}; data.fetch registered newly downloaded files under {}.",
                old_root.display(),
                final_dir.display()
            ),
        );
    }
    let merged_entries = if final_dir.is_dir() {
        for f in new_entries {
            let src = extract_dir.join(&f.name);
            let dst = final_dir.join(&f.name);
            std::fs::rename(&src, &dst).map_err(|e| Error::io(e.to_string()))?;
            by_name.insert(f.name.clone(), f);
        }
        by_name.into_values().collect()
    } else {
        swap_in_dir(dir, extract_dir, final_dir, grid_name)?;
        new_entries
    };
    build_v2_5_manifest(final_dir, system, merged_entries, "data.fetch")
}

fn validate_v2_5_header(
    fname: &str,
    head_bytes: &[u8],
    expected_system: &str,
    expected_feh: f64,
    expected_afe: f64,
    expected_rot: f64,
) -> Result<mist::Header> {
    let head = std::str::from_utf8(head_bytes).map_err(|_| Error::new(ErrorCode::DataCorrupt, format!("{fname} is not UTF-8.")))?;
    let h = mist::parse_header(head).map_err(|err| Error::new(ErrorCode::DataCorrupt, format!("{fname}: {}", err.message)))?;
    if !h.mist_version.starts_with("2.5") {
        return Err(Error::new(ErrorCode::ModelAlignment, format!("{fname} header reports MIST version '{}', expected 2.5.", h.mist_version)));
    }
    if !header_matches_system(&h.photometric_system, expected_system) {
        return Err(Error::new(ErrorCode::ModelAlignment, format!("{fname} header ({}) does not match system '{expected_system}'.", h.photometric_system)));
    }
    if (h.feh - expected_feh).abs() > 1e-4 || (h.afe - expected_afe).abs() > 1e-4 || (h.v_vcrit - expected_rot).abs() > 1e-4 {
        return Err(Error::new(
            ErrorCode::ModelAlignment,
            format!(
                "{fname} header values (feh={}, afe={}, v/vcrit={}) disagree with filename (feh={expected_feh}, afe={expected_afe}, rot={expected_rot}).",
                h.feh, h.afe, h.v_vcrit
            ),
        ));
    }
    Ok(h)
}

fn decompress_zstd_frames(
    compressed: &[u8],
    asset_label: &str,
    out_path: &Path,
    expected_bytes: u64,
) -> Result<(u64, String, Vec<u8>)> {
    let mut cursor = std::io::Cursor::new(compressed);
    let mut w = std::fs::File::create(out_path).map_err(|e| Error::io(e.to_string()))?;
    let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
    let mut written = 0u64;
    let mut head_buf = Vec::with_capacity(4096);
    let mut buf = vec![0u8; 256 * 1024];
    let mut frames = 0usize;
    while (cursor.position() as usize) < compressed.len() {
        let mut decoder = ruzstd::decoding::StreamingDecoder::new(&mut cursor)
            .map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Invalid zstd frame for '{asset_label}': {e}")))?;
        frames += 1;
        loop {
            let n = decoder
                .read(&mut buf)
                .map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Zstd decompression failed for '{asset_label}': {e}")))?;
            if n == 0 {
                break;
            }
            written += n as u64;
            if written > expected_bytes {
                return Err(Error::new(
                    ErrorCode::DataCorrupt,
                    format!("Mirror asset '{asset_label}' decompressed past declared size ({expected_bytes} bytes)."),
                ));
            }
            if head_buf.len() < 4096 {
                let take = (4096 - head_buf.len()).min(n);
                head_buf.extend_from_slice(&buf[..take]);
            }
            sha2::Digest::update(&mut hasher, &buf[..n]);
            std::io::Write::write_all(&mut w, &buf[..n]).map_err(|e| Error::io(e.to_string()))?;
        }
    }
    if frames == 0 {
        return Err(Error::new(ErrorCode::DataCorrupt, format!("Mirror asset '{asset_label}' contained no zstd frames.")));
    }
    let file_sha: String = sha2::Digest::finalize(hasher).iter().map(|b| format!("{b:02x}")).collect();
    Ok((written, file_sha, head_buf))
}

fn download_mirror_file(
    agent: &ureq::Agent,
    asset_base_url: &str,
    item: &MirrorFileEntry,
    expected_system: &str,
    extract_dir: &Path,
) -> Result<FileEntry> {
    if item.name.contains('/') || item.name.contains('\\') || item.name.contains("..") {
        return Err(Error::new(ErrorCode::DataCorrupt, format!("Mirror entry has unsafe filename '{}'.", item.name)));
    }
    let Some((f_feh, f_afe, f_rot, file_sys)) = mist::parse_v2_5_filename(&item.name) else {
        return Err(Error::new(ErrorCode::DataCorrupt, format!("Mirror entry '{}' is not a valid MIST v2.5 filename.", item.name)));
    };
    let can_sys = mist::canonical_v2_5_system(&file_sys).unwrap_or(file_sys.as_str());
    if can_sys != expected_system {
        return Err(Error::new(ErrorCode::ModelAlignment, format!("Mirror file '{}' belongs to '{can_sys}', expected '{expected_system}'.", item.name)));
    }
    let expected_name = mist::file_name_for(MistVersion::V2_5, f_feh, f_afe, f_rot, expected_system);
    if item.name != expected_name {
        return Err(Error::new(
            ErrorCode::DataCorrupt,
            format!("Mirror entry filename '{}' does not match canonical MIST v2.5 name '{expected_name}'.", item.name),
        ));
    }
    if (f_feh - item.feh).abs() > 1e-6 || (f_afe - item.afe).abs() > 1e-6 || (f_rot - item.rotation).abs() > 1e-6 {
        return Err(Error::new(
            ErrorCode::DataCorrupt,
            format!(
                "Mirror index metadata for '{}' (feh={}, afe={}, rot={}) disagrees with filename (feh={f_feh}, afe={f_afe}, rot={f_rot}).",
                item.name, item.feh, item.afe, item.rotation
            ),
        ));
    }

    let url = format!("{}/{}", asset_base_url.trim_end_matches('/'), item.asset.trim_start_matches('/'));
    // Allow reading up to compressed_bytes + 1 so an oversized body fails immediately as DataCorrupt
    // instead of hitting ureq's body limit and retrying as a NetworkError.
    let read_cap = item.compressed_bytes.saturating_add(1);
    let body_limit = item.compressed_bytes.saturating_add(4096).max(16 * 1024 * 1024);
    let mut last_err: Option<Error> = None;
    let mut compressed = Vec::new();
    for attempt in 0..3u32 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(250 * u64::from(attempt) * u64::from(attempt)));
        }
        match agent.get(&url).call() {
            Ok(resp) => {
                if resp.status() != 200 {
                    last_err = Some(Error::new(ErrorCode::NetworkError, format!("Download of {url} returned HTTP {}.", resp.status())));
                    continue;
                }
                let mut reader = resp.into_body().into_with_config().limit(body_limit).reader().take(read_cap);
                compressed.clear();
                match reader.read_to_end(&mut compressed) {
                    Ok(_) => {
                        if compressed.len() as u64 > item.compressed_bytes {
                            return Err(Error::new(
                                ErrorCode::DataCorrupt,
                                format!("Mirror asset '{}' exceeded declared size ({} bytes).", item.asset, item.compressed_bytes),
                            ));
                        }
                        last_err = None;
                        break;
                    }
                    Err(e) => {
                        last_err = Some(Error::new(ErrorCode::NetworkError, format!("Download of {url} interrupted: {e}")));
                    }
                }
            }
            Err(e) => {
                let retry = is_retryable_ureq_err(&e);
                last_err = Some(Error::new(ErrorCode::NetworkError, format!("Download of {url} failed: {e}")).with_details(json!({ "url": url })));
                if !retry {
                    break;
                }
            }
        }
    }
    if let Some(err) = last_err {
        return Err(err);
    }

    if compressed.len() as u64 != item.compressed_bytes {
        return Err(Error::new(
            ErrorCode::DataCorrupt,
            format!("Mirror asset '{}' size mismatch: got {} bytes, expected {}.", item.asset, compressed.len(), item.compressed_bytes),
        ));
    }
    let got_comp_sha = sha256_hex(&compressed);
    if !got_comp_sha.eq_ignore_ascii_case(&item.compressed_sha256) {
        return Err(Error::new(
            ErrorCode::DataCorrupt,
            format!("Mirror asset '{}' SHA-256 mismatch (expected {}, got {got_comp_sha}).", item.asset, item.compressed_sha256),
        ));
    }

    let (written, file_sha, head_buf) = decompress_zstd_frames(&compressed, &item.asset, &extract_dir.join(&item.name), item.bytes)?;
    if written != item.bytes {
        return Err(Error::new(
            ErrorCode::DataCorrupt,
            format!("Mirror asset '{}' decompressed size mismatch: got {written}, expected {}.", item.asset, item.bytes),
        ));
    }
    if !file_sha.eq_ignore_ascii_case(&item.sha256) {
        return Err(Error::new(
            ErrorCode::DataCorrupt,
            format!("Decompressed file '{}' SHA-256 mismatch (expected {}, got {file_sha}).", item.name, item.sha256),
        ));
    }
    let _ = validate_v2_5_header(&item.name, &head_buf, expected_system, f_feh, f_afe, f_rot)?;
    Ok(FileEntry { name: item.name.clone(), bytes: written, sha256: file_sha, feh: f_feh, afe: f_afe, rotation: f_rot })
}

fn try_fetch_v2_5_mirror(
    id: &str,
    system: &str,
    needed_targets: &[(f64, f64, f64)],
    extract_dir: &Path,
    max_bytes: u64,
    mirror_override: &Option<String>,
    strict: bool,
) -> Result<MirrorOutcome> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    let index_url = resolve_mirror_index_url(mirror_override);
    let idx_agent = http_agent(Some(30));
    let index_resp = match idx_agent.get(&index_url).call() {
        Ok(r) if r.status() == 200 => r,
        Ok(r) => {
            let msg = format!("Fast mirror index {index_url} returned HTTP {}", r.status());
            return if strict {
                Err(Error::new(ErrorCode::NetworkError, msg).with_details(json!({ "mirror_index_url": index_url })))
            } else {
                Ok(MirrorOutcome::Unavailable(msg))
            };
        }
        Err(e) => {
            let msg = format!("Fast mirror index {index_url} unreachable: {e}");
            return if strict {
                Err(Error::new(ErrorCode::NetworkError, msg).with_details(json!({ "mirror_index_url": index_url })))
            } else {
                Ok(MirrorOutcome::Unavailable(msg))
            };
        }
    };
    let mut index_bytes = Vec::new();
    if let Err(e) = index_resp.into_body().into_with_config().limit(16 * 1024 * 1024).reader().read_to_end(&mut index_bytes) {
        let msg = format!("Failed reading fast mirror index {index_url}: {e}");
        return if strict { Err(Error::new(ErrorCode::NetworkError, msg)) } else { Ok(MirrorOutcome::Unavailable(msg)) };
    }
    let index: MirrorIndex = match serde_json::from_slice::<MirrorIndex>(&index_bytes) {
        Ok(v) if v.schema_version == "1" && v.mist_version == "2.5" => v,
        Ok(v) => {
            let msg = format!("Unsupported mirror index schema/version ({}/{})", v.schema_version, v.mist_version);
            return if strict { Err(Error::new(ErrorCode::DataCorrupt, msg)) } else { Ok(MirrorOutcome::Unavailable(msg)) };
        }
        Err(e) => {
            let msg = format!("Malformed fast mirror index JSON: {e}");
            return if strict { Err(Error::new(ErrorCode::DataCorrupt, msg)) } else { Ok(MirrorOutcome::Unavailable(msg)) };
        }
    };

    let mirror_sys = index.systems.get(system).or_else(|| {
        index
            .systems
            .iter()
            .find(|(k, _)| mist::canonical_v2_5_system(k).is_some_and(|c| c == system))
            .map(|(_, v)| v)
    });
    let Some(mirror_sys) = mirror_sys else {
        let available: Vec<&String> = index.systems.keys().collect();
        let msg = format!("System '{system}' is not hosted on the fast mirror (available: {available:?})");
        return if strict {
            Err(Error::new(ErrorCode::DataMissing, msg).with_details(json!({ "mirror_systems": available, "hint": "Pass source=\"upstream\" to fetch directly from mist.science." })))
        } else {
            Ok(MirrorOutcome::Unavailable(msg))
        };
    };

    let mut matched: Vec<&MirrorFileEntry> = Vec::with_capacity(needed_targets.len());
    for &(feh, afe, rot) in needed_targets {
        let Some(found) = mirror_sys
            .files
            .iter()
            .find(|f| (f.feh - feh).abs() < 1e-6 && (f.afe - afe).abs() < 1e-6 && (f.rotation - rot).abs() < 1e-6)
        else {
            let msg = format!("Requested slice ({system}, [Fe/H]={feh}, [a/Fe]={afe}, v/vcrit={rot}) is not in the fast mirror");
            return if strict {
                Err(Error::new(ErrorCode::DataMissing, msg).with_details(json!({ "hint": "Pass source=\"upstream\" to fetch directly from mist.science." })))
            } else {
                Ok(MirrorOutcome::Unavailable(msg))
            };
        };
        matched.push(found);
    }

    let total_uncompressed: u64 = matched.iter().map(|f| f.bytes).sum();
    if total_uncompressed > max_bytes {
        return Err(Error::new(
            ErrorCode::ResourceLimit,
            "Requested mirror slice expands beyond max_extracted_bytes; pass rotation/alpha_enhancements/feh_values or raise max_extracted_bytes.",
        )
        .with_details(json!({ "max_extracted_bytes": max_bytes, "required_bytes": total_uncompressed })));
    }
    let total_compressed: u64 = matched.iter().map(|f| f.compressed_bytes).sum();
    let total_files = matched.len();
    eprintln!(
        "[artpop-rust data.fetch] fast mirror ({id}): fetching {total_files} file{} ({:.1} MiB zstd -> {:.1} MiB)...",
        if total_files == 1 { "" } else { "s" },
        total_compressed as f64 / (1024.0 * 1024.0),
        total_uncompressed as f64 / (1024.0 * 1024.0),
    );

    // Scale per-asset body timeout to the largest compressed asset (~64 KiB/s floor) so slow links
    // sharing 6 workers do not trip a fixed 120 s total body timeout.
    let max_asset_comp = matched.iter().map(|f| f.compressed_bytes).max().unwrap_or(0);
    let body_timeout_secs = 60u64.saturating_add(max_asset_comp / (64 * 1024)).clamp(120, 3600);
    let agent = http_agent(Some(body_timeout_secs));
    let next_idx = AtomicUsize::new(0);
    let done_files = AtomicUsize::new(0);
    let done_comp = AtomicU64::new(0);
    let aborted = AtomicBool::new(false);
    let results: Mutex<Vec<FileEntry>> = Mutex::new(Vec::with_capacity(total_files));
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let dl_start = std::time::Instant::now();
    let last_report = Mutex::new(dl_start);

    let worker_count = total_files.clamp(1, 6);
    std::thread::scope(|s| {
        for _ in 0..worker_count {
            s.spawn(|| {
                loop {
                    if aborted.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total_files {
                        break;
                    }
                    let item = matched[idx];
                    match download_mirror_file(&agent, &index.asset_base_url, item, system, extract_dir) {
                        Ok(entry) => {
                            let done_n = done_files.fetch_add(1, Ordering::Relaxed) + 1;
                            let comp_n = done_comp.fetch_add(item.compressed_bytes, Ordering::Relaxed) + item.compressed_bytes;
                            results.lock().unwrap().push(entry);
                            if let Ok(mut lr) = last_report.try_lock()
                                && (done_n == total_files || lr.elapsed() >= std::time::Duration::from_secs(1))
                            {
                                let secs = dl_start.elapsed().as_secs_f64().max(1e-3);
                                let mib = comp_n as f64 / (1024.0 * 1024.0);
                                let tot_mib = total_compressed as f64 / (1024.0 * 1024.0);
                                eprintln!(
                                    "[artpop-rust data.fetch] {id}: {done_n}/{total_files} files ({mib:.1} / {tot_mib:.1} MiB, {:.1} MiB/s)",
                                    mib / secs
                                );
                                *lr = std::time::Instant::now();
                            }
                        }
                        Err(e) => {
                            aborted.store(true, Ordering::Relaxed);
                            let mut slot = first_err.lock().unwrap();
                            // Never let a concurrent NetworkError mask a fatal DataCorrupt/ModelAlignment/ResourceLimit error.
                            let replace = match &*slot {
                                None => true,
                                Some(prev) => prev.code == ErrorCode::NetworkError && e.code != ErrorCode::NetworkError,
                            };
                            if replace {
                                *slot = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        // In auto mode, fall back to upstream on network/404 asset failures; keep integrity/limit errors fatal.
        if !strict && err.code == ErrorCode::NetworkError {
            return Ok(MirrorOutcome::Unavailable(err.message));
        }
        return Err(err);
    }
    let entries = results.into_inner().unwrap();
    let secs = dl_start.elapsed().as_secs_f64().max(1e-3);
    eprintln!(
        "[artpop-rust data.fetch] fast mirror completed {id}: {} file{} ({:.1} MiB zstd in {secs:.1}s)",
        entries.len(),
        if entries.len() == 1 { "" } else { "s" },
        total_compressed as f64 / (1024.0 * 1024.0),
    );
    Ok(MirrorOutcome::Fetched {
        entries,
        index_url,
        compressed_bytes: total_compressed,
    })
}

/// Streaming reader fed by an HTTP download thread over a bounded channel so
/// network I/O overlaps with CPU-bound XZ decompression (zero temp archive on disk).
struct ChannelReader {
    rx: std::sync::mpsc::Receiver<std::result::Result<Vec<u8>, String>>,
    cur: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl ChannelReader {
    fn new(rx: std::sync::mpsc::Receiver<std::result::Result<Vec<u8>, String>>) -> Self {
        Self { rx, cur: Vec::new(), pos: 0, eof: false }
    }

    /// Drain remaining compressed bytes to EOF so the HTTP producer finishes hashing the full archive.
    fn drain_to_eof(&mut self) -> std::io::Result<()> {
        if self.eof {
            return Ok(());
        }
        while let Ok(msg) = self.rx.recv() {
            msg.map_err(std::io::Error::other)?;
        }
        self.eof = true;
        Ok(())
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.eof {
            return Ok(0);
        }
        while self.pos >= self.cur.len() {
            match self.rx.recv() {
                Ok(Ok(chunk)) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    self.cur = chunk;
                    self.pos = 0;
                }
                Ok(Err(msg)) => {
                    self.eof = true;
                    return Err(std::io::Error::other(msg));
                }
                Err(_) => {
                    self.eof = true;
                    return Ok(0);
                }
            }
        }
        let n = (self.cur.len() - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.cur[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

pub fn fetch(ctx: &Ctx, req: FetchRequest) -> Result<OpOutput> {
    let ver = MistVersion::parse(&req.version, "/version")?;
    let system = match ver {
        MistVersion::V2_5 => mist::canonical_v2_5_system(&req.photometric_system)
            .ok_or_else(|| Error::invalid("/photometric_system", format!("Unknown MIST v2.5 photometric system '{}'.", req.photometric_system)).with_details(json!({ "available": mist::V2_5_SYSTEMS })))?
            .to_string(),
        MistVersion::V1_2 => {
            let catalog = artpop_core::filters::catalog();
            catalog
                .canonical_system(&req.photometric_system)
                .ok_or_else(|| Error::invalid("/photometric_system", "Unknown photometric system.").with_details(json!({ "available": catalog.systems })))?
                .to_string()
        }
    };
    if let Some(r) = req.rotation
        && !mist::ROTATIONS.contains(&r)
    {
        return Err(Error::invalid("/rotation", "MIST rotation must be 0.0 or 0.4."));
    }
    if let Some(ref afes) = req.alpha_enhancements {
        if ver == MistVersion::V1_2 {
            return Err(Error::invalid("/alpha_enhancements", "MIST v1.2 only provides [a/Fe] = 0.0; omit alpha_enhancements or use version \"2.5\"."));
        }
        let valid_afes = mist::afe_grid_for(MistVersion::V2_5);
        if afes.is_empty() {
            return Err(Error::invalid("/alpha_enhancements", "alpha_enhancements must not be empty when specified."));
        }
        for &a in afes {
            if !valid_afes.iter().any(|&v| (v - a).abs() < 1e-6) {
                return Err(Error::invalid("/alpha_enhancements", format!("Unsupported [a/Fe] = {a}; valid MIST v2.5 grid values are {valid_afes:?}.")));
            }
        }
    }
    if let Some(ref fehs) = req.feh_values {
        if ver == MistVersion::V1_2 {
            return Err(Error::invalid("/feh_values", "feh_values filtering is only supported for MIST v2.5; omit feh_values or use version \"2.5\"."));
        }
        let valid_fehs = mist::feh_grid_for(MistVersion::V2_5);
        if fehs.is_empty() {
            return Err(Error::invalid("/feh_values", "feh_values must not be empty when specified."));
        }
        for &f in fehs {
            if !valid_fehs.iter().any(|&v| (v - f).abs() < 1e-6) {
                return Err(Error::invalid("/feh_values", format!("Unsupported [Fe/H] = {f}; valid MIST v2.5 grid values are {valid_fehs:?}.")));
            }
        }
    }
    if ver == MistVersion::V2_5 && requested_v2_5_targets(req.rotation, req.alpha_enhancements.as_deref(), req.feh_values.as_deref()).is_empty() {
        return Err(Error::domain(
            "/feh_values",
            "Requested MIST v2.5 slice contains no valid grid points (MIST v2.5 omits [Fe/H] = +0.50, [a/Fe] = +0.60).",
        ));
    }
    if req.source == FetchSource::Mirror && ver == MistVersion::V1_2 {
        return Err(Error::invalid("/source", "Fast mirror only hosts MIST v2.5; pass source=\"upstream\" or version=\"2.5\"."));
    }
    if req.source == FetchSource::Mirror && req.expected_sha256.is_some() {
        return Err(Error::invalid(
            "/expected_sha256",
            "expected_sha256 pins an upstream .txz archive and cannot be combined with source=\"mirror\" (mirror files are verified against pinned per-file SHA-256 digests in the mirror index).",
        ));
    }
    if req.source == FetchSource::Mirror && req.base_url.is_some() {
        return Err(Error::invalid(
            "/base_url",
            "base_url overrides the upstream .txz directory and cannot be combined with source=\"mirror\" (use mirror_index_url to override the mirror).",
        ));
    }
    if req.source == FetchSource::Upstream && req.mirror_index_url.is_some() {
        return Err(Error::invalid(
            "/mirror_index_url",
            "mirror_index_url cannot be combined with source=\"upstream\" (use source=\"auto\" or source=\"mirror\").",
        ));
    }
    if ver == MistVersion::V1_2 && req.mirror_index_url.is_some() {
        return Err(Error::invalid("/mirror_index_url", "mirror_index_url is only supported for MIST v2.5."));
    }

    let eff_rot = req.rotation.unwrap_or(0.4);
    let dir = data_dir(ctx, &req.data_dir, "/data_dir")?;
    let id = dataset_id_for(ver, eff_rot, &system);

    // Idempotent fast path: skip network download when a registered manifest already covers the requested slice.
    let mp = manifest_path(&dir, &id);
    if !req.force
        && let Ok(bytes) = std::fs::read(&mp)
        && let Ok(existing) = serde_json::from_slice::<DatasetManifest>(&bytes)
        && manifest_covers_request(&existing, ver, req.rotation, req.alpha_enhancements.as_deref(), req.feh_values.as_deref())
    {
        ctx.note_data(existing.manifest_id.clone());
        let mut out = summary(&existing);
        out["manifest_path"] = json!(mp);
        out["already_registered"] = json!(true);
        if let Some(u) = existing.source_url {
            out["source_url"] = json!(u);
        }
        if let Some(s) = existing.archive_sha256 {
            out["archive_sha256"] = json!(s);
        }
        if let Some(b) = existing.archive_bytes {
            out["archive_bytes"] = json!(b);
        }
        return Ok(OpOutput::new(out));
    }

    if !ctx.config().allow_network {
        return Err(Error::new(ErrorCode::NetworkError, "Network access is disabled for this service (start without --offline to enable data.fetch)."));
    }

    std::fs::create_dir_all(dir.join("locks")).map_err(|e| Error::io(e.to_string()))?;
    let lock = dir.join("locks").join(format!("{id}.lock"));
    let _guard = LockFile::acquire(&lock)?;
    clean_stale_staging(&dir, &id);

    let default_limit = match ver {
        MistVersion::V2_5 => 32 * 1024 * 1024 * 1024,
        MistVersion::V1_2 => 4 * 1024 * 1024 * 1024,
    };
    let limit = req.max_extracted_bytes.unwrap_or(default_limit);
    let grid_name = mist::grid_directory_for(ver, eff_rot, &system);
    let final_dir = dir.join(&grid_name);

    let staging = dir.join("staging").join(format!("{id}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&staging).map_err(|e| Error::io(e.to_string()))?;
    let cleanup = Cleanup(staging.clone());

    // Fast mirror path for MIST v2.5 (parallel per-composition `.zst` downloads over CDN).
    let mut mirror_fallback_reason: Option<String> = None;
    let try_mirror = ver == MistVersion::V2_5
        && match req.source {
            FetchSource::Mirror => true,
            FetchSource::Upstream => false,
            FetchSource::Auto => (req.base_url.is_none() || req.mirror_index_url.is_some()) && req.expected_sha256.is_none(),
        };
    if try_mirror {
        let all_targets = requested_v2_5_targets(req.rotation, req.alpha_enhancements.as_deref(), req.feh_values.as_deref());
        let existing_files = if req.force {
            std::collections::BTreeMap::new()
        } else {
            read_existing_present_v2_5(&dir, &id, &final_dir).0
        };
        let needed_targets: Vec<(f64, f64, f64)> = all_targets
            .into_iter()
            .filter(|&(feh, afe, rot)| {
                !existing_files
                    .values()
                    .any(|f| (f.feh - feh).abs() < 1e-6 && (f.afe - afe).abs() < 1e-6 && (f.rotation - rot).abs() < 1e-6)
            })
            .collect();
        let extract_dir = staging.join(&grid_name);
        std::fs::create_dir_all(&extract_dir).map_err(|e| Error::io(e.to_string()))?;
        match try_fetch_v2_5_mirror(&id, &system, &needed_targets, &extract_dir, limit, &req.mirror_index_url, req.source == FetchSource::Mirror)? {
            MirrorOutcome::Fetched { entries, index_url, compressed_bytes } => {
                let downloaded_count = entries.len();
                let mut m = commit_v2_5_entries(ctx, &dir, &id, &final_dir, &extract_dir, &grid_name, system, entries)?;
                m.source_url = Some(index_url.clone());
                m.archive_sha256 = None;
                m.archive_bytes = Some(compressed_bytes);
                let p = write_manifest(&dir, &m)?;
                drop(cleanup);
                ctx.note_data(m.manifest_id.clone());
                let mut out = summary(&m);
                out["manifest_path"] = json!(p);
                out["source_url"] = json!(index_url);
                out["fetch_source"] = json!("mirror");
                out["files_downloaded"] = json!(downloaded_count);
                out["archive_bytes"] = json!(compressed_bytes);
                return Ok(OpOutput::new(out));
            }
            MirrorOutcome::Unavailable(reason) => {
                eprintln!("[artpop-rust data.fetch] {reason}; falling back to upstream mist.science...");
                mirror_fallback_reason = Some(reason);
                let _ = std::fs::remove_dir_all(&extract_dir);
            }
        }
    }

    let url = match ver {
        MistVersion::V2_5 => {
            let base = req.base_url.clone().unwrap_or_else(|| DEFAULT_MIST_V2_5_BASE_URL.to_string());
            format!("{}/{system}.txz", base.trim_end_matches('/'))
        }
        MistVersion::V1_2 => {
            let base = req.base_url.clone().unwrap_or_else(|| DEFAULT_MIST_V1_2_BASE_URL.to_string());
            format!("{}/MIST_v1.2_vvcrit{:.1}_{system}.txz", base.trim_end_matches('/'), eff_rot)
        }
    };

    eprintln!("[artpop-rust data.fetch] downloading {url} ...");
    // Bound connect (30s), response headers (60s), and total body transfer (2h cap — enough for
    // 2.6 GiB at ~370 KiB/s while ensuring a stalled TCP stream cannot hang and hold the lock forever).
    let upstream_agent = http_agent(Some(7200));
    let resp = upstream_agent
        .get(&url)
        .call()
        .map_err(|e| Error::new(ErrorCode::NetworkError, format!("Download of {url} failed: {e}")).with_details(json!({ "url": url })))?;
    if resp.status() != 200 {
        return Err(Error::new(ErrorCode::NetworkError, format!("Download of {url} returned HTTP {}.", resp.status())));
    }
    let content_length: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse().ok());

    let (mut m, hasher_bytes, digest) = match ver {
        MistVersion::V1_2 => {
            let archive = staging.join("archive.txz");
            let mut reader = resp.into_body().into_with_config().limit(6 * 1024 * 1024 * 1024).reader();
            let mut file = std::fs::File::create(&archive).map_err(|e| Error::io(e.to_string()))?;
            let mut hasher_bytes = 0u64;
            let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
            let mut buf = vec![0u8; 1 << 20];
            let dl_start = std::time::Instant::now();
            let mut last_report = dl_start;
            let mut last_reported_bytes = 0u64;
            loop {
                let n = reader.read(&mut buf).map_err(|e| Error::new(ErrorCode::NetworkError, format!("Download interrupted: {e}")))?;
                if n == 0 {
                    break;
                }
                sha2::Digest::update(&mut hasher, &buf[..n]);
                std::io::Write::write_all(&mut file, &buf[..n]).map_err(|e| Error::io(e.to_string()))?;
                hasher_bytes += n as u64;
                if last_report.elapsed() >= std::time::Duration::from_secs(2) || hasher_bytes.saturating_sub(last_reported_bytes) >= 25 * 1024 * 1024 {
                    report_dl_progress(&id, hasher_bytes, content_length, dl_start);
                    last_report = std::time::Instant::now();
                    last_reported_bytes = hasher_bytes;
                }
            }
            drop(file);
            let dl_mib = hasher_bytes as f64 / (1024.0 * 1024.0);
            let dl_secs = dl_start.elapsed().as_secs_f64().max(1e-3);
            eprintln!("[artpop-rust data.fetch] downloaded {id} ({dl_mib:.1} MiB in {dl_secs:.1}s); extracting...");
            let digest: String = sha2::Digest::finalize(hasher).iter().map(|b| format!("{b:02x}")).collect();
            verify_archive_digest(ctx, &id, &url, &digest, req.expected_sha256.as_deref())?;
            let extract_root = staging.join("extract");
            extract_txz_v1_2(&archive, &extract_root, limit)?;
            let extracted = extract_root.join(&grid_name);
            if !extracted.is_dir() {
                return Err(Error::new(ErrorCode::DataCorrupt, format!("Archive did not contain {grid_name}/.")));
            }
            swap_in_dir(&dir, &extracted, &final_dir, &grid_name)?;
            (scan(&final_dir, "data.fetch")?, hasher_bytes, digest)
        }
        MistVersion::V2_5 => {
            // Pipeline HTTP download -> SHA-256 -> bounded channel -> XZ -> Tar directly into staging
            // (overlaps network I/O with XZ decompression and avoids writing 1-2.6 GiB temp archive.txz).
            // Archive SHA-256 is verified BEFORE committing staging into `final_dir`.
            let extract_dir = staging.join(&grid_name);
            std::fs::create_dir_all(&extract_dir).map_err(|e| Error::io(e.to_string()))?;
            let (tx, rx) = std::sync::mpsc::sync_channel::<std::result::Result<Vec<u8>, String>>(32);
            let mut body_reader = resp.into_body().into_with_config().limit(6 * 1024 * 1024 * 1024).reader();
            let id_for_log = id.clone();

            let (extract_res, dl_res) = std::thread::scope(|s| {
                let producer = s.spawn(move || -> Result<(u64, String)> {
                    let mut hasher_bytes = 0u64;
                    let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
                    let mut buf = vec![0u8; 512 * 1024];
                    let dl_start = std::time::Instant::now();
                    let mut last_report = dl_start;
                    let mut last_reported_bytes = 0u64;
                    loop {
                        let n = match body_reader.read(&mut buf) {
                            Ok(n) => n,
                            Err(e) => {
                                let msg = format!("Download interrupted: {e}");
                                let _ = tx.send(Err(msg.clone()));
                                return Err(Error::new(ErrorCode::NetworkError, msg));
                            }
                        };
                        if n == 0 {
                            break;
                        }
                        sha2::Digest::update(&mut hasher, &buf[..n]);
                        hasher_bytes += n as u64;
                        if tx.send(Ok(buf[..n].to_vec())).is_err() {
                            // Consumer stopped early due to extraction error.
                            break;
                        }
                        if last_report.elapsed() >= std::time::Duration::from_secs(2) || hasher_bytes.saturating_sub(last_reported_bytes) >= 25 * 1024 * 1024 {
                            report_dl_progress(&id_for_log, hasher_bytes, content_length, dl_start);
                            last_report = std::time::Instant::now();
                            last_reported_bytes = hasher_bytes;
                        }
                    }
                    drop(tx);
                    let dl_mib = hasher_bytes as f64 / (1024.0 * 1024.0);
                    let dl_secs = dl_start.elapsed().as_secs_f64().max(1e-3);
                    eprintln!("[artpop-rust data.fetch] streamed {id_for_log} ({dl_mib:.1} MiB in {dl_secs:.1}s)");
                    let digest: String = sha2::Digest::finalize(hasher).iter().map(|b| format!("{b:02x}")).collect();
                    Ok((hasher_bytes, digest))
                });

                let mut chan_reader = ChannelReader::new(rx);
                let ex = extract_txz_v2_5_reader(
                    &mut chan_reader,
                    &extract_dir,
                    &system,
                    req.rotation,
                    req.alpha_enhancements.as_deref(),
                    req.feh_values.as_deref(),
                    limit,
                );
                if ex.is_ok() {
                    let _ = chan_reader.drain_to_eof();
                } else {
                    drop(chan_reader);
                }
                let dl = producer.join().unwrap_or_else(|_| Err(Error::new(ErrorCode::NetworkError, "Download worker panicked.")));
                (ex, dl)
            });

            let (hasher_bytes, digest) = dl_res?;
            let new_entries = extract_res?;
            verify_archive_digest(ctx, &id, &url, &digest, req.expected_sha256.as_deref())?;
            let manifest = commit_v2_5_entries(ctx, &dir, &id, &final_dir, &extract_dir, &grid_name, system, new_entries)?;
            (manifest, hasher_bytes, digest)
        }
    };

    m.source_url = Some(url.clone());
    m.archive_sha256 = Some(digest.clone());
    m.archive_bytes = Some(hasher_bytes);
    let p = write_manifest(&dir, &m)?;
    drop(cleanup);
    ctx.note_data(m.manifest_id.clone());
    let mut out = summary(&m);
    out["manifest_path"] = json!(p);
    out["source_url"] = json!(url);
    out["fetch_source"] = json!("upstream");
    if let Some(reason) = mirror_fallback_reason {
        out["mirror_fallback_reason"] = json!(reason);
    }
    out["archive_sha256"] = json!(digest);
    out["archive_bytes"] = json!(hasher_bytes);
    Ok(OpOutput::new(out))
}

fn report_dl_progress(id: &str, hasher_bytes: u64, content_length: Option<u64>, dl_start: std::time::Instant) {
    let secs = dl_start.elapsed().as_secs_f64().max(1e-3);
    let mib = hasher_bytes as f64 / (1024.0 * 1024.0);
    let speed = mib / secs;
    if let Some(total) = content_length
        && total > 0
    {
        let pct = (hasher_bytes as f64 / total as f64 * 100.0).min(100.0);
        let tot_mib = total as f64 / (1024.0 * 1024.0);
        eprintln!("[artpop-rust data.fetch] {id}: {mib:.1} / {tot_mib:.1} MiB ({pct:.0}%, {speed:.1} MiB/s)");
    } else {
        eprintln!("[artpop-rust data.fetch] {id}: {mib:.1} MiB ({speed:.1} MiB/s)");
    }
}

fn verify_archive_digest(ctx: &Ctx, id: &str, url: &str, digest: &str, expected_override: Option<&str>) -> Result<()> {
    let pinned = PINNED_ARCHIVES.iter().find(|p| p.0 == id).map(|p| p.1);
    match expected_override.or(pinned) {
        Some(expected) if !expected.eq_ignore_ascii_case(digest) => Err(Error::new(ErrorCode::DataCorrupt, "Downloaded archive does not match its pinned SHA-256.")
            .with_details(json!({ "expected": expected, "received": digest, "url": url }))),
        Some(_) => Ok(()),
        None => {
            ctx.warn("UNPINNED_CHECKSUM", format!("No pinned digest exists for {id}; recorded archive digest {digest}. Pass expected_sha256 to verify."));
            Ok(())
        }
    }
}

fn swap_in_dir(dir: &Path, extracted: &Path, final_dir: &Path, grid_name: &str) -> Result<()> {
    let mut replaced: Option<PathBuf> = None;
    if final_dir.exists() {
        let old = dir.join("staging").join(format!("{grid_name}-replaced-{}", uuid::Uuid::new_v4().simple()));
        std::fs::rename(final_dir, &old).map_err(|e| Error::io(e.to_string()))?;
        replaced = Some(old);
    }
    let res = std::fs::rename(extracted, final_dir).map_err(|e| Error::io(e.to_string()));
    if let Some(old) = replaced {
        if res.is_ok() {
            let _ = std::fs::remove_dir_all(&old);
        } else {
            let _ = std::fs::rename(&old, final_dir);
        }
    }
    res
}

/// Extract a MIST v1.2 `.tar.xz` with path, link, and size limits.
fn extract_txz_v1_2(archive: &Path, dest: &Path, max_bytes: u64) -> Result<()> {
    let f = std::fs::File::open(archive).map_err(|e| Error::io(e.to_string()))?;
    // Cap per-block LZMA2 decoder dictionary memory at 256 MiB (xz -9 uses 64 MiB).
    let xz = lzma_rust2::XzReader::new_mem_limit(std::io::BufReader::with_capacity(512 * 1024, f), true, 256 * 1024);
    let mut tar = tar::Archive::new(xz);
    let mut total = 0u64;
    let mut count = 0u64;
    let mut files_done = 0u64;
    let mut last_report = std::time::Instant::now();
    {
        for entry in tar.entries().map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Archive is not a valid tar.xz: {e}")))? {
            let mut entry = entry.map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Corrupt archive entry: {e}")))?;
            let path = entry.path().map_err(|e| Error::new(ErrorCode::DataCorrupt, e.to_string()))?.to_path_buf();
            if path.is_absolute() || path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return Err(Error::new(ErrorCode::DataCorrupt, format!("Archive entry escapes the destination: {}", path.display())));
            }
            count += 1;
            if count > 100_000 {
                return Err(Error::new(ErrorCode::ResourceLimit, "Archive has too many entries."));
            }
            let kind = entry.header().entry_type();
            let out = dest.join(&path);
            if kind.is_dir() {
                std::fs::create_dir_all(&out).map_err(|e| Error::io(e.to_string()))?;
            } else if kind.is_file() {
                total += entry.header().size().unwrap_or(0);
                if total > max_bytes {
                    return Err(Error::new(ErrorCode::ResourceLimit, "Archive expands beyond max_extracted_bytes.").with_details(json!({ "max_extracted_bytes": max_bytes })));
                }
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| Error::io(e.to_string()))?;
                }
                let mut w = std::fs::File::create(&out).map_err(|e| Error::io(e.to_string()))?;
                std::io::copy(&mut entry, &mut w).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Extraction failed: {e}")))?;
                files_done += 1;
                if last_report.elapsed() >= std::time::Duration::from_secs(2) {
                    eprintln!("[artpop-rust data.fetch] extracting v1.2: {files_done} files ({:.1} MiB)", total as f64 / (1024.0 * 1024.0));
                    last_report = std::time::Instant::now();
                }
            }
        }
    }
    // Drain through the XZ decoder to verify the trailing block CRC and stream footer/index.
    let mut xz = tar.into_inner();
    std::io::copy(&mut xz, &mut std::io::sink())
        .map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("XZ stream integrity check failed: {e}")))?;
    Ok(())
}

/// Stream-extract a MIST v2.5 `.txz` reader directly into `dest`, computing SHA-256 and
/// validating headers in-flight (zero second disk read pass!) and honoring optional
/// `rotation` / `alpha_enhancements` / `feh_values` filters.
fn extract_txz_v2_5_reader<R: Read>(
    source: R,
    dest: &Path,
    expected_system: &str,
    rot_filter: Option<f64>,
    afe_filter: Option<&[f64]>,
    feh_filter: Option<&[f64]>,
    max_bytes: u64,
) -> Result<Vec<FileEntry>> {
    // Cap per-block LZMA2 decoder dictionary memory at 256 MiB (xz -9 uses 64 MiB).
    let xz = lzma_rust2::XzReader::new_mem_limit(std::io::BufReader::with_capacity(512 * 1024, source), true, 256 * 1024);
    let mut tar = tar::Archive::new(xz);
    let mut total = 0u64;
    let mut count = 0u64;
    let mut out_entries = Vec::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut last_report = std::time::Instant::now();
    {
        for entry in tar.entries().map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Archive is not a valid tar.xz: {e}")))? {
            let mut entry = entry.map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Corrupt archive entry: {e}")))?;
            let path = entry.path().map_err(|e| Error::new(ErrorCode::DataCorrupt, e.to_string()))?.to_path_buf();
            if path.is_absolute() || path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                return Err(Error::new(ErrorCode::DataCorrupt, format!("Archive entry escapes the destination: {}", path.display())));
            }
            count += 1;
            if count > 100_000 {
                return Err(Error::new(ErrorCode::ResourceLimit, "Archive has too many entries."));
            }
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()).map(String::from) else {
                continue;
            };
            let Some((feh, afe, rot, file_sys)) = mist::parse_v2_5_filename(&fname) else {
                continue;
            };
            if let Some(rf) = rot_filter
                && (rot - rf).abs() > 1e-6
            {
                continue;
            }
            if let Some(afes) = afe_filter
                && !afes.iter().any(|&a| (a - afe).abs() < 1e-6)
            {
                continue;
            }
            if let Some(fehs) = feh_filter
                && !fehs.iter().any(|&f| (f - feh).abs() < 1e-6)
            {
                continue;
            }
            let can_sys = mist::canonical_v2_5_system(&file_sys).unwrap_or(file_sys.as_str());
            if can_sys != expected_system {
                return Err(Error::new(ErrorCode::ModelAlignment, format!("Archive file {fname} belongs to '{can_sys}', expected '{expected_system}'.")));
            }
            let sz = entry.header().size().unwrap_or(0);
            total += sz;
            if total > max_bytes {
                return Err(Error::new(ErrorCode::ResourceLimit, "Archive expands beyond max_extracted_bytes; pass rotation/alpha_enhancements/feh_values to extract a subset or raise max_extracted_bytes.")
                    .with_details(json!({ "max_extracted_bytes": max_bytes })));
            }
            let out_path = dest.join(&fname);
            let mut w = std::fs::File::create(&out_path).map_err(|e| Error::io(e.to_string()))?;
            let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
            let mut written = 0u64;
            let mut head_buf = Vec::with_capacity(4096);
            loop {
                let n = entry.read(&mut buf).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Extraction failed for {fname}: {e}")))?;
                if n == 0 {
                    break;
                }
                if head_buf.len() < 4096 {
                    let take = (4096 - head_buf.len()).min(n);
                    head_buf.extend_from_slice(&buf[..take]);
                }
                sha2::Digest::update(&mut hasher, &buf[..n]);
                std::io::Write::write_all(&mut w, &buf[..n]).map_err(|e| Error::io(e.to_string()))?;
                written += n as u64;
            }
            let _ = validate_v2_5_header(&fname, &head_buf, expected_system, feh, afe, rot)?;
            let file_sha: String = sha2::Digest::finalize(hasher).iter().map(|b| format!("{b:02x}")).collect();
            out_entries.push(FileEntry { name: fname, bytes: written, sha256: file_sha, feh, afe, rotation: rot });
            if last_report.elapsed() >= std::time::Duration::from_secs(2) {
                eprintln!("[artpop-rust data.fetch] extracting v2.5 {expected_system}: {} files ({:.1} MiB)", out_entries.len(), total as f64 / (1024.0 * 1024.0));
                last_report = std::time::Instant::now();
            }
        }
    }
    // Drain through the XZ decoder to verify the trailing block CRC and stream footer/index.
    let mut xz = tar.into_inner();
    std::io::copy(&mut xz, &mut std::io::sink())
        .map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("XZ stream integrity check failed: {e}")))?;
    if out_entries.is_empty() {
        return Err(Error::new(ErrorCode::DataCorrupt, format!("Archive contained no matching MIST v2.5 files for '{expected_system}'.")));
    }
    Ok(out_entries)
}

struct Cleanup(PathBuf);

impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub struct LockFile(PathBuf);

fn lockfile_is_stale(p: &Path) -> bool {
    let text = match std::fs::read_to_string(p) {
        Ok(s) => s,
        Err(_) => return false,
    };
    if let Ok(v) = serde_json::from_str::<Value>(&text)
        && let Some(pid) = v.get("pid").and_then(Value::as_u64)
        && pid <= u32::MAX as u64
    {
        if !crate::ops::jobs::pid_alive(pid as u32) {
            return true;
        }
        return false;
    }
    // Legacy/empty lockfile left by a killed process before payload write; treat as stale if older than 5 s.
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age >= std::time::Duration::from_secs(5))
}

impl LockFile {
    pub fn acquire(p: &Path) -> Result<LockFile> {
        use std::io::Write as _;
        for attempt in 0..2 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(p) {
                Ok(mut f) => {
                    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                    let payload = json!({ "pid": std::process::id(), "created_unix_s": now });
                    let _ = writeln!(f, "{payload}");
                    return Ok(LockFile(p.to_path_buf()));
                }
                Err(_) if attempt == 0 && lockfile_is_stale(p) => {
                    eprintln!("[artpop-rust data.fetch] removing stale lockfile {} from dead process", p.display());
                    let _ = std::fs::remove_file(p);
                }
                Err(_) => {
                    return Err(Error::new(ErrorCode::IdempotencyConflict, format!("Another fetch holds {}; retry after it finishes.", p.display())).with_details(json!({ "lock": p })));
                }
            }
        }
        Err(Error::new(ErrorCode::IdempotencyConflict, format!("Another fetch holds {}; retry after it finishes.", p.display())).with_details(json!({ "lock": p })))
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
