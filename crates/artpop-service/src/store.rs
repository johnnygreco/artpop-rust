//! Content-addressed artifact store (portable bundle format v1).
//!
//! An artifact is a directory `objects/<sha256>/` holding `manifest.json`
//! and little-endian binary members. The artifact ID is the SHA-256 of the
//! canonical (sorted-key) JSON of its kind, format, algorithm profile,
//! metadata, inputs, producing operation, and member digests. Nothing
//! time-dependent enters the ID. Writes go to a staging directory that is
//! atomically renamed into place; identical content is deduplicated.
//!
//! Derived affine members (`((v + add1) + add2) * mul`) reference another
//! member in the same artifact so calibrated images and expected-variance
//! planes occupy zero extra disk space and zero extra RAM until streamed or
//! materialized. A bounded in-process LRU cache accelerates multi-step
//! `mcp serve`, `batch`, and `simulate` sessions with zero redundant I/O.

use artpop_core::error::{Error, ErrorCode, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const BUNDLE_FORMAT: &str = "artpop-bundle-v1";
pub const BUNDLE_MEDIA_TYPE: &str = "application/vnd.artpop.bundle+json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F64,
    U64,
    U32,
    U8,
    Bytes,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::U64 => 8,
            DType::U32 => 4,
            DType::U8 | DType::Bytes => 1,
        }
    }
}

/// Exact pixel-wise affine transform `((v + add1) + add2) * mul` applied to a
/// base f64 member in the same artifact (preserving exact IEEE-754 ordering).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffineTransform {
    pub add1: f64,
    pub add2: f64,
    pub mul: f64,
}

impl AffineTransform {
    #[inline(always)]
    pub fn apply(self, v: f64) -> f64 {
        ((v + self.add1) + self.add2) * self.mul
    }

    #[inline]
    pub fn apply_slice_in_place(self, data: &mut [f64]) {
        use rayon::prelude::*;
        let (a1, a2, m) = (self.add1, self.add2, self.mul);
        data.par_chunks_mut(artpop_core::mem::PAR_CHUNK).for_each(|chunk| {
            for v in chunk.iter_mut() {
                *v = ((*v + a1) + a2) * m;
            }
        });
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemberInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    pub bytes: u64,
    pub sha256: String,
    pub file: String,
    /// When set, this f64 member is derived on the fly from `derived_from`
    /// using `affine` rather than stored as a separate binary file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affine: Option<AffineTransform>,
}

impl MemberInfo {
    pub fn is_derived(&self) -> bool {
        self.derived_from.is_some()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: String,
    pub artifact_id: String,
    pub kind: String,
    pub format: String,
    pub algorithm_profile: String,
    pub engine_version: String,
    pub created_by: String,
    pub inputs: Vec<String>,
    pub metadata: Value,
    pub members: Vec<MemberInfo>,
}

pub struct Member {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub unit: Option<String>,
    pub media_type: Option<String>,
    pub bytes: Payload,
    pub derived: Option<(String, AffineTransform)>,
}

/// Member payload: raw little-endian bytes, or owned f64 values written
/// through a byte view (avoids copying large planes on little-endian hosts).
pub enum Payload {
    Bytes(Vec<u8>),
    F64(Vec<f64>),
    F64Arc(Arc<Vec<f64>>),
    Derived,
}

impl Payload {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Payload::Bytes(b) => b,
            // SAFETY: f64 values viewed as bytes; only constructed on little-endian hosts.
            Payload::F64(v) => unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) },
            Payload::F64Arc(v) => unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) },
            Payload::Derived => &[],
        }
    }

    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl From<Vec<u8>> for Payload {
    fn from(b: Vec<u8>) -> Payload {
        Payload::Bytes(b)
    }
}

impl Member {
    pub fn f64(name: &str, values: &[f64], shape: Vec<usize>, unit: Option<&str>) -> Member {
        Member::f64_owned(name, values.to_vec(), shape, unit)
    }

    /// Take ownership of the values (no copy on little-endian hosts).
    pub fn f64_owned(name: &str, values: Vec<f64>, shape: Vec<usize>, unit: Option<&str>) -> Member {
        let bytes = if cfg!(target_endian = "little") { Payload::F64(values) } else { Payload::Bytes(values.iter().flat_map(|v| v.to_le_bytes()).collect()) };
        Member { name: name.into(), dtype: DType::F64, shape, unit: unit.map(String::from), media_type: None, bytes, derived: None }
    }

    /// Share an `Arc<Vec<f64>>` directly (zero copy on little-endian hosts).
    pub fn f64_shared(name: &str, values: Arc<Vec<f64>>, shape: Vec<usize>, unit: Option<&str>) -> Member {
        let bytes =
            if cfg!(target_endian = "little") { Payload::F64Arc(values) } else { Payload::Bytes(values.iter().flat_map(|v| v.to_le_bytes()).collect()) };
        Member { name: name.into(), dtype: DType::F64, shape, unit: unit.map(String::from), media_type: None, bytes, derived: None }
    }

    /// Declare an f64 plane derived from `source` by an exact affine transform
    /// (zero extra disk space and zero extra RAM).
    pub fn derived_f64(name: &str, source: &str, shape: Vec<usize>, unit: Option<&str>, affine: AffineTransform) -> Member {
        Member {
            name: name.into(),
            dtype: DType::F64,
            shape,
            unit: unit.map(String::from),
            media_type: None,
            bytes: Payload::Derived,
            derived: Some((source.into(), affine)),
        }
    }

    pub fn column(name: &str, values: &[f64], unit: Option<&str>) -> Member {
        Member::f64(name, values, vec![values.len()], unit)
    }

    /// A one-dimensional column that takes ownership of its values (no copy).
    pub fn column_owned(name: &str, values: Vec<f64>, unit: Option<&str>) -> Member {
        let n = values.len();
        Member::f64_owned(name, values, vec![n], unit)
    }

    pub fn u64(name: &str, values: &[u64]) -> Member {
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Member { name: name.into(), dtype: DType::U64, shape: vec![values.len()], unit: None, media_type: None, bytes: bytes.into(), derived: None }
    }

    pub fn u32(name: &str, values: &[u32]) -> Member {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Member { name: name.into(), dtype: DType::U32, shape: vec![values.len()], unit: None, media_type: None, bytes: bytes.into(), derived: None }
    }

    pub fn u8_owned(name: &str, values: Vec<u8>, shape: Vec<usize>) -> Member {
        Member { name: name.into(), dtype: DType::U8, shape, unit: None, media_type: None, bytes: values.into(), derived: None }
    }

    pub fn bools(name: &str, values: &[bool]) -> Member {
        Member {
            name: name.into(),
            dtype: DType::U8,
            shape: vec![values.len()],
            unit: None,
            media_type: None,
            bytes: values.iter().map(|b| *b as u8).collect::<Vec<u8>>().into(),
            derived: None,
        }
    }

    pub fn file(name: &str, bytes: Vec<u8>, media_type: &str) -> Member {
        Member {
            name: name.into(),
            dtype: DType::Bytes,
            shape: vec![bytes.len()],
            unit: None,
            media_type: Some(media_type.into()),
            bytes: bytes.into(),
            derived: None,
        }
    }
}

pub struct Bundle {
    pub kind: &'static str,
    pub created_by: String,
    pub inputs: Vec<String>,
    pub metadata: Value,
    pub members: Vec<Member>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArtifactRef {
    pub artifact_id: String,
    pub kind: String,
    pub uri: String,
    pub media_type: String,
    pub path: String,
    pub bytes: u64,
}

/// Canonical JSON: object keys sorted recursively, no whitespace.
pub fn canonical_json(v: &Value) -> String {
    fn walk(v: &Value, out: &mut String) {
        match v {
            Value::Object(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push(':');
                    walk(&m[*k], out);
                }
                out.push('}');
            }
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    walk(x, out);
                }
                out.push(']');
            }
            other => out.push_str(&serde_json::to_string(other).unwrap()),
        }
    }
    let mut s = String::new();
    walk(v, &mut s);
    s
}

#[inline]
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

#[derive(Clone)]
enum CachedPayload {
    Bytes(Arc<Vec<u8>>),
    F64(Arc<Vec<f64>>),
}

impl CachedPayload {
    fn byte_len(&self) -> usize {
        match self {
            CachedPayload::Bytes(b) => b.len(),
            CachedPayload::F64(v) => v.len() * 8,
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            CachedPayload::Bytes(b) => b,
            CachedPayload::F64(v) => unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) },
        }
    }
}

struct CachedArtifact {
    manifest: Arc<Manifest>,
    members: HashMap<String, CachedPayload>,
    total_bytes: usize,
}

struct MemCache {
    budget: usize,
    ephemeral: bool,
    used: usize,
    entries: HashMap<String, CachedArtifact>,
    order: VecDeque<String>,
}

impl MemCache {
    fn new(budget: usize, ephemeral: bool) -> MemCache {
        MemCache { budget, ephemeral, used: 0, entries: HashMap::new(), order: VecDeque::new() }
    }

    fn get_manifest(&mut self, id: &str) -> Option<Arc<Manifest>> {
        let m = self.entries.get(id).map(|e| Arc::clone(&e.manifest))?;
        self.touch(id);
        Some(m)
    }

    fn get_member(&mut self, id: &str, name: &str) -> Option<CachedPayload> {
        let p = self.entries.get(id)?.members.get(name).cloned()?;
        self.touch(id);
        Some(p)
    }

    fn touch(&mut self, id: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == id) {
            self.order.remove(pos);
            self.order.push_back(id.to_string());
        }
    }

    fn insert(&mut self, id: String, manifest: Arc<Manifest>, members: HashMap<String, CachedPayload>) {
        if self.budget == 0 && !self.ephemeral {
            return;
        }
        let total_bytes: usize = members.values().map(CachedPayload::byte_len).sum::<usize>() + 1024;
        if !self.ephemeral && total_bytes > self.budget {
            // Still cache the lightweight manifest without oversized payloads.
            let m_only = CachedArtifact { manifest, members: HashMap::new(), total_bytes: 1024 };
            self.insert_entry(id, m_only);
            return;
        }
        self.insert_entry(id, CachedArtifact { manifest, members, total_bytes });
    }

    fn insert_entry(&mut self, id: String, entry: CachedArtifact) {
        if let Some(old) = self.entries.remove(&id) {
            self.used = self.used.saturating_sub(old.total_bytes);
            if let Some(pos) = self.order.iter().position(|k| k == &id) {
                self.order.remove(pos);
            }
        }
        if !self.ephemeral {
            while self.used + entry.total_bytes > self.budget {
                let Some(evict) = self.order.pop_front() else { break };
                if let Some(old) = self.entries.remove(&evict) {
                    self.used = self.used.saturating_sub(old.total_bytes);
                }
            }
        }
        self.used += entry.total_bytes;
        self.order.push_back(id.clone());
        self.entries.insert(id, entry);
    }

    fn list_manifests(&self) -> Vec<Manifest> {
        let mut out: Vec<Manifest> = self.entries.values().map(|e| (*e.manifest).clone()).collect();
        out.sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));
        out
    }
}

pub struct Store {
    pub root: PathBuf,
    pub ephemeral: bool,
    cache: Arc<Mutex<MemCache>>,
}

pub struct Loaded {
    pub manifest: Manifest,
    pub dir: PathBuf,
    cache: Arc<Mutex<MemCache>>,
    ephemeral: bool,
}

fn io_err(e: std::io::Error, what: &str, p: &Path) -> Error {
    Error::new(ErrorCode::IoError, format!("{what} {}: {e}", p.display()))
}

pub fn parse_artifact_id(id: &str, pointer: &str) -> Result<String> {
    let hex = id.strip_prefix("sha256:").unwrap_or("");
    if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) {
        return Err(
            Error::invalid(pointer, "Artifact IDs have the form 'sha256:<64 lowercase hex digits>'.").with_details(serde_json::json!({ "received": id }))
        );
    }
    Ok(hex.to_string())
}

impl Store {
    pub fn new(root: PathBuf) -> Store {
        Store::with_options(root, 256 << 20, false)
    }

    pub fn with_options(root: PathBuf, cache_bytes: usize, ephemeral: bool) -> Store {
        Store { root, ephemeral, cache: Arc::new(Mutex::new(MemCache::new(cache_bytes, ephemeral))) }
    }

    fn objects(&self) -> PathBuf {
        self.root.join("objects")
    }

    pub fn put(&self, bundle: Bundle) -> Result<(ArtifactRef, Manifest)> {
        use rayon::prelude::*;
        for m in &bundle.members {
            let expected: usize = m.shape.iter().product::<usize>() * m.dtype.size();
            if m.derived.is_none() && expected != m.bytes.len() {
                return Err(Error::internal(format!("Member {} has {} bytes; shape implies {expected}.", m.name, m.bytes.len())));
            }
        }
        let staging = if self.ephemeral { None } else { Some(self.root.join("staging").join(format!("{}", uuid::Uuid::new_v4().simple()))) };
        if let Some(ref st) = staging {
            std::fs::create_dir_all(st).map_err(|e| io_err(e, "Cannot create staging directory", st))?;
        }

        let members: Vec<MemberInfo> = match bundle
            .members
            .par_iter()
            .enumerate()
            .map(|(i, m)| {
                if let Some((ref src, affine)) = m.derived {
                    let logical_bytes = (m.shape.iter().product::<usize>() * m.dtype.size()) as u64;
                    return Ok(MemberInfo {
                        name: m.name.clone(),
                        dtype: m.dtype,
                        shape: m.shape.clone(),
                        unit: m.unit.clone(),
                        media_type: m.media_type.clone(),
                        bytes: logical_bytes,
                        sha256: String::new(),
                        file: String::new(),
                        derived_from: Some(src.clone()),
                        affine: Some(affine),
                    });
                }
                let file = format!("m{i:03}.bin");
                let digest = if let Some(ref st) = staging {
                    let p = st.join(&file);
                    let (written, digest) =
                        rayon::join(|| std::fs::write(&p, m.bytes.as_bytes()).map_err(|e| io_err(e, "Cannot write", &p)), || sha256_hex(m.bytes.as_bytes()));
                    written?;
                    digest
                } else {
                    sha256_hex(m.bytes.as_bytes())
                };
                Ok(MemberInfo {
                    name: m.name.clone(),
                    dtype: m.dtype,
                    shape: m.shape.clone(),
                    unit: m.unit.clone(),
                    media_type: m.media_type.clone(),
                    bytes: m.bytes.len() as u64,
                    sha256: digest,
                    file,
                    derived_from: None,
                    affine: None,
                })
            })
            .collect::<Result<Vec<MemberInfo>>>()
        {
            Ok(v) => v,
            Err(e) => {
                if let Some(ref st) = staging {
                    let _ = std::fs::remove_dir_all(st);
                }
                return Err(e);
            }
        };

        let identity = serde_json::json!({
            "schema_version": "1",
            "kind": bundle.kind,
            "format": BUNDLE_FORMAT,
            "algorithm_profile": artpop_core::ALGORITHM_PROFILE,
            "engine_version": artpop_core::ENGINE_VERSION,
            "created_by": bundle.created_by,
            "inputs": bundle.inputs,
            "metadata": bundle.metadata,
            "members": members.iter().map(|m| {
                if let Some(ref src) = m.derived_from {
                    serde_json::json!({ "name": m.name, "dtype": m.dtype, "shape": m.shape, "unit": m.unit, "derived_from": src, "affine": m.affine })
                } else {
                    serde_json::json!({ "name": m.name, "dtype": m.dtype, "shape": m.shape, "unit": m.unit, "sha256": m.sha256 })
                }
            }).collect::<Vec<_>>(),
        });
        let hex = sha256_hex(canonical_json(&identity).as_bytes());
        let id = format!("sha256:{hex}");
        let manifest = Manifest {
            schema_version: "1".into(),
            artifact_id: id.clone(),
            kind: bundle.kind.into(),
            format: BUNDLE_FORMAT.into(),
            algorithm_profile: artpop_core::ALGORITHM_PROFILE.into(),
            engine_version: artpop_core::ENGINE_VERSION.into(),
            created_by: bundle.created_by,
            inputs: bundle.inputs,
            metadata: bundle.metadata,
            members,
        };
        let dest = self.objects().join(&hex);
        if let Some(ref st) = staging {
            let existing_manifest = dest.join("manifest.json");
            if existing_manifest.is_file() {
                let _ = std::fs::remove_dir_all(st);
                // Refresh mtime on content-addressed reuse so `clean --older-than`
                // and `--keep-last` treat actively reused artifacts as recent.
                if let Ok(f) = std::fs::File::options().write(true).open(&existing_manifest) {
                    let _ = f.set_modified(std::time::SystemTime::now());
                }
            } else {
                let mp = st.join("manifest.json");
                if let Err(e) = std::fs::write(&mp, serde_json::to_vec_pretty(&manifest).unwrap()) {
                    let _ = std::fs::remove_dir_all(st);
                    return Err(io_err(e, "Cannot write", &mp));
                }
                std::fs::create_dir_all(self.objects()).map_err(|e| io_err(e, "Cannot create", &self.objects()))?;
                if let Err(e) = std::fs::rename(st, &dest) {
                    // Another writer may have published identical content first.
                    let _ = std::fs::remove_dir_all(st);
                    if !dest.join("manifest.json").is_file() {
                        return Err(io_err(e, "Cannot publish artifact", &dest));
                    }
                }
            }
        }
        // Populate the bounded in-process cache without copying payload buffers.
        let manifest_arc = Arc::new(manifest.clone());
        let mut cached_members = HashMap::new();
        for m in bundle.members {
            match m.bytes {
                Payload::Bytes(b) => {
                    cached_members.insert(m.name, CachedPayload::Bytes(Arc::new(b)));
                }
                Payload::F64(v) => {
                    cached_members.insert(m.name, CachedPayload::F64(Arc::new(v)));
                }
                Payload::F64Arc(v) => {
                    cached_members.insert(m.name, CachedPayload::F64(v));
                }
                Payload::Derived => {}
            }
        }
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(id.clone(), manifest_arc, cached_members);
        }

        let bytes = manifest.members.iter().filter(|m| !m.is_derived()).map(|m| m.bytes).sum();
        Ok((
            ArtifactRef {
                artifact_id: id.clone(),
                kind: manifest.kind.clone(),
                uri: format!("artpop://artifacts/{id}/manifest"),
                media_type: BUNDLE_MEDIA_TYPE.into(),
                path: if self.ephemeral { format!("memory://{hex}") } else { dest.display().to_string() },
                bytes,
            },
            manifest,
        ))
    }

    pub fn load(&self, id: &str, pointer: &str, expected_kinds: &[&str]) -> Result<Loaded> {
        let hex = parse_artifact_id(id, pointer)?;
        let dir = self.objects().join(&hex);
        if let Ok(mut guard) = self.cache.lock()
            && let Some(m) = guard.get_manifest(id)
        {
            if !expected_kinds.is_empty() && !expected_kinds.contains(&m.kind.as_str()) {
                return Err(Error::invalid(pointer, format!("Artifact {id} is a '{}' artifact; expected {}.", m.kind, expected_kinds.join(" or ")))
                    .with_details(serde_json::json!({ "received_kind": m.kind, "expected_kinds": expected_kinds })));
            }
            return Ok(Loaded { manifest: (*m).clone(), dir, cache: Arc::clone(&self.cache), ephemeral: self.ephemeral });
        }
        if self.ephemeral {
            return Err(Error::new(ErrorCode::ArtifactNotFound, format!("Artifact {id} is not present in the ephemeral memory store."))
                .at(pointer)
                .with_details(serde_json::json!({ "artifact_id": id })));
        }
        let mp = dir.join("manifest.json");
        let text = std::fs::read(&mp).map_err(|_| {
            Error::new(ErrorCode::ArtifactNotFound, format!("Artifact {id} is not present in the store at {}.", self.root.display()))
                .at(pointer)
                .with_details(serde_json::json!({ "artifact_id": id, "store": self.root.display().to_string() }))
        })?;
        let manifest: Manifest =
            serde_json::from_slice(&text).map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Artifact manifest {id} is malformed: {e}")))?;
        if manifest.artifact_id != id {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Artifact manifest at {} declares a different ID.", mp.display())));
        }
        if !expected_kinds.is_empty() && !expected_kinds.contains(&manifest.kind.as_str()) {
            return Err(Error::invalid(pointer, format!("Artifact {id} is a '{}' artifact; expected {}.", manifest.kind, expected_kinds.join(" or ")))
                .with_details(serde_json::json!({ "received_kind": manifest.kind, "expected_kinds": expected_kinds })));
        }
        Ok(Loaded { manifest, dir, cache: Arc::clone(&self.cache), ephemeral: self.ephemeral })
    }

    pub fn list(&self) -> Result<Vec<Manifest>> {
        if self.ephemeral {
            return Ok(self.cache.lock().map(|g| g.list_manifests()).unwrap_or_default());
        }
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(self.objects()) else { return Ok(out) };
        for e in rd.flatten() {
            if let Ok(text) = std::fs::read(e.path().join("manifest.json"))
                && let Ok(m) = serde_json::from_slice::<Manifest>(&text)
            {
                out.push(m);
            }
        }
        out.sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));
        Ok(out)
    }

    pub fn reference(&self, m: &Manifest) -> ArtifactRef {
        let hex = m.artifact_id.trim_start_matches("sha256:");
        ArtifactRef {
            artifact_id: m.artifact_id.clone(),
            kind: m.kind.clone(),
            uri: format!("artpop://artifacts/{}/manifest", m.artifact_id),
            media_type: BUNDLE_MEDIA_TYPE.into(),
            path: if self.ephemeral { format!("memory://{hex}") } else { self.objects().join(hex).display().to_string() },
            bytes: m.members.iter().filter(|x| !x.is_derived()).map(|x| x.bytes).sum(),
        }
    }
}

impl Loaded {
    pub fn has(&self, name: &str) -> bool {
        self.manifest.members.iter().any(|m| m.name == name)
    }

    pub fn info(&self, name: &str) -> Result<&MemberInfo> {
        self.manifest.members.iter().find(|m| m.name == name).ok_or_else(|| {
            Error::new(ErrorCode::DataCorrupt, format!("Artifact {} has no member '{name}'.", self.manifest.artifact_id))
                .with_details(serde_json::json!({ "available": self.manifest.members.iter().map(|m| &m.name).collect::<Vec<_>>() }))
        })
    }

    /// Read a member, verifying its length and digest (or serving directly from
    /// the verified in-process cache).
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        if info.is_derived() {
            let v = self.f64s(name)?;
            return Ok(if cfg!(target_endian = "little") {
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }.to_vec()
            } else {
                v.iter().flat_map(|x| x.to_le_bytes()).collect()
            });
        }
        if let Ok(mut guard) = self.cache.lock()
            && let Some(cached) = guard.get_member(&self.manifest.artifact_id, name)
        {
            return Ok(cached.as_bytes().to_vec());
        }
        if self.ephemeral {
            return Err(Error::new(ErrorCode::ArtifactNotFound, format!("Ephemeral member '{name}' of {} was evicted.", self.manifest.artifact_id)));
        }
        if info.file.contains('/') || info.file.contains('\\') || info.file.contains("..") {
            return Err(Error::new(ErrorCode::DataCorrupt, "Artifact member path escapes the bundle."));
        }
        let p = self.dir.join(&info.file);
        let b = std::fs::read(&p).map_err(|e| io_err(e, "Cannot read", &p))?;
        if b.len() as u64 != info.bytes || sha256_hex(&b) != info.sha256 {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' of {} failed its length/digest check.", self.manifest.artifact_id)));
        }
        Ok(b)
    }

    fn typed(&self, name: &str, dtype: DType) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        if info.dtype != dtype {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' has dtype {:?}, expected {dtype:?}.", info.dtype)));
        }
        self.bytes(name)
    }

    pub fn f64s(&self, name: &str) -> Result<Vec<f64>> {
        let info = self.info(name)?;
        if info.dtype != DType::F64 {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' has dtype {:?}, expected F64.", info.dtype)));
        }
        if let (Some(src), Some(affine)) = (&info.derived_from, info.affine) {
            let mut v = self.f64s(src)?;
            affine.apply_slice_in_place(&mut v);
            return Ok(v);
        }
        if let Ok(mut guard) = self.cache.lock()
            && let Some(cached) = guard.get_member(&self.manifest.artifact_id, name)
        {
            return Ok(match cached {
                CachedPayload::F64(v) => (*v).clone(),
                CachedPayload::Bytes(b) => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect(),
            });
        }
        if self.ephemeral {
            return Err(Error::new(ErrorCode::ArtifactNotFound, format!("Ephemeral member '{name}' of {} was evicted.", self.manifest.artifact_id)));
        }
        if info.file.contains('/') || info.file.contains('\\') || info.file.contains("..") || info.bytes % 8 != 0 {
            return Err(Error::new(ErrorCode::DataCorrupt, "Artifact member is malformed."));
        }
        // Read little-endian bytes directly into an f64 buffer (no second copy).
        // The file is read in 2 MiB chunks and each chunk is hashed while the
        // next one is being read, so verification overlaps the I/O.
        let p = self.dir.join(&info.file);
        let mut out = artpop_core::mem::zeroed_f64((info.bytes / 8) as usize);
        {
            use std::io::Read;
            // SAFETY: f64 has no invalid bit patterns; the byte view covers exactly the buffer.
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 8) };
            let mut f = std::fs::File::open(&p).map_err(|e| io_err(e, "Cannot read", &p))?;
            const CHUNK: usize = 2 << 20;
            let mut hasher = Sha256::new();
            let mut rest: &mut [u8] = bytes;
            let mut pending: &[u8] = &[];
            while !rest.is_empty() {
                let n = rest.len().min(CHUNK);
                let (cur, tail) = std::mem::take(&mut rest).split_at_mut(n);
                let (read, ()) = rayon::join(|| f.read_exact(cur), || hasher.update(pending));
                read.map_err(|e| io_err(e, "Cannot read", &p))?;
                pending = cur;
                rest = tail;
            }
            hasher.update(pending);
            let hex = hex_encode(&hasher.finalize());
            let mut extra = [0u8; 1];
            if f.read(&mut extra).map_err(|e| io_err(e, "Cannot read", &p))? != 0 || hex != info.sha256 {
                return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' of {} failed its length/digest check.", self.manifest.artifact_id)));
            }
        }
        if cfg!(target_endian = "big") {
            for v in &mut out {
                *v = f64::from_bits(u64::from_le(v.to_bits()));
            }
        }
        Ok(out)
    }

    /// Stream an f64 member's little-endian bytes to `sink` in 2 MiB chunks while
    /// verifying its length and digest (or directly from cache / applying an
    /// affine transform on the fly for derived planes without materializing the
    /// full derived image). Returns an error if verification fails.
    pub fn stream_f64_bytes(&self, name: &str, mut sink: impl FnMut(&[u8]) -> Result<()> + Send) -> Result<()> {
        self.stream_f64_bytes_dyn(name, &mut sink)
    }

    fn stream_f64_bytes_dyn(&self, name: &str, sink: &mut (dyn FnMut(&[u8]) -> Result<()> + Send)) -> Result<()> {
        let info = self.info(name)?;
        if info.dtype != DType::F64 {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' has dtype {:?}, expected F64.", info.dtype)));
        }
        const CHUNK: usize = 2 << 20; // 2 MiB (262,144 f64s) — L2/L3 resident, tighter pipeline
        if let (Some(src), Some(affine)) = (&info.derived_from, info.affine) {
            let mut xform_buf: Vec<f64> = Vec::new();
            return self.stream_f64_bytes_dyn(src, &mut |raw_le| {
                let count = raw_le.len() / 8;
                if xform_buf.len() < count {
                    xform_buf.resize(count, 0.0);
                }
                let slice = &mut xform_buf[..count];
                if cfg!(target_endian = "little") {
                    // SAFETY: copy little-endian bytes directly into f64 scratch, then transform in parallel.
                    unsafe {
                        std::ptr::copy_nonoverlapping(raw_le.as_ptr(), slice.as_mut_ptr() as *mut u8, raw_le.len());
                    }
                    affine.apply_slice_in_place(slice);
                    let out_bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, raw_le.len()) };
                    sink(out_bytes)
                } else {
                    for (dst, ch) in slice.iter_mut().zip(raw_le.as_chunks::<8>().0) {
                        *dst = affine.apply(f64::from_le_bytes(*ch));
                    }
                    let mut le = Vec::with_capacity(raw_le.len());
                    for v in slice.iter() {
                        le.extend_from_slice(&v.to_le_bytes());
                    }
                    sink(&le)
                }
            });
        }
        // Serve directly from in-process cache in chunks if present (zero disk read, zero SHA-256).
        if let Ok(mut guard) = self.cache.lock()
            && let Some(cached) = guard.get_member(&self.manifest.artifact_id, name)
        {
            drop(guard);
            for chunk in cached.as_bytes().chunks(CHUNK) {
                sink(chunk)?;
            }
            return Ok(());
        }
        if self.ephemeral {
            return Err(Error::new(ErrorCode::ArtifactNotFound, format!("Ephemeral member '{name}' of {} was evicted.", self.manifest.artifact_id)));
        }
        if info.file.contains('/') || info.file.contains('\\') || info.file.contains("..") || info.bytes % 8 != 0 {
            return Err(Error::new(ErrorCode::DataCorrupt, "Artifact member is malformed."));
        }
        use std::io::Read;
        let p = self.dir.join(&info.file);
        let mut f = std::fs::File::open(&p).map_err(|e| io_err(e, "Cannot read", &p))?;
        let total = info.bytes as usize;
        if total == 0 {
            let hex = sha256_hex(&[]);
            if hex != info.sha256 {
                return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' of {} failed its length/digest check.", self.manifest.artifact_id)));
            }
            return Ok(());
        }
        let mut cur = vec![0u8; CHUNK.min(total)];
        let mut next = vec![0u8; CHUNK.min(total)];
        let mut hasher = Sha256::new();
        let mut cur_len = total.min(CHUNK);
        f.read_exact(&mut cur[..cur_len]).map_err(|e| io_err(e, "Cannot read", &p))?;
        let mut remaining = total - cur_len;
        loop {
            let next_len = remaining.min(CHUNK);
            let (read, (_, sunk)) = rayon::join(
                || if next_len > 0 { f.read_exact(&mut next[..next_len]) } else { Ok(()) },
                || rayon::join(|| hasher.update(&cur[..cur_len]), || sink(&cur[..cur_len])),
            );
            read.map_err(|e| io_err(e, "Cannot read", &p))?;
            sunk?;
            if next_len == 0 {
                break;
            }
            remaining -= next_len;
            std::mem::swap(&mut cur, &mut next);
            cur_len = next_len;
        }
        let mut extra = [0u8; 1];
        let hex = hex_encode(&hasher.finalize());
        if f.read(&mut extra).map_err(|e| io_err(e, "Cannot read", &p))? != 0 || hex != info.sha256 {
            return Err(Error::new(ErrorCode::DataCorrupt, format!("Member '{name}' of {} failed its length/digest check.", self.manifest.artifact_id)));
        }
        Ok(())
    }

    /// Read and verify several f64 members in parallel.
    pub fn f64s_many(&self, names: &[String]) -> Result<Vec<Vec<f64>>> {
        use rayon::prelude::*;
        names.par_iter().map(|n| self.f64s(n)).collect()
    }

    pub fn u64s(&self, name: &str) -> Result<Vec<u64>> {
        Ok(self.typed(name, DType::U64)?.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect())
    }

    pub fn u32s(&self, name: &str) -> Result<Vec<u32>> {
        Ok(self.typed(name, DType::U32)?.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    pub fn u8s(&self, name: &str) -> Result<Vec<u8>> {
        self.typed(name, DType::U8)
    }

    pub fn bools(&self, name: &str) -> Result<Vec<bool>> {
        Ok(self.typed(name, DType::U8)?.into_iter().map(|b| b != 0).collect())
    }

    pub fn meta<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Result<T> {
        let v = self.manifest.metadata.get(key).cloned().unwrap_or(Value::Null);
        serde_json::from_value(v)
            .map_err(|e| Error::new(ErrorCode::DataCorrupt, format!("Artifact {} metadata '{key}' is invalid: {e}", self.manifest.artifact_id)))
    }
}
