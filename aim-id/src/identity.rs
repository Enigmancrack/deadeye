//! Identity database — 1:1 port of v8 `IdentityDB` (lines 263-364).
//!
//! JSON schema (same field names and order as v8's `json.dump(data, f, indent=2)`):
//!
//! ```json
//! {
//!   "version": 1,
//!   "identities": [
//!     {
//!       "id": "<sha256(f32 LE bytes)[..12]>",
//!       "label": "unknown",
//!       "embedding": [0.012345, ...],
//!       "created": 1700000000.0,
//!       "last_seen": 1700000000.0,
//!       "seen_count": 1
//!     }
//!   ]
//! }
//! ```
//!
//! Default path: `AIM_IDENTITIES_DB` env var or `$HOME/.aim_identities.json`.
//! Tests and callers in tests must always pass an explicit temp path.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use aim_core::thresholds::{
    ARCFACE_MATCH_THR as CORE_MATCH_THR, ARCFACE_MERGE_THR as CORE_MERGE_THR,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::IdError;

/// Minimum cosine for `find_match` (v8 line 47).
pub const ARCFACE_MATCH_THR: f32 = CORE_MATCH_THR;
/// Cosine strictly above which `add_or_merge` merges into an existing identity (v8 line 48).
pub const ARCFACE_MERGE_THR: f32 = CORE_MERGE_THR;
/// `IdentityDB.SAVE_INTERVAL` seconds (v8 line 264).
pub const SAVE_INTERVAL_S: f64 = 3.0;

/// One stored identity. Field order matches v8's dict insertion order.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IdentityEntry {
    /// Stable id (first 12 hex chars of sha256 of the first embedding's f32 bytes).
    pub id: String,
    /// Display label.
    #[serde(default)]
    pub label: String,
    /// L2-normalised embedding rounded to 6 decimals.
    #[serde(default)]
    pub embedding: Vec<f64>,
    /// Unix timestamp of creation (`time.time()`).
    #[serde(default)]
    pub created: f64,
    /// Unix timestamp of last observation.
    #[serde(default)]
    pub last_seen: f64,
    /// Number of observations.
    #[serde(default)]
    pub seen_count: u64,
}

/// Root JSON document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityDbData {
    /// Schema version (always 1).
    #[serde(default = "default_version")]
    pub version: u32,
    /// Stored identities.
    #[serde(default)]
    pub identities: Vec<IdentityEntry>,
}

fn default_version() -> u32 {
    1
}

impl Default for IdentityDbData {
    fn default() -> Self {
        Self {
            version: 1,
            identities: Vec::new(),
        }
    }
}

/// Returned by `find_match`.
pub type IdentityMatch = (String, String, f64);
/// Returned by `add_or_merge`.
pub type IdentityRecord = (String, String);

/// Resolve the identity DB path from `AIM_IDENTITIES_DB` or `$HOME/.aim_identities.json`.
///
/// Pure helper split out so tests can exercise resolution without mutating env vars.
#[must_use]
pub fn resolve_identities_path(env_override: Option<&str>, home: Option<&str>) -> PathBuf {
    if let Some(p) = env_override {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Some(h) = home {
        if !h.is_empty() {
            return PathBuf::from(h).join(".aim_identities.json");
        }
    }
    PathBuf::from(".aim_identities.json")
}

/// v8 `IDENTITIES_DB`: `AIM_IDENTITIES_DB` env override or `~/.aim_identities.json`.
#[must_use]
pub fn default_identities_path() -> PathBuf {
    let env_override = std::env::var("AIM_IDENTITIES_DB").ok();
    let home = std::env::var("HOME").ok();
    resolve_identities_path(env_override.as_deref(), home.as_deref())
}

fn process_clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Python `round(float(x), 6)` (half-to-even) on a float32 value promoted to f64.
fn round6(x: f32) -> f64 {
    let scaled = f64::from(x) * 1_000_000.0;
    scaled.round_ties_even() / 1_000_000.0
}

/// `sha256(emb.astype(float32).tobytes()).hexdigest()[:12]` — little-endian f32 bytes.
#[must_use]
pub fn embedding_hash(emb: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for x in emb {
        hasher.update(x.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex[..12].to_string()
}

/// Cosine similarity as computed by v8 `IdentityDB._cosine`.
#[must_use]
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let n = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let na = na.sqrt();
    let nb = nb.sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return 0.0;
    }
    dot / (na * nb)
}

fn stored_as_f32(entry: &IdentityEntry) -> Vec<f32> {
    entry.embedding.iter().map(|&x| x as f32).collect()
}

/// Persistent identity database (v8 `IdentityDB`).
pub struct IdentityDB {
    path: PathBuf,
    data: IdentityDbData,
    dirty: bool,
    last_save: f64,
    clock: fn() -> f64,
}

impl IdentityDB {
    /// Open a DB at an explicit path (v8 `IdentityDB(path=...)`).
    ///
    /// Missing files start from the default schema; malformed JSON is reported on
    /// stderr and also resets to the default schema, matching v8's `try/except`.
    #[must_use]
    pub fn new(path: impl AsRef<Path>) -> Self {
        let mut db = Self {
            path: path.as_ref().to_path_buf(),
            data: IdentityDbData::default(),
            dirty: false,
            last_save: f64::NEG_INFINITY,
            clock: process_clock,
        };
        db.load();
        db
    }

    /// Open the DB at `AIM_IDENTITIES_DB` / `$HOME/.aim_identities.json`.
    #[must_use]
    pub fn open_default() -> Self {
        Self::new(default_identities_path())
    }

    /// DB path on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load from disk (called from `new`).
    pub fn load(&mut self) {
        if !self.path.exists() {
            return;
        }
        match fs::read_to_string(&self.path)
            .map_err(IdError::from)
            .and_then(|s| serde_json::from_str::<IdentityDbData>(&s).map_err(IdError::from))
        {
            Ok(data) => self.data = data,
            Err(e) => {
                eprintln!("[id-db] chyba: {e}");
                self.data = IdentityDbData::default();
            }
        }
    }

    /// Mark pending changes (v8 `mark_dirty`).
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// v8 `save(force=False)`: throttled atomic write with `.tmp` + `.bak`.
    ///
    /// Errors are printed to stderr and swallowed, like v8.
    pub fn save(&mut self, force: bool) {
        let now = (self.clock)();
        if let Err(e) = self.save_impl(force, now) {
            eprintln!("[id-db] chyba ulozeni: {e}");
        }
    }

    fn save_impl(&mut self, force: bool, now: f64) -> Result<(), IdError> {
        if !self.dirty && !force {
            return Ok(());
        }
        if !force && (now - self.last_save) < SAVE_INTERVAL_S {
            return Ok(());
        }
        let tmp = path_with_suffix(&self.path, ".tmp");
        let bak = path_with_suffix(&self.path, ".bak");
        if self.path.exists() {
            fs::copy(&self.path, &bak)?;
        }
        let json = serde_json::to_string_pretty(&self.data)?;
        fs::write(&tmp, json.as_bytes())?;
        fs::rename(&tmp, &self.path)?;
        self.dirty = false;
        self.last_save = now;
        Ok(())
    }

    /// v8 `_hash`: first 12 hex chars of SHA-256 over little-endian f32 bytes.
    #[must_use]
    pub fn hash_embedding(emb: &[f32]) -> String {
        embedding_hash(emb)
    }

    /// v8 `_cosine`.
    #[must_use]
    pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
        cosine(a, b)
    }

    /// v8 `find_match`: best identity with cosine strictly above 0.0 and >= 0.55.
    #[must_use]
    pub fn find_match(&self, emb: &[f32]) -> Option<IdentityMatch> {
        if emb.is_empty() || self.data.identities.is_empty() {
            return None;
        }
        let mut best: Option<&IdentityEntry> = None;
        let mut best_c = 0.0_f64;
        for ident in &self.data.identities {
            if ident.embedding.is_empty() {
                continue;
            }
            let e = stored_as_f32(ident);
            let c = cosine(emb, &e);
            if c > best_c {
                best_c = c;
                best = Some(ident);
            }
        }
        match best {
            Some(ident) if best_c >= f64::from(ARCFACE_MATCH_THR) => {
                Some((ident.id.clone(), ident.label.clone(), best_c))
            }
            _ => None,
        }
    }

    /// v8 `add_or_merge`: merge when cosine > 0.92, otherwise create a new identity.
    pub fn add_or_merge(&mut self, emb: Option<&[f32]>, label: &str) -> Option<IdentityRecord> {
        let emb = emb?;
        let mut merged: Option<(String, String)> = None;
        for ident in self.data.identities.iter_mut() {
            if ident.embedding.is_empty() {
                continue;
            }
            let e = stored_as_f32(ident);
            if cosine(emb, &e) > f64::from(ARCFACE_MERGE_THR) {
                ident.seen_count = ident.seen_count.saturating_add(1);
                ident.last_seen = unix_now();
                merged = Some((ident.id.clone(), ident.label.clone()));
                break;
            }
        }
        if let Some(rec) = merged {
            self.mark_dirty();
            self.save(false);
            return Some(rec);
        }
        let new_id = self.ensure_unique_id(&embedding_hash(emb));
        let now = unix_now();
        let entry = IdentityEntry {
            id: new_id.clone(),
            label: label.to_string(),
            embedding: emb.iter().map(|&x| round6(x)).collect(),
            created: now,
            last_seen: now,
            seen_count: 1,
        };
        self.data.identities.push(entry);
        self.dirty = true;
        self.save(true);
        Some((new_id, label.to_string()))
    }

    /// v8 `_ensure_unique_id`: base, `base_1`..`base_9999`, then `base_<unix_time>`.
    pub fn ensure_unique_id(&self, id_base: &str) -> String {
        let existing: Vec<&str> = self.data.identities.iter().map(|i| i.id.as_str()).collect();
        if !existing.contains(&id_base) {
            return id_base.to_string();
        }
        for i in 1..10_000 {
            let cand = format!("{id_base}_{i}");
            if !existing.contains(&cand.as_str()) {
                return cand;
            }
        }
        let ts = unix_now() as i64;
        format!("{id_base}_{ts}")
    }

    /// v8 `mark_seen`: increment `seen_count` and refresh `last_seen`.
    pub fn mark_seen(&mut self, ident_id: &str) {
        let mut found = false;
        for ident in self.data.identities.iter_mut() {
            if ident.id == ident_id {
                ident.seen_count = ident.seen_count.saturating_add(1);
                ident.last_seen = unix_now();
                found = true;
                break;
            }
        }
        if found {
            self.mark_dirty();
            self.save(false);
        }
    }

    /// v8 `list_all`: the stored identity records.
    #[must_use]
    pub fn list_all(&self) -> Vec<IdentityEntry> {
        self.data.identities.clone()
    }

    /// Number of stored identities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.identities.len()
    }

    /// True when no identities are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.identities.is_empty()
    }

    /// Schema version currently loaded.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.data.version
    }
}

fn path_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_db_path(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("aim-id-test-{}-{}-{}", std::process::id(), tag, n));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        dir.join("identities.json")
    }

    fn cleanup(path: &Path) {
        if let Some(dir) = path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn hash_matches_known_sha256_prefix() {
        // sha256 of the 4-byte little-endian f32 1.0 = 3f800000 -> known digest prefix.
        let h = embedding_hash(&[1.0_f32]);
        assert_eq!(h.len(), 12);
        // Independently computed: sha256(3f800000 bytes)[..12] == e00e5eb94441.
        assert_eq!(h, "e00e5eb94441");
    }

    #[test]
    fn cosine_unit_and_orthogonal_and_zero() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-9);
        assert!(cosine(&[0.0, 0.0], &[1.0, 0.0]).abs() < 1e-9);
        assert!(cosine(&[], &[1.0]).abs() < 1e-9);
        assert!((cosine(&[1.0, 1.0], &[1.0, 0.0]) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    }

    #[test]
    fn resolve_path_prefers_env_then_home() {
        assert_eq!(
            resolve_identities_path(Some("/tmp/x.json"), Some("/home/u")),
            PathBuf::from("/tmp/x.json")
        );
        assert_eq!(
            resolve_identities_path(Some(""), Some("/home/u")),
            PathBuf::from("/home/u/.aim_identities.json")
        );
        assert_eq!(
            resolve_identities_path(None, Some("/home/u")),
            PathBuf::from("/home/u/.aim_identities.json")
        );
        assert_eq!(
            resolve_identities_path(None, None),
            PathBuf::from(".aim_identities.json")
        );
    }

    #[test]
    fn new_missing_file_starts_empty() {
        let path = temp_db_path("missing");
        let db = IdentityDB::new(&path);
        assert_eq!(db.version(), 1);
        assert!(db.is_empty());
        assert!(!path.exists(), "constructor must not create a file");
        cleanup(&path);
    }

    #[test]
    fn add_new_writes_v8_schema_and_bak_on_resave() {
        let path = temp_db_path("schema");
        let mut db = IdentityDB::new(&path);
        let emb = vec![0.6_f32, 0.8, 0.0];
        let got = db.add_or_merge(Some(&emb), "alice").expect("record");
        assert_eq!(got.0, embedding_hash(&emb));
        assert_eq!(got.1, "alice");
        assert!(path.exists());
        let raw = fs::read_to_string(&path).expect("read db");
        // Same pretty-print format as json.dump(indent=2): 2-space indentation.
        assert!(raw.contains("\n  \"version\": 1,"), "raw: {raw}");
        assert!(raw.contains("\n  \"identities\": ["), "raw: {raw}");
        assert!(raw.contains("\"id\": \""), "raw: {raw}");
        assert!(raw.contains("\"seen_count\": 1"), "raw: {raw}");
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(parsed["version"], 1);
        let arr = parsed["identities"].as_array().expect("array");
        assert_eq!(arr.len(), 1);
        let entry = &arr[0];
        assert_eq!(entry["id"], got.0);
        assert_eq!(entry["label"], "alice");
        assert_eq!(entry["seen_count"], 1);
        let emb_json = entry["embedding"].as_array().expect("embedding");
        assert_eq!(emb_json.len(), 3);
        assert!((emb_json[0].as_f64().unwrap() - 0.6).abs() < 1e-9);
        assert!(entry["created"].as_f64().unwrap() > 1_600_000_000.0);
        assert!(entry["last_seen"].as_f64().unwrap() > 1_600_000_000.0);

        // Second add with a different embedding creates a .bak of the old file.
        let emb2 = vec![0.0_f32, 0.6, 0.8];
        db.add_or_merge(Some(&emb2), "bob").expect("record2");
        assert!(path_with_suffix(&path, ".bak").exists());
        assert_eq!(db.len(), 2);
        // Load back into a fresh instance.
        let reloaded = IdentityDB::new(&path);
        assert_eq!(reloaded.len(), 2);
        assert_eq!(reloaded.list_all()[0].label, "alice");
        cleanup(&path);
    }

    #[test]
    fn add_or_merge_merges_above_merge_threshold_only() {
        let path = temp_db_path("merge");
        let mut db = IdentityDB::new(&path);
        let a = vec![1.0_f32, 0.0, 0.0];
        let (id1, _) = db.add_or_merge(Some(&a), "alice").expect("first");
        // Identical embedding: cosine 1.0 > 0.92 -> merge, seen_count 2.
        let (id2, label) = db.add_or_merge(Some(&a), "ignored").expect("merge");
        assert_eq!(id1, id2);
        assert_eq!(label, "alice");
        assert_eq!(db.len(), 1);
        assert_eq!(db.list_all()[0].seen_count, 2);
        // Cosine 0.9 (below 0.92, above match 0.55): no merge.
        let b = vec![0.9_f32, (1.0_f32 - 0.81_f32).sqrt(), 0.0];
        let (id3, _) = db.add_or_merge(Some(&b), "bob").expect("new");
        assert_ne!(id1, id3);
        assert_eq!(db.len(), 2);
        assert!(db.add_or_merge(None, "x").is_none());
        cleanup(&path);
    }

    #[test]
    fn find_match_threshold_and_strict_best() {
        let path = temp_db_path("match");
        let mut db = IdentityDB::new(&path);
        let a = vec![1.0_f32, 0.0, 0.0];
        db.add_or_merge(Some(&a), "alice").expect("first");
        let m = db.find_match(&a).expect("match");
        assert_eq!(m.0, embedding_hash(&a));
        assert_eq!(m.1, "alice");
        assert!((m.2 - 1.0).abs() < 1e-6);
        // Orthogonal -> cosine 0 -> no match.
        assert!(db.find_match(&[0.0, 1.0, 0.0]).is_none());
        // Cosine 0.5 < 0.55 -> no match.
        let low = vec![0.5_f32, (0.75_f32).sqrt(), 0.0];
        assert!(db.find_match(&low).is_none());
        // Cosine 0.6 >= 0.55 -> match.
        let ok = vec![0.6_f32, 0.8, 0.0];
        assert!(db.find_match(&ok).is_some());
        // Empty DB / empty query.
        assert!(db.find_match(&[]).is_none());
        cleanup(&path);
    }

    #[test]
    fn ensure_unique_id_appends_suffixes() {
        let path = temp_db_path("unique");
        let mut db = IdentityDB::new(&path);
        let emb = vec![1.0_f32, 0.0];
        let base = embedding_hash(&emb);
        assert_eq!(db.ensure_unique_id(&base), base);
        db.add_or_merge(Some(&emb), "a").expect("a");
        // Force a duplicate base by inserting directly via a second DB entry.
        let mut data = db.data.clone();
        data.identities.push(IdentityEntry {
            id: base.clone(),
            label: "dup".into(),
            embedding: emb.iter().map(|&x| f64::from(x)).collect(),
            ..IdentityEntry::default()
        });
        // Simulate collision through public API: construct an identical manual entry.
        db.data = data;
        assert_eq!(db.ensure_unique_id(&base), format!("{base}_1"));
        cleanup(&path);
    }

    #[test]
    fn mark_seen_updates_count_and_last_seen() {
        let path = temp_db_path("seen");
        let mut db = IdentityDB::new(&path);
        let emb = vec![0.0_f32, 1.0, 0.0];
        let (id, _) = db.add_or_merge(Some(&emb), "alice").expect("add");
        let before = db.list_all()[0].last_seen;
        std::thread::sleep(std::time::Duration::from_millis(2));
        db.mark_seen(&id);
        let after = db.list_all()[0].last_seen;
        assert_eq!(db.list_all()[0].seen_count, 2);
        assert!(after >= before);
        db.mark_seen("missing-id");
        assert_eq!(db.len(), 1);
        cleanup(&path);
    }

    #[test]
    fn save_throttles_non_forced_writes() {
        let path = temp_db_path("throttle");
        let mut db = IdentityDB::new(&path);
        db.data.identities.push(IdentityEntry {
            id: "x".into(),
            label: "x".into(),
            embedding: vec![1.0, 0.0],
            ..IdentityEntry::default()
        });
        db.dirty = true;
        db.save_impl(false, 10.0).expect("first save");
        assert!(path.exists());
        assert!(!db.dirty);
        // Dirty again, save(false) at 11.0 -> throttled (< 3 s).
        db.dirty = true;
        let raw_before = fs::read_to_string(&path).expect("read");
        db.data.identities[0].label = "changed".into();
        db.save_impl(false, 11.0).expect("throttled");
        assert!(db.dirty, "still dirty after throttled save");
        assert_eq!(fs::read_to_string(&path).expect("read"), raw_before);
        // After 3 s -> writes.
        db.save_impl(false, 13.5).expect("save after interval");
        assert!(!db.dirty);
        assert!(fs::read_to_string(&path).expect("read").contains("changed"));
        // force ignores both dirty flag and interval.
        db.data.identities[0].label = "forced".into();
        db.save_impl(true, 13.6).expect("forced");
        assert!(fs::read_to_string(&path).expect("read").contains("forced"));
        cleanup(&path);
    }

    #[test]
    fn load_malformed_json_resets_to_default() {
        let path = temp_db_path("malformed");
        fs::write(&path, b"{ not json").expect("write");
        let db = IdentityDB::new(&path);
        assert_eq!(db.version(), 1);
        assert!(db.is_empty());
        cleanup(&path);
    }

    #[test]
    fn round6_uses_six_decimals() {
        assert_eq!(round6(0.123_456_7), 0.123_457);
        assert_eq!(round6(-0.0), 0.0);
        let v = round6(1.0_f32 / 3.0);
        assert!((v - 0.333333).abs() < 1e-12);
    }
}
