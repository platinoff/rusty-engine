//! Qwen4 Versus expert-pack reader (P3-8a).
//!
//! The Qwen4 pack (`L:/gsv_mirror/models/gsv-versus-ai/qwen4-expert-pack`) is
//! `manifest-LNN.json` + `experts-LNN.pack`: every routed expert record is
//! `[gate Q4_K | up Q4_K | down Q4_K]` with one sha256 over the record. The
//! older `moe_expert_loader::pack_expert_ranges` is hard-coded to the MiniCPM
//! `gasv.expert-pack.v1` layout (`q4k_gate_up_q6k_down`), so this module
//! validates the Qwen4 shape instead: per-role type/bytes, monotonic
//! non-overlapping offsets, bounds and hashes. No model load, no MTP, no
//! quality claim.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use crate::moe_expert_loader::{ExpertGeometry, Q4_K_BLOCK_BYTES, Q_BLOCK_VALS};

/// GGML type of every routed Qwen4 expert tensor (Q4_K).
pub const QWEN4_PACK_Q4K: u32 = 12;

/// One expert record from a Qwen4 pack manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4PackExpert {
    pub layer: usize,
    pub expert: usize,
    pub file: String,
    pub sha256: String,
    pub gate: (u64, u64),
    pub up: (u64, u64),
    pub down: (u64, u64),
}

impl Qwen4PackExpert {
    /// Absolute byte offset of the record in the pack file.
    pub fn offset(&self) -> u64 {
        self.gate.0
    }

    /// Total record length (gate + up + down payload).
    pub fn record_len(&self) -> u64 {
        self.gate.1 + self.up.1 + self.down.1
    }
}

/// Parse and validate a whole `manifest-LNN.json` against one layer geometry.
///
/// Returns the entries sorted by expert id. Fails closed on a missing/duplicate
/// expert, a non-Q4_K role, a wrong per-role byte length, a bad sha256, an
/// unaligned or out-of-bounds offset, or overlapping records.
pub fn parse_qwen4_pack_manifest(
    manifest: &serde_json::Value,
    layer: usize,
    geometry: ExpertGeometry,
) -> Result<Vec<Qwen4PackExpert>, String> {
    let values = geometry
        .values_per_expert()
        .ok_or("expert geometry overflows")?;
    if values == 0 || values % Q_BLOCK_VALS != 0 {
        return Err("expert geometry is not a whole number of super-blocks".into());
    }
    let role_bytes = (values / Q_BLOCK_VALS)
        .checked_mul(Q4_K_BLOCK_BYTES)
        .ok_or("role bytes overflow")?;
    let pack_bytes = manifest
        .get("bytes")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(u64::MAX);
    let alignment = manifest
        .get("alignment")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1)
        .max(1);
    let entries = manifest
        .get("entries")
        .and_then(serde_json::Value::as_array)
        .filter(|rows| !rows.is_empty())
        .ok_or("pack manifest has no entries")?;

    let mut out = Vec::with_capacity(entries.len());
    for row in entries {
        let field = |name: &str| -> Result<u64, String> {
            row.get(name)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("pack entry has no {name}"))
        };
        let expert = usize::try_from(field("expert")?).map_err(|_| "expert id too large")?;
        let entry_layer = usize::try_from(field("layer")?).map_err(|_| "layer id too large")?;
        if entry_layer != layer {
            return Err(format!(
                "pack entry layer {entry_layer} != requested {layer}"
            ));
        }
        for (role, key) in [
            ("gate", "gate_type"),
            ("up", "up_type"),
            ("down", "down_type"),
        ] {
            let got = field(key)?;
            if got != u64::from(QWEN4_PACK_Q4K) {
                return Err(format!(
                    "{role} in expert {expert} is ggml type {got}, expected Q4_K"
                ));
            }
        }
        for key in ["gate_bytes", "up_bytes", "down_bytes"] {
            let got = field(key)?;
            if got != role_bytes {
                return Err(format!(
                    "{key} in expert {expert}: expected {role_bytes}, got {got}"
                ));
            }
        }
        let total = role_bytes
            .checked_mul(3)
            .ok_or("pack record size overflows")?;
        let (len, payload) = (field("len")?, field("payload_bytes")?);
        if len != total || payload != total {
            return Err(format!(
                "pack record size in expert {expert}: expected {total}, len {len}, payload {payload}"
            ));
        }
        let offset = field("offset")?;
        if offset % alignment != 0 {
            return Err(format!(
                "expert {expert} offset {offset} is not {alignment}-aligned"
            ));
        }
        let end = offset.checked_add(total).ok_or("pack offset overflow")?;
        if end > pack_bytes {
            return Err(format!(
                "expert {expert} ends at {end}, past the pack size {pack_bytes}"
            ));
        }
        let sha256 = row
            .get("sha256")
            .and_then(serde_json::Value::as_str)
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| format!("pack entry {expert} has no valid sha256"))?;
        let file = row
            .get("file")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("pack entry {expert} has no file"))?;
        out.push(Qwen4PackExpert {
            layer,
            expert,
            file: file.to_string(),
            sha256: sha256.to_string(),
            gate: (offset, role_bytes),
            up: (offset + role_bytes, role_bytes),
            down: (offset + 2 * role_bytes, role_bytes),
        });
    }
    out.sort_by_key(|e| e.expert);
    for pair in out.windows(2) {
        if pair[0].expert == pair[1].expert {
            return Err(format!(
                "duplicate expert {} in pack manifest",
                pair[0].expert
            ));
        }
    }
    let mut by_offset: Vec<&Qwen4PackExpert> = out.iter().collect();
    by_offset.sort_by_key(|e| e.offset());
    for pair in by_offset.windows(2) {
        if pair[0].offset() + pair[0].record_len() > pair[1].offset() {
            return Err(format!(
                "experts {} and {} overlap in the pack",
                pair[0].expert, pair[1].expert
            ));
        }
    }
    Ok(out)
}

/// Gate/up/down byte buffers of one expert record.
pub type ExpertRoleBytes = (Vec<u8>, Vec<u8>, Vec<u8>);

/// Read one expert record and verify the manifest sha256 before returning it.
///
/// The three role buffers are returned in gate/up/down order and are only
/// handed back when the hash of their concatenation matches the manifest.
pub fn read_qwen4_pack_expert<R: Read + Seek>(
    reader: &mut R,
    entry: &Qwen4PackExpert,
) -> Result<ExpertRoleBytes, String> {
    fn read_range<R: Read + Seek>(
        reader: &mut R,
        (start, len): (u64, u64),
    ) -> Result<Vec<u8>, String> {
        reader
            .seek(SeekFrom::Start(start))
            .map_err(|e| format!("seek {start}: {e}"))?;
        let mut bytes = vec![0u8; usize::try_from(len).map_err(|_| "range too large")?];
        reader
            .read_exact(&mut bytes)
            .map_err(|e| format!("read {start}..{}: {e}", start + len))?;
        Ok(bytes)
    }
    let gate = read_range(reader, entry.gate)?;
    let up = read_range(reader, entry.up)?;
    let down = read_range(reader, entry.down)?;
    let mut all = Vec::with_capacity(gate.len() + up.len() + down.len());
    all.extend_from_slice(&gate);
    all.extend_from_slice(&up);
    all.extend_from_slice(&down);
    let got = crate::patch::sha256_hex(&all);
    if got != entry.sha256 {
        return Err(format!(
            "expert {} sha256 mismatch: manifest {}, record {got}",
            entry.expert, entry.sha256
        ));
    }
    Ok((gate, up, down))
}

/// Disk-backed source over a Qwen4 pack directory: lazily parses each
/// `manifest-LNN.json` and keeps one open handle per pack file, so the greedy
/// loop pays the manifest parse once per layer, not once per expert read.
pub struct Qwen4PackSource {
    dir: PathBuf,
    geometry: ExpertGeometry,
    manifests: HashMap<usize, Vec<Qwen4PackExpert>>,
    files: HashMap<String, std::fs::File>,
}

impl Qwen4PackSource {
    pub fn new(dir: impl Into<PathBuf>, geometry: ExpertGeometry) -> Self {
        Self {
            dir: dir.into(),
            geometry,
            manifests: HashMap::new(),
            files: HashMap::new(),
        }
    }

    /// Manifest file path for a layer (`manifest-LNN.json`).
    pub fn manifest_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("manifest-L{layer:02}.json"))
    }

    /// Parsed (and cached) manifest entries for one layer.
    pub fn entries(&mut self, layer: usize) -> Result<&[Qwen4PackExpert], String> {
        if !self.manifests.contains_key(&layer) {
            let path = self.manifest_path(layer);
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let manifest: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let entries = parse_qwen4_pack_manifest(&manifest, layer, self.geometry)?;
            self.manifests.insert(layer, entries);
        }
        Ok(self
            .manifests
            .get(&layer)
            .map(Vec::as_slice)
            .unwrap_or_default())
    }

    /// Verified gate/up/down bytes for one routed expert.
    pub fn expert(&mut self, layer: usize, expert: usize) -> Result<ExpertRoleBytes, String> {
        let entry = self
            .entries(layer)?
            .iter()
            .find(|e| e.expert == expert)
            .cloned()
            .ok_or_else(|| format!("expert {expert} missing from layer {layer} pack manifest"))?;
        if !self.files.contains_key(&entry.file) {
            let path = self.dir.join(&entry.file);
            let file =
                std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            self.files.insert(entry.file.clone(), file);
        }
        let file = self.files.get_mut(&entry.file).unwrap();
        read_qwen4_pack_expert(file, &entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D_MODEL: u64 = 256;
    const FFN: u64 = 512;
    /// Q4_K bytes of one role: `(256*512/256) * 144`.
    const ROLE_BYTES: u64 = (D_MODEL * FFN / Q_BLOCK_VALS) * Q4_K_BLOCK_BYTES;

    fn geometry() -> ExpertGeometry {
        ExpertGeometry {
            d_model: D_MODEL,
            ffn: FFN,
        }
    }

    fn sha(seed: u8) -> String {
        std::iter::repeat_n(if seed == 0 { 'a' } else { 'b' }, 64).collect()
    }

    fn entry(expert: usize, offset: u64, sha256: &str) -> serde_json::Value {
        serde_json::json!({
            "down_bytes": ROLE_BYTES,
            "down_type": QWEN4_PACK_Q4K,
            "expert": expert,
            "file": "experts-L00.pack",
            "gate_bytes": ROLE_BYTES,
            "gate_type": QWEN4_PACK_Q4K,
            "layer": 0,
            "len": 3 * ROLE_BYTES,
            "offset": offset,
            "payload_bytes": 3 * ROLE_BYTES,
            "sha256": sha256,
            "up_bytes": ROLE_BYTES,
            "up_type": QWEN4_PACK_Q4K,
        })
    }

    fn manifest() -> serde_json::Value {
        serde_json::json!({
            "alignment": 4096,
            "bytes": 2 * 3 * ROLE_BYTES,
            "entries": [
                entry(1, 3 * ROLE_BYTES, &sha(1)),
                entry(0, 0, &sha(0)),
            ],
        })
    }

    #[test]
    fn manifest_parses_and_sorts_entries() {
        let entries = parse_qwen4_pack_manifest(&manifest(), 0, geometry()).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].expert, 0);
        assert_eq!(entries[1].expert, 1);
        assert_eq!(entries[0].gate, (0, ROLE_BYTES));
        assert_eq!(entries[0].up, (ROLE_BYTES, ROLE_BYTES));
        assert_eq!(entries[0].down, (2 * ROLE_BYTES, ROLE_BYTES));
        assert_eq!(entries[0].record_len(), 3 * ROLE_BYTES);
        assert_eq!(entries[1].offset(), 3 * ROLE_BYTES);
    }

    #[test]
    fn manifest_rejects_wrong_layer_or_missing_entries() {
        assert!(parse_qwen4_pack_manifest(&manifest(), 1, geometry()).is_err());
        let empty = serde_json::json!({ "entries": [] });
        assert!(parse_qwen4_pack_manifest(&empty, 0, geometry()).is_err());
    }

    #[test]
    fn manifest_rejects_non_q4k_role() {
        let mut m = manifest();
        m["entries"][0]["down_type"] = serde_json::json!(14);
        assert!(parse_qwen4_pack_manifest(&m, 0, geometry()).is_err());
    }

    #[test]
    fn manifest_rejects_wrong_role_bytes() {
        let mut m = manifest();
        m["entries"][0]["up_bytes"] = serde_json::json!(ROLE_BYTES - 144);
        assert!(parse_qwen4_pack_manifest(&m, 0, geometry()).is_err());
        let mut m2 = manifest();
        m2["entries"][0]["len"] = serde_json::json!(3 * ROLE_BYTES - 1);
        assert!(parse_qwen4_pack_manifest(&m2, 0, geometry()).is_err());
    }

    #[test]
    fn manifest_rejects_bad_sha_and_duplicate_expert() {
        let mut m = manifest();
        m["entries"][0]["sha256"] = serde_json::json!("xyz");
        assert!(parse_qwen4_pack_manifest(&m, 0, geometry()).is_err());
        let mut m2 = manifest();
        m2["entries"][0]["expert"] = serde_json::json!(0);
        assert!(parse_qwen4_pack_manifest(&m2, 0, geometry()).is_err());
    }

    #[test]
    fn manifest_rejects_overlap_unaligned_and_out_of_bounds() {
        let mut overlap = manifest();
        overlap["entries"][1]["offset"] = serde_json::json!(ROLE_BYTES);
        assert!(parse_qwen4_pack_manifest(&overlap, 0, geometry()).is_err());
        let mut unaligned = manifest();
        unaligned["entries"][1]["offset"] = serde_json::json!(3 * ROLE_BYTES + 1);
        assert!(parse_qwen4_pack_manifest(&unaligned, 0, geometry()).is_err());
        let mut oob = manifest();
        oob["bytes"] = serde_json::json!(ROLE_BYTES);
        assert!(parse_qwen4_pack_manifest(&oob, 0, geometry()).is_err());
    }

    fn record() -> Vec<u8> {
        (0..3 * ROLE_BYTES).map(|i| (i % 251) as u8).collect()
    }

    fn entry_for(record: &[u8]) -> Qwen4PackExpert {
        Qwen4PackExpert {
            layer: 0,
            expert: 7,
            file: "experts-L00.pack".into(),
            sha256: crate::patch::sha256_hex(record),
            gate: (0, ROLE_BYTES),
            up: (ROLE_BYTES, ROLE_BYTES),
            down: (2 * ROLE_BYTES, ROLE_BYTES),
        }
    }

    #[test]
    fn read_verifies_sha256_and_returns_three_roles() {
        let rec = record();
        let mut cursor = std::io::Cursor::new(rec.clone());
        let (g, u, d) = read_qwen4_pack_expert(&mut cursor, &entry_for(&rec)).unwrap();
        let rb = ROLE_BYTES as usize;
        assert_eq!(g, rec[..rb]);
        assert_eq!(u, rec[rb..2 * rb]);
        assert_eq!(d, rec[2 * rb..]);
    }

    #[test]
    fn read_rejects_tampered_payload() {
        let rec = record();
        let entry = entry_for(&rec);
        let mut bad = rec;
        bad[0] ^= 0xff;
        let mut cursor = std::io::Cursor::new(bad);
        assert!(read_qwen4_pack_expert(&mut cursor, &entry).is_err());
    }

    #[test]
    #[ignore = "requires L:/gsv_mirror/models/gsv-versus-ai/qwen4-expert-pack; run with --ignored"]
    fn real_qwen4_pack_manifest_validates() {
        let dir = std::env::var("QWEN4_PACK_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from("L:/gsv_mirror/models/gsv-versus-ai/qwen4-expert-pack")
            });
        let geometry = ExpertGeometry {
            d_model: 2048,
            ffn: 512,
        };
        // All 40 layers: 256 experts, Q4_K roles, aligned/non-overlapping offsets.
        for layer in 0..40 {
            let path = dir.join(format!("manifest-L{layer:02}.json"));
            let text = std::fs::read_to_string(&path).unwrap();
            let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
            let entries = parse_qwen4_pack_manifest(&manifest, layer, geometry).unwrap();
            assert_eq!(entries.len(), 256, "layer {layer}");
        }
        // End-to-end on the real artifact: verified read of expert 0.
        let mut src = Qwen4PackSource::new(&dir, geometry);
        let (g, u, d) = src.expert(0, 0).unwrap();
        assert_eq!(g.len(), ROLE_BYTES_REAL);
        assert_eq!(u.len(), ROLE_BYTES_REAL);
        assert_eq!(d.len(), ROLE_BYTES_REAL);
    }

    /// Q4_K bytes of one routed role in the real Qwen4 pack (512*2048 values).
    const ROLE_BYTES_REAL: usize = (512 * 2048 / 256) * 144;

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("qwen4-pack-tests")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_pack(dir: &std::path::Path, rec: &[u8]) -> Qwen4PackExpert {
        let entry = entry_for(rec);
        let manifest = serde_json::json!({
            "alignment": 4096,
            "bytes": rec.len(),
            "entries": [{
                "down_bytes": ROLE_BYTES,
                "down_type": QWEN4_PACK_Q4K,
                "expert": entry.expert,
                "file": entry.file,
                "gate_bytes": ROLE_BYTES,
                "gate_type": QWEN4_PACK_Q4K,
                "layer": entry.layer,
                "len": 3 * ROLE_BYTES,
                "offset": 0,
                "payload_bytes": 3 * ROLE_BYTES,
                "sha256": entry.sha256,
                "up_bytes": ROLE_BYTES,
                "up_type": QWEN4_PACK_Q4K,
            }],
        });
        std::fs::write(dir.join("manifest-L00.json"), manifest.to_string()).unwrap();
        std::fs::write(dir.join("experts-L00.pack"), rec).unwrap();
        entry
    }

    #[test]
    fn pack_source_reads_verified_expert_from_disk() {
        let dir = scratch_dir("source-ok");
        let rec = record();
        let entry = write_pack(&dir, &rec);
        let mut src = Qwen4PackSource::new(&dir, geometry());
        assert_eq!(src.entries(0).unwrap().len(), 1);
        let (g, u, d) = src.expert(0, 7).unwrap();
        let rb = ROLE_BYTES as usize;
        assert_eq!(g, rec[..rb]);
        assert_eq!(u, rec[rb..2 * rb]);
        assert_eq!(d, rec[2 * rb..]);
        assert_eq!(entry.offset(), 0);
    }

    #[test]
    fn pack_source_reports_missing_layer_and_expert() {
        let dir = scratch_dir("source-missing");
        write_pack(&dir, &record());
        let mut src = Qwen4PackSource::new(&dir, geometry());
        assert!(src.expert(0, 999).is_err());
        assert!(src.expert(3, 0).is_err());
    }

    #[test]
    fn pack_source_rejects_tampered_pack_file() {
        let dir = scratch_dir("source-tampered");
        let mut rec = record();
        write_pack(&dir, &rec);
        rec[0] ^= 0xff;
        std::fs::write(dir.join("experts-L00.pack"), &rec).unwrap();
        let mut src = Qwen4PackSource::new(&dir, geometry());
        assert!(src.expert(0, 7).is_err());
    }
}
