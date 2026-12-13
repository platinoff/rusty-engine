//! ES-3-c: SSD prompt-state snapshot for `rusty qwen4-greedy`.
//!
//! A repeated prompt restores the carried decoder state from disk and skips the
//! prefill entirely (same idea as [`crate::statecache`] for the qwen35 runner).
//! Opt-in via `RUSTY_QWEN4_STATE_DIR` (set = enabled, `off` = disabled): A/B timing
//! runs are never silently cached.
//!
//! Design:
//! - keyed by FNV-1a over the prompt token ids + model path + layer count + width;
//! - one file per key, atomic `{key}.tmp` -> rename, `.q4state` extension;
//! - the file carries its geometry (`prompt_len`, `layers`, `n_embd`) and every
//!   vector length, so a corrupt or foreign snapshot degrades to an ordinary
//!   prefill, never to a wrong token;
//! - streaming codec (no whole-file buffer): write to the file, read from it;
//! - a snapshot above 512 MiB is refused so a runaway context cannot fill the SSD.

use std::io::{Read, Write};
use std::path::PathBuf;

use crate::core::{EngineError, Result};

const MAGIC: [u8; 6] = *b"RQ4ST1";
const VERSION: u32 = 1;
/// Cap for one f32 vector or one collection count (corrupt-file guard).
const MAX_VEC: usize = 1 << 26;
/// Refuse snapshots beyond this size.
const MAX_BYTES: u64 = 512 * 1024 * 1024;

fn err(msg: impl Into<String>) -> EngineError {
    EngineError {
        message: msg.into(),
    }
}

/// Immutable view of the post-prefill decoder state, ready to persist.
pub struct Qwen4StateView<'a> {
    pub prompt_len: usize,
    pub layers: usize,
    pub n_embd: usize,
    /// Residual of the last prompt token (`[n_embd*hc]`).
    pub residual: &'a [f32],
    pub gdn_state: &'a [Vec<f32>],
    pub conv_state: &'a [Vec<f32>],
    pub kv_k: &'a [Vec<Vec<f32>>],
    pub kv_v: &'a [Vec<Vec<f32>>],
    pub idx_k_raw: &'a [Vec<Vec<f32>>],
    pub idx_pooled: &'a [Vec<Vec<f32>>],
    pub ple_hist: &'a [Vec<f32>],
}

/// Owned snapshot restored by [`Qwen4StateCache::load`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4State {
    pub prompt_len: usize,
    pub layers: usize,
    pub n_embd: usize,
    pub residual: Vec<f32>,
    pub gdn_state: Vec<Vec<f32>>,
    pub conv_state: Vec<Vec<f32>>,
    pub kv_k: Vec<Vec<Vec<f32>>>,
    pub kv_v: Vec<Vec<Vec<f32>>>,
    pub idx_k_raw: Vec<Vec<Vec<f32>>>,
    pub idx_pooled: Vec<Vec<Vec<f32>>>,
    pub ple_hist: Vec<Vec<f32>>,
}

fn put_u64(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| err(format!("qwen4 state: write: {e}")))
}

fn put_f32v(w: &mut impl Write, v: &[f32]) -> Result<()> {
    put_u64(w, v.len() as u64)?;
    let mut buf = Vec::with_capacity(4096);
    for chunk in v.chunks(1024) {
        buf.clear();
        for f in chunk {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        w.write_all(&buf)
            .map_err(|e| err(format!("qwen4 state: write: {e}")))?;
    }
    Ok(())
}

fn put_vecs(w: &mut impl Write, vs: &[Vec<f32>]) -> Result<()> {
    put_u64(w, vs.len() as u64)?;
    for v in vs {
        put_f32v(w, v)?;
    }
    Ok(())
}

fn put_nested(w: &mut impl Write, vss: &[Vec<Vec<f32>>]) -> Result<()> {
    put_u64(w, vss.len() as u64)?;
    for vs in vss {
        put_vecs(w, vs)?;
    }
    Ok(())
}

impl Qwen4StateView<'_> {
    /// Serialize LE: magic + version + geometry + every state vector.
    pub fn write_to(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(&MAGIC)
            .map_err(|e| err(format!("qwen4 state: write: {e}")))?;
        w.write_all(&VERSION.to_le_bytes())
            .map_err(|e| err(format!("qwen4 state: write: {e}")))?;
        put_u64(w, self.prompt_len as u64)?;
        put_u64(w, self.layers as u64)?;
        put_u64(w, self.n_embd as u64)?;
        put_f32v(w, self.residual)?;
        put_vecs(w, self.gdn_state)?;
        put_vecs(w, self.conv_state)?;
        put_nested(w, self.kv_k)?;
        put_nested(w, self.kv_v)?;
        put_nested(w, self.idx_k_raw)?;
        put_nested(w, self.idx_pooled)?;
        put_vecs(w, self.ple_hist)?;
        Ok(())
    }
}

fn get_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| err(format!("qwen4 state: read: {e}")))?;
    Ok(u64::from_le_bytes(b))
}

fn get_count(r: &mut impl Read, what: &str) -> Result<usize> {
    let n = get_u64(r)? as usize;
    if n > MAX_VEC {
        return Err(err(format!("qwen4 state: {what} count {n} exceeds cap")));
    }
    Ok(n)
}

fn get_f32v(r: &mut impl Read) -> Result<Vec<f32>> {
    let n = get_count(r, "f32 vector")?;
    let mut out = vec![0.0f32; n];
    let mut buf = [0u8; 4096];
    let mut i = 0;
    while i < n {
        let take = (n - i).min(1024);
        let bytes = &mut buf[..take * 4];
        r.read_exact(bytes)
            .map_err(|e| err(format!("qwen4 state: read: {e}")))?;
        for (j, c) in bytes.chunks_exact(4).enumerate() {
            out[i + j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        i += take;
    }
    Ok(out)
}

fn get_vecs(r: &mut impl Read) -> Result<Vec<Vec<f32>>> {
    let n = get_count(r, "vec list")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(get_f32v(r)?);
    }
    Ok(out)
}

fn get_nested(r: &mut impl Read) -> Result<Vec<Vec<Vec<f32>>>> {
    let n = get_count(r, "nested list")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(get_vecs(r)?);
    }
    Ok(out)
}

impl Qwen4State {
    /// Parse [`Qwen4StateView::write_to`] output. Any drift is an error: the
    /// caller falls back to a full prefill on `Err`.
    pub fn read_from(r: &mut impl Read) -> Result<Self> {
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)
            .map_err(|e| err(format!("qwen4 state: read: {e}")))?;
        if magic != MAGIC {
            return Err(err("qwen4 state: bad magic"));
        }
        let mut vb = [0u8; 4];
        r.read_exact(&mut vb)
            .map_err(|e| err(format!("qwen4 state: read: {e}")))?;
        let ver = u32::from_le_bytes(vb);
        if ver != VERSION {
            return Err(err(format!("qwen4 state: unsupported version {ver}")));
        }
        let prompt_len = get_u64(r)? as usize;
        let layers = get_u64(r)? as usize;
        let n_embd = get_u64(r)? as usize;
        let residual = get_f32v(r)?;
        let gdn_state = get_vecs(r)?;
        let conv_state = get_vecs(r)?;
        let kv_k = get_nested(r)?;
        let kv_v = get_nested(r)?;
        let idx_k_raw = get_nested(r)?;
        let idx_pooled = get_nested(r)?;
        let ple_hist = get_vecs(r)?;
        Ok(Self {
            prompt_len,
            layers,
            n_embd,
            residual,
            gdn_state,
            conv_state,
            kv_k,
            kv_v,
            idx_k_raw,
            idx_pooled,
            ple_hist,
        })
    }

    /// Convenience for tests.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut r = data;
        let st = Self::read_from(&mut r)?;
        if !r.is_empty() {
            return Err(err("qwen4 state: trailing bytes"));
        }
        Ok(st)
    }

    /// Structural check against the live run before restoring.
    pub fn matches(&self, layers: usize, n_embd: usize, prompt_len: usize) -> bool {
        self.layers == layers
            && self.n_embd == n_embd
            && self.prompt_len == prompt_len
            && self.residual.len() == 4 * n_embd
            && self.gdn_state.len() == layers
            && self.conv_state.len() == layers
            && self.kv_k.len() == layers
            && self.kv_v.len() == layers
            && self.idx_k_raw.len() == layers
            && self.idx_pooled.len() == layers
    }

    /// Borrowed view for re-serialization.
    pub fn view(&self) -> Qwen4StateView<'_> {
        Qwen4StateView {
            prompt_len: self.prompt_len,
            layers: self.layers,
            n_embd: self.n_embd,
            residual: &self.residual,
            gdn_state: &self.gdn_state,
            conv_state: &self.conv_state,
            kv_k: &self.kv_k,
            kv_v: &self.kv_v,
            idx_k_raw: &self.idx_k_raw,
            idx_pooled: &self.idx_pooled,
            ple_hist: &self.ple_hist,
        }
    }
}

/// FNV-1a over prompt ids + model path + geometry (byte-exact prompt identity).
pub fn prompt_state_key(ids: &[u32], model: &str, layers: usize, n_embd: usize) -> u64 {
    let mut h = crate::statecache::prompt_key(ids);
    let mut mix = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for b in model.as_bytes() {
        mix(*b as u64);
    }
    mix(layers as u64);
    mix(n_embd as u64);
    h
}

/// SSD snapshot store for the qwen4 CLI (opt-in, see module docs).
pub struct Qwen4StateCache {
    dir: PathBuf,
}

impl Qwen4StateCache {
    /// `RUSTY_QWEN4_STATE_DIR` set (and not `off`) enables the cache; unset = off.
    pub fn open_default() -> Option<Self> {
        match std::env::var_os("RUSTY_QWEN4_STATE_DIR") {
            Some(v) if v == *"off" => None,
            Some(v) => Some(Self {
                dir: PathBuf::from(v),
            }),
            None => None,
        }
    }

    /// Explicit directory (tests).
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn file(&self, key: u64) -> PathBuf {
        self.dir.join(format!("{key:016x}.q4state"))
    }

    /// Atomic write (`{key}.tmp` -> rename); a failing disk degrades to `Err`.
    pub fn store(&self, key: u64, st: &Qwen4StateView<'_>) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| err(format!("qwen4 state: create dir: {e}")))?;
        let tmp = self.dir.join(format!("{key:016x}.tmp"));
        let count = {
            let file = std::fs::File::create(&tmp)
                .map_err(|e| err(format!("qwen4 state: create tmp: {e}")))?;
            let mut w = std::io::BufWriter::new(file);
            st.write_to(&mut w)?;
            w.flush()
                .map_err(|e| err(format!("qwen4 state: flush: {e}")))?;
            w.get_ref().metadata().map(|m| m.len()).unwrap_or(0)
        };
        if count > MAX_BYTES {
            let _ = std::fs::remove_file(&tmp);
            return Err(err(format!(
                "qwen4 state: snapshot {count} bytes exceeds the {MAX_BYTES} byte cap"
            )));
        }
        if let Ok(f) = std::fs::File::open(&tmp) {
            f.sync_all().ok();
        }
        std::fs::rename(&tmp, self.file(key))
            .map_err(|e| err(format!("qwen4 state: rename: {e}")))?;
        Ok(())
    }

    /// Load a snapshot for `key`; any failure is a miss (`None`).
    pub fn load(&self, key: u64) -> Option<Qwen4State> {
        let p = self.file(key);
        if std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) > MAX_BYTES {
            return None;
        }
        let file = std::fs::File::open(p).ok()?;
        let mut r = std::io::BufReader::new(file);
        Qwen4State::read_from(&mut r).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Qwen4State {
        Qwen4State {
            prompt_len: 3,
            layers: 2,
            n_embd: 4,
            residual: (0..16).map(|i| i as f32 * 0.5 - 2.0).collect(),
            gdn_state: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
            conv_state: vec![vec![5.0], vec![6.0]],
            kv_k: vec![vec![vec![7.0, 8.0]], vec![]],
            kv_v: vec![vec![vec![9.0]], vec![vec![10.0, 11.0]]],
            idx_k_raw: vec![vec![vec![12.0]], vec![]],
            idx_pooled: vec![vec![vec![13.0, 14.0]], vec![]],
            ple_hist: vec![vec![15.0], vec![16.0, 17.0]],
        }
    }

    #[test]
    fn round_trips_through_the_streaming_codec() {
        let st = sample();
        let mut buf = Vec::new();
        st.view().write_to(&mut buf).unwrap();
        let back = Qwen4State::from_bytes(&buf).unwrap();
        assert_eq!(back, st);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let st = sample();
        let mut buf = Vec::new();
        st.view().write_to(&mut buf).unwrap();
        let mut bad = buf.clone();
        bad[0] = b'X';
        assert!(Qwen4State::from_bytes(&bad).is_err());
        assert!(Qwen4State::from_bytes(&buf[..buf.len() - 3]).is_err());
    }

    #[test]
    fn matches_checks_geometry() {
        let st = sample();
        assert!(st.matches(2, 4, 3));
        assert!(!st.matches(2, 4, 4));
        assert!(!st.matches(3, 4, 3));
        assert!(!st.matches(2, 8, 3));
    }

    #[test]
    fn key_separates_model_and_geometry() {
        let a = prompt_state_key(&[1, 2, 3], "m1.gguf", 40, 2048);
        assert_eq!(a, prompt_state_key(&[1, 2, 3], "m1.gguf", 40, 2048));
        assert_ne!(a, prompt_state_key(&[1, 2, 4], "m1.gguf", 40, 2048));
        assert_ne!(a, prompt_state_key(&[1, 2, 3], "m2.gguf", 40, 2048));
        assert_ne!(a, prompt_state_key(&[1, 2, 3], "m1.gguf", 39, 2048));
    }
}
