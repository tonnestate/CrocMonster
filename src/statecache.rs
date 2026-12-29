//! Persistent startup state for a llama-server: the state of a fixed prompt prefix, saved once and restored on every cold start.
//!
//! The state bytes are llama.cpp's own serialization (`llama_state_seq_save_file`, written by the server into its
//! `--slot-save-path`). This module only decides whether a saved file may be used: the key is a digest of everything the
//! state depends on (weights, tokenizer, exact prefix tokens, binaries, execution and context arguments), and the row in
//! RustedDuck holds the file's digest, its format header and the next-token log-probabilities recorded when it was made.
//! A file is used only if key, digest and header match; the caller then checks the recorded log-probabilities bitwise.

use rustedduck::database::{DatabaseError, DurableDatabase, Limits, ResultSet, Value as Sql};
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// Most state files kept on disk (each about 70 MB for a 200-token prefix).
pub const KEEP: usize = 4;

/// llama.h: LLAMA_STATE_SEQ_MAGIC 'ggsq' (little endian u32) and LLAMA_STATE_SEQ_VERSION 2.
pub const STATE_HEADER: [u8; 8] = [b'q', b's', b'g', b'g', 2, 0, 0, 0];

/// A state stored as a recipe of shared, immutable, content-addressed blocks (TC-007G item 1): `RECIPE_HEADER`, total
/// length (u64), then per block its blake3 (32 bytes) and length (u32). Blocks live once in `blocks/<blake3>.blk`, cut by
/// content-defined chunking (gear hash, 16..256 KiB, mean 64 KiB), so identical states (the same prefix recorded again
/// after a binary change) and identical runs inside different states (a shared KV prefix) are stored once. Reading
/// re-hashes every block, so a recipe restores exactly the bytes that were stored or nothing.
pub const RECIPE_HEADER: [u8; 8] = [b'q', b's', b'g', b'g', 3, b'c', b'a', b's'];

/// Disk budget for all state blocks (CROC_STATE_MB, default 1024 MiB); the least valuable recipes go first.
fn budget() -> u64 { std::env::var("CROC_STATE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024u64) << 20 }

fn gear() -> &'static [u64; 256] {
    static G: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    G.get_or_init(|| { let mut x = 0x9E37_79B9_7F4A_7C15u64; std::array::from_fn(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }) })
}

/// Content-defined cut points (exclusive ends).
pub fn chunks(data: &[u8]) -> Vec<usize> {
    const MIN: usize = 16 << 10; const MAX: usize = 256 << 10; const MASK: u64 = (1 << 16) - 1;
    let g = gear(); let mut cuts = Vec::new(); let mut start = 0; let mut h = 0u64;
    let mut i = 0;
    while i < data.len() {
        h = (h << 1).wrapping_add(g[data[i] as usize]); i += 1;
        let len = i - start;
        if (len >= MIN && h & MASK == 0) || len >= MAX { cuts.push(i); start = i; h = 0; }
    }
    if start < data.len() { cuts.push(data.len()); }
    cuts
}

/// Result of storing one state: blocks, newly written blocks and their bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stored { pub blocks: usize, pub new_blocks: usize, pub new_bytes: usize, pub total: usize }

/// Everything a saved state depends on. Each field is text so the key derivation is visible and stable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub weights: String,   // blake3 of the whole model file
    pub tokenizer: String, // blake3 of all tokenizer.* metadata entries (key, type, raw value)
    pub tokens: Vec<u32>,  // exact prefix tokens whose state is saved
    pub backend: String,   // blake3 of the server binary, its libraries and the preloaded library
    pub exec: String,      // server arguments and numerics-relevant environment, as passed
    pub format: String,    // state format the binaries write
}

impl Manifest {
    pub fn text(&self) -> String {
        let toks: Vec<String> = self.tokens.iter().map(|t| t.to_string()).collect();
        format!("weights={}\ntokenizer={}\ntokens={}\nbackend={}\nexec={}\nformat={}\n", self.weights, self.tokenizer, toks.join(","), self.backend, self.exec, self.format)
    }
    pub fn key(&self) -> String {
        hex(blake3::hash(self.text().as_bytes()).as_bytes())
    }
}

/// One usable entry: the file name inside the slot directory and what was recorded with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub file: String,
    pub digest: String,
    pub probe: String, // next-token log-probabilities after the full prefix, as the server printed them
}

#[derive(Debug)]
pub enum Error {
    Database(DatabaseError),
    Io(std::io::Error),
    /// Stored row is malformed.
    Corrupt,
}
impl From<DatabaseError> for Error {
    fn from(e: DatabaseError) -> Self { Error::Database(e) }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self { Error::Io(e) }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Database(e) => write!(f, "database: {e:?}"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Corrupt => f.write_str("malformed state cache row"),
        }
    }
}
impl std::error::Error for Error {}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn unhex(text: &str) -> Option<String> {
    if text.len() % 2 != 0 || !text.is_ascii() {
        return None;
    }
    let b: Option<Vec<u8>> = (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok()).collect();
    String::from_utf8(b?).ok()
}
fn is_hex(s: &str) -> bool {
    s.bytes().all(|c| c.is_ascii_hexdigit())
}

extern "C" {
    fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
}

/// blake3 of a file, streamed. Pages read only for hashing are dropped again (POSIX_FADV_DONTNEED), so hashing the
/// 13 GB of weights does not fill the page cache outside the server's memory budget.
pub fn file_digest(path: &Path) -> std::io::Result<String> {
    use std::os::fd::AsRawFd;
    let mut f = std::fs::File::open(path)?;
    let mut h = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0i64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        done += n as i64;
        if done % (64 << 20) == 0 {
            unsafe { posix_fadvise(f.as_raw_fd(), done - (64 << 20), 64 << 20, 4) };
        }
    }
    unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
    Ok(hex(h.finalize().as_bytes()))
}

/// The first 8 bytes of a state file.
pub fn header(path: &Path) -> std::io::Result<[u8; 8]> {
    let mut b = [0u8; 8];
    std::fs::File::open(path)?.read_exact(&mut b)?;
    Ok(b)
}

pub struct StateCache {
    db: DurableDatabase,
    dir: PathBuf,
}

impl StateCache {
    /// `dir` is the server's --slot-save-path; the database lives next to the files.
    /// Number of persisted inference states.
    pub fn len(&mut self) -> usize {
        match self.db.execute("SELECT key FROM croc_state") { Ok(rustedduck::database::ResultSet::Rows { rows, .. }) => rows.len(), _ => 0 }
    }
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Error> {
        let dir = dir.as_ref().to_path_buf();
        let mut db = DurableDatabase::open(dir.join("statecache.rustedduck.db"), Limits::default())?;
        db.execute("CREATE TABLE IF NOT EXISTS croc_state(key VARCHAR PRIMARY KEY, file VARCHAR NOT NULL, digest VARCHAR NOT NULL, probe VARCHAR NOT NULL, manifest VARCHAR NOT NULL)")?;
        db.execute("CREATE TABLE IF NOT EXISTS croc_weights(id VARCHAR PRIMARY KEY, digest VARCHAR NOT NULL)")?;
        Ok(Self { db, dir })
    }

    fn rows(&mut self, sql: &str) -> Result<Vec<Vec<String>>, Error> {
        match self.db.execute(sql)? {
            ResultSet::Rows { rows, .. } => rows
                .iter()
                .map(|r| r.iter().map(|v| if let Sql::Text(t) = v { Ok(t.to_string()) } else { Err(Error::Corrupt) }).collect())
                .collect(),
            ResultSet::Affected(_) => Err(Error::Corrupt),
        }
    }

    /// blake3 of the weights, recomputed only when path, inode, size or modification time change (a new weight version).
    pub fn weights_digest(&mut self, model: &Path) -> Result<String, Error> {
        let m = std::fs::metadata(model)?;
        let id = hex(blake3::hash(format!("{}|{}|{}|{}|{}", model.display(), m.dev(), m.ino(), m.size(), m.mtime_nsec() + m.mtime() * 1_000_000_000).as_bytes()).as_bytes());
        if let Some(r) = self.rows(&format!("SELECT digest FROM croc_weights WHERE id='{id}'"))?.first() {
            if r.len() == 1 && is_hex(&r[0]) {
                return Ok(r[0].clone());
            }
            return Err(Error::Corrupt);
        }
        let d = file_digest(model)?;
        self.db.execute(&format!("INSERT INTO croc_weights VALUES('{id}','{d}')"))?;
        Ok(d)
    }

    /// The entry for this manifest if its file exists, has the recorded digest and the expected header.
    /// A row whose file fails the check is removed with its file (automatic invalidation).
    pub fn lookup(&mut self, m: &Manifest) -> Result<Option<Entry>, Error> {
        let key = m.key();
        let rows = self.rows(&format!("SELECT file, digest, probe FROM croc_state WHERE key='{key}'"))?;
        let Some(r) = rows.first() else { return Ok(None) };
        let [file, digest, probe] = r.as_slice() else { return Err(Error::Corrupt) };
        let (Some(file), Some(probe)) = (unhex(file), unhex(probe)) else { return Err(Error::Corrupt) };
        let path = self.dir.join(&file);
        let ok = header(&path).map(|h| h == STATE_HEADER || h == RECIPE_HEADER).unwrap_or(false) && file_digest(&path).map(|d| &d == digest).unwrap_or(false);
        if !ok {
            self.forget(&key, &file)?;
            return Ok(None);
        }
        Ok(Some(Entry { file, digest: digest.clone(), probe }))
    }

    fn block_path(&self, h: &[u8]) -> PathBuf { self.dir.join("blocks").join(format!("{}.blk", hex(h))) }

    /// Writes `data` (a complete state file image) as a recipe `file` over shared blocks.
    pub fn store(&self, file: &str, data: &[u8]) -> std::io::Result<Stored> {
        if file.contains('/') { return Err(std::io::Error::other("file name")); }
        std::fs::create_dir_all(self.dir.join("blocks"))?;
        let mut rec = RECIPE_HEADER.to_vec(); rec.extend((data.len() as u64).to_le_bytes());
        let mut st = Stored { total: data.len(), ..Stored::default() }; let mut s0 = 0;
        for e in chunks(data) {
            let b = &data[s0..e]; let h = blake3::hash(b); let p = self.block_path(h.as_bytes());
            if !p.is_file() { let tmp = p.with_extension("tmp"); std::fs::write(&tmp, b)?; std::fs::rename(&tmp, &p)?; st.new_blocks += 1; st.new_bytes += b.len(); }
            rec.extend(h.as_bytes()); rec.extend((b.len() as u32).to_le_bytes()); st.blocks += 1; s0 = e;
        }
        let tmp = self.dir.join(format!("{file}.tmp")); std::fs::write(&tmp, &rec)?; std::fs::rename(&tmp, self.dir.join(file))?;
        Ok(st)
    }

    /// The state file image: a full file as written, or a recipe reassembled from verified blocks.
    pub fn load(&self, file: &str) -> std::io::Result<Vec<u8>> {
        let raw = std::fs::read(self.dir.join(file))?;
        if raw.len() < 16 || raw[..8] != RECIPE_HEADER { return Ok(raw); }
        let n = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let mut out = Vec::with_capacity(n);
        for e in raw[16..].chunks(36) {
            if e.len() != 36 { return Err(std::io::Error::other("recipe")); }
            let b = std::fs::read(self.block_path(&e[..32]))?;
            if blake3::hash(&b).as_bytes()[..] != e[..32] || b.len() != u32::from_le_bytes(e[32..].try_into().unwrap()) as usize { return Err(std::io::Error::other("block digest")); }
            out.extend(b);
        }
        if out.len() != n { return Err(std::io::Error::other("recipe length")); }
        Ok(out)
    }

    /// Block hashes a recipe refers to (none for a full file).
    fn refs(&self, file: &str) -> Vec<String> {
        let Ok(raw) = std::fs::read(self.dir.join(file)) else { return Vec::new() };
        if raw.len() < 16 || raw[..8] != RECIPE_HEADER { return Vec::new(); }
        raw[16..].chunks(36).filter(|e| e.len() == 36).map(|e| hex(&e[..32])).collect()
    }

    /// Records a freshly saved file. The file must already carry the expected header.
    pub fn record(&mut self, m: &Manifest, file: &str, probe: &str) -> Result<Entry, Error> {
        let path = self.dir.join(file);
        let h = header(&path)?;
        if h != STATE_HEADER && h != RECIPE_HEADER {
            return Err(Error::Corrupt);
        }
        let digest = file_digest(&path)?;
        let key = m.key();
        self.db.execute("BEGIN")?;
        let r = self
            .db
            .execute(&format!("DELETE FROM croc_state WHERE key='{key}'"))
            .and_then(|_| self.db.execute(&format!("INSERT INTO croc_state VALUES('{key}','{}','{digest}','{}','{}')", hex(file.as_bytes()), hex(probe.as_bytes()), hex(m.text().as_bytes()))));
        match r {
            Ok(_) => self.db.execute("COMMIT")?,
            Err(e) => {
                self.db.execute("ROLLBACK")?;
                return Err(e.into());
            }
        };
        Ok(Entry { file: file.to_string(), digest, probe: probe.to_string() })
    }

    /// Removes a row and its file (incompatible, corrupt, or failed verification).
    pub fn forget(&mut self, key: &str, file: &str) -> Result<(), Error> {
        if is_hex(key) {
            self.db.execute(&format!("DELETE FROM croc_state WHERE key='{key}'"))?;
        }
        if !file.is_empty() && !file.contains('/') {
            let _ = std::fs::remove_file(self.dir.join(file));
        }
        Ok(())
    }

    /// Removes rows whose file is gone and state files that no row refers to.
    pub fn prune(&mut self) -> Result<usize, Error> {
        let rows = self.rows("SELECT key, file, probe FROM croc_state")?;
        let mut known = std::collections::HashSet::new();
        let mut removed = 0;
        for r in &rows {
            let [key, file, _] = r.as_slice() else { return Err(Error::Corrupt) };
            let file = unhex(file).ok_or(Error::Corrupt)?;
            if self.dir.join(&file).is_file() {
                known.insert(file);
            } else {
                self.forget(key, "")?;
                removed += 1;
            }
        }
        // Admission and eviction by value (TC-007G item 7): a recipe's probe field carries "ms=<compute time>"; at most KEEP
        // recipes and at most the byte budget of unique blocks are kept, the cheapest to recompute (then the oldest) go first.
        let probe_ms: std::collections::HashMap<String, u64> = rows.iter().filter_map(|r| {
            let (f, p) = (unhex(&r[1])?, unhex(&r[2])?);
            // a row without a measured cost (older format) is evicted first, never kept over a measured recipe
            Some((f, p.strip_prefix("ms=").and_then(|v| v.parse().ok()).unwrap_or(0))) }).collect();
        let mut files: Vec<(u64, std::time::SystemTime, String)> = known.iter().filter_map(|f| std::fs::metadata(self.dir.join(f)).and_then(|m| m.modified()).ok()
            .map(|t| (probe_ms.get(f).copied().unwrap_or(0), t, f.clone()))).collect();
        files.sort();
        let unique = |files: &[(u64, std::time::SystemTime, String)]| -> u64 {
            let mut seen = std::collections::HashSet::new(); let mut n = 0u64;
            for (_, _, f) in files { let r = self.refs(f); if r.is_empty() { n += std::fs::metadata(self.dir.join(f)).map(|m| m.len()).unwrap_or(0); }
                for h in r { if seen.insert(h.clone()) { n += std::fs::metadata(self.dir.join("blocks").join(format!("{h}.blk"))).map(|m| m.len()).unwrap_or(0); } } }
            n };
        while files.len() > KEEP || (files.len() > 1 && unique(&files) > budget()) {
            let (_, _, f) = files.remove(0);
            let _ = std::fs::remove_file(self.dir.join(&f));
            known.remove(&f);
            removed += 1;
        }
        for e in std::fs::read_dir(&self.dir)? {
            let name = e?.file_name().to_string_lossy().into_owned();
            if (name.starts_with("croc-") || name.starts_with("cm-")) && name.ends_with(".state") && !known.contains(&name) {
                let _ = std::fs::remove_file(self.dir.join(&name));
                removed += 1;
            }
        }
        // blocks no kept recipe refers to
        let live: std::collections::HashSet<String> = known.iter().flat_map(|f| self.refs(f)).collect();
        if let Ok(rd) = std::fs::read_dir(self.dir.join("blocks")) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.strip_suffix(".blk").is_some_and(|h| !live.contains(h)) || name.ends_with(".tmp") { let _ = std::fs::remove_file(e.path()); }
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> Manifest {
        Manifest { weights: "w".into(), tokenizer: "t".into(), tokens: vec![1, 2, 3], backend: "b".into(), exec: "-t 4".into(), format: "ggsq2".into() }
    }

    #[test]
    fn every_component_changes_the_key() {
        let m = manifest();
        let k = m.key();
        let variants = [
            Manifest { weights: "w2".into(), ..m.clone() },
            Manifest { tokenizer: "t2".into(), ..m.clone() },
            Manifest { tokens: vec![1, 2], ..m.clone() },
            Manifest { tokens: vec![1, 2, 4], ..m.clone() },
            Manifest { backend: "b2".into(), ..m.clone() },
            Manifest { exec: "-t 4 -ub 32".into(), ..m.clone() },
            Manifest { format: "ggsq3".into(), ..m.clone() },
        ];
        for v in variants {
            assert_ne!(v.key(), k);
        }
        // token lists must not collide through concatenation
        assert_ne!(Manifest { tokens: vec![12, 3], ..m.clone() }.key(), Manifest { tokens: vec![1, 23], ..m }.key());
    }

    #[test]
    fn blocks_are_shared_and_verified() {
        let d = std::env::temp_dir().join(format!("cm-cas-{}", std::process::id())); let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let c = StateCache::open(&d).unwrap();
        let mut x = 1u64; let mut a: Vec<u8> = STATE_HEADER.to_vec(); a.extend((0..2_000_000).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }));
        let s1 = c.store("cm-a.state", &a).unwrap(); assert_eq!(s1.new_bytes, a.len());
        let s2 = c.store("cm-b.state", &a).unwrap(); assert_eq!(s2.new_bytes, 0, "identical state: no new block");
        let mut b = a.clone(); b.truncate(1_500_000); b.extend((0..300_000).map(|i| i as u8)); // shared prefix, different tail
        let s3 = c.store("cm-c.state", &b).unwrap(); assert!(s3.new_bytes < 600_000, "{s3:?}");
        assert_eq!(c.load("cm-a.state").unwrap(), a); assert_eq!(c.load("cm-c.state").unwrap(), b);
        let blk = std::fs::read_dir(d.join("blocks")).unwrap().next().unwrap().unwrap().path(); std::fs::write(&blk, b"x").unwrap();
        assert!(c.load("cm-a.state").is_err() || c.load("cm-c.state").is_err(), "a damaged block is detected");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn measured_recipe_outlives_unmeasured_rows() {
        let d = std::env::temp_dir().join(format!("cm-evict-{}", std::process::id())); let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let mut c = StateCache::open(&d).unwrap();
        let mut st = STATE_HEADER.to_vec(); st.extend_from_slice(b"legacy");
        for i in 0..KEEP { let f = format!("cm-old{i}.state"); std::fs::write(d.join(&f), &st).unwrap(); c.record(&Manifest { tokens: vec![i as u32], ..manifest() }, &f, "[probe]").unwrap(); }
        c.store("cm-new.state", &st).unwrap(); c.record(&Manifest { tokens: vec![99], ..manifest() }, "cm-new.state", "ms=52000").unwrap();
        c.prune().unwrap();
        assert!(d.join("cm-new.state").is_file() && c.load("cm-new.state").unwrap() == st, "the measured recipe and its blocks stay");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn record_lookup_and_invalidate() {
        let dir = std::env::temp_dir().join(format!("croc-statecache-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let m = manifest();
        let mut c = StateCache::open(&dir).unwrap();
        assert!(c.lookup(&m).unwrap().is_none());
        let mut bytes = STATE_HEADER.to_vec();
        bytes.extend_from_slice(b"state");
        std::fs::write(dir.join("croc-a.state"), &bytes).unwrap();
        assert!(c.record(&m, "croc-a.state", "[probe]").is_ok());
        let e = c.lookup(&m).unwrap().unwrap();
        assert_eq!((e.file.as_str(), e.probe.as_str()), ("croc-a.state", "[probe]"));
        assert!(c.lookup(&Manifest { exec: "-ub 1".into(), ..m.clone() }).unwrap().is_none()); // incompatible: not found
        // one flipped byte: the row and the file go away
        bytes[9] ^= 1;
        std::fs::write(dir.join("croc-a.state"), &bytes).unwrap();
        assert!(c.lookup(&m).unwrap().is_none());
        assert!(!dir.join("croc-a.state").exists());
        // wrong header is refused at record time
        std::fs::write(dir.join("croc-b.state"), b"GGUFxxxxstate").unwrap();
        assert!(c.record(&m, "croc-b.state", "p").is_err());
        assert_eq!(c.prune().unwrap(), 1); // croc-b.state has no row
        drop(c);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// CROC_CAS_PROBE=<state dir> CROC_CAS_OUT=<scratch dir>: store every state file of a directory as recipes and print the bytes.
#[cfg(test)]
#[test]
#[ignore]
fn cas_probe() {
    let (src, out) = (std::env::var("CROC_CAS_PROBE").unwrap(), std::env::var("CROC_CAS_OUT").unwrap());
    let c = StateCache::open(&out).unwrap(); let (mut tot, mut new) = (0, 0);
    let mut names: Vec<_> = std::fs::read_dir(&src).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".state")).collect(); names.sort();
    for n in names { let d = std::fs::read(Path::new(&src).join(&n)).unwrap(); let t0 = std::time::Instant::now(); let s = c.store(&n, &d).unwrap(); let ts = t0.elapsed();
        let t1 = std::time::Instant::now(); assert_eq!(c.load(&n).unwrap(), d, "bitwise restore"); 
        eprintln!("{n}: {} bytes, {} blocks, {} new ({} bytes), store {:.0} ms, load+verify {:.0} ms", s.total, s.blocks, s.new_blocks, s.new_bytes, ts.as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3); tot += s.total; new += s.new_bytes; }
    eprintln!("total {tot} bytes as files, {new} bytes as blocks");
}
