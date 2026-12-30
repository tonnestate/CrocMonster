//! Restores or creates the persistent startup state of a running llama-server (library: src/statecache.rs).
//!
//!     statecache --addr 127.0.0.1:8095 --prefix PREFIX.txt --model M.gguf --slots DIR --server BIN --exec "ARGS"
//!
//! The saved state covers the prefix without its last token. That token is always computed by the server after the
//! restore, and the log-probabilities it yields must equal, bit for bit, those recorded when the state was made.
//! Afterwards the slot holds the state of the whole prefix, and a request that starts with the prefix continues from it.
//! CROC_STATE_EXACT=1 (with the server started with -ctxcp 0, see /root/q4/server-8g.sh): the state covers tokens[..n-64]
//! (tokens[..n-T] with CROC_FA_TILE_MIN=T, then -ctxcp stays on for T <= 4)
//! and the slot is restored to it again after the probe, so the first request recomputes >= 64 tokens in one ubatch and
//! equals a cold full prompt bit for bit (reference configuration R64, ledger Q9-38c); costs 64 extra prompt tokens.
//! Any mismatch removes the entry and rebuilds it; the server itself never depends on this tool.
//! STATECACHE_PRELOAD names the server's LD_PRELOAD library (hashed, not loaded into this tool).
use crocmonster::statecache::{Manifest, StateCache, STATE_HEADER};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

#[path = "../runtime/src/gguf.rs"]
#[allow(dead_code)]
mod gguf;

struct Tee<T: Read> { inner: T, buf: Vec<u8> }
impl<T: Read> Read for Tee<T> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(out)?;
        self.buf.extend_from_slice(&out[..n]);
        Ok(n)
    }
}

/// blake3 of every tokenizer.* metadata entry: key, type and the raw value bytes.
fn tokenizer_digest(model: &Path) -> String {
    let f = std::io::BufReader::new(std::fs::File::open(model).expect("open model"));
    let mut r = gguf::R(Tee { inner: f, buf: Vec::new() });
    assert_eq!(&r.b::<4>(), b"GGUF");
    let _ver = r.u32();
    let (_nt, nkv) = (r.u64(), r.u64());
    let mut h = blake3::Hasher::new();
    for _ in 0..nkv {
        r.0.buf.clear();
        let k = r.s();
        let t = r.u32();
        r.skip(t);
        if k.starts_with("tokenizer.") {
            h.update(&(r.0.buf.len() as u64).to_le_bytes());
            h.update(&r.0.buf);
        }
    }
    h.finalize().to_hex().to_string()
}

/// blake3 over the server binary, every shared library next to it and the preloaded libraries.
fn backend_digest(server: &Path) -> String {
    let mut files = vec![server.to_path_buf()];
    if let Some(dir) = server.parent() {
        let mut libs: Vec<_> = std::fs::read_dir(dir).expect("bin dir").filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.to_string_lossy().contains(".so")).collect();
        libs.sort();
        files.extend(libs);
    }
    files.extend(std::env::var("STATECACHE_PRELOAD").unwrap_or_default().split([':', ' ']).filter(|s| !s.is_empty()).map(Into::into));
    let mut h = blake3::Hasher::new();
    for f in files {
        h.update(f.to_string_lossy().as_bytes());
        h.update(crocmonster::statecache::file_digest(&f).expect("hash backend file").as_bytes());
    }
    h.finalize().to_hex().to_string()
}

fn http(addr: &str, method: &str, path: &str, body: &str) -> Option<(u16, Value)> {
    let mut s = std::net::TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(1200))).ok()?;
    let req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    let mut resp = String::new();
    s.write_all(req.as_bytes()).ok()?;
    s.read_to_string(&mut resp).ok()?;
    let (head, b) = resp.split_once("\r\n\r\n")?;
    let code = head.split(' ').nth(1)?.parse().ok()?;
    Some((code, serde_json::from_str(b).unwrap_or(Value::Null)))
}

fn post(addr: &str, path: &str, body: Value) -> Result<Value, String> {
    match http(addr, "POST", path, &body.to_string()) {
        Some((200, v)) => Ok(v),
        Some((c, v)) => Err(format!("{path}: HTTP {c} {}", v.to_string().chars().take(200).collect::<String>())),
        None => Err(format!("{path}: no answer")),
    }
}

fn complete(addr: &str, tokens: &[u32], probs: u32) -> Result<Value, String> {
    post(addr, "/completion", json!({"prompt": tokens, "n_predict": 1, "n_probs": probs, "temperature": 0, "seed": 1, "cache_prompt": true}))
}

fn arg(args: &[String], name: &str) -> String {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| panic!("missing {name}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (addr, slots) = (arg(&args, "--addr"), arg(&args, "--slots"));
    let (prefix, model, server) = (std::fs::read_to_string(arg(&args, "--prefix")).expect("prefix"), arg(&args, "--model"), arg(&args, "--server"));
    let t0 = Instant::now();
    match run(&addr, &slots, &prefix, Path::new(&model), Path::new(&server), &arg(&args, "--exec"), t0) {
        Ok(v) => println!("{v}"),
        Err(e) => {
            println!("{}", json!({"statecache": "skipped", "error": e, "s": t0.elapsed().as_secs_f64()}));
            std::process::exit(1)
        }
    }
}

fn run(addr: &str, slots: &str, prefix: &str, model: &Path, server: &Path, exec: &str, t0: Instant) -> Result<Value, String> {
    let mut cache = StateCache::open(slots).map_err(|e| e.to_string())?;
    let env: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("CROC_") || k == "STATECACHE_PRELOAD" || k == "OMP_NUM_THREADS").map(|(k, v)| format!("{k}={v}")).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let weights = cache.weights_digest(model).map_err(|e| e.to_string())?;
    let (tokenizer, backend) = (tokenizer_digest(model), backend_digest(server));
    let t_ident = t0.elapsed().as_secs_f64();
    let ready = Instant::now();
    while !matches!(http(addr, "GET", "/health", ""), Some((200, _))) {
        if ready.elapsed() > Duration::from_secs(900) {
            return Err("server not ready".into());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let t_ready = t0.elapsed().as_secs_f64();
    let tok = post(addr, "/tokenize", json!({"content": prefix, "add_special": true, "parse_special": true}))?;
    let tokens: Vec<u32> = tok["tokens"].as_array().ok_or("tokenize")?.iter().filter_map(|t| t.as_u64().map(|x| x as u32)).collect();
    let exact = std::env::var("CROC_STATE_EXACT").is_ok_and(|v| v == "1");
    // tokens computed after every restore: 64 = the stock tiled-FA threshold; with CROC_FA_TILE_MIN=T (patched ggml,
    // ledger Q9-39b) T tokens suffice, because every prompt ubatch of >= T rows already takes the batch-invariant path
    let tile_min = std::env::var("CROC_FA_TILE_MIN").ok().and_then(|v| v.parse::<usize>().ok()).filter(|t| (2..=64).contains(t));
    let keep = if exact { tile_min.unwrap_or(64) } else { 1 };
    if tokens.len() <= keep {
        return Err(format!("prefix needs more than {keep} tokens"));
    }
    let n = tokens.len();
    let m = Manifest { weights, tokenizer, tokens: tokens.clone(), backend, exec: format!("{exec} | {}", env.join(" ")), format: format!("{STATE_HEADER:?}") };
    let key = m.key();
    let file = format!("croc-{}.state", &key[..32]);
    let probe_of = |v: &Value| v["completion_probabilities"].to_string();
    let check = |v: &Value, cache_n: usize, prompt_n: usize| v["timings"]["cache_n"].as_u64() == Some(cache_n as u64) && v["timings"]["prompt_n"].as_u64() == Some(prompt_n as u64);

    if let Some(e) = cache.lookup(&m).map_err(|e| e.to_string())? {
        let t = Instant::now();
        let r = post(addr, "/slots/0?action=restore", json!({"filename": e.file}))?;
        let t_restore = t.elapsed().as_secs_f64();
        if r["n_restored"].as_u64() == Some((n - keep) as u64) {
            let t = Instant::now();
            let v = complete(addr, &tokens, 10)?;
            let t_probe = t.elapsed().as_secs_f64();
            let again = || post(addr, "/slots/0?action=restore", json!({"filename": e.file})).map(|r| r["n_restored"].as_u64() == Some((n - keep) as u64));
            if check(&v, n - keep, keep) && probe_of(&v) == e.probe && (!exact || again()?) {
                cache.prune().map_err(|e| e.to_string())?;
                return Ok(json!({"statecache": "restored", "key": &key[..16], "tokens": n, "identity_s": t_ident, "ready_s": t_ready, "restore_s": t_restore,
                                 "last_token_s": t_probe, "total_s": t0.elapsed().as_secs_f64(), "probe_equal": true}));
            }
        }
        cache.forget(&key, &e.file).map_err(|e| e.to_string())?; // incompatible after all: never served
        eprintln!("statecache: entry {} failed verification and was removed", &key[..16]);
    }
    // Create: state of tokens[..n-keep], saved; then the rest, whose last log-probabilities become the probe.
    post(addr, "/slots/0?action=erase", json!({}))?;
    let t = Instant::now();
    let v = complete(addr, &tokens[..n - keep], 0)?;
    if !check(&v, 0, n - keep) {
        return Err(format!("unexpected prompt accounting: {}", v["timings"]));
    }
    let t_prefix = t.elapsed().as_secs_f64();
    let s = post(addr, "/slots/0?action=save", json!({"filename": file}))?;
    if s["n_saved"].as_u64() != Some((n - keep) as u64) {
        return Err(format!("saved {} tokens, expected {}", s["n_saved"], n - keep));
    }
    let v = complete(addr, &tokens, 10)?;
    if !check(&v, n - keep, keep) {
        return Err(format!("unexpected prompt accounting after save: {}", v["timings"]));
    }
    if exact && post(addr, "/slots/0?action=restore", json!({"filename": file}))?["n_restored"].as_u64() != Some((n - keep) as u64) {
        return Err("re-restore after probe failed".into());
    }
    cache.record(&m, &file, &probe_of(&v)).map_err(|e| e.to_string())?;
    cache.prune().map_err(|e| e.to_string())?;
    Ok(json!({"statecache": "created", "key": &key[..16], "tokens": n, "identity_s": t_ident, "ready_s": t_ready, "prefix_s": t_prefix, "total_s": t0.elapsed().as_secs_f64()}))
}
