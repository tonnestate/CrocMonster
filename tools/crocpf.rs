//! crocpf: LD_PRELOAD library that adds the lossless pre-gate expert prefetch (prefetch.rs) to an unmodified llama.cpp program,
//! e.g. llama-server. It wraps llama_init_from_model, installs an eval callback (only if none is set) and forwards to the real symbol.
//! Env: CROC_PREFETCH=k,s[,kick] (e.g. 8,2,1)  CROC_PREFETCH_MODEL=<same gguf>. kick=1 also requests the true top-8 of each layer
//! at ffn_moe_topk-<l> (Q9-20). k=0 with kick=1 gives kick only.
//! Q9-22: CROC_COLD=0 keeps MAP_POPULATE (default: dropped for the >4 GiB model mapping, replaced by prefetch::cold_plan);
//! CROC_PROMPT=1 enables streaming of the next layers' experts during prompt batches (default off: no gain in Q9-22).  Without CROC_PREFETCH it is a pure pass-through.
//! Decode (single-token) batches drive the prefetch; prompt batches only with CROC_PROMPT=1. kick=1 is refuted on this host (Q9-21, warm 1.18x).
//! Context-params layout: llama.cpp b9918 (cb_eval at 88, user at 96); ik_llama.cpp: CROC_CB_OFF=80 (cb_eval at 80, user at 88).
//! Q9-38: CROC_TRACE=<file> (instead of prefetch; CROC_TRACE_RAW=prefix,.. selects the raw rows, default l_out-) writes, for every F32/I32 graph tensor, one FNV-1a hash per token row
//! ("eval name op type ne pos hash"), only while <file>.on exists, the 8 expert ids of ffn_moe_topk-* rows and the raw rows of l_out-* to <file>.f32.
//! Build: rustc -O --edition 2021 --crate-type cdylib crocpf.rs  (no target-cpu=native: the VDOT kernels enable AVX2/FMA
//! themselves and croc_vec_dot_cols checks the CPU at run time, so the library also loads on SSE2-only x86-64)
//! No link-time dependency on ggml: its functions are resolved with dlsym(RTLD_DEFAULT) at first use, so the library can be preloaded
//! into launcher processes (bash, systemd-run, timeout) that do not have the llama libraries.
#[path = "prefetch.rs"]
mod prefetch;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;

#[repr(C, align(8))]
pub struct CtxParams([u8; 288]); // 288 = ik_llama.cpp size; mainline passes 160 (SysV memory class: the extra bytes are only read and forwarded)
extern "C" { fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void; fn syscall(n: i64, ...) -> i64; fn __errno_location() -> *mut i32; }

fn cold_enabled() -> bool {
    std::env::var("CROC_PREFETCH").map_or(false, |v| v != "off") && std::env::var("CROC_COLD").map_or(true, |v| v != "0")
}
const BIG: usize = 4 << 30;
/// mmap wrapper (Q9-22): drops MAP_POPULATE for mappings above 4 GiB (the model file) and starts the cold plan instead.
/// Everything else goes straight to the system call (no allocation on the common path; malloc may call mmap).
#[no_mangle]
pub unsafe extern "C" fn mmap(addr: *mut c_void, len: usize, prot: i32, mut flags: i32, fd: i32, off: i64) -> *mut c_void {
    const MAP_POPULATE: i32 = 0x8000;
    if flags & MAP_POPULATE != 0 && len > BIG && cold_enabled() {
        flags &= !MAP_POPULATE;
        if let Ok(m) = std::env::var("CROC_PREFETCH_MODEL") { let n = prefetch::cold_plan(&m); eprintln!("crocpf: populate dropped, cold plan requested {:.0} MB", n as f64 / 1e6); }
    }
    syscall(9, addr, len, prot as i64, flags as i64, fd as i64, off) as *mut c_void
}
/// posix_madvise wrapper: skips WILLNEED over the whole model file when the cold plan replaces it (glibc semantics otherwise).
#[no_mangle]
pub unsafe extern "C" fn posix_madvise(addr: *mut c_void, len: usize, advice: i32) -> i32 {
    if advice == 4 { return 0; } // POSIX_MADV_DONTNEED is a no-op in glibc
    if advice == 3 && len > BIG && cold_enabled() { return 0; }
    if syscall(28, addr, len, advice as i64) == -1 { *__errno_location() } else { 0 }
}
struct G { name: unsafe extern "C" fn(*const c_void) -> *const c_char, nel: unsafe extern "C" fn(*const c_void) -> i64,
    get: unsafe extern "C" fn(*const c_void, *mut c_void, usize, usize) }
static GG: std::sync::OnceLock<G> = std::sync::OnceLock::new();
fn g() -> &'static G {
    GG.get_or_init(|| unsafe {
        let f = |n: &CStr| { let p = dlsym(std::ptr::null_mut() /* RTLD_DEFAULT */, n.as_ptr()); assert!(!p.is_null(), "crocpf: {n:?} not found"); p };
        G { name: std::mem::transmute(f(c"ggml_get_name")), nel: std::mem::transmute(f(c"ggml_nelements")), get: std::mem::transmute(f(c"ggml_backend_tensor_get")) }
    })
}
static PF: Mutex<Option<prefetch::Pf>> = Mutex::new(None);
static S: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static KICK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn topk_layer(name: &str) -> Option<usize> {
    if !KICK.load(std::sync::atomic::Ordering::Relaxed) { return None; }
    let d = name.strip_prefix("ffn_moe_topk-")?;
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) { return None; }
    d.parse().ok()
}

fn layer(name: &str) -> Option<usize> {
    let d = name.strip_prefix("l_out-")?;
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) { return None; }
    let l: usize = d.parse().ok()?;
    let s = S.load(std::sync::atomic::Ordering::Relaxed);
    ((l + 1) % s == 0).then_some(l)
}

extern "C" fn cb(t: *mut c_void, ask: bool, _ud: *mut c_void) -> bool {
    let g = g();
    let name = unsafe { CStr::from_ptr((g.name)(t)) }.to_string_lossy();
    if let Some(l) = topk_layer(&name) {
        if ask { return true; }
        if unsafe { (g.nel)(t) } != 8 { return true; } // prompt batch: not observed
        let mut ids = [0i32; 8];
        unsafe { (g.get)(t, ids.as_mut_ptr() as *mut c_void, 0, 32) };
        if let Ok(mut g) = PF.lock() { if let Some(p) = g.as_mut() { p.on_topk(l, &ids); } }
        return true;
    }
    let Some(l) = layer(&name) else { return !ask };
    if ask { return true; }
    let nel = unsafe { (g.nel)(t) };
    if nel != 2048 { // prompt batch: stream the next layers' experts
        if nel > 2048 && std::env::var("CROC_PROMPT").map_or(false, |v| v == "1") { if let Ok(mut g) = PF.lock() { if let Some(p) = g.as_mut() { p.on_prompt(l); } } }
        return true;
    }
    let mut v = vec![0f32; 2048];
    unsafe { (g.get)(t, v.as_mut_ptr() as *mut c_void, 0, 2048 * 4) };
    if let Ok(mut g) = PF.lock() {
        if let Some(p) = g.as_mut() {
            if l + 1 == p.s { p.tok += 1; }
            p.on_lout(l, &v);
        }
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn llama_init_from_model(m: *mut c_void, mut p: CtxParams) -> *mut c_void {
    type F = unsafe extern "C" fn(*mut c_void, CtxParams) -> *mut c_void;
    let real = dlsym(-1isize as *mut c_void /* RTLD_NEXT */, c"llama_init_from_model".as_ptr());
    assert!(!real.is_null(), "crocpf: real llama_init_from_model not found");
    let real: F = std::mem::transmute(real);
    if let Ok(path) = std::env::var("CROC_TRACE") {
        let o: usize = std::env::var("CROC_CB_OFF").ok().and_then(|v| v.parse().ok()).unwrap_or(88);
        if u64::from_ne_bytes(p.0[o..o + 8].try_into().unwrap()) == 0 {
            *TR.lock().unwrap() = Some(Trace::open(&path));
            p.0[o..o + 8].copy_from_slice(&(cb_trace as extern "C" fn(*mut c_void, bool, *mut c_void) -> bool as usize).to_ne_bytes());
            eprintln!("crocpf: numerical trace to {path}");
        }
        return real(m, p);
    }
    if let (Ok(v), Ok(model)) = (std::env::var("CROC_PREFETCH"), std::env::var("CROC_PREFETCH_MODEL")) {
        let o: usize = std::env::var("CROC_CB_OFF").ok().and_then(|v| v.parse().ok()).unwrap_or(88);
        let cur = u64::from_ne_bytes(p.0[o..o + 8].try_into().unwrap());
        if cur == 0 {
            let k: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect();
            S.store(k[1], std::sync::atomic::Ordering::Relaxed);
            KICK.store(k.get(2) == Some(&1), std::sync::atomic::Ordering::Relaxed);
            *PF.lock().unwrap() = Some(prefetch::Pf::load(&model, k[0], k[1]));
            p.0[o..o + 8].copy_from_slice(&(cb as extern "C" fn(*mut c_void, bool, *mut c_void) -> bool as usize).to_ne_bytes());
            eprintln!("crocpf: pre-gate prefetch active k={} stride={} kick={}", k[0], k[1], k.get(2) == Some(&1));
        } else {
            eprintln!("crocpf: an eval callback is already set; prefetch not installed");
        }
    }
    real(m, p)
}

#[path = "../runtime/src/vdot.rs"]
mod vdot;
#[path = "../runtime/src/iqtables.rs"]
mod iqtables;

/// Q9-33: called by the patched ggml-cpu (weak symbol, CROC_VDOT=1) for one weight row and 2..16 Q8_K columns.
/// Handles Q6_K (14), IQ3_XXS (18), IQ2_S (22); returns false otherwise so ggml runs its stock 1x1 vec_dot. Bit-identical (q95 vdot).
#[no_mangle]
pub unsafe extern "C" fn croc_vec_dot_cols(ty: i32, n: i32, row: *const u8, cols: *const *const u8, ncols: i32, out: *mut f32) -> bool {
    use std::sync::OnceLock;
    static T: OnceLock<([u32; 256], [u64; 128], bool)> = OnceLock::new();
    let (g3, sg, ok) = T.get_or_init(|| {
        let ks = &iqtables::KSIGNS_IQ2XS;
        let signs: [u64; 128] = std::array::from_fn(|k| (0..8).fold(0u64, |a, j| a | (if (ks[k] >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j)));
        (iqtables::IQ3XXS_GRID, signs, is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    });
    if !ok || !(ty == 14 || ty == 18 || ty == 22) || n % 256 != 0 || !(2..=16).contains(&ncols) { return false; }
    let nb = n as usize / 256;
    let cols = std::slice::from_raw_parts(cols, ncols as usize);
    let out = std::slice::from_raw_parts_mut(out, ncols as usize);
    let mut c = 0;
    while c < cols.len() {
        let left = cols.len() - c;
        let take = if left == 5 { 3 } else { left.min(4) };
        macro_rules! go { ($nc:literal) => {{
            let ys: [*const u8; $nc] = std::array::from_fn(|k| cols[c + k]);
            let mut o = [0f32; $nc];
            match ty { 14 => vdot::q6k_multi::<$nc>(nb, row, &ys, &mut o), 18 => vdot::iq3_multi::<$nc>(nb, row, &ys, &mut o, g3, sg),
                       _ => vdot::iq2s_multi::<$nc>(nb, row, &ys, &mut o, &iqtables::IQ2S_GRID) }
            out[c..c + $nc].copy_from_slice(&o);
        }}}
        match take { 4 => go!(4), 3 => go!(3), 2 => go!(2), _ => go!(1) }
        c += take;
    }
    true
}

// ---- Q9-38 numerical trace -------------------------------------------------------------------------------------------
struct Trace { out: std::io::BufWriter<std::fs::File>, vals: std::io::BufWriter<std::fs::File>, raw: Vec<String>, on: String, active: bool, voff: u64, off: i64, n: i64, eval: u64 }
impl Trace {
    fn open(path: &str) -> Trace {
        let f = |p: String| std::io::BufWriter::new(std::fs::File::create(p).expect("crocpf: trace file"));
        Trace { out: f(path.to_string()), vals: f(format!("{path}.f32")), raw: std::env::var("CROC_TRACE_RAW").unwrap_or("l_out-".into()).split(',').map(String::from).collect(), on: format!("{path}.on"), active: false, voff: 0, off: 0, n: 0, eval: 0 }
    }
}
static TR: Mutex<Option<Trace>> = Mutex::new(None);
struct GT { nbytes: unsafe extern "C" fn(*const c_void) -> usize, contig: unsafe extern "C" fn(*const c_void) -> bool, opname: unsafe extern "C" fn(i32) -> *const c_char }
static GTT: std::sync::OnceLock<GT> = std::sync::OnceLock::new();
fn fnv(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3)) }

extern "C" fn cb_trace(t: *mut c_void, ask: bool, _ud: *mut c_void) -> bool {
    use std::io::Write;
    if ask { return true; }
    let g = g();
    let gt = GTT.get_or_init(|| unsafe {
        let f = |n: &CStr| { let p = dlsym(std::ptr::null_mut(), n.as_ptr()); assert!(!p.is_null(), "crocpf: {n:?} not found"); p };
        GT { nbytes: std::mem::transmute(f(c"ggml_nbytes")), contig: std::mem::transmute(f(c"ggml_is_contiguous")), opname: std::mem::transmute(f(c"ggml_op_name")) }
    });
    // ggml_tensor layout (ggml.h, b9918): type @0 (i32), ne[4] @16 (i64), op @80 (i32)
    let (ty, ne, op) = unsafe { (*(t as *const i32), *((t as *const u8).add(16) as *const [i64; 4]), *((t as *const u8).add(80) as *const i32)) };
    // ffn_moe_topk-* is a strided I32 view (first 8 of each argsort row): read it row by row via nb[1] @56
    let topk_view = ty == 26 && ne[0] == 8 && !unsafe { (gt.contig)(t) };
    if !(ty == 0 || ty == 26) || !(topk_view || unsafe { (gt.contig)(t) }) { return true; }
    let name = unsafe { CStr::from_ptr((g.name)(t)) }.to_string_lossy().replace(' ', "_");
    let opn = unsafe { CStr::from_ptr((gt.opname)(op)) }.to_string_lossy().into_owned();
    let mut nb = unsafe { (gt.nbytes)(t) };
    let mut buf = vec![0u8; nb];
    unsafe { (g.get)(t, buf.as_mut_ptr() as *mut c_void, 0, nb) };
    if topk_view {
        let s1 = unsafe { *((t as *const u8).add(56) as *const usize) };
        buf = (0..(ne[1] * ne[2] * ne[3]) as usize).flat_map(|r| buf[r * s1..r * s1 + 32].to_vec()).collect();
        nb = buf.len();
    }
    let Ok(mut guard) = TR.lock() else { return true };
    let Some(tr) = guard.as_mut() else { return true };
    if name == "model.input_embed" || name == "inp_embd" {   // first node of every ubatch graph
        let on = std::path::Path::new(&tr.on).exists();
        if on && !tr.active { tr.off = 0; tr.n = 0; }       // positions count from the first traced ubatch
        tr.active = on;
        tr.off += tr.n; tr.n = ne[1];
    }
    if !tr.active { return true; }
    tr.eval += 1;
    // token dimension: the last dimension of size n with only 1s after it
    // (a single-token ubatch is one row: the whole tensor belongs to that token)
    let d = (1..4).rev().find(|&d| ne[d] == tr.n && ne[d + 1..].iter().all(|&x| x == 1) && tr.n > 1);
    let (rows, base) = match d { Some(d) if ne[d] > 0 => (ne[d] as usize, tr.off), _ if tr.n == 1 => (1, tr.off), _ => (1, -1) };
    let rl = nb / rows.max(1);
    for r in 0..rows {
        let row = &buf[r * rl..(r + 1) * rl];
        let pos = if base < 0 { -1 } else { base + r as i64 };
        let extra = if name.starts_with("ffn_moe_topk-") && ty == 26 {
            row.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()).to_string()).collect::<Vec<_>>().join(",")
        } else if ty == 0 && tr.raw.iter().any(|p| name.starts_with(p.as_str())) {
            let _ = tr.vals.write_all(row); let o = tr.voff; tr.voff += row.len() as u64; format!("@{o}")
        } else { String::new() };
        let _ = writeln!(tr.out, "{} {} {} {} {},{},{},{} {} {:016x} {}", tr.eval, name, opn, ty, ne[0], ne[1], ne[2], ne[3], pos, fnv(row), extra);
    }
    let _ = tr.out.flush(); let _ = tr.vals.flush();
    true
}
