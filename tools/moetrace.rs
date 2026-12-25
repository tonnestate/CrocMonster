//! moetrace: per-token MoE routing trace via llama.cpp's eval callback (tensors "ffn_moe_topk-<layer>").
//! Build: rustc -O --edition 2021 -L <llama lib dir> moetrace.rs   (links libllama, libggml-base)
//! Run:   moetrace model.gguf n_gen n_chars out.tsv corpus1.txt [corpus2.txt ...]
//! Output rows: corpus  phase(P|G)  pos  layer  e0..e7
//! Env MOETRACE_NOTRACE=1: do not record top-k (no graph splits for it).
//! Env MOETRACE_PREFETCH=k,s: on decode tokens, observe l_out-<l> only at layers with (l+1) % s == 0 (fewer graph splits), compute
//!   the exact router of layers l+1..l+s on l_out (pre-gate, post_attention_norm folded into the router) and posix_fadvise(WILLNEED)
//!   the gate/up/down slices of the top-k experts of each from a worker thread. Model computation is unchanged (lossless); only I/O
//!   timing changes. k = 0: pre-gate computed, nothing issued (overhead control). (Q9-11 used the older form k1,k2 = widths for l+1,l+2.) Prints decode ms/token and an FNV hash of the generated tokens to stderr.
//! Struct offsets below were measured with sizeof/offsetof against the same llama.h (llama.cpp b9918).
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::Write;
#[path = "gguf.rs"]
mod gguf;
use std::os::unix::io::AsRawFd;
extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }

struct Pf { k: usize, s: usize, w: Vec<Vec<f32>>, slices: Vec<Vec<(u64, u64, u64)>>, tx: std::sync::mpsc::Sender<(u64, u64)>, last: Vec<Vec<usize>>, tok: usize, issued: usize }
impl Pf {
    fn load(path: &str, k: usize, s: usize) -> Pf {
        use std::io::{Read, Seek, SeekFrom};
        let (mut r, infos, base) = gguf::infos(path);
        let mut f32t = |name: &str| -> Vec<f32> {
            let (_, dims, ty, off) = infos.iter().find(|i| i.0 == name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(*ty, 0);
            let n: u64 = dims.iter().product();
            let mut b = vec![0u8; n as usize * 4];
            r.0.seek(SeekFrom::Start(base + off)).unwrap(); r.0.read_exact(&mut b).unwrap();
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let (nl, d) = (40usize, 2048usize);
        let w: Vec<Vec<f32>> = (0..nl).map(|l| {
            let (mut wl, g) = (f32t(&format!("blk.{l}.ffn_gate_inp.weight")), f32t(&format!("blk.{l}.post_attention_norm.weight")));
            for row in wl.chunks_exact_mut(d) { for i in 0..d { row[i] *= g[i]; } } // fold the RMSNorm weight (ranking is RMS-invariant)
            wl }).collect();
        let slices = (0..nl).map(|l| ["gate", "up", "down"].iter().map(|p| {
            let (_, dims, ty, off) = infos.iter().find(|i| i.0 == format!("blk.{l}.ffn_{p}_exps.weight")).unwrap();
            let bs = match ty { 18 => 98, 22 => 82, 23 => 136, t => panic!("type {t}") };
            let per = dims[0] * dims[1] / 256 * bs;
            (base + off, per, dims[2]) }).collect()).collect();
        let (tx, rx) = std::sync::mpsc::channel::<(u64, u64)>();
        let fd = std::fs::File::open(path).unwrap();
        std::thread::spawn(move || { for (o, n) in rx { unsafe { posix_fadvise(fd.as_raw_fd(), o as i64, n as i64, 3) }; } });
        Pf { k, s, w, slices, tx, last: vec![vec![usize::MAX; 256]; nl], tok: 0, issued: 0 }
    }
    fn on_lout(&mut self, l: usize, x: &[f32]) {
        let k = self.k;
        for ahead in 1..=self.s {
            let l2 = l + ahead;
            if l2 >= 40 { continue; }
            let mut sc: Vec<(f32, usize)> = self.w[l2].chunks_exact(2048).enumerate().map(|(e, row)| {
                let mut a = [0f32; 8];
                for (r8, x8) in row.chunks_exact(8).zip(x.chunks_exact(8)) { for j in 0..8 { a[j] += r8[j] * x8[j]; } }
                (a.iter().sum(), e) }).collect();
            if k == 0 { continue; }
            sc.select_nth_unstable_by(k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
            for &(_, e) in &sc[..k] {
                if self.last[l2][e] == self.tok || self.last[l2][e].wrapping_add(1) == self.tok { continue; }
                self.last[l2][e] = self.tok;
                for &(o, per, _) in &self.slices[l2] { self.tx.send((o + e as u64 * per, per)).unwrap(); self.issued += 1; }
            }
        }
    }
}

#[repr(C)]
struct Batch { n_tokens: i32, token: *mut i32, embd: *mut f32, pos: *mut i32, n_seq_id: *mut i32, seq_id: *mut *mut i32, logits: *mut i8 }
#[repr(C, align(8))] struct CtxParams([u8; 160]);
#[repr(C, align(8))] struct ModelParams([u8; 72]);

#[link(name = "llama")]
extern "C" {
    fn llama_backend_init();
    fn llama_model_default_params() -> ModelParams;
    fn llama_context_default_params() -> CtxParams;
    fn llama_model_load_from_file(path: *const c_char, p: ModelParams) -> *mut c_void;
    fn llama_init_from_model(m: *mut c_void, p: CtxParams) -> *mut c_void;
    fn llama_model_get_vocab(m: *const c_void) -> *const c_void;
    fn llama_vocab_n_tokens(v: *const c_void) -> i32;
    fn llama_tokenize(v: *const c_void, text: *const c_char, len: i32, toks: *mut i32, max: i32, add_special: bool, parse_special: bool) -> i32;
    fn llama_batch_get_one(toks: *mut i32, n: i32) -> Batch;
    fn llama_decode(ctx: *mut c_void, b: Batch) -> i32;
    fn llama_get_logits_ith(ctx: *mut c_void, i: i32) -> *const f32;
    fn llama_get_memory(ctx: *const c_void) -> *mut c_void;
    fn llama_memory_clear(mem: *mut c_void, data: bool);
}
#[link(name = "ggml-base")]
extern "C" {
    fn ggml_get_name(t: *const c_void) -> *const c_char;
    fn ggml_nelements(t: *const c_void) -> i64;
    fn ggml_backend_tensor_get(t: *const c_void, data: *mut c_void, off: usize, size: usize);
}

struct St { corpus: usize, phase: u8, pos0: usize, rows: Vec<(usize, u8, usize, u32, [i32; 8])>, dump: Option<std::io::BufWriter<std::fs::File>>, notrace: bool, pf: Option<Pf> }

extern "C" fn cb(t: *mut c_void, ask: bool, ud: *mut c_void) -> bool {
    let name = unsafe { CStr::from_ptr(ggml_get_name(t)) }.to_string_lossy();
    let st = unsafe { &mut *(ud as *mut St) };
    if st.pf.is_some() && st.phase == b'G' && name.starts_with("l_out-") && name[6..].chars().all(|c| c.is_ascii_digit())
        && (name[6..].parse::<usize>().unwrap() + 1) % st.pf.as_ref().unwrap().s == 0 {
        if ask { return true; }
        let mut v = vec![0f32; 2048];
        assert_eq!(unsafe { ggml_nelements(t) }, 2048);
        unsafe { ggml_backend_tensor_get(t, v.as_mut_ptr() as *mut c_void, 0, 2048 * 4) };
        st.pf.as_mut().unwrap().on_lout(name[6..].parse().unwrap(), &v);
        if st.dump.is_none() { return true; }
    }
    // optional dump (env MOETRACE_DUMP) of l_out-<l> and attn_post_norm-<l> on decode tokens:
    // record = u32 corpus, u32 pos, u32 layer, u32 kind (0 = l_out, 1 = attn_post_norm), then n f32
    let kind = if name.starts_with("l_out-") { Some(0u32) } else if name.starts_with("attn_post_norm-") { Some(1) } else { None };
    if let (Some(k), true, true) = (kind, st.dump.is_some(), st.phase == b'G') {
        if ask { return true; }
        let n = unsafe { ggml_nelements(t) } as usize;
        let mut v = vec![0f32; n];
        unsafe { ggml_backend_tensor_get(t, v.as_mut_ptr() as *mut c_void, 0, n * 4) };
        let tail = &name[name.find('-').unwrap() + 1..];
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.len() != tail.len() { eprintln!("note: skipped tensor {name}"); return true; } // views/reshapes of the same data
        let l: u32 = digits.parse().unwrap();
        let w = st.dump.as_mut().unwrap();
        for x in [st.corpus as u32, st.pos0 as u32, l, k] { w.write_all(&x.to_le_bytes()).unwrap(); }
        for x in v { w.write_all(&x.to_le_bytes()).unwrap(); }
        return true;
    }
    let Some(l) = name.strip_prefix("ffn_moe_topk-") else { return !ask };
    if st.notrace { return !ask; }
    if ask { return true; }
    let n = unsafe { ggml_nelements(t) } as usize;
    assert_eq!(n % 8, 0, "topk not k=8");
    let mut v = vec![0i32; n];
    unsafe { ggml_backend_tensor_get(t, v.as_mut_ptr() as *mut c_void, 0, n * 4) };
    let layer: u32 = l.parse().unwrap();
    for (i, c) in v.chunks(8).enumerate() {
        st.rows.push((st.corpus, st.phase, st.pos0 + i, layer, c.try_into().unwrap()));
    }
    true
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (n_gen, n_chars): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let mut st = Box::new(St { corpus: 0, phase: b'P', pos0: 0, rows: Vec::new(),
        dump: std::env::var("MOETRACE_DUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap())),
        notrace: std::env::var("MOETRACE_NOTRACE").is_ok(),
        pf: std::env::var("MOETRACE_PREFETCH").ok().map(|v| { let k: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect(); Pf::load(&a[1], k[0], k[1]) }) });
    unsafe {
        llama_backend_init();
        let mp = llama_model_default_params();
        let m = llama_model_load_from_file(CString::new(a[1].as_str()).unwrap().as_ptr(), mp);
        assert!(!m.is_null(), "model load failed");
        let mut cp = llama_context_default_params();
        let put32 = |cp: &mut CtxParams, off: usize, v: u32| cp.0[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        put32(&mut cp, 0, 2048); put32(&mut cp, 4, 2048); put32(&mut cp, 8, 512); put32(&mut cp, 24, 4); put32(&mut cp, 28, 4);
        cp.0[88..96].copy_from_slice(&(cb as extern "C" fn(*mut c_void, bool, *mut c_void) -> bool as usize).to_ne_bytes());
        cp.0[96..104].copy_from_slice(&(&mut *st as *mut St as usize).to_ne_bytes());
        let ctx = llama_init_from_model(m, cp);
        assert!(!ctx.is_null(), "context init failed");
        let vocab = llama_model_get_vocab(m);
        let nv = llama_vocab_n_tokens(vocab) as usize;
        for (ci, f) in a[5..].iter().enumerate() {
            let txt = std::fs::read_to_string(f).unwrap();
            let mut end = n_chars.min(txt.len());
            while !txt.is_char_boundary(end) { end -= 1; }
            let c = CString::new(&txt[..end]).unwrap();
            let mut toks = vec![0i32; end + 16];
            let nt = llama_tokenize(vocab, c.as_ptr(), end as i32, toks.as_mut_ptr(), toks.len() as i32, true, false);
            assert!(nt > 0);
            toks.truncate(nt as usize);
            llama_memory_clear(llama_get_memory(ctx), true);
            st.corpus = ci; st.phase = b'P'; st.pos0 = 0;
            assert_eq!(llama_decode(ctx, llama_batch_get_one(toks.as_mut_ptr(), nt)), 0);
            let mut pos = nt as usize;
            let (t0, mut hsh) = (std::time::Instant::now(), 0xcbf29ce484222325u64);
            for _ in 0..n_gen {
                let lg = std::slice::from_raw_parts(llama_get_logits_ith(ctx, -1), nv);
                let mut best = 0;
                for i in 1..nv { if lg[i] > lg[best] { best = i; } }
                hsh = (hsh ^ best as u64).wrapping_mul(0x100000001b3);
                if let Some(p) = st.pf.as_mut() { p.tok += 1; }
                let mut t = [best as i32];
                st.phase = b'G'; st.pos0 = pos;
                assert_eq!(llama_decode(ctx, llama_batch_get_one(t.as_mut_ptr(), 1)), 0);
                pos += 1;
            }
            eprintln!("corpus {ci} {f}: prompt {nt} tokens, rows so far {}", st.rows.len());
            eprintln!("DECODE corpus {ci}: {:.1} ms/token over {n_gen}, token hash {hsh:016x}, prefetch slices issued {}",
                t0.elapsed().as_secs_f64() * 1e3 / n_gen as f64, st.pf.as_ref().map_or(0, |p| p.issued));
        }
    }
    if let Some(mut w) = st.dump.take() { w.flush().unwrap(); }
    let mut o = std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap());
    for (c, p, pos, l, e) in &st.rows {
        write!(o, "{c}\t{}\t{pos}\t{l}", *p as char).unwrap();
        for x in e { write!(o, "\t{x}").unwrap(); }
        writeln!(o).unwrap();
    }
}
