//! In-process inference on the patched llama.cpp build through tools/llama/croc_llama.cpp (TC-006, 2026-12-29).
//! Loaded with dlopen (no build script, no extra crate). Provides the real Qwen tokenizer, exact prefix reuse, model-bound
//! sequence states (persisted through statecache.rs / RustedDuck), grammar-constrained greedy generation and llama.cpp's own
//! prompt/generation timings.
#![allow(dead_code)]
use std::ffi::{c_char, c_int, c_void, CString};

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
}

macro_rules! fns {
    ($($n:ident : fn($($a:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)] struct F { $($n: unsafe extern "C" fn($($a),*) $(-> $r)?,)* }
        impl F { unsafe fn load(h: *mut c_void) -> Result<F, String> { Ok(F { $($n: {
            let p = dlsym(h, CString::new(stringify!($n)).unwrap().as_ptr());
            if p.is_null() { return Err(format!("symbol {} missing", stringify!($n))); }
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($a),*) $(-> $r)?>(p) },)* }) } }
    };
}
fns! {
    cm_load: fn(*const c_char, c_int, c_int, c_int) -> *mut c_void;
    cm_n_vocab: fn(*mut c_void) -> c_int;
    cm_tokenize: fn(*mut c_void, *const c_char, c_int, *mut i32, c_int, c_int) -> c_int;
    cm_piece: fn(*mut c_void, i32, *mut c_char, c_int) -> c_int;
    cm_is_eog: fn(*mut c_void, i32) -> c_int;
    cm_eval: fn(*mut c_void, *const i32, c_int) -> c_int;
    cm_logits: fn(*mut c_void) -> *const f32;
    cm_clear: fn(*mut c_void);
    cm_seq_rm: fn(*mut c_void, c_int) -> c_int;
    cm_state_size: fn(*mut c_void) -> usize;
    cm_state_get: fn(*mut c_void, *mut u8, usize) -> usize;
    cm_state_set: fn(*mut c_void, *const u8, usize) -> usize;
    cm_sampler: fn(*mut c_void, *const c_char) -> *mut c_void;
    cm_sample: fn(*mut c_void, *mut c_void) -> i32;
    cm_sampler_free: fn(*mut c_void);
    cm_perf: fn(*mut c_void, *mut f64);
}

/// Program grammar of the formalization step (GBNF for the llama.cpp sampler; tools/e1.rs has the same language as a regex).
pub const PROGRAM_GRAMMAR: &str = r#"root ::= (stmt sep)* ans
stmt ::= name ws "=" ws rhs
ans ::= "answer" ws "=" ws rhs
sep ::= ";" ws | "\n"
rhs ::= [^;\n]+
name ::= [a-z_] [a-z0-9_]*
ws ::= " "?"#;
pub const NAME: &str = "llama.cpp-reference";
/// Files whose change invalidates stored states: the shim, the llama/ggml libraries, the preloaded hook.
pub fn backend_files(lib: &str) -> Vec<String> { vec![lib.into(), "/root/q4/ext/bitnet-croc/build-croc/bin/libllama.so".into(), "/root/q4/ext/bitnet-croc/build-croc/bin/libggml-cpu.so".into(), std::env::var("LD_PRELOAD").unwrap_or_default()] }

/// Counters for one request: prompt tokens actually evaluated, tokens reused from memory, generated tokens, times.
#[derive(Clone, Copy, Debug, Default)]
pub struct Use { pub prompt: usize, pub reused: usize, pub generated: usize, pub prompt_ms: f64, pub gen_ms: f64, pub conf: f64 }

pub struct Llm { f: F, h: *mut c_void, pub n_vocab: usize, pub hist: Vec<i32>, pub snaps: Vec<(Vec<i32>, Vec<u8>)>, pub total: Use }

impl Llm {
    pub fn load(lib: &str, model: &str, n_ctx: i32, threads: i32, batch: i32) -> Result<Llm, String> {
        unsafe {
            let h = dlopen(CString::new(lib).unwrap().as_ptr(), 2 | 0x100 /* RTLD_NOW | RTLD_GLOBAL: the preloaded hook library resolves llama symbols globally */);
            if h.is_null() { return Err(format!("dlopen {lib} failed")); }
            let f = F::load(h)?;
            let c = (f.cm_load)(CString::new(model).unwrap().as_ptr(), n_ctx, threads, batch);
            if c.is_null() { return Err(format!("model {model} failed to load")); }
            let n_vocab = (f.cm_n_vocab)(c) as usize;
            Ok(Llm { f, h: c, n_vocab, hist: Vec::new(), snaps: Vec::new(), total: Use::default() })
        }
    }
    /// Real Qwen tokenizer (special tokens such as <|im_start|> are parsed).
    pub fn encode(&self, s: &str) -> Vec<i32> {
        let mut out = vec![0i32; s.len() + 16];
        let n = unsafe { (self.f.cm_tokenize)(self.h, s.as_ptr() as *const c_char, s.len() as c_int, out.as_mut_ptr(), out.len() as c_int, 1) };
        out.truncate(n.max(0) as usize);
        out
    }
    pub fn count(&self, s: &str) -> usize { self.encode(s).len() }
    pub fn piece(&self, t: i32) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        let n = unsafe { (self.f.cm_piece)(self.h, t, b.as_mut_ptr() as *mut c_char, 64) };
        b.truncate(n.max(0) as usize);
        b
    }
    pub fn decode(&self, toks: &[i32]) -> String { String::from_utf8_lossy(&toks.iter().flat_map(|&t| self.piece(t)).collect::<Vec<u8>>()).into_owned() }
    pub fn is_eog(&self, t: i32) -> bool { unsafe { (self.f.cm_is_eog)(self.h, t) != 0 } }
    pub fn logits(&self) -> &[f32] { unsafe { std::slice::from_raw_parts((self.f.cm_logits)(self.h), self.n_vocab) } }
    fn perf(&self) -> [f64; 4] { let mut p = [0f64; 4]; unsafe { (self.f.cm_perf)(self.h, p.as_mut_ptr()) }; p }
    pub fn state(&self) -> Vec<u8> {
        unsafe { let n = (self.f.cm_state_size)(self.h); let mut b = vec![0u8; n]; let k = (self.f.cm_state_get)(self.h, b.as_mut_ptr(), n); b.truncate(k); b }
    }
    pub fn set_state(&mut self, b: &[u8], toks: &[i32]) -> bool {
        let ok = unsafe { (self.f.cm_state_set)(self.h, b.as_ptr(), b.len()) } == b.len();
        self.hist = if ok { toks.to_vec() } else { Vec::new() };
        ok
    }
    /// Bring the context to exactly `toks`, reusing what is already computed: the current history when it is a prefix
    /// (attention part truncated exactly where possible), else the longest stored state that is a prefix. The model's
    /// recurrent layers cannot be cut back, so a diverging history is replaced by a stored state or recomputed.
    pub fn feed(&mut self, toks: &[i32]) -> Result<Use, String> {
        let p0 = self.perf();
        let mut u = Use::default();
        let common = self.hist.iter().zip(toks).take_while(|(a, b)| a == b).count();
        if common < self.hist.len() || common == toks.len() {
            // history diverges (or nothing new to evaluate: keep one token to get fresh logits)
            let want = if common == toks.len() { toks.len().saturating_sub(1) } else { common };
            let cut_ok = want > 0 && unsafe { (self.f.cm_seq_rm)(self.h, want as c_int) } == 1 && want == common.min(want);
            if cut_ok { self.hist.truncate(want); } else {
                // any stored state that is a strict prefix of the new prompt (it need not share history with the current context)
                let best = self.snaps.iter().enumerate().filter(|(_, (k, _))| k.len() < toks.len() && toks[..k.len()] == k[..]).max_by_key(|(_, (k, _))| k.len()).map(|(i, _)| i);
                match best { Some(i) => { let (k, s) = self.snaps[i].clone(); if !self.set_state(&s, &k) { unsafe { (self.f.cm_clear)(self.h) }; self.hist.clear(); } }
                             None => { unsafe { (self.f.cm_clear)(self.h) }; self.hist.clear(); } }
            }
        }
        u.reused = self.hist.len();
        let rest = &toks[self.hist.len()..];
        if !rest.is_empty() {
            let r = unsafe { (self.f.cm_eval)(self.h, rest.as_ptr(), rest.len() as c_int) };
            if r != 0 { unsafe { (self.f.cm_clear)(self.h) }; self.hist.clear(); return Err(format!("llama_decode {r}")); }
        }
        self.hist = toks.to_vec();
        let p1 = self.perf();
        u.prompt = rest.len();
        u.prompt_ms = (p1[0] - p0[0]) + (p1[2] - p0[2]);
        self.total.prompt += u.prompt; self.total.reused += u.reused; self.total.prompt_ms += u.prompt_ms;
        Ok(u)
    }
    /// Keep the state after `toks` (an instruction block) for later reuse; returns the state bytes.
    pub fn keep(&mut self, toks: &[i32]) -> Result<Vec<u8>, String> {
        if let Some((_, s)) = self.snaps.iter().find(|(k, _)| k == toks) { return Ok(s.clone()); }
        self.feed(toks)?;
        let s = self.state();
        self.snaps.push((toks.to_vec(), s.clone()));
        Ok(s)
    }
    /// Greedy generation after `prompt`; `grammar` (GBNF) constrains every token; `stop(text)` ends early. Returns (text, use).
    pub fn generate(&mut self, prompt: &[i32], max: usize, grammar: Option<&str>, stop: &mut dyn FnMut(&str) -> bool) -> Result<(String, Use), String> {
        let mut u = self.feed(prompt)?;
        let g = CString::new(grammar.unwrap_or("")).unwrap();
        let sm = unsafe { (self.f.cm_sampler)(self.h, g.as_ptr()) };
        if sm.is_null() { return Err("grammar does not parse".into()); }
        let p0 = self.perf();
        let (mut out, mut text, mut lp) = (Vec::new(), String::new(), 0f64);
        for _ in 0..max {
            { // confidence: geometric mean of the max softmax probability (E1-56), read from the logits before sampling
                let l = self.logits(); let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                lp -= l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln();
            }
            let t = unsafe { (self.f.cm_sample)(self.h, sm) };
            if self.is_eog(t) { break; }
            out.push(t);
            text = self.decode(&out);
            let r = unsafe { (self.f.cm_eval)(self.h, &t, 1) };
            self.hist.push(t);
            if r != 0 { break; }
            if stop(&text) { break; }
        }
        unsafe { (self.f.cm_sampler_free)(sm) };
        let p1 = self.perf();
        u.generated = out.len();
        u.conf = (lp / (out.len() + 1) as f64).exp();
        u.gen_ms = (p1[0] - p0[0]) + (p1[2] - p0[2]);
        self.total.generated += u.generated; self.total.gen_ms += u.gen_ms;
        Ok((text, u))
    }
}
