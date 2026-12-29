//! TC-007: crocmind on the own E1 engine (tools/engine.rs, tok.rs). Same interface as tools/llm.rs, which stays only as the
//! llama.cpp reference (build with RUSTFLAGS="--cfg llama_ref"). Grammar-constrained decoding is a byte DFA (regex-automata)
//! over the token pieces; the state cache stores E1 states (State::to_bytes).
use super::{engine, tok};
use regex_automata::{dfa::{dense, Automaton}, util::{primitives::StateID, start}, Anchored, MatchKind};
use std::time::Instant;

/// Program grammar of the formalization step as a regular expression (same language as the GBNF of the llama reference).
pub const PROGRAM_GRAMMAR: &str = r"(?:[a-z_][a-z0-9_]* ?= ?[^;\n]+(?:; ?|\n))*answer ?= ?[^;\n]+(?:;|\n)?";
pub const NAME: &str = "e1";
/// Files whose change invalidates stored states: the binary itself (the engine is compiled into it).
pub fn backend_files(_lib: &str) -> Vec<String> { std::env::current_exe().map(|p| vec![p.display().to_string()]).unwrap_or_default() }

#[derive(Clone, Copy, Debug, Default)]
pub struct Use { pub prompt: usize, pub reused: usize, pub generated: usize, pub prompt_ms: f64, pub gen_ms: f64, pub conf: f64 }

/// `snaps`: in-memory states at instruction-block boundaries (prefix sharing for a hybrid model: the recurrent layers cannot be
/// cut back, so reuse needs a checkpoint at the shared prefix; Marmot/SGLang prefix attach, adapted). Kept as engine states,
/// not bytes: a restore is one copy, not a parse; at most CROC_SNAPS (default 6), least recently used first out.
pub struct Llm { e: engine::Engine, t: tok::Tok, st: engine::State, lg: Vec<f32>, eog: Vec<u32>, pbuf: Vec<u8>, poff: Vec<u32>,
                 pub n_vocab: usize, pub hist: Vec<i32>, pub snaps: Vec<(Vec<i32>, engine::State)>, pub total: Use,
                 dfas: std::collections::HashMap<String, dense::DFA<Vec<u32>>> }

impl Llm {
    /// `lib`, `n_ctx`, `batch` are ignored (llama reference arguments); threads come from the engine's own settings.
    pub fn load(_lib: &str, model: &str, _n_ctx: i32, _threads: i32, _batch: i32) -> Result<Llm, String> {
        // E1 kernels use AVX2/FMA/F16C (tools/engine.rs, tools/vdot.rs); without them the engine is refused instead of faulting.
        #[cfg(target_arch = "x86_64")]
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return Err("E1 needs a CPU with AVX2, FMA and F16C; the deterministic routes run without the model".into());
        }
        let t = tok::Tok::load(model);
        let eog = [t.eos].into_iter().chain(t.id("<|im_end|>")).chain(t.id("<|endoftext|>")).collect();
        // decoded token pieces in one buffer with offsets: one allocation instead of one per vocabulary entry
        let (mut pbuf, mut poff) = (Vec::new(), vec![0u32]);
        for i in 0..t.text.len() as u32 { pbuf.extend(t.decode(&[i])); poff.push(pbuf.len() as u32); }
        let e = engine::Engine::load(model);
        Ok(Llm { n_vocab: e.n_vocab, e, t, st: engine::State::new(), lg: Vec::new(), eog, pbuf, poff, hist: Vec::new(), snaps: Vec::new(), total: Use::default(), dfas: Default::default() })
    }
    pub fn encode(&self, s: &str) -> Vec<i32> { self.t.encode(s).into_iter().map(|x| x as i32).collect() }
    pub fn count(&self, s: &str) -> usize { self.t.encode(s).len() }
    pub fn piece(&self, t: i32) -> &[u8] { let t = t as usize; if t + 1 < self.poff.len() { &self.pbuf[self.poff[t] as usize..self.poff[t + 1] as usize] } else { &[] } }
    pub fn decode(&self, toks: &[i32]) -> String { String::from_utf8_lossy(&toks.iter().flat_map(|&t| self.piece(t).iter().copied()).collect::<Vec<u8>>()).into_owned() }
    pub fn is_eog(&self, t: i32) -> bool { self.eog.contains(&(t as u32)) }
    pub fn state(&self) -> Vec<u8> { self.st.to_bytes() }
    /// Adopt a persisted state for `toks` and keep it as a snapshot.
    pub fn set_state(&mut self, b: &[u8], toks: &[i32]) -> bool {
        match engine::State::from_bytes(b) {
            Some(s) if s.pos == toks.len() => { self.st = s; self.hist = toks.to_vec(); self.lg.clear(); self.snap(); true }
            _ => { self.st.reset(); self.hist.clear(); self.lg.clear(); false }
        }
    }
    pub fn has_snap(&mut self, toks: &[i32]) -> bool { self.snaps.iter().any(|(k, _)| k == toks) }
    fn snap(&mut self) {
        let cap = std::env::var("CROC_SNAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(6usize).max(1);
        self.snaps.retain(|(k, _)| *k != self.hist);
        if self.snaps.len() >= cap { self.snaps.remove(0); }
        self.snaps.push((self.hist.clone(), self.st.clone()));
    }
    fn eval(&mut self, toks: &[i32]) {
        // prompt chunk: every chunk reads the routed experts' weights once (MoE grouping), so fewer, larger chunks = fewer weight passes
        let n = std::env::var("CROC_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512usize).max(1); // TC-007: 512 vs 64 on a 540-token prompt: 90.0 vs 116.1 s, same continuation
        for ch in toks.chunks(n) { let c: Vec<u32> = ch.iter().map(|&x| x as u32).collect(); self.lg = self.e.eval(&c, &mut self.st, &mut |_, _, _| {}); }
        self.hist.extend(toks);
    }
    /// Bring the context to exactly `toks`: continue when the history is a prefix, else restore the longest stored state that is
    /// a strict prefix (the recurrent layers cannot be cut back), else start from zero. At least one token is evaluated so the
    /// logits belong to the last prompt token.
    pub fn feed(&mut self, toks: &[i32]) -> Result<Use, String> {
        let t0 = Instant::now();
        let mut u = Use::default();
        let prefix = self.hist.len() < toks.len() && toks[..self.hist.len()] == self.hist[..];
        if !prefix {
            let best = self.snaps.iter().enumerate().filter(|(_, (k, _))| k.len() < toks.len() && toks[..k.len()] == k[..]).max_by_key(|(_, (k, _))| k.len()).map(|(i, _)| i);
            match best { Some(i) => { let e = self.snaps.remove(i); self.st.clone_from(&e.1); self.hist = e.0.clone(); self.snaps.push(e); } // most recently used last
                         None => { self.st.reset(); self.hist.clear(); } }
        }
        u.reused = self.hist.len();
        let rest = toks[self.hist.len()..].to_vec();
        if rest.is_empty() { return Err("empty prompt".into()); }
        self.eval(&rest);
        u.prompt = rest.len();
        u.prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.total.prompt += u.prompt; self.total.reused += u.reused; self.total.prompt_ms += u.prompt_ms;
        Ok(u)
    }
    /// Keep the state after `toks` (an instruction block) for later reuse; returns the state bytes.
    pub fn keep(&mut self, toks: &[i32]) -> Result<Vec<u8>, String> {
        if let Some((_, s)) = self.snaps.iter().find(|(k, _)| k == toks) { return Ok(s.to_bytes()); }
        if self.hist != toks { self.feed(toks)?; }
        self.snap();
        Ok(self.state())
    }
    /// Greedy generation after `prompt`; `grammar` (regular expression, see PROGRAM_GRAMMAR) constrains every token, an
    /// end-of-generation token only where the text is complete; `stop(text)` ends early. Returns (text, use).
    pub fn generate(&mut self, prompt: &[i32], max: usize, grammar: Option<&str>, stop: &mut dyn FnMut(&str) -> bool) -> Result<(String, Use), String> {
        let mut u = self.feed(prompt)?;
        // compiled once per grammar and kept (the formalization runs it twice per request)
        let dfa = match grammar { None => None, Some(g) => Some(match self.dfas.remove(g) { Some(d) => d,
            None => dense::Builder::new().configure(dense::Config::new().match_kind(MatchKind::All)).build(g).map_err(|e| format!("grammar: {e}"))? }) };
        let mut ds: Option<StateID> = dfa.as_ref().map(|d| d.start_state(&start::Config::new().anchored(Anchored::Yes))).transpose().map_err(|e| format!("grammar start: {e}"))?;
        let t0 = Instant::now();
        let (mut out, mut lp) = (Vec::<i32>::new(), 0f64);
        for _ in 0..max {
            let l = &self.lg;
            let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            lp -= l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln(); // confidence as in the reference (E1-56)
            let pick = match (&dfa, ds) {
                (None, _) => l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0,
                (Some(d), Some(s)) => {
                    let done = d.is_match_state(d.next_eoi_state(s));
                    let walk = |t: usize| -> Option<StateID> { let p = self.piece(t as i32); if p.is_empty() { return None; }
                        let mut x = s; for &b in p { x = d.next_state(x, b); if d.is_dead_state(x) || d.is_quit_state(x) { return None; } } Some(x) };
                    let ok = |t: usize| if self.eog.contains(&(t as u32)) { done.then_some((t, s)) } else { walk(t).map(|x| (t, x)) };
                    // the unconstrained argmax usually fits the grammar: sort the vocabulary only when it does not
                    let best = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
                    let Some((t, nx)) = ok(best).or_else(|| { let mut order: Vec<usize> = (0..l.len()).collect();
                        order.sort_unstable_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
                        order.into_iter().find_map(ok) }) else { break };
                    ds = Some(nx); t
                }
                _ => break,
            };
            if self.eog.contains(&(pick as u32)) { break; }
            out.push(pick as i32);
            self.eval(&[pick as i32]);
            if stop(&self.decode(&out)) { break; }
        }
        if let (Some(g), Some(d)) = (grammar, dfa) { self.dfas.insert(g.to_string(), d); }
        u.generated = out.len();
        u.conf = (lp / (out.len() + 1) as f64).exp();
        u.gen_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.total.generated += u.generated; self.total.gen_ms += u.gen_ms;
        Ok((self.decode(&out), u))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn program_grammar_accepts_programs_and_rejects_prose() {
        let d = dense::Builder::new().configure(dense::Config::new().match_kind(MatchKind::All)).build(PROGRAM_GRAMMAR).unwrap();
        let s0 = d.start_state(&start::Config::new().anchored(Anchored::Yes)).unwrap();
        let run = |t: &str| t.bytes().try_fold(s0, |s, b| { let x = d.next_state(s, b); (!d.is_dead_state(x)).then_some(x) });
        let full = |t: &str| run(t).is_some_and(|s| d.is_match_state(d.next_eoi_state(s)));
        assert!(full("a = 4 * 120; b = a + 1\nanswer = b / 2"));
        assert!(run("total_km = s1 + s").is_some(), "prefix stays viable");
        assert!(!full("a = 4 * 120;"), "no answer line yet");
        assert!(run("Here is the program").is_none());
        assert!(run("```python").is_none());
    }
}
