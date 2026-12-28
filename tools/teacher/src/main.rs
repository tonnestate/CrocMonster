//! E1-44 teacher: reference logits of a (near-lossless) model for KLD gauges of our weight variants.
//!   teacher model.gguf ids.txt ntok K [ngl]   (ids.txt: token ids from tools/tok.rs, `kld ids`)  -> stdout: line 1 token ids; then per position i (predicting token i+1):
//!   "lse id:logit ..." top-K by logit (natural log units). Single sequence, full causal context, no BOS (as tools/tok.rs).
use llama_cpp_2::{context::params::LlamaContextParams, llama_backend::LlamaBackend, llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, LlamaModel}, token::LlamaToken};
use std::{io::Write, num::NonZeroU32};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap(); let k: usize = a[4].parse().unwrap(); let ngl: u32 = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(0);
    let be = LlamaBackend::init().unwrap();
    let model = LlamaModel::load_from_file(&be, &a[1], &LlamaModelParams::default().with_n_gpu_layers(ngl)).unwrap();
    let mut toks: Vec<LlamaToken> = std::fs::read_to_string(&a[2]).unwrap().split_whitespace().map(|v| LlamaToken(v.parse().unwrap())).collect(); toks.truncate(n + 1);
    let nb: usize = std::env::var("TEACHER_NB").ok().and_then(|v| v.parse().ok()).unwrap_or(512); // nb >= ntok: one pass over all expert weights (CPU, weights > RAM)
    let th = std::thread::available_parallelism().map_or(4, |v| v.get()) as i32;
    let cp = LlamaContextParams::default().with_n_ctx(NonZeroU32::new((n + nb) as u32)).with_n_batch(nb as u32).with_n_ubatch(nb as u32).with_n_threads(th).with_n_threads_batch(th);
    let mut ctx = model.new_context(&be, cp).unwrap();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    writeln!(out, "{}", toks.iter().map(|t| t.0.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
    let (mut nll, mut hit, mut cnt) = (0f64, 0usize, 0usize); let t0 = std::time::Instant::now();
    let mut batch = LlamaBatch::new(nb, 1);
    for c0 in (0..toks.len() - 1).step_by(nb) {
        let c1 = (c0 + nb).min(toks.len() - 1); batch.clear();
        for p in c0..c1 { batch.add(toks[p], p as i32, &[0], true).unwrap(); }
        ctx.decode(&mut batch).unwrap();
        for p in c0..c1 {
            let lg = ctx.get_logits_ith((p - c0) as i32);
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            let mut idx: Vec<usize> = (0..lg.len()).collect(); idx.select_nth_unstable_by(k, |&x, &y| lg[y].partial_cmp(&lg[x]).unwrap());
            let mut top = idx[..k].to_vec(); top.sort_by(|&x, &y| lg[y].partial_cmp(&lg[x]).unwrap());
            let want = toks[p + 1].0 as usize; nll += lse - lg[want] as f64; cnt += 1; if top[0] == want { hit += 1; }
            write!(out, "{lse:.6}").unwrap(); for &j in &top { write!(out, " {j}:{:.5}", lg[j]).unwrap(); } writeln!(out).unwrap();
        }
        eprintln!("pos {c1} {:.1}s", t0.elapsed().as_secs_f64());
    }
    eprintln!("teacher tokens {cnt} nll {:.5} top1 {:.4} ({:.1}s)", nll / cnt as f64, hit as f64 / cnt as f64, t0.elapsed().as_secs_f64());
}
