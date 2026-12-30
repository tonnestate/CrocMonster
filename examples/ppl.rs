//! Quality gauge (owner 2026-12-26: "auch auf Intelligenz trimmen"): ppl model.gguf text.txt [ntok=512] [chunk=128]
//! -> mean NLL/token, perplexity, top-1 accuracy of the own engine over the first ntok tokens (state carried across chunks).
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(512); let ch: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(128);
    let mut toks = tok::Tok::load(&a[1]).encode(&std::fs::read_to_string(&a[2]).unwrap()); toks.truncate(n + 1);
    let e = engine::Engine::load(&a[1]); let mut st = engine::State::new();
    let (mut nll, mut cnt, mut hit) = (0f64, 0usize, 0usize); let t0 = std::time::Instant::now();
    for c0 in (0..toks.len() - 1).step_by(ch) {
        let c1 = (c0 + ch).min(toks.len() - 1);
        for (i, lg) in e.eval_all(&toks[c0..c1], &mut st).iter().enumerate() {
            let want = toks[c0 + i + 1] as usize;
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lz = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            nll += lz - lg[want] as f64; cnt += 1;
            if lg.iter().enumerate().all(|(j, &v)| v < lg[want] || (v == lg[want] && j >= want)) { hit += 1; }
        }
    }
    { let g = engine::MASS.lock().unwrap(); println!("router mass top4 {:.3} top8 {:.3} top16 {:.3}", g.0 / g.3 as f64, g.1 / g.3 as f64, g.2 / g.3 as f64); }
    println!("tokens {cnt} nll {:.5} ppl {:.4} top1 {:.4} meank {:.2} ({:.1}s)", nll / cnt as f64, (nll / cnt as f64).exp(), hit as f64 / cnt as f64, engine::KSUM.load(std::sync::atomic::Ordering::Relaxed) as f64 / engine::KCNT.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64, t0.elapsed().as_secs_f64());
}
