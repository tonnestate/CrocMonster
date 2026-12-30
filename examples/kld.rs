//! E1-44 KLD gauge: kld model.gguf teacher.txt [chunk=128] [text.txt: check the ids against tools/tok.rs] -> mean KL(teacher || own engine) over the teacher's token ids.
//! teacher.txt from tools/teacher (line 1 token ids, then per position "lse id:logit ..." top-K). KL uses the top-K plus one
//! residual bucket (exact lower bound of the full KL by the log-sum inequality).
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "ids" { let t = tok::Tok::load(&a[2]).encode(&std::fs::read_to_string(&a[3]).unwrap()); let n: usize = a[4].parse().unwrap(); println!("{}", t[..(n + 1).min(t.len())].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")); return; } // kld ids model.gguf text.txt ntok
    let ch: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(128);
    let txt = std::fs::read_to_string(&a[2]).unwrap(); let mut ls = txt.lines();
    let toks: Vec<u32> = ls.next().unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
    let tea: Vec<(f64, Vec<(usize, f64)>)> = ls.map(|l| { let mut it = l.split_whitespace(); let lse: f64 = it.next().unwrap().parse().unwrap();
        (lse, it.map(|p| { let (i, v) = p.split_once(':').unwrap(); (i.parse().unwrap(), v.parse().unwrap()) }).collect()) }).collect();
    assert_eq!(tea.len() + 1, toks.len());
    if let Some(t) = a.get(4) { let mine = tok::Tok::load(&a[1]).encode(&std::fs::read_to_string(t).unwrap()); let n = toks.len(); assert_eq!(&mine[..n], &toks[..], "teacher token ids differ from tools/tok.rs"); eprintln!("token ids match tools/tok.rs ({n})"); }
    let e = engine::Engine::load(&a[1]); let mut st = engine::State::new();
    let (mut kl, mut nll, mut agree, mut cnt) = (0f64, 0f64, 0usize, 0usize); let mut kls = Vec::new(); let t0 = std::time::Instant::now();
    let nmax = std::env::var("KLD_N").ok().and_then(|v| v.parse().ok()).unwrap_or(toks.len() - 1).min(toks.len() - 1); // KLD_N: first N positions only
    for c0 in (0..nmax).step_by(ch) {
        let c1 = (c0 + ch).min(nmax);
        for (i, lg) in e.eval_all(&toks[c0..c1], &mut st).iter().enumerate() {
            let p = c0 + i; let (tl, top) = &tea[p];
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lz = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            let (mut k, mut pr, mut qr) = (0f64, 1f64, 1f64);
            for &(j, v) in top { let lp = v - tl; let lq = lg[j] as f64 - lz; let pp = lp.exp(); k += pp * (lp - lq); pr -= pp; qr -= lq.exp(); }
            if pr > 1e-12 { k += pr * (pr.ln() - qr.max(1e-12).ln()); }
            kl += k; kls.push(k); nll += lz - lg[toks[p + 1] as usize] as f64; cnt += 1;
            let am = lg.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (j, &v)| if v > b.1 { (j, v) } else { b }).0; if am == top[0].0 { agree += 1; }
        }
    }
    if let Ok(pth) = std::env::var("KLD_DUMP") { std::fs::write(pth, kls.iter().map(|v| format!("{v:.6}\n")).collect::<String>()).unwrap(); } // per-position, for paired comparisons
    kls.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("tokens {cnt} kld {:.5} p50 {:.5} p99 {:.4} max {:.3} top1-agree {:.4} nll {:.5} ({:.1}s)", kl / cnt as f64, kls[cnt / 2], kls[cnt * 99 / 100], kls[cnt - 1],
        agree as f64 / cnt as f64, nll / cnt as f64, t0.elapsed().as_secs_f64());
    { let (r, k) = (engine::DT_ROWS.load(std::sync::atomic::Ordering::Relaxed), engine::DT_SKIP.load(std::sync::atomic::Ordering::Relaxed)); if r + k > 0 { println!("down_t rows read {r} skipped {k} ({:.1} % read)", 100.0 * r as f64 / (r + k) as f64); } }
    if std::env::var("ENG_CONTRIB").is_ok() { let g = engine::CONTRIB.lock().unwrap(); let mut tot = [0f64; 5];
        for (il, r) in g.iter().enumerate() { if r[4] > 0.0 { println!("CONTRIB L{il:02} router k4 {:.4} k6 {:.4} | oracle k4 {:.4} k6 {:.4}", r[0] / r[4], r[1] / r[4], r[2] / r[4], r[3] / r[4]); for i in 0..5 { tot[i] += r[i]; } } }
        println!("CONTRIB all router k4 {:.4} k6 {:.4} | oracle k4 {:.4} k6 {:.4}", tot[0] / tot[4], tot[1] / tot[4], tot[2] / tot[4], tot[3] / tot[4]); }
}
