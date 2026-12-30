//! E1-22: greedy decode with prompt-lookup drafts verified in one batch (lossless if batch == sequential bitwise).
//!   spec model.gguf prompt.txt [n=128] [K=0]      K=0: plain greedy; prints token ids, s/token, steps
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
fn am(l: &[f32]) -> u32 { (0..l.len()).fold(0, |b, j| if l[j] > l[b] { j } else { b }) as u32 }
fn draft(h: &[u32], k: usize) -> Vec<u32> {
    let i = h.len();
    for n in [3usize, 2] { if i > n { let key = &h[i - n..]; if let Some(p) = (0..i - n).rev().find(|&p| &h[p..p + n] == key) { return h[p + n..(p + n + k).min(i)].to_vec(); } } }
    vec![]
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(128); let k: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(0);
    let t = tok::Tok::load(&a[1]); let e = engine::Engine::load(&a[1]); let eos = t.id("<|im_end|>");
    let mut hist = t.encode(&std::fs::read_to_string(&a[2]).unwrap()); let np = hist.len();
    let mut st = engine::State::new(); let mut lg = e.eval(&hist, &mut st, &mut |_, _, _| {});
    let mut snap = engine::Snap::of(&st); let mut tm = [0f64; 3]; let mut nn = [0usize; 3]; let mut tv = vec![(0f64, 0usize); 8]; let (mut steps, mut acc_n, mut redo) = (0usize, 0usize, 0usize); let t0 = std::time::Instant::now();
    while hist.len() - np < n {
        let x = am(&lg); hist.push(x); steps += 1; if Some(x) == eos { break; }
        let d = if k > 0 { draft(&hist, k) } else { vec![] };
        if d.is_empty() { let q = std::time::Instant::now(); lg = e.step(x, &mut st, &mut |_, _| {}); tm[0] += q.elapsed().as_secs_f64(); nn[0] += 1; continue; }
        let q = std::time::Instant::now();
        snap.save(&st); let mut b = vec![x]; b.extend(&d);
        let ls = e.eval_all(&b, &mut st);
        let dv = q.elapsed().as_secs_f64(); tm[1] += dv; nn[1] += 1; tv[b.len()].0 += dv; tv[b.len()].1 += 1;
        let j = (0..d.len()).take_while(|&i| am(&ls[i]) == d[i]).count();
        hist.extend(&d[..j]); acc_n += j;
        if j == d.len() { lg = ls[j].clone(); } else { let q = std::time::Instant::now(); snap.restore(&mut st); redo += 1; lg = e.eval(&b[..j + 1], &mut st, &mut |_, _, _| {}); tm[2] += q.elapsed().as_secs_f64(); nn[2] += 1; }
    }
    let g = hist.len() - np; let dt = t0.elapsed().as_secs_f64();
    println!("TOKS {}", hist[np..].iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("COST plain {:.3}x{} verify {:.3}x{} redo {:.3}x{}; verify by batch size: {}", tm[0] / nn[0].max(1) as f64, nn[0], tm[1] / nn[1].max(1) as f64, nn[1], tm[2] / nn[2].max(1) as f64, nn[2], tv.iter().enumerate().filter(|x| x.1.1 > 0).map(|(i, x)| format!("{i}:{:.3}x{}", x.0 / x.1 as f64, x.1)).collect::<Vec<_>>().join(" "));
    println!("spec K={k}: {g} tokens in {dt:.1}s = {:.3} s/tok, steps {steps}, accepted {acc_n}, redo {redo}", dt / g as f64);
}
