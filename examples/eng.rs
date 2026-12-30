//! E1 CLI: eng model.gguf tok1,tok2,... [lout.f32]   -> top-5 log-probs per position; optional raw l_out rows (40 x 2048 f32 per position)
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    // a[2]: comma-separated ids, or @FILE = text tokenized with the model's tokenizer
    let toks: Vec<u32> = match a[2].strip_prefix('@') { Some(f) => tok::Tok::load(&a[1]).encode(&std::fs::read_to_string(f).unwrap()),
        None => a[2].split(',').map(|s| s.parse().unwrap()).collect() };
    let mut dump = a.get(3).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let e = engine::Engine::load(&a[1]); let mut st = engine::State::new();
    if let Ok(n) = std::env::var("ENG_BENCHX") { for t in n.split(',') { e.bench_x(t); } return; }
    if let Ok(n) = std::env::var("ENG_BENCH") { for t in n.split(',') { e.bench_mm(t, 20); } return; }
    // ENG_PD=P,D (E1-58): alternate one batched prefill of P tokens with D single decode steps (teacher-forced) over the token list,
    // as a server sees request after request; per phase: wall time, expert-cache misses and read time
    if let Ok(pd) = std::env::var("ENG_PD") {
        let v: Vec<usize> = pd.split(',').map(|x| x.parse().unwrap()).collect(); let (p, d) = (v[0], v[1]);
        let stat = |e: &engine::Engine| e.ec.as_ref().map(|c| { let c = c.lock().unwrap(); (c.misses, c.read_s) }).unwrap_or((0, 0.0));
        let cnt = |e: &engine::Engine| e.ec.as_ref().map(|c| { let c = c.lock().unwrap(); (c.talloc, c.mcalls) }).unwrap_or((0, 0));
        let mut at = 0; let mut phase = 0;
        while at + p + d <= toks.len() {
            let (m0, r0) = stat(&e); let c0 = cnt(&e); let t0 = std::time::Instant::now();
            let lg = e.eval(&toks[at..at + p], &mut st, &mut |_, _, _| {});
            let top = (0..lg.len()).max_by(|&i, &j| lg[i].partial_cmp(&lg[j]).unwrap().then(j.cmp(&i))).unwrap();
            let (m1, r1) = stat(&e); let c1 = cnt(&e); println!("phase {phase} prefill {p} {:.2}s misses {} read {:.2}s fresh {} calls {} top1 {top}", t0.elapsed().as_secs_f64(), m1 - m0, r1 - r0, c1.0 - c0.0, c1.1 - c0.1);
            let t0 = std::time::Instant::now(); let mut tops = Vec::new();
            for &tk in &toks[at + p..at + p + d] { let lg = e.step(tk, &mut st, &mut |_, _| {}); tops.push((0..lg.len()).max_by(|&i, &j| lg[i].partial_cmp(&lg[j]).unwrap().then(j.cmp(&i))).unwrap()); }
            let (m2, r2) = stat(&e); println!("phase {phase} decode {d} {:.2}s misses {} read {:.2}s tops {:?}", t0.elapsed().as_secs_f64(), m2 - m1, r2 - r1, tops);
            at += p + d; phase += 1;
        }
        return;
    }
    if std::env::var("ENG_BATCH").is_ok() { // one batched eval(); same dump layout (per position 40 x 2048)
        let t0 = std::time::Instant::now(); let n = toks.len(); let mut buf = vec![0f32; n * 40 * 2048];
        let lg = e.eval(&toks, &mut st, &mut |t, il, x| buf[(t * 40 + il) * 2048..][..2048].copy_from_slice(x));
        if let Some(w) = dump.as_mut() { use std::io::Write; for v in &buf { w.write_all(&v.to_le_bytes()).unwrap(); } }
        let mut idx: Vec<usize> = (0..lg.len()).collect(); idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
        println!("batch {n} tokens top1 {} {:.2}s", idx[0], t0.elapsed().as_secs_f32());
        if let Some(c) = &e.ec { let c = c.lock().unwrap(); println!("ecache hits {} misses {} read {:.2}s prefetched {} in {:.2}s used {} MiB", c.hits, c.misses, c.read_s, c.pf, c.pf_s, c.used >> 20); } return;
    }
    for &tok in &toks {
        let t0 = std::time::Instant::now();
        let lg = e.step(tok, &mut st, &mut |_, x| if let Some(w) = dump.as_mut() { use std::io::Write; for v in x { w.write_all(&v.to_le_bytes()).unwrap(); } });
        let mut idx: Vec<usize> = (0..lg.len()).collect(); idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
        let mx = lg[idx[0]]; let lz = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() as f32 + mx;
        let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.4}", lg[i] - lz)).collect();
        println!("pos {} tok {tok} top5 {} ({:.2}s)", st.pos - 1, top.join(" "), t0.elapsed().as_secs_f32());
        if let (Some(c), true) = (&e.ec, st.pos == toks.len()) { let c = c.lock().unwrap(); println!("ecache hits {} misses {} read {:.2}s prefetched {} in {:.2}s used {} MiB", c.hits, c.misses, c.read_s, c.pf, c.pf_s, c.used >> 20); }
    }
}
