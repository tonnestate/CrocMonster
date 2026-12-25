//! Compare two CROC_TRACE runs (tools/crocpf.rs trace mode) of the same prompt under different schedules.
//! Per layer: max |Δ| and max relative |Δ| of the residual stream l_out-L (raw rows from <trace>.f32),
//! bitwise-equal rows, and how many tokens changed their top-8 expert set (ffn_moe_topk-L).
//! usage: cargo run --release --example numtrace -- A.txt B.txt   (reads A.txt.f32 / B.txt.f32 next to them)
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

type Rows = HashMap<(u32, i64), String>; // (layer, pos) -> extra field

fn load(path: &str) -> (Rows, Rows) {
    let (mut lout, mut topk) = (Rows::new(), Rows::new());
    for line in BufReader::new(std::fs::File::open(path).expect(path)).lines() {
        let line = line.unwrap();
        let f: Vec<&str> = line.split(' ').collect();
        if f.len() < 8 { continue; }
        let pos: i64 = f[5].parse().unwrap_or(-1);
        if pos < 0 { continue; }
        let layer = |p: &str| f[1].strip_prefix(p).and_then(|l| l.parse::<u32>().ok());
        if let Some(l) = layer("l_out-") { lout.insert((l, pos), f[7].to_string()); }
        if let Some(l) = layer("ffn_moe_topk-") { topk.insert((l, pos), f[7].to_string()); }
    }
    (lout, topk)
}

fn row(file: &mut std::fs::File, at: &str, n: usize) -> Vec<f32> {
    let off: u64 = at.trim_start_matches('@').parse().unwrap();
    let mut b = vec![0u8; n * 4];
    file.seek(SeekFrom::Start(off)).unwrap();
    file.read_exact(&mut b).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn set(s: &str) -> Vec<u32> { let mut v: Vec<u32> = s.split(',').filter_map(|x| x.parse().ok()).collect(); v.sort(); v }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(a.len() == 2, "usage: numtrace A.txt B.txt");
    let ((la, ta), (lb, tb)) = (load(&a[0]), load(&a[1]));
    let (mut fa, mut fb) = (std::fs::File::open(format!("{}.f32", a[0])).unwrap(), std::fs::File::open(format!("{}.f32", a[1])).unwrap());
    let layers = la.keys().map(|k| k.0).max().unwrap_or(0);
    println!("layer rows equal max_abs max_rel median_rel argmax_rel_pos topk_rows topk_changed first_changed_pos");
    let mut flip = Vec::new();
    for l in 0..=layers {
        let mut keys: Vec<i64> = la.keys().filter(|k| k.0 == l && lb.contains_key(k)).map(|k| k.1).collect();
        keys.sort();
        let (mut eq, mut mabs, mut mrel, mut rels) = (0, 0f64, 0f64, Vec::new());
        for &p in &keys {
            let (x, y) = (row(&mut fa, &la[&(l, p)], 2048), row(&mut fb, &lb[&(l, p)], 2048));
            if x.iter().zip(&y).all(|(u, v)| u.to_bits() == v.to_bits()) { eq += 1; }
            let nrm = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt().max(1e-30);
            let d = x.iter().zip(&y).map(|(u, v)| (*u as f64 - *v as f64).abs()).fold(0f64, f64::max);
            let d2 = x.iter().zip(&y).map(|(u, v)| (*u as f64 - *v as f64).powi(2)).sum::<f64>().sqrt();
            mabs = mabs.max(d); mrel = mrel.max(d2 / nrm); rels.push(d2 / nrm);
        }
        let amax = keys.get(rels.iter().enumerate().fold(0, |b, (i, r)| if *r > rels[b] { i } else { b })).copied().unwrap_or(-1);
        let mut sr = rels.clone(); sr.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = sr.get(sr.len() / 2).copied().unwrap_or(0.0);
        let mut tk: Vec<i64> = ta.keys().filter(|k| k.0 == l && tb.contains_key(k)).map(|k| k.1).collect();
        tk.sort();
        let changed0: Vec<i64> = tk.iter().copied().filter(|p| set(&ta[&(l, *p)]) != set(&tb[&(l, *p)])).collect();
        // flip effect: mean relative deviation of this layer's l_out for tokens whose expert set changed vs did not
        let (mut fs, mut fn_, mut ns, mut nn) = (0f64, 0, 0f64, 0);
        for (i, p) in keys.iter().enumerate() { if changed0.contains(p) { fs += rels[i]; fn_ += 1 } else { ns += rels[i]; nn += 1 } }
        flip.push((fs / fn_.max(1) as f64, fn_, ns / nn.max(1) as f64));
        let changed: Vec<i64> = tk.iter().copied().filter(|p| set(&ta[&(l, *p)]) != set(&tb[&(l, *p)])).collect();
        let (fm, fc, nm) = flip[flip.len() - 1];
        print!("[flip {fc}: {fm:.3e} vs rest {nm:.3e}] ");
        println!("{l} {} {eq} {mabs:.3e} {mrel:.3e} {med:.3e} {amax} {} {} {}", keys.len(), tk.len(), changed.len(),
                 changed.first().map_or("-".into(), |p| p.to_string()));
    }
}

#[cfg(test)]
mod t { #[test] fn sets() { assert_eq!(super::set("3,1,2"), vec![1, 2, 3]); } }
