//! Q9-5: expert routing statistics from llama-imatrix GGUF files (per-expert counts of ffn_*_exps).
//!   q95 a.imatrix.gguf b.imatrix.gguf ...      routing statistics
//!   q95 scan model.gguf                        exact block scan of the routed experts
//!   q95 neurons model.gguf ggml-common.h L    Q9-4a: gate-row Gram spectrum and cross-expert nearest-neighbour cosine
//! Prints per corpus: coverage of (layer, expert) pairs, top-8 routing mass per layer; then the union
//! coverage and the mean Jensen–Shannon divergence of per-layer routing distributions for every pair.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

#[path = "../runtime/src/gguf.rs"]
mod gguf;
use gguf::*;

/// layer -> 256 routing counts, taken from blk.L.ffn_down_exps.counts (the same ids feed gate/up).
fn counts(path: &str) -> BTreeMap<usize, Vec<f64>> {
    let (mut r, infos, base) = infos(path);
    let mut out = BTreeMap::new();
    for (name, dims, ty, off) in infos {
        let Some(rest) = name.strip_prefix("blk.") else { continue };
        let Some((l, t)) = rest.split_once('.') else { continue };
        if t != "ffn_down_exps.weight.counts" && t != "ffn_down_exps.counts" { continue }
        assert_eq!(ty, 0, "counts must be f32");
        let n: u64 = dims.iter().product();
        r.0.seek(SeekFrom::Start(base + off)).unwrap();
        let v: Vec<f64> = (0..n).map(|_| f32::from_le_bytes(r.b()) as f64).collect();
        out.insert(l.parse().unwrap(), v);
    }
    out
}

fn h(x: &[u8]) -> u64 { u64::from_le_bytes(blake3::hash(x).as_bytes()[..8].try_into().unwrap()) }
fn dups(mut v: Vec<u64>) -> usize { let n = v.len(); v.sort_unstable(); v.dedup(); n - v.len() }

/// Exact scan of the routed-expert tensors (IQ3_XXS 18, IQ2_S 22, IQ4_XS 23): zero-scale blocks, duplicate
/// 256-weight blocks (whole block, and codes without the f16 scale d = proportional blocks), duplicate 32-weight
/// sub-block codes inside one layer, and the entropy of d. Hashes are 64-bit (collision chance < 1e-3 at 1.2e8 blocks).
fn scan(path: &str) {
    let (mut r, infos, base) = infos(path);
    // (type, block bytes, sub-block code ranges within a block: (start, len) pairs per 32 weights)
    let fmt = |ty: u32| -> Option<(usize, Vec<Vec<(usize, usize)>>)> {
        match ty {
            // iq3_xxs: d(2) qs[64] grid idx, then 8 x u32 (low 28 bits signs, top 4 bits scale)
            18 => Some((98, (0..8).map(|i| vec![(2 + 8 * i, 8), (66 + 4 * i, 3)]).collect())),
            // iq2_s: d(2) qs[32] grid low, signs[32], qh[8], scales[8]
            22 => Some((82, (0..8).map(|i| vec![(2 + 4 * i, 4), (34 + 4 * i, 4), (66 + i, 1)]).collect())),
            // iq4_xs: d(2) scales_h(2) scales_l[4] qs[128]
            23 => Some((136, (0..8).map(|i| vec![(8 + 16 * i, 16)]).collect())),
            _ => None,
        }
    };
    let (mut full, mut code) = (Vec::new(), Vec::new());
    let mut dh = vec![0u64; 65536];
    let (mut zero, mut sub_dup, mut sub_n) = (0usize, 0usize, 0usize);
    let mut per_ty: BTreeMap<u32, usize> = BTreeMap::new();
    let mut layer: BTreeMap<String, Vec<&Info>> = BTreeMap::new();
    for i in &infos {
        if i.0.contains("_exps.weight") { layer.entry(i.0.split('.').nth(1).unwrap().to_string()).or_default().push(i); }
        else if i.0 == "token_embd.weight" || i.0 == "output.weight" { println!("TENSOR\t{}\t{:?}\ttype={}", i.0, i.1, i.2); }
    }
    let mut skipped = BTreeMap::new();
    // neuron rows: (expert, row) -> hashes of gate and up rows, full bytes and codes without the f16 scales
    let (mut nfull_dup, mut ncode_dup, mut nin_exp, mut nn) = (0usize, 0usize, 0usize, 0usize);
    for (l, ts) in &layer {
        let mut subs = Vec::new();
        let mut rows: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
        for (name, dims, ty, off) in ts.iter().copied() {
            let Some((bs, sr)) = fmt(*ty) else { *skipped.entry(*ty).or_insert(0usize) += 1; continue };
            let n = dims.iter().product::<u64>() as usize / 256;
            let mut buf = vec![0u8; n * bs];
            r.0.seek(SeekFrom::Start(base + off)).unwrap();
            r.0.read_exact(&mut buf).expect(name);
            *per_ty.entry(*ty).or_default() += n;
            let kind = if name.contains("ffn_gate_exps") { "g" } else if name.contains("ffn_up_exps") { "u" } else { "" };
            if !kind.is_empty() {
                let rb = dims[0] as usize / 256 * bs;
                let v = rows.entry(kind).or_default();
                for r in buf.chunks_exact(rb) {
                    let code: Vec<u8> = r.chunks_exact(bs).flat_map(|b| b[2..].iter().copied()).collect();
                    v.push((h(r), h(&code)));
                }
            }
            for b in buf.chunks_exact(bs) {
                let d = u16::from_le_bytes([b[0], b[1]]);
                if d & 0x7fff == 0 { zero += 1; }
                dh[d as usize] += 1;
                full.push(h(b));
                code.push(h(&b[2..]) ^ *ty as u64);
                for rs in &sr {
                    let mut k = Vec::with_capacity(20);
                    for &(s, len) in rs { k.extend_from_slice(&b[s..s + len]); }
                    if *ty == 18 { k.push(b[rs[1].0 + 3] & 0x0f); } // 28 sign bits, drop the 4-bit scale
                    subs.push(h(&k) ^ *ty as u64);
                }
            }
        }
        if let (Some(g), Some(u)) = (rows.get("g"), rows.get("u")) {
            let per = ts.iter().find(|i| i.0.contains("ffn_gate_exps")).unwrap().1[1] as usize;
            let mut full: Vec<(u64, u64, usize)> = g.iter().zip(u).enumerate().map(|(i, (a, b))| (a.0, b.0, i / per)).collect();
            let mut code: Vec<(u64, u64)> = g.iter().zip(u).map(|(a, b)| (a.1, b.1)).collect();
            nn += full.len();
            full.sort_unstable();
            for w in full.windows(2) { if w[0].0 == w[1].0 && w[0].1 == w[1].1 { nfull_dup += 1; if w[0].2 == w[1].2 { nin_exp += 1; } } }
            let c = code.len(); code.sort_unstable(); code.dedup(); ncode_dup += c - code.len();
        }
        sub_n += subs.len();
        sub_dup += dups(subs);
        eprintln!("layer {l} done");
    }
    let nb = full.len();
    let tot: u64 = dh.iter().sum();
    let ent: f64 = dh.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / tot as f64; -p * p.log2() }).sum();
    println!("BLOCKS\t{nb}\tper_type={per_ty:?}\tskipped_tensors_by_type={skipped:?}");
    println!("ZERO_SCALE\t{zero}");
    println!("DUP_FULL\t{}", dups(full));
    println!("DUP_CODE\t{}", dups(code));
    println!("SUB32_DUP_IN_LAYER\t{sub_dup} of {sub_n}");
    println!("NEURON_GU_DUP_FULL\t{nfull_dup} of {nn}\tsame_expert={nin_exp}");
    println!("NEURON_GU_DUP_CODE\t{ncode_dup} of {nn}");
    println!("D_ENTROPY\t{ent:.2} bits of 16\tdistinct={}", dh.iter().filter(|&&c| c > 0).count());
}

/// ggml lookup tables, parsed at run time from a local ggml-common.h (MIT): name -> values.
fn tables(path: &str) -> BTreeMap<String, Vec<i64>> {
    let src = std::fs::read_to_string(path).expect("ggml-common.h");
    let mut out = BTreeMap::new();
    for part in src.split("\nGGML_TABLE_BEGIN(").skip(1) {
        let name = part.split(',').nth(1).unwrap().trim().to_string();
        if !["iq2s_grid", "iq3xxs_grid", "ksigns_iq2xs", "kvalues_iq4nl"].contains(&name.as_str()) { continue }
        let size: usize = part[..part.find(')').unwrap()].split(',').nth(2).unwrap().trim().parse().unwrap();
        let body = &part[part.find('\n').unwrap()..part.find("GGML_TABLE_END").unwrap()];
        let v: Vec<i64> = body.split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty()).map(|t| {
            let t = t.trim_end_matches(|c: char| c == 'u' || c == 'U' || c == 'l' || c == 'L');
            if let Some(h) = t.strip_prefix("0x").or(t.strip_prefix("0X")) { u64::from_str_radix(h, 16).unwrap() as i64 } else { t.parse().unwrap() }
        }).collect();
        assert_eq!(v.len(), size, "table {name}");
        out.insert(name, v);
    }
    out
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

/// Exact dequantization of one 256-weight block (ggml dequantize_row_* for types 18, 22, 23).
fn deq(ty: u32, b: &[u8], t: &BTreeMap<String, Vec<i64>>, y: &mut [f32]) {
    let d = f16(u16::from_le_bytes([b[0], b[1]]));
    let km = |j: usize| 1u8 << j;
    match ty {
        22 => {
            let (qs, signs, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            let g = &t["iq2s_grid"];
            for ib in 0..8 {
                let db = [d * (0.5 + (sc[ib] & 15) as f32) * 0.25, d * (0.5 + (sc[ib] >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300);
                    let grid = (g[idx] as u64).to_le_bytes();
                    for j in 0..8 {
                        let s = if signs[4 * ib + l] & km(j) != 0 { -1.0 } else { 1.0 };
                        y[32 * ib + 8 * l + j] = db[l / 2] * grid[j] as f32 * s;
                    }
                }
            }
        }
        18 => {
            let (g, ks) = (&t["iq3xxs_grid"], &t["ksigns_iq2xs"]);
            for ib in 0..8 {
                let aux = u32::from_le_bytes(b[66 + 4 * ib..70 + 4 * ib].try_into().unwrap());
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = ks[((aux >> (7 * l)) & 127) as usize] as u8;
                    let g1 = (g[b[2 + 8 * ib + 2 * l] as usize] as u32).to_le_bytes();
                    let g2 = (g[b[2 + 8 * ib + 2 * l + 1] as usize] as u32).to_le_bytes();
                    for j in 0..4 {
                        let o = 32 * ib + 8 * l;
                        y[o + j] = db * g1[j] as f32 * if signs & km(j) != 0 { -1.0 } else { 1.0 };
                        y[o + j + 4] = db * g2[j] as f32 * if signs & km(j + 4) != 0 { -1.0 } else { 1.0 };
                    }
                }
            }
        }
        23 => {
            let kv = &t["kvalues_iq4nl"];
            let sh = u16::from_le_bytes([b[2], b[3]]);
            for ib in 0..8 {
                let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    let q = b[8 + 16 * ib + j];
                    y[32 * ib + j] = dl * kv[(q & 15) as usize] as f32;
                    y[32 * ib + j + 16] = dl * kv[(q >> 4) as usize] as f32;
                }
            }
        }
        _ => panic!("type {ty} not supported"),
    }
}

/// Eigenvalues of a symmetric n×n matrix (row-major, destroyed): Householder tridiagonalization + implicit QL.
fn eig(a: &mut [f64], n: usize) -> Vec<f64> {
    let (mut d, mut e) = (vec![0.0; n], vec![0.0; n]);
    for i in (1..n).rev() {
        let l = i - 1;
        let scale: f64 = (0..=l).map(|k| a[i * n + k].abs()).sum();
        if l == 0 || scale == 0.0 { e[i] = a[i * n + l]; d[i] = 0.0; continue }
        let mut hh = 0.0;
        for k in 0..=l { a[i * n + k] /= scale; hh += a[i * n + k] * a[i * n + k]; }
        let f = a[i * n + l];
        let g = if f >= 0.0 { -hh.sqrt() } else { hh.sqrt() };
        e[i] = scale * g;
        hh -= f * g;
        a[i * n + l] = f - g;
        let mut ff = 0.0;
        for j in 0..=l {
            let mut gg = 0.0;
            for k in 0..=j { gg += a[j * n + k] * a[i * n + k]; }
            for k in j + 1..=l { gg += a[k * n + j] * a[i * n + k]; }
            e[j] = gg / hh;
            ff += e[j] * a[i * n + j];
        }
        let hk = ff / (hh + hh);
        for j in 0..=l {
            let f = a[i * n + j];
            let g = e[j] - hk * f;
            e[j] = g;
            for k in 0..=j { a[j * n + k] -= f * e[k] + g * a[i * n + k]; }
        }
        d[i] = hh;
    }
    for i in 0..n { d[i] = a[i * n + i]; }
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n { let dd = d[m].abs() + d[m + 1].abs(); if e[m].abs() <= f64::EPSILON * dd { break } m += 1; }
            if m == l { break }
            iter += 1;
            assert!(iter < 60, "eig: no convergence");
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r.abs() } else { -r.abs() });
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut early = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 { d[i + 1] -= p; e[m] = 0.0; early = true; break }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if early { continue }
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    d
}

/// Q9-4a: gate rows of one layer (all experts): nearest-neighbour cosine across experts and the Gram spectrum.
fn neurons(path: &str, hdr: &str, layer: usize) {
    let t = tables(hdr);
    let (mut r, infos, base) = infos(path);
    let name = format!("blk.{layer}.ffn_gate_exps.weight");
    let (_, dims, ty, off) = infos.iter().find(|i| i.0 == name).expect("tensor");
    let (din, nrow) = (dims[0] as usize, (dims[1] * dims[2]) as usize);
    let per_exp = dims[1] as usize;
    let bs = match ty { 18 => 98, 22 => 82, 23 => 136, _ => panic!("type {ty}") };
    let mut buf = vec![0u8; nrow * din / 256 * bs];
    r.0.seek(SeekFrom::Start(base + off)).unwrap();
    r.0.read_exact(&mut buf).unwrap();
    let mut w = vec![0f32; nrow * din];
    for (bi, b) in buf.chunks_exact(bs).enumerate() { deq(*ty, b, &t, &mut w[bi * 256..bi * 256 + 256]); }
    drop(buf);
    println!("ROW0_HEAD\t{:?}", &w[..8]);
    println!("LAYER\t{layer}\ttype={ty}\tdin={din}\trows={nrow}\tper_expert={per_exp}");
    // Gram over all rows (streamed accumulation, PNP Thm 5.12b), lower triangle in f64
    let mut g = vec![0f64; din * din];
    let nt = 4;
    let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nt).map(|k| { let w = &w; sc.spawn(move || {
            let mut gl = vec![0f64; din * din];
            let mut row = vec![0f64; din];
            for ri in (k..nrow).step_by(nt) {
                for (x, &v) in row.iter_mut().zip(&w[ri * din..ri * din + din]) { *x = v as f64; }
                for i in 0..din { let a = row[i]; let gi = &mut gl[i * din..i * din + i + 1]; for (j, gj) in gi.iter_mut().enumerate() { *gj += a * row[j]; } }
            }
            gl
        })}).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for p in parts { for (a, b) in g.iter_mut().zip(p) { *a += b; } }
    for i in 0..din { for j in 0..i { g[j * din + i] = g[i * din + j]; } }
    let mut ev = eig(&mut g, din);
    ev.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let tr: f64 = ev.iter().sum();
    let rq = |q: f64| { let mut c = 0.0; ev.iter().position(|&x| { c += x; c >= q * tr }).unwrap() + 1 };
    println!("GRAM\ttrace={tr:.4e}\tr50={}\tr90={}\tr99={}\tlambda_max/mean={:.2}\tmin_eig={:.3e}", rq(0.5), rq(0.9), rq(0.99), ev[0] / (tr / din as f64), ev[din - 1]);
    // nearest-neighbour cosine of 2000 query rows against rows of other experts
    for ri in 0..nrow { let v = &mut w[ri * din..ri * din + din]; let nn = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-30); v.iter_mut().for_each(|x| *x /= nn); }
    let mut s = 7u64;
    let qs: Vec<usize> = (0..2000).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) as usize) % nrow }).collect();
    let mut best: Vec<f32> = std::thread::scope(|sc| {
        let hs: Vec<_> = qs.chunks(qs.len().div_ceil(nt)).map(|qc| { let w = &w; sc.spawn(move || qc.iter().map(|&q| {
            let qv = &w[q * din..q * din + din];
            let mut b = -1f32;
            for ri in 0..nrow {
                if ri / per_exp == q / per_exp { continue }
                let c: f32 = qv.chunks_exact(8).zip(w[ri * din..ri * din + din].chunks_exact(8)).map(|(a, b)| { let mut s = 0f32; for k in 0..8 { s += a[k] * b[k]; } s }).sum();
                b = b.max(c);
            }
            b
        }).collect::<Vec<f32>>())}).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    best.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| best[((best.len() - 1) as f64 * p) as usize];
    println!("NN_COS\tn={}\tmedian={:.3}\tp95={:.3}\tmax={:.3}\tmin={:.3}", best.len(), pct(0.5), pct(0.95), best[best.len() - 1], best[0]);
}

/// Neurons whose gate row (or up row) has f16 scale 0 in every block: silu(0)·u = 0 and g·0 = 0, so they contribute exactly 0.
fn dead(path: &str) {
    let (mut r, infos, base) = infos(path);
    let mut tot = (0usize, 0usize, 0usize);
    for (name, dims, ty, off) in infos.iter().filter(|i| i.0.contains("ffn_gate_exps") || i.0.contains("ffn_up_exps")) {
        let bs = match ty { 18 => 98, 22 => 82, 23 => 136, _ => continue };
        let (rb, per, ne) = (dims[0] as usize / 256, dims[1] as usize, dims[2] as usize);
        let mut buf = vec![0u8; rb * per * ne * bs];
        r.0.seek(SeekFrom::Start(base + off)).unwrap();
        r.0.read_exact(&mut buf).unwrap();
        let zero: Vec<bool> = buf.chunks_exact(rb * bs).map(|row| row.chunks_exact(bs).all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7fff == 0)).collect();
        let per_exp: Vec<usize> = zero.chunks_exact(per).map(|e| e.iter().filter(|&&z| z).count()).collect();
        let n: usize = per_exp.iter().sum();
        let full = per_exp.iter().filter(|&&c| c == per).count();
        let some = per_exp.iter().filter(|&&c| c > 0).count();
        tot = (tot.0 + n, tot.1 + full, tot.2 + some);
        let mut hist: Vec<usize> = per_exp.iter().copied().filter(|&c| c > 0).collect();
        hist.sort_unstable();
        println!("{name}\tzero_rows={n}\texperts_all_zero={full}\texperts_with_zero_rows={some}\tper_expert_counts(min/med/max)={:?}",
            hist.first().map(|&a| (a, hist[hist.len() / 2], hist[hist.len() - 1])));
    }
    println!("TOTAL\tzero_rows={}\texperts_all_zero={}\texperts_with_zero_rows={}", tot.0, tot.1, tot.2);
}

fn deq_q6k(b: &[u8], y: &mut [f32]) {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = f16(u16::from_le_bytes([b[208], b[209]]));
    for half in 0..2 {
        let (ql, qh, sc, y) = (&ql[64 * half..], &qh[32 * half..], &sc[8 * half..], &mut y[128 * half..]);
        for l in 0..32 {
            let is = l / 16;
            let q = [(ql[l] & 15) | ((qh[l] & 3) << 4), (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4), (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4), (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)];
            for k in 0..4 { y[l + 32 * k] = d * (sc[is + 2 * k] as i8) as f32 * (q[k] as i32 - 32) as f32; }
        }
    }
}

/// Q9-6: certified argmax screening of the Q6_K output head (q4 §6 bound) on real final hidden states (llama-embedding array output).
fn head(path: &str, hfile: &str) {
    let txt = std::fs::read_to_string(hfile).unwrap();
    let hs: Vec<Vec<f32>> = txt.split(']').filter_map(|r| { let r = r.trim_start_matches(|c: char| c == '[' || c == ',' || c.is_whitespace()); if r.is_empty() { None } else { Some(r.split(',').map(|x| x.trim().parse::<f32>().unwrap()).collect()) } }).collect();
    let tn = hs.len();
    let din = hs[0].len();
    assert!(hs.iter().all(|h| h.len() == din));
    let hn: Vec<f32> = hs.iter().map(|h| h.iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
    let (mut r, infos, base) = infos(path);
    let (_, dims, ty, off) = infos.iter().find(|i| i.0 == "output.weight").unwrap();
    assert_eq!(*ty, 14);
    let nv = dims[1] as usize;
    let rb = din / 256 * 210;
    let mut buf = vec![0u8; nv * rb];
    r.0.seek(SeekFrom::Start(base + off)).unwrap();
    r.0.read_exact(&mut buf).unwrap();
    println!("HEAD\tvocab={nv}\tdin={din}\ttokens={tn}");
    // per (row, token): exact logit, int8-row screen, int4/32 screen; per row: error norms
    let nt = 4;
    let chunk = nv.div_ceil(nt);
    let parts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
        let hs = &hs; let buf = &buf;
        let hds: Vec<_> = (0..nt).map(|k| sc.spawn(move || {
            let (lo, hi) = (k * chunk, ((k + 1) * chunk).min(nv));
            let m = hi - lo;
            let (mut ex, mut a8, mut a4) = (vec![0f32; m * tn], vec![0f32; m * tn], vec![0f32; m * tn]);
            let (mut r8, mut r4) = (vec![0f32; m], vec![0f32; m]);
            let (mut w, mut w8, mut w4) = (vec![0f32; din], vec![0f32; din], vec![0f32; din]);
            for v in lo..hi {
                for (bi, b) in buf[v * rb..(v + 1) * rb].chunks_exact(210).enumerate() { deq_q6k(b, &mut w[bi * 256..bi * 256 + 256]); }
                let mx = w.iter().fold(0f32, |a, x| a.max(x.abs()));
                let s8 = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                for (o, x) in w8.iter_mut().zip(&w) { *o = s8 * (x / s8).round(); }
                for (g, o) in w.chunks(32).zip(w4.chunks_mut(32)) {
                    let mx = g.iter().fold(0f32, |a, x| a.max(x.abs()));
                    let s = f16(f32_to_f16(if mx > 0.0 { mx / 7.0 } else { 1.0 }));
                    for (o, x) in o.iter_mut().zip(g) { *o = s * (x / s).round().clamp(-7.0, 7.0); }
                }
                let i = v - lo;
                r8[i] = w.iter().zip(&w8).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                r4[i] = w.iter().zip(&w4).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                for (t, h) in hs.iter().enumerate() {
                    let dot = |a: &[f32]| a.chunks_exact(8).zip(h.chunks_exact(8)).map(|(x, y)| { let mut s = 0f32; for j in 0..8 { s += x[j] * y[j]; } s }).sum::<f32>();
                    ex[i * tn + t] = dot(&w); a8[i * tn + t] = dot(&w8); a4[i * tn + t] = dot(&w4);
                }
            }
            (ex, a8, a4, r8, r4)
        })).collect();
        hds.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let at = |sel: usize, v: usize, t: usize| { let (k, i) = (v / chunk, v % chunk); let p = &parts[k]; [&p.0, &p.1, &p.2][sel][i * tn + t] };
    let err = |sel: usize, v: usize| { let (k, i) = (v / chunk, v % chunk); if sel == 1 { parts[k].3[i] } else { parts[k].4[i] } };
    for (sel, label) in [(1usize, "int8_row"), (2, "int4_g32")] {
        let mut cands = Vec::with_capacity(tn);
        let mut kept = 0;
        for t in 0..tn {
            let am = (0..nv).max_by(|&a, &b| at(0, a, t).partial_cmp(&at(0, b, t)).unwrap()).unwrap();
            let maxl = (0..nv).map(|v| at(sel, v, t) - err(sel, v) * hn[t]).fold(f32::MIN, f32::max);
            let c: Vec<usize> = (0..nv).filter(|&v| at(sel, v, t) + err(sel, v) * hn[t] >= maxl).collect();
            if c.contains(&am) { kept += 1; }
            cands.push(c.len());
        }
        cands.sort_unstable();
        println!("{label}\tcandidates median={} p90={} max={}\targmax_kept={kept}/{tn}", cands[tn / 2], cands[tn * 9 / 10], cands[tn - 1]);
    }
}

fn f32_to_f16(x: f32) -> u16 {
    // round-to-nearest for normal positive values (scales only)
    let b = x.to_bits();
    let e = ((b >> 23) & 255) as i32 - 127 + 15;
    if e <= 0 { return 0 }
    if e >= 31 { return 0x7c00 }
    let m = (b & 0x7fffff) + 0x1000;
    let (e, m) = if m & 0x800000 != 0 { (e + 1, 0) } else { (e, m >> 13) };
    ((e as u32) << 10 | m) as u16
}

fn js(p: &[f64], q: &[f64]) -> f64 {
    let (sp, sq): (f64, f64) = (p.iter().sum(), q.iter().sum());
    let kl = |a: &[f64], sa: f64, m: &[f64]| a.iter().zip(m).map(|(x, y)| { let x = x / sa; if x > 0.0 { x * (x / y).log2() } else { 0.0 } }).sum::<f64>();
    let m: Vec<f64> = p.iter().zip(q).map(|(x, y)| 0.5 * (x / sp + y / sq)).collect();
    0.5 * kl(p, sp, &m) + 0.5 * kl(q, sq, &m)
}

/// Q9-9b: exact router recomputation (control) and pre-gate prediction of layer l+1 / l+2 from l_out of layer l.
/// dump: moetrace MOETRACE_DUMP records (u32 corpus, pos, layer, kind; 2048 f32); trace: moetrace TSV.
fn pregate(path: &str, dump: &str, trace: &str) {
    let (mut r, infos, base) = infos(path);
    let mut f32t = |name: &str| -> Vec<f32> {
        let (_, dims, ty, off) = infos.iter().find(|i| i.0 == name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(*ty, 0, "{name} not F32");
        let n: u64 = dims.iter().product();
        let mut b = vec![0u8; n as usize * 4];
        r.0.seek(SeekFrom::Start(base + off)).unwrap();
        r.0.read_exact(&mut b).unwrap();
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let nl = 40usize; let d = 2048usize; let ne = 256usize;
    let w: Vec<Vec<f32>> = (0..nl).map(|l| f32t(&format!("blk.{l}.ffn_gate_inp.weight"))).collect(); // e*d + i
    let g: Vec<Vec<f32>> = (0..nl).map(|l| f32t(&format!("blk.{l}.post_attention_norm.weight"))).collect();
    let mut truth: BTreeMap<(u32, u32, u32), Vec<u32>> = BTreeMap::new();
    for line in std::fs::read_to_string(trace).unwrap().lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f[1] != "G" { continue; }
        truth.insert((f[0].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()), f[4..12].iter().map(|x| x.parse().unwrap()).collect());
    }
    let raw = std::fs::read(dump).unwrap();
    let rec = 16 + d * 4;
    assert_eq!(raw.len() % rec, 0);
    let mut lout: BTreeMap<(u32, u32, u32), Vec<f32>> = BTreeMap::new();
    let mut apn: BTreeMap<(u32, u32, u32), Vec<f32>> = BTreeMap::new();
    for c in raw.chunks_exact(rec) {
        let u = |i: usize| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap());
        let v: Vec<f32> = c[16..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let k = (u(0), u(1), u(2));
        if u(3) == 0 { lout.insert(k, v); } else { apn.insert(k, v); }
    }
    let rank = |l: usize, x: &[f32], gl: Option<&[f32]>| -> Vec<u32> {
        let mut s: Vec<(f32, u32)> = (0..ne).map(|e| {
            let we = &w[l][e * d..(e + 1) * d];
            let mut a = 0f64;
            for i in 0..d { a += we[i] as f64 * x[i] as f64 * gl.map_or(1.0, |g| g[i] as f64); }
            (a as f32, e as u32)
        }).collect();
        s.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        s.into_iter().map(|x| x.1).collect()
    };
    let rec_k = |p: &[u32], t: &[u32], k: usize| p.iter().take(k).filter(|e| t.contains(e)).count() as f64 / 8.0;
    let (mut c0, mut n0) = (0usize, 0usize);
    let mut acc = [[0f64; 3]; 3]; let mut n1 = [0f64; 3]; // rows: pregate l+1, pregate l+1 ∪ PREV, pregate l+2
    for (k, x) in &apn {
        if let Some(t) = truth.get(k) {
            let p = rank(k.2 as usize, x, None);
            let mut a: Vec<u32> = p[..8].to_vec(); a.sort(); let mut b = t.clone(); b.sort();
            n0 += 1; if a == b { c0 += 1; }
        }
    }
    // optional: write causal predictions (observed at layer l, for layer l+ahead) for the cache simulator: c pos l_obs l_target top32
    let mut out = std::env::var("PREGATE_OUT").ok().map(|f| std::io::BufWriter::new(std::fs::File::create(f).unwrap()));
    for (&(c, pos, l), x) in &lout {
        for (row, ahead) in [(0usize, 1u32), (2, 2)] {
            let l2 = l + ahead;
            if l2 as usize >= nl { continue; }
            let p = rank(l2 as usize, x, Some(&g[l2 as usize]));
            if let Some(o) = out.as_mut() {
                use std::io::Write;
                writeln!(o, "{c}\t{pos}\t{l}\t{l2}\t{}", p[..32].iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\t")).unwrap();
            }
            let Some(t) = truth.get(&(c, pos, l2)) else { continue };
            for (j, kk) in [8usize, 16, 32].iter().enumerate() { acc[row][j] += rec_k(&p, t, *kk); }
            n1[row] += 1.0;
            if ahead == 1 {
                if let Some(prev) = truth.get(&(c, pos.wrapping_sub(1), l2)) {
                    let mut u: Vec<u32> = p[..8].to_vec(); for e in prev { if !u.contains(e) { u.push(*e); } }
                    for e in &p[8..] { if !u.contains(e) { u.push(*e); } }
                    for (j, kk) in [8usize, 16, 32].iter().enumerate() { acc[1][j] += rec_k(&u, t, *kk); }
                    n1[1] += 1.0;
                }
            }
        }
    }
    println!("G0 control: exact top-8 match {c0}/{n0} = {:.4}", c0 as f64 / n0.max(1) as f64);
    for (row, name) in ["pregate l+1", "pregate l+1 top8 ∪ PREV", "pregate l+2"].iter().enumerate() {
        println!("{name}\tn={}\trecall@8={:.3}\t@16={:.3}\t@32={:.3}", n1[row], acc[row][0] / n1[row], acc[row][1] / n1[row], acc[row][2] / n1[row]);
    }
}

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if files.first().map(String::as_str) == Some("scan") { return scan(&files[1]); }
    if files.first().map(String::as_str) == Some("dead") { return dead(&files[1]); }
    if files.first().map(String::as_str) == Some("pregate") { return pregate(&files[1], &files[2], &files[3]); }
    if files.first().map(String::as_str) == Some("head") { return head(&files[1], &files[2]); }
    if files.first().map(String::as_str) == Some("bytes") {
        // per-token read bytes: tensor size = distance to the next tensor offset (includes alignment padding ≤ 32 B)
        let (_, mut infos, base) = infos(&files[1]);
        let flen = std::fs::metadata(&files[1]).unwrap().len() - base;
        let k: f64 = files.get(2).map_or(8.0, |x| x.parse().unwrap());
        infos.sort_by_key(|i| i.3);
        let mut cat: BTreeMap<String, (f64, f64)> = BTreeMap::new(); // name class -> (stored, read per token)
        for (j, (name, dims, ty, off)) in infos.iter().enumerate() {
            let size = infos.get(j + 1).map_or(flen, |n| n.3) - off;
            let class = name.split('.').filter(|p| p.parse::<u32>().is_err() && *p != "blk" && *p != "weight").collect::<Vec<_>>().join(".");
            let read = if name.contains("_exps") { size as f64 * k / dims[2] as f64 } else if name == "token_embd.weight" { size as f64 / dims[1] as f64 } else { size as f64 };
            let e = cat.entry(format!("{class}\ttype={ty}")).or_default();
            e.0 += size as f64; e.1 += read;
        }
        let (ts, tr): (f64, f64) = cat.values().fold((0.0, 0.0), |a, v| (a.0 + v.0, a.1 + v.1));
        let mut v: Vec<_> = cat.into_iter().collect();
        v.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
        for (c, (st, rd)) in v.iter().take(25) { println!("{c}\tstored_MB={:.1}\tread_MB_per_token={:.2}\tshare={:.1}%", st / 1e6, rd / 1e6, 100.0 * rd / tr); }
        println!("TOTAL\tstored_MB={:.1}\tread_MB_per_token={:.1}", ts / 1e6, tr / 1e6);
        return;
    }
    if files.first().map(String::as_str) == Some("vdot") { return vdot(&files[1], &files[2], &files[3], &files[4], files[5].parse().unwrap(), files[6].parse().unwrap()); }
    if files.first().map(String::as_str) == Some("rankp") { return rankp(&files[1], &files[2], &files[3], &files[4..]); }
    if files.first().map(String::as_str) == Some("f32") {
        // exact narrower representability of every F32 tensor: bf16 (low 16 bits zero) and IEEE f16 round trip
        let (mut r, infos, base) = infos(&files[1]);
        let (mut tb, mut tf, mut tn) = (0u64, 0u64, 0u64);
        for (name, dims, ty, off) in infos.iter().filter(|i| i.2 == 0) {
            let n: u64 = dims.iter().product();
            let mut buf = vec![0u8; n as usize * 4];
            r.0.seek(SeekFrom::Start(base + off)).unwrap(); r.0.read_exact(&mut buf).unwrap();
            let (mut nb, mut nf) = (0u64, 0u64);
            for c in buf.chunks_exact(4) {
                let x = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if x & 0xffff != 0 { nb += 1; }
                let v = f32::from_bits(x);
                if f16(f32_to_f16_any(v)) != v && !v.is_nan() { nf += 1; }
            }
            tb += if nb == 0 { n } else { 0 }; tf += if nf == 0 { n } else { 0 }; tn += n;
            if !name.contains("blk.") || name.starts_with("blk.0.") || name.starts_with("blk.3.") { println!("{name}\ttype={ty}\tn={n}\tnot_bf16={nb}\tnot_f16={nf}"); }
        }
        println!("F32TOTAL\tn={tn}\tbf16_exact_tensors_elems={tb}\tf16_exact_tensors_elems={tf}");
        return;
    }
    if files.first().map(String::as_str) == Some("tied") {
        // byte comparison of token_embd.weight and output.weight in 64 MiB pieces
        let (mut r, infos, base) = infos(&files[1]);
        let t: Vec<&Info> = ["token_embd.weight", "output.weight"].iter().map(|n| infos.iter().find(|i| i.0 == *n).unwrap()).collect();
        let len = 2048usize * 248320 * 210 / 256; // Q6_K: 210 bytes per 256 weights
        let (mut eq, mut pos) = (0usize, 0usize);
        while pos < len {
            let k = (len - pos).min(64 << 20);
            let mut a = vec![0u8; k]; let mut b = vec![0u8; k];
            r.0.seek(SeekFrom::Start(base + t[0].3 + pos as u64)).unwrap(); r.0.read_exact(&mut a).unwrap();
            r.0.seek(SeekFrom::Start(base + t[1].3 + pos as u64)).unwrap(); r.0.read_exact(&mut b).unwrap();
            eq += a.iter().zip(&b).filter(|(x, y)| x == y).count();
            pos += k;
        }
        println!("TIED\tequal_bytes={eq} of {len}");
        return;
    }
    if files.first().map(String::as_str) == Some("neurons") { return neurons(&files[1], &files[2], files[3].parse().unwrap()); }
    let all: Vec<(String, BTreeMap<usize, Vec<f64>>)> = files.iter().map(|f| {
        let n = std::path::Path::new(f).file_name().unwrap().to_string_lossy().replace(".imatrix.gguf", "");
        (n, counts(f))
    }).collect();
    let mut union: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
    for (name, c) in &all {
        let (mut used, mut total, mut top8) = (0usize, 0usize, 0.0);
        for (l, v) in c {
            used += v.iter().filter(|&&x| x > 0.0).count();
            total += v.len();
            let mut s = v.clone();
            s.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let sum: f64 = s.iter().sum();
            top8 += s.iter().take(8).sum::<f64>() / sum.max(1.0);
            let u = union.entry(*l).or_insert_with(|| vec![false; v.len()]);
            for (i, &x) in v.iter().enumerate() { u[i] |= x > 0.0; }
        }
        println!("{name}\tlayers={}\tcoverage={:.1}%\ttop8_mass={:.1}%", c.len(), 100.0 * used as f64 / total.max(1) as f64, 100.0 * top8 / c.len().max(1) as f64);
    }
    let (u, t): (usize, usize) = union.values().fold((0, 0), |(a, b), v| (a + v.iter().filter(|&&x| x).count(), b + v.len()));
    println!("UNION\tcoverage={:.1}% ({u} of {t})", 100.0 * u as f64 / t.max(1) as f64);
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            let ls: Vec<&usize> = all[i].1.keys().filter(|l| all[j].1.contains_key(l)).collect();
            let d: f64 = ls.iter().map(|l| js(&all[i].1[l], &all[j].1[l])).sum::<f64>() / ls.len().max(1) as f64;
            println!("JS\t{}\t{}\t{:.3}", all[i].0, all[j].0, d);
        }
    }
}

/// round-to-nearest f32 -> f16 bits (only used for an exact round-trip test, so rounding details do not matter for exact values)
fn f32_to_f16_any(v: f32) -> u16 {
    let x = v.to_bits(); let s = ((x >> 16) & 0x8000) as u16; let e = ((x >> 23) & 0xff) as i32 - 127 + 15; let m = x & 0x7f_ffff;
    if e >= 31 { return s | 0x7c00; }
    if e <= 0 { if e < -10 { return s; } let m = m | 0x80_0000; let sh = (14 - e) as u32; return s | ((m + (1 << (sh - 1))) >> sh) as u16; }
    let h = ((e as u32) << 10) | (m >> 13); let h = h + ((m >> 12) & 1); s | h as u16
}

const P: u64 = 2_147_483_647; // 2^31 - 1
fn pw(mut a: u64, mut e: u64) -> u64 { let mut r = 1; a %= P; while e > 0 { if e & 1 == 1 { r = r * a % P; } a = a * a % P; e >>= 1; } r }
/// exact image of a finite f32 in F_p (every finite f32 is m * 2^k with integer m; p odd, so 2 is invertible)
fn modp(x: f32) -> u64 {
    if x == 0.0 { return 0; }
    let b = x.to_bits(); let e = ((b >> 23) & 255) as i64; let mut m = (b & 0x7f_ffff) as u64; let k;
    if e == 0 { k = -149i64; } else { m |= 0x80_0000; k = e - 150; }
    let mut v = m % P;
    v = if k >= 0 { v * pw(2, k as u64) % P } else { v * pw(pw(2, P - 2), (-k) as u64) % P };
    if b >> 31 == 1 { (P - v) % P } else { v }
}

/// Dequantize all rows of a 2-D tensor or of one expert slice (e) of a 3-D tensor: rows x cols, row-major f32.
fn load_rows(r: &mut R<std::io::BufReader<std::fs::File>>, base: u64, info: &Info, e: Option<u64>, t: &BTreeMap<String, Vec<i64>>) -> (usize, usize, Vec<f32>) {
    let (cols, rows) = (info.1[0] as usize, info.1[1] as usize);
    let bs = match info.2 { 0 => 4 * 256, 14 => 210, 18 => 98, 22 => 82, 23 => 136, ty => panic!("type {ty}") };
    let bytes = rows * cols / 256 * bs;
    let off = base + info.3 + e.unwrap_or(0) * bytes as u64;
    let mut buf = vec![0u8; bytes];
    r.0.seek(SeekFrom::Start(off)).unwrap(); r.0.read_exact(&mut buf).unwrap();
    let mut y = vec![0f32; rows * cols];
    for (i, blk) in buf.chunks_exact(bs).enumerate() {
        let o = &mut y[256 * i..256 * i + 256];
        match info.2 { 0 => for j in 0..256 { o[j] = f32::from_le_bytes(blk[4 * j..4 * j + 4].try_into().unwrap()) }, 14 => deq_q6k(blk, o), ty => deq(ty, blk, t, o) }
    }
    (rows, cols, y)
}

/// Exact rank over F_p (a lower bound for the rank over Q, equal for all but finitely many p) of stacked vectors of length n.
struct Ech { n: usize, piv: Vec<(usize, Vec<u64>)> }
impl Ech {
    fn add(&mut self, v: &[f32]) -> bool {
        if self.piv.len() == self.n { return false; }
        let mut w: Vec<u64> = v.iter().map(|&x| modp(x)).collect();
        for (c, p) in &self.piv { let f = w[*c]; if f != 0 { for j in 0..self.n { w[j] = (w[j] + (P - f) * p[j]) % P; } } }
        if let Some(c) = w.iter().position(|&x| x != 0) {
            let inv = pw(w[c], P - 2); for x in w.iter_mut() { *x = *x * inv % P; }
            self.piv.push((c, w)); true
        } else { false }
    }
}

/// rankp model hdr mode spec...: mode "rows" stacks rows (read maps, vectors in R^cols), "cols" stacks columns (write maps, vectors in R^rows).
/// spec = tensor name or name@expert. Prints rank after each spec; stops a spec early once the target dimension is reached.
fn rankp(path: &str, hdr: &str, mode: &str, specs: &[String]) {
    let t = tables(hdr);
    let (mut r, infos, base) = infos(path);
    let mut ech: Option<Ech> = None;
    for sp in specs {
        let (name, e) = match sp.split_once('@') { Some((n, e)) => (n, Some(e.parse::<u64>().unwrap())), None => (sp.as_str(), None) };
        let info = infos.iter().find(|i| i.0 == name).unwrap_or_else(|| panic!("no tensor {name}"));
        let (rows, cols, y) = load_rows(&mut r, base, info, e, &t);
        let n = if mode == "rows" { cols } else { rows };
        let ec = ech.get_or_insert(Ech { n, piv: vec![] });
        assert_eq!(ec.n, n, "dimension mismatch at {sp}");
        let before = ec.piv.len();
        let cnt = if mode == "rows" { rows } else { cols };
        let mut v = vec![0f32; n];
        for i in 0..cnt {
            if ec.piv.len() == n { break; }
            if mode == "rows" { v.copy_from_slice(&y[i * cols..(i + 1) * cols]); } else { for j in 0..rows { v[j] = y[j * cols + i]; } }
            ec.add(&v);
        }
        println!("RANKP\t{sp}\t{rows}x{cols}\tmode={mode}\tadded={}\tcumulative_rank={}\tof={n}", ec.piv.len() - before, ec.piv.len());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn eig_tridiagonal_toeplitz() {
        // tridiag(-1, 2, -1), n = 7: eigenvalues 2 - 2 cos(k pi / 8)
        let n = 7;
        let mut a = vec![0.0; n * n];
        for i in 0..n { a[i * n + i] = 2.0; if i + 1 < n { a[i * n + i + 1] = -1.0; a[(i + 1) * n + i] = -1.0; } }
        let mut e = super::eig(&mut a, n);
        e.sort_by(|x, y| x.partial_cmp(y).unwrap());
        for (k, v) in e.iter().enumerate() { assert!((v - (2.0 - 2.0 * (std::f64::consts::PI * (k + 1) as f64 / 8.0).cos())).abs() < 1e-12); }
        // dense symmetric: A = [[4,1,2],[1,3,0],[2,0,5]], trace 12, det 4*15-1*5+2*(-6) = 43
        let mut b = vec![4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0];
        let e = super::eig(&mut b, 3);
        assert!((e.iter().sum::<f64>() - 12.0).abs() < 1e-12 && (e.iter().product::<f64>() - 43.0).abs() < 1e-9);
    }
    #[test]
    fn f16_roundtrip() { for v in [1.0f32, -2.0, 0.5, 65504.0, 2f32.powi(-24)] { assert_eq!(super::f16(super::f32_to_f16_any(v)), v); } assert_ne!(super::f16(super::f32_to_f16_any(1.0 + 2f32.powi(-12))), 1.0 + 2f32.powi(-12)); }
    #[test]
    fn rankp_small() {
        // rows (1,2,3), (2,4,6), (0,1,0.5): rank 2; (1,0,0) completes rank 3
        let mut e = super::Ech { n: 3, piv: vec![] };
        assert!(e.add(&[1.0, 2.0, 3.0])); assert!(!e.add(&[2.0, 4.0, 6.0])); assert!(e.add(&[0.0, 1.0, 0.5]));
        assert!(!e.add(&[1.0, 3.0, 3.5])); assert!(e.add(&[1.0, 0.0, 0.0])); assert_eq!(e.piv.len(), 3);
        assert_eq!(super::modp(0.5) * 2 % super::P, 1); assert_eq!(super::modp(-3.0), super::P - 3);
    }
    #[test]
    fn f16_values() { assert_eq!(super::f16(0x3c00), 1.0); assert_eq!(super::f16(0xc000), -2.0); assert_eq!(super::f16(0x0001), 2f32.powi(-24)); }
}

// ---- Q9-32c: register-blocked IQ3_XXS x Q8_K vec_dot, bit-identical to mainline ggml_vec_dot_iq3_xxs_q8_K (AVX2 path) ----
// Mechanism under test (ik's mul_mat_qX_K_q8_K_T, B-DW): decode a weight block (grid gathers, sign masks, scales) once and use it for
// NC activation columns. Per column the float sequence of mainline is kept exactly: d = f16(x.d)*y.d; acc = fma(set1(d), cvt(isum), acc)
// per block; result 0.25*hsum_float_8(acc). Integer block sums are exact, so only their grouping differs (sumi1+sumi2 merged).
extern "C" { fn dlopen(f: *const std::ffi::c_char, m: i32) -> *mut u8; fn dlsym(h: *mut u8, s: *const std::ffi::c_char) -> *mut u8; }
type VecDot = unsafe extern "C" fn(i32, *mut f32, usize, *const u8, usize, *const u8, usize, i32);
type QRow = unsafe extern "C" fn(*const f32, *mut u8, i64);

#[path = "../runtime/src/vdot.rs"]
mod vdk;
use vdk::*;

/// vdot model hdr libggml-cpu.so tensor@expert ncols reps: bit-identity and speed of iq3_multi<4> against mainline vec_dot.
fn vdot(path: &str, hdr: &str, lib: &str, spec: &str, ncols: usize, reps: usize) {
    let t = tables(hdr);
    let grid: [u32; 256] = std::array::from_fn(|k| t["iq3xxs_grid"][k] as u32);
    let ks = &t["ksigns_iq2xs"];
    let signs: [u64; 128] = std::array::from_fn(|k| (0..8).fold(0u64, |a, j| a | (if (ks[k] >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j)));
    let (mut r, infos, base) = infos(path);
    let (name, e) = spec.split_once('@').map(|(n, e)| (n, e.parse::<u64>().unwrap())).unwrap();
    let info = infos.iter().find(|i| i.0 == name).expect("tensor");
    let q6 = info.2 == 14; let i2 = info.2 == 22; assert!(info.2 == 18 || q6 || i2, "IQ3_XXS, IQ2_S or Q6_K only");
    let bsz = if q6 { 210 } else if i2 { 82 } else { IQ3B };
    let g2: Vec<u64> = t["iq2s_grid"].iter().map(|&v| v as u64).collect(); let g2: &[u64; 1024] = g2.as_slice().try_into().unwrap();
    let (cols, rows) = (info.1[0] as usize, info.1[1] as usize);
    let nb = cols / 256; let bytes = rows * nb * bsz;
    let mut w = vec![0u8; bytes];
    r.0.seek(SeekFrom::Start(base + info.3 + e * bytes as u64)).unwrap(); r.0.read_exact(&mut w).unwrap();
    let (vd, qr): (VecDot, QRow) = unsafe {
        let h = dlopen(std::ffi::CString::new(lib).unwrap().as_ptr(), 2); assert!(!h.is_null(), "dlopen");
        let init = dlsym(h, c"ggml_cpu_init".as_ptr()); let init: unsafe extern "C" fn() = std::mem::transmute(init); init();
        (std::mem::transmute(dlsym(h, if q6 { c"ggml_vec_dot_q6_K_q8_K".as_ptr() } else if i2 { c"ggml_vec_dot_iq2_s_q8_K".as_ptr() } else { c"ggml_vec_dot_iq3_xxs_q8_K".as_ptr() })), std::mem::transmute(dlsym(h, c"quantize_row_q8_K".as_ptr())))
    };
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut y = vec![0u8; ncols * nb * Q8KB];
    for c in 0..ncols {
        let x: Vec<f32> = (0..cols).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0 }).collect();
        unsafe { qr(x.as_ptr(), y.as_mut_ptr().add(c * nb * Q8KB), cols as i64) };
    }
    let mut refo = vec![0f32; rows * ncols]; let mut mo = vec![0f32; rows * ncols];
    let run_ref = |o: &mut [f32]| for rr in 0..rows { for c in 0..ncols { unsafe { vd(cols as i32, &mut o[rr * ncols + c], 0, w.as_ptr().add(rr * nb * bsz), 0, y.as_ptr().add(c * nb * Q8KB), 0, 1) } } };
    // ncols == 1: the <1> instantiation (what the own engine uses in decode, E1-15) vs stock single-column vec_dot
    let run_m = |o: &mut [f32]| if ncols == 1 { for rr in 0..rows { let ys = [y.as_ptr()]; let mut out = [0f32; 1]; let wp = unsafe { w.as_ptr().add(rr * nb * bsz) };
        unsafe { if q6 { q6k_multi::<1>(nb, wp, &ys, &mut out) } else if i2 { iq2s_multi::<1>(nb, wp, &ys, &mut out, g2) } else { iq3_multi::<1>(nb, wp, &ys, &mut out, &grid, &signs) } } o[rr] = out[0]; } } else { for rr in 0..rows { let mut c = 0; while c < ncols {
        let n = (ncols - c).min(4);
        let ys: [*const u8; 4] = std::array::from_fn(|k| unsafe { y.as_ptr().add((c + k.min(n - 1)) * nb * Q8KB) });
        let mut out = [0f32; 4];
        unsafe { if q6 { q6k_multi::<4>(nb, w.as_ptr().add(rr * nb * bsz), &ys, &mut out) } else if i2 { iq2s_multi::<4>(nb, w.as_ptr().add(rr * nb * bsz), &ys, &mut out, g2) } else { iq3_multi::<4>(nb, w.as_ptr().add(rr * nb * bsz), &ys, &mut out, &grid, &signs) } };
        o[rr * ncols + c..rr * ncols + c + n].copy_from_slice(&out[..n]); c += 4 } } };
    run_ref(&mut refo); run_m(&mut mo);
    let diff = refo.iter().zip(&mo).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let t0 = std::time::Instant::now(); for _ in 0..reps { run_ref(&mut refo); } let tr = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now(); for _ in 0..reps { run_m(&mut mo); } let tm = t1.elapsed().as_secs_f64();
    println!("vdot {spec} rows={rows} cols={cols} ncols={ncols} bit_diff={diff}/{} ref_ns_per_pair={:.1} multi_ns_per_pair={:.1} speedup={:.2}x",
        rows * ncols, tr * 1e9 / (reps * rows * ncols) as f64, tm * 1e9 / (reps * rows * ncols) as f64, tr / tm);
}
