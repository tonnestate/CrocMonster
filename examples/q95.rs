//! Q9-5: expert routing statistics from llama-imatrix GGUF files (per-expert counts of ffn_*_exps).
//!   q95 a.imatrix.gguf b.imatrix.gguf ...      routing statistics
//!   q95 scan model.gguf                        exact block scan of the routed experts
//!   q95 neurons model.gguf ggml-common.h L    Q9-4a: gate-row Gram spectrum and cross-expert nearest-neighbour cosine
//! Prints per corpus: coverage of (layer, expert) pairs, top-8 routing mass per layer; then the union
//! coverage and the mean Jensen–Shannon divergence of per-layer routing distributions for every pair.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

struct R<T: Read>(T);
impl<T: Read> R<T> {
    fn b<const N: usize>(&mut self) -> [u8; N] {
        let mut x = [0u8; N];
        self.0.read_exact(&mut x).expect("truncated gguf");
        x
    }
    fn u32(&mut self) -> u32 { u32::from_le_bytes(self.b()) }
    fn u64(&mut self) -> u64 { u64::from_le_bytes(self.b()) }
    fn s(&mut self) -> String {
        let n = self.u64() as usize;
        let mut v = vec![0u8; n];
        self.0.read_exact(&mut v).expect("truncated string");
        String::from_utf8_lossy(&v).into_owned()
    }
    /// Skip one metadata value of type t; returns it if it is a u32 (for general.alignment).
    fn skip(&mut self, t: u32) -> Option<u64> {
        match t {
            0 | 1 | 7 => { self.b::<1>(); None }
            2 | 3 => { self.b::<2>(); None }
            4 | 5 => Some(self.u32() as u64),
            6 => { self.b::<4>(); None }
            8 => { self.s(); None }
            9 => {
                let (et, n) = (self.u32(), self.u64());
                for _ in 0..n { self.skip(et); }
                None
            }
            10 | 11 => Some(self.u64()),
            12 => { self.b::<8>(); None }
            _ => panic!("unknown gguf type {t}"),
        }
    }
}

type Info = (String, Vec<u64>, u32, u64);
/// Tensor infos and the absolute data base of a GGUF file.
fn infos(path: &str) -> (R<std::io::BufReader<std::fs::File>>, Vec<Info>, u64) {
    let f = std::fs::File::open(path).expect("open");
    let mut r = R(std::io::BufReader::new(f));
    assert_eq!(&r.b::<4>(), b"GGUF");
    let _ver = r.u32();
    let (nt, nkv) = (r.u64(), r.u64());
    let mut align = 32u64;
    for _ in 0..nkv {
        let k = r.s();
        let t = r.u32();
        let v = r.skip(t);
        if k == "general.alignment" { align = v.unwrap_or(32); }
    }
    let mut v = Vec::new();
    for _ in 0..nt {
        let name = r.s();
        let nd = r.u32();
        let dims: Vec<u64> = (0..nd).map(|_| r.u64()).collect();
        let ty = r.u32();
        let off = r.u64();
        v.push((name, dims, ty, off));
    }
    let pos = r.0.stream_position().unwrap();
    (r, v, pos.div_ceil(align) * align)
}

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

fn js(p: &[f64], q: &[f64]) -> f64 {
    let (sp, sq): (f64, f64) = (p.iter().sum(), q.iter().sum());
    let kl = |a: &[f64], sa: f64, m: &[f64]| a.iter().zip(m).map(|(x, y)| { let x = x / sa; if x > 0.0 { x * (x / y).log2() } else { 0.0 } }).sum::<f64>();
    let m: Vec<f64> = p.iter().zip(q).map(|(x, y)| 0.5 * (x / sp + y / sq)).collect();
    0.5 * kl(p, sp, &m) + 0.5 * kl(q, sq, &m)
}

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if files.first().map(String::as_str) == Some("scan") { return scan(&files[1]); }
    if files.first().map(String::as_str) == Some("dead") { return dead(&files[1]); }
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
    fn f16_values() { assert_eq!(super::f16(0x3c00), 1.0); assert_eq!(super::f16(0xc000), -2.0); assert_eq!(super::f16(0x0001), 2f32.powi(-24)); }
}
