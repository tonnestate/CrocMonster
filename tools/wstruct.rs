//! wstruct: structure of the routed-expert weights (Q9-4). Values are dequantized by ggml's own to_float (FFI), not reimplemented.
//! Build: rustc -O --edition 2021 -L <ggml lib dir> -C link-args=-Wl,-rpath,<ggml lib dir> wstruct.rs
//! Run:   wstruct model.gguf ls 20            list the tensors of one layer
//!        wstruct model.gguf probe 20 [thr]   duplicates + Gram spectrum of gate/up exps, shared expert and a Gaussian control
#[path = "../runtime/src/gguf.rs"]
mod gguf;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

#[repr(C)]
struct Traits {
    _name: *const i8,
    blck: i64,
    _interleave: i64,
    tsize: usize,
    _quant: bool,
    to_float: Option<unsafe extern "C" fn(*const u8, *mut f32, i64)>,
    _from: *const u8,
}
#[link(name = "ggml-base")]
extern "C" {
    fn ggml_get_type_traits(t: i32) -> *const Traits;
}
// the BitNet fork's ggml-base needs symbols of ggml-cpu; referencing one keeps the library linked
#[link(name = "ggml-cpu")]
extern "C" {
    fn ggml_cpu_init();
}

fn row_bytes(ty: u32, n: u64) -> usize {
    let t = unsafe { &*ggml_get_type_traits(ty as i32) };
    (n as usize / t.blck as usize) * t.tsize
}

/// Raw bytes of tensor `name`.
fn raw(path: &str, infos: &[gguf::Info], base: u64, name: &str) -> (Vec<u64>, u32, Vec<u8>) {
    let (_, dims, ty, off) = infos.iter().find(|i| i.0 == name).unwrap_or_else(|| panic!("no tensor {name}")).clone();
    let rows: u64 = dims[1..].iter().product();
    let n = row_bytes(ty, dims[0]) * rows as usize;
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start(base + off)).unwrap();
    let mut v = vec![0u8; n];
    f.read_exact(&mut v).unwrap();
    (dims, ty, v)
}

fn dequant(ty: u32, ne0: usize, bytes: &[u8]) -> Vec<f32> {
    let t = unsafe { &*ggml_get_type_traits(ty as i32) };
    let rb = row_bytes(ty, ne0 as u64);
    let rows = bytes.len() / rb;
    let mut out = vec![0f32; rows * ne0];
    if ty == 0 {
        for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) { *o = f32::from_le_bytes(c.try_into().unwrap()); }
        return out;
    }
    let f = t.to_float.expect("no to_float");
    for r in 0..rows {
        unsafe { f(bytes[r * rb..].as_ptr(), out[r * ne0..].as_mut_ptr(), ne0 as i64) };
    }
    out
}

/// Gram X^T X (n×n, f64) of row-major X (rows×n), `thr` threads.
fn gram(x: &[f32], n: usize, thr: usize) -> Vec<f64> {
    let rows = x.len() / n;
    let parts: Vec<Vec<f64>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..thr)
            .map(|k| {
                s.spawn(move || {
                    let mut g = vec![0f64; n * n];
                    let mut acc = vec![0f32; n * n];
                    let mut cnt = 0;
                    for r in (k..rows).step_by(thr) {
                        let w = &x[r * n..(r + 1) * n];
                        for i in 0..n {
                            let wi = w[i];
                            if wi == 0.0 { continue; }
                            let a = &mut acc[i * n..i * n + n];
                            for j in 0..n { a[j] += wi * w[j]; }
                        }
                        cnt += 1;
                        if cnt % 256 == 0 { for (gg, a) in g.iter_mut().zip(acc.iter_mut()) { *gg += *a as f64; *a = 0.0; } }
                    }
                    for (gg, a) in g.iter_mut().zip(acc.iter()) { *gg += *a as f64; }
                    g
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![0f64; n * n];
    for p in parts { for (a, b) in g.iter_mut().zip(p) { *a += b; } }
    g
}

/// All eigenvalues of a symmetric matrix: Householder tridiagonalisation + implicit QL (Numerical Recipes tred2/tqli, values only).
fn eigvals(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let (mut d, mut e) = (vec![0f64; n], vec![0f64; n]);
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        if l > 0 {
            let scale: f64 = (0..=l).map(|k| a[i * n + k].abs()).sum();
            if scale == 0.0 {
                e[i] = a[i * n + l];
            } else {
                for k in 0..=l { a[i * n + k] /= scale; h += a[i * n + k] * a[i * n + k]; }
                let f = a[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                let mut ff = 0.0;
                for j in 0..=l {
                    let mut g = 0.0;
                    for k in 0..=j { g += a[j * n + k] * a[i * n + k]; }
                    for k in j + 1..=l { g += a[k * n + j] * a[i * n + k]; }
                    e[j] = g / h;
                    ff += e[j] * a[i * n + j];
                }
                let hh = ff / (h + h);
                for j in 0..=l {
                    let f = a[i * n + j];
                    let g = e[j] - hh * f;
                    e[j] = g;
                    for k in 0..=j { a[j * n + k] -= f * e[k] + g * a[i * n + k]; }
                }
            }
        } else {
            e[i] = a[i * n + l];
        }
        d[i] = h;
    }
    for i in 0..n { d[i] = a[i * n + i]; }
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd { break; }
                m += 1;
            }
            if m == l { break; }
            iter += 1;
            assert!(iter < 60, "tqli no convergence");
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
                if r == 0.0 { d[i + 1] -= p; e[m] = 0.0; early = true; break; }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if early { continue; }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    d.sort_by(|a, b| b.partial_cmp(a).unwrap());
    d
}

fn report(label: &str, x: &[f32], n: usize, thr: usize) {
    report_g(label, gram(x, n, thr), x.len() / n, n, std::time::Instant::now());
}

fn report_g(label: &str, g: Vec<f64>, rows: usize, n: usize, t: std::time::Instant) {
    let ev = eigvals(g, n);
    let tot: f64 = ev.iter().map(|v| v.max(0.0)).sum();
    let mut cum = 0.0;
    let mut out = String::new();
    for (k, v) in ev.iter().enumerate() {
        cum += v.max(0.0);
        if [16, 32, 64, 128, 256, 384, 512, 1024, 1536].contains(&(k + 1)) { out += &format!(" r{}={:.4}", k + 1, cum / tot); }
    }
    let erank = (-ev.iter().filter(|v| **v > 0.0).map(|v| { let p = v / tot; p * p.ln() }).sum::<f64>()).exp();
    println!("{label}: rows {rows} energy{out} eff_rank {erank:.0} ({:.0} s)", t.elapsed().as_secs_f64());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, cmd, layer) = (&a[1], a[2].as_str(), &a[3]);
    let thr: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(3);
    unsafe { ggml_cpu_init() };
    let (_, infos, base) = gguf::infos(path);
    let pre = format!("blk.{layer}.");
    if cmd == "ls" {
        for (name, dims, ty, _) in infos.iter().filter(|i| i.0.starts_with(&pre)) { println!("{name}\t{dims:?}\ttype {ty}"); }
        return;
    }
    if cmd == "experts" {
        // per-expert spectrum: row Gram X X^T (512x512) of each sampled expert, gate/up/down
        for t in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            let (dims, ty, bytes) = raw(path, &infos, base, &format!("{pre}{t}.weight"));
            let (ne0, ne1) = (dims[0] as usize, dims[1] as usize);
            let per = row_bytes(ty, dims[0]) * ne1;
            for e in [0usize, 37, 101, 255] {
                let x = dequant(ty, ne0, &bytes[e * per..(e + 1) * per]);
                // transpose to (ne0 x ne1) rows when ne1 > ne0 so the Gram is min(ne0,ne1)^2
                let (rows, cols, xt) = if ne1 <= ne0 { (ne1, ne0, x) } else {
                    let mut t2 = vec![0f32; ne0 * ne1];
                    for r in 0..ne1 { for c in 0..ne0 { t2[c * ne1 + r] = x[r * ne0 + c]; } }
                    (ne0, ne1, t2)
                };
                let mut g = vec![0f64; rows * rows];
                for i in 0..rows { for j in 0..=i {
                    let d: f64 = (0..cols).map(|k| xt[i * cols + k] as f64 * xt[j * cols + k] as f64).sum();
                    g[i * rows + j] = d; g[j * rows + i] = d;
                } }
                report_g(&format!("{t} expert {e}"), g, rows, rows, std::time::Instant::now());
            }
        }
        return;
    }
    // (D) exact duplicates over raw bytes: rows and 256-weight blocks (QK_K = 256 for the i-quants and k-quants here)
    let n = 2048;
    let (mut gall, mut rall, t0) = (vec![0f64; n * n], 0usize, std::time::Instant::now());
    for t in ["ffn_gate_exps", "ffn_up_exps"] {
        let (dims, ty, bytes) = raw(path, &infos, base, &format!("{pre}{t}.weight"));
        let rb = row_bytes(ty, dims[0]);
        let bb = rb / (dims[0] as usize / 256);
        let (mut rows, mut blocks) = (HashMap::new(), HashMap::new());
        for r in bytes.chunks_exact(rb) { *rows.entry(r).or_insert(0u32) += 1; }
        for b in bytes.chunks_exact(bb) { *blocks.entry(b).or_insert(0u32) += 1; }
        let dup = |m: &HashMap<&[u8], u32>| m.values().map(|c| c - 1).sum::<u32>();
        let nb = bytes.len() / bb;
        println!("{t}: dims {dims:?} type {ty} dup_rows {}/{} dup_blocks {}/{} ({:.3}%)", dup(&rows), bytes.len() / rb, dup(&blocks), nb,
            100.0 * dup(&blocks) as f64 / nb as f64);
        for chunk in bytes.chunks(rb * 4096) {
            let x = dequant(ty, dims[0] as usize, chunk);
            for (a, b) in gall.iter_mut().zip(gram(&x, n, thr)) { *a += b; }
            rall += x.len() / n;
        }
    }
    report_g("routed gate+up", gall, rall, n, t0);
    let mut sh = Vec::new();
    for t in ["ffn_gate_shexp", "ffn_up_shexp"] {
        let (dims, ty, bytes) = raw(path, &infos, base, &format!("{pre}{t}.weight"));
        sh.extend(dequant(ty, dims[0] as usize, &bytes));
    }
    report("shared gate+up", &sh, n, thr);
    // Gaussian control, same shape as one expert pair stacked 32x (32768 rows), xorshift + Box-Muller
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut u = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
    let g: Vec<f32> = (0..32768 * n).map(|_| ((-2.0 * u().max(1e-300).ln()).sqrt() * (6.283185307179586 * u()).cos()) as f32).collect();
    report("gaussian control", &g, n, thr);
}
