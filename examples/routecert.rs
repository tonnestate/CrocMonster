//! Certified stability of MoE expert selection between a fast run F and a reference run R (Q9-39).
//! Inputs: two CROC_TRACE runs with CROC_TRACE_RAW=attn_post_norm-,ffn_moe_logits-,l_out-[,result_output] and the GGUF
//! (router matrices blk.L.ffn_gate_inp.weight, F32 256x2048).
//!
//! For token t, layer l, F's router input x_F, logits s_F and selected set S (top 8), every pair i in S, j not in S needs
//!   (s_i - s_j) > lF_i + lF_j + lR_i + lR_j + |w_i - w_j| eps + tau
//! for R to select the same set whenever |x_R - x_F|_2 <= eps. lF_e = g a_e and lR_e = g (a_e + |w_e| eps) bound the
//! rounding of fl(w_e.x) in ANY summation order (g = gamma_2048 = n u/(1 - n u), a_e = sum_k |w_ek x_k|); tau covers the
//! softmax/argsort step (ggml exp approximation; named assumption: relative error <= 2^-21, so tau = 1e-6 + 2^-20 (|s_i|+|s_j|)).
//! The condition is linear in eps, so each (t, l) has a certification radius eps* (largest eps that still certifies).
//! Certified with an upstream bound E iff E < eps*. Here E = |x_R - x_F| (oracle, needs R) is the smallest valid bound:
//! if the oracle does not certify, no rigorous a-priori bound can.
//! usage: routecert F.txt R.txt model.gguf
#[path = "../runtime/src/gguf.rs"]
#[allow(dead_code)]
mod gguf;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

const N: usize = 2048;
const E: usize = 256;
const K: usize = 8;

/// (name, pos) -> raw offset, first occurrence; only names whose raw rows were dumped
fn load(path: &str) -> HashMap<(String, i64), u64> {
    let mut m = HashMap::new();
    for line in BufReader::new(std::fs::File::open(path).expect(path)).lines() {
        let line = line.unwrap();
        let f: Vec<&str> = line.split(' ').collect();
        if f.len() < 8 || !f[7].starts_with('@') || f[1].contains("_(") { continue; }
        let pos: i64 = f[5].parse().unwrap_or(-1);
        if pos < 0 { continue; }
        m.entry((f[1].to_string(), pos)).or_insert(f[7][1..].parse().unwrap());
    }
    m
}

fn row(f: &mut std::fs::File, off: u64, n: usize) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    f.seek(SeekFrom::Start(off)).unwrap();
    f.read_exact(&mut b).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn topk(s: &[f32]) -> Vec<usize> {
    let mut i: Vec<usize> = (0..s.len()).collect();
    i.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap().then(a.cmp(&b)));
    i.truncate(K);
    i
}

struct Router { w: Vec<f64>, norm: Vec<f64>, gram: Vec<f64> }

fn routers(model: &str, layers: usize) -> Vec<Router> {
    let (mut r, infos, base) = gguf::infos(model);
    (0..layers).map(|l| {
        let name = format!("blk.{l}.ffn_gate_inp.weight");
        let (_, dims, ty, off) = infos.iter().find(|i| i.0 == name).expect("router tensor");
        assert!(*ty == 0 && dims[0] as usize == N && dims[1] as usize == E);
        r.0.seek(SeekFrom::Start(base + off)).unwrap();
        let mut b = vec![0u8; N * E * 4];
        r.0.read_exact(&mut b).unwrap();
        let w: Vec<f64> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect();
        let mut gram = vec![0f64; E * E];
        for i in 0..E { for j in i..E {
            let g: f64 = (0..N).map(|k| w[i * N + k] * w[j * N + k]).sum();
            gram[i * E + j] = g; gram[j * E + i] = g;
        } }
        let norm = (0..E).map(|i| gram[i * E + i].sqrt()).collect();
        Router { w, norm, gram }
    }).collect()
}

/// certification radius eps* for F's selection (negative: not even certified at eps = 0)
fn radius(rt: &Router, x: &[f32], s: &[f32], sel: &[usize]) -> f64 {
    let u = 2f64.powi(-24);
    let g = N as f64 * u / (1.0 - N as f64 * u);
    let a: Vec<f64> = (0..E).map(|e| (0..N).map(|k| (rt.w[e * N + k] * x[k] as f64).abs()).sum()).collect();
    let mut best = f64::INFINITY;
    for &i in sel { for j in (0..E).filter(|j| !sel.contains(j)) {
        let (si, sj) = (s[i] as f64, s[j] as f64);
        let tau = 1e-6 + 2f64.powi(-20) * (si.abs() + sj.abs());
        let c = si - sj - 2.0 * g * (a[i] + a[j]) - tau;
        let d = (rt.gram[i * E + i] + rt.gram[j * E + j] - 2.0 * rt.gram[i * E + j]).max(0.0).sqrt() + g * (rt.norm[i] + rt.norm[j]);
        best = best.min(c / d);
    } }
    best
}

fn dist(a: &[f32], b: &[f32]) -> f64 { a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>().sqrt() }
fn norm(a: &[f32]) -> f64 { a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt() }

/// normalized routing weights of the selected experts (softmax over all, gathered, renormalized), in selection order
fn weights(s: &[f32], sel: &[usize]) -> Vec<f64> {
    let m = s.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let p: Vec<f64> = sel.iter().map(|&e| (s[e] as f64 - m).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter().map(|v| v / z).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert!(a.len() == 3, "usage: routecert F.txt R.txt model.gguf");
    let (tf, tr) = (load(&a[0]), load(&a[1]));
    let (mut ff, mut fr) = (std::fs::File::open(format!("{}.f32", a[0])).unwrap(), std::fs::File::open(format!("{}.f32", a[1])).unwrap());
    let layers = (0..).take_while(|l| tf.keys().any(|k| k.0 == format!("ffn_moe_logits-{l}"))).count();
    let rts = routers(&a[2], layers);
    println!("layer tokens margin_p10 margin_med flips cert0 cert_oracle radius_med eps_oracle_med same_sel_dweight_max same_sel_lout_rel_med");
    let (mut tot, mut tot_flip, mut tot_c0, mut tot_co) = (0, 0, 0, 0);
    for l in 0..layers {
        let (xn, sn, on) = (format!("attn_post_norm-{l}"), format!("ffn_moe_logits-{l}"), format!("l_out-{l}"));
        let mut pos: Vec<i64> = tf.keys().filter(|k| k.0 == sn && tr.contains_key(k)).map(|k| k.1).collect();
        pos.sort();
        let (mut margins, mut radii, mut eps, mut flips, mut c0, mut co, mut dwmax, mut lrel) = (vec![], vec![], vec![], 0, 0, 0, 0f64, vec![]);
        for &p in &pos {
            let (sf, sr) = (row(&mut ff, tf[&(sn.clone(), p)], E), row(&mut fr, tr[&(sn.clone(), p)], E));
            let (xf, xr) = (row(&mut ff, tf[&(xn.clone(), p)], N), row(&mut fr, tr[&(xn.clone(), p)], N));
            let (self_, selr) = (topk(&sf), topk(&sr));
            let mut srt = sf.clone(); srt.sort_by(|x, y| y.partial_cmp(x).unwrap());
            margins.push((srt[K - 1] - srt[K]) as f64);
            let r = radius(&rts[l], &xf, &sf, &self_);
            let e = dist(&xf, &xr);
            radii.push(r); eps.push(e);
            let mut a1 = self_.clone(); a1.sort(); let mut a2 = selr.clone(); a2.sort();
            let flip = a1 != a2;
            if flip { flips += 1; }
            if r > 0.0 { c0 += 1; }
            if e < r { co += 1; if flip { println!("VIOLATION layer {l} pos {p}: certified but flipped (an assumption is wrong)"); } }
            if !flip {
                let (wf, wr) = (weights(&sf, &self_), weights(&sr, &self_));
                dwmax = dwmax.max(wf.iter().zip(&wr).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max));
                if let (Some(&of), Some(&or)) = (tf.get(&(on.clone(), p)), tr.get(&(on.clone(), p))) {
                    let (lf, lr) = (row(&mut ff, of, N), row(&mut fr, or, N));
                    lrel.push(dist(&lf, &lr) / norm(&lr).max(1e-30));
                }
            }
        }
        let q = |v: &mut Vec<f64>, f: f64| { v.sort_by(|x, y| x.partial_cmp(y).unwrap()); v.get(((v.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(f64::NAN) };
        tot += pos.len(); tot_flip += flips; tot_c0 += c0; tot_co += co;
        println!("{l} {} {:.4} {:.4} {flips} {c0} {co} {:.3e} {:.3e} {dwmax:.3e} {:.3e}", pos.len(), q(&mut margins, 0.1), q(&mut margins, 0.5),
                 q(&mut radii, 0.5), q(&mut eps, 0.5), q(&mut lrel, 0.5));
    }
    println!("TOTAL routers {tot} flips {tot_flip} certified_eps0 {tot_c0} certified_oracle {tot_co}");
    // output head: top-1 decision per position
    let mut hp: Vec<i64> = tf.keys().filter(|k| k.0 == "result_output" && tr.contains_key(k)).map(|k| k.1).collect();
    hp.sort();
    if !hp.is_empty() {
        let (mut same, mut gaps) = (0, vec![]);
        for &p in &hp {
            let (zf, zr) = (row(&mut ff, tf[&("result_output".into(), p)], 248320), row(&mut fr, tr[&("result_output".into(), p)], 248320));
            let am = |z: &[f32]| z.iter().enumerate().fold(0, |b, (i, v)| if *v > z[b] { i } else { b });
            let (af, ar) = (am(&zf), am(&zr));
            if af == ar { same += 1; }
            let mut s = zf.clone(); s.sort_by(|x, y| y.partial_cmp(x).unwrap());
            gaps.push(((s[0] - s[1]) as f64, (zf[af] - zr[af]).abs() as f64 + (zf.iter().zip(&zr).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)) as f64));
        }
        let dec = gaps.iter().filter(|(g, d)| g > d).count();
        println!("HEAD positions {} argmax_equal {same} gap_exceeds_max_logit_dev {dec}", hp.len());
    }
}
