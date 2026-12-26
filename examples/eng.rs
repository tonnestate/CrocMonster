//! E1: own Qwen3.6-35B-A3B (qwen35moe) forward pass in Rust, one token at a time, CPU.
//! Reuses tools/gguf.rs (tensor table), tools/vdot.rs (bit-identical Q6_K/IQ3_XXS/IQ2_S x Q8_K dots), tools/iqtables.rs.
//! Graph = llama.cpp src/models/qwen35moe.cpp + ggml-cpu ops (gated_delta_net ops.cpp:10781, quantize_row_q8_K_ref, iq4_xs generic dot).
//!   eng model.gguf tok1,tok2,... [lout.f32]   -> prints top-5 logits per position; optional raw l_out rows (40 x 2048 f32 per position)
#[path = "../tools/gguf.rs"] mod gguf;
#[path = "../tools/vdot.rs"] mod vdot;
#[path = "../tools/iqtables.rs"] mod iqtables;
use std::collections::HashMap;

const D: usize = 2048; const NL: usize = 40; const NE: usize = 256; const KE: usize = 8; const FF: usize = 512;
const HK: usize = 16; const HV: usize = 32; const SD: usize = 128;          // delta net: k-heads, v-heads, head dim
const NH: usize = 16; const NKV: usize = 2; const HD: usize = 256; const NROT: usize = 64; // attention
const EPS: f32 = 1e-6; const NTH: usize = 4;
const KV_IQ4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

extern "C" { fn mmap(a: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8; }

#[derive(Clone, Copy)] struct T { p: *const u8, n0: usize, n1: usize, ty: u32, rb: usize }
unsafe impl Send for T {} unsafe impl Sync for T {}
fn rowbytes(ty: u32, n: usize) -> usize { match ty { 0 => 4 * n, 14 => n / 256 * 210, 18 => n / 256 * 98, 22 => n / 256 * 82, 23 => n / 256 * 136, _ => panic!("type {ty}") } }
impl T {
    fn row(&self, r: usize) -> *const u8 { unsafe { self.p.add(r * self.rb) } }
    fn sub(&self, e: usize) -> T { T { p: unsafe { self.p.add(e * self.n1 * self.rb) }, ..*self } } // expert e of a 3-d tensor
    fn f32s(&self) -> &[f32] { unsafe { std::slice::from_raw_parts(self.p as *const f32, self.n0 * self.n1) } }
}

struct Tabs { g3: [u32; 256], sg: [u64; 128] }

// ---- Q8_K activation (quantize_row_q8_K_ref) ----
fn q8k(x: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; x.len() / 256 * vdot::Q8KB];
    for (b, o) in x.chunks(256).zip(out.chunks_mut(vdot::Q8KB)) {
        let (mut mx, mut amax) = (0f32, 0f32);
        for &v in b { if v.abs() > amax { amax = v.abs(); mx = v; } }
        if amax == 0.0 { continue; }
        let is = -127.0 / mx;
        let mut q = [0i8; 256];
        for j in 0..256 { q[j] = ((is * b[j]).round_ties_even() as i32).min(127) as i8; }
        o[..4].copy_from_slice(&(1.0 / is).to_le_bytes());
        for j in 0..256 { o[4 + j] = q[j] as u8; }
        for j in 0..16 { let s: i32 = q[j * 16..j * 16 + 16].iter().map(|&v| v as i32).sum(); o[260 + 2 * j..262 + 2 * j].copy_from_slice(&(s as i16).to_le_bytes()); }
    }
    out
}

fn iq4xs_dot(nb: usize, x: *const u8, y: *const u8) -> f32 {
    let mut sumf = 0f32;
    unsafe {
        for i in 0..nb {
            let xb = x.add(i * 136); let yb = y.add(i * vdot::Q8KB);
            let d4d8 = vdot::f16(u16::from_le_bytes([*xb, *xb.add(1)])) * f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
            let mut h = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as u32;
            let sl = xb.add(4); let mut qs = xb.add(8); let mut q8 = yb.add(4) as *const i8;
            for ib2 in 0..4 {
                let ls = [(*sl.add(ib2) as u32 & 0xf) | ((h << 4) & 0x30), (*sl.add(ib2) as u32 >> 4) | ((h << 2) & 0x30)];
                h >>= 4;
                for l in ls {
                    let d = d4d8 * (l as i32 - 32) as f32;
                    let (mut s1, mut s2) = (0i32, 0i32);
                    for j in 0..16 { s1 += *q8.add(j) as i32 * KV_IQ4[(*qs.add(j) & 0xf) as usize] as i32; s2 += *q8.add(j + 16) as i32 * KV_IQ4[(*qs.add(j) >> 4) as usize] as i32; }
                    sumf += d * (s1 + s2) as f32;
                    qs = qs.add(16); q8 = q8.add(32);
                }
            }
        }
    }
    sumf
}

/// out[r] = W[r,:] . x for rows r0..r1 (x given as f32 for F32 weights, else as Q8_K blocks)
fn rows(w: &T, xf: &[f32], xq: &[u8], out: &mut [f32], r0: usize, tb: &Tabs) {
    let nb = w.n0 / 256;
    for (k, o) in out.iter_mut().enumerate() {
        let r = r0 + k; let row = w.row(r);
        let mut v = [0f32; 1]; let ys = [xq.as_ptr()];
        unsafe {
            *o = match w.ty {
                0 => { let wr = std::slice::from_raw_parts(row as *const f32, w.n0); let mut s = 0f32; for i in 0..w.n0 { s += wr[i] * xf[i]; } s }
                14 => { vdot::q6k_multi::<1>(nb, row, &ys, &mut v); v[0] }
                18 => { vdot::iq3_multi::<1>(nb, row, &ys, &mut v, &tb.g3, &tb.sg); v[0] }
                22 => { vdot::iq2s_multi::<1>(nb, row, &ys, &mut v, &iqtables::IQ2S_GRID); v[0] }
                23 => iq4xs_dot(nb, row, xq.as_ptr()),
                t => panic!("type {t}"),
            };
        }
    }
}
fn mv(w: &T, x: &[f32], tb: &Tabs) -> Vec<f32> {
    assert_eq!(x.len(), w.n0);
    let xq = if w.ty == 0 { Vec::new() } else { q8k(x) };
    let mut out = vec![0f32; w.n1];
    if w.n1 < 1024 { rows(w, x, &xq, &mut out, 0, tb); return out; }
    let ch = w.n1.div_ceil(NTH);
    std::thread::scope(|s| for (i, o) in out.chunks_mut(ch).enumerate() { let xq = &xq; s.spawn(move || rows(w, x, xq, o, i * ch, tb)); });
    out
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let s: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let sc = 1.0 / ((s / x.len() as f64) as f32 + EPS).sqrt();
    x.iter().zip(w).map(|(&v, &g)| v * sc * g).collect()
}
fn l2(x: &mut [f32]) { let s: f64 = x.iter().map(|&v| (v * v) as f64).sum(); let sc = 1.0 / (s as f32).sqrt().max(EPS); x.iter_mut().for_each(|v| *v *= sc); }
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
fn sigm(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn f16r(x: f32) -> f32 { // round to f16 and back (round to nearest even), as the F16 KV cache / FA query conversion
    let b = x.to_bits(); let s = b & 0x8000_0000; let a = f32::from_bits(b & 0x7fff_ffff);
    if a >= 65520.0 { return f32::from_bits(s | 0x7f80_0000); }
    if a < 6.103515625e-05 { let q = (a / 5.960464477539063e-08).round_ties_even() * 5.960464477539063e-08; return f32::from_bits(s | q.to_bits()); }
    let m = a.to_bits(); let r = (m + 0x0fff + ((m >> 13) & 1)) & !0x1fff; f32::from_bits(s | r)
}
fn deq_q6k(blk: *const u8, y: &mut [f32]) {
    unsafe {
        let ql0 = blk; let qh0 = blk.add(128); let sc0 = blk.add(192) as *const i8; let d = vdot::f16(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        for n in 0..2 {
            let (ql, qh, sc) = (ql0.add(64 * n), qh0.add(32 * n), sc0.add(8 * n));
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((*ql.add(l) & 0xF) | ((*qh.add(l) & 3) << 4)) as i32 - 32;
                let q2 = ((*ql.add(l + 32) & 0xF) | (((*qh.add(l) >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((*ql.add(l) >> 4) | (((*qh.add(l) >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((*ql.add(l + 32) >> 4) | (((*qh.add(l) >> 6) & 3) << 4)) as i32 - 32;
                y[128 * n + l] = d * *sc.add(is) as f32 * q1 as f32;
                y[128 * n + l + 32] = d * *sc.add(is + 2) as f32 * q2 as f32;
                y[128 * n + l + 64] = d * *sc.add(is + 4) as f32 * q3 as f32;
                y[128 * n + l + 96] = d * *sc.add(is + 6) as f32 * q4 as f32;
            }
        }
    }
}

struct M { t: HashMap<String, T> }
impl M {
    fn g(&self, n: &str) -> T { *self.t.get(n).unwrap_or_else(|| panic!("missing {n}")) }
    fn l(&self, il: usize, n: &str) -> T { self.g(&format!("blk.{il}.{n}")) }
}
struct State { conv: Vec<Vec<f32>>, ssm: Vec<Vec<f32>>, k: Vec<Vec<f32>>, v: Vec<Vec<f32>> }

fn delta_layer(m: &M, il: usize, x: &[f32], st: &mut State, tb: &Tabs) -> Vec<f32> {
    let qkv = mv(&m.l(il, "attn_qkv.weight"), x, tb);           // 8192 = q 2048 | k 2048 | v 4096
    let z = mv(&m.l(il, "attn_gate.weight"), x, tb);            // 4096
    let beta = mv(&m.l(il, "ssm_beta.weight"), x, tb);
    let alpha = mv(&m.l(il, "ssm_alpha.weight"), x, tb);
    let (dt, a, cw, nw) = (m.l(il, "ssm_dt.bias"), m.l(il, "ssm_a"), m.l(il, "ssm_conv1d.weight"), m.l(il, "ssm_norm.weight"));
    let (dt, a, cw, nw) = (dt.f32s(), a.f32s(), cw.f32s(), nw.f32s());
    let cs = &mut st.conv[il];                                  // 3 previous qkv rows
    let mut c = vec![0f32; 8192];
    for ch in 0..8192 {
        let mut s = 0f32;
        for k in 0..3 { s += cs[k * 8192 + ch] * cw[ch * 4 + k]; }
        s += qkv[ch] * cw[ch * 4 + 3];
        c[ch] = silu(s);
    }
    cs.copy_within(8192.., 0); cs[2 * 8192..].copy_from_slice(&qkv);
    for h in 0..HK { l2(&mut c[h * SD..(h + 1) * SD]); l2(&mut c[2048 + h * SD..2048 + (h + 1) * SD]); }
    let mut out = vec![0f32; HV * SD];
    let scale = 1.0 / (SD as f32).sqrt();
    for h in 0..HV {
        let ab = alpha[h] + dt[h];
        let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
        let g = (sp * a[h]).exp(); let b = sigm(beta[h]);
        let (q, k, v) = (&c[(h % HK) * SD..][..SD], &c[2048 + (h % HK) * SD..][..SD], &c[4096 + h * SD..][..SD]);
        let s = &mut st.ssm[il][h * SD * SD..(h + 1) * SD * SD]; // s[j*SD+i] = S[i][j]
        s.iter_mut().for_each(|e| *e *= g);
        let mut dl = [0f32; SD];
        for j in 0..SD { let r = &s[j * SD..][..SD]; let mut sum = 0f32; for i in 0..SD { sum += r[i] * k[i]; } dl[j] = (v[j] - sum) * b; }
        for j in 0..SD { let r = &mut s[j * SD..][..SD]; for i in 0..SD { r[i] += k[i] * dl[j]; } }
        for j in 0..SD { let r = &s[j * SD..][..SD]; let mut sum = 0f32; for i in 0..SD { sum += r[i] * q[i]; } out[h * SD + j] = sum * scale; }
        let o = rms(&out[h * SD..(h + 1) * SD], nw);
        for j in 0..SD { out[h * SD + j] = o[j] * silu(z[h * SD + j]); }
    }
    mv(&m.l(il, "ssm_out.weight"), &out, tb)
}

fn attn_layer(m: &M, il: usize, x: &[f32], pos: usize, st: &mut State, tb: &Tabs) -> Vec<f32> {
    let qf = mv(&m.l(il, "attn_q.weight"), x, tb);              // per head: 256 q | 256 gate
    let kf = mv(&m.l(il, "attn_k.weight"), x, tb);
    let vf = mv(&m.l(il, "attn_v.weight"), x, tb);
    let (qn, kn) = (m.l(il, "attn_q_norm.weight"), m.l(il, "attn_k_norm.weight"));
    let theta_scale = 10000000f32.powf(-2.0 / NROT as f32);
    let rope = |v: &mut [f32]| { let mut th = pos as f32; for i in 0..NROT / 2 { let (s, c) = th.sin_cos(); let (a, b) = (v[i], v[i + NROT / 2]); v[i] = a * c - b * s; v[i + NROT / 2] = a * s + b * c; th *= theta_scale; } };
    let mut q = vec![0f32; NH * HD];
    for h in 0..NH { let mut r = rms(&qf[h * 2 * HD..h * 2 * HD + HD], qn.f32s()); rope(&mut r); q[h * HD..(h + 1) * HD].copy_from_slice(&r); }
    let ai = il / 4;
    for h in 0..NKV {
        let mut r = rms(&kf[h * HD..(h + 1) * HD], kn.f32s()); rope(&mut r);
        st.k[ai].extend(r.iter().map(|&v| f16r(v))); st.v[ai].extend(vf[h * HD..(h + 1) * HD].iter().map(|&v| f16r(v)));
    }
    let n = pos + 1; let mut o = vec![0f32; NH * HD];
    for h in 0..NH {
        let kh = h / (NH / NKV);
        let qh = &q[h * HD..(h + 1) * HD]; // tiled FA (ops.cpp:8741) keeps Q in F32; K/V come from the F16 cache
        let sc: Vec<f32> = (0..n).map(|t| { let k = &st.k[ai][(t * NKV + kh) * HD..][..HD]; qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 16.0 }).collect();
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect(); let z: f32 = e.iter().sum();
        for t in 0..n { let v = &st.v[ai][(t * NKV + kh) * HD..][..HD]; for j in 0..HD { o[h * HD + j] += e[t] / z * v[j]; } }
        for j in 0..HD { o[h * HD + j] *= sigm(qf[h * 2 * HD + HD + j]); }
    }
    mv(&m.l(il, "attn_output.weight"), &o, tb)
}

fn moe(m: &M, il: usize, x: &[f32], tb: &Tabs) -> Vec<f32> {
    let lg = mv(&m.l(il, "ffn_gate_inp.weight"), x, tb);
    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect(); let z: f32 = e.iter().sum();
    let p: Vec<f32> = e.iter().map(|v| v / z).collect();
    let mut idx: Vec<usize> = (0..NE).collect(); idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
    let top = &idx[..KE];
    if std::env::var("ENG_TOPK").is_ok() { let mut t = top.to_vec(); t.sort(); eprintln!("TOPK {il} gap {:.2e} {}", p[idx[KE - 1]] - p[idx[KE]], t.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")); }
    let ws: f32 = top.iter().map(|&i| p[i]).sum();
    let (gt, ut, dt) = (m.l(il, "ffn_gate_exps.weight"), m.l(il, "ffn_up_exps.weight"), m.l(il, "ffn_down_exps.weight"));
    let xq = q8k(x);
    let outs: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = top.iter().map(|&ei| { let xq = &xq; s.spawn(move || {
            let (g, u, d) = (gt.sub(ei), ut.sub(ei), dt.sub(ei));
            let (mut gv, mut uv) = (vec![0f32; FF], vec![0f32; FF]);
            rows(&g, x, xq, &mut gv, 0, tb); rows(&u, x, xq, &mut uv, 0, tb);
            let h: Vec<f32> = gv.iter().zip(&uv).map(|(&a, &b)| silu(a) * b).collect();
            let hq = q8k(&h); let mut o = vec![0f32; D]; rows(&d, &h, &hq, &mut o, 0, tb); o }) }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut y = vec![0f32; D];
    for (k, &ei) in top.iter().enumerate() { let w = p[ei] / ws; for j in 0..D { y[j] += outs[k][j] * w; } }
    let g = mv(&m.l(il, "ffn_gate_shexp.weight"), x, tb); let u = mv(&m.l(il, "ffn_up_shexp.weight"), x, tb);
    let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    let sh = mv(&m.l(il, "ffn_down_shexp.weight"), &h, tb);
    let sg = sigm(m.l(il, "ffn_gate_inp_shexp.weight").f32s().iter().zip(x).map(|(a, b)| a * b).sum());
    for j in 0..D { y[j] += sh[j] * sg; }
    y
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = &a[1];
    let toks: Vec<usize> = a[2].split(',').map(|s| s.parse().unwrap()).collect();
    let mut dump = a.get(3).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let (_, infos, base) = gguf::infos(path);
    let f = std::fs::File::open(path).unwrap(); let len = f.metadata().unwrap().len() as usize;
    use std::os::fd::AsRawFd;
    let mp = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) }; assert!(mp as isize != -1, "mmap");
    let t = infos.into_iter().map(|(n, d, ty, off)| { let n0 = d[0] as usize; let n1 = d.get(1).copied().unwrap_or(1) as usize;
        (n, T { p: unsafe { mp.add((base + off) as usize) }, n0, n1, ty, rb: rowbytes(ty, n0) }) }).collect();
    let m = M { t };
    let ks = &iqtables::KSIGNS_IQ2XS;
    let tb = Tabs { g3: iqtables::IQ3XXS_GRID, sg: std::array::from_fn(|k| (0..8).fold(0u64, |a, j| a | (if (ks[k] >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j))) };
    let mut st = State { conv: vec![vec![0f32; 3 * 8192]; NL], ssm: vec![vec![0f32; HV * SD * SD]; NL], k: vec![Vec::new(); NL / 4], v: vec![Vec::new(); NL / 4] };
    let (emb, on, ow) = (m.g("token_embd.weight"), m.g("output_norm.weight"), m.g("output.weight"));
    for (pos, &tok) in toks.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let mut x = vec![0f32; D];
        for b in 0..D / 256 { deq_q6k(unsafe { emb.row(tok).add(b * 210) }, &mut x[b * 256..(b + 1) * 256]); }
        for il in 0..NL {
            let h = rms(&x, m.l(il, "attn_norm.weight").f32s());
            let a = if (il + 1) % 4 != 0 { delta_layer(&m, il, &h, &mut st, &tb) } else { attn_layer(&m, il, &h, pos, &mut st, &tb) };
            for j in 0..D { x[j] += a[j]; }
            let h = rms(&x, m.l(il, "post_attention_norm.weight").f32s());
            let f = moe(&m, il, &h, &tb);
            for j in 0..D { x[j] += f[j]; }
            if let Some(w) = dump.as_mut() { use std::io::Write; for v in &x { w.write_all(&v.to_le_bytes()).unwrap(); } }
        }
        let lg = mv(&ow, &rms(&x, on.f32s()), &tb);
        let mut idx: Vec<usize> = (0..lg.len()).collect(); idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
        let mx = lg[idx[0]]; let lz = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() as f32 + mx;
        let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.4}", lg[i] - lz)).collect();
        println!("pos {pos} tok {tok} top5 {} ({:.2}s)", top.join(" "), t0.elapsed().as_secs_f32());
    }
}
