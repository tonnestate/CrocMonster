//! E1-32 weight lab: compare GGUF expert weights with the original BF16 weights (range-downloaded from HF) and requantize.
//!   wq cmp model.gguf layer gateup.bf16 down.bf16 [hdump.f32]
//! Error metric: relative output error tr(dW H dW^T)/tr(W H W^T); H = I (weight MSE) or H = X^T X from routed hidden states.
#[path = "../runtime/src/gguf.rs"] mod gguf;
#[path = "../runtime/src/iqtables.rs"] mod iqtables;
use std::io::{Read, Seek, SeekFrom};
const KV: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
fn f16(h: u16) -> f32 { // IEEE half -> f32
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let v = if e == 0 { (m as f32) * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { f32::from_bits(((e + 112) << 23) | (m << 13)) };
    if s == 1 { -v } else { v } }
fn f2h(x: f32) -> u16 { // f32 -> half, round to nearest even (normal range is enough for scales)
    let b = x.to_bits(); let s = ((b >> 16) & 0x8000) as u16; let a = x.abs(); if a < 6.103515625e-5 { let q = a / 5.9604645e-8; let r = q.round(); let r = if (q - q.floor() - 0.5).abs() < 1e-6 { 2. * (q / 2.).round() } else { r }; return s | r as u16; }
    let e = ((b >> 23) & 255) as i32 - 127 + 15; let m = b & 0x7fffff; let mut h = ((e as u32) << 10) | (m >> 13);
    let r = m & 0x1fff; if r > 0x1000 || (r == 0x1000 && (h & 1) == 1) { h += 1; } s | h as u16 }
fn bf(b: &[u8]) -> Vec<f32> { b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() }
fn deq_iq4xs(b: &[u8], y: &mut [f32]) {
    let d = f16(u16::from_le_bytes([b[0], b[1]])); let sh = u16::from_le_bytes([b[2], b[3]]); let (sl, qs) = (&b[4..8], &b[8..136]);
    for ib in 0..8 { let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 15) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4); let dl = d * (ls - 32) as f32;
        for j in 0..16 { let q = qs[ib * 16 + j]; y[ib * 32 + j] = dl * KV[(q & 15) as usize]; y[ib * 32 + j + 16] = dl * KV[(q >> 4) as usize]; } } }
fn deq_iq3s(b: &[u8], y: &mut [f32]) {
    let d = f16(u16::from_le_bytes([b[0], b[1]])); let (qs, qh, sg, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    let g = |i: usize, j: usize| ((iqtables::IQ3S_GRID[i] >> (8 * j)) & 255) as f32;
    for ib in 0..8 { let db = d * (1 + 2 * ((sc[ib / 2] >> (4 * (ib % 2))) & 15) as i32) as f32; let h = qh[ib] as usize;
        for l in 0..4 { let i1 = qs[ib * 8 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256); let i2 = qs[ib * 8 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
            let s = sg[ib * 4 + l];
            for j in 0..4 { let o = ib * 32 + l * 8; y[o + j] = db * g(i1, j) * if s & (1 << j) != 0 { -1. } else { 1. };
                y[o + j + 4] = db * g(i2, j) * if s & (1 << (j + 4)) != 0 { -1. } else { 1. }; } } } }
fn deq_q6k(b: &[u8], y: &mut [f32]) {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]); let d = f16(u16::from_le_bytes([b[208], b[209]]));
    for n in 0..2 { let (ql, qh, sc, y) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..], &mut y[128 * n..]);
        for l in 0..32 { let is = l / 16;
            let q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) as i32 - 32; let q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32; let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[l] = d * (sc[is] as i8) as f32 * q1 as f32; y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32; y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32; } } }
fn deq_q80(b: &[u8], y: &mut [f32]) { for k in 0..8 { let q = &b[k * 34..]; let d = f16(u16::from_le_bytes([q[0], q[1]])); for j in 0..32 { y[k * 32 + j] = d * (q[2 + j] as i8) as f32; } } }
fn deq_row(ty: u32, b: &[u8], n: usize) -> Vec<f32> { let mut y = vec![0f32; n];
    let (bs, f): (usize, fn(&[u8], &mut [f32])) = match ty { 23 => (136, deq_iq4xs), 21 => (110, deq_iq3s), 14 => (210, deq_q6k), 8 => (272, deq_q80), _ => panic!("type {ty}") };
    for k in 0..n / 256 { f(&b[k * bs..(k + 1) * bs], &mut y[k * 256..(k + 1) * 256]); } y }
fn rowbytes(ty: u32, n: usize) -> usize { n / 256 * match ty { 23 => 136, 21 => 110, 14 => 210, _ => panic!() } }
/// best IQ4_NL scale for one 32-block under importance weights q (scale search as in ggml quantize_row_iq4_nl_impl, ntry 7)
fn best_scale(x: &[f32], q: &[f32]) -> f32 {
    let (mut amax, mut mx) = (0f32, 0f32); for &v in x { if v.abs() > amax { amax = v.abs(); mx = v; } } if amax < 1e-30 { return 0.; }
    let (mut best, mut ds) = (f32::INFINITY, 0f32);
    for t in -7..=7 { let id = (t as f32 * 0.1 + KV[0]) / mx; let (mut sqx, mut sq2) = (0f32, 0f32);
        for (&v, &w) in x.iter().zip(q) { let k = near(id * v); sqx += w * KV[k] * v; sq2 += w * KV[k] * KV[k]; }
        if sq2 > 0. { let d = sqx / sq2; let e: f32 = x.iter().zip(q).map(|(&v, &w)| { let r = v - d * KV[near(v / d)]; w * r * r }).sum(); if e < best { best = e; ds = d; } } }
    ds }
fn near(v: f32) -> usize { const M: [f32; 15] = [-115.5, -93.5, -74., -57., -42., -28.5, -16., -4.5, 7., 19., 31.5, 45.5, 61., 79., 101.]; M.iter().filter(|&&m| v > m).count() }
/// superblock scale quantization (ggml IQ4_XS): d = -max/32, ls = clamp(round(s/d), -32, 31)
fn sb_scales(s: &[f32; 8]) -> (f32, [i32; 8]) { let mut m = 0f32; for &v in s { if v.abs() > m.abs() { m = v; } }
    let d = f16(f2h(-m / 32.)); let mut l = [0i32; 8]; if d != 0. { for i in 0..8 { l[i] = ((s[i] / d).round() as i32).clamp(-32, 31); } } (d, l) }
/// RTN (no error feedback) IQ4_XS of one row with importance q
fn rtn_iq4(x: &[f32], q: &[f32]) -> Vec<f32> { let mut y = vec![0f32; x.len()];
    for sb in 0..x.len() / 256 { let mut s = [0f32; 8]; for ib in 0..8 { let o = sb * 256 + ib * 32; s[ib] = best_scale(&x[o..o + 32], &q[o..o + 32]); }
        let (d, l) = sb_scales(&s); for ib in 0..8 { let dl = d * l[ib] as f32; for j in 0..32 { let o = sb * 256 + ib * 32 + j; y[o] = if dl != 0. { dl * KV[near(x[o] / dl)] } else { 0. }; } } } y }
/// GPTQ into the IQ4_XS grid for a block of rows W (r x n, row-major) with Hessian H (n x n): column order, lazy scales per 256-superblock
fn gptq_iq4(w: &mut [f32], r: usize, n: usize, h: &[f64]) -> Vec<f32> { gptq_iq4b(w, r, n, h).0 }
/// GPTQ into IQ4_XS, also returning the packed IQ4_XS rows (136 bytes per 256)
fn gptq_iq4b(w: &mut [f32], r: usize, n: usize, h: &[f64]) -> (Vec<f32>, Vec<u8>) {
    let (mut dd, mut ll, mut ix) = (vec![0f32; r * n / 256], vec![0i32; r * n / 32], vec![0u8; r * n]);
    // Hinv upper Cholesky U with H^-1 = U^T U (GPTQ): H + damp, invert, Cholesky of the inverse
    let mut a = h.to_vec(); let damp = 0.01 * (0..n).map(|i| a[i * n + i]).sum::<f64>() / n as f64; for i in 0..n { a[i * n + i] += damp; }
    let inv = spd_inv(&a, n); let u = chol_upper(&inv, n);
    let mut q = vec![0f32; r * n]; let imp: Vec<f32> = (0..n).map(|i| h[i * n + i] as f32 + 1e-8).collect();
    let mut dl = vec![0f32; r * 8];
    for c in 0..n {
        if c % 256 == 0 { for row in 0..r { let x = &w[row * n + c..row * n + c + 256]; let mut s = [0f32; 8];
            for ib in 0..8 { s[ib] = best_scale(&x[ib * 32..ib * 32 + 32], &imp[c + ib * 32..c + ib * 32 + 32]); }
            let (d, l) = sb_scales(&s); dd[row * n / 256 + c / 256] = d; for ib in 0..8 { dl[row * 8 + ib] = d * l[ib] as f32; ll[row * n / 32 + c / 32 + ib] = l[ib]; } } }
        let ucc = u[c * n + c];
        for row in 0..r { let x = w[row * n + c]; let s = dl[row * 8 + (c % 256) / 32]; let k = if s != 0. { near(x / s) } else { 8 }; let qv = if s != 0. { s * KV[k] } else { 0. }; ix[row * n + c] = k as u8;
            q[row * n + c] = qv; let e = ((x - qv) as f64) / ucc;
            for j in c + 1..n { w[row * n + j] -= (e * u[c * n + j]) as f32; } }
    }
    (q, pack_iq4(r, n, &dd, &ll, &ix)) }
fn pack_iq4(r: usize, n: usize, dd: &[f32], ll: &[i32], ix: &[u8]) -> Vec<u8> { let mut o = Vec::with_capacity(r * n / 256 * 136);
    for row in 0..r { for sb in 0..n / 256 { o.extend(f2h(dd[row * n / 256 + sb]).to_le_bytes()); let (mut sh, mut sl) = (0u16, [0u8; 4]);
        for ib in 0..8 { let ls = (ll[row * n / 32 + sb * 8 + ib] + 32) as u16; sl[ib / 2] |= ((ls & 15) as u8) << (4 * (ib % 2)); sh |= ((ls >> 4) & 3) << (2 * ib); }
        o.extend(sh.to_le_bytes()); o.extend(sl);
        for ib in 0..8 { let b = row * n + sb * 256 + ib * 32; for j in 0..16 { o.push(ix[b + j] | (ix[b + j + 16] << 4)); } } } } o }
fn chol_lower(a: &[f64], n: usize) -> Vec<f64> { let mut l = vec![0f64; n * n];
    for i in 0..n { for j in 0..=i { let mut s = a[i * n + j]; for k in 0..j { s -= l[i * n + k] * l[j * n + k]; }
        if i == j { l[i * n + i] = s.max(1e-12).sqrt(); } else { l[i * n + j] = s / l[j * n + j]; } } } l }
fn spd_inv(a: &[f64], n: usize) -> Vec<f64> { let l = chol_lower(a, n); // inv = L^-T L^-1
    let mut li = vec![0f64; n * n]; for i in 0..n { li[i * n + i] = 1. / l[i * n + i]; for j in 0..i { let mut s = 0.; for k in j..i { s -= l[i * n + k] * li[k * n + j]; } li[i * n + j] = s / l[i * n + i]; } }
    let mut r = vec![0f64; n * n]; for i in 0..n { for j in 0..=i { let mut s = 0.; for k in i..n { s += li[k * n + i] * li[k * n + j]; } r[i * n + j] = s; r[j * n + i] = s; } } r }
fn chol_upper(a: &[f64], n: usize) -> Vec<f64> { let l = chol_lower(a, n); let mut u = vec![0f64; n * n]; for i in 0..n { for j in 0..=i { u[j * n + i] = l[i * n + j]; } } u }
/// relative error tr(dW H dW^T)/tr(W H W^T) over rows (H None = identity)
fn relerr(w: &[f32], q: &[f32], n: usize, h: Option<&[f64]>) -> (f64, f64) { let (mut e, mut s) = (0f64, 0f64);
    for (wr, qr) in w.chunks(n).zip(q.chunks(n)) { match h { None => { for (a, b) in wr.iter().zip(qr) { e += ((a - b) as f64).powi(2); s += (*a as f64).powi(2); } }
        Some(h) => { let d: Vec<f64> = wr.iter().zip(qr).map(|(a, b)| (a - b) as f64).collect();
            for i in 0..n { let (mut hd, mut hw) = (0f64, 0f64); for j in 0..n { hd += h[i * n + j] * d[j]; hw += h[i * n + j] * wr[j] as f64; } e += d[i] * hd; s += wr[i] as f64 * hw; } } } }
    (e, s) }
struct Rd(std::fs::File);
impl Rd { fn open(p: &str) -> Rd { Rd(std::fs::File::open(p).unwrap()) }
    fn bytes(&self, off: u64, n: usize) -> Vec<u8> { use std::os::unix::fs::FileExt; let mut b = vec![0u8; n]; self.0.read_exact_at(&mut b, off).unwrap(); b }
    fn bf(&self, i: usize, j: usize) -> Vec<f32> { bf(&self.bytes(2 * i as u64, 2 * (j - i))) } }
/// GGUF tensor by name: (type, absolute offset); expert e of a [n, r, 256] tensor = bytes off + e*r*rowbytes .. + r*rowbytes
fn tensor(path: &str, nm: &str) -> (u32, u64) { let (_r, inf, base) = gguf::infos(path); let t = inf.iter().find(|t| t.0 == nm).unwrap_or_else(|| panic!("{nm}")); (t.2, base + t.3) }
fn main() { if std::env::args().nth(1).as_deref() == Some("timing") { return timing(); } if std::env::args().nth(1).as_deref() == Some("rqprof") { return rqprof(); }
    if std::env::args().nth(1).as_deref() == Some("types") { let p = std::env::args().nth(2).unwrap(); let (_r, inf, _b) = gguf::infos(&p); let mut m: std::collections::BTreeMap<String, std::collections::BTreeMap<u32, usize>> = Default::default();
        for t in &inf { let k: String = t.0.split('.').filter(|s| s.parse::<usize>().is_err()).collect::<Vec<_>>().join("."); *m.entry(k).or_default().entry(t.2).or_default() += 1; } for (k, v) in m { println!("{k}: {v:?}"); } return; }
    if std::env::args().nth(1).as_deref() == Some("selftest") { return selftest(); }
    if std::env::args().nth(1).as_deref() == Some("build") { return build_mode(&std::env::args().collect::<Vec<_>>()); }
    if std::env::args().nth(1).as_deref() == Some("usage") { return usage_mode(&std::env::args().collect::<Vec<_>>()); }
    if std::env::args().nth(1).as_deref() == Some("fixkv") { return fixkv_mode(&std::env::args().collect::<Vec<_>>()); }
    if std::env::args().nth(1).as_deref() == Some("dgerr") { return dgerr_mode(&std::env::args().collect::<Vec<_>>()); }
    if std::env::args().nth(1).as_deref() == Some("tdown") { return tdown_mode(&std::env::args().collect::<Vec<_>>()); }
    if std::env::args().nth(1).as_deref() == Some("hicmp") { return hicmp_mode(&std::env::args().collect::<Vec<_>>()); }
    if std::env::args().nth(1).as_deref() == Some("gptq") { return gptq_mode(&std::env::args().collect::<Vec<_>>()); }
    let a: Vec<String> = std::env::args().collect();
    let (path, il) = (&a[2], a[3].parse::<usize>().unwrap());
    let gf = Rd::open(path);
    let get = |nm: &str| -> (u32, Box<dyn Fn(usize, usize, usize) -> Vec<u8> + '_>) { let (ty, off) = tensor(path, nm); let g = &gf; (ty, Box::new(move |e: usize, r: usize, rb: usize| g.bytes(off + (e * r * rb) as u64, r * rb))) };
    let (gub, dnb) = (Rd::open(&a[4]), Rd::open(&a[5])); let gu = |i: usize, j: usize| gub.bf(i, j); let dn = |i: usize, j: usize| dnb.bf(i, j);
    let ne: usize = std::env::var("WQ_NE").ok().and_then(|v| v.parse().ok()).unwrap_or(16); // experts to test
    let hfile = a.get(6).map(|p| std::fs::read(p).unwrap());
    for (nm, off) in [("ffn_gate_exps", 0usize), ("ffn_up_exps", 512)] {
        let (ty, b) = get(&format!("blk.{il}.{nm}.weight")); let rb = rowbytes(ty, 2048);
        let (mut eu, mut er, mut es, mut eg) = (0f64, 0f64, 0f64, 0f64); let mut sg = 0f64;
        for e in 0..ne { let w: Vec<f32> = gu((e * 1024 + off) * 2048, (e * 1024 + off + 512) * 2048); let b = b(e, 512, rb);
            let qg: Vec<f32> = (0..512).flat_map(|r| deq_row(ty, &b[r * rb..(r + 1) * rb], 2048)).collect();
            let ones = vec![1f32; 2048]; let qr: Vec<f32> = w.chunks(2048).flat_map(|x| rtn_iq4(x, &ones)).collect();
            let (x, y) = relerr(&w, &qg, 2048, None); eu += x; es += y; er += relerr(&w, &qr, 2048, None).0;
            if e == 0 && hfile.is_none() { let mut wc = w.clone(); let h: Vec<f64> = (0..2048 * 2048).map(|i| if i % 2049 == 0 { 1. } else { 0. }).collect(); let (qq, pk) = gptq_iq4b(&mut wc, 512, 2048, &h); let dq: Vec<f32> = pk.chunks(rowbytes(23, 2048)).flat_map(|b| deq_row(23, b, 2048)).collect(); let mm = dq.iter().zip(&qq).filter(|(a, b)| a.to_bits() != b.to_bits()).count(); println!("PACKCHECK mismatches {mm} of {}", qq.len()); let lut = iq3s_lut(); let mut u = vec![0f64; 2048 * 2048]; for i in 0..2048 { u[i * 2049] = 1.; } let mut w3 = w.clone(); let p3 = gptq3_pack(&mut w3, 512, 2048, &u, &vec![1f32; 2048], &lut); let d3: Vec<f32> = p3.chunks(rowbytes(21, 2048)).flat_map(|b| deq_row(21, b, 2048)).collect(); let (a3, b3) = relerr(&w, &d3, 2048, None); println!("RTN-IQ3_S(ours, e0) rel weight MSE {:.5}", a3 / b3); eg += relerr(&w, &qq, 2048, None).0; sg += relerr(&w, &qq, 2048, None).1; }
        }
        println!("L{il} {nm} type {ty}: rel weight MSE unsloth {:.5}  RTN-IQ4_XS(ours) {:.5}  GPTQ(H=I,e0) {:.5}", eu / es, er / es, if sg > 0. { eg / sg } else { f64::NAN });
    }
    let (ty, b) = get(&format!("blk.{il}.ffn_down_exps.weight")); let rb = rowbytes(ty, 512); let (mut eu, mut er, mut es) = (0f64, 0f64, 0f64);
    for e in 0..ne { let w = dn(e * 2048 * 512, (e + 1) * 2048 * 512); let b = b(e, 2048, rb); let qg: Vec<f32> = (0..2048).flat_map(|r| deq_row(ty, &b[r * rb..(r + 1) * rb], 512)).collect();
        let ones = vec![1f32; 512]; let qr: Vec<f32> = w.chunks(512).flat_map(|x| rtn_iq4(x, &ones)).collect();
        let (x, y) = relerr(&w, &qg, 512, None); eu += x; es += y; er += relerr(&w, &qr, 512, None).0; }
    println!("L{il} ffn_down_exps type {ty}: rel weight MSE unsloth {:.5}  RTN-IQ4_XS(ours) {:.5}", eu / es, er / es);
}
/// `wq gptq model.gguf layer gateup.bf16 down.bf16 router.bf16 hdump.f32`: per expert, H = sum g^2 x x^T from routed MoE inputs (first 80 % of the
/// dumped tokens), eval on the last 20 %: relative output error of unsloth, RTN-IQ4_XS (imatrix diag) and GPTQ-IQ4_XS, for gate, up and down.
fn gptq_mode(a: &[String]) {
    let (path, il) = (&a[2], a[3].parse::<usize>().unwrap());
    let gf = Rd::open(path);
    let get = |nm: &str| -> (u32, Box<dyn Fn(usize, usize, usize) -> Vec<u8> + '_>) { let (ty, off) = tensor(path, nm); let g = &gf; (ty, Box::new(move |e: usize, r: usize, rb: usize| g.bytes(off + (e * r * rb) as u64, r * rb))) };
    let (gub, dnb) = (Rd::open(&a[4]), Rd::open(&a[5])); let rt = bf(&std::fs::read(&a[6]).unwrap());
    let hd: Vec<f32> = std::fs::read(&a[7]).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (d, nt) = (2048usize, hd.len() / 2048); let ntr = nt * 4 / 5; println!("tokens {nt} (train {ntr})");
    // routing: softmax over 256, top-8, renormalized
    let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); 256];
    for t in 0..nt { let x = &hd[t * d..(t + 1) * d]; let lg: Vec<f32> = (0..256).map(|e| rt[e * d..(e + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum()).collect();
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let p: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
        let mut idx: Vec<usize> = (0..256).collect(); idx.sort_by(|&i, &j| p[j].partial_cmp(&p[i]).unwrap()); let ws: f32 = idx[..8].iter().map(|&i| p[i]).sum();
        for &e in &idx[..8] { routed[e].push((t, p[e] / ws)); } }
    let mut order: Vec<usize> = (0..256).collect(); order.sort_by_key(|&e| std::cmp::Reverse(routed[e].len()));
    println!("tokens per expert: max {} median {} min {}", routed[order[0]].len(), routed[order[128]].len(), routed[order[255]].len());
    let ne: usize = std::env::var("WQ_NE").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let hess = |rows: &[Vec<f32>], ws: &[f32], n: usize| -> Vec<f64> { let mut h = vec![0f64; n * n];
        for (x, &g) in rows.iter().zip(ws) { let g2 = (g * g) as f64; for i in 0..n { let xi = x[i] as f64 * g2; for j in 0..=i { h[i * n + j] += xi * x[j] as f64; } } }
        for i in 0..n { for j in 0..i { h[j * n + i] = h[i * n + j]; } } h };
    let (tg, bg) = get(&format!("blk.{il}.ffn_gate_exps.weight")); let (tu, bu) = get(&format!("blk.{il}.ffn_up_exps.weight")); let (tdn, bdn) = get(&format!("blk.{il}.ffn_down_exps.weight"));
    let mut tot = [[0f64; 7]; 3]; let mut otot = [0f64; 11]; let dmp: f64 = envf("WQ_DAMP", 1.0); let lwm = std::env::var("WQ_DAMP").map(|v| v == "lw").unwrap_or(false); let shr: f64 = std::env::var("WQ_SHRINK").ok().and_then(|v| v.parse().ok()).unwrap_or(0.); let mut oden = 0f64; let lut = iq3s_lut(); let mut den = [0f64; 3];
    for &e in order.iter().step_by(256 / ne).take(ne) { // spread over the token-count ranking (frequent ... rare experts)
        let (tr, ev): (Vec<_>, Vec<_>) = routed[e].iter().partition(|&&(t, _)| t < ntr);
        let xs = |v: &[&(usize, f32)]| -> (Vec<Vec<f32>>, Vec<f32>) { (v.iter().map(|&&(t, _)| hd[t * d..(t + 1) * d].to_vec()).collect(), v.iter().map(|&&(_, g)| g).collect()) };
        let (xtr, gtr) = xs(&tr); let (xev, gev) = xs(&ev); if xev.is_empty() || xtr.len() < 8 { println!("expert {e}: too few tokens ({}/{})", xtr.len(), xev.len()); continue; }
        let (htr, hev) = (hess(&xtr, &gtr, d), hess(&xev, &gev, d));
        let wg = gub.bf(e * 1024 * d, (e * 1024 + 512) * d); let wu = gub.bf((e * 1024 + 512) * d, (e + 1) * 1024 * d);
        let wd = dnb.bf(e * 2048 * 512, (e + 1) * 2048 * 512);
        let act = |x: &[f32]| -> Vec<f32> { (0..512).map(|r| { let g: f32 = wg[r * d..(r + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum(); let u: f32 = wu[r * d..(r + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum(); g / (1. + (-g).exp()) * u }).collect() };
        let atr: Vec<Vec<f32>> = xtr.iter().map(|x| act(x)).collect(); let aev: Vec<Vec<f32>> = xev.iter().map(|x| act(x)).collect();
        let (hdtr, hdev) = (hess(&atr, &gtr, 512), hess(&aev, &gev, 512));
        let mut line = format!("expert {e} tok {}/{}:", xtr.len(), xev.len()); let mut mats: Vec<[Vec<f32>; 7]> = Vec::new();
        for (k, (w, ty, b, n, r, ht, he)) in [(&wg, tg, &bg, d, 512usize, &htr, &hev), (&wu, tu, &bu, d, 512, &htr, &hev), (&wd, tdn, &bdn, 512, 2048, &hdtr, &hdev)].into_iter().enumerate() {
            let rb = rowbytes(ty, n); let bb = b(e, r, rb); let qu: Vec<f32> = (0..r).flat_map(|i| deq_row(ty, &bb[i * rb..(i + 1) * rb], n)).collect();
            let imp: Vec<f32> = (0..n).map(|i| ht[i * n + i] as f32 + 1e-8).collect(); let qr: Vec<f32> = w.chunks(n).flat_map(|x| rtn_iq4(x, &imp)).collect();
            let mut hh = ht.to_vec(); shrink(&mut hh, n, shr); let dk = if lwm { lw_damp(if k < 2 { &xtr } else { &atr }, &gtr, ht, n) } else { dmp }; eprintln!("lw k{k} damp {dk:.3}"); damp(&mut hh, n, dk); let uu = hinv_upper(&hh, n); let mut wc = w.to_vec(); let mut pkg = gptq_pack(&mut wc, r, n, &uu, &imp); let qg: Vec<f32> = pkg.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect(); let trq = std::time::Instant::now(); requant_iq4(&mut pkg, w, r, n, &hh, std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(4)); let qrq: Vec<f32> = pkg.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect(); let mut pao = gptq_pack_ao(w, r, n, &hh, &imp); requant_iq4(&mut pao, w, r, n, &hh, std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(4)); let qao: Vec<f32> = pao.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect(); eprintln!("rq {:.1}s", trq.elapsed().as_secs_f64());
            let (q3, q3rq): (Vec<f32>, Vec<f32>) = if k < 2 { let mut w3 = w.to_vec(); let mut p3 = gptq3_pack(&mut w3, r, n, &uu, &imp, &lut); let a = p3.chunks(rowbytes(21, n)).flat_map(|b| deq_row(21, b, n)).collect(); requant_iq3(&mut p3, w, r, n, &hh, &lut, std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(4)); (a, p3.chunks(rowbytes(21, n)).flat_map(|b| deq_row(21, b, n)).collect()) } else { (qg.clone(), qrq.clone()) }; let q3ao: Vec<f32> = if k < 2 { let mut p = gptq3_pack_ao(w, r, n, &hh, &imp, &lut); requant_iq3(&mut p, w, r, n, &hh, &lut, std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(4)); p.chunks(rowbytes(21, n)).flat_map(|b| deq_row(21, b, n)).collect() } else { qao.clone() };
            let s = relerr(w, w, n, Some(he)).1; den[k] += s;
            for (j, q) in [&qu, &qr, &qg, &q3, &qrq, &q3rq, &qao].into_iter().enumerate() { let v = relerr(w, q, n, Some(he)).0; tot[k][j] += v; line += &format!(" {}", if j == 0 { format!("[{}] u{ty} {:.4}", ["gate", "up", "down"][k], v / s) } else { format!("{:.4}", v / s) }); }
            mats.push([qu.clone(), qg.clone(), qrq.clone(), q3rq.clone(), qao.clone(), qr.clone(), q3ao.clone()]);
        }
        println!("{line}");
        // E1-35b: asymmetric down (GPTAQ objective inside the expert): input a~ from the quantized gate/up, target W_d a(BF16)
        let actq = |mg: &[f32], mu: &[f32], x: &[f32]| -> Vec<f32> { (0..512).map(|r| { let g: f32 = mg[r * d..(r + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum(); let u: f32 = mu[r * d..(r + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum(); g / (1. + (-g).exp()) * u }).collect() };
        let asym = |mi: usize| -> Vec<f32> { let aq: Vec<Vec<f32>> = xtr.iter().map(|x| actq(&mats[0][mi], &mats[1][mi], x)).collect(); let mut ht2 = hess(&aq, &gtr, 512); let mut cm = vec![0f64; 512 * 512];
        for ((q, a), &g) in aq.iter().zip(&atr).zip(&gtr) { let g2 = (g * g) as f64; for i in 0..512 { let qi = q[i] as f64 * g2; for j in 0..512 { cm[i * 512 + j] += qi * (q[j] - a[j]) as f64; } } }
        let imp2: Vec<f32> = (0..512).map(|i| ht2[i * 512 + i] as f32 + 1e-8).collect(); shrink(&mut ht2, 512, shr); damp(&mut ht2, 512, dmp); let u2 = hinv_upper(&ht2, 512); let mut wdc = wd.clone(); let mut pa = gptq_pack(&mut wdc, 2048, 512, &u2, &imp2);
        requant_iq4c(&mut pa, &wd, 2048, 512, &ht2, Some(&cm), std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(4)); pa.chunks(rowbytes(23, 512)).flat_map(|b| deq_row(23, b, 512)).collect() }; let qa = asym(2); let qa3 = asym(3);
        let yout = |mg: &[f32], mu: &[f32], md: &[f32], x: &[f32]| -> Vec<f32> { let a = actq(mg, mu, x); (0..2048).map(|o| md[o * 512..(o + 1) * 512].iter().zip(&a).map(|(p, q)| p * q).sum()).collect() };
        let cfgs: [(&[f32], &[f32], &[f32]); 8] = [(&mats[0][0], &mats[1][0], &mats[2][0]), (&mats[0][1], &mats[1][1], &mats[2][1]), (&mats[0][2], &mats[1][2], &mats[2][2]), (&mats[0][2], &mats[1][2], &qa), (&mats[0][3], &mats[1][3], &qa3), (&mats[0][4], &mats[1][4], &mats[2][4]), (&mats[0][5], &mats[1][5], &mats[2][5]), (&mats[0][6], &mats[1][6], &mats[2][4])];
        let mut oline = format!("expert {e} OUT (unsloth | GPTQ | GPTQ+RQ | GPTQ+RQ+asym-down | IQ3_S GPTQ+RQ+asym-down | AO+RQ IQ4_XS | RTN IQ4_XS | AO+RQ IQ3_S gate/up):"); let mut yden = 0f64; let mut ynum = [0f64; 8];
        for (x, &g) in xev.iter().zip(&gev) { let g2 = (g * g) as f64; let yr = yout(&wg, &wu, &wd, x); yden += g2 * yr.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            for (ci, c) in cfgs.iter().enumerate() { let yc = yout(c.0, c.1, c.2, x); ynum[ci] += g2 * yr.iter().zip(&yc).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>(); } }
        for ci in 0..8 { otot[if ci >= 5 { ci + 3 } else { ci }] += ynum[ci]; oline += &format!(" {:.5}", ynum[ci] / yden); } oden += yden; println!("{oline}");
        // E1-36: Hadamard-rotated experts (x' = FWHT(d.x)/sqrt n at runtime, W' = W R stored); GPTQ+RQ in the rotated basis, same output metric
        let (d1, d2) = (rsign(2048, 1), rsign(512, 2)); let rot = |x: &[f32], dd: &[f32]| -> Vec<f32> { let mut v: Vec<f32> = x.iter().zip(dd).map(|(a, b)| a * b).collect(); fwht(&mut v); let s = 1. / (v.len() as f32).sqrt(); v.iter().map(|a| a * s).collect() };
        let rw = |w: &[f32], n: usize, dd: &[f32]| -> Vec<f32> { w.chunks(n).flat_map(|row| rot(row, dd)).collect() };
        let xtr_r: Vec<Vec<f32>> = xtr.iter().map(|x| rot(x, &d1)).collect(); let atr_r: Vec<Vec<f32>> = atr.iter().map(|a| rot(a, &d2)).collect();
        let rq = std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let quant = |w: &[f32], r: usize, n: usize, xs: &[Vec<f32>], iq3: bool| -> Vec<f32> { let mut h = hess(xs, &gtr, n); let imp: Vec<f32> = (0..n).map(|i| h[i * n + i] as f32 + 1e-8).collect(); shrink(&mut h, n, shr); damp(&mut h, n, dmp); let u = hinv_upper(&h, n); let mut wc = w.to_vec();
            if iq3 { let mut p = gptq3_pack(&mut wc, r, n, &u, &imp, &lut); requant_iq3(&mut p, w, r, n, &h, &lut, rq); p.chunks(rowbytes(21, n)).flat_map(|b| deq_row(21, b, n)).collect() } else { let mut p = gptq_pack(&mut wc, r, n, &u, &imp); requant_iq4(&mut p, w, r, n, &h, rq); p.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect() } };
        let (wgr, wur, wdr) = (rw(&wg, d, &d1), rw(&wu, d, &d1), rw(&wd, 512, &d2));
        let (gq4, uq4, gq3, uq3, dq4) = (quant(&wgr, 512, d, &xtr_r, false), quant(&wur, 512, d, &xtr_r, false), quant(&wgr, 512, d, &xtr_r, true), quant(&wur, 512, d, &xtr_r, true), quant(&wdr, 2048, 512, &atr_r, false));
        let yrot = |mg: &[f32], mu: &[f32], md: &[f32], x: &[f32]| -> Vec<f32> { let xr = rot(x, &d1); let a = actq(mg, mu, &xr); let ar = rot(&a, &d2); (0..2048).map(|o| md[o * 512..(o + 1) * 512].iter().zip(&ar).map(|(p, q)| p * q).sum()).collect() };
        let mut rline = format!("expert {e} ROT-OUT (BF16-rot check | ROT GPTQ+RQ IQ4_XS | ROT GPTQ+RQ IQ3_S gate/up):"); let mut rn = [0f64; 3];
        for (x, &g) in xev.iter().zip(&gev) { let g2 = (g * g) as f64; let yr = yout(&wg, &wu, &wd, x);
            for (ci, c) in [(&wgr, &wur, &wdr), (&gq4, &uq4, &dq4), (&gq3, &uq3, &dq4)].iter().enumerate() { let yc = yrot(c.0, c.1, c.2, x); rn[ci] += g2 * yr.iter().zip(&yc).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>(); } }
        for ci in 0..3 { otot[5 + ci] += rn[ci]; rline += &format!(" {:.6}", rn[ci] / yden); } println!("{rline}");
    }
    for k in 0..3 { println!("TOTAL {}: unsloth {:.5} RTN-IQ4_XS {:.5} GPTQ-IQ4_XS {:.5} GPTQ-IQ3_S {:.5} GPTQ+RQ-IQ4_XS {:.5} GPTQ+RQ-IQ3_S {:.5} AO+RQ-IQ4_XS {:.5}", ["gate", "up", "down"][k], tot[k][0] / den[k], tot[k][1] / den[k], tot[k][2] / den[k], tot[k][3] / den[k], tot[k][4] / den[k], tot[k][5] / den[k], tot[k][6] / den[k]); }
    println!("TOTAL OUT: unsloth {:.5} GPTQ {:.5} GPTQ+RQ {:.5} GPTQ+RQ+asym-down {:.5} IQ3_S-GPTQ+RQ+asym {:.5} ROT-check {:.6} ROT-GPTQ+RQ-IQ4_XS {:.5} ROT-GPTQ+RQ-IQ3_S {:.5} AO+RQ-IQ4_XS {:.5} RTN-IQ4_XS {:.5} AO+RQ-IQ3_S {:.5}", otot[0] / oden, otot[1] / oden, otot[2] / oden, otot[3] / oden, otot[4] / oden, otot[5] / oden, otot[6] / oden, otot[7] / oden, otot[8] / oden, otot[9] / oden, otot[10] / oden);
}

// ---------------------------------------------------------------- E1-33 build: streamed GPTQ requantization into a new GGUF
#[inline(always)] fn dot64(a: &[f64], b: &[f64]) -> f64 { if std::is_x86_feature_detected!("fma") { unsafe { dot64_avx(a, b) } } else { dot64_g(a, b) } }
#[target_feature(enable = "avx2,fma")] unsafe fn dot64_avx(a: &[f64], b: &[f64]) -> f64 { use std::arch::x86_64::*; let n = a.len().min(b.len()); let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut s0, mut s1, mut s2, mut s3) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()); let mut i = 0;
    while i + 16 <= n { s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0); s1 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i + 4)), _mm256_loadu_pd(pb.add(i + 4)), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i + 8)), _mm256_loadu_pd(pb.add(i + 8)), s2); s3 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i + 12)), _mm256_loadu_pd(pb.add(i + 12)), s3); i += 16; }
    let s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)); let mut v = [0f64; 4]; _mm256_storeu_pd(v.as_mut_ptr(), s); let mut t = v[0] + v[1] + v[2] + v[3]; while i < n { t += a[i] * b[i]; i += 1; } t }
/// y -= a * x (AVX2)
#[inline(always)] fn axpy64(y: &mut [f64], a: f64, x: &[f64]) { if std::is_x86_feature_detected!("fma") { unsafe { axpy64_avx(y, a, x) } } else { for (yi, &xi) in y.iter_mut().zip(x) { *yi -= a * xi; } } }
#[target_feature(enable = "avx2,fma")] unsafe fn axpy64_avx(y: &mut [f64], a: f64, x: &[f64]) { use std::arch::x86_64::*; let n = y.len().min(x.len()); let (py, px) = (y.as_mut_ptr(), x.as_ptr()); let va = _mm256_set1_pd(-a); let mut i = 0;
    while i + 4 <= n { _mm256_storeu_pd(py.add(i), _mm256_fmadd_pd(va, _mm256_loadu_pd(px.add(i)), _mm256_loadu_pd(py.add(i)))); i += 4; } while i < n { *py.add(i) -= a * *px.add(i); i += 1; } }
#[inline(always)] fn dot64_g(a: &[f64], b: &[f64]) -> f64 { let mut s = [0f64; 4]; let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ra, rb) = (ca.remainder(), cb.remainder()); for (x, y) in ca.zip(cb) { for k in 0..4 { s[k] += x[k] * y[k]; } }
    s[0] + s[1] + s[2] + s[3] + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f64>() }
/// U upper with H^-1 = U^T U, via reversed Cholesky: chol(P H P) = L', V = P L' P upper with H = V V^T, U = V^-1
fn hinv_upper(h: &[f64], n: usize) -> Vec<f64> { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { hinv_upper_avx(h, n) } } else { hinv_upper_g(h, n) } }
#[target_feature(enable = "avx2,fma")] unsafe fn hinv_upper_avx(h: &[f64], n: usize) -> Vec<f64> { hinv_upper_g(h, n) }
#[inline(always)] fn hinv_upper_g(h: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0f64; n * n]; // Cholesky of reversed H, row-major, rows contiguous
    for i in 0..n { for j in 0..=i { let a = h[(n - 1 - i) * n + (n - 1 - j)]; let s = a - dot64(&l[i * n..i * n + j], &l[j * n..j * n + j]);
        if i == j { l[i * n + i] = s.max(1e-12).sqrt(); } else { l[i * n + j] = s / l[j * n + j]; } } }
    // V[i][j] = l[n-1-i][n-1-j]; VT[j][k] = V[k][j] = l[n-1-k][n-1-j]: row j of VT, k = i..j contiguous after reversal -> build VT explicitly
    let mut vt = vec![0f64; n * n]; for j in 0..n { for k in 0..=j { vt[j * n + k] = l[(n - 1 - k) * n + (n - 1 - j)]; } }
    let mut u = vec![0f64; n * n];
    for i in 0..n { u[i * n + i] = 1. / vt[i * n + i]; for j in i + 1..n { let s = dot64(&u[i * n + i..i * n + j], &vt[j * n + i..j * n + j]); u[i * n + j] = -s / vt[j * n + j]; } }
    u }
/// GPTQ into IQ4_XS with precomputed U (rows of w processed together), returns packed rows
fn gptq_pack(w: &mut [f32], r: usize, n: usize, u: &[f64], imp: &[f32]) -> Vec<u8> { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { gptq_pack_avx(w, r, n, u, imp) } } else { gptq_pack_g(w, r, n, u, imp) } }
#[target_feature(enable = "avx2,fma")] unsafe fn gptq_pack_avx(w: &mut [f32], r: usize, n: usize, u: &[f64], imp: &[f32]) -> Vec<u8> { gptq_pack_g(w, r, n, u, imp) }
#[inline(always)] fn gptq_pack_g(w: &mut [f32], r: usize, n: usize, u: &[f64], imp: &[f32]) -> Vec<u8> {
    let (mut dd, mut ll, mut ix, mut dl) = (vec![0f32; r * n / 256], vec![0i32; r * n / 32], vec![0u8; r * n], vec![0f32; r * 8]);
    const B: usize = 128; let uf: Vec<f32> = u.iter().map(|&v| v as f32).collect(); let mut eb = vec![0f32; r * B]; // lazy-batch GPTQ: updates outside the block applied once per block
    for c0 in (0..n).step_by(B) { let c1 = (c0 + B).min(n);
    for c in c0..c1 {
        if c % 256 == 0 { for row in 0..r { let x = &w[row * n + c..row * n + c + 256]; let mut s = [0f32; 8];
            for ib in 0..8 { s[ib] = best_scale(&x[ib * 32..ib * 32 + 32], &imp[c + ib * 32..c + ib * 32 + 32]); }
            let (d, l) = sb_scales(&s); dd[row * n / 256 + c / 256] = d; for ib in 0..8 { dl[row * 8 + ib] = d * l[ib] as f32; ll[row * n / 32 + c / 32 + ib] = l[ib]; } } }
        let ucc = u[c * n + c]; let urow = &uf[c * n + c + 1..c * n + c1];
        for row in 0..r { let x = w[row * n + c]; let s = dl[row * 8 + (c % 256) / 32]; let k = if s != 0. { near(x / s) } else { 8 }; let qv = if s != 0. { s * KV[k] } else { 0. };
            ix[row * n + c] = k as u8; let e = ((x - qv) as f64 / ucc) as f32;
            eb[row * B + c - c0] = e; for (wj, &uj) in w[row * n + c + 1..row * n + c1].iter_mut().zip(urow) { *wj -= e * uj; } }
    }
    if c1 < n { assert!((n - c1) % 32 == 0); tail_upd(w, &eb, &uf, r, n, c0, c1, B); }
    }
    pack_iq4(r, n, &dd, &ll, &ix) }
/// h[i][j] += g2 x_i x_j for j <= i (lower triangle), AVX2 build of the same scalar ops (bit-identical)
fn syr(h: &mut [f64], x: &[f32], g2: f64, d: usize) { if is_x86_feature_detected!("avx2") { unsafe { syr_avx(h, x, g2, d) } } else { syr_g(h, x, g2, d) } }
#[target_feature(enable = "avx2,fma")] unsafe fn syr_avx(h: &mut [f64], x: &[f32], g2: f64, d: usize) { syr_g(h, x, g2, d) }
#[inline(always)] fn syr_g(h: &mut [f64], x: &[f32], g2: f64, d: usize) { for i in 0..d { let xi = x[i] as f64 * g2; for (hj, &xj) in h[i * d..i * d + i + 1].iter_mut().zip(&x[..=i]) { *hj += xi * xj as f64; } } }
/// lazy-batch tail W[:, c1..] -= E[:, block] U[block, c1..]: loop-interchanged so each 32-column chunk stays in registers across the block (same op order per element, bit-identical; was L2-streaming 128x)
#[inline(always)] fn tail_upd(w: &mut [f32], eb: &[f32], uf: &[f32], r: usize, n: usize, c0: usize, c1: usize, bs: usize) {
    let nb = c1 - c0; for row in 0..r { let er = &eb[row * bs..row * bs + nb]; let wr = &mut w[row * n + c1..(row + 1) * n];
        for (j0, wc) in (0..n - c1).step_by(32).zip(wr.chunks_exact_mut(32)) { let mut acc: [f32; 32] = (&*wc).try_into().unwrap();
            for k in 0..nb { let e = er[k]; if e == 0. { continue; } let ur: &[f32; 32] = uf[(c0 + k) * n + c1 + j0..(c0 + k) * n + c1 + j0 + 32].try_into().unwrap(); for i in 0..32 { acc[i] -= e * ur[i]; } }
            wc.copy_from_slice(&acc); } } }
/// `wq hicmp model.gguf layer gateup.bf16 hdump.f32`: per hot expert (ffn_exp_map >= 0) H-weighted rel. error of base gate/up vs hi gate/up against BF16 (H = X^T X over all hdump tokens; E1-43 encoding check)
fn hicmp_mode(a: &[String]) { let (path, il) = (&a[2], a[3].parse::<usize>().unwrap()); let gf = Rd::open(path); let d = 2048usize;
    let wf = Rd::open(&a[4]); let hd: Vec<f32> = std::fs::read(&a[5]).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut h = vec![0f64; d * d]; for x in hd.chunks_exact(d).take(2048) { syr(&mut h, x, 1., d); } for i in 0..d { for j in 0..i { h[j * d + i] = h[i * d + j]; } }
    let (mty, moff) = tensor(path, &format!("blk.{il}.ffn_exp_map.weight")); assert_eq!(mty, 0); let mp: Vec<i32> = gf.bytes(moff, 1024).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32).collect();
    let (bty, boff) = tensor(path, &format!("blk.{il}.ffn_gate_exps.weight")); let (_, buoff) = tensor(path, &format!("blk.{il}.ffn_up_exps.weight"));
    let (hty, hoff) = tensor(path, &format!("blk.{il}.ffn_gate_exps_hi.weight")); let (_, huoff) = tensor(path, &format!("blk.{il}.ffn_up_exps_hi.weight"));
    let (brb, hrb) = (rowbytes(bty, d), rowbytes(hty, d)); let (mut sb, mut sh, mut nw) = (0f64, 0f64, 0usize);
    for e in 0..256 { let k = mp[e]; if k < 0 { continue; } let k = k as usize;
        let w: Vec<f32> = bf(&wf.bytes((2 * e * 1024 * d) as u64, 2 * 1024 * d));
        let dq = |off: u64, idx: usize, rb: usize, ty: u32| -> Vec<f32> { gf.bytes(off + (idx * 512 * rb) as u64, 512 * rb).chunks(rb).flat_map(|b| deq_row(ty, b, d)).collect() };
        let qb: Vec<f32> = dq(boff, e, brb, bty).into_iter().chain(dq(buoff, e, brb, bty)).collect(); let qh: Vec<f32> = dq(hoff, k, hrb, hty).into_iter().chain(dq(huoff, k, hrb, hty)).collect();
        let (eb, s) = relerr(&w, &qb, d, Some(&h)); let (eh, _) = relerr(&w, &qh, d, Some(&h)); sb += eb / s; sh += eh / s; nw += 1; if eh >= eb { nw += 1000; println!("expert {e} (hi {k}): base {:.5} hi {:.5}  WORSE", eb / s, eh / s); } }
    println!("hot experts {}: mean H-relerr base(ty {bty}) {:.5}  hi(ty {hty}) {:.5}  worse-count {}", nw % 1000, sb / (nw % 1000) as f64, sh / (nw % 1000) as f64, nw / 1000); }
fn damp(h: &mut [f64], n: usize, frac: f64) { let m = (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64; let m = if m > 0. { m } else { 1. }; for i in 0..n { h[i * n + i] += frac * m; } }
/// HF tensor fetch by HTTP range (index + shard headers cached in dir)
struct Hf { dir: String, idx: String }
impl Hf {
    const U: &'static str = "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/345d467b117d1fd5eda9b879a5988de9ae5f47a7/";
    fn curl(&self, url: &str, range: Option<(u64, u64)>, out: &str) { let mut c = std::process::Command::new("curl"); c.args(["-sfL", "--retry", "8", "--retry-all-errors", "--retry-delay", "5", "-o", out, url]);
        if let Some((a, b)) = range { c.args(["-r", &format!("{a}-{b}")]); } for k in 0..4 { if c.status().unwrap().success() { return; } eprintln!("curl retry {k} {url}"); std::thread::sleep(std::time::Duration::from_secs(30)); } panic!("curl {url}"); }
    fn new(dir: &str) -> Hf { let p = format!("{dir}/index.json"); if !std::path::Path::new(&p).exists() { Hf { dir: dir.into(), idx: String::new() }.curl(&format!("{}model.safetensors.index.json", Self::U), None, &p); }
        Hf { dir: dir.into(), idx: std::fs::read_to_string(p).unwrap() } }
    fn get(&self, name: &str) -> Vec<u8> {
        let k = format!("\"{name}\": \""); let i = self.idx.find(&k).unwrap_or_else(|| panic!("{name}")) + k.len(); let shard = &self.idx[i..i + self.idx[i..].find('"').unwrap()];
        let hp = format!("{}/{shard}.hdr", self.dir);
        if !std::path::Path::new(&hp).exists() { let t = format!("{hp}.8"); self.curl(&format!("{}{shard}", Self::U), Some((0, 7)), &t);
            let n = u64::from_le_bytes(std::fs::read(&t).unwrap()[..8].try_into().unwrap()); self.curl(&format!("{}{shard}", Self::U), Some((8, 7 + n)), &hp); std::fs::write(&t, n.to_le_bytes()).unwrap(); }
        let n = u64::from_le_bytes(std::fs::read(format!("{hp}.8")).unwrap()[..8].try_into().unwrap()); let h = std::fs::read_to_string(&hp).unwrap();
        let k = format!("\"{name}\":"); let i = h.find(&k).unwrap() + k.len(); let j = i + h[i..].find("data_offsets\":[").unwrap() + 15; let e = j + h[j..].find(']').unwrap();
        let o: Vec<u64> = h[j..e].split(',').map(|s| s.trim().parse().unwrap()).collect();
        let tmp = format!("{}/t.bin", self.dir); self.curl(&format!("{}{shard}", Self::U), Some((8 + n + o[0], 7 + n + o[1])), &tmp);
        let b = std::fs::read(&tmp).unwrap(); std::fs::remove_file(&tmp).ok(); assert_eq!(b.len() as u64, o[1] - o[0]); b }
}
/// GPTQ the 256 experts of one layer: returns packed (gate, up, down) tensors in GGUF expert order; down only if down_iq4
fn layer_gptq(hf: &Hf, il: usize, hd: &[f32], down_iq4: bool) -> (Vec<u8>, Vec<u8>, Option<Vec<u8>>, Option<(Vec<u8>, Vec<u8>, Vec<u8>)>) {
    let p = format!("model.language_model.layers.{il}.mlp."); let t0 = std::time::Instant::now();
    let gub = hf.get(&format!("{p}experts.gate_up_proj")); let dnb = hf.get(&format!("{p}experts.down_proj")); let rt = bf(&hf.get(&format!("{p}gate.weight")));
    let gain = bf(&hf.get(&format!("model.language_model.layers.{il}.post_attention_layernorm.weight")));
    let d = 2048; let nt = hd.len() / d; let route = |x: &[f32]| -> Vec<(usize, f32)> { let lg: Vec<f32> = (0..256).map(|e| dotf(&rt[e * d..(e + 1) * d], x)).collect();
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let pp: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
        let mut idx: Vec<usize> = (0..256).collect(); idx.sort_by(|&i, &j| pp[j].partial_cmp(&pp[i]).unwrap()); let ws: f32 = idx[..8].iter().map(|&i| pp[i]).sum();
        idx[..8].iter().map(|&e| (e, pp[e] / ws)).collect() };
    let mut toks: Vec<Vec<(std::sync::Arc<[f32]>, f32)>> = vec![Vec::new(); 256]; // shared token vectors (were copied per routed expert: OOM at 4G in L4)
    for t in 0..nt { let x = &hd[t * d..(t + 1) * d]; let xa: std::sync::Arc<[f32]> = x.into(); for (e, g) in route(x) { toks[e].push((xa.clone(), g)); } }
    let tau: usize = std::env::var("WQ_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(64); let mut nfeed = 0usize;
    if tau > 0 { // FEED (2612.29854): v_ij = RMSNorm(w_i - w_j) * gain, kept for the experts the router selects; added to experts with < tau real tokens
        let starved: Vec<bool> = (0..256).map(|e| toks[e].len() < tau).collect();
        if starved.iter().any(|&s| s) { for i in 0..256 { for j in 0..256 { if i == j { continue; }
            let dv: Vec<f32> = (0..d).map(|k| rt[i * d + k] - rt[j * d + k]).collect(); let rms = (dv.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
            let v: Vec<f32> = dv.iter().zip(&gain).map(|(a, g)| a / rms * g).collect(); let r = route(&v); let v: std::sync::Arc<[f32]> = v.into();
            if !r.iter().any(|&(e, _)| e == i) { continue; } for (e, g) in r { if starved[e] { toks[e].push((v.clone(), g)); nfeed += 1; } } } } } }
    let cnt: Vec<usize> = toks.iter().map(|v| v.len()).collect(); let mut sc = cnt.clone(); sc.sort();
    eprintln!("L{il}: {nt} tok, per expert min {} median {} max {}, feed {nfeed}, fetch+route {:.0}s", sc[0], sc[128], sc[255], t0.elapsed().as_secs_f64());
    let iq3 = std::env::var("WQ_FMT").as_deref() == Ok("iq3s"); let lut = iq3s_lut();
    // E1-40 WQ_HI=K (with WQ_FMT=iq3s): the K experts with the largest routed g^2 mass also get IQ4_XS gate/up (tensors *_exps_hi, map ffn_exp_map)
    let khi = envf("WQ_HI", 0.) as usize; let mut mapv = vec![-1i32; 256]; let mut hot: Vec<usize> = Vec::new();
    if khi > 0 && iq3 { let mass: Vec<f64> = toks.iter().map(|v| v.iter().map(|(_, g)| (g * g) as f64).sum()).collect(); let mut idx: Vec<usize> = (0..256).collect(); idx.sort_by(|&i, &j| mass[j].partial_cmp(&mass[i]).unwrap()); hot = idx[..khi.min(256)].to_vec(); hot.sort(); for (k, &e) in hot.iter().enumerate() { mapv[e] = k as i32; } }
    let nth: usize = std::env::var("WQ_NTH").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let out: Vec<std::sync::Mutex<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)>> = (0..256).map(|_| std::sync::Mutex::new(Default::default())).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| { for _ in 0..nth { s.spawn(|| loop { let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if e >= 256 { break; }
        let mut w: Vec<f32> = bf(&gub[2 * e * 1024 * d..2 * (e + 1) * 1024 * d]); // [gate 512 | up 512] x 2048
        // WQ_ROT=1 (E1-36): store W R, H from x' = R^T x (engine ENG_ROT=1 rotates at runtime with the same seeds)
        let rotq = std::env::var("WQ_ROT").as_deref() == Ok("1"); let (d1, d2) = (rsign(2048, 1), rsign(512, 2));
        let rot = |x: &[f32], dd: &[f32]| -> Vec<f32> { let mut v: Vec<f32> = x.iter().zip(dd).map(|(a, b)| a * b).collect(); fwht(&mut v); let s = 1. / (v.len() as f32).sqrt(); v.iter().map(|a| a * s).collect() };
        let toks_e: Vec<(std::sync::Arc<[f32]>, f32)> = if rotq { toks[e].iter().map(|(x, g)| (rot(x, &d1).into(), *g)).collect() } else { toks[e].clone() };
        if rotq { w = w.chunks(d).flat_map(|row| rot(row, &d1)).collect(); }
        let mut h = vec![0f64; d * d]; for (x, g) in &toks_e { syr(&mut h, x, (g * g) as f64, d); }
        for i in 0..d { for j in 0..i { h[j * d + i] = h[i * d + j]; } } let imp: Vec<f32> = (0..d).map(|i| h[i * d + i] as f32 + 1e-8).collect();
        let wg0 = w[..512 * d].to_vec(); let wu0 = w[512 * d..].to_vec(); // unmodified for the down inputs
        shrink(&mut h, d, envf("WQ_SHRINK", 0.)); damp(&mut h, d, envf("WQ_DAMP", 1.0)); let u = hinv_upper(&h, d); let rqs: usize = std::env::var("WQ_RQ").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut pk = if iq3 { gptq3_pack(&mut w, 1024, d, &u, &imp, &lut) } else { gptq_pack(&mut w, 1024, d, &u, &imp) }; if rqs > 0 { let w0: Vec<f32> = wg0.iter().chain(&wu0).cloned().collect(); if iq3 { requant_iq3(&mut pk, &w0, 1024, d, &h, &lut, rqs) } else { requant_iq4(&mut pk, &w0, 1024, d, &h, rqs) } } let half = pk.len() / 2;
        let mut dn = Vec::new();
        if down_iq4 { let mut wd = bf(&dnb[2 * e * 2048 * 512..2 * (e + 1) * 2048 * 512]); if rotq { wd = wd.chunks(512).flat_map(|row| rot(row, &d2)).collect(); } let mut h2 = vec![0f64; 512 * 512];
            // WQ_ASYM=1 (E1-35b): H from the activations of the quantized gate/up (what down sees at inference), C = sum a~ (a~ - a)^T for the asymmetric ReQuant
            let asy = std::env::var("WQ_ASYM").as_deref() == Ok("1"); let (qgm, qum): (Vec<f32>, Vec<f32>) = if asy { let ty = if iq3 { 21 } else { 23 }; let rb = rowbytes(ty, d); let qq: Vec<f32> = pk.chunks(rb).flat_map(|b| deq_row(ty, b, d)).collect(); (qq[..512 * d].to_vec(), qq[512 * d..].to_vec()) } else { (Vec::new(), Vec::new()) };
            let act = |mg: &[f32], mu: &[f32], x: &[f32]| -> Vec<f32> { (0..512).map(|r| { let gg = dotf(&mg[r * d..(r + 1) * d], x); let uu = dotf(&mu[r * d..(r + 1) * d], x); gg / (1. + (-gg).exp()) * uu }).collect() };
            let mut cm = if asy { vec![0f64; 512 * 512] } else { Vec::new() };
            for (x, g) in &toks_e { let mut a0 = act(&wg0, &wu0, x); let mut a = if asy { act(&qgm, &qum, x) } else { a0.clone() }; if rotq { a0 = rot(&a0, &d2); a = rot(&a, &d2); }
                let g2 = (g * g) as f64; syr(&mut h2, &a, g2, 512); if asy { for i in 0..512 { let xi = a[i] as f64 * g2; for j in 0..512 { cm[i * 512 + j] += xi * (a[j] - a0[j]) as f64; } } } }
            for i in 0..512 { for j in 0..i { h2[j * 512 + i] = h2[i * 512 + j]; } } let imp2: Vec<f32> = (0..512).map(|i| h2[i * 512 + i] as f32 + 1e-8).collect();
            shrink(&mut h2, 512, envf("WQ_SHRINK", 0.)); damp(&mut h2, 512, envf("WQ_DAMP", 1.0)); let u2 = hinv_upper(&h2, 512); let wd0 = wd.clone(); dn = gptq_pack(&mut wd, 2048, 512, &u2, &imp2); if rqs > 0 { requant_iq4c(&mut dn, &wd0, 2048, 512, &h2, if asy { Some(&cm) } else { None }, rqs); } }
        let phi = if mapv[e] >= 0 { let mut w2: Vec<f32> = wg0.iter().chain(&wu0).cloned().collect(); let w0 = w2.clone(); let mut p = gptq_pack(&mut w2, 1024, d, &u, &imp); if rqs > 0 { requant_iq4(&mut p, &w0, 1024, d, &h, rqs); } p } else { Vec::new() };
        *out[e].lock().unwrap() = (pk[..half].to_vec(), pk[half..].to_vec(), dn, phi); }); } });
    let (mut g, mut u, mut dn, mut gh, mut uh) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()); for o in out { let (a, b, c, p) = o.into_inner().unwrap(); g.extend(a); u.extend(b); dn.extend(c); if !p.is_empty() { let hh = p.len() / 2; gh.extend_from_slice(&p[..hh]); uh.extend_from_slice(&p[hh..]); } }
    eprintln!("L{il}: gptq done {:.0}s", t0.elapsed().as_secs_f64()); let hi = if hot.is_empty() { None } else { Some((gh, uh, mapv.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect())) }; (g, u, if down_iq4 { Some(dn) } else { None }, hi) }
/// `wq build src.gguf out.gguf hdir`: copy src, expert tensors of layers WQ_LAYERS (default all) replaced by GPTQ-IQ4_XS from BF16 + hdir/hdump.{il}.f32
fn build_mode(a: &[String]) {
    let (src, dst, hdir) = (&a[2], &a[3], &a[4]); use std::io::{BufReader, BufWriter, Write};
    let mut r = gguf::R(BufReader::new(std::fs::File::open(src).unwrap())); assert_eq!(&r.b::<4>(), b"GGUF"); let ver = r.u32(); let (nt, nkv) = (r.u64(), r.u64());
    let kv0 = r.0.stream_position().unwrap(); let mut align = 32u64;
    for _ in 0..nkv { let k = r.s(); let t = r.u32(); let v = r.skip(t); if k == "general.alignment" { align = v.unwrap_or(32); } }
    let kv1 = r.0.stream_position().unwrap();
    let mut ts: Vec<(String, Vec<u64>, u32, u64)> = (0..nt).map(|_| { let nm = r.s(); let nd = r.u32(); let dims: Vec<u64> = (0..nd).map(|_| r.u64()).collect(); let ty = r.u32(); let off = r.u64(); (nm, dims, ty, off) }).collect();
    let base = r.0.stream_position().unwrap().div_ceil(align) * align;
    let layers: Vec<usize> = match std::env::var("WQ_LAYERS").ok() { Some(s) if s != "all" => s.split(',').map(|v| v.parse().unwrap()).collect(), _ => (0..40).collect() };
    let lyr = |nm: &str| -> Option<(usize, usize)> { let p = nm.strip_prefix("blk.")?; let (l, rest) = p.split_once('.')?; let l: usize = l.parse().ok()?;
        let k = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_exps_hi.weight", "ffn_up_exps_hi.weight", "ffn_exp_map.weight"].iter().position(|s| *s == rest)?; if layers.contains(&l) { Some((l, k)) } else { None } };
    let size = |dims: &[u64], ty: u32| -> u64 { let rest: u64 = dims[1..].iter().product(); (match ty { 0 => 4 * dims[0], 8 => dims[0] / 32 * 34, 14 => dims[0] / 256 * 210, 18 => dims[0] / 256 * 98, 21 => dims[0] / 256 * 110, 22 => dims[0] / 256 * 82, 23 => dims[0] / 256 * 136, 30 => 2 * dims[0], 1 => 2 * dims[0], _ => panic!("size type {ty}") }) * rest };
    let srcoff: Vec<(u64, u64)> = ts.iter().map(|t| (t.3, size(&t.1, t.2))).collect();
    let mut down_iq4 = vec![false; 40]; for t in &ts { if let Some((l, 2)) = lyr(&t.0) { down_iq4[l] = t.2 == 23; } }
    let iq3 = std::env::var("WQ_FMT").as_deref() == Ok("iq3s"); for t in ts.iter_mut() { if let Some((l, k)) = lyr(&t.0) { if k < 2 { t.2 = if iq3 { 21 } else { 23 }; } else if k == 2 && down_iq4[l] { t.2 = 23; } } }
    let mut order: Vec<usize> = (0..ts.len()).collect(); order.sort_by_key(|&i| srcoff[i].0);
    let khi = envf("WQ_HI", 0.) as usize; if khi > 0 && iq3 { for &l in &layers { let n0 = ts.len(); ts.push((format!("blk.{l}.ffn_gate_exps_hi.weight"), vec![2048, 512, khi as u64], 23, 0)); ts.push((format!("blk.{l}.ffn_up_exps_hi.weight"), vec![2048, 512, khi as u64], 23, 0)); ts.push((format!("blk.{l}.ffn_exp_map.weight"), vec![256], 0, 0));
        let last = order.iter().rposition(|&i| i < n0 && lyr(&ts[i].0).map(|x| x.0) == Some(l)).expect("layer experts"); for j in 0..3 { order.insert(last + 1 + j, n0 + j); } } } let mut off = 0u64;
    for &i in &order { ts[i].3 = off; off = (off + size(&ts[i].1, ts[i].2)).div_ceil(align) * align; }
    // WQ_RESUME=L: reuse the GPTQ tensors of layers < L already in dst (layout is fixed up front), recompute from L
    let resume: usize = std::env::var("WQ_RESUME").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut w = BufWriter::with_capacity(1 << 22, if resume > 0 { std::fs::OpenOptions::new().write(true).open(dst).unwrap() } else { std::fs::File::create(dst).unwrap() }); let mut f = std::fs::File::open(src).unwrap();
    w.write_all(b"GGUF").unwrap(); w.write_all(&ver.to_le_bytes()).unwrap(); let rotq = std::env::var("WQ_ROT").as_deref() == Ok("1") && layers.len() == 40; if std::env::var("WQ_ROT").as_deref() == Ok("1") && !rotq { eprintln!("WQ_ROT with a layer subset: no KV written, run the engine with ENG_ROT_L={}", layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(",")); } w.write_all(&(ts.len() as u64).to_le_bytes()).unwrap(); let _ = nt; w.write_all(&(nkv + rotq as u64).to_le_bytes()).unwrap();
    let mut kvb = vec![0u8; (kv1 - kv0) as usize]; f.seek(SeekFrom::Start(kv0)).unwrap(); f.read_exact(&mut kvb).unwrap();
    if rotq { let k = b"croc.expert_rot"; kvb.extend((k.len() as u64).to_le_bytes()); kvb.extend(k); kvb.extend(4u32.to_le_bytes()); kvb.extend(1u32.to_le_bytes()); } w.write_all(&kvb).unwrap(); // E1-36 marker: experts stored as W R (seeds 1/2)
    let mut pos = 24 + kvb.len() as u64;
    for t in &ts { w.write_all(&(t.0.len() as u64).to_le_bytes()).unwrap(); w.write_all(t.0.as_bytes()).unwrap(); w.write_all(&(t.1.len() as u32).to_le_bytes()).unwrap();
        for d in &t.1 { w.write_all(&d.to_le_bytes()).unwrap(); } w.write_all(&t.2.to_le_bytes()).unwrap(); w.write_all(&t.3.to_le_bytes()).unwrap(); pos += 8 + t.0.len() as u64 + 4 + 8 * t.1.len() as u64 + 12; }
    let nb = pos.div_ceil(align) * align; w.write_all(&vec![0u8; (nb - pos) as usize]).unwrap();
    let hf = Hf::new(hdir); let mut cur: Option<(usize, (Vec<u8>, Vec<u8>, Option<Vec<u8>>, Option<(Vec<u8>, Vec<u8>, Vec<u8>)>))> = None; let mut wpos = 0u64;
    for &i in &order { let t = &ts[i]; assert_eq!(wpos, t.3); let sz = size(&t.1, t.2);
        if resume > 0 { if lyr(&t.0).is_some_and(|(l, _)| l < resume) { wpos = (wpos + sz).div_ceil(align) * align; continue; } w.seek(SeekFrom::Start(nb + wpos)).unwrap(); }
        let data = if let Some((l, k)) = lyr(&t.0).filter(|&(l, k)| k != 2 || down_iq4[l]) {
            if cur.as_ref().map(|c| c.0) != Some(l) { cur = None; let hd: Vec<f32> = std::fs::read(format!("{hdir}/hdump.{l}.f32")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                cur = Some((l, layer_gptq(&hf, l, &hd, down_iq4[l]))); }
            let c = &cur.as_ref().unwrap().1; match k { 0 => c.0.clone(), 1 => c.1.clone(), 2 => c.2.clone().unwrap(), 3 => c.3.as_ref().unwrap().0.clone(), 4 => c.3.as_ref().unwrap().1.clone(), _ => c.3.as_ref().unwrap().2.clone() } }
        else { let mut b = vec![0u8; srcoff[i].1 as usize]; f.seek(SeekFrom::Start(base + srcoff[i].0)).unwrap(); f.read_exact(&mut b).unwrap(); b };
        assert_eq!(data.len() as u64, sz, "{}", t.0); w.write_all(&data).unwrap(); wpos += sz; let p2 = wpos.div_ceil(align) * align; w.write_all(&vec![0u8; (p2 - wpos) as usize]).unwrap(); wpos = p2; }
    w.flush().unwrap(); eprintln!("wrote {dst}");
}
/// `wq selftest`: hinv_upper on a random SPD matrix (max |H U^T U - I|), gptq_pack == gptq_iq4b on the same H
fn selftest() { let n = 256; let mut s = 12345u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % 20001) as f64 / 10000. - 1. };
    let x: Vec<f64> = (0..n * 2 * n).map(|_| rnd()).collect(); let mut h = vec![0f64; n * n];
    for t in 0..2 * n { for i in 0..n { for j in 0..n { h[i * n + j] += x[t * n + i] * x[t * n + j]; } } } for i in 0..n { h[i * n + i] += 1.; }
    let u = hinv_upper(&h, n); let mut mx = 0f64;
    for i in 0..n { for j in 0..n { let mut v = 0.; for k in 0..n { let mut uu = 0.; for m in 0..n { uu += u[m * k.max(0) + 0] * 0.; let _ = m; break; } let _ = uu;
        // (U^T U)[k][j] = sum_m U[m][k] U[m][j]
        let mut utu = 0.; for m in 0..n { utu += u[m * n + k] * u[m * n + j]; } v += h[i * n + k] * utu; } mx = f64::max(mx, (v - if i == j { 1. } else { 0. }).abs()); } }
    println!("hinv_upper: max |H U^T U - I| = {mx:.2e}");
    let w0: Vec<f32> = (0..64 * n).map(|_| rnd() as f32 * 0.02).collect(); let imp: Vec<f32> = (0..n).map(|i| h[i * n + i] as f32 + 1e-8).collect();
    let mut hd = h.clone(); damp(&mut hd, n, 0.01); let u2 = hinv_upper(&hd, n); let mut w1 = w0.clone(); let p1 = gptq_pack(&mut w1, 64, n, &u2, &imp);
    let mut w2 = w0.clone(); let (_, p2) = gptq_iq4b(&mut w2, 64, n, &h); let diff = p1.iter().zip(&p2).filter(|(a, b)| a != b).count();
    println!("gptq_pack vs gptq_iq4b: {diff} of {} bytes differ", p1.len());
    let mut p3 = p1.clone(); let (a0, s0) = relerr(&w0, &p1.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect::<Vec<_>>(), n, Some(&hd)); let t = std::time::Instant::now(); requant_iq4(&mut p3, &w0, 64, n, &hd, 8);
    let (a1, _) = relerr(&w0, &p3.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect::<Vec<_>>(), n, Some(&hd)); println!("requant: H-err {:.5} -> {:.5} ({:.1}% less, {:.2}s), changed bytes {}", a0 / s0, a1 / s0, 100. * (1. - a1 / a0), t.elapsed().as_secs_f64(), p1.iter().zip(&p3).filter(|(a, b)| a != b).count()); assert!(a1 <= a0 * (1. + 1e-9));
    let lut = iq3s_lut(); let mut w3 = w0.clone(); let p4 = gptq3_pack(&mut w3, 64, n, &u2, &imp, &lut); let mut p5 = p4.clone(); let dq3 = |p: &[u8]| p.chunks(rowbytes(21, n)).flat_map(|b| deq_row(21, b, n)).collect::<Vec<_>>();
    let (b0, s3) = relerr(&w0, &dq3(&p4), n, Some(&hd)); requant_iq3(&mut p5, &w0, 64, n, &hd, &lut, 8); let (b1, _) = relerr(&w0, &dq3(&p5), n, Some(&hd));
    println!("requant3: H-err {:.5} -> {:.5} ({:.1}% less)", b0 / s3, b1 / s3, 100. * (1. - b1 / b0)); assert!(b1 <= b0 * (1. + 1e-6));
    let mut pa = gptq_pack_ao(&w0, 64, n, &hd, &imp); let (c0, _) = relerr(&w0, &pa.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect::<Vec<_>>(), n, Some(&hd)); requant_iq4(&mut pa, &w0, 64, n, &hd, 8);
    let (c1, _) = relerr(&w0, &pa.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect::<Vec<_>>(), n, Some(&hd)); println!("act-order: H-err {:.5} (natural {:.5}), +RQ {:.5} (natural+RQ {:.5})", c0 / s0, a0 / s0, c1 / s0, a1 / s0);
    let lut2 = iq3s_lut(); let p6 = gptq3_pack_ao(&w0, 64, n, &hd, &imp, &lut2); let (e6, _) = relerr(&w0, &p6.chunks(rowbytes(21, n)).flat_map(|b| deq_row(21, b, n)).collect::<Vec<_>>(), n, Some(&hd)); println!("iq3 act-order: H-err {:.5} (natural {:.5})", e6 / s0, b0 / s3); }
/// `wq timing`: one expert's GPTQ cost at n = 2048 (H inverse + gate/up 1024 rows) and n = 512 (down 2048 rows)
fn timing() { for (n, r) in [(2048usize, 1024usize), (512, 2048)] { let mut h = vec![0f64; n * n]; for i in 0..n { h[i * n + i] = 1. + (i % 7) as f64; if i > 0 { h[i * n + i - 1] = 0.3; h[(i - 1) * n + i] = 0.3; } }
    let t = std::time::Instant::now(); let u = hinv_upper(&h, n); let t1 = t.elapsed().as_secs_f64();
    let mut w: Vec<f32> = (0..r * n).map(|i| ((i * 2654435761usize) % 1000) as f32 * 1e-5 - 5e-3).collect(); let imp = vec![1f32; n];
    let w0 = w.clone(); if n == 2048 { let lut = iq3s_lut(); let mut w3 = w0.clone(); let t = std::time::Instant::now(); let mut p3 = gptq3_pack(&mut w3, r, n, &u, &imp, &lut); let t3 = t.elapsed().as_secs_f64(); let fnv = |p: &[u8]| p.iter().fold(0xcbf29ce484222325u64, |a, &b| (a ^ b as u64).wrapping_mul(0x100000001b3)); let k3 = fnv(&p3); let t = std::time::Instant::now(); requant_iq3(&mut p3, &w0, r, n, &h, &lut, 2); println!("iq3: gptq3 {t3:.2}s [{k3:016x}] requant3(2) {:.2}s [{:016x}]", t.elapsed().as_secs_f64(), fnv(&p3)); } let t = std::time::Instant::now(); let p = gptq_pack(&mut w, r, n, &u, &imp); let t2 = t.elapsed().as_secs_f64(); let mut p = p; let t = std::time::Instant::now(); requant_iq4(&mut p, &w0, r, n, &h, 4); println!("n {n} r {r}: hinv {t1:.2}s gptq {t2:.2}s requant(4) {:.2}s ({} bytes)", t.elapsed().as_secs_f64(), p.len()); } }

// ---------------------------------------------------------------- E1-34: GPTQ into IQ3_S (same 3.44 bpw as unsloth's gate/up; no size or speed change)
/// nearest IQ3_S grid entry for every tuple of odd levels (1,3,..,15)^4, Euclidean
fn iq3s_lut() -> Vec<u16> { (0..4096usize).flat_map(|t| { let v: Vec<i32> = (0..4).map(|j| (2 * ((t >> (3 * j)) & 7) + 1) as i32).collect();
    let mut ds: Vec<(i32, u16)> = iqtables::IQ3S_GRID.iter().enumerate().map(|(gi, &g)| ((0..4).map(|j| { let x = ((g >> (8 * j)) & 255) as i32 - v[j]; x * x }).sum(), gi as u16)).collect();
    ds.sort(); ds[..NC3].iter().map(|p| p.1).collect::<Vec<u16>>() }).collect() }
const NC3: usize = 8; // candidates per rounded tuple, evaluated against the real values
fn g3(i: u16, j: usize) -> f32 { ((iqtables::IQ3S_GRID[i as usize] >> (8 * j)) & 255) as f32 }
/// quantize a group of 4 with scale s: (grid index, sign bits, values)
#[inline(always)] fn q3grp(x: &[f32], s: f32, lut: &[u16]) -> (u16, u8, [f32; 4]) { if s <= 0. { return (0, 0, [0.; 4]); }
    let a = [x[0].abs() / s, x[1].abs() / s, x[2].abs() / s, x[3].abs() / s]; // hoisted: bit-identical, 8x fewer divisions
    let mut t = 0usize; let mut sg = 0u8; for j in 0..4 { if x[j] < 0. { sg |= 1 << j; } let l = ((a[j] - 1.) * 0.5).round().clamp(0., 7.) as usize; t |= l << (3 * j); }
    let mut gi = 0u16; let mut be = f32::INFINITY; for &c in &lut[t * NC3..t * NC3 + NC3] { let e: f32 = (0..4).map(|j| { let r = a[j] - g3(c, j); r * r }).sum(); if e < be { be = e; gi = c; } } let mut q = [0f32; 4]; for j in 0..4 { q[j] = s * g3(gi, j) * if sg & (1 << j) != 0 { -1. } else { 1. }; } (gi, sg, q) }
fn best_scale3(x: &[f32], imp: &[f32], lut: &[u16]) -> f32 { let amax = x.iter().fold(0f32, |m, v| m.max(v.abs())); if amax < 1e-30 { return 0.; }
    let (mut be, mut bs) = (f32::INFINITY, 0f32);
    for t in 0..16 { let s = amax / (9. + t as f32 * 0.5); let mut e = 0f32; for g in 0..8 { let (_, _, q) = q3grp(&x[4 * g..4 * g + 4], s, lut); for j in 0..4 { let r = x[4 * g + j] - q[j]; e += imp[4 * g + j] * r * r; } }
        if e < be { be = e; bs = s; } } bs }
/// GPTQ into IQ3_S (groups of 4 columns quantized jointly, then their errors propagated), packed 110 bytes per 256
fn gptq3_pack(w: &mut [f32], r: usize, n: usize, u: &[f64], imp: &[f32], lut: &[u16]) -> Vec<u8> { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { gptq3_avx(w, r, n, u, imp, lut) } } else { gptq3_g(w, r, n, u, imp, lut) } }
#[target_feature(enable = "avx2,fma")] unsafe fn gptq3_avx(w: &mut [f32], r: usize, n: usize, u: &[f64], imp: &[f32], lut: &[u16]) -> Vec<u8> { gptq3_g(w, r, n, u, imp, lut) }
#[inline(always)] fn gptq3_g(w: &mut [f32], r: usize, n: usize, u: &[f64], imp: &[f32], lut: &[u16]) -> Vec<u8> {
    let nsb = n / 256; let (mut dd, mut sc, mut gi, mut sg, mut db) = (vec![0f32; r * nsb], vec![0u8; r * n / 32], vec![0u16; r * n / 4], vec![0u8; r * n / 4], vec![0f32; r * 8]);
    const B: usize = 128; let uf: Vec<f32> = u.iter().map(|&v| v as f32).collect(); let mut eb = vec![0f32; r * B];
    for c0 in (0..n).step_by(B) { let c1 = (c0 + B).min(n);
        for c in (c0..c1).step_by(4) {
            if c % 256 == 0 { for row in 0..r { let x = &w[row * n + c..row * n + c + 256]; let mut s = [0f32; 8];
                for ib in 0..8 { s[ib] = best_scale3(&x[ib * 32..ib * 32 + 32], &imp[c + ib * 32..c + ib * 32 + 32], lut); }
                let m = s.iter().fold(0f32, |a, &b| a.max(b)); let d = f16(f2h(m / 31.)); dd[row * nsb + c / 256] = d;
                for ib in 0..8 { let k = if d > 0. { ((s[ib] / d - 1.) * 0.5).round().clamp(0., 15.) as u8 } else { 0 }; sc[row * n / 32 + c / 32 + ib] = k; db[row * 8 + ib] = d * (1 + 2 * k as i32) as f32; } } }
            for row in 0..r { let x: [f32; 4] = w[row * n + c..row * n + c + 4].try_into().unwrap(); let s = db[row * 8 + (c % 256) / 32];
                let (g, sgn, q) = q3grp(&x, s, lut); gi[(row * n + c) / 4] = g; sg[(row * n + c) / 4] = sgn;
                for j in 0..4 { let e = ((x[j] - q[j]) as f64 / u[(c + j) * n + c + j]) as f32; eb[row * B + c + j - c0] = e;
                    if c + 4 < c1 { for (wj, &uj) in w[row * n + c + 4..row * n + c1].iter_mut().zip(&uf[(c + j) * n + c + 4..(c + j) * n + c1]) { *wj -= e * uj; } } } }
        }
        if c1 < n { assert!((n - c1) % 32 == 0); tail_upd(w, &eb, &uf, r, n, c0, c1, B); }
    }
    // pack: d f16 | qs[64] | qh[8] | signs[32] | scales[4]
    let mut o = Vec::with_capacity(r * nsb * 110);
    for row in 0..r { for sb in 0..nsb { let g0 = (row * n + sb * 256) / 4; o.extend(f2h(dd[row * nsb + sb]).to_le_bytes());
        for k in 0..64 { o.push((gi[g0 + k] & 255) as u8); }
        for ib in 0..8 { let mut h = 0u8; for k in 0..8 { if gi[g0 + ib * 8 + k] & 256 != 0 { h |= 1 << k; } } o.push(h); }
        for ib in 0..8 { for l in 0..4 { o.push(sg[g0 + ib * 8 + 2 * l] | (sg[g0 + ib * 8 + 2 * l + 1] << 4)); } }
        for k in 0..4 { o.push(sc[row * n / 32 + sb * 8 + 2 * k] | (sc[row * n / 32 + sb * 8 + 2 * k + 1] << 4)); } } }
    o }
// ---------------------------------------------------------------- E1-35 ReQuant (2608.07019) on IQ4_XS: fixed-grid coordinate descent on codes + sub-block scales
/// minimizes (w-q) H (w-q)^T per row on the packed IQ4_XS bytes; codes +-1,+-2 and the 6-bit sub-block scales ls +-1; H = damped train Hessian
fn requant_iq4(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], sweeps: usize) { requant_iq4c(pk, w, r, n, h, None, sweeps) }
/// asymmetric (GPTAQ objective ||W X - Q X~||): c = sum X~ (X~ - X)^T, loss = e H~ e^T - 2 e C w^T, so g = H~ e - C w
fn requant_iq4c(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], c: Option<&[f64]>, sweeps: usize) { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { rq_avx(pk, w, r, n, h, c, sweeps) } } else { rq_g(pk, w, r, n, h, c, sweeps) } }
#[target_feature(enable = "avx2,fma")] unsafe fn rq_avx(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], c: Option<&[f64]>, sweeps: usize) { rq_g(pk, w, r, n, h, c, sweeps) }
#[inline(always)] fn rq_g(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], c: Option<&[f64]>, sweeps: usize) {
    let rb = n / 256 * 136; let pos = |c: usize| -> (usize, u32) { let (blk, i) = (c / 256, c % 256); let (ib, j) = (i / 32, i % 32); (blk * 136 + 8 + ib * 16 + j % 16, if j < 16 { 0 } else { 4 }) };
    let gall = rq_init(pk, w, r, n, h, c, 23);
    for row in 0..r { let b = &mut pk[row * rb..(row + 1) * rb]; let mut g = gall[row * n..(row + 1) * n].to_vec();
        let ls = |b: &[u8], blk: usize, ib: usize| -> i32 { let sh = u16::from_le_bytes([b[blk * 136 + 2], b[blk * 136 + 3]]); ((b[blk * 136 + 4 + ib / 2] >> (4 * (ib % 2))) & 15) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4) };
        for _ in 0..sweeps { let mut acc = 0usize;
            for c in 0..n { let (blk, ib) = (c / 256, (c % 256) / 32); let s = f16(u16::from_le_bytes([b[blk * 136], b[blk * 136 + 1]])) as f64 * (ls(b, blk, ib) - 32) as f64; if s == 0. { continue; }
                let (p, sh) = pos(c); let k = ((b[p] >> sh) & 15) as i32; let hjj = h[c * n + c]; let (mut best, mut bk) = (0f64, k);
                for kk in [k - 2, k - 1, k + 1, k + 2] { if !(0..16).contains(&kk) { continue; } let dq = s * (KV[kk as usize] - KV[k as usize]) as f64; let dl = -2. * dq * g[c] + dq * dq * hjj; if dl < best { best = dl; bk = kk; } }
                if bk != k { let dq = s * (KV[bk as usize] - KV[k as usize]) as f64; b[p] = (b[p] & !(15 << sh)) | ((bk as u8) << sh); axpy64(&mut g, dq, &h[c * n..(c + 1) * n]); acc += 1; } }
            for blk in 0..n / 256 { let d = f16(u16::from_le_bytes([b[blk * 136], b[blk * 136 + 1]])) as f64; if d == 0. { continue; }
                for ib in 0..8 { let l = ls(b, blk, ib); let c0 = blk * 256 + ib * 32; let kv: Vec<f64> = (0..32).map(|i| { let (p, sh) = pos(c0 + i); KV[((b[p] >> sh) & 15) as usize] as f64 }).collect();
                    let (mut best, mut bl) = (0f64, l);
                    for nl in [l - 1, l + 1] { if !(0..64).contains(&nl) { continue; } let dq: Vec<f64> = kv.iter().map(|v| d * (nl - l) as f64 * v).collect();
                        let mut dl = 0f64; for i in 0..32 { dl -= 2. * dq[i] * g[c0 + i]; for j in 0..32 { dl += dq[i] * dq[j] * h[(c0 + i) * n + c0 + j]; } } if dl < best { best = dl; bl = nl; } }
                    if bl != l { for i in 0..32 { let dq = d * (bl - l) as f64 * kv[i]; axpy64(&mut g, dq, &h[(c0 + i) * n..(c0 + i + 1) * n]); }
                        let o = blk * 136; b[o + 4 + ib / 2] = (b[o + 4 + ib / 2] & !(15 << (4 * (ib % 2)))) | (((bl & 15) as u8) << (4 * (ib % 2)));
                        let mut shv = u16::from_le_bytes([b[o + 2], b[o + 3]]); shv = (shv & !(3 << (2 * ib))) | ((((bl >> 4) & 3) as u16) << (2 * ib)); b[o + 2..o + 4].copy_from_slice(&shv.to_le_bytes()); acc += 1; } } }
            if acc == 0 { break; } } } }
// ---------------------------------------------------------------- E1-35c ReQuant on IQ3_S (same size as unsloth gate/up): groups of 4 (grid tuple + signs) and 4-bit sub-block scales
/// group k of sub-block ib: columns ib*32+4k.., grid index qs[ib*8+k] | bit k of qh[ib] << 8, sign nibble sg[ib*4+k/2] >> 4(k%2)
fn requant_iq3(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], lut: &[u16], sweeps: usize) { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { rq3_avx(pk, w, r, n, h, lut, sweeps) } } else { rq3_g(pk, w, r, n, h, lut, sweeps) } }
#[target_feature(enable = "avx2,fma")] unsafe fn rq3_avx(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], lut: &[u16], sweeps: usize) { rq3_g(pk, w, r, n, h, lut, sweeps) }
#[inline(always)] fn rq3_g(pk: &mut [u8], w: &[f32], r: usize, n: usize, h: &[f64], lut: &[u16], sweeps: usize) {
    let rb = n / 256 * 110;
    let gall = rq_init(pk, w, r, n, h, None, 21);
    for row in 0..r { let b = &mut pk[row * rb..(row + 1) * rb]; let mut q: Vec<f64> = deq_row(21, b, n).iter().map(|&v| v as f64).collect(); let mut g = gall[row * n..(row + 1) * n].to_vec();
        let quad = |g: &[f64], c0: usize, dq: &[f64]| -> f64 { let mut l = 0.; for i in 0..dq.len() { if dq[i] == 0. { continue; } l -= 2. * dq[i] * g[c0 + i]; for j in 0..dq.len() { l += dq[i] * dq[j] * h[(c0 + i) * n + c0 + j]; } } l };
        let apply = |g: &mut [f64], c0: usize, dq: &[f64]| { for i in 0..dq.len() { if dq[i] == 0. { continue; } axpy64(g, dq[i], &h[(c0 + i) * n..(c0 + i + 1) * n]); } };
        for _ in 0..sweeps { let mut acc = 0usize;
            for blk in 0..n / 256 { let o = blk * 110; let d = f16(u16::from_le_bytes([b[o], b[o + 1]])) as f64; if d == 0. { continue; }
                for ib in 0..8 { let scv = (b[o + 106 + ib / 2] >> (4 * (ib % 2))) & 15; let db = d * (1 + 2 * scv as i32) as f64;
                    for k in 0..8 { let c0 = blk * 256 + ib * 32 + 4 * k; let qi = o + 2 + ib * 8 + k; let hb = o + 66 + ib; let si = o + 74 + ib * 4 + k / 2; let ssh = 4 * (k % 2);
                        // per-coordinate Newton target, rounded to odd levels -> 8 nearest grid tuples, signs from the target
                        let t: Vec<f64> = (0..4).map(|j| q[c0 + j] + g[c0 + j] / h[(c0 + j) * n + c0 + j].max(1e-30)).collect();
                        let mut ti = 0usize; for j in 0..4 { let m = ((t[j].abs() / db - 1.) * 0.5).round().clamp(0., 7.) as usize; ti |= m << (3 * j); }
                        let cur_s = (b[si] >> ssh) & 15; let new_s = (0..4).fold(0u8, |a, j| a | if t[j] < 0. || (t[j] == 0. && cur_s & (1 << j) != 0) { 1 << j } else { 0 });
                        let (mut best, mut bc) = (0f64, None); let mut dq = [0f64; 4];
                        for &gi in &lut[ti * NC3..(ti + 1) * NC3] { for sg in [new_s, cur_s] { for j in 0..4 { let v = db * g3(gi, j) as f64 * if sg & (1 << j) != 0 { -1. } else { 1. }; dq[j] = v - q[c0 + j]; }
                            let l = quad(&g, c0, &dq); if l < best { best = l; bc = Some((gi, sg)); } } }
                        if let Some((gi, sg)) = bc { for j in 0..4 { let v = db * g3(gi, j) as f64 * if sg & (1 << j) != 0 { -1. } else { 1. }; dq[j] = v - q[c0 + j]; q[c0 + j] = v; } apply(&mut g, c0, &dq);
                            b[qi] = (gi & 255) as u8; b[hb] = (b[hb] & !(1 << k)) | ((((gi >> 8) & 1) as u8) << k); b[si] = (b[si] & !(15 << ssh)) | (sg << ssh); acc += 1; } }
                    // sub-block scale +-1
                    let c0 = blk * 256 + ib * 32; let (mut best, mut bs) = (0f64, scv as i32);
                    for ns in [scv as i32 - 1, scv as i32 + 1] { if !(0..16).contains(&ns) { continue; } let f = (1 + 2 * ns) as f64 / (1 + 2 * scv as i32) as f64; let dq: Vec<f64> = (0..32).map(|i| q[c0 + i] * (f - 1.)).collect(); let l = quad(&g, c0, &dq); if l < best { best = l; bs = ns; } }
                    if bs != scv as i32 { let f = (1 + 2 * bs) as f64 / (1 + 2 * scv as i32) as f64; let dq: Vec<f64> = (0..32).map(|i| q[c0 + i] * (f - 1.)).collect(); apply(&mut g, c0, &dq); for i in 0..32 { q[c0 + i] *= f; }
                        b[o + 106 + ib / 2] = (b[o + 106 + ib / 2] & !(15 << (4 * (ib % 2)))) | ((bs as u8) << (4 * (ib % 2))); acc += 1; } } }
            if acc == 0 { break; } } } }
/// `wq rqprof`: ReQuant cost split on a correlated H (n 2048, r 256): init g vs sweeps, accepted moves per sweep
fn rqprof() { let (n, r, k) = (2048usize, 256usize, 3000usize); let mut s = 7u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % 20001) as f32 / 10000. - 1. };
    let mut x = vec![0f32; k * n]; for t in 0..k { let c = rnd(); for i in 0..n { x[t * n + i] = rnd() + 0.7 * c * ((i % 13) as f32 / 13.); } }
    let mut h = vec![0f64; n * n]; for t in 0..k { let xt = &x[t * n..(t + 1) * n]; for i in 0..n { let xi = xt[i] as f64; for j in 0..=i { h[i * n + j] += xi * xt[j] as f64; } } } for i in 0..n { for j in 0..i { h[j * n + i] = h[i * n + j]; } }
    damp(&mut h, n, 0.01); let imp: Vec<f32> = (0..n).map(|i| h[i * n + i] as f32).collect(); let u = hinv_upper(&h, n);
    let w0: Vec<f32> = (0..r * n).map(|_| rnd() * 0.02).collect(); let mut w = w0.clone(); let p = gptq_pack(&mut w, r, n, &u, &imp);
    let dq = |p: &[u8]| p.chunks(rowbytes(23, n)).flat_map(|b| deq_row(23, b, n)).collect::<Vec<_>>(); let (a0, s0) = relerr(&w0, &dq(&p), n, Some(&h));
    for sw in [0usize, 1, 2, 4, 8] { let mut pp = p.clone(); let t = std::time::Instant::now(); requant_iq4(&mut pp, &w0, r, n, &h, sw); let (a1, _) = relerr(&w0, &dq(&pp), n, Some(&h));
        println!("sweeps {sw}: {:.2}s  H-err {:.5} -> {:.5} ({:.1}% less)", t.elapsed().as_secs_f64(), a0 / s0, a1 / s0, 100. * (1. - a1 / a0)); } }
/// G = E H (- W C^T) for all rows, blocked: each H row is streamed once per 32 weight rows (H is 32 MB at n 2048, so per-row streaming was memory bound)
#[inline(always)] fn rq_init(pk: &[u8], w: &[f32], r: usize, n: usize, h: &[f64], c: Option<&[f64]>, ty: u32) -> Vec<f64> {
    let rb = rowbytes(ty, n); let mut g = vec![0f64; r * n]; const RB: usize = 32;
    for r0 in (0..r).step_by(RB) { let r1 = (r0 + RB).min(r);
        let e: Vec<Vec<f64>> = (r0..r1).map(|row| { let q = deq_row(ty, &pk[row * rb..(row + 1) * rb], n); (0..n).map(|k| (w[row * n + k] - q[k]) as f64).collect() }).collect();
        let wr: Vec<Vec<f64>> = if c.is_some() { (r0..r1).map(|row| w[row * n..(row + 1) * n].iter().map(|&v| v as f64).collect()).collect() } else { Vec::new() };
        for i in 0..n { let hi = &h[i * n..(i + 1) * n]; for (k, ek) in e.iter().enumerate() { g[(r0 + k) * n + i] = dot64(hi, ek); }
            if let Some(c) = c { let ci = &c[i * n..(i + 1) * n]; for (k, wk) in wr.iter().enumerate() { g[(r0 + k) * n + i] -= dot64(ci, wk); } } } }
    g }
/// in-place unnormalized Walsh-Hadamard transform (length power of two)
fn fwht(v: &mut [f32]) { let n = v.len(); let mut h = 1; while h < n { for i in (0..n).step_by(2 * h) { for j in i..i + h { let (a, b) = (v[j], v[j + h]); v[j] = a + b; v[j + h] = a - b; } } h *= 2; } }
/// fixed random +-1 diagonal for the rotation (seeded; the engine must use the same seed)
fn rsign(n: usize, seed: u64) -> Vec<f32> { let mut s = 0x9E3779B97F4A7C15u64 ^ seed.wrapping_mul(0xD1B54A32D192ED03); (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; if s & 1 == 1 { -1. } else { 1. } }).collect() }
// ---------------------------------------------------------------- E1-37 act-order GPTQ with static scales (IQ4_XS; format unchanged)
/// columns processed by descending H_ii (2611.01669: gate/up act-order ~ Hadamard); sub-block scales fixed upfront from the original weights
fn gptq_pack_ao(w: &[f32], r: usize, n: usize, h: &[f64], imp: &[f32]) -> Vec<u8> { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { gptq_ao_avx(w, r, n, h, imp) } } else { gptq_ao_g(w, r, n, h, imp) } }
#[target_feature(enable = "avx2,fma")] unsafe fn gptq_ao_avx(w: &[f32], r: usize, n: usize, h: &[f64], imp: &[f32]) -> Vec<u8> { gptq_ao_g(w, r, n, h, imp) }
#[inline(always)] fn gptq_ao_g(w: &[f32], r: usize, n: usize, h: &[f64], imp: &[f32]) -> Vec<u8> {
    let mut perm: Vec<usize> = (0..n).collect(); perm.sort_by(|&a, &b| h[b * n + b].partial_cmp(&h[a * n + a]).unwrap());
    let hp: Vec<f64> = (0..n * n).map(|k| h[perm[k / n] * n + perm[k % n]]).collect(); let u = hinv_upper(&hp, n); let uf: Vec<f32> = u.iter().map(|&v| v as f32).collect();
    let (mut dd, mut ll, mut dl) = (vec![0f32; r * n / 256], vec![0i32; r * n / 32], vec![0f32; r * n / 32]);
    for row in 0..r { for sb in 0..n / 256 { let x = &w[row * n + sb * 256..row * n + sb * 256 + 256]; let mut s = [0f32; 8];
        for ib in 0..8 { s[ib] = best_scale(&x[ib * 32..ib * 32 + 32], &imp[sb * 256 + ib * 32..sb * 256 + ib * 32 + 32]); }
        let (d, l) = sb_scales(&s); dd[row * n / 256 + sb] = d; for ib in 0..8 { ll[row * n / 32 + sb * 8 + ib] = l[ib]; dl[row * n / 32 + sb * 8 + ib] = d * l[ib] as f32; } } }
    let mut wp: Vec<f32> = (0..r * n).map(|k| w[(k / n) * n + perm[k % n]]).collect(); let mut ix = vec![0u8; r * n];
    const B: usize = 128; let mut eb = vec![0f32; r * B];
    for c0 in (0..n).step_by(B) { let c1 = (c0 + B).min(n);
        for c in c0..c1 { let ucc = u[c * n + c]; let urow = &uf[c * n + c + 1..c * n + c1]; let oc = perm[c];
            for row in 0..r { let x = wp[row * n + c]; let s = dl[row * n / 32 + oc / 32]; let k = if s != 0. { near(x / s) } else { 8 }; let qv = if s != 0. { s * KV[k] } else { 0. };
                ix[row * n + oc] = k as u8; let e = ((x - qv) as f64 / ucc) as f32; eb[row * B + c - c0] = e;
                for (wj, &uj) in wp[row * n + c + 1..row * n + c1].iter_mut().zip(urow) { *wj -= e * uj; } } }
        if c1 < n { for row in 0..r { let wr = &mut wp[row * n + c1..(row + 1) * n]; for k in 0..c1 - c0 { let e = eb[row * B + k]; if e == 0. { continue; }
            for (wj, &uj) in wr.iter_mut().zip(&uf[(c0 + k) * n + c1..(c0 + k + 1) * n]) { *wj -= e * uj; } } } } }
    pack_iq4(r, n, &dd, &ll, &ix) }
/// IQ3_S act-order: groups of 4 columns ordered by sum H_ii, static sub-block scales from the original weights (format unchanged)
fn gptq3_pack_ao(w: &[f32], r: usize, n: usize, h: &[f64], imp: &[f32], lut: &[u16]) -> Vec<u8> { if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { gptq3_ao_avx(w, r, n, h, imp, lut) } } else { gptq3_ao_g(w, r, n, h, imp, lut) } }
#[target_feature(enable = "avx2,fma")] unsafe fn gptq3_ao_avx(w: &[f32], r: usize, n: usize, h: &[f64], imp: &[f32], lut: &[u16]) -> Vec<u8> { gptq3_ao_g(w, r, n, h, imp, lut) }
#[inline(always)] fn gptq3_ao_g(w: &[f32], r: usize, n: usize, h: &[f64], imp: &[f32], lut: &[u16]) -> Vec<u8> {
    let ng = n / 4; let mut go: Vec<usize> = (0..ng).collect(); let gw = |g: usize| (0..4).map(|j| h[(4 * g + j) * n + 4 * g + j]).sum::<f64>(); go.sort_by(|&a, &b| gw(b).partial_cmp(&gw(a)).unwrap());
    let perm: Vec<usize> = go.iter().flat_map(|&g| (0..4).map(move |j| 4 * g + j)).collect();
    let hp: Vec<f64> = (0..n * n).map(|k| h[perm[k / n] * n + perm[k % n]]).collect(); let u = hinv_upper(&hp, n); let uf: Vec<f32> = u.iter().map(|&v| v as f32).collect();
    let nsb = n / 256; let (mut dd, mut sc, mut gi, mut sg, mut db) = (vec![0f32; r * nsb], vec![0u8; r * n / 32], vec![0u16; r * ng], vec![0u8; r * ng], vec![0f32; r * n / 32]);
    for row in 0..r { for sb in 0..nsb { let x = &w[row * n + sb * 256..row * n + sb * 256 + 256]; let mut s = [0f32; 8];
        for ib in 0..8 { s[ib] = best_scale3(&x[ib * 32..ib * 32 + 32], &imp[sb * 256 + ib * 32..sb * 256 + ib * 32 + 32], lut); }
        let m = s.iter().fold(0f32, |a, &b| a.max(b)); let d = f16(f2h(m / 31.)); dd[row * nsb + sb] = d;
        for ib in 0..8 { let k = if d > 0. { ((s[ib] / d - 1.) * 0.5).round().clamp(0., 15.) as u8 } else { 0 }; sc[row * n / 32 + sb * 8 + ib] = k; db[row * n / 32 + sb * 8 + ib] = d * (1 + 2 * k as i32) as f32; } } }
    let mut wp: Vec<f32> = (0..r * n).map(|k| w[(k / n) * n + perm[k % n]]).collect();
    const B: usize = 128; let mut eb = vec![0f32; r * B];
    for c0 in (0..n).step_by(B) { let c1 = (c0 + B).min(n);
        for c in (c0..c1).step_by(4) { let og = perm[c] / 4;
            for row in 0..r { let x: [f32; 4] = wp[row * n + c..row * n + c + 4].try_into().unwrap(); let s = db[row * n / 32 + og / 8];
                let (g, sgn, q) = q3grp(&x, s, lut); gi[row * ng + og] = g; sg[row * ng + og] = sgn;
                for j in 0..4 { let e = ((x[j] - q[j]) as f64 / u[(c + j) * n + c + j]) as f32; eb[row * B + c + j - c0] = e;
                    if c + 4 < c1 { for (wj, &uj) in wp[row * n + c + 4..row * n + c1].iter_mut().zip(&uf[(c + j) * n + c + 4..(c + j) * n + c1]) { *wj -= e * uj; } } } } }
        if c1 < n { for row in 0..r { let wr = &mut wp[row * n + c1..(row + 1) * n]; for k in 0..c1 - c0 { let e = eb[row * B + k]; if e == 0. { continue; }
            for (wj, &uj) in wr.iter_mut().zip(&uf[(c0 + k) * n + c1..(c0 + k + 1) * n]) { *wj -= e * uj; } } } } }
    let mut o = Vec::with_capacity(r * nsb * 110);
    for row in 0..r { for sb in 0..nsb { let g0 = row * ng + sb * 64; o.extend(f2h(dd[row * nsb + sb]).to_le_bytes());
        for k in 0..64 { o.push((gi[g0 + k] & 255) as u8); }
        for ib in 0..8 { let mut hh = 0u8; for k in 0..8 { if gi[g0 + ib * 8 + k] & 256 != 0 { hh |= 1 << k; } } o.push(hh); }
        for ib in 0..8 { for l in 0..4 { o.push(sg[g0 + ib * 8 + 2 * l] | (sg[g0 + ib * 8 + 2 * l + 1] << 4)); } }
        for k in 0..4 { o.push(sc[row * n / 32 + sb * 8 + 2 * k] | (sc[row * n / 32 + sb * 8 + 2 * k + 1] << 4)); } } }
    o }
/// shrink off-diagonal entries of H toward its diagonal: H <- (1-a) H + a diag(H) (low-rank calibration H, n > tokens)
fn shrink(h: &mut [f64], n: usize, a: f64) { if a <= 0. { return; } for i in 0..n { for j in 0..n { if i != j { h[i * n + j] *= 1. - a; } } } }
fn envf(k: &str, d: f64) -> f64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
/// Ledoit-Wolf shrinkage of H = sum g^2 x x^T toward mu*I: returns the damp fraction lambda = rho/(1-rho) for damp() (rho = min(1, b^2/d^2))
fn lw_damp(xs: &[Vec<f32>], gs: &[f32], h: &[f64], n: usize) -> f64 {
    let t = xs.len().max(1) as f64; let mu = (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64 / t;
    let s2 = h.iter().map(|v| (v / t) * (v / t)).sum::<f64>(); let d2 = (s2 - n as f64 * mu * mu).max(1e-30);
    let w4: f64 = xs.iter().zip(gs).map(|(x, &g)| { let nx: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum(); ((g * g) as f64 * nx).powi(2) }).sum();
    let b2 = ((w4 - t * s2) / (t * t)).max(0.); let rho = (b2 / d2).min(0.999); rho / (1. - rho) }
/// `wq usage hdir`: per layer, routed gate mass per expert over the hdump tokens (E1-40: how skewed is expert use?)
fn usage_mode(a: &[String]) { let hf = Hf::new(&a[2]); let d = 2048;
    for il in 0..40 { let p = format!("{}/hdump.{il}.f32", a[2]); let raw = std::fs::read(&p).unwrap(); let hd: Vec<f32> = raw.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let rt = bf(&hf.get(&format!("model.language_model.layers.{il}.mlp.gate.weight"))); let nt = hd.len() / d; let mut m = vec![0f64; 256];
        for t in 0..nt { let x = &hd[t * d..(t + 1) * d]; let lg: Vec<f32> = (0..256).map(|e| rt[e * d..(e + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum()).collect();
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let pp: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
            let mut idx: Vec<usize> = (0..256).collect(); idx.sort_by(|&i, &j| pp[j].partial_cmp(&pp[i]).unwrap()); let ws: f32 = idx[..8].iter().map(|&i| pp[i]).sum();
            for &e in &idx[..8] { m[e] += ((pp[e] / ws) as f64).powi(2); } }
        let tot: f64 = m.iter().sum(); let mut s = m.clone(); s.sort_by(|x, y| y.partial_cmp(x).unwrap());
        let share = |k: usize| s[..k].iter().sum::<f64>() / tot; println!("L{il} g2-mass share top16 {:.3} top32 {:.3} top64 {:.3} top128 {:.3}", share(16), share(32), share(64), share(128)); } }
/// `wq fixkv src.gguf broken.gguf out.gguf`: repair builds made between 14fd101 and the fix (KV block was not written): insert src's KV block, keep tensor infos + data
fn fixkv_mode(a: &[String]) { use std::io::{BufReader, BufWriter, Write};
    let mut r = gguf::R(BufReader::new(std::fs::File::open(&a[2]).unwrap())); assert_eq!(&r.b::<4>(), b"GGUF"); let _ = r.u32(); let (_, nkv) = (r.u64(), r.u64());
    let kv0 = r.0.stream_position().unwrap(); let mut align = 32u64; for _ in 0..nkv { let k = r.s(); let t = r.u32(); let v = r.skip(t); if k == "general.alignment" { align = v.unwrap_or(32); } } let kv1 = r.0.stream_position().unwrap();
    let mut kvb = vec![0u8; (kv1 - kv0) as usize]; r.0.seek(SeekFrom::Start(kv0)).unwrap(); r.0.read_exact(&mut kvb).unwrap();
    let mut b = gguf::R(BufReader::new(std::fs::File::open(&a[3]).unwrap())); assert_eq!(&b.b::<4>(), b"GGUF"); let ver = b.u32(); let (nt, nkv2) = (b.u64(), b.u64()); assert_eq!(nkv2, nkv, "rotated build: KV count differs, not handled");
    let ti0 = b.0.stream_position().unwrap(); for _ in 0..nt { let _ = b.s(); let nd = b.u32(); for _ in 0..nd { let _ = b.u64(); } let _ = b.u32(); let _ = b.u64(); } let ti1 = b.0.stream_position().unwrap();
    let mut tib = vec![0u8; (ti1 - ti0) as usize]; b.0.seek(SeekFrom::Start(ti0)).unwrap(); b.0.read_exact(&mut tib).unwrap(); let d0 = ti1.div_ceil(align) * align;
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(&a[4]).unwrap()); w.write_all(b"GGUF").unwrap(); w.write_all(&ver.to_le_bytes()).unwrap(); w.write_all(&nt.to_le_bytes()).unwrap(); w.write_all(&nkv.to_le_bytes()).unwrap();
    w.write_all(&kvb).unwrap(); w.write_all(&tib).unwrap(); let pos = 24 + kvb.len() as u64 + tib.len() as u64; w.write_all(&vec![0u8; (pos.div_ceil(align) * align - pos) as usize]).unwrap();
    let mut f = std::fs::File::open(&a[3]).unwrap(); f.seek(SeekFrom::Start(d0)).unwrap(); let n = std::io::copy(&mut f, &mut w).unwrap(); w.flush().unwrap(); eprintln!("fixkv: {} data bytes copied -> {}", n, a[4]); }
/// f32 dot with 8 independent accumulators (lets the compiler vectorize; iterator .sum() stays scalar because of FP ordering)
#[inline] fn dotf(a: &[f32], b: &[f32]) -> f32 { let mut s = [0f32; 8]; let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8)); let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) { for k in 0..8 { s[k] += x[k] * y[k]; } } let mut t: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum(); for v in s { t += v; } t }

// ---------------------------------------------------------------- E1-47 Stage A: channel-major down projection
/// RTN IQ4_XS (per-32-block MSE-optimal scale, unit importance) of `rows` x `n` f32 values; accumulates squared error / energy.
fn rtn_pack_iq4(t: &[f32], rows: usize, n: usize, e2: &mut f64, x2: &mut f64) -> Vec<u8> { let ones = [1f32; 32]; let ns = n / 256;
    let (mut dd, mut ll, mut ix) = (vec![0f32; rows * ns], vec![0i32; rows * ns * 8], vec![0u8; rows * n]);
    for row in 0..rows { for sb in 0..ns { let mut sv = [0f32; 8]; for ib in 0..8 { let o0 = row * n + sb * 256 + ib * 32; sv[ib] = best_scale(&t[o0..o0 + 32], &ones); }
        let (d, l) = sb_scales(&sv); dd[row * ns + sb] = d; for ib in 0..8 { ll[(row * ns + sb) * 8 + ib] = l[ib]; let dl = d * l[ib] as f32;
            for q in 0..32 { let o0 = row * n + sb * 256 + ib * 32 + q; let k = if dl != 0. { near(t[o0] / dl) } else { 8 }; ix[o0] = k as u8; let y = if dl != 0. { dl * KV[k] } else { 0. }; *e2 += ((t[o0] - y) as f64).powi(2); *x2 += (t[o0] as f64).powi(2); } } } }
    pack_iq4(rows, n, &dd, &ll, &ix) }
/// `wq tdown src.gguf dst.gguf`: copy src, drop *_hi / ffn_exp_map, store every IQ4_XS ffn_down_exps (512 x 2048 x 256) transposed as
/// 2048 x 512 x 256 (row j = channel j, IQ4_XS blocks along the 2048 outputs; RTN = per-row MSE-optimal, no H since rows are independent),
/// marked by KV croc.down_t = 1. Lets the engine read only the selected channels of the down projection (ENG_CH).
fn tdown_mode(a: &[String]) {
    let (src, dst) = (&a[2], &a[3]); use std::io::{BufReader, BufWriter, Write};
    let mut r = gguf::R(BufReader::new(std::fs::File::open(src).unwrap())); assert_eq!(&r.b::<4>(), b"GGUF"); let ver = r.u32(); let (nt, nkv) = (r.u64(), r.u64());
    let kv0 = r.0.stream_position().unwrap(); let mut align = 32u64;
    for _ in 0..nkv { let k = r.s(); let t = r.u32(); let v = r.skip(t); if k == "general.alignment" { align = v.unwrap_or(32); } }
    let kv1 = r.0.stream_position().unwrap();
    let ts: Vec<(String, Vec<u64>, u32, u64)> = (0..nt).map(|_| { let nm = r.s(); let nd = r.u32(); let dims: Vec<u64> = (0..nd).map(|_| r.u64()).collect(); let ty = r.u32(); let off = r.u64(); (nm, dims, ty, off) }).collect();
    let base = r.0.stream_position().unwrap().div_ceil(align) * align;
    let size = |dims: &[u64], ty: u32| -> u64 { let rest: u64 = dims[1..].iter().product(); (match ty { 0 => 4 * dims[0], 8 => dims[0] / 32 * 34, 14 => dims[0] / 256 * 210, 18 => dims[0] / 256 * 98, 21 => dims[0] / 256 * 110, 22 => dims[0] / 256 * 82, 23 => dims[0] / 256 * 136, 30 => 2 * dims[0], 1 => 2 * dims[0], 12 => dims[0] / 256 * 144, 13 => dims[0] / 256 * 176, 10 => dims[0] / 256 * 84, 11 => dims[0] / 256 * 110, 16 => dims[0] / 256 * 66, 19 => dims[0] / 256 * 74, 20 => dims[0] / 32 * 18, 2 => dims[0] / 32 * 18, 3 => dims[0] / 32 * 20, 6 => dims[0] / 32 * 22, 7 => dims[0] / 32 * 24, _ => panic!("type {ty}") }) * rest };
    // E1-50 WQ_DENSE=1: every 2-D Q8_0 blk.* tensor (mixer projections, shared expert) is requantized to IQ4_XS (RTN from the Q8_0 values);
    // WQ_DENSE_ONLY=1 writes only those tensors (overlay file for ENG_DENSE, ~0.7 GB instead of a full model copy)
    let dense = std::env::var("WQ_DENSE").is_ok(); let dpat: Vec<String> = std::env::var("WQ_DPAT").map(|v| v.split(',').map(String::from).collect()).unwrap_or_default(); // optional name filter
    let isq = |i: usize| dense && ts[i].2 == 8 && ts[i].0.starts_with("blk.") && ts[i].1.len() == 2 && ts[i].1[0] % 256 == 0 && (dpat.is_empty() || dpat.iter().any(|q| ts[i].0.contains(q.as_str())));
    let only = std::env::var("WQ_DENSE_ONLY").is_ok();
    let keep: Vec<usize> = (0..ts.len()).filter(|&i| !ts[i].0.ends_with("_hi.weight") && !ts[i].0.ends_with("ffn_exp_map.weight") && (!only || isq(i))).collect();
    let isd = |i: usize| ts[i].0.ends_with("ffn_down_exps.weight") && ts[i].2 == 23 && ts[i].1 == [512, 2048, 256];
    let mut out: Vec<(String, Vec<u64>, u32, u64)> = keep.iter().map(|&i| { let mut t = ts[i].clone(); if isd(i) { t.1 = vec![2048, 512, 256]; } if isq(i) { t.2 = 23; } t }).collect();
    let mut order: Vec<usize> = (0..out.len()).collect(); order.sort_by_key(|&j| ts[keep[j]].3); let mut off = 0u64;
    for &j in &order { out[j].3 = off; off = (off + size(&out[j].1, out[j].2)).div_ceil(align) * align; }
    let mut f = std::fs::File::open(src).unwrap(); let mut kvb = vec![0u8; (kv1 - kv0) as usize]; f.seek(SeekFrom::Start(kv0)).unwrap(); f.read_exact(&mut kvb).unwrap();
    let k = b"croc.down_t"; let had = kvb.windows(k.len()).any(|w| w == k); if !had { kvb.extend((k.len() as u64).to_le_bytes()); kvb.extend(k); kvb.extend(4u32.to_le_bytes()); kvb.extend(1u32.to_le_bytes()); }
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(dst).unwrap());
    w.write_all(b"GGUF").unwrap(); w.write_all(&ver.to_le_bytes()).unwrap(); w.write_all(&(out.len() as u64).to_le_bytes()).unwrap(); w.write_all(&(nkv + if had { 0 } else { 1 }).to_le_bytes()).unwrap(); w.write_all(&kvb).unwrap();
    let mut pos = 24 + kvb.len() as u64;
    for t in &out { w.write_all(&(t.0.len() as u64).to_le_bytes()).unwrap(); w.write_all(t.0.as_bytes()).unwrap(); w.write_all(&(t.1.len() as u32).to_le_bytes()).unwrap();
        for d in &t.1 { w.write_all(&d.to_le_bytes()).unwrap(); } w.write_all(&t.2.to_le_bytes()).unwrap(); w.write_all(&t.3.to_le_bytes()).unwrap(); pos += 8 + t.0.len() as u64 + 4 + 8 * t.1.len() as u64 + 12; }
    let nb = pos.div_ceil(align) * align; w.write_all(&vec![0u8; (nb - pos) as usize]).unwrap(); let mut wpos = 0u64; let (mut se, mut sx) = (0f64, 0f64);
    for &j in &order { let i = keep[j]; let sz0 = size(&ts[i].1, ts[i].2); let mut b = vec![0u8; sz0 as usize]; f.seek(SeekFrom::Start(base + ts[i].3)).unwrap(); f.read_exact(&mut b).unwrap();
        let data = if isd(i) { let eb = 2048 * 272; let nth = 4; let parts: Vec<(Vec<u8>, f64, f64)> = std::thread::scope(|sc| { let hs: Vec<_> = (0..nth).map(|ti| { let b = &b; sc.spawn(move || {
                let (mut o, mut e2, mut x2) = (Vec::new(), 0f64, 0f64);
                for e in (ti * 256 / nth)..((ti + 1) * 256 / nth) { let m: Vec<f32> = b[e * eb..(e + 1) * eb].chunks(272).flat_map(|row| deq_row(23, row, 512)).collect(); // 2048 x 512
                    let t: Vec<f32> = (0..512 * 2048).map(|q| m[(q % 2048) * 512 + q / 2048]).collect(); // 512 x 2048
                    let ones = [1f32; 32]; let (mut dd, mut ll, mut ix) = (vec![0f32; 512 * 8], vec![0i32; 512 * 64], vec![0u8; 512 * 2048]);
                    for row in 0..512 { for sb in 0..8 { let mut sv = [0f32; 8]; for ib in 0..8 { let o0 = row * 2048 + sb * 256 + ib * 32; sv[ib] = best_scale(&t[o0..o0 + 32], &ones); }
                        let (d, l) = sb_scales(&sv); dd[row * 8 + sb] = d; for ib in 0..8 { ll[row * 64 + sb * 8 + ib] = l[ib]; let dl = d * l[ib] as f32;
                            for q in 0..32 { let o0 = row * 2048 + sb * 256 + ib * 32 + q; let k = if dl != 0. { near(t[o0] / dl) } else { 8 }; ix[o0] = k as u8; let y = if dl != 0. { dl * KV[k] } else { 0. }; e2 += ((t[o0] - y) as f64).powi(2); x2 += (t[o0] as f64).powi(2); } } } }
                    o.extend(pack_iq4(512, 2048, &dd, &ll, &ix)); }
                (o, e2, x2) }) }).collect(); hs.into_iter().map(|h| h.join().unwrap()).collect() });
            let mut o = Vec::with_capacity(sz0 as usize); for (p, e2, x2) in parts { o.extend(p); se += e2; sx += x2; } eprintln!("{} transposed, cum rel err {:.5}", ts[i].0, (se / sx).sqrt()); o }
            else if isq(i) { let (n, rows) = (ts[i].1[0] as usize, ts[i].1[1] as usize); let mut t: Vec<f32> = b.chunks(n / 32 * 34).flat_map(|r| deq_row(8, r, n)).collect();
                let (mut e2, mut x2) = (0f64, 0f64);
                // E1-51 WQ_DGPTQ=<dir>: tensors fed by the mixer input (hA.<il>.f32 from ENG_HACC) are GPTQ-quantized with that Hessian
                // slot of the input Hessian (engine ENG_HACC_SLOT): A mixer input, O ssm_out/attn_output input, M shexp gate/up input, S shexp down input
                let slot = [("attn_qkv.", 'A'), ("attn_gate.", 'A'), ("attn_q.", 'A'), ("attn_k.", 'A'), ("attn_v.", 'A'), ("ssm_out.", 'O'), ("attn_output.", 'O'),
                    ("ffn_gate_shexp.", 'M'), ("ffn_up_shexp.", 'M'), ("ffn_down_shexp.", 'S')].iter().find(|(k, _)| ts[i].0.contains(k)).map(|p| p.1);
                let hpath = std::env::var("WQ_DGPTQ").ok().zip(slot).map(|(d, sl)| format!("{d}/h{sl}.{}.f32", ts[i].0.split('.').nth(1).unwrap()))
                    .filter(|p| std::path::Path::new(p).exists());
                let o = if let Some(hp) = hpath { let hb = std::fs::read(&hp).unwrap(); let nt = u64::from_le_bytes(hb[..8].try_into().unwrap()) as f64;
                    let h: Vec<f64> = hb[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / nt).collect(); let w0 = t.clone();
                    let (q, pk) = gptq_iq4b(&mut t, rows, n, &h); for (a, b) in w0.iter().zip(&q) { e2 += ((a - b) as f64).powi(2); x2 += (*a as f64).powi(2); } eprint!("[GPTQ] "); pk }
                    else { rtn_pack_iq4(&t, rows, n, &mut e2, &mut x2) }; eprintln!("{} Q8_0->IQ4_XS rel err {:.5}", ts[i].0, (e2 / x2).sqrt()); o } else { b };
        let sz = size(&out[j].1, out[j].2); assert_eq!(data.len() as u64, sz, "{}", out[j].0); assert_eq!(wpos, out[j].3); w.write_all(&data).unwrap(); wpos += sz; let p2 = wpos.div_ceil(align) * align; w.write_all(&vec![0u8; (p2 - wpos) as usize]).unwrap(); wpos = p2; }
    w.flush().unwrap(); eprintln!("wrote {dst}");
}

/// E1-51 `wq dgerr model.gguf hAdir il,il,..`: for the Q8_0 mixer input projections of each layer (delta: attn_qkv, attn_gate; attention: attn_q/k/v),
/// every 8th row, relative output error tr(dW H dW^T)/tr(W H W^T) with H = hA.<il>.f32 (ENG_HACC) for RTN, RTN with imatrix diag(H), GPTQ (IQ4_XS).
fn dgerr_mode(a: &[String]) { let (path, dir) = (&a[2], &a[3]); let gf = Rd::open(path);
    for il in a[4].split(',').map(|v| v.parse::<usize>().unwrap()) {
        let hb = std::fs::read(format!("{dir}/hA.{il}.f32")).unwrap(); let nt = u64::from_le_bytes(hb[..8].try_into().unwrap());
        let n = 2048; let h: Vec<f64> = hb[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / nt as f64).collect();
        let imp: Vec<f32> = (0..n).map(|i| h[i * n + i] as f32 + 1e-8).collect(); let ones = vec![1f32; n];
        let names: Vec<&str> = if (il + 1) % 4 != 0 { vec!["attn_qkv", "attn_gate"] } else { vec!["attn_q", "attn_k", "attn_v"] };
        for nm in names { let (ty, off) = tensor(path, &format!("blk.{il}.{nm}.weight")); assert_eq!(ty, 8); let rb = n / 32 * 34;
            let (_r, inf, _b) = gguf::infos(path); let rows = inf.iter().find(|t| t.0 == format!("blk.{il}.{nm}.weight")).unwrap().1[1] as usize;
            let sel: Vec<usize> = (0..rows).step_by(8).collect(); let r = sel.len();
            let w: Vec<f32> = sel.iter().flat_map(|&row| deq_row(8, &gf.bytes(off + (row * rb) as u64, rb), n)).collect();
            let q0: Vec<f32> = w.chunks(n).flat_map(|x| rtn_iq4(x, &ones)).collect(); let q1: Vec<f32> = w.chunks(n).flat_map(|x| rtn_iq4(x, &imp)).collect();
            let mut wc = w.clone(); let q2 = gptq_iq4(&mut wc, r, n, &h);
            let f = |q: &[f32]| { let (e, s) = relerr(&w, q, n, Some(&h)); e / s };
            let (e0, e1, e2) = (f(&q0), f(&q1), f(&q2));
            println!("L{il} {nm} rows {r}/{rows} H-tokens {nt}: rel out err RTN {e0:.6} RTN-imat {e1:.6} GPTQ {e2:.6}  GPTQ/RTN {:.3}", e2 / e0); } } }
