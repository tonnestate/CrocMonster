//! E1: own Qwen3.6-35B-A3B (qwen35moe) forward pass in Rust, one token at a time, CPU (library; CLI examples/eng.rs, server examples/crocsrv.rs).
//! Reuses tools/gguf.rs (tensor table), tools/vdot.rs (bit-identical Q6_K/IQ3_XXS/IQ2_S x Q8_K dots), tools/iqtables.rs.
//! Graph = llama.cpp src/models/qwen35moe.cpp + ggml-cpu ops (gated_delta_net ops.cpp:10781, quantize_row_q8_K_ref, iq4_xs generic dot,
//! tiled flash attention ops.cpp:8741: Q in F32, K/V F16). Checked against llama.cpp traces by examples/engcmp.rs (ledger q14 E1-1).
#![allow(dead_code)]
#[path = "gguf.rs"] mod gguf;
#[path = "vdot.rs"] mod vdot;
#[path = "iqtables.rs"] mod iqtables;
use std::collections::HashMap;

const D: usize = 2048; const NL: usize = 40; const NE: usize = 256; const KE0: usize = 8; // trained top-k; ENG_K overrides (intelligence lever, E1-9)
fn ke() -> usize { static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *K.get_or_init(|| std::env::var("ENG_K").ok().and_then(|v| v.parse().ok()).unwrap_or(KE0)) } const FF: usize = 512;
fn kp() -> Option<f32> { static P: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new(); *P.get_or_init(|| std::env::var("ENG_KP").ok().and_then(|v| v.parse().ok())) }
fn contrib() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| std::env::var("ENG_CONTRIB").is_ok()) }
// E1-42 ENG_KL="il:k,il:k,..." per-layer k override (else ke())
fn kl(il: usize) -> usize { static K: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new(); K.get_or_init(|| { let mut v = vec![ke(); NL]; if let Ok(s) = std::env::var("ENG_KL") { for p in s.split(',') { if let Some((a, b)) = p.split_once(':') { v[a.trim().parse::<usize>().unwrap()] = b.trim().parse().unwrap(); } } } v })[il] }
// ENG_K2=k2 (2609.04575, port of llama patch CROC_MOE_K2): normalize the k selected weights by the top-k2 router mass (gain anchored to training k=8)
fn k2() -> Option<usize> { static K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new(); *K.get_or_init(|| std::env::var("ENG_K2").ok().and_then(|v| v.parse().ok())) }
fn kmax() -> usize { static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *K.get_or_init(|| std::env::var("ENG_KMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16)) }
pub static MASS: std::sync::Mutex<(f64, f64, f64, u64)> = std::sync::Mutex::new((0.0, 0.0, 0.0, 0)); // sum of router mass in top-4, top-8, top-16; count
// E1-42 ENG_CONTRIB=1: per layer, sum of relative drop error ||sum_{dropped} w_k y_k|| / ||y_moe|| keeping k0 = 4, 6 slots, by router order and by oracle contribution order; [r4, r6, o4, o6, count]
pub static CONTRIB: std::sync::Mutex<[[f64; 5]; 40]> = std::sync::Mutex::new([[0.0; 5]; 40]);
pub static KSUM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0); pub static KCNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const HK: usize = 16; const HV: usize = 32; const SD: usize = 128;          // delta net: k-heads, v-heads, head dim
const NH: usize = 16; const NKV: usize = 2; const HD: usize = 256; const NROT: usize = 64; // attention
const EPS: f32 = 1e-6; fn nthr() -> usize { static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *N.get_or_init(|| std::env::var("ENG_NTH").ok().and_then(|v| v.parse().ok()).unwrap_or(4)) } // threads (ENG_NTH, default 4; E1-16)
const KV_IQ4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

extern "C" { fn mmap(a: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8; fn madvise(a: *mut u8, len: usize, adv: i32) -> i32; fn munmap(a: *mut u8, len: usize) -> i32; }
/// MADV_WILLNEED on the pages of [p, p+len): asynchronous read-ahead of expert weights as soon as the router has chosen them
fn willneed(p: *const u8, len: usize) { let a = (p as usize) & !4095; unsafe { madvise(a as *mut u8, len + (p as usize - a), 3); } }

#[derive(Clone, Copy)] struct T { p: *const u8, n0: usize, n1: usize, ty: u32, rb: usize }
unsafe impl Send for T {} unsafe impl Sync for T {}
fn rowbytes(ty: u32, n: usize) -> usize { match ty { 0 => 4 * n, 8 => n / 32 * 34, 14 => n / 256 * 210, 18 => n / 256 * 98, 21 => n / 256 * 110, 22 => n / 256 * 82, 23 => n / 256 * 136, _ => panic!("type {ty}") } }
impl T {
    fn row(&self, r: usize) -> *const u8 { unsafe { self.p.add(r * self.rb) } }
    fn sub(&self, e: usize) -> T { T { p: unsafe { self.p.add(e * self.n1 * self.rb) }, ..*self } } // expert e of a 3-d tensor
    fn f32s(&self) -> &[f32] { unsafe { std::slice::from_raw_parts(self.p as *const f32, self.n0 * self.n1) } }
}

/// E1-54: ENG_Q80REF=1 = Q8_0 with the generic reference float order (old path); default mainline AVX2 order
fn q80ref() -> bool { static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *F.get_or_init(|| std::env::var("ENG_Q80REF").is_ok_and(|v| v == "1")) }
struct Tabs { g3: [u32; 256], sg: [u64; 128] }

// ---- Q8_K activation (quantize_row_q8_K_ref) ----
/// activation format for weight type ty: Q8_0 for Q8_0 weights (E1-29), else Q8_K
fn qact(ty: u32, x: &[f32]) -> Vec<u8> { if ty == 8 { vdot::q80(x) } else { q8k(x) } }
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

fn iq4xs_dot(nb: usize, x: *const u8, y: *const u8) -> f32 { static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); if !*S.get_or_init(|| std::env::var_os("ENG_IQ4S").is_some()) && vdot::avx2() { unsafe { iq4xs_avx2(nb, x, y) } } else { iq4xs_scalar(nb, x, y) } }

/// E1-19: integer sub-block sums by pshufb lookup + maddubs (exact), float accumulation in the scalar order -> bit-identical.
#[target_feature(enable = "avx2")]
unsafe fn iq4xs_avx2(nb: usize, x: *const u8, y: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let kv = _mm256_broadcastsi128_si256(_mm_loadu_si128(KV_IQ4.as_ptr() as *const __m128i)); let m4 = _mm256_set1_epi8(15); let one = _mm256_set1_epi16(1);
    let mut sumf = 0f32; let mut s = [0i32; 8];
    for i in 0..nb {
        let xb = x.add(i * 136); let yb = y.add(i * vdot::Q8KB);
        let d4d8 = vdot::f16(u16::from_le_bytes([*xb, *xb.add(1)])) * f32::from_le_bytes([*yb, *yb.add(1), *yb.add(2), *yb.add(3)]);
        let h = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as u32; let sl = xb.add(4);
        for k in 0..4 {
            let q = _mm256_loadu_si256(xb.add(8 + 32 * k) as *const __m256i);
            let vlo = _mm256_shuffle_epi8(kv, _mm256_and_si256(q, m4)); let vhi = _mm256_shuffle_epi8(kv, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
            let a = _mm256_loadu_si256(yb.add(4 + 64 * k) as *const __m256i); let b = _mm256_loadu_si256(yb.add(4 + 64 * k + 32) as *const __m256i);
            let (ylo, yhi) = (_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
            let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vlo), _mm256_sign_epi8(ylo, vlo)), one);
            let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vhi), _mm256_sign_epi8(yhi, vhi)), one);
            _mm256_storeu_si256(s.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(plo, phi));
            let ls = [(*sl.add(k) as u32 & 0xf) | ((h >> (4 * k) << 4) & 0x30), (*sl.add(k) as u32 >> 4) | ((h >> (4 * k) << 2) & 0x30)];
            for (j, l) in ls.into_iter().enumerate() { let d = d4d8 * (l as i32 - 32) as f32; sumf += d * (s[4 * j] + s[4 * j + 1] + s[4 * j + 2] + s[4 * j + 3]) as f32; }
        }
    }
    sumf
}

// E1-47: column norms ||d_j|| of an IQ4_XS down projection (n0 = FF inputs, n1 = D rows), cached per (layer, expert)
static DNORM: std::sync::Mutex<Option<std::collections::HashMap<(usize, usize), std::sync::Arc<Vec<f32>>>>> = std::sync::Mutex::new(None);
fn dnorm(il: usize, e: usize, d: &T) -> std::sync::Arc<Vec<f32>> {
    if let Some(v) = DNORM.lock().unwrap().get_or_insert_with(Default::default).get(&(il, e)) { return v.clone(); }
    let n0 = d.n0; let mut sq = vec![0f64; n0];
    if d.ty == 23 { for r in 0..d.n1 { let row = d.row(r); for b in 0..n0 / 256 { unsafe { let xb = row.add(b * 136); let dd = vdot::f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let mut h = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as u32; let sl = xb.add(4); let mut qs = xb.add(8); let mut o = b * 256;
        for ib2 in 0..4 { let ls = [(*sl.add(ib2) as u32 & 0xf) | ((h << 4) & 0x30), (*sl.add(ib2) as u32 >> 4) | ((h << 2) & 0x30)]; h >>= 4;
            for l in ls { let dl = dd * (l as i32 - 32) as f32; for j in 0..16 { let a = dl * KV_IQ4[(*qs.add(j) & 0xf) as usize] as f32; let c = dl * KV_IQ4[(*qs.add(j) >> 4) as usize] as f32; sq[o + j] += (a * a) as f64; sq[o + j + 16] += (c * c) as f64; } qs = qs.add(16); o += 32; } } } } } }
    else { sq.iter_mut().for_each(|v| *v = 1.0); }
    let v = std::sync::Arc::new(sq.iter().map(|x| x.sqrt() as f32).collect::<Vec<f32>>()); DNORM.lock().unwrap().as_mut().unwrap().insert((il, e), v.clone()); v
}
// E1-47 Stage A: channel-major down (wq tdown, croc.down_t): row j = channel j (IQ4_XS along the D outputs). y_c = sum_j a_cj deq(row_j);
// channels with a == 0 for every column (ENG_CH zeroed them) are never read. Output layout o[j * nc + c] as rows_n.
fn deq_iq4_row(row: *const u8, n: usize, y: &mut [f32]) { unsafe { for b in 0..n / 256 { let xb = row.add(b * 136); let dd = vdot::f16(u16::from_le_bytes([*xb, *xb.add(1)]));
    let mut h = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as u32; let sl = xb.add(4); let mut qs = xb.add(8); let mut o = b * 256;
    for ib2 in 0..4 { let ls = [(*sl.add(ib2) as u32 & 0xf) | ((h << 4) & 0x30), (*sl.add(ib2) as u32 >> 4) | ((h << 2) & 0x30)]; h >>= 4;
        for l in ls { let dl = dd * (l as i32 - 32) as f32; for j in 0..16 { y[o + j] = dl * KV_IQ4[(*qs.add(j) & 0xf) as usize] as f32; y[o + j + 16] = dl * KV_IQ4[(*qs.add(j) >> 4) as usize] as f32; } qs = qs.add(16); o += 32; } } } } }
pub static DT_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0); pub static DT_SKIP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
// E1-48: o += a * dequant(IQ4_XS row of len o.len()); per 32-sub-block the 16 values a*(dl*kv[i]) are formed once and gathered
// with two vpermps + blend. Same f32 products and adds as the scalar a*(dl*kv) loop -> bitwise identical.
/// TC-007E SSE2 path: the same products a * (dl * kv) and adds, in scalar form
unsafe fn axpy_iq4(row: *const u8, a: f32, o: &mut [f32]) {
    if vdot::avx2() { return axpy_iq4_avx2(row, a, o); }
    let kvf: [f32; 16] = std::array::from_fn(|i| KV_IQ4[i] as f32);
    for b in 0..o.len() / 256 { let xb = row.add(b * 136); let dd = vdot::f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let mut h = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as u32; let sl = xb.add(4); let mut qs = xb.add(8); let mut ob = b * 256;
        for ib2 in 0..4 { let ls = [(*sl.add(ib2) as u32 & 0xf) | ((h << 4) & 0x30), (*sl.add(ib2) as u32 >> 4) | ((h << 2) & 0x30)]; h >>= 4;
            for l in ls { let vd = dd * (l as i32 - 32) as f32;
                for j in 0..16 { let q = *qs.add(j); o[ob + j] += a * (vd * kvf[(q & 15) as usize]); o[ob + 16 + j] += a * (vd * kvf[(q >> 4) as usize]); }
                qs = qs.add(16); ob += 32; } } }
}
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_iq4_avx2(row: *const u8, a: f32, o: &mut [f32]) { use std::arch::x86_64::*;
    let kvf: [f32; 16] = std::array::from_fn(|i| KV_IQ4[i] as f32); let (klo, khi) = (_mm256_loadu_ps(kvf.as_ptr()), _mm256_loadu_ps(kvf.as_ptr().add(8)));
    let va = _mm256_set1_ps(a); let m4 = _mm256_set1_epi32(0xf); let op = o.as_mut_ptr();
    for b in 0..o.len() / 256 { let xb = row.add(b * 136); let dd = vdot::f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let mut h = u16::from_le_bytes([*xb.add(2), *xb.add(3)]) as u32; let sl = xb.add(4); let mut qs = xb.add(8); let mut ob = b * 256;
        for ib2 in 0..4 { let ls = [(*sl.add(ib2) as u32 & 0xf) | ((h << 4) & 0x30), (*sl.add(ib2) as u32 >> 4) | ((h << 2) & 0x30)]; h >>= 4;
            for l in ls { let vd = _mm256_set1_ps(dd * (l as i32 - 32) as f32);
                let (tlo, thi) = (_mm256_mul_ps(va, _mm256_mul_ps(vd, klo)), _mm256_mul_ps(va, _mm256_mul_ps(vd, khi)));
                for half in 0..2 { let q = _mm_loadl_epi64(qs.add(half * 8) as *const __m128i); let w = _mm256_cvtepu8_epi32(q);
                    for (wv, off) in [(w, 0usize), (_mm256_srli_epi32(w, 4), 16usize)] { let ix = _mm256_and_si256(wv, m4);
                        let g = _mm256_blendv_ps(_mm256_permutevar8x32_ps(tlo, ix), _mm256_permutevar8x32_ps(thi, ix), _mm256_castsi256_ps(_mm256_slli_epi32(ix, 28)));
                        let p = op.add(ob + off + half * 8); _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), g)); } }
                qs = qs.add(16); ob += 32; } } } }
fn down_t(d: &T, hs: &[Vec<f32>]) -> Vec<f32> { assert_eq!(d.ty, 23); let nc = hs.len(); let mut oc = vec![0f32; nc * D]; let (mut rd, mut sk) = (0, 0);
    // E1-48: fused dequant+axpy (no row buffer), same products a*(dl*kv) as before -> bitwise identical to the buffered version
    for r in 0..d.n1 { if hs.iter().all(|h| h[r] == 0.0) { sk += 1; continue; } rd += 1; let row = d.row(r);
        for c in 0..nc { let a = hs[c][r]; if a == 0.0 { continue; } unsafe { axpy_iq4(row, a, &mut oc[c * D..(c + 1) * D]) } } }
    DT_ROWS.fetch_add(rd, std::sync::atomic::Ordering::Relaxed); DT_SKIP.fetch_add(sk, std::sync::atomic::Ordering::Relaxed);
    let mut o = vec![0f32; D * nc]; for c in 0..nc { for j in 0..D { o[j * nc + c] = oc[c * D + j]; } } o }
fn iq4xs_scalar(nb: usize, x: *const u8, y: *const u8) -> f32 {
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
                21 => { vdot::iq3s_multi::<1>(nb, row, &ys, &mut v, &iqtables::IQ3S_GRID); v[0] }
                8 => { if q80ref() { vdot::q80_multi::<1>(w.n0 / 32, row, &ys, &mut v) } else { vdot::q80_multi_v::<1>(w.n0 / 32, row, &ys, &mut v) } v[0] }
                23 => iq4xs_dot(nb, row, xq.as_ptr()),
                t => panic!("type {t}"),
            };
        }
    }
}
fn mv(w: &T, x: &[f32], tb: &Tabs) -> Vec<f32> {
    assert_eq!(x.len(), w.n0);
    let xq = if w.ty == 0 { Vec::new() } else { qact(w.ty, x) };
    let mut out = vec![0f32; w.n1];
    if w.n1 < 1024 { rows(w, x, &xq, &mut out, 0, tb); return out; }
    let ch = w.n1.div_ceil(nthr());
    let parts: Vec<std::sync::Mutex<Vec<f32>>> = (0..nthr()).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    par(nthr(), &|i| { let (r0, r1) = (i * ch, ((i + 1) * ch).min(w.n1)); let mut o = vec![0f32; r1 - r0]; rows(w, x, &xq, &mut o, r0, tb); *parts[i].lock().unwrap() = o; });
    for (i, p) in parts.into_iter().enumerate() { let p = p.into_inner().unwrap(); out[i * ch..i * ch + p.len()].copy_from_slice(&p); }
    out
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let s: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let sc = 1.0 / ((s / x.len() as f64) as f32 + EPS).sqrt();
    x.iter().zip(w).map(|(&v, &g)| v * sc * g).collect()
}
fn l2(x: &mut [f32]) { let s: f64 = x.iter().map(|&v| (v * v) as f64).sum(); let sc = 1.0 / (s as f32).sqrt().max(EPS); x.iter_mut().for_each(|v| *v *= sc); }
/// ggml_vec_dot_f32, AVX2 path (vec.cpp:11, simd-mappings.h GGML_F32x8_REDUCE): 4 x 8-lane FMA accumulators, pairwise reduce, hadd, scalar tail
unsafe fn dotg(x: &[f32], y: &[f32]) -> f32 {
    if vdot::avx2() { return dotg_avx2(x, y); }
    // TC-007E SSE2 path: the 4 x 8 lane FMA accumulators and the reduction order of dotg_avx2 (bit-identical)
    let n = x.len(); let np = n & !31; let mut s = [[0f32; 8]; 4];
    let mut i = 0; while i < np { for j in 0..4 { for l in 0..8 { s[j][l] = x[i + 8 * j + l].mul_add(y[i + 8 * j + l], s[j][l]); } } i += 32; }
    let s0: [f32; 8] = std::array::from_fn(|l| (s[0][l] + s[2][l]) + (s[1][l] + s[3][l]));
    let t: [f32; 4] = std::array::from_fn(|l| s0[l] + s0[l + 4]);
    let mut r = (t[0] + t[1]) + (t[2] + t[3]);
    for i in np..n { r = x[i].mul_add(y[i], r); }
    r
}
#[target_feature(enable = "avx2,fma")]
unsafe fn dotg_avx2(x: &[f32], y: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len(); let np = n & !31; let mut s = [_mm256_setzero_ps(); 4];
    let mut i = 0; while i < np { for j in 0..4 { s[j] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8 * j)), _mm256_loadu_ps(y.as_ptr().add(i + 8 * j)), s[j]); } i += 32; }
    s[0] = _mm256_add_ps(s[0], s[2]); s[1] = _mm256_add_ps(s[1], s[3]); s[0] = _mm256_add_ps(s[0], s[1]);
    let t0 = _mm_add_ps(_mm256_castps256_ps128(s[0]), _mm256_extractf128_ps(s[0], 1)); let t1 = _mm_hadd_ps(t0, t0);
    let mut r = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
    for i in np..n { r = x[i].mul_add(y[i], r); }
    r
}
/// ggml_vec_mad_f32 (vec.h): y += x * v with fused multiply-add, 8 lanes
unsafe fn madg(y: &mut [f32], x: &[f32], v: f32) {
    if vdot::avx2() { return madg_avx2(y, x, v); }
    for i in 0..y.len() { y[i] = x[i].mul_add(v, y[i]); } // lane-wise FMA = madg_avx2
}
#[target_feature(enable = "avx2,fma")]
unsafe fn madg_avx2(y: &mut [f32], x: &[f32], v: f32) {
    use std::arch::x86_64::*;
    let n = y.len(); let np = n & !7; let vv = _mm256_set1_ps(v);
    let mut i = 0; while i < np { let p = y.as_mut_ptr().add(i); _mm256_storeu_ps(p, _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i)), vv, _mm256_loadu_ps(p))); i += 8; }
    for i in np..n { y[i] = x[i].mul_add(v, y[i]); }
}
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

struct M { t: HashMap<String, T>, hi: Vec<Option<([T; 2], Vec<i32>)>> }
impl M {
    fn g(&self, n: &str) -> T { *self.t.get(n).unwrap_or_else(|| panic!("missing {n}")) }
    fn l(&self, il: usize, n: &str) -> T { self.g(&format!("blk.{il}.{n}")) }
    /// E1-40 mixed precision: expert e of layer il, gate/up from the hi tensors (ffn_{gate,up}_exps_hi) when ffn_exp_map[e] >= 0, else from the base tensors
    fn xe(&self, il: usize, ts: [T; 3], e: usize) -> [T; 3] { if let Some((h, mp)) = &self.hi[il] { let k = mp[e]; if k >= 0 { return [h[0].sub(k as usize), h[1].sub(k as usize), ts[2].sub(e)]; } } ts.map(|t| t.sub(e)) }
}
#[derive(Clone)]
/// E1-A2: the KV cache holds the f16 bits of the f16-rounded K/V values (exactly the values the f32 cache held after f16r).
pub struct State { pub pos: usize, conv: Vec<Vec<f32>>, ssm: Vec<Vec<f32>>, k: Vec<Vec<u16>>, v: Vec<Vec<u16>> }

type Cols = Vec<Vec<f32>>;

/// rows r0..r1 of W times NC columns; returns (r1-r0) x nc row-major. Quantized types use the register-blocked multi kernels
/// (bit-identical per column to the single-column call).
// generic over borrowed or owned columns (static dispatch): the MoE grouping passes references, no column copies
fn rows_n<X: AsRef<[f32]>, Q: AsRef<[u8]>>(w: &T, xf: &[X], xq: &[Q], r0: usize, r1: usize, tb: &Tabs) -> Vec<f32> {
    let (nb, nc) = (w.n0 / 256, xf.len());
    let mut out = vec![0f32; (r1 - r0) * nc];
    // E1-A1 (V3): Q8_0 rows in pairs; activation scales converted once per call, each activation vector loaded once per row
    // pair. Bit-identical to q80_multi_v per row (vdot test); the ENG_Q80REF reference order keeps the single-row path below.
    if w.ty == 8 && !q80ref() {
        let nb8 = w.n0 / 32;
        let dys: Vec<Vec<f32>> = xq.iter().map(|q| vdot::q80_scales(q.as_ref())).collect();
        let mut r = r0;
        while r < r1 {
            let two = r + 1 < r1; let (x0, x1) = (w.row(r), w.row(if two { r + 1 } else { r }));
            let mut c = 0;
            while c < nc {
                let take = (nc - c).min(4);
                macro_rules! g2 { ($n:literal) => {{ let ys: [*const u8; $n] = std::array::from_fn(|k| xq[c + k].as_ref().as_ptr());
                    let ds: [&[f32]; $n] = std::array::from_fn(|k| dys[c + k].as_slice()); let (mut v0, mut v1) = ([0f32; $n], [0f32; $n]);
                    unsafe { vdot::q80_multi_v2::<$n>(nb8, x0, x1, &ys, &ds, &mut v0, &mut v1); }
                    out[(r - r0) * nc + c..][..$n].copy_from_slice(&v0); if two { out[(r + 1 - r0) * nc + c..][..$n].copy_from_slice(&v1); } }} }
                match take { 4 => g2!(4), 3 => g2!(3), 2 => g2!(2), _ => g2!(1) }
                c += take;
            }
            r += 2;
        }
        return out;
    }
    for r in r0..r1 {
        let row = w.row(r); let o = &mut out[(r - r0) * nc..][..nc];
        if w.ty == 0 { let wr = unsafe { std::slice::from_raw_parts(row as *const f32, w.n0) }; for c in 0..nc { o[c] = unsafe { dotg(wr, xf[c].as_ref()) }; } continue; }
        if w.ty == 23 { for c in 0..nc { o[c] = iq4xs_dot(nb, row, xq[c].as_ref().as_ptr()); } continue; }
        let mut c = 0;
        while c < nc {
            let take = (nc - c).min(4);
            macro_rules! go { ($n:literal) => {{ let ys: [*const u8; $n] = std::array::from_fn(|k| xq[c + k].as_ref().as_ptr()); let mut v = [0f32; $n];
                unsafe { match w.ty { 14 => vdot::q6k_multi::<$n>(nb, row, &ys, &mut v), 18 => vdot::iq3_multi::<$n>(nb, row, &ys, &mut v, &tb.g3, &tb.sg),
                    22 => vdot::iq2s_multi::<$n>(nb, row, &ys, &mut v, &iqtables::IQ2S_GRID), 21 => vdot::iq3s_multi::<$n>(nb, row, &ys, &mut v, &iqtables::IQ3S_GRID), 8 => if q80ref() { vdot::q80_multi::<$n>(w.n0 / 32, row, &ys, &mut v) } else { vdot::q80_multi_v::<$n>(w.n0 / 32, row, &ys, &mut v) }, t => panic!("type {t}") } }
                o[c..c + $n].copy_from_slice(&v); }} }
            match take { 4 => go!(4), 3 => go!(3), 2 => go!(2), _ => go!(1) }
            c += take;
        }
    }
    out
}
/// W times every column (threads over rows); returns one output vector per column
fn mm(w: &T, xs: &[Vec<f32>], tb: &Tabs) -> Cols {
    let nc = xs.len();
    let xq: Vec<Vec<u8>> = if w.ty == 0 { Vec::new() } else { xs.iter().map(|x| qact(w.ty, x)).collect() };
    // E1-14: was 1024 (router 256 rows, shexp 512 rows ran serial). E1-55: ENG_SPLIT items per thread (default 1 = old static quarters);
    // more items let the pool's fetch_add queue rebalance when a thread is preempted (shared host, slice quota)
    let sp = { static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *S.get_or_init(|| std::env::var("ENG_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(1)) };
    let nt = if w.n1 * nc < 128 { 1 } else { (nthr() * sp).min(w.n1 / 32).max(1) };
    let ch = w.n1.div_ceil(nt);
    let slots: Vec<std::sync::Mutex<Vec<f32>>> = (0..nt).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    par(nt, &|i| *slots[i].lock().unwrap() = rows_n(w, xs, &xq, i * ch, ((i + 1) * ch).min(w.n1), tb));
    let parts: Vec<Vec<f32>> = slots.into_iter().map(|s| s.into_inner().unwrap()).collect();
    let mut out = vec![vec![0f32; w.n1]; nc];
    for (i, p) in parts.iter().enumerate() { for (k, r) in p.chunks(nc).enumerate() { for c in 0..nc { out[c][i * ch + k] = r[c]; } } }
    out
}

/// E1-51 ENG_HACC=<dir> ENG_HACC_N=<tokens>: accumulate H_il = sum x x^T (f32, upper+lower) of the mixer inputs per layer; once layer il has seen
/// N tokens its H is written to <dir>/hA.<il>.f32 (2048 x 2048 f32) together with the token count, and accumulation for il stops.
static HACC: std::sync::Mutex<Vec<(usize, Vec<f32>)>> = std::sync::Mutex::new(Vec::new());
/// slot: 'A' mixer input (attn_norm out, feeds qkv/gate/q/k/v), 'O' input of ssm_out/attn_output, 'M' MoE input (feeds shexp gate/up), 'S' shexp down input.
/// ENG_HACC_SLOT selects one slot per run (default A; O needs 64 MB per layer). File <dir>/h<slot>.<il>.f32 = u64 tokens + dim x dim f32.
fn hacc(slot: char, il: usize, xs: &[Vec<f32>]) { if std::env::var("ENG_HACC_SLOT").ok().and_then(|v| v.chars().next()).unwrap_or('A') != slot { return; }
    let nmax: usize = std::env::var("ENG_HACC_N").ok().and_then(|v| v.parse().ok()).unwrap_or(4096); let d = xs[0].len();
    let mut g = HACC.lock().unwrap(); if g.is_empty() { *g = (0..NL).map(|_| (0, Vec::new())).collect(); } let (n, h) = &mut g[il]; if *n >= nmax { return; }
    if h.is_empty() { *h = vec![0f32; d * d]; } let hp = h.as_mut_ptr() as usize;
    par(nthr(), &|ti| { let h = unsafe { std::slice::from_raw_parts_mut(hp as *mut f32, d * d) }; for i in (ti..d).step_by(nthr()) { let r = &mut h[i * d..(i + 1) * d]; for x in xs { let a = x[i]; for j in 0..d { r[j] += a * x[j]; } } } });
    *n += xs.len(); if *n >= nmax { let dir = std::env::var("ENG_HACC").unwrap(); let mut b: Vec<u8> = Vec::with_capacity(d * d * 4 + 8); b.extend((*n as u64).to_le_bytes());
        for v in h.iter() { b.extend(v.to_le_bytes()); } std::fs::write(format!("{dir}/h{slot}.{il}.f32"), b).unwrap(); *h = Vec::new(); } }
fn hacc_on() -> bool { static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ON.get_or_init(|| std::env::var("ENG_HACC").is_ok()) }
pub static DT: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9]; // ns: in-mm, recur, out-mm, attn-layer, moe: router, fetch, experts, shexp, combine
fn dt_add(i: usize, t: std::time::Instant) { DT[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
fn delta_layer(m: &M, il: usize, xs: &Cols, st: &mut State, tb: &Tabs) -> Cols {
    let t0 = std::time::Instant::now();
    let qkvs = mm(&m.l(il, "attn_qkv.weight"), xs, tb);         // 8192 = q 2048 | k 2048 | v 4096
    let zs = mm(&m.l(il, "attn_gate.weight"), xs, tb);          // 4096
    let betas = mm(&m.l(il, "ssm_beta.weight"), xs, tb);
    let alphas = mm(&m.l(il, "ssm_alpha.weight"), xs, tb);
    dt_add(0, t0); let t0 = std::time::Instant::now();
    let (dt, a, cw, nw) = (m.l(il, "ssm_dt.bias"), m.l(il, "ssm_a"), m.l(il, "ssm_conv1d.weight"), m.l(il, "ssm_norm.weight"));
    let (dt, a, cw, nw) = (dt.f32s(), a.f32s(), cw.f32s(), nw.f32s());
    let mut outs = Vec::with_capacity(xs.len());
    for t in 0..xs.len() {
        let (qkv, z, beta, alpha) = (&qkvs[t], &zs[t], &betas[t], &alphas[t]);
        let cs = &mut st.conv[il];                              // 3 previous qkv rows
        let mut c = vec![0f32; 8192];
        for ch in 0..8192 {
            let mut s = 0f32;
            for k in 0..3 { s += cs[k * 8192 + ch] * cw[ch * 4 + k]; }
            s += qkv[ch] * cw[ch * 4 + 3];
            c[ch] = silu(s);
        }
        cs.copy_within(8192.., 0); cs[2 * 8192..].copy_from_slice(qkv);
        for h in 0..HK { l2(&mut c[h * SD..(h + 1) * SD]); l2(&mut c[2048 + h * SD..2048 + (h + 1) * SD]); }
        let mut out = vec![0f32; HV * SD];
        let scale = 1.0 / (SD as f32).sqrt();
        // E1-14: heads are independent -> split over the pool; per-head arithmetic order unchanged (bitwise identical)
        let (sp0, op0, c) = (st.ssm[il].as_mut_ptr() as usize, out.as_mut_ptr() as usize, &c);
        par(nthr(), &|ti| for h in ti * HV / nthr()..(ti + 1) * HV / nthr() {
            let out = unsafe { std::slice::from_raw_parts_mut((op0 as *mut f32).add(h * SD), SD) };
            let s = unsafe { std::slice::from_raw_parts_mut((sp0 as *mut f32).add(h * SD * SD), SD * SD) }; // s[j*SD+i] = S[i][j]
            let ab = alpha[h] + dt[h];
            let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
            let g = (sp * a[h]).exp(); let b = sigm(beta[h]);
            let (q, k, v) = (&c[(h % HK) * SD..][..SD], &c[2048 + (h % HK) * SD..][..SD], &c[4096 + h * SD..][..SD]);
            s.iter_mut().for_each(|e| *e *= g);
            let mut dl = [0f32; SD];
            for j in 0..SD { let sum = unsafe { dotg(&s[j * SD..][..SD], k) }; dl[j] = (v[j] - sum) * b; }
            for j in 0..SD { unsafe { madg(&mut s[j * SD..][..SD], k, dl[j]) } }
            for j in 0..SD { out[j] = unsafe { dotg(&s[j * SD..][..SD], q) } * scale; }
            let o = rms(out, nw);
            for j in 0..SD { out[j] = o[j] * silu(z[h * SD + j]); }
        });
        outs.push(out);
    }
    dt_add(1, t0); let t0 = std::time::Instant::now();
    if hacc_on() { hacc('O', il, &outs); } let r = mm(&m.l(il, "ssm_out.weight"), &outs, tb); dt_add(2, t0); r
}

/// Softmax attention over the F16 cache with grouped-query sharing (TC-007G item 5): each K and V row is read once per KV
/// head and used by its NH/NKV query heads. Every output element receives the same f32 operations in the same order as the
/// per-head loop (dot in index order, max, exp, sum in t order, (e/z)*v accumulated in t order), so results are bitwise equal.
/// E1-A2: K/V rows are stored as f16 bits and widened exactly to f32 per row (vdot::h2f) before the unchanged arithmetic.
fn gqa_attend(q: &[f32], kc: &[u16], vc: &[u16], n: usize) -> Vec<f32> {
    const G: usize = NH / NKV;
    let mut o = vec![0f32; NH * HD];
    let mut row = [0f32; HD];
    for kh in 0..NKV {
        let mut sc = vec![[0f32; G]; n];
        for (t, s) in sc.iter_mut().enumerate() { vdot::h2f(&kc[(t * NKV + kh) * HD..][..HD], &mut row); let k = &row;
            for g in 0..G { let qh = &q[(kh * G + g) * HD..][..HD]; s[g] = qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 16.0; } }
        let mut c = vec![[0f32; G]; n];
        for g in 0..G {
            let mx = sc.iter().map(|s| s[g]).fold(f32::NEG_INFINITY, f32::max);
            for (t, s) in sc.iter().enumerate() { c[t][g] = (s[g] - mx).exp(); }
            let z: f32 = c.iter().map(|e| e[g]).sum();
            for e in c.iter_mut() { e[g] /= z; }
        }
        for (t, w) in c.iter().enumerate() { vdot::h2f(&vc[(t * NKV + kh) * HD..][..HD], &mut row); let v = &row;
            for g in 0..G { let oh = &mut o[(kh * G + g) * HD..][..HD]; for j in 0..HD { oh[j] += w[g] * v[j]; } } }
    }
    o
}

fn attn_layer(m: &M, il: usize, xs: &Cols, pos0: usize, st: &mut State, tb: &Tabs) -> Cols {
    let qfs = mm(&m.l(il, "attn_q.weight"), xs, tb);            // per head: 256 q | 256 gate
    let kfs = mm(&m.l(il, "attn_k.weight"), xs, tb);
    let vfs = mm(&m.l(il, "attn_v.weight"), xs, tb);
    let (qn, kn) = (m.l(il, "attn_q_norm.weight"), m.l(il, "attn_k_norm.weight"));
    let theta_scale = 10000000f32.powf(-2.0 / NROT as f32);
    let ai = il / 4;
    let mut outs = Vec::with_capacity(xs.len());
    for t in 0..xs.len() {
        let (qf, kf, vf, pos) = (&qfs[t], &kfs[t], &vfs[t], pos0 + t);
        let rope = |v: &mut [f32]| { let mut th = pos as f32; for i in 0..NROT / 2 { let (s, c) = th.sin_cos(); let (a, b) = (v[i], v[i + NROT / 2]); v[i] = a * c - b * s; v[i + NROT / 2] = a * s + b * c; th *= theta_scale; } };
        let mut q = vec![0f32; NH * HD];
        for h in 0..NH { let mut r = rms(&qf[h * 2 * HD..h * 2 * HD + HD], qn.f32s()); rope(&mut r); q[h * HD..(h + 1) * HD].copy_from_slice(&r); }
        for h in 0..NKV {
            let mut r = rms(&kf[h * HD..(h + 1) * HD], kn.f32s()); rope(&mut r);
            st.k[ai].extend(r.iter().map(|&v| vdot::f16_bits(v))); st.v[ai].extend(vf[h * HD..(h + 1) * HD].iter().map(|&v| vdot::f16_bits(v)));
        }
        let mut o = gqa_attend(&q, &st.k[ai], &st.v[ai], pos + 1);
        for h in 0..NH { for j in 0..HD { o[h * HD + j] *= sigm(qf[h * 2 * HD + HD + j]); } }
        outs.push(o);
    }
    if hacc_on() { hacc('O', il, &outs); } mm(&m.l(il, "attn_output.weight"), &outs, tb)
}

/// Q9-11 pre-gate: router_{l+1} on rms(l_out_l) * post_attention_norm_{l+1} predicts the next layer's experts (recall@16 0.95);
/// their weights are requested now so the read overlaps the next layer's attention/GDN compute. Numerics unchanged.
fn predict(m: &M, il: usize, xs: &Cols, k: usize) -> Vec<usize> {
    let (r, pn) = (m.l(il, "ffn_gate_inp.weight"), m.l(il, "post_attention_norm.weight"));
    let rw = r.f32s(); let mut want = [false; NE];
    for x in xs { let h = rms(x, pn.f32s()); let lg: Vec<f32> = (0..NE).map(|e| rw[e * D..][..D].iter().zip(&h).map(|(a, b)| a * b).sum()).collect();
        let mut idx: Vec<usize> = (0..NE).collect(); idx.select_nth_unstable_by(k - 1, |&a, &b| lg[b].partial_cmp(&lg[a]).unwrap()); for &e in &idx[..k] { want[e] = true; } }
    (0..NE).filter(|&e| want[e]).collect()
}
fn ets(m: &M, il: usize) -> [T; 3] { [m.l(il, "ffn_gate_exps.weight"), m.l(il, "ffn_up_exps.weight"), m.l(il, "ffn_down_exps.weight")] }
fn pregate(m: &M, il: usize, xs: &Cols) {
    let ts = ets(m, il);
    for e in predict(m, il, xs, 16) { for s in m.xe(il, ts, e) { willneed(s.p, s.n1 * s.rb); } }
}

fn moe(m: &M, il: usize, xs: &Cols, tb: &Tabs, ec: Option<(&std::sync::Mutex<ECache>, usize)>) -> Cols {
    let t0 = std::time::Instant::now();
    let n = xs.len();
    let lgs = mm(&m.l(il, "ffn_gate_inp.weight"), xs, tb);
    let mut sel: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);  // per token: (expert, weight) in top order
    for lg in &lgs {
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect(); let z: f32 = e.iter().sum();
        let p: Vec<f32> = e.iter().map(|v| v / z).collect();
        let mut idx: Vec<usize> = (0..NE).collect(); idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
        // ENG_KP=p (E1-10): dynamic top-p routing, k = smallest count with cumulative prob >= p, clamped to [ke(), ENG_KMAX=16]
        let kk = match kp() { Some(pp) => { let mut c = 0f32; let mut k = 0; while k < NE && c < pp { c += p[idx[k]]; k += 1; } k.clamp(kl(il), kmax()) } None => kl(il) };
        let top = &idx[..kk];
        { let mut g = MASS.lock().unwrap(); let c = |k: usize| idx[..k].iter().map(|&i| p[i] as f64).sum::<f64>(); g.0 += c(4); g.1 += c(8); g.2 += c(16); g.3 += 1; }
        KSUM.fetch_add(kk, std::sync::atomic::Ordering::Relaxed); KCNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if std::env::var("ENG_TOPK").is_ok() { let mut t = top.to_vec(); t.sort(); eprintln!("TOPK {il} gap {:.2e} {}", p[idx[ke() - 1]] - p[idx[ke()]], t.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")); }
        let ws: f32 = match k2() { Some(k2) => idx[..k2.min(NE)].iter().map(|&i| p[i]).sum(), None => top.iter().map(|&i| p[i]).sum() };
        sel.push(top.iter().map(|&i| (i, p[i] / ws)).collect());
    }
    // expert -> list of (token, slot k)
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); NE];
    for (t, s) in sel.iter().enumerate() { for (k, &(e, _)) in s.iter().enumerate() { users[e].push((t, k)); } }
    let work: Vec<usize> = (0..NE).filter(|&e| !users[e].is_empty()).collect();
    let (gt, ut, dt) = (m.l(il, "ffn_gate_exps.weight"), m.l(il, "ffn_up_exps.weight"), m.l(il, "ffn_down_exps.weight"));
    dt_add(4, t0); let t0 = std::time::Instant::now();
    let ecg = ec.map(|(c, base)| { let mut g = c.lock().unwrap(); g.fetch(il, &work, &|e| m.xe(il, [gt, ut, dt], e), base as *const u8, false, n == 1 || !std::env::var("ENG_ADMIT").is_ok_and(|v| v == "transient")); g });
    dt_add(5, t0); let t0 = std::time::Instant::now();
    let ecr = ecg.as_deref();
    // E1-36 ENG_ROT=1: Hadamard-rotated expert weights (W R); experts see x' = FWHT(d1.x)/sqrt 2048, down sees a' = FWHT(d2.a)/sqrt 512 (router and shared expert unrotated)
    let xrot: Cols; let xs_e: &Cols = if erot(il) { xrot = xs.iter().map(|x| rotv(x, rsign_c(1))).collect(); &xrot } else { xs };
    let xq: Vec<Vec<u8>> = xs_e.iter().map(|x| q8k(x)).collect();
    // per (token, slot): expert output; summed in slot order afterwards (same order as the single-token path)
    // E1-46 ENG_CH=f (oracle channel selection, 2610.37386 keep rule): per token keep the top f·(k·FF) channels across all its slots by
    // score w_k·|a_j| (exact activations; pass 1 computes gate/up once and the main pass reuses them); the rest are zeroed before down, and with a channel-major
    // down (GQ3T, `wq tdown`) the zeroed rows are never read (E1-48: -28 % s/tok at f=0.5).
    let chf: Option<f32> = std::env::var("ENG_CH").ok().and_then(|v| v.parse().ok()); let chg = std::env::var("ENG_CHG").is_ok(); let chn = std::env::var("ENG_CHN").is_ok(); let grp: usize = std::env::var("ENG_CHGRP").ok().and_then(|v| v.parse().ok()).unwrap_or(1); // ENG_CHGRP=g: select contiguous groups of g channels (IQ4_XS sub-block = 32 inputs of down) // ENG_CHN: scale the score by ||d_j|| (output units) // ENG_CHG: score w·|silu(g_j)| (gate only, CATS-like, needs no up/down read before selection)
    // E1-48 single pass: the score pass keeps gate/up per expert, the main pass reuses them (no recompute)
    let gu: Vec<std::sync::Mutex<Option<(Vec<f32>, Vec<f32>)>>> = (0..if chf.is_some() { NE } else { 0 }).map(|_| std::sync::Mutex::new(None)).collect();
    let thr: Option<Vec<f32>> = chf.map(|f| {
        let sc: Vec<std::sync::Mutex<Vec<f32>>> = (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        par(nthr().min(work.len()), &|ti| { let nth = nthr().min(work.len());
            for &e in work.iter().skip(ti).step_by(nth) { let u = &users[e];
                let cx: Vec<&[f32]> = u.iter().map(|&(t, _)| &xs_e[t][..]).collect(); let cq: Vec<&[u8]> = u.iter().map(|&(t, _)| &xq[t][..]).collect();
                let (g, up, dd) = match ecr { Some(c) => { let t = c.get(il, e); (t[0], t[1], t[2]) } None => { let t = m.xe(il, [gt, ut, dt], e); (t[0], t[1], t[2]) } }; let nv = if chn { Some(dnorm(il, e, &dd)) } else { None };
                let gv = rows_n(&g, &cx, &cq, 0, FF, tb); let uv = rows_n(&up, &cx, &cq, 0, FF, tb); let nc = u.len();
                for (c, &(t, k)) in u.iter().enumerate() { let w = sel[t][k].1; let nn = |r: usize| nv.as_ref().map_or(1.0, |v| v[r]); let v: Vec<f32> = (0..FF).map(|r| nn(r) * if chg { silu(gv[r * nc + c]).abs() * w } else { (silu(gv[r * nc + c]) * uv[r * nc + c]).abs() * w }).collect(); let v: Vec<f32> = if grp > 1 { v.chunks(grp).map(|c| c.iter().sum()).collect() } else { v }; sc[t].lock().unwrap().extend(v); } *gu[e].lock().unwrap() = Some((gv, uv)); } });
        sc.into_iter().map(|m| { let mut v = m.into_inner().unwrap(); let keep = ((v.len() as f32 * f).round() as usize).clamp(1, v.len()); *v.select_nth_unstable_by(keep - 1, |a, b| b.partial_cmp(a).unwrap()).1 }).collect() });
    let rslots: Vec<std::sync::Mutex<Vec<(usize, usize, Vec<f32>)>>> = (0..nthr()).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    par(nthr().min(work.len()), &|ti| {
            let nth = nthr().min(work.len());
            let tq = std::time::Instant::now();
            let mut r = Vec::new();
            for &e in work.iter().skip(ti).step_by(nth) {
                let u = &users[e];
                let cx: Vec<&[f32]> = u.iter().map(|&(t, _)| &xs_e[t][..]).collect();
                let cq: Vec<&[u8]> = u.iter().map(|&(t, _)| &xq[t][..]).collect();
                let (g, up, d) = match ecr { Some(c) => { let t = c.get(il, e); (t[0], t[1], t[2]) } None => { let t = m.xe(il, [gt, ut, dt], e); (t[0], t[1], t[2]) } };
                let (gv, uv) = match gu.get(e).and_then(|m| m.lock().unwrap().take()) { Some(p) => p, None => (rows_n(&g, &cx, &cq, 0, FF, tb), rows_n(&up, &cx, &cq, 0, FF, tb)) };
                let nc = u.len();
                let nv = if thr.is_some() && chn { Some(dnorm(il, e, &d)) } else { None };
                let hs: Vec<Vec<f32>> = (0..nc).map(|c| { let (t, k) = u[c];
                    let sc1 = |r: usize| nv.as_ref().map_or(1.0, |v| v[r]) * (if chg { silu(gv[r * nc + c]).abs() } else { (silu(gv[r * nc + c]) * uv[r * nc + c]).abs() }) * sel[t][k].1;
                    let gsc: Vec<f32> = if thr.is_some() && grp > 1 { (0..FF / grp).map(|q| (q * grp..(q + 1) * grp).map(|r| sc1(r)).sum()).collect() } else { Vec::new() };
                    (0..FF).map(|r| { let a = silu(gv[r * nc + c]) * uv[r * nc + c]; match &thr { Some(th) if (if grp > 1 { gsc[r / grp] } else { sc1(r) }) < th[t] => 0.0, _ => a } }).collect() }).collect(); let hs: Vec<Vec<f32>> = if erot(il) { hs.iter().map(|h| rotv(h, rsign_c(2))).collect() } else { hs };
                let hq: Vec<Vec<u8>> = if d.n0 == D { Vec::new() } else { hs.iter().map(|h| q8k(h)).collect() };
                let o = if d.n0 == D { down_t(&d, &hs) } else { rows_n(&d, &hs, &hq, 0, D, tb) };
                for (c, &(t, k)) in u.iter().enumerate() { r.push((t, k, (0..D).map(|j| o[j * nc + c]).collect())); }
            }
            dt_add(8, tq); *rslots[ti].lock().unwrap() = r; });
    let res: Vec<Vec<(usize, usize, Vec<f32>)>> = rslots.into_iter().map(|s| s.into_inner().unwrap()).collect();
    dt_add(6, t0); let t0 = std::time::Instant::now();
    let mut slot: Vec<Vec<Vec<f32>>> = sel.iter().map(|s| vec![Vec::new(); s.len()]).collect();
    for r in res { for (t, k, v) in r { slot[t][k] = v; } }
    if hacc_on() { hacc('M', il, xs); } let gs = mm(&m.l(il, "ffn_gate_shexp.weight"), xs, tb); let us = mm(&m.l(il, "ffn_up_shexp.weight"), xs, tb);
    let hs: Cols = gs.iter().zip(&us).map(|(g, u)| g.iter().zip(u).map(|(&a, &b)| silu(a) * b).collect()).collect();
    if hacc_on() { hacc('S', il, &hs); } let shs = mm(&m.l(il, "ffn_down_shexp.weight"), &hs, tb);
    dt_add(7, t0); let t0 = std::time::Instant::now();
    let gi = m.l(il, "ffn_gate_inp_shexp.weight");
    (0..n).map(|t| {
        let mut y = vec![0f32; D];
        for k in 0..sel[t].len() { let w = sel[t][k].1; for j in 0..D { y[j] += slot[t][k][j] * w; } }
        if contrib() { let kk = sel[t].len(); let ny = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            let c: Vec<f64> = (0..kk).map(|k| slot[t][k].iter().map(|v| (*v as f64 * sel[t][k].1 as f64).powi(2)).sum::<f64>().sqrt()).collect();
            let mut ord: Vec<usize> = (0..kk).collect(); ord.sort_by(|&a, &b| c[b].partial_cmp(&c[a]).unwrap());
            let err = |dr: &[usize]| { (0..D).map(|j| dr.iter().map(|&k| slot[t][k][j] as f64 * sel[t][k].1 as f64).sum::<f64>().powi(2)).sum::<f64>().sqrt() / ny };
            let rr: Vec<usize> = (0..kk).collect(); let v = [err(&rr[4.min(kk)..]), err(&rr[6.min(kk)..]), err(&ord[4.min(kk)..]), err(&ord[6.min(kk)..])];
            let mut g = CONTRIB.lock().unwrap(); for i in 0..4 { g[il][i] += v[i]; } g[il][4] += 1.0; }
        let sg = sigm(unsafe { dotg(gi.f32s(), &xs[t]) });
        for j in 0..D { y[j] += shs[t][j] * sg; }
        y
    }).collect()
}



// ---- E1-4 expert cache: whole experts read with parallel O_DIRECT preads into own memory, LRU eviction ----
// Page faults on the mmap read 0.29 GB/s (Q9-20 calibration); 1 MiB direct reads measured 0.7-0.8 GB/s per stream, ~3.4 GB/s with 4 streams.
struct ABuf { p: *mut u8, n: usize }
unsafe impl Send for ABuf {} unsafe impl Sync for ABuf {}
// anonymous mmap per buffer (E1-12): heap allocation from 8 loader threads fragmented glibc arenas, anon RSS 6.28 GB > 6G cap (OOM) with a 4.7 GB budget
impl ABuf { fn new(n: usize) -> ABuf { let p = unsafe { mmap(std::ptr::null_mut(), n, 3, 0x22, -1, 0) }; assert!(p as isize != -1, "mmap anon"); ABuf { p, n } } }
impl Drop for ABuf { fn drop(&mut self) { unsafe { munmap(self.p, self.n); } } }
struct Entry { buf: ABuf, t: [T; 3], last: u64 }
pub struct ECache { f: std::fs::File, cap: usize, pub used: usize, map: HashMap<(usize, usize), Entry>, clock: u64, pub hits: u64, pub misses: u64, pub read_s: f64, pub pf: u64, pub pf_s: f64, free: Vec<ABuf>,
    // E1-58 (Ferry 2612.14885, fetch decoupled from retention), opt-in ENG_ADMIT=transient: misses of a multi-token step live here for that
    // layer only; measured: prefill misses -36 %, decode misses only -5..-8 %, no clear time gain (q14 E1-58), so not the default
    transient: HashMap<(usize, usize), Entry>, tfree: Vec<ABuf>, pub talloc: u64, pub mcalls: u64 }
impl ECache {
    fn open(path: &str, cap: usize) -> ECache {
        use std::os::unix::fs::OpenOptionsExt;
        let f = std::fs::OpenOptions::new().read(true).custom_flags(0o40000 /* O_DIRECT */).open(path).unwrap();
        ECache { f, cap, used: 0, map: HashMap::new(), clock: 0, hits: 0, misses: 0, read_s: 0.0, pf: 0, pf_s: 0.0, free: Vec::new(), transient: HashMap::new(), tfree: Vec::new(), talloc: 0, mcalls: 0 }
    }
    /// make experts `es` of layer il resident; ts = [gate, up, down] tensors (mmap views), base = mmap start
    /// pf = speculative prefetch (pre-gate prediction, runs while the next layer's mixer computes): own counters, no hit/miss stats
    /// admit = false: misses are loaded into transient buffers that evict nothing and are released at the next non-prefetch fetch
    fn fetch(&mut self, il: usize, es: &[usize], sub: &(dyn Fn(usize) -> [T; 3] + Sync), base: *const u8, pf: bool, admit: bool) {
        if !pf { for (_, en) in self.transient.drain() { self.tfree.push(en.buf); } }
        // ponytail: keeps at most 160 transient buffers (~170 MB) for reuse; drop the pool if RAM gets tight
        self.tfree.truncate(160);
        self.clock += 1;
        let mut miss = Vec::new();
        for &e in es { match self.map.get_mut(&(il, e)) { Some(en) => { en.last = self.clock; if !pf { self.hits += 1; } } None => miss.push(e) } }
        if miss.is_empty() { return; }
        if pf { self.pf += miss.len() as u64; } else { self.misses += miss.len() as u64; self.mcalls += 1; }
        let t0 = std::time::Instant::now();
        let base = base as usize;
        let ranges = move |e: usize| sub(e).map(|s| { let off = s.p as usize - base; let a = off & !4095; (a, off - a, (off + s.n1 * s.rb + 4095 & !4095) - a, s) });
        let need: usize = miss.iter().map(|&e| ranges(e).iter().map(|r| r.2).sum::<usize>()).sum();
        while admit && self.used + need > self.cap && !self.map.is_empty() { // evict least recently used (never the current layer's set: they carry clock now)
            let (&k, _) = self.map.iter().filter(|(_, v)| v.last < self.clock).min_by_key(|(_, v)| v.last).unwrap_or_else(|| self.map.iter().next().unwrap());
            let v = self.map.remove(&k).unwrap(); self.used -= v.buf.n; self.free.push(v.buf);
        }
        // reuse evicted buffers of the same size (fresh allocations cost page faults + clear_page, E1-8)
        let mut talloc = 0u64;
        let mut jobs: Vec<(usize, ABuf)> = miss.iter().map(|&e| { let n: usize = ranges(e).iter().map(|x| x.2).sum();
            let pool = if admit { &mut self.free } else { &mut self.tfree };
            let b = match pool.iter().position(|b| b.n == n) { Some(i) => pool.swap_remove(i), None => { talloc += 1; ABuf::new(n) } }; (e, b) }).collect();
        self.talloc += talloc;
        self.free.truncate(8);
        let mut groups: Vec<Vec<(usize, ABuf)>> = Vec::new(); let gsz = jobs.len().div_ceil(8);
        while !jobs.is_empty() { let rest = jobs.split_off(gsz.min(jobs.len())); groups.push(std::mem::replace(&mut jobs, rest)); }
        let f = &self.f;
        let loaded: Vec<(usize, Entry)> = std::thread::scope(|s| {
            let hs: Vec<_> = groups.into_iter().map(|ch| s.spawn(move || ch.into_iter().map(|(e, buf)| {
                use std::os::unix::fs::FileExt;
                let r = ranges(e);
                let mut at = 0; let mut t = [r[0].3; 3];
                for (k, &(a, inner, len, s)) in r.iter().enumerate() {
                    let dst = unsafe { std::slice::from_raw_parts_mut(buf.p.add(at), len) };
                    let mut done = 0; while done < len { let n = f.read_at(&mut dst[done..], (a + done) as u64).expect("pread"); if n == 0 { break; } done += n; }
                    t[k] = T { p: unsafe { buf.p.add(at + inner) }, ..s }; at += len;
                }
                (e, Entry { buf, t, last: 0 })
            }).collect::<Vec<_>>())).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        for (e, mut en) in loaded { en.last = self.clock; if admit { self.used += en.buf.n; self.map.insert((il, e), en); } else { self.transient.insert((il, e), en); } }
        if pf { self.pf_s += t0.elapsed().as_secs_f64(); } else { self.read_s += t0.elapsed().as_secs_f64(); }
    }
    fn get(&self, il: usize, e: usize) -> [T; 3] { self.map.get(&(il, e)).or_else(|| self.transient.get(&(il, e))).expect("expert fetched").t }
}
pub struct Engine { m: M, tb: Tabs, pub n_vocab: usize, base: usize, pub ec: Option<std::sync::Mutex<ECache>>, _pin: Vec<ABuf> }
/// E1-A2 state file format tag (pre-A2 files start with the u64 position instead and are rejected).
const KV16_MAGIC: [u8; 8] = *b"CRKV16\x00\x01";
impl State {
    /// Hybrid-aware (TC-007): only the recurrent layers ((il+1)%4 != 0) carry conv/ssm state; attention layers keep only their
    /// KV rows, so states, snapshots and persisted files skip 10 of 40 recurrent buffers (~22 MB per state, never read).
    pub fn new() -> State { let rec = |il: usize, n: usize| if (il + 1) % 4 != 0 { vec![0f32; n] } else { Vec::new() };
        State { pos: 0, conv: (0..NL).map(|il| rec(il, 3 * 8192)).collect(), ssm: (0..NL).map(|il| rec(il, HV * SD * SD)).collect(), k: vec![Vec::new(); NL / 4], v: vec![Vec::new(); NL / 4] } }
    /// rewind to n tokens: only possible to 0 (recurrent state), or keep as is
    pub fn reset(&mut self) { *self = State::new(); }
    /// TC-007/E1-A2: state as bytes for the persistent state cache: magic KV16_MAGIC, pos, every conv/ssm vector as
    /// (u64 length, f32 LE values), then every k/v vector as (u64 length, f16 bits LE).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = KV16_MAGIC.to_vec(); b.extend((self.pos as u64).to_le_bytes());
        for v in self.conv.iter().chain(&self.ssm) { b.extend((v.len() as u64).to_le_bytes()); for x in v { b.extend(x.to_le_bytes()); } }
        for v in self.k.iter().chain(&self.v) { b.extend((v.len() as u64).to_le_bytes()); for x in v { b.extend(x.to_le_bytes()); } }
        b
    }
    /// Inverse of `to_bytes`; None when the layout does not match this engine (other model, truncated file, or a pre-A2
    /// f32-KV file without the magic: the caller then recomputes).
    pub fn from_bytes(b: &[u8]) -> Option<State> {
        if b.get(..8)? != KV16_MAGIC { return None; }
        let mut s = State::new(); let mut i = 8usize;
        let mut u64r = |i: &mut usize| -> Option<usize> { let x = u64::from_le_bytes(b.get(*i..*i + 8)?.try_into().ok()?) as usize; *i += 8; Some(x) };
        s.pos = u64r(&mut i)?;
        let kv = s.pos * NKV * HD;
        for v in s.conv.iter_mut().chain(s.ssm.iter_mut()) {
            let n = u64r(&mut i)?; if n != v.len() { return None; }
            let raw = b.get(i..i + 4 * n)?; i += 4 * n;
            *v = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        }
        for v in s.k.iter_mut().chain(s.v.iter_mut()) {
            let n = u64r(&mut i)?; if n != kv { return None; }
            let raw = b.get(i..i + 2 * n)?; i += 2 * n;
            *v = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        }
        (i == b.len()).then_some(s)
    }
}
/// E1-22: recurrent-state checkpoint for draft verification (conv + ssm copied, KV cache truncated on restore: it is append-only).
pub struct Snap { pos: usize, conv: Vec<Vec<f32>>, ssm: Vec<Vec<f32>> }
impl Snap {
    pub fn of(st: &State) -> Snap { Snap { pos: st.pos, conv: st.conv.clone(), ssm: st.ssm.clone() } }
    pub fn save(&mut self, st: &State) { self.pos = st.pos; for (a, b) in self.conv.iter_mut().zip(&st.conv) { a.copy_from_slice(b); } for (a, b) in self.ssm.iter_mut().zip(&st.ssm) { a.copy_from_slice(b); } }
    pub fn restore(&self, st: &mut State) { st.pos = self.pos; for (a, b) in st.conv.iter_mut().zip(&self.conv) { a.copy_from_slice(b); } for (a, b) in st.ssm.iter_mut().zip(&self.ssm) { a.copy_from_slice(b); }
        for kv in st.k.iter_mut().chain(st.v.iter_mut()) { kv.truncate(self.pos * NKV * HD); } }
}
impl Engine {
    pub fn load(path: &str) -> Engine {
        let (_, infos, base) = gguf::infos(path);
        let f = std::fs::File::open(path).unwrap(); let len = f.metadata().unwrap().len() as usize;
        use std::os::fd::AsRawFd;
        let mp = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) }; assert!(mp as isize != -1, "mmap");
        let mut t: HashMap<String, T> = HashMap::new(); let mut pin: Vec<ABuf> = Vec::new();
        // E1-6: dense weights (all but experts and token_embd) copied once into own memory when the expert cache is on; under the cgroup cap
        // the mmap page cache dropped and re-read them every token (perf: readahead/shrink_page_list under q6k_multi).
        let pinning = std::env::var("CROC_ECACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0 && std::env::var("ENG_NOPIN").is_err();
        for (n, d, ty, off) in infos { let n0 = d[0] as usize; let n1 = d.get(1).copied().unwrap_or(1) as usize; let rb = rowbytes(ty, n0);
            let mut p = unsafe { mp.add((base + off) as usize) } as *const u8;
            if pinning && d.len() < 3 && n != "token_embd.weight" { use std::os::unix::fs::FileExt; let b = ABuf::new(rb * n1);
                let dst = unsafe { std::slice::from_raw_parts_mut(b.p, rb * n1) }; f.read_exact_at(dst, base + off).expect("pin read"); p = b.p; pin.push(b); }
            t.insert(n, T { p, n0, n1, ty, rb }); }
        // E1-28 ENG_EXPERTS=<gguf>: routed experts (*_exps) from a second, more precise file; dense weights stay from `path`.
        // Experts stream from disk via the ECache, so the expert file is not bound by the 8 GB RAM cap.
        let xpath = std::env::var("ENG_EXPERTS").ok();
        let mut ebase = mp as usize;
        if let Some(xp) = &xpath {
            let (_, xinfos, xb) = gguf::infos(xp);
            let xf = std::fs::File::open(xp).unwrap(); let xlen = xf.metadata().unwrap().len() as usize;
            let xm = unsafe { mmap(std::ptr::null_mut(), xlen, 1, 2, xf.as_raw_fd(), 0) }; assert!(xm as isize != -1, "mmap experts");
            for (n, d, ty, off) in xinfos { if !n.contains("_exps.") { continue; } let n0 = d[0] as usize; let n1 = d.get(1).copied().unwrap_or(1) as usize;
                t.insert(n, T { p: unsafe { xm.add((xb + off) as usize) } as *const u8, n0, n1, ty, rb: rowbytes(ty, n0) }); }
            ebase = xm as usize; eprintln!("ENG_EXPERTS {xp}");
        }
        // E1-50 ENG_DENSE=<gguf>: overlay of dense (non-expert) tensors, e.g. requantized mixer/shared-expert weights from `WQ_DENSE_ONLY=1 wq tdown`
        if let Ok(dp) = std::env::var("ENG_DENSE") { let (_, dinfos, db) = gguf::infos(&dp); let df = std::fs::File::open(&dp).unwrap();
            let dm = unsafe { mmap(std::ptr::null_mut(), df.metadata().unwrap().len() as usize, 1, 2, df.as_raw_fd(), 0) }; assert!(dm as isize != -1, "mmap dense"); let mut k = 0;
            let pat: Vec<String> = std::env::var("ENG_DENSE_PAT").map(|v| v.split(',').map(String::from).collect()).unwrap_or_default(); // only tensors whose name contains one of these
            for (n, d, ty, off) in dinfos { if n.contains("_exps.") || !t.contains_key(&n) || (!pat.is_empty() && !pat.iter().any(|q| n.contains(q.as_str()))) { continue; } let n0 = d[0] as usize; let n1 = d.get(1).copied().unwrap_or(1) as usize; let rb = rowbytes(ty, n0);
                let mut p = unsafe { dm.add((db + off) as usize) } as *const u8;
                if pinning { use std::os::unix::fs::FileExt; let b = ABuf::new(rb * n1); df.read_exact_at(unsafe { std::slice::from_raw_parts_mut(b.p, rb * n1) }, db + off).expect("pin read"); p = b.p; pin.push(b); }
                t.insert(n, T { p, n0, n1, ty, rb }); k += 1; }
            eprintln!("ENG_DENSE {dp}: {k} tensors"); }
        let n_vocab = t["output.weight"].n1;
        let ks = &iqtables::KSIGNS_IQ2XS;
        let tb = Tabs { g3: iqtables::IQ3XXS_GRID, sg: std::array::from_fn(|k| (0..8).fold(0u64, |a, j| a | (if (ks[k] >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j))) };
        // CROC_ECACHE_MB=N: own expert cache of N MiB (E1-4); unset/0 = experts read through the mmap page cache
        let ec = std::env::var("CROC_ECACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).map(|mb| std::sync::Mutex::new(ECache::open(xpath.as_deref().unwrap_or(path), mb << 20)));
        let nohi = std::env::var("ENG_NOHI").as_deref() == Ok("1"); let hi = (0..NL).map(|il| { if nohi { return None; } let g = |n: &str| t.get(&format!("blk.{il}.{n}")).copied(); match (g("ffn_gate_exps_hi.weight"), g("ffn_up_exps_hi.weight"), g("ffn_exp_map.weight")) { (Some(a), Some(b), Some(mp)) => Some(([a, b], mp.f32s().iter().map(|v| *v as i32).collect())), _ => None } }).collect();
        Engine { m: M { t, hi }, tb, n_vocab, base: ebase, ec, _pin: pin }
    }
    /// tokens at positions st.pos.. in one batch (prompt prefill); returns the logits of the last token; dump(t, il, residual)
    pub fn eval(&self, toks: &[u32], st: &mut State, dump: &mut dyn FnMut(usize, usize, &[f32])) -> Vec<f32> { self.eval_x(toks, st, dump, true) }
    /// logits = false: skip the output head (eval_all computes it for every position itself)
    fn eval_x(&self, toks: &[u32], st: &mut State, dump: &mut dyn FnMut(usize, usize, &[f32]), logits: bool) -> Vec<f32> {
        let (m, tb, pos) = (&self.m, &self.tb, st.pos);
        let emb = m.g("token_embd.weight");
        let mut xs: Cols = toks.iter().map(|&tok| { let mut x = vec![0f32; D];
            if emb.ty == 8 { let r = emb.row(tok as usize); for b in 0..D / 32 { let p = unsafe { r.add(b * 34) }; let d = vdot::f16(unsafe { u16::from_le_bytes([*p, *p.add(1)]) }); for j in 0..32 { x[b * 32 + j] = d * unsafe { *p.add(2 + j) } as i8 as f32; } } }
            else { for b in 0..D / 256 { deq_q6k(unsafe { emb.row(tok as usize).add(b * 210) }, &mut x[b * 256..(b + 1) * 256]); } } x }).collect();
        let prof = std::env::var("ENG_PROF").is_ok(); let (mut ta, mut tm, mut tw) = (0f64, 0f64, 0f64);
        let pfk: usize = if toks.len() == 1 && self.ec.is_some() { std::env::var("ENG_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(12) } else { 0 }; // E1-24: 12 beat 16 and 8 (0.358/0.381 vs 0.516/0.405 and 0.371/0.432 s/tok)
        std::thread::scope(|sc| { let mut pfh: Option<std::thread::ScopedJoinHandle<()>> = None;
        for il in 0..NL {
            let an = m.l(il, "attn_norm.weight"); let hs: Cols = xs.iter().map(|x| rms(x, an.f32s())).collect();
            if hacc_on() { hacc('A', il, &hs); } // E1-51: Hessian X^T X of the mixer inputs for GPTQ of the dense projections
            let t0 = std::time::Instant::now();
            let a = if (il + 1) % 4 != 0 { delta_layer(m, il, &hs, st, tb) } else { let t9 = std::time::Instant::now(); let r = attn_layer(m, il, &hs, pos, st, tb); dt_add(3, t9); r };
            ta += t0.elapsed().as_secs_f64(); let t0 = std::time::Instant::now();
            for (x, a) in xs.iter_mut().zip(&a) { for j in 0..D { x[j] += a[j]; } }
            let pn = m.l(il, "post_attention_norm.weight"); let hs: Cols = xs.iter().map(|x| rms(x, pn.f32s())).collect();
            // E1-32: ENG_HDUMP=il appends the MoE inputs of layer il (f32 x 2048 per token) to ENG_HDUMP_F, for GPTQ Hessians
            if let Ok(hv) = std::env::var("ENG_HDUMP") { if hv == "all" || hv.parse::<usize>().ok() == Some(il) { use std::io::Write;
                let fname = std::env::var("ENG_HDUMP_F").unwrap_or("hdump.{il}.f32".into()).replace("{il}", &il.to_string());
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap();
                for h in &hs { f.write_all(unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, h.len() * 4) }).unwrap(); } } }
            if let Some(h) = pfh.take() { let tj = std::time::Instant::now(); h.join().unwrap(); tw += tj.elapsed().as_secs_f64(); }
            let f = moe(m, il, &hs, tb, self.ec.as_ref().map(|c| (c, self.base)));
            tm += t0.elapsed().as_secs_f64();
            for (t, (x, f)) in xs.iter_mut().zip(&f).enumerate() { for j in 0..D { x[j] += f[j]; } dump(t, il, x); }
            if il + 1 < NL && std::env::var("ENG_PREGATE").is_ok() { pregate(m, il + 1, &xs); } // opt-in: with 32-token batches it read 8 GB vs 3.6 GB (cache thrash, E1-3)
            if pfk > 0 && il + 1 < NL { // E1-5: speculative expert prefetch for layer il+1, overlaps its mixer compute; numerics unchanged
                let (xc, c, base) = (xs.clone(), self.ec.as_ref().unwrap(), self.base);
                pfh = Some(sc.spawn(move || { let es = predict(m, il + 1, &xc, pfk); { let ts = ets(m, il + 1); c.lock().unwrap().fetch(il + 1, &es, &|e| m.xe(il + 1, ts, e), base as *const u8, true, true) }; }));
            }
        }
        });
        st.pos += toks.len();
        let t0 = std::time::Instant::now();
        let lo = if logits { mv(&m.g("output.weight"), &rms(xs.last().unwrap(), m.g("output_norm.weight").f32s()), tb) } else { Vec::new() };
        if prof { eprintln!("PROF mix {:.3} moe {:.3} out {:.3} pfwait {:.3}", ta, tm, t0.elapsed().as_secs_f64(), tw); let d: Vec<f64> = DT.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9).collect(); eprintln!("PROFD inmm {:.3} recur {:.3} outmm {:.3} attn {:.3} router {:.3} fetch {:.3} experts {:.3} shexp {:.3} itembusy {:.3}", d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8]); }
        lo
    }
    /// ENG_BENCH: time mm/mv of one pinned tensor (E1-15 diagnosis)
    pub fn bench_mm(&self, name: &str, reps: usize) { let w = self.m.g(name); let x = vec![vec![0.01f32; w.n0]];
        let t0 = std::time::Instant::now(); for _ in 0..reps { std::hint::black_box(mm(&w, &x, &self.tb)); } let t = t0.elapsed().as_secs_f64() / reps as f64;
        let t1 = std::time::Instant::now(); for _ in 0..reps { std::hint::black_box(rows_n(&w, &x, &[q8k(&x[0])], 0, w.n1, &self.tb)); } let t2 = t1.elapsed().as_secs_f64() / reps as f64;
        let mb = (w.rb * w.n1) as f64 / 1e6; eprintln!("BENCH {name} {mb:.1} MB: mm(4 thr) {:.3} ms = {:.1} GB/s; 1 thr {:.3} ms = {:.1} GB/s", t * 1e3, mb / t / 1e3, t2 * 1e3, mb / t2 / 1e3); }
    /// ENG_BENCHX: one expert repeated (hot) vs all 256 experts once each (cold, > L3), single thread (E1-16)
    pub fn bench_x(&self, name: &str) { let w = self.m.g(name);
        if w.ty == 8 { let xs: Vec<f32> = (0..w.n0).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 3.0).collect(); let q = vdot::q80(&xs); let mut bad = 0usize; let mut rmax = 0f32;
            for r in 0..w.n1 { let mut v = [0f32; 1]; unsafe { vdot::q80_multi::<1>(w.n0 / 32, w.row(r), &[q.as_ptr()], &mut v); } let sc = vdot::q80_scalar(w.n0 / 32, w.row(r), q.as_ptr()); if v[0].to_bits() != sc.to_bits() { bad += 1; }
                let mut u = [0f32; 1]; unsafe { vdot::q80_multi_v::<1>(w.n0 / 32, w.row(r), &[q.as_ptr()], &mut u); } let rd = ((u[0] - sc) / sc.abs().max(1e-3)).abs(); if rd > rmax { rmax = rd; } }
            eprintln!("Q80CHECK {name}: rows {} mismatches {bad}; mainline-AVX2 order max rel diff {rmax:.2e}", w.n1); return; }
        if w.ty == 21 { let xs: Vec<f32> = (0..w.n0).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 3.0).collect(); let q = q8k(&xs); let (mut bad, mut n) = (0usize, 0usize);
            for e in 0..256 { let t = w.sub(e); for r in 0..w.n1 { let mut v = [0f32; 1]; unsafe { vdot::iq3s_multi::<1>(w.n0 / 256, t.row(r), &[q.as_ptr()], &mut v, &iqtables::IQ3S_GRID); }
                let b = vdot::iq3s_scalar(w.n0 / 256, t.row(r), q.as_ptr(), &iqtables::IQ3S_GRID); n += 1; if v[0].to_bits() != b.to_bits() { bad += 1; } } }
            let t0 = std::time::Instant::now(); for e in 0..256 { let t = w.sub(e); for r in 0..w.n1 { let mut v = [0f32; 1]; unsafe { vdot::iq3s_multi::<1>(w.n0 / 256, t.row(r), &[q.as_ptr()], &mut v, &iqtables::IQ3S_GRID); } std::hint::black_box(v); } }
            eprintln!("IQ3SCHECK {name}: rows {n} mismatches {bad}; avx2 {:.3} ms per expert", t0.elapsed().as_secs_f64() / 256.0 * 1e3); return; }
        if w.ty == 23 { let xs: Vec<f32> = (0..w.n0).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 3.0).collect(); let q = q8k(&xs); let mut bad = 0usize; let mut n = 0usize;
            for e in 0..256 { let t = w.sub(e); for r in 0..w.n1 { let row = t.row(r); let a = unsafe { iq4xs_avx2(w.n0 / 256, row, q.as_ptr()) }; let b = iq4xs_scalar(w.n0 / 256, row, q.as_ptr()); n += 1; if a.to_bits() != b.to_bits() { bad += 1; } } }
            let t0 = std::time::Instant::now(); for e in 0..256 { let t = w.sub(e); for r in 0..w.n1 { std::hint::black_box(unsafe { iq4xs_avx2(w.n0 / 256, t.row(r), q.as_ptr()) }); } } let ta = t0.elapsed().as_secs_f64() / 256.0;
            let t0 = std::time::Instant::now(); for e in 0..256 { let t = w.sub(e); for r in 0..w.n1 { std::hint::black_box(iq4xs_scalar(w.n0 / 256, t.row(r), q.as_ptr())); } } let ts = t0.elapsed().as_secs_f64() / 256.0;
            eprintln!("IQ4CHECK {name}: rows {n} mismatches {bad}; avx2 {:.3} ms, scalar {:.3} ms per expert", ta * 1e3, ts * 1e3); return; } let tot = w.rb * w.n1 * 256; let mut v = ABuf::new(tot);
        unsafe { std::ptr::copy_nonoverlapping(w.p, v.p, tot); } let wc = T { p: v.p, ..w }; let x = vec![vec![0.01f32; w.n0]]; let q = [q8k(&x[0])];
        let t0 = std::time::Instant::now(); for _ in 0..256 { std::hint::black_box(rows_n(&wc.sub(0), &x, &q, 0, w.n1, &self.tb)); } let th = t0.elapsed().as_secs_f64() / 256.0;
        let t1 = std::time::Instant::now(); for e in 0..256 { std::hint::black_box(rows_n(&wc.sub(e), &x, &q, 0, w.n1, &self.tb)); } let tc = t1.elapsed().as_secs_f64() / 256.0;
        let tp = std::time::Instant::now(); let n = nthr(); let wr = &wc; let (xr, qr) = (&x, &q); par(n, &|ti| for e in ti * 256 / n..(ti + 1) * 256 / n { std::hint::black_box(rows_n(&wr.sub(e), xr, qr, 0, w.n1, &self.tb)); });
        let th2 = std::time::Instant::now(); par(n, &|ti| for _ in 0..256 / n { std::hint::black_box(rows_n(&wr.sub(ti), xr, qr, 0, w.n1, &self.tb)); }); let tph = th2.elapsed().as_secs_f64() * n as f64 / 256.0 * 1e3;
        eprintln!("BENCHX {name}: {n} thr parallel hot {tph:.3} ms per expert-thread");
        eprintln!("BENCHX {name}: {n} thr parallel cold {:.3} ms per expert-thread", tp.elapsed().as_secs_f64() * n as f64 / 256.0 * 1e3);
        eprintln!("BENCHX {name}: hot {:.3} ms, cold {:.3} ms per expert", th * 1e3, tc * 1e3); v.n += 0; }
    /// logits at every position of the batch (quality gauge: perplexity, examples/ppl.rs)
    pub fn eval_all(&self, toks: &[u32], st: &mut State) -> Vec<Vec<f32>> {
        let mut last: Cols = vec![Vec::new(); toks.len()];
        self.eval_x(toks, st, &mut |t, il, x| if il == NL - 1 { last[t] = x.to_vec(); }, false);
        let on = self.m.g("output_norm.weight");
        let hs: Cols = last.iter().map(|x| rms(x, on.f32s())).collect();
        mm(&self.m.g("output.weight"), &hs, &self.tb)
    }
    pub fn step(&self, tok: u32, st: &mut State, dump: &mut dyn FnMut(usize, &[f32])) -> Vec<f32> { self.eval(&[tok], st, &mut |_, il, x| dump(il, x)) }
}

// ---- E1-7 persistent worker pool: a 4-thread std::thread::scope cost ~0.5 ms under the slice quota (32 us pooled), ~470 scopes per token ----
type Job = &'static (dyn Fn(usize) + Sync);
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Release}};
/// Pool (E1-18): workers spin on `gen` for ENG_SPIN iterations (default 1<<16) before sleeping on the condvar, like OpenMP's
/// active wait; the caller spins on the atomic `done` count. `job` = (generation, job, n, active workers holding it).
struct Pool { gen: AtomicU64, job: std::sync::Mutex<(u64, Option<Job>, usize, usize)>, next: AtomicUsize, done: AtomicUsize,
    m: std::sync::Mutex<()>, cv: std::sync::Condvar, call: std::sync::Mutex<()>, spin: usize }
thread_local!(static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
fn pool() -> &'static Pool {
    static P: std::sync::OnceLock<&'static Pool> = std::sync::OnceLock::new();
    P.get_or_init(|| { let spin = std::env::var("ENG_SPIN").ok().and_then(|s| s.parse().ok()).unwrap_or(1 << 16);
        let p: &'static Pool = Box::leak(Box::new(Pool { gen: AtomicU64::new(0), job: std::sync::Mutex::new((0, None, 0, 0)), next: AtomicUsize::new(0),
            done: AtomicUsize::new(0), m: std::sync::Mutex::new(()), cv: std::sync::Condvar::new(), call: std::sync::Mutex::new(()), spin }));
        for _ in 1..nthr() { std::thread::spawn(move || { IN_POOL.with(|c| c.set(true)); let mut seen = 0u64; loop {
            let mut k = 0; while p.gen.load(Acquire) == seen { if k < p.spin { k += 1; std::hint::spin_loop(); }
                else { let g = p.m.lock().unwrap(); if p.gen.load(Acquire) == seen { drop(p.cv.wait(g).unwrap()); } } }
            let (f, n) = { let mut g = p.job.lock().unwrap(); seen = g.0; if g.1.is_some() { g.3 += 1; } (g.1, g.2) };
            if let Some(f) = f { p.run(f, n); p.job.lock().unwrap().3 -= 1; } } }); }
        p })
}
impl Pool {
    fn run(&self, f: Job, n: usize) { loop { let i = self.next.fetch_add(1, AcqRel); if i >= n { break; } f(i); self.done.fetch_add(1, AcqRel); } }
}
/// f(0..n) on the pool plus the calling thread; returns when all are done. Nested calls (from a pool worker) run inline.
fn par(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if n <= 1 || IN_POOL.with(|c| c.get()) { for i in 0..n { f(i); } return; }
    let p = pool(); let _c = p.call.lock().unwrap();
    // SAFETY: f outlives this call; we return only after every item finished and no worker holds the job (active count == 0).
    let fj: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) };
    p.done.store(0, Release); p.next.store(0, Release);
    let g0 = { let mut g = p.job.lock().unwrap(); g.0 += 1; g.1 = Some(fj); g.2 = n; g.0 };
    p.gen.store(g0, Release); { let _l = p.m.lock().unwrap(); p.cv.notify_all(); }
    p.run(fj, n);
    while p.done.load(Acquire) < n { std::hint::spin_loop(); }
    loop { let mut g = p.job.lock().unwrap(); if g.3 == 0 { g.1 = None; g.2 = 0; break; } drop(g); std::hint::spin_loop(); }
}
/// E1-18 probe: mean wall time of one par(nthr(), f) call whose items do `work` spin iterations each (pool overhead incl. wake-up).
pub fn par_overhead(iters: usize, work: usize) -> f64 {
    let f = |_: usize| { for _ in 0..work { std::hint::spin_loop(); } };
    par(nthr(), &f); let t0 = std::time::Instant::now();
    for k in 0..iters { par(nthr(), &f); if k % 64 == 0 { std::thread::sleep(std::time::Duration::from_micros(200)); } }
    t0.elapsed().as_secs_f64() / iters as f64
}
// ---------------------------------------------------------------- E1-36 Hadamard rotation of the routed experts (must match wq.rs fwht/rsign exactly)
/// rotation for layer il: GGUF croc.expert_rot=1 (all layers), ENG_ROT=1 (all) or ENG_ROT_L=20,21 (listed layers; partial test builds)
fn erot(il: usize) -> bool { static R: std::sync::OnceLock<(bool, Vec<usize>)> = std::sync::OnceLock::new();
    let r = R.get_or_init(|| (std::env::var("ENG_ROT").as_deref() == Ok("1"), std::env::var("ENG_ROT_L").map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or_default()));
    gguf::EXPERT_ROT.load(std::sync::atomic::Ordering::Relaxed) || r.0 || r.1.contains(&il) }
pub fn fwht(v: &mut [f32]) { let n = v.len(); let mut h = 1; while h < n { for i in (0..n).step_by(2 * h) { for j in i..i + h { let (a, b) = (v[j], v[j + h]); v[j] = a + b; v[j + h] = a - b; } } h *= 2; } }
pub fn rsign(n: usize, seed: u64) -> Vec<f32> { let mut s = 0x9E3779B97F4A7C15u64 ^ seed.wrapping_mul(0xD1B54A32D192ED03); (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; if s & 1 == 1 { -1. } else { 1. } }).collect() }
fn rsign_c(seed: u64) -> &'static [f32] { static A: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new(); static B: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    if seed == 1 { A.get_or_init(|| rsign(2048, 1)) } else { B.get_or_init(|| rsign(512, 2)) } }
fn rotv(x: &[f32], d: &[f32]) -> Vec<f32> { let mut v: Vec<f32> = x.iter().zip(d).map(|(a, b)| a * b).collect(); fwht(&mut v); let s = 1. / (v.len() as f32).sqrt(); for a in v.iter_mut() { *a *= s; } v }

#[cfg(test)]
mod gqa_tests {
    use super::*;
    /// The previous per-head loop, kept as the reference.
    fn per_head(q: &[f32], kc: &[f32], vc: &[f32], n: usize) -> Vec<f32> {
        let mut o = vec![0f32; NH * HD];
        for h in 0..NH {
            let kh = h / (NH / NKV);
            let qh = &q[h * HD..(h + 1) * HD];
            let sc: Vec<f32> = (0..n).map(|t| { let k = &kc[(t * NKV + kh) * HD..][..HD]; qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 16.0 }).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect(); let z: f32 = e.iter().sum();
            for t in 0..n { let v = &vc[(t * NKV + kh) * HD..][..HD]; for j in 0..HD { o[h * HD + j] += e[t] / z * v[j]; } }
        }
        o
    }
    #[test]
    fn gqa_sharing_is_bitwise_identical() {
        let mut s = 7u64;
        let mut r = |a: f32| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); f16r(((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * a) };
        for (n, a) in [(1usize, 2.0f32), (37, 2.0), (300, 30.0), (2048, 30.0)] {
            let q: Vec<f32> = (0..NH * HD).map(|_| r(a)).collect();
            let k: Vec<f32> = (0..n * NKV * HD).map(|_| r(a)).collect();
            let v: Vec<f32> = (0..n * NKV * HD).map(|_| r(4.0)).collect();
            let (kb, vb): (Vec<u16>, Vec<u16>) = (k.iter().map(|&x| vdot::f16_bits(x)).collect(), v.iter().map(|&x| vdot::f16_bits(x)).collect());
            let (x, y) = (gqa_attend(&q, &kb, &vb, n), per_head(&q, &k, &v, n));
            assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "n={n}");
        }
    }
    /// E1-A2: storing f16_bits(x) and widening gives exactly the f32 the cache held before (f16r(x)), on both dispatch paths.
    #[test]
    fn f16_storage_is_exact() {
        let mut xs: Vec<f32> = (0..=u32::MAX / 4099).map(|i| f32::from_bits(i.wrapping_mul(4099))).filter(|x| x.is_finite()).collect();
        xs.extend([0.0, -0.0, 65504.0, 65519.9, 65520.0, -65520.0, 6.103515625e-05, 6.1e-05, 5.960464477539063e-08, 2.9e-08, 3.0e-08, 1e-30, f32::MAX]);
        let hb: Vec<u16> = xs.iter().map(|&x| vdot::f16_bits(x)).collect();
        let mut out = vec![0f32; xs.len()];
        vdot::h2f(&hb, &mut out);
        for ((x, o), &h) in xs.iter().zip(&out).zip(&hb) {
            assert_eq!(o.to_bits(), f16r(*x).to_bits(), "x={x:e}");
            assert_eq!(vdot::f16(h).to_bits(), o.to_bits(), "scalar vs dispatched, x={x:e}");
        }
    }
    fn filled(n: usize) -> State {
        let mut st = State::new(); let mut s = 11u64;
        let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0 };
        for v in st.conv.iter_mut().chain(st.ssm.iter_mut()) { for x in v.iter_mut() { *x = r(); } }
        for v in st.k.iter_mut().chain(st.v.iter_mut()) { *v = (0..n * NKV * HD).map(|_| vdot::f16_bits(r())).collect(); }
        st.pos = n; st
    }
    fn same(a: &State, b: &State) -> bool {
        a.pos == b.pos && a.k == b.k && a.v == b.v
            && a.conv.iter().chain(&a.ssm).zip(b.conv.iter().chain(&b.ssm)).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
    }
    /// E1-A2: round trip is bitwise, the size is 8 + 8 + recurrent f32 + 2 bytes per KV element, pre-A2 files are rejected.
    #[test]
    fn state_bytes_roundtrip_and_old_format_rejected() {
        let st = filled(37);
        let b = st.to_bytes();
        let rec: usize = st.conv.iter().chain(&st.ssm).map(|v| 8 + 4 * v.len()).sum();
        assert_eq!(b.len(), 16 + rec + 2 * NL / 4 * (8 + 2 * 37 * NKV * HD));
        assert!(same(&State::from_bytes(&b).unwrap(), &st));
        assert!(State::from_bytes(&b[..b.len() - 1]).is_none());
        // pre-A2 layout: pos, then (len, f32 LE) for conv/ssm/k/v
        let mut old = (st.pos as u64).to_le_bytes().to_vec();
        for v in st.conv.iter().chain(&st.ssm) { old.extend((v.len() as u64).to_le_bytes()); for x in v { old.extend(x.to_le_bytes()); } }
        for v in st.k.iter().chain(&st.v) { old.extend((v.len() as u64).to_le_bytes()); for &h in v { old.extend(vdot::f16(h).to_le_bytes()); } }
        assert!(State::from_bytes(&old).is_none());
        assert!(State::from_bytes(&[]).is_none());
    }
    /// E1-A2: Snap rollback truncates the f16 KV rows to the snapshot position and restores conv/ssm bitwise.
    #[test]
    fn snap_rollback_with_f16_kv() {
        let a = filled(20);
        let snap = Snap::of(&a);
        let mut b = filled(25);
        for (x, y) in b.k.iter_mut().chain(b.v.iter_mut()).zip(a.k.iter().chain(&a.v)) { x[..y.len()].copy_from_slice(y); }
        snap.restore(&mut b);
        assert!(same(&a, &b));
    }
}
