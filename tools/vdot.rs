//! Register-blocked weight-row x activation-column dot products for ggml block types (CrocMonster Q9-32c/Q9-33).
//! Each kernel decodes a weight block once and uses it for NC Q8_K columns; per column it keeps the exact per-lane integer sums and
//! float sequence of the AVX2 path of mainline ggml_vec_dot_{iq3_xxs,iq2_s,q6_K}_q8_K, so results are bit-identical (checked by q95 vdot).
#![allow(dead_code)]
pub const IQ3B: usize = 98; pub const Q8KB: usize = 292;
pub fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let bits = if e == 0 { if m == 0 { s << 31 } else { let mut e2 = 127 - 15 + 1; let mut m2 = m; while m2 & 1024 == 0 { m2 <<= 1; e2 -= 1; } (s << 31) | ((e2 as u32) << 23) | ((m2 & 1023) << 13) } }
        else if e == 31 { (s << 31) | (255 << 23) | (m << 13) } else { (s << 31) | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn hsum8(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let mut r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    _mm_cvtss_f32(r)
}

/// One row x NC columns. x: row blocks (nb x 98 B), ys[c]: column c (nb x 292 B). grid: iq3xxs_grid, signs: keven_signs_q2xs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn iq3_multi<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u32; 256], signs: &[u64; 128]) {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); NC];
    for i in 0..nb {
        let xb = x.add(i * IQ3B);
        let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let q3 = xb.add(2); let gas = xb.add(2 + 64);
        let mut sum = [_mm256_setzero_si256(); NC];
        for ib in 0..4 { // pairs of 32-blocks
            let q = q3.add(16 * ib);
            let g = |k: usize| grid[*q.add(k) as usize] as i32;
            let q2_1 = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            let q2_2 = _mm256_set_epi32(g(15), g(14), g(13), g(12), g(11), g(10), g(9), g(8));
            let a0 = u32::from_le_bytes(std::ptr::read_unaligned(gas.add(8 * ib) as *const [u8; 4]));
            let a1 = u32::from_le_bytes(std::ptr::read_unaligned(gas.add(8 * ib + 4) as *const [u8; 4]));
            let sg = |a: u32, s: u32| signs[((a >> s) & 127) as usize] as i64;
            let s2_1 = _mm256_set_epi64x(sg(a0, 21), sg(a0, 14), sg(a0, 7), sg(a0, 0));
            let s2_2 = _mm256_set_epi64x(sg(a1, 21), sg(a1, 14), sg(a1, 7), sg(a1, 0));
            let m1 = _mm256_set1_epi16((2 * (a0 >> 28) + 1) as i16);
            let m2 = _mm256_set1_epi16((2 * (a1 >> 28) + 1) as i16);
            for c in 0..NC {
                let q8 = ys[c].add(i * Q8KB + 4 + 64 * ib);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8_1, s2_1)), m1);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(q8_2, s2_2)), m2);
                sum[c] = _mm256_add_epi32(sum[c], _mm256_add_epi32(p1, p2));
            }
        }
        for c in 0..NC {
            let dy = std::ptr::read_unaligned(ys[c].add(i * Q8KB) as *const f32);
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy), _mm256_cvtepi32_ps(sum[c]), acc[c]);
        }
    }
    for c in 0..NC { out[c] = 0.25 * hsum8(acc[c]); }
}


/// scale shuffle masks: bytes 0..7 = 2*is, 8..15 = 2*is+1 (same as the former _mm_set_epi8 masks)
static Q6_SHUF: [[u8; 16]; 8] = { let mut t = [[0u8; 16]; 8]; let mut i = 0; while i < 8 { let mut b = 0; while b < 16 { t[i][b] = (2 * i + b / 8) as u8; b += 1; } i += 1; } t };
/// Q6_K x Q8_K, one row x NC columns, per-lane integer sums and float sequence of mainline ggml_vec_dot_q6_K_q8_K (AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn q6k_multi<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
    use std::arch::x86_64::*;
    let (m3, m15) = (_mm256_set1_epi8(3), _mm256_set1_epi8(15));
    let mut acc = [_mm256_setzero_ps(); NC];
    for i in 0..nb {
        let xb = x.add(i * 210);
        let dx = f16(u16::from_le_bytes([*xb.add(208), *xb.add(209)]));
        let scales = _mm_loadu_si128(xb.add(192) as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let mut sumi = [_mm256_setzero_si256(); NC];
        for j in 0..2 {
            let q4 = xb.add(64 * j); let qh = xb.add(128 + 32 * j);
            let b1 = _mm256_loadu_si256(q4 as *const __m256i); let b2 = _mm256_loadu_si256(q4.add(32) as *const __m256i);
            let bh = _mm256_loadu_si256(qh as *const __m256i);
            let h0 = _mm256_slli_epi16(_mm256_and_si256(bh, m3), 4);
            let h1 = _mm256_slli_epi16(_mm256_and_si256(bh, _mm256_set1_epi8(12)), 2);
            let h2 = _mm256_and_si256(bh, _mm256_set1_epi8(48));
            let h3 = _mm256_srli_epi16(_mm256_and_si256(bh, _mm256_set1_epi8(-64)), 2);
            let q = [_mm256_or_si256(_mm256_and_si256(b1, m15), h0), _mm256_or_si256(_mm256_and_si256(b2, m15), h1),
                     _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), h2), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), h3)];
            let sc: [__m256i; 4] = std::array::from_fn(|k| { let is = (4 * j + k) as i8;
                let mask = _mm_loadu_si128(Q6_SHUF[is as usize].as_ptr() as *const __m128i); // table as mainline get_scale_shuffle (E1-15)
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, mask)) });
            for c in 0..NC {
                let q8 = ys[c].add(i * Q8KB + 4 + 128 * j);
                // four independent products, pairwise sums as mainline (shorter dependency chain; integer adds -> bitwise identical, E1-15)
                let p: [__m256i; 4] = std::array::from_fn(|k| _mm256_madd_epi16(sc[k], _mm256_maddubs_epi16(q[k], _mm256_loadu_si256(q8.add(32 * k) as *const __m256i))));
                sumi[c] = _mm256_add_epi32(_mm256_add_epi32(sumi[c], _mm256_add_epi32(p[0], p[1])), _mm256_add_epi32(p[2], p[3]));
            }
        }
        for c in 0..NC {
            let yb = ys[c].add(i * Q8KB);
            let q8sums = _mm256_loadu_si256(yb.add(4 + 256) as *const __m256i);
            let sub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            let d = std::ptr::read_unaligned(yb as *const f32) * dx;
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(sumi[c], sub)), acc[c]);
        }
    }
    for c in 0..NC { out[c] = hsum8(acc[c]); }
}


/// IQ2_S x Q8_K, one row x NC columns, same per-lane integer sums and float sequence as mainline ggml_vec_dot_iq2_s_q8_K (AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn iq2s_multi<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u64; 1024]) {
    use std::arch::x86_64::*;
    let mask1 = _mm256_set_epi8(3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2, 1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
    let mask2 = _mm256_set_epi8(-128,64,32,16,8,4,2,1, -128,64,32,16,8,4,2,1, -128,64,32,16,8,4,2,1, -128,64,32,16,8,4,2,1);
    let mut acc = [_mm256_setzero_ps(); NC];
    for i in 0..nb {
        let xb = x.add(i * 82);
        let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let qs0 = xb.add(2); let sg = xb.add(2 + 32); let qh = xb.add(2 + 64); let scb = xb.add(2 + 72);
        let mut sum = [_mm256_setzero_si256(); NC];
        for ib in (0..8).step_by(2) {
            let qs = qs0.add(4 * ib);
            let gi = |k: usize, h: u8, sh: u32| grid[(*qs.add(k) as usize) | ((((h as u32) << sh) & 0x300) as usize)] as i64;
            let (h0, h1) = (*qh.add(ib), *qh.add(ib + 1));
            let q2_1 = _mm256_set_epi64x(gi(3, h0, 2), gi(2, h0, 4), gi(1, h0, 6), gi(0, h0, 8));
            let q2_2 = _mm256_set_epi64x(gi(7, h1, 2), gi(6, h1, 4), gi(5, h1, 6), gi(4, h1, 8));
            let sgn = |k: usize| u16::from_le_bytes([*sg.add(2 * (2 * ib + k)), *sg.add(2 * (2 * ib + k) + 1)]) as u32;
            let a1 = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((sgn(0) | (sgn(1) << 16)) as i32), mask1), mask2);
            let s2_1 = _mm256_cmpeq_epi8(a1, mask2);
            let a2 = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((sgn(2) | (sgn(3) << 16)) as i32), mask1), mask2);
            let s2_2 = _mm256_cmpeq_epi8(a2, mask2);
            // scale of 16-weight sub-block b = 2*(nibble)+1, nibble = low (even b) / high (odd b) of scales[b/2]
            let scv = |b: usize| { let v = *scb.add(b / 2); (2 * (if b % 2 == 0 { v & 15 } else { v >> 4 }) + 1) as i16 };
            let sc1 = _mm256_setr_m128i(_mm_set1_epi16(scv(2 * ib)), _mm_set1_epi16(scv(2 * ib + 1)));
            let sc2 = _mm256_setr_m128i(_mm_set1_epi16(scv(2 * ib + 2)), _mm_set1_epi16(scv(2 * ib + 3)));
            for c in 0..NC {
                let q8 = ys[c].add(i * Q8KB + 4 + 32 * ib);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                let q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, q8s_1), sc1);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, q8s_2), sc2);
                sum[c] = _mm256_add_epi32(sum[c], _mm256_add_epi32(p1, p2));
            }
        }
        for c in 0..NC {
            let dy = std::ptr::read_unaligned(ys[c].add(i * Q8KB) as *const f32);
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy), _mm256_cvtepi32_ps(sum[c]), acc[c]);
        }
    }
    for c in 0..NC { out[c] = 0.125 * hsum8(acc[c]); }
}


// ---- E1-28 IQ3_S (ggml type 21): d f16 | qs[64] | qh[8] | signs[32] | scales[4] = 110 B per 256 weights ----
pub const IQ3SB: usize = 110;
/// byte j = 0xFF if bit j of the index is set (negative), else 0x01
pub static SIGN8: [u64; 256] = { let mut t = [0u64; 256]; let mut i = 0; while i < 256 { let mut j = 0; let mut v = 0u64; while j < 8 { v |= (if (i >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j); j += 1; } t[i] = v; i += 1; } t };
#[inline(always)]
fn iq3s_idx(qs: *const u8, qh: u8, k: usize) -> usize { unsafe { *qs.add(k) as usize | ((((qh as u32) << (8 - k)) & 256) as usize) } }
/// reference = ggml_vec_dot_iq3_s_q8_K generic: exact int block sum, then sumf += d * bsum
pub fn iq3s_scalar(nb: usize, x: *const u8, y: *const u8, grid: &[u32; 512]) -> f32 {
    let mut sumf = 0f32;
    for i in 0..nb { unsafe {
        let xb = x.add(i * IQ3SB); let yb = y.add(i * Q8KB);
        let d = f16(u16::from_le_bytes([*xb, *xb.add(1)])) * std::ptr::read_unaligned(yb as *const f32);
        let (qs, qh, sg, sc) = (xb.add(2), xb.add(66), xb.add(74), xb.add(106)); let q8 = yb.add(4) as *const i8;
        let mut bsum = 0i32;
        for b in 0..8 { // 32-weight sub-blocks
            let ls = 2 * ((*sc.add(b / 2) >> (4 * (b & 1))) & 15) as i32 + 1; let mut sumi = 0i32;
            for k in 0..8 { let g = grid[iq3s_idx(qs.add(8 * b), *qh.add(b), k)].to_le_bytes(); let s = *sg.add(4 * b + k / 2);
                for j in 0..4 { let w = g[j] as i32; let neg = (s >> (4 * (k & 1) + j)) & 1 == 1; let q = *q8.add(32 * b + 4 * k + j) as i32; sumi += if neg { -w * q } else { w * q }; } }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    } }
    sumf
}
/// IQ3_S x Q8_K, one row x NC columns; same integer block sums and float order as iq3s_scalar (bit-identical).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn iq3s_multi<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u32; 512]) {
    use std::arch::x86_64::*;
    let mut sumf = [0f32; NC];
    for i in 0..nb {
        let xb = x.add(i * IQ3SB);
        let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let (qs, qh, sg, sc) = (xb.add(2), xb.add(66), xb.add(74), xb.add(106));
        let mut sum = [_mm256_setzero_si256(); NC];
        for b in 0..8 {
            let q = qs.add(8 * b); let h = *qh.add(b);
            let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q as *const __m128i));
            let hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(h as i32), _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8)), _mm256_set1_epi32(256));
            let w = _mm256_i32gather_epi32::<4>(grid.as_ptr() as *const i32, _mm256_or_si256(lo, hi));
            let s4 = sg.add(4 * b);
            let s = _mm256_set_epi64x(SIGN8[*s4.add(3) as usize] as i64, SIGN8[*s4.add(2) as usize] as i64, SIGN8[*s4.add(1) as usize] as i64, SIGN8[*s4 as usize] as i64);
            let m = _mm256_set1_epi16((2 * ((*sc.add(b / 2) >> (4 * (b & 1))) & 15) + 1) as i16);
            for c in 0..NC {
                let q8 = _mm256_loadu_si256(ys[c].add(i * Q8KB + 4 + 32 * b) as *const __m256i);
                sum[c] = _mm256_add_epi32(sum[c], _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_sign_epi8(q8, s)), m));
            }
        }
        for c in 0..NC {
            let v = sum[c]; let r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4e)); let r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xb1));
            let dy = std::ptr::read_unaligned(ys[c].add(i * Q8KB) as *const f32);
            sumf[c] += dx * dy * _mm_cvtsi128_si32(r) as f32;
        }
    }
    *out = sumf;
}

// ---- E1-29 Q8_0 (ggml type 8): f16 d | 32 x i8 = 34 B per 32 weights; activation also Q8_0 (vec_dot_type of q8_0) ----
pub const Q80B: usize = 34;
/// quantize_row_q8_0_ref: d = amax/127 stored as f16 (F16C, round-to-nearest-even like GGML_FP32_TO_FP16), q = roundf(x/d)
#[cfg(target_arch = "x86_64")]
pub fn q80(x: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; x.len() / 32 * Q80B];
    for (b, o) in x.chunks(32).zip(out.chunks_mut(Q80B)) {
        let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0; let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let h: u16 = unsafe { use std::arch::x86_64::*; _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(d))) as u16 };
        o[..2].copy_from_slice(&h.to_le_bytes());
        for j in 0..32 { o[2 + j] = ((b[j] * id).round() as i32) as i8 as u8; }
    }
    out
}
/// ggml_vec_dot_q8_0_q8_0 generic: sumf += sumi * (dx * dy)
pub fn q80_scalar(nb: usize, x: *const u8, y: *const u8) -> f32 {
    let mut sumf = 0f32;
    for i in 0..nb { unsafe {
        let (xb, yb) = (x.add(i * Q80B), y.add(i * Q80B)); let mut s = 0i32;
        for j in 0..32 { s += (*xb.add(2 + j) as i8 as i32) * (*yb.add(2 + j) as i8 as i32); }
        sumf += s as f32 * (f16(u16::from_le_bytes([*xb, *xb.add(1)])) * f16(u16::from_le_bytes([*yb, *yb.add(1)])));
    } }
    sumf
}
/// E1-54: float sequence of mainline ggml_vec_dot_q8_0_q8_0 AVX2 (arch/x86/quants.c): per block acc = fmadd(dx*dy, cvt(madd(maddubs(|x|, sign(y,x)), 1)), acc),
/// hsum_float_8 at the end, F16C scales. Mathematically equal to q80_scalar; bit-identical to llama.cpp's AVX2 build, not to the generic reference.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn q80_multi_v<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); NC];
    let ones = _mm256_set1_epi16(1);
    let h = |p: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*p, *p.add(1)]) as i32)));
    for i in 0..nb {
        let xb = x.add(i * Q80B); let dx = h(xb);
        let w = _mm256_loadu_si256(xb.add(2) as *const __m256i); let aw = _mm256_sign_epi8(w, w);
        for c in 0..NC {
            let yb = ys[c].add(i * Q80B);
            let q = _mm256_sign_epi8(_mm256_loadu_si256(yb.add(2) as *const __m256i), w);
            let v = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, q), ones));
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(dx * h(yb)), v, acc[c]);
        }
    }
    for c in 0..NC {
        let r = _mm_add_ps(_mm256_extractf128_ps(acc[c], 1), _mm256_castps256_ps128(acc[c]));
        let r = _mm_add_ps(r, _mm_movehl_ps(r, r)); let r = _mm_add_ss(r, _mm_movehdup_ps(r));
        out[c] = _mm_cvtss_f32(r);
    }
}
/// same integer sums and float order as q80_scalar (bit-identical), AVX2 integer part
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn q80_multi<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
    use std::arch::x86_64::*;
    let mut sumf = [0f32; NC];
    let ones = _mm256_set1_epi16(1);
    for i in 0..nb {
        let xb = x.add(i * Q80B); let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let w = _mm256_loadu_si256(xb.add(2) as *const __m256i); let aw = _mm256_sign_epi8(w, w);
        for c in 0..NC {
            let yb = ys[c].add(i * Q80B);
            let q = _mm256_sign_epi8(_mm256_loadu_si256(yb.add(2) as *const __m256i), w);
            let v = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, q), ones);
            let r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4e)); let r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xb1));
            sumf[c] += _mm_cvtsi128_si32(r) as f32 * (dx * f16(u16::from_le_bytes([*yb, *yb.add(1)])));
        }
    }
    *out = sumf;
}
