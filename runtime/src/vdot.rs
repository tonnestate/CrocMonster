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
unsafe fn iq3_multi_avx2<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u32; 256], signs: &[u64; 128]) {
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
unsafe fn q6k_multi_avx2<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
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
unsafe fn iq2s_multi_avx2<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u64; 1024]) {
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
unsafe fn iq3s_multi_avx2<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u32; 512]) {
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
        let h: u16 = f16_bits(d);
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
unsafe fn q80_multi_v_avx2<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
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
/// E1-A1 (V3): q80_multi_v_avx2 for two weight rows at once. The activation scales come preconverted (dys[c][i] == f16 of
/// block i of column c, exact), and each activation vector is loaded once for both rows. Per (row, column) the operation
/// sequence is that of q80_multi_v_avx2, so both outputs are bit-identical to two separate calls (test below).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q80_multi_v2_avx2<const NC: usize>(nb: usize, x0: *const u8, x1: *const u8, ys: &[*const u8; NC], dys: &[&[f32]; NC], o0: &mut [f32; NC], o1: &mut [f32; NC]) {
    use std::arch::x86_64::*;
    let (mut a0, mut a1) = ([_mm256_setzero_ps(); NC], [_mm256_setzero_ps(); NC]);
    let ones = _mm256_set1_epi16(1);
    let h = |p: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*p, *p.add(1)]) as i32)));
    for i in 0..nb {
        let (b0, b1) = (x0.add(i * Q80B), x1.add(i * Q80B)); let (d0, d1) = (h(b0), h(b1));
        let w0 = _mm256_loadu_si256(b0.add(2) as *const __m256i); let aw0 = _mm256_sign_epi8(w0, w0);
        let w1 = _mm256_loadu_si256(b1.add(2) as *const __m256i); let aw1 = _mm256_sign_epi8(w1, w1);
        for c in 0..NC {
            let y = _mm256_loadu_si256(ys[c].add(i * Q80B + 2) as *const __m256i); let dy = *dys[c].get_unchecked(i);
            let v0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(y, w0)), ones));
            let v1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(y, w1)), ones));
            a0[c] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy), v0, a0[c]);
            a1[c] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy), v1, a1[c]);
        }
    }
    let hs = |a: __m256| { let r = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
        let r = _mm_add_ps(r, _mm_movehl_ps(r, r)); _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r))) };
    for c in 0..NC { o0[c] = hs(a0[c]); o1[c] = hs(a1[c]); }
}
/// same integer sums and float order as q80_scalar (bit-identical), AVX2 integer part
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q80_multi_avx2<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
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

// ---- TC-007E: SSE2-compatible kernels, selected at run time (AVX2+FMA+F16C detected, ENG_SSE2=1 forces them) ----
// Each one emulates the 8 i32 lanes of its AVX2 kernel: saturating maddubs, madd, the same lane-wise FMA (f32::mul_add is
// correctly rounded, like vfmadd) and the same horizontal sum order, so the results are bit-identical (tests below).

/// AVX2+FMA+F16C usable and not disabled by ENG_SSE2=1.
pub fn avx2() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        { std::env::var("ENG_SSE2").as_deref() != Ok("1") && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") }
        #[cfg(not(target_arch = "x86_64"))]
        { false }
    })
}
/// E1-A2: f16 bits -> f32 (exact widening) for one KV row; F16C vcvtph2ps when avx2(), else the software `f16`.
pub fn h2f(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if avx2() { unsafe { h2f_f16c(src, dst) }; return; }
    for (d, &h) in dst.iter_mut().zip(src) { *d = f16(h); }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn h2f_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n8 = src.len() / 8 * 8;
    for i in (0..n8).step_by(8) { _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i))); }
    for i in n8..src.len() { dst[i] = f16(src[i]); }
}
/// f32 -> f16 bits, round to nearest even (as vcvtps2ph with imm 0)
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits(); let s = ((b >> 16) & 0x8000) as u16; let a = b & 0x7fff_ffff;
    if a > 0x7f80_0000 { return s | 0x7e00 | ((a >> 13) & 0x3ff) as u16; }
    if a >= 0x477f_f000 { return s | 0x7c00; }
    if a < 0x3880_0000 { return s | (f32::from_bits(a) / 5.960464477539063e-08).round_ties_even() as u16; }
    let m = a + 0x0fff + ((a >> 13) & 1);
    s | ((m >> 13) - (112 << 10)) as u16
}
#[inline(always)]
fn sgn8(q: i8, s: i8) -> i8 { if s < 0 { q.wrapping_neg() } else if s == 0 { 0 } else { q } }
/// madd_epi16(maddubs_epi16(a, b), m) on one 32-byte vector: 8 i32 lanes
#[inline(always)]
fn mm(a: &[u8; 32], b: &[i8; 32], m: &[i16; 16]) -> [i32; 8] {
    std::array::from_fn(|l| (0..2).fold(0i32, |acc, h| { let k = 4 * l + 2 * h;
        let p = (a[k] as i32 * b[k] as i32 + a[k + 1] as i32 * b[k + 1] as i32).clamp(-32768, 32767);
        acc.wrapping_add(p * m[2 * l + h] as i32) }))
}
#[inline(always)]
fn hsum8s(a: &[f32; 8]) -> f32 { let r = [a[4] + a[0], a[5] + a[1], a[6] + a[2], a[7] + a[3]]; (r[0] + r[2]) + (r[1] + r[3]) }
#[inline(always)]
unsafe fn ld32(p: *const u8) -> [u8; 32] { std::ptr::read_unaligned(p as *const [u8; 32]) }
#[inline(always)]
fn i8s(a: [u8; 32]) -> [i8; 32] { a.map(|v| v as i8) }
fn bytes4(v: [u64; 4]) -> [u8; 32] { let mut o = [0u8; 32]; for k in 0..4 { o[8 * k..8 * k + 8].copy_from_slice(&v[k].to_le_bytes()); } o }

unsafe fn iq3_multi_s<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u32; 256], signs: &[u64; 128]) {
    let mut acc = [[0f32; 8]; NC];
    for i in 0..nb {
        let xb = x.add(i * IQ3B);
        let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let q3 = xb.add(2); let gas = xb.add(2 + 64);
        let mut sum = [[0i32; 8]; NC];
        for ib in 0..4 {
            let q = q3.add(16 * ib);
            let gv = |o: usize| { let mut b = [0u8; 32]; for k in 0..8 { b[4 * k..4 * k + 4].copy_from_slice(&grid[*q.add(o + k) as usize].to_le_bytes()); } b };
            let (q2_1, q2_2) = (gv(0), gv(8));
            let a0 = u32::from_le_bytes(std::ptr::read_unaligned(gas.add(8 * ib) as *const [u8; 4]));
            let a1 = u32::from_le_bytes(std::ptr::read_unaligned(gas.add(8 * ib + 4) as *const [u8; 4]));
            let sv = |a: u32| i8s(bytes4([0, 7, 14, 21].map(|sh| signs[((a >> sh) & 127) as usize])));
            let (s2_1, s2_2) = (sv(a0), sv(a1));
            let (m1, m2) = ([(2 * (a0 >> 28) + 1) as i16; 16], [(2 * (a1 >> 28) + 1) as i16; 16]);
            for c in 0..NC {
                let q8 = ys[c].add(i * Q8KB + 4 + 64 * ib);
                let (y1, y2) = (i8s(ld32(q8)), i8s(ld32(q8.add(32))));
                let p1 = mm(&q2_1, &std::array::from_fn(|k| sgn8(y1[k], s2_1[k])), &m1);
                let p2 = mm(&q2_2, &std::array::from_fn(|k| sgn8(y2[k], s2_2[k])), &m2);
                for l in 0..8 { sum[c][l] = sum[c][l].wrapping_add(p1[l].wrapping_add(p2[l])); }
            }
        }
        for c in 0..NC {
            let d = dx * std::ptr::read_unaligned(ys[c].add(i * Q8KB) as *const f32);
            for l in 0..8 { acc[c][l] = d.mul_add(sum[c][l] as f32, acc[c][l]); }
        }
    }
    for c in 0..NC { out[c] = 0.25 * hsum8s(&acc[c]); }
}

unsafe fn q6k_multi_s<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
    let mut acc = [[0f32; 8]; NC];
    for i in 0..nb {
        let xb = x.add(i * 210);
        let dx = f16(u16::from_le_bytes([*xb.add(208), *xb.add(209)]));
        let scales: [i8; 16] = std::ptr::read_unaligned(xb.add(192) as *const [i8; 16]);
        let mut sumi = [[0i32; 8]; NC];
        for j in 0..2 {
            let (b1, b2, bh) = (ld32(xb.add(64 * j)), ld32(xb.add(64 * j + 32)), ld32(xb.add(128 + 32 * j)));
            let q: [[u8; 32]; 4] = [std::array::from_fn(|k| (b1[k] & 15) | ((bh[k] & 3) << 4)), std::array::from_fn(|k| (b2[k] & 15) | ((bh[k] & 12) << 2)),
                                    std::array::from_fn(|k| (b1[k] >> 4) | (bh[k] & 48)), std::array::from_fn(|k| (b2[k] >> 4) | ((bh[k] & 192) >> 2))];
            let sc: [[i16; 16]; 4] = std::array::from_fn(|k| { let is = 4 * j + k; std::array::from_fn(|b| scales[2 * is + b / 8] as i16) });
            for c in 0..NC {
                let q8 = ys[c].add(i * Q8KB + 4 + 128 * j);
                for k in 0..4 { let p = mm(&q[k], &i8s(ld32(q8.add(32 * k))), &sc[k]); for l in 0..8 { sumi[c][l] = sumi[c][l].wrapping_add(p[l]); } }
            }
        }
        for c in 0..NC {
            let yb = ys[c].add(i * Q8KB);
            let bs: [i16; 16] = std::ptr::read_unaligned(yb.add(4 + 256) as *const [i16; 16]);
            let d = std::ptr::read_unaligned(yb as *const f32) * dx;
            for l in 0..8 {
                let sub = (bs[2 * l] as i32 * scales[2 * l] as i32).wrapping_add(bs[2 * l + 1] as i32 * scales[2 * l + 1] as i32).wrapping_shl(5);
                acc[c][l] = d.mul_add(sumi[c][l].wrapping_sub(sub) as f32, acc[c][l]);
            }
        }
    }
    for c in 0..NC { out[c] = hsum8s(&acc[c]); }
}

unsafe fn iq2s_multi_s<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC], grid: &[u64; 1024]) {
    let mut acc = [[0f32; 8]; NC];
    for i in 0..nb {
        let xb = x.add(i * 82);
        let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let qs0 = xb.add(2); let sg = xb.add(2 + 32); let qh = xb.add(2 + 64); let scb = xb.add(2 + 72);
        let mut sum = [[0i32; 8]; NC];
        for ib in (0..8).step_by(2) {
            let qs = qs0.add(4 * ib);
            let gi = |k: usize, h: u8, sh: u32| grid[(*qs.add(k) as usize) | ((((h as u32) << sh) & 0x300) as usize)];
            let (h0, h1) = (*qh.add(ib), *qh.add(ib + 1));
            let q2_1 = bytes4([gi(0, h0, 8), gi(1, h0, 6), gi(2, h0, 4), gi(3, h0, 2)]);
            let q2_2 = bytes4([gi(4, h1, 8), gi(5, h1, 6), gi(6, h1, 4), gi(7, h1, 2)]);
            let sgn = |k: usize| u16::from_le_bytes([*sg.add(2 * (2 * ib + k)), *sg.add(2 * (2 * ib + k) + 1)]) as u32;
            let neg = |v: u32| -> [bool; 32] { std::array::from_fn(|b| (v >> (8 * (b / 8 % 4)) >> (b % 8)) & 1 == 1) };
            let (n1, n2) = (neg(sgn(0) | (sgn(1) << 16)), neg(sgn(2) | (sgn(3) << 16)));
            let scv = |b: usize| { let v = *scb.add(b / 2); (2 * (if b % 2 == 0 { v & 15 } else { v >> 4 }) + 1) as i16 };
            let sc1: [i16; 16] = std::array::from_fn(|k| scv(2 * ib + k / 8));
            let sc2: [i16; 16] = std::array::from_fn(|k| scv(2 * ib + 2 + k / 8));
            for c in 0..NC {
                let q8 = ys[c].add(i * Q8KB + 4 + 32 * ib);
                let (y1, y2) = (i8s(ld32(q8)), i8s(ld32(q8.add(32))));
                let p1 = mm(&q2_1, &std::array::from_fn(|k| if n1[k] { y1[k].wrapping_neg() } else { y1[k] }), &sc1);
                let p2 = mm(&q2_2, &std::array::from_fn(|k| if n2[k] { y2[k].wrapping_neg() } else { y2[k] }), &sc2);
                for l in 0..8 { sum[c][l] = sum[c][l].wrapping_add(p1[l].wrapping_add(p2[l])); }
            }
        }
        for c in 0..NC {
            let d = dx * std::ptr::read_unaligned(ys[c].add(i * Q8KB) as *const f32);
            for l in 0..8 { acc[c][l] = d.mul_add(sum[c][l] as f32, acc[c][l]); }
        }
    }
    for c in 0..NC { out[c] = 0.125 * hsum8s(&acc[c]); }
}

unsafe fn q80_multi_v_s<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC]) {
    let mut acc = [[0f32; 8]; NC];
    let ones = [1i16; 16];
    for i in 0..nb {
        let xb = x.add(i * Q80B); let dx = f16(u16::from_le_bytes([*xb, *xb.add(1)]));
        let w = i8s(ld32(xb.add(2))); let aw: [u8; 32] = w.map(|v| v.wrapping_abs() as u8);
        for c in 0..NC {
            let yb = ys[c].add(i * Q80B); let y = i8s(ld32(yb.add(2)));
            let v = mm(&aw, &std::array::from_fn(|k| sgn8(y[k], w[k])), &ones);
            let d = dx * f16(u16::from_le_bytes([*yb, *yb.add(1)]));
            for l in 0..8 { acc[c][l] = d.mul_add(v[l] as f32, acc[c][l]); }
        }
    }
    for c in 0..NC { out[c] = hsum8s(&acc[c]); }
}

/// E1-A1: SSE2-compatible mirror of q80_multi_v2_avx2 (same lanes and float sequence as q80_multi_v_s, scales preconverted).
#[cfg(target_arch = "x86_64")]
unsafe fn q80_multi_v2_s<const NC: usize>(nb: usize, x0: *const u8, x1: *const u8, ys: &[*const u8; NC], dys: &[&[f32]; NC], o0: &mut [f32; NC], o1: &mut [f32; NC]) {
    let (mut a0, mut a1) = ([[0f32; 8]; NC], [[0f32; 8]; NC]);
    let ones = [1i16; 16];
    for i in 0..nb {
        let (b0, b1) = (x0.add(i * Q80B), x1.add(i * Q80B));
        let (d0, d1) = (f16(u16::from_le_bytes([*b0, *b0.add(1)])), f16(u16::from_le_bytes([*b1, *b1.add(1)])));
        let (w0, w1) = (i8s(ld32(b0.add(2))), i8s(ld32(b1.add(2))));
        let (aw0, aw1): ([u8; 32], [u8; 32]) = (w0.map(|v| v.wrapping_abs() as u8), w1.map(|v| v.wrapping_abs() as u8));
        for c in 0..NC {
            let y = i8s(ld32(ys[c].add(i * Q80B + 2))); let dy = dys[c][i];
            let v0 = mm(&aw0, &std::array::from_fn(|k| sgn8(y[k], w0[k])), &ones);
            let v1 = mm(&aw1, &std::array::from_fn(|k| sgn8(y[k], w1[k])), &ones);
            let (e0, e1) = (d0 * dy, d1 * dy);
            for l in 0..8 { a0[c][l] = e0.mul_add(v0[l] as f32, a0[c][l]); a1[c][l] = e1.mul_add(v1[l] as f32, a1[c][l]); }
        }
    }
    for c in 0..NC { o0[c] = hsum8s(&a0[c]); o1[c] = hsum8s(&a1[c]); }
}
/// Activation scales of one Q8_0 vector as f32 (exact), for q80_multi_v2.
pub fn q80_scales(y: &[u8]) -> Vec<f32> { y.chunks_exact(Q80B).map(|b| f16(u16::from_le_bytes([b[0], b[1]]))).collect() }
/// Two rows x0, x1 against NC Q8_0 columns: o0/o1 bit-identical to q80_multi_v on each row; runtime AVX2/SSE2 dispatch.
pub unsafe fn q80_multi_v2<const NC: usize>(nb: usize, x0: *const u8, x1: *const u8, ys: &[*const u8; NC], dys: &[&[f32]; NC], o0: &mut [f32; NC], o1: &mut [f32; NC]) {
    for d in dys { assert!(d.len() >= nb); }
    #[cfg(target_arch = "x86_64")]
    { if avx2() { return q80_multi_v2_avx2::<NC>(nb, x0, x1, ys, dys, o0, o1); } q80_multi_v2_s::<NC>(nb, x0, x1, ys, dys, o0, o1) }
    #[cfg(not(target_arch = "x86_64"))]
    { q80_multi_v::<NC>(nb, x0, ys, o0); q80_multi_v::<NC>(nb, x1, ys, o1); }
}

macro_rules! dispatch {
    ($name:ident, $avx:ident, $s:expr, ($($a:ident: $t:ty),*)) => {
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name<const NC: usize>(nb: usize, x: *const u8, ys: &[*const u8; NC], out: &mut [f32; NC] $(, $a: $t)*) {
            #[cfg(target_arch = "x86_64")]
            if avx2() { return $avx::<NC>(nb, x, ys, out $(, $a)*); }
            $s(nb, x, ys, out $(, $a)*)
        }
    };
}
dispatch!(iq3_multi, iq3_multi_avx2, iq3_multi_s::<NC>, (grid: &[u32; 256], signs: &[u64; 128]));
dispatch!(q6k_multi, q6k_multi_avx2, q6k_multi_s::<NC>, ());
dispatch!(iq2s_multi, iq2s_multi_avx2, iq2s_multi_s::<NC>, (grid: &[u64; 1024]));
dispatch!(iq3s_multi, iq3s_multi_avx2, |nb, x, ys: &[*const u8; NC], out: &mut [f32; NC], g| { for c in 0..NC { out[c] = iq3s_scalar(nb, x, ys[c], g); } }, (grid: &[u32; 512]));
dispatch!(q80_multi, q80_multi_avx2, |nb, x, ys: &[*const u8; NC], out: &mut [f32; NC]| { for c in 0..NC { out[c] = q80_scalar(nb, x, ys[c]); } }, ());
dispatch!(q80_multi_v, q80_multi_v_avx2, q80_multi_v_s::<NC>, ());

#[cfg(test)]
mod sse2_tests {
    use super::*;
    struct R(u64);
    impl R { fn b(&mut self) -> u8 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 24) as u8 } }
    fn q8k(r: &mut R, nb: usize) -> Vec<u8> {
        let mut y = vec![0u8; nb * Q8KB];
        for b in 0..nb { let o = &mut y[b * Q8KB..][..Q8KB]; o[..4].copy_from_slice(&(0.01f32 + r.b() as f32 * 1e-4).to_le_bytes());
            let q: Vec<i8> = (0..256).map(|_| (r.b() % 255) as i8).map(|v| v.max(-127)).collect();
            for j in 0..256 { o[4 + j] = q[j] as u8; }
            for j in 0..16 { let s: i32 = q[16 * j..16 * j + 16].iter().map(|&v| v as i32).sum(); o[260 + 2 * j..262 + 2 * j].copy_from_slice(&(s as i16).to_le_bytes()); } }
        y
    }
    fn blocks(r: &mut R, nb: usize, size: usize, d_at: usize) -> Vec<u8> {
        let mut x: Vec<u8> = (0..nb * size).map(|_| r.b()).collect();
        for b in 0..nb { let h = 0x2000u16 + (r.b() as u16) * 16; x[b * size + d_at..b * size + d_at + 2].copy_from_slice(&h.to_le_bytes()); }
        x
    }
    #[test]
    fn scalar_kernels_are_bit_identical_to_avx2() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) { return; }
        let mut r = R(0x9e3779b97f4a7c15);
        let g3: Vec<u32> = (0..256).map(|i| super::super::iqtables::IQ3XXS_GRID[i]).collect(); let g3: [u32; 256] = g3.try_into().unwrap();
        let ks = &super::super::iqtables::KSIGNS_IQ2XS;
        let sg: [u64; 128] = std::array::from_fn(|k| (0..8).fold(0u64, |a, j| a | (if (ks[k] >> j) & 1 == 1 { 0xFFu64 } else { 0x01 }) << (8 * j)));
        for trial in 0..20 {
            let nb = 1 + trial % 4;
            let ys: Vec<Vec<u8>> = (0..4).map(|_| q8k(&mut r, nb)).collect(); let yp: [*const u8; 4] = std::array::from_fn(|c| ys[c].as_ptr());
            let (mut a, mut b) = ([0f32; 4], [0f32; 4]);
            let x = blocks(&mut r, nb, IQ3B, 0);
            unsafe { iq3_multi_avx2::<4>(nb, x.as_ptr(), &yp, &mut a, &g3, &sg); iq3_multi_s::<4>(nb, x.as_ptr(), &yp, &mut b, &g3, &sg); }
            assert!(a.iter().all(|v| v.is_finite() && *v != 0.0), "non-trivial {a:?}"); assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "iq3_xxs");
            let x = blocks(&mut r, nb, 210, 208);
            unsafe { q6k_multi_avx2::<4>(nb, x.as_ptr(), &yp, &mut a); q6k_multi_s::<4>(nb, x.as_ptr(), &yp, &mut b); }
            assert!(a.iter().all(|v| v.is_finite() && *v != 0.0), "non-trivial {a:?}"); assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "q6_K");
            let x = blocks(&mut r, nb, 82, 0);
            unsafe { iq2s_multi_avx2::<4>(nb, x.as_ptr(), &yp, &mut a, &super::super::iqtables::IQ2S_GRID); iq2s_multi_s::<4>(nb, x.as_ptr(), &yp, &mut b, &super::super::iqtables::IQ2S_GRID); }
            assert!(a.iter().all(|v| v.is_finite() && *v != 0.0), "non-trivial {a:?}"); assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "iq2_s");
            let x = blocks(&mut r, nb, IQ3SB, 0);
            unsafe { iq3s_multi_avx2::<4>(nb, x.as_ptr(), &yp, &mut a, &super::super::iqtables::IQ3S_GRID); }
            for c in 0..4 { assert_eq!(a[c].to_bits(), iq3s_scalar(nb, x.as_ptr(), yp[c], &super::super::iqtables::IQ3S_GRID).to_bits(), "iq3_s"); }
            let n0 = 32 * 8 * nb; let xf: Vec<f32> = (0..n0).map(|_| r.b() as f32 - 128.0).collect();
            let xq = q80(&xf); let yq: Vec<Vec<u8>> = (0..4).map(|_| { let v: Vec<f32> = (0..n0).map(|_| (r.b() as f32 - 128.0) * 0.37).collect(); q80(&v) }).collect();
            let yp8: [*const u8; 4] = std::array::from_fn(|c| yq[c].as_ptr());
            unsafe { q80_multi_v_avx2::<4>(n0 / 32, xq.as_ptr(), &yp8, &mut a); q80_multi_v_s::<4>(n0 / 32, xq.as_ptr(), &yp8, &mut b); }
            assert!(a.iter().all(|v| v.is_finite() && *v != 0.0), "non-trivial {a:?}"); assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "q8_0 mainline order");
            // E1-A1: two-row kernel (AVX2 and SSE2 mirror) == single-row q80_multi_v on each row, NC = 1..4
            let xq1 = q80(&(0..n0).map(|_| r.b() as f32 - 128.0).collect::<Vec<f32>>()); let dsv: Vec<Vec<f32>> = yq.iter().map(|y| q80_scales(y)).collect();
            let ds: [&[f32]; 4] = std::array::from_fn(|c| dsv[c].as_slice());
            let (mut r0, mut r1) = ([0f32; 4], [0f32; 4]);
            unsafe { q80_multi_v_avx2::<4>(n0 / 32, xq.as_ptr(), &yp8, &mut r0); q80_multi_v_avx2::<4>(n0 / 32, xq1.as_ptr(), &yp8, &mut r1); }
            for avx in [true, false] { let (mut p0, mut p1) = ([0f32; 4], [0f32; 4]);
                unsafe { if avx { q80_multi_v2_avx2::<4>(n0 / 32, xq.as_ptr(), xq1.as_ptr(), &yp8, &ds, &mut p0, &mut p1) } else { q80_multi_v2_s::<4>(n0 / 32, xq.as_ptr(), xq1.as_ptr(), &yp8, &ds, &mut p0, &mut p1) } }
                assert_eq!(p0.map(f32::to_bits), r0.map(f32::to_bits), "q8_0 two-row row 0 avx={avx}"); assert_eq!(p1.map(f32::to_bits), r1.map(f32::to_bits), "q8_0 two-row row 1 avx={avx}");
                let (mut s0, mut s1) = ([0f32; 1], [0f32; 1]);
                unsafe { if avx { q80_multi_v2_avx2::<1>(n0 / 32, xq.as_ptr(), xq1.as_ptr(), &[yp8[2]], &[ds[2]], &mut s0, &mut s1) } else { q80_multi_v2_s::<1>(n0 / 32, xq.as_ptr(), xq1.as_ptr(), &[yp8[2]], &[ds[2]], &mut s0, &mut s1) } }
                assert_eq!((s0[0].to_bits(), s1[0].to_bits()), (r0[2].to_bits(), r1[2].to_bits()), "q8_0 two-row NC=1 avx={avx}"); }
            unsafe { q80_multi_avx2::<4>(n0 / 32, xq.as_ptr(), &yp8, &mut a); }
            for c in 0..4 { assert_eq!(a[c].to_bits(), q80_scalar(n0 / 32, xq.as_ptr(), yp8[c]).to_bits(), "q8_0 reference order"); }
        }
    }
    #[test]
    fn f16_bits_matches_f16c() {
        if !is_x86_feature_detected!("f16c") { return; }
        let mut r = R(7);
        for i in 0..200_000u32 {
            let x = if i < 100_000 { f32::from_bits((r.b() as u32) << 24 | (r.b() as u32) << 16 | (r.b() as u32) << 8 | r.b() as u32) } else { f32::from_bits(0x3300_0000 + i * 4099) };
            let h = unsafe { use std::arch::x86_64::*; _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 };
            assert_eq!(f16_bits(x), h, "{x:e} {:08x}", x.to_bits());
        }
    }
}
