//! Q4: exact greedy token from the tied F16 LM head of BitNet b1.58 2B4T, using a
//! certified int8 screen instead of reading every F16 row (ledger q4_audit.md §6).
//! Usage: cargo run --release --example head -- <ggml-model-i2_s.gguf> <states.f32> <threads> [ggml argmax file]
//! states.f32: n × 2560 little-endian f32 hidden states taken before the head.
//!
//! Certificate: with ê = s·q (per-row int8) and h16 = f16(h), ĥ = t·k (int16, |k| ≤ 2047):
//!   |⟨e,h16⟩ − s·t·⟨q,k⟩| ≤ ‖e−ê‖·‖h16‖ + s·‖q‖·‖h16−ĥ‖ (Cauchy–Schwarz twice), plus a float margin.
//! ⟨q,k⟩ is computed exactly in i32. Rows whose upper bound is below the best lower bound cannot be the
//! argmax; the remaining candidates are evaluated exactly (f64 of f16 values).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

const D: usize = 2560;
const KMAX: f64 = 2047.0;

fn f16_to_f64(h: u16) -> f64 {
    let s = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f64;
    match e {
        0 => s * m * 2f64.powi(-24),
        31 => panic!("inf/nan in weights"),
        _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

/// f32 → f16 with round to nearest even (what F16C `vcvtps2ph` with mode 0 does); finite inputs only.
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 255) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let (mant, shift) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        (m | 0x80_0000, (14 - e) as u32)
    } else {
        (m, 13)
    };
    let mut r = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rem > half || (rem == half && r & 1 == 1) {
        r += 1;
    }
    // A carry out of the mantissa correctly bumps the exponent.
    sign | if e <= 0 { r as u16 } else { (((e as u32) << 10) + r) as u16 }
}

/// Offset of token_embd.weight (absolute) from a GGUF v3 header.
fn embd_offset(f: &mut File) -> u64 {
    fn rd<const N: usize>(f: &mut File) -> [u8; N] {
        let mut b = [0; N];
        f.read_exact(&mut b).unwrap();
        b
    }
    fn u32_(f: &mut File) -> u32 {
        u32::from_le_bytes(rd(f))
    }
    fn u64_(f: &mut File) -> u64 {
        u64::from_le_bytes(rd(f))
    }
    fn string(f: &mut File) -> Vec<u8> {
        let n = u64_(f) as usize;
        let mut b = vec![0; n];
        f.read_exact(&mut b).unwrap();
        b
    }
    fn skip(f: &mut File, t: u32) {
        match t {
            8 => drop(string(f)),
            9 => {
                let et = u32_(f);
                for _ in 0..u64_(f) {
                    skip(f, et);
                }
            }
            0 | 1 | 7 => drop(rd::<1>(f)),
            2 | 3 => drop(rd::<2>(f)),
            4..=6 => drop(rd::<4>(f)),
            10..=12 => drop(rd::<8>(f)),
            _ => panic!("unknown GGUF type {t}"),
        }
    }
    assert_eq!(&rd::<4>(f), b"GGUF");
    assert_eq!(u32_(f), 3);
    let (nt, nkv) = (u64_(f), u64_(f));
    for _ in 0..nkv {
        string(f);
        let t = u32_(f);
        skip(f, t);
    }
    let mut found = None;
    for _ in 0..nt {
        let name = string(f);
        let nd = u32_(f);
        let dims: Vec<u64> = (0..nd).map(|_| u64_(f)).collect();
        let ty = u32_(f);
        let off = u64_(f);
        if name == b"token_embd.weight" {
            assert_eq!((dims.as_slice(), ty), (&[D as u64, 128256][..], 1), "expected F16 2560 x 128256");
            found = Some(off);
        }
    }
    let base = f.stream_position().unwrap().div_ceil(32) * 32;
    base + found.expect("token_embd.weight")
}

struct Screen {
    q: Vec<i8>,
    scale: Vec<f64>,
    err: Vec<f64>,
    qnorm: Vec<f64>,
}

fn build(e: &[u16], threads: usize) -> Screen {
    let rows = e.len() / D;
    let mut q = vec![0i8; e.len()];
    let mut scale = vec![0.0; rows];
    let mut err = vec![0.0; rows];
    let mut qnorm = vec![0.0; rows];
    let per = rows.div_ceil(threads);
    std::thread::scope(|sc| {
        let parts = q.chunks_mut(per * D).zip(scale.chunks_mut(per)).zip(err.chunks_mut(per)).zip(qnorm.chunks_mut(per));
        for (i, (((q, s), er), qn)) in parts.enumerate() {
            let e = &e[i * per * D..];
            sc.spawn(move || {
                for r in 0..s.len() {
                    let row: Vec<f64> = e[r * D..(r + 1) * D].iter().map(|&h| table()[h as usize]).collect();
                    let m = row.iter().fold(0.0f64, |a, x| a.max(x.abs()));
                    let sv = if m == 0.0 { 1.0 } else { m / 127.0 };
                    let (mut e2, mut q2) = (0.0, 0.0);
                    for (j, &x) in row.iter().enumerate() {
                        let k = (x / sv).round().clamp(-127.0, 127.0);
                        q[r * D + j] = k as i8;
                        e2 += (x - sv * k) * (x - sv * k);
                        q2 += k * k;
                    }
                    // Upward slack for the f64 rounding of these sums.
                    s[r] = sv;
                    er[r] = e2.sqrt() * (1.0 + 1e-12) + 1e-300;
                    qn[r] = q2.sqrt() * (1.0 + 1e-12);
                }
            });
        }
    });
    Screen { q, scale, err, qnorm }
}

/// Exact ⟨q_row, k⟩ for 2560 int8 × int16 values with SSE2 `pmaddwd` (|result| < 2^31 since 2560·127·2047 < 2^31).
#[cfg(target_arch = "x86_64")]
fn dot_i8_i16(q: &[i8], k: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    // SSE2 is part of x86_64, so these intrinsics are always available.
    unsafe {
        let mut acc = _mm_setzero_si128();
        for j in (0..D).step_by(16) {
            let b = _mm_loadu_si128(q.as_ptr().add(j) as *const __m128i);
            let lo = _mm_srai_epi16(_mm_unpacklo_epi8(b, b), 8);
            let hi = _mm_srai_epi16(_mm_unpackhi_epi8(b, b), 8);
            let k0 = _mm_loadu_si128(k.as_ptr().add(j) as *const __m128i);
            let k1 = _mm_loadu_si128(k.as_ptr().add(j + 8) as *const __m128i);
            acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(lo, k0), _mm_madd_epi16(hi, k1)));
        }
        let mut out = [0i32; 4];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, acc);
        out.iter().sum()
    }
}

/// All 65536 f16 values as f64 (finite ones; inf/nan never occur in the checked weights).
fn table() -> &'static [f64] {
    static T: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(|h| if (h >> 10) & 31 == 31 { f64::NAN } else { f16_to_f64(h) }).collect())
}

/// Same integer as [`dot_i8_i16`], 32 values per step with AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i16_avx2(q: &[i8], k: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    for j in (0..D).step_by(32) {
        let lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(q.as_ptr().add(j) as *const __m128i));
        let hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(q.as_ptr().add(j + 16) as *const __m128i));
        let k0 = _mm256_loadu_si256(k.as_ptr().add(j) as *const __m256i);
        let k1 = _mm256_loadu_si256(k.as_ptr().add(j + 16) as *const __m256i);
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(lo, k0), _mm256_madd_epi16(hi, k1)));
    }
    let mut out = [0i32; 8];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
    out.iter().sum()
}

fn exact(e: &[u16], v: usize, h: &[f64]) -> f64 {
    let t = table();
    e[v * D..(v + 1) * D].iter().zip(h).map(|(&x, y)| t[x as usize] * y).sum()
}

/// Exact greedy token: (argmax, number of candidates evaluated exactly).
fn argmax(e: &[u16], sc: &Screen, h32: &[f32], threads: usize, approx: &mut [f64], bound: &mut [f64], ph: &mut [f64; 3]) -> (usize, usize) {
    let t0 = Instant::now();
    let h: Vec<f64> = h32.iter().map(|&x| f16_to_f64(f32_to_f16(x))).collect();
    let hn = h.iter().map(|x| x * x).sum::<f64>().sqrt() * (1.0 + 1e-12);
    let m = h.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let t = if m == 0.0 { 1.0 } else { m / KMAX };
    let k: Vec<i16> = h.iter().map(|x| (x / t).round() as i16).collect();
    let delta = h.iter().zip(&k).map(|(x, &kk)| (x - t * kk as f64).powi(2)).sum::<f64>().sqrt() * (1.0 + 1e-12);
    let rows = sc.scale.len();
    let per = rows.div_ceil(threads);
    let avx2 = std::env::var_os("HEAD_SSE2").is_none() && is_x86_feature_detected!("avx2");
    std::thread::scope(|s| {
        for (i, (a, b)) in approx.chunks_mut(per).zip(bound.chunks_mut(per)).enumerate() {
            let k = &k;
            s.spawn(move || {
                for r in 0..a.len() {
                    let v = i * per + r;
                    let row = &sc.q[v * D..(v + 1) * D];
                    // SAFETY: the AVX2 path runs only when the CPU reports AVX2.
                    let dot = if avx2 { unsafe { dot_i8_i16_avx2(row, k) } } else { dot_i8_i16(row, k) };
                    let x = sc.scale[v] * t * dot as f64;
                    a[r] = x;
                    b[r] = sc.err[v] * hn + sc.scale[v] * sc.qnorm[v] * delta + 1e-9 * x.abs() + 1e-12;
                }
            });
        }
    });
    let t1 = Instant::now();
    let best_lo = approx.iter().zip(bound.iter()).map(|(a, b)| a - b).fold(f64::NEG_INFINITY, f64::max);
    let cands: Vec<usize> = (0..rows).filter(|&v| approx[v] + bound[v] >= best_lo).collect();
    let t2 = Instant::now();
    let mut best = (f64::NEG_INFINITY, 0);
    for &v in &cands {
        let x = exact(e, v, &h);
        if x > best.0 {
            best = (x, v);
        }
    }
    let t3 = Instant::now();
    ph[0] += (t1 - t0).as_secs_f64();
    ph[1] += (t2 - t1).as_secs_f64();
    ph[2] += (t3 - t2).as_secs_f64();
    (best.1, cands.len())
}

fn quartiles(mut t: Vec<f64>) -> (f64, f64, f64) {
    t.sort_by(f64::total_cmp);
    let n = t.len();
    (t[n / 4], t[n / 2], t[3 * n / 4])
}

/// Screen as bytes: q (i8), then scale, err, qnorm (f64, little endian).
fn encode(sc: &Screen) -> Vec<u8> {
    let mut b: Vec<u8> = sc.q.iter().map(|&v| v as u8).collect();
    for v in [&sc.scale, &sc.err, &sc.qnorm] {
        b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    b
}

fn decode(b: &[u8], rows: usize) -> Screen {
    let n = rows * D;
    let f = |i: usize| -> Vec<f64> {
        b[n + i * rows * 8..n + (i + 1) * rows * 8].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    };
    Screen { q: b[..n].iter().map(|&v| v as i8).collect(), scale: f(0), err: f(1), qnorm: f(2) }
}

/// Persistence in RustedDuck (CrocMonster knowledge store) versus rebuilding: store once under the digest of the
/// head, then time opening the store, reconstructing (every segment digest checked) and decoding.
fn persist(e: &[u16], sc: &Screen, dir: &std::path::Path, t_build: f64) {
    use crocmonster::knowledge::Knowledge;
    let t = Instant::now();
    let mut h = blake3::Hasher::new();
    for c in e.chunks(1 << 16) {
        h.update(&c.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
    let name = format!("q4/head-screen-v1/{}", h.finalize().to_hex());
    let t_key = t.elapsed().as_secs_f64();
    let rows = sc.scale.len();
    let mut k = Knowledge::open(dir).unwrap();
    if crocmonster::symbol::reconstruct(k.store().unwrap(), k.head().unwrap(), &name).is_none() {
        let bytes = encode(sc);
        let t = Instant::now();
        let r = k.import(std::iter::once(Ok((name.clone(), std::io::Cursor::new(bytes)))), &[], "q4 head screen").unwrap();
        println!("persist: stored {} segments, {:.1} MB in {:.2} s", r.segments, r.bytes as f64 / 1e6, t.elapsed().as_secs_f64());
    }
    drop(k);
    for _ in 0..3 {
        let t = Instant::now();
        let k = Knowledge::open(dir).unwrap();
        let t_open = t.elapsed().as_secs_f64();
        let b = crocmonster::symbol::reconstruct(k.store().unwrap(), k.head().unwrap(), &name).expect("stored screen");
        let t_rec = t.elapsed().as_secs_f64() - t_open;
        let s2 = decode(&b, rows);
        let t_all = t.elapsed().as_secs_f64();
        let same = s2.q == sc.q && [(&s2.scale, &sc.scale), (&s2.err, &sc.err), (&s2.qnorm, &sc.qnorm)]
            .iter().all(|(x, y)| x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits()));
        println!("persist: load {:.2} s (open {:.2}, reconstruct+verify {:.2}, decode {:.2}) + key digest {:.2} s vs rebuild {:.2} s; bit-identical {same}",
            t_all, t_open, t_rec, t_all - t_rec - t_open, t_key, t_build);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = a[2].parse().unwrap();
    let mut f = File::open(&a[0]).unwrap();
    let off = embd_offset(&mut f);
    let rows = 128256;
    let mut bytes = vec![0u8; rows * D * 2];
    f.seek(SeekFrom::Start(off)).unwrap();
    f.read_exact(&mut bytes).unwrap();
    let e: Vec<u16> = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    drop(bytes);
    let raw = std::fs::read(&a[1]).unwrap();
    let hs: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let n = hs.len() / D;

    let t0 = Instant::now();
    let sc = build(&e, threads);
    let t_build = t0.elapsed().as_secs_f64();
    println!("screen built: {rows} rows, {:.1} MB int8 + {:.1} MB f64 metadata, {:.2} s with {threads} threads",
        sc.q.len() as f64 / 1e6, (rows * 3 * 8) as f64 / 1e6, t_build);

    if let Some(dir) = std::env::var_os("HEAD_PERSIST") {
        persist(&e, &sc, std::path::Path::new(&dir), t_build);
    }

    let ggml: Vec<usize> = a.get(3).map_or(vec![], |p| {
        std::fs::read_to_string(p).unwrap().lines().filter(|l| l.starts_with("state ")).map(|l| l.split_whitespace().nth(3).unwrap().parse().unwrap()).collect()
    });
    let (mut approx, mut bound) = (vec![0.0; rows], vec![0.0; rows]);
    let (mut times, mut cands) = (vec![], vec![]);
    let mut same = 0;
    let mut tokens = vec![];
    let mut ph = [0.0; 3];
    for s in 0..n {
        let t = Instant::now();
        let (v, c) = argmax(&e, &sc, &hs[s * D..(s + 1) * D], threads, &mut approx, &mut bound, &mut ph);
        times.push(t.elapsed().as_secs_f64());
        cands.push(c as f64);
        tokens.push(v);
        same += (ggml.get(s) == Some(&v)) as usize;
    }
    let (q1, med, q3) = quartiles(times);
    let (_, cmed, _) = quartiles(cands.clone());
    let cmax = cands.iter().fold(0.0f64, |a, &b| a.max(b));
    println!("screened head: {threads} threads, median {:.3} ms (q1 {:.3}, q3 {:.3}) over {n} states; candidates median {cmed} max {cmax}",
        med * 1e3, q1 * 1e3, q3 * 1e3);
    println!("phases, mean ms per state: screen {:.3}, filter {:.3}, exact refine {:.3}",
        ph[0] / n as f64 * 1e3, ph[1] / n as f64 * 1e3, ph[2] / n as f64 * 1e3);
    if !ggml.is_empty() {
        println!("argmax equal to ggml_vec_dot_f16 full head: {same}/{}", ggml.len().min(n));
    }
    if std::env::var_os("HEAD_SKIP_FULL").is_some() {
        return;
    }
    // Independent check of the certificate: full exact head (all rows, f64) on every state.
    let t = Instant::now();
    let mut full_same = 0;
    let per = rows.div_ceil(threads);
    for s in 0..n {
        let h: Vec<f64> = hs[s * D..(s + 1) * D].iter().map(|&x| f16_to_f64(f32_to_f16(x))).collect();
        let best = std::thread::scope(|sc2| {
            let hs: Vec<_> = (0..threads).map(|i| {
                let (e, h) = (&e, &h);
                sc2.spawn(move || (i * per..((i + 1) * per).min(rows)).map(|v| (exact(e, v, h), v)).fold((f64::NEG_INFINITY, 0), |a, b| if b.0 > a.0 { b } else { a }))
            }).collect();
            hs.into_iter().map(|j| j.join().unwrap()).fold((f64::NEG_INFINITY, 0), |a, b| if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) { b } else { a })
        });
        full_same += (best.1 == tokens[s]) as usize;
    }
    println!("argmax equal to full exact f64 head: {full_same}/{n} ({:.1} s)", t.elapsed().as_secs_f64());
}
