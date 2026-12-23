//! Q4: exact ternary GEMM for prefill on I2_S weights (BitNet b1.58), bit-exact against bitnet.cpp's tinyBLAS I2_S.
//!
//! I2_S: weight w in {-1,0,1} stored as w+1 in 2 bits; per 128-weight block 32 bytes, field j (bits 6-2j) of byte i is
//! weight 32j+i. Activations: per-token int8 y with scale `as` and sum `Σy`. Output: (Σ(w+1)y - Σy) · (ws / as).
//!
//! "dw" kernel (deferred widening): vpmaddubsw results go into int16 accumulators that are widened to int32 every
//! FLUSH = 16 blocks. Each maddubs lane is (w+1)y + (w+1)y' with w+1 <= 2 and y in [-128,127], so |lane| <= 512 and
//! 64 of them stay in [-32768, 32512]: exact for every int8 input. Weights are unpacked with 1 shift + vpshufb.
//!
//! Modes:
//!   prep <states.f32> <rows> <k> <n> <out>        quantize real hidden states to int8 (rows tiled to length k)
//!   extreme <k> <n> <m> <out>                     all y = -128 and all w+1 = 2 (positive control for overflow)
//!   run <weights> <offset> <m> <k> <in> <n> <threads> <reps> <ref.f32> [RMxRN]   time dw, compare bitwise to ref
//!   ceiling <threads>                             sustained vpmaddubsw rate (register-only, inline asm)
use std::arch::x86_64::*;
use std::time::Instant;

fn args() -> Vec<String> {
    std::env::args().collect()
}

fn read(path: &str, off: u64, len: usize) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).expect(path);
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut v = vec![0u8; len];
    f.read_exact(&mut v).expect("short read");
    v
}

/// Per-token absmax int8 quantization (bitnet.cpp formula: scale 127/max(|x|, 1e-5), round, clip).
fn quantize(x: &[f32]) -> (Vec<i8>, f32, i32) {
    let max = x.iter().fold(1e-5f32, |m, v| m.max(v.abs()));
    let s = 127.0 / max;
    let q: Vec<i8> = x.iter().map(|v| (v * s).round().clamp(-128.0, 127.0) as i8).collect();
    let sum = q.iter().map(|&v| v as i32).sum();
    (q, s, sum)
}

fn write_inputs(out: &str, q: &[i8], sc: &[f32], su: &[i32]) {
    std::fs::write(format!("{out}.i8"), q.iter().map(|&v| v as u8).collect::<Vec<_>>()).unwrap();
    std::fs::write(format!("{out}.scales"), sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    std::fs::write(format!("{out}.sums"), su.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}

/// Copy into a buffer whose data starts on a 64-byte boundary (unaligned 32-byte loads that split cache lines cost
/// ≈ 26 % on this host, ledger §12). Returns the buffer and the offset of the data.
fn align64(src: &[u8]) -> (Vec<u8>, usize) {
    let mut v = vec![0u8; src.len() + 64];
    let off = v.as_ptr().align_offset(64);
    v[off..off + src.len()].copy_from_slice(src);
    (v, off)
}

/// Scalar reference: exact Σ (w+1)·y over one row and one token.
fn dot_ref(a: &[u8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for bl in 0..b.len() / 128 {
        for j in 0..4 {
            for i in 0..32 {
                let w1 = (a[bl * 32 + i] >> (6 - 2 * j)) & 3;
                s += w1 as i32 * b[bl * 128 + 32 * j + i] as i32;
            }
        }
    }
    s
}

struct Mat<'a> {
    a: &'a [u8],
    b: &'a [i8],
    m: usize,
    k: usize,
    n: usize,
    ws: f32,
    sc: &'a [f32],
    su: &'a [i32],
    flush: usize,
    tok: bool,
}

impl Mat<'_> {
    fn finish(&self, dot: i32, c: usize) -> f32 {
        (dot as f32 - self.su[c] as f32) * (self.ws / self.sc[c])
    }
}

#[target_feature(enable = "avx2")]
unsafe fn hsum(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01)))
}

/// One RM x RN tile (rows ii.., tokens jj..); writes out[token * m + row].
#[target_feature(enable = "avx2")]
unsafe fn tile<const RM: usize, const RN: usize>(x: &Mat, ii: usize, jj: usize, out: *mut f32) {
    let nb = x.k / 128;
    let rb = x.k / 4;
    let m0f = _mm256_set1_epi8(0x0f);
    let one = _mm256_set1_epi16(1);
    // nibble -> bits 0-1, nibble -> bits 2-3 (both lanes)
    let t_lo = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
    let t_hi = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let mut acc = [[_mm256_setzero_si256(); RN]; RM];
    let mut wide = [[_mm256_setzero_si256(); RN]; RM];
    let ap = x.a.as_ptr();
    let bp = x.b.as_ptr();
    let mut left = x.flush;
    for bl in 0..nb {
        let mut hi = [_mm256_setzero_si256(); RM];
        for r in 0..RM {
            let p = _mm256_loadu_si256(ap.add((ii + r) * rb + bl * 32) as *const __m256i);
            hi[r] = _mm256_and_si256(_mm256_srli_epi16(p, 4), m0f);
        }
        for j in 0..4 {
            let mut b = [_mm256_setzero_si256(); RN];
            for c in 0..RN {
                b[c] = _mm256_loadu_si256(bp.add((jj + c) * x.k + bl * 128 + 32 * j) as *const __m256i);
            }
            for r in 0..RM {
                let src = if j < 2 {
                    hi[r]
                } else {
                    _mm256_and_si256(_mm256_loadu_si256(ap.add((ii + r) * rb + bl * 32) as *const __m256i), m0f)
                };
                let w = _mm256_shuffle_epi8(if j % 2 == 0 { t_hi } else { t_lo }, src);
                for c in 0..RN {
                    acc[r][c] = _mm256_add_epi16(acc[r][c], _mm256_maddubs_epi16(w, b[c]));
                }
            }
        }
        left -= 1;
        if left == 0 || bl + 1 == nb {
            left = x.flush;
            for r in 0..RM {
                for c in 0..RN {
                    wide[r][c] = _mm256_add_epi32(wide[r][c], _mm256_madd_epi16(acc[r][c], one));
                    acc[r][c] = _mm256_setzero_si256();
                }
            }
        }
    }
    for r in 0..RM {
        for c in 0..RN {
            *out.add((jj + c) * x.m + ii + r) = x.finish(hsum(wide[r][c]), jj + c);
        }
    }
}

/// The 2 x 4 tile as handwritten assembly: 8 int16 accumulators in ymm0-7, tables ymm8/9, nibble mask ymm10,
/// low/high nibbles ymm11/12, weights ymm13, products ymm14/15; B is read as memory operands of vpmaddubsw.
#[target_feature(enable = "avx2")]
unsafe fn tile_asm(x: &Mat, ii: usize, jj: usize, out: *mut f32) {
    let nb = x.k / 128;
    let rb = x.k / 4;
    let t_lo = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
    let t_hi = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let m0f = _mm256_set1_epi8(0x0f);
    let one = _mm256_set1_epi16(1);
    let mut wide = [_mm256_setzero_si256(); 8];
    let mut bl = 0;
    while bl < nb {
        let cnt = x.flush.min(nb - bl);
        let (acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7): (__m256i, __m256i, __m256i, __m256i, __m256i, __m256i, __m256i, __m256i);
        std::arch::asm!(
                    "vpxor ymm0, ymm0, ymm0", "vpxor ymm1, ymm1, ymm1", "vpxor ymm2, ymm2, ymm2", "vpxor ymm3, ymm3, ymm3",
                    "vpxor ymm4, ymm4, ymm4", "vpxor ymm5, ymm5, ymm5", "vpxor ymm6, ymm6, ymm6", "vpxor ymm7, ymm7, ymm7",
                    "2:",
                    "vmovdqu ymm11, ymmword ptr [{a}]",
                    "vpsrlw ymm12, ymm11, 4",
                    "vpand ymm12, ymm12, ymm10",
                    "vpand ymm11, ymm11, ymm10",
                    "vpshufb ymm13, ymm9, ymm12",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 0]",
                    "vpaddw ymm0, ymm0, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 0]",
                    "vpaddw ymm1, ymm1, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 0]",
                    "vpaddw ymm2, ymm2, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 0]",
                    "vpaddw ymm3, ymm3, ymm15",
                    "vpshufb ymm13, ymm8, ymm12",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 32]",
                    "vpaddw ymm0, ymm0, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 32]",
                    "vpaddw ymm1, ymm1, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 32]",
                    "vpaddw ymm2, ymm2, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 32]",
                    "vpaddw ymm3, ymm3, ymm15",
                    "vpshufb ymm13, ymm9, ymm11",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 64]",
                    "vpaddw ymm0, ymm0, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 64]",
                    "vpaddw ymm1, ymm1, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 64]",
                    "vpaddw ymm2, ymm2, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 64]",
                    "vpaddw ymm3, ymm3, ymm15",
                    "vpshufb ymm13, ymm8, ymm11",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 96]",
                    "vpaddw ymm0, ymm0, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 96]",
                    "vpaddw ymm1, ymm1, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 96]",
                    "vpaddw ymm2, ymm2, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 96]",
                    "vpaddw ymm3, ymm3, ymm15",
                    "vmovdqu ymm11, ymmword ptr [{a2}]",
                    "vpsrlw ymm12, ymm11, 4",
                    "vpand ymm12, ymm12, ymm10",
                    "vpand ymm11, ymm11, ymm10",
                    "vpshufb ymm13, ymm9, ymm12",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 0]",
                    "vpaddw ymm4, ymm4, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 0]",
                    "vpaddw ymm5, ymm5, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 0]",
                    "vpaddw ymm6, ymm6, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 0]",
                    "vpaddw ymm7, ymm7, ymm15",
                    "vpshufb ymm13, ymm8, ymm12",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 32]",
                    "vpaddw ymm4, ymm4, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 32]",
                    "vpaddw ymm5, ymm5, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 32]",
                    "vpaddw ymm6, ymm6, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 32]",
                    "vpaddw ymm7, ymm7, ymm15",
                    "vpshufb ymm13, ymm9, ymm11",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 64]",
                    "vpaddw ymm4, ymm4, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 64]",
                    "vpaddw ymm5, ymm5, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 64]",
                    "vpaddw ymm6, ymm6, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 64]",
                    "vpaddw ymm7, ymm7, ymm15",
                    "vpshufb ymm13, ymm8, ymm11",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b0} + 96]",
                    "vpaddw ymm4, ymm4, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b1} + 96]",
                    "vpaddw ymm5, ymm5, ymm15",
                    "vpmaddubsw ymm14, ymm13, ymmword ptr [{b2} + 96]",
                    "vpaddw ymm6, ymm6, ymm14",
                    "vpmaddubsw ymm15, ymm13, ymmword ptr [{b3} + 96]",
                    "vpaddw ymm7, ymm7, ymm15",
                    "add {a}, 32",
                    "add {a2}, 32",
                    "add {b0}, 128",
                    "add {b1}, 128",
                    "add {b2}, 128",
                    "add {b3}, 128",
                    "dec {n}",
                    "jnz 2b",
            a = inout(reg) x.a.as_ptr().add(ii * rb + bl * 32) => _,
            a2 = inout(reg) x.a.as_ptr().add((ii + 1) * rb + bl * 32) => _,
            b0 = inout(reg) x.b.as_ptr().add(jj * x.k + bl * 128) => _,
            b1 = inout(reg) x.b.as_ptr().add((jj + 1) * x.k + bl * 128) => _,
            b2 = inout(reg) x.b.as_ptr().add((jj + 2) * x.k + bl * 128) => _,
            b3 = inout(reg) x.b.as_ptr().add((jj + 3) * x.k + bl * 128) => _,
            n = inout(reg) cnt => _,
            in("ymm8") t_lo, in("ymm9") t_hi, in("ymm10") m0f,
            out("ymm0") acc0, out("ymm1") acc1, out("ymm2") acc2, out("ymm3") acc3,
            out("ymm4") acc4, out("ymm5") acc5, out("ymm6") acc6, out("ymm7") acc7,
            out("ymm11") _, out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack, readonly),
        );
        for (w, acc) in wide.iter_mut().zip([acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7]) {
            *w = _mm256_add_epi32(*w, _mm256_madd_epi16(acc, one));
        }
        bl += cnt;
    }
    for r in 0..2 {
        for c in 0..4 {
            *out.add((jj + c) * x.m + ii + r) = x.finish(hsum(wide[r * 4 + c]), jj + c);
        }
    }
}

/// Full GEMM on one thread's share of tiles (row-major over tiles, like tinyBLAS); edges use the scalar reference.
unsafe fn gemm<const RM: usize, const RN: usize>(x: &Mat, ith: usize, nth: usize, out: *mut f32, asm: bool) {
    let (yt, xt) = (x.m / RM, x.n / RN);
    let tiles = yt * xt;
    let duty = tiles.div_ceil(nth);
    for job in ith * duty..((ith + 1) * duty).min(tiles) {
        // x.tok: token-major order keeps the RN token rows of B in L1 while all weight rows stream past
        let (ii, jj) = if x.tok { (job % yt * RM, job / yt * RN) } else { (job / xt * RM, job % xt * RN) };
        if asm {
            tile_asm(x, ii, jj, out);
        } else {
            tile::<RM, RN>(x, ii, jj, out);
        }
    }
    // edges: rows >= yt*RM (all tokens) and tokens >= xt*RN (tiled rows), split by thread
    let rb = x.k / 4;
    let edge = |r: usize, c: usize| {
        let d = dot_ref(&x.a[r * rb..(r + 1) * rb], &x.b[c * x.k..(c + 1) * x.k]);
        *out.add(c * x.m + r) = x.finish(d, c);
    };
    for r in (yt * RM..x.m).filter(|r| r % nth == ith) {
        (0..x.n).for_each(|c| edge(r, c));
    }
    for c in (xt * RN..x.n).filter(|c| c % nth == ith) {
        (0..yt * RM).for_each(|r| edge(r, c));
    }
}

struct Out(*mut f32);
unsafe impl Sync for Out {}

fn run_dw(x: &Mat, threads: usize, shape: (usize, usize), out: &mut [f32]) {
    let o = Out(out.as_mut_ptr());
    let o = &o;
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || unsafe {
                match shape {
                    (0, 0) => gemm::<2, 4>(x, t, threads, o.0, true),
                    (1, 8) => gemm::<1, 8>(x, t, threads, o.0, false),
                    (2, 3) => gemm::<2, 3>(x, t, threads, o.0, false),
                    (3, 2) => gemm::<3, 2>(x, t, threads, o.0, false),
                    (2, 4) => gemm::<2, 4>(x, t, threads, o.0, false),
                    (4, 2) => gemm::<4, 2>(x, t, threads, o.0, false),
                    _ => panic!("tile shape not instantiated"),
                }
            });
        }
    });
}

fn ceiling(threads: usize) {
    let iters: u64 = 200_000_000;
    let t = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(move || unsafe {
                std::arch::asm!(
                    "vpxor ymm8, ymm8, ymm8", "vpxor ymm9, ymm9, ymm9",
                    "2:",
                    "vpmaddubsw ymm0, ymm8, ymm9", "vpmaddubsw ymm1, ymm8, ymm9",
                    "vpmaddubsw ymm2, ymm8, ymm9", "vpmaddubsw ymm3, ymm8, ymm9",
                    "vpmaddubsw ymm4, ymm8, ymm9", "vpmaddubsw ymm5, ymm8, ymm9",
                    "vpmaddubsw ymm6, ymm8, ymm9", "vpmaddubsw ymm7, ymm8, ymm9",
                    "dec {n}", "jnz 2b",
                    n = inout(reg) iters / 8 => _,
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _,
                    out("ymm5") _, out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _,
                );
            });
        }
    });
    let dt = t.elapsed().as_secs_f64();
    let ops = iters as f64 * threads as f64 / dt;
    println!("ceiling threads={threads}: {:.2} G vpmaddubsw/s = {:.1} GMAC/s (32 byte-MAC each)", ops / 1e9, ops * 32.0 / 1e9);
}

fn main() {
    let a = args();
    match a[1].as_str() {
        "prep" => {
            let (rows, k, n): (usize, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
            let raw = read(&a[2], 0, rows * 2560 * 4);
            let st: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let (mut q, mut sc, mut su) = (Vec::new(), Vec::new(), Vec::new());
            for t in 0..n {
                // row t, tiled with the following rows when k > 2560
                let x: Vec<f32> = (0..k).map(|i| st[((t + i / 2560) % rows) * 2560 + i % 2560]).collect();
                let (qq, s, u) = quantize(&x);
                q.extend(qq);
                sc.push(s);
                su.push(u);
            }
            write_inputs(&a[6], &q, &sc, &su);
            println!("prep: {n} tokens x {k}");
        }
        "extreme" => {
            let (k, n, m): (usize, usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
            write_inputs(&a[5], &vec![-128i8; n * k], &vec![1.0; n], &vec![-128 * k as i32; n]);
            let mut w = vec![0xAAu8; m * k / 4]; // every field = 2 (w = +1)
            w.extend(1.0f32.to_le_bytes());
            std::fs::write(format!("{}.w", a[5]), w).unwrap();
            println!("extreme: weights {}.w (offset 0), inputs {}", a[5], a[5]);
        }
        "run" => {
            let (off, m, k): (u64, usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
            let (n, threads, reps): (usize, usize, usize) = (a[7].parse().unwrap(), a[8].parse().unwrap(), a[9].parse().unwrap());
            let shape = a.get(11).map_or((0, 0), |s| {
                if s == "asm" {
                    return (0, 0);
                }
                let (r, c) = s.split_once('x').unwrap();
                (r.parse().unwrap(), c.parse().unwrap())
            });
            let flush = std::env::var("GEMM_FLUSH").map_or(16, |v| v.parse().unwrap());
            assert!(is_x86_feature_detected!("avx2"), "dw needs AVX2");
            assert!(k % 128 == 0);
            let (wbuf, wo) = align64(&read(&a[2], off, m * k / 4 + 4));
            let w = &wbuf[wo..wo + m * k / 4 + 4];
            let ws = f32::from_le_bytes(w[m * k / 4..].try_into().unwrap());
            let (bbuf, bo) = align64(&std::fs::read(format!("{}.i8", a[6])).unwrap()[..n * k]);
            let b: &[i8] = unsafe { std::slice::from_raw_parts(bbuf.as_ptr().add(bo) as *const i8, n * k) };
            let f32s = |p: &str| -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            let sc = f32s(&format!("{}.scales", a[6]));
            let su: Vec<i32> = std::fs::read(format!("{}.sums", a[6])).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            let x = Mat { a: &w[..m * k / 4], b: &b[..n * k], m, k, n, ws, sc: &sc, su: &su, flush, tok: std::env::var("GEMM_ORDER").is_ok_and(|v| v == "tok") };
            let mut out = vec![0f32; n * m];
            if std::env::var("GEMM_L1").is_ok() {
                // L1-resident kernel rate: the same 2x4 tile, repeated
                let reps = 200000;
                let t = Instant::now();
                for _ in 0..reps {
                    unsafe { tile_asm(&x, 0, 0, out.as_mut_ptr()) };
                }
                let dt = t.elapsed().as_secs_f64();
                println!("L1 tile 2x4 k={k}: {:.1} GMAC/s", (8 * k * reps) as f64 / dt / 1e9);
            }
            let mut best = f64::MAX;
            for _ in 0..reps {
                let t = Instant::now();
                run_dw(&x, threads, shape, &mut out);
                best = best.min(t.elapsed().as_secs_f64());
            }
            let rf = f32s(&a[10]);
            let diff = out.iter().zip(&rf).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            // independent spot check of the integer sums against the scalar reference
            let rb = k / 4;
            let mut spot = 0;
            for i in 0..64 {
                let (r, c) = ((i * 7919) % m, (i * 104729) % n);
                if x.finish(dot_ref(&w[r * rb..(r + 1) * rb], &b[c * k..(c + 1) * k]), c).to_bits() != out[c * m + r].to_bits() {
                    spot += 1;
                }
            }
            println!(
                "dw {}x{} flush={flush} order={} m={m} k={k} n={n} threads={threads} best {:.3} ms  {:.1} GMAC/s  differing outputs vs ref {diff}/{}  scalar spot mismatches {spot}/64",
                shape.0, shape.1, if x.tok { "tok" } else { "row" }, best * 1e3, (m * k * n) as f64 / best / 1e9, n * m
            );
        }
        "ceiling" => ceiling(a[2].parse().unwrap()),
        _ => panic!("mode: prep | extreme | run | ceiling"),
    }
}
