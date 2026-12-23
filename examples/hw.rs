//! Q2 stage 1 (ledger/q2_audit.md): CPU identification, pointer-chase latency per working-set size, and latency /
//! throughput of single instructions in dependent and independent chains written in assembly, so that the compiler
//! can neither remove nor reorder them. No hardware counters on this host: cycles are inferred from a chain of adds.
use std::arch::asm;
use std::arch::x86_64::__cpuid_count;
use std::hint::black_box;
use std::time::Instant;

/// Median nanoseconds per item over five samples of at least 20 ms.
fn median(items: u64, mut f: impl FnMut()) -> f64 {
    let mut v: Vec<f64> = (0..5).map(|_| {
        let (t, mut calls) = (Instant::now(), 0u64);
        while calls == 0 || t.elapsed().as_millis() < 20 { f(); calls += 1; }
        t.elapsed().as_nanos() as f64 / (calls * items) as f64
    }).collect();
    v.sort_by(f64::total_cmp);
    v[2]
}

fn bit(r: u32, i: u32) -> bool { r >> i & 1 == 1 }

fn identify() {
    let l0 = __cpuid_count(0, 0);
    let vendor: Vec<u8> = [l0.ebx, l0.edx, l0.ecx].iter().flat_map(|r| r.to_le_bytes()).collect();
    let l1 = __cpuid_count(1, 0);
    let l7 = __cpuid_count(7, 0);
    let e1 = __cpuid_count(0x8000_0001, 0);
    let brand: Vec<u8> = (0x8000_0002u32..=0x8000_0004).flat_map(|l| {
        let r = __cpuid_count(l, 0);
        [r.eax, r.ebx, r.ecx, r.edx].into_iter().flat_map(|x| x.to_le_bytes())
    }).collect();
    let family = (l1.eax >> 8 & 15) + if (l1.eax >> 8 & 15) == 15 { l1.eax >> 20 & 255 } else { 0 };
    let model = (l1.eax >> 4 & 15) | (l1.eax >> 16 & 15) << 4;
    println!("cpuid vendor {} brand {:?} family {family} model {model} stepping {} max leaf {}",
        String::from_utf8_lossy(&vendor), String::from_utf8_lossy(&brand).trim_matches(char::from(0)).trim(), l1.eax & 15, l0.eax);
    println!("cpuid raw leaf1 eax {:08x} ecx {:08x} edx {:08x}; leaf7 ebx {:08x} ecx {:08x} edx {:08x}; ext1 ecx {:08x} edx {:08x}",
        l1.eax, l1.ecx, l1.edx, l7.ebx, l7.ecx, l7.edx, e1.ecx, e1.edx);
    let named = [
        ("sse2", bit(l1.edx, 26)), ("sse3", bit(l1.ecx, 0)), ("pclmulqdq", bit(l1.ecx, 1)), ("ssse3", bit(l1.ecx, 9)),
        ("fma", bit(l1.ecx, 12)), ("sse4.1", bit(l1.ecx, 19)), ("sse4.2", bit(l1.ecx, 20)), ("popcnt", bit(l1.ecx, 23)),
        ("aes", bit(l1.ecx, 25)), ("xsave", bit(l1.ecx, 26)), ("osxsave", bit(l1.ecx, 27)), ("avx", bit(l1.ecx, 28)),
        ("bmi1", bit(l7.ebx, 3)), ("avx2", bit(l7.ebx, 5)), ("bmi2", bit(l7.ebx, 8)), ("erms", bit(l7.ebx, 9)),
        ("avx512f", bit(l7.ebx, 16)), ("adx", bit(l7.ebx, 19)), ("sha", bit(l7.ebx, 29)), ("gfni", bit(l7.ecx, 8)),
        ("vaes", bit(l7.ecx, 9)), ("vpclmulqdq", bit(l7.ecx, 10)), ("lzcnt", bit(e1.ecx, 5)),
    ];
    println!("features {}", named.iter().map(|(n, b)| format!("{n}={}", u8::from(*b))).collect::<Vec<_>>().join(" "));
    if bit(l1.ecx, 27) {
        let (lo, hi): (u32, u32);
        unsafe { asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") hi, options(nomem, nostack)) };
        let xcr0 = u64::from(hi) << 32 | u64::from(lo);
        println!("xgetbv xcr0 {xcr0:#x}: x87 {} sse {} avx {} avx512 {}", xcr0 & 1, xcr0 >> 1 & 1, xcr0 >> 2 & 1, u8::from(xcr0 & 0xe0 == 0xe0));
    }
    for sub in 0..8 {
        let r = __cpuid_count(4, sub);
        if r.eax & 31 == 0 { break; }
        let (ways, parts, line, sets) = ((r.ebx >> 22) + 1, (r.ebx >> 12 & 1023) + 1, (r.ebx & 4095) + 1, r.ecx + 1);
        println!("cpuid leaf4 level {} type {} ways {ways} line {line} sets {sets} size {} KiB shared by {} threads",
            r.eax >> 5 & 7, r.eax & 31, ways * parts * line * sets / 1024, (r.eax >> 14 & 4095) + 1);
    }
    for i in 0..8 {
        let dir = format!("/sys/devices/system/cpu/cpu0/cache/index{i}");
        let read = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).map(|s| s.trim().to_string()).unwrap_or_default();
        if read("level").is_empty() { break; }
        println!("sysfs index{i} level {} {} size {} ways {} line {} shared {}", read("level"), read("type"), read("size"),
            read("ways_of_associativity"), read("coherency_line_size"), read("shared_cpu_list"));
    }
    let nodes = std::fs::read_to_string("/sys/devices/system/node/possible").unwrap_or_default();
    println!("numa nodes possible {}", nodes.trim());
}

/// Nanoseconds per add in a dependent chain: one add per core cycle (EXTERN), so its inverse is the core clock.
fn clock() -> f64 {
    let ns = median(8 * 1_000_000, || unsafe {
        let mut x = 0u64;
        asm!("2:", "add {x}, {m}", "add {x}, {m}", "add {x}, {m}", "add {x}, {m}",
            "add {x}, {m}", "add {x}, {m}", "add {x}, {m}", "add {x}, {m}", "dec {n}", "jnz 2b",
            x = inout(reg) x, m = in(reg) 3u64, n = inout(reg) 1_000_000u64 => _, options(nomem, nostack));
        black_box(x);
    });
    ns
}

const ITERS: u64 = 200_000;

macro_rules! gpr {
    ($lat:ident, $tp:ident, $op0:literal, $op1:literal, $op2:literal, $op3:literal, $op4:literal, $op5:literal, $op6:literal, $op7:literal) => {
        /// Dependent: each instruction waits for the previous one.
        fn $lat() -> f64 {
            median(8 * ITERS, || unsafe {
                let mut x = 0x1234_5678_9abc_def0u64;
                asm!("2:", $op0, $op0, $op0, $op0, $op0, $op0, $op0, $op0, "# {m}", "dec {n}", "jnz 2b",
                    x = inout(reg) x, m = in(reg) 0x5555_aaaa_f0f0_0f0fu64, n = inout(reg) ITERS => _, options(nomem, nostack));
                black_box(x);
            })
        }
        /// Eight independent chains.
        fn $tp() -> f64 {
            median(8 * ITERS, || unsafe {
                let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (1u64, 2u64, 3u64, 4u64, 5u64, 6u64, 7u64, 8u64);
                asm!("2:", $op0, $op1, $op2, $op3, $op4, $op5, $op6, $op7, "# {m}", "dec {n}", "jnz 2b",
                    x = inout(reg) a, x1 = inout(reg) b, x2 = inout(reg) c, x3 = inout(reg) d,
                    x4 = inout(reg) e, x5 = inout(reg) f, x6 = inout(reg) g, x7 = inout(reg) h,
                    m = in(reg) 0x5555_aaaa_f0f0_0f0fu64, n = inout(reg) ITERS => _, options(nomem, nostack));
                black_box((a, b, c, d, e, f, g, h));
            })
        }
    };
}
gpr!(popcnt_lat, popcnt_tp, "popcnt {x}, {x}", "popcnt {x1}, {x1}", "popcnt {x2}, {x2}", "popcnt {x3}, {x3}",
    "popcnt {x4}, {x4}", "popcnt {x5}, {x5}", "popcnt {x6}, {x6}", "popcnt {x7}, {x7}");
gpr!(pext_lat, pext_tp, "pext {x}, {x}, {m}", "pext {x1}, {x1}, {m}", "pext {x2}, {x2}, {m}", "pext {x3}, {x3}, {m}",
    "pext {x4}, {x4}, {m}", "pext {x5}, {x5}, {m}", "pext {x6}, {x6}, {m}", "pext {x7}, {x7}, {m}");
gpr!(pdep_lat, pdep_tp, "pdep {x}, {x}, {m}", "pdep {x1}, {x1}, {m}", "pdep {x2}, {x2}, {m}", "pdep {x3}, {x3}, {m}",
    "pdep {x4}, {x4}, {m}", "pdep {x5}, {x5}, {m}", "pdep {x6}, {x6}, {m}", "pdep {x7}, {x7}, {m}");
gpr!(xor_lat, xor_tp, "xor {x}, {m}", "xor {x1}, {m}", "xor {x2}, {m}", "xor {x3}, {m}",
    "xor {x4}, {m}", "xor {x5}, {m}", "xor {x6}, {m}", "xor {x7}, {m}");

macro_rules! simd {
    ($lat:ident, $tp:ident, $feat:literal, $class:ident, $op0:literal, $op1:literal, $op2:literal, $op3:literal, $op4:literal, $op5:literal, $op6:literal, $op7:literal) => {
        #[target_feature(enable = $feat)]
        unsafe fn $lat() -> f64 {
            median(8 * ITERS, || unsafe {
                asm!("2:", $op0, $op0, $op0, $op0, $op0, $op0, $op0, $op0, "# {k}", "dec {n}", "jnz 2b",
                    a = out($class) _, k = out($class) _, n = inout(reg) ITERS => _, options(nomem, nostack));
            })
        }
        #[target_feature(enable = $feat)]
        unsafe fn $tp() -> f64 {
            median(8 * ITERS, || unsafe {
                asm!("2:", $op0, $op1, $op2, $op3, $op4, $op5, $op6, $op7, "# {k}", "dec {n}", "jnz 2b",
                    a = out($class) _, a1 = out($class) _, a2 = out($class) _, a3 = out($class) _,
                    a4 = out($class) _, a5 = out($class) _, a6 = out($class) _, a7 = out($class) _,
                    k = out($class) _, n = inout(reg) ITERS => _, options(nomem, nostack));
            })
        }
    };
}
simd!(pxor_lat, pxor_tp, "sse2", xmm_reg, "pxor {a}, {k}", "pxor {a1}, {k}", "pxor {a2}, {k}", "pxor {a3}, {k}",
    "pxor {a4}, {k}", "pxor {a5}, {k}", "pxor {a6}, {k}", "pxor {a7}, {k}");
simd!(pshufb_lat, pshufb_tp, "ssse3", xmm_reg, "pshufb {a}, {k}", "pshufb {a1}, {k}", "pshufb {a2}, {k}", "pshufb {a3}, {k}",
    "pshufb {a4}, {k}", "pshufb {a5}, {k}", "pshufb {a6}, {k}", "pshufb {a7}, {k}");
simd!(pclmul_lat, pclmul_tp, "pclmulqdq", xmm_reg, "pclmulqdq {a}, {a}, 0", "pclmulqdq {a1}, {a1}, 0", "pclmulqdq {a2}, {a2}, 0",
    "pclmulqdq {a3}, {a3}, 0", "pclmulqdq {a4}, {a4}, 0", "pclmulqdq {a5}, {a5}, 0", "pclmulqdq {a6}, {a6}, 0", "pclmulqdq {a7}, {a7}, 0");
simd!(vpxor_lat, vpxor_tp, "avx2", ymm_reg, "vpxor {a}, {a}, {k}", "vpxor {a1}, {a1}, {k}", "vpxor {a2}, {a2}, {k}", "vpxor {a3}, {a3}, {k}",
    "vpxor {a4}, {a4}, {k}", "vpxor {a5}, {a5}, {k}", "vpxor {a6}, {a6}, {k}", "vpxor {a7}, {a7}, {k}");
simd!(vpxorx_lat, vpxorx_tp, "avx", xmm_reg, "vpxor {a}, {a}, {k}", "vpxor {a1}, {a1}, {k}", "vpxor {a2}, {a2}, {k}", "vpxor {a3}, {a3}, {k}",
    "vpxor {a4}, {a4}, {k}", "vpxor {a5}, {a5}, {k}", "vpxor {a6}, {a6}, {k}", "vpxor {a7}, {a7}, {k}");
simd!(xorps_lat, xorps_tp, "sse2", xmm_reg, "xorps {a}, {k}", "xorps {a1}, {k}", "xorps {a2}, {k}", "xorps {a3}, {k}",
    "xorps {a4}, {k}", "xorps {a5}, {k}", "xorps {a6}, {k}", "xorps {a7}, {k}");
simd!(vpshufb_lat, vpshufb_tp, "avx2", ymm_reg, "vpshufb {a}, {a}, {k}", "vpshufb {a1}, {a1}, {k}", "vpshufb {a2}, {a2}, {k}",
    "vpshufb {a3}, {a3}, {k}", "vpshufb {a4}, {a4}, {k}", "vpshufb {a5}, {a5}, {k}", "vpshufb {a6}, {a6}, {k}", "vpshufb {a7}, {a7}, {k}");

/// PXOR chain after VZEROUPPER: a legacy-SSE instruction may pay for dirty upper YMM halves on newer cores.
#[target_feature(enable = "avx")]
unsafe fn pxor_clean_lat() -> f64 {
    median(8 * ITERS, || unsafe {
        asm!("vzeroupper", "2:", "pxor {a}, {k}", "pxor {a}, {k}", "pxor {a}, {k}", "pxor {a}, {k}",
            "pxor {a}, {k}", "pxor {a}, {k}", "pxor {a}, {k}", "pxor {a}, {k}", "dec {n}", "jnz 2b",
            a = out(xmm_reg) _, k = out(xmm_reg) _, n = inout(reg) ITERS => _, options(nomem, nostack));
    })
}

fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ z >> 31
}

fn anon_huge_kib() -> u64 {
    std::fs::read_to_string("/proc/self/smaps_rollup").ok().and_then(|s| s.lines()
        .find(|l| l.starts_with("AnonHugePages:")).and_then(|l| l.split_whitespace().nth(1)?.parse().ok())).unwrap_or(0)
}

/// Nanoseconds per dependent load: one pointer per 64-byte line, lines in one random cycle (Sattolo).
fn chase(bytes: usize, huge: bool, s: &mut u64) -> (f64, u64) {
    let len = bytes.div_ceil(2 << 20) * (2 << 20);
    let layout = std::alloc::Layout::from_size_align(len, 2 << 20).unwrap();
    let base = unsafe { std::alloc::alloc(layout) } as *mut usize;
    assert!(!base.is_null());
    if huge {
        // madvise(MADV_HUGEPAGE) before the first touch; this host has THP in madvise mode.
        let ret: isize;
        unsafe { asm!("syscall", inlateout("rax") 28isize => ret, in("rdi") base, in("rsi") len, in("rdx") 14usize,
            lateout("rcx") _, lateout("r11") _, options(nostack)) };
        assert_eq!(ret, 0, "madvise");
    }
    let lines = bytes / 64;
    let mut order: Vec<usize> = (0..lines).collect();
    for i in (1..lines).rev() { order.swap(i, (next(s) % i as u64) as usize); }
    let buf = unsafe { std::slice::from_raw_parts_mut(base, len / 8) };
    for i in 0..lines { buf[order[i] * 8] = order[(i + 1) % lines] * 8; }
    let huge_kib = anon_huge_kib();
    let steps = 1u64 << 20;
    let mut p = 0usize;
    let ns = median(steps, || {
        for _ in 0..steps { p = unsafe { *buf.get_unchecked(p) }; }
        black_box(p);
    });
    unsafe { std::alloc::dealloc(base as *mut u8, layout) };
    (ns, huge_kib)
}

/// Bytes per nanosecond: a 16-entry table indexed by the low nibble of each byte, in memory and in a register (PSHUFB).
fn tables() {
    let data: Vec<u8> = (0..16384u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let table: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(37) ^ 0x5a);
    let mut out = vec![0u8; data.len()];
    let memory = median(data.len() as u64, || {
        for (o, b) in out.iter_mut().zip(&data) { *o = table[usize::from(b & 15)]; }
        black_box(&out);
    });
    let want = out.clone();
    #[target_feature(enable = "ssse3")]
    unsafe fn shuffle(data: &[u8], table: &[u8; 16], out: &mut [u8]) {
        use std::arch::x86_64::*;
        let t = _mm_loadu_si128(table.as_ptr() as *const __m128i);
        let mask = _mm_set1_epi8(15);
        for (o, d) in out.chunks_exact_mut(16).zip(data.chunks_exact(16)) {
            let v = _mm_and_si128(_mm_loadu_si128(d.as_ptr() as *const __m128i), mask);
            _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(t, v));
        }
    }
    let register = median(data.len() as u64, || unsafe { shuffle(&data, &table, &mut out); black_box(&out); });
    assert_eq!(out, want, "register table equals memory table");
    println!("nibble table, 16 KiB in L1: memory {:.3} ns/byte, register (PSHUFB) {:.3} ns/byte, ratio {:.1}x",
        memory, register, memory / register);
}

/// D4 remainder: split a resident read of the paged store (budget above the store) into key construction, lookup and
/// the byte sum that RustedDuck's tests/paged_contents.rs adds to every read.
fn paged(dir: &str) {
    use crocmonster::version::*;
    let limits = DurableVersionLimits {
        archive: ArchiveLimits { max_file_bytes: 1 << 50, max_decoded_payload_bytes: 1 << 40, max_records: 1 << 28,
            max_snapshot_entries: 1 << 50, max_snapshot_key_bytes: 1 << 50, ..ArchiveLimits::default() },
        checkpoint_bytes: 16 << 20, resident_bytes: 512 << 20, memory_bytes: 512 << 20, persistent_bytes: 100_000_000_000,
        ..DurableVersionLimits::default()
    };
    let db = DurableVersionStore::open(dir, limits).unwrap();
    let store = db.store().unwrap();
    let at = store.head("main").unwrap();
    let count = store.get_commit(at).unwrap().snapshot().len();
    let key = |i: usize| ObjectKey::new(ObjectKind::Source, format!("croc:seg:{i:016x}"));
    let keys: Vec<_> = (0..count).map(key).collect();
    let reads = 50_000u64;
    let pick = |x: &mut u64| { *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; (*x % count as u64) as usize };
    for round in 0..3 {
        let mut x = 99u64 + round;
        let build = median(reads, || { for _ in 0..reads { black_box(key(pick(&mut x))); } });
        let get = median(reads, || { for _ in 0..reads { black_box(store.get(at, &keys[pick(&mut x)]).unwrap().unwrap().len()); } });
        let sum = median(reads, || {
            let mut s = 0u64;
            for _ in 0..reads { let p = store.get(at, &keys[pick(&mut x)]).unwrap().unwrap(); s = p.iter().fold(s, |s, b| s.wrapping_add(u64::from(*b))); }
            black_box(s);
        });
        let all = median(reads, || {
            let mut s = 0u64;
            for _ in 0..reads { let p = store.get(at, &key(pick(&mut x))).unwrap().unwrap(); s = p.iter().fold(s, |s, b| s.wrapping_add(u64::from(*b))); }
            black_box(s);
        });
        println!("paged resident read ns: key build {build:.0}; get (prebuilt key) {get:.0}; get+sum {sum:.0}; build+get+sum (test path) {all:.0}");
    }
}

/// The quick re-check of a stored profile: clock, one private-level, one shared-level and one DRAM latency, AVX2 XOR.
fn quick(ns_add: f64, s: &mut u64) -> Vec<(&'static str, f64)> {
    let mut q = vec![("clock GHz", 1.0 / ns_add), ("chase 96 KiB 4K ns", chase(96 << 10, false, s).0),
        ("chase 1 MiB 4K ns", chase(1 << 20, false, s).0), ("chase 64 MiB 2M ns", chase(64 << 20, true, s).0)];
    if std::arch::is_x86_feature_detected!("avx2") { q.push(("vpxor ymm tp ns", unsafe { vpxor_tp() })); }
    q
}

fn fastest_clock() -> f64 { clock().min(clock()).min(clock()).min(xor_lat()) }

/// M4RM on contiguous row-major words: `k` tables of 256 entries (groups of 8 columns of A) per pass, each output row
/// read and written once per pass. `w` words per row of X and Y. Measurement prototype for D5, not a library kernel.
#[target_feature(enable = "avx2")]
unsafe fn m4rm_k<const W: usize, const K: usize>(a: &[u64], aw: usize, m: usize, x: &[u64], n: usize, y: &mut [u64], t: &mut [u64]) {
    m4rm_body::<W, K>(a, aw, m, x, n, y, t)
}

/// The same body in the SSE2 baseline build, to separate instruction set from layout.
fn m4rm_sse2<const W: usize, const K: usize>(a: &[u64], aw: usize, m: usize, x: &[u64], n: usize, y: &mut [u64], t: &mut [u64]) {
    m4rm_body::<W, K>(a, aw, m, x, n, y, t)
}

#[inline(always)]
fn m4rm_body<const W: usize, const K: usize>(a: &[u64], aw: usize, m: usize, x: &[u64], n: usize, y: &mut [u64], t: &mut [u64]) {
    y.fill(0);
    let groups = n.div_ceil(8);
    let mut g0 = 0;
    while g0 < groups {
        let k = K.min(groups - g0);
        for j in 0..k {
            let g = g0 + j;
            let tab = &mut t[j * 256 * W..(j + 1) * 256 * W];
            tab[..W].fill(0);
            for e in 1..256usize {
                let low = e & (e - 1);
                let r = g * 8 + e.trailing_zeros() as usize;
                for wd in 0..W {
                    let src = if r < n { x[r * W + wd] } else { 0 };
                    tab[e * W + wd] = tab[low * W + wd] ^ src;
                }
            }
        }
        for i in 0..m {
            let row = &a[i * aw..(i + 1) * aw];
            let mut acc = [0u64; W];
            for j in 0..k {
                let g = g0 + j;
                let e = (row[g * 8 / 64] >> (g * 8 % 64) & 255) as usize;
                let tab = &t[(j * 256 + e) * W..(j * 256 + e + 1) * W];
                for wd in 0..W { acc[wd] ^= tab[wd]; }
            }
            let out = &mut y[i * W..(i + 1) * W];
            for wd in 0..W { out[wd] ^= acc[wd]; }
        }
        g0 += k;
    }
}

/// 64x64 bit-matrix transpose in place (bit c of word r <-> bit r of word c) by masked swaps of off-diagonal blocks,
/// six rounds (technique: Warren, Hacker's Delight §7-3; own code).
fn transpose64(a: &mut [u64; 64]) {
    let (mut j, mut m) = (32usize, 0x0000_0000_ffff_ffffu64);
    while j != 0 {
        let mut k = 0;
        while k < 64 {
            let t = (a[k] >> j ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// Transpose a row-major bit matrix of `rows` x 64·`rw` bits (rows a multiple of 64) block by block.
fn transpose_blocks(inp: &[u64], rows: usize, rw: usize, out: &mut [u64]) {
    let ow = rows / 64;
    let mut a = [0u64; 64];
    for bi in 0..ow { for bj in 0..rw {
        for (t, v) in a.iter_mut().enumerate() { *v = inp[(bi * 64 + t) * rw + bj]; }
        transpose64(&mut a);
        for (t, v) in a.iter().enumerate() { out[(bj * 64 + t) * ow + bi] = *v; }
    } }
}

/// W4: sequential bandwidth, one load per line vs one per page (sequential order), and fetch_add contention.
fn stream() -> Vec<(String, f64)> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let words = (256usize << 20) / 8;
    let buf: Vec<u64> = (0..words as u64).collect();
    let huge = anon_huge_kib();
    let seq = median(words as u64, || { black_box(buf.iter().fold(0u64, |a, &v| a.wrapping_add(v))); });
    let line = median((words / 8) as u64, || { black_box(buf.iter().step_by(8).fold(0u64, |a, &v| a.wrapping_add(v))); });
    let page = median((words / 512) as u64, || { black_box(buf.iter().step_by(512).fold(0u64, |a, &v| a.wrapping_add(v))); });
    let gbs = 8.0 / seq;
    // Q4: aggregate read bandwidth with 1, 2, 4, 8 threads over disjoint slices of the same buffer.
    let par: Vec<(usize, f64)> = [1usize, 2, 4, 8].iter().map(|&th| {
        let best = (0..5).map(|_| {
            let t = Instant::now();
            std::thread::scope(|sc| for c in buf.chunks(words / th) { sc.spawn(move || black_box(c.iter().fold(0u64, |a, &v| a.wrapping_add(v)))); });
            t.elapsed().as_secs_f64()
        }).fold(f64::INFINITY, f64::min);
        (th, (words * 8) as f64 / best / 1e9)
    }).collect();
    println!("stream: parallel read {} (GB/s, best of 5, 256 MiB, unpinned)", par.iter().map(|(t, g)| format!("{t} thr {g:.2}")).collect::<Vec<_>>().join(", "));
    #[repr(align(64))]
    struct Line(AtomicU64);
    const OPS: u64 = 1_000_000;
    let shared = Line(AtomicU64::new(0));
    let own: Vec<Line> = (0..8).map(|_| Line(AtomicU64::new(0))).collect();
    let run = |one: bool| {
        let t = Instant::now();
        std::thread::scope(|sc| for i in 0..8 { let (sh, ow) = (&shared, &own); sc.spawn(move || {
            let a = if one { &sh.0 } else { &ow[i].0 };
            for _ in 0..OPS { a.fetch_add(1, Relaxed); }
        }); });
        t.elapsed().as_nanos() as f64 / OPS as f64
    };
    let (one, sep) = ((0..3).map(|_| run(true)).fold(f64::INFINITY, f64::min), (0..3).map(|_| run(false)).fold(f64::INFINITY, f64::min));
    println!("stream: sequential {gbs:.2} GB/s ({seq:.3} ns per 8 B); one load per 64 B line {line:.2} ns; one per 4 KiB page {page:.2} ns (page/line {:.1}x); AnonHugePages {huge} kB", page / line);
    println!("stream: fetch_add, 8 threads x {OPS}: one shared line {one:.1} ns per op per thread, separate lines {sep:.1} ns ({:.1}x; best of 3, unpinned)", one / sep);
    vec![("sequential read GB/s".into(), gbs), ("load per line sequential ns".into(), line), ("load per page sequential ns".into(), page),
         ("parallel read 8 threads GB/s".into(), par[3].1), ("fetch_add 8 threads shared ns".into(), one), ("fetch_add 8 threads separate ns".into(), sep)]
}

fn kernels(dir: Option<String>) {
    use crocmonster::profile::{host_facts, persist, signature, Label, Profile};
    let sig = signature(&host_facts());
    let mut prof = dir.as_ref().map(|d| persist::load(std::path::Path::new(d), &sig).unwrap().unwrap_or_else(|| Profile::new(sig.clone())));
    use crocmonster::linear::{mul, Matrix};
    use crocmonster::BitVector;
    let mut s = 0x5132_0002u64;
    const W: usize = 16;
    for (id, m, n) in [("u", 3584usize, 3584usize), ("x", 4608, 4608), ("y", 2560, 2560), ("p", 4096, 4096)] {
        let key = format!("choice m4rm {m}x{n}x1024 k");
        // HW_STORED_K overrides the stored choice (positive control of the switch rule).
        let stored = std::env::var("HW_STORED_K").ok().and_then(|v| v.parse().ok()).or_else(|| prof.as_ref().and_then(|p| p.get(&key)).map(|k| k as usize));
        let mut best = (f64::INFINITY, 0usize);
        let mut at_stored = f64::INFINITY;
        let aw = n.div_ceil(64);
        let a: Vec<u64> = (0..m * aw).map(|i| if (i % aw + 1) * 64 > n { next(&mut s) & ((1u64 << (n % 64)) - 1).max(u64::MAX * u64::from(n % 64 == 0)) } else { next(&mut s) }).collect();
        let x: Vec<u64> = (0..n * W).map(|_| next(&mut s)).collect();
        let am = Matrix::new(n, (0..m).map(|i| BitVector::from_words(n, a[i * aw..(i + 1) * aw].to_vec()).unwrap()).collect()).unwrap();
        let xm = Matrix::new(W * 64, (0..n).map(|r| BitVector::from_words(W * 64, x[r * W..(r + 1) * W].to_vec()).unwrap()).collect()).unwrap();
        let want = mul(&am, &xm, 8);
        let steps = (m * n.div_ceil(8)) as u64;
        let base = median(steps, || { black_box(mul(&am, &xm, 8)); });
        let mut y = vec![0u64; m * W];
        let mut t = vec![0u64; 8 * 256 * W];
        let row = |k: usize, y: &mut Vec<u64>, t: &mut Vec<u64>| unsafe { match k {
            1 => m4rm_k::<W, 1>(&a, aw, m, &x, n, y, t), 2 => m4rm_k::<W, 2>(&a, aw, m, &x, n, y, t),
            4 => m4rm_k::<W, 4>(&a, aw, m, &x, n, y, t), _ => m4rm_k::<W, 8>(&a, aw, m, &x, n, y, t) } };
        let mut line = format!("kernels {id} {m}x{n}x1024: linear::mul (row allocations) {base:.2} ns/step");
        for k in [1usize, 2, 4, 8] {
            row(k, &mut y, &mut t);
            for i in 0..m { assert_eq!(&y[i * W..(i + 1) * W], want.rows()[i].words(), "{id} k={k} row {i}"); }
            let ns = median(steps, || { row(k, &mut y, &mut t); black_box(&y); });
            line += &format!("; contiguous k={k} {ns:.2}");
            if ns < best.0 { best = (ns, k); }
            if Some(k) == stored { at_stored = ns; }
        }
        m4rm_sse2::<W, 1>(&a, aw, m, &x, n, &mut y, &mut t);
        for i in 0..m { assert_eq!(&y[i * W..(i + 1) * W], want.rows()[i].words(), "{id} sse2 row {i}"); }
        let ns = median(steps, || { m4rm_sse2::<W, 1>(&a, aw, m, &x, n, &mut y, &mut t); black_box(&y); });
        line += &format!("; contiguous k=1 SSE2 build {ns:.2}");
        m4rm_sse2::<W, 8>(&a, aw, m, &x, n, &mut y, &mut t);
        for i in 0..m { assert_eq!(&y[i * W..(i + 1) * W], want.rows()[i].words(), "{id} sse2 k=8 row {i}"); }
        let ns = median(steps, || { m4rm_sse2::<W, 8>(&a, aw, m, &x, n, &mut y, &mut t); black_box(&y); });
        line += &format!("; contiguous k=8 SSE2 build {ns:.2}");
        // Packing: rows of A and X (per-row BitVectors) into the contiguous buffers, per step of one product.
        let pack = median(steps, || {
            let pa: Vec<u64> = am.rows().iter().flat_map(|r| r.words().iter().copied()).collect();
            let px: Vec<u64> = xm.rows().iter().flat_map(|r| r.words().iter().copied()).collect();
            black_box((pa, px));
        });
        line += &format!("; packing A and X {pack:.2}");
        // Bit-slicing a batch: 1024 vectors of n bits (rows of X transposed) into n rows of 1024 bits, per step.
        let xt = xm.transposed();
        let tr = median(steps, || { black_box(xt.transposed()); });
        line += &format!("; transposing X {tr:.2}");
        let xtf: Vec<u64> = xt.rows().iter().flat_map(|r| r.words().iter().copied()).collect();
        let mut back = vec![0u64; n * W];
        transpose_blocks(&xtf, W * 64, n / 64, &mut back);
        assert_eq!(back, x, "{id} block transpose equals the bitwise one");
        let bt = median(steps, || { transpose_blocks(&xtf, W * 64, n / 64, &mut back); black_box(&back); });
        line += &format!("; block transposing X {bt:.3}");
        println!("{line}");
        // Switch only on a gain above the run-to-run spread (Stage 4/6: 10-18 %); otherwise keep the stored choice.
        const MARGIN: f64 = 0.15;
        if let Some(k) = stored {
            if best.0 >= at_stored * (1.0 - MARGIN) { best = (at_stored, k); println!("kernels {id}: kept stored k={k}"); }
            else { println!("kernels {id}: switched k={k} -> k={} ({:.1} % faster)", best.1, 100.0 * (1.0 - best.0 / at_stored)); }
        }
        if let Some(p) = prof.as_mut() { p.add(&key, best.1 as f64, "k", Label::Measured); p.add(&format!("m4rm {m}x{n}x1024 best ns"), best.0, "ns", Label::Measured); }
    }
    if let (Some(d), Some(p)) = (dir, prof) { persist::save(std::path::Path::new(&d), &p).unwrap(); println!("saved choices under {}", p.signature); }
}

/// Raw Linux system call with up to six arguments (no libc dependency in this crate).
unsafe fn sys(nr: usize, a: [usize; 6]) -> isize {
    let ret: isize;
    asm!("syscall", inlateout("rax") nr as isize => ret, in("rdi") a[0], in("rsi") a[1], in("rdx") a[2],
         in("r10") a[3], in("r8") a[4], in("r9") a[5], lateout("rcx") _, lateout("r11") _, options(nostack));
    ret
}

/// Minor faults of this process so far (/proc/self/stat field 10).
fn minflt() -> u64 {
    let st = std::fs::read_to_string("/proc/self/stat").unwrap();
    st[st.rfind(')').unwrap() + 2..].split(' ').nth(7).unwrap().parse().unwrap()
}

/// Quartiles (p25, p50, p75) of nanoseconds per operation, timed in batches of `batch` operations.
fn quartiles(ops: usize, batch: usize, mut f: impl FnMut(usize)) -> (f64, f64, f64) {
    let mut v: Vec<f64> = (0..ops / batch).map(|b| {
        let t = Instant::now();
        for i in 0..batch { f(b * batch + i); }
        t.elapsed().as_nanos() as f64 / batch as f64
    }).collect();
    v.sort_by(f64::total_cmp);
    let q = |p: usize| v[(v.len() - 1) * p / 4];
    (q(1), q(2), q(3))
}

/// T_reload per 4 KiB at random page offsets, the three cases of H20 kept apart: RAM copy, page cache (pread; and a minor
/// fault on a fresh shared mapping, MADV_RANDOM), device (O_DIRECT). The file is only read.
fn reload(path: &str) -> Vec<(String, f64)> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::os::fd::AsRawFd;
    const P: usize = 4096;
    let file = std::fs::File::open(path).expect("file");
    let len = file.metadata().unwrap().len() as usize;
    let pages = len / P;
    let mut s = 0x5132_0005u64;
    let mut order: Vec<usize> = (0..pages).collect();
    for i in (1..pages).rev() { order.swap(i, (next(&mut s) % (i as u64 + 1)) as usize); }
    let mut out: Vec<(String, f64)> = Vec::new();
    let show = |out: &mut Vec<(String, f64)>, name: &str, (a, b, c): (f64, f64, f64)| { println!("reload {name}: p25 {a:.0} p50 {b:.0} p75 {c:.0} ns per 4 KiB"); out.push((format!("reload {} p50 ns", name.split(" (").next().unwrap()), b)); };
    // RAM: a buffer of the file's size, copied page by page in random order (working set far above L3).
    let ram: Vec<u8> = (0..len).map(|i| i as u8).collect();
    let mut buf = vec![0u8; P];
    show(&mut out, "RAM copy", quartiles(pages.min(60_000), 16, |i| { let o = order[i] * P; buf.copy_from_slice(&ram[o..o + P]); black_box(&buf); }));
    drop(ram);
    // Page cache: warm the file, then pread.
    let mut all = vec![0u8; 1 << 20];
    for o in (0..len).step_by(1 << 20) { file.read_at(&mut all, o as u64).unwrap(); }
    show(&mut out, "page cache pread", quartiles(pages.min(60_000), 16, |i| { file.read_at(&mut buf, (order[i] * P) as u64).unwrap(); black_box(&buf); }));
    // Minor fault: fresh mapping per sample, every page touched once (cached file, so no device read).
    for rep in 0..3 {
        let addr = unsafe { sys(9, [0, len, 1, 1, file.as_raw_fd() as usize, 0]) }; // PROT_READ, MAP_SHARED
        assert!(addr > 0, "mmap");
        let adv = unsafe { sys(28, [addr as usize, len, 1, 0, 0, 0]) }; // MADV_RANDOM
        let f0 = minflt();
        let q = quartiles(pages.min(60_000), 16, |i| unsafe { black_box(std::ptr::read_volatile((addr as usize + order[i] * P) as *const u8)); });
        let faults = minflt() - f0;
        let rss = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap().lines().filter(|l| l.starts_with("Rss") || l.starts_with("Shared_Clean") || l.starts_with("Private_Clean")).collect::<Vec<_>>().join(" ");
        println!("mapping {rep}: {} distinct random pages touched, {rss}", pages.min(60_000));
        unsafe { sys(11, [addr as usize, len, 0, 0, 0, 0]); }
        let touched = pages.min(60_000) as f64;
        show(&mut out, &format!("minor fault touch (mapping {rep}, madvise {adv}, {:.3} faults per touch; per fault p50 {:.0})", faults as f64 / touched, q.1 * touched / faults.max(1) as f64), q);
        if rep == 2 { out.push(("minor fault per fault p50 ns".into(), q.1 * touched / faults.max(1) as f64)); out.push(("fault-around pages".into(), touched / faults.max(1) as f64)); }
    }
    // Device: O_DIRECT reads into an aligned buffer; offsets not read in this run before.
    let direct = std::fs::OpenOptions::new().read(true).custom_flags(0o40000).open(path).expect("O_DIRECT");
    let layout = std::alloc::Layout::from_size_align(P, P).unwrap();
    let ptr = unsafe { std::alloc::alloc(layout) };
    let dbuf = unsafe { std::slice::from_raw_parts_mut(ptr, P) };
    show(&mut out, "device O_DIRECT", quartiles(4000.min(pages), 4, |i| { direct.read_at(dbuf, (order[pages - 1 - i] * P) as u64).unwrap(); black_box(&dbuf); }));
    unsafe { std::alloc::dealloc(ptr, layout); }
    out
}

/// Synchronization costs: uncontended `lock xadd` (dependent chain) and a cache-line round trip between two threads.
fn sync() -> Vec<(String, f64)> {
    use std::sync::atomic::{AtomicU64, Ordering::*};
    use std::sync::Arc;
    let a = AtomicU64::new(0);
    let xadd = median(ITERS, || { for _ in 0..ITERS { a.fetch_add(1, AcqRel); } });
    let flag = Arc::new(AtomicU64::new(0));
    let f2 = Arc::clone(&flag);
    const N: u64 = 200_000;
    let t = std::thread::spawn(move || { for i in 0..N { while f2.load(Acquire) != 2 * i + 1 {} f2.store(2 * i + 2, Release); } });
    let clock = Instant::now();
    for i in 0..N { flag.store(2 * i + 1, Release); while flag.load(Acquire) != 2 * i + 2 {} }
    let rt = clock.elapsed().as_nanos() as f64 / N as f64;
    t.join().unwrap();
    println!("sync: lock xadd uncontended {xadd:.2} ns; cache-line round trip between two threads {rt:.0} ns (vCPU placement not pinned)");
    vec![("lock xadd ns".into(), xadd), ("line round trip 2 threads ns".into(), rt)]
}

/// The M8 read trace (tests/paged_contents.rs: 5 rounds of 50000 xorshift64 keys) as page numbers of 4 KiB payloads stored
/// back to back from byte `shift`; replayed against LRU, Clock, TinyLFU, Belady OPT and a model of the M8 release-all
/// account (64 KiB windows; all mappings dropped when the account is full). Simulation, not a measurement.
fn evict() {
    use std::collections::{BTreeSet, HashMap};
    const KEYS: u64 = 65536;
    const LEN: u64 = 4096;
    let cap = 64usize << 20 >> 12; // pages in a 64 MiB account
    for shift in [0u64, 2048] {
        let mut trace: Vec<Vec<u64>> = Vec::new();
        for round in 0..5u64 {
            let mut x = round + 99;
            for _ in 0..50_000 {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                let i = x % KEYS;
                let (a, b) = (shift + i * LEN, shift + i * LEN + LEN - 1);
                trace.push((a / 4096..=b / 4096).collect());
            }
        }
        let flat: Vec<u64> = trace.iter().flatten().copied().collect();
        let n = flat.len();
        // LRU
        let (mut last, mut by_time, mut miss) = (HashMap::<u64, usize>::new(), BTreeSet::<(usize, u64)>::new(), 0usize);
        for (t, &p) in flat.iter().enumerate() {
            match last.insert(p, t) { Some(old) => { by_time.remove(&(old, p)); } None => {
                miss += 1;
                if by_time.len() == cap { let v = *by_time.iter().next().unwrap(); by_time.remove(&v); last.remove(&v.1); }
            } }
            by_time.insert((t, p));
        }
        let lru = miss;
        // Clock
        let (mut frame_of, mut frames, mut refb, mut hand, mut miss) = (HashMap::new(), Vec::<u64>::new(), Vec::<bool>::new(), 0usize, 0usize);
        for &p in &flat {
            if let Some(&f) = frame_of.get(&p) { refb[f] = true; continue; }
            miss += 1;
            if frames.len() < cap { frame_of.insert(p, frames.len()); frames.push(p); refb.push(true); continue; }
            while refb[hand] { refb[hand] = false; hand = (hand + 1) % cap; }
            frame_of.remove(&frames[hand]); frames[hand] = p; frame_of.insert(p, hand); refb[hand] = true; hand = (hand + 1) % cap;
        }
        let clock = miss;
        // TinyLFU: count-min sketch (4 rows, 4-bit counters, halved every 10 x cap samples) admits a missed page only if it
        // is estimated more frequent than the LRU victim (Einziger et al.; no window cache, no doorkeeper).
        let width = (4 * cap).next_power_of_two();
        let mut cm = vec![0u8; 4 * width];
        let h = |p: u64, r: usize| ((p.wrapping_add(r as u64 * 0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 20) as usize & (width - 1);
        let (mut last, mut by_time, mut miss, mut samples) = (HashMap::<u64, usize>::new(), BTreeSet::<(usize, u64)>::new(), 0usize, 0usize);
        for (t, &p) in flat.iter().enumerate() {
            for r in 0..4 { let c = &mut cm[r * width + h(p, r)]; if *c < 15 { *c += 1; } }
            samples += 1;
            if samples == 10 * cap { for c in cm.iter_mut() { *c >>= 1; } samples = 0; }
            let est = |q: u64, cm: &[u8]| (0..4).map(|r| cm[r * width + h(q, r)]).min().unwrap();
            if let Some(old) = last.get(&p).copied() { by_time.remove(&(old, p)); by_time.insert((t, p)); last.insert(p, t); continue; }
            miss += 1;
            if by_time.len() == cap {
                let v = *by_time.iter().next().unwrap();
                if est(p, &cm) <= est(v.1, &cm) { continue; }
                by_time.remove(&v); last.remove(&v.1);
            }
            by_time.insert((t, p)); last.insert(p, t);
        }
        let tiny = miss;
        // Belady OPT
        let mut next_use = vec![usize::MAX; n];
        let mut seen: HashMap<u64, usize> = HashMap::new();
        for t in (0..n).rev() { if let Some(&u) = seen.get(&flat[t]) { next_use[t] = u; } seen.insert(flat[t], t); }
        let (mut res, mut by_next, mut miss) = (HashMap::<u64, usize>::new(), BTreeSet::<(usize, u64)>::new(), 0usize);
        for (t, &p) in flat.iter().enumerate() {
            match res.insert(p, next_use[t]) { Some(old) => { by_next.remove(&(old, p)); } None => {
                miss += 1;
                if by_next.len() == cap { let v = *by_next.iter().next_back().unwrap(); by_next.remove(&v); res.remove(&v.1); }
            } }
            by_next.insert((next_use[t], p));
        }
        let opt = miss;
        // M8 release-all model: charge 64 KiB windows per access; over the account, drop every mapped page, then touch.
        let (mut recent, mut charged, mut mapped, mut miss) = (vec![u64::MAX; 4096], 0usize, std::collections::HashSet::new(), 0usize);
        let (mut blocks, mut faults) = (std::collections::HashSet::new(), 0usize); // kernel fault-around: 16 pages per fault
        for acc in &trace {
            let (first, last) = (acc[0] * 4096 / 65536, (acc[acc.len() - 1] * 4096 + 4095) / 65536);
            let mut bytes = 0;
            for w in first..=last { if recent[w as usize % 4096] != w { recent[w as usize % 4096] = w; bytes += 65536; } }
            if bytes != 0 { charged += bytes; if charged > 64 << 20 {
                mapped.clear(); blocks.clear(); for r in recent.iter_mut() { *r = u64::MAX; }
                for w in first..=last { recent[w as usize % 4096] = w; }
                charged = (last - first + 1) as usize * 65536;
            } }
            for &p in acc { if mapped.insert(p) { miss += 1; } if blocks.insert(p / 16) { faults += 1; } }
        }
        let rel = miss;
        let r = |m: usize| m as f64 / n as f64;
        println!("evict shift {shift}: {n} page accesses, capacity {cap} pages; miss ratio LRU {:.4} Clock {:.4} TinyLFU {:.4} OPT {:.4} release-all {:.4}; misses per read LRU {:.3} release-all {:.3}, release-all faults per read with 16-page fault-around {:.3}",
            r(lru), r(clock), r(tiny), r(opt), r(rel), lru as f64 / trace.len() as f64, rel as f64 / trace.len() as f64, faults as f64 / trace.len() as f64);
    }
}

/// GF(2) rank of the M8 test payloads (tests/paged_contents.rs `payload`, seeds i+1, 4096 bytes) by incremental elimination.
fn payload_rank() {
    let mut basis: Vec<(usize, Vec<u64>)> = Vec::new();
    for i in 0..65536u64 {
        let mut x = i + 1;
        let mut row: Vec<u64> = (0..512).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }).collect();
        for (piv, b) in &basis { if row[piv / 64] >> (piv % 64) & 1 == 1 { for (r, v) in row.iter_mut().zip(b) { *r ^= v; } } }
        if let Some(w) = row.iter().position(|&v| v != 0) { basis.push((w * 64 + row[w].trailing_zeros() as usize, row)); }
    }
    println!("payload rank over GF(2): {} (65536 rows x 32768 bits)", basis.len());
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    if mode == "kernels" { return kernels(std::env::args().nth(2)); }
    if mode == "reload" { reload(&std::env::args().nth(2).expect("file")); return; }
    if mode == "sync" { sync(); return; }
    if mode == "stream" { stream(); return; }
    if mode == "evict" { payload_rank(); return evict(); }
    if mode == "paged" { return paged(&std::env::args().nth(2).expect("store directory")); }
    if mode == "profile" || mode == "check" {
        use crocmonster::profile::{host_facts, persist, signature, Label, Profile};
        let dir = std::path::PathBuf::from(std::env::args().nth(2).expect("profile store directory"));
        let facts = host_facts();
        let sig = signature(&facts);
        let mut s = 0x5132_0001u64;
        let ns_add = fastest_clock();
        let q = quick(ns_add, &mut s);
        if mode == "profile" {
            let mut p = Profile::new(sig);
            for (n, v) in &q { p.add(n, *v, n.rsplit(' ').next().unwrap(), if n.starts_with("clock") { Label::Inferred } else { Label::Measured }); }
            for k in [4usize, 32, 48, 128, 256, 384, 6144, 8192, 16384] {
                p.add(&format!("chase {k} KiB 4K ns"), chase(k << 10, false, &mut s).0, "ns", Label::Measured);
            }
            for (n, l, t) in [("popcnt", popcnt_lat(), popcnt_tp()), ("pext", pext_lat(), pext_tp()), ("pdep", pdep_lat(), pdep_tp())] {
                p.add(&format!("{n} latency cycles"), l / ns_add, "cycles", Label::Inferred);
                p.add(&format!("{n} reciprocal throughput cycles"), t / ns_add, "cycles", Label::Inferred);
            }
            // R-i: synchronization and OS overhead; access-pattern costs of a file if one is given (read only).
            for (n, v) in sync() { p.add(&n, v, "ns", Label::Measured); }
            for (n, v) in stream() { let u = if n.ends_with("GB/s") { "GB/s" } else { "ns" }; p.add(&n, v, u, Label::Measured); }
            if let Some(f) = std::env::args().nth(3) {
                for (n, v) in reload(&f) { let l = if n.contains("per fault") || n.contains("pages") { Label::Inferred } else { Label::Measured }; p.add(&n, v, if n.contains("pages") { "pages" } else { "ns" }, l); }
            }
            persist::save(&dir, &p).unwrap();
            println!("saved profile {} with {} entries; facts:\n{facts}", p.signature, p.entries.len());
            return;
        }
        match persist::load(&dir, &sig).unwrap() {
            None => println!("no profile for signature {sig}: measure again (hardware, kernel or crate changed, or never measured)"),
            Some(p) => {
                let bad = p.revalidate(&q, 0.15);
                for (n, v) in &q { println!("check {n}: stored {:.4} now {v:.4} ({:+.1} %)", p.get(n).unwrap_or(f64::NAN), 100.0 * (v / p.get(n).unwrap_or(f64::NAN) - 1.0)); }
                println!("profile {sig}: {}", if bad.is_empty() { "VALID".to_string() } else { format!("INVALID, re-measure: {bad:?}") });
            }
        }
        return;
    }
    identify();
    // The first estimate ran 20 % slow (clock ramp or interference): take the fastest of several, spread out.
    let mut ns_add = clock();
    println!("clock: {ns_add:.4} ns per dependent add = {:.3} GHz inferred core clock", 1.0 / ns_add);
    let mut rows: Vec<(&str, f64, f64)> = vec![
        ("xor r64", xor_lat(), xor_tp()), ("popcnt r64", popcnt_lat(), popcnt_tp()),
    ];
    if std::arch::is_x86_feature_detected!("bmi2") { rows.push(("pext r64", pext_lat(), pext_tp())); rows.push(("pdep r64", pdep_lat(), pdep_tp())); }
    unsafe {
        rows.push(("pxor xmm (sse2)", pxor_lat(), pxor_tp()));
        rows.push(("xorps xmm (sse)", xorps_lat(), xorps_tp()));
        if std::arch::is_x86_feature_detected!("avx") { rows.push(("vpxor xmm (vex)", vpxorx_lat(), vpxorx_tp())); }
        if std::arch::is_x86_feature_detected!("ssse3") { rows.push(("pshufb xmm", pshufb_lat(), pshufb_tp())); }
        if std::arch::is_x86_feature_detected!("pclmulqdq") { rows.push(("pclmulqdq xmm", pclmul_lat(), pclmul_tp())); }
        if std::arch::is_x86_feature_detected!("avx2") {
            rows.push(("vpxor ymm (avx2)", vpxor_lat(), vpxor_tp()));
            rows.push(("vpshufb ymm", vpshufb_lat(), vpshufb_tp()));
        }
    }
    if std::arch::is_x86_feature_detected!("avx") { let l = unsafe { pxor_clean_lat() }; rows.push(("pxor xmm vzeroupper", l, f64::NAN)); }
    ns_add = ns_add.min(clock()).min(xor_lat());
    println!("clock (fastest of three add chains and the xor chain): {ns_add:.4} ns = {:.3} GHz", 1.0 / ns_add);
    let cyc = |ns: f64| ns / ns_add;
    for (name, lat, tp) in rows {
        println!("instr {name:<18} latency {:.2} cycles ({lat:.3} ns), reciprocal throughput {:.2} cycles ({tp:.3} ns)", cyc(lat), cyc(tp));
    }
    tables();
    if mode == "quick" { return; }
    let mut s = 0x5132_0000u64;
    let kib = [4usize, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
        12288, 16384, 20480, 24576, 32768, 65536, 131072, 262144];
    for huge in [false, true] {
        for k in kib {
            let (ns, hp) = chase(k << 10, huge, &mut s);
            println!("chase {} pages {k:>7} KiB: {ns:7.2} ns = {:6.1} cycles (AnonHugePages {hp} KiB)", if huge { "2M" } else { "4K" }, cyc(ns));
        }
    }
}
