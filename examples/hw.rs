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

fn kernels() {
    use crocmonster::linear::{mul, Matrix};
    use crocmonster::BitVector;
    let mut s = 0x5132_0002u64;
    const W: usize = 16;
    for (id, m, n) in [("u", 3584usize, 3584usize), ("x", 4608, 4608), ("y", 2560, 2560)] {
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
        println!("{line}");
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    if mode == "kernels" { return kernels(); }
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
