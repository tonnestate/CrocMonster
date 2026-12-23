//! Q1: exact computation avoidance for `y = A x` over GF(2), with all costs.
//! Usage: cargo run --release --example avoid -- <new directory> [batch|validate [salt]]
//! Times are medians [lower, upper quartile]; every output is compared with the dense form.

fn main() {
    #[cfg(unix)]
    unix::main();
    #[cfg(not(unix))]
    eprintln!("This example needs the durable store, which exists on Unix only so far.");
}

#[cfg(unix)]
mod unix {
    use crocmonster::linear::{mul, Costs, Factors, Form, Matrix, Operator, Shape};
    use crocmonster::version::{DurableVersionLimits, DurableVersionStore, ObjectKey, ObjectKind, ObjectTxLimits, ReadViewLimits};
    use crocmonster::BitVector;
    use std::hint::black_box;
    use std::path::Path;
    use std::time::Instant;

    const SAMPLES: usize = 15;
    const MAX_BYTES: usize = 128 << 20;
    const FORMS: [Form; 4] = [Form::Dense, Form::Table4, Form::Table8, Form::Factors];

    /// splitmix64; a generator that is linear over GF(2) would only give matrices of low rank.
    fn next(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    fn random(width: usize, s: &mut u64) -> BitVector {
        BitVector::from_words(width, (0..width / 64).map(|_| next(s)).collect()).unwrap()
    }

    /// `rank` 0 means independent random bits.
    fn matrix(m: usize, n: usize, rank: usize, noise: f64, s: &mut u64) -> Matrix {
        let v: Vec<_> = (0..rank).map(|_| random(n, s)).collect();
        let mut rows: Vec<_> = (0..m).map(|_| {
            if rank == 0 { return random(n, s); }
            let mut row = BitVector::zero(n);
            v.iter().for_each(|v| if next(s) >> 40 & 1 != 0 { row.xor_assign(v).unwrap() });
            row
        }).collect();
        for _ in 0..(noise * (m * n) as f64) as usize {
            let (i, j) = (next(s) as usize % m, next(s) as usize % n);
            let bit = rows[i].get(j).unwrap();
            rows[i].set(j, !bit).unwrap();
        }
        Matrix::new(n, rows).unwrap()
    }

    fn cpu_ns() -> f64 {
        std::fs::read_to_string("/proc/self/schedstat").ok()
            .and_then(|t| t.split(' ').next()?.parse().ok()).unwrap_or(f64::NAN)
    }

    fn ms<T>(f: impl FnOnce() -> T) -> (f64, T) {
        let t = Instant::now();
        let r = f();
        (t.elapsed().as_secs_f64() * 1e3, r)
    }

    /// Distinct vectors per measurement in the validation. 64 vectors applied over and over touched about
    /// 14 MB of an 8-column table, at the edge of the shared 16 MiB L3, and its time varied by 65 % between
    /// runs (ledger/q1_prediction.md, H65). Real use applies each vector once.
    const VECTORS: usize = 4096;

    /// Median of five timed calls and the last result: one-time costs vary between runs by more than 20 %
    /// when measured once (ledger/q1_prediction.md, H63).
    fn ms5<T>(mut f: impl FnMut() -> T) -> (f64, T) {
        let mut t = vec![];
        let mut last = None;
        for _ in 0..5 {
            let (ms, r) = ms(&mut f);
            t.push(ms);
            last = Some(r);
        }
        t.sort_by(f64::total_cmp);
        (t[2], last.unwrap())
    }

    /// Commits the bytes durably to a store of their own, reopens it and reads them back.
    fn keep(dir: &Path, name: &str, bytes: &[u8]) -> (f64, f64, Vec<u8>) {
        let dir = &dir.join(name);
        std::fs::create_dir(dir).unwrap();
        let key = ObjectKey::new(ObjectKind::Source, name);
        let view = ReadViewLimits { max_objects: usize::MAX, max_payload_bytes: usize::MAX };
        let mut db = DurableVersionStore::open(dir, DurableVersionLimits::default()).unwrap();
        let (store, ()) = ms(|| {
            let mut tx = db.begin_object_transaction("main", view, ObjectTxLimits::default()).unwrap();
            tx.put(key.clone(), bytes.to_vec()).unwrap();
            db.commit_object_transaction(tx, "q1", ObjectTxLimits::default()).unwrap();
        });
        drop(db);
        let (load, back) = ms(|| {
            let db = DurableVersionStore::open(dir, DurableVersionLimits::default()).unwrap();
            let s = db.store().unwrap();
            s.get(s.head("main").unwrap(), &key).unwrap().unwrap().to_vec()
        });
        assert_eq!(back, bytes);
        (store, load, back)
    }

    /// Median, lower and upper quartile of nanoseconds per item, and processor time per wall time.
    fn time(items: usize, mut f: impl FnMut()) -> (f64, f64, f64, f64) {
        let one = ms(&mut f).0.max(1e-3);
        let rounds = (20.0 / one).ceil() as usize;
        let (cpu, wall) = (cpu_ns(), Instant::now());
        let mut ns: Vec<f64> = (0..7).map(|_| {
            let t = Instant::now();
            (0..rounds).for_each(|_| f());
            t.elapsed().as_nanos() as f64 / (rounds * items) as f64
        }).collect();
        let share = (cpu_ns() - cpu) / wall.elapsed().as_nanos() as f64;
        ns.sort_by(f64::total_cmp);
        (ns[3], ns[1], ns[5], share)
    }

    /// Counts predictions within 20 % per class: batch, single, one-time, break-even.
    #[derive(Default)]
    struct Score([(usize, usize); 4]);

    impl Score {
        fn add(&mut self, class: usize, predicted: f64, measured: f64) -> String {
            let e = predicted / measured - 1.0;
            self.0[class].1 += 1;
            self.0[class].0 += usize::from(e.abs() <= 0.2);
            format!("predicted {predicted:.4e} measured {measured:.4e} ({:+.0} %)", e * 100.0)
        }
    }

    fn columns(x: &Matrix, width: usize) -> Matrix {
        Matrix::new(width, x.rows().iter().map(|r| BitVector::from_words(width, r.words()[..width / 64].to_vec()).unwrap()).collect()).unwrap()
    }

    fn peak_kib() -> String {
        std::fs::read_to_string("/proc/self/status").ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(str::to_string)).unwrap_or_default()
    }

    /// Q1, second round: batches, one-time costs and break-even predicted in advance.
    fn batch(dir: &Path, salt: u64) {
        const BATCHES: [usize; 4] = [64, 256, 1024, 4096];
        let (t, costs) = ms(Costs::calibrate);
        println!("calibration {t:.0} ms\n{costs:?}");
        // Storage: two sizes of real factors, not among the cases; median of three; linear in bytes.
        let mut cal = vec![];
        for (k, (m, n, r)) in [(1024, 1024, 16), (4096, 4096, 256)].into_iter().enumerate() {
            let f = Factors::find(&matrix(m, n, r, 0.0, &mut (77 + k as u64)), r, 0).unwrap();
            let bytes = f.encode();
            let mut runs: Vec<(f64, f64)> = (0..3).map(|i| {
                let (store, load, back) = keep(dir, &format!("cal-{k}-{i}"), &bytes);
                (store, load + ms(|| Factors::decode(&back).unwrap()).0)
            }).collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let store = runs[1].0;
            runs.sort_by(|a, b| a.1.total_cmp(&b.1));
            cal.push((bytes.len() as f64, store, runs[1].1));
        }
        let line = |b: f64, i: usize| {
            let at = |c: &(f64, f64, f64)| if i == 0 { c.1 } else { c.2 };
            (at(&cal[0]) + (at(&cal[1]) - at(&cal[0])) * (b - cal[0].0) / (cal[1].0 - cal[0].0)).max(0.0)
        };
        println!("storage calibration (bytes, store ms, load+decode ms): {cal:?}");
        let mut score = Score::default();

        // Part A: the matrices of run 3, batched.
        let seen = [("h", 2048, 2048, 24, 0.0), ("i", 3072, 6144, 48, 0.0), ("j", 6144, 3072, 150, 0.0), ("k", 8192, 4096, 32, 0.0),
            ("l", 2048, 4096, 20, 5e-5), ("m", 3072, 3072, 0, 0.0), ("n", 4096, 4096, 480, 0.0)];
        for (id, m, n, rank, noise) in seen {
            let mut seed = (0xc0c0_0000 + u64::from(id.as_bytes()[0]) * 104_729) ^ salt;
            let a = matrix(m, n, rank, noise, &mut seed);
            let x = Matrix::new(4096, (0..n).map(|_| random(4096, &mut seed)).collect()).unwrap();
            let (max_rank, tolerance) = (costs.max_rank(m, n, MAX_BYTES), costs.tolerance(m, n));
            let f = Factors::find(&a, max_rank, tolerance);
            println!("== {id}: {m}x{n} rank {rank} noise {noise}; found {:?}", f.as_ref().map(|f| (f.rank(), f.rest())));
            let dense = Operator::Dense(a.clone());
            let (convert, vectors) = ms(|| x.transposed());
            let want: Vec<_> = vectors.rows().iter().map(|v| dense.apply(v)).collect();
            println!("layout conversion of 4096 vectors: {convert:.1} ms (not part of any form's time)");
            let u = f.as_ref().map(|f| f.rows_of_u());
            let shape = f.as_ref().map_or(Shape { rows: m, cols: n, rank: 0, rest: 0 }, |f| Shape { rows: m, cols: n, rank: f.rank(), rest: f.rest() });
            for b in BATCHES {
                let xb = columns(&x, b);
                let check = |y: &Matrix, name: &str| assert!(y.transposed().rows().iter().zip(&want).all(|(y, w)| y == w), "{id} {name} {b}");
                let mut best = f64::INFINITY;
                for g in [4, 8] {
                    check(&mul(&a, &xb, g), "dense");
                    let (ns, lo, hi, share) = time(b, || { black_box(mul(&a, &xb, g)); });
                    best = best.min(ns);
                    let bytes = ((1 << g) + m + n) * (b / 8 + 32);
                    println!("B {b:>4} M4RM{g} {ns:>9.0} ns/vector [{lo:.0}, {hi:.0}] {} memory {:.1} MiB cpu/wall {share:.2}",
                        score.add(0, costs.mul(m, n, b, g) / b as f64, ns), bytes as f64 / 1048576.0);
                }
                let Some((f, u)) = f.as_ref().zip(u.as_ref()) else { continue };
                let groups = (costs.group(f.rank(), n, b), costs.group(m, f.rank(), b));
                check(&f.product(u, &xb, groups), "factors");
                let (ns, lo, hi, share) = time(b, || { black_box(f.product(u, &xb, groups)); });
                let bytes = (256 + m + n + f.rank()) * (b / 8 + 32) + Costs::memory(Form::Factors, shape) + m * (f.rank() / 8 + 32);
                println!("B {b:>4} factors{groups:?} {ns:>9.0} ns/vector [{lo:.0}, {hi:.0}] {} memory {:.1} MiB cpu/wall {share:.2}; gain over best M4RM {:.2}x",
                    score.add(0, costs.batch(Form::Factors, shape, b) / b as f64, ns), bytes as f64 / 1048576.0, best / ns);
                let op = Operator::Factors(f.clone());
                let one = time(b, || vectors.rows()[..b].iter().for_each(|v| { black_box(op.apply(v)); })).0;
                print!("        factors one vector at a time {one:.0} ns/vector (batched gain {:.2}x)", one / ns);
                if b == 64 {
                    let reference = costs.reference(m, n, MAX_BYTES);
                    let r = match reference { Form::Table4 => Operator::table(&a, 4), Form::Table8 => Operator::table(&a, 8), _ => Operator::Dense(a.clone()) };
                    let single = time(b, || vectors.rows()[..b].iter().for_each(|v| { black_box(r.apply(v)); })).0;
                    print!("; best single reference {reference:?} {single:.0} ns/vector: single gain {:.2}x", single / one);
                }
                println!();
            }
        }

        // Part B: new matrices. Every prediction is printed and hashed before the first is measured.
        let unseen = [("o", 2560, 2560, 40, 0.0), ("p", 4096, 2048, 64, 0.0), ("q", 1536, 6144, 96, 0.0), ("r", 5120, 5120, 200, 0.0),
            ("s", 3072, 3072, 12, 1e-5), ("t", 2048, 2048, 0, 0.0)];
        let mut plan = vec![];
        let mut text = String::new();
        for (id, m, n, rank, noise) in unseen {
            let shape = Shape { rows: m, cols: n, rank, rest: (noise * (m * n) as f64) as usize };
            let max_rank = costs.max_rank(m, n, MAX_BYTES);
            let reference = |s: Shape| [Form::Dense, Form::Table4, Form::Table8].map(|f| {
                let build = match f { Form::Table4 => costs.table(s, 4), Form::Table8 => costs.table(s, 8), _ => 0.0 };
                (costs.apply(f, s), build)
            });
            let single = reference(shape).map(|p| p.0).into_iter().chain([costs.apply(Form::Factors, shape)]).collect::<Vec<_>>();
            let p = if rank == 0 || rank > max_rank {
                let vain = costs.search(Shape { rows: max_rank + 1, cols: n, rank: max_rank, rest: 0 });
                (single, vec![vain], vec![])
            } else {
                let bytes = 32 + rank * (m.div_ceil(64) + n.div_ceil(64)) * 8 + shape.rest * 8;
                let once = [costs.search(shape), costs.verify(shape), line(bytes as f64, 0) * 1e6, line(bytes as f64, 1) * 1e6];
                let total: f64 = once.iter().sum();
                let f = costs.apply(Form::Factors, shape);
                let one = reference(shape).iter().map(|(t, build)| ((total - build) / (t - f)).floor().max(0.0) + 1.0).fold(1.0, f64::max);
                let w = 1024;
                let (rb, fb) = (costs.batch(Form::Dense, shape, w) / w as f64, costs.batch(Form::Factors, shape, w) / w as f64);
                let u = costs.rows_of_u(shape);
                let many = ((total + u) / (rb - fb)).floor().max(0.0) + 1.0;
                (single, once.to_vec(), vec![one, many, rb, fb])
            };
            text += &format!("{id}: single ns {:?} one-time ns {:?} break-even [B=1, B=1024], batch ns/vector [dense, factors] {:?}\n", p.0, p.1, p.2);
            plan.push(p);
        }
        print!("PREDICTIONS (before any measurement of o-t)\n{text}");
        println!("blake3 of the predictions: {}", blake3::hash(text.as_bytes()));

        for ((id, m, n, rank, noise), (single, once, even)) in unseen.into_iter().zip(plan) {
            let mut seed = (0xd0d0_0000 + u64::from(id.as_bytes()[0]) * 104_729) ^ salt;
            let a = matrix(m, n, rank, noise, &mut seed);
            let xs: Vec<_> = (0..64).map(|_| random(n, &mut seed)).collect();
            let x = Matrix::new(1024, (0..n).map(|_| random(1024, &mut seed)).collect()).unwrap();
            let (max_rank, tolerance) = (costs.max_rank(m, n, MAX_BYTES), costs.tolerance(m, n));
            let cpu = cpu_ns();
            let (find, f) = ms5(|| Factors::find(&a, max_rank, tolerance));
            let find_cpu = (cpu_ns() - cpu) / 1e6;
            println!("== {id}: {m}x{n} rank {rank} noise {noise}; found {:?}; search {find:.2} ms (cpu {find_cpu:.2})", f.as_ref().map(|f| (f.rank(), f.rest())));
            let dense = Operator::Dense(a.clone());
            let want: Vec<_> = xs.iter().map(|v| dense.apply(v)).collect();
            let ops = [Operator::Dense(a.clone()), Operator::table(&a, 4), Operator::table(&a, 8)];
            let mut time1 = vec![];
            let mut build = vec![0.0];
            build.push(ms(|| Operator::table(&a, 4)).0);
            build.push(ms(|| Operator::table(&a, 8)).0);
            for (k, op) in ops.iter().enumerate() {
                assert!(xs.iter().zip(&want).all(|(x, y)| op.apply(x) == *y));
                let (ns, lo, hi, share) = time(64, || xs.iter().for_each(|x| { black_box(op.apply(x)); }));
                println!("single {:?} {ns:.0} ns [{lo:.0}, {hi:.0}] {} build {:.2} ms cpu/wall {share:.2}", FORMS[k], score.add(1, single[k], ns), build[k]);
                time1.push(ns);
            }
            let Some(f) = f else {
                println!("no factors: {}", score.add(2, once[0], find * 1e6));
                continue;
            };
            let op = Operator::Factors(f.clone());
            assert!(xs.iter().zip(&want).all(|(x, y)| op.apply(x) == *y));
            let (fac, lo, hi, share) = time(64, || xs.iter().for_each(|x| { black_box(op.apply(x)); }));
            println!("single Factors {fac:.0} ns [{lo:.0}, {hi:.0}] {} cpu/wall {share:.2}", score.add(1, single[3], fac));
            let cpu = cpu_ns();
            let (check, ok) = ms5(|| f.equals(&a));
            let check_cpu = (cpu_ns() - cpu) / 1e6;
            assert!(ok);
            let bytes = f.encode();
            let mut kept: Vec<_> = (0..5).map(|k| keep(dir, &format!("{id}-{salt}-{k}"), &bytes)).collect();
            let mid = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[2] };
            let store = mid(&mut kept.iter().map(|k| k.0).collect());
            let load = mid(&mut kept.iter().map(|k| k.1).collect());
            let back = kept.pop().unwrap().2;
            let (decode, again) = ms5(|| Factors::decode(&back).unwrap());
            assert_eq!(again, f);
            let measured = [find, check, store, load + decode];
            for (k, name) in ["search", "verify", "store", "load+decode"].iter().enumerate() {
                println!("{name:<12} {}", score.add(2, once[k], measured[k] * 1e6));
            }
            println!("cpu ms: search {find_cpu:.2}, verify {check_cpu:.2}; {} bytes", bytes.len());
            let total: f64 = measured.iter().sum();
            let one = (0..3).map(|i| ((total - build[i]) * 1e6 / (time1[i] - fac)).floor().max(0.0) + 1.0).fold(1.0, f64::max);
            println!("break-even B=1   {}", score.add(3, even[0], one));
            // Batched, B = 1024.
            let vectors = x.transposed();
            let wanted: Vec<_> = vectors.rows().iter().map(|v| dense.apply(v)).collect();
            let g = costs.group(m, n, 1024);
            let yd = mul(&a, &x, g);
            assert!(yd.transposed().rows().iter().zip(&wanted).all(|(y, w)| y == w));
            let rb = time(1024, || { black_box(mul(&a, &x, g)); }).0;
            let (tu, u) = ms(|| f.rows_of_u());
            let groups = (costs.group(f.rank(), n, 1024), costs.group(m, f.rank(), 1024));
            assert!(f.product(&u, &x, groups).transposed().rows().iter().zip(&wanted).all(|(y, w)| y == w));
            let fb = time(1024, || { black_box(f.product(&u, &x, groups)); }).0;
            println!("batch 1024: M4RM{g} {}; factors {}; gain {:.2}x; rows of U {tu:.2} ms", score.add(0, even[2], rb), score.add(0, even[3], fb), rb / fb);
            let many = ((total + tu) * 1e6 / (rb - fb)).floor().max(0.0) + 1.0;
            println!("break-even B=1024 {}", score.add(3, even[1], many));
            // Whole path for single vectors, both ways: below and above the predicted break-even.
            for (part, count) in [("quarter", (even[0] / 4.0) as usize), ("fourfold", (4.0 * even[0]) as usize)] {
                let i = (0..3).min_by(|i, j| (build[*i] * 1e6 + count as f64 * time1[*i]).total_cmp(&(build[*j] * 1e6 + count as f64 * time1[*j]))).unwrap();
                let (mut plain, mut ours) = (vec![], vec![]);
                for round in 0..5 {
                    plain.push(ms(|| {
                        let table = match i { 0 => None, 1 => Some(Operator::table(&a, 4)), _ => Some(Operator::table(&a, 8)) };
                        let op = table.as_ref().unwrap_or(&dense);
                        (0..count).for_each(|i| { black_box(op.apply(&xs[i % 64])); });
                    }).0);
                    ours.push(ms(|| {
                        let f = Factors::find(&a, max_rank, tolerance).unwrap();
                        assert!(f.equals(&a));
                        let (_, _, back) = keep(dir, &format!("{id}-{salt}-{part}-{round}"), &f.encode());
                        let op = Operator::Factors(Factors::decode(&back).unwrap());
                        (0..count).for_each(|i| { black_box(op.apply(&xs[i % 64])); });
                    }).0);
                }
                plain.sort_by(f64::total_cmp);
                ours.sort_by(f64::total_cmp);
                println!("whole path, {part} of the PREDICTED break-even = {count}: {:?} {:.2} ms, transformed {:.2} ms, ratio {:.2}", FORMS[i], plain[2], ours[2], plain[2] / ours[2]);
            }
        }
        let names = ["batch", "single", "one-time", "break-even"];
        let (good, all) = score.0.iter().fold((0, 0), |s, c| (s.0 + c.0, s.1 + c.1));
        for (n, c) in names.iter().zip(score.0) { println!("within 20 %, {n}: {} of {}", c.0, c.1); }
        println!("within 20 %, all: {good} of {all} = {:.0} %; {}", 100.0 * good as f64 / all as f64, peak_kib());
    }

    /// Rows, columns, then the words of every row, little-endian; read by the M4RI harness.
    fn dump(path: &Path, a: &Matrix) {
        let mut out: Vec<u8> = [a.rows().len(), a.cols()].iter().flat_map(|n| (*n as u64).to_le_bytes()).collect();
        a.rows().iter().for_each(|r| out.extend(r.words().iter().flat_map(|w| w.to_le_bytes())));
        // Synced: dirty pages of these files made the next durable commits of Part A wait for their writeback (H69).
        let mut file = std::fs::File::create(path).unwrap();
        std::io::Write::write_all(&mut file, &out).unwrap();
        file.sync_all().unwrap();
    }

    /// ms = a X w + b X + c m with X = Costs::steps; the constants are fitted in the same run (Part A of validate).
    fn prepare(s: Shape, (a, b, c): (f64, f64, f64)) -> f64 {
        let x = Costs::steps(s);
        1e6 * (a * x * s.cols.div_ceil(64) as f64 + b * x + c * s.rows as f64)
    }

    /// Eliminations of the search for a matrix with `rest` flipped bits: one, plus one more when a row chosen as
    /// basis row carries a flip (H64), which happens with probability 1 - exp(-flips per row * rank). The count
    /// is one or two, never the expectation in between (runs 11/12: 1.98 and 4.39 ms against 3.14 predicted),
    /// so the prediction takes the more likely count.
    fn passes(s: Shape) -> f64 {
        if 1.0 - (-(s.rest as f64 / s.rows as f64) * s.rank as f64).exp() < 0.5 { 1.0 } else { 2.0 }
    }

    /// Least squares with weights 1/y^2 (relative error, as the criterion counts it) for y = sum p_k x_k.
    fn fit<const K: usize>(points: &[([f64; K], f64)]) -> [f64; K] {
        let mut g = [[0.0; K]; K];
        let mut h = [0.0; K];
        for (x, y) in points {
            let w = 1.0 / (y * y);
            for i in 0..K {
                h[i] += w * x[i] * y;
                for j in 0..K { g[i][j] += w * x[i] * x[j]; }
            }
        }
        // Gaussian elimination with partial pivoting.
        for c in 0..K {
            let p = (c..K).max_by(|a, b| g[*a][c].abs().total_cmp(&g[*b][c].abs())).unwrap();
            g.swap(c, p);
            h.swap(c, p);
            for r in c + 1..K {
                let f = g[r][c] / g[c][c];
                for j in c..K { g[r][j] -= f * g[c][j]; }
                h[r] -= f * h[c];
            }
        }
        let mut out = [0.0; K];
        for c in (0..K).rev() {
            out[c] = (h[c] - (c + 1..K).map(|j| g[c][j] * out[j]).sum::<f64>()) / g[c][c];
        }
        out
    }

    /// Median of five durable stores and reloads of the same bytes (store ms, load ms, the bytes read back).
    fn keep5(dir: &Path, name: &str, bytes: &[u8]) -> (f64, f64, Vec<u8>) {
        let mut kept: Vec<_> = (0..5).map(|k| keep(dir, &format!("{name}-{k}"), bytes)).collect();
        let mid = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[2] };
        let store = mid(kept.iter().map(|k| k.0).collect());
        let load = mid(kept.iter().map(|k| k.1).collect());
        (store, load, kept.pop().unwrap().2)
    }

    /// Q1, third round: matrices for the M4RI harness, then predictions on new matrices, then measurement.
    fn validate(dir: &Path, salt: u64) {
        let files = dir.join("m4ri");
        std::fs::create_dir(&files).unwrap();
        let (t, costs) = ms(Costs::calibrate);
        println!("calibration {t:.0} ms (first row warmed up)\n{costs:?}");
        let save = |name: &str, a: &Matrix, f: Option<&Factors>, x: Option<&Matrix>| {
            dump(&files.join(format!("{name}.A")), a);
            if let (Some(f), Some(x)) = (f, x) {
                dump(&files.join(format!("{name}.X")), x);
                dump(&files.join(format!("{name}.Y")), &mul(a, x, 8));
                dump(&files.join(format!("{name}.U")), &f.rows_of_u());
                dump(&files.join(format!("{name}.V")), f.rows_of_v());
            }
        };
        // Part A: the matrices of runs 3-5 again (same seeds), search and check timed in the same session as M4RI.
        let seen = [("h", 2048, 2048, 24, 0xc0c0_0000u64, 0), ("i", 3072, 6144, 48, 0xc0c0_0000, 0), ("j", 6144, 3072, 150, 0xc0c0_0000, 0),
            ("k", 8192, 4096, 32, 0xc0c0_0000, 0), ("n", 4096, 4096, 480, 0xc0c0_0000, 0),
            ("o", 2560, 2560, 40, 0xd0d0_0000, 0), ("p", 4096, 2048, 64, 0xd0d0_0000, 0), ("q", 1536, 6144, 96, 0xd0d0_0000, 0), ("r", 5120, 5120, 200, 0xd0d0_0000, 0),
            ("o", 2560, 2560, 40, 0xd0d0_0000, 1), ("p", 4096, 2048, 64, 0xd0d0_0000, 1), ("q", 1536, 6144, 96, 0xd0d0_0000, 1), ("r", 5120, 5120, 200, 0xd0d0_0000, 1)];
        let mut samples: (Vec<([f64; 3], f64)>, Vec<([f64; 3], f64)>, Vec<([f64; 2], f64)>, Vec<([f64; 2], f64)>) = Default::default();
        for (id, m, n, rank, base, s) in seen {
            let mut seed = (base + u64::from(id.as_bytes()[0]) * 104_729) ^ s;
            let a = matrix(m, n, rank, 0.0, &mut seed);
            let (find, f) = ms5(|| Factors::find(&a, costs.max_rank(m, n, MAX_BYTES), costs.tolerance(m, n)).unwrap());
            let (check, ok) = ms5(|| f.equals(&a));
            assert!(ok && f.rank() == rank);
            let bytes = f.encode();
            let (store, load, back) = keep5(dir, &format!("seen-{id}{s}"), &bytes);
            let (decode, again) = ms5(|| Factors::decode(&back).unwrap());
            assert_eq!(again, f);
            let x = (base == 0xc0c0_0000).then(|| Matrix::new(4096, (0..n).map(|_| random(4096, &mut seed)).collect()).unwrap());
            save(&format!("{id}{s}"), &a, Some(&f), x.as_ref());
            println!("ours {id}{s}: {m}x{n} rank {} search {find:.2} ms verify {check:.2} ms store {store:.2} ms load+decode {:.2} ms; {} bytes",
                f.rank(), load + decode, bytes.len());
            let shape = Shape { rows: m, cols: n, rank, rest: 0 };
            let (x, w) = (Costs::steps(shape), n.div_ceil(64) as f64);
            let prep = [x * w, x, m as f64];
            samples.0.push((prep, find));
            samples.1.push((prep, check));
            samples.2.push(([1.0, bytes.len() as f64], store));
            samples.3.push(([1.0, bytes.len() as f64], load + decode));
        }
        // Same protocol and same machine state as the measurements of Part B (runs 11/12: constants fitted in
        // another session predicted the search 15-30 % too slow).
        let [a, b, c] = fit(&samples.0);
        let search = (a, b, c);
        let [a, b, c] = fit(&samples.1);
        let verify = (a, b, c);
        let [s0, s1] = fit(&samples.2);
        let [l0, l1] = fit(&samples.3);
        let store_ns = |bytes: usize| 1e6 * (s0 + s1 * bytes as f64);
        let load_ns = |bytes: usize| 1e6 * (l0 + l1 * bytes as f64);
        println!("fitted in this run: search {search:?} verify {verify:?} store ({s0:.4e}, {s1:.4e}) load+decode ({l0:.4e}, {l1:.4e})");

        // Part B: new matrices. All predictions are printed and hashed before the first measurement.
        let unseen = [("u", 3584, 3584, 56, 0.0), ("v", 6144, 2048, 100, 0.0), ("w", 2048, 5120, 32, 0.0), ("x", 4608, 4608, 320, 0.0),
            ("y", 2560, 2560, 24, 1e-5), ("z", 3072, 3072, 0, 0.0)];
        let mut plan = vec![];
        let mut text = String::new();
        for (id, m, n, rank, noise) in unseen {
            let shape = Shape { rows: m, cols: n, rank, rest: (noise * (m * n) as f64) as usize };
            let max_rank = costs.max_rank(m, n, MAX_BYTES);
            let forms = [Form::Dense, Form::Table4, Form::Table8, Form::Factors];
            let single: Vec<f64> = forms.iter().map(|f| costs.apply(*f, shape)).collect();
            let build = [0.0, costs.table(shape, 4), costs.table(shape, 8)];
            let p = if rank == 0 {
                (single, vec![prepare(Shape { rows: max_rank + 1, cols: n, rank: max_rank, rest: 0 }, search)], vec![])
            } else {
                let bytes = 32 + rank * (m.div_ceil(64) + n.div_ceil(64)) * 8 + shape.rest * 8;
                let once = vec![prepare(shape, search) * passes(shape), prepare(shape, verify), store_ns(bytes), load_ns(bytes)];
                let total: f64 = once.iter().sum();
                let one = (0..3).map(|i| ((total - build[i]) / (single[i] - single[3])).floor().max(0.0) + 1.0).fold(1.0, f64::max);
                let (rb, fb) = (costs.batch(Form::Dense, shape, 1024) / 1024.0, costs.batch(Form::Factors, shape, 1024) / 1024.0);
                let many = ((total + costs.rows_of_u(shape)) / (rb - fb)).floor().max(0.0) + 1.0;
                (single, once, vec![one, many, rb, fb])
            };
            text += &format!("{id}: single ns {:?}; one-time ns [search, verify, store, load] {:?}; [break-even B=1, B=1024, batch ns/vector dense, factors] {:?}\n", p.0, p.1, p.2);
            plan.push(p);
        }
        print!("PREDICTIONS (before any measurement of u-z)\n{text}");
        println!("blake3 of the predictions: {}", blake3::hash(text.as_bytes()));

        let mut score = Score::default();
        let mut decisions = (0, 0);
        for ((id, m, n, rank, noise), (single, once, even)) in unseen.into_iter().zip(plan) {
            let mut seed = (0xe0e0_0000 + u64::from(id.as_bytes()[0]) * 104_729) ^ salt;
            let a = matrix(m, n, rank, noise, &mut seed);
            let xs: Vec<_> = (0..VECTORS).map(|_| random(n, &mut seed)).collect();
            let x = Matrix::new(1024, (0..n).map(|_| random(1024, &mut seed)).collect()).unwrap();
            let (max_rank, tolerance) = (costs.max_rank(m, n, MAX_BYTES), costs.tolerance(m, n));
            let (find, f) = ms5(|| Factors::find(&a, max_rank, tolerance));
            println!("== {id}: {m}x{n} rank {rank} noise {noise}; found {:?}; search {find:.2} ms", f.as_ref().map(|f| (f.rank(), f.rest())));
            let dense = Operator::Dense(a.clone());
            let want: Vec<_> = xs.iter().map(|v| dense.apply(v)).collect();
            let ops = [Operator::Dense(a.clone()), Operator::table(&a, 4), Operator::table(&a, 8)];
            let build = [0.0, ms5(|| Operator::table(&a, 4)).0, ms5(|| Operator::table(&a, 8)).0];
            let mut time1 = vec![];
            for (k, op) in ops.iter().enumerate() {
                assert!(xs.iter().zip(&want).all(|(x, y)| op.apply(x) == *y));
                let (ns, lo, hi, share) = time(VECTORS, || xs.iter().for_each(|x| { black_box(op.apply(x)); }));
                println!("single {:?} {ns:.0} ns [{lo:.0}, {hi:.0}] {} build {:.2} ms cpu/wall {share:.2}", FORMS[k], score.add(1, single[k], ns), build[k]);
                time1.push(ns);
            }
            let Some(f) = f else {
                println!("no factors (decision: reject) search {}", score.add(2, once[0], find * 1e6));
                decisions.0 += usize::from(rank == 0);
                decisions.1 += 1;
                save(id, &a, None, None);
                continue;
            };
            let op = Operator::Factors(f.clone());
            assert!(xs.iter().zip(&want).all(|(x, y)| op.apply(x) == *y));
            let (fac, lo, hi, share) = time(VECTORS, || xs.iter().for_each(|x| { black_box(op.apply(x)); }));
            println!("single Factors {fac:.0} ns [{lo:.0}, {hi:.0}] {} cpu/wall {share:.2}", score.add(1, single[3], fac));
            let (check, ok) = ms5(|| f.equals(&a));
            assert!(ok);
            let bytes = f.encode();
            let (store, load, back) = keep5(dir, &format!("{id}-{salt}"), &bytes);
            let (decode, again) = ms5(|| Factors::decode(&back).unwrap());
            assert_eq!(again, f);
            let measured = [find, check, store, load + decode];
            for (k, name) in ["search", "verify", "store", "load+decode"].iter().enumerate() {
                println!("{name:<12} {}", score.add(2, once[k], measured[k] * 1e6));
            }
            println!("secondary (primitive model, not counted): search {:.2} ms, verify {:.2} ms; {} bytes",
                costs.search(Shape { rows: m, cols: n, rank: f.rank(), rest: f.rest() }) / 1e6, costs.verify(Shape { rows: m, cols: n, rank: f.rank(), rest: f.rest() }) / 1e6, bytes.len());
            let total: f64 = measured.iter().sum();
            let one = (0..3).map(|i| ((total - build[i]) * 1e6 / (time1[i] - fac)).floor().max(0.0) + 1.0).fold(1.0, f64::max);
            println!("break-even B=1   {}", score.add(3, even[0], one));
            let vectors = x.transposed();
            let wanted: Vec<_> = vectors.rows().iter().map(|v| dense.apply(v)).collect();
            let g = costs.group(m, n, 1024);
            assert!(mul(&a, &x, g).transposed().rows().iter().zip(&wanted).all(|(y, w)| y == w));
            let rb = time(1024, || { black_box(mul(&a, &x, g)); }).0;
            let (tu, u) = ms(|| f.rows_of_u());
            let groups = (costs.group(f.rank(), n, 1024), costs.group(m, f.rank(), 1024));
            assert!(f.product(&u, &x, groups).transposed().rows().iter().zip(&wanted).all(|(y, w)| y == w));
            let fb = time(1024, || { black_box(f.product(&u, &x, groups)); }).0;
            println!("batch 1024: M4RM{g} {}; factors {}; gain {:.2}x", score.add(0, even[2], rb), score.add(0, even[3], fb), rb / fb);
            let many = ((total + tu) * 1e6 / (rb - fb)).floor().max(0.0) + 1.0;
            println!("break-even B=1024 {}", score.add(3, even[1], many));
            save(id, &a, Some(&f), Some(&x));
            // Whole path, single vectors, at fixed fractions of the PREDICTED break-even.
            for share in [0.25, 0.8, 1.25, 4.0] {
                let count = (share * even[0]).round() as usize;
                let i = (0..3).min_by(|i, j| (build[*i] * 1e6 + count as f64 * time1[*i]).total_cmp(&(build[*j] * 1e6 + count as f64 * time1[*j]))).unwrap();
                let (mut plain, mut ours) = (vec![], vec![]);
                for round in 0..5 {
                    plain.push(ms(|| {
                        let table = match i { 0 => None, 1 => Some(Operator::table(&a, 4)), _ => Some(Operator::table(&a, 8)) };
                        let op = table.as_ref().unwrap_or(&dense);
                        (0..count).for_each(|i| { black_box(op.apply(&xs[i % VECTORS])); });
                    }).0);
                    ours.push(ms(|| {
                        let f = Factors::find(&a, max_rank, tolerance).unwrap();
                        assert!(f.equals(&a));
                        let (_, _, back) = keep(dir, &format!("{id}-{salt}-{share}-{round}"), &f.encode());
                        let op = Operator::Factors(Factors::decode(&back).unwrap());
                        (0..count).for_each(|i| { black_box(op.apply(&xs[i % VECTORS])); });
                    }).0);
                }
                plain.sort_by(f64::total_cmp);
                ours.sort_by(f64::total_cmp);
                let ratio = plain[2] / ours[2];
                let right = (share < 1.0) == (ratio < 1.0);
                decisions.0 += usize::from(right);
                decisions.1 += 1;
                println!("whole path at {share} x predicted break-even = {count}: {:?} {:.2} ms [{:.2}, {:.2}], transformed {:.2} ms [{:.2}, {:.2}], ratio {ratio:.2}, decision {}",
                    FORMS[i], plain[2], plain[0], plain[4], ours[2], ours[0], ours[4], if right { "right" } else { "WRONG" });
            }
        }
        let names = ["batch", "single", "one-time", "break-even"];
        let (good, all) = score.0.iter().fold((0, 0), |s, c| (s.0 + c.0, s.1 + c.1));
        for (n, c) in names.iter().zip(score.0) { println!("within 20 %, {n}: {} of {}", c.0, c.1); }
        println!("within 20 %, all: {good} of {all} = {:.0} %; decisions right {} of {}; {}", 100.0 * good as f64 / all as f64, decisions.0, decisions.1, peak_kib());
    }

    pub fn main() {
        let dir = std::path::PathBuf::from(std::env::args_os().nth(1).expect("usage: avoid <new directory>"));
        std::fs::create_dir(&dir).expect("new directory");
        if std::env::args().nth(2).as_deref() == Some("batch") {
            let salt = std::env::args().nth(3).map_or(0, |s| s.parse().expect("number"));
            return batch(&dir, salt);
        }
        if std::env::args().nth(2).as_deref() == Some("validate") {
            let salt = std::env::args().nth(3).map_or(0, |s| s.parse().expect("number"));
            return validate(&dir, salt);
        }
        let (t, costs) = ms(Costs::calibrate);
        println!("calibration (once per machine): {t:.0} ms\n{costs:?}\n");
        let cases = [("h", 2048, 2048, 24, 0.0), ("i", 3072, 6144, 48, 0.0), ("j", 6144, 3072, 150, 0.0), ("k", 8192, 4096, 32, 0.0),
            ("l", 2048, 4096, 20, 5e-5), ("m", 3072, 3072, 0, 0.0), ("n", 4096, 4096, 480, 0.0)];
        let (mut good, mut all) = (0, 0);
        for (id, m, n, rank, noise) in cases {
            let mut seed = 0xc0c0_0000 + u64::from(id.as_bytes()[0]) * 104_729;
            let a = matrix(m, n, rank, noise, &mut seed);
            let xs: Vec<_> = (0..64).map(|_| random(n, &mut seed)).collect();
            println!("== {id}: {m}x{n} rank {rank} noise {noise}");
            let reference = costs.reference(m, n, MAX_BYTES);
            let (max_rank, tolerance) = (costs.max_rank(m, n, MAX_BYTES), costs.tolerance(m, n));
            let (find, factors) = ms(|| Factors::find(&a, max_rank, tolerance));
            let shape = factors.as_ref().map_or(Shape { rows: m, cols: n, rank: m.min(n), rest: 0 },
                |f| Shape { rows: m, cols: n, rank: f.rank(), rest: f.rest() });
            let chosen = if factors.is_some() { costs.select(shape, MAX_BYTES) } else { reference };
            println!("search {find:.2} ms, rank limit {max_rank}, tolerance {tolerance}, found {:?}; reference {reference:?}, chosen {chosen:?}",
                factors.as_ref().map(|f| (f.rank(), f.rest())));

            let dense = Operator::Dense(a.clone());
            let want: Vec<_> = xs.iter().map(|x| dense.apply(x)).collect();
            let (mut time, mut build) = ([f64::NAN; 4], [0.0; 4]);
            for (k, form) in FORMS.into_iter().enumerate() {
                let (b, op) = match (form, &factors) {
                    (Form::Dense, _) => (0.0, Operator::Dense(a.clone())),
                    (Form::Table4, _) => ms(|| Operator::table(&a, 4)),
                    (Form::Table8, _) => ms(|| Operator::table(&a, 8)),
                    (_, None) => continue,
                    (Form::Factors, Some(f)) => (0.0, Operator::Factors(f.clone())),
                };
                build[k] = b;
                for (x, y) in xs.iter().zip(&want) { assert_eq!(op.apply(x), *y, "{form:?}"); }
                let one = ms(|| xs.iter().for_each(|x| { black_box(op.apply(x)); })).0;
                let rounds = (20.0 / one).ceil() as usize;
                let cpu = cpu_ns();
                let wall = Instant::now();
                let mut ns: Vec<f64> = (0..SAMPLES).map(|_| {
                    let t = Instant::now();
                    for _ in 0..rounds { xs.iter().for_each(|x| { black_box(op.apply(x)); }); }
                    t.elapsed().as_nanos() as f64 / (rounds * xs.len()) as f64
                }).collect();
                let share = (cpu_ns() - cpu) / wall.elapsed().as_nanos() as f64;
                ns.sort_by(f64::total_cmp);
                time[k] = ns[SAMPLES / 2];
                let predicted = costs.apply(form, shape);
                let error = predicted / time[k] - 1.0;
                all += 1;
                good += usize::from(error.abs() <= 0.2);
                println!("{form:<12?} {:>9.0} ns [{:.0}, {:.0}]  predicted {predicted:>9.0} ({:+.0} %)  build {b:.2} ms  memory {:.2} MiB  cpu/wall {share:.2}",
                    time[k], ns[SAMPLES / 4], ns[3 * SAMPLES / 4], error * 100.0, Costs::memory(form, shape) as f64 / 1048576.0);
            }
            let base = time[0].min(time[1]).min(time[2]);
            let base_form = (0..3).find(|i| time[*i] == base).unwrap();
            let Some(f) = factors else {
                println!("no factors: cost of the vain search = {:.0} applications of the best reference\n", find * 1e6 / base);
                continue;
            };
            let (check, ok) = ms(|| f.equals(&a));
            assert!(ok);
            let bytes = f.encode();
            let raw: Vec<u8> = a.rows().iter().flat_map(|r| r.words().iter().flat_map(|w| w.to_le_bytes())).collect();
            let (store, load, back) = keep(&dir, &format!("{id}-factors"), &bytes);
            let (store_a, load_a, _) = keep(&dir, &format!("{id}-dense"), &raw);
            let (decode, again) = ms(|| Factors::decode(&back).unwrap());
            assert_eq!(again, f);
            let k = FORMS.iter().position(|x| *x == chosen).unwrap();
            println!("verify {check:.2} ms; store {store:.2}, load {:.2} ms, {} bytes; dense: store {store_a:.2}, load {load_a:.2} ms, {} bytes",
                load + decode, bytes.len(), raw.len());
            println!("speedup of {chosen:?}: {:.2}x over the best reference ({:?}), predicted {:.2}x; {:.2}x over dense",
                base / time[k], FORMS[base_form], costs.apply(reference, shape) / costs.apply(chosen, shape), time[0] / time[k]);
            // A is at hand; a reference form pays only its table. The transformed path must beat every reference form.
            let once = find + check + store + load + decode;
            if k < 3 || time[k] >= base { println!("no gain: reject\n"); continue; }
            let least = (0..3).map(|i| ((once - build[i]) * 1e6 / (time[i] - time[k])).floor().max(0.0) + 1.0).fold(1.0, f64::max);
            println!("one-time cost {once:.2} ms (search {find:.2}, verify {check:.2}, store {store:.2}, load {:.2}), break-even at {least} products",
                load + decode);
            for (part, count) in [("quarter", (least / 4.0) as usize), ("fourfold", (4.0 * least) as usize)] {
                let i = (0..3).min_by(|i, j| (build[*i] * 1e6 + count as f64 * time[*i]).total_cmp(&(build[*j] * 1e6 + count as f64 * time[*j]))).unwrap();
                // Whole path, both ways, alternating; median of five.
                let (mut plain, mut ours) = (vec![], vec![]);
                for round in 0..5 {
                    plain.push(ms(|| {
                        let table = match i { 0 => None, 1 => Some(Operator::table(&a, 4)), _ => Some(Operator::table(&a, 8)) };
                        let op = table.as_ref().unwrap_or(&dense);
                        (0..count).for_each(|i| { black_box(op.apply(&xs[i % 64])); });
                    }).0);
                    ours.push(ms(|| {
                        let f = Factors::find(&a, max_rank, tolerance).unwrap();
                        assert!(f.equals(&a));
                        let (_, _, back) = keep(&dir, &format!("{id}-{part}-{round}"), &f.encode());
                        let f = Factors::decode(&back).unwrap();
                        let op = Operator::Factors(f);
                        (0..count).for_each(|i| { black_box(op.apply(&xs[i % 64])); });
                    }).0);
                }
                plain.sort_by(f64::total_cmp);
                ours.sort_by(f64::total_cmp);
                println!("total, {part} = {count} products: {:?} {:.2} ms [{:.2}, {:.2}], transformed {:.2} ms [{:.2}, {:.2}], ratio {:.2}",
                    FORMS[i], plain[2], plain[0], plain[4], ours[2], ours[0], ours[4], plain[2] / ours[2]);
            }
            println!();
        }
        println!("predictions within 20 %: {good} of {all}");
    }
}
