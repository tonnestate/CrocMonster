//! Q1: exact computation avoidance for `y = A x` over GF(2), with all costs.
//! Usage: cargo run --release --example avoid -- <new directory>
//! Times are medians [lower, upper quartile]; every output is compared with the dense form.

fn main() {
    #[cfg(unix)]
    unix::main();
    #[cfg(not(unix))]
    eprintln!("This example needs the durable store, which exists on Unix only so far.");
}

#[cfg(unix)]
mod unix {
    use crocmonster::linear::{Costs, Factors, Form, Matrix, Operator, Shape};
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

    pub fn main() {
        let dir = std::path::PathBuf::from(std::env::args_os().nth(1).expect("usage: avoid <new directory>"));
        std::fs::create_dir(&dir).expect("new directory");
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
