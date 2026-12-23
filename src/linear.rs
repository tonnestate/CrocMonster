//! Exact evaluation of `y = A x` over GF(2) in equivalent forms, and the
//! choice between them by a calibrated cost model (CrocBounds, CrocSelect).
//!
//! `A = U V + R` moves the work to a small inner dimension; tables replace 4 or
//! 8 column operations by one lookup. Both are exact, by linearity. Tables for
//! U and V were measured as well and were always slower than U and V alone.
//! All bit arithmetic is RustedDuck's.

use rustedduck::gf2::{dynamic::BitVector, Gf2Error};
use std::hint::black_box;
use std::time::Instant;

/// Rows of an m x n matrix; every row has the same width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix {
    rows: Vec<BitVector>,
    cols: usize,
}

impl Matrix {
    pub fn new(cols: usize, rows: Vec<BitVector>) -> Result<Self, Gf2Error> {
        if rows.iter().any(|r| r.width() != cols) {
            return Err(Gf2Error::InvalidShape);
        }
        Ok(Self { rows, cols })
    }

    pub fn rows(&self) -> &[BitVector] {
        &self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn transposed(&self) -> Self {
        let mut rows = vec![BitVector::zero(self.rows.len()); self.cols];
        for (i, row) in self.rows.iter().enumerate() {
            for j in ones(row) {
                rows[j].set(i, true).expect("index in range");
            }
        }
        Self { rows, cols: self.rows.len() }
    }

    fn apply(&self, x: &BitVector) -> BitVector {
        let mut words = vec![0u64; self.rows.len().div_ceil(64)];
        for (i, row) in self.rows.iter().enumerate() {
            words[i / 64] |= u64::from(row.dot(x).expect("equal widths")) << (i % 64);
        }
        BitVector::from_words(self.rows.len(), words).expect("tail is zero")
    }
}

/// `A X` for a batch: row j of `x` holds bit j of every vector, so the result holds A times each.
/// Group after group of `group` rows of `x`: all their sums, then one lookup per row of A, so that the
/// table stays in cache (the method of M4RI, arXiv 0811.1714, without Strassen; no code taken).
pub fn mul(a: &Matrix, x: &Matrix, group: usize) -> Matrix {
    assert!(group == 4 || group == 8, "groups of 4 or 8");
    assert_eq!(a.cols, x.rows.len(), "inner dimensions");
    let width = x.cols;
    let (zero, mask) = (BitVector::zero(width), (1u64 << group) - 1);
    let mut y = vec![BitVector::zero(width); a.rows.len()];
    let mut sums = vec![BitVector::zero(width); 1 << group];
    for (c, rows) in x.rows.chunks(group).enumerate() {
        for j in 1..1usize << rows.len() {
            // ponytail: three passes, since BitVector cannot copy in place; a copy kernel saves one.
            let (low, high) = sums.split_at_mut(j);
            high[0].and_assign(&zero).expect("equal widths");
            high[0].xor_assign(&low[j & (j - 1)]).expect("equal widths");
            high[0].xor_assign(&rows[j.trailing_zeros() as usize]).expect("equal widths");
        }
        let (word, shift) = (c * group / 64, c * group % 64);
        for (y, row) in y.iter_mut().zip(&a.rows) {
            let part = row.words()[word] >> shift & mask;
            if part != 0 {
                y.xor_assign(&sums[part as usize]).expect("equal widths");
            }
        }
    }
    Matrix { rows: y, cols: width }
}

/// reduce(e_lead_k) over the basis rows, plus e_lead_k: the sum of basis rows it equals, and which ones.
fn correction(basis: &[(usize, BitVector)], k: usize, cols: usize, width: usize) -> (BitVector, BitVector) {
    let mut e = BitVector::zero(cols);
    e.set(basis[k].0, true).expect("index in range");
    let mut c = BitVector::zero(width);
    for (kk, (l, b)) in basis.iter().enumerate() {
        if e.get(*l) == Some(true) {
            e.xor_assign(b).expect("equal widths");
            flip(&mut c, kk);
        }
    }
    flip(&mut e, basis[k].0);
    (e, c)
}

fn flip(v: &mut BitVector, k: usize) {
    let bit = v.get(k) == Some(true);
    v.set(k, !bit).expect("index in range");
}

/// Whether `a + b` has at most `limit` ones; stops counting early.
fn within(a: &BitVector, b: &BitVector, limit: usize) -> bool {
    let mut count = 0;
    a.words().iter().zip(b.words()).all(|(x, y)| {
        count += (x ^ y).count_ones() as usize;
        count <= limit
    })
}

fn ones(v: &BitVector) -> impl Iterator<Item = usize> + '_ {
    v.words().iter().enumerate().flat_map(|(i, &w)| {
        std::iter::successors((w != 0).then_some(w), |w| Some(w & (w - 1)).filter(|w| *w != 0))
            .map(move |w| 64 * i + w.trailing_zeros() as usize)
    })
}

/// All sums of 4 or 8 neighbouring columns, so that this many bits of `x` cost one lookup.
#[derive(Clone, Debug)]
pub struct Table {
    sums: Vec<BitVector>,
    /// Columns per lookup: 4 or 8.
    group: usize,
    rows: usize,
    cols: usize,
}

impl Table {
    /// Takes the columns of the matrix, that is, the rows of its transpose.
    fn new(columns: &Matrix, group: usize) -> Self {
        let mut sums = Vec::with_capacity(columns.rows.len().div_ceil(group) << group);
        for group in columns.rows.chunks(group) {
            let base = sums.len();
            sums.push(BitVector::zero(columns.cols));
            for j in 1..1usize << group.len() {
                let mut sum: BitVector = sums[base + (j & (j - 1))].clone();
                sum.xor_assign(&group[j.trailing_zeros() as usize]).expect("equal widths");
                sums.push(sum);
            }
        }
        Self { sums, group, rows: columns.cols, cols: columns.rows.len() }
    }

    fn apply(&self, x: &BitVector) -> BitVector {
        let mut y = BitVector::zero(self.rows);
        let (g, mask) = (self.group, (1u64 << self.group) - 1);
        for c in 0..self.cols.div_ceil(g) {
            let part = x.words()[c * g / 64] >> (c * g % 64) & mask;
            if part != 0 {
                y.xor_assign(&self.sums[c << g | part as usize]).expect("equal widths");
            }
        }
        y
    }
}

/// `A = U V + R`: `left` holds the columns of U, `right` the rows of V, `rest` the ones of R.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Factors {
    left: Matrix,
    right: Matrix,
    rest: Vec<(u32, u32)>,
}

impl Factors {
    /// Elimination that keeps a remainder of at most `tolerance` ones as part of R.
    /// Stops with `None` as soon as the rank exceeds `max_rank`.
    ///
    /// Robust to a few flipped bits (ledger/q1_prediction.md, H64). A flip on the leading position of a
    /// basis row would make the reduction add that row wrongly and turn a light remainder into a new basis
    /// row; before adding one, the remainder is tried with each such correction, which by linearity is
    /// `reduce(e_lead) + e_lead`. A flip inside a row that became a basis row shows as a column of R shared
    /// by that row's users; the row is then moved to the end and the elimination repeated, so that a clean
    /// row is chosen instead. Every result is an exact identity whichever rows are chosen.
    pub fn find(a: &Matrix, max_rank: usize, tolerance: usize) -> Option<Self> {
        let mut defer: Vec<usize> = vec![];
        let mut later = vec![false; a.rows.len()];
        for pass in 0.. {
            let order: Vec<usize> = (0..a.rows.len()).filter(|&i| !later[i]).chain(defer.iter().copied()).collect();
            let (f, mine, source) = Self::eliminate(a, &order, max_rank, tolerance)?;
            let dirty = if pass < 3 { f.dirty_sources(&mine, &source) } else { vec![] };
            let fresh: Vec<usize> = dirty.into_iter().filter(|&i| !later[i]).collect();
            if fresh.is_empty() {
                return Some(f);
            }
            for i in fresh {
                later[i] = true;
                defer.push(i);
            }
        }
        unreachable!()
    }

    /// One elimination in the given row order. Also returns, per row of A, its basis rows (as bits),
    /// and the row of A each basis row came from.
    fn eliminate(a: &Matrix, order: &[usize], max_rank: usize, tolerance: usize) -> Option<(Self, Vec<BitVector>, Vec<usize>)> {
        let width = max_rank + 1;
        let mut basis: Vec<(usize, BitVector)> = vec![];
        // Per basis row k: reduce(e_lead_k) + e_lead_k, and the basis rows it is the sum of.
        let mut fix: Vec<(BitVector, BitVector)> = vec![];
        let mut active = false;
        let mut source = vec![];
        let mut mine = vec![BitVector::zero(width); a.rows.len()];
        let mut rest = vec![];
        for &i in order {
            let mut row = a.rows[i].clone();
            let used = &mut mine[i];
            for (k, (lead, b)) in basis.iter().enumerate() {
                if row.get(*lead) == Some(true) {
                    row.xor_assign(b).expect("equal widths");
                    flip(used, k);
                }
            }
            if row.count_ones() > tolerance as u64 && active {
                if let Some((v, c)) = fix.iter().find(|(v, _)| within(&row, v, tolerance)) {
                    row.xor_assign(v).expect("equal widths");
                    used.xor_assign(c).expect("equal widths");
                }
            }
            if row.count_ones() <= tolerance as u64 {
                rest.extend(ones(&row).map(|j| (i as u32, j as u32)));
                // The first row inside the span is the first sign of low rank; only then are corrections kept.
                // A matrix without low rank never pays for them (z: 2.4x search time otherwise, run 10).
                if !active {
                    active = true;
                    fix = (0..basis.len()).map(|k| correction(&basis, k, a.cols, width)).collect();
                }
                continue;
            }
            if basis.len() == max_rank {
                return None;
            }
            let (k, lead) = (basis.len(), row.highest().expect("not zero"));
            flip(used, k);
            basis.push((lead, row));
            source.push(i);
            if !active {
                continue;
            }
            let row = &basis[k].1;
            for (v, c) in fix.iter_mut() {
                if v.get(lead) == Some(true) {
                    v.xor_assign(row).expect("equal widths");
                    flip(c, k);
                }
            }
            fix.push(correction(&basis, k, a.cols, width));
        }
        let mut left = vec![BitVector::zero(a.rows.len()); basis.len()];
        for (i, used) in mine.iter().enumerate() {
            for k in ones(used) {
                left[k].set(i, true).expect("index in range");
            }
        }
        rest.sort_unstable();
        let f = Self {
            left: Matrix { rows: left, cols: a.rows.len() },
            right: Matrix { rows: basis.into_iter().map(|(_, b)| b).collect(), cols: a.cols },
            rest,
        };
        Some((f, mine, source))
    }

    /// Rows of A that became basis rows although a flipped bit inside them shows as a column of R
    /// shared by the rows that, written over the source rows, use them (PNP-001 T97: such an entry
    /// would otherwise be a further pivot). Empty for factors without such a column.
    fn dirty_sources(&self, mine: &[BitVector], source: &[usize]) -> Vec<usize> {
        let (m, r) = (self.left.cols, self.rank());
        let mut count = vec![0usize; self.right.cols];
        self.rest.iter().for_each(|&(_, j)| count[j as usize] += 1);
        let heavy = 8 + 4 * self.rest.len() / self.right.cols.max(1);
        let columns: Vec<usize> = (0..count.len()).filter(|&j| count[j] > heavy).collect();
        if columns.is_empty() {
            return vec![];
        }
        // Basis row k as a sum of source rows, then each row of A as a sum of source rows.
        let width = mine.first().map_or(0, BitVector::width);
        let mut expand: Vec<BitVector> = Vec::with_capacity(r);
        for k in 0..r {
            let mut e = BitVector::zero(width);
            flip(&mut e, k);
            for kk in ones(&mine[source[k]]).filter(|&kk| kk != k) {
                e.xor_assign(&expand[kk]).expect("equal widths");
            }
            expand.push(e);
        }
        let mut users = vec![BitVector::zero(m); r];
        for (i, used) in mine.iter().enumerate() {
            let mut x = BitVector::zero(width);
            for k in ones(used) {
                x.xor_assign(&expand[k]).expect("equal widths");
            }
            for k in ones(&x) {
                users[k].set(i, true).expect("index in range");
            }
        }
        let mut dirty = vec![];
        for j in columns {
            let mut carry = BitVector::zero(m);
            self.rest.iter().filter(|e| e.1 as usize == j).for_each(|e| carry.set(e.0 as usize, true).expect("index in range"));
            let best = (0..r).map(|k| {
                let mut both = users[k].clone();
                both.and_assign(&carry).expect("equal widths");
                let inter = both.count_ones() as f64;
                (inter / (users[k].count_ones() as f64 + carry.count_ones() as f64 - inter).max(1.0), k)
            }).max_by(|x, y| x.0.total_cmp(&y.0));
            if let Some((_, k)) = best.filter(|b| b.0 > 0.5) {
                dirty.push(source[k]);
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        dirty
    }

    pub fn rank(&self) -> usize {
        self.right.rows.len()
    }

    pub fn rest(&self) -> usize {
        self.rest.len()
    }

    /// Multiplies out and compares every bit; independent of how the factors were found.
    pub fn equals(&self, a: &Matrix) -> bool {
        if self.left.cols != a.rows.len() || self.right.cols != a.cols || self.left.rows.len() != self.rank() {
            return false;
        }
        let combine = self.left.transposed();
        let mut rest = self.rest.iter().peekable();
        let same = a.rows.iter().zip(&combine.rows).enumerate().all(|(i, (want, combine))| {
            let mut row = BitVector::zero(a.cols);
            for k in ones(combine) {
                row.xor_assign(&self.right.rows[k]).expect("equal widths");
            }
            while let Some((_, j)) = rest.next_if(|r| r.0 as usize == i) {
                let j = *j as usize;
                match row.get(j) {
                    Some(bit) => row.set(j, !bit).expect("index in range"),
                    None => return false,
                }
            }
            row == *want
        });
        same && rest.next().is_none()
    }

    /// Rows of V.
    pub fn rows_of_v(&self) -> &Matrix {
        &self.right
    }

    /// Rows of U, needed once before batched products.
    pub fn rows_of_u(&self) -> Matrix {
        self.left.transposed()
    }

    /// `A X = U (V X) + R X` for a batch, with the given groups for `V X` and for `U (V X)`.
    pub fn product(&self, u: &Matrix, x: &Matrix, groups: (usize, usize)) -> Matrix {
        let mut y = mul(u, &mul(&self.right, x, groups.0), groups.1);
        for &(i, j) in &self.rest {
            y.rows[i as usize].xor_assign(&x.rows[j as usize]).expect("equal widths");
        }
        y
    }

    fn add_rest(&self, x: &BitVector, y: &mut BitVector) {
        for &(i, j) in &self.rest {
            if x.get(j as usize) == Some(true) {
                let bit = y.get(i as usize).expect("index in range");
                y.set(i as usize, !bit).expect("index in range");
            }
        }
    }

    /// Little-endian: rows, columns, rank, number of rest entries, words of U and V, rest.
    pub fn encode(&self) -> Vec<u8> {
        let head = [self.left.cols, self.right.cols, self.rank(), self.rest.len()];
        let mut out: Vec<u8> = head.iter().flat_map(|n| (*n as u64).to_le_bytes()).collect();
        for row in self.left.rows.iter().chain(&self.right.rows) {
            out.extend(row.words().iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.rest.iter().flat_map(|r| [r.0.to_le_bytes(), r.1.to_le_bytes()]).flatten());
        out
    }

    /// `None` for anything that is not the encoding of well-formed factors.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let number = |i: usize| -> Option<usize> {
            usize::try_from(u64::from_le_bytes(bytes.get(8 * i..8 * i + 8)?.try_into().ok()?)).ok()
        };
        let (m, n, rank, rest) = (number(0)?, number(1)?, number(2)?, number(3)?);
        let (l, r) = (m.div_ceil(64), n.div_ceil(64));
        let words = rank.checked_mul(l.checked_add(r)?)?.checked_mul(8)?;
        if bytes.len() != words.checked_add(rest.checked_mul(8)?)?.checked_add(32)? {
            return None;
        }
        let (body, tail) = bytes[32..].split_at(words);
        let read = |bytes: &[u8], width: usize| -> Option<Matrix> {
            if width == 0 {
                return None;
            }
            let rows = bytes.chunks_exact(width.div_ceil(64) * 8).map(|row| {
                let words = row.chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().expect("8 bytes")));
                BitVector::from_words(width, words.collect()).ok()
            });
            Some(Matrix { rows: rows.collect::<Option<_>>()?, cols: width })
        };
        let (left, right) = body.split_at(rank * l * 8);
        let half = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes"));
        let rest: Vec<(u32, u32)> = tail.chunks_exact(8).map(|b| (half(&b[..4]), half(&b[4..]))).collect();
        let sorted = rest.windows(2).all(|w| w[0] < w[1]);
        let inside = rest.iter().all(|r| (r.0 as usize) < m && (r.1 as usize) < n);
        (sorted && inside).then_some(Self { left: read(left, m)?, right: read(right, n)?, rest })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Dense,
    Table4,
    Table8,
    Factors,
}

/// One matrix, ready to be applied in one of the forms.
pub enum Operator {
    Dense(Matrix),
    Table(Table),
    Factors(Factors),
}

impl Operator {
    /// Lookup table over groups of 4 or 8 columns; needs no factors.
    pub fn table(a: &Matrix, group: usize) -> Self {
        assert!(group == 4 || group == 8, "groups of 4 or 8 columns");
        Self::Table(Table::new(&a.transposed(), group))
    }

    pub fn apply(&self, x: &BitVector) -> BitVector {
        match self {
            Self::Dense(a) => a.apply(x),
            Self::Table(t) => t.apply(x),
            Self::Factors(f) => {
                let mut y = BitVector::zero(f.left.cols);
                for (u, v) in f.left.rows.iter().zip(&f.right.rows) {
                    if v.dot(x).expect("equal widths") {
                        y.xor_assign(u).expect("equal widths");
                    }
                }
                f.add_rest(x, &mut y);
                y
            }
        }
    }
}

/// Size of a matrix and, if known, of its factors.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub rest: usize,
}

const WORDS: [usize; 5] = [1, 4, 16, 64, 128];
/// 16 MiB is the size of L3 here; without it the model interpolated across that step.
// 8 MiB: between 4 and 16 MiB the cost is flat up to about 6 MiB and then linear, not linear in the
// logarithm (ledger/q1_prediction.md, H62c).
const BYTES: [usize; 6] = [16 << 10, 256 << 10, 4 << 20, 8 << 20, 16 << 20, 64 << 20];

type Grid = [[f64; WORDS.len()]; BYTES.len()];

/// Measured nanoseconds of the two kernels on this machine, per vector size and memory in use.
#[derive(Clone, Debug)]
pub struct Costs {
    dot: Grid,
    /// Like `dot`, with the result bit packed into a word as `Matrix::apply` does: the count alone predicted
    /// all 30 Dense applications of runs 10-14 too fast (ledger/q1_prediction.md, H68).
    dense: Grid,
    /// For groups of 4 and of 8 columns; the step through memory differs.
    lookup: [Grid; 2],
    /// The inner loop of `mul`: a word of a separate row of A picks a table row, added into a different output
    /// row each step. `lookup` adds into one vector in L1 and predicted all 35 batches of runs 13-19 too fast (H70).
    update: Grid,
    /// One entry of R.
    rest: f64,
    /// Unpredictable branch after each inner product of the factored form.
    branch: f64,
    /// Reading or setting one bit.
    get: f64,
    /// Copy and count of one row, per vector size; the per-row work of search and check.
    row: [f64; WORDS.len()],
    /// Setting one bit of the transpose, per one of the matrix: a table is built from the columns.
    transpose: f64,
    /// First write to fresh memory, per byte (page faults); a table is new memory.
    fresh: f64,
}

impl Costs {
    /// Takes under a minute. The result belongs to this machine and may be reused on it.
    /// Median of five complete calibrations: single calibrations of the memory-bound points differed by
    /// 40-75 % between runs on this shared machine while the measured forms varied by about 5 % (H66).
    pub fn calibrate() -> Self {
        let all: Vec<Self> = (0..5).map(|_| Self::calibrate_once()).collect();
        let mid = |f: &dyn Fn(&Self) -> f64| {
            let mut v: Vec<f64> = all.iter().map(f).collect();
            v.sort_by(f64::total_cmp);
            v[2]
        };
        let mut c = all[0].clone();
        for b in 0..BYTES.len() {
            for w in 0..WORDS.len() {
                c.dot[b][w] = mid(&|x| x.dot[b][w]);
                c.dense[b][w] = mid(&|x| x.dense[b][w]);
                c.lookup[0][b][w] = mid(&|x| x.lookup[0][b][w]);
                c.lookup[1][b][w] = mid(&|x| x.lookup[1][b][w]);
                c.update[b][w] = mid(&|x| x.update[b][w]);
            }
        }
        for w in 0..WORDS.len() {
            c.row[w] = mid(&|x| x.row[w]);
        }
        (c.rest, c.branch, c.get) = (mid(&|x| x.rest), mid(&|x| x.branch), mid(&|x| x.get));
        (c.transpose, c.fresh) = (mid(&|x| x.transpose), mid(&|x| x.fresh));
        c
    }

    fn calibrate_once() -> Self {
        let mut c = Self { dot: Default::default(), dense: Default::default(), lookup: Default::default(), update: Default::default(), rest: 0.0, branch: 0.0, get: 0.0, row: [0.0; WORDS.len()], transpose: 0.0, fresh: 0.0 };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        // The first row twice: the first pass only warms up. Two runs differed by up to 45 % in exactly
        // the row measured first, and by under 10 % elsewhere (ledger/q1_prediction.md, round 3).
        for b in std::iter::once(0).chain(0..BYTES.len()) {
            let bytes = BYTES[b];
            for (w, &words) in WORDS.iter().enumerate() {
                // Vectors carry a header and an allocation of their own.
                let count = (bytes / (words * 8 + 32)).max(256);
                let pool: Vec<_> = (0..count).map(|_| random(words * 64, &mut seed)).collect();
                let x = random(words * 64, &mut seed);
                c.dot[b][w] = best(count, || pool.iter().filter(|v| v.dot(&x).expect("equal widths")).count());
                c.dense[b][w] = best(count, || {
                    let mut out = vec![0u64; count.div_ceil(64)];
                    for (i, v) in pool.iter().enumerate() {
                        out[i / 64] |= u64::from(v.dot(&x).expect("equal widths")) << (i % 64);
                    }
                    out
                });
                // Like Table::apply: group after group, an unpredictable entry in each.
                for (g, group) in [16, 256].into_iter().enumerate() {
                    let picks: Vec<usize> = (0..count).map(|i| {
                        i % (count / group) * group + (next(&mut seed) % group as u64) as usize
                    }).collect();
                    c.lookup[g][b][w] = best(count, || {
                        let mut y = BitVector::zero(words * 64);
                        picks.iter().for_each(|&i| y.xor_assign(&pool[i]).expect("equal widths"));
                        y
                    });
                }
                let table: Vec<_> = (0..256).map(|_| random(words * 64, &mut seed)).collect();
                let picks: Vec<_> = (0..count).map(|_| random(64, &mut seed)).collect();
                let mut ys = pool.clone();
                c.update[b][w] = best(count, || {
                    for (y, p) in ys.iter_mut().zip(&picks) {
                        let part = p.words()[0] & 255;
                        if part != 0 {
                            y.xor_assign(&table[part as usize]).expect("equal widths");
                        }
                    }
                });
            }
        }
        for (w, &words) in WORDS.iter().enumerate() {
            let pool: Vec<_> = (0..256).map(|_| random(words * 64, &mut seed)).collect();
            c.row[w] = best(pool.len(), || pool.iter().map(|v| { let mut v = v.clone(); v.xor_assign(&pool[0]).expect("equal widths"); v.count_ones() }).sum::<u64>());
        }
        let square = Matrix { rows: (0..2048).map(|_| random(2048, &mut seed)).collect(), cols: 2048 };
        c.transpose = best(2048 * 1024, || square.transposed());
        c.fresh = best(64 << 20, || {
            let mut v = vec![0u8; 64 << 20];
            v.iter_mut().step_by(4096).for_each(|b| *b = 1);
            v
        });
        let bits = random(1 << 16, &mut seed);
        let at: Vec<usize> = (0..1 << 16).map(|_| (next(&mut seed) % (1 << 16)) as usize).collect();
        c.get = best(at.len(), || at.iter().filter(|&&i| bits.get(i) == Some(true)).count());
        // Patterns long enough that the processor cannot learn them.
        let mut y = BitVector::zero(4096);
        let mut f = Factors {
            left: Matrix { rows: vec![], cols: 4096 },
            right: Matrix { rows: vec![], cols: 4096 },
            rest: (0..1 << 17).map(|i| (i >> 5, (next(&mut seed) % 4096) as u32)).collect(),
        };
        let x = random(4096, &mut seed);
        c.rest = best(f.rest.len(), || f.add_rest(&x, &mut y));
        f.rest.clear();
        let rank = 48;
        f.left.rows = (0..rank).map(|_| random(4096, &mut seed)).collect();
        f.right.rows = (0..rank).map(|_| random(4096, &mut seed)).collect();
        let xs: Vec<_> = (0..256).map(|_| random(4096, &mut seed)).collect();
        let op = Operator::Factors(f);
        let step = best(rank * xs.len(), || xs.iter().map(|x| op.apply(x).words()[0]).fold(0, |a, b| a ^ b));
        let known = c.apply(Form::Factors, Shape { rows: 4096, cols: 4096, rank, rest: 0 }) / rank as f64;
        c.branch = (step - known).max(0.0);
        c
    }

    /// Predicted nanoseconds for one application.
    pub fn apply(&self, form: Form, s: Shape) -> f64 {
        let (m, n, r) = (s.rows, s.cols, s.rank);
        let dots = |count: usize, width: usize| count as f64 * at(&self.dot, width, count * bytes(width));
        let table = |rows: usize, cols: usize, group: usize| {
            let count = cols.div_ceil(group);
            count as f64 * at(&self.lookup[group / 8], rows, (count << group) * bytes(rows))
        };
        let rest = s.rest as f64 * self.rest;
        match form {
            Form::Dense => m as f64 * at(&self.dense, n, m * bytes(n)),
            Form::Table4 => table(m, n, 4),
            Form::Table8 => table(m, n, 8),
            Form::Factors => {
                dots(r, n) + r as f64 * (at(&self.lookup[0], m, r * bytes(m)) / 2.0 + self.branch) + rest
            }
        }
    }

    /// Predicted nanoseconds of `mul` for a p x q matrix and a batch of `width` vectors.
    pub fn mul(&self, p: usize, q: usize, width: usize, group: usize) -> f64 {
        let (entries, b) = ((1usize << group) - 1, bytes(width));
        let table = (entries + 1) * b;
        q.div_ceil(group) as f64 * (3.0 * entries as f64 * at(&self.lookup[1], width, table)
            + p as f64 * at(&self.update, width, table + p * b))
    }

    /// The better group for `mul`.
    pub fn group(&self, p: usize, q: usize, width: usize) -> usize {
        if self.mul(p, q, width, 4) <= self.mul(p, q, width, 8) { 4 } else { 8 }
    }

    /// Predicted nanoseconds for one batch of `width` vectors; Dense means `mul` on A.
    pub fn batch(&self, form: Form, s: Shape, width: usize) -> f64 {
        let best = |p, q| self.mul(p, q, width, self.group(p, q, width));
        match form {
            Form::Factors => best(s.rank, s.cols) + best(s.rows, s.rank)
                + s.rest as f64 * at(&self.lookup[1], width, (s.rows + s.cols) * bytes(width)),
            _ => best(s.rows, s.cols),
        }
    }

    /// Basis vectors added to the rows of A during elimination, summed over the rows.
    pub fn steps(s: Shape) -> f64 {
        let (m, r) = (s.rows as f64, s.rank.min(s.rows) as f64);
        (m * r - r * r / 2.0) / 2.0
    }

    fn row(&self, width: usize) -> f64 {
        let words = width.div_ceil(64);
        let i = WORDS.iter().position(|&w| words <= w).unwrap_or(WORDS.len() - 1).max(1);
        let (w0, w1) = (WORDS[i - 1] as f64, WORDS[i] as f64);
        self.row[i - 1] + (self.row[i] - self.row[i - 1]) * (words as f64 - w0) / (w1 - w0)
    }

    /// Predicted nanoseconds of `Factors::find` for factors of this shape. A search that gives up
    /// at rank limit L costs about `search(L+1 rows, rank L)`.
    pub fn search(&self, s: Shape) -> f64 {
        let x = Self::steps(s);
        s.rows as f64 * self.row(s.cols) + x * at(&self.lookup[0], s.cols, s.rank * bytes(s.cols)) + 2.0 * x * self.get
    }

    /// Predicted nanoseconds of `Factors::rows_of_u`: one bit set per one of U.
    pub fn rows_of_u(&self, s: Shape) -> f64 {
        (Self::steps(s) + s.rank as f64) * self.get
    }

    /// Predicted nanoseconds of `Factors::equals`.
    pub fn verify(&self, s: Shape) -> f64 {
        let x = Self::steps(s);
        s.rows as f64 * self.row(s.cols) + x * at(&self.lookup[0], s.cols, s.rank * bytes(s.cols)) + x * self.get
    }

    /// Predicted nanoseconds to build the lookup table over groups of 4 or 8 columns.
    pub fn table(&self, s: Shape, group: usize) -> f64 {
        // Transpose (about m n / 2 ones), then one row and its fresh memory per entry. Without the first and
        // the last term the build was predicted 17x too low (run 10).
        let entries = (s.cols.div_ceil(group) << group) as f64;
        (s.rows * s.cols) as f64 / 2.0 * self.transpose + entries * (self.row(s.rows) + bytes(s.rows) as f64 * self.fresh)
    }

    /// Bytes that the form keeps in memory.
    pub fn memory(form: Form, s: Shape) -> usize {
        let table = |rows: usize, cols: usize, group: usize| (cols.div_ceil(group) << group) * bytes(rows);
        match form {
            Form::Dense => s.rows * bytes(s.cols),
            Form::Table4 => table(s.rows, s.cols, 4),
            Form::Table8 => table(s.rows, s.cols, 8),
            Form::Factors => s.rank * (bytes(s.rows) + bytes(s.cols)) + s.rest * 8,
        }
    }

    /// The faster of the forms that need no factors, within the memory limit.
    pub fn reference(&self, rows: usize, cols: usize, max_bytes: usize) -> Form {
        self.pick(&[Form::Dense, Form::Table4, Form::Table8], Shape { rows, cols, rank: 0, rest: 0 }, max_bytes)
    }

    /// The fastest form for known factors, within the memory limit.
    pub fn select(&self, s: Shape, max_bytes: usize) -> Form {
        self.pick(&[Form::Dense, Form::Table4, Form::Table8, Form::Factors], s, max_bytes)
    }

    fn pick(&self, forms: &[Form], s: Shape, max_bytes: usize) -> Form {
        let fits = |f: &&Form| **f == Form::Dense || Self::memory(**f, s) <= max_bytes;
        *forms.iter().filter(fits).min_by(|a, b| self.apply(**a, s).total_cmp(&self.apply(**b, s))).expect("Dense always fits")
    }

    /// Ones per row that are cheaper as entries of R than as another basis vector.
    pub fn tolerance(&self, rows: usize, cols: usize) -> usize {
        let s = |rank| Shape { rows, cols, rank, rest: 0 };
        ((self.apply(Form::Factors, s(65)) - self.apply(Form::Factors, s(64))) / self.rest) as usize
    }

    /// Largest rank at which some factored form still beats the reference; the search may stop there.
    pub fn max_rank(&self, rows: usize, cols: usize, max_bytes: usize) -> usize {
        let limit = self.apply(self.reference(rows, cols, max_bytes), Shape { rows, cols, rank: 0, rest: 0 });
        let gains = |rank: usize| {
            let s = Shape { rows, cols, rank, rest: 0 };
            Self::memory(Form::Factors, s) <= max_bytes && self.apply(Form::Factors, s) < limit
        };
        // ponytail: steps of 8, at most 1/8 of the smaller side; bisect if larger ranks matter.
        (1..=rows.min(cols) / 64).map(|k| 8 * k).take_while(|r| gains(*r)).last().unwrap_or(0)
    }
}

fn bytes(width: usize) -> usize {
    width.div_ceil(64) * 8 + 32
}

/// Linear in the number of words, linear in the logarithm of the memory in use.
fn at(grid: &Grid, width: usize, memory: usize) -> f64 {
    let words = width.div_ceil(64) as f64;
    let i = (1..WORDS.len() - 1).find(|&i| words <= WORDS[i] as f64).unwrap_or(WORDS.len() - 1);
    let (w0, w1) = (WORDS[i - 1] as f64, WORDS[i] as f64);
    let row = |b: usize| grid[b][i - 1] + (grid[b][i] - grid[b][i - 1]) * (words - w0) / (w1 - w0);
    let k = (1..BYTES.len() - 1).find(|&k| memory <= BYTES[k]).unwrap_or(BYTES.len() - 1);
    let (m0, m1) = ((BYTES[k - 1] as f64).ln(), (BYTES[k] as f64).ln());
    let t = (((memory.max(1)) as f64).ln() - m0) / (m1 - m0);
    row(k - 1) + (row(k) - row(k - 1)) * t.clamp(0.0, 1.0)
}

/// Median nanoseconds per item over seven samples of at least two milliseconds.
fn best<T>(items: usize, mut f: impl FnMut() -> T) -> f64 {
    let mut samples = [0.0; 7];
    for s in &mut samples {
        let (clock, mut calls) = (Instant::now(), 0);
        while calls == 0 || clock.elapsed().as_micros() < 2000 {
            black_box(f());
            calls += 1;
        }
        *s = clock.elapsed().as_nanos() as f64 / (calls * items) as f64;
    }
    samples.sort_by(f64::total_cmp);
    samples[3]
}

fn next(seed: &mut u64) -> u64 {
    // splitmix64. A generator that is linear over GF(2) would only give matrices of low rank.
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ z >> 31
}

fn random(width: usize, seed: &mut u64) -> BitVector {
    BitVector::from_words(width, (0..width / 64).map(|_| next(seed)).collect()).expect("whole words")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits from a product of the given rank, plus `flips` changed bits; any width.
    fn sample(m: usize, n: usize, rank: usize, flips: usize, seed: &mut u64) -> Matrix {
        let bits = |width: usize, seed: &mut u64| {
            let mut v = BitVector::zero(width);
            (0..width).for_each(|j| v.set(j, next(seed) >> 40 & 1 != 0).unwrap());
            v
        };
        let v: Vec<_> = (0..rank).map(|_| bits(n, seed)).collect();
        let mut rows: Vec<_> = (0..m).map(|_| {
            let mut row = BitVector::zero(n);
            v.iter().for_each(|v| if next(seed) >> 40 & 1 != 0 { row.xor_assign(v).unwrap() });
            row
        }).collect();
        for _ in 0..flips {
            let (i, j) = (next(seed) as usize % m, next(seed) as usize % n);
            let bit = rows[i].get(j).unwrap();
            rows[i].set(j, !bit).unwrap();
        }
        Matrix::new(n, rows).unwrap()
    }

    /// Reference by definition, one bit at a time.
    fn naive(a: &Matrix, x: &BitVector) -> BitVector {
        let mut y = BitVector::zero(a.rows.len());
        for i in 0..a.rows.len() {
            let ones = (0..a.cols).filter(|&j| a.rows[i].get(j).unwrap() && x.get(j).unwrap()).count();
            y.set(i, ones % 2 == 1).unwrap();
        }
        y
    }

    #[test]
    fn all_forms_give_the_defined_product() {
        let mut seed = 7;
        for (m, n, rank, flips) in [(1, 1, 1, 0), (63, 65, 3, 0), (130, 77, 9, 5), (64, 200, 0, 3), (200, 129, 17, 9)] {
            let a = sample(m, n, rank, flips, &mut seed);
            let f = Factors::find(&a, m.min(n), 4).unwrap();
            assert!(f.equals(&a));
            assert_eq!(Factors::decode(&f.encode()).unwrap(), f);
            let forms = [Operator::Dense(a.clone()), Operator::table(&a, 4), Operator::table(&a, 8),
                Operator::Factors(f)];
            for k in 0..n + 20 {
                // Every unit vector, then random ones.
                let mut x = BitVector::zero(n);
                if k < n { x.set(k, true).unwrap(); } else { (0..n).for_each(|j| x.set(j, next(&mut seed) >> 40 & 1 != 0).unwrap()); }
                let want = naive(&a, &x);
                forms.iter().for_each(|f| assert_eq!(f.apply(&x), want));
            }
        }
    }

    #[test]
    fn batched_products_equal_the_definition() {
        let mut seed = 17;
        for (m, n, rank, flips, batch) in [(1, 1, 1, 0, 1), (63, 65, 3, 2, 70), (130, 77, 9, 5, 129), (200, 129, 17, 9, 64)] {
            let a = sample(m, n, rank, flips, &mut seed);
            let f = Factors::find(&a, m.min(n), 4).unwrap();
            let x = sample(n, batch, n.min(batch), 0, &mut seed);
            let vectors = x.transposed();
            let want: Vec<_> = vectors.rows.iter().map(|v| naive(&a, v)).collect();
            let u = f.rows_of_u();
            for y in [mul(&a, &x, 4), mul(&a, &x, 8), f.product(&u, &x, (4, 8)), f.product(&u, &x, (8, 4))] {
                assert_eq!(y.transposed().rows, want);
            }
        }
    }

    #[test]
    fn wrong_factors_and_bytes_are_rejected() {
        let mut seed = 11;
        let a = sample(96, 128, 8, 4, &mut seed);
        let f = Factors::find(&a, 40, 4).unwrap();
        let bytes = f.encode();
        assert!(Factors::decode(&bytes[..bytes.len() - 1]).is_none());
        for at in [32, 32 + f.rank() * 16 + 3, bytes.len() - 4] {
            let mut bad = bytes.clone();
            bad[at] ^= 1;
            assert!(!Factors::decode(&bad).is_some_and(|f| f.equals(&a)), "byte {at}");
        }
        let mut other = a.clone();
        let bit = other.rows[95].get(127).unwrap();
        other.rows[95].set(127, !bit).unwrap();
        assert!(!f.equals(&other));
    }

    #[test]
    fn flipped_bits_do_not_raise_the_rank() {
        // ledger/q1_prediction.md, H64: before, 8 of 100 such matrices kept rank 16 (Python prototype).
        let (mut kept, mut high) = (0, 0);
        for k in 0..20 {
            let a = sample(256, 256, 16, 40, &mut (900 + k));
            let f = Factors::find(&a, 32, 12).unwrap();
            assert!(f.equals(&a));
            kept += usize::from(f.rank() == 16);
            high += usize::from(f.rest() > 120);
        }
        assert!(kept >= 18 && high <= 1, "kept {kept} high {high}");
    }

    #[test]
    fn the_search_stops_without_low_rank() {
        let a = sample(256, 256, 256, 0, &mut 13);
        assert!(Factors::find(&a, 32, 4).is_none());
    }
}
