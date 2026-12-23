//! CrocAtlas: hierarchical coordinate addresses for existing symbols.
//!
//! A map assigns grid points to symbol revisions. The Morton code of a point
//! is its address; every code prefix is a cell, so coarse regions and fine
//! cells need no extra structure. The addresses of a map form one sorted
//! index in the store, read on demand. Coordinates only propose candidates:
//! they are neither identity nor evidence.

use crate::runs::{BATCH, Corrupt, Index, Range, Record};
use crate::symbol::{hex, is_segment, segment_key, Object, SEGMENT};
use rustedduck::version::{CommitId, ObjectKey, ObjectKind, Revision, VersionDigest, VersionStore};
use std::collections::{BTreeMap, BinaryHeap};

pub const MAX_DIMS: usize = 8;

/// Versioned coordinate system. A changed definition needs a new name.
#[derive(Clone, Debug, PartialEq)]
pub struct Map {
    pub name: String,
    /// How coordinates are derived from content, including its version.
    pub mapping: String,
    /// True only if the mapping is an exact property of the object.
    pub exact: bool,
    /// Lower and upper bound of each axis.
    pub domain: Vec<(f64, f64)>,
    /// Precision: grid steps per axis are 2^bits.
    pub bits: u32,
    /// Length of the code prefix that named a region object in the first
    /// storage format. Kept because it is part of stored definitions.
    pub region_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidMap,
    /// Wrong number of coordinates, not a number, or outside the domain.
    InvalidPoint,
    /// Stored bytes are not a valid region or map.
    Corrupt,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidMap => "invalid map definition",
            Error::InvalidPoint => "point does not fit the map",
            Error::Corrupt => "stored map data is invalid",
        })
    }
}
impl std::error::Error for Error {}
impl From<Corrupt> for Error {
    fn from(_: Corrupt) -> Self {
        Error::Corrupt
    }
}

type Grid = [u32; MAX_DIMS];

/// Interleaves the coordinate bits, highest bits first, axis 0 first.
pub fn morton(point: &[u32], bits: u32) -> u128 {
    let mut code = 0;
    for bit in (0..bits).rev() {
        for &x in point {
            code = code << 1 | u128::from(x >> bit & 1);
        }
    }
    code
}

/// Bit j of a byte in byte j of a word.
const SPREAD: [u64; 256] = {
    let mut table = [0; 256];
    let mut value = 0;
    while value < 256 {
        let mut bit = 0;
        while bit < 8 {
            table[value] |= ((value >> bit & 1) as u64) << (8 * bit);
            bit += 1;
        }
        value += 1;
    }
    table
};

/// Inverse of [`morton`]; `bits` levels of `dims` interleaved bits, eight
/// levels at a time.
fn unmorton(code: u128, dims: usize, bits: u32) -> Grid {
    let mut grid = [0; MAX_DIMS];
    let mut left = bits as usize;
    while left > 0 {
        let levels = (left - 1) % 8 + 1;
        let mut lanes = 0;
        for _ in 0..levels {
            left -= 1;
            lanes = lanes << 1 | SPREAD[(code >> (left * dims)) as usize & ((1 << dims) - 1)];
        }
        for (axis, x) in grid[..dims].iter_mut().enumerate() {
            *x = *x << levels | (lanes >> (8 * (dims - 1 - axis))) as u32 & 0xff;
        }
    }
    grid
}

impl Map {
    pub fn validate(&self) -> Result<(), Error> {
        let total = self.domain.len() as u32 * self.bits;
        let ok = (1..=MAX_DIMS).contains(&self.domain.len())
            && (1..=32).contains(&self.bits)
            && total <= 128
            && self.region_bits <= total.min(16)
            && !self.name.is_empty()
            // ':' separates map name and region in stored keys.
            && !self.name.contains(':')
            && self.domain.iter().all(|(a, b)| a < b && (b - a).is_finite());
        ok.then_some(()).ok_or(Error::InvalidMap)
    }

    fn code_bits(&self) -> u32 {
        self.domain.len() as u32 * self.bits
    }

    fn code_bytes(&self) -> usize {
        self.code_bits().div_ceil(8) as usize
    }

    /// Grid point of real coordinates; values outside the domain are refused.
    pub fn quantize(&self, point: &[f64]) -> Result<Vec<u32>, Error> {
        if point.len() != self.domain.len() {
            return Err(Error::InvalidPoint);
        }
        let steps = (1u64 << self.bits) as f64;
        point
            .iter()
            .zip(&self.domain)
            .map(|(&x, &(low, high))| {
                if !(low..=high).contains(&x) {
                    return Err(Error::InvalidPoint);
                }
                // The upper bound belongs to the last step.
                Ok(((x - low) / (high - low) * steps).min(steps - 1.0) as u32)
            })
            .collect()
    }

    pub(crate) fn key(&self) -> ObjectKey {
        ObjectKey::new(ObjectKind::State, format!("croc:map:{}", self.name))
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = b"crocmap1".to_vec();
        out.extend([self.exact as u8, self.bits as u8, self.region_bits as u8, self.domain.len() as u8]);
        for (a, b) in &self.domain {
            out.extend(a.to_le_bytes());
            out.extend(b.to_le_bytes());
        }
        out.extend(self.mapping.as_bytes());
        out
    }

    /// Reads the definition of a stored map.
    pub fn load(store: &VersionStore, at: CommitId, name: &str) -> Result<Option<Self>, Error> {
        let key = ObjectKey::new(ObjectKind::State, format!("croc:map:{name}"));
        let Ok(Some(bytes)) = store.get(at, &key) else { return Ok(None) };
        let parse = || {
            let rest = bytes.strip_prefix(b"crocmap1")?;
            let (head, rest) = rest.split_at_checked(4)?;
            let (domain, mapping) = rest.split_at_checked(head[3] as usize * 16)?;
            let real = |b: &[u8]| f64::from_le_bytes(b.try_into().expect("8 bytes"));
            Some(Self {
                name: name.to_owned(),
                mapping: std::str::from_utf8(mapping).ok()?.to_owned(),
                exact: head[0] != 0,
                domain: domain.chunks_exact(16).map(|c| (real(&c[..8]), real(&c[8..]))).collect(),
                bits: head[1].into(),
                region_bits: head[2].into(),
            })
        };
        let map = parse().ok_or(Error::Corrupt)?;
        map.validate().map_err(|_| Error::Corrupt)?;
        Ok(Some(map))
    }

    /// Name of the index with the addresses of this map.
    pub(crate) fn index(&self) -> String {
        format!("atlas:{}", self.name)
    }

    /// Second index of those records whose symbol is not a segment. Only
    /// they can become stale.
    pub(crate) fn pinned(&self) -> String {
        format!("pinned:{}", self.name)
    }

    /// Index record of an address, and the object it refers to unless the
    /// symbol is a segment.
    pub(crate) fn posting(&self, code: u128, revision: &Revision) -> (Record, Option<Object>) {
        let mut record = [0; 49];
        record[..16].copy_from_slice(&self.packed(code).to_be_bytes());
        if is_segment(&revision.key) && revision.key == segment_key(&revision.digest) {
            record[17..].copy_from_slice(&revision.digest);
            return (record, None);
        }
        let mut pin = vec![kind_tag(revision.key.kind)];
        pin.extend(revision.digest);
        pin.extend(revision.key.name.as_bytes());
        record[16] = 1;
        record[17..].copy_from_slice(blake3::hash(&pin).as_bytes());
        (record, Some((pin_key(&record), pin)))
    }

    /// A code aligned to the left, so that prefixes compare as bytes.
    fn packed(&self, code: u128) -> u128 {
        code.checked_shl(128 - self.code_bits()).unwrap_or(code)
    }

    /// Postings of a region object of the first storage format: code, kind,
    /// name length, name, digest. Length 0xFFFF marks a segment, whose name is
    /// its digest. False if the bytes are invalid.
    pub(crate) fn decode_region<E>(
        &self,
        mut bytes: &[u8],
        mut f: impl FnMut(u128, Revision) -> Result<(), E>,
    ) -> Result<bool, E> {
        while !bytes.is_empty() {
            let one = || {
                let (head, rest) = bytes.split_at_checked(self.code_bytes() + 3)?;
                let (code, tail) = head.split_at(self.code_bytes());
                let code = code.iter().fold(0u128, |c, &b| c << 8 | u128::from(b));
                let kind = *KINDS.get(tail[0] as usize)?;
                let len = u16::from_le_bytes([tail[1], tail[2]]);
                let stored = if len == u16::MAX { 0 } else { len as usize };
                let (name, rest) = rest.split_at_checked(stored)?;
                let (digest, rest) = rest.split_at_checked(32)?;
                let digest: VersionDigest = digest.try_into().ok()?;
                let name = match len {
                    u16::MAX => format!("{SEGMENT}{}", hex(&digest)),
                    _ => std::str::from_utf8(name).ok()?.to_owned(),
                };
                Some((code, Revision { key: ObjectKey::new(kind, name), digest }, rest))
            };
            let Some((code, revision, rest)) = one() else { return Ok(false) };
            f(code, revision)?;
            bytes = rest;
        }
        Ok(true)
    }
}

/// Object that names the exact revision behind a posting.
fn pin_key(record: &Record) -> ObjectKey {
    ObjectKey::new(ObjectKind::State, format!("croc:pin:{}", hex(&record[17..])))
}

/// Approximate reference mapping: a signed random projection of the word
/// counts onto eight axes. It needs no model and is deterministic, but eight
/// axes preserve word similarity only roughly. Use it to propose candidates.
pub fn lexical_map() -> Map {
    Map {
        name: "lexical-v1".into(),
        mapping: "blake3 signed projection of lowercase words, 8 axes, x/(1+|x|), v1".into(),
        exact: false,
        domain: vec![(-1.0, 1.0); MAX_DIMS],
        bits: 16,
        region_bits: 8,
    }
}

/// Counts of the words in a text: lowercase runs of letters and digits.
pub fn words(text: &[u8]) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for word in String::from_utf8_lossy(text).split(|c: char| !c.is_alphanumeric()) {
        if word.len() > 2 {
            *counts.entry(word.to_lowercase()).or_default() += 1;
        }
    }
    counts
}

/// Coordinates of a text in [`lexical_map`].
pub fn lexical_point(text: &[u8]) -> [f64; MAX_DIMS] {
    let counts = words(text);
    let norm = counts.values().map(|&c| f64::from(c).powi(2)).sum::<f64>().sqrt().max(1.0);
    let mut point = [0.0; MAX_DIMS];
    for (word, count) in counts {
        let signs = blake3::hash(word.as_bytes()).as_bytes()[0];
        for (i, x) in point.iter_mut().enumerate() {
            *x += if signs >> i & 1 == 0 { f64::from(count) } else { -f64::from(count) };
        }
    }
    point.map(|x| x / norm / (1.0 + (x / norm).abs()))
}

/// Only these kinds are symbols or documents and can be placed.
const KINDS: [ObjectKind; 5] = [
    ObjectKind::Source,
    ObjectKind::Fact,
    ObjectKind::Constraint,
    ObjectKind::Procedure,
    ObjectKind::State,
];

fn kind_tag(kind: ObjectKind) -> u8 {
    KINDS.iter().position(|&k| k == kind).expect("checked by Batch::place") as u8
}

pub(crate) fn placeable(key: &ObjectKey) -> bool {
    KINDS.contains(&key.kind) && key.name.len() < u16::MAX as usize
}

/// A symbol near the query. Squared distance in grid steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub revision: Revision,
    pub distance: u128,
}

/// The addresses of one map at one commit, read on demand.
#[derive(Debug)]
pub struct Atlas<'a> {
    map: Map,
    store: &'a VersionStore,
    at: CommitId,
    index: Index<'a>,
}

/// A code prefix, its corner points and its part of every run.
#[derive(Debug)]
struct Cell {
    level: u32,
    code: u128,
    low: Grid,
    high: Grid,
    ranges: Vec<Range>,
}

const LEAF: u64 = 32;
/// Candidates of a search that are read at the same time.
const TOGETHER: usize = 16;

impl<'a> Atlas<'a> {
    pub fn load(store: &'a VersionStore, at: CommitId, map: Map) -> Result<Self, Error> {
        let index = Index::load(store, at, &map.index())?;
        Ok(Self { map, store, at, index })
    }

    pub fn map(&self) -> &Map {
        &self.map
    }

    /// The symbol revision a posting was made for.
    fn revision(&self, record: &Record) -> Result<Revision, Error> {
        let digest: VersionDigest = record[17..].try_into().expect("32 bytes");
        if record[16] == 0 {
            return Ok(Revision { key: segment_key(&digest), digest });
        }
        let pin = self.store.get(self.at, &pin_key(record)).ok().flatten().ok_or(Error::Corrupt)?;
        let parse = || {
            let (head, name) = pin.split_at_checked(33)?;
            let key = ObjectKey::new(*KINDS.get(head[0] as usize)?, std::str::from_utf8(name).ok()?);
            Some(Revision { key, digest: head[1..].try_into().ok()? })
        };
        parse().ok_or(Error::Corrupt)
    }

    /// The current ones among the symbols of some records. A segment never
    /// changes and is stored in the same transaction as its address, so
    /// there is nothing to look up for it.
    fn current(&self, records: &[Record]) -> Result<Vec<Option<Revision>>, Error> {
        let pins: Vec<_> = records.iter().filter(|r| r[16] != 0).map(pin_key).collect();
        let _ = self.store.prefetch(self.at, &pins, true);
        let revisions = records.iter().map(|r| self.revision(r)).collect::<Result<Vec<_>, _>>()?;
        if !pins.is_empty() {
            let named = records.iter().zip(&revisions).filter(|r| r.0[16] != 0);
            let keys: Vec<_> = named.map(|r| r.1.key.clone()).collect();
            let _ = self.store.prefetch(self.at, &keys, false);
        }
        let current = |(r, revision): (&Record, Revision)| (r[16] == 0 || self.is_current(&revision)).then_some(revision);
        Ok(records.iter().zip(revisions).map(current).collect())
    }

    fn is_current(&self, revision: &Revision) -> bool {
        self.store.revision(self.at, &revision.key).is_ok_and(|now| now == *revision)
    }

    /// Number of addresses whose symbol is current, and of those whose symbol
    /// has changed or disappeared; no query returns the latter. The total is
    /// kept by every transaction, and only symbols that are not segments are
    /// checked.
    pub fn count(&self) -> Result<(usize, usize), Error> {
        let pinned = Index::load(self.store, self.at, &self.map.pinned())?;
        let (mut stale, mut all) = (0, pinned.merged(&pinned.all())?);
        loop {
            let records = all.batch(BATCH)?;
            if records.is_empty() {
                return Ok((self.index.len() as usize - stale, stale));
            }
            stale += self.current(&records)?.iter().filter(|r| r.is_none()).count();
        }
    }

    fn root(&self) -> Cell {
        let mut high = [0; MAX_DIMS];
        high[..self.map.domain.len()].fill((u64::MAX >> (64 - self.map.bits)) as u32);
        Cell { level: 0, code: 0, low: [0; MAX_DIMS], high, ranges: self.index.all() }
    }

    /// Halves a cell along the next axis. An empty half has no ranges.
    fn split(&self, cell: Cell) -> Result<[Cell; 2], Error> {
        let dims = self.map.domain.len();
        let (axis, bit) = (cell.level as usize % dims, self.map.bits - 1 - cell.level / dims as u32);
        let level = cell.level + 1;
        let code = cell.code | 1 << (128 - level);
        let (mut left, mut right) = (vec![], Vec::with_capacity(cell.ranges.len()));
        for (run, start, end) in cell.ranges {
            let middle = self.index.bound((run, start, end), &code.to_be_bytes(), false)?;
            if start < middle {
                left.push((run, start, middle));
            }
            if middle < end {
                right.push((run, middle, end));
            }
        }
        let (mut high, mut low) = (cell.high, cell.low);
        high[axis] &= !(1 << bit);
        low[axis] |= 1 << bit;
        Ok([
            Cell { level, code: cell.code, low: cell.low, high, ranges: left },
            Cell { level, code, low, high: cell.high, ranges: right },
        ])
    }

    fn is_leaf(&self, cell: &Cell) -> bool {
        cell.level == self.map.code_bits() || cell.ranges.iter().map(|r| r.2 - r.1).sum::<u64>() <= LEAF
    }

    fn grid(&self, record: &Record) -> Grid {
        let code = u128::from_be_bytes(record[..16].try_into().expect("16 bytes"));
        unmorton(code.checked_shr(128 - self.map.code_bits()).unwrap_or(code), self.map.domain.len(), self.map.bits)
    }

    /// Visits all current symbols inside the closed grid box, in address
    /// order, until `f` returns false.
    pub fn within(&self, low: &[u32], high: &[u32], mut f: impl FnMut(Revision) -> bool) -> Result<(), Error> {
        let dims = self.map.domain.len();
        if low.len() != dims || high.len() != dims {
            return Err(Error::InvalidPoint);
        }
        let mut stack = vec![self.root()];
        while let Some(c) = stack.pop() {
            if (0..dims).any(|i| c.high[i] < low[i] || high[i] < c.low[i]) {
                continue;
            }
            let whole = (0..dims).all(|i| low[i] <= c.low[i] && c.high[i] <= high[i]);
            if whole || self.is_leaf(&c) {
                let mut part = self.index.merged(&c.ranges)?;
                loop {
                    let mut records = part.batch(BATCH)?;
                    if records.is_empty() {
                        break;
                    }
                    records.retain(|r| {
                        let point = self.grid(r);
                        whole || (0..dims).all(|i| (low[i]..=high[i]).contains(&point[i]))
                    });
                    if !self.current(&records)?.into_iter().flatten().all(&mut f) {
                        return Ok(());
                    }
                }
            } else {
                let [left, right] = self.split(c)?;
                stack.extend([right, left]);
            }
        }
        Ok(())
    }

    fn distance(a: &Grid, low: &Grid, high: &Grid) -> u128 {
        (0..MAX_DIMS)
            .map(|i| {
                let d = u64::from(low[i].saturating_sub(a[i]).max(a[i].saturating_sub(high[i])));
                u128::from(d * d)
            })
            .sum()
    }

    /// The `k` nearest current symbols by Euclidean distance on the grid.
    /// Exact for the stored grid points; ties are resolved by address and key.
    pub fn nearest(&self, point: &[f64], k: usize) -> Result<Vec<Hit>, Error> {
        self.nearest_where(point, k, |_| Ok(true))
    }

    /// The `k` nearest among the current symbols that `accept` agrees to. It is
    /// asked only about symbols that are closer than the best found so far.
    pub fn nearest_where<E: From<Error>>(
        &self,
        point: &[f64],
        k: usize,
        mut accept: impl FnMut(&Revision) -> Result<bool, E>,
    ) -> Result<Vec<Hit>, E> {
        let mut query = [0; MAX_DIMS];
        query[..self.map.domain.len()].copy_from_slice(&self.map.quantize(point)?);
        // The closer half first. The stack holds one cell per level at most.
        let mut stack = vec![(0, self.root())];
        // The k smallest by distance, address, key; the worst on top.
        let mut best = BinaryHeap::<(u128, [u8; 16], ObjectKey, VersionDigest)>::new();
        while let Some((distance, cell)) = stack.pop() {
            if k == 0 || best.len() == k && distance > best.peek().expect("k > 0").0 {
                continue;
            }
            if !self.is_leaf(&cell) {
                let mut parts = self.split(cell)?.map(|c| (Self::distance(&query, &c.low, &c.high), c));
                if parts[0].0 <= parts[1].0 {
                    parts.reverse();
                }
                stack.extend(parts.into_iter().filter(|p| !p.1.ranges.is_empty()));
                continue;
            }
            let mut part = self.index.merged(&cell.ranges).map_err(Error::from)?;
            loop {
                let mut records = part.batch(BATCH).map_err(Error::from)?;
                if records.is_empty() {
                    break;
                }
                // The nearest first: they rule out the others unread.
                let place = |r: &Record| {
                    let at = self.grid(r);
                    (Self::distance(&query, &at, &at), <[u8; 16]>::try_from(&r[..16]).expect("16 bytes"))
                };
                records.sort_by_cached_key(place);
                for records in records.chunks(TOGETHER) {
                    let beyond = |w: &(u128, [u8; 16], _, _)| place(&records[0]) > (w.0, w.1);
                    if best.len() == k && best.peek().is_some_and(beyond) {
                        break;
                    }
                    for (record, revision) in records.iter().zip(self.current(records)?) {
                        let Some(revision) = revision else { continue };
                        let place = place(record);
                        let hit = (place.0, place.1, revision.key.clone(), revision.digest);
                        let full = best.len() == k;
                        if full && best.peek().is_some_and(|w| hit > *w) || !accept(&revision)? {
                            continue;
                        }
                        if full {
                            best.pop();
                        }
                        best.push(hit);
                    }
                }
            }
        }
        let hit = |(distance, _, key, digest)| Hit { revision: Revision { key, digest }, distance };
        Ok(best.into_sorted_vec().into_iter().map(hit).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(dims: usize, bits: u32) -> Map {
        let side = (1u64 << bits) as f64;
        Map {
            name: "test".into(),
            mapping: "given".into(),
            exact: true,
            domain: vec![(0.0, side); dims],
            bits,
            region_bits: (dims as u32 * bits).min(4),
        }
    }

    fn random(state: &mut u64) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 32) as u32
    }

    /// Segments and named symbols of two kinds in turn.
    fn object(n: usize) -> Object {
        let bytes = n.to_string().into_bytes();
        let key = match n % 3 {
            0 => segment_key(&VersionStore::payload_digest(&bytes)),
            1 => ObjectKey::new(ObjectKind::Fact, format!("p{n}")),
            _ => ObjectKey::new(ObjectKind::Source, format!("croc:sym:{n}")),
        };
        (key, bytes)
    }

    fn revision(n: usize) -> Revision {
        let (key, bytes) = object(n);
        Revision::from_payload(key, &bytes).unwrap()
    }

    /// A store with every object and its address, written in several steps.
    fn build(m: &Map, codes: &[u128]) -> (VersionStore, CommitId) {
        use rustedduck::version::Edit;
        let mut store = VersionStore::new();
        let mut at = store.genesis();
        let all: Vec<usize> = (0..codes.len()).collect();
        for part in all.chunks(170) {
            let mut edits = vec![];
            let mut records = vec![];
            for &n in part {
                let (record, pin) = m.posting(codes[n], &revision(n));
                records.push(record);
                edits.extend([Some(object(n)), pin].into_iter().flatten().map(|(k, b)| Edit::Put(k, b)));
            }
            store.commit("main", at, edits, "").unwrap();
            let pinned = records.iter().filter(|r| r[16] != 0).copied().collect();
            crate::runs::tests::change(&mut store, &m.pinned(), |w| w.append(pinned).unwrap());
            at = crate::runs::tests::change(&mut store, &m.index(), |w| w.append(records).unwrap());
        }
        (store, at)
    }

    /// Independent reference: string of binary digits, taken axis by axis.
    fn reference(point: &[u32], bits: u32) -> u128 {
        let digits: Vec<Vec<char>> =
            point.iter().map(|x| format!("{x:0w$b}", w = bits as usize).chars().collect()).collect();
        let text: String = (0..bits as usize).flat_map(|i| digits.iter().map(move |d| d[i])).collect();
        u128::from_str_radix(&text, 2).unwrap()
    }

    #[test]
    fn morton_matches_reference_and_inverts() {
        assert_eq!(morton(&[0b11, 0b00], 2), 0b1010);
        let mut s = 1;
        for (dims, bits) in [(1, 1), (1, 32), (2, 5), (3, 21), (4, 32), (5, 8), (7, 9), (8, 16)] {
            for _ in 0..200 {
                let p: Vec<u32> = (0..dims).map(|_| random(&mut s) >> (32 - bits)).collect();
                let code = morton(&p, bits);
                assert_eq!(code, reference(&p, bits));
                assert_eq!(unmorton(code, dims, bits)[..dims], p);
            }
        }
    }

    #[test]
    fn queries_equal_brute_force() {
        let mut s = 7;
        for (dims, bits, count) in [(1, 32, 300), (2, 3, 400), (2, 16, 900), (4, 16, 900), (8, 16, 300), (3, 9, 0)] {
            let m = map(dims, bits);
            // Every second point lies in one corner, so the data is skewed.
            let coordinate = |s: &mut u64, n: usize| {
                let x = random(s) >> (32 - bits);
                if n % 2 == 0 { x } else { x >> (bits / 2) }
            };
            let points: Vec<Vec<u32>> =
                (0..count).map(|n| (0..dims).map(|_| coordinate(&mut s, n)).collect()).collect();
            let codes: Vec<u128> = points.iter().map(|p| morton(p, bits)).collect();
            let (store, at) = build(&m, &codes);
            let atlas = Atlas::load(&store, at, m).unwrap();
            assert_eq!(atlas.count(), Ok((count, 0)));
            let mut walked = 0;
            let mut all = atlas.index.merged(&atlas.index.all()).unwrap();
            while all.next().unwrap().is_some() {
                walked += 1;
            }
            assert_eq!(walked, count);
            let numbers: BTreeMap<ObjectKey, usize> = (0..count).map(|n| (revision(n).key, n)).collect();
            for round in 0..40 {
                let (a, b): (Vec<u32>, Vec<u32>) = (0..dims)
                    .map(|_| (coordinate(&mut s, round), coordinate(&mut s, round)))
                    .map(|(x, y)| (x.min(y), x.max(y)))
                    .unzip();
                let mut found = vec![];
                atlas.within(&a, &b, |r| {
                    found.push(r);
                    true
                })
                .unwrap();
                assert!(found.is_sorted_by_key(|r| codes[numbers[&r.key]]));
                let mut found: Vec<_> = found.into_iter().map(|r| r.key).collect();
                found.sort();
                let mut expected: Vec<_> = (0..count)
                    .filter(|&n| (0..dims).all(|i| (a[i]..=b[i]).contains(&points[n][i])))
                    .map(|n| revision(n).key)
                    .collect();
                expected.sort();
                assert_eq!(found, expected);

                let query: Vec<f64> = a.iter().map(|&x| x.into()).collect();
                let mut distances: Vec<(u128, u128, ObjectKey)> = (0..count)
                    .map(|n| {
                        let d = (0..dims).map(|i| u128::from(a[i].abs_diff(points[n][i])).pow(2)).sum();
                        (d, morton(&points[n], bits), revision(n).key)
                    })
                    .collect();
                distances.sort();
                for k in [0, 1, 10, 1000] {
                    let hits = atlas.nearest(&query, k).unwrap();
                    let found: Vec<_> = hits.iter().map(|h| (h.distance, &h.revision.key)).collect();
                    let expected: Vec<_> = distances.iter().take(k).map(|d| (d.0, &d.2)).collect();
                    assert_eq!(found, expected, "dims {dims} k {k}");
                    // A filter gives the nearest of those that pass it.
                    let facts = |r: &Revision| Ok::<_, Error>(r.key.kind == ObjectKind::Fact);
                    let hits = atlas.nearest_where(&query, k, facts).unwrap();
                    let found: Vec<_> = hits.iter().map(|h| (h.distance, &h.revision.key)).collect();
                    let expected: Vec<_> =
                        distances.iter().filter(|d| d.2.kind == ObjectKind::Fact).take(k).map(|d| (d.0, &d.2)).collect();
                    assert_eq!(found, expected, "filtered, dims {dims} k {k}");
                }
            }
        }
    }

    #[test]
    fn invalid_maps_points_and_bytes_are_refused() {
        let m = map(2, 16);
        assert_eq!(m.validate(), Ok(()));
        for bad in [
            Map { bits: 0, ..m.clone() },
            Map { bits: 33, ..m.clone() },
            Map { region_bits: 17, ..m.clone() },
            Map { name: "a:b".into(), ..m.clone() },
            Map { domain: vec![], ..m.clone() },
            Map { domain: vec![(0.0, 1.0); 9], ..m.clone() },
            Map { domain: vec![(1.0, 1.0); 2], ..m.clone() },
            Map { domain: vec![(f64::NAN, 1.0); 2], ..m.clone() },
        ] {
            assert_eq!(bad.validate(), Err(Error::InvalidMap), "{bad:?}");
        }
        assert_eq!(m.quantize(&[0.0, 65536.0]), Ok(vec![0, 65535]));
        for bad in [&[1.0][..], &[f64::NAN, 1.0], &[-0.1, 1.0], &[1.0, 65536.1]] {
            assert_eq!(m.quantize(bad), Err(Error::InvalidPoint));
        }
        // Two postings as the first storage format wrote them.
        let mut bytes = vec![0, 0, 0, 5, 1, 2, 0];
        bytes.extend(b"p1");
        bytes.extend([8; 32]);
        let boundary = bytes.len();
        bytes.extend([0, 0, 0, 9, 0, 255, 255]);
        bytes.extend([7; 32]);
        let decode = |bytes: &[u8]| {
            let mut out = vec![];
            let ok = m.decode_region(bytes, |code, r| {
                out.push((code, r));
                Ok::<_, ()>(())
            });
            ok.unwrap().then_some(out)
        };
        let fact = Revision { key: ObjectKey::new(ObjectKind::Fact, "p1"), digest: [8; 32] };
        let segment = Revision { key: segment_key(&[7; 32]), digest: [7; 32] };
        assert_eq!(decode(&bytes), Some(vec![(5, fact), (9, segment)]));
        for end in 1..bytes.len() {
            assert_eq!(decode(&bytes[..end]).is_some(), end == boundary, "{end}");
        }
    }
}
