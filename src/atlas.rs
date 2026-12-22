//! CrocAtlas: hierarchical coordinate addresses for existing symbols.
//!
//! A map assigns grid points to symbol revisions. The Morton code of a point
//! is its address; every code prefix is a cell, so coarse regions and fine
//! cells need no extra structure. Points are stored as one RustedDuck object
//! per coarse region. Coordinates only propose candidates: they are neither
//! identity nor evidence.

use crate::symbol::{hex, Object, SEGMENT};
use rustedduck::version::{CommitId, ObjectKey, ObjectKind, Revision, VersionDigest, VersionStore};
use std::cmp::Reverse;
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
    /// Length of the code prefix that names a stored region.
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

fn unmorton(code: u128, dims: usize, bits: u32) -> Grid {
    let mut grid = [0; MAX_DIMS];
    for level in 0..dims * bits as usize {
        let bit = (code >> (dims * bits as usize - 1 - level)) as u32 & 1;
        grid[level % dims] = grid[level % dims] << 1 | bit;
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

    fn region_prefix(&self) -> String {
        format!("croc:region:{}:", self.name)
    }

    /// Region objects after adding `points`. `old` returns the stored bytes.
    pub(crate) fn regions(
        &self,
        points: &[(u128, Revision)],
        mut old: impl FnMut(&ObjectKey) -> Option<Vec<u8>>,
    ) -> Result<Vec<Object>, Error> {
        let mut regions = BTreeMap::<u128, Vec<Posting>>::new();
        for (code, revision) in points {
            let region = code.checked_shr(self.code_bits() - self.region_bits).unwrap_or(0);
            regions.entry(region).or_default().push((*code, revision.clone()));
        }
        regions
            .into_iter()
            .map(|(region, mut postings)| {
                let key = ObjectKey::new(
                    ObjectKind::State,
                    format!("{}{region:04x}", self.region_prefix()),
                );
                if let Some(bytes) = old(&key) {
                    postings.extend(self.decode_region(&bytes).ok_or(Error::Corrupt)?);
                }
                sort(&mut postings);
                postings.dedup();
                Ok((key, self.encode_region(&postings)))
            })
            .collect()
    }

    /// Posting: code, kind, name length, name, digest. Length 0xFFFF marks a
    /// segment, whose name is its digest and is therefore not repeated.
    fn encode_region(&self, postings: &[Posting]) -> Vec<u8> {
        let mut out = vec![];
        for (code, r) in postings {
            out.extend(&code.to_be_bytes()[16 - self.code_bytes()..]);
            out.push(kind_tag(r.key.kind));
            if r.key.name.strip_prefix(SEGMENT) == Some(hex(&r.digest).as_str()) {
                out.extend(u16::MAX.to_le_bytes());
            } else {
                out.extend((r.key.name.len() as u16).to_le_bytes());
                out.extend(r.key.name.as_bytes());
            }
            out.extend(r.digest);
        }
        out
    }

    fn decode_region(&self, mut bytes: &[u8]) -> Option<Vec<Posting>> {
        let mut out = vec![];
        while !bytes.is_empty() {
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
            out.push((code, Revision { key: ObjectKey::new(kind, name), digest }));
            bytes = rest;
        }
        Some(out)
    }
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

type Posting = (u128, Revision);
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

fn sort(postings: &mut [Posting]) {
    postings.sort_unstable_by(|a, b| {
        (a.0, &a.1.key, &a.1.digest).cmp(&(b.0, &b.1.key, &b.1.digest))
    });
}

/// A symbol near the query. Squared distance in grid steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub revision: Revision,
    pub distance: u128,
}

/// Rebuildable in-memory index of one map at one commit.
#[derive(Debug)]
pub struct Atlas {
    map: Map,
    /// Sorted by code; the implicit binary trie over the codes is the index.
    postings: Vec<Posting>,
    grid: Vec<Grid>,
    stale: usize,
}

/// A code prefix, its corner points and its slice of the postings.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Cell {
    level: usize,
    start: usize,
    end: usize,
    low: Grid,
    high: Grid,
}

const LEAF: usize = 32;

impl Atlas {
    /// Postings whose symbol has changed or disappeared are left out.
    pub fn load(store: &VersionStore, at: CommitId, map: Map) -> Result<Self, Error> {
        let mut postings = vec![];
        let prefix = map.region_prefix();
        let commit = store.get_commit(at).map_err(|_| Error::Corrupt)?;
        let regions = |key: &ObjectKey| key.kind == ObjectKind::State && key.name.starts_with(&prefix);
        for (_, id) in commit.snapshot().select(regions) {
            let bytes = store.content(id).ok_or(Error::Corrupt)?;
            postings.extend(map.decode_region(bytes).ok_or(Error::Corrupt)?);
        }
        let all = postings.len();
        postings.retain(|(_, r)| store.revision(at, &r.key).is_ok_and(|now| now == *r));
        let stale = all - postings.len();
        Ok(Self::build(map, postings, stale))
    }

    fn build(map: Map, mut postings: Vec<Posting>, stale: usize) -> Self {
        sort(&mut postings);
        let grid = postings.iter().map(|p| unmorton(p.0, map.domain.len(), map.bits)).collect();
        Self { map, postings, grid, stale }
    }

    pub fn map(&self) -> &Map {
        &self.map
    }

    pub fn len(&self) -> usize {
        self.postings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.postings.is_empty()
    }

    /// Postings ignored because their symbol changed after placement.
    pub fn stale(&self) -> usize {
        self.stale
    }

    fn root(&self) -> Cell {
        let mut high = [0; MAX_DIMS];
        high[..self.map.domain.len()].fill((u64::MAX >> (64 - self.map.bits)) as u32);
        Cell { level: 0, start: 0, end: self.postings.len(), low: [0; MAX_DIMS], high }
    }

    /// Halves a cell along the next axis.
    fn split(&self, cell: Cell) -> [Cell; 2] {
        let dims = self.map.domain.len();
        let (axis, bit) = (cell.level % dims, self.map.bits as usize - 1 - cell.level / dims);
        let shift = self.map.code_bits() as usize - 1 - cell.level;
        let middle = cell.start
            + self.postings[cell.start..cell.end].partition_point(|p| p.0 >> shift & 1 == 0);
        let (mut left, mut right) = (cell, cell);
        left.level += 1;
        right.level += 1;
        left.end = middle;
        right.start = middle;
        left.high[axis] &= !(1 << bit);
        right.low[axis] |= 1 << bit;
        [left, right]
    }

    fn is_leaf(&self, cell: &Cell) -> bool {
        cell.end - cell.start <= LEAF || cell.level == self.map.code_bits() as usize
    }

    /// All symbols inside the closed grid box, in address order.
    pub fn within(&self, low: &[u32], high: &[u32]) -> Result<Vec<&Revision>, Error> {
        let dims = self.map.domain.len();
        if low.len() != dims || high.len() != dims {
            return Err(Error::InvalidPoint);
        }
        let (mut out, mut stack) = (vec![], vec![self.root()]);
        while let Some(c) = stack.pop() {
            if c.start == c.end || (0..dims).any(|i| c.high[i] < low[i] || high[i] < c.low[i]) {
                continue;
            }
            if (0..dims).all(|i| low[i] <= c.low[i] && c.high[i] <= high[i]) {
                out.extend(self.postings[c.start..c.end].iter().map(|p| &p.1));
            } else if self.is_leaf(&c) {
                out.extend((c.start..c.end).filter_map(|n| {
                    let inside = (0..dims).all(|i| (low[i]..=high[i]).contains(&self.grid[n][i]));
                    inside.then_some(&self.postings[n].1)
                }));
            } else {
                let [left, right] = self.split(c);
                stack.extend([right, left]);
            }
        }
        Ok(out)
    }

    fn distance(a: &Grid, low: &Grid, high: &Grid) -> u128 {
        (0..MAX_DIMS)
            .map(|i| {
                let d = u128::from(low[i].saturating_sub(a[i]).max(a[i].saturating_sub(high[i])));
                d * d
            })
            .sum()
    }

    /// The `k` nearest symbols by Euclidean distance on the grid. Exact for
    /// the stored grid points; ties are resolved by address and key.
    pub fn nearest(&self, point: &[f64], k: usize) -> Result<Vec<Hit>, Error> {
        let mut query = [0; MAX_DIMS];
        query[..self.map.domain.len()].copy_from_slice(&self.map.quantize(point)?);
        // Closest cell first; `best` keeps the k smallest (distance, position).
        let mut cells = BinaryHeap::from([Reverse((0, self.root()))]);
        let mut best = BinaryHeap::<(u128, usize)>::new();
        while let Some(Reverse((distance, cell))) = cells.pop() {
            if k == 0 || best.len() == k && distance > best.peek().expect("k > 0").0 {
                break;
            }
            if self.is_leaf(&cell) {
                for n in cell.start..cell.end {
                    let hit = (Self::distance(&query, &self.grid[n], &self.grid[n]), n);
                    if best.len() < k {
                        best.push(hit);
                    } else if hit < *best.peek().expect("k > 0") {
                        best.pop();
                        best.push(hit);
                    }
                }
            } else {
                for part in self.split(cell) {
                    if part.start < part.end {
                        cells.push(Reverse((Self::distance(&query, &part.low, &part.high), part)));
                    }
                }
            }
        }
        let hit = |(distance, n): (u128, usize)| Hit { revision: self.postings[n].1.clone(), distance };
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

    fn revision(n: usize) -> Revision {
        Revision::from_payload(ObjectKey::new(ObjectKind::Fact, format!("p{n}")), &[]).unwrap()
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
        for (dims, bits) in [(1, 1), (1, 32), (2, 5), (3, 21), (4, 32), (8, 16)] {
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
            let postings =
                points.iter().enumerate().map(|(n, p)| (morton(p, bits), revision(n))).collect();
            let atlas = Atlas::build(m, postings, 0);
            for round in 0..40 {
                let (a, b): (Vec<u32>, Vec<u32>) = (0..dims)
                    .map(|_| (coordinate(&mut s, round), coordinate(&mut s, round)))
                    .map(|(x, y)| (x.min(y), x.max(y)))
                    .unzip();
                let mut found: Vec<_> =
                    atlas.within(&a, &b).unwrap().iter().map(|r| r.key.clone()).collect();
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
        let segment = Revision { key: ObjectKey::new(ObjectKind::Source, format!("croc:seg:{}", hex(&[7; 32]))), digest: [7; 32] };
        let postings = vec![(5, revision(1)), (9, segment)];
        let bytes = m.encode_region(&postings);
        assert_eq!(m.decode_region(&bytes), Some(postings));
        let boundary = 4 + 3 + 2 + 32;
        for end in 1..bytes.len() {
            assert_eq!(m.decode_region(&bytes[..end]).is_some(), end == boundary, "{end}");
        }
    }
}
