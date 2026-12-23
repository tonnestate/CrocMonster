//! Sorted indexes of fixed-size records inside the version store.
//!
//! An index is a set of immutable sorted runs. A run is a sequence of
//! ordinary version objects of at most 32 KiB, so an index is paged, versioned
//! and recovered like all other content. New records form a new run; runs of
//! similar length are merged in steps, so that every transaction writes a
//! bounded amount. Records are never removed: whoever reads one checks whether
//! what it points to is still current. Equal records count once.

use rustedduck::version::{
    CommitId, ContentId, ObjectKey, ObjectKind, ObjectTxError, Snapshot, VersionStore,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

pub(crate) const RECORD: usize = 49;
pub(crate) type Record = [u8; RECORD];

/// Records per object.
const CHUNK: usize = 668;
/// So many records live in the catalogue itself before they form a run.
const TAIL: usize = 64;
/// So many runs of one size class are merged into one.
const FAN: usize = 4;
/// Most records copied by one transaction, about 8 MiB.
const STEP: usize = 160_000;
/// More runs than this are merged at once instead of along the way.
pub(crate) const MANY: usize = 40;
/// Records whose objects are requested from storage at the same time.
pub(crate) const BATCH: usize = 256;
/// Chunks per open index whose location and first record are remembered,
/// below 1 MiB.
const KNOWN: usize = 7_000;

/// Stored index data is invalid or missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corrupt;

type Result<T> = std::result::Result<T, Corrupt>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    id: u64,
    len: u64,
}

/// An unfinished merge: complete output objects, and the read position in
/// every input. The inputs stay listed as runs until it is done.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Merge {
    out: Run,
    inputs: Vec<(Run, u64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Catalogue {
    /// False while an older store is being converted.
    ready: bool,
    next: u64,
    runs: Vec<Run>,
    merges: Vec<Merge>,
    tail: Vec<Record>,
}

fn state(name: String) -> ObjectKey {
    ObjectKey::new(ObjectKind::State, name)
}

fn catalogue_key(index: &str) -> ObjectKey {
    state(format!("croc:index:{index}"))
}

fn chunk_key(index: &str, run: u64, chunk: u64) -> ObjectKey {
    state(format!("croc:run:{index}:{run:x}:{chunk:x}"))
}

impl Catalogue {
    fn encode(&self) -> Vec<u8> {
        let mut out = b"crocidx1".to_vec();
        let mut put = |n: u64| out.extend(n.to_le_bytes());
        put(self.ready.into());
        put(self.next);
        put(self.runs.len() as u64);
        for r in &self.runs {
            put(r.id);
            put(r.len);
        }
        put(self.merges.len() as u64);
        for m in &self.merges {
            put(m.out.id);
            put(m.out.len);
            put(m.inputs.len() as u64);
            for (r, at) in &m.inputs {
                put(r.id);
                put(r.len);
                put(*at);
            }
        }
        out.extend(self.tail.as_flattened());
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut rest = bytes.strip_prefix(b"crocidx1")?;
        let mut take = || {
            let (n, tail) = rest.split_first_chunk::<8>()?;
            rest = tail;
            Some(u64::from_le_bytes(*n))
        };
        let ready = take()? != 0;
        let mut c = Self { ready, next: take()?, ..Default::default() };
        for _ in 0..take()? {
            c.runs.push(Run { id: take()?, len: take()? });
        }
        for _ in 0..take()? {
            let out = Run { id: take()?, len: take()? };
            let mut inputs = vec![];
            for _ in 0..take()? {
                inputs.push((Run { id: take()?, len: take()? }, take()?));
            }
            c.merges.push(Merge { out, inputs });
        }
        let (tail, odd) = rest.as_chunks::<RECORD>();
        c.tail = tail.to_vec();
        let ok = odd.is_empty()
            && c.tail.is_sorted_by(|a, b| a < b)
            && c.runs.iter().all(|r| r.len > 0 && r.id < c.next)
            && c.merges.iter().all(|m| {
                m.out.id < c.next && m.inputs.iter().all(|(r, at)| *at <= r.len && c.runs.contains(r))
            });
        ok.then_some(c)
    }
}

/// Number of records in chunk `c` of a run.
fn chunk_len(run: Run, c: u64) -> usize {
    (run.len - c * CHUNK as u64).min(CHUNK as u64) as usize
}

fn records(bytes: Option<&[u8]>, len: usize) -> Result<&[Record]> {
    match bytes.map(<[u8]>::as_chunks::<RECORD>) {
        Some((records, [])) if records.len() == len => Ok(records),
        _ => Err(Corrupt),
    }
}

/// Part of one run: run number and record range.
pub(crate) type Range = (usize, u64, u64);

/// An index at one version. Nothing but the catalogue is held in memory.
#[derive(Debug)]
pub(crate) struct Index<'a> {
    store: &'a VersionStore,
    snapshot: Snapshot,
    name: String,
    /// The last run is the tail.
    runs: Vec<Run>,
    tail: Vec<Record>,
    known: Mutex<HashMap<(u64, u64), (ContentId, Record)>>,
}

impl<'a> Index<'a> {
    /// A missing index is an empty one.
    pub fn load(store: &'a VersionStore, at: CommitId, name: &str) -> Result<Self> {
        let snapshot = store.get_commit(at).map_err(|_| Corrupt)?.snapshot();
        let mut c = Catalogue::default();
        if let Some(id) = snapshot.get(&catalogue_key(name)) {
            c = store.content(id).and_then(Catalogue::decode).ok_or(Corrupt)?;
        }
        c.runs.push(Run { id: u64::MAX, len: c.tail.len() as u64 });
        let known = Mutex::default();
        Ok(Self { store, snapshot, name: name.into(), runs: c.runs, tail: c.tail, known })
    }

    /// The records of chunk `c`; the tail is a single chunk.
    fn chunk(&self, run: usize, c: u64) -> Result<&[Record]> {
        if run + 1 == self.runs.len() {
            return Ok(&self.tail);
        }
        let id = self.place(self.runs[run], c)?.0;
        records(self.store.content(id), chunk_len(self.runs[run], c))
    }

    /// Location and first record of a chunk. A search probes the same few
    /// chunks again and again; storage is asked once.
    fn place(&self, run: Run, c: u64) -> Result<(ContentId, Record)> {
        let mut known = self.known.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&place) = known.get(&(run.id, c)) {
            return Ok(place);
        }
        let id = self.snapshot.get(&chunk_key(&self.name, run.id, c)).ok_or(Corrupt)?;
        let first = *records(self.store.content(id), chunk_len(run, c))?.first().ok_or(Corrupt)?;
        if known.len() == KNOWN {
            known.clear();
        }
        known.insert((run.id, c), (id, first));
        Ok((id, first))
    }

    /// Number of records, from the catalogue alone. Exact because writers add
    /// no record that an earlier run has: it belongs to a new symbol, or
    /// `contains` was asked.
    pub fn len(&self) -> u64 {
        self.runs.iter().map(|r| r.len).sum()
    }

    pub fn all(&self) -> Vec<Range> {
        self.runs.iter().enumerate().filter(|(_, r)| r.len > 0).map(|(n, r)| (n, 0, r.len)).collect()
    }

    /// First position whose record starts with at least `key`, or with more
    /// than `key` if `after`.
    pub fn bound(&self, (run, start, end): Range, key: &[u8], after: bool) -> Result<u64> {
        if start == end {
            return Ok(end);
        }
        let before = |r: &Record| if after { r[..key.len()] <= *key } else { r[..key.len()] < *key };
        const SIZE: u64 = CHUNK as u64;
        // The last chunk that begins before the bound contains it.
        let (mut low, mut high) = (start / SIZE, (end - 1) / SIZE);
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            // The tail has one chunk only and never gets here.
            if before(&self.place(self.runs[run], middle)?.1) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        let first = low * SIZE;
        let from = start.max(first);
        let part = &self.chunk(run, low)?[(from - first) as usize..(end.min(first + SIZE) - first) as usize];
        Ok(from + part.partition_point(before) as u64)
    }

    /// All records with a prefix.
    pub fn prefixed(&self, prefix: &[u8]) -> Result<Merged<'_>> {
        let mut ranges = self.all();
        for r in &mut ranges {
            r.1 = self.bound(*r, prefix, false)?;
            r.2 = self.bound(*r, prefix, true)?;
        }
        self.merged(&ranges)
    }

    pub fn contains(&self, record: &Record) -> Result<bool> {
        Ok(self.prefixed(record)?.next()?.is_some())
    }

    /// The records of several ranges in order, equal ones once.
    pub fn merged(&self, ranges: &[Range]) -> Result<Merged<'_>> {
        let mut m = Merged { index: self, parts: vec![], heads: BinaryHeap::new(), last: None };
        for &range in ranges {
            m.parts.push((range, &[]));
            m.advance(m.parts.len() - 1)?;
        }
        Ok(m)
    }
}

pub(crate) struct Merged<'i> {
    index: &'i Index<'i>,
    /// What is left of each range, and of its current chunk.
    parts: Vec<(Range, &'i [Record])>,
    heads: BinaryHeap<Reverse<(Record, usize)>>,
    last: Option<Record>,
}

impl Merged<'_> {
    fn advance(&mut self, part: usize) -> Result<()> {
        let ((run, start, end), rest) = &mut self.parts[part];
        if rest.is_empty() && start < end {
            let c = *start / CHUNK as u64;
            let first = c * CHUNK as u64;
            let stop = (*end).min(first + CHUNK as u64);
            *rest = &self.index.chunk(*run, c)?[(*start - first) as usize..(stop - first) as usize];
            *start = stop;
        }
        if let Some((head, tail)) = rest.split_first() {
            *rest = tail;
            self.heads.push(Reverse((*head, part)));
        }
        Ok(())
    }

    /// The next records, at most [`BATCH`]: what they point to is read together.
    pub fn batch(&mut self, most: usize) -> Result<Vec<Record>> {
        let mut out = vec![];
        while out.len() < most.min(BATCH) {
            let Some(r) = self.next()? else { break };
            out.push(r);
        }
        Ok(out)
    }

    pub fn next(&mut self) -> Result<Option<Record>> {
        while let Some(Reverse((record, part))) = self.heads.pop() {
            self.advance(part)?;
            if self.last != Some(record) {
                self.last = Some(record);
                return Ok(Some(record));
            }
        }
        Ok(None)
    }
}

/// The transaction an index is changed in.
pub(crate) trait Objects {
    fn read(&mut self, key: &ObjectKey) -> std::result::Result<Option<&[u8]>, ObjectTxError>;
    fn write(&mut self, key: ObjectKey, bytes: Vec<u8>) -> std::result::Result<(), ObjectTxError>;
}
macro_rules! objects {
    ($($name:ty),*) => {$(
        impl Objects for $name {
            fn read(&mut self, key: &ObjectKey) -> std::result::Result<Option<&[u8]>, ObjectTxError> {
                self.get(key)
            }
            fn write(&mut self, key: ObjectKey, bytes: Vec<u8>) -> std::result::Result<(), ObjectTxError> {
                self.put(key, bytes)
            }
        }
    )*};
}
objects!(rustedduck::version::ObjectTransaction);
#[cfg(unix)]
objects!(rustedduck::version::DurableObjectTransaction);

#[derive(Debug)]
pub(crate) enum WriteError {
    Transaction(ObjectTxError),
    Corrupt,
}
impl From<ObjectTxError> for WriteError {
    fn from(e: ObjectTxError) -> Self {
        WriteError::Transaction(e)
    }
}
impl From<Corrupt> for WriteError {
    fn from(_: Corrupt) -> Self {
        WriteError::Corrupt
    }
}

/// Staged changes of one index; [`Writer::finish`] puts them into the
/// transaction.
pub(crate) struct Writer<'t, T> {
    tx: &'t mut T,
    name: &'t str,
    before: Option<Catalogue>,
    now: Catalogue,
}

impl<'t, T: Objects> Writer<'t, T> {
    pub fn open(tx: &'t mut T, name: &'t str) -> std::result::Result<Self, WriteError> {
        let before = match tx.read(&catalogue_key(name))? {
            Some(bytes) => Some(Catalogue::decode(bytes).ok_or(Corrupt)?),
            None => None,
        };
        let now = before.clone().unwrap_or(Catalogue { ready: true, ..Default::default() });
        Ok(Self { tx, name, before, now })
    }

    /// False if the index is missing or half converted.
    pub fn complete(&self) -> bool {
        self.before.as_ref().is_some_and(|c| c.ready)
    }

    /// Starts over. Run numbers are not reused.
    pub fn reset(&mut self) {
        self.now = Catalogue { next: self.now.next, ..Default::default() };
    }

    pub fn publish(&mut self) {
        self.now.ready = true;
    }

    /// Adds records in any order and merges a proportional amount.
    pub fn append(&mut self, mut new: Vec<Record>) -> std::result::Result<(), WriteError> {
        if new.is_empty() {
            return Ok(());
        }
        let work = (8 * new.len() + 8192).min(STEP);
        new.append(&mut self.now.tail);
        new.sort_unstable();
        new.dedup();
        if new.len() <= TAIL {
            self.now.tail = new;
            return Ok(());
        }
        let run = Run { id: self.now.next, len: new.len() as u64 };
        self.now.next += 1;
        for (c, records) in new.chunks(CHUNK).enumerate() {
            self.tx.write(chunk_key(self.name, run.id, c as u64), records.as_flattened().to_vec())?;
        }
        self.now.runs.push(run);
        self.merge(work)
    }

    /// Runs beyond [`MANY`] would slow down every search.
    pub fn crowded(&self) -> bool {
        self.now.runs.len() > MANY
    }

    pub fn settle(&mut self) -> std::result::Result<(), WriteError> {
        self.merge(STEP)
    }

    fn merge(&mut self, mut work: usize) -> std::result::Result<(), WriteError> {
        loop {
            let busy = |r: &Run, merges: &[Merge]| merges.iter().any(|m| m.inputs.iter().any(|i| i.0 == *r));
            let mut classes = HashMap::<u32, Vec<Run>>::new();
            for r in self.now.runs.iter().filter(|r| !busy(r, &self.now.merges)) {
                classes.entry((r.len / TAIL as u64).max(1).ilog(FAN as u64)).or_default().push(*r);
            }
            let mut classes: Vec<_> = classes.into_iter().filter(|c| c.1.len() >= FAN).collect();
            classes.sort_unstable_by_key(|c| c.0);
            for (_, runs) in classes {
                let out = Run { id: self.now.next, len: 0 };
                self.now.next += 1;
                self.now.merges.push(Merge { out, inputs: runs.into_iter().map(|r| (r, 0)).collect() });
            }
            // The one with the least work left first.
            let left = |m: &Merge| m.inputs.iter().map(|(r, at)| r.len - at).sum::<u64>();
            let next = (0..self.now.merges.len()).min_by_key(|&n| left(&self.now.merges[n]));
            let Some(n) = next.filter(|_| work > 0) else { return Ok(()) };
            let mut merge = self.now.merges.swap_remove(n);
            if self.step(&mut merge, &mut work)? {
                self.now.runs.retain(|r| merge.inputs.iter().all(|i| i.0 != *r));
                self.now.runs.push(merge.out);
            } else {
                self.now.merges.push(merge);
            }
        }
    }

    /// Continues a merge by whole output chunks; true once it is complete.
    fn step(&mut self, merge: &mut Merge, work: &mut usize) -> std::result::Result<bool, WriteError> {
        let mut chunks: Vec<(u64, Vec<Record>)> = vec![(u64::MAX, vec![]); merge.inputs.len()];
        let mut out: Vec<Record> = Vec::with_capacity(CHUNK);
        while *work > 0 {
            let mut least: Option<Record> = None;
            for ((run, at), (held, chunk)) in merge.inputs.iter().zip(&mut chunks) {
                if at == &run.len {
                    continue;
                }
                let c = at / CHUNK as u64;
                if *held != c {
                    let bytes = self.tx.read(&chunk_key(self.name, run.id, c))?;
                    *chunk = records(bytes, chunk_len(*run, c))?.to_vec();
                    *held = c;
                }
                let head = chunk[(at % CHUNK as u64) as usize];
                least = Some(least.map_or(head, |l| l.min(head)));
            }
            let Some(record) = least else {
                if !out.is_empty() {
                    self.put_chunk(merge, &mut out)?;
                }
                return Ok(true);
            };
            for ((run, at), (_, chunk)) in merge.inputs.iter_mut().zip(&chunks) {
                if *at < run.len && chunk[(*at % CHUNK as u64) as usize] == record {
                    *at += 1;
                }
            }
            out.push(record);
            if out.len() == CHUNK {
                self.put_chunk(merge, &mut out)?;
                *work = work.saturating_sub(CHUNK);
            }
        }
        Ok(false)
    }

    fn put_chunk(&mut self, merge: &mut Merge, out: &mut Vec<Record>) -> std::result::Result<(), WriteError> {
        let c = merge.out.len / CHUNK as u64;
        self.tx.write(chunk_key(self.name, merge.out.id, c), out.as_flattened().to_vec())?;
        merge.out.len += out.len() as u64;
        out.clear();
        Ok(())
    }

    pub fn finish(self) -> std::result::Result<(), WriteError> {
        if self.before.as_ref() != Some(&self.now) {
            self.tx.write(catalogue_key(self.name), self.now.encode())?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rustedduck::version::{ObjectTxLimits, ReadViewLimits};
    use std::collections::BTreeSet;

    /// One transaction on a store in memory.
    pub fn change(store: &mut VersionStore, name: &str, f: impl FnOnce(&mut Writer<'_, rustedduck::version::ObjectTransaction>)) -> CommitId {
        let mut tx = store
            .begin_object_transaction("main", ReadViewLimits::default(), ObjectTxLimits::default())
            .unwrap();
        let mut w = Writer::open(&mut tx, name).unwrap();
        f(&mut w);
        w.finish().unwrap();
        store.commit_object_transaction(tx, "", ObjectTxLimits::default()).unwrap().commit
    }

    #[test]
    fn index_equals_a_sorted_set() {
        let mut x = 3u64;
        let mut random = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut store = VersionStore::new();
        let mut expected = BTreeSet::new();
        let (mut unfinished, mut most) = (0, 0);
        for round in 0..250 {
            let count = [1, 7, 70, 700, 3000][random(5) as usize];
            let new: Vec<Record> = (0..count)
                .map(|_| {
                    let mut r = [0; RECORD];
                    // Few distinct leading bytes and frequent repetitions.
                    r[0] = random(3) as u8;
                    r[8..16].copy_from_slice(&random(60_000).to_be_bytes());
                    r
                })
                .collect();
            expected.extend(new.iter().copied());
            let at = change(&mut store, "t", |w| {
                w.append(new).unwrap();
                unfinished += w.now.merges.len();
                most = most.max(w.now.runs.len());
            });
            if round % 25 != 24 {
                continue;
            }
            let index = Index::load(&store, at, "t").unwrap();
            let mut all = index.merged(&index.all()).unwrap();
            for r in &expected {
                assert_eq!(all.next().unwrap().as_ref(), Some(r));
            }
            assert_eq!(all.next(), Ok(None));
            for _ in 0..50 {
                let mut key = [0; RECORD];
                key[0] = random(3) as u8;
                key[8..16].copy_from_slice(&random(60_000).to_be_bytes());
                assert_eq!(index.contains(&key), Ok(expected.contains(&key)));
                let mut found = vec![];
                let mut part = index.prefixed(&key[..15]).unwrap();
                while let Some(r) = part.next().unwrap() {
                    found.push(r);
                }
                assert!(found.iter().eq(expected.iter().filter(|r| r[..15] == key[..15])));
            }
        }
        assert!(unfinished > 0 && most <= MANY, "{unfinished} {most}");
        // The same records again change nothing once they are in the tail.
        let head = store.head("main").unwrap();
        assert_eq!(change(&mut store, "t", |w| w.append(vec![]).unwrap()), head);
    }

    #[test]
    fn invalid_catalogues_and_chunks_are_refused() {
        let run = |id, len| Run { id, len };
        let c = Catalogue {
            ready: true,
            next: 9,
            runs: vec![run(1, 5), run(2, 700)],
            merges: vec![Merge { out: run(3, 0), inputs: vec![(run(1, 5), 2)] }],
            tail: vec![[1; RECORD], [2; RECORD]],
        };
        let bytes = c.encode();
        assert_eq!(Catalogue::decode(&bytes), Some(c.clone()));
        let boundaries = [bytes.len() - RECORD, bytes.len() - 2 * RECORD];
        for end in 0..bytes.len() {
            assert_eq!(Catalogue::decode(&bytes[..end]).is_some(), boundaries.contains(&end), "{end}");
        }
        for bad in [
            Catalogue { next: 2, ..c.clone() },
            Catalogue { runs: vec![run(2, 700)], ..c.clone() },
            Catalogue { tail: vec![[2; RECORD], [1; RECORD]], ..c.clone() },
        ] {
            assert_eq!(Catalogue::decode(&bad.encode()), None);
        }
        let mut store = VersionStore::new();
        let at = change(&mut store, "t", |w| w.append((0..100).map(|n| [n; RECORD]).collect()).unwrap());
        assert_eq!(Index::load(&store, at, "t").unwrap().contains(&[7; RECORD]), Ok(true));
        let edit = rustedduck::version::Edit::Put(chunk_key("t", 0, 0), vec![0; 99 * RECORD]);
        let at = store.commit("main", at, vec![edit], "").unwrap();
        assert_eq!(Index::load(&store, at, "t").unwrap().contains(&[7; RECORD]), Err(Corrupt));
    }
}
