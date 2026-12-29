//! The integrated path: ingestion, symbols, relations, addresses, retrieval,
//! reconstruction. One RustedDuck version store holds everything, and one
//! batch is one atomic commit.

use crate::atlas::{self, morton, placeable, Atlas, Map};
use crate::graph::{
    self, document_record, part_records, relation_records, Graph, Occurrence, CONTAINS, LINKS,
};
use crate::runs::{Corrupt, Index, Record, WriteError, Writer, BATCH};
use crate::symbol::{
    cut, document_key, is_document, is_segment, segment_key, Document, Entry, Manifest, ManifestBuilder,
    Object, Symbol,
};
use rustedduck::version::{
    Association, AssociationError, CommitId, DurableObjectTransaction, DurableVersionError,
    DurableVersionLimits, DurableVersionStore, Edit, KnowledgeError, KnowledgeLimits, MemoryReservation,
    ObjectKey, ObjectKind, ObjectTxError, ObjectTxLimits, ReadViewLimits, Revision, VersionStore,
};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum Error {
    Knowledge(KnowledgeError),
    Relation(AssociationError),
    Atlas(atlas::Error),
    Graph(graph::Error),
    Transaction(ObjectTxError),
    Durable(DurableVersionError),
    /// The batch gives one key two different contents.
    Conflict(ObjectKey),
    /// A relation or placement refers to content that is not current.
    NotCurrent(ObjectKey),
    /// The map name is already used by a different definition.
    MapChanged(String),
    /// Reading an imported document failed. Earlier documents are stored.
    Input(io::Error),
    /// Stored index data or a manifest is invalid.
    Corrupt,
    /// This object or relation name is reserved or cannot be placed.
    Reserved,
}

macro_rules! from {
    ($($variant:ident($source:ty)),*) => {$(
        impl From<$source> for Error {
            fn from(e: $source) -> Self {
                Error::$variant(e)
            }
        }
    )*};
}
from!(
    Knowledge(KnowledgeError),
    Relation(AssociationError),
    Atlas(atlas::Error),
    Graph(graph::Error),
    Transaction(ObjectTxError),
    Durable(DurableVersionError)
);

impl From<WriteError> for Error {
    fn from(e: WriteError) -> Self {
        match e {
            WriteError::Transaction(e) => Error::Transaction(e),
            WriteError::Corrupt => Error::Corrupt,
        }
    }
}
impl From<Corrupt> for Error {
    fn from(_: Corrupt) -> Self {
        Error::Corrupt
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "knowledge store: {self:?}")
    }
}
impl std::error::Error for Error {}

/// Changes prepared without touching the store, for one atomic version. The
/// caller holds them in memory; a batch that does not fit into the store's
/// memory account is refused. Use [`Knowledge::import`] for larger input.
#[derive(Debug, Default)]
pub struct Batch {
    objects: BTreeMap<ObjectKey, Vec<u8>>,
    relations: Vec<Association>,
    maps: BTreeMap<String, (Map, Vec<(u128, Revision)>)>,
    documents: HashSet<ObjectKey>,
}

impl Batch {
    fn put(&mut self, (key, bytes): Object) -> Result<(), Error> {
        match self.objects.get(&key) {
            Some(old) if *old != bytes => Err(Error::Conflict(key)),
            Some(_) => Ok(()),
            None => {
                self.objects.insert(key, bytes);
                Ok(())
            }
        }
    }

    /// Adds a named symbol, or a new version of it.
    pub fn symbol(&mut self, name: &str, symbol: &Symbol) -> Result<Revision, Error> {
        let (key, bytes) = (symbol.key(name), symbol.encode());
        let revision = Revision::from_payload(key.clone(), &bytes)?;
        self.put((key, bytes))?;
        Ok(revision)
    }

    /// Adds a document, or a new version of it. Equal segments are shared
    /// between documents and versions.
    pub fn document(&mut self, name: &str, bytes: &[u8]) -> Result<Document, Error> {
        let mut document = Document::new(name, bytes)?;
        for object in std::mem::take(&mut document.objects) {
            self.put(object)?;
        }
        self.documents.insert(document.revision.key.clone());
        Ok(document)
    }

    /// Records a typed relation between two exact revisions.
    pub fn relate(&mut self, source: &Revision, label: &str, target: &Revision) -> Result<(), Error> {
        if label == CONTAINS {
            return Err(Error::Reserved);
        }
        let relation =
            Association { source: source.clone(), target: target.clone(), label: label.into() };
        relation.key()?;
        self.relations.push(relation);
        Ok(())
    }

    /// Gives a symbol an address in a map.
    pub fn place(&mut self, map: &Map, symbol: &Revision, point: &[f64]) -> Result<(), Error> {
        map.validate()?;
        if !placeable(&symbol.key) {
            return Err(Error::Reserved);
        }
        let code = morton(&map.quantize(point)?, map.bits);
        let (known, points) =
            self.maps.entry(map.name.clone()).or_insert_with(|| (map.clone(), vec![]));
        if known != map {
            return Err(Error::MapChanged(map.name.clone()));
        }
        points.push((code, symbol.clone()));
        Ok(())
    }
}

/// Upper bound on objects changed by one batch. A relation counts twice.
const MAX_KEYS: usize = 1 << 20;
/// Limit for all files of the store together. It is not a memory limit.
const PERSISTENT: usize = 100_000_000_000;
/// One account for everything held in memory: pages of contents, directories,
/// lookup indexes and versions, open transactions, versions since the last
/// checkpoint, and the buffers of views, rankings and imports. The rest is
/// loaded on demand. Only a prepared [`Batch`] and results belong to the caller.
const MEMORY: usize = 64 << 20;

fn limits() -> (DurableVersionLimits, ObjectTxLimits) {
    let mut store = DurableVersionLimits {
        memory_bytes: MEMORY,
        resident_bytes: MEMORY,
        persistent_bytes: PERSISTENT,
        checkpoint_bytes: MEMORY / 4,
        ..Default::default()
    };
    store.json.max_edits = MAX_KEYS;
    // `persistent_bytes` is the real limit. These count what an export of the
    // whole history would hold, summed over all versions.
    store.archive.max_file_bytes = usize::MAX;
    store.archive.max_decoded_payload_bytes = PERSISTENT;
    store.archive.max_records = 1 << 30;
    store.archive.max_snapshot_entries = usize::MAX;
    store.archive.max_snapshot_key_bytes = usize::MAX;
    let transaction =
        ObjectTxLimits { max_keys: MAX_KEYS, max_key_bytes: 256 << 20, ..Default::default() };
    (store, transaction)
}

/// Memory of an open view: locations of index objects, and the index objects
/// being merged by a query.
const VIEW: usize = 4 << 20;
/// Memory of an import besides its transaction.
const IMPORT: usize = 3 << 20;
/// An import commits once its transaction takes about this much memory.
const TRANSACTION: usize = 10 << 20;
/// Memory a key of a transaction takes besides its content.
const KEY: usize = 700;

#[derive(Debug)]
pub struct Knowledge {
    db: DurableVersionStore,
    directory: PathBuf,
}

const BRANCH: &str = "main";

/// Places every segment of an imported document in a map.
pub struct Place<'a> {
    pub map: &'a Map,
    /// Coordinates of a segment; `None` leaves it out.
    pub point: &'a dyn Fn(&[u8]) -> Option<Vec<f64>>,
}

/// What an import has stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Imported {
    pub documents: u64,
    pub segments: u64,
    pub bytes: u64,
}

fn begin(db: &DurableVersionStore) -> Result<DurableObjectTransaction, Error> {
    // The view refers to stored contents; it does not load them.
    let view = ReadViewLimits { max_objects: usize::MAX, max_payload_bytes: usize::MAX };
    Ok(db.begin_object_transaction(BRANCH, view, limits().1)?)
}

fn define(tx: &mut DurableObjectTransaction, map: &Map) -> Result<(), Error> {
    let definition = map.encode();
    match tx.get(&map.key())? {
        Some(old) if old != definition => Err(Error::MapChanged(map.name.clone())),
        Some(_) => Ok(()),
        None => Ok(tx.put(map.key(), definition)?),
    }
}

fn put_new(tx: &mut DurableObjectTransaction, (key, bytes): Object) -> Result<bool, Error> {
    let new = tx.get(&key)?.is_none();
    if new {
        tx.put(key, bytes)?;
    }
    Ok(new)
}

/// Adds records to an index. True if it has too many runs.
fn append(tx: &mut DurableObjectTransaction, index: &str, records: Vec<Record>) -> Result<bool, Error> {
    let mut writer = Writer::open(tx, index)?;
    writer.append(records)?;
    let crowded = writer.crowded();
    writer.finish()?;
    Ok(crowded)
}

/// Adds addresses to a map; appends the names of indexes with too many runs.
fn append_addresses(
    tx: &mut DurableObjectTransaction,
    map: &Map,
    records: Vec<Record>,
    crowded: &mut Vec<String>,
) -> Result<(), Error> {
    let pinned: Vec<_> = records.iter().filter(|r| r[16] != 0).copied().collect();
    for (index, records) in [(map.index(), records), (map.pinned(), pinned)] {
        if !records.is_empty() && append(tx, &index, records)? {
            crowded.push(index);
        }
    }
    Ok(())
}

/// The segments of one part of a document as stored in version `at`.
fn stored_part<'a>(store: &'a VersionStore, at: CommitId, document: &ObjectKey, part: u32) -> &'a [Entry] {
    let get = |key: &ObjectKey| store.get(at, key).ok().flatten();
    let manifest = get(document).and_then(Manifest::parse);
    manifest.and_then(|m| m.part(part, get)).map_or(&[], |p| p.1)
}

impl Knowledge {
    /// Opens or creates the store in an existing directory. The first opening
    /// of a store without indexes builds them; that can take a while, and an
    /// interrupted attempt starts over. Existing versions stay unchanged.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, Error> {
        let directory = directory.as_ref().to_owned();
        let mut k = Self { db: DurableVersionStore::open(&directory, limits().0)?, directory };
        k.convert()?;
        Ok(k)
    }

    pub fn store(&self) -> Result<&VersionStore, Error> {
        Ok(self.db.store()?)
    }

    pub fn head(&self) -> Result<CommitId, Error> {
        Ok(self.store()?.head(BRANCH).map_err(KnowledgeError::from)?)
    }

    /// Writes the whole batch or nothing. Repeating it adds no version.
    pub fn commit(&mut self, batch: Batch, message: &str) -> Result<CommitId, Error> {
        let (store, at) = (self.store()?, self.head()?);
        let points: usize = batch.maps.values().map(|m| m.1.len()).sum();
        let held = self.db.reserve_memory((points + 2 * batch.relations.len()) * size_of::<Record>())?;
        let mut tx = begin(&self.db)?;
        // Links from segments to documents, before the contents move.
        let mut links = vec![];
        for document in &batch.documents {
            let get = |key: &ObjectKey| batch.objects.get(key).map(Vec::as_slice);
            let manifest = get(document).and_then(Manifest::parse).ok_or(Error::Corrupt)?;
            for n in 0..manifest.parts() {
                let (_, new) = manifest.part(n, get).ok_or(Error::Corrupt)?;
                part_records(document, n, new, stored_part(store, at, document, n), &mut links);
            }
            let (record, name) = document_record(document);
            if put_new(&mut tx, name)? {
                links.push(record);
            }
        }
        for (key, bytes) in batch.objects {
            tx.put(key, bytes)?;
        }
        let related = batch.relations.iter().flat_map(|r| [&r.source, &r.target]);
        let placed = batch.maps.values().flat_map(|(_, points)| points.iter().map(|p| &p.1));
        let mut unique = BTreeMap::<&ObjectKey, &Revision>::new();
        for revision in related.chain(placed) {
            if unique.insert(&revision.key, revision).is_some_and(|other| other != revision) {
                return Err(Error::NotCurrent(revision.key.clone()));
            }
        }
        for revision in unique.into_values() {
            let current = tx.get(&revision.key)?.map(VersionStore::payload_digest);
            if current != Some(revision.digest) {
                return Err(Error::NotCurrent(revision.key.clone()));
            }
        }
        for relation in batch.relations {
            let copy = relation.clone();
            for edit in relation.into_edits()? {
                let Edit::Put(key, bytes) = edit else { continue };
                if Association::is_key(&key) && tx.get(&key)?.is_none() {
                    links.extend(relation_records(&copy, &VersionStore::payload_digest(&bytes)));
                }
                tx.put(key, bytes)?;
            }
        }
        let mut crowded = vec![];
        for (map, points) in batch.maps.into_values() {
            define(&mut tx, &map)?;
            let index = Index::load(store, at, &map.index())?;
            let mut records = Vec::with_capacity(points.len());
            for (code, revision) in points {
                let (record, pin) = map.posting(code, &revision);
                // Only an object that was there before can have its address.
                let old = store.get(at, &revision.key).map_err(KnowledgeError::from)?.is_some();
                if old && index.contains(&record)? {
                    continue;
                }
                if let Some(pin) = pin {
                    put_new(&mut tx, pin)?;
                }
                records.push(record);
            }
            append_addresses(&mut tx, &map, records, &mut crowded)?;
        }
        if append(&mut tx, LINKS, links)? {
            crowded.push(LINKS.into());
        }
        drop(held);
        let commit = self.finish(tx, message)?;
        if crowded.is_empty() {
            return Ok(commit);
        }
        self.settle(crowded)?;
        self.head()
    }

    fn finish(&mut self, tx: DurableObjectTransaction, message: &str) -> Result<CommitId, Error> {
        Ok(self.db.commit_object_transaction(tx, message, limits().1)?.commit)
    }

    /// Merges the runs of indexes that have too many, in versions of their
    /// own. Contents do not change.
    fn settle(&mut self, crowded: Vec<String>) -> Result<(), Error> {
        for index in crowded {
            loop {
                let mut tx = begin(&self.db)?;
                let mut writer = Writer::open(&mut tx, &index)?;
                if !writer.crowded() {
                    break;
                }
                writer.settle()?;
                writer.finish()?;
                self.finish(tx, "merge index")?;
            }
        }
        Ok(())
    }

    /// Stores documents of any number and size in bounded memory. Each one is
    /// read once, from start to end, and becomes visible as a whole when it is
    /// complete. The import as a whole is not atomic: it commits along the
    /// way, and after an error or a crash it can be repeated.
    pub fn import<R: Read>(
        &mut self,
        documents: impl IntoIterator<Item = io::Result<(String, R)>>,
        places: &[Place],
        message: &str,
    ) -> Result<Imported, Error> {
        for place in places {
            place.map.validate()?;
        }
        let mut load = Load::new(self, places, message)?;
        for document in documents {
            let (name, input) = document.map_err(Error::Input)?;
            load.document(&name, input)?;
        }
        load.flush()?;
        Ok(load.done)
    }

    /// Builds the indexes of a store written before they existed.
    fn convert(&mut self) -> Result<(), Error> {
        let (store, at) = (self.store()?, self.head()?);
        if at == store.genesis() {
            return Ok(());
        }
        let snapshot = store.get_commit(at).map_err(KnowledgeError::from)?.snapshot();
        let mut tx = begin(&self.db)?;
        let mut writer = Writer::open(&mut tx, LINKS)?;
        if writer.complete() {
            return Ok(());
        }
        writer.reset();
        writer.finish()?;
        self.finish(tx, "build indexes")?;
        let mut convert = Convert { k: self, at, maps: BTreeMap::new(), links: vec![], pins: vec![], waiting: 0 };
        let mut result = Ok(());
        // The walk reads the old version, which the new ones do not change.
        snapshot.walk(|key, _| {
            result = convert.object(key);
            result.is_ok()
        });
        result?;
        convert.flush(true)
    }

    /// The newest version, seen through one map.
    pub fn view(&self, map: &str) -> Result<Option<View<'_>>, Error> {
        let (store, at) = (self.store()?, self.head()?);
        let Some(map) = Map::load(store, at, map)? else { return Ok(None) };
        let held = self.db.reserve_memory(VIEW)?;
        let graph = Graph::load(&self.db, store, at, &self.directory)?;
        Ok(Some(View { store, at, graph, atlas: Atlas::load(store, at, map)?, _held: held }))
    }

    /// Selective retrieval from one document: stores it under `name` (paragraph
    /// segments, addressed in the lexical map; repeating it adds no version),
    /// then returns up to `k` of its segments nearest to `query`, in document
    /// order. Segments of other documents are not returned.
    pub fn retrieve(&mut self, name: &str, bytes: &[u8], query: &str, k: usize) -> Result<Vec<(Range<usize>, Vec<u8>)>, Error> {
        let mut batch = Batch::default();
        let doc = batch.document(name, bytes)?;
        let map = atlas::lexical_map();
        for (range, segment) in &doc.segments {
            batch.place(&map, segment, &atlas::lexical_point(&bytes[range.clone()]))?;
        }
        self.commit(batch, name)?;
        // Term evidence first (TC-008 acceptance; TC-008B §3): the lexical atlas places near-identical boilerplate sections
        // closer to the question than the one section stating the asked fact, so segments are ranked by RustedDuck BM25
        // (`hybrid_search`, lexical channel only) over their decoded text; atlas neighbours only fill the remaining places.
        // The question itself is skipped.
        let mut seg = rustedduck::database::Database::default();
        let quote = |t: &str| t.replace('\'', "''");
        let mut rows = vec![];
        for (i, (r, _)) in doc.segments.iter().enumerate() {
            let t = String::from_utf8_lossy(&bytes[r.clone()]);
            if t.trim() != query.trim() { rows.push(format!("({i},'{}',NULL)", quote(&t))); }
        }
        let q: String = query.chars().filter(|c| !c.is_control()).take(2000).collect();
        let bm25 = |seg: &mut rustedduck::database::Database| -> Option<Vec<rustedduck::hybrid::HybridHit>> {
            seg.execute("CREATE TABLE seg(id BIGINT, body VARCHAR, emb DOUBLE[])").ok()?;
            for chunk in rows.chunks(256) { seg.execute(&format!("INSERT INTO seg VALUES {}", chunk.join(","))).ok()?; }
            let o = rustedduck::hybrid::HybridOptions { limit: k.max(1), prefetch: (4 * k).max(16), lexical_weight: 1.0, semantic_weight: 0.0, ..Default::default() };
            seg.hybrid_search("seg", "id", "body", "emb", &q, &[1.0], o).ok()
        };
        let scored: Vec<(f64, Range<usize>)> = if rows.is_empty() { vec![] } else { bm25(&mut seg).unwrap_or_default() }.into_iter()
            .filter(|h| h.lexical_score.is_some_and(|x| x > 0.0)).map(|h| (h.score, doc.segments[h.id as usize].0.clone())).collect();
        let mut hits: Vec<(Range<usize>, Vec<u8>)> = scored.into_iter().take(k).map(|(_, r)| (r.clone(), bytes[r].to_vec())).collect();
        let view = self.view(&map.name)?.ok_or(Error::Corrupt)?;
        // Source-aware (TC-007G item 5): the document filter runs inside the nearest search, so the k nearest segments of
        // this document are found however many segments of other documents lie closer (the former global 4k over-fetch
        // followed by filtering returned fewer than k, or farther ones, in that case).
        for h in view
            .near_in(&atlas::lexical_point(query.as_bytes()), k, &doc.revision.key)?
            .into_iter()
            .filter_map(|c| c.sources.iter().find(|o| o.document.key == doc.revision.key).map(|o| (o.bytes.clone(), c.content.to_vec())))
        {
            if hits.len() < k && !hits.iter().any(|x| x.0 == h.0) { hits.push(h); }
        }
        hits.sort_by_key(|h| h.0.start);
        Ok(hits)
    }
}

/// An import: the open transaction and what has to follow it.
struct Load<'k, 'p> {
    k: &'k mut Knowledge,
    places: &'p [Place<'p>],
    message: &'p str,
    tx: Option<DurableObjectTransaction>,
    links: Vec<Record>,
    /// For each map; those of segments stored before may be known.
    postings: Vec<[Vec<Record>; 2]>,
    /// Memory taken since the last commit.
    waiting: usize,
    done: Imported,
    _held: MemoryReservation,
}

impl<'k, 'p> Load<'k, 'p> {
    fn new(k: &'k mut Knowledge, places: &'p [Place<'p>], message: &'p str) -> Result<Self, Error> {
        let held = k.db.reserve_memory(IMPORT)?;
        Ok(Self {
            k,
            places,
            message,
            tx: None,
            links: vec![],
            postings: vec![Default::default(); places.len()],
            waiting: 0,
            done: Imported::default(),
            _held: held,
        })
    }

    fn tx(&mut self) -> Result<&mut DurableObjectTransaction, Error> {
        if self.tx.is_none() {
            self.tx = Some(begin(&self.k.db)?);
        }
        Ok(self.tx.as_mut().expect("just opened"))
    }

    fn put(&mut self, object: Object) -> Result<bool, Error> {
        self.waiting += object.1.len() + KEY;
        put_new(self.tx()?, object)
    }

    fn document(&mut self, name: &str, mut input: impl Read) -> Result<(), Error> {
        let document = document_key(name);
        let mut manifest = ManifestBuilder::new();
        let (mut buffer, mut end) = (vec![], false);
        while !end {
            let before = buffer.len();
            input.by_ref().take(1 << 20).read_to_end(&mut buffer).map_err(Error::Input)?;
            end = buffer.len() == before;
            let mut ranges = cut(&buffer);
            // The last range may go on.
            let rest = if end { None } else { ranges.pop() };
            let digests: Vec<_> = ranges.iter().map(|r| VersionStore::payload_digest(&buffer[r.clone()])).collect();
            let (mut stored, mut at) = (vec![], self.k.head()?);
            for (n, (range, digest)) in ranges.into_iter().zip(&digests).enumerate() {
                if n % BATCH == 0 {
                    // No segment is stored without its content, and the index
                    // of contents is much smaller than the tree of objects.
                    at = self.k.head()?;
                    let next = &digests[n..digests.len().min(n + BATCH)];
                    stored = self.k.store()?.has_payloads(next);
                    let keys: Vec<_> = next.iter().zip(&stored).filter(|x| *x.1).map(|x| segment_key(x.0)).collect();
                    self.k.store()?.prefetch(at, &keys, false).map_err(KnowledgeError::from)?;
                }
                let bytes = &buffer[range];
                if let Some((n, entries, object)) = manifest.push(digest, bytes) {
                    self.part(&document, n, &entries, Some(object))?;
                }
                // A commit in between may have stored it.
                let stored = stored[n % BATCH] || self.k.head()? != at;
                self.segment(Revision { key: segment_key(digest), digest: *digest }, bytes, stored)?;
                self.done.segments += 1;
                self.done.bytes += bytes.len() as u64;
                if self.waiting >= TRANSACTION {
                    self.flush()?;
                }
            }
            buffer.drain(..rest.map_or(buffer.len(), |r| r.start));
        }
        // From here on nothing commits until the manifest is in place.
        let (n, entries, object, manifest) = manifest.finish();
        self.part(&document, n, &entries, object)?;
        let (record, name) = document_record(&document);
        if self.put(name)? {
            self.links.push(record);
        }
        self.waiting += manifest.len() + KEY;
        self.tx()?.put(document, manifest)?;
        self.done.documents += 1;
        if self.waiting >= TRANSACTION { self.flush() } else { Ok(()) }
    }

    fn part(&mut self, document: &ObjectKey, n: u32, new: &[Entry], object: Option<Object>) -> Result<(), Error> {
        let before = stored_part(self.k.store()?, self.k.head()?, document, n);
        let count = self.links.len();
        part_records(document, n, new, before, &mut self.links);
        self.waiting += (self.links.len() - count) * 2 * size_of::<Record>();
        if let Some(object) = object {
            self.put(object)?;
        }
        Ok(())
    }

    /// `stored` is false only if the store surely does not have the segment.
    fn segment(&mut self, revision: Revision, bytes: &[u8], stored: bool) -> Result<(), Error> {
        let old = stored && self.k.store()?.get(self.k.head()?, &revision.key).map_err(KnowledgeError::from)?.is_some();
        if !old {
            self.waiting += bytes.len() + KEY;
            // One new in this transaction already has its addresses.
            if self.tx()?.is_staged(&revision.key) {
                return Ok(());
            }
            self.tx()?.put(revision.key.clone(), bytes.to_vec())?;
        }
        for (place, postings) in self.places.iter().zip(&mut self.postings) {
            if let Some(point) = (place.point)(bytes) {
                let code = morton(&place.map.quantize(&point)?, place.map.bits);
                let (record, _) = place.map.posting(code, &revision);
                self.waiting += 2 * size_of::<Record>();
                postings[usize::from(old)].push(record);
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Error> {
        let mut crowded = vec![];
        let maps = self.places.iter().map(|p| p.map);
        let postings: Vec<_> = maps.zip(self.postings.iter_mut().map(std::mem::take)).collect();
        for (map, [mut records, mut old]) in postings {
            let index = Index::load(self.k.store()?, self.k.head()?, &map.index())?;
            old.sort_unstable();
            for r in old {
                if !index.contains(&r)? {
                    records.push(r);
                }
            }
            define(self.tx()?, map)?;
            append_addresses(self.tx()?, map, records, &mut crowded)?;
        }
        let links = std::mem::take(&mut self.links);
        if append(self.tx()?, LINKS, links)? {
            crowded.push(LINKS.into());
        }
        let tx = self.tx.take().expect("opened above");
        self.k.finish(tx, self.message)?;
        self.waiting = 0;
        self.k.settle(crowded)
    }
}

/// A conversion of a store without indexes.
struct Convert<'k> {
    k: &'k mut Knowledge,
    at: CommitId,
    /// Maps met so far, with addresses that wait for the next commit.
    maps: BTreeMap<String, (Map, Vec<Record>, bool)>,
    links: Vec<Record>,
    pins: Vec<Object>,
    waiting: usize,
}

impl Convert<'_> {
    fn object(&mut self, key: &ObjectKey) -> Result<(), Error> {
        if is_document(key) {
            let (record, name) = document_record(key);
            self.links.push(record);
            self.waiting += KEY + name.1.len();
            self.pins.push(name);
            // The first storage format has no parts.
            const STEP: usize = 1 << 15;
            for step in 0.. {
                let entries = stored_part(self.k.store()?, self.at, key, 0);
                let Some(entries) = entries.chunks(STEP).nth(step) else { break };
                let count = self.links.len();
                part_records(key, 0, entries, &[], &mut self.links);
                self.waiting += (self.links.len() - count) * 2 * size_of::<Record>();
                self.room()?;
            }
        } else if Association::is_key(key) {
            let found = self.k.store()?.association(self.at, key, KnowledgeLimits::default())?;
            let bytes = self.k.store()?.get(self.at, key).map_err(KnowledgeError::from)?;
            let (Some((relation, _)), Some(bytes)) = (found, bytes) else { return Err(Error::Corrupt) };
            self.links.extend(relation_records(&relation, &VersionStore::payload_digest(bytes)));
            self.waiting += 4 * size_of::<Record>();
        } else if let Some(name) = key.name.strip_prefix("croc:region:").filter(|_| key.kind == ObjectKind::State) {
            let name = name.split(':').next().unwrap_or_default().to_owned();
            if !self.maps.contains_key(&name) {
                let map = Map::load(self.k.store()?, self.at, &name)?.ok_or(Error::Corrupt)?;
                self.maps.insert(name.clone(), (map, vec![], true));
            }
            let map = self.maps[&name].0.clone();
            let mut done = 0;
            loop {
                // Read on after each commit; the object itself is not copied.
                let bytes = self.k.store()?.get(self.at, key).map_err(KnowledgeError::from)?.ok_or(Error::Corrupt)?;
                let mut part = vec![];
                let mut n = 0;
                let stop = map.decode_region(bytes, |code, revision| {
                    n += 1;
                    if n > done {
                        part.push(map.posting(code, &revision));
                    }
                    if part.len() < 1 << 13 { Ok(()) } else { Err(()) }
                });
                if stop == Ok(false) {
                    return Err(Error::Corrupt);
                }
                done = n;
                for (record, pin) in part {
                    self.maps.get_mut(&name).expect("known map").1.push(record);
                    self.waiting += 2 * size_of::<Record>() + pin.as_ref().map_or(0, |p| p.1.len() + KEY);
                    self.pins.extend(pin);
                }
                self.room()?;
                if stop.is_ok() {
                    break;
                }
            }
        }
        self.room()
    }

    fn room(&mut self) -> Result<(), Error> {
        if self.waiting < TRANSACTION { Ok(()) } else { self.flush(false) }
    }

    fn flush(&mut self, last: bool) -> Result<(), Error> {
        let mut tx = begin(&self.k.db)?;
        let mut crowded = vec![];
        for pin in self.pins.drain(..) {
            put_new(&mut tx, pin)?;
        }
        for (map, records, first) in self.maps.values_mut() {
            // An interrupted attempt may have left both indexes half filled.
            if std::mem::take(first) {
                for name in [map.index(), map.pinned()] {
                    let mut writer = Writer::open(&mut tx, &name)?;
                    writer.reset();
                    writer.publish();
                    writer.finish()?;
                }
            }
            append_addresses(&mut tx, map, std::mem::take(records), &mut crowded)?;
        }
        let mut writer = Writer::open(&mut tx, LINKS)?;
        writer.append(std::mem::take(&mut self.links))?;
        if last {
            writer.publish();
        }
        if writer.crowded() {
            crowded.push(LINKS.into());
        }
        writer.finish()?;
        self.waiting = 0;
        self.k.finish(tx, "build indexes")?;
        self.k.settle(crowded)
    }
}

/// Read-only access to one version. Nothing is loaded in advance.
#[derive(Debug)]
pub struct View<'a> {
    pub store: &'a VersionStore,
    pub at: CommitId,
    pub graph: Graph<'a>,
    pub atlas: Atlas<'a>,
    _held: MemoryReservation,
}

/// A proposal with its evidence: where it is, how far, and its exact bytes.
#[derive(Debug, PartialEq)]
pub struct Candidate<'a> {
    pub revision: Revision,
    /// Squared grid distance in the map used.
    pub distance: u128,
    /// See [`Graph::sources`].
    pub sources: Vec<Occurrence>,
    pub content: &'a [u8],
}

impl<'a> View<'a> {
    /// Up to `k` nearest symbols. Segments count only while a current document
    /// contains them.
    /// The `k` nearest segments that occur in document `doc` (the filter is applied during the search).
    pub fn near_in(&self, point: &[f64], k: usize, doc: &ObjectKey) -> Result<Vec<Candidate<'a>>, Error> {
        let hits = self.atlas.nearest_where(point, k, |r| {
            Ok::<_, Error>(is_segment(&r.key) && self.graph.sources(&r.key)?.iter().any(|o| o.document.key == *doc))
        })?;
        let mut found = Vec::with_capacity(hits.len());
        for hit in hits {
            let sources = self.graph.sources(&hit.revision.key)?;
            let content = self.store.payload_by_digest(&hit.revision.digest).ok_or(Error::Corrupt)?;
            found.push(Candidate { revision: hit.revision, distance: hit.distance, sources, content });
        }
        Ok(found)
    }

    pub fn near(&self, point: &[f64], k: usize) -> Result<Vec<Candidate<'a>>, Error> {
        let hits = self.atlas.nearest_where(point, k, |r| {
            Ok::<_, Error>(!is_segment(&r.key) || self.graph.has_source(&r.key)?)
        })?;
        let mut found = Vec::with_capacity(hits.len());
        for hit in hits {
            let sources = self.graph.sources(&hit.revision.key)?;
            let content = self.store.payload_by_digest(&hit.revision.digest).ok_or(Error::Corrupt)?;
            found.push(Candidate { revision: hit.revision, distance: hit.distance, sources, content });
        }
        Ok(found)
    }
}
