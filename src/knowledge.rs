//! The integrated path: ingestion, symbols, relations, addresses, retrieval,
//! reconstruction. One RustedDuck version store holds everything, and one
//! batch is one atomic commit.

use crate::atlas::{self, morton, placeable, Atlas, Map};
use crate::graph::{self, Graph, Occurrence, CONTAINS};
use crate::symbol::{is_segment, Document, Object, Symbol};
use rustedduck::version::{
    Association, AssociationError, CommitId, DurableVersionError, DurableVersionLimits,
    DurableVersionStore, Edit, KnowledgeError, ObjectKey, ObjectTxError, ObjectTxLimits,
    ReadViewLimits, Revision, VersionStore,
};
use std::collections::BTreeMap;
use std::path::Path;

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

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "knowledge store: {self:?}")
    }
}
impl std::error::Error for Error {}

/// Changes prepared without touching the store.
#[derive(Debug, Default)]
pub struct Batch {
    objects: BTreeMap<ObjectKey, Vec<u8>>,
    relations: Vec<Association>,
    maps: BTreeMap<String, (Map, Vec<(u128, Revision)>)>,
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
/// One account for everything the store holds in memory: pages of contents,
/// directories, lookup indexes and versions, open transactions, and versions
/// since the last checkpoint. RustedDuck loads the rest on demand.
/// The indexes of a [`View`] and prepared batches are outside of it.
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

#[derive(Debug)]
pub struct Knowledge {
    db: DurableVersionStore,
}

const BRANCH: &str = "main";

impl Knowledge {
    /// Opens or creates the store in an existing directory.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self { db: DurableVersionStore::open(directory, limits().0)? })
    }

    pub fn store(&self) -> Result<&VersionStore, Error> {
        Ok(self.db.store()?)
    }

    pub fn head(&self) -> Result<CommitId, Error> {
        Ok(self.store()?.head(BRANCH).map_err(KnowledgeError::from)?)
    }

    /// Writes the whole batch or nothing. Repeating it adds no version.
    pub fn commit(&mut self, batch: Batch, message: &str) -> Result<CommitId, Error> {
        let (_, limits) = limits();
        // The view refers to stored contents; it does not load them.
        let view = ReadViewLimits { max_objects: usize::MAX, max_payload_bytes: usize::MAX };
        let mut tx = self.db.begin_object_transaction(BRANCH, view, limits)?;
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
            for edit in relation.into_edits()? {
                if let Edit::Put(key, bytes) = edit {
                    tx.put(key, bytes)?;
                }
            }
        }
        for (name, (map, points)) in batch.maps {
            let definition = map.encode();
            match tx.get(&map.key())? {
                Some(old) if old != definition => return Err(Error::MapChanged(name)),
                Some(_) => {}
                None => tx.put(map.key(), definition)?,
            }
            let mut failed = None;
            let regions = map.regions(&points, |key| match tx.get(key) {
                Ok(bytes) => bytes.map(<[u8]>::to_vec),
                Err(e) => {
                    failed = Some(e);
                    None
                }
            })?;
            if let Some(e) = failed {
                return Err(e.into());
            }
            for (key, bytes) in regions {
                tx.put(key, bytes)?;
            }
        }
        Ok(self.db.commit_object_transaction(tx, message, limits)?.commit)
    }

    /// Indexes of the newest version for the named maps.
    pub fn view(&self, map: &str) -> Result<Option<View<'_>>, Error> {
        let (store, at) = (self.store()?, self.head()?);
        let Some(map) = Map::load(store, at, map)? else { return Ok(None) };
        Ok(Some(View { store, at, graph: Graph::load(store, at)?, atlas: Atlas::load(store, at, map)? }))
    }
}

/// Read-only indexes of one version. Rebuildable; nothing here is stored.
#[derive(Debug)]
pub struct View<'a> {
    pub store: &'a VersionStore,
    pub at: CommitId,
    pub graph: Graph,
    pub atlas: Atlas,
}

/// A proposal with its evidence: where it is, how far, and its exact bytes.
#[derive(Debug, PartialEq)]
pub struct Candidate<'a> {
    pub revision: Revision,
    /// Squared grid distance in the map used.
    pub distance: u128,
    pub sources: &'a [Occurrence],
    pub content: &'a [u8],
}

impl View<'_> {
    /// Up to `k` nearest symbols. Segments count only while a current document
    /// contains them.
    pub fn near(&self, point: &[f64], k: usize) -> Result<Vec<Candidate<'_>>, Error> {
        let mut fetch = k;
        loop {
            let hits = self.atlas.nearest(point, fetch)?;
            let exhausted = hits.len() < fetch;
            let mut found = vec![];
            for hit in hits {
                let sources = self.graph.sources(&hit.revision.key);
                let content = self.store.get(self.at, &hit.revision.key).map_err(KnowledgeError::from)?;
                let live = !sources.is_empty() || !is_segment(&hit.revision.key);
                if let (true, Some(content)) = (live, content) {
                    found.push(Candidate { revision: hit.revision, distance: hit.distance, sources, content });
                }
            }
            if found.len() >= k || exhausted {
                found.truncate(k);
                return Ok(found);
            }
            // Superseded segments took the places; look further out.
            fetch *= 2;
        }
    }
}
