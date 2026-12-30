//! CrocGraph: typed relations and ranking over one stored version.
//!
//! Relations and their freshness are RustedDuck associations; ranking is
//! RustedDuck's personalised PageRank. One sorted index in the store leads
//! from an object to its relations and from a segment to its documents. What
//! it points to is checked against the current version when it is read, so
//! nothing is loaded in advance. Scores order candidates; they prove nothing.

use crate::runs::{Corrupt, Index, Merged, Record, BATCH};
use crate::symbol::{entry_len, hex, is_segment, segment_key, Entry, Manifest, Object};
use rustedduck::graph::{
    GraphError, NodeName, PprOptions, StreamedGraph, StreamedGraphBuilder, StreamedGraphError,
};
use rustedduck::version::{
    Association, AssociationDirection, AssociationError, AssociationHit, AssociationIndexStats,
    AssociationRecall, CommitId, KnowledgeLimits, ObjectKey, ObjectKind, ReviewState, Revision, VersionDigest,
    VersionStore,
};
#[cfg(unix)]
use rustedduck::version::{DurableVersionError, DurableVersionStore, MemoryReservation};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::ops::Range;

/// Built-in relation from a document to each of its segments.
pub const CONTAINS: &str = "contains";
/// Most sources that [`Graph::sources`] returns.
pub const SOURCES: usize = 256;
/// Memory for the ranking of one graph; larger graphs use temporary files.
const RANKING: usize = 16 << 20;
/// Name of the index. Records: class, first half of the node name, then a
/// relation digest or a place.
pub(crate) const LINKS: &str = "links";
const DOCUMENT: u8 = 0;
const OUTGOING: u8 = 1;
const INCOMING: u8 = 2;
const HELD: u8 = 3;

/// Where a segment occurs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Occurrence {
    pub document: Revision,
    pub bytes: Range<usize>,
}

/// Weight of one relation type in ranking, along and against its direction.
/// Unlisted types are not followed, so unlike relations are never mixed
/// unless the caller asks for it.
#[derive(Clone, Copy, Debug)]
pub struct Follow<'a> {
    pub label: &'a str,
    pub forward: f64,
    pub backward: f64,
}

#[derive(Debug)]
pub enum Error {
    Relations(AssociationError),
    Ranking(StreamedGraphError),
    /// The memory account of the store has no room for a ranking.
    #[cfg(unix)]
    Memory(DurableVersionError),
    /// A document manifest or the index is invalid.
    Corrupt,
}
impl From<AssociationError> for Error {
    fn from(e: AssociationError) -> Self {
        Error::Relations(e)
    }
}
impl From<StreamedGraphError> for Error {
    fn from(e: StreamedGraphError) -> Self {
        Error::Ranking(e)
    }
}
impl From<Corrupt> for Error {
    fn from(_: Corrupt) -> Self {
        Error::Corrupt
    }
}

/// Name of an object in the index and in rankings. A segment is named by its
/// digest, anything else by a hash of its key.
pub(crate) fn node(key: &ObjectKey) -> NodeName {
    let digest = key.name.rsplit(':').next().filter(|_| is_segment(key));
    if let Some(digest) = digest.filter(|d| d.len() == 64 && d.is_ascii()) {
        let mut name = [0; 32];
        let ok = name.iter_mut().zip(digest.as_bytes().chunks(2)).all(|(b, pair)| {
            let n = std::str::from_utf8(pair).ok().and_then(|p| u8::from_str_radix(p, 16).ok());
            n.map(|n| *b = n).is_some()
        });
        if ok && segment_key(&name) == *key {
            return name;
        }
    }
    *blake3::hash(format!("{:?}:{}", key.kind, key.name).as_bytes()).as_bytes()
}

fn record(class: u8, node: &NodeName, rest: &[u8; 32]) -> Record {
    let mut r = [0; 49];
    r[0] = class;
    r[1..17].copy_from_slice(&node[..16]);
    r[17..].copy_from_slice(rest);
    r
}

/// Records of a relation, one per end.
pub(crate) fn relation_records(relation: &Association, digest: &VersionDigest) -> [Record; 2] {
    [
        record(OUTGOING, &node(&relation.source.key), digest),
        record(INCOMING, &node(&relation.target.key), digest),
    ]
}

/// A document in the index: its record, and the object that keeps its name.
pub(crate) fn document_record(document: &ObjectKey) -> (Record, Object) {
    let node = node(document);
    (record(DOCUMENT, &node, &node), (name_key(&node), document.name.as_bytes().to_vec()))
}

fn name_key(place: &[u8]) -> ObjectKey {
    ObjectKey::new(ObjectKind::State, format!("croc:name:{}", hex(&place[..28])))
}

/// Records from segments to one part of a document, without those that the
/// same part had `before`.
pub(crate) fn part_records(document: &ObjectKey, part: u32, new: &[Entry], before: &[Entry], out: &mut Vec<Record>) {
    let before: HashSet<&[u8]> = before.iter().map(|e| &e[..32]).collect();
    let mut place = node(document);
    place[28..].copy_from_slice(&part.to_be_bytes());
    for e in new.iter().filter(|e| !before.contains(&e[..32])) {
        out.push(record(HELD, e[..32].try_into().expect("32 bytes"), &place));
    }
}

/// Relations and documents of one version, read on demand.
#[derive(Debug)]
pub struct Graph<'a> {
    store: &'a VersionStore,
    at: CommitId,
    links: Index<'a>,
    #[cfg(unix)]
    db: &'a DurableVersionStore,
    /// Private directory for the temporary files of a ranking.
    directory: &'a std::path::Path,
}

fn usable(state: ReviewState) -> bool {
    matches!(state, ReviewState::Current | ReviewState::Untracked)
}

impl<'a> Graph<'a> {
    #[cfg(unix)]
    pub(crate) fn load(
        db: &'a DurableVersionStore,
        store: &'a VersionStore,
        at: CommitId,
        directory: &'a std::path::Path,
    ) -> Result<Self, Error> {
        Ok(Self { store, at, links: Index::load(store, at, LINKS)?, db, directory })
    }

    fn get(&self, key: &ObjectKey) -> Option<&'a [u8]> {
        self.store.get(self.at, key).ok().flatten()
    }

    /// Current documents that contain a segment, by name and position: the
    /// first [`SOURCES`] found. [`Graph::each_source`] visits all of them.
    pub fn sources(&self, segment: &ObjectKey) -> Result<Vec<Occurrence>, Error> {
        let mut found = vec![];
        self.each_source(segment, |o| {
            found.push(o);
            found.len() < SOURCES
        })?;
        found.sort_by(|a, b| (&a.document.key, a.bytes.start).cmp(&(&b.document.key, b.bytes.start)));
        Ok(found)
    }

    /// Visits every place of a segment in a current document until `f`
    /// returns false.
    pub fn each_source(&self, segment: &ObjectKey, mut f: impl FnMut(Occurrence) -> bool) -> Result<(), Error> {
        let segment = node(segment);
        let mut places = self.links.prefixed(&record(HELD, &segment, &[0; 32])[..17])?;
        // Most callers need one place, few need thousands.
        let (mut most, mut waiting) = (1, VecDeque::new());
        loop {
            if waiting.is_empty() {
                let records = places.batch(most)?;
                waiting.extend(self.documents(&records)?.into_iter().zip(records));
                most = BATCH.min(most * 8);
            }
            let Some((key, r)) = waiting.pop_front() else { break };
            let part = u32::from_be_bytes(r[45..].try_into().expect("4 bytes"));
            // The document may have lost the segment, or the whole part.
            let Ok(document) = self.store.revision(self.at, &key) else { continue };
            let manifest = self.get(&key).and_then(Manifest::parse).ok_or(Error::Corrupt)?;
            if part >= manifest.parts() {
                continue;
            }
            let (mut start, entries) = manifest.part(part, |k| self.get(k)).ok_or(Error::Corrupt)?;
            for e in entries {
                let end = start + entry_len(e) as u64;
                if e[..32] == segment {
                    let bytes = start as usize..end as usize;
                    if !f(Occurrence { document: document.clone(), bytes }) {
                        return Ok(());
                    }
                }
                start = end;
            }
        }
        Ok(())
    }

    /// Whether a current document contains the segment.
    pub fn has_source(&self, segment: &ObjectKey) -> Result<bool, Error> {
        let mut found = false;
        self.each_source(segment, |_| {
            found = true;
            false
        })?;
        Ok(found)
    }

    fn document(&self, place: &[u8]) -> Result<ObjectKey, Error> {
        let name = self.get(&name_key(place)).ok_or(Error::Corrupt)?;
        Ok(ObjectKey::new(ObjectKind::State, std::str::from_utf8(name).map_err(|_| Error::Corrupt)?))
    }

    /// The documents of several records, whose contents are read together.
    fn documents(&self, records: &[Record]) -> Result<Vec<ObjectKey>, Error> {
        let names: Vec<_> = records.iter().map(|r| name_key(&r[17..])).collect();
        self.store.prefetch(self.at, &names, true).map_err(AssociationError::from)?;
        let keys = records.iter().map(|r| self.document(&r[17..])).collect::<Result<Vec<_>, _>>()?;
        self.store.prefetch(self.at, &keys, true).map_err(AssociationError::from)?;
        Ok(keys)
    }

    /// Visits relations of the index, which are read together, until `f`
    /// returns false.
    fn relations(
        &self,
        mut edges: Merged,
        mut f: impl FnMut(Association, bool, Revision) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        loop {
            let records = edges.batch(BATCH)?;
            let keys: Vec<_> =
                records.iter().map(|r| Association::key_of(&r[17..].try_into().expect("32 bytes"))).collect();
            self.store.prefetch_associations(self.at, &keys)?;
            for r in &records {
                let (a, active, revision) = self.relation(r)?;
                if !f(a, active, revision)? {
                    return Ok(());
                }
            }
            if records.is_empty() {
                return Ok(());
            }
        }
    }

    /// One relation of the index and whether it is active.
    fn relation(&self, r: &Record) -> Result<(Association, bool, Revision), Error> {
        let digest = r[17..].try_into().expect("32 bytes");
        let key = Association::key_of(&digest);
        let (relation, active) =
            self.store.association(self.at, &key, KnowledgeLimits::default())?.ok_or(Error::Corrupt)?;
        Ok((relation, active, Revision { key, digest }))
    }

    /// Counts all stored relations. Reads each of them.
    pub fn stats(&self) -> Result<AssociationIndexStats, Error> {
        let mut stats = AssociationIndexStats::default();
        self.relations(self.links.prefixed(&[OUTGOING])?, |_, active, revision| {
            stats.records += 1;
            stats.active += usize::from(active);
            stats.inactive += usize::from(!active);
            stats.record_bytes += self.get(&revision.key).map_or(0, <[u8]>::len);
            Ok(true)
        })?;
        Ok(stats)
    }

    /// Breadth-first retrieval along active relations, nearest first, then by
    /// key of the neighbour and of the relation. A parent is the seed or an
    /// earlier hit. Memory depends on `limit` alone.
    pub fn recall(
        &self,
        seed: &ObjectKey,
        direction: AssociationDirection,
        label: Option<&str>,
        depth: usize,
        limit: usize,
    ) -> Result<AssociationRecall, Error> {
        let state = self.store.review_state(self.at, seed, KnowledgeLimits::default());
        let state = state.map_err(AssociationError::from)?;
        if !usable(state) {
            return Err(AssociationError::ReviewRequired(seed.clone(), state).into());
        }
        let revision = self.store.revision(self.at, seed).map_err(AssociationError::from)?;
        let mut result = AssociationRecall { at: self.at, seed: revision, hits: vec![], edge_visits: 0 };
        let mut seen = BTreeSet::from([seed.clone()]);
        let mut queue = VecDeque::from([(seed.clone(), 0)]);
        while let Some((parent, distance)) = queue.pop_front() {
            if distance >= depth || result.hits.len() >= limit {
                break;
            }
            // Only the first of the new neighbours can still become hits.
            let room = limit - result.hits.len();
            let mut next = BTreeMap::<(ObjectKey, ObjectKey), AssociationHit>::new();
            let name = node(&parent);
            for (class, forward) in [(OUTGOING, true), (INCOMING, false)] {
                if direction == if forward { AssociationDirection::Incoming } else { AssociationDirection::Outgoing } {
                    continue;
                }
                let edges = self.links.prefixed(&record(class, &name, &[0; 32])[..17])?;
                self.relations(edges, |a, active, relation| {
                    result.edge_visits += 1;
                    let (from, to) = if forward { (a.source, a.target) } else { (a.target, a.source) };
                    if !active || from.key != parent || label.is_some_and(|l| l != a.label) || seen.contains(&to.key) {
                        return Ok(true);
                    }
                    let order = (to.key.clone(), relation.key.clone());
                    // One entry per neighbour, by its first relation.
                    let twin = next.range((to.key.clone(), least_key())..).next().filter(|n| n.0 .0 == to.key);
                    match twin.map(|n| n.0.clone()) {
                        Some(old) if old < order => return Ok(true),
                        Some(old) => drop(next.remove(&old)),
                        None => {}
                    }
                    let hit = AssociationHit {
                        revision: to,
                        distance: distance + 1,
                        parent: parent.clone(),
                        relation,
                        label: a.label,
                        forward,
                    };
                    next.insert(order, hit);
                    if next.len() > room {
                        next.pop_last();
                    }
                    Ok(true)
                })?;
            }
            for hit in next.into_values() {
                seen.insert(hit.revision.key.clone());
                queue.push_back((hit.revision.key.clone(), distance + 1));
                result.hits.push(hit);
            }
        }
        Ok(result)
    }

    /// Transition graph for one relation policy, reusable for many seeds.
    pub fn ranking(&self, policy: &[Follow]) -> Result<Ranking<'_, 'a>, Error> {
        // The builder's buffers and those of its files.
        #[cfg(unix)]
        let held = self.db.reserve_memory(RANKING + (4 << 20)).map_err(Error::Memory)?;
        let mut builder = StreamedGraphBuilder::new(self.directory, RANKING);
        let mut add = |a: &NodeName, b: &NodeName, f: &Follow| {
            builder.push(*a, *b, f.forward)?;
            builder.push(*b, *a, f.backward)
        };
        for follow in policy.iter().filter(|f| f.label == CONTAINS) {
            let mut documents = self.links.prefixed(&[DOCUMENT])?;
            loop {
                let records = documents.batch(BATCH)?;
                if records.is_empty() {
                    break;
                }
                for key in self.documents(&records)? {
                    let Some(bytes) = self.get(&key) else { continue };
                    let manifest = Manifest::parse(bytes).ok_or(Error::Corrupt)?;
                    let document = node(&key);
                    for n in 0..manifest.parts() {
                        for e in manifest.part(n, |k| self.get(k)).ok_or(Error::Corrupt)?.1 {
                            add(&document, e[..32].try_into().expect("32 bytes"), follow)?;
                        }
                    }
                }
            }
        }
        if policy.iter().any(|f| f.label != CONTAINS) {
            self.relations(self.links.prefixed(&[OUTGOING])?, |a, active, _| {
                for follow in policy.iter().filter(|f| active && f.label == a.label) {
                    add(&node(&a.source.key), &node(&a.target.key), follow)?;
                }
                Ok(true)
            })?;
        }
        let graph = builder.finish()?;
        Ok(Ranking {
            graph,
            links: self,
            two_step: false,
            #[cfg(unix)]
            _held: held,
        })
    }

    /// Like [`Graph::ranking`] for a CONTAINS-only policy, but built over the connected component of the seed
    /// documents only: personalised PageRank never moves mass out of the seeds' component (restart and dangling mass
    /// return to the seeds), so every score is the same as on the whole graph, while documents outside it are never
    /// read. The edge multiset inside the component is the one the full build pushes (each document's manifest).
    /// Other policies fall back to the full build.
    pub fn ranking_around(&self, policy: &[Follow], seeds: &[ObjectKey]) -> Result<Ranking<'_, 'a>, Error> {
        if policy.iter().any(|f| f.label != CONTAINS) {
            return self.ranking(policy);
        }
        #[cfg(unix)]
        let held = self.db.reserve_memory(RANKING + (4 << 20)).map_err(Error::Memory)?;
        let mut builder = StreamedGraphBuilder::new(self.directory, RANKING);
        let (forward, backward): (f64, f64) = (policy.iter().map(|f| f.forward).sum(), policy.iter().map(|f| f.backward).sum());
        let (mut documents, mut segments) = (BTreeSet::new(), HashSet::new());
        // occurrences (document, segment, multiplicity) of the component, kept for the two-step choice up to a bound
        let mut occurrences: BTreeMap<(NodeName, NodeName), f64> = BTreeMap::new();
        let mut streamed = false;
        let mut queue: VecDeque<ObjectKey> = seeds.iter().filter(|k| documents.insert((*k).clone())).cloned().collect();
        while let Some(key) = queue.pop_front() {
            let Some(bytes) = self.get(&key) else { continue };
            let Some(manifest) = Manifest::parse(bytes) else { continue }; // a seed that is no document
            let document = node(&key);
            for n in 0..manifest.parts() {
                for e in manifest.part(n, |k| self.get(k)).ok_or(Error::Corrupt)?.1 {
                    let segment: NodeName = e[..32].try_into().expect("32 bytes");
                    if streamed {
                        for f in policy {
                            builder.push(document, segment, f.forward)?;
                            builder.push(segment, document, f.backward)?;
                        }
                    } else {
                        *occurrences.entry((document, segment)).or_default() += 1.0;
                        // ponytail: two-step only for components up to 2^20 occurrences; larger ones stream bipartite
                        if occurrences.len() > 1 << 20 {
                            for ((d, s), m) in std::mem::take(&mut occurrences) {
                                builder.push(d, s, m * forward)?;
                                builder.push(s, d, m * backward)?;
                            }
                            streamed = true;
                        }
                    }
                    if segments.insert(segment) {
                        self.each_source(&segment_key(&segment), |o| {
                            if documents.insert(o.document.key.clone()) {
                                queue.push_back(o.document.key.clone());
                            }
                            true
                        })?;
                    }
                }
            }
        }
        // Two-step operator Dokument -> Abschnitt -> Dokument (exact for document scores, see Ranking::rank) when it is cheaper:
        // per iteration 3 visits per node plus one per edge; the two-step form needs half the iterations.
        let mut two_step = false;
        if !streamed && forward > 0.0 && backward > 0.0 {
            let mut by_segment: BTreeMap<NodeName, Vec<(NodeName, f64)>> = BTreeMap::new();
            for (&(d, s), &m) in &occurrences { by_segment.entry(s).or_default().push((d, m)); }
            let docs: BTreeSet<NodeName> = occurrences.keys().map(|k| k.0).collect();
            let bipartite = 3 * (docs.len() + by_segment.len()) + 2 * occurrences.len();
            let folded = 3 * docs.len() + by_segment.values().map(|l| l.len() * l.len()).sum::<usize>();
            two_step = folded < 2 * bipartite;
            if two_step {
                for list in by_segment.values() {
                    let degree: f64 = list.iter().map(|x| x.1).sum();
                    for &(i, mi) in list { for &(j, mj) in list { builder.push(i, j, mi * mj / degree)?; } }
                }
            }
        }
        if !two_step {
            for ((d, s), m) in occurrences {
                builder.push(d, s, m * forward)?;
                builder.push(s, d, m * backward)?;
            }
        }
        let graph = builder.finish()?;
        Ok(Ranking {
            graph,
            links: self,
            two_step,
            #[cfg(unix)]
            _held: held,
        })
    }

    /// The key behind a node name.
    fn key(&self, name: &NodeName) -> Result<ObjectKey, Error> {
        let segment = segment_key(name);
        if self.get(&segment).is_some() {
            return Ok(segment);
        }
        if let Ok(document) = self.document(name) {
            if node(&document) == *name {
                return Ok(document);
            }
        }
        for class in [OUTGOING, INCOMING] {
            let mut edges = self.links.prefixed(&record(class, name, &[0; 32])[..17])?;
            while let Some(r) = edges.next()? {
                let (a, ..) = self.relation(&r)?;
                let key = if class == OUTGOING { a.source.key } else { a.target.key };
                if node(&key) == *name {
                    return Ok(key);
                }
            }
        }
        Err(Error::Corrupt)
    }
}

/// Not greater than any key of an object.
fn least_key() -> ObjectKey {
    ObjectKey::new(ObjectKind::Fact, "")
}

#[derive(Debug)]
pub struct Ranking<'g, 'a> {
    graph: StreamedGraph,
    links: &'g Graph<'a>,
    /// Graph over documents only (two-step operator): damping d², scores scaled by 1/(1+d), segments not ranked.
    two_step: bool,
    #[cfg(unix)]
    _held: MemoryReservation,
}

impl Ranking<'_, '_> {
    /// Personalised PageRank around weighted seeds, best first. Among equal
    /// scores segments are ordered by digest. Seeds without any followed
    /// relation are skipped; without a usable seed the result is empty.
    pub fn rank(&self, seeds: &[(&ObjectKey, f64)], limit: usize) -> Result<Vec<(ObjectKey, f64)>, Error> {
        let mut usable = vec![];
        for (key, weight) in seeds {
            let name = node(key);
            if self.graph.contains(&name).map_err(StreamedGraphError::Io)? {
                usable.push((name, *weight));
            }
        }
        if usable.is_empty() {
            return Ok(vec![]);
        }
        // Any graph size: the number of iterations is limited, not the work.
        let mut options = PprOptions { max_work: usize::MAX, ..PprOptions::default() };
        // Document seeds on a bipartite graph: every second step returns to the documents, so the document part of the fixed
        // point is the PPR of the two-step operator with damping d², times 1/(1+d).
        let d = options.damping;
        if self.two_step { options.damping = d * d; }
        let mut result = self.graph.personalized_pagerank(&usable, options, limit)?;
        if self.two_step { for r in &mut result.ranked { r.1 /= 1.0 + d; } }
        if !result.converged {
            return Err(StreamedGraphError::Graph(GraphError::NumericalFailure).into());
        }
        result.ranked.iter().map(|(name, score)| Ok((self.links.key(name)?, *score))).collect()
    }
}
