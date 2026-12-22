//! CrocGraph: typed relations and ranking over one stored version.
//!
//! Relations, freshness and traversal are RustedDuck associations; ranking is
//! RustedDuck's personalised PageRank. Which segment belongs to which document
//! is read from the manifests, so it is never stored twice. Scores order
//! candidates; they prove nothing.

use crate::symbol::{is_document, manifest};
use rustedduck::graph::{Edge, GraphError, PprOptions, Seed, WeightedGraph};
use rustedduck::version::{
    AssociationError, AssociationIndex, AssociationLimits, CommitId, ObjectKey, Revision, VersionStore,
};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// Built-in relation from a document to each of its segments.
pub const CONTAINS: &str = "contains";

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
    Ranking(GraphError),
    /// A document manifest is invalid.
    Corrupt,
}
impl From<AssociationError> for Error {
    fn from(e: AssociationError) -> Self {
        Error::Relations(e)
    }
}
impl From<GraphError> for Error {
    fn from(e: GraphError) -> Self {
        Error::Ranking(e)
    }
}

#[derive(Debug)]
pub struct Graph {
    relations: AssociationIndex,
    sources: BTreeMap<ObjectKey, Vec<Occurrence>>,
}

impl Graph {
    pub fn load(store: &VersionStore, at: CommitId) -> Result<Self, Error> {
        // RustedDuck's own knowledge limits (objects, edges, bytes) still apply.
        let limits = AssociationLimits {
            max_records: 1_000_000,
            max_record_bytes: 256 << 20,
            ..Default::default()
        };
        let relations = store.association_index(at, limits)?;
        let mut sources = BTreeMap::<ObjectKey, Vec<Occurrence>>::new();
        let commit = store.get_commit(at).map_err(AssociationError::from)?;
        for (key, id) in commit.snapshot().iter().filter(|(k, _)| is_document(k)) {
            let document = store.revision(at, key).map_err(AssociationError::from)?;
            let parts = store.content(*id).and_then(manifest).ok_or(Error::Corrupt)?;
            for (bytes, segment) in parts {
                let occurrence = Occurrence { document: document.clone(), bytes };
                sources.entry(segment).or_default().push(occurrence);
            }
        }
        Ok(Self { relations, sources })
    }

    /// Stored relations: traversal with provenance, counts, stale records.
    pub fn relations(&self) -> &AssociationIndex {
        &self.relations
    }

    /// Current documents containing a segment; empty once none does.
    pub fn sources(&self, segment: &ObjectKey) -> &[Occurrence] {
        self.sources.get(segment).map_or(&[], Vec::as_slice)
    }

    /// Transition graph for one relation policy, reusable for many seeds.
    pub fn ranking(&self, policy: &[Follow]) -> Result<Ranking, Error> {
        let mut nodes = Nodes::default();
        let mut edges = vec![];
        let mut add = |a: &ObjectKey, b: &ObjectKey, f: &Follow| {
            let (source, target) = (nodes.id(a), nodes.id(b));
            for (source, target, weight) in [(source, target, f.forward), (target, source, f.backward)] {
                if weight != 0.0 {
                    edges.push(Edge { source, target, weight });
                }
            }
        };
        for follow in policy {
            if follow.label == CONTAINS {
                for (segment, places) in &self.sources {
                    for place in places {
                        add(&place.document.key, segment, follow);
                    }
                }
            }
            for (a, b, label, _) in self.relations.edges() {
                if label == follow.label {
                    add(a, b, follow);
                }
            }
        }
        let ids: Vec<i64> = (0..nodes.keys.len() as i64).collect();
        Ok(Ranking { graph: WeightedGraph::new(&ids, &edges)?, nodes })
    }
}

#[derive(Debug, Default)]
struct Nodes {
    keys: Vec<ObjectKey>,
    ids: HashMap<ObjectKey, i64>,
}

impl Nodes {
    fn id(&mut self, key: &ObjectKey) -> i64 {
        if let Some(&id) = self.ids.get(key) {
            return id;
        }
        let id = self.keys.len() as i64;
        self.keys.push(key.clone());
        self.ids.insert(key.clone(), id);
        id
    }
}

#[derive(Debug)]
pub struct Ranking {
    graph: WeightedGraph,
    nodes: Nodes,
}

impl Ranking {
    /// Personalised PageRank around weighted seeds. Seeds without any followed
    /// relation are skipped; without a usable seed the result is empty.
    pub fn rank(&self, seeds: &[(&ObjectKey, f64)], limit: usize) -> Result<Vec<(&ObjectKey, f64)>, Error> {
        let seeds: Vec<Seed> = seeds
            .iter()
            .filter_map(|&(key, weight)| Some(Seed { node: *self.nodes.ids.get(key)?, weight }))
            .collect();
        if seeds.is_empty() {
            return Ok(vec![]);
        }
        let result = self.graph.personalized_pagerank(&seeds, PprOptions::default())?;
        if !result.converged {
            return Err(GraphError::NumericalFailure.into());
        }
        let key = |node: i64| &self.nodes.keys[node as usize];
        Ok(result.ranked(limit).into_iter().map(|r| (key(r.node), r.score)).collect())
    }
}
