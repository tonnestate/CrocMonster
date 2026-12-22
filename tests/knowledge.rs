//! Ingestion → symbols → relations → addresses → retrieval → reconstruction,
//! against a real durable store.
#![cfg(unix)]

use crocmonster::atlas::{lexical_map, lexical_point, Map};
use crocmonster::graph::{Follow, CONTAINS};
use crocmonster::ir::{Builder, Limits, Value};
use crocmonster::knowledge::{Batch, Error, Knowledge};
use crocmonster::symbol::{document_key, reconstruct, Document, Symbol};
use crocmonster::version::{AssociationDirection, ObjectKind, Revision};
use crocmonster::BitVector;
use std::path::PathBuf;

const LIMITS: Limits = Limits { max_nodes: 100, max_total_bits: 1 << 20 };

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("croc-knowledge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const A: &str = "# Kernels\n\nPopulation count of packed words.\n\nShared closing paragraph.\n\n";
const B: &str = "# Orchards\n\nApple trees need regular pruning in winter.\n\nShared closing paragraph.\n\n";

fn add(batch: &mut Batch, name: &str, text: &[u8]) -> Document {
    let document = batch.document(name, text).unwrap();
    for (range, segment) in &document.segments {
        batch.place(&lexical_map(), segment, &lexical_point(&text[range.clone()])).unwrap();
    }
    document
}

#[test]
fn integrated_path_survives_reopening() {
    let dir = Dir::new("path");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let mut batch = Batch::default();
    let a = add(&mut batch, "a.md", A.as_bytes());
    let b = add(&mut batch, "b.md", B.as_bytes());
    // All four symbol classes, with relations to their sources.
    let mut p = Builder::new(LIMITS);
    let (x, y) = (p.input(65).unwrap(), p.input(65).unwrap());
    let d = p.xor(x, y).unwrap();
    let out = p.popcount(d).unwrap();
    let hamming = p.finish(out).unwrap();
    let vector = Value::Bits(BitVector::from_indices(65, &[0, 63, 64]).unwrap());
    let statement = "∀x∈𝔽₂ⁿ: |x| = Σ xᵢ  (n ≤ 2⁶⁴)";
    let symbols = [
        ("raw", Symbol::Lexical(vec![0, 255, 10])),
        ("weight", Symbol::Semantic(statement.into())),
        ("vector", Symbol::Algebraic(vector.clone())),
        ("hamming", Symbol::Executable(hamming.clone())),
    ];
    let revisions: Vec<Revision> =
        symbols.iter().map(|(name, s)| batch.symbol(name, s).unwrap()).collect();
    batch.relate(&revisions[3], "implements", &revisions[1]).unwrap();
    batch.relate(&revisions[1], "stated-in", &a.revision).unwrap();
    batch.relate(&b.revision, "cites", &a.revision).unwrap();
    let first = k.commit(batch, "first").unwrap();
    drop(k);

    let k = Knowledge::open(&dir.0).unwrap();
    let view = k.view("lexical-v1").unwrap().unwrap();
    assert_eq!(view.at, first);
    assert_eq!(view.atlas.map(), &lexical_map());
    // Six segments, one of them shared by both documents.
    assert_eq!((a.segments.len() + b.segments.len(), view.atlas.len()), (6, 5));
    // Selective retrieval names source, position and exact bytes.
    let hit = &view.near(&lexical_point(b"pruning apple trees in winter, regular need"), 1).unwrap()[0];
    assert_eq!(hit.sources.len(), 1);
    assert_eq!(hit.sources[0].document, b.revision);
    assert_eq!(hit.content, &B.as_bytes()[hit.sources[0].bytes.clone()]);
    let shared = view.near(&lexical_point(b"Shared closing paragraph."), 1).unwrap();
    assert_eq!((shared[0].distance, shared[0].sources.len()), (0, 2));
    // Exact reconstruction of documents and symbols; the program still runs.
    assert_eq!(reconstruct(view.store, view.at, "a.md").unwrap(), A.as_bytes());
    assert_eq!(reconstruct(view.store, view.at, "b.md").unwrap(), B.as_bytes());
    assert_eq!(reconstruct(view.store, view.at, "c.md"), None);
    for ((_, symbol), revision) in symbols.iter().zip(&revisions) {
        let bytes = view.store.get(view.at, &revision.key).unwrap().unwrap();
        let loaded = Symbol::decode(revision.key.kind, bytes, LIMITS).unwrap();
        assert_eq!(loaded, *symbol);
        if let Symbol::Executable(program) = loaded {
            assert_eq!(program.hash(), hamming.hash());
            let Value::Bits(v) = &vector else { unreachable!() };
            assert_eq!(program.run(&[v.clone(), BitVector::zero(65)]).unwrap(), Value::Count(3));
        }
    }
    // Typed traversal with direction and label.
    let recall = |label, direction| {
        let r = view.graph.relations().recall(view.store, &revisions[3].key, direction, label, 3, 9);
        r.unwrap().hits.into_iter().map(|h| h.revision).collect::<Vec<_>>()
    };
    assert_eq!(recall(None, AssociationDirection::Outgoing), [revisions[1].clone(), a.revision.clone()]);
    assert_eq!(recall(Some("implements"), AssociationDirection::Outgoing), [revisions[1].clone()]);
    assert!(recall(None, AssociationDirection::Incoming).is_empty());
    // Ranking follows only the relation types it is given.
    let both = |label| Follow { label, forward: 1.0, backward: 1.0 };
    let seed = [(&a.segments[1].1.key, 1.0)];
    let ranked = |policy: &[Follow]| -> Vec<String> {
        let ranking = view.graph.ranking(policy).unwrap();
        ranking.rank(&seed, 99).unwrap().into_iter().filter(|r| r.1 > 0.0).map(|r| r.0.name.clone()).collect()
    };
    let weight = &revisions[1].key.name;
    assert!(!ranked(&[both(CONTAINS)]).contains(weight));
    assert!(ranked(&[both(CONTAINS), both("stated-in")]).contains(weight));
    assert!(ranked(&[both("cites")]).is_empty());
}

#[test]
fn new_versions_retire_old_segments_and_relations() {
    let dir = Dir::new("versions");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let mut batch = Batch::default();
    let a = add(&mut batch, "a.md", A.as_bytes());
    let b = add(&mut batch, "b.md", B.as_bytes());
    batch.relate(&b.revision, "cites", &a.revision).unwrap();
    let first = k.commit(batch, "first").unwrap();
    // The same content again is no new version.
    let mut batch = Batch::default();
    add(&mut batch, "a.md", A.as_bytes());
    assert_eq!(k.commit(batch, "again").unwrap(), first);

    let changed = A.replace("packed words", "sparse rows");
    let mut batch = Batch::default();
    let new = add(&mut batch, "a.md", changed.as_bytes());
    assert_eq!(new.segments[0].1, a.segments[0].1);
    assert_ne!(new.segments[1].1, a.segments[1].1);
    k.commit(batch, "second").unwrap();
    let view = k.view("lexical-v1").unwrap().unwrap();
    // The old segment still has an address but no current source.
    let old = lexical_point(b"Population count of packed words.");
    assert_eq!(view.atlas.nearest(&old, 1).unwrap()[0].revision, a.segments[1].1);
    let near = view.near(&old, 9).unwrap();
    assert_eq!(near.len(), 5);
    assert!(near.iter().all(|c| c.revision != a.segments[1].1));
    assert_eq!(near[0].revision, new.segments[1].1);
    // The citation was made to the old version and is no longer followed.
    assert_eq!((view.graph.relations().stats().active, view.graph.relations().stats().inactive), (0, 1));
    // Both versions remain exactly recoverable.
    assert_eq!(reconstruct(view.store, first, "a.md").unwrap(), A.as_bytes());
    assert_eq!(reconstruct(view.store, view.at, "a.md").unwrap(), changed.as_bytes());

    // A changed named symbol loses its old address.
    let named = |k: &mut Knowledge, text: &str| {
        let mut batch = Batch::default();
        let r = batch.symbol("n", &Symbol::Semantic(text.into())).unwrap();
        batch.place(&lexical_map(), &r, &lexical_point(text.as_bytes())).unwrap();
        k.commit(batch, text).unwrap();
        r
    };
    named(&mut k, "granite boulders");
    let current = named(&mut k, "velvet curtains");
    let view = k.view("lexical-v1").unwrap().unwrap();
    assert_eq!(view.atlas.stale(), 1);
    let found = view.near(&lexical_point(b"granite boulders"), 99).unwrap();
    let found: Vec<_> = found.iter().filter(|c| c.revision.key.kind == ObjectKind::Fact).collect();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].revision, current);
}

#[test]
fn refused_batches_change_nothing() {
    let dir = Dir::new("refused");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let mut batch = Batch::default();
    let a = add(&mut batch, "a.md", A.as_bytes());
    let first = k.commit(batch, "first").unwrap();
    let digest = k.store().unwrap().snapshot_digest(first).unwrap();

    let missing = Document::new("missing", b"text").unwrap().revision;
    let mut batch = Batch::default();
    let n = batch.symbol("n", &Symbol::Semantic("new".into())).unwrap();
    batch.relate(&n, "cites", &missing).unwrap();
    assert!(matches!(k.commit(batch, ""), Err(Error::NotCurrent(key)) if key == document_key("missing")));

    let mut batch = Batch::default();
    batch.symbol("n", &Symbol::Semantic("new".into())).unwrap();
    batch.place(&lexical_map(), &missing, &[0.0; 8]).unwrap();
    assert!(matches!(k.commit(batch, ""), Err(Error::NotCurrent(_))));

    // A map name keeps its first definition.
    let other = Map { bits: 8, ..lexical_map() };
    let mut batch = Batch::default();
    batch.symbol("n", &Symbol::Semantic("new".into())).unwrap();
    batch.place(&other, &a.revision, &[0.0; 8]).unwrap();
    assert!(matches!(batch.place(&lexical_map(), &a.revision, &[0.0; 8]), Err(Error::MapChanged(_))));
    assert!(matches!(k.commit(batch, ""), Err(Error::MapChanged(_))));

    let mut batch = Batch::default();
    batch.symbol("n", &Symbol::Semantic("one".into())).unwrap();
    assert!(matches!(batch.symbol("n", &Symbol::Semantic("two".into())), Err(Error::Conflict(_))));
    assert!(matches!(batch.relate(&a.revision, CONTAINS, &n), Err(Error::Reserved)));
    assert!(matches!(batch.relate(&a.revision, "", &n), Err(Error::Relation(_))));
    assert!(batch.place(&lexical_map(), &a.revision, &[2.0; 8]).is_err());

    assert_eq!(k.head().unwrap(), first);
    drop(k);
    let k = Knowledge::open(&dir.0).unwrap();
    assert_eq!(k.store().unwrap().snapshot_digest(k.head().unwrap()).unwrap(), digest);
    assert!(k.view("unknown").unwrap().is_none());
}

/// Writer process for the crash test; does nothing in a normal run.
#[test]
fn crash_writer() {
    use std::io::Write;
    let Some(path) = std::env::var_os("CROC_CRASH_KNOWLEDGE") else { return };
    let mut k = Knowledge::open(path).unwrap();
    for n in k.store().unwrap().commit_count() - 1.. {
        let mut batch = Batch::default();
        add(&mut batch, &format!("{n}.md"), text(n).as_bytes());
        k.commit(batch, "").unwrap();
        println!("committed {n}");
        std::io::stdout().flush().unwrap();
    }
}

fn text(n: usize) -> String {
    format!("Paragraph {n}.\n\n").repeat(3) + &format!("End of {n}")
}

#[test]
fn killed_writer_leaves_only_whole_batches() {
    use std::io::{BufRead, BufReader};
    let dir = Dir::new("crash");
    let mut acknowledged = 0;
    for round in 1..=8 {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "crash_writer", "--nocapture"])
            .env("CROC_CRASH_KNOWLEDGE", &dir.0)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut fresh = 0;
        while fresh < 3 {
            fresh += usize::from(lines.next().expect("writer stopped").unwrap().contains("committed "));
        }
        std::thread::sleep(std::time::Duration::from_micros(700 * round));
        child.kill().unwrap();
        child.wait().unwrap();
        fresh += lines.map_while(Result::ok).filter(|l| l.contains("committed ")).count();
        acknowledged += fresh;
        let k = Knowledge::open(&dir.0).unwrap();
        let view = k.view("lexical-v1").unwrap().unwrap();
        let stored = view.store.commit_count() - 1;
        // One further commit may be durable without its acknowledgement.
        assert!(stored == acknowledged || stored == acknowledged + 1, "{stored} vs {acknowledged}");
        acknowledged = stored;
        for n in 0..stored {
            assert_eq!(reconstruct(view.store, view.at, &format!("{n}.md")).unwrap(), text(n).as_bytes());
        }
        // Two distinct segments per document, all addressed.
        assert_eq!((view.atlas.len(), view.atlas.stale()), (2 * stored, 0));
    }
}

/// 160 MiB of text: above the former 128 MiB ceiling of a transaction view
/// and above the memory given to stored contents.
#[test]
fn store_grows_beyond_its_content_memory() {
    let dir = Dir::new("paged");
    let part = |n: usize| -> Vec<u8> {
        let mut x = n as u64 + 1;
        (0..20 << 17)
            .flat_map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x.to_le_bytes()
            })
            .collect()
    };
    let mut k = Knowledge::open(&dir.0).unwrap();
    for n in 0..5 {
        let mut batch = Batch::default();
        batch.document(&format!("d{n}"), &part(n)).unwrap();
        k.commit(batch, "part").unwrap();
    }
    let mut batch = Batch::default();
    batch.document("small", A.as_bytes()).unwrap();
    k.commit(batch, "small").unwrap();
    drop(k);
    let k = Knowledge::open(&dir.0).unwrap();
    let (store, at) = (k.store().unwrap(), k.head().unwrap());
    for n in 0..5 {
        assert!(reconstruct(store, at, &format!("d{n}")).unwrap() == part(n));
    }
    assert_eq!(reconstruct(store, at, "small").unwrap(), A.as_bytes());
}
