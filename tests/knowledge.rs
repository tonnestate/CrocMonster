//! Ingestion → symbols → relations → addresses → retrieval → reconstruction,
//! against a real durable store.
#![cfg(unix)]

use crocmonster::atlas::{lexical_map, lexical_point, Map};
use crocmonster::graph::{Follow, CONTAINS};
use crocmonster::ir::{Builder, Limits, Value};
use crocmonster::knowledge::{Batch, Error, Knowledge, Place};
use crocmonster::symbol::{document_key, reconstruct, Document, Symbol};
use crocmonster::version::{AssociationDirection, ObjectKind, Revision};
use crocmonster::BitVector;
use std::io::Read;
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
    assert_eq!((a.segments.len() + b.segments.len(), view.atlas.count().unwrap()), (6, (5, 0)));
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
        let r = view.graph.recall(&revisions[3].key, direction, label, 3, 9);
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
    let relations = view.graph.stats().unwrap();
    assert_eq!((relations.active, relations.inactive), (0, 1));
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
    assert_eq!(view.atlas.count().unwrap().1, 1);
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
        assert_eq!(view.atlas.count().unwrap(), (2 * stored, 0));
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

fn near(k: &Knowledge, text: &str) -> Vec<(u128, Vec<u8>, Vec<(String, std::ops::Range<usize>)>)> {
    let view = k.view("lexical-v1").unwrap().unwrap();
    let hits = view.near(&lexical_point(text.as_bytes()), 20).unwrap();
    let sources = |c: &crocmonster::knowledge::Candidate| {
        c.sources.iter().map(|o| (o.document.key.name.clone(), o.bytes.clone())).collect()
    };
    hits.iter().map(|c| (c.distance, c.content.to_vec(), sources(c))).collect()
}

/// Documents of several sizes; the last has more segments than one part.
fn corpus() -> Vec<(String, Vec<u8>)> {
    let text = |d: usize, n: usize| (0..n).map(|i| format!("w{} x{} y{}\n\n", i % 7, i * d % 501, i)).collect::<String>();
    [0, 1, 3, 40, 700, 9000].iter().enumerate().map(|(d, &n)| (format!("{d}.md"), text(d, n).into_bytes())).collect()
}

fn import(k: &mut Knowledge, corpus: &[(String, Vec<u8>)]) {
    let map = lexical_map();
    let place = Place { map: &map, point: &|bytes| Some(lexical_point(bytes).to_vec()) };
    let documents = corpus.iter().map(|(name, text)| Ok((name.clone(), &text[..])));
    let done = k.import(documents, &[place], "import").unwrap();
    assert_eq!(done.documents, corpus.len() as u64);
    assert_eq!(done.bytes, corpus.iter().map(|c| c.1.len() as u64).sum::<u64>());
}

#[test]
fn import_equals_batches() {
    let (one, two) = (Dir::new("import-a"), Dir::new("import-b"));
    let (mut a, mut b) = (Knowledge::open(&one.0).unwrap(), Knowledge::open(&two.0).unwrap());
    let mut corpus = corpus();
    for round in 0..2 {
        import(&mut a, &corpus);
        for (name, text) in &corpus {
            let mut batch = Batch::default();
            add(&mut batch, name, text);
            b.commit(batch, "one").unwrap();
        }
        let (x, y) = (a.view("lexical-v1").unwrap().unwrap(), b.view("lexical-v1").unwrap().unwrap());
        assert_eq!(x.atlas.count().unwrap(), y.atlas.count().unwrap());
        for (name, text) in &corpus {
            assert_eq!(reconstruct(x.store, x.at, name).as_ref(), Some(text));
            assert_eq!(reconstruct(y.store, y.at, name).as_ref(), Some(text));
        }
        for query in ["w1 x3 y700", "w0", "x500 y8999 w4", "nothing"] {
            assert_eq!(near(&a, query), near(&b, query), "{query}");
        }
        // The same content again is no new version, for either way.
        let (before_a, before_b) = (a.head().unwrap(), b.head().unwrap());
        import(&mut a, &corpus);
        let mut batch = Batch::default();
        add(&mut batch, &corpus[5].0, &corpus[5].1);
        b.commit(batch, "again").unwrap();
        assert_eq!((a.head().unwrap(), b.head().unwrap()), (before_a, before_b), "{round}");
        // The maintained number of addresses equals the number of addresses.
        for k in [&a, &b] {
            let view = k.view("lexical-v1").unwrap().unwrap();
            let mut visited = 0;
            let all = |_| {
                visited += 1;
                true
            };
            view.atlas.within(&[0; 8], &[u16::MAX.into(); 8], all).unwrap();
            assert_eq!(view.atlas.count().unwrap(), (visited, 0));
        }
        // Shifts every segment of the long document, and shortens another.
        corpus[5].1.splice(0..0, *b"New first paragraph.\n\n");
        corpus[4].1.truncate(5000);
    }
}

#[test]
fn failed_import_keeps_whole_documents() {
    struct Broken(usize);
    impl Read for Broken {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            // More than one transaction before the error.
            if self.0 > 32_000_000 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            let n = out.len().min(8000);
            // Never repeats: shared contents would not fill a transaction.
            let mut x = self.0 as u64 + 1;
            for b in &mut out[..n] {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (x >> 56) as u8;
            }
            self.0 += n;
            Ok(n)
        }
    }
    let dir = Dir::new("broken");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let good: Box<dyn Read> = Box::new(A.as_bytes());
    let documents = [Ok(("a.md".into(), good)), Ok(("bad".into(), Box::new(Broken(0)) as Box<dyn Read>))];
    assert!(matches!(k.import(documents, &[], ""), Err(Error::Input(_))));
    drop(k);
    let k = Knowledge::open(&dir.0).unwrap();
    let (store, at) = (k.store().unwrap(), k.head().unwrap());
    assert!(store.commit_count() > 2, "{}", store.commit_count());
    assert_eq!(reconstruct(store, at, "a.md").unwrap(), A.as_bytes());
    assert_eq!(reconstruct(store, at, "bad"), None);
}

/// More places than any batch: all are visited, each exactly once.
#[test]
fn every_source_of_a_common_segment_is_visited() {
    let dir = Dir::new("common");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let corpus: Vec<(String, Vec<u8>)> =
        (0..6000).map(|d| (format!("{d}"), format!("shared words\n\nown {d}\n\n").into())).collect();
    import(&mut k, &corpus);
    let view = k.view("lexical-v1").unwrap().unwrap();
    let shared = &view.near(&lexical_point(b"shared words"), 1).unwrap()[0];
    let mut names = std::collections::BTreeSet::new();
    let mut visits = 0;
    let visit = |o: crocmonster::graph::Occurrence| {
        visits += 1;
        names.insert(o.document.key.name)
    };
    view.graph.each_source(&shared.revision.key, visit).unwrap();
    assert_eq!((visits, names.len()), (6000, 6000));
}

/// Many small versions: merges in progress must never change a result.
#[test]
fn small_batches_equal_one_import() {
    let (one, two) = (Dir::new("small-a"), Dir::new("small-b"));
    let (mut a, mut b) = (Knowledge::open(&one.0).unwrap(), Knowledge::open(&two.0).unwrap());
    let corpus: Vec<(String, Vec<u8>)> = (0..300usize)
        .map(|d| (format!("{d}.md"), (0..12).map(|i| format!("w{} x{}\n\n", d % 9, d * i)).collect::<String>().into()))
        .collect();
    import(&mut a, &corpus);
    for (d, (name, text)) in corpus.iter().enumerate() {
        let mut batch = Batch::default();
        let document = add(&mut batch, name, text);
        if d > 0 {
            let target = b.store().unwrap().revision(b.head().unwrap(), &document_key(&format!("{}.md", d / 2))).unwrap();
            batch.relate(&document.revision, "follows", &target).unwrap();
        }
        b.commit(batch, "one").unwrap();
    }
    for query in ["w1 x0", "w8 x200", "x17"] {
        assert_eq!(near(&a, query), near(&b, query));
    }
    let view = b.view("lexical-v1").unwrap().unwrap();
    assert_eq!(view.graph.stats().unwrap().active, 299);
    // The binary tree below document 1, level by level.
    let tree = |limit| {
        let r = view.graph.recall(&document_key("1.md"), AssociationDirection::Incoming, None, 3, limit).unwrap();
        r.hits.iter().map(|h| (h.distance, h.revision.key.name[9..].to_owned())).collect::<Vec<_>>()
    };
    let level = |n: usize, names: &[usize]| {
        let mut names: Vec<_> = names.iter().map(|d| format!("{d}.md")).collect();
        names.sort();
        names.into_iter().map(move |name| (n, name)).collect::<Vec<_>>()
    };
    let all = tree(99);
    assert_eq!(all[..2], level(1, &[2, 3]));
    assert_eq!(all.len(), 14);
    assert_eq!(tree(5), all[..5]);
    let both = |label| Follow { label, forward: 1.0, backward: 1.0 };
    let ranking = view.graph.ranking(&[both("follows"), both(CONTAINS)]).unwrap();
    let key = document_key("7.md");
    let ranked = ranking.rank(&[(&key, 1.0)], 5).unwrap();
    assert_eq!(ranked[0].0, key);
    assert!(ranked.is_sorted_by(|x, y| x.1 >= y.1));
}

/// A store as the first storage format left it: no indexes, one object per
/// region of a map.
#[test]
fn first_storage_format_is_converted_once() {
    use crocmonster::version::{DurableVersionLimits, DurableVersionStore, ObjectKey, ObjectTxLimits, ReadViewLimits};
    let (old, new) = (Dir::new("format-1"), Dir::new("format-2"));
    let mut current = Knowledge::open(&new.0).unwrap();
    let mut batch = Batch::default();
    let (a, b) = (add(&mut batch, "a.md", A.as_bytes()), add(&mut batch, "b.md", B.as_bytes()));
    batch.relate(&b.revision, "cites", &a.revision).unwrap();
    let named = batch.symbol("n", &Symbol::Semantic("winter pruning".into())).unwrap();
    batch.place(&lexical_map(), &named, &lexical_point(b"winter pruning")).unwrap();
    current.commit(batch, "").unwrap();
    {
        let mut db = DurableVersionStore::open(&old.0, DurableVersionLimits::default()).unwrap();
        let mut tx = db.begin_object_transaction("main", ReadViewLimits::default(), ObjectTxLimits::default()).unwrap();
        let (store, at) = (current.store().unwrap(), current.head().unwrap());
        for (key, id) in store.get_commit(at).unwrap().snapshot().iter() {
            if !["croc:index:", "croc:run:", "croc:name:", "croc:pin:"].iter().any(|p| key.name.starts_with(p)) {
                tx.put(key, store.content(id).unwrap().to_vec()).unwrap();
            }
        }
        let mut regions = std::collections::BTreeMap::<u128, Vec<u8>>::new();
        let segments = [(&a, A), (&b, B)].into_iter().flat_map(|(d, text)| {
            d.segments.iter().map(move |(range, r)| (r.clone(), lexical_point(&text.as_bytes()[range.clone()])))
        });
        for (r, point) in segments.chain([(named.clone(), lexical_point(b"winter pruning"))]) {
            let code = crocmonster::atlas::morton(&lexical_map().quantize(&point).unwrap(), 16);
            let out = regions.entry(code >> 120).or_default();
            out.extend(code.to_be_bytes());
            if r == named {
                out.extend([1, r.key.name.len() as u8, 0]);
                out.extend(r.key.name.as_bytes());
            } else {
                out.extend([0, 255, 255]);
            }
            out.extend(r.digest);
        }
        for (region, bytes) in regions {
            tx.put(ObjectKey::new(ObjectKind::State, format!("croc:region:lexical-v1:{region:04x}")), bytes).unwrap();
        }
        db.commit_object_transaction(tx, "old", ObjectTxLimits::default()).unwrap();
    }
    let k = Knowledge::open(&old.0).unwrap();
    let versions = k.store().unwrap().commit_count();
    for query in ["apple trees in winter", "population count", "shared closing paragraph"] {
        assert_eq!(near(&k, query), near(&current, query));
    }
    let view = k.view("lexical-v1").unwrap().unwrap();
    assert_eq!(view.atlas.count().unwrap(), (6, 0));
    assert_eq!(view.graph.stats().unwrap().active, 1);
    let cited = view.graph.recall(&b.revision.key, AssociationDirection::Outgoing, None, 1, 9).unwrap();
    assert_eq!(cited.hits[0].revision, a.revision);
    drop(view);
    drop(k);
    assert_eq!(Knowledge::open(&old.0).unwrap().store().unwrap().commit_count(), versions);
}

#[test]
fn retrieve_returns_only_relevant_segments_of_the_document() {
    let dir = Dir::new("retrieve");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let mut batch = Batch::default();
    add(&mut batch, "other.md", B.as_bytes());
    k.commit(batch, "other").unwrap();
    let doc = "Intro about the company.\n\nThe travel budget is 48500 euros per year.\n\nApple trees need regular pruning in winter.\n\nClosing remarks.\n\n";
    let hits = k.retrieve("req.md", doc.as_bytes(), "travel budget euros year", 1).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(&doc.as_bytes()[hits[0].0.clone()], hits[0].1.as_slice());
    assert!(String::from_utf8_lossy(&hits[0].1).contains("48500"));
    // the same request again: no new version, same answer
    let head = k.head().unwrap();
    assert_eq!(k.retrieve("req.md", doc.as_bytes(), "travel budget euros year", 1).unwrap(), hits);
    assert_eq!(k.head().unwrap(), head);
}

#[test]
fn retrieve_is_source_aware_when_other_documents_are_closer() {
    // 40 segments of another document repeat the query words; the requested document has its answer in a segment that
    // is farther from the query than all of them. A global top-4k search followed by filtering returned nothing here.
    let dir = Dir::new("retrieve-src");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let crowd: String = (0..40).map(|i| format!("travel budget euros year note {i}.\n\n")).collect();
    k.retrieve("crowd.md", crowd.as_bytes(), "travel budget euros year", 1).unwrap();
    let doc = "Opening words of the plan.\n\nOur yearly spending on journeys is 48500 in total.\n\nClosing remarks.\n\n";
    let hits = k.retrieve("plan.md", doc.as_bytes(), "travel budget euros year", 2).unwrap();
    assert_eq!(hits.len(), 2, "k segments of the requested document");
    for h in &hits { assert_eq!(&doc.as_bytes()[h.0.clone()], h.1.as_slice()); }
}

/// TC-008 acceptance: the question about one fact in a 30-section document must retrieve the section that states it.
#[test]
fn retrieves_the_section_with_the_asked_fact() {
    let dir = Dir::new("retrieve-fact");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let doc = include_str!("data/maintenance.txt");
    let question = doc.trim_end().rsplit_once('\n').unwrap().1;
    let hits = k.retrieve("req/maintenance", doc.as_bytes(), question, 6).unwrap();
    let texts: Vec<String> = hits.iter().map(|h| String::from_utf8_lossy(&h.1).into_owned()).collect();
    assert!(texts.iter().any(|t| t.contains("42 Liter")), "{texts:#?}");
}

#[test]
fn ranking_around_seeds_equals_full_ranking() {
    // PPR never leaves the seeds' component, so the component build gives the full graph's scores.
    let dir = Dir::new("around");
    let mut k = Knowledge::open(&dir.0).unwrap();
    let mut batch = Batch::default();
    let a = add(&mut batch, "a.md", A.as_bytes());
    add(&mut batch, "b.md", B.as_bytes());
    add(&mut batch, "c.md", b"# Elsewhere\n\nNothing in common with the others.\n\n");
    k.commit(batch, "first").unwrap();
    let view = k.view("lexical-v1").unwrap().unwrap();
    let seed = [(&a.revision.key, 1.0)];
    let docs = |r: Vec<(crocmonster::version::ObjectKey, f64)>| r.into_iter().filter(|x| x.1 > 0.0 && x.0.name.ends_with(".md")).collect::<Vec<_>>();
    // symmetric weights: the cost rule picks the two-step document graph (no segment nodes); backward 0: bipartite stream
    for (backward, tolerance) in [(1.0, 1e-8), (0.0, 1e-12)] {
        let policy = [Follow { label: CONTAINS, forward: 1.0, backward }];
        let full = docs(view.graph.ranking(&policy).unwrap().rank(&seed, 99).unwrap());
        let all = view.graph.ranking_around(&policy, &[a.revision.key.clone()]).unwrap().rank(&seed, 99).unwrap();
        assert_eq!(all.iter().all(|x| x.0.name.ends_with(".md")), backward > 0.0, "mode for backward {backward}");
        let near = docs(all);
        assert_eq!(full.len(), near.len());
        for (f, n) in full.iter().zip(&near) {
            assert_eq!(f.0, n.0);
            assert!((f.1 - n.1).abs() <= tolerance * f.1.abs().max(1.0), "{f:?} vs {n:?}");
        }
        if backward > 0.0 {
            assert!(near.iter().any(|r| r.0.name.ends_with("b.md")) && !near.iter().any(|r| r.0.name.ends_with("c.md")));
        }
    }
}
