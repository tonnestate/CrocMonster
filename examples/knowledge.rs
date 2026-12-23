//! Measures every stage of the knowledge path on a directory of text files.
//! Usage: cargo run --release --example knowledge -- <text dir> <new empty dir>
//! With "--open" instead of the text directory, it only opens an existing
//! store and prints the memory that opening it and a view take.
//! Times are the median [minimum, maximum] of 15 runs, unless marked "once".

#[cfg(not(unix))]
fn main() {
    eprintln!("RustedDuck's durable version store exists on Unix only so far");
}

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    unix::run()
}

#[cfg(unix)]
mod unix {
    use crocmonster::atlas::{lexical_map, lexical_point, words, Map};
    use crocmonster::graph::{Follow, CONTAINS};
    use crocmonster::knowledge::{Batch, Knowledge};
    use crocmonster::symbol::reconstruct;
    use crocmonster::version::{
        AssociationDirection, KnowledgeSearchLimits, KnowledgeSearchQuery, ObjectKey, ObjectKind,
        Revision, SearchMatch,
    };
    use std::collections::{BTreeMap, HashMap};
    use std::hint::black_box;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    fn files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                files(&path, out)?;
            } else if path.extension().is_some_and(|e| e == "md") {
                out.push(path);
            }
        }
        Ok(())
    }

    fn once<T>(name: &str, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let value = f();
        println!("{name:<34} {:>12.3} ms (once)", start.elapsed().as_secs_f64() * 1e3);
        value
    }

    fn timed(name: &str, calls: usize, mut f: impl FnMut()) -> f64 {
        let mut us: Vec<f64> = (0..15)
            .map(|_| {
                let start = Instant::now();
                f();
                start.elapsed().as_secs_f64() * 1e6 / calls as f64
            })
            .collect();
        us.sort_by(f64::total_cmp);
        println!("{name:<34} {:>12.2} us [{:.2}, {:.2}]", us[7], us[0], us[14]);
        us[7]
    }

    /// Resident memory of this process (Linux).
    fn resident() -> Result<usize, Box<dyn std::error::Error>> {
        let status = std::fs::read_to_string("/proc/self/status")?;
        let line = status.lines().find(|l| l.starts_with("VmRSS:")).ok_or("no VmRSS")?;
        Ok(line.split_whitespace().nth(1).ok_or("no value")?.parse::<usize>()? * 1024)
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut args = std::env::args().skip(1);
        let (Some(input), Some(output)) = (args.next(), args.next()) else {
            return Err("usage: knowledge <text dir> <new empty dir>".into());
        };
        if input == "--open" {
            let before = resident()?;
            let k = once("open", || Knowledge::open(&output))?;
            let (after, store) = (resident()?, k.store()?);
            let commit = store.get_commit(k.head()?).map_err(|e| format!("{e:?}"))?;
            let held: usize = commit.snapshot().iter().map(|(_, id)| store.content(id).unwrap().len()).sum();
            println!("contents {held} bytes, resident memory grew by {} bytes", after - before);
            let before = resident()?;
            let view = once("open view, 8 axes", || k.view("lexical-v1"))?.ok_or("no map")?;
            println!("view, resident memory grew by {} bytes", resident()?.saturating_sub(before));
            println!("view of {:?} current and stale addresses", view.atlas.count()?);
            return Ok(());
        }
        std::fs::create_dir(&output)?;
        let mut paths = vec![];
        files(Path::new(&input), &mut paths)?;
        paths.sort();
        let texts: Vec<(String, Vec<u8>)> = paths
            .iter()
            .map(|p| Ok((p.strip_prefix(&input).unwrap().display().to_string(), std::fs::read(p)?)))
            .collect::<std::io::Result<_>>()?;
        let raw: usize = texts.iter().map(|t| t.1.len()).sum();

        // Plane: the same projection cut down to two axes, to vary dimension.
        let deep = lexical_map();
        let plane = Map { name: "plane".into(), domain: vec![(-1.0, 1.0); 2], ..lexical_map() };
        let mut k = Knowledge::open(&output)?;
        let mut batch = Batch::default();
        let mut segments = BTreeMap::<ObjectKey, (Revision, Vec<u8>)>::new();
        let mut names = HashMap::<String, Vec<Revision>>::new();
        let documents = once("split, hash, stage", || {
            texts.iter().map(|(name, text)| batch.document(name, text)).collect::<Result<Vec<_>, _>>()
        })?;
        for (d, (name, text)) in documents.iter().zip(&texts) {
            let base = name.rsplit('/').next().unwrap().to_owned();
            names.entry(format!("{}/{base}", name.split('/').next().unwrap())).or_default().push(d.revision.clone());
            for (range, r) in &d.segments {
                segments.insert(r.key.clone(), (r.clone(), text[range.clone()].to_vec()));
            }
        }
        let points: Vec<[f64; 8]> =
            once("map text to coordinates", || segments.values().map(|s| lexical_point(&s.1)).collect());
        once("stage addresses (2 maps)", || -> Result<(), crocmonster::knowledge::Error> {
            for ((r, _), p) in segments.values().zip(&points) {
                batch.place(&deep, r, p)?;
                batch.place(&plane, r, &p[..2])?;
            }
            Ok(())
        })?;
        // Explicit relations: a file that names another file of its package.
        let mut links = 0;
        for (d, (name, text)) in documents.iter().zip(&texts) {
            let package = name.split('/').next().unwrap();
            let text = String::from_utf8_lossy(text);
            let mut seen = std::collections::BTreeSet::new();
            for word in text.split(|c: char| !(c.is_alphanumeric() || "._-".contains(c))) {
                if !word.ends_with(".md") || !seen.insert(word) {
                    continue;
                }
                // Ambiguous file names give no relation.
                if let Some([target]) = names.get(&format!("{package}/{word}")).map(Vec::as_slice) {
                    if target.key != d.revision.key {
                        batch.relate(&d.revision, "mentions", target)?;
                        links += 1;
                    }
                }
            }
        }
        once("durable commit", || k.commit(batch, "corpus"))?;
        let parts: usize = documents.iter().map(|d| d.segments.len()).sum();
        println!("files {} text bytes {raw} segments {parts} distinct {} relations {links}", texts.len(), segments.len());
        let distinct: usize = segments.values().map(|s| s.1.len()).sum();
        let disk: u64 = std::fs::read_dir(&output)?.map(|e| e.unwrap().metadata().unwrap().len()).sum();
        println!("distinct text bytes {distinct} disk bytes {disk} ratio {:.3}", disk as f64 / raw as f64);
        let mut parts = BTreeMap::<&str, (usize, usize)>::new();
        {
            let (store, at) = (k.store()?, k.head()?);
            for (key, id) in store.get_commit(at).map_err(|e| format!("{e:?}"))?.snapshot().iter() {
                let class = ["croc:seg:", "croc:doc:", "croc:run:atlas:lex", "croc:run:atlas:pl", "croc:run:links", "mvc:"]
                    .into_iter()
                    .find(|p| key.name.starts_with(p))
                    .unwrap_or("other");
                let entry = parts.entry(class).or_default();
                entry.0 += 1;
                entry.1 += key.name.len() + store.content(id).unwrap().len();
            }
        }
        for (class, (count, bytes)) in parts {
            println!("  {class:<20} objects {count:>7} name+payload bytes {bytes}");
        }

        drop(k);
        let mut k = once("reopen", || Knowledge::open(&output))?;
        let view = once("open view, 8 axes", || k.view("lexical-v1"))?.unwrap();
        let flat = k.view("plane")?.unwrap();
        let text_index = once("build RustedDuck text index", || {
            view.store.knowledge_search_index(view.at, KnowledgeSearchLimits::default())
        })
        .map_err(|e| format!("{e:?}"))?;
        let ranking = once("build ranking graph", || {
            let both = |label| Follow { label, forward: 1.0, backward: 1.0 };
            view.graph.ranking(&[both(CONTAINS), both("mentions")])
        })
        .map_err(|e| format!("{e:?}"))?;

        // Known-item queries: every second word of a segment, at most 48
        // because the text index accepts 64 terms.
        let all: Vec<&(Revision, Vec<u8>)> = segments.values().collect();
        let vectors: Vec<BTreeMap<String, u32>> = all.iter().map(|s| words(&s.1)).collect();
        let eligible: Vec<usize> = (0..all.len()).filter(|&n| vectors[n].len() >= 12).collect();
        let step = (eligible.len() / 500).max(1);
        let queries: Vec<(usize, String)> = eligible
            .iter()
            .step_by(step)
            .take(500)
            .map(|&n| (n, vectors[n].keys().step_by((vectors[n].len().div_ceil(48)).max(2)).cloned().collect::<Vec<_>>().join(" ")))
            .collect();
        let grids: Vec<Vec<u32>> = points.iter().map(|p| deep.quantize(p).unwrap()).collect();
        let sample = &queries[..queries.len().min(100)];
        let count = sample.len();
        println!("queries {} timed {count}", queries.len());
        let q: Vec<[f64; 8]> = sample.iter().map(|(_, t)| lexical_point(t.as_bytes())).collect();
        let scan = |axes: usize, map: &Map| {
            for p in &q {
                let g = map.quantize(&p[..axes]).unwrap();
                let mut best: Vec<(u128, usize)> = grids
                    .iter()
                    .enumerate()
                    .map(|(n, x)| ((0..axes).map(|i| u128::from(g[i].abs_diff(x[i])).pow(2)).sum(), n))
                    .collect();
                best.select_nth_unstable(9);
                best.truncate(10);
                best.sort_unstable();
                black_box(best);
            }
        };
        timed("query to coordinates", count, || {
            sample.iter().for_each(|(_, t)| {
                black_box(lexical_point(t.as_bytes()));
            })
        });
        let a = timed("10 nearest, atlas, 2 axes", count, || {
            q.iter().for_each(|p| drop(black_box(flat.atlas.nearest(&p[..2], 10).unwrap())))
        });
        let b = timed("10 nearest, scan, 2 axes", count, || scan(2, &plane));
        let c = timed("10 nearest, atlas, 8 axes", count, || {
            q.iter().for_each(|p| drop(black_box(view.atlas.nearest(p, 10).unwrap())))
        });
        let d = timed("10 nearest, scan, 8 axes", count, || scan(8, &deep));
        println!("scan/atlas: 2 axes {:.1}, 8 axes {:.2}", b / a, d / c);
        timed("near: with source and content", count, || {
            q.iter().for_each(|p| drop(black_box(view.near(p, 10).unwrap())))
        });
        let search = |t: &str, limit| {
            let query = KnowledgeSearchQuery {
                text: t,
                matching: SearchMatch::Any,
                kind: Some(ObjectKind::Source),
                seed: None,
                graph_depth: 0,
                graph_neighbors: 0,
                direction: AssociationDirection::Both,
                label: None,
                limit,
            };
            text_index.search(view.store, query, None).unwrap().hits
        };
        timed("RustedDuck text index", count, || {
            sample.iter().for_each(|(_, t)| drop(black_box(search(t, 10))))
        });
        timed("direct lookup by key", count, || {
            sample.iter().for_each(|(n, _)| {
                black_box(view.store.get(view.at, &all[*n].0.key).unwrap());
            })
        });
        timed("rank from 10 seeds", 5, || {
            for p in q.iter().take(5) {
                let seeds = view.near(p, 10).unwrap();
                let seeds: Vec<_> = seeds.iter().map(|c| (&c.revision.key, 1.0)).collect();
                black_box(ranking.rank(&seeds, 10).unwrap());
            }
        });

        // Quality of the candidates: alone and combined.
        let norms: Vec<f64> =
            vectors.iter().map(|v| v.values().map(|&c| f64::from(c).powi(2)).sum::<f64>().sqrt()).collect();
        let mut postings = HashMap::<&str, Vec<(usize, u32)>>::new();
        for (n, v) in vectors.iter().enumerate() {
            v.iter().for_each(|(w, &c)| postings.entry(w).or_default().push((n, c)));
        }
        let cosine = |t: &str| {
            let mut score = HashMap::<usize, f64>::new();
            for (w, c) in words(t.as_bytes()) {
                for &(n, d) in postings.get(w.as_str()).into_iter().flatten() {
                    *score.entry(n).or_default() += f64::from(c * d) / norms[n];
                }
            }
            let mut order: Vec<(f64, usize)> = score.into_iter().map(|(n, s)| (-s, n)).collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            order.into_iter().take(1000).map(|(_, n)| all[n].0.key.clone()).collect::<Vec<_>>()
        };
        let fuse = |lists: &[&[ObjectKey]]| {
            let mut score = BTreeMap::<&ObjectKey, f64>::new();
            for list in lists {
                for (rank, key) in list.iter().enumerate() {
                    *score.entry(key).or_default() += 1.0 / (61 + rank) as f64;
                }
            }
            let mut order: Vec<_> = score.into_iter().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
            order.into_iter().take(1000).map(|(key, _)| key.clone()).collect::<Vec<_>>()
        };
        let spread = |list: &[ObjectKey]| {
            let seeds: Vec<_> =
                list.iter().take(10).enumerate().map(|(n, key)| (key, 1.0 / (n + 1) as f64)).collect();
            let ranked = ranking.rank(&seeds, 1000).unwrap();
            // Documents carry rank too, but only segments are candidates here.
            let segment = |key: &ObjectKey| key.kind == ObjectKind::Source;
            ranked.into_iter().filter(|r| segment(&r.0)).map(|r| r.0).collect::<Vec<_>>()
        };
        let short: Vec<(usize, String)> = queries
            .iter()
            .map(|&(n, _)| {
                let v: Vec<&str> = vectors[n].keys().map(String::as_str).collect();
                (n, [v[v.len() / 4], v[v.len() / 2], v[v.len() * 3 / 4]].join(" "))
            })
            .collect();
        let files: HashMap<ObjectKey, &[u8]> =
            documents.iter().zip(&texts).map(|(d, t)| (d.revision.key.clone(), t.1.as_slice())).collect();
        let mut attributed = 0;
        for (set, queries) in [("half of the words", &queries), ("three words", &short)] {
            let mut table = BTreeMap::<&str, ([usize; 3], usize, usize)>::new();
            for (n, t) in queries {
                let point = lexical_point(t.as_bytes());
                for c in view.near(&point, 10)? {
                    assert!(!c.sources.is_empty());
                    for place in &c.sources {
                        assert_eq!(&files[&place.document.key][place.bytes.clone()], c.content);
                        attributed += 1;
                    }
                }
                let atlas: Vec<_> =
                    view.atlas.nearest(&point, 1000)?.into_iter().map(|h| h.revision.key).collect();
                let text: Vec<_> = search(t, 1000).into_iter().map(|h| h.revision.key).collect();
                let (atlas_graph, text_graph) = (spread(&atlas), spread(&text));
                let lists = [
                    ("1 atlas", atlas.clone()),
                    ("2 text index", text.clone()),
                    ("3 cosine scan", cosine(t)),
                    ("4 atlas+graph", fuse(&[&atlas, &atlas_graph])),
                    ("5 text+graph", fuse(&[&text, &text_graph])),
                    ("6 text+atlas", fuse(&[&text, &atlas])),
                    ("7 text+atlas+graph", fuse(&[&text, &atlas, &text_graph])),
                ];
                let key = &all[*n].0.key;
                let base = text.iter().take(10).any(|k| k == key);
                for (name, list) in &lists {
                    let place = list.iter().position(|k| k == key).unwrap_or(usize::MAX);
                    let row = table.entry(name).or_default();
                    for (slot, limit) in [10, 100, 1000].into_iter().enumerate() {
                        row.0[slot] += usize::from(place < limit);
                    }
                    row.1 += usize::from(place < 10 && !base);
                    row.2 += usize::from(place >= 10 && base);
                }
            }
            println!("queries: {set}; recall@10/100/1000, gained/lost at 10 against the text index");
            for (name, (hits, gained, lost)) in table {
                let r = hits.map(|x| x as f64 / queries.len() as f64);
                println!("  {name:<20} {:.3} {:.3} {:.3}  +{gained} -{lost}", r[0], r[1], r[2]);
            }
        }
        println!("checked source ranges: {attributed}, all equal to the original bytes");

        once("reconstruct every document", || {
            for (name, bytes) in &texts {
                assert_eq!(reconstruct(view.store, view.at, name).as_ref(), Some(bytes), "{name}");
            }
        });
        println!("all documents reconstructed exactly");

        // One changed paragraph in one document.
        let (name, text) = texts.iter().max_by_key(|t| t.1.len()).unwrap();
        let mut changed = b"A new first paragraph.\n\n".to_vec();
        changed.extend(text);
        let mut batch = Batch::default();
        let new = batch.document(name, &changed)?;
        let (range, first) = &new.segments[0];
        batch.place(&deep, first, &lexical_point(&changed[range.clone()]))?;
        drop((view, flat));
        once("update one paragraph, commit", || k.commit(batch, "update"))?;
        let after: u64 = std::fs::read_dir(&output)?.map(|e| e.unwrap().metadata().unwrap().len()).sum();
        println!("update of a {} byte document added {} bytes", text.len(), after - disk);
        once("open view after update", || k.view("lexical-v1"))?;
        assert_eq!(reconstruct(k.store()?, k.head()?, name).as_ref(), Some(&changed));
        Ok(())
    }
}
