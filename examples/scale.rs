//! Measures the integrated store at a chosen size, for a run under a memory
//! limit. Usage: scale <dir> <step>..., where a step is one of
//!   import:<documents>:<segments each>   synthetic text, one map, one relation per document
//!   near:<queries>  sources  recall  rank  count  check:<documents>  open
//!   size:<documents>:<segments each>     what an existing store holds
//! Every step prints its time and the peak of resident memory (Linux).

#[cfg(not(unix))]
fn main() {}

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use crocmonster::atlas::{lexical_map, lexical_point};
    use crocmonster::graph::{Follow, CONTAINS};
    use crocmonster::knowledge::{Batch, Knowledge, Place};
    use crocmonster::symbol::{document_key, reconstruct_to};
    use crocmonster::version::AssociationDirection;
    use std::io::Read;
    use std::time::Instant;

    fn random(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }
    /// Paragraph `n` of document `d`: about 150 bytes. Every 50th paragraph is
    /// shared by all documents.
    fn paragraph(d: usize, n: usize) -> String {
        let mut s = if n % 50 == 49 { n as u64 + 1 } else { ((d as u64) << 32 | n as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1 };
        (0..4).for_each(|_| { random(&mut s); });
        let words: Vec<String> = (0..20).map(|_| format!("w{:x}", random(&mut s) % 40_000)).collect();
        words.join(" ") + "\n\n"
    }
    struct Text {
        document: usize,
        next: usize,
        count: usize,
        ready: std::io::Cursor<Vec<u8>>,
    }
    impl Read for Text {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            loop {
                let n = self.ready.read(out)?;
                if n > 0 || out.is_empty() || self.next == self.count {
                    return Ok(n);
                }
                self.ready = std::io::Cursor::new(paragraph(self.document, self.next).into_bytes());
                self.next += 1;
            }
        }
    }
    let text = |document, count| Text { document, next: 0, count, ready: Default::default() };
    fn status(field: &str) -> usize {
        let all = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let line = all.lines().find(|l| l.starts_with(field)).and_then(|l| l.split_whitespace().nth(1));
        line.and_then(|n| n.parse().ok()).unwrap_or(0)
    }

    let mut args = std::env::args().skip(1);
    let directory = args.next().ok_or("usage: scale <dir> <step>...")?;
    std::fs::create_dir_all(&directory)?;
    let mut size = (0, 0);
    let start = Instant::now();
    let mut k = Knowledge::open(&directory)?;
    println!("open ms={:.1} rss_kib={} anon_kib={}", start.elapsed().as_secs_f64() * 1e3, status("VmHWM"), status("RssAnon"));
    let map = lexical_map();
    let places = [Place { map: &map, point: &|bytes| Some(lexical_point(bytes).to_vec()) }];
    let both = |label| Follow { label, forward: 1.0, backward: 1.0 };
    for step in args {
        // Restart the peak of resident memory.
        let _ = std::fs::write("/proc/self/clear_refs", "5");
        let mut part = step.split(':');
        let name = part.next().unwrap_or_default();
        let mut number = || part.next().and_then(|n| n.parse::<usize>().ok()).unwrap_or(1);
        let start = Instant::now();
        let mut note = String::new();
        match name {
            "import" => {
                size = (number(), number());
                let documents = (0..size.0).map(|d| Ok((format!("d{d}"), text(d, size.1))));
                let done = k.import(documents, &places, "import")?;
                note = format!("{done:?} mb_per_s={:.2}", done.bytes as f64 / 1e6 / start.elapsed().as_secs_f64());
                for from in (1..size.0).step_by(1000) {
                    let (store, at) = (k.store()?, k.head()?);
                    let mut batch = Batch::default();
                    for d in from..(from + 1000).min(size.0) {
                        let get = |d| store.revision(at, &document_key(&format!("d{d}"))).map_err(|e| format!("{e:?}"));
                        batch.relate(&get(d)?, "follows", &get(d / 2)?)?;
                    }
                    k.commit(batch, "relations")?;
                }
            }
            "open" => {
                drop(k);
                k = Knowledge::open(&directory)?;
            }
            "near" => {
                let view = k.view(&map.name)?.ok_or("no map")?;
                note = format!("view_ms={:.2}", start.elapsed().as_secs_f64() * 1e3);
                let (count, mut times, mut exact) = (number(), vec![], 0);
                let mut s = 77;
                for _ in 0..count {
                    let (d, n) = (random(&mut s) as usize % size.0.max(1), random(&mut s) as usize % size.1.max(1));
                    let wanted = paragraph(d, n);
                    let point = lexical_point(wanted.as_bytes());
                    let start = Instant::now();
                    let hits = view.near(&point, 10)?;
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                    exact += usize::from(hits.iter().any(|h| h.content == wanted.as_bytes() && h.distance == 0));
                }
                times.sort_by(f64::total_cmp);
                note += &format!(" exact={exact}/{count} ms: median={:.2} p90={:.2} max={:.2}", times[count / 2], times[count * 9 / 10], times[count - 1]);
            }
            "sources" => {
                // A paragraph that all documents share.
                let view = k.view(&map.name)?.ok_or("no map")?;
                let shared = paragraph(0, 49);
                let hit = &view.near(&lexical_point(shared.as_bytes()), 1)?[0];
                let mut all = 0;
                view.graph.each_source(&hit.revision.key, |_| {
                    all += 1;
                    true
                }).map_err(|e| format!("{e:?}"))?;
                note = format!("returned={} all={all}", hit.sources.len());
            }
            "recall" => {
                let view = k.view(&map.name)?.ok_or("no map")?;
                let r = view.graph.recall(&document_key("d1"), AssociationDirection::Both, None, 9, 1000).map_err(|e| format!("{e:?}"))?;
                note = format!("hits={} edges={}", r.hits.len(), r.edge_visits);
            }
            "rank" => {
                let view = k.view(&map.name)?.ok_or("no map")?;
                let ranking = view.graph.ranking(&[both(CONTAINS), both("follows")]).map_err(|e| format!("{e:?}"))?;
                note = format!("build_ms={:.0}", start.elapsed().as_secs_f64() * 1e3);
                let first = ranking.rank(&[(&document_key("d1"), 1.0)], 10).map_err(|e| format!("{e:?}"))?;
                note += &format!(" first={} {:.6}", first[0].0.name, first[0].1);
            }
            "count" => note = format!("{:?}", k.view(&map.name)?.ok_or("no map")?.atlas.count()?),
            "check" => {
                struct Same(Text, u64);
                impl std::io::Write for Same {
                    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                        let mut expected = vec![0; bytes.len()];
                        self.0.read_exact(&mut expected)?;
                        self.1 += bytes.len() as u64;
                        if expected == bytes { Ok(bytes.len()) } else { Err(std::io::ErrorKind::InvalidData.into()) }
                    }
                    fn flush(&mut self) -> std::io::Result<()> {
                        Ok(())
                    }
                }
                let (count, mut bytes) = (number().min(size.0), 0);
                for n in 0..count {
                    let d = n * size.0 / count;
                    let mut same = Same(text(d, size.1), 0);
                    let ok = reconstruct_to(k.store()?, k.head()?, &format!("d{d}"), &mut same)?;
                    if !ok || same.0.read(&mut [0])? != 0 {
                        return Err(format!("document {d} differs").into());
                    }
                    bytes += same.1;
                }
                note = format!("documents={count} bytes={bytes} all equal");
            }
            "size" => size = (number(), number()),
            _ => return Err(format!("unknown step {step}").into()),
        }
        let disk: u64 = std::fs::read_dir(&directory)?.map(|e| e.and_then(|e| e.metadata()).map_or(0, |m| m.len())).sum();
        println!(
            "{step} ms={:.1} rss_kib={} anon_kib={} disk={disk} {note}",
            start.elapsed().as_secs_f64() * 1e3,
            status("VmHWM"),
            status("RssAnon"),
        );
    }
    Ok(())
}
