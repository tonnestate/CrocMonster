//! Persistent cognitive memory for the request path (TC-006, 2026-12-29), on RustedDuck only:
//! - facts (definitions, translations, retrieved public knowledge) as versioned documents in the knowledge store
//!   (knowledge.rs: VersionStore commits, lexical atlas map, provenance graph); a new version of the same name supersedes
//!   the old one, and `croc_fact` keeps source, URL, retrieval time and validity end (expired facts are not served);
//! - the lexicon `croc_lexicon` (number words, mathematical operation terms, abbreviations: phrase -> canonical form);
//! - conversation turns `croc_turn` (WARM memory; COLD = facts found only by retrieval; HOT = the current request).
//! Everything survives process termination (durable files in one directory).
use crate::atlas::{lexical_map, lexical_point, Map};
use crate::context::keywords;
use crate::knowledge::{Knowledge, Place};
use rustedduck::database::{DurableDatabase, Limits, ResultSet, Value as Sql};
use std::path::PathBuf;

fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn unhex(s: &str) -> String { String::from_utf8_lossy(&(0..s.len() / 2).filter_map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect::<Vec<u8>>()).into_owned() }
pub fn now() -> i64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0) }

const SCHEMA: i64 = 2;

pub struct Fact { pub name: String, pub text: String, pub source: String, pub url: String, pub fetched: i64, pub score: f64 }

pub struct Memory { k: Knowledge, map: Map, db: DurableDatabase, pub dir: PathBuf }

impl Memory {
    pub fn open(dir: &str) -> Result<Memory, String> {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(dir.join("knowledge")).map_err(|e| e.to_string())?;
        let k = Knowledge::open(dir.join("knowledge")).map_err(|e| format!("{e:?}"))?;
        let mut db = DurableDatabase::open(dir.join("memory.rustedduck.db"), Limits::default()).map_err(|e| format!("{e:?}"))?;
        for s in ["CREATE TABLE IF NOT EXISTS croc_fact(name VARCHAR PRIMARY KEY, source VARCHAR NOT NULL, url VARCHAR NOT NULL, fetched BIGINT NOT NULL, valid_until BIGINT NOT NULL, text VARCHAR NOT NULL)",
                  "CREATE TABLE IF NOT EXISTS croc_lexicon(phrase VARCHAR PRIMARY KEY, canon VARCHAR NOT NULL, kind VARCHAR NOT NULL)",
                  "CREATE TABLE IF NOT EXISTS croc_turn(conv VARCHAR NOT NULL, seq BIGINT NOT NULL, role VARCHAR NOT NULL, text VARCHAR NOT NULL, at BIGINT NOT NULL)",
                  "CREATE TABLE IF NOT EXISTS croc_meta(k VARCHAR PRIMARY KEY, v VARCHAR NOT NULL)"] {
            db.execute(s).map_err(|e| format!("{e:?}"))?;
        }
        let mut m = Memory { k, map: lexical_map(), db, dir };
        m.migrate()?;
        if m.lexicon("").is_empty() { m.seed()?; }
        Ok(m)
    }
    /// Schema version with upgrade on open (persistent-memory pattern: versioned records, additive upgrades, unknown data kept).
    /// v2: append-only fact history `croc_fact_hist` (a superseded fact stays traceable) and the exact answer memo `croc_answer`.
    fn migrate(&mut self) -> Result<(), String> {
        let v: i64 = self.rows("SELECT v FROM croc_meta WHERE k='schema'").first().and_then(|r| r[0].parse().ok()).unwrap_or(1);
        if v > SCHEMA { return Err(format!("memory schema {v} is newer than this program ({SCHEMA})")); }
        if v < 2 {
            for q in ["CREATE TABLE IF NOT EXISTS croc_fact_hist(name VARCHAR NOT NULL, source VARCHAR NOT NULL, url VARCHAR NOT NULL, fetched BIGINT NOT NULL, valid_until BIGINT NOT NULL, text VARCHAR NOT NULL, superseded BIGINT NOT NULL)",
                      "CREATE TABLE IF NOT EXISTS croc_answer(key VARCHAR PRIMARY KEY, answer VARCHAR NOT NULL, source VARCHAR NOT NULL, route VARCHAR NOT NULL, at BIGINT NOT NULL)"] {
                self.db.execute(q).map_err(|e| format!("{e:?}"))?;
            }
        }
        self.db.execute("DELETE FROM croc_meta WHERE k='schema'").map_err(|e| format!("{e:?}"))?;
        self.db.execute(&format!("INSERT INTO croc_meta VALUES('schema','{SCHEMA}')")).map_err(|e| format!("{e:?}"))?;
        Ok(())
    }
    /// Exact answer memo: `key` digests every input that determines a deterministic (greedy) model answer.
    pub fn answer(&mut self, key: &str) -> Option<(String, String, String)> {
        self.rows(&format!("SELECT answer, source, route FROM croc_answer WHERE key='{}'", hex(key.as_bytes()))).into_iter().next().map(|r| (unhex(&r[0]), unhex(&r[1]), unhex(&r[2])))
    }
    pub fn add_answer(&mut self, key: &str, answer: &str, source: &str, route: &str) {
        let k = hex(key.as_bytes());
        let _ = self.db.execute(&format!("DELETE FROM croc_answer WHERE key='{k}'"));
        let _ = self.db.execute(&format!("INSERT INTO croc_answer VALUES('{k}','{}','{}','{}',{})", hex(answer.as_bytes()), hex(source.as_bytes()), hex(route.as_bytes()), now()));
    }
    fn rows(&mut self, sql: &str) -> Vec<Vec<String>> {
        match self.db.execute(sql) {
            Ok(ResultSet::Rows { rows, .. }) => rows.iter().map(|r| r.iter().map(|v| match v { Sql::Text(t) => t.to_string(), Sql::Integer(i) => i.to_string(), x => format!("{x:?}") }).collect()).collect(),
            _ => vec![],
        }
    }
    /// Lexicon entries of one kind ("" = all): (phrase, canonical form).
    pub fn lexicon(&mut self, kind: &str) -> Vec<(String, String)> {
        let w = if kind.is_empty() { String::new() } else { format!(" WHERE kind='{}'", hex(kind.as_bytes())) };
        self.rows(&format!("SELECT phrase, canon FROM croc_lexicon{w}")).into_iter().map(|r| (unhex(&r[0]), unhex(&r[1]))).collect()
    }
    pub fn add_lexicon(&mut self, phrase: &str, canon: &str, kind: &str) -> Result<(), String> {
        let p = hex(phrase.to_lowercase().as_bytes());
        self.db.execute(&format!("DELETE FROM croc_lexicon WHERE phrase='{p}'")).map_err(|e| format!("{e:?}"))?;
        self.db.execute(&format!("INSERT INTO croc_lexicon VALUES('{p}','{}','{}')", hex(canon.as_bytes()), hex(kind.as_bytes()))).map_err(|e| format!("{e:?}"))?;
        Ok(())
    }
    /// Initial lexicon: German/English number words, operation terms of the exact notation, common abbreviations.
    fn seed(&mut self) -> Result<(), String> {
        let de = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn", "zwanzig"];
        let en = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"];
        for (i, (d, e)) in de.iter().zip(en).enumerate() { self.add_lexicon(d, &i.to_string(), "number")?; self.add_lexicon(e, &i.to_string(), "number")?; }
        self.add_lexicon("ein", "1", "number")?; self.add_lexicon("eine", "1", "number")?;
        for (d, e, v) in [("dreißig", "thirty", 30), ("vierzig", "forty", 40), ("fünfzig", "fifty", 50), ("sechzig", "sixty", 60), ("siebzig", "seventy", 70), ("achtzig", "eighty", 80), ("neunzig", "ninety", 90), ("hundert", "hundred", 100), ("tausend", "thousand", 1000)] {
            self.add_lexicon(d, &v.to_string(), "number")?; self.add_lexicon(e, &v.to_string(), "number")?;
        }
        for (p, op) in [("primzahl", "primes"), ("prime", "primes"), ("größte gemeinsame teiler", "gcd"), ("größten gemeinsamen teiler", "gcd"), ("ggt", "gcd"), ("greatest common divisor", "gcd"), ("gcd", "gcd"),
                        ("kleinste gemeinsame vielfache", "lcm"), ("kleinsten gemeinsamen vielfachen", "lcm"), ("kgv", "lcm"), ("least common multiple", "lcm"), ("lcm", "lcm"),
                        ("quersumme", "digitsum"), ("digit sum", "digitsum"), ("sum of the digits", "digitsum"), ("median", "median"), ("zentralwert", "median"),
                        ("folgt als nächstes", "next"), ("nächste zahl", "next"), ("nächste glied", "next"), ("next number", "next"), ("next term", "next"), ("comes next", "next")] {
            self.add_lexicon(p, op, "operation")?;
        }
        for (p, c) in [("zum beispiel", "z. B."), ("beziehungsweise", "bzw."), ("unter anderem", "u. a."), ("das heißt", "d. h."), ("for example", "e.g."), ("that is", "i.e."),
                       ("kilometer pro stunde", "km/h"), ("quadratmeter", "m²"), ("prozent", "%"), ("percent", "%")] {
            self.add_lexicon(p, c, "abbreviation")?;
        }
        Ok(())
    }
    /// Store (or supersede) a fact with provenance and validity (`valid_days` from now).
    pub fn add_fact(&mut self, name: &str, text: &str, source: &str, url: &str, valid_days: i64) -> Result<(), String> {
        let place = Place { map: &self.map, point: &|b: &[u8]| Some(lexical_point(b).to_vec()) };
        let doc = format!("{text}\n");
        self.k.import(std::iter::once(Ok::<_, std::io::Error>((name.to_string(), doc.as_bytes()))), &[place], &format!("fact {name} from {source}")).map_err(|e| format!("{e:?}"))?;
        let n = hex(name.as_bytes());
        // append-only history: the superseded version is kept with the time it was replaced
        for r in self.rows(&format!("SELECT name, source, url, fetched, valid_until, text FROM croc_fact WHERE name='{n}'")) {
            self.db.execute(&format!("INSERT INTO croc_fact_hist VALUES('{}','{}','{}',{},{},'{}',{})", r[0], r[1], r[2], r[3], r[4], r[5], now())).map_err(|e| format!("{e:?}"))?;
        }
        self.db.execute(&format!("DELETE FROM croc_fact WHERE name='{n}'")).map_err(|e| format!("{e:?}"))?;
        self.db.execute(&format!("INSERT INTO croc_fact VALUES('{n}','{}','{}',{},{},'{}')", hex(source.as_bytes()), hex(url.as_bytes()), now(), now() + valid_days * 86400, hex(text.as_bytes()))).map_err(|e| format!("{e:?}"))?;
        Ok(())
    }
    /// Exact fact by name (dictionary lookups), if still valid.
    pub fn fact(&mut self, name: &str) -> Option<Fact> {
        let r = self.rows(&format!("SELECT name, source, url, fetched, valid_until, text FROM croc_fact WHERE name='{}'", hex(name.as_bytes()))).into_iter().next()?;
        (r[4].parse::<i64>().ok()? > now()).then(|| Fact { name: unhex(&r[0]), source: unhex(&r[1]), url: unhex(&r[2]), fetched: r[3].parse().unwrap_or(0), text: unhex(&r[5]), score: 1.0 })
    }
    /// Retrieval: nearest segments in the lexical atlas of the newest knowledge version, mapped to their documents through the
    /// provenance graph, reranked by keyword overlap with the query; only valid facts with overlap >= `min_overlap` of the query keywords.
    pub fn search(&mut self, query: &str, k: usize, min_overlap: f64) -> Vec<Fact> {
        let q = keywords(query);
        if q.is_empty() { return vec![]; }
        let names: Vec<String> = match self.k.view(&self.map.name) {
            Ok(Some(v)) => v.near(&lexical_point(query.as_bytes()), 4 * k).unwrap_or_default().iter()
                .flat_map(|c| c.sources.iter().map(|o| o.document.key.name.trim_start_matches(crate::symbol::DOCUMENT).to_string()).collect::<Vec<_>>()).collect(),
            _ => vec![],
        };
        let mut seen = std::collections::HashSet::new();
        let mut out: Vec<Fact> = names.into_iter().filter(|n| seen.insert(n.clone())).filter_map(|n| self.fact(&n)).map(|mut f| {
            let kw = keywords(&format!("{} {}", f.name, f.text));
            f.score = q.intersection(&kw).count() as f64 / q.len() as f64; f }).filter(|f| f.score >= min_overlap).collect();
        out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        out.truncate(k);
        out
    }
    /// Fragments of one indexed document (`prefix` = "doc/<digest>/"): nearest segments in the lexical atlas, then keyword overlap.
    pub fn search_prefix(&mut self, query: &str, prefix: &str, k: usize) -> Vec<Fact> {
        self.search(query, 8 * k, 0.0).into_iter().filter(|f| f.name.starts_with(prefix) && !f.name.ends_with("/meta")).take(k).collect()
    }
    pub fn add_turn(&mut self, conv: &str, role: &str, text: &str) {
        let seq = self.rows(&format!("SELECT count(*) FROM croc_turn WHERE conv='{}'", hex(conv.as_bytes()))).first().and_then(|r| r[0].trim_start_matches("Count(").trim_end_matches(')').parse::<i64>().ok()).unwrap_or(0);
        let _ = self.db.execute(&format!("INSERT INTO croc_turn VALUES('{}',{seq},'{}','{}',{})", hex(conv.as_bytes()), hex(role.as_bytes()), hex(text.as_bytes()), now()));
    }
    pub fn turns(&mut self, conv: &str) -> Vec<(String, String)> {
        self.rows(&format!("SELECT role, text, seq FROM croc_turn WHERE conv='{}' ORDER BY seq", hex(conv.as_bytes()))).into_iter().map(|r| (unhex(&r[0]), unhex(&r[1]))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn facts_lexicon_turns_survive_reopen() {
        let d = std::env::temp_dir().join(format!("croc-memory-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        {
            let mut m = Memory::open(d.to_str().unwrap()).unwrap();
            m.add_fact("wiki/de/Gold", "Gold ist ein chemisches Element mit der Ordnungszahl 79 und dem Elementsymbol Au.", "Wikipedia", "https://de.wikipedia.org/wiki/Gold", 30).unwrap();
            m.add_fact("wiki/de/Eiffelturm", "Der Eiffelturm ist ein 330 Meter hoher Eisenfachwerkturm in Paris.", "Wikipedia", "https://de.wikipedia.org/wiki/Eiffelturm", 30).unwrap();
            m.add_turn("c1", "user", "Hallo");
        }
        let mut m = Memory::open(d.to_str().unwrap()).unwrap();
        let f = m.search("Welche Ordnungszahl hat Gold?", 3, 0.5);
        assert_eq!(f.first().map(|f| f.name.as_str()), Some("wiki/de/Gold"));
        assert!(m.search("Wie hoch ist der Eiffelturm?", 3, 0.5).iter().any(|f| f.text.contains("330")));
        assert!(m.lexicon("operation").iter().any(|(p, c)| p == "quersumme" && c == "digitsum"));
        assert_eq!(m.turns("c1").len(), 1);
        m.add_fact("wiki/de/Gold", "Gold hat die Ordnungszahl 79.", "Wikipedia", "https://de.wikipedia.org/wiki/Gold", 30).unwrap();
        assert_eq!(m.rows("SELECT name, text FROM croc_fact_hist").len(), 1, "superseded fact kept");
        assert!(m.fact("wiki/de/Gold").unwrap().text.contains("hat die Ordnungszahl"));
        m.add_answer("k1", "48.500 Euro", "Text", "5 document");
        assert_eq!(m.answer("k1").map(|a| a.0), Some("48.500 Euro".to_string()));
        assert_eq!(m.rows("SELECT v FROM croc_meta WHERE k='schema'")[0][0], "2");
        m.add_fact("doc/abc/p0", "Das Budget des Projekts beträgt 48.500 Euro.", "mitgegebener Text", "", 30).unwrap();
        m.add_fact("doc/abc/p1", "Der Termin ist im März.", "mitgegebener Text", "", 30).unwrap();
        let hits = m.search_prefix("Wie hoch ist das Budget?", "doc/abc/", 1);
        assert_eq!(hits.first().map(|f| f.name.as_str()), Some("doc/abc/p0"), "document fragment retrieved from the index");
        let _ = std::fs::remove_dir_all(&d);
    }
}
