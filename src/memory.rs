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

const SCHEMA: i64 = 4;

#[derive(Clone)]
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
        if v < 3 {
            // v3: lexical relations. croc_lex: word -> (rel, value, source), rel = syn | ant | def | tr:<lang> | form:<name> | set;
            // rel "set" points to a synonym set in croc_set, stored once for all its members (no copy per word)
            for q in ["CREATE TABLE IF NOT EXISTS croc_lex(word VARCHAR NOT NULL, rel VARCHAR NOT NULL, value VARCHAR NOT NULL, source VARCHAR NOT NULL)",
                      "CREATE TABLE IF NOT EXISTS croc_set(id VARCHAR PRIMARY KEY, members VARCHAR NOT NULL, source VARCHAR NOT NULL)"] {
                self.db.execute(q).map_err(|e| format!("{e:?}"))?;
            }
        }
        if v < 4 {
            // v4: native intents (grammar rows of the selector) and verified utterance-form -> intent mappings
            for q in ["CREATE TABLE IF NOT EXISTS croc_intent(intent VARCHAR NOT NULL, kind VARCHAR NOT NULL, pattern VARCHAR NOT NULL, exec VARCHAR NOT NULL, contract VARCHAR NOT NULL, weight BIGINT NOT NULL, example VARCHAR NOT NULL, source VARCHAR NOT NULL)",
                      "CREATE TABLE IF NOT EXISTS croc_intent_map(form VARCHAR PRIMARY KEY, intent VARCHAR NOT NULL, uses BIGINT NOT NULL, evidence VARCHAR NOT NULL)"] {
                self.db.execute(q).map_err(|e| format!("{e:?}"))?;
            }
        }
        self.db.execute("DELETE FROM croc_meta WHERE k='schema'").map_err(|e| format!("{e:?}"))?;
        self.db.execute(&format!("INSERT INTO croc_meta VALUES('schema','{SCHEMA}')")).map_err(|e| format!("{e:?}"))?;
        Ok(())
    }
    /// Intent rows of the selector; seeded from `intent::seed` when the table is empty.
    pub fn intents(&mut self) -> Vec<crate::intent::Row> {
        let q = "SELECT intent, kind, pattern, exec, contract, weight, example FROM croc_intent";
        // built-in rows follow the program's seed (digest in croc_meta); rows of other sources are kept
        let seed = crate::intent::seed();
        let d = blake3::hash(format!("{seed:?}").as_bytes()).to_hex().to_string();
        if self.rows("SELECT v FROM croc_meta WHERE k='intent_seed'").first().map(|r| r[0].clone()) != Some(d.clone()) {
            let _ = self.db.execute(&format!("DELETE FROM croc_intent WHERE source='{}'", hex(b"builtin")));
            for r in &seed { let _ = self.add_intent(r, "builtin"); }
            let _ = self.db.execute("DELETE FROM croc_meta WHERE k='intent_seed'");
            let _ = self.db.execute(&format!("INSERT INTO croc_meta VALUES('intent_seed','{d}')"));
        }
        self.rows(q).into_iter().map(|r| crate::intent::Row { intent: unhex(&r[0]), kind: unhex(&r[1]), pattern: unhex(&r[2]), exec: unhex(&r[3]),
            contract: unhex(&r[4]), weight: r[5].parse().unwrap_or(0), example: unhex(&r[6]) }).collect()
    }
    pub fn add_intent(&mut self, r: &crate::intent::Row, source: &str) -> Result<(), String> {
        let h = |s: &str| hex(s.as_bytes());
        self.db.execute(&format!("INSERT INTO croc_intent VALUES('{}','{}','{}','{}','{}',{},'{}','{}')", h(&r.intent), h(&r.kind), h(&r.pattern), h(&r.exec), h(&r.contract), r.weight, h(&r.example), h(source)))
            .map(|_| ()).map_err(|e| format!("{e:?}"))
    }
    /// Verified mapping of a normalized utterance form to an intent (stored after a contract-checked execution).
    pub fn intent_map(&mut self, form: &str) -> Option<String> {
        self.rows(&format!("SELECT intent FROM croc_intent_map WHERE form='{}'", hex(form.as_bytes()))).first().map(|r| unhex(&r[0]))
    }
    pub fn add_intent_map(&mut self, form: &str, intent: &str, evidence: &str) {
        let f = hex(form.as_bytes());
        let uses = self.rows(&format!("SELECT uses FROM croc_intent_map WHERE form='{f}'")).first().and_then(|r| r[0].parse::<i64>().ok()).unwrap_or(0);
        let _ = self.db.execute(&format!("DELETE FROM croc_intent_map WHERE form='{f}'"));
        let _ = self.db.execute(&format!("INSERT INTO croc_intent_map VALUES('{f}','{}',{},'{}')", hex(intent.as_bytes()), uses + 1, hex(evidence.as_bytes())));
    }
    /// Row counts per table (knowledge hierarchy report).
    pub fn count(&mut self, table: &str) -> i64 {
        self.rows(&format!("SELECT count(*) FROM {table}")).first().and_then(|r| r[0].trim_start_matches("Count(").trim_end_matches(')').parse().ok()).unwrap_or(0)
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
    /// Every distinct user message of the conversation memory (for audits of what was learned from them).
    pub fn user_texts(&mut self) -> Vec<String> {
        let mut v: Vec<String> = self.rows(&format!("SELECT text FROM croc_turn WHERE role='{}'", hex(b"user"))).into_iter().filter_map(|r| r.first().map(|t| unhex(t))).collect();
        v.sort(); v.dedup(); v
    }
    fn rows(&mut self, sql: &str) -> Vec<Vec<String>> {
        match self.db.execute(sql) {
            Ok(ResultSet::Rows { rows, .. }) => rows.iter().map(|r| r.iter().map(|v| match v { Sql::Text(t) => t.to_string(), Sql::Integer(i) => i.to_string(), x => format!("{x:?}") }).collect()).collect(),
            _ => vec![],
        }
    }
    /// Lexical relations of a word (lowercase lookup): (value, source); rel "syn" includes the members of its synonym sets.
    pub fn lex(&mut self, word: &str, rel: &str) -> Vec<(String, String)> {
        let w = hex(word.to_lowercase().as_bytes());
        let mut out: Vec<(String, String)> = self.rows(&format!("SELECT value, source FROM croc_lex WHERE word='{w}' AND rel='{}'", hex(rel.as_bytes())))
            .into_iter().map(|r| (unhex(&r[0]), unhex(&r[1]))).collect();
        if rel == "syn" {
            for id in self.rows(&format!("SELECT value FROM croc_lex WHERE word='{w}' AND rel='{}'", hex(b"set"))) {
                out.extend(self.rows(&format!("SELECT members, source FROM croc_set WHERE id='{}'", id[0])).into_iter().map(|r| (unhex(&r[0]), unhex(&r[1]))));
            }
        }
        out
    }
    /// All direct relations of a word: (rel, value, source).
    pub fn lex_all(&mut self, word: &str) -> Vec<(String, String, String)> {
        self.rows(&format!("SELECT rel, value, source FROM croc_lex WHERE word='{}'", hex(word.to_lowercase().as_bytes())))
            .into_iter().map(|r| (unhex(&r[0]), unhex(&r[1]), unhex(&r[2]))).collect()
    }
    /// True when the word has any stored relation (also the marker rel "none" for a looked-up word without entries).
    pub fn lex_known(&mut self, word: &str) -> bool {
        !self.rows(&format!("SELECT rel FROM croc_lex WHERE word='{}' LIMIT 1", hex(word.to_lowercase().as_bytes()))).is_empty()
    }
    /// Adds relations (word, rel, value, source) in multi-row statements.
    pub fn add_lex(&mut self, rows: &[(&str, &str, &str, &str)]) -> Result<(), String> {
        for chunk in rows.chunks(256) {
            let v: Vec<String> = chunk.iter().map(|(w, r, x, s)| format!("('{}','{}','{}','{}')", hex(w.to_lowercase().as_bytes()), hex(r.as_bytes()), hex(x.as_bytes()), hex(s.as_bytes()))).collect();
            self.db.execute(&format!("INSERT INTO croc_lex VALUES{}", v.join(","))).map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }
    /// Imports a synonym-set file (one set per line, members separated by ';', '#' comments; OpenThesaurus text format).
    /// Each set is stored once; every member gets an index row to it. Returns the number of sets.
    pub fn import_sets(&mut self, text: &str, source: &str) -> Result<usize, String> {
        let (mut sets, mut index) = (Vec::new(), Vec::new());
        for (n, line) in text.lines().filter(|l| !l.starts_with('#') && l.contains(';')).enumerate() {
            let id = format!("{source}:{n}");
            for m in line.split(';') { let w = m.split(" (").next().unwrap_or(m).trim(); if !w.is_empty() { index.push((w.to_lowercase(), id.clone())); } }
            sets.push((id, line.to_string()));
        }
        for chunk in sets.chunks(256) {
            let v: Vec<String> = chunk.iter().map(|(i, m)| format!("('{}','{}','{}')", hex(i.as_bytes()), hex(m.as_bytes()), hex(source.as_bytes()))).collect();
            self.db.execute(&format!("INSERT INTO croc_set VALUES{}", v.join(","))).map_err(|e| format!("{e:?}"))?;
        }
        let rows: Vec<(&str, &str, &str, &str)> = index.iter().map(|(w, i)| (w.as_str(), "set", i.as_str(), source)).collect();
        self.add_lex(&rows)?;
        Ok(sets.len())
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
        assert_eq!(m.rows("SELECT v FROM croc_meta WHERE k='schema'")[0][0], "4");
        assert_eq!(m.intents().len(), crate::intent::seed().len());
        m.add_intent_map("ggt von # und #", "gcd", "test");
        assert_eq!(m.intent_map("ggt von # und #").as_deref(), Some("gcd"));
        m.add_lex(&[("Fröhlich", "ant", "traurig", "Wiktionary")]).unwrap();
        assert_eq!(m.import_sets("# c\nfröhlich;heiter;lustig\nheiter (Wetter);sonnig\n", "test").unwrap(), 2);
        assert_eq!(m.lex("fröhlich", "ant"), vec![("traurig".to_string(), "Wiktionary".to_string())]);
        let syn = m.lex("heiter", "syn");
        assert_eq!(syn.len(), 2, "both sets of 'heiter' found: {syn:?}");
        assert!(m.lex_known("FRÖHLICH") && !m.lex_known("unbekannt"));
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    #[ignore] // bulk import timing: cargo test --release --lib -- --ignored import_speed
    fn import_speed() {
        let d = std::env::temp_dir().join(format!("croc-lexspeed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let mut m = Memory::open(d.to_str().unwrap()).unwrap();
        let text: String = (0..5000).map(|i| format!("wort{i};begriff{i};ausdruck{i};vokabel{i}\n")).collect();
        let t = std::time::Instant::now();
        m.import_sets(&text, "speed").unwrap();
        let ti = t.elapsed();
        let t = std::time::Instant::now();
        assert_eq!(m.lex("begriff4321", "syn").len(), 1);
        eprintln!("import 5000 sets / 20000 index rows: {ti:?}; one synonym lookup: {:?}", t.elapsed());
        let _ = std::fs::remove_dir_all(&d);
    }
}
