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

const SCHEMA: i64 = 8;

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
        if v < 5 {
            // v5 (TC-008B §3): fact text decoded in `croc_doc` (one copy, BM25-indexed by RustedDuck hybrid_search; `croc_fact`
            // keeps provenance and validity) and append-only execution receipts `croc_receipt`
            for q in ["CREATE TABLE IF NOT EXISTS croc_doc(id BIGINT PRIMARY KEY, name VARCHAR NOT NULL, title VARCHAR NOT NULL, body VARCHAR NOT NULL, emb DOUBLE[])",
                      "CREATE TABLE IF NOT EXISTS croc_receipt(at BIGINT NOT NULL, json VARCHAR NOT NULL)"] {
                self.db.execute(q).map_err(|e| format!("{e:?}"))?;
            }
            for r in self.rows("SELECT name, text FROM croc_fact") {
                let (n, t) = (unhex(&r[0]), unhex(&r[1]));
                self.put_doc(&n, &t)?;
                self.db.execute(&format!("UPDATE croc_fact SET text='' WHERE name='{}'", r[0])).map_err(|e| format!("{e:?}"))?;
            }
        }
        if v < 6 {
            // v6 (TC-010): "das heißt" and "that is" are not always "d. h." / "i.e." ("wie das heißt", "that is wrong"): removed
            // "ein"/"eine" are articles, not the quantity 1, in "Ist 9 eine Primzahl?" (was read as primes(9, 1) = 0); "eins" stays
            for p in ["ein", "eine"] { self.db.execute(&format!("DELETE FROM croc_lexicon WHERE phrase='{}' AND kind='{}'", hex(p.as_bytes()), hex(b"number"))).map_err(|e| format!("{e:?}"))?; }
            for p in ["das heißt", "that is"] { self.db.execute(&format!("DELETE FROM croc_lexicon WHERE phrase='{}'", hex(p.as_bytes()))).map_err(|e| format!("{e:?}"))?; }
        }
        if v < 7 {
            // v7 (owner 2026-12-31, ledger/q16 §8): processing-language versions of facts, keyed by the digest of the source
            // text, so a superseded fact is translated again; the source text stays the searched and quoted one
            self.db.execute("CREATE TABLE IF NOT EXISTS croc_fact_tr(name VARCHAR NOT NULL, lang VARCHAR NOT NULL, src VARCHAR NOT NULL, text VARCHAR NOT NULL, at BIGINT NOT NULL)").map_err(|e| format!("{e:?}"))?;
        }
        if v < 8 {
            // v8 (owner 2026-12-31): append-only learned strategy versions (version = blake3 of the state), for restore and rollback
            self.db.execute("CREATE TABLE IF NOT EXISTS croc_policy(name VARCHAR NOT NULL, version VARCHAR NOT NULL, at BIGINT NOT NULL, state VARCHAR NOT NULL)").map_err(|e| format!("{e:?}"))?;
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
    /// TC-008B §9: the stored answer is used only while no fact relevant to `question` was stored after it (newer
    /// authoritative information is never hidden behind an identical prompt). Returns (answer, source, route).
    pub fn answer(&mut self, key: &str, question: &str) -> Option<(String, String, String)> {
        let r = self.rows(&format!("SELECT answer, source, route, at FROM croc_answer WHERE key='{}'", hex(key.as_bytes()))).into_iter().next()?;
        let at: i64 = r[3].parse().unwrap_or(i64::MAX);
        if self.search(question, 3, 0.5).iter().any(|f| f.fetched >= at) { return None; }
        Some((unhex(&r[0]), unhex(&r[1]), unhex(&r[2])))
    }
    /// Stored output under an exact key whose inputs already contain every fact used (model-call memo): no invalidation needed.
    pub fn stored(&mut self, key: &str) -> Option<String> {
        self.rows(&format!("SELECT answer FROM croc_answer WHERE key='{}'", hex(key.as_bytes()))).into_iter().next().map(|r| unhex(&r[0]))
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
        for (d, e, v) in [("dreißig", "thirty", 30), ("vierzig", "forty", 40), ("fünfzig", "fifty", 50), ("sechzig", "sixty", 60), ("siebzig", "seventy", 70), ("achtzig", "eighty", 80), ("neunzig", "ninety", 90), ("hundert", "hundred", 100), ("tausend", "thousand", 1000)] {
            self.add_lexicon(d, &v.to_string(), "number")?; self.add_lexicon(e, &v.to_string(), "number")?;
        }
        for (p, op) in [("primzahl", "primes"), ("prime", "primes"), ("größte gemeinsame teiler", "gcd"), ("größten gemeinsamen teiler", "gcd"), ("ggt", "gcd"), ("greatest common divisor", "gcd"), ("gcd", "gcd"),
                        ("kleinste gemeinsame vielfache", "lcm"), ("kleinsten gemeinsamen vielfachen", "lcm"), ("kgv", "lcm"), ("least common multiple", "lcm"), ("lcm", "lcm"),
                        ("quersumme", "digitsum"), ("digit sum", "digitsum"), ("sum of the digits", "digitsum"), ("median", "median"), ("zentralwert", "median"),
                        ("folgt als nächstes", "next"), ("nächste zahl", "next"), ("nächste glied", "next"), ("next number", "next"), ("next term", "next"), ("comes next", "next")] {
            self.add_lexicon(p, op, "operation")?;
        }
        for (p, c) in [("zum beispiel", "z. B."), ("beziehungsweise", "bzw."), ("unter anderem", "u. a."), ("for example", "e.g."),
                       ("kilometer pro stunde", "km/h"), ("quadratmeter", "m²"), ("prozent", "%"), ("percent", "%")] {
            self.add_lexicon(p, c, "abbreviation")?;
        }
        Ok(())
    }
    /// The decoded text of a fact in `croc_doc` (replaces an earlier version of the same name).
    fn put_doc(&mut self, name: &str, text: &str) -> Result<(), String> {
        let q = |x: &str| x.replace('\'', "''");
        let id = self.doc_id(name).unwrap_or_else(|| self.rows("SELECT max(id) FROM croc_doc").first().and_then(|r| r[0].parse::<i64>().ok()).unwrap_or(0) + 1);
        self.db.execute(&format!("DELETE FROM croc_doc WHERE id={id}")).map_err(|e| format!("{e:?}"))?;
        let title = name.rsplit('/').next().unwrap_or(name);
        self.db.execute(&format!("INSERT INTO croc_doc VALUES({id},'{}','{}','{}',NULL)", q(name), q(title), q(&format!("{title}\n{text}")))).map(|_| ()).map_err(|e| format!("{e:?}"))
    }
    fn doc_id(&mut self, name: &str) -> Option<i64> {
        self.rows(&format!("SELECT id FROM croc_doc WHERE name='{}'", name.replace('\'', "''"))).first().and_then(|r| r[0].parse().ok())
    }
    fn doc_text(&mut self, name: &str) -> Option<String> {
        let b = self.rows(&format!("SELECT body FROM croc_doc WHERE name='{}'", name.replace('\'', "''"))).into_iter().next()?.remove(0);
        Some(b.split_once('\n').map(|x| x.1.to_string()).unwrap_or(b))
    }
    /// Store (or supersede) a fact with provenance and validity (`valid_days` from now).
    pub fn add_fact(&mut self, name: &str, text: &str, source: &str, url: &str, valid_days: i64) -> Result<(), String> {
        let place = Place { map: &self.map, point: &|b: &[u8]| Some(lexical_point(b).to_vec()) };
        let doc = format!("{text}\n");
        self.k.import(std::iter::once(Ok::<_, std::io::Error>((name.to_string(), doc.as_bytes()))), &[place], &format!("fact {name} from {source}")).map_err(|e| format!("{e:?}"))?;
        let n = hex(name.as_bytes());
        // append-only history: the superseded version is kept with the time it was replaced
        let old = self.doc_text(name).map(|t| hex(t.as_bytes())).unwrap_or_default();
        for r in self.rows(&format!("SELECT name, source, url, fetched, valid_until, text FROM croc_fact WHERE name='{n}'")) {
            let t = if r[5].is_empty() { old.clone() } else { r[5].clone() };
            self.db.execute(&format!("INSERT INTO croc_fact_hist VALUES('{}','{}','{}',{},{},'{}',{})", r[0], r[1], r[2], r[3], r[4], t, now())).map_err(|e| format!("{e:?}"))?;
        }
        self.put_doc(name, text)?;
        self.db.execute(&format!("DELETE FROM croc_fact WHERE name='{n}'")).map_err(|e| format!("{e:?}"))?;
        self.db.execute(&format!("INSERT INTO croc_fact VALUES('{n}','{}','{}',{},{},'{}')", hex(source.as_bytes()), hex(url.as_bytes()), now(), now() + valid_days * 86400, "")).map_err(|e| format!("{e:?}"))?;
        Ok(())
    }
    /// Translation of the current text of fact `name` into `lang`, if one was stored for exactly this text.
    pub fn translation(&mut self, name: &str, lang: &str) -> Option<String> {
        let src = blake3::hash(self.doc_text(name)?.as_bytes()).to_hex().to_string();
        let r = self.rows(&format!("SELECT text FROM croc_fact_tr WHERE name='{}' AND lang='{lang}' AND src='{src}'", hex(name.as_bytes()))).into_iter().next()?;
        Some(unhex(&r[0]))
    }
    pub fn set_translation(&mut self, name: &str, lang: &str, source_text: &str, text: &str) -> Result<(), String> {
        let (n, src) = (hex(name.as_bytes()), blake3::hash(source_text.as_bytes()).to_hex().to_string());
        self.db.execute(&format!("DELETE FROM croc_fact_tr WHERE name='{n}' AND lang='{lang}'")).map_err(|e| format!("{e:?}"))?;
        self.db.execute(&format!("INSERT INTO croc_fact_tr VALUES('{n}','{lang}','{src}','{}',{})", hex(text.as_bytes()), now())).map(|_| ()).map_err(|e| format!("{e:?}"))
    }
    /// Valid facts without a translation of their current text into `lang`: (name, text).
    pub fn untranslated(&mut self, lang: &str) -> Vec<(String, String)> {
        let names: Vec<String> = self.rows("SELECT name FROM croc_fact").into_iter().map(|r| unhex(&r[0])).collect();
        names.into_iter().filter_map(|n| { let f = self.fact(&n)?; self.translation(&n, lang).is_none().then_some((n, f.text)) }).collect()
    }
    /// Exact fact by name (dictionary lookups), if still valid.
    pub fn fact(&mut self, name: &str) -> Option<Fact> {
        let r = self.rows(&format!("SELECT name, source, url, fetched, valid_until, text FROM croc_fact WHERE name='{}'", hex(name.as_bytes()))).into_iter().next()?;
        if r[4].parse::<i64>().ok()? <= now() { return None; }
        let text = if r[5].is_empty() { self.doc_text(name)? } else { unhex(&r[5]) };
        Some(Fact { name: unhex(&r[0]), source: unhex(&r[1]), url: unhex(&r[2]), fetched: r[3].parse().unwrap_or(0), text, score: 1.0 })
    }
    /// Retrieval (TC-008B §3): BM25 over the decoded fact texts through RustedDuck `hybrid_search` (lexical channel only, its
    /// snapshot-bound posting index is reused across queries), exact title matches first; the lexical atlas adds candidates only
    /// when BM25 returns fewer than `k`. Only valid facts with at least `min_overlap` of the query keywords are returned.
    pub fn search(&mut self, query: &str, k: usize, min_overlap: f64) -> Vec<Fact> {
        // retrieval terms: the linguistic form (lemmas) when CROC_LING enables `retrieval` (opt-in), else the baseline
        let kwf = |s: &str| if crate::ling::enabled("retrieval") { crate::ling::terms(s) } else { keywords(s) };
        let q = kwf(query);
        if q.is_empty() { return vec![]; }
        let text: String = query.chars().filter(|c| !c.is_control()).take(2000).collect::<String>().replace('\'', "''");
        let mut names: Vec<String> = self.rows(&format!(
            "SELECT id FROM hybrid_search('croc_doc','id','body','emb','{text}','[1]',{},{},'rrf',1,0) WHERE lexical_score > 0 ORDER BY rank", 4 * k, 16 * k))
            .into_iter().filter_map(|r| self.rows(&format!("SELECT name FROM croc_doc WHERE id={}", r[0])).into_iter().next().map(|mut n| n.remove(0))).collect();
        if names.len() < k {
            if let Ok(Some(v)) = self.k.view(&self.map.name) {
                // Structural candidates first (TC-009A §2): personalised PageRank over documents and their shared
                // content-addressed segments, seeded by the BM25 hits. It only orders candidates; validity and the keyword
                // overlap below still decide every fact.
                let seeds: Vec<_> = names.iter().map(|n| crate::symbol::document_key(n)).collect();
                if !seeds.is_empty() {
                    let follow = [crate::graph::Follow { label: crate::graph::CONTAINS, forward: 1.0, backward: 1.0 }];
                    let ranked = v.graph.ranking_around(&follow, &seeds).and_then(|r| r.rank(&seeds.iter().map(|s| (s, 1.0)).collect::<Vec<_>>(), 16 * k));
                    names.extend(ranked.unwrap_or_default().into_iter().filter(|(key, score)| *score > 0.0 && crate::symbol::is_document(key))
                        .map(|(key, _)| key.name.trim_start_matches(crate::symbol::DOCUMENT).to_string()));
                }
                names.extend(v.near(&lexical_point(query.as_bytes()), 4 * k).unwrap_or_default().iter()
                    .flat_map(|c| c.sources.iter().map(|o| o.document.key.name.trim_start_matches(crate::symbol::DOCUMENT).to_string()).collect::<Vec<_>>()));
            }
        }
        let lq = query.to_lowercase();
        let mut seen = std::collections::HashSet::new();
        let mut out: Vec<(bool, usize, Fact)> = names.into_iter().filter(|n| seen.insert(n.clone())).enumerate().filter_map(|(i, n)| self.fact(&n).map(|f| (i, f))).map(|(i, mut f)| {
            let kw = kwf(&format!("{} {}", f.name, f.text));
            f.score = q.intersection(&kw).count() as f64 / q.len() as f64;
            let title = f.name.rsplit('/').next().unwrap_or("").to_lowercase();
            (!title.is_empty() && lq.contains(&title), i, f) }).filter(|x| x.2.score >= min_overlap).collect();
        out.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1))); // exact title, then BM25 rank, then atlas order
        out.into_iter().take(k).map(|x| x.2).collect()
    }
    /// Execution receipt of one request (TC-008B §10, §13): route, model calls, tokens, queue/wall/CPU time, memory, energy
    /// where measured; JSON text, append-only.
    /// Appends a strategy version unless it equals the latest one; returns its version (blake3 of the state, 16 hex).
    pub fn put_policy(&mut self, name: &str, state: &str) -> String {
        let ver = blake3::hash(state.as_bytes()).to_hex()[..16].to_string();
        if self.policy(name, None).map(|p| p.0) != Some(ver.clone()) {
            // `at` strictly increases (two versions within one second stay ordered)
            let last: i64 = self.rows("SELECT max(at) FROM croc_policy").first().and_then(|r| r[0].parse().ok()).unwrap_or(0);
            let _ = self.db.execute(&format!("INSERT INTO croc_policy VALUES('{}','{ver}',{},'{}')", hex(name.as_bytes()), now().max(last + 1), hex(state.as_bytes())));
        }
        ver
    }
    /// Latest strategy version of `name`, or the given version (rollback): (version, state).
    pub fn policy(&mut self, name: &str, version: Option<&str>) -> Option<(String, String)> {
        let w = version.map(|v| format!(" AND version='{}'", v.chars().filter(char::is_ascii_hexdigit).collect::<String>())).unwrap_or_default();
        let r = self.rows(&format!("SELECT version, state FROM croc_policy WHERE name='{}'{w} ORDER BY at DESC", hex(name.as_bytes()))).into_iter().next()?;
        Some((r[0].clone(), unhex(&r[1])))
    }
    /// All versions of `name`, oldest first: (version, at, state length).
    pub fn policies(&mut self, name: &str) -> Vec<(String, i64, usize)> {
        self.rows(&format!("SELECT version, at, state FROM croc_policy WHERE name='{}' ORDER BY at", hex(name.as_bytes()))).into_iter()
            .map(|r| (r[0].clone(), r[1].parse().unwrap_or(0), r[2].len() / 2)).collect()
    }
    pub fn add_receipt(&mut self, json: &str) {
        let _ = self.db.execute(&format!("INSERT INTO croc_receipt VALUES({},'{}')", now(), hex(json.as_bytes())));
    }
    /// All receipts in insertion order: (unix time, JSON text).
    pub fn receipts(&mut self) -> Vec<(i64, String)> {
        self.rows("SELECT at, json FROM croc_receipt ORDER BY at").into_iter().map(|r| (r[0].parse().unwrap_or(0), unhex(&r[1]))).collect()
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
            m.add_receipt(r#"{"route":"2 exact expression","verdict":"cross_checked"}"#);
            m.add_fact("wiki/de/Eiffelturm", "Der Eiffelturm ist ein 330 Meter hoher Eisenfachwerkturm in Paris.", "Wikipedia", "https://de.wikipedia.org/wiki/Eiffelturm", 30).unwrap();
            m.add_turn("c1", "user", "Hallo");
            let v1 = m.put_policy("pair-plan", "1,1,1,1,1,2,10");
            assert_eq!(m.put_policy("pair-plan", "1,1,1,1,1,2,10"), v1, "unchanged state: no new version");
            m.put_policy("pair-plan", "1,1,1,1,1,3,15");
            assert_eq!(m.policies("pair-plan").len(), 2);
            m.add_receipt(&format!("{{\"v1\":\"{v1}\"}}"));
        }
        let mut m = Memory::open(d.to_str().unwrap()).unwrap();
        let v1 = serde_json::from_str::<serde_json::Value>(&m.receipts()[1].1).unwrap()["v1"].as_str().unwrap().to_string();
        assert_eq!(m.receipts()[0].1, r#"{"route":"2 exact expression","verdict":"cross_checked"}"#);
        // strategy versions survive the restart: latest by default, any stored version on request (rollback)
        assert_eq!(m.policy("pair-plan", None).unwrap().1, "1,1,1,1,1,3,15");
        assert_eq!(m.policy("pair-plan", Some(&v1)).unwrap().1, "1,1,1,1,1,2,10");
        assert!(m.policy("pair-plan", Some("0000")).is_none());
        let f = m.search("Welche Ordnungszahl hat Gold?", 3, 0.5);
        assert_eq!(f.first().map(|f| f.name.as_str()), Some("wiki/de/Gold"));
        assert!(m.search("Wie hoch ist der Eiffelturm?", 3, 0.5).iter().any(|f| f.text.contains("330")));
        assert!(m.lexicon("operation").iter().any(|(p, c)| p == "quersumme" && c == "digitsum"));
        assert_eq!(m.turns("c1").len(), 1);
        m.add_fact("wiki/de/Gold", "Gold hat die Ordnungszahl 79.", "Wikipedia", "https://de.wikipedia.org/wiki/Gold", 30).unwrap();
        assert_eq!(m.rows("SELECT name, text FROM croc_fact_hist").len(), 1, "superseded fact kept");
        assert!(m.fact("wiki/de/Gold").unwrap().text.contains("hat die Ordnungszahl"));
        m.add_answer("k1", "48.500 Euro", "Text", "5 document");
        assert_eq!(m.answer("k1", "Was kostet das Dach?").map(|a| a.0), Some("48.500 Euro".to_string()));
        assert_eq!(m.rows("SELECT v FROM croc_meta WHERE k='schema'")[0][0], "8");
        // translations belong to one source text: a superseded fact needs a new one
        m.set_translation("wiki/de/Gold", "zh", "Gold hat die Ordnungszahl 79.", "金的原子序数是 79。").unwrap();
        assert_eq!(m.translation("wiki/de/Gold", "zh").as_deref(), Some("金的原子序数是 79。"));
        assert!(!m.untranslated("zh").iter().any(|(n, _)| n == "wiki/de/Gold"));
        m.add_fact("wiki/de/Gold", "Gold hat die Ordnungszahl 79 und das Symbol Au.", "Wikipedia", "https://de.wikipedia.org/wiki/Gold", 30).unwrap();
        assert_eq!(m.translation("wiki/de/Gold", "zh"), None);
        assert!(m.untranslated("zh").iter().any(|(n, _)| n == "wiki/de/Gold"));
        let h = m.rows("SELECT text FROM croc_fact_hist");
        assert!(unhex(&h[0][0]).contains("chemisches Element"), "history keeps the superseded text");
        assert!(m.rows("SELECT name FROM croc_fact WHERE text <> ''").is_empty(), "fact text stored once, in croc_doc");
        // TC-008B §3: identifiers and short acronyms are found by BM25 over decoded text, exact title first
        m.add_fact("ops/P-7", "Pumpe P-7 hat den Wartungsintervall 90 Tage.", "Handbuch", "", 30).unwrap();
        m.add_fact("ops/P-17", "Pumpe P-17 hat den Wartungsintervall 30 Tage.", "Handbuch", "", 30).unwrap();
        let p = m.search("Wartungsintervall von P-7", 2, 0.3);
        assert_eq!(p.first().map(|f| f.name.as_str()), Some("ops/P-7"), "{:?}", p.iter().map(|f| &f.name).collect::<Vec<_>>());
        // TC-008B §9: a cached answer never overrides a newer authoritative fact
        std::thread::sleep(std::time::Duration::from_millis(1100));
        m.add_answer("k2", "60 Tage", "Text", "5 document");
        assert!(m.answer("k2", "Wartungsintervall von P-7").is_some());
        std::thread::sleep(std::time::Duration::from_millis(1100));
        m.add_fact("ops/P-7", "Pumpe P-7 hat den Wartungsintervall 120 Tage.", "Handbuch", "", 30).unwrap();
        assert!(m.answer("k2", "Wartungsintervall von P-7").is_none(), "newer fact invalidates the memo");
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
    /// TC-009A §2: BM25 rows without term evidence are not candidates; when BM25 finds fewer than k facts, personalised PageRank over shared segments ranks the fact that shares
    /// content with the BM25 hit ahead of lexically similar but unrelated facts.
    #[test]
    fn search_fills_with_structurally_linked_fact() {
        let d = std::env::temp_dir().join(format!("croc-memory-ppr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let mut m = Memory::open(d.to_str().unwrap()).unwrap();
        let shared = "Bei Störung Ventil V-3 schließen und Leitstand informieren.";
        m.add_fact("ops/kuehlung", &format!("Die Kühlmittelpumpe K-9 versorgt den Reaktorkreis.\n\n{shared}"), "Handbuch", "", 30).unwrap();
        m.add_fact("ops/kuehlraum", "Kühlraum K-8 lagert Getränke der Kantine.", "Handbuch", "", 30).unwrap();
        m.add_fact("ops/kuehlturm", "Kühlturm K-7 kühlt im Sommer zusätzlich.", "Handbuch", "", 30).unwrap();
        // Lexically close to the question, but without a shared term or segment.
        for c in "qxzjvwyfgh".chars() {
            m.add_fact(&format!("ops/frage-{c}"), &format!("Welch{c} Kühlmittelpump{c} versorg{c} de{c} Reaktorkrei{c}?"), "Handbuch", "", 30).unwrap();
        }
        m.add_fact("ops/notfall", &format!("Notfallplan Halle 2, gültig ab Montag.\n\n{shared}"), "Handbuch", "", 30).unwrap();
        let names = |f: Vec<Fact>| f.into_iter().map(|f| f.name).collect::<Vec<_>>();
        let r = names(m.search("Welche Kühlmittelpumpe versorgt den Reaktorkreis?", 2, 0.0));
        assert_eq!(r, ["ops/kuehlung", "ops/notfall"], "{r:?}");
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
