//! Answer path: stored capability first, model only for unseen task structures.
//!
//! 1. The task text's skeleton (numbers replaced by `#`) is looked up in the capability store;
//!    a stored template is instantiated with the text's numbers and evaluated exactly (no model).
//! 2. Otherwise the model writes two independent formalizations (F1, F2). The value is accepted
//!    when both evaluate to the same value and F1 uses every number of the text.
//! 3. A template is stored once two checked formalizations of the same skeleton are the same
//!    computation (agreement at fixed pseudo-random points, `formal::equivalent`: evidence, not a proof); later texts with that
//!    skeleton are answered by step 1.
//!    Disagreement: abstain (no unchecked value is returned).

use crate::calc::Q;
use crate::formal::{coverage, equivalent, instantiate, numbers, skeleton, template, Program};
use crate::symbolic::Capabilities;
use std::collections::HashMap;

/// Q13-23 backward check (FOBAR adapted): instruction for the masked-number task (used by examples/bw.rs and crocsrv)
pub const BWEX: &str = "Im Text ist genau eine gegebene Zahl durch x ersetzt, und die Antwort auf die Frage ist bekannt. Bestimme x: schreibe die Rechnung der Aufgabe mit x als Gleichung und setze x = solve(linke Seite == rechte Seite); die letzte Zeile heißt answer = x. Beispiel: \"Ein Heft kostet x Euro, ein Stift 2 Euro. Tom kauft 4 Hefte und 5 Stifte. Wie viel zahlt Tom? Die Antwort ist 22.\" -> stifte = 5*2; x = solve(4*x + stifte == 22); answer = x";
pub const SYNTAX: &str = "Notation: eine Zeile pro Schritt, name = Ausdruck; Ausdrücke nur aus Zahlen, + - * / , Klammern und Namen früherer Zeilen; die letzte Zeile heißt answer = ... . Belegungen zählen: n = count[a,b,c]{one(a,b) or(a,!c) xor(b,c)=1} (one = genau eine wahr, or = mindestens eine, !x = nicht x, xor(..)=1 verschieden, =0 gleich). Funktionen (Komma trennt Argumente): primes(a, b) = Anzahl Primzahlen von a bis b, gcd(a, b), lcm(a, b), digitsum(n) = Quersumme, median(a, b, ...), next(a1, a2, a3, ...) = nächstes Folgeglied, hm(h, m) = Uhrzeit in Minuten, clock(x) = Minuten als Uhrzeit. Rechne nicht selbst, schreibe nur das Programm.";
pub const EX1: &str = "Beispiel: \"Ein Heft kostet 3 Euro, ein Stift 2 Euro. Tom kauft 4 Hefte und 5 Stifte.\" -> hefte = 4*3; stifte = 5*2; answer = hefte + stifte";
pub const EX2: &str = "Lege zuerst jede gegebene Größe als eigenen Namen an, dann die Rechenschritte. Beispiel: \"Ein Zug fährt 2 Stunden mit 60 km/h und danach 3 Stunden mit 40 km/h.\" -> t1 = 2; v1 = 60; t2 = 3; v2 = 40; s1 = t1*v1; s2 = t2*v2; answer = s1 + s2";

/// Q13-13 experiment switch CROC_SHORT=1: ask for short names (fewer decode tokens; names carry no meaning for the verifier).
pub const SHORT: &str = "Verwende kurze Namen mit höchstens drei Zeichen (z. B. a, b, p1). ";
fn short() -> &'static str {
    if std::env::var("CROC_SHORT").as_deref() == Ok("1") { SHORT } else { "" }
}
pub fn prompt_f1(text: &str) -> String {
    format!("{text} {SYNTAX} {}{EX1}", short())
}
pub fn prompt_f2(text: &str) -> String {
    format!("{text} {SYNTAX} {}{EX2}", short())
}
pub const EX3: &str = "Ordne jeder Zahl im Text zuerst ihre Bedeutung zu (Menge, Preis, Dauer, Anteil); Zahlen, die für die Frage keine Rolle spielen, lässt du weg. Ist die gesuchte Größe nur über eine Beziehung bestimmt, schreibe name = solve(linke Seite == rechte Seite), wobei name in der Gleichung vorkommt. Beispiel: \"Von 100 Euro werden 4 gleich teure Einkäufe bezahlt und 15 Euro Trinkgeld gegeben; die Geldbörse ist 3 Jahre alt. Danach sind noch 25 Euro übrig. Was kostet ein Einkauf?\" -> start = 100; anzahl = 4; trinkgeld = 15; rest = 25; einkauf = solve(start - anzahl*einkauf - trinkgeld == rest); answer = einkauf";
/// Tie-break (Q13-5): asked only when F1/F2 are not accepted.
pub fn prompt_f3(text: &str) -> String {
    format!("{text} {SYNTAX} {EX3}")
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Capability,
    Model { calls: u32 },
    Abstain { calls: u32 },
}

pub struct Formalized {
    pub value: Option<Q>,
    pub covered: bool,
    /// text numbers no live statement uses; None if the answer does not parse
    pub unused: Option<Vec<Q>>,
    pub tpl: Option<String>,
    /// unit consistency (Q13-11); gates the opt-in tie-break
    pub units: crate::units::Verdict,
    /// TC-006: the live program performs at least one operation (operator, function, count, solve); an echo such as
    /// `answer = 1990` is a statement about the text, not a computation
    pub ops: bool,
    /// E1-59: the RustedDuck query that computed `value`
    pub sql: Option<String>,
}

/// Dual acceptance: equal values, and F1 either uses every text number or both
/// formalizations independently leave exactly the same numbers unused (distractors).
pub fn accepts(x1: &Formalized, x2: &Formalized) -> bool {
    x1.value.is_some() && x1.value == x2.value && (x1.covered || (x1.unused.is_some() && x1.unused == x2.unused))
}

/// Parse and evaluate one model answer (`;` or newlines separate statements).
pub fn formalize(text: &str, answer: &str) -> Formalized {
    // German transliteration: the model writes füllmenge and fuellmenge for the same binding (Q10-5 f20i2)
    let mut a = answer.replace(';', "\n");
    for (u, t) in [("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")] {
        a = a.replace(u, t);
    }
    let mut p = Program::parse(&a);
    // Q13-15 name repair (tested helper, adopted E1-59: the crocsrv engine misspells bindings, e.g. anzahl_monat after anzahl_monate);
    // the repaired program is only a proposal and must pass the dual check like any other
    if p.as_ref().and_then(|p| p.eval()).is_none() { if let Some(r) = crate::formal::repair_names(&a) { if let Some(q) = Program::parse(&r) { p = Some(q); } } }
    // E1-59: the value comes from RustedDuck (sqlexec: one SQL query per program); calc.rs is only the cross-check, disagreement = no value
    let rd = p.as_ref().and_then(crate::sqlexec::execute);
    let value = match (&rd, p.as_ref().and_then(|p| p.eval()).map(|(v, _)| v)) { (Some((v, _)), Some(c)) if *v == c => Some(*v), _ => None };
    let sql = rd.map(|(_, q)| q);
    let unused = p.as_ref().map(|p| coverage(text, p));
    let covered = unused.as_ref().is_some_and(|u| u.is_empty());
    let tpl = p.as_ref().and_then(|p| template(text, p));
    let units = p.as_ref().map_or(crate::units::Verdict::Unknown, |p| crate::units::check(text, p));
    let ops = p.as_ref().is_some_and(|p| { let live = p.live(); p.stmts.iter().enumerate().any(|(k, (_, e))| live.contains(&k) && (e.contains(['+', '*', '/', '^', '(', '[']) || e.trim_start_matches('-').contains('-'))) });
    Formalized { value, covered, unused, tpl, units, sql, ops }
}

pub struct Solver {
    pub cap: Capabilities,
    /// E1-59 trace: the RustedDuck SQL that produced the last returned value
    pub last_sql: Option<String>,
    // checked candidate templates per skeleton with the text numbers they came from, not yet confirmed by a second one
    pool: HashMap<String, Vec<(String, Vec<Q>)>>,
    /// Q13-5 tie-break (third formalization on disagreement). Off by default since Q13-8: F2 and F3 shared a
    /// unit error (h x m/s) and outvoted a correct F1. Opt-in: CROC_F3=1; since Q13-11 both members of the
    /// agreeing pair must be unit-consistent (units::check). Tie-broken values never become templates.
    pub tiebreak: bool,
}

/// Slots (text numbers) a template never reads. A template generalizes over a slot only if it reads it or two
/// confirming instances showed different values there (then the slot is a distractor); otherwise the slot is
/// structural for this template (Q13-1: a loop unrolled for n = 2 years ignores n) and is stored as a guard.
fn unread(tpl: &str, slots: usize) -> Vec<usize> {
    (0..slots).filter(|j| {
        let key = format!("${j}");
        !tpl.match_indices(&key).any(|(i, _)| !tpl[i + key.len()..].starts_with(|c: char| c.is_ascii_digit()))
    }).collect()
}

/// Unconfirmed candidate templates of a skeleton, persisted in the store under the class text `skeleton#cand`
/// (records separated by U+1E, fields by U+1F: text numbers as num/den, template), so a later process can confirm
/// them (Q13-3: one croc CLI process per task lost every candidate). Keeps the newest 8 per skeleton.
fn load_pool(cap: &mut Capabilities, sk: &str) -> Vec<(String, Vec<Q>)> {
    let Some((p, _)) = cap.get_text(&format!("{sk}#cand")) else { return Vec::new() };
    p.split('\u{1e}').filter_map(|r| {
        let (n, t) = r.split_once('\u{1f}')?;
        let nums = n.split(',').filter(|x| !x.is_empty()).map(|q| {
            let (a, b) = q.split_once('/')?;
            Some(Q { num: a.parse().ok()?, den: b.parse().ok()? })
        }).collect::<Option<Vec<Q>>>()?;
        Some((t.to_string(), nums))
    }).collect()
}

fn save_pool(cap: &mut Capabilities, sk: &str, pool: &[(String, Vec<Q>)]) {
    let recs: Vec<String> = pool.iter().rev().take(8).rev()
        .map(|(t, n)| format!("{}\u{1f}{t}", n.iter().map(|q| format!("{}/{}", q.num, q.den)).collect::<Vec<_>>().join(",")))
        .collect();
    let _ = cap.put_text(&format!("{sk}#cand"), &recs.join("\u{1e}"), "crocformal-cand", "unconfirmed checked formalizations");
}

/// Cosmetic form of a skeleton (case, whitespace, final punctuation): the same task text, same slots, same order.
fn canon(sk: &str) -> String {
    sk.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ").trim_end_matches(['?', '.', '!', ' ']).to_string()
}

/// Unit signature: the word after each slot, in order (`# kg`, `# %`).
fn signature(sk: &str) -> Vec<String> {
    canon(sk).split('#').skip(1)
        .map(|r| r.split(|c: char| !c.is_alphanumeric() && c != '%').find(|w| !w.is_empty()).unwrap_or("").to_string())
        .collect()
}

fn words(sk: &str) -> std::collections::HashSet<String> {
    canon(sk).split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 4).map(str::to_string).collect()
}

const NEAR_INDEX: &str = "#near-index";
/// Template domains: verified = independently validated, reused without a model call; candidate = agreement only.
const VERIFIED: &str = "crocformal";
const CANDIDATE: &str = "crocformal-candidate";
const SCHEMA: &str = "#capability-schema-2";
const SCHEMA3: &str = "#capability-schema-3";

/// Agreement of two templates and its kind: an exact proof in the rational fragment (`exact::same`), otherwise agreement
/// at 8 fixed pseudo-random points (evidence). A proved difference rejects even when the points agree.
fn agrees(a: &str, b: &str, slots: usize) -> Option<String> {
    match crate::exact::decide(a, b, &[]) {
        crate::exact::Equiv::Exact => Some("proved: identical rational functions on the same domain (exact normal form)".into()),
        crate::exact::Equiv::Conditional { conditions, .. } => Some(format!("proved under conditions: identical wherever {} (exact normal form)", conditions.join(", "))),
        crate::exact::Equiv::Different => None,
        crate::exact::Equiv::Unknown => equivalent(a, b, slots, 8).then(|| "agree at 8 fixed pseudo-random points (evidence, not a proof)".into()),
    }
}

/// Guard lines `#guard j num den` (prefix of the stored payload) and the template after them.
fn split_guards(payload: &str) -> (Vec<(usize, Q)>, &str) {
    let mut g = Vec::new();
    let mut rest = payload;
    while let Some(line) = rest.strip_prefix("#guard ") {
        let (l, r) = line.split_once('\n').unwrap_or((line, ""));
        let v: Vec<i128> = l.split(' ').filter_map(|x| x.parse().ok()).collect();
        if let [j, num, den] = v[..] { g.push((j as usize, Q { num, den })); }
        rest = r;
    }
    (g, rest)
}

impl Solver {
    pub fn open(dir: &str) -> Result<Self, String> {
        let mut s = Solver { last_sql: None, cap: Capabilities::open(dir).map_err(|e| format!("{e:?}"))?, pool: HashMap::new(), tiebreak: std::env::var("CROC_F3").is_ok_and(|v| v == "1") };
        // TC-007G: templates stored before the validation step rest on agreement of formalizations only; they become
        // candidates once (kept, not deleted) and are promoted only by an independent reading
        if s.cap.get_text(SCHEMA).is_none() {
            s.cap.move_domain(VERIFIED, CANDIDATE, "reclassified 2026-12-29 as candidate: agreement of formalizations only, original task not recorded")?;
            s.cap.put_text(SCHEMA, "verified = independently validated; candidate = agreement only", "crocformal-schema", "capability schema 2")?;
        }
        // TC-008A: dimensional consistency alone, or agreement with one of several readings, is no semantic confirmation;
        // templates promoted on that evidence become candidates again (once; payload, record and evidence kept)
        if s.cap.get_text(SCHEMA3).is_none() {
            const NOTE: &str = "reclassified 2026-12-29 as candidate: dimensional consistency or one of several readings is not semantic confirmation";
            let weak = |t: &str| t.contains("dimensional analysis") || t.contains("well-typed readings of the typed word composition");
            s.cap.rewrite_domain(VERIFIED, |p, ev| weak(ev).then(|| (p.to_string(), CANDIDATE.to_string(), format!("{ev}; {NOTE}"))))?;
            s.cap.rewrite_domain("crocformal-record", |p, ev| (ev == "verified" && weak(p)).then(|| (format!("{}\n{NOTE}", p.replacen("status: verified", "status: candidate", 1)), "crocformal-record".to_string(), "candidate".to_string())))?;
            s.cap.put_text(SCHEMA3, "verified = unique independent reading with the same value", "crocformal-schema", "capability schema 3")?;
        }
        Ok(s)
    }

    /// Independent reading of a task (TC-007G, TC-008A): a deterministic procedure, never the agreement of formalizations.
    /// Only the typed word composition with exactly one well-typed reading and the same value confirms a template.
    /// Dimensional consistency alone, or agreement with one of several readings, does not establish what the task means:
    /// such templates stay candidates. A unit-inconsistent template is never validated.
    fn independent(text: &str, p: &crate::formal::Program, v: Q) -> Option<String> {
        if crate::units::check(text, p) == crate::units::Verdict::Inconsistent { return None; }
        match crate::word::solve(text) {
            crate::word::Outcome::Unique(w) => (w.value == v).then(|| format!("typed word composition: {}", w.program.replace('\n', "; "))),
            _ => None,
        }
    }

    /// Writes the record of a stored template: original task, parameter contract, validation evidence, status.
    fn record(&mut self, sk: &str, text: &str, payload: &str, status: &str, evidence: &str) {
        let (guards, _) = split_guards(payload);
        let g: Vec<String> = guards.iter().map(|(j, q)| format!("slot {j} = {q}")).collect();
        let rec = format!("status: {status}\ntask: {text}\ncontract: {} slots; guards [{}]; unit signature [{}]; units consistent\nevidence: {evidence}",
            numbers(text).len(), g.join(", "), signature(sk).join(", "));
        let _ = self.cap.put_text(&format!("{sk}#record"), &rec, "crocformal-record", status);
    }

    /// Record of a stored template, if any.
    /// Verified capabilities as context procedures (TC-008B §6): each confirmed skeleton whose template carries the verified
    /// status becomes one procedure (triggers: the skeleton's words; step: the checked template). Candidates are never offered.
    pub fn procedures(&mut self) -> Vec<crate::context::Procedure> {
        let idx = self.cap.get_text(NEAR_INDEX).map(|x| x.0).unwrap_or_default();
        idx.split('\u{1e}').filter(|c| !c.is_empty()).filter_map(|sk| {
            let (payload, domain) = self.cap.get_text(sk)?;
            (domain == VERIFIED).then(|| crate::context::Procedure { id: sk.to_string(), triggers: vec![sk.replace('#', " ")],
                steps: vec![format!("Verifizierter Rechenweg für \"{sk}\": {}", split_guards(&payload).1)] })
        }).collect()
    }
    pub fn record_of(&mut self, text: &str) -> Option<String> { self.cap.get_text(&format!("{}#record", skeleton(text))).map(|x| x.0) }

    /// Promotes the candidate template of `text` when an independent procedure (`how`, e.g. a native intent) computed the
    /// same value for this task. True if promoted.
    pub fn validate_with(&mut self, text: &str, value: Q, how: &str) -> bool {
        let sk = skeleton(text);
        let Some((payload, domain)) = self.cap.get_text(&sk) else { return false };
        if domain != CANDIDATE { return false; }
        let Some(v) = instantiate(split_guards(&payload).1, text).and_then(|p| crate::sqlexec::execute(&p)).map(|x| x.0) else { return false };
        if v != value { return false; }
        self.store(&sk, &payload, VERIFIED, text, &format!("validated by {how}"));
        true
    }

    /// Stored capability only (no model call): the verified template of the task's skeleton, if its applicability
    /// conditions hold (guards, slot count, unit consistency). A candidate answers only when the independent reading of
    /// this task agrees; it is then promoted to verified.
    pub fn lookup(&mut self, text: &str) -> Option<Q> {
        self.last_sql = None;
        let nums = numbers(text);
        let sk = skeleton(text);
        let (payload, domain) = self.cap.get_text(&sk).or_else(|| self.cap.get_text(&format!("~{}", canon(&sk))))?;
        let (guards, tpl) = split_guards(&payload);
        if !guards.iter().all(|(j, q)| nums.get(*j) == Some(q)) { return None; }
        // E1-59: the stored template runs in RustedDuck as SQL; calc.rs cross-checks
        let p = instantiate(tpl, text)?;
        let (v, sql) = crate::sqlexec::execute(&p)?;
        if p.eval().map(|x| x.0) != Some(v) || crate::units::check(text, &p) == crate::units::Verdict::Inconsistent { return None; }
        if domain != VERIFIED {
            let how = Self::independent(text, &p, v)?;
            self.store(&sk, &payload, VERIFIED, text, &how);
        }
        self.last_sql = Some(sql);
        Some(v)
    }

    /// A confirmed template of a reworded skeleton: same slot count and unit signature, content-word overlap >= 1/2.
    /// Only a candidate: it is used when one fresh formalization is equivalent to it on 8 random points.
    fn near(&mut self, sk: &str) -> Option<String> {
        let (idx, _) = self.cap.get_text(NEAR_INDEX)?;
        let (sig, w) = (signature(sk), words(sk));
        let best = idx.split('\u{1e}').filter(|c| *c != sk && signature(c) == sig)
            .map(|c| { let v = words(c); (v.intersection(&w).count() as f64 / v.union(&w).count().max(1) as f64, c) })
            .filter(|(j, _)| *j >= 0.5).max_by(|a, b| a.0.total_cmp(&b.0))?.1.to_string();
        Some(self.cap.get_text(&best)?.0)
    }

    /// Stores a template confirmed by agreeing formalizations: verified if this task has an independent reading with the
    /// same value, otherwise a candidate (reused only after independent validation).
    fn confirm(&mut self, sk: &str, payload: &str, evidence: &str, text: &str) {
        let tpl = split_guards(payload).1;
        let how = instantiate(tpl, text).and_then(|p| { let v = crate::sqlexec::execute(&p)?.0; Self::independent(text, &p, v) });
        match how {
            Some(h) => self.store(sk, payload, VERIFIED, text, &format!("{evidence}; {h}")),
            None => self.store(sk, payload, CANDIDATE, text, &format!("{evidence}; no independent reading yet")),
        }
    }

    /// Stores a template with its status under its skeleton, its cosmetic form, its record and the reword index.
    fn store(&mut self, sk: &str, payload: &str, domain: &str, text: &str, evidence: &str) {
        let status = if domain == VERIFIED { "verified" } else { "candidate" };
        let plain: String = evidence.chars().filter(|c| c.is_ascii_alphanumeric() || " _.,:;=+*/<>()|-".contains(*c)).collect();
        let _ = self.cap.put_text(sk, payload, domain, &plain);
        let _ = self.cap.put_text(&format!("~{}", canon(sk)), payload, domain, &plain);
        self.record(sk, text, payload, status, evidence);
        let old = self.cap.get_text(NEAR_INDEX).map(|x| x.0).unwrap_or_default();
        let mut idx: Vec<&str> = old.split('\u{1e}').filter(|c| !c.is_empty() && *c != sk).collect();
        idx.push(sk);
        let keep = idx.len().saturating_sub(256);
        let _ = self.cap.put_text(NEAR_INDEX, &idx[keep..].join("\u{1e}"), "crocformal-index", "confirmed skeletons");
    }

    /// Semantic audit of the stored templates (TC-007G): agreement of formalizations, also on different numbers, does not
    /// show that a template means what the request asks. Each indexed skeleton is instantiated (guarded slots with their
    /// guard, the others with distinct primes) and judged by evidence independent of the formalizations:
    /// `conflict` (the typed word composition gives a different unique value, or units are inconsistent, or the template
    /// performs no operation), `not-a-quantity` (an explanation request), `independent` (the typed composition agrees),
    /// `formalization-only` (no independent reading; usable, but its only evidence is agreement).
    /// `texts`: further source requests (e.g. the conversation memory); their skeletons join the reword index.
    pub fn audit(&mut self, texts: &[String]) -> Vec<(String, &'static str, String)> {
        let idx = self.cap.get_text(NEAR_INDEX).map(|x| x.0).unwrap_or_default();
        let mut sks: Vec<String> = idx.split('\u{1e}').filter(|c| !c.is_empty()).map(str::to_string).chain(texts.iter().map(|t| skeleton(t))).collect();
        sks.sort(); sks.dedup();
        let mut out = Vec::new();
        for sk in sks.iter().map(String::as_str) {
            let Some((payload, _)) = self.cap.get_text(sk) else { continue };
            let (guards, tpl) = split_guards(&payload);
            let mut primes = [3i128, 7, 11, 13, 17, 19, 23, 29, 31, 37].into_iter();
            let mut slot = 0usize;
            let text: String = sk.chars().map(|c| if c == '#' { let v = guards.iter().find(|(j, _)| *j == slot).map(|(_, q)| q.to_string()).unwrap_or_else(|| primes.next().unwrap_or(41).to_string()); slot += 1; v } else { c.to_string() }).collect();
            let low = sk.to_lowercase();
            let run = instantiate(tpl, &text).and_then(|p| { let v = crate::sqlexec::execute(&p)?.0; (p.eval().map(|x| x.0) == Some(v)).then_some((v, p)) });
            let verdict = match &run {
                None => "conflict",
                Some((v, p)) => {
                    let live = p.live();
                    let ops = p.stmts.iter().enumerate().any(|(k, (_, e))| live.contains(&k) && (e.contains(['+', '*', '/', '^', '(', '[']) || e.trim_start_matches('-').contains('-')));
                    if ["erkläre", "erklär", "beschreibe", "explain", "describe", "warum", "why"].iter().any(|w| low.starts_with(w) || low.contains(&format!(" {w} "))) { "not-a-quantity" }
                    else if !ops || crate::units::check(&text, p) == crate::units::Verdict::Inconsistent { "conflict" }
                    else { match crate::word::solve(&text) {
                        crate::word::Outcome::Unique(w) if w.value == *v => "independent",
                        crate::word::Outcome::Unique(_) => "conflict",
                        crate::word::Outcome::Ambiguous(r) if !r.iter().any(|x| x.1 == *v) => "conflict",
                        _ => "formalization-only" } }
                }
            };
            // record the original task where the conversation memory knows it; promote on an independent reading
            let src = texts.iter().find(|t| skeleton(t) == sk).cloned();
            let domain = self.cap.get_text(sk).map(|x| x.1).unwrap_or_default();
            if verdict == "independent" && domain == CANDIDATE { self.store(sk, &payload, VERIFIED, src.as_deref().unwrap_or(&text), "semantic audit: typed word composition agrees"); }
            else if let (Some(t), true) = (&src, self.cap.get_text(&format!("{sk}#record")).is_none()) {
                let status = if domain == VERIFIED { "verified" } else { "candidate" };
                self.record(sk, t, &payload, status, &format!("semantic audit: {verdict}; stored before records"));
            }
            out.push((sk.to_string(), verdict, format!("{text} -> {}", run.map_or("no value".into(), |(v, _)| v.to_string()))));
        }
        out
    }

    /// Retires a skeleton's template and its cosmetic form (kept, not deleted).
    pub fn retire(&mut self, sk: &str, reason: &str) -> bool {
        let a = self.cap.retire_one(sk, reason).unwrap_or(false);
        let b = self.cap.retire_one(&format!("~{}", canon(sk)), reason).unwrap_or(false);
        a || b
    }

    pub fn answer(&mut self, text: &str, model: &mut dyn FnMut(&str) -> String) -> (Option<Q>, Source) {
        self.answer_checked(text, model, &mut |_, _| true)
    }

    /// As `answer`, with an independent check before anything is accepted or stored (E1-58): `check(value, unused)` gets the
    /// accepted value and the text numbers the formalizations leave unused; false = no answer, nothing stored, no candidate kept.
    pub fn answer_checked(&mut self, text: &str, model: &mut dyn FnMut(&str) -> String, check: &mut dyn FnMut(Q, &[Q]) -> bool) -> (Option<Q>, Source) {
        let sk = skeleton(text);
        let nums = numbers(text);
        if let Some(v) = self.lookup(text) {
            return (Some(v), Source::Capability);
        }
        let x1 = formalize(text, &model(&prompt_f1(text)));
        // E1-59: without a tie-break, a first formalization with no value can never be accepted; skip the second call
        if x1.value.is_none() && !self.tiebreak { return (None, Source::Abstain { calls: 1 }); }
        // TC-007 item 6: a reworded task reuses a confirmed template when this formalization is equivalent to it
        if let (Some(v1), Some(t1), true) = (x1.value, x1.tpl.as_ref(), x1.covered && x1.ops && x1.units != crate::units::Verdict::Inconsistent) {
            if let Some(payload) = self.near(&sk) {
                let (guards, tpl) = split_guards(&payload);
                let run = instantiate(tpl, text).and_then(|p| crate::sqlexec::execute(&p).map(|(v, sql)| (v, sql, p.eval().map(|x| x.0))));
                let kind = agrees(tpl, t1, nums.len());
                let agree = guards.iter().all(|(j, q)| nums.get(*j) == Some(q)) && kind.is_some()
                    && run.as_ref().is_some_and(|(v, _, e)| *v == v1 && *e == Some(v1))
                    && check(v1, x1.unused.as_deref().unwrap_or(&[]));
                if agree {
                    self.last_sql = run.map(|r| r.1);
                    self.confirm(&sk, &payload, &format!("reworded task: one checked formalization and a stored template {}", kind.as_deref().unwrap_or("")), text);
                    return (Some(v1), Source::Model { calls: 1 });
                }
            }
        }
        let x2 = formalize(text, &model(&prompt_f2(text)));
        let slots = nums.len();
        // E1-59: a program that uses none of the text numbers is a model-asserted constant, not a computation; never accepted or learned
        // TC-006: ... and performs an operation; units::check is an acceptance condition (audit correction 8): a unit-inconsistent program is never accepted
        let computes = |x: &Formalized| x.ops && x.units != crate::units::Verdict::Inconsistent && x.unused.as_ref().is_some_and(|u| slots == 0 || u.len() < slots);
        // Q13-5: on disagreement a third formalization may complete an agreeing pair (same accepts() rule)
        let dual = accepts(&x1, &x2) && computes(&x1) && computes(&x2);
        let x3 = (!dual && self.tiebreak).then(|| formalize(text, &model(&prompt_f3(text))));
        let calls = if x3.is_some() { 3 } else { 2 };
        let value = if dual { x1.value } else {
            x3.as_ref().and_then(|x3| [(&x1, x3), (x3, &x1), (&x2, x3), (x3, &x2)].into_iter().find(|(a, b)| accepts(a, b) && computes(a) && computes(b) && [a, b].iter().all(|x| x.units != crate::units::Verdict::Inconsistent)).and_then(|(a, _)| a.value))
        };
        self.last_sql = value.and_then(|v| [Some(&x1), Some(&x2), x3.as_ref()].into_iter().flatten().find(|x| x.value == Some(v)).and_then(|x| x.sql.clone()));
        let unused: Vec<Q> = x1.unused.iter().chain(x2.unused.iter()).flatten().cloned().collect();
        if let Some(v) = value { if !check(v, &unused) { return (None, Source::Abstain { calls }); } }
        let ok = value.is_some();
        if !self.pool.contains_key(&sk) {
            let p = load_pool(&mut self.cap, &sk);
            self.pool.insert(sk.clone(), p);
        }
        let pool = self.pool.get_mut(&sk).unwrap();
        let before = pool.len();
        let mut confirmed = None;
        'acc: for x in [&x1, &x2] {
            // a candidate must compute (TC-006); a candidate of the same instance (same text numbers) from an earlier request is the same request asked
            // again, and under deterministic decoding the same output: it never counts as the second, independent formalization
            if let (Some(t), true) = (&x.tpl, (x.covered || dual) && x.value.is_some() && computes(x)) {
                let kinds: Vec<(String, &Vec<Q>)> = pool.iter().enumerate().filter(|(i, (_, n))| *i >= before || *n != nums).map(|(_, e)| e).filter_map(|(old, n)| agrees(old, t, slots).map(|k| (k, n))).collect();
                let agree: Vec<&Vec<Q>> = kinds.iter().map(|x| x.1).collect();
                if !agree.is_empty() {
                    let guards: String = unread(t, slots).into_iter()
                        .filter(|&j| agree.iter().all(|n| n.get(j) == nums.get(j)))
                        .map(|j| format!("#guard {j} {} {}\n", nums[j].num, nums[j].den)).collect();
                    confirmed = Some((format!("{guards}{t}"), kinds[0].0.clone()));
                    break 'acc;
                }
                pool.push((t.clone(), nums.clone()));
            }
        }
        let changed = (pool.len() != before).then(|| pool.clone());
        if let Some((payload, kind)) = confirmed { self.confirm(&sk, &payload, &format!("two checked formalizations {kind}"), text); }
        if let Some(p) = changed { save_pool(&mut self.cap, &sk, &p); }
        if ok {
            (value, Source::Model { calls })
        } else {
            (None, Source::Abstain { calls })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umlaut_spellings_name_the_same_binding() {
        let f = formalize("360 Liter, 110 Liter, 10 pro Minute", "fuellmenge = 360 - 110; answer = füllmenge / 10");
        assert_eq!(f.value.and_then(|q| q.integer()), Some(25));
    }

    #[test]
    fn reworded_task_reuses_the_template_with_one_call() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-r-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (a, b) = (n[0].integer().unwrap(), n[1].integer().unwrap());
            if p.contains("Lege zuerst") { format!("x = {a}; y = {b}; answer = x*y + x") } else { format!("answer = {a}*({b}+1)") }
        };
        for (a, b) in [(7, 12), (9, 15)] { s.answer(&format!("Ein Paket wiegt {a} kg, es gibt {b} Pakete und noch eins."), &mut model); }
        // agreement alone leaves a candidate; an independent procedure validates it
        assert!(s.record_of("Ein Paket wiegt 9 kg, es gibt 15 Pakete und noch eins.").is_some_and(|r| r.starts_with("status: candidate")));
        assert!(s.validate_with("Ein Paket wiegt 9 kg, es gibt 15 Pakete und noch eins.", Q { num: 144, den: 1 }, "test reading"));
        // cosmetic variant: no call
        let mut never = |_: &str| -> String { panic!("model called for a cosmetic variant") };
        let (v, src) = s.answer("ein paket  wiegt 2 kg, es gibt 3 Pakete und noch eins", &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(8), Source::Capability));
        // reworded: one call that agrees with the stored template
        let mut calls = 0;
        let mut one = |p: &str| -> String { calls += 1; let n = numbers(p); format!("answer = {}*({}+1)", n[0].integer().unwrap(), n[1].integer().unwrap()) };
        let (v, src) = s.answer("Jedes Paket wiegt 4 kg; wir haben 5 Pakete und noch eins dazu.", &mut one);
        assert_eq!((v.and_then(|q| q.integer()), src, calls), (Some(24), Source::Model { calls: 1 }, 1));
        // the reworded skeleton is stored, but only as a candidate (its evidence is agreement)
        assert!(s.lookup("Jedes Paket wiegt 6 kg; wir haben 2 Pakete und noch eins dazu.").is_none());
        // swapped roles: the fresh formalization is not equivalent, so the normal two-call path decides
        let mut calls = 0;
        let mut swap = |p: &str| -> String { calls += 1; let n = numbers(p); format!("answer = {}*({}+1)", n[1].integer().unwrap(), n[0].integer().unwrap()) };
        let (_, src) = s.answer("Wir haben 3 kg je Paket, insgesamt 8 Pakete und noch eins dabei.", &mut swap);
        assert_ne!(src, Source::Model { calls: 1 });
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Maintenance (TC-007G): retire stored templates that perform no operation (confirmed before the pool required one).
    /// CROC_CAP_AUDIT=<capability db> lists them; CROC_CAP_RETIRE=1 also retires them (the server must be stopped).
    /// CROC_CAP_AUDIT=<capability db>: semantic audit of every indexed template; CROC_CAP_RETIRE=1 retires conflicts and
    /// non-quantity templates (server stopped).
    #[test]
    #[ignore]
    fn audit_semantics() {
        let Ok(path) = std::env::var("CROC_CAP_AUDIT") else { return };
        let mut s = Solver::open(&path).unwrap();
        let texts = std::env::var("CROC_CAP_TEXTS").ok().and_then(|d| crate::memory::Memory::open(&d).ok()).map(|mut m| m.user_texts()).unwrap_or_default();
        let rows = s.audit(&texts);
        eprintln!("templates (rows incl. normal forms): verified {}, candidate {}, records {}; audited (source text known): {}, source texts: {}", s.cap.count(VERIFIED), s.cap.count(CANDIDATE), s.cap.count("crocformal-record"), rows.len(), texts.len());
        let mut n = std::collections::BTreeMap::new();
        for (sk, v, ex) in &rows { *n.entry(*v).or_insert(0) += 1; if *v != "independent" && *v != "formalization-only" { eprintln!("{v}: {sk} | {ex}"); } }
        eprintln!("audit: {n:?} of {}", rows.len());
        if std::env::var("CROC_CAP_RETIRE").as_deref() == Ok("1") {
            for (sk, v, _) in rows.iter().filter(|r| r.1 == "conflict" || r.1 == "not-a-quantity") { eprintln!("retired {}: {sk}", s.retire(sk, &format!("semantic audit {v}"))); }
        }
    }

    #[test]
    #[ignore]
    fn audit_templates_without_operation() {
        let Ok(path) = std::env::var("CROC_CAP_AUDIT") else { return };
        let mut cap = crate::symbolic::Capabilities::open(&path).unwrap();
        let computes = |payload: &str| { let t: String = payload.lines().filter(|l| !l.starts_with("#guard")).collect::<Vec<_>>().join("\n");
            crate::formal::Program::parse(&t.replace('$', "")).map_or(true, |p| { let live = p.live(); p.stmts.iter().enumerate().any(|(k, (_, e))| live.contains(&k) && (e.contains(['+', '*', '/', '^', '(', '[']) || e.trim_start_matches('-').contains('-'))) }) };
        if std::env::var("CROC_CAP_RETIRE").as_deref() == Ok("1") {
            for p in cap.retire_text("crocformal", "template performs no operation", computes).unwrap() { eprintln!("retired: {p:?}"); }
        } else { eprintln!("audit only; set CROC_CAP_RETIRE=1 to retire"); }
    }

    #[test]
    fn asking_the_same_instance_again_confirms_nothing() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-same-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        // deterministic model: style 1 computes a*b, style 2 something else; asking twice repeats style 1 exactly
        let mut model = |p: &str| -> String { let n = numbers(p); let (a, b) = (n[0].integer().unwrap(), n[1].integer().unwrap());
            if p.contains("Lege zuerst") { format!("answer = {a}+{b}") } else { format!("answer = {a}*{b}") } };
        let t = "Ein Regal hat 4 Böden mit je 6 Büchern.";
        let _ = s.answer(t, &mut model);
        let _ = s.answer(t, &mut model);
        assert!(s.lookup(t).is_none(), "a repeated identical request is not a second formalization");
        let mut echo = |_: &str| -> String { "answer = 1".into() }; // no operation: never a candidate
        let e = "Erkläre in 1 Satz, was 1 Primzahlzwilling ist.";
        let _ = s.answer(e, &mut echo); let _ = s.answer(e, &mut echo);
        assert!(s.lookup(e).is_none(), "a template without an operation is never stored");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dimensionally_consistent_but_wrong_programs_stay_candidates() {
        // TC-008A: the typed composition declines this task; two agreeing, unit-consistent programs that use every given
        // quantity, but compute the wrong thing (one wall too many), must not become a verified capability
        let dir = std::env::temp_dir().join(format!("croc-pipeline-u-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        let t = |k: i64, a: i64, b: i64| format!("1 Zimmer hat {k} Wände, jede ist {a} Meter lang und {b} Meter hoch. Wie viele Quadratmeter Wand sind das?");
        assert!(matches!(crate::word::solve(&t(4, 5, 3)), crate::word::Outcome::None), "the typed composition declines this one");
        let wrong = crate::formal::Program::parse("answer = (4+1)*5*3").unwrap();
        assert_eq!(crate::units::check(&t(4, 5, 3), &wrong), crate::units::Verdict::Consistent, "dimensionally correct");
        let mut model = |p: &str| -> String { let n = numbers(p); let (k, a, b) = (n[1].integer().unwrap(), n[2].integer().unwrap(), n[3].integer().unwrap());
            if p.contains("Lege zuerst") { format!("w = {k} + 1; f = {a}*{b}; answer = w*f") } else { format!("answer = ({k}+1)*{a}*{b}") } };
        assert_eq!(s.answer(&t(4, 5, 3), &mut model).0.and_then(|q| q.integer()), Some(75));
        assert!(s.record_of(&t(4, 5, 3)).is_some_and(|r| r.starts_with("status: candidate")), "{:?}", s.record_of(&t(4, 5, 3)));
        assert!(s.lookup(&t(2, 6, 2)).is_none(), "a candidate without a unique independent reading never answers alone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_of_several_readings_is_no_confirmation() {
        // two well-typed readings (360 km correct, 340 km with the speeds swapped); a template computing the swapped
        // reading agrees with one of them and is unit-consistent, yet stays a candidate
        let dir = std::env::temp_dir().join(format!("croc-pipeline-a-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        let t = |a: i64, b: i64, c: i64, d: i64| format!("Ein Zug fährt {a} Stunden mit {b} km/h und {c} Stunden mit {d} km/h. Wie viele km fährt er?");
        assert!(matches!(crate::word::solve(&t(2, 60, 3, 80)), crate::word::Outcome::Ambiguous(r) if r.iter().any(|x| x.1.integer() == Some(340))));
        let mut model = |p: &str| -> String { let n = numbers(p); let v: Vec<i128> = n.iter().map(|x| x.integer().unwrap()).collect();
            if p.contains("Lege zuerst") { format!("x = {}*{}; y = {}*{}; answer = x + y", v[0], v[3], v[2], v[1]) } else { format!("answer = {}*{} + {}*{}", v[0], v[3], v[2], v[1]) } };
        assert_eq!(s.answer(&t(2, 60, 3, 80), &mut model).0.and_then(|q| q.integer()), Some(340));
        assert!(s.record_of(&t(2, 60, 3, 80)).is_some_and(|r| r.starts_with("status: candidate")));
        assert!(s.lookup(&t(1, 50, 4, 70)).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn weakly_promoted_capabilities_are_reclassified_with_their_evidence() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-weak-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let t = "1 Zimmer hat 4 Wände, jede ist 5 Meter lang und 3 Meter hoch. Wie viele Quadratmeter Wand sind das?";
        {   // state written by the TC-008 build: schema 2 present, a template promoted by dimensional analysis, with record
            let mut c = Capabilities::open(dir.to_str().unwrap()).unwrap();
            c.put_text(SCHEMA, "x", "crocformal-schema", "capability schema 2").unwrap();
            let tpl = template(t, &Program::parse("answer = 4*5*3").unwrap()).unwrap();
            c.put_text(&skeleton(t), &tpl, VERIFIED, "dimensional analysis: the program yields the asked unit and uses every given quantity").unwrap();
            c.put_text(&format!("{}#record", skeleton(t)), &format!("status: verified\ntask: {t}\nevidence: dimensional analysis: the program yields the asked unit"), "crocformal-record", "verified").unwrap();
        }
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        assert_eq!((s.cap.count(VERIFIED), s.cap.count(CANDIDATE)), (0, 1));
        let r = s.record_of(t).unwrap();
        assert!(r.starts_with("status: candidate") && r.contains("evidence: dimensional analysis") && r.contains("reclassified 2026-12-29"), "{r}");
        assert!(s.lookup(t).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stored_templates_become_candidates_once_and_are_kept() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-m-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let t = "Ein Kino hat 12 Reihen mit je 20 Plätzen. Wie viele Plätze gibt es?";
        {   // a template stored before the validation step (domain crocformal, no record)
            let mut c = Capabilities::open(dir.to_str().unwrap()).unwrap();
            let tpl = template(t, &Program::parse("answer = 12*20").unwrap()).unwrap();
            c.put_text(&skeleton(t), &tpl, VERIFIED, "two checked formalizations").unwrap();
        }
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        assert_eq!((s.cap.count(VERIFIED), s.cap.count(CANDIDATE)), (0, 1), "reclassified, not deleted");
        // the independent typed reading validates it on its next use: verified, answered without a model
        assert_eq!(s.lookup("Ein Kino hat 5 Reihen mit je 7 Plätzen. Wie viele Plätze gibt es?").and_then(|q| q.integer()), Some(35));
        assert_eq!((s.cap.count(VERIFIED), s.cap.count(CANDIDATE)), (2, 0));
        drop(s);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        assert_eq!(s.cap.count(VERIFIED), 2, "the reclassification runs once");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn second_instance_is_answered_without_model() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        // a fake model: two styles of the same computation
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (a, b) = (n[0].integer().unwrap(), n[1].integer().unwrap());
            if p.contains("Lege zuerst") { format!("x = {a}; y = {b}; answer = x*y + x") } else { format!("answer = {a}*({b}+1)") }
        };
        let t1 = "Ein Paket wiegt 7 kg, es gibt 12 Pakete und noch eins.";
        let (v, src) = s.answer(t1, &mut model);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(91), Source::Model { calls: 2 }));
        // no independent reading of "und noch eins": a candidate, so the model is asked again
        let t2 = "Ein Paket wiegt 9 kg, es gibt 15 Pakete und noch eins.";
        let (v, src) = s.answer(t2, &mut model);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(144), Source::Model { calls: 2 }));
        // with an independent typed reading the confirmed template is verified at once and reused without a model
        let mut prod = |p: &str| -> String { let n = numbers(p); let (a, b) = (n[0].integer().unwrap(), n[1].integer().unwrap());
            if p.contains("Lege zuerst") { format!("r = {a}; p = {b}; answer = r*p") } else { format!("answer = {a}*{b}") } };
        let (v, _) = s.answer("Ein Kino hat 12 Reihen mit je 20 Plätzen. Wie viele Plätze gibt es?", &mut prod);
        assert_eq!(v.and_then(|q| q.integer()), Some(240));
        let k = "Ein Kino hat 15 Reihen mit je 30 Plätzen. Wie viele Plätze gibt es?";
        assert!(s.record_of(k).is_some_and(|r| r.starts_with("status: verified") && r.contains("task: Ein Kino hat 12 Reihen") && r.contains("typed word composition")));
        let mut never = |_: &str| -> String { panic!("model called for a verified structure") };
        let (v, src) = s.answer(k, &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(450), Source::Capability));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn candidates_survive_a_restart_and_confirm_a_distractor() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-c-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // F1 and F2 differ in form but agree in value; both ignore the age (distractor), so no template from one
        // instance alone unless the forms are equivalent: here only F1 is checked-covered-free, F2 uses another form.
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (a, b) = (n[0].integer().unwrap(), n[2].integer().unwrap());
            if p.contains("Lege zuerst") { format!("x = {a}; y = {b}; answer = x*y") } else { format!("answer = {a}*{b}") }
        };
        let t = |a: i64, age: i64, b: i64| format!("Eine Kiste wiegt {a} kg, der Fahrer ist {age} Jahre alt, es gibt {b} Kisten.");
        {
            let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
            assert_eq!(s.answer(&t(3, 40, 7), &mut model).0.and_then(|q| q.integer()), Some(21));
        }
        // new process, other age: confirms across instances, the age is a distractor -> no guard
        {
            let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
            assert_eq!(s.answer(&t(5, 33, 6), &mut model).0.and_then(|q| q.integer()), Some(30));
        }
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        assert!(s.lookup(&t(4, 51, 9)).is_none(), "a candidate is not reused without validation");
        assert!(s.validate_with(&t(4, 51, 9), Q { num: 36, den: 1 }, "test reading"));
        let mut never = |_: &str| -> String { panic!("model called for a known structure") };
        let (v, src) = s.answer(&t(4, 51, 9), &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(36), Source::Capability));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unread_structural_number_guards_the_template() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-g-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        // the model unrolls "n Jahre" instead of reading n (Q13-1 family 16)
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (k, a) = (n[0].integer().unwrap(), n[2].integer().unwrap());
            if p.contains("Lege zuerst") { format!("k = {k}; f = 1 + {a}/100; answer = k*f*f") } else { format!("answer = {k}*(1+{a}/100)*(1+{a}/100)") }
        };
        let (v, _) = s.answer("Betrag 200 Euro, 2 Jahre, 10 Prozent.", &mut model);
        assert_eq!(v.and_then(|q| q.integer()), Some(242));
        assert!(s.validate_with("Betrag 200 Euro, 2 Jahre, 10 Prozent.", Q { num: 242, den: 1 }, "test reading"));
        let mut never = |_: &str| -> String { panic!("model called for a known structure") };
        let (v, src) = s.answer("Betrag 300 Euro, 2 Jahre, 10 Prozent.", &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(363), Source::Capability));
        // n = 3 differs from the guarded value: no capability answer, the model is asked (here: abstains)
        let (v, src) = s.answer("Betrag 200 Euro, 3 Jahre, 10 Prozent.", &mut |_| String::new());
        assert_eq!((v, src), (None, Source::Abstain { calls: 1 })); // E1-59: F2 skipped when F1 has no value
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn constant_answer_is_not_a_computation() {
        // E1-59: both formalizations assert the value without using a text number (e.g. a count the notation cannot express)
        let dir = std::env::temp_dir().join(format!("croc-pipeline-k-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        let (v, src) = s.answer("How many prime numbers are there between 10 and 30?", &mut |_| "answer = 6".to_string());
        assert_eq!((v, src), (None, Source::Abstain { calls: 2 }));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn third_formalization_breaks_a_tie_but_not_a_three_way_split() {
        let dir = std::env::temp_dir().join(format!("croc_tie_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        s.tiebreak = true;
        // F1 misreads, F2 and F3 agree (Q13-5 f28i0 pattern)
        let mut m = |p: &str| if p.contains("Lege zuerst") || p.contains("Ordne jeder") { "a = 6; b = 2; answer = a*b".into() } else { "answer = 6/2".to_string() };
        let (v, src) = s.answer("6 Kisten zu je 2 Flaschen.", &mut m);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(12), Source::Model { calls: 3 }));
        // all three differ: abstain
        let mut m3 = |p: &str| if p.contains("Lege zuerst") { "answer = 7*3".into() } else if p.contains("Ordne jeder") { "answer = 7-3".into() } else { "answer = 7+3".to_string() };
        let (v, src) = s.answer("7 Kisten mit 3 Flaschen.", &mut m3);
        assert_eq!((v, src), (None, Source::Abstain { calls: 3 }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}