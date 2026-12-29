//! Native intent recognition (TC-007), an extension of the capability selector, not a second router.
//!
//! Every intent is a set of grammar patterns over a normalized utterance (lower case, numbers -> `#`, punctuation
//! removed, politeness prefixes and articles dropped, words mapped to grammar vocabulary through the synonym tables).
//! All patterns of all intents are compiled into ONE minimized multi-pattern DFA (regex-automata dense, all matches,
//! anchored: the whole utterance must match, as in RE2::Set / Snips' deterministic parser). Each pattern carries a final
//! weight; the best-weighted intent wins, a tie between different intents is reported as ambiguous.
//!
//! Slots are typed: numbers come from `formal::number_spans` in text order, free text is the remainder after a literal
//! prefix. Execution is authorized only by an explicit contract over the slots (`int`, `nonzero`, `le`, `span`, `max`,
//! arity); program intents then run in RustedDuck SQL and must agree with the exact calculator. Similarity (`suggest`)
//! never executes: it only proposes a reading to the user.

use crate::calc::Q;
use regex_automata::{dfa::{dense, Automaton}, Anchored, Input, MatchKind, PatternSet};
use rustedduck::sparse_vector::{SparseIndex, SparseLimits, SparseVector};
use std::collections::{BTreeSet, HashSet};

/// One stored pattern of an intent (table `croc_intent`).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub intent: String,
    /// `grammar`: regex over the normalized utterance; `prefix`: literal prefixes (`|`-separated) followed by free text
    pub kind: String,
    pub pattern: String,
    /// `program:<template>` ($0.., `$*` = all comma-separated, `$+` = all joined by +, `$n` = count),
    /// `lexicon`, `fact`, `remember`, `recall`
    pub exec: String,
    /// `;`-separated clauses: `args a b`, `int $i|*`, `nonzero $i`, `le $i $j`, `span $i $j N`, `max $i|* N`
    pub contract: String,
    pub weight: i64,
    pub example: String,
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    /// intent, index of the winning row, weight
    Unique(String, usize, i64),
    Ambiguous(Vec<String>),
    None,
}

pub struct Utterance {
    pub form: String,
    /// the form before synonym substitution (key of verified mappings)
    pub raw: String,
    pub nums: Vec<String>,
    /// (word, grammar word) replacements made through the synonym tables
    pub subs: Vec<(String, String)>,
}

// "mal" is not dropped: between numbers it is multiplication ("3 mal 4"); "sag mal" is a lead
const POLITE: [&str; 8] = ["bitte", "doch", "eigentlich", "einmal", "gerne", "gern", "please", "kindly"];
const ARTICLES: [&str; 10] = ["der", "die", "das", "den", "dem", "des", "the", "a", "an", "es"];
const LEADS: [&str; 19] = ["sag mal", "sagen", "sag", "sage", "weißt du", "kannst du mir", "kannst du", "könntest du mir", "könntest du", "sag mir", "sage mir", "nenne mir", "ich möchte wissen",
    "can you tell me", "could you tell me", "can you", "could you", "tell me", "i would like to know"];
/// Optional verb prefix allowed before every grammar pattern.
const VERB: &str = "((berechne|bestimme|ermittle|finde|zähle|rechne|was ist|was sind|wie viel ist|wie viel sind|wieviel ist|wieviel sind|calculate|compute|find|count|what is|what are|how much is) )?";

/// Normalized form of an utterance. `syn(word)` returns synonyms; a word outside the grammar vocabulary is replaced by
/// its unique synonym inside the vocabulary (adaptive symbol table -> grammar symbol).
pub fn normalize(text: &str, vocab: &HashSet<String>, syn: &mut dyn FnMut(&str) -> Vec<String>) -> Utterance {
    let spans = crate::formal::number_spans(text);
    let nums: Vec<String> = spans.iter().map(|&(a, b)| text[a..b].replace(',', ".")).collect();
    let mut s = String::new();
    let mut last = 0;
    for &(a, b) in &spans { s.push_str(&text[last..a]); s.push_str(" # "); last = b; }
    s.push_str(&text[last..]);
    let s: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() || "#%+*/".contains(c) { c } else { ' ' }).collect();
    let mut w: Vec<String> = s.split_whitespace().filter(|x| !POLITE.contains(x)).map(str::to_string).collect();
    loop {
        let j = w.join(" ");
        let Some(l) = LEADS.iter().filter(|l| j == **l || j.starts_with(&format!("{l} "))).max_by_key(|l| l.len()) else { break };
        w.drain(..l.split(' ').count());
    }
    let w: Vec<String> = w.into_iter().filter(|x| !ARTICLES.contains(&x.as_str())).collect();
    let raw = w.join(" ");
    let mut subs = Vec::new();
    let w: Vec<String> = w.into_iter().map(|x| {
        // grammar words and their inflections (a grammar word is a prefix: "primzahl" -> "primzahlen") stay as they are
        if x == "#" || x.chars().count() < 4 || vocab.iter().any(|v| x.starts_with(v.as_str())) { return x; }
        // imperative "errechne" is listed as infinitive "errechnen"; a grammar verb "berechne" matches "berechnen"
        let s: Vec<String> = syn(&x).into_iter().chain(syn(&format!("{x}n"))).map(|y| y.to_lowercase())
            .filter_map(|y| if vocab.contains(&y) { Some(y) } else { y.strip_suffix('n').filter(|z| vocab.contains(*z)).map(str::to_string) })
            .collect::<HashSet<_>>().into_iter().collect();
        // several grammar words are fine when all of them are interchangeable command verbs (one grammar class)
        let verbs = || VERB.split(|c: char| !c.is_alphanumeric());
        let pick = if s.len() == 1 { s.first().cloned() } else if !s.is_empty() && s.iter().all(|y| verbs().any(|v| v == y)) { s.iter().min().cloned() } else { None };
        match pick { Some(p) => { subs.push((x, p.clone())); p } None => x }
    }).collect();
    Utterance { form: w.join(" "), raw, nums, subs }
}

pub struct Recognizer { rows: Vec<Row>, dfa: dense::DFA<Vec<u32>>, pub vocab: HashSet<String>, memory: Option<SparseIndex> }

/// Content words of a form or example (at least four letters).
fn content(f: &str) -> HashSet<String> { f.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 4).map(str::to_string).collect() }
/// Deterministic address of a word (FNV-1a); a collision only widens the candidate set, which is then checked exactly.
fn addr(w: &str) -> u32 { w.bytes().fold(0x811c9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x01000193)) }
fn hashed(ws: &HashSet<String>) -> Vec<u32> { let mut d: Vec<u32> = ws.iter().map(|w| addr(w)).collect(); d.sort_unstable(); d.dedup(); d }

fn escape(s: &str) -> String { s.chars().map(|c| if "\\.+*?()|[]{}^$#&-~".contains(c) { format!("\\{c}") } else { c.to_string() }).collect() }

impl Recognizer {
    pub fn new(rows: Vec<Row>) -> Result<Self, String> {
        let pats: Vec<String> = rows.iter().map(|r| if r.kind == "prefix" {
            format!("^(?:{}) [^#]+$", r.pattern.split('|').map(escape).collect::<Vec<_>>().join("|"))
        } else { format!("^{VERB}(?:{})( aus)?$", r.pattern.replace('#', "\\#")) }).collect();
        let dfa = dense::Builder::new()
            .configure(dense::Config::new().match_kind(MatchKind::All).minimize(true))
            .build_many(&pats).map_err(|e| e.to_string())?;
        let vocab = rows.iter().flat_map(|r| r.pattern.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 4).map(str::to_string).collect::<Vec<_>>())
            .chain(VERB.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 4).map(str::to_string)).collect();
        // conditional memory (Engram-style hashed lookup, no trained embedding): example words -> rows, in RustedDuck's sparse index
        let mut ids = Vec::new(); let mut co = Vec::new();
        for (i, r) in rows.iter().enumerate().filter(|(_, r)| !r.example.is_empty()) { ids.push(i as i64); co.extend(hashed(&content(&r.example)).into_iter().map(|d| (i as i64, d, 1.0))); }
        let memory = SparseIndex::new(ids, co, SparseLimits::default()).ok();
        Ok(Recognizer { rows, dfa, vocab, memory })
    }
    pub fn row(&self, i: usize) -> &Row { &self.rows[i] }
    pub fn rows(&self) -> &[Row] { &self.rows }
    pub fn states(&self) -> usize { self.dfa.memory_usage() }

    pub fn recognize(&self, form: &str) -> Outcome {
        let mut set = PatternSet::new(self.dfa.pattern_len());
        if self.dfa.try_which_overlapping_matches(&Input::new(form).anchored(Anchored::Yes), &mut set).is_err() { return Outcome::None; }
        let hits: Vec<usize> = set.iter().map(|p| p.as_usize()).collect();
        let Some(top) = hits.iter().map(|&i| self.rows[i].weight).max() else { return Outcome::None };
        let best: Vec<usize> = hits.into_iter().filter(|&i| self.rows[i].weight == top).collect();
        let names: Vec<String> = best.iter().map(|&i| self.rows[i].intent.clone()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        if names.len() == 1 { Outcome::Unique(names[0].clone(), best[0], top) } else { Outcome::Ambiguous(names) }
    }

    /// Free-text slot of a prefix row: the words after the longest matching prefix.
    pub fn text_slot(&self, row: usize, form: &str) -> Option<String> {
        let r = &self.rows[row];
        let p = r.pattern.split('|').filter(|p| form.starts_with(&format!("{p} "))).max_by_key(|p| p.len())?;
        Some(form[p.len() + 1..].to_string())
    }

    /// Lightweight reading for an utterance no grammar accepts: the intent whose example shares the most content words
    /// (at least half of the example's content words occur) and the same number of slots. A proposal for the user only, never an execution.
    pub fn suggest(&self, form: &str) -> Option<&Row> {
        let (w, n) = (content(form), form.matches('#').count());
        if w.is_empty() { return None; }
        // gate first: only rows with the same number of slots are eligible (no excluded row is scored)
        let allowed: BTreeSet<i64> = self.rows.iter().enumerate().filter(|(_, r)| !r.example.is_empty() && crate::formal::number_spans(&r.example).len() == n).map(|(i, _)| i as i64).collect();
        let q = SparseVector::new(hashed(&w).into_iter().map(|d| (d, 1.0)).collect(), usize::MAX).ok()?;
        let hits = self.memory.as_ref()?.search_filtered(&q, allowed.len().max(1), Some(&allowed), usize::MAX).ok()?.hits;
        // exact score on the candidates: shared words / example words >= 1/2, compared in integers
        hits.iter().map(|h| { let r = &self.rows[h.id as usize]; let e = content(&r.example); (e.intersection(&w).count(), e.len().max(1), h.id, r) })
            .filter(|&(k, m, _, _)| 2 * k >= m).max_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)).then(b.2.cmp(&a.2))).map(|x| x.3)
    }
}

/// Checks the slot contract; Err names the violated clause.
pub fn validate(contract: &str, nums: &[String]) -> Result<Vec<Q>, String> {
    let q: Vec<Q> = nums.iter().map(|n| crate::calc::evaluate(n).ok_or(format!("slot {n} is not a number"))).collect::<Result<_, _>>()?;
    let idx = |s: &str| -> Result<Vec<usize>, String> {
        if s == "*" { return Ok((0..q.len()).collect()); }
        let i: usize = s.trim_start_matches('$').parse().map_err(|_| format!("bad slot {s}"))?;
        if i < q.len() { Ok(vec![i]) } else { Err(format!("slot {s} missing")) }
    };
    for c in contract.split(';').map(str::trim).filter(|c| !c.is_empty()) {
        let a: Vec<&str> = c.split_whitespace().collect();
        let ok = match a.as_slice() {
            ["args", lo, hi] => { let (lo, hi): (usize, usize) = (lo.parse().unwrap_or(0), if *hi == "*" { usize::MAX } else { hi.parse().unwrap_or(0) }); (lo..=hi).contains(&q.len()) }
            ["int", s] => idx(s)?.iter().all(|&i| q[i].den == 1),
            ["nonzero", s] => idx(s)?.iter().all(|&i| q[i].num != 0),
            ["le", x, y] => { let (i, j) = (idx(x)?[0], idx(y)?[0]); q[i].num * q[j].den <= q[j].num * q[i].den }
            ["span", x, y, n] => { let (i, j) = (idx(x)?[0], idx(y)?[0]); let n: i128 = n.parse().unwrap_or(0);
                q[i].den == 1 && q[j].den == 1 && (q[j].num - q[i].num).abs() <= n }
            ["max", s, n] => { let n: i128 = n.parse().unwrap_or(0); idx(s)?.iter().all(|&i| q[i].num.abs() <= n * q[i].den) }
            _ => return Err(format!("unknown contract clause {c}")),
        };
        if !ok { return Err(format!("contract violated: {c}")); }
    }
    Ok(q)
}

/// The program of a `program:` intent for these slot values.
pub fn program(exec: &str, nums: &[String]) -> Option<String> {
    let mut t = exec.strip_prefix("program:")?.to_string();
    t = t.replace("$*", &nums.join(", ")).replace("$+", &nums.join(" + ")).replace("$n", &nums.len().to_string());
    for (i, n) in nums.iter().enumerate().rev() { t = t.replace(&format!("${i}"), n); }
    (!t.contains('$')).then_some(t)
}

/// Built-in intents (seeded into `croc_intent` once; the table is the source of truth afterwards).
pub fn seed() -> Vec<Row> {
    let r = |intent: &str, kind: &str, pattern: &str, exec: &str, contract: &str, weight: i64, example: &str| Row {
        intent: intent.into(), kind: kind.into(), pattern: pattern.into(), exec: exec.into(), contract: contract.into(), weight, example: example.into() };
    let primes = "program:answer = primes($0, $1)";
    let pc = "args 2 2; int *; le $0 $1; span $0 $1 10000000";
    let list = "( (und|and) | )#";
    vec![
        r("count_primes", "grammar", "(wie viele|anzahl|anzahl von|zahl) primzahl(en)?( gibt| liegen| existieren)? (zwischen|von) # (und|bis) #( gibt| liegen| existieren)?", primes, pc, 3, "Wie viele Primzahlen gibt es zwischen 10 und 30?"),
        r("count_primes", "grammar", "(anzahl )?primzahl(en)? (zwischen|von) # (und|bis) #", primes, pc, 3, ""),
        r("count_primes", "grammar", "(how many|number of|count) primes?( are there| lie| exist)? (between|from) # (and|to) #( are there| exist)?", primes, pc, 3, "How many primes are there between 10 and 30?"),
        r("gcd", "grammar", &format!("(ggt|größte gemeinsame teiler|größten gemeinsamen teiler|gcd|greatest common divisor)( von| of)? #{list}({list})*"), "program:answer = gcd($*)", "args 2 *; int *; max * 1000000000000", 3, "Größter gemeinsamer Teiler von 12 und 18"),
        r("lcm", "grammar", &format!("(kgv|kleinste gemeinsame vielfache|kleinsten gemeinsamen vielfachen|lcm|least common multiple)( von| of)? #{list}({list})*"), "program:answer = lcm($*)", "args 2 *; int *; max * 1000000000", 3, "Kleinstes gemeinsames Vielfaches von 4 und 6"),
        r("digitsum", "grammar", "(quersumme|digit sum|sum of digits|sum of the digits)( von| of)? #", "program:answer = digitsum($0)", "args 1 1; int $0; max $0 1000000000000000000", 3, "Quersumme von 4711"),
        r("median", "grammar", &format!("(median|zentralwert|mittlere wert)( von| of)? #{list}({list})*"), "program:answer = median($*)", "args 2 *", 3, "Median von 2, 3 und 10"),
        r("mean", "grammar", &format!("(durchschnitt|mittelwert|arithmetische mittel|average|mean)( von| of)? #{list}({list})*"), "program:answer = ($+) / $n", "args 2 *", 3, "Durchschnitt von 2, 3 und 10"),
        // "mittel" alone names both readings: an honest ambiguity, answered with a question
        r("mean", "grammar", &format!("mittel( von)? #{list}({list})*"), "program:answer = ($+) / $n", "args 2 *", 2, ""),
        r("median", "grammar", &format!("mittel( von)? #{list}({list})*"), "program:answer = median($*)", "args 2 *", 2, ""),
        r("add", "grammar", "# (plus|\\+) #|summe (von )?# (und|plus) #|sum of # and #", "program:answer = $0 + $1", "args 2 2", 3, "12 plus 30"),
        r("sub", "grammar", "# minus #|differenz (von|zwischen )?# (und|minus) #|difference (of|between) # and #", "program:answer = $0 - $1", "args 2 2", 3, "30 minus 12"),
        r("mul", "grammar", "# (mal|\\*|times|multipliziert mit|multiplied by) #|produkt (von )?# (und|mal) #|product of # and #", "program:answer = $0 * $1", "args 2 2", 3, "12 mal 30"),
        r("div", "grammar", "# (geteilt durch|durch|/|divided by) #|quotient (von )?# (und|durch) #", "program:answer = $0 / $1", "args 2 2; nonzero $1", 3, "30 geteilt durch 12"),
        r("percent_of", "grammar", "# (%|prozent|percent) (von|of) #", "program:answer = $0 / 100 * $1", "args 2 2", 3, "15 Prozent von 80"),
        r("next", "grammar", &format!("(welche zahl folgt|welche zahl kommt als nächstes|was folgt|was kommt als nächstes|wie geht folge weiter|nächste zahl|next number|what comes next|what is next number)( in| nach| auf| of| after)?( folge| reihe| sequence)? #{list}({list})+"), "program:answer = next($*)", "args 3 *; int *; max * 1000000000000", 3, "Welche Zahl folgt: 2, 4, 6, 8?"),
        r("next", "grammar", &format!("#{list}({list})+ (welche zahl folgt|was folgt|was kommt als nächstes|what comes next)"), "program:answer = next($*)", "args 3 *; int *; max * 1000000000000", 3, ""),
        r("next", "grammar", &format!("(wie geht|setze) (folge|reihe) #{list}({list})+ (weiter|fort)"), "program:answer = next($*)", "args 3 *; int *; max * 1000000000000", 3, "Wie geht die Folge 1, 1, 2, 3, 5, 8 weiter?"),
        r("percent_ratio", "grammar", "(wie viel|wieviel|wie viele) prozent (sind|ist|macht|machen) # (von|an) #|# von # in prozent|what percent(age)? (is|of) # (of|is) #", "program:answer = $0 / $1 * 100", "args 2 2; nonzero $1", 3, "Wie viel Prozent sind 15 von 60?"),
        r("knowledge", "prefix", "wer war|wer ist|wer waren|wer sind|was ist|was sind|was war|who was|who is|who were|what is|what are|what was", "fact", "", 1, ""),
        r("remember", "prefix", "merke dir|merke dir dass|merk dir|merk dir dass|notiere|notiere dass|remember|remember that|note that", "remember", "", 2, ""),
        r("recall", "prefix", "was weißt du über|was weißt du zu|was hast du über|what do you know about|what did i tell you about", "recall", "", 2, ""),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec() -> Recognizer { Recognizer::new(seed()).unwrap() }
    fn norm(r: &Recognizer, t: &str) -> Utterance {
        let mut syn = |w: &str| -> Vec<String> { match w { "ausrechnen" | "kalkuliere" => vec!["berechne".into()], "primzahlanzahl" => vec![], _ => vec![] } };
        normalize(t, &r.vocab, &mut syn)
    }
    fn name(r: &Recognizer, t: &str) -> Outcome { r.recognize(&norm(r, t).form) }

    #[test]
    fn unseen_paraphrases_reach_the_same_intent() {
        let r = rec();
        for t in ["Wie viele Primzahlen liegen zwischen 10 und 30?", "Kannst du mir bitte sagen, wie viele Primzahlen es von 100 bis 200 gibt",
                  "Bestimme die Anzahl der Primzahlen zwischen 1 und 50.", "how many primes are there between 3 and 9?", "Could you tell me the number of primes from 2 to 20"] {
            assert!(matches!(name(&r, t), Outcome::Unique(ref n, _, _) if n == "count_primes"), "{t}: {:?} / {}", name(&r, t), norm(&r, t).form);
        }
        assert!(matches!(name(&r, "Kalkuliere die Quersumme von 4711"), Outcome::Unique(ref n, _, _) if n == "digitsum"));
        assert!(matches!(name(&r, "Was ist der ggT von 12, 18 und 30?"), Outcome::Unique(ref n, _, _) if n == "gcd"));
        assert!(matches!(name(&r, "Wie viel sind 15 Prozent von 80?"), Outcome::Unique(ref n, _, _) if n == "percent_of"));
        assert!(matches!(name(&r, "Wie viel Prozent sind 15 von 60?"), Outcome::Unique(ref n, _, _) if n == "percent_ratio"));
        assert!(matches!(name(&r, "Rechne bitte 144 geteilt durch 12 aus"), Outcome::Unique(ref n, _, _) if n == "div"));
        assert!(matches!(name(&r, "Was ist 3 mal 4?"), Outcome::Unique(ref n, _, _) if n == "mul"));
        assert!(matches!(name(&r, "Sag mal, was ist 3 mal 4?"), Outcome::Unique(ref n, _, _) if n == "mul"));
        assert!(matches!(name(&r, "Wer war Ada Lovelace?"), Outcome::Unique(ref n, _, _) if n == "knowledge"));
    }

    #[test]
    fn ambiguity_and_negatives() {
        let r = rec();
        assert_eq!(name(&r, "Was ist das Mittel von 2, 3 und 10?"), Outcome::Ambiguous(vec!["mean".into(), "median".into()]));
        for t in ["Wie viele Primzahlen gibt es zwischen 10 und 30 und wie viele davon sind ungerade?", "Was ist 3 plus 4 mal 2?",
                  "Erzähl mir einen Witz", "Ein Zug fährt 120 km in 2 Stunden. Wie schnell ist er?", "Was ist 7?"] {
            assert_eq!(name(&r, t), Outcome::None, "{t}: {}", norm(&r, t).form);
        }
    }

    #[test]
    fn contracts_gate_execution() {
        assert!(validate("args 2 2; int *; le $0 $1; span $0 $1 10000000", &["10".into(), "30".into()]).is_ok());
        assert!(validate("args 2 2; int *; le $0 $1; span $0 $1 10000000", &["30".into(), "10".into()]).is_err());
        assert!(validate("args 2 2; int *", &["2.5".into(), "3".into()]).is_err());
        assert!(validate("args 2 2; nonzero $1", &["4".into(), "0".into()]).is_err());
        assert_eq!(program("program:answer = ($+) / $n", &["2".into(), "4".into()]).as_deref(), Some("answer = (2 + 4) / 2"));
        let r = rec();
        let u = norm(&r, "Wer war Ada Lovelace?");
        let Outcome::Unique(_, i, _) = r.recognize(&u.form) else { panic!() };
        assert_eq!(r.text_slot(i, &u.form).as_deref(), Some("ada lovelace"));
        assert_eq!(r.suggest(&norm(&r, "Primzahlen zwischen 5 und 9 auflisten").form).map(|x| x.intent.as_str()), Some("count_primes"));
    }
}
