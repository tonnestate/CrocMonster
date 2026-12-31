//! Typed reading of quantity language in front of the exact calculator (owner order "Unified Semantic Input Processing",
//! 2026-12-30, §5/§6; replaces the hand table `fraction_words`, which the owner rejected as a phrase list).
//!
//! Nothing here is a list of questions or phrases. The knowledge comes from reused data:
//! - number and fraction words: NeMo text processing tables (`data/nemo/`, Apache-2.0, NVIDIA/NeMo-text-processing
//!   f884147c): German cardinals and `fractions.tsv` (fraction word → cardinal word of its denominator), English cardinals
//!   and ordinals (an English fraction noun is the ordinal of its denominator: "third" → "three");
//! - operators and the meaning of "von/of": the stored operator semantics of `croc_intent` (`intent::seed`, the table is
//!   the source of truth). Each binary row `# (w1|w2..) #` with program `$0 OP $1` gives operator words. The proportion row
//!   `# (%|prozent|percent) (von|of) #` with program `$0 / 100 * $1` gives the proportion words (denominator 100) and the
//!   connectors. A fraction word is the same construction with denominator d (`n/d` of x = `n/d * x`);
//! - words outside these tables can be linked by a synonym source (OpenThesaurus via `croc_lexicon`), e.g. the synset
//!   "halbe Menge;Hälfte" links "Hälfte" to the fraction word "halb".
//!
//! The reading is typed and compositional: numbers, proportions (`[n] FRACTION of X`), binary operators and parentheses.
//! Every parse is enumerated and evaluated exactly. One value means EXACT, several values mean AMBIGUOUS (no silent
//! choice, e.g. the scope of "von" in "ein Drittel von 9 plus 3"). An unknown word gives UNSUPPORTED. A proportion
//! without an argument gives INVALID.
use crate::calc::{evaluate, Q};
use crate::intent::Row;
use std::collections::{HashMap, HashSet};

const NEMO: [(&str, &str); 13] = [
    ("de-digit", include_str!("../data/nemo/de-digit.tsv")), ("de-ones", include_str!("../data/nemo/de-ones.tsv")),
    ("de-teen", include_str!("../data/nemo/de-teen.tsv")), ("de-ties", include_str!("../data/nemo/de-ties.tsv")),
    ("de-zero", include_str!("../data/nemo/de-zero.tsv")), ("de-fractions", include_str!("../data/nemo/de-fractions.tsv")),
    ("en-digit", include_str!("../data/nemo/en-digit.tsv")), ("en-teen", include_str!("../data/nemo/en-teen.tsv")),
    ("en-ty", include_str!("../data/nemo/en-ty.tsv")), ("en-zero", include_str!("../data/nemo/en-zero.tsv")),
    ("en-ordinal_digit", include_str!("../data/nemo/en-ordinal_digit.tsv")), ("en-ordinal_teen", include_str!("../data/nemo/en-ordinal_teen.tsv")),
    ("en-fraction", include_str!("../data/nemo/en-fraction.tsv")),
];
/// Inflection endings tried when a word is not in a table (German case/number endings, English plural).
/// Number and fraction words of the NeMo tables (first column), lower case.
pub fn is_number_word(w: &str) -> bool {
    static S: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
    S.get_or_init(|| NEMO.iter().flat_map(|(_, t)| t.lines().filter_map(|l| l.split('\t').next()).filter(|w| w.chars().all(char::is_alphabetic) && !w.is_empty()).map(str::to_lowercase)).collect()).contains(w)
}
const ENDINGS: [&str; 7] = ["s", "n", "en", "es", "em", "er", "e"];

#[derive(Debug, Clone, PartialEq)]
pub enum Reading {
    /// one value: the formal expression for the exact calculator
    Exact(String),
    /// several readings with different values
    Ambiguous(Vec<(String, Q)>),
    /// not a quantity request this reader understands
    Unsupported,
    /// a recognized quantity construction that is malformed
    Invalid(String),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok { Num(String), Part(i64), Of, Op(char), L, R, Word(String) }

pub struct Lex {
    card: HashMap<String, i64>,
    den: HashMap<String, i64>,
    of: HashSet<String>,
    /// operator phrases (words), longest first
    ops: Vec<(Vec<String>, char)>,
    /// vulgar fraction characters (¼ → 1 part of 4)
    symbols: HashMap<char, (String, i64)>,
}

fn table(name: &str) -> Vec<(String, String)> {
    NEMO.iter().find(|t| t.0 == name).map(|t| t.1.lines().filter_map(|l| { let mut c = l.split('\t'); Some((c.next()?.trim().to_lowercase(), c.next()?.trim().to_string())) }).collect()).unwrap_or_default()
}
/// The first top-level alternative of a pattern ("# (plus|\+) #|summe .." → "# (plus|\+) #").
fn first_alt(p: &str) -> &str {
    let mut d = 0;
    for (i, c) in p.char_indices() { match c { '(' => d += 1, ')' => d -= 1, '|' if d == 0 => return &p[..i], _ => {} } }
    p
}
/// The groups of a pattern of the form `# (a|b) (c|d) #`.
fn groups(p: &str) -> Option<Vec<Vec<String>>> {
    let inner = p.strip_prefix("# ")?.strip_suffix(" #")?;
    let mut out = vec![];
    for g in inner.split(") (") {
        let g = g.trim_start_matches('(').trim_end_matches(')');
        out.push(g.split('|').map(|w| w.replace('\\', "")).collect());
    }
    Some(out)
}

impl Lex {
    pub fn new(rows: &[Row]) -> Lex {
        let mut card: HashMap<String, i64> = HashMap::new();
        for t in ["de-digit", "de-ones", "de-teen", "de-zero", "en-digit", "en-teen", "en-zero"] { for (w, v) in table(t) { if let Ok(v) = v.parse() { card.insert(w, v); } } }
        // tens: the tables give the tens digit ("zwanzig" → 2)
        for t in ["de-ties", "en-ty"] { for (w, v) in table(t) { if let Ok(v) = v.parse::<i64>() { card.insert(w, v * 10); } } }
        let mut den = HashMap::new();
        for (w, c) in table("de-fractions") { if let Some(&v) = card.get(&c.to_lowercase()) { den.insert(w, v); } }
        for t in ["en-ordinal_digit", "en-ordinal_teen"] { for (w, c) in table(t) { if let Some(&v) = card.get(&c.to_lowercase()) { den.insert(w, v); } } }
        let symbols = table("en-fraction").into_iter().filter_map(|(s, f)| { let (n, d) = f.split_once('/')?; Some((s.chars().next()?, (n.to_string(), d.parse().ok()?))) }).collect();
        let (mut of, mut ops) = (HashSet::new(), vec![]);
        for r in rows.iter().filter(|r| r.kind == "grammar") {
            let Some(g) = groups(first_alt(&r.pattern)) else { continue };
            let prog = r.exec.strip_prefix("program:answer = ").unwrap_or("");
            match (g.len(), prog.split_whitespace().collect::<Vec<_>>().as_slice()) {
                (1, ["$0", op, "$1"]) if op.len() == 1 => for w in &g[0] { ops.push((w.split_whitespace().map(str::to_string).collect::<Vec<_>>(), op.chars().next().unwrap())) },
                (2, ["$0", "/", d, "*", "$1"]) => if let Ok(d) = d.parse::<i64>() {
                    for w in &g[0] { if w.chars().all(char::is_alphabetic) { den.insert(w.clone(), d); } else { ops.push((vec![w.clone()], '%')); } }
                    of.extend(g[1].iter().cloned());
                },
                _ => {}
            }
        }
        ops.sort_by_key(|o| std::cmp::Reverse(o.0.len()));
        Lex { card, den, of, ops, symbols }
    }
    fn word(&self, w: &str, syn: &mut dyn FnMut(&str) -> Vec<String>) -> Tok {
        if self.of.contains(w) { return Tok::Of; }
        let look = |x: &str| self.card.get(x).map(|v| Tok::Num(v.to_string())).or_else(|| self.den.get(x).map(|&d| Tok::Part(d)));
        if let Some(t) = look(w) { return t; }
        for e in ENDINGS { if let Some(t) = w.strip_suffix(e).and_then(look) { return t; } }
        if let Some(t) = look(&crate::ling::lemma("de", w)).or_else(|| look(&crate::ling::lemma("en", w))) { return t; }
        // a German cardinal compound "dreiundzwanzig": ones + "und" + tens
        if let Some((a, b)) = w.split_once("und") { if let (Some(a), Some(b)) = (self.card.get(a), self.card.get(b)) { if *a < 10 && b % 10 == 0 && *b >= 20 { return Tok::Num((a + b).to_string()); } } }
        // synonym source: a synonym phrase whose first word is a fraction word ("halbe Menge" → "halb")
        for s in syn(w) {
            let head = s.split_whitespace().next().unwrap_or("").to_lowercase();
            if let Some(t) = std::iter::once(head.as_str()).chain(ENDINGS.iter().filter_map(|e| head.strip_suffix(e))).find_map(|h| self.den.get(h)) { return Tok::Part(*t); }
        }
        Tok::Word(w.to_string())
    }
    fn tokens(&self, text: &str, syn: &mut dyn FnMut(&str) -> Vec<String>) -> Vec<Tok> {
        let c: Vec<char> = text.to_lowercase().chars().collect();
        let (mut raw, mut i) = (Vec::<String>::new(), 0);
        while i < c.len() {
            let x = c[i];
            if let Some((n, d)) = self.symbols.get(&x) { raw.push(format!("\u{1}{n}/{d}")); i += 1; continue; }
            if x.is_ascii_digit() { let s = i; while i < c.len() && (c[i].is_ascii_digit() || ((c[i] == ',' || c[i] == '.') && c.get(i + 1).is_some_and(|d| d.is_ascii_digit()))) { i += 1; } raw.push(c[s..i].iter().collect::<String>().replace(',', ".")); continue; }
            if x.is_alphabetic() { let s = i; while i < c.len() && c[i].is_alphabetic() { i += 1; } raw.push(c[s..i].iter().collect()); continue; }
            if "+-*/^()%".contains(x) { raw.push(x.to_string()); }
            i += 1;
        }
        let mut out = vec![];
        let mut k = 0;
        'next: while k < raw.len() {
            let w = &raw[k];
            if let Some((n, d)) = w.strip_prefix('\u{1}').and_then(|f| f.split_once('/')) { out.push(Tok::Num(n.into())); out.push(Tok::Part(d.parse().unwrap_or(1))); k += 1; continue; }
            if w.chars().next().is_some_and(|x| x.is_ascii_digit()) { out.push(Tok::Num(w.clone())); k += 1; continue; }
            for (p, op) in &self.ops { if raw.len() >= k + p.len() && raw[k..k + p.len()] == p[..] { out.push(if *op == '%' { Tok::Part(100) } else { Tok::Op(*op) }); k += p.len(); continue 'next; } }
            out.push(match w.as_str() { "(" => Tok::L, ")" => Tok::R, "+" | "-" | "*" | "/" | "^" => Tok::Op(w.chars().next().unwrap()), _ => self.word(w, syn) });
            k += 1;
        }
        // fraction notation "1/3 von 9": a digit fraction directly before a connector is a part (UD NumType=Frac)
        let mut k = 0;
        while k + 3 < out.len() {
            if let (Tok::Num(n), Tok::Op('/'), Tok::Num(d), Tok::Of) = (&out[k], &out[k + 1], &out[k + 2], &out[k + 3]) {
                if let Ok(d) = d.parse::<i64>() { let n = n.clone(); out.splice(k..k + 3, [Tok::Num(n), Tok::Part(d)]); }
            }
            k += 1;
        }
        // a determiner directly before a leading fraction word stands for one part ("die Hälfte", "a third")
        if matches!(out.as_slice(), [Tok::Word(_), Tok::Part(_), ..]) { out.remove(0); }
        out
    }
    /// The readings of a request text (question prefix already removed by the caller).
    pub fn read(&self, text: &str, syn: &mut dyn FnMut(&str) -> Vec<String>) -> Reading {
        let t = self.tokens(text, syn);
        if t.is_empty() || t.iter().any(|x| matches!(x, Tok::Word(_))) { return Reading::Unsupported; }
        let quantity = t.iter().any(|x| matches!(x, Tok::Part(_)));
        if !t.iter().any(|x| matches!(x, Tok::Num(_))) || !(quantity || t.iter().any(|x| matches!(x, Tok::Op(_)))) { return Reading::Unsupported; }
        let mut vals: Vec<(String, Q)> = vec![];
        for (e, n) in expr(&t, 0) { if n == t.len() { if let Some(v) = evaluate(&e) { if !vals.iter().any(|x| x.1 == v) { vals.push((e, v)); } } } }
        match vals.len() {
            0 if quantity => Reading::Invalid("Bruchteil ohne Bezugsgröße".into()),
            0 => Reading::Unsupported,
            1 => Reading::Exact(vals.remove(0).0),
            _ => Reading::Ambiguous(vals),
        }
    }
}

/// All parses of E := T (('+'|'-') T)* from position i: (expression, next position).
fn expr(t: &[Tok], i: usize) -> Vec<(String, usize)> {
    let mut out = vec![];
    for (a, j) in term(t, i) {
        out.push((a.clone(), j));
        if let Some(Tok::Op(o @ ('+' | '-'))) = t.get(j) { for (b, k) in expr(t, j + 1) { out.push((format!("{a} {o} {b}"), k)); } }
    }
    out
}
/// T := U (('*'|'/'|'^') U)*
fn term(t: &[Tok], i: usize) -> Vec<(String, usize)> {
    let mut out = vec![];
    for (a, j) in unit(t, i) {
        out.push((a.clone(), j));
        if let Some(Tok::Op(o @ ('*' | '/' | '^'))) = t.get(j) { for (b, k) in term(t, j + 1) { out.push((format!("{a} {o} {b}"), k)); } }
    }
    out
}
/// U := [Num] Part Of ARG | Num | '(' E ')'; ARG is a unit (narrow scope) or a whole expression (wide scope).
fn unit(t: &[Tok], i: usize) -> Vec<(String, usize)> {
    let mut out = vec![];
    let (n, p) = match (t.get(i), t.get(i + 1)) { (Some(Tok::Num(n)), Some(Tok::Part(d))) => (Some(n.clone()), Some((*d, i + 2))), (Some(Tok::Part(d)), _) => (None, Some((*d, i + 1))), _ => (None, None) };
    if let Some((d, j)) = p {
        if let Some(Tok::Of) = t.get(j) {
            let frac = format!("({}/{d})", n.unwrap_or_else(|| "1".into()));
            for (a, k) in unit(t, j + 1).into_iter().chain(expr(t, j + 1)) { out.push((format!("{frac} * ({a})"), k)); }
        }
        return out;
    }
    match t.get(i) {
        Some(Tok::Num(n)) => out.push((n.clone(), i + 1)),
        Some(Tok::L) => for (a, j) in expr(t, i + 1) { if let Some(Tok::R) = t.get(j) { out.push((format!("({a})"), j + 1)); } },
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lex() -> Lex { Lex::new(&crate::intent::seed()) }
    fn val(r: &Reading) -> Option<String> { if let Reading::Exact(e) = r { evaluate(e).map(|v| v.to_string()) } else { None } }
    #[test]
    fn fractions_compose_from_reused_data() {
        let l = lex();
        let mut none = |_: &str| Vec::new();
        for (t, v) in [("ein Drittel von 9", "3"), ("zwei Drittel von 12", "8"), ("ein Siebtel von 49", "7"), ("drei Viertel von 20", "15"),
            ("33 Prozent von 9", "297/100"), ("9 geteilt durch 3", "3"), ("9 durch 3", "3"), ("a third of 9", "3"), ("two thirds of 12", "8"),
            ("ein Drittel von (6 + 3)", "3"), ("ein Drittel von neun", "3"), ("ein Drittel von dreiundzwanzig", "23/3"), ("12 mal 3", "36"), ("¾ of 8", "6")] {
            assert_eq!(val(&l.read(t, &mut none)).as_deref(), Some(v), "{t}");
        }
        // nested composition through "von"
        assert_eq!(val(&l.read("ein Drittel von einem Drittel von 18", &mut none)).as_deref(), Some("2"));
        // the scope of "von" before "plus" is a real ambiguity: both readings with their values, no silent choice
        match l.read("ein Drittel von 9 plus 3", &mut none) { Reading::Ambiguous(v) => assert_eq!(v.iter().map(|x| x.1.to_string()).collect::<Vec<_>>(), ["6", "4"]), r => panic!("{r:?}") }
        for t in ["ein Drittel", "2024", "neun Äpfel", "ein Drittel von neun Äpfeln", "Ein Buch kostet 24 Euro und wird um ein Drittel billiger", "max(1,5)"] {
            assert!(matches!(l.read(t, &mut none), Reading::Unsupported | Reading::Invalid(_)), "{t}");
        }
        assert!(matches!(l.read("ein Drittel von", &mut none), Reading::Invalid(_)));
    }
    #[test]
    fn synonym_source_links_words_outside_the_tables() {
        // OpenThesaurus synset (ledger/lexicon/openthesaurus.txt): "halbe Menge;Hälfte"
        let mut ot = |w: &str| if w == "hälfte" { vec!["halbe Menge".to_string()] } else { vec![] };
        let l = lex();
        assert_eq!(val(&l.read("die Hälfte von 18", &mut ot)).as_deref(), Some("9"));
        assert_eq!(val(&l.read("die Hälfte von einem Drittel von 18", &mut ot)).as_deref(), Some("3"));
        // without the synonym source the word stays unread
        assert_eq!(l.read("die Hälfte von 18", &mut |_| vec![]), Reading::Unsupported);
    }
}
