//! Shared language-aware preprocessing for de and en (one pipeline for retrieval, context compilation and model input).
//!
//! Data (MIT, `data/spacy/LICENSE`): stop words and tokenizer-exception abbreviations from spaCy 727aea11
//! (`spacy/lang/{de,en}/`), lemma lookup tables from spacy-lookups-data 180c5da7 (`{de,en}_lemma_lookup.json`, entries whose
//! lemma only differs in case dropped). Number words come from the NeMo tables of `numread`, negations from `context`.
//!
//! Two outputs are kept apart:
//! - `terms`: the retrieval form (lemmas, stop words removed). It is lossy by design ("Den Hund beißt der Mann" and
//!   "Der Hund beißt den Mann" give the same terms) and only ever selects candidates; it is never sent to a model and
//!   never used as a cache key.
//! - `model_input`: the model form. Only removals that cannot change meaning (filler interjections, whitespace) are made;
//!   if any protected token (number, negation, logical operator, identifier, entity) differs, the original is returned.
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class { Num, Neg, Op, Ident, Entity, Stop, Content, Punct }
impl Class {
    pub fn name(self) -> &'static str {
        match self { Class::Num => "NUM", Class::Neg => "NEG", Class::Op => "OP", Class::Ident => "IDENT", Class::Entity => "ENTITY",
                     Class::Stop => "STOP", Class::Content => "CONTENT", Class::Punct => "PUNCT" }
    }
    /// Tokens whose loss or change can change the meaning of a request.
    pub fn protected(self) -> bool { matches!(self, Class::Num | Class::Neg | Class::Op | Class::Ident | Class::Entity) }
}

#[derive(Clone, Debug)]
pub struct Token { pub start: usize, pub end: usize, pub text: String, pub class: Class, pub lemma: String }

#[derive(Clone, Debug)]
pub struct Analysis { pub lang: String, pub tokens: Vec<Token>, pub sentences: Vec<(usize, usize)> }

/// Consumers that apply the linguistic forms, from `CROC_LING` (comma list of `retrieval`, `context`, `web`, `model`;
/// `off` for none). Default `model`: only the guarded model input (fillers). Memory search, context compiler and web
/// query keep the baseline keywords: lemma retrieval showed no measured gain over the baseline (6 phrasings, same
/// results) and the linguistic web query a regression (Q17); both stay available by opt-in.
pub fn enabled(consumer: &str) -> bool { flags().iter().any(|f| f == consumer) }
pub fn flags() -> &'static [String] {
    static F: OnceLock<Vec<String>> = OnceLock::new();
    F.get_or_init(|| std::env::var("CROC_LING").unwrap_or_else(|_| "model".into()).split(',').map(|f| f.trim().to_string()).filter(|f| !f.is_empty() && f != "off").collect())
}

/// Logical operators and quantifiers: kept in the model form, never treated as stop words.
const OPS: [&str; 44] = ["und", "oder", "wenn", "falls", "sofern", "dann", "aber", "sondern", "entweder", "weder", "nur", "alle", "jede", "jeder",
    "jedes", "mindestens", "höchstens", "mehr", "weniger", "als", "genau", "außer", "and", "or", "if", "unless", "then", "but", "either",
    "neither", "only", "all", "every", "each", "some", "any", "least", "most", "more", "less", "than", "exactly", "except", "both"];
/// Number words that are also the indefinite article: read as article here; `numread` reads the original text.
const ARTICLE_ONE: [&str; 4] = ["ein", "eine", "a", "an"];
/// Filler interjections; "um" only in English (German "um 3 Uhr" is a preposition).
const FILLERS: [&str; 10] = ["äh", "ähm", "öhm", "ehm", "hm", "hmm", "uh", "uhm", "umm", "erm"];

struct Tabs { stop: [HashSet<&'static str>; 2], lemma: [HashMap<&'static str, &'static str>; 2], abbrev: HashSet<&'static str> }

fn tabs() -> &'static Tabs {
    static T: OnceLock<Tabs> = OnceLock::new();
    T.get_or_init(|| {
        let set = |s: &'static str| s.lines().filter(|l| !l.is_empty()).collect::<HashSet<_>>();
        let map = |s: &'static str| s.lines().filter_map(|l| l.split_once('\t')).collect::<HashMap<_, _>>();
        let mut abbrev = set(include_str!("../data/spacy/de-abbrev.txt"));
        abbrev.extend(set(include_str!("../data/spacy/en-abbrev.txt")));
        Tabs { stop: [set(include_str!("../data/spacy/de-stop.txt")), set(include_str!("../data/spacy/en-stop.txt"))],
               lemma: [map(include_str!("../data/spacy/de-lemma.tsv")), map(include_str!("../data/spacy/en-lemma.tsv"))], abbrev }
    })
}

/// Table indices for a language: de, en, or both for any other or undetermined language.
fn langs(lang: &str) -> &'static [usize] { match lang { "de" => &[0], "en" => &[1], _ => &[0, 1] } }

/// Lemma of a word by table lookup (exact, capitalised, lower case), lower-cased; the word itself if unknown.
pub fn lemma(lang: &str, w: &str) -> String {
    let t = tabs();
    let cap: String = w.chars().take(1).flat_map(char::to_uppercase).chain(w.chars().skip(1)).collect();
    let low = w.to_lowercase();
    langs(lang).iter().find_map(|&i| [w, cap.as_str(), low.as_str()].iter().find_map(|k| t.lemma[i].get(k))).map(|l| l.to_lowercase()).unwrap_or(low)
}

fn split(text: &str) -> Vec<(usize, usize)> {
    let c: Vec<(usize, char)> = text.char_indices().collect();
    let end = |k: usize| c.get(k).map(|x| x.0).unwrap_or(text.len());
    let (mut out, mut k) = (Vec::new(), 0);
    while k < c.len() {
        let x = c[k].1;
        if x.is_whitespace() { k += 1; continue; }
        if !x.is_alphanumeric() { out.push((c[k].0, end(k + 1))); k += 1; continue; }
        let s = k;
        while k < c.len() && (c[k].1.is_alphanumeric() || (".,-'’".contains(c[k].1) && c.get(k + 1).is_some_and(|n| n.1.is_alphanumeric()))) { k += 1; }
        // an abbreviation keeps its final dot ("z.B.", "Nr.", "Dr."), so it never ends a sentence
        if c.get(k).is_some_and(|n| n.1 == '.') && tabs().abbrev.contains(&text[c[s].0..end(k + 1)]) { k += 1; }
        out.push((c[s].0, end(k)));
    }
    out
}

/// Tokens with byte spans, classes and lemmas, plus sentence spans. The text is analysed as given (spans index into it).
pub fn analyze(text: &str) -> Analysis {
    let lang = crate::input::detect(text).0;
    let t = tabs();
    let mut tokens: Vec<Token> = split(text).into_iter().map(|(s, e)| {
        let w = &text[s..e];
        let low = w.to_lowercase();
        let class = if !w.chars().next().unwrap().is_alphanumeric() {
            if "+-*/=<>^%()×÷≤≥≠·".contains(w) { Class::Op } else { Class::Punct }
        } else if w.chars().any(|c| c.is_ascii_digit()) {
            if w.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') { Class::Num } else { Class::Ident }
        } else if crate::context::NEG.contains(&low.as_str()) || low.ends_with("n't") { Class::Neg }
        else if OPS.contains(&low.as_str()) { Class::Op }
        else if crate::numread::is_number_word(&low) && !ARTICLE_ONE.contains(&low.as_str()) { Class::Num }
        else if w.chars().skip(1).any(char::is_uppercase) && !t.abbrev.contains(w) { Class::Ident }
        else if FILLERS.contains(&low.as_str()) || langs(&lang).iter().any(|&i| t.stop[i].contains(low.as_str())) { Class::Stop }
        else { Class::Content };
        let lemma = if matches!(class, Class::Content | Class::Stop) { lemma(&lang, w) } else { low };
        Token { start: s, end: e, text: w.to_string(), class, lemma }
    }).collect();
    // sentences end at . ! ? before an upper-case letter, a digit, a quote or the end of the text
    let mut sentences = Vec::new();
    let mut s0 = 0;
    for i in 0..tokens.len() {
        let next = tokens.get(i + 1).and_then(|n| n.text.chars().next());
        if ["." , "!", "?"].contains(&tokens[i].text.as_str()) && next.is_none_or(|c| c.is_uppercase() || c.is_ascii_digit() || "\"„“'«".contains(c)) {
            sentences.push((tokens[s0].start, tokens[i].end)); s0 = i + 1;
        }
    }
    if s0 < tokens.len() { sentences.push((tokens[s0].start, tokens.last().unwrap().end)); }
    // en: a capitalised word inside a sentence is a name; de capitalises every noun, so names are not told apart there
    if lang == "en" {
        let starts: HashSet<usize> = sentences.iter().map(|s| s.0).collect();
        for k in &mut tokens { if k.class == Class::Content && !starts.contains(&k.start) && k.text.starts_with(char::is_uppercase) { k.class = Class::Entity; k.lemma = k.text.to_lowercase(); } }
    }
    Analysis { lang, tokens, sentences }
}

/// Retrieval form: lemmas of content words, entities, identifiers, numbers and negations; stop words, operators and
/// punctuation removed; content lemmas shorter than three characters dropped.
pub fn terms(text: &str) -> HashSet<String> { kept(text).map(|k| k.lemma).collect() }

fn kept(text: &str) -> impl Iterator<Item = Token> {
    analyze(text).tokens.into_iter().filter(|k| match k.class {
        Class::Num | Class::Neg | Class::Ident | Class::Entity => true,
        Class::Content => k.lemma.chars().count() > 2,
        _ => false,
    })
}

/// The same words as `terms`, as lower-case surface forms in text order without repeats: the query for an external
/// search engine (which applies its own analysis) and for verbatim excerpts. Deterministic, unlike a set's order.
pub fn query_words(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    kept(text).map(|k| k.text.to_lowercase()).filter(|w| seen.insert(w.clone())).collect()
}

/// Model form: NFC, filler interjections (with a following comma) removed, horizontal whitespace collapsed. Returns the
/// original text unchanged when nothing was removed or when the protected tokens of both texts differ.
pub fn model_input(text: &str) -> (String, Vec<String>) {
    let nfc: String = text.nfc().collect();
    let a = analyze(&nfc);
    let mut drop = vec![false; a.tokens.len()];
    let mut removed = Vec::new();
    for i in 0..a.tokens.len() {
        let w = a.tokens[i].text.to_lowercase();
        if (FILLERS.contains(&w.as_str()) || (a.lang == "en" && w == "um")) && !a.tokens[i].class.protected() {
            drop[i] = true; removed.push(a.tokens[i].text.clone());
            if a.tokens.get(i + 1).is_some_and(|n| n.text == ",") { drop[i + 1] = true; }
        }
    }
    if removed.is_empty() { return (text.to_string(), removed); }
    let mut out = String::new();
    let mut at = 0;
    for (k, d) in a.tokens.iter().zip(&drop) { if *d { out.push_str(&nfc[at..k.start]); at = k.end; } }
    out.push_str(&nfc[at..]);
    let out = out.lines().map(|l| l.split([' ', '\t']).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n")
        .replace(" ,", ",").replace(" ?", "?").replace(" .", ".").replace(" !", "!");
    let protected = |s: &str| analyze(s).tokens.into_iter().filter(|k| k.class.protected()).map(|k| k.text).collect::<Vec<_>>();
    if protected(&out) != protected(&nfc) { return (text.to_string(), vec![]); }
    let out = out.trim_start_matches([',', ' ']).to_string();
    (out, removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cls(s: &str) -> Vec<(String, &'static str)> { analyze(s).tokens.into_iter().map(|k| (k.text, k.class.name())).collect() }

    #[test]
    fn retrieval_form_is_lossy_and_the_model_form_keeps_case_negation_and_relations() {
        // articles carry the grammatical case: same terms, so the terms only select candidates and never reach a model
        assert_eq!(terms("Den Hund beißt der Mann."), terms("Der Hund beißt den Mann."));
        assert_eq!(model_input("Den Hund beißt der Mann.").0, "Den Hund beißt der Mann.");
        // negations, numbers and quantifiers survive both forms
        let t = terms("Ist 9 keine Primzahl?");
        assert!(t.contains("9") && t.contains("keine") && t.contains("primzahl"), "{t:?}");
        assert!(terms("not all primes are odd").contains("not"));
        for s in ["nicht ohne Grund", "mindestens 3 und höchstens 5", "von Berlin nach Hamburg", "Ist 9 keine Primzahl?"] { assert_eq!(model_input(s).0, s); }
        // "a third of 9": the article reading is used for retrieval only; numread reads the original (Drittel → 3)
        assert!(cls("Was ist ein Drittel von 9?").iter().any(|(w, c)| w == "9" && *c == "NUM"));
        assert!(cls("drei Äpfel").iter().any(|(w, c)| w == "drei" && *c == "NUM"));
    }

    #[test]
    fn lemmas_sentences_and_protected_classes() {
        assert!(terms("Wie viele Kilometern sind die Flüsse lang?").contains("kilometer"));
        assert_eq!(lemma("de", "Hunde"), "hund");
        assert_eq!(lemma("en", "mice"), "mouse");
        assert_eq!(query_words("Which planet is closest to the Sun? The planet."), ["planet", "closest", "sun"]);
        let a = analyze("Das ist z.B. ein Test. Dr. Meier kommt um 3 Uhr! Fertig");
        assert_eq!(a.sentences.len(), 3, "{:?}", a.sentences);
        let c = cls("x = 1/3 * 9 und RustedDuck v0.4 nicht");
        assert!(c.contains(&("=".into(), "OP")) && c.contains(&("*".into(), "OP")) && c.contains(&("und".into(), "OP")));
        assert!(c.contains(&("RustedDuck".into(), "IDENT")) && c.contains(&("v0.4".into(), "IDENT")) && c.contains(&("nicht".into(), "NEG")));
        assert!(cls("Yesterday we met Alice in Paris and talked about the weather.").contains(&("Paris".into(), "ENTITY")));
    }

    #[test]
    fn default_consumers() { if std::env::var("CROC_LING").is_err() { assert!(enabled("model") && !enabled("retrieval") && !enabled("web") && !enabled("context")); } }

    #[test]
    fn model_form_removes_only_fillers() {
        assert_eq!(model_input("Ähm, wie lang ist   äh der Rhein?"), ("wie lang ist der Rhein?".into(), vec!["Ähm".into(), "äh".into()]));
        assert_eq!(model_input("Um 3 Uhr, um es kurz zu sagen").1.len(), 0); // German "um" is a preposition
        assert_eq!(model_input("Um, how long is the Rhine river in kilometres?").0, "how long is the Rhine river in kilometres?");
        assert_eq!(model_input("Wie lang ist der Rhein?").1.len(), 0);
        assert!(!terms("Ähm, ist 9 keine Primzahl?").contains("ähm"));
    }

    /// Footprint and overhead: `CROC_LING_TEXTS=file cargo test --release --lib ling::tests::footprint -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn footprint() {
        let rss = || std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|l| l.starts_with("VmRSS")).unwrap().split_whitespace().nth(1).unwrap().parse::<u64>().unwrap();
        let texts: Vec<String> = std::fs::read_to_string(std::env::var("CROC_LING_TEXTS").unwrap()).unwrap().lines().map(|l| l.split('\t').next().unwrap().to_string()).collect();
        crate::input::detect("warm up the language detector");
        let (r0, t0) = (rss(), std::time::Instant::now());
        let n = tabs().lemma[0].len() + tabs().lemma[1].len();
        let (init, r1) = (t0.elapsed(), rss());
        let t1 = std::time::Instant::now();
        let changed = texts.iter().filter(|t| model_input(t).0 != **t).count();
        let terms_n: usize = texts.iter().map(|t| terms(t).len()).sum();
        let per = t1.elapsed() / texts.len() as u32;
        println!("tables: {n} lemma entries, init {init:?}, RSS +{} kB; {} texts: model_input+terms {per:?} per text, model input changed {changed}, terms {terms_n}", r1 - r0, texts.len());
    }
}
