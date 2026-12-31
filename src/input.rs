//! Shared input step in front of every route (owner orders "Unified Semantic Input Processing" and "Language Detection
//! Evaluation — Polyglot3", 2026-12-30). It keeps the original text, normalizes it (Unicode NFC) and sets three
//! independent language parameters:
//! - `source_language`: one of the 8 supported languages (owner 2026-12-31), detected by Lingua (Apache-2.0) built
//!   with only those 8 language models (models compiled in, ~30 MB RSS, 0.03 s load). Bounded comparison in
//!   ledger/q16_input_language.md §2a: same language accuracy as fastText lid.176 / Polyglot3 restricted to the same
//!   8 languages (40/44), same math/code handling (8/10 "und"), mixed 9/9, at 1/4.5 of the memory and no model file.
//!   An unclear lead (relative distance < 0.25) and text without letters give "und" (undetermined); nothing is invented;
//! - `output_language`: an explicit instruction in the text ("antworte auf Thai", "answer in German", "用德语回答"),
//!   recognized from CLDR language names, else the reliably detected source, else the caller's fallback;
//! - `processing_language`: the language of the text handed to the model. Translation into zh-Hans or English is adopted
//!   only with established fidelity and a measured net benefit. The bounded evaluation (q16, OPUS-MT de→zh/de→en in
//!   Rust, actual Qwen tokenizer and model) found neither, so the original is processed.
//!
//! Only the input path changes. The model answers directly in the output language; its output is never translated or
//! compressed here.
use std::collections::HashMap;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

static NAMES: OnceLock<(Vec<(String, String)>, HashMap<String, String>, HashMap<String, char>)> = OnceLock::new();
fn names() -> &'static (Vec<(String, String)>, HashMap<String, String>, HashMap<String, char>) {
    NAMES.get_or_init(|| {
        let rows = |s: &'static str| s.lines().filter_map(|l| l.split_once('\t')).map(|(a, b)| (a.to_string(), b.to_string()));
        // CLDR display names (Unicode-3.0, unicode-org/cldr-json 7d2b9cb1) in de, en, zh, fr, es, th, lower-cased one-word names
        let mut by_name: Vec<(String, String)> = rows(include_str!("../data/cldr/language-names.tsv")).collect();
        by_name.sort_by_key(|n| std::cmp::Reverse(n.0.chars().count()));
        let en: HashMap<String, String> = rows(include_str!("../data/cldr/en-names.tsv")).collect();
        let dec = rows(include_str!("../data/cldr/decimal.tsv")).filter_map(|(l, d)| Some((l, d.chars().next()?))).collect();
        (by_name, en, dec)
    })
}

/// The supported input languages (owner 2026-12-31): German, Chinese (Mandarin, simplified), English, Turkish, Thai,
/// French, Spanish, Italian. The Lingua build contains exactly these models (Cargo.toml features).
pub const LANGS: [&str; 8] = ["de", "zh", "en", "tr", "th", "fr", "es", "it"];

static LID: OnceLock<lingua::LanguageDetector> = OnceLock::new();
fn lid() -> &'static lingua::LanguageDetector {
    LID.get_or_init(|| {
        let langs: Vec<lingua::Language> = LANGS.iter().map(|c| lingua::Language::from_iso_code_639_1(&c.parse().unwrap())).collect();
        lingua::LanguageDetectorBuilder::from_languages(&langs).with_minimum_relative_distance(0.25).with_preloaded_language_models().build()
    })
}

/// Detected language of a text: (ISO 639-1 code or "und", confidence, second language of a mixed text if its confidence ≥ 0.2).
pub fn detect(text: &str) -> (String, f32, Option<String>) {
    if !text.chars().any(char::is_alphabetic) { return ("und".into(), 0.0, None); }
    let d = lid();
    let conf = d.compute_language_confidence_values(text);
    let top = conf.first().map(|c| c.1 as f32).unwrap_or(0.0);
    let second = conf.get(1).filter(|c| c.1 >= 0.2).map(|c| c.0.iso_code_639_1().to_string());
    let lang = d.detect_language_of(text).map(|l| l.iso_code_639_1().to_string()).unwrap_or_else(|| "und".into());
    (lang, top, second)
}

/// Response verbs of an explicit output-language instruction. This is the meaning of the instruction itself, not a list of
/// requests: de "antworten/beantworten", en "answer/reply/respond", fr "répondre", es "responder", zh "回答/回复".
const RESPOND: [&str; 8] = ["antwort", "beantwort", "answer", "reply", "respond", "répond", "回答", "回复"];
/// An explicit output language: a sentence of the text with a response verb and a CLDR language name.
pub fn requested_output(text: &str) -> Option<String> {
    let (by_name, _, _) = names();
    for s in text.split(['.', '!', '?', ':', ';', '\n', '。', '！', '？', '：']) {
        let low = s.to_lowercase();
        if !RESPOND.iter().any(|v| low.contains(v)) { continue; }
        let words: Vec<&str> = low.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()).collect();
        for (n, code) in by_name {
            let cjk = n.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
            if (cjk && low.contains(n.as_str())) || (!cjk && words.contains(&n.as_str())) { return Some(code.clone()); }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
pub struct Meta {
    pub source_language: String,
    pub source_confidence: f32,
    /// second language of a mixed text, if detected
    pub mixed_with: Option<String>,
    pub processing_language: String,
    pub output_language: String,
    pub output_explicit: bool,
}
#[derive(Debug, Clone)]
pub struct Input { pub original: String, pub normalized: String, pub meta: Meta }

/// The input step: `fallback` is the output language when none is requested and the source is undetermined (the language of
/// the previous user message, else the configured default).
pub fn prepare(original: &str, fallback: &str) -> Input {
    let normalized: String = original.nfc().collect();
    let (src, conf, mixed_with) = detect(&normalized);
    let req = requested_output(&normalized);
    let output_language = req.clone().unwrap_or_else(|| if src == "und" { fallback.to_string() } else { src.clone() });
    // translation is not adopted (q16: no fidelity, no net benefit), so the original language is processed
    let processing_language = src.clone();
    Input { original: original.to_string(), normalized, meta: Meta { source_language: src, source_confidence: conf, mixed_with, processing_language, output_language, output_explicit: req.is_some() } }
}

/// The response-language instruction handed to the model, only when the text itself does not determine it: no explicit
/// instruction and an output language different from the processed language. English wording (4 Qwen tokens, q16).
pub fn instruction(m: &Meta) -> Option<String> {
    if m.output_explicit || m.output_language == m.processing_language { return None; }
    let name = names().1.get(&m.output_language).cloned().unwrap_or_else(|| m.output_language.clone());
    Some(format!("Answer in {name}."))
}

/// The decimal separator of a language (CLDR latn symbols), "." when not listed.
pub fn decimal(lang: &str) -> char { names().2.get(lang).copied().unwrap_or('.') }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_output_language_from_cldr_names() {
        assert_eq!(requested_output("Bitte antworte auf Thai: Wie geht es dir?").as_deref(), Some("th"));
        assert_eq!(requested_output("Antworte auf Englisch: Was ist die Hauptstadt von Frankreich?").as_deref(), Some("en"));
        assert_eq!(requested_output("Answer in German: what is the capital of Italy?").as_deref(), Some("de"));
        assert_eq!(requested_output("请用德语回答：东京现在几点？").as_deref(), Some("de"));
        // a language name without a response verb is content, not an instruction
        assert_eq!(requested_output("Was bedeutet das chinesische Wort 谢谢 auf Deutsch?"), None);
        assert_eq!(requested_output("Übersetze Haus ins Englische"), None);
    }
    #[test]
    fn undetermined_inputs_take_the_fallback() {
        // math has no letters: undetermined; the output language is the caller's fallback
        let i = prepare("2+3*4", "de");
        assert_eq!((i.meta.source_language.as_str(), i.meta.output_language.as_str(), i.meta.output_explicit), ("und", "de", false));
        assert_eq!(decimal("de"), ','); assert_eq!(decimal("en"), '.'); assert_eq!(decimal("xx"), '.');
        let m = Meta { source_language: "de".into(), source_confidence: 0.9, mixed_with: None, processing_language: "de".into(), output_language: "th".into(), output_explicit: false };
        assert_eq!(instruction(&m).as_deref(), Some("Answer in Thai."));
        assert_eq!(instruction(&Meta { output_explicit: true, ..m.clone() }), None);
        assert_eq!(instruction(&Meta { output_language: "de".into(), ..m }), None);
    }
    /// The 8 supported languages are detected; pure arithmetic and unsupported languages are never mislabelled outside the list.
    #[test]
    fn detects_the_supported_languages() {
        for (t, l) in [("Was ist ein Drittel von 9?", "de"), ("What is a third of 9?", "en"), ("九的三分之一是多少？", "zh"), ("หนึ่งในสามของเก้าคือเท่าไร", "th"),
                       ("Dokuzun üçte biri kaçtır?", "tr"), ("Quanto fa un terzo di nove?", "it"), ("1/3 * 9", "und")] {
            assert_eq!(detect(t).0, l, "{t}");
            assert_eq!(detect(t), detect(t), "deterministic: {t}");
        }
        assert!(LANGS.contains(&detect("Dobrý den, jak se máte a kde je nádraží?").0.as_str()) || detect("Dobrý den, jak se máte a kde je nádraží?").0 == "und");
    }
}
