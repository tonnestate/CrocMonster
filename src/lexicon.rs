//! Deterministic linguistic route: recognise dictionary requests (synonym, antonym, definition, translation, word form)
//! and read the answer from lexical structures, never from model reasoning. Relations come from Wiktionary wikitext
//! (parsed exactly, stored with source in RustedDuck through `memory::Memory::add_lex`) and from imported synonym sets.

/// What is asked about one term.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind { Def, Syn, Ant, Tr(String), Form(String) }

#[derive(Debug, Clone, PartialEq)]
pub struct Request { pub kind: Kind, pub term: String, pub lang: String }

const LANGS: [(&str, &str); 14] = [("englisch", "en"), ("deutsch", "de"), ("französisch", "fr"), ("spanisch", "es"), ("italienisch", "it"), ("niederländisch", "nl"),
    ("polnisch", "pl"), ("english", "en"), ("german", "de"), ("french", "fr"), ("spanish", "es"), ("italian", "it"), ("dutch", "nl"), ("polish", "pl")];

fn target(l: &str) -> Option<String> {
    LANGS.iter().find(|(n, _)| l.contains(&format!(" {n}")) || l.contains(&format!("ins {}", &n[..n.len() - 1]))).map(|(_, c)| c.to_string())
}

fn term_after(q: &str, i: usize) -> Option<String> {
    let rest = &q[i..];
    let stops = [",", "?", "!", ".", ":", ";", " auf ", " ins ", " in ", " into ", " (", " nur", " bitte", " please", " only"];
    let low = rest.to_lowercase();
    let end = stops.iter().filter_map(|s| low.find(s)).min().unwrap_or(rest.len());
    let t = rest[..end].trim().trim_matches(['"', '\'', '„', '“', '»', '«', '‚', '‘']).trim();
    (!t.is_empty() && t.split_whitespace().count() <= 3 && !t.chars().any(|c| c.is_ascii_digit())).then(|| t.to_string())
}

/// Recognises a dictionary request; `None` for everything else.
pub fn request(q: &str) -> Option<Request> {
    let q = q.trim();
    let l = q.to_lowercase();
    let pats: &[(&str, &str, fn(&str) -> Option<Kind>)] = &[
        ("synonyme für ", "de", |_| Some(Kind::Syn)), ("synonyme zu ", "de", |_| Some(Kind::Syn)), ("synonyme von ", "de", |_| Some(Kind::Syn)),
        ("synonym für ", "de", |_| Some(Kind::Syn)), ("synonym zu ", "de", |_| Some(Kind::Syn)), ("synonym von ", "de", |_| Some(Kind::Syn)),
        ("anderes wort für ", "de", |_| Some(Kind::Syn)), ("synonyms for ", "en", |_| Some(Kind::Syn)), ("synonym for ", "en", |_| Some(Kind::Syn)),
        ("synonym of ", "en", |_| Some(Kind::Syn)), ("another word for ", "en", |_| Some(Kind::Syn)),
        ("gegenteil von ", "de", |_| Some(Kind::Ant)), ("gegenteil zu ", "de", |_| Some(Kind::Ant)), ("antonym zu ", "de", |_| Some(Kind::Ant)),
        ("antonym von ", "de", |_| Some(Kind::Ant)), ("antonym für ", "de", |_| Some(Kind::Ant)), ("gegenwort zu ", "de", |_| Some(Kind::Ant)),
        ("gegenwort von ", "de", |_| Some(Kind::Ant)), ("opposite of ", "en", |_| Some(Kind::Ant)), ("antonym of ", "en", |_| Some(Kind::Ant)), ("antonym for ", "en", |_| Some(Kind::Ant)),
        ("plural von ", "de", |_| Some(Kind::Form("Plural".into()))), ("mehrzahl von ", "de", |_| Some(Kind::Form("Plural".into()))),
        ("genitiv von ", "de", |_| Some(Kind::Form("Genitiv".into()))), ("komparativ von ", "de", |_| Some(Kind::Form("Komparativ".into()))),
        ("superlativ von ", "de", |_| Some(Kind::Form("Superlativ".into()))), ("präteritum von ", "de", |_| Some(Kind::Form("Präteritum".into()))),
        ("partizip ii von ", "de", |_| Some(Kind::Form("Partizip II".into()))), ("partizip von ", "de", |_| Some(Kind::Form("Partizip II".into()))),
        ("konjugation von ", "de", |_| Some(Kind::Form("".into()))), ("deklination von ", "de", |_| Some(Kind::Form("".into()))),
        ("übersetze ", "de", |l| target(l).map(Kind::Tr)), ("was heißt ", "de", |l| Some(target(l).map(Kind::Tr).unwrap_or(Kind::Def))),
        ("wie sagt man ", "de", |l| target(l).map(Kind::Tr)), ("translate ", "en", |l| target(l).map(Kind::Tr)),
        ("how do you say ", "en", |l| target(l).map(Kind::Tr)),
        ("was bedeutet das wort ", "de", |_| Some(Kind::Def)), ("was bedeutet ", "de", |_| Some(Kind::Def)), ("bedeutung von ", "de", |_| Some(Kind::Def)),
        ("what does the word ", "en", |_| Some(Kind::Def)), ("what does ", "en", |_| Some(Kind::Def)), ("meaning of ", "en", |_| Some(Kind::Def)), ("define ", "en", |_| Some(Kind::Def)),
    ];
    for (p, lang, kind) in pats {
        if let Some(i) = l.find(p) {
            let (Some(kind), Some(term)) = (kind(&l), term_after(q, i + p.len())) else { continue };
            return Some(Request { kind, term, lang: lang.to_string() });
        }
    }
    // "<wort> auf englisch?" / "<word> in German?"
    if let Some(t) = target(&l) {
        let cut = ["auf ", "in "].iter().filter_map(|m| l.rfind(&format!(" {m}"))).max()?;
        let term = q[..cut].trim().trim_end_matches(['?', '!']).trim();
        if !term.is_empty() && term.split_whitespace().count() == 1 && !term.chars().any(|c| c.is_ascii_digit()) {
            return Some(Request { kind: Kind::Tr(t), term: term.to_string(), lang: if l.contains(" auf ") { "de".into() } else { "en".into() } });
        }
    }
    None
}

/// Plain text of wiki markup: links keep their label, templates and emphasis are removed.
pub fn clean(s: &str) -> String {
    let (mut out, mut i, b) = (String::new(), 0, s.as_bytes());
    while i < b.len() {
        if s[i..].starts_with("[[") {
            if let Some(j) = s[i..].find("]]") { let inner = &s[i + 2..i + j]; out.push_str(inner.rsplit('|').next().unwrap_or(inner)); i += j + 2; continue; }
        }
        if s[i..].starts_with("{{") {
            let (mut d, mut j) = (0i32, i);
            while j < b.len() { if b[j..].starts_with(b"{{") { d += 1; j += 2; } else if b[j..].starts_with(b"}}") { d -= 1; j += 2; if d == 0 { break; } } else { j += 1; } }
            while j < b.len() && !s.is_char_boundary(j) { j += 1; }
            i = j; continue;
        }
        let c = s[i..].chars().next().unwrap(); out.push(c); i += c.len_utf8();
    }
    out.replace("''", "").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Relations (rel, value) of the first language section of a Wiktionary page (`lang` = wiki language, "de" or "en").
pub fn parse_wiktionary(raw: &str, lang: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if lang == "de" {
        let body = raw.split("({{Sprache|Deutsch}})").nth(1).unwrap_or("");
        let body = body.split("\n== ").next().unwrap_or(body);
        let mut sec = "";
        for line in body.lines() {
            let t = line.trim();
            if t.starts_with("{{") && t.ends_with("}}") && !t.contains('|') { sec = t; continue; }
            if t.starts_with("==== {{Übersetzungen}}") { sec = "{{Übersetzungen}}"; continue; }
            if let Some(kv) = t.strip_prefix('|') {
                if let Some((k, v)) = kv.split_once('=') { if !k.starts_with("Bild") && !v.trim().is_empty() && !v.contains("[[") { out.push((format!("form:{}", k.trim()), v.trim().to_string())); } }
                continue;
            }
            let item = t.strip_prefix(':').map(str::trim).unwrap_or("");
            let item = item.split_once(']').filter(|_| item.starts_with('[')).map(|x| x.1.trim()).unwrap_or(item);
            match sec {
                "{{Bedeutungen}}" if !item.is_empty() => out.push(("def".into(), clean(item))),
                "{{Synonyme}}" | "{{Gegenwörter}}" if !item.is_empty() => {
                    let rel = if sec == "{{Synonyme}}" { "syn" } else { "ant" };
                    for w in clean(item).split([',', ';']) {
                        // drop sense numbers "[1]" and register labels such as "umgangssprachlich:"
                        let w = w.trim().trim_start_matches(':').trim();
                        let w = if w.starts_with('[') { w.split_once(']').map(|x| x.1).unwrap_or(w) } else { w };
                        let w = w.rsplit_once(':').map(|x| x.1).unwrap_or(w).trim();
                        if !w.is_empty() { out.push((rel.into(), w.to_string())); }
                    }
                }
                "{{Übersetzungen}}" => {
                    for part in t.split("{{Ü|").skip(1) { let mut f = part.split(['|', '}']); if let (Some(l), Some(w)) = (f.next(), f.next()) { out.push((format!("tr:{l}"), w.to_string())); } }
                }
                _ => {}
            }
        }
    } else {
        let body = raw.split("==English==").nth(1).unwrap_or("");
        for line in body.lines() {
            let t = line.trim();
            if t.starts_with("==") && !t.starts_with("===") { break; } // next language
            for (tag, rel) in [("{{syn|en|", "syn"), ("{{ant|en|", "ant")] {
                if let Some(rest) = t.split(tag).nth(1) {
                    for w in rest.split("}}").next().unwrap_or("").split('|') { if !w.starts_with("Thesaurus:") && !w.contains('=') && !w.is_empty() { out.push((rel.into(), w.to_string())); } }
                }
            }
            if let Some(d) = t.strip_prefix("# ") { let d = clean(d); if !d.is_empty() { out.push(("def".into(), d)); } }
            for p in ["{{t+|", "{{t|"] { for part in t.split(p).skip(1) { let mut f = part.split(['|', '}']); if let (Some(l), Some(w)) = (f.next(), f.next()) { out.push((format!("tr:{l}"), w.to_string())); } } }
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|x| seen.insert(x.clone()));
    out
}

/// Synonym-set members as single words (annotations such as "(ugs.)" kept), without the term itself, in order, deduplicated.
pub fn members(sets: &[String], term: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    sets.iter().flat_map(|s| s.split(';')).map(str::trim).filter(|m| !m.is_empty() && m.split(" (").next().unwrap_or(m).to_lowercase() != term.to_lowercase())
        .map(|m| m.replace(" (Hauptform)", "")).filter(|m| seen.insert(m.to_lowercase())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const DE: &str = "== fröhlich ({{Sprache|Deutsch}}) ==\n=== {{Wortart|Adjektiv|Deutsch}} ===\n\n{{Deutsch Adjektiv Übersicht\n|Positiv=fröhlich\n|Komparativ=fröhlicher\n|Superlativ=am fröhlichsten\n}}\n\n{{Bedeutungen}}\n:[1] von [[froh]]er, [[heiter]]er Art seiend\n:[2] [[lustig]], [[ausgelassen]]\n\n{{Synonyme}}\n:[1] unbeschwert [[froh]], [[frohgemut]], [[vergnügt]], [[heiter]]\n\n{{Gegenwörter}}\n:[1] [[traurig]], [[ernst]]\n\n==== {{Übersetzungen}} ====\n{{Ü-Tabelle|1|G=x|Ü-Liste=\n*{{en}}: {{Ü|en|merry}}, {{Ü|en|happy}}\n*{{fr}}: {{Ü|fr|joyeux}}\n}}\n== fröhlich ({{Sprache|Englisch}}) ==\n{{Synonyme}}\n:[1] [[falsch]]\n";
    #[test]
    fn wiktionary_de_relations() {
        let r = parse_wiktionary(DE, "de");
        let get = |k: &str| r.iter().filter(|x| x.0 == k).map(|x| x.1.as_str()).collect::<Vec<_>>();
        assert_eq!(get("ant"), ["traurig", "ernst"]);
        assert_eq!(get("syn"), ["unbeschwert froh", "frohgemut", "vergnügt", "heiter"]);
        assert_eq!(get("tr:en"), ["merry", "happy"]);
        assert_eq!(get("form:Komparativ"), ["fröhlicher"]);
        assert_eq!(get("def")[0], "von froher, heiterer Art seiend");
        assert!(!get("syn").contains(&"falsch"), "only the German section");
    }
    #[test]
    fn wiktionary_en_relations() {
        let raw = "==English==\n===Adjective===\n# Having a [[feeling]] of [[enjoyment]].\n#: {{syn|en|cheerful|glad|Thesaurus:happy}}\n#: {{ant|en|sad|unhappy}}\n====Translations====\n* German: {{t+|de|glücklich}}, {{t|de|froh}}\n";
        let r = parse_wiktionary(raw, "en");
        assert!(r.contains(&("syn".into(), "glad".into())) && r.contains(&("ant".into(), "sad".into())) && r.contains(&("tr:de".into(), "glücklich".into())));
        assert!(r.contains(&("def".into(), "Having a feeling of enjoyment.".into())));
    }
    #[test]
    fn requests() {
        let r = |q: &str| request(q).map(|r| (r.kind, r.term, r.lang));
        assert_eq!(r("Nenne ein Synonym für fröhlich, nur ein Wort."), Some((Kind::Syn, "fröhlich".into(), "de".into())));
        assert_eq!(r("Was ist das Gegenteil von groß?"), Some((Kind::Ant, "groß".into(), "de".into())));
        assert_eq!(r("Was heißt Haus auf Englisch?"), Some((Kind::Tr("en".into()), "Haus".into(), "de".into())));
        assert_eq!(r("Übersetze Baum ins Französische"), Some((Kind::Tr("fr".into()), "Baum".into(), "de".into())));
        assert_eq!(r("Plural von Haus"), Some((Kind::Form("Plural".into()), "Haus".into(), "de".into())));
        assert_eq!(r("What is another word for happy?"), Some((Kind::Syn, "happy".into(), "en".into())));
        assert_eq!(r("Was bedeutet Sehnsucht?"), Some((Kind::Def, "Sehnsucht".into(), "de".into())));
        assert_eq!(r("Hund auf Englisch?"), Some((Kind::Tr("en".into()), "Hund".into(), "de".into())));
        assert_eq!(r("Wie viele Primzahlen gibt es zwischen 10 und 30?"), None);
        assert_eq!(r("Ich fahre 3 h mit 90 km/h"), None);
    }
    #[test]
    fn set_members() {
        assert_eq!(members(&["fröhlich;heiter (Hauptform);gut drauf (ugs.)".into(), "heiter;sonnig".into()], "heiter"), ["fröhlich", "gut drauf (ugs.)", "sonnig"]);
        assert_eq!(clean("„x“ {{Ü|en|ä}} [[Wort|wörter]]"), "„x“ wörter");
        let r = parse_wiktionary("== Auto ({{Sprache|Deutsch}}) ==\n{{Synonyme}}\n:[1] [[Automobil]], [[PKW]]; ''umgangssprachlich:'' [[Kiste]]\n:[2] [[Wagen]]\n", "de");
        assert_eq!(r.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(), ["Automobil", "PKW", "Kiste", "Wagen"]);
    }
}
