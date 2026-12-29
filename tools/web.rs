//! Structured public retrieval (TC-006): fixed extraction recipes over authorised public APIs, no page scraping.
//! Recipes: Wiktionary definitions (REST /page/definition, English glosses = translations of foreign words) and
//! Wikipedia summaries (opensearch -> REST /page/summary). curl is the transport (no HTTP crate); a generic user agent,
//! no user data beyond the looked-up term.
use serde_json::Value;

fn get(url: &str) -> Option<Value> {
    let o = std::process::Command::new("curl").args(["-s", "-m", "6", "-A", "crocmonster-research/0.1", url]).output().ok()?;
    serde_json::from_slice(&o.stdout).ok()
}

pub fn enc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn strip_tags(s: &str) -> String {
    let (mut out, mut tag) = (String::new(), false);
    for c in s.chars() { match c { '<' => tag = true, '>' => tag = false, _ if !tag => out.push(c), _ => {} } }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Recipe 1: definitions of `term` in language `lang` (ISO code, e.g. "de"), from the English Wiktionary.
/// Returns (text, url): "<part of speech>: gloss; gloss" lines, at most 4 glosses.
pub fn wiktionary(term: &str, lang: &str) -> Option<(String, String)> {
    let url = format!("https://en.wiktionary.org/api/rest_v1/page/definition/{}", enc(term));
    let v = get(&url)?;
    let entries = v.get(lang)?.as_array()?;
    let mut lines = Vec::new();
    for e in entries.iter().take(3) {
        let pos = e["partOfSpeech"].as_str().unwrap_or("");
        let defs: Vec<String> = e["definitions"].as_array().map(|d| d.iter().filter_map(|x| x["definition"].as_str()).map(strip_tags).filter(|s| !s.is_empty()).take(4).collect()).unwrap_or_default();
        if !defs.is_empty() { lines.push(format!("{pos}: {}", defs.join("; "))); }
    }
    (!lines.is_empty()).then(|| (lines.join("\n"), format!("https://en.wiktionary.org/wiki/{}", enc(term))))
}

/// Raw wikitext of a Wiktionary page (`lang` = wiki language) and its page URL; None when the page does not exist.
pub fn wikt_raw(term: &str, lang: &str) -> Option<(String, String)> {
    let url = format!("https://{lang}.wiktionary.org/w/index.php?title={}&action=raw", enc(term));
    let o = std::process::Command::new("curl").args(["-s", "-f", "-m", "6", "-A", "crocmonster-research/0.1", &url]).output().ok()?;
    let t = String::from_utf8(o.stdout).ok()?;
    (!t.trim().is_empty()).then(|| (t, format!("https://{lang}.wiktionary.org/wiki/{}", enc(term))))
}

/// Recipe 2: Wikipedia summary for a query in `lang`: first full-text search hit, then its summary extract. Returns (title, text, url).
pub fn wikipedia(query: &str, lang: &str) -> Option<(String, String, String)> {
    let s = get(&format!("https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srlimit=1&format=json&srsearch={}", enc(query)))?;
    let title = s["query"]["search"].get(0)?["title"].as_str()?.to_string();
    let v = get(&format!("https://{lang}.wikipedia.org/api/rest_v1/page/summary/{}", enc(&title.replace(' ', "_"))))?;
    let text = v["extract"].as_str()?.to_string();
    let url = v["content_urls"]["desktop"]["page"].as_str().unwrap_or("").to_string();
    (!text.is_empty()).then_some((title, text, url))
}
