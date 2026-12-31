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

/// Local research peer (MCP over the loopback interface only: `CROC_RESEARCH_PEER`, default http://127.0.0.1:5555/mcp,
/// "off" disables; the public endpoint is never used). Its live backend is a public web search (DuckDuckGo/Mojeek), not
/// Google. Sends only the given query words. Returns (title, url) of the first source, or None (no result, throttled,
/// unreachable): the caller then simply has no external source.
pub fn research_peer(query: &str) -> Option<(String, String)> {
    let ep = std::env::var("CROC_RESEARCH_PEER").unwrap_or_else(|_| "http://127.0.0.1:5555/mcp".into());
    if ep == "off" || !(ep.starts_with("http://127.0.0.1:") || ep.starts_with("http://localhost:")) { return None; }
    let body = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "google_research", "arguments": {"objective": query}}});
    let o = std::process::Command::new("curl").args(["-s", "-m", "60", "-X", "POST", "-H", "Content-Type: application/json",
        "-H", "Accept: application/json, text/event-stream", "--data-binary", &body.to_string(), "--", &ep]).output().ok()?;
    let t = String::from_utf8_lossy(&o.stdout);
    let v: Value = serde_json::from_str(&t[t.find('{')?..]).ok()?;
    let r: Value = serde_json::from_str(v["result"]["content"][0]["text"].as_str()?).ok()?;
    // sources are "title: url" strings; untrusted text, only the URL is followed (by the crawler, robots-checked)
    r["sources"].as_array()?.iter().filter_map(Value::as_str).find_map(|x| {
        let i = x.rfind(": http")?;
        Some((x[..i].trim().to_string(), x[i + 2..].trim().to_string())).filter(|(_, u)| u.starts_with("https://"))
    })
}

/// The page at `url` through the RustedDuck native HTML crawler (one page; robots.txt, public-address pinning, caps),
/// published as a versioned `source` object on branch "main" of the RustedDuck database in `dir`.
/// Returns (source key, title, html) read back from that store.
pub fn crawl(dir: &std::path::Path, url: &str) -> Result<(String, String, String), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let receipt = rustedduck::version::ingest_html_crawl(dir, "main", url, 1, 0).map_err(|e| e.to_string())?;
    read_source(dir, &receipt).ok_or_else(|| "stored source not readable".into())
}

fn read_source(dir: &std::path::Path, receipt: &str) -> Option<(String, String, String)> {
    use rustedduck::version::{ObjectKey, ObjectKind, UnifiedDatabase, UnifiedLimits};
    let receipt: Value = serde_json::from_str(receipt).ok()?;
    let key = receipt["source_key"].as_str()?.to_string();
    let db = UnifiedDatabase::open(dir, UnifiedLimits::default()).ok()?;
    let store = db.read_knowledge().ok()?;
    let id = store.get_commit(store.head("main").ok()?).ok()?.snapshot().get(&ObjectKey::new(ObjectKind::Source, &key))?;
    let rec: Value = serde_json::from_slice(store.content(id)?).ok()?;
    let page = rec["pages"].get(0)?;
    Some((key, page["title"].as_str().unwrap_or("").to_string(), page["html"].as_str()?.to_string()))
}

/// Readable paragraphs of an HTML page (`<p>` elements, tags and footnote marks removed, basic entities decoded).
pub fn paragraphs(html: &str) -> String {
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(i) = rest.find("<p") {
        rest = &rest[i + 2..];
        if !rest.starts_with(['>', ' ']) { continue; }
        let Some(g) = rest.find('>') else { break };
        rest = &rest[g + 1..];
        let Some(j) = rest.find("</p>") else { break };
        let t = strip_tags(&rest[..j]).replace("&#160;", " ").replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", "\"")
            .replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">");
        let t: String = t.split('[').enumerate().map(|(k, x)| if k == 0 { x } else { x.split_once(']').map_or(x, |y| y.1) }).collect();
        let t = t.trim().to_string();
        if t.len() > 40 { out.push(t); }
        rest = &rest[j..];
    }
    out.join("\n\n")
}

#[cfg(test)]
mod tests {
    #[test]
    fn paragraphs_skip_attributes_and_footnotes() {
        let h = r#"<p id="x">Der Berg ist 689 m hoch und liegt in Mittelfranken nahe Wassertrüdingen.[1]</p><p>kurz</p><pre>nein</pre>"#;
        assert_eq!(super::paragraphs(h), "Der Berg ist 689 m hoch und liegt in Mittelfranken nahe Wassertrüdingen.");
    }
}

/// Rendered text of a page through the installed Obscura browser (`obscura fetch --dump text`), for pages whose HTML
/// carries no readable paragraphs (JavaScript-rendered). Only called for a URL the crawler already admitted.
pub fn obscura_text(url: &str) -> Option<String> {
    let o = std::process::Command::new("obscura").args(["fetch", url, "--dump", "text", "--quiet", "--timeout", "20"]).output().ok()?;
    let t = String::from_utf8_lossy(&o.stdout).trim().to_string();
    (o.status.success() && t.len() > 200).then_some(t)
}
