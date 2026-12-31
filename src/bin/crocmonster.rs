//! CrocMind (TC-006, 2026-12-29): one process = patched llama.cpp in-process (tools/llm.rs) + RustedDuck (capabilities,
//! SQL execution, knowledge store, lexicon, conversation memory, persistent inference states) + one context compiler
//! (context.rs, native CogC). Every chat request takes the cheapest applicable path and stops as soon as the answer is
//! established:
//!   1 verified capability (stored template, executed as RustedDuck SQL)       0 model calls
//!   2 operation dictionary (canonical request -> program -> RustedDuck SQL)   0 model calls
//!   3 formalization: the model writes two programs under a grammar, RustedDuck executes, dual check; no neural fallback
//!   4 dictionary (lexicon/Wiktionary, stored with provenance)                0 model calls
//!   5 knowledge store hit -> compiled context -> model without reasoning
//!   6 model probe without reasoning; if unsure: structured web retrieval -> stored -> model with context; else bounded reasoning
//! CROC_ROUTER=0 = baseline: the same engine answers every request directly with Qwen reasoning (max_tokens, default 1024).
//!   crocmind <libcroc_llama.so> <model.gguf> [port=8098]   env: CROC_CAPDIR, CROC_MEMDIR, CROC_STATEDIR, CROC_KEY, CROC_ADAPT (τ=0.92)
use crocmonster::{e1 as llm, web};
use crocmonster::{calc::Q, context, formal, memory::Memory, pipeline::{Solver, Source}, statecache::{Manifest, StateCache, STATE_HEADER}};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};

const GRAMMAR: &str = llm::PROGRAM_GRAMMAR;

/// Stored model call: execution record line, then the generated text.
fn call_entry(txt: &str, u: &llm::Use) -> String {
    format!("v2\t{}\t{}\t{}\t{}\t{}\t{}\n{txt}", u.prompt, u.reused, u.generated, u.prompt_ms, u.gen_ms, u.conf)
}
fn parse_call(e: &str) -> Option<(String, llm::Use)> {
    let (head, txt) = e.split_once('\n')?;
    let f: Vec<&str> = head.split('\t').collect();
    if f.len() != 7 || f[0] != "v2" { return None; }
    Some((txt.to_string(), llm::Use { prompt: f[1].parse().ok()?, reused: f[2].parse().ok()?, generated: f[3].parse().ok()?,
        prompt_ms: f[4].parse().ok()?, gen_ms: f[5].parse().ok()?, conf: f[6].parse().ok()? }))
}
/// A generation may be reused only if it is complete and self-contained: not cut by deadline, budget, cancellation or error,
/// not empty, and for a reasoning call closed (`</think>` followed by an answer), because otherwise `think` continues from the
/// live model history, which a stored text cannot restore.
fn admit_call(txt: &str, cut: bool, think: bool) -> bool {
    !cut && !txt.is_empty() && (!think || txt.split_once("</think>").is_some_and(|(_, a)| !a.trim().is_empty()))
}

#[derive(Default, Clone, Debug)]
struct Stats { calls: usize, calls_reused: usize, prompt: usize, reused: usize, generated: usize, prompt_ms: f64, gen_ms: f64, route: String, steps: Vec<String>,
    /// intent suggestion without a model: answered only when no later deterministic route (word problem, operations) applies
    suggestion: Option<(String, String)>,
    /// language metadata of the request (src/input.rs): source, processing and output language
    lang: Option<crocmonster::input::Meta> }
impl Stats {
    fn add(&mut self, u: &llm::Use) { self.calls += 1; self.prompt += u.prompt; self.reused += u.reused; self.generated += u.generated; self.prompt_ms += u.prompt_ms; self.gen_ms += u.gen_ms; }
}

/// Live event stream of one request (web app): status lines, thinking and answer deltas; a failed write = client cancelled.
#[derive(Default)]
struct Live { c: Option<std::net::TcpStream>, kind: Option<&'static str>, sent: usize, gone: bool }
impl Live {
    fn ev(&mut self, v: Value) { if let Some(c) = self.c.as_mut() { if write!(c, "data: {v}\n\n").and_then(|_| c.flush()).is_err() { self.gone = true; self.c = None; } } }
    fn status(&mut self, t: &str) { self.ev(json!({"type": "status", "text": t})); }
    fn delta(&mut self, t: &str) {
        let Some(k) = self.kind else { return };
        if t.len() <= self.sent || !t.is_char_boundary(self.sent) { return; }
        let d = t[self.sent..].to_string(); self.sent = t.len();
        match (k, d.split_once("</think>")) { ("thinking", Some((a, b))) => { self.ev(json!({"type": "thinking", "delta": a})); self.kind = Some("content"); self.ev(json!({"type": "content", "delta": b.trim_start()})); }
                                              _ => self.ev(json!({"type": k, "delta": d})) }
    }
}

/// Request budget (budget-envelope pattern of deterministic task execution): model calls and wall time per request; when it
/// is exhausted the running generation stops and the request abstains instead of returning a partial answer.
#[derive(Default)]
struct Budget { calls: usize, max_calls: usize, deadline: Option<std::time::Instant>, hit: bool }
impl Budget {
    fn new() -> Budget {
        let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        // the longest legitimate path is 3 formalizations + 1 probe + 1 bounded reasoning = 5 calls (TC-008 §4)
        Budget { max_calls: env("CROC_MAX_CALLS", 5) as usize, deadline: Some(std::time::Instant::now() + std::time::Duration::from_secs(env("CROC_DEADLINE_S", 300))), ..Budget::default() }
    }
    fn late(&self) -> bool { self.deadline.is_some_and(|d| std::time::Instant::now() > d) }
}

/// E1, loaded on first neural use (CROCMOA §1: neural last). The non-neural arts answer without the weights; without a
/// model file (`path` None) only they are offered.
struct LazyLlm { path: Option<String>, cell: std::cell::OnceCell<llm::Llm>, lent: bool }
impl LazyLlm {
    fn available(&self) -> bool { self.path.is_some() }
    /// The stand-in while the model is lent to a running generation (TC-008B §8): same availability, never loads a second copy.
    fn lend(&mut self) -> LazyLlm { std::mem::replace(self, LazyLlm { path: self.path.clone(), cell: Default::default(), lent: true }) }
}
impl std::ops::Deref for LazyLlm {
    type Target = llm::Llm;
    fn deref(&self) -> &llm::Llm {
        self.cell.get_or_init(|| {
            assert!(!self.lent, "model lent to the running generation: the cheap lane must not use it");
            let (t0, p) = (std::time::Instant::now(), self.path.as_deref().expect("neural step without model: guarded by available()"));
            let m = llm::Llm::load("", p, 8192, 4, 256).unwrap_or_else(|e| { eprintln!("crocmonster: {e}"); std::process::exit(3) });
            eprintln!("crocmonster: model {p} loaded on first use in {:.1} s", t0.elapsed().as_secs_f64());
            m
        })
    }
}
impl std::ops::DerefMut for LazyLlm {
    fn deref_mut(&mut self) -> &mut llm::Llm { let _ = &**self; self.cell.get_mut().unwrap() }
}
const NO_MODEL: &str = "Für diese Frage brauche ich das Sprachmodell, und es ist nicht installiert (Datei *.gguf in models/ oder --model). Rechnungen, Wörterbuch und gespeichertes Wissen funktionieren ohne Modell.";

const MORE: [&str; 24] = ["plus", "minus", " mal ", "geteilt", "summe", "differenz", "produkt", "prozent", "%", "+", "*", "/", "doppelt", "hälfte", "dann", "danach", "times", "divided", " sum", "product", "twice", "half", " then", "addiert"];
/// The canonical request handed from the cheap routes to the model routes.
struct Pre { task: String, low: String, nums: Vec<String>, found: bool }
/// A queued request: connection, path, body, arrival time.
type Req = (std::net::TcpStream, String, Vec<u8>, std::time::Instant);

struct St { conf_next: bool, conv: Option<String>, rx: Option<std::sync::mpsc::Receiver<Req>>, pending: std::collections::VecDeque<Req>, done: Vec<([u8; 32], std::time::Instant, String)>, rec: Option<crocmonster::intent::Recognizer>, bud: Budget, memo: Option<String>, live: Live, m: LazyLlm, sv: Option<Solver>, mem: Option<Memory>, kb: Option<crocmonster::knowledge::Knowledge>, sc: Option<StateCache>, base: Option<(String, String, String, String)>, router: bool, tau: f64, numlex: Option<crocmonster::numread::Lex> }

fn cpu_s() -> f64 { std::fs::read_to_string("/proc/self/stat").ok().and_then(|s| { let f: Vec<&str> = s.rsplit(')').next()?.split_whitespace().collect(); Some((f[11].parse::<f64>().ok()? + f[12].parse::<f64>().ok()?) / 100.0) }).unwrap_or(0.0) }
fn hwm_mb() -> f64 { std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())).unwrap_or(0.0) / 1024.0 }
/// CrocMoA knowledge level (CROCMOA §8) that answered: L4 executable capabilities (templates, intents, operations,
/// formalization), L3 algebraic identities (exact sequence fit), L2 semantic evidence (dictionary, facts, memo, web),
/// L1 compressed context (document route), L0 active model tokens and states.
fn level_of(route: &str) -> &'static str {
    let r = route;
    if r.contains("intent next") || r.contains("exact sequence fit") { return "L3 algebraic identity (exact sequence fit: polynomial or minimal recurrence)"; }
    if r.contains("knowledge") || r.contains("recall") || r.contains("remember") || r.contains("dictionary") && !r.contains("operation") || r.starts_with("memo") || r.contains("web") { "L2 semantic evidence" }
    else if r.contains("word problem") { "L4 executable capability (typed composition)" }
    else if r.starts_with('1') || r.starts_with('2') || r.starts_with('3') { "L4 executable capability" }
    else if r.contains("document") { "L1 compressed context" }
    else if r.starts_with('6') { "L0 model tokens and states" }
    else { "none" }
}
/// The arithmetic reading of a request ("Was ist (3/4 + 5/6) * 12?" -> "(3/4 + 5/6) * 12", "Was ist ein Drittel von 9?" ->
/// "(1/3) * (9)"): a question prefix, then numbers, operators, parentheses and quantity words read by `numread` (reused NeMo
/// tables and the stored operator semantics); Unsupported otherwise.
fn expression(task: &str, lex: &crocmonster::numread::Lex, syn: &mut dyn FnMut(&str) -> Vec<String>) -> crocmonster::numread::Reading {
    use crocmonster::numread::Reading;
    let mut t = task.trim().trim_end_matches(['?', '!', '.', '=', ' ']).to_string();
    let low = t.to_lowercase();
    for p in ["was ist", "was sind", "wie viel ist", "wieviel ist", "wie viel sind", "berechne", "rechne", "teile", "what is", "what's", "calculate", "compute"] {
        if low.starts_with(p) { t = t[p.len()..].trim().to_string(); break; }
    }
    let t = t.trim_start_matches(':').trim().to_string();
    let sym = t.replace(',', ".");
    if !sym.is_empty() && sym.chars().all(|c| c.is_ascii_digit() || " +-*/^().".contains(c)) && sym.chars().any(|c| "+-*/^".contains(c)) && sym.chars().any(|c| c.is_ascii_digit()) { return Reading::Exact(sym); }
    lex.read(&t, syn)
}
/// Wikipedia edition of a request: the detected source language, else the German/English marker test.
fn wiki_lang(st: &Stats, q: &str) -> &'static str {
    match st.lang.as_ref().map(|m| m.source_language.as_str()) { Some("de") => "de", Some("en") => "en", Some("fr") => "fr", Some("es") => "es", Some("zh") => "zh", Some("th") => "th", _ => lang_of(q) }
}
/// Language of a request for the encyclopedia lookup (German markers, else English).
fn lang_of(q: &str) -> &'static str {
    let lq = format!(" {} ", q.to_lowercase());
    if q.contains(['ä', 'ö', 'ü', 'ß', 'Ä', 'Ö', 'Ü']) || [" der ", " die ", " das ", " und ", " ist ", " hat ", " welche", " wie ", " wer ", " was ", " wann ", " wo ", " ein", " von "].iter().any(|w| lq.contains(w)) { "de" } else { "en" }
}
/// The sentences of a stored text that contain a keyword (at most three), else its first sentence: an extractive answer.
/// Workload features of a request for later strategy learning: only properties of the input and of the chosen route,
/// never the text itself. Size classes are binary logarithms, as in the RustedDuck planner's cost contexts.
fn workload_features(q: &str, turns: usize, route: &str) -> Value {
    let log2 = |n: usize| if n == 0 { 0 } else { usize::BITS - n.leading_zeros() };
    json!({"route_class": level_of(route), "input_chars_log2": log2(q.chars().count()), "input_words_log2": log2(q.split_whitespace().count()),
        "turns": turns, "digits": q.chars().any(|c| c.is_ascii_digit()), "negation": !context::negations(q).is_empty(),
        "question": q.trim_end().ends_with('?'), "ling": crocmonster::ling::flags()})
}

/// Correctness verdict of a route, from the check that route performs before it may answer (see the route code):
/// `cross_checked` = calculator and SQL agree (exact expression, word problem, operation dictionary, intents with contract);
/// `dual_checked` = two independently produced programs agree (formalization); `verified_template` = a dual-checked
/// template executed in SQL (capability); `replay` = identical request, model and settings (memo, the stored answer keeps
/// its first verdict); `source_verbatim` = quoted source text, not checked as an answer; `grounded_numbers` = the answer's
/// numbers occur in the document; `stored` = a fact was stored (no answer to check); `unverified` = model output;
/// `abstain` = no answer given.
fn verdict(route: &str) -> &'static str {
    let r = route;
    if r.starts_with("memo") { "replay" }
    else if r.contains("abstain") || r.contains("ambiguous") || r.contains("budget") || r.contains("contract") || r == "no model" || r.contains("suggestion") { "abstain" }
    else if r.starts_with("2 intent remember") { "stored" }
    else if r.starts_with("2 intent recall") || r.starts_with("2 intent knowledge") { "source_verbatim" }
    else if r.starts_with("1 capability") { "verified_template" }
    else if r.starts_with("3 formalization") { "dual_checked" }
    else if r.starts_with("2 exact expression") || r.starts_with("2 word problem") || r.starts_with("2 operation dictionary") || r.starts_with("2 intent") { "cross_checked" }
    else if r.starts_with("4 dictionary") || r.contains("extractive") { "source_verbatim" }
    else if r.starts_with("5 document") { "grounded_numbers" }
    else { "unverified" }
}

/// Strategy version recorded with every receipt: every setting that can change which route answers or how.
fn policy_version(tau: f64) -> String {
    format!("croc-policy/1;bin={};ling={};tau={tau};adapt={};lang={}", env!("CARGO_PKG_VERSION"), crocmonster::ling::flags().join("+"),
        std::env::var("CROC_ADAPT").unwrap_or_default(), std::env::var("CROC_LANG").unwrap_or_default())
}

/// Words of the external web query and of verbatim excerpts, in text order: the linguistic form only when CROC_LING
/// enables `web`, else the baseline keywords (deterministic order; the set is the TC-008 baseline).
/// Only the question sentence (up to the first "?") is searched: a following answer-format instruction ("One word.",
/// "Nur die Zahl.") is not a search term.
fn web_words(q: &str) -> Vec<String> {
    let q = q.find('?').map(|i| &q[..=i]).unwrap_or(q);
    if crocmonster::ling::enabled("web") { crocmonster::ling::query_words(q) } else { context::keyword_list(q) }
}

/// External acquisition after the second brain (memory search) found nothing: search (Wikipedia search API, else the
/// local research peer, a public web search that is not Google), then the source page through the RustedDuck HTML
/// crawler into the versioned store `CROC_MEMDIR/web` (robots, provenance, content hash); Obscura renders only a crawled
/// page without readable paragraphs. Only the query words leave the host. Returns the fact to store and answer from.
fn acquire(query: &str, lang: &str, steps: &mut Vec<String>) -> Option<crocmonster::memory::Fact> {
    let (name, summary, url, provider) = match web::wikipedia(query, lang) {
        Some((t, text, url)) => (format!("wiki/{lang}/{t}"), text, url, "Wikipedia"),
        None => {
            let Some((_, url)) = web::research_peer(query) else { steps.push("search: no source (Wikipedia, local peer)".into()); return None };
            (format!("web/{}", url.trim_start_matches("https://")), String::new(), url, "Web-Recherche (lokaler Peer: DuckDuckGo/Mojeek, nicht Google)")
        }
    };
    steps.push(format!("search: {provider} -> {url}"));
    let (mut text, mut source) = (summary.clone(), provider.to_string());
    if let Ok(d) = std::env::var("CROC_MEMDIR") {
        match web::crawl(&std::path::Path::new(&d).join("web"), &url) {
            Ok((key, _, html)) => {
                let (mut body, mut how) = (web::paragraphs(&html), "RustedDuck-HTML-Crawler");
                if body.len() < 200 { if let Some(r) = web::obscura_text(&url) { body = r; how = "RustedDuck-Crawler + Obscura-Rendering"; } }
                steps.push(format!("extract: {how}, versioned source {key}, {} bytes", body.len()));
                if !body.is_empty() { text = if summary.is_empty() { body } else { format!("{summary}\n\n{body}") }; }
                source = format!("{provider} ({how}, Quelle {key})");
            }
            Err(e) => steps.push(format!("extract: crawler declined ({}); search summary only", e.chars().take(160).collect::<String>())),
        }
    }
    let text: String = text.chars().take(30_000).collect();
    (!text.is_empty()).then(|| crocmonster::memory::Fact { name, text, source, url, fetched: 0, score: 1.0 })
}

fn excerpt(text: &str, kw: &[String]) -> String {
    let sents: Vec<&str> = text.split_inclusive(['.', '!', '?']).map(str::trim).filter(|x| !x.is_empty()).collect();
    let hit: Vec<&str> = sents.iter().copied().filter(|x| { let l = x.to_lowercase(); kw.iter().any(|k| l.contains(k.as_str())) }).take(3).collect();
    if hit.is_empty() { sents.first().copied().unwrap_or(text).to_string() } else { hit.join(" ") }
}
/// A request to formulate text (write, rephrase, translate, summarize, draft), not to find or compute something.
fn formulation(q: &str) -> bool {
    let l = q.trim().to_lowercase();
    ["formuliere", "schreibe", "verfasse", "entwirf", "übersetze", "fasse ", "umformulier", "write ", "rephrase", "rewrite", "draft ", "translate", "summarize", "summarise", "compose "]
        .iter().any(|v| l.starts_with(v) || l.contains(&format!(" {v}")))
}
fn cut(t: &str) -> String { t.rfind('?').map(|i| t[..=i].to_string()).unwrap_or_else(|| t.to_string()) }

impl St {
    /// Route 2, native intents (TC-007, `src/intent.rs`): the normalized request runs through one minimized multi-pattern DFA built
    /// from `croc_intent`; a unique best-weighted intent executes only after its slot contract holds; program intents run in
    /// RustedDuck SQL and must agree with the exact calculator. A tie is answered with a question; a follow-up ("und von 5 bis 9?")
    /// takes the intent of the previous user message. Verified forms are stored in `croc_intent_map` and reused first.
    fn intent(&mut self, msgs: &[(String, String)], task: &str, q: &str, st: &mut Stats) -> Option<(String, String)> {
        use crocmonster::intent::{normalize, program, validate, Outcome, Recognizer};
        let mem = self.mem.as_mut()?;
        if self.rec.is_none() { self.rec = Recognizer::new(mem.intents()).map_err(|e| eprintln!("intent grammar: {e}")).ok(); }
        let rec = self.rec.as_ref()?;
        let prev = msgs.iter().rev().filter(|m| m.0 == "user").nth(1).map(|m| m.1.clone());
        let (u, pu) = {
            // a synonym set is stored once as ';'-separated members
            let mut syn = |w: &str| mem.lex(w, "syn").into_iter().flat_map(|x| x.0.split(';').map(|m| m.trim().to_string()).collect::<Vec<_>>()).collect::<Vec<_>>();
            (normalize(task, &rec.vocab, &mut syn), prev.map(|p| normalize(&p, &rec.vocab, &mut syn)))
        };
        if std::env::var("CROC_INTENT_DEBUG").is_ok() { eprintln!("intent: raw \"{}\" form \"{}\" nums {:?} subs {:?}", u.raw, u.form, u.nums, u.subs); }
        let mut how = "grammar";
        let mut out = match mem.intent_map(&u.raw) {
            Some(n) => match rec.rows().iter().position(|r| r.intent == n) { Some(i) => { how = "verified mapping"; Outcome::Unique(n, i, 0) } None => rec.recognize(&u.form) },
            // the request as written first; the synonym-mapped form only when that does not match
            None => match rec.recognize(&u.raw) { Outcome::None if u.form != u.raw => { how = "grammar after synonym mapping"; rec.recognize(&u.form) } o => o },
        };
        // context: a follow-up that only changes the numbers inherits the intent of the previous user message
        if out == Outcome::None && ["und ", "and ", "what about ", "und was ist mit ", "und für ", "und mit "].iter().any(|p| u.form.starts_with(p)) && !u.nums.is_empty() {
            if let Some(pu) = pu {
                if let Outcome::Unique(n, i, w) = rec.recognize(&pu.form) { if rec.row(i).exec.starts_with("program:") { how = "context (previous request)"; out = Outcome::Unique(n, i, w); } }
            }
        }
        match out {
            Outcome::Ambiguous(names) => {
                st.route = "2 intent: ambiguous".into(); st.steps.push(format!("form \"{}\" matches {names:?} with equal weight; nothing executed", u.form));
                Some((format!("Die Anfrage ist mehrdeutig: gemeint sein kann {}. Bitte sag, welches du meinst (z. B. „Durchschnitt von …“ oder „Median von …“).", names.join(" oder ")), "Intent-Erkennung (Grammatik), mehrdeutig, nichts ausgeführt".into()))
            }
            Outcome::Unique(name, i, w) => {
                let row = rec.row(i).clone();
                st.steps.push(format!("intent {name} via {how} (pattern {i}, weight {w}), form \"{}\"{}", u.form, if u.subs.is_empty() || how != "grammar after synonym mapping" { String::new() } else { format!(", synonyms {:?}", u.subs) }));
                if row.exec.starts_with("program:") {
                    if let Err(e) = validate(&row.contract, &u.nums) { st.steps.push(format!("{e}; not executed")); st.route = format!("2 intent {name}: contract"); 
                        return Some((format!("Die Anfrage passt zur Fähigkeit „{name}“, aber die Werte erfüllen deren Bedingung nicht ({e}). Ich rechne deshalb nicht."), "Intent-Erkennung, Vertrag verletzt".into())); }
                    let prog = program(&row.exec, &u.nums)?;
                    let p = formal::Program::parse(&prog)?;
                    let (Some((v, sql)), Some((c, _))) = (crocmonster::sqlexec::execute(&p), p.eval()) else { return None };
                    if v != c { st.steps.push("SQL and calculator disagree; not answered".into()); return None; }
                    st.route = format!("2 intent {name}"); st.steps.push(format!("contract {:?} holds; program: {prog}", row.contract)); st.steps.push(format!("sql: {}", sql.lines().last().unwrap_or("").chars().take(160).collect::<String>()));
                    if how != "context (previous request)" { mem.add_intent_map(&u.raw, &name, &format!("contract held; SQL = calculator ({prog})")); }
                    let mut note = String::new();
                    if name == "count_primes" && (u.form.contains("zwischen") || u.form.contains("between")) {
                        let (a, b) = (calc::evaluate(&u.nums[0]).and_then(|x| x.integer()), calc::evaluate(&u.nums[1]).and_then(|x| x.integer()));
                        if let (Some(a), Some(b)) = (a, b) { if let Some(e) = calc::func("primes", &[Q { num: a + 1, den: 1 }, Q { num: b - 1, den: 1 }]) { if e != v { note = format!(" (Grenzen eingeschlossen; ohne die Grenzen: {e})"); } } }
                    }
                    // TC-007G: a deterministic intent answer is an independent reading; it promotes a candidate template of this task
                    if let Some(sv) = self.sv.as_mut() { if sv.validate_with(task, v, &format!("native intent {name} ({prog})")) { st.steps.push("candidate template validated by this intent".into()); } }
                    return Some((format!("{}{note}", fmt_value(v, Some(&sql))), format!("Intent „{name}“ ({how}) → {prog} → RustedDuck (SQL)")));
                }
                // free-text intents: the slot is the request's own words after the matched prefix
                let slot = rec.text_slot(i, &u.form)?;
                let k = slot.split(' ').count();
                // the slot in the request's own spelling: from the first slot word on, with an article directly before it
                let words: Vec<&str> = q.split_whitespace().collect();
                let first = slot.split(' ').next().unwrap_or("");
                let mut at = words.iter().position(|w| w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric()) == first).unwrap_or(words.len().saturating_sub(k));
                if at > 0 && ["der", "die", "das", "den", "dem", "the"].contains(&words[at - 1].to_lowercase().as_str()) { at -= 1; }
                let text = words[at..].join(" ").trim_end_matches(['?', '.', '!']).to_string();
                match row.exec.as_str() {
                    "remember" if !text.is_empty() && text.len() <= 500 => {
                        let name_ = format!("user/{}", &blake3::hash(text.as_bytes()).to_hex()[..16]);
                        mem.add_fact(&name_, &text, "Nutzer", "", 3650).ok()?;
                        st.route = "2 intent remember".into();
                        Some((format!("Gemerkt: {text}"), "Intent „remember“ → persistenter Speicher (RustedDuck)".into()))
                    }
                    "recall" => {
                        let f = mem.search(&text, 3, 0.5);
                        st.route = "2 intent recall".into(); st.steps.push(format!("{} fact(s) for \"{text}\"", f.len()));
                        if f.is_empty() { return Some((format!("Zu „{text}“ habe ich nichts gespeichert."), "Intent „recall“ → Speicher (RustedDuck), kein Treffer".into())); }
                        Some((f.iter().map(|x| format!("- {} (Quelle: {}{})", x.text.trim(), x.source, if x.url.is_empty() { String::new() } else { format!(", {}", x.url) })).collect::<Vec<_>>().join("\n"), "Intent „recall“ → Speicher (RustedDuck)".into()))
                    }
                    "fact" if k <= 4 && !self.m.available() => {
                        // deterministic knowledge answer, contract: the article title must name exactly the asked entity
                        let lang = if q.contains(['ä', 'ö', 'ü', 'ß']) || u.form.starts_with("wer") || u.form.starts_with("was") { "de" } else { "en" };
                        let f = mem.search(&text, 1, 1.0).into_iter().next().or_else(|| {
                            let (title, body, url) = web::wikipedia(&text, lang)?;
                            let tw: std::collections::BTreeSet<String> = title.to_lowercase().split_whitespace().map(str::to_string).collect();
                            if !slot.split(' ').all(|w| tw.contains(w)) { return None; }
                            let name_ = format!("wiki/{lang}/{title}");
                            let _ = mem.add_fact(&name_, &body, "Wikipedia", &url, 30);
                            Some(crocmonster::memory::Fact { name: name_, text: body, source: "Wikipedia".into(), url, fetched: 0, score: 1.0 })
                        })?;
                        // about two sentences: cut at the first ". " after 200 characters (abbreviations such as "Hon." stay inside)
                        let two: String = match f.text.char_indices().skip(200).find(|&(i, _)| f.text[i..].starts_with(". ")) { Some((i, _)) => f.text[..=i].to_string(), None => f.text.clone() };
                        st.route = "2 intent knowledge".into();
                        Some((format!("{}\n\nQuelle: {} {}", two.trim(), f.source, f.url), "Intent „knowledge“ → Wissensspeicher/Wikipedia, ohne Modell".into()))
                    }
                    _ => None,
                }
            }
            Outcome::None => {
                if !self.m.available() { if let Some(r) = rec.suggest(&u.form) {
                    st.steps.push(format!("no grammar accepts \"{}\"; nearest example of {} (similarity only, nothing executed)", u.form, r.intent));
                    st.suggestion = Some((format!("Das kann ich so nicht sicher zuordnen. Meinst du eine Frage der Form „{}“? Bitte formuliere sie so, dann rechne ich exakt.", r.example), "Intent-Erkennung: Vorschlag, nichts ausgeführt".into()));
                } }
                None
            }
        }
    }

    /// Dictionary route: synonym, antonym, definition, translation, word form. Never calls the model.
    fn dictionary(&mut self, q: &str, st: &mut Stats) -> Option<(String, String)> {
        use crocmonster::lexicon::{members, parse_wiktionary, request, Kind};
        let r = request(q)?;
        let mem = self.mem.as_mut()?;
        st.route = "4 dictionary".into();
        let cap = |w: &str| { let mut c = w.chars(); c.next().map(|f| f.to_uppercase().chain(c).collect::<String>()).unwrap_or_default() };
        let mut cands = vec![r.term.clone(), cap(&r.term), r.term.to_lowercase()];
        cands.dedup();
        // fetch once per spelling and wiki; the marker rel "wikt:<lang>" records the attempt, also when nothing was found
        let mark = format!("wikt:{}", r.lang);
        if !mem.lex_all(&r.term).iter().any(|x| x.0 == mark) {
            for c in &cands {
                if let Some((raw, url)) = web::wikt_raw(c, &r.lang) {
                    let rels = parse_wiktionary(&raw, &r.lang);
                    if rels.is_empty() { continue; }
                    let src = format!("Wiktionary {url}");
                    let rows: Vec<(&str, &str, &str, &str)> = rels.iter().map(|(k, v)| (r.term.as_str(), k.as_str(), v.as_str(), src.as_str())).collect();
                    let _ = mem.add_lex(&rows);
                    st.steps.push(format!("Wiktionary ({c}): {} relations parsed and stored in RustedDuck", rels.len()));
                    break;
                }
            }
            let _ = mem.add_lex(&[(r.term.as_str(), mark.as_str(), "", "")]);
        } else { st.steps.push("lexicon in RustedDuck (no retrieval)".into()); }
        let all = mem.lex_all(&r.term);
        let pick = |rel: &str| all.iter().filter(|x| x.0 == rel).map(|x| (x.1.clone(), x.2.clone())).collect::<Vec<_>>();
        let (title, vals): (String, Vec<(String, String)>) = match &r.kind {
            Kind::Syn => { let mut v = pick("syn");
                let sets: Vec<(String, String)> = mem.lex(&r.term, "syn").into_iter().filter(|x| !v.contains(x)).collect();
                let src = sets.first().map(|x| x.1.clone()).unwrap_or_default();
                v.extend(members(&sets.into_iter().map(|x| x.0).collect::<Vec<_>>(), &r.term).into_iter().map(|m| (m, src.clone())));
                ("Synonyme".into(), v) }
            Kind::Ant => ("Gegenwörter".into(), pick("ant")),
            Kind::Def => ("Bedeutungen".into(), pick("def")),
            Kind::Tr(l) => (format!("Übersetzung ({l})"), pick(&format!("tr:{l}"))),
            Kind::Form(f) => { let fl = f.to_lowercase(); let mut v: Vec<(String, String)> = all.iter().filter(|x| x.0.starts_with("form:") && x.0.to_lowercase().contains(&fl))
                    .map(|x| (format!("{}: {}", x.0[5..].replace('_', " "), x.1), x.2.clone())).collect();
                if fl == "plural" { v.sort_by_key(|x| !x.0.starts_with("Nominativ")); }
                (if f.is_empty() { "Formen".into() } else { f.clone() }, v) }
        };
        let mut seen = std::collections::HashSet::new();
        let mut vals: Vec<(String, String)> = vals.into_iter().filter(|x| !x.0.is_empty() && seen.insert(x.0.to_lowercase())).take(15).collect();
        if matches!(r.kind, Kind::Syn | Kind::Ant | Kind::Tr(_)) { vals.sort_by_key(|x| x.0.split_whitespace().count() > 1); } // single words first (stable)
        if vals.is_empty() {
            return Some((format!("Zu „{}“ habe ich im Wörterbuch keinen Eintrag ({title}) gefunden. Ich rate nicht.", r.term), "Wörterbuch: kein Eintrag".into()));
        }
        let mut srcs: Vec<String> = vals.iter().map(|x| x.1.clone()).filter(|x| !x.is_empty()).collect(); srcs.sort(); srcs.dedup();
        let body = match &r.kind {
            Kind::Syn | Kind::Ant | Kind::Tr(_) => format!("**{}**{}", vals[0].0, if vals.len() > 1 { format!("\nweitere: {}", vals[1..].iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")) } else { String::new() }),
            _ => vals.iter().enumerate().map(|(i, x)| if matches!(r.kind, Kind::Def) { format!("{}. {}", i + 1, x.0) } else { x.0.clone() }).collect::<Vec<_>>().join("\n"),
        };
        Some((format!("{title} zu **{}**:\n{body}\n\nQuelle: {}", r.term, srcs.join("; ")), "Wörterbuch (lexikalische Relationen in RustedDuck)".into()))
    }

    /// Instruction block state: in memory, else restored from a persisted file whose manifest (weights, tokenizer, exact
    /// tokens, binaries, context arguments, format) matches, else computed once and persisted (statecache.rs, RustedDuck).
    fn block(&mut self, toks: &[i32], st: &mut Stats) {
        if self.m.has_snap(toks) { return; }
        if let (Some(sc), Some((w, t, b, e))) = (self.sc.as_mut(), self.base.as_ref()) {
            let man = Manifest { weights: w.clone(), tokenizer: t.clone(), tokens: toks.iter().map(|&x| x as u32).collect(), backend: b.clone(), exec: e.clone(), format: "cm_state_seq_v1".into() };
            if let Ok(Some(en)) = sc.lookup(&man) {
                if let Ok(bytes) = sc.load(&en.file) {
                    let t0 = std::time::Instant::now();
                    if self.m.set_state(&bytes[8..], toks) { st.steps.push(format!("state restored from disk ({} tok, {:.0} ms)", toks.len(), t0.elapsed().as_secs_f64() * 1e3)); return; }
                }
            }
            let t0 = std::time::Instant::now();
            if let Ok(s) = self.m.keep(toks) {
                st.steps.push(format!("block computed ({} tok, {:.0} ms)", toks.len(), t0.elapsed().as_secs_f64() * 1e3));
                let ms = t0.elapsed().as_millis() as u64;
                // admission: a state cheaper to recompute than CROC_STATE_MIN_MS (default 1000 ms) is not persisted
                let min_ms = std::env::var("CROC_STATE_MIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000u64);
                if ms >= min_ms {
                    let file = format!("cm-{}.state", &man.key()[..16]);
                    let mut data = STATE_HEADER.to_vec(); data.extend(&s);
                    if let Ok(w) = sc.store(&file, &data) {
                        st.steps.push(format!("state persisted as {} shared blocks, {} new ({:.1} of {:.1} MB written)", w.blocks, w.new_blocks, w.new_bytes as f64 / 1e6, w.total as f64 / 1e6));
                        let _ = sc.record(&man, &file, &format!("ms={ms}")); let _ = sc.prune();
                    }
                } else { st.steps.push(format!("state not persisted ({ms} ms < {min_ms} ms to recompute)")); }
            }
        } else { let _ = self.m.keep(toks); }
    }
    /// Model identity: weights, tokenizer, binary, engine/router settings. Greedy decoding is deterministic, so this plus the exact
    /// model input determines the output.
    fn identity(&self) -> Option<blake3::Hasher> {
        let (w, t, b, e) = self.base.as_ref()?;
        let mut h = blake3::Hasher::new();
        for x in [w, t, b, e] { h.update(x.as_bytes()); h.update(b"\0"); }
            let mut env: Vec<(String, String)> = std::env::vars().filter(|(k, _)| (k.starts_with("ENG_") || k.starts_with("CROC_")) && !k.ends_with("DIR") && !["CROC_KEY", "CROC_DATA", "CROC_BIND", "CROC_DEADLINE_S", "CROC_MAX_CALLS"].contains(&k.as_str())).collect();
        env.sort();
        for (k, v) in env { h.update(format!("{k}={v}\0").as_bytes()); }
        Some(h)
    }
    /// One model call: optional system block (state reused/persisted), user text, no reasoning unless `think`.
    fn ask(&mut self, sys: Option<&str>, persist: bool, user: &str, think: bool, max: usize, grammar: Option<&str>, st: &mut Stats) -> (String, llm::Use) {
        // language metadata to the model (input side only): the output language is stated when the text does not determine it
        let with = st.lang.as_ref().and_then(crocmonster::input::instruction).filter(|_| grammar.is_none()).map(|i| format!("{user}\n{i}"));
        let user = with.as_deref().unwrap_or(user);
        let sys_toks = sys.map(|s| self.m.encode(&format!("<|im_start|>system\n{s}<|im_end|>\n"))).unwrap_or_default();
        let mut toks = sys_toks.clone();
        toks.extend(self.m.encode(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{}", if think { "<think>\n" } else { "<think>\n\n</think>\n\n" })));
        let g = grammar.is_some();
        if self.live.gone { return (String::new(), llm::Use::default()); }
        // canonical call key: the exact token sequence and decoding parameters under the model identity. Looked up before any
        // state preparation (system block restore/persist). A hit returns text and the complete execution record (token counts,
        // confidence), so callers decide exactly as after a fresh run.
        let want_conf = std::mem::take(&mut self.conf_next);
        let call = self.identity().map(|mut h| {
            h.update(format!("{max}\0{grammar:?}\0{think}\0{want_conf}\0").as_bytes());
            for t in &toks { h.update(&t.to_le_bytes()); }
            format!("call-v2-{}", h.finalize().to_hex())
        });
        if let (Some(k), Some(mem)) = (call.as_ref(), self.mem.as_mut()) {
            if let Some((txt, u)) = mem.stored(k).and_then(|e| parse_call(&e)) {
                st.steps.push("identical model input: stored model output and execution record reused, no model call".into());
                st.calls_reused += 1;
                self.live.sent = 0; self.live.delta(&txt);
                if g { eprintln!("crocmind-formal (reused): {}", txt.replace('\n', " ⏎ ")); }
                return (txt.trim_end_matches([';', '\n']).to_string(), u);
            }
        }
        if persist && !sys_toks.is_empty() { self.block(&sys_toks, st); }
        if self.bud.calls >= self.bud.max_calls || self.bud.late() { self.bud.hit = true; return (String::new(), llm::Use::default()); }
        self.bud.calls += 1;
        self.live.sent = 0;
        self.m.deadline = self.bud.deadline; self.m.want_conf = want_conf;
        // the model is lent to this generation; between tokens the same thread answers queued requests on the cheap lane
        let mut m = self.m.lend();
        let r = m.generate(&toks, max, grammar, &mut |t: &str| { self.poll_cheap(); let (live, bud) = (&mut self.live, &mut self.bud); live.delta(t); if bud.late() { bud.hit = true; } live.gone || bud.hit || (g && t.lines().last().is_some_and(|l| l.trim_start().starts_with("answer")) && (t.ends_with('\n') || t.ends_with(';'))) });
        self.m = m;
        let r_failed = r.is_err();
        let (txt, u) = r.unwrap_or_default();
        // admit only complete, time-independent generations; a reasoning call only when it needs no continuation state
        let cut = self.bud.hit || self.live.gone || self.bud.late() || r_failed;
        if admit_call(&txt, cut, think) { if let (Some(k), Some(mem)) = (call.as_ref(), self.mem.as_mut()) { mem.add_answer(k, &call_entry(&txt, &u), "model", "call"); } }
        if g { eprintln!("crocmind-formal: {}", txt.replace('\n', " ⏎ ")); }
        st.add(&u);
        (txt.trim_end_matches([';', '\n']).to_string(), u)
    }
    /// Bounded reasoning: at most `budget` thinking tokens, then the reasoning is closed and the answer follows (≤ 192 tokens).
    fn think(&mut self, user: &str, sys: Option<&str>, budget: usize, st: &mut Stats) -> String {
        self.live.status("Denke nach (begrenzt) …"); self.live.kind = Some("thinking");
        let (t1, _) = self.ask(sys, false, user, true, budget, None, st);
        self.live.kind = Some("content");
        if let Some((_, a)) = t1.split_once("</think>") { if !a.trim().is_empty() { return a.trim().to_string(); } }
        let mut toks = self.m.hist.clone();
        if !t1.contains("</think>") { toks.extend(self.m.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n")); }
        self.live.sent = 0;
        if self.bud.late() { self.bud.hit = true; return String::new(); }
        self.m.deadline = self.bud.deadline; self.m.want_conf = false;
        let mut m = self.m.lend();
        let (a, u) = m.generate(&toks, 192, None, &mut |t| { self.poll_cheap(); let (live, bud) = (&mut self.live, &mut self.bud); live.delta(t); if bud.late() { bud.hit = true; } live.gone || bud.hit }).unwrap_or_default();
        self.m = m;
        self.live.kind = None;
        st.add(&u);
        a.trim().to_string()
    }

    fn chat(&mut self, msgs: &[(String, String)], max_tokens: usize) -> (String, String, Stats) {
        self.chat_lane(msgs, max_tokens, false).expect("the full lane always answers")
    }
    /// `cheap`: only the routes without a model step (0 memo … 4 dictionary); None when the request needs more.
    fn chat_lane(&mut self, msgs: &[(String, String)], max_tokens: usize, cheap: bool) -> Option<(String, String, Stats)> {
        let mut st = Stats::default();
        let q = msgs.iter().rev().find(|m| m.0 == "user").map(|m| m.1.clone()).unwrap_or_default();
        if !self.router {
            if cheap { return None; }
            st.route = "baseline: model with reasoning".into();
            let prompt: String = msgs.iter().map(|(r, c)| format!("<|im_start|>{r}\n{c}<|im_end|>\n")).collect::<String>() + "<|im_start|>assistant\n<think>\n";
            let toks = self.m.encode(&prompt);
            let (t, u) = self.m.generate(&toks, max_tokens, None, &mut |_| false).unwrap_or_default();
            if cheap { return None; }
            st.add(&u);
            let a = t.split_once("</think>").map(|x| x.1.trim().to_string()).unwrap_or_else(|| t.trim().to_string());
            return Some((a, String::new(), st));
        }
        // shared preprocessing (src/ling.rs): the model sees the original except for removals that cannot change meaning
        // (filler interjections, whitespace) and only when every protected token survives; the memo key below is over this
        // exact model input, so two requests share an answer only when the model input is identical
        let (mq, removed) = if crocmonster::ling::enabled("model") { crocmonster::ling::model_input(&q) } else { (q.clone(), vec![]) };
        let owned: Vec<(String, String)>;
        let msgs = if removed.is_empty() { msgs } else {
            st.steps.push(format!("input: removed fillers {removed:?} (protected tokens unchanged)"));
            let i = msgs.iter().rposition(|m| m.0 == "user").unwrap();
            owned = msgs.iter().enumerate().map(|(k, m)| if k == i { (m.0.clone(), mq.clone()) } else { m.clone() }).collect();
            &owned[..]
        };
        let q = if removed.is_empty() { q } else { mq };
        self.bud = Budget::new();
        // shared input step (src/input.rs): original kept, NFC, source/processing/output language. Fallback output language:
        // the previous user message's reliably detected language, else CROC_LANG, else German
        let prev = msgs.iter().rev().filter(|m| m.0 == "user").nth(1).map(|m| crocmonster::input::detect(&m.1).0).filter(|l| l != "und");
        let inp = crocmonster::input::prepare(&q, &prev.or_else(|| std::env::var("CROC_LANG").ok()).unwrap_or_else(|| "de".into()));
        st.steps.push(format!("language: source {} ({:.2}{}), processing {}, output {}{}", inp.meta.source_language, inp.meta.source_confidence,
            inp.meta.mixed_with.as_ref().map(|m| format!(", mixed with {m}")).unwrap_or_default(), inp.meta.processing_language, inp.meta.output_language, if inp.meta.output_explicit { " (requested)" } else { "" }));
        DEC.with(|d| d.set(crocmonster::input::decimal(&inp.meta.output_language)));
        st.lang = Some(inp.meta);
        // exact answer memo key: greedy decoding is deterministic, so weights, tokenizer, binary, engine/router settings and the
        // complete messages determine a model answer; any change of these inputs gives another key (never a stale answer)
        self.memo = self.identity().map(|mut h| {
            for (r, c) in msgs { h.update(format!("{r}\x1f{c}\x1e").as_bytes()); }
            format!("answer-v1-{}", h.finalize().to_hex())
        });
        // durable conversation identity (TC-008B §9): the client's conversation id, else one per request; identical opening
        // messages of different conversations are not one conversation
        let conv = self.conv.take().unwrap_or_else(|| blake3::hash(format!("{:?}{}", std::time::SystemTime::now(), std::process::id()).as_bytes()).to_hex()[..16].to_string());
        let (mut a, mut src) = if cheap { match self.route_cheap(msgs, &q, &mut st) { Ok(r) => r, Err(_) => { self.conv = Some(conv); return None; } } }
                               else { self.route(msgs, &q, &mut st) };
        if let Some(mem) = self.mem.as_mut() { mem.add_turn(&conv, "user", &q); }
        if self.bud.hit { st.steps.push(format!("budget exhausted ({} model calls, deadline)", self.bud.calls));
            a = "Das Rechenbudget dieser Anfrage ist erschöpft; ich gebe keine ungeprüfte Teilantwort.".into(); src = "Abbruch: Budget".into(); st.route = format!("{}: budget", st.route); }
        else if !self.live.gone && ["5 document", "6 formulation", "6 model without reasoning", "6 bounded reasoning"].contains(&st.route.as_str()) {
            if let (Some(k), Some(mem)) = (self.memo.clone(), self.mem.as_mut()) { mem.add_answer(&k, &a, &src, &st.route); }
        }
        if let Some(mem) = self.mem.as_mut() { mem.add_turn(&conv, "assistant", &a); }
        Some((a, src, st))
    }

    fn route(&mut self, msgs: &[(String, String)], q: &str, st: &mut Stats) -> (String, String) {
        let Pre { task, low, nums, found } = match self.route_cheap(msgs, q, st) { Ok(r) => return r, Err(p) => p };
        self.route_model(msgs, q, st, task, low, nums, found)
    }
    /// Routes 0–4: no model step; Err carries the canonical request for the routes that follow.
    fn route_cheap(&mut self, msgs: &[(String, String)], q: &str, st: &mut Stats) -> Result<(String, String), Pre> {
        // canonical request: number words -> digits (lexicon), used by the deterministic routes
        let lex_num = self.mem.as_mut().map(|m| m.lexicon("number")).unwrap_or_default();
        let canon: String = q.split_inclusive(|c: char| c.is_whitespace() || ",.?!;:".contains(c)).map(|w| {
            let core = w.trim_end_matches(|c: char| c.is_whitespace() || ",.?!;:".contains(c));
            lex_num.iter().find(|(p, _)| *p == core.to_lowercase()).map(|(_, d)| format!("{d}{}", &w[core.len()..])).unwrap_or_else(|| w.to_string()) }).collect();
        let task = cut(&canon);
        // the word-problem route keeps the indefinite article ("ein Liter kostet", "eine Wanne"): it is not a quantity there
        let task_w = cut(&q.split_inclusive(|c: char| c.is_whitespace() || ",.?!;:".contains(c)).map(|w| {
            let core = w.trim_end_matches(|c: char| c.is_whitespace() || ",.?!;:".contains(c)); let lc = core.to_lowercase();
            if lc.starts_with("ein") { return w.to_string(); }
            lex_num.iter().find(|(p, _)| *p == lc).map(|(_, d)| format!("{d}{}", &w[core.len()..])).unwrap_or_else(|| w.to_string()) }).collect::<String>());
        let low = task.to_lowercase();
        // 0 stored answer: identical inputs (weights, settings, messages) gave this model answer before; a lookup, before any processing
        if let (Some(k), Some(mem)) = (self.memo.clone(), self.mem.as_mut()) {
            if let Some((a, src, r)) = mem.answer(&k, q) { st.route = format!("memo ({r})"); st.steps.push("identical request with identical model and settings: stored answer reused".into());
                return Ok((a, format!("{src}; wiederverwendet ohne Modellaufruf"))); }
        }
        // 1 verified capability
        if let Some(sv) = self.sv.as_mut() {
            if task.chars().any(|c| c.is_ascii_digit()) { if let Some(v) = sv.lookup(&task) {
                st.route = "1 capability".into(); st.steps.push(format!("sql: {}", sv.last_sql.clone().unwrap_or_default().chars().take(160).collect::<String>()));
                return Ok((fmt_value(v, sv.last_sql.as_deref()), "geprüfte gespeicherte Fähigkeit, berechnet in RustedDuck (SQL)".into())); } }
        }
        // 2 exact expression: the request is an arithmetic expression after a question prefix ("Was ist (3/4 + 5/6) * 12?");
        // exact rational arithmetic, cross-checked in RustedDuck SQL
        if self.numlex.is_none() { self.numlex = Some(crocmonster::numread::Lex::new(&self.mem.as_mut().map(|m| m.intents()).unwrap_or_else(crocmonster::intent::seed))); }
        // synonym source of the reader: the imported synonym sets (croc_lexicon "syn", e.g. OpenThesaurus)
        let reading = { let lex = self.numlex.as_ref().unwrap();
            match self.mem.as_mut() { Some(m) => expression(&task, lex, &mut |w: &str| m.lex(w, "syn").into_iter().flat_map(|x| x.0.split(';').map(|p| p.trim().to_string()).collect::<Vec<_>>()).collect()),
                                      None => expression(&task, lex, &mut |_: &str| Vec::new()) } };
        if let crocmonster::numread::Reading::Ambiguous(rs) = &reading {
            st.route = "2 exact expression: ambiguous".into(); st.steps.push(format!("{} readings with different values", rs.len()));
            let en = st.lang.as_ref().is_some_and(|m| m.output_language == "en");
            let list: Vec<String> = rs.iter().map(|(e, v)| format!("{e} = {}", fmt_value(*v, None))).collect();
            return Ok((format!("{} {}", if en { "This can be read in more than one way:" } else { "Das ist mehrdeutig:" }, list.join(if en { " or " } else { " oder " })), if en { "exact readings, no choice made: which one is meant?".into() } else { "exakte Lesarten, keine stille Auswahl: welche ist gemeint?".into() }));
        }
        if let crocmonster::numread::Reading::Exact(expr) = reading {
            if let Some(p) = formal::Program::parse(&format!("answer = {expr}")) {
                if let (Some((v, sql)), Some((c, _))) = (crocmonster::sqlexec::execute(&p), p.eval()) { if v == c {
                    st.route = "2 exact expression".into(); st.steps.push(format!("expression: {expr}"));
                    return Ok((fmt_value(v, Some(&sql)), format!("exakte Arithmetik ({expr}) → RustedDuck (SQL)")));
                } }
            }
        }
        // 2 native intents (grammar DFA, typed slots, contracts), before the operation dictionary
        if let Some(r) = self.intent(msgs, &task, q, st) { return Ok(r); }
        // 2 typed word problem: quantities, units, rates and signs composed into one program (word.rs); no model call
        match crocmonster::word::solve(&task_w) {
            crocmonster::word::Outcome::Unique(w) => if let Some(p) = formal::Program::parse(&w.program) {
                if let (Some((v, sql)), Some((c, _))) = (crocmonster::sqlexec::execute(&p), p.eval()) {
                    let uc = crocmonster::units::check(&task_w, &p);
                    if v == c && v == w.value && uc != crocmonster::units::Verdict::Inconsistent {
                        st.route = "2 word problem".into();
                        st.steps.push(format!("one well-typed reading; program: {}", w.program.replace('\n', "; ")));
                        st.steps.push(format!("units {uc:?}; sql: {}", sql.lines().last().unwrap_or("").chars().take(160).collect::<String>()));
                        if let Some(sv) = self.sv.as_mut() { if sv.validate_with(&task, v, "typed word composition") { st.steps.push("candidate template validated by the typed reading".into()); } }
                        return Ok((format!("{} {}", fmt_value(v, Some(&sql)), w.unit), format!("Typisierte Zusammensetzung ({}) → RustedDuck (SQL)", w.program.replace('\n', "; "))));
                    }
                    st.steps.push(format!("typed reading rejected (sql {v}, calc {c}, units {uc:?})"));
                }
            },
            crocmonster::word::Outcome::Ambiguous(c) => {
                st.steps.push(format!("{} well-typed readings with different values ({}); not executed", c.len(), c.iter().map(|x| x.1.to_string()).collect::<Vec<_>>().join(", ")));
                if !self.m.available() { st.route = "2 word problem: ambiguous".into();
                    return Ok((format!("Die Aufgabe lässt mehrere Lesarten mit passenden Einheiten zu (Ergebnisse {}). Welche Größe ist gemeint?", c.iter().map(|x| x.1.to_string()).collect::<Vec<_>>().join(", ")), "Typisierte Zusammensetzung: mehrdeutig".into())); }
            }
            crocmonster::word::Outcome::None => {}
        }
        // 2 operation dictionary: one operation term, matching number of arguments, no further arithmetic in the request
        let ops: Vec<(String, String)> = self.mem.as_mut().map(|m| m.lexicon("operation")).unwrap_or_default();
        let found: std::collections::BTreeSet<&str> = ops.iter().filter(|(p, _)| low.contains(p.as_str())).map(|(_, o)| o.as_str()).collect();
        let nums = formal::number_spans(&task).into_iter().map(|(a, b)| task[a..b].replace(',', ".")).collect::<Vec<_>>();

        let rest = ops.iter().fold(low.clone(), |t, (p, _)| t.replace(p.as_str(), " ")); // "quersumme" is not "summe"
        if found.len() == 1 && !MORE.iter().any(|w| rest.contains(w)) && task.split_whitespace().count() <= 30 {
            let op = *found.iter().next().unwrap();
            let fits = match op { "primes" => nums.len() == 2, "digitsum" => nums.len() == 1, "next" => nums.len() >= 3, _ => nums.len() >= 2 };
            if fits {
                let prog = format!("answer = {op}({})", nums.join(", "));
                if let Some(p) = formal::Program::parse(&prog) {
                    if let (Some((v, sql)), Some((c, _))) = (crocmonster::sqlexec::execute(&p), p.eval()) { if v == c {
                        st.route = if op == "next" { "2 operation dictionary: exact sequence fit".into() } else { "2 operation dictionary".into() }; st.steps.push(format!("program: {prog}")); st.steps.push(format!("sql: {}", sql.lines().last().unwrap_or("").chars().take(160).collect::<String>()));
                        let mut note = String::new();
                        if op == "primes" && (low.contains("zwischen") || low.contains("between")) { // endpoints: report the exclusive count too when it differs
                            let (a, b) = (calc::evaluate(&nums[0]).and_then(|x| x.integer()), calc::evaluate(&nums[1]).and_then(|x| x.integer()));
                            if let (Some(a), Some(b)) = (a, b) { if let Some(e) = calc::func("primes", &[Q { num: a + 1, den: 1 }, Q { num: b - 1, den: 1 }]) { if e != v { note = format!(" (Grenzen eingeschlossen; ohne die Grenzen: {e})"); } } }
                        }
                        return Ok((format!("{}{note}", fmt_value(v, Some(&sql))), format!("Operationswörterbuch → {prog} → RustedDuck (SQL)")));
                    } }
                }
            }
        }
        // 4 dictionary (before any model step): lexical relations from RustedDuck, Wiktionary fetched once per word and stored
        if let Some(r) = self.dictionary(q, st) { return Ok(r); }
        Err(Pre { task, low, nums, found: !found.is_empty() })
    }
    #[allow(clippy::too_many_arguments)]
    fn route_model(&mut self, msgs: &[(String, String)], q: &str, st: &mut Stats, task: String, low: String, nums: Vec<String>, found: bool) -> (String, String) {
        // 3 formalization under a grammar when the request carries a computational signal
        let words = ["wie viel", "wieviel", "how many", "how much", "berechne", "rechne", "calculate", "compute", "uhr", "minuten", "stunden", "durchschnitt", "average", "kostet", "cost"];
        let signal = nums.len() >= 2 || found || (nums.len() == 1 && (words.iter().any(|w| low.contains(w)) || MORE.iter().any(|w| low.contains(w))));
        // knowledge before formalization (TC-008 §4): stored facts that match a request with at most one number answer it from the
        // knowledge store; formalizing "Wie viele Einwohner hat Berlin 2024?" would spend two model calls first
        let facts0: Vec<crocmonster::memory::Fact> = self.mem.as_mut().map(|m| m.search(q, 6, 0.5)).unwrap_or_default().into_iter().take(3).collect();
        let signal = signal && (facts0.is_empty() || nums.len() >= 2);
        // a long input (a document or a long conversation) is read through retrieval and the compiled context, never formalized
        // as a whole: its numbers are content, not the operands of the question (TC-008 §4, context before formalization)
        let signal = signal && q.len() <= 2400;
        let factual = ["wer ", "was ", "wann ", "wo ", "welche", "wie viele", "wie hoch", "wie groß", "who ", "what ", "when ", "where ", "which ", "how many", "how tall", "how big"].iter().any(|w| format!("{} ", q.to_lowercase()).contains(w));
        if signal && self.sv.is_some() && self.m.available() {
            self.live.status("Übersetze die Aufgabe in ein Rechenprogramm (RustedDuck rechnet exakt) …");
            let mut sv = self.sv.take().unwrap();
            let (v, src) = sv.answer(&task, &mut |p| { let block = p.strip_prefix(task.as_str()).unwrap_or(p).trim_start().to_string(); let g = (std::env::var("CROC_GRAMMAR").as_deref() != Ok("0")).then_some(GRAMMAR); self.ask(Some(&block), true, &task, false, 160, g, st).0 });
            let sql = sv.last_sql.clone();
            self.sv = Some(sv);
            match (v, &src) {
                (Some(v), _) => { st.route = "3 formalization".into(); st.steps.push(format!("sql: {}", sql.clone().unwrap_or_default().lines().last().unwrap_or("").chars().take(160).collect::<String>()));
                    return (fmt_value(v, sql.as_deref()), format!("zwei unabhängige Programme ({src:?}), ausgeführt in RustedDuck (SQL)")); }
                (None, Source::Abstain { calls }) if *calls >= 2 => { st.route = "3 formalization: abstain".into();
                    return ("Keine geprüfte Lösung: die Aufgabe ließ sich nicht in zwei übereinstimmende, in RustedDuck ausführbare Rechenprogramme übersetzen. Ich antworte deshalb nicht mit einer ungeprüften Zahl.".into(), format!("{src:?}")); }
                _ => st.steps.push("no computing program: not a calculation".into()),
            }
        }
        // without weights the knowledge routes still answer, extractively: the stored or fetched text itself, with its source
        if !self.m.available() {
            let kw0: Vec<String> = web_words(q);
            // a verbatim excerpt answers only plain look-ups: a calculation, a negation or a condition would be dropped by the
            // keyword excerpt ("Was ist nicht 3+4?", "Wenn x gleich 3 ist, ...") and the answer would not be the one asked for; a new
            // keyword fetch also needs a question without digits ("Was ist ein Drittel von 9?" fetched the article on 3)
            let lq = format!(" {} ", q.to_lowercase());
            let plain = !signal && context::negations(q).is_empty() && ![" wenn ", " falls ", " sofern ", " if ", " unless "].iter().any(|w| lq.contains(w));
            let facts0: Vec<crocmonster::memory::Fact> = if plain { facts0 } else { Vec::new() };
            let wl = wiki_lang(st, q);
            let fetched = (plain && !q.chars().any(|c| c.is_ascii_digit()) && facts0.is_empty() && factual && !kw0.is_empty() && msgs.len() == 1).then(|| acquire(&kw0.join(" "), wl, &mut st.steps)).flatten().map(|f| {
                if let Some(m) = self.mem.as_mut() { let _ = m.add_fact(&f.name, &f.text, &f.source, &f.url, 30); }
                f });
            if let Some(f) = facts0.first().cloned().or(fetched) {
                st.route = if facts0.is_empty() { "6 web retrieval (extractive)".into() } else { "5 knowledge store (extractive)".into() };
                // a new source joins the knowledge graph (paragraph segments, lexical map); its nearest segments answer
                // (a stored one is retrieved the same way: repeating a document adds no version)
                let seg = self.kb.as_mut().and_then(|kb| kb.retrieve(&f.name, f.text.as_bytes(), q, 2).ok())
                    .map(|h| h.into_iter().map(|(_, b)| String::from_utf8_lossy(&b).trim().to_string()).collect::<Vec<_>>().join(" … ")).filter(|x| !x.is_empty());
                // the search lead (first block) is the answer the search gave; lexical segments of the full page answer only a
                // source without a lead ("wie hoch" matched "400 m hoch" in a geology paragraph, not "689 m" in the lead)
                let lead = f.text.split("\n\n").next().map(str::trim).filter(|x| x.len() > 40).map(String::from);
                if seg.is_some() { st.steps.push(format!("knowledge graph: {} document segments; answer from {}", if facts0.is_empty() { "new" } else { "stored" }, if lead.is_some() { "search lead" } else { "nearest segments" })); }
                return (format!("{}\n\nQuelle: {} {}", lead.or(seg).unwrap_or_else(|| excerpt(&f.text, &kw0)), f.source, f.url), "Wissensspeicher / Web-Quelle, wörtlicher Auszug ohne Modell".into());
            }
            if let Some(r) = st.suggestion.take() { st.route = "2 intent: suggestion".into(); return r; }
            st.route = "no model".into(); return (NO_MODEL.into(), String::new());
        }
        // context: conversation history + long inputs, compiled with the real tokenizer (CogC port) when they exceed the budget
        let count = |s: &str| self.m.count(s);
        // retrieval before compression: fragments of the supplied text (earlier messages, paragraphs of a long request) are first
        // selected without the tokenizer, from the document index in RustedDuck when this text was indexed before (knowledge
        // store + lexical atlas, content-addressed by the text digest), else by term overlap with the question; only the
        // selected fragments are tokenized and handed to the context compiler
        let long = q.len() > 2400; // ≈ 600 tokens, estimated from bytes instead of tokenizing the whole request
        let question = if long { q.rsplit_once(['\n']).map(|x| x.1.to_string()).unwrap_or_else(|| q.to_string()) } else { q.to_string() };
        let mut frags: Vec<(String, &str, String)> = Vec::new();
        for (i, (r, c)) in msgs.iter().enumerate().take(msgs.len().saturating_sub(1)) { frags.push((format!("m{i}"), if r == "user" { "history" } else { "observation" }, c.clone())); }
        if long { for (i, p) in q.split("\n\n").enumerate() { if !p.trim().is_empty() { frags.push((format!("p{i}"), "supporting", p.to_string())); } } }
        let bytes: usize = frags.iter().map(|f| f.2.len()).sum();
        if bytes > 1600 {
            let n0 = frags.len();
            let text = frags.iter().map(|f| f.2.as_str()).collect::<Vec<_>>().join("\n\n") + "\n\n";
            let name = format!("req/{}", &blake3::hash(text.as_bytes()).to_hex()[..16]);
            match self.kb.as_mut().map(|kb| kb.retrieve(&name, text.as_bytes(), &question, 6)) {
                Some(Ok(hits)) if !hits.is_empty() => {
                    st.steps.push(format!("retrieval: {} of {n0} fragments from the knowledge store (RustedDuck segments, lexical atlas), the rest not tokenized", hits.len()));
                    frags = hits.into_iter().map(|(r, b)| (format!("b{}", r.start), "supporting", String::from_utf8_lossy(&b).into_owned())).collect();
                }
                other => {
                    if let Some(Err(e)) = other { st.steps.push(format!("knowledge store: {e:?}")); }
                    let qk = context::keywords(&question);
                    frags = frags.into_iter().enumerate().filter(|(i, f)| *i + 2 >= n0 || !context::keywords(&f.2).is_disjoint(&qk)).map(|(_, f)| f).collect();
                    st.steps.push(format!("retrieval: {} of {n0} fragments selected by term overlap before tokenizing", frags.len()));
                }
            }
        }
        let mut units: Vec<context::Unit> = frags.iter().map(|(id, kind, t)| context::Unit::new(id, kind, t)).collect();
        units.push(context::Unit::new("q", "question", &question));
        let units = context::split_long(units, 150, &count);
        let mut sys_ctx: Option<String> = None;
        let mut doc = long; // the request carries a document or a long conversation: the answer is to be read, not reasoned
        let dict: Vec<context::Entry> = self.mem.as_mut().map(|m| m.lexicon("abbreviation")).unwrap_or_default().into_iter().map(|(p, c)| context::Entry { phrase: p, canon: c }).collect();
        let src_tok: usize = units.iter().map(|u| count(&u.text)).sum();
        let procs: Vec<context::Procedure> = self.sv.as_mut().map(|v| v.procedures()).unwrap_or_default(); // TC-008B §6: verified capabilities only
        if units.len() > 1 && src_tok > 400 {
            let (body, r) = context::compile(&question, units.clone(), &procs, &dict, 400, &count);
            st.steps.push(format!("context compiled: {} -> {} tokens, {} units kept, {} duplicates, left out (budget/shortened) {:?}, substitutions {:?} (-{} tok), fidelity {}, exact/near duplicates {}/{}, contradictions kept {}, procedure {:?}", r.source_tokens, r.compiled_tokens, r.kept_units, r.dup_removed, r.expandable, r.substitutions, r.substitution_saved, r.fidelity_ok, r.exact_dups, r.near_merged, r.contradictions_kept, r.procedure));
            doc = true;
            if r.fidelity_ok { sys_ctx = Some(format!("Verdichteter Gesprächskontext (Quellen in eckigen Klammern):\n{body}")); }
        } else if units.len() > 1 {
            // below the compile budget the selected units are the context as they are: the retrieved fragments of a long input,
            // else the earlier messages (TC-008 §4: the context reaches the model also when no compilation is needed)
            sys_ctx = Some(if long { units.iter().filter(|u| u.kind != "question").map(|u| u.text.as_str()).collect::<Vec<_>>().join("\n\n") }
                           else { msgs[..msgs.len() - 1].iter().map(|(r, c)| format!("{r}: {c}")).collect::<Vec<_>>().join("\n") });
        }
        // 5 knowledge store
        let kw: Vec<String> = web_words(&question);
        let facts: Vec<crocmonster::memory::Fact> = if long { self.mem.as_mut().map(|m| m.search(&question, 6, 0.5)).unwrap_or_default().into_iter().take(3).collect() } else { facts0.clone() };
        let answer_with = |s: &mut St, facts: &[crocmonster::memory::Fact], st: &mut Stats, how: &str| -> (String, String) {
            // facts translated into zh at import (translate-facts) are read in zh; the model answers in the output language
            let texts: Vec<String> = facts.iter().map(|f| s.mem.as_mut().and_then(|m| m.translation(&f.name, "zh")).unwrap_or_else(|| f.text.clone())).collect();
            if texts.iter().zip(facts).any(|(t, f)| *t != f.text) {
                if let Some(m) = st.lang.as_mut() { m.processing_language = "zh".into(); }
                st.steps.push("facts read in zh (stored translation)".into());
            }
            let mut us: Vec<context::Unit> = facts.iter().zip(&texts).enumerate().map(|(i, (f, t))| context::Unit::new(&format!("F{} {}", i + 1, f.source), "fact", t)).collect();
            us.push(context::Unit::new("q", "question", &question));
            let (body, r) = context::compile(&question, us, &procs, &dict, 500, &|x: &str| s.m.count(x));
            st.steps.push(format!("facts compiled: {} -> {} tokens, duplicates exact {} / near {}, contradictions kept {}, procedure {:?}", r.source_tokens, r.compiled_tokens, r.exact_dups, r.near_merged, r.contradictions_kept, r.procedure));
            let sys = format!("Beantworte die Frage knapp und nur anhand dieser Fakten.{}\n{body}", sys_ctx.as_ref().map(|c| format!("\n{c}")).unwrap_or_default());
            s.live.status("Formuliere die Antwort aus den Fakten …"); s.live.kind = Some("content");
            let (a, _) = s.ask(Some(&sys), false, &question, false, 160, None, st);
            s.live.kind = None;
            let srcs: Vec<String> = facts.iter().map(|f| format!("{} {}", f.source, f.url)).collect();
            (format!("{a}\n\nQuelle: {}", srcs.join("; ")), how.to_string())
        };
        if !facts.is_empty() { st.route = "5 knowledge store".into(); return answer_with(self, &facts, st, "Wissensspeicher (RustedDuck) + Modell ohne Denken"); }
        // 5 document: read the answer from the compiled context without reasoning; every number in the answer must occur in the
        // supplied text (exact grounding check), else the bounded-reasoning route below runs with the same context
        if let (true, Some(ctx)) = (doc, sys_ctx.clone()) {
            self.live.status("Lese die Antwort aus dem Text …"); self.live.kind = Some("content");
            let sys = format!("Beantworte die Frage knapp und nur anhand dieses Kontexts; nenne die Zahl oder Stelle wörtlich. Steht die Antwort nicht darin, sage das.\n{ctx}");
            let (a, _) = self.ask(Some(&sys), false, &question, false, 160, None, st);
            self.live.kind = None;
            let digits = |t: &str| -> std::collections::BTreeSet<String> { formal::number_spans(t).into_iter().map(|(x, y)| t[x..y].chars().filter(|c| c.is_ascii_digit()).collect()).collect() };
            let all: String = msgs.iter().map(|m| m.1.as_str()).collect::<Vec<_>>().join("\n");
            let (got, have) = (digits(&a), digits(&all));
            let missing: Vec<&String> = got.difference(&have).collect();
            if !a.trim().is_empty() && missing.is_empty() {
                st.route = "5 document".into(); st.steps.push(format!("grounded: {} number(s) of the answer occur in the text", got.len()));
                return (a, "aus dem mitgegebenen Text gelesen (verdichteter Kontext, Modell ohne Denken, Zahlen im Text belegt)".into());
            }
            st.steps.push(format!("document answer not grounded (numbers {missing:?} not in the text)"));
        }
        // 6 external knowledge before any neural probe (TC-008 §4): a fetch is cheaper than a generation and gives a source
        // the conversation itself is the evidence when there is one (a question about "my text" is not a web question)
        if factual && !kw.is_empty() && sys_ctx.is_none() {
            let lang = wiki_lang(st, q);
            if let Some(f) = acquire(&kw.join(" "), lang, &mut st.steps) {
                if let Some(m) = self.mem.as_mut() { let _ = m.add_fact(&f.name, &f.text, &f.source, &f.url, 30); }
                if let Some(kb) = self.kb.as_mut() { let _ = kb.retrieve(&f.name, f.text.as_bytes(), q, 2); }
                st.route = "6 web retrieval".into();
                return answer_with(self, &[f], st, "Web-Quelle (abgerufen, versioniert gespeichert) + Modell ohne Denken");
            }
        }
        // 6 probe without reasoning; unsure -> structured retrieval; nothing found -> bounded reasoning
        if !doc { // a document answer was already tried without reasoning
            // a formulation request (write, rephrase, translate, summarize) is answered by the model without reasoning: there is no
            // fact to retrieve and nothing to reason out; confidence is no certificate either way (TC-008B §7)
            if formulation(q) && !factual {
                let (p, _) = self.ask(sys_ctx.as_deref(), false, &question, false, 256, None, st);
                if !p.trim().is_empty() { st.route = "6 formulation".into(); return (p, "Modell ohne Denken (Formulierungsauftrag)".into()); }
            }
            self.conf_next = true;
            let (p, u) = self.ask(sys_ctx.as_deref(), false, &question, false, 64, None, st);
            if u.conf >= self.tau && u.generated < 64 { st.route = "6 model without reasoning".into(); return (p, format!("Modell ohne Denken (Konfidenz {:.3} ≥ {})", u.conf, self.tau)); }
            st.steps.push(format!("probe confidence {:.3} < {}", u.conf, self.tau));
        }
        st.route = "6 bounded reasoning".into();
        (self.think(&question, sys_ctx.as_deref(), 384, st), "Modell mit begrenztem Denken (384 Token)".into())
    }
}

use crocmonster::calc;
// ponytail: per-thread decimal separator of the request's output language (set in chat_lane); requests run one at a time per thread
thread_local! { static DEC: std::cell::Cell<char> = const { std::cell::Cell::new(',') }; }
/// Exact value for display; a program that ends in clock() is shown as a time of day.
fn fmt_value(v: Q, sql: Option<&str>) -> String {
    if sql.is_some_and(|s| s.contains("% 1440) + 1440) % 1440")) { if let Some(m) = v.integer() { return format!("**{:02}:{:02} Uhr**", m / 60, m % 60); } }
    if v.den == 1 { return format!("**{}**", v.num); }
    let (mut d, mut k) = (v.den, 0u32);
    while d % 10 == 0 || d % 2 == 0 || d % 5 == 0 { if d % 10 == 0 { d /= 10 } else if d % 2 == 0 { d /= 2 } else { d /= 5 } k += 1; }
    if d == 1 && k <= 18 { // terminating decimal: exact digits
        let scale = 10i128.pow(k); let n = v.num * (scale / v.den);
        let s = format!("{}{}.{:0w$}", if n < 0 { "-" } else { "" }, n.abs() / scale, n.abs() % scale, w = k as usize);
        let s = s.trim_end_matches('0').trim_end_matches('.').replace('.', &DEC.with(|d| d.get()).to_string());
        return format!("**{s}**");
    }
    format!("**{v}** (≈ {:.4})", v.num as f64 / v.den as f64)
}

/// Definition/translation request -> (term, language of the term).
const USAGE: &str = "crocmonster [serve|ask \"QUESTION\"|models|levels|assess [FILE.csv] [--exact]|import-lexicon FILE|translate-facts|receipts] [--model FILE.gguf] [--data DIR] [--port 8098] [--bind 127.0.0.1]
  data dir (default $CROC_DATA, $XDG_DATA_HOME/crocmonster or ~/.local/share/crocmonster): cap/ capabilities, mem/ knowledge+memory,
  state/ inference states, models/ weights (the first *.gguf is used without --model), api.key (optional bearer key; or CROC_KEY)";

/// Green-gradient gangster crocodile (ANSI 256 colours), printed when stderr is a terminal.
fn banner() {
    use std::io::IsTerminal;
    const ART: [&str; 8] = [
        r"            ▄▄▄▄▄▄▄▄▄▄▄",
        r"        ▄███▀▀▀▀▀▀▀▀▀▀███▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄",
        r"       ██  ▄▄▄▄▄▄ ▄▄▄▄▄▄   ▀▀▀▀▀▀▀▀▀▀▀▀▀▀██▄",
        r"       ██  ▀████▀▀▀████▀  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲  ▀█▄",
        r"        ▀█▄               ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▄▄██▀",
        r"          ▀▀██▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄██▀▀",
        r"              o0o0o0o0o0o0o0o0o0o",
        r"   C R O C M O N S T E R  ·  exact first, neural last",
    ];
    let col = [22, 28, 34, 40, 46, 82, 220, 118];
    let tty = std::io::stderr().is_terminal();
    for (l, c) in ART.iter().zip(col) { if tty { eprintln!("\x1b[1;38;5;{c}m{l}\x1b[0m"); } else { eprintln!("{l}"); } }
}

fn data_dir(a: &[String]) -> std::path::PathBuf {
    if let Some(d) = flag(a, "--data").or_else(|| std::env::var("CROC_DATA").ok()) { return d.into(); }
    let base = std::env::var("XDG_DATA_HOME").map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".local/share"));
    base.join("crocmonster")
}
fn flag(a: &[String], f: &str) -> Option<String> { a.iter().position(|x| x == f).and_then(|i| a.get(i + 1).cloned()) }
fn models(data: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(data.join("models")).map(|r| r.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).collect()).unwrap_or_default();
    v.sort(); v
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.iter().any(|x| x == "-h" || x == "--help") { println!("{USAGE}"); return; }
    let cmd = a.get(1).filter(|x| !x.starts_with("--")).cloned().unwrap_or("serve".into());
    let data = data_dir(&a);
    for d in ["cap", "mem", "state", "models"] { let _ = std::fs::create_dir_all(data.join(d)); }
    // configuration: DATA/config.env (KEY=VALUE lines, '#' comments); the process environment keeps priority
    if let Ok(t) = std::fs::read_to_string(data.join("config.env")) {
        for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) { if let Some((k, v)) = l.split_once('=') { if std::env::var(k.trim()).is_err() { std::env::set_var(k.trim(), v.trim()); } } }
    }
    if cmd == "models" { for m in models(&data) { println!("{}\t{:.1} GB", m.display(), std::fs::metadata(&m).map(|x| x.len() as f64 / 1e9).unwrap_or(0.0)); } return; }
    // explicit directories (CROC_CAPDIR, CROC_MEMDIR, CROC_STATEDIR) keep priority over the data dir
    for (k, d) in [("CROC_CAPDIR", "cap/capabilities"), ("CROC_MEMDIR", "mem"), ("CROC_STATEDIR", "state"), ("CROC_KBDIR", "knowledge")] { if std::env::var(k).is_err() { std::env::set_var(k, data.join(d)); } } // CAPDIR is a RustedDuck database file
    if cmd == "assess" {
        // TC-008B §12, TC-008C §2: incremental reassessment of operating-state memberships after observation changes (RustedDuck
        // dependency graph, certified observational quotient; `--exact` = the exact key without certificate, same results).
        // Input CSV (file or stdin): scenario,slot,east_old,west_old,east_new,west_new. Output per scenario in the workload's
        // result format; costs and the decision record go to stderr and the receipt store.
        use crocmonster::assess::{grid, Assessment, TwoSite, Verdict};
        let exact = a.iter().any(|x| x == "--exact");
        let file = a.get(2).filter(|x| !x.starts_with("--"));
        let text = match file { Some(p) => std::fs::read_to_string(p).expect("assess input"), None => std::io::read_to_string(std::io::stdin()).unwrap_or_default() };
        let mut by: std::collections::BTreeMap<u64, Vec<[u64; 5]>> = Default::default();
        for l in text.lines().filter(|l| l.chars().next().is_some_and(|c| c.is_ascii_digit())) {
            let v: Vec<u64> = l.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if v.len() == 6 { by.entry(v[0]).or_default().push([v[1], v[2], v[3], v[4], v[5]]); } else { eprintln!("UNKNOWN: malformed row {l:?}"); }
        }
        let mut mem = Memory::open(&std::env::var("CROC_MEMDIR").unwrap_or_default()).ok();
        println!("scenario,slots,changed_slots,old_admissible,new_admissible,changed_memberships,demand_delta_wh");
        // the certificate depends only on (states, policy), not on the scenario: build it once and share it
        let t = std::time::Instant::now();
        let cert = (!exact).then(|| TwoSite::default().quotient(&grid(2))).flatten();
        let mut cert_s = t.elapsed().as_secs_f64();
        for (sc, rows) in by {
            let old: Vec<(u64, u64, u64)> = rows.iter().map(|r| (r[0], r[1], r[2])).collect();
            let t = std::time::Instant::now();
            let mut x = match Assessment::with_quotient(grid(2), TwoSite::default(), &old, 10_000, cert.clone()) { Ok(x) => x, Err(e) => { println!("{sc},UNKNOWN,{e}"); continue; } };
            let build_s = t.elapsed().as_secs_f64();
            let held0 = x.rows_held();
            let t = std::time::Instant::now();
            let v = x.observe(&rows.iter().map(|r| (r[0], r[3], r[4])).collect::<Vec<_>>());
            let upd_s = t.elapsed().as_secs_f64();
            match v {
                Verdict::Unknown(e) => println!("{sc},UNKNOWN,{e}"),
                Verdict::Assessed(r) => {
                    let delta: i64 = rows.iter().map(|r| (r[3] + r[4]) as i64 - (r[1] + r[2]) as i64).sum();
                    println!("{sc},{},{},{},{},{},{delta}", rows.len(), r.changed_slots, r.admissible_before, r.admissible_after, r.changed_memberships);
                    let h = x.rows_held();
                    let rec = format!("{{\"kind\":\"assessment\",\"scenario\":{sc},\"mode\":\"{}\",\"certificate\":{},\"certificate_s\":{cert_s:.6},\"certificate_bytes\":{},\"cells\":{},\"build_s\":{build_s:.6},\"build_policy_evaluations\":{},\"rows_after_build\":{:?},\"update_s\":{upd_s:.6},\"changed_slots\":{},\"same_cell_slots\":{},\"new_keys\":{},\"policy_evaluations\":{},\"row_edits\":{},\"recomputed_nodes\":{},\"unchanged_results\":{},\"shared_values\":{},\"work_units\":{},\"rows_after_update\":{:?},\"decision_required\":{},\"changed_memberships\":{}}}",
                        if exact { "exact" } else { "certified" }, x.quotient.is_some(), cert.as_ref().map(|q| q.bytes()).unwrap_or(0), cert.as_ref().map(|q| q.cells()).unwrap_or(0),
                        x.build_evaluations, held0, r.changed_slots, r.same_cell_slots, r.new_keys, r.policy_evaluations, r.row_edits, r.recomputed_nodes, r.unchanged_results, r.shared_values, r.work_units, h, r.decision_required, r.changed_memberships);
                    cert_s = 0.0; // reported once, with the first scenario that used it
                    eprintln!("{rec}");
                    if let Some(m) = mem.as_mut() { m.add_receipt(&rec); }
                }
            }
        }
        return;
    }
    if cmd == "levels" {
        // CrocMoA knowledge hierarchy (CROCMOA §8): logical levels over the existing RustedDuck stores, not extra databases
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        let mut mem = Memory::open(&env("CROC_MEMDIR")).ok();
        if let Some(m) = mem.as_mut() { let _ = m.intents(); }
        let mut c = |t: &str| mem.as_mut().map(|m| m.count(t)).unwrap_or(0);
        let (fact, hist, lex, set, turn, answer, abbr, intent, imap) = (c("croc_fact"), c("croc_fact_hist"), c("croc_lex"), c("croc_set"), c("croc_turn"), c("croc_answer"), c("croc_lexicon"), c("croc_intent"), c("croc_intent_map"));
        drop(crocmonster::pipeline::Solver::open(&env("CROC_CAPDIR"))); // runs the capability schema migrations (install.sh relies on it)
        let dom = crocmonster::symbolic::Capabilities::open(env("CROC_CAPDIR")).map(|mut x| x.domains()).unwrap_or_default();
        let d = |k: &str| dom.iter().filter(|(n, _)| n == k).map(|x| x.1).sum::<usize>();
        let states = StateCache::open(env("CROC_STATEDIR")).map(|mut x| x.len()).unwrap_or(0);
        println!("L4 executable capabilities   verified templates {}, candidate templates {} (rows incl. normal forms), unconfirmed formalizations {}, intents {intent} rows, verified intent mappings {imap}", d("crocformal"), d("crocformal-candidate"), d("crocformal-cand"));
        println!("L3 algebraic identities      symbolic formulas {} (exact polynomial fit runs per request: intent next)", dom.iter().filter(|(n, _)| !n.starts_with("crocformal")).map(|x| x.1).sum::<usize>());
        println!("L2 semantic evidence         facts {fact} (+{hist} superseded), lexical relations {lex}, synonym sets {set}, answer memo {answer}, turns {turn}");
        println!("L1 compressed context        context dictionary {abbr} rows (number, operation, abbreviation); documents segmented on demand (Knowledge::retrieve)");
        println!("L0 active tokens and states  persisted inference states {states}");
        return;
    }
    if cmd == "import-lexicon" {
        let (Some(f), Ok(d)) = (a.get(2), std::env::var("CROC_MEMDIR")) else { eprintln!("crocmonster import-lexicon FILE [--source NAME]"); std::process::exit(2) };
        let text = std::fs::read_to_string(f).unwrap_or_else(|e| { eprintln!("{f}: {e}"); std::process::exit(2) });
        let src = flag(&a, "--source").unwrap_or("OpenThesaurus".into());
        let n = Memory::open(&d).and_then(|mut m| m.import_sets(&text, &src)).unwrap_or_else(|e| { eprintln!("import: {e}"); std::process::exit(1) });
        println!("{n} synonym sets imported from {f} ({src})");
        return;
    }
    if cmd == "translate-facts" {
        // owner 2026-12-31 (ledger/q16 §8): German facts once into zh, so every later question reads ~26 % fewer tokens
        let Ok(d) = std::env::var("CROC_MEMDIR") else { eprintln!("CROC_MEMDIR missing"); std::process::exit(2) };
        let dir = std::env::var("CROC_MT").unwrap_or_else(|_| data.join("models").join("opus-mt-de-zh").display().to_string());
        let mut t = crocmonster::translate::Translator::load(&dir).unwrap_or_else(|e| { eprintln!("translator: {e}"); std::process::exit(2) });
        let mut m = Memory::open(&d).unwrap_or_else(|e| { eprintln!("memory: {e}"); std::process::exit(1) });
        let (mut n, t0) = (0, std::time::Instant::now());
        for (name, text) in m.untranslated("zh") {
            if crocmonster::input::detect(&text).0 != "de" { continue }
            let z = t.text(&text).unwrap_or_else(|e| { eprintln!("{name}: {e}"); std::process::exit(1) });
            m.set_translation(&name, "zh", &text, &z).unwrap_or_else(|e| { eprintln!("{name}: {e}"); std::process::exit(1) });
            n += 1;
        }
        println!("{n} facts translated into zh in {:.1} s", t0.elapsed().as_secs_f64());
        return;
    }
    if cmd == "receipts" {
        // AutoML data foundation: the append-only execution receipts as JSON lines (time, then the receipt), read-only
        let Ok(d) = std::env::var("CROC_MEMDIR") else { eprintln!("CROC_MEMDIR missing"); std::process::exit(2) };
        let mut m = Memory::open(&d).unwrap_or_else(|e| { eprintln!("memory: {e}"); std::process::exit(1) });
        for (at, j) in m.receipts() { println!("{{\"at\":{at},\"receipt\":{j}}}"); }
        return;
    }
    if std::env::var("CROC_KEY").is_err() { if let Ok(k) = std::fs::read_to_string(data.join("api.key")) { if !k.trim().is_empty() { std::env::set_var("CROC_KEY", k.trim()); } } }
    let model = flag(&a, "--model").or_else(|| std::env::var("CROC_MODEL").ok()).or_else(|| models(&data).first().map(|p| p.display().to_string()));
    if let Some(m) = &model { if !std::path::Path::new(m).is_file() { eprintln!("model file not found: {m}"); std::process::exit(2) } }
    if model.is_none() { eprintln!("crocmonster: no model (a .gguf file in {}/models or --model): non-neural routes only", data.display()); }
    let port = flag(&a, "--port").or_else(|| std::env::var("CROC_PORT").ok()).unwrap_or("8098".into());
    let bind = flag(&a, "--bind").or_else(|| std::env::var("CROC_BIND").ok()).unwrap_or("127.0.0.1".into());
    banner();
    let t0 = std::time::Instant::now();
    let m = LazyLlm { path: model.clone(), cell: Default::default(), lent: false };
    if std::env::var("CROC_PRELOAD").as_deref() == Ok("1") && m.available() { let _ = &*m; }
    eprintln!("crocmonster: data {}, model {}", data.display(), model.as_deref().unwrap_or("none"));
    let router = std::env::var("CROC_ROUTER").map(|v| v != "0").unwrap_or(true);
    let sv = std::env::var("CROC_CAPDIR").ok().filter(|_| router).map(|d| Solver::open(&d).expect("CROC_CAPDIR"));
    let mut mem = std::env::var("CROC_MEMDIR").ok().filter(|_| router).map(|d| Memory::open(&d).expect("CROC_MEMDIR"));
    // learned pair-contraction strategy (RustedDuck ExecutionLearner, versions in croc_policy): CROC_LEARN=off keeps the
    // planner's baseline, CROC_LEARN=<version> pins (rolls back to) that version, default: the latest stored version
    let learn = std::env::var("CROC_LEARN").unwrap_or_default();
    if learn != "off" {
        let pin = (!learn.is_empty()).then_some(learn.as_str());
        let st = mem.as_mut().and_then(|m| m.policy("pair-plan", pin));
        if pin.is_some() && st.is_none() { eprintln!("crocmonster: CROC_LEARN version {learn} not stored, starting empty"); }
        crocmonster::constraint::learner_install(Some(st.map(|p| p.1).as_deref().unwrap_or("")));
    }
    let mut sc = std::env::var("CROC_STATEDIR").ok().filter(|_| router).map(|d| { std::fs::create_dir_all(&d).ok(); StateCache::open(&d).expect("CROC_STATEDIR") });
    // the tokenizer is part of the GGUF file, so the content digest of the file covers it (no model load needed for the key)
    let base = sc.as_mut().zip(model.as_ref()).map(|(sc, model)| {
        let w = sc.weights_digest(std::path::Path::new(model)).expect("weights digest");
        let h = blake3::hash(b"tokenizer: inside the weights file");
        let mut b = blake3::Hasher::new(); for f in llm::backend_files("").iter().map(String::as_str) { if let Ok(x) = std::fs::read(f) { b.update(&x); } }
        let exec = format!("backend={} n_ctx=8192 n_batch=256 threads=4 CROC_FA_TILE_MIN={} CROC_VDOT={}", llm::NAME, std::env::var("CROC_FA_TILE_MIN").unwrap_or_default(), std::env::var("CROC_VDOT").unwrap_or_default());
        (w, h.to_hex().to_string(), b.finalize().to_hex().to_string(), exec)
    });
    let tau = std::env::var("CROC_ADAPT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.92);
    // L2 semantic evidence (CROCMOA §8): documents as paragraph segments with lexical addresses in one RustedDuck version store
    let kb = std::env::var("CROC_KBDIR").ok().filter(|_| router).and_then(|d| { let _ = std::fs::create_dir_all(&d); crocmonster::knowledge::Knowledge::open(&d).map_err(|e| eprintln!("knowledge store {d}: {e:?}")).ok() });
    let mut s = St { conf_next: false, conv: None, rx: None, pending: Default::default(), done: Vec::new(), rec: None, bud: Budget::default(), memo: None, live: Live::default(), m, sv, mem, kb, sc, base, router, tau, numlex: None };
    eprintln!("crocmonster: ready in {:.1} s (router {router})", t0.elapsed().as_secs_f64());
    if cmd == "ask" {
        let q = a.get(2).cloned().unwrap_or_default();
        let (ans, src, st) = s.chat(&[("user".into(), q)], 1024);
        println!("{ans}\n\n[{} · {} · {} Modellaufrufe]", st.route, src, st.calls);
        // decision record on stderr (the answer stays clean on stdout)
        for x in &st.steps { eprintln!("step: {x}"); }
        if st.calls > 0 { eprintln!("tokens: prompt {} ({} reused) in {:.0} ms, generated {} in {:.0} ms", st.prompt, st.reused, st.prompt_ms, st.generated, st.gen_ms); }
        return;
    }
    let l = std::net::TcpListener::bind(format!("{bind}:{port}")).expect("bind");
    eprintln!("crocmonster: listening on http://{bind}:{port}/");
    // network thread: request parsing, assets, health, key check; computation stays on this thread with the engine's
    // persistent worker pool (ENG_NTH), so a long request never blocks health checks and threads are not oversubscribed
    let (tx, rx) = std::sync::mpsc::sync_channel::<Req>(16);
    std::thread::spawn(move || for c in l.incoming() {
        let Ok(mut c) = c else { continue };
        let mut r = BufReader::new(c.try_clone().unwrap());
        let mut line = String::new(); if r.read_line(&mut line).is_err() { continue; }
        let path = line.split(' ').nth(1).unwrap_or("/").split('?').next().unwrap_or("/").to_string();
        let (mut len, mut auth) = (0usize, String::new());
        loop { let mut h = String::new(); if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" { break; }
               let hl = h.to_ascii_lowercase(); if let Some(v) = hl.strip_prefix("content-length:") { len = v.trim().parse().unwrap_or(0); }
               if hl.starts_with("authorization:") { auth = h[14..].trim().trim_start_matches("Bearer ").trim().to_string(); } }
        // bundled web app (no key: Apache or the operator protects the site; the API below needs CROC_KEY when set)
        let asset = match path.as_str() { "/" | "/index.html" => Some(("text/html; charset=utf-8", include_str!("../../assets/index.html"))),
            "/logo.svg" => Some(("image/svg+xml", include_str!("../../assets/logo.svg"))), "/favicon.svg" | "/favicon.ico" => Some(("image/svg+xml", include_str!("../../assets/favicon.svg"))), _ => None };
        if path == "/banner.png" { let b: &[u8] = include_bytes!("../../assets/banner.png"); let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nCache-Control: max-age=86400\r\nConnection: close\r\n\r\n", b.len()).and_then(|_| c.write_all(b)); continue; }
        if let Some((ct, a)) = asset { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n{a}", a.len()); continue; }
        if let Ok(k) = std::env::var("CROC_KEY") { if path != "/health" && auth != k { let _ = write!(c, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); continue; } }
        if path == "/health" { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{{\"status\":\"ok\"}}"); continue; }
        // bound the request body before allocating it: an unchecked Content-Length would let one request exhaust memory
        if len > 8 << 20 { let _ = write!(c, "HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); continue; }
        let mut b = vec![0u8; len]; let _ = r.read_exact(&mut b);
        if let Err(std::sync::mpsc::TrySendError::Full((mut c, _, _, _))) = tx.try_send((c, path, b, std::time::Instant::now())) {
            let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 30\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); }
    });
    s.rx = Some(rx);
    loop {
        let req = match s.pending.pop_front() { Some(r) => r, None => match s.rx.as_ref().map(|r| r.recv()) { Some(Ok(r)) => r, _ => break } };
        s.serve(req, false);
    }
}

/// Energy counter of the package (Intel RAPL, microjoules) where the platform exposes it; None on machines without power
/// counters, so energy is reported as not measured instead of being estimated (TC-008B §13).
fn energy_uj() -> Option<u64> { std::fs::read_to_string("/sys/class/powercap/intel-rapl:0/energy_uj").ok()?.trim().parse().ok() }

impl St {
    /// Cheap lane (TC-008B §8): while a generation runs, queued chat requests are tried between tokens on the routes without a
    /// model step; the rest waits in `pending` for the full lane. Same thread, no second model, no extra workers.
    fn poll_cheap(&mut self) {
        let Some(rx) = self.rx.as_ref() else { return };
        let mut got = Vec::new();
        while let Ok(r) = rx.try_recv() { got.push(r); }
        for r in got { if let Some(r) = self.serve(r, true) { self.pending.push_back(r); } }
    }
    /// One request. `cheap`: answer only without a model step, else hand the request back. Identical requests (same path and
    /// body, so the same messages, settings and key) that arrived while an identical one ran get its response
    /// (single flight: no second computation, no repeated external effect).
    fn serve(&mut self, req: Req, cheap: bool) -> Option<Req> {
        let (mut c, path, b, arrived) = req;
        let key = *blake3::hash(&[path.as_bytes(), b"\0", &b].concat()).as_bytes();
        if let Some((_, _, o)) = self.done.iter().find(|(k, t, _)| *k == key && *t >= arrived) {
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{o}", o.len());
            return None;
        }
        let body: Value = serde_json::from_slice(&b).unwrap_or(json!({}));
        let limit = std::env::var("CROC_DEADLINE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(300u64);
        let queued = arrived.elapsed().as_secs_f64();
        if queued > limit as f64 { // the deadline covers the time in the queue too
            let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 30\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            return None;
        }
        let out = match path.as_str() {
            "/tokenize" if cheap => return Some((c, path, b, arrived)),
            "/tokenize" if self.m.available() => json!({"tokens": self.m.encode(body["content"].as_str().unwrap_or(""))}),
            "/v1/chat/completions" => {
                let msgs: Vec<(String, String)> = body["messages"].as_array().cloned().unwrap_or_default().iter().map(|m| (m["role"].as_str().unwrap_or("user").to_string(), m["content"].as_str().unwrap_or("").to_string())).collect();
                let (ts, c0, e0) = (std::time::Instant::now(), cpu_s(), energy_uj());
                let events = body["croc_events"].as_bool().unwrap_or(false);
                // the running request's per-request state is kept aside while a cheap request is served between its tokens
                let outer = cheap.then(|| (std::mem::take(&mut self.live), std::mem::take(&mut self.bud), self.memo.take(), self.conv.take()));
                if events && !cheap { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n"); self.live = Live { c: c.try_clone().ok(), ..Live::default() }; }
                self.conv = body["conversation_id"].as_str().or(body["user"].as_str()).map(|x| x.chars().filter(|c| c.is_ascii_alphanumeric() || "-_".contains(*c)).take(64).collect());
                // recording NativeOptimizerHook: admits every candidate (baseline behaviour) and counts them per kernel
                let cands: std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<String, u64>>> = Default::default();
                let hook: rustedduck::optimizer::NativeOptimizerHook = { let c = cands.clone(); std::sync::Arc::new(move |x: rustedduck::optimizer::NativeOptimizerCandidate| { if let Ok(mut m) = c.lock() { *m.entry(format!("{:?}", x.kernel)).or_default() += 1; } true }) };
                crocmonster::select::take_routes(); // a cheap request between tokens reports its own routes
                let r = rustedduck::optimizer::with_native_optimizer_hook(hook, || self.chat_lane(&msgs, body["max_tokens"].as_u64().unwrap_or(1024) as usize, cheap));
                if let Some((live, bud, memo, conv)) = outer { self.live = live; self.bud = bud; self.memo = memo; self.conv = conv; }
                let Some((ans, src, st)) = r else { return Some((c, path, b, arrived)) };
                let (wall, cpu) = (ts.elapsed().as_secs_f64(), cpu_s() - c0);
                let energy = energy_uj().zip(e0).map(|(a, b)| a.saturating_sub(b) as f64 / 1e6);
                let foot = format!("\n\n---\n⏱ {wall:.1} s · {} Modellaufrufe · {} Eingabe-Token ausgewertet ({} wiederverwendet) · {} erzeugt · {}{}", st.calls, st.prompt, st.reused, st.generated, st.route, if src.is_empty() { String::new() } else { format!(" · {src}") });
                // resource receipt per request (TC-008B §13): measured quantities only; energy only from a power counter
                let language = st.lang.as_ref().map(|m| json!({"source_language": m.source_language, "source_confidence": m.source_confidence, "mixed_with": m.mixed_with,
                    "processing_language": m.processing_language, "output_language": m.output_language, "output_requested": m.output_explicit}));
                let croc = json!({"route": st.route, "language": language, "level": level_of(&st.route), "source": src, "lane": if cheap { "cheap (between tokens)" } else { "full" }, "model_calls": st.calls, "model_calls_reused": st.calls_reused, "prompt_tokens": st.prompt, "reused_tokens": st.reused, "generated_tokens": st.generated,
                                  "prompt_ms": st.prompt_ms, "gen_ms": st.gen_ms, "queue_s": queued, "wall_s": wall, "cpu_s": cpu, "peak_rss_mb": hwm_mb(), "energy_j": energy, "energy_source": if energy.is_some() { "RAPL package counter" } else { "not measured (no power counter)" }, "steps": st.steps});
                // AutoML data foundation (receipt v2): workload features, the verdict of the check that ran, strategy version
                let mut croc = croc;
                let uq = msgs.iter().rev().find(|m| m.0 == "user").map(|m| m.1.as_str()).unwrap_or("");
                croc["receipt_version"] = json!(2);
                croc["features"] = workload_features(uq, msgs.len(), &st.route);
                croc["verdict"] = json!(verdict(&st.route));
                croc["policy_version"] = json!(policy_version(self.tau));
                croc["optimizer_candidates"] = json!(cands.lock().map(|m| m.clone()).unwrap_or_default());
                croc["select_routes"] = json!(crocmonster::select::take_routes());
                // learn: the learner's state after this request becomes a stored version when it changed (append-only)
                if let Some((text, obs)) = crocmonster::constraint::learner_text() {
                    let ver = self.mem.as_mut().map(|m| m.put_policy("pair-plan", &text));
                    croc["learner"] = json!({"version": ver, "observations": obs});
                    croc["policy_version"] = json!(format!("{};learn={}", policy_version(self.tau), ver.as_deref().unwrap_or("unstored")));
                }

                if let Some(m) = self.mem.as_mut() { m.add_receipt(&croc.to_string()); }
                let content = format!("{ans}{foot}");
                if events {
                    if cheap { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\ndata: {}\n\ndata: [DONE]\n\n", json!({"type": "done", "answer": ans, "croc": croc})); }
                    else { self.live.ev(json!({"type": "done", "answer": ans, "croc": croc})); if let Some(mut lc) = self.live.c.take() { let _ = write!(lc, "data: [DONE]\n\n"); } self.live = Live::default(); }
                    return None;
                }
                if body["stream"].as_bool().unwrap_or(false) {
                    let ev = json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}]});
                    let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {ev}\n\ndata: {}\n\ndata: [DONE]\n\n", json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}));
                    return None;
                }
                json!({"object": "chat.completion", "model": "crocmonster", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                       "usage": {"prompt_tokens": st.prompt + st.reused, "completion_tokens": st.generated}, "answer": ans, "croc": croc})
            }
            "/v1/tools" => tool_defs(),
            "/v1/tools/call" => { let r = tool_call(&body, self.mem.as_mut()); if let Some(m) = self.mem.as_mut() { m.add_receipt(&r["receipt"].to_string()); } r }
            _ => json!({"error": "not found"}),
        };
        let o = out.to_string();
        let ok = out.get("error").is_none();
        let _ = write!(c, "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{o}", if ok { "200 OK" } else { "404 Not Found" }, o.len());
        if ok { self.done.push((key, std::time::Instant::now(), o)); if self.done.len() > 32 { self.done.remove(0); } }
        None
    }
}

/// TC-010: provider-independent tool contract `croc-tools/1`. Definitions in the OpenAI `tools` form; name, description
/// and `parameters` (an OpenAPI 3 schema subset) also form a Gemini `functionDeclaration`. Every tool is deterministic and
/// calls no model; a caller resolves it before a model invocation or relays a model-initiated function call to it.
const TOOLS_CONTRACT: &str = "croc-tools/1";

fn tool_defs() -> Value {
    let f = |name: &str, description: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "description": description, "parameters": parameters}});
    json!({"contract": TOOLS_CONTRACT, "tools": [
        f("exact_calc", "Exact rational arithmetic (+ - * / parentheses, decimals); result cross-checked by a second, SQL execution.",
          json!({"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]})),
        f("assess_admissibility", "Read-only reassessment of admissible operating states after observation changes (policy two-site/1). Verdict CHANGED, UNCHANGED or UNKNOWN about the admissible set only; it never asserts that the optimal decision is unchanged.",
          json!({"type": "object", "properties": {"policy_version": {"type": "string", "enum": ["two-site/1"]}, "observations": {"type": "array", "items": {"type": "object",
              "properties": {"slot": {"type": "integer"}, "east_old": {"type": "integer"}, "west_old": {"type": "integer"}, "east_new": {"type": "integer"}, "west_new": {"type": "integer"}},
              "required": ["slot", "east_old", "west_old", "east_new", "west_new"]}}}, "required": ["policy_version", "observations"]})),
        f("knowledge_search", "Read-only search of the persistent memory: facts with source and score.",
          json!({"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]})),
        f("optimize_input", "Language-aware preprocessing (de, en): tokens with classes (NUM, NEG, OP, IDENT, ENTITY, STOP, CONTENT), lemmas, sentences, retrieval terms, and a model input that differs from the original only by removed filler interjections and whitespace, with all protected tokens unchanged.",
          json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})),
    ]})
}

/// One tool call: {"name", "arguments", "provider_metadata"?} -> structured result with receipt. `provider_metadata`
/// (for example an opaque thought signature) is returned as received and never read.
fn tool_call(body: &Value, mem: Option<&mut Memory>) -> Value {
    let (name, args) = (body["name"].as_str().unwrap_or(""), &body["arguments"]);
    let result: Result<Value, String> = match name {
        "exact_calc" => (|| {
            let expr = args["expression"].as_str().ok_or("expression missing")?;
            let p = formal::Program::parse(&format!("answer = {expr}")).ok_or("not an arithmetic expression")?;
            match (crocmonster::sqlexec::execute(&p), p.eval()) {
                (Some((v, _)), Some((c, _))) if v == c => Ok(json!({"value": v.to_string(), "num": v.num.to_string(), "den": v.den.to_string(), "exact": true, "cross_checked": "sql"})),
                (Some(_), Some(_)) => Err("SQL and calculator disagree".into()),
                _ => Err("not evaluable".into()),
            }
        })(),
        "assess_admissibility" => (|| {
            use crocmonster::assess::{grid, Assessment, TwoSite, Verdict};
            if args["policy_version"] != "two-site/1" { return Err("unknown policy version".into()); }
            let rows: Vec<[u64; 5]> = args["observations"].as_array().ok_or("observations missing")?.iter().map(|o| {
                let g = |k: &str| o[k].as_u64().ok_or(format!("{k} missing or not a non-negative integer"));
                Ok([g("slot")?, g("east_old")?, g("west_old")?, g("east_new")?, g("west_new")?])
            }).collect::<Result<_, String>>()?;
            let old: Vec<_> = rows.iter().map(|r| (r[0], r[1], r[2])).collect();
            let mut x = Assessment::new(grid(2), TwoSite::default(), &old, 10_000, true)?;
            match x.observe(&rows.iter().map(|r| (r[0], r[3], r[4])).collect::<Vec<_>>()) {
                Verdict::Unknown(e) => Err(e),
                Verdict::Assessed(r) => Ok(json!({"verdict": if r.changed_memberships > 0 { "CHANGED" } else { "UNCHANGED" },
                    "scope": "admissible operating states; not a statement about the optimal decision",
                    "admissible_before": r.admissible_before.to_string(), "admissible_after": r.admissible_after.to_string(),
                    "changed_memberships": r.changed_memberships, "changed_slots": r.changed_slots, "policy_evaluations": r.policy_evaluations,
                    "certificate": x.quotient.as_ref().map(|q| q.contract.clone())})),
            }
        })(),
        "knowledge_search" => match mem {
            None => Err("no memory configured (CROC_MEMDIR)".into()),
            Some(m) => {
                let k = args["k"].as_u64().unwrap_or(5).clamp(1, 50) as usize;
                Ok(json!({"facts": m.search(args["query"].as_str().unwrap_or(""), k, 0.0).iter().map(|f| json!({"name": f.name, "text": f.text, "source": f.source, "url": f.url, "score": f.score})).collect::<Vec<_>>()}))
            }
        },
        "optimize_input" => (|| {
            let text = args["text"].as_str().ok_or("text missing")?;
            let a = crocmonster::ling::analyze(text);
            let (model_input, removed) = crocmonster::ling::model_input(text);
            let mut terms: Vec<String> = crocmonster::ling::terms(text).into_iter().collect();
            terms.sort();
            Ok(json!({"language": a.lang, "original": text, "model_input": model_input, "model_input_changed": !removed.is_empty(), "removed": removed,
                "retrieval_terms": terms, "retrieval_note": "candidate selection only; not equivalent to the original, never a model input or cache key",
                "sentences": a.sentences.iter().map(|s| json!([s.0, s.1])).collect::<Vec<_>>(),
                "tokens": a.tokens.iter().map(|k| json!({"text": k.text, "start": k.start, "end": k.end, "class": k.class.name(), "lemma": k.lemma})).collect::<Vec<_>>()}))
        })(),
        _ => Err(format!("unknown tool {name:?}")),
    };
    // canonical: serde_json without preserve_order serialises object keys sorted and without whitespace
    let input = blake3::hash(json!({"name": name, "arguments": args}).to_string().as_bytes()).to_hex().to_string();
    let (status, out) = match result { Ok(v) => ("ok", v), Err(e) => ("unknown", json!({"verdict": "UNKNOWN", "reason": e})) };
    let receipt = json!({"contract": TOOLS_CONTRACT, "tool": name, "status": status, "input_digest": input,
        "result_digest": blake3::hash(out.to_string().as_bytes()).to_hex().to_string(), "deterministic": true, "model_calls": 0});
    let mut r = json!({"name": name, "status": status, "result": out, "receipt": receipt});
    if !body["provider_metadata"].is_null() { r["provider_metadata"] = body["provider_metadata"].clone(); }
    r
}

#[cfg(test)]
mod tool_tests {
    use super::*;
    #[test]
    fn tools_resolve_without_a_model_and_keep_provider_metadata() {
        let names: Vec<String> = tool_defs()["tools"].as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(names, ["exact_calc", "assess_admissibility", "knowledge_search", "optimize_input"]);
        for (r, v) in [("2 exact expression", "cross_checked"), ("2 intent count_primes", "cross_checked"), ("2 intent recall", "source_verbatim"), ("3 formalization", "dual_checked"),
            ("3 formalization: abstain", "abstain"), ("1 capability", "verified_template"), ("memo (6 bounded reasoning)", "replay"), ("6 bounded reasoning", "unverified"),
            ("5 knowledge store (extractive)", "source_verbatim"), ("2 intent count_primes: contract", "abstain")] { assert_eq!(verdict(r), v, "{r}"); }
        let f = workload_features("Ist 9 keine Primzahl?", 1, "2 intent is_prime");
        assert_eq!((f["digits"].as_bool(), f["negation"].as_bool(), f["input_words_log2"].as_u64()), (Some(true), Some(true), Some(3)));
        let o = tool_call(&json!({"name": "optimize_input", "arguments": {"text": "Ähm, ist 9 keine Primzahl?"}}), None);
        assert_eq!((o["result"]["model_input"].as_str(), o["receipt"]["model_calls"].as_u64()), (Some("ist 9 keine Primzahl?"), Some(0)));
        let sig = "Cq8BAdHtim9+opaque/signature==";
        let r = tool_call(&json!({"name": "exact_calc", "arguments": {"expression": "(3/4 + 5/6) * 12"}, "provider_metadata": {"thoughtSignature": sig}}), None);
        assert_eq!((r["status"].as_str(), r["result"]["value"].as_str()), (Some("ok"), Some("19")));
        assert_eq!(r["provider_metadata"]["thoughtSignature"].as_str(), Some(sig));
        assert_eq!(r["receipt"]["model_calls"], 0);
        let obs = |e: u64| json!({"name": "assess_admissibility", "arguments": {"policy_version": "two-site/1",
            "observations": [{"slot": 1, "east_old": 40, "west_old": 40, "east_new": e, "west_new": 40}]}});
        assert_eq!(tool_call(&obs(40), None)["result"]["verdict"], "UNCHANGED");
        assert_eq!(tool_call(&obs(150), None)["result"]["verdict"], "CHANGED");
        let mut bad = obs(40); bad["arguments"]["policy_version"] = json!("two-site/2");
        assert_eq!((tool_call(&bad, None)["status"].as_str(), tool_call(&bad, None)["result"]["verdict"].as_str()), (Some("unknown"), Some("UNKNOWN")));
        assert_eq!(tool_call(&json!({"name": "knowledge_search", "arguments": {"query": "x"}}), None)["result"]["verdict"], "UNKNOWN");
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn expression_route_reads_only_arithmetic() {
        use crocmonster::numread::{Lex, Reading};
        let lex = Lex::new(&crocmonster::intent::seed());
        let ex = |t: &str| match super::expression(t, &lex, &mut |_: &str| Vec::new()) { Reading::Exact(e) => Some(e), _ => None };
        let e = ex("Was ist (3/4 + 5/6) * 12?").unwrap();
        assert_eq!(e, "(3/4 + 5/6) * 12");
        let p = super::formal::Program::parse(&format!("answer = {e}")).unwrap();
        assert_eq!(crocmonster::sqlexec::execute(&p).map(|x| x.0.integer()), Some(Some(19)));
        assert_eq!(ex("Berechne 2,5 * 4"), Some("2.5 * 4".into()));
        let v = |t: &str| ex(t).and_then(|e| super::formal::Program::parse(&format!("answer = {e}"))).and_then(|p| crocmonster::sqlexec::execute(&p).zip(p.eval()).filter(|(a, b)| a.0 == b.0).map(|x| x.0 .0.to_string()));
        // mandatory regression (owner 2026-12-30 §11): exact 3, deterministic path, SQL cross-check; equivalent and nested forms
        for (t, r) in [("Was ist ein Drittel von 9?", "3"), ("Wie viel ist ein Drittel von 9?", "3"), ("Was ist 1/3 von 9?", "3"), ("What is a third of 9?", "3"),
            ("Was ist ein Drittel von (6 + 3)?", "3"), ("Was ist ein Drittel von einem Drittel von 27?", "3"), ("Was sind zwei Drittel von 12?", "8"),
            ("Was ist ein Siebtel von 49?", "7"), ("Was ist 9 geteilt durch 3?", "3"), ("Teile 9 durch 3", "3"), ("Was sind 33 Prozent von 9?", "297/100")] { assert_eq!(v(t).as_deref(), Some(r), "{t}"); }
        assert!(matches!(super::expression("Was ist ein Drittel von 9 plus 3?", &lex, &mut |_: &str| Vec::new()), Reading::Ambiguous(_)));
        for t in ["Was ist ein Drittel?", "Ein Buch kostet 24 Euro und wird um ein Drittel billiger", "Was ist ein Drittel von neun Äpfeln?", "Was ist die Hälfte eines Drittels von 18?"] { assert_eq!(ex(t), None, "{t}"); }
        for t in ["Was ist ein Primzahlzwilling?", "Wie viele Plätze gibt es?", "Was ist 2024?", "max(1,5)"] { assert_eq!(ex(t), None, "{t}"); }
    }
}

#[cfg(test)]
mod call_reuse_tests {
    use super::*;
    fn usage() -> llm::Use { llm::Use { prompt: 812, reused: 640, generated: 23, prompt_ms: 41.5, gen_ms: 210.25, conf: 0.9375 } }
    #[test]
    fn entry_round_trip_keeps_execution_record() {
        let txt = "answer = 3 * 4;\nzweite Zeile\tmit Tab";
        let (t, u) = parse_call(&call_entry(txt, &usage())).unwrap();
        let v = usage();
        assert_eq!(t, txt);
        assert_eq!((u.prompt, u.reused, u.generated, u.prompt_ms, u.gen_ms, u.conf), (v.prompt, v.reused, v.generated, v.prompt_ms, v.gen_ms, v.conf));
        // the probe decision (confidence >= tau and short) is the same on a hit as after the fresh run
        let tau = 0.9;
        assert_eq!(u.conf >= tau && u.generated < 64, v.conf >= tau && v.generated < 64);
    }
    #[test]
    fn text_only_or_older_entries_are_not_reused() {
        assert!(parse_call("48.500 Euro").is_none(), "a text-only entry never substitutes the execution record");
        assert!(parse_call("v1\t1\t2\t3\t4\t5\t6\nx").is_none());
        assert!(parse_call("v2\t1\t2\t3\t4\t5\nx").is_none());
    }
    #[test]
    fn partial_cancelled_or_open_reasoning_is_never_admitted() {
        assert!(admit_call("answer = 1;", false, false));
        assert!(!admit_call("answer = 1;", true, false), "deadline, budget, cancellation or error");
        assert!(!admit_call("", false, false));
        assert!(!admit_call("Zuerst rechne ich", false, true), "open reasoning needs the live model history");
        assert!(!admit_call("…</think>\n  ", false, true), "closed reasoning without answer continues from history");
        assert!(admit_call("…</think>\n42", false, true));
    }
}
