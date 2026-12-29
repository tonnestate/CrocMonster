//! One context compiler for the request path (TC-006, 2026-12-29). Native port of CogC v0.2.1 (`/root/CogC/src/cogc`,
//! core.py, criticality.py, fidelity.py; Apache-2.0, own repository): cognitive intermediate representation (CIR units),
//! criticality classes C0..C5, exact and near-duplicate removal (keeping the strongest class), task relevance scoring,
//! procedure selection, budget fitting with extractive shortening, expandable source handles, fidelity check of critical
//! numbers. Differences to CogC: every token count comes from the caller's real tokenizer (CogC estimated chars/4), and the
//! dictionary substitutes instead of only detecting: an entry is applied only when the real tokenizer counts fewer tokens.
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Crit { C0Immutable, C1Critical, C2High, C3Supporting, C4Low, C5Noise }

#[derive(Clone, Debug)]
pub struct Unit { pub id: String, pub text: String, pub kind: String, pub crit: Crit, pub refs: Vec<String>, pub score: f64 }

impl Unit {
    pub fn new(id: &str, kind: &str, text: &str) -> Unit {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let crit = classify(kind, &text);
        Unit { id: id.into(), text, kind: kind.into(), crit, refs: vec![id.into()], score: 0.0 }
    }
}

/// CogC criticality.py, same kinds and terms (German terms included there).
pub fn classify(kind: &str, text: &str) -> Crit {
    let k = kind.to_lowercase();
    let t = text.to_lowercase();
    const IMM_K: [&str; 8] = ["owner_instruction", "authorization", "governance", "execution_boundary", "legal_constraint", "stop_condition", "payment_limit", "security_constraint"];
    const CRIT_K: [&str; 9] = ["constraint", "requirement", "evidence", "identifier", "current_state", "success_condition", "decision", "receipt", "question"];
    const IMM_T: [&str; 13] = ["must not", "must never", "owner approval", "kill", "freeze", "pause", "authorization", "do not execute", "payment limit", "execution boundary", "darf nicht", "niemals", "freigabe"];
    const CRIT_T: [&str; 13] = ["must", "required", "constraint", "evidence", "receipt", "deadline", "success condition", "stop condition", "requirement", "muss", "erforderlich", "beleg", "nachweis"];
    if IMM_K.contains(&k.as_str()) { return Crit::C0Immutable; }
    if CRIT_K.contains(&k.as_str()) { return Crit::C1Critical; }
    if ["chitchat", "style", "boilerplate", "noise"].contains(&k.as_str()) { return Crit::C5Noise; }
    if ["procedure", "workflow", "fact", "observation", "tool_state"].contains(&k.as_str()) { return Crit::C2High; }
    if ["background", "history", "supporting"].contains(&k.as_str()) { return Crit::C3Supporting; }
    if IMM_T.iter().any(|w| t.contains(w)) { return Crit::C0Immutable; }
    if CRIT_T.iter().any(|w| t.contains(w)) { return Crit::C1Critical; }
    Crit::C3Supporting
}

pub fn keywords(s: &str) -> HashSet<String> {
    const STOP: [&str; 40] = ["der", "die", "das", "und", "oder", "ein", "eine", "ist", "sind", "von", "zu", "mit", "im", "in", "auf", "für", "wie", "was", "wer", "wo",
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on", "with", "what", "who", "how", "den", "dem", "des", "es"];
    s.split(|c: char| !c.is_alphanumeric()).map(|w| w.to_lowercase()).filter(|w| w.len() > 2 && !STOP.contains(&w.as_str())).collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() { return 0.0; }
    a.intersection(b).count() as f64 / a.union(b).count() as f64
}

/// A stored procedure (verified method); the best-matching one enters the context as steps instead of history.
#[derive(Clone, Debug)]
pub struct Procedure { pub id: String, pub triggers: Vec<String>, pub steps: Vec<String> }

/// One dictionary entry: phrase -> canonical replacement (term, abbreviation, procedure reference).
#[derive(Clone, Debug)]
pub struct Entry { pub phrase: String, pub canon: String }

#[derive(Debug, Default)]
pub struct Receipt {
    pub source_units: usize, pub cir_units: usize, pub kept_units: usize, pub dup_removed: usize,
    pub source_tokens: usize, pub compiled_tokens: usize, pub substitutions: Vec<String>, pub substitution_saved: usize,
    pub expandable: Vec<String>, pub fidelity_ok: bool, pub missing_numbers: Vec<String>, pub procedure: Option<String>,
}

fn numbers(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() || (!cur.is_empty() && (c == '.' || c == ',')) { cur.push(c); } else if !cur.is_empty() { out.push(cur.trim_end_matches(['.', ',']).to_string()); cur.clear(); }
    }
    out
}

/// Apply dictionary entries whose replacement costs fewer real tokens than the phrase (measured on the whole text, not on
/// character length). Returns (text, applied entries, tokens saved).
pub fn substitute(text: &str, dict: &[Entry], count: &dyn Fn(&str) -> usize) -> (String, Vec<String>, usize) {
    let mut t = text.to_string();
    let (mut applied, mut saved) = (Vec::new(), 0usize);
    for e in dict {
        if e.phrase.is_empty() { continue; }
        let lower = t.to_lowercase();
        if !lower.contains(&e.phrase.to_lowercase()) { continue; }
        let mut out = String::new();
        let mut rest = t.as_str();
        while let Some(i) = rest.to_lowercase().find(&e.phrase.to_lowercase()) {
            if !rest.is_char_boundary(i) || !rest.is_char_boundary(i + e.phrase.len()) { break; }
            out.push_str(&rest[..i]); out.push_str(&e.canon); rest = &rest[i + e.phrase.len()..];
        }
        out.push_str(rest);
        let (before, after) = (count(&t), count(&out));
        if after < before { saved += before - after; applied.push(format!("{} -> {}", e.phrase, e.canon)); t = out; }
    }
    (t, applied, saved)
}

/// Compile `units` for `task` into at most `budget` real tokens (critical units always kept, as in CogC).
pub fn compile(task: &str, units: Vec<Unit>, procedures: &[Procedure], dict: &[Entry], budget: usize, count: &dyn Fn(&str) -> usize) -> (String, Receipt) {
    let mut r = Receipt { source_units: units.len(), ..Default::default() };
    r.source_tokens = units.iter().map(|u| count(&u.text)).sum();
    // CIR with exact + near-duplicate removal (strongest class survives, sources merged)
    let mut cir: Vec<Unit> = Vec::new();
    for u in units {
        if u.text.is_empty() { continue; }
        let ku = keywords(&u.text);
        if let Some(e) = cir.iter_mut().find(|e| e.text.to_lowercase() == u.text.to_lowercase() || jaccard(&keywords(&e.text), &ku) >= 0.85) {
            if u.crit < e.crit { e.crit = u.crit; }
            e.refs.extend(u.refs);
            r.dup_removed += 1;
            continue;
        }
        cir.push(u);
    }
    r.cir_units = cir.len();
    let q = keywords(task);
    let n = cir.len();
    for (i, u) in cir.iter_mut().enumerate() {
        let bonus = [100.0, 60.0, 25.0, 8.0, 2.0, 0.0][u.crit as usize];
        let kind = if ["workflow", "procedure", "evidence", "current_state"].contains(&u.kind.as_str()) { 5.0 } else { 0.0 };
        u.score = bonus + keywords(&u.text).intersection(&q).count() as f64 * 5.0 + kind + 2.0 * (i as f64 + 1.0) / n as f64; // later = more recent
    }
    let proc_ = procedures.iter().map(|p| (keywords(&format!("{} {}", p.triggers.join(" "), p.steps.join(" "))).intersection(&q).count(), p)).filter(|(k, _)| *k > 0).max_by_key(|(k, _)| *k).map(|(_, p)| p);
    r.procedure = proc_.map(|p| p.id.clone());
    let fixed = proc_.map(|p| p.steps.join("\n")).unwrap_or_default();
    let mut used = count(&fixed);
    let (mut kept, mut optional): (Vec<Unit>, Vec<Unit>) = cir.iter().cloned().filter(|u| u.crit != Crit::C5Noise).partition(|u| u.crit <= Crit::C1Critical);
    used += kept.iter().map(|u| count(&u.text)).sum::<usize>();
    optional.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    for u in optional {
        let rem = budget.saturating_sub(used);
        if rem == 0 { r.expandable.push(u.id.clone()); continue; }
        let mut c = u.clone();
        if count(&c.text) > rem { // extractive shortening by sentence relevance (CogC _extractive_shorten)
            let mut sents: Vec<(usize, f64, &str)> = sentences(&u.text).into_iter().enumerate().map(|(i, s)| (i, keywords(s).intersection(&q).count() as f64 * 5.0 + if i == 0 { 1.0 } else { 0.0 }, s)).collect();
            sents.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let mut pick: Vec<(usize, &str)> = Vec::new(); let mut k = 0;
            for (i, _, s) in sents { let t = count(s); if k + t <= rem { pick.push((i, s)); k += t; } }
            pick.sort();
            c.text = pick.iter().map(|p| p.1.trim()).collect::<Vec<_>>().join(" ");
        }
        let t = count(&c.text);
        if !c.text.is_empty() && t <= rem { used += t; if c.text.len() < u.text.len() { r.expandable.push(format!("{}*", u.id)); } kept.push(c); } else { r.expandable.push(u.id.clone()); }
    }
    kept.sort_by(|a, b| a.crit.cmp(&b.crit));
    r.kept_units = kept.len();
    let mut body = String::new();
    if let Some(p) = proc_ { body += &format!("Verfahren [{}]: {}\n", p.id, p.steps.join("; ")); }
    for u in &kept { body += &format!("[{}] {}\n", u.refs.join(","), u.text); }
    let (body, subs, saved) = substitute(&body, dict, count);
    r.substitutions = subs; r.substitution_saved = saved;
    // fidelity: every number of a critical unit is still present
    r.missing_numbers = cir.iter().filter(|u| u.crit <= Crit::C1Critical).flat_map(|u| numbers(&u.text)).filter(|x| !body.contains(x.as_str())).collect();
    r.fidelity_ok = r.missing_numbers.is_empty();
    r.compiled_tokens = count(&body);
    (body, r)
}

/// Sentences end at . ! ? followed by whitespace ("48.500" and "e. V." style abbreviations inside a sentence stay whole enough).
fn sentences(t: &str) -> Vec<&str> {
    let b = t.as_bytes(); let mut out = Vec::new(); let mut s = 0;
    for i in 0..b.len() { if b"!?.".contains(&b[i]) && b.get(i + 1).is_none_or(|c| c.is_ascii_whitespace()) { out.push(&t[s..=i]); s = i + 1; } }
    if s < t.len() { out.push(&t[s..]); }
    out
}

/// Units longer than `max` tokens are split into paragraph units (ids `<id>.<k>`), so selection works per paragraph.
pub fn split_long(units: Vec<Unit>, max: usize, count: &dyn Fn(&str) -> usize) -> Vec<Unit> {
    units.into_iter().flat_map(|u| if count(&u.text) > max && u.text.contains("\n\n") {
        u.text.split("\n\n").filter(|p| !p.trim().is_empty()).enumerate().map(|(k, p)| { let mut v = Unit::new(&format!("{}.{k}", u.id), &u.kind, p.trim()); v.crit = u.crit; v }).collect::<Vec<_>>()
    } else { vec![u] }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiles_dedups_and_keeps_critical_numbers() {
        let count = |s: &str| s.split_whitespace().count();
        let us = vec![Unit::new("q", "question", "Wie hoch ist der Eiffelturm 2024?"), Unit::new("a", "fact", "Der Eiffelturm ist 330 Meter hoch. Er steht in Paris. Er wurde 1889 eröffnet."),
            Unit::new("b", "fact", "Der Eiffelturm ist 330 Meter hoch. Er steht in Paris. Er wurde 1889 eröffnet!"), Unit::new("c", "chitchat", "Hallo, schönen Tag."), Unit::new("d", "background", "Bananen sind gelb und krumm und schmecken süß.")];
        let dict = vec![Entry { phrase: "Eiffelturm".into(), canon: "ET".into() }];
        let (txt, r) = compile("Wie hoch ist der Eiffelturm?", us, &[], &dict, 20, &count);
        assert_eq!(r.dup_removed, 1);
        assert!(txt.contains("330") && txt.contains("2024") && !txt.contains("Hallo"), "{txt}");
        assert!(r.fidelity_ok);
        assert!(r.substitutions.is_empty(), "word count is unchanged by the substitution, so it must not apply");
    }
    #[test]
    fn long_history_keeps_the_relevant_paragraph() { // TC-006 c1
        let count = |s: &str| s.split_whitespace().count();
        let filler = "Der Verein plant viele Dinge im Stadtteil und informiert regelmäßig. ".repeat(12);
        let doc = format!("{filler}\n\nFinanzierung: Das Budget beträgt 48.500 Euro. Davon stammen 30.000 Euro aus Fördermitteln.\n\n{filler}");
        let us = split_long(vec![Unit::new("m0", "history", &doc), Unit::new("q", "question", "Wie hoch ist das Budget laut meinem Text?")], 60, &count);
        let (txt, _) = compile("Wie hoch ist das Budget laut meinem Text?", us, &[], &[], 60, &count);
        assert!(txt.contains("48.500"), "{txt}");
    }
}
