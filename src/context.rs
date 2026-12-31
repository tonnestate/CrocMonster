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

/// Baseline keywords (unchanged since TC-008): lower-case words longer than two characters minus a short stop list.
pub fn keywords(s: &str) -> HashSet<String> { keyword_list(s).into_iter().collect() }

/// The baseline keywords in text order without repeats (deterministic external query and excerpt words).
pub fn keyword_list(s: &str) -> Vec<String> {
    const STOP: [&str; 40] = ["der", "die", "das", "und", "oder", "ein", "eine", "ist", "sind", "von", "zu", "mit", "im", "in", "auf", "für", "wie", "was", "wer", "wo",
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on", "with", "what", "who", "how", "den", "dem", "des", "es"];
    let mut seen = HashSet::new();
    s.split(|c: char| !c.is_alphanumeric()).map(|w| w.to_lowercase()).filter(|w| w.len() > 2 && !STOP.contains(&w.as_str()) && seen.insert(w.clone())).collect()
}

/// Keywords for the context compiler: the linguistic retrieval form when `CROC_LING` enables `context`, else the baseline.
fn ckw(s: &str) -> HashSet<String> { if crate::ling::enabled("context") { crate::ling::terms(s) } else { keywords(s) } }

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
    /// TC-008B §6: lossless exact duplicates vs lossy near-duplicate merges, and near-duplicates kept apart because they differ
    /// in a number or a negation (contradictory statements are never merged).
    pub exact_dups: usize, pub near_merged: usize, pub contradictions_kept: usize,
    pub source_tokens: usize, pub compiled_tokens: usize, pub substitutions: Vec<String>, pub substitution_saved: usize,
    pub expandable: Vec<String>, pub fidelity_ok: bool, pub missing_numbers: Vec<String>, pub procedure: Option<String>,
}

/// Negation words of a text (German and English), compared before two near-duplicates are merged.
pub const NEG: [&str; 16] = ["nicht", "kein", "keine", "keinen", "keiner", "keinem", "keines", "nie", "niemals", "ohne", "not", "no", "never", "none", "without", "nor"];
pub fn negations(s: &str) -> Vec<String> {
    let mut v: Vec<String> = s.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| NEG.contains(w) || w.ends_with("n't")).map(str::to_string).collect();
    v.sort();
    v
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
/// character length). Returns (text, applied entries, tokens saved). Only whole words are replaced ("prozentsatz" stays), and a
/// text whose lower-case form changes byte length is left unchanged (no index drift): the input reaches the model as it was
/// unless the replacement is the same word sequence.
pub fn substitute(text: &str, dict: &[Entry], count: &dyn Fn(&str) -> usize) -> (String, Vec<String>, usize) {
    let mut t = text.to_string();
    let (mut applied, mut saved) = (Vec::new(), 0usize);
    let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    for e in dict {
        let ph = e.phrase.to_lowercase();
        if ph.is_empty() { continue; }
        let lower = t.to_lowercase();
        if lower.len() != t.len() || !lower.contains(&ph) { continue; }
        let (mut out, mut last) = (String::new(), 0);
        for (i, _) in lower.match_indices(&ph) {
            let j = i + ph.len();
            if i < last || !t.is_char_boundary(i) || !t.is_char_boundary(j) || word(lower[..i].chars().next_back()) || word(lower[j..].chars().next()) { continue; }
            out.push_str(&t[last..i]); out.push_str(&e.canon); last = j;
        }
        if last == 0 { continue; }
        out.push_str(&t[last..]);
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
        // with the linguistic form, numbers and negations are left out of the similarity: they are compared exactly below
        let core = |t: &str| if crate::ling::enabled("context") { ckw(t).into_iter().filter(|w| !w.chars().any(|c| c.is_ascii_digit()) && !NEG.contains(&w.as_str())).collect() } else { ckw(t) };
        let ku = core(&u.text);
        let exact = cir.iter().position(|e| e.text.to_lowercase() == u.text.to_lowercase());
        let near = exact.or_else(|| cir.iter().position(|e| jaccard(&core(&e.text), &ku) >= 0.85));
        if let Some(i) = near.filter(|&i| exact.is_some() || (numbers(&cir[i].text) == numbers(&u.text) && negations(&cir[i].text) == negations(&u.text))) {
            let e = &mut cir[i];
            if exact.is_some() { r.exact_dups += 1 } else { r.near_merged += 1 }
            if u.crit < e.crit { e.crit = u.crit; }
            e.refs.extend(u.refs);
            r.dup_removed += 1;
            continue;
        }
        if near.is_some() { r.contradictions_kept += 1; }
        cir.push(u);
    }
    r.cir_units = cir.len();
    let q = ckw(task);
    let n = cir.len();
    for (i, u) in cir.iter_mut().enumerate() {
        let bonus = [100.0, 60.0, 25.0, 8.0, 2.0, 0.0][u.crit as usize];
        let kind = if ["workflow", "procedure", "evidence", "current_state"].contains(&u.kind.as_str()) { 5.0 } else { 0.0 };
        u.score = bonus + ckw(&u.text).intersection(&q).count() as f64 * 5.0 + kind + 2.0 * (i as f64 + 1.0) / n as f64; // later = more recent
    }
    let proc_ = procedures.iter().map(|p| (ckw(&format!("{} {}", p.triggers.join(" "), p.steps.join(" "))).intersection(&q).count(), p)).filter(|(k, _)| *k > 0).max_by_key(|(k, _)| *k).map(|(_, p)| p);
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
            let mut sents: Vec<(usize, f64, &str)> = sentences(&u.text).into_iter().enumerate().map(|(i, s)| (i, ckw(s).intersection(&q).count() as f64 * 5.0 + if i == 0 { 1.0 } else { 0.0 }, s)).collect();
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
        assert_eq!((r.exact_dups, r.near_merged), (0, 1));
    }
    #[test]
    fn substitution_replaces_whole_words_only() { // TC-010: the model input changes only by an equal word sequence
        let count = |s: &str| s.chars().count();
        let dict = vec![Entry { phrase: "prozent".into(), canon: "%".into() }, Entry { phrase: "zum beispiel".into(), canon: "z. B.".into() }];
        let (t, applied, _) = substitute("Der Prozentsatz steigt um 20 Prozent, zum Beispiel heute.", &dict, &count);
        assert_eq!(t, "Der Prozentsatz steigt um 20 %, z. B. heute.");
        assert_eq!(applied.len(), 2);
        let (t, applied, _) = substitute("Prozentual nicht, Beispielprozent auch nicht.", &dict, &count);
        assert_eq!((t.as_str(), applied.len()), ("Prozentual nicht, Beispielprozent auch nicht.", 0));
    }
    #[test]
    fn contradictory_near_duplicates_are_kept_apart() { // TC-008B §6
        let count = |s: &str| s.split_whitespace().count();
        let us = vec![Unit::new("a", "fact", "Das Ventil V-3 ist im Normalbetrieb geöffnet und wird täglich geprüft."),
            Unit::new("b", "fact", "Das Ventil V-3 ist im Normalbetrieb nicht geöffnet und wird täglich geprüft."),
            Unit::new("c", "fact", "Die Pumpe P-7 hat den Wartungsintervall 90 Tage laut Handbuch Ausgabe."),
            Unit::new("d", "fact", "Die Pumpe P-7 hat den Wartungsintervall 120 Tage laut Handbuch Ausgabe."),
            Unit::new("e", "fact", "Die Pumpe P-7 hat den Wartungsintervall 120 Tage laut Handbuch Ausgabe.")];
        let procs = vec![Procedure { id: "p".into(), triggers: vec!["Wartungsintervall Pumpe".into()], steps: vec!["Schritt: Intervall aus dem Handbuch lesen".into()] }];
        let (txt, r) = compile("Welcher Wartungsintervall gilt für P-7 und ist V-3 geöffnet?", us, &procs, &[], 200, &count);
        assert_eq!((r.exact_dups, r.near_merged, r.contradictions_kept), (1, 0, 2), "{r:?}");
        assert!(txt.contains("nicht geöffnet") && txt.contains("90") && txt.contains("120") && txt.contains("Handbuch lesen"), "{txt}");
        assert_eq!(r.procedure.as_deref(), Some("p"));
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
