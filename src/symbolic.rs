//! Exact symbolic fit of integer observations (Q12; method adapted from
//! PhysalisMe `symbolic.py`, d2e12c9: term library, small term subsets,
//! exact re-check). Robust to wrong observations: every candidate is solved
//! exactly on k sample rows (Cramer's rule over i128) and scored by how many
//! rows it reproduces exactly. A fit on finitely many rows is evidence only.

/// A monomial: exponent per feature (degree <= 2 in the library below).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Term(pub Vec<u8>);

impl Term {
    pub fn eval(&self, x: &[i64]) -> i128 {
        self.0.iter().zip(x).fold(1i128, |p, (&e, &v)| p * (v as i128).pow(e as u32))
    }
    pub fn show(&self, names: &[&str]) -> String {
        let parts: Vec<String> = self
            .0
            .iter()
            .zip(names)
            .filter(|(&e, _)| e > 0)
            .map(|(&e, n)| if e == 1 { n.to_string() } else { format!("{n}^{e}") })
            .collect();
        if parts.is_empty() { "1".into() } else { parts.join("*") }
    }
}

/// `y = (Σ num_i * term_i) / den`, reduced so that den > 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formula {
    pub terms: Vec<Term>,
    pub num: Vec<i128>,
    pub den: i128,
}

impl Formula {
    pub fn matches(&self, x: &[i64], y: i64) -> bool {
        let s: i128 = self.terms.iter().zip(&self.num).map(|(t, &c)| c * t.eval(x)).sum();
        s == self.den * y as i128
    }
    pub fn eval(&self, x: &[i64]) -> Option<i64> {
        let s: i128 = self.terms.iter().zip(&self.num).map(|(t, &c)| c * t.eval(x)).sum();
        (s % self.den == 0).then(|| (s / self.den) as i64)
    }
    pub fn show(&self, names: &[&str]) -> String {
        let body: Vec<String> = self
            .terms
            .iter()
            .zip(&self.num)
            .filter(|(_, &c)| c != 0)
            .map(|(t, c)| format!("{c}*{}", t.show(names)))
            .collect();
        if self.den == 1 { body.join(" + ") } else { format!("({}) / {}", body.join(" + "), self.den) }
    }
}

/// Constant, every feature, and every product of two features (squares included).
pub fn library(features: usize) -> Vec<Term> {
    let mut out = vec![Term(vec![0; features])];
    for i in 0..features {
        let mut e = vec![0; features];
        e[i] = 1;
        out.push(Term(e));
    }
    for i in 0..features {
        for j in i..features {
            let mut e = vec![0; features];
            e[i] += 1;
            e[j] += 1;
            out.push(Term(e));
        }
    }
    out
}

/// Best formula with at most `max_terms` terms: most rows reproduced exactly,
/// then fewer terms. Returns (formula, rows matched).
pub fn fit(rows: &[(Vec<i64>, i64)], max_terms: usize) -> Option<(Formula, usize)> {
    let n = rows.len();
    let lib = library(rows.first()?.0.len());
    let mut best: Option<(Formula, usize)> = None;
    let mut subsets: Vec<Vec<usize>> = Vec::new();
    for a in 0..lib.len() {
        subsets.push(vec![a]);
        for b in a + 1..lib.len() {
            if max_terms >= 2 { subsets.push(vec![a, b]); }
            for c in b + 1..lib.len() {
                if max_terms >= 3 { subsets.push(vec![a, b, c]); }
            }
        }
    }
    for s in subsets {
        let k = s.len();
        // Sample rows: consecutive windows plus a stride, deterministic.
        let mut tried = 0;
        for start in 0..n {
            for stride in 1..=3 {
                let idx: Vec<usize> = (0..k).map(|i| (start + i * stride) % n).collect();
                if tried > 3 * n { break; }
                tried += 1;
                let m: Vec<Vec<i128>> = idx.iter().map(|&r| s.iter().map(|&t| lib[t].eval(&rows[r].0)).collect()).collect();
                // Cramer's rule via RustedDuck's checked, fraction-free solver (reduced, denominator > 0, verified against m, b)
                let rhs: Vec<i128> = idx.iter().map(|&r| rows[r].1 as i128).collect();
                let mut work = 4096;
                let Some(x) = rustedduck::tensor::solve_exact_linear(&m, &rhs, &mut work) else { continue };
                let f = Formula {
                    terms: s.iter().map(|&t| lib[t].clone()).collect(),
                    num: x.numerators().to_vec(),
                    den: x.denominator(),
                };
                let hits = rows.iter().filter(|(x, y)| f.matches(x, *y)).count();
                let better = match &best {
                    None => true,
                    Some((bf, bh)) => hits > *bh || (hits == *bh && f.terms.len() < bf.terms.len()),
                };
                if better { best = Some((f, hits)); }
            }
        }
    }
    best
}


impl Formula {
    /// Digits, commas, colons, semicolons and '|' only: safe inside SQL text.
    pub fn encode(&self) -> String {
        let t: Vec<String> = self
            .terms
            .iter()
            .zip(&self.num)
            .map(|(t, c)| format!("{}:{c}", t.0.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")))
            .collect();
        format!("{}|{}", t.join(";"), self.den)
    }

    pub fn decode(s: &str) -> Option<Self> {
        let (body, den) = s.split_once('|')?;
        let mut terms = Vec::new();
        let mut num = Vec::new();
        for part in body.split(';') {
            let (e, c) = part.split_once(':')?;
            terms.push(Term(e.split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?));
            num.push(c.parse().ok()?);
        }
        Some(Self { terms, num, den: den.parse().ok()? })
    }
}

/// Extracted capabilities persisted in RustedDuck next to the CrocIR receipts.
pub struct Capabilities {
    db: rustedduck::database::DurableDatabase,
}

fn plain(s: &str) -> bool {
    s.chars().all(|c| c.is_ascii_alphanumeric() || " _.,:;=+*/<>()|-".contains(c))
}

impl Capabilities {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, rustedduck::database::DatabaseError> {
        let mut db = rustedduck::database::DurableDatabase::open(path, rustedduck::database::Limits::default())?;
        db.execute("CREATE TABLE IF NOT EXISTS croc_capability(class VARCHAR PRIMARY KEY, formula VARCHAR NOT NULL, domain VARCHAR NOT NULL, evidence VARCHAR NOT NULL)")?;
        Ok(Self { db })
    }

    /// Stores or replaces one capability. Text fields must be plain ASCII.
    pub fn put(&mut self, class: &str, f: &Formula, domain: &str, evidence: &str) -> Result<(), String> {
        if ![class, domain, evidence].iter().all(|s| plain(s)) {
            return Err("text outside the allowed character set".into());
        }
        let e = |r: Result<_, rustedduck::database::DatabaseError>| r.map(|_| ()).map_err(|x| format!("{x:?}"));
        e(self.db.execute(&format!("DELETE FROM croc_capability WHERE class='{class}'")))?;
        e(self.db.execute(&format!(
            "INSERT INTO croc_capability VALUES('{class}','{}','{domain}','{evidence}')",
            f.encode()
        )))
    }

    /// Stores an arbitrary text capability (e.g. a CrocFormal template),
    /// hex-encoded so any byte is allowed; the class is a hash of the input class.
    pub fn put_text(&mut self, class_text: &str, payload: &str, domain: &str, evidence: &str) -> Result<String, String> {
        let class = blake3::hash(class_text.as_bytes()).to_hex().to_string();
        if ![domain, evidence].iter().all(|s| plain(s)) {
            return Err("text outside the allowed character set".into());
        }
        let hex: String = payload.bytes().map(|b| format!("{b:02x}")).collect();
        let e = |r: Result<_, rustedduck::database::DatabaseError>| r.map(|_| ()).map_err(|x| format!("{x:?}"));
        e(self.db.execute(&format!("DELETE FROM croc_capability WHERE class='{class}'")))?;
        e(self.db.execute(&format!("INSERT INTO croc_capability VALUES('{class}','{hex}','{domain}','{evidence}')")))?;
        Ok(class)
    }

    /// Number of stored text capabilities of one domain.
    pub fn count(&mut self, domain: &str) -> usize {
        match self.db.execute(&format!("SELECT class FROM croc_capability WHERE domain='{domain}'")) { Ok(rustedduck::database::ResultSet::Rows { rows, .. }) => rows.len(), _ => 0 }
    }

    /// Number of stored capabilities per domain (knowledge hierarchy report).
    pub fn domains(&mut self) -> Vec<(String, usize)> {
        let Ok(rustedduck::database::ResultSet::Rows { rows, .. }) = self.db.execute("SELECT domain FROM croc_capability") else { return vec![] };
        let mut m = std::collections::BTreeMap::new();
        for r in rows { if let Some(rustedduck::database::Value::Text(d)) = r.first() { *m.entry(d.to_string()).or_insert(0) += 1; } }
        m.into_iter().collect()
    }

    /// Moves every text capability of domain `from` to domain `to` (same class, payload kept, `note` appended to the
    /// evidence). Nothing is deleted. Returns the number of rows moved.
    pub fn move_domain(&mut self, from: &str, to: &str, note: &str) -> Result<usize, String> {
        if ![to, note].iter().all(|s| plain(s)) { return Err("text outside the allowed character set".into()); }
        let e = |r: Result<_, rustedduck::database::DatabaseError>| r.map(|_| ()).map_err(|x| format!("{x:?}"));
        let Ok(rustedduck::database::ResultSet::Rows { rows, .. }) = self.db.execute(&format!("SELECT class, formula, evidence FROM croc_capability WHERE domain='{from}'")) else { return Ok(0) };
        for r in &rows {
            let [rustedduck::database::Value::Text(c), rustedduck::database::Value::Text(f), rustedduck::database::Value::Text(ev)] = r.as_slice() else { continue };
            e(self.db.execute(&format!("DELETE FROM croc_capability WHERE class='{c}'")))?;
            e(self.db.execute(&format!("INSERT INTO croc_capability VALUES('{c}','{f}','{to}','{ev}; {note}')")))?;
        }
        Ok(rows.len())
    }

    /// Rewrites every text capability of `domain` for which `f(payload, evidence)` returns a new (payload, domain, evidence);
    /// the class is kept and nothing is deleted. Returns the number of rows rewritten.
    pub fn rewrite_domain(&mut self, domain: &str, f: impl Fn(&str, &str) -> Option<(String, String, String)>) -> Result<usize, String> {
        let e = |r: Result<_, rustedduck::database::DatabaseError>| r.map(|_| ()).map_err(|x| format!("{x:?}"));
        let Ok(rustedduck::database::ResultSet::Rows { rows, .. }) = self.db.execute(&format!("SELECT class, formula, evidence FROM croc_capability WHERE domain='{domain}'")) else { return Ok(0) };
        let mut n = 0;
        for r in &rows {
            let [rustedduck::database::Value::Text(c), rustedduck::database::Value::Text(h), rustedduck::database::Value::Text(ev)] = r.as_slice() else { continue };
            let bytes: Option<Vec<u8>> = (0..h.len()).step_by(2).map(|i| u8::from_str_radix(h.get(i..i + 2)?, 16).ok()).collect();
            let Some(payload) = bytes.and_then(|b| String::from_utf8(b).ok()) else { continue };
            let Some((p2, d2, ev2)) = f(&payload, ev) else { continue };
            if ![d2.as_str(), ev2.as_str()].iter().all(|s| plain(s)) { return Err("text outside the allowed character set".into()); }
            let hex: String = p2.bytes().map(|b| format!("{b:02x}")).collect();
            e(self.db.execute(&format!("DELETE FROM croc_capability WHERE class='{c}'")))?;
            e(self.db.execute(&format!("INSERT INTO croc_capability VALUES('{c}','{hex}','{d2}','{ev2}')")))?;
            n += 1;
        }
        Ok(n)
    }

    /// Retires one text capability (by its class text), kept as in `retire_text`. False if it is not stored.
    pub fn retire_one(&mut self, class_text: &str, reason: &str) -> Result<bool, String> {
        if !plain(reason) { return Err("text outside the allowed character set".into()); }
        let class = blake3::hash(class_text.as_bytes()).to_hex().to_string();
        let e = |r: Result<_, rustedduck::database::DatabaseError>| r.map(|_| ()).map_err(|x| format!("{x:?}"));
        let Ok(rustedduck::database::ResultSet::Rows { rows, .. }) = self.db.execute(&format!("SELECT formula, evidence FROM croc_capability WHERE class='{class}'")) else { return Ok(false) };
        let [r] = rows.as_slice() else { return Ok(false) };
        let [rustedduck::database::Value::Text(f), rustedduck::database::Value::Text(ev)] = r.as_slice() else { return Ok(false) };
        let (f, ev) = (f.to_string(), ev.to_string());
        e(self.db.execute(&format!("DELETE FROM croc_capability WHERE class='{class}'")))?;
        e(self.db.execute(&format!("INSERT INTO croc_capability VALUES('{class}-retired','{f}','retired','{ev}; retired: {reason}')")))?;
        Ok(true)
    }

    /// Retires every text capability of `domain` whose payload fails `keep`: the row is kept unchanged under the class
    /// `<class>-retired` with domain `retired` and the reason appended to its evidence, so lookups no longer find it and
    /// nothing is deleted. Returns the retired payloads.
    pub fn retire_text(&mut self, domain: &str, reason: &str, keep: impl Fn(&str) -> bool) -> Result<Vec<String>, String> {
        if !plain(reason) { return Err("text outside the allowed character set".into()); }
        let e = |r: Result<_, rustedduck::database::DatabaseError>| r.map(|_| ()).map_err(|x| format!("{x:?}"));
        let Ok(rustedduck::database::ResultSet::Rows { rows, .. }) = self.db.execute(&format!("SELECT class, formula, evidence FROM croc_capability WHERE domain='{domain}'")) else { return Ok(vec![]) };
        let mut out = Vec::new();
        for r in rows {
            let [rustedduck::database::Value::Text(c), rustedduck::database::Value::Text(f), rustedduck::database::Value::Text(ev)] = r.as_slice() else { continue };
            let bytes: Option<Vec<u8>> = (0..f.len()).step_by(2).map(|i| u8::from_str_radix(f.get(i..i + 2)?, 16).ok()).collect();
            let Some(payload) = bytes.and_then(|b| String::from_utf8(b).ok()) else { continue };
            if keep(&payload) { continue; }
            e(self.db.execute(&format!("DELETE FROM croc_capability WHERE class='{c}'")))?;
            e(self.db.execute(&format!("INSERT INTO croc_capability VALUES('{c}-retired','{f}','retired','{ev}; retired: {reason}')")))?;
            out.push(payload);
        }
        Ok(out)
    }

    pub fn get_text(&mut self, class_text: &str) -> Option<(String, String)> {
        let class = blake3::hash(class_text.as_bytes()).to_hex().to_string();
        let r = self.db.execute(&format!("SELECT formula, domain FROM croc_capability WHERE class='{class}'")).ok()?;
        let rustedduck::database::ResultSet::Rows { rows, .. } = r else { return None };
        let [row] = rows.as_slice() else { return None };
        let [rustedduck::database::Value::Text(f), rustedduck::database::Value::Text(d)] = row.as_slice() else { return None };
        let bytes: Option<Vec<u8>> = (0..f.len()).step_by(2).map(|i| u8::from_str_radix(f.get(i..i + 2)?, 16).ok()).collect();
        Some((String::from_utf8(bytes?).ok()?, d.to_string()))
    }

    pub fn get(&mut self, class: &str) -> Option<(Formula, String)> {
        if !plain(class) {
            return None;
        }
        let r = self.db.execute(&format!("SELECT formula, domain FROM croc_capability WHERE class='{class}'")).ok()?;
        match r {
            rustedduck::database::ResultSet::Rows { rows, .. } => match rows.as_slice() {
                [row] => match row.as_slice() {
                    [rustedduck::database::Value::Text(f), rustedduck::database::Value::Text(d)] => {
                        Some((Formula::decode(f)?, d.to_string()))
                    }
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_capability_round_trip() {
        let dir = std::env::temp_dir().join(format!("croc-cap-{}", std::process::id()));
        let mut c = Capabilities::open(&dir).unwrap();
        let tpl = "v0=$0*(100-$1)/100;answer=v0+$2 count[a,b]{or(a,!b)}";
        c.put_text("Ein Mantel kostet # Euro", tpl, "formal", "agreed 2 instances").unwrap();
        assert_eq!(c.get_text("Ein Mantel kostet # Euro").unwrap().0, tpl);
        assert!(c.get_text("other").is_none());
        drop(c);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn recovers_ab_plus_3c_with_two_wrong_rows() {
        let mut rows = Vec::new();
        for a in 2..6i64 {
            for b in 3..6 {
                let c = (a * 7 + b) % 9 + 1;
                rows.push((vec![a, b, c], a * b + 3 * c));
            }
        }
        rows[3].1 += 1;
        rows[7].1 -= 5;
        let (f, hits) = fit(&rows, 3).unwrap();
        assert_eq!(hits, rows.len() - 2);
        assert_eq!(f.show(&["a", "b", "c"]), "3*c + 1*a*b");
        assert_eq!(Formula::decode(&f.encode()), Some(f));
    }
}
