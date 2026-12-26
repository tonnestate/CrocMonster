//! Q10-2: multistage tasks in families (same wording, new numbers).
//!   q10b gen > tasks.tsv                      id family arm prompt gold
//!   q10b gen3 > tasks.tsv                     Q10-3: confusable wording (families 6-11)
//!   q10b gen4 > tasks.tsv                     Q10-4: harder traps (families 12-17)
//!   q10b gen5 > tasks.tsv                     Q10-5: longer multistage, late quantities (18-23)
//!   q10b gen6 > tasks.tsv                     Q10-9: 4-6 operations, percent/rate/distractor (24-29)
//!   q10b gen7 > tasks.tsv                     Q13-3: paraphrases of 24-29 (families 30-35)
//!   q10b extract tasks.tsv answers.tsv        Q12-X: exact expression reproducing most A1 answers per family
//!   q10b score tasks.tsv answers.tsv capdir   (answers: id arm seconds text)
//! Arms: A1 direct; F1/F2 two independent CrocFormal formalizations (different
//! instructions and examples). `score` also replays the reuse policy:
//! formalize twice per instance, accept a template once two checked
//! formalizations of the family agree, then answer later instances from the
//! RustedDuck capability without a model call.
use crocmonster::formal::{equivalent, numbers};
use crocmonster::pipeline::{self, Solver, Source, EX1, EX2, SYNTAX};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn r(&mut self, lo: i64, hi: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (self.0 % (hi - lo + 1) as u64) as i64
    }
}


fn distinct(v: &[i64]) -> bool {
    let mut s = v.to_vec();
    s.sort();
    s.dedup();
    s.len() == v.len() && !v.contains(&100)
}

/// (prompt, gold) of family f, or None if the numbers collide.
fn task(f: usize, r: &mut Rng) -> Option<(String, i64)> {
    match f {
        0 => {
            let (p, a, b, c) = (r.r(3, 30) * 20, r.r(1, 5) * 10, r.r(1, 4) * 10, r.r(3, 12));
            distinct(&[p, a, b, c]).then(|| (format!("Ein Mantel kostet {p} Euro. Im Schlussverkauf wird der Preis um {a} Prozent gesenkt. An der Kasse gibt es auf den gesenkten Preis noch einmal {b} Prozent Rabatt. Für den Versand kommen {c} Euro hinzu. Wie viele Cent zahlt man insgesamt?"),
                p * (100 - a) * (100 - b) / 100 + c * 100))
        }
        1 => {
            let (a, b, t, k) = (r.r(3, 12), r.r(13, 25), r.r(4, 15), r.r(5, 30));
            let v = a * t + (a + b) * k;
            distinct(&[v, a, b, t]).then(|| (format!("Ein Becken fasst {v} Liter. Pumpe A fördert {a} Liter pro Minute, Pumpe B {b} Liter pro Minute. Zuerst läuft nur Pumpe A für {t} Minuten, danach laufen beide Pumpen zusammen, bis das Becken voll ist. Wie viele Minuten dauert das Füllen insgesamt?"), t + k))
        }
        2 => {
            let (e, m, z, d) = (r.r(2, 9) * 10, r.r(3, 11), r.r(2, 8), r.r(5, 60));
            let k = r.r(6, 20) * 100 - e * m;
            (k > 0 && distinct(&[k, e, m, z, d])).then(|| (format!("Auf einem Konto liegen {k} Euro. Jeden Monat werden {e} Euro eingezahlt. Nach {m} Monaten wird der gesamte Betrag einmalig mit {z} Prozent verzinst. Danach werden {d} Euro abgehoben. Wie viele Euro sind dann auf dem Konto?"),
                (k + e * m) * (100 + z) / 100 - d))
        }
        3 => {
            // conditions fixed for the family: or(b,d), one(c,d,a), one(c,e,a) -> 4 assignments
            let (p, q, g) = (r.r(2, 9), r.r(11, 40), r.r(41, 90));
            distinct(&[p, q, g]).then(|| (format!("Die Schalter a, b, c, d, e sind jeweils an oder aus. Bedingungen: b oder d ist an; genau einer von c, d, a ist an; genau einer von c, e, a ist an. Jede zulässige Schalterstellung wird {p}-mal getestet, jeder Test kostet {q} Euro, dazu kommt eine Grundgebühr von {g} Euro. Wie viele Euro kosten alle Tests zusammen?"), 4 * p * q + g))
        }
        4 => {
            let (n, m, x, y, w) = (r.r(12, 60), r.r(25, 55), r.r(61, 80), r.r(18, 24), r.r(81, 95));
            distinct(&[n, m, x, y, w]).then(|| (format!("Die {n} Mitglieder eines Vereins sind im Durchschnitt {m} Jahre alt. Ein {x} Jahre altes Mitglied tritt aus, zwei neue Mitglieder mit {y} und {w} Jahren treten ein. Wie groß ist danach die Summe aller Lebensalter in Jahren?"), n * m - x + y + w))
        }
        // Q10-3: confusable wording; each family has one plausible misreading that is still a
        // well-formed program (named in the comment)
        6 => {
            // trap: two discounts on the ORIGINAL price are additive, not multiplicative
            let (p, a, b, c) = (r.r(3, 30) * 20, r.r(1, 4) * 10, r.r(1, 3) * 5, r.r(3, 12));
            distinct(&[p, a, b, c]).then(|| (format!("Ein Mantel kostet {p} Euro. Es gibt {a} Prozent Saisonrabatt und zusätzlich {b} Prozent Treuerabatt; beide Rabatte werden auf den ursprünglichen Preis berechnet und dann zusammen abgezogen. Für den Versand kommen {c} Euro hinzu. Wie viele Cent zahlt man insgesamt?"),
                p * (100 - a - b) + c * 100))
        }
        7 => {
            // trap: pump B drains, so the rates subtract
            let (a, b, t, k) = (r.r(14, 30), r.r(3, 12), r.r(4, 15), r.r(5, 30));
            let v = a * t + (a - b) * k;
            distinct(&[v, a, b, t]).then(|| (format!("Ein Becken fasst {v} Liter. Pumpe A füllt {a} Liter pro Minute ein, Pumpe B pumpt {b} Liter pro Minute ab. Zuerst läuft nur Pumpe A für {t} Minuten, danach laufen beide Pumpen gleichzeitig, bis das Becken voll ist. Wie viele Minuten dauert das Füllen insgesamt?"), t + k))
        }
        8 => {
            // trap: the new average divides by n + 1 (one leaves, two join)
            let (n, x, y, w) = (r.r(12, 40), r.r(61, 80), r.r(18, 24), r.r(81, 95));
            let m = r.r(25, 55);
            let total = n * m - x + y + w;
            (total % (n + 1) == 0 && distinct(&[n, m, x, y, w])).then(|| (format!("Die {n} Mitglieder eines Vereins sind im Durchschnitt {m} Jahre alt. Ein {x} Jahre altes Mitglied tritt aus, zwei neue Mitglieder mit {y} und {w} Jahren treten ein. Wie hoch ist danach das Durchschnittsalter in Jahren?"), total / (n + 1)))
        }
        9 => {
            // trap: posts at both ends, L/d + 1 per side
            let (d, k, s, c) = (r.r(2, 5), r.r(6, 30), r.r(3, 9), r.r(11, 40));
            let l = d * k;
            distinct(&[l, d, s, c]).then(|| (format!("Entlang einer geraden Strecke von {l} Metern wird ein Zaun gebaut. Alle {d} Meter steht ein Pfosten, auch am Anfang und am Ende. Jeder Pfosten kostet {c} Euro, und für die Montage kommen pro Pfosten {s} Euro dazu. Wie viele Euro kosten die Pfosten mit Montage?"), (k + 1) * (c + s)))
        }
        10 => {
            // trap: the price rises by a% and then falls by b% of the RAISED price
            let (p, a, b, c) = (r.r(2, 20) * 100, r.r(1, 5) * 10, r.r(1, 4) * 10, r.r(2, 9));
            distinct(&[p, a, b, c]).then(|| (format!("Ein Fahrrad kostet {p} Euro. Der Preis steigt zuerst um {a} Prozent. Danach sinkt der neue Preis um {b} Prozent. Wie viele Cent kosten {c} Fahrräder dann zusammen?"), c * p * (100 + a) * (100 - b) / 100))
        }
        11 => {
            // trap: "in t years A will be twice as old as B is now" (B's age is today's)
            let (b, t, s) = (r.r(8, 30), r.r(2, 9), r.r(3, 12));
            let a = 2 * b - t;
            (a > b && distinct(&[b, t, s, a])).then(|| (format!("Bernd ist heute {b} Jahre alt. In {t} Jahren wird Anna doppelt so alt sein, wie Bernd heute ist. Wie alt ist Anna in {s} Jahren?"), a + s))
        }
        // Q10-4: harder traps (prereg in ledger/q10_system_intelligence.md)
        12 => {
            // trap for the CHECK: two numbers are irrelevant, so "every number used" is wrong here
            let (n, k, s, c) = (r.r(12, 60), r.r(20, 40), r.r(3, 9), r.r(7, 19));
            distinct(&[n, k, s, c]).then(|| (format!("Ein Händler kauft {n} Kisten mit je {k} Äpfeln. Er beschäftigt {s} Mitarbeiter. Jede Kiste kostet {c} Euro. Wie viele Euro kosten alle Kisten zusammen?"), n * c))
        }
        13 => {
            // trap: inverse percentage, original = after / (1 - a/100), not after * (1 + a/100)
            let (a, o) = (r.r(1, 4) * 10, r.r(3, 30) * 10);
            let q = o * (100 - a) / 100;
            (o * (100 - a) % 100 == 0 && distinct(&[a, q])).then(|| (format!("Nach einem Rabatt von {a} Prozent kostet eine Jacke {q} Euro. Wie viele Euro kostete sie vor dem Rabatt?"), o))
        }
        14 => {
            // trap: percentage points add to the rate, they are not a relative increase
            let (a, b, k) = (r.r(2, 6), r.r(1, 3), r.r(2, 9) * 100);
            distinct(&[a, b, k]).then(|| (format!("Ein Zinssatz von {a} Prozent steigt um {b} Prozentpunkte. Wie viele Euro Zinsen bringt ein Jahr dann auf {k} Euro?"), k * (a + b) / 100))
        }
        15 => {
            // trap: minutes are 1/60 hour, not 1/100
            let (h, m, v) = (r.r(1, 5), r.r(1, 9) * 6, r.r(6, 30) * 10);
            distinct(&[h, m, v]).then(|| (format!("Ein Zug fährt {h} Stunden und {m} Minuten lang mit {v} Kilometern pro Stunde. Wie viele Meter legt er zurück?"), v * (60 * h + m) * 1000 / 60))
        }
        16 => {
            // trap: compound, not simple interest
            let (n, a): (i64, i64) = (r.r(2, 3), [10, 20, 50][r.r(0, 2) as usize]);
            let k = r.r(2, 9) * 100i64.pow(n as u32 - 1);
            let gold = k * 100 * (100 + a).pow(n as u32) / 100i64.pow(n as u32);
            distinct(&[n, a, k]).then(|| (format!("Ein Betrag von {k} Euro wird {n} Jahre lang mit {a} Prozent pro Jahr verzinst; die Zinsen werden jedes Jahr mitverzinst. Wie viele Cent beträgt das Endkapital?"), gold))
        }
        17 => {
            // trap: inclusive range has d2 - d1 + 1 days
            let (d1, d, s) = (r.r(2, 12), r.r(5, 15), r.r(3, 7));
            let d2 = d1 + d;
            distinct(&[d1, d2, s]).then(|| (format!("Ein Kino zeigt vom {d1}. bis einschließlich {d2}. eines Monats an jedem Tag {s} Vorstellungen. Wie viele Vorstellungen sind das insgesamt?"), (d + 1) * s))
        }
        // Q10-5: longer multistage tasks with a late, easily forgotten quantity
        18 => {
            let (n, p, a, v) = (r.r(3, 12), r.r(2, 9) * 10, r.r(1, 4) * 5, r.r(3, 9));
            (n * p * (100 - a) % 100 == 0 && distinct(&[n, p, a, v])).then(|| (format!("Eine Firma bestellt {n} Stühle zu je {p} Euro. Auf den Warenwert gibt es {a} Prozent Rabatt. Für den Versand kommen am Ende noch {v} Euro hinzu. Wie viele Euro zahlt die Firma insgesamt?"), n * p * (100 - a) / 100 + v))
        }
        19 => {
            let (h, d, e, b) = (r.r(3, 8), r.r(4, 6), r.r(12, 25), r.r(2, 9) * 10);
            distinct(&[h, d, e, b]).then(|| (format!("Eine Aushilfe arbeitet {h} Stunden pro Tag an {d} Tagen für {e} Euro pro Stunde. Am Ende der Woche bekommt sie zusätzlich eine Prämie von {b} Euro. Wie viele Euro verdient sie in dieser Woche?"), h * d * e + b))
        }
        20 => {
            let (c, f, i, l) = (r.r(20, 60) * 10, r.r(2, 15) * 10, r.r(6, 15), r.r(1, 5));
            let t = c - f;
            (f < c && t % (i - l) == 0 && distinct(&[c, f, i, l])).then(|| (format!("Ein Becken fasst {c} Liter und enthält bereits {f} Liter. Pro Minute fließen {i} Liter zu, gleichzeitig laufen durch ein Leck {l} Liter pro Minute ab. Nach wie vielen Minuten ist das Becken voll?"), t / (i - l)))
        }
        21 => {
            let (s, k, b, x) = (r.r(30, 55), r.r(2, 6), r.r(20, 80), r.r(41, 63));
            (b < s * k && distinct(&[s, k, b, x])).then(|| (format!("Für einen Ausflug stehen {k} Busse mit je {s} Sitzplätzen bereit. Der Fahrer des ersten Busses ist {x} Jahre alt. Bisher haben sich {b} Personen angemeldet. Wie viele Sitzplätze sind noch frei?"), s * k - b))
        }
        22 => {
            let (u, v, m, c) = (r.r(1, 4), r.r(2, 5), r.r(10, 40), r.r(3, 9));
            let a = m * (u + v);
            (u != v && m * u > c && distinct(&[u, v, a, c])).then(|| (format!("{a} Euro werden im Verhältnis {u} zu {v} auf Anna und Ben aufgeteilt. Von ihrem Anteil gibt Anna anschließend {c} Euro für ein Buch aus. Wie viele Euro hat Anna danach noch von ihrem Anteil?"), m * u - c))
        }
        23 => {
            let (a, b, c, m) = (r.r(50, 90), r.r(50, 90), r.r(50, 90), r.r(70, 85));
            let need = 4 * m - a - b - c;
            ((0..=100).contains(&need) && distinct(&[a, b, c, m])).then(|| (format!("Lena hat in drei Tests {a}, {b} und {c} Punkte erreicht. Nach dem vierten Test soll ihr Durchschnitt über alle vier Tests genau {m} Punkte betragen. Wie viele Punkte braucht sie im vierten Test?"), need))
        }
        // Q10-9 (gen6): 4-6 operations, mixed percentages, rates and distractors
        24 => {
            let (k, d, m, p, w) = (r.r(2, 9) * 100, r.r(2, 9) * 10, r.r(3, 11), r.r(2, 6), r.r(1, 9) * 10);
            let t = k + d * m;
            (t * p % 100 == 0 && distinct(&[k, d, m, p, w])).then(|| (format!("Auf einem Konto liegen {k} Euro. Danach werden {m} Monate lang jeden Monat {d} Euro eingezahlt. Anschließend schreibt die Bank einmalig {p} Prozent Zinsen auf den gesamten Betrag gut. Zum Schluss werden {w} Euro abgehoben. Wie viele Euro sind dann auf dem Konto?"), t * (100 + p) / 100 - w))
        }
        25 => {
            let (a, g, b, k) = (r.r(2, 6), r.r(3, 9) * 50, r.r(7, 30), r.r(1, 5) * 250);
            let need = g * b;
            (need % a == 0 && (need / a) % k == 0 && a != b && distinct(&[a, g, b, k])).then(|| (format!("Ein Rezept für {a} Personen braucht {g} Gramm Mehl. Für ein Fest wird für {b} Personen gekocht. Mehl gibt es in Packungen zu {k} Gramm. Wie viele Packungen Mehl braucht man genau?"), need / a / k))
        }
        26 => {
            let (v1, t1, v2, t2, c, p) = (r.r(6, 13) * 10, r.r(2, 5), r.r(3, 9) * 10, r.r(1, 4), r.r(5, 9), r.r(2, 3));
            let km = v1 * t1 + v2 * t2;
            (km * c % 100 == 0 && v1 != v2 && distinct(&[v1, t1, v2, c, p]) && t1 != t2).then(|| (format!("Ein Auto fährt {t1} Stunden mit {v1} km/h auf der Autobahn und danach {t2} Stunden mit {v2} km/h auf der Landstraße. Es verbraucht {c} Liter Benzin auf 100 km, ein Liter kostet {p} Euro. Wie viele Euro kostet das Benzin für die ganze Fahrt?"), km * c / 100 * p))
        }
        27 => {
            let (n, q, c) = (r.r(2, 15) * 10, r.r(3, 9), r.r(1, 9) * 10);
            let net = n * q - c;
            (net > 0 && net * 119 % 100 == 0 && distinct(&[n, q, c])).then(|| (format!("Ein Händler kauft {q} Lampen zu einem Nettopreis von je {n} Euro. Ein Gutschein senkt den Nettobetrag der Bestellung um {c} Euro. Auf den verbleibenden Nettobetrag kommen 19 Prozent Mehrwertsteuer. Wie viele Euro zahlt der Händler brutto?"), net * 119 / 100))
        }
        28 => {
            let (w, x, d, y, z) = (r.r(2, 8), r.r(2, 6), r.r(3, 12), r.r(4, 12), r.r(2, 9));
            let num = d * y * w;
            (num % (x * z) == 0 && distinct(&[w, x, d, y, z])).then(|| (format!("{w} Maurer bauen {x} gleiche Mauern in {d} Tagen. Alle arbeiten gleich schnell. Wie viele Tage brauchen {z} Maurer für {y} solche Mauern?"), num / (x * z)))
        }
        29 => {
            let (s, g, k, q, b, e) = (r.r(40, 90), r.r(10, 30), r.r(2, 4), r.r(5, 12), r.r(2, 9), r.r(3, 19));
            let end = s + g * k - 7 * q - b;
            (end > 0 && distinct(&[s, g, k, q, b, e]) && ![s, g, k, q, b, e].contains(&7)).then(|| (format!("Ein Laden hat am Montagmorgen {s} Gläser Honig. An {k} Tagen der Woche wird je eine Lieferung von {g} Gläsern angenommen. Jeden der sieben Wochentage werden {q} Gläser verkauft, ein Glas kostet {e} Euro. Am Sonntagabend werden noch {b} zerbrochene Gläser aussortiert. Wie viele Gläser sind dann noch da?"), end))
        }
        // Q13-3 (gen7): families 30-35 = paraphrases of 24-29 (same arithmetic, other wording and number order)
        30 => {
            let (k, d, m, p, w) = (r.r(2, 9) * 100, r.r(2, 9) * 10, r.r(3, 11), r.r(2, 6), r.r(1, 9) * 10);
            let t = k + d * m;
            (t * p % 100 == 0 && distinct(&[k, d, m, p, w])).then(|| (format!("Jemand zahlt {m} Monate lang monatlich {d} Euro auf ein Konto ein, auf dem vorher schon {k} Euro lagen. Danach gibt es einmal {p} Prozent Zinsen auf alles. Am Ende hebt er {w} Euro ab. Welcher Betrag in Euro bleibt?"), t * (100 + p) / 100 - w))
        }
        31 => {
            let (a, g, b, k) = (r.r(2, 6), r.r(3, 9) * 50, r.r(7, 30), r.r(1, 5) * 250);
            let need = g * b;
            (need % a == 0 && (need / a) % k == 0 && a != b && distinct(&[a, g, b, k])).then(|| (format!("Für {b} Gäste soll ein Rezept gekocht werden, das für {a} Personen {g} Gramm Mehl vorsieht. Eine Packung Mehl enthält {k} Gramm. Wie viele Packungen werden benötigt?"), need / a / k))
        }
        32 => {
            let (v1, t1, v2, t2, c, p) = (r.r(6, 13) * 10, r.r(2, 5), r.r(3, 9) * 10, r.r(1, 4), r.r(5, 9), r.r(2, 3));
            let km = v1 * t1 + v2 * t2;
            (km * c % 100 == 0 && v1 != v2 && distinct(&[v1, t1, v2, c, p]) && t1 != t2).then(|| (format!("Benzin kostet {p} Euro pro Liter, und ein Wagen braucht {c} Liter je 100 km. Er fährt erst {t1} Stunden lang mit {v1} km/h, dann {t2} Stunden lang mit {v2} km/h. Was kostet der Treibstoff in Euro insgesamt?"), km * c / 100 * p))
        }
        33 => {
            let (n, q, c) = (r.r(2, 15) * 10, r.r(3, 9), r.r(1, 9) * 10);
            let net = n * q - c;
            (net > 0 && net * 119 % 100 == 0 && distinct(&[n, q, c])).then(|| (format!("Für {q} Lampen mit einem Nettostückpreis von {n} Euro wird ein Gutschein über {c} Euro vom Nettobetrag abgezogen; danach werden 19 Prozent Mehrwertsteuer aufgeschlagen. Wie hoch ist der Bruttobetrag in Euro?"), net * 119 / 100))
        }
        34 => {
            let (w, x, d, y, z) = (r.r(2, 8), r.r(2, 6), r.r(3, 12), r.r(4, 12), r.r(2, 9));
            let num = d * y * w;
            (num % (x * z) == 0 && distinct(&[w, x, d, y, z])).then(|| (format!("Wenn {w} Maurer für {x} gleiche Mauern {d} Tage brauchen und alle gleich schnell sind, wie viele Tage brauchen dann {z} Maurer für {y} dieser Mauern?"), num / (x * z)))
        }
        35 => {
            let (s, g, k, q, b, e) = (r.r(40, 90), r.r(10, 30), r.r(2, 4), r.r(5, 12), r.r(2, 9), r.r(3, 19));
            let end = s + g * k - 7 * q - b;
            (end > 0 && distinct(&[s, g, k, q, b, e]) && ![s, g, k, q, b, e].contains(&7)).then(|| (format!("Am Montagmorgen stehen {s} Honiggläser im Laden. An jedem der sieben Wochentage gehen {q} Gläser zu je {e} Euro über die Theke. An {k} Tagen kommt je eine Lieferung mit {g} Gläsern. Am Sonntagabend werden {b} kaputte Gläser entfernt. Wie viele Gläser bleiben übrig?"), end))
        }
        _ => {
            let (l, b, w, f) = (r.r(12, 40), r.r(15, 30), r.r(2, 4), r.r(5, 9));
            let area = l * (b - w);
            (area % f == 0 && distinct(&[l, b, w, f])).then(|| (format!("Ein rechteckiger Garten ist {l} m lang und {b} m breit. Ein {w} m breiter Weg führt entlang der gesamten Länge durch den Garten. Die übrige Fläche wird mit Rasen eingesät, ein Kilogramm Samen reicht für {f} Quadratmeter. Wie viele Kilogramm Samen braucht man?"), area / f))
        }
    }
}

fn gen(families: std::ops::Range<usize>, seed: u64) {
    let mut r = Rng(seed);
    for f in families {
        let mut k = 0;
        let per: usize = std::env::var("Q10_K").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        while k < per {
            let Some((p, g)) = task(f, &mut r) else { continue };
            let id = format!("f{f}i{k}");
            println!("{id}\t{f}\tA1\t{p} Antworte nur mit der Zahl.\t{g}");
            println!("{id}\t{f}\tF1\t{p} {SYNTAX} {EX1}\t{g}");
            println!("{id}\t{f}\tF2\t{p} {SYNTAX} {EX2}\t{g}");
            k += 1;
        }
    }
}

fn first_int(s: &str) -> Option<i64> {
    let t: String = s.replace(['.', '\u{a0}'], "");
    let b = t.as_bytes();
    let st = b.iter().position(|c| c.is_ascii_digit())?;
    t[st..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

/// Integer value of a formalization (the task golds are integers).
fn formalize(text: &str, answer: &str) -> Formalized {
    let f = pipeline::formalize(text, answer);
    Formalized { value: f.value.and_then(|q| q.integer()), covered: f.covered, raw: f }
}

struct Formalized {
    value: Option<i128>,
    covered: bool,
    raw: pipeline::Formalized,
}

fn score(tasks: &str, answers: &str, capdir: &str) {
    let mut task_of: HashMap<String, (usize, String, i64)> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f[2] == "A1" {
            let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.").to_string();
            task_of.insert(f[0].into(), (f[1].parse().unwrap_or(0), text, f[4].parse().unwrap()));
            order.push(f[0].into());
        }
    }
    let mut ans: HashMap<(String, String), (f64, String)> = HashMap::new();
    for l in std::fs::read_to_string(answers).unwrap().lines() {
        let f: Vec<&str> = l.splitn(4, '\t').collect();
        if f.len() == 4 {
            ans.insert((f[0].into(), f[1].into()), (f[2].replace(',', ".").parse().unwrap_or(f64::NAN), f[3].into()));
        }
    }
    let (mut c_a1, mut c_f1, mut c_f2, mut c_dual, mut n) = (0, 0, 0, 0, 0);
    let (mut wrong_flagged, mut wrong, mut right_flagged, mut right) = (0, 0, 0, 0);
    let (mut wf_wrong, mut wf_flagged, mut acc_wrong) = (0u32, 0u32, 0u32);
    let mut t_a1 = Vec::new();
    let mut t_f = Vec::new();
    println!("id\tgold\tA1\tF1\tF2\tcov1\tcov2\tsame_tpl\taccept");
    for id in &order {
        let (_, text, gold) = &task_of[id];
        let get = |arm: &str| ans.get(&(id.clone(), arm.to_string())).cloned().unwrap_or((f64::NAN, String::new()));
        let (s1, a1) = get("A1");
        let (sf1, f1t) = get("F1");
        let (sf2, f2t) = get("F2");
        let (x1, x2) = (formalize(text, &f1t), formalize(text, &f2t));
        let g = *gold as i128;
        let ok1 = x1.value == Some(g);
        n += 1;
        c_a1 += (first_int(&a1) == Some(*gold)) as u32;
        c_f1 += ok1 as u32;
        c_f2 += (x2.value == Some(g)) as u32;
        // Dual policy (pipeline::accepts): values agree, and F1 covers the text or both leave the same numbers unused.
        let accept = pipeline::accepts(&x1.raw, &x2.raw);
        c_dual += (accept && ok1) as u32;
        let flagged = !accept;
        if ok1 { right += 1; right_flagged += flagged as u32 } else { wrong += 1; wrong_flagged += flagged as u32 }
        // Q10-3: wrong but well-formed (parses, evaluates) F1, and accepted-but-wrong
        if x1.value.is_some() && !ok1 { wf_wrong += 1; wf_flagged += flagged as u32 }
        acc_wrong += (accept && !ok1) as u32;
        t_a1.push(s1);
        t_f.push(sf1 + sf2);
        println!("{id}\t{gold}\t{:?}\t{:?}\t{:?}\t{}\t{}\t{}\t{accept}", first_int(&a1), x1.value, x2.value, x1.covered, x2.covered,
                 matches!((&x1.raw.tpl, &x2.raw.tpl), (Some(a), Some(b)) if equivalent(a, b, numbers(text).len(), 8)));
    }
    let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] };
    println!("# A1 {c_a1}/{n} (median {:.0} s) | F1 {c_f1}/{n} | F2 {c_f2}/{n} | dual-accepted and correct {c_dual}/{n} (median F1+F2 {:.0} s)", med(&mut t_a1), med(&mut t_f));
    println!("# equivalence checks on F1: wrong {wrong}, flagged {wrong_flagged}; right {right}, flagged {right_flagged}");
    println!("# well-formed wrong F1 {wf_wrong}, flagged {wf_flagged}; accepted-but-wrong {acc_wrong}");

    // Reuse replay through the library answer path (pipeline::Solver); the model is replaced
    // by the recorded answers, keyed by prompt.
    if std::env::var_os("Q10_KEEP").is_none() {
        // Q10_KEEP=1 accumulates into an existing store (Q13 persistent pool)
        let _ = std::fs::remove_dir_all(capdir);
        let _ = std::fs::remove_file(capdir);
    }
    let mut by_prompt: HashMap<String, String> = HashMap::new();
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if let Some(a) = ans.get(&(f[0].to_string(), f[2].to_string())) {
            by_prompt.insert(f[3].to_string(), a.1.clone());
        }
    }
    let mut solver = Solver::open(capdir).unwrap();
    let (mut calls, mut correct, mut from_cap, mut cap_wrong) = (0u32, 0u32, 0u32, 0u32);
    for id in &order {
        let (fam, text, gold) = &task_of[id];
        let mut model = |p: &str| by_prompt.get(p).cloned().unwrap_or_default();
        let (v, src) = solver.answer(text, &mut model);
        let v = v.and_then(|q| q.integer());
        let ok = v == Some(*gold as i128);
        correct += ok as u32;
        let how = match src {
            Source::Capability => { from_cap += 1; cap_wrong += (!ok) as u32; "capability" }
            Source::Model { calls: c } => { calls += c; "model x2" }
            Source::Abstain { calls: c } => { calls += c; "model x2" }
        };
        println!("reuse\t{id}\tfamily {fam}\t{how}\t{v:?}\t{}", if ok { "OK" } else if v.is_some() { "FAIL" } else { "ABSTAIN" });
    }
    println!("# reuse replay: {correct}/{} correct, model calls {calls} (all-model policy: {}), from capability {from_cap}, capability errors {cap_wrong}",
             order.len(), 2 * order.len());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("gen") => gen(0..6, 0x2545f4914f6cdd1d),
        Some("gen3") => gen(6..12, 0x9e3779b97f4a7c15),
        Some("gen4") => gen(12..18, 0xd1b54a32d192ed03),
        Some("gen5") => gen(18..24, 0x8cb92ba72f3d8dd7),
        Some("gen6") => gen(24..30, 0x5851f42d4c957f2d),
        Some("gen7") => gen(30..36, 0x7c13a3d1e5b70f29),
        Some("extract") => extract(&a[2], &a[3]),
        Some("score") => score(&a[2], &a[3], &a[4]),
        Some("genseed") => gen(0..36, u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap()),
        Some("tpl") => tpl_why(&a[2], &a[3], &a[4..]),
        Some("single") => single(&a[2..]),
        Some("units") => units_eval(&a[2..]),
        Some("typo") => typo_eval(&a[2..]),
        Some("resample") => resample_eval(&a[2..]),
        Some("tiebreak") => tiebreak(&a[2], &a[3..]),
        Some("holdout") => holdout(u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap(), &a[3]),
        _ => eprintln!("usage: q10b gen | q10b score tasks.tsv answers.tsv capdir"),
    }
}

/// Q13: fresh instances (new seed) of all 30 families answered from the capability store alone; the model
/// closure returns nothing, so a class without a stored template abstains.
fn holdout(seed: u64, capdir: &str) {
    let mut r = Rng(seed);
    let per: usize = std::env::var("Q10_K").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut solver = Solver::open(capdir).unwrap();
    let (mut n, mut cap, mut ok, mut wrong, mut fams) = (0u32, 0u32, 0u32, 0u32, 0u32);
    let t = std::time::Instant::now();
    for f in 0..30 {
        let (mut k, mut fcap) = (0usize, 0usize);
        while k < per {
            let Some((p, g)) = task(f, &mut r) else { continue };
            let (v, src) = solver.answer(&p, &mut |_| String::new());
            let v = v.and_then(|q| q.integer());
            let is_cap = matches!(src, Source::Capability);
            n += 1;
            cap += is_cap as u32;
            fcap += is_cap as usize;
            if is_cap { if v == Some(g as i128) { ok += 1 } else { wrong += 1 } }
            println!("holdout\tf{f}i{k}\t{}\t{v:?}\t{g}", if is_cap { "capability" } else { "abstain" });
            k += 1;
        }
        fams += (fcap == per) as u32;
    }
    println!("# holdout seed {seed:#x}: {cap}/{n} from capability ({fams}/30 families fully covered), correct {ok}, wrong {wrong}, {:.3} ms total",
             t.elapsed().as_secs_f64() * 1e3);
}

/// Exact rational (num, den), den > 0, reduced; None on overflow or division by zero.
type R = (i128, i128);
fn rq(n: i128, d: i128) -> Option<R> {
    if d == 0 {
        return None;
    }
    let (mut a, mut b) = (n.abs(), d.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let g = a.max(1) * d.signum();
    Some((n / g, d / g))
}
fn rop(x: R, y: R, op: u8) -> Option<R> {
    match op {
        b'+' => rq(x.0.checked_mul(y.1)?.checked_add(y.0.checked_mul(x.1)?)?, x.1.checked_mul(y.1)?),
        b'-' => rq(x.0.checked_mul(y.1)?.checked_sub(y.0.checked_mul(x.1)?)?, x.1.checked_mul(y.1)?),
        b'*' => rq(x.0.checked_mul(y.0)?, x.1.checked_mul(y.1)?),
        _ => rq(x.0.checked_mul(y.1)?, x.1.checked_mul(y.0)?),
    }
}

/// Q12-X: per family, the expression over the text numbers ($k, each at most once) and the
/// constants 1 and 100 (+ - * /, up to 5 leaves) that reproduces the most A1 answers, and the
/// same for the gold answers as a positive control. Exhaustive subset DP, deduplicated by the
/// vector of values over all instances of the family.
fn extract(tasks: &str, answers: &str) {
    let mut ans: HashMap<String, i64> = HashMap::new();
    for l in std::fs::read_to_string(answers).unwrap().lines() {
        let f: Vec<&str> = l.splitn(4, '\t').collect();
        if f.len() == 4 && f[1] == "A1" {
            if let Some(v) = first_int(f[3]) {
                ans.insert(f[0].into(), v);
            }
        }
    }
    let mut fam: std::collections::BTreeMap<usize, Vec<(Vec<R>, i64, Option<i64>)>> = Default::default();
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 5 || f[2] != "A1" {
            continue;
        }
        let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
        let nums: Option<Vec<R>> = numbers(text).iter().map(|q| rq(q.num, q.den)).collect();
        fam.entry(f[1].parse().unwrap()).or_default().push((nums.unwrap(), f[4].parse().unwrap(), ans.get(f[0]).copied()));
    }
    for (family, rows) in fam {
        let k = rows[0].0.len();
        if rows.iter().any(|r| r.0.len() != k) {
            println!("family {family}: varying number count, skipped");
            continue;
        }
        // leaves: text numbers $0..$k-1, then the constants
        const C: [i128; 3] = [1, 4, 100];
        let leaves = k + C.len();
        let leaf = |j: usize, r: &(Vec<R>, i64, Option<i64>)| if j < k { r.0[j] } else { (C[j - k], 1) };
        let name = |j: usize| if j < k { format!("${j}") } else { C[j - k].to_string() };
        let mut by_mask: HashMap<u32, Vec<(Vec<Option<R>>, String)>> = HashMap::new();
        let mut seen: std::collections::HashSet<Vec<Option<R>>> = Default::default();
        for j in 0..leaves {
            let v: Vec<Option<R>> = rows.iter().map(|r| Some(leaf(j, r))).collect();
            seen.insert(v.clone());
            by_mask.entry(1 << j).or_default().push((v, name(j)));
        }
        // constants may repeat (100 twice is useless; keep each leaf once)
        let maxl: u32 = std::env::var("MAXLEAVES").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let mut masks: Vec<u32> = (1..1u32 << leaves).filter(|m| m.count_ones() <= maxl).collect();
        masks.sort_by_key(|m| m.count_ones());
        for &m in &masks {
            if m.count_ones() < 2 {
                continue;
            }
            let mut out = Vec::new();
            let mut a = (m - 1) & m;
            while a > 0 {
                let b = m & !a;
                if a < b {
                    if let (Some(ea), Some(eb)) = (by_mask.get(&a), by_mask.get(&b)) {
                        for (va, sa) in ea {
                            for (vb, sb) in eb {
                                for (op, x, y, sx, sy) in [(b'+', va, vb, sa, sb), (b'*', va, vb, sa, sb), (b'-', va, vb, sa, sb), (b'-', vb, va, sb, sa), (b'/', va, vb, sa, sb), (b'/', vb, va, sb, sa)] {
                                    let v: Vec<Option<R>> = x.iter().zip(y).map(|(p, q)| rop((*p)?, (*q)?, op)).collect();
                                    if v.iter().all(|z| z.is_none()) || !seen.insert(v.clone()) {
                                        continue;
                                    }
                                    out.push((v, format!("({sx} {} {sy})", op as char)));
                                }
                            }
                        }
                    }
                }
                a = (a - 1) & m;
            }
            by_mask.insert(m, out);
        }
        let score = |target: &dyn Fn(&(Vec<R>, i64, Option<i64>)) -> Option<i64>| {
            let mut best = (0usize, String::new());
            for list in by_mask.values() {
                for (v, s) in list {
                    let hit = v.iter().zip(&rows).filter(|(z, r)| matches!((z, target(r)), (Some(z), Some(t)) if z.1 == 1 && z.0 == t as i128)).count();
                    if hit > best.0 || (hit == best.0 && hit > 0 && s.len() < best.1.len()) {
                        best = (hit, s.clone());
                    }
                }
            }
            best
        };
        let n = rows.len();
        let answered = rows.iter().filter(|r| r.2.is_some()).count();
        let correct = rows.iter().filter(|r| r.2 == Some(r.1)).count();
        let (gh, gs) = score(&|r| Some(r.1));
        let (ah, as_) = score(&|r| r.2);
        println!("family {family}: n {n}, A1 answered {answered}, correct {correct} | gold best {gh}/{n} {gs} | A1 best {ah}/{n} {as_} | expressions {}", seen.len());
    }
}

/// Q13-5: on tasks where F1/F2 are not accepted, does a third formalization F3 complete an agreeing pair?
/// answers files: id arm seconds answer (later files override earlier rows).
fn tiebreak(tasks: &str, answers: &[String]) {
    use crocmonster::pipeline::{accepts, formalize};
    let mut ans: HashMap<(String, String), String> = HashMap::new();
    for f in answers {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let c: Vec<&str> = l.split('\t').collect();
            if c.len() >= 4 { ans.insert((c[0].into(), c[1].into()), c[c.len() - 1].into()); }
        }
    }
    let (mut rec, mut wrong, mut n) = (0, 0, 0);
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f[2] != "A1" { continue; }
        let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
        let gold: i64 = f[4].parse().unwrap();
        let x = |arm: &str| formalize(text, ans.get(&(f[0].to_string(), arm.to_string())).map_or("", |s| s.as_str()));
        let (x1, x2, x3) = (x("F1"), x("F2"), x("F3"));
        n += 1;
        let old = accepts(&x1, &x2);
        let pair = [(&x1, &x3), (&x3, &x1), (&x2, &x3), (&x3, &x2)].into_iter().find(|(a, b)| accepts(a, b));
        let v = if old { x1.value } else { pair.and_then(|(a, _)| a.value) };
        let ok = v.and_then(|q| q.integer()) == Some(gold as i128);
        if !old && v.is_some() { if ok { rec += 1 } else { wrong += 1 } }
        let show = |x: &crocmonster::pipeline::Formalized| x.value.map_or("-".into(), |q| q.to_string());
        println!("{}\tgold {gold}\tF1 {} F2 {} F3 {}\told {old}\tnew {}\t{}", f[0], show(&x1), show(&x2), show(&x3),
            v.map_or("ABSTAIN".into(), |q| q.to_string()), if v.is_none() { "-" } else if ok { "OK" } else { "WRONG" });
    }
    println!("# tiebreak: {n} tasks, recovered correct {rec}, recovered wrong {wrong}");
}

/// Why did a dual-accepted instance store no template? Prints both templates, coverage and equivalence.
fn tpl_why(tasks: &str, answers: &str, ids: &[String]) {
    use crocmonster::pipeline::formalize;
    let ans: HashMap<(String, String), String> = std::fs::read_to_string(answers).unwrap().lines()
        .filter_map(|l| { let c: Vec<&str> = l.split('\t').collect(); (c.len() >= 4).then(|| ((c[0].into(), c[1].into()), c[c.len() - 1].into())) })
        .collect();
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f[2] != "A1" || !ids.iter().any(|i| i == f[0]) { continue; }
        let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
        let x: Vec<_> = ["F1", "F2"].iter().map(|a| formalize(text, ans.get(&(f[0].to_string(), a.to_string())).map_or("", |s| s.as_str()))).collect();
        let slots = numbers(text).len();
        println!("{} slots {slots}", f[0]);
        for (k, xi) in x.iter().enumerate() {
            println!("  F{} value {:?} covered {} unused {:?}\n     tpl {:?}", k + 1, xi.value.map(|q| q.to_string()), xi.covered, xi.unused.as_ref().map(|u| u.iter().map(|q| q.to_string()).collect::<Vec<_>>()), xi.tpl);
        }
        if let (Some(a), Some(b)) = (&x[0].tpl, &x[1].tpl) { println!("  equivalent {}", equivalent(a, b, slots, 8)); }
    }
}

/// Q13-10: would one formalization alone be safe when it parses, covers the text and is an integer?
/// args: pairs tasks.tsv answers.tsv ...; prints per arm the confusion of that rule against gold.
fn single(files: &[String]) {
    use crocmonster::pipeline::formalize;
    let mut stat: HashMap<String, [u32; 4]> = HashMap::new(); // [rule&right, rule&wrong, norule&right, norule&wrong]
    for pair in files.chunks(2) {
        let ans: HashMap<(String, String), String> = std::fs::read_to_string(&pair[1]).unwrap().lines()
            .filter_map(|l| { let c: Vec<&str> = l.split('\t').collect(); (c.len() >= 4).then(|| ((c[0].into(), c[1].into()), c[c.len() - 1].into())) })
            .collect();
        for l in std::fs::read_to_string(&pair[0]).unwrap().lines() {
            let f: Vec<&str> = l.split('\t').collect();
            if f[2] != "A1" { continue; }
            let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
            let gold: i128 = f[4].parse().unwrap();
            for arm in ["F1", "F2", "F3"] {
                let Some(a) = ans.get(&(f[0].to_string(), arm.to_string())) else { continue };
                let x = formalize(text, a);
                let Some(v) = x.value else { continue };
                let rule = x.covered && v.integer().is_some();
                let right = v.integer() == Some(gold);
                let e = stat.entry(arm.to_string()).or_default();
                e[if rule { 0 } else { 2 } + if right { 0 } else { 1 }] += 1;
                if rule && !right { println!("rule-but-wrong {} {arm} {} gold {gold}", f[0], v); }
            }
        }
    }
    for (arm, e) in &stat { println!("# {arm}: rule right {} wrong {} | not rule right {} wrong {}", e[0], e[1], e[2], e[3]); }
}

/// Q13-17: of the dual-accepted answers, how many have F1/F2 templates that differ as functions
/// (agreement only at the stated numbers, ADMITOR Theorem 1 transfer), split by correctness.
fn resample_eval(files: &[String]) {
    use crocmonster::formal::{equivalent, numbers};
    use crocmonster::pipeline::{accepts, formalize};
    let mut t: HashMap<&str, u32> = HashMap::new();
    for pair in files.chunks(2) {
        let ans: HashMap<(String, String), String> = std::fs::read_to_string(&pair[1]).unwrap().lines()
            .filter_map(|l| { let c: Vec<&str> = l.split('\t').collect(); (c.len() >= 4).then(|| ((c[0].into(), c[1].into()), c[c.len() - 1].into())) })
            .collect();
        for l in std::fs::read_to_string(&pair[0]).unwrap().lines() {
            let f: Vec<&str> = l.split('\t').collect();
            if f[2] != "A1" { continue; }
            let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
            let Ok(gold) = f[4].parse::<i128>() else { continue };
            let (Some(a1), Some(a2)) = (ans.get(&(f[0].to_string(), "F1".into())), ans.get(&(f[0].to_string(), "F2".into()))) else { continue };
            let (x1, x2) = (formalize(text, a1), formalize(text, a2));
            if !accepts(&x1, &x2) { continue; }
            let right = x1.value.and_then(|q| q.integer()) == Some(gold);
            let k = match (&x1.tpl, &x2.tpl) {
                (Some(p), Some(q)) => if equivalent(p, q, numbers(text).len(), 8) { "equivalent" } else { println!("differ {} right={right}", f[0]); "DIFFER" },
                _ => "no-template",
            };
            *t.entry(if right { k } else { match k { "equivalent" => "WRONG equivalent", "DIFFER" => "WRONG DIFFER", _ => "WRONG no-template" } }).or_default() += 1;
        }
    }
    let mut v: Vec<_> = t.into_iter().collect(); v.sort();
    for (k, n) in v { println!("# dual-accepted {k}: {n}"); }
}

/// Q13-15: how many failed formalizations are repaired by renaming an undefined name to the unique
/// defined name within edit distance 2 (pairs tasks answers ...).
fn typo_eval(files: &[String]) {
    use crocmonster::pipeline::formalize;
    let (mut failed, mut fixable, mut right, mut wrong) = (0, 0, 0, 0);
    for pair in files.chunks(2) {
        let ans: HashMap<(String, String), String> = std::fs::read_to_string(&pair[1]).unwrap().lines()
            .filter_map(|l| { let c: Vec<&str> = l.split('\t').collect(); (c.len() >= 4).then(|| ((c[0].into(), c[1].into()), c[c.len() - 1].into())) })
            .collect();
        for l in std::fs::read_to_string(&pair[0]).unwrap().lines() {
            let f: Vec<&str> = l.split('\t').collect();
            if f[2] != "A1" { continue; }
            let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
            let Ok(gold) = f[4].parse::<i128>() else { continue };
            for arm in ["F1", "F2"] {
                let Some(a) = ans.get(&(f[0].to_string(), arm.to_string())) else { continue };
                if a.trim().is_empty() || formalize(text, a).value.is_some() { continue; }
                failed += 1;
                if std::env::var("TYPO_SHOW").is_ok() { println!("fail {} {arm}: {}", f[0], &a.chars().take(160).collect::<String>()); }
                let Some(b) = crocmonster::formal::repair_names(a) else { continue };
                fixable += 1;
                let v = formalize(text, &b).value.and_then(|q| q.integer());
                if v == Some(gold) { right += 1 } else { wrong += 1 }
                println!("typo {} {arm} -> {v:?} gold {gold}", f[0]);
            }
        }
    }
    println!("# failed {failed}, repaired {fixable}: right {right}, wrong/none {wrong}");
}

/// Q13-11: unit-consistency verdict of every stored formalization against gold (pairs tasks answers ...).
fn units_eval(files: &[String]) {
    use crocmonster::units::{check, Verdict};
    let mut t: HashMap<(bool, &str), u32> = HashMap::new();
    for pair in files.chunks(2) {
        let ans: HashMap<(String, String), String> = std::fs::read_to_string(&pair[1]).unwrap().lines()
            .filter_map(|l| { let c: Vec<&str> = l.split('\t').collect(); (c.len() >= 4).then(|| ((c[0].into(), c[1].into()), c[c.len() - 1].into())) })
            .collect();
        for l in std::fs::read_to_string(&pair[0]).unwrap().lines() {
            let f: Vec<&str> = l.split('\t').collect();
            if f[2] != "A1" { continue; }
            let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
            let gold: i128 = f[4].parse().unwrap();
            for arm in ["F1", "F2", "F3"] {
                let Some(a) = ans.get(&(f[0].to_string(), arm.to_string())) else { continue };
                let mut a2 = a.replace(';', "\n");
                for (u, r) in [("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")] { a2 = a2.replace(u, r); }
                let Some(p) = crocmonster::formal::Program::parse(&a2) else { continue };
                let Some((v, _)) = p.eval() else { continue };
                let right = v.integer() == Some(gold);
                let verdict = check(text, &p);
                let key = match verdict { Verdict::Consistent => "consistent", Verdict::Inconsistent => "INCONSISTENT", Verdict::Unknown => "unknown" };
                *t.entry((right, key)).or_default() += 1;
                if right == (verdict == Verdict::Inconsistent) { println!("{} {} {arm} value {} gold {gold} {key}", pair[0].rsplit('/').nth(1).unwrap_or(""), f[0], v); }
            }
        }
    }
    let mut keys: Vec<_> = t.into_iter().collect();
    keys.sort();
    for ((right, k), n) in keys { println!("# {} {k}: {n}", if right { "right" } else { "wrong" }); }
}
