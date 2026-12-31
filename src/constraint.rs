//! Constraint answers constructed from their conditions (Q11 T6, owner point 1):
//! decide with RustedDuck's exact factor kernel, rebuild a witness by
//! self-reduction, and accept it only after checking every constraint.
//!
//! The kernel (`rustedduck::evaluate_projected`) already eliminates private
//! variables, probes affine support hulls and plans bounded-width
//! elimination. This module only translates constraints into factors. An UNSAT
//! answer carries no certificate yet (ponytail: add a GF(2) refutation for pure
//! XOR systems when a caller needs one).

use rustedduck::{evaluate_projected, evaluate_projected_with_learner, Error, ExecutionLearner, Factor, Key, Semiring, Var};
use std::sync::Mutex;

/// Learned pair-contraction strategy (RustedDuck `ExecutionLearner`) shared by every kernel count of this process.
/// `None` = learning off, the planner's own choice (baseline). The learner only chooses between admissible exact
/// plans, so a count is the same with or without it; only its run time can differ.
static LEARNER: Mutex<Option<ExecutionLearner>> = Mutex::new(None);

fn parse(text: &str) -> ExecutionLearner {
    ExecutionLearner::restore(&text.split(';').filter_map(|r| {
        let v: Vec<u128> = r.split(',').filter_map(|x| x.parse().ok()).collect();
        <[u128; 7]>::try_from(v).ok()
    }).collect::<Vec<_>>())
}

fn encode(l: &ExecutionLearner) -> String {
    l.snapshot().iter().map(|r| r.iter().map(u128::to_string).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";")
}

/// Installs a learner restored from its text form (`learner_text`), an empty learner for `Some("")`, or none (baseline).
pub fn learner_install(text: Option<&str>) {
    if let Ok(mut g) = LEARNER.lock() { *g = text.map(parse); }
}

/// Text form and observation count of the installed learner (None when learning is off or a count holds it).
pub fn learner_text() -> Option<(String, u64)> {
    let g = LEARNER.lock().ok()?;
    g.as_ref().map(|l| (encode(l), l.observations()))
}

/// One condition over Boolean variables `0..vars`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// Exactly one of the variables is true.
    ExactOne(Vec<Var>),
    /// The XOR of the variables equals the parity.
    Xor(Vec<Var>, bool),
    /// Disjunction of literals `(var, positive)`.
    Clause(Vec<(Var, bool)>),
}

impl Constraint {
    fn scope(&self) -> Vec<Var> {
        let mut s: Vec<Var> = match self {
            Self::ExactOne(v) | Self::Xor(v, _) => v.clone(),
            Self::Clause(l) => l.iter().map(|p| p.0).collect(),
        };
        s.sort_unstable();
        s.dedup();
        s
    }

    pub fn holds(&self, x: &[bool]) -> bool {
        match self {
            Self::ExactOne(v) => v.iter().filter(|&&i| x[i as usize]).count() == 1,
            Self::Xor(v, p) => v.iter().fold(false, |a, &i| a ^ x[i as usize]) == *p,
            Self::Clause(l) => l.iter().any(|&(i, pos)| x[i as usize] == pos),
        }
    }

    /// Support of the constraint as a factor. Arity must stay small.
    fn factor<S: Semiring>(&self) -> Result<Factor<S>, Error> {
        let scope = self.scope();
        assert!(scope.len() <= 20, "constraint arity {} too large", scope.len());
        let mut x = vec![false; scope.iter().max().map_or(0, |&m| m as usize + 1)];
        let rows = (0u64..1 << scope.len()).filter_map(|bits| {
            for (j, &v) in scope.iter().enumerate() {
                x[v as usize] = bits >> j & 1 == 1;
            }
            self.holds(&x).then(|| {
                let key: Vec<Key> = (0..scope.len()).map(|j| bits >> j & 1).collect();
                (key, S::one())
            })
        });
        let rows: Vec<_> = rows.collect();
        Factor::new(scope, rows)
    }
}

#[derive(Clone, Debug)]
pub struct Instance {
    pub vars: u32,
    pub constraints: Vec<Constraint>,
}

/// Work counters of one solve, for the cost ledger.
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    pub kernel_calls: u32,
    pub checks: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// A witness that passed the check of every constraint.
    Sat(Vec<bool>),
    /// The kernel found no support (no certificate attached).
    Unsat,
}

impl Instance {
    pub fn check(&self, x: &[bool]) -> bool {
        x.len() == self.vars as usize && self.constraints.iter().all(|c| c.holds(x))
    }

    /// Existence through the count semiring: RustedDuck's affine and counting
    /// paths require a natural-number quotient, which `bool` does not provide
    /// as a semiring. On overflow, fall back to `bool`.
    fn satisfiable(&self, pins: &[(Var, bool)]) -> Result<bool, Error> {
        match self.count_support::<u128>(pins) {
            Ok(c) => Ok(c != 0),
            Err(_) => self.count_support::<bool>(pins),
        }
    }

    fn count_support<S: Semiring>(&self, pins: &[(Var, bool)]) -> Result<S, Error> {
        let mut f: Vec<Factor<S>> =
            self.constraints.iter().map(Constraint::factor).collect::<Result<_, _>>()?;
        for &(v, b) in pins {
            f.push(Factor::new(vec![v], [(vec![b as Key], S::one())])?);
        }
        // ponytail: a concurrent count finds the learner taken and runs the baseline plan; per-thread learners if that matters
        let taken = LEARNER.lock().ok().and_then(|mut g| g.take());
        let r = match taken {
            Some(mut l) => {
                let r = evaluate_projected_with_learner(f, &[], &mut l);
                if let Ok(mut g) = LEARNER.lock() { *g = Some(l); }
                r?
            }
            None => evaluate_projected(f, &[])?,
        };
        Ok(r.rows().get(&Vec::new()).cloned().unwrap_or_else(S::zero))
    }

    /// Number of satisfying assignments of all `vars` variables: the kernel
    /// counts over the constrained ones, each free variable doubles it.
    pub fn count(&self) -> Result<u128, Error> {
        let mut used = vec![false; self.vars as usize];
        for c in &self.constraints {
            for v in c.scope() {
                used[v as usize] = true;
            }
        }
        let free = used.iter().filter(|u| !**u).count() as u32;
        let c = self.count_support::<u128>(&[])?;
        c.checked_mul(1u128.checked_shl(free).ok_or(Error::Overflow)?).ok_or(Error::Overflow)
    }

    /// Decide, then rebuild a witness one variable at a time (one kernel call
    /// per constrained variable) and check it.
    pub fn solve(&self) -> Result<(Answer, Work), Error> {
        let mut work = Work { kernel_calls: 1, checks: 0 };
        if !self.satisfiable(&[])? {
            return Ok((Answer::Unsat, work));
        }
        let mut used = vec![false; self.vars as usize];
        for c in &self.constraints {
            for v in c.scope() {
                used[v as usize] = true;
            }
        }
        let mut pins = Vec::new();
        for v in 0..self.vars {
            if !used[v as usize] {
                continue;
            }
            pins.push((v, false));
            work.kernel_calls += 1;
            if !self.satisfiable(&pins)? {
                pins.last_mut().expect("just pushed").1 = true;
            }
        }
        let mut x = vec![false; self.vars as usize];
        for (v, b) in pins {
            x[v as usize] = b;
        }
        work.checks = self.constraints.len() as u32;
        assert!(self.check(&x), "kernel said SAT but the rebuilt witness fails");
        Ok((Answer::Sat(x), work))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Constraint::*;

    fn brute(inst: &Instance) -> bool {
        (0u64..1 << inst.vars).any(|b| {
            let x: Vec<bool> = (0..inst.vars).map(|i| b >> i & 1 == 1).collect();
            inst.check(&x)
        })
    }

    #[test]
    fn agrees_with_brute_force() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut next = |m: u32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m as u64) as u32
        };
        for round in 0..300 {
            let vars = 4 + next(7);
            let mut cs = Vec::new();
            for _ in 0..(1 + next(8)) {
                let k = 2 + next(2);
                let mut v: Vec<Var> = (0..k).map(|_| next(vars)).collect();
                v.sort_unstable();
                v.dedup();
                cs.push(match next(3) {
                    0 => ExactOne(v),
                    1 => Xor(v, next(2) == 1),
                    _ => Clause(v.into_iter().map(|i| (i, next(2) == 1)).collect()),
                });
            }
            let inst = Instance { vars, constraints: cs };
            let (a, _) = inst.solve().unwrap();
            assert_eq!(matches!(a, Answer::Sat(_)), brute(&inst), "round {round}: {inst:?}");
            let n = (0u64..1 << inst.vars)
                .filter(|b| inst.check(&(0..inst.vars).map(|i| b >> i & 1 == 1).collect::<Vec<_>>()))
                .count() as u128;
            assert_eq!(inst.count().unwrap(), n, "count, round {round}");
        }
    }

    #[test]
    fn learned_strategy_keeps_counts_exact_and_round_trips() {
        learner_install(Some(""));
        let mut s = 0x2545f4914f6cdd1du64;
        let mut next = |m: u32| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % m as u64) as u32 };
        for round in 0..200 {
            let vars = 6 + next(5);
            let cs: Vec<Constraint> = (0..2 + next(6)).map(|_| {
                let mut v: Vec<Var> = (0..2 + next(2)).map(|_| next(vars)).collect();
                v.sort_unstable();
                v.dedup();
                if next(2) == 0 { Xor(v, next(2) == 1) } else { Clause(v.into_iter().map(|i| (i, next(2) == 1)).collect()) }
            }).collect();
            let inst = Instance { vars, constraints: cs };
            let n = (0u64..1 << vars).filter(|b| inst.check(&(0..vars).map(|i| b >> i & 1 == 1).collect::<Vec<_>>())).count() as u128;
            assert_eq!(inst.count().unwrap(), n, "learned count, round {round}");
        }
        // the stored text form restores the same learner (other tests may count concurrently: compare one snapshot)
        // on these Boolean counts private variables are eliminated before any join, so the planner never offers an
        // accelerated plan and the learner has nothing to choose: it stays empty and the baseline plan runs
        let (text, obs) = (0..100_000).find_map(|_| { std::thread::yield_now(); learner_text() }).expect("learner installed");
        assert_eq!((text.as_str(), obs), ("", 0));
        // text form round trip (rows: input, reduction, matched, plan, slot, samples, nanos)
        let state = "3,2,1,1,0,2,900;3,2,1,1,1,2,400";
        assert_eq!(encode(&parse(state)), state);
        assert_eq!(parse(state).observations(), 4);
        assert_eq!(parse("1,2,x;9").observations(), 0, "malformed rows are skipped");
        learner_install(None);
        assert!(learner_text().is_none(), "off = baseline planner");
    }
}
