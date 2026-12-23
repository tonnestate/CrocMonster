//! Hardware profile (INTERFACES.md `Profile`, owner CrocHAL; Q2, ledger/q2_audit.md D3).
//!
//! A profile is a list of measured or inferred numbers, keyed by a signature of everything that can change them:
//! raw CPUID leaves (vendor, family/model, feature flags, cache descriptors), the operating-system state XCR0, the kernel
//! release and this crate's version. A profile whose signature differs from the running host is invalid and must be
//! measured again; a profile with the same signature is re-checked with a few quick measurements before use, because a
//! virtual machine can move to other hardware without any CPUID change.
use std::fmt::Write as _;

/// How a number was obtained. No hardware counters exist on the reference host, so cycles are always inferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Measured,
    Inferred,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    pub value: f64,
    pub unit: String,
    pub label: Label,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub signature: String,
    pub entries: Vec<Entry>,
}

/// Everything the signature covers, as text, so that a change can be read off.
pub fn host_facts() -> String {
    let mut s = String::new();
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid_count;
        let leaf = |l: u32, sub: u32| __cpuid_count(l, sub);
        let max = leaf(0, 0).eax;
        for l in [0u32, 1, 7, 0x8000_0001] {
            if l > max && l < 0x8000_0000 { continue; }
            let r = leaf(l, 0);
            // Leaf 1 ebx holds the APIC id of the core this runs on: masked, it changes between runs.
            let ebx = if l == 1 { r.ebx & 0xffff } else { r.ebx };
            let _ = writeln!(s, "cpuid {l:#x}: {:08x} {ebx:08x} {:08x} {:08x}", r.eax, r.ecx, r.edx);
        }
        for sub in 0..8 {
            let r = leaf(4, sub);
            if r.eax & 31 == 0 { break; }
            let _ = writeln!(s, "cpuid 0x4.{sub}: {:08x} {:08x} {:08x}", r.eax & !(0xfff << 14 | 0x3f << 26), r.ebx, r.ecx);
        }
        if leaf(1, 0).ecx >> 27 & 1 == 1 {
            let (lo, hi): (u32, u32);
            // SAFETY: XGETBV with ECX = 0 is defined whenever CPUID reports OSXSAVE, checked above.
            unsafe { std::arch::asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") hi, options(nomem, nostack)) };
            let _ = writeln!(s, "xcr0: {:#x}", u64::from(hi) << 32 | u64::from(lo));
        }
    }
    let os = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let _ = writeln!(s, "kernel: {}", os.trim());
    let _ = writeln!(s, "crocmonster: {}", env!("CARGO_PKG_VERSION"));
    s
}

/// Hex BLAKE3 of the facts.
pub fn signature(facts: &str) -> String {
    blake3::hash(facts.as_bytes()).to_hex().to_string()
}

impl Profile {
    pub fn new(signature: String) -> Self {
        Self { signature, entries: vec![] }
    }

    /// Add an entry; a re-measured name replaces the old value.
    pub fn add(&mut self, name: &str, value: f64, unit: &str, label: Label) {
        self.entries.retain(|e| e.name != name);
        self.entries.push(Entry { name: name.into(), value, unit: unit.into(), label });
    }

    pub fn get(&self, name: &str) -> Option<f64> {
        self.entries.iter().find(|e| e.name == name).map(|e| e.value)
    }

    /// One line per entry: name, value (exact, as bits), unit, label.
    pub fn encode(&self) -> Vec<u8> {
        let mut s = format!("profile {}\n", self.signature);
        for e in &self.entries {
            let label = match e.label { Label::Measured => "measured", Label::Inferred => "inferred" };
            let _ = writeln!(s, "{}\t{:016x}\t{}\t{}\t{}", e.name, e.value.to_bits(), e.unit, label, e.value);
        }
        s.into_bytes()
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut lines = text.lines();
        let signature = lines.next()?.strip_prefix("profile ")?.to_string();
        let mut entries = vec![];
        for line in lines {
            let f: Vec<&str> = line.split('\t').collect();
            let label = match *f.get(3)? { "measured" => Label::Measured, "inferred" => Label::Inferred, _ => return None };
            entries.push(Entry { name: f[0].into(), value: f64::from_bits(u64::from_str_radix(f.get(1)?, 16).ok()?), unit: f.get(2)?.to_string(), label });
        }
        Some(Self { signature, entries })
    }

    /// Names of the entries whose quick re-measurement differs by more than `tolerance` (relative), or that are missing.
    pub fn revalidate(&self, quick: &[(&str, f64)], tolerance: f64) -> Vec<String> {
        quick.iter().filter(|(n, v)| self.get(n).is_none_or(|old| ((v - old) / old).abs() > tolerance))
            .map(|(n, _)| n.to_string()).collect()
    }
}

/// Persistence in RustedDuck's durable version store: one object per signature.
#[cfg(unix)]
pub mod persist {
    use super::Profile;
    use crate::version::{DurableVersionLimits, DurableVersionStore, ObjectKey, ObjectKind, ObjectTxLimits, ReadViewLimits};
    use std::path::Path;

    fn key(signature: &str) -> ObjectKey {
        ObjectKey::new(ObjectKind::Source, format!("croc:profile:{signature}"))
    }

    pub fn save(dir: &Path, p: &Profile) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let view = ReadViewLimits { max_objects: usize::MAX, max_payload_bytes: usize::MAX };
        let mut db = DurableVersionStore::open(dir, DurableVersionLimits::default()).map_err(|e| format!("{e:?}"))?;
        let mut tx = db.begin_object_transaction("main", view, ObjectTxLimits::default()).map_err(|e| format!("{e:?}"))?;
        tx.put(key(&p.signature), p.encode()).map_err(|e| format!("{e:?}"))?;
        db.commit_object_transaction(tx, "profile", ObjectTxLimits::default()).map_err(|e| format!("{e:?}"))?;
        Ok(())
    }

    /// The stored profile for this signature, if any.
    pub fn load(dir: &Path, signature: &str) -> Result<Option<Profile>, String> {
        if !dir.exists() { return Ok(None); }
        let db = DurableVersionStore::open(dir, DurableVersionLimits::default()).map_err(|e| format!("{e:?}"))?;
        let s = db.store().map_err(|e| format!("{e:?}"))?;
        let Ok(at) = s.head("main") else { return Ok(None) };
        let bytes = s.get(at, &key(signature)).map_err(|e| format!("{e:?}"))?.map(|b| b.to_vec());
        Ok(bytes.and_then(|b| Profile::decode(&b)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_follows_the_facts() {
        let facts = host_facts();
        assert_eq!(signature(&facts), signature(&host_facts()), "stable on one host");
        let changed = facts.replacen("xcr0", "xcr0 changed", 1).replacen("kernel", "kernel changed", 1);
        assert_ne!(signature(&facts), signature(&changed), "a changed fact changes the signature");
    }

    #[test]
    fn round_trip_and_revalidation() {
        let mut p = Profile::new(signature(&host_facts()));
        p.add("clock", 2.379, "GHz", Label::Inferred);
        p.add("chase 96 KiB", 5.07, "ns", Label::Measured);
        p.add("odd", 0.1 + 0.2, "x", Label::Measured);
        p.add("clock", 2.38, "GHz", Label::Inferred);
        assert_eq!((p.get("clock"), p.entries.len()), (Some(2.38), 3), "re-measuring replaces");
        assert_eq!(Profile::decode(&p.encode()).unwrap(), p, "exact round trip, also for inexact decimals");
        assert!(p.revalidate(&[("clock", 2.3), ("chase 96 KiB", 5.5)], 0.15).is_empty());
        assert_eq!(p.revalidate(&[("clock", 1.8), ("missing", 1.0)], 0.15), ["clock", "missing"]);
    }

    #[cfg(unix)]
    #[test]
    fn persists_in_rustedduck() {
        let dir = std::env::temp_dir().join(format!("croc-profile-{}", std::process::id()));
        let mut p = Profile::new(signature(&host_facts()));
        p.add("clock", 2.379, "GHz", Label::Inferred);
        persist::save(&dir, &p).unwrap();
        assert_eq!(persist::load(&dir, &p.signature).unwrap(), Some(p.clone()));
        assert_eq!(persist::load(&dir, "other").unwrap(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
