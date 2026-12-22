//! CrocSymbol: typed, versioned symbols as plain RustedDuck version objects.
//!
//! The object kind carries the class, the payload is the canonical encoding,
//! RustedDuck's payload digest is the content identity and its commits are the
//! versions. No second identity, store or version scheme is added here.

use crate::ir::{Limits, Program, Value};
use rustedduck::version::{CommitId, KnowledgeError, ObjectKey, ObjectKind, Revision, VersionStore};
use std::ops::Range;

/// The four symbol classes of CROCMOA.md, section 3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Symbol {
    /// Bytes or text as found.
    Lexical(Vec<u8>),
    /// A concept or statement, kept as its exact text.
    Semantic(String),
    /// An exact algebraic value.
    Algebraic(Value),
    /// A typed program that can be run after decoding.
    Executable(Program),
}

pub(crate) const SEGMENT: &str = "croc:seg:";
const DOCUMENT: &str = "croc:doc:";
const MAX_SEGMENT: usize = 4096;

impl Symbol {
    /// Key of a named symbol. Names are unique within one class.
    pub fn key(&self, name: &str) -> ObjectKey {
        let kind = match self {
            Symbol::Lexical(_) => ObjectKind::Source,
            Symbol::Semantic(_) => ObjectKind::Fact,
            Symbol::Algebraic(_) => ObjectKind::Constraint,
            Symbol::Executable(_) => ObjectKind::Procedure,
        };
        ObjectKey::new(kind, format!("croc:sym:{name}"))
    }

    pub fn encode(&self) -> Vec<u8> {
        match self {
            Symbol::Lexical(b) => b.clone(),
            Symbol::Semantic(s) => s.as_bytes().to_vec(),
            Symbol::Algebraic(v) => v.encode(),
            Symbol::Executable(p) => p.encode(),
        }
    }

    /// Inverse of [`Symbol::encode`]; `None` for invalid bytes or other kinds.
    pub fn decode(kind: ObjectKind, bytes: &[u8], limits: Limits) -> Option<Self> {
        Some(match kind {
            ObjectKind::Source => Symbol::Lexical(bytes.to_vec()),
            ObjectKind::Fact => Symbol::Semantic(std::str::from_utf8(bytes).ok()?.to_owned()),
            ObjectKind::Constraint => Symbol::Algebraic(Value::decode(bytes)?),
            ObjectKind::Procedure => Symbol::Executable(Program::decode(bytes, limits)?),
            _ => return None,
        })
    }
}

pub(crate) type Object = (ObjectKey, Vec<u8>);

/// A document split into content-addressed lexical symbols.
#[derive(Debug)]
pub struct Document {
    pub revision: Revision,
    /// Byte range and symbol of every segment, in document order.
    pub segments: Vec<(Range<usize>, Revision)>,
    pub(crate) objects: Vec<Object>,
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn segment_key(digest: &[u8; 32]) -> ObjectKey {
    ObjectKey::new(ObjectKind::Source, format!("{SEGMENT}{}", hex(digest)))
}

pub fn document_key(name: &str) -> ObjectKey {
    ObjectKey::new(ObjectKind::State, format!("{DOCUMENT}{name}"))
}

/// Cuts after blank lines, and after `MAX_SEGMENT` bytes at the latest.
fn cut(bytes: &[u8]) -> Vec<Range<usize>> {
    let (mut out, mut start) = (vec![], 0);
    for end in 1..=bytes.len() {
        let paragraph = bytes[start..end].ends_with(b"\n\n") && bytes.get(end) != Some(&b'\n');
        if paragraph || end - start == MAX_SEGMENT || end == bytes.len() {
            out.push(start..end);
            start = end;
        }
    }
    out
}

impl Document {
    /// The manifest stores total length, whole digest and, per segment, digest
    /// and length. The text itself is stored once, in the segments.
    pub fn new(name: &str, bytes: &[u8]) -> Result<Self, KnowledgeError> {
        let mut manifest = (bytes.len() as u64).to_le_bytes().to_vec();
        manifest.extend(VersionStore::payload_digest(bytes));
        let (mut segments, mut objects) = (vec![], vec![]);
        for range in cut(bytes) {
            let payload = &bytes[range.clone()];
            let digest = VersionStore::payload_digest(payload);
            manifest.extend(digest);
            manifest.extend((payload.len() as u32).to_le_bytes());
            let key = segment_key(&digest);
            segments.push((range, Revision { key: key.clone(), digest }));
            objects.push((key, payload.to_vec()));
        }
        let revision = Revision::from_payload(document_key(name), &manifest)?;
        objects.push((revision.key.clone(), manifest));
        Ok(Self { revision, segments, objects })
    }
}

/// Segments named by a stored manifest: byte range and key.
pub(crate) fn manifest(bytes: &[u8]) -> Option<Vec<(Range<usize>, ObjectKey)>> {
    let (head, parts) = bytes.split_at_checked(40)?;
    if parts.len() % 36 != 0 {
        return None;
    }
    let (mut out, mut at) = (Vec::with_capacity(parts.len() / 36), 0usize);
    for part in parts.chunks_exact(36) {
        let len = u32::from_le_bytes(part[32..].try_into().ok()?) as usize;
        let end = at.checked_add(len)?;
        out.push((at..end, segment_key(part[..32].try_into().ok()?)));
        at = end;
    }
    (at as u64 == u64::from_le_bytes(head[..8].try_into().ok()?)).then_some(out)
}

pub(crate) fn is_document(key: &ObjectKey) -> bool {
    key.kind == ObjectKind::State && key.name.starts_with(DOCUMENT)
}

pub(crate) fn is_segment(key: &ObjectKey) -> bool {
    key.kind == ObjectKind::Source && key.name.starts_with(SEGMENT)
}

/// Original bytes of a document at any stored version. `None` if it does not
/// exist there or if a segment or the whole does not match its digest.
pub fn reconstruct(store: &VersionStore, at: CommitId, name: &str) -> Option<Vec<u8>> {
    let bytes = store.get(at, &document_key(name)).ok()??;
    let mut out = vec![];
    for (range, key) in manifest(bytes)? {
        let segment = store.get(at, &key).ok()??;
        if segment.len() != range.len() {
            return None;
        }
        out.extend_from_slice(segment);
    }
    // The digest of the whole also covers every segment.
    (VersionStore::payload_digest(&out)[..] == bytes[8..40]).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_cover_the_input_exactly() {
        let long = "x".repeat(3 * MAX_SEGMENT + 5);
        for text in ["", "a", "\n\n", "\n\n\n\n", "a\n\n\nb\n\n", "a\n\nb", long.as_str()] {
            let ranges = cut(text.as_bytes());
            let mut at = 0;
            for r in &ranges {
                assert!(r.start == at && r.end > at && r.len() <= MAX_SEGMENT);
                at = r.end;
            }
            assert_eq!(at, text.len());
        }
        assert_eq!(cut(b"a\n\n\nb\n\nc"), vec![0..4, 4..7, 7..8]);
    }

    #[test]
    fn invalid_manifests_are_rejected() {
        let doc = Document::new("d", b"one\n\ntwo").unwrap();
        let bytes = &doc.objects.last().unwrap().1;
        assert_eq!(manifest(bytes).unwrap().len(), 2);
        for end in 0..bytes.len() {
            assert!(manifest(&bytes[..end]).is_none(), "{end}");
        }
        let mut huge = bytes.clone();
        huge[72..76].fill(255);
        assert!(manifest(&huge).is_none());
    }

    #[test]
    fn altered_or_missing_segments_prevent_reconstruction() {
        use rustedduck::version::Edit;
        let text = b"one\n\ntwo";
        let doc = Document::new("d", text).unwrap();
        let put = |objects: &[Object]| {
            let mut store = VersionStore::new();
            let edits = objects.iter().map(|(k, b)| Edit::Put(k.clone(), b.clone())).collect();
            let at = store.commit("main", store.genesis(), edits, "").unwrap();
            reconstruct(&store, at, "d")
        };
        assert_eq!(put(&doc.objects).unwrap(), text);
        assert_eq!(put(&doc.objects[1..]), None);
        let mut altered = doc.objects.clone();
        altered[1].1 = b"owt".to_vec();
        assert_eq!(put(&altered), None);
    }
}
