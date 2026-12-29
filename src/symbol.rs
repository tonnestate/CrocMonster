//! CrocSymbol: typed, versioned symbols as plain RustedDuck version objects.
//!
//! The object kind carries the class, the payload is the canonical encoding,
//! RustedDuck's payload digest is the content identity and its commits are the
//! versions. No second identity, store or version scheme is added here.

use crate::ir::{Limits, Program, Value};
use crate::runs::BATCH;
use rustedduck::version::{
    CommitId, KnowledgeError, ObjectKey, ObjectKind, PayloadHasher, Revision, VersionDigest, VersionStore,
};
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
pub(crate) const DOCUMENT: &str = "croc:doc:";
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

pub(crate) fn segment_key(digest: &[u8; 32]) -> ObjectKey {
    ObjectKey::new(ObjectKind::Source, format!("{SEGMENT}{}", hex(digest)))
}

pub fn document_key(name: &str) -> ObjectKey {
    ObjectKey::new(ObjectKind::State, format!("{DOCUMENT}{name}"))
}

/// Cuts after blank lines, and after `MAX_SEGMENT` bytes at the latest. All
/// ranges but the last stay the same when more bytes follow.
pub(crate) fn cut(bytes: &[u8]) -> Vec<Range<usize>> {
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

/// One manifest entry: digest and length of a segment.
pub(crate) type Entry = [u8; 36];
/// Longer documents list their segments in separate parts of this many.
pub(crate) const PART: usize = 4096;
const LONG: &[u8; 8] = b"crocdoc2";

pub(crate) fn entry(digest: &VersionDigest, len: usize) -> Entry {
    let mut e = [0; 36];
    e[..32].copy_from_slice(digest);
    e[32..].copy_from_slice(&(len as u32).to_le_bytes());
    e
}

pub(crate) fn entry_len(e: &Entry) -> usize {
    u32::from_le_bytes(e[32..].try_into().expect("4 bytes")) as usize
}

#[cfg(test)]
pub(crate) fn entry_key(e: &Entry) -> ObjectKey {
    segment_key(e[..32].try_into().expect("32 bytes"))
}

/// Builds a manifest from segments in document order. At most one part is
/// held in memory, plus 40 bytes for every finished one.
pub(crate) struct ManifestBuilder {
    hash: PayloadHasher,
    len: u64,
    entries: Vec<Entry>,
    parts: Vec<u8>,
}

impl ManifestBuilder {
    pub fn new() -> Self {
        Self { hash: VersionStore::payload_hasher(), len: 0, entries: vec![], parts: vec![] }
    }

    /// Adds a segment. Returns the part it completes the list of, if any:
    /// its number, entries and object.
    pub fn push(&mut self, digest: &VersionDigest, bytes: &[u8]) -> Option<(u32, Vec<Entry>, Object)> {
        let full = (self.entries.len() == PART).then(|| self.close());
        self.hash.update(bytes);
        self.len += bytes.len() as u64;
        self.entries.push(entry(digest, bytes.len()));
        full
    }

    fn close(&mut self) -> (u32, Vec<Entry>, Object) {
        let number = (self.parts.len() / 40) as u32;
        let entries = std::mem::take(&mut self.entries);
        let bytes = entries.as_flattened().to_vec();
        let digest = VersionStore::payload_digest(&bytes);
        self.parts.extend(digest);
        self.parts.extend(self.len.to_le_bytes());
        (number, entries, (part_key(&digest), bytes))
    }

    /// The last part, its object unless it is inside the manifest, and the
    /// manifest itself.
    pub fn finish(mut self) -> (u32, Vec<Entry>, Option<Object>, Vec<u8>) {
        let mut manifest = vec![];
        let (number, entries, object) = if self.parts.is_empty() {
            (0, std::mem::take(&mut self.entries), None)
        } else {
            manifest.extend(LONG);
            let (number, entries, object) = self.close();
            (number, entries, Some(object))
        };
        manifest.extend(self.len.to_le_bytes());
        manifest.extend(self.hash.finish());
        manifest.extend(if object.is_some() { &self.parts[..] } else { entries.as_flattened() });
        (number, entries, object, manifest)
    }
}

fn part_key(digest: &VersionDigest) -> ObjectKey {
    ObjectKey::new(ObjectKind::State, format!("croc:part:{}", hex(digest)))
}

impl Document {
    /// The manifest stores total length, whole digest and, per segment, digest
    /// and length. The text itself is stored once, in the segments.
    pub fn new(name: &str, bytes: &[u8]) -> Result<Self, KnowledgeError> {
        let mut manifest = ManifestBuilder::new();
        let (mut segments, mut objects) = (vec![], vec![]);
        for range in cut(bytes) {
            let payload = &bytes[range.clone()];
            let digest = VersionStore::payload_digest(payload);
            objects.extend(manifest.push(&digest, payload).map(|part| part.2));
            let key = segment_key(&digest);
            segments.push((range, Revision { key: key.clone(), digest }));
            objects.push((key, payload.to_vec()));
        }
        let (_, _, part, manifest) = manifest.finish();
        objects.extend(part);
        let revision = Revision::from_payload(document_key(name), &manifest)?;
        objects.push((revision.key.clone(), manifest));
        Ok(Self { revision, segments, objects })
    }
}

/// A stored manifest. Parts are read on demand.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Manifest<'a> {
    digest: &'a [u8],
    list: List<'a>,
}

#[derive(Clone, Copy, Debug)]
enum List<'a> {
    Entries(&'a [Entry]),
    /// Digest of each part and where it ends in the document.
    Parts(&'a [[u8; 40]]),
}

/// Checks that the entries of a part add up to its share of the document.
fn covers(entries: &[Entry], len: u64) -> bool {
    entries.iter().map(|e| entry_len(e) as u64).sum::<u64>() == len
}

fn number(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("8 bytes"))
}

impl<'a> Manifest<'a> {
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        let long = bytes.strip_prefix(LONG);
        let (head, rest) = long.unwrap_or(bytes).split_at_checked(40)?;
        let (len, digest) = (number(&head[..8]), &head[8..]);
        if long.is_some() {
            let (parts, odd) = rest.as_chunks::<40>();
            let ok = odd.is_empty()
                && parts.is_sorted_by_key(|p| number(&p[32..]))
                && parts.last().is_some_and(|p| number(&p[32..]) == len);
            return ok.then_some(Self { digest, list: List::Parts(parts) });
        }
        let (entries, odd) = rest.as_chunks::<36>();
        (odd.is_empty() && covers(entries, len)).then_some(Self { digest, list: List::Entries(entries) })
    }

    pub fn parts(&self) -> u32 {
        match self.list {
            List::Entries(_) => 1,
            List::Parts(p) => p.len() as u32,
        }
    }

    /// Offset and segments of one part. `get` reads the part object.
    pub fn part(&self, n: u32, get: impl FnOnce(&ObjectKey) -> Option<&'a [u8]>) -> Option<(u64, &'a [Entry])> {
        match self.list {
            List::Entries(entries) => (n == 0).then_some((0, entries)),
            List::Parts(parts) => {
                let part = parts.get(n as usize)?;
                let start = if n == 0 { 0 } else { number(&parts[n as usize - 1][32..]) };
                let bytes = get(&part_key(part[..32].try_into().expect("32 bytes")))?;
                let (entries, odd) = bytes.as_chunks::<36>();
                let ok = odd.is_empty() && covers(entries, number(&part[32..]) - start);
                ok.then_some((start, entries))
            }
        }
    }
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
    let mut out = vec![];
    reconstruct_to(store, at, name, &mut out).ok()?.then_some(out)
}

/// Writes a document of any size in bounded memory. Every segment is checked
/// before it is written, the whole at the end: only `true` confirms it.
pub fn reconstruct_to(
    store: &VersionStore,
    at: CommitId,
    name: &str,
    out: &mut impl std::io::Write,
) -> std::io::Result<bool> {
    let get = |key: &ObjectKey| store.get(at, key).ok().flatten();
    let Some(manifest) = get(&document_key(name)).and_then(Manifest::parse) else { return Ok(false) };
    let mut hash = VersionStore::payload_hasher();
    for n in 0..manifest.parts() {
        let Some((_, entries)) = manifest.part(n, get) else { return Ok(false) };
        for batch in entries.chunks(BATCH) {
            // The manifest names the contents; no need to look up the objects.
            let digests: Vec<_> = batch.iter().map(|e| e[..32].try_into().expect("32 bytes")).collect();
            store.prefetch_payloads(&digests);
            for (e, digest) in batch.iter().zip(&digests) {
                let Some(segment) = store.payload_by_digest(digest) else { return Ok(false) };
                if segment.len() != entry_len(e) || VersionStore::payload_digest(segment) != *digest {
                    return Ok(false);
                }
                hash.update(segment);
                out.write_all(segment)?;
            }
        }
    }
    Ok(hash.finish()[..] == *manifest.digest)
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
        assert_eq!(Manifest::parse(bytes).unwrap().part(0, |_| None).unwrap().1.len(), 2);
        for end in 0..bytes.len() {
            assert!(Manifest::parse(&bytes[..end]).is_none(), "{end}");
        }
        let mut huge = bytes.clone();
        huge[72..76].fill(255);
        assert!(Manifest::parse(&huge).is_none());
    }

    #[test]
    fn long_documents_have_parts() {
        let text: Vec<u8> = (0..2 * PART + 3).flat_map(|n| format!("paragraph {n}\n\n").into_bytes()).collect();
        for (count, parts) in [(PART, 1), (PART + 1, 2), (2 * PART, 2), (2 * PART + 3, 3)] {
            let end = cut(&text)[count - 1].end;
            let doc = Document::new("d", &text[..end]).unwrap();
            assert_eq!(doc.segments.len(), count);
            let objects: std::collections::HashMap<_, _> = doc.objects.iter().cloned().collect();
            let bytes = &objects[&doc.revision.key];
            let manifest = Manifest::parse(bytes).unwrap();
            assert_eq!(manifest.parts(), parts);
            let mut total = 0;
            let mut segments = doc.segments.iter();
            for n in 0..parts {
                let (mut at, entries) = manifest.part(n, |k| objects.get(k).map(Vec::as_slice)).unwrap();
                for e in entries {
                    let (range, r) = segments.next().unwrap();
                    assert_eq!((at as usize, entry_len(e), entry_key(e)), (range.start, range.len(), r.key.clone()));
                    at += entry_len(e) as u64;
                }
                total = at;
            }
            assert_eq!((segments.next(), total), (None, end as u64));
            if parts > 1 {
                assert!(manifest.part(0, |_| None).is_none() && manifest.part(0, |_| Some(&[0; 36])).is_none());
                for cut in 0..bytes.len() {
                    assert!(Manifest::parse(&bytes[..cut]).is_none());
                }
            }
        }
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
