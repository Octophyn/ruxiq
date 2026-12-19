//! Document deduplication: exact (content hash) and near-duplicate (MinHash + LSH).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Mutex;

use crate::model::Document;

/// An already indexed document that `doc` duplicates.
#[derive(Debug, Clone, PartialEq)]
pub struct Duplicate {
    /// The document it duplicates.
    pub of_doc_id: String,
    /// That document's source.
    pub of_uri: String,
    /// 1.0 for byte-identical content, otherwise the estimated Jaccard similarity.
    pub similarity: f32,
}

/// Remembers documents and spots new ones that repeat them.
///
/// First wins: the first copy seen is the canonical one. If that copy is later
/// removed, copies skipped earlier are not resurrected until they are ingested
/// again.
pub trait DedupIndex: Send + Sync {
    /// The best match among *other* documents (a document never duplicates itself).
    fn check(&self, doc: &Document) -> Option<Duplicate>;

    /// Records the document, replacing any earlier version with the same id.
    fn insert(&self, doc: &Document);

    /// [`check`](Self::check), and when the document is not a duplicate, [`insert`](Self::insert) it — as one step,
    /// so two copies ingested at the same time cannot both pass. The ingestor uses this. The default runs the two
    /// calls one after the other, which leaves a small window; override it to hold one lock across both.
    fn check_and_insert(&self, doc: &Document) -> Option<Duplicate> {
        let found = self.check(doc);
        if found.is_none() {
            self.insert(doc);
        }
        found
    }

    /// Forgets a document.
    fn remove(&self, doc_id: &str);

    /// Documents recorded.
    fn len(&self) -> usize;

    /// Whether nothing is recorded.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

struct Entry {
    uri: String,
    content_hash: String,
    /// `None` for documents too short for near-duplicate detection.
    signature: Option<Vec<u64>>,
}

#[derive(Default)]
struct Inner {
    docs: HashMap<String, Entry>,
    by_hash: HashMap<String, BTreeSet<String>>,
    buckets: HashMap<(usize, u64), HashSet<String>>,
}

/// MinHash signatures over word shingles with banded locality-sensitive
/// hashing: candidate lookup is sub-linear in the number of documents, and
/// candidates are verified against the signature-estimated Jaccard similarity.
pub struct MinHashDedup {
    threshold: f32,
    shingle: usize,
    min_words: usize,
    seeds: Vec<u64>,
    bands: usize,
    rows: usize,
    inner: Mutex<Inner>,
}

impl MinHashDedup {
    const PERMUTATIONS: usize = 128;

    /// `threshold` is the Jaccard similarity (0..=1) at which documents count as
    /// near-duplicates, e.g. 0.85. Use 1.0 for exact duplicates only.
    pub fn new(threshold: f32) -> Self {
        let threshold = threshold.clamp(0.05, 1.0);
        // pick the band layout whose S-curve midpoint (1/b)^(1/r) is closest to the threshold
        let (bands, rows) = [1usize, 2, 4, 8, 16, 32, 64]
            .into_iter()
            .map(|r| (Self::PERMUTATIONS / r, r))
            .min_by(|a, b| {
                let est =
                    |(bands, rows): &(usize, usize)| (1.0 / *bands as f32).powf(1.0 / *rows as f32);
                (est(a) - threshold)
                    .abs()
                    .total_cmp(&(est(b) - threshold).abs())
            })
            .expect("non-empty candidate list");
        Self {
            threshold,
            shingle: 5,
            min_words: 20,
            seeds: (0..Self::PERMUTATIONS as u64)
                .map(|i| splitmix(i + 1))
                .collect(),
            bands,
            rows,
            inner: Mutex::default(),
        }
    }

    /// Words per shingle (default 5). Smaller catches reordering, larger is stricter.
    pub fn shingle_size(mut self, n: usize) -> Self {
        self.shingle = n.max(1);
        self
    }

    /// Documents with fewer words are only compared for exact equality (default 20).
    pub fn min_words(mut self, n: usize) -> Self {
        self.min_words = n;
        self
    }

    fn signature(&self, doc: &Document) -> Option<Vec<u64>> {
        let words = words(&doc.content);
        if words.len() < self.min_words.max(1) {
            return None;
        }
        let k = self.shingle.min(words.len());
        let hashes: Vec<u64> = words
            .windows(k)
            .map(|w| fnv(w.join(" ").as_bytes()))
            .collect();
        Some(
            self.seeds
                .iter()
                .map(|seed| {
                    hashes
                        .iter()
                        .map(|h| splitmix(h ^ seed))
                        .min()
                        .unwrap_or(u64::MAX)
                })
                .collect(),
        )
    }

    fn band_keys(&self, signature: &[u64]) -> Vec<(usize, u64)> {
        (0..self.bands)
            .map(|b| {
                let rows = &signature[b * self.rows..(b + 1) * self.rows];
                let bytes: Vec<u8> = rows.iter().flat_map(|r| r.to_le_bytes()).collect();
                (b, fnv(&bytes))
            })
            .collect()
    }

    fn similarity(a: &[u64], b: &[u64]) -> f32 {
        a.iter().zip(b).filter(|(x, y)| x == y).count() as f32 / a.len() as f32
    }
}

impl MinHashDedup {
    fn check_locked(
        &self,
        inner: &Inner,
        doc: &Document,
        signature: Option<&Vec<u64>>,
    ) -> Option<Duplicate> {
        let exact = inner
            .by_hash
            .get(&doc.content_hash)
            .and_then(|ids| ids.iter().find(|id| **id != doc.id));
        if let Some(id) = exact {
            return Some(Duplicate {
                of_doc_id: id.clone(),
                of_uri: inner.docs[id].uri.clone(),
                similarity: 1.0,
            });
        }
        if self.threshold >= 1.0 {
            return None;
        }

        let signature = signature?;
        let mut candidates: HashSet<&String> = HashSet::new();
        for key in self.band_keys(signature) {
            if let Some(ids) = inner.buckets.get(&key) {
                candidates.extend(ids.iter().filter(|id| **id != doc.id));
            }
        }
        candidates
            .into_iter()
            .filter_map(|id| {
                let other = inner.docs.get(id)?.signature.as_ref()?;
                let sim = Self::similarity(signature, other);
                (sim >= self.threshold).then_some((sim, id))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(a.1)))
            .map(|(similarity, id)| Duplicate {
                of_doc_id: id.clone(),
                of_uri: inner.docs[id].uri.clone(),
                similarity,
            })
    }

    fn insert_locked(&self, inner: &mut Inner, doc: &Document, signature: Option<Vec<u64>>) {
        self.remove_locked(inner, &doc.id);
        if let Some(sig) = &signature {
            for key in self.band_keys(sig) {
                inner.buckets.entry(key).or_default().insert(doc.id.clone());
            }
        }
        inner
            .by_hash
            .entry(doc.content_hash.clone())
            .or_default()
            .insert(doc.id.clone());
        inner.docs.insert(
            doc.id.clone(),
            Entry {
                uri: doc.source.uri.clone(),
                content_hash: doc.content_hash.clone(),
                signature,
            },
        );
    }

    fn remove_locked(&self, inner: &mut Inner, doc_id: &str) {
        let Some(entry) = inner.docs.remove(doc_id) else {
            return;
        };
        if let Some(ids) = inner.by_hash.get_mut(&entry.content_hash) {
            ids.remove(doc_id);
            if ids.is_empty() {
                inner.by_hash.remove(&entry.content_hash);
            }
        }
        if let Some(sig) = entry.signature {
            for key in self.band_keys(&sig) {
                if let Some(ids) = inner.buckets.get_mut(&key) {
                    ids.remove(doc_id);
                    if ids.is_empty() {
                        inner.buckets.remove(&key);
                    }
                }
            }
        }
    }
}

impl DedupIndex for MinHashDedup {
    fn check(&self, doc: &Document) -> Option<Duplicate> {
        let signature = self.signature(doc);
        let inner = self.inner.lock().ok()?;
        self.check_locked(&inner, doc, signature.as_ref())
    }

    fn insert(&self, doc: &Document) {
        let signature = self.signature(doc);
        if let Ok(mut inner) = self.inner.lock() {
            self.insert_locked(&mut inner, doc, signature);
        }
    }

    fn check_and_insert(&self, doc: &Document) -> Option<Duplicate> {
        let signature = self.signature(doc);
        let mut inner = self.inner.lock().ok()?;
        let found = self.check_locked(&inner, doc, signature.as_ref());
        if found.is_none() {
            self.insert_locked(&mut inner, doc, signature);
        }
        found
    }

    fn remove(&self, doc_id: &str) {
        if let Ok(mut inner) = self.inner.lock() {
            self.remove_locked(&mut inner, doc_id);
        }
    }

    fn len(&self) -> usize {
        self.inner.lock().map(|i| i.docs.len()).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Source, SourceKind};

    fn doc(uri: &str, text: &str) -> Document {
        Document::new(Source::new(SourceKind::Memory, uri), text)
    }

    /// Distinct, article-like text: `n` sentences seeded by `topic`.
    fn article(topic: &str, n: usize) -> String {
        (0..n)
            .map(|i| format!("In section {i} the {topic} system handles request number {i} using strategy {} and cache layer {}.", i * 7 % 5, i * 3 % 4))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn identical_content_under_another_uri_is_an_exact_duplicate() {
        let d = MinHashDedup::new(0.85);
        let a = doc("a", &article("billing", 20));
        d.insert(&a);
        let dup = d.check(&doc("b", &article("billing", 20))).unwrap();
        assert_eq!((dup.of_uri.as_str(), dup.similarity), ("a", 1.0));
    }

    #[test]
    fn small_edits_are_near_duplicates_but_different_documents_are_not() {
        let d = MinHashDedup::new(0.8);
        let original = article("billing", 40);
        d.insert(&doc("a", &original));

        let edited = original.replacen("request number 3", "request number 3000", 1);
        let near = d
            .check(&doc("b", &edited))
            .expect("one changed number is a near-duplicate");
        assert_eq!(near.of_uri, "a");
        assert!(
            near.similarity >= 0.8 && near.similarity < 1.0,
            "{}",
            near.similarity
        );

        assert!(d.check(&doc("c", &article("shipping", 40))).is_none());
        let half_new = format!(
            "{} {}",
            &original[..original.len() / 2],
            article("totally different", 20)
        );
        assert!(
            d.check(&doc("e", &half_new)).is_none(),
            "50% overlap is below an 0.8 threshold"
        );
    }

    #[test]
    fn a_document_never_duplicates_itself_and_updates_replace() {
        let d = MinHashDedup::new(0.85);
        let v1 = doc("a", &article("billing", 20));
        d.insert(&v1);
        assert!(d.check(&v1).is_none());

        let v2 = doc("a", &article("billing v2", 20));
        d.insert(&v2);
        assert_eq!(d.len(), 1);
        assert!(
            d.check(&doc("x", &article("billing", 20))).is_none(),
            "the old version is gone from the index"
        );
        assert!(d.check(&doc("y", &article("billing v2", 20))).is_some());
    }

    #[test]
    fn removal_forgets_a_document() {
        let d = MinHashDedup::new(0.85);
        let a = doc("a", &article("billing", 20));
        d.insert(&a);
        d.remove(&a.id);
        d.remove("never-there");
        assert!(d.is_empty());
        assert!(d.check(&doc("b", &article("billing", 20))).is_none());
    }

    #[test]
    fn short_documents_only_match_exactly() {
        let d = MinHashDedup::new(0.5);
        d.insert(&doc("a", "the quick brown fox jumps over the lazy dog"));
        assert!(
            d.check(&doc("b", "the quick brown fox jumps over the lazy cat"))
                .is_none()
        );
        assert!(
            d.check(&doc("c", "the quick brown fox jumps over the lazy dog"))
                .is_some()
        );
    }

    #[test]
    fn exact_only_mode_ignores_similar_documents() {
        let d = MinHashDedup::new(1.0);
        let original = article("billing", 30);
        d.insert(&doc("a", &original));
        assert!(
            d.check(&doc("b", &original.replacen("request", "req", 1)))
                .is_none()
        );
        assert!(d.check(&doc("c", &original)).is_some());
    }

    #[test]
    fn estimated_similarity_tracks_true_jaccard() {
        let d = MinHashDedup::new(0.3).shingle_size(1);
        // word sets {0..100} vs {50..150}: Jaccard = 50/150 = 1/3
        let a = (0..100)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let b = (50..150)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let (sa, sb) = (
            d.signature(&doc("a", &a)).unwrap(),
            d.signature(&doc("b", &b)).unwrap(),
        );
        let est = MinHashDedup::similarity(&sa, &sb);
        assert!((est - 1.0 / 3.0).abs() < 0.12, "estimate {est}");
    }

    #[test]
    fn band_layout_follows_the_threshold() {
        let rows = |t| MinHashDedup::new(t).rows;
        assert!(
            rows(0.95) > rows(0.5),
            "stricter thresholds need more rows per band"
        );
        let d = MinHashDedup::new(0.9);
        assert_eq!(d.bands * d.rows, MinHashDedup::PERMUTATIONS);
    }
}
