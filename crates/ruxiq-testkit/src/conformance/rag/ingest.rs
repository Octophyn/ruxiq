//! Suites for the ingestion-time traits: `Chunker`, `Parser` and `Loader`.

use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use futures_util::StreamExt;
use ruxiq_rag::RagError;
use ruxiq_rag::chunk::Chunker;
use ruxiq_rag::loader::Loader;
use ruxiq_rag::model::{Chunk, Document, Source, SourceKind};
use ruxiq_rag::parse::{PAGE_OFFSETS_KEY, Parser};
use serde_json::json;

const PROSE: &str = "# Field notes\n\n\
The borrow checker enforces ownership at compile time. Every value has a single owner, \
and the value is dropped when its owner goes out of scope.\n\n\
## Cafés\n\n\
A naïve café serves crème brûlée and 日本語のメニュー to travellers. \
The espresso is strong; the pastries are flaky and warm.\n\n\
Repeated paragraph about tides and the moon.\n\n\
Mountains rise slowly over millions of years as tectonic plates collide. \
Erosion wears them down again, grain by grain, river by river.\n\n\
Repeated paragraph about tides and the moon.\n\n\
- first list item\n- second list item with more words in it\n- third\n";

fn prose(uri: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), PROSE)
        .mime("text/markdown")
        .metadata("team", "docs")
        .metadata("labels", json!(["a", "b"]))
}

/// Invariants of one chunk list over `doc`; returns nothing, panics naming `scenario` and the document.
fn assert_chunks(doc: &Document, chunks: &[Chunk], scenario: &str) {
    let uri = &doc.source.uri;
    let mut seen = HashSet::new();
    for (i, c) in chunks.iter().enumerate() {
        assert!(
            seen.insert(c.id.as_str()),
            "[{scenario}] {uri}: chunk ids are unique within a document ({})",
            c.id
        );
        assert!(
            !c.id.is_empty(),
            "[{scenario}] {uri}: chunk ids are non-empty"
        );
        assert_eq!(
            c.ordinal, i,
            "[{scenario}] {uri}: ordinals count from 0 in order"
        );
        assert_eq!(
            (&c.doc_id, &c.source),
            (&doc.id, &doc.source),
            "[{scenario}] {uri}: chunks carry their document's id and source"
        );
        assert!(
            !c.text.trim().is_empty(),
            "[{scenario}] {uri}: no chunk is blank (chunk {i})"
        );
        assert!(
            c.span.start <= c.span.end,
            "[{scenario}] {uri}: span start <= end"
        );
        assert_eq!(
            doc.content.get(c.span.start..c.span.end),
            Some(c.text.as_str()),
            "[{scenario}] {uri}: the span is a byte range of the content holding exactly the chunk text (chunk {i})"
        );
        for (key, value) in [
            ("doc_id", json!(doc.id)),
            ("source_uri", json!(doc.source.uri)),
            ("source_kind", json!(doc.source.kind.as_str())),
        ] {
            assert_eq!(
                c.metadata.get(key),
                Some(&value),
                "[{scenario}] {uri}: chunk metadata has the reserved key `{key}`"
            );
        }
        for (key, value) in &doc.metadata {
            if key != PAGE_OFFSETS_KEY {
                assert_eq!(
                    c.metadata.get(key),
                    Some(value),
                    "[{scenario}] {uri}: chunk metadata includes the document's `{key}`"
                );
            }
        }
    }
}

/// Every non-whitespace character of the content lies inside some chunk.
fn assert_covers(doc: &Document, chunks: &[Chunk], scenario: &str) {
    for (at, ch) in doc.content.char_indices() {
        if ch.is_whitespace() {
            continue;
        }
        assert!(
            chunks.iter().any(|c| c.span.start <= at && at < c.span.end),
            "[{scenario}] {}: chunks cover the text; {ch:?} at byte {at} is in no chunk",
            doc.source.uri
        );
    }
}

/// `(text, occurrence) -> id`, the identity a chunk id is derived from.
fn identities(chunks: &[Chunk]) -> HashMap<(String, usize), String> {
    let mut count: HashMap<&str, usize> = HashMap::new();
    chunks
        .iter()
        .map(|c| {
            let n = count.entry(c.text.as_str()).or_insert(0);
            *n += 1;
            ((c.text.clone(), *n), c.id.clone())
        })
        .collect()
}

async fn check_document<C: Chunker + ?Sized>(chunker: &C, doc: &Document, must_cover: bool) {
    let uri = &doc.source.uri;
    let chunks = chunker
        .chunk(doc)
        .await
        .unwrap_or_else(|e| panic!("[chunk] {uri}: chunking a sample fails: {e}"));
    assert!(
        !chunks.is_empty(),
        "[chunk] {uri}: a non-empty sample gives chunks"
    );
    assert_chunks(doc, &chunks, "chunk");
    if must_cover {
        assert_covers(doc, &chunks, "coverage");
    }

    let again = chunker.chunk(doc).await.unwrap();
    assert_eq!(
        again, chunks,
        "[stable] {uri}: chunking the same document twice gives the same chunks and ids"
    );

    // ids are derived from the document: the same text elsewhere gets other ids
    let mut other = doc.clone();
    other.source.uri = format!("{}#copy", doc.source.uri);
    other.id = other.source.id();
    for (k, v) in [("doc_id", &other.id), ("source_uri", &other.source.uri)] {
        if other.metadata.contains_key(k) {
            other.metadata.insert(k.into(), json!(v));
        }
    }
    let copied = chunker.chunk(&other).await.unwrap();
    let original_ids: HashSet<&str> = chunks.iter().map(|c| c.id.as_str()).collect();
    assert!(
        copied.iter().all(|c| !original_ids.contains(c.id.as_str())),
        "[ids] {uri}: chunks of different documents never share ids"
    );

    // ids do not depend on position: unchanged text keeps its id after an edit elsewhere
    let mut edited = doc.clone();
    edited.content = format!("An introduction added later.\n\n{}", doc.content);
    let edited_chunks = chunker.chunk(&edited).await.unwrap();
    assert_chunks(&edited, &edited_chunks, "edited");
    let before = identities(&chunks);
    for (identity, id) in identities(&edited_chunks) {
        if let Some(old) = before.get(&identity) {
            assert_eq!(
                old, &id,
                "[ids] {uri}: a chunk whose text did not change keeps its id when text is added before it"
            );
        }
    }

    // hierarchy
    let h = chunker
        .chunk_hierarchy(doc)
        .await
        .unwrap_or_else(|e| panic!("[hierarchy] {uri}: chunk_hierarchy fails: {e}"));
    assert_eq!(
        h.children, chunks,
        "[hierarchy] {uri}: the children are what `chunk` returns"
    );
    let mut parent_ids = HashSet::new();
    for p in &h.parents {
        assert!(
            parent_ids.insert(p.id.as_str()),
            "[hierarchy] {uri}: parent ids are unique"
        );
        assert!(
            !original_ids.contains(p.id.as_str()),
            "[hierarchy] {uri}: a parent never shares an id with a child"
        );
        assert_eq!(
            (&p.doc_id, &p.source),
            (&doc.id, &doc.source),
            "[hierarchy] {uri}: parents carry their document's id and source"
        );
        assert_eq!(
            doc.content.get(p.span.start..p.span.end),
            Some(p.text.as_str()),
            "[hierarchy] {uri}: a parent's span holds exactly its text"
        );
    }
    for c in &h.children {
        if let Some(pid) = &c.parent_id {
            let parent = h.parents.iter().find(|p| &p.id == pid).unwrap_or_else(|| {
                panic!(
                    "[hierarchy] {uri}: child {} names a parent that is not returned",
                    c.id
                )
            });
            assert!(
                parent.span.start <= c.span.start && c.span.end <= parent.span.end,
                "[hierarchy] {uri}: a child lies within its parent"
            );
        }
    }
    if !h.parents.is_empty() {
        let again = chunker.chunk_hierarchy(doc).await.unwrap();
        assert_eq!(
            again.parents, h.parents,
            "[hierarchy] {uri}: parents are stable across runs"
        );
    }
}

/// Runs every `Chunker` scenario against `chunker`, on a built-in markdown sample with multi-byte characters
/// and a repeated paragraph, plus each of `samples` (e.g. source files for a code chunker; may be empty).
///
/// For every non-empty document: chunks are non-blank, carry the document's id, source and metadata plus the
/// reserved `doc_id`/`source_uri`/`source_kind` keys, have ordinals 0, 1, 2, ..., unique ids, and spans that
/// are byte ranges of the content holding exactly the chunk text. Ids are stable across runs, differ between
/// documents, and do not depend on position. On the built-in prose sample the chunks must also cover every
/// non-whitespace character (caller samples are exempt: a code chunker may drop a container's header line).
/// `chunk_hierarchy` returns the same children, with parents that exist, are distinct from the children and
/// contain them. Empty and whitespace-only documents give no chunks (or an error).
///
/// ```ignore
/// #[tokio::test]
/// async fn my_chunker_is_a_chunker() {
///     let sample = Document::new(Source::new(SourceKind::File, "/repo/lib.rs"), "fn main() {}\n");
///     ruxiq_testkit::conformance::chunker(&MyChunker::new(200), &[sample]).await;
/// }
/// ```
pub async fn chunker<C: Chunker + ?Sized>(chunker: &C, samples: &[Document]) {
    check_document(chunker, &prose("conformance://chunker/notes.md"), true).await;
    for doc in samples {
        check_document(chunker, doc, false).await;
    }
    for content in ["", "  \n\t \n"] {
        let doc = Document::new(
            Source::new(SourceKind::Memory, "conformance://blank"),
            content,
        );
        if let Ok(chunks) = chunker.chunk(&doc).await {
            assert!(
                chunks.is_empty(),
                "[empty] a document without text gives no chunks"
            );
        }
        if let Ok(h) = chunker.chunk_hierarchy(&doc).await {
            assert!(
                h.children.is_empty() && h.parents.is_empty(),
                "[empty] a document without text gives no hierarchy"
            );
        }
    }
}

/// Inputs that are not valid files of any format.
fn garbage(samples: &[&[u8]]) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![
        ("empty".to_string(), vec![]),
        ("a NUL byte".into(), vec![0]),
        (
            "invalid UTF-8".into(),
            vec![0xff, 0xfe, 0xfd, 0x80, 0x00, 0xc3],
        ),
        (
            "plain text".into(),
            b"definitely not the expected format".to_vec(),
        ),
        (
            "pseudo-random bytes".into(),
            (0u32..4096)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect(),
        ),
    ];
    for (n, sample) in samples.iter().enumerate() {
        for cut in [
            1,
            sample.len() / 3,
            sample.len() / 2,
            sample.len().saturating_sub(1),
        ] {
            if cut < sample.len() {
                out.push((
                    format!("sample {n} truncated to {cut} bytes"),
                    sample[..cut].to_vec(),
                ));
            }
        }
        let mut flipped = sample.to_vec();
        for i in (0..flipped.len()).step_by(7) {
            flipped[i] ^= 0x5a;
        }
        out.push((format!("sample {n} with corrupted bytes"), flipped));
    }
    out
}

/// Runs every `Parser` scenario against `parser`.
///
/// `samples` are valid files of the parser's format (at least one), each containing some text. They must parse
/// to non-blank text with a mime type, identically every time. Empty, garbage, truncated and corrupted inputs
/// (derived from the samples) must return `Ok` or `Err(RagError::Parse)` without panicking. When `page_offsets` metadata is
/// present it must hold ascending byte offsets that start pages inside the text.
///
/// ```ignore
/// #[test]
/// fn my_parser_is_a_parser() {
///     let sample = std::fs::read("tests/fixtures/report.xyz").unwrap();
///     ruxiq_testkit::conformance::parser(&MyParser, &[&sample]);
/// }
/// ```
pub fn parser<P: Parser + ?Sized>(parser: &P, samples: &[&[u8]]) {
    assert!(!parser.name().is_empty(), "[name] a parser has a name");
    assert!(
        !samples.is_empty(),
        "[samples] give the suite at least one valid sample"
    );
    for (n, sample) in samples.iter().enumerate() {
        let parsed = parser
            .parse(sample)
            .unwrap_or_else(|e| panic!("[valid] sample {n} parses: {e}"));
        assert!(
            !parsed.text.trim().is_empty(),
            "[valid] sample {n} yields text"
        );
        assert!(
            !parsed.mime.is_empty(),
            "[valid] sample {n} has a mime type"
        );
        assert_eq!(
            parser.parse(sample).unwrap(),
            parsed,
            "[deterministic] sample {n} parses the same way twice"
        );
        if let Some(offsets) = parsed.metadata.get(PAGE_OFFSETS_KEY) {
            let offsets: Vec<usize> = offsets
                .as_array()
                .unwrap_or_else(|| panic!("[pages] sample {n}: page offsets are an array"))
                .iter()
                .map(|o| {
                    o.as_u64()
                        .unwrap_or_else(|| panic!("[pages] sample {n}: offsets are integers"))
                        as usize
                })
                .collect();
            assert!(
                offsets.windows(2).all(|w| w[0] < w[1]),
                "[pages] sample {n}: offsets ascend"
            );
            assert!(
                offsets
                    .iter()
                    .all(|&o| o < parsed.text.len() && parsed.text.is_char_boundary(o)),
                "[pages] sample {n}: every page starts inside the text, on a character boundary"
            );
        }
    }
    for (name, bytes) in garbage(samples) {
        let result = catch_unwind(AssertUnwindSafe(|| parser.parse(&bytes))).unwrap_or_else(|_| {
            panic!("[robust] {name}: the parser panicked instead of returning an error")
        });
        if let Err(e) = result {
            assert!(
                matches!(e, RagError::Parse(_)),
                "[robust] {name}: malformed input is a RagError::Parse, got {e:?}"
            );
        }
    }
}

/// Runs every `Loader` scenario against `loader`, which must be pointed at a source holding at least one
/// document. The source is loaded twice.
///
/// Every document has a non-empty id unique within the load and its own source; ids, sources and content are
/// the same on both loads; each document's `content_hash` is the same whenever its content is; and when
/// `scope()` is `Some`, every loaded document lies inside it. Per-document errors are allowed (the stream must go
/// on), but at least one document must load.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_loader_is_a_loader() {
///     ruxiq_testkit::conformance::loader(&MyLoader::new("fixtures/")).await;
/// }
/// ```
pub async fn loader<L: Loader + ?Sized>(loader: &L) {
    let first: Vec<Document> = load_ok(loader).await;
    assert!(
        !first.is_empty(),
        "[load] the source yields at least one document"
    );
    let mut ids = HashSet::new();
    let mut sources = HashSet::new();
    for doc in &first {
        assert!(!doc.id.is_empty(), "[ids] document ids are non-empty");
        assert!(
            ids.insert(doc.id.clone()),
            "[ids] document ids are unique within a load ({})",
            doc.id
        );
        assert!(
            !doc.source.uri.is_empty(),
            "[source] every document has a source uri"
        );
        assert!(
            sources.insert(doc.source.clone()),
            "[source] every document has its own source ({})",
            doc.source.uri
        );
    }

    let second = load_ok(loader).await;
    let key = |docs: &[Document]| {
        let mut v: Vec<(String, Source, String, String)> = docs
            .iter()
            .map(|d| {
                (
                    d.id.clone(),
                    d.source.clone(),
                    d.content.clone(),
                    d.content_hash.clone(),
                )
            })
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };
    assert_eq!(
        key(&first),
        key(&second),
        "[stable] loading twice gives the same ids, sources, content and content hashes"
    );
    let mut hash_of: HashMap<&str, &str> = HashMap::new();
    for doc in first.iter().chain(&second) {
        let h = hash_of
            .entry(doc.content.as_str())
            .or_insert(doc.content_hash.as_str());
        assert_eq!(
            *h, doc.content_hash,
            "[hash] the same content always has the same content_hash"
        );
    }

    if let Some(scope) = loader.scope() {
        for doc in &first {
            assert!(
                scope.contains(&doc.source),
                "[scope] {} lies inside the loader's scope {scope:?}",
                doc.source.uri
            );
        }
        assert_eq!(loader.scope(), Some(scope), "[scope] the scope is stable");
    }
}

async fn load_ok<L: Loader + ?Sized>(loader: &L) -> Vec<Document> {
    loader
        .load()
        .filter_map(|r| async move { r.ok() })
        .collect()
        .await
}
