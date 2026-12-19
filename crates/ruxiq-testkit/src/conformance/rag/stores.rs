//! Suites for the stateful retrieval stores: `VectorStore`, `KeywordIndex`, `ChunkStore` and `GraphStore`.

use std::collections::HashSet;
use std::future::Future;
use std::sync::Arc;

use ruxiq_rag::model::{Chunk, EmbeddedChunk};
use ruxiq_rag::store::{ScoredChunk, StoredDocument};
use ruxiq_rag::{
    ChunkStore, Filter, GraphIndex, GraphStore, KeywordIndex, PersistentGraph, RagError,
    VectorStore,
};
use serde_json::json;

use super::{assert_descending, chunk, ids, sorted};

const MODEL: &str = "conformance-embedder";

fn embedded(c: Chunk, vector: [f32; 4]) -> EmbeddedChunk {
    EmbeddedChunk {
        chunk: c,
        vector: vector.to_vec(),
        embedding_model: MODEL.into(),
    }
}

/// Six chunks over three documents, with metadata exercising every filter form.
fn vector_corpus() -> Vec<EmbeddedChunk> {
    vec![
        embedded(
            chunk(
                "c1",
                "d1",
                "first",
                json!({"lang": "en", "year": 2021, "tags": ["a", "b"], "author": {"name": "ann"}}),
            ),
            [1.0, 0.0, 0.0, 0.0],
        ),
        embedded(
            chunk(
                "c2",
                "d1",
                "second",
                json!({"lang": "en", "year": 2023, "tags": ["b"]}),
            ),
            [0.9, 0.1, 0.0, 0.0],
        ),
        embedded(
            chunk(
                "c3",
                "d2",
                "third",
                json!({"lang": "fr", "year": 2024, "author": {"name": "bob"}}),
            ),
            [0.0, 1.0, 0.0, 0.0],
        ),
        embedded(
            chunk(
                "c4",
                "d2",
                "fourth",
                json!({"lang": "de", "year": 2022, "draft": null}),
            ),
            [0.0, 0.9, 0.1, 0.0],
        ),
        embedded(
            chunk("c5", "d3", "fifth", json!({"lang": "fr", "tags": ["c"]})),
            [0.0, 0.0, 1.0, 0.0],
        ),
        embedded(chunk("c6", "d3", "sixth", json!({})), [0.0, 0.0, 0.0, 1.0]),
    ]
}

fn filters() -> Vec<(&'static str, Filter)> {
    vec![
        ("eq", Filter::eq("lang", "en")),
        (
            "ne (matches missing fields)",
            Filter::Ne("lang".into(), json!("en")),
        ),
        (
            "in",
            Filter::In("lang".into(), vec![json!("fr"), json!("de")]),
        ),
        ("gt", Filter::Gt("year".into(), 2022.0)),
        ("gte", Filter::Gte("year".into(), 2022.0)),
        ("lt", Filter::Lt("year".into(), 2023.0)),
        ("lte", Filter::Lte("year".into(), 2021.0)),
        ("exists", Filter::Exists("author".into())),
        ("exists (null is absent)", Filter::Exists("draft".into())),
        ("dotted path", Filter::eq("author.name", "bob")),
        ("array membership", Filter::eq("tags", "b")),
        (
            "and",
            Filter::eq("lang", "fr").and(Filter::Gt("year".into(), 2023.0)),
        ),
        ("or", Filter::eq("lang", "de").or(Filter::eq("tags", "c"))),
        ("not", Filter::Not(Box::new(Filter::eq("lang", "en")))),
        ("no match", Filter::eq("lang", "xx")),
    ]
}

fn scored_ids(hits: &[ScoredChunk]) -> Vec<String> {
    ids(hits.iter().map(|h| &h.chunk))
}

fn assert_scored(hits: &[ScoredChunk], top_k: usize, scenario: &str) {
    assert!(
        hits.len() <= top_k,
        "[{scenario}] at most top_k results ({} > {top_k})",
        hits.len()
    );
    let scores: Vec<f32> = hits.iter().map(|h| h.score).collect();
    assert_descending(&scores, scenario);
    let unique: HashSet<&str> = hits.iter().map(|h| h.chunk.id.as_str()).collect();
    assert_eq!(
        unique.len(),
        hits.len(),
        "[{scenario}] no chunk is returned twice"
    );
}

/// Runs every `VectorStore` scenario against fresh stores made by `fresh`.
///
/// The factory must return an **empty** store each time it is called. Vectors have 4 dimensions and come from
/// one embedding model; metadata filters are checked against [`Filter::matches`], the reference semantics.
/// `documents`, `info` and `scan` may keep their default `RagError::Store` error; if they succeed they must be
/// correct.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_store_is_a_vector_store() {
///     ruxiq_testkit::conformance::vector_store(|| async { MyVectorStore::connect_fresh().await }).await;
/// }
/// ```
pub async fn vector_store<S, F, Fut>(fresh: F)
where
    S: VectorStore,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    let corpus = vector_corpus();
    let all_ids = sorted(ids(corpus.iter().map(|e| &e.chunk)));

    // ---- empty store
    let s = fresh().await;
    assert_eq!(s.count().await.unwrap(), 0, "[empty] count is zero");
    assert!(
        s.search(&[1.0, 0.0, 0.0, 0.0], 5, None)
            .await
            .expect("[empty] search succeeds")
            .is_empty(),
        "[empty] search finds nothing"
    );
    assert!(
        s.chunk_ids("d1").await.unwrap().is_empty(),
        "[empty] chunk_ids of an unknown document is empty"
    );
    assert_eq!(
        s.delete_document("d1").await.unwrap(),
        0,
        "[empty] deleting an unknown document removes nothing"
    );
    s.delete_chunks(&["missing".into()])
        .await
        .expect("[empty] deleting unknown chunks is not an error");
    match s.documents().await {
        Ok(docs) => assert!(docs.is_empty(), "[documents] empty store lists nothing"),
        Err(e) => assert_default_error(e, "documents"),
    }
    match s.info().await {
        Ok(info) => {
            assert_eq!(
                (info.embedding_model, info.dimensions, info.chunks),
                (None, None, 0),
                "[info] an empty store knows no model or dimensions"
            )
        }
        Err(e) => assert_default_error(e, "info"),
    }
    match s.scan(None, 10).await {
        Ok(page) => assert!(
            page.chunks.is_empty() && page.next.is_none(),
            "[scan] an empty store has one empty, final page"
        ),
        Err(e) => assert_default_error(e, "scan"),
    }
    s.upsert(vec![])
        .await
        .expect("[upsert] an empty batch is accepted");
    assert_eq!(s.count().await.unwrap(), 0);

    // ---- upsert and search
    s.upsert(corpus.clone()).await.expect("[upsert] a batch");
    assert_eq!(s.count().await.unwrap(), 6, "[upsert] count after a batch");
    let hits = s.search(&[0.0, 0.0, 1.0, 0.0], 10, None).await.unwrap();
    assert_scored(&hits, 10, "search");
    assert_eq!(
        sorted(scored_ids(&hits)),
        all_ids,
        "[search] a large top_k returns every chunk"
    );
    assert_eq!(hits[0].chunk.id, "c5", "[search] nearest chunk comes first");
    let hits = s.search(&[0.1, 1.0, 0.0, 0.0], 2, None).await.unwrap();
    assert_scored(&hits, 2, "search top_k");
    assert_eq!(
        scored_ids(&hits),
        ["c3", "c4"],
        "[search] top_k keeps the nearest chunks, best first"
    );
    assert!(
        s.search(&[1.0, 0.0, 0.0, 0.0], 0, None)
            .await
            .unwrap()
            .is_empty(),
        "[search] top_k 0 returns nothing"
    );
    let hits = s.search(&[1.0, 0.0, 0.0, 0.0], 10, None).await.unwrap();
    for hit in &hits {
        let original = corpus.iter().find(|e| e.chunk.id == hit.chunk.id).unwrap();
        assert_eq!(
            hit.chunk, original.chunk,
            "[round trip] the stored chunk comes back exactly (text, span, metadata, source)"
        );
    }

    // ---- filters
    for (name, filter) in filters() {
        let expected: Vec<String> = sorted(
            corpus
                .iter()
                .filter(|e| filter.matches(&e.chunk.metadata))
                .map(|e| e.chunk.id.clone())
                .collect(),
        );
        let hits = s
            .search(&[0.5, 0.5, 0.5, 0.5], 10, Some(&filter))
            .await
            .unwrap_or_else(|e| panic!("[filter] {name}: search failed: {e}"));
        assert_scored(&hits, 10, "filter");
        assert_eq!(
            sorted(scored_ids(&hits)),
            expected,
            "[filter] {name}: exactly the chunks Filter::matches selects"
        );
    }
    let hits = s
        .search(&[1.0, 0.1, 0.0, 0.0], 1, Some(&Filter::eq("lang", "fr")))
        .await
        .unwrap();
    assert_eq!(
        scored_ids(&hits),
        ["c3"],
        "[filter] applies before top_k, not after"
    );

    // ---- replace by id
    let mut replaced = corpus[0].clone();
    replaced.chunk.text = "first, revised".into();
    replaced.vector = vec![0.0, 0.0, 0.0, 1.0];
    s.upsert(vec![replaced.clone()]).await.unwrap();
    assert_eq!(s.count().await.unwrap(), 6, "[upsert] replaces by id");
    let hits = s.search(&[0.0, 0.0, 0.0, 1.0], 2, None).await.unwrap();
    let c1 = hits.iter().find(|h| h.chunk.id == "c1");
    assert_eq!(
        c1.map(|h| h.chunk.text.as_str()),
        Some("first, revised"),
        "[upsert] the replacement's vector and text are used"
    );
    assert_eq!(
        sorted(s.chunk_ids("d1").await.unwrap()),
        ["c1", "c2"],
        "[upsert] replacing does not duplicate the document's chunks"
    );

    // ---- one model, one dimensionality
    let mut wrong_dims = corpus[1].clone();
    wrong_dims.chunk.id = "c7".into();
    wrong_dims.vector = vec![1.0, 0.0, 0.0];
    assert!(
        s.upsert(vec![wrong_dims]).await.is_err(),
        "[contract] vectors of another dimensionality are rejected"
    );
    let mut wrong_model = corpus[1].clone();
    wrong_model.chunk.id = "c8".into();
    wrong_model.embedding_model = "another-embedder".into();
    assert!(
        s.upsert(vec![wrong_model]).await.is_err(),
        "[contract] vectors of another embedding model are rejected"
    );
    assert_eq!(
        s.count().await.unwrap(),
        6,
        "[contract] rejected chunks are not stored"
    );

    // ---- documents and info on a populated store
    match s.documents().await {
        Ok(mut docs) => {
            docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
            let expected: Vec<StoredDocument> = ["d1", "d2", "d3"]
                .into_iter()
                .map(|d| StoredDocument {
                    doc_id: d.into(),
                    source: chunk("x", d, "", json!({})).source,
                    chunks: 2,
                })
                .collect();
            assert_eq!(
                docs, expected,
                "[documents] every document with its source and chunk count"
            );
        }
        Err(e) => assert_default_error(e, "documents"),
    }
    match s.info().await {
        Ok(info) => assert_eq!(
            (
                info.embedding_model.as_deref(),
                info.dimensions,
                info.chunks
            ),
            (Some(MODEL), Some(4), 6),
            "[info] reports the model, dimensions and chunk count"
        ),
        Err(e) => assert_default_error(e, "info"),
    }

    // ---- deletion
    assert_eq!(
        sorted(s.chunk_ids("d2").await.unwrap()),
        ["c3", "c4"],
        "[chunk_ids] every chunk of a document"
    );
    s.delete_chunks(&["c2".into(), "missing".into()])
        .await
        .expect("[delete_chunks] unknown ids are ignored");
    assert_eq!(
        s.count().await.unwrap(),
        5,
        "[delete_chunks] removes the named chunks"
    );
    assert_eq!(
        s.chunk_ids("d1").await.unwrap(),
        ["c1"],
        "[delete_chunks] the document forgets the chunk"
    );
    assert_eq!(
        s.delete_document("d2").await.unwrap(),
        2,
        "[delete_document] returns how many chunks were deleted"
    );
    assert_eq!(
        s.delete_document("d2").await.unwrap(),
        0,
        "[delete_document] a second delete removes nothing"
    );
    assert_eq!(s.count().await.unwrap(), 3);
    assert!(s.chunk_ids("d2").await.unwrap().is_empty());
    let hits = s.search(&[0.5, 0.5, 0.5, 0.5], 10, None).await.unwrap();
    assert_eq!(
        sorted(scored_ids(&hits)),
        ["c1", "c5", "c6"],
        "[delete] deleted chunks are never returned by search"
    );
    match s.documents().await {
        Ok(mut docs) => {
            docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
            let summary: Vec<(String, usize)> =
                docs.into_iter().map(|d| (d.doc_id, d.chunks)).collect();
            assert_eq!(
                summary,
                [("d1".to_string(), 1), ("d3".to_string(), 2)],
                "[documents] reflects deletions"
            );
        }
        Err(e) => assert_default_error(e, "documents"),
    }

    // ---- concurrent writes and reads
    let s = fresh().await;
    s.upsert(corpus[..1].to_vec()).await.unwrap();
    let writes = corpus[1..].iter().map(|e| s.upsert(vec![e.clone()]));
    let reads = (0..5).map(|_| s.search(&[1.0, 0.0, 0.0, 0.0], 3, None));
    let (written, read) = futures_util::future::join(
        futures_util::future::join_all(writes),
        futures_util::future::join_all(reads),
    )
    .await;
    assert!(
        written.iter().all(Result::is_ok) && read.iter().all(Result::is_ok),
        "[concurrency] concurrent upserts and searches succeed"
    );
    assert_eq!(
        s.count().await.unwrap(),
        6,
        "[concurrency] every concurrent upsert is kept"
    );

    // ---- scan
    let s = fresh().await;
    s.upsert(corpus.clone()).await.unwrap();
    if let Some(first) = scan_all(&s, 4).await {
        let scanned = ids(&first);
        assert_eq!(
            sorted(scanned.clone()),
            all_ids,
            "[scan] visits every chunk exactly once"
        );
        let again = scan_all(&s, 4).await.unwrap();
        assert_eq!(ids(&again), scanned, "[scan] the order is stable");
        let small = scan_all(&s, 1).await.unwrap();
        assert_eq!(
            ids(&small),
            scanned,
            "[scan] the order does not depend on the page size"
        );
        for c in &first {
            let original = corpus.iter().find(|e| e.chunk.id == c.id).unwrap();
            assert_eq!(*c, original.chunk, "[scan] chunks come back exactly");
        }
        let page = s.scan(None, 2).await.unwrap();
        let cursor = page.next.expect("[scan] a partial page has a cursor");
        let resumed = s.scan(Some(&cursor), 100).await.unwrap();
        assert_eq!(
            ids(&resumed.chunks),
            scanned[2..],
            "[scan] resuming from a cursor continues after it"
        );
        assert!(resumed.next.is_none(), "[scan] the last page has no cursor");
    }
}

/// Scans to the end; `None` when the store keeps the default "cannot be scanned" error.
async fn scan_all<S: VectorStore>(s: &S, limit: usize) -> Option<Vec<Chunk>> {
    let mut out = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..100 {
        let page = match s.scan(cursor.as_deref(), limit).await {
            Ok(page) => page,
            Err(e) => {
                assert_default_error(e, "scan");
                return None;
            }
        };
        assert!(
            page.chunks.len() <= limit,
            "[scan] a page holds at most `limit` chunks"
        );
        out.extend(page.chunks);
        match page.next {
            Some(next) => cursor = Some(next),
            None => return Some(out),
        }
    }
    panic!("[scan] a scan of six chunks must finish");
}

fn assert_default_error(e: RagError, method: &str) {
    assert!(
        matches!(e, RagError::Store(_)),
        "[{method}] an unsupported `{method}` keeps the documented RagError::Store error, got {e:?}"
    );
}

fn keyword_corpus() -> (Vec<Chunk>, Vec<Chunk>) {
    let a = vec![
        chunk(
            "k1",
            "a",
            "Rust ownership and the borrow checker prevent data races",
            json!({"lang": "en"}),
        ),
        chunk(
            "k2",
            "a",
            "Cargo builds Rust crates and resolves dependencies",
            json!({"lang": "en"}),
        ),
        chunk(
            "k3",
            "a",
            "Tokio is an asynchronous runtime",
            json!({"lang": "en"}),
        ),
    ];
    let b = vec![
        chunk(
            "k4",
            "b",
            "Bread baking needs flour water yeast and patience",
            json!({"lang": "en"}),
        ),
        chunk(
            "k5",
            "b",
            "La cuisson du pain demande de la farine",
            json!({"lang": "fr"}),
        ),
    ];
    (a, b)
}

/// Runs every `KeywordIndex` scenario against fresh indexes made by `fresh`.
///
/// The factory must return an **empty** index each time it is called. Queries share whole words with the
/// chunks they should find, so any term-based scoring (BM25, TF-IDF, full-text search) passes.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_index_is_a_keyword_index() {
///     ruxiq_testkit::conformance::keyword_index(|| async { MyIndex::fresh().await }).await;
/// }
/// ```
pub async fn keyword_index<I, F, Fut>(fresh: F)
where
    I: KeywordIndex,
    F: Fn() -> Fut,
    Fut: Future<Output = I>,
{
    let (a, b) = keyword_corpus();
    let ix = fresh().await;
    assert_eq!(ix.count().await.unwrap(), 0, "[empty] count is zero");
    assert!(
        ix.search("rust", 5, None).await.unwrap().is_empty(),
        "[empty] search finds nothing"
    );
    assert_eq!(
        ix.delete_document("a").await.unwrap(),
        0,
        "[empty] deleting an unknown document removes nothing"
    );

    ix.replace_document("a", &a).await.unwrap();
    ix.replace_document("b", &b).await.unwrap();
    assert_eq!(ix.count().await.unwrap(), 5, "[index] count");

    let hits = ix.search("borrow checker", 5, None).await.unwrap();
    assert_scored(&hits, 5, "search");
    assert_eq!(
        hits.first().map(|h| h.chunk.id.as_str()),
        Some("k1"),
        "[search] the chunk containing the query terms comes first"
    );
    assert_eq!(
        hits[0].chunk, a[0],
        "[round trip] the indexed chunk comes back exactly"
    );
    let hits = ix.search("rust", 5, None).await.unwrap();
    assert_scored(&hits, 5, "search");
    assert_eq!(
        sorted(scored_ids(&hits)),
        ["k1", "k2"],
        "[search] every chunk containing the term, and only those"
    );
    let hits = ix.search("RUST", 1, None).await.unwrap();
    assert_eq!(
        hits.len(),
        1,
        "[search] at most top_k results, case-insensitive"
    );
    assert!(
        ix.search("rust", 0, None).await.unwrap().is_empty(),
        "[search] top_k 0 returns nothing"
    );
    assert!(
        ix.search("zebra quantum", 5, None)
            .await
            .unwrap()
            .is_empty(),
        "[search] a query sharing no terms with any chunk finds nothing"
    );

    let fr = Filter::eq("lang", "fr");
    let hits = ix.search("pain farine", 5, Some(&fr)).await.unwrap();
    assert_eq!(
        scored_ids(&hits),
        ["k5"],
        "[filter] matching chunks are kept"
    );
    assert!(
        ix.search("rust", 5, Some(&fr)).await.unwrap().is_empty(),
        "[filter] chunks outside the filter are never returned"
    );
    let hits = ix
        .search("flour pain", 5, Some(&Filter::eq("lang", "en")))
        .await
        .unwrap();
    assert_eq!(scored_ids(&hits), ["k4"], "[filter] applies before ranking");

    // replace semantics
    ix.replace_document("b", &b).await.unwrap();
    assert_eq!(
        ix.count().await.unwrap(),
        5,
        "[replace] re-indexing the same chunks is idempotent"
    );
    let revised = vec![chunk(
        "k2",
        "a",
        "Cargo workspaces share one lockfile",
        json!({"lang": "en"}),
    )];
    ix.replace_document("a", &revised).await.unwrap();
    assert_eq!(
        ix.count().await.unwrap(),
        3,
        "[replace] drops the document's previous chunks"
    );
    assert!(
        ix.search("borrow tokio", 5, None).await.unwrap().is_empty(),
        "[replace] removed chunks are no longer found"
    );
    let hits = ix.search("lockfile", 5, None).await.unwrap();
    assert_eq!(
        hits.first().map(|h| h.chunk.text.as_str()),
        Some("Cargo workspaces share one lockfile"),
        "[replace] the new text is searchable"
    );
    assert!(
        ix.search("dependencies", 5, None).await.unwrap().is_empty(),
        "[replace] the old text of a re-used chunk id is forgotten"
    );
    ix.replace_document("a", &[]).await.unwrap();
    assert_eq!(
        ix.count().await.unwrap(),
        2,
        "[replace] with no chunks empties the document"
    );

    assert_eq!(
        ix.delete_document("b").await.unwrap(),
        2,
        "[delete_document] returns how many chunks were dropped"
    );
    assert_eq!(
        ix.delete_document("b").await.unwrap(),
        0,
        "[delete_document] a second delete removes nothing"
    );
    assert_eq!(ix.count().await.unwrap(), 0);
    assert!(ix.search("bread", 5, None).await.unwrap().is_empty());
}

/// Runs every `ChunkStore` scenario against fresh stores made by `fresh`.
///
/// The factory must return an **empty** store each time it is called.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_store_is_a_chunk_store() {
///     ruxiq_testkit::conformance::chunk_store(|| async { MyChunkStore::fresh().await }).await;
/// }
/// ```
pub async fn chunk_store<S, F, Fut>(fresh: F)
where
    S: ChunkStore,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    let (a, b) = keyword_corpus();
    let s = fresh().await;
    assert_eq!(s.count().await.unwrap(), 0, "[empty] count is zero");
    assert_eq!(
        s.get_many(&["k1".into()]).await.unwrap(),
        [None],
        "[empty] unknown ids are None"
    );
    assert!(
        s.get_many(&[]).await.unwrap().is_empty(),
        "[get_many] no ids, no entries"
    );
    assert_eq!(
        s.delete_document("a").await.unwrap(),
        0,
        "[empty] deleting an unknown document removes nothing"
    );

    s.replace_document("a", &a).await.unwrap();
    s.replace_document("b", &b).await.unwrap();
    assert_eq!(s.count().await.unwrap(), 5, "[replace] count");
    let got = s
        .get_many(&["k5".into(), "nope".into(), "k1".into(), "k5".into()])
        .await
        .unwrap();
    assert_eq!(
        got,
        [
            Some(b[1].clone()),
            None,
            Some(a[0].clone()),
            Some(b[1].clone())
        ],
        "[get_many] one entry per requested id, in order, chunks returned exactly"
    );

    s.replace_document("b", &b).await.unwrap();
    assert_eq!(
        s.count().await.unwrap(),
        5,
        "[replace] storing the same chunks again is idempotent"
    );
    let revised = vec![chunk("k9", "a", "revised", json!({}))];
    s.replace_document("a", &revised).await.unwrap();
    assert_eq!(
        s.count().await.unwrap(),
        3,
        "[replace] drops the document's previous chunks"
    );
    assert_eq!(
        s.get_many(&["k1".into(), "k9".into()]).await.unwrap(),
        [None, Some(revised[0].clone())],
        "[replace] old chunks are gone, new ones present"
    );
    s.replace_document("a", &[]).await.unwrap();
    assert_eq!(
        s.count().await.unwrap(),
        2,
        "[replace] with no chunks empties the document"
    );
    assert_eq!(
        s.delete_document("a").await.unwrap(),
        0,
        "[replace] an emptied document has nothing left to delete"
    );
    assert_eq!(
        s.delete_document("b").await.unwrap(),
        2,
        "[delete_document] returns how many chunks were removed"
    );
    assert_eq!(
        s.delete_document("b").await.unwrap(),
        0,
        "[delete_document] a second delete removes nothing"
    );
    assert_eq!(s.count().await.unwrap(), 0);
    assert_eq!(s.get_many(&["k4".into()]).await.unwrap(), [None]);
}

/// Runs every `GraphStore` scenario against fresh stores made by `fresh`, then checks that a
/// [`PersistentGraph`](ruxiq_rag::PersistentGraph) over the store answers the same after reopening.
///
/// The factory must return an **empty** store each time it is called.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_store_is_a_graph_store() {
///     ruxiq_testkit::conformance::graph_store(|| async { MyGraphStore::fresh().await }).await;
/// }
/// ```
pub async fn graph_store<S, F, Fut>(fresh: F)
where
    S: GraphStore + 'static,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    let facts = |id: &str, doc: &str, text: &str, ord: usize| {
        let mut c = chunk(
            id,
            doc,
            text,
            json!({
                "entities": ["Alice", "Acme"],
                "entity_types": [{"name": "Alice", "type": "person"}],
                "relations": [{"subject": "Alice", "predicate": "works at", "object": "Acme"}],
                "note": "\u{0}odd text",
            }),
        );
        c.ordinal = ord;
        c
    };
    let a = vec![
        facts("g1", "a", "Alice works at Acme.", 0),
        facts("g2", "a", "Acme is in Oslo.", 1),
    ];
    let b = vec![facts("g3", "b", "Alice likes tea.", 0)];

    let s = fresh().await;
    assert!(
        s.load().await.unwrap().is_empty(),
        "[empty] nothing to load"
    );
    assert_eq!(
        s.delete_document("a").await.unwrap(),
        0,
        "[empty] deleting an unknown document removes nothing"
    );
    s.save_document("a", &a).await.unwrap();
    s.save_document("b", &b).await.unwrap();
    let mut loaded = s.load().await.unwrap();
    loaded.sort_by(|x, y| x.id.cmp(&y.id));
    assert_eq!(
        loaded,
        [a.clone(), b.clone()].concat(),
        "[load] every chunk comes back exactly"
    );
    s.save_document("a", &a[..1]).await.unwrap();
    assert_eq!(
        s.load().await.unwrap().len(),
        2,
        "[save] replaces the document's chunks"
    );
    s.save_document("a", &[]).await.unwrap();
    assert_eq!(
        s.load().await.unwrap().len(),
        1,
        "[save] no chunks empties the document"
    );
    assert_eq!(
        s.delete_document("b").await.unwrap(),
        1,
        "[delete_document] returns how many chunks were removed"
    );
    assert_eq!(s.delete_document("b").await.unwrap(), 0);
    assert!(s.load().await.unwrap().is_empty());

    // a persistent graph over the store survives reopening
    let store: Arc<dyn GraphStore> = Arc::new(fresh().await);
    let g = PersistentGraph::open(store.clone()).await.unwrap();
    let mut plain = chunk("g9", "c", "nothing here", json!({}));
    plain.ordinal = 2;
    g.replace_document("a", &[a.clone(), vec![plain]].concat())
        .await
        .unwrap();
    let before = g.graph().relations_about("alice", 1);
    assert!(!before.is_empty(), "[graph] relations are found");
    let reopened = PersistentGraph::open(store.clone()).await.unwrap();
    assert_eq!(
        reopened.graph().relations_about("alice", 1),
        before,
        "[graph] a reopened graph knows the same relations"
    );
    assert_eq!(
        reopened.graph().stats(),
        g.graph().stats(),
        "[graph] and the same entities and chunks"
    );
    assert_eq!(
        reopened.delete_document("a").await.unwrap(),
        2,
        "[graph] only chunks with entities or relations are kept"
    );
    g.reload().await.unwrap();
    assert!(
        g.graph().relations_about("alice", 1).is_empty(),
        "[graph] reload sees changes made through another graph"
    );
}
