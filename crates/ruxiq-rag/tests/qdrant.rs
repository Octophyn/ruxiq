//! Exercises `QdrantVectorStore` against an in-process fake that emulates the
//! parts of Qdrant's REST API the store uses (collections, upsert, search with
//! filters, scroll paging, count, delete). It proves the store speaks the
//! protocol it believes it does; it does not replace a run against a real server.
#![cfg(feature = "qdrant")]
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use common::{Canned, Recorded, json, serve};
use ruxiq_rag::model::{Chunk, EmbeddedChunk, Metadata, Source, SourceKind, Span};
use ruxiq_rag::store::{QdrantConfig, QdrantVectorStore};
use ruxiq_rag::{Filter, Ingestor, RagError, VectorStore};
use ruxiq_testkit::HashEmbedder;
use serde_json::{Value, json};

#[derive(Default)]
struct Fake {
    dims: Option<usize>,
    points: Vec<(String, Vec<f32>, Value)>,
}

fn lookup<'a>(payload: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(payload, |v, k| v.get(k))
}

fn condition(payload: &Value, c: &Value) -> bool {
    if c.get("must").is_some() || c.get("must_not").is_some() || c.get("should").is_some() {
        return filter(payload, c);
    }
    if let Some(empty) = c.get("is_empty") {
        let v = lookup(payload, empty["key"].as_str().unwrap());
        return v.is_none_or(|v| v.is_null() || v.as_array().is_some_and(|a| a.is_empty()));
    }
    let value = lookup(payload, c["key"].as_str().unwrap());
    if let Some(m) = c.get("match") {
        let want = &m["value"];
        return match value {
            Some(Value::Array(items)) => items.contains(want),
            Some(v) => v == want,
            None => false,
        };
    }
    if let Some(r) = c.get("range") {
        let Some(x) = value.and_then(Value::as_f64) else {
            return false;
        };
        return r.as_object().unwrap().iter().all(|(op, n)| {
            let n = n.as_f64().unwrap();
            match op.as_str() {
                "gt" => x > n,
                "gte" => x >= n,
                "lt" => x < n,
                "lte" => x <= n,
                _ => panic!("fake does not know range op {op}"),
            }
        });
    }
    panic!("fake does not understand condition {c}");
}

fn filter(payload: &Value, f: &Value) -> bool {
    let all = |k: &str| f.get(k).and_then(Value::as_array);
    all("must").is_none_or(|cs| cs.iter().all(|c| condition(payload, c)))
        && all("must_not").is_none_or(|cs| !cs.iter().any(|c| condition(payload, c)))
        && all("should").is_none_or(|cs| cs.is_empty() || cs.iter().any(|c| condition(payload, c)))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    dot / (a.iter().map(|x| x * x).sum::<f32>().sqrt()
        * b.iter().map(|x| x * x).sum::<f32>().sqrt())
}

fn ok(result: Value) -> Canned {
    json(200, json!({ "status": "ok", "result": result }))
}

struct Backend {
    state: Arc<Mutex<Fake>>,
    /// Number of upcoming requests to answer with a 503.
    fail_next: Arc<AtomicUsize>,
}

impl Backend {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(Fake::default())),
            fail_next: Arc::new(AtomicUsize::new(0)),
        }
    }

    async fn serve(&self) -> common::MockServer {
        let (state, fail) = (self.state.clone(), self.fail_next.clone());
        serve(move |req| handle(&state, &fail, req)).await
    }
}

fn handle(state: &Mutex<Fake>, fail: &AtomicUsize, req: &Recorded) -> Canned {
    if fail.load(Ordering::SeqCst) > 0 {
        fail.fetch_sub(1, Ordering::SeqCst);
        return json(503, json!({ "status": { "error": "unavailable" } }));
    }
    let mut fake = state.lock().unwrap();
    let route = req
        .path
        .split('?')
        .next()
        .unwrap()
        .strip_prefix("/collections/docs")
        .unwrap();
    let body = req.json();
    match (req.method.as_str(), route) {
        ("GET", "") => match fake.dims {
            None => json(404, json!({ "status": { "error": "Not found" } })),
            Some(d) => ok(
                json!({ "config": { "params": { "vectors": { "size": d, "distance": "Cosine" } } } }),
            ),
        },
        ("PUT", "") => {
            assert_eq!(body["vectors"]["distance"], "Cosine");
            fake.dims = Some(body["vectors"]["size"].as_u64().unwrap() as usize);
            ok(json!(true))
        }
        ("PUT", "/index") => ok(json!({})),
        ("PUT", "/points") => {
            for p in body["points"].as_array().unwrap() {
                let id = p["id"].as_str().unwrap().to_owned();
                let vector: Vec<f32> = p["vector"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect();
                fake.points.retain(|(pid, ..)| *pid != id);
                fake.points.push((id, vector, p["payload"].clone()));
            }
            ok(json!({ "status": "completed" }))
        }
        ("POST", "/points/search") => {
            let query: Vec<f32> = body["vector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let mut scored: Vec<_> = fake
                .points
                .iter()
                .filter(|(_, _, pl)| body.get("filter").is_none_or(|f| filter(pl, f)))
                .map(|(id, v, pl)| (cosine(&query, v), id, pl))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let limit = body["limit"].as_u64().unwrap() as usize;
            ok(json!(
                scored
                    .into_iter()
                    .take(limit)
                    .map(|(s, id, pl)| json!({ "id": id, "score": s, "payload": pl }))
                    .collect::<Vec<_>>()
            ))
        }
        ("POST", "/points/scroll") => {
            let matching: Vec<_> = fake
                .points
                .iter()
                .filter(|(_, _, pl)| body.get("filter").is_none_or(|f| filter(pl, f)))
                .collect();
            let start = body.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let limit = body["limit"].as_u64().unwrap() as usize;
            let page: Vec<_> = matching
                .iter()
                .skip(start)
                .take(limit)
                .map(|(id, _, pl)| json!({ "id": id, "payload": pl }))
                .collect();
            let next = if start + limit < matching.len() {
                json!(start + limit)
            } else {
                Value::Null
            };
            ok(json!({ "points": page, "next_page_offset": next }))
        }
        ("POST", "/points/count") => {
            let n = fake
                .points
                .iter()
                .filter(|(_, _, pl)| body.get("filter").is_none_or(|f| filter(pl, f)))
                .count();
            ok(json!({ "count": n }))
        }
        ("POST", "/points/delete") => {
            if let Some(ids) = body.get("points").and_then(Value::as_array) {
                let ids: Vec<&str> = ids.iter().map(|i| i.as_str().unwrap()).collect();
                fake.points.retain(|(id, ..)| !ids.contains(&id.as_str()));
            } else {
                let f = body["filter"].clone();
                fake.points.retain(|(_, _, pl)| !filter(pl, &f));
            }
            ok(json!({ "status": "completed" }))
        }
        other => panic!("fake qdrant got an unexpected request: {other:?}"),
    }
}

fn store(url: String) -> QdrantVectorStore {
    QdrantVectorStore::new(
        QdrantConfig::new(url, "docs")
            .api_key("secret-key")
            .max_retries(2),
    )
    .unwrap()
}

fn item(id: &str, doc: &str, v: Vec<f32>, model: &str, lang: &str, year: i64) -> EmbeddedChunk {
    let mut metadata = Metadata::new();
    metadata.insert("lang".into(), json!(lang));
    metadata.insert("year".into(), json!(year));
    metadata.insert("tags".into(), json!(["x", lang]));
    EmbeddedChunk {
        chunk: Chunk {
            id: id.into(),
            doc_id: doc.into(),
            source: Source::new(SourceKind::Memory, doc),
            text: id.into(),
            ordinal: 0,
            span: Span { start: 0, end: 0 },
            parent_id: None,
            metadata,
            content_hash: id.into(),
        },
        vector: v,
        embedding_model: model.into(),
    }
}

#[tokio::test]
async fn creates_the_collection_once_and_authenticates() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());

    s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en", 2024)])
        .await
        .unwrap();
    s.upsert(vec![item("b", "d", vec![0.0, 1.0], "m", "en", 2024)])
        .await
        .unwrap();

    let reqs = server.recorded();
    assert_eq!(
        reqs.iter()
            .filter(|r| r.method == "PUT" && r.path == "/collections/docs")
            .count(),
        1
    );
    assert!(
        reqs.iter()
            .all(|r| r.headers.contains("api-key: secret-key"))
    );
    assert_eq!(backend.state.lock().unwrap().dims, Some(2));
    assert_eq!(s.count().await.unwrap(), 2);
}

#[tokio::test]
async fn search_ranks_and_returns_the_stored_chunk() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    s.upsert(vec![
        item("x", "d", vec![1.0, 0.0], "m", "en", 2024),
        item("y", "d", vec![0.7, 0.7], "m", "en", 2024),
        item("z", "d", vec![0.0, 1.0], "m", "en", 2024),
    ])
    .await
    .unwrap();
    let hits = s.search(&[1.0, 0.1], 2, None).await.unwrap();
    assert_eq!(
        hits.iter().map(|h| h.chunk.id.as_str()).collect::<Vec<_>>(),
        ["x", "y"]
    );
    assert!(hits[0].score > hits[1].score);
    assert_eq!(hits[0].chunk.metadata["lang"], "en");
}

#[tokio::test]
async fn filters_are_pushed_down_and_agree_with_in_memory_semantics() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    s.upsert(vec![
        item("en21", "d", vec![1.0, 0.0], "m", "en", 2021),
        item("en24", "d", vec![0.9, 0.1], "m", "en", 2024),
        item("fr24", "d", vec![0.8, 0.2], "m", "fr", 2024),
    ])
    .await
    .unwrap();

    let ids = |hits: Vec<ruxiq_rag::store::ScoredChunk>| {
        let mut v: Vec<_> = hits.into_iter().map(|h| h.chunk.id).collect();
        v.sort();
        v
    };
    let q = [1.0, 0.0];
    let filters = [
        Filter::eq("lang", "en"),
        Filter::eq("lang", "en").and(Filter::Gte("year".into(), 2022.0)),
        Filter::eq("lang", "fr").or(Filter::Lt("year".into(), 2022.0)),
        Filter::Not(Box::new(Filter::eq("lang", "en"))),
        Filter::eq("tags", "fr"),
        Filter::In("lang".into(), vec![json!("fr"), json!("de")]),
        Filter::Exists("year".into()),
        Filter::Exists("missing".into()),
    ];
    for f in filters {
        let remote = ids(s.search(&q, 10, Some(&f)).await.unwrap());
        let local = ids(
            // the in-memory store defines the reference semantics
            {
                let mem = ruxiq_rag::InMemoryVectorStore::new();
                mem.upsert(vec![
                    item("en21", "d", vec![1.0, 0.0], "m", "en", 2021),
                    item("en24", "d", vec![0.9, 0.1], "m", "en", 2024),
                    item("fr24", "d", vec![0.8, 0.2], "m", "fr", 2024),
                ])
                .await
                .unwrap();
                mem.search(&q, 10, Some(&f)).await.unwrap()
            },
        );
        assert_eq!(remote, local, "filter {f:?}");
    }
}

#[tokio::test]
async fn unsupported_filter_values_fail_before_any_request_is_wasted() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en", 2024)])
        .await
        .unwrap();
    let err = s
        .search(&[1.0, 0.0], 1, Some(&Filter::eq("year", 1.5)))
        .await
        .unwrap_err();
    assert!(matches!(err, RagError::InvalidInput(_)));
    assert!(
        server
            .recorded()
            .iter()
            .all(|r| r.path != "/collections/docs/points/search")
    );
}

#[tokio::test]
async fn chunk_ids_pages_through_scroll_and_deletes_work() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    let items: Vec<_> = (0..600)
        .map(|i| {
            item(
                &format!("c{i}"),
                "big",
                vec![1.0, i as f32],
                "m",
                "en",
                2024,
            )
        })
        .collect();
    s.upsert(items).await.unwrap();
    s.upsert(vec![item(
        "other",
        "small",
        vec![1.0, 0.0],
        "m",
        "en",
        2024,
    )])
    .await
    .unwrap();

    assert_eq!(s.chunk_ids("big").await.unwrap().len(), 600);
    let scrolls = server
        .recorded()
        .iter()
        .filter(|r| r.path.ends_with("/points/scroll"))
        .count();
    assert!(
        scrolls >= 3,
        "600 ids need two pages (plus the model probe), saw {scrolls}"
    );

    s.delete_chunks(&["c0".into(), "c1".into(), "never-existed".into()])
        .await
        .unwrap();
    assert_eq!(s.chunk_ids("big").await.unwrap().len(), 598);
    assert_eq!(s.delete_document("big").await.unwrap(), 598);
    assert_eq!(s.delete_document("big").await.unwrap(), 0);
    assert_eq!(s.count().await.unwrap(), 1);
}

#[tokio::test]
async fn documents_are_listed_with_their_sources_and_chunk_counts() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    assert!(s.documents().await.unwrap().is_empty(), "no collection yet");
    s.upsert(vec![
        item("a1", "doc-a", vec![1.0, 0.0], "m", "en", 2024),
        item("a2", "doc-a", vec![0.9, 0.1], "m", "en", 2024),
        item("b1", "doc-b", vec![0.0, 1.0], "m", "en", 2024),
    ])
    .await
    .unwrap();
    let docs = s.documents().await.unwrap();
    assert_eq!(docs.len(), 2);
    let a = docs.iter().find(|d| d.doc_id == "doc-a").unwrap();
    assert_eq!((a.chunks, a.source.uri.as_str()), (2, "doc-a"));
    assert_eq!(a.source.kind, SourceKind::Memory);
}

#[tokio::test]
async fn a_new_process_validates_dimensions_and_model_of_an_existing_collection() {
    let backend = Backend::new();
    let server = backend.serve().await;
    store(server.url())
        .upsert(vec![item("a", "d", vec![1.0, 0.0], "model-a", "en", 2024)])
        .await
        .unwrap();

    // fresh store instance = empty cache, like a restarted service
    let again = store(server.url());
    assert!(matches!(
        again
            .upsert(vec![item("b", "d", vec![1.0, 0.0], "model-b", "en", 2024)])
            .await,
        Err(RagError::ModelMismatch { .. })
    ));
    assert!(matches!(
        again
            .upsert(vec![item(
                "b",
                "d",
                vec![1.0, 0.0, 0.0],
                "model-a",
                "en",
                2024
            )])
            .await,
        Err(RagError::DimensionMismatch {
            expected: 2,
            actual: 3
        })
    ));
    assert!(matches!(
        again.search(&[1.0], 1, None).await,
        Err(RagError::DimensionMismatch { .. })
    ));
    again
        .upsert(vec![item("b", "d", vec![0.0, 1.0], "model-a", "en", 2024)])
        .await
        .unwrap();
    assert_eq!(again.count().await.unwrap(), 2);
}

#[tokio::test]
async fn batches_with_mixed_vectors_are_rejected_without_touching_the_server() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    let bad = s
        .upsert(vec![
            item("a", "d", vec![1.0, 0.0], "m", "en", 2024),
            item("b", "d", vec![1.0], "m", "en", 2024),
        ])
        .await;
    assert!(matches!(bad, Err(RagError::DimensionMismatch { .. })));
    assert!(server.recorded().is_empty());
}

#[tokio::test]
async fn reads_on_a_missing_collection_are_empty_and_create_nothing() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());
    assert!(s.search(&[1.0, 0.0], 3, None).await.unwrap().is_empty());
    assert!(s.chunk_ids("d").await.unwrap().is_empty());
    assert_eq!(s.count().await.unwrap(), 0);
    assert_eq!(s.delete_document("d").await.unwrap(), 0);
    s.delete_chunks(&["x".into()]).await.unwrap();
    assert!(server.recorded().iter().all(|r| r.method == "GET"));
    assert_eq!(backend.state.lock().unwrap().dims, None);
}

#[tokio::test]
async fn transient_failures_are_retried_but_not_forever() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let s = store(server.url());

    backend.fail_next.store(2, Ordering::SeqCst);
    s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en", 2024)])
        .await
        .unwrap();
    assert_eq!(backend.state.lock().unwrap().points.len(), 1);

    backend.fail_next.store(10, Ordering::SeqCst);
    let err = s.count().await.unwrap_err();
    assert!(matches!(&err, RagError::Store(m) if m.contains("503")));
}

#[tokio::test]
async fn full_ingestion_pipeline_is_incremental_against_qdrant() {
    let backend = Backend::new();
    let server = backend.serve().await;
    let embedder = Arc::new(HashEmbedder::default());
    let ingestor =
        Ingestor::with_defaults(embedder.clone(), Arc::new(store(server.url()))).unwrap();
    let doc = |text: &str| {
        ruxiq_rag::model::Document::new(Source::new(SourceKind::Memory, "notes"), text)
    };

    let first = ingestor
        .ingest_documents(vec![doc("rust ownership and borrowing")])
        .await;
    assert!(first.is_success(), "{:?}", first.failures);
    let embedded = embedder.texts_embedded();

    let again = ingestor
        .ingest_documents(vec![doc("rust ownership and borrowing")])
        .await;
    assert_eq!((again.chunks_added, again.chunks_unchanged), (0, 1));
    assert_eq!(embedder.texts_embedded(), embedded);

    let edited = ingestor
        .ingest_documents(vec![doc("completely different text now")])
        .await;
    assert_eq!((edited.chunks_added, edited.chunks_removed), (1, 1));
    assert_eq!(backend.state.lock().unwrap().points.len(), 1);
}

#[tokio::test]
async fn tenant_and_acl_filters_select_the_same_chunks_in_qdrant_as_in_memory() {
    use ruxiq_rag::AccessContext;

    let tagged = |id: &str, tenant: &str, acl: Value| {
        let mut e = item(id, "d", vec![1.0, 0.0], "m", "en", 2024);
        e.chunk.metadata.insert("tenant".into(), json!(tenant));
        e.chunk.metadata.insert("acl".into(), acl);
        e
    };
    let items = || {
        vec![
            tagged("public", "acme", json!(["*"])),
            tagged("alice", "acme", json!(["alice"])),
            tagged("team", "acme", json!(["eng", "hr"])),
            tagged("none", "acme", json!([])),
            tagged("other-tenant", "globex", json!(["*"])),
            tagged("other-alice", "globex", json!(["alice"])),
        ]
    };

    let backend = Backend::new();
    let server = backend.serve().await;
    let remote = store(server.url());
    remote.upsert(items()).await.unwrap();
    let local = ruxiq_rag::InMemoryVectorStore::new();
    local.upsert(items()).await.unwrap();

    for ctx in [
        AccessContext::new("acme"),
        AccessContext::new("acme").principal("alice"),
        AccessContext::new("acme")
            .principal("hr")
            .principal("alice"),
        AccessContext::new("globex").principal("alice"),
        AccessContext::new("initech"),
    ] {
        let ids = |hits: Vec<ruxiq_rag::store::ScoredChunk>| {
            let mut v: Vec<_> = hits.into_iter().map(|h| h.chunk.id).collect();
            v.sort();
            v
        };
        let f = ctx.filter();
        let (r, l) = (
            ids(remote.search(&[1.0, 0.0], 10, Some(&f)).await.unwrap()),
            ids(local.search(&[1.0, 0.0], 10, Some(&f)).await.unwrap()),
        );
        assert_eq!(r, l, "{ctx:?}");
    }
}

#[tokio::test]
async fn the_api_key_never_follows_a_redirect_to_another_host() {
    let elsewhere = serve(|_| json(200, json!({ "result": { "count": 0 } }))).await;
    let target = elsewhere.url().replace("127.0.0.1", "localhost");
    let server = serve(move |r: &Recorded| {
        Canned {
            status: 307,
            body: String::new(),
            content_type: "text/plain".into(),
            headers: vec![],
        }
        .header("Location", &format!("{target}{}", r.path))
    })
    .await;
    assert!(store(server.url()).count().await.is_err());
    assert!(
        elsewhere.recorded().is_empty(),
        "the api-key must not reach another host"
    );
}
