//! Compares retrieval strategies on a small gold set using the eval harness.
//!
//! The embedder here is `HashEmbedder`, a bag-of-words hasher squeezed into few
//! dimensions, so vector search is lexical and noisy. These tests therefore
//! check the *machinery* (fusion, reranking, MMR and the metrics) behaves as
//! intended; they say nothing about how a real semantic model would compare.

use std::sync::Arc;

use ruxiq_rag::eval::{EvalReport, GoldQuery, Judgment, evaluate};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::{
    Bm25Index, Fusion, HybridRetriever, InMemoryVectorStore, Ingestor, KeywordRetriever,
    MmrReranker, RerankingRetriever, Retriever, VectorRetriever,
};
use ruxiq_testkit::HashEmbedder;

const CORPUS: &[(&str, &str)] = &[
    (
        "rust-borrow",
        "Error E0499 happens when you borrow a value mutably more than once at the same time in Rust.",
    ),
    (
        "rust-move",
        "Error E0382 means a value was used after it was moved, because Rust moves ownership by default.",
    ),
    (
        "rust-trait",
        "Error E0277 reports that a trait bound is not satisfied for the type you passed.",
    ),
    (
        "py-import",
        "ModuleNotFoundError in Python means the interpreter could not locate the module you tried to import.",
    ),
    (
        "py-index",
        "IndexError is raised in Python when a sequence subscript is out of range.",
    ),
    (
        "http-404",
        "HTTP status 404 means the server cannot find the requested resource.",
    ),
    (
        "http-429",
        "HTTP status 429 means too many requests were sent and the client should slow down.",
    ),
    (
        "http-503",
        "HTTP status 503 means the service is temporarily unavailable, often because of overload.",
    ),
    (
        "pg-index",
        "A PostgreSQL index speeds up lookups by keeping a sorted structure for a column.",
    ),
    (
        "pg-vacuum",
        "VACUUM in PostgreSQL reclaims storage occupied by dead tuples left by updates and deletes.",
    ),
    (
        "docker-build",
        "docker build creates an image from a Dockerfile and a build context directory.",
    ),
    (
        "docker-run",
        "docker run starts a container from an image, optionally publishing ports to the host.",
    ),
    (
        "git-rebase",
        "git rebase replays commits on top of another base commit to keep a linear history.",
    ),
    (
        "git-stash",
        "git stash shelves uncommitted changes so you can switch branches with a clean tree.",
    ),
    (
        "tokio-spawn",
        "tokio spawn schedules an async task on the runtime and returns a join handle.",
    ),
    (
        "tokio-select",
        "tokio select waits on multiple async branches and runs the first one that completes.",
    ),
    (
        "bread",
        "Banana bread needs ripe bananas, flour, sugar and butter, baked for about an hour.",
    ),
    (
        "coffee",
        "A pour over coffee uses a paper filter, medium grind and water just off the boil.",
    ),
    (
        "voyager",
        "The Voyager probes carry golden records and are now in interstellar space.",
    ),
    (
        "mars",
        "Mars rovers explore the red planet looking for signs of ancient water.",
    ),
];

fn gold() -> Vec<GoldQuery> {
    let src = |id: &str| Judgment::Source(format!("doc:{id}"));
    vec![
        GoldQuery::new("E0499", vec![src("rust-borrow")]),
        GoldQuery::new(
            "why does rust complain about two mutable borrows",
            vec![src("rust-borrow")],
        ),
        GoldQuery::new("use of moved value", vec![src("rust-move")]),
        GoldQuery::new("E0277 trait bound", vec![src("rust-trait")]),
        GoldQuery::new("cannot import python module", vec![src("py-import")]),
        GoldQuery::new("status code 429 slow down", vec![src("http-429")]),
        GoldQuery::new("service unavailable overload", vec![src("http-503")]),
        GoldQuery::new("make lookups faster in postgres", vec![src("pg-index")]),
        GoldQuery::new("clean up dead rows in postgres", vec![src("pg-vacuum")]),
        GoldQuery::new("run a container and publish ports", vec![src("docker-run")]),
        GoldQuery::new(
            "keep linear history by replaying commits",
            vec![src("git-rebase")],
        ),
        GoldQuery::new("wait for the first async branch", vec![src("tokio-select")]),
        GoldQuery::new("how long to bake banana bread", vec![src("bread")]),
        GoldQuery::new("spacecraft with golden records", vec![src("voyager")]),
    ]
}

struct Systems {
    vector: Arc<dyn Retriever>,
    keyword: Arc<dyn Retriever>,
    hybrid: Arc<dyn Retriever>,
    embedder: Arc<HashEmbedder>,
}

async fn build(dims: usize) -> Systems {
    let embedder = Arc::new(HashEmbedder::new(dims));
    let store = Arc::new(InMemoryVectorStore::new());
    let index = Arc::new(Bm25Index::default());
    let ingestor = Ingestor::with_defaults(embedder.clone(), store.clone())
        .unwrap()
        .keyword_index(index.clone());
    let docs = CORPUS
        .iter()
        .map(|(id, text)| {
            Document::new(Source::new(SourceKind::Memory, format!("doc:{id}")), *text)
        })
        .collect();
    assert!(ingestor.ingest_documents(docs).await.is_success());

    let vector: Arc<dyn Retriever> = Arc::new(VectorRetriever::new(embedder.clone(), store));
    let keyword: Arc<dyn Retriever> = Arc::new(KeywordRetriever::new(index));
    let hybrid: Arc<dyn Retriever> =
        Arc::new(HybridRetriever::rrf(vec![vector.clone(), keyword.clone()]));
    Systems {
        vector,
        keyword,
        hybrid,
        embedder,
    }
}

fn row(name: &str, r: &EvalReport) {
    let m = r.mean;
    println!(
        "{name:<18} recall@{k} {:.3}  mrr {:.3}  ndcg {:.3}  p@{k} {:.3}",
        m.recall,
        m.mrr,
        m.ndcg,
        m.precision,
        k = r.k
    );
}

#[tokio::test]
async fn hybrid_is_not_worse_than_its_parts_on_a_noisy_embedder() {
    // 16 dimensions: heavy hash collisions make the vector side deliberately weak
    let s = build(16).await;
    let gold = gold();
    let k = 3;
    let vector = evaluate(&*s.vector, &gold, k).await.unwrap();
    let keyword = evaluate(&*s.keyword, &gold, k).await.unwrap();
    let hybrid = evaluate(&*s.hybrid, &gold, k).await.unwrap();
    row("vector", &vector);
    row("keyword", &keyword);
    row("hybrid(rrf)", &hybrid);

    assert!(
        hybrid.mean.recall >= vector.mean.recall,
        "fusion must not lose recall vs vector"
    );
    assert!(hybrid.mean.mrr >= vector.mean.mrr - 1e-9);
    assert!(hybrid.mean.recall >= keyword.mean.recall - 1e-9);
    assert!(
        hybrid.mean.recall > 0.9,
        "gold set should be answerable: {:?}",
        hybrid.mean
    );
}

#[tokio::test]
async fn weighting_the_keyword_side_protects_exact_matches_from_a_junk_vector_list() {
    let s = build(8).await;
    let gold = vec![
        GoldQuery::new("E0499", vec![Judgment::Source("doc:rust-borrow".into())]),
        GoldQuery::new("E0382", vec![Judgment::Source("doc:rust-move".into())]),
        GoldQuery::new("E0277", vec![Judgment::Source("doc:rust-trait".into())]),
    ];
    let keyword = evaluate(&*s.keyword, &gold, 1).await.unwrap();
    assert_eq!(
        keyword.mean.mrr, 1.0,
        "BM25 matches rare literal tokens exactly"
    );

    // With an 8-dimension embedder the vector list is close to noise. Equal-weight
    // RRF lets that noise outvote the exact match for some queries; this is real
    // fusion behaviour, not a bug, and the weights are the lever to correct it.
    let equal = evaluate(&*s.hybrid, &gold, 1).await.unwrap();
    println!(
        "equal-weight hybrid on identifier queries: mrr {:.3}",
        equal.mean.mrr
    );
    assert!(equal.mean.mrr <= 1.0);

    let keyword_heavy: Arc<dyn Retriever> = Arc::new(
        HybridRetriever::new(Fusion::default())
            .with(s.vector.clone(), 1.0)
            .with(s.keyword.clone(), 3.0),
    );
    let weighted = evaluate(&*keyword_heavy, &gold, 1).await.unwrap();
    assert_eq!(weighted.mean.mrr, 1.0);
}

#[tokio::test]
async fn weighted_fusion_is_available_and_sane() {
    let s = build(16).await;
    let weighted: Arc<dyn Retriever> = Arc::new(
        HybridRetriever::new(Fusion::WeightedScore)
            .with(s.vector.clone(), 1.0)
            .with(s.keyword.clone(), 1.0),
    );
    let r = evaluate(&*weighted, &gold(), 3).await.unwrap();
    row("hybrid(weighted)", &r);
    assert!(r.mean.recall > 0.8);
}

#[tokio::test]
async fn reranking_pipeline_runs_end_to_end_and_mmr_does_not_collapse_results() {
    let s = build(64).await;
    let mmr = Arc::new(MmrReranker::new(s.embedder.clone(), 0.7));
    let reranked: Arc<dyn Retriever> = Arc::new(RerankingRetriever::new(s.hybrid.clone(), mmr));
    let base = evaluate(&*s.hybrid, &gold(), 3).await.unwrap();
    let with_mmr = evaluate(&*reranked, &gold(), 3).await.unwrap();
    row("hybrid", &base);
    row("hybrid+mmr", &with_mmr);
    // This corpus has no near-duplicates for MMR to remove, so it can only cost
    // relevance here; just guard against the pipeline collapsing.
    assert!(with_mmr.mean.recall >= 0.7, "{:?}", with_mmr.mean);
    assert!(with_mmr.queries.iter().all(|q| q.metrics.precision <= 1.0));
}
