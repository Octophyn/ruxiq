use std::path::Path;
use std::sync::Arc;

use ruxiq_rag::enrich::EnrichmentPipeline;
use ruxiq_rag::{
    Filter, InMemoryVectorStore, Ingestor, KnowledgeBase, LinkEnricher, LinkFollowingRetriever,
    Query, Retriever, VectorRetriever,
};
use ruxiq_testkit::HashEmbedder;

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(name), text).unwrap();
}

struct Wiki {
    _dir: tempfile::TempDir,
    root: std::path::PathBuf,
    base: Arc<dyn Retriever>,
    kb: KnowledgeBase,
}

async fn wiki(files: &[(&str, &str)]) -> Wiki {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for (name, text) in files {
        write(&root, name, text);
    }
    let embedder = Arc::new(HashEmbedder::new(512));
    let store = Arc::new(InMemoryVectorStore::new());
    let ingestor = Ingestor::with_defaults(embedder.clone(), store.clone())
        .unwrap()
        .enrich(EnrichmentPipeline::new().with(Arc::new(LinkEnricher::new())));
    let kb = KnowledgeBase::new(embedder.clone(), store.clone())
        .unwrap()
        .with_ingestor(ingestor);
    let report = kb.ingest_dir(&root).await;
    assert!(report.is_success(), "{:?}", report.failures);
    Wiki {
        base: Arc::new(VectorRetriever::new(embedder, store)),
        kb,
        root,
        _dir: dir,
    }
}

fn uris(hits: &[ruxiq_rag::model::Hit]) -> Vec<String> {
    hits.iter()
        .map(|h| h.chunk.source.uri.rsplit('/').next().unwrap().to_owned())
        .collect()
}

fn overview_wiki() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "overview.md",
            "Billing overview: invoices are generated monthly. For tax rules see [tax details](tax.md).",
        ),
        (
            "tax.md",
            "Sales tax is computed per jurisdiction using the shipping address at checkout.",
        ),
        (
            "unrelated.md",
            "Office plants need water twice a week and indirect sunlight.",
        ),
    ]
}

#[tokio::test]
async fn the_enricher_records_links_as_the_uris_of_the_target_documents() {
    let w = wiki(&overview_wiki()).await;
    let hits = w
        .base
        .retrieve(&Query::new("billing overview invoices monthly").top_k(1))
        .await
        .unwrap();
    let links = hits[0].chunk.metadata["links"].as_array().unwrap();
    assert_eq!(
        links,
        &[serde_json::json!(
            w.root.join("tax.md").display().to_string()
        )]
    );
    assert!(
        w.base
            .retrieve(&Query::new("sales tax jurisdiction").top_k(1))
            .await
            .unwrap()[0]
            .chunk
            .metadata
            .get("links")
            .is_none()
    );
}

#[tokio::test]
async fn linked_documents_are_pulled_in_below_the_direct_matches() {
    let w = wiki(&overview_wiki()).await;
    let q = Query::new("billing overview invoices monthly").top_k(1);
    let plain = w.base.retrieve(&q).await.unwrap();
    assert_eq!(uris(&plain), ["overview.md"]);

    let follow = LinkFollowingRetriever::new(w.base.clone());
    let hits = follow.retrieve(&q).await.unwrap();
    assert_eq!(
        uris(&hits),
        ["overview.md", "tax.md"],
        "the unrelated page is not dragged in"
    );
    assert_eq!(
        hits[0].chunk.id, plain[0].chunk.id,
        "direct matches are untouched"
    );
    let followed = &hits[1];
    assert_eq!(followed.retriever, "links");
    assert_eq!(
        followed.chunk.metadata["followed_from"],
        w.root.join("overview.md").display().to_string()
    );
    assert!((followed.score - plain[0].score * 0.5).abs() < 1e-6);
    assert_eq!(hits.iter().map(|h| h.rank).collect::<Vec<_>>(), [1, 2]);
}

#[tokio::test]
async fn documents_already_in_the_results_are_not_added_twice_and_no_links_means_no_change() {
    let w = wiki(&overview_wiki()).await;
    let follow = LinkFollowingRetriever::new(w.base.clone());
    let both = follow
        .retrieve(
            &Query::new("billing overview invoices tax rules sales tax jurisdiction").top_k(2),
        )
        .await
        .unwrap();
    let names = uris(&both);
    assert_eq!(names.iter().filter(|n| *n == "tax.md").count(), 1);
    assert!(
        both.iter()
            .all(|h| h.chunk.metadata.get("followed_from").is_none()),
        "tax.md matched directly, so it was not 'followed'"
    );

    let q = Query::new("office plants water sunlight").top_k(1);
    assert_eq!(
        uris(&follow.retrieve(&q).await.unwrap()),
        uris(&w.base.retrieve(&q).await.unwrap())
    );
}

fn chain() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "a.md",
            "Alpha zebra topic summary, continued in [part b](b.md).",
        ),
        (
            "b.md",
            "Second step explains bridge details, then see [part c](c.md).",
        ),
        ("c.md", "Third step holds the final lantern answer."),
        ("d.md", "Unlinked page about turnips."),
    ]
}

#[tokio::test]
async fn depth_controls_how_far_links_are_followed_and_scores_compound() {
    let w = wiki(&chain()).await;
    let q = Query::new("alpha zebra topic summary").top_k(1);

    let one = LinkFollowingRetriever::new(w.base.clone())
        .depth(1)
        .retrieve(&q)
        .await
        .unwrap();
    assert_eq!(uris(&one), ["a.md", "b.md"]);

    let two = LinkFollowingRetriever::new(w.base.clone())
        .depth(2)
        .retrieve(&q)
        .await
        .unwrap();
    assert_eq!(uris(&two), ["a.md", "b.md", "c.md"]);
    assert!(two.windows(2).all(|w| w[0].score >= w[1].score));
    assert!(
        (two[2].score - two[0].score * 0.25).abs() < 1e-6,
        "0.5 per step, compounding"
    );
    assert_eq!(
        two[2].chunk.metadata["followed_from"],
        w.root.join("b.md").display().to_string(),
        "provenance names the previous step"
    );

    let capped = LinkFollowingRetriever::new(w.base.clone())
        .depth(2)
        .max_followed(1)
        .retrieve(&q)
        .await
        .unwrap();
    assert_eq!(uris(&capped), ["a.md", "b.md"]);
}

#[tokio::test]
async fn cycles_terminate_and_the_query_filter_still_applies() {
    let w = wiki(&[
        ("x.md", "Loop entry zebra [to y](y.md)"),
        ("y.md", "Loop middle [back to x](x.md) and [to z](z.md)"),
        ("z.md", "Loop end [to x](x.md)"),
    ])
    .await;
    let hits = LinkFollowingRetriever::new(w.base.clone())
        .depth(3)
        .retrieve(&Query::new("zebra loop entry").top_k(1))
        .await
        .unwrap();
    let mut names = uris(&hits);
    names.sort();
    assert_eq!(
        names,
        ["x.md", "y.md", "z.md"],
        "each document appears once even though they link in a circle"
    );

    let only_y = Filter::eq("file_name", "y.md");
    let filtered = LinkFollowingRetriever::new(w.base.clone())
        .retrieve(&Query::new("loop").top_k(5).filter(only_y))
        .await
        .unwrap();
    assert!(
        filtered
            .iter()
            .all(|h| h.chunk.source.uri.ends_with("y.md")),
        "followed results respect the caller's filter"
    );
}

#[tokio::test]
async fn broken_links_are_harmless() {
    let w = wiki(&[("only.md", "Page about zebras with a [dead link](missing.md) and an [external](https://example.com/page).")]).await;
    let hits = LinkFollowingRetriever::new(w.base.clone())
        .retrieve(&Query::new("zebras page").top_k(3))
        .await
        .unwrap();
    assert_eq!(uris(&hits), ["only.md"]);
    let _ = &w.kb;
}

#[tokio::test]
async fn knowledge_base_stages_stack_in_order_and_survive_later_configuration() {
    let w = wiki(&overview_wiki()).await;
    let kb =
        w.kb.wrap(|r| Arc::new(LinkFollowingRetriever::new(r)))
            .with_hybrid_search(Arc::new(ruxiq_rag::Bm25Index::default()));
    // re-ingest so the new keyword index is populated (no embeddings are needed for unchanged chunks)
    assert!(kb.ingest_dir(&w.root).await.is_success());

    let hits = kb
        .search(&Query::new("billing overview invoices monthly").top_k(1))
        .await
        .unwrap();
    assert_eq!(
        uris(&hits),
        ["overview.md", "tax.md"],
        "the wrapper still sits on top of the hybrid retriever added afterwards"
    );
    assert_eq!(hits[1].retriever, "links");
}
