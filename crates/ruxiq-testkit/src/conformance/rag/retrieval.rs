//! Suites for the query-time traits: `Retriever` and `Reranker`.

use std::collections::{HashMap, HashSet};
use std::future::Future;

use ruxiq_rag::model::{Chunk, Hit};
use ruxiq_rag::{Filter, Query, Reranker, Retriever};
use serde_json::json;

use super::{assert_descending, chunk};

/// Eight chunks over four documents: two about Rust ownership (one English, one French), the rest about other
/// topics, so an obvious query has an obvious answer.
fn retrieval_corpus() -> Vec<Chunk> {
    let en = json!({"lang": "en"});
    let fr = json!({"lang": "fr"});
    vec![
        chunk(
            "r1",
            "doc1",
            "Rust ownership rules and the borrow checker keep memory safe without a garbage collector",
            en.clone(),
        ),
        chunk(
            "r2",
            "doc1",
            "Cargo is the package manager and build tool of the language",
            en.clone(),
        ),
        chunk(
            "r3",
            "doc2",
            "Sourdough bread needs flour, water, salt and a lively starter",
            en.clone(),
        ),
        chunk(
            "r4",
            "doc2",
            "Proofing dough overnight in the fridge improves bread flavour",
            en.clone(),
        ),
        chunk(
            "r5",
            "doc3",
            "Rust ownership: le borrow checker vérifie les références",
            fr.clone(),
        ),
        chunk(
            "r6",
            "doc3",
            "Les volcans d'Islande entrent souvent en éruption",
            fr,
        ),
        chunk(
            "r7",
            "doc4",
            "Mount Everest is the highest mountain above sea level",
            en.clone(),
        ),
        chunk(
            "r8",
            "doc4",
            "Tides are caused by the gravitational pull of the moon",
            en,
        ),
    ]
}

/// The documented shape of any hit list: at most `top_k`, best first, ranked from 1, no duplicates, only
/// chunks from the corpus, returned unchanged apart from added metadata.
fn assert_hits(hits: &[Hit], top_k: usize, corpus: &HashMap<String, Chunk>, scenario: &str) {
    assert!(
        hits.len() <= top_k,
        "[{scenario}] at most top_k hits ({} > {top_k})",
        hits.len()
    );
    let scores: Vec<f32> = hits.iter().map(|h| h.score).collect();
    assert_descending(&scores, scenario);
    let ranks: Vec<usize> = hits.iter().map(|h| h.rank).collect();
    let expected: Vec<usize> = (1..=hits.len()).collect();
    assert_eq!(ranks, expected, "[{scenario}] hits are ranked from 1");
    let mut seen = HashSet::new();
    for hit in hits {
        assert!(
            seen.insert(hit.chunk.id.as_str()),
            "[{scenario}] chunk {} is returned twice",
            hit.chunk.id
        );
        let original = corpus.get(&hit.chunk.id).unwrap_or_else(|| {
            panic!(
                "[{scenario}] hit {} is not one of the indexed chunks",
                hit.chunk.id
            )
        });
        assert_eq!(
            (&hit.chunk.text, &hit.chunk.doc_id, &hit.chunk.source),
            (&original.text, &original.doc_id, &original.source),
            "[{scenario}] a hit carries the indexed chunk unchanged"
        );
        assert!(
            !hit.retriever.is_empty(),
            "[{scenario}] every hit names the retriever that produced it"
        );
    }
}

fn hit_ids(hits: &[Hit]) -> Vec<&str> {
    hits.iter().map(|h| h.chunk.id.as_str()).collect()
}

/// Runs every `Retriever` scenario against a retriever built over a fixed corpus.
///
/// `build` receives the corpus (eight chunks over four documents, each with `lang` metadata of `en` or `fr`)
/// and must index all of it, unchanged, and return a retriever over it. The suite then checks the promises of
/// `Retriever` and `Query`: hits best first and ranked from 1, at most `top_k`, only indexed chunks, the
/// `filter` honoured, hits scoring below `min_score` dropped, an obvious query answered, results deterministic,
/// and an empty query either refused or answered without panicking.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_retriever_is_a_retriever() {
///     ruxiq_testkit::conformance::retriever(|chunks| async move {
///         let index = MyIndex::new();
///         index.add(chunks).await;
///         MyRetriever::new(index)
///     })
///     .await;
/// }
/// ```
pub async fn retriever<R, F, Fut>(build: F)
where
    R: Retriever,
    F: FnOnce(Vec<Chunk>) -> Fut,
    Fut: Future<Output = R>,
{
    let chunks = retrieval_corpus();
    let corpus: HashMap<String, Chunk> = chunks.iter().map(|c| (c.id.clone(), c.clone())).collect();
    let r = build(chunks).await;
    assert!(!r.name().is_empty(), "[name] a retriever has a name");

    let ownership = "rust ownership borrow checker";
    let hits = r
        .retrieve(&Query::new(ownership).top_k(5))
        .await
        .expect("[relevance] retrieve succeeds");
    assert_hits(&hits, 5, &corpus, "relevance");
    assert!(
        hits.iter().all(|h| h.retriever == r.name()),
        "[name] every hit is labelled with the retriever's name() ({:?})",
        hits.iter()
            .map(|h| h.retriever.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        hits.first()
            .is_some_and(|h| ["r1", "r5"].contains(&h.chunk.id.as_str())),
        "[relevance] an obvious query finds the obvious chunk first, got {:?}",
        hit_ids(&hits)
    );

    for top_k in [1, 2, 3] {
        let hits = r
            .retrieve(&Query::new("bread flour dough").top_k(top_k))
            .await
            .unwrap();
        assert_hits(&hits, top_k, &corpus, "top_k");
        assert!(!hits.is_empty(), "[top_k] {top_k}: relevant chunks exist");
    }
    let hits = r
        .retrieve(&Query::new("bread flour dough").top_k(0))
        .await
        .unwrap_or_default();
    assert!(hits.is_empty(), "[top_k] 0 returns nothing");

    let first = r.retrieve(&Query::new(ownership).top_k(5)).await.unwrap();
    let again = r.retrieve(&Query::new(ownership).top_k(5)).await.unwrap();
    assert_eq!(
        hit_ids(&again),
        hit_ids(&first),
        "[deterministic] the same query gives the same results"
    );

    // filters
    for (lang, expected_top) in [("fr", "r5"), ("en", "r1")] {
        let filter = Filter::eq("lang", lang);
        let hits = r
            .retrieve(&Query::new(ownership).top_k(5).filter(filter.clone()))
            .await
            .unwrap();
        assert_hits(&hits, 5, &corpus, "filter");
        assert!(
            hits.iter()
                .all(|h| filter.matches(&corpus[&h.chunk.id].metadata)),
            "[filter] lang={lang}: only matching chunks, got {:?}",
            hit_ids(&hits)
        );
        assert_eq!(
            hits.first().map(|h| h.chunk.id.as_str()),
            Some(expected_top),
            "[filter] lang={lang}: the best matching chunk is still found"
        );
    }
    let hits = r
        .retrieve(
            &Query::new(ownership)
                .top_k(5)
                .filter(Filter::eq("lang", "xx")),
        )
        .await
        .unwrap();
    assert!(
        hits.is_empty(),
        "[filter] nothing matches, nothing returned"
    );

    // min_score
    let all = r
        .retrieve(&Query::new("bread flour dough").top_k(8))
        .await
        .unwrap();
    if let Some(floor) = all.get(1).map(|h| h.score) {
        let hits = r
            .retrieve(&Query::new("bread flour dough").top_k(8).min_score(floor))
            .await
            .unwrap();
        assert_hits(&hits, 8, &corpus, "min_score");
        assert!(
            !hits.is_empty() && hits.iter().all(|h| h.score >= floor),
            "[min_score] hits scoring below {floor} are dropped, others kept: {:?}",
            hits.iter().map(|h| h.score).collect::<Vec<_>>()
        );
    }
    let hits = r
        .retrieve(&Query::new(ownership).top_k(5).min_score(f32::MAX))
        .await
        .unwrap();
    assert!(
        hits.is_empty(),
        "[min_score] an unreachable floor drops everything"
    );

    // empty queries: refused or answered, never a panic
    for text in ["", "   "] {
        if let Ok(hits) = r.retrieve(&Query::new(text).top_k(3)).await {
            assert_hits(&hits, 3, &corpus, "empty query");
        }
    }
}

fn first_stage(scores: &[f32]) -> Vec<Hit> {
    let texts = [
        "Rust ownership rules and the borrow checker keep memory safe",
        "The borrow checker rejects dangling references in Rust",
        "Sourdough bread needs flour, water and salt",
        "Rust ownership and borrowing explained with examples",
        "Mount Everest is the highest mountain above sea level",
        "Lifetimes tell the borrow checker how long references live",
    ];
    scores
        .iter()
        .enumerate()
        .map(|(i, &score)| Hit {
            chunk: chunk(
                &format!("h{i}"),
                &format!("doc{}", i / 2),
                texts[i % texts.len()],
                json!({"lang": "en"}),
            ),
            score,
            retriever: "vector".into(),
            rank: i + 1,
        })
        .collect()
}

fn assert_reranked(input: &[Hit], output: &[Hit], scenario: &str) {
    let corpus: HashMap<String, Chunk> = input
        .iter()
        .map(|h| (h.chunk.id.clone(), h.chunk.clone()))
        .collect();
    assert!(
        output.len() <= input.len(),
        "[{scenario}] never more hits than it was given"
    );
    assert_hits(output, input.len(), &corpus, scenario);
    for hit in output {
        assert_eq!(
            hit.chunk, corpus[&hit.chunk.id],
            "[{scenario}] chunks come back unchanged"
        );
    }
}

/// Runs every `Reranker` scenario against `reranker`.
///
/// Checks the documented promises of `rerank`: hits come back best first (ranked from 1), never more than
/// were given, and only hits that were given (no invented or duplicated hits, chunks unchanged); an empty input
/// gives an empty output. The query is about Rust ownership and the hits are a mix of relevant and irrelevant
/// passages. `rerank` is called four times, three of them with non-empty input (useful for scripting a
/// model-backed reranker).
///
/// ```ignore
/// #[tokio::test]
/// async fn my_reranker_is_a_reranker() {
///     ruxiq_testkit::conformance::reranker(&MyReranker::new()).await;
/// }
/// ```
pub async fn reranker<R: Reranker + ?Sized>(reranker: &R) {
    let query = "rust ownership borrow checker";
    assert!(!reranker.name().is_empty(), "[name] a reranker has a name");

    let out = reranker
        .rerank(query, vec![])
        .await
        .expect("[empty] reranking nothing succeeds");
    assert!(out.is_empty(), "[empty] no hits in, no hits out");

    let one = first_stage(&[0.5]);
    let out = reranker.rerank(query, one.clone()).await.unwrap();
    assert_reranked(&one, &out, "single");

    let sorted = first_stage(&[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]);
    let out = reranker.rerank(query, sorted.clone()).await.unwrap();
    assert_reranked(&sorted, &out, "rerank");

    // first-stage hits that arrive out of order, with tied and negative scores
    let unsorted = first_stage(&[0.1, 0.7, -0.2, 0.7, 0.3]);
    let out = reranker.rerank(query, unsorted.clone()).await.unwrap();
    assert_reranked(&unsorted, &out, "unsorted input");
}
