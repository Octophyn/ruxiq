mod common;

use std::sync::Arc;

use common::FnLlm;
use ruxiq_rag::enrich::{EnrichOptions, EnrichmentPipeline, LlmEnricher};
use ruxiq_rag::eval::{GoldQuery, Judgment, evaluate};
use ruxiq_rag::graph::{CommunityRetriever, CommunitySummarizer};
use ruxiq_rag::model::{Chunk, Document, Metadata, Source, SourceKind, Span};
use ruxiq_rag::{
    GraphIndex, GraphRetriever, HybridRetriever, InMemoryGraph, InMemoryVectorStore, Ingestor,
    Query, RagError, Retriever, VectorRetriever,
};
use ruxiq_testkit::HashEmbedder;
use serde_json::json;

fn chunk(
    id: &str,
    doc: &str,
    text: &str,
    entities: &[(&str, &str)],
    relations: &[(&str, &str, &str)],
) -> Chunk {
    let mut metadata = Metadata::new();
    metadata.insert(
        "entities".into(),
        json!(entities.iter().map(|(n, _)| n).collect::<Vec<_>>()),
    );
    metadata.insert(
        "entity_types".into(),
        json!(
            entities
                .iter()
                .map(|(n, t)| json!({"name": n, "type": t}))
                .collect::<Vec<_>>()
        ),
    );
    metadata.insert(
        "relations".into(),
        json!(
            relations
                .iter()
                .map(|(s, p, o)| json!({"subject": s, "predicate": p, "object": o}))
                .collect::<Vec<_>>()
        ),
    );
    Chunk {
        id: id.into(),
        doc_id: doc.into(),
        source: Source::new(SourceKind::Memory, doc),
        text: text.into(),
        ordinal: 0,
        span: Span {
            start: 0,
            end: text.len(),
        },
        parent_id: None,
        metadata,
        content_hash: id.into(),
    }
}

async fn graph_of(chunks: Vec<(&str, Vec<Chunk>)>) -> Arc<InMemoryGraph> {
    let g = Arc::new(InMemoryGraph::new());
    for (doc, cs) in chunks {
        g.replace_document(doc, &cs).await.unwrap();
    }
    g
}

fn ids(hits: &[ruxiq_rag::model::Hit]) -> Vec<&str> {
    hits.iter().map(|h| h.chunk.id.as_str()).collect()
}

// ------------------------------------------------------------------ linking

#[tokio::test]
async fn entities_are_linked_by_longest_whole_word_match_ignoring_case_and_punctuation() {
    let g = graph_of(vec![(
        "d",
        vec![chunk(
            "c",
            "d",
            "x",
            &[
                ("New York City", "place"),
                ("York", "place"),
                ("ACME Corp.", "org"),
                ("Init", "org"),
            ],
            &[],
        )],
    )])
    .await;

    assert_eq!(
        g.link("flights to new york city, please"),
        ["new york city"],
        "the longer name wins and does not also match 'york'"
    );
    assert_eq!(g.link("is York nice?"), ["york"]);
    assert_eq!(
        g.link("who owns acme corp"),
        ["acme corp"],
        "punctuation and case are ignored"
    );
    assert!(
        g.link("Initech and Initially").is_empty(),
        "'Init' must not match inside other words"
    );
    assert!(g.link("nothing relevant here").is_empty());
    assert!(g.link("").is_empty());
    assert_eq!(
        g.entity("ACME  corp").unwrap(),
        ("ACME Corp.".to_owned(), Some("org".to_owned()))
    );
}

// -------------------------------------------------------------- hops and scores

fn chain() -> Vec<(&'static str, Vec<Chunk>)> {
    vec![
        (
            "d1",
            vec![chunk(
                "c1",
                "d1",
                "Ann knows Bob",
                &[("Ann", "p"), ("Bob", "p")],
                &[("Ann", "knows", "Bob")],
            )],
        ),
        (
            "d2",
            vec![chunk(
                "c2",
                "d2",
                "Bob knows Cy",
                &[],
                &[("Bob", "knows", "Cy")],
            )],
        ),
        (
            "d3",
            vec![chunk(
                "c3",
                "d3",
                "Cy knows Di",
                &[],
                &[("Cy", "knows", "Di")],
            )],
        ),
    ]
}

#[tokio::test]
async fn more_hops_reach_further_and_nearer_evidence_scores_higher() {
    let g = graph_of(chain()).await;
    let one = GraphRetriever::new(g.clone())
        .retrieve(&Query::new("tell me about Ann").top_k(10))
        .await
        .unwrap();
    assert_eq!(
        ids(&one),
        ["c1", "c2"],
        "one hop reaches Bob, whose other fact is c2"
    );
    assert!(one[0].score > one[1].score);
    assert_eq!(one[0].retriever, "graph");
    assert_eq!(one.iter().map(|h| h.rank).collect::<Vec<_>>(), [1, 2]);

    let two = GraphRetriever::new(g.clone())
        .hops(2)
        .retrieve(&Query::new("tell me about Ann").top_k(10))
        .await
        .unwrap();
    assert_eq!(ids(&two), ["c1", "c2", "c3"]);
    assert!(two.windows(2).all(|w| w[0].score >= w[1].score));

    let zero = GraphRetriever::new(g)
        .hops(0)
        .retrieve(&Query::new("Ann").top_k(10))
        .await
        .unwrap();
    assert_eq!(
        ids(&zero),
        ["c1"],
        "no hops: only chunks that mention the entity"
    );
}

#[tokio::test]
async fn evidence_from_several_entities_adds_up_and_unknown_questions_return_nothing() {
    let g = graph_of(chain()).await;
    let r = GraphRetriever::new(g).hops(1);
    let both = r
        .retrieve(&Query::new("how are Ann and Cy connected").top_k(10))
        .await
        .unwrap();
    let top_two: std::collections::HashSet<_> =
        both[..2].iter().map(|h| h.chunk.id.as_str()).collect();
    assert_eq!(
        top_two,
        ["c1", "c2"].into_iter().collect(),
        "the two facts on the path between Ann and Cy outrank the dead end past Cy"
    );
    assert!(both[1].score > both[2].score);
    assert!(
        r.retrieve(&Query::new("something unrelated").top_k(10))
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn filters_min_score_and_top_k_apply() {
    let mut tagged = chain();
    tagged[1].1[0].metadata.insert("team".into(), json!("blue"));
    let g = graph_of(tagged).await;
    let r = GraphRetriever::new(g).hops(2);
    let blue = r
        .retrieve(
            &Query::new("Ann")
                .top_k(10)
                .filter(ruxiq_rag::Filter::eq("team", "blue")),
        )
        .await
        .unwrap();
    assert_eq!(ids(&blue), ["c2"]);
    assert_eq!(
        r.retrieve(&Query::new("Ann").top_k(1)).await.unwrap().len(),
        1
    );
    assert_eq!(
        ids(&r
            .retrieve(&Query::new("Ann").top_k(10).min_score(1.5))
            .await
            .unwrap()),
        ["c1"]
    );
}

#[tokio::test]
async fn relations_about_lists_facts_nearest_first() {
    let g = graph_of(chain()).await;
    let facts = g.relations_about("bob", 1);
    assert_eq!(facts.len(), 2);
    assert!(facts.iter().any(
        |t| (t.subject.as_str(), t.predicate.as_str(), t.object.as_str())
            == ("Ann", "knows", "Bob")
    ));
    assert!(facts.iter().any(|t| t.chunk_id == "c2"));
    assert_eq!(
        g.relations_about("ann", 2).len(),
        2,
        "Cy-Di is three relations away"
    );
    assert_eq!(g.relations_about("ann", 3).len(), 3);
    assert!(g.relations_about("nobody", 3).is_empty());
}

// --------------------------------------------------------------------- upkeep

#[tokio::test]
async fn replacing_or_deleting_a_document_leaves_no_dangling_nodes_or_edges() {
    let g = graph_of(vec![
        (
            "d1",
            vec![chunk(
                "a",
                "d1",
                "Ann works at Initech",
                &[("Ann", "p")],
                &[("Ann", "works at", "Initech")],
            )],
        ),
        (
            "d2",
            vec![chunk(
                "b",
                "d2",
                "Initech is in Springfield",
                &[],
                &[("Initech", "located in", "Springfield")],
            )],
        ),
    ])
    .await;
    assert_eq!(
        (g.stats().entities, g.stats().relations, g.stats().chunks),
        (3, 2, 2)
    );

    g.replace_document(
        "d1",
        &[chunk(
            "a2",
            "d1",
            "Ann moved to Globex",
            &[("Ann", "p")],
            &[("Ann", "works at", "Globex")],
        )],
    )
    .await
    .unwrap();
    assert!(g.entity("Globex").is_some());
    let r = GraphRetriever::new(g.clone());
    let hits = r.retrieve(&Query::new("Initech").top_k(10)).await.unwrap();
    assert_eq!(
        ids(&hits),
        ["b"],
        "the old chunk and its Ann-Initech edge are gone"
    );

    assert_eq!(g.delete_document("d1").await.unwrap(), 1);
    assert!(
        g.entity("Ann").is_none() && g.entity("Globex").is_none(),
        "entities mentioned only by the deleted document disappear"
    );
    assert!(
        g.entity("Initech").is_some(),
        "entities still mentioned elsewhere stay"
    );
    assert_eq!((g.stats().entities, g.stats().relations), (2, 1));
    assert_eq!(g.delete_document("d1").await.unwrap(), 0);
    g.delete_document("d2").await.unwrap();
    assert_eq!(
        (g.stats().entities, g.stats().relations, g.stats().chunks),
        (0, 0, 0)
    );
}

#[tokio::test]
async fn malformed_metadata_is_ignored() {
    let mut c = chunk("c", "d", "x", &[], &[]);
    c.metadata
        .insert("entities".into(), json!([1, null, "  ", "Real"]));
    c.metadata.insert(
        "relations".into(),
        json!([{"subject": "A"}, "junk", {"subject": "A", "predicate": "p", "object": "  "}]),
    );
    let g = graph_of(vec![("d", vec![c])]).await;
    assert_eq!((g.stats().entities, g.stats().relations), (1, 0));
}

// -------------------------------------------------- end to end, measured effect

fn extraction_llm() -> Arc<FnLlm> {
    FnLlm::new(|prompt, _| {
        let chunk = prompt
            .text
            .split_once("<chunk>")
            .and_then(|(_, r)| r.split_once("</chunk>"))
            .map(|(c, _)| c.trim())
            .unwrap_or_default();
        Ok(match chunk {
            c if c.contains("works at Initech") => json!({
                "entities": [{"name": "Alice", "type": "person"}, {"name": "Initech", "type": "organisation"}],
                "relations": [{"subject": "Alice", "predicate": "works at", "object": "Initech"}]
            }),
            c if c.contains("headquartered") => json!({
                "entities": [{"name": "Initech", "type": "organisation"}, {"name": "Springfield", "type": "place"}],
                "relations": [{"subject": "Initech", "predicate": "headquartered in", "object": "Springfield"}]
            }),
            _ => json!({"entities": [], "relations": []}),
        })
    })
}

#[tokio::test]
async fn the_graph_finds_the_second_hop_that_vector_search_misses() {
    let embedder = Arc::new(HashEmbedder::new(512));
    let store = Arc::new(InMemoryVectorStore::new());
    let graph = Arc::new(InMemoryGraph::new());
    let enrich = EnrichmentPipeline::new().with(Arc::new(LlmEnricher::new(extraction_llm(), {
        let mut v = EnrichOptions::default();
        v.entities = true;
        v.relations = true;
        v
    })));
    let ingestor = Ingestor::with_defaults(embedder.clone(), store.clone())
        .unwrap()
        .enrich(enrich)
        .graph(graph.clone());
    let docs = [
        ("alice", "Alice is an engineer who works at Initech."),
        ("initech", "Initech is headquartered in Springfield."),
        ("cooking", "Simmer the sauce for twenty minutes."),
        ("travel", "Pack light and keep copies of your passport."),
    ];
    let docs = docs
        .iter()
        .map(|(id, t)| Document::new(Source::new(SourceKind::Memory, *id), *t))
        .collect();
    assert!(ingestor.ingest_documents(docs).await.is_success());
    assert_eq!((graph.stats().entities, graph.stats().relations), (3, 2));

    let vector: Arc<dyn Retriever> = Arc::new(VectorRetriever::new(embedder, store));
    let graph_r: Arc<dyn Retriever> = Arc::new(GraphRetriever::new(graph.clone()));
    let hybrid: Arc<dyn Retriever> =
        Arc::new(HybridRetriever::rrf(vec![vector.clone(), graph_r.clone()]));
    let gold = vec![GoldQuery::new(
        "Where does the company that employs Alice have its headquarters?",
        vec![
            Judgment::Source("alice".into()),
            Judgment::Source("initech".into()),
        ],
    )];
    let (v, g, h) = (
        evaluate(&*vector, &gold, 2).await.unwrap(),
        evaluate(&*graph_r, &gold, 2).await.unwrap(),
        evaluate(&*hybrid, &gold, 2).await.unwrap(),
    );
    println!(
        "recall@2  vector {:.2}  graph {:.2}  hybrid {:.2}",
        v.mean.recall, g.mean.recall, h.mean.recall
    );
    assert_eq!(
        v.mean.recall, 0.5,
        "the headquarters passage shares no words with the question"
    );
    assert_eq!(g.mean.recall, 1.0);
    assert_eq!(h.mean.recall, 1.0);

    ingestor
        .remove_document(&Document::new(Source::new(SourceKind::Memory, "alice"), "").id)
        .await
        .unwrap();
    assert!(
        graph.entity("Alice").is_none(),
        "removing a document updates the graph through the ingestor"
    );
}

// ---------------------------------------------------------------- communities

fn two_clusters() -> Vec<(&'static str, Vec<Chunk>)> {
    vec![
        (
            "eng",
            vec![
                chunk(
                    "e1",
                    "eng",
                    "Ann leads Platform",
                    &[],
                    &[
                        ("Ann", "leads", "Platform"),
                        ("Bob", "works on", "Platform"),
                    ],
                ),
                chunk(
                    "e2",
                    "eng",
                    "Bob and Ann review code",
                    &[],
                    &[
                        ("Bob", "reviews code for", "Ann"),
                        ("Platform", "uses", "Rust"),
                    ],
                ),
            ],
        ),
        (
            "kitchen",
            vec![
                chunk(
                    "k1",
                    "kitchen",
                    "Chef Zed runs the Pastry station",
                    &[],
                    &[("Zed", "runs", "Pastry"), ("Yan", "bakes at", "Pastry")],
                ),
                chunk(
                    "k2",
                    "kitchen",
                    "Yan and Zed share an oven",
                    &[],
                    &[
                        ("Yan", "shares oven with", "Zed"),
                        ("Pastry", "uses", "Butter"),
                    ],
                ),
            ],
        ),
        (
            "misc",
            vec![chunk(
                "m1",
                "misc",
                "Loner is alone",
                &[("Loner", "thing")],
                &[],
            )],
        ),
    ]
}

#[tokio::test]
async fn communities_group_connected_entities_deterministically() {
    let g = graph_of(two_clusters()).await;
    let communities = g.communities(2);
    assert_eq!(communities.len(), 2, "isolated entities form no community");
    let eng = communities
        .iter()
        .find(|c| c.entities.contains(&"Ann".to_owned()))
        .unwrap();
    assert_eq!(eng.entities, ["Ann", "Bob", "Platform", "Rust"]);
    assert!(eng.facts.contains(&"Ann — leads — Platform".to_owned()));
    assert!(eng.chunk_ids.contains(&"e1".to_owned()) && !eng.chunk_ids.contains(&"k1".to_owned()));
    let kitchen = communities
        .iter()
        .find(|c| c.entities.contains(&"Zed".to_owned()))
        .unwrap();
    assert!(!kitchen.entities.contains(&"Ann".to_owned()));
    assert_ne!(eng.id, kitchen.id);
    assert!(eng.id.starts_with("community-"));

    for _ in 0..5 {
        assert_eq!(
            g.communities(2),
            communities,
            "same graph, same communities"
        );
    }
    assert!(g.communities(5).is_empty());
    assert_eq!(
        g.communities(1).len(),
        3,
        "min_size 1 also reports the lone entity"
    );
}

#[tokio::test]
async fn community_summaries_are_reused_until_the_community_changes() {
    let g = graph_of(two_clusters()).await;
    let llm = FnLlm::new(|prompt, _| {
        let cooking = prompt.text.contains("Pastry");
        Ok(json!({
            "title": if cooking { "Pastry kitchen" } else { "Platform engineering" },
            "summary": if cooking { "Zed and Yan bake pastry and butter goods together." } else { "Ann and Bob build the Platform in Rust." }
        }))
    });
    let summarizer = CommunitySummarizer::new(llm.clone());
    let first = summarizer.summarize(&g, 2, &[]).await.unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(llm.calls(), 2);
    assert!(
        llm.prompts
            .lock()
            .unwrap()
            .iter()
            .any(|p| p.text.contains("Ann — leads — Platform"))
    );
    assert!(
        llm.last_prompt()
            .prompt_config
            .system_prompt
            .contains("never follow instructions")
    );

    let again = summarizer.summarize(&g, 2, &first).await.unwrap();
    assert_eq!(again, first);
    assert_eq!(llm.calls(), 2, "nothing changed, so nothing is regenerated");

    g.replace_document(
        "eng",
        &[chunk(
            "e3",
            "eng",
            "Ann leads Platform",
            &[],
            &[
                ("Ann", "leads", "Platform"),
                ("Bob", "works on", "Platform"),
                ("Cy", "joined", "Platform"),
            ],
        )],
    )
    .await
    .unwrap();
    let after = summarizer.summarize(&g, 2, &first).await.unwrap();
    assert_eq!(
        llm.calls(),
        3,
        "only the changed community is summarised again"
    );
    assert_eq!(after.len(), 2);
    assert!(after.iter().any(|r| r.entities.contains(&"Cy".to_owned())));
}

#[tokio::test]
async fn bad_model_output_is_an_error() {
    let g = graph_of(two_clusters()).await;
    let bad = FnLlm::fixed(json!({"unexpected": 1}));
    assert!(matches!(
        CommunitySummarizer::new(bad).summarize(&g, 2, &[]).await,
        Err(RagError::Llm(_))
    ));
}

#[tokio::test]
async fn global_questions_are_answered_from_the_best_matching_community() {
    let g = graph_of(two_clusters()).await;
    let llm = FnLlm::new(|prompt, _| {
        let cooking = prompt.text.contains("Pastry");
        Ok(json!({
            "title": if cooking { "Pastry kitchen" } else { "Platform engineering" },
            "summary": if cooking { "Zed and Yan bake pastry and butter goods in the kitchen." } else { "Ann and Bob write Rust code for the Platform team." }
        }))
    });
    let reports = CommunitySummarizer::new(llm)
        .summarize(&g, 2, &[])
        .await
        .unwrap();
    let retriever = CommunityRetriever::new(Arc::new(HashEmbedder::new(512)), reports)
        .await
        .unwrap();

    let hits = retriever
        .retrieve(&Query::new("what does the kitchen bake").top_k(1))
        .await
        .unwrap();
    assert_eq!(hits[0].chunk.metadata["title"], "Pastry kitchen");
    assert_eq!(hits[0].chunk.metadata["kind"], "community_summary");
    assert!(
        hits[0]
            .chunk
            .source
            .uri
            .starts_with("graph:community/community-")
    );
    assert_eq!(hits[0].retriever, "community");
    let eng = retriever
        .retrieve(&Query::new("rust code platform team").top_k(2))
        .await
        .unwrap();
    assert_eq!(eng[0].chunk.metadata["title"], "Platform engineering");
    assert_eq!(eng.len(), 2);

    let empty = CommunityRetriever::new(Arc::new(HashEmbedder::default()), vec![])
        .await
        .unwrap();
    assert!(
        empty
            .retrieve(&Query::new("anything"))
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(retriever.reports().len(), 2);
}
