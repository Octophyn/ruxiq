use std::sync::Arc;

use ruxiq_rag::chunk::RecursiveChunker;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::{
    Bm25Index, InMemoryVectorStore, Ingestor, KeywordIndex, KnowledgeBase, MmrReranker, Query,
    VectorStore,
};
use ruxiq_testkit::HashEmbedder;

fn doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}

fn corpus() -> Vec<Document> {
    vec![
        doc(
            "borrow",
            "Error E0499 means a value was borrowed mutably twice.",
        ),
        doc(
            "move",
            "Error E0382 means a value was used after being moved.",
        ),
        doc(
            "bread",
            "Banana bread needs ripe bananas, flour and butter.",
        ),
    ]
}

#[tokio::test]
async fn hybrid_kb_indexes_both_ways_and_finds_exact_identifiers() {
    let embedder = Arc::new(HashEmbedder::new(8)); // deliberately weak vectors
    let index = Arc::new(Bm25Index::default());
    let kb = KnowledgeBase::new(embedder, Arc::new(InMemoryVectorStore::new()))
        .unwrap()
        .with_hybrid_search(index.clone());

    let report = kb.ingest_documents(corpus()).await;
    assert!(report.is_success());
    assert_eq!(index.count().await.unwrap(), report.chunks_added);

    let hits = kb.search(&Query::new("E0382").top_k(3)).await.unwrap();
    assert_eq!(hits[0].chunk.source.uri, "move");
    assert_eq!(hits[0].retriever, "hybrid");
    assert!(hits[0].score > hits[1].score);
}

#[tokio::test]
async fn removing_a_document_clears_the_keyword_index_too() {
    let index = Arc::new(Bm25Index::default());
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap()
    .with_hybrid_search(index.clone());
    let d = doc("gone", "unique zebra token");
    let id = d.id.clone();
    kb.ingest_documents(vec![d, doc("stay", "other content")])
        .await;

    assert_eq!(kb.remove_document(&id).await.unwrap(), 1);
    assert_eq!(index.count().await.unwrap(), 1);
    assert!(index.search("zebra", 5, None).await.unwrap().is_empty());
}

#[tokio::test]
async fn a_custom_ingestor_keeps_the_keyword_index_wired() {
    let index = Arc::new(Bm25Index::default());
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let custom = Ingestor::new(
        embedder.clone(),
        store.clone(),
        Arc::new(RecursiveChunker::new(50, 5).unwrap()),
    );
    let kb = KnowledgeBase::new(embedder, store)
        .unwrap()
        .with_hybrid_search(index.clone())
        .with_ingestor(custom);

    kb.ingest_documents(corpus()).await;
    assert_eq!(index.count().await.unwrap(), 3);
}

#[tokio::test]
async fn the_keyword_index_is_rebuilt_after_a_restart_without_re_embedding() {
    let embedder = Arc::new(HashEmbedder::default());
    let store: Arc<dyn VectorStore> = Arc::new(InMemoryVectorStore::new());

    let first = KnowledgeBase::new(embedder.clone(), store.clone())
        .unwrap()
        .with_hybrid_search(Arc::new(Bm25Index::default()));
    first.ingest_documents(corpus()).await;
    let embedded = embedder.texts_embedded();

    // "restart": the vector store persisted, the in-memory BM25 index did not
    let fresh_index = Arc::new(Bm25Index::default());
    let second = KnowledgeBase::new(embedder.clone(), store)
        .unwrap()
        .with_hybrid_search(fresh_index.clone());
    assert_eq!(fresh_index.count().await.unwrap(), 0);
    let report = second.ingest_documents(corpus()).await;

    assert_eq!(report.chunks_added, 0);
    assert_eq!(
        embedder.texts_embedded(),
        embedded,
        "no new embeddings were needed"
    );
    assert_eq!(fresh_index.count().await.unwrap(), 3);
}

#[tokio::test]
async fn reranker_stage_is_applied_and_labelled() {
    let embedder = Arc::new(HashEmbedder::default());
    let kb = KnowledgeBase::new(embedder.clone(), Arc::new(InMemoryVectorStore::new()))
        .unwrap()
        .with_hybrid_search(Arc::new(Bm25Index::default()))
        .with_reranker(Arc::new(MmrReranker::new(embedder, 0.8)));
    kb.ingest_documents(corpus()).await;

    let hits = kb
        .search(&Query::new("value borrowed mutably").top_k(2))
        .await
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert!(hits[0].retriever.ends_with(">mmr"), "{}", hits[0].retriever);
    assert_eq!(hits[0].chunk.source.uri, "borrow");
}

#[cfg(feature = "sqlite")]
mod sqlite {
    use super::*;
    use ruxiq_rag::store::SqliteVectorStore;

    #[tokio::test]
    async fn knowledge_survives_a_process_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kb.db");
        let embedder = Arc::new(HashEmbedder::default());

        {
            let kb = KnowledgeBase::new(
                embedder.clone(),
                Arc::new(SqliteVectorStore::open(&path).unwrap()),
            )
            .unwrap();
            assert!(kb.ingest_documents(corpus()).await.is_success());
        }

        let kb = KnowledgeBase::new(
            embedder.clone(),
            Arc::new(SqliteVectorStore::open(&path).unwrap()),
        )
        .unwrap();
        let hits = kb
            .search(&Query::new("ripe bananas flour").top_k(1))
            .await
            .unwrap();
        assert_eq!(hits[0].chunk.source.uri, "bread");
        let embedded = embedder.texts_embedded(); // includes the query embedding

        let again = kb.ingest_documents(corpus()).await;
        assert_eq!((again.chunks_added, again.chunks_unchanged), (0, 3));
        assert_eq!(embedder.texts_embedded(), embedded);
    }

    #[tokio::test]
    async fn concurrent_ingestion_into_sqlite_loses_nothing() {
        let store = Arc::new(SqliteVectorStore::in_memory().unwrap());
        let ingestor = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
            .unwrap()
            .concurrency(8)
            .batch_size(2);
        let docs = (0..60)
            .map(|i| doc(&format!("d{i}"), &format!("document {i} about subject{i}")))
            .collect();
        let report = ingestor.ingest_documents(docs).await;
        assert!(report.is_success(), "{:?}", report.failures);
        assert_eq!(store.count().await.unwrap(), 60);
    }
}
