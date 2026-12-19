use std::sync::Arc;

use ruxiq_rag::chunk::{ParentChildChunker, SentenceWindowChunker};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::tokenizer::WhitespaceTokenizer;
use ruxiq_rag::{
    ChunkStore, InMemoryVectorStore, Ingestor, MemoryChunkStore, ParentRetriever, Query, RagError,
    Retriever, VectorRetriever, VectorStore,
};
use ruxiq_testkit::HashEmbedder;

fn doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}

struct Setup {
    ingestor: Ingestor,
    vectors: Arc<InMemoryVectorStore>,
    parents: Arc<MemoryChunkStore>,
    retriever: ParentRetriever,
}

fn setup(chunker: Arc<dyn ruxiq_rag::chunk::Chunker>) -> Setup {
    let embedder = Arc::new(HashEmbedder::new(512));
    let vectors = Arc::new(InMemoryVectorStore::new());
    let parents = Arc::new(MemoryChunkStore::new());
    let ingestor =
        Ingestor::new(embedder.clone(), vectors.clone(), chunker).parent_store(parents.clone());
    let inner = Arc::new(VectorRetriever::new(embedder, vectors.clone()));
    Setup {
        retriever: ParentRetriever::new(inner, parents.clone()),
        ingestor,
        vectors,
        parents,
    }
}

fn handbook() -> Document {
    doc(
        "handbook",
        "Vacation policy. Employees accrue twenty days of paid vacation each year. Unused vacation days expire in March. \
         Requests must be approved by a manager.\n\n\
         Expense policy. Receipts are required for every purchase above fifty dollars. Reimbursement takes two weeks. \
         Travel must be booked through the portal.",
    )
}

fn parent_child() -> Arc<ParentChildChunker> {
    Arc::new(
        ParentChildChunker::new(40, 12, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer)),
    )
}

#[tokio::test]
async fn small_chunks_are_searched_and_whole_sections_are_returned() {
    let s = setup(parent_child());
    assert!(
        s.ingestor
            .ingest_documents(vec![handbook()])
            .await
            .is_success()
    );
    assert!(s.parents.count().await.unwrap() >= 2);

    let hits = s
        .retriever
        .retrieve(&Query::new("reimbursement takes how long").top_k(1))
        .await
        .unwrap();
    let parent = &hits[0].chunk;
    assert!(parent.text.contains("Reimbursement takes two weeks"));
    assert!(
        parent.text.contains("Travel must be booked"),
        "the whole section comes back, not just the matching sentence"
    );
    assert!(
        parent.text.len()
            > hits[0].chunk.metadata["matched_text"]
                .as_str()
                .unwrap()
                .len()
    );
    assert_eq!(parent.metadata["level"], "parent");
    assert!(
        !parent.text.contains("vacation"),
        "the other section is not included"
    );
    assert_eq!(hits[0].retriever, "parent");
}

#[tokio::test]
async fn several_children_of_one_parent_collapse_into_one_hit() {
    let s = setup(parent_child());
    s.ingestor.ingest_documents(vec![handbook()]).await;
    let hits = s
        .retriever
        .retrieve(&Query::new("vacation days approved manager expire").top_k(5))
        .await
        .unwrap();
    let ids: std::collections::HashSet<_> = hits.iter().map(|h| &h.chunk.id).collect();
    assert_eq!(ids.len(), hits.len(), "no parent appears twice");
    assert_eq!(
        hits.iter().map(|h| h.rank).collect::<Vec<_>>(),
        (1..=hits.len()).collect::<Vec<_>>()
    );
    assert!(hits[0].chunk.text.contains("Vacation policy"));
    assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
}

#[tokio::test]
async fn sentence_windows_give_context_around_the_matching_sentence() {
    let s = setup(Arc::new(SentenceWindowChunker::new(1)));
    s.ingestor
        .ingest_documents(vec![doc(
            "story",
            "The server started at noon. Then the disk filled up completely. Alerts fired within minutes. The team added storage afterwards. Everything recovered by evening.",
        )])
        .await;
    let hits = s
        .retriever
        .retrieve(&Query::new("disk filled up").top_k(1))
        .await
        .unwrap();
    assert_eq!(
        hits[0].chunk.metadata["matched_text"],
        "Then the disk filled up completely."
    );
    assert_eq!(
        hits[0].chunk.text,
        "The server started at noon. Then the disk filled up completely. Alerts fired within minutes."
    );
}

#[tokio::test]
async fn updating_a_document_replaces_its_parents_and_removal_clears_them() {
    let s = setup(parent_child());
    let original = handbook();
    s.ingestor.ingest_documents(vec![original.clone()]).await;
    let before = s.parents.count().await.unwrap();

    let edited = doc(
        "handbook",
        "Completely new text about onboarding. New hires meet the team on day one and receive equipment.",
    );
    s.ingestor.ingest_document(&edited).await.unwrap();
    let hits = s
        .retriever
        .retrieve(&Query::new("reimbursement").top_k(5))
        .await
        .unwrap();
    assert!(
        hits.iter().all(|h| !h.chunk.text.contains("Reimbursement")),
        "old parents are gone"
    );
    assert!(s.parents.count().await.unwrap() < before);

    s.ingestor.remove_document(&edited.id).await.unwrap();
    assert_eq!(
        (
            s.parents.count().await.unwrap(),
            s.vectors.count().await.unwrap()
        ),
        (0, 0)
    );
}

#[tokio::test]
async fn a_hierarchical_chunker_without_a_parent_store_is_rejected_clearly() {
    let ingestor = Ingestor::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
        parent_child(),
    );
    let report = ingestor.ingest_documents(vec![handbook()]).await;
    assert_eq!(report.failures.len(), 1);
    assert!(report.failures[0].error.contains("parent_store"));
    assert!(matches!(
        ingestor.ingest_document(&handbook()).await,
        Err(RagError::Config(_))
    ));
}

#[tokio::test]
async fn children_whose_parent_is_missing_are_returned_as_they_are() {
    let s = setup(parent_child());
    s.ingestor.ingest_documents(vec![handbook()]).await;
    let id = handbook().id;
    s.parents.delete_document(&id).await.unwrap();
    let hits = s
        .retriever
        .retrieve(&Query::new("reimbursement").top_k(1))
        .await
        .unwrap();
    assert!(hits[0].chunk.text.contains("Reimbursement"));
    assert_eq!(hits[0].chunk.metadata["level"], "child");
}

#[tokio::test]
async fn flat_chunkers_pass_straight_through() {
    let embedder = Arc::new(HashEmbedder::default());
    let vectors = Arc::new(InMemoryVectorStore::new());
    Ingestor::with_defaults(embedder.clone(), vectors.clone())
        .unwrap()
        .ingest_documents(vec![doc("plain", "ordinary flat chunking")])
        .await;
    let r = ParentRetriever::new(
        Arc::new(VectorRetriever::new(embedder, vectors)),
        Arc::new(MemoryChunkStore::new()),
    );
    let hits = r
        .retrieve(&Query::new("flat chunking").top_k(1))
        .await
        .unwrap();
    assert_eq!(hits[0].chunk.text, "ordinary flat chunking");
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn the_sqlite_chunk_store_persists_parents() {
    use ruxiq_rag::chunkstore::SqliteChunkStore;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parents.db");
    let embedder = Arc::new(HashEmbedder::new(512));
    let vectors = Arc::new(InMemoryVectorStore::new());
    {
        let store = Arc::new(SqliteChunkStore::open(&path).unwrap());
        Ingestor::new(embedder.clone(), vectors.clone(), parent_child())
            .parent_store(store)
            .ingest_documents(vec![handbook()])
            .await;
    }
    let reopened = Arc::new(SqliteChunkStore::open(&path).unwrap());
    assert!(reopened.count().await.unwrap() >= 2);
    let r = ParentRetriever::new(
        Arc::new(VectorRetriever::new(embedder, vectors)),
        reopened.clone(),
    );
    let hits = r
        .retrieve(&Query::new("receipts required purchase").top_k(1))
        .await
        .unwrap();
    assert!(hits[0].chunk.text.contains("Travel must be booked"));
    assert_eq!(reopened.delete_document(&handbook().id).await.unwrap(), 2);
}
