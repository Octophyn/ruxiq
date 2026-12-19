#![cfg(feature = "rag")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_cache::{CachedRetriever, MemoryCache};
use ruxiq_rag::model::{Document, Hit, Source, SourceKind};
use ruxiq_rag::{AccessContext, InMemoryVectorStore, KnowledgeBase, Query, Result, Retriever};
use ruxiq_testkit::HashEmbedder;

struct Counting {
    inner: Arc<dyn Retriever>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Retriever for Counting {
    fn name(&self) -> &str {
        "counting"
    }
    async fn retrieve(&self, q: &Query) -> Result<Vec<Hit>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.retrieve(q).await
    }
}

async fn setup() -> (CachedRetriever, Arc<AtomicUsize>) {
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    kb.ingest_documents(vec![Document::new(
        Source::new(SourceKind::Memory, "d"),
        "refunds are allowed within thirty days",
    )])
    .await;
    let calls = Arc::new(AtomicUsize::new(0));
    let inner = Arc::new(Counting {
        inner: kb.retriever(),
        calls: calls.clone(),
    });
    (
        CachedRetriever::new(
            inner,
            Arc::new(MemoryCache::new(100)),
            Duration::from_secs(60),
        ),
        calls,
    )
}

#[tokio::test]
async fn repeated_retrievals_hit_the_cache_and_invalidation_clears_it() {
    let (r, calls) = setup().await;
    let q = Query::new("refund policy").top_k(3);
    let first = r.retrieve(&q).await.unwrap();
    let again = r.retrieve(&q).await.unwrap();
    assert_eq!(first, again);
    assert!(!first.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    r.retrieve(&Query::new("refund policy").top_k(5))
        .await
        .unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "a different top_k is a different query"
    );
    assert_eq!(r.invalidate().await, 2);
    r.retrieve(&q).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn results_are_not_shared_across_callers() {
    let (r, calls) = setup().await;
    let mut q1 = Query::new("refund policy");
    q1.access = Some(AccessContext::new("acme"));
    let mut q2 = Query::new("refund policy");
    q2.access = Some(AccessContext::new("globex"));
    r.retrieve(&q1).await.unwrap();
    r.retrieve(&q2).await.unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "a different tenant must not reuse the cached result"
    );
}
