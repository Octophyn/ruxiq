use std::sync::Arc;

use ruxiq_rag::loader::{FileSystemLoader, MemoryLoader, SourceScope};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::{
    Bm25Index, InMemoryVectorStore, Ingestor, KeywordIndex, KnowledgeBase, RagError, VectorStore,
};
use ruxiq_testkit::HashEmbedder;

fn doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}

fn scope(prefix: &str) -> SourceScope {
    SourceScope::prefix(SourceKind::Memory, prefix)
}

fn ingestor() -> (Ingestor, Arc<InMemoryVectorStore>, Arc<Bm25Index>) {
    let store = Arc::new(InMemoryVectorStore::new());
    let index = Arc::new(Bm25Index::default());
    let ing = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .keyword_index(index.clone());
    (ing, store, index)
}

async fn uris(store: &InMemoryVectorStore) -> Vec<String> {
    let mut v: Vec<_> = store
        .documents()
        .await
        .unwrap()
        .into_iter()
        .map(|d| d.source.uri)
        .collect();
    v.sort();
    v
}

#[test]
fn scope_matching_respects_kind_prefix_and_exactness() {
    let s = SourceScope::prefix(SourceKind::File, "/data/docs/");
    assert!(s.contains(&Source::new(SourceKind::File, "/data/docs/a.md")));
    assert!(!s.contains(&Source::new(SourceKind::File, "/data/docs2/a.md")));
    assert!(!s.contains(&Source::new(SourceKind::Url, "/data/docs/a.md")));
    let e = SourceScope::exact(SourceKind::File, "/a/b.txt");
    assert!(e.contains(&Source::new(SourceKind::File, "/a/b.txt")));
    assert!(!e.contains(&Source::new(SourceKind::File, "/a/b.txt.bak")));
}

#[tokio::test]
async fn sync_removes_only_vanished_documents_inside_the_scope() {
    let (ing, store, index) = ingestor();
    // another source sharing the store must never be touched by this sync
    ing.ingest_documents(vec![doc("other/keep", "unrelated knowledge")])
        .await;
    ing.ingest_documents(vec![
        doc("wiki/a", "alpha page"),
        doc("wiki/b", "beta page"),
        doc("wiki/c", "gamma page"),
    ])
    .await;
    assert_eq!(uris(&store).await.len(), 4);

    let loader = MemoryLoader::new(vec![
        doc("wiki/a", "alpha page"),
        doc("wiki/c", "gamma page edited"),
    ])
    .scoped(scope("wiki/"));
    let report = ing.sync(&loader).await.unwrap();

    assert_eq!(report.removed, ["wiki/b"]);
    assert!(report.removals_skipped.is_none());
    assert_eq!(uris(&store).await, ["other/keep", "wiki/a", "wiki/c"]);
    assert!(
        index.search("beta", 5, None).await.unwrap().is_empty(),
        "keyword index follows the store"
    );
    assert_eq!(index.search("gamma", 5, None).await.unwrap().len(), 1);
}

#[tokio::test]
async fn sync_requires_a_scope() {
    let (ing, ..) = ingestor();
    let err = ing
        .sync(&MemoryLoader::new(vec![doc("a", "x")]))
        .await
        .unwrap_err();
    assert!(matches!(err, RagError::Config(_)));
}

#[tokio::test]
async fn failures_block_removals_so_an_outage_cannot_wipe_the_index() {
    let (ing, store, _) = ingestor();
    ing.ingest_documents(vec![doc("wiki/a", "alpha"), doc("wiki/b", "beta")])
        .await;

    // `b` is "missing" only because it failed to load: a loader that errors for one entry
    struct Flaky;
    impl ruxiq_rag::loader::Loader for Flaky {
        fn load(&self) -> futures_util::stream::BoxStream<'_, ruxiq_rag::Result<Document>> {
            Box::pin(futures_util::stream::iter(vec![
                Ok(doc("wiki/a", "alpha")),
                Err(RagError::Parse("b.md: boom".into())),
            ]))
        }
        fn scope(&self) -> Option<SourceScope> {
            Some(scope("wiki/"))
        }
    }
    let report = ing.sync(&Flaky).await.unwrap();
    assert_eq!(report.ingest.failures.len(), 1);
    assert!(report.removed.is_empty());
    assert!(
        report
            .removals_skipped
            .as_deref()
            .unwrap()
            .contains("failed")
    );
    assert_eq!(uris(&store).await, ["wiki/a", "wiki/b"]);
}

#[tokio::test]
async fn an_empty_source_is_refused_unless_explicitly_allowed() {
    let (ing, store, _) = ingestor();
    ing.ingest_documents(vec![doc("wiki/a", "alpha"), doc("wiki/b", "beta")])
        .await;
    let empty = MemoryLoader::new(vec![]).scoped(scope("wiki/"));

    let report = ing.sync(&empty).await.unwrap();
    assert!(
        report
            .removals_skipped
            .as_deref()
            .unwrap()
            .contains("no documents")
    );
    assert_eq!(store.count().await.unwrap(), 2);

    let (ing, store, _) = {
        let (i, s, x) = ingestor();
        (i.allow_empty_sync(true), s, x)
    };
    ing.ingest_documents(vec![doc("wiki/a", "alpha")]).await;
    let report = ing
        .sync(&MemoryLoader::new(vec![]).scoped(scope("wiki/")))
        .await
        .unwrap();
    assert_eq!(report.removed, ["wiki/a"]);
    assert_eq!(store.count().await.unwrap(), 0);
}

#[tokio::test]
async fn syncing_an_unchanged_source_is_a_no_op() {
    let (ing, _, _) = ingestor();
    let loader = MemoryLoader::new(vec![doc("wiki/a", "alpha")]).scoped(scope("wiki/"));
    ing.sync(&loader).await.unwrap();
    let again = ing.sync(&loader).await.unwrap();
    assert!(again.removed.is_empty() && again.removals_skipped.is_none());
    assert_eq!(
        (again.ingest.chunks_added, again.ingest.chunks_unchanged),
        (0, 1)
    );
}

#[tokio::test]
async fn a_deleted_file_disappears_from_the_knowledge_base() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("keep.txt"), "persistent notes about rust").unwrap();
    std::fs::write(dir.path().join("drop.txt"), "temporary notes about baking").unwrap();
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    let loader = FileSystemLoader::new(dir.path());

    let first = kb.sync(&loader).await.unwrap();
    assert!(first.ingest.is_success() && first.removed.is_empty());

    std::fs::remove_file(dir.path().join("drop.txt")).unwrap();
    let second = kb.sync(&loader).await.unwrap();
    assert_eq!(second.removed.len(), 1);
    assert!(second.removed[0].ends_with("drop.txt"));
    let hits = kb
        .search(&ruxiq_rag::Query::new("baking").top_k(5))
        .await
        .unwrap();
    assert!(
        hits.iter()
            .all(|h| !h.chunk.source.uri.ends_with("drop.txt"))
    );
}

#[test]
fn filesystem_scope_does_not_leak_into_sibling_directories() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("docs");
    let b = dir.path().join("docs2");
    std::fs::create_dir(&a).unwrap();
    std::fs::create_dir(&b).unwrap();
    let scope = ruxiq_rag::loader::Loader::scope(&FileSystemLoader::new(&a)).unwrap();
    let in_a = Source::new(
        SourceKind::File,
        a.canonicalize().unwrap().join("x.md").display().to_string(),
    );
    let in_b = Source::new(
        SourceKind::File,
        b.canonicalize().unwrap().join("x.md").display().to_string(),
    );
    assert!(scope.contains(&in_a));
    assert!(!scope.contains(&in_b));

    let file = a.join("one.txt");
    std::fs::write(&file, "x").unwrap();
    let file_scope = ruxiq_rag::loader::Loader::scope(&FileSystemLoader::new(&file)).unwrap();
    assert!(file_scope.exact);
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_store_lists_documents_with_chunk_counts() {
    use ruxiq_rag::store::SqliteVectorStore;
    let store = Arc::new(SqliteVectorStore::in_memory().unwrap());
    let ing = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone()).unwrap();
    let long = "word ".repeat(2000);
    ing.ingest_documents(vec![doc("a", "short"), doc("b", &long)])
        .await;
    let mut docs = store.documents().await.unwrap();
    docs.sort_by(|x, y| x.source.uri.cmp(&y.source.uri));
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].source.uri, "a");
    assert_eq!(docs[0].chunks, 1);
    assert!(docs[1].chunks > 1);

    let report = ing
        .sync(&MemoryLoader::new(vec![doc("a", "short")]).scoped(scope("")))
        .await
        .unwrap();
    assert_eq!(report.removed, ["b"]);
}
