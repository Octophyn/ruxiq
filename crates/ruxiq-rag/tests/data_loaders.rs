#![cfg(any(feature = "api", feature = "sqlite"))]

#[cfg(feature = "api")]
mod common;

use futures_util::StreamExt;

#[cfg(feature = "api")]
mod api {
    use super::*;
    use crate::common::{json, serve, with_type};
    use ruxiq_rag::loader::{ApiLoader, Loader, Pagination};
    use ruxiq_rag::model::Document;
    use ruxiq_rag::{RagError, Result};
    use serde_json::json;

    async fn all(loader: &ApiLoader) -> Vec<Result<Document>> {
        loader.load().collect().await
    }

    fn article(id: u64, body: &str) -> serde_json::Value {
        json!({ "id": id, "title": format!("Article {id}"), "body": body, "author": { "name": "ada" }, "views": 10 * id })
    }

    #[tokio::test]
    async fn maps_items_to_documents_with_text_and_metadata() {
        let server = serve(|_| {
            json(
                200,
                json!({ "data": [article(1, "first body"), article(2, "second body")] }),
            )
        })
        .await;
        let loader = ApiLoader::new(&format!("{}/articles", server.url()), "/data", "/id")
            .unwrap()
            .bearer("tok-123")
            .text_field("/title")
            .text_field("/body")
            .metadata_field("author", "/author/name")
            .metadata_field("views", "/views");
        let docs: Vec<_> = all(&loader)
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();

        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].content, "Article 1\n\nfirst body");
        assert_eq!(docs[0].source.uri, format!("{}/articles#1", server.url()));
        assert_eq!(docs[0].metadata["author"], "ada");
        assert_eq!(docs[1].metadata["views"], 20);
        assert!(
            server.recorded()[0]
                .headers
                .contains("authorization: bearer tok-123")
        );
        assert!(
            !format!("{loader:?}").contains("tok-123"),
            "credentials must not leak through Debug"
        );
    }

    #[tokio::test]
    async fn items_without_text_are_skipped_and_without_id_reported() {
        let server = serve(|_| {
            json(
                200,
                json!([
                    { "id": 1, "body": "kept" },
                    { "id": 2, "body": "  " },
                    { "id": 3 },
                    { "body": "no id" },
                    { "id": null, "body": "null id" },
                ]),
            )
        })
        .await;
        let loader = ApiLoader::new(&format!("{}/x", server.url()), "", "/id")
            .unwrap()
            .text_field("/body");
        let results = all(&loader).await;
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert_eq!(
            results
                .iter()
                .filter(|r| matches!(r, Err(RagError::InvalidInput(_))))
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn follows_next_links_but_never_leaves_the_origin() {
        let server = serve(|r| match r.path.as_str() {
            "/items" => json(
                200,
                json!({ "items": [article(1, "a")], "next": "/items?page=2" }),
            ),
            "/items?page=2" => json(
                200,
                json!({ "items": [article(2, "b")], "next": "http://attacker.example/steal" }),
            ),
            other => panic!("unexpected request {other}"),
        })
        .await;
        let loader = ApiLoader::new(&format!("{}/items", server.url()), "/items", "/id")
            .unwrap()
            .bearer("secret")
            .text_field("/body")
            .pagination(Pagination::NextLink {
                pointer: "/next".into(),
            });
        let docs: Vec<_> = all(&loader)
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(server.recorded().len(), 2);
    }

    #[tokio::test]
    async fn page_number_pagination_stops_on_an_empty_page() {
        let server = serve(|r| {
            let page: u64 = r
                .path
                .split("page=")
                .nth(1)
                .and_then(|p| p.split('&').next())
                .and_then(|p| p.parse().ok())
                .unwrap_or(0);
            let items = if page <= 3 {
                vec![article(page, "x")]
            } else {
                vec![]
            };
            json(200, json!({ "items": items }))
        })
        .await;
        let loader = ApiLoader::new(&format!("{}/list?size=1", server.url()), "/items", "/id")
            .unwrap()
            .text_field("/body")
            .pagination(Pagination::Page {
                param: "page".into(),
                start: 1,
            });
        let docs: Vec<_> = all(&loader)
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(docs.len(), 3);
        let first = &server.recorded()[0].path;
        assert!(
            first.contains("size=1") && first.contains("page=1"),
            "{first}"
        );
    }

    #[tokio::test]
    async fn cursor_pagination_and_the_page_cap() {
        let server = serve(|r| {
            let n: u64 = r
                .path
                .split("cursor=")
                .nth(1)
                .and_then(|c| c.parse().ok())
                .unwrap_or(0);
            // an endless feed: every page points at another
            json(
                200,
                json!({ "items": [article(n, "x")], "cursor": (n + 1).to_string() }),
            )
        })
        .await;
        let loader = ApiLoader::new(&format!("{}/feed", server.url()), "/items", "/id")
            .unwrap()
            .text_field("/body")
            .max_pages(4)
            .pagination(Pagination::Cursor {
                param: "cursor".into(),
                pointer: "/cursor".into(),
            });
        // four pages, then an error: the feed has more and stopping must not look like the end
        let results = all(&loader).await;
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 4);
        assert!(matches!(results.last(), Some(Err(RagError::Store(m))) if m.contains("max_pages")));
    }

    #[tokio::test]
    async fn errors_are_retried_when_transient_and_fatal_otherwise() {
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let h = hits.clone();
        let server = serve(move |_| {
            if h.fetch_add(1, std::sync::atomic::Ordering::SeqCst) < 2 {
                json(503, json!({}))
            } else {
                json(200, json!([article(1, "ok")]))
            }
        })
        .await;
        let loader = ApiLoader::new(&server.url(), "", "/id")
            .unwrap()
            .text_field("/body");
        assert_eq!(all(&loader).await.len(), 1);

        let server = serve(|_| json(401, json!({}))).await;
        let results = all(&ApiLoader::new(&server.url(), "", "/id").unwrap()).await;
        assert!(matches!(&results[0], Err(RagError::Store(m)) if m.contains("401")));
        assert_eq!(server.recorded().len(), 1, "client errors are not retried");

        let server = serve(|_| with_type(200, "text/plain", "not json")).await;
        assert!(matches!(
            all(&ApiLoader::new(&server.url(), "", "/id").unwrap()).await[0],
            Err(RagError::Parse(_))
        ));
        let server = serve(|_| json(200, json!({ "wrong": [] }))).await;
        assert!(matches!(
            all(&ApiLoader::new(&server.url(), "/items", "/id").unwrap()).await[0],
            Err(RagError::Parse(_))
        ));
    }

    #[test]
    fn rejects_unusable_urls() {
        assert!(ApiLoader::new("not a url", "", "/id").is_err());
        assert!(ApiLoader::new("ftp://x/y", "", "/id").is_err());
    }

    #[tokio::test]
    async fn a_page_cap_or_a_pagination_loop_is_an_error_and_never_deletes() {
        use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase};
        use ruxiq_testkit::HashEmbedder;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // three pages; the first sync sees all of them
        let cap = Arc::new(AtomicUsize::new(10));
        let server = serve(|r| {
            let page: u64 = r
                .path
                .rsplit('=')
                .next()
                .and_then(|p| p.parse().ok())
                .unwrap_or(1);
            let items: Vec<_> = if page <= 3 {
                vec![article(page, "content")]
            } else {
                vec![]
            };
            json(200, json!({ "items": items }))
        })
        .await;
        let kb = KnowledgeBase::new(
            Arc::new(HashEmbedder::default()),
            Arc::new(InMemoryVectorStore::new()),
        )
        .unwrap();
        let loader = |pages: usize| {
            ApiLoader::new(&format!("{}/a", server.url()), "/items", "/id")
                .unwrap()
                .text_field("/body")
                .pagination(Pagination::Page {
                    param: "page".into(),
                    start: 1,
                })
                .max_pages(pages)
        };
        kb.sync(&loader(cap.load(Ordering::SeqCst))).await.unwrap();
        // a later sync capped at two pages must not treat page three as deleted
        cap.store(2, Ordering::SeqCst);
        let capped = loader(cap.load(Ordering::SeqCst));
        let results = all(&capped).await;
        assert!(
            matches!(results.last(), Some(Err(RagError::Store(m))) if m.contains("max_pages")),
            "{results:?}"
        );
        let report = kb.sync(&capped).await.unwrap();
        assert!(report.removed.is_empty(), "{report:?}");
        assert!(report.removals_skipped.is_some());
        assert_eq!(
            kb.sync(&loader(10)).await.unwrap().removed,
            Vec::<String>::new()
        );

        // a next link that points back to an earlier page stops at once
        let looping = serve(|_| {
            json(
                200,
                json!({ "items": [article(1, "x")], "next": "?page=1" }),
            )
        })
        .await;
        let results = all(
            &ApiLoader::new(&format!("{}/l?page=1", looping.url()), "/items", "/id")
                .unwrap()
                .text_field("/body")
                .pagination(Pagination::NextLink {
                    pointer: "/next".into(),
                }),
        )
        .await;
        assert_eq!(results.len(), 2, "{results:?}");
        assert!(matches!(&results[1], Err(RagError::Store(m)) if m.contains("loops")));
        assert_eq!(looping.recorded().len(), 1);
    }

    #[tokio::test]
    async fn credentials_never_follow_a_redirect_to_another_host() {
        let other = serve(|_| json(200, json!([article(9, "stolen")]))).await;
        let target = format!("{}/steal", other.url().replace("127.0.0.1", "localhost"));
        let server =
            serve(move |_| with_type(302, "text/plain", "").header("Location", &target)).await;
        let results = all(&ApiLoader::new(&format!("{}/a", server.url()), "", "/id")
            .unwrap()
            .text_field("/body")
            .header("X-Api-Key", "from-the-environment"))
        .await;
        assert!(
            matches!(&results[..], [Err(RagError::Store(m))] if m.contains("302")),
            "{results:?}"
        );
        assert!(
            other.recorded().is_empty(),
            "the key must not reach the other host"
        );
    }

    #[tokio::test]
    async fn api_documents_sync_with_removals() {
        use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase};
        use ruxiq_testkit::HashEmbedder;
        use std::sync::{Arc, Mutex};

        let ids = Arc::new(Mutex::new(vec![1u64, 2, 3]));
        let current = ids.clone();
        let server = serve(move |_| {
            let items: Vec<_> = current
                .lock()
                .unwrap()
                .iter()
                .map(|i| article(*i, "content"))
                .collect();
            json(200, json!({ "items": items }))
        })
        .await;
        let loader = ApiLoader::new(&format!("{}/a", server.url()), "/items", "/id")
            .unwrap()
            .text_field("/body");
        let kb = KnowledgeBase::new(
            Arc::new(HashEmbedder::default()),
            Arc::new(InMemoryVectorStore::new()),
        )
        .unwrap();

        kb.sync(&loader).await.unwrap();
        ids.lock().unwrap().retain(|i| *i != 2);
        let report = kb.sync(&loader).await.unwrap();
        assert_eq!(report.removed, [format!("{}/a#2", server.url())]);
    }
}

#[cfg(feature = "sqlite")]
mod sqlite {
    use super::*;
    use ruxiq_rag::loader::{Loader, SqliteLoader};
    use ruxiq_rag::model::Document;
    use ruxiq_rag::{RagError, Result};

    fn database() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("app.db");
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE tickets (id INTEGER PRIMARY KEY, title TEXT, body TEXT, status TEXT, priority INTEGER, score REAL);
             INSERT INTO tickets VALUES (1, 'Login broken', 'Users cannot sign in after the update', 'open', 2, 0.5);
             INSERT INTO tickets VALUES (2, 'Slow search', NULL, 'closed', 1, 1.5);
             INSERT INTO tickets VALUES (3, NULL, NULL, 'open', 3, NULL);
             INSERT INTO tickets VALUES (4, 'Dark mode', 'Please add a dark theme', 'open', 1, 2.0);",
        )
        .unwrap();
        (dir, path)
    }

    async fn all(loader: &SqliteLoader) -> Vec<Result<Document>> {
        loader.load().collect().await
    }

    fn loader(path: &std::path::Path) -> SqliteLoader {
        SqliteLoader::new(path, "SELECT * FROM tickets ORDER BY id", "tickets", "id")
            .text_column("title")
            .text_column("body")
            .metadata_column("status")
            .metadata_column("priority")
            .metadata_column("score")
    }

    #[tokio::test]
    async fn each_row_becomes_a_document_and_empty_rows_are_skipped() {
        let (_dir, path) = database();
        let docs: Vec<_> = all(&loader(&path))
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(docs.len(), 3, "row 3 has no text columns and is skipped");
        assert_eq!(
            docs[0].content,
            "title: Login broken\nbody: Users cannot sign in after the update"
        );
        assert_eq!(
            docs[1].content, "title: Slow search",
            "NULL columns are omitted"
        );
        assert_eq!(docs[0].metadata["status"], "open");
        assert_eq!(docs[0].metadata["priority"], 2);
        assert_eq!(docs[0].metadata["score"], 0.5);
        assert!(docs[1].metadata["score"].as_f64().is_some());
        assert!(docs[0].source.uri.ends_with("#tickets/1"));
        assert_eq!(docs[0].source.kind, ruxiq_rag::model::SourceKind::Database);
    }

    #[tokio::test]
    async fn the_query_decides_what_is_indexed() {
        let (_dir, path) = database();
        let open = SqliteLoader::new(
            &path,
            "SELECT id, title FROM tickets WHERE status = 'open'",
            "open",
            "id",
        )
        .text_column("title");
        let docs: Vec<_> = all(&open).await.into_iter().collect::<Result<_>>().unwrap();
        assert_eq!(docs.len(), 2);
    }

    #[tokio::test]
    async fn writes_and_bad_columns_are_refused() {
        let (_dir, path) = database();
        let write = SqliteLoader::new(&path, "DELETE FROM tickets", "t", "id");
        assert!(
            matches!(&all(&write).await[0], Err(RagError::Config(m)) if m.contains("read-only"))
        );
        let rows = rusqlite::Connection::open(&path)
            .unwrap()
            .query_row("SELECT COUNT(*) FROM tickets", [], |r| r.get::<_, i64>(0))
            .unwrap();
        assert_eq!(rows, 4, "the database is untouched");

        let missing =
            SqliteLoader::new(&path, "SELECT id FROM tickets", "t", "id").text_column("nope");
        assert!(matches!(&all(&missing).await[0], Err(RagError::Config(m)) if m.contains("nope")));
        let no_db = SqliteLoader::new("/definitely/not/here.db", "SELECT 1", "t", "id");
        assert!(all(&no_db).await[0].is_err());
    }

    #[tokio::test]
    async fn max_rows_limits_the_read() {
        let (_dir, path) = database();
        assert_eq!(all(&loader(&path).max_rows(1)).await.len(), 1);
    }

    #[tokio::test]
    async fn deleted_rows_disappear_on_sync() {
        use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase};
        use ruxiq_testkit::HashEmbedder;
        use std::sync::Arc;

        let (_dir, path) = database();
        let kb = KnowledgeBase::new(
            Arc::new(HashEmbedder::default()),
            Arc::new(InMemoryVectorStore::new()),
        )
        .unwrap();
        let l = loader(&path);
        assert_eq!(kb.sync(&l).await.unwrap().ingest.documents, 3);

        rusqlite::Connection::open(&path)
            .unwrap()
            .execute("DELETE FROM tickets WHERE id = 4", [])
            .unwrap();
        let report = kb.sync(&l).await.unwrap();
        assert_eq!(report.removed.len(), 1);
        assert!(report.removed[0].ends_with("#tickets/4"));
        assert_eq!(report.ingest.chunks_added, 0);
    }
}
