#![cfg(feature = "web")]
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{Canned, MockServer, Recorded, html, serve, with_type};
use futures_util::StreamExt;
use ruxiq_rag::loader::{Loader, WebLoader, WebLoaderConfig};
use ruxiq_rag::model::Document;
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase, Query, RagError};
use ruxiq_testkit::HashEmbedder;

fn page(title: &str, body: &str, links: &[&str]) -> String {
    let links: String = links
        .iter()
        .map(|l| format!(r#"<a href="{l}">link</a> "#))
        .collect();
    format!(
        "<html><head><title>{title}</title></head><body><h1>{title}</h1><p>{body}</p>{links}</body></html>"
    )
}

fn site(req: &Recorded) -> Canned {
    let path = req.path.as_str();
    match path {
        "/robots.txt" => with_type(200, "text/plain", "User-agent: *\nDisallow: /private/\n"),
        "/" => html(&page(
            "Home",
            "welcome to the example site about rust ownership",
            &[
                "/a",
                "/b",
                "/private/secret",
                "/binary.png",
                "http://elsewhere.invalid/x",
                "/old",
                "/missing",
                "/boom",
                "/big",
                "/a#section",
            ],
        ))
        .header("ETag", "\"v1\""),
        "/a" => html(&page(
            "Page A",
            "alpha content about borrowing",
            &["/a/child"],
        )),
        "/a/child" => html(&page("Child", "child content", &["/a/child/grand"])),
        "/a/child/grand" => html(&page("Grand", "grandchild content", &[])),
        "/b" => with_type(200, "text/plain", "plain text page about baking bread"),
        "/old" => with_type(301, "text/html", "").header("Location", "/new"),
        "/new" => html(&page("New", "moved content", &[])),
        "/private/secret" => html(&page("Secret", "must never be fetched", &[])),
        "/binary.png" => with_type(200, "image/png", "\u{1}\u{2}"),
        "/boom" => with_type(500, "text/plain", "internal error"),
        "/big" => html(&page("Big", &"x ".repeat(5000), &[])),
        "/evil" => with_type(302, "text/html", "").header("Location", "http://203.0.113.9/steal"),
        "/hidden" => html(&page("Hidden", "only reachable through the sitemap", &[])),
        "/sitemap.xml" => with_type(
            200,
            "application/xml",
            "<urlset><url><loc>SITE/hidden</loc></url></urlset>",
        ),
        _ => with_type(404, "text/plain", "nope"),
    }
}

fn fast() -> WebLoaderConfig {
    let mut c = WebLoaderConfig::default();
    c.min_delay = Duration::ZERO;
    c.allow_private_hosts = true; // the mock server listens on loopback
    c.max_bytes = 4000;
    c
}

async fn crawl(server: &MockServer, config: WebLoaderConfig) -> Vec<ruxiq_rag::Result<Document>> {
    WebLoader::from_url(&server.url())
        .unwrap()
        .config(config)
        .load()
        .collect()
        .await
}

fn paths(server: &MockServer) -> Vec<String> {
    server.recorded().into_iter().map(|r| r.path).collect()
}

fn uris(results: &[ruxiq_rag::Result<Document>]) -> Vec<String> {
    let mut v: Vec<_> = results
        .iter()
        .filter_map(|r| r.as_ref().ok())
        .map(|d| d.source.uri.clone())
        .collect();
    v.sort();
    v
}

#[tokio::test]
async fn follows_links_to_the_depth_limit_and_respects_robots() {
    let server = serve(site).await;
    let results = crawl(&server, fast()).await;
    let base = server.url();

    let got = uris(&results);
    for expected in ["/", "/a", "/b", "/new"] {
        assert!(
            got.contains(&format!("{base}{expected}")),
            "missing {expected} in {got:?}"
        );
    }
    assert!(
        !got.iter().any(|u| u.ends_with("/a/child")),
        "depth 2 is beyond max_depth 1"
    );
    let requested = paths(&server);
    assert!(
        !requested.iter().any(|p| p.starts_with("/private")),
        "robots.txt must be honoured"
    );
    assert_eq!(
        requested.iter().filter(|p| *p == "/robots.txt").count(),
        1,
        "robots.txt is fetched once"
    );
    assert!(!got.iter().any(|u| u.ends_with("binary.png")));
    assert_eq!(
        got.iter().filter(|u| u.ends_with("/a")).count(),
        1,
        "fragment links dedupe"
    );
}

#[tokio::test]
async fn documents_carry_content_and_metadata() {
    let server = serve(site).await;
    let results = crawl(&server, {
        let mut v = fast();
        v.max_depth = 0;
        v
    })
    .await;
    let doc = results[0].as_ref().unwrap();
    assert_eq!(doc.source.uri, format!("{}/", server.url()));
    assert_eq!(doc.mime, "text/markdown");
    assert!(doc.content.starts_with("# Home"), "{}", doc.content);
    assert!(!doc.content.contains("Disallow"));
    assert_eq!(doc.metadata["title"], "Home");
    assert_eq!(doc.metadata["status"], 200);
    assert_eq!(doc.metadata["content_type"], "text/html");
    assert_eq!(doc.metadata["etag"], "\"v1\"");
    let links: Vec<_> = doc.metadata["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_owned())
        .collect();
    assert!(links.contains(&format!("{}/a", server.url())), "{links:?}");
    assert!(
        links.iter().all(|l| !l.contains('#')),
        "fragments are stripped"
    );
    assert_eq!(doc.metadata["depth"], 0);
    assert!(doc.metadata["fetched_at"].as_u64().unwrap() > 1_600_000_000);
    assert_eq!(results.len(), 1, "depth 0 fetches only the seed");
}

#[tokio::test]
async fn redirects_resolve_to_the_final_url() {
    let server = serve(site).await;
    let got = uris(&crawl(&server, fast()).await);
    assert!(got.contains(&format!("{}/new", server.url())));
    assert!(!got.iter().any(|u| u.ends_with("/old")));
}

#[tokio::test]
async fn deeper_crawls_and_page_caps() {
    let server = serve(site).await;
    let deep = uris(
        &crawl(&server, {
            let mut v = fast();
            v.max_depth = 3;
            v
        })
        .await,
    );
    assert!(deep.iter().any(|u| u.ends_with("/a/child/grand")));

    let server = serve(site).await;
    let capped = crawl(&server, {
        let mut v = fast();
        v.max_depth = 3;
        v.max_pages = 2;
        v
    })
    .await;
    let fetched = paths(&server)
        .into_iter()
        .filter(|p| p != "/robots.txt")
        .count();
    assert_eq!(fetched, 2);
    assert!(capped.len() <= 2);
}

#[tokio::test]
async fn path_prefix_confines_the_crawl() {
    let server = serve(site).await;
    let seed = format!("{}/a", server.url());
    let results: Vec<_> = WebLoader::from_url(&seed)
        .unwrap()
        .config({
            let mut v = fast();
            v.max_depth = 3;
            v.path_prefix = Some("/a".into());
            v
        })
        .load()
        .collect()
        .await;
    let got = uris(&results);
    assert_eq!(got.len(), 3, "{got:?}");
    assert!(got.iter().all(|u| u.contains("/a")));
    assert!(!paths(&server).contains(&"/b".to_string()));
}

#[tokio::test]
async fn failures_are_reported_per_page_without_stopping_the_crawl() {
    let server = serve(site).await;
    let results = crawl(&server, fast()).await;
    let errors: Vec<String> = results
        .iter()
        .filter_map(|r| r.as_ref().err())
        .map(|e| e.to_string())
        .collect();
    assert!(
        errors
            .iter()
            .any(|e| e.contains("/boom") && e.contains("500")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("/big") && e.contains("exceeds")),
        "{errors:?}"
    );
    assert!(
        !errors.iter().any(|e| e.contains("/missing")),
        "404s are silently skipped"
    );
    assert!(
        results.iter().filter(|r| r.is_ok()).count() >= 4,
        "good pages still come through"
    );
}

#[tokio::test]
async fn robots_can_be_disabled_explicitly() {
    let server = serve(site).await;
    crawl(&server, {
        let mut v = fast();
        v.respect_robots = false;
        v
    })
    .await;
    let requested = paths(&server);
    assert!(requested.contains(&"/private/secret".to_string()));
    assert!(!requested.contains(&"/robots.txt".to_string()));
}

#[tokio::test]
async fn an_unreliable_robots_txt_blocks_the_site() {
    let server = serve(|r| {
        if r.path == "/robots.txt" {
            with_type(503, "text/plain", "down")
        } else {
            site(r)
        }
    })
    .await;
    let results = crawl(&server, fast()).await;
    assert!(results.iter().all(|r| r.is_err()));
    assert_eq!(paths(&server), ["/robots.txt"], "nothing else is fetched");

    let server = serve(|r| {
        if r.path == "/robots.txt" {
            with_type(404, "text/plain", "none")
        } else {
            site(r)
        }
    })
    .await;
    assert!(
        !uris(&crawl(&server, fast()).await).is_empty(),
        "a missing robots.txt means everything is allowed"
    );
}

#[tokio::test]
async fn crawl_delay_slows_requests_down() {
    let server = serve(|r| {
        if r.path == "/robots.txt" {
            with_type(200, "text/plain", "User-agent: *\nCrawl-delay: 0.3\n")
        } else {
            site(r)
        }
    })
    .await;
    let started = Instant::now();
    crawl(&server, {
        let mut v = fast();
        v.max_depth = 1;
        v.max_pages = 3;
        v
    })
    .await;
    assert!(
        started.elapsed() >= Duration::from_millis(500),
        "3 pages at 0.3s spacing, got {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn internal_addresses_are_refused_by_default() {
    let server = serve(site).await;
    let results = crawl(&server, {
        let mut v = fast();
        v.allow_private_hosts = false;
        v
    })
    .await;
    assert_eq!(results.len(), 1);
    assert!(matches!(results[0], Err(RagError::Config(_))));
    assert!(
        server.recorded().is_empty(),
        "no request may reach a loopback address"
    );
}

#[tokio::test]
async fn names_that_resolve_to_internal_addresses_are_refused_too() {
    // `localhost.localdomain` is in the stock hosts file of most Linux systems but
    // is not a name the URL check recognises: only the address it resolves to
    // gives it away.
    let resolves_to_loopback = tokio::net::lookup_host(("localhost.localdomain", 0))
        .await
        .is_ok_and(|mut a| a.all(|a| a.ip().is_loopback()));
    if !resolves_to_loopback {
        eprintln!("localhost.localdomain does not resolve to loopback here; skipping");
        return;
    }
    let server = serve(site).await;
    let seed = server.url().replace("127.0.0.1", "localhost.localdomain");
    let mut config = fast();
    config.allow_private_hosts = false;
    config.respect_robots = false;
    let results: Vec<_> = WebLoader::from_url(&seed)
        .unwrap()
        .config(config)
        .load()
        .collect()
        .await;
    assert!(results.iter().all(|r| r.is_err()), "{results:?}");
    assert!(
        server.recorded().is_empty(),
        "no request may reach a loopback address through a host name"
    );
}

#[tokio::test]
async fn redirects_off_site_are_not_followed() {
    let server = serve(site).await;
    let seed = format!("{}/evil", server.url());
    let results: Vec<_> = WebLoader::from_url(&seed)
        .unwrap()
        .config({
            let mut v = fast();
            v.respect_robots = false;
            v
        })
        .load()
        .collect()
        .await;
    assert_eq!(results.len(), 1);
    assert!(
        results[0]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("redirect")
    );
}

#[tokio::test]
async fn sitemaps_surface_unlinked_pages() {
    // the sitemap lists absolute urls, so build them from the Host header of the request
    let server = serve(|r| {
        if r.path == "/sitemap.xml" {
            let host = r
                .headers
                .lines()
                .find_map(|l| l.strip_prefix("host: "))
                .unwrap()
                .trim()
                .to_owned();
            return with_type(
                200,
                "application/xml",
                format!("<urlset><url><loc>http://{host}/hidden</loc></url></urlset>"),
            );
        }
        site(r)
    })
    .await;

    let without = uris(
        &crawl(&server, {
            let mut v = fast();
            v.max_depth = 0;
            v
        })
        .await,
    );
    assert!(!without.iter().any(|u| u.ends_with("/hidden")));
    let with = uris(
        &crawl(&server, {
            let mut v = fast();
            v.max_depth = 0;
            v.use_sitemap = true;
            v
        })
        .await,
    );
    assert!(with.iter().any(|u| u.ends_with("/hidden")), "{with:?}");
}

#[tokio::test]
async fn crawled_pages_become_searchable_with_url_citations() {
    let server = serve(site).await;
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    let loader = WebLoader::from_url(&server.url()).unwrap().config(fast());
    let report = kb.ingest(&loader).await;
    assert!(report.documents >= 4);
    assert!(
        report
            .failures
            .iter()
            .all(|f| f.error.contains("/boom") || f.error.contains("/big"))
    );

    let ctx = kb
        .context(&Query::new("baking bread").top_k(2))
        .await
        .unwrap();
    assert_eq!(ctx.citations[0].source_uri, format!("{}/b", server.url()));
    assert!(ctx.text.starts_with(&format!("[1] {}/b", server.url())));
}
