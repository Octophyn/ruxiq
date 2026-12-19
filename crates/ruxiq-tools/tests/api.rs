#![cfg(feature = "http")]

use std::sync::{Arc, Mutex};

use reqwest::Method;
use ruxiq_tools::builtin::{
    BrowserTool, GraphQlTool, ParamType, RestTool, SearchTool, SearxngProvider, html_to_text,
};
use ruxiq_tools::{Risk, Tool, ToolContext, ToolError};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

type Reply = (u16, &'static str, String, Vec<(&'static str, String)>);

/// A tiny HTTP server: `handler(request_text) -> reply`. Returns its base URL and the requests it saw.
async fn serve(
    handler: impl Fn(&str) -> Reply + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(vec![]));
    let (log, handler) = (seen.clone(), Arc::new(handler));
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = listener.accept().await else {
                return;
            };
            let (log, handler) = (log.clone(), handler.clone());
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                let text = loop {
                    let k = s.read(&mut buf[n..]).await.unwrap_or(0);
                    if k == 0 {
                        return;
                    }
                    n += k;
                    let t = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Some(i) = t.find("\r\n\r\n") {
                        let len: usize = t[..i]
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse().unwrap())
                            })
                            .unwrap_or(0);
                        if t.len() >= i + 4 + len {
                            break t;
                        }
                    }
                };
                log.lock().unwrap().push(text.clone());
                let (status, ctype, body, extra) = handler(&text);
                let extra: String = extra.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
                let resp = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes()).await;
            });
        }
    });
    (base, seen)
}

fn json_reply(body: serde_json::Value) -> Reply {
    (200, "application/json", body.to_string(), vec![])
}

async fn call(t: &dyn Tool, input: serde_json::Value) -> Result<String, ToolError> {
    t.call(&ToolContext::default(), input)
        .await
        .map(|o| o.to_model_text())
}

#[tokio::test]
async fn rest_tools_encode_parameters_into_their_place() {
    let (base, seen) = serve(|req| {
        if req.starts_with("POST") {
            json_reply(json!({"created": true}))
        } else {
            json_reply(json!({"id": 7, "name": "Ada"}))
        }
    })
    .await;
    let get = RestTool::new(
        "get_user",
        "Fetches a user",
        Method::GET,
        format!("{base}/users/{{id}}"),
    )
    .path_param("id", "User id")
    .query_param("fields", "Fields to return", ParamType::String, false)
    .query_param("limit", "How many", ParamType::Integer, false)
    .bearer_token("tok");
    assert_eq!(get.spec().risk, Risk::Safe);
    assert!(get.spec().read_only && get.spec().idempotent);
    assert_eq!(get.spec().input_schema["required"], json!(["id"]));
    let out = call(
        &get,
        json!({"id": "a b/../c", "fields": "name,age", "limit": 5}),
    )
    .await
    .unwrap();
    assert_eq!(out, r#"{"id":7,"name":"Ada"}"#);
    let req = seen.lock().unwrap()[0].clone();
    assert!(
        req.starts_with("GET /users/a%20b%2F..%2Fc?fields=name%2Cage&limit=5 HTTP/1.1"),
        "{req}"
    );
    assert!(req.to_lowercase().contains("authorization: bearer tok"));
    // `.` and `..` would be read as directory steps and leave /users/
    for id in ["..", ".", ""] {
        let err = call(&get, json!({"id": id})).await.unwrap_err();
        assert!(
            err.to_string().contains("may not be empty"),
            "{id:?}: {err}"
        );
    }
    assert_eq!(seen.lock().unwrap().len(), 1, "nothing was sent");

    let post = RestTool::new(
        "create_user",
        "Creates a user",
        Method::POST,
        format!("{base}/users"),
    )
    .body_field("name", "Name", ParamType::String, true)
    .body_field("admin", "Admin?", ParamType::Boolean, false);
    assert_eq!(post.spec().risk, Risk::Sensitive);
    call(&post, json!({"name": "Grace", "admin": true}))
        .await
        .unwrap();
    let req = seen.lock().unwrap().last().unwrap().clone();
    assert!(req.starts_with("POST /users"), "{req}");
    // key order depends on how serde_json is built across the workspace, so compare the parsed body
    let sent: serde_json::Value =
        serde_json::from_str(req.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(sent, json!({"admin": true, "name": "Grace"}));
    assert_eq!(
        RestTool::new("d", "d", Method::DELETE, &base).spec().risk,
        Risk::Dangerous
    );
}

#[tokio::test]
async fn http_errors_are_classified_so_recovery_can_act() {
    let (base, _) = serve(|req| {
        let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
        match path.as_str() {
            "/auth" => (401, "text/plain", "bad token".into(), vec![]),
            "/slow" => (
                429,
                "text/plain",
                "slow down".into(),
                vec![("Retry-After", "3".into())],
            ),
            "/down" => (503, "text/plain", "maintenance".into(), vec![]),
            _ => (404, "text/plain", "no such thing".into(), vec![]),
        }
    })
    .await;
    let t = |p: &str| RestTool::new("t", "t", Method::GET, format!("{base}{p}"));
    let e = call(&t("/auth"), json!({})).await.unwrap_err();
    assert!(
        matches!(&e, ToolError::Failed { message, retryable: false } if message.contains("401")),
        "{e:?}"
    );
    assert!(
        matches!(call(&t("/slow"), json!({})).await.unwrap_err(), ToolError::RateLimited { retry_after } if retry_after.as_secs() == 3)
    );
    assert!(matches!(
        call(&t("/down"), json!({})).await.unwrap_err(),
        ToolError::Failed {
            retryable: true,
            ..
        }
    ));
    assert!(matches!(
        call(&t("/missing"), json!({})).await.unwrap_err(),
        ToolError::Failed {
            retryable: false,
            ..
        }
    ));
    // redirects are not followed
    let (redir, _) = serve(|_| {
        (
            302,
            "text/plain",
            String::new(),
            vec![("Location", "http://169.254.169.254/".into())],
        )
    })
    .await;
    assert!(
        call(&RestTool::new("r", "r", Method::GET, &redir), json!({}))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn graphql_sends_a_fixed_query_with_declared_variables() {
    let (base, seen) = serve(|req| {
        let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
        if body.contains("\"id\":\"missing\"") {
            json_reply(json!({"data": null, "errors": [{"message": "user not found"}, {"message": "try again"}]}))
        } else {
            json_reply(json!({"data": {"user": {"name": "Ada"}}}))
        }
    })
    .await;
    let t = GraphQlTool::new(
        "user",
        "Finds a user",
        format!("{base}/graphql"),
        "query($id: ID!) { user(id: $id) { name } }",
    )
    .variable("id", "User id", ParamType::String, true)
    .bearer_token("tok");
    assert!(t.spec().read_only);
    assert_eq!(
        call(&t, json!({"id": "1", "injected": "ignored"}))
            .await
            .unwrap(),
        r#"{"user":{"name":"Ada"}}"#
    );
    let body = seen.lock().unwrap()[0]
        .split("\r\n\r\n")
        .nth(1)
        .unwrap()
        .to_string();
    let sent: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(sent["query"], "query($id: ID!) { user(id: $id) { name } }");
    assert_eq!(
        sent["variables"],
        json!({"id": "1"}),
        "undeclared fields are not sent"
    );
    let e = call(&t, json!({"id": "missing"})).await.unwrap_err();
    assert!(e.to_string().contains("user not found; try again"), "{e}");
    let m = GraphQlTool::new("m", "m", &base, "mutation { reset }");
    assert_eq!(m.spec().risk, Risk::Sensitive);
}

#[tokio::test]
async fn web_search_lists_results_and_respects_limits() {
    let (base, seen) = serve(|_| {
        json_reply(json!({"results": [
            {"title": "Rust", "url": "https://rust-lang.org", "content": "A language empowering everyone."},
            {"title": "Cargo", "url": "https://doc.rust-lang.org/cargo", "content": "The package manager."},
            {"title": "Crates", "url": "https://crates.io", "content": "The registry."}
        ]}))
    })
    .await;
    let t = SearchTool::new(SearxngProvider::new(&base)).max_results(2);
    let out = call(&t, json!({"query": "rust lang & more"}))
        .await
        .unwrap();
    assert!(
        out.contains("[1] Rust\nhttps://rust-lang.org")
            && out.contains("[2] Cargo")
            && !out.contains("Crates"),
        "{out}"
    );
    assert!(
        seen.lock().unwrap()[0].contains("q=rust+lang+%26+more&format=json"),
        "{}",
        seen.lock().unwrap()[0]
    );
    assert!(matches!(
        call(&t, json!({"query": "  "})).await,
        Err(ToolError::InvalidInput(_))
    ));
    let (empty, _) = serve(|_| json_reply(json!({"results": []}))).await;
    assert_eq!(
        call(
            &SearchTool::new(SearxngProvider::new(empty)),
            json!({"query": "x"})
        )
        .await
        .unwrap(),
        "No results."
    );
}

#[test]
fn page_text_is_extracted_from_html() {
    let html = "<html><head><style>p{color:red}</style><script>alert('x')</script></head><body><h1>Title &amp; more</h1><p>One</p><p>Two&nbsp;words</p><ul><li>a</li><li>b</li></ul><noscript>enable js</noscript></body></html>";
    let t = html_to_text(html);
    assert_eq!(t, "Title & more\nOne\nTwo words\na\nb");
    assert!(!t.contains("alert") && !t.contains("color"));
}

#[tokio::test]
async fn the_browser_tool_checks_the_url_then_renders_with_the_configured_browser() {
    // a stand-in browser that prints a page
    let dir = std::env::temp_dir().join(format!("ruxiq_fake_browser_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("browser.sh");
    std::fs::write(&exe, "#!/bin/sh\necho \"<html><body><p>rendered $(echo $@ | tr ' ' '\\n' | tail -1)</p><script>x</script></body></html>\"\n").unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let strict = BrowserTool::new(exe.to_string_lossy());
    // private and non-http targets are refused before any browser starts
    assert!(matches!(
        call(&strict, json!({"url": "http://127.0.0.1:9/"})).await,
        Err(ToolError::Denied(_))
    ));
    assert!(matches!(
        call(&strict, json!({"url": "file:///etc/passwd"})).await,
        Err(ToolError::InvalidInput(_))
    ));
    let open = BrowserTool::new(exe.to_string_lossy()).allow_private_addresses();
    assert_eq!(
        call(&open, json!({"url": "http://127.0.0.1:9/page"}))
            .await
            .unwrap(),
        "rendered http://127.0.0.1:9/page"
    );
    assert!(BrowserTool::args("http://x/").contains(&"--dump-dom".to_string()));
    let missing = BrowserTool::new("/no/such/browser").allow_private_addresses();
    assert!(
        call(&missing, json!({"url": "http://127.0.0.1:9/"}))
            .await
            .unwrap_err()
            .to_string()
            .contains("could not start")
    );
    let _ = std::fs::remove_dir_all(&dir);
}
