use std::fmt;
use std::time::Duration;

use async_stream::stream;
use futures_util::stream::BoxStream;
use serde_json::Value;
use url::Url;

use super::{Loader, SourceScope};
use crate::error::{RagError, Result};
use crate::model::{Document, Source, SourceKind};

/// How to walk through the pages of a list endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pagination {
    /// One request.
    None,
    /// The response contains the url of the next page at this JSON pointer
    /// (e.g. `/next`). Only same-origin links are followed, so credentials
    /// are never sent to another host.
    NextLink {
        /// JSON pointer to the next page's url.
        pointer: String,
    },
    /// Increment a query parameter until a page has no items.
    Page {
        /// The query parameter.
        param: String,
        /// The first page's number.
        start: u64,
    },
    /// Send the cursor found at `pointer` back as `param` until it is absent or null.
    Cursor {
        /// The query parameter.
        param: String,
        /// JSON pointer to the cursor in each response.
        pointer: String,
    },
}

/// Turns the items of a paginated JSON REST API into documents.
///
/// JSON pointers (RFC 6901, e.g. `/data/items`, `/author/name`) say where the
/// item list, each item's id, its text and extra metadata live. Items without
/// text are skipped; items without an id are reported as errors.
pub struct ApiLoader {
    url: Url,
    headers: Vec<(String, String)>,
    items: String,
    id: String,
    text: Vec<String>,
    metadata: Vec<(String, String)>,
    pagination: Pagination,
    max_pages: usize,
    timeout: Duration,
    max_retries: u32,
}

impl fmt::Debug for ApiLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiLoader")
            .field("url", &self.url.as_str())
            .field(
                "headers",
                &self.headers.iter().map(|(k, _)| k).collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

fn scalar_text(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

impl ApiLoader {
    /// `items` points at the array of records in each response (`""` = the
    /// response itself is the array); `id` is relative to each record.
    pub fn new(url: &str, items: impl Into<String>, id: impl Into<String>) -> Result<Self> {
        let url =
            Url::parse(url).map_err(|e| RagError::Config(format!("invalid url `{url}`: {e}")))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(RagError::Config("api url must be http or https".into()));
        }
        Ok(Self {
            url,
            headers: vec![],
            items: items.into(),
            id: id.into(),
            text: vec![],
            metadata: vec![],
            pagination: Pagination::None,
            max_pages: 100,
            timeout: Duration::from_secs(30),
            max_retries: 2,
        })
    }

    /// Sends this header with every request.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Sends `Authorization: Bearer <token>`. Read the token from the environment or a secret store.
    pub fn bearer(self, token: &str) -> Self {
        self.header("Authorization", format!("Bearer {token}"))
    }

    /// Pointer (relative to a record) of a field to include in the document text. Repeatable.
    pub fn text_field(mut self, pointer: impl Into<String>) -> Self {
        self.text.push(pointer.into());
        self
    }

    /// Copies the value at `pointer` into the document metadata under `key`.
    pub fn metadata_field(mut self, key: impl Into<String>, pointer: impl Into<String>) -> Self {
        self.metadata.push((key.into(), pointer.into()));
        self
    }

    /// How to fetch further pages (default: one request).
    pub fn pagination(mut self, pagination: Pagination) -> Self {
        self.pagination = pagination;
        self
    }

    /// Most pages fetched (default 100). If the API still has a next page after
    /// this many, the load ends with an error rather than quietly stopping, so a
    /// sync never treats the records it did not reach as deleted.
    pub fn max_pages(mut self, n: usize) -> Self {
        self.max_pages = n.max(1);
        self
    }

    fn base_uri(&self) -> String {
        let mut base = self.url.clone();
        base.set_query(None);
        base.set_fragment(None);
        base.to_string()
    }

    async fn get(&self, client: &reqwest::Client, url: Url) -> Result<Value> {
        let mut attempt = 0;
        loop {
            let mut req = client.get(url.clone());
            for (k, v) in &self.headers {
                req = req.header(k, v);
            }
            let failure = match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    return resp
                        .json::<Value>()
                        .await
                        .map_err(|e| RagError::Parse(format!("{url}: response is not JSON: {e}")));
                }
                Ok(resp) => {
                    let status = resp.status();
                    let retry_after = resp
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(Duration::from_secs);
                    if status.as_u16() != 429 && !status.is_server_error() {
                        return Err(RagError::Store(format!("{url}: HTTP {status}")));
                    }
                    (format!("{url}: HTTP {status}"), retry_after)
                }
                Err(e) => (format!("{url}: request failed: {e}"), None),
            };
            if attempt >= self.max_retries {
                return Err(RagError::Store(failure.0));
            }
            tokio::time::sleep(ruxiq_models::reliability::backoff_delay(attempt, failure.1)).await;
            attempt += 1;
        }
    }

    fn next_url(
        &self,
        current: &Url,
        body: &Value,
        page_no: u64,
        items_seen: usize,
    ) -> Option<Url> {
        match &self.pagination {
            Pagination::None => None,
            Pagination::NextLink { pointer } => {
                let next = body.pointer(pointer)?.as_str().filter(|s| !s.is_empty())?;
                let next = current.join(next).ok()?;
                // never forward credentials to another origin
                (next.origin() == self.url.origin()).then_some(next)
            }
            Pagination::Page { param, .. } => {
                if items_seen == 0 {
                    return None;
                }
                Some(with_param(current, param, &(page_no + 1).to_string()))
            }
            Pagination::Cursor { param, pointer } => {
                let cursor = scalar_text(body.pointer(pointer)?).filter(|c| !c.is_empty())?;
                Some(with_param(current, param, &cursor))
            }
        }
    }
}

fn with_param(url: &Url, key: &str, value: &str) -> Url {
    let mut out = url.clone();
    let kept: Vec<(String, String)> = url
        .query_pairs()
        .filter(|(k, _)| k != key)
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    out.query_pairs_mut()
        .clear()
        .extend_pairs(kept)
        .append_pair(key, value);
    out
}

impl Loader for ApiLoader {
    fn scope(&self) -> Option<SourceScope> {
        Some(SourceScope::prefix(
            SourceKind::Api,
            format!("{}#", self.base_uri()),
        ))
    }

    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream! {
            // Redirects are followed only within the configured origin: headers set
            // with `header`/`bearer` (API keys, tokens) must not reach another host.
            let origin = self.url.origin();
            let policy = reqwest::redirect::Policy::custom(move |attempt| {
                if attempt.previous().len() < 5 && attempt.url().origin() == origin {
                    attempt.follow()
                } else {
                    attempt.stop()
                }
            });
            let client = match reqwest::Client::builder().timeout(self.timeout).redirect(policy).build() {
                Ok(c) => c,
                Err(e) => { yield Err(RagError::Config(format!("failed to build http client: {e}"))); return; }
            };
            let mut url = self.url.clone();
            let mut page_no = match &self.pagination { Pagination::Page { start, .. } => *start, _ => 0 };
            if let Pagination::Page { param, start } = &self.pagination {
                url = with_param(&url, param, &start.to_string());
            }

            let mut visited = std::collections::HashSet::new();
            for fetched in 1..=self.max_pages {
                visited.insert(url.to_string());
                let body = match self.get(&client, url.clone()).await {
                    Ok(b) => b,
                    Err(e) => { yield Err(e); return; } // cannot know what is missing: stop
                };
                let items = if self.items.is_empty() { Some(&body) } else { body.pointer(&self.items) };
                let Some(items) = items.and_then(Value::as_array) else {
                    yield Err(RagError::Parse(format!("{url}: no array at `{}`", self.items)));
                    return;
                };

                for (n, item) in items.iter().enumerate() {
                    let Some(id) = item.pointer(&self.id).and_then(scalar_text) else {
                        yield Err(RagError::InvalidInput(format!("{url}: item {n} has no id at `{}`", self.id)));
                        continue;
                    };
                    let text = self.text.iter()
                        .filter_map(|p| item.pointer(p).and_then(scalar_text))
                        .filter(|t| !t.trim().is_empty())
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    if text.trim().is_empty() { continue; }

                    let mut doc = Document::new(Source::new(SourceKind::Api, format!("{}#{id}", self.base_uri())), text)
                        .metadata("id", id.clone())
                        .metadata("endpoint", self.base_uri());
                    for (key, pointer) in &self.metadata {
                        if let Some(v) = item.pointer(pointer).filter(|v| !v.is_null()) {
                            doc.metadata.insert(key.clone(), v.clone());
                        }
                    }
                    yield Ok(doc);
                }

                match self.next_url(&url, &body, page_no, items.len()) {
                    Some(next) if visited.contains(next.as_str()) => {
                        yield Err(RagError::Store(format!("{url}: pagination loops back to {next}; stopping")));
                        return;
                    }
                    Some(next) if fetched == self.max_pages => {
                        yield Err(RagError::Store(format!(
                            "stopped after max_pages ({}) with more pages left (next: {next}); raise `max_pages`",
                            self.max_pages
                        )));
                        return;
                    }
                    Some(next) => { url = next; page_no += 1; }
                    None => return,
                }
            }
        })
    }
}
