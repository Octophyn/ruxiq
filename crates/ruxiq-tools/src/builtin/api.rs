//! Tools for talking to web APIs: a declared REST endpoint, a fixed GraphQL operation, web search.
//!
//! The developer fixes the host (and for GraphQL the query); the model supplies only the declared
//! parameters. Values are encoded into their place, never spliced into the URL as text.

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::{Method, Url};
use serde_json::{Map, Value, json};

use super::clip;
use super::egress::Egress;
use crate::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};

/// The JSON type of a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamType {
    /// Text.
    String,
    /// A whole number.
    Integer,
    /// Any number.
    Number,
    /// `true` or `false`.
    Boolean,
}

impl ParamType {
    fn schema(self) -> &'static str {
        match self {
            ParamType::String => "string",
            ParamType::Integer => "integer",
            ParamType::Number => "number",
            ParamType::Boolean => "boolean",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Path,
    Query,
    Body,
}

#[derive(Debug, Clone)]
struct Param {
    name: String,
    description: String,
    ty: ParamType,
    required: bool,
    place: Place,
}

pub(super) fn percent_encode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

pub(super) fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn schema_for(params: &[Param]) -> Value {
    let mut props = Map::new();
    let mut required = vec![];
    for p in params {
        props.insert(
            p.name.clone(),
            json!({"type": p.ty.schema(), "description": p.description}),
        );
        if p.required {
            required.push(p.name.clone());
        }
    }
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(20))
        .user_agent("ruxiq-agent")
        .build()
        .expect("static client configuration")
}

/// Maps an HTTP status to an error the agent's recovery layer can act on.
pub(super) fn status_error(
    status: reqwest::StatusCode,
    retry_after: Option<Duration>,
    body: &str,
) -> ToolError {
    let detail = clip(body, 300).0;
    match status.as_u16() {
        401 | 403 => ToolError::failed(format!("HTTP {status}: unauthorized. {detail}")),
        429 => ToolError::RateLimited {
            retry_after: retry_after.unwrap_or(Duration::from_secs(5)),
        },
        400 | 404 | 405 | 409 | 410 | 422 => ToolError::failed(format!("HTTP {status}. {detail}")),
        s if s >= 500 => ToolError::transient(format!("HTTP {status}. {detail}")),
        _ => ToolError::failed(format!("HTTP {status}. {detail}")),
    }
}

pub(super) async fn read_limited(
    resp: reqwest::Response,
    max: usize,
) -> Result<(String, bool), ToolError> {
    let mut body = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(
            &chunk.map_err(|e| ToolError::transient(format!("read failed: {e}")))?,
        );
        if body.len() > max {
            return Ok((clip(&String::from_utf8_lossy(&body), max).0, true));
        }
    }
    Ok((String::from_utf8_lossy(&body).into_owned(), false))
}

pub(super) fn retry_after(resp: &reqwest::Response) -> Option<Duration> {
    resp.headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_secs)
}

pub(super) fn out_value(body: String, truncated: bool) -> ToolOutput {
    match serde_json::from_str::<Value>(&body) {
        Ok(v) if !truncated => ToolOutput::json(v),
        _ => ToolOutput::text(if truncated {
            format!("{body}\n[truncated]")
        } else {
            body
        }),
    }
}

/// One REST endpoint as a tool: `GET https://api.example.com/users/{id}?fields=..`.
pub struct RestTool {
    spec: ToolSpec,
    client: reqwest::Client,
    method: Method,
    url: String,
    params: Vec<Param>,
    headers: BTreeMap<String, String>,
    max_bytes: usize,
}

impl RestTool {
    /// `url` may contain `{name}` placeholders, filled from path parameters.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        method: Method,
        url: impl Into<String>,
    ) -> Self {
        let mut spec = ToolSpec::new(
            name,
            description,
            json!({"type": "object", "properties": {}}),
        );
        spec.tags = vec!["rest".into(), "api".into(), "http".into()];
        match method {
            Method::GET | Method::HEAD => {
                spec.read_only = true;
                spec.idempotent = true;
                spec.risk = Risk::Safe;
                spec.retry = crate::RetryPolicy::exponential(2, Duration::from_millis(200));
            }
            Method::DELETE => spec.risk = Risk::Dangerous,
            Method::PUT => {
                spec.idempotent = true;
                spec.risk = Risk::Sensitive;
            }
            _ => spec.risk = Risk::Sensitive,
        }
        Self {
            spec,
            client: client(),
            method,
            url: url.into(),
            params: vec![],
            headers: BTreeMap::new(),
            max_bytes: 256 * 1024,
        }
    }

    fn add(
        mut self,
        place: Place,
        name: &str,
        description: &str,
        ty: ParamType,
        required: bool,
    ) -> Self {
        self.params.push(Param {
            name: name.into(),
            description: description.into(),
            ty,
            required,
            place,
        });
        self.spec.input_schema = schema_for(&self.params);
        self
    }

    /// Fills `{name}` in the URL (always required).
    pub fn path_param(self, name: &str, description: &str) -> Self {
        self.add(Place::Path, name, description, ParamType::String, true)
    }

    /// A query-string parameter.
    pub fn query_param(self, name: &str, description: &str, ty: ParamType, required: bool) -> Self {
        self.add(Place::Query, name, description, ty, required)
    }

    /// A field of the JSON request body.
    pub fn body_field(self, name: &str, description: &str, ty: ParamType, required: bool) -> Self {
        self.add(Place::Body, name, description, ty, required)
    }

    /// Sends this header with every request.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Sends `Authorization: Bearer <token>`. Read the token from the environment or a secret store, never from source.
    pub fn bearer_token(self, token: &str) -> Self {
        self.header("Authorization", format!("Bearer {token}"))
    }

    /// Longest response kept (default 256 KiB).
    pub fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n.max(1);
        self
    }

    /// Changes the generated spec (permissions, risk, retries, …).
    pub fn with_spec(mut self, f: impl FnOnce(&mut ToolSpec)) -> Self {
        f(&mut self.spec);
        self
    }

    fn build_url(&self, input: &Value) -> Result<Url, ToolError> {
        let mut url = self.url.clone();
        for p in self.params.iter().filter(|p| p.place == Place::Path) {
            let v = input
                .get(&p.name)
                .ok_or_else(|| ToolError::InvalidInput(format!("`{}` is required", p.name)))?;
            let text = text_of(v);
            // URL parsing treats these (even percent-encoded) as directory steps, which would leave the endpoint
            if text.is_empty() || text == "." || text == ".." {
                return Err(ToolError::InvalidInput(format!(
                    "`{}` may not be empty, `.` or `..`",
                    p.name
                )));
            }
            url = url.replace(&format!("{{{}}}", p.name), &percent_encode(&text));
        }
        let mut url =
            Url::parse(&url).map_err(|e| ToolError::InvalidInput(format!("invalid URL: {e}")))?;
        {
            let mut q = url.query_pairs_mut();
            for p in self.params.iter().filter(|p| p.place == Place::Query) {
                if let Some(v) = input.get(&p.name) {
                    q.append_pair(&p.name, &text_of(v));
                }
            }
        }
        if url.query() == Some("") {
            url.set_query(None);
        }
        Ok(url)
    }
}

#[async_trait]
impl Tool for RestTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let url = self.build_url(&input)?;
        let mut req = self.client.request(self.method.clone(), url);
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let body: Map<String, Value> = self
            .params
            .iter()
            .filter(|p| p.place == Place::Body)
            .filter_map(|p| input.get(&p.name).map(|v| (p.name.clone(), v.clone())))
            .collect();
        if !body.is_empty() {
            req = req
                .header("Content-Type", "application/json")
                .body(Value::Object(body).to_string());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ToolError::transient(format!("request failed: {e}")))?;
        let (status, wait) = (resp.status(), retry_after(&resp));
        let (text, truncated) = read_limited(resp, self.max_bytes).await?;
        if !status.is_success() {
            return Err(status_error(status, wait, &text));
        }
        Ok(out_value(text, truncated))
    }
}

/// A fixed GraphQL operation as a tool. The query text is the developer's; the model supplies variables.
pub struct GraphQlTool {
    spec: ToolSpec,
    client: reqwest::Client,
    endpoint: String,
    query: String,
    params: Vec<Param>,
    headers: BTreeMap<String, String>,
    max_bytes: usize,
}

impl GraphQlTool {
    /// `mutation` operations are marked `Sensitive`; queries are read-only.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        endpoint: impl Into<String>,
        query: impl Into<String>,
    ) -> Self {
        let query = query.into();
        let mut spec = ToolSpec::new(
            name,
            description,
            json!({"type": "object", "properties": {}}),
        );
        spec.tags = vec!["graphql".into(), "api".into()];
        if query.trim_start().starts_with("mutation") {
            spec.risk = Risk::Sensitive;
        } else {
            spec.read_only = true;
            spec.idempotent = true;
            spec.risk = Risk::Safe;
        }
        Self {
            spec,
            client: client(),
            endpoint: endpoint.into(),
            query,
            params: vec![],
            headers: BTreeMap::new(),
            max_bytes: 256 * 1024,
        }
    }

    /// A variable of the operation (`$name`).
    pub fn variable(
        mut self,
        name: &str,
        description: &str,
        ty: ParamType,
        required: bool,
    ) -> Self {
        self.params.push(Param {
            name: name.into(),
            description: description.into(),
            ty,
            required,
            place: Place::Body,
        });
        self.spec.input_schema = schema_for(&self.params);
        self
    }

    /// Sends this header with every request.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// Sends `Authorization: Bearer <token>`. Read the token from the environment or a secret store, never from source.
    pub fn bearer_token(self, token: &str) -> Self {
        self.header("Authorization", format!("Bearer {token}"))
    }
}

#[async_trait]
impl Tool for GraphQlTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let vars: Map<String, Value> = self
            .params
            .iter()
            .filter_map(|p| input.get(&p.name).map(|v| (p.name.clone(), v.clone())))
            .collect();
        let payload = json!({"query": self.query, "variables": vars}).to_string();
        let mut req = self
            .client
            .post(&self.endpoint)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .body(payload);
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ToolError::transient(format!("request failed: {e}")))?;
        let (status, wait) = (resp.status(), retry_after(&resp));
        let (text, truncated) = read_limited(resp, self.max_bytes).await?;
        if !status.is_success() {
            return Err(status_error(status, wait, &text));
        }
        let v: Value = serde_json::from_str(&text).map_err(|e| {
            ToolError::failed(format!(
                "the answer is not JSON{}: {e}",
                if truncated { " (it was cut off)" } else { "" }
            ))
        })?;
        if let Some(errors) = v
            .get("errors")
            .and_then(Value::as_array)
            .filter(|e| !e.is_empty())
        {
            let msgs: Vec<String> = errors
                .iter()
                .filter_map(|e| e["message"].as_str().map(String::from))
                .collect();
            return Err(ToolError::failed(format!(
                "GraphQL errors: {}",
                msgs.join("; ")
            )));
        }
        Ok(ToolOutput::json(
            v.get("data").cloned().unwrap_or(Value::Null),
        ))
    }
}

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// The page title.
    pub title: String,
    /// Its address.
    pub url: String,
    /// An excerpt.
    pub snippet: String,
}

/// A web search backend for the search tool. Returns at most `limit` hits, best first; failures use the
/// [`ToolError`] variants a tool would (`RateLimited`, `Failed` with `retryable`).
#[async_trait]
pub trait SearchProvider: Send + Sync {
    /// Up to `limit` results for `query`.
    async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>, ToolError>;
}

/// A SearXNG instance (self-hostable metasearch; needs no API key). The instance must allow `format=json`.
pub struct SearxngProvider {
    client: reqwest::Client,
    base: String,
}

impl SearxngProvider {
    /// The instance at `base_url`.
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            client: client(),
            base: base_url.into().trim_end_matches('/').to_string(),
        }
    }
}

#[async_trait]
impl SearchProvider for SearxngProvider {
    async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>, ToolError> {
        let mut url = Url::parse(&format!("{}/search", self.base))
            .map_err(|e| ToolError::failed(format!("invalid search URL: {e}")))?;
        url.query_pairs_mut()
            .append_pair("q", query)
            .append_pair("format", "json");
        let resp = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|e| ToolError::transient(format!("search failed: {e}")))?;
        let (status, wait) = (resp.status(), retry_after(&resp));
        let (text, _) = read_limited(resp, 1024 * 1024).await?;
        if !status.is_success() {
            return Err(status_error(status, wait, &text));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| ToolError::failed(format!("the search answer is not JSON: {e}")))?;
        Ok(v["results"]
            .as_array()
            .map(|a| {
                a.iter()
                    .take(limit)
                    .map(|r| SearchHit {
                        title: r["title"].as_str().unwrap_or("").into(),
                        url: r["url"].as_str().unwrap_or("").into(),
                        snippet: r["content"].as_str().unwrap_or("").into(),
                    })
                    .collect()
            })
            .unwrap_or_default())
    }
}

/// Web search as a tool. Results are untrusted text from the open web: pair this tool with an injection
/// guard (`ruxiq-sec`) before the output reaches a model that can act.
pub struct SearchTool {
    spec: ToolSpec,
    provider: Box<dyn SearchProvider>,
    max_results: usize,
}

impl SearchTool {
    /// A `web_search` tool backed by `provider`, returning 5 results by default.
    pub fn new(provider: impl SearchProvider + 'static) -> Self {
        let mut spec = ToolSpec::new(
            "web_search",
            "Searches the web and returns titles, links and snippets.",
            json!({"type": "object", "properties": {"query": {"type": "string", "description": "What to search for."}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["query"], "additionalProperties": false}),
        );
        spec.tags = vec!["search".into(), "web".into()];
        spec.read_only = true;
        spec.idempotent = true;
        spec.retry = crate::RetryPolicy::exponential(2, Duration::from_millis(300));
        Self {
            spec,
            provider: Box::new(provider),
            max_results: 5,
        }
    }

    /// Most results returned (1 to 20, default 5).
    pub fn max_results(mut self, n: usize) -> Self {
        self.max_results = n.clamp(1, 20);
        self
    }
}

#[async_trait]
impl Tool for SearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let q = input["query"]
            .as_str()
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| ToolError::InvalidInput("`query` must be a non-empty string".into()))?;
        let limit = input["limit"].as_u64().map_or(self.max_results, |n| {
            (n as usize).clamp(1, self.max_results)
        });
        let hits = self.provider.search(q, limit).await?;
        if hits.is_empty() {
            return Ok(ToolOutput::text("No results."));
        }
        Ok(ToolOutput::text(
            hits.iter()
                .enumerate()
                .map(|(i, h)| {
                    format!(
                        "[{}] {}\n{}\n{}",
                        i + 1,
                        h.title,
                        h.url,
                        clip(&h.snippet, 300).0
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n"),
        ))
    }
}

/// Renders a page in headless Chromium and returns its text, so pages built by JavaScript can be read.
///
/// The starting URL is checked like [`HttpGetTool`](super::HttpGetTool)'s (public hosts, optional host list), but the
/// browser follows redirects and loads subresources by itself, so this is weaker protection than a plain fetch.
pub struct BrowserTool {
    spec: ToolSpec,
    program: String,
    egress: Egress,
    timeout: Duration,
    max_chars: usize,
}

impl BrowserTool {
    /// `program` is a Chromium/Chrome binary, e.g. `chromium-browser`.
    pub fn new(program: impl Into<String>) -> Self {
        let mut spec = ToolSpec::new(
            "browse_page",
            "Opens a web page in a real browser (running its JavaScript) and returns the visible text.",
            json!({"type": "object", "properties": {"url": {"type": "string", "description": "An http or https URL."}}, "required": ["url"], "additionalProperties": false}),
        );
        spec.tags = vec!["browser".into(), "web".into()];
        spec.read_only = true;
        spec.risk = Risk::Sensitive;
        spec.timeout_ms = Some(60_000);
        Self {
            spec,
            program: program.into(),
            egress: Egress::default(),
            timeout: Duration::from_secs(45),
            max_chars: 20_000,
        }
    }

    /// Only these hosts (exact match) may be opened.
    pub fn allow_hosts(mut self, hosts: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.egress.hosts = Some(hosts.into_iter().map(Into::into).collect());
        self
    }

    /// Permits loopback and private addresses. Only for tests and trusted internal use.
    pub fn allow_private_addresses(mut self) -> Self {
        self.egress.allow_private = true;
        self
    }

    /// Longest a page may take to load (default 45 s).
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self.spec.timeout_ms = Some((t + Duration::from_secs(10)).as_millis() as u64);
        self
    }

    /// The command line that dumps a rendered page.
    pub fn args(url: &str) -> Vec<String> {
        [
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-extensions",
            "--disable-dev-shm-usage",
            "--virtual-time-budget=8000",
            "--dump-dom",
            url,
        ]
        .map(String::from)
        .to_vec()
    }
}

/// Visible text of an HTML document: scripts and styles dropped, tags removed, common entities decoded, whitespace collapsed.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 3);
    let lower = html.to_ascii_lowercase();
    let (mut i, bytes) = (0, html.as_bytes());
    while i < html.len() {
        if bytes[i] == b'<' {
            // skip whole script/style blocks
            let mut skipped = false;
            for tag in ["script", "style", "noscript"] {
                if lower[i..].starts_with(&format!("<{tag}")) {
                    let close = format!("</{tag}>");
                    i = lower[i..]
                        .find(&close)
                        .map_or(html.len(), |p| i + p + close.len());
                    skipped = true;
                    break;
                }
            }
            if skipped {
                continue;
            }
            let end = html[i..].find('>').map_or(html.len(), |p| i + p + 1);
            if lower[i..end].starts_with("<br")
                || lower[i..end].starts_with("</p")
                || lower[i..end].starts_with("</div")
                || lower[i..end].starts_with("</li")
                || lower[i..end].starts_with("</h")
            {
                out.push('\n');
            } else {
                out.push(' ');
            }
            i = end;
        } else {
            let ch = html[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    let decoded = out
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    decoded
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[async_trait]
impl Tool for BrowserTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let raw = input["url"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidInput("`url` must be a string".into()))?;
        let url = self.egress.check(raw).await?;
        let out = tokio::time::timeout(
            self.timeout,
            tokio::process::Command::new(&self.program)
                .args(Self::args(url.as_str()))
                .stdin(std::process::Stdio::null())
                .kill_on_drop(true)
                .output(),
        )
        .await
        .map_err(|_| ToolError::Timeout(self.timeout))?
        .map_err(|e| ToolError::failed(format!("could not start `{}`: {e}", self.program)))?;
        if !out.status.success() {
            return Err(ToolError::failed(format!(
                "the browser failed: {}",
                clip(&String::from_utf8_lossy(&out.stderr), 300).0
            )));
        }
        let (text, cut) = clip(
            &html_to_text(&String::from_utf8_lossy(&out.stdout)),
            self.max_chars,
        );
        Ok(ToolOutput::text(if cut {
            format!("{text}\n[truncated]")
        } else {
            text
        }))
    }
}
