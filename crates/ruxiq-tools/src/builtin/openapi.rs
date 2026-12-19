//! Tools generated from an OpenAPI 3.0 or 3.1 document: one tool per operation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Method, Url};
use serde_json::{Map, Value, json};

use super::api::{out_value, percent_encode, read_limited, retry_after, status_error, text_of};
use super::egress::Egress;
use crate::credential::{Credential, CredentialProvider};
use crate::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};

/// How deep `$ref`s are followed before a schema is cut off (recursive schemas would otherwise never end).
const MAX_REF_DEPTH: usize = 12;
/// Longest description handed to the model.
const MAX_DESCRIPTION: usize = 1024;

fn invalid(m: impl Into<String>) -> ToolError {
    ToolError::InvalidInput(m.into())
}

/// Turns an OpenAPI document into tools, one per operation.
///
/// ```ignore
/// let tools = OpenApiToolset::from_file("petstore.yaml")?
///     .only(["listPets", "showPetById"])
///     .credentials(Arc::new(EnvCredentials::new().token("api_key", "PETSTORE_KEY")))
///     .tools()?;
/// ```
///
/// * The model fills the operation's parameters and JSON body; the server, path template and credentials are fixed by
///   the document and your code. Path values are percent-encoded into their segment, never spliced in as text.
/// * Each tool's risk follows its method: `GET`/`HEAD`/`OPTIONS` are safe and read-only, `DELETE` is dangerous,
///   anything else sensitive (so approval policies apply as for other tools).
/// * Credentials come from a [`CredentialProvider`] by security-scheme name: API keys (header, query or cookie), HTTP
///   bearer and basic, and OAuth2/OpenID Connect access tokens (sent as bearer tokens). `Authorization`, `Cookie` and
///   `Content-Type` header parameters in the document are ignored, as the OpenAPI specification says.
/// * Requests go only to public addresses, checked when connecting (so DNS rebinding cannot redirect them), over
///   HTTPS. [`allow_private_addresses`](Self::allow_private_addresses) permits internal services, and with it plain
///   HTTP. Redirects are not followed; responses are cut at 256 KiB by default.
/// * Only local `$ref`s (`#/…`) are followed.
pub struct OpenApiToolset {
    doc: Value,
    base: Option<String>,
    only: Option<BTreeSet<String>>,
    exclude: BTreeSet<String>,
    credentials: Option<Arc<dyn CredentialProvider>>,
    egress: Egress,
    timeout: Duration,
    max_bytes: usize,
    prefix: String,
}

impl OpenApiToolset {
    /// Parses a document in JSON or YAML.
    pub fn parse(text: &str) -> Result<Self, ToolError> {
        let doc: Value = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(_) => serde_yaml_ng::from_str(text)
                .map_err(|e| invalid(format!("not a JSON or YAML OpenAPI document: {e}")))?,
        };
        let version = doc.get("openapi").and_then(Value::as_str).unwrap_or("");
        if !version.starts_with("3.") {
            return Err(invalid(format!(
                "only OpenAPI 3.0 and 3.1 documents are supported (found `openapi: {version}`)"
            )));
        }
        Ok(Self {
            doc,
            base: None,
            only: None,
            exclude: BTreeSet::new(),
            credentials: None,
            egress: Egress::default(),
            timeout: Duration::from_secs(30),
            max_bytes: 256 * 1024,
            prefix: String::new(),
        })
    }

    /// Reads an OpenAPI document (JSON or YAML) from a file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ToolError> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p)
            .map_err(|e| invalid(format!("cannot read {}: {e}", p.display())))?;
        Self::parse(&text)
    }

    /// Downloads the document (HTTPS only, public addresses only, at most 8 MiB). A relative server URL in it is
    /// taken relative to `url`.
    pub async fn from_url(url: &str) -> Result<Self, ToolError> {
        let parsed = Url::parse(url).map_err(|e| invalid(format!("invalid URL: {e}")))?;
        if parsed.scheme() != "https" {
            return Err(invalid("OpenAPI documents are fetched over https only"));
        }
        let egress = Egress::default();
        egress.check(url).await?;
        let resp = egress
            .client(Duration::from_secs(30))
            .get(parsed.clone())
            .send()
            .await
            .map_err(|e| ToolError::transient(format!("could not fetch {url}: {e}")))?;
        if !resp.status().is_success() {
            return Err(ToolError::failed(format!(
                "fetching {url}: HTTP {}",
                resp.status()
            )));
        }
        let (text, truncated) = read_limited(resp, 8 * 1024 * 1024).await?;
        if truncated {
            return Err(invalid(format!("{url} is larger than 8 MiB")));
        }
        let mut set = Self::parse(&text)?;
        if let Some(server) = set.server_url()
            && Url::parse(&server).is_err()
        {
            set.base = parsed.join(&server).ok().map(|u| u.to_string());
        }
        Ok(set)
    }

    /// Calls this server instead of the document's first `servers` entry.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base = Some(url.into());
        self
    }

    /// Makes tools only for these operation ids. [`tools`](Self::tools) fails if one does not exist.
    pub fn only<I, S>(mut self, operation_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.only = Some(operation_ids.into_iter().map(Into::into).collect());
        self
    }

    /// Leaves out these operation ids.
    pub fn exclude<I, S>(mut self, operation_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exclude
            .extend(operation_ids.into_iter().map(Into::into));
        self
    }

    /// Where the API's credentials come from, by security-scheme name.
    pub fn credentials(mut self, provider: Arc<dyn CredentialProvider>) -> Self {
        self.credentials = Some(provider);
        self
    }

    /// Permits loopback and private addresses, and plain HTTP: for internal services and tests.
    pub fn allow_private_addresses(mut self) -> Self {
        self.egress.allow_private = true;
        self
    }

    /// Longest a request may take (default 30 s).
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self
    }

    /// Longest response kept (default 256 KiB).
    pub fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n.max(1);
        self
    }

    /// Puts `prefix` before every tool name, to keep several APIs' tools apart.
    pub fn name_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    fn server_url(&self) -> Option<String> {
        let server = self.doc.get("servers")?.as_array()?.first()?;
        let mut url = server.get("url")?.as_str()?.to_string();
        if let Some(vars) = server.get("variables").and_then(Value::as_object) {
            for (k, v) in vars {
                if let Some(d) = v.get("default").and_then(Value::as_str) {
                    url = url.replace(&format!("{{{k}}}"), d);
                }
            }
        }
        Some(url)
    }

    /// One tool per selected operation.
    pub fn tools(&self) -> Result<Vec<Arc<dyn Tool>>, ToolError> {
        let base = self
            .base
            .clone()
            .or_else(|| self.server_url())
            .ok_or_else(|| invalid("the document names no server; set one with `base_url`"))?;
        let base = Url::parse(&base)
            .map_err(|e| invalid(format!("server URL `{base}`: {e}; set one with `base_url`")))?;
        match base.scheme() {
            "https" => {}
            "http" if self.egress.allow_private => {}
            _ => {
                return Err(invalid(format!(
                    "server `{base}` must use https (plain http only with `allow_private_addresses`)"
                )));
            }
        }
        let client = self.egress.client(self.timeout);
        let schemes = self
            .doc
            .pointer("/components/securitySchemes")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let schemes: BTreeMap<String, Value> = schemes
            .into_iter()
            .map(|(k, v)| (k, resolve(&self.doc, &v, 0)))
            .collect();
        let global_security = self.doc.get("security").cloned();

        let mut out: Vec<Arc<dyn Tool>> = vec![];
        let mut seen_ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        let paths = self
            .doc
            .get("paths")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (path, item) in &paths {
            let item = resolve(&self.doc, item, 0);
            let shared = item
                .get("parameters")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for method in [
                "get", "put", "post", "delete", "options", "head", "patch", "trace",
            ] {
                let Some(op) = item.get(method) else { continue };
                let id = op
                    .get("operationId")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or_else(|| format!("{method}{}", path.replace(['/', '{', '}'], "_")));
                seen_ids.insert(id.clone());
                if self.only.as_ref().is_some_and(|o| !o.contains(&id))
                    || self.exclude.contains(&id)
                {
                    continue;
                }
                let name = tool_name(&self.prefix, &id);
                if !names.insert(name.clone()) {
                    return Err(invalid(format!(
                        "two operations map to the tool name `{name}`"
                    )));
                }
                let security = op
                    .get("security")
                    .cloned()
                    .or_else(|| global_security.clone());
                let tool = self.operation(OpInput {
                    name,
                    method,
                    path,
                    op,
                    shared: &shared,
                    security,
                    schemes: &schemes,
                    base: &base,
                    client: client.clone(),
                })?;
                out.push(Arc::new(tool));
            }
        }
        if let Some(only) = &self.only {
            let missing: Vec<_> = only.difference(&seen_ids).cloned().collect();
            if !missing.is_empty() {
                return Err(invalid(format!(
                    "no such operation: {}",
                    missing.join(", ")
                )));
            }
        }
        Ok(out)
    }

    fn operation(&self, i: OpInput<'_>) -> Result<OperationTool, ToolError> {
        let mut params: Vec<Param> = vec![];
        let mut props = Map::new();
        let mut required = vec![];
        // operation parameters override path-level ones with the same name and location
        let mut all: Vec<Value> = i.shared.iter().map(|p| resolve(&self.doc, p, 0)).collect();
        for p in
            i.op.get("parameters")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        {
            let p = resolve(&self.doc, p, 0);
            all.retain(|q| !(q.get("name") == p.get("name") && q.get("in") == p.get("in")));
            all.push(p);
        }
        for p in all {
            let (Some(name), Some(place)) = (
                p.get("name").and_then(Value::as_str),
                p.get("in").and_then(Value::as_str),
            ) else {
                continue;
            };
            let place = match place {
                "path" => Place::Path,
                "query" => Place::Query,
                "header"
                    if !matches!(
                        name.to_ascii_lowercase().as_str(),
                        "authorization" | "cookie" | "content-type" | "accept"
                    ) =>
                {
                    Place::Header
                }
                _ => continue,
            };
            let mut key = name.to_string();
            if props.contains_key(&key) {
                key = format!("{name}_{}", place.as_str());
            }
            let mut schema = p
                .get("schema")
                .map(|s| clean_schema(&resolve(&self.doc, s, 0)))
                .unwrap_or_else(|| json!({}));
            if let (Some(d), Some(obj)) = (
                p.get("description").and_then(Value::as_str),
                schema.as_object_mut(),
            ) {
                obj.entry("description").or_insert_with(|| json!(clip(d)));
            }
            props.insert(key.clone(), schema);
            if place == Place::Path || p.get("required").and_then(Value::as_bool).unwrap_or(false) {
                required.push(key.clone());
            }
            params.push(Param {
                key,
                name: name.to_string(),
                place,
            });
        }
        let mut body_key = None;
        if let Some(rb) = i.op.get("requestBody").map(|b| resolve(&self.doc, b, 0)) {
            let content = rb.get("content").and_then(Value::as_object);
            let json_schema = content.and_then(|c| {
                c.iter()
                    .find(|(t, _)| t.starts_with("application/json") || t.ends_with("+json"))
                    .map(|(_, m)| {
                        m.get("schema")
                            .map(|s| clean_schema(&resolve(&self.doc, s, 0)))
                            .unwrap_or_else(|| json!({}))
                    })
            });
            match json_schema {
                Some(mut schema) => {
                    let key = if props.contains_key("body") {
                        "request_body"
                    } else {
                        "body"
                    }
                    .to_string();
                    if let (Some(d), Some(obj)) = (
                        rb.get("description").and_then(Value::as_str),
                        schema.as_object_mut(),
                    ) {
                        obj.entry("description").or_insert_with(|| json!(clip(d)));
                    }
                    props.insert(key.clone(), schema);
                    if rb.get("required").and_then(Value::as_bool).unwrap_or(false) {
                        required.push(key.clone());
                    }
                    body_key = Some(key);
                }
                None if rb.get("required").and_then(Value::as_bool).unwrap_or(false) => {
                    return Err(invalid(format!(
                        "operation `{}` needs a request body that is not JSON; exclude it",
                        i.name
                    )));
                }
                None => {}
            }
        }

        let summary = i.op.get("summary").and_then(Value::as_str).unwrap_or("");
        let details =
            i.op.get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
        let description = match (summary.is_empty(), details.is_empty()) {
            (false, false) => format!("{summary}\n\n{details}"),
            (false, true) => summary.to_string(),
            (true, false) => details.to_string(),
            (true, true) => format!("{} {}", i.method.to_uppercase(), i.path),
        };
        let mut spec = ToolSpec::new(
            &i.name,
            clip(&description),
            json!({"type": "object", "properties": props, "required": required, "additionalProperties": false}),
        );
        spec.tags = vec!["openapi".into(), "api".into(), "http".into()];
        let method = Method::from_bytes(i.method.to_uppercase().as_bytes()).expect("known method");
        match method {
            Method::GET | Method::HEAD | Method::OPTIONS => {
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
        if i.op
            .get("deprecated")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            spec.tags.push("deprecated".into());
        }

        let mut alternatives = vec![];
        let mut optional_auth = false;
        for req in i
            .security
            .as_ref()
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(req) = req.as_object() else { continue };
            if req.is_empty() {
                optional_auth = true;
                continue;
            }
            let mut needs = vec![];
            for scheme in req.keys() {
                let s = i.schemes.get(scheme).ok_or_else(|| {
                    invalid(format!(
                        "security scheme `{scheme}` is not defined in the document"
                    ))
                })?;
                needs.push((scheme.clone(), Scheme::from(s)?));
            }
            alternatives.push(needs);
        }

        Ok(OperationTool {
            spec,
            client: i.client,
            method,
            base: i.base.clone(),
            path: i.path.to_string(),
            params,
            body_key,
            alternatives,
            optional_auth,
            credentials: self.credentials.clone(),
            egress: self.egress.clone(),
            max_bytes: self.max_bytes,
        })
    }
}

struct OpInput<'a> {
    name: String,
    method: &'a str,
    path: &'a str,
    op: &'a Value,
    shared: &'a [Value],
    security: Option<Value>,
    schemes: &'a BTreeMap<String, Value>,
    base: &'a Url,
    client: reqwest::Client,
}

fn clip(s: &str) -> String {
    super::clip(s.trim(), MAX_DESCRIPTION).0
}

/// A tool name from an operation id: letters, digits, `_` and `-`, at most 64 characters.
fn tool_name(prefix: &str, id: &str) -> String {
    let mut name: String = format!("{prefix}{id}")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    name.truncate(64);
    name
}

/// Follows local `$ref`s, recursively, up to [`MAX_REF_DEPTH`].
fn resolve(doc: &Value, v: &Value, depth: usize) -> Value {
    match v {
        Value::Object(m) => {
            if let Some(r) = m.get("$ref").and_then(Value::as_str) {
                if depth >= MAX_REF_DEPTH {
                    return json!({});
                }
                let target = r
                    .strip_prefix('#')
                    .and_then(|p| doc.pointer(p))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let mut resolved = resolve(doc, &target, depth + 1);
                // 3.1 allows siblings next to $ref; they refine the target
                if let Value::Object(out) = &mut resolved {
                    for (k, v) in m.iter().filter(|(k, _)| *k != "$ref") {
                        out.insert(k.clone(), resolve(doc, v, depth + 1));
                    }
                }
                return resolved;
            }
            Value::Object(
                m.iter()
                    .map(|(k, v)| (k.clone(), resolve(doc, v, depth)))
                    .collect(),
            )
        }
        Value::Array(a) => Value::Array(a.iter().map(|v| resolve(doc, v, depth)).collect()),
        other => other.clone(),
    }
}

/// An OpenAPI schema as plain JSON Schema: 3.0's `nullable` becomes a `null` type, and annotations that only matter
/// to documentation generators are dropped.
fn clean_schema(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut out = Map::new();
            for (k, v) in m {
                if matches!(
                    k.as_str(),
                    "example"
                        | "examples"
                        | "xml"
                        | "externalDocs"
                        | "discriminator"
                        | "nullable"
                        | "deprecated"
                ) {
                    continue;
                }
                out.insert(k.clone(), clean_schema(v));
            }
            if m.get("nullable").and_then(Value::as_bool) == Some(true) {
                match out.get_mut("type") {
                    Some(Value::String(t)) => {
                        let t = t.clone();
                        out.insert("type".into(), json!([t, "null"]));
                    }
                    Some(Value::Array(ts)) if !ts.contains(&json!("null")) => {
                        ts.push(json!("null"))
                    }
                    _ => {}
                }
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(clean_schema).collect()),
        other => other.clone(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Path,
    Query,
    Header,
}

impl Place {
    fn as_str(self) -> &'static str {
        match self {
            Place::Path => "path",
            Place::Query => "query",
            Place::Header => "header",
        }
    }
}

#[derive(Debug, Clone)]
struct Param {
    /// The property name in the tool's input.
    key: String,
    /// The name on the wire.
    name: String,
    place: Place,
}

#[derive(Debug, Clone)]
enum Scheme {
    ApiKey { name: String, place: String },
    Bearer,
    Basic,
}

impl Scheme {
    fn from(s: &Value) -> Result<Self, ToolError> {
        let kind = s.get("type").and_then(Value::as_str).unwrap_or("");
        Ok(match kind {
            "apiKey" => Scheme::ApiKey {
                name: s
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                place: s
                    .get("in")
                    .and_then(Value::as_str)
                    .unwrap_or("header")
                    .to_string(),
            },
            "http" => match s
                .get("scheme")
                .and_then(Value::as_str)
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("basic") => Scheme::Basic,
                _ => Scheme::Bearer,
            },
            "oauth2" | "openIdConnect" => Scheme::Bearer,
            other => {
                return Err(invalid(format!(
                    "security scheme type `{other}` is not supported"
                )));
            }
        })
    }
}

/// One OpenAPI operation as a tool.
struct OperationTool {
    spec: ToolSpec,
    client: reqwest::Client,
    method: Method,
    base: Url,
    path: String,
    params: Vec<Param>,
    body_key: Option<String>,
    /// Each entry is one way to authenticate: every scheme in it must be satisfied.
    alternatives: Vec<Vec<(String, Scheme)>>,
    optional_auth: bool,
    credentials: Option<Arc<dyn CredentialProvider>>,
    egress: Egress,
    max_bytes: usize,
}

impl OperationTool {
    fn url(&self, input: &Value) -> Result<Url, ToolError> {
        let mut path = self.path.clone();
        for p in self.params.iter().filter(|p| p.place == Place::Path) {
            let v = input
                .get(&p.key)
                .ok_or_else(|| invalid(format!("`{}` is required", p.key)))?;
            let text = text_of(v);
            // URL parsing treats these (even percent-encoded) as directory steps
            if text.is_empty() || text == "." || text == ".." {
                return Err(invalid(format!(
                    "`{}` may not be empty, `.` or `..`",
                    p.key
                )));
            }
            path = path.replace(&format!("{{{}}}", p.name), &percent_encode(&text));
        }
        let base = self.base.as_str().trim_end_matches('/');
        let mut url = Url::parse(&format!("{base}{path}"))
            .map_err(|e| invalid(format!("invalid URL: {e}")))?;
        let base_path = self.base.path().trim_end_matches('/');
        if url.origin() != self.base.origin() || !url.path().starts_with(base_path) {
            return Err(invalid("the request would leave the API's server"));
        }
        {
            let mut q = url.query_pairs_mut();
            for p in self.params.iter().filter(|p| p.place == Place::Query) {
                match input.get(&p.key) {
                    Some(Value::Array(items)) => {
                        for v in items {
                            q.append_pair(&p.name, &text_of(v));
                        }
                    }
                    Some(Value::Null) | None => {}
                    Some(v) => {
                        q.append_pair(&p.name, &text_of(v));
                    }
                }
            }
        }
        if url.query() == Some("") {
            url.set_query(None);
        }
        Ok(url)
    }

    /// The credentials of the first alternative that can be satisfied completely.
    async fn auth(&self, ctx: &ToolContext) -> Result<Vec<(Scheme, Credential)>, ToolError> {
        if self.alternatives.is_empty() {
            return Ok(vec![]);
        }
        if let Some(provider) = &self.credentials {
            'alternatives: for alt in &self.alternatives {
                let mut got = vec![];
                for (name, scheme) in alt {
                    match provider.credential(name, ctx).await? {
                        Some(c) => got.push((scheme.clone(), c)),
                        None => continue 'alternatives,
                    }
                }
                return Ok(got);
            }
        }
        if self.optional_auth {
            return Ok(vec![]);
        }
        let wanted: Vec<String> = self
            .alternatives
            .iter()
            .map(|a| {
                a.iter()
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
                    .join(" + ")
            })
            .collect();
        Err(ToolError::Denied(format!(
            "no credentials for this API (it accepts: {}); configure a credential provider",
            wanted.join(" or ")
        )))
    }
}

#[async_trait]
impl Tool for OperationTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let mut url = self.url(&input)?;
        self.egress.check(url.as_str()).await?;
        let mut req_headers: Vec<(String, String)> = vec![];
        let mut cookies: Vec<String> = vec![];
        let mut basic = None;
        for (scheme, cred) in self.auth(ctx).await? {
            match (scheme, cred) {
                (Scheme::Basic, Credential::Basic { username, password }) => {
                    basic = Some((username, password))
                }
                (Scheme::Basic, Credential::Token(_)) => {
                    return Err(ToolError::failed(
                        "a basic-auth scheme needs a user name and password",
                    ));
                }
                (_, Credential::Basic { .. }) => {
                    return Err(ToolError::failed(
                        "this scheme needs a token, not a user name and password",
                    ));
                }
                (Scheme::Bearer, Credential::Token(t)) => {
                    req_headers.push(("Authorization".into(), format!("Bearer {t}")))
                }
                (Scheme::ApiKey { name, place }, Credential::Token(t)) => match place.as_str() {
                    "query" => {
                        url.query_pairs_mut().append_pair(&name, &t);
                    }
                    "cookie" => cookies.push(format!("{name}={t}")),
                    _ => req_headers.push((name, t)),
                },
            }
        }
        let mut req = self
            .client
            .request(self.method.clone(), url)
            .header("Accept", "application/json");
        for p in self.params.iter().filter(|p| p.place == Place::Header) {
            if let Some(v) = input.get(&p.key).filter(|v| !v.is_null()) {
                req = req.header(&p.name, text_of(v));
            }
        }
        for (k, v) in req_headers {
            req = req.header(k, v);
        }
        if !cookies.is_empty() {
            req = req.header("Cookie", cookies.join("; "));
        }
        if let Some((u, p)) = basic {
            req = req.basic_auth(u, Some(p));
        }
        if let Some(body) = self.body_key.as_ref().and_then(|k| input.get(k)) {
            req = req
                .header("Content-Type", "application/json")
                .body(body.to_string());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ToolError::transient(format!("request failed: {e}")))?;
        let (status, wait) = (resp.status(), retry_after(&resp));
        if status.is_redirection() {
            return Err(ToolError::failed(format!(
                "HTTP {status}: redirects are not followed"
            )));
        }
        let (text, truncated) = read_limited(resp, self.max_bytes).await?;
        if !status.is_success() {
            return Err(status_error(status, wait, &text));
        }
        Ok(out_value(text, truncated))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refs_resolve_and_schemas_clean() {
        let doc = json!({
            "components": {"schemas": {
                "Pet": {"type": "object", "properties": {"name": {"type": "string", "nullable": true, "example": "Rex"}, "parent": {"$ref": "#/components/schemas/Pet"}}}
            }}
        });
        let s = clean_schema(&resolve(
            &doc,
            &json!({"$ref": "#/components/schemas/Pet"}),
            0,
        ));
        assert_eq!(s["properties"]["name"], json!({"type": ["string", "null"]}));
        // recursion is cut off rather than looping
        let mut depth = 0;
        let mut cur = &s;
        while let Some(next) = cur.pointer("/properties/parent") {
            cur = next;
            depth += 1;
        }
        assert!(depth <= MAX_REF_DEPTH, "{depth}");
    }

    #[test]
    fn path_values_stay_in_their_segment() {
        let t = OperationTool {
            spec: ToolSpec::new("t", "t", json!({})),
            client: reqwest::Client::new(),
            method: Method::GET,
            base: Url::parse("https://api.example.com/v1").unwrap(),
            path: "/pets/{id}".into(),
            params: vec![Param {
                key: "id".into(),
                name: "id".into(),
                place: Place::Path,
            }],
            body_key: None,
            alternatives: vec![],
            optional_auth: false,
            credentials: None,
            egress: Egress::default(),
            max_bytes: 10,
        };
        assert_eq!(
            t.url(&json!({"id": "a/b?c#d"})).unwrap().as_str(),
            "https://api.example.com/v1/pets/a%2Fb%3Fc%23d"
        );
        for bad in ["..", ".", ""] {
            assert!(t.url(&json!({"id": bad})).is_err(), "{bad:?}");
        }
        assert_eq!(
            t.url(&json!({"id": "%2e%2e"})).unwrap().path(),
            "/v1/pets/%252e%252e"
        );
    }

    #[test]
    fn names_are_safe() {
        assert_eq!(tool_name("pets_", "list pets/all"), "pets_list_pets_all");
        assert_eq!(tool_name("", &"x".repeat(80)).len(), 64);
    }
}
