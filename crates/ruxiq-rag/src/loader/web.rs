use std::collections::{HashMap, HashSet, VecDeque};
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_stream::stream;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use tokio::time::Instant;
use url::{Host, Url};

use super::robots::Robots;
use super::{Loader, SourceScope};
use crate::error::{RagError, Result};
use crate::model::{Document, Source, SourceKind};
use crate::parse::{ParserRegistry, TextParser, extract_links, parse_blocking};

/// How a crawl behaves.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WebLoaderConfig {
    /// Link depth to follow from the seeds (0 = only the seeds).
    pub max_depth: usize,
    /// Hard cap on pages fetched.
    pub max_pages: usize,
    /// Only follow links to hosts that appear among the seeds.
    pub same_host_only: bool,
    /// Only follow links whose path starts with this prefix.
    pub path_prefix: Option<String>,
    /// Obey `robots.txt` (default on).
    pub respect_robots: bool,
    /// Sent as `User-Agent`.
    pub user_agent: String,
    /// Minimum gap between requests to one host (raised by `Crawl-delay`).
    pub min_delay: Duration,
    /// Longest a request may take (default 15 s).
    pub timeout: Duration,
    /// Response bodies larger than this are rejected.
    pub max_bytes: usize,
    /// Also queue the URLs listed in each seed's sitemap.
    pub use_sitemap: bool,
    /// Permit loopback, private and link-local addresses. Off by default so a
    /// crawl cannot be steered at internal services (SSRF): addresses written in
    /// URLs are checked, host names are checked again after DNS resolution at
    /// connect time (which also defeats DNS rebinding), and proxies are bypassed
    /// so the address being reached is the one that was checked.
    pub allow_private_hosts: bool,
}

impl Default for WebLoaderConfig {
    fn default() -> Self {
        Self {
            max_depth: 1,
            max_pages: 50,
            same_host_only: true,
            path_prefix: None,
            respect_robots: true,
            user_agent: "ruxiq-rag/0.1".into(),
            min_delay: Duration::from_millis(500),
            timeout: Duration::from_secs(15),
            max_bytes: 5 * 1024 * 1024,
            use_sitemap: false,
            allow_private_hosts: false,
        }
    }
}

/// Polite breadth-first web crawler producing one document per page.
///
/// Honours robots.txt (a robots.txt that cannot be fetched reliably blocks the
/// site), rate-limits per host, stays on the seed hosts by default, refuses
/// internal addresses unless allowed, and re-checks every redirect against the
/// same rules. HTML is converted to markdown-flavoured text; PDFs and other
/// formats with a registered parser are handled too.
pub struct WebLoader {
    seeds: Vec<Url>,
    config: WebLoaderConfig,
    parsers: ParserRegistry,
}

/// At most `max` bytes of a response body, read incrementally so a hostile server cannot make us buffer more. A read
/// error ends the body early.
async fn read_capped(resp: reqwest::Response, max: usize) -> Vec<u8> {
    let mut body = Vec::new();
    let mut chunks = resp.bytes_stream();
    while let Some(Ok(chunk)) = chunks.next().await {
        let room = max - body.len();
        body.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if body.len() >= max {
            break;
        }
    }
    body
}

fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || a == 0 // "this network"
                || a >= 240 // reserved
                || (a == 100 && (64..128).contains(&b)) // carrier-grade NAT
                || (a == 192 && b == 0 && v4.octets()[2] == 0) // IETF protocol assignments
                || (a == 198 && (b == 18 || b == 19)) // benchmarking
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            let embedded = |hi: u16, lo: u16| {
                IpAddr::V4(std::net::Ipv4Addr::new(
                    (hi >> 8) as u8,
                    hi as u8,
                    (lo >> 8) as u8,
                    lo as u8,
                ))
            };
            // addresses that carry an IPv4 address and can reach it: NAT64 (64:ff9b::/96, local-use 64:ff9b:1::/48),
            // 6to4 (2002::/16) and the deprecated IPv4-compatible form (::a.b.c.d)
            if s[0] == 0x64 && s[1] == 0xff9b {
                return s[2] == 1 || is_private_ip(embedded(s[6], s[7]));
            }
            if s[0] == 0x2002 {
                return is_private_ip(embedded(s[1], s[2]));
            }
            if s[..6] == [0; 6] && !v6.is_loopback() && !v6.is_unspecified() {
                return is_private_ip(embedded(s[6], s[7]));
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // unique local
                || (s[0] & 0xffc0) == 0xfe80 // link local
                || (s[0] & 0xffc0) == 0xfec0 // site local (deprecated)
                || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation
                || v6.to_ipv4_mapped().is_some_and(|v4| is_private_ip(IpAddr::V4(v4)))
        }
    }
}

fn is_private_host(host: &Host<&str>) -> bool {
    match host {
        Host::Ipv4(ip) => is_private_ip(IpAddr::V4(*ip)),
        Host::Ipv6(ip) => is_private_ip(IpAddr::V6(*ip)),
        Host::Domain(d) => {
            let d = d.trim_end_matches('.').to_lowercase();
            d == "localhost"
                || d.ends_with(".localhost")
                || d.ends_with(".local")
                || d.ends_with(".internal")
        }
    }
}

/// Resolves host names for the crawler's HTTP client and refuses any that resolve
/// to an internal address. Checking the addresses actually connected to closes
/// the gap a check on the name leaves: `127.0.0.1.nip.io`-style names, internal
/// DNS entries, and names that resolve differently on the second lookup (DNS
/// rebinding).
struct PublicOnly;

impl reqwest::dns::Resolve for PublicOnly {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let host = name.as_str().to_string();
            let addrs: Vec<std::net::SocketAddr> =
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            if let Some(bad) = refused_address(&addrs) {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("`{host}` resolves to the internal address {bad}"),
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("`{host}` did not resolve"),
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// The first internal address among `addrs`, if any. One is enough to refuse a
/// name: the client may connect to any of them.
fn refused_address(addrs: &[std::net::SocketAddr]) -> Option<IpAddr> {
    addrs.iter().map(|a| a.ip()).find(|ip| is_private_ip(*ip))
}

fn origin(url: &Url) -> String {
    url.origin().ascii_serialization()
}

/// Canonical form used for deduplication: no fragment, no default port, trailing `?` trimmed.
fn normalize(mut url: Url) -> Url {
    url.set_fragment(None);
    if url.query() == Some("") {
        url.set_query(None);
    }
    url
}

impl WebLoader {
    /// Crawls from `seeds` with the default settings.
    pub fn new(seeds: Vec<Url>) -> Self {
        Self {
            seeds,
            config: WebLoaderConfig::default(),
            parsers: ParserRegistry::with_defaults(),
        }
    }

    /// Convenience for a single seed given as text.
    pub fn from_url(seed: &str) -> Result<Self> {
        let url =
            Url::parse(seed).map_err(|e| RagError::Config(format!("invalid url `{seed}`: {e}")))?;
        Ok(Self::new(vec![url]))
    }

    /// Replaces the settings.
    pub fn config(mut self, config: WebLoaderConfig) -> Self {
        self.config = config;
        self
    }

    /// Replaces the parser registry.
    pub fn parsers(mut self, parsers: ParserRegistry) -> Self {
        self.parsers = parsers;
        self
    }

    fn seed_hosts(&self) -> HashSet<String> {
        self.seeds
            .iter()
            .filter_map(|u| u.host_str())
            .map(str::to_lowercase)
            .collect()
    }

    /// Whether `url` may be fetched at all under the configured rules.
    fn permitted(&self, url: &Url, hosts: &HashSet<String>, is_seed: bool) -> bool {
        if !matches!(url.scheme(), "http" | "https") {
            return false;
        }
        let Some(host) = url.host() else { return false };
        if !self.config.allow_private_hosts && is_private_host(&host) {
            return false;
        }
        if is_seed {
            return true;
        }
        if self.config.same_host_only
            && !url
                .host_str()
                .is_some_and(|h| hosts.contains(&h.to_lowercase()))
        {
            return false;
        }
        self.config
            .path_prefix
            .as_ref()
            .is_none_or(|p| url.path().starts_with(p.as_str()))
    }

    fn client(&self, hosts: HashSet<String>) -> Result<reqwest::Client> {
        let allow_private = self.config.allow_private_hosts;
        let same_host = self.config.same_host_only;
        let policy = reqwest::redirect::Policy::custom(move |attempt| {
            let url = attempt.url();
            let ok = attempt.previous().len() < 5
                && matches!(url.scheme(), "http" | "https")
                && url
                    .host()
                    .is_some_and(|h| allow_private || !is_private_host(&h))
                && (!same_host
                    || url
                        .host_str()
                        .is_some_and(|h| hosts.contains(&h.to_lowercase())));
            if ok { attempt.follow() } else { attempt.stop() }
        });
        let mut builder = reqwest::Client::builder()
            .user_agent(&self.config.user_agent)
            .timeout(self.config.timeout)
            .redirect(policy);
        if !allow_private {
            builder = builder.dns_resolver(Arc::new(PublicOnly)).no_proxy();
        }
        builder
            .build()
            .map_err(|e| RagError::Config(format!("failed to build http client: {e}")))
    }
}

/// `<loc>` values of a sitemap or sitemap index.
fn sitemap_locations(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<loc>") {
        let after = &rest[start + 5..];
        let Some(end) = after.find("</loc>") else {
            break;
        };
        let loc = after[..end].trim().replace("&amp;", "&");
        if !loc.is_empty() {
            out.push(loc);
        }
        rest = &after[end + 6..];
    }
    out
}

struct Crawl<'a> {
    loader: &'a WebLoader,
    client: reqwest::Client,
    robots: HashMap<String, Robots>,
    last_request: HashMap<String, Instant>,
}

impl Crawl<'_> {
    async fn pace(&mut self, host: &str, delay: Duration) {
        if let Some(last) = self.last_request.get(host) {
            let ready = *last + delay;
            if ready > Instant::now() {
                tokio::time::sleep_until(ready).await;
            }
        }
        self.last_request.insert(host.to_owned(), Instant::now());
    }

    /// robots.txt for an origin, fetched once. Returns an error message when
    /// the file could not be fetched reliably (the origin is then blocked).
    async fn robots_for(&mut self, url: &Url) -> (Robots, Option<String>) {
        let key = origin(url);
        if let Some(r) = self.robots.get(&key) {
            return (r.clone(), None);
        }
        let Ok(robots_url) = url.join("/robots.txt") else {
            return (
                Robots::deny_all(),
                Some(format!("cannot form robots.txt url for {key}")),
            );
        };
        self.pace(
            url.host_str().unwrap_or_default(),
            self.loader.config.min_delay,
        )
        .await;
        let (robots, problem) = match self.client.get(robots_url.clone()).send().await {
            Ok(resp) if resp.status().is_success() => {
                // RFC 9309: parse at most 500 KiB (and never hold more than that)
                let body = read_capped(resp, 500 * 1024).await;
                (Robots::parse(&String::from_utf8_lossy(&body)), None)
            }
            Ok(resp) if resp.status().is_client_error() => (Robots::allow_all(), None),
            Ok(resp) => (
                Robots::deny_all(),
                Some(format!(
                    "{robots_url} answered {}; skipping the site to be safe",
                    resp.status()
                )),
            ),
            Err(e) => (
                Robots::deny_all(),
                Some(format!(
                    "{robots_url} could not be fetched ({e}); skipping the site to be safe"
                )),
            ),
        };
        self.robots.insert(key, robots.clone());
        (robots, problem)
    }
}

impl Loader for WebLoader {
    fn scope(&self) -> Option<SourceScope> {
        let first = self.seeds.first()?;
        let origin_of_first = origin(first);
        if self.seeds.iter().any(|s| origin(s) != origin_of_first) {
            return None; // several sites: one prefix cannot describe them
        }
        Some(SourceScope::prefix(
            SourceKind::Url,
            format!("{origin_of_first}/"),
        ))
    }

    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream! {
            let hosts = self.seed_hosts();
            let client = match self.client(hosts.clone()) {
                Ok(c) => c,
                Err(e) => { yield Err(e); return; }
            };
            let mut crawl = Crawl { loader: self, client, robots: HashMap::new(), last_request: HashMap::new() };

            let mut queue: VecDeque<(Url, usize)> = VecDeque::new();
            let mut queued: HashSet<String> = HashSet::new();
            for seed in &self.seeds {
                let seed = normalize(seed.clone());
                if !self.permitted(&seed, &hosts, true) {
                    yield Err(RagError::Config(format!("seed `{seed}` is not an allowed http(s) address")));
                    continue;
                }
                if queued.insert(seed.to_string()) {
                    queue.push_back((seed, 0));
                }
            }

            if self.config.use_sitemap {
                let origins: Vec<Url> = self.seeds.iter().map(|s| normalize(s.clone())).collect();
                let mut sitemap_urls: Vec<Url> = Vec::new();
                for seed in origins {
                    if !self.permitted(&seed, &hosts, true) { continue; }
                    let (robots, problem) = crawl.robots_for(&seed).await;
                    if let Some(p) = problem { yield Err(RagError::Store(p)); continue; }
                    let mut candidates = robots.sitemaps.clone();
                    if let Ok(default) = seed.join("/sitemap.xml") { candidates.push(default.to_string()); }
                    sitemap_urls.extend(candidates.iter().filter_map(|c| Url::parse(c).ok()));
                }
                let mut fetched = 0;
                let mut seen_maps = HashSet::new();
                while let Some(map) = sitemap_urls.pop() {
                    if fetched >= 10 || !seen_maps.insert(map.to_string()) || !self.permitted(&map, &hosts, false) { continue; }
                    fetched += 1;
                    crawl.pace(map.host_str().unwrap_or_default(), self.config.min_delay).await;
                    let Ok(resp) = crawl.client.get(map.clone()).send().await else { continue };
                    if !resp.status().is_success() { continue; }
                    let body = read_capped(resp, self.config.max_bytes).await;
                    let body = String::from_utf8_lossy(&body);
                    for loc in sitemap_locations(&body) {
                        let Ok(u) = Url::parse(&loc) else { continue };
                        if loc.ends_with(".xml") {
                            sitemap_urls.push(u);
                        } else {
                            let u = normalize(u);
                            if self.permitted(&u, &hosts, false) && queued.insert(u.to_string()) && queued.len() <= self.config.max_pages * 4 {
                                queue.push_back((u, 0));
                            }
                        }
                    }
                }
            }

            let mut fetched_pages = 0usize;
            let mut emitted: HashSet<String> = HashSet::new();
            while let Some((url, depth)) = queue.pop_front() {
                if fetched_pages >= self.config.max_pages { break; }
                let host = url.host_str().unwrap_or_default().to_owned();

                let mut delay = self.config.min_delay;
                if self.config.respect_robots {
                    let (robots, problem) = crawl.robots_for(&url).await;
                    if let Some(p) = problem { yield Err(RagError::Store(p)); continue; }
                    let path = match url.query() { Some(q) => format!("{}?{q}", url.path()), None => url.path().to_owned() };
                    if !robots.allowed(&self.config.user_agent, &path) { continue; }
                    if let Some(secs) = robots.crawl_delay(&self.config.user_agent) {
                        delay = delay.max(Duration::from_secs_f64(secs.min(60.0)));
                    }
                }

                crawl.pace(&host, delay).await;
                fetched_pages += 1;
                let resp = match crawl.client.get(url.clone()).send().await {
                    Ok(r) => r,
                    Err(e) => { yield Err(RagError::Store(format!("{url}: request failed: {e}"))); continue; }
                };
                let status = resp.status();
                if status.is_redirection() {
                    yield Err(RagError::Store(format!("{url}: redirect to a disallowed location ({status})")));
                    continue;
                }
                if status.as_u16() == 404 || status.as_u16() == 410 { continue; }
                if !status.is_success() {
                    yield Err(RagError::Store(format!("{url}: HTTP {status}")));
                    continue;
                }
                let final_url = normalize(resp.url().clone());
                if !emitted.insert(final_url.to_string()) { continue; }

                let content_type = resp.headers().get(reqwest::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok()).unwrap_or("text/html").to_owned();
                let header = |name: reqwest::header::HeaderName| {
                    resp.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned)
                };
                let etag = header(reqwest::header::ETAG);
                let last_modified = header(reqwest::header::LAST_MODIFIED);

                let essence = content_type.split(';').next().unwrap_or_default().trim().to_lowercase();
                let parser = match self.parsers.for_mime(&essence) {
                    Some(p) => p,
                    None if essence == "text/plain" => Arc::new(TextParser::plain()),
                    None => continue, // images, archives, ... are not documents
                };

                let mut body: Vec<u8> = Vec::new();
                let mut oversized = false;
                let mut chunks = resp.bytes_stream();
                while let Some(chunk) = chunks.next().await {
                    match chunk {
                        Ok(c) => {
                            body.extend_from_slice(&c);
                            if body.len() > self.config.max_bytes { oversized = true; break; }
                        }
                        Err(e) => { yield Err(RagError::Store(format!("{final_url}: reading body failed: {e}"))); body.clear(); break; }
                    }
                }
                if oversized {
                    yield Err(RagError::InvalidInput(format!("{final_url}: response exceeds {} bytes", self.config.max_bytes)));
                    continue;
                }
                if body.is_empty() { continue; }

                // links are read before parsing consumes the bytes
                let is_html = essence == "text/html" || essence == "application/xhtml+xml";
                // outbound links are recorded on the document (for link-following retrieval)
                // and, while depth remains, queued for crawling
                let mut outbound: Vec<String> = Vec::new();
                if is_html {
                    let html = String::from_utf8_lossy(&body).into_owned();
                    for link in extract_links(&html, &final_url) {
                        let link = normalize(link);
                        if outbound.len() < 30 && link != final_url {
                            outbound.push(link.to_string());
                        }
                        if depth < self.config.max_depth && self.permitted(&link, &hosts, false) && queued.insert(link.to_string()) {
                            queue.push_back((link, depth + 1));
                        }
                    }
                }

                match parse_blocking(parser, body).await {
                    Ok(parsed) => {
                        if parsed.text.trim().is_empty() { continue; }
                        let fetched_at = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                        let mut doc = Document::new(Source::new(SourceKind::Url, final_url.to_string()), parsed.text)
                            .mime(parsed.mime)
                            .metadata("url", final_url.to_string())
                            .metadata("status", status.as_u16())
                            .metadata("content_type", essence)
                            .metadata("fetched_at", fetched_at)
                            .metadata("depth", depth);
                        if !outbound.is_empty() { doc = doc.metadata("links", outbound); }
                        if let Some(v) = etag { doc = doc.metadata("etag", v); }
                        if let Some(v) = last_modified { doc = doc.metadata("last_modified", v); }
                        for (k, v) in parsed.metadata { doc.metadata.insert(k, v); }
                        yield Ok(doc);
                    }
                    Err(e) => yield Err(RagError::Parse(format!("{final_url}: {e}"))),
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_of(s: &str) -> bool {
        let url = Url::parse(s).unwrap();
        is_private_host(&url.host().unwrap())
    }

    #[test]
    fn internal_addresses_are_recognised() {
        for private in [
            "http://127.0.0.1/",
            "http://localhost/",
            "http://app.localhost/",
            "http://10.1.2.3/",
            "http://192.168.0.5/",
            "http://172.16.0.1/",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0/",
            "http://100.64.1.1/",
            "http://[::1]/",
            "http://[fd00::1]/",
            "http://[fe80::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://printer.local/",
            "http://db.internal/",
        ] {
            assert!(host_of(private), "{private} should be private");
        }
        for public in [
            "http://example.com/",
            "http://8.8.8.8/",
            "http://[2606:4700::1111]/",
            "http://172.32.0.1/",
            "http://100.128.0.1/",
        ] {
            assert!(!host_of(public), "{public} should be public");
        }
    }

    #[test]
    fn urls_are_normalised_for_deduplication() {
        let n = |s: &str| normalize(Url::parse(s).unwrap()).to_string();
        assert_eq!(n("https://e.com/a#top"), "https://e.com/a");
        assert_eq!(n("https://e.com:443/a?"), "https://e.com/a");
        assert_eq!(n("https://e.com/a?x=1#f"), "https://e.com/a?x=1");
    }

    #[test]
    fn sitemap_locations_are_extracted() {
        let xml = "<urlset><url><loc> https://e.com/a </loc></url><url><loc>https://e.com/b?x=1&amp;y=2</loc></url><loc></loc></urlset>";
        assert_eq!(
            sitemap_locations(xml),
            ["https://e.com/a", "https://e.com/b?x=1&y=2"]
        );
        assert!(sitemap_locations("<broken><loc>unterminated").is_empty());
    }

    #[test]
    fn ipv6_forms_that_reach_internal_ipv4_are_private() {
        for ip in [
            "64:ff9b::a9fe:a9fe",
            "64:ff9b:1::1",
            "2002:7f00:1::1",
            "::127.0.0.1",
            "::ffff:10.0.0.1",
            "198.18.0.1",
        ] {
            assert!(is_private_ip(ip.parse().unwrap()), "{ip}");
        }
        for ip in [
            "64:ff9b::101:101",
            "2002:101:101::1",
            "2606:4700:4700::1111",
            "1.1.1.1",
        ] {
            assert!(!is_private_ip(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn permitted_applies_scheme_host_private_and_prefix_rules() {
        let loader = WebLoader::from_url("https://docs.example.com/guide/")
            .unwrap()
            .config(WebLoaderConfig {
                path_prefix: Some("/guide/".into()),
                ..WebLoaderConfig::default()
            });
        let hosts = loader.seed_hosts();
        let ok = |s: &str| loader.permitted(&Url::parse(s).unwrap(), &hosts, false);
        assert!(ok("https://docs.example.com/guide/intro"));
        assert!(
            !ok("https://docs.example.com/blog/post"),
            "outside the path prefix"
        );
        assert!(!ok("https://evil.com/guide/x"), "other host");
        assert!(!ok("ftp://docs.example.com/guide/x"));
        assert!(!ok("http://127.0.0.1/guide/x"));
    }

    #[test]
    fn scope_needs_a_single_origin() {
        let one = WebLoader::new(vec![
            Url::parse("https://a.com/x").unwrap(),
            Url::parse("https://a.com/y").unwrap(),
        ]);
        assert_eq!(one.scope().unwrap().uri_prefix, "https://a.com/");
        let two = WebLoader::new(vec![
            Url::parse("https://a.com/").unwrap(),
            Url::parse("https://b.com/").unwrap(),
        ]);
        assert!(two.scope().is_none());
        assert!(WebLoader::from_url("not a url").is_err());
    }
}

#[cfg(test)]
mod resolver_tests {
    use super::*;
    use std::net::SocketAddr;

    #[test]
    fn a_name_is_refused_when_any_address_it_resolves_to_is_internal() {
        let public: SocketAddr = "93.184.216.34:0".parse().unwrap();
        for internal in [
            "127.0.0.1:0",
            "10.1.2.3:0",
            "169.254.169.254:0",
            "0.1.2.3:0",
            "224.0.0.1:0",
            "100.64.0.1:0",
            "[::1]:0",
            "[fd00::1]:0",
            "[fe80::1]:0",
            "[::ffff:192.168.0.1]:0",
        ] {
            let internal: SocketAddr = internal.parse().unwrap();
            assert_eq!(
                refused_address(&[public, internal]),
                Some(internal.ip()),
                "{internal}"
            );
        }
        assert_eq!(refused_address(&[public]), None);
    }
}
