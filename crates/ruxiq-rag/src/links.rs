//! Recursive retrieval over links: documents that point at other documents
//! bring those along.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use crate::enrich::Enricher;
use crate::error::Result;
use crate::filter::Filter;
use crate::model::{Chunk, Document, Hit, Metadata, SourceKind};
use crate::retrieve::{Query, Retriever};

/// Link targets in markdown text: `[text](target "title")`, excluding images.
fn markdown_targets(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(pos) = text[i..].find("](") {
        let close = i + pos;
        // the bracket must have been opened, and not as an image `![`
        let opener = text[..close].rfind('[');
        let is_image = opener.is_some_and(|o| o > 0 && bytes[o - 1] == b'!');
        let start = close + 2;
        let end = text[start..].find(')').map(|e| start + e);
        if let (Some(_), false, Some(end)) = (opener, is_image, end) {
            let target = text[start..end]
                .split_whitespace()
                .next()
                .unwrap_or_default();
            out.push(target.trim_matches(['<', '>']));
        }
        i = start;
    }
    out
}

/// Lexically resolves `.` and `..` segments without touching the filesystem.
fn normalize_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    format!("/{}", parts.join("/"))
}

/// Turns a link found in `doc` into the `source.uri` the target document would have.
fn resolve(doc: &Document, target: &str) -> Option<String> {
    let target = target.split('#').next().unwrap_or_default();
    if target.is_empty() || target.starts_with("mailto:") || target.starts_with("javascript:") {
        return None;
    }
    if target.starts_with("http://") || target.starts_with("https://") {
        return Some(target.to_owned());
    }
    match doc.source.kind {
        SourceKind::File => {
            let target = target.split('?').next().unwrap_or_default();
            if target.contains("://") {
                return None;
            }
            if target.starts_with('/') {
                return Some(normalize_path(target));
            }
            let dir = doc.source.uri.rsplit_once('/').map_or("", |(d, _)| d);
            Some(normalize_path(&format!("{dir}/{target}")))
        }
        #[cfg(feature = "web")]
        SourceKind::Url => {
            let base = url::Url::parse(&doc.source.uri).ok()?;
            let mut joined = base.join(target).ok()?;
            joined.set_fragment(None);
            matches!(joined.scheme(), "http" | "https").then(|| joined.to_string())
        }
        _ => None,
    }
}

/// Records the documents each chunk links to, as `links` metadata holding
/// `source.uri` values (so they can be searched with `Filter::In("source_uri", ..)`).
///
/// Understands markdown links in text files and resolves relative targets
/// against the document's location. It needs no model. Web documents already
/// carry their page links from the crawler.
pub struct LinkEnricher {
    max_links: usize,
}

impl Default for LinkEnricher {
    fn default() -> Self {
        Self { max_links: 20 }
    }
}

impl LinkEnricher {
    /// Records up to 20 links per chunk.
    pub fn new() -> Self {
        Self::default()
    }

    /// Most links recorded per chunk.
    pub fn max_links(mut self, n: usize) -> Self {
        self.max_links = n.max(1);
        self
    }
}

#[async_trait]
impl Enricher for LinkEnricher {
    fn name(&self) -> &str {
        "links"
    }

    fn fingerprint(&self) -> String {
        format!("links:v1:{}", self.max_links)
    }

    /// Targets resolve against the document's location, which is part of its identity.
    fn document_scoped(&self) -> bool {
        true
    }

    async fn enrich_chunk(&self, doc: &Document, chunk: &Chunk) -> Result<Metadata> {
        let mut links: Vec<String> = Vec::new();
        for target in markdown_targets(&chunk.text) {
            if let Some(uri) = resolve(doc, target)
                && uri != doc.source.uri
                && !links.contains(&uri)
            {
                links.push(uri);
            }
            if links.len() >= self.max_links {
                break;
            }
        }
        let mut patch = Metadata::new();
        if !links.is_empty() {
            patch.insert("links".into(), json!(links));
        }
        Ok(patch)
    }
}

/// After a normal search, follows the links on the best hits and adds the best
/// matching passages of the linked documents (and, with `depth` > 1, the
/// documents those link to).
///
/// This answers questions whose answer sits one click away from the page that
/// matched, such as an overview page pointing at the detailed one. Followed
/// passages are marked with `followed_from` and score `decay` times the hit
/// that led there (compounding per step), so they rank below direct matches.
pub struct LinkFollowingRetriever {
    inner: Arc<dyn Retriever>,
    depth: usize,
    decay: f32,
    per_document: usize,
    max_followed: usize,
}

impl LinkFollowingRetriever {
    /// Adds the chunks that `inner`'s hits link to, one link away.
    pub fn new(inner: Arc<dyn Retriever>) -> Self {
        Self {
            inner,
            depth: 1,
            decay: 0.5,
            per_document: 1,
            max_followed: 6,
        }
    }

    /// How many links deep to go (default 1).
    pub fn depth(mut self, depth: usize) -> Self {
        self.depth = depth.clamp(1, 3);
        self
    }

    /// Score factor per followed step, 0..1 (default 0.5).
    pub fn decay(mut self, decay: f32) -> Self {
        self.decay = decay.clamp(0.0, 1.0);
        self
    }

    /// Passages taken from each linked document (default 1).
    pub fn per_document(mut self, n: usize) -> Self {
        self.per_document = n.max(1);
        self
    }

    /// Cap on added passages across all steps (default 6).
    pub fn max_followed(mut self, n: usize) -> Self {
        self.max_followed = n;
        self
    }
}

fn links_of(hit: &Hit) -> Vec<String> {
    hit.chunk
        .metadata
        .get("links")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|l| l.as_str().map(str::to_owned))
        .collect()
}

#[async_trait]
impl Retriever for LinkFollowingRetriever {
    fn name(&self) -> &str {
        "links"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let mut hits = self.inner.retrieve(query).await?;
        let mut seen_docs: std::collections::HashSet<String> =
            hits.iter().map(|h| h.chunk.source.uri.clone()).collect();
        let mut frontier: Vec<Hit> = hits.clone();
        let mut added = 0;

        for _ in 1..=self.depth {
            if frontier.is_empty() || added >= self.max_followed {
                break;
            }
            // target uri -> the hit that links to it (the best-scoring one first)
            let mut targets: Vec<(String, Hit)> = Vec::new();
            for hit in &frontier {
                for link in links_of(hit) {
                    if !seen_docs.contains(&link) && !targets.iter().any(|(t, _)| *t == link) {
                        targets.push((link, hit.clone()));
                    }
                }
            }
            if targets.is_empty() {
                break;
            }
            let mut followed_query = query.clone();
            followed_query.top_k = targets.len() * self.per_document;
            followed_query.min_score = None;
            let allowed = Filter::In(
                "source_uri".into(),
                targets.iter().map(|(t, _)| json!(t)).collect(),
            );
            followed_query.filter = Some(match &query.filter {
                Some(f) => f.clone().and(allowed),
                None => allowed,
            });

            let mut taken_per_doc: std::collections::HashMap<String, usize> =
                std::collections::HashMap::new();
            let mut next_frontier = Vec::new();
            for mut hit in self.inner.retrieve(&followed_query).await? {
                let uri = hit.chunk.source.uri.clone();
                let count = taken_per_doc.entry(uri.clone()).or_insert(0);
                if *count >= self.per_document || added >= self.max_followed {
                    continue;
                }
                let Some((_, from)) = targets.iter().find(|(t, _)| *t == uri) else {
                    continue;
                };
                *count += 1;
                added += 1;
                // the linking hit already carries the decay of earlier steps
                hit.score = from.score * self.decay;
                hit.chunk
                    .metadata
                    .insert("followed_from".into(), json!(from.chunk.source.uri));
                hit.retriever = "links".into();
                next_frontier.push(hit.clone());
                hits.push(hit);
            }
            seen_docs.extend(taken_per_doc.into_keys());
            frontier = next_frontier;
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.chunk.id.cmp(&b.chunk.id))
        });
        for (i, h) in hits.iter_mut().enumerate() {
            h.rank = i + 1;
        }
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Source;

    fn doc(kind: SourceKind, uri: &str) -> Document {
        Document::new(Source::new(kind, uri), "x")
    }

    #[test]
    fn markdown_links_are_found_and_images_ignored() {
        let text = "See [the guide](guide.md) and [API](./api/index.md#top \"API docs\"), ![logo](logo.png), <b>[x]</b> and [bare] (no) or [ref](<spaced.md>).";
        assert_eq!(
            markdown_targets(text),
            ["guide.md", "./api/index.md#top", "spaced.md"]
        );
        assert!(markdown_targets("no links, just ] ( text").is_empty());
        assert_eq!(markdown_targets("[a](b)[c](d)"), ["b", "d"]);
    }

    #[test]
    fn file_links_resolve_against_the_document_directory() {
        let d = doc(SourceKind::File, "/docs/guide/intro.md");
        assert_eq!(
            resolve(&d, "setup.md").as_deref(),
            Some("/docs/guide/setup.md")
        );
        assert_eq!(
            resolve(&d, "../api/ref.md#x").as_deref(),
            Some("/docs/api/ref.md")
        );
        assert_eq!(
            resolve(&d, "./a/./b.md?raw=1").as_deref(),
            Some("/docs/guide/a/b.md")
        );
        assert_eq!(resolve(&d, "/abs/path.md").as_deref(), Some("/abs/path.md"));
        assert_eq!(
            resolve(&d, "../../../../../../etc/passwd").as_deref(),
            Some("/etc/passwd"),
            "never climbs above the root"
        );
        assert_eq!(
            resolve(&d, "https://example.com/x#frag").as_deref(),
            Some("https://example.com/x")
        );
        for skipped in [
            "#only-anchor",
            "",
            "mailto:a@b.c",
            "javascript:alert(1)",
            "ftp://host/x",
        ] {
            assert_eq!(resolve(&d, skipped), None, "{skipped}");
        }
    }

    #[cfg(feature = "web")]
    #[test]
    fn page_links_resolve_like_a_browser_would() {
        let d = doc(SourceKind::Url, "https://example.com/docs/guide/intro");
        assert_eq!(
            resolve(&d, "setup").as_deref(),
            Some("https://example.com/docs/guide/setup")
        );
        assert_eq!(
            resolve(&d, "/top#frag").as_deref(),
            Some("https://example.com/top")
        );
        assert_eq!(
            resolve(&d, "../ref").as_deref(),
            Some("https://example.com/docs/ref")
        );
    }

    #[test]
    fn other_source_kinds_only_follow_absolute_urls() {
        let d = doc(SourceKind::Memory, "note");
        assert_eq!(resolve(&d, "relative.md"), None);
        assert_eq!(
            resolve(&d, "https://e.com/a").as_deref(),
            Some("https://e.com/a")
        );
    }
}
