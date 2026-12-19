use std::collections::HashSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::model::{Hit, Span, sha256_hex};
use crate::security::{GuardAction, InjectionGuard, redact_findings};
use crate::tokenizer::{ApproxTokenizer, Tokenizer};

/// Order in which selected chunks are presented to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContextOrder {
    /// Most relevant first.
    #[default]
    Relevance,
    /// Grouped by document (best document first), reading order within each.
    Document,
}

/// Maps a `[n]` marker in the context text back to its origin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    /// The `n` of the `[n]` marker.
    pub index: usize,
    /// The source.
    pub source_uri: String,
    /// The document.
    pub document_id: String,
    /// The chunk.
    pub chunk_id: String,
    /// Where the chunk is in the document.
    pub span: Span,
    /// The section heading path, when known.
    pub section: Option<String>,
    /// The hit's score.
    pub score: f32,
}

/// A passage the injection guard objected to.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextWarning {
    /// The chunk.
    pub chunk_id: String,
    /// Its source.
    pub source_uri: String,
    /// The `[n]` the passage was given; `None` if it was dropped.
    pub index: Option<usize>,
    /// Names of the guard rules that matched.
    pub rules: Vec<String>,
    /// What was done with it.
    pub action: GuardAction,
}

/// Context ready for a prompt, with what each citation points to.
#[derive(Debug, Clone, Default)]
pub struct Context {
    /// Prompt-ready text with `[n]` markers.
    pub text: String,
    /// What each `[n]` points to.
    pub citations: Vec<Citation>,
    /// Tokens in `text`.
    pub token_count: usize,
    /// The hits that made it into the context, in presented order.
    pub hits: Vec<Hit>,
    /// Passages flagged, filtered or dropped by the injection guard.
    pub warnings: Vec<ContextWarning>,
}

impl Context {
    /// Whether no passage made it in.
    pub fn is_empty(&self) -> bool {
        self.hits.is_empty()
    }
}

/// Turns ranked hits into prompt context: drops duplicates, fits a token
/// budget and numbers the passages for citation.
#[derive(Clone)]
pub struct ContextBuilder {
    max_tokens: usize,
    tokenizer: Arc<dyn Tokenizer>,
    order: ContextOrder,
    guard: Option<(Arc<dyn InjectionGuard>, GuardAction)>,
}

impl ContextBuilder {
    /// A builder fitting context into `max_tokens`, counting about four characters per token.
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            tokenizer: Arc::new(ApproxTokenizer),
            order: ContextOrder::default(),
            guard: None,
        }
    }

    /// Screens every passage for text that tries to instruct the model and
    /// applies `action` to the ones it objects to. See [`HeuristicGuard`](crate::HeuristicGuard)
    /// for what the built-in guard can and cannot catch.
    pub fn guard(mut self, guard: Arc<dyn InjectionGuard>, action: GuardAction) -> Self {
        self.guard = Some((guard, action));
        self
    }

    /// How tokens are counted.
    pub fn tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// The order passages are presented in.
    pub fn order(mut self, order: ContextOrder) -> Self {
        self.order = order;
        self
    }

    /// Passages that do not fit are skipped, and smaller later ones may still be
    /// included, so the budget is used as fully as the ranking allows.
    pub fn build(&self, hits: Vec<Hit>) -> Context {
        let mut warnings: Vec<ContextWarning> = Vec::new();
        let hits: Vec<Hit> = match &self.guard {
            None => hits,
            Some((guard, action)) => hits
                .into_iter()
                .filter_map(|mut h| {
                    let findings = guard.scan(&h.chunk.text);
                    if findings.is_empty() {
                        return Some(h);
                    }
                    let mut rules: Vec<String> = findings.iter().map(|f| f.rule.clone()).collect();
                    rules.dedup();
                    warnings.push(ContextWarning {
                        chunk_id: h.chunk.id.clone(),
                        source_uri: h.chunk.source.uri.clone(),
                        index: None,
                        rules,
                        action: *action,
                    });
                    match action {
                        GuardAction::Drop => None,
                        GuardAction::Redact => {
                            h.chunk.text = redact_findings(&h.chunk.text, &findings);
                            Some(h)
                        }
                        GuardAction::Flag => Some(h),
                    }
                })
                .collect(),
        };

        let mut seen_ids = HashSet::new();
        let mut seen_text = HashSet::new();
        let mut candidates: Vec<Hit> = hits
            .into_iter()
            .filter(|h| {
                let text_key = sha256_hex(&[h.chunk.text.trim().as_bytes()]);
                seen_ids.insert(h.chunk.id.clone()) && seen_text.insert(text_key)
            })
            .collect();

        // pick by relevance first so the budget goes to the best passages
        let mut used = 0;
        candidates.retain(|h| {
            let cost = self.tokenizer.count(&render(0, h));
            if used + cost <= self.max_tokens {
                used += cost;
                true
            } else {
                false
            }
        });

        if self.order == ContextOrder::Document {
            let mut doc_order: Vec<String> = Vec::new();
            for h in &candidates {
                if !doc_order.contains(&h.chunk.doc_id) {
                    doc_order.push(h.chunk.doc_id.clone());
                }
            }
            candidates.sort_by_key(|h| {
                (
                    doc_order.iter().position(|d| *d == h.chunk.doc_id),
                    h.chunk.ordinal,
                )
            });
        }

        let mut text = String::new();
        let mut citations = Vec::new();
        for (i, hit) in candidates.iter().enumerate() {
            let index = i + 1;
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(&render(index, hit));
            citations.push(Citation {
                index,
                source_uri: hit.chunk.source.uri.clone(),
                document_id: hit.chunk.doc_id.clone(),
                chunk_id: hit.chunk.id.clone(),
                span: hit.chunk.span,
                section: section_of(hit),
                score: hit.score,
            });
        }
        for w in &mut warnings {
            w.index = citations
                .iter()
                .find(|c| c.chunk_id == w.chunk_id)
                .map(|c| c.index);
        }
        Context {
            token_count: self.tokenizer.count(&text),
            text,
            citations,
            hits: candidates,
            warnings,
        }
    }
}

fn section_of(hit: &Hit) -> Option<String> {
    hit.chunk
        .metadata
        .get("section_path")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
}

fn render(index: usize, hit: &Hit) -> String {
    let origin = match section_of(hit) {
        Some(section) => format!("{} > {}", hit.chunk.source.uri, section),
        None => hit.chunk.source.uri.clone(),
    };
    format!("[{index}] {origin}\n{}", hit.chunk.text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Chunk, Metadata, Source, SourceKind};
    use crate::tokenizer::WhitespaceTokenizer;
    use serde_json::json;

    fn hit(id: &str, doc: &str, ordinal: usize, text: &str, score: f32) -> Hit {
        Hit {
            chunk: Chunk {
                id: id.into(),
                doc_id: doc.into(),
                source: Source::new(SourceKind::File, format!("/{doc}.md")),
                text: text.into(),
                ordinal,
                span: Span {
                    start: 0,
                    end: text.len(),
                },
                parent_id: None,
                metadata: Metadata::new(),
                content_hash: id.into(),
            },
            score,
            retriever: "test".into(),
            rank: 1,
        }
    }

    fn builder(max: usize) -> ContextBuilder {
        ContextBuilder::new(max).tokenizer(Arc::new(WhitespaceTokenizer))
    }

    #[test]
    fn numbers_passages_and_builds_citations() {
        let ctx = builder(1000).build(vec![
            hit("a", "d1", 0, "alpha", 0.9),
            hit("b", "d2", 0, "beta", 0.5),
        ]);
        assert!(ctx.text.starts_with("[1] /d1.md\nalpha"));
        assert!(ctx.text.contains("[2] /d2.md\nbeta"));
        assert_eq!(ctx.citations[1].chunk_id, "b");
        assert_eq!(ctx.citations[1].document_id, "d2");
        assert!(!ctx.is_empty());
    }

    #[test]
    fn drops_duplicate_ids_and_identical_text() {
        let ctx = builder(1000).build(vec![
            hit("a", "d1", 0, "same words", 0.9),
            hit("a", "d1", 0, "same words", 0.9),
            hit("b", "d2", 0, "  same words ", 0.8),
            hit("c", "d2", 1, "different", 0.7),
        ]);
        assert_eq!(ctx.hits.len(), 2);
    }

    #[test]
    fn respects_budget_but_skips_oversized_for_smaller_ones() {
        // each passage costs its words plus 2 header tokens ("[n]" and the uri)
        let ctx = builder(8).build(vec![
            hit("a", "d1", 0, "one two three", 0.9),
            hit("b", "d2", 0, "one two three four five six seven", 0.8),
            hit("c", "d3", 0, "tiny", 0.7),
        ]);
        let ids: Vec<_> = ctx.hits.iter().map(|h| h.chunk.id.as_str()).collect();
        assert_eq!(ids, ["a", "c"]);
        assert!(ctx.token_count <= 8 + 2); // separators between passages are whitespace
    }

    #[test]
    fn zero_budget_gives_empty_context() {
        assert!(
            builder(0)
                .build(vec![hit("a", "d", 0, "x", 1.0)])
                .is_empty()
        );
    }

    #[test]
    fn document_order_groups_and_sorts_by_position() {
        let ctx = builder(1000).order(ContextOrder::Document).build(vec![
            hit("a2", "a", 2, "a two", 0.9),
            hit("b0", "b", 0, "b zero", 0.8),
            hit("a0", "a", 0, "a zero", 0.7),
        ]);
        let ids: Vec<_> = ctx.hits.iter().map(|h| h.chunk.id.as_str()).collect();
        assert_eq!(ids, ["a0", "a2", "b0"]);
        assert_eq!(ctx.citations[0].index, 1);
    }

    #[test]
    fn section_path_appears_in_header_and_citation() {
        let mut h = hit("a", "d", 0, "text", 0.9);
        h.chunk
            .metadata
            .insert("section_path".into(), json!("Guide > Setup"));
        let ctx = builder(100).build(vec![h]);
        assert!(ctx.text.starts_with("[1] /d.md > Guide > Setup\n"));
        assert_eq!(ctx.citations[0].section.as_deref(), Some("Guide > Setup"));
    }
}
