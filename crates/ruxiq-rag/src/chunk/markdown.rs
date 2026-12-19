use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use super::{Chunker, RecursiveChunker, assemble};
use crate::error::Result;
use crate::model::{Chunk, Document, Metadata, Span};
use crate::tokenizer::Tokenizer;

/// Splits markdown at headings so chunks never straddle sections, records the
/// heading trail in `section_path` metadata, and falls back to recursive
/// splitting inside sections that exceed the budget.
#[derive(Clone)]
pub struct MarkdownChunker {
    inner: RecursiveChunker,
}

impl MarkdownChunker {
    /// Chunks of at most `max_tokens`, overlapping by `overlap_tokens` inside long sections.
    pub fn new(max_tokens: usize, overlap_tokens: usize) -> Result<Self> {
        Ok(Self {
            inner: RecursiveChunker::new(max_tokens, overlap_tokens)?,
        })
    }

    /// Counts tokens with `tokenizer`.
    pub fn with_tokenizer(self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        Self {
            inner: self.inner.with_tokenizer(tokenizer),
        }
    }
}

struct Section {
    path: String,
    span: Span,
}

/// `Some((level, title))` for an ATX heading line.
fn heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_end();
    let level = trimmed.chars().take_while(|&c| c == '#').count();
    if !(1..=6).contains(&level) {
        return None;
    }
    let rest = &trimmed[level..];
    rest.starts_with(' ')
        .then(|| (level, rest.trim().trim_end_matches('#').trim()))
}

fn sections(content: &str) -> Vec<Section> {
    let mut sections: Vec<Section> = Vec::new();
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut fence: Option<&str> = None;
    let mut start = 0;
    let mut path = String::new();
    let mut offset = 0;

    for line in content.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let marker = ["```", "~~~"].into_iter().find(|m| trimmed.starts_with(m));
        match (fence, marker) {
            (None, Some(m)) => fence = Some(m),
            (Some(open), Some(m)) if open == m => fence = None,
            _ => {}
        }
        if fence.is_none()
            && marker.is_none()
            && let Some((level, title)) = heading(line)
        {
            if offset > start {
                sections.push(Section {
                    path: path.clone(),
                    span: Span { start, end: offset },
                });
            }
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, title.to_owned()));
            path = stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            start = offset;
        }
        offset += line.len();
    }
    if offset > start {
        sections.push(Section {
            path,
            span: Span { start, end: offset },
        });
    }
    sections
}

#[async_trait]
impl Chunker for MarkdownChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        let mut parts = Vec::new();
        for section in sections(&doc.content) {
            let text = &doc.content[section.span.start..section.span.end];
            for span in self.inner.split(text, section.span.start) {
                let mut meta = Metadata::new();
                if !section.path.is_empty() {
                    meta.insert("section_path".into(), json!(section.path));
                }
                parts.push((span, meta));
            }
        }
        Ok(assemble(doc, parts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Source, SourceKind};
    use crate::tokenizer::WhitespaceTokenizer;

    fn doc(text: &str) -> Document {
        Document::new(Source::new(SourceKind::Memory, "t"), text).mime("text/markdown")
    }

    fn chunker(max: usize) -> MarkdownChunker {
        MarkdownChunker::new(max, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer))
    }

    #[tokio::test]
    async fn splits_on_headings_and_tracks_section_path() {
        let md = "intro text\n\n# A\nalpha\n\n## B\nbeta\n\n# C\ngamma\n";
        let chunks = chunker(100).chunk(&doc(md)).await.unwrap();
        let paths: Vec<_> = chunks
            .iter()
            .map(|c| c.metadata.get("section_path").and_then(|v| v.as_str()))
            .collect();
        assert_eq!(paths, [None, Some("A"), Some("A > B"), Some("C")]);
        assert!(chunks[1].text.starts_with("# A"));
    }

    #[tokio::test]
    async fn ignores_headings_inside_code_fences() {
        let md = "# Real\n```\n# not a heading\n```\ntext\n";
        let chunks = chunker(100).chunk(&doc(md)).await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].text.contains("# not a heading"));
    }

    #[tokio::test]
    async fn long_sections_are_split_but_keep_their_path() {
        let body = (0..50)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let md = format!("# Big\n{body}\n");
        let chunks = chunker(10).chunk(&doc(&md)).await.unwrap();
        assert!(chunks.len() > 3);
        assert!(chunks.iter().all(|c| c.metadata["section_path"] == "Big"));
        for c in &chunks {
            assert_eq!(&md[c.span.start..c.span.end], c.text);
        }
    }

    #[tokio::test]
    async fn sibling_heading_replaces_previous_at_same_level() {
        let md = "# A\n## B\nx\n## C\ny\n";
        let chunks = chunker(100).chunk(&doc(md)).await.unwrap();
        let paths: Vec<_> = chunks
            .iter()
            .map(|c| c.metadata["section_path"].as_str().unwrap())
            .collect();
        assert_eq!(paths, ["A", "A > B", "A > C"]);
    }

    #[test]
    fn heading_parser_requires_space_and_valid_level() {
        assert_eq!(heading("## Title ##"), Some((2, "Title")));
        assert_eq!(heading("#NoSpace"), None);
        assert_eq!(heading("####### seven"), None);
        assert_eq!(heading("text"), None);
    }
}
