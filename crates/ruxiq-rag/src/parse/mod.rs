//! Turning raw bytes (HTML, PDF, DOCX, CSV, ...) into clean text for chunking.

mod data;
#[cfg(feature = "docx")]
mod docx;
#[cfg(feature = "html")]
mod html;
#[cfg(feature = "pdf")]
mod pdf;

pub use data::{CsvParser, JsonParser};
#[cfg(feature = "docx")]
pub use docx::DocxParser;
#[cfg(feature = "html")]
pub use html::HtmlParser;
#[cfg(feature = "web")]
pub use html::extract_links;
#[cfg(feature = "pdf")]
pub use pdf::PdfParser;

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{RagError, Result};
use crate::model::Metadata;

/// Reserved metadata key: byte offsets in the parsed text at which each page
/// starts. The chunkers turn it into a per-chunk `page` number.
pub const PAGE_OFFSETS_KEY: &str = "page_offsets";

/// Text extracted from a file, ready to become a [`Document`](crate::model::Document).
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    /// The text.
    pub text: String,
    /// Mime type of `text`: `text/markdown` when headings/lists were preserved.
    pub mime: String,
    /// What the parser learned (title, pages, …).
    pub metadata: Metadata,
}

impl Parsed {
    /// Plain text.
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            mime: "text/plain".into(),
            metadata: Metadata::new(),
        }
    }

    /// Markdown.
    pub fn markdown(text: impl Into<String>) -> Self {
        Self {
            mime: "text/markdown".into(),
            ..Self::plain(text)
        }
    }
}

/// Extracts text from one file format. Parsing is CPU bound and synchronous;
/// use [`parse_blocking`] from async code.
///
/// Implementors must return [`RagError::Parse`] for malformed or unsupported input rather
/// than panicking, set `mime` to the format of the extracted text (`text/markdown` when structure is kept), and be
/// deterministic. No method has a default.
///
/// Check an implementation with `ruxiq_testkit::conformance::parser`.
pub trait Parser: Send + Sync {
    /// Names the parser in errors.
    fn name(&self) -> &str;

    /// Extracts the text of a file.
    fn parse(&self, bytes: &[u8]) -> Result<Parsed>;
}

/// Runs a parser on the blocking thread pool.
pub async fn parse_blocking(parser: Arc<dyn Parser>, bytes: Vec<u8>) -> Result<Parsed> {
    tokio::task::spawn_blocking(move || parser.parse(&bytes))
        .await
        .map_err(|e| RagError::Parse(format!("parser task failed: {e}")))?
}

/// UTF-8 text, with an optional leading BOM removed.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextParser {
    markdown: bool,
}

impl TextParser {
    /// Reads text as plain text.
    pub fn plain() -> Self {
        Self { markdown: false }
    }

    /// Reads text as markdown.
    pub fn markdown() -> Self {
        Self { markdown: true }
    }
}

impl Parser for TextParser {
    fn name(&self) -> &str {
        "text"
    }

    fn parse(&self, bytes: &[u8]) -> Result<Parsed> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| RagError::Parse("content is not valid UTF-8".into()))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        Ok(if self.markdown {
            Parsed::markdown(text)
        } else {
            Parsed::plain(text)
        })
    }
}

/// Maps file extensions and mime types to parsers.
#[derive(Clone)]
pub struct ParserRegistry {
    by_extension: HashMap<String, Arc<dyn Parser>>,
    by_mime: HashMap<String, Arc<dyn Parser>>,
}

impl ParserRegistry {
    /// No parsers.
    pub fn empty() -> Self {
        Self {
            by_extension: HashMap::new(),
            by_mime: HashMap::new(),
        }
    }

    /// Everything compiled in: markdown/text, CSV, JSON and, per feature, HTML, PDF and DOCX.
    pub fn with_defaults() -> Self {
        let mut r = Self::empty();
        let markdown: Arc<dyn Parser> = Arc::new(TextParser::markdown());
        r.register(&["md", "markdown"], &["text/markdown"], markdown);
        r.register(&["csv"], &["text/csv"], Arc::new(CsvParser::default()));
        r.register(
            &["json", "jsonl"],
            &["application/json"],
            Arc::new(JsonParser),
        );
        #[cfg(feature = "html")]
        r.register(
            &["html", "htm", "xhtml"],
            &["text/html", "application/xhtml+xml"],
            Arc::new(HtmlParser),
        );
        #[cfg(feature = "pdf")]
        r.register(&["pdf"], &["application/pdf"], Arc::new(PdfParser));
        #[cfg(feature = "docx")]
        r.register(
            &["docx"],
            &["application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
            Arc::new(DocxParser),
        );
        r
    }

    /// Uses `parser` for these extensions and media types.
    pub fn register(&mut self, extensions: &[&str], mimes: &[&str], parser: Arc<dyn Parser>) {
        for e in extensions {
            self.by_extension.insert(e.to_lowercase(), parser.clone());
        }
        for m in mimes {
            self.by_mime.insert(m.to_lowercase(), parser.clone());
        }
    }

    /// Every extension with a registered parser.
    pub fn extensions(&self) -> Vec<String> {
        self.by_extension.keys().cloned().collect()
    }

    /// The parser for a file extension.
    pub fn for_extension(&self, extension: &str) -> Option<Arc<dyn Parser>> {
        self.by_extension
            .get(&extension.trim_start_matches('.').to_lowercase())
            .cloned()
    }

    /// Accepts a `Content-Type` header value, ignoring parameters like `; charset=utf-8`.
    pub fn for_mime(&self, mime: &str) -> Option<Arc<dyn Parser>> {
        let essence = mime
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        self.by_mime.get(&essence).cloned()
    }
}

impl Default for ParserRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_parser_strips_bom_and_rejects_binary() {
        let p = TextParser::plain();
        assert_eq!(p.parse("\u{feff}hello".as_bytes()).unwrap().text, "hello");
        assert!(matches!(
            p.parse(&[0xff, 0xfe, 0x00]),
            Err(RagError::Parse(_))
        ));
        assert_eq!(
            TextParser::markdown().parse(b"# t").unwrap().mime,
            "text/markdown"
        );
    }

    #[test]
    fn registry_resolves_extensions_and_mimes_case_insensitively() {
        let r = ParserRegistry::with_defaults();
        assert!(r.for_extension("CSV").is_some());
        assert!(r.for_extension(".json").is_some());
        assert!(r.for_extension("exe").is_none());
        assert!(r.for_mime("Text/CSV; charset=utf-8").is_some());
        assert!(r.for_mime("image/png").is_none());
        assert!(ParserRegistry::empty().for_extension("csv").is_none());
    }
}
