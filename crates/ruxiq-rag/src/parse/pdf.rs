use std::panic::{AssertUnwindSafe, catch_unwind};

use serde_json::json;

use super::{PAGE_OFFSETS_KEY, Parsed, Parser};
use crate::error::{RagError, Result};

/// Extracts the text layer of a PDF page by page and records where each page
/// starts, so chunks can report the page they came from.
///
/// Scanned PDFs without a text layer have nothing to extract and are reported
/// as an error: OCR is not performed.
#[derive(Debug, Clone, Default)]
pub struct PdfParser;

impl Parser for PdfParser {
    fn name(&self) -> &str {
        "pdf"
    }

    fn parse(&self, bytes: &[u8]) -> Result<Parsed> {
        // the extraction library can panic on malformed files; a bad upload must not kill the worker
        let pages = catch_unwind(AssertUnwindSafe(|| {
            pdf_extract::extract_text_from_mem_by_pages(bytes)
        }))
        .map_err(|_| RagError::Parse("pdf extraction crashed on malformed input".into()))?
        .map_err(|e| RagError::Parse(format!("pdf: {e}")))?;

        let mut text = String::new();
        let mut offsets = Vec::with_capacity(pages.len());
        for page in &pages {
            let page = page.trim();
            if page.is_empty() {
                continue;
            }
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            offsets.push(text.len());
            text.push_str(page);
        }
        if text.is_empty() {
            return Err(RagError::Parse(
                "pdf has no extractable text (scanned document? OCR is not supported)".into(),
            ));
        }

        let mut parsed = Parsed::plain(text);
        parsed.metadata.insert("pages".into(), pages.len().into());
        parsed
            .metadata
            .insert(PAGE_OFFSETS_KEY.into(), json!(offsets));
        Ok(parsed)
    }
}
