use std::io::{Cursor, Read};

use quick_xml::Reader;
use quick_xml::events::Event;

use super::{Parsed, Parser};
use crate::error::{RagError, Result};

const MAX_XML_BYTES: u64 = 64 * 1024 * 1024;

/// Reads the body of a Word document: headings become markdown headings,
/// list paragraphs `- ` items, and table cells are joined with ` | `.
#[derive(Debug, Clone, Default)]
pub struct DocxParser;

fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn heading_level(style: &str) -> Option<usize> {
    let lower = style.to_lowercase();
    if lower == "title" {
        return Some(1);
    }
    lower
        .strip_prefix("heading")
        .and_then(|n| n.trim().parse::<usize>().ok())
        .filter(|n| (1..=6).contains(n))
}

/// Resolves the entity reference `&name;` (predefined entities and character references).
fn entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let digits = name.strip_prefix('#')?;
            let code = match digits.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => digits.parse().ok()?,
            };
            char::from_u32(code)
        }
    }
}

#[derive(Default)]
struct Paragraph {
    text: String,
    heading: Option<usize>,
    list: bool,
}

impl Parser for DocxParser {
    fn name(&self) -> &str {
        "docx"
    }

    fn parse(&self, bytes: &[u8]) -> Result<Parsed> {
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
            .map_err(|e| RagError::Parse(format!("docx is not a valid zip archive: {e}")))?;
        let entry = archive
            .by_name("word/document.xml")
            .map_err(|_| RagError::Parse("docx has no word/document.xml".into()))?;
        if entry.size() > MAX_XML_BYTES {
            return Err(RagError::Parse("docx body is too large".into()));
        }
        let mut xml = Vec::new();
        entry
            .take(MAX_XML_BYTES)
            .read_to_end(&mut xml)
            .map_err(|e| RagError::Parse(format!("reading docx body: {e}")))?;

        let mut reader = Reader::from_reader(xml.as_slice());
        let mut buf = Vec::new();
        let mut blocks: Vec<(bool, String)> = Vec::new(); // (is_list_item, text)
        let mut current: Option<Paragraph> = None;
        let mut in_text = false;
        let mut in_cell = false;
        let mut row: Vec<String> = Vec::new();
        let mut title: Option<String> = None;

        loop {
            match reader
                .read_event_into(&mut buf)
                .map_err(|e| RagError::Parse(format!("docx xml: {e}")))?
            {
                Event::Start(e) | Event::Empty(e) => {
                    let name = e.name();
                    match local(name.as_ref()) {
                        "p" => current = Some(Paragraph::default()),
                        "t" => in_text = true,
                        "tab" => {
                            if let Some(p) = &mut current {
                                p.text.push('\t');
                            }
                        }
                        "br" | "cr" => {
                            if let Some(p) = &mut current {
                                p.text.push('\n');
                            }
                        }
                        "numPr" => {
                            if let Some(p) = &mut current {
                                p.list = true;
                            }
                        }
                        "pStyle" => {
                            let style = e
                                .attributes()
                                .flatten()
                                .find(|a| local(a.key.as_ref()) == "val")
                                .map(|a| a.value.into_owned());
                            if let (Some(p), Some(style)) = (&mut current, style) {
                                p.heading = heading_level(&style);
                                if style.eq_ignore_ascii_case("title") {
                                    p.heading = Some(1);
                                }
                            }
                        }
                        "tc" => in_cell = true,
                        _ => {}
                    }
                }
                Event::Text(t) if in_text => {
                    if let Some(p) = &mut current {
                        p.text.push_str(t.as_ref());
                    }
                }
                Event::GeneralRef(r) if in_text => {
                    if let (Some(p), Some(c)) = (&mut current, entity(r.as_ref())) {
                        p.text.push(c);
                    }
                }
                Event::End(e) => {
                    let name = e.name();
                    match local(name.as_ref()) {
                        "t" => in_text = false,
                        "p" => {
                            if let Some(p) = current.take() {
                                let text = p.text.trim().to_owned();
                                if in_cell {
                                    if !text.is_empty() {
                                        row.push(text);
                                    }
                                } else if !text.is_empty() {
                                    if title.is_none() && p.heading == Some(1) {
                                        title = Some(text.clone());
                                    }
                                    match (p.heading, p.list) {
                                        (Some(level), _) => blocks
                                            .push((false, format!("{} {text}", "#".repeat(level)))),
                                        (None, true) => blocks.push((true, format!("- {text}"))),
                                        (None, false) => blocks.push((false, text)),
                                    }
                                }
                            }
                        }
                        "tc" => in_cell = false,
                        "tr" => {
                            if !row.is_empty() {
                                blocks.push((false, row.join(" | ")));
                            }
                            row.clear();
                        }
                        _ => {}
                    }
                }
                Event::Eof => break,
                _ => {}
            }
            buf.clear();
        }

        let mut text = String::new();
        let mut prev_list = false;
        for (i, (is_list, block)) in blocks.into_iter().enumerate() {
            if i > 0 {
                text.push_str(if is_list && prev_list { "\n" } else { "\n\n" });
            }
            text.push_str(&block);
            prev_list = is_list;
        }
        let mut parsed = Parsed::markdown(text);
        if let Some(title) = title {
            parsed.metadata.insert("title".into(), title.into());
        }
        Ok(parsed)
    }
}
