use scraper::node::Node;
use scraper::{ElementRef, Html, Selector};

use super::{Parsed, Parser};
use crate::error::Result;

const SKIPPED: &[&str] = &[
    "script", "style", "noscript", "template", "svg", "iframe", "head", "nav", "footer", "aside",
    "form", "button", "select", "canvas",
];
const BLOCKS: &[&str] = &[
    "p",
    "div",
    "section",
    "article",
    "main",
    "ul",
    "ol",
    "table",
    "tr",
    "blockquote",
    "figure",
    "dl",
    "dt",
    "dd",
    "details",
    "summary",
    "address",
    "fieldset",
    "hr",
    "br",
    "body",
];

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Block,
    Item,
}

/// Converts HTML to markdown-flavoured text: headings become `#` lines, list
/// items `- ` lines, code blocks fences, and boilerplate (navigation, footers,
/// scripts, forms) is dropped. Output is `text/markdown`, so it pairs with
/// the markdown-aware chunker.
#[derive(Debug, Clone, Default)]
pub struct HtmlParser;

struct Builder {
    blocks: Vec<(Kind, String)>,
    inline: String,
}

impl Builder {
    fn flush(&mut self, kind: Kind, prefix: &str) {
        let text = self.inline.split_whitespace().collect::<Vec<_>>().join(" ");
        self.inline.clear();
        if !text.is_empty() {
            self.blocks.push((kind, format!("{prefix}{text}")));
        }
    }

    fn text(&mut self, raw: &str) {
        let starts = raw.starts_with(char::is_whitespace);
        let ends = raw.ends_with(char::is_whitespace);
        let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            if !self.inline.is_empty() && !self.inline.ends_with(' ') {
                self.inline.push(' ');
            }
            return;
        }
        if starts && !self.inline.is_empty() && !self.inline.ends_with(' ') {
            self.inline.push(' ');
        }
        self.inline.push_str(&collapsed);
        if ends {
            self.inline.push(' ');
        }
    }

    fn walk(&mut self, el: ElementRef<'_>) {
        let name = el.value().name();
        if SKIPPED.contains(&name) {
            return;
        }
        match name {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                self.flush(Kind::Block, "");
                self.children(el);
                let level = name[1..].parse::<usize>().unwrap_or(1);
                self.flush(Kind::Block, &format!("{} ", "#".repeat(level)));
            }
            "li" => {
                self.flush(Kind::Block, "");
                self.children(el);
                self.flush(Kind::Item, "- ");
            }
            "pre" => {
                self.flush(Kind::Block, "");
                let code: String = el.text().collect();
                let code = code.trim_matches('\n');
                if !code.trim().is_empty() {
                    self.blocks.push((Kind::Block, format!("```\n{code}\n```")));
                }
            }
            "td" | "th" => {
                self.children(el);
                self.text(" | ");
            }
            "tr" => {
                self.flush(Kind::Block, "");
                self.children(el);
                let row = self.inline.trim().trim_end_matches('|').trim().to_owned();
                self.inline = row;
                self.flush(Kind::Block, "");
            }
            "br" => self.flush(Kind::Block, ""),
            n if BLOCKS.contains(&n) => {
                self.flush(Kind::Block, "");
                self.children(el);
                self.flush(Kind::Block, "");
            }
            _ => self.children(el),
        }
    }

    fn children(&mut self, el: ElementRef<'_>) {
        for child in el.children() {
            match child.value() {
                Node::Text(t) => self.text(t),
                Node::Element(_) => {
                    if let Some(e) = ElementRef::wrap(child) {
                        self.walk(e);
                    }
                }
                _ => {}
            }
        }
    }

    fn finish(mut self) -> String {
        self.flush(Kind::Block, "");
        let mut out = String::new();
        let mut prev: Option<Kind> = None;
        for (kind, text) in self.blocks {
            if let Some(p) = prev {
                out.push_str(if p == Kind::Item && kind == Kind::Item {
                    "\n"
                } else {
                    "\n\n"
                });
            }
            out.push_str(&text);
            prev = Some(kind);
        }
        out
    }
}

fn first_text(doc: &Html, selector: &str) -> Option<String> {
    let sel = Selector::parse(selector).ok()?;
    let t = doc.select(&sel).next()?.text().collect::<String>();
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    (!t.is_empty()).then_some(t)
}

impl Parser for HtmlParser {
    fn name(&self) -> &str {
        "html"
    }

    fn parse(&self, bytes: &[u8]) -> Result<Parsed> {
        let source = String::from_utf8_lossy(bytes);
        let source = source.strip_prefix('\u{feff}').unwrap_or(&source);
        let doc = Html::parse_document(source);

        let mut builder = Builder {
            blocks: vec![],
            inline: String::new(),
        };
        let body = Selector::parse("body")
            .ok()
            .and_then(|s| doc.select(&s).next());
        builder.walk(body.unwrap_or_else(|| doc.root_element()));

        let mut parsed = Parsed::markdown(builder.finish());
        if let Some(title) = first_text(&doc, "title") {
            parsed.metadata.insert("title".into(), title.into());
        }
        if let Some(lang) = doc.root_element().value().attr("lang") {
            parsed.metadata.insert("language".into(), lang.into());
        }
        if let Some(sel) = Selector::parse(r#"meta[name="description"]"#).ok()
            && let Some(m) = doc
                .select(&sel)
                .next()
                .and_then(|m| m.value().attr("content"))
        {
            parsed
                .metadata
                .insert("description".into(), m.trim().into());
        }
        Ok(parsed)
    }
}

/// Absolute `http(s)` links in `html`, resolved against `base`, without
/// fragments and without `rel="nofollow"` links. Order of appearance, deduplicated.
#[cfg(feature = "web")]
pub fn extract_links(html: &str, base: &url::Url) -> Vec<url::Url> {
    let doc = Html::parse_document(html);
    let Ok(sel) = Selector::parse("a[href]") else {
        return vec![];
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for a in doc.select(&sel) {
        if a.value()
            .attr("rel")
            .is_some_and(|r| r.to_lowercase().contains("nofollow"))
        {
            continue;
        }
        let Some(href) = a.value().attr("href") else {
            continue;
        };
        let Ok(mut link) = base.join(href.trim()) else {
            continue;
        };
        if !matches!(link.scheme(), "http" | "https") {
            continue;
        }
        link.set_fragment(None);
        if seen.insert(link.to_string()) {
            out.push(link);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn md(html: &str) -> String {
        HtmlParser.parse(html.as_bytes()).unwrap().text
    }

    #[test]
    fn headings_paragraphs_and_lists_become_markdown() {
        let out = md(
            "<html><body><h1>Guide</h1><p>Intro   text\n here.</p><h2>Steps</h2><ul><li>one</li><li>two <b>bold</b></li></ul></body></html>",
        );
        assert_eq!(
            out,
            "# Guide\n\nIntro text here.\n\n## Steps\n\n- one\n- two bold"
        );
    }

    #[test]
    fn boilerplate_and_scripts_are_dropped() {
        let out = md(
            "<body><nav>Home | About</nav><script>alert(1)</script><style>p{}</style><main><p>Real content</p></main><footer>(c) 2024</footer><form><input></form></body>",
        );
        assert_eq!(out, "Real content");
    }

    #[test]
    fn inline_elements_keep_words_apart_and_together() {
        assert_eq!(md("<p>one<em>two</em> three</p>"), "onetwo three");
        assert_eq!(
            md("<p>a <a href='/x'>link</a>, then text</p>"),
            "a link, then text"
        );
    }

    #[test]
    fn code_blocks_keep_their_whitespace() {
        let out = md("<p>Run:</p><pre><code>fn main() {\n    println!();\n}</code></pre>");
        assert_eq!(out, "Run:\n\n```\nfn main() {\n    println!();\n}\n```");
    }

    #[test]
    fn tables_become_rows_and_br_splits_lines() {
        assert_eq!(
            md("<table><tr><th>Name</th><th>Age</th></tr><tr><td>Ada</td><td>36</td></tr></table>"),
            "Name | Age\n\nAda | 36"
        );
        assert_eq!(md("<p>line one<br>line two</p>"), "line one\n\nline two");
    }

    #[test]
    fn metadata_is_extracted_and_fragments_without_body_work() {
        let p = HtmlParser
            .parse(br#"<html lang="en"><head><title> My  Page </title><meta name="description" content=" About things "></head><body><p>x</p></body></html>"#)
            .unwrap();
        assert_eq!(p.metadata["title"], "My Page");
        assert_eq!(p.metadata["language"], "en");
        assert_eq!(p.metadata["description"], "About things");
        assert_eq!(p.mime, "text/markdown");
        assert_eq!(md("just <b>text</b>"), "just text");
        assert_eq!(md(""), "");
    }

    #[test]
    fn heading_inside_a_link_or_div_is_still_a_heading() {
        assert_eq!(
            md("<div><a href='/'><h3>Title</h3></a><p>body</p></div>"),
            "### Title\n\nbody"
        );
    }

    #[cfg(feature = "web")]
    #[test]
    fn links_are_resolved_filtered_and_deduplicated() {
        let base = url::Url::parse("https://example.com/docs/index.html").unwrap();
        let html = r##"<a href="a.html">1</a><a href="/b#frag">2</a><a href="b">dup</a><a href="mailto:x@y">m</a>
            <a href="javascript:void(0)">j</a><a href="https://other.org/x" rel="nofollow">n</a>
            <a href="https://other.org/y">o</a><a href="#top">t</a><a>none</a>"##;
        let links: Vec<String> = extract_links(html, &base)
            .iter()
            .map(|u| u.to_string())
            .collect();
        assert_eq!(
            links,
            [
                "https://example.com/docs/a.html",
                "https://example.com/b",
                "https://example.com/docs/b",
                "https://other.org/y",
                "https://example.com/docs/index.html",
            ]
        );
    }
}
