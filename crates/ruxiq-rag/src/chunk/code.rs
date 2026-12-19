use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use tree_sitter::{Language, Node, Parser};

use super::{Chunker, RecursiveChunker, assemble};
use crate::error::{RagError, Result};
use crate::model::{Chunk, Document, Metadata, Span};
use crate::tokenizer::Tokenizer;

struct Lang {
    name: &'static str,
    language: Language,
    /// Node kinds whose body holds members worth chunking separately when the whole is too large.
    containers: &'static [&'static str],
    /// Node kinds that merely wrap a definition (decorators, `export`).
    wrappers: &'static [&'static str],
}

fn language_for(extension: &str) -> Option<Lang> {
    Some(match extension {
        "rs" => Lang {
            name: "rust",
            language: tree_sitter_rust::LANGUAGE.into(),
            containers: &["impl_item", "trait_item", "mod_item"],
            wrappers: &[],
        },
        "py" => Lang {
            name: "python",
            language: tree_sitter_python::LANGUAGE.into(),
            containers: &["class_definition"],
            wrappers: &["decorated_definition"],
        },
        "js" | "mjs" | "cjs" | "jsx" => Lang {
            name: "javascript",
            language: tree_sitter_javascript::LANGUAGE.into(),
            containers: &["class_declaration"],
            wrappers: &["export_statement"],
        },
        _ => return None,
    })
}

/// A contiguous piece of source with the symbol it defines (if any).
struct Unit {
    span: Span,
    symbol: Option<String>,
    kind: String,
}

fn text<'a>(node: Node<'_>, src: &'a str) -> &'a str {
    &src[node.start_byte()..node.end_byte()]
}

fn is_comment_like(node: Node<'_>) -> bool {
    node.kind().contains("comment") || node.kind() == "attribute_item"
}

/// The definition inside decorators / `export`.
fn unwrap<'t>(node: Node<'t>, lang: &Lang) -> Node<'t> {
    if lang.wrappers.contains(&node.kind()) {
        node.child_by_field_name("definition")
            .or_else(|| node.child_by_field_name("declaration"))
            .unwrap_or(node)
    } else {
        node
    }
}

fn symbol_of(node: Node<'_>, src: &str, lang: &Lang) -> Option<String> {
    let inner = unwrap(node, lang);
    if inner.kind() == "impl_item" {
        let ty = inner.child_by_field_name("type").map(|t| text(t, src))?;
        return Some(match inner.child_by_field_name("trait") {
            Some(tr) => format!("{} for {ty}", text(tr, src)),
            None => ty.to_owned(),
        });
    }
    if let Some(name) = inner.child_by_field_name("name") {
        return Some(text(name, src).to_owned());
    }
    // `const f = () => {}` and friends
    if matches!(inner.kind(), "lexical_declaration" | "variable_declaration") {
        let mut cursor = inner.walk();
        return inner.named_children(&mut cursor).find_map(|d| {
            d.child_by_field_name("name")
                .map(|n| text(n, src).to_owned())
        });
    }
    None
}

impl Lang {
    /// Units for the children of `parent`, attaching directly preceding comments
    /// and attributes to the item they document.
    fn units(
        &self,
        parent: Node<'_>,
        src: &str,
        path: &[String],
        out: &mut Vec<Unit>,
        max: &dyn Fn(Span) -> bool,
    ) {
        let mut cursor = parent.walk();
        let mut pending: Option<(usize, usize)> = None; // (start, end) of a comment run
        for child in parent.named_children(&mut cursor) {
            if is_comment_like(child) {
                pending = match pending {
                    // a blank line ends the run: what came before stands alone
                    Some((start, end))
                        if src[end..child.start_byte()].matches('\n').count() > 1 =>
                    {
                        out.push(Unit {
                            span: Span { start, end },
                            symbol: None,
                            kind: "comment".into(),
                        });
                        Some((child.start_byte(), child.end_byte()))
                    }
                    Some((start, _)) => Some((start, child.end_byte())),
                    None => Some((child.start_byte(), child.end_byte())),
                };
                continue;
            }
            let mut start = child.start_byte();
            if let Some((c_start, c_end)) = pending.take() {
                if src[c_end..child.start_byte()].matches('\n').count() <= 1 {
                    start = c_start;
                } else {
                    out.push(Unit {
                        span: Span {
                            start: c_start,
                            end: c_end,
                        },
                        symbol: None,
                        kind: "comment".into(),
                    });
                }
            }
            let span = Span {
                start,
                end: child.end_byte(),
            };
            let name = symbol_of(child, src, self);
            let full = name.as_ref().map(|n| {
                let mut p = path.to_vec();
                p.push(n.clone());
                p.join("::")
            });
            let inner = unwrap(child, self);
            let kind = inner.kind().to_owned();

            // oversized containers are opened up so their members become units
            if self.containers.contains(&inner.kind())
                && !max(span)
                && let Some(body) = inner.child_by_field_name("body")
            {
                let mut inner_path = path.to_vec();
                inner_path.extend(name.clone());
                self.units(body, src, &inner_path, out, max);
                continue;
            }
            out.push(Unit {
                span,
                symbol: full,
                kind,
            });
        }
        if let Some((start, end)) = pending {
            out.push(Unit {
                span: Span { start, end },
                symbol: None,
                kind: "comment".into(),
            });
        }
    }
}

/// Chunks source code along its syntax tree so functions and classes stay whole.
///
/// Supports Rust, Python and JavaScript (by file extension); other files fall
/// back to recursive text splitting. Small neighbouring items (imports,
/// one-liners) are merged up to the token budget. When an oversized `impl`,
/// `trait`, `mod` or class is opened up, its members become chunks tagged with
/// a qualified `symbol` such as `Parser::parse`; the container's own header
/// line is not repeated in each member. Items too large even on their own are
/// split as text. Chunk metadata: `language`, `symbol` (or `symbols` for merged
/// items) and `kind`.
#[derive(Clone)]
pub struct CodeChunker {
    max_tokens: usize,
    fallback: RecursiveChunker,
    tokenizer: Arc<dyn Tokenizer>,
}

impl CodeChunker {
    /// Chunks of at most `max_tokens`, split at syntax boundaries.
    pub fn new(max_tokens: usize) -> Result<Self> {
        let fallback = RecursiveChunker::new(max_tokens, 0)?;
        Ok(Self {
            max_tokens,
            tokenizer: Arc::new(crate::tokenizer::ApproxTokenizer),
            fallback,
        })
    }

    /// Counts tokens with `tokenizer`.
    pub fn with_tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        self.fallback = self.fallback.with_tokenizer(tokenizer.clone());
        self.tokenizer = tokenizer;
        self
    }

    fn extension(doc: &Document) -> String {
        doc.metadata
            .get("extension")
            .and_then(|v| v.as_str())
            .map(str::to_lowercase)
            .or_else(|| {
                std::path::Path::new(&doc.source.uri)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_lowercase)
            })
            .unwrap_or_default()
    }

    fn split_syntax(&self, doc: &Document, lang: &Lang) -> Result<Vec<(Span, Metadata)>> {
        let mut parser = Parser::new();
        parser
            .set_language(&lang.language)
            .map_err(|e| RagError::Parse(format!("tree-sitter language: {e}")))?;
        let src = doc.content.as_str();
        let tree = parser
            .parse(src, None)
            .ok_or_else(|| RagError::Parse("tree-sitter produced no tree".into()))?;

        let fits = |span: Span| self.tokenizer.count(&src[span.start..span.end]) <= self.max_tokens;
        let mut units = Vec::new();
        lang.units(tree.root_node(), src, &[], &mut units, &fits);

        // merge neighbours while the combined slice still fits the budget
        let mut parts: Vec<(Span, Metadata)> = Vec::new();
        let mut group: Vec<&Unit> = Vec::new();
        let flush = |group: &mut Vec<&Unit>, parts: &mut Vec<(Span, Metadata)>| {
            let (Some(first), Some(last)) = (group.first(), group.last()) else {
                return;
            };
            let span = Span {
                start: first.span.start,
                end: last.span.end,
            };
            let mut meta = Metadata::new();
            meta.insert("language".into(), json!(lang.name));
            let symbols: Vec<&str> = group.iter().filter_map(|u| u.symbol.as_deref()).collect();
            match (group.len(), symbols.as_slice()) {
                (1, [one]) => {
                    meta.insert("symbol".into(), json!(one));
                    meta.insert("kind".into(), json!(first.kind));
                }
                (1, _) => {
                    meta.insert("kind".into(), json!(first.kind));
                }
                (_, []) => {}
                (_, many) => {
                    meta.insert("symbols".into(), json!(many));
                }
            }
            parts.push((span, meta));
            group.clear();
        };
        for unit in &units {
            let too_big = !fits(unit.span);
            if too_big {
                flush(&mut group, &mut parts);
                // one item bigger than the budget: split it as text, keeping its symbol
                for piece in self
                    .fallback
                    .split(&src[unit.span.start..unit.span.end], unit.span.start)
                {
                    let mut meta = Metadata::new();
                    meta.insert("language".into(), json!(lang.name));
                    meta.insert("kind".into(), json!(unit.kind));
                    if let Some(s) = &unit.symbol {
                        meta.insert("symbol".into(), json!(s));
                        meta.insert("partial".into(), json!(true));
                    }
                    parts.push((piece, meta));
                }
                continue;
            }
            let combined = group.first().map(|f| Span {
                start: f.span.start,
                end: unit.span.end,
            });
            if combined.is_some_and(|c| !fits(c)) {
                flush(&mut group, &mut parts);
            }
            group.push(unit);
        }
        flush(&mut group, &mut parts);
        Ok(parts)
    }
}

#[async_trait]
impl Chunker for CodeChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        let Some(lang) = language_for(&Self::extension(doc)) else {
            return self.fallback.chunk(doc).await;
        };
        match self.split_syntax(doc, &lang) {
            Ok(parts) if !parts.is_empty() => Ok(assemble(doc, parts)),
            // unparseable or empty: plain text splitting still produces something useful
            _ => self.fallback.chunk(doc).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Source, SourceKind};
    use crate::tokenizer::WhitespaceTokenizer;

    fn doc(name: &str, code: &str) -> Document {
        Document::new(Source::new(SourceKind::File, format!("/repo/{name}")), code)
    }

    fn chunker(max: usize) -> CodeChunker {
        CodeChunker::new(max)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer))
    }

    fn symbols(chunks: &[Chunk]) -> Vec<String> {
        chunks
            .iter()
            .map(|c| {
                c.metadata
                    .get("symbol")
                    .and_then(|s| s.as_str().map(str::to_owned))
                    .or_else(|| c.metadata.get("symbols").map(|s| s.to_string()))
                    .unwrap_or_else(|| "-".into())
            })
            .collect()
    }

    const RUST: &str = "use std::fmt;\nuse std::io;\n\n/// Adds two numbers.\n#[inline]\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\nstruct Point {\n    x: i32,\n    y: i32,\n}\n\nimpl Point {\n    fn new(x: i32, y: i32) -> Self {\n        Point { x, y }\n    }\n\n    fn norm(&self) -> i32 {\n        self.x.abs() + self.y.abs()\n    }\n}\n";

    #[tokio::test]
    async fn each_item_is_its_own_chunk_with_docs_attached() {
        let chunks = chunker(18).chunk(&doc("lib.rs", RUST)).await.unwrap();
        let add = chunks
            .iter()
            .find(|c| c.metadata.get("symbol") == Some(&json!("add")))
            .unwrap();
        assert!(
            add.text
                .starts_with("/// Adds two numbers.\n#[inline]\nfn add"),
            "{}",
            add.text
        );
        assert!(add.text.ends_with('}'));
        assert_eq!(add.metadata["language"], "rust");
        assert_eq!(add.metadata["kind"], "function_item");
        // nothing is lost: all chunk text comes straight from the source
        for c in &chunks {
            assert_eq!(&RUST[c.span.start..c.span.end], c.text);
        }
    }

    #[tokio::test]
    async fn big_budget_merges_everything_into_one_chunk() {
        let chunks = chunker(10_000).chunk(&doc("lib.rs", RUST)).await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].metadata["symbols"],
            json!(["add", "Point", "Point"])
        );
    }

    #[tokio::test]
    async fn oversized_impl_is_opened_into_qualified_methods() {
        let chunks = chunker(14).chunk(&doc("lib.rs", RUST)).await.unwrap();
        let syms = symbols(&chunks);
        assert!(syms.contains(&"Point::new".to_string()), "{syms:?}");
        assert!(syms.contains(&"Point::norm".to_string()), "{syms:?}");
        let norm = chunks
            .iter()
            .find(|c| c.metadata.get("symbol") == Some(&json!("Point::norm")))
            .unwrap();
        assert!(norm.text.starts_with("fn norm") && norm.text.ends_with('}'));
    }

    #[tokio::test]
    async fn a_function_larger_than_the_budget_is_split_but_keeps_its_symbol() {
        let body = (0..60)
            .map(|i| format!("    let v{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        let code = format!("fn huge() {{\n{body}\n}}\n");
        let chunks = chunker(20).chunk(&doc("a.rs", &code)).await.unwrap();
        assert!(chunks.len() > 2);
        assert!(
            chunks
                .iter()
                .all(|c| c.metadata["symbol"] == "huge" && c.metadata["partial"] == true)
        );
    }

    #[tokio::test]
    async fn a_blank_line_detaches_a_leading_comment() {
        let code = "// Copyright header\n\nfn main() {}\n";
        let chunks = chunker(3).chunk(&doc("m.rs", code)).await.unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "// Copyright header");
        assert_eq!(chunks[1].metadata["symbol"], "main");
    }

    #[tokio::test]
    async fn python_classes_decorators_and_methods() {
        let code = "import os\n\n@cache\ndef helper(x):\n    return x\n\nclass Repo:\n    def clone(self, url):\n        return url\n\n    def pull(self):\n        return 1\n";
        let chunks = chunker(6).chunk(&doc("repo.py", code)).await.unwrap();
        let syms = symbols(&chunks);
        assert!(syms.contains(&"helper".to_string()), "{syms:?}");
        assert!(syms.contains(&"Repo::clone".to_string()), "{syms:?}");
        assert!(syms.contains(&"Repo::pull".to_string()), "{syms:?}");
        let helper = chunks
            .iter()
            .find(|c| c.metadata.get("symbol") == Some(&json!("helper")))
            .unwrap();
        assert!(
            helper.text.starts_with("@cache"),
            "decorators stay with their function"
        );
        assert_eq!(helper.metadata["language"], "python");
    }

    #[tokio::test]
    async fn javascript_functions_exports_and_arrow_consts() {
        let code = "import x from 'y';\n\nexport function greet(name) {\n  return 'hi ' + name;\n}\n\nconst double = (n) => n * 2;\n\nclass Cart {\n  add(item) {\n    this.items.push(item);\n  }\n}\n";
        let chunks = chunker(9).chunk(&doc("app.js", code)).await.unwrap();
        let syms = symbols(&chunks);
        assert!(syms.contains(&"greet".to_string()), "{syms:?}");
        assert!(syms.contains(&"double".to_string()), "{syms:?}");
        assert!(syms.iter().any(|s| s.contains("Cart")), "{syms:?}");
    }

    #[tokio::test]
    async fn unknown_languages_and_broken_input_fall_back_to_text_splitting() {
        let go = chunker(5)
            .chunk(&doc(
                "main.go",
                "package main\n\nfunc main() {\n  println(1)\n}\n",
            ))
            .await
            .unwrap();
        assert!(!go.is_empty() && go.iter().all(|c| c.metadata.get("language").is_none()));
        let broken = chunker(10)
            .chunk(&doc("bad.rs", "fn ( { ] oops ::: <<<"))
            .await
            .unwrap();
        assert!(!broken.is_empty());
        assert!(
            chunker(10)
                .chunk(&doc("empty.rs", ""))
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn extension_comes_from_metadata_or_the_uri() {
        let mut d = Document::new(
            Source::new(SourceKind::Git, "git+repo#src/x.rs"),
            "fn a() {}",
        );
        assert_eq!(
            chunker(10).chunk(&d).await.unwrap()[0].metadata["language"],
            "rust"
        );
        d.metadata.insert("extension".into(), json!("py"));
        d.content = "def a():\n    pass\n".into();
        assert_eq!(
            chunker(10).chunk(&d).await.unwrap()[0].metadata["language"],
            "python"
        );
    }
}
