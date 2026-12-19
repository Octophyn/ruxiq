//! Parsers on real file formats (fixtures are generated in code) and the
//! loader that feeds them into the pipeline.

#![cfg(any(feature = "pdf", feature = "docx", feature = "html"))]

#[cfg(feature = "docx")]
use std::io::Write;
#[cfg(feature = "pdf")]
use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_rag::loader::{FileSystemLoader, Loader};
#[cfg(feature = "pdf")]
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase, Query};
#[cfg(feature = "pdf")]
use ruxiq_testkit::HashEmbedder;

#[cfg(feature = "pdf")]
fn make_pdf(pages: &[&str]) -> Vec<u8> {
    use lopdf::{Document, Object, Stream, dictionary};
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => font_id } });
    let mut kids = Vec::new();
    for text in pages {
        let content = format!("BT /F1 24 Tf 72 700 Td ({text}) Tj ET");
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id, "Contents" => content_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => resources_id,
        });
        kids.push(Object::Reference(page_id));
    }
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => kids, "Count" => pages.len() as i64,
        }),
    );
    let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog_id);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

#[cfg(feature = "docx")]
fn make_docx(body_xml: &str) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    zip.start_file(
        "word/document.xml",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    write!(
        zip,
        r#"<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body_xml}</w:body></w:document>"#
    )
    .unwrap();
    zip.finish().unwrap().into_inner()
}

#[cfg(feature = "pdf")]
mod pdf {
    use super::*;
    use ruxiq_rag::RagError;
    use ruxiq_rag::parse::{PAGE_OFFSETS_KEY, Parser, PdfParser};

    #[test]
    fn extracts_text_page_by_page_with_offsets() {
        let parsed = PdfParser
            .parse(&make_pdf(&[
                "First page about rust",
                "Second page about cooking",
            ]))
            .unwrap();
        assert!(
            parsed.text.contains("First page about rust"),
            "{:?}",
            parsed.text
        );
        assert!(parsed.text.contains("Second page about cooking"));
        assert_eq!(parsed.metadata["pages"], 2);
        let offsets = parsed.metadata[PAGE_OFFSETS_KEY].as_array().unwrap();
        assert_eq!(offsets.len(), 2);
        let second = offsets[1].as_u64().unwrap() as usize;
        assert!(parsed.text[second..].starts_with("Second page"));
    }

    #[test]
    fn garbage_and_empty_documents_are_errors_not_panics() {
        assert!(matches!(
            PdfParser.parse(b"definitely not a pdf"),
            Err(RagError::Parse(_))
        ));
        assert!(matches!(PdfParser.parse(b""), Err(RagError::Parse(_))));
        let truncated = &make_pdf(&["text"])[..40];
        assert!(PdfParser.parse(truncated).is_err());
        // a page with no text layer has nothing to extract
        let blank = make_pdf(&[""]);
        assert!(
            matches!(PdfParser.parse(&blank), Err(RagError::Parse(m)) if m.contains("no extractable text"))
        );
    }

    #[tokio::test]
    async fn chunks_know_which_page_they_came_from() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("report.pdf"),
            make_pdf(&[
                "Alpha findings on borrowing",
                "Beta findings on baking bread",
            ]),
        )
        .unwrap();
        let embedder = Arc::new(HashEmbedder::default());
        let kb = KnowledgeBase::new(embedder, Arc::new(InMemoryVectorStore::new())).unwrap();
        assert!(kb.ingest_dir(dir.path()).await.is_success());

        let hits = kb
            .search(&Query::new("baking bread").top_k(2))
            .await
            .unwrap();
        let top = &hits[0].chunk;
        assert!(top.text.contains("baking bread"));
        assert!(
            top.metadata.get(PAGE_OFFSETS_KEY).is_none(),
            "offsets are internal, not chunk metadata"
        );
        assert_eq!(top.metadata["extension"], "pdf");
        // both pages fit one chunk, so it starts on page 1; the point is the key exists and is sane
        assert!(top.metadata["page"].as_u64().unwrap() >= 1);
    }

    #[tokio::test]
    async fn a_chunk_on_the_second_page_reports_page_two() {
        use ruxiq_rag::chunk::{Chunker, RecursiveChunker};
        use ruxiq_rag::model::{Document, Source, SourceKind};
        use ruxiq_rag::tokenizer::WhitespaceTokenizer;

        let parsed = PdfParser
            .parse(&make_pdf(&["one two three four", "five six seven eight"]))
            .unwrap();
        let mut doc = Document::new(Source::new(SourceKind::File, "/x.pdf"), parsed.text);
        doc.metadata = parsed.metadata;
        let chunker = RecursiveChunker::new(4, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer));
        let chunks = chunker.chunk(&doc).await.unwrap();
        let pages: Vec<_> = chunks
            .iter()
            .map(|c| c.metadata["page"].as_u64().unwrap())
            .collect();
        assert_eq!(pages, [1, 2]);
    }
}

#[cfg(feature = "docx")]
mod docx {
    use super::*;
    use ruxiq_rag::RagError;
    use ruxiq_rag::parse::{DocxParser, Parser};

    fn p(style: Option<&str>, list: bool, text: &str) -> String {
        let style = style
            .map(|s| format!(r#"<w:pStyle w:val="{s}"/>"#))
            .unwrap_or_default();
        let num = if list {
            r#"<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>"#
        } else {
            ""
        };
        format!("<w:p><w:pPr>{style}{num}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>")
    }

    #[test]
    fn headings_lists_paragraphs_and_entities() {
        let body = [
            p(Some("Heading1"), false, "Project plan"),
            p(None, false, "Fish &amp; chips &#233;"),
            p(Some("Heading2"), false, "Tasks"),
            p(None, true, "write code"),
            p(None, true, "ship it"),
            p(None, false, ""),
        ]
        .concat();
        let parsed = DocxParser.parse(&make_docx(&body)).unwrap();
        assert_eq!(
            parsed.text,
            "# Project plan\n\nFish & chips é\n\n## Tasks\n\n- write code\n- ship it"
        );
        assert_eq!(parsed.mime, "text/markdown");
        assert_eq!(parsed.metadata["title"], "Project plan");
    }

    #[test]
    fn tables_split_runs_and_breaks() {
        let table = "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Role</w:t></w:r></w:p></w:tc></w:tr>\
                     <w:tr><w:tc><w:p><w:r><w:t>Ada</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Eng</w:t></w:r></w:p></w:tc></w:tr></w:tbl>";
        let split = "<w:p><w:r><w:t>Hel</w:t></w:r><w:r><w:t>lo</w:t></w:r><w:r><w:br/></w:r><w:r><w:t>there</w:t></w:r></w:p>";
        let parsed = DocxParser
            .parse(&make_docx(&format!("{split}{table}")))
            .unwrap();
        assert_eq!(parsed.text, "Hello\nthere\n\nName | Role\n\nAda | Eng");
    }

    #[test]
    fn invalid_archives_are_errors() {
        assert!(matches!(
            DocxParser.parse(b"not a zip"),
            Err(RagError::Parse(_))
        ));
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        zip.start_file("other.xml", zip::write::SimpleFileOptions::default())
            .unwrap();
        let no_body = zip.finish().unwrap().into_inner();
        assert!(
            matches!(DocxParser.parse(&no_body), Err(RagError::Parse(m)) if m.contains("document.xml"))
        );
    }
}

#[tokio::test]
async fn mixed_directory_is_loaded_with_the_right_parser_per_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("notes.md"), "# Notes\nplain markdown").unwrap();
    std::fs::write(root.join("data.csv"), "name,city\nAda,London\n").unwrap();
    std::fs::write(root.join("data.json"), r#"[{"item":"widget","price":3}]"#).unwrap();
    std::fs::write(root.join("raw.txt"), "just text").unwrap();
    std::fs::write(root.join("broken.json"), "{oops").unwrap();
    #[cfg(feature = "html")]
    std::fs::write(root.join("page.html"), "<html><head><title>T</title></head><body><h1>Hi</h1><p>there</p><script>x()</script></body></html>").unwrap();
    #[cfg(feature = "docx")]
    std::fs::write(
        root.join("doc.docx"),
        make_docx(r#"<w:p><w:r><w:t>word text</w:t></w:r></w:p>"#),
    )
    .unwrap();

    let results: Vec<_> = FileSystemLoader::new(root).load().collect().await;
    let ok: Vec<_> = results.iter().filter_map(|r| r.as_ref().ok()).collect();
    let by = |name: &str| {
        ok.iter()
            .find(|d| d.metadata["file_name"] == name)
            .unwrap_or_else(|| panic!("{name} missing"))
    };

    assert_eq!(by("notes.md").mime, "text/markdown");
    assert_eq!(by("data.csv").content, "name: Ada; city: London");
    assert_eq!(by("data.json").content, "item: widget; price: 3");
    assert_eq!(by("raw.txt").mime, "text/plain");
    #[cfg(feature = "html")]
    {
        assert_eq!(by("page.html").content, "# Hi\n\nthere");
        assert_eq!(by("page.html").metadata["title"], "T");
    }
    #[cfg(feature = "docx")]
    assert_eq!(by("doc.docx").content, "word text");

    let errors: Vec<_> = results.iter().filter_map(|r| r.as_ref().err()).collect();
    assert_eq!(errors.len(), 1);
    assert!(errors[0].to_string().contains("broken.json"));
}

#[tokio::test]
async fn custom_registry_can_disable_a_format() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.csv"), "x,y\n1,2\n").unwrap();
    let loader =
        FileSystemLoader::new(dir.path()).parsers(ruxiq_rag::parse::ParserRegistry::empty());
    // csv is no longer a recognised extension, so it is skipped rather than mis-parsed
    assert!(loader.load().collect::<Vec<_>>().await.is_empty());
    let explicit = FileSystemLoader::new(dir.path())
        .parsers(ruxiq_rag::parse::ParserRegistry::empty())
        .extensions(["csv"]);
    let docs: Vec<_> = explicit.load().collect().await;
    assert_eq!(
        docs[0].as_ref().unwrap().content,
        "x,y\n1,2\n",
        "unregistered extensions load as raw text"
    );
}
