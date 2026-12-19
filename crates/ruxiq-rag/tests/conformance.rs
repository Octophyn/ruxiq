//! Every built-in retrieval component passes the conformance suite of its trait (`ruxiq_testkit::conformance`),
//! the same suites custom implementations are checked with.

use std::sync::Arc;

use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_rag::chunk::{
    FixedSizeChunker, MarkdownChunker, ParentChildChunker, RecursiveChunker, SemanticChunker,
    SentenceWindowChunker,
};
use ruxiq_rag::loader::{FileSystemLoader, MemoryLoader, SourceScope};
use ruxiq_rag::model::{Chunk, Document, EmbeddedChunk, Source, SourceKind};
use ruxiq_rag::parse::{CsvParser, JsonParser, TextParser};
use ruxiq_rag::{
    Bm25Index, ChunkStore, Fusion, HybridRetriever, InMemoryVectorStore, KeywordIndex,
    KeywordRetriever, LlmReranker, MemoryChunkStore, MmrReranker, ParentRetriever,
    RerankingRetriever, VectorRetriever, VectorStore,
};
use ruxiq_testkit::conformance;
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};

fn embedder() -> Arc<HashEmbedder> {
    Arc::new(HashEmbedder::new(512))
}

/// Embeds the chunks and stores them in a fresh in-memory vector store.
async fn vector_index(chunks: &[Chunk]) -> Arc<InMemoryVectorStore> {
    let e = embedder();
    let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
    let vectors = e.batch_embed(&texts).await.unwrap();
    let store = Arc::new(InMemoryVectorStore::new());
    store
        .upsert(
            chunks
                .iter()
                .zip(vectors)
                .map(|(c, vector)| EmbeddedChunk {
                    chunk: c.clone(),
                    vector,
                    embedding_model: e.model().to_owned(),
                })
                .collect(),
        )
        .await
        .unwrap();
    store
}

async fn keyword_index(chunks: &[Chunk]) -> Arc<Bm25Index> {
    let index = Arc::new(Bm25Index::default());
    let mut docs: Vec<&str> = chunks.iter().map(|c| c.doc_id.as_str()).collect();
    docs.dedup();
    for doc in docs {
        let of_doc: Vec<Chunk> = chunks.iter().filter(|c| c.doc_id == doc).cloned().collect();
        index.replace_document(doc, &of_doc).await.unwrap();
    }
    index
}

async fn vector_retriever(chunks: &[Chunk]) -> VectorRetriever {
    VectorRetriever::new(embedder(), vector_index(chunks).await)
}

// ---------------------------------------------------------------- stores

#[tokio::test]
async fn in_memory_vector_store() {
    conformance::vector_store(|| async { InMemoryVectorStore::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_vector_store() {
    conformance::vector_store(|| async {
        ruxiq_rag::store::SqliteVectorStore::in_memory().unwrap()
    })
    .await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_vector_store_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let n = std::sync::atomic::AtomicUsize::new(0);
    conformance::vector_store(|| {
        let path = dir.path().join(format!(
            "v{}.db",
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        async move { ruxiq_rag::store::SqliteVectorStore::open(path).unwrap() }
    })
    .await;
}

/// Runs against a real Qdrant only when `QDRANT_URL` is set (e.g. `http://localhost:6333`); each scenario gets a
/// new collection.
#[cfg(feature = "qdrant")]
#[tokio::test]
async fn qdrant_vector_store() {
    use ruxiq_rag::store::{QdrantConfig, QdrantVectorStore};
    let Ok(url) = std::env::var("QDRANT_URL") else {
        eprintln!("QDRANT_URL not set; skipping the Qdrant conformance run");
        return;
    };
    let run = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let n = std::sync::atomic::AtomicUsize::new(0);
    conformance::vector_store(|| {
        let mut config = QdrantConfig::new(
            url.clone(),
            format!(
                "conformance_{run}_{}",
                n.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            ),
        );
        if let Ok(key) = std::env::var("QDRANT_API_KEY") {
            config = config.api_key(key);
        }
        async move { QdrantVectorStore::new(config).unwrap() }
    })
    .await;
}

#[tokio::test]
async fn bm25_keyword_index() {
    conformance::keyword_index(|| async { Bm25Index::default() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_keyword_index() {
    conformance::keyword_index(|| async {
        ruxiq_rag::keyword::SqliteKeywordIndex::in_memory().unwrap()
    })
    .await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_keyword_index_with_stemming() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    let n = std::sync::atomic::AtomicUsize::new(0);
    conformance::keyword_index(|| {
        let path = dir.path().join(format!(
            "kw{}.db",
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        async move { ruxiq_rag::keyword::SqliteKeywordIndex::stemming(path).unwrap() }
    })
    .await;
}

#[tokio::test]
async fn in_memory_graph_store() {
    conformance::graph_store(|| async { ruxiq_rag::InMemoryGraphStore::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_graph_store() {
    conformance::graph_store(|| async { ruxiq_rag::graph::SqliteGraphStore::in_memory().unwrap() })
        .await;
}

#[tokio::test]
async fn memory_chunk_store() {
    conformance::chunk_store(|| async { MemoryChunkStore::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_chunk_store() {
    conformance::chunk_store(|| async {
        ruxiq_rag::chunkstore::SqliteChunkStore::in_memory().unwrap()
    })
    .await;
}

// ---------------------------------------------------------------- retrievers

#[tokio::test]
async fn vector_retriever_conforms() {
    conformance::retriever(|chunks| async move { vector_retriever(&chunks).await }).await;
}

#[tokio::test]
async fn keyword_retriever_conforms() {
    conformance::retriever(
        |chunks| async move { KeywordRetriever::new(keyword_index(&chunks).await) },
    )
    .await;
}

#[tokio::test]
async fn hybrid_retriever_rrf_conforms() {
    conformance::retriever(|chunks| async move {
        HybridRetriever::rrf(vec![
            Arc::new(vector_retriever(&chunks).await),
            Arc::new(KeywordRetriever::new(keyword_index(&chunks).await)),
        ])
    })
    .await;
}

#[tokio::test]
async fn hybrid_retriever_weighted_conforms() {
    conformance::retriever(|chunks| async move {
        HybridRetriever::new(Fusion::WeightedScore)
            .with(Arc::new(vector_retriever(&chunks).await), 0.4)
            .with(
                Arc::new(KeywordRetriever::new(keyword_index(&chunks).await)),
                0.6,
            )
    })
    .await;
}

/// Each corpus chunk is stored as a parent of one searchable child carrying the same text and metadata.
#[tokio::test]
async fn parent_retriever_conforms() {
    conformance::retriever(|chunks| async move {
        let children: Vec<Chunk> = chunks
            .iter()
            .map(|c| Chunk {
                id: format!("child-{}", c.id),
                parent_id: Some(c.id.clone()),
                ..c.clone()
            })
            .collect();
        let parents = Arc::new(MemoryChunkStore::new());
        let mut docs: Vec<&str> = chunks.iter().map(|c| c.doc_id.as_str()).collect();
        docs.dedup();
        for doc in docs {
            let of_doc: Vec<Chunk> = chunks.iter().filter(|c| c.doc_id == doc).cloned().collect();
            parents.replace_document(doc, &of_doc).await.unwrap();
        }
        ParentRetriever::new(Arc::new(vector_retriever(&children).await), parents)
    })
    .await;
}

#[tokio::test]
async fn reranking_retriever_conforms() {
    conformance::retriever(|chunks| async move {
        RerankingRetriever::new(
            Arc::new(vector_retriever(&chunks).await),
            Arc::new(MmrReranker::new(embedder(), 0.7)),
        )
    })
    .await;
}

// ---------------------------------------------------------------- rerankers

#[tokio::test]
async fn mmr_reranker_conforms() {
    for lambda in [0.0, 0.5, 1.0] {
        conformance::reranker(&MmrReranker::new(embedder(), lambda)).await;
    }
}

fn grading_llm() -> Arc<ScriptedLlm> {
    let grades = r#"{"scores":[{"id":0,"score":3},{"id":1,"score":9},{"id":2,"score":0},{"id":3,"score":7},{"id":4,"score":1},{"id":5,"score":9}]}"#;
    Arc::new(ScriptedLlm::new(
        (0..3).map(|_| Reply::text(grades)).collect(),
    ))
}

#[tokio::test]
async fn llm_reranker_conforms() {
    let llm = grading_llm();
    conformance::reranker(&LlmReranker::new(llm.clone())).await;
    assert_eq!(llm.remaining(), 0, "three non-empty reranks, one call each");

    // with ungraded overflow appended after the graded hits
    conformance::reranker(&LlmReranker::new(grading_llm()).max_candidates(2)).await;
}

// ---------------------------------------------------------------- chunkers

#[cfg(feature = "treesitter")]
fn file_doc(name: &str, content: &str) -> Document {
    Document::new(
        Source::new(SourceKind::File, format!("/repo/{name}")),
        content,
    )
}

#[tokio::test]
async fn recursive_chunker_conforms() {
    conformance::chunker(&RecursiveChunker::new(30, 5).unwrap(), &[]).await;
    conformance::chunker(&RecursiveChunker::new(400, 0).unwrap(), &[]).await;
}

#[tokio::test]
async fn fixed_size_chunker_conforms() {
    conformance::chunker(&FixedSizeChunker::new(20, 4).unwrap(), &[]).await;
}

#[tokio::test]
async fn markdown_chunker_conforms() {
    conformance::chunker(&MarkdownChunker::new(40, 0).unwrap(), &[]).await;
}

#[tokio::test]
async fn semantic_chunker_conforms() {
    conformance::chunker(&SemanticChunker::new(embedder(), 40).unwrap(), &[]).await;
}

#[tokio::test]
async fn parent_child_chunker_conforms() {
    conformance::chunker(&ParentChildChunker::new(60, 15, 3).unwrap(), &[]).await;
}

#[tokio::test]
async fn sentence_window_chunker_conforms() {
    conformance::chunker(&SentenceWindowChunker::new(1), &[]).await;
}

#[cfg(feature = "treesitter")]
#[tokio::test]
async fn code_chunker_conforms() {
    let samples = [
        file_doc(
            "lib.rs",
            "use std::fmt;\n\n/// Adds two numbers.\n#[inline]\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n\
             struct Point {\n    x: i32,\n    y: i32,\n}\n\nimpl Point {\n    fn new(x: i32, y: i32) -> Self {\n        \
             Point { x, y }\n    }\n\n    fn norm(&self) -> i32 {\n        self.x.abs() + self.y.abs()\n    }\n}\n",
        ),
        file_doc(
            "app.py",
            "import os\n\n\nclass Greeter:\n    \"\"\"Says hello.\"\"\"\n\n    def __init__(self, name):\n        \
             self.name = name\n\n    def greet(self):\n        return f\"hello {self.name}\"\n\n\n@cache\ndef main():\n    \
             print(Greeter(os.getlogin()).greet())\n",
        ),
        file_doc(
            "index.js",
            "import fs from 'fs';\n\nexport function read(path) {\n  return fs.readFileSync(path, 'utf8');\n}\n\n\
             class Store {\n  constructor() { this.items = []; }\n  add(item) { this.items.push(item); }\n}\n",
        ),
        file_doc("broken.rs", "fn main( {\n  let x = ;\n"),
    ];
    for budget in [12, 40, 400] {
        conformance::chunker(
            &ruxiq_rag::chunk::CodeChunker::new(budget).unwrap(),
            &samples,
        )
        .await;
    }
}

// ---------------------------------------------------------------- parsers

#[test]
fn text_parsers_conform() {
    conformance::parser(
        &TextParser::plain(),
        &[
            "plain text\nwith two lines".as_bytes(),
            "\u{feff}BOM first, naïve café".as_bytes(),
        ],
    );
    conformance::parser(
        &TextParser::markdown(),
        &[b"# Title\n\nSome *markdown* text.\n"],
    );
}

#[test]
fn csv_parser_conforms() {
    conformance::parser(
        &CsvParser::default(),
        &[
            b"name,role\nAda,Engineer\nGrace,Admiral\n",
            b"a,b,c\n1,,3\n\"quoted, value\",x,y\n",
        ],
    );
}

#[test]
fn json_parser_conforms() {
    conformance::parser(
        &JsonParser,
        &[
            br#"{"title":"Handbook","items":[{"name":"one"},{"name":"two","tags":["x","y"]}]}"#,
            b"{\"a\":1}\n{\"a\":2,\"b\":\"text\"}\n",
            br#"["plain", "array", 3]"#,
        ],
    );
}

#[cfg(feature = "html")]
#[test]
fn html_parser_conforms() {
    conformance::parser(
        &ruxiq_rag::parse::HtmlParser,
        &[
            b"<html lang=\"en\"><head><title>Guide</title></head><body><h1>Heading</h1>\
              <p>Some paragraph text with a <a href=\"/x\">link</a>.</p><ul><li>one</li><li>two</li></ul></body></html>",
            b"<p>fragment without a body",
        ],
    );
}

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

#[cfg(feature = "pdf")]
#[test]
fn pdf_parser_conforms() {
    let one = make_pdf(&["A single page about rust"]);
    let two = make_pdf(&["First page about rust", "Second page about cooking"]);
    conformance::parser(&ruxiq_rag::parse::PdfParser, &[&one, &two]);
}

#[cfg(feature = "docx")]
fn make_docx(body_xml: &str) -> Vec<u8> {
    use std::io::Write;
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

#[cfg(feature = "docx")]
#[test]
fn docx_parser_conforms() {
    let simple = make_docx("<w:p><w:r><w:t>Hello from a Word document</w:t></w:r></w:p>");
    let table = make_docx(
        "<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>Team</w:t></w:r></w:p>\
         <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Role</w:t></w:r></w:p></w:tc></w:tr>\
         <w:tr><w:tc><w:p><w:r><w:t>Ada</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Eng</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
    );
    conformance::parser(&ruxiq_rag::parse::DocxParser, &[&simple, &table]);
}

// ---------------------------------------------------------------- loaders

fn memory_docs() -> Vec<Document> {
    ["one", "two", "three"]
        .into_iter()
        .map(|n| {
            Document::new(
                Source::new(SourceKind::Memory, format!("conformance://notes/{n}")),
                format!("note {n}"),
            )
        })
        .collect()
}

#[tokio::test]
async fn memory_loader_conforms() {
    conformance::loader(&MemoryLoader::new(memory_docs())).await;
    conformance::loader(
        &MemoryLoader::new(memory_docs()).scoped(SourceScope::prefix(
            SourceKind::Memory,
            "conformance://notes/",
        )),
    )
    .await;
}

#[tokio::test]
async fn file_system_loader_conforms() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("guide.md"), "# Guide\n\nRead me first.\n").unwrap();
    std::fs::write(dir.path().join("notes.txt"), "plain notes").unwrap();
    std::fs::write(dir.path().join("same.txt"), "plain notes").unwrap();
    std::fs::create_dir(dir.path().join("data")).unwrap();
    std::fs::write(
        dir.path().join("data/people.csv"),
        "name,role\nAda,Engineer\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("data/broken.json"), "{ not json").unwrap();
    conformance::loader(&FileSystemLoader::new(dir.path())).await;
    // a single file is a loader too
    conformance::loader(&FileSystemLoader::new(dir.path().join("guide.md"))).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_loader_conforms() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("app.db");
    rusqlite::Connection::open(&path)
        .unwrap()
        .execute_batch(
            "CREATE TABLE tickets (id INTEGER PRIMARY KEY, title TEXT, body TEXT, status TEXT);
             INSERT INTO tickets VALUES (1, 'Login broken', 'Users cannot sign in', 'open');
             INSERT INTO tickets VALUES (2, 'Slow search', NULL, 'closed');
             INSERT INTO tickets VALUES (3, NULL, NULL, 'open');",
        )
        .unwrap();
    conformance::loader(
        &ruxiq_rag::loader::SqliteLoader::new(&path, "SELECT * FROM tickets", "tickets", "id")
            .text_column("title")
            .text_column("body")
            .metadata_column("status"),
    )
    .await;
}

#[cfg(feature = "object-store")]
#[tokio::test]
async fn object_store_loader_conforms() {
    use ruxiq_rag::loader::ObjectStoreLoader;
    use ruxiq_rag::loader::object_store::memory::InMemory;
    use ruxiq_rag::loader::object_store::path::Path;
    use ruxiq_rag::loader::object_store::{ObjectStoreExt, PutPayload};

    let store = InMemory::new();
    for (key, body) in [
        ("kb/guide.md", "# Guide\n\nRead me first.\n"),
        ("kb/notes.txt", "plain notes"),
        ("kb/same.txt", "plain notes"),
        ("kb/data/people.csv", "name,role\nAda,Engineer\n"),
        ("kb/data/broken.json", "{ not json"),
    ] {
        store
            .put(&Path::from(key), PutPayload::from(body.as_bytes().to_vec()))
            .await
            .unwrap();
    }
    conformance::loader(&ObjectStoreLoader::new(Arc::new(store), "mem://bucket").prefix("kb"))
        .await;
}

/// Runs against a real S3 API when `RUXIQ_TEST_S3_ENDPOINT` (a loopback URL such as a local MinIO or moto) and
/// `RUXIQ_TEST_S3_BUCKET` (an existing, empty bucket) are set, with credentials in the usual AWS variables.
#[cfg(feature = "s3")]
#[tokio::test]
async fn s3_loader_conforms_and_syncs_against_a_real_s3_api() {
    use ruxiq_rag::KnowledgeBase;
    use ruxiq_rag::loader::S3Loader;
    use ruxiq_rag::loader::object_store::aws::AmazonS3Builder;
    use ruxiq_rag::loader::object_store::path::Path;
    use ruxiq_rag::loader::object_store::{ObjectStoreExt, PutPayload};

    let (Ok(endpoint), Ok(bucket)) = (
        std::env::var("RUXIQ_TEST_S3_ENDPOINT"),
        std::env::var("RUXIQ_TEST_S3_BUCKET"),
    ) else {
        eprintln!("skipped: set RUXIQ_TEST_S3_ENDPOINT and RUXIQ_TEST_S3_BUCKET");
        return;
    };
    let writer = AmazonS3Builder::from_env()
        .with_bucket_name(&bucket)
        .with_region("us-east-1")
        .with_endpoint(&endpoint)
        .with_allow_http(true)
        .build()
        .unwrap();
    let prefix = format!("run-{}", std::process::id());
    for (key, body) in [
        ("guide.md", "# Guide\n\nThe refund window is 30 days.\n"),
        ("notes.txt", "Shipping takes two days."),
    ] {
        writer
            .put(
                &Path::from(format!("{prefix}/{key}")),
                PutPayload::from(body.as_bytes().to_vec()),
            )
            .await
            .unwrap();
    }
    let loader = S3Loader::new(&bucket)
        .region("us-east-1")
        .endpoint(&endpoint)
        .prefix(&prefix)
        .build()
        .unwrap();
    conformance::loader(&loader).await;

    let kb = KnowledgeBase::new(embedder(), Arc::new(InMemoryVectorStore::new())).unwrap();
    assert!(kb.ingest(&loader).await.is_success());
    writer
        .delete(&Path::from(format!("{prefix}/notes.txt")))
        .await
        .unwrap();
    let report = kb.sync(&loader).await.unwrap();
    assert_eq!(report.removed.len(), 1, "{report:?}");
    writer
        .delete(&Path::from(format!("{prefix}/guide.md")))
        .await
        .unwrap();
}
