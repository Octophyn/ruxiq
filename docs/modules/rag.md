# `ruxiq-rag` — retrieval-augmented generation

Everything between "a pile of documents" and "an answer that cites its sources": loading, parsing, chunking, enrichment,
embedding, indexing, retrieval (vector, keyword, hybrid, graph, SQL, temporal), reranking, context packing, answer generation,
access control, injection defence, evaluation and operations.

- Crate: `ruxiq-rag` · umbrella features: `rag`, `rag-sqlite`, `rag-qdrant`, `rag-rerank-http`, `rag-parsers`, `rag-web`, `rag-git`, `rag-api`, `rag-code`, `rag-agent-tool`, `rag-object-store`, `rag-s3`
- Depends on: `ruxiq-models` (embeddings, LLM); optionally `ruxiq-tools` (agent tool)

| Cargo feature | Adds |
|---|---|
| `sqlite` | `SqliteVectorStore`, `SqliteKeywordIndex`, `SqliteGraphStore`, `SqliteChunkStore`, `SqliteEmbeddingCache`, `SqliteEnrichmentCache`, `SqliteLoader`, `SqlRetriever` |
| `qdrant` | `QdrantVectorStore` (REST) |
| `rerank-http` | `HttpReranker` (Cohere/Jina/Voyage-style `/rerank` endpoints) |
| `html`, `pdf`, `docx`, `parsers` (all three) | `HtmlParser`, `PdfParser`, `DocxParser` |
| `web` | `WebLoader` (polite crawler) |
| `api` | `ApiLoader` (paginated JSON REST) |
| `treesitter` | `CodeChunker` (Rust, Python, JavaScript) |
| `git` | `GitLoader` (needs the `git` binary) |
| `object-store` | `ObjectStoreLoader` over any `object_store` backend (re-exported as `loader::object_store`) |
| `s3` | `S3Loader`: Amazon S3 and S3-compatible services |
| `agent-tool` | `AgentRetrieverTool` — a retriever as a `ruxiq-tools` tool |

## Contents

1. [The pipeline at a glance](#the-pipeline-at-a-glance)
2. [Data model](#data-model)
3. [Quick start: `KnowledgeBase`](#quick-start-knowledgebase)
4. [Loading documents](#loading-documents)
5. [Parsing](#parsing)
6. [Chunking](#chunking)
7. [Enrichment, dedup, redaction, checkpoints](#enrichment-dedup-redaction-checkpoints)
8. [The `Ingestor`: ingest, sync, remove](#the-ingestor-ingest-sync-remove)
9. [Embeddings and caching](#embeddings-and-caching)
10. [Vector stores](#vector-stores)
11. [Retrieval](#retrieval)
12. [Query transformation](#query-transformation)
13. [Reranking](#reranking)
14. [Graph, link, temporal, SQL and iterative retrieval](#graph-link-temporal-sql-and-iterative-retrieval)
15. [Context and answers](#context-and-answers)
16. [Security: access control, injection, PII](#security-access-control-injection-pii)
17. [Using RAG from agents](#using-rag-from-agents)
18. [Multiple collections](#multiple-collections)
19. [Evaluation](#evaluation)
20. [Operations: metrics, migrations, cancellation](#operations-metrics-migrations-cancellation)
21. [Errors](#errors)
22. [Writing your own components](#writing-your-own-components)
23. [Production notes](#production-notes)

## The pipeline at a glance

```text
 INGEST   Loader ─► Parser ─► (Redactor) ─► Chunker ─► Enrichers ─► EmbeddingModel ─► VectorStore
          (files, web,       text           split      context,       vectors          (+ KeywordIndex,
           git, api, sql)                              summary,                         GraphIndex, ChunkStore)
                                                       entities
 QUERY    Query ─► QueryTransformer ─► Retriever(s) ─► fusion ─► Reranker ─► ContextBuilder ─► LLM ─► Answer + citations
          (+AccessContext, Filter)     vector/BM25/                          dedup, token fit,
                                       graph/temporal                        injection guard
```

Every stage is a trait; `KnowledgeBase` wires sensible defaults and each default is replaceable.

## Data model

| Type | What it is |
|---|---|
| `Source { kind, uri }` | Where something came from. `SourceKind`: `File`, `Url`, `Git`, `Database`, `Api`, `Email`, `Bucket`, `Memory`. `Source::id()` is deterministic, so the same source always maps to the same document id. |
| `Document { source, content, mime, metadata, … }` | Text plus where it came from. Builder: `Document::new(source, text).mime("text/markdown").metadata("team", "billing")`. |
| `Chunk` | `id`, `doc_id`, `source`, `text`, `ordinal`, `span` (byte range in the document), `parent_id`, `metadata`, `content_hash`. Ids are content-derived, which makes re-ingestion incremental. |
| `Hit { chunk, score, retriever, rank }` | A retrieved chunk. `rank` is 1-based; `hit.provenance()` says exactly which source and retriever produced it. |
| `Metadata` | `serde_json::Map<String, Value>`. Keys used by the pipeline (`section_path`, `context`, `summary`, `entities`, `acl`, `tenant`, `page`, …) are reserved — see `enrich::RESERVED_KEYS`. |
| `Query` | `text`, `top_k` (5), `filter`, `min_score`, `history` (for query rewriting), `access` (who is asking). |
| `Filter` | Metadata predicate: `Eq`, `Ne`, `In`, `Gt/Gte/Lt/Lte`, `Exists`, `And`, `Or`, `Not`; keys may be dotted paths (`"owner.team"`). Compose with `Filter::eq(..).and(..)`. |

## Quick start: `KnowledgeBase`

```rust
use std::sync::Arc;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase, Query};

// HashEmbedder is a deterministic stand-in for tests. In production use a real model:
//   Arc::new(ruxiq_models::embedding::OllamaEmbedding::new(OllamaConfig::new("nomic-embed-text"))?)
let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?;

let docs = vec![
    Document::new(Source::new(SourceKind::Memory, "kb/refunds"), "# Refunds\n\nRefunds are issued within 14 days of purchase.").metadata("team", "billing"),
    Document::new(Source::new(SourceKind::Memory, "kb/shipping"), "# Shipping\n\nOrders ship within two business days."),
];
let report = kb.ingest_documents(docs).await;
assert!(report.is_success(), "{:?}", report.failures);
println!("{} documents, {} chunks", report.documents, report.chunks_added);

// Ranked hits with provenance:
let hits = kb.search(&Query::new("how long do refunds take").top_k(3)).await?;
println!("{} ← {}", hits[0].chunk.text, hits[0].chunk.source.uri);

// Prompt-ready context with [n] citation markers:
let ctx = kb.context(&Query::new("when do orders ship")).await?;
println!("{}", ctx.text);                    // "[1] Orders ship within two business days. …"
for c in &ctx.citations { println!("[{}] {}", c.index, c.source_uri); }
```

`KnowledgeBase` builder methods (all optional): `with_hybrid_search(keyword_index)`, `with_reranker`, `wrap(stage)` (add any retriever
decorator), `with_tenant`, `with_redactor`, `with_access_control`, `with_injection_guard`, `with_ingestor`, `with_enrichment`,
`with_dedup`, `with_context_builder`. Operations: `ingest(loader)`, `sync(loader)`, `ingest_dir(path)`, `ingest_documents`,
`remove_document`, `search`, `context`, `retriever()`, `tool(name, description)`.

A production-shaped assembly (hybrid search, reranker, PII redaction, access control, dedup):

```rust
use std::sync::Arc;
use ruxiq_rag::dedup::MinHashDedup;
use ruxiq_rag::security::{GuardAction, HeuristicGuard, PatternRedactor};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::keyword::Bm25Config;
use ruxiq_rag::{Bm25Index, InMemoryVectorStore, KnowledgeBase, MmrReranker};

let embedder = Arc::new(HashEmbedder::new(256));
let kb = KnowledgeBase::new(embedder.clone(), Arc::new(InMemoryVectorStore::new()))?
    .with_hybrid_search(Arc::new(Bm25Index::new(Bm25Config::default())))   // vectors + BM25, fused with RRF
    .with_reranker(Arc::new(MmrReranker::new(embedder, 0.7)))              // diversify the results
    .with_redactor(Arc::new(PatternRedactor::pii()))                        // strip emails/phones/cards before indexing
    .with_dedup(Arc::new(MinHashDedup::new(0.9)))                           // skip near-duplicate documents
    .with_injection_guard(HeuristicGuard::default().shared(), GuardAction::Redact)
    .with_access_control();                                                 // every query must carry an AccessContext
```

## Loading documents

A `Loader` produces a stream of `Result<Document>`; errors are per document, so one bad file does not stop the run.

| Loader | Source | Notes |
|---|---|---|
| `MemoryLoader::new(docs)` | documents you already have | `.scoped(SourceScope)` makes it syncable. |
| `FileSystemLoader::new(path)` | a directory (recursive) or a file | `.extensions(["md","txt"])`, `.max_file_bytes(n)`, `.parsers(registry)`. |
| `WebLoader` (`web`) | polite breadth-first crawl | Honours `robots.txt` and crawl-delay, depth/page limits, same-host by default, SSRF-safe: internal addresses are refused whether written in the URL or reached through a host name (checked after DNS resolution, so rebinding does not help), and proxies are bypassed unless `allow_private_hosts` is set. Config in `WebLoaderConfig`. |
| `GitLoader::new(repo)` (`git`) | files of a repository at a revision | `.rev("v1.2")`, `.subdir("docs")`, `.extensions([..])`. Document source is `Git`. |
| `ApiLoader::new(url, items_pointer, id_pointer)` (`api`) | paginated JSON APIs | `.bearer(token)`, `.header(..)`, `.text_field(ptr)`, `.metadata_field(key, ptr)`, `.pagination(Pagination::…)`, `.max_pages(n)`. Headers and tokens never leave the configured origin (next links and redirects elsewhere are not followed); reaching `max_pages` with pages left, or a next page that loops back, ends the load with an error so a sync removes nothing. |
| `SqliteLoader` (`sqlite`) | rows of a SQLite query | One document per row; `.text_column`, `.metadata_column`, `.max_rows`. |
| `ObjectStoreLoader::new(store, "gs://bucket")` (`object-store`) | objects in any `object_store` backend | `.prefix("docs/")`, `.extensions([..])`, `.max_object_bytes(n)`, `.parsers(registry)`. Document source is `Bucket`, URI `<base>/<key>`; syncable over the prefix. A failed listing ends the pass with an error, so a sync never mistakes a partial listing for deletions. |
| `S3Loader::new(bucket)` (`s3`) | an S3 bucket or S3-compatible service (MinIO, R2) | `.region(..)`, `.prefix(..)`, `.endpoint(url)` (`https://` only, except loopback hosts), `.build()?`. Credentials come from the standard AWS chain, never from code. |

```rust
use ruxiq_rag::loader::{FileSystemLoader, Loader, MemoryLoader, SourceScope};
use ruxiq_rag::model::{Document, Source, SourceKind};
use futures_util::StreamExt;

// Read a docs folder, only markdown and text, skipping files over 2 MiB.
let loader = FileSystemLoader::new("./docs").extensions(["md", "txt"]).max_file_bytes(2 * 1024 * 1024);
let mut stream = loader.load();
while let Some(doc) = stream.next().await {
    match doc {
        Ok(d) => println!("loaded {}", d.source.uri),
        Err(e) => eprintln!("skipped: {e}"),
    }
}

// A loader that knows which slice of the index it owns can be *synced* (see the Ingestor section):
let _scoped = MemoryLoader::new(vec![Document::new(Source::new(SourceKind::Memory, "wiki/home"), "Welcome")])
    .scoped(SourceScope::prefix(SourceKind::Memory, "wiki/"));
```

`SourceScope::prefix(kind, uri_prefix)` / `SourceScope::exact(kind, uri)` say "this loader is responsible for every document of this kind
whose uri starts with…". Only loaders that report a scope can be used with `sync`.

## Parsing

Parsers turn bytes into text (`Parsed`, with optional markdown flavour and page offsets). `ParserRegistry::with_defaults()` registers
everything compiled in: text/markdown, CSV (each row becomes one `column: value` line), JSON/JSONL, and per feature HTML (headings, lists,
tables to markdown-ish text; scripts and styles dropped), PDF (per-page text, offsets in `page_offsets` so chunks know their `page`), DOCX
(headings, lists, tables).

```rust
use std::sync::Arc;
use ruxiq_rag::loader::FileSystemLoader;
use ruxiq_rag::parse::{CsvParser, ParserRegistry, TextParser};

let mut registry = ParserRegistry::empty();
registry.register(&["md", "markdown"], &["text/markdown"], Arc::new(TextParser::markdown()));
registry.register(&["csv"], &["text/csv"], Arc::new(CsvParser::default()));
let loader = FileSystemLoader::new("./data").parsers(registry);
```

Parsers are synchronous and CPU-bound; the loaders run them with `parse_blocking` on the blocking pool. Implement `Parser`
(`fn parse(&self, bytes: &[u8]) -> Result<Parsed>`) for new formats.

## Chunking

Chunk size and boundaries decide retrieval quality more than most knobs. All chunkers are `Chunker`s (`async fn chunk(&self, doc)`),
use token counts from a `Tokenizer` (default `ApproxTokenizer`, ~4 chars per token; supply a real one with `with_tokenizer`), and
record each chunk's byte `span` in the document.

| Chunker | Splits by | Use it for |
|---|---|---|
| `RecursiveChunker::new(max_tokens, overlap)` | paragraphs → lines → sentences → words, as needed | The default; prose. `.with_separators(..)` customises. |
| `FixedSizeChunker::new(max, overlap)` | fixed word windows | Unstructured text where structure is noise. |
| `MarkdownChunker::new(max, overlap)` | headings | Documentation; records `section_path` ("Guide > Install"). |
| `SemanticChunker::new(embedder, max_tokens)` | topic changes (embedding distance between sentences) | Long, rambling documents. Costs embeddings at ingest. Tune `breakpoint_percentile`, `min_break_distance`, `min_tokens`, `window`. |
| `CodeChunker::new(max_tokens)` (`treesitter`) | syntax tree (functions, classes stay whole) | Source code. |
| `ParentChildChunker::new(parent, child, child_overlap)` | small chunks for matching, larger parents for context | "Small-to-big" retrieval; pair with `ParentRetriever`. |
| `SentenceWindowChunker::new(window)` | one chunk per sentence, linked to ±`window` sentences | Precise matching with surrounding context. |

```rust
use std::sync::Arc;
use ruxiq_rag::chunk::{Chunker, MarkdownChunker, RecursiveChunker};
use ruxiq_rag::model::{Document, Source, SourceKind};

let chunker = RecursiveChunker::new(400, 40)?;      // ≤400 tokens, 40 tokens of overlap
let doc = Document::new(Source::new(SourceKind::Memory, "essay"), "First paragraph.\n\nSecond paragraph.");
let chunks = chunker.chunk(&doc).await?;
for c in &chunks { println!("#{} bytes {}..{}: {}", c.ordinal, c.span.start, c.span.end, c.text); }

// Per-format chunkers inside an Ingestor:
let md: Arc<dyn Chunker> = Arc::new(MarkdownChunker::new(500, 50)?);
```

Constructors return `Result`: `max_tokens == 0` or `overlap >= max_tokens` is a `RagError::Config`.

Parent-child retrieval in full:

```rust
use std::sync::Arc;
use ruxiq_rag::chunk::ParentChildChunker;
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{ChunkStore, InMemoryVectorStore, Ingestor, MemoryChunkStore, ParentRetriever, VectorRetriever};

let embedder = Arc::new(HashEmbedder::new(256));
let store = Arc::new(InMemoryVectorStore::new());
let parents: Arc<dyn ChunkStore> = Arc::new(MemoryChunkStore::new());

// Index small chunks (searchable), keep the big ones in a ChunkStore.
let ingestor = Ingestor::new(embedder.clone(), store.clone(), Arc::new(ParentChildChunker::new(800, 150, 20)?))
    .parent_store(parents.clone());

// Search children, return their parents.
let retriever = ParentRetriever::new(Arc::new(VectorRetriever::new(embedder, store)), parents);
let _ = (ingestor, retriever);
```

## Enrichment, dedup, redaction, checkpoints

**Enrichment** derives extra metadata per chunk *before* embedding, which can lift recall a lot ("contextual retrieval"):
`LlmEnricher::new(llm, EnrichOptions)` can add a situating `context` sentence (prepended to the indexed text), a `summary`, `entities`
and `relations` (which feed the graph), and `keywords`. All options are off by default (`EnrichOptions::all()` turns them on). Results
are cached by content and enricher fingerprint (`MemoryEnrichmentCache`, `SqliteEnrichmentCache`) so re-ingesting unchanged content never
pays the model again. Reserved keys (`RESERVED_KEYS`) cannot be set by enrichers.

```rust
use std::sync::Arc;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_rag::enrich::{EnrichOptions, EnrichmentPipeline, LlmEnricher, MemoryEnrichmentCache};

let llm = Arc::new(ScriptedLlm::new(vec![]));
let mut options = EnrichOptions::default();     // everything off; new options may be added in minor releases
options.context = true;
options.summary = true;
let pipeline = EnrichmentPipeline::default()
    .with(Arc::new(LlmEnricher::new(llm, options)))
    .cache(Arc::new(MemoryEnrichmentCache::new(10_000)))
    .concurrency(4)
    .tolerate_failures(true);          // a failed enrichment is reported, the chunk is still indexed
```

**Deduplication** (`MinHashDedup::new(0.9)`): MinHash signatures over word shingles with banded LSH catch exact and near-duplicate
documents; duplicates are skipped and listed in `IngestReport::duplicates`. `shingle_size` (default 5) and `min_words` (default 20; shorter
documents are only compared for exact equality) tune it. The check and the recording happen in one step (`check_and_insert`), so copies ingested in parallel are caught too. Implement `DedupIndex` to keep signatures in a database, and override `check_and_insert` to make it atomic there as well.

**Redaction**: a `Redactor` rewrites document text *before* chunking, so sensitive data never reaches the embedding provider or the
index. `PatternRedactor::pii()` handles emails, phone numbers, payment cards (Luhn-checked) and US SSNs; `.with_ipv4()`, `.pattern(name, regex, replacement)` extend it.

**Checkpoints**: `FileCheckpoint::open(path)` / `MemoryCheckpoint` record `(document id, content hash)` for finished documents, so a crashed
ingestion of a million files resumes where it stopped (`documents_skipped_checkpoint`).

## The `Ingestor`: ingest, sync, remove

`KnowledgeBase` owns an `Ingestor`; use one directly for full control.

```rust
use std::sync::Arc;
use ruxiq_rag::chunk::{MarkdownChunker, RecursiveChunker};
use ruxiq_rag::loader::{FileSystemLoader};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{CancelToken, InMemoryVectorStore, Ingestor, MemoryCheckpoint};

let cancel = CancelToken::new();
let ingestor = Ingestor::new(
        Arc::new(HashEmbedder::new(256)),
        Arc::new(InMemoryVectorStore::new()),
        Arc::new(RecursiveChunker::new(400, 40)?),
    )
    .chunker_for_extension("md", Arc::new(MarkdownChunker::new(500, 50)?))   // per-format chunkers
    .checkpoint(Arc::new(MemoryCheckpoint::new()))
    .tenant("acme")                      // tag every chunk with its tenant (see Security)
    .batch_size(64)                      // chunks per embedding request
    .concurrency(4)                      // documents in parallel
    .cancel_token(cancel.clone());       // cancel.cancel() stops at the next safe point

let report = ingestor.ingest(&FileSystemLoader::new("./docs")).await;
println!(
    "{} docs: +{} chunks, {} unchanged, {} dup, {} redactions, cancelled={}",
    report.documents, report.chunks_added, report.chunks_unchanged, report.duplicates.len(), report.redactions, report.cancelled
);
for f in &report.failures { eprintln!("failed: {f:?}"); }
```

Properties:

- **Incremental**: chunk ids derive from content, so re-ingesting an unchanged document embeds nothing (`chunks_unchanged`); an edited
  document replaces only what changed and removes stale chunks (`chunks_removed`). `force(true)` re-embeds everything (needed after
  metadata-only edits).
- **Per-document failure isolation**: failures land in `report.failures`; `report.is_success()` is true only if none failed.
- **`sync(loader)`** ingests *and* removes documents in the loader's `SourceScope` that no longer exist at the source. Safety rail: if
  the loader returned nothing (an outage looks like an empty source), nothing is removed unless `allow_empty_sync(true)`;
  `SyncReport::removals_skipped` explains. Loaders without a scope return an error.
- **Removal**: `remove_document(doc_id)`, or `remove_source(&Source)` when you know where it came from.
- Extra indexes get fed during ingestion: `keyword_index(..)` (BM25), `graph(..)` (entities and relations), `parent_store(..)`.

## Embeddings and caching

Embeddings come from a `ruxiq_models::embedding::EmbeddingModel` (`model()`, `batch_embed(&[String])`, `embed(&str)`):
`OllamaEmbedding`, `OpenAIEmbedding`, or your own. The vector store records the model name and dimensions the first time it is written
to and **rejects a different embedder** (`RagError::ModelMismatch` / `DimensionMismatch`) instead of silently returning garbage — on
writes, and on searches too (`VectorRetriever` compares the query embedder with the recorded model before its first search, so a
different model of the same vector size cannot quietly rank by meaningless vectors). `verify_embedder(&store, &embedder)` checks
this up front, at startup.

`CachedEmbedder::new(inner, cache)` embeds only texts the cache has not seen. `MemoryEmbeddingCache::new(capacity)` is an LRU;
`SqliteEmbeddingCache::open(path)` survives restarts (re-indexing after a chunking change then costs nothing). `stats()` returns hit/miss counters.

```rust
use std::sync::Arc;
use ruxiq_rag::embed::{CachedEmbedder, MemoryEmbeddingCache};
use ruxiq_testkit::HashEmbedder;

let embedder = CachedEmbedder::new(Arc::new(HashEmbedder::new(256)), Arc::new(MemoryEmbeddingCache::new(100_000)));
let _ = embedder.stats().hit_rate();
```

## Vector stores

`VectorStore` (`upsert`, `search(vector, top_k, filter)`, `chunk_ids`, `delete_chunks`, `delete_document`, `count`, plus defaulted
`documents`, `info`, `scan` for migrations).

| Store | Use |
|---|---|
| `InMemoryVectorStore` | Tests, prototypes, small corpora (brute-force cosine). |
| `SqliteVectorStore::open(path)` (`sqlite`) | Single-file persistence, no server. Good to ~100k chunks; search is brute force. |
| `QdrantVectorStore::new(QdrantConfig::new(url, collection).api_key(..).timeout(..).max_retries(n))` (`qdrant`) | Real ANN at scale. Filters are translated to Qdrant's query language; unsupported filter forms are errors, not silently dropped. |
| `PgVectorStore` (`ruxiq-store-postgres`, feature `rag`) | pgvector in the PostgreSQL you already run: HNSW index, filters in SQL, a tenant column. `db.vectors("docs").await?.tenant("acme")`. See [store-postgres](store-postgres.md#retrieval-pgvector-full-text-and-the-entity-graph). |

```rust,ignore
use ruxiq_rag::store::{QdrantConfig, QdrantVectorStore};
let store = QdrantVectorStore::new(QdrantConfig::new("http://qdrant:6333", "support_docs").api_key(std::env::var("QDRANT_KEY")?))?;
```

`ChunkStore` (`MemoryChunkStore`, `SqliteChunkStore`) holds full-size parent chunks for parent-child retrieval.

## Retrieval

`Retriever` is the central trait: `fn name()`, `async fn retrieve(&self, &Query) -> Result<Vec<Hit>>`; hits come back best first with
`rank` filled in. Retrievers compose by wrapping each other.

| Retriever | Does |
|---|---|
| `VectorRetriever::new(embedder, store)` | Embed the query, nearest-neighbour search. |
| `KeywordRetriever::new(index)` | BM25 lexical search (`Bm25Index`, `Bm25Config { k1, b, stopwords, … }`). Finds exact identifiers, error codes, names that embeddings blur. |
| `HybridRetriever::rrf(vec![vector, keyword])` | Run several, fuse. `Fusion::Rrf { k: 60 }` (default; needs no score calibration) or `Fusion::WeightedScore` (min-max normalised, weighted via `.with(retriever, weight)`). `.allow_partial(true)` degrades to the members that answered. `min_score` applies to the *fused* score: RRF scores are small (about `1/(k+rank)`, ≈0.016 at k = 60), so a cosine-scale threshold such as 0.5 drops every hit; use `WeightedScore` (0–1) when you need a threshold. |
| `RerankingRetriever::new(inner, reranker)` | Fetch `top_k × candidate_multiplier`, rerank, keep `top_k`. |
| `ParentRetriever` | Search children, return parents. |
| `TransformingRetriever` | Query rewriting/expansion — next section. |
| `SecureRetriever` | Access control — see Security. |
| `CachedRetriever::new(inner, ttl, capacity)` | Remember results so repeats skip embedding, search and reranking. `.invalidate()` after ingestion; empty results aren't cached unless `cache_empty_results(true)`. Keys include the access context. |
| `ObservedRetriever` | Latency/count/failure metrics — see Operations. |

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::keyword::Bm25Config;
use ruxiq_rag::{Bm25Index, Filter, HybridRetriever, InMemoryVectorStore, KeywordRetriever, Query, Retriever, VectorRetriever};

let embedder = Arc::new(HashEmbedder::new(256));
let store = Arc::new(InMemoryVectorStore::new());
let bm25 = Arc::new(Bm25Index::new(Bm25Config::default()));

let hybrid = HybridRetriever::rrf(vec![
    Arc::new(VectorRetriever::new(embedder, store)),
    Arc::new(KeywordRetriever::new(bm25)),
]);

let query = Query::new("ERR_CONN_RESET on upload")
    .top_k(8)
    .min_score(0.01)
    .filter(Filter::eq("team", "platform").and(Filter::Gte("year".into(), 2024.0)));
let hits = hybrid.retrieve(&query).await?;
for h in hits { println!("{:>2}. {:.3} [{}] {}", h.rank, h.score, h.retriever, h.chunk.source.uri); }
```

Note: when you pass a keyword index to the `Ingestor` (`keyword_index`) or `KnowledgeBase::with_hybrid_search`, ingestion keeps it in sync.

| Keyword index | Use |
|---|---|
| `Bm25Index` | In memory: tests, small corpora, or rebuilt by re-ingesting on start. |
| `SqliteKeywordIndex::open(path)` (`sqlite`) | Persistent SQLite FTS5 with BM25 ranking. Can share the file of a `SqliteVectorStore`. `::stemming(path)` adds English (Porter) stemming; `::in_memory()` for tests. |
| `PgKeywordIndex` (`ruxiq-store-postgres`, feature `rag`) | PostgreSQL full text (`tsvector`, GIN index, `ts_rank_cd`), shared by every process. `db.keywords("docs")?.language("english").tenant("acme")`. |

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::keyword::SqliteKeywordIndex;
use ruxiq_rag::store::SqliteVectorStore;
use ruxiq_rag::KnowledgeBase;

let file = std::env::temp_dir().join("handbook.db");
// vectors and keywords in one file; both survive restarts
let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(SqliteVectorStore::open(&file)?))?
    .with_hybrid_search(Arc::new(SqliteKeywordIndex::open(&file)?));
let _ = kb;
```

Keyword queries are matched word by word (any word matches; more and rarer matches rank higher); query syntax such as `AND`, `NEAR` or
quotes is treated as plain words, so user input cannot break the query.

## Query transformation

Real questions are underspecified. A `QueryTransformer` produces extra queries; `TransformingRetriever` searches with the original plus the
transformed ones and fuses the results (`.include_original(bool)`, `.max_queries(n)`, `.fusion(..)`, `.strict(bool)` — by default a failing
transformer degrades to the original query only).

| Transformer | Purpose |
|---|---|
| `LlmRewriter::new(llm)` | Turns "and what about its price?" into a standalone question using `Query::history`. |
| `LlmExpander::new(llm, count)` | Alternative phrasings for recall. |
| `LlmDecomposer::new(llm, max_parts)` | Splits a compound question into sub-questions. |
| `LlmStepBack::new(llm)` | Also searches the broader concept behind a very specific question. |
| `Hyde::new(llm)` | Hypothetical document embeddings: the model writes a plausible answer, which is embedded and searched. |
| `CombinedTransformer::new(vec![…])` | Several at once. |

```rust
use std::sync::Arc;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_rag::query::{CombinedTransformer, LlmExpander, LlmRewriter, TransformingRetriever};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{InMemoryVectorStore, Retriever, VectorRetriever};

let llm = Arc::new(ScriptedLlm::new(vec![]));
let base: Arc<dyn Retriever> = Arc::new(VectorRetriever::new(Arc::new(HashEmbedder::new(64)), Arc::new(InMemoryVectorStore::new())));
let smart = TransformingRetriever::new(
    base,
    Arc::new(CombinedTransformer::new(vec![Arc::new(LlmRewriter::new(llm.clone())), Arc::new(LlmExpander::new(llm, 3))])),
)
.max_queries(5);
```

Each transformer costs a model call per query: use them where recall matters more than latency, and put a `CachedRetriever` in front.

## Reranking

First-stage retrieval is cheap and approximate; a `Reranker` (`rerank(query, hits)`) reorders (and may drop) the candidates with a better signal.

| Reranker | Notes |
|---|---|
| `HttpReranker::new(HttpRerankerConfig::new(base_url, api_key, model))` (`rerank-http`) | Hosted cross-encoder (Cohere/Jina/Voyage-style). Best quality per cost. |
| `LlmReranker::new(llm)` | The model grades each passage 0–10 in one structured call. `.max_passage_chars`, `.max_candidates`. |
| `MmrReranker::new(embedder, lambda)` | Maximal marginal relevance: `lambda` 1.0 = pure relevance, lower = more diversity. |

`RerankingRetriever::new(inner, reranker).candidate_multiplier(4)` fetches 4× candidates, reranks, trims to the requested `top_k`.

## Graph, link, temporal, SQL and iterative retrieval

**Graph RAG** — answers multi-hop questions ("where is Alice's employer based?") that single-chunk similarity cannot. Ingest with
enrichment that extracts `entities`/`relations`, feed an `InMemoryGraph` via `Ingestor::graph(..)`, then
`GraphRetriever::new(graph).hops(2)` walks outward from entities named in the query. `graph.relations_about("Acme", 2)` returns facts;
`graph.communities(min_size)` clusters the graph, `CommunitySummarizer` writes a report per community, and `CommunityRetriever` answers
whole-corpus questions ("what are the main themes?") from those reports (recomputing only communities whose `signature()` changed).

`InMemoryGraph` is lost on restart. `PersistentGraph::open(store).await?` keeps the graph facts of each chunk in a `GraphStore`
(`InMemoryGraphStore`, `SqliteGraphStore` with `sqlite`, `PgGraphStore` from `ruxiq-store-postgres`), rebuilds the graph from it on open, and
is the `GraphIndex` you give the `Ingestor`; `graph()` is the live `InMemoryGraph` for `GraphRetriever`, and `reload()` picks up what other
processes ingested. Only chunks with entities or relations are stored.

```rust
use std::sync::Arc;
use ruxiq_rag::graph::{GraphRetriever, PersistentGraph, SqliteGraphStore};

let store = Arc::new(SqliteGraphStore::open(std::env::temp_dir().join("graph.db"))?);
let graph = Arc::new(PersistentGraph::open(store).await?);
// ingestor.graph(graph.clone()) keeps it up to date; retrieval reads the live graph
let retriever = GraphRetriever::new(graph.graph()).hops(2);
let _ = retriever;
```

**Link following** — `LinkEnricher` records hyperlinks/references per chunk at ingest; `LinkFollowingRetriever::new(inner).depth(1).decay(0.5).per_document(1).max_followed(6)` adds
the best passages of documents the top hits link to.

**Temporal** — `TemporalRetriever::new(inner, "published_at", half_life_days)` re-weights by recency (`recency_weight` 0–1),
`as_of(unix)` / `retrieve_as_of(query, unix)` answers "as it was at that date", `not_before(unix)` drops older chunks, and
`Undated::{Keep, Drop}` decides what to do with undated chunks. Timestamps in metadata may be Unix seconds or RFC 3339 (`parse_timestamp`).
Inject a `Clock` (`FixedClock(secs)`) to test recency deterministically.

**SQL** (`sqlite`) — `SqlRetriever::new(llm, database).tables(["orders"]).notes("amounts are cents").max_rows(50).attempts(3).sample_rows(2)`
has a model write a *read-only* query against the schema, runs it under an authorizer (only `SELECT`, only allowed tables, row and time
limits, no string or blob over 1 MiB) and returns the rows as hits. Errors go back to the model for another attempt.

**Iterative / agentic retrieval** — `IterativeRetriever::new(inner, grader, refiner)` retrieves, has an `LlmGrader` judge relevance and
sufficiency (`Grade { relevant, sufficient, missing }`), and while insufficient asks an `LlmRefiner` for a better query, up to
`max_iterations`, accumulating relevant passages. `run(&query)` also returns a `Trace` (rounds + `StopReason`) so you can see why it stopped.
`.fallback_to_best(true)` returns the best seen if nothing is judged sufficient; `.strict(true)` fails on grader/refiner errors instead of degrading.

```rust
use std::sync::Arc;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_rag::iterative::{IterativeRetriever, LlmGrader, LlmRefiner};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{InMemoryVectorStore, Query, Retriever, VectorRetriever};

let llm = Arc::new(ScriptedLlm::new(vec![]));
let base: Arc<dyn Retriever> = Arc::new(VectorRetriever::new(Arc::new(HashEmbedder::new(64)), Arc::new(InMemoryVectorStore::new())));
let iterative = IterativeRetriever::new(base, Arc::new(LlmGrader::new(llm.clone())), Arc::new(LlmRefiner::new(llm)))
    .max_iterations(3)
    .fallback_to_best(true);
let (hits, trace) = iterative.run(&Query::new("who runs the company that makes the Falcon engine?")).await?;
println!("{} hits after {} rounds ({:?})", hits.len(), trace.rounds.len(), trace.stopped);
```

## Context and answers

`ContextBuilder::new(max_tokens)` turns ranked hits into prompt text: drops duplicates, fits a token budget (a passage that does not fit is
skipped, and smaller later ones may still be added), numbers passages `[1]`, `[2]`, …, and returns the `Citation` map. `order(ContextOrder::Relevance | Document)` — document order
keeps passages from the same file in reading order. `guard(guard, GuardAction)` screens every passage for injected instructions. The returned
`Context { text, citations, token_count, hits, warnings }` is everything you need to prompt and to show sources.

`RagAnswerer` goes one step further: retrieve, build context, call the model with a system prompt that demands citations and treats
passages as untrusted data, and verify the result.

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_rag::answer::RagAnswerer;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{ContextBuilder, InMemoryVectorStore, KnowledgeBase};

let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?;
kb.ingest_documents(vec![Document::new(Source::new(SourceKind::Memory, "policy"), "Refunds are issued within 14 days.")]).await;

let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("Refunds take up to 14 days [1].")]));
let answerer = RagAnswerer::new(llm, kb.retriever()).top_k(4).temperature(0.1).context_builder(ContextBuilder::new(3000));

let answer = answerer.answer("How long do refunds take?", &[]).await?;
println!("{}", answer.text);
assert!(answer.grounded);                               // false = nothing retrieved, the model was NOT called
for c in &answer.cited { println!("[{}] {}", c.index, c.source_uri); }
assert!(answer.invalid_citations.is_empty(), "the model cited passages that do not exist");
```

`Answer { text, context, cited, invalid_citations, grounded, model, usage }`. When nothing is retrieved the answerer says so without calling the
model — no invented answers. `answer_query(query)` (and `answer_query_stream`) retrieves with a `Query` you build: its `access` context
(**required** when the knowledge base has access control — `answer` alone is refused there), `filter`, `top_k` and `min_score`. Vector
search always returns its nearest neighbours, however far, so set `min_score` to let off-topic questions end in "not found" instead of a
model call over unrelated passages (with hybrid RRF search the fused scores are small; see Retrieval).

```rust,ignore
let q = Query::new("How long is parental leave?").top_k(6).access(AccessContext::new("acme").principal("user:alice"));
let answer = answerer.answer_query(q).await?;
``` `answer_stream` returns the `Context` immediately plus a token stream. Override `system_prompt`
only if you keep the citation and untrusted-data rules.

## Security: access control, injection, PII

**Multi-tenant access control.** Tag chunks at ingest (`Ingestor::tenant("acme")`, and an `acl` metadata list of principals, `"*"` =
everyone in the tenant). Query with an `AccessContext::new("acme").principal("user:alice").principal("group:finance")`.
`SecureRetriever` (or `KnowledgeBase::with_access_control()`) pushes the filter *into the store query* and re-checks every hit afterwards
(`denied()` counts hits the post-check dropped — non-zero means a store ignored a filter; alert on it). A query without an `AccessContext` is an
error, never "all documents".

```rust
use std::sync::Arc;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{AccessContext, InMemoryVectorStore, KnowledgeBase, Query};

let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?
    .with_tenant("acme")
    .with_access_control();
kb.ingest_documents(vec![
    Document::new(Source::new(SourceKind::Memory, "hr/salaries"), "Salary bands for 2025").metadata("acl", vec!["group:hr"]),
    Document::new(Source::new(SourceKind::Memory, "wiki/lunch"), "Lunch is at noon").metadata("acl", vec!["*"]),
]).await;

let alice = AccessContext::new("acme").principal("user:alice").principal("group:eng");
let hits = kb.search(&Query::new("salary bands").access(alice)).await?;
assert!(hits.iter().all(|h| h.chunk.source.uri != "hr/salaries"));
```

**Prompt-injection defence.** Retrieved text is attacker-controlled data. An `InjectionGuard` (`HeuristicGuard`: phrase and structure
rules such as "ignore previous instructions", fake system tags, hidden-text tricks; extend with `.rule(name, regex)`) inspects passages; `GuardAction`
`Flag` (keep, report in `Context::warnings`), `Redact` (replace the offending spans) or `Drop` (omit the passage). Heuristics reduce risk but do
not eliminate it — combine with least-privilege tools and approvals.

**PII.** `PatternRedactor` at ingest (above); see `ruxiq-sec` for guards on live traffic.

## Using RAG from agents

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{ContextBuilder, InMemoryVectorStore, KnowledgeBase};

let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?
    .with_context_builder(ContextBuilder::new(3000));

// `tool()` gives a RetrieverTool; `into_agent_tool()` (feature agent-tool) makes it a ruxiq-tools Tool.
let search = kb.tool("search_docs", "Search the product documentation. Returns numbered passages; cite them as [n].")
    .default_top_k(5)
    .max_top_k(10);
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .system_prompt("Answer using search_docs. Cite sources like [1]. Say so when the docs don't cover it.")
    .tool(Arc::new(search.into_agent_tool()))
    .build()?;
```

`RetrieverTool::scoped_to(filter)` pins a filter the model cannot override (per-tenant tools); `AgentRetrieverTool::with_spec(|s| { … })` adjusts
the `ToolSpec` (timeouts, required permission). The tool schema exposes `query`, optional `top_k` (at most `max_top_k`; a larger value is refused with a message the model can act on) and no filter at all
— the model cannot widen access. **Tool vs. pipeline:** use `RagAnswerer` when every question needs retrieval (cheaper, one model call);
use the tool when the model should decide whether and what to search (multi-step research, mixed with other tools).

## Multiple collections

When documents belong in different embedding spaces (code vs. prose, different languages or models), `CollectionRouter` sends each
document to the first `Collection` whose `DocMatcher` accepts it and searches across all:

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{Collection, CollectionRouter, DocMatcher, InMemoryVectorStore};

let router = CollectionRouter::new()
    .collection(Collection::vector("code", DocMatcher::extensions(["rs", "py"]), Arc::new(HashEmbedder::new(128)), Arc::new(InMemoryVectorStore::new()))?)
    .collection(Collection::vector("prose", DocMatcher::custom(|_| true), Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?);   // catch-all last
let retriever = router.retriever();
let _ = retriever;
```

## Evaluation

Measure retrieval before tuning it. A `GoldSet` is a JSON-persistable list of `GoldQuery { query, relevant: Vec<Judgment> }` where
`Judgment` is `Source(uri)`, `TextContains(str)` or `Chunk(id)`.

```rust
use std::sync::Arc;
use ruxiq_rag::eval::{evaluate, GoldQuery, GoldSet, Judgment};
use ruxiq_rag::compare::compare;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase};

let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?;
kb.ingest_documents(vec![Document::new(Source::new(SourceKind::Memory, "faq/refunds"), "Refunds are issued within 14 days.")]).await;

let gold = GoldSet::new(vec![GoldQuery::new("how long do refunds take", vec![Judgment::Source("faq/refunds".into())])]);
let baseline = evaluate(kb.retriever().as_ref(), &gold.queries, 5).await?;
println!("recall@5 {:.2}  precision {:.2}  MRR {:.2}  nDCG {:.2}  hit-rate {:.2}",
    baseline.mean.recall, baseline.mean.precision, baseline.mean.mrr, baseline.mean.ndcg, baseline.mean.hit_rate);

// After changing a setting, compare the two runs; `significant` applies a paired test.
let candidate = evaluate(kb.retriever().as_ref(), &gold.queries, 5).await?;
let cmp = compare(&baseline, &candidate)?;
if let Some(m) = cmp.metric("recall") { println!("recall Δ {:+.3} significant={}", m.delta, m.significant(0.05)); }
```

**Answer quality** — `AnswerJudge::new(llm)` scores a `RagSample { question, answer, contexts, reference }` on faithfulness (is every claim supported by the
passages?), answer relevance, context precision (rank-aware) and — with a reference — correctness, as `AnswerMetrics` (each 0–1 or `None` when
it could not be judged). `evaluate_answers(&answerer, &judge, &cases)` runs `AnswerCase`s end to end. LLM judges are noisy: use fixed
temperature, a strong judge model, and many cases.

## Operations: metrics, migrations, cancellation

**Metrics**: share one `RagMetrics::new()`; wrap with `ObservedRetriever::new(inner, metrics)` and `ObservedEmbedder`; call
`metrics.record_ingest(&report)` / `record_answer(&answer)`. `metrics.snapshot().to_prometheus("myapp_rag")` renders the Prometheus
text format; `Histogram`/`HistogramSnapshot::quantile_ms(0.95)` give latency percentiles.

**Changing the embedding model** is a migration, not an edit — vectors from different models are incomparable and the store refuses mixed
use. `reembed(source, target, embedder, ReembedOptions::new().batch_size(256).cancel_with(token), on_progress)` streams
all chunks from the old store into a new one using the new model; `MigrationProgress.cursor` can be saved and passed to `.resume_from(cursor)`
after a crash. Cut over by switching the store the application uses once `MigrationReport` looks right.

**Cancellation**: `CancelToken` stops ingestion or migration at the next safe point (never mid-document); the report says `cancelled: true`.

## Errors

`RagError`: `Config`, `Io{path,source}`, `Embedding(ModelError)`, `Store`, `DimensionMismatch{expected,actual}`, `ModelMismatch{expected,actual}`,
`InvalidInput`, `Parse`, `Rerank`, `Enrich`, `Llm` (unusable model output), `AccessDenied`, and others. Ingestion errors are per document inside
`IngestReport::failures`; retrieval errors are returned. Embedding errors keep `ModelError`'s retry classification (see `ruxiq-models`).

## Writing your own components

```rust,items
use async_trait::async_trait;
use ruxiq_rag::model::Hit;
use ruxiq_rag::{Query, Result, Retriever, Reranker};

/// Boosts chunks from a preferred source.
pub struct PreferSource(pub String);

#[async_trait]
impl Reranker for PreferSource {
    fn name(&self) -> &str { "prefer-source" }
    async fn rerank(&self, _query: &str, mut hits: Vec<Hit>) -> Result<Vec<Hit>> {
        for h in &mut hits {
            if h.chunk.source.uri.starts_with(&self.0) { h.score *= 1.5; }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(hits)
    }
}

/// A retriever that always returns nothing (a null object for tests).
pub struct Nothing;

#[async_trait]
impl Retriever for Nothing {
    fn name(&self) -> &str { "nothing" }
    async fn retrieve(&self, _query: &Query) -> Result<Vec<Hit>> { Ok(vec![]) }
}
```

`Reranker` and `Retriever` are the usual extension points; `Loader`, `Parser`, `Chunker`, `Enricher`, `QueryTransformer`, `VectorStore`,
`KeywordIndex`, `Redactor`, `InjectionGuard`, `DedupIndex`, `IngestCheckpoint`, `EmbeddingCache` and `Tokenizer` work the same way. A `Reranker`
returned order should be best-first; the wrapping `RerankingRetriever` renumbers `rank` for you.

**Check it** with the matching suite from `ruxiq-testkit` (feature `rag`): `conformance::vector_store`, `keyword_index`, `chunk_store`,
`retriever`, `reranker`, `chunker`, `parser` and `loader`. Every built-in component runs the same suite, so a component that passes is a
drop-in replacement (see `testkit.md`).

## Production notes

- **Pick the embedding model once.** Changing it means a `reembed` migration. Pin the model name in config; call `verify_embedder` at startup.
- **Hybrid + rerank beats either alone** for most corpora. Start with `with_hybrid_search` and an `HttpReranker`; measure with a `GoldSet` before adding anything fancier.
- **Chunk for your content**: markdown/code chunkers for structured content, recursive for prose; 300–500 tokens with ~10% overlap is a sane start.
- **Never skip access control in multi-tenant systems**; enforce it in the retriever (as above), not in application code after the fact.
- **Treat retrieved text as hostile**: injection guard, untrusted-data prompt, least-privilege tools, approvals for risky actions.
- **Run ingestion as a job** (`ruxiq-worker`) with a `FileCheckpoint`, a `CancelToken`, and `sync` for sources that delete documents; alert on `failures` and on `removals_skipped`.
- **Cache** query embeddings (`CachedEmbedder`), retrieval results (`CachedRetriever`, invalidate on ingest) and enrichment (SQLite cache) — each saves the most expensive thing in its stage.
- **Observe**: export `RagMetrics` and watch p95 retrieval latency, empty-result rate, `SecureRetriever::denied()`, and ingestion failures.
- **Scale-out**: in-memory and SQLite stores are single-node; when several processes serve the same index use PostgreSQL (`PgVectorStore`, `PgKeywordIndex`, `PgGraphStore`), Qdrant, or your own implementation of the traits.
