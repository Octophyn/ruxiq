//! Operating a knowledge base over time: changing embedding models, guarding
//! against mismatched ones, and stopping long jobs cleanly.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ruxiq_models::embedding::EmbeddingModel;

use crate::error::{RagError, Result};
use crate::model::EmbeddedChunk;
use crate::store::VectorStore;

/// Asks a long-running job (ingestion, migration) to stop at the next safe point.
/// Clones share one flag.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    /// A token that is not cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Asks the job to stop.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// Whether it was asked to stop.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Fails fast when `embedder` cannot be used with what `store` already holds:
/// a different model name, or vectors of a different size. Call it at startup
/// so a changed embedding configuration is caught before it silently corrupts
/// search quality (or fails on the first query).
pub async fn verify_embedder(store: &dyn VectorStore, embedder: &dyn EmbeddingModel) -> Result<()> {
    let info = store.info().await?;
    if let Some(stored) = &info.embedding_model
        && stored != embedder.model()
    {
        return Err(RagError::ModelMismatch {
            expected: stored.clone(),
            actual: embedder.model().to_owned(),
        });
    }
    if let Some(dims) = info.dimensions {
        let probe = embedder.embed("dimension check").await?;
        if probe.len() != dims {
            return Err(RagError::DimensionMismatch {
                expected: dims,
                actual: probe.len(),
            });
        }
    }
    Ok(())
}

/// How [`reembed`] runs.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct ReembedOptions {
    /// Chunks embedded per model request (default 64).
    pub batch_size: usize,
    /// Cursor from an earlier, interrupted run's [`MigrationReport::cursor`].
    pub resume_from: Option<String>,
    /// Stops the migration at the next batch.
    pub cancel: Option<CancelToken>,
}

impl ReembedOptions {
    /// Batches of 64, from the start.
    pub fn new() -> Self {
        Self {
            batch_size: 64,
            ..Self::default()
        }
    }

    /// Chunks per model request.
    pub fn batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.max(1);
        self
    }

    /// Carries on from an earlier run's cursor.
    pub fn resume_from(mut self, cursor: impl Into<String>) -> Self {
        self.resume_from = Some(cursor.into());
        self
    }

    /// Stops when `token` is cancelled.
    pub fn cancel_with(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }
}

/// Reported after every migrated batch; persist `cursor` to survive a crash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationProgress {
    /// Chunks migrated by this run so far.
    pub chunks: usize,
    /// Where the next run should resume; `None` when everything is done.
    pub cursor: Option<String>,
}

/// What a migration did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MigrationReport {
    /// Chunks migrated.
    pub chunks: usize,
    /// Batches made.
    pub batches: usize,
    /// Resume position; `None` once complete.
    pub cursor: Option<String>,
    /// Everything was migrated.
    pub completed: bool,
    /// It stopped on request.
    pub cancelled: bool,
}

/// Copies every chunk of `source` into `target`, embedding it again with `embedder`.
///
/// Chunks (text, metadata, tenant and ACL included) live in the source store,
/// so the original documents are not needed. Text is embedded the way ingestion
/// does it, including any enrichment context. Create a fresh `target` (a new
/// collection or file), run this, then switch your application to it: nothing
/// is changed in `source`.
///
/// The target must be empty or already use `embedder`'s model. The job is
/// resumable: `on_progress` receives a cursor after each batch, and passing
/// it back through [`ReembedOptions::resume_from`] continues where it stopped.
/// Re-running a batch is harmless because upserts replace by chunk id.
pub async fn reembed(
    source: &dyn VectorStore,
    target: &dyn VectorStore,
    embedder: &dyn EmbeddingModel,
    options: ReembedOptions,
    mut on_progress: impl FnMut(&MigrationProgress) + Send,
) -> Result<MigrationReport> {
    if let Ok(info) = target.info().await
        && let Some(existing) = info.embedding_model
        && existing != embedder.model()
    {
        return Err(RagError::ModelMismatch {
            expected: existing,
            actual: embedder.model().to_owned(),
        });
    }
    let batch = options.batch_size.max(1);
    let mut report = MigrationReport {
        cursor: options.resume_from.clone(),
        ..Default::default()
    };

    loop {
        if options
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
        {
            report.cancelled = true;
            return Ok(report);
        }
        let page = source.scan(report.cursor.as_deref(), batch).await?;
        if !page.chunks.is_empty() {
            let texts: Vec<String> = page
                .chunks
                .iter()
                .map(|c| c.indexed_text().into_owned())
                .collect();
            let vectors = embedder.batch_embed(&texts).await?;
            if vectors.len() != texts.len() {
                return Err(RagError::Store(format!(
                    "embedder returned {} vectors for {} chunks",
                    vectors.len(),
                    texts.len()
                )));
            }
            let items = page
                .chunks
                .into_iter()
                .zip(vectors)
                .map(|(chunk, vector)| EmbeddedChunk {
                    chunk,
                    vector,
                    embedding_model: embedder.model().to_owned(),
                })
                .collect::<Vec<_>>();
            report.chunks += items.len();
            report.batches += 1;
            target.upsert(items).await?;
        }
        report.cursor = page.next;
        on_progress(&MigrationProgress {
            chunks: report.chunks,
            cursor: report.cursor.clone(),
        });
        if report.cursor.is_none() {
            report.completed = true;
            return Ok(report);
        }
    }
}
