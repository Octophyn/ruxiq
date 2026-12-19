//! The embedding suite: `conformance::embedding(&my_embedder, EmbeddingOptions::new()).await`.

use std::time::Duration;

use futures_util::future::join_all;
use ruxiq_models::embedding::EmbeddingModel;

/// How to judge an embedding model in the [`embedding`] suite.
///
/// ```ignore
/// let opts = EmbeddingOptions::new().expect_semantic(true).tolerance(1e-3);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EmbeddingOptions {
    /// Check that related texts are closer than unrelated ones. Leave off for test doubles without meaning.
    pub expect_semantic: bool,
    /// How far (as `1 - cosine similarity`) a batched vector may be from the same text embedded alone.
    /// Hosted models batch on different hardware paths, so allow a little.
    pub tolerance: f32,
    /// Characters in the long-text scenario. The model must either embed it (truncating is fine) or refuse it
    /// with a non-retryable error.
    pub long_text_chars: usize,
    /// Upper bound for each call.
    pub time_limit: Duration,
}

impl EmbeddingOptions {
    /// No semantic check, tolerance `1e-3`, a 20 000 character long text, 120 s per call.
    pub fn new() -> Self {
        Self {
            expect_semantic: false,
            tolerance: 1e-3,
            long_text_chars: 20_000,
            time_limit: Duration::from_secs(120),
        }
    }

    /// The model understands meaning: related texts must be closer than unrelated ones.
    pub fn expect_semantic(mut self, yes: bool) -> Self {
        self.expect_semantic = yes;
        self
    }

    /// How far repeated embeddings of the same text may differ.
    pub fn tolerance(mut self, tolerance: f32) -> Self {
        self.tolerance = tolerance.max(0.0);
        self
    }

    /// Length of the long text the model must accept (or refuse with a clear error).
    pub fn long_text_chars(mut self, n: usize) -> Self {
        self.long_text_chars = n;
        self
    }

    /// Upper bound for each call.
    pub fn time_limit(mut self, limit: Duration) -> Self {
        self.time_limit = limit;
        self
    }
}

impl Default for EmbeddingOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Checks an [`EmbeddingModel`] against the contract RAG, memory and the semantic cache rely on.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_embedder_conforms() {
///     let e = MyEmbedder::connect().await.unwrap();
///     ruxiq_testkit::conformance::embedding(&e, EmbeddingOptions::new().expect_semantic(true)).await;
/// }
/// ```
///
/// Scenarios: `model()` is non-empty; vectors are non-empty, finite and non-zero, with one dimension for every text
/// and call (`embed_query` included); `batch_embed` of n texts returns n vectors in input order, each matching `embed` of the same text (within
/// `tolerance`), duplicates included; an empty batch returns no vectors; Unicode text embeds; a long text embeds or is
/// refused with a non-retryable error; concurrent calls agree with sequential ones; with `expect_semantic`, a
/// paraphrase is closer than an unrelated text.
pub async fn embedding<E: EmbeddingModel + ?Sized>(model: &E, options: EmbeddingOptions) {
    let limit = options.time_limit;
    let name = model.model().to_owned();
    assert!(!name.trim().is_empty(), "[names] model() is not empty");

    // single texts
    let one = within(limit, "[embed]", model.embed("The cat sat on the mat."))
        .await
        .unwrap_or_else(|e| panic!("[embed] a short text embeds: {e}"));
    let dims = one.len();
    assert!(dims > 0, "[embed] the vector is not empty");
    usable(&one, "[embed]");

    // queries may be embedded differently, but into the same space
    let query = within(
        limit,
        "[query]",
        model.embed_query("Where did the cat sit?"),
    )
    .await
    .unwrap_or_else(|e| panic!("[query] a query embeds: {e}"));
    assert_eq!(
        query.len(),
        dims,
        "[query] embed_query has the same dimensions as embed"
    );
    usable(&query, "[query]");

    // batches: order, count, agreement with single calls
    let texts: Vec<String> = [
        "Rust is a systems programming language.",
        "Bananas are rich in potassium.",
        "The stock market closed higher today.",
        "Rust is a systems programming language.",
    ]
    .map(String::from)
    .to_vec();
    let batch = within(limit, "[batch]", model.batch_embed(&texts))
        .await
        .unwrap_or_else(|e| panic!("[batch] a batch embeds: {e}"));
    assert_eq!(batch.len(), texts.len(), "[batch] one vector per text");
    for (i, (text, v)) in texts.iter().zip(&batch).enumerate() {
        assert_eq!(v.len(), dims, "[dims] every vector has the same dimension");
        usable(v, "[batch]");
        let single = within(limit, "[batch]", model.embed(text))
            .await
            .unwrap_or_else(|e| panic!("[batch] embed succeeds: {e}"));
        let sim = cosine(v, &single);
        assert!(
            sim >= 1.0 - options.tolerance,
            "[batch] vector {i} is the embedding of text {i} (in input order): cosine to `embed` is {sim}"
        );
    }
    let dup = cosine(&batch[0], &batch[3]);
    assert!(
        dup >= 1.0 - options.tolerance,
        "[batch] the same text twice in a batch gets the same vector (cosine {dup})"
    );

    let empty = within(limit, "[empty batch]", model.batch_embed(&[]))
        .await
        .unwrap_or_else(|e| panic!("[empty batch] an empty batch is not an error: {e}"));
    assert!(empty.is_empty(), "[empty batch] returns no vectors");

    // awkward input
    let unicode = "héllo wörld — 你好世界 🌍👩‍👩‍👧 مرحبا بالعالم \u{0301}\u{200d}";
    let v = within(limit, "[unicode]", model.embed(unicode))
        .await
        .unwrap_or_else(|e| panic!("[unicode] Unicode text embeds: {e}"));
    assert_eq!(v.len(), dims, "[dims] Unicode text has the same dimension");
    usable(&v, "[unicode]");

    let long: String = "Embeddings turn text into vectors for retrieval. "
        .chars()
        .cycle()
        .take(options.long_text_chars)
        .collect();
    match within(limit, "[long text]", model.embed(&long)).await {
        Ok(v) => {
            assert_eq!(v.len(), dims, "[dims] a long text has the same dimension");
            usable(&v, "[long text]");
        }
        Err(e) => assert!(
            !e.is_retryable(),
            "[long text] a refused long text is a non-retryable error, got {e}"
        ),
    }

    // concurrency
    let concurrent = within(
        limit,
        "[concurrent]",
        join_all(texts.iter().map(|t| model.embed(t))),
    )
    .await;
    for (i, r) in concurrent.into_iter().enumerate() {
        let v = r.unwrap_or_else(|e| panic!("[concurrent] concurrent calls succeed: {e}"));
        let sim = cosine(&v, &batch[i]);
        assert!(
            sim >= 1.0 - options.tolerance,
            "[concurrent] concurrent calls get the same vectors as sequential ones (text {i}: cosine {sim})"
        );
    }

    assert_eq!(
        model.model(),
        name,
        "[names] model() names the model consistently (it is stored next to the vectors)"
    );

    if options.expect_semantic {
        let near = within(
            limit,
            "[semantic]",
            model.embed("A cat was sitting on the mat."),
        )
        .await
        .unwrap_or_else(|e| panic!("[semantic] embed succeeds: {e}"));
        let far = within(
            limit,
            "[semantic]",
            model.embed("Quarterly revenue grew by eight percent."),
        )
        .await
        .unwrap_or_else(|e| panic!("[semantic] embed succeeds: {e}"));
        let (a, b) = (cosine(&one, &near), cosine(&one, &far));
        assert!(
            a > b,
            "[semantic] a paraphrase is closer than an unrelated text ({a} vs {b})"
        );
    }
}

async fn within<T>(
    limit: Duration,
    scenario: &str,
    fut: impl std::future::Future<Output = T>,
) -> T {
    tokio::time::timeout(limit, fut)
        .await
        .unwrap_or_else(|_| panic!("{scenario} answered within {limit:?}"))
}

fn usable(v: &[f32], scenario: &str) {
    assert!(
        v.iter().all(|x| x.is_finite()),
        "{scenario} every component is finite"
    );
    assert!(
        v.iter().any(|x| *x != 0.0),
        "{scenario} the vector is not all zeros (cosine similarity needs a length)"
    );
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}
