use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use serde_json::Value;

use super::TemplateError;
use super::chat::{ChatTemplate, Histories};
use super::text::{PromptTemplate, Vars, value_text};
use crate::embedding::EmbeddingModel;
use crate::error::ModelError;
use crate::prompt::Message;

/// One few-shot example: the variables its example template is rendered with.
///
/// ```
/// use ruxiq_models::template::{Example, Vars};
///
/// let a = Example::pair("2+2", "4");
/// let b = Example::new(Vars::new().set("input", "2+2").set("output", "4"));
/// assert_eq!(a, b);
/// assert_eq!(a.text(), "2+2\n4");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    vars: Vars,
}

impl Example {
    /// An example with the given variables.
    ///
    /// ```
    /// use ruxiq_models::template::{Example, Vars};
    /// let e = Example::new(Vars::new().set("q", "hi"));
    /// assert_eq!(e.vars().len(), 1);
    /// ```
    pub fn new(vars: Vars) -> Self {
        Self { vars }
    }

    /// An example with the variables `input` and `output`.
    ///
    /// ```
    /// use ruxiq_models::template::Example;
    /// let e = Example::pair("hello", "bonjour");
    /// assert_eq!(e.vars().get("output"), Some(&serde_json::json!("bonjour")));
    /// ```
    pub fn pair(input: impl Into<String>, output: impl Into<String>) -> Self {
        Self::new(
            Vars::new()
                .set("input", input.into())
                .set("output", output.into()),
        )
    }

    /// The example's variables.
    ///
    /// ```
    /// use ruxiq_models::template::Example;
    /// assert!(Example::pair("a", "b").vars().get("input").is_some());
    /// ```
    pub fn vars(&self) -> &Vars {
        &self.vars
    }

    /// All top-level values as text (strings verbatim, other values as JSON), joined by newlines in key order.
    /// Used by the built-in selectors for similarity and length.
    ///
    /// ```
    /// use ruxiq_models::template::Example;
    /// assert_eq!(Example::pair("a", "b").text(), "a\nb");
    /// ```
    pub fn text(&self) -> String {
        join_values(self.vars.as_json().values())
    }

    fn text_of(&self, keys: &[String]) -> String {
        join_values(keys.iter().filter_map(|k| self.vars.get(k)))
    }
}

fn join_values<'a>(values: impl Iterator<Item = &'a Value>) -> String {
    values
        .map(|v| value_text(v).into_owned())
        .collect::<Vec<_>>()
        .join("\n")
}

impl From<Vars> for Example {
    fn from(vars: Vars) -> Self {
        Self::new(vars)
    }
}

/// Chooses which examples to show for an input, most relevant first.
///
/// Returns indexes into `examples`, at most `k` of them. Object safe: [`FewShot`] holds an
/// `Arc<dyn ExampleSelector>`.
///
/// ```
/// use async_trait::async_trait;
/// use ruxiq_models::template::{Example, ExampleSelector, TemplateError};
///
/// /// Picks the most recent examples.
/// struct LastK;
///
/// #[async_trait]
/// impl ExampleSelector for LastK {
///     async fn select(&self, _input: &str, examples: &[Example], k: usize) -> Result<Vec<usize>, TemplateError> {
///         Ok((0..examples.len()).rev().take(k).collect())
///     }
/// }
/// ```
#[async_trait]
pub trait ExampleSelector: Send + Sync {
    /// Indexes of the chosen examples, in the order they should appear.
    async fn select(
        &self,
        input: &str,
        examples: &[Example],
        k: usize,
    ) -> Result<Vec<usize>, TemplateError>;
}

#[async_trait]
impl<T: ExampleSelector + ?Sized> ExampleSelector for Arc<T> {
    async fn select(
        &self,
        input: &str,
        examples: &[Example],
        k: usize,
    ) -> Result<Vec<usize>, TemplateError> {
        (**self).select(input, examples, k).await
    }
}

/// The first `k` examples, in their original order (the default selector).
///
/// ```
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), ruxiq_models::template::TemplateError> {
/// use ruxiq_models::template::{Example, ExampleSelector, FirstK};
/// let examples = vec![Example::pair("a", "1"), Example::pair("b", "2"), Example::pair("c", "3")];
/// assert_eq!(FirstK.select("x", &examples, 2).await?, [0, 1]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct FirstK;

#[async_trait]
impl ExampleSelector for FirstK {
    async fn select(
        &self,
        _input: &str,
        examples: &[Example],
        k: usize,
    ) -> Result<Vec<usize>, TemplateError> {
        Ok((0..examples.len().min(k)).collect())
    }
}

/// Keeps examples, in the order another selector ranks them, while their total [`Example::text`] length (in
/// characters) fits in a budget; stops at the first one that does not fit.
///
/// ```
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), ruxiq_models::template::TemplateError> {
/// use ruxiq_models::template::{Example, ExampleSelector, MaxChars};
/// let examples = vec![Example::pair("aaaa", "1"), Example::pair("bbbb", "2"), Example::pair("c", "3")];
/// // each of the first two is 6 characters ("aaaa\n1")
/// assert_eq!(MaxChars::new(13).select("x", &examples, 10).await?, [0, 1]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct MaxChars {
    budget: usize,
    inner: Arc<dyn ExampleSelector>,
}

impl MaxChars {
    /// A budget of `budget` characters over [`FirstK`] ordering.
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            inner: Arc::new(FirstK),
        }
    }

    /// Ranks with `inner` (for example a [`SemanticSelector`]) before applying the budget.
    ///
    /// ```
    /// use ruxiq_models::template::{FirstK, MaxChars};
    /// let selector = MaxChars::new(2_000).over(FirstK);
    /// # let _ = selector;
    /// ```
    pub fn over(mut self, inner: impl ExampleSelector + 'static) -> Self {
        self.inner = Arc::new(inner);
        self
    }
}

impl fmt::Debug for MaxChars {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaxChars")
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl ExampleSelector for MaxChars {
    async fn select(
        &self,
        input: &str,
        examples: &[Example],
        k: usize,
    ) -> Result<Vec<usize>, TemplateError> {
        let ranked = self.inner.select(input, examples, examples.len()).await?;
        let mut used = 0usize;
        let mut out = Vec::new();
        for index in ranked.into_iter().take(k) {
            let example = examples.get(index).ok_or(TemplateError::InvalidSelection {
                index,
                len: examples.len(),
            })?;
            let len = example.text().chars().count();
            if used + len > self.budget {
                break;
            }
            used += len;
            out.push(index);
        }
        Ok(out)
    }
}

/// The `k` examples most similar to the input (cosine similarity of embeddings), most similar first; ties keep
/// the original order.
///
/// Example embeddings are computed lazily on first use, in one batch together with the input, and cached by
/// text, so later calls only embed the input (and any example not seen before). The cache lives as long as the
/// selector.
///
/// By default an example is embedded as [`Example::text`]; [`SemanticSelector::keys`] restricts it to some
/// variables (typically just the input).
///
/// ```
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), ruxiq_models::template::TemplateError> {
/// use std::sync::Arc;
/// use ruxiq_models::template::{Example, ExampleSelector, SemanticSelector};
///
/// let embedder = Arc::new(ruxiq_testkit::HashEmbedder::default()); // any `Arc<dyn EmbeddingModel>`
/// let selector = SemanticSelector::new(embedder).keys(["input"]);
/// let examples = vec![Example::pair("the weather is cold", "brr"), Example::pair("a red apple", "fruit")];
/// assert_eq!(selector.select("green apple", &examples, 1).await?, [1]);
/// # Ok(())
/// # }
/// ```
pub struct SemanticSelector {
    embedder: Arc<dyn EmbeddingModel>,
    keys: Option<Vec<String>>,
    cache: Mutex<HashMap<String, Arc<Vec<f32>>>>,
}

impl SemanticSelector {
    /// Selects with embeddings from `embedder`.
    pub fn new(embedder: Arc<dyn EmbeddingModel>) -> Self {
        Self {
            embedder,
            keys: None,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Embeds only these example variables (joined by newlines) instead of all of them.
    pub fn keys<I, S>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.keys = Some(keys.into_iter().map(Into::into).collect());
        self
    }

    fn example_text(&self, example: &Example) -> String {
        match &self.keys {
            Some(keys) => example.text_of(keys),
            None => example.text(),
        }
    }
}

impl fmt::Debug for SemanticSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SemanticSelector")
            .field("model", &self.embedder.model())
            .field("keys", &self.keys)
            .finish_non_exhaustive()
    }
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

#[async_trait]
impl ExampleSelector for SemanticSelector {
    async fn select(
        &self,
        input: &str,
        examples: &[Example],
        k: usize,
    ) -> Result<Vec<usize>, TemplateError> {
        if examples.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = examples.iter().map(|e| self.example_text(e)).collect();
        let mut batch: Vec<String> = {
            let cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            let mut missing: Vec<String> = texts
                .iter()
                .filter(|t| !cache.contains_key(*t))
                .cloned()
                .collect();
            missing.sort();
            missing.dedup();
            missing
        };
        batch.push(input.to_owned());
        let mut vectors = self.embedder.batch_embed(&batch).await?;
        if vectors.len() != batch.len() {
            return Err(ModelError::Provider {
                status: None,
                message: format!(
                    "embedding model returned {} vectors for {} texts",
                    vectors.len(),
                    batch.len()
                ),
            }
            .into());
        }
        let query = vectors.pop().unwrap_or_default();
        batch.pop();

        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        for (text, vector) in batch.into_iter().zip(vectors) {
            cache.insert(text, Arc::new(vector));
        }
        let mut scored: Vec<(usize, f32)> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| (i, cache.get(t).map_or(0.0, |v| cosine(&query, v))))
            .collect();
        drop(cache);
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(scored.into_iter().take(k).map(|(i, _)| i).collect())
    }
}

/// Few-shot examples rendered with an example template.
///
/// `F` is the format of one example: a [`PromptTemplate`] (examples render to one string, joined by a
/// [separator](FewShot::separator)) or a [`ChatTemplate`] (examples render to messages, ready to splice into a
/// [`ChatTemplate::history`] slot). Selection defaults to [`FirstK`] with no limit.
///
/// ```
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), ruxiq_models::template::TemplateError> {
/// use ruxiq_models::template::{ChatTemplate, Example, FewShot, Histories, PromptTemplate, Vars};
///
/// let examples = vec![Example::pair("happy", "sad"), Example::pair("tall", "short")];
///
/// // as text
/// let text = FewShot::new(examples.clone(), PromptTemplate::new("Input: {input}\nOutput: {output}")?).k(1);
/// assert_eq!(text.render("big").await?, "Input: happy\nOutput: sad");
///
/// // as messages, spliced into a chat template
/// let shots = FewShot::new(examples, ChatTemplate::new().user("{input}")?.assistant("{output}")?);
/// let chat = ChatTemplate::new().system("Give the antonym.")?.history("examples").user("{word}")?;
/// let histories = Histories::new().set("examples", shots.render("big").await?);
/// let messages = chat.render(&Vars::new().set("word", "big"), &histories)?;
/// assert_eq!(messages.len(), 6);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FewShot<F> {
    examples: Vec<Example>,
    format: F,
    selector: Arc<dyn ExampleSelector>,
    k: usize,
    separator: String,
}

impl<F> FewShot<F> {
    /// Examples rendered with `format`, selected by [`FirstK`] with no limit.
    pub fn new(examples: Vec<Example>, format: F) -> Self {
        Self {
            examples,
            format,
            selector: Arc::new(FirstK),
            k: usize::MAX,
            separator: "\n\n".to_owned(),
        }
    }

    /// Uses `selector` to choose examples.
    pub fn selector(mut self, selector: impl ExampleSelector + 'static) -> Self {
        self.selector = Arc::new(selector);
        self
    }

    /// Shows at most `k` examples.
    pub fn k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// All examples.
    pub fn examples(&self) -> &[Example] {
        &self.examples
    }

    /// The examples chosen for `input`, in display order.
    ///
    /// ```
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), ruxiq_models::template::TemplateError> {
    /// use ruxiq_models::template::{Example, FewShot, PromptTemplate};
    /// let shots = FewShot::new(vec![Example::pair("a", "1"), Example::pair("b", "2")], PromptTemplate::new("{input}")?).k(1);
    /// assert_eq!(shots.select("x").await?, [&Example::pair("a", "1")]);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn select(&self, input: &str) -> Result<Vec<&Example>, TemplateError> {
        let len = self.examples.len();
        self.selector
            .select(input, &self.examples, self.k)
            .await?
            .into_iter()
            .take(self.k)
            .map(|index| {
                self.examples
                    .get(index)
                    .ok_or(TemplateError::InvalidSelection { index, len })
            })
            .collect()
    }
}

impl FewShot<PromptTemplate> {
    /// The text placed between rendered examples (default: a blank line).
    pub fn separator(mut self, separator: impl Into<String>) -> Self {
        self.separator = separator.into();
        self
    }

    /// Renders the examples chosen for `input`, joined by the separator.
    pub async fn render(&self, input: &str) -> Result<String, TemplateError> {
        let parts = self
            .select(input)
            .await?
            .into_iter()
            .map(|e| self.format.render(e.vars()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(parts.join(&self.separator))
    }
}

impl FewShot<ChatTemplate> {
    /// Renders the examples chosen for `input` as one list of messages.
    pub async fn render(&self, input: &str) -> Result<Vec<Message>, TemplateError> {
        let mut out = Vec::new();
        for example in self.select(input).await? {
            out.extend(self.format.render(example.vars(), &Histories::new())?);
        }
        Ok(out)
    }
}

impl<F: fmt::Debug> fmt::Debug for FewShot<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FewShot")
            .field("examples", &self.examples)
            .field("format", &self.format)
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}
