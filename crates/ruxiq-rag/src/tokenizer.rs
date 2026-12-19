/// Counts tokens so chunk and context sizes can be expressed in the unit
/// models actually bill and limit by.
pub trait Tokenizer: Send + Sync {
    /// Tokens in `text`.
    fn count(&self, text: &str) -> usize;
}

/// Roughly one token per four characters; a decent default for English prose
/// and code when no model specific tokenizer is available.
#[derive(Debug, Clone, Copy, Default)]
pub struct ApproxTokenizer;

impl Tokenizer for ApproxTokenizer {
    fn count(&self, text: &str) -> usize {
        text.chars().count().div_ceil(4)
    }
}

/// One token per whitespace separated word.
#[derive(Debug, Clone, Copy, Default)]
pub struct WhitespaceTokenizer;

impl Tokenizer for WhitespaceTokenizer {
    fn count(&self, text: &str) -> usize {
        text.split_whitespace().count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approx_rounds_up_and_counts_chars_not_bytes() {
        assert_eq!(ApproxTokenizer.count(""), 0);
        assert_eq!(ApproxTokenizer.count("abcde"), 2);
        assert_eq!(ApproxTokenizer.count("ééééé"), 2);
    }

    #[test]
    fn whitespace_counts_words() {
        assert_eq!(WhitespaceTokenizer.count("  a b\n c "), 3);
    }
}
