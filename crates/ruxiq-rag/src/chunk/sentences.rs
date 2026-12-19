use crate::model::Span;

/// Words that end in a period without ending the sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "co", "fig",
    "no", "vol", "eg", "ie", "cf", "al", "approx", "dept", "est",
];

fn is_closer(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | ')' | ']' | '}' | '\u{201d}' | '\u{2019}' | '\u{00bb}'
    )
}

/// The alphabetic word that ends just before byte `end` (without its period).
fn word_before(text: &str, end: usize) -> &str {
    let head = &text[..end];
    let start = head
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_alphabetic() || *c == '.')
        .last()
        .map_or(end, |(i, _)| i);
    head[start..].trim_matches('.')
}

/// Whether the line starting at `rest` begins a new block (heading, list item, quote, table, fence).
fn starts_block(rest: &str) -> bool {
    let t = rest.trim_start_matches([' ', '\t']);
    t.starts_with(['#', '>', '|'])
        || t.starts_with("- ")
        || t.starts_with("* ")
        || t.starts_with("```")
        || t.chars().take_while(char::is_ascii_digit).count() > 0
            && t.trim_start_matches(|c: char| c.is_ascii_digit())
                .starts_with(". ")
}

/// Splits text into contiguous sentence spans that together cover the whole input.
///
/// Boundaries: sentence-ending punctuation followed by whitespace and a
/// non-lowercase start (abbreviations like `Dr.` and initials like `J.` are
/// skipped), blank lines, and lines that open a heading, list item, quote or
/// table. This is a heuristic for prose and markdown, not a linguistic parser.
pub fn split_sentences(text: &str) -> Vec<Span> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut spans = Vec::new();
    let mut start = 0;
    let mut i = 0;

    while i < chars.len() {
        let (pos, c) = chars[i];
        let mut cut: Option<usize> = None; // byte offset where the next sentence starts

        if matches!(c, '.' | '!' | '?' | '\u{2026}') {
            // swallow runs of terminators and closing quotes/brackets: `?!`, `..."`
            let mut j = i + 1;
            while j < chars.len()
                && (matches!(chars[j].1, '.' | '!' | '?' | '\u{2026}') || is_closer(chars[j].1))
            {
                j += 1;
            }
            let after_ws = chars[j..]
                .iter()
                .take_while(|(_, ch)| ch.is_whitespace())
                .count();
            let next = chars.get(j + after_ws).map(|(_, ch)| *ch);
            if after_ws > 0 {
                let boundary = match c {
                    '.' => {
                        let word = word_before(text, pos);
                        let abbreviation = ABBREVIATIONS.contains(&word.to_lowercase().as_str());
                        let initial =
                            word.chars().count() == 1 && word.chars().all(char::is_uppercase);
                        let lowercase_next = next.is_some_and(char::is_lowercase);
                        !(abbreviation || initial || lowercase_next) && next.is_some()
                    }
                    _ => next.is_some_and(|n| !n.is_lowercase()) || next.is_none(),
                };
                if boundary {
                    cut = chars
                        .get(j + after_ws)
                        .map(|(b, _)| *b)
                        .or(Some(text.len()));
                }
            }
            if cut.is_some() {
                i = j;
            }
        } else if c == '\n' {
            // blank line, or a line that opens a new block
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j].1, ' ' | '\t' | '\r') {
                j += 1;
            }
            let blank = chars.get(j).is_some_and(|(_, ch)| *ch == '\n');
            let rest_start = chars.get(j).map_or(text.len(), |(b, _)| *b);
            if blank {
                while j < chars.len() && chars[j].1.is_whitespace() {
                    j += 1;
                }
                cut = Some(chars.get(j).map_or(text.len(), |(b, _)| *b));
                i = j.saturating_sub(1);
            } else if j < chars.len() && starts_block(&text[rest_start..]) {
                cut = Some(rest_start);
            }
        }

        if let Some(next_start) = cut
            && next_start > start
        {
            spans.push(Span {
                start,
                end: next_start,
            });
            start = next_start;
        }
        i += 1;
    }
    if start < text.len() {
        spans.push(Span {
            start,
            end: text.len(),
        });
    }
    spans.retain(|s| !text[s.start..s.end].trim().is_empty());
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        split_sentences(text)
            .into_iter()
            .map(|s| text[s.start..s.end].trim())
            .collect()
    }

    #[test]
    fn splits_on_terminators_followed_by_a_capital() {
        assert_eq!(
            split("Rust is fast. It is also safe! Is it easy? Not always."),
            [
                "Rust is fast.",
                "It is also safe!",
                "Is it easy?",
                "Not always."
            ]
        );
    }

    #[test]
    fn abbreviations_initials_decimals_and_lowercase_continuations_do_not_split() {
        assert_eq!(
            split("Dr. Smith met J. Doe at 3.14 p.m. on Tuesday."),
            ["Dr. Smith met J. Doe at 3.14 p.m. on Tuesday."]
        );
        assert_eq!(
            split("See e.g. the docs. Then continue."),
            ["See e.g. the docs.", "Then continue."]
        );
        assert_eq!(
            split("It cost approx. five dollars. Cheap."),
            ["It cost approx. five dollars.", "Cheap."]
        );
        assert_eq!(
            split("wait... what happened here. Nothing."),
            ["wait... what happened here.", "Nothing."]
        );
    }

    #[test]
    fn quotes_and_brackets_stay_with_their_sentence() {
        assert_eq!(
            split("He said \"stop.\" Then he left. (Really.) Done."),
            ["He said \"stop.\"", "Then he left.", "(Really.)", "Done."]
        );
    }

    #[test]
    fn blank_lines_and_markdown_blocks_start_new_units() {
        let text = "First paragraph line one\nstill the same paragraph\n\nSecond paragraph\n# Heading\n- item one\n- item two\n1. numbered\n> quoted";
        assert_eq!(
            split(text),
            [
                "First paragraph line one\nstill the same paragraph",
                "Second paragraph",
                "# Heading",
                "- item one",
                "- item two",
                "1. numbered",
                "> quoted"
            ]
        );
    }

    #[test]
    fn spans_are_contiguous_and_cover_the_text() {
        let text = "One. Two!\n\nThree? Four.   Five";
        let spans = split_sentences(text);
        assert_eq!(spans[0].start, 0);
        for pair in spans.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
        assert_eq!(spans.last().unwrap().end, text.len());
    }

    #[test]
    fn handles_unicode_and_degenerate_input() {
        assert_eq!(
            split("Caf\u{e9} is open. \u{c9}t\u{e9} arrive."),
            ["Caf\u{e9} is open.", "\u{c9}t\u{e9} arrive."]
        );
        assert!(split("").is_empty());
        assert!(split("   \n\n  ").is_empty());
        assert_eq!(split("no terminator at all"), ["no terminator at all"]);
        assert_eq!(split("ends with period."), ["ends with period."]);
    }
}
