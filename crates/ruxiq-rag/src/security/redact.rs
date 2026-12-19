use std::borrow::Cow;
use std::collections::BTreeMap;

use regex::Regex;

use crate::error::{RagError, Result};

/// The outcome of redacting one text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Redaction {
    /// The redacted text.
    pub text: String,
    /// How many spans of each category were replaced.
    pub counts: BTreeMap<String, usize>,
}

impl Redaction {
    /// Spans replaced in total.
    pub fn total(&self) -> usize {
        self.counts.values().sum()
    }
}

/// Removes sensitive content from text before it is chunked, embedded and indexed.
///
/// Redaction happens before chunking, so stored text and its spans refer to the
/// redacted document, not the original source.
pub trait Redactor: Send + Sync {
    /// The redacted text, and how many spans of each category were replaced.
    fn redact<'a>(&self, text: &'a str) -> (Cow<'a, str>, BTreeMap<String, usize>);
}

type Validator = fn(&str) -> bool;

/// Whether the match at `start..end` is flanked by more digits across a separator.
fn continues_number(text: &str, start: usize, end: usize) -> bool {
    let mut after = text[end..].chars();
    let followed = matches!((after.next(), after.next()), (Some(' ' | '.' | '-'), Some(d)) if d.is_ascii_digit());
    let mut before = text[..start].chars().rev();
    let preceded = matches!((before.next(), before.next()), (Some(' ' | '.' | '-'), Some(d)) if d.is_ascii_digit());
    followed || preceded
}

struct Rule {
    name: String,
    regex: Regex,
    replacement: String,
    validate: Option<Validator>,
    /// Skip matches that are only part of a longer run of digit groups
    /// (`1234 5678 9012 3456` must not leave a "phone number" nibbled off its front).
    whole_number: bool,
}

/// Pattern based redaction of common personal data and credentials.
///
/// Matches are validated where a bare pattern is ambiguous (Luhn checksums for
/// card numbers, digit counts for phone numbers, octet ranges for IPs), which
/// keeps ordinary numbers, dates and versions intact. This reduces exposure; it
/// does not guarantee that all personal data is found (names, addresses and
/// free-text identifiers need a model-based redactor).
pub struct PatternRedactor {
    rules: Vec<Rule>,
}

fn digits(s: &str) -> Vec<u32> {
    s.chars().filter_map(|c| c.to_digit(10)).collect()
}

fn luhn(s: &str) -> bool {
    let d = digits(s);
    if !(13..=19).contains(&d.len()) {
        return false;
    }
    let sum: u32 = d
        .iter()
        .rev()
        .enumerate()
        .map(|(i, n)| {
            if i % 2 == 1 {
                let x = n * 2;
                if x > 9 { x - 9 } else { x }
            } else {
                *n
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

fn plausible_phone(s: &str) -> bool {
    (9..=15).contains(&digits(s).len())
}

fn plausible_ssn(s: &str) -> bool {
    let d = digits(s);
    let area = d[0] * 100 + d[1] * 10 + d[2];
    area != 0 && area != 666 && area < 900 && (d[3], d[4]) != (0, 0) && d[5..9] != [0, 0, 0, 0]
}

impl PatternRedactor {
    /// No rules; add your own with [`pattern`](Self::pattern).
    pub fn empty() -> Self {
        Self { rules: vec![] }
    }

    /// Email addresses, phone numbers, payment card numbers, US social security
    /// numbers and credentials (API keys, tokens, private keys).
    pub fn pii() -> Self {
        let mut r = Self::empty();
        let add = |r: &mut Self, name: &str, re: &str, validate: Option<Validator>| {
            r.rules.push(Rule {
                name: name.into(),
                regex: Regex::new(re).expect("built-in pattern is valid"),
                replacement: format!("[{name}]"),
                validate,
                whole_number: name == "PHONE",
            });
        };
        add(
            &mut r,
            "SECRET",
            r"(?:\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bAKIA[0-9A-Z]{16}\b|\bxox[baprs]-[A-Za-z0-9\-]{10,}\b|\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)",
            None,
        );
        add(
            &mut r,
            "EMAIL",
            r"[\p{L}\p{N}._%+\-]+@[\p{L}\p{N}\-]+(?:\.[\p{L}\p{N}\-]+)*\.\p{L}{2,}",
            None,
        );
        add(&mut r, "CARD", r"\b(?:\d[ \-]?){12,18}\d\b", Some(luhn));
        add(&mut r, "SSN", r"\b\d{3}-\d{2}-\d{4}\b", Some(plausible_ssn));
        add(
            &mut r,
            "PHONE",
            r"(?:\+\d{1,3}[ .\-]?)?(?:\(\d{2,4}\)[ .\-]?|\d{2,4}[ .\-])\d{3,4}[ .\-]\d{3,4}\b",
            Some(plausible_phone),
        );
        r
    }

    /// Also redacts IPv4 addresses (version strings like `1.2.3.4` look the same, so it is opt-in).
    pub fn with_ipv4(mut self) -> Self {
        // before the phone rule so a dotted quad is reported as an IP
        self.rules.insert(
            0,
            Rule {
                name: "IP".into(),
                regex: Regex::new(
                    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
                )
                .expect("valid"),
                replacement: "[IP]".into(),
                validate: None,
                whole_number: false,
            },
        );
        self
    }

    /// Adds a custom category, e.g. employee ids: `pattern("EMPLOYEE", r"\bEMP-\d{6}\b", "[EMPLOYEE]")`.
    pub fn pattern(mut self, name: &str, regex: &str, replacement: &str) -> Result<Self> {
        let regex = Regex::new(regex)
            .map_err(|e| RagError::Config(format!("invalid redaction pattern `{name}`: {e}")))?;
        self.rules.push(Rule {
            name: name.to_owned(),
            regex,
            replacement: replacement.to_owned(),
            validate: None,
            whole_number: false,
        });
        Ok(self)
    }

    /// Full result including the redacted text as an owned value.
    pub fn apply(&self, text: &str) -> Redaction {
        let (text, counts) = self.redact(text);
        Redaction {
            text: text.into_owned(),
            counts,
        }
    }
}

impl Redactor for PatternRedactor {
    fn redact<'a>(&self, text: &'a str) -> (Cow<'a, str>, BTreeMap<String, usize>) {
        // (start, end, rule index)
        let mut found: Vec<(usize, usize, usize)> = Vec::new();
        for (i, rule) in self.rules.iter().enumerate() {
            for m in rule.regex.find_iter(text) {
                let continued = rule.whole_number && continues_number(text, m.start(), m.end());
                if !continued && rule.validate.is_none_or(|v| v(m.as_str())) {
                    found.push((m.start(), m.end(), i));
                }
            }
        }
        if found.is_empty() {
            return (Cow::Borrowed(text), BTreeMap::new());
        }
        // earliest first, longer first, then rule order; keep non-overlapping
        found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        let mut kept: Vec<(usize, usize, usize)> = Vec::new();
        for f in found {
            if kept.last().is_none_or(|last| f.0 >= last.1) {
                kept.push(f);
            }
        }
        let mut out = String::with_capacity(text.len());
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut at = 0;
        for (start, end, rule) in kept {
            out.push_str(&text[at..start]);
            out.push_str(&self.rules[rule].replacement);
            *counts.entry(self.rules[rule].name.clone()).or_insert(0) += 1;
            at = end;
        }
        out.push_str(&text[at..]);
        (Cow::Owned(out), counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn redact(text: &str) -> Redaction {
        PatternRedactor::pii().apply(text)
    }

    #[test]
    fn emails_phones_and_ssns_are_replaced_with_category_tags() {
        let r = redact(
            "Mail ann.lee+work@example.co.uk or call +1 (555) 123-4567 / 555-987-6543. SSN 123-45-6789.",
        );
        assert_eq!(r.text, "Mail [EMAIL] or call [PHONE] / [PHONE]. SSN [SSN].");
        assert_eq!(r.counts["PHONE"], 2);
        assert_eq!(r.total(), 4);
    }

    #[test]
    fn card_numbers_need_a_valid_checksum() {
        assert_eq!(redact("card 4111 1111 1111 1111 ok").text, "card [CARD] ok");
        assert_eq!(redact("card 4111-1111-1111-1111").text, "card [CARD]");
        assert_eq!(
            redact("order number 4111 1111 1111 1112").text,
            "order number 4111 1111 1111 1112",
            "fails Luhn"
        );
        assert_eq!(redact("id 1234567890123").text, "id 1234567890123");
    }

    #[test]
    fn ordinary_numbers_dates_and_versions_survive() {
        let text = "Released 2024-03-01 at 10:30, version 1.2.3, total 1,234,567.89, room 4096, ref 000-12-3456, ssn 666-12-3456, 900-12-3456.";
        assert_eq!(redact(text).text, text, "nothing here is personal data");
    }

    #[test]
    fn credentials_are_caught() {
        let key = format!("sk-{}", "a1B2".repeat(6));
        let gh = format!("ghp_{}", "x".repeat(36));
        let aws = format!("AKIA{}", "Q".repeat(16));
        let jwt = format!(
            "eyJ{}.eyJ{}.{}",
            "a".repeat(10),
            "b".repeat(10),
            "c".repeat(10)
        );
        let pem = format!(
            "-----BEGIN RSA PRIVATE KEY-----\n{}\n-----END RSA PRIVATE KEY-----",
            "M".repeat(60)
        );
        for secret in [key, gh, aws, jwt, pem] {
            let r = redact(&format!("config: {secret} end"));
            assert_eq!(r.text, "config: [SECRET] end", "{secret}");
        }
        assert_eq!(redact("the sk-short and skeleton-key are fine").total(), 0);
    }

    #[test]
    fn ip_addresses_are_opt_in() {
        assert_eq!(
            redact("host 192.168.10.20 up").text,
            "host 192.168.10.20 up",
            "addresses are left alone unless asked for"
        );
        let with_ip = PatternRedactor::pii()
            .with_ipv4()
            .apply("host 192.168.10.20 up, 999.1.1.1 not");
        assert_eq!(with_ip.text, "host [IP] up, 999.1.1.1 not");
        assert_eq!(with_ip.counts["IP"], 1);
    }

    #[test]
    fn custom_patterns_overlaps_and_unicode_work() {
        let r = PatternRedactor::pii()
            .pattern("EMPLOYEE", r"\bEMP-\d{6}\b", "[EMPLOYEE]")
            .unwrap();
        let out = r.apply("EMP-123456 → emailed café@example.com (ünïcode) done");
        assert_eq!(out.text, "[EMPLOYEE] → emailed [EMAIL] (ünïcode) done");
        assert!(PatternRedactor::empty().pattern("X", "(", "[X]").is_err());
        assert_eq!(PatternRedactor::empty().apply("a@b.com").text, "a@b.com");
    }

    #[test]
    fn untouched_text_is_returned_without_copying() {
        let (text, counts) = PatternRedactor::pii().redact("nothing sensitive");
        assert!(matches!(text, Cow::Borrowed(_)) && counts.is_empty());
    }
}
