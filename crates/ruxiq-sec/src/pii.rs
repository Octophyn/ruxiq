use std::sync::OnceLock;

use async_trait::async_trait;
use regex::Regex;
use ruxiq_agent::{Guard, GuardContext, GuardVerdict};

/// A kind of sensitive data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PiiKind {
    /// Credentials: cloud and API keys, access tokens, JWTs, bearer tokens and private keys.
    Secret,
    /// E-mail addresses.
    Email,
    /// Payment card numbers (checked with the Luhn algorithm).
    CreditCard,
    /// US social security numbers.
    Ssn,
    /// Phone numbers.
    Phone,
    /// IP addresses.
    IpAddress,
}

impl PiiKind {
    /// The name used in redaction markers, e.g. `email` in `[REDACTED:email]`.
    pub fn label(self) -> &'static str {
        match self {
            PiiKind::Secret => "secret",
            PiiKind::Email => "email",
            PiiKind::CreditCard => "card",
            PiiKind::Ssn => "ssn",
            PiiKind::Phone => "phone",
            PiiKind::IpAddress => "ip",
        }
    }
}

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("built-in pattern"))
}

fn luhn(digits: &str) -> bool {
    let ds: Vec<u32> = digits.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(13..=19).contains(&ds.len()) {
        return false;
    }
    let sum: u32 = ds
        .iter()
        .rev()
        .enumerate()
        .map(|(i, d)| {
            if i % 2 == 1 {
                let x = d * 2;
                if x > 9 { x - 9 } else { x }
            } else {
                *d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

/// Finds sensitive data in `text` as `(kind, start, end)`, non-overlapping, in order.
pub fn find_pii(text: &str, kinds: &[PiiKind]) -> Vec<(PiiKind, usize, usize)> {
    static SECRET: OnceLock<Regex> = OnceLock::new();
    static EMAIL: OnceLock<Regex> = OnceLock::new();
    static CARD: OnceLock<Regex> = OnceLock::new();
    static SSN: OnceLock<Regex> = OnceLock::new();
    static PHONE: OnceLock<Regex> = OnceLock::new();
    static IP: OnceLock<Regex> = OnceLock::new();
    let mut found: Vec<(PiiKind, usize, usize)> = vec![];
    let mut add = |kind: PiiKind, r: &Regex, check: &dyn Fn(&str) -> bool| {
        if kinds.contains(&kind) {
            for m in r.find_iter(text) {
                if check(m.as_str()) {
                    found.push((kind, m.start(), m.end()));
                }
            }
        }
    };
    add(
        PiiKind::Secret,
        re(
            &SECRET,
            r"AKIA[0-9A-Z]{16}|\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bxox[baprs]-[A-Za-z0-9-]{10,}|(?i:bearer)\s+[A-Za-z0-9\-._~+/]{20,}=*|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----",
        ),
        &|_| true,
    );
    add(
        PiiKind::Email,
        re(
            &EMAIL,
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
        ),
        &|_| true,
    );
    add(
        PiiKind::CreditCard,
        re(&CARD, r"\b\d(?:[ -]?\d){12,18}\b"),
        &luhn,
    );
    add(PiiKind::Ssn, re(&SSN, r"\b\d{3}-\d{2}-\d{4}\b"), &|_| true);
    add(
        PiiKind::Phone,
        re(
            &PHONE,
            r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}\b",
        ),
        &|_| true,
    );
    add(
        PiiKind::IpAddress,
        re(
            &IP,
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
        ),
        &|_| true,
    );

    found.sort_by_key(|f| (f.1, std::cmp::Reverse(f.2)));
    let mut out: Vec<(PiiKind, usize, usize)> = vec![];
    for f in found {
        if out.last().is_none_or(|l| f.1 >= l.2) {
            out.push(f);
        }
    }
    out
}

/// Replaces sensitive data with `[REDACTED:kind]`. Returns the new text and how many were replaced.
pub fn redact(text: &str, kinds: &[PiiKind]) -> (String, usize) {
    let found = find_pii(text, kinds);
    if found.is_empty() {
        return (text.to_string(), 0);
    }
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (kind, s, e) in &found {
        out.push_str(&text[at..*s]);
        out.push_str(&format!("[REDACTED:{}]", kind.label()));
        at = *e;
    }
    out.push_str(&text[at..]);
    (out, found.len())
}

/// What to do on finding sensitive data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnFind {
    /// Replace it with a marker and continue.
    Redact,
    /// Refuse the whole text.
    Block,
}

/// Keeps personal data and credentials out of the model (input and tool output) and out of
/// answers. Credentials are always included; add the personal kinds you care about.
pub struct PiiGuard {
    kinds: Vec<PiiKind>,
    input: Option<OnFind>,
    tool_output: Option<OnFind>,
    output: Option<OnFind>,
}

impl Default for PiiGuard {
    fn default() -> Self {
        Self {
            kinds: vec![
                PiiKind::Secret,
                PiiKind::Email,
                PiiKind::CreditCard,
                PiiKind::Ssn,
                PiiKind::Phone,
            ],
            input: Some(OnFind::Redact),
            tool_output: Some(OnFind::Redact),
            output: Some(OnFind::Redact),
        }
    }
}

impl PiiGuard {
    /// Redacts credentials, e-mail addresses, card numbers, social security and phone numbers at every checkpoint.
    pub fn new() -> Self {
        Self::default()
    }

    /// Which personal kinds to look for. Credentials (`PiiKind::Secret`) are always included, whatever is passed.
    pub fn kinds(mut self, kinds: impl IntoIterator<Item = PiiKind>) -> Self {
        self.kinds = kinds.into_iter().collect();
        if !self.kinds.contains(&PiiKind::Secret) {
            self.kinds.push(PiiKind::Secret);
        }
        self
    }

    /// `None` leaves that checkpoint unchecked.
    pub fn on_input(mut self, a: Option<OnFind>) -> Self {
        self.input = a;
        self
    }

    /// What to do with findings in tool output; `None` leaves it unchecked.
    pub fn on_tool_output(mut self, a: Option<OnFind>) -> Self {
        self.tool_output = a;
        self
    }

    /// What to do with findings in the final answer; `None` leaves it unchecked.
    pub fn on_output(mut self, a: Option<OnFind>) -> Self {
        self.output = a;
        self
    }

    fn apply(&self, action: Option<OnFind>, text: &str) -> GuardVerdict {
        let Some(action) = action else {
            return GuardVerdict::Allow;
        };
        let (clean, n) = redact(text, &self.kinds);
        match (n, action) {
            (0, _) => GuardVerdict::Allow,
            (_, OnFind::Redact) => GuardVerdict::Rewrite(clean),
            (n, OnFind::Block) => {
                GuardVerdict::Block(format!("{n} item(s) of sensitive data found"))
            }
        }
    }
}

#[async_trait]
impl Guard for PiiGuard {
    async fn check_input(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        self.apply(self.input, text)
    }
    async fn check_tool_output(&self, _: &str, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        self.apply(self.tool_output, text)
    }
    async fn check_output(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        self.apply(self.output, text)
    }
}
