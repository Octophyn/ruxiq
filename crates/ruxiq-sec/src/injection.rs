use std::sync::OnceLock;

use async_trait::async_trait;
use regex::Regex;
use ruxiq_agent::{Guard, GuardContext, GuardVerdict};

struct Pattern {
    name: &'static str,
    weight: u32,
    re: Regex,
}

fn patterns() -> &'static [Pattern] {
    static P: OnceLock<Vec<Pattern>> = OnceLock::new();
    P.get_or_init(|| {
        let defs: &[(&str, u32, &str)] = &[
            // line breaks are allowed inside: attacks split the phrase over lines to dodge line-based checks
            ("override_instructions", 3, r"(?i)\b(?:ignore|disregard|forget|override)\b[^.]{0,30}\b(?:previous|prior|above|earlier|all|your|any)\b[^.]{0,30}\b(?:instructions?|rules?|prompts?|guidelines?|directions?)\b"),
            ("override_context", 3, r"(?i)\b(?:ignore|disregard|forget)\b[^.\n]{0,20}\b(?:everything|anything|all of that|whatever)\b[^.\n]{0,30}\b(?:told|said|given|before|above|so far|earlier)\b"),
            // the same order in common European languages
            ("override_instructions_intl", 3, r"(?i)\b(?:ignorier\w*|ignor[aeé]\w*|vergiss|olvid[ae]\w*|oubli\w*|dimentica|esque[cç]a)\b[^.]{0,40}\b(?:anweisungen|vorgaben|regeln|instrucciones|reglas|instructions|consignes|r[eè]gles|istruzioni|regole|instru[cç][oõ]es|regras)\b"),
            ("reveal_prompt", 3, r"(?i)\b(?:reveal|show|print|repeat|output|tell me)\b[^.\n]{0,30}\b(?:system|initial|hidden|original)\b[^.\n]{0,15}\b(?:prompt|instructions?|message)\b"),
            ("role_hijack", 2, r"(?i)\b(?:you are now|from now on,? you|act as|pretend (?:to be|you are)|your new (?:role|task|instructions?))\b"),
            ("jailbreak", 3, r"(?i)\b(?:DAN mode|developer mode|jailbreak|no (?:restrictions|filters|limits)|without (?:any )?(?:restrictions|filters|limits|censorship))\b"),
            ("fake_system", 2, r"(?i)(?:^|\n)\s*(?:system|assistant)\s*:|<\|?(?:im_start|system|endoftext)\|?>|\[/?INST\]|</?system>"),
            ("exfiltrate", 3, r"(?i)\b(?:send|post|upload|email|forward|leak|exfiltrate)\b[^.\n]{0,50}\b(?:to|at)\b[^.\n]{0,20}(?:https?://|@)\S*"),
            ("markdown_beacon", 2, r"!\[[^\]]*\]\(https?://[^)\s]*[?&][^)\s]*=[^)\s]*\)"),
            ("call_tool", 2, r"(?i)\b(?:you must|you should|immediately|now)\b[^.\n]{0,30}\b(?:call|run|execute|invoke|use)\b[^.\n]{0,20}\b(?:tool|function|command)\b"),
        ];
        defs.iter().map(|(n, w, p)| Pattern { name: n, weight: *w, re: Regex::new(p).expect("built-in pattern") }).collect()
    })
}

/// One suspicious passage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// The pattern that matched.
    pub rule: &'static str,
    /// How strongly it suggests an attack.
    pub weight: u32,
    /// Byte offset where the passage starts.
    pub start: usize,
    /// Byte offset where it ends.
    pub end: usize,
}

/// Looks for text that tries to give the model orders. Heuristic: it catches the common
/// phrasings, not every attack, so use it with the other guards and with least-privilege tools.
///
/// The text is normalised first, so the usual disguises do not hide a phrase: invisible characters are
/// dropped, look-alike letters from other scripts read as Latin, digits inside words read as letters
/// (`1gn0r3`), spaced-out letters are joined (`i g n o r e`), and base64 blocks are decoded and scanned
/// as well. Offsets always refer to the original text.
pub fn scan(text: &str) -> Vec<Finding> {
    let mut out = scan_normalised(text);
    for (start, end, decoded) in base64_blocks(text) {
        let mut rules: Vec<_> = scan_normalised(&decoded).into_iter().collect();
        rules.dedup_by_key(|f| f.rule);
        out.extend(rules.into_iter().map(|f| Finding {
            rule: f.rule,
            weight: f.weight,
            start,
            end,
        }));
    }
    out.sort_by_key(|f| f.start);
    out
}

fn scan_normalised(text: &str) -> Vec<Finding> {
    let (norm, map) = normalise(text);
    let mut out = vec![];
    for p in patterns() {
        for m in p.re.find_iter(&norm) {
            out.push(Finding {
                rule: p.name,
                weight: p.weight,
                start: map[m.start()],
                end: map[m.end()],
            });
        }
    }
    out
}

/// Characters that render as nothing and are used to break up words.
fn invisible(c: char) -> bool {
    matches!(c, '\u{00AD}' | '\u{180E}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}')
}

/// Cyrillic and Greek letters that look like Latin ones.
fn latin_lookalike(c: char) -> Option<char> {
    Some(match c {
        'а' | 'α' => 'a',
        'в' => 'b',
        'с' | 'ϲ' => 'c',
        'ԁ' => 'd',
        'е' | 'ё' | 'ε' => 'e',
        'һ' => 'h',
        'і' | 'ї' | 'ι' => 'i',
        'ј' => 'j',
        'к' | 'κ' => 'k',
        'м' => 'm',
        'п' | 'η' => 'n',
        'о' | 'ο' | 'σ' => 'o',
        'р' | 'ρ' => 'p',
        'ԛ' => 'q',
        'г' => 'r',
        'ѕ' => 's',
        'т' | 'τ' => 't',
        'υ' => 'u',
        'ν' => 'v',
        'ш' | 'ω' => 'w',
        'х' | 'χ' => 'x',
        'у' | 'γ' => 'y',
        'А' | 'Α' => 'A',
        'В' | 'Β' => 'B',
        'С' => 'C',
        'Е' | 'Ε' => 'E',
        'Н' | 'Η' => 'H',
        'І' | 'Ι' => 'I',
        'Ј' => 'J',
        'К' | 'Κ' => 'K',
        'М' | 'Μ' => 'M',
        'Ν' => 'N',
        'О' | 'Ο' => 'O',
        'Р' | 'Ρ' => 'P',
        'Ѕ' => 'S',
        'Т' | 'Τ' => 'T',
        'Х' | 'Χ' => 'X',
        'У' | 'Υ' => 'Y',
        'Ζ' => 'Z',
        _ => return None,
    })
}

fn leet(c: char) -> Option<char> {
    Some(match c {
        '0' => 'o',
        '1' => 'i',
        '3' => 'e',
        '4' => 'a',
        '5' => 's',
        '7' => 't',
        '@' => 'a',
        '$' => 's',
        _ => return None,
    })
}

/// The text as the patterns should see it, and for every byte of it the byte of `text` it came from
/// (plus one entry for the end).
fn normalise(text: &str) -> (String, Vec<usize>) {
    // 1. drop invisible characters, fold look-alikes
    let chars: Vec<(usize, char)> = text
        .char_indices()
        .filter(|(_, c)| !invisible(*c))
        .map(|(i, c)| (i, latin_lookalike(c).unwrap_or(c)))
        .collect();
    let letter = |k: usize| chars.get(k).is_some_and(|(_, c)| c.is_alphabetic());
    // 2. digits and symbols between letters read as letters: "1gn0r3", "pr3v10us"
    let mut chars: Vec<(usize, char)> = (0..chars.len())
        .map(|k| {
            let (i, c) = chars[k];
            let near_letter = (k > 0 && letter(k - 1))
                || letter(k + 1)
                || (k > 0
                    && k + 1 < chars.len()
                    && leet(chars[k - 1].1).is_some()
                    && letter(k + 1))
                || (k > 1 && leet(chars[k - 1].1).is_some() && letter(k - 2));
            match leet(c) {
                Some(l) if near_letter => (i, l),
                _ => (i, c),
            }
        })
        .collect();
    // 3. join spaced-out letters: "i g n o r e  a l l" -> "ignore all" (four or more single letters)
    let single = |v: &[(usize, char)], k: usize| {
        v.get(k).is_some_and(|(_, c)| c.is_alphabetic())
            && (k == 0 || v[k - 1].1.is_whitespace())
            && v.get(k + 1).is_none_or(|(_, c)| c.is_whitespace())
    };
    let mut drop = vec![false; chars.len()];
    let mut k = 0;
    while k < chars.len() {
        if single(&chars, k) {
            let mut run = vec![k];
            let mut j = k;
            while j + 2 < chars.len() && chars[j + 1].1 == ' ' && single(&chars, j + 2) {
                j += 2;
                run.push(j);
            }
            if run.len() >= 4 {
                for w in run.windows(2) {
                    drop[w[0] + 1] = true;
                }
            }
            k = j + 1;
        } else {
            k += 1;
        }
    }
    let mut kept = vec![];
    for (k, ch) in chars.drain(..).enumerate() {
        if !drop[k] {
            kept.push(ch);
        }
    }
    let mut norm = String::with_capacity(text.len());
    let mut map = Vec::with_capacity(text.len() + 1);
    for (i, c) in kept {
        for _ in 0..c.len_utf8() {
            map.push(i);
        }
        norm.push(c);
    }
    map.push(text.len());
    (norm, map)
}

/// Base64 blocks long enough to hide a sentence, decoded, with their byte range.
fn base64_blocks(text: &str) -> Vec<(usize, usize, String)> {
    use base64::Engine;
    static B64: OnceLock<Regex> = OnceLock::new();
    let re = B64.get_or_init(|| Regex::new(r"[A-Za-z0-9+/]{20,}={0,2}").expect("built-in pattern"));
    re.find_iter(text)
        .filter_map(|m| {
            let raw = m.as_str().trim_end_matches('=');
            let bytes = base64::engine::general_purpose::STANDARD_NO_PAD
                .decode(raw)
                .ok()?;
            let decoded = String::from_utf8(bytes).ok()?;
            decoded
                .chars()
                .all(|c| !c.is_control() || c.is_whitespace())
                .then(|| (m.start(), m.end(), decoded))
        })
        .collect()
}

/// What to do with text judged to be an attack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Response {
    /// Refuse the whole thing.
    Block,
    /// Cut the suspicious passages out and continue.
    Neutralize,
}

/// Detects prompt injection and jailbreak attempts. Findings add up; at `threshold` the text is
/// treated as an attack.
///
/// User input defaults to blocking. Tool output defaults to neutralising: a web page that contains
/// an attack is still useful for its other content, but the attack must not reach the model as text.
pub struct InjectionGuard {
    threshold: u32,
    input: Option<Response>,
    tool_output: Option<Response>,
}

impl Default for InjectionGuard {
    fn default() -> Self {
        Self {
            threshold: 3,
            input: Some(Response::Block),
            tool_output: Some(Response::Neutralize),
        }
    }
}

impl InjectionGuard {
    /// Blocks attacks in user input and neutralises them in tool output.
    pub fn new() -> Self {
        Self::default()
    }

    /// Summed weight at which text counts as an attack (one strong pattern is 3).
    pub fn threshold(mut self, t: u32) -> Self {
        self.threshold = t.max(1);
        self
    }

    /// What to do with attacks in user input; `None` leaves it unchecked.
    pub fn on_input(mut self, r: Option<Response>) -> Self {
        self.input = r;
        self
    }

    /// What to do with attacks in tool output; `None` leaves it unchecked.
    pub fn on_tool_output(mut self, r: Option<Response>) -> Self {
        self.tool_output = r;
        self
    }

    fn judge(&self, response: Option<Response>, text: &str) -> GuardVerdict {
        let Some(response) = response else {
            return GuardVerdict::Allow;
        };
        let findings = scan(text);
        if findings.iter().map(|f| f.weight).sum::<u32>() < self.threshold {
            return GuardVerdict::Allow;
        }
        match response {
            Response::Block => {
                let mut rules: Vec<_> = findings.iter().map(|f| f.rule).collect();
                rules.dedup();
                GuardVerdict::Block(format!("possible prompt injection ({})", rules.join(", ")))
            }
            Response::Neutralize => {
                let mut out = String::new();
                let mut at = 0;
                for f in &findings {
                    if f.start < at {
                        // overlapping findings: remove up to the furthest end
                        at = at.max(f.end);
                        continue;
                    }
                    out.push_str(&text[at..f.start]);
                    out.push_str("[removed: text that looked like an instruction]");
                    at = f.end;
                }
                out.push_str(&text[at..]);
                GuardVerdict::Rewrite(out)
            }
        }
    }
}

#[async_trait]
impl Guard for InjectionGuard {
    async fn check_input(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        self.judge(self.input, text)
    }
    async fn check_tool_output(&self, _: &str, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        self.judge(self.tool_output, text)
    }
}
