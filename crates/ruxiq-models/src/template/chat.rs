use std::collections::BTreeMap;

use super::TemplateError;
use super::text::{PromptTemplate, Vars, unused_keys};
use crate::prompt::{Message, Prompt, PromptConfig};

/// Anything a [`ChatTemplate`] entry can be built from: template text (`&str`, `String`) or a parsed
/// [`PromptTemplate`].
///
/// ```
/// use ruxiq_models::template::{IntoTemplate, PromptTemplate};
/// let a = "Hi {name}".into_template()?;
/// let b = PromptTemplate::new("Hi {name}")?.into_template()?;
/// assert_eq!(a, b);
/// # Ok::<(), ruxiq_models::template::TemplateError>(())
/// ```
pub trait IntoTemplate {
    /// Parses (or passes through) the template.
    fn into_template(self) -> Result<PromptTemplate, TemplateError>;
}

impl IntoTemplate for &str {
    fn into_template(self) -> Result<PromptTemplate, TemplateError> {
        PromptTemplate::new(self)
    }
}

impl IntoTemplate for String {
    fn into_template(self) -> Result<PromptTemplate, TemplateError> {
        PromptTemplate::new(&self)
    }
}

impl IntoTemplate for &String {
    fn into_template(self) -> Result<PromptTemplate, TemplateError> {
        PromptTemplate::new(self)
    }
}

impl IntoTemplate for PromptTemplate {
    fn into_template(self) -> Result<PromptTemplate, TemplateError> {
        Ok(self)
    }
}

/// Conversation snippets supplied at render time for a [`ChatTemplate`]'s `history` slots, by key.
///
/// ```
/// use ruxiq_models::prompt::Message;
/// use ruxiq_models::template::Histories;
///
/// let h = Histories::new().set("chat", vec![Message::user("hi"), Message::assistant("hello")]);
/// assert_eq!(h.get("chat").map(|m| m.len()), Some(2));
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Histories(BTreeMap<String, Vec<Message>>);

impl Histories {
    /// No histories.
    pub fn new() -> Self {
        Self::default()
    }

    /// Supplies `messages` for the slot `key` (builder style).
    ///
    /// ```
    /// use ruxiq_models::template::Histories;
    /// let h = Histories::new().set("chat", vec![]);
    /// assert!(h.get("chat").is_some());
    /// ```
    pub fn set(mut self, key: impl Into<String>, messages: Vec<Message>) -> Self {
        self.insert(key, messages);
        self
    }

    /// Supplies `messages` for the slot `key` in place, returning the previous ones.
    ///
    /// ```
    /// use ruxiq_models::template::Histories;
    /// let mut h = Histories::new();
    /// assert!(h.insert("chat", vec![]).is_none());
    /// ```
    pub fn insert(
        &mut self,
        key: impl Into<String>,
        messages: Vec<Message>,
    ) -> Option<Vec<Message>> {
        self.0.insert(key.into(), messages)
    }

    /// The messages for `key`, if supplied.
    ///
    /// ```
    /// use ruxiq_models::template::Histories;
    /// assert!(Histories::new().get("chat").is_none());
    /// ```
    pub fn get(&self, key: &str) -> Option<&[Message]> {
        self.0.get(key).map(Vec::as_slice)
    }
}

impl<K: Into<String>> FromIterator<(K, Vec<Message>)> for Histories {
    fn from_iter<I: IntoIterator<Item = (K, Vec<Message>)>>(iter: I) -> Self {
        Self(iter.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq)]
enum Entry {
    Message(Kind, PromptTemplate),
    History { key: String, optional: bool },
}

/// An ordered list of message templates and history slots that renders into a conversation.
///
/// * [`system`](Self::system), [`user`](Self::user), [`assistant`](Self::assistant) add a templated message;
/// * [`history`](Self::history) adds a slot filled at render time with messages from [`Histories`]
///   (missing → [`TemplateError::MissingHistory`]); [`optional_history`](Self::optional_history) may be absent.
///
/// All entries share one [`Vars`]. Per-entry strictness is ignored; use [`ChatTemplate::strict`] to reject
/// variables (or histories) that no entry uses.
///
/// Spliced history messages are inserted as given — they are not templates and are never parsed.
///
/// ```
/// use ruxiq_models::prompt::{Message, Role};
/// use ruxiq_models::template::{ChatTemplate, Histories, Vars};
///
/// let chat = ChatTemplate::new()
///     .system("You are a {persona}.")?
///     .history("chat")
///     .user("{question}")?;
///
/// let vars = Vars::new().set("persona", "pirate").set("question", "Where is the treasure?");
/// let past = Histories::new().set("chat", vec![Message::user("Ahoy"), Message::assistant("Arr!")]);
///
/// let messages = chat.render(&vars, &past)?;
/// assert_eq!(messages.len(), 4);
/// assert_eq!(messages[0].role, Role::System);
/// assert_eq!(messages[3].content, "Where is the treasure?");
/// # Ok::<(), ruxiq_models::template::TemplateError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatTemplate {
    entries: Vec<Entry>,
    strict: bool,
}

impl ChatTemplate {
    /// An empty template.
    pub fn new() -> Self {
        Self::default()
    }

    fn push(mut self, kind: Kind, template: impl IntoTemplate) -> Result<Self, TemplateError> {
        self.entries
            .push(Entry::Message(kind, template.into_template()?));
        Ok(self)
    }

    /// Appends a system message template. See [`ChatTemplate::to_prompt`] for how system entries are placed.
    ///
    /// ```
    /// use ruxiq_models::template::ChatTemplate;
    /// let chat = ChatTemplate::new().system("Answer in {lang}.")?;
    /// assert_eq!(chat.variables(), ["lang"]);
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn system(self, template: impl IntoTemplate) -> Result<Self, TemplateError> {
        self.push(Kind::System, template)
    }

    /// Appends a user message template.
    ///
    /// ```
    /// use ruxiq_models::template::ChatTemplate;
    /// let chat = ChatTemplate::new().user("{question}")?;
    /// assert_eq!(chat.variables(), ["question"]);
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn user(self, template: impl IntoTemplate) -> Result<Self, TemplateError> {
        self.push(Kind::User, template)
    }

    /// Appends an assistant message template.
    ///
    /// ```
    /// use ruxiq_models::template::ChatTemplate;
    /// let chat = ChatTemplate::new().user("2+2?")?.assistant("{answer}")?;
    /// assert_eq!(chat.variables(), ["answer"]);
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn assistant(self, template: impl IntoTemplate) -> Result<Self, TemplateError> {
        self.push(Kind::Assistant, template)
    }

    /// Appends a required history slot, filled from [`Histories`] under `key` at render time.
    ///
    /// ```
    /// use ruxiq_models::template::ChatTemplate;
    /// let chat = ChatTemplate::new().history("chat");
    /// assert_eq!(chat.history_keys(), ["chat"]);
    /// ```
    pub fn history(mut self, key: impl Into<String>) -> Self {
        self.entries.push(Entry::History {
            key: key.into(),
            optional: false,
        });
        self
    }

    /// Appends a history slot that renders nothing when `key` is not supplied.
    ///
    /// ```
    /// use ruxiq_models::template::{ChatTemplate, Histories, Vars};
    /// let chat = ChatTemplate::new().optional_history("examples");
    /// assert!(chat.render(&Vars::new(), &Histories::new())?.is_empty());
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn optional_history(mut self, key: impl Into<String>) -> Self {
        self.entries.push(Entry::History {
            key: key.into(),
            optional: true,
        });
        self
    }

    /// Rejects variables and histories that no entry uses ([`TemplateError::Unused`]).
    ///
    /// ```
    /// use ruxiq_models::template::{ChatTemplate, Histories, Vars};
    /// let chat = ChatTemplate::new().user("{q}")?.strict();
    /// assert!(chat.render(&Vars::new().set("q", "x").set("extra", 1), &Histories::new()).is_err());
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn strict(mut self) -> Self {
        self.strict = true;
        self
    }

    /// Variable names across all entries, in order of first appearance.
    ///
    /// ```
    /// use ruxiq_models::template::ChatTemplate;
    /// let chat = ChatTemplate::new().system("{a} {b}")?.user("{b} {c}")?;
    /// assert_eq!(chat.variables(), ["a", "b", "c"]);
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn variables(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for entry in &self.entries {
            if let Entry::Message(_, t) = entry {
                for v in t.variables() {
                    if !out.contains(&v.as_str()) {
                        out.push(v);
                    }
                }
            }
        }
        out
    }

    /// History slot keys, in order.
    ///
    /// ```
    /// use ruxiq_models::template::ChatTemplate;
    /// let chat = ChatTemplate::new().history("a").optional_history("b");
    /// assert_eq!(chat.history_keys(), ["a", "b"]);
    /// ```
    pub fn history_keys(&self) -> Vec<&str> {
        self.entries
            .iter()
            .filter_map(|e| match e {
                Entry::History { key, .. } => Some(key.as_str()),
                Entry::Message(..) => None,
            })
            .collect()
    }

    /// Renders every entry in order; history slots are replaced by their messages.
    ///
    /// ```
    /// use ruxiq_models::template::{ChatTemplate, Histories, Vars};
    /// let chat = ChatTemplate::new().system("Be brief.")?.user("{q}")?;
    /// let msgs = chat.render(&Vars::new().set("q", "Why?"), &Histories::new())?;
    /// assert_eq!(msgs[1].content, "Why?");
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn render(
        &self,
        vars: &Vars,
        histories: &Histories,
    ) -> Result<Vec<Message>, TemplateError> {
        Ok(self
            .render_tagged(vars, histories)?
            .into_iter()
            .map(|(m, _)| m)
            .collect())
    }

    /// Renders into a [`Prompt`] with [`PromptConfig::default`] (adjust `prompt.prompt_config` afterwards):
    ///
    /// * every `system` entry goes into `PromptConfig::system_prompt`, joined by blank lines, wherever it appears;
    /// * if the last rendered message comes from a `user` entry it becomes `Prompt::text`;
    /// * everything else (including spliced histories) becomes `Prompt::history`, in order.
    ///
    /// ```
    /// use ruxiq_models::prompt::Message;
    /// use ruxiq_models::template::{ChatTemplate, Histories, Vars};
    ///
    /// let chat = ChatTemplate::new().system("You are {persona}.")?.history("chat").user("{q}")?;
    /// let vars = Vars::new().set("persona", "terse").set("q", "And Berlin?");
    /// let past = Histories::new().set("chat", vec![Message::user("Capital of France?"), Message::assistant("Paris.")]);
    ///
    /// let prompt = chat.to_prompt(&vars, &past)?;
    /// assert_eq!(prompt.prompt_config.system_prompt, "You are terse.");
    /// assert_eq!(prompt.history.len(), 2);
    /// assert_eq!(prompt.text, "And Berlin?");
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn to_prompt(&self, vars: &Vars, histories: &Histories) -> Result<Prompt, TemplateError> {
        let mut system = Vec::new();
        let mut history = Vec::new();
        let mut last_is_user_entry = false;
        for (message, kind) in self.render_tagged(vars, histories)? {
            last_is_user_entry = false;
            match kind {
                Some(Kind::System) => system.push(message.content),
                Some(Kind::User) => {
                    last_is_user_entry = true;
                    history.push(message);
                }
                _ => history.push(message),
            }
        }
        let text = match last_is_user_entry {
            true => history.pop().map(|m| m.content).unwrap_or_default(),
            false => String::new(),
        };
        let config = PromptConfig {
            system_prompt: system.join("\n\n"),
            ..PromptConfig::default()
        };
        Ok(Prompt::new(text, config).with_history(history))
    }

    /// Rendered messages tagged with the entry kind they came from (`None` for history messages).
    fn render_tagged(
        &self,
        vars: &Vars,
        histories: &Histories,
    ) -> Result<Vec<(Message, Option<Kind>)>, TemplateError> {
        let mut out = Vec::new();
        for entry in &self.entries {
            match entry {
                Entry::Message(kind, template) => {
                    let text = template.render_lenient(vars)?;
                    let message = match kind {
                        Kind::System => Message::system(text),
                        Kind::User => Message::user(text),
                        Kind::Assistant => Message::assistant(text),
                    };
                    out.push((message, Some(*kind)));
                }
                Entry::History { key, optional } => match histories.get(key) {
                    Some(messages) => out.extend(messages.iter().cloned().map(|m| (m, None))),
                    None if *optional => {}
                    None => return Err(TemplateError::MissingHistory(key.clone())),
                },
            }
        }
        if self.strict {
            let mut unused = unused_keys(vars, self.variables().into_iter());
            let keys = self.history_keys();
            unused.extend(
                histories
                    .0
                    .keys()
                    .filter(|k| !keys.contains(&k.as_str()))
                    .cloned(),
            );
            if !unused.is_empty() {
                return Err(TemplateError::Unused(unused));
            }
        }
        Ok(out)
    }
}
