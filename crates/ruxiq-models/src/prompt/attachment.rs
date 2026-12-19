//! Non-text content: images, audio and documents attached to a message.

use serde::{Deserialize, Serialize};

use crate::error::ModelError;

/// What an [`Attachment`] holds. Providers support different subsets and refuse the rest with
/// [`ModelError::Unsupported`] instead of dropping them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AttachmentKind {
    /// An image.
    Image,
    /// An audio clip.
    Audio,
    /// A document the model reads directly, such as a PDF.
    Document,
}

/// Where an attachment's bytes come from.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AttachmentSource {
    /// The content itself (serialized as base64).
    Bytes(#[serde(with = "b64")] Vec<u8>),
    /// A URL the provider fetches. Not every provider accepts URLs for every kind.
    Url(String),
}

impl std::fmt::Debug for AttachmentSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // never dump whole files into logs
            AttachmentSource::Bytes(b) => write!(f, "Bytes({} bytes)", b.len()),
            AttachmentSource::Url(u) => f.debug_tuple("Url").field(u).finish(),
        }
    }
}

/// An image, audio clip or document sent to (or, for tool results, returned to) a model.
///
/// ```
/// use ruxiq_models::prompt::{Attachment, AttachmentPolicy, Message};
///
/// // normally a file you received; here, the start of a PNG
/// let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D];
/// let photo = Attachment::image(png, "image/png").named("receipt.png");
/// let msg = Message::user("What is the total on this receipt?").with_attachment(photo);
/// // content from users is untrusted: check it against a policy before sending
/// assert!(msg.attachments[0].check(&AttachmentPolicy::default()).is_ok());
///
/// // bytes that are not what they claim to be are refused
/// let fake = Attachment::image(b"<script>".to_vec(), "image/png");
/// assert!(fake.check(&AttachmentPolicy::default()).is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Attachment {
    /// What it is.
    pub kind: AttachmentKind,
    /// The MIME type, such as `image/png` or `application/pdf`.
    pub mime_type: String,
    /// Where its bytes come from.
    pub source: AttachmentSource,
    /// A file name, when known (some providers show it to the model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Attachment {
    /// An attachment of `kind` and `mime_type` from `source`.
    pub fn new(
        kind: AttachmentKind,
        mime_type: impl Into<String>,
        source: AttachmentSource,
    ) -> Self {
        Self {
            kind,
            mime_type: mime_type.into(),
            source,
            name: None,
        }
    }

    /// An image from its bytes (`image/png`, `image/jpeg`, `image/gif`, `image/webp`).
    pub fn image(bytes: impl Into<Vec<u8>>, mime_type: impl Into<String>) -> Self {
        Self::new(
            AttachmentKind::Image,
            mime_type,
            AttachmentSource::Bytes(bytes.into()),
        )
    }

    /// An image the provider fetches from `url`; the MIME type is guessed from the extension.
    pub fn image_url(url: impl Into<String>) -> Self {
        let url = url.into();
        let mime = guess_mime(&url).unwrap_or("image/jpeg");
        Self::new(AttachmentKind::Image, mime, AttachmentSource::Url(url))
    }

    /// A document from its bytes, typically `application/pdf`.
    pub fn document(bytes: impl Into<Vec<u8>>, mime_type: impl Into<String>) -> Self {
        Self::new(
            AttachmentKind::Document,
            mime_type,
            AttachmentSource::Bytes(bytes.into()),
        )
    }

    /// An audio clip from its bytes (`audio/wav`, `audio/mpeg`…).
    pub fn audio(bytes: impl Into<Vec<u8>>, mime_type: impl Into<String>) -> Self {
        Self::new(
            AttachmentKind::Audio,
            mime_type,
            AttachmentSource::Bytes(bytes.into()),
        )
    }

    /// Sets the file name.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The bytes, when the attachment carries them.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.source {
            AttachmentSource::Bytes(b) => Some(b),
            AttachmentSource::Url(_) => None,
        }
    }

    /// The URL, when the provider is to fetch it.
    pub fn url(&self) -> Option<&str> {
        match &self.source {
            AttachmentSource::Url(u) => Some(u),
            AttachmentSource::Bytes(_) => None,
        }
    }

    /// The bytes as standard base64 (what most provider APIs want).
    pub fn base64(&self) -> Option<String> {
        use base64::Engine;
        self.bytes()
            .map(|b| base64::engine::general_purpose::STANDARD.encode(b))
    }

    /// The URL to send: a `data:` URL holding the bytes, or the URL itself.
    pub fn as_url(&self) -> String {
        match &self.source {
            AttachmentSource::Url(u) => u.clone(),
            AttachmentSource::Bytes(_) => format!(
                "data:{};base64,{}",
                self.mime_type,
                self.base64().unwrap_or_default()
            ),
        }
    }

    /// Checks the attachment against `policy`. Run this on anything that came from a user or a tool before it
    /// reaches a model: size, MIME type and URL scheme are enforced here, not by the providers.
    pub fn check(&self, policy: &AttachmentPolicy) -> Result<(), ModelError> {
        let rule = policy.rule(self.kind).ok_or_else(|| {
            ModelError::InvalidRequest(format!("{:?} attachments are not allowed", self.kind))
        })?;
        let mime = self.mime_type.to_ascii_lowercase();
        if !rule.mime_types.contains(&mime) {
            return Err(ModelError::InvalidRequest(format!(
                "attachment type `{}` is not allowed for {:?} (allowed: {})",
                self.mime_type,
                self.kind,
                rule.mime_types.join(", ")
            )));
        }
        match &self.source {
            AttachmentSource::Bytes(b) => {
                if b.is_empty() {
                    return Err(ModelError::InvalidRequest("attachment is empty".into()));
                }
                if b.len() > rule.max_bytes {
                    return Err(ModelError::InvalidRequest(format!(
                        "attachment is {} bytes; the limit for {:?} is {}",
                        b.len(),
                        self.kind,
                        rule.max_bytes
                    )));
                }
                // for types whose signature we know, the bytes must carry it; anything else is
                // either mislabelled or not what it claims to be
                let found = sniff(b);
                if found.is_some_and(|f| f != mime)
                    || (found.is_none() && SNIFFABLE.contains(&mime.as_str()))
                {
                    return Err(ModelError::InvalidRequest(format!(
                        "attachment says `{}` but its content is {}",
                        self.mime_type,
                        found.map_or("not that".to_string(), |f| format!("`{f}`"))
                    )));
                }
            }
            AttachmentSource::Url(u) => {
                if !policy.allow_urls {
                    return Err(ModelError::InvalidRequest(
                        "attachment URLs are not allowed".into(),
                    ));
                }
                if !u.starts_with("https://") {
                    return Err(ModelError::InvalidRequest(
                        "attachment URLs must use https".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Limits for one kind of attachment.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AttachmentRule {
    /// Lower-case MIME types accepted.
    pub mime_types: Vec<String>,
    /// Largest size accepted.
    pub max_bytes: usize,
}

impl AttachmentRule {
    /// Accepts `mime_types` up to `max_bytes`.
    pub fn new(mime_types: &[&str], max_bytes: usize) -> Self {
        Self {
            mime_types: mime_types.iter().map(|m| m.to_ascii_lowercase()).collect(),
            max_bytes,
        }
    }
}

/// What attachments are accepted from untrusted sources. The default allows common images (20 MiB), PDFs
/// (32 MiB) and audio (25 MiB) as bytes, and refuses URLs (a URL makes the provider fetch something on the
/// caller's behalf). Remove a kind to refuse it entirely.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AttachmentPolicy {
    /// Images; `None` refuses them.
    pub image: Option<AttachmentRule>,
    /// Audio; `None` refuses it.
    pub audio: Option<AttachmentRule>,
    /// Documents; `None` refuses them.
    pub document: Option<AttachmentRule>,
    /// Accept `https://` URLs (never other schemes).
    pub allow_urls: bool,
}

impl Default for AttachmentPolicy {
    fn default() -> Self {
        Self {
            image: Some(AttachmentRule::new(
                &["image/png", "image/jpeg", "image/gif", "image/webp"],
                20 << 20,
            )),
            audio: Some(AttachmentRule::new(
                &[
                    "audio/wav",
                    "audio/x-wav",
                    "audio/mpeg",
                    "audio/mp3",
                    "audio/ogg",
                    "audio/flac",
                    "audio/webm",
                ],
                25 << 20,
            )),
            document: Some(AttachmentRule::new(&["application/pdf"], 32 << 20)),
            allow_urls: false,
        }
    }
}

impl AttachmentPolicy {
    /// Refuses every attachment.
    pub fn none() -> Self {
        Self {
            image: None,
            audio: None,
            document: None,
            allow_urls: false,
        }
    }

    /// Sets the image rule.
    pub fn image(mut self, rule: Option<AttachmentRule>) -> Self {
        self.image = rule;
        self
    }

    /// Sets the audio rule.
    pub fn audio(mut self, rule: Option<AttachmentRule>) -> Self {
        self.audio = rule;
        self
    }

    /// Sets the document rule.
    pub fn document(mut self, rule: Option<AttachmentRule>) -> Self {
        self.document = rule;
        self
    }

    /// Accepts `https://` URLs.
    pub fn allow_urls(mut self, allow: bool) -> Self {
        self.allow_urls = allow;
        self
    }

    fn rule(&self, kind: AttachmentKind) -> Option<&AttachmentRule> {
        match kind {
            AttachmentKind::Image => self.image.as_ref(),
            AttachmentKind::Audio => self.audio.as_ref(),
            AttachmentKind::Document => self.document.as_ref(),
        }
    }
}

/// The MIME type of well-known formats from their first bytes.
/// Types [`sniff`] recognises.
const SNIFFABLE: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "application/pdf",
];

fn sniff(b: &[u8]) -> Option<&'static str> {
    Some(match b {
        [0x89, b'P', b'N', b'G', ..] => "image/png",
        [0xFF, 0xD8, 0xFF, ..] => "image/jpeg",
        [b'G', b'I', b'F', b'8', ..] => "image/gif",
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => "image/webp",
        [b'%', b'P', b'D', b'F', ..] => "application/pdf",
        _ => return None,
    })
}

fn guess_mime(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next()?.to_ascii_lowercase();
    let ext = path.rsplit('.').next()?;
    Some(match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "pdf" => "application/pdf",
        _ => return None,
    })
}

mod b64 {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(b: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&STANDARD.encode(b))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let s = String::deserialize(d)?;
        STANDARD
            .decode(s.as_bytes())
            .map_err(serde::de::Error::custom)
    }
}
