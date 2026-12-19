use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use ruxiq_tools::{FnTool, NoArgs, Risk, Tool, ToolContext, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::artifact::{Artifact, is_textual};
use crate::error::SessionError;
use crate::handle::SessionHandle;

#[derive(Deserialize, JsonSchema)]
struct SaveArgs {
    /// File-like name, e.g. `report.md`. Start it with `user:` to keep it for all of this user's sessions.
    name: String,
    /// The content: text, or base64 when `base64` is true.
    content: String,
    /// Defaults to `text/plain`.
    mime_type: Option<String>,
    /// Set when `content` is base64-encoded binary data.
    base64: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
struct LoadArgs {
    name: String,
    /// A specific version; the latest when omitted.
    version: Option<u64>,
    /// Return binary content as base64 instead of a description.
    base64: Option<bool>,
}

fn handle(ctx: &ToolContext) -> Result<SessionHandle, ToolError> {
    ctx.extension::<SessionHandle>().cloned().ok_or_else(|| {
        ToolError::failed(
            "artifacts are available only inside a session (run the agent through a `Runner`)",
        )
    })
}

fn map_err(e: SessionError) -> ToolError {
    match e {
        SessionError::Invalid(m) | SessionError::Rejected(m) => ToolError::InvalidInput(m),
        SessionError::Denied(m) => ToolError::Denied(m),
        SessionError::Store(m) => ToolError::transient(m),
        other => ToolError::failed(other.to_string()),
    }
}

/// `save_artifact`, `load_artifact` and `list_artifacts`, working on the session of the current turn.
///
/// They need a [`SessionHandle`] in the tool context, which [`Runner`](crate::Runner) provides. Size and type limits
/// come from the artifact store (wrap it in [`LimitedArtifacts`](crate::LimitedArtifacts)).
pub fn artifact_tools() -> Vec<Arc<dyn Tool>> {
    let save = FnTool::with_context(
        "save_artifact",
        "Saves a file (a document, data, code) so it can be loaded later in this session. Saving under an existing name adds a new version.",
        |ctx: ToolContext, a: SaveArgs| async move {
            let h = handle(&ctx)?;
            let data = if a.base64.unwrap_or(false) {
                B64.decode(a.content.trim())
                    .map_err(|e| ToolError::InvalidInput(format!("`content` is not valid base64: {e}")))?
            } else {
                a.content.into_bytes()
            };
            let artifact = Artifact::new(a.mime_type.unwrap_or_else(|| "text/plain".into()), data);
            let info = h.save_artifact(&a.name, &artifact).await.map_err(map_err)?;
            Ok(format!(
                "Saved `{}` version {} ({}, {} bytes).",
                info.name, info.version, info.mime_type, info.size
            ))
        },
    )
    .risk(Risk::Sensitive);

    let load = FnTool::with_context(
        "load_artifact",
        "Loads a file saved earlier in this session (or a `user:` file from any of the user's sessions).",
        |ctx: ToolContext, a: LoadArgs| async move {
            let h = handle(&ctx)?;
            let Some((info, artifact)) = h.load_artifact(&a.name, a.version).await.map_err(map_err)? else {
                return Err(ToolError::failed(match a.version {
                    Some(v) => format!("there is no version {v} of `{}`", a.name),
                    None => format!("there is no artifact `{}`; list_artifacts shows what exists", a.name),
                }));
            };
            if is_textual(&info.mime_type)
                && let Some(text) = artifact.as_text()
            {
                return Ok(text.to_string());
            }
            if a.base64.unwrap_or(false) {
                return Ok(B64.encode(&artifact.data));
            }
            Ok(format!(
                "`{}` version {} is {} ({} bytes) and cannot be shown as text; load it with `base64: true` to get the bytes.",
                info.name, info.version, info.mime_type, info.size
            ))
        },
    )
    .read_only();

    let list = FnTool::with_context(
        "list_artifacts",
        "Lists the files saved in this session and the user's `user:` files.",
        |ctx: ToolContext, _: NoArgs| async move {
            let names = handle(&ctx)?.list_artifacts().await.map_err(map_err)?;
            Ok(if names.is_empty() {
                "No artifacts yet.".to_string()
            } else {
                names.join("\n")
            })
        },
    )
    .read_only();

    vec![Arc::new(save), Arc::new(load), Arc::new(list)]
}
