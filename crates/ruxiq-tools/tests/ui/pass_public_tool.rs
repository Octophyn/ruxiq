//! A public tool in a module, a raw identifier, sync and async, and every option.
mod tools {
    use ruxiq_tools::{ToolArgs, ToolError, tool};
    #[allow(unused_imports)]
    use ruxiq_tools::Tool;

    /// Books a table.
    ///
    /// # Arguments
    /// - `r#type`: "indoor" or "outdoor".
    /// - `guests`: How many people.
    #[tool(name = "book", description = "Books a table.", read_only, idempotent, long_running,
           risk = Dangerous, permission = "book", permission = "pay", tag = "a", tag = "b", timeout_ms = 10)]
    pub async fn book_table(r#type: String, guests: u8) -> Result<String, ToolError> {
        Ok(format!("{type} for {guests}", type = r#type))
    }

    /// Nothing to see.
    #[tool]
    pub fn noop() {}

    /// Arguments for a nested type.
    #[derive(ToolArgs)]
    pub struct Empty {}

    /// Unit structs take no arguments.
    #[derive(ToolArgs)]
    pub struct Unit;
}

fn main() {
    let _ = tools::book_table_tool();
    let _ = tools::noop_tool();
    let _ = ruxiq_tools::schema_of::<tools::Empty>();
    let _ = ruxiq_tools::schema_of::<tools::Unit>();
}
