#![cfg(feature = "treesitter")]

use std::sync::Arc;

use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase, Query};
use ruxiq_testkit::HashEmbedder;

#[tokio::test]
async fn source_files_are_chunked_by_symbol_in_the_default_pipeline() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("billing.py"),
        "def calculate_invoice_total(items):\n    return sum(i.price for i in items)\n\n\ndef send_reminder_email(customer):\n    return f'reminder for {customer}'\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("notes.md"),
        "# Notes\n\nGeneral text about invoices and reminders.\n",
    )
    .unwrap();

    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    assert!(kb.ingest_dir(dir.path()).await.is_success());

    let hits = kb
        .search(&Query::new("send reminder email customer").top_k(5))
        .await
        .unwrap();
    let code_hit = hits
        .iter()
        .find(|h| h.chunk.metadata.get("language").is_some())
        .expect("a code chunk");
    assert_eq!(code_hit.chunk.metadata["language"], "python");
    assert!(
        code_hit.chunk.text.starts_with("def ") || code_hit.chunk.metadata.get("symbols").is_some()
    );
    assert_eq!(code_hit.chunk.metadata["extension"], "py");

    // markdown still goes through the markdown chunker
    let md = hits
        .iter()
        .find(|h| h.chunk.source.uri.ends_with("notes.md"))
        .unwrap();
    assert_eq!(md.chunk.metadata["section_path"], "Notes");
}
