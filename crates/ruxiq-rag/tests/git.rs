#![cfg(feature = "git")]

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_rag::loader::{GitLoader, Loader};
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase, Query};
use ruxiq_testkit::HashEmbedder;

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=Test",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .expect("git must be installed to run these tests");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

fn write(dir: &Path, path: &str, content: &str) {
    let full = dir.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, content).unwrap();
}

fn commit(dir: &Path, msg: &str) -> String {
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", msg]);
    git(dir, &["rev-parse", "HEAD"])
}

fn repo() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    git(dir.path(), &["init", "-q"]);
    dir
}

async fn load(loader: &GitLoader) -> Vec<ruxiq_rag::Result<ruxiq_rag::model::Document>> {
    loader.load().collect().await
}

#[tokio::test]
async fn loads_only_tracked_files_with_commit_metadata() {
    let dir = repo();
    write(dir.path(), ".gitignore", "secret.txt\nbuild/\n");
    write(dir.path(), "README.md", "# Project\nabout the project");
    write(dir.path(), "src/lib.rs", "pub fn answer() -> u32 { 42 }");
    write(dir.path(), "secret.txt", "api key");
    write(dir.path(), "build/out.txt", "artifact");
    write(dir.path(), "logo.png", "\u{0}\u{1}binary");
    let sha = commit(dir.path(), "initial");
    write(dir.path(), "untracked.txt", "not committed");

    let docs: Vec<_> = load(&GitLoader::new(dir.path().to_str().unwrap()))
        .await
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    let mut paths: Vec<_> = docs
        .iter()
        .map(|d| d.metadata["path"].as_str().unwrap().to_owned())
        .collect();
    paths.sort();
    assert_eq!(paths, ["README.md", "src/lib.rs"]);

    let readme = docs
        .iter()
        .find(|d| d.metadata["path"] == "README.md")
        .unwrap();
    assert_eq!(readme.mime, "text/markdown");
    assert_eq!(readme.metadata["commit"], sha);
    assert_eq!(readme.metadata["blob"].as_str().unwrap().len(), 40);
    assert!(readme.source.uri.ends_with("#README.md"));
    assert!(
        !readme.source.uri.contains(&sha),
        "uri must be stable across commits"
    );
}

#[tokio::test]
async fn documents_carry_the_commit_time_for_temporal_retrieval() {
    let dir = repo();
    write(dir.path(), "a.md", "x");
    let sha = commit(dir.path(), "c");
    let expected: i64 = git(dir.path(), &["show", "-s", "--format=%ct", &sha])
        .parse()
        .unwrap();
    let docs = load(&GitLoader::new(dir.path().to_str().unwrap())).await;
    let committed = docs[0].as_ref().unwrap().metadata["committed_at"]
        .as_i64()
        .unwrap();
    assert_eq!(committed, expected);
    assert_eq!(
        ruxiq_rag::parse_timestamp(&serde_json::json!(committed)),
        Some(expected)
    );
}

#[tokio::test]
async fn reads_a_past_revision_and_filters_by_subdir() {
    let dir = repo();
    write(dir.path(), "docs/a.md", "version one");
    write(dir.path(), "src/x.rs", "// code");
    let first = commit(dir.path(), "v1");
    write(dir.path(), "docs/a.md", "version two");
    commit(dir.path(), "v2");

    let old = load(
        &GitLoader::new(dir.path().to_str().unwrap())
            .rev(&first)
            .subdir("docs"),
    )
    .await;
    assert_eq!(old.len(), 1);
    assert_eq!(old[0].as_ref().unwrap().content, "version one");
    let head = load(&GitLoader::new(dir.path().to_str().unwrap()).subdir("docs")).await;
    assert_eq!(head[0].as_ref().unwrap().content, "version two");
}

#[tokio::test]
async fn bad_revisions_and_repositories_are_reported() {
    let dir = repo();
    write(dir.path(), "a.md", "x");
    commit(dir.path(), "c");
    let missing_rev =
        load(&GitLoader::new(dir.path().to_str().unwrap()).rev("no-such-branch")).await;
    assert!(missing_rev[0].is_err());
    let flag_rev = load(&GitLoader::new(dir.path().to_str().unwrap()).rev("--output=/tmp/x")).await;
    assert!(flag_rev[0].is_err());

    let not_a_repo = tempfile::tempdir().unwrap();
    assert!(load(&GitLoader::new(not_a_repo.path().to_str().unwrap())).await[0].is_err());
    assert!(load(&GitLoader::new("ext::sh -c touch% /tmp/pwned")).await[0].is_err());
}

#[tokio::test]
async fn new_commits_update_in_place_and_only_changed_files_cost_embeddings() {
    let dir = repo();
    write(dir.path(), "a.md", "stable notes about rust ownership");
    write(dir.path(), "b.md", "volatile notes about baking bread");
    commit(dir.path(), "one");

    let embedder = Arc::new(HashEmbedder::default());
    let kb = KnowledgeBase::new(embedder.clone(), Arc::new(InMemoryVectorStore::new())).unwrap();
    let loader = GitLoader::new(dir.path().to_str().unwrap());
    assert!(kb.sync(&loader).await.unwrap().ingest.is_success());
    let after_first = embedder.texts_embedded();

    write(dir.path(), "b.md", "volatile notes about brewing coffee");
    let sha2 = commit(dir.path(), "two");
    let report = kb.sync(&loader).await.unwrap();
    assert_eq!(report.ingest.chunks_added, 1);
    assert_eq!(report.ingest.chunks_unchanged, 1);
    assert_eq!(
        embedder.texts_embedded() - after_first,
        1,
        "only the edited file is re-embedded"
    );

    let hits = kb
        .search(&Query::new("brewing coffee").top_k(1))
        .await
        .unwrap();
    assert_eq!(hits[0].chunk.metadata["commit"], sha2);
}

#[tokio::test]
async fn files_deleted_in_git_are_removed_by_sync() {
    let dir = repo();
    write(dir.path(), "keep.md", "keep me");
    write(dir.path(), "gone.md", "delete me");
    commit(dir.path(), "one");
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    let loader = GitLoader::new(dir.path().to_str().unwrap());
    kb.sync(&loader).await.unwrap();

    git(dir.path(), &["rm", "-q", "gone.md"]);
    commit(dir.path(), "two");
    let report = kb.sync(&loader).await.unwrap();
    assert_eq!(report.removed.len(), 1);
    assert!(report.removed[0].ends_with("#gone.md"));
}

#[tokio::test]
async fn many_files_stream_through_a_single_cat_file_process() {
    let dir = repo();
    for i in 0..120 {
        write(
            dir.path(),
            &format!("notes/n{i}.md"),
            &format!("note number {i} {}", "padding ".repeat(i % 7)),
        );
    }
    commit(dir.path(), "bulk");
    let docs = load(&GitLoader::new(dir.path().to_str().unwrap())).await;
    assert_eq!(docs.len(), 120);
    assert!(docs.iter().all(|d| d.is_ok()));
    let d = docs
        .iter()
        .map(|d| d.as_ref().unwrap())
        .find(|d| d.metadata["path"] == "notes/n77.md")
        .unwrap();
    assert!(d.content.starts_with("note number 77"));
}
