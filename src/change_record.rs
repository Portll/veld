//! Change records: one unit of version-control history stored as one memory.
//!
//! A change record is source-neutral. Git commits fill it today; another version-control
//! system fills the same shape by adding a [`ChangeSource`] variant and a reader that produces
//! [`ChangeRecord`]s. Everything downstream of the record (the memory content, the upsert
//! request, the external id) is built from the record alone, so every source is stored the
//! same way.
//!
//! The record is written through `POST /api/upsert` keyed by
//! `<source>:<owner/name>:<full id>`, and its content is a deterministic function of the
//! record, so writing the same unit twice leaves one memory with the same bytes.
//!
//! The git readers shell out to `git` with unit-separator and NUL delimited formats, and all
//! parsing is done by pure functions over the captured output so it can be tested without a
//! repository.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::Serialize;

use crate::declared_entities::MAX_DECLARED_NAME_CHARS;

/// Memory type every change record is stored as. `CodeEdit` is the type the server treats as
/// implementation work: lineage links an `Error` to a later `CodeEdit` as `ResolvedBy`, and it
/// is kept out of wiki pages and fact extraction, so a backfill of thousands of commits does
/// not flood either.
pub const CHANGE_MEMORY_TYPE: &str = "CodeEdit";

/// Length of the abbreviated id in the content's first line. Fixed rather than taken from
/// `git log %h`, whose length grows with the repository and would change the content of a
/// commit already stored.
pub const SHORT_ID_LEN: usize = 12;

/// Most file paths listed in the content. Beyond this the list ends with a count, so a commit
/// touching thousands of files stays under the server's content limit.
pub const MAX_LISTED_FILES: usize = 200;

/// Most files declared as `FilePath` entities. The server accepts 50 declared entities and
/// stores each as an authored tag; the commit entity and the record's two tags take three of
/// those, and the rest stay free for the server's derived tags.
pub const MAX_DECLARED_FILES: usize = 28;

/// The version-control system a change record came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeSource {
    Git,
}

impl ChangeSource {
    /// Lower-case name, used as the external-id prefix and as a tag.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Git => "git",
        }
    }

    /// What one unit of history is called in this system, as the content's first word.
    pub fn unit_noun(self) -> &'static str {
        match self {
            Self::Git => "Commit",
        }
    }

    /// The unit's name as a tag.
    pub fn unit_tag(self) -> &'static str {
        match self {
            Self::Git => "commit",
        }
    }
}

/// One unit of version-control history.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeRecord {
    pub source: ChangeSource,
    /// The unit's full identifier: for git, the 40- or 64-hex commit id.
    pub id: String,
    /// Repository as `owner/name`, the same string the Claude Code hook records.
    pub repo: String,
    /// Branch the unit is filed under, when known.
    pub branch: Option<String>,
    /// Author name, without an email address.
    pub author: String,
    /// When the unit was authored.
    pub time: DateTime<Utc>,
    pub subject: String,
    /// Message body with the intent trailer removed.
    pub body: String,
    /// Why the change was made, when the author said so.
    pub intent: Option<String>,
    /// Paths the unit changed.
    pub files: Vec<String>,
}

impl ChangeRecord {
    /// `<source>:<owner/name>:<full id>`, the key the memory is upserted under.
    pub fn external_id(&self) -> String {
        format!("{}:{}:{}", self.source.as_str(), self.repo, self.id)
    }

    /// The first [`SHORT_ID_LEN`] characters of the id.
    pub fn short_id(&self) -> &str {
        let end = self
            .id
            .char_indices()
            .nth(SHORT_ID_LEN)
            .map(|(i, _)| i)
            .unwrap_or(self.id.len());
        &self.id[..end]
    }
}

/// The memory content for a record. Deterministic: the same record always gives the same bytes.
pub fn build_content(record: &ChangeRecord) -> String {
    let mut out = format!("{} {}", record.source.unit_noun(), record.short_id());
    if let Some(branch) = &record.branch {
        out.push_str(" on ");
        out.push_str(branch);
    }
    out.push_str(" of ");
    out.push_str(&record.repo);
    out.push_str(" by ");
    out.push_str(&record.author);

    let subject = record.subject.trim();
    if !subject.is_empty() {
        out.push_str("\n\n");
        out.push_str(subject);
    }
    let body = record.body.trim();
    if !body.is_empty() {
        out.push_str("\n\n");
        out.push_str(body);
    }
    if let Some(intent) = &record.intent {
        out.push_str("\n\nIntent: ");
        out.push_str(intent);
    }
    if !record.files.is_empty() {
        out.push_str("\n\nFiles changed:");
        for path in record.files.iter().take(MAX_LISTED_FILES) {
            out.push('\n');
            out.push_str(path);
        }
        let rest = record.files.len().saturating_sub(MAX_LISTED_FILES);
        if rest > 0 {
            out.push_str(&format!("\n... and {rest} more"));
        }
    }
    out
}

/// One declared entity on the wire, as `POST /api/upsert` reads it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EntityDeclaration {
    pub name: String,
    pub label: &'static str,
}

/// The `POST /api/upsert` body for a change record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChangeUpsertRequest {
    pub user_id: String,
    pub external_id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub memory_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<EntityDeclaration>,
    pub repo: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
}

/// Build the upsert body for a record.
///
/// The unit itself is declared as a `Commit` entity and the first [`MAX_DECLARED_FILES`]
/// files as `FilePath` entities named `<owner/name>:<path>`, because a bare path is only
/// meaningful inside its repository. A path the server would refuse as an entity name (too
/// long, or holding a control character) is listed in the content but not declared, since one
/// refused declaration fails the whole request.
pub fn build_upsert_request(record: &ChangeRecord, user_id: &str) -> ChangeUpsertRequest {
    let mut entities = vec![EntityDeclaration {
        name: record.id.clone(),
        label: "Commit",
    }];
    entities.extend(
        record
            .files
            .iter()
            .map(|path| format!("{}:{}", record.repo, path.trim()))
            .filter(|name| is_declarable_name(name))
            .take(MAX_DECLARED_FILES)
            .map(|name| EntityDeclaration {
                name,
                label: "FilePath",
            }),
    );
    let author = record.author.trim();
    ChangeUpsertRequest {
        user_id: user_id.to_string(),
        external_id: record.external_id(),
        content: build_content(record),
        tags: vec![
            record.source.as_str().to_string(),
            record.source.unit_tag().to_string(),
        ],
        memory_type: CHANGE_MEMORY_TYPE,
        changed_by: (!author.is_empty()).then(|| author.to_string()),
        change_reason: record.intent.clone(),
        created_at: record.time,
        entities,
        repo: record.repo.clone(),
        branch: record.branch.clone(),
    }
}

fn is_declarable_name(name: &str) -> bool {
    let chars = name.trim().chars().count();
    chars > 0 && chars <= MAX_DECLARED_NAME_CHARS && !name.chars().any(char::is_control)
}

// =============================================================================
// Intent trailer
// =============================================================================

/// Split an `Intent:` trailer out of a commit message body.
///
/// A trailer is a line in the body's final paragraph when every line of that paragraph is a
/// `Key: value` trailer or an indented continuation of one, as git defines a trailer block.
/// The key is matched case-insensitively. An `Intent:` line anywhere else is prose and stays in
/// the body. Returns the body without the intent trailer (other trailers stay) and the intent,
/// with continuation lines joined by single spaces.
pub fn split_intent_trailer(body: &str) -> (String, Option<String>) {
    let body = body.trim_start_matches(['\n', '\r']).trim_end();
    let lines: Vec<&str> = body.lines().collect();
    let start = lines
        .iter()
        .rposition(|line| line.trim().is_empty())
        .map(|i| i + 1)
        .unwrap_or(0);
    let block = &lines[start..];
    if !is_trailer_block(block) {
        return (body.to_string(), None);
    }

    let mut intent = None;
    let mut kept: Vec<&str> = Vec::with_capacity(block.len());
    let mut i = 0;
    while i < block.len() {
        let mut end = i + 1;
        while end < block.len() && is_continuation(block[end]) {
            end += 1;
        }
        if intent.is_none() {
            if let Some((key, value)) = parse_trailer(block[i]) {
                if key.eq_ignore_ascii_case("intent") {
                    let joined = std::iter::once(value.trim())
                        .chain(block[i + 1..end].iter().map(|line| line.trim()))
                        .filter(|part| !part.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !joined.is_empty() {
                        intent = Some(joined);
                        i = end;
                        continue;
                    }
                }
            }
        }
        kept.extend_from_slice(&block[i..end]);
        i = end;
    }
    if intent.is_none() {
        return (body.to_string(), None);
    }

    let mut out: Vec<&str> = lines[..start].to_vec();
    out.extend(kept);
    (out.join("\n").trim_end().to_string(), intent)
}

fn is_trailer_block(block: &[&str]) -> bool {
    match block.first() {
        Some(first) if parse_trailer(first).is_some() => block
            .iter()
            .all(|line| parse_trailer(line).is_some() || is_continuation(line)),
        _ => false,
    }
}

/// `Key: value` where the key is ASCII letters, digits and hyphens and starts the line.
fn parse_trailer(line: &str) -> Option<(&str, &str)> {
    if line.starts_with([' ', '\t']) {
        return None;
    }
    let (key, value) = line.split_once(':')?;
    if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return None;
    }
    Some((key, value))
}

fn is_continuation(line: &str) -> bool {
    line.starts_with([' ', '\t']) && !line.trim().is_empty()
}

// =============================================================================
// Repository slug
// =============================================================================

/// `owner/name` from a remote URL, the way `repoSlugFromRemote` in `hooks/memory-hook.ts` does
/// it: drop a `scheme://host/` prefix, then an scp-style `user@host:` prefix, then a trailing
/// `.git` or `.git/`, then trailing slashes, and keep the last two path segments.
pub fn repo_slug_from_remote(url: &str) -> Option<String> {
    let mut path = url.trim();
    path = strip_scheme_and_host(path);
    path = strip_scp_prefix(path);
    if let Some(stripped) = path.strip_suffix(".git/") {
        path = stripped;
    } else if let Some(stripped) = path.strip_suffix(".git") {
        path = stripped;
    }
    path = path.trim_end_matches('/');
    let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    Some(parts[parts.len() - 2..].join("/"))
}

/// `^[a-z+]+://[^/]+/`, case-insensitive.
fn strip_scheme_and_host(s: &str) -> &str {
    let Some((scheme, rest)) = s.split_once("://") else {
        return s;
    };
    if scheme.is_empty() || !scheme.chars().all(|c| c.is_ascii_alphabetic() || c == '+') {
        return s;
    }
    match rest.find('/') {
        Some(slash) if slash > 0 => &rest[slash + 1..],
        _ => s,
    }
}

/// `^[^@/:]+@[^:/]+:`.
fn strip_scp_prefix(s: &str) -> &str {
    let Some(at) = s.find(['@', '/', ':']) else {
        return s;
    };
    if at == 0 || !s[at..].starts_with('@') {
        return s;
    }
    let host_start = at + 1;
    let Some(end) = s[host_start..].find([':', '/']) else {
        return s;
    };
    if end == 0 || !s[host_start + end..].starts_with(':') {
        return s;
    }
    &s[host_start + end + 1..]
}

// =============================================================================
// Branch resolution
// =============================================================================

/// The branch a full ref name denotes: `refs/heads/<b>` and `refs/remotes/<remote>/<b>` give
/// `<b>`; anything else (a tag, a detached `HEAD`, a bare id) gives `None`. `remotes` are the
/// repository's remote names, so a remote whose name holds a slash is stripped whole.
pub fn branch_from_full_ref(full_ref: &str, remotes: &[String]) -> Option<String> {
    let branch = if let Some(branch) = full_ref.strip_prefix("refs/heads/") {
        branch
    } else if let Some(rest) = full_ref.strip_prefix("refs/remotes/") {
        let remote = remotes
            .iter()
            .filter(|remote| {
                !remote.is_empty()
                    && rest.len() > remote.len()
                    && rest.starts_with(remote.as_str())
                    && rest[remote.len()..].starts_with('/')
            })
            .max_by_key(|remote| remote.len());
        match remote {
            Some(remote) => &rest[remote.len() + 1..],
            None => rest.split_once('/')?.1,
        }
    } else {
        return None;
    };
    (!branch.is_empty() && branch != "HEAD").then(|| branch.to_string())
}

// =============================================================================
// git log parsing
// =============================================================================

const RECORD_MARK: char = '\u{1e}';
const FIELD_SEP: char = '\u{1f}';

/// `git log` format the parser reads: a record mark, then id, parents, author name, strict
/// ISO-8601 author date, subject and body, each followed by a unit separator. Used with `-z`
/// and `--name-only`, so the header and every file name end in NUL and the first file name
/// after a header starts with a newline.
pub const GIT_LOG_FORMAT: &str = "--format=%x1e%H%x1f%P%x1f%an%x1f%aI%x1f%s%x1f%b%x1f";

/// One commit as `git log` reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct GitCommit {
    pub sha: String,
    pub parents: Vec<String>,
    pub author: String,
    pub author_date: DateTime<Utc>,
    pub subject: String,
    /// The raw body, trailers included.
    pub body: String,
    pub files: Vec<String>,
}

impl GitCommit {
    /// A commit with more than one parent.
    pub fn is_merge(&self) -> bool {
        self.parents.len() > 1
    }

    /// The change record for this commit in `repo`, filed under `branch`.
    pub fn to_change_record(&self, repo: &str, branch: Option<&str>) -> ChangeRecord {
        let (body, intent) = split_intent_trailer(&self.body);
        ChangeRecord {
            source: ChangeSource::Git,
            id: self.sha.clone(),
            repo: repo.to_string(),
            branch: branch.map(str::to_string),
            author: self.author.clone(),
            time: self.author_date,
            subject: self.subject.clone(),
            body,
            intent,
            files: self.files.clone(),
        }
    }
}

/// Parse `git log -z --name-only` output written with [`GIT_LOG_FORMAT`].
///
/// The stream is split on NUL. A token starting with the record mark is a commit header; every
/// other non-empty token is a file of the commit before it.
pub fn parse_git_log(raw: &str) -> Result<Vec<GitCommit>> {
    let mut commits = Vec::new();
    let mut current: Option<GitCommit> = None;
    let mut first_path = false;
    for token in raw.split('\0') {
        if let Some(header) = token.strip_prefix(RECORD_MARK) {
            if let Some(done) = current.take() {
                commits.push(done);
            }
            current = Some(parse_header(header)?);
            first_path = true;
            continue;
        }
        let path = if first_path {
            first_path = false;
            token.strip_prefix('\n').unwrap_or(token)
        } else {
            token
        };
        if path.is_empty() {
            continue;
        }
        match current.as_mut() {
            Some(commit) => commit.files.push(path.to_string()),
            None => bail!("git log output has a file name before any commit header"),
        }
    }
    if let Some(done) = current {
        commits.push(done);
    }
    Ok(commits)
}

fn parse_header(header: &str) -> Result<GitCommit> {
    let header = header.strip_suffix(FIELD_SEP).unwrap_or(header);
    let mut fields = header.splitn(6, FIELD_SEP);
    let mut next = |name: &str| {
        fields
            .next()
            .ok_or_else(|| anyhow!("git log header has no {name} field"))
    };
    let sha = next("id")?.trim().to_string();
    let parents = next("parents")?
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let author = next("author")?.to_string();
    let date = next("author date")?.trim();
    let subject = next("subject")?.to_string();
    let body = next("body")?.to_string();

    if !matches!(sha.len(), 40 | 64) || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("git log header has an invalid commit id: {sha:?}");
    }
    let author_date = DateTime::parse_from_rfc3339(date)
        .with_context(|| format!("commit {sha} has an unreadable author date {date:?}"))?
        .with_timezone(&Utc);
    Ok(GitCommit {
        sha,
        parents,
        author,
        author_date,
        subject,
        body,
        files: Vec::new(),
    })
}

// =============================================================================
// git readers
// =============================================================================

/// Bounds on a history walk.
#[derive(Debug, Clone, Default)]
pub struct HistoryBounds<'a> {
    /// Only commits newer than this, in any form `git log --since` accepts.
    pub since: Option<&'a str>,
    /// At most this many commits: the newest ones, still returned oldest first.
    pub max_count: Option<usize>,
}

/// Configuration and options that make the log output independent of the user's git config:
/// the root commit always lists its files, signatures are never printed, colour is off, and a
/// rename lists both of its paths whatever `diff.renames` says.
const LOG_ARGS: &[&str] = &[
    "-c",
    "log.showRoot=true",
    "-c",
    "log.showSignature=false",
    "log",
    "--no-color",
    "--no-renames",
    "-z",
    "--name-only",
    GIT_LOG_FORMAT,
];

/// Read one commit by revision in the repository at `dir`.
pub fn read_commit(dir: &Path, rev: &str) -> Result<GitCommit> {
    check_rev(rev)?;
    let mut args: Vec<&str> = LOG_ARGS.to_vec();
    args.extend(["-1", rev, "--"]);
    let raw = run_git(dir, &args)?;
    parse_git_log(&raw)?
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("git log printed no commit for {rev}"))
}

/// Read the history of `rev` in the repository at `dir`, oldest first, without merge commits.
/// One `git log` invocation reads every commit and its files.
pub fn read_history(dir: &Path, rev: &str, bounds: &HistoryBounds<'_>) -> Result<Vec<GitCommit>> {
    check_rev(rev)?;
    let since = bounds.since.map(|since| format!("--since={since}"));
    let max_count = bounds.max_count.map(|n| format!("--max-count={n}"));
    let mut args: Vec<&str> = LOG_ARGS.to_vec();
    args.extend(["--no-merges", "--reverse"]);
    if let Some(since) = &since {
        args.push(since);
    }
    if let Some(max_count) = &max_count {
        args.push(max_count);
    }
    args.extend([rev, "--"]);
    let raw = run_git(dir, &args)?;
    parse_git_log(&raw)
}

/// The repository at `dir` as `owner/name`, resolved as `detectRepo` in
/// `hooks/memory-hook.ts` resolves it: `VELD_REPO` when set, else the origin remote's
/// `owner/name`, else the name of the directory holding the main checkout's git directory.
pub fn detect_repo(dir: &Path) -> Option<String> {
    if let Ok(declared) = std::env::var("VELD_REPO") {
        let declared = declared.trim();
        if !declared.is_empty() {
            return Some(declared.to_string());
        }
    }
    if let Some(slug) = git_trimmed(dir, &["remote", "get-url", "origin"])
        .and_then(|url| repo_slug_from_remote(&url))
    {
        return Some(slug);
    }
    let common_dir = git_trimmed(dir, &["rev-parse", "--git-common-dir"])?;
    let common_dir = PathBuf::from(common_dir);
    let absolute = if common_dir.is_absolute() {
        common_dir
    } else {
        dir.join(common_dir)
    };
    let absolute = std::fs::canonicalize(&absolute).unwrap_or(absolute);
    absolute
        .parent()?
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
}

/// The branch `rev` denotes in the repository at `dir`, or `None` for a detached `HEAD`, a
/// tag, a bare commit id or anything git cannot resolve to a branch.
pub fn resolve_branch(dir: &Path, rev: &str) -> Option<String> {
    if check_rev(rev).is_err() {
        return None;
    }
    let full_ref = git_trimmed(dir, &["rev-parse", "--symbolic-full-name", rev])?;
    let remotes: Vec<String> = if full_ref.starts_with("refs/remotes/") {
        git_trimmed(dir, &["remote"])
            .map(|out| out.lines().map(|line| line.trim().to_string()).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    branch_from_full_ref(&full_ref, &remotes)
}

/// A revision that git could read as an option is refused rather than passed on.
fn check_rev(rev: &str) -> Result<()> {
    if rev.is_empty() || rev.starts_with('-') {
        bail!("invalid revision {rev:?}");
    }
    Ok(())
}

fn run_git(dir: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .context("could not run git")?;
    if !output.status.success() {
        bail!(
            "git {} failed: {}",
            args.iter()
                .find(|arg| !arg.starts_with('-') && !arg.contains('='))
                .unwrap_or(&"command"),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn git_trimmed(dir: &Path, args: &[&str]) -> Option<String> {
    let out = run_git(dir, args).ok()?;
    let out = out.trim();
    (!out.is_empty()).then(|| out.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(c: char) -> String {
        c.to_string().repeat(40)
    }

    fn record() -> ChangeRecord {
        ChangeRecord {
            source: ChangeSource::Git,
            id: "0123456789abcdef0123456789abcdef01234567".to_string(),
            repo: "Portll/veld".to_string(),
            branch: Some("main".to_string()),
            author: "Ada Lovelace".to_string(),
            time: DateTime::parse_from_rfc3339("2026-12-01T10:00:00+10:30")
                .unwrap()
                .with_timezone(&Utc),
            subject: "Store commits as change records".to_string(),
            body: "The hook used remember.\nIt now upserts.".to_string(),
            intent: Some("one memory per commit".to_string()),
            files: vec!["src/cli.rs".to_string(), "docs/a b.md".to_string()],
        }
    }

    #[test]
    fn slug_from_https_remotes() {
        assert_eq!(
            repo_slug_from_remote("https://github.com/Portll/veld.git").as_deref(),
            Some("Portll/veld")
        );
        assert_eq!(
            repo_slug_from_remote("https://github.com/Portll/veld").as_deref(),
            Some("Portll/veld")
        );
        assert_eq!(
            repo_slug_from_remote("https://github.com/Portll/veld/").as_deref(),
            Some("Portll/veld")
        );
        assert_eq!(
            repo_slug_from_remote("HTTPS://user:token@gitlab.example.com/group/sub/proj.git\n")
                .as_deref(),
            Some("sub/proj")
        );
    }

    #[test]
    fn slug_from_ssh_remotes() {
        assert_eq!(
            repo_slug_from_remote("git@github.com:Portll/veld.git").as_deref(),
            Some("Portll/veld")
        );
        assert_eq!(
            repo_slug_from_remote("git@github.com:Portll/veld").as_deref(),
            Some("Portll/veld")
        );
        assert_eq!(
            repo_slug_from_remote("ssh://git@github.com:22/Portll/veld.git").as_deref(),
            Some("Portll/veld")
        );
        assert_eq!(
            repo_slug_from_remote("git+ssh://git@github.com/Portll/veld.git/").as_deref(),
            Some("Portll/veld")
        );
    }

    #[test]
    fn slug_needs_two_segments() {
        assert_eq!(repo_slug_from_remote("https://github.com/veld.git"), None);
        assert_eq!(repo_slug_from_remote("git@github.com:veld"), None);
        assert_eq!(repo_slug_from_remote(""), None);
    }

    #[test]
    fn no_trailer_means_no_intent() {
        let body = "Explain the change.\n\nSecond paragraph.\n";
        let (rest, intent) = split_intent_trailer(body);
        assert_eq!(intent, None);
        assert_eq!(rest, "Explain the change.\n\nSecond paragraph.");
    }

    #[test]
    fn intent_trailer_is_extracted_and_other_trailers_stay() {
        let body = "Explain the change.\n\nRefs: #12\nintent: keep one memory\n  per commit\nSigned-off-by: A <a@b>\n";
        let (rest, intent) = split_intent_trailer(body);
        assert_eq!(intent.as_deref(), Some("keep one memory per commit"));
        assert_eq!(
            rest,
            "Explain the change.\n\nRefs: #12\nSigned-off-by: A <a@b>"
        );
    }

    #[test]
    fn a_body_that_is_only_the_intent_trailer_becomes_empty() {
        let (rest, intent) = split_intent_trailer("Intent: ship it\n");
        assert_eq!(intent.as_deref(), Some("ship it"));
        assert_eq!(rest, "");
    }

    #[test]
    fn other_trailers_alone_give_no_intent() {
        let body = "Text.\n\nSigned-off-by: A <a@b>\nRefs: #3";
        let (rest, intent) = split_intent_trailer(body);
        assert_eq!(intent, None);
        assert_eq!(rest, body);
    }

    #[test]
    fn intent_mid_body_is_not_a_trailer() {
        let body = "Intent: this line opens the body.\n\nThe last paragraph is prose.";
        assert_eq!(split_intent_trailer(body), (body.to_string(), None));

        let mixed = "First.\n\nSome prose here\nIntent: not a trailer block";
        assert_eq!(split_intent_trailer(mixed), (mixed.to_string(), None));
    }

    #[test]
    fn content_with_every_part() {
        assert_eq!(
            build_content(&record()),
            "Commit 0123456789ab on main of Portll/veld by Ada Lovelace\n\n\
             Store commits as change records\n\n\
             The hook used remember.\nIt now upserts.\n\n\
             Intent: one memory per commit\n\n\
             Files changed:\nsrc/cli.rs\ndocs/a b.md"
        );
    }

    #[test]
    fn content_without_branch_body_intent_or_files() {
        let mut r = record();
        r.branch = None;
        r.body = String::new();
        r.intent = None;
        r.files.clear();
        assert_eq!(
            build_content(&r),
            "Commit 0123456789ab of Portll/veld by Ada Lovelace\n\nStore commits as change records"
        );
    }

    #[test]
    fn content_lists_at_most_the_file_cap() {
        let mut r = record();
        r.files = (0..MAX_LISTED_FILES + 3).map(|i| format!("f{i}")).collect();
        let content = build_content(&r);
        assert!(content.ends_with(&format!("\nf{}\n... and 3 more", MAX_LISTED_FILES - 1)));
        assert_eq!(build_content(&r), content, "content is deterministic");
    }

    #[test]
    fn payload_carries_the_contract_fields() {
        let r = record();
        let request = build_upsert_request(&r, "claude-code");
        assert_eq!(
            request.external_id,
            "git:Portll/veld:0123456789abcdef0123456789abcdef01234567"
        );
        assert_eq!(request.tags, vec!["git".to_string(), "commit".to_string()]);
        assert_eq!(request.memory_type, "CodeEdit");
        assert_eq!(request.changed_by.as_deref(), Some("Ada Lovelace"));
        assert_eq!(
            request.change_reason.as_deref(),
            Some("one memory per commit")
        );
        assert_eq!(request.repo, "Portll/veld");
        assert_eq!(request.branch.as_deref(), Some("main"));
        assert_eq!(request.created_at, r.time);
        assert_eq!(request.content, build_content(&r));
        assert_eq!(
            request.entities,
            vec![
                EntityDeclaration {
                    name: r.id.clone(),
                    label: "Commit"
                },
                EntityDeclaration {
                    name: "Portll/veld:src/cli.rs".to_string(),
                    label: "FilePath"
                },
                EntityDeclaration {
                    name: "Portll/veld:docs/a b.md".to_string(),
                    label: "FilePath"
                },
            ]
        );
    }

    #[test]
    fn payload_is_accepted_by_the_server_request_type() {
        let mut r = record();
        r.branch = None;
        r.intent = None;
        r.files = (0..100).map(|i| format!("dir/file {i}.rs")).collect();
        let json = serde_json::to_value(build_upsert_request(&r, "u")).unwrap();
        assert!(json.get("branch").is_none(), "an unknown branch is omitted");
        assert!(json.get("change_reason").is_none());
        let parsed: crate::handlers::remember::UpsertRequest =
            serde_json::from_value(json).expect("the server must accept the payload");
        assert_eq!(parsed.repo.as_deref(), Some("Portll/veld"));
        assert_eq!(parsed.branch, None);
        assert_eq!(parsed.created_at, Some(r.time));
        assert_eq!(parsed.memory_type.as_deref(), Some("CodeEdit"));
        assert_eq!(parsed.entities.len(), 1 + MAX_DECLARED_FILES);
        crate::declared_entities::validate(&parsed.entities)
            .expect("the declared entities pass the server's validation");
        crate::handlers::remember::parse_experience_type(parsed.memory_type.as_ref())
            .expect("the memory type is one the server knows");
    }

    #[test]
    fn branches_from_full_refs() {
        let remotes = vec!["origin".to_string(), "team/fork".to_string()];
        assert_eq!(
            branch_from_full_ref("refs/heads/feature/x", &remotes).as_deref(),
            Some("feature/x")
        );
        assert_eq!(
            branch_from_full_ref("refs/remotes/origin/main", &remotes).as_deref(),
            Some("main")
        );
        assert_eq!(
            branch_from_full_ref("refs/remotes/team/fork/dev", &remotes).as_deref(),
            Some("dev")
        );
        assert_eq!(
            branch_from_full_ref("refs/remotes/origin/HEAD", &remotes),
            None
        );
        assert_eq!(branch_from_full_ref("HEAD", &remotes), None);
        assert_eq!(branch_from_full_ref("refs/tags/v1.0", &remotes), None);
    }

    #[test]
    fn history_parses_from_captured_output() {
        let a = sha('a');
        let b = sha('b');
        let c = sha('c');
        let raw = format!(
            "\u{1e}{a}\u{1f}\u{1f}Ada Lovelace\u{1f}2026-01-01T00:00:01+00:00\u{1f}first\u{1f}\u{1f}\0\
             \na file.txt\0\
             \u{1e}{b}\u{1f}{a}\u{1f}Ada Lovelace\u{1f}2026-01-01T09:30:02+09:30\u{1f}second\u{1f}body line\n\nIntent: do the thing\n\u{1f}\0\
             \nb\0dir with space/c d.rs\0\
             \u{1e}{c}\u{1f}{b}\u{1f}Grace Hopper\u{1f}2026-01-01T00:00:03+00:00\u{1f}empty\u{1f}\u{1f}\0"
        );
        let commits = parse_git_log(&raw).unwrap();
        assert_eq!(commits.len(), 3);

        assert_eq!(commits[0].sha, a);
        assert!(commits[0].parents.is_empty());
        assert_eq!(commits[0].subject, "first");
        assert_eq!(commits[0].body, "");
        assert_eq!(commits[0].files, vec!["a file.txt".to_string()]);

        assert_eq!(commits[1].parents, vec![a.clone()]);
        assert_eq!(
            commits[1].author_date,
            DateTime::parse_from_rfc3339("2026-01-01T00:00:02Z").unwrap()
        );
        assert_eq!(
            commits[1].files,
            vec!["b".to_string(), "dir with space/c d.rs".to_string()]
        );
        let record = commits[1].to_change_record("o/n", Some("main"));
        assert_eq!(record.intent.as_deref(), Some("do the thing"));
        assert_eq!(record.body, "body line");

        assert_eq!(commits[2].author, "Grace Hopper");
        assert!(commits[2].files.is_empty());
        assert!(!commits[2].is_merge());
    }

    #[test]
    fn history_parse_rejects_malformed_output() {
        assert!(parse_git_log("stray\0").is_err());
        assert!(parse_git_log(
            "\u{1e}nothex\u{1f}\u{1f}a\u{1f}2026-01-01T00:00:00Z\u{1f}s\u{1f}\u{1f}\0"
        )
        .is_err());
        assert!(parse_git_log("").unwrap().is_empty());
    }

    #[test]
    fn options_shaped_revisions_are_refused() {
        let dir = Path::new(".");
        assert!(read_history(dir, "--all", &HistoryBounds::default()).is_err());
        assert!(read_commit(dir, "").is_err());
        assert_eq!(resolve_branch(dir, "-x"), None);
    }

    /// Run git in `dir` with a config that cannot reach the operator's hooks or signing setup.
    fn git_in(dir: &Path, args: &[&str], date: Option<&str>) -> String {
        let mut cmd = Command::new("git");
        cmd.arg("-C")
            .arg(dir)
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            // An exported identity outranks the user.name the test configures.
            .env_remove("GIT_AUTHOR_NAME")
            .env_remove("GIT_AUTHOR_EMAIL")
            .env_remove("GIT_COMMITTER_NAME")
            .env_remove("GIT_COMMITTER_EMAIL");
        if let Some(date) = date {
            cmd.env("GIT_AUTHOR_DATE", date)
                .env("GIT_COMMITTER_DATE", date);
        }
        let out = cmd.output().expect("the tests need a git binary on PATH");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    #[test]
    fn history_reader_skips_merges_and_returns_oldest_first() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        git_in(dir, &["init", "-q"], None);
        git_in(dir, &["symbolic-ref", "HEAD", "refs/heads/main"], None);
        git_in(dir, &["config", "user.name", "Test Author"], None);
        git_in(dir, &["config", "user.email", "test@example.com"], None);

        std::fs::write(dir.join("a file.txt"), "one\n").unwrap();
        git_in(dir, &["add", "."], None);
        git_in(
            dir,
            &["commit", "-q", "-m", "first commit"],
            Some("2026-01-01T00:00:01+00:00"),
        );
        let first = git_in(dir, &["rev-parse", "HEAD"], None);

        git_in(dir, &["checkout", "-q", "-b", "feature"], None);
        std::fs::write(dir.join("b.txt"), "two\n").unwrap();
        git_in(dir, &["add", "."], None);
        git_in(
            dir,
            &[
                "commit",
                "-q",
                "-m",
                "second commit",
                "-m",
                "Intent: test the reader",
            ],
            Some("2026-01-01T00:00:02+00:00"),
        );
        let second = git_in(dir, &["rev-parse", "HEAD"], None);

        git_in(dir, &["checkout", "-q", "main"], None);
        git_in(
            dir,
            &["merge", "-q", "--no-ff", "-m", "merge feature", "feature"],
            Some("2026-01-01T00:00:03+00:00"),
        );

        let head = read_commit(dir, "HEAD").unwrap();
        assert!(head.is_merge(), "HEAD is the merge commit");

        let history = read_history(dir, "HEAD", &HistoryBounds::default()).unwrap();
        let shas: Vec<&str> = history.iter().map(|c| c.sha.as_str()).collect();
        assert_eq!(shas, vec![first.as_str(), second.as_str()]);
        assert_eq!(history[0].subject, "first commit");
        assert_eq!(history[0].files, vec!["a file.txt".to_string()]);
        assert_eq!(history[1].files, vec!["b.txt".to_string()]);
        assert_eq!(history[1].author, "Test Author");
        assert_eq!(
            history[1].to_change_record("o/n", None).intent.as_deref(),
            Some("test the reader")
        );

        let newest = read_history(
            dir,
            "HEAD",
            &HistoryBounds {
                since: None,
                max_count: Some(1),
            },
        )
        .unwrap();
        assert_eq!(newest.len(), 1);
        assert_eq!(newest[0].sha, second);

        assert_eq!(resolve_branch(dir, "HEAD").as_deref(), Some("main"));
        assert_eq!(resolve_branch(dir, &first), None);
        assert!(detect_repo(dir).is_some());
    }
}
