//! Input validation for enterprise security
//! Prevents injection attacks, ensures data integrity, protects against ReDoS

use anyhow::{anyhow, Result};
use regex::Regex;

/// Maximum lengths for security
pub const MAX_USER_ID_LENGTH: usize = 128;
/// The default maximum content length, in BYTES.
///
/// Bytes, not characters: a CJK document is rejected at roughly a third of
/// this many characters, and the error message says bytes so the caller is
/// not misled about which limit it hit.
pub const DEFAULT_MAX_CONTENT_LENGTH: usize = 50_000;

/// The maximum content length in bytes, read at call time.
///
/// Read at call time, never cached at module load: a cached read defeats every
/// test and every operator who sets the variable afterwards. The variable name
/// is written out here rather than passed in, so
/// `docs/generators/src/bin/gen-config-ref.rs` — which matches literal
/// `env::var("VELD_…")` — lists it.
pub fn max_content_length() -> usize {
    std::env::var("VELD_MAX_CONTENT_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(DEFAULT_MAX_CONTENT_LENGTH)
}

/// The content exceeded the configured cap.
///
/// Its own type, so the HTTP layer can answer 413 instead of 400. "Too large"
/// and "malformed" are different answers and a client cannot act on one of
/// them: a 400 says fix your request, a 413 says split it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentTooLarge {
    pub size: usize,
    pub max: usize,
}

impl std::fmt::Display for ContentTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "content too long: {} bytes (max: {} bytes)",
            self.size, self.max
        )
    }
}

impl std::error::Error for ContentTooLarge {}
pub const MAX_PATTERN_LENGTH: usize = 256; // Max regex pattern length
pub const MAX_ENTITY_LENGTH: usize = 256; // Max entity name length
pub const MAX_REPO_LENGTH: usize = 200; // Max repository slug length, in chars
pub const MAX_OBJECTIVE_LENGTH: usize = 2_000; // Max recall objective length, in chars
#[allow(unused)] // Public API - available for validation
pub const MAX_METADATA_SIZE: usize = 10_000; // Max metadata JSON size (10KB)
#[allow(unused)] // Public API - available for validation
pub const MAX_ENTITIES_PER_MEMORY: usize = 50; // Max entities per memory

/// Directories under the data root that are not tenants: shared stores, backups, the
/// instance registry (on macOS the config directory holding `instances/` is the data
/// root) and the replication follower's cursors. A user_id naming one would open a
/// tenant's stores inside it.
pub const RESERVED_DATA_DIRS: &[&str] = &[
    "audit_logs",
    "audit_logs.pre_cf_migration",
    "backups",
    "feedback",
    "feedback.pre_cf_migration",
    "semantic_facts",
    "files",
    "files.pre_cf_migration",
    "prospective",
    "prospective.pre_cf_migration",
    "todos",
    "todos.pre_cf_migration",
    "shared",
    "instances",
    "replication",
    "collective",
];

/// Case-insensitive, because the default macOS filesystem is.
pub fn is_reserved_data_dir(name: &str) -> bool {
    RESERVED_DATA_DIRS
        .iter()
        .any(|dir| dir.eq_ignore_ascii_case(name))
}

/// Validate user_id
pub fn validate_user_id(user_id: &str) -> Result<()> {
    if user_id.is_empty() {
        return Err(anyhow!("user_id cannot be empty"));
    }

    if user_id.len() > MAX_USER_ID_LENGTH {
        return Err(anyhow!(
            "user_id too long: {} chars (max: {})",
            user_id.len(),
            MAX_USER_ID_LENGTH
        ));
    }

    // Only allow alphanumeric, dash, underscore
    if !user_id
        .chars()
        .all(|c| c.is_alphanumeric() || c == '-' || c == '_' || c == '@' || c == '.')
    {
        return Err(anyhow!(
            "user_id contains invalid characters (allowed: alphanumeric, -, _, @, .)"
        ));
    }

    // Prevent path traversal attacks (.. sequences)
    if user_id.contains("..") {
        return Err(anyhow!(
            "user_id contains invalid path traversal sequence (..)"
        ));
    }

    // Reject leading/trailing dots which could be problematic on some filesystems
    if user_id.starts_with('.') || user_id.ends_with('.') {
        return Err(anyhow!("user_id cannot start or end with a dot"));
    }

    // Reject absolute paths — PathBuf::join with an absolute path ignores the base
    if std::path::Path::new(user_id).is_absolute() {
        return Err(anyhow!("user_id cannot be an absolute path"));
    }

    // Reject Windows reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9)
    // These cause issues when used as directory names on Windows
    {
        let upper = user_id.to_uppercase();
        // Strip any extension (e.g., "CON.txt" is still reserved on Windows)
        let stem = upper.split('.').next().unwrap_or(&upper);
        const DEVICE_NAMES: &[&str] = &[
            "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
            "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
        ];
        if DEVICE_NAMES.contains(&stem) {
            return Err(anyhow!(
                "user_id cannot be a Windows reserved device name: {}",
                user_id
            ));
        }
    }

    if is_reserved_data_dir(user_id) {
        return Err(anyhow!(
            "user_id names a reserved data directory, not a tenant: {}",
            user_id
        ));
    }

    Ok(())
}

/// Validate memory_id (UUID format)
pub fn validate_memory_id(memory_id: &str) -> Result<uuid::Uuid> {
    uuid::Uuid::parse_str(memory_id).map_err(|e| anyhow!("Invalid memory_id UUID format: {e}"))
}

/// Validate memory_id as either a full UUID or a hex prefix (8+ chars).
///
/// Returns `Ok(Some(uuid))` for valid full UUIDs, `Ok(None)` for valid hex prefixes
/// that require resolution against stored memories.
pub fn validate_memory_id_or_prefix(memory_id: &str) -> Result<Option<uuid::Uuid>> {
    // Fast path: try full UUID first
    if let Ok(uuid) = uuid::Uuid::parse_str(memory_id) {
        return Ok(Some(uuid));
    }

    // Validate as hex prefix: minimum 8 chars, all hex digits
    let trimmed = memory_id.trim();
    if trimmed.len() < 8 {
        return Err(anyhow!(
            "Memory ID must be a full UUID or at least 8 hex characters, got {} chars",
            trimmed.len()
        ));
    }

    if !trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(anyhow!(
            "Memory ID prefix contains invalid characters (only hex digits 0-9, a-f allowed)"
        ));
    }

    Ok(None)
}

/// Validate content
pub fn validate_content(content: &str, allow_empty: bool) -> Result<()> {
    if !allow_empty && content.trim().is_empty() {
        return Err(anyhow!("content cannot be empty"));
    }

    let max = max_content_length();
    if content.len() > max {
        return Err(anyhow::Error::new(ContentTooLarge {
            size: content.len(),
            max,
        }));
    }

    Ok(())
}

/// Validate embeddings vector
pub fn validate_embeddings(embeddings: &[f32]) -> Result<()> {
    if embeddings.is_empty() {
        return Err(anyhow!("embeddings cannot be empty"));
    }

    // Common embedding dimensions: 384, 512, 768, 1024, 1536
    let valid_dims = [128, 256, 384, 512, 768, 1024, 1536, 2048];
    if !valid_dims.contains(&embeddings.len()) {
        return Err(anyhow!(
            "Unusual embedding dimension: {}. Common dimensions: {:?}",
            embeddings.len(),
            valid_dims
        ));
    }

    // Check for NaN or Inf
    if embeddings.iter().any(|&v| !v.is_finite()) {
        return Err(anyhow!("embeddings contain NaN or Inf values"));
    }

    Ok(())
}

/// Validate importance threshold
pub fn validate_importance_threshold(threshold: f32) -> Result<()> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(anyhow!(
            "importance_threshold must be between 0.0 and 1.0, got: {threshold}"
        ));
    }
    Ok(())
}

/// Validate max_results
pub fn validate_max_results(max_results: usize) -> Result<()> {
    if max_results == 0 {
        return Err(anyhow!("max_results must be greater than 0"));
    }

    if max_results > 10_000 {
        return Err(anyhow!(
            "max_results too large: {max_results} (max: 10,000)"
        ));
    }

    Ok(())
}

/// Validate and compile a regex pattern with ReDoS protection
///
/// Validates and compiles a regex pattern safely.
///
/// The `regex` crate guarantees linear-time matching by construction
/// (no backtracking engine), so ReDoS is not a concern. We only enforce
/// length limits and delegate to the crate's built-in size/complexity limits.
pub fn validate_and_compile_pattern(pattern: &str) -> Result<Regex> {
    if pattern.is_empty() {
        return Err(anyhow!("Pattern cannot be empty"));
    }

    if pattern.len() > MAX_PATTERN_LENGTH {
        return Err(anyhow!(
            "Pattern too long: {} chars (max: {})",
            pattern.len(),
            MAX_PATTERN_LENGTH
        ));
    }

    // regex crate has built-in size/complexity limits and guarantees linear-time matching
    Regex::new(pattern).map_err(|e| anyhow!("Invalid regex pattern: {e}"))
}

/// Validate entity name
pub fn validate_entity(entity: &str) -> Result<()> {
    if entity.is_empty() {
        return Err(anyhow!("Entity name cannot be empty"));
    }

    if entity.len() > MAX_ENTITY_LENGTH {
        return Err(anyhow!(
            "Entity name too long: {} chars (max: {})",
            entity.len(),
            MAX_ENTITY_LENGTH
        ));
    }

    // Only allow printable characters, no control characters
    if entity.chars().any(|c| c.is_control()) {
        return Err(anyhow!("Entity name contains invalid control characters"));
    }

    // No path traversal patterns
    if entity.contains("..") || entity.contains('/') || entity.contains('\\') {
        return Err(anyhow!("Entity name contains invalid path characters"));
    }

    Ok(())
}

/// Validate a repository slug and return it trimmed.
pub fn validate_repo(repo: &str) -> Result<String> {
    let repo = repo.trim();
    if repo.is_empty() {
        return Err(anyhow!("repo cannot be empty"));
    }

    let chars = repo.chars().count();
    if chars > MAX_REPO_LENGTH {
        return Err(anyhow!(
            "repo too long: {chars} chars (max: {MAX_REPO_LENGTH})"
        ));
    }

    if repo.chars().any(|c| c.is_control()) {
        return Err(anyhow!("repo contains control characters"));
    }

    Ok(repo.to_string())
}

/// Validate a branch name and return it trimmed: non-empty, at most [`MAX_REPO_LENGTH`]
/// chars, no control characters.
pub fn validate_branch(branch: &str) -> Result<String> {
    let branch = branch.trim();
    if branch.is_empty() {
        return Err(anyhow!("branch cannot be empty"));
    }
    let chars = branch.chars().count();
    if chars > MAX_REPO_LENGTH {
        return Err(anyhow!(
            "branch too long: {chars} chars (max: {MAX_REPO_LENGTH})"
        ));
    }
    if branch.chars().any(|c| c.is_control()) {
        return Err(anyhow!("branch contains control characters"));
    }
    Ok(branch.to_string())
}

/// Validate the branch a write records with its repository. A branch belongs to a
/// repository, so a branch without `repo` is refused rather than dropped; otherwise it is
/// checked by [`validate_branch`] and comes back trimmed.
pub fn validate_write_branch(repo: Option<&str>, branch: Option<&str>) -> Result<Option<String>> {
    match (repo, branch) {
        (_, None) => Ok(None),
        (None, Some(_)) => Err(anyhow!("branch requires repo")),
        (Some(_), Some(branch)) => validate_branch(branch).map(Some),
    }
}

/// Validate where a question is asked from: a repository slug under [`validate_repo`]'s
/// rules and, when given, a branch name under [`validate_branch`]'s. Both come back trimmed.
pub fn validate_scope(repo: &str, branch: Option<&str>) -> Result<(String, Option<String>)> {
    let repo = validate_repo(repo)?;
    let branch = branch
        .map(validate_branch)
        .transpose()
        .map_err(|e| anyhow!("scope {e}"))?;
    Ok((repo, branch))
}

/// Validate what a recall's caller says it is working on, and return it trimmed. Free text
/// such as a plan and task title: newlines and tabs are kept, other control characters are
/// refused, and it is at most [`MAX_OBJECTIVE_LENGTH`] chars.
pub fn validate_objective(objective: &str) -> Result<String> {
    let objective = objective.trim();
    if objective.is_empty() {
        return Err(anyhow!("objective cannot be empty"));
    }
    let chars = objective.chars().count();
    if chars > MAX_OBJECTIVE_LENGTH {
        return Err(anyhow!(
            "objective too long: {chars} chars (max: {MAX_OBJECTIVE_LENGTH})"
        ));
    }
    if objective
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\t')
    {
        return Err(anyhow!("objective contains control characters"));
    }
    Ok(objective.to_string())
}

/// Validate entities list
#[allow(unused)] // Public API - available for validation
pub fn validate_entities(entities: &[String]) -> Result<()> {
    if entities.len() > MAX_ENTITIES_PER_MEMORY {
        return Err(anyhow!(
            "Too many entities: {} (max: {})",
            entities.len(),
            MAX_ENTITIES_PER_MEMORY
        ));
    }

    for entity in entities {
        validate_entity(entity)?;
    }

    Ok(())
}

/// Validate metadata JSON size
#[allow(unused)] // Public API - available for validation
pub fn validate_metadata(metadata: &serde_json::Value) -> Result<()> {
    let size = metadata.to_string().len();
    if size > MAX_METADATA_SIZE {
        return Err(anyhow!(
            "Metadata too large: {size} bytes (max: {MAX_METADATA_SIZE})"
        ));
    }
    Ok(())
}

/// Validate relationship strength
pub fn validate_relationship_strength(strength: f32) -> Result<()> {
    if !(0.0..=1.0).contains(&strength) {
        return Err(anyhow!(
            "Relationship strength must be between 0.0 and 1.0, got: {strength}"
        ));
    }
    Ok(())
}

/// Validate a scoring weight (0.0 to 1.0 inclusive, must be finite)
pub fn validate_weight(name: &str, value: f32) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(anyhow!("{name} must be between 0.0 and 1.0, got: {value}"));
    }
    Ok(())
}

/// Validate a reminder timestamp is not unreasonably far in the past or future
pub fn validate_reminder_timestamp(at: &chrono::DateTime<chrono::Utc>) -> Result<()> {
    let now = chrono::Utc::now();
    let max_future = now + chrono::Duration::days(365 * 5); // 5 years
    let max_past = now - chrono::Duration::hours(1); // Allow up to 1 hour in the past (clock skew)

    if *at < max_past {
        return Err(anyhow!("Reminder timestamp is in the past: {at}"));
    }

    if *at > max_future {
        return Err(anyhow!(
            "Reminder timestamp is too far in the future (max 5 years): {at}"
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_user_id() {
        assert!(validate_user_id("alice").is_ok());
        assert!(validate_user_id("user-123").is_ok());
        assert!(validate_user_id("test_user").is_ok());
        assert!(validate_user_id("user@example.com").is_ok());
    }

    #[test]
    fn test_invalid_user_id() {
        assert!(validate_user_id("").is_err()); // empty
        assert!(validate_user_id("user/123").is_err()); // invalid char
        assert!(validate_user_id(&"a".repeat(200)).is_err()); // too long
    }

    #[test]
    fn reserved_data_directories_are_not_user_ids() {
        for name in ["instances", "Instances", "replication", "todos", "shared"] {
            assert!(validate_user_id(name).is_err(), "{name} must be refused");
        }
        assert!(validate_user_id("instance").is_ok());
        assert!(validate_user_id("replication-bench").is_ok());
    }

    #[test]
    fn test_path_traversal_prevention() {
        assert!(validate_user_id("user..admin").is_err()); // path traversal
        assert!(validate_user_id("..").is_err()); // pure traversal
        assert!(validate_user_id("a..b..c").is_err()); // multiple traversal
        assert!(validate_user_id(".hidden").is_err()); // leading dot
        assert!(validate_user_id("user.").is_err()); // trailing dot
                                                     // Valid uses of single dots in email-style user_ids
        assert!(validate_user_id("user.name@example.com").is_ok());
        assert!(validate_user_id("first.last").is_ok());
    }

    #[test]
    fn test_valid_content() {
        assert!(validate_content("Hello world", false).is_ok());
        assert!(validate_content("", true).is_ok()); // allowed when allow_empty=true
    }

    #[test]
    fn test_invalid_content() {
        assert!(validate_content("", false).is_err()); // empty not allowed
        assert!(validate_content(&"x".repeat(100_000), false).is_err()); // too long
    }

    /// The cap is a knob, not a constant: an operator who needs a bigger
    /// memory must not have to rebuild the binary.
    #[test]
    fn the_content_cap_is_read_at_call_time() {
        // SAFETY: single-threaded test body; the variable is process-global and
        // restored before the assertion.
        unsafe { std::env::set_var("VELD_MAX_CONTENT_BYTES", "64") };
        let capped = max_content_length();
        let too_long = validate_content(&"x".repeat(65), false);
        unsafe { std::env::remove_var("VELD_MAX_CONTENT_BYTES") };
        assert_eq!(capped, 64);
        assert!(too_long.is_err(), "65 bytes must exceed a 64-byte cap");
    }

    /// Oversize carries its own type, so the HTTP layer can answer 413 rather
    /// than 400: "too large" and "malformed" are different answers.
    #[test]
    fn oversize_content_carries_its_own_error_type() {
        let err = validate_content(&"x".repeat(DEFAULT_MAX_CONTENT_LENGTH + 1), false)
            .expect_err("one byte over the cap must be rejected");
        let too_large = err
            .downcast_ref::<ContentTooLarge>()
            .expect("the error must be a ContentTooLarge");
        assert_eq!(too_large.size, DEFAULT_MAX_CONTENT_LENGTH + 1);
        assert_eq!(too_large.max, DEFAULT_MAX_CONTENT_LENGTH);
    }

    #[test]
    fn repo_is_trimmed_and_bounded() {
        assert_eq!(validate_repo("  acme/one\n").unwrap(), "acme/one");
        assert_eq!(
            validate_repo(&"é".repeat(MAX_REPO_LENGTH))
                .unwrap()
                .chars()
                .count(),
            MAX_REPO_LENGTH
        );
        assert!(validate_repo("").is_err());
        assert!(validate_repo(" \t ").is_err());
        assert!(validate_repo(&"a".repeat(MAX_REPO_LENGTH + 1)).is_err());
        assert!(validate_repo("acme/\u{0}one").is_err());
    }

    #[test]
    fn a_branch_is_trimmed_non_empty_bounded_and_free_of_control_characters() {
        assert_eq!(validate_branch(" release/2.x\n").unwrap(), "release/2.x");
        assert_eq!(
            validate_branch(&"é".repeat(MAX_REPO_LENGTH)).unwrap(),
            "é".repeat(MAX_REPO_LENGTH)
        );
        assert!(validate_branch("").is_err());
        assert!(validate_branch(" \t ").is_err());
        assert!(validate_branch(&"b".repeat(MAX_REPO_LENGTH + 1)).is_err());
        assert!(validate_branch("ma\u{7}in").is_err());
    }

    #[test]
    fn a_write_branch_needs_a_repo() {
        assert_eq!(validate_write_branch(None, None).unwrap(), None);
        assert_eq!(validate_write_branch(Some("acme/one"), None).unwrap(), None);
        assert_eq!(
            validate_write_branch(Some("acme/one"), Some(" main ")).unwrap(),
            Some("main".to_string())
        );
        let err = validate_write_branch(None, Some("main")).unwrap_err();
        assert!(err.to_string().contains("repo"), "{err}");
        assert!(validate_write_branch(Some("acme/one"), Some("  ")).is_err());
    }

    #[test]
    fn a_scope_is_a_valid_repo_and_an_optional_valid_branch() {
        assert_eq!(
            validate_scope(" acme/one ", Some(" release/2.x\n")).unwrap(),
            ("acme/one".to_string(), Some("release/2.x".to_string()))
        );
        assert_eq!(
            validate_scope("acme/one", None).unwrap(),
            ("acme/one".to_string(), None)
        );
        assert!(validate_scope("", Some("main")).is_err());
        assert!(validate_scope("acme/one", Some("  ")).is_err());
        assert!(validate_scope("acme/one", Some("ma\u{7}in")).is_err());
        assert!(validate_scope("acme/one", Some(&"b".repeat(MAX_REPO_LENGTH + 1))).is_err());
    }

    #[test]
    fn an_objective_is_trimmed_free_text_without_control_characters() {
        assert_eq!(
            validate_objective("  Plan: recall lensing\n\tTask: objective dial \n").unwrap(),
            "Plan: recall lensing\n\tTask: objective dial"
        );
        assert!(validate_objective("").is_err());
        assert!(validate_objective(" \n\t ").is_err());
        assert!(validate_objective("task\u{0}title").is_err());
        assert!(validate_objective("task\rtitle").is_err());
        assert!(validate_objective(&"o".repeat(MAX_OBJECTIVE_LENGTH)).is_ok());
        assert!(validate_objective(&"o".repeat(MAX_OBJECTIVE_LENGTH + 1)).is_err());
    }

    #[test]
    fn test_valid_embeddings() {
        let emb_384 = vec![0.5_f32; 384];
        assert!(validate_embeddings(&emb_384).is_ok());

        let emb_768 = vec![0.5_f32; 768];
        assert!(validate_embeddings(&emb_768).is_ok());
    }

    #[test]
    fn test_invalid_embeddings() {
        assert!(validate_embeddings(&[]).is_err()); // empty
        assert!(validate_embeddings(&[f32::NAN, 0.5]).is_err()); // NaN
        assert!(validate_embeddings(&vec![0.5; 999]).is_err()); // unusual dimension
    }

    #[test]
    fn test_importance_threshold() {
        assert!(validate_importance_threshold(0.0).is_ok());
        assert!(validate_importance_threshold(0.5).is_ok());
        assert!(validate_importance_threshold(1.0).is_ok());
        assert!(validate_importance_threshold(-0.1).is_err());
        assert!(validate_importance_threshold(1.5).is_err());
    }

    #[test]
    fn test_max_results() {
        assert!(validate_max_results(1).is_ok());
        assert!(validate_max_results(100).is_ok());
        assert!(validate_max_results(10_000).is_ok());
        assert!(validate_max_results(0).is_err());
        assert!(validate_max_results(20_000).is_err());
    }

    #[test]
    fn test_valid_patterns() {
        // Simple patterns should work
        assert!(validate_and_compile_pattern("hello").is_ok());
        assert!(validate_and_compile_pattern("user.*").is_ok());
        assert!(validate_and_compile_pattern("[a-z]+").is_ok());
        assert!(validate_and_compile_pattern("^start").is_ok());
        assert!(validate_and_compile_pattern("end$").is_ok());
    }

    #[test]
    fn test_regex_edge_cases() {
        // regex crate handles these safely (linear-time, no backtracking)
        assert!(validate_and_compile_pattern("(a+)+").is_ok());
        assert!(validate_and_compile_pattern("(.*)*").is_ok());
        assert!(validate_and_compile_pattern("(.+)+").is_ok());
        // Pattern too long
        assert!(validate_and_compile_pattern(&"a".repeat(300)).is_err());
        // Empty pattern
        assert!(validate_and_compile_pattern("").is_err());
    }

    #[test]
    fn test_valid_entity() {
        assert!(validate_entity("user").is_ok());
        assert!(validate_entity("John Doe").is_ok());
        assert!(validate_entity("entity-123").is_ok());
    }

    #[test]
    fn test_invalid_entity() {
        assert!(validate_entity("").is_err()); // empty
        assert!(validate_entity(&"a".repeat(300)).is_err()); // too long
        assert!(validate_entity("../etc/passwd").is_err()); // path traversal
        assert!(validate_entity("entity\x00null").is_err()); // control char
    }

    #[test]
    fn test_entities_list() {
        let valid: Vec<String> = vec!["a".to_string(), "b".to_string()];
        assert!(validate_entities(&valid).is_ok());

        // Too many entities
        let too_many: Vec<String> = (0..100).map(|i| format!("entity{i}")).collect();
        assert!(validate_entities(&too_many).is_err());
    }

    #[test]
    fn test_memory_id_or_prefix_full_uuid() {
        let result = validate_memory_id_or_prefix("c77bb954-1234-5678-abcd-ef0123456789");
        assert!(result.is_ok());
        assert!(result.unwrap().is_some());
    }

    #[test]
    fn test_memory_id_or_prefix_valid_prefix() {
        let result = validate_memory_id_or_prefix("c77bb954");
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
    }

    #[test]
    fn test_memory_id_or_prefix_long_prefix() {
        let result = validate_memory_id_or_prefix("c77bb9541234abcd");
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
    }

    #[test]
    fn test_memory_id_or_prefix_too_short() {
        assert!(validate_memory_id_or_prefix("c77bb").is_err());
    }

    #[test]
    fn test_memory_id_or_prefix_invalid_chars() {
        assert!(validate_memory_id_or_prefix("c77bb95z").is_err());
    }

    #[test]
    fn test_memory_id_or_prefix_empty() {
        assert!(validate_memory_id_or_prefix("").is_err());
    }

    #[test]
    fn test_relationship_strength() {
        assert!(validate_relationship_strength(0.0).is_ok());
        assert!(validate_relationship_strength(0.5).is_ok());
        assert!(validate_relationship_strength(1.0).is_ok());
        assert!(validate_relationship_strength(-0.1).is_err());
        assert!(validate_relationship_strength(1.1).is_err());
    }

    #[test]
    fn test_validate_weight() {
        assert!(validate_weight("test", 0.0).is_ok());
        assert!(validate_weight("test", 0.5).is_ok());
        assert!(validate_weight("test", 1.0).is_ok());
        assert!(validate_weight("test", -0.1).is_err());
        assert!(validate_weight("test", 1.1).is_err());
        assert!(validate_weight("test", f32::NAN).is_err());
        assert!(validate_weight("test", f32::INFINITY).is_err());
    }

    #[test]
    fn test_validate_reminder_timestamp() {
        let now = chrono::Utc::now();

        // Valid: 1 hour from now
        assert!(validate_reminder_timestamp(&(now + chrono::Duration::hours(1))).is_ok());

        // Valid: 30 minutes ago (within 1 hour tolerance)
        assert!(validate_reminder_timestamp(&(now - chrono::Duration::minutes(30))).is_ok());

        // Invalid: 2 hours ago
        assert!(validate_reminder_timestamp(&(now - chrono::Duration::hours(2))).is_err());

        // Invalid: 10 years from now
        assert!(validate_reminder_timestamp(&(now + chrono::Duration::days(365 * 10))).is_err());
    }
}
