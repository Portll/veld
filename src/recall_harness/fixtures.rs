//! L1 smoke-suite fixtures.
//!
//! Loads a fixed corpus of shodh-flavoured memories and 108 hand-crafted
//! queries against that corpus. The fixture format is JSONL, one record per
//! line, so individual cases are easy to add, diff, and review.
//!
//! Items reference each other by stable string handles (`ssm-NNN` for corpus
//! items). The harness binary maps these handles to assigned `Uuid`s at
//! ingest time, sidestepping the need for deterministic UUID generation.
//!
//! See issue #265 for the suite's design and acceptance criteria.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Canonical relative path to the smoke-suite corpus inside the repo.
pub const SMOKE_CORPUS_PATH: &str = "tests/recall/corpora/shodh-smoke.jsonl";

/// Canonical relative path to the smoke-suite query cases inside the repo.
pub const SMOKE_CASES_PATH: &str = "tests/recall/smoke_cases.jsonl";

/// Identifier used by every smoke-suite case in `fixture_corpus_id`.
pub const SMOKE_CORPUS_ID: &str = "shodh-smoke";

/// Required category counts in the L1 suite.
///
/// Eighteen cases per category, six categories — total 108. Grown from the
/// original 5/category (30 total) to drop the per-case quantum — one rank flip
/// in a single case moves the aggregate by 1/108 ≈ 0.93% instead of 1/30 ≈
/// 3.33%, putting single-case noise well below the 2% regression gate. The
/// constants are asserted by `validate_smoke_suite` so adding or removing cases
/// without rebalancing the categories fails CI. See RH-9.
pub const CASES_PER_CATEGORY: usize = 18;
pub const TOTAL_SMOKE_CASES: usize = CASES_PER_CATEGORY * 6;

/// One memory in the smoke corpus.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CorpusItem {
    /// Stable handle, e.g. `ssm-001`.
    pub id: String,
    /// Memory text. Ingested verbatim.
    pub content: String,
    /// Memory type tag (matches `MemoryType` enum names lowercased).
    pub memory_type: String,
    /// Free-form tags for filtering and BM25 boosts.
    pub tags: Vec<String>,
    /// Authoring timestamp. Used to drive temporal queries.
    pub created_at: chrono::DateTime<chrono::Utc>,
    /// The writer's episode threading, when it sent one. Absent for LoCoMo and the smoke
    /// corpus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode: Option<CorpusEpisode>,
}

/// Where a corpus memory sits in its writer's episode, the way the Claude Code hook threads
/// a session: the episode id, the memory's position in it, and the corpus item it follows.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CorpusEpisode {
    pub id: String,
    pub sequence: u32,
    /// `CorpusItem::id` of the memory this one follows. It must come earlier in the corpus,
    /// as a writer can only name a memory it has already stored.
    #[serde(default)]
    pub follows: Option<String>,
}

/// One graded relevance judgement for a query.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RelevanceJudgement {
    /// Refers to a `CorpusItem::id`.
    pub corpus_item_id: String,
    /// 1 = marginally relevant, 2 = relevant, 3 = highly relevant.
    /// Used directly as the graded relevance for NDCG.
    pub grade: u8,
}

/// One smoke-suite query case.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SmokeCase {
    /// Stable handle, e.g. `smoke-001`.
    pub id: String,
    pub category: SmokeCategory,
    pub query: String,
    /// MUST equal [`SMOKE_CORPUS_ID`] for L1 cases.
    pub fixture_corpus_id: String,
    pub relevant: Vec<RelevanceJudgement>,
    /// Where the question is asked from, passed to recall as `Query::scope`. Only the
    /// `scoped` suite sets it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<CaseScope>,
    /// What the asker is working on, passed to recall as `Query::objective`. No suite sets
    /// it yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
}

/// The repository and branch a case's question is asked from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CaseScope {
    pub repo: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
}

/// The repository and branch a corpus memory's tags place it in: `project:<repo>` and
/// `branch:<name>`, the way the `scoped` suite writes them. The harness records them on
/// the memory at ingest, as a writer that sends `repo` does.
pub fn scope_of_tags(tags: &[String]) -> Option<CaseScope> {
    let repo = tags.iter().find_map(|t| t.strip_prefix("project:"))?;
    Some(CaseScope {
        repo: repo.to_string(),
        branch: tags
            .iter()
            .find_map(|t| t.strip_prefix("branch:"))
            .map(str::to_string),
    })
}

/// Query categories. The first six are the L1 smoke suite's; `SingleHop` and
/// `OpenDomain` additionally appear in the held-out LoCoMo suite (which reuses
/// this harness for an LLM-free recall@k generalization check). Only the smoke
/// six are balance-validated — see [`SmokeCategory::ALL`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SmokeCategory {
    Decision,
    Code,
    Temporal,
    Entity,
    MultiHop,
    Negation,
    SingleHop,
    OpenDomain,
    /// Directional suite: "Who did A <verb> ...?", asking for the object.
    DirObject,
    /// Directional suite: "Who <verbed> B ...?", asking for the subject.
    DirSubject,
    /// Directional suite: the memories are passive ("B was <verbed> by A") and the
    /// questions active.
    DirPassive,
    /// Scoped suite: one fact stated in each of six projects, asked from one of them.
    ScopeProject,
    /// Scoped suite: one fact stated on two branches of one project, asked from one of them.
    ScopeBranch,
    /// Scoped suite: a fact only another project holds, asked from outside it.
    ScopeCross,
}

impl SmokeCategory {
    /// The smoke suite's categories — the set that `validate_smoke_suite`
    /// balance-checks. LoCoMo-only categories are intentionally excluded.
    pub const ALL: [SmokeCategory; 6] = [
        SmokeCategory::Decision,
        SmokeCategory::Code,
        SmokeCategory::Temporal,
        SmokeCategory::Entity,
        SmokeCategory::MultiHop,
        SmokeCategory::Negation,
    ];
}

/// Path to the full LoCoMo recall corpus (dialogue turns) and cases (questions
/// with gold evidence dia-ids), all ten conversations. Generated by
/// `benchmarks/locomo_to_harness.py` from snap-research/locomo; read by
/// `recall-eval --suite locomo`. It contains every gate question.
pub const LOCOMO_CORPUS_PATH: &str = "tests/recall/corpora/locomo.jsonl";
pub const LOCOMO_CASES_PATH: &str = "tests/recall/locomo_cases.jsonl";

/// The full LoCoMo suite without the gate's conversation, and without the cases in
/// [`LOCOMO_HOLDOUT_SPENT_PATH`], written by `scripts/build_locomo_holdout.py`; read by
/// `recall-eval --suite locomo-holdout`. Nothing is tuned against it, so it is the suite whose
/// numbers are reported.
pub const LOCOMO_HOLDOUT_CORPUS_PATH: &str = "tests/recall/corpora/locomo-holdout.jsonl";
pub const LOCOMO_HOLDOUT_CASES_PATH: &str = "tests/recall/locomo-holdout-cases.jsonl";
/// Hold-out case ids whose individual results someone has examined, one per line, `#` comments.
pub const LOCOMO_HOLDOUT_SPENT_PATH: &str = "tests/recall/locomo-holdout-spent.txt";

/// The frozen LoCoMo-100 gate suite: 100 category-balanced real LoCoMo cases against a single
/// conversation's 629-turn corpus. `recall-eval --suite locomo-gate` reads it, and
/// `.github/workflows/recall.yml` gates it against `tests/recall/locomo-gate-baseline.json`.
pub const LOCOMO_GATE_CORPUS_PATH: &str = "tests/recall/corpora/locomo-gate.jsonl";

/// Agent-episode recall suite: memories shaped the way the Claude Code hook writes them
/// (tasks, errors, fixes, decisions threaded into sessions by episode id, sequence number
/// and the memory each follows) among unthreaded project notes, with questions about
/// what fixed, caused or followed what. Read by `recall-eval --suite agent-episodes`.
pub const AGENT_EPISODES_CORPUS_PATH: &str = "tests/recall/corpora/agent-episodes.jsonl";
pub const AGENT_EPISODES_CASES_PATH: &str = "tests/recall/agent-episodes-cases.jsonl";
pub const LOCOMO_GATE_CASES_PATH: &str = "tests/recall/locomo-gate-cases.jsonl";

/// Who did what to whom. Every gold memory has a twin of exactly the same words
/// with the roles swapped, so no lexical signal separates them and a system that
/// ignores direction scores 50% p@1. Generated by
/// `benchmarks/build_directional_suite.py`.
pub const DIRECTIONAL_CORPUS_PATH: &str = "tests/recall/corpora/directional.jsonl";
pub const DIRECTIONAL_CASES_PATH: &str = "tests/recall/directional_cases.jsonl";

/// Which project or branch is asking. A gold memory's twins are the same sentence in other
/// projects, or on the other branch of one project, differing only in its value; project and
/// branch are in the tags and never in the text or the question, so a system that ignores
/// scope scores 1/6 p@1 on `scope_project` and 1/2 on `scope_branch`. `scope_cross` asks for a
/// fact only another project holds. Generated by `benchmarks/build_scoped_suite.py`; read by
/// `recall-eval --suite scoped`.
pub const SCOPED_CORPUS_PATH: &str = "tests/recall/corpora/scoped.jsonl";
pub const SCOPED_CASES_PATH: &str = "tests/recall/scoped_cases.jsonl";

/// Errors surfaced by the fixture loaders.
#[derive(Debug, thiserror::Error)]
pub enum FixtureError {
    #[error("io error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("json parse error in {path} at line {line}: {source}")]
    Parse {
        path: PathBuf,
        line: usize,
        #[source]
        source: serde_json::Error,
    },
}

/// Read a JSONL file, parsing one record per non-empty line.
fn load_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>, FixtureError> {
    let file = File::open(path).map_err(|source| FixtureError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (i, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|source| FixtureError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let record: T = serde_json::from_str(trimmed).map_err(|source| FixtureError::Parse {
            path: path.to_path_buf(),
            line: i + 1,
            source,
        })?;
        out.push(record);
    }
    Ok(out)
}

/// Load the smoke corpus from a JSONL file.
pub fn load_corpus(path: &Path) -> Result<Vec<CorpusItem>, FixtureError> {
    load_jsonl(path)
}

/// Load the smoke query cases from a JSONL file.
pub fn load_smoke_cases(path: &Path) -> Result<Vec<SmokeCase>, FixtureError> {
    load_jsonl(path)
}

/// Resolve a path under the crate root (`CARGO_MANIFEST_DIR`).
///
/// Used by tests and the `recall-eval` binary to locate the canonical
/// fixture files without assuming the caller's working directory.
pub fn manifest_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// Errors surfaced by [`validate_smoke_suite`].
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ValidationError {
    #[error("expected {TOTAL_SMOKE_CASES} cases, found {0}")]
    WrongTotal(usize),
    #[error("category {0:?} has {1} cases, expected {CASES_PER_CATEGORY}")]
    WrongCategoryCount(SmokeCategory, usize),
    #[error("duplicate case id: {0}")]
    DuplicateCaseId(String),
    #[error("duplicate corpus item id: {0}")]
    DuplicateCorpusId(String),
    #[error("case {case} references unknown corpus item: {corpus_item}")]
    UnknownCorpusReference { case: String, corpus_item: String },
    #[error("case {0} has no relevant items")]
    EmptyRelevant(String),
    #[error("case {case}: relevance grade {grade} is out of range (expected 1..=3)")]
    BadGrade { case: String, grade: u8 },
    #[error("case {0}: fixture_corpus_id must equal `{SMOKE_CORPUS_ID}`")]
    WrongCorpusId(String),
    #[error("case {case}: duplicate corpus item in relevant list: {corpus_item}")]
    DuplicateRelevant { case: String, corpus_item: String },
}

/// Structural integrity check for the L1 smoke suite.
///
/// Runs at unit-test time so any malformed addition to the fixture files
/// fails CI before it can mask a recall regression.
/// Suite-agnostic structural validation: unique corpus/case IDs, every case has
/// at least one in-range graded relevance judgement, and every cited
/// `corpus_item_id` exists in the corpus. Applies to ANY suite (smoke, LoCoMo, …).
pub fn validate_structure(
    corpus: &[CorpusItem],
    cases: &[SmokeCase],
) -> Result<(), ValidationError> {
    use std::collections::HashSet;

    let mut corpus_ids = HashSet::with_capacity(corpus.len());
    for item in corpus {
        if !corpus_ids.insert(item.id.clone()) {
            return Err(ValidationError::DuplicateCorpusId(item.id.clone()));
        }
    }

    let mut case_ids = HashSet::with_capacity(cases.len());
    for case in cases {
        if !case_ids.insert(case.id.clone()) {
            return Err(ValidationError::DuplicateCaseId(case.id.clone()));
        }
        if case.relevant.is_empty() {
            return Err(ValidationError::EmptyRelevant(case.id.clone()));
        }
        let mut seen_in_case = HashSet::with_capacity(case.relevant.len());
        for rel in &case.relevant {
            if !(1..=3).contains(&rel.grade) {
                return Err(ValidationError::BadGrade {
                    case: case.id.clone(),
                    grade: rel.grade,
                });
            }
            if !corpus_ids.contains(&rel.corpus_item_id) {
                return Err(ValidationError::UnknownCorpusReference {
                    case: case.id.clone(),
                    corpus_item: rel.corpus_item_id.clone(),
                });
            }
            if !seen_in_case.insert(rel.corpus_item_id.clone()) {
                return Err(ValidationError::DuplicateRelevant {
                    case: case.id.clone(),
                    corpus_item: rel.corpus_item_id.clone(),
                });
            }
        }
    }

    Ok(())
}

/// Smoke-suite validation: structural checks plus the smoke-specific fixed total
/// (108), even category balance, and `fixture_corpus_id == shodh-smoke`. Only
/// the smoke suite is balance-gated; other suites use [`validate_structure`].
pub fn validate_smoke_suite(
    corpus: &[CorpusItem],
    cases: &[SmokeCase],
) -> Result<(), ValidationError> {
    use std::collections::HashMap;

    validate_structure(corpus, cases)?;

    if cases.len() != TOTAL_SMOKE_CASES {
        return Err(ValidationError::WrongTotal(cases.len()));
    }

    let mut by_cat: HashMap<SmokeCategory, usize> = HashMap::new();
    for case in cases {
        *by_cat.entry(case.category).or_insert(0) += 1;
    }
    for cat in SmokeCategory::ALL {
        let count = by_cat.get(&cat).copied().unwrap_or(0);
        if count != CASES_PER_CATEGORY {
            return Err(ValidationError::WrongCategoryCount(cat, count));
        }
    }

    for case in cases {
        if case.fixture_corpus_id != SMOKE_CORPUS_ID {
            return Err(ValidationError::WrongCorpusId(case.id.clone()));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus_path() -> PathBuf {
        manifest_path(SMOKE_CORPUS_PATH)
    }

    fn cases_path() -> PathBuf {
        manifest_path(SMOKE_CASES_PATH)
    }

    #[test]
    fn corpus_loads() {
        let corpus = load_corpus(&corpus_path()).expect("corpus must load");
        assert!(!corpus.is_empty(), "corpus must contain items");
    }

    #[test]
    fn smoke_cases_load() {
        let cases = load_smoke_cases(&cases_path()).expect("cases must load");
        assert_eq!(cases.len(), TOTAL_SMOKE_CASES);
    }

    /// The directional suite measures direction only if every gold has a twin made of
    /// the same words with the roles swapped. Otherwise a lexical cue could answer the
    /// question. This pins that property on the checked-in files.
    #[test]
    fn directional_fixtures_give_every_gold_a_same_words_twin() {
        use std::collections::HashMap;
        let corpus =
            load_corpus(&manifest_path(DIRECTIONAL_CORPUS_PATH)).expect("directional corpus loads");
        let cases = load_smoke_cases(&manifest_path(DIRECTIONAL_CASES_PATH))
            .expect("directional cases load");
        validate_structure(&corpus, &cases).expect("directional suite is structurally valid");
        assert_eq!(cases.len(), 240);
        let bag = |text: &str| {
            let mut words: Vec<String> = text
                .trim_end_matches('.')
                .split_whitespace()
                .map(str::to_lowercase)
                .collect();
            words.sort();
            words
        };
        let by_id: HashMap<&str, &CorpusItem> = corpus.iter().map(|c| (c.id.as_str(), c)).collect();
        for case in &cases {
            assert!(
                matches!(
                    case.category,
                    SmokeCategory::DirObject
                        | SmokeCategory::DirSubject
                        | SmokeCategory::DirPassive
                ),
                "case {} has category {:?}",
                case.id,
                case.category
            );
            assert_eq!(
                case.relevant.len(),
                1,
                "case {} must have one gold",
                case.id
            );
            let gold = by_id[case.relevant[0].corpus_item_id.as_str()];
            let twins: Vec<&&CorpusItem> = by_id
                .values()
                .filter(|c| c.id != gold.id && bag(&c.content) == bag(&gold.content))
                .collect();
            assert_eq!(
                twins.len(),
                1,
                "gold {} of case {} must have exactly one same-words twin",
                gold.id,
                case.id
            );
            assert_ne!(
                twins[0].content, gold.content,
                "twin must differ in word order"
            );
        }
    }

    /// The scoped suite measures scope only if nothing else separates a gold from its twins:
    /// a twin is the same sentence but for its value, carries another project or branch tag,
    /// and no memory or question in a twin family names a project.
    #[test]
    fn scoped_fixtures_give_every_gold_twins_that_differ_only_in_value_and_scope() {
        const PROJECTS: [&str; 6] = [
            "ledgerline",
            "tidepool",
            "orchard",
            "beacon",
            "quillpad",
            "harbour",
        ];
        let corpus = load_corpus(&manifest_path(SCOPED_CORPUS_PATH)).expect("scoped corpus loads");
        let cases = load_smoke_cases(&manifest_path(SCOPED_CASES_PATH)).expect("scoped cases load");
        validate_structure(&corpus, &cases).expect("scoped suite is structurally valid");
        assert_eq!(cases.len(), 204);
        let family = |id: &str| id.rsplit_once('-').map(|(stem, _)| stem.to_string());
        let scope_tags = |item: &CorpusItem| -> Vec<String> {
            item.tags
                .iter()
                .filter(|t| t.starts_with("project:") || t.starts_with("branch:"))
                .cloned()
                .collect()
        };
        let names_a_project = |text: &str| {
            let lowered = text.to_lowercase();
            PROJECTS.iter().any(|p| lowered.contains(p))
        };
        let mut by_category = std::collections::HashMap::new();
        for case in &cases {
            *by_category.entry(case.category).or_insert(0usize) += 1;
            assert_eq!(case.fixture_corpus_id, "scoped", "case {}", case.id);
            assert_eq!(
                case.relevant.len(),
                1,
                "case {} must have one gold",
                case.id
            );
            assert!(
                !names_a_project(&case.query),
                "case {} names a project in its question",
                case.id
            );
            let gold = corpus
                .iter()
                .find(|c| c.id == case.relevant[0].corpus_item_id)
                .expect("validated above");
            assert!(
                !names_a_project(&gold.content),
                "gold {} names a project",
                gold.id
            );
            let expected = match case.category {
                SmokeCategory::ScopeProject => PROJECTS.len() - 1,
                SmokeCategory::ScopeBranch => 1,
                SmokeCategory::ScopeCross => 0,
                other => panic!("case {} has category {other:?}", case.id),
            };
            // A cross fact stands alone; its id's stem is shared by every other cross fact.
            let twins: Vec<&CorpusItem> = if case.category == SmokeCategory::ScopeCross {
                Vec::new()
            } else {
                corpus
                    .iter()
                    .filter(|c| c.id != gold.id && family(&c.id) == family(&gold.id))
                    .collect()
            };
            assert_eq!(twins.len(), expected, "twins of gold {}", gold.id);
            for twin in twins {
                assert_ne!(
                    twin.content, gold.content,
                    "twin {} equals its gold",
                    twin.id
                );
                assert_eq!(
                    twin.memory_type, gold.memory_type,
                    "twin {} is not the gold's kind of memory",
                    twin.id
                );
                assert_ne!(
                    scope_tags(twin),
                    scope_tags(gold),
                    "twin {} shares its gold's project and branch",
                    twin.id
                );
            }
        }
        assert_eq!(by_category[&SmokeCategory::ScopeProject], 156);
        assert_eq!(by_category[&SmokeCategory::ScopeBranch], 24);
        assert_eq!(by_category[&SmokeCategory::ScopeCross], 24);
    }

    #[test]
    fn locomo_fixtures_load_and_every_evidence_resolves() {
        use std::collections::HashSet;
        let corpus = load_corpus(&manifest_path(LOCOMO_CORPUS_PATH)).expect("locomo corpus loads");
        let cases = load_smoke_cases(&manifest_path(LOCOMO_CASES_PATH)).expect("locomo cases load");
        // The held-out set is large: ~5.9k dialogue turns, ~1.5k questions.
        assert!(corpus.len() > 5000, "corpus too small: {}", corpus.len());
        assert!(cases.len() > 1400, "cases too few: {}", cases.len());
        // Full structural validation (unique ids, resolvable + non-duplicate
        // evidence, grade range) — the exact check the runner applies to the
        // suite, so a bad fixture fails here instead of in a CI run.
        validate_structure(&corpus, &cases).expect("locomo fixtures must validate structurally");
        for case in &cases {
            assert_eq!(case.fixture_corpus_id, "locomo", "case {}", case.id);
        }
    }

    /// The agent-episode suite validates like any suite, and every threaded item names an
    /// earlier item of its own episode as the one it follows, at the next sequence number:
    /// the harness resolves `follows` through the ids it has already ingested.
    #[test]
    fn agent_episode_fixtures_load_and_thread_in_order() {
        use std::collections::HashMap;
        let corpus = load_corpus(&manifest_path(AGENT_EPISODES_CORPUS_PATH))
            .expect("agent-episodes corpus loads");
        let cases = load_smoke_cases(&manifest_path(AGENT_EPISODES_CASES_PATH))
            .expect("agent-episodes cases load");
        validate_structure(&corpus, &cases)
            .expect("agent-episodes fixtures must validate structurally");
        for case in &cases {
            assert_eq!(case.fixture_corpus_id, "agent-episodes", "case {}", case.id);
        }

        let mut placed: HashMap<&str, (&str, u32)> = HashMap::new();
        let mut last_sequence: HashMap<&str, u32> = HashMap::new();
        for item in &corpus {
            if let Some(episode) = &item.episode {
                let next = last_sequence.get(episode.id.as_str()).copied().unwrap_or(0) + 1;
                assert_eq!(episode.sequence, next, "{}: sequence", item.id);
                if let Some(follows) = &episode.follows {
                    let (follows_episode, follows_sequence) = placed
                        .get(follows.as_str())
                        .copied()
                        .unwrap_or_else(|| panic!("{}: follows a later or unknown item", item.id));
                    assert_eq!(follows_episode, episode.id, "{}: crosses episodes", item.id);
                    assert_eq!(follows_sequence + 1, episode.sequence, "{}", item.id);
                }
                last_sequence.insert(&episode.id, episode.sequence);
                placed.insert(&item.id, (&episode.id, episode.sequence));
            }
        }
        assert!(
            placed.len() > 100,
            "threaded items: {} of {}",
            placed.len(),
            corpus.len()
        );
    }

    /// The hold-out files are exactly the full suite with the gate's conversations removed,
    /// in source order, so a stale or hand-edited hold-out cannot pass for a held-out measurement.
    #[test]
    fn locomo_holdout_is_the_full_suite_without_the_gate_conversations_or_spent_cases() {
        use std::collections::HashSet;
        let spent_text = std::fs::read_to_string(manifest_path(LOCOMO_HOLDOUT_SPENT_PATH))
            .expect("spent list loads");
        let spent: HashSet<&str> = spent_text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        let conversation =
            |id: &str, sep: char| id.split(sep).next().unwrap_or_default().to_string();
        let gate =
            load_smoke_cases(&manifest_path(LOCOMO_GATE_CASES_PATH)).expect("gate cases load");
        let gate_conversations: HashSet<String> = gate
            .iter()
            .map(|case| conversation(&case.id, '_'))
            .collect();

        let corpus = load_corpus(&manifest_path(LOCOMO_CORPUS_PATH)).expect("locomo corpus loads");
        let cases = load_smoke_cases(&manifest_path(LOCOMO_CASES_PATH)).expect("locomo cases load");
        let holdout_corpus =
            load_corpus(&manifest_path(LOCOMO_HOLDOUT_CORPUS_PATH)).expect("holdout corpus loads");
        let holdout_cases = load_smoke_cases(&manifest_path(LOCOMO_HOLDOUT_CASES_PATH))
            .expect("holdout cases load");

        let expected_turns: Vec<&str> = corpus
            .iter()
            .map(|item| item.id.as_str())
            .filter(|id| !gate_conversations.contains(&conversation(id, ':')))
            .collect();
        let expected_cases: Vec<&str> = cases
            .iter()
            .map(|case| case.id.as_str())
            .filter(|id| !gate_conversations.contains(&conversation(id, '_')))
            .filter(|id| !spent.contains(id))
            .collect();
        let turns: Vec<&str> = holdout_corpus.iter().map(|item| item.id.as_str()).collect();
        let held: Vec<&str> = holdout_cases.iter().map(|case| case.id.as_str()).collect();
        assert_eq!(
            turns, expected_turns,
            "rerun scripts/build_locomo_holdout.py"
        );
        assert_eq!(
            held, expected_cases,
            "rerun scripts/build_locomo_holdout.py"
        );
        assert!(!held.is_empty() && held.len() < cases.len());
        validate_structure(&holdout_corpus, &holdout_cases)
            .expect("holdout fixtures must validate structurally");
    }

    #[test]
    fn smoke_suite_passes_structural_validation() {
        let corpus = load_corpus(&corpus_path()).expect("corpus must load");
        let cases = load_smoke_cases(&cases_path()).expect("cases must load");
        validate_smoke_suite(&corpus, &cases).expect("smoke suite must validate");
    }

    #[test]
    fn smoke_suite_covers_all_six_categories_evenly() {
        use std::collections::HashMap;
        let cases = load_smoke_cases(&cases_path()).expect("cases must load");
        let mut by_cat: HashMap<SmokeCategory, usize> = HashMap::new();
        for case in &cases {
            *by_cat.entry(case.category).or_insert(0) += 1;
        }
        for cat in SmokeCategory::ALL {
            assert_eq!(
                by_cat.get(&cat).copied().unwrap_or(0),
                CASES_PER_CATEGORY,
                "category {cat:?} should have exactly {CASES_PER_CATEGORY} cases"
            );
        }
    }

    // ---- Validation logic unit tests (using synthetic data) -----------------

    fn now() -> chrono::DateTime<chrono::Utc> {
        chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
            .expect("static timestamp is valid")
            .with_timezone(&chrono::Utc)
    }

    fn make_corpus_item(id: &str) -> CorpusItem {
        CorpusItem {
            id: id.to_string(),
            content: format!("content for {id}"),
            memory_type: "decision".to_string(),
            tags: vec![],
            created_at: now(),
            episode: None,
        }
    }

    fn make_case(id: &str, category: SmokeCategory, refs: &[(&str, u8)]) -> SmokeCase {
        SmokeCase {
            id: id.to_string(),
            category,
            query: format!("query for {id}"),
            fixture_corpus_id: SMOKE_CORPUS_ID.to_string(),
            relevant: refs
                .iter()
                .map(|(cid, grade)| RelevanceJudgement {
                    corpus_item_id: cid.to_string(),
                    grade: *grade,
                })
                .collect(),
            scope: None,
            objective: None,
        }
    }

    /// Build a fully-valid `TOTAL_SMOKE_CASES`-case suite with single-item
    /// ground truth so we can mutate one piece at a time in negative tests.
    fn valid_synthetic_suite() -> (Vec<CorpusItem>, Vec<SmokeCase>) {
        let corpus: Vec<CorpusItem> = (1..=TOTAL_SMOKE_CASES)
            .map(|i| make_corpus_item(&format!("c{i:03}")))
            .collect();
        let mut cases = Vec::with_capacity(TOTAL_SMOKE_CASES);
        let mut idx = 1usize;
        for cat in SmokeCategory::ALL {
            for _ in 0..CASES_PER_CATEGORY {
                cases.push(make_case(
                    &format!("smoke-{idx:03}"),
                    cat,
                    &[(&format!("c{idx:03}"), 3)],
                ));
                idx += 1;
            }
        }
        (corpus, cases)
    }

    #[test]
    fn validation_accepts_well_formed_synthetic_suite() {
        let (corpus, cases) = valid_synthetic_suite();
        validate_smoke_suite(&corpus, &cases).expect("synthetic suite must validate");
    }

    #[test]
    fn validation_rejects_wrong_total() {
        let (corpus, mut cases) = valid_synthetic_suite();
        cases.pop();
        assert_eq!(
            validate_smoke_suite(&corpus, &cases).unwrap_err(),
            ValidationError::WrongTotal(TOTAL_SMOKE_CASES - 1)
        );
    }

    #[test]
    fn validation_rejects_uneven_categories() {
        let (corpus, mut cases) = valid_synthetic_suite();
        // Re-categorise the first case to a different category, breaking the balance.
        cases[0].category = SmokeCategory::Negation;
        let err = validate_smoke_suite(&corpus, &cases).unwrap_err();
        assert!(matches!(err, ValidationError::WrongCategoryCount(_, _)));
    }

    #[test]
    fn validation_rejects_duplicate_case_id() {
        let (corpus, mut cases) = valid_synthetic_suite();
        cases[1].id = cases[0].id.clone();
        assert_eq!(
            validate_smoke_suite(&corpus, &cases).unwrap_err(),
            ValidationError::DuplicateCaseId(cases[0].id.clone())
        );
    }

    #[test]
    fn validation_rejects_duplicate_corpus_id() {
        let (mut corpus, cases) = valid_synthetic_suite();
        corpus[1].id = corpus[0].id.clone();
        assert_eq!(
            validate_smoke_suite(&corpus, &cases).unwrap_err(),
            ValidationError::DuplicateCorpusId(corpus[0].id.clone())
        );
    }

    #[test]
    fn validation_rejects_dangling_corpus_reference() {
        let (corpus, mut cases) = valid_synthetic_suite();
        cases[0].relevant[0].corpus_item_id = "does-not-exist".to_string();
        let err = validate_smoke_suite(&corpus, &cases).unwrap_err();
        assert!(matches!(
            err,
            ValidationError::UnknownCorpusReference { .. }
        ));
    }

    #[test]
    fn validation_rejects_empty_relevant_list() {
        let (corpus, mut cases) = valid_synthetic_suite();
        cases[0].relevant.clear();
        assert_eq!(
            validate_smoke_suite(&corpus, &cases).unwrap_err(),
            ValidationError::EmptyRelevant(cases[0].id.clone())
        );
    }

    #[test]
    fn validation_rejects_out_of_range_grade() {
        let (corpus, mut cases) = valid_synthetic_suite();
        cases[0].relevant[0].grade = 0;
        let err = validate_smoke_suite(&corpus, &cases).unwrap_err();
        assert!(matches!(err, ValidationError::BadGrade { grade: 0, .. }));

        let (corpus, mut cases) = valid_synthetic_suite();
        cases[0].relevant[0].grade = 4;
        let err = validate_smoke_suite(&corpus, &cases).unwrap_err();
        assert!(matches!(err, ValidationError::BadGrade { grade: 4, .. }));
    }

    #[test]
    fn validation_rejects_wrong_corpus_id() {
        let (corpus, mut cases) = valid_synthetic_suite();
        cases[0].fixture_corpus_id = "other-corpus".to_string();
        assert_eq!(
            validate_smoke_suite(&corpus, &cases).unwrap_err(),
            ValidationError::WrongCorpusId(cases[0].id.clone())
        );
    }

    #[test]
    fn validation_rejects_duplicate_relevant_within_case() {
        let (corpus, mut cases) = valid_synthetic_suite();
        let dup = cases[0].relevant[0].clone();
        cases[0].relevant.push(dup);
        let err = validate_smoke_suite(&corpus, &cases).unwrap_err();
        assert!(matches!(err, ValidationError::DuplicateRelevant { .. }));
    }
}
