//! Veld memory substrate with product semantics (consolidation, importance, decay).
//! Memory substrate for Veld context management
//!
//! A medium-complexity substrate that provides:
//! - Hierarchical memory storage (working → session → long-term)
//! - Smart compression based on age and importance
//! - Multi-modal retrieval (similarity, temporal, causal)
//! - Automatic memory consolidation

pub mod ablation;
pub mod acl;
pub mod alignment_onboarding;
pub mod bm25_projection;
pub mod compression;
pub mod context;
pub mod context_blocks;
pub mod dials;
pub mod duplicates;
pub mod embed_queue;
pub mod embedding_backlog;
pub mod embedding_cache;
pub mod facets;
pub mod facts;
pub mod feedback;
pub mod files;
pub mod fusion_features;
pub mod gap_topology;
pub mod gold_funnel;
pub mod graph_mirror;
pub mod graph_retrieval;
pub mod hybrid_search;
pub mod index_text;
pub mod injection;
pub mod introspection;
pub mod learning_history;
pub mod lineage;
pub mod llm;
pub mod llm_refiner;
pub mod mapper;
pub mod merge;
pub mod orphan_repair;
pub mod pacing;
pub mod pattern_detection;
pub mod persistence;
pub mod prefetch_tick;
pub mod prospective;
pub mod query_parser;
mod recall;
pub mod recall_events;
pub mod relation_extraction;
pub mod replay;
pub mod retrieval;
mod save_gate;
mod save_throttle;
pub mod segmentation;
pub mod session_detect;
pub mod sessions;
pub mod sleep_time;
pub mod slow_store;
pub mod space_index;
pub mod space_legs;
pub mod space_migration;
pub mod storage;
pub mod tag_sources;
pub mod temporal_facts;
pub mod todo_formatter;
pub mod todos;
pub mod turn_successors;
pub mod types;
pub mod visualization;
pub mod voronoi;
pub mod wavelet_sessions;
pub mod write_gate;

use anyhow::{Context, Result};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::debug;
use uuid::Uuid;

use crate::metrics::{EMBEDDING_CACHE_CONTENT, EMBEDDING_CACHE_CONTENT_SIZE};
use crate::similarity::bars::WritePath;
use embed_queue::EmbedPurpose;

use crate::constants::{
    DEFAULT_COMPRESSION_AGE_DAYS, DEFAULT_IMPORTANCE_THRESHOLD, DEFAULT_MAX_HEAP_PER_USER_MB,
    DEFAULT_SESSION_MEMORY_SIZE_MB, DEFAULT_WORKING_MEMORY_SIZE, EDGE_SEMANTIC_WEIGHT_FLOOR,
    POTENTIATION_ACCESS_THRESHOLD, POTENTIATION_MAINTENANCE_BOOST, TIER_PROMOTION_SESSION_AGE_SECS,
    TIER_PROMOTION_SESSION_IMPORTANCE, TIER_PROMOTION_WORKING_AGE_SECS,
    TIER_PROMOTION_WORKING_IMPORTANCE,
};

#[cfg(feature = "rocksdb")]
use crate::memory::storage::MemoryStorage;
pub use crate::memory::types::*;

/// The embedder id the corpus marker names, when it is an HTTP endpoint (`http(s)://…#model`).
/// `None` for a local model id, an `unverified:` provenance, or no marker.
fn marker_names_http(storage_path: &std::path::Path) -> Option<String> {
    let id = std::fs::read_to_string(storage_path.join(".veld_embedder")).ok()?;
    let id = id.trim();
    (id.starts_with("http://") || id.starts_with("https://")).then(|| id.to_string())
}

/// Query-time scoring clock. `VELD_EVAL_NOW` or the upstream spelling `SHODH_EVAL_NOW`
/// (RFC3339; `VELD_` wins) freezes it for the recall harness: repeat passes minutes apart
/// otherwise see different recency and edge-decay components, enough to flip near-tie ranks.
/// Read on every call rather than cached, because tests and the harness set it after load.
/// Unset or unparseable, it is the live clock, so production is unchanged.
pub(crate) fn scoring_now() -> chrono::DateTime<chrono::Utc> {
    let pinned = |name: &str| {
        std::env::var(name).ok().and_then(|raw| {
            chrono::DateTime::parse_from_rfc3339(raw.trim())
                .ok()
                .map(|dt| dt.with_timezone(&chrono::Utc))
        })
    };
    pinned("VELD_EVAL_NOW")
        .or_else(|| pinned("SHODH_EVAL_NOW"))
        .unwrap_or_else(chrono::Utc::now)
}

/// Width of the TCM drift space every `WhenFacet.context_drift` snapshot lives in.
pub(crate) const TCM_DIMS: usize = 16;

/// An embedding folded into the TCM drift space by summing coordinates into `TCM_DIMS`
/// buckets, L2-normalised. Writes drift with it and recall cues with it, so the two compare.
pub(crate) fn tcm_projection(emb: &[f32]) -> Vec<f32> {
    let mut proj = vec![0.0f32; TCM_DIMS];
    for (i, &v) in emb.iter().enumerate() {
        proj[i % TCM_DIMS] += v;
    }
    let norm = proj.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in proj.iter_mut() {
            *x /= norm;
        }
    }
    proj
}

/// `VELD_RECALL_READONLY=1` — recall performs NO usage writes: no access-count persistence,
/// no co-retrieval edge reinforcement, no interference accumulation, no retrieval-counter
/// bump. Set by the eval harness (`recall_harness::runner` pins it at startup): eval repeats
/// measure variance, not learning curves, and a first-repeat usage write shifts later repeats'
/// rankings. Production default (unset): writes on, unchanged.
///
/// Ported from shodh-memory 4ec3b6e / 622a439. The harness imported at 369e21c pins the
/// upstream spelling `SHODH_RECALL_READONLY`, and until this function existed nothing here read
/// EITHER name, so every "read-only" eval query was mutating the store it measured. Both names
/// are honoured; `VELD_` wins when both are set.
///
/// This is the single source of truth for the gate: every recall-path mutation site checks
/// this function rather than re-deriving the env read. Known residual: `traverse_bidirectional`
/// in `graph_memory.rs` strengthens the edges it walks and is reached from the multi-hop leg
/// of `recall`; gating it needs a parameter on that function and that file is under another
/// session's edit at the time of writing.
///
/// The sites read it through `MemorySystem::recall_readonly` and `GraphMemory::recall_readonly`,
/// which also hold recall read-only while the instance follows a leader.
pub(crate) fn recall_readonly() -> bool {
    if RECALL_WRITES_FORCED.with(|f| f.get()) {
        return false;
    }
    let flag = |name: &str| std::env::var(name).ok().map(|v| v == "1");
    flag("VELD_RECALL_READONLY")
        .or_else(|| flag("SHODH_RECALL_READONLY"))
        .unwrap_or(false)
}

thread_local! {
    static RECALL_WRITES_FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with recall's usage writes enabled on this thread regardless of the
/// `*_RECALL_READONLY` env gate. For a harness that must teach the store in one
/// phase and measure without teaching in the next, where flipping the process-wide
/// env would also flip every other harness sharing the process.
pub fn with_recall_writes<T>(f: impl FnOnce() -> T) -> T {
    let previous = RECALL_WRITES_FORCED.with(|flag| flag.replace(true));
    let out = f();
    RECALL_WRITES_FORCED.with(|flag| flag.set(previous));
    out
}

// ---------------------------------------------------------------------------
// Shared Zenoh session for the ZenohEmbedder cache
// ---------------------------------------------------------------------------
// The transport layer stores its session here after startup so the embedder
// cache can reuse it instead of opening a duplicate connection.
#[cfg(feature = "zenoh")]
static SHARED_ZENOH_SESSION: std::sync::OnceLock<zenoh::Session> = std::sync::OnceLock::new();

/// Store the transport's Zenoh session so the embedder cache can reuse it.
///
/// Called once from server startup after the Zenoh transport is initialised.
/// Subsequent calls are no-ops (the first session wins).
#[cfg(feature = "zenoh")]
pub fn set_shared_zenoh_session(session: zenoh::Session) {
    let _ = SHARED_ZENOH_SESSION.set(session);
}
// pub use crate::memory::vector_storage::{VectorIndexedMemoryStorage, StorageStats};  // Disabled
use crate::embeddings::Embedder;
pub use crate::memory::bm25_projection::{
    Bm25DocumentSlot, Bm25DocumentSource, Bm25Projection, Bm25ProjectionError,
};
use crate::memory::compression::CompressionPipeline;
pub use crate::memory::compression::{
    CausalFactLink, ConsolidationResult, FactCluster, FactType, PurgeReason, SemanticConsolidator,
    SemanticFact,
};
pub use crate::memory::context_blocks::{ContextBlock, ContextBlockStore};
pub use crate::memory::dials::{CognitiveDials, ReconsolidationStats};
pub use crate::memory::facts::{FactQueryResponse, FactStats, SemanticFactStore};
pub use crate::memory::feedback::{
    apply_context_pattern_signals, calculate_entity_flow, calculate_entity_overlap,
    detect_negative_keywords, extract_entities_simple, process_implicit_feedback,
    process_implicit_feedback_with_semantics, signal_from_entity_flow, ContextFingerprint,
    FeedbackMomentum, FeedbackStore, FeedbackStoreStats, PendingFeedback, PreviousContext,
    RetrievalTrace, RetrievalTraceStore, SignalRecord, SignalTrigger, SurfacedMemoryInfo, Trend,
};
pub use crate::memory::files::{FileMemoryStats, FileMemoryStore, IndexingResult};
pub use crate::memory::graph_retrieval::{
    calculate_density_weights, spreading_activation_retrieve, ActivatedMemory,
};
pub use crate::memory::hybrid_search::{
    BM25Index, CrossEncoderReranker, HybridSearchConfig, HybridSearchEngine, HybridSearchResult,
    LearnedWeights, RRFusion, SignalScores,
};
pub use crate::memory::introspection::{
    AssociationChange, ConsolidationEvent, ConsolidationEventBuffer, ConsolidationInterference,
    ConsolidationReport, ConsolidationStats, EdgeFormationReason, FactChange, InterferenceType,
    MemoryChange, PruningReason, ReplayEvent, ReportPeriod, StrengtheningReason,
};
pub use crate::memory::learning_history::{
    LearningEventType, LearningHistoryStore, LearningStats, LearningVelocity, StoredLearningEvent,
};
pub use crate::memory::lineage::{
    CausalRelation, InferenceConfig, LineageBranch, LineageEdge, LineageGraph, LineageSource,
    LineageStats, LineageTrace, PostMortem, TraceDirection,
};
pub use crate::memory::prospective::ProspectiveStore;
pub use crate::memory::replay::{
    InterferenceCheckResult, InterferenceDetector, InterferenceRecord, ReplayCandidate,
    ReplayCycleResult, ReplayManager,
};
use crate::memory::retrieval::RetrievalEngine;
pub use crate::memory::retrieval::{
    AnticipatoryPrefetch, IndexHealth, MemoryGraphStats, PrefetchContext, PrefetchReason,
    PrefetchResult, ReinforcementStats, RetrievalFeedback, RetrievalOutcome, TrackedRetrieval,
};
pub use crate::memory::retrieval::{CutoverReport, StagedPrimary, StagedStep, SWAP_CANCELLED};

const PREPARE_BATCH: usize = 32;

/// What [`MemorySystem::prepare_primary_swap`] did with a tenant's memories.
#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct PrepareReport {
    pub total: usize,
    pub walked: usize,
    pub kept: usize,
    pub skipped: usize,
    pub failed: usize,
}
pub use crate::memory::segmentation::{
    AtomicMemory, ConversationMemory, ConversationTurn, DeduplicationEngine, DeduplicationResult,
    InputSource, SegmentationEngine, SpeakerEntity,
};
pub use crate::memory::sessions::{
    Session, SessionEvent, SessionId, SessionStats, SessionStatus, SessionStore, SessionStoreStats,
    SessionSummary, SessionTimeContext, TimeOfDay,
};
pub use crate::memory::temporal_facts::{
    ContradictionType, EventType, ResolvedTime, TemporalFact, TemporalFactStore,
};
pub use crate::memory::todos::{ProjectStats, TodoStore, UserTodoStats};
pub use crate::memory::visualization::{GraphStats, MemoryLogger};

/// Directory name used for the on-disk BM25 (tantivy) inverted index.
///
/// Held under `{storage_path}/bm25_projection_index` so it stays
/// identical to the path
/// [`crate::handlers::state::MultiUserMemoryManager::get_user_bm25_index`]
/// opens for the per-tenant `Bm25Projection`. The retrieval-side
/// [`hybrid_search::HybridSearchEngine`] and the journaled writer's
/// projection therefore index *the same tantivy directory*, which
/// closes the W5 "reads diverge until next backfill" window.
///
/// The legacy `{storage_path}/bm25_index` directory is no longer created
/// by any code path. Pre-existing tenants whose data still lives there
/// will see a one-time rebuild driven by the projection's replay on
/// first `JournaledWriter` open — the intent log is the source of
/// truth, so the old directory can be deleted by operators at any time.
pub const BM25_INDEX_DIR: &str = "bm25_projection_index";

/// Configuration for the memory system
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    /// Base directory for memory storage
    pub storage_path: PathBuf,

    /// Optional shared collective store directory used for multi-tenant bootstrapping.
    pub collective_store_dir: Option<PathBuf>,

    /// Maximum size of working memory (in entries)
    pub working_memory_size: usize,

    /// Maximum size of session memory (in MB)
    pub session_memory_size_mb: usize,

    /// Maximum heap memory per user (in MB) - prevents OOM from single user
    pub max_heap_per_user_mb: usize,

    /// Enable auto-compression of old memories
    pub auto_compress: bool,

    /// Compression threshold (days)
    pub compression_age_days: u32,

    /// Importance threshold for long-term storage
    pub importance_threshold: f32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            storage_path: PathBuf::from("./memory_store"),
            collective_store_dir: None,
            working_memory_size: DEFAULT_WORKING_MEMORY_SIZE,
            session_memory_size_mb: DEFAULT_SESSION_MEMORY_SIZE_MB,
            max_heap_per_user_mb: DEFAULT_MAX_HEAP_PER_USER_MB,
            auto_compress: true,
            compression_age_days: DEFAULT_COMPRESSION_AGE_DAYS,
            importance_threshold: DEFAULT_IMPORTANCE_THRESHOLD,
        }
    }
}

/// Main memory system
pub struct MemorySystem {
    config: MemoryConfig,

    /// Three-tier memory hierarchy
    working_memory: Arc<RwLock<WorkingMemory>>,
    session_memory: Arc<RwLock<SessionMemory>>,
    long_term_memory: Arc<dyn crate::storage::PrimaryMemoryStore>,

    /// Engine handle for the COMPREHENSIVE backup path, captured at
    /// construction where the concrete store type is known. Engine-typed BY
    /// DESIGN: create_comprehensive_backup_* is a rocksdb BackupEngine
    /// facility with no redb analogue — the redb route is export/import
    /// (R-6a/b). None means "not rocksdb-backed", and the backup path must
    /// refuse rather than degrade. Deliberately NOT on PrimaryMemoryStore:
    /// a trait carrying Option<Arc<rocksdb::DB>> would pin rocksdb into the
    /// default build exactly as the get_db() call sites did.
    rocksdb_backup_db: Option<crate::storage::RocksDbHandle>,

    /// The live redb primary database; the redb backup must read through it, as redb admits one opener.
    #[cfg(feature = "storage-redb")]
    redb_backup_db: Option<Arc<::redb::Database>>,

    /// Compression pipeline
    compressor: CompressionPipeline,

    /// Retrieval engine
    retriever: RetrievalEngine,

    /// Query embedding cache - (space, SHA256(query_text)) → embedding
    /// Uses SHA256 for stable hashing across restarts (unlike DefaultHasher)
    /// MASSIVE PERF WIN: 80ms → <1ms for cached queries
    query_cache: embedding_cache::EmbeddingCache,

    /// Content embedding cache - (space, SHA256(content)) → embedding
    /// Uses SHA256 for stable hashing across restarts (unlike DefaultHasher)
    /// MASSIVE PERF WIN: 80ms → <1ms for repeated content
    content_cache: embedding_cache::EmbeddingCache,

    /// Memory statistics
    stats: Arc<RwLock<MemoryStats>>,

    /// Long-term population and importance sum behind `stats().average_importance` and
    /// the cached index coverage.
    stored_totals: parking_lot::Mutex<StoredTotals>,

    /// Visualization logger
    logger: Arc<RwLock<MemoryLogger>>,

    /// Consolidation event buffer for introspection
    /// Tracks what the memory system is learning (strengthening, decay, edges, facts)
    consolidation_events: Arc<RwLock<ConsolidationEventBuffer>>,

    /// Memory replay manager (SHO-105)
    /// Implements sleep-like consolidation through replay of high-value memories
    replay_manager: Arc<RwLock<replay::ReplayManager>>,

    /// Interference detector (SHO-106)
    /// Detects and handles memory interference (retroactive/proactive)
    interference_detector: Arc<RwLock<replay::InterferenceDetector>>,

    /// Pattern detector for intelligent replay triggers (PIPE-2)
    /// Replaces fixed 1-hour intervals with pattern-based consolidation
    pattern_detector: Arc<RwLock<pattern_detection::PatternDetector>>,

    /// Semantic fact store (SHO-f0e7)
    /// Stores distilled knowledge extracted from episodic memories
    /// Separate from episodic storage: facts persist, episodes flow
    fact_store: Arc<facts::SemanticFactStore>,

    /// Decision lineage graph (SHO-118)
    /// Tracks causal relationships between memories for "why" reasoning
    /// Enables: audit trails, project branching, automatic post-mortems
    lineage_graph: Arc<lineage::LineageGraph>,

    /// Hybrid search engine (BM25 + Vector + RRF + Reranking)
    /// Combines keyword matching with semantic similarity for better retrieval
    hybrid_search: Arc<hybrid_search::HybridSearchEngine>,

    /// Optional graph memory for entity relationships and spreading activation
    /// When set, entities are extracted and added to the knowledge graph on remember()
    /// This enables spreading activation retrieval and Hebbian co-activation learning
    graph_memory: Option<Arc<parking_lot::RwLock<crate::graph_memory::GraphMemory>>>,

    /// Optional feedback store for momentum-based scoring (PIPE-9)
    /// When set, retrieval applies feedback momentum to boost proven-helpful memories
    /// and suppress frequently-ignored memories (up to 20% penalty for negative momentum)
    feedback_store: Option<Arc<parking_lot::RwLock<FeedbackStore>>>,

    /// The tenant this system belongs to, set by the manager, which opens one
    /// MemorySystem per user and otherwise keeps the id only in its cache key.
    /// Without it an in-process recall that names no user (the recall harness)
    /// skipped every per-user fact layer the HTTP path runs. The Python bindings
    /// build their system directly and hold no user id, so their recall still
    /// runs unscoped unless the query names one.
    owner_user_id: Option<String>,

    /// External dimension scores (Spine): topological health of the knowledge graph.
    /// Pushed by Spine via `/api/spine/dimensions` (`/api/sleight/dimensions` is a
    /// retained alias), read during Layer 5 scoring.
    /// When available, memories from high-quality graph regions rank higher.
    external_scores: Arc<parking_lot::RwLock<Option<types::ExternalDimensionScores>>>,

    /// Persistent learning history for significant events
    /// Enables recency-weighted retrieval and learning velocity tracking
    learning_history: Arc<learning_history::LearningHistoryStore>,

    /// Temporal fact store for multi-hop temporal reasoning
    /// Extracts and indexes facts like "Melanie is planning camping next month"
    /// Resolves relative dates ("next month" → June 2023) for accurate retrieval
    temporal_fact_store: Arc<temporal_facts::TemporalFactStore>,

    /// Flag: fact extraction has pending work.
    /// When false, fact extraction is skipped entirely (no RocksDB scan, no clones).
    /// Set by remember(); a heavy maintenance cycle consumes it and sets it again while part
    /// of the corpus is still under the age gate.
    fact_extraction_needed: std::sync::atomic::AtomicBool,

    /// Cached wavelet-detected session map.
    /// Invalidated when fact_extraction_needed is set (any new remember call).
    session_map_cache: parking_lot::Mutex<Option<wavelet_sessions::SessionMap>>,

    /// Active reconsolidation shadows (FIX-R1): memories currently in the labile window.
    /// Key: MemoryId, Value: ReconsolidationShadow
    /// When a memory is retrieved, it becomes labile (activation=1.0) and a shadow
    /// is created. The shadow accumulates retrieval context until the window expires,
    /// at which point maintenance atomically applies updates.
    /// Reference: Nader et al. (2000) — reconsolidation theory.
    reconsolidation_shadows:
        Arc<parking_lot::RwLock<std::collections::HashMap<MemoryId, types::ReconsolidationShadow>>>,

    /// Per-user runtime-tunable cognitive parameters (the "dials"). Seeded from
    /// config/env at construction, mutated at runtime via `/api/dials` (and Sleight).
    /// All reconsolidation toggles default OFF and all retrieval overrides default to
    /// `None` — inert until explicitly dialed on. See [`dials::CognitiveDials`].
    cognitive_dials: Arc<parking_lot::RwLock<dials::CognitiveDials>>,

    /// Signal attribution from the most recent semantic retrieval.
    /// Records which scoring signals (BM25, vector, graph, cross-encoder, recency,
    /// temporal match, entity overlap) contributed to each memory's ranking.
    /// Populated during Layer 4 (RRF fusion) and Layer 5 (unified scoring).
    /// Used for adaptive weight learning and retrieval diagnostics.
    last_signal_attributions:
        Arc<parking_lot::RwLock<std::collections::HashMap<MemoryId, types::SignalAttribution>>>,

    /// R2 (LTR): SHADOW-ONLY retrieval-trace store. Captures the full unified
    /// feature vector + base/final score + query/rank per (recall, memory) at
    /// recall time (PENDING), then joins the eventual feedback label and graduates
    /// the row to TRAINING. Per-user (backed by this MemorySystem's own KV store).
    /// Never read by the live scoring path — capture is side-effect-only.
    retrieval_trace_store: feedback::RetrievalTraceStore,

    /// Source of every stored tag (caller, intent, ingest, NER, YAKE, cold-start), per memory.
    tag_source_store: tag_sources::TagSourceStore,

    /// Memories stored without a vector, drained when the embedder answers again.
    embedding_backlog: embedding_backlog::EmbeddingBacklogStore,

    /// Memories a request stored without embedding, waiting for the next batch.
    embed_queue: parking_lot::Mutex<embed_queue::EmbedQueue>,

    /// Vectors replicated in spaces this corpus does not index, by space, and when the next
    /// map into each is tried.
    replica_spaces: parking_lot::Mutex<std::collections::HashMap<SpaceId, ReplicaTally>>,

    /// The space registry last written beside the corpus markers, so an unchanged corpus is
    /// not rewritten on every drain tick.
    space_registry_written: parking_lot::Mutex<Option<crate::embeddings::space::SpaceRegistry>>,

    /// The last census of kept vectors by space and when it ran; refreshed at most hourly
    /// because it reads every memory.
    kept_census: parking_lot::Mutex<
        Option<(
            std::time::Instant,
            std::collections::BTreeMap<SpaceId, usize>,
        )>,
    >,

    /// One row per recall, including empty ones — the question side the trace store lacks.
    recall_event_store: recall_events::RecallEventStore,

    /// R3a (F3): per-user PERSISTENT store for the learned-weight ranker vector.
    /// Closes the in-memory-only reset-on-restart defect by persisting/loading
    /// `LearnedWeights` through this user's own KV CF. Pure persistence
    /// infrastructure — the loaded weights are NOT read by the scoring path in
    /// this step; nothing here changes ranking or scoring.
    learned_weights_store: hybrid_search::LearnedWeightsStore,

    /// Query-level metacognition (M3) from the most recent semantic retrieval.
    /// A terminal feeling-of-knowing readout — never fed back into scoring or
    /// adaptive weight learning. The handler assembles the final score from this.
    last_query_metacognition: Arc<parking_lot::RwLock<Option<types::QueryMetacognition>>>,

    /// TCM (Temporal Context Model) per-user drift state (E6). A low-dim,
    /// slowly-drifting subjective-context vector, updated ENCODE-side only
    /// (never at retrieval, so it cannot self-confirm toward what gets
    /// retrieved). Snapshotted onto each memory's `WhenFacet.context_drift` at
    /// encode; retrieval scores graded contiguity = cosine(query projection,
    /// snapshot), replacing brittle `episode_id` equality.
    tcm_context: Arc<parking_lot::RwLock<Vec<f32>>>,

    /// C1: per-user write-path serialization. Acquired in `remember_impl` so
    /// every writer (HTTP ingest, WebSocket streaming, hooks — all funnel
    /// through it) is serialized through the shared create path, instead of the
    /// plan's HTTP-only INGEST_LOCKS that streaming/hooks bypassed. Per-user by
    /// construction (MemorySystem is per-user). See the CONSOLIDATION_LOCKS
    /// per-user-lock discipline (CLAUDE.md). Closed at shutdown; see `write_gate`.
    write_lock: write_gate::WriteGate,

    /// Latest conversation turn seen per conversation key (`index_text::conversation_key`).
    /// Lets a turn written without `preceding_memory_id` find the turn it follows
    /// without a store scan. Process-local: after a restart the first turn of a
    /// conversation falls back to a working-memory scan, then the chain rebuilds.
    turn_chain: dashmap::DashMap<String, index_text::ChainTail>,

    /// Prior turn → the turns that followed it, persisted in this user's KV keyspace so
    /// recall's neighbour expansion can walk forward from a ranked turn after a restart.
    turn_successors: turn_successors::TurnSuccessorStore,

    /// Drift-adaptive abstention threshold (APP-5).
    /// Calibrated during maintenance by sampling memory importance×confidence scores.
    /// Stored as f32 bits in AtomicU32 for lock-free reads during retrieval.
    /// When 0, falls back to the static ABSTENTION_THRESHOLD constant.
    calibrated_abstention_threshold: std::sync::atomic::AtomicU32,

    /// R1 (J5): per-user anticipatory-prefetch side-state — cached `LearnedScales`
    /// (I9), prefetch hit-rate EMA, and the kill-switch + hysteresis flags (I4).
    /// Lives here so it is owned per-user and freed when the user's memory is
    /// evicted from the `user_memories` cache. Driven only by the maintenance-path
    /// `run_prefetch_tick`; never touched on the recall hot-path.
    prefetch_state: Arc<parking_lot::RwLock<prefetch_tick::PrefetchUserState>>,

    /// S-R5: path-credit pending edges from the most recent spreading-activation
    /// retrieval.  Populated by `spreading_activation_recall`; drained by
    /// `reinforce_recall` on a Helpful outcome.  The inner Vec holds
    /// (edge_uuid, raw_contribution) pairs — normalisation to 1.0 happens inside
    /// `GraphMemory::apply_path_credit`.
    spreading_path_credit: Arc<parking_lot::Mutex<Vec<(uuid::Uuid, f32)>>>,

    /// Set while this instance follows a leader: recall is then read-only whatever the
    /// env says, because the leader owns the usage state. Shared with the manager's
    /// replication state; see [`Self::share_replica_readonly`].
    replica_readonly: Arc<std::sync::atomic::AtomicBool>,
}

/// Extract causal entity pairs from memory content.
///
/// Detects causal language patterns (because, therefore, led to, etc.) and
/// identifies which entities are the cause and which are the effect. Uses
/// anti-causal filtering to avoid false positives from temporal coincidence.
///
/// Returns Vec<(cause_entity, effect_entity, RelationType)>.
fn extract_causal_pairs(
    content: &str,
    entities: &[String],
) -> Vec<(String, String, crate::graph_memory::RelationType)> {
    if entities.len() < 2 {
        return Vec::new();
    }

    let lower = content.to_lowercase();

    // Causal forward patterns: cause → effect
    // The entity BEFORE the marker is the cause, AFTER is the effect
    let forward_markers = [
        " caused ",
        " led to ",
        " resulted in ",
        " triggered ",
        " enabled ",
        " produced ",
        " created ",
        " which meant ",
        " so that ",
        " therefore ",
    ];

    // Causal backward patterns: effect ← cause
    // The entity BEFORE the marker is the effect, AFTER is the cause
    let backward_markers = [
        " because of ",
        " due to ",
        " as a result of ",
        " thanks to ",
        " caused by ",
        " driven by ",
        " enabled by ",
    ];

    // Anti-causal markers: these look causal but aren't
    // (temporal coincidence, not causation)
    let anti_causal = [
        " and then ",
        " followed by ",
        " after which ",
        " next ",
        " meanwhile ",
    ];

    // If any anti-causal marker is present, reduce confidence
    let has_anti_causal = anti_causal.iter().any(|m| lower.contains(m));
    if has_anti_causal {
        return Vec::new();
    }

    let mut pairs = Vec::new();

    // For each causal marker, find which entities appear before/after it
    for marker in &forward_markers {
        if let Some(pos) = lower.find(marker) {
            let before = &lower[..pos];
            let after = &lower[pos + marker.len()..];

            // Find the last entity mentioned before the marker (cause)
            // and the first entity mentioned after (effect)
            let cause = entities
                .iter()
                .rfind(|e| before.contains(&e.to_lowercase()));
            let effect = entities.iter().find(|e| after.contains(&e.to_lowercase()));

            if let (Some(c), Some(e)) = (cause, effect) {
                if c != e {
                    pairs.push((
                        c.clone(),
                        e.clone(),
                        crate::graph_memory::RelationType::Causes,
                    ));
                }
            }
        }
    }

    for marker in &backward_markers {
        if let Some(pos) = lower.find(marker) {
            let before = &lower[..pos];
            let after = &lower[pos + marker.len()..];

            // Before marker = effect, after marker = cause (reversed)
            let effect = entities
                .iter()
                .rfind(|e| before.contains(&e.to_lowercase()));
            let cause = entities.iter().find(|e| after.contains(&e.to_lowercase()));

            if let (Some(c), Some(e)) = (cause, effect) {
                if c != e {
                    pairs.push((
                        c.clone(),
                        e.clone(),
                        crate::graph_memory::RelationType::Causes,
                    ));
                }
            }
        }
    }

    // Deduplicate: keep first occurrence of each (cause, effect) pair
    pairs.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    pairs
}

/// Resolve an entity name to a graph label and salience using pre-extracted NER data.
///
/// Returns (EntityLabel, salience) based on NER type mapping, defaulting to (Concept, 0.5).
fn resolve_entity_label(
    entity_name: &str,
    ner_lookup: &std::collections::HashMap<String, (String, f32)>,
) -> (crate::graph_memory::EntityLabel, f32) {
    if let Some((ner_type, confidence)) = ner_lookup.get(&entity_name.to_lowercase()) {
        let label = match ner_type.as_str() {
            "PER" => crate::graph_memory::EntityLabel::Person,
            "ORG" => crate::graph_memory::EntityLabel::Organization,
            "LOC" => crate::graph_memory::EntityLabel::Location,
            _ => crate::graph_memory::EntityLabel::Concept,
        };
        (label, *confidence)
    } else {
        (crate::graph_memory::EntityLabel::Concept, 0.5)
    }
}

/// Build a lookup table from NER entity records for label resolution.
fn build_ner_lookup(
    ner_entities: &[NerEntityRecord],
) -> std::collections::HashMap<String, (String, f32)> {
    ner_entities
        .iter()
        .map(|r| (r.text.to_lowercase(), (r.entity_type.clone(), r.confidence)))
        .collect()
}

/// Entity lookups for the edges of one write. Each distinct name resolves once, through
/// the strict tiers only (exact, case, stem: the in-memory name indexes, no scan), and each
/// entity is read once. `find_entity_by_name`'s substring tier walks every entity name on a
/// miss and reads each candidate, and sentence co-occurrence looks up every content word, so
/// most of its lookups were misses that bound a word to whichever hub contained it.
struct WriteEntityResolver<'g> {
    graph: &'g crate::graph_memory::GraphMemory,
    names: std::collections::HashMap<String, Option<Arc<crate::graph_memory::EntityNode>>>,
    entities: std::collections::HashMap<Uuid, Option<Arc<crate::graph_memory::EntityNode>>>,
}

impl<'g> WriteEntityResolver<'g> {
    fn new(graph: &'g crate::graph_memory::GraphMemory) -> Self {
        Self {
            graph,
            names: std::collections::HashMap::new(),
            entities: std::collections::HashMap::new(),
        }
    }

    /// Bind `name`, as written and lowercased, to the entity `add_entity` returned for it,
    /// which may be another entity it was merged into.
    fn seed(&mut self, name: &str, uuid: Uuid) {
        let entity = self.entity(uuid);
        self.names.insert(name.to_lowercase(), entity.clone());
        self.names.insert(name.to_string(), entity);
    }

    fn resolve(&mut self, name: &str) -> Option<Arc<crate::graph_memory::EntityNode>> {
        if let Some(known) = self.names.get(name) {
            return known.clone();
        }
        let found = self
            .graph
            .find_entity_uuid_strict(name)
            .and_then(|uuid| self.entity(uuid));
        self.names.insert(name.to_string(), found.clone());
        found
    }

    fn entity(&mut self, uuid: Uuid) -> Option<Arc<crate::graph_memory::EntityNode>> {
        let graph = self.graph;
        self.entities
            .entry(uuid)
            .or_insert_with(|| graph.get_entity(&uuid).ok().flatten().map(Arc::new))
            .clone()
    }
}

/// The BM25 index for a standalone system: in memory when the store seals its
/// records, since on disk it would hold their content in plaintext.
fn open_standalone_bm25(path: &std::path::Path, sealed: bool) -> Result<hybrid_search::BM25Index> {
    if sealed {
        hybrid_search::BM25Index::in_memory(path)
    } else {
        hybrid_search::BM25Index::new(path)
    }
    .context("Failed to open BM25 index for hybrid search")
}

/// Whether `stored`'s vectors already describe `content`: they are derived from the
/// content alone, so a write that leaves it unchanged needs no embedding or reindex.
fn keeps_vectors(stored: &Memory, content: &str) -> bool {
    stored.experience.content == content && stored.experience.embeddings.is_some()
}

/// Whether two versions of a memory index differently in BM25, which reads
/// content, tags and entities and nothing else.
fn bm25_text_differs(before: &Memory, after: &Memory) -> bool {
    before.experience.content != after.experience.content
        || before.experience.tags != after.experience.tags
        || before.experience.entities != after.experience.entities
}

/// The long-term store's population (records not forgotten) and their importance sum,
/// kept current by the write paths so `stats()` and the health probes read it without a
/// scan. Seeded from the store at open and re-based on a full read by
/// [`MemorySystem::reconcile_stored_totals`].
#[derive(Debug, Default)]
struct StoredTotals {
    count: usize,
    importance_sum: f64,
    /// Deltas noted since a reconciliation began reading the store, added on top of what
    /// the read returns. Writers are not held off for the read, so a write whose storage
    /// change the read already saw and whose note lands after it began counts twice until
    /// the next reconciliation; that window is the gap between a store call and its note.
    since_reconcile_began: Option<(i64, f64)>,
}

impl StoredTotals {
    fn apply(&mut self, count_delta: i64, importance_delta: f64) {
        self.count = (self.count as i64 + count_delta).max(0) as usize;
        self.importance_sum = (self.importance_sum + importance_delta).max(0.0);
        if let Some((count, importance)) = self.since_reconcile_began.as_mut() {
            *count += count_delta;
            *importance += importance_delta;
        }
    }

    fn average_importance(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            (self.importance_sum / self.count as f64) as f32
        }
    }
}

/// Byte prefixes of the 16-byte UUID keys whose hex form starts with `hex_prefix`
/// (hyphens ignored, case-insensitive). An odd digit count fixes only the high nibble of
/// the last byte, so it expands to the 16 byte values that share it. `None` when no UUID
/// can match: a non-hex character, or more than 32 digits.
fn uuid_key_prefixes(hex_prefix: &str) -> Option<Vec<Vec<u8>>> {
    let digits: Vec<u8> = hex_prefix
        .chars()
        .filter(|c| *c != '-')
        .map(|c| c.to_digit(16).map(|d| d as u8))
        .collect::<Option<Vec<u8>>>()?;
    if digits.len() > 32 {
        return None;
    }
    let whole: Vec<u8> = digits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[high, low]| (high << 4) | low)
        .collect();
    Some(if digits.len() % 2 == 1 {
        let high = digits[digits.len() - 1] << 4;
        (0..16u8)
            .map(|low| {
                let mut prefix = whole.clone();
                prefix.push(high | low);
                prefix
            })
            .collect()
    } else {
        vec![whole]
    })
}

/// Provenance an upsert caller declares, as `remember` accepts it. On update, `None` means
/// "leave the stored value", never "clear it".
#[derive(Debug, Clone, Default)]
pub struct UpsertProvenance {
    pub agent_id: Option<String>,
    pub created_at: Option<chrono::DateTime<chrono::Utc>>,
    pub episode_id: Option<String>,
    pub writer: Option<crate::memory::facets::DeclaredWriter>,
    /// Repository slug, already validated. Replaces the stored repository when provided.
    pub repo: Option<String>,
    /// Branch of `repo`, already validated. A branch belongs to its repository, so it is
    /// written only with `repo` and replaced with it: a provided repo with no branch clears
    /// the stored branch, and a branch with no repo is ignored.
    pub branch: Option<String>,
}

/// Write a declared episode id, writer and repository onto a record's context, creating the
/// context from `fallback` (or the detected session) when the record has none. Fields left
/// `None` are not touched, so an update that omits them keeps what is stored. The repository
/// and its branch are one place and are written together: a provided `repo` replaces the
/// stored repository and branch, and `branch` is ignored without `repo`.
fn overlay_declared_context(
    slot: &mut Option<types::RichContext>,
    fallback: Option<types::RichContext>,
    episode_id: Option<String>,
    writer: Option<crate::memory::facets::DeclaredWriter>,
    repo: Option<String>,
    branch: Option<String>,
) {
    if episode_id.is_none() && writer.is_none() && repo.is_none() {
        return;
    }
    let ctx = slot.get_or_insert_with(|| {
        fallback.unwrap_or_else(crate::memory::session_detect::rich_context_with_session)
    });
    if let Some(episode_id) = episode_id {
        ctx.episode.episode_id = Some(episode_id);
    }
    if let Some(writer) = writer {
        ctx.session.declared = writer;
    }
    if let Some(repo) = repo {
        ctx.set_repo_on_branch(repo, branch);
    }
}

/// What a remember call did: created a memory, or found identical content and merged the
/// duplicate's enrichment into it. The graph episode is built by the handler, so only the
/// handler can rebuild it, and it needs this report to know when.
#[derive(Debug, Clone)]
pub struct RememberOutcome {
    /// The memory's id; on a merge, the existing memory's.
    pub id: MemoryId,
    /// True when the content already existed.
    pub deduped: bool,
    /// What the merge added. Empty for a new memory and for a duplicate that added nothing.
    pub delta: EnrichmentDelta,
    /// The merged experience, present only when the merge changed something. A graph rebuild
    /// must use it: the incoming experience holds only its own entities.
    pub merged_experience: Option<Experience>,
}

impl RememberOutcome {
    fn created(id: MemoryId) -> Self {
        Self {
            id,
            deduped: false,
            delta: EnrichmentDelta::default(),
            merged_experience: None,
        }
    }

    fn deduped(
        id: MemoryId,
        delta: EnrichmentDelta,
        merged_experience: Option<Experience>,
    ) -> Self {
        Self {
            id,
            deduped: true,
            delta,
            merged_experience,
        }
    }

    /// True when the merge added entities or tags, which the graph builds nodes from, so
    /// the memory's episode no longer matches it.
    pub fn needs_graph_rebuild(&self) -> bool {
        self.deduped && !(self.delta.entities_added.is_empty() && self.delta.tags_added.is_empty())
    }
}

/// Who keeps the BM25 index in step with a write.
///
/// In server mode the index is shared with the intent log's
/// [`Bm25Projection`], so a write the caller journals afterwards must not also
/// be indexed here: that indexed every document twice and committed (an
/// fsync) per write, defeating the projection's batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bm25Sync {
    /// No intent-log frame follows: index directly and commit.
    Direct,
    /// The caller journals a `Remember` / `Update` / `Forget` for the write,
    /// and the projection indexes it.
    Journaled,
}

/// The contextualised BM25 text of a stored record, or `None` when it is indexed with
/// its own content: it is not a conversation turn, or the `turn_context` dial is off.
fn stored_turn_text(
    store: &dyn crate::storage::PrimaryMemoryStore,
    dials: &parking_lot::RwLock<dials::CognitiveDials>,
    memory: &Memory,
) -> Option<index_text::TurnIndexText> {
    if !index_text::applies(&memory.experience) || !dials.read().turn_context_enabled() {
        return None;
    }
    Some(index_text::for_stored(memory, |id| store.get(id).ok()))
}

/// [`Bm25DocumentSource`] over a tenant's store and dials, for its journaled projection.
struct StoredTurnText {
    store: std::sync::Weak<dyn crate::storage::PrimaryMemoryStore>,
    dials: Arc<parking_lot::RwLock<dials::CognitiveDials>>,
}

impl Bm25DocumentSource for StoredTurnText {
    fn turn_text(&self, memory: &Memory) -> Option<index_text::TurnIndexText> {
        let store = self.store.upgrade()?;
        stored_turn_text(store.as_ref(), &self.dials, memory)
    }
}

/// What [`MemorySystem::embed_and_index_journaled`] did beyond indexing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedIndexOutcome {
    /// The records this pass rewrote in the store, each once: the memory itself when
    /// its vectors or importance landed, the stored memory the write gate absorbed it
    /// into (it took the tags and an importance boost; the absorbed one is kept,
    /// flagged forgotten, so neither is a `Forget`), and older memories interference
    /// weakened. A journaled caller owes the intent log an `Update` snapshot of each,
    /// or a replica keeps the memory without vectors and the others at their old state.
    pub rewritten: Vec<MemoryId>,
}

impl EmbedIndexOutcome {
    fn note_rewritten(&mut self, id: &MemoryId) {
        if !self.rewritten.contains(id) {
            self.rewritten.push(id.clone());
        }
    }
}

/// Replicated vectors seen in one space this corpus does not index.
#[derive(Debug, Clone, Copy)]
struct ReplicaTally {
    arrived: usize,
    /// The arrival count at which a map into the space is next tried.
    fit_at: usize,
}

/// Replicated vectors in a space before a map into it is first tried: the same count after
/// which a migration maps its new space back into the old.
const REPLICA_BRIDGE_FIRST_FIT: usize = 256;

/// What one drain of the embed queue did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedDrain {
    /// Memories taken off the queue.
    pub taken: usize,
    /// Every record the drain rewrote ([`EmbedIndexOutcome::rewritten`] across the batch).
    pub rewritten: Vec<MemoryId>,
}

/// How a new memory's vectors fared in [`MemorySystem::store_new_memory`].
enum VectorIndexing {
    /// Vectors indexed; mapping stored with the memory.
    Indexed,
    /// Embedding deferred to `embed_and_index`; memory stored without a mapping.
    Deferred,
    /// Vector indexing failed; memory stored without a mapping.
    Failed(anyhow::Error),
}

impl MemorySystem {
    /// Persist a NEW memory and, unless `defer_embedding`, its vector mapping in one
    /// storage write. The vectors enter the in-memory index first because their ids
    /// are what the mapping records; a failed write takes them back out, so the index
    /// never serves a vector whose memory was not stored. A failed index still stores
    /// the memory, for the caller to hand to the embedding backlog.
    ///
    /// Only for an id with no stored vectors: undoing a failed write removes every
    /// vector the id has, which for an existing memory would include its own.
    fn store_new_memory(&self, memory: &Memory, defer_embedding: bool) -> Result<VectorIndexing> {
        if defer_embedding {
            self.long_term_memory.store(memory)?;
            return Ok(VectorIndexing::Deferred);
        }
        match self.retriever.index_vectors(memory) {
            Ok(vector_ids) => {
                if let Err(e) = self.long_term_memory.store_with_vectors(memory, vector_ids) {
                    self.retriever.remove_memory(&memory.id);
                    return Err(e);
                }
                Ok(VectorIndexing::Indexed)
            }
            Err(e) => {
                self.long_term_memory.store(memory)?;
                Ok(VectorIndexing::Failed(e))
            }
        }
    }

    /// Create a new memory system.
    ///
    /// If `shared_cache` is provided, all per-user RocksDB instances share the
    /// same LRU block cache (multi-tenant server mode). Pass `None` for
    /// standalone / test use — each DB gets a small local cache.
    #[cfg(feature = "rocksdb")]
    pub fn new(
        config: MemoryConfig,
        shared_cache: Option<&crate::storage::SharedBlockCache>,
    ) -> Result<Self> {
        let storage = Arc::new(
            MemoryStorage::new(&config.storage_path, shared_cache)
                .with_context(|| format!("Failed to open storage at {:?}", config.storage_path))?,
        );

        Self::with_storage(config, storage)
    }

    /// Create a memory system around an already-opened primary store.
    ///
    /// Opens (or creates) the BM25 index at
    /// `{storage_path}/bm25_projection_index` and wraps it in `Arc` for
    /// sharing with the journaled-writer projection (when one is
    /// attached). Use [`MemorySystem::with_storage_and_bm25_index`] when
    /// the caller already holds the projection-owned handle and wants
    /// the retrieval engine to share it.
    /// Create a memory system on a redb primary store at `config.storage_path`.
    #[cfg(all(feature = "storage-redb", not(feature = "rocksdb")))]
    pub fn new(
        config: MemoryConfig,
        _shared_cache: Option<&crate::storage::SharedBlockCache>,
    ) -> Result<Self> {
        let primary = crate::storage::redb::RedbPrimaryMemoryStore::open(&config.storage_path)
            .with_context(|| format!("Failed to open storage at {:?}", config.storage_path))?;
        let database = primary.database();
        let bm25_index = Arc::new(open_standalone_bm25(
            &config.storage_path.join(BM25_INDEX_DIR),
            primary.encrypts_records(),
        )?);
        let mut system =
            Self::with_primary_store_and_bm25_index(config, Arc::new(primary), None, bm25_index)?;
        system.attach_redb_backup_db(database);
        system.backfill_in_memory_bm25()?;
        Ok(system)
    }

    #[cfg(feature = "rocksdb")]
    pub fn with_storage(config: MemoryConfig, storage: Arc<MemoryStorage>) -> Result<Self> {
        let bm25_path = config.storage_path.join(BM25_INDEX_DIR);
        let bm25_index = Arc::new(open_standalone_bm25(
            &bm25_path,
            storage.encrypts_records(),
        )?);
        let system = Self::with_storage_and_bm25_index(config, storage, bm25_index)?;
        system.backfill_in_memory_bm25()?;
        Ok(system)
    }

    /// Standalone mode has no journal to replay, so an in-memory index (a sealed
    /// store) is filled from the store itself when the system opens.
    fn backfill_in_memory_bm25(&self) -> Result<()> {
        if !self.hybrid_search.bm25_in_memory() {
            return Ok(());
        }
        let mut indexed = 0usize;
        for memory in self.long_term_memory.get_all()? {
            self.bm25_index_record(&memory)?;
            indexed += 1;
        }
        self.hybrid_search.commit_and_reload()?;
        tracing::info!(indexed, "in-memory BM25 index filled from the sealed store");
        Ok(())
    }

    /// Create a memory system around an already-opened primary store *and*
    /// an externally-owned `Arc<BM25Index>`.
    ///
    /// This is the server-side seam: the [`crate::handlers::state::MultiUserMemoryManager`]
    /// owns one `Arc<BM25Index>` per tenant and feeds it to both the
    /// retrieval engine (via this constructor) and the live
    /// [`crate::memory::Bm25Projection`] driven off the intent log.
    /// Sharing the handle means a journaled write that lands in the
    /// projection becomes visible to this `MemorySystem`'s
    /// [`HybridSearchEngine`] as soon as the projection's `commit()` +
    /// `reload()` returns — no re-open, no second on-disk index, no
    /// "reads diverge until the next backfill" drift window.
    #[cfg(feature = "rocksdb")]
    pub fn with_storage_and_bm25_index(
        config: MemoryConfig,
        storage: Arc<MemoryStorage>,
        bm25_index: Arc<hybrid_search::BM25Index>,
    ) -> Result<Self> {
        // Thin rocksdb wrapper: capture the engine handle where the concrete
        // type is known, then build over the trait like any other backend.
        let backup_db = Some(storage.db());
        let primary: Arc<dyn crate::storage::PrimaryMemoryStore> =
            Arc::new(crate::storage::legacy_rocksdb::RocksDbPrimaryMemoryStore::from_arc(storage));
        Self::with_primary_store_and_bm25_index(config, primary, backup_db, bm25_index)
    }

    /// Backend-agnostic construction: everything below reaches storage through
    /// the trait. `rocksdb_backup_db` is the ONE engine-typed capture (see the
    /// field's doc); None on a backend whose backup route is export/import.
    pub fn with_primary_store_and_bm25_index(
        config: MemoryConfig,
        primary_store: Arc<dyn crate::storage::PrimaryMemoryStore>,
        rocksdb_backup_db: Option<crate::storage::RocksDbHandle>,
        bm25_index: Arc<hybrid_search::BM25Index>,
    ) -> Result<Self> {
        #[cfg(feature = "multi-tenant")]
        let storage_path = config.storage_path.clone();

        // CRITICAL: Initialize embedder ONCE and share between MemorySystem and RetrievalEngine.
        // The models themselves come from `embeddings::shared`, one instance per spec for the
        // whole process, so a tenant open after the first loads nothing and probes nothing.
        //
        // PRIMARY embedder, in order:
        //   1. `VELD_EMBEDDER` when set: `nomic` | `minilm` | `arctic-embed-xs` | `http` | an
        //      `http(s)://` URL (optionally `#model`). An explicit ask that cannot be honoured is
        //      an error, not a fallback — the operator said which vectors they want in the store.
        //      arctic-embed-xs is reached only this way: it is an alternative under measurement,
        //      not a step in the automatic order below.
        //   2. Nomic-embed-text-v1.5 ONNX (768d), when its model files are present.
        //   3. The OpenAI-compatible HTTP endpoint (LM Studio :1234, `llama-server
        //      --embedding` :8080, …) when it answers a probe for the configured model —
        //      the same nomic model served by a process that already holds it, instead of
        //      a second copy in-process. Its identity carries the model, so the corpus
        //      marker re-embeds on a swap.
        //   4. MiniLM ONNX (384d), which refuses to start on hash embeddings unless
        //      VELD_ALLOW_SIMPLIFIED_EMBEDDINGS is set. Before step 3 existed this was where a
        //      box with no model files ended up: on the binary built 2026-08-29 that meant
        //      silently non-semantic vectors; on the current code, a refusal to boot.
        let primary: Arc<dyn crate::embeddings::Embedder> = {
            use crate::embeddings::shared::{self, EmbedderSpec};
            use crate::embeddings::{arctic, http_embedder, PrimaryEmbedderInfo};

            let record =
                |e: &dyn crate::embeddings::Embedder, kind: &'static str, reason: String| {
                    crate::embeddings::record_primary_embedder(PrimaryEmbedderInfo {
                        id: e.id().to_string(),
                        model: e.model_id().to_string(),
                        dimension: e.dimension(),
                        kind,
                        reason,
                    });
                };

            let nomic_onnx = |reason: &str| -> Result<Arc<dyn crate::embeddings::Embedder>> {
                let n = shared::embedder_for(&EmbedderSpec::nomic_from_env())?;
                tracing::info!(
                    "Primary embedder: Nomic-embed-text-v1.5 ONNX ({}d) — {reason}",
                    n.dimension()
                );
                record(n.as_ref(), "nomic-onnx", reason.to_string());
                Ok(n)
            };
            let minilm_onnx = |reason: &str| -> Result<Arc<dyn crate::embeddings::Embedder>> {
                let m = shared::embedder_for(&EmbedderSpec::minilm_from_env())
                    .context("Failed to initialize MiniLM embedder (ONNX model)")?;
                tracing::info!(
                    "Primary embedder: MiniLM ONNX ({}d) — {reason}",
                    m.dimension()
                );
                record(m.as_ref(), "minilm-onnx", reason.to_string());
                Ok(m)
            };
            let arctic_onnx = |reason: &str| -> Result<Arc<dyn crate::embeddings::Embedder>> {
                let a = shared::embedder_for(&EmbedderSpec::arctic_from_env())
                    .context("Failed to initialize arctic-embed-xs embedder (ONNX model)")?;
                tracing::info!(
                    "Primary embedder: arctic-embed-xs ONNX ({}d) — {reason}",
                    a.dimension()
                );
                record(a.as_ref(), "arctic-onnx", reason.to_string());
                Ok(a)
            };
            let http = |cfg: http_embedder::HttpEmbedderConfig,
                        reason: &str|
             -> Result<Arc<dyn crate::embeddings::Embedder>> {
                let (base_url, model) = (cfg.base_url.clone(), cfg.model.clone());
                let e = shared::embedder_for(&EmbedderSpec::Http(cfg)).with_context(|| {
                    format!("HTTP embedder {base_url} ({model}) failed its probe")
                })?;
                tracing::info!(
                    "Primary embedder: HTTP {model} at {base_url} ({}d) — {reason}",
                    e.dimension()
                );
                record(e.as_ref(), "http", reason.to_string());
                Ok(e)
            };

            let explicit = std::env::var("VELD_EMBEDDER")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty());

            match crate::embeddings::runtime_choice(&config.storage_path) {
                Some((id, reason)) => {
                    let spec = crate::embeddings::spec_for_id(&id)?;
                    let e = shared::embedder_for(&spec)
                        .with_context(|| format!("the runtime primary {id} failed to load"))?;
                    tracing::info!("Primary embedder: {id} ({}d) — {reason}", e.dimension());
                    record(e.as_ref(), crate::embeddings::spec_kind(&spec), reason.to_string());
                    e
                }
                None => match explicit.as_deref() {
                Some("nomic") => nomic_onnx("VELD_EMBEDDER=nomic")?,
                Some("minilm") => minilm_onnx("VELD_EMBEDDER=minilm")?,
                Some(arctic::ARCTIC_XS_ID) => arctic_onnx("VELD_EMBEDDER=arctic-embed-xs")?,
                Some("http") => http(http_embedder::HttpEmbedderConfig::from_env(), "VELD_EMBEDDER=http")?,
                Some(url) if url.starts_with("http://") || url.starts_with("https://") => {
                    http(http_embedder::HttpEmbedderConfig::from_id(url), "VELD_EMBEDDER=<url>")?
                }
                Some(other) => anyhow::bail!(
                    "VELD_EMBEDDER={other:?} not understood: use nomic, minilm, arctic-embed-xs, http, \
                     or an http(s):// URL"
                ),
                // STICKY. The corpus marker (`.veld_embedder`, written by the retrieval
                // engine after a clean pass) names what embedded the store. If that was an
                // HTTP endpoint, this boot must use it or refuse — never fall through to a
                // local model because the endpoint happens to be down, because a swap
                // re-embeds every memory and a second swap back does it again. An automatic
                // choice that depends on another process's liveness is not a choice.
                None if marker_names_http(&config.storage_path).is_some() => {
                    let m = marker_names_http(&config.storage_path).unwrap_or_default();
                    http(http_embedder::HttpEmbedderConfig::from_id(&m), "the corpus marker names this endpoint")
                        .with_context(|| format!(
                            "the corpus at {} was embedded by {m} and that endpoint failed its probe. \
                             Start it (LM Studio, or llama-server --embedding), or set VELD_EMBEDDER to \
                             swap deliberately — a swap re-embeds every memory",
                            config.storage_path.display()
                        ))?
                }
                None => {
                    let want_nomic = crate::embeddings::are_nomic_models_downloaded()
                        || crate::embeddings::auto_download_models_enabled();
                    let from_nomic = if want_nomic {
                        match nomic_onnx("local model files present") {
                            Ok(p) => Some(p),
                            Err(e) => {
                                tracing::warn!("Nomic ONNX unavailable ({e}) — trying the HTTP endpoint");
                                None
                            }
                        }
                    } else {
                        None
                    };
                    // The automatic probe reaches out to a local port. Unit tests must not
                    // inherit whatever server happens to be running on the developer's box —
                    // that would make the suite's vectors depend on LM Studio's state — so
                    // under cfg(test) the automatic step is skipped; an explicit
                    // VELD_EMBEDDER=http still works there for a deliberate live test.
                    let auto_http = if cfg!(test) {
                        Err(anyhow::anyhow!("automatic HTTP probe is disabled under cfg(test)"))
                    } else {
                        http(
                            http_embedder::HttpEmbedderConfig::from_env(),
                            "no local Nomic model; the HTTP endpoint answered the probe",
                        )
                    };
                    match from_nomic {
                        Some(p) => p,
                        None => match auto_http {
                            Ok(p) => p,
                            Err(e) => {
                                tracing::warn!(
                                    "No HTTP embedder either ({e:#}) — falling back to MiniLM ONNX. \
                                     Set VELD_AUTO_DOWNLOAD_MODELS=true for local Nomic, or run an \
                                     OpenAI-compatible embedding server (LM Studio, llama-server \
                                     --embedding) at VELD_EMBEDDING_API_URL."
                                );
                                minilm_onnx("no local Nomic model and no HTTP endpoint")?
                            }
                        },
                    }
                }
            },
            }
        };

        // SECONDARY embedder (optional): a remote / cluster model for dual-index
        // competitive retrieval. The local Nomic ONNX model is the PRIMARY now,
        // so it is not re-used here — the secondary slot is for HTTP / Zenoh peers.
        // `VELD_SECONDARY_EMBEDDER` decides the slot: `off` runs the primary alone, `auto`
        // (the default, unset) takes the declared HTTP host when it answers and is not the
        // primary, and an `http(s)://` URL (optionally `#model`) names the second opinion
        // outright. Fusion is a fourth RRF leg at `secondary_rrf_ratio` of the semantic
        // weight; on LOCOMO-20 (2026-10-19) MiniLM primary with nomic-embed secondary scored
        // MRR 0.9625 against 0.9375 for MiniLM alone, at one extra embedding call per write
        // and per query.
        let secondary_choice = std::env::var("VELD_SECONDARY_EMBEDDER")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "auto".to_string());
        let secondary: Option<Arc<dyn crate::embeddings::Embedder>> = if secondary_choice == "off" {
            tracing::info!("Secondary embedder: off (VELD_SECONDARY_EMBEDDER=off)");
            None
        } else {
            let http_config = if secondary_choice == "auto" {
                crate::embeddings::http_embedder::HttpEmbedderConfig::from_env()
            } else if secondary_choice.starts_with("http://")
                || secondary_choice.starts_with("https://")
            {
                crate::embeddings::http_embedder::HttpEmbedderConfig::from_id(&secondary_choice)
            } else {
                anyhow::bail!(
                    "VELD_SECONDARY_EMBEDDER={secondary_choice:?} not understood: use off, auto, or an http(s):// URL"
                )
            };
            // Shared, so its cached availability answer is too: a tenant open does not
            // re-ask the endpoint.
            let http_embedder = crate::embeddings::shared::http_embedder(&http_config);
            // The same endpoint and model as the primary is not a second opinion.
            if http_embedder.id() != primary.id() && http_embedder.is_available() {
                tracing::info!(
                    "Secondary embedder: {} (VELD_SECONDARY_EMBEDDER={secondary_choice})",
                    http_embedder.id()
                );
                Some(http_embedder)
            } else {
                None
            }
        };

        // Zenoh-routed embedder (cluster peer) — fills the secondary slot when no
        // HTTP secondary is configured. Caches the Zenoh session (expensive) but
        // retries peer discovery every 30s so late-joining peers are detected
        // without requiring a restart.
        #[cfg(feature = "zenoh")]
        struct ZenohEmbedderCache {
            /// The embedder instance (session is expensive, reuse it)
            embedder: Option<Arc<crate::embeddings::zenoh_embedder::ZenohEmbedder>>,
            /// Whether the embedder found peers
            available: bool,
            /// Last availability probe time
            last_probe: std::time::Instant,
        }

        #[cfg(feature = "zenoh")]
        static ZENOH_EMBEDDER_CACHE: std::sync::OnceLock<std::sync::Mutex<ZenohEmbedderCache>> =
            std::sync::OnceLock::new();

        #[cfg(feature = "zenoh")]
        let secondary = if secondary.is_none() {
            if std::env::var("VELD_ZENOH_EMBED_ENABLED")
                .map(|v| v == "true" || v == "1")
                .unwrap_or(false)
            {
                let cache = ZENOH_EMBEDDER_CACHE.get_or_init(|| {
                    std::sync::Mutex::new(ZenohEmbedderCache {
                        embedder: None,
                        available: false,
                        last_probe: std::time::Instant::now() - std::time::Duration::from_secs(60),
                    })
                });
                let mut guard = cache.lock().unwrap();
                // Re-probe every 30 seconds if no available embedder cached
                if !guard.available
                    && guard.last_probe.elapsed() > std::time::Duration::from_secs(30)
                {
                    guard.last_probe = std::time::Instant::now();
                    if let Some(ref ze) = guard.embedder {
                        // Re-check existing session for newly available peers
                        if ze.is_available() {
                            tracing::info!(
                                "Zenoh cluster embedder now available — routing to peer"
                            );
                            guard.available = true;
                        }
                    } else {
                        // First init — prefer the shared transport session if available
                        let config =
                            crate::embeddings::zenoh_embedder::ZenohEmbedderConfig::from_env();
                        let result = if let Some(session) = SHARED_ZENOH_SESSION.get() {
                            tracing::debug!("ZenohEmbedder: reusing shared transport session");
                            crate::embeddings::zenoh_embedder::ZenohEmbedder::new_with_session(
                                config,
                                session.clone(),
                            )
                        } else {
                            tracing::debug!("ZenohEmbedder: no shared session, opening standalone");
                            crate::embeddings::zenoh_embedder::ZenohEmbedder::new(config)
                        };
                        match result {
                            Ok(ze) => {
                                let avail = ze.is_available();
                                if avail {
                                    tracing::info!(
                                        "Zenoh cluster embedder available — routing to peer"
                                    );
                                }
                                guard.embedder = Some(Arc::new(ze));
                                guard.available = avail;
                            }
                            Err(e) => {
                                tracing::debug!("Zenoh embedder init failed: {e}");
                            }
                        }
                    }
                }
                if guard.available {
                    guard
                        .embedder
                        .as_ref()
                        .map(|e| Arc::clone(e) as Arc<dyn crate::embeddings::Embedder>)
                        .or(secondary)
                } else {
                    secondary
                }
            } else {
                secondary
            }
        } else {
            secondary
        };

        let embedder = Arc::new(crate::embeddings::competitive::CompetitiveEmbedder::new(
            primary, secondary,
        ));
        crate::similarity::scale::set_active_embedder(embedder.id());

        // Create consolidation event buffer first so we can share it with retriever
        let consolidation_events = Arc::new(RwLock::new(ConsolidationEventBuffer::new()));

        // Pass shared embedder and event buffer to retrieval engine (no duplicate model load)
        // Event buffer allows retriever to record Hebbian edge events for introspection
        let retriever = RetrievalEngine::with_event_buffer(
            primary_store.clone(),
            &config.storage_path,
            embedder.clone(),
            Some(consolidation_events.clone()),
        )
        .context("Failed to initialize retrieval engine")?;

        // STARTUP RECOVERY: Check for orphaned memories and auto-repair
        // This fixes memories that were stored but not indexed (crash, embedding failure, etc.)
        let storage_count = primary_store
            .get_stats()
            .map(|s| s.total_count)
            .unwrap_or(0);
        let indexed_count = retriever.len();
        let orphaned_count = storage_count.saturating_sub(indexed_count);
        // A re-embed migration owns its memories' indexing: repairing them here is the
        // blocking pass at start the migration exists to replace.
        let migrating = retriever.is_migrating();
        if migrating && orphaned_count > 0 {
            tracing::info!(
                storage_count,
                indexed_count,
                "Embedding space migration under way — the drain indexes memories as it re-embeds them"
            );
        }

        let repair = orphan_repair::control();
        if orphaned_count > 0
            && !migrating
            && !repair.may_start(orphan_repair::RepairTrigger::Automatic)
        {
            tracing::warn!(
                storage_count,
                indexed_count,
                orphaned_count,
                mode = %repair.mode(),
                "Orphaned memories at startup; orphan repair is not on, so they wait for a maintenance repair"
            );
        } else if orphaned_count > 0 && !migrating {
            tracing::warn!(
                storage_count = storage_count,
                indexed_count = indexed_count,
                orphaned_count = orphaned_count,
                "Detected orphaned memories at startup - initiating auto-repair"
            );

            // Get all memories from storage
            if let Ok(all_memories) = primary_store.get_all() {
                let indexed_ids = retriever.get_indexed_memory_ids();
                let mut repaired = 0;
                let mut failed = 0;

                for memory in all_memories {
                    if indexed_ids.contains(&memory.id) {
                        continue; // Already indexed
                    }

                    let boundary =
                        repair.at_boundary(orphan_repair::RepairTrigger::Automatic, || {
                            if repaired > 0 {
                                if let Err(e) = retriever.save() {
                                    tracing::error!("Failed to persist repair progress: {}", e);
                                }
                            }
                        });
                    if boundary == orphan_repair::Boundary::Stop {
                        tracing::info!(
                            repaired,
                            failed,
                            "Orphan repair turned off; startup repair stopped"
                        );
                        break;
                    }

                    // Skip absurdly large memories (>1MB) - likely binary data or log dumps
                    // MiniLM only uses first ~512 tokens anyway, so this protects ONNX from hanging
                    const MAX_REPAIR_CONTENT_LEN: usize = 1_000_000;
                    if memory.experience.content.len() > MAX_REPAIR_CONTENT_LEN {
                        tracing::warn!(
                            memory_id = %memory.id.0,
                            content_len = memory.experience.content.len(),
                            "Skipping oversized memory during auto-repair (>1MB)"
                        );
                        failed += 1;
                        continue;
                    }

                    // Orphaned memory - try to index it
                    tracing::info!(memory_id = %memory.id.0, content_len = memory.experience.content.len(), "Attempting to repair orphaned memory...");
                    match retriever.index_memory(&memory) {
                        Ok(_) => {
                            repaired += 1;
                            // A repair killed before its final save would start over on the
                            // next boot, so progress is persisted as it goes.
                            const REPAIR_SAVE_EVERY: usize = 500;
                            if repaired % REPAIR_SAVE_EVERY == 0 {
                                if let Err(e) = retriever.save() {
                                    tracing::error!("Failed to persist repair progress: {}", e);
                                }
                            }
                            if repaired <= 10 || repaired % 100 == 0 {
                                tracing::info!(
                                    memory_id = %memory.id.0,
                                    progress = format!("{}/{}", repaired, orphaned_count),
                                    "Repaired orphaned memory"
                                );
                            }
                        }
                        // Queued for a vector in the index's space, not lost.
                        Err(e) if crate::memory::retrieval::is_space_mismatch(&e) => {}
                        Err(e) => {
                            failed += 1;
                            tracing::error!(
                                memory_id = %memory.id.0,
                                error = format!("{e:#}"),
                                "Failed to repair orphaned memory"
                            );
                        }
                    }
                }

                // Persist the repaired index
                if repaired > 0 {
                    if let Err(e) = retriever.save() {
                        tracing::error!("Failed to persist repaired index: {}", e);
                    } else {
                        tracing::info!(
                            repaired = repaired,
                            failed = failed,
                            final_indexed = retriever.len(),
                            "Startup repair complete - index persisted"
                        );
                    }
                }
            }
        } else if storage_count > 0 {
            tracing::info!(
                storage_count = storage_count,
                indexed_count = indexed_count,
                "All memories indexed - no repair needed"
            );
        }

        // Disable visualization logging for production performance
        let logger = Arc::new(RwLock::new(MemoryLogger::new(false)));

        // Load stats from storage to recover state after restart
        let storage_stats = primary_store.get_stats().unwrap_or_default();
        let initial_totals = StoredTotals {
            count: storage_stats.total_count,
            importance_sum: f64::from(storage_stats.importance_sum),
            since_reconcile_began: None,
        };
        let initial_stats = {
            let vector_count = retriever.len();
            MemoryStats {
                total_memories: storage_stats.total_count,
                working_memory_count: 0, // Working memory is in-memory only, starts empty
                session_memory_count: 0, // Session memory is in-memory only, starts empty
                long_term_memory_count: storage_stats.total_count,
                vector_index_count: vector_count,
                compressed_count: storage_stats.compressed_count,
                promotions_to_session: 0,  // Runtime counter, not persisted
                promotions_to_longterm: 0, // Runtime counter, not persisted
                total_retrievals: storage_stats.total_retrievals,
                average_importance: storage_stats.average_importance,
                graph_nodes: 0, // Loaded separately from GraphMemory
                graph_edges: 0, // Loaded separately from GraphMemory
            }
        };

        // SHO-f0e7: Create semantic fact store using the same DB as long-term memory
        // Facts use "facts:" prefix to avoid key collisions with episodic memories
        let fact_store = Arc::new(facts::SemanticFactStore::with_store(
            primary_store.default_key_value_store(),
        ));

        // SHO-118: Create lineage graph for causal memory tracking
        // Lineage uses "lineage:" prefix for edges and branches
        let lineage_graph = Arc::new(lineage::LineageGraph::with_store(
            primary_store.default_key_value_store(),
        ));

        // Initialize hybrid search engine (BM25 + Vector + RRF + Reranking)
        //
        // The BM25 index is supplied by the caller — either opened by
        // `MemorySystem::with_storage` from `{storage_path}/bm25_projection_index`
        // (standalone / test mode) or threaded in from the per-tenant
        // `Arc<BM25Index>` owned by `MultiUserMemoryManager` (server mode,
        // shared with the `Bm25Projection` driven off the intent log).
        // The retrieval engine never opens a second on-disk index — the
        // projection-owned directory is the single source of truth.
        let hybrid_search_config = hybrid_search::HybridSearchConfig::default();
        #[cfg(feature = "multi-tenant")]
        let default_collective_weights = (
            hybrid_search_config.bm25_weight,
            hybrid_search_config.vector_weight,
            hybrid_search_config.graph_weight,
        );
        let hybrid_search_engine = hybrid_search::HybridSearchEngine::with_bm25_index(
            bm25_index,
            embedder.clone(),
            hybrid_search_config,
        );

        // Shared runtime dials: seed from env once, overlay any persisted (runtime-set)
        // value, attach to the search engine so its retrieval overrides take effect, and
        // store the same handle on MemorySystem.
        let cognitive_dials_arc =
            Arc::new(parking_lot::RwLock::new(dials::CognitiveDials::from_env()));
        if let Ok(Some(bytes)) = primary_store
            .key_value_store()
            .get_bytes(dials::COGNITIVE_DIALS_KEY)
        {
            match serde_json::from_slice::<dials::CognitiveDials>(&bytes) {
                Ok(persisted) => *cognitive_dials_arc.write() = persisted.sanitized(),
                Err(e) => tracing::warn!("ignoring corrupt persisted cognitive dials: {e}"),
            }
        }
        hybrid_search_engine.attach_dials(cognitive_dials_arc.clone());
        {
            let mut d = cognitive_dials_arc.write();
            Self::apply_rerank_model_dial(&hybrid_search_engine, &mut d);
        }

        #[cfg(feature = "multi-tenant")]
        if let Some(collective_dir) = config.collective_store_dir.as_ref() {
            if let Some((bm25, vector, graph, update_count)) =
                crate::extensions::maintenance::load_learned_weights(&storage_path)
            {
                hybrid_search_engine.set_learned_weight_state(hybrid_search::LearnedWeights {
                    bm25,
                    vector,
                    graph,
                    update_count,
                    ..Default::default()
                });
            } else if let Ok(store) =
                crate::extensions::collective_store::CollectiveStore::open(collective_dir)
            {
                let (default_bm25, default_vector, default_graph) = default_collective_weights;
                let (bm25, vector, graph) =
                    store.bootstrap_user_weights(default_bm25, default_vector, default_graph);
                hybrid_search_engine.set_learned_weight_state(hybrid_search::LearnedWeights {
                    bm25,
                    vector,
                    graph,
                    update_count: 0,
                    ..Default::default()
                });
            }
        }

        // BM25 corpus is rebuilt from the intent log by `Bm25Projection`
        // on `JournaledWriter` open (server mode) — no in-process
        // backfill required. Standalone / test code that wants a
        // pre-populated index must drive `index_memory` directly, just
        // as it would have via the previous backfill helper.

        // Initialize learning history store for persistent significant events
        // Uses the same DB as long-term memory with "learning:" prefix
        let learning_history = Arc::new(learning_history::LearningHistoryStore::with_store(
            primary_store.default_key_value_store(),
        ));

        // Initialize temporal fact store for multi-hop temporal reasoning
        // Uses the same DB with "temporal_facts:", "temporal_by_entity:", "temporal_by_event:" prefixes
        let temporal_fact_store = Arc::new(temporal_facts::TemporalFactStore::with_store(
            primary_store.default_key_value_store(),
        ));

        // SHO-106: Load persisted interference history from RocksDB
        let interference_detector = {
            let mut detector = replay::InterferenceDetector::new();
            match primary_store.load_all_interference_records() {
                Ok((history, total_events)) => {
                    if !history.is_empty() {
                        detector.load_history(history, total_events);
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "Failed to load interference history, starting fresh"
                    );
                }
            }
            Arc::new(RwLock::new(detector))
        };

        let cache_space = embedder.primary_space();
        Ok(Self {
            config: config.clone(),
            working_memory: Arc::new(RwLock::new(WorkingMemory::new(config.working_memory_size))),
            session_memory: Arc::new(RwLock::new(SessionMemory::new(
                config.session_memory_size_mb,
            ))),
            long_term_memory: primary_store.clone(),
            rocksdb_backup_db,
            #[cfg(feature = "storage-redb")]
            redb_backup_db: None,
            compressor: CompressionPipeline::new(),
            retriever,
            // LRU embedding caches: max 2,000 entries each (~3MB for 384-dim embeddings)
            query_cache: embedding_cache::EmbeddingCache::new(cache_space.clone(), 2_000),
            content_cache: embedding_cache::EmbeddingCache::new(cache_space, 2_000),
            stats: Arc::new(RwLock::new(initial_stats)),
            stored_totals: parking_lot::Mutex::new(initial_totals),
            logger,
            consolidation_events, // Use the shared buffer created earlier
            // SHO-105: Memory replay manager
            replay_manager: Arc::new(RwLock::new(replay::ReplayManager::new())),
            // SHO-106: Interference detector (loaded from RocksDB)
            interference_detector,
            // PIPE-2: Pattern detector for intelligent replay triggers
            pattern_detector: Arc::new(RwLock::new(pattern_detection::PatternDetector::new())),
            // SHO-f0e7: Semantic fact store
            fact_store,
            // SHO-118: Decision lineage graph
            lineage_graph,
            // Hybrid search engine (always enabled)
            hybrid_search: Arc::new(hybrid_search_engine),
            // Graph memory is optional - wire up with set_graph_memory() for entity relationships
            graph_memory: None,
            // Feedback store is optional - wire up with set_feedback_store() for momentum scoring (PIPE-9)
            feedback_store: None,
            owner_user_id: None,
            // External dimension scores (Sleight): initialized empty, populated via API push
            external_scores: Arc::new(parking_lot::RwLock::new(None)),
            // Persistent learning history for retrieval boosting
            learning_history,
            // Temporal fact store for multi-hop temporal reasoning
            temporal_fact_store,
            // Dirty flag for fact extraction: run on the first cycle, then when there is work
            fact_extraction_needed: std::sync::atomic::AtomicBool::new(true),
            // Wavelet session detection cache — recomputed when new memories arrive
            session_map_cache: parking_lot::Mutex::new(None),
            // FIX-R1: Reconsolidation shadow map — tracks labile memories
            reconsolidation_shadows: Arc::new(parking_lot::RwLock::new(
                std::collections::HashMap::new(),
            )),
            // CognitiveDials: runtime tuning surface (seeded from env above; the same
            // handle is attached to the hybrid-search engine so retrieval overrides
            // take effect). KV-persisted per-user override is wired separately.
            cognitive_dials: cognitive_dials_arc,
            // Signal attribution from most recent semantic retrieval
            last_signal_attributions: Arc::new(parking_lot::RwLock::new(
                std::collections::HashMap::new(),
            )),
            // R2 (LTR): per-user retrieval-trace store over this user's own KV CF.
            retrieval_trace_store: feedback::RetrievalTraceStore::with_kv(
                primary_store.key_value_store(),
            ),
            tag_source_store: tag_sources::TagSourceStore::with_kv(primary_store.key_value_store()),
            recall_event_store: recall_events::RecallEventStore::with_kv(
                primary_store.key_value_store(),
            ),
            embedding_backlog: embedding_backlog::EmbeddingBacklogStore::with_kv(
                primary_store.key_value_store(),
            ),
            space_registry_written: parking_lot::Mutex::new(None),
            embed_queue: parking_lot::Mutex::new(Default::default()),
            replica_spaces: parking_lot::Mutex::new(Default::default()),
            kept_census: parking_lot::Mutex::new(None),
            turn_successors: turn_successors::TurnSuccessorStore::with_kv(
                primary_store.key_value_store(),
            ),
            // R3a (F3): per-user persistent learned-weight store over this user's
            // own KV CF. Mirrors retrieval_trace_store. Pure persistence — the
            // weights are loaded on init (below) but NOT injected into scoring.
            learned_weights_store: {
                let store =
                    hybrid_search::LearnedWeightsStore::with_kv(primary_store.key_value_store());
                // Load on init to exercise the read path and surface any B12
                // fallback warning early. Intentionally discarded: R3a must not
                // feed learned weights into the scoring path (that is R3b).
                let _loaded_learned_weights = store.load();
                store
            },
            // M3: query-level metacognition readout (terminal; not fed to learner)
            last_query_metacognition: Arc::new(parking_lot::RwLock::new(None)),
            // E6: TCM drift state (encode-driven; empty until the first embed)
            tcm_context: Arc::new(parking_lot::RwLock::new(Vec::new())),
            // C1: per-user write-path serialization lock
            write_lock: write_gate::WriteGate::new(),
            turn_chain: dashmap::DashMap::new(),
            // Drift-adaptive abstention: 0 = use static constant
            calibrated_abstention_threshold: std::sync::atomic::AtomicU32::new(0),
            // R1 (J5): per-user prefetch side-state, freed on user eviction.
            prefetch_state: Arc::new(parking_lot::RwLock::new(
                prefetch_tick::PrefetchUserState::default(),
            )),
            spreading_path_credit: Arc::new(parking_lot::Mutex::new(Vec::new())),
            replica_readonly: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Follow `flag` for whether this store belongs to a read-only replica.
    pub fn share_replica_readonly(&mut self, flag: Arc<std::sync::atomic::AtomicBool>) {
        self.replica_readonly = flag;
    }

    /// [`recall_readonly`] for this store: also true while its instance follows a
    /// leader, and then even under [`with_recall_writes`].
    pub(crate) fn recall_readonly(&self) -> bool {
        self.replica_readonly
            .load(std::sync::atomic::Ordering::Acquire)
            || recall_readonly()
    }

    /// Wire up GraphMemory for entity relationships and spreading activation
    ///
    /// When GraphMemory is set, the remember() method will:
    /// 1. Extract entities from memory content
    /// 2. Add them to the knowledge graph
    /// 3. Create edges between co-occurring entities
    ///
    /// This enables spreading activation retrieval and Hebbian learning
    pub fn set_graph_memory(
        &mut self,
        graph: Arc<parking_lot::RwLock<crate::graph_memory::GraphMemory>>,
    ) {
        self.graph_memory = Some(graph);
    }

    /// Get reference to the optional graph memory
    pub fn graph_memory(
        &self,
    ) -> Option<&Arc<parking_lot::RwLock<crate::graph_memory::GraphMemory>>> {
        self.graph_memory.as_ref()
    }

    /// Age the knowledge-graph edges by `total_days` of simulated time, running
    /// [`GraphMemory::apply_decay_at`](crate::graph_memory::GraphMemory::apply_decay_at)
    /// every `cadence_hours`. Evaluation-only: lets the recall harness measure
    /// recall at a chosen edge age without waiting wall-clock days.
    ///
    /// Returns the total edges pruned across all steps; `Ok(0)` when no graph is
    /// configured.
    pub fn simulate_edge_aging(&self, total_days: f64, cadence_hours: i64) -> Result<usize> {
        let Some(graph) = self.graph_memory.as_ref() else {
            return Ok(0);
        };
        let cadence_hours = cadence_hours.max(1);
        let steps = ((total_days * 24.0) / cadence_hours as f64).ceil().max(0.0) as usize;
        let cadence = chrono::Duration::hours(cadence_hours);
        let mut now = chrono::Utc::now();
        let mut pruned_total = 0;
        // Each decay step resets last_activated, so one large jump would skip the per-step dynamics production has.
        for _ in 0..steps {
            now += cadence;
            pruned_total += graph.read().apply_decay_at(now)?.pruned_count;
        }
        Ok(pruned_total)
    }

    /// Set the feedback store for momentum-based scoring (PIPE-9)
    ///
    /// When set, retrieval automatically applies feedback momentum:
    /// - Positive momentum (frequently helpful) → boost score
    /// - Negative momentum (frequently ignored) → suppress score (up to 20%)
    ///
    /// This provides consistent feedback integration across all retrieval paths.
    pub fn set_feedback_store(&mut self, feedback: Arc<parking_lot::RwLock<FeedbackStore>>) {
        self.feedback_store = Some(feedback);
    }

    /// Record the tenant this system belongs to; a recall that names no user is then
    /// scoped to this one, as the HTTP handler scopes every recall.
    pub fn set_owner_user_id(&mut self, user_id: impl Into<String>) {
        self.owner_user_id = Some(user_id.into());
    }

    pub fn owner_user_id(&self) -> Option<&str> {
        self.owner_user_id.as_deref()
    }

    /// Get reference to the optional feedback store
    pub fn feedback_store(&self) -> Option<&Arc<parking_lot::RwLock<FeedbackStore>>> {
        self.feedback_store.as_ref()
    }

    /// Snapshot the current hybrid learned weights for collective aggregation/persistence.
    pub fn learned_weight_state(&self) -> hybrid_search::LearnedWeights {
        self.hybrid_search.learned_weight_state()
    }

    /// Update External dimension scores (Sleight) (called via API push from Sleight).
    pub fn set_external_scores(&self, scores: types::ExternalDimensionScores) {
        *self.external_scores.write() = Some(scores);
    }

    /// Load the configured cross-encoder now and score one pair through it, returning the
    /// model's id. `None` when no reranker is configured. An error means reranking would fall
    /// back to bi-encoder scores.
    pub fn probe_cross_encoder(&self) -> Option<Result<String>> {
        self.hybrid_search.reranker().map(|r| r.probe())
    }

    /// Point the reranker at the model the `rerank_model` dial names (`None`: the
    /// process-wide choice). When the model cannot be built the dial is cleared in `dials`
    /// before it is stored or reported, so `GET /api/dials` never names a model that is
    /// not reranking. Without a reranker (`use_reranking` off in config) the dial is kept
    /// and has nothing to act on.
    fn apply_rerank_model_dial(
        hybrid_search: &HybridSearchEngine,
        dials: &mut dials::CognitiveDials,
    ) {
        let Some(reranker) = hybrid_search.reranker() else {
            return;
        };
        if let Err(e) = reranker.select_model(dials.rerank_model.as_deref()) {
            tracing::warn!(
                "rerank_model dial {:?} not applied, keeping {}: {e:#}",
                dials.rerank_model,
                reranker.model_id()
            );
            dials.rerank_model = None;
        }
    }

    /// Snapshot the current cognitive dials (cheap clone under read lock).
    pub fn cognitive_dials(&self) -> dials::CognitiveDials {
        self.cognitive_dials.read().clone()
    }

    /// Replace the cognitive dials at runtime (sanitizes ranges + stamps `updated_at`)
    /// and persist them so the value survives a restart. Called via `/api/dials` PUT and
    /// by automated tuners. Persistence is best-effort: a KV failure is logged, not
    /// fatal (the in-memory dials still update).
    pub fn set_cognitive_dials(&self, new_dials: dials::CognitiveDials) {
        let mut d = new_dials.sanitized();
        d.updated_at = Some(chrono::Utc::now());
        Self::apply_rerank_model_dial(&self.hybrid_search, &mut d);
        match serde_json::to_vec(&d) {
            Ok(bytes) => {
                if let Err(e) = self
                    .long_term_memory
                    .key_value_store()
                    .put_bytes(dials::COGNITIVE_DIALS_KEY, &bytes)
                {
                    tracing::warn!("failed to persist cognitive dials: {e}");
                }
            }
            Err(e) => tracing::warn!("failed to serialize cognitive dials: {e}"),
        }
        *self.cognitive_dials.write() = d;
    }

    /// Get current External dimension scores (Sleight) (read during Layer 5 scoring).
    /// Returns None if Sleight hasn't pushed scores or they're stale.
    pub fn external_aggregate_score(&self) -> Option<f32> {
        let guard = self.external_scores.read();
        guard
            .as_ref()
            .and_then(|s: &types::ExternalDimensionScores| {
                if s.is_stale() {
                    None
                } else {
                    let agg = s.aggregate();
                    if (agg - 1.0).abs() < f32::EPSILON {
                        None // neutral = no external evaluator data
                    } else {
                        Some(agg)
                    }
                }
            })
    }

    /// Get signal attributions from the most recent semantic retrieval.
    ///
    /// Returns a snapshot of the attribution map. Each entry maps a MemoryId to
    /// the scoring signals that contributed to its ranking. Useful for retrieval
    /// diagnostics and adaptive weight learning.
    pub fn last_signal_attributions(
        &self,
    ) -> std::collections::HashMap<MemoryId, types::SignalAttribution> {
        self.last_signal_attributions.read().clone()
    }

    /// Get the query-level metacognition (M3) from the most recent semantic
    /// retrieval. A terminal feeling-of-knowing readout; advisory only, never
    /// fed back into scoring or weight learning.
    pub fn last_query_metacognition(&self) -> Option<types::QueryMetacognition> {
        self.last_query_metacognition.read().clone()
    }

    /// Get signal attribution for a specific memory from the most recent retrieval.
    pub fn signal_attribution_for(&self, id: &MemoryId) -> Option<types::SignalAttribution> {
        self.last_signal_attributions.read().get(id).cloned()
    }

    /// R2 (LTR): read-only handle on the per-user retrieval-trace store. Exposed
    /// so callers (and the shadow-invariant test) can inspect captured PENDING /
    /// graduated TRAINING rows. The store is a side-channel — reading it here can
    /// never influence scoring or retrieval.
    pub fn retrieval_trace_store(&self) -> &feedback::RetrievalTraceStore {
        &self.retrieval_trace_store
    }

    pub fn tag_source_store(&self) -> &tag_sources::TagSourceStore {
        &self.tag_source_store
    }

    pub fn recall_event_store(&self) -> &recall_events::RecallEventStore {
        &self.recall_event_store
    }

    /// R3a (F3): read-only handle on the per-user persistent learned-weight
    /// store. Exposed so a future R3b (and tests) can load/save the vector. This
    /// store is pure persistence side-state — accessing it here never influences
    /// scoring or retrieval in this step.
    pub fn learned_weights_store(&self) -> &hybrid_search::LearnedWeightsStore {
        &self.learned_weights_store
    }

    /// Store a new memory with an explicit ID.
    ///
    /// Used by MIF import to preserve original UUIDs. Stores the memory with
    /// embedding generation and vector indexing, but skips graph entity extraction
    /// (imported memories already have their entity relationships established).
    pub fn remember_with_id(
        &self,
        memory_id: MemoryId,
        mut experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<MemoryId> {
        let importance = self.calculate_importance(&experience);

        // Imported vectors in another space are kept beside the memory, never compared as its
        // own; the slot they leave is filled below in this corpus's space.
        self.stamp_supplied_vectors(&mut experience);

        // Generate embedding if not provided
        if experience.embeddings.is_none() {
            match self.embed_primary_cached(&experience.content) {
                Ok((embedding, space)) => experience.set_primary_vector(embedding, space),
                Err(e) => {
                    tracing::warn!("Failed to embed imported memory {}: {e}", memory_id.0);
                    if let Err(record_err) = self.embedding_backlog.record(
                        &memory_id,
                        embedding_backlog::EnqueueReason::EmbedFailed,
                        Some(&e.to_string()),
                    ) {
                        tracing::error!(
                            "embedding backlog: could not record {}: {record_err}",
                            memory_id.0
                        );
                    }
                }
            }
        }

        // Generate secondary embedding if dual-embedder is active
        if experience.embeddings_secondary.is_none() && self.embedder().has_secondary() {
            if let Ok(Some(secondary)) = self.embedder().encode_secondary(&experience.content) {
                if let Some(space) = self.embedder().secondary_space_for(&secondary) {
                    experience.set_secondary_vector(secondary, space);
                }
            }
        }

        let memory = Arc::new(Memory::new(
            memory_id.clone(),
            experience,
            importance,
            None,
            None,
            None,
            created_at,
        ));

        // An import may re-supply an id already stored; that replaces a record, it does not
        // add one.
        let replaced = self
            .long_term_memory
            .get_memory(&memory_id)
            .ok()
            .flatten()
            .filter(|previous| !previous.is_forgotten());
        self.long_term_memory.store(&memory)?;
        match replaced {
            Some(previous) => {
                self.note_importance_change(previous.importance(), memory.importance())
            }
            None => self.note_stored(memory.importance()),
        }
        self.logger.write().log_created(&memory, "import");

        self.working_memory
            .write()
            .add_shared(Arc::clone(&memory))?;

        if let Err(e) = self.retriever.index_memory(&memory) {
            self.note_index_failure(&memory.id, &e, "imported memory");
        }

        Ok(memory_id)
    }

    /// Store a new memory (full synchronous path: embedding + vector indexing + interference).
    /// Thread-safe: uses interior mutability for all internal state.
    /// If `created_at` is None, uses current time (Utc::now()).
    pub fn remember(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<MemoryId> {
        self.remember_detailed(experience, created_at)
            .map(|outcome| outcome.id)
    }

    /// [`Self::remember`], reporting whether the content already existed and what a merge
    /// added to it.
    pub fn remember_detailed(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<RememberOutcome> {
        self.remember_impl(experience, created_at, None, false, Bm25Sync::Direct)
    }

    /// [`Self::remember_detailed`] for a caller that journals the write: the
    /// caller MUST journal an `IntentPayload::Remember` for the returned id,
    /// whose BM25 projection indexes it. Nothing is written to BM25 here.
    pub fn remember_detailed_journaled(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<RememberOutcome> {
        self.remember_impl(experience, created_at, None, false, Bm25Sync::Journaled)
    }

    /// Store a new memory WITHOUT embedding generation or vector indexing (fast path).
    ///
    /// Returns in ~10ms instead of 150-250ms. The memory is immediately searchable
    /// via BM25 keyword search. Call `embed_and_index()` afterward (e.g. from a
    /// background task) to generate the embedding, update the vector index, and run
    /// interference detection.
    pub fn remember_deferred(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        external_id: Option<String>,
    ) -> Result<MemoryId> {
        self.remember_deferred_detailed(experience, created_at, external_id)
            .map(|outcome| outcome.id)
    }

    /// [`Self::remember_deferred`], reporting whether a merge happened.
    pub fn remember_deferred_detailed(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        external_id: Option<String>,
    ) -> Result<RememberOutcome> {
        self.remember_impl(experience, created_at, external_id, true, Bm25Sync::Direct)
    }

    /// [`Self::remember_deferred_detailed`] for a caller that journals the
    /// write: the caller MUST journal an `IntentPayload::Remember` for the
    /// returned id, whose BM25 projection indexes it.
    pub fn remember_deferred_detailed_journaled(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        external_id: Option<String>,
    ) -> Result<RememberOutcome> {
        self.remember_impl(
            experience,
            created_at,
            external_id,
            true,
            Bm25Sync::Journaled,
        )
    }

    /// Internal implementation shared by `remember()` and `remember_deferred()`.
    ///
    /// When `defer_embedding` is true, skips:
    /// - ONNX embedding generation (80-150ms)
    /// - Vector index insertion (depends on embedding + additional ONNX for chunks)
    /// - Interference detection (depends on embedding)
    fn remember_impl(
        &self,
        mut experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        external_id: Option<String>,
        defer_embedding: bool,
        bm25: Bm25Sync,
    ) -> Result<RememberOutcome> {
        // C1: serialize the per-user write path. Every writer (HTTP ingest,
        // WebSocket streaming, hooks) funnels through remember_impl, so holding
        // this lock for the create critical section (store + working_memory +
        // index + BM25) prevents interleaved partial writes / concurrent loss.
        // Released before the deferred embed_and_index background task runs.
        let _write_guard = self.write_lock.enter()?;

        // W3.2d: migrate any flat robotics/decision fields into the W3 facets
        // so new memories carry both representations through the transition.
        // No-op when no flat fields are populated.
        experience.migrate_robotics_to_facets();

        // IDEMPOTENCY (issue #109): identical content already stored is not stored again;
        // the duplicate's enrichment is merged into it and its id returned. Catches every
        // duplication path: timeout retries, auto_ingest and manual re-remembers.
        if let Some(existing_id) = self
            .long_term_memory
            .get_by_content_hash(&experience.content)
        {
            return self.merge_into_existing(existing_id, &experience, bm25);
        }

        let memory_id = MemoryId(Uuid::new_v4());

        // Calculate importance
        let importance = self.calculate_importance(&experience);

        // Conversation turns are indexed with their date and the turn they follow
        // (index_text). The prior turn is resolved once here, before the experience
        // moves into the record, and the episode links the writer left out are
        // derived into it while the user's write lock still orders the chain.
        let turn_at = created_at.unwrap_or_else(chrono::Utc::now);
        let prior = self.derive_turn_links(&mut experience, turn_at);
        let turn = self.turn_index_text(&experience, turn_at, prior.as_ref());
        let embed_input: std::borrow::Cow<'_, str> = match &turn {
            Some(turn) if self.cognitive_dials.read().turn_context_embedding_enabled() => {
                std::borrow::Cow::Owned(turn.embedding.clone())
            }
            _ => std::borrow::Cow::Borrowed(experience.content.as_str()),
        };

        // PERFORMANCE: Content embedding cache (80ms → <1μs for repeated content)
        // If experience doesn't have embeddings, check cache or generate.
        // Skipped when defer_embedding=true — handled by embed_and_index() later.
        if !defer_embedding && experience.embeddings.is_none() {
            match self.embed_primary_cached(&embed_input) {
                Ok((embedding, space)) => experience.set_primary_vector(embedding, space),
                Err(e) => {
                    tracing::warn!("Failed to generate embedding: {}", e);
                    // The write goes ahead without a vector; the backlog drain supplies one.
                    if let Err(record_err) = self.embedding_backlog.record(
                        &memory_id,
                        embedding_backlog::EnqueueReason::EmbedFailed,
                        Some(&e.to_string()),
                    ) {
                        tracing::error!(
                            "embedding backlog: could not record {}: {record_err}",
                            memory_id.0
                        );
                    }
                }
            }
        }
        self.stamp_supplied_vectors(&mut experience);

        // TEMPORAL EXTRACTION: Extract dates from content for temporal filtering
        // Based on TEMPR approach (Hindsight paper achieving 89.6% on LoCoMo)
        if experience.temporal_refs.is_empty() {
            let temporal = crate::memory::query_parser::extract_temporal_refs_at(
                &experience.content,
                created_at.unwrap_or_else(chrono::Utc::now),
            );
            for temp_ref in temporal.refs {
                experience.temporal_refs.push(temp_ref.date.to_string());
            }
        }

        // Create memory entry (zero-copy with Arc)
        // CRITICAL: Move experience instead of clone to avoid 2-10KB allocation
        let mut memory = match external_id {
            Some(eid) => Memory::new_with_external_id(
                memory_id.clone(),
                experience,
                importance,
                eid,
                None, // agent_id
                None, // run_id
                None, // actor_id
                created_at,
            ),
            None => Memory::new(
                memory_id.clone(),
                experience,
                importance,
                None, // agent_id
                None, // run_id
                None, // actor_id
                created_at,
            ),
        };
        self.snapshot_inline_context_drift(&mut memory, defer_embedding);
        let memory = Arc::new(memory);

        // FIX-R2: Compute elaboration score at encoding time.
        // Measures how contextualized this memory is (S-rep=0.0 vs C-rep=1.0).
        // Reference: Ehlers & Clark (2000) — poor elaboration → pathological intrusions.
        memory.set_elaboration_score(Self::compute_elaboration_score(&memory));

        // CRITICAL: Persist to storage before the in-memory tiers, so retrieval can
        // always fetch the memory. The vector mapping is written in the same commit.
        // When defer_embedding=true, vector indexing is skipped — embed_and_index()
        // handles it later; BM25 keyword search (below) provides immediate
        // searchability regardless.
        let vector_indexing = self.store_new_memory(&memory, defer_embedding)?;

        // Log creation
        self.logger.write().log_created(&memory, "working");

        // Add to working memory (cheap Arc clone, not full Memory clone)
        self.working_memory
            .write()
            .add_shared(Arc::clone(&memory))?;

        let indexed = match vector_indexing {
            VectorIndexing::Indexed => true,
            VectorIndexing::Deferred => {
                // A journaled caller queues the memory once its frame is journaled, so a
                // write-gate absorption the drain finds is journaled after it.
                if matches!(bm25, Bm25Sync::Direct) {
                    self.enqueue_embedding(&memory.id);
                }
                false
            }
            VectorIndexing::Failed(e) => {
                self.note_index_failure(&memory.id, &e, "memory");
                false
            }
        };

        // NOTE: Graph processing (entities + co-occurrence edges) is handled by
        // process_experience_into_graph() at the handler layer (remember.rs, recall.rs).
        // That path creates richer EpisodicNodes with temporal context and does proper
        // entity embedding for concept-level dedup. Doing it here too would cause
        // double entity inserts and inflated mention_counts.

        self.bm25_index_direct(&memory, bm25);
        self.record_turn_chain(&memory);
        self.record_turn_successor(&memory);

        // PIPE-2: Register memory for pattern-triggered replay
        // Tracks entity co-occurrence, salience spikes, and temporal clusters
        {
            let arousal = memory
                .experience
                .context
                .as_ref()
                .map(|c| c.emotional.arousal)
                .unwrap_or(0.3);

            let pattern_memory = pattern_detection::PatternMemory {
                id: memory.id.0.to_string(),
                content_preview: memory.experience.content.chars().take(100).collect(),
                entities: memory.experience.entities.clone(),
                importance,
                arousal,
                created_at: memory.created_at,
                embedding_hash: memory.experience.embeddings.as_ref().map(|e| {
                    e.iter()
                        .fold(0u64, |acc, &x| acc.wrapping_add(x.to_bits() as u64))
                }),
                session_id: memory
                    .experience
                    .context
                    .as_ref()
                    .and_then(|c| c.episode.episode_id.clone()),
                memory_type: format!("{:?}", memory.experience.experience_type),
            };

            let mut detector = self.pattern_detector.write();
            detector.register_memory(pattern_memory.clone());

            // Check for immediate salience spike (high-importance memory)
            if let Some(trigger) = detector.check_salience_spike(&pattern_memory) {
                tracing::debug!(
                    "Salience spike detected for memory {}: {}",
                    memory.id.0,
                    trigger.description()
                );
                // Record event for introspection
                self.record_consolidation_event(
                    introspection::ConsolidationEvent::PatternDetected {
                        trigger_type: trigger.trigger_type_name().to_string(),
                        description: trigger.description(),
                        memory_ids: trigger.memory_ids(),
                        timestamp: chrono::Utc::now(),
                    },
                );
            }
        }

        // SHO-106: Check for interference with existing memories
        // Find similar memories and apply retroactive/proactive interference.
        // Skipped when defer_embedding=true — embed_and_index() runs this later.
        if !defer_embedding {
            if let Some(embedding) = &memory.experience.embeddings {
                // Search for similar memories (excluding the new one)
                if let Ok(similar_ids) =
                    self.retriever
                        .search_by_embedding(embedding, 5, Some(&memory.id))
                {
                    if !similar_ids.is_empty() {
                        // Collect similar memory data for interference check
                        let similar_memories: Vec<_> = similar_ids
                            .iter()
                            .filter_map(|(id, similarity)| {
                                self.retriever.get_from_storage(id).ok().map(|m| {
                                    (
                                        id.0.to_string(),
                                        // Interference's bars are MiniLM-tuned; read on that scale.
                                        crate::similarity::scale::to_reference(*similarity),
                                        m.importance(),
                                        m.created_at,
                                        m.experience.content.chars().take(50).collect::<String>(),
                                    )
                                })
                            })
                            .collect();

                        if !similar_memories.is_empty() {
                            let interference_result =
                                self.interference_detector.write().check_interference(
                                    &memory.id.0.to_string(),
                                    importance,
                                    memory.created_at,
                                    &similar_memories,
                                    WritePath::Synchronous,
                                );

                            // Apply retroactive interference (weaken old memories)
                            for (old_id, _similarity, decay_amount) in
                                &interference_result.retroactive_targets
                            {
                                if let Ok(old_uuid) = uuid::Uuid::parse_str(old_id) {
                                    if let Ok(old_memory) =
                                        self.long_term_memory.get(&MemoryId(old_uuid))
                                    {
                                        let before = old_memory.importance();
                                        old_memory.decay_importance(*decay_amount);
                                        match self.long_term_memory.update(&old_memory) {
                                            Ok(()) if !old_memory.is_forgotten() => self
                                                .note_importance_change(
                                                    before,
                                                    old_memory.importance(),
                                                ),
                                            Ok(()) => {}
                                            Err(e) => tracing::debug!(
                                                "Failed to persist retroactive decay: {e}"
                                            ),
                                        }
                                    }
                                } else {
                                    tracing::warn!(
                                        "Skipping retroactive decay: malformed UUID '{old_id}'"
                                    );
                                }
                            }

                            // Apply proactive interference (reduce new memory importance)
                            if interference_result.proactive_decay > 0.0 {
                                memory.decay_importance(interference_result.proactive_decay);
                                if let Err(e) = self.long_term_memory.update(&memory) {
                                    tracing::debug!("Failed to persist proactive decay: {e}");
                                }
                            }

                            // Record interference events
                            for event in &interference_result.events {
                                self.record_consolidation_event(event.clone());
                            }

                            // Handle duplicates: suppress the near-duplicate to near-zero importance
                            // so it decays naturally. We can't delete it here because callers
                            // expect the returned MemoryId to be retrievable.
                            if interference_result.is_duplicate {
                                tracing::info!(
                                    memory_id = %memory.id.0,
                                    "Near-duplicate detected (≥0.95 cosine), suppressing importance"
                                );
                                // Heavy decay: drop to ~1% importance so natural decay removes it
                                memory.decay_importance(0.99);
                                if let Err(e) = self.long_term_memory.update(&memory) {
                                    tracing::debug!("Failed to suppress duplicate importance: {e}");
                                }
                            }

                            // Persist affected interference records to RocksDB
                            {
                                let detector = self.interference_detector.read();
                                let affected_ids = detector.get_affected_ids_from_check(
                                    &memory.id.0.to_string(),
                                    &interference_result,
                                );
                                for (id, records) in detector.get_records_for_ids(&affected_ids) {
                                    if let Err(e) =
                                        self.long_term_memory.save_interference_records(id, records)
                                    {
                                        tracing::debug!(
                                            "Failed to persist interference records: {e}"
                                        );
                                    }
                                }
                                let (total_events, _) = detector.stats();
                                if let Err(e) = self
                                    .long_term_memory
                                    .save_interference_event_count(total_events)
                                {
                                    tracing::debug!(
                                        "Failed to persist interference event count: {e}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        } // end if !defer_embedding (interference)

        // If important enough, prepare for session storage
        let added_to_session = if importance > self.config.importance_threshold {
            self.session_memory
                .write()
                .add_shared(Arc::clone(&memory))?;
            self.logger.write().log_created(&memory, "session");
            true
        } else {
            false
        };

        // Update stats - track all tier counts accurately
        {
            let mut stats = self.stats.write();
            stats.total_memories += 1;
            stats.long_term_memory_count += 1; // Always stored to long-term first
            stats.working_memory_count += 1;
            if added_to_session {
                stats.session_memory_count += 1;
            }
            if indexed {
                stats.vector_index_count += 1;
            }
        }
        self.note_stored(memory.importance());

        // Tier promotion only: compression reads the store and runs from maintenance.
        self.consolidate_if_needed()?;

        self.bm25_commit_direct(bm25);

        // Signal that fact extraction should run on next maintenance cycle
        self.fact_extraction_needed
            .store(true, std::sync::atomic::Ordering::Relaxed);

        Ok(RememberOutcome::created(memory_id))
    }

    /// Index `memory` in BM25 unless the write is journaled, in which case the
    /// intent log's BM25 projection indexes it from the journaled snapshot.
    fn bm25_index_direct(&self, memory: &Memory, bm25: Bm25Sync) {
        if bm25 == Bm25Sync::Journaled {
            return;
        }
        if let Err(e) = self.bm25_index_record(memory) {
            tracing::warn!("Failed to index memory {} in BM25: {}", memory.id.0, e);
        }
    }

    /// Write `memory`'s BM25 document: its contextualised text when it has one (the same
    /// text the journaled projection derives through [`Self::bm25_document_source`]),
    /// else its own content, tags and entities.
    fn bm25_index_record(&self, memory: &Memory) -> Result<()> {
        let turn = stored_turn_text(
            self.long_term_memory.as_ref(),
            &self.cognitive_dials,
            memory,
        );
        let (content, entities) = match &turn {
            Some(turn) => (turn.bm25_content.as_str(), turn.bm25_entities.as_slice()),
            None => (
                memory.experience.content.as_str(),
                memory.experience.entities.as_slice(),
            ),
        };
        self.hybrid_search
            .index_memory(&memory.id, content, &memory.experience.tags, entities)
    }

    /// The source this tenant's journaled BM25 projection reads contextualised text from.
    /// It holds the store weakly, so an evicted tenant's store still closes.
    pub fn bm25_document_source(&self) -> Arc<dyn Bm25DocumentSource> {
        Arc::new(StoredTurnText {
            store: Arc::downgrade(&self.long_term_memory),
            dials: Arc::clone(&self.cognitive_dials),
        })
    }

    /// Record `memory` as the successor of the turn its `preceding_memory_id` names.
    /// Derived from the record alone, so a follower applying replicated snapshots builds
    /// the same index as the leader that resolved the prior turn.
    fn record_turn_successor(&self, memory: &Memory) {
        if !index_text::applies(&memory.experience) {
            return;
        }
        let Some(prior) = index_text::preceding_memory_id(&memory.experience) else {
            return;
        };
        // The memory is stored either way; a missing row only costs this turn its place
        // in neighbour expansion, so the write is not allowed to fail the call.
        if let Err(e) = self.turn_successors.record(&prior, &memory.id) {
            tracing::warn!("Failed to record turn successor {}: {e:#}", memory.id.0);
        }
    }

    /// Remove `memory_id` from BM25 unless the caller journals a `Forget` for it.
    fn bm25_remove_direct(&self, memory_id: &MemoryId, bm25: Bm25Sync) {
        if bm25 == Bm25Sync::Journaled {
            return;
        }
        if let Err(e) = self.hybrid_search.remove_memory(memory_id) {
            tracing::warn!(
                memory_id = %memory_id.0,
                error = %e,
                "Failed to remove memory from BM25 index"
            );
        }
    }

    /// Commit direct BM25 writes so they are searchable at once. A journaled
    /// write leaves committing to the projection's batch and to the
    /// `commit_pending` a search runs first.
    fn bm25_commit_direct(&self, bm25: Bm25Sync) {
        if bm25 == Bm25Sync::Journaled {
            return;
        }
        if let Err(e) = self.hybrid_search.commit_and_reload() {
            tracing::warn!("Failed to commit/reload BM25 index: {}", e);
        }
    }

    /// Folds a content-identical duplicate's enrichment into the stored memory.
    ///
    /// A duplicate that adds nothing, the common timeout retry, writes nothing. Otherwise the
    /// stored record and its secondary indices are rewritten (the merge only adds, so an index
    /// key can only be gained), BM25 is refreshed when tags or entities grew, and cached
    /// working and session copies are replaced. The vector index is left alone: identical
    /// content has an identical embedding. Importance can rise with the merged signals, never
    /// fall. `id`, `created_at`, `tier` and the other identity fields are outside the
    /// experience and cannot change.
    fn merge_into_existing(
        &self,
        existing_id: MemoryId,
        incoming: &Experience,
        bm25: Bm25Sync,
    ) -> Result<RememberOutcome> {
        let mut existing = match self.long_term_memory.get(&existing_id) {
            Ok(memory) => memory,
            Err(e) => {
                tracing::debug!(
                    existing_id = %existing_id.0,
                    "Content dedup: the existing memory vanished before the merge ({e})"
                );
                return Ok(RememberOutcome::deduped(
                    existing_id,
                    EnrichmentDelta::default(),
                    None,
                ));
            }
        };

        let delta = existing.experience.merge_enrichment_from(incoming);
        if delta.is_empty() {
            tracing::debug!(
                existing_id = %existing_id.0,
                "Content dedup: identical duplicate, nothing to merge"
            );
            return Ok(RememberOutcome::deduped(existing_id, delta, None));
        }

        let before = existing.importance();
        let enriched = self.calculate_importance(&existing.experience);
        if enriched > before {
            existing.set_importance(enriched);
        }
        self.long_term_memory.update(&existing)?;
        if !existing.is_forgotten() {
            self.note_importance_change(before, existing.importance());
        }

        if !delta.entities_added.is_empty() || !delta.tags_added.is_empty() {
            self.bm25_index_direct(&existing, bm25);
            self.bm25_commit_direct(bm25);
        }

        let shared = Arc::new(existing.clone());
        {
            let mut working = self.working_memory.write();
            if working.contains(&existing_id) {
                working.remove(&existing_id)?;
                working.add_shared(Arc::clone(&shared))?;
            }
        }
        {
            let mut session = self.session_memory.write();
            if session.contains(&existing_id) {
                session.remove(&existing_id)?;
                session.add_shared(Arc::clone(&shared))?;
            }
        }

        // New entities mean new fact candidates.
        self.fact_extraction_needed
            .store(true, std::sync::atomic::Ordering::Relaxed);

        tracing::info!(
            existing_id = %existing_id.0,
            entities_added = delta.entities_added.len(),
            fields_filled = ?delta.fields_filled,
            "Content dedup: merged enrichment into existing memory"
        );
        Ok(RememberOutcome::deduped(
            existing_id,
            delta,
            Some(existing.experience),
        ))
    }

    /// A write that embeds inline is an encode too; without this only the deferred path's
    /// memories carried a drift snapshot, and `episode_tcm` read nothing on a sync-written store.
    fn snapshot_inline_context_drift(&self, memory: &mut Memory, defer_embedding: bool) {
        if defer_embedding {
            return;
        }
        if let Some(embedding) = memory.experience.embeddings.as_deref() {
            memory.when.context_drift = self.update_tcm_context(embedding);
        }
    }

    /// Update the per-user TCM drift state (E6) from a memory's embedding and
    /// return the current snapshot. ENCODE-DRIVEN ONLY — never called from the
    /// retrieval path, so the drifting context cannot self-confirm toward what
    /// gets retrieved. A deterministic bucket-projection reduces the embedding to
    /// `D` dims; the state is an exponential drift (`RHO`) of those projections,
    /// L2-normalized so retrieval can read graded contiguity as a cosine.
    fn update_tcm_context(&self, emb: &[f32]) -> Vec<f32> {
        const RHO: f32 = 0.9;
        let proj = tcm_projection(emb);
        let mut c = self.tcm_context.write();
        if c.len() != TCM_DIMS {
            // First encode (or a dimension change): seed the drift state.
            *c = proj;
        } else {
            for k in 0..TCM_DIMS {
                c[k] = RHO * c[k] + (1.0 - RHO) * proj[k];
            }
            let cn = c.iter().map(|x| x * x).sum::<f32>().sqrt();
            if cn > 1e-6 {
                for x in c.iter_mut() {
                    *x /= cn;
                }
            }
        }
        c.clone()
    }

    /// R3: compute the conjunctive binding (EngramBinding) from an engram's
    /// W-facets — previously dead scaffold (binding_strength 0.0, conjunctive_key
    /// None, present all-false). `present` mask from facet presence;
    /// `binding_strength` = (present_count - 1)/4 (gist-only 0.0 .. all-five-W
    /// bound 1.0); `conjunctive_key` = a stable FNV-1a hash over the present
    /// W-anchors (for dedup / reconsolidation targeting), only when >=2 W's bind.
    fn compute_engram_binding(
        memory: &crate::memory::types::Memory,
    ) -> crate::memory::facets::EngramBinding {
        let ctx = memory.experience.context.as_ref();
        let what = true; // every engram has content
        let when = memory.when.event_time.is_some();
        let (where_, who, why) = match ctx {
            Some(c) => (
                !c.place.places.is_empty() || !c.place.conceptual_anchors.is_empty(),
                !c.who.agents.is_empty(),
                !c.why.goal_stack.is_empty()
                    || !c.why.causes.is_empty()
                    || c.why.event_model.is_some(),
            ),
            None => (false, false, false),
        };
        let present = crate::memory::facets::WFacetMask {
            what,
            where_,
            when,
            who,
            why,
        };
        let present_count = [what, where_, when, who, why]
            .iter()
            .filter(|b| **b)
            .count();
        let binding_strength = (present_count as f32 - 1.0).max(0.0) / 4.0;
        let conjunctive_key = if present_count >= 2 {
            let when_bucket = memory.created_at.format("%Y-%m-%d").to_string();
            let where_anchor = ctx
                .and_then(|c| c.place.conceptual_anchors.first().cloned())
                .unwrap_or_default();
            let why_anchor = ctx
                .and_then(|c| c.why.event_model.clone())
                .unwrap_or_default();
            let who_count = ctx.map(|c| c.who.agents.len()).unwrap_or(0);
            let canonical = format!("{when_bucket}|{where_anchor}|{why_anchor}|who{who_count}");
            let mut h: u64 = 0xcbf29ce484222325;
            for b in canonical.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            Some(format!("{h:016x}"))
        } else {
            None
        };
        crate::memory::facets::EngramBinding {
            conjunctive_key,
            binding_strength,
            present,
        }
    }

    /// Resolve the turn a linked memory about to be stored follows and, under
    /// `turn_derivation`, write into it the episode links its writer left out (see
    /// [`index_text::thread_links`]), so the deferred embed path, the BM25 projection, a
    /// follower, a later re-index and the successor index all read them from the record.
    /// Returns the prior turn for [`Self::turn_index_text`]; `None` when the memory is not
    /// linked or both `turn_derivation` and `turn_context` are off.
    fn derive_turn_links(
        &self,
        experience: &mut Experience,
        created_at: chrono::DateTime<chrono::Utc>,
    ) -> Option<index_text::PriorTurn> {
        if !index_text::applies(experience) {
            return None;
        }
        let (derive, contextualise) = {
            let dials = self.cognitive_dials.read();
            (
                dials.turn_derivation_enabled(),
                dials.turn_context_enabled(),
            )
        };
        if !derive && !contextualise {
            return None;
        }
        let key = index_text::conversation_key(experience);
        let tail = key.as_deref().and_then(|key| self.chain_tail(key));
        let prior = self.resolve_prior_turn(experience, created_at, tail.as_ref());
        if derive {
            let derived = index_text::thread_links(
                experience,
                created_at,
                key.as_deref(),
                tail.as_ref(),
                prior.as_ref(),
            );
            for (field, stamped) in [
                ("episode_id", derived.episode_id),
                ("sequence_number", derived.sequence_number),
                ("preceding_memory_id", derived.preceding_memory_id),
            ] {
                if stamped {
                    crate::metrics::TURN_DERIVED_TOTAL
                        .with_label_values(&[field])
                        .inc();
                }
            }
        }
        prior
    }

    /// The index text for a linked memory about to be stored, carrying `prior`, the turn
    /// it follows. Returns `None` when `turn_context` is off or the memory is not linked:
    /// the indexes then see the bare content.
    fn turn_index_text(
        &self,
        experience: &Experience,
        created_at: chrono::DateTime<chrono::Utc>,
        prior: Option<&index_text::PriorTurn>,
    ) -> Option<index_text::TurnIndexText> {
        if !index_text::applies(experience) || !self.cognitive_dials.read().turn_context_enabled() {
            return None;
        }
        let source = prior.map_or("none", |prior| prior.source.label());
        crate::metrics::TURN_CONTEXT_TOTAL
            .with_label_values(&[source])
            .inc();
        Some(index_text::build(
            &experience.content,
            created_at,
            &experience.entities,
            prior,
        ))
    }

    /// The latest turn seen for a conversation key: the chain tail, or a working-memory
    /// scan after a restart.
    fn chain_tail(&self, key: &str) -> Option<index_text::ChainTail> {
        match self.turn_chain.get(key) {
            Some(tail) => Some(tail.clone()),
            None => self.scan_working_memory_for_tail(key),
        }
    }

    /// The turn `experience` follows: the writer's `preceding_memory_id` when it names a
    /// stored memory, else `tail`, its conversation's latest turn, when that falls within
    /// the session gap.
    fn resolve_prior_turn(
        &self,
        experience: &Experience,
        created_at: chrono::DateTime<chrono::Utc>,
        tail: Option<&index_text::ChainTail>,
    ) -> Option<index_text::PriorTurn> {
        if let Some(id) = index_text::preceding_memory_id(experience) {
            match self.long_term_memory.get(&id) {
                Ok(prior) => {
                    return Some(index_text::PriorTurn::from_memory(
                        &prior,
                        index_text::PriorSource::PrecedingId,
                    ));
                }
                Err(e) => {
                    tracing::debug!(
                        preceding_memory_id = %id.0,
                        "preceding memory not found; resolving the prior turn by conversation key: {e}"
                    );
                }
            }
        }
        let tail = tail?;
        if !index_text::chain_tail_precedes(
            tail,
            created_at,
            index_text::sequence_number_of(experience),
        ) {
            return None;
        }
        let prior = self.long_term_memory.get(&tail.id).ok()?;
        Some(index_text::PriorTurn::from_memory(
            &prior,
            index_text::PriorSource::ConversationKey,
        ))
    }

    /// Rebuild a conversation's chain tail from working memory (bounded by its
    /// capacity), for the first turn written after a restart.
    fn scan_working_memory_for_tail(&self, key: &str) -> Option<index_text::ChainTail> {
        let mut tail: Option<index_text::ChainTail> = None;
        for memory in self.working_memory.read().all_memories() {
            if !index_text::applies(&memory.experience)
                || index_text::conversation_key(&memory.experience).as_deref() != Some(key)
            {
                continue;
            }
            tail = Some(index_text::later_tail(
                tail.take(),
                index_text::ChainTail {
                    id: memory.id.clone(),
                    created_at: memory.created_at,
                    sequence_number: index_text::sequence_number_of(&memory.experience),
                },
            ));
        }
        if let Some(found) = &tail {
            self.turn_chain.insert(key.to_string(), found.clone());
        }
        tail
    }

    /// Make a just-stored conversation turn the tail of its conversation's chain.
    fn record_turn_chain(&self, memory: &Memory) {
        if !index_text::applies(&memory.experience) {
            return;
        }
        let Some(key) = index_text::conversation_key(&memory.experience) else {
            return;
        };
        let candidate = index_text::ChainTail {
            id: memory.id.clone(),
            created_at: memory.created_at,
            sequence_number: index_text::sequence_number_of(&memory.experience),
        };
        let mut entry = self
            .turn_chain
            .entry(key)
            .or_insert_with(|| candidate.clone());
        let kept = index_text::later_tail(Some(entry.clone()), candidate);
        *entry = kept;
    }

    /// The memory `id` names, if it is still live: held by a tier or the store, and not
    /// soft-forgotten.
    pub(crate) fn live_memory(&self, id: &MemoryId) -> Option<SharedMemory> {
        let found = self
            .working_memory
            .read()
            .get(id)
            .or_else(|| self.session_memory.read().get(id))
            .or_else(|| self.long_term_memory.get(id).ok().map(Arc::new));
        found.filter(|memory| !memory.is_forgotten())
    }

    /// The live conversation turns recorded as following `id`, earliest first. Content
    /// breaks a timestamp tie, so two stores built from one corpus agree on the order
    /// (ids are random per ingest). A successor forgotten since it was recorded is
    /// skipped; a failed index read is logged and reads as no successors.
    pub(crate) fn live_turn_successors(&self, id: &MemoryId) -> Vec<SharedMemory> {
        let ids = match self.turn_successors.successors(id) {
            Ok(ids) => ids,
            Err(e) => {
                tracing::warn!("turn successor lookup for {} failed: {e:#}", id.0);
                return Vec::new();
            }
        };
        let mut live: Vec<SharedMemory> = ids
            .iter()
            .filter_map(|successor| self.live_memory(successor))
            .filter(|successor| index_text::applies(&successor.experience))
            .collect();
        live.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.experience.content.cmp(&b.experience.content))
        });
        live
    }

    /// Ids of the live conversation turns recorded as following `id`, earliest first.
    pub fn turn_successors(&self, id: &MemoryId) -> Vec<MemoryId> {
        self.live_turn_successors(id)
            .into_iter()
            .map(|successor| successor.id.clone())
            .collect()
    }

    /// The text the embedder sees for a stored record: a contextualised conversation
    /// turn's index text (date + the turn named by `preceding_memory_id`), else the
    /// enriched searchable text every other record gets.
    fn stored_embedding_text(&self, memory: &Memory) -> String {
        if index_text::applies(&memory.experience)
            && self.cognitive_dials.read().turn_context_embedding_enabled()
        {
            return index_text::for_stored(memory, |id| self.long_term_memory.get(id).ok())
                .embedding;
        }
        crate::memory::retrieval::RetrievalEngine::extract_searchable_text(memory)
    }

    /// Complete the deferred embedding + vector indexing for a previously stored memory.
    ///
    /// Call this after `remember_deferred()` to generate the ONNX embedding, persist it,
    /// index the memory in the vector DB, and run interference detection.
    ///
    /// Safe to call from a background thread (e.g. `tokio::task::spawn_blocking`).
    /// All errors are non-fatal — the memory remains searchable via BM25 regardless.
    pub fn embed_and_index(&self, memory_id: &MemoryId) -> Result<()> {
        self.embed_and_index_with(memory_id, None, Bm25Sync::Direct, EmbedPurpose::Write)
            .map(|_| ())
    }

    /// [`Self::embed_and_index`] for a caller that journals: the caller MUST
    /// journal an `Update` snapshot of every memory in
    /// [`EmbedIndexOutcome::rewritten`].
    pub fn embed_and_index_journaled(&self, memory_id: &MemoryId) -> Result<EmbedIndexOutcome> {
        self.embed_and_index_with(memory_id, None, Bm25Sync::Journaled, EmbedPurpose::Write)
    }

    /// [`Self::embed_and_index`], with the primary vector already computed when a batch call
    /// computed it. A replica gets its vectors only: the write gate and interference detection
    /// are the leader's to run, and its frames carry what they decided.
    fn embed_and_index_with(
        &self,
        memory_id: &MemoryId,
        precomputed: Option<(Vec<f32>, SpaceId)>,
        bm25: Bm25Sync,
        purpose: EmbedPurpose,
    ) -> Result<EmbedIndexOutcome> {
        let _span = tracing::info_span!("embed_and_index", memory_id = %memory_id.0).entered();
        // Checked again at the write-back; this one saves an embedding nobody can store.
        if self.write_lock.is_closed() {
            return Err(write_gate::WritesClosed.into());
        }
        let start = std::time::Instant::now();
        let mut outcome = EmbedIndexOutcome::default();

        // Load fresh from storage (owned Memory, so we can mutate experience.embeddings)
        let mut memory = self
            .long_term_memory
            .get(memory_id)
            .context("Failed to load memory for background indexing")?;

        let importance = memory.importance();

        // Generate an embedding unless the stored one is already in the primary index's space.
        // A vector in another space, from an older corpus or another instance, is replaced: the
        // index refuses it, and the backlog row that brought this memory here waits for this.
        let index_space = self.retriever.index_space();
        let stored_space = memory.experience.primary_space(Some(&index_space));
        // Indexed with its own vector already: a second pass would add a duplicate vector.
        if stored_space.as_ref() == Some(&index_space) && self.retriever.is_indexed(memory_id) {
            if let Err(e) = self.embedding_backlog.delete(memory_id) {
                tracing::error!("embedding backlog: could not clear {}: {e}", memory_id.0);
            }
            return Ok(EmbedIndexOutcome::default());
        }
        // Replacing a vector is not an arrival: the memory passed the write gate when its first
        // vector was made, so the gate, interference and the drift update do not run again.
        let refit = stored_space
            .as_ref()
            .is_some_and(|space| space != &index_space);
        if stored_space.as_ref() != Some(&index_space) {
            // Use enriched searchable text (with context prefix) for consistency
            // with the synchronous index_memory() path. Without this, deferred
            // embeddings lack context prefixes and produce different similarity
            // scores than the Vamana index, breaking Layer 3.5 brute-force cosine.
            // A linked memory gets its index text (date + prior turn) instead.
            let searchable_text = self.stored_embedding_text(&memory);
            let embedded = match precomputed {
                Some(vector) => Ok(vector),
                None => self.embed_primary_cached(&searchable_text),
            };
            let (embedding, space) = match embedded {
                Ok(vector) => vector,
                Err(e) => {
                    tracing::warn!("Background embedding generation failed: {e}");
                    if let Err(record_err) = self.embedding_backlog.record(
                        memory_id,
                        embedding_backlog::EnqueueReason::EmbedFailed,
                        Some(&e.to_string()),
                    ) {
                        tracing::error!(
                            "embedding backlog: could not record {}: {record_err}",
                            memory_id.0
                        );
                    }
                    // Non-fatal: memory is still searchable via BM25
                    return Ok(EmbedIndexOutcome::default());
                }
            };

            // E6: update the TCM drift state from this memory's embedding and
            // snapshot it onto the WhenFacet (encode-driven; persisted just below).
            // A refit is not an encode: the memory keeps the drift it was encoded with.
            let context_drift = (!refit).then(|| self.update_tcm_context(&embedding));

            // Persist embedding to storage so restarts don't re-embed. The record is
            // read again under the write lock and given only what this pass computed:
            // writing back the copy read before the (slow) embedding would undo a
            // write made meanwhile, such as a duplicate's merged tags and entities.
            {
                // Closed at shutdown: the store keeps the record without vectors and
                // the startup re-embed pass picks it up.
                let _write_guard = self.write_lock.enter()?;
                let mut fresh = match self.long_term_memory.get(memory_id) {
                    Ok(fresh) => fresh,
                    Err(e) => {
                        tracing::debug!(
                            "memory {} gone before its embedding landed: {e}",
                            memory_id.0
                        );
                        return Ok(EmbedIndexOutcome::default());
                    }
                };
                if fresh.experience.content != memory.experience.content {
                    // Rewritten meanwhile; that write embedded its own content.
                    return Ok(EmbedIndexOutcome::default());
                }
                let fresh_space = fresh.experience.primary_space(Some(&index_space));
                if fresh_space.as_ref() != Some(&index_space) {
                    // The displaced vector stays stored: in the secondary slot when that is its
                    // space and the slot is free, else among the memory's kept vectors, until
                    // its space is retired.
                    if let Some((vector, from)) =
                        fresh.experience.embeddings.take().zip(fresh_space)
                    {
                        // The slot is emptied with its stamp: keep_vector skips a vector in a
                        // slot's own space, and a stamped slot still names the displaced one's.
                        fresh.experience.embedding_space = None;
                        if fresh.experience.embeddings_secondary.is_none()
                            && self.retriever.secondary_index_space() == Some(&from)
                        {
                            fresh.experience.set_secondary_vector(vector, from);
                        } else {
                            tracing::debug!(
                                memory_id = %memory_id.0,
                                from = %from,
                                to = %index_space,
                                "kept a stored vector in another space beside the new one"
                            );
                            fresh.experience.keep_vector(from, vector);
                        }
                    }
                    fresh.experience.set_primary_vector(embedding, space);
                    if let Some(context_drift) = context_drift {
                        fresh.when.context_drift = context_drift;
                    }
                }
                // R3: populate the conjunctive binding from the engram's W-facets
                // (was dead scaffold). Surfaced at recall so the consumer can tell a
                // bound episode from loose gist (anti-confabulation default-deny).
                let binding = Self::compute_engram_binding(&fresh);
                if let Some(ctx) = fresh.experience.context.as_mut() {
                    ctx.binding = binding;
                }
                match self.long_term_memory.update(&fresh) {
                    Ok(()) => outcome.note_rewritten(memory_id),
                    Err(e) => tracing::warn!("Failed to persist background embedding: {e}"),
                }
                memory = fresh;
            }
        }

        // DUAL-EMBEDDER: compute the secondary (768d) embedding on the live
        // deferred-ingest path so the secondary Vamana actually populates.
        // Mirrors remember_with_id() (the MIF-import path). Without this,
        // embed_and_index() set only the primary embedding, so
        // RetrievalEngine::index_memory() skipped the secondary add_vector and
        // the 768d secondary index stayed empty — dual retrieval contributed
        // nothing. Reversion guard: when no secondary model is configured
        // (has_secondary() == false, the common case) this is a byte-identical
        // no-op. Uses the same enriched searchable text as the primary so the
        // two indexes stay consistent.
        if memory.experience.embeddings_secondary.is_none() && self.embedder().has_secondary() {
            let secondary_text = self.stored_embedding_text(&memory);
            if let Some((secondary, space)) = self
                .embedder()
                .encode_secondary(&secondary_text)
                .ok()
                .flatten()
                .and_then(|v| self.embedder().secondary_space_for(&v).map(|s| (v, s)))
            {
                memory.experience.set_secondary_vector(secondary, space);
                // Persist so restarts retain the secondary embedding (parity with
                // the primary, which is persisted above). No-op for the no-secondary
                // common case since this branch is skipped entirely.
                match self.rewrite_stored(&memory) {
                    Ok(()) => outcome.note_rewritten(memory_id),
                    Err(e) => {
                        tracing::warn!("Failed to persist background secondary embedding: {e}")
                    }
                }
            }
        }

        // Vector index (uses pre-computed embedding for short content, re-embeds chunks).
        // A memory the index already holds (a startup repair indexed its chunks while its stored
        // vector was in another space) is reindexed, so the old vectors go rather than gaining a
        // twin.
        let memory_arc = Arc::new(memory);
        let already_indexed = self.retriever.is_indexed(memory_id);
        let indexed = if already_indexed {
            self.retriever.reindex_memory(&memory_arc)
        } else {
            self.retriever.index_memory(&memory_arc)
        };
        if let Err(e) = indexed {
            self.note_index_failure(memory_id, &e, "background memory");
        } else {
            if !already_indexed {
                self.stats.write().vector_index_count += 1;
            }
            if let Err(e) = self.embedding_backlog.delete(memory_id) {
                tracing::error!("embedding backlog: could not clear {}: {e}", memory_id.0);
            }
        }

        if refit {
            crate::metrics::EMBED_BACKGROUND_DURATION.observe(start.elapsed().as_secs_f64());
            return Ok(outcome);
        }

        // Write gate + interference detection (retroactive + proactive)
        if let Some(embedding) = memory_arc
            .experience
            .embeddings
            .as_ref()
            .filter(|_| purpose == EmbedPurpose::Write)
        {
            if let Ok(similar_ids) = self.retriever.search_by_embedding(
                embedding,
                crate::constants::WRITE_GATE_NEIGHBOURS,
                Some(&memory_arc.id),
            ) {
                if !similar_ids.is_empty() {
                    let neighbours: Vec<(f32, Memory)> = similar_ids
                        .iter()
                        .filter_map(|(id, similarity)| {
                            self.retriever.get_from_storage(id).ok().map(|m| {
                                // Interference's bars are MiniLM-tuned; read on that scale.
                                (crate::similarity::scale::to_reference(*similarity), m)
                            })
                        })
                        .collect();
                    let similar_memories: Vec<_> = neighbours
                        .iter()
                        .map(|(similarity, m)| {
                            (
                                m.id.0.to_string(),
                                *similarity,
                                m.importance(),
                                m.created_at,
                                m.experience.content.chars().take(50).collect::<String>(),
                            )
                        })
                        .collect();

                    // ── Write gate: duplicates ──────────────────────────────
                    // Decided on the text, so the bar is the same under every embedder.
                    // Only an exact copy is absorbed; a near-exact one is kept, tagged and
                    // ranked below what it repeats; anything else is left alone. The
                    // closest neighbour wins a tie between two of the same kind.
                    let repeated = neighbours
                        .iter()
                        .filter(|(_, existing)| !existing.is_forgotten())
                        .map(|(similarity, existing)| {
                            let kind = duplicates::classify(
                                &memory_arc.experience.content,
                                &existing.experience.content,
                            );
                            (kind, *similarity, existing)
                        })
                        .filter(|(kind, _, _)| *kind != duplicates::DuplicateKind::Distinct)
                        .min_by_key(|(kind, _, _)| std::cmp::Reverse(*kind));
                    let memory_arc = match repeated {
                        Some((duplicates::DuplicateKind::Exact, similarity, survivor)) => {
                            outcome.note_rewritten(memory_id);
                            outcome.note_rewritten(&survivor.id);
                            self.absorb_redundant_memory(
                                &memory_arc,
                                survivor.clone(),
                                importance,
                                similarity,
                                bm25,
                            );
                            let elapsed = start.elapsed();
                            crate::metrics::EMBED_BACKGROUND_DURATION
                                .observe(elapsed.as_secs_f64());
                            return Ok(outcome);
                        }
                        Some((_, similarity, original)) => {
                            match self.keep_near_exact_duplicate(
                                &memory_arc,
                                original.clone(),
                                similarity,
                            ) {
                                Some(tagged) => {
                                    outcome.note_rewritten(memory_id);
                                    outcome.note_rewritten(&original.id);
                                    tagged
                                }
                                None => Arc::clone(&memory_arc),
                            }
                        }
                        None => Arc::clone(&memory_arc),
                    };

                    // ── Standard interference detection ─────────────────────
                    if !similar_memories.is_empty() {
                        let interference_result =
                            self.interference_detector.write().check_interference(
                                &memory_arc.id.0.to_string(),
                                importance,
                                memory_arc.created_at,
                                &similar_memories,
                                WritePath::Deferred,
                            );

                        for (old_id, _similarity, decay_amount) in
                            &interference_result.retroactive_targets
                        {
                            if let Ok(old_uuid) = uuid::Uuid::parse_str(old_id) {
                                if let Ok(old_memory) =
                                    self.long_term_memory.get(&MemoryId(old_uuid))
                                {
                                    let before = old_memory.importance();
                                    old_memory.decay_importance(*decay_amount);
                                    if self.rewrite_stored(&old_memory).is_ok() {
                                        outcome.note_rewritten(&old_memory.id);
                                        if !old_memory.is_forgotten() {
                                            self.note_importance_change(
                                                before,
                                                old_memory.importance(),
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        if interference_result.proactive_decay > 0.0 {
                            let before = memory_arc.importance();
                            memory_arc.decay_importance(interference_result.proactive_decay);
                            if self.rewrite_stored(&memory_arc).is_ok() {
                                outcome.note_rewritten(memory_id);
                                self.note_importance_change(before, memory_arc.importance());
                            }
                        }

                        for event in &interference_result.events {
                            self.record_consolidation_event(event.clone());
                        }

                        if interference_result.is_duplicate {
                            tracing::info!(
                                memory_id = %memory_arc.id.0,
                                "Near-duplicate detected (>=0.95 cosine), suppressing importance"
                            );
                            let before = memory_arc.importance();
                            memory_arc.decay_importance(0.99);
                            if self.rewrite_stored(&memory_arc).is_ok() {
                                outcome.note_rewritten(memory_id);
                                self.note_importance_change(before, memory_arc.importance());
                            }
                        }

                        {
                            let detector = self.interference_detector.read();
                            let affected_ids = detector.get_affected_ids_from_check(
                                &memory_arc.id.0.to_string(),
                                &interference_result,
                            );
                            for (id, records) in detector.get_records_for_ids(&affected_ids) {
                                let _ =
                                    self.long_term_memory.save_interference_records(id, records);
                            }
                            let (total_events, _) = detector.stats();
                            let _ = self
                                .long_term_memory
                                .save_interference_event_count(total_events);
                        }
                    }
                }
            }
        }

        let elapsed = start.elapsed();
        tracing::debug!(
            memory_id = %memory_id.0,
            elapsed_ms = elapsed.as_millis(),
            "Background embed_and_index complete"
        );
        crate::metrics::EMBED_BACKGROUND_DURATION.observe(elapsed.as_secs_f64());

        Ok(outcome)
    }

    /// Fold a new memory whose text exactly repeats `survivor` into it: the survivor gains
    /// importance and any tag it lacked, and the copy is soft-forgotten rather than
    /// deleted. Its id was returned when it was remembered, so the record stays
    /// readable, marked `absorbed_by`, while recall, listing and the indexes drop it.
    /// Write back a record read before a slow step, only while the store still holds it.
    /// A forget removes records under the same gate, so a deferred writer's copy cannot
    /// bring back a memory forgotten meanwhile.
    fn rewrite_stored(&self, memory: &Memory) -> Result<()> {
        self.rewrite_stored_with(&memory.id, |stored| *stored = memory.clone())?
            .map(drop)
            .with_context(|| format!("memory {} is no longer stored", memory.id.0))
    }

    /// Read, change and write back a stored record under the write gate, so `apply` sees
    /// every write that landed before it. `None` when the store no longer holds the record,
    /// which a forget removed: nothing is written. `apply` runs inside the gate, so it must
    /// not write, journal or forget.
    pub(crate) fn rewrite_stored_with(
        &self,
        id: &MemoryId,
        apply: impl FnOnce(&mut Memory),
    ) -> Result<Option<Memory>> {
        let _write_guard = self.write_lock.enter()?;
        let Ok(mut memory) = self.long_term_memory.get(id) else {
            return Ok(None);
        };
        apply(&mut memory);
        self.long_term_memory.update(&memory)?;
        Ok(Some(memory))
    }

    fn absorb_redundant_memory(
        &self,
        absorbed: &Memory,
        mut survivor: Memory,
        importance_before: f32,
        similarity: f32,
        bm25: Bm25Sync,
    ) {
        let survivor_importance = survivor.importance();
        survivor.boost_importance(crate::constants::WRITE_GATE_ABSORPTION_BOOST);
        for tag in &absorbed.experience.tags {
            if !survivor.experience.tags.contains(tag) {
                survivor.experience.tags.push(tag.clone());
            }
        }
        match self.rewrite_stored(&survivor) {
            Ok(()) => self.note_importance_change(survivor_importance, survivor.importance()),
            Err(e) => tracing::warn!(
                survivor = %survivor.id.0,
                "Write gate: could not update the surviving memory: {e}"
            ),
        }

        let mut forgotten = absorbed.clone();
        let metadata = &mut forgotten.experience.metadata;
        metadata.insert("forgotten".to_string(), "true".to_string());
        metadata.insert("forgotten_at".to_string(), chrono::Utc::now().to_rfc3339());
        metadata.insert("absorbed_by".to_string(), survivor.id.0.to_string());
        if let Err(e) = self.rewrite_stored(&forgotten) {
            tracing::warn!(
                memory_id = %absorbed.id.0,
                "Write gate: could not mark the absorbed memory forgotten, so it stays: {e}"
            );
            return;
        }
        self.note_removed(absorbed.importance());
        self.retriever.remove_memory(&absorbed.id);
        self.bm25_remove_direct(&absorbed.id, bm25);
        self.bm25_commit_direct(bm25);
        let _ = self.working_memory.write().remove(&absorbed.id);
        let _ = self.session_memory.write().remove(&absorbed.id);

        self.record_consolidation_event(ConsolidationEvent::MemoryWeakened {
            memory_id: absorbed.id.0.to_string(),
            content_preview: absorbed.experience.content.chars().take(50).collect(),
            activation_before: importance_before,
            activation_after: 0.0,
            interfering_memory_id: survivor.id.0.to_string(),
            interference_type: InterferenceType::Retroactive,
            timestamp: chrono::Utc::now(),
        });
        crate::metrics::WRITE_GATE_ABSORBED.inc();
        tracing::info!(
            memory_id = %absorbed.id.0,
            absorbed_by = %survivor.id.0,
            similarity = %similarity,
            "Write gate: absorbed redundant memory"
        );
    }

    /// Keep `duplicate`, a near-exact copy of `original`: tag it and name what it repeats,
    /// so recall ranks it below that memory, and give `original` the importance a repeat
    /// earns. Returns the tagged record, or `None` when it could not be stored and the
    /// memory stays as it was.
    fn keep_near_exact_duplicate(
        &self,
        duplicate: &Memory,
        original: Memory,
        similarity: f32,
    ) -> Option<Arc<Memory>> {
        let mut tagged = duplicate.clone();
        if !tagged
            .experience
            .tags
            .iter()
            .any(|tag| tag == duplicates::DUPLICATE_TAG)
        {
            tagged
                .experience
                .tags
                .push(duplicates::DUPLICATE_TAG.to_string());
        }
        let metadata = &mut tagged.experience.metadata;
        metadata.insert(
            duplicates::DUPLICATE_OF_KEY.to_string(),
            original.id.0.to_string(),
        );
        metadata.insert(
            duplicates::DUPLICATE_KIND_KEY.to_string(),
            duplicates::DuplicateKind::NearExact.label().to_string(),
        );
        if let Err(e) = self.rewrite_stored(&tagged) {
            tracing::warn!(
                memory_id = %duplicate.id.0,
                "Write gate: could not tag a near-exact duplicate, so it stays untagged: {e}"
            );
            return None;
        }
        let tagged = Arc::new(tagged);
        // Recall reads a resident copy before storage, so an untagged one would escape the
        // de-rank until it left the tier.
        {
            let mut working = self.working_memory.write();
            if working.contains(&tagged.id) {
                let _ = working.remove(&tagged.id);
                let _ = working.add_shared(Arc::clone(&tagged));
            }
        }
        {
            let mut session = self.session_memory.write();
            if session.contains(&tagged.id) {
                let _ = session.remove(&tagged.id);
                let _ = session.add_shared(Arc::clone(&tagged));
            }
        }

        let original_importance = original.importance();
        original.boost_importance(crate::constants::WRITE_GATE_ABSORPTION_BOOST);
        match self.rewrite_stored(&original) {
            Ok(()) => self.note_importance_change(original_importance, original.importance()),
            Err(e) => tracing::warn!(
                original = %original.id.0,
                "Write gate: could not reinforce the memory a duplicate repeats: {e}"
            ),
        }

        crate::metrics::WRITE_GATE_DUPLICATES
            .with_label_values(&[duplicates::DuplicateKind::NearExact.label()])
            .inc();
        tracing::info!(
            memory_id = %duplicate.id.0,
            duplicate_of = %original.id.0,
            similarity = %similarity,
            "Write gate: kept a near-exact duplicate, tagged and de-ranked"
        );
        Some(tagged)
    }

    /// Remember with agent context for multi-agent systems
    ///
    /// Same as `remember` but tracks which agent created the memory,
    /// enabling agent-specific retrieval and hierarchical memory tracking.
    pub fn remember_with_agent(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        agent_id: Option<String>,
        run_id: Option<String>,
    ) -> Result<MemoryId> {
        self.remember_with_agent_detailed(experience, created_at, agent_id, run_id)
            .map(|outcome| outcome.id)
    }

    /// [`Self::remember_with_agent`], reporting whether a merge happened.
    pub fn remember_with_agent_detailed(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        agent_id: Option<String>,
        run_id: Option<String>,
    ) -> Result<RememberOutcome> {
        self.remember_with_agent_impl(
            experience,
            created_at,
            agent_id,
            run_id,
            None,
            false,
            Bm25Sync::Direct,
        )
    }

    /// Fast-path variant of `remember_with_agent` — skips content embedding,
    /// entity batch encoding, and vector indexing. Call `embed_and_index()` afterward.
    pub fn remember_with_agent_deferred(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        agent_id: Option<String>,
        run_id: Option<String>,
        external_id: Option<String>,
    ) -> Result<MemoryId> {
        self.remember_with_agent_deferred_detailed(
            experience,
            created_at,
            agent_id,
            run_id,
            external_id,
        )
        .map(|outcome| outcome.id)
    }

    /// [`Self::remember_with_agent_deferred`], reporting whether a merge happened.
    pub fn remember_with_agent_deferred_detailed(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        agent_id: Option<String>,
        run_id: Option<String>,
        external_id: Option<String>,
    ) -> Result<RememberOutcome> {
        self.remember_with_agent_impl(
            experience,
            created_at,
            agent_id,
            run_id,
            external_id,
            true,
            Bm25Sync::Direct,
        )
    }

    /// [`Self::remember_with_agent_deferred_detailed`] for a caller that
    /// journals the write: the caller MUST journal an
    /// `IntentPayload::Remember` for the returned id, whose BM25 projection
    /// indexes it.
    pub fn remember_with_agent_deferred_detailed_journaled(
        &self,
        experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        agent_id: Option<String>,
        run_id: Option<String>,
        external_id: Option<String>,
    ) -> Result<RememberOutcome> {
        self.remember_with_agent_impl(
            experience,
            created_at,
            agent_id,
            run_id,
            external_id,
            true,
            Bm25Sync::Journaled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn remember_with_agent_impl(
        &self,
        mut experience: Experience,
        created_at: Option<chrono::DateTime<chrono::Utc>>,
        agent_id: Option<String>,
        run_id: Option<String>,
        external_id: Option<String>,
        defer_embedding: bool,
        bm25: Bm25Sync,
    ) -> Result<RememberOutcome> {
        // W3.2d: migrate any flat robotics/decision fields into the W3 facets.
        experience.migrate_robotics_to_facets();

        // IDEMPOTENCY (issue #109): content hash dedup with the enrichment merge, as in
        // remember().
        if let Some(existing_id) = self
            .long_term_memory
            .get_by_content_hash(&experience.content)
        {
            return self.merge_into_existing(existing_id, &experience, bm25);
        }

        let memory_id = MemoryId(Uuid::new_v4());

        // Calculate importance
        let importance = self.calculate_importance(&experience);

        // PERFORMANCE: Content embedding cache
        // Skipped when defer_embedding=true — handled by embed_and_index() later.
        if !defer_embedding && experience.embeddings.is_none() {
            if let Ok((embedding, space)) = self.embed_primary_cached(&experience.content) {
                experience.set_primary_vector(embedding, space);
            }
        }
        self.stamp_supplied_vectors(&mut experience);

        // TEMPORAL EXTRACTION: Extract dates from content for temporal filtering
        if experience.temporal_refs.is_empty() {
            let temporal = crate::memory::query_parser::extract_temporal_refs_at(
                &experience.content,
                created_at.unwrap_or_else(chrono::Utc::now),
            );
            for temp_ref in temporal.refs {
                experience.temporal_refs.push(temp_ref.date.to_string());
            }
        }

        // Create memory with agent context
        let mut memory = match external_id {
            Some(eid) => Memory::new_with_external_id(
                memory_id.clone(),
                experience,
                importance,
                eid,
                agent_id,
                run_id,
                None, // actor_id
                created_at,
            ),
            None => Memory::new(
                memory_id.clone(),
                experience,
                importance,
                agent_id,
                run_id,
                None, // actor_id
                created_at,
            ),
        };
        self.snapshot_inline_context_drift(&mut memory, defer_embedding);
        let memory = Arc::new(memory);

        // FIX-R2: Compute elaboration score at encoding time
        memory.set_elaboration_score(Self::compute_elaboration_score(&memory));

        // Persist with its vector mapping (indexing skipped when deferred —
        // embed_and_index handles it)
        let vector_indexing = self.store_new_memory(&memory, defer_embedding)?;
        self.logger.write().log_created(&memory, "working");

        // Add to working memory
        self.working_memory
            .write()
            .add_shared(Arc::clone(&memory))?;

        match vector_indexing {
            VectorIndexing::Indexed => {}
            VectorIndexing::Deferred => {
                if matches!(bm25, Bm25Sync::Direct) {
                    self.enqueue_embedding(&memory.id);
                }
            }
            VectorIndexing::Failed(e) => self.note_index_failure(&memory.id, &e, "memory"),
        }

        // Entities and their co-occurrence and causal edges; GraphMemory synchronises itself.
        self.add_memory_to_graph(&memory, !defer_embedding, true);

        self.bm25_index_direct(&memory, bm25);

        // If important enough, add to session memory
        if importance > self.config.importance_threshold {
            self.session_memory
                .write()
                .add_shared(Arc::clone(&memory))?;
        }

        // Update stats
        {
            let mut stats = self.stats.write();
            stats.total_memories += 1;
            stats.long_term_memory_count += 1;
            stats.working_memory_count += 1;
        }
        self.note_stored(memory.importance());

        self.consolidate_if_needed()?;

        self.bm25_commit_direct(bm25);

        // Signal that fact extraction should run on next maintenance cycle
        self.fact_extraction_needed
            .store(true, std::sync::atomic::Ordering::Relaxed);

        Ok(RememberOutcome::created(memory_id))
    }

    /// Add `memory`'s entities to the graph, then, in one batch, an edge for every pair of
    /// its content words that co-occur in a sentence and resolve to entities, and, when
    /// `causal_edges`, the causal pairs its wording states. `embed_names` encodes the entity
    /// names for concept merging; without it they are added unembedded.
    fn add_memory_to_graph(&self, memory: &Memory, embed_names: bool, causal_edges: bool) {
        let Some(graph) = &self.graph_memory else {
            return;
        };
        let now = chrono::Utc::now();
        let ner_lookup = build_ner_lookup(&memory.experience.ner_entities);

        let entity_names: Vec<&str> = memory
            .experience
            .entities
            .iter()
            .map(|s| s.as_str())
            .collect();
        let entity_embeddings: Vec<Option<Vec<f32>>> = if entity_names.is_empty() {
            Vec::new()
        } else if !embed_names {
            vec![None; entity_names.len()]
        } else {
            match self.embedder().encode_batch(&entity_names) {
                Ok(embs) => embs.into_iter().map(Some).collect(),
                Err(e) => {
                    tracing::debug!(
                        error = %e,
                        "Entity name embedding failed, concept merge disabled for this batch"
                    );
                    vec![None; entity_names.len()]
                }
            }
        };

        let entities_to_add: Vec<crate::graph_memory::EntityNode> = memory
            .experience
            .entities
            .iter()
            .zip(entity_embeddings)
            .map(|(entity_name, embedding)| {
                let (label, salience) = resolve_entity_label(entity_name, &ner_lookup);
                crate::graph_memory::EntityNode {
                    uuid: Uuid::new_v4(),
                    name: entity_name.clone(),
                    labels: vec![label],
                    created_at: now,
                    last_seen_at: now,
                    mention_count: 1,
                    summary: String::new(),
                    attributes: std::collections::HashMap::new(),
                    name_embedding: embedding,
                    salience,
                    is_proper_noun: entity_name
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false),
                    pii_classification: crate::graph_memory::PiiClassification::default(),
                }
            })
            .collect();

        let cooccurrence_pairs = if !memory.experience.cooccurrence_pairs.is_empty() {
            memory.experience.cooccurrence_pairs.clone()
        } else {
            crate::graph_memory::EntityExtractor::new()
                .extract_cooccurrence_pairs(&memory.experience.content)
        };
        let edge_context = format!("Co-occurred in memory {}", memory.id.0);

        let graph_guard = graph.read();
        let mut resolver = WriteEntityResolver::new(&graph_guard);
        for entity in entities_to_add {
            let name = entity.name.clone();
            match graph_guard.add_entity(entity) {
                Ok(uuid) => resolver.seed(&name, uuid),
                Err(e) => tracing::debug!("Failed to add entity '{}' to graph: {}", name, e),
            }
        }

        // Every co-occurrence and causal edge goes to the graph in one batch: one commit
        // for the memory rather than one per edge, and none half-indexed. Two words that
        // resolve to one entity make no edge.
        let mut edges = Vec::new();
        let l1_base_weight = crate::graph_memory::EdgeTier::L1Working.initial_weight();
        for (entity1, entity2) in cooccurrence_pairs {
            let (Some(e1), Some(e2)) = (resolver.resolve(&entity1), resolver.resolve(&entity2))
            else {
                continue;
            };
            if e1.uuid == e2.uuid {
                continue;
            }
            let semantic_weight = match (&e1.name_embedding, &e2.name_embedding) {
                (Some(emb1), Some(emb2)) => {
                    let sim = crate::similarity::cosine_similarity(emb1, emb2).max(0.0);
                    EDGE_SEMANTIC_WEIGHT_FLOOR + (1.0 - EDGE_SEMANTIC_WEIGHT_FLOOR) * sim
                }
                _ => 1.0,
            };
            let cooccurs_init = l1_base_weight * semantic_weight;
            edges.push(crate::graph_memory::RelationshipEdge {
                uuid: Uuid::new_v4(),
                from_entity: e1.uuid,
                to_entity: e2.uuid,
                relation_type: crate::graph_memory::RelationType::CoOccurs,
                strength: cooccurs_init,
                created_at: now,
                valid_at: now,
                invalidated_at: None,
                source_episode_id: Some(memory.id.0),
                context: edge_context.clone(),
                last_activated: now,
                activation_count: 1,
                ltp_status: crate::graph_memory::LtpStatus::None,
                tier: crate::graph_memory::EdgeTier::L1Working,
                activation_timestamps: None,
                entity_confidence: Some((e1.salience + e2.salience) / 2.0),
                created_by: crate::graph_memory::EdgeSource::CoOccurrence,
                forward_strength: cooccurs_init,
                backward_strength: cooccurs_init,
                strengthening_sources: Default::default(),
                last_corroborated: None,
            });
        }

        // Causal language (because, therefore, as a result, ...) between co-occurring
        // entities makes directed Causes/ResultsIn edges.
        if causal_edges {
            let causal_pairs =
                extract_causal_pairs(&memory.experience.content, &memory.experience.entities);
            let causal_context = format!("Causal relation in memory {}", memory.id.0);
            for (cause_entity, effect_entity, relation) in &causal_pairs {
                let (Some(e1), Some(e2)) = (
                    resolver.resolve(cause_entity),
                    resolver.resolve(effect_entity),
                ) else {
                    continue;
                };
                if e1.uuid == e2.uuid {
                    continue;
                }
                // Slightly below CoOccurs until confirmed.
                let causal_init = l1_base_weight * 0.8;
                edges.push(crate::graph_memory::RelationshipEdge {
                    uuid: Uuid::new_v4(),
                    from_entity: e1.uuid,
                    to_entity: e2.uuid,
                    relation_type: relation.clone(),
                    strength: causal_init,
                    created_at: now,
                    valid_at: now,
                    invalidated_at: None,
                    source_episode_id: Some(memory.id.0),
                    context: causal_context.clone(),
                    last_activated: now,
                    activation_count: 1,
                    ltp_status: crate::graph_memory::LtpStatus::None,
                    tier: crate::graph_memory::EdgeTier::L1Working,
                    activation_timestamps: None,
                    entity_confidence: None,
                    created_by: crate::graph_memory::EdgeSource::CoOccurrence,
                    forward_strength: causal_init,
                    backward_strength: causal_init,
                    strengthening_sources: Default::default(),
                    last_corroborated: None,
                });
            }
            if !causal_pairs.is_empty() {
                tracing::debug!(
                    "Extracted {} causal edges from memory {}",
                    causal_pairs.len(),
                    memory.id.0
                );
            }
        }

        let edge_count = edges.len();
        if let Err(e) = graph_guard.add_relationships(edges) {
            tracing::trace!(
                "Failed to add {} co-occurrence and causal edges for memory {}: {}",
                edge_count,
                memory.id.0,
                e
            );
        }
    }

    // ==========================================================================
    // TEMPORAL FACT EXTRACTION (for multi-hop temporal queries)
    // ==========================================================================

    /// Extract and store temporal facts from a memory
    ///
    /// Call this after remember() when you have access to user_id.
    /// Extracts facts like "Melanie is planning camping next month" and stores them
    /// with resolved absolute dates for accurate multi-hop retrieval.
    pub fn store_temporal_facts_for_memory(
        &self,
        user_id: &str,
        memory_id: &MemoryId,
        content: &str,
        entities: &[String],
        created_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<usize> {
        let raw_facts =
            temporal_facts::extract_temporal_facts(content, memory_id, created_at, entities);
        if raw_facts.is_empty() {
            return Ok(0);
        }

        // R5: Resolve named-event second hops BEFORE contradiction detection and
        // storage.  Facts whose relative_time is a prepositional phrase referencing
        // a NAMED EVENT (e.g. "after the wedding") get their resolved_time updated
        // to After/Before(anchor_date) if a matching fact already exists in the
        // store.  Forward references (event not yet stored) stay Unknown — no
        // back-fill cascade is ever triggered (B2).  The hop is depth-bounded at 2
        // with a per-fact visited set to break cycles (B3).
        let facts = self
            .temporal_fact_store
            .resolve_named_event_hops(user_id, raw_facts);

        // Run contradiction detection before storing each new fact.
        // This invalidates old facts that the new fact supersedes.
        let mut total_invalidated = 0usize;
        for fact in &facts {
            match self
                .temporal_fact_store
                .detect_and_resolve_contradictions(user_id, fact)
            {
                Ok(ids) => total_invalidated += ids.len(),
                Err(e) => {
                    tracing::warn!(
                        user_id = user_id,
                        fact_id = %fact.id,
                        error = %e,
                        "Contradiction detection failed for temporal fact"
                    );
                }
            }
        }

        let stored = self.temporal_fact_store.store_batch(user_id, &facts)?;
        if stored > 0 {
            tracing::debug!(
                user_id = user_id,
                memory_id = %memory_id.0,
                facts_stored = stored,
                facts_invalidated = total_invalidated,
                "Stored temporal facts for memory"
            );
        }
        Ok(stored)
    }

    /// Find temporal facts by entity and event keywords
    ///
    /// Used for multi-hop queries like "When did Melanie paint a sunrise?"
    /// Returns facts sorted by conversation date (earliest first for planning queries).
    pub fn find_temporal_facts(
        &self,
        user_id: &str,
        entity: &str,
        event_keywords: &[&str],
        event_type: Option<temporal_facts::EventType>,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store.find_by_entity_and_event(
            user_id,
            entity,
            event_keywords,
            event_type,
        )
    }

    /// Find temporal facts by entity and event keywords, optionally including expired facts.
    pub fn find_temporal_facts_filtered(
        &self,
        user_id: &str,
        entity: &str,
        event_keywords: &[&str],
        event_type: Option<temporal_facts::EventType>,
        include_expired: bool,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store.find_by_entity_and_event_filtered(
            user_id,
            entity,
            event_keywords,
            event_type,
            include_expired,
        )
    }

    /// List all temporal facts for a user
    pub fn list_temporal_facts(
        &self,
        user_id: &str,
        limit: usize,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store.list(user_id, limit)
    }

    /// Resolve a named-event phrase ("the wedding", "graduation") to a stored
    /// date via the temporal fact store (B2 helper). Returns `None` for forward
    /// references / unresolvable phrases. Public wrapper used by the B4
    /// answer-derivation surface to resolve event-anchor questions.
    pub fn resolve_event_to_date(
        &self,
        user_id: &str,
        event_phrase: &str,
    ) -> Option<chrono::NaiveDate> {
        let mut visited = std::collections::HashSet::new();
        self.temporal_fact_store
            .resolve_event_to_date(user_id, event_phrase, &mut visited, 0)
    }

    /// List all temporal facts for a user, optionally including expired facts.
    pub fn list_temporal_facts_filtered(
        &self,
        user_id: &str,
        limit: usize,
        include_expired: bool,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store
            .list_filtered(user_id, limit, include_expired)
    }

    /// Find temporal facts by entity name only
    pub fn find_temporal_facts_by_entity(
        &self,
        user_id: &str,
        entity: &str,
        limit: usize,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store
            .find_by_entity(user_id, entity, limit)
    }

    /// Find temporal facts by entity name, optionally including expired facts.
    pub fn find_temporal_facts_by_entity_filtered(
        &self,
        user_id: &str,
        entity: &str,
        limit: usize,
        include_expired: bool,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store
            .find_by_entity_filtered(user_id, entity, limit, include_expired)
    }

    /// Find temporal facts by event keyword only
    pub fn find_temporal_facts_by_event(
        &self,
        user_id: &str,
        event: &str,
        limit: usize,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store
            .find_by_event(user_id, event, limit)
    }

    /// Find temporal facts by event keyword, optionally including expired facts.
    pub fn find_temporal_facts_by_event_filtered(
        &self,
        user_id: &str,
        event: &str,
        limit: usize,
        include_expired: bool,
    ) -> Result<Vec<temporal_facts::TemporalFact>> {
        self.temporal_fact_store
            .find_by_event_filtered(user_id, event, limit, include_expired)
    }

    /// Filter temporal facts to those whose EVENT time overlaps the parsed
    /// query time window (±7 days around the date range).
    ///
    /// Validation is on `resolved_time` (when the event is) when it can be
    /// resolved, falling back to `conversation_date` (when the fact was
    /// mentioned) only when the event time is `Unknown`. This matters for
    /// planned/historical facts whose event time differs from the moment they
    /// were said. Returns the subset of `facts` that overlap the window. If
    /// `query_temporal` has no parsed refs, returns an empty vec so callers can
    /// fall through to the unfiltered set.
    fn filter_facts_by_time_window<'a>(
        facts: &'a [temporal_facts::TemporalFact],
        query_temporal: &query_parser::TemporalExtraction,
    ) -> Vec<&'a temporal_facts::TemporalFact> {
        let (earliest, latest) = match query_temporal.date_range() {
            Some(range) => range,
            None => return Vec::new(),
        };

        // Widen the query window by 7 days on each side to tolerate fuzzy dates.
        let window_start = earliest - chrono::Duration::days(7);
        let window_end = latest + chrono::Duration::days(7);

        facts
            .iter()
            .filter(|f| {
                // Validate on EVENT time (resolved_time) when it is known, so a
                // fact about a future/past event ("camping next month",
                // "painted in 2022") is matched by when the event IS, not when
                // it happened to be mentioned. Falls back to conversation_date
                // only when the event time could not be resolved — never
                // silently drops a fact.
                match f.resolved_time.to_bound() {
                    temporal_facts::TemporalBound::Unknown => {
                        tracing::debug!(
                            fact_id = %f.id,
                            relative_time = ?f.relative_time,
                            "temporal gate: resolved_time Unknown, conversation_date fallback"
                        );
                        let fact_date = f.conversation_date.date_naive();
                        fact_date >= window_start && fact_date <= window_end
                    }
                    bound => bound.overlaps_range(window_start, window_end),
                }
            })
            .collect()
    }

    /// Compute SHA256 hash of text for stable cache keys
    ///
    /// Unlike std::hash::DefaultHasher, SHA256 produces deterministic hashes
    /// across process restarts and Rust versions. This is critical for:
    /// - Embedding cache persistence (future feature)
    /// - Consistent behavior across restarts
    /// - Avoiding cache key collisions
    #[inline]
    fn sha256_hash(text: &str) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        hasher.finalize().into()
    }

    /// C2 (W-001): enumerate the ids of every memory in the canonical
    /// long-term store. Used by the store↔log reconcile to find store
    /// records the intent log never recorded.
    pub fn all_memory_ids(&self) -> Result<Vec<MemoryId>> {
        self.long_term_memory.get_all_ids()
    }

    /// Run [`forget`](Self::forget) and report which canonical long-term
    /// store keys it actually removed. A *hard* delete (e.g.
    /// [`ForgetCriteria::ById`]) drops the RocksDB key and is reported; a
    /// *soft* forget that only flags `is_forgotten` keeps the key and is
    /// therefore not reported (the record still exists and the log's
    /// `Remember` frame is still accurate). The reported ids are exactly
    /// the canonical-store removals the intent log must learn about via a
    /// `Forget` frame — the bulk-forget endpoints journal one per id so
    /// projections and PITR replay don't resurrect them (C5 / W-017
    /// bulk-forget variant coverage).
    pub fn forget_collecting_removed(
        &self,
        criteria: ForgetCriteria,
    ) -> Result<(usize, Vec<MemoryId>)> {
        use std::collections::HashSet;
        let before: HashSet<MemoryId> = self.long_term_memory.get_all_ids()?.into_iter().collect();
        let count = self.forget_with(criteria, Bm25Sync::Journaled)?;
        let after: HashSet<MemoryId> = self.long_term_memory.get_all_ids()?.into_iter().collect();
        let removed: Vec<MemoryId> = before.difference(&after).cloned().collect();
        Ok((count, removed))
    }

    /// Forget memories based on criteria
    /// Thread-safe: uses interior mutability for all internal state
    pub fn forget(&self, criteria: ForgetCriteria) -> Result<usize> {
        self.forget_with(criteria, Bm25Sync::Direct)
    }

    /// [`Self::forget`] for a caller that journals an `IntentPayload::Forget`
    /// for every memory hard-deleted from the store (for `ById`, the id
    /// itself); the BM25 projection removes those. Soft forgets, which only
    /// flag a record and are not journaled, are still removed from BM25 here.
    pub fn forget_journaled(&self, criteria: ForgetCriteria) -> Result<usize> {
        self.forget_with(criteria, Bm25Sync::Journaled)
    }

    fn forget_with(&self, criteria: ForgetCriteria, bm25: Bm25Sync) -> Result<usize> {
        // Under the write gate, so a writer that re-reads a record under it before writing
        // it back finds it gone instead of storing it again.
        let _write_guard = self.write_lock.enter()?;
        let forgotten_count = match criteria {
            ForgetCriteria::ById(memory_id) => {
                // Delete a single memory by ID from all tiers, tracking which tiers had it
                let mut deleted_from_any = false;
                let mut was_in_working = false;
                let mut was_in_session = false;
                let mut was_in_longterm = false;

                // Remove from working memory
                if self.working_memory.write().remove(&memory_id).is_ok() {
                    deleted_from_any = true;
                    was_in_working = true;
                }

                // Remove from session memory
                if self.session_memory.write().remove(&memory_id).is_ok() {
                    deleted_from_any = true;
                    was_in_session = true;
                }

                // Remove from long-term storage
                let stored = self.long_term_memory.get_memory(&memory_id).ok().flatten();
                if self.long_term_memory.delete(&memory_id).is_ok() {
                    deleted_from_any = true;
                    was_in_longterm = true;
                    if let Some(stored) = stored.filter(|m| !m.is_forgotten()) {
                        self.note_removed(stored.importance());
                    }
                }

                // Remove from vector index (soft delete) - CRITICAL for semantic search
                // This marks the vector as deleted so it won't appear in search results
                let was_indexed = self.retriever.remove_memory(&memory_id);

                // V2: Post-deletion verification — confirm vector index consistency
                if was_indexed {
                    let still_mapped = self.retriever.has_mapping(&memory_id);
                    if still_mapped {
                        tracing::error!(
                            memory_id = %memory_id.0,
                            "CONSISTENCY VIOLATION: memory deleted but vector mapping still exists. \
                             Attempting forced cleanup."
                        );
                        // Force-remove the stale mapping
                        self.retriever.remove_memory(&memory_id);
                    }
                }

                // Clean up knowledge graph episode and sourced edges
                if let Some(graph) = &self.graph_memory {
                    if let Err(e) = graph.read().delete_episode(&memory_id.0) {
                        tracing::warn!(
                            memory_id = %memory_id.0,
                            error = %e,
                            "Failed to clean up graph episode for deleted memory"
                        );
                    }
                }

                self.bm25_remove_direct(&memory_id, bm25);

                // Clean up interference records
                self.cleanup_interference_for_ids(std::slice::from_ref(&memory_id));

                // Update stats - decrement each tier count that had this memory
                if deleted_from_any {
                    let mut stats = self.stats.write();
                    stats.total_memories = stats.total_memories.saturating_sub(1);
                    if was_in_working {
                        stats.working_memory_count = stats.working_memory_count.saturating_sub(1);
                    }
                    if was_in_session {
                        stats.session_memory_count = stats.session_memory_count.saturating_sub(1);
                    }
                    if was_in_longterm {
                        stats.long_term_memory_count =
                            stats.long_term_memory_count.saturating_sub(1);
                    }
                    if was_indexed {
                        stats.vector_index_count = stats.vector_index_count.saturating_sub(1);
                    }
                    1
                } else {
                    0
                }
            }
            ForgetCriteria::OlderThan(days) => {
                let cutoff = chrono::Utc::now() - chrono::Duration::days(days as i64);

                // Remove from working memory
                let working_removed = self.working_memory.write().remove_older_than(cutoff)?;

                // Remove from session memory
                let session_removed = self.session_memory.write().remove_older_than(cutoff)?;

                // Mark as forgotten in long-term (don't delete, just flag)
                let flagged_ids = self.long_term_memory.mark_forgotten_by_age(cutoff)?;
                let lt_flagged = flagged_ids.len();
                // The flagging pass reports ids, not the importance it took out of the
                // population; this bulk path already reads the whole store, so re-read it.
                if lt_flagged > 0 {
                    self.reconcile_stored_totals_from_storage();
                }

                // Clean up secondary indices for soft-forgotten memories. A flag
                // keeps the store key, so no Forget is journaled for it and BM25
                // is cleaned here whatever the caller journals.
                for id in &flagged_ids {
                    self.retriever.remove_memory(id);
                    self.bm25_remove_direct(id, Bm25Sync::Direct);
                }
                self.cleanup_graph_for_ids(&flagged_ids);
                self.cleanup_interference_for_ids(&flagged_ids);

                // Update stats for hard-deleted and soft-deleted tiers
                {
                    let removed = working_removed + session_removed + lt_flagged;
                    if removed > 0 {
                        let mut stats = self.stats.write();
                        stats.working_memory_count =
                            stats.working_memory_count.saturating_sub(working_removed);
                        stats.session_memory_count =
                            stats.session_memory_count.saturating_sub(session_removed);
                        stats.long_term_memory_count =
                            stats.long_term_memory_count.saturating_sub(lt_flagged);
                        stats.total_memories = stats.total_memories.saturating_sub(removed);
                    }
                }

                lt_flagged
            }
            ForgetCriteria::LowImportance(threshold) => {
                let working_removed = self
                    .working_memory
                    .write()
                    .remove_below_importance(threshold)?;
                let session_removed = self
                    .session_memory
                    .write()
                    .remove_below_importance(threshold)?;
                let flagged_ids = self
                    .long_term_memory
                    .mark_forgotten_by_importance(threshold)?;
                let lt_flagged = flagged_ids.len();
                if lt_flagged > 0 {
                    self.reconcile_stored_totals_from_storage();
                }

                // Clean up secondary indices for soft-forgotten memories. A flag
                // keeps the store key, so no Forget is journaled for it and BM25
                // is cleaned here whatever the caller journals.
                for id in &flagged_ids {
                    self.retriever.remove_memory(id);
                    self.bm25_remove_direct(id, Bm25Sync::Direct);
                }
                self.cleanup_graph_for_ids(&flagged_ids);
                self.cleanup_interference_for_ids(&flagged_ids);

                // Update stats for hard-deleted and soft-deleted tiers
                {
                    let removed = working_removed + session_removed + lt_flagged;
                    if removed > 0 {
                        let mut stats = self.stats.write();
                        stats.working_memory_count =
                            stats.working_memory_count.saturating_sub(working_removed);
                        stats.session_memory_count =
                            stats.session_memory_count.saturating_sub(session_removed);
                        stats.long_term_memory_count =
                            stats.long_term_memory_count.saturating_sub(lt_flagged);
                        stats.total_memories = stats.total_memories.saturating_sub(removed);
                    }
                }

                lt_flagged
            }
            ForgetCriteria::Pattern(pattern) => {
                // Remove memories matching pattern
                self.forget_by_pattern(&pattern, bm25)?
            }
            ForgetCriteria::ByTags(tags) => {
                // Remove memories matching ANY of the specified tags
                self.forget_by_tags_with(&tags, bm25)?
            }
            ForgetCriteria::ByDateRange { start, end } => {
                // Remove memories within the date range
                self.forget_by_date_range(start, end, bm25)?
            }
            ForgetCriteria::ByType(exp_type) => {
                // Remove memories of a specific type
                self.forget_by_type(exp_type, bm25)?
            }
            ForgetCriteria::All => {
                // GDPR: Clear ALL memories for the user
                self.forget_all(bm25)?
            }
        };

        // Commit BM25 changes after any deletion to make removals visible
        if forgotten_count > 0 {
            self.bm25_commit_direct(bm25);
        }

        Ok(forgotten_count)
    }

    /// Get memory statistics.
    ///
    /// Every counter is held in memory; nothing here reads the store. `average_importance`
    /// follows the importance changes the write paths note, and is re-based on the stored
    /// records by each heavy maintenance cycle and by [`Self::get_storage_stats`].
    pub fn stats(&self) -> MemoryStats {
        let mut stats = self.stats.read().clone();
        stats.average_importance = self.stored_totals.lock().average_importance();
        stats
    }

    /// Records in the long-term store that are not forgotten, as last noted.
    pub fn stored_count(&self) -> usize {
        self.stored_totals.lock().count
    }

    fn note_stored(&self, importance: f32) {
        self.stored_totals.lock().apply(1, f64::from(importance));
    }

    fn note_removed(&self, importance: f32) {
        self.stored_totals.lock().apply(-1, -f64::from(importance));
    }

    fn note_importance_change(&self, before: f32, after: f32) {
        if before != after {
            self.stored_totals
                .lock()
                .apply(0, f64::from(after) - f64::from(before));
        }
    }

    /// Re-base the stored totals on a full read of the store. `read` produces
    /// (records not forgotten, importance sum); writes noted while it runs are carried
    /// over. `read` always runs; its result is not applied when another reconciliation
    /// was already reading.
    fn reconcile_stored_totals(&self, read: impl FnOnce() -> Option<(usize, f64)>) {
        let began = {
            let mut totals = self.stored_totals.lock();
            let idle = totals.since_reconcile_began.is_none();
            if idle {
                totals.since_reconcile_began = Some((0, 0.0));
            }
            idle
        };
        let observed = read();
        if !began {
            return;
        }
        let mut totals = self.stored_totals.lock();
        let Some((count_delta, importance_delta)) = totals.since_reconcile_began.take() else {
            return;
        };
        if let Some((count, importance_sum)) = observed {
            totals.count = (count as i64 + count_delta).max(0) as usize;
            totals.importance_sum = (importance_sum + importance_delta).max(0.0);
        }
    }

    /// Re-base the stored totals on the store's own full scan.
    fn reconcile_stored_totals_from_storage(&self) {
        self.reconcile_stored_totals(|| match self.long_term_memory.get_stats() {
            Ok(s) => Some((s.total_count, f64::from(s.importance_sum))),
            Err(e) => {
                tracing::warn!("stored totals not reconciled: {e}");
                None
            }
        });
    }

    /// Export visualization graph as DOT format for Graphviz
    pub fn export_visualization_dot(&self) -> String {
        self.logger.read().graph.to_dot()
    }

    /// Build visualization graph from current memory state
    /// Call this to populate the visualization graph with all current memories
    pub fn build_visualization_graph(&self) -> Result<visualization::GraphStats> {
        let mut logger = self.logger.write();

        // Add working memory entries directly to the graph (bypasses enabled check)
        for memory in self.working_memory.read().all_memories() {
            logger.graph.add_memory(&memory, "working");
        }

        // Add session memory entries
        for memory in self.session_memory.read().all_memories() {
            logger.graph.add_memory(&memory, "session");
        }

        // Add long-term memory entries
        for memory in self.long_term_memory.get_all()? {
            logger.graph.add_memory(&memory, "longterm");
        }

        Ok(logger.get_stats())
    }

    /// The embedder in force; a cut-over replaces it, so hold the snapshot for one operation.
    pub fn get_embedder(&self) -> Arc<crate::embeddings::competitive::CompetitiveEmbedder> {
        self.retriever.embedder()
    }

    fn embedder(&self) -> Arc<crate::embeddings::competitive::CompetitiveEmbedder> {
        self.retriever.embedder()
    }

    /// Compute embedding for arbitrary text (for external use like prospective memory).
    ///
    /// This is the *document* side. For search input use `compute_query_embedding`
    /// so asymmetric models (Nomic) apply the query-specific transform.
    pub fn compute_embedding(&self, text: &str) -> Result<Vec<f32>> {
        self.embedder().encode(text)
    }

    /// The space the primary index holds, the one every new primary vector here is written in.
    pub fn index_space(&self) -> SpaceId {
        self.retriever.index_space()
    }

    /// Give every memory a vector in `embedder`'s space, kept beside its primary, while the
    /// primary keeps serving. A memory rewritten meanwhile is left to the re-embed migration
    /// that follows the cut-over. A batch that still fails after retries ends the walk with its
    /// error, keeping the vectors made so far, so the next walk starts where this one stopped.
    pub fn prepare_primary_swap(
        &self,
        embedder: &dyn Embedder,
        cancel: &std::sync::atomic::AtomicBool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<PrepareReport> {
        let target = crate::embeddings::space::SpaceId::of(embedder);
        let dimension = embedder.dimension();
        let index_space = self.retriever.index_space();
        let secondary = self.retriever.secondary_index_space().cloned();
        let mut ids = self.long_term_memory.get_all_ids()?;
        ids.sort();
        let mut report = PrepareReport {
            total: ids.len(),
            ..PrepareReport::default()
        };
        for batch in ids.chunks(PREPARE_BATCH) {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!(SWAP_CANCELLED);
            }
            on_progress(report.walked, report.total);
            report.walked += batch.len();
            let mut pending: Vec<(MemoryId, String)> = Vec::with_capacity(batch.len());
            for id in batch {
                let Ok(memory) = self.long_term_memory.get(id) else {
                    continue;
                };
                let held = memory
                    .experience
                    .vector_in(&target, Some(&index_space), secondary.as_ref())
                    .is_some_and(|v| v.len() == dimension);
                if memory.is_forgotten() || held {
                    report.skipped += 1;
                    continue;
                }
                pending.push((
                    id.clone(),
                    RetrievalEngine::extract_searchable_text(&memory),
                ));
            }
            if pending.is_empty() {
                continue;
            }
            let texts: Vec<&str> = pending.iter().map(|(_, text)| text.as_str()).collect();
            let vectors = retrieval::encode_with_retry(embedder, &texts).with_context(|| {
                format!(
                    "{target} could not encode {} memories after {} of {}",
                    pending.len(),
                    report.walked - batch.len(),
                    report.total
                )
            })?;
            if vectors.len() != texts.len() {
                tracing::warn!(
                    "{target} answered {} vectors for {} texts",
                    vectors.len(),
                    texts.len()
                );
                report.failed += pending.len();
                continue;
            }
            let _write_guard = self.write_lock.enter()?;
            for ((id, text), vector) in pending.into_iter().zip(vectors) {
                if vector.len() != dimension {
                    report.failed += 1;
                    continue;
                }
                let Ok(mut fresh) = self.long_term_memory.get(&id) else {
                    report.skipped += 1;
                    continue;
                };
                let unchanged = RetrievalEngine::extract_searchable_text(&fresh) == text;
                let held = fresh
                    .experience
                    .vector_in(&target, Some(&index_space), secondary.as_ref())
                    .is_some();
                if !unchanged || held {
                    report.skipped += 1;
                    continue;
                }
                fresh.experience.keep_vector(target.clone(), vector);
                match self.long_term_memory.update(&fresh) {
                    Ok(()) => report.kept += 1,
                    Err(e) => {
                        tracing::warn!("keeping a {target} vector on {}: {e:#}", id.0);
                        report.failed += 1;
                    }
                }
            }
        }
        on_progress(report.total, report.total);
        Ok(report)
    }

    /// The primary index `embedder` would serve, built from the vectors memories keep in its
    /// space; see [`RetrievalEngine::build_staged_primary`].
    pub fn build_staged_primary(
        &self,
        embedder: &dyn Embedder,
        cancel: &std::sync::atomic::AtomicBool,
        on_progress: &mut dyn FnMut(StagedStep, usize, usize),
    ) -> Result<StagedPrimary> {
        self.retriever
            .build_staged_primary(embedder, cancel, on_progress)
    }

    /// Serve `staged` with `embedder` as primary. Cached embeddings name the old space, so
    /// both caches move to the new one and drop what they held.
    pub fn cut_over_primary(
        &self,
        staged: StagedPrimary,
        embedder: Arc<dyn Embedder>,
    ) -> Result<CutoverReport> {
        let report = self.retriever.cut_over_primary(staged, embedder)?;
        self.query_cache.retarget(report.to.clone());
        self.content_cache.retarget(report.to.clone());
        Ok(report)
    }

    /// The primary-space vector for `text`: from the content cache, else from the embedder.
    fn embed_primary_cached(&self, text: &str) -> Result<(Vec<f32>, SpaceId)> {
        // SHA256 hash for stable cache keys (survives restarts, unlike DefaultHasher)
        let content_hash = Self::sha256_hash(text);
        let embedder = self.embedder();
        if let Some(cached) = self.content_cache.get(&content_hash) {
            EMBEDDING_CACHE_CONTENT.with_label_values(&["hit"]).inc();
            let space = embedder.primary_space_for(&cached);
            return Ok((cached, space));
        }
        EMBEDDING_CACHE_CONTENT.with_label_values(&["miss"]).inc();
        let embedding = embedder.encode(text)?;
        let space = embedder.primary_space_for(&embedding);
        self.content_cache
            .insert(&space, content_hash, embedding.clone());
        EMBEDDING_CACHE_CONTENT_SIZE.set(self.content_cache.entry_count() as i64);
        Ok((embedding, space))
    }

    /// Name the space of vectors a caller supplied with no space — this corpus's own space at
    /// its width, as supplied vectors have always been taken to be, else their width alone —
    /// and keep a vector in another space out of the slot it would be compared from. A vector
    /// moved out leaves its slot empty, so the write embeds the memory in this corpus's space.
    fn stamp_supplied_vectors(&self, experience: &mut Experience) {
        let primary = self.retriever.index_space();
        let secondary = self
            .retriever
            .secondary_index_space()
            .cloned()
            .or_else(|| self.embedder().secondary_space());
        experience.stamp_vector_spaces(Some(&primary), secondary.as_ref());
        experience.move_foreign_to_kept(&primary, secondary.as_ref());
    }

    /// One rule for an index refusal on every write path. A space refusal is already a backlog
    /// row targeting the index's space, recorded by the engine, so it is neither warned nor
    /// recorded again; anything else is a warning and a row.
    fn note_index_failure(&self, memory_id: &MemoryId, error: &anyhow::Error, what: &str) {
        if retrieval::is_space_mismatch(error) {
            return;
        }
        // The whole chain: the context alone hides a dimension refusal.
        tracing::warn!(
            "Failed to index {what} {} in vector DB: {error:#}",
            memory_id.0
        );
        if let Err(record_err) = self.embedding_backlog.record(
            memory_id,
            embedding_backlog::EnqueueReason::IndexFailed,
            Some(&format!("{error:#}")),
        ) {
            tracing::error!(
                "embedding backlog: could not record {}: {record_err}",
                memory_id.0
            );
        }
    }

    /// The spaces this corpus holds vectors in: what each index holds, what waits in the
    /// backlog for a vector in each, and what is stored in a space the index it was offered to
    /// does not hold.
    pub fn embedding_spaces(&self) -> Result<Vec<crate::embeddings::space::SpaceSummary>> {
        use crate::embeddings::space::SpaceSummary;
        fn at<'a>(
            map: &'a mut std::collections::BTreeMap<SpaceId, SpaceSummary>,
            id: &SpaceId,
        ) -> &'a mut SpaceSummary {
            map.entry(id.clone())
                .or_insert_with(|| SpaceSummary::empty(id.clone()))
        }
        let index_space = self.retriever.index_space();
        let mut by_space = std::collections::BTreeMap::new();
        for (space, indexed) in self.retriever.indexed_by_space() {
            at(&mut by_space, &space).memories += indexed;
        }
        for (space, codec) in self.retriever.index_codecs() {
            at(&mut by_space, &space).codec = codec.to_string();
        }
        for (key, row) in self.embedding_backlog.rows()? {
            let target = key
                .space
                .or(row.target_space)
                .unwrap_or_else(|| index_space.clone());
            at(&mut by_space, &target).backlog += 1;
            if let Some(stored) = row.stored_space {
                at(&mut by_space, &stored).stranded += 1;
            }
        }
        if let Some((_, kept)) = self.kept_census.lock().as_ref() {
            for (space, n) in kept {
                at(&mut by_space, space).kept += n;
            }
        }
        for (space, stats) in self.retriever.score_stats() {
            if stats.ready() {
                at(&mut by_space, &space).scores = Some(stats);
            }
        }
        Ok(by_space.into_values().collect())
    }

    /// Re-count kept vectors by space when the last census is older than an hour, or never ran.
    fn refresh_kept_census(&self) -> Result<()> {
        const CENSUS_TTL: std::time::Duration = std::time::Duration::from_secs(3600);
        let fresh = self
            .kept_census
            .lock()
            .as_ref()
            .is_some_and(|(at, _)| at.elapsed() < CENSUS_TTL);
        if !fresh {
            let kept = self.retriever.census_kept()?;
            *self.kept_census.lock() = Some((std::time::Instant::now(), kept));
        }
        Ok(())
    }

    /// Compute a *query* embedding for arbitrary text (retrieval side).
    ///
    /// Honors the embedder's document/query asymmetry — Nomic prepends
    /// `search_query: `; symmetric models behave identically to `compute_embedding`.
    pub fn compute_query_embedding(&self, text: &str) -> Result<Vec<f32>> {
        self.embedder().encode_for_query(text)
    }

    /// Get all memories across all tiers for graph-aware retrieval
    /// Deduplicates by memory ID, preferring working > session > long-term
    /// Check if a memory has an active reconsolidation shadow (FIX-R1).
    /// Returns true if the memory was recently retrieved and is currently labile.
    /// Used to set retrieval_trigger = "co_activation" in proactive context.
    pub fn has_active_shadow(&self, memory_id: &MemoryId) -> bool {
        self.reconsolidation_shadows.read().contains_key(memory_id)
    }

    pub fn get_all_memories(&self) -> Result<Vec<SharedMemory>> {
        use std::collections::HashSet;
        let mut seen_ids: HashSet<MemoryId> = HashSet::new();
        let mut all_memories = Vec::new();

        // Collect from working memory (highest priority - most recent/active)
        {
            let working = self.working_memory.read();
            for mem in working.all_memories() {
                if seen_ids.insert(mem.id.clone()) {
                    all_memories.push(mem);
                }
            }
        }

        // Collect from session memory (medium priority)
        {
            let session = self.session_memory.read();
            for mem in session.all_memories() {
                if seen_ids.insert(mem.id.clone()) {
                    all_memories.push(mem);
                }
            }
        }

        // Collect from long-term memory (lowest priority - wrap in Arc)
        {
            let longterm_mems = self.long_term_memory.get_all()?;
            for mem in longterm_mems {
                if seen_ids.insert(mem.id.clone()) {
                    all_memories.push(Arc::new(mem));
                }
            }
        }

        Ok(all_memories)
    }

    /// Find a memory by UUID prefix across all tiers.
    ///
    /// Accepts both full UUIDs and 8+ char hex prefixes (as displayed by MCP tools).
    /// Searches working → session → long-term memory with deduplication.
    /// Returns `Err` for ambiguous prefixes (multiple matches).
    pub fn find_memory_by_prefix(&self, id_prefix: &str) -> Result<Option<SharedMemory>> {
        if let Ok(uuid) = uuid::Uuid::parse_str(id_prefix) {
            let target_id = MemoryId(uuid);
            if let Some(memory) = self.cached_tier_copy(&target_id) {
                return Ok(Some(memory));
            }
            return Ok(self.live_long_term(&target_id).map(Arc::new));
        }

        let Some(key_prefixes) = uuid_key_prefixes(id_prefix) else {
            return Ok(None);
        };
        let hex_prefix: String = id_prefix
            .chars()
            .filter(|c| *c != '-')
            .collect::<String>()
            .to_lowercase();
        let id_matches = |id: &MemoryId| id.0.simple().to_string().starts_with(&hex_prefix);

        let mut matches: Vec<SharedMemory> = Vec::new();
        let mut seen: std::collections::HashSet<MemoryId> = std::collections::HashSet::new();
        let tiers = [
            self.working_memory.read().all_memories(),
            self.session_memory.read().all_memories(),
        ];
        for tier_memories in tiers {
            for memory in tier_memories {
                if id_matches(&memory.id) && seen.insert(memory.id.clone()) {
                    matches.push(memory);
                }
            }
        }

        // Keys only, over the byte range the prefix pins; only the hits are decoded.
        for key_prefix in &key_prefixes {
            for key in self.long_term_memory.scan_prefix_keys(key_prefix)? {
                let Ok(uuid) = uuid::Uuid::from_slice(&key) else {
                    continue;
                };
                let id = MemoryId(uuid);
                if seen.contains(&id) {
                    continue;
                }
                if let Some(memory) = self.live_long_term(&id) {
                    seen.insert(id);
                    matches.push(Arc::new(memory));
                }
            }
        }

        match matches.len() {
            0 => Ok(None),
            1 => Ok(matches.pop()),
            n => Err(anyhow::anyhow!(
                "Ambiguous memory ID prefix '{}': matches {} memories",
                id_prefix,
                n
            )),
        }
    }

    /// The working or session copy of a memory, preferring working.
    fn cached_tier_copy(&self, id: &MemoryId) -> Option<SharedMemory> {
        if let Some(memory) = self.working_memory.read().get(id) {
            return Some(memory);
        }
        self.session_memory.read().get(id)
    }

    /// A long-term record by point read, excluding forgotten ones. An unreadable record is
    /// treated as absent, as the corpus scans treat it.
    fn live_long_term(&self, id: &MemoryId) -> Option<Memory> {
        match self.long_term_memory.get_memory(id) {
            Ok(memory) => memory.filter(|m| !m.is_forgotten()),
            Err(e) => {
                tracing::warn!("memory {} could not be read: {e}", id.0);
                None
            }
        }
    }

    /// Get memories from working memory tier (highest activation, most recent)
    pub fn get_working_memories(&self) -> Vec<SharedMemory> {
        let working = self.working_memory.read();
        working.all_memories()
    }

    /// Get memories from session memory tier (medium-term, consolidated)
    pub fn get_session_memories(&self) -> Vec<SharedMemory> {
        let session = self.session_memory.read();
        session.all_memories()
    }

    /// Get memories from long-term memory tier (persistent, lower activation)
    /// Returns up to `limit` memories to avoid overwhelming responses
    pub fn get_longterm_memories(&self, limit: usize) -> Result<Vec<Memory>> {
        let all = self.long_term_memory.get_all()?;
        Ok(all.into_iter().take(limit).collect())
    }

    /// Compute elaboration quality score for a memory (FIX-R2).
    ///
    /// Measures how well-contextualized a memory is on a 0.0-1.0 scale:
    /// - 0.0 = bare S-rep (raw content, no context, no entities, no threading)
    /// - 1.0 = fully elaborated C-rep (rich context, diverse entities, temporal binding)
    ///
    /// Reference: Ehlers & Clark (2000) — poor elaboration/contextualization at encoding
    /// produces fragmented memories that intrude without temporal grounding.
    fn compute_elaboration_score(memory: &Memory) -> f32 {
        let max_dimensions = 7.0_f32;
        let mut score = 0.0_f32;

        // 1. Context richness (0 or 1): reuse existing context_richness() / 10
        let ctx_richness = memory.context_richness() as f32 / 10.0;
        score += ctx_richness.min(1.0);

        // 2. Entity diversity (0 or 1): more unique entities = better elaboration
        let entity_count = memory.experience.entities.len();
        score += (entity_count as f32 / 5.0).min(1.0);

        // 3. Emotional signals present (0 or 1)
        let has_emotion = memory
            .experience
            .context
            .as_ref()
            .is_some_and(|ctx| ctx.emotional.valence != 0.0 || ctx.emotional.arousal != 0.0);
        if has_emotion {
            score += 1.0;
        }

        // 4. Episode threading (0 or 1): linked to preceding memory
        let has_threading = memory
            .experience
            .context
            .as_ref()
            .is_some_and(|ctx| ctx.episode.preceding_memory_id.is_some());
        if has_threading {
            score += 1.0;
        }

        // 5. Temporal references (0 or 1): has extractable dates/times
        if !memory.experience.temporal_refs.is_empty() {
            score += 1.0;
        }

        // 6. Tags present (0 or 1): intentional classification
        if !memory.experience.tags.is_empty() {
            score += 1.0;
        }

        // 7. Content density (0 or 1): information per word (entities/words ratio)
        let word_count = memory.experience.content.split_whitespace().count();
        let density = if word_count > 0 {
            entity_count as f32 / word_count as f32
        } else {
            0.0
        };
        score += (density * 10.0).min(1.0);

        (score / max_dimensions).clamp(0.0, 1.0)
    }

    /// Calculate importance of an experience using multi-factor analysis
    fn calculate_importance(&self, experience: &Experience) -> f32 {
        let mut factors = Vec::new();

        // Factor 1: Experience type base score (0.0 - 0.3)
        let type_score = match experience.experience_type {
            ExperienceType::Decision => 0.3,
            ExperienceType::Error => 0.25,
            ExperienceType::Learning => 0.25,
            ExperienceType::Discovery => 0.2,
            ExperienceType::Pattern => 0.2,
            ExperienceType::Task => 0.15,
            ExperienceType::Conversation => 0.1,
            ExperienceType::Context => 0.1,
            _ => 0.05,
        };
        factors.push(("type", type_score));

        // Factor 2: Content richness (0.0 - 0.25)
        let _content_length = experience.content.len();
        let word_count = experience.content.split_whitespace().count();
        let richness_score = if word_count > 50 {
            0.25
        } else if word_count > 20 {
            0.15
        } else if word_count > 5 {
            0.08
        } else {
            0.02
        };
        factors.push(("richness", richness_score));

        // Factor 3: Entity density (0.0 - 0.2)
        let entity_score = if experience.entities.len() > 10 {
            0.2
        } else if experience.entities.len() > 5 {
            0.15
        } else if experience.entities.len() > 2 {
            0.1
        } else if !experience.entities.is_empty() {
            0.05
        } else {
            0.0
        };
        factors.push(("entities", entity_score));

        // Factor 4: Context depth (0.0 - 0.2)
        let context_score = if let Some(ctx) = &experience.context {
            let mut score: f32 = 0.0;

            // Rich semantic context
            if !ctx.semantic.concepts.is_empty() {
                score += 0.05;
            }
            if !ctx.semantic.tags.is_empty() {
                score += 0.03;
            }
            if !ctx.semantic.related_concepts.is_empty() {
                score += 0.04;
            }

            // Project/workspace context
            if ctx.project.project_id.is_some() {
                score += 0.03;
            }

            // Code context
            if ctx.code.current_file.is_some() {
                score += 0.03;
            }

            // Document citations
            if !ctx.document.citations.is_empty() {
                score += 0.02;
            }

            score.min(0.2)
        } else {
            0.0
        };
        factors.push(("context", context_score));

        // Factor 5: Metadata signals (0.0 - 0.15)
        let mut metadata_score: f32 = 0.0;

        if experience.metadata.contains_key("priority") {
            if let Some(priority) = experience.metadata.get("priority") {
                metadata_score += match priority.as_str() {
                    "critical" => 0.15,
                    "high" => 0.10,
                    "medium" => 0.05,
                    _ => 0.0,
                };
            }
        }

        if experience.metadata.contains_key("unexpected") {
            metadata_score += 0.08;
        }

        if experience.metadata.contains_key("breakthrough") {
            metadata_score += 0.12;
        }

        if experience.metadata.get("role") == Some(&"user".to_string()) {
            metadata_score += 0.02; // User messages slightly more important
        }

        factors.push(("metadata", metadata_score.min(0.15)));

        // Factor 6: Embeddings quality (0.0 - 0.1)
        let embedding_score = if let Some(emb) = &experience.embeddings {
            if emb.len() >= 384 {
                // Full embedding vector
                0.1
            } else {
                0.05
            }
        } else {
            0.0
        };
        factors.push(("embeddings", embedding_score));

        // Factor 7: Content quality indicators (0.0 - 0.1)
        let content_lower = experience.content.to_lowercase();
        let mut quality_score: f32 = 0.0;

        // Technical terms indicate higher quality
        let technical_terms = [
            "algorithm",
            "architecture",
            "implementation",
            "optimization",
            "performance",
            "security",
            "database",
            "api",
            "framework",
        ];
        for term in &technical_terms {
            if content_lower.contains(term) {
                quality_score += 0.015;
            }
        }

        // Questions indicate learning/discovery
        if content_lower.contains('?') {
            quality_score += 0.02;
        }

        // Code snippets indicate actionable content
        if experience.content.contains("```")
            || experience.content.contains("fn ")
            || experience.content.contains("function ")
            || experience.content.contains("class ")
        {
            quality_score += 0.03;
        }

        factors.push(("quality", quality_score.min(0.1)));

        // Aggregate all factors
        let importance: f32 = factors.iter().map(|(_, score)| score).sum();

        // Ensure importance is in valid range [0.0, 1.0]
        let importance = importance.clamp(0.0, 1.0);

        // Log importance calculation for transparency
        if importance > 0.7 {
            debug!("High importance memory: {:.2} (type={:.2}, richness={:.2}, entities={:.2}, context={:.2})",
                importance,
                factors.iter().find(|(k, _)| *k == "type").map(|(_, v)| v).unwrap_or(&0.0),
                factors.iter().find(|(k, _)| *k == "richness").map(|(_, v)| v).unwrap_or(&0.0),
                factors.iter().find(|(k, _)| *k == "entities").map(|(_, v)| v).unwrap_or(&0.0),
                factors.iter().find(|(k, _)| *k == "context").map(|(_, v)| v).unwrap_or(&0.0)
            );
        }

        importance
    }

    /// Consolidate memories based on Cowan's model (importance + time, not size)
    ///
    /// Tier promotion criteria:
    /// - Working → Session: importance >= 0.4 AND age >= 5 minutes
    /// - Session → LongTerm: importance >= 0.6 AND age >= 1 hour
    ///
    /// Touches only the in-memory tiers, so it is cheap enough for every remember.
    /// Compression of old long-term records runs from heavy maintenance instead.
    fn consolidate_if_needed(&self) -> Result<()> {
        // Promote eligible memories from working to session (importance + time based)
        self.promote_working_to_session()?;

        // Promote eligible memories from session to long-term (importance + time based)
        self.promote_session_to_longterm()?;

        Ok(())
    }

    /// Move memories from working to session memory (Cowan's model)
    ///
    /// Promotion criteria: importance >= TIER_PROMOTION_WORKING_IMPORTANCE
    /// AND age >= TIER_PROMOTION_WORKING_AGE_SECS
    fn promote_working_to_session(&self) -> Result<()> {
        let now = chrono::Utc::now();
        let min_age = chrono::Duration::seconds(TIER_PROMOTION_WORKING_AGE_SECS);

        // Find eligible memories (importance + time threshold, with graph-adjusted threshold)
        let to_promote: Vec<SharedMemory> = {
            let working = self.working_memory.read();
            working
                .all_memories()
                .into_iter()
                .filter(|m| {
                    let age = now - m.created_at;
                    let importance = m.importance();
                    let threshold =
                        self.graph_adjusted_threshold(m, TIER_PROMOTION_WORKING_IMPORTANCE);
                    importance >= threshold && age >= min_age
                })
                .collect()
        };

        if to_promote.is_empty() {
            return Ok(());
        }

        let count = to_promote.len();

        // Recall's tier trust reads the tier from storage, so the promotion is persisted, and
        // persisted before the tier maps are locked. If the map move then fails, storage
        // already says Session and the next cycle re-promotes.
        let mut promoted: Vec<Memory> = Vec::with_capacity(count);
        for memory in &to_promote {
            let mut promoted_memory = (**memory).clone();
            promoted_memory.promote(); // Working -> Session
            self.long_term_memory.store(&promoted_memory)?;
            promoted.push(promoted_memory);
        }

        let mut working = self.working_memory.write();
        let mut session = self.session_memory.write();

        for (memory, promoted_memory) in to_promote.iter().zip(promoted) {
            self.logger
                .write()
                .log_promoted(&memory.id, "working", "session", count);
            session.add(promoted_memory)?;
            working.remove(&memory.id)?;
        }

        if count > 0 {
            let mut stats = self.stats.write();
            stats.promotions_to_session += count;
            stats.working_memory_count = stats.working_memory_count.saturating_sub(count);
            stats.session_memory_count += count;
            tracing::debug!(
                "Promoted {} memories from working to session (importance >= {}, age >= {}s)",
                count,
                TIER_PROMOTION_WORKING_IMPORTANCE,
                TIER_PROMOTION_WORKING_AGE_SECS
            );
        }
        Ok(())
    }

    /// Move memories from session to long-term storage (Cowan's model)
    ///
    /// Promotion criteria: importance >= TIER_PROMOTION_SESSION_IMPORTANCE
    /// AND age >= TIER_PROMOTION_SESSION_AGE_SECS
    fn promote_session_to_longterm(&self) -> Result<()> {
        let now = chrono::Utc::now();
        let min_age = chrono::Duration::seconds(TIER_PROMOTION_SESSION_AGE_SECS);

        // Find eligible memories (importance + time threshold, with graph-adjusted threshold)
        let to_promote: Vec<SharedMemory> = {
            let session = self.session_memory.read();
            session
                .all_memories()
                .into_iter()
                .filter(|m| {
                    let age = now - m.created_at;
                    let importance = m.importance();
                    let threshold =
                        self.graph_adjusted_threshold(m, TIER_PROMOTION_SESSION_IMPORTANCE);
                    importance >= threshold && age >= min_age
                })
                .collect()
        };

        if to_promote.is_empty() {
            return Ok(());
        }

        let count = to_promote.len();
        let mut session = self.session_memory.write();

        for memory in &to_promote {
            // Log promotion
            self.logger
                .write()
                .log_promoted(&memory.id, "session", "longterm", count);

            // Clone out of Arc and update tier before long-term storage
            let mut owned_memory = (**memory).clone();
            owned_memory.promote(); // Session -> LongTerm

            // Compress if old enough
            let compressed_memory = if self.should_compress(&owned_memory) {
                self.compressor.compress(&owned_memory)?
            } else {
                owned_memory
            };

            // Store in long-term
            self.long_term_memory.store(&compressed_memory)?;

            // PRODUCTION: Index memory in Vamana vector DB for semantic search.
            // Don't fail promotion if indexing fails - memory is still stored
            if let Err(e) = self.retriever.index_memory(&compressed_memory) {
                self.note_index_failure(&compressed_memory.id, &e, "promoted memory");
            }

            // Remove from session
            session.remove(&memory.id)?;
        }

        if count > 0 {
            let mut stats = self.stats.write();
            stats.promotions_to_longterm += count;
            stats.session_memory_count = stats.session_memory_count.saturating_sub(count);
            stats.long_term_memory_count += count;
            tracing::debug!(
                "Promoted {} memories from session to long-term (importance >= {}, age >= {}s)",
                count,
                TIER_PROMOTION_SESSION_IMPORTANCE,
                TIER_PROMOTION_SESSION_AGE_SECS
            );
        }
        Ok(())
    }

    // =========================================================================
    // Memory-Edge Tier Coupling Methods
    // =========================================================================

    /// Calculate graph-adjusted importance threshold for tier promotion (Direction 3).
    ///
    /// Well-connected memories (many L2+ edges) get a discount on the promotion threshold.
    /// Isolated memories (entities but no edges) get a penalty.
    /// Memories with no entities are unaffected (no graph context to evaluate).
    fn graph_adjusted_threshold(&self, memory: &Memory, base_threshold: f32) -> f32 {
        use crate::constants::*;

        let graph = match &self.graph_memory {
            Some(g) => g,
            None => return base_threshold,
        };

        if memory.entity_refs.is_empty() {
            return base_threshold;
        }

        let graph_guard = graph.read();
        let mut l2_plus_count = 0usize;

        for entity_ref in &memory.entity_refs {
            if let Ok(edges) = graph_guard.get_entity_relationships(&entity_ref.entity_id) {
                for edge in &edges {
                    if matches!(
                        edge.tier,
                        crate::graph_memory::EdgeTier::L2Episodic
                            | crate::graph_memory::EdgeTier::L3Semantic
                    ) {
                        l2_plus_count += 1;
                    }
                }
            }
        }

        if l2_plus_count == 0 {
            // Memory has entities but no strong edges — penalize
            base_threshold * (1.0 + GRAPH_HEALTH_NO_EDGES_PENALTY as f32)
        } else {
            // Discount proportional to edge count, capped at saturation
            let ratio = (l2_plus_count as f64 / GRAPH_HEALTH_EDGE_SATURATION).min(1.0);
            base_threshold * (1.0 - (GRAPH_HEALTH_PROMOTION_DISCOUNT * ratio) as f32)
        }
    }

    /// Apply importance boosts to memories whose edges were promoted (Direction 1).
    ///
    /// When an edge promotes from L1→L2 or L2→L3, the memories involved get
    /// a small importance boost, reflecting that they participate in a consolidating
    /// relationship. Uses interior mutability — `set_importance` works through Arc.
    pub fn apply_edge_promotion_boosts(
        &self,
        boosts: &[crate::memory::types::EdgePromotionBoost],
    ) -> Result<usize> {
        let mut applied = 0;

        for boost in boosts {
            let memory_id = match uuid::Uuid::parse_str(&boost.memory_id) {
                Ok(uuid) => MemoryId(uuid),
                Err(_) => continue,
            };

            // Search across tiers: working → session → long-term
            let found = self
                .working_memory
                .read()
                .get(&memory_id)
                .or_else(|| self.session_memory.read().get(&memory_id));

            if let Some(memory) = found {
                let new_importance = (memory.importance() + boost.boost as f32).min(1.0);
                memory.set_importance(new_importance);
                self.record_consolidation_event(ConsolidationEvent::EdgePromotionBoostApplied {
                    memory_id: boost.memory_id.clone(),
                    entity_name: boost.entity_name.clone(),
                    old_tier: boost.old_tier.clone(),
                    new_tier: boost.new_tier.clone(),
                    importance_boost: boost.boost,
                    new_importance: new_importance as f64,
                    timestamp: chrono::Utc::now(),
                });
                applied += 1;
            } else if let Ok(memory) = self.long_term_memory.get(&memory_id) {
                let before = memory.importance();
                let new_importance = (before + boost.boost as f32).min(1.0);
                memory.set_importance(new_importance);
                if let Err(e) = self.long_term_memory.store(&memory) {
                    tracing::debug!(
                        "Failed to persist edge promotion boost for {}: {}",
                        boost.memory_id,
                        e
                    );
                    continue;
                }
                if !memory.is_forgotten() {
                    self.note_importance_change(before, memory.importance());
                }
                self.record_consolidation_event(ConsolidationEvent::EdgePromotionBoostApplied {
                    memory_id: boost.memory_id.clone(),
                    entity_name: boost.entity_name.clone(),
                    old_tier: boost.old_tier.clone(),
                    new_tier: boost.new_tier.clone(),
                    importance_boost: boost.boost,
                    new_importance: new_importance as f64,
                    timestamp: chrono::Utc::now(),
                });
                applied += 1;
            }
        }

        if applied > 0 {
            tracing::debug!(
                "Applied {} edge promotion boosts to memory importance",
                applied
            );
        }

        Ok(applied)
    }

    /// Apply compensatory boost to memories that lost all graph edges (Direction 2).
    ///
    /// When graph decay prunes edges and leaves entities orphaned, the memories
    /// referencing those entities get a small importance boost to prevent immediate
    /// decay death. This gives them one more maintenance cycle to prove value.
    pub fn compensate_orphaned_memories(&self, orphaned_entity_ids: &[String]) -> Result<usize> {
        use crate::constants::ORPHAN_COMPENSATORY_BOOST;

        if orphaned_entity_ids.is_empty() {
            return Ok(0);
        }

        let orphaned_set: std::collections::HashSet<&str> =
            orphaned_entity_ids.iter().map(|s| s.as_str()).collect();

        let mut compensated = 0;

        // Scan working + session memories for references to orphaned entities
        let tiers: Vec<Vec<SharedMemory>> = vec![
            self.working_memory.read().all_memories(),
            self.session_memory.read().all_memories(),
        ];

        for memories in &tiers {
            for memory in memories {
                let entity_count = memory
                    .entity_refs
                    .iter()
                    .filter(|e| orphaned_set.contains(e.entity_id.to_string().as_str()))
                    .count();
                if entity_count > 0 {
                    let new_importance =
                        (memory.importance() + ORPHAN_COMPENSATORY_BOOST as f32).min(1.0);
                    memory.set_importance(new_importance);
                    self.record_consolidation_event(ConsolidationEvent::GraphOrphanDetected {
                        memory_id: memory.id.0.to_string(),
                        entity_count,
                        compensatory_boost: ORPHAN_COMPENSATORY_BOOST,
                        timestamp: chrono::Utc::now(),
                    });
                    compensated += 1;
                }
            }
        }

        if compensated > 0 {
            tracing::debug!(
                "Compensated {} orphaned memories (from {} orphaned entities)",
                compensated,
                orphaned_entity_ids.len()
            );
        }

        Ok(compensated)
    }

    /// Compress long-term records older than `compression_age_days`.
    ///
    /// Each record is re-read and rewritten under the per-user write lock, so a writer
    /// that changed it after the candidate scan is not overwritten with the stale copy;
    /// the lock is released between records so remembers interleave with a long pass.
    /// Returns the number of records compressed.
    fn compress_old_memories(&self) -> Result<usize> {
        let cutoff =
            chrono::Utc::now() - chrono::Duration::days(self.config.compression_age_days as i64);

        let candidates = self.long_term_memory.get_uncompressed_older_than(cutoff)?;

        let mut compressed_count = 0;
        for candidate in candidates {
            let Ok(_write_guard) = self.write_lock.enter() else {
                break;
            };
            let Some(memory) = self.long_term_memory.get_memory(&candidate.id)? else {
                continue;
            };
            if memory.compressed || memory.is_forgotten() || memory.created_at >= cutoff {
                continue;
            }
            let compressed = self.compressor.compress(&memory)?;
            self.long_term_memory.update(&compressed)?;
            self.note_importance_change(memory.importance(), compressed.importance());
            self.stats.write().compressed_count += 1;
            compressed_count += 1;
        }

        Ok(compressed_count)
    }

    /// Check if a memory should be compressed
    fn should_compress(&self, memory: &Memory) -> bool {
        let age = chrono::Utc::now() - memory.created_at;
        age.num_days() > self.config.compression_age_days as i64 && !memory.compressed
    }

    /// Update access count for a memory (handles concurrency properly)
    /// Note: Prefer update_access_count_instrumented() for consolidation tracking
    #[allow(dead_code)]
    fn update_access_count(&self, memory_id: &MemoryId) -> Result<()> {
        // Try updating in working memory first (most common case)
        // Use write lock directly to avoid TOCTOU race condition
        {
            let mut wm = self.working_memory.write();

            if wm.contains(memory_id) {
                // Memory found in working memory - update and return
                return wm
                    .update_access(memory_id)
                    .map_err(|e| anyhow::anyhow!("Failed to update working memory access: {e}"));
            }
        } // Release write lock

        // Try session memory
        {
            let mut sm = self.session_memory.write();

            if sm.contains(memory_id) {
                return sm
                    .update_access(memory_id)
                    .map_err(|e| anyhow::anyhow!("Failed to update session memory access: {e}"));
            }
        } // Release write lock

        // Try long-term memory (has its own internal locking)
        self.long_term_memory
            .update_access(memory_id)
            .map_err(|e| anyhow::anyhow!("Failed to update long-term memory access: {e}"))
    }

    /// Update access count with instrumentation for consolidation events
    ///
    /// Records MemoryStrengthened events when memories are accessed during retrieval,
    /// capturing activation changes for introspection.
    fn update_access_count_instrumented(&self, memory: &SharedMemory, reason: StrengtheningReason) {
        // Capture activation before update
        let activation_before = memory.importance();

        // Perform the actual access update
        memory.update_access();

        // Capture activation after update
        let activation_after = memory.importance();

        // Only record event if activation actually changed
        if (activation_after - activation_before).abs() > f32::EPSILON {
            let content_preview = if memory.experience.content.chars().count() > 50 {
                let truncated: String = memory.experience.content.chars().take(50).collect();
                format!("{}...", truncated)
            } else {
                memory.experience.content.clone()
            };

            let event = ConsolidationEvent::MemoryStrengthened {
                memory_id: memory.id.0.to_string(),
                content_preview,
                activation_before,
                activation_after,
                reason,
                timestamp: chrono::Utc::now(),
            };

            self.consolidation_events.write().push(event);
        }
    }

    /// Clean up graph episodes for a batch of deleted memory IDs (best-effort)
    fn cleanup_graph_for_ids(&self, ids: &[MemoryId]) {
        if ids.is_empty() {
            return;
        }
        if let Some(graph) = &self.graph_memory {
            let graph_guard = graph.read();
            for id in ids {
                if let Err(e) = graph_guard.delete_episode(&id.0) {
                    tracing::debug!("Graph cleanup failed for {}: {}", &id.0.to_string()[..8], e);
                }
            }
        }
    }

    /// Clean up interference records for a batch of deleted memory IDs (best-effort)
    fn cleanup_interference_for_ids(&self, ids: &[MemoryId]) {
        if ids.is_empty() {
            return;
        }
        let mut detector = self.interference_detector.write();
        for id in ids {
            let id_str = id.0.to_string();
            detector.clear_memory(&id_str);
            if let Err(e) = self.long_term_memory.delete_interference_records(&id_str) {
                tracing::debug!(
                    "Interference cleanup failed for {}: {e}",
                    &id_str[..8.min(id_str.len())]
                );
            }
        }
    }

    /// Every long-term record a hard-delete pass must test, soft-forgotten ones included:
    /// `get_all` leaves those out on every engine, so a pass that enumerated through it
    /// would keep a forgotten memory its criterion names. A record that will not decode
    /// cannot be tested and is logged; `cleanup_corrupted` is what removes it.
    fn long_term_memories_for_erasure(&self) -> Result<Vec<Memory>> {
        let mut memories = Vec::new();
        for id in self.long_term_memory.get_all_ids()? {
            match self.long_term_memory.get_memory(&id) {
                Ok(Some(memory)) => memories.push(memory),
                Ok(None) => {}
                Err(e) => tracing::warn!(
                    memory_id = %id.0,
                    error = %e,
                    "long-term record does not decode; an erasure pass cannot test it"
                ),
            }
        }
        Ok(memories)
    }

    /// Forget memories matching a pattern
    ///
    /// Uses validated regex compilation with ReDoS protection
    fn forget_by_pattern(&self, pattern: &str, bm25: Bm25Sync) -> Result<usize> {
        // Use validated pattern compilation with ReDoS protection
        let regex = crate::validation::validate_and_compile_pattern(pattern)
            .map_err(|e| anyhow::anyhow!("Invalid pattern: {e}"))?;
        let mut removed: std::collections::HashSet<MemoryId> = std::collections::HashSet::new();
        let mut deindexed = 0;
        let mut working_removed = 0;
        let mut session_removed = 0;
        let mut long_term_removed = 0;

        // Collect IDs from working memory that match
        let working_ids: Vec<MemoryId> = {
            let working = self.working_memory.read();
            working
                .all_memories()
                .iter()
                .filter(|m| regex.is_match(&m.experience.content))
                .map(|m| m.id.clone())
                .collect()
        };
        // Remove from working memory and vector/BM25 index
        {
            let mut working = self.working_memory.write();
            for id in &working_ids {
                if working.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    working_removed += 1;
                    removed.insert(id.clone());
                }
            }
        }

        // Collect IDs from session memory that match
        let session_ids: Vec<MemoryId> = {
            let session = self.session_memory.read();
            session
                .all_memories()
                .iter()
                .filter(|m| regex.is_match(&m.experience.content))
                .map(|m| m.id.clone())
                .collect()
        };
        // Remove from session memory and vector/BM25 index
        {
            let mut session = self.session_memory.write();
            for id in &session_ids {
                if session.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    session_removed += 1;
                    removed.insert(id.clone());
                }
            }
        }

        // Remove from long-term memory
        let mut lt_ids = Vec::new();
        for memory in self.long_term_memories_for_erasure()? {
            if regex.is_match(&memory.experience.content) {
                lt_ids.push(memory.id.clone());
                deindexed += usize::from(self.retriever.remove_memory(&memory.id));
                self.bm25_remove_direct(&memory.id, bm25);
                self.long_term_memory.delete(&memory.id)?;
                self.note_removed(memory.importance());
                long_term_removed += 1;
                removed.insert(memory.id.clone());
            }
        }

        // Clean up graph episodes and interference records for all deleted memories
        let all_ids: Vec<MemoryId> = working_ids
            .into_iter()
            .chain(session_ids)
            .chain(lt_ids)
            .collect();
        self.cleanup_graph_for_ids(&all_ids);
        self.cleanup_interference_for_ids(&all_ids);

        self.note_bulk_forget(
            removed.len(),
            working_removed,
            session_removed,
            long_term_removed,
            deindexed,
        );
        Ok(removed.len())
    }

    /// Forget memories matching ANY of the specified tags
    pub fn forget_by_tags(&self, tags: &[String]) -> Result<usize> {
        let count = self.forget_by_tags_with(tags, Bm25Sync::Direct)?;
        if count > 0 {
            self.bm25_commit_direct(Bm25Sync::Direct);
        }
        Ok(count)
    }

    fn forget_by_tags_with(&self, tags: &[String], bm25: Bm25Sync) -> Result<usize> {
        let mut removed: std::collections::HashSet<MemoryId> = std::collections::HashSet::new();
        let mut deindexed = 0;
        let mut working_removed = 0;
        let mut session_removed = 0;
        let mut long_term_removed = 0;
        let mut all_deleted_ids = Vec::new();

        // Remove from working memory
        {
            let mut working = self.working_memory.write();
            let ids_to_remove: Vec<MemoryId> = working
                .all_memories()
                .iter()
                .filter(|m| m.experience.tags.iter().any(|t| tags.contains(t)))
                .map(|m| m.id.clone())
                .collect();
            for id in &ids_to_remove {
                if working.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    working_removed += 1;
                    removed.insert(id.clone());
                }
            }
            all_deleted_ids.extend(ids_to_remove);
        }

        // Remove from session memory
        {
            let mut session = self.session_memory.write();
            let ids_to_remove: Vec<MemoryId> = session
                .all_memories()
                .iter()
                .filter(|m| m.experience.tags.iter().any(|t| tags.contains(t)))
                .map(|m| m.id.clone())
                .collect();
            for id in &ids_to_remove {
                if session.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    session_removed += 1;
                    removed.insert(id.clone());
                }
            }
            all_deleted_ids.extend(ids_to_remove);
        }

        // Remove from long-term memory (hard delete for tag-based)
        for memory in self.long_term_memories_for_erasure()? {
            if memory.experience.tags.iter().any(|t| tags.contains(t)) {
                all_deleted_ids.push(memory.id.clone());
                deindexed += usize::from(self.retriever.remove_memory(&memory.id));
                self.bm25_remove_direct(&memory.id, bm25);
                self.long_term_memory.delete(&memory.id)?;
                self.note_removed(memory.importance());
                long_term_removed += 1;
                removed.insert(memory.id.clone());
            }
        }

        // Clean up graph episodes and interference records for all deleted memories
        self.cleanup_graph_for_ids(&all_deleted_ids);
        self.cleanup_interference_for_ids(&all_deleted_ids);

        self.note_bulk_forget(
            removed.len(),
            working_removed,
            session_removed,
            long_term_removed,
            deindexed,
        );
        Ok(removed.len())
    }

    /// Forget memories within a date range (inclusive)
    fn forget_by_date_range(
        &self,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        bm25: Bm25Sync,
    ) -> Result<usize> {
        let mut removed: std::collections::HashSet<MemoryId> = std::collections::HashSet::new();
        let mut deindexed = 0;
        let mut working_removed = 0;
        let mut session_removed = 0;
        let mut long_term_removed = 0;

        // Collect IDs from working memory that match date range
        let working_ids: Vec<MemoryId> = {
            let working = self.working_memory.read();
            working
                .all_memories()
                .iter()
                .filter(|m| m.created_at >= start && m.created_at <= end)
                .map(|m| m.id.clone())
                .collect()
        };
        // Remove from working memory and vector/BM25 index
        {
            let mut working = self.working_memory.write();
            for id in &working_ids {
                if working.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    working_removed += 1;
                    removed.insert(id.clone());
                }
            }
        }

        // Collect IDs from session memory that match date range
        let session_ids: Vec<MemoryId> = {
            let session = self.session_memory.read();
            session
                .all_memories()
                .iter()
                .filter(|m| m.created_at >= start && m.created_at <= end)
                .map(|m| m.id.clone())
                .collect()
        };
        // Remove from session memory and vector/BM25 index
        {
            let mut session = self.session_memory.write();
            for id in &session_ids {
                if session.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    session_removed += 1;
                    removed.insert(id.clone());
                }
            }
        }

        // Remove from long-term memory using storage search
        let memories = self
            .long_term_memory
            .search(storage::SearchCriteria::ByDate { start, end })?;
        let mut lt_ids = Vec::new();
        for memory in memories {
            lt_ids.push(memory.id.clone());
            deindexed += usize::from(self.retriever.remove_memory(&memory.id));
            self.bm25_remove_direct(&memory.id, bm25);
            self.long_term_memory.delete(&memory.id)?;
            if !memory.is_forgotten() {
                self.note_removed(memory.importance());
            }
            long_term_removed += 1;
            removed.insert(memory.id.clone());
        }

        // Clean up graph episodes and interference records for all deleted memories
        let all_ids: Vec<MemoryId> = working_ids
            .into_iter()
            .chain(session_ids)
            .chain(lt_ids)
            .collect();
        self.cleanup_graph_for_ids(&all_ids);
        self.cleanup_interference_for_ids(&all_ids);

        self.note_bulk_forget(
            removed.len(),
            working_removed,
            session_removed,
            long_term_removed,
            deindexed,
        );
        Ok(removed.len())
    }

    /// Forget memories of a specific type
    fn forget_by_type(&self, exp_type: ExperienceType, bm25: Bm25Sync) -> Result<usize> {
        let mut removed: std::collections::HashSet<MemoryId> = std::collections::HashSet::new();
        let mut deindexed = 0;
        let mut working_removed = 0;
        let mut session_removed = 0;
        let mut long_term_removed = 0;

        // Collect IDs from working memory that match type
        let working_ids: Vec<MemoryId> = {
            let working = self.working_memory.read();
            working
                .all_memories()
                .iter()
                .filter(|m| m.experience.experience_type == exp_type)
                .map(|m| m.id.clone())
                .collect()
        };
        // Remove from working memory and vector/BM25 index
        {
            let mut working = self.working_memory.write();
            for id in &working_ids {
                if working.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    working_removed += 1;
                    removed.insert(id.clone());
                }
            }
        }

        // Collect IDs from session memory that match type
        let session_ids: Vec<MemoryId> = {
            let session = self.session_memory.read();
            session
                .all_memories()
                .iter()
                .filter(|m| m.experience.experience_type == exp_type)
                .map(|m| m.id.clone())
                .collect()
        };
        // Remove from session memory and vector/BM25 index
        {
            let mut session = self.session_memory.write();
            for id in &session_ids {
                if session.remove(id).is_ok() {
                    deindexed += usize::from(self.retriever.remove_memory(id));
                    self.bm25_remove_direct(id, bm25);
                    session_removed += 1;
                    removed.insert(id.clone());
                }
            }
        }

        // Remove from long-term memory using storage search
        let memories = self
            .long_term_memory
            .search(storage::SearchCriteria::ByType(exp_type))?;
        let mut lt_ids = Vec::new();
        for memory in memories {
            lt_ids.push(memory.id.clone());
            deindexed += usize::from(self.retriever.remove_memory(&memory.id));
            self.bm25_remove_direct(&memory.id, bm25);
            self.long_term_memory.delete(&memory.id)?;
            if !memory.is_forgotten() {
                self.note_removed(memory.importance());
            }
            long_term_removed += 1;
            removed.insert(memory.id.clone());
        }

        // Clean up graph episodes and interference records for all deleted memories
        let all_ids: Vec<MemoryId> = working_ids
            .into_iter()
            .chain(session_ids)
            .chain(lt_ids)
            .collect();
        self.cleanup_graph_for_ids(&all_ids);
        self.cleanup_interference_for_ids(&all_ids);

        self.note_bulk_forget(
            removed.len(),
            working_removed,
            session_removed,
            long_term_removed,
            deindexed,
        );
        Ok(removed.len())
    }

    /// Stats after a bulk forget. A memory counts once however many tiers held a copy of it,
    /// as `remember` counted it once; `deindexed` is the vector entries actually removed.
    fn note_bulk_forget(
        &self,
        memories: usize,
        working: usize,
        session: usize,
        long_term: usize,
        deindexed: usize,
    ) {
        let mut stats = self.stats.write();
        stats.total_memories = stats.total_memories.saturating_sub(memories);
        stats.working_memory_count = stats.working_memory_count.saturating_sub(working);
        stats.session_memory_count = stats.session_memory_count.saturating_sub(session);
        stats.long_term_memory_count = stats.long_term_memory_count.saturating_sub(long_term);
        stats.vector_index_count = stats.vector_index_count.saturating_sub(deindexed);
    }

    /// Forget ALL memories for a user (GDPR compliance - right to erasure)
    ///
    /// WARNING: This is a destructive operation. All memories across all tiers
    /// will be permanently deleted. This cannot be undone.
    fn forget_all(&self, bm25: Bm25Sync) -> Result<usize> {
        // Deletion order: graph → long-term → session → working → stats
        // This is fail-safe: if we crash mid-way, the most durable data
        // (graph/long-term) is already deleted. Working/session memory is
        // ephemeral and will be empty on restart anyway.

        // A memory counts once however many tiers held a copy of it.
        let mut erased: std::collections::HashSet<MemoryId> = std::collections::HashSet::new();

        // Step 1: Clear knowledge graph first (GDPR - complete erasure)
        // Graph references memories, so clean references before deleting memories
        if let Some(graph) = &self.graph_memory {
            match graph.read().clear_all() {
                Ok((entities, relationships, episodes)) => {
                    tracing::info!(
                        entities,
                        relationships,
                        episodes,
                        "Graph cleared during forget_all"
                    );
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to clear knowledge graph during forget_all");
                    // Continue — graph cleanup is best-effort for GDPR
                }
            }
        }

        // Step 2: Clear long-term memory (persistent, most important to delete). By id,
        // not through get_all: that leaves soft-forgotten records out, and an erasure
        // must also reach a record that no longer decodes.
        let long_term_ids = self.long_term_memory.get_all_ids()?;
        for id in &long_term_ids {
            let live_importance = self
                .long_term_memory
                .get(id)
                .ok()
                .filter(|memory| !memory.is_forgotten())
                .map(|memory| memory.importance());
            self.retriever.remove_memory(id);
            self.bm25_remove_direct(id, bm25);
            self.long_term_memory.delete(id)?;
            if let Some(importance) = live_importance {
                self.note_removed(importance);
            }
        }
        erased.extend(long_term_ids);

        // Step 3: Clear session memory (ephemeral — lost on restart anyway)
        let session_ids: Vec<MemoryId> = {
            let session = self.session_memory.read();
            session
                .all_memories()
                .iter()
                .map(|m| m.id.clone())
                .collect()
        };
        for id in &session_ids {
            self.retriever.remove_memory(id);
            self.bm25_remove_direct(id, bm25);
        }
        {
            let mut session = self.session_memory.write();
            session.clear();
        }
        erased.extend(session_ids);

        // Step 4: Clear working memory (ephemeral — lost on restart anyway)
        let working_ids: Vec<MemoryId> = {
            let working = self.working_memory.read();
            working
                .all_memories()
                .iter()
                .map(|m| m.id.clone())
                .collect()
        };
        for id in &working_ids {
            self.retriever.remove_memory(id);
            self.bm25_remove_direct(id, bm25);
        }
        {
            let mut working = self.working_memory.write();
            working.clear();
        }
        erased.extend(working_ids);

        // Step 5: Commit BM25 deletions
        self.bm25_commit_direct(bm25);

        // Step 6: Clear semantic facts (GDPR — knowledge derived from memories)
        {
            // The fact stores write the DEFAULT keyspace on both engines, so that is the
            // keyspace enumerated here, through the same handle they write with. It was
            // once `scan_prefix_keys`, which on redb reads the memories table: every
            // fact survived an erasure there while the step logged success.
            let default_keyspace = self.long_term_memory.default_key_value_store();
            let mut batch = crate::storage::WriteBatch::new();
            let mut facts_deleted = 0usize;
            let mut unenumerated: Vec<&str> = Vec::new();
            for prefix in &[
                "facts:",
                "facts_by_entity:",
                "facts_by_type:",
                "facts_embedding:",
                "temporal_facts:",
            ] {
                match default_keyspace.scan_prefix(prefix.as_bytes(), None) {
                    Ok(rows) => {
                        if *prefix == "facts:" {
                            // `facts:{user}:{fact}:decay` rows sit beside each fact; count facts only.
                            facts_deleted += rows
                                .iter()
                                .filter(|(key, _)| !key.ends_with(b":decay"))
                                .count();
                        }
                        for (key, _) in rows {
                            batch.delete(key);
                        }
                    }
                    // `.flatten()` used to drop these silently, so a prefix that
                    // could not be read left its facts in place and the step still
                    // logged success. An erasure that cannot enumerate must not
                    // report as one.
                    Err(e) => {
                        tracing::error!(prefix = %prefix, error = %e,
                            "could not enumerate keys for erasure");
                        unenumerated.push(prefix);
                    }
                }
            }
            if !batch.is_empty() {
                match self.long_term_memory.write_batch(&batch) {
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to clear facts during forget_all");
                    }
                    // Deliberately still partial-erases when a prefix failed: leaving
                    // the readable facts in place as well helps nobody. What it must
                    // never do is call that outcome complete.
                    Ok(()) if !unenumerated.is_empty() => {
                        tracing::error!(facts_deleted, skipped = ?unenumerated,
                            "forget_all erasure INCOMPLETE — these prefixes were not enumerated \
                             and their facts remain");
                    }
                    Ok(()) => {
                        tracing::info!(facts_deleted, "Semantic facts cleared during forget_all");
                    }
                }
            } else if !unenumerated.is_empty() {
                tracing::error!(skipped = ?unenumerated,
                    "forget_all erased NOTHING — no prefix could be enumerated");
            }
        }

        // Step 7: Clear interference history (in-memory + persisted)
        {
            let mut detector = self.interference_detector.write();
            *detector = replay::InterferenceDetector::new();
        }
        if let Err(e) = self.long_term_memory.clear_all_interference_records() {
            tracing::warn!(error = %e, "Failed to clear interference records during forget_all");
        }

        // Step 8: Reset stats last (reflects final state)
        {
            let mut stats = self.stats.write();
            stats.total_memories = 0;
            stats.working_memory_count = 0;
            stats.session_memory_count = 0;
            stats.long_term_memory_count = 0;
            stats.vector_index_count = 0;
        }

        Ok(erased.len())
    }

    /// Show memory visualization (ASCII art of memory graph)
    pub fn show_visualization(&self) {
        self.logger.read().show_visualization();
    }

    /// Export memory graph as DOT file for Graphviz
    pub fn export_graph(&self, path: &std::path::Path) -> Result<()> {
        self.logger.read().export_dot(path)
    }

    /// Get visualization statistics
    pub fn get_visualization_stats(&self) -> GraphStats {
        self.logger.read().get_stats()
    }

    /// Refuse every later create, upsert, embedding write-back and compression step with
    /// [`write_gate::WritesClosed`], after waiting for the one in progress. Shutdown calls
    /// this before the flush so the flush is the last write. There is no reopen: the
    /// process is exiting.
    pub fn close_writes(&self) {
        self.write_lock.close();
    }

    pub fn writes_closed(&self) -> bool {
        self.write_lock.is_closed()
    }

    /// Flush long-term storage to ensure data persistence (critical for graceful shutdown)
    pub fn flush_storage(&self) -> Result<()> {
        // Flush RocksDB storage
        self.long_term_memory.flush()?;

        // Persist vector index and ID mapping for restart recovery
        self.retriever.save()?;

        Ok(())
    }

    /// The rocksdb engine handle for the comprehensive backup path, or None
    /// when this system is not rocksdb-backed.
    ///
    /// Named for its ONE consumer: create_comprehensive_backup_with_staged_intent_log
    /// is a rocksdb BackupEngine facility with no redb analogue — the redb route
    /// is export/import. Do not reach through this for anything else; every
    /// other access goes through the storage traits. Reads the field captured
    /// at construction rather than the store, so it survives long_term_memory
    /// becoming a trait object.
    pub fn rocksdb_for_comprehensive_backup(&self) -> Option<crate::storage::RocksDbHandle> {
        self.rocksdb_backup_db.clone()
    }

    #[cfg(feature = "storage-redb")]
    pub fn attach_redb_backup_db(&mut self, database: Arc<::redb::Database>) {
        self.redb_backup_db = Some(database);
    }

    #[cfg(feature = "storage-redb")]
    pub fn redb_for_backup(&self) -> Option<Arc<::redb::Database>> {
        self.redb_backup_db.clone()
    }

    /// Advanced search using storage criteria
    pub fn advanced_search(&self, criteria: storage::SearchCriteria) -> Result<Vec<Memory>> {
        self.long_term_memory.search(criteria)
    }

    /// Get memory by ID from long-term storage
    pub fn get_memory(&self, id: &MemoryId) -> Result<Memory> {
        self.long_term_memory.get(id)
    }

    /// The tenant's primary store, for a reader that must not hold this system's lock.
    pub fn primary_store(&self) -> Arc<dyn crate::storage::PrimaryMemoryStore> {
        Arc::clone(&self.long_term_memory)
    }

    /// Get all memory IDs from long-term storage.
    ///
    /// Used by dream replay and other bulk operations that need to sample
    /// random memories without loading their full content.
    pub fn get_long_term_ids(&self) -> Result<Vec<MemoryId>> {
        self.long_term_memory.get_all_ids()
    }

    /// Update a memory in storage with full re-indexing
    ///
    /// This properly updates the memory by:
    /// 1. Removing stale secondary indices and re-storing in RocksDB
    /// 2. Re-indexing in vector DB (semantic search) if embeddings changed
    /// 3. Re-indexing in BM25 (keyword/hybrid search)
    /// 4. Updating working/session memory caches if the memory is cached
    ///
    /// BM25 is rewritten only when the indexed text (content, tags, entities)
    /// differs from the stored record: most callers change importance, anchor
    /// state, validity or embeddings, and re-indexing those cost a tantivy
    /// commit per call for an identical document.
    pub fn update_memory(&self, memory: &Memory) -> Result<()> {
        self.update_memory_with(memory, Bm25Sync::Direct)
    }

    /// [`Self::update_memory`] for a caller that journals the write: the
    /// caller MUST journal an `IntentPayload::Update` carrying `memory`, whose
    /// BM25 projection re-indexes it. Nothing is written to BM25 here.
    pub fn update_memory_journaled(&self, memory: &Memory) -> Result<()> {
        self.update_memory_with(memory, Bm25Sync::Journaled)
    }

    fn update_memory_with(&self, memory: &Memory, bm25: Bm25Sync) -> Result<()> {
        let memory_id = memory.id.clone();

        let reindex_bm25 = bm25 == Bm25Sync::Direct
            && match self.long_term_memory.get_memory(&memory_id) {
                Ok(Some(previous)) => bm25_text_differs(&previous, memory),
                Ok(None) | Err(_) => true,
            };

        // Update in storage (removes old indices, re-stores with fresh indices)
        self.long_term_memory.update(memory)?;

        // Re-index in vector DB with updated embeddings
        if let Err(e) = self.retriever.reindex_memory(memory) {
            self.note_index_failure(&memory_id, &e, "updated memory");
        }

        if reindex_bm25 {
            self.bm25_index_direct(memory, Bm25Sync::Direct);
            self.bm25_commit_direct(Bm25Sync::Direct);
        }

        // Update in working/session memory caches if present
        {
            let mut working = self.working_memory.write();
            if working.contains(&memory_id) {
                let _ = working.remove(&memory_id);
                let _ = working.add_shared(std::sync::Arc::new(memory.clone()));
            }
        }
        {
            let mut session = self.session_memory.write();
            if session.contains(&memory_id) {
                let _ = session.remove(&memory_id);
                let _ = session.add_shared(std::sync::Arc::new(memory.clone()));
            }
        }

        Ok(())
    }

    /// Store and vector-index replicated snapshots. BM25 is left to the intent-log
    /// projection: replication journals every frame after this returns, and the
    /// projection is the only BM25 writer for journaled writes.
    ///
    /// The records are written in one atomic store write (one commit and sync for a
    /// follower's page, not one per memory), so `memories` should name each id once.
    ///
    /// A snapshot is indexed with its primary vector only when that is in this corpus's
    /// space. A leader whose embedding migration rewrote its records without journaling them
    /// still logs the old model's vector for every memory not written since. Such a snapshot
    /// takes the stored vector when the stored record has the same content; else its other
    /// vectors are indexed where an index holds their space and the embed queue gives it one
    /// here.
    pub fn upsert_memories(&self, memories: &[Memory]) -> Result<usize> {
        self.upsert_snapshots(memories)
            .map(|refitted| refitted.len())
    }

    /// [`Self::upsert_memories`], returning for each of `memories`, in order, the record
    /// as stored when its vector was refitted and `None` when it was stored as given. A
    /// caller that journals the snapshots journals the refitted ones, so its log holds
    /// what its store holds.
    pub fn upsert_snapshots(&self, memories: &[Memory]) -> Result<Vec<Option<Memory>>> {
        let index_space = self.retriever.index_space();
        let holds_own_vector = |memory: &Memory| {
            memory.experience.primary_space(Some(&index_space)).as_ref() == Some(&index_space)
        };
        let mut fitted: Vec<Memory> = Vec::with_capacity(memories.len());
        let mut vectors_kept: Vec<bool> = Vec::with_capacity(memories.len());
        let mut refitted: Vec<Option<Memory>> = Vec::with_capacity(memories.len());
        for memory in memories {
            let indexed = self.retriever.is_indexed(&memory.id);
            // Read only when it can matter: a replay's new memories, with their vector, are
            // neither indexed nor waiting for one.
            let stored = if indexed || !holds_own_vector(memory) {
                self.long_term_memory.get(&memory.id).ok()
            } else {
                None
            };
            let given = memory;
            let memory = self.fit_snapshot_vector(given, stored.as_ref());
            refitted.push(
                (memory.experience.embeddings != given.experience.embeddings)
                    .then(|| memory.clone()),
            );
            // A snapshot that leaves the vectors' inputs as stored (an anchor, an access,
            // a tag change) keeps the indexed vectors: a reindex soft-deletes and re-adds
            // them, and a replica applying every snapshot grew 18.7 vectors per memory.
            vectors_kept.push(
                indexed
                    && stored.is_some_and(|stored| {
                        keeps_vectors(&stored, &memory.experience.content)
                            && stored.experience.embeddings == memory.experience.embeddings
                    }),
            );
            fitted.push(memory);
        }
        self.long_term_memory.update_many(&fitted)?;
        for (memory, vectors_kept) in fitted.into_iter().zip(vectors_kept) {
            if !vectors_kept && holds_own_vector(&memory) {
                if let Err(e) = self.retriever.reindex_memory(&memory) {
                    tracing::warn!(
                        "Failed to reindex memory {} in vector DB: {e:#}",
                        memory.id.0
                    );
                    if let Err(record_err) = self.embedding_backlog.record(
                        &memory.id,
                        embedding_backlog::EnqueueReason::IndexFailed,
                        Some(&format!("{e:#}")),
                    ) {
                        tracing::error!(
                            "embedding backlog: could not record {}: {record_err}",
                            memory.id.0
                        );
                    }
                }
            } else if !vectors_kept {
                // No vector in this corpus's space: its other vectors are indexed where an index
                // holds their space, and the queue embeds it here, a batch at a time.
                self.retriever.reindex_other_spaces(&memory);
                if !memory.is_forgotten() {
                    self.enqueue_replica_embedding(&memory.id);
                }
            }
            self.record_turn_successor(&memory);
            let shared = std::sync::Arc::new(memory);
            {
                let mut working = self.working_memory.write();
                if working.contains(&shared.id) {
                    let _ = working.remove(&shared.id);
                    let _ = working.add_shared(std::sync::Arc::clone(&shared));
                }
            }
            {
                let mut session = self.session_memory.write();
                if session.contains(&shared.id) {
                    let _ = session.remove(&shared.id);
                    let _ = session.add_shared(shared);
                }
            }
        }
        Ok(refitted)
    }

    /// `memory` with a primary vector in this corpus's space when the stored record of the
    /// same content holds one and the snapshot does not. A leader that re-embedded its
    /// records without journaling them re-sends the old model's vector with every access;
    /// taking the stored vector spares a re-embed and a reindex per snapshot. The snapshot's
    /// own vector in another space is kept beside it. Otherwise the snapshot is unchanged
    /// and the embed queue gives it a vector here.
    fn fit_snapshot_vector(&self, memory: &Memory, stored: Option<&Memory>) -> Memory {
        let mut memory = memory.clone();
        let index_space = &self.retriever.index_space();
        let given_space = memory.experience.primary_space(Some(index_space));
        if given_space.as_ref() == Some(index_space) {
            return memory;
        }
        let Some(reusable) = stored
            .filter(|s| s.experience.content == memory.experience.content)
            .filter(|s| s.experience.primary_space(Some(index_space)).as_ref() == Some(index_space))
            .and_then(|s| s.experience.embeddings.clone())
        else {
            return memory;
        };
        let displaced = memory.experience.embeddings.take().zip(given_space);
        memory
            .experience
            .set_primary_vector(reusable, index_space.clone());
        // After the slot is restamped: a vector in the slot's own space is not kept twice.
        if let Some((vector, from)) = displaced {
            memory.experience.keep_vector(from, vector);
        }
        tracing::debug!(
            memory_id = %memory.id.0,
            space = %index_space,
            "snapshot took the stored vector of the same content"
        );
        memory
    }

    /// Set or update the parent of a memory for hierarchical organization
    ///
    /// This enables memory trees where memories can have parent-child relationships.
    /// Example: "71-research" -> "algebraic" -> "21×27≡-1"
    ///
    /// Pass `None` as parent_id to remove the parent (make it a root memory).
    pub fn set_memory_parent(
        &self,
        memory_id: &MemoryId,
        parent_id: Option<MemoryId>,
    ) -> Result<()> {
        // Update the persistent copy in long-term storage
        let mut memory = self.long_term_memory.get(memory_id)?;
        memory.set_parent(parent_id.clone());
        self.long_term_memory.update(&memory)?;

        // Also update the in-memory tier copy (working or session) so reads
        // reflect the parent_id immediately without waiting for tier promotion
        let updated = Arc::new(memory);
        {
            let mut wm = self.working_memory.write();
            if wm.contains(memory_id) {
                let _ = wm.remove(memory_id);
                let _ = wm.add_shared(Arc::clone(&updated));
            }
        }
        {
            let mut sm = self.session_memory.write();
            if sm.contains(memory_id) {
                let _ = sm.remove(memory_id);
                let _ = sm.add_shared(Arc::clone(&updated));
            }
        }

        Ok(())
    }

    /// Records on a memory that `todo_id` cites it: the memory half of the todo-memory link.
    pub fn link_related_todo(&self, memory_id: &MemoryId, todo_id: TodoId) -> Result<()> {
        self.mutate_related_todos(memory_id, move |memory| memory.add_related_todo(todo_id))
    }

    /// Drops `todo_id` from a memory's back-links, when the todo stops citing it or is deleted.
    pub fn unlink_related_todo(&self, memory_id: &MemoryId, todo_id: &TodoId) -> Result<()> {
        self.mutate_related_todos(memory_id, |memory| memory.remove_related_todo(todo_id))
    }

    /// Applies a back-link edit to storage and the cached tier copies. Not a full memory
    /// update: only `related_todo_ids` changes, which neither the vector nor the BM25 index
    /// reads, as in [`Self::set_memory_parent`].
    fn mutate_related_todos(
        &self,
        memory_id: &MemoryId,
        edit: impl FnOnce(&mut Memory),
    ) -> Result<()> {
        let mut memory = self.long_term_memory.get(memory_id)?;
        edit(&mut memory);
        self.long_term_memory.update(&memory)?;

        let updated = Arc::new(memory);
        {
            let mut wm = self.working_memory.write();
            if wm.contains(memory_id) {
                let _ = wm.remove(memory_id);
                let _ = wm.add_shared(Arc::clone(&updated));
            }
        }
        {
            let mut sm = self.session_memory.write();
            if sm.contains(memory_id) {
                let _ = sm.remove(memory_id);
                let _ = sm.add_shared(Arc::clone(&updated));
            }
        }
        Ok(())
    }

    /// Agent-initiated tier move. Updates the persistent record's `tier`
    /// field and adjusts hot-cache (working/session) membership to match.
    /// Returns the previous tier so callers can audit the transition.
    ///
    /// Long-term storage is the source of truth — every memory has a row
    /// there regardless of tier. Working/session are Arc caches for
    /// frequently-accessed memories; this method ensures cache membership
    /// matches the new tier:
    ///   - `Working` → present only in `working_memory`
    ///   - `Session` → present only in `session_memory`
    ///   - `LongTerm` / `Archive` → not cached (long-term only)
    ///
    /// Unlike automatic promotion/demotion (which moves one tier at a time),
    /// this method jumps directly to the target tier.
    pub fn move_to_tier(
        &self,
        memory_id: &MemoryId,
        target_tier: MemoryTier,
    ) -> Result<MemoryTier> {
        let mut memory = self.long_term_memory.get(memory_id)?;
        let previous_tier = memory.tier;

        if previous_tier == target_tier {
            return Ok(previous_tier);
        }

        memory.tier = target_tier;
        self.long_term_memory.update(&memory)?;

        let shared = Arc::new(memory);

        {
            let mut wm = self.working_memory.write();
            if wm.contains(memory_id) {
                let _ = wm.remove(memory_id);
            }
        }
        {
            let mut sm = self.session_memory.write();
            if sm.contains(memory_id) {
                let _ = sm.remove(memory_id);
            }
        }

        match target_tier {
            MemoryTier::Working => {
                let _ = self.working_memory.write().add_shared(Arc::clone(&shared));
            }
            MemoryTier::Session => {
                let _ = self.session_memory.write().add_shared(Arc::clone(&shared));
            }
            MemoryTier::LongTerm | MemoryTier::Archive => {
                // long-term storage is the canonical home; no cache entry needed
            }
        }

        tracing::info!(
            memory_id = %memory_id.0,
            from = ?previous_tier,
            to = ?target_tier,
            "Agent-initiated tier move"
        );

        Ok(previous_tier)
    }

    /// Toggle the `anchored` flag on a memory and persist. Anchored memories
    /// resist automatic decay below `ANCHOR_IMPORTANCE_FLOOR` and are skipped
    /// during compression — used by agents to pin critical facts.
    pub fn set_memory_anchor(&self, memory_id: &MemoryId, anchored: bool) -> Result<()> {
        let memory = self.long_term_memory.get(memory_id)?;
        memory.set_anchored(anchored);
        self.update_memory(&memory)?;
        Ok(())
    }

    /// Construct a transient handle to the ACL store backed by the same
    /// RocksDB instance. Cheap — just clones an `Arc<DB>` — and lets
    /// callers grant / revoke / inspect ACLs without holding a long-lived
    /// MemoryAclStore.
    pub fn acl_store(&self) -> acl::MemoryAclStore {
        acl::MemoryAclStore::new(self.long_term_memory.default_key_value_store())
    }

    /// Check whether `viewer_user_id` is allowed to read a memory owned by
    /// `owner_user_id`. The owner always passes; other users pass only if
    /// the ACL record grants them read or write.
    pub fn can_read_memory(
        &self,
        owner_user_id: &str,
        viewer_user_id: &str,
        memory_id: &MemoryId,
    ) -> Result<bool> {
        if owner_user_id == viewer_user_id {
            return Ok(true);
        }
        self.acl_store()
            .can_read(owner_user_id, memory_id, viewer_user_id)
    }

    /// Authenticated memory read. Returns `Err` if the viewer lacks ACL
    /// permission. Use this at API boundaries when a cross-user request is
    /// possible; the existing `get_memory` stays for owner-internal use
    /// (consolidation, maintenance, etc.).
    pub fn get_memory_for_viewer(
        &self,
        owner_user_id: &str,
        viewer_user_id: &str,
        memory_id: &MemoryId,
    ) -> Result<Memory> {
        if !self.can_read_memory(owner_user_id, viewer_user_id, memory_id)? {
            return Err(anyhow::anyhow!(
                "ACL: viewer '{viewer_user_id}' is not allowed to read \
                 memory {} owned by '{owner_user_id}'",
                memory_id.0
            ));
        }
        self.get_memory(memory_id)
    }

    /// Symmetric write check for cross-user writes.
    pub fn can_write_memory(
        &self,
        owner_user_id: &str,
        actor_user_id: &str,
        memory_id: &MemoryId,
    ) -> Result<bool> {
        if owner_user_id == actor_user_id {
            return Ok(true);
        }
        self.acl_store()
            .can_write(owner_user_id, memory_id, actor_user_id)
    }

    /// Get children of a memory
    pub fn get_memory_children(&self, parent_id: &MemoryId) -> Result<Vec<Memory>> {
        self.long_term_memory.get_children(parent_id)
    }

    /// Get ancestors (parent chain) of a memory
    pub fn get_memory_ancestors(&self, memory_id: &MemoryId) -> Result<Vec<Memory>> {
        self.long_term_memory.get_ancestors(memory_id)
    }

    /// Get full hierarchy context (ancestors, memory, children)
    pub fn get_memory_hierarchy(
        &self,
        memory_id: &MemoryId,
    ) -> Result<(Vec<Memory>, Memory, Vec<Memory>)> {
        self.long_term_memory.get_hierarchy_context(memory_id)
    }

    /// Decompress a memory
    pub fn decompress_memory(&self, memory: &Memory) -> Result<Memory> {
        self.compressor.decompress(memory)
    }

    /// Whether the memory's full content is recoverable (see `CompressionPipeline::is_lossless`).
    pub fn memory_is_lossless(&self, memory: &Memory) -> bool {
        self.compressor.is_lossless(memory)
    }

    /// Storage statistics from a full read of the store, which also re-bases the totals
    /// `stats()` reports.
    pub fn get_storage_stats(&self) -> Result<storage::StorageStats> {
        let mut outcome = Err(anyhow::anyhow!("storage statistics were not read"));
        self.reconcile_stored_totals(|| {
            outcome = self.long_term_memory.get_stats();
            outcome
                .as_ref()
                .ok()
                .map(|s| (s.total_count, f64::from(s.importance_sum)))
        });
        outcome
    }

    /// Get uncompressed old memories
    pub fn get_uncompressed_older_than(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
    ) -> Result<Vec<Memory>> {
        self.long_term_memory.get_uncompressed_older_than(cutoff)
    }

    /// Rebuild vector index from all existing long-term memories (startup initialization)
    pub fn rebuild_vector_index(&self) -> Result<()> {
        self.retriever.rebuild_index()
    }

    /// Repair vector index by finding and re-indexing orphaned memories
    ///
    /// Orphaned memories are those stored in RocksDB but missing from the vector index.
    /// This can happen if embedding generation fails during record().
    ///
    /// Returns: (total_storage, indexed, repaired, failed)
    pub fn repair_vector_index(&self) -> Result<(usize, usize, usize, usize)> {
        self.repair_vector_index_as(orphan_repair::RepairTrigger::Requested)
    }

    /// [`Self::repair_vector_index`], honouring the orphan repair mode before each memory.
    fn repair_vector_index_as(
        &self,
        trigger: orphan_repair::RepairTrigger,
    ) -> Result<(usize, usize, usize, usize)> {
        let all_memories = self.long_term_memory.get_all()?;
        let total_storage = all_memories.len();
        let indexed_before = self.retriever.len();

        let mut repaired = 0;
        let mut failed = 0;

        // Get set of indexed memory IDs
        let indexed_ids = self.retriever.get_indexed_memory_ids();

        for memory in all_memories {
            // Check if memory is already indexed
            if indexed_ids.contains(&memory.id) {
                continue;
            }

            let boundary = orphan_repair::control().at_boundary(trigger, || {
                if repaired > 0 {
                    if let Err(e) = self.retriever.save() {
                        tracing::error!("Failed to persist repair progress: {}", e);
                    }
                }
            });
            if boundary == orphan_repair::Boundary::Stop {
                tracing::info!(repaired, failed, "Orphan repair turned off; repair stopped");
                break;
            }

            // Memory is orphaned - try to index it
            tracing::info!(
                memory_id = %memory.id.0,
                content_preview = %memory.experience.content.chars().take(50).collect::<String>(),
                "Repairing orphaned memory"
            );

            match self.retriever.index_memory(&memory) {
                Ok(_) => {
                    repaired += 1;
                    tracing::info!(memory_id = %memory.id.0, "Successfully repaired orphaned memory");
                }
                // Queued for a vector in the index's space, not lost.
                Err(e) if retrieval::is_space_mismatch(&e) => {}
                Err(e) => {
                    failed += 1;
                    tracing::error!(
                        memory_id = %memory.id.0,
                        error = %e,
                        "Failed to repair orphaned memory - embedding generation failed"
                    );
                }
            }
        }

        let indexed_after = self.retriever.len();

        // Update stats
        {
            let mut stats = self.stats.write();
            stats.vector_index_count = indexed_after;
        }

        tracing::info!(
            total_storage = total_storage,
            indexed_before = indexed_before,
            indexed_after = indexed_after,
            repaired = repaired,
            failed = failed,
            "Vector index repair completed"
        );

        Ok((total_storage, indexed_after, repaired, failed))
    }

    /// Verify index integrity and return diagnostic information
    ///
    /// Returns a struct with:
    /// - total_storage: memories in RocksDB
    /// - total_indexed: memories in vector index
    /// - orphaned_count: memories missing from index
    /// - orphaned_ids: list of orphaned memory IDs (first 100)
    pub fn verify_index_integrity(&self) -> Result<IndexIntegrityReport> {
        let all_memories = self.long_term_memory.get_all()?;
        let total_storage = all_memories.len();
        let indexed_ids = self.retriever.get_indexed_memory_ids();
        let total_indexed = indexed_ids.len();

        let mut orphaned_ids = Vec::new();
        for memory in &all_memories {
            if !indexed_ids.contains(&memory.id) && orphaned_ids.len() < 100 {
                orphaned_ids.push(memory.id.clone());
            }
        }

        let orphaned_count = total_storage.saturating_sub(total_indexed);

        let is_healthy = orphaned_count == 0;
        Ok(IndexIntegrityReport {
            total_storage,
            total_indexed,
            orphaned_count,
            orphaned_ids,
            is_healthy,
            healthy: is_healthy,
        })
    }

    /// Cleanup corrupted memories that fail to deserialize
    /// Returns the number of entries deleted
    pub fn cleanup_corrupted(&self) -> Result<usize> {
        self.long_term_memory.cleanup_corrupted()
    }

    /// Migrate legacy memories to current format for improved performance
    /// Returns (migrated_count, already_current_count, failed_count)
    pub fn migrate_legacy(&self) -> Result<(usize, usize, usize)> {
        self.long_term_memory.migrate_legacy()
    }

    /// Rebuild vector index from scratch using only valid memories in storage
    /// This removes orphaned index entries and rebuilds with proper ID mappings
    /// Returns (total_memories, total_indexed)
    pub fn rebuild_index(&self) -> Result<(usize, usize)> {
        tracing::info!("Starting full index rebuild from storage");
        self.retriever.rebuild_index()?;
        let indexed = self.retriever.len();
        let storage_count = self.long_term_memory.get_stats()?.total_count;

        // Update stats
        {
            let mut stats = self.stats.write();
            stats.vector_index_count = indexed;
        }

        tracing::info!(
            storage_count = storage_count,
            indexed = indexed,
            "Index rebuild complete"
        );

        Ok((storage_count, indexed))
    }

    /// Re-embed all memories with context-prefixed embeddings (v0.7.2 migration).
    ///
    /// Clears pre-computed embeddings and re-indexes every memory through the
    /// new `extract_searchable_text()` path which prepends `[project | topic | type]`.
    /// Returns (re-embedded count, failed count).
    pub fn reembed_all(&self) -> Result<(usize, usize)> {
        tracing::info!("Starting context-prefix re-embedding migration");
        let result = self.retriever.reembed_all()?;

        // Clear content embedding cache — all entries are now stale
        self.content_cache.invalidate_all();

        // Update stats
        {
            let mut stats = self.stats.write();
            stats.vector_index_count = self.retriever.len();
        }

        tracing::info!(
            reembedded = result.0,
            failed = result.1,
            "Re-embedding migration complete"
        );

        Ok(result)
    }

    pub fn embedding_backlog_report(&self) -> Result<embedding_backlog::BacklogReport> {
        self.embedding_backlog.report()
    }

    /// The corpus's spaces, and whether it is cut off from vector search; see
    /// [`crate::embeddings::space::corpus_orphaned`]. One read for `/health`.
    pub fn space_health(&self) -> Result<(Vec<crate::embeddings::space::SpaceSummary>, bool)> {
        let spaces = self.embedding_spaces()?;
        let stored = self.stats.read().total_memories;
        let orphaned = crate::embeddings::space::corpus_orphaned(stored, &spaces);
        Ok((spaces, orphaned))
    }

    /// Every installed map between spaces.
    pub fn alignments(&self) -> Vec<crate::embeddings::space::RegisteredAlignment> {
        self.retriever.bridges()
    }

    /// Fit, save and install the map from `from` into `to` on the memories holding vectors in
    /// both, and record it in the registry.
    pub fn fit_alignment(
        &self,
        from: &SpaceId,
        to: &SpaceId,
    ) -> Result<crate::embeddings::alignment_spaces::BridgeReport> {
        let report = self.retriever.fit_bridge(from, to)?;
        if let Err(e) = self.refresh_space_registry() {
            tracing::warn!("space registry: could not write: {e}");
        }
        Ok(report)
    }

    /// Write the space registry beside the corpus markers when what it would say has changed.
    /// Returns whether a file was written.
    pub fn refresh_space_registry(&self) -> Result<bool> {
        use crate::embeddings::space::{SpaceRegistry, REGISTRY_VERSION};
        self.refresh_kept_census()?;
        let registry = SpaceRegistry {
            version: REGISTRY_VERSION,
            updated_at: chrono::Utc::now(),
            index_space: self.retriever.index_space(),
            secondary_index_space: self.retriever.secondary_index_space().cloned(),
            spaces: self.embedding_spaces()?,
            alignments: self.alignments(),
        };
        let mut written = self.space_registry_written.lock();
        if written
            .as_ref()
            .is_some_and(|last| last.same_content(&registry))
        {
            return Ok(false);
        }
        registry.write(&self.config.storage_path)?;
        *written = Some(registry);
        Ok(true)
    }

    /// Bring the backlog in line with what is stored and what is indexed. A live memory the
    /// index lacks gets a row whatever path lost it; a row for an indexed or deleted memory goes.
    pub fn reconcile_embedding_backlog(&self) -> Result<embedding_backlog::ReconcileReport> {
        // Mid-migration every memory not yet re-embedded is unindexed by design; the
        // migration, not the backlog, is giving them vectors.
        if self.retriever.is_migrating() {
            return Ok(embedding_backlog::ReconcileReport::default());
        }
        let indexed = self.retriever.get_indexed_memory_ids();
        let mut stored = Vec::new();
        for id in self.long_term_memory.get_all_ids()? {
            if indexed.contains(&id) {
                stored.push(id);
                continue;
            }
            match self.long_term_memory.get(&id) {
                Ok(memory) if memory.is_forgotten() => {}
                Ok(_) => stored.push(id),
                Err(e) => tracing::warn!("embedding backlog reconcile: cannot read {}: {e}", id.0),
            }
        }
        self.embedding_backlog.reconcile(&stored, &indexed)
    }

    /// One attempt to give a backlogged memory its vector. The embedder is probed after a
    /// failure so a host that is down stops the drain, while a memory the embedder refuses on
    /// its own merits stays in the queue with its error.
    fn embed_backlog_outcome(
        &self,
        key: &embedding_backlog::BacklogKey,
        rewritten: &mut Vec<MemoryId>,
    ) -> embedding_backlog::EmbedOutcome {
        use embedding_backlog::EmbedOutcome;
        let memory_id = &key.memory;
        if self.writes_closed() {
            return EmbedOutcome::WritesClosed;
        }
        let memory = match self.long_term_memory.get(memory_id) {
            Ok(memory) if memory.is_forgotten() => return EmbedOutcome::MemoryGone,
            Ok(memory) => memory,
            Err(e) if e.to_string().contains("Memory not found") => {
                return EmbedOutcome::MemoryGone
            }
            Err(e) => return EmbedOutcome::Failed(e.to_string()),
        };
        match &key.space {
            None => {}
            Some(space) if self.retriever.secondary_index_space() == Some(space) => {
                return self.embed_secondary_outcome(memory, rewritten)
            }
            Some(space) => return EmbedOutcome::Failed(format!("no embedder here writes {space}")),
        }
        match self.embed_and_index_journaled(memory_id) {
            Ok(outcome) => {
                for id in outcome.rewritten {
                    if !rewritten.contains(&id) {
                        rewritten.push(id);
                    }
                }
            }
            Err(e) if write_gate::chain_is_writes_closed(&e) => return EmbedOutcome::WritesClosed,
            Err(e) => return EmbedOutcome::Failed(e.to_string()),
        }
        if self.retriever.is_indexed(memory_id) {
            return EmbedOutcome::Indexed;
        }
        let last_error = self
            .embedding_backlog
            .get(memory_id)
            .ok()
            .flatten()
            .and_then(|row| row.last_error)
            .unwrap_or_else(|| "not indexed after embed_and_index".to_string());
        match self.embedder().encode("veld embedder probe") {
            Ok(_) => EmbedOutcome::Failed(last_error),
            Err(probe) => {
                EmbedOutcome::EmbedderUnavailable(format!("{last_error}; probe: {probe}"))
            }
        }
    }

    /// Give a memory a secondary vector in the secondary index's space and index it there.
    fn embed_secondary_outcome(
        &self,
        mut memory: Memory,
        rewritten: &mut Vec<MemoryId>,
    ) -> embedding_backlog::EmbedOutcome {
        use embedding_backlog::EmbedOutcome;
        let text = self.stored_embedding_text(&memory);
        let vector = match self.embedder().encode_secondary(&text) {
            Ok(Some(vector)) => vector,
            Ok(None) => return EmbedOutcome::Failed("no secondary embedder".to_string()),
            Err(e) => {
                return match self.embedder().encode_secondary("veld embedder probe") {
                    Ok(_) => EmbedOutcome::Failed(e.to_string()),
                    Err(probe) => EmbedOutcome::EmbedderUnavailable(format!("{e}; probe: {probe}")),
                }
            }
        };
        let Some(space) = self.embedder().secondary_space_for(&vector) else {
            return EmbedOutcome::Failed("no secondary embedder".to_string());
        };
        memory.experience.set_secondary_vector(vector, space);
        if let Err(e) = self.long_term_memory.update(&memory) {
            return EmbedOutcome::Failed(format!("persisting the secondary vector: {e}"));
        }
        if !rewritten.contains(&memory.id) {
            rewritten.push(memory.id.clone());
        }
        let Some(space) = memory.experience.embedding_space_secondary.clone() else {
            return EmbedOutcome::Failed("the secondary vector names no space".to_string());
        };
        match self.retriever.reindex_space(&memory, &space) {
            Ok(()) => EmbedOutcome::Indexed,
            Err(e) => EmbedOutcome::Failed(e.to_string()),
        }
    }

    /// Queue a memory stored without a vector for the next embedding batch.
    pub fn enqueue_embedding(&self, memory_id: &MemoryId) {
        self.embed_queue.lock().push(memory_id.clone());
    }

    /// How this corpus reads a vector slot that records no space.
    pub fn slot_spaces(&self) -> crate::embeddings::space::SlotSpaces {
        crate::embeddings::space::SlotSpaces {
            primary: self.retriever.index_space(),
            secondary: self.retriever.secondary_index_space().cloned(),
        }
    }

    /// Queue a replicated memory for its vectors in this corpus's spaces, without the write gate.
    pub fn enqueue_replica_embedding(&self, memory_id: &MemoryId) {
        self.embed_queue
            .lock()
            .push_as(memory_id.clone(), EmbedPurpose::Replica);
    }

    /// Read a replicated snapshot's vectors as its leader reads them, then keep in its slots
    /// only what this corpus indexes there. A slot that records no space takes the leader's
    /// space for that slot, or this corpus's own when the leader declares none, as before
    /// spaces existed; a vector in a space this corpus does not write moves to the kept
    /// vectors. Returns whether the snapshot changed.
    pub fn normalise_replicated(
        &self,
        memory: &mut Memory,
        leader: Option<&crate::embeddings::space::SlotSpaces>,
    ) -> bool {
        let own_primary = self.retriever.index_space();
        let own_secondary = self
            .retriever
            .secondary_index_space()
            .cloned()
            .or_else(|| self.embedder().secondary_space());
        let (assumed_primary, assumed_secondary) = match leader {
            Some(spaces) => (spaces.primary.clone(), spaces.secondary.clone()),
            None => (own_primary.clone(), own_secondary.clone()),
        };
        let stamped = memory
            .experience
            .stamp_vector_spaces(Some(&assumed_primary), assumed_secondary.as_ref());
        let moved = memory
            .experience
            .move_foreign_to_kept(&own_primary, own_secondary.as_ref());
        stamped || moved
    }

    /// Note vectors that arrived by replication in spaces this corpus neither writes nor
    /// indexes, and fit a map into each once enough memories hold vectors in both. Until the
    /// queue has given those memories vectors here, that map is how a query reaches them. A fit
    /// that finds too few pairs, because the queue has not caught up, is tried again after
    /// twice as many arrivals.
    pub fn note_replicated_spaces(&self, arrived: &std::collections::BTreeMap<SpaceId, usize>) {
        let index_space = self.retriever.index_space();
        let indexed = self.retriever.spaces();
        let mut due = Vec::new();
        {
            let mut tally = self.replica_spaces.lock();
            for (space, n) in arrived {
                if indexed.contains(space) {
                    continue;
                }
                let t = tally.entry(space.clone()).or_insert(ReplicaTally {
                    arrived: 0,
                    fit_at: REPLICA_BRIDGE_FIRST_FIT,
                });
                t.arrived += n;
                if t.arrived >= t.fit_at {
                    t.fit_at = t.arrived.saturating_mul(2);
                    due.push(space.clone());
                }
            }
        }
        for space in due {
            match self.fit_alignment(&index_space, &space) {
                Ok(report) => tracing::info!(
                    from = %index_space,
                    to = %space,
                    pairs = report.pairs,
                    held_out_cosine = report.held_out_cosine,
                    "replication: fitted a map into the leader's space"
                ),
                Err(e) => {
                    tracing::debug!("replication: no map into {space} yet, will try again: {e:#}")
                }
            }
        }
    }

    /// Memories waiting for the next embedding batch.
    pub fn embed_queue_len(&self) -> usize {
        self.embed_queue.lock().len()
    }

    /// Embed and index up to `max` queued memories with one embedder call. Returns how many it
    /// took off the queue.
    pub fn drain_embed_queue(&self, max: usize) -> usize {
        self.drain_embed_queue_with(max, Bm25Sync::Direct).taken
    }

    /// [`Self::drain_embed_queue`] for a caller that journals: it MUST journal an `Update`
    /// snapshot of every memory in [`EmbedDrain::rewritten`].
    pub fn drain_embed_queue_journaled(&self, max: usize) -> EmbedDrain {
        self.drain_embed_queue_with(max, Bm25Sync::Journaled)
    }

    fn drain_embed_queue_with(&self, max: usize, bm25: Bm25Sync) -> EmbedDrain {
        let batch = self.embed_queue.lock().take(max);
        let mut drain = EmbedDrain {
            taken: batch.len(),
            rewritten: Vec::new(),
        };
        if batch.is_empty() {
            return drain;
        }
        for (id, result) in self.embed_and_index_batch(&batch, bm25) {
            match result {
                Ok(outcome) => {
                    for rewritten in outcome.rewritten {
                        if !drain.rewritten.contains(&rewritten) {
                            drain.rewritten.push(rewritten);
                        }
                    }
                }
                Err(e) => tracing::warn!(memory_id = %id.0, "Queued embed_and_index failed: {e}"),
            }
        }
        drain
    }

    /// Embed and index several memories: the primary vectors their memories lack come from one
    /// embedder call (after the content cache), then each memory finishes as
    /// [`Self::embed_and_index`] does. When the call fails, every memory it was for is
    /// recorded in the backlog instead of being retried one by one against a host that is down.
    pub fn embed_and_index_batch(
        &self,
        ids: &[(MemoryId, EmbedPurpose)],
        bm25: Bm25Sync,
    ) -> Vec<(MemoryId, Result<EmbedIndexOutcome>)> {
        let embedder = self.embedder();
        let index_space = self.retriever.index_space();
        let mut precomputed: std::collections::HashMap<MemoryId, (Vec<f32>, SpaceId)> =
            Default::default();
        let mut misses: Vec<(MemoryId, String, [u8; 32])> = Vec::new();
        for (id, _) in ids {
            let Ok(memory) = self.long_term_memory.get(id) else {
                continue;
            };
            if memory.is_forgotten()
                || memory.experience.primary_space(Some(&index_space)).as_ref()
                    == Some(&index_space)
            {
                continue;
            }
            let text = self.stored_embedding_text(&memory);
            let hash = Self::sha256_hash(&text);
            match self.content_cache.get(&hash) {
                Some(cached) => {
                    EMBEDDING_CACHE_CONTENT.with_label_values(&["hit"]).inc();
                    let space = embedder.primary_space_for(&cached);
                    precomputed.insert(id.clone(), (cached, space));
                }
                None => misses.push((id.clone(), text, hash)),
            }
        }
        let mut refused: std::collections::HashSet<MemoryId> = Default::default();
        if !misses.is_empty() {
            EMBEDDING_CACHE_CONTENT
                .with_label_values(&["miss"])
                .inc_by(misses.len() as u64);
            let texts: Vec<&str> = misses.iter().map(|(_, text, _)| text.as_str()).collect();
            match embedder.encode_batch(&texts) {
                Ok(vectors) => {
                    for ((id, _, hash), vector) in misses.into_iter().zip(vectors) {
                        let space = embedder.primary_space_for(&vector);
                        self.content_cache.insert(&space, hash, vector.clone());
                        precomputed.insert(id, (vector, space));
                    }
                    EMBEDDING_CACHE_CONTENT_SIZE.set(self.content_cache.entry_count() as i64);
                }
                Err(e) => {
                    tracing::warn!("Batch embedding of {} memories failed: {e}", misses.len());
                    for (id, _, _) in misses {
                        if let Err(record_err) = self.embedding_backlog.record(
                            &id,
                            embedding_backlog::EnqueueReason::EmbedFailed,
                            Some(&e.to_string()),
                        ) {
                            tracing::error!(
                                "embedding backlog: could not record {}: {record_err}",
                                id.0
                            );
                        }
                        refused.insert(id);
                    }
                }
            }
        }
        ids.iter()
            .filter(|(id, _)| !refused.contains(id))
            .map(|(id, purpose)| {
                let vector = precomputed.remove(id);
                (
                    id.clone(),
                    self.embed_and_index_with(id, vector, bm25, *purpose),
                )
            })
            .collect()
    }

    /// Run the corpus's space migration for up to `budget`, a batch at a time. Returns what it
    /// did; `None` when no migration is pending.
    pub fn run_space_migration(
        &self,
        batch: usize,
        budget: std::time::Duration,
    ) -> Result<Option<space_migration::MigrationStep>> {
        let started = std::time::Instant::now();
        let mut total: Option<space_migration::MigrationStep> = None;
        while let Some(step) = self.space_migration_batch(batch)? {
            let t = total.get_or_insert_with(Default::default);
            t.absorb(step);
            if t.ends_tick() {
                break;
            }
            self.bridge_space_migration()?;
            if started.elapsed() >= budget {
                break;
            }
        }
        if let Some(t) = &total {
            self.save_migrated_index(t);
        }
        Ok(total)
    }

    /// One batch of the corpus's space migration, leaving the vector index unsaved and the
    /// bridge unfitted; see [`retrieval::RetrievalEngine::run_space_migration`]. A caller looping
    /// over batches calls [`Self::bridge_space_migration`] after each that did not end the tick,
    /// and saves once at the end with [`Self::save_migrated_index`].
    pub fn space_migration_batch(
        &self,
        batch: usize,
    ) -> Result<Option<space_migration::MigrationStep>> {
        self.retriever.migrate_space_batch(batch)
    }

    /// See [`retrieval::RetrievalEngine::prepare_space_batch`].
    pub fn prepare_space_batch(&self, batch: usize) -> Result<retrieval::PreparedBatch> {
        self.retriever.prepare_space_batch(batch)
    }

    /// [`Self::space_migration_batch`] with vectors [`Self::prepare_space_batch`] embedded.
    pub fn space_migration_batch_prepared(
        &self,
        batch: usize,
        prepared: retrieval::PreparedBatch,
    ) -> Result<Option<space_migration::MigrationStep>> {
        self.retriever.migrate_space_batch_prepared(batch, prepared)
    }

    /// See [`retrieval::RetrievalEngine::bridge_space_migration`].
    pub fn bridge_space_migration(&self) -> Result<()> {
        self.retriever.bridge_space_migration()
    }

    pub fn save_migrated_index(&self, total: &space_migration::MigrationStep) {
        if total.changed == 0 {
            return;
        }
        if let Err(e) = self.retriever.save() {
            tracing::warn!("space migration: index save failed: {e}");
        }
    }

    /// Retire an embedding space; see [`retrieval::RetrievalEngine::retire_space`].
    pub fn retire_space(&self, space: &SpaceId) -> Result<retrieval::RetireReport> {
        let report = self.retriever.retire_space(space)?;
        *self.kept_census.lock() = None;
        if let Err(e) = self.refresh_space_registry() {
            tracing::warn!("space registry: could not write: {e}");
        }
        Ok(report)
    }

    /// The corpus's space migration, when one was ever recorded.
    pub fn space_migration(&self) -> Option<space_migration::SpaceMigration> {
        self.retriever.space_migration()
    }

    /// Embed and index up to `limit` backlogged memories, oldest first, after a time-boxed run
    /// of any pending space migration. Returns the drain's report and every memory the tick
    /// rewrote (re-embedded by the migration, or [`EmbedIndexOutcome::rewritten`] across the
    /// batch): the caller MUST journal an `Update` snapshot of each.
    pub fn drain_embedding_backlog_journaled(
        &self,
        limit: usize,
    ) -> Result<(embedding_backlog::DrainReport, Vec<MemoryId>)> {
        let mut rewritten: Vec<MemoryId> = Vec::new();
        let note = |ids: Vec<MemoryId>, rewritten: &mut Vec<MemoryId>| {
            for id in ids {
                if !rewritten.contains(&id) {
                    rewritten.push(id);
                }
            }
        };
        let (batch, budget) = space_migration::tick_settings();
        match self.run_space_migration(batch, budget) {
            Ok(Some(step)) => {
                space_migration::log_tick(&step);
                note(step.rewritten, &mut rewritten);
            }
            Ok(None) => {}
            Err(e) => tracing::warn!("Embedding space migration tick failed: {e:#}"),
        }
        // The primary rows this drain will reach, embedded in one call first; each row then
        // finds its memory indexed and is cleared.
        let mut primary: Vec<(chrono::DateTime<chrono::Utc>, MemoryId)> = self
            .embedding_backlog
            .all()?
            .into_iter()
            .map(|(id, row)| (row.enqueued_at, id))
            .collect();
        primary.sort();
        let ids: Vec<(MemoryId, EmbedPurpose)> = primary
            .into_iter()
            .take(limit)
            .map(|(_, id)| (id, EmbedPurpose::Write))
            .collect();
        // A row the batch clears is one this drain drained: it counts in the report, and it
        // takes its place in `limit`.
        let mut cleared = 0usize;
        if !ids.is_empty() {
            for (id, outcome) in self.embed_and_index_batch(&ids, Bm25Sync::Journaled) {
                if let Ok(outcome) = outcome {
                    note(outcome.rewritten, &mut rewritten);
                }
                if self.retriever.is_indexed(&id)
                    && self.embedding_backlog.get(&id).ok().flatten().is_none()
                {
                    cleared += 1;
                }
            }
        }
        let mut report = self
            .embedding_backlog
            .drain_with(limit.saturating_sub(cleared), |key| {
                self.embed_backlog_outcome(key, &mut rewritten)
            })?;
        report.attempted += cleared;
        report.drained += cleared;
        if let Err(e) = self.refresh_space_registry() {
            tracing::warn!("space registry: could not write: {e}");
        }
        if let Err(e) = self.retriever.save_after_drain(report.drained) {
            tracing::warn!("embedding backlog: index save after drain failed: {e}");
        }
        Ok((report, rewritten))
    }

    /// Save vector index to disk (shutdown persistence)
    /// Uses Vamana persistence format for instant startup on restart
    pub fn save_vector_index(&self, _path: &Path) -> Result<()> {
        self.retriever.save()
    }
    /// Get vector index health information
    ///
    /// Returns metrics about the Vamana index including total vectors,
    /// incremental inserts since last build, and whether rebuild is recommended.
    pub fn index_health(&self) -> retrieval::IndexHealth {
        self.retriever.index_health()
    }

    /// Auto-rebuild vector index if degradation threshold is exceeded
    ///
    /// Returns `Ok(true)` if rebuild was performed, `Ok(false)` if not needed.
    /// Thread-safe: concurrent calls are no-ops while rebuild is in progress.
    /// Rebuild the vector index unconditionally. The harness calls this after
    /// ingest so a quality measurement reads a freshly built index rather than
    /// one mid-degradation, which would attribute an indexing artefact to
    /// retrieval.
    /// Reconcile what is STORED against what is INDEXED.
    ///
    /// The failure counters beside this are the belt: they catch a loss whose
    /// error surfaced. This is the braces, and it is strictly stronger — it
    /// compares populations rather than trusting that every loss announced
    /// itself. It catches a silent drop, a path that never called index at
    /// all, an insert that returned Ok having done nothing, and a commit that
    /// vanished, none of which produce an Err for a counter to see.
    ///
    /// Returns (stored, vector_indexed, lexically_indexed). A caller that
    /// needs its corpus whole — any measurement — compares them and refuses.
    pub fn index_coverage(&self) -> Result<(usize, usize, usize)> {
        let stored = self.long_term_memory.get_all_ids()?.len();
        let vector_indexed = self.retriever.len();
        let lexically_indexed = self.hybrid_search.bm25_doc_count();
        Ok((stored, vector_indexed, lexically_indexed))
    }

    /// [`Self::index_coverage`] with `stored` taken from the maintained count of records
    /// not forgotten instead of a key scan: for probes that run per cached user on every
    /// request. A measurement that must not trust the write paths uses `index_coverage`.
    pub fn index_coverage_cached(&self) -> (usize, usize, usize) {
        (
            self.stored_count(),
            self.retriever.len(),
            self.hybrid_search.bm25_doc_count(),
        )
    }

    /// Index inserts lost during ingest, vector and lexical.
    ///
    /// Non-zero means memories are STORED BUT UNREACHABLE by that route: the
    /// primary store has them and no query can find them. Distinct from a lost
    /// commit, where the document reached the writer and the batch did not
    /// reach disk. Both are handled-and-continued for availability, which is
    /// right for a server and fatal for a measurement.
    pub fn index_failure_counts(&self) -> (u64, u64) {
        (
            self.retriever.vector_index_failure_count(),
            self.hybrid_search.bm25_index_failure_count(),
        )
    }

    /// BM25 commit batches lost during ingest. Non-zero means the searchable
    /// index is missing documents and any recall figure is measured over an
    /// incomplete index.
    pub fn bm25_commit_failure_count(&self) -> u64 {
        self.hybrid_search.bm25_commit_failure_count()
    }

    pub fn force_vector_quality_rebuild(&self) -> Result<()> {
        self.retriever.rebuild_index()
    }

    pub fn auto_rebuild_index_if_needed(&self) -> Result<bool> {
        self.retriever.auto_rebuild_index_if_needed()
    }

    /// Auto-repair index integrity and compact if needed
    ///
    /// Called during maintenance to ensure storage↔index consistency:
    /// 1. Checks index health (fast O(1) operation)
    /// 2. If needs compaction (>30% deleted), triggers auto-rebuild
    /// 3. If orphaned memories detected, repairs them
    ///
    /// This provides eventual consistency between storage and index.
    fn auto_repair_and_compact(&self) {
        // Check index health first (fast operation)
        let health = self.index_health();

        // Auto-compact if deletion ratio exceeds threshold
        if health.needs_compaction {
            tracing::info!(
                "Index compaction triggered: {:.1}% deleted ({} of {} vectors)",
                health.deletion_ratio * 100.0,
                health.deleted_count,
                health.total_vectors
            );
            if let Err(e) = self.auto_rebuild_index_if_needed() {
                tracing::warn!("Index compaction failed: {}", e);
            }
        }

        if let Err(e) = self.retriever.maintain_space_indexes() {
            tracing::warn!("Space index maintenance failed: {e:#}");
        }

        // Check for orphaned memories (stored but not indexed)
        // Only do full scan if we suspect issues (cheap heuristic: counts differ)
        let storage_count = self
            .long_term_memory
            .get_stats()
            .map(|s| s.total_count)
            .unwrap_or(0);
        let index_count = health.total_vectors.saturating_sub(health.deleted_count);

        let repair = orphan_repair::control();
        if storage_count > index_count && !repair.may_start(orphan_repair::RepairTrigger::Automatic)
        {
            tracing::debug!(
                storage_count,
                index_count,
                mode = %repair.mode(),
                "Potential orphaned memories left for later: orphan repair is not on"
            );
        } else if storage_count > index_count {
            // Potential orphans detected - run repair
            let orphan_estimate = storage_count - index_count;
            if orphan_estimate > 0 {
                tracing::info!(
                    "Potential orphaned memories detected: ~{} (storage={}, indexed={})",
                    orphan_estimate,
                    storage_count,
                    index_count
                );
                match self.repair_vector_index_as(orphan_repair::RepairTrigger::Automatic) {
                    Ok((_, _, repaired, failed)) => {
                        if repaired > 0 || failed > 0 {
                            tracing::info!(
                                "Index repair complete: {} repaired, {} failed",
                                repaired,
                                failed
                            );
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Index repair failed: {}", e);
                    }
                }
            }
        }
    }

    /// Perform graph maintenance (decay old edges, prune weak ones)
    ///
    /// Call this periodically (e.g., every hour or on user logout)
    /// to let unused associations naturally fade.
    pub fn graph_maintenance(&self) {
        if let Some(graph) = &self.graph_memory {
            if let Err(e) = graph.read().apply_decay() {
                tracing::debug!("Graph decay maintenance failed: {e}");
            }
        }
    }

    /// Connect extracted facts to the knowledge graph.
    ///
    /// For each fact, ensures all related entities exist as EntityNodes and creates
    /// RelationshipEdges between all pairs. Uses L2Episodic tier because facts are
    /// consolidated knowledge (survived 7-day aging + 2+ supporting memories).
    /// `add_entity` upserts (increments mention_count if existing), and
    /// `add_relationships` strengthens via Hebbian learning if the edge already exists.
    fn connect_facts_to_graph(&self, facts: &[SemanticFact]) {
        let graph = match &self.graph_memory {
            Some(g) => g,
            None => return,
        };
        let graph_guard = graph.read();
        let mut resolver = WriteEntityResolver::new(&graph_guard);
        let now = chrono::Utc::now();
        let mut entities_added = 0;
        let mut edges_added = 0;
        let mut edges = Vec::new();

        // Collect all unique entity names across all facts for batch encoding
        let mut all_entity_names: Vec<String> = Vec::new();
        for fact in facts {
            for name in &fact.related_entities {
                if !all_entity_names.contains(name) {
                    all_entity_names.push(name.clone());
                }
            }
        }

        // Batch-encode entity names for concept-level dedup
        let embedding_map: std::collections::HashMap<String, Vec<f32>> =
            if all_entity_names.is_empty() {
                std::collections::HashMap::new()
            } else {
                let name_refs: Vec<&str> = all_entity_names.iter().map(|s| s.as_str()).collect();
                match self.embedder().encode_batch(&name_refs) {
                    Ok(embs) => all_entity_names.into_iter().zip(embs).collect(),
                    Err(e) => {
                        tracing::debug!(
                            error = %e,
                            "Fact entity name embedding failed, concept merge disabled"
                        );
                        std::collections::HashMap::new()
                    }
                }
            };

        for fact in facts {
            // Ensure all related entities exist as graph nodes
            for entity_name in &fact.related_entities {
                let labels = vec![crate::graph_memory::EntityLabel::Concept];
                let entity = crate::graph_memory::EntityNode {
                    uuid: Uuid::new_v4(),
                    name: entity_name.clone(),
                    labels: labels.clone(),
                    created_at: now,
                    last_seen_at: now,
                    mention_count: 1,
                    summary: String::new(),
                    attributes: std::collections::HashMap::new(),
                    name_embedding: embedding_map.get(entity_name).cloned(),
                    salience: fact.confidence * 0.5,
                    is_proper_noun: entity_name
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false),
                    pii_classification: crate::graph_memory::PiiClassification::default(),
                };
                if let Ok(uuid) = graph_guard.add_entity(entity) {
                    resolver.seed(entity_name, uuid);
                    entities_added += 1;
                }
            }

            // Create edges between all pairs of related entities with semantic weighting
            let entities = &fact.related_entities;
            let l2_base_weight = crate::graph_memory::EdgeTier::L2Episodic.initial_weight();
            for i in 0..entities.len() {
                for j in (i + 1)..entities.len() {
                    if let (Some(e1), Some(e2)) = (
                        resolver.resolve(&entities[i]),
                        resolver.resolve(&entities[j]),
                    ) {
                        if e1.uuid == e2.uuid {
                            continue;
                        }
                        let semantic_weight = match (&e1.name_embedding, &e2.name_embedding) {
                            (Some(emb1), Some(emb2)) => {
                                let sim = crate::similarity::cosine_similarity(emb1, emb2).max(0.0);
                                EDGE_SEMANTIC_WEIGHT_FLOOR
                                    + (1.0 - EDGE_SEMANTIC_WEIGHT_FLOOR) * sim
                            }
                            _ => 1.0,
                        };

                        let related_init = l2_base_weight * semantic_weight;
                        let edge = crate::graph_memory::RelationshipEdge {
                            uuid: Uuid::new_v4(),
                            from_entity: e1.uuid,
                            to_entity: e2.uuid,
                            relation_type: crate::graph_memory::RelationType::RelatedTo,
                            strength: related_init,
                            created_at: now,
                            valid_at: now,
                            invalidated_at: None,
                            source_episode_id: None,
                            context: fact.fact.chars().take(100).collect(),
                            last_activated: now,
                            activation_count: 1,
                            ltp_status: crate::graph_memory::LtpStatus::None,
                            tier: crate::graph_memory::EdgeTier::L2Episodic,
                            activation_timestamps: None,
                            entity_confidence: Some(fact.confidence),
                            created_by: crate::graph_memory::EdgeSource::Coactivation,
                            forward_strength: related_init,
                            backward_strength: related_init,
                            strengthening_sources: Default::default(),
                            last_corroborated: None,
                        };
                        edges.push(edge);
                    }
                }
            }
        }

        // Every fact's edges in one batch: one commit for the pass, not one per edge.
        if !edges.is_empty() {
            match graph_guard.add_relationships(edges) {
                Ok(ids) => edges_added = ids.len(),
                Err(e) => tracing::debug!(error = %e, "Failed to connect fact edges to the graph"),
            }
        }

        if entities_added > 0 || edges_added > 0 {
            tracing::debug!(
                entities_added,
                edges_added,
                facts = facts.len(),
                "Connected facts to knowledge graph"
            );
        }
    }

    /// Get memory graph statistics
    pub fn graph_stats(&self) -> MemoryGraphStats {
        if let Some(graph) = &self.graph_memory {
            let g = graph.read();
            if let Ok(stats) = g.get_stats() {
                // Calculate avg_strength and potentiated_count from relationships
                let (avg_strength, potentiated_count) = if let Ok(relationships) =
                    g.get_all_relationships()
                {
                    if relationships.is_empty() {
                        (0.0, 0)
                    } else {
                        let total_strength: f32 = relationships.iter().map(|r| r.strength).sum();
                        let potentiated =
                            relationships.iter().filter(|r| r.is_potentiated()).count();
                        (total_strength / relationships.len() as f32, potentiated)
                    }
                } else {
                    (0.0, 0)
                };

                return MemoryGraphStats {
                    node_count: stats.entity_count,
                    edge_count: stats.relationship_count,
                    avg_strength,
                    potentiated_count,
                };
            }
        }
        // Return empty stats if no graph
        MemoryGraphStats {
            node_count: 0,
            edge_count: 0,
            avg_strength: 0.0,
            potentiated_count: 0,
        }
    }

    // =========================================================================
    // UPSERT: Mutable memories with external linking and audit history
    // =========================================================================

    /// Upsert a memory: create if new, update with history tracking if exists
    ///
    /// When a memory with the same external_id exists:
    /// 1. Old content is pushed to history (audit trail)
    /// 2. Content is updated with new content
    /// 3. Version is incremented
    /// 4. Embeddings are regenerated for new content
    /// 5. Vector index is updated
    ///
    /// # Arguments
    /// * `external_id` - External system identifier (e.g., "linear:SHO-39", "github:pr-123")
    /// * `experience` - The experience data to store
    /// * `change_type` - Type of change (ContentUpdated, StatusChanged, etc.)
    /// * `changed_by` - Optional: who/what triggered the change
    /// * `change_reason` - Optional: description of why this changed
    ///
    /// # Returns
    /// * `(MemoryId, bool)` - Memory ID and whether it was an update (true) or create (false)
    pub fn upsert(
        &self,
        external_id: String,
        experience: Experience,
        change_type: ChangeType,
        changed_by: Option<String>,
        change_reason: Option<String>,
    ) -> Result<(MemoryId, bool)> {
        self.upsert_with_provenance(
            external_id,
            experience,
            change_type,
            changed_by,
            change_reason,
            UpsertProvenance::default(),
        )
    }

    /// [`Self::upsert`] carrying the provenance `remember` accepts.
    ///
    /// On create, `agent_id` and `created_at` are stored as `remember` stores them, and the
    /// episode and declared writer travel in `experience.context`, which the caller builds with
    /// the same `build_rich_context` that `remember` uses. On update, each provided field
    /// overwrites the stored value and each `None` leaves it as it was.
    pub fn upsert_with_provenance(
        &self,
        external_id: String,
        experience: Experience,
        change_type: ChangeType,
        changed_by: Option<String>,
        change_reason: Option<String>,
        provenance: UpsertProvenance,
    ) -> Result<(MemoryId, bool)> {
        self.upsert_impl(
            external_id,
            experience,
            change_type,
            changed_by,
            change_reason,
            provenance,
            Bm25Sync::Direct,
        )
    }

    /// [`Self::upsert_with_provenance`] for a caller that journals the write:
    /// the caller MUST journal an `IntentPayload::Update` (update) or
    /// `Remember` (create) for the returned id, whose BM25 projection indexes
    /// it. Nothing is written to BM25 here.
    pub fn upsert_with_provenance_journaled(
        &self,
        external_id: String,
        experience: Experience,
        change_type: ChangeType,
        changed_by: Option<String>,
        change_reason: Option<String>,
        provenance: UpsertProvenance,
    ) -> Result<(MemoryId, bool)> {
        self.upsert_impl(
            external_id,
            experience,
            change_type,
            changed_by,
            change_reason,
            provenance,
            Bm25Sync::Journaled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_impl(
        &self,
        external_id: String,
        mut experience: Experience,
        change_type: ChangeType,
        changed_by: Option<String>,
        change_reason: Option<String>,
        provenance: UpsertProvenance,
        bm25: Bm25Sync,
    ) -> Result<(MemoryId, bool)> {
        // The embedding is not computed here: new content joins the embed queue, so the
        // request waits on neither the embedder nor a second writer's embedding.
        // C1: the find-then-create below must be atomic, or two concurrent upserts of one
        // external_id both miss the lookup and both create. Same per-user lock as remember_impl.
        let write_guard = self.write_lock.enter()?;

        // Try to find existing memory with this external_id
        if let Some(mut existing) = self.long_term_memory.find_by_external_id(&external_id)? {
            // === UPDATE PATH ===
            let memory_id = existing.id.clone();
            let vectors_kept = keeps_vectors(&existing, &experience.content)
                && experience.embeddings.is_none()
                && self.retriever.is_indexed(&memory_id);

            let content_changed = existing.experience.content != experience.content;
            // Push old content to history and update
            existing.update_content(
                experience.content.clone(),
                change_type,
                changed_by,
                change_reason,
            );

            // Provenance: a provided field overwrites, an omitted one keeps the stored value.
            if let Some(agent_id) = provenance.agent_id {
                existing.agent_id = Some(agent_id);
            }
            if let Some(created_at) = provenance.created_at {
                existing.created_at = created_at;
                existing.when.encoded_at = Some(created_at);
            }
            overlay_declared_context(
                &mut existing.experience.context,
                experience.context.take(),
                provenance.episode_id,
                provenance.writer,
                provenance.repo,
                provenance.branch,
            );

            // Update entities if provided
            if !experience.entities.is_empty() {
                existing.experience.entities = experience.entities;
            }

            // Update tags if provided
            if !experience.tags.is_empty() {
                existing.experience.tags = experience.tags;
            }

            // New content gets its vectors from the embed queue, not this request: the old
            // vectors describe the content this upsert replaced, so they go now, kept ones
            // included, and the memory leaves the vector indexes until its new vectors arrive.
            if content_changed {
                existing.experience.clear_primary_vector();
                existing.experience.clear_secondary_vector();
                existing.experience.other_vectors.clear();
            }

            // TEMPORAL EXTRACTION: Re-extract dates when content changes
            let temporal = crate::memory::query_parser::extract_temporal_refs_at(
                &existing.experience.content,
                existing.created_at,
            );
            existing.experience.temporal_refs.clear();
            for temp_ref in temporal.refs {
                existing
                    .experience
                    .temporal_refs
                    .push(temp_ref.date.to_string());
            }

            // Persist updated memory
            self.long_term_memory.update(&existing)?;

            if !vectors_kept {
                if content_changed {
                    self.retriever.remove_memory(&memory_id);
                }
                // A journaled caller queues it once the Update is journaled.
                if matches!(bm25, Bm25Sync::Direct) {
                    self.enqueue_embedding(&memory_id);
                }
            }

            self.bm25_index_direct(&existing, bm25);
            self.bm25_commit_direct(bm25);

            // Update in working/session memory if cached
            {
                let mut working = self.working_memory.write();
                if working.contains(&memory_id) {
                    working.remove(&memory_id)?;
                    working.add_shared(Arc::new(existing.clone()))?;
                }
            }
            {
                let mut session = self.session_memory.write();
                if session.contains(&memory_id) {
                    session.remove(&memory_id)?;
                    session.add_shared(Arc::new(existing.clone()))?;
                }
            }

            tracing::info!(
                external_id = %external_id,
                memory_id = %memory_id.0,
                version = existing.version,
                "Memory upserted (update)"
            );

            Ok((memory_id, true))
        } else {
            // === CREATE PATH ===
            let memory_id = MemoryId(Uuid::new_v4());
            let importance = self.calculate_importance(&experience);

            // The vector comes from the embed queue, not this request.
            self.stamp_supplied_vectors(&mut experience);

            // TEMPORAL EXTRACTION: Extract dates from content for temporal filtering
            if experience.temporal_refs.is_empty() {
                let temporal = crate::memory::query_parser::extract_temporal_refs_at(
                    &experience.content,
                    provenance.created_at.unwrap_or_else(chrono::Utc::now),
                );
                for temp_ref in temporal.refs {
                    experience.temporal_refs.push(temp_ref.date.to_string());
                }
            }

            // W3.2d: migrate any flat robotics/decision fields into the W3 facets.
            experience.migrate_robotics_to_facets();

            overlay_declared_context(
                &mut experience.context,
                None,
                provenance.episode_id,
                provenance.writer,
                provenance.repo,
                provenance.branch,
            );

            // Create memory with external_id
            let memory = Arc::new(Memory::new_with_external_id(
                memory_id.clone(),
                experience,
                importance,
                external_id.clone(),
                provenance.agent_id,
                None, // run_id
                None, // actor_id
                provenance.created_at,
            ));

            // Persist to storage, with the vector mapping in the same commit when a supplied
            // vector in this corpus's space is indexed now; anything else waits for the queue.
            let vector_indexing =
                self.store_new_memory(&memory, memory.experience.embeddings.is_none())?;

            // Log creation
            self.logger.write().log_created(&memory, "working");

            // Add to working memory
            self.working_memory
                .write()
                .add_shared(Arc::clone(&memory))?;

            let deferred = matches!(vector_indexing, VectorIndexing::Deferred);
            match vector_indexing {
                VectorIndexing::Indexed => {}
                VectorIndexing::Deferred => {
                    if matches!(bm25, Bm25Sync::Direct) {
                        self.enqueue_embedding(&memory.id);
                    }
                }
                VectorIndexing::Failed(e) => self.note_index_failure(&memory.id, &e, "memory"),
            }

            // The external_id is bound to this memory now; the graph needs no write lock.
            drop(write_guard);
            self.add_memory_to_graph(&memory, !deferred, false);

            self.bm25_index_direct(&memory, bm25);
            self.bm25_commit_direct(bm25);

            // Add to session if important
            if importance > self.config.importance_threshold {
                self.session_memory
                    .write()
                    .add_shared(Arc::clone(&memory))?;
            }

            // Update stats
            self.stats.write().total_memories += 1;
            self.note_stored(memory.importance());

            tracing::info!(
                external_id = %external_id,
                memory_id = %memory_id.0,
                "Memory upserted (create)"
            );

            Ok((memory_id, false))
        }
    }

    /// Get the history of a memory (audit trail of changes)
    ///
    /// Returns the full revision history for memories with external linking.
    /// Returns empty vec for regular (non-mutable) memories.
    pub fn get_memory_history(&self, memory_id: &MemoryId) -> Result<Vec<MemoryRevision>> {
        let memory = self.long_term_memory.get(memory_id)?;
        Ok(memory.history.clone())
    }

    /// Find a memory by external ID
    ///
    /// Used to check if a memory already exists for an external entity
    pub fn find_by_external_id(&self, external_id: &str) -> Result<Option<Memory>> {
        self.long_term_memory.find_by_external_id(external_id)
    }

    /// Close expired reconsolidation labile windows (FIX-R1) and apply the enabled
    /// re-encode layers. Runs inside `run_maintenance` (off the recall hot path). `now`
    /// is injected so the expiry pass is unit-testable without a clock abstraction.
    ///
    /// Layer 0 (always, when `reconsolidation_enabled`): drain shadows whose window has
    /// expired and that are not working-memory-class
    /// (`consecutive_retrieval_count < RECONSOLIDATION_WORKING_MEMORY_THRESHOLD`), decay
    /// the memory's activation from labile (1.0) back to a resting value (0.6 bursty /
    /// 0.3 steady), and record a `MemoryStrengthened` event. No-op (default stats) when
    /// `reconsolidation_enabled` is false — preserving pre-feature behavior.
    ///
    /// Concurrency: the shadow write-guard is released before the per-memory apply loop,
    /// so no tier lock is held across application (matches the shadow-creation path in
    /// `recall`, which also takes `reconsolidation_shadows.write()`).
    pub(crate) fn run_reconsolidation_expiry(
        &self,
        now: chrono::DateTime<chrono::Utc>,
    ) -> dials::ReconsolidationStats {
        let mut stats = dials::ReconsolidationStats::default();
        let d = self.cognitive_dials.read().clone();
        if !d.reconsolidation_enabled {
            return stats;
        }

        // Drain expired, non-working-memory shadows. Hold the write guard only for the
        // filter+remove; release it before the apply loop.
        let expired: Vec<types::ReconsolidationShadow> = {
            let mut shadows = self.reconsolidation_shadows.write();
            let expired_keys: Vec<MemoryId> = shadows
                .iter()
                .filter(|(_, s)| {
                    s.expires_at <= now
                        && s.consecutive_retrieval_count < d.working_memory_threshold
                })
                .map(|(k, _)| k.clone())
                .collect();
            expired_keys
                .iter()
                .filter_map(|k| shadows.remove(k))
                .collect()
        };
        stats.expired = expired.len();

        for shadow in &expired {
            // Locate the memory in the in-memory tiers (read guards drop at the `;`).
            let found: Option<SharedMemory> = self
                .working_memory
                .read()
                .get(&shadow.memory_id)
                .or_else(|| self.session_memory.read().get(&shadow.memory_id));
            let Some(mem) = found else { continue };

            // Layer 0: close the labile window — decay activation back to resting.
            let burstiness = mem.access_burstiness();
            let resting_activation = if burstiness > 1.5 { 0.6 } else { 0.3 };
            mem.set_activation(resting_activation);
            stats.applied += 1;

            self.record_consolidation_event(ConsolidationEvent::MemoryStrengthened {
                memory_id: shadow.memory_id.0.to_string(),
                content_preview: format!(
                    "reconsolidated ({}x retrievals, burstiness={:.1})",
                    shadow.consecutive_retrieval_count, burstiness
                ),
                activation_before: 1.0,
                activation_after: resting_activation,
                reason: StrengtheningReason::Recalled,
                timestamp: now,
            });

            // Layer 1: strengthen graph edges between this memory's entities and the
            // entities resolved from its accumulated retrieval context (if dialed on).
            if d.re_encode_graph_strengthen {
                stats.graph_edges_strengthened += self.reconsolidate_graph(&mem, shadow, &d);
            }

            // Layers 2 & 3: enrich entity_refs / nudge embedding from the accumulated
            // context, then persist (one clone + one re-index for both layers).
            if d.re_encode_entity_enrich || d.re_encode_embedding_nudge {
                let (enriched, nudged) = self.reconsolidate_memory(&mem, shadow, &d);
                stats.entities_enriched += enriched;
                stats.embeddings_nudged += nudged;
            }
        }

        if stats.applied > 0 {
            tracing::debug!(
                expired = stats.expired,
                applied = stats.applied,
                edges = stats.graph_edges_strengthened,
                "FIX-R1: closed expired reconsolidation windows"
            );
        }
        stats
    }

    /// Layer 1 re-encode: strengthen Hebbian graph edges between `mem`'s entities and
    /// the entities resolved (by name) from the shadow's accumulated retrieval context.
    /// Returns the number of edges strengthened. No-op when there is no graph, the
    /// memory has no entity refs, or no context keyword resolves to a known entity.
    /// Boost scales with how often the memory was retrieved in-context this window.
    fn reconsolidate_graph(
        &self,
        mem: &SharedMemory,
        shadow: &types::ReconsolidationShadow,
        dials: &dials::CognitiveDials,
    ) -> usize {
        let Some(graph) = &self.graph_memory else {
            return 0;
        };
        if mem.entity_refs.is_empty() {
            return 0;
        }
        let mem_entity_ids: Vec<String> = mem
            .entity_refs
            .iter()
            .map(|r| r.entity_id.to_string())
            .collect();

        let threshold = dials.working_memory_threshold.max(1) as f32;
        let intensity = (shadow.consecutive_retrieval_count as f32).min(threshold) / threshold;
        let boost = dials.graph_boost_scale * intensity;
        if boost <= 0.0 {
            return 0;
        }

        // Hold one graph read guard for resolution + strengthening (strengthen takes
        // `&self`, using its own internal synapse lock).
        let g = graph.read();
        let mut ctx_entity_ids: Vec<String> = Vec::new();
        for kw in extract_entities_simple(&shadow.retrieval_context) {
            if let Ok(Some(node)) = g.find_entity_by_name(&kw) {
                let id = node.uuid.to_string();
                if !ctx_entity_ids.contains(&id) {
                    ctx_entity_ids.push(id);
                }
            }
        }
        if ctx_entity_ids.is_empty() {
            return 0;
        }

        let mut boosts: Vec<(String, String, f32)> = Vec::new();
        for from in &mem_entity_ids {
            for to in &ctx_entity_ids {
                if from != to {
                    boosts.push((from.clone(), to.clone(), boost));
                }
            }
        }
        if boosts.is_empty() {
            return 0;
        }
        match g.strengthen_memory_edges(&boosts, "reconsolidation") {
            Ok((n, _promotions)) => n,
            Err(e) => {
                tracing::debug!("reconsolidation graph strengthen failed: {e}");
                0
            }
        }
    }

    /// Layers 2 & 3 re-encode: clone the memory once, optionally (a) merge new
    /// retrieval-context entities into `entity_refs` and (b) nudge its embedding toward
    /// the retrieval-context embedding, then persist via `update_memory` (single
    /// re-index). Returns `(entities_enriched, embeddings_nudged)`. No-op (no clone, no
    /// persist) when neither layer is dialed on or no mutation actually occurs.
    fn reconsolidate_memory(
        &self,
        mem: &SharedMemory,
        shadow: &types::ReconsolidationShadow,
        dials: &dials::CognitiveDials,
    ) -> (usize, usize) {
        if !dials.re_encode_entity_enrich && !dials.re_encode_embedding_nudge {
            return (0, 0);
        }
        let mut m = (**mem).clone();
        let mut entities_enriched = 0usize;
        let mut embeddings_nudged = 0usize;
        let mut dirty = false;

        // Layer 2: merge genuinely-new context entities into entity_refs.
        if dials.re_encode_entity_enrich {
            if let Some(graph) = &self.graph_memory {
                let g = graph.read();
                let before = m.entity_refs.len();
                for kw in extract_entities_simple(&shadow.retrieval_context) {
                    if let Ok(Some(node)) = g.find_entity_by_name(&kw) {
                        m.add_entity_ref(
                            node.uuid,
                            node.name.clone(),
                            "reconsolidated".to_string(),
                        );
                    }
                }
                let added = m.entity_refs.len() - before;
                if added > 0 {
                    entities_enriched = added;
                    dirty = true;
                }
            }
        }

        // Layer 3: blend the embedding toward the retrieval-context embedding (L2-norm).
        let index_space = self.retriever.index_space();
        let own_vector =
            m.experience.primary_space(Some(&index_space)).as_ref() == Some(&index_space);
        if dials.re_encode_embedding_nudge && own_vector {
            if let Some(mem_emb) = m.experience.embeddings.clone() {
                if !mem_emb.is_empty() {
                    if let Ok(ctx_emb) = self.compute_embedding(&shadow.retrieval_context) {
                        if ctx_emb.len() == mem_emb.len() {
                            let blend = dials.embedding_blend;
                            let mut blended: Vec<f32> = mem_emb
                                .iter()
                                .zip(ctx_emb.iter())
                                .map(|(a, b)| (1.0 - blend) * a + blend * b)
                                .collect();
                            let norm = blended.iter().map(|x| x * x).sum::<f32>().sqrt();
                            if norm > f32::EPSILON {
                                for x in blended.iter_mut() {
                                    *x /= norm;
                                }
                                m.experience.embeddings = Some(blended);
                                embeddings_nudged = 1;
                                dirty = true;
                            }
                        }
                    }
                }
            }
        }

        if dirty {
            if let Err(e) = self.update_memory(&m) {
                tracing::debug!("reconsolidation memory update failed: {e}");
                return (0, 0);
            }
        }
        (entities_enriched, embeddings_nudged)
    }

    /// Run periodic maintenance (consolidation, activation decay, graph maintenance)
    ///
    /// Call this periodically (e.g., every 5 minutes) to:
    /// 1. Promote memories between tiers based on thresholds
    /// 2. Decay activation levels on all memories
    /// 3. Run graph maintenance (prune weak edges)
    ///
    /// `is_heavy`: when true, runs expensive operations (fact extraction, auto-repair)
    /// that require full RocksDB scans. Light cycles only touch in-memory data.
    ///
    /// Returns the number of memories processed for activation decay.
    /// Also records consolidation events for introspection.
    pub fn run_maintenance(
        &self,
        decay_factor: f32,
        user_id: &str,
        is_heavy: bool,
    ) -> Result<MaintenanceResult> {
        let start_time = std::time::Instant::now();
        let now = chrono::Utc::now();

        // 1. Consolidation: promote memories between tiers
        self.consolidate_if_needed()?;

        // 2. Decay activation on all in-memory memories (working + session)
        let mut decayed_count = 0;
        let mut at_risk_count = 0;
        const AT_RISK_THRESHOLD: f32 = 0.2; // Memories below this are at risk of being forgotten

        // Decay working memory activations with event tracking
        {
            let working = self.working_memory.read();
            for memory in working.all_memories() {
                let activation_before = memory.activation();
                memory.decay_activation(decay_factor);
                let activation_after = memory.activation();
                decayed_count += 1;

                // Only record event if there was actual decay
                if activation_before != activation_after {
                    let at_risk = activation_after < AT_RISK_THRESHOLD;
                    if at_risk {
                        at_risk_count += 1;
                    }

                    // Record decay event
                    self.record_consolidation_event(ConsolidationEvent::MemoryDecayed {
                        memory_id: memory.id.0.to_string(),
                        content_preview: memory.experience.content.chars().take(50).collect(),
                        activation_before,
                        activation_after,
                        at_risk,
                        timestamp: now,
                    });
                }
            }
        }

        // Decay session memory activations with event tracking
        {
            let session = self.session_memory.read();
            for memory in session.all_memories() {
                let activation_before = memory.activation();
                memory.decay_activation(decay_factor);
                let activation_after = memory.activation();
                decayed_count += 1;

                // Only record event if there was actual decay
                if activation_before != activation_after {
                    let at_risk = activation_after < AT_RISK_THRESHOLD;
                    if at_risk {
                        at_risk_count += 1;
                    }

                    // Record decay event
                    self.record_consolidation_event(ConsolidationEvent::MemoryDecayed {
                        memory_id: memory.id.0.to_string(),
                        content_preview: memory.experience.content.chars().take(50).collect(),
                        activation_before,
                        activation_after,
                        at_risk,
                        timestamp: now,
                    });
                }
            }
        }

        // 2.45 FIX-R1: close expired reconsolidation labile windows + re-encode.
        // Runs after decay (so the resting activation it sets is final) and before
        // potentiation. No-op unless `reconsolidation_enabled` is dialed on.
        let _recon_stats = self.run_reconsolidation_expiry(now);

        // 2.5 Potentiation: boost ALL memories based on access count (Hebbian LTP)
        // This implements "neurons that fire together wire together" - memories
        // that are accessed frequently get importance boosts during maintenance
        let mut potentiated_count = 0;
        {
            // Potentiate working memory
            let working = self.working_memory.read();
            for memory in working.all_memories() {
                // Only boost if below saturation threshold (0.95) to prevent
                // all frequently-accessed memories converging to importance=1.0
                if memory.access_count() >= POTENTIATION_ACCESS_THRESHOLD
                    && memory.importance() < 0.95
                {
                    let activation_before = memory.importance();
                    memory.boost_importance(POTENTIATION_MAINTENANCE_BOOST);
                    potentiated_count += 1;

                    self.record_consolidation_event(ConsolidationEvent::MemoryStrengthened {
                        memory_id: memory.id.0.to_string(),
                        content_preview: memory.experience.content.chars().take(50).collect(),
                        activation_before,
                        activation_after: memory.importance(),
                        reason: StrengtheningReason::MaintenancePotentiation,
                        timestamp: now,
                    });
                }
            }
        }
        {
            // Potentiate session memory
            let session = self.session_memory.read();
            for memory in session.all_memories() {
                if memory.access_count() >= POTENTIATION_ACCESS_THRESHOLD
                    && memory.importance() < 0.95
                {
                    let activation_before = memory.importance();
                    memory.boost_importance(POTENTIATION_MAINTENANCE_BOOST);
                    potentiated_count += 1;

                    self.record_consolidation_event(ConsolidationEvent::MemoryStrengthened {
                        memory_id: memory.id.0.to_string(),
                        content_preview: memory.experience.content.chars().take(50).collect(),
                        activation_before,
                        activation_after: memory.importance(),
                        reason: StrengtheningReason::MaintenancePotentiation,
                        timestamp: now,
                    });
                }
            }
        }

        if potentiated_count > 0 {
            tracing::debug!(
                "Potentiated {} memories during maintenance (access >= {})",
                potentiated_count,
                POTENTIATION_ACCESS_THRESHOLD
            );
        }

        // 3. Graph maintenance moved to state.rs run_maintenance_all_users()
        // This fixes the double-decay bug: apply_decay() was called both here
        // (via graph_maintenance()) and in state.rs. Now only state.rs calls it,
        // and the result is used for orphan detection (Direction 2 coupling).

        // 3.5. Temporal fact decay: decay/delete stale facts (heavy only)
        // Scans all facts via RocksDB iterator — deferred to heavy cycles
        let (facts_decayed, facts_deleted) = if is_heavy {
            self.decay_facts_for_all_users().unwrap_or((0, 0))
        } else {
            (0, 0)
        };
        if facts_decayed > 0 || facts_deleted > 0 {
            tracing::debug!(
                "Temporal fact maintenance: {} decayed, {} deleted",
                facts_decayed,
                facts_deleted
            );
        }

        // 3.7. Heavy cycle: load all memories once for both fact extraction and replay.
        // This avoids two separate RocksDB full scans on the same cycle.
        // The same read re-bases the stored totals behind stats().
        let mut all_memories_for_heavy: Vec<SharedMemory> = Vec::new();
        if is_heavy {
            self.reconcile_stored_totals(|| match self.get_all_memories() {
                Ok(all) => {
                    let importance_sum: f64 = all.iter().map(|m| f64::from(m.importance())).sum();
                    let count = all.len();
                    all_memories_for_heavy = all;
                    Some((count, importance_sum))
                }
                Err(e) => {
                    tracing::warn!("heavy maintenance could not read the corpus: {e}");
                    None
                }
            });
        }

        // 3.8. Fact extraction: consolidate episodic memories into semantic facts
        // HEAVY ONLY: requires ONNX inference for embedding new facts.
        // The dirty flag (fact_extraction_needed) is only checked on heavy cycles;
        // it stays set across light cycles until the next heavy cycle processes it.
        let mut facts_extracted_count = 0;
        let mut facts_reinforced_count = 0;
        if is_heavy
            && self
                .fact_extraction_needed
                .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            let all_memories = &all_memories_for_heavy;
            if !all_memories.is_empty() {
                // The full corpus, every heavy cycle. An incremental watermark advanced over
                // memories the age gate had excluded, so each memory was seen once while too
                // young and never again, and corroboration could not span two cycles.
                // ingest_candidate makes re-deriving a stored fact from its counted evidence
                // a no-op, so the re-scan is idempotent.
                let memories: Vec<Memory> = all_memories
                    .iter()
                    .map(|arc_mem| arc_mem.as_ref().clone())
                    .collect();

                let consolidator = compression::SemanticConsolidator::new();
                let consolidation_result = consolidator.consolidate(&memories);
                let memories_eligible = consolidation_result.memories_eligible;
                tracing::info!(
                    total_memories = memories.len(),
                    eligible = memories_eligible,
                    "Fact extraction over the full corpus"
                );

                if !consolidation_result.new_facts.is_empty() {
                    // Batch-encode all new fact texts for hybrid dedup
                    let fact_texts: Vec<&str> = consolidation_result
                        .new_facts
                        .iter()
                        .map(|f| f.fact.as_str())
                        .collect();
                    let fact_embeddings: Vec<Option<Vec<f32>>> = match self
                        .embedder()
                        .encode_batch(&fact_texts)
                    {
                        Ok(embs) => embs.into_iter().map(Some).collect(),
                        Err(e) => {
                            tracing::debug!(
                                error = %e,
                                "Fact embedding batch failed, falling back to Jaccard-only dedup"
                            );
                            vec![None; fact_texts.len()]
                        }
                    };

                    // Quality gate: reject facts whose embeddings diverge from
                    // source cluster centroid. Prevents hallucinated consolidations.
                    let quality_threshold = crate::constants::CONSOLIDATION_QUALITY_GATE_THRESHOLD;
                    let max_sources = crate::constants::CONSOLIDATION_QUALITY_GATE_MAX_SOURCES;

                    let gated: Vec<(SemanticFact, Option<Vec<f32>>)> = consolidation_result
                        .new_facts
                        .into_iter()
                        .zip(fact_embeddings)
                        .filter(|(fact, fact_emb)| {
                            let Some(ref fv) = fact_emb else { return true };
                            let source_texts: Vec<&str> = fact
                                .source_memories
                                .iter()
                                .filter_map(|id| {
                                    memories.iter().find(|m| &m.id == id)
                                })
                                .take(max_sources)
                                .map(|m| m.experience.content.as_str())
                                .collect();
                            if source_texts.is_empty() {
                                return true;
                            }
                            match self.embedder().encode_batch(&source_texts) {
                                Ok(src_embs) if !src_embs.is_empty() => {
                                    let dim = src_embs[0].len();
                                    let mut centroid = vec![0.0f32; dim];
                                    for emb in &src_embs {
                                        for (i, &v) in emb.iter().enumerate() {
                                            if i < dim {
                                                centroid[i] += v;
                                            }
                                        }
                                    }
                                    let n = src_embs.len() as f32;
                                    for v in &mut centroid {
                                        *v /= n;
                                    }
                                    let sim = crate::similarity::cosine_similarity(fv, &centroid);
                                    if sim < quality_threshold {
                                        tracing::debug!(
                                            fact = %fact.fact,
                                            similarity = %format!("{sim:.3}"),
                                            threshold = quality_threshold,
                                            "Quality gate: rejected fact diverging from source centroid"
                                        );
                                        return false;
                                    }
                                    true
                                }
                                _ => true,
                            }
                        })
                        .collect();

                    // One arbitration policy, shared with distill_facts: see
                    // SemanticFactStore::ingest_candidate.
                    let mut newly_active: Vec<SemanticFact> = Vec::new();
                    for (fact, embedding) in gated {
                        let outcome = match self.fact_store.ingest_candidate(
                            user_id,
                            &fact,
                            embedding.as_deref(),
                            now,
                        ) {
                            Ok(outcome) => outcome,
                            Err(e) => {
                                tracing::warn!(
                                    fact_id = %fact.id,
                                    "Fact ingest failed during maintenance: {e}"
                                );
                                continue;
                            }
                        };
                        if let Some((reinforced, confidence_before)) = outcome.reinforced_fact() {
                            facts_reinforced_count += 1;
                            self.record_consolidation_event_for_user(
                                user_id,
                                ConsolidationEvent::FactReinforced {
                                    fact_id: reinforced.id.clone(),
                                    fact_content: reinforced.fact.clone(),
                                    confidence_before,
                                    confidence_after: reinforced.confidence,
                                    new_support_count: reinforced.support_count,
                                    timestamp: now,
                                },
                            );
                        }
                        if let Some(stored) = outcome.newly_active_fact() {
                            facts_extracted_count += 1;
                            self.record_consolidation_event_for_user(
                                user_id,
                                ConsolidationEvent::FactExtracted {
                                    fact_id: stored.id.clone(),
                                    fact_content: stored.fact.clone(),
                                    confidence: stored.confidence,
                                    fact_type: format!("{:?}", stored.fact_type),
                                    source_memory_count: stored.source_memories.len(),
                                    timestamp: now,
                                },
                            );
                            newly_active.push(stored.clone());
                        }
                    }

                    if !newly_active.is_empty() {
                        self.connect_facts_to_graph(&newly_active);
                    }

                    if facts_extracted_count > 0 || facts_reinforced_count > 0 {
                        tracing::debug!(
                            extracted = facts_extracted_count,
                            reinforced = facts_reinforced_count,
                            "Fact consolidation during maintenance"
                        );
                    }
                }

                // Memories still under the age gate are unfinished work: the flag stays set,
                // so a store written in one burst and then left quiet is extracted once its
                // memories age in.
                if memories_eligible < memories.len() {
                    self.fact_extraction_needed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        } else {
            tracing::debug!("Fact extraction skipped: no new memories since last cycle");
        }

        // 4. SHO-105 + PIPE-2: Memory replay cycle (consolidation during heavy cycles)
        //
        // HEAVY ONLY: Replay draws candidates from ALL memory tiers (including long-term
        // via the shared all_memories_for_heavy loaded above). Light cycles skip replay
        // entirely — analogous to "consolidation during deep sleep, not during waking."
        //
        // Pattern detection still runs to record triggers, but actual replay execution
        // only happens on heavy cycles where we have the full memory corpus.
        let mut replay_result = replay::ReplayCycleResult::default();
        {
            // PIPE-2: Check for pattern-triggered replay first
            let pattern_result = self.pattern_detector.write().detect_patterns();
            let has_pattern_triggers = !pattern_result.triggers.is_empty();

            // Log pattern detection results
            if has_pattern_triggers {
                tracing::debug!(
                    "Pattern detection: {} entity, {} semantic, {} temporal, {} salience, {} behavioral triggers",
                    pattern_result.entity_patterns_found,
                    pattern_result.semantic_clusters_found,
                    pattern_result.temporal_clusters_found,
                    pattern_result.salience_spikes_found,
                    pattern_result.behavioral_changes_found
                );

                // Record pattern-triggered replay events
                for trigger in &pattern_result.triggers {
                    self.record_consolidation_event(
                        introspection::ConsolidationEvent::PatternTriggeredReplay {
                            trigger_type: trigger.trigger_type_name().to_string(),
                            memory_ids: trigger.memory_ids(),
                            pattern_confidence: match trigger {
                                pattern_detection::ReplayTrigger::EntityCoOccurrence {
                                    confidence,
                                    ..
                                } => *confidence,
                                pattern_detection::ReplayTrigger::SemanticCluster {
                                    avg_similarity,
                                    ..
                                } => *avg_similarity,
                                pattern_detection::ReplayTrigger::SalienceSpike {
                                    importance,
                                    ..
                                } => *importance,
                                _ => 0.7, // Default confidence for other triggers
                            },
                            trigger_description: trigger.description(),
                            timestamp: now,
                        },
                    );
                }
            }

            // Replay only on heavy cycles — uses shared all_memories_for_heavy
            let timer_should_replay = self.replay_manager.read().should_replay();
            let should_replay = is_heavy && (has_pattern_triggers || timer_should_replay);

            if should_replay && !all_memories_for_heavy.is_empty() {
                // Build replay candidates from ALL memory tiers (not just working+session)
                let graph_ref = self.graph_memory.clone();
                let candidates_data: Vec<_> = all_memories_for_heavy
                    .iter()
                    .map(|m| {
                        // Fetch actual connections from GraphMemory
                        let connections: Vec<String> = if let Some(ref graph) = graph_ref {
                            let graph_guard = graph.read();
                            graph_guard
                                .find_memory_associations(&m.id.0, 10)
                                .unwrap_or_default()
                                .into_iter()
                                .map(|(uuid, _)| uuid.to_string())
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let arousal = m
                            .experience
                            .context
                            .as_ref()
                            .map(|c| c.emotional.arousal)
                            .unwrap_or(0.3);
                        (
                            m.id.0.to_string(),
                            m.importance(),
                            arousal,
                            m.created_at,
                            connections,
                            m.experience.content.chars().take(50).collect::<String>(),
                        )
                    })
                    .collect();

                // Identify and execute replay
                let candidates = self
                    .replay_manager
                    .read()
                    .identify_replay_candidates(&candidates_data);

                if !candidates.is_empty() {
                    let (memory_boosts, edge_boosts, events) =
                        self.replay_manager.write().execute_replay(&candidates);

                    replay_result.memories_replayed = candidates.len();
                    replay_result.edges_strengthened = edge_boosts.len();
                    replay_result.total_priority_score =
                        candidates.iter().map(|c| c.priority_score).sum();

                    // Collect replayed memory IDs for entity-entity edge strengthening
                    replay_result.replay_memory_ids =
                        candidates.iter().map(|c| c.memory_id.clone()).collect();

                    // Apply memory boosts
                    for (mem_id_str, boost) in &memory_boosts {
                        if let Ok(mem_id) = uuid::Uuid::parse_str(mem_id_str) {
                            if let Ok(memory) = self.long_term_memory.get(&MemoryId(mem_id)) {
                                let before = memory.importance();
                                memory.boost_importance(*boost);
                                match self.long_term_memory.update(&memory) {
                                    Ok(()) if !memory.is_forgotten() => {
                                        self.note_importance_change(before, memory.importance())
                                    }
                                    Ok(()) => {}
                                    Err(e) => {
                                        tracing::debug!("Failed to persist replay boost: {e}")
                                    }
                                }
                            }
                        }
                    }

                    // Collect edge boosts to return - will be applied via GraphMemory at API layer
                    replay_result.edge_boosts = edge_boosts;
                    if !replay_result.edge_boosts.is_empty() {
                        tracing::debug!(
                            "Replay produced {} edge boosts (to be applied via GraphMemory)",
                            replay_result.edge_boosts.len()
                        );
                    }

                    // Record events
                    for event in events {
                        self.record_consolidation_event(event);
                    }

                    // Record replay cycle completion
                    self.record_consolidation_event(ConsolidationEvent::ReplayCycleCompleted {
                        memories_replayed: replay_result.memories_replayed,
                        edges_strengthened: replay_result.edges_strengthened,
                        total_priority_score: replay_result.total_priority_score,
                        duration_ms: start_time.elapsed().as_millis() as u64,
                        timestamp: now,
                    });

                    tracing::debug!(
                        "Replay cycle complete: {} memories replayed, {} edges strengthened",
                        replay_result.memories_replayed,
                        replay_result.edges_strengthened
                    );
                }
            }
        }

        // 4.5. PIPE-2: Cleanup old patterns to prevent unbounded memory growth
        // Removes patterns older than 24 hours
        self.pattern_detector.write().cleanup();

        // 5. Auto-repair index integrity and compact if needed (heavy only)
        // repair_vector_index() does a full RocksDB scan + ONNX inference per orphan
        if is_heavy {
            self.auto_repair_and_compact();
        }

        // 5.2. Compression of aged long-term records (heavy only, when auto_compress).
        if is_heavy && self.config.auto_compress {
            match self.compress_old_memories() {
                Ok(0) => {}
                Ok(n) => tracing::debug!(user_id, compressed = n, "Compressed aged memories"),
                Err(e) => tracing::warn!(user_id, error = %e, "Compression pass failed"),
            }
        }

        // 5.5. S-R6: Semantic merge pass + GC sweep (heavy only, flag-gated).
        //
        // `run_merge_pass` is a no-op when SEMANTIC_MERGE_ENABLED == false (default).
        // `gc_merge_tombstones` is always run on heavy cycles so quiescence-expired
        // tombstones from any prior enabled run are eventually reclaimed (J2).
        if is_heavy {
            if let Err(e) = self.long_term_memory.run_merge_pass(user_id, 32) {
                tracing::warn!(user_id, error = %e, "S-R6: merge pass failed");
            }
            if let Err(e) = self.long_term_memory.gc_merge_tombstones(user_id) {
                tracing::warn!(user_id, error = %e, "S-R6: tombstone GC failed");
            }
        }

        let duration_ms = start_time.elapsed().as_millis() as u64;

        // Record maintenance cycle completion event
        self.record_consolidation_event(ConsolidationEvent::MaintenanceCycleCompleted {
            memories_processed: decayed_count,
            memories_decayed: decayed_count, // All memories get decay applied
            edges_pruned: 0,                 // Graph maintenance doesn't report this yet
            duration_ms,
            timestamp: now,
        });

        tracing::debug!(
            "Maintenance complete: {} memories decayed (factor={}), {} at risk, {} replayed, took {}ms",
            decayed_count,
            decay_factor,
            at_risk_count,
            replay_result.memories_replayed,
            duration_ms
        );

        Ok(MaintenanceResult {
            decayed_count,
            edge_boosts: replay_result.edge_boosts,
            replay_memory_ids: replay_result.replay_memory_ids,
            memories_replayed: replay_result.memories_replayed,
            total_priority_score: replay_result.total_priority_score,
            facts_extracted: facts_extracted_count,
            facts_reinforced: facts_reinforced_count,
        })
    }

    /// Test-only: clear the session tier so a subsequent prefetch tick is the
    /// only thing that can re-warm a memory into it.
    #[cfg(test)]
    pub(crate) fn test_clear_session(&self) {
        self.session_memory.write().clear();
    }

    /// Test-only: is `id` currently warm in the session tier?
    #[cfg(test)]
    pub(crate) fn test_session_contains(&self, id: &MemoryId) -> bool {
        self.session_memory.read().contains(id)
    }

    /// Test-only: the primary index's vector ids for `id`; empty when it is not indexed.
    #[cfg(test)]
    pub(crate) fn test_vector_ids(&self, id: &MemoryId) -> Vec<u32> {
        self.retriever.vector_ids_of(id)
    }

    /// Test-only: record a re-embed migration from `from` into this corpus's own space, as a
    /// tenant open does after the embedder changed.
    #[cfg(test)]
    pub(crate) fn test_begin_reembed(&self, from: SpaceId) {
        self.retriever.test_begin_reembed(from);
    }

    /// Test-only: the dimension the primary index holds.
    #[cfg(test)]
    pub(crate) fn test_primary_dimension(&self) -> usize {
        self.embedder().primary_dimension()
    }

    /// Test-only: force `access_history` + `last_accessed` on a stored memory so
    /// a synthetic access rhythm can be exercised deterministically. Updates both
    /// the long-term store and the in-memory session/working copies so the tick's
    /// aggregate access-stream scan observes the synthetic rhythm.
    #[cfg(test)]
    pub(crate) fn test_set_access_history(
        &self,
        id: &MemoryId,
        history: Vec<chrono::DateTime<chrono::Utc>>,
    ) -> Result<()> {
        let mem = self.long_term_memory.get(id)?;
        mem.test_set_access_history(history.clone());
        self.long_term_memory.update(&mem)?;
        if let Some(m) = self.session_memory.read().get(id) {
            m.test_set_access_history(history.clone());
        }
        if let Some(m) = self.working_memory.read().get(id) {
            m.test_set_access_history(history);
        }
        Ok(())
    }

    /// R1 — Anticipatory prefetch tick (Physarum-anticipation).
    ///
    /// Wires the pre-existing [`retrieval::AnticipatoryPrefetch`] +
    /// [`crate::decay_scales::learn_decay_scales`] infra onto the maintenance
    /// path. Intended to be called ONCE per user on the HEAVY maintenance cycle
    /// (the caller in `run_maintenance_all_users` gates on `is_heavy`).
    ///
    /// Per-user isolation: operates ONLY on `self` (one `MemorySystem` per user).
    /// No cross-tenant access is possible from here.
    ///
    /// Pipeline (honoring the R1 amendments):
    /// 1. **B4**: collect the user's AGGREGATE access stream and run at most ONE
    ///    FFT (`learn_decay_scales`) over it. **I9**: the FFT is skipped entirely
    ///    when the cached [`prefetch_tick::PrefetchUserState::scales`] are fresh.
    /// 2. Predict which memories are due (dominant period + `last_accessed`) —
    ///    a cheap O(n) scan, NOT a per-memory FFT.
    /// 3. Build a [`retrieval::PrefetchContext`], call the existing
    ///    `generate_prefetch_query()`, and execute it into a LOCAL staging buffer.
    ///    **B1**: the session write lock is NOT held during the FFT or the query.
    /// 4. **B1**: swap the staged candidates into the session tier under ONE
    ///    short write lock, via `add_shared` (idempotent by id, size-bounded).
    /// 5. **I4/J5**: update the per-user hit-rate EMA and the kill-switch
    ///    (hysteresis band + periodic re-probe).
    /// 6. **B11**: emit prefetch precision/volume gauges via structured tracing.
    ///
    /// Returns the number of memories warmed into the session tier (0 when
    /// disabled, when no rhythm/context signal exists, or when nothing was due).
    pub fn run_prefetch_tick(&self, user_id: &str) -> usize {
        // The scoring clock: which memories are due, and so what is warmed into the session
        // tier that recall searches, is an elapsed-time judgement like recency.
        let now = scoring_now();

        // --- Kill-switch / re-probe gate (I4/J5) -----------------------------
        // Decide up front whether to run at all, without holding any tier lock.
        let (run_this_tick, is_reprobe) = {
            let st = self.prefetch_state.read();
            (st.should_run_this_tick(), st.should_reprobe())
        };
        if !run_this_tick {
            // Disabled and not yet at a re-probe window: advance the counter and
            // bail. No FFT, no query, no lock.
            self.prefetch_state.write().note_skipped_while_disabled();
            tracing::debug!(
                user_id = %user_id,
                "prefetch tick skipped (kill-switch engaged, awaiting re-probe)"
            );
            return 0;
        }

        // --- Gather the per-user aggregate access stream (B4) ----------------
        // ONE pass over the in-memory tiers; build both the aggregate timestamp
        // stream (for the single FFT) and the per-memory last-access list (for
        // the cheap due-prediction scan). No lock held beyond these reads.
        let mut access_stream: Vec<chrono::DateTime<chrono::Utc>> = Vec::new();
        let mut last_access: Vec<(MemoryId, chrono::DateTime<chrono::Utc>)> = Vec::new();
        {
            let session = self.session_memory.read();
            for mem in session.all_memories() {
                let meta = mem.metadata_snapshot();
                access_stream.extend(meta.access_history.iter().copied());
                last_access.push((mem.id.clone(), meta.last_accessed));
            }
        }
        {
            let working = self.working_memory.read();
            for mem in working.all_memories() {
                let meta = mem.metadata_snapshot();
                access_stream.extend(meta.access_history.iter().copied());
                last_access.push((mem.id.clone(), meta.last_accessed));
            }
        }
        let sample_count = access_stream.len();

        // --- Refresh learned scales (B4 single FFT, I9 cached) ---------------
        let need_recompute = self
            .prefetch_state
            .read()
            .scales_need_recompute(sample_count, now);
        if need_recompute {
            // The ONE FFT for this user this tick. learn_decay_scales falls back
            // to default scales (confidence 0) when the stream is too small.
            access_stream.sort();
            let learned = crate::decay_scales::learn_decay_scales(&access_stream);
            self.prefetch_state.write().scales = Some(learned);
        }

        // Dominant (fastest) rhythm period = smallest learned scale.
        let dominant_period_days = self
            .prefetch_state
            .read()
            .scales
            .as_ref()
            .map(|s| s.scales[0])
            .unwrap_or(crate::constants::LOG_PERIODIC_SCALES[0]);

        // --- Predict due memories (cheap scan, no per-memory FFT) ------------
        let due_ids = prefetch_tick::predict_due_memories(
            &last_access,
            dominant_period_days,
            now,
            crate::constants::PREFETCH_TICK_MAX_WARM,
        );

        // --- Build context + prefetch query (reuse existing infra) -----------
        // Recent entities are seeded from the due memories so the existing
        // entity_query path can broaden beyond the exact due set; falls back to
        // the temporal-pattern query (time-of-day) when no entities are present.
        // Most overdue first. The entities are joined into the query text, so their order
        // decides what is warmed and must not follow the session map's hash order.
        let mut recent_entities: Vec<String> = Vec::new();
        if due_ids.len() >= crate::constants::PREFETCH_MIN_DUE_CANDIDATES {
            let session = self.session_memory.read();
            for mem in due_ids.iter().filter_map(|id| session.get(id)) {
                for e in mem.experience.entities.iter().take(3) {
                    if !recent_entities.contains(e) {
                        recent_entities.push(e.clone());
                    }
                }
            }
        }

        let mut context = retrieval::PrefetchContext::at(now);
        context.recent_entities = recent_entities;

        let engine =
            retrieval::AnticipatoryPrefetch::with_limit(crate::constants::PREFETCH_TICK_MAX_WARM);
        let query = match engine.generate_prefetch_query(&context) {
            Some(q) => q,
            None => {
                // No actionable signal this tick. Treat as a neutral (no-op)
                // precision sample so a signal-less tick does not punish the EMA.
                if is_reprobe {
                    // A re-probe that produced no signal should still advance the
                    // disabled counter rather than re-trigger immediately.
                    self.prefetch_state.write().note_skipped_while_disabled();
                }
                tracing::debug!(
                    user_id = %user_id,
                    sample_count,
                    "prefetch tick produced no query (no rhythm/context signal)"
                );
                self.prefetch_state.write().ticks_run += 1;
                return 0;
            }
        };

        // --- Execute the query into a LOCAL staging buffer (B1) --------------
        // NO session write lock held here — the search may touch storage/ANN.
        let staged: Vec<SharedMemory> = match self
            .retriever
            .search(&query, crate::constants::PREFETCH_TICK_MAX_WARM)
        {
            Ok(results) => results,
            Err(e) => {
                tracing::debug!(user_id = %user_id, error = %e, "prefetch query failed");
                Vec::new()
            }
        };

        // --- Swap into the session tier under ONE short write lock (B1) ------
        // add_shared is idempotent by id and honors the session tier's
        // size-bounded eviction. We count how many were genuinely NEW (not
        // already warm) — that is the precision proxy for the EMA.
        let staged_total = staged.len();
        let mut newly_warmed = 0usize;
        if staged_total > 0 {
            let mut session = self.session_memory.write();
            for mem in staged {
                let already = session.contains(&mem.id);
                if session.add_shared(mem).is_ok() && !already {
                    newly_warmed += 1;
                }
            }
        }

        // --- Update hit-rate EMA + kill-switch (I4/J5) -----------------------
        // Precision = fraction of warmed candidates that were genuinely new.
        let precision = if staged_total > 0 {
            newly_warmed as f64 / staged_total as f64
        } else {
            0.0
        };
        {
            let mut st = self.prefetch_state.write();
            st.record_precision(precision);
            st.ticks_run += 1;
        }
        let (ema_after, enabled_after) = {
            let st = self.prefetch_state.read();
            (st.hitrate_ema, st.enabled)
        };

        // --- B11: emit precision/volume gauges via structured tracing --------
        tracing::info!(
            target: "veld::prefetch",
            user_id = %user_id,
            prefetch_warmed = newly_warmed,
            prefetch_candidates = staged_total,
            prefetch_due = due_ids.len(),
            prefetch_precision = precision,
            prefetch_hitrate_ema = ema_after,
            prefetch_enabled = enabled_after,
            prefetch_reprobe = is_reprobe,
            prefetch_samples = sample_count,
            "anticipatory prefetch tick"
        );

        newly_warmed
    }

    // =========================================================================
    // CONSOLIDATION INTROSPECTION API
    // =========================================================================

    /// Get a consolidation report for a time period
    ///
    /// Shows what the memory system has been learning:
    /// - Which memories strengthened or decayed
    /// - What associations formed or were pruned
    /// - What facts were extracted or reinforced
    ///
    /// # Arguments
    /// * `since` - Start of the time period
    /// * `until` - End of the time period (default: now)
    pub fn get_consolidation_report(
        &self,
        since: chrono::DateTime<chrono::Utc>,
        until: Option<chrono::DateTime<chrono::Utc>>,
    ) -> ConsolidationReport {
        let until = until.unwrap_or_else(chrono::Utc::now);
        let events = self.consolidation_events.read();
        events.generate_report(since, until)
    }

    /// Get a consolidation report for a user using persisted history
    ///
    /// Unlike `get_consolidation_report`, this method uses persisted learning history
    /// and can generate reports spanning across restarts. It combines:
    /// - Persisted significant events from learning_history (survives restarts)
    /// - Ephemeral events from the event buffer (current session)
    ///
    /// Use this when you need historical reports beyond the current session.
    pub fn get_consolidation_report_for_user(
        &self,
        user_id: &str,
        since: chrono::DateTime<chrono::Utc>,
        until: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<ConsolidationReport> {
        let until = until.unwrap_or_else(chrono::Utc::now);

        // Get persisted significant events from learning history
        let persisted_events = self
            .learning_history
            .events_in_range(user_id, since, until)?;

        // Get ephemeral events from the buffer
        let ephemeral_events = {
            let events = self.consolidation_events.read();
            events.events_since(since)
        };

        // Combine events, deduplicating by (timestamp, event_type) to avoid
        // dropping distinct events that share a nanosecond timestamp.
        let mut all_events: Vec<ConsolidationEvent> = Vec::new();
        let mut seen_keys: std::collections::HashSet<(
            i64,
            std::mem::Discriminant<ConsolidationEvent>,
        )> = std::collections::HashSet::new();

        // Add persisted events first (these are significant events that survived restart)
        for stored in &persisted_events {
            let ts = stored.event.timestamp().timestamp_nanos_opt().unwrap_or(0);
            let key = (ts, std::mem::discriminant(&stored.event));
            if seen_keys.insert(key) {
                all_events.push(stored.event.clone());
            }
        }

        // Add ephemeral events that aren't already included
        let until_nanos = until.timestamp_nanos_opt().unwrap_or(i64::MAX);
        for event in ephemeral_events {
            let ts = event.timestamp().timestamp_nanos_opt().unwrap_or(0);
            let key = (ts, std::mem::discriminant(&event));
            if ts <= until_nanos && seen_keys.insert(key) {
                all_events.push(event);
            }
        }

        // Sort by timestamp
        all_events.sort_by_key(|a| a.timestamp());

        // Generate report from combined events
        let report =
            ConsolidationEventBuffer::generate_report_from_events(&all_events, since, until);

        Ok(report)
    }

    /// Get all consolidation events since a timestamp
    ///
    /// Returns raw events for detailed analysis
    pub fn get_consolidation_events_since(
        &self,
        since: chrono::DateTime<chrono::Utc>,
    ) -> Vec<ConsolidationEvent> {
        let events = self.consolidation_events.read();
        events.events_since(since)
    }

    /// Get all consolidation events in the buffer
    pub fn get_all_consolidation_events(&self) -> Vec<ConsolidationEvent> {
        let events = self.consolidation_events.read();
        events.all_events()
    }

    /// Record a consolidation event
    ///
    /// Used internally by the memory system to log learning events.
    /// Also available for external callers that want to track custom events.
    pub fn record_consolidation_event(&self, event: ConsolidationEvent) {
        let mut events = self.consolidation_events.write();
        events.push(event);
    }

    /// Record a consolidation event for a specific user
    ///
    /// This method both:
    /// 1. Pushes to the ephemeral event buffer (for real-time introspection)
    /// 2. Persists significant events to learning_history (for retrieval boosting)
    ///
    /// Use this instead of `record_consolidation_event` when you have a user_id.
    pub fn record_consolidation_event_for_user(&self, user_id: &str, event: ConsolidationEvent) {
        // Always push to ephemeral buffer
        {
            let mut events = self.consolidation_events.write();
            events.push(event.clone());
        }

        // Persist significant events to learning history
        if event.is_significant() {
            if let Err(e) = self.learning_history.record(user_id, &event) {
                tracing::warn!(
                    user_id = %user_id,
                    event_type = ?std::mem::discriminant(&event),
                    error = %e,
                    "Failed to persist learning event"
                );
            }
        }
    }

    /// Clear all consolidation events
    pub fn clear_consolidation_events(&self) {
        let mut events = self.consolidation_events.write();
        events.clear();
    }

    /// Get the number of consolidation events in the buffer
    pub fn consolidation_event_count(&self) -> usize {
        let events = self.consolidation_events.read();
        events.len()
    }

    // =========================================================================
    // SEMANTIC FACT OPERATIONS (SHO-f0e7)
    // Distilled knowledge extracted from episodic memories
    // =========================================================================

    /// Distill semantic facts from episodic memories
    ///
    /// Runs the consolidation process to extract durable knowledge:
    /// 1. Find patterns appearing in multiple memories
    /// 2. Create or reinforce semantic facts
    /// 3. Store facts in the fact store
    ///
    /// # Arguments
    /// * `user_id` - User whose memories to consolidate
    /// * `min_support` - Minimum memories needed to form a fact (default: 3)
    /// * `min_age_days` - Minimum age of memories to consider (default: 7)
    ///
    /// # Returns
    /// ConsolidationResult with stats and newly extracted facts
    pub fn distill_facts(
        &self,
        user_id: &str,
        min_support: usize,
        min_age_days: i64,
    ) -> Result<ConsolidationResult> {
        // The full corpus, as in run_maintenance; ingest_candidate keeps the re-scan
        // idempotent.
        let all_memories = self.get_all_memories()?;
        let memories: Vec<Memory> = all_memories
            .iter()
            .map(|arc_mem| arc_mem.as_ref().clone())
            .collect();

        // Create consolidator with custom thresholds
        let consolidator =
            compression::SemanticConsolidator::with_thresholds(min_support, min_age_days);

        // Run consolidation
        let mut result = consolidator.consolidate(&memories);
        tracing::info!(
            total_memories = memories.len(),
            eligible = result.memories_eligible,
            "On-demand fact distillation over the full corpus"
        );

        // Store extracted facts with quality gating
        if !result.new_facts.is_empty() {
            // Quality gate: reject facts whose embeddings diverge from
            // source cluster centroid. Prevents hallucinated consolidations.
            let quality_threshold = crate::constants::CONSOLIDATION_QUALITY_GATE_THRESHOLD;
            let max_sources = crate::constants::CONSOLIDATION_QUALITY_GATE_MAX_SOURCES;

            // Encode all fact texts
            let fact_texts: Vec<&str> = result.new_facts.iter().map(|f| f.fact.as_str()).collect();
            let fact_embeddings: Vec<Option<Vec<f32>>> =
                match self.embedder().encode_batch(&fact_texts) {
                    Ok(embs) => embs.into_iter().map(Some).collect(),
                    Err(e) => {
                        tracing::warn!("Failed to encode facts for quality gate: {e}");
                        vec![None; fact_texts.len()]
                    }
                };

            let gated_facts: Vec<(SemanticFact, Option<Vec<f32>>)> =
                std::mem::take(&mut result.new_facts)
                    .into_iter()
                    .zip(fact_embeddings)
                    .filter(|(fact, fact_emb)| {
                        let Some(ref fv) = fact_emb else { return true };
                        let source_texts: Vec<&str> = fact
                            .source_memories
                            .iter()
                            .filter_map(|id| memories.iter().find(|m| &m.id == id))
                            .take(max_sources)
                            .map(|m| m.experience.content.as_str())
                            .collect();
                        if source_texts.is_empty() {
                            return true;
                        }
                        match self.embedder().encode_batch(&source_texts) {
                            Ok(src_embs) if !src_embs.is_empty() => {
                                let dim = src_embs[0].len();
                                let mut centroid = vec![0.0f32; dim];
                                for emb in &src_embs {
                                    for (i, &v) in emb.iter().enumerate() {
                                        if i < dim {
                                            centroid[i] += v;
                                        }
                                    }
                                }
                                let n = src_embs.len() as f32;
                                for v in &mut centroid {
                                    *v /= n;
                                }
                                let sim = crate::similarity::cosine_similarity(fv, &centroid);
                                if sim < quality_threshold {
                                    tracing::debug!(
                                        fact = %fact.fact,
                                        similarity = %format!("{sim:.3}"),
                                        threshold = quality_threshold,
                                        "Quality gate: rejected fact diverging from source centroid"
                                    );
                                    return false;
                                }
                                true
                            }
                            _ => true,
                        }
                    })
                    .collect();
            let facts_gated = result.facts_extracted.saturating_sub(gated_facts.len());

            // The same ingest as maintenance: dedup, reinforcement and contradiction
            // arbitration all happen in SemanticFactStore::ingest_candidate, which writes as
            // it goes, so facts minted in one batch also dedup against each other.
            let now = chrono::Utc::now();
            let mut newly_active: Vec<SemanticFact> = Vec::new();
            let mut reinforced = 0usize;
            for (fact, emb) in &gated_facts {
                let outcome =
                    match self
                        .fact_store
                        .ingest_candidate(user_id, fact, emb.as_deref(), now)
                    {
                        Ok(outcome) => outcome,
                        Err(e) => {
                            tracing::warn!(
                                fact_id = %fact.id,
                                "Fact ingest failed during distillation: {e}"
                            );
                            continue;
                        }
                    };
                if outcome.reinforced_fact().is_some() {
                    reinforced += 1;
                }
                if let Some(stored) = outcome.newly_active_fact() {
                    self.record_consolidation_event_for_user(
                        user_id,
                        ConsolidationEvent::FactExtracted {
                            fact_id: stored.id.clone(),
                            fact_content: stored.fact.clone(),
                            confidence: stored.confidence,
                            fact_type: format!("{:?}", stored.fact_type),
                            source_memory_count: stored.source_memories.len(),
                            timestamp: now,
                        },
                    );
                    newly_active.push(stored.clone());
                }
            }
            tracing::info!(
                user_id = %user_id,
                facts_extracted = result.facts_extracted,
                facts_gated,
                facts_stored = newly_active.len(),
                facts_reinforced = reinforced,
                "Semantic distillation complete"
            );

            result.facts_reinforced = reinforced;
            result.new_fact_ids = newly_active.iter().map(|f| f.id.clone()).collect();
            result.new_facts = newly_active;
        }

        Ok(result)
    }

    /// Get semantic facts for a user
    ///
    /// # Arguments
    /// * `user_id` - User whose facts to retrieve
    /// * `limit` - Maximum number of facts to return
    pub fn get_facts(&self, user_id: &str, limit: usize) -> Result<Vec<SemanticFact>> {
        self.fact_store.list(user_id, limit)
    }

    /// Get facts related to a specific entity
    ///
    /// # Arguments
    /// * `user_id` - User whose facts to search
    /// * `entity` - Entity to search for (e.g., "authentication", "JWT")
    /// * `limit` - Maximum number of facts to return
    pub fn get_facts_by_entity(
        &self,
        user_id: &str,
        entity: &str,
        limit: usize,
    ) -> Result<Vec<SemanticFact>> {
        self.fact_store.find_by_entity(user_id, entity, limit)
    }

    /// Get facts of a specific type
    ///
    /// # Arguments
    /// * `user_id` - User whose facts to search
    /// * `fact_type` - Type of fact (Preference, Procedure, Definition, etc.)
    /// * `limit` - Maximum number of facts to return
    pub fn get_facts_by_type(
        &self,
        user_id: &str,
        fact_type: FactType,
        limit: usize,
    ) -> Result<Vec<SemanticFact>> {
        self.fact_store.find_by_type(user_id, fact_type, limit)
    }

    /// Search facts by keyword
    ///
    /// # Arguments
    /// * `user_id` - User whose facts to search
    /// * `query` - Search query
    /// * `limit` - Maximum number of facts to return
    pub fn search_facts(
        &self,
        user_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SemanticFact>> {
        self.fact_store.search(user_id, query, limit)
    }

    /// Get statistics about stored facts
    pub fn get_fact_stats(&self, user_id: &str) -> Result<facts::FactStats> {
        self.fact_store.stats(user_id)
    }

    /// Get facts associated with graph entity names.
    ///
    /// Bridges graph traversal → fact retrieval: when spreading activation discovers
    /// entity nodes, this method returns the semantic facts linked to those entities.
    /// Results are deduplicated and sorted by confidence (highest first).
    pub fn get_facts_for_graph_entities(
        &self,
        user_id: &str,
        entity_names: &[String],
        limit_per_entity: usize,
    ) -> Result<Vec<SemanticFact>> {
        let mut seen_ids = std::collections::HashSet::new();
        let mut results = Vec::new();

        for name in entity_names {
            let facts = self
                .fact_store
                .find_by_entity(user_id, name, limit_per_entity)?;
            for fact in facts {
                if seen_ids.insert(fact.id.clone()) {
                    results.push(fact);
                }
            }
        }

        results.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        Ok(results)
    }

    /// Reinforce a fact with new supporting evidence
    ///
    /// Called when a new memory supports an existing fact.
    /// Increments support_count and boosts confidence.
    pub fn reinforce_fact(
        &self,
        user_id: &str,
        fact_id: &str,
        memory_id: &MemoryId,
    ) -> Result<bool> {
        if let Some(mut fact) = self.fact_store.get(user_id, fact_id)? {
            // Track confidence before change for event
            let confidence_before = fact.confidence;

            // Increment support
            fact.support_count += 1;
            fact.last_reinforced = chrono::Utc::now();

            // Boost confidence with diminishing returns
            let boost = 0.1 * (1.0 - fact.confidence);
            fact.confidence = (fact.confidence + boost).min(1.0);

            // Add source if not already present
            if !fact.source_memories.contains(memory_id) {
                fact.source_memories.push(memory_id.clone());
            }

            // Update in store
            self.fact_store.update(user_id, &fact)?;

            // Record reinforcement event (persists significant events)
            self.record_consolidation_event_for_user(
                user_id,
                ConsolidationEvent::FactReinforced {
                    fact_id: fact.id.clone(),
                    fact_content: fact.fact.clone(),
                    confidence_before,
                    confidence_after: fact.confidence,
                    new_support_count: fact.support_count,
                    timestamp: chrono::Utc::now(),
                },
            );

            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Delete a fact (soft delete or hard delete)
    pub fn delete_fact(&self, user_id: &str, fact_id: &str) -> Result<bool> {
        self.fact_store.delete(user_id, fact_id)
    }

    /// Get the fact store for direct access
    pub fn fact_store(&self) -> &Arc<facts::SemanticFactStore> {
        &self.fact_store
    }

    /// Administratively purge facts matching `predicate`, marking each with
    /// `purged_at = now()` and the supplied [`PurgeReason`]. Returns
    /// `(purged_count, total_scanned)`.
    ///
    /// Purge is a soft delete: the record survives on disk with `purged_at`
    /// set so it is hidden from every active reader path (via
    /// [`compression::is_active`]) but remains available to forensic
    /// `*_filtered(include_inactive = true)` queries and the reaper's
    /// retention window.
    ///
    /// Idempotent: a fact already marked purged is skipped (no overwrite of
    /// the original `purged_at` timestamp / reason).
    ///
    /// Concurrency: callers should hold the per-user `FACT_PURGE_LOCKS`
    /// mutex (in `handlers::facts`) for the duration of this call. The
    /// store itself is thread-safe via RocksDB, but acquiring the lock
    /// serialises purge bursts and prevents the contradiction-detector
    /// (which writes `valid_until`) from racing with us on the same record.
    pub fn purge_facts<F>(
        &self,
        user_id: &str,
        predicate: F,
        reason: PurgeReason,
    ) -> Result<(usize, usize)>
    where
        F: Fn(&SemanticFact) -> bool,
    {
        const PURGE_CORPUS_CAP: usize = 10_000;
        let now = chrono::Utc::now();
        let candidates = self.fact_store.list(user_id, PURGE_CORPUS_CAP)?;
        let total = candidates.len();
        let mut purged = 0;

        for mut fact in candidates {
            if fact.purged_at.is_some() {
                continue;
            }
            if !predicate(&fact) {
                continue;
            }
            fact.purged_at = Some(now);
            fact.purge_reason = Some(reason.clone());
            // Update preserves the existing record id + indices; only the
            // primary record changes shape on disk.
            self.fact_store.update(user_id, &fact)?;
            purged += 1;
        }

        Ok((purged, total))
    }

    /// Build fact narratives by clustering currently-active facts on shared
    /// entities.
    ///
    /// Algorithm (ported from `shodh-memory`):
    ///   1. Compute entity document-frequency (DF) over the candidate set.
    ///   2. Designate entities appearing in ≥ 20% of facts (and at least 5)
    ///      as *hub* entities. Hubs are skipped for topic selection because
    ///      they are too generic to form a useful cluster.
    ///   3. For each fact, pick its *lowest-DF* non-hub entity as the topic;
    ///      facts with no discriminative entity drop into `__uncategorized__`.
    ///   4. Group by topic, build clusters with 2+ facts (or single facts
    ///      with a real topic). Sort by `total_support` DESC, truncate.
    ///
    /// `entity_filter` (when supplied) narrows the candidate set to facts
    /// related to that entity (max 200 facts), otherwise the most-recent
    /// 500 facts are considered.
    ///
    /// All facts surfaced are guaranteed active (`is_active` is enforced by
    /// `find_by_entity` / `list` reader paths) — purged and bi-temporally
    /// expired facts never appear in narratives.
    pub fn build_fact_narratives(
        &self,
        user_id: &str,
        limit: usize,
        entity_filter: Option<&str>,
    ) -> Result<Vec<FactCluster>> {
        let facts = if let Some(entity) = entity_filter {
            self.fact_store.find_by_entity(user_id, entity, 200)?
        } else {
            self.fact_store.list(user_id, 500)?
        };

        if facts.is_empty() {
            return Ok(vec![]);
        }

        let n = facts.len();
        let mut entity_df: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::new();
        for f in &facts {
            let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for e in &f.related_entities {
                if seen.insert(e.as_str()) {
                    *entity_df.entry(e.as_str()).or_default() += 1;
                }
            }
        }
        let hub_threshold = (n as f32 * 0.20).max(5.0) as usize;
        let hub_entities: std::collections::HashSet<&str> = entity_df
            .iter()
            .filter(|(_, count)| **count >= hub_threshold)
            .map(|(e, _)| *e)
            .collect();

        let mut topic_groups: std::collections::HashMap<String, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, f) in facts.iter().enumerate() {
            let best_entity = f
                .related_entities
                .iter()
                .filter(|e| !hub_entities.contains(e.as_str()))
                .min_by_key(|e| entity_df.get(e.as_str()).copied().unwrap_or(usize::MAX));
            let topic = match best_entity {
                Some(e) => e.clone(),
                None => "__uncategorized__".to_string(),
            };
            topic_groups.entry(topic).or_default().push(i);
        }

        let mut clusters: Vec<FactCluster> = topic_groups
            .into_iter()
            .filter(|(topic, indices)| {
                indices.len() >= 2 || (indices.len() == 1 && topic != "__uncategorized__")
            })
            .map(|(_, indices)| build_single_cluster(&facts, &indices))
            .collect();

        // Deterministic ordering: total_support DESC, topic ASC as tie-breaker
        // (per breakers R1.5.03 — fixes backend-dependent iteration order).
        clusters.sort_by(|a, b| {
            b.total_support
                .cmp(&a.total_support)
                .then_with(|| a.topic.cmp(&b.topic))
        });
        clusters.truncate(limit);
        Ok(clusters)
    }

    // =========================================================================
    // SHO-118: DECISION LINEAGE GRAPH METHODS
    // =========================================================================

    /// Get the lineage graph for direct access
    pub fn lineage_graph(&self) -> &Arc<lineage::LineageGraph> {
        &self.lineage_graph
    }

    /// Infer and store lineage between a new memory and existing memories
    ///
    /// Called after storing a new memory to automatically detect causal relationships.
    /// Uses entity overlap, temporal proximity, and memory type patterns.
    pub fn infer_lineage_for_memory(
        &self,
        user_id: &str,
        new_memory: &Memory,
        candidate_memories: &[Memory],
    ) -> Result<Vec<LineageEdge>> {
        let mut inferred_edges = Vec::new();

        for candidate in candidate_memories {
            // Try inferring from candidate to new memory (candidate caused new)
            if let Some((relation, confidence)) =
                self.lineage_graph.infer_relation(candidate, new_memory)
            {
                let existing = self
                    .lineage_graph
                    .get_edges_from(user_id, &candidate.id)?
                    .into_iter()
                    .find(|e| e.to == new_memory.id);
                match existing {
                    // A stronger re-inference updates an inferred edge; a confirmed or
                    // explicit edge is a person's statement and stays as it is.
                    Some(mut old)
                        if old.source == lineage::LineageSource::Inferred
                            && confidence > old.confidence =>
                    {
                        old.confidence = confidence;
                        old.relation = relation;
                        self.lineage_graph.store_edge(user_id, &old)?;
                    }
                    Some(_) => {}
                    None => {
                        let edge = LineageEdge::inferred(
                            candidate.id.clone(),
                            new_memory.id.clone(),
                            relation,
                            confidence,
                        );
                        self.lineage_graph.store_edge(user_id, &edge)?;
                        inferred_edges.push(edge);
                    }
                }
            }
        }

        // Check for branch signal in memory content
        if lineage::LineageGraph::detect_branch_signal(&new_memory.experience.content) {
            // Ensure main branch exists
            self.lineage_graph.ensure_main_branch(user_id)?;
        }

        Ok(inferred_edges)
    }

    /// Trace lineage from a memory
    pub fn trace_lineage(
        &self,
        user_id: &str,
        memory_id: &MemoryId,
        direction: TraceDirection,
        max_depth: usize,
    ) -> Result<LineageTrace> {
        self.lineage_graph
            .trace(user_id, memory_id, direction, max_depth)
    }

    /// Find the root cause of a memory
    pub fn find_root_cause(&self, user_id: &str, memory_id: &MemoryId) -> Result<Option<MemoryId>> {
        self.lineage_graph.find_root_cause(user_id, memory_id)
    }

    /// Get lineage statistics
    pub fn lineage_stats(&self, user_id: &str) -> Result<LineageStats> {
        self.lineage_graph.stats(user_id)
    }

    /// Decay facts for all users during maintenance
    ///
    /// Facts decay based on lack of reinforcement. The decay rate is modulated by support_count:
    /// - Higher support = slower decay (fact is well-established)
    /// - Lower support = faster decay (fact is tentative)
    ///
    /// Returns (facts_decayed, facts_deleted)
    fn decay_facts_for_all_users(&self) -> Result<(usize, usize)> {
        use crate::constants::{
            FACT_DECAY_GRACE_DAYS, FACT_DECAY_HALF_LIFE_BASE_DAYS,
            FACT_DECAY_HALF_LIFE_PER_SUPPORT_DAYS,
        };
        const DELETE_CONFIDENCE: f32 = 0.1;

        let now = chrono::Utc::now();
        let mut total_decayed = 0;
        let mut total_deleted = 0;

        let user_ids = self.fact_store.list_users(100)?;

        for user_id in &user_ids {
            // Retired facts decay too; purged ones are the reaper's.
            let facts = self.fact_store.list_filtered(user_id, 10000, true)?;

            for mut fact in facts {
                if fact.purged_at.is_some() {
                    continue;
                }
                let days_since_reinforcement = (now - fact.last_reinforced).num_days();

                // Grace period: no decay at all
                if days_since_reinforcement <= FACT_DECAY_GRACE_DAYS {
                    continue;
                }

                let confidence_before = fact.confidence;

                // Exponential half-life decay: confidence × 0.5^(elapsed / half_life)
                // Half-life grows linearly with support_count — each corroborating source
                // is genuine evidence that the fact is stable knowledge.
                // A retired fact loses the support extension: otherwise the more often a
                // wrong claim was re-derived, the longer it would outlive its correction.
                let elapsed = (days_since_reinforcement - FACT_DECAY_GRACE_DAYS) as f64;
                let support_extension = if compression::is_active(&fact, now) {
                    fact.support_count as f64 * FACT_DECAY_HALF_LIFE_PER_SUPPORT_DAYS
                } else {
                    0.0
                };
                let half_life = FACT_DECAY_HALF_LIFE_BASE_DAYS + support_extension;
                let decay_factor = self
                    .fact_store
                    .apply_decay(user_id, &fact, elapsed, half_life)?;
                fact.confidence = (confidence_before * decay_factor).max(0.0);

                // Delete if below threshold
                if fact.confidence < DELETE_CONFIDENCE {
                    // Record deletion event (persists significant events)
                    self.record_consolidation_event_for_user(
                        user_id,
                        ConsolidationEvent::FactDeleted {
                            fact_id: fact.id.clone(),
                            fact_content: fact.fact.clone(),
                            final_confidence: fact.confidence,
                            support_count: fact.support_count,
                            reason: format!("confidence_below_{}", DELETE_CONFIDENCE),
                            timestamp: now,
                        },
                    );

                    self.fact_store.delete(user_id, &fact.id)?;
                    total_deleted += 1;
                } else if (confidence_before - fact.confidence) > 0.001 {
                    // Record decay event (not significant - routine maintenance)
                    self.record_consolidation_event(ConsolidationEvent::FactDecayed {
                        fact_id: fact.id.clone(),
                        fact_content: fact.fact.clone(),
                        confidence_before,
                        confidence_after: fact.confidence,
                        days_since_reinforcement,
                        timestamp: now,
                    });

                    self.fact_store.update(user_id, &fact)?;
                    total_decayed += 1;
                }
            }
        }

        if total_decayed > 0 || total_deleted > 0 {
            tracing::info!(
                facts_decayed = total_decayed,
                facts_deleted = total_deleted,
                "Fact maintenance complete"
            );
        }

        Ok((total_decayed, total_deleted))
    }
}

/// Automatic persistence on drop - ensures vector index and ID mappings survive restarts
///
/// This is CRITICAL for local memory: when the system shuts down (gracefully or via drop),
/// all in-memory state (vector index, ID mappings) must be persisted to disk.
impl Drop for MemorySystem {
    fn drop(&mut self) {
        // Vector index saved via explicit shutdown (save_all_vector_indices)
        // Do NOT save here - Drop fires for temporary instances, overwriting valid saves

        // Flush RocksDB WAL to ensure all writes are durable
        if let Err(e) = self.long_term_memory.flush() {
            tracing::error!("Failed to flush storage on shutdown: {}", e);
        }
    }
}

// =============================================================================
// Fact Narrative Helpers (private, used by MemorySystem::build_fact_narratives)
// =============================================================================

/// Build a single [`FactCluster`] from a set of fact indices.
fn build_single_cluster(all_facts: &[SemanticFact], indices: &[usize]) -> FactCluster {
    use std::collections::HashMap;

    let mut entity_counts: HashMap<&str, usize> = HashMap::new();
    let mut cluster_facts: Vec<SemanticFact> = Vec::with_capacity(indices.len());

    for &i in indices {
        let f = &all_facts[i];
        cluster_facts.push(f.clone());
        for e in &f.related_entities {
            *entity_counts.entry(e.as_str()).or_default() += 1;
        }
    }

    cluster_facts.sort_by_key(|f| f.created_at);

    let topic = entity_counts
        .iter()
        .max_by_key(|(_, c)| *c)
        .map(|(n, _)| (*n).to_string())
        .unwrap_or_else(|| "General".to_string());

    let mut entities: Vec<String> = entity_counts.keys().map(|e| (*e).to_string()).collect();
    entities.sort();

    let narrative = if cluster_facts.len() == 1 {
        format!("Regarding {}: {}", topic, cluster_facts[0].fact)
    } else {
        let mut lines = vec![format!(
            "Regarding {} ({} facts):",
            topic,
            cluster_facts.len()
        )];
        for (i, f) in cluster_facts.iter().enumerate() {
            let label = if f.confidence >= 0.8 {
                "established"
            } else if f.confidence >= 0.5 {
                "probable"
            } else {
                "tentative"
            };
            lines.push(format!("  {}. [{}] {}", i + 1, label, f.fact));
        }
        lines.join("\n")
    };

    let causal_chains = detect_causal_chains(&cluster_facts);

    let avg_confidence = if cluster_facts.is_empty() {
        0.0
    } else {
        cluster_facts.iter().map(|f| f.confidence).sum::<f32>() / cluster_facts.len() as f32
    };
    let total_support: usize = cluster_facts.iter().map(|f| f.support_count).sum();

    FactCluster {
        topic,
        entities,
        facts: cluster_facts,
        narrative,
        avg_confidence,
        total_support,
        causal_chains,
    }
}

/// Detect causal relationships between temporally ordered facts that share at
/// least one entity. Heuristic keyword analysis on the *later* fact classifies
/// the relation as `superseded_by` > `resolved_by` > `informed_by` > `led_to`.
fn detect_causal_chains(sorted_facts: &[SemanticFact]) -> Vec<CausalFactLink> {
    const SUPERSEDED_KEYWORDS: &[&str] = &[
        "replaced",
        "instead",
        "no longer",
        "removed",
        "upgraded",
        "converted",
        "refactored",
        "deprecated",
    ];
    const RESOLVED_KEYWORDS: &[&str] = &[
        "fixed",
        "resolved",
        "patched",
        "corrected",
        "addressed",
        "eliminated",
    ];
    const INFORMED_KEYWORDS: &[&str] = &[
        "based on",
        "learned from",
        "following",
        "after discovering",
        "informed by",
        "derived from",
    ];
    const GENERAL_EVOLUTION: &[&str] = &[
        "migrated",
        "updated",
        "changed",
        "now uses",
        "switched",
        "added",
        "resulted in",
        "prompted",
        "triggered",
        "spawned",
        "caused",
        "introduced",
        "implemented",
        "enabled",
    ];

    let mut chains = Vec::new();
    let lowered: Vec<String> = sorted_facts.iter().map(|f| f.fact.to_lowercase()).collect();
    let all_keywords: Vec<&str> = SUPERSEDED_KEYWORDS
        .iter()
        .chain(RESOLVED_KEYWORDS.iter())
        .chain(INFORMED_KEYWORDS.iter())
        .chain(GENERAL_EVOLUTION.iter())
        .copied()
        .collect();

    for i in 0..sorted_facts.len() {
        for j in (i + 1)..sorted_facts.len() {
            let a = &sorted_facts[i];
            let b = &sorted_facts[j];

            let shared = a
                .related_entities
                .iter()
                .any(|e| b.related_entities.contains(e));
            if !shared {
                continue;
            }

            let b_lower = &lowered[j];
            let has_evolution = all_keywords.iter().any(|kw| b_lower.contains(kw));
            if !has_evolution {
                continue;
            }

            let relation = if SUPERSEDED_KEYWORDS.iter().any(|kw| b_lower.contains(kw)) {
                "superseded_by"
            } else if RESOLVED_KEYWORDS.iter().any(|kw| b_lower.contains(kw)) {
                "resolved_by"
            } else if INFORMED_KEYWORDS.iter().any(|kw| b_lower.contains(kw)) {
                "informed_by"
            } else {
                "led_to"
            };

            chains.push(CausalFactLink {
                from_fact_id: a.id.clone(),
                to_fact_id: b.id.clone(),
                from_fact: a.fact.clone(),
                to_fact: b.fact.clone(),
                relation: relation.to_string(),
            });
        }
    }

    chains
}

#[cfg(test)]
mod reconsolidation_expiry_tests {
    use super::*;
    use tempfile::TempDir;

    fn fresh_system() -> (MemorySystem, TempDir) {
        let tmp = TempDir::new().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let sys = MemorySystem::new(config, None).expect("memory system");
        (sys, tmp)
    }

    fn shadow_for(
        id: &MemoryId,
        expires_at: chrono::DateTime<chrono::Utc>,
        count: u32,
    ) -> types::ReconsolidationShadow {
        types::ReconsolidationShadow {
            memory_id: id.clone(),
            opened_at: expires_at - chrono::Duration::seconds(300),
            expires_at,
            retrieval_context: "test query".to_string(),
            consecutive_retrieval_count: count,
            last_retrieval_at: expires_at,
        }
    }

    #[test]
    fn disabled_dials_is_a_noop_and_retains_shadows() {
        let (sys, _tmp) = fresh_system();
        let now = chrono::Utc::now();
        let id = MemoryId(uuid::Uuid::new_v4());
        sys.reconsolidation_shadows.write().insert(
            id.clone(),
            shadow_for(&id, now - chrono::Duration::seconds(10), 1),
        );

        // Default dials: reconsolidation disabled -> no-op, shadow retained (parity).
        let stats = sys.run_reconsolidation_expiry(now);
        assert_eq!(stats, ReconsolidationStats::default());
        assert!(
            sys.has_active_shadow(&id),
            "shadow must survive when disabled"
        );
    }

    #[test]
    fn enabled_drains_only_expired_non_working_shadows() {
        let (sys, _tmp) = fresh_system();
        sys.set_cognitive_dials(CognitiveDials {
            reconsolidation_enabled: true,
            ..Default::default()
        });
        let now = chrono::Utc::now();

        // Expired, not working-memory-class -> drained.
        let expired_id = MemoryId(uuid::Uuid::new_v4());
        sys.reconsolidation_shadows.write().insert(
            expired_id.clone(),
            shadow_for(&expired_id, now - chrono::Duration::seconds(10), 1),
        );
        // Not yet expired -> retained.
        let fresh_id = MemoryId(uuid::Uuid::new_v4());
        sys.reconsolidation_shadows.write().insert(
            fresh_id.clone(),
            shadow_for(&fresh_id, now + chrono::Duration::seconds(300), 1),
        );
        // Expired but working-memory-class (count >= threshold) -> retained.
        let working_id = MemoryId(uuid::Uuid::new_v4());
        sys.reconsolidation_shadows.write().insert(
            working_id.clone(),
            shadow_for(
                &working_id,
                now - chrono::Duration::seconds(10),
                crate::constants::RECONSOLIDATION_WORKING_MEMORY_THRESHOLD,
            ),
        );

        let stats = sys.run_reconsolidation_expiry(now);
        // Only the expired non-working shadow drains; applied=0 (no tiered memory).
        assert_eq!(stats.expired, 1, "exactly one shadow expired");
        assert_eq!(stats.applied, 0, "no tiered memory to apply to");
        assert!(
            !sys.has_active_shadow(&expired_id),
            "expired shadow drained"
        );
        assert!(
            sys.has_active_shadow(&fresh_id),
            "unexpired shadow retained"
        );
        assert!(
            sys.has_active_shadow(&working_id),
            "working-memory-class shadow retained"
        );
    }
}

#[cfg(test)]
mod prefetch_tick_integration_tests {
    use super::*;
    use tempfile::TempDir;

    fn fresh_system() -> (MemorySystem, TempDir) {
        let tmp = TempDir::new().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let sys = MemorySystem::new(config, None).expect("memory system");
        (sys, tmp)
    }

    fn remember_at(
        sys: &MemorySystem,
        content: &str,
        at: chrono::DateTime<chrono::Utc>,
    ) -> MemoryId {
        let exp = Experience {
            content: content.to_string(),
            ..Default::default()
        };
        sys.remember(exp, Some(at)).expect("remember")
    }

    fn remember_now(sys: &MemorySystem, content: &str) -> MemoryId {
        remember_at(sys, content, chrono::Utc::now())
    }

    /// `VELD_EVAL_NOW` pinned for one test, restored on drop. The tick reads the scoring
    /// clock, and a harness test in this binary pins `SHODH_EVAL_NOW` for the rest of the
    /// process; `VELD_` wins over it.
    struct PinnedScoringClock {
        _env: std::sync::MutexGuard<'static, ()>,
        previous: Option<String>,
    }

    impl PinnedScoringClock {
        fn at(rfc3339: &str) -> (Self, chrono::DateTime<chrono::Utc>) {
            let env = crate::memory::ablation::ENV_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let previous = std::env::var("VELD_EVAL_NOW").ok();
            std::env::set_var("VELD_EVAL_NOW", rfc3339);
            let now = chrono::DateTime::parse_from_rfc3339(rfc3339)
                .expect("an RFC 3339 instant")
                .with_timezone(&chrono::Utc);
            (
                Self {
                    _env: env,
                    previous,
                },
                now,
            )
        }
    }

    impl Drop for PinnedScoringClock {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("VELD_EVAL_NOW", value),
                None => std::env::remove_var("VELD_EVAL_NOW"),
            }
        }
    }

    /// A memory accessed on a synthetic weekly rhythm is warmed back into the
    /// session tier by a simulated heavy prefetch tick. The rhythm is laid out on a
    /// scoring clock far from the wall clock, so the tick must judge it on that clock.
    #[test]
    fn periodic_memory_is_warm_in_session_after_tick() {
        let (_clock, now) = PinnedScoringClock::at("2025-03-04T12:00:00Z");
        let (sys, _tmp) = fresh_system();

        let id = remember_at(&sys, "weekly standup notes for the platform team", now);

        // Synthetic weekly rhythm: last access exactly one fallback-period
        // (7 days) ago => the due-predictor marks it due under the default
        // [7,30,365] scales (sample_count < 50 => FFT falls back, dominant = 7d).
        let history: Vec<chrono::DateTime<chrono::Utc>> = (0..6)
            .rev()
            .map(|w| now - chrono::Duration::days(7 * (w + 1)))
            .collect();
        sys.test_set_access_history(&id, history)
            .expect("set access history");

        // Clear the session tier so ONLY the prefetch tick can re-warm it.
        sys.test_clear_session();
        assert!(
            !sys.test_session_contains(&id),
            "precondition: memory must not be warm before the tick"
        );

        let warmed = sys.run_prefetch_tick("user_a");

        assert!(
            sys.test_session_contains(&id),
            "rhythm-predicted memory must be warm in the session tier after a heavy tick (warmed={warmed})"
        );
        assert!(warmed >= 1, "tick must report >=1 warmed memory");
    }

    /// Per-user isolation: user A's prefetch tick never warms user B's memory,
    /// and vice versa. Each user is a distinct MemorySystem (the per-user memory),
    /// so a tick can only ever touch its own tiers.
    #[test]
    fn prefetch_is_per_user_isolated() {
        let (sys_a, _tmp_a) = fresh_system();
        let (sys_b, _tmp_b) = fresh_system();
        let now = chrono::Utc::now();

        let id_a = remember_now(&sys_a, "user A private retrospective doc");
        let id_b = remember_now(&sys_b, "user B private architecture doc");

        let history: Vec<chrono::DateTime<chrono::Utc>> = (0..6)
            .rev()
            .map(|w| now - chrono::Duration::days(7 * (w + 1)))
            .collect();
        sys_a
            .test_set_access_history(&id_a, history.clone())
            .expect("set A history");
        sys_b
            .test_set_access_history(&id_b, history)
            .expect("set B history");

        sys_a.test_clear_session();
        sys_b.test_clear_session();

        // Run A's tick. It must only ever touch A's tiers.
        sys_a.run_prefetch_tick("user_a");

        assert!(
            !sys_a.test_session_contains(&id_b),
            "user A's session must NEVER contain user B's memory"
        );
        assert!(
            !sys_b.test_session_contains(&id_a),
            "user B's session must NEVER contain user A's memory"
        );
        // B's tick did not run; B's session stays empty of A's id regardless.
        sys_b.run_prefetch_tick("user_b");
        assert!(
            !sys_b.test_session_contains(&id_a),
            "user B's tick must not warm user A's memory"
        );
    }

    /// The tick is a no-op-safe addition: running it on an empty system warms
    /// nothing and never panics (reversion guard — existing behavior unchanged
    /// when prefetch yields nothing).
    #[test]
    fn tick_on_empty_system_is_safe_noop() {
        let (sys, _tmp) = fresh_system();
        let warmed = sys.run_prefetch_tick("user_empty");
        assert_eq!(warmed, 0, "empty system warms nothing");
    }
}

// =============================================================================
// Temporal validation gate — event-time regression guard (R0)
// =============================================================================
//
// These tests call `MemorySystem::filter_facts_by_time_window` directly
// (accessible here because we are inside the `memory` module — `use super::*`
// in the outer test modules does not reach private associated fns, but this
// module IS `memory::mod`, so private items are visible).
//
// CLOCK-STABILITY RATIONALE (B5)
// --------------------------------
// All dates used here are fixed absolute values chosen to be far from any
// realistic wall-clock "now":
//
//   • Planned-event test : conversation_date 2025-01-15, event March 2025
//     → won't overlap with current date until at least March 2025 (and the
//       test is deterministic regardless: the gate is exercised by comparing
//       a FIXED window against a FIXED event date, not against Utc::now()).
//
//   • Historical test    : conversation_date 2025-06-10, event Year(2022)
//     → 2022 is a past absolute year; will never be "now".
//
//   • Unknown-fallback   : conversation_date 2030-05-15
//     → Far in the future; no expiry is set so `is_expired` (which does call
//       Utc::now()) always returns false.
//
//   • Excluded sentinel  : event Year(2019)
//     → A different absolute year; never ambiguous.
//
// The function under test (`filter_facts_by_time_window`) computes its window
// from `query_temporal.date_range()` which we provide as hand-built
// `TemporalExtraction` structs carrying fixed NaiveDates — no Utc::now()
// involved in the gate itself.
//
// Tests are NOT #[ignore] so they run in the standard `cargo test` pass.
// =============================================================================
#[cfg(test)]
mod temporal_gate_regression_tests {
    use super::*;
    use chrono::{NaiveDate, TimeZone};

    /// Build a minimal TemporalFact whose only variable fields are
    /// `resolved_time`, `conversation_date`, and `source_memory_id`.
    /// All other fields are stable test fixtures.
    fn make_fact(
        id: &str,
        resolved_time: temporal_facts::ResolvedTime,
        conversation_date: chrono::DateTime<chrono::Utc>,
    ) -> temporal_facts::TemporalFact {
        temporal_facts::TemporalFact {
            id: id.to_string(),
            entity: "test_entity".to_string(),
            event: "test_event".to_string(),
            event_stems: vec!["test".to_string()],
            event_type: temporal_facts::EventType::Planned,
            relative_time: None,
            resolved_time,
            source_memory_id: MemoryId(uuid::Uuid::new_v4()),
            conversation_date,
            confidence: 1.0,
            source_text: "test source text".to_string(),
            valid_from: None,
            valid_until: None,
        }
    }

    /// Build a `TemporalExtraction` with a single inclusive date window.
    /// The gate widens by ±7 days internally, but we set the window to cover
    /// the target month exactly, so the ±7 days expansion only helps, not hurts.
    fn make_window(start: NaiveDate, end: NaiveDate) -> query_parser::TemporalExtraction {
        query_parser::TemporalExtraction {
            refs: vec![], // unused by filter_facts_by_time_window
            earliest: Some(start),
            latest: Some(end),
            query_bounds: vec![], // F6 added this field; tests don't exercise it
        }
    }

    // -------------------------------------------------------------------------
    // Case 1 — PLANNED event
    //
    // Scenario: on 2025-01-15 someone says "we're planning to go camping in
    //           March 2025".  The fact is stored with
    //           • conversation_date = 2025-01-15  (when mentioned)
    //           • resolved_time    = MonthYear { month: 3, year: 2025 }
    //                                (when the event IS)
    //
    // A query asking "what is happening in March 2025?" supplies a window of
    // [2025-03-01, 2025-03-31].  The gate MUST validate on event time and
    // RETAIN the fact.  If it incorrectly used conversation_date (Jan 15) the
    // fact would fall outside the March window and be silently dropped.
    // -------------------------------------------------------------------------
    #[test]
    fn planned_event_retained_by_event_time_not_mention_time() {
        // conversation_date: 2025-01-15 — when the user mentioned camping
        let mention_date = chrono::Utc.with_ymd_and_hms(2025, 1, 15, 12, 0, 0).unwrap();

        let fact = make_fact(
            "planned-camping-2025",
            temporal_facts::ResolvedTime::MonthYear {
                month: 3,
                year: 2025,
            },
            mention_date,
        );

        // Query window: all of March 2025
        let window = make_window(
            NaiveDate::from_ymd_opt(2025, 3, 1).unwrap(),
            NaiveDate::from_ymd_opt(2025, 3, 31).unwrap(),
        );

        let facts = [fact];
        let retained = MemorySystem::filter_facts_by_time_window(&facts, &window);

        assert_eq!(
            retained.len(),
            1,
            "planned event in March 2025 MUST be retained when querying March 2025 \
             (gate uses event-time, not mention-time)"
        );
    }

    // -------------------------------------------------------------------------
    // Case 2 — HISTORICAL event
    //
    // Scenario: on 2025-06-10 someone recalls "I painted that in 2022".  The
    //           fact is stored with
    //           • conversation_date = 2025-06-10  (when mentioned)
    //           • resolved_time    = Year(2022)   (when the event happened)
    //
    // A query for "what happened in 2022?" supplies a window of
    // [2022-01-01, 2022-12-31].  The gate MUST validate on event time and
    // RETAIN the fact.  Using conversation_date (2025) would incorrectly drop it.
    // -------------------------------------------------------------------------
    #[test]
    fn historical_event_retained_by_event_time_not_mention_time() {
        // conversation_date: 2025-06-10 — when the user mentioned the painting
        let mention_date = chrono::Utc.with_ymd_and_hms(2025, 6, 10, 9, 0, 0).unwrap();

        let fact = make_fact(
            "historical-painting-2022",
            temporal_facts::ResolvedTime::Year(2022),
            mention_date,
        );

        // Query window: full calendar year 2022
        let window = make_window(
            NaiveDate::from_ymd_opt(2022, 1, 1).unwrap(),
            NaiveDate::from_ymd_opt(2022, 12, 31).unwrap(),
        );

        let facts = [fact];
        let retained = MemorySystem::filter_facts_by_time_window(&facts, &window);

        assert_eq!(
            retained.len(),
            1,
            "historical event in 2022 MUST be retained when querying 2022 \
             (gate uses event-time, not mention-time)"
        );
    }

    // -------------------------------------------------------------------------
    // Case 3 — UNKNOWN resolved time falls back to conversation_date
    //
    // Scenario: a fact cannot resolve its event time
    //           (resolved_time = Unknown).  The gate falls back to
    //           conversation_date per the documented contract.
    //
    //           conversation_date = 2030-05-15; query window = May 2030.
    //           The fact MUST be retained via the fallback path.
    // -------------------------------------------------------------------------
    #[test]
    fn unknown_resolved_time_falls_back_to_conversation_date() {
        // conversation_date: 2030-05-15
        let conv_date = chrono::Utc.with_ymd_and_hms(2030, 5, 15, 8, 0, 0).unwrap();

        let fact = make_fact(
            "unknown-time-fact",
            temporal_facts::ResolvedTime::Unknown,
            conv_date,
        );

        // Query window: all of May 2030
        let window = make_window(
            NaiveDate::from_ymd_opt(2030, 5, 1).unwrap(),
            NaiveDate::from_ymd_opt(2030, 5, 31).unwrap(),
        );

        let facts = [fact];
        let retained = MemorySystem::filter_facts_by_time_window(&facts, &window);

        assert_eq!(
            retained.len(),
            1,
            "fact with Unknown resolved_time MUST be retained when \
             conversation_date falls in the query window (fallback path)"
        );
    }

    // -------------------------------------------------------------------------
    // Case 4 — Sentinel: fact outside the query window is EXCLUDED
    //
    // A fact with event Year(2019) queried against a 2022 window must NOT be
    // returned.  This ensures the gate is actually filtering, not passing
    // everything through.
    // -------------------------------------------------------------------------
    #[test]
    fn fact_outside_window_is_excluded() {
        let conv_date = chrono::Utc.with_ymd_and_hms(2025, 6, 1, 0, 0, 0).unwrap();

        let fact = make_fact(
            "sentinel-2019-event",
            temporal_facts::ResolvedTime::Year(2019),
            conv_date,
        );

        // Query window: full calendar year 2022
        let window = make_window(
            NaiveDate::from_ymd_opt(2022, 1, 1).unwrap(),
            NaiveDate::from_ymd_opt(2022, 12, 31).unwrap(),
        );

        let facts = [fact];
        let retained = MemorySystem::filter_facts_by_time_window(&facts, &window);

        assert_eq!(
            retained.len(),
            0,
            "fact with event in 2019 MUST be excluded from a 2022 query window"
        );
    }

    // -------------------------------------------------------------------------
    // Case 5 — No temporal refs → gate returns empty vec (caller falls through)
    //
    // When the query carries no parsed temporal refs, the gate contract says it
    // returns an empty Vec so callers can fall through to unfiltered results.
    // -------------------------------------------------------------------------
    #[test]
    fn empty_query_window_returns_empty() {
        let conv_date = chrono::Utc.with_ymd_and_hms(2025, 3, 15, 0, 0, 0).unwrap();

        let fact = make_fact(
            "any-fact",
            temporal_facts::ResolvedTime::Year(2025),
            conv_date,
        );

        // A TemporalExtraction with no refs and no date bounds
        let empty_window = query_parser::TemporalExtraction::default();

        let facts = [fact];
        let result = MemorySystem::filter_facts_by_time_window(&facts, &empty_window);

        assert!(
            result.is_empty(),
            "gate MUST return empty vec when query has no temporal refs \
             (contract: callers fall through to unfiltered results)"
        );
    }
}

#[cfg(test)]
mod recall_readonly_tests {
    use super::recall_readonly;
    use std::sync::Mutex;

    // Process-wide env; serialise the tests that touch it.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_env(pairs: &[(&str, Option<&str>)], f: impl FnOnce()) {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (k, v) in pairs {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
        f();
        for (k, _) in pairs {
            std::env::remove_var(k);
        }
    }

    #[test]
    fn unset_means_writes_on() {
        with_env(
            &[
                ("VELD_RECALL_READONLY", None),
                ("SHODH_RECALL_READONLY", None),
            ],
            || {
                assert!(!recall_readonly());
            },
        );
    }

    /// The imported harness pins the upstream spelling; it must not be silently ignored.
    #[test]
    fn either_spelling_arms_the_gate() {
        with_env(
            &[
                ("VELD_RECALL_READONLY", Some("1")),
                ("SHODH_RECALL_READONLY", None),
            ],
            || {
                assert!(recall_readonly());
            },
        );
        with_env(
            &[
                ("VELD_RECALL_READONLY", None),
                ("SHODH_RECALL_READONLY", Some("1")),
            ],
            || {
                assert!(recall_readonly());
            },
        );
    }

    #[test]
    fn only_one_is_on_and_veld_wins_when_both_are_set() {
        with_env(
            &[
                ("VELD_RECALL_READONLY", Some("0")),
                ("SHODH_RECALL_READONLY", Some("1")),
            ],
            || {
                assert!(
                    !recall_readonly(),
                    "VELD_ explicitly off outranks the upstream spelling"
                );
            },
        );
        with_env(
            &[
                ("VELD_RECALL_READONLY", Some("true")),
                ("SHODH_RECALL_READONLY", None),
            ],
            || {
                assert!(
                    !recall_readonly(),
                    "only the literal 1 arms it, as upstream"
                );
            },
        );
    }
}

#[cfg(test)]
mod embedder_selection_tests {
    // Explicit `VELD_EMBEDDER` and the corpus-marker stickiness. The automatic HTTP probe is
    // off under cfg(test) (see the selection block), so these drive the explicit path.
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_embedder_env(value: Option<&str>, f: impl FnOnce()) {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match value {
            Some(v) => std::env::set_var("VELD_EMBEDDER", v),
            None => std::env::remove_var("VELD_EMBEDDER"),
        }
        f();
        std::env::remove_var("VELD_EMBEDDER");
    }

    #[test]
    fn marker_helper_only_returns_http_ids() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(super::marker_names_http(dir.path()), None, "no marker");
        std::fs::write(dir.path().join(".veld_embedder"), "minilm\n").unwrap();
        assert_eq!(super::marker_names_http(dir.path()), None, "local id");
        std::fs::write(dir.path().join(".veld_embedder"), "unverified:http://x#m").unwrap();
        assert_eq!(
            super::marker_names_http(dir.path()),
            None,
            "unverified provenance"
        );
        std::fs::write(
            dir.path().join(".veld_embedder"),
            "http://127.0.0.1:1234#text-embedding-nomic-embed-text-v1.5\n",
        )
        .unwrap();
        assert_eq!(
            super::marker_names_http(dir.path()).as_deref(),
            Some("http://127.0.0.1:1234#text-embedding-nomic-embed-text-v1.5")
        );
    }

    /// An explicit ask that cannot be honoured is an error, not a fallback.
    #[test]
    fn explicit_http_to_a_dead_port_refuses_instead_of_falling_back() {
        with_embedder_env(Some("http://127.0.0.1:9#nothing"), || {
            let dir = tempfile::tempdir().unwrap();
            let config = super::MemoryConfig {
                storage_path: dir.path().to_path_buf(),
                ..Default::default()
            };
            let err = super::MemorySystem::new(config, None)
                .err()
                .map(|e| format!("{e:#}"))
                .unwrap_or_default();
            assert!(err.contains("127.0.0.1:9"), "must name the endpoint: {err}");
        });
    }

    #[test]
    fn an_unknown_embedder_name_is_refused() {
        with_embedder_env(Some("bogus"), || {
            let dir = tempfile::tempdir().unwrap();
            let config = super::MemoryConfig {
                storage_path: dir.path().to_path_buf(),
                ..Default::default()
            };
            let err = super::MemorySystem::new(config, None)
                .err()
                .map(|e| format!("{e:#}"))
                .unwrap_or_default();
            assert!(err.contains("not understood"), "{err}");
        });
    }

    /// Opens a store whose corpus marker names `marker`; the system drops before its directory.
    fn open_with_marker(marker: &str) -> (super::MemorySystem, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".veld_embedder"), marker).unwrap();
        let config = super::MemoryConfig {
            storage_path: dir.path().to_path_buf(),
            ..Default::default()
        };
        let system = super::MemorySystem::new(config, None)
            .unwrap_or_else(|e| panic!("store on {marker} must open: {e:#}"));
        (system, dir)
    }

    /// Tenants whose stores resolve to the same model hold one primary instance, probed once;
    /// a store whose corpus marker names another endpoint gets its own.
    #[test]
    fn tenants_on_one_spec_share_the_primary_and_markers_keep_theirs() {
        use crate::embeddings::test_support::FakeEmbeddingServer;
        use std::sync::Arc;

        let a = FakeEmbeddingServer::start("fake-shared-a", 8);
        let b = FakeEmbeddingServer::start("fake-shared-b", 8);
        with_embedder_env(None, || {
            let (first, _d1) = open_with_marker(&a.id());
            let (second, _d2) = open_with_marker(&a.id());
            assert!(
                Arc::ptr_eq(
                    first.embedder().primary_embedder(),
                    second.embedder().primary_embedder()
                ),
                "one spec, one instance"
            );
            assert_eq!(a.model_listings(), 1, "the probe runs once per spec");

            let (other, _d3) = open_with_marker(&b.id());
            assert!(!Arc::ptr_eq(
                first.embedder().primary_embedder(),
                other.embedder().primary_embedder()
            ));
            assert_eq!(first.embedder().primary_id(), a.id());
            assert_eq!(other.embedder().primary_id(), b.id());
        });
    }

    /// LIVE: `VELD_LIVE_EMBEDDER=1 cargo test -- --ignored live_http_primary` against a running
    /// OpenAI-compatible embedding server (LM Studio :1234 with nomic loaded). Proves the whole
    /// path: explicit selection, probe, task prefixes, 768-d vectors, remember → recall, and the
    /// marker the corpus is left with.
    #[test]
    #[ignore]
    fn live_http_primary_round_trip() {
        if std::env::var("VELD_LIVE_EMBEDDER").as_deref() != Ok("1") {
            eprintln!("skipped: VELD_LIVE_EMBEDDER!=1");
            return;
        }
        with_embedder_env(Some("http"), || {
            let dir = tempfile::tempdir().unwrap();
            let config = super::MemoryConfig {
                storage_path: dir.path().to_path_buf(),
                ..Default::default()
            };
            let system = super::MemorySystem::new(config, None)
                .expect("HTTP primary must construct against the live server");
            let info = crate::embeddings::primary_embedder_info().expect("primary recorded");
            assert_eq!(info.kind, "http");
            assert_eq!(info.dimension, 768, "{info:?}");
            assert!(
                info.id.contains('#'),
                "identity must carry the model: {}",
                info.id
            );

            let id = system
                .remember(
                    super::Experience {
                        content: "the tide left a strandline of kelp along the whole beach".into(),
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            let q = super::Query {
                query_text: Some("seaweed washed up by the sea".into()),
                max_results: 3,
                ..Default::default()
            };
            let hits = system.recall(&q).unwrap();
            assert!(
                hits.iter().any(|m| m.id == id),
                "semantic recall must find the record among {}",
                hits.len()
            );
        });
    }
}

#[cfg(test)]
mod simulate_edge_aging_tests {
    use super::*;
    use crate::graph_memory::{
        EdgeSource, EdgeTier, EntityLabel, EntityNode, GraphMemory, LtpStatus, RelationType,
        RelationshipEdge,
    };
    use chrono::{Duration, Utc};
    use tempfile::TempDir;

    fn edge(
        from: uuid::Uuid,
        to: uuid::Uuid,
        tier: EdgeTier,
        strength: f32,
        ltp: LtpStatus,
    ) -> RelationshipEdge {
        let now = Utc::now();
        RelationshipEdge {
            uuid: uuid::Uuid::new_v4(),
            from_entity: from,
            to_entity: to,
            relation_type: RelationType::RelatedTo,
            strength,
            created_at: now,
            valid_at: now,
            invalidated_at: None,
            source_episode_id: None,
            context: String::new(),
            last_activated: now,
            activation_count: 1,
            ltp_status: ltp,
            activation_timestamps: None,
            tier,
            created_by: EdgeSource::CoOccurrence,
            entity_confidence: None,
            forward_strength: strength,
            backward_strength: strength,
            strengthening_sources: Default::default(),
            last_corroborated: None,
        }
    }

    fn entity(name: &str) -> EntityNode {
        EntityNode {
            uuid: uuid::Uuid::new_v4(),
            name: name.to_string(),
            labels: vec![EntityLabel::Concept],
            created_at: Utc::now(),
            last_seen_at: Utc::now(),
            mention_count: 1,
            summary: String::new(),
            attributes: std::collections::HashMap::new(),
            name_embedding: None,
            salience: 0.5,
            is_proper_noun: false,
            pii_classification: crate::graph_memory::PiiClassification::Clean,
        }
    }

    #[test]
    fn simulate_edge_aging_steps_real_graph_decay_at_the_cadence() {
        let tmp = TempDir::new().expect("temp dir");
        let mut sys = MemorySystem::new(
            MemoryConfig {
                storage_path: tmp.path().to_path_buf(),
                ..Default::default()
            },
            None,
        )
        .expect("memory system");
        assert_eq!(
            sys.simulate_edge_aging(30.0, 6).unwrap(),
            0,
            "no graph configured"
        );

        let graph_dir = TempDir::new().expect("graph dir");
        let graph = Arc::new(parking_lot::RwLock::new(
            GraphMemory::new(graph_dir.path(), None).unwrap(),
        ));
        let (weak, strong, recovering) = {
            let g = graph.read();
            let [a, b, c, d, e, f] =
                ["a", "b", "c", "d", "e", "f"].map(|n| g.add_entity(entity(n)).unwrap());
            (
                g.add_relationship(edge(a, b, EdgeTier::L1Working, 0.3, LtpStatus::None))
                    .unwrap(),
                g.add_relationship(edge(c, d, EdgeTier::L1Working, 0.9, LtpStatus::None))
                    .unwrap(),
                g.add_relationship(edge(e, f, EdgeTier::L2Episodic, 0.08, LtpStatus::Full))
                    .unwrap(),
            )
        };
        sys.set_graph_memory(graph.clone());

        // veld's decay is exponential, so only the per-step recovery drift reveals the step count.
        let mut reference = graph.read().get_relationship(&recovering).unwrap().unwrap();
        let (days, cadence) = (11.0, 6);
        let steps = (days * 24.0 / cadence as f64).ceil() as i64;
        let t0 = reference.last_activated;
        for i in 1..=steps {
            reference.decay_at(t0 + Duration::hours(cadence * i));
        }
        let mut one_jump = graph.read().get_relationship(&recovering).unwrap().unwrap();
        one_jump.decay_at(t0 + Duration::hours(cadence * steps));
        assert!(
            (reference.strength - one_jump.strength).abs() > 0.01,
            "fixture cannot tell {steps} steps from one: {} vs {}",
            reference.strength,
            one_jump.strength
        );

        let before = Utc::now();
        let pruned = sys.simulate_edge_aging(days, cadence).unwrap();
        let after = Utc::now();
        assert_eq!(pruned, 1);
        let g = graph.read();
        assert!(
            g.get_relationship(&weak).unwrap().is_none(),
            "weak L1 edge pruned"
        );
        let strong = g
            .get_relationship(&strong)
            .unwrap()
            .expect("strong L1 edge survives");
        assert!(
            strong.strength < 0.3,
            "strong edge decayed: {}",
            strong.strength
        );

        let aged = g
            .get_relationship(&recovering)
            .unwrap()
            .expect("potentiated edge is never pruned");
        assert!(
            (aged.strength - reference.strength).abs() < 1e-3,
            "simulated {} vs {steps}-step reference {} (one jump gives {})",
            aged.strength,
            reference.strength,
            one_jump.strength
        );
        let span = Duration::hours(cadence * steps);
        assert!(
            aged.last_activated >= before + span && aged.last_activated <= after + span,
            "edge aged to {} outside [{}, {}]",
            aged.last_activated,
            before + span,
            after + span
        );
    }
}

#[cfg(test)]
mod vector_index_reopen_tests {
    use super::*;
    use tempfile::TempDir;

    const NEEDLES: [&str; 6] = [
        "quartz lighthouse ledger",
        "saffron glacier compass",
        "obsidian orchard lantern",
        "velvet harbour almanac",
        "copper tundra sextant",
        "indigo canyon metronome",
    ];

    fn open(path: &std::path::Path) -> MemorySystem {
        MemorySystem::new(
            MemoryConfig {
                storage_path: path.to_path_buf(),
                ..Default::default()
            },
            None,
        )
        .expect("memory system")
    }

    /// A memory long enough to be chunked, whose distinguishing phrase sits in its last chunk.
    fn long_memory(needle: &str, n: usize) -> String {
        let filler: String = (0..40)
            .map(|j| format!("Routine note {j} on report {n}: backups ran inside the window. "))
            .collect();
        format!("{filler}The finding that matters is the {needle}.")
    }

    #[cfg(unix)]
    fn file_identity(path: &std::path::Path) -> u64 {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).expect("saved index").ino()
    }

    #[cfg(not(unix))]
    fn file_identity(path: &std::path::Path) -> std::time::SystemTime {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .expect("saved index")
    }

    fn finds(sys: &MemorySystem, query: &str, target: &MemoryId) -> bool {
        let query = Query {
            query_text: Some(query.to_string()),
            ..Default::default()
        };
        sys.retriever
            .search_ids(&query, 5)
            .expect("search")
            .iter()
            .any(|(id, _)| id == target)
    }

    fn remember_corpus(sys: &MemorySystem) -> Vec<(MemoryId, &'static str)> {
        for i in 0..150 {
            let content = format!("Short note {i}: the build passed on runner {i}.");
            sys.remember(
                Experience {
                    content,
                    ..Default::default()
                },
                None,
            )
            .expect("remember short");
        }
        NEEDLES
            .iter()
            .enumerate()
            .map(|(n, needle)| {
                let id = sys
                    .remember(
                        Experience {
                            content: long_memory(needle, n),
                            ..Default::default()
                        },
                        None,
                    )
                    .expect("remember long");
                (id, *needle)
            })
            .collect()
    }

    #[test]
    fn a_long_memory_stays_findable_by_its_last_chunk_across_reopens_and_a_rebuild() {
        let tmp = TempDir::new().expect("temp dir");
        let long = {
            let sys = open(tmp.path());
            let long = remember_corpus(&sys);
            for (id, needle) in &long {
                assert!(finds(&sys, needle, id), "fresh: {needle}");
            }
            sys.flush_storage().expect("flush");
            long
        };

        let marker = tmp
            .path()
            .join("vector_index")
            .join(super::retrieval::MAPPINGS_MARKER_FILE);
        assert!(
            marker.exists(),
            "a save marks the stored mappings authoritative"
        );

        {
            let sys = open(tmp.path());
            for (id, needle) in &long {
                assert!(
                    finds(&sys, needle, id),
                    "reopened from the saved index: {needle}"
                );
            }
            let saved = file_identity(&tmp.path().join("vector_index").join("vamana.idx"));
            sys.flush_storage().expect("flush");
            assert_eq!(
                file_identity(&tmp.path().join("vector_index").join("vamana.idx")),
                saved,
                "an index unchanged since its load is not saved again"
            );
        }

        std::fs::remove_file(&marker).expect("remove marker");
        {
            let sys = open(tmp.path());
            for (id, needle) in &long {
                assert!(
                    finds(&sys, needle, id),
                    "after a rebuild from storage: {needle}"
                );
            }
            sys.flush_storage().expect("flush");
        }

        let sys = open(tmp.path());
        for (id, needle) in &long {
            assert!(
                finds(&sys, needle, id),
                "reopened after the rebuild: {needle}"
            );
        }
    }
}

#[cfg(test)]
mod foreign_vector_tests {
    use super::*;

    /// A dimension the primary index does not hold: the other of the two the store has
    /// used (MiniLM 384, Nomic 768).
    fn foreign_dimension(system: &MemorySystem) -> usize {
        if system.embedder().primary_dimension() == 768 {
            384
        } else {
            768
        }
    }

    /// Stored as a follower stored a pre-migration snapshot, before snapshots were refitted.
    fn stored_with_foreign_vector(system: &MemorySystem, content: &str) -> Memory {
        let memory = Memory::new(
            MemoryId(Uuid::new_v4()),
            Experience {
                content: content.to_string(),
                embeddings: Some(vec![0.05; foreign_dimension(system)]),
                ..Default::default()
            },
            0.5,
            None,
            None,
            None,
            None,
        );
        system
            .long_term_memory
            .update_many(std::slice::from_ref(&memory))
            .expect("store");
        memory
    }

    fn stored_vector_len(system: &MemorySystem, id: &MemoryId) -> usize {
        system
            .long_term_memory
            .get(id)
            .expect("stored")
            .experience
            .embeddings
            .map_or(0, |e| e.len())
    }

    /// The live replica's 18: stored with a 384-d vector against a 768-d index, retried by
    /// the drain every minute and refused every time. The drain re-embeds the stored vector
    /// at this index's dimension, indexes the memory once and clears its row.
    #[test]
    fn the_backlog_drain_refits_a_stored_vector_of_another_dimension() {
        for (backend, system, _tmp) in super::lifecycle_tests::systems() {
            let dim = system.embedder().primary_dimension();
            let memory =
                stored_with_foreign_vector(&system, "the night ferry leaves pier four at eleven");
            system
                .embedding_backlog
                .record(
                    &memory.id,
                    embedding_backlog::EnqueueReason::IndexFailed,
                    Some("Failed to add vector to index"),
                )
                .expect("backlog row");

            let (report, rewritten) = system.drain_embedding_backlog_journaled(10).expect("drain");

            assert_eq!(
                (report.drained, report.failed, report.remaining),
                (1, 0, 0),
                "{backend}: {report:?}"
            );
            assert_eq!(
                rewritten,
                vec![memory.id.clone()],
                "{backend}: the refit is journaled"
            );
            assert_eq!(
                stored_vector_len(&system, &memory.id),
                dim,
                "{backend}: stored vector"
            );
            assert_eq!(
                system.retriever.vector_ids_of(&memory.id).len(),
                1,
                "{backend}: indexed once"
            );
            assert!(system
                .embedding_backlog
                .get(&memory.id)
                .expect("read backlog")
                .is_none());
        }
    }

    /// The startup repair and every reindex pass a stored record to the index as it is: a
    /// vector of another dimension is not a lost vector but a backlog row for one in the
    /// index's space, which the drain fills.
    #[test]
    fn indexing_a_record_whose_vector_is_another_dimension_queues_it_for_one() {
        for (backend, system, _tmp) in super::lifecycle_tests::systems() {
            let memory =
                stored_with_foreign_vector(&system, "the tide tables are posted at the ramp");
            let refused = system
                .retriever
                .index_memory(&memory)
                .expect_err("a vector in another space is refused");
            assert!(
                retrieval::is_space_mismatch(&refused),
                "{backend}: {refused:#}"
            );
            assert_eq!(
                system.retriever.vector_index_failure_count(),
                0,
                "{backend}"
            );
            let row = system
                .embedding_backlog
                .get(&memory.id)
                .expect("read backlog")
                .unwrap_or_else(|| panic!("{backend}: no backlog row"));
            assert_eq!(
                row.target_space.as_ref(),
                Some(&system.retriever.index_space()),
                "{backend}"
            );

            let (report, _) = system.drain_embedding_backlog_journaled(10).expect("drain");
            assert_eq!(
                (report.drained, report.failed),
                (1, 0),
                "{backend}: {report:?}"
            );
            assert_eq!(
                system.retriever.vector_ids_of(&memory.id).len(),
                1,
                "{backend}"
            );
        }
    }

    /// Fitting a snapshot reuses the stored vector of the same content instead of embedding
    /// it again, and leaves a vector that already fits alone.
    #[test]
    fn a_refit_snapshot_reuses_the_stored_vector_of_the_same_content() {
        for (backend, system, _tmp) in super::lifecycle_tests::systems() {
            let dim = system.embedder().primary_dimension();
            let mut stored =
                stored_with_foreign_vector(&system, "the harbour master signs off at six");
            stored.experience.embeddings = Some(vec![0.25; dim]);
            let mut snapshot = stored.clone();
            snapshot.experience.embeddings = Some(vec![0.05; foreign_dimension(&system)]);

            let fitted = system.fit_snapshot_vector(&snapshot, Some(&stored));
            assert_eq!(
                fitted.experience.embeddings, stored.experience.embeddings,
                "{backend}"
            );

            let fits = system.fit_snapshot_vector(&stored, None);
            assert_eq!(
                fits.experience.embeddings, stored.experience.embeddings,
                "{backend}"
            );
        }
    }

    /// An embedder switch on a corpus whose vectors name their space: the drain embeds the
    /// memory in the index's space and keeps the vector it replaces in its own.
    #[test]
    fn a_replaced_vector_that_names_its_space_is_kept() {
        for (backend, system, _tmp) in super::lifecycle_tests::systems() {
            let old_space = SpaceId::new("retired-model", foreign_dimension(&system));
            let old_vector = vec![0.05; old_space.dimension()];
            let mut memory =
                stored_with_foreign_vector(&system, "the slipway closes for repairs in May");
            memory
                .experience
                .set_primary_vector(old_vector.clone(), old_space.clone());
            system
                .long_term_memory
                .update_many(std::slice::from_ref(&memory))
                .expect("store");
            system
                .embedding_backlog
                .record(
                    &memory.id,
                    embedding_backlog::EnqueueReason::IndexFailed,
                    None,
                )
                .expect("backlog row");

            let (report, _) = system.drain_embedding_backlog_journaled(10).expect("drain");
            assert_eq!(
                (report.drained, report.failed),
                (1, 0),
                "{backend}: {report:?}"
            );

            let stored = system.long_term_memory.get(&memory.id).expect("stored");
            let index_space = system.retriever.index_space();
            assert_eq!(
                stored.experience.embedding_space.as_ref(),
                Some(&index_space),
                "{backend}"
            );
            assert_eq!(
                stored.experience.vector_in(&old_space, None, None),
                Some(&old_vector),
                "{backend}: the replaced vector is kept in its space"
            );
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::config::StorageBackend;
    use tempfile::TempDir;

    /// One memory system per storage engine this build carries.
    pub(super) fn systems() -> Vec<(StorageBackend, MemorySystem, TempDir)> {
        let config_for = |tmp: &TempDir| MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let mut out = Vec::new();
        #[cfg(feature = "rocksdb")]
        {
            let tmp = TempDir::new().expect("temp dir");
            let system = MemorySystem::new(config_for(&tmp), None).expect("rocksdb system");
            out.push((StorageBackend::RocksDb, system, tmp));
        }
        #[cfg(feature = "storage-redb")]
        {
            let tmp = TempDir::new().expect("temp dir");
            let primary = crate::storage::redb::RedbPrimaryMemoryStore::open(tmp.path())
                .expect("redb primary store");
            let bm25 = Arc::new(
                hybrid_search::BM25Index::new(&tmp.path().join(BM25_INDEX_DIR)).expect("bm25"),
            );
            let system = MemorySystem::with_primary_store_and_bm25_index(
                config_for(&tmp),
                Arc::new(primary),
                None,
                bm25,
            )
            .expect("redb system");
            out.push((StorageBackend::Redb, system, tmp));
        }
        assert!(!out.is_empty(), "no storage engine in this build");
        out
    }

    fn memory(exp_type: ExperienceType, content: &str) -> Memory {
        Memory::new(
            MemoryId(Uuid::new_v4()),
            Experience {
                experience_type: exp_type,
                content: content.to_string(),
                entities: vec!["auth".to_string(), "login".to_string()],
                ..Default::default()
            },
            0.5,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn a_stronger_reinference_updates_an_inferred_lineage_edge_but_not_a_confirmed_one() {
        for (backend, system, _tmp) in systems() {
            let user = "lineage-user";
            let error = memory(ExperienceType::Error, "login fails with a token error");
            let mut task = memory(ExperienceType::Task, "fix the login token refresh");
            task.created_at = error.created_at + chrono::Duration::hours(1);

            let weak = LineageEdge::inferred(
                error.id.clone(),
                task.id.clone(),
                CausalRelation::RelatedTo,
                0.05,
            );
            system.lineage_graph().store_edge(user, &weak).unwrap();
            let created = system
                .infer_lineage_for_memory(user, &task, std::slice::from_ref(&error))
                .unwrap();
            assert!(
                created.is_empty(),
                "{backend}: the edge exists, so none is created"
            );
            let edges = system
                .lineage_graph()
                .get_edges_from(user, &error.id)
                .unwrap();
            assert_eq!(edges.len(), 1, "{backend}");
            assert_eq!(edges[0].relation, CausalRelation::Caused, "{backend}");
            assert!(edges[0].confidence > 0.05, "{backend}");

            let other_error = memory(ExperienceType::Error, "login fails again after deploy");
            let mut other_task = memory(ExperienceType::Task, "roll back the login deploy");
            other_task.created_at = other_error.created_at + chrono::Duration::hours(1);
            let mut confirmed = LineageEdge::inferred(
                other_error.id.clone(),
                other_task.id.clone(),
                CausalRelation::RelatedTo,
                0.05,
            );
            confirmed.source = LineageSource::Confirmed;
            system.lineage_graph().store_edge(user, &confirmed).unwrap();
            system
                .infer_lineage_for_memory(user, &other_task, std::slice::from_ref(&other_error))
                .unwrap();
            let edges = system
                .lineage_graph()
                .get_edges_from(user, &other_error.id)
                .unwrap();
            assert_eq!(edges.len(), 1, "{backend}");
            assert_eq!(edges[0].relation, CausalRelation::RelatedTo, "{backend}");
            assert_eq!(edges[0].confidence, 0.05, "{backend}");
        }
    }

    #[test]
    fn a_content_duplicate_merges_its_enrichment_and_keeps_the_identity() {
        for (backend, system, _tmp) in systems() {
            let content =
                "The mooring line parted during the night watch and the tender drifted free.";
            let first = system
                .remember_detailed(
                    Experience {
                        content: content.to_string(),
                        entities: vec!["mooring".to_string()],
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            assert!(!first.deduped, "{backend}");
            let before = system.long_term_memory.get(&first.id).unwrap();

            let enriched = Experience {
                content: content.to_string(),
                entities: vec!["mooring".to_string(), "kestrel".to_string()],
                geo_location: Some([39.29, -76.61, 0.0]),
                ..Default::default()
            };
            let second = system.remember_detailed(enriched.clone(), None).unwrap();
            assert!(second.deduped, "{backend}");
            assert_eq!(second.id, first.id, "{backend}: a merge never mints an id");
            assert_eq!(second.delta.entities_added, vec!["kestrel".to_string()]);
            assert!(second.needs_graph_rebuild(), "{backend}");

            let after = system.long_term_memory.get(&first.id).unwrap();
            assert_eq!(after.created_at, before.created_at, "{backend}");
            assert!(
                after.experience.entities.contains(&"kestrel".to_string()),
                "{backend}: the merge reaches storage"
            );
            assert_eq!(after.experience.geo_location, Some([39.29, -76.61, 0.0]));

            let retry = system.remember_detailed(enriched, None).unwrap();
            assert!(retry.deduped && retry.delta.is_empty(), "{backend}");
            assert!(retry.merged_experience.is_none(), "{backend}");
            assert!(!retry.needs_graph_rebuild(), "{backend}");
        }
    }

    fn flag(system: &MemorySystem) -> bool {
        system
            .fact_extraction_needed
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn a_heavy_cycle_keeps_the_extraction_flag_while_memories_are_aging_in() {
        for (backend, system, _tmp) in systems() {
            system
                .remember(
                    Experience {
                        content:
                            "The build pipeline promotes artifacts to staging on green CI runs."
                                .to_string(),
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            assert!(flag(&system), "{backend}");
            system.run_maintenance(1.0, "flag-user", true).unwrap();
            assert!(
                flag(&system),
                "{backend}: a young corpus is unfinished work for a later cycle"
            );
        }
    }

    #[test]
    fn a_heavy_cycle_clears_the_flag_when_the_whole_corpus_was_eligible() {
        for (backend, system, _tmp) in systems() {
            system
                .remember(
                    Experience {
                        content:
                            "The scheduler drains one worker at a time during rolling restarts."
                                .to_string(),
                        ..Default::default()
                    },
                    Some(chrono::Utc::now() - chrono::Duration::days(10)),
                )
                .unwrap();
            system.run_maintenance(1.0, "flag-user", true).unwrap();
            assert!(!flag(&system), "{backend}: nothing is left to extract");
        }
    }

    fn aged_fact(id: &str, days_unreinforced: i64) -> SemanticFact {
        let now = chrono::Utc::now();
        SemanticFact {
            id: id.to_string(),
            fact: format!("fact {id} about the release train"),
            confidence: 0.8,
            support_count: 10,
            source_memories: vec![MemoryId(Uuid::new_v4())],
            related_entities: vec!["release".to_string()],
            created_at: now - chrono::Duration::days(days_unreinforced + 100),
            last_reinforced: now - chrono::Duration::days(days_unreinforced),
            fact_type: FactType::Pattern,
            valid_from: None,
            valid_until: None,
            superseded_by: None,
            supersedes: Vec::new(),
            purged_at: None,
            purge_reason: None,
        }
    }

    #[test]
    fn a_retired_fact_decays_on_the_base_half_life() {
        for (backend, system, _tmp) in systems() {
            let user = "decay-user";
            let active = aged_fact("active", 300);
            let mut retired = aged_fact("retired", 300);
            retired.supersede(
                Some("active"),
                chrono::Utc::now() - chrono::Duration::days(1),
            );
            system.fact_store.store(user, &active).unwrap();
            system.fact_store.store(user, &retired).unwrap();

            system.decay_facts_for_all_users().unwrap();

            let active = system.fact_store.get(user, "active").unwrap().unwrap();
            let retired = system.fact_store.get(user, "retired").unwrap().unwrap();
            assert!(active.confidence < 0.8, "{backend}: the active fact decays");
            assert!(
                retired.confidence < active.confidence,
                "{backend}: support no longer extends a retired fact's half-life ({} vs {})",
                retired.confidence,
                active.confidence
            );
        }
    }

    #[test]
    fn working_to_session_promotion_is_persisted() {
        for (backend, system, _tmp) in systems() {
            let in_working = |content: &str, age: chrono::Duration| {
                let memory = Memory::new(
                    MemoryId(Uuid::new_v4()),
                    Experience {
                        content: content.to_string(),
                        ..Default::default()
                    },
                    0.9,
                    None,
                    None,
                    None,
                    Some(chrono::Utc::now() - age),
                );
                system.long_term_memory.store(&memory).unwrap();
                system
                    .working_memory
                    .write()
                    .add_shared(Arc::new(memory.clone()))
                    .unwrap();
                memory.id
            };
            let eligible = in_working(
                "The release train leaves every second Tuesday at noon.",
                chrono::Duration::hours(2),
            );
            let young = in_working(
                "The canary build is still running on the staging pool.",
                chrono::Duration::seconds(5),
            );

            system.promote_working_to_session().unwrap();

            let stored = system.long_term_memory.get(&eligible).unwrap();
            assert_eq!(
                stored.tier,
                MemoryTier::Session,
                "{backend}: storage follows"
            );
            let control = system.long_term_memory.get(&young).unwrap();
            assert_eq!(
                control.tier,
                MemoryTier::Working,
                "{backend}: a memory under the age threshold is not promoted"
            );
        }
    }

    fn remember_text(system: &MemorySystem, content: &str) -> MemoryId {
        system
            .remember(
                Experience {
                    content: content.to_string(),
                    ..Default::default()
                },
                None,
            )
            .unwrap()
    }

    /// (records not forgotten, importance sum) as the store itself reports them.
    fn stored_truth(system: &MemorySystem) -> (usize, f32) {
        let s = system.long_term_memory.get_stats().unwrap();
        (s.total_count, s.average_importance)
    }

    /// A deferred writer (embedding write-back, the write gate, interference) writes back a
    /// copy it read before a slow step. A forget in between must not be undone by it.
    #[test]
    fn a_deferred_rewrite_does_not_store_a_forgotten_memory_again() {
        for (backend, system, _tmp) in systems() {
            let id = remember_text(&system, "The breakwater lights are tested each dusk.");
            let changed = system
                .rewrite_stored_with(&id, |m| m.set_importance(0.8))
                .unwrap()
                .expect("a stored memory is rewritten");
            assert_eq!(
                system.get_memory(&id).unwrap().importance(),
                changed.importance(),
                "{backend}"
            );
            let copy = system.get_memory(&id).unwrap();
            system.forget(ForgetCriteria::ById(id.clone())).unwrap();
            assert!(system.rewrite_stored(&copy).is_err(), "{backend}");
            let applied = system
                .rewrite_stored_with(&id, |m| m.set_importance(0.9))
                .unwrap();
            assert!(applied.is_none(), "{backend}");
            assert!(
                system.get_memory(&id).is_err(),
                "{backend}: the forgotten memory was stored again"
            );
        }
    }

    /// A forget removes records under the write gate, so a writer inside it, which re-reads a
    /// record before writing it back, never sees it vanish between the read and the write.
    #[test]
    fn a_forget_waits_for_the_writer_inside_the_gate() {
        for (backend, system, _tmp) in systems() {
            let id = remember_text(&system, "The slipway winch is greased in autumn.");
            std::thread::scope(|scope| {
                let gate = system.write_lock.enter().unwrap();
                let forget = scope.spawn(|| system.forget(ForgetCriteria::ById(id.clone())));
                std::thread::sleep(std::time::Duration::from_millis(200));
                assert!(
                    system.get_memory(&id).is_ok(),
                    "{backend}: the forget ran while a writer held the gate"
                );
                drop(gate);
                assert_eq!(forget.join().unwrap().unwrap(), 1, "{backend}");
            });
            assert!(system.get_memory(&id).is_err(), "{backend}");
        }
    }

    #[test]
    fn cached_stats_track_remember_and_forget_without_a_scan() {
        for (backend, system, _tmp) in systems() {
            let first = remember_text(&system, "The ferry timetable changes in the first week.");
            let second = remember_text(&system, "Quarterly invoices are reconciled on Fridays.");
            remember_text(
                &system,
                "The greenhouse vents open above twenty-six degrees.",
            );

            let (count, average) = stored_truth(&system);
            assert_eq!(count, 3, "{backend}");
            assert_eq!(system.stored_count(), count, "{backend}");
            assert!(
                (system.stats().average_importance - average).abs() < 1e-4,
                "{backend}: cached {} vs stored {average}",
                system.stats().average_importance
            );

            system.forget(ForgetCriteria::ById(first)).unwrap();
            let (count, average) = stored_truth(&system);
            assert_eq!(count, 2, "{backend}");
            assert_eq!(system.stored_count(), 2, "{backend}");
            assert!(
                (system.stats().average_importance - average).abs() < 1e-4,
                "{backend}"
            );

            system.forget(ForgetCriteria::ById(second)).unwrap();
            assert_eq!(system.stored_count(), 1, "{backend}");
            let (stored, _, _) = system.index_coverage_cached();
            assert_eq!(stored, 1, "{backend}");
        }
    }

    #[test]
    fn a_full_read_re_bases_drifted_totals() {
        for (backend, system, _tmp) in systems() {
            remember_text(&system, "The lighthouse keeper logs the fog signal hours.");
            {
                let mut totals = system.stored_totals.lock();
                totals.count = 40;
                totals.importance_sum = 0.0;
            }
            system.get_storage_stats().unwrap();
            let (count, average) = stored_truth(&system);
            assert_eq!(system.stored_count(), count, "{backend}");
            assert!(
                (system.stats().average_importance - average).abs() < 1e-4,
                "{backend}"
            );
        }
    }

    #[test]
    fn writes_during_a_reconciliation_are_carried_over() {
        for (backend, system, _tmp) in systems() {
            system.reconcile_stored_totals(|| {
                system.note_stored(0.5);
                Some((10, 5.0))
            });
            assert_eq!(system.stored_count(), 11, "{backend}");
            assert!(
                (system.stats().average_importance - 5.5 / 11.0).abs() < 1e-6,
                "{backend}"
            );
        }
    }

    fn stored_with_id(system: &MemorySystem, id: Uuid, content: &str) -> Memory {
        let memory = Memory::new(
            MemoryId(id),
            Experience {
                content: content.to_string(),
                ..Default::default()
            },
            0.5,
            None,
            None,
            None,
            None,
        );
        system.long_term_memory.store(&memory).unwrap();
        memory
    }

    #[test]
    fn an_id_prefix_resolves_through_a_key_range() {
        for (backend, system, _tmp) in systems() {
            let target = Uuid::parse_str("3f2a9c41-0000-4000-8000-000000000001").unwrap();
            stored_with_id(
                &system,
                target,
                "The orchard is netted before the starlings come.",
            );
            let sibling = Uuid::parse_str("3f2a9c40-0000-4000-8000-000000000002").unwrap();
            stored_with_id(
                &system,
                sibling,
                "The cellar pump is checked after heavy rain.",
            );

            let full = target.to_string();
            for prefix in [
                "3f2a9c41",
                "3F2A9C41",
                "3f2a9c41-0",
                "3f2a9c410",
                full.as_str(),
            ] {
                let found = system.find_memory_by_prefix(prefix).unwrap();
                assert_eq!(
                    found.map(|m| m.id.clone()),
                    Some(MemoryId(target)),
                    "{backend}: {prefix}"
                );
            }
            assert!(
                system.find_memory_by_prefix("3f2a9c42").unwrap().is_none(),
                "{backend}"
            );
            assert!(
                system.find_memory_by_prefix("3f2a9c4z").unwrap().is_none(),
                "{backend}"
            );

            let err = system
                .find_memory_by_prefix("3f2a9c4")
                .expect_err("two memories share the prefix");
            assert!(
                err.to_string().starts_with("Ambiguous") && err.to_string().contains("matches 2"),
                "{backend}: {err}"
            );
        }
    }

    #[test]
    fn an_id_lookup_skips_forgotten_records() {
        for (backend, system, _tmp) in systems() {
            let id = Uuid::parse_str("7c000000-0000-4000-8000-000000000001").unwrap();
            let mut memory = stored_with_id(&system, id, "The old bridge closed for repairs.");
            memory
                .experience
                .metadata
                .insert("forgotten".to_string(), "true".to_string());
            system.long_term_memory.update(&memory).unwrap();
            assert!(memory.is_forgotten(), "{backend}: fixture");

            assert!(
                system
                    .find_memory_by_prefix(&id.to_string())
                    .unwrap()
                    .is_none(),
                "{backend}"
            );
            assert!(
                system.find_memory_by_prefix("7c000000").unwrap().is_none(),
                "{backend}"
            );
        }
    }

    #[test]
    fn uuid_key_prefixes_pin_the_byte_range() {
        assert_eq!(uuid_key_prefixes("ab12"), Some(vec![vec![0xab, 0x12]]));
        let odd = uuid_key_prefixes("ab1").unwrap();
        assert_eq!(odd.len(), 16);
        assert_eq!(odd[0], vec![0xab, 0x10]);
        assert_eq!(odd[15], vec![0xab, 0x1f]);
        assert_eq!(uuid_key_prefixes("AB-12"), Some(vec![vec![0xab, 0x12]]));
        assert_eq!(uuid_key_prefixes("ab1g"), None);
        assert_eq!(uuid_key_prefixes(&"a".repeat(33)), None);
    }

    #[test]
    fn compression_runs_in_heavy_maintenance_not_on_remember() {
        for (backend, system, _tmp) in systems() {
            let mut old = Memory::new(
                MemoryId(Uuid::new_v4()),
                Experience {
                    content: "The tide tables for the estuary were reprinted last spring."
                        .to_string(),
                    ..Default::default()
                },
                0.5,
                None,
                None,
                None,
                Some(chrono::Utc::now() - chrono::Duration::days(60)),
            );
            old.tier = MemoryTier::LongTerm;
            system.long_term_memory.store(&old).unwrap();

            remember_text(&system, "The harbour master posts the berth list at dawn.");
            assert!(
                !system.long_term_memory.get(&old.id).unwrap().compressed,
                "{backend}: remember leaves compression to maintenance"
            );

            system.run_maintenance(1.0, "compress-user", false).unwrap();
            assert!(
                !system.long_term_memory.get(&old.id).unwrap().compressed,
                "{backend}: a light cycle does not compress"
            );

            system.run_maintenance(1.0, "compress-user", true).unwrap();
            assert!(
                system.long_term_memory.get(&old.id).unwrap().compressed,
                "{backend}: the heavy cycle compresses an aged record"
            );
        }
    }

    /// The embed queue gives an upsert-created memory its vectors, so the request makes no
    /// embedder call: a slow embedder shared with the queue's drain stalled every create.
    #[test]
    fn an_upsert_create_leaves_entity_names_unembedded_for_the_queue() {
        for (backend, mut system, _tmp) in systems() {
            let graph_dir = TempDir::new().expect("graph dir");
            let graph = Arc::new(parking_lot::RwLock::new(
                crate::graph_memory::GraphMemory::new(graph_dir.path(), None).unwrap(),
            ));
            system.set_graph_memory(graph.clone());

            let (_, updated) = system
                .upsert(
                    "linear:VELD-2".to_string(),
                    Experience {
                        content: "Kestrel owns the deploy window.".to_string(),
                        entities: vec!["Kestrel".to_string()],
                        ..Default::default()
                    },
                    ChangeType::ContentUpdated,
                    None,
                    None,
                )
                .unwrap();
            assert!(!updated, "{backend}");

            let entity = graph
                .read()
                .find_entity_by_name("Kestrel")
                .unwrap()
                .unwrap_or_else(|| panic!("{backend}: the create adds its entity to the graph"));
            assert!(
                entity.name_embedding.is_none(),
                "{backend}: the create embedded an entity name on the request"
            );
        }
    }

    #[test]
    fn an_upsert_update_stores_the_embedding_of_the_new_content() {
        for (backend, system, _tmp) in systems() {
            let experience = |content: &str| Experience {
                content: content.to_string(),
                ..Default::default()
            };
            let (id, updated) = system
                .upsert(
                    "linear:VELD-1".to_string(),
                    experience("The deploy window opens at nine."),
                    ChangeType::ContentUpdated,
                    None,
                    None,
                )
                .unwrap();
            assert!(!updated, "{backend}");
            assert_eq!(system.stored_count(), 1, "{backend}");

            let new_content = "The deploy window moved to eleven.";
            let (same_id, updated) = system
                .upsert(
                    "linear:VELD-1".to_string(),
                    experience(new_content),
                    ChangeType::ContentUpdated,
                    None,
                    None,
                )
                .unwrap();
            assert!(updated, "{backend}");
            assert_eq!(same_id, id, "{backend}");
            assert_eq!(
                system.stored_count(),
                1,
                "{backend}: an update adds nothing"
            );
            assert_eq!(
                system
                    .long_term_memory
                    .get(&id)
                    .unwrap()
                    .experience
                    .embeddings,
                None,
                "{backend}: the old content's vector goes with it"
            );

            system.drain_embed_queue(64);
            let stored = system.long_term_memory.get(&id).unwrap();
            assert_eq!(stored.experience.content, new_content, "{backend}");
            let searchable =
                crate::memory::retrieval::RetrievalEngine::extract_searchable_text(&stored);
            assert_eq!(
                stored.experience.embeddings,
                Some(system.compute_embedding(&searchable).unwrap()),
                "{backend}"
            );
        }
    }

    #[test]
    fn an_unchanged_upsert_or_replicated_snapshot_keeps_its_vectors() {
        for (backend, system, _tmp) in systems() {
            let experience = |content: &str| Experience {
                content: content.to_string(),
                ..Default::default()
            };
            let ferry = "The ferry leaves the north quay at six.";
            let (id, _) = system
                .upsert(
                    "linear:VELD-2".to_string(),
                    experience(ferry),
                    ChangeType::ContentUpdated,
                    None,
                    None,
                )
                .unwrap();
            system.drain_embed_queue(64);
            let vectors = system.retriever.vector_ids_of(&id);
            assert!(!vectors.is_empty(), "{backend}: the create indexed nothing");

            system
                .upsert(
                    "linear:VELD-2".to_string(),
                    experience(ferry),
                    ChangeType::StatusChanged,
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(
                system.retriever.vector_ids_of(&id),
                vectors,
                "{backend}: an upsert of the stored content reindexed"
            );

            let mut retagged = system.long_term_memory.get(&id).unwrap();
            retagged.experience.tags = vec!["ferries".to_string()];
            system.upsert_memories(&[retagged]).unwrap();
            assert_eq!(
                system.retriever.vector_ids_of(&id),
                vectors,
                "{backend}: a snapshot with the stored content reindexed"
            );

            let mut moved = system.long_term_memory.get(&id).unwrap();
            moved.experience.content = "The ferry leaves the south quay at seven.".to_string();
            moved.experience.embeddings =
                Some(system.compute_embedding(&moved.experience.content).unwrap());
            system.upsert_memories(&[moved]).unwrap();
            assert_ne!(
                system.retriever.vector_ids_of(&id),
                vectors,
                "{backend}: new content kept the old vectors"
            );
        }
    }

    /// A long-term memory already soft-forgotten, as a forget pass leaves it.
    fn store_soft_forgotten(system: &MemorySystem, content: &str, tag: &str) -> MemoryId {
        let mut forgotten = memory(ExperienceType::Observation, content);
        forgotten.experience.tags = vec![tag.to_string()];
        forgotten
            .experience
            .metadata
            .insert("forgotten".to_string(), "true".to_string());
        system.long_term_memory.store(&forgotten).unwrap();
        forgotten.id
    }

    fn observation(content: &str) -> Experience {
        Experience {
            experience_type: ExperienceType::Observation,
            content: content.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn the_write_gate_absorbs_a_copy_that_differs_only_in_whitespace_on_every_engine() {
        for (backend, system, _tmp) in systems() {
            let original = system
                .remember(
                    observation("the nightly batch stalled on a stale lock file"),
                    None,
                )
                .unwrap();
            let copy = system
                .remember_deferred(
                    observation("the nightly batch  stalled\non a stale lock file"),
                    None,
                    None,
                )
                .unwrap();
            assert_ne!(
                copy, original,
                "{backend}: raw bytes differ, so remember keeps both"
            );

            let outcome = system.embed_and_index_journaled(&copy).unwrap();

            let absorbed = system.get_memory(&copy).unwrap();
            assert!(absorbed.is_forgotten(), "{backend}");
            assert_eq!(
                absorbed.experience.metadata.get("absorbed_by"),
                Some(&original.0.to_string()),
                "{backend}"
            );
            assert!(
                outcome.rewritten.contains(&copy) && outcome.rewritten.contains(&original),
                "{backend}: both records owe the journal an update"
            );
        }
    }

    #[test]
    fn the_write_gate_keeps_a_near_exact_copy_tagged_as_a_duplicate_on_every_engine() {
        for (backend, system, _tmp) in systems() {
            let original = system
                .remember(
                    observation("The nightly batch stalled on a stale lock file."),
                    None,
                )
                .unwrap();
            let copy = system
                .remember_deferred(
                    observation("the nightly batch stalled, on a stale lock file"),
                    None,
                    None,
                )
                .unwrap();

            let outcome = system.embed_and_index_journaled(&copy).unwrap();

            let kept = system.get_memory(&copy).unwrap();
            assert!(!kept.is_forgotten(), "{backend}: a near-exact copy is kept");
            assert!(
                kept.experience
                    .tags
                    .contains(&duplicates::DUPLICATE_TAG.to_string()),
                "{backend}"
            );
            assert_eq!(
                kept.experience.metadata.get(duplicates::DUPLICATE_OF_KEY),
                Some(&original.0.to_string()),
                "{backend}"
            );
            assert_eq!(
                kept.experience
                    .metadata
                    .get(duplicates::DUPLICATE_KIND_KEY)
                    .map(String::as_str),
                Some("near-exact"),
                "{backend}"
            );
            assert!(
                outcome.rewritten.contains(&copy) && outcome.rewritten.contains(&original),
                "{backend}: both records owe the journal an update"
            );
            assert!(
                system
                    .working_memory
                    .read()
                    .get(&copy)
                    .is_none_or(|resident| resident
                        .experience
                        .metadata
                        .contains_key(duplicates::DUPLICATE_OF_KEY)),
                "{backend}: a resident copy carries the tag recall de-ranks on"
            );
        }
    }

    #[test]
    fn the_write_gate_leaves_a_reply_whose_words_all_appear_in_a_longer_memory_on_every_engine() {
        for (backend, system, _tmp) in systems() {
            system
                .remember(
                    observation(
                        "Thanks, I will check the stale lock file on the nightly batch tonight",
                    ),
                    None,
                )
                .unwrap();
            let reply = system
                .remember_deferred(observation("Thanks, I will check"), None, None)
                .unwrap();

            system.embed_and_index_journaled(&reply).unwrap();

            let kept = system.get_memory(&reply).unwrap();
            assert!(!kept.is_forgotten(), "{backend}");
            assert!(
                !kept
                    .experience
                    .metadata
                    .contains_key(duplicates::DUPLICATE_OF_KEY),
                "{backend}"
            );
            assert!(
                !kept
                    .experience
                    .tags
                    .contains(&duplicates::DUPLICATE_TAG.to_string()),
                "{backend}"
            );
        }
    }

    #[test]
    fn an_absorbed_memory_stays_readable_by_id_and_leaves_listing_on_every_engine() {
        for (backend, system, _tmp) in systems() {
            let mut survivor = memory(
                ExperienceType::Observation,
                "the nightly batch stalled on a stale lock file",
            );
            survivor.experience.tags = vec!["batch".to_string()];
            system.long_term_memory.store(&survivor).unwrap();
            let mut redundant = memory(
                ExperienceType::Observation,
                "the nightly batch  stalled on a stale lock file",
            );
            redundant.experience.tags = vec!["batch".to_string(), "incident".to_string()];
            system.long_term_memory.store(&redundant).unwrap();
            system
                .working_memory
                .write()
                .add_shared(Arc::new(redundant.clone()))
                .unwrap();

            let stored_survivor = system.long_term_memory.get(&survivor.id).unwrap();
            system.absorb_redundant_memory(
                &redundant,
                stored_survivor,
                0.5,
                0.97,
                Bm25Sync::Direct,
            );

            let absorbed = system
                .get_memory(&redundant.id)
                .unwrap_or_else(|e| panic!("{backend}: the acknowledged id must resolve: {e}"));
            assert!(absorbed.is_forgotten(), "{backend}");
            assert_eq!(
                absorbed.experience.metadata.get("absorbed_by"),
                Some(&survivor.id.0.to_string()),
                "{backend}"
            );
            let kept = system.get_memory(&survivor.id).unwrap();
            assert!(
                kept.importance() > 0.5,
                "{backend}: the survivor gains importance"
            );
            assert_eq!(
                kept.experience.tags,
                vec!["batch".to_string(), "incident".to_string()],
                "{backend}: the survivor gains the tag it lacked"
            );
            let listed: Vec<MemoryId> = system
                .long_term_memory
                .get_all()
                .unwrap()
                .into_iter()
                .map(|m| m.id)
                .collect();
            assert_eq!(listed, vec![survivor.id.clone()], "{backend}");
            assert!(
                system.working_memory.read().get(&redundant.id).is_none(),
                "{backend}: the working cache no longer serves it"
            );
        }
    }

    #[test]
    fn forget_all_erases_soft_forgotten_memories_and_facts_on_every_engine() {
        for (backend, system, _tmp) in systems() {
            let user = "erasure-user";
            let live = memory(ExperienceType::Observation, "the harbour crane log");
            system.long_term_memory.store(&live).unwrap();
            let forgotten = store_soft_forgotten(&system, "the dredging permit", "permits");
            system
                .fact_store
                .store(user, &aged_fact("erased", 1))
                .unwrap();
            assert!(
                system
                    .long_term_memory
                    .get(&forgotten)
                    .unwrap()
                    .is_forgotten(),
                "{backend}: the fixture is soft-forgotten"
            );

            system.forget(ForgetCriteria::All).unwrap();

            assert!(
                system.long_term_memory.get_all_ids().unwrap().is_empty(),
                "{backend}: a record survived a full erasure"
            );
            assert!(
                system.fact_store.get(user, "erased").unwrap().is_none(),
                "{backend}: a semantic fact survived a full erasure"
            );
            assert!(
                system
                    .long_term_memory
                    .default_key_value_store()
                    .scan_prefix(b"facts:", None)
                    .unwrap()
                    .is_empty(),
                "{backend}: fact rows remain in the default keyspace"
            );
        }
    }

    #[test]
    fn forget_by_pattern_and_by_tags_reach_soft_forgotten_memories_on_every_engine() {
        for (backend, system, _tmp) in systems() {
            let by_pattern =
                store_soft_forgotten(&system, "the quarantined ballast report", "ballast");
            let by_tag = store_soft_forgotten(&system, "the mooring inspection", "moorings");
            let kept = store_soft_forgotten(&system, "the tide table", "tides");

            system
                .forget(ForgetCriteria::Pattern("quarantined ballast".to_string()))
                .unwrap();
            system
                .forget(ForgetCriteria::ByTags(vec!["moorings".to_string()]))
                .unwrap();

            for (removed, criterion) in [(&by_pattern, "pattern"), (&by_tag, "tags")] {
                assert!(
                    system
                        .long_term_memory
                        .get_memory(removed)
                        .unwrap()
                        .is_none(),
                    "{backend}: a soft-forgotten memory survived forget by {criterion}"
                );
            }
            assert!(
                system.long_term_memory.get_memory(&kept).unwrap().is_some(),
                "{backend}: a memory neither criterion names was erased"
            );
        }
    }

    /// Remember `content` and give it a session-tier copy too, as a prefetch tick warms one:
    /// the memory then sits in the working tier, the session tier and the store at once.
    fn remember_in_every_tier(
        system: &MemorySystem,
        experience_type: ExperienceType,
        content: &str,
        tags: &[&str],
    ) -> MemoryId {
        let id = system
            .remember(
                Experience {
                    experience_type,
                    content: content.to_string(),
                    tags: tags.iter().map(|t| t.to_string()).collect(),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let shared = system.working_memory.read().get(&id).expect("working copy");
        let mut session = system.session_memory.write();
        if !session.contains(&id) {
            session.add_shared(shared).unwrap();
        }
        id
    }

    /// A bulk forget reports memories, not copies. Which memories have tier copies depends
    /// on what a prefetch tick warmed, so counting copies made one corpus report a different
    /// count from one run to the next (recall_engine_parity's forget:tags and forget:pattern).
    #[test]
    fn a_bulk_forget_counts_a_memory_once_however_many_tiers_hold_it() {
        for (backend, system, _tmp) in systems() {
            remember_in_every_tier(
                &system,
                ExperienceType::Observation,
                "The arcade league meets on Thursdays.",
                &["gaming"],
            );
            remember_in_every_tier(
                &system,
                ExperienceType::Observation,
                "The turtle census starts at dawn.",
                &[],
            );
            remember_in_every_tier(
                &system,
                ExperienceType::Discovery,
                "The cache key omits the tenant.",
                &[],
            );
            remember_in_every_tier(
                &system,
                ExperienceType::Observation,
                "The harbour closes at noon.",
                &[],
            );

            for (criterion, label) in [
                (ForgetCriteria::ByTags(vec!["gaming".to_string()]), "tags"),
                (
                    ForgetCriteria::Pattern("turtle census".to_string()),
                    "pattern",
                ),
                (ForgetCriteria::ByType(ExperienceType::Discovery), "type"),
                (ForgetCriteria::All, "all"),
            ] {
                let before = system.stats().total_memories;
                assert_eq!(
                    system.forget(criterion).unwrap(),
                    1,
                    "{backend}: forget by {label} counted tier copies"
                );
                if label != "all" {
                    assert_eq!(
                        system.stats().total_memories,
                        before - 1,
                        "{backend}: forget by {label} moved total_memories by copies"
                    );
                }
            }
        }
    }

    /// Shutdown closes the gate before the flush. A create or upsert that reaches it
    /// afterwards writes nothing and carries `WritesClosed`, which HTTP answers as a 503.
    #[test]
    fn a_tenant_closed_to_writes_refuses_remember_and_upsert_and_writes_nothing() {
        for (backend, system, _tmp) in systems() {
            remember_text(&system, "Written before the shutdown closed the tenant.");
            system.close_writes();
            assert!(system.writes_closed(), "{backend}");

            let refused = system
                .remember(
                    Experience {
                        content: "Arrived after the close.".to_string(),
                        ..Default::default()
                    },
                    None,
                )
                .expect_err("a closed tenant refuses remember");
            assert!(
                write_gate::chain_is_writes_closed(&refused),
                "{backend}: {refused:#}"
            );

            let refused = system
                .upsert(
                    "claude-memory/veld/after-close".to_string(),
                    Experience {
                        content: "Upserted after the close.".to_string(),
                        ..Default::default()
                    },
                    ChangeType::Created,
                    None,
                    None,
                )
                .expect_err("a closed tenant refuses upsert");
            assert!(
                write_gate::chain_is_writes_closed(&refused),
                "{backend}: {refused:#}"
            );

            assert!(system
                .find_by_external_id("claude-memory/veld/after-close")
                .unwrap()
                .is_none());
            assert_eq!(stored_truth(&system).0, 1, "{backend}");
        }
    }
}

#[cfg(test)]
mod space_registry_tests {
    use super::*;
    use crate::embeddings::space::{SpaceId, SpaceRegistry};

    /// A request's write waits on nothing: deferred writes queue, and one drain embeds them in
    /// one batch.
    #[test]
    fn deferred_writes_queue_and_one_drain_embeds_them_together() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let system = MemorySystem::new(config, None).expect("memory system");
        let mut ids = Vec::new();
        for content in [
            "the lighthouse keeper logged the storm at midnight",
            "gulls followed the trawler back into harbour",
            "the tide tables were reprinted for the new season",
        ] {
            ids.push(
                system
                    .remember_deferred(
                        Experience {
                            content: content.to_string(),
                            ..Default::default()
                        },
                        None,
                        None,
                    )
                    .unwrap(),
            );
        }
        assert_eq!(system.embed_queue_len(), 3);
        assert!(ids.iter().all(|id| !system.retriever.is_indexed(id)));
        assert_eq!(system.drain_embed_queue(64), 3);
        assert_eq!(system.embed_queue_len(), 0);
        for id in &ids {
            assert!(system.retriever.is_indexed(id));
            assert_eq!(
                system
                    .long_term_memory
                    .get(id)
                    .unwrap()
                    .experience
                    .embedding_space,
                Some(system.index_space())
            );
        }
        assert_eq!(system.drain_embed_queue(64), 0, "nothing is embedded twice");
    }

    #[test]
    fn an_upsert_with_new_content_leaves_the_index_until_its_vector_arrives() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let system = MemorySystem::new(config, None).expect("memory system");
        let (id, _) = system
            .upsert(
                "ticket:1".to_string(),
                Experience {
                    content: "the ferry is cancelled".to_string(),
                    ..Default::default()
                },
                ChangeType::Created,
                None,
                None,
            )
            .unwrap();
        system.drain_embed_queue(64);
        assert!(system.retriever.is_indexed(&id));
        let first = system
            .long_term_memory
            .get(&id)
            .unwrap()
            .experience
            .embeddings;

        system
            .upsert(
                "ticket:1".to_string(),
                Experience {
                    content: "the ferry runs again from Monday".to_string(),
                    ..Default::default()
                },
                ChangeType::ContentUpdated,
                None,
                None,
            )
            .unwrap();
        assert!(
            !system.retriever.is_indexed(&id),
            "the old content's vector is gone at once"
        );
        assert_eq!(system.drain_embed_queue(64), 1);
        assert!(system.retriever.is_indexed(&id));
        assert_ne!(
            system
                .long_term_memory
                .get(&id)
                .unwrap()
                .experience
                .embeddings,
            first
        );
    }

    /// Which space found each hit is on its attribution.
    #[test]
    fn a_vector_hit_names_the_space_that_found_it() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let system = MemorySystem::new(config, None).expect("memory system");
        for content in [
            "the tide left a strandline of kelp along the whole beach",
            "a heron stood in the shallows at dawn",
            "the ferry timetable changes in winter",
        ] {
            system
                .remember(
                    Experience {
                        content: content.to_string(),
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
        }
        let hits = system
            .recall(&Query {
                query_text: Some("kelp washed up on the beach".into()),
                max_results: 3,
                ..Default::default()
            })
            .unwrap();
        assert!(!hits.is_empty());
        let index_space = system.index_space();
        let attributions = system.last_signal_attributions.read();
        assert!(
            attributions
                .values()
                .any(|a| a.spaces.first() == Some(&index_space)),
            "a vector hit names {index_space}"
        );
    }

    /// An import from an instance with another embedder: the vector is kept in its own space,
    /// and the memory is embedded in this corpus's.
    #[test]
    fn an_imported_vector_in_another_space_is_kept_and_the_memory_embedded_anew() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let system = MemorySystem::new(config, None).expect("memory system");
        let index_space = system.index_space();
        let foreign = SpaceId::new("nomic-embed-text-v1.5", 768);
        let mut experience = Experience {
            content: "imported from an instance that runs nomic".to_string(),
            ..Default::default()
        };
        experience.set_primary_vector(vec![0.036; 768], foreign.clone());
        let id = MemoryId(uuid::Uuid::new_v4());
        system
            .remember_with_id(id.clone(), experience, None)
            .expect("import");
        let stored = system.long_term_memory.get(&id).unwrap();
        assert_eq!(stored.experience.embedding_space, Some(index_space));
        assert_eq!(
            stored.experience.vector_in(&foreign, None, None),
            Some(&vec![0.036; 768])
        );
        assert!(system.retriever.is_indexed(&id));
    }

    /// A vector supplied in another space than the index's is kept beside the memory, the
    /// memory is embedded in the index's space, and the registry beside the markers lists both.
    #[test]
    fn a_foreign_vector_and_the_index_space_both_reach_the_registry() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let system = MemorySystem::new(config, None).expect("memory system");
        let index_space = system.index_space();
        let foreign = SpaceId::new("nomic-embed-text-v1.5", 768);
        assert_ne!(index_space, foreign);

        let mut experience = Experience {
            content: "a vector another instance made".to_string(),
            ..Default::default()
        };
        experience.set_primary_vector(vec![0.036; 768], foreign.clone());
        system.remember(experience, None).expect("remember");
        system
            .remember(
                Experience {
                    content: "a vector this instance makes".to_string(),
                    ..Default::default()
                },
                None,
            )
            .expect("remember");

        assert!(system.refresh_space_registry().unwrap());
        assert!(
            !system.refresh_space_registry().unwrap(),
            "an unchanged corpus is not rewritten"
        );
        let registry = SpaceRegistry::read(tmp.path()).unwrap().expect("registry");
        assert_eq!(registry.index_space, index_space);
        let own = registry
            .spaces
            .iter()
            .find(|s| s.id == index_space)
            .unwrap();
        assert_eq!(
            own.memories, 2,
            "both memories are searchable in the index's space"
        );
        let kept = registry
            .spaces
            .iter()
            .find(|s| s.id == foreign)
            .expect("the foreign space is listed");
        assert_eq!(kept.kept, 1);
    }
}
#[cfg(test)]
mod gap_scale_bench;
#[cfg(test)]
mod gap_scale_tests;

#[cfg(test)]
mod temporal_ref_anchor_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn a_backdated_memory_resolves_relative_dates_against_its_own_timestamp() {
        let tmp = TempDir::new().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let sys = MemorySystem::new(config, None).expect("memory system");
        let written = chrono::DateTime::parse_from_rfc3339("2023-05-08T12:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let exp = Experience {
            content: "I went to the support group yesterday".to_string(),
            ..Default::default()
        };
        let id = sys.remember(exp, Some(written)).expect("remember");
        let memory = sys.get_memory(&id).expect("stored memory");
        assert_eq!(
            memory.experience.temporal_refs,
            vec!["2023-05-07".to_string()]
        );
    }
}

#[cfg(test)]
mod tcm_snapshot_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn a_sync_write_snapshots_the_drift_it_was_encoded_in() {
        let tmp = TempDir::new().expect("temp dir");
        let config = MemoryConfig {
            storage_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let sys = MemorySystem::new(config, None).expect("memory system");
        let mut embedding = vec![0.0f32; 384];
        embedding[3] = 1.0;
        let exp = Experience {
            content: "The support group met on Tuesday".to_string(),
            embeddings: Some(embedding.clone()),
            ..Default::default()
        };
        let id = sys.remember(exp, None).expect("remember");
        let memory = sys.get_memory(&id).expect("stored memory");
        assert_eq!(memory.when.context_drift, tcm_projection(&embedding));
    }
}
