//! Type definitions for the memory system

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

use super::facets::CausalKind;
pub use super::facets::{
    validate_agent_id, AgentRef, AgentRole, AgentSession, CausalLink, ContentKind, EngramBinding,
    GoalRef, Orientation, Place, Prediction, RecordKind, WhatFacet, WhenFacet, WhereFacet,
    WhoFacet, WhyFacet, KNOWN_AGENT_BRANDS,
};
use crate::constants::{
    ANCHOR_IMPORTANCE_FLOOR, DEFAULT_MAX_RESULTS, IMPORTANCE_FLOOR, RECENCY_FULL_DAYS,
    RECENCY_HIGH_DAYS, RECENCY_HIGH_WEIGHT, RECENCY_LOW_WEIGHT, RECENCY_MEDIUM_DAYS,
    RECENCY_MEDIUM_WEIGHT, SALIENCE_RECENCY_WEIGHT,
};
pub use crate::embeddings::space::SpaceId;

/// Unified scoring signals extracted from a memory for ranking.
///
/// Both recall.rs (pull-based retrieval) and relevance.rs (proactive surfacing)
/// should extract the same signals — they may apply different weights, but the
/// signal extraction is shared. This struct bridges the two scoring clusters.
///
/// Fields default to 0.0 (neutral) when a signal is unavailable.
#[derive(Debug, Clone, Default)]
pub struct ScoringSignals {
    /// Base score from RRF fusion or semantic similarity (0.0-1.0+)
    pub base_score: f32,
    /// Recency boost: exponential decay by age (0.0-1.0)
    pub recency: f32,
    /// Emotional arousal: high arousal = more salient (0.0-1.0)
    pub arousal: f32,
    /// Source credibility: trusted sources rank higher (0.0-1.0)
    pub credibility: f32,
    /// Temporal match: query-memory temporal ref overlap (0.0-0.25)
    pub temporal_match: f32,
    /// Session continuity: within current session window (0.0-0.03)
    pub session_boost: f32,
    /// Access count: log-scaled frequency signal (0.0-1.0)
    pub access_count: f32,
    /// Graph/Hebbian strength: edge-derived association strength (0.0-1.0)
    pub graph_strength: f32,
    /// Calibrated confidence: Bayesian alpha/beta estimate (0.0-1.0)
    pub calibrated_confidence: f32,
    /// Confidence observations: total feedback count (for gating)
    pub confidence_observations: f32,
    /// Feedback momentum: EMA from past feedback (-1.0 to 1.0)
    pub feedback_momentum: f32,
    /// Cross-encoder score: joint query-document attention (0.0-1.0)
    pub cross_encoder: f32,
    /// LLM refiner score: LLM-driven relevance score (0.0-1.0). Populated
    /// when the hybrid search engine runs with `RefinerMode::Llm` or
    /// `RefinerMode::Stacked`. Defaults to 0.0 (neutral) when no refiner ran.
    pub llm_score: f32,
    /// Memory importance: stored importance value (0.0-1.0)
    pub importance: f32,
    /// Entity match score: entity overlap with query (0.0-1.0)
    pub entity_match: f32,
    /// Tag match score: tag overlap with context (0.0-1.0)
    pub tag_match: f32,
}

/// External dimension scores pushed from the Sleight evaluation engine.
///
/// These scores describe the topological health of the knowledge graph
/// region relevant to the current query context. Sleight computes them
/// via gap analysis + Voronoi decomposition on veld's graph API.
///
/// When available, they modulate retrieval: memories from high-confidence
/// graph regions rank higher than memories from sparse/incoherent regions.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalDimensionScores {
    /// Entity density in the relevant region (0.0 = sparse, 1.0 = saturated)
    pub density: f32,
    /// Semantic coherence of neighbors (0.0 = unrelated, 1.0 = tight cluster)
    pub coherence: f32,
    /// Fraction of potential triangles closed (0.0 = all open, 1.0 = fully closed)
    pub closure: f32,
    /// Average edge confidence in the region (0.0 = weak, 1.0 = strong)
    pub confidence: f32,
    /// Directional balance of knowledge (0.0 = anisotropic, 1.0 = isotropic)
    pub isotropy: f32,
    /// When these scores were computed (for staleness detection)
    pub computed_at: Option<DateTime<Utc>>,
}

impl ExternalDimensionScores {
    /// Aggregate score: geometric mean of available dimensions.
    /// Returns 1.0 (neutral) if no scores are set.
    pub fn aggregate(&self) -> f32 {
        let vals = [
            self.density,
            self.coherence,
            self.closure,
            self.confidence,
            self.isotropy,
        ];
        let nonzero: Vec<f32> = vals.iter().copied().filter(|&v| v > 0.0).collect();
        if nonzero.is_empty() {
            return 1.0; // neutral — no external evaluator data available
        }
        let product: f32 = nonzero.iter().product();
        product.powf(1.0 / nonzero.len() as f32) // geometric mean
    }

    /// Check if scores are stale (older than 1 hour)
    pub fn is_stale(&self) -> bool {
        self.computed_at
            .map(|t| (Utc::now() - t).num_hours() >= 1)
            .unwrap_or(true) // no timestamp = stale
    }
}

/// Signal attribution for a retrieved memory.
///
/// Records WHICH scoring signals contributed to a memory's ranking during
/// retrieval. This enables adaptive weight learning — by comparing attribution
/// profiles of helpful vs. unhelpful results, future retrievals can bias toward
/// signals that historically predicted relevance.
///
/// Populated during Layer 4 (RRF fusion) from `HybridSearchResult` component
/// scores and graph activation data. Additional fields are set during Layer 5
/// (unified scoring) for cross-encoder and recency contributions.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SignalAttribution {
    /// BM25 keyword match score (from Tantivy full-text search)
    pub bm25_contribution: f32,
    /// Vector embedding cosine similarity score
    pub vector_contribution: f32,
    /// Graph spreading activation score (Hebbian edge weights)
    pub graph_contribution: f32,
    /// Cross-encoder reranking score (joint query-document attention)
    pub cross_encoder_contribution: f32,
    /// Recency decay contribution (exponential age-based boost)
    pub recency_contribution: f32,
    /// Whether a temporal reference match contributed to scoring
    pub temporal_match: bool,
    /// Whether entity overlap boosted this memory's score
    pub entity_overlap: bool,
    /// The embedding spaces whose vector search returned this memory, the primary index's
    /// first. Empty when only keyword or graph search found it.
    #[serde(default)]
    pub spaces: Vec<SpaceId>,
}

/// Full unified-scoring feature vector for one retrieved memory (R2 / LTR).
///
/// SHADOW-ONLY capture: these are the EXACT signal shares and multiplicative
/// gates read out of the unified scoring assembly in recall.rs at the
/// moment `final_score` is computed. They are recorded for a FUTURE learned ranker
/// (R3) and never feed back into the live score. `base_score` is the fused score
/// with its Hebbian share; `unified_final` is `base_score * min(1 + sum of the
/// shares, UNIFIED_SIGNAL_FACTOR_MAX) * feedback_multiplier * confidence_gate *
/// external_dim_multiplier` — i.e. the closure's output before any later
/// cross-encoder / MMR / demotion stages.
///
/// All fields are additive serde (`#[serde(default)]`) so older serialized
/// `RetrievalTrace` rows still deserialize after the schema grows.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ScoringFeatures {
    /// Fused score times its Hebbian factor `1 + 0.1 * hebbian` — the closure input.
    #[serde(default)]
    pub base_score: f32,
    // --- 16 signal shares of base_score, summed into one factor ---
    #[serde(default)]
    pub recency_boost: f32,
    #[serde(default)]
    pub arousal_boost: f32,
    #[serde(default)]
    pub credibility_boost: f32,
    #[serde(default)]
    pub valence_boost: f32,
    #[serde(default)]
    pub temporal_boost: f32,
    #[serde(default)]
    pub session_boost: f32,
    #[serde(default)]
    pub access_boost: f32,
    #[serde(default)]
    pub graph_boost: f32,
    #[serde(default)]
    pub episode_boost: f32,
    #[serde(default)]
    pub sequence_boost: f32,
    #[serde(default)]
    pub richness_boost: f32,
    #[serde(default)]
    pub activation_boost: f32,
    #[serde(default)]
    pub temporal_density: f32,
    #[serde(default)]
    pub entity_density: f32,
    #[serde(default)]
    pub elaboration_boost: f32,
    #[serde(default)]
    pub burstiness_boost: f32,
    // --- 3 multiplicative gates ---
    #[serde(default)]
    pub feedback_multiplier: f32,
    #[serde(default)]
    pub confidence_gate: f32,
    #[serde(default)]
    pub external_dim_multiplier: f32,
    /// The unified score the closure produced for this memory (pre cross-encoder /
    /// MMR / demotion). Captured READ-ONLY alongside the live `set_score`.
    #[serde(default)]
    pub unified_final: f32,
}

/// Query-level metacognition (M3): a returned feeling-of-knowing readout.
///
/// Computed as a TERMINAL readout after retrieval — advisory, and never fed back
/// into scoring or adaptive weight learning (a metamemory signal that
/// conditioned the learner would self-confirm). Grounded in cold-robust signals
/// (the result-set score distribution, cross-embedder agreement, and the M5
/// in-known-gap flag) rather than the prior-dominated per-item calibrated
/// confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryMetacognition {
    /// Calibrated feeling-of-knowing for the whole query, 0.0–1.0.
    pub fok: f32,
    /// Coarse label: "high" | "medium" | "low".
    pub label: String,
    /// How sharply the top result dominates: top/(top+second). ~0.5 = ambiguous,
    /// approaching 1.0 = a lone strong match.
    pub peak_confidence: f32,
    /// Squashed top score top/(top+1): a bounded proxy for "is there an answer".
    pub answerability: f32,
    /// Cross-embedder (S3) agreement over the top results, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cross_embedder_agreement: Option<f32>,
    /// Query-level entity coverage (M4): fraction of the query's focal entities
    /// covered by any top result. None when the query has no resolved entities.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage: Option<f32>,
    /// Whether the query sits in/near a known unresolved knowledge gap (M5 link).
    pub in_known_gap: bool,
    /// Which signals were available: "score_only" | "score+gap" | …
    pub signal_strength: String,
    /// Resolved query entity names — an internal hop from recall to the handler's
    /// gap check; never serialized.
    #[serde(skip)]
    pub focal_entities: Vec<String>,
}

impl ScoringSignals {
    /// Extract signals from a memory. Requires no external state — all data
    /// comes from the memory itself. External signals (graph_strength,
    /// feedback_momentum, cross_encoder) must be set separately.
    pub fn from_memory(mem: &super::types::Memory, now: DateTime<Utc>) -> Self {
        let hours_old = (now - mem.created_at).num_hours().max(0) as f32;
        let ctx = mem.experience.context.as_ref();

        Self {
            importance: mem.importance(),
            access_count: (mem.access_count() as f64).ln_1p() as f32 / 5.0,
            recency: (-0.01 * hours_old).exp(),
            arousal: ctx.map(|c| c.emotional.arousal).unwrap_or(0.0),
            credibility: ctx
                .map(|c| (c.source.credibility - 0.5).max(0.0))
                .unwrap_or(0.0),
            calibrated_confidence: mem.calibrated_confidence(),
            confidence_observations: mem.confidence_observations(),
            session_boost: if (now - mem.created_at).num_hours() <= 2 {
                0.03
            } else {
                0.0
            },
            ..Default::default()
        }
    }
}

/// Unique identifier for memories
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)] // Serialize as plain UUID string, not array
pub struct MemoryId(pub Uuid);

/// Shared memory reference for zero-copy operations
///
/// Using Arc<Memory> instead of Memory eliminates expensive cloning
/// of large embedding vectors (384-1536 floats = 1.5-6KB each).
///
/// Performance impact: 10-100x reduction in allocations on hot paths.
pub type SharedMemory = Arc<Memory>;

/// Unique identifier for contexts
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)] // Serialize as plain UUID string, not array
pub struct ContextId(pub Uuid);

/// Experience types that can be recorded
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExperienceType {
    Conversation,
    Decision,
    Error,
    Learning,
    Discovery,
    Pattern,
    Context,
    Task,
    CodeEdit,
    FileAccess,
    Search,
    Command,
    Observation,
    /// Prospective memory - future intention/reminder (SHO-116)
    /// Filtered from normal recall, surfaces via dedicated reminder queries
    /// or when context triggers via spreading activation
    Intention,
    /// An episode: something that HAPPENED, in sequence, rather than a fact
    /// that is true.
    ///
    /// Added last, because bincode writes a variant as its position and a
    /// variant inserted anywhere but the end re-labels every stored value after
    /// it. See `src/storage/stored_enums.rs`.
    Episodic,
}

impl ExperienceType {
    /// The episode source this experience type records under, when it records
    /// an episode at all.
    ///
    /// The API names what the WRITER meant and the graph names where the
    /// episode came from. Two vocabularies for one concept is how "episodic"
    /// ended up accepted by neither: the API had no such type and the graph
    /// had no such source. This is the one place that maps between them.
    pub fn episode_source(self) -> Option<crate::graph_memory::EpisodeSource> {
        use crate::graph_memory::EpisodeSource;
        match self {
            Self::Episodic => Some(EpisodeSource::Event),
            Self::Conversation => Some(EpisodeSource::Message),
            Self::Observation => Some(EpisodeSource::Observation),
            _ => None,
        }
    }
}

/// Default experience type for minimal API calls
fn default_experience_type() -> ExperienceType {
    ExperienceType::Observation
}

// =============================================================================
// MULTIMODAL SUPPORT - Images, Audio, Video embeddings
// =============================================================================

/// Media type for multimodal memories
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MediaType {
    /// Image file (JPEG, PNG, WebP, etc.)
    Image,
    /// Audio file (WAV, MP3, FLAC, etc.)
    Audio,
    /// Video file (MP4, WebM, etc.)
    Video,
    /// Document file (PDF with images/diagrams)
    Document,
}

/// Reference to attached media with metadata
///
/// Media files are stored externally (filesystem or blob storage).
/// This struct holds the reference and pre-computed embeddings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaRef {
    /// Media type
    pub media_type: MediaType,

    /// External reference (file path, blob hash, or URL)
    /// Not the actual bytes - keeps Memory struct lean
    pub uri: String,

    /// Original filename (for display)
    pub filename: Option<String>,

    /// MIME type (e.g., "image/jpeg", "audio/wav")
    pub mime_type: Option<String>,

    /// File size in bytes
    pub size_bytes: Option<u64>,

    /// Media-specific metadata
    /// Images: {"width": "1920", "height": "1080", "format": "jpeg"}
    /// Audio: {"duration_ms": "30000", "sample_rate": "16000", "channels": "1"}
    /// Video: {"duration_ms": "60000", "width": "1920", "height": "1080", "fps": "30"}
    #[serde(default)]
    pub media_metadata: HashMap<String, String>,

    /// Timestamp within media (for video/audio segments)
    /// Allows referencing a specific moment, not just the whole file
    pub timestamp_ms: Option<u64>,

    /// Duration of the segment (for audio/video clips)
    pub duration_ms: Option<u64>,
}

/// Rich multi-dimensional context
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RichContext {
    pub id: ContextId,

    /// Conversation context - what's being discussed
    pub conversation: ConversationContext,

    /// User context - who the user is, their patterns
    pub user: UserContext,

    /// Project context - what they're working on
    pub project: ProjectContext,

    /// Temporal context - when and patterns over time
    pub temporal: TemporalContext,

    /// Semantic context - relationships and meaning
    pub semantic: SemanticContext,

    /// Code context - related code elements
    pub code: CodeContext,

    /// Document context - related documents
    pub document: DocumentContext,

    /// Environment context - system state, location, etc
    pub environment: EnvironmentContext,

    // =========================================================================
    // SHO-104: RICHER CONTEXT ENCODING
    // =========================================================================
    /// Emotional context - affective state during memory formation (SHO-104)
    /// Captures valence, arousal, and dominant emotion for emotional memory enhancement
    #[serde(default)]
    pub emotional: EmotionalContext,

    /// Source context - tracks where information came from (SHO-104)
    /// Enables source monitoring for memory accuracy and credibility weighting
    #[serde(default)]
    pub source: SourceContext,

    /// Episode context - groups memories into coherent episodes (SHO-104)
    /// Enables temporal ordering and event segmentation within conversations
    #[serde(default)]
    pub episode: EpisodeContext,

    /// Spatial / locational facet — the WHERE of an engram (W3, layered
    /// `Place` model). Absorbs the first-pass `RepositoryContext` as
    /// `Place::Repo`. Older serialized contexts deserialize with an empty
    /// default. See `docs/neuroscience-5w-memory-design.md`.
    #[serde(default)]
    pub place: WhereFacet,

    /// Provenance + agent identity — the WHO of an engram (W3.3 facet).
    #[serde(default)]
    pub who: WhoFacet,

    /// Goals + typed causal links + event-model — the WHY of an engram (W3.3).
    #[serde(default)]
    pub why: WhyFacet,

    /// Conjunctive binding — cross-W presence + binding strength (W3.3).
    #[serde(default)]
    pub binding: EngramBinding,

    /// Agent-session identity — which agent recorded this engram, from which
    /// worktree/branch, when. Source-of-truth for the worktree-per-agent
    /// topology and the planned branch-aware tooling (worktree viewer,
    /// branch-scoped recall). Defaults to empty so pre-W3.5 records
    /// deserialize cleanly.
    #[serde(default)]
    pub session: AgentSession,

    /// Parent context (for hierarchical context)
    pub parent: Option<Box<RichContext>>,

    /// Context embeddings for similarity search
    pub embeddings: Option<Vec<f32>>,

    /// Context decay factor (how relevant this context is over time)
    pub decay_rate: f32,

    /// Created timestamp
    pub created_at: DateTime<Utc>,

    /// Last updated
    pub updated_at: DateTime<Utc>,
}

impl RichContext {
    /// The repository this memory belongs to: the slug of the first [`Place::Repo`].
    pub fn repo_slug(&self) -> Option<&str> {
        self.place.places.iter().find_map(|place| match place {
            Place::Repo { slug, .. } => Some(slug.as_str()),
            _ => None,
        })
    }

    /// The branch recorded with this memory's repository, when the writer gave one.
    pub fn repo_branch(&self) -> Option<&str> {
        self.place.places.iter().find_map(|place| match place {
            Place::Repo { branch, .. } => branch.as_deref(),
            _ => None,
        })
    }

    /// Scope this memory to `slug`, replacing any repository it was scoped to before.
    pub fn set_repo(&mut self, slug: String) {
        self.set_repo_on_branch(slug, None);
    }

    /// Scope this memory to `slug` and record the branch it was written on, replacing any
    /// repository it was scoped to before.
    pub fn set_repo_on_branch(&mut self, slug: String, branch: Option<String>) {
        self.place
            .places
            .retain(|place| !matches!(place, Place::Repo { .. }));
        self.place.places.insert(
            0,
            Place::Repo {
                slug,
                branch,
                commit: None,
                remote: None,
                pull_request: None,
                dirty: None,
            },
        );
    }
}

/// Conversation-specific context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConversationContext {
    /// Current conversation ID
    pub conversation_id: Option<String>,

    /// Topic being discussed
    pub topic: Option<String>,

    /// Recent messages (last N turns)
    pub recent_messages: Vec<String>,

    /// Key entities mentioned
    pub mentioned_entities: Vec<String>,

    /// Active questions/intents
    pub active_intents: Vec<String>,

    /// Conversation mood/tone
    pub tone: Option<String>,
}

/// User-specific context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UserContext {
    /// User ID
    pub user_id: Option<String>,

    /// User name
    pub name: Option<String>,

    /// User preferences
    pub preferences: HashMap<String, String>,

    /// User's typical working hours
    pub work_patterns: Vec<TimePattern>,

    /// User's expertise areas
    pub expertise: Vec<String>,

    /// User's goals/objectives
    pub goals: Vec<String>,

    /// User's learning style
    pub learning_style: Option<String>,
}

/// Project-specific context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProjectContext {
    /// Project ID
    pub project_id: Option<String>,

    /// Project name
    pub name: Option<String>,

    /// Project type (web, mobile, ML, etc)
    pub project_type: Option<String>,

    /// Tech stack
    pub technologies: Vec<String>,

    /// Current sprint/milestone
    pub current_phase: Option<String>,

    /// Related files being worked on
    pub active_files: Vec<String>,

    /// Current task/feature
    pub current_task: Option<String>,

    /// Project dependencies
    pub dependencies: Vec<String>,
}

/// Temporal context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TemporalContext {
    /// Time of day
    pub time_of_day: Option<String>,

    /// Day of week
    pub day_of_week: Option<String>,

    /// Session duration
    pub session_duration_minutes: Option<u32>,

    /// Time since last interaction
    pub time_since_last_interaction: Option<i64>,

    /// Recurring patterns detected
    pub patterns: Vec<TimePattern>,

    /// Historical trends
    pub trends: Vec<String>,
}

/// Semantic context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SemanticContext {
    /// Main concepts/topics
    pub concepts: Vec<String>,

    /// Related concepts
    pub related_concepts: Vec<String>,

    /// Concept relationships
    pub relationships: Vec<ConceptRelationship>,

    /// Domain/field
    pub domain: Option<String>,

    /// Abstraction level (high-level vs detailed)
    pub abstraction_level: Option<String>,

    /// Semantic tags
    pub tags: Vec<String>,
}

/// Code-specific context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CodeContext {
    /// Current file being edited
    pub current_file: Option<String>,

    /// Current function/class
    pub current_scope: Option<String>,

    /// Related files (imports, dependencies)
    pub related_files: Vec<String>,

    /// Recently edited functions
    pub recent_edits: Vec<String>,

    /// Call stack context
    pub call_stack: Vec<String>,

    /// Git branch
    pub git_branch: Option<String>,

    /// Recent commits
    pub recent_commits: Vec<String>,

    /// Code patterns detected
    pub patterns: Vec<String>,
}

/// Document-specific context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DocumentContext {
    /// Current document ID
    pub document_id: Option<String>,

    /// Document type
    pub document_type: Option<String>,

    /// Section/chapter being read
    pub current_section: Option<String>,

    /// Related documents
    pub related_documents: Vec<String>,

    /// Citations/references
    pub citations: Vec<String>,

    /// Document tags/categories
    pub categories: Vec<String>,
}

/// Environment context
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EnvironmentContext {
    /// Operating system
    pub os: Option<String>,

    /// Device type
    pub device: Option<String>,

    /// Screen resolution/size
    pub screen_size: Option<String>,

    /// Location (if available)
    pub location: Option<String>,

    /// Network status
    pub network: Option<String>,

    /// System resource usage
    pub resources: HashMap<String, String>,
}

// =============================================================================
// SHO-104: RICHER CONTEXT ENCODING
// Based on neuroscience research on multi-dimensional memory encoding
// =============================================================================

/// Emotional context - captures affective state during memory formation
///
/// Research: Emotional memories are encoded differently and retrieved more easily.
/// The amygdala modulates hippocampal encoding based on emotional arousal.
///
/// Reference: LaBar & Cabeza (2006) "Cognitive neuroscience of emotional memory"
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EmotionalContext {
    /// Emotional valence: -1.0 (very negative) to 1.0 (very positive)
    /// 0.0 = neutral
    ///
    /// Examples:
    /// - Bug found: -0.3 (mildly negative)
    /// - Feature shipped: 0.7 (positive)
    /// - Critical error: -0.8 (strongly negative)
    #[serde(default)]
    pub valence: f32,

    /// Arousal level: 0.0 (calm) to 1.0 (highly aroused/excited)
    ///
    /// High arousal memories (both positive and negative) are better retained.
    /// Examples:
    /// - Routine task: 0.2 (low arousal)
    /// - Important deadline: 0.8 (high arousal)
    /// - Critical production issue: 0.9 (very high arousal)
    #[serde(default)]
    pub arousal: f32,

    /// Dominant emotion label (optional, for categorical access)
    /// E.g., "joy", "frustration", "surprise", "satisfaction", "anxiety"
    #[serde(default)]
    pub dominant_emotion: Option<String>,

    /// Sentiment of the content itself (not the user's reaction)
    /// Useful for distinguishing "user felt frustrated" vs "content describes frustration"
    #[serde(default)]
    pub content_sentiment: Option<f32>,

    /// Confidence in the emotional assessment (0.0 to 1.0)
    /// Lower if inferred from text, higher if explicitly stated
    #[serde(default)]
    pub confidence: f32,
}

/// Source context - tracks where information came from
///
/// Research: Source monitoring is crucial for memory accuracy.
/// Knowing WHO told you something affects how you weight and retrieve it.
///
/// Reference: Johnson et al. (1993) "Source monitoring"
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SourceContext {
    /// Type of source
    #[serde(default)]
    pub source_type: SourceType,

    /// Specific source identifier
    /// E.g., "user:alice", "api:openai", "file:readme.md", "url:https://..."
    #[serde(default)]
    pub source_id: Option<String>,

    /// Human-readable source name
    #[serde(default)]
    pub source_name: Option<String>,

    /// Credibility score (0.0 to 1.0)
    /// How reliable is this source? Affects retrieval ranking.
    /// - 1.0: Direct user input, verified facts
    /// - 0.8: Trusted documentation, official sources
    /// - 0.5: General web content, unverified
    /// - 0.3: Inferred/generated content
    #[serde(default = "default_credibility")]
    pub credibility: f32,

    /// Was this information verified/confirmed?
    #[serde(default)]
    pub verified: bool,

    /// Chain of sources (for information that was relayed)
    /// E.g., ["api:openai", "doc:react-docs", "user:alice"]
    #[serde(default)]
    pub source_chain: Vec<String>,
}

fn default_credibility() -> f32 {
    0.7 // Default moderate credibility
}

/// Types of information sources
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub enum SourceType {
    /// Direct user input (highest credibility default)
    User,
    /// System-generated (logs, errors, metrics)
    System,
    /// External API response
    ExternalApi,
    /// File content
    File,
    /// Web/URL content
    Web,
    /// AI/LLM generated content
    AiGenerated,
    /// Inferred by the system
    Inferred,
    /// Unknown source
    #[default]
    Unknown,
}

/// Episode context - groups memories into coherent episodes
///
/// Research: Episodic memory organizes experiences into bounded events.
/// The hippocampus creates "event boundaries" that segment continuous experience.
///
/// Reference: Zacks et al. (2007) "Event perception and memory"
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EpisodeContext {
    /// Unique episode identifier
    /// All memories in the same conversation/session share this ID
    #[serde(default)]
    pub episode_id: Option<String>,

    /// Sequence number within the episode (1, 2, 3, ...)
    /// Enables temporal ordering within an episode
    #[serde(default)]
    pub sequence_number: Option<u32>,

    /// ID of the immediately preceding memory (temporal chain)
    #[serde(default)]
    pub preceding_memory_id: Option<String>,

    /// Episode type (conversation, task, session, etc.)
    #[serde(default)]
    pub episode_type: Option<String>,

    /// Episode start time
    #[serde(default)]
    pub episode_start: Option<DateTime<Utc>>,

    /// Is this the first memory in the episode?
    #[serde(default)]
    pub is_episode_start: bool,

    /// Is this the last memory in the episode?
    #[serde(default)]
    pub is_episode_end: bool,

    /// Parent episode (for hierarchical episodes)
    /// E.g., a conversation within a larger task session
    #[serde(default)]
    pub parent_episode_id: Option<String>,
}

/// Time pattern for recurring behavior
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimePattern {
    pub pattern_type: String,
    pub frequency: String,
    pub time_range: Option<(String, String)>,
    pub confidence: f32,
}

/// Relationship between concepts
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptRelationship {
    pub from: String,
    pub to: String,
    pub relationship_type: RelationshipType,
    pub strength: f32,
}

/// Types of relationships
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RelationshipType {
    IsA,       // Inheritance
    HasA,      // Composition
    Uses,      // Dependency
    RelatedTo, // General association
    Causes,    // Causation
    PartOf,    // Part-whole
    Similar,   // Similarity
    Opposite,  // Antonym/opposite
}

/// Raw experience data to be stored (ENHANCED with smart defaults)
///
/// Only `content` is required. All other fields have intelligent defaults:
/// - experience_type: Defaults to Observation
/// - context: Optional (null by default)
/// - entities: Empty vector (auto-extracted if empty)
/// - metadata: Empty HashMap
/// - embeddings: Optional (auto-generated)
/// - related_memories: Empty vector
/// - causal_chain: Empty vector
/// - outcomes: Empty vector
///   Structured NER entity record preserving type classification and confidence.
///   Used to carry NER results from handler through to graph insertion
///   without losing type information (Person, Organization, Location, Misc).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NerEntityRecord {
    pub text: String,
    /// NER type: "PER", "ORG", "LOC", "MISC"
    pub entity_type: String,
    pub confidence: f32,
    /// Character offset of entity start in source content
    #[serde(default)]
    pub start_char: Option<usize>,
    /// Character offset of entity end in source content
    #[serde(default)]
    pub end_char: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Experience {
    /// Type of experience (defaults to Observation)
    #[serde(default = "default_experience_type")]
    pub experience_type: ExperienceType,

    /// Content of the experience (REQUIRED)
    pub content: String,

    /// RICH CONTEXT instead of simple string (optional, null by default)
    #[serde(default)]
    pub context: Option<RichContext>,

    /// Extracted entities (empty by default, auto-extracted if empty)
    #[serde(default)]
    pub entities: Vec<String>,

    /// Additional metadata (empty by default)
    #[serde(default)]
    pub metadata: HashMap<String, String>,

    /// Content embeddings (optional, auto-generated if null)
    #[serde(default)]
    pub embeddings: Option<Vec<f32>>,

    /// Secondary content embeddings (optional, from Nomic-embed-text-v1.5 768d).
    /// Stored alongside primary embeddings for dual-index competitive retrieval.
    /// Both models compete at query time — the one finding a better match wins.
    #[serde(default)]
    pub embeddings_secondary: Option<Vec<f32>>,

    /// The space `embeddings` is in (`<model>@<dimension>`). Encoded at the end of the memory
    /// record (`MemoryFlat`) rather than here, so the positional layout of `Experience`, which
    /// compression also encodes on its own, does not move.
    #[serde(skip)]
    pub embedding_space: Option<SpaceId>,

    /// The space `embeddings_secondary` is in, carried the same way as `embedding_space`.
    #[serde(skip)]
    pub embedding_space_secondary: Option<SpaceId>,

    /// Vectors in spaces other than the two slots' — a vector a re-embed displaced, or one
    /// another instance wrote — one per space. Kept, because the stored vector is the truth
    /// about its space until that space is retired. Carried like `embedding_space`.
    #[serde(skip)]
    pub other_vectors: Vec<SpaceVector>,

    /// Whether the embedding was generated by a fallback hash (not semantic).
    /// Memories with degraded embeddings are re-embedded during maintenance
    /// when the embedding model recovers.
    #[serde(default)]
    pub embedding_degraded: bool,

    // =========================================================================
    // MULTIMODAL EMBEDDINGS (optional, for images/audio/video)
    // =========================================================================
    /// Image embeddings from CLIP/SigLIP (512-768 dims)
    /// Generated from attached images via vision encoder
    #[serde(default)]
    pub image_embeddings: Option<Vec<f32>>,

    /// Audio embeddings from Whisper/wav2vec (768-1024 dims)
    /// Generated from attached audio via speech encoder
    #[serde(default)]
    pub audio_embeddings: Option<Vec<f32>>,

    /// Video embeddings (768+ dims)
    /// Can be single embedding (averaged frames) or keyframe embedding
    #[serde(default)]
    pub video_embeddings: Option<Vec<f32>>,

    /// References to attached media files
    /// Stores metadata and URIs, not raw bytes
    #[serde(default)]
    pub media_refs: Vec<MediaRef>,

    /// Related memories (empty by default)
    #[serde(default)]
    pub related_memories: Vec<MemoryId>,

    /// Causality chain - what led to this (empty by default)
    #[serde(default)]
    pub causal_chain: Vec<MemoryId>,

    /// Outcome/result - what happened after (empty by default)
    #[serde(default)]
    pub outcomes: Vec<String>,

    // =========================================================================
    // ROBOTICS FIELDS (optional, backward compatible)
    // =========================================================================
    // NOTE: skip_serializing_if REMOVED - breaks bincode binary format
    // Binary formats like bincode are positional and require all fields to be present
    //
    // ─── W3.2d migration status ──────────────────────────────────────────
    // These flat fields are now MIRRORED into the W3 facets when a memory
    // is persisted (see Experience::migrate_robotics_to_facets). New code
    // should prefer the facets:
    //   - geo_location / heading / terrain_type → context.place (WhereFacet)
    //   - robot_id                              → context.who   (WhoFacet)
    //   - mission_id / causal_chain / predicted_outcome / prediction_accurate
    //                                           → context.why   (WhyFacet)
    // For reads, use the resolved_* accessors on Experience — they return
    // facet data when present and fall back to these flat fields otherwise.
    // The flat fields stay through one release for backward compatibility,
    // then retire. Fields with no clean 5-W mapping (action_type,
    // decision_context, sensor_data, weather, lighting, …) stay flat for now.
    // ────────────────────────────────────────────────────────────────────
    /// Robot/drone identifier for multi-agent systems
    #[serde(default)]
    pub robot_id: Option<String>,

    /// Mission identifier this experience belongs to
    #[serde(default)]
    pub mission_id: Option<String>,

    /// GPS coordinates (latitude, longitude, altitude)
    #[serde(default)]
    pub geo_location: Option<[f64; 3]>,

    /// Local coordinates (x, y, z in meters)
    #[serde(default)]
    pub local_position: Option<[f32; 3]>,

    /// Heading in degrees (0-360)
    #[serde(default)]
    pub heading: Option<f32>,

    /// Action that was performed (for action-outcome learning)
    #[serde(default)]
    pub action_type: Option<String>,

    /// Reward signal for reinforcement learning (-1.0 to 1.0)
    #[serde(default)]
    pub reward: Option<f32>,

    /// Sensor readings at time of experience
    #[serde(default)]
    pub sensor_data: HashMap<String, f64>,

    // =========================================================================
    // DECISION & LEARNING FIELDS (for action-outcome learning)
    // =========================================================================
    /// Decision context: What state/conditions led to this decision?
    /// E.g., "battery_low=true, obstacle_ahead=true, weather=windy"
    #[serde(default)]
    pub decision_context: Option<HashMap<String, String>>,

    /// Action parameters: Specific parameters of the action taken
    /// E.g., {"speed": "0.5", "turn_angle": "45", "altitude_change": "-10"}
    #[serde(default)]
    pub action_params: Option<HashMap<String, String>>,

    /// Outcome type: success, failure, partial, aborted, timeout
    #[serde(default)]
    pub outcome_type: Option<String>,

    /// Outcome details: What specifically happened?
    #[serde(default)]
    pub outcome_details: Option<String>,

    /// Confidence score for this decision (0.0-1.0)
    /// How confident was the system when making this decision?
    #[serde(default)]
    pub confidence: Option<f32>,

    /// Alternative actions considered but not taken
    /// For learning "what else could have been done"
    #[serde(default)]
    pub alternatives_considered: Vec<String>,

    // =========================================================================
    // ENVIRONMENTAL CONTEXT
    // =========================================================================
    /// Weather conditions: {"wind_speed": "15", "visibility": "good", "precipitation": "none"}
    #[serde(default)]
    pub weather: Option<HashMap<String, String>>,

    /// Terrain type: indoor, outdoor, urban, rural, water, aerial
    #[serde(default)]
    pub terrain_type: Option<String>,

    /// Lighting conditions: bright, dim, dark, variable
    #[serde(default)]
    pub lighting: Option<String>,

    /// Other agents detected: [{"id": "drone_002", "distance": "50m", "type": "friendly"}]
    #[serde(default)]
    pub nearby_agents: Vec<HashMap<String, String>>,

    // =========================================================================
    // FAILURE & ANOMALY TRACKING
    // =========================================================================
    /// Is this a failure/error event?
    #[serde(default)]
    pub is_failure: bool,

    /// Is this an anomaly (unexpected sensor reading, behavior, etc.)?
    #[serde(default)]
    pub is_anomaly: bool,

    /// Severity level: info, warning, error, critical
    #[serde(default)]
    pub severity: Option<String>,

    /// Recovery action taken (if this was a failure)
    #[serde(default)]
    pub recovery_action: Option<String>,

    /// Root cause (if known)
    #[serde(default)]
    pub root_cause: Option<String>,

    // =========================================================================
    // LEARNED PATTERNS & PREDICTIONS
    // =========================================================================
    /// Pattern ID this experience matches (if recognized)
    #[serde(default)]
    pub pattern_id: Option<String>,

    /// Predicted outcome before action was taken
    #[serde(default)]
    pub predicted_outcome: Option<String>,

    /// Was the prediction correct?
    #[serde(default)]
    pub prediction_accurate: Option<bool>,

    /// Tags for quick filtering: ["obstacle", "battery", "navigation", "emergency"]
    #[serde(default)]
    pub tags: Vec<String>,

    // =========================================================================
    // TEMPORAL EXTRACTION (v4 - TEMPR approach for LoCoMo)
    // =========================================================================
    /// Extracted temporal references from content (dates mentioned in text)
    /// Used for temporal filtering in retrieval (key for multi-hop accuracy)
    /// E.g., ["2023-05-07", "2023-06-15"] for memories mentioning specific dates
    #[serde(default)]
    pub temporal_refs: Vec<String>,

    // =========================================================================
    // STRUCTURED NER & CO-OCCURRENCE (pre-extracted by handler)
    // =========================================================================
    /// Structured NER entities with type and confidence (preserves NER classification)
    /// Populated by handler during remember/upsert. Consumed by graph insertion
    /// to create entities with proper labels (Person, Organization, Location, etc.)
    #[serde(default)]
    pub ner_entities: Vec<NerEntityRecord>,

    /// Co-occurrence pairs extracted from content (sentence-level proximity)
    /// Pre-computed by handler to avoid redundant content parsing in downstream passes
    #[serde(default)]
    pub cooccurrence_pairs: Vec<(String, String)>,
}

/// What [`Experience::merge_enrichment_from`] changed. Empty means the duplicate carried
/// nothing the stored copy lacked, the common case of a retried request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EnrichmentDelta {
    /// Entity names added, in arrival order: what the memory's graph episode lacks.
    pub entities_added: Vec<String>,
    /// Tags added.
    pub tags_added: Vec<String>,
    /// Other fields that gained a value.
    pub fields_filled: Vec<&'static str>,
}

impl EnrichmentDelta {
    pub fn is_empty(&self) -> bool {
        self.entities_added.is_empty()
            && self.tags_added.is_empty()
            && self.fields_filled.is_empty()
    }
}

impl Experience {
    /// Folds the enrichment a content-identical duplicate carries into this stored experience
    /// and reports what changed.
    ///
    /// Every rule only adds, so a stale or thinner duplicate cannot damage a richer record and
    /// arrival order stops mattering:
    /// - collections are set unions, stored entries first;
    /// - `Option` fields fill only when empty: a later `None` is "not provided", and a later
    ///   `Some` never overwrites, so a merge cannot relocate a memory or restate its severity;
    /// - maps add keys the stored copy lacks, keeping its values;
    /// - `is_failure` and `is_anomaly` OR, since `false` is also "not provided";
    /// - `experience_type` is not merged: it scales the edges and activation of the existing
    ///   episode;
    /// - `content` and the embeddings are identical by construction and are not touched.
    pub fn merge_enrichment_from(&mut self, incoming: &Experience) -> EnrichmentDelta {
        fn union<T: Clone + PartialEq>(stored: &mut Vec<T>, incoming: &[T]) -> Vec<T> {
            let mut added = Vec::new();
            for item in incoming {
                if !stored.contains(item) {
                    stored.push(item.clone());
                    added.push(item.clone());
                }
            }
            added
        }

        let mut delta = EnrichmentDelta {
            entities_added: union(&mut self.entities, &incoming.entities),
            tags_added: union(&mut self.tags, &incoming.tags),
            fields_filled: Vec::new(),
        };

        macro_rules! union_field {
            ($field:ident) => {
                if !union(&mut self.$field, &incoming.$field).is_empty() {
                    delta.fields_filled.push(stringify!($field));
                }
            };
        }
        union_field!(temporal_refs);
        union_field!(outcomes);
        union_field!(alternatives_considered);
        union_field!(cooccurrence_pairs);
        union_field!(related_memories);
        union_field!(causal_chain);

        // A re-extracted span with a different confidence is the same NER record.
        let mut ner_added = false;
        for record in &incoming.ner_entities {
            if !self
                .ner_entities
                .iter()
                .any(|r| r.text == record.text && r.entity_type == record.entity_type)
            {
                self.ner_entities.push(record.clone());
                ner_added = true;
            }
        }
        if ner_added {
            delta.fields_filled.push("ner_entities");
        }

        let mut media_added = false;
        for media in &incoming.media_refs {
            if !self.media_refs.iter().any(|m| m.uri == media.uri) {
                self.media_refs.push(media.clone());
                media_added = true;
            }
        }
        if media_added {
            delta.fields_filled.push("media_refs");
        }

        macro_rules! fill_if_none {
            ($($field:ident),* $(,)?) => {
                $(
                    if self.$field.is_none() && incoming.$field.is_some() {
                        self.$field = incoming.$field.clone();
                        delta.fields_filled.push(stringify!($field));
                    }
                )*
            };
        }
        fill_if_none!(
            context,
            image_embeddings,
            audio_embeddings,
            video_embeddings,
            robot_id,
            mission_id,
            geo_location,
            local_position,
            heading,
            action_type,
            reward,
            decision_context,
            action_params,
            outcome_type,
            outcome_details,
            confidence,
            weather,
            terrain_type,
            lighting,
            severity,
            recovery_action,
            root_cause,
            pattern_id,
            predicted_outcome,
            prediction_accurate,
        );

        // No identity field to union on: taken whole, and only when the stored copy has none.
        if self.nearby_agents.is_empty() && !incoming.nearby_agents.is_empty() {
            self.nearby_agents = incoming.nearby_agents.clone();
            delta.fields_filled.push("nearby_agents");
        }

        let mut metadata_added = false;
        for (k, v) in &incoming.metadata {
            if !self.metadata.contains_key(k) {
                self.metadata.insert(k.clone(), v.clone());
                metadata_added = true;
            }
        }
        if metadata_added {
            delta.fields_filled.push("metadata");
        }

        let mut sensor_added = false;
        for (k, v) in &incoming.sensor_data {
            if !self.sensor_data.contains_key(k) {
                self.sensor_data.insert(k.clone(), *v);
                sensor_added = true;
            }
        }
        if sensor_added {
            delta.fields_filled.push("sensor_data");
        }

        if incoming.is_failure && !self.is_failure {
            self.is_failure = true;
            delta.fields_filled.push("is_failure");
        }
        if incoming.is_anomaly && !self.is_anomaly {
            self.is_anomaly = true;
            delta.fields_filled.push("is_anomaly");
        }

        if !delta.fields_filled.is_empty() {
            self.migrate_robotics_to_facets();
        }

        delta
    }
}

impl Default for Experience {
    fn default() -> Self {
        Self {
            experience_type: ExperienceType::Observation,
            content: String::new(),
            context: None,
            entities: Vec::new(),
            metadata: HashMap::new(),
            embeddings: None,
            image_embeddings: None,
            audio_embeddings: None,
            video_embeddings: None,
            media_refs: Vec::new(),
            related_memories: Vec::new(),
            causal_chain: Vec::new(),
            outcomes: Vec::new(),
            robot_id: None,
            mission_id: None,
            geo_location: None,
            local_position: None,
            heading: None,
            action_type: None,
            reward: None,
            sensor_data: HashMap::new(),
            decision_context: None,
            action_params: None,
            outcome_type: None,
            outcome_details: None,
            confidence: None,
            alternatives_considered: Vec::new(),
            weather: None,
            terrain_type: None,
            lighting: None,
            nearby_agents: Vec::new(),
            is_failure: false,
            is_anomaly: false,
            severity: None,
            recovery_action: None,
            root_cause: None,
            pattern_id: None,
            predicted_outcome: None,
            prediction_accurate: None,
            tags: Vec::new(),
            temporal_refs: Vec::new(),
            ner_entities: Vec::new(),
            cooccurrence_pairs: Vec::new(),
            embedding_degraded: false,
            embeddings_secondary: None,
            embedding_space: None,
            embedding_space_secondary: None,
            other_vectors: Vec::new(),
        }
    }
}

/// A vector with the space it is in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpaceVector {
    pub space: SpaceId,
    pub vector: Vec<f32>,
}

impl Experience {
    /// Set the primary vector together with the space it is in.
    pub fn set_primary_vector(&mut self, vector: Vec<f32>, space: SpaceId) {
        self.embeddings = Some(vector);
        self.embedding_space = Some(space);
    }

    /// Set the secondary vector together with the space it is in.
    pub fn set_secondary_vector(&mut self, vector: Vec<f32>, space: SpaceId) {
        self.embeddings_secondary = Some(vector);
        self.embedding_space_secondary = Some(space);
    }

    /// Drop the primary vector and its space.
    pub fn clear_primary_vector(&mut self) {
        self.embeddings = None;
        self.embedding_space = None;
    }

    /// Replace the content. Kept vectors describe the content they were made from, so they go.
    pub fn replace_content(&mut self, content: String) {
        self.content = content;
        self.other_vectors.clear();
    }

    /// Drop the secondary vector and its space.
    pub fn clear_secondary_vector(&mut self) {
        self.embeddings_secondary = None;
        self.embedding_space_secondary = None;
    }

    /// The space of the primary vector, `None` without one. An absent space is `assumed` at
    /// the assumed width; see [`crate::embeddings::space::resolve`].
    pub fn primary_space(&self, assumed: Option<&SpaceId>) -> Option<SpaceId> {
        self.embeddings.as_ref().map(|v| {
            crate::embeddings::space::resolve(self.embedding_space.as_ref(), v.len(), assumed)
        })
    }

    /// The space of the secondary vector, `None` without one.
    pub fn secondary_space(&self, assumed: Option<&SpaceId>) -> Option<SpaceId> {
        self.embeddings_secondary.as_ref().map(|v| {
            crate::embeddings::space::resolve(
                self.embedding_space_secondary.as_ref(),
                v.len(),
                assumed,
            )
        })
    }

    /// The vector this memory holds in `space`: a slot whose resolved space it is, else the
    /// kept vector for it. Absent slot spaces resolve against the assumptions.
    pub fn vector_in(
        &self,
        space: &SpaceId,
        primary: Option<&SpaceId>,
        secondary: Option<&SpaceId>,
    ) -> Option<&Vec<f32>> {
        if self.primary_space(primary).as_ref() == Some(space) {
            return self.embeddings.as_ref();
        }
        if self.secondary_space(secondary).as_ref() == Some(space) {
            return self.embeddings_secondary.as_ref();
        }
        self.other_vectors
            .iter()
            .find(|v| &v.space == space)
            .map(|v| &v.vector)
    }

    /// Keep `vector` as this memory's vector in `space`, replacing a kept one in the same space.
    /// A vector in a slot's own space is not duplicated here.
    pub fn keep_vector(&mut self, space: SpaceId, vector: Vec<f32>) {
        if self.embedding_space.as_ref() == Some(&space)
            || self.embedding_space_secondary.as_ref() == Some(&space)
        {
            return;
        }
        match self.other_vectors.iter_mut().find(|v| v.space == space) {
            Some(kept) => kept.vector = vector,
            None => self.other_vectors.push(SpaceVector { space, vector }),
        }
    }

    /// Keep the slots to their spaces: a slot holding a vector in another space than the one it
    /// is read in moves that vector to the kept vectors and empties. Every cosine against a
    /// slot then compares vectors of one space. The secondary slot is checked only when a
    /// secondary space is given. Returns whether anything moved.
    pub fn move_foreign_to_kept(&mut self, primary: &SpaceId, secondary: Option<&SpaceId>) -> bool {
        let mut moved = false;
        if let Some(space) = self.primary_space(Some(primary)) {
            if &space != primary {
                if let Some(vector) = self.embeddings.take() {
                    self.embedding_space = None;
                    self.keep_vector(space, vector);
                    moved = true;
                }
            }
        }
        if let Some(secondary) = secondary {
            if let Some(space) = self.secondary_space(Some(secondary)) {
                if &space != secondary {
                    if let Some(vector) = self.embeddings_secondary.take() {
                        self.embedding_space_secondary = None;
                        self.keep_vector(space, vector);
                        moved = true;
                    }
                }
            }
        }
        moved
    }

    /// Drop the kept vector in `space`. Returns whether there was one.
    pub fn forget_kept_vector(&mut self, space: &SpaceId) -> bool {
        let before = self.other_vectors.len();
        self.other_vectors.retain(|v| &v.space != space);
        self.other_vectors.len() != before
    }

    /// Record a space on every vector that has none, resolved against the assumptions.
    /// Returns whether anything was recorded.
    pub fn stamp_vector_spaces(
        &mut self,
        primary: Option<&SpaceId>,
        secondary: Option<&SpaceId>,
    ) -> bool {
        let mut stamped = false;
        if self.embedding_space.is_none() {
            if let Some(space) = self.primary_space(primary) {
                self.embedding_space = Some(space);
                stamped = true;
            }
        }
        if self.embedding_space_secondary.is_none() {
            if let Some(space) = self.secondary_space(secondary) {
                self.embedding_space_secondary = Some(space);
                stamped = true;
            }
        }
        stamped
    }
}

impl Experience {
    /// Migrate flat robotics / decision fields into the W3 facets (W3.2d).
    ///
    /// Populates `context.place` / `context.who` / `context.why` from the
    /// legacy flat fields, idempotently — only sets facet members that are
    /// currently empty or absent. Creates `context` if `None`. Does *not*
    /// mutate the flat fields; they continue to round-trip until a future
    /// release removes them.
    ///
    /// Mappings:
    /// - `geo_location` (lat, lon, alt) → `Place::Geo`
    /// - `heading` → `WhereFacet.heading`
    /// - `terrain_type` → `Place::Named { label: "terrain:<t>" }`
    /// - `robot_id` → `WhoFacet.agents` with `AgentRole::SelfAgent`
    /// - `mission_id` → `WhyFacet.goal_stack` first entry
    /// - `causal_chain` → `WhyFacet.causes` (each as `CausalKind::Caused`)
    /// - `predicted_outcome` / `prediction_accurate` → `WhyFacet.prediction`
    ///
    /// Fields with no clean 5-W mapping (action_type, decision_context,
    /// sensor_data, weather, lighting, alternatives_considered, …) stay on
    /// the flat surface for now.
    pub fn migrate_robotics_to_facets(&mut self) {
        let needs_context = self.geo_location.is_some()
            || self.local_position.is_some()
            || self.heading.is_some()
            || self.terrain_type.is_some()
            || self.robot_id.is_some()
            || self.mission_id.is_some()
            || !self.causal_chain.is_empty()
            || self.predicted_outcome.is_some()
            || self.prediction_accurate.is_some();
        if !needs_context {
            return;
        }
        let ctx = self
            .context
            .get_or_insert_with(|| crate::memory::context::ContextBuilder::new().build());

        // WHERE: geo + heading + terrain.
        if let Some([lat, lon, alt]) = self.geo_location {
            let already_geo = ctx
                .place
                .places
                .iter()
                .any(|p| matches!(p, Place::Geo { .. }));
            if !already_geo {
                ctx.place.places.push(Place::Geo {
                    lat,
                    lon,
                    alt: Some(alt),
                });
            }
        }
        if ctx.place.heading.is_none() {
            ctx.place.heading = self.heading;
        }
        if let Some(t) = &self.terrain_type {
            let label = format!("terrain:{t}");
            let already = ctx
                .place
                .places
                .iter()
                .any(|p| matches!(p, Place::Named { label: l } if l == &label));
            if !already {
                ctx.place.places.push(Place::Named { label });
            }
        }
        // local_position → Place::LocalFrame { frame: "robot", x, y, z }.
        // The legacy flat field carries no frame identifier; "robot" is the
        // convention since `local_position` historically meant the robot's
        // body frame. Orientation is left None — the flat field has no
        // pitch/roll, only heading (carried separately on WhereFacet).
        if let Some([x, y, z]) = self.local_position {
            let already_local = ctx
                .place
                .places
                .iter()
                .any(|p| matches!(p, Place::LocalFrame { frame, .. } if frame == "robot"));
            if !already_local {
                ctx.place.places.push(Place::LocalFrame {
                    frame: "robot".into(),
                    x,
                    y,
                    z,
                    orientation: None,
                });
            }
        }

        // WHO: robot_id as SelfAgent.
        if let Some(rid) = &self.robot_id {
            let already = ctx
                .who
                .agents
                .iter()
                .any(|a| a.name == *rid && a.role == AgentRole::SelfAgent);
            if !already {
                ctx.who.agents.push(AgentRef {
                    entity_id: None,
                    name: rid.clone(),
                    role: AgentRole::SelfAgent,
                });
            }
        }

        // WHY: mission goal, prediction, causal chain.
        if let Some(mid) = &self.mission_id {
            let already = ctx.why.goal_stack.iter().any(|g| g.id == *mid);
            if !already {
                ctx.why.goal_stack.push(GoalRef {
                    id: mid.clone(),
                    label: None,
                });
            }
        }
        if ctx.why.prediction.is_none()
            && (self.predicted_outcome.is_some() || self.prediction_accurate.is_some())
        {
            ctx.why.prediction = Some(Prediction {
                expected: self.predicted_outcome.clone(),
                observed: None,
                accurate: self.prediction_accurate,
            });
        }
        for cause_id in &self.causal_chain {
            let already = ctx.why.causes.iter().any(|c| c.other == *cause_id);
            if !already {
                ctx.why.causes.push(CausalLink {
                    other: cause_id.clone(),
                    relation: CausalKind::Caused,
                    confidence: 1.0,
                    inferred: false,
                });
            }
        }
    }

    /// Resolved spatial coordinates — prefers a `Place::Geo` in
    /// `context.place.places` over the legacy `geo_location` flat field.
    pub fn resolved_geo(&self) -> Option<(f64, f64, Option<f64>)> {
        if let Some(ctx) = &self.context {
            for place in &ctx.place.places {
                // Both Place::Geo (simple case) and Place::GeoFix (rich GPS
                // metadata) carry the same canonical (lat, lon, alt) triple.
                match place {
                    Place::Geo { lat, lon, alt } => return Some((*lat, *lon, *alt)),
                    Place::GeoFix { lat, lon, alt, .. } => return Some((*lat, *lon, *alt)),
                    _ => {}
                }
            }
        }
        self.geo_location
            .map(|[lat, lon, alt]| (lat, lon, Some(alt)))
    }

    /// Resolved heading — prefers `WhereFacet.heading` over the flat field.
    pub fn resolved_heading(&self) -> Option<f32> {
        self.context
            .as_ref()
            .and_then(|c| c.place.heading)
            .or(self.heading)
    }

    /// Resolved robot identifier — prefers the first `AgentRef` with
    /// `AgentRole::SelfAgent` over the legacy `robot_id` flat field.
    pub fn resolved_robot_id(&self) -> Option<&str> {
        if let Some(ctx) = &self.context {
            for agent in &ctx.who.agents {
                if agent.role == AgentRole::SelfAgent {
                    return Some(agent.name.as_str());
                }
            }
        }
        self.robot_id.as_deref()
    }

    /// Resolved mission identifier — prefers the first
    /// `WhyFacet.goal_stack` entry over the legacy `mission_id` flat field.
    pub fn resolved_mission_id(&self) -> Option<&str> {
        if let Some(ctx) = &self.context {
            if let Some(g) = ctx.why.goal_stack.first() {
                return Some(g.id.as_str());
            }
        }
        self.mission_id.as_deref()
    }

    /// Resolved local-frame position — scans `WhereFacet.places` for the
    /// first `Place::LocalFrame` and returns `(frame, x, y, z)`. Falls back
    /// to the legacy `local_position` flat field with `frame = "robot"`.
    pub fn resolved_local_position(&self) -> Option<(&str, f32, f32, f32)> {
        if let Some(ctx) = &self.context {
            for place in &ctx.place.places {
                if let Place::LocalFrame { frame, x, y, z, .. } = place {
                    return Some((frame.as_str(), *x, *y, *z));
                }
            }
        }
        self.local_position.map(|[x, y, z]| ("robot", x, y, z))
    }

    /// Resolved terrain — prefers a `Place::Named` with the `"terrain:"`
    /// prefix in `WhereFacet.places` over the legacy `terrain_type` flat
    /// field. Matches the prefix the migrator writes
    /// (`Place::Named { label: format!("terrain:{t}") }`).
    pub fn resolved_terrain_type(&self) -> Option<&str> {
        if let Some(ctx) = &self.context {
            for place in &ctx.place.places {
                if let Place::Named { label } = place {
                    if let Some(t) = label.strip_prefix("terrain:") {
                        return Some(t);
                    }
                }
            }
        }
        self.terrain_type.as_deref()
    }
}

#[cfg(test)]
mod w3_migration_tests {
    use super::*;

    #[test]
    fn migrate_populates_place_geo_from_geo_location() {
        let mut exp = Experience {
            geo_location: Some([37.7749, -122.4194, 10.0]),
            heading: Some(180.0),
            ..Default::default()
        };
        exp.migrate_robotics_to_facets();
        let ctx = exp.context.as_ref().expect("context created");
        let geo = ctx
            .place
            .places
            .iter()
            .find(|p| matches!(p, Place::Geo { .. }))
            .expect("Place::Geo present");
        if let Place::Geo { lat, lon, alt } = geo {
            assert!((lat - 37.7749).abs() < 1e-9);
            assert!((lon - (-122.4194)).abs() < 1e-9);
            assert_eq!(*alt, Some(10.0));
        }
        assert_eq!(ctx.place.heading, Some(180.0));
        // Flat fields are not mutated.
        assert!(exp.geo_location.is_some());
        assert_eq!(exp.heading, Some(180.0));
    }

    #[test]
    fn migrate_populates_who_robot_id_as_self_agent() {
        let mut exp = Experience {
            robot_id: Some("drone-007".into()),
            ..Default::default()
        };
        exp.migrate_robotics_to_facets();
        let ctx = exp.context.as_ref().unwrap();
        assert_eq!(ctx.who.agents.len(), 1);
        assert_eq!(ctx.who.agents[0].name, "drone-007");
        assert_eq!(ctx.who.agents[0].role, AgentRole::SelfAgent);
    }

    #[test]
    fn migrate_populates_why_prediction_and_causal_chain() {
        let cause = MemoryId(Uuid::new_v4());
        let mut exp = Experience {
            mission_id: Some("survey-alpha".into()),
            predicted_outcome: Some("success".into()),
            prediction_accurate: Some(true),
            causal_chain: vec![cause.clone()],
            ..Default::default()
        };
        exp.migrate_robotics_to_facets();
        let ctx = exp.context.as_ref().unwrap();
        assert_eq!(ctx.why.goal_stack[0].id, "survey-alpha");
        let pred = ctx.why.prediction.as_ref().unwrap();
        assert_eq!(pred.expected.as_deref(), Some("success"));
        assert_eq!(pred.accurate, Some(true));
        assert_eq!(ctx.why.causes.len(), 1);
        assert_eq!(ctx.why.causes[0].other, cause);
        assert_eq!(ctx.why.causes[0].relation, CausalKind::Caused);
    }

    #[test]
    fn migrate_is_idempotent() {
        let mut exp = Experience {
            geo_location: Some([1.0, 2.0, 3.0]),
            robot_id: Some("robo".into()),
            causal_chain: vec![MemoryId(Uuid::new_v4())],
            ..Default::default()
        };
        exp.migrate_robotics_to_facets();
        let first_places = exp.context.as_ref().unwrap().place.places.len();
        let first_agents = exp.context.as_ref().unwrap().who.agents.len();
        let first_causes = exp.context.as_ref().unwrap().why.causes.len();
        exp.migrate_robotics_to_facets();
        let ctx = exp.context.as_ref().unwrap();
        assert_eq!(ctx.place.places.len(), first_places);
        assert_eq!(ctx.who.agents.len(), first_agents);
        assert_eq!(ctx.why.causes.len(), first_causes);
    }

    #[test]
    fn migrate_is_no_op_when_flat_fields_empty() {
        let mut exp = Experience::default();
        exp.migrate_robotics_to_facets();
        // No context is created since nothing needed migrating.
        assert!(exp.context.is_none());
    }

    #[test]
    fn resolved_geo_prefers_facet_over_flat_field() {
        let mut exp = Experience {
            geo_location: Some([10.0, 20.0, 0.0]),
            ..Default::default()
        };
        // No context yet — falls back to flat.
        assert_eq!(exp.resolved_geo(), Some((10.0, 20.0, Some(0.0))));
        exp.migrate_robotics_to_facets();
        assert_eq!(exp.resolved_geo(), Some((10.0, 20.0, Some(0.0))));
        // Override the facet to verify it is read first.
        if let Some(ctx) = exp.context.as_mut() {
            ctx.place.places.clear();
            ctx.place.places.push(Place::Geo {
                lat: 50.0,
                lon: 60.0,
                alt: Some(70.0),
            });
        }
        assert_eq!(exp.resolved_geo(), Some((50.0, 60.0, Some(70.0))));
    }

    #[test]
    fn resolved_robot_id_prefers_facet() {
        let mut exp = Experience {
            robot_id: Some("flat-robot".into()),
            ..Default::default()
        };
        assert_eq!(exp.resolved_robot_id(), Some("flat-robot"));
        let mut ctx = crate::memory::context::ContextBuilder::new().build();
        ctx.who.agents.push(AgentRef {
            entity_id: None,
            name: "facet-robot".into(),
            role: AgentRole::SelfAgent,
        });
        exp.context = Some(ctx);
        assert_eq!(exp.resolved_robot_id(), Some("facet-robot"));
    }

    #[test]
    fn resolved_terrain_type_prefers_facet_via_terrain_prefix() {
        let mut exp = Experience {
            terrain_type: Some("flat-terrain".into()),
            ..Default::default()
        };
        // No context — falls back to flat.
        assert_eq!(exp.resolved_terrain_type(), Some("flat-terrain"));
        // Migrate populates Place::Named { label: "terrain:flat-terrain" } —
        // facet read returns the same value.
        exp.migrate_robotics_to_facets();
        assert_eq!(exp.resolved_terrain_type(), Some("flat-terrain"));
        // Override the facet with a different terrain — accessor returns it.
        if let Some(ctx) = exp.context.as_mut() {
            ctx.place.places.clear();
            ctx.place.places.push(Place::Named {
                label: "terrain:indoor".into(),
            });
        }
        assert_eq!(exp.resolved_terrain_type(), Some("indoor"));
        // A Place::Named without the "terrain:" prefix is ignored.
        if let Some(ctx) = exp.context.as_mut() {
            ctx.place.places.clear();
            ctx.place.places.push(Place::Named {
                label: "other:something".into(),
            });
        }
        assert_eq!(exp.resolved_terrain_type(), Some("flat-terrain"));
    }
}

/// Mutable metadata for memory (interior mutability)
/// Separated from immutable core data to enable zero-copy updates via Arc<Memory>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryMetadata {
    pub importance: f32,
    pub access_count: u32,
    pub last_accessed: DateTime<Utc>,
    pub temporal_relevance: f32,
    /// Activation level (spreading activation algorithm)
    /// Decays over time, boosted by access and co-activation
    /// Range: 0.0 (dormant) to 1.0 (highly active)
    pub activation: f32,
    /// Anchored memories resist decay — importance cannot fall below ANCHOR_IMPORTANCE_FLOOR.
    /// Set via the `/api/anchor` endpoint or `anchor` MCP tool.
    /// Anchored memories also skip compression.
    #[serde(default)]
    pub anchored: bool,
    /// Per-memory access timestamp history for temporal autocorrelation analysis.
    /// Capped at MAX_ACCESS_HISTORY entries (oldest evicted first).
    /// Enables rhythm detection: bursty vs steady access patterns per memory.
    #[serde(default)]
    pub access_history: Vec<DateTime<Utc>>,
    /// Elaboration quality score (0.0 = bare S-rep content, 1.0 = fully contextualized C-rep).
    /// Computed at encoding time based on RichContext field count, entity diversity,
    /// temporal specificity, emotional signal presence, and content density.
    /// Reference: Ehlers & Clark (2000) — S-rep vs C-rep distinction.
    #[serde(default)]
    pub elaboration_score: f32,
    /// Fragment demotion factor (1.0 = no demotion, FRAGMENT_DEMOTION_FLOOR = heavily demoted).
    /// Applied when a consolidated fact exists for this source fragment.
    /// Reference: Berntsen (2021) — functional constraints on involuntary memory.
    #[serde(default = "default_fragment_demotion")]
    pub fragment_demotion: f32,
    /// Bayesian-calibrated confidence: tracks retrieval correctness via
    /// alpha (helpful count) / beta (misleading count) Beta distribution.
    /// calibrated_confidence = alpha / (alpha + beta), with Bayesian
    /// weight ramp: w = min(1.0, (alpha + beta - 2) / 8)
    /// Range: 0.0 (untested or consistently misleading) to 1.0 (consistently helpful)
    #[serde(default = "default_calibrated_confidence")]
    pub calibrated_confidence: f32,
    /// Beta distribution alpha parameter (successful retrievals + prior)
    #[serde(default = "default_confidence_alpha")]
    pub confidence_alpha: f32,
    /// Beta distribution beta parameter (failed retrievals + prior)
    #[serde(default = "default_confidence_beta")]
    pub confidence_beta: f32,
}

/// Default: no demotion
fn default_fragment_demotion() -> f32 {
    1.0
}
/// Shadow buffer for reconsolidation updates during the labile window (FIX-R1).
///
/// Copy-on-write: accumulates context discovered during retrieval. Atomically
/// applied to the memory when the labile window closes (at next maintenance cycle).
/// Concurrent reads see the original memory (consistency guarantee).
///
/// Reference: Nader et al. (2000) — retrieved memories become transiently labile
/// and can be updated, weakened, or strengthened during the reconsolidation window.
#[derive(Debug, Clone)]
pub struct ReconsolidationShadow {
    /// Memory being shadowed
    pub memory_id: MemoryId,
    /// When the labile window opened (retrieval time)
    pub opened_at: DateTime<Utc>,
    /// When the labile window closes
    pub expires_at: DateTime<Utc>,
    /// Context from the retrieval query that triggered lability
    pub retrieval_context: String,
    /// Number of consecutive retrievals (for working memory detection)
    pub consecutive_retrieval_count: u32,
    /// Last retrieval timestamp (for last-writer-wins)
    pub last_retrieval_at: DateTime<Utc>,
}

/// Default: 0.5 (uninformative prior)
fn default_calibrated_confidence() -> f32 {
    0.5
}
/// Beta prior alpha=1 (uniform prior: no prior observations)
fn default_confidence_alpha() -> f32 {
    1.0
}
/// Beta prior beta=1 (uniform prior: no prior observations)
fn default_confidence_beta() -> f32 {
    1.0
}

/// Maximum number of access timestamps stored per memory.
/// Oldest entries are evicted when this limit is reached.
/// 100 timestamps is sufficient for autocorrelation analysis
/// while keeping serialization overhead under 1KB per memory.
const MAX_ACCESS_HISTORY: usize = 100;

impl MemoryMetadata {
    /// Record an access timestamp in the history ring buffer.
    /// Evicts the oldest entry when MAX_ACCESS_HISTORY is reached.
    pub fn record_access_timestamp(&mut self, ts: DateTime<Utc>) {
        if self.access_history.len() >= MAX_ACCESS_HISTORY {
            self.access_history.remove(0);
        }
        self.access_history.push(ts);
    }

    /// Boost importance based on access patterns (enterprise feature)
    pub fn boost_importance(&mut self) {
        if self.access_count > 5 {
            self.importance = (self.importance * 1.1).min(1.0);
        }
    }

    /// Update Bayesian confidence based on retrieval feedback
    ///
    /// Uses Beta distribution: alpha tracks helpful retrievals, beta tracks misleading.
    /// calibrated_confidence = alpha / (alpha + beta) with weight ramp.
    /// Weight ramp: at <2 observations the prior dominates, at 10+ observations
    /// the calibrated confidence fully replaces the prior.
    pub fn update_confidence(&mut self, helpful: bool) {
        if helpful {
            self.confidence_alpha += 1.0;
        } else {
            self.confidence_beta += 1.0;
        }

        let total_obs = self.confidence_alpha + self.confidence_beta - 2.0; // subtract prior
        let weight = (total_obs / 8.0).clamp(0.0, 1.0); // ramp: 0 at 0 obs, 1 at 8+ obs
        let bayesian = self.confidence_alpha / (self.confidence_alpha + self.confidence_beta);

        // Blend prior (0.5) with Bayesian estimate based on observation count
        self.calibrated_confidence = (1.0 - weight) * 0.5 + weight * bayesian;
    }
}

/// Entity reference - lightweight link from Memory to GraphMemory entities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityRef {
    /// UUID of the entity in GraphMemory
    pub entity_id: Uuid,
    /// Entity name for quick access without graph lookup
    pub name: String,
    /// Relationship type (e.g., "mentioned", "subject", "location")
    pub relation: String,
}

/// Memory tier in the cognitive hierarchy
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MemoryTier {
    /// Active, immediate context (Cowan's focus of attention)
    #[default]
    Working,
    /// Current task/session context
    Session,
    /// Consolidated durable memories
    LongTerm,
    /// Compressed archival storage
    Archive,
}

/// Type of change made to a memory
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChangeType {
    /// Memory was created
    Created,
    /// Content was updated
    ContentUpdated,
    /// Status/state changed (e.g., Linear issue status)
    StatusChanged,
    /// Tags/entities were modified
    TagsUpdated,
    /// Importance was adjusted
    ImportanceAdjusted,
}

/// A revision in memory history - tracks what changed and when
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRevision {
    /// Previous content before this change
    pub previous_content: String,
    /// What type of change occurred
    pub change_type: ChangeType,
    /// When the change happened
    pub changed_at: DateTime<Utc>,
    /// Optional: who/what triggered the change
    pub changed_by: Option<String>,
    /// Optional: brief description of change
    pub change_reason: Option<String>,
}

/// Stored memory with metadata
///
/// This is the UNIFIED memory kernel - the single source of truth.
/// All indices (vector, graph, temporal) are projections of this structure.
///
/// Uses Arc<Mutex<MemoryMetadata>> for interior mutability, enabling updates
/// through Arc<Memory> without cloning large embedding vectors (1.5-6KB each).
/// This eliminates 10-100x allocation overhead on hot paths (record, retrieve).
///
/// Note: Clone is manually implemented to deep-copy metadata (creating a new Arc).
/// This ensures cloned memories are fully independent.
#[derive(Debug)]
pub struct Memory {
    pub id: MemoryId,
    pub experience: Experience,

    /// What kind of record this is — memory / plan / prompt / learning (W3).
    /// One core record, several lifecycles; retrieval stays unified. Legacy
    /// and default: `RecordKind::Memory`.
    pub kind: RecordKind,

    /// WHAT facet — content with explicit gist/verbatim separation (W3.2c).
    /// During the transition `experience.content` is still the primary
    /// content; `verbatim` / `gist` are filled in by encoding/consolidation.
    /// See `docs/neuroscience-5w-memory-design.md`.
    pub what: WhatFacet,

    /// WHEN facet — encoding/event time + TCM drift vector (W3.2c).
    /// `encoded_at` mirrors `created_at` during the transition; `event_time`
    /// is the separately-encoded time the described event actually happened.
    pub when: WhenFacet,

    // Mutable metadata protected by Mutex for zero-copy updates
    metadata: Arc<parking_lot::Mutex<MemoryMetadata>>,

    pub created_at: DateTime<Utc>,
    pub compressed: bool,

    /// Forbids LOSSY compression of this record. Default TRUE: content survives unless a caller
    /// deliberately opts out. The inverse default is what destroyed a 19KB handoff — it fell
    /// through select_strategy to Hybrid, whose semantic pass replaces content with 50 words.
    /// Absent on an older serialized record means true (`default_true`), so the fail-safe
    /// direction applies to everything already in the store.
    pub persistent: bool,

    // ==========================================================================
    // COGNITIVE EXTENSIONS - Unified memory with graph awareness
    // ==========================================================================
    /// Current tier in the memory hierarchy
    /// Memories flow: Working → Session → LongTerm → Archive
    pub tier: MemoryTier,

    /// Entity references - bidirectional links to GraphMemory
    /// Populated during record() via entity extraction
    /// Enables spreading activation without graph lookup
    pub entity_refs: Vec<EntityRef>,

    /// Retrieval tracking ID - set when memory is retrieved
    /// Used for Hebbian feedback loop (reinforce_recall)
    pub last_retrieval_id: Option<Uuid>,

    // ==========================================================================
    // Multi-tenancy support for enterprise deployments
    // ==========================================================================
    pub agent_id: Option<String>,
    pub run_id: Option<String>,
    pub actor_id: Option<String>,

    // Similarity score (only populated in search results, not stored)
    pub score: Option<f32>,

    // ==========================================================================
    // External linking - enables upsert from external sources (Linear, GitHub, etc.)
    // ==========================================================================
    /// External identifier for linking to external systems
    /// Format: "{source}:{id}" e.g. "linear:SHO-39", "github:pr-123"
    /// When set, enables upsert semantics: same external_id = update existing memory
    pub external_id: Option<String>,

    /// Version counter - incremented on each update (starts at 1)
    pub version: u32,

    /// Audit history - tracks all changes to this memory
    /// Only populated for memories with external_id (mutable memories)
    /// Empty for regular immutable memories
    pub history: Vec<MemoryRevision>,

    /// Related todo IDs for bidirectional linking with todo system
    /// Populated when a todo references this memory or vice versa
    pub related_todo_ids: Vec<TodoId>,

    // ==========================================================================
    // HIERARCHY - Memory trees for structured knowledge
    // ==========================================================================
    /// Parent memory ID for hierarchical organization
    /// Enables tree structures: parent -> children
    /// Example: "71-research" -> "algebraic relationships" -> "21 × 27 ≡ -1"
    pub parent_id: Option<MemoryId>,

    // ==========================================================================
    // TEMPORAL INVALIDATION - Contradiction-driven expiry
    // ==========================================================================
    /// When set, this memory is considered expired/superseded after this timestamp.
    /// Set by conflict detection when a newer memory contradicts this one.
    /// Expired memories are filtered out early in the retrieval pipeline.
    pub valid_until: Option<DateTime<Utc>>,
}

impl Clone for Memory {
    /// Deep clone that creates independent metadata.
    /// This ensures cloned memories don't share mutable state.
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            experience: self.experience.clone(),
            kind: self.kind,
            what: self.what.clone(),
            when: self.when.clone(),
            // Deep copy: create new Arc with cloned inner data
            metadata: Arc::new(parking_lot::Mutex::new(self.metadata.lock().clone())),
            created_at: self.created_at,
            compressed: self.compressed,
            persistent: self.persistent,
            tier: self.tier,
            entity_refs: self.entity_refs.clone(),
            last_retrieval_id: self.last_retrieval_id,
            agent_id: self.agent_id.clone(),
            run_id: self.run_id.clone(),
            actor_id: self.actor_id.clone(),
            score: self.score,
            external_id: self.external_id.clone(),
            version: self.version,
            history: self.history.clone(),
            related_todo_ids: self.related_todo_ids.clone(),
            parent_id: self.parent_id.clone(),
            valid_until: self.valid_until,
        }
    }
}

impl Memory {
    /// Collect every distinct target `MemoryId` this memory points AT — the
    /// forward references that the inbound-reference reverse index inverts (R7).
    ///
    /// Harvested fields (each whose VALUE is a MemoryId reference):
    /// - `experience.related_memories` (types.rs)
    /// - `experience.causal_chain` (types.rs)
    /// - `parent_id` (types.rs)
    /// - `experience.context.why.causes[*].other` — WhyFacet CausalLink (facets.rs)
    ///
    /// NOT harvested:
    /// - `related_todo_ids` — these are `TodoId`, not `MemoryId` (types.rs:1740).
    /// - `derived_from` — the spec located this on `WhatFacet`, but it actually
    ///   lives on `LearningFacet` (facets.rs:349), which is NOT a field on
    ///   `Memory`/`Experience`/`RichContext` (unattached scaffold facet — never
    ///   populated on a stored memory). There is nothing to harvest until a
    ///   future change attaches it; revisit then.
    /// - `SemanticFact.source_memories` — SemanticFacts live in a SEPARATE store
    ///   (`SemanticFactStore`, facts.rs) with its own write path and its own id
    ///   space (FactId holders, not MemoryId holders). Indexing them here would
    ///   require a second write path into a different store and would mix two id
    ///   spaces into one index. DEFERRED to keep R7 inside the Memory-store
    ///   maintenance path. NOTE for R6 GC completeness: a memory cited only by a
    ///   SemanticFact's `source_memories` will report zero inbound refs here even
    ///   though a fact still depends on it. R6's GC must also consult fact-source
    ///   refs (or a future extension must index them) before reclaiming.
    pub fn forward_ref_targets(&self) -> Vec<MemoryId> {
        // Order-preserving de-dup so repeated references collapse to one entry.
        let mut targets: Vec<MemoryId> = Vec::new();
        let push = |id: &MemoryId, targets: &mut Vec<MemoryId>| {
            // A memory referencing itself is not a meaningful inbound edge for GC.
            if *id != self.id && !targets.contains(id) {
                targets.push(id.clone());
            }
        };

        for id in &self.experience.related_memories {
            push(id, &mut targets);
        }
        for id in &self.experience.causal_chain {
            push(id, &mut targets);
        }
        if let Some(ref parent_id) = self.parent_id {
            push(parent_id, &mut targets);
        }
        if let Some(ctx) = &self.experience.context {
            for link in &ctx.why.causes {
                push(&link.other, &mut targets);
            }
        }

        targets
    }

    /// Create new memory with given parameters
    /// If `created_at` is None, uses current time (Utc::now())
    pub fn new(
        id: MemoryId,
        experience: Experience,
        importance: f32,
        agent_id: Option<String>,
        run_id: Option<String>,
        actor_id: Option<String>,
        created_at: Option<DateTime<Utc>>,
    ) -> Self {
        let now = created_at.unwrap_or_else(Utc::now);
        Self {
            id,
            experience,
            kind: RecordKind::Memory,
            // WHAT defaults are neutral; content lives in experience.content
            // until the encoding pipeline populates verbatim/gist.
            what: WhatFacet::default(),
            // WHEN: encoded_at mirrors created_at so retrieval has a temporal
            // anchor even before the encoding pipeline fills event_time/drift.
            when: WhenFacet {
                encoded_at: Some(now),
                ..WhenFacet::default()
            },
            metadata: Arc::new(parking_lot::Mutex::new(MemoryMetadata {
                importance,
                access_count: 0,
                last_accessed: now,
                temporal_relevance: 1.0,
                activation: 1.0, // Start fully activated (just created)
                anchored: false,
                access_history: Vec::new(),
                calibrated_confidence: default_calibrated_confidence(),
                confidence_alpha: default_confidence_alpha(),
                confidence_beta: default_confidence_beta(),
                elaboration_score: 0.0,
                fragment_demotion: 1.0,
            })),
            created_at: now,
            compressed: false,
            persistent: true,
            // Cognitive extensions - initialize to defaults
            tier: MemoryTier::Working,
            entity_refs: Vec::new(),
            last_retrieval_id: None,
            // Multi-tenancy
            agent_id,
            run_id,
            actor_id,
            score: None,
            // External linking - defaults to None (immutable memory)
            external_id: None,
            version: 1,
            history: Vec::new(),
            // Todo system linking - empty by default
            related_todo_ids: Vec::new(),
            // Hierarchy - no parent by default (root memory)
            parent_id: None,
            // Temporal invalidation - not expired by default
            valid_until: None,
        }
    }

    /// Create a new memory linked to an external system (enables upsert)
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_external_id(
        id: MemoryId,
        experience: Experience,
        importance: f32,
        external_id: String,
        agent_id: Option<String>,
        run_id: Option<String>,
        actor_id: Option<String>,
        created_at: Option<DateTime<Utc>>,
    ) -> Self {
        let mut memory = Self::new(
            id, experience, importance, agent_id, run_id, actor_id, created_at,
        );
        memory.external_id = Some(external_id);
        memory
    }

    /// Create memory from legacy storage format during migration
    /// Preserves all original field values without modification
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_legacy(
        id: MemoryId,
        experience: Experience,
        importance: f32,
        access_count: u32,
        created_at: DateTime<Utc>,
        last_accessed: DateTime<Utc>,
        compressed: bool,
        tier: MemoryTier,
        entity_refs: Vec<EntityRef>,
        activation: f32,
        last_retrieval_id: Option<uuid::Uuid>,
        agent_id: Option<String>,
        run_id: Option<String>,
        actor_id: Option<String>,
        temporal_relevance: f32,
        score: Option<f32>,
        external_id: Option<String>,
        version: u32,
        history: Vec<MemoryRevision>,
        related_todo_ids: Vec<TodoId>,
    ) -> Self {
        Self {
            id,
            experience,
            metadata: Arc::new(parking_lot::Mutex::new(MemoryMetadata {
                importance,
                access_count,
                last_accessed,
                temporal_relevance,
                activation,
                anchored: false,
                access_history: Vec::new(),
                calibrated_confidence: default_calibrated_confidence(),
                confidence_alpha: default_confidence_alpha(),
                confidence_beta: default_confidence_beta(),
                elaboration_score: 0.0,
                fragment_demotion: 1.0,
            })),
            created_at,
            compressed,
            persistent: true,
            tier,
            entity_refs,
            last_retrieval_id,
            agent_id,
            run_id,
            actor_id,
            score,
            external_id,
            version,
            history,
            related_todo_ids,
            // Legacy memories predate RecordKind — all are plain memories.
            kind: RecordKind::Memory,
            // Legacy memories predate WhatFacet/WhenFacet (W3.2c). Defaults are
            // safe; encoded_at mirrors created_at so the temporal anchor exists.
            what: WhatFacet::default(),
            when: WhenFacet {
                encoded_at: Some(created_at),
                ..WhenFacet::default()
            },
            // Legacy memories don't have hierarchy - default to root
            parent_id: None,
            // Legacy memories aren't expired
            valid_until: None,
        }
    }

    /// Check if this memory has been soft-deleted (marked as forgotten)
    pub fn is_forgotten(&self) -> bool {
        self.experience
            .metadata
            .get("forgotten")
            .map(|v| v == "true")
            .unwrap_or(false)
    }

    /// Update this memory's content, pushing old content to history
    /// Returns the new version number
    pub fn update_content(
        &mut self,
        new_content: String,
        change_type: ChangeType,
        changed_by: Option<String>,
        change_reason: Option<String>,
    ) -> u32 {
        // Push current content to history
        self.history.push(MemoryRevision {
            previous_content: self.experience.content.clone(),
            change_type,
            changed_at: Utc::now(),
            changed_by,
            change_reason,
        });

        // Update content
        self.experience.replace_content(new_content);
        self.version += 1;

        self.version
    }

    /// Get the full history of this memory
    pub fn get_history(&self) -> &[MemoryRevision] {
        &self.history
    }

    /// Check if this memory has been updated (version > 1)
    pub fn has_history(&self) -> bool {
        self.version > 1
    }

    /// Add entity reference (bidirectional link to graph)
    pub fn add_entity_ref(&mut self, entity_id: Uuid, name: String, relation: String) {
        // Avoid duplicates
        if !self.entity_refs.iter().any(|r| r.entity_id == entity_id) {
            self.entity_refs.push(EntityRef {
                entity_id,
                name,
                relation,
            });
        }
    }

    /// Add a related todo ID (bidirectional link to todo system)
    pub fn add_related_todo(&mut self, todo_id: TodoId) {
        if !self.related_todo_ids.contains(&todo_id) {
            self.related_todo_ids.push(todo_id);
        }
    }

    /// Remove a related todo ID
    pub fn remove_related_todo(&mut self, todo_id: &TodoId) {
        self.related_todo_ids.retain(|id| id != todo_id);
    }

    /// Check if this memory is linked to a specific todo
    pub fn has_related_todo(&self, todo_id: &TodoId) -> bool {
        self.related_todo_ids.contains(todo_id)
    }

    /// Get entity IDs for graph operations
    pub fn entity_ids(&self) -> Vec<Uuid> {
        self.entity_refs.iter().map(|r| r.entity_id).collect()
    }

    /// Boost activation (spreading activation algorithm, thread-safe)
    pub fn activate(&self, amount: f32) {
        let mut meta = self.metadata.lock();
        meta.activation = (meta.activation + amount).min(1.0);
    }

    /// Decay activation over time (thread-safe)
    pub fn decay_activation(&self, decay_factor: f32) {
        self.metadata.lock().activation *= decay_factor;
    }

    /// Set retrieval tracking ID for Hebbian feedback
    pub fn mark_retrieved(&mut self, retrieval_id: Uuid) {
        self.last_retrieval_id = Some(retrieval_id);
        // Also record access
        self.record_access();
    }

    /// Promote to next tier
    pub fn promote(&mut self) {
        self.tier = match self.tier {
            MemoryTier::Working => MemoryTier::Session,
            MemoryTier::Session => MemoryTier::LongTerm,
            MemoryTier::LongTerm => MemoryTier::Archive,
            MemoryTier::Archive => MemoryTier::Archive, // Already at max
        };
    }

    /// Set the similarity score (used in search results)
    pub fn set_score(&mut self, score: f32) {
        self.score = Some(score);
    }

    /// Get the similarity score (only populated in search results)
    pub fn get_score(&self) -> Option<f32> {
        self.score
    }

    /// Set the anchored flag on this memory's metadata.
    /// Anchored memories resist decay — importance cannot fall below ANCHOR_IMPORTANCE_FLOOR.
    /// Anchoring lifts importance to the floor at once; releasing leaves importance where
    /// it is, to decay from there.
    pub fn set_anchored(&self, anchored: bool) {
        let mut meta = self.metadata.lock();
        meta.anchored = anchored;
        if anchored {
            meta.importance = meta.importance.max(ANCHOR_IMPORTANCE_FLOOR);
        }
    }

    /// Demote to previous tier (for decay)
    pub fn demote(&mut self) {
        self.tier = match self.tier {
            MemoryTier::Working => MemoryTier::Working, // Can't go lower
            MemoryTier::Session => MemoryTier::Working,
            MemoryTier::LongTerm => MemoryTier::Session,
            MemoryTier::Archive => MemoryTier::LongTerm,
        };
    }

    /// Get current importance (thread-safe)
    pub fn importance(&self) -> f32 {
        self.metadata.lock().importance
    }

    /// Get access count (thread-safe)
    pub fn access_count(&self) -> u32 {
        self.metadata.lock().access_count
    }

    /// Count populated context sub-fields (A2: heat-score context richness)
    ///
    /// Returns 0-10 based on how many context dimensions have non-default values.
    /// Used by the heat-score consolidation trigger to identify information-dense memories.
    pub fn context_richness(&self) -> u32 {
        let ctx = match &self.experience.context {
            Some(c) => c,
            None => return 0,
        };
        let mut count = 0u32;
        if ctx.conversation.topic.is_some() {
            count += 1;
        }
        if ctx.user.user_id.is_some() || ctx.user.name.is_some() {
            count += 1;
        }
        if ctx.project.project_id.is_some() || ctx.project.name.is_some() {
            count += 1;
        }
        if ctx.temporal.time_of_day.is_some() || ctx.temporal.session_duration_minutes.is_some() {
            count += 1;
        }
        if !ctx.semantic.concepts.is_empty() {
            count += 1;
        }
        if ctx.code.current_file.is_some() || ctx.code.current_scope.is_some() {
            count += 1;
        }
        if ctx.document.document_id.is_some() {
            count += 1;
        }
        if ctx.environment.os.is_some() {
            count += 1;
        }
        if ctx.emotional.valence != 0.0 || ctx.emotional.arousal != 0.0 {
            count += 1;
        }
        if !self.entity_refs.is_empty() {
            count += 1;
        }
        count
    }

    /// Get last accessed time (thread-safe)
    pub fn last_accessed(&self) -> DateTime<Utc> {
        self.metadata.lock().last_accessed
    }

    /// Get temporal relevance (thread-safe)
    pub fn temporal_relevance(&self) -> f32 {
        self.metadata.lock().temporal_relevance
    }

    /// Get activation level (thread-safe)
    pub fn activation(&self) -> f32 {
        self.metadata.lock().activation
    }

    /// Set activation level directly (thread-safe, clamped to [0.0, 1.0])
    ///
    /// Use cases:
    /// - Data restoration from backups
    /// - Migration from older data formats
    /// - Testing with specific activation states
    /// - Reconsolidation lability marking (FIX-R1)
    ///
    /// For normal operation, prefer `activate()` (adds) and `decay_activation()` (multiplies).
    pub fn set_activation(&self, activation: f32) {
        self.metadata.lock().activation = activation.clamp(0.0, 1.0);
    }

    /// Get elaboration quality score (thread-safe)
    pub fn elaboration_score(&self) -> f32 {
        self.metadata.lock().elaboration_score
    }

    /// Set elaboration quality score (thread-safe, clamped to [0.0, 1.0])
    pub fn set_elaboration_score(&self, score: f32) {
        self.metadata.lock().elaboration_score = score.clamp(0.0, 1.0);
    }

    /// Get fragment demotion factor (thread-safe)
    /// Returns 1.0 (no demotion) to FRAGMENT_DEMOTION_FLOOR (heavily demoted)
    pub fn fragment_demotion(&self) -> f32 {
        self.metadata.lock().fragment_demotion
    }

    /// Set fragment demotion factor (thread-safe, clamped to [FLOOR, 1.0])
    pub fn set_fragment_demotion(&self, factor: f32) {
        self.metadata.lock().fragment_demotion =
            factor.clamp(crate::constants::FRAGMENT_DEMOTION_FLOOR, 1.0);
    }

    /// Detect access pattern: bursty (working memory) vs steady (long-term retrieval).
    /// Returns burstiness coefficient of variation: >1.5 = bursty, <1.0 = steady.
    /// Reference: Berntsen (2021) — access rhythm distinguishes involuntary from voluntary.
    pub fn access_burstiness(&self) -> f32 {
        let meta = self.metadata.lock();
        if meta.access_history.len() < 3 {
            return 1.0; // insufficient data
        }
        let intervals: Vec<f64> = meta
            .access_history
            .windows(2)
            .map(|w| (w[1] - w[0]).num_seconds() as f64)
            .filter(|&i| i > 0.0)
            .collect();
        if intervals.is_empty() {
            return 1.0;
        }
        let mean = intervals.iter().sum::<f64>() / intervals.len() as f64;
        let variance =
            intervals.iter().map(|&i| (i - mean).powi(2)).sum::<f64>() / intervals.len() as f64;
        let std_dev = variance.sqrt();
        if mean > 0.0 {
            (std_dev / mean) as f32
        } else {
            1.0
        }
    }

    /// Update access metadata (zero-copy through Arc)
    pub fn update_access(&self) {
        let mut meta = self.metadata.lock();
        let now = Utc::now();
        meta.last_accessed = now;
        meta.access_count += 1;
        meta.record_access_timestamp(now);
        meta.boost_importance();
    }

    /// Set importance (thread-safe, clamped to [0.0, 1.0])
    pub fn set_importance(&self, importance: f32) {
        self.metadata.lock().importance = importance.clamp(0.0, 1.0);
    }

    #[cfg_attr(not(feature = "rocksdb"), allow(dead_code))]
    /// Set the raw access count (thread-safe).
    ///
    /// Used by the S-R6 semantic merge pass to pool evidence from the loser
    /// memory into the winner.  Not exposed on the public API surface —
    /// `pub(crate)` limits callers to within the `veld` library.
    pub(crate) fn set_access_count(&self, count: u32) {
        self.metadata.lock().access_count = count;
    }

    /// Test-only: overwrite the access-history ring buffer and `last_accessed`
    /// so a synthetic access rhythm can be exercised deterministically by the
    /// anticipatory-prefetch tick (R1).
    #[cfg(test)]
    pub fn test_set_access_history(&self, history: Vec<DateTime<Utc>>) {
        let mut meta = self.metadata.lock();
        if let Some(last) = history.last().copied() {
            meta.last_accessed = last;
        }
        meta.access_history = history;
    }

    /// Set temporal relevance (thread-safe)
    pub fn set_temporal_relevance(&self, relevance: f32) {
        self.metadata.lock().temporal_relevance = relevance;
    }

    // =========================================================================
    // ADAPTIVE LEARNING METHODS - For outcome feedback loop
    // =========================================================================

    /// Record that this memory was accessed (updates count and timestamp)
    ///
    /// Call this whenever a memory is retrieved, even if just viewed.
    /// For stronger reinforcement when memory helped a task, use `boost_importance`.
    pub fn record_access(&self) {
        let mut meta = self.metadata.lock();
        let now = Utc::now();
        meta.last_accessed = now;
        meta.access_count += 1;
        meta.record_access_timestamp(now);
    }

    /// Boost importance by a factor (for helpful memories)
    ///
    /// Uses additive boost clamped to [0.0, 1.0]:
    /// - boost of 0.05 = +5% (typical for helpful retrieval)
    /// - boost of 0.10 = +10% (very helpful, task completed successfully)
    ///
    /// Example: memory with importance 0.6 + boost 0.05 -> 0.65
    pub fn boost_importance(&self, boost: f32) {
        let mut meta = self.metadata.lock();
        meta.importance = (meta.importance + boost).clamp(0.0, 1.0);
    }

    /// Decay importance by a factor (for misleading memories)
    ///
    /// Uses multiplicative decay clamped to [IMPORTANCE_FLOOR, 1.0]:
    /// - decay of 0.10 = -10% (memory was misleading)
    /// - Never drops below IMPORTANCE_FLOOR (0.12) to allow recovery
    /// - An anchored memory never drops below ANCHOR_IMPORTANCE_FLOOR (0.5); one
    ///   already below it, anchored before the floor was enforced, is held where it
    ///   is rather than raised
    ///
    /// The floor prevents complete forgetting, mimicking the "savings effect"
    /// in human memory - relearning is faster than initial learning.
    ///
    /// Example: memory with importance 0.6 - decay 0.10 -> 0.54
    pub fn decay_importance(&self, decay: f32) {
        let mut meta = self.metadata.lock();
        let decayed = (meta.importance * (1.0 - decay)).max(IMPORTANCE_FLOOR);
        meta.importance = if meta.anchored {
            decayed.max(meta.importance.min(ANCHOR_IMPORTANCE_FLOOR))
        } else {
            decayed
        };
    }

    /// Update Bayesian confidence based on retrieval outcome
    pub fn update_confidence(&self, helpful: bool) {
        let mut meta = self.metadata.lock();
        meta.update_confidence(helpful);
    }

    /// Get calibrated confidence score
    pub fn calibrated_confidence(&self) -> f32 {
        self.metadata.lock().calibrated_confidence
    }

    /// Get total feedback observations (alpha + beta, including priors)
    pub fn confidence_observations(&self) -> f32 {
        let meta = self.metadata.lock();
        meta.confidence_alpha + meta.confidence_beta
    }

    /// Check if this memory is anchored.
    pub fn is_anchored(&self) -> bool {
        self.metadata.lock().anchored
    }

    /// Check if this memory has been temporally invalidated (superseded by contradiction).
    /// Returns true if `valid_until` is set and the expiry timestamp has passed.
    pub fn is_expired(&self) -> bool {
        self.valid_until.is_some_and(|dt| dt <= Utc::now())
    }

    /// R6 bi-temporal "as-of": was this memory valid at instant `dt`?
    /// True when it had been encoded by then (`created_at <= dt`) and had not
    /// yet been invalidated (`valid_until` is None or strictly after `dt`).
    pub fn is_valid_at(&self, dt: DateTime<Utc>) -> bool {
        self.created_at <= dt && self.valid_until.is_none_or(|v| dt < v)
    }

    /// Mark this memory as expired/superseded at the given timestamp.
    /// Called by conflict detection when a newer memory contradicts this one.
    pub fn set_valid_until(&mut self, dt: DateTime<Utc>) {
        self.valid_until = Some(dt);
    }

    /// Get all metadata snapshot (for debugging/stats)
    pub fn metadata_snapshot(&self) -> MemoryMetadata {
        self.metadata.lock().clone()
    }

    // =========================================================================
    // SALIENCE SCORING - Ebbinghaus Forgetting Curve Implementation
    // =========================================================================

    /// Calculate salience score based on Ebbinghaus forgetting curve
    ///
    /// This implements a time-based relevance decay that mimics human memory:
    /// - Memories < 7 days: Full relevance (1.0)
    /// - Memories 8-30 days: High relevance (0.7)
    /// - Memories 31-90 days: Medium relevance (0.4)
    /// - Memories 90+ days: Low relevance (0.1)
    ///
    /// The score is weighted by SALIENCE_RECENCY_WEIGHT (default 1.0) and combined
    /// with importance to produce a final salience score.
    ///
    /// Reference: Ebbinghaus (1885) "Memory: A Contribution to Experimental Psychology"
    ///
    /// # Returns
    /// A salience score between 0.0 and 1.0, where higher = more salient
    pub fn salience_score(&self) -> f32 {
        let age_days = (Utc::now() - self.created_at).num_days();

        // Calculate recency factor based on Ebbinghaus forgetting curve
        let recency_factor = if age_days <= RECENCY_FULL_DAYS {
            1.0 // Full relevance for recent memories
        } else if age_days <= RECENCY_HIGH_DAYS {
            RECENCY_HIGH_WEIGHT // High relevance (0.7)
        } else if age_days <= RECENCY_MEDIUM_DAYS {
            RECENCY_MEDIUM_WEIGHT // Medium relevance (0.4)
        } else {
            RECENCY_LOW_WEIGHT // Low relevance (0.1)
        };

        // Combine recency with importance for final salience
        // Formula: salience = (recency_weight * recency_factor + importance) / 2
        // This balances time-based decay with inherent memory importance
        let importance = self.importance();
        let weighted_recency = SALIENCE_RECENCY_WEIGHT * recency_factor;

        // Weighted average: recency contributes 60%, importance contributes 40%
        // This prioritizes recent memories but preserves important old ones
        (weighted_recency * 0.6 + importance * 0.4).clamp(0.0, 1.0)
    }

    /// Calculate salience score with access-based boost
    ///
    /// Similar to `salience_score()` but also factors in access frequency.
    /// Frequently accessed memories resist forgetting (spacing effect).
    ///
    /// # Returns
    /// A salience score between 0.0 and 1.0
    pub fn salience_score_with_access(&self) -> f32 {
        let base_salience = self.salience_score();
        let access_count = self.access_count();

        // Access boost: logarithmic growth to prevent runaway scores
        // Each access adds a diminishing boost (log2 scale)
        // 1 access: +0, 2: +0.05, 4: +0.1, 8: +0.15, 16: +0.2
        let access_boost = if access_count > 0 {
            ((access_count as f32).log2() * 0.05).min(0.3)
        } else {
            0.0
        };

        (base_salience + access_boost).clamp(0.0, 1.0)
    }

    // =========================================================================
    // HIERARCHY METHODS - For memory trees
    // =========================================================================

    /// Set the parent memory ID
    pub fn set_parent(&mut self, parent_id: Option<MemoryId>) {
        self.parent_id = parent_id;
    }

    /// Get the parent memory ID
    pub fn get_parent(&self) -> Option<&MemoryId> {
        self.parent_id.as_ref()
    }

    /// Check if this memory has a parent
    pub fn has_parent(&self) -> bool {
        self.parent_id.is_some()
    }

    /// Check if this is a root memory (no parent)
    pub fn is_root(&self) -> bool {
        self.parent_id.is_none()
    }
}

/// Tree node for memory hierarchy traversal
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryTreeNode {
    /// The memory at this node
    pub memory: Memory,
    /// Child nodes
    pub children: Vec<MemoryTreeNode>,
    /// Depth in tree (0 = root)
    pub depth: usize,
}

impl MemoryTreeNode {
    /// Create a new tree node with no children
    pub fn new(memory: Memory, depth: usize) -> Self {
        Self {
            memory,
            children: Vec::new(),
            depth,
        }
    }

    /// Add a child node
    pub fn add_child(&mut self, child: MemoryTreeNode) {
        self.children.push(child);
    }

    /// Get total count of nodes in this subtree (including self)
    pub fn total_count(&self) -> usize {
        1 + self.children.iter().map(|c| c.total_count()).sum::<usize>()
    }

    /// Format as ASCII tree
    pub fn format_tree(&self) -> String {
        let mut output = String::new();
        self.format_tree_recursive(&mut output, "", true);
        output
    }

    fn format_tree_recursive(&self, output: &mut String, prefix: &str, is_last: bool) {
        let connector = if self.depth == 0 {
            ""
        } else if is_last {
            "└── "
        } else {
            "├── "
        };

        // Truncate content for display
        let content = &self.memory.experience.content;
        let display_content = if content.len() > 60 {
            format!("{}...", &content[..content.floor_char_boundary(57)])
        } else {
            content.clone()
        };

        output.push_str(&format!("{}{}{}\n", prefix, connector, display_content));

        let child_prefix = if self.depth == 0 {
            String::new()
        } else if is_last {
            format!("{}    ", prefix)
        } else {
            format!("{}│   ", prefix)
        };

        for (i, child) in self.children.iter().enumerate() {
            let is_last_child = i == self.children.len() - 1;
            child.format_tree_recursive(output, &child_prefix, is_last_child);
        }
    }
}

/// Summary of a memory tree (for listing)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryTreeSummary {
    /// Root memory ID
    pub root_id: MemoryId,
    /// Root memory content preview
    pub root_content: String,
    /// Direct child count
    pub child_count: usize,
    /// Total descendant count (all levels)
    pub total_count: usize,
    /// Created timestamp of root
    pub created_at: DateTime<Utc>,
}

// Custom serialization for Memory to flatten the Arc<Mutex<>> field
/// Flat representation for serialization - MUST match exact field order for binary formats
/// This struct ensures symmetric serialize/deserialize with bincode
#[derive(Serialize, Deserialize)]
struct MemoryFlat {
    id: MemoryId,
    experience: Experience,
    importance: f32,
    access_count: u32,
    created_at: DateTime<Utc>,
    last_accessed: DateTime<Utc>,
    compressed: bool,
    /// Absent on records written before the flag existed => true. Never false-by-omission.
    #[serde(default = "default_true")]
    persistent: bool,
    // Cognitive extensions
    tier: MemoryTier,
    entity_refs: Vec<EntityRef>,
    activation: f32,
    last_retrieval_id: Option<Uuid>,
    // Multi-tenancy
    agent_id: Option<String>,
    run_id: Option<String>,
    actor_id: Option<String>,
    temporal_relevance: f32,
    score: Option<f32>,
    // External linking (mutable memories)
    external_id: Option<String>,
    version: u32,
    history: Vec<MemoryRevision>,
    // Todo system linking
    #[serde(default)]
    related_todo_ids: Vec<TodoId>,
    // Hierarchy
    #[serde(default)]
    parent_id: Option<MemoryId>,
    // Anchor (resists decay)
    #[serde(default)]
    anchored: bool,
    // Bayesian confidence calibration
    #[serde(default)]
    calibrated_confidence: Option<f32>,
    #[serde(default)]
    confidence_alpha: Option<f32>,
    #[serde(default)]
    confidence_beta: Option<f32>,
    // Temporal invalidation
    #[serde(default)]
    valid_until: Option<DateTime<Utc>>,
    // Access timestamp history for autocorrelation analysis
    #[serde(default)]
    access_history: Option<Vec<DateTime<Utc>>>,
    // Elaboration quality score (FIX-R2)
    #[serde(default)]
    elaboration_score: Option<f32>,
    // Fragment demotion factor (FIX-R2)
    #[serde(default)]
    fragment_demotion: Option<f32>,
    // W3 facets (W3.1 kind, W3.2c what/when) — appended at end to preserve
    // positional bincode compatibility with prior-current data. Legacy data
    // missing these fields is caught by LegacyMemoryFlatV3 in storage.rs.
    #[serde(default)]
    kind: RecordKind,
    #[serde(default)]
    what: WhatFacet,
    #[serde(default)]
    when: WhenFacet,
    // Embedding spaces. Every field appended from here on must encode its default as one zero
    // byte (an `Option`, a `Vec`, a `bool`, an integer): a record written before the field
    // existed is read by appending those zero bytes (`decode_with_trailing_defaults` in
    // storage.rs), which is exact only under that rule.
    #[serde(default)]
    embedding_space: Option<SpaceId>,
    #[serde(default)]
    embedding_space_secondary: Option<SpaceId>,
    #[serde(default)]
    other_vectors: Vec<SpaceVector>,
}

impl Serialize for Memory {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let meta = self.metadata.lock();
        // Convert to flat struct for consistent binary serialization
        let flat = MemoryFlat {
            id: self.id.clone(),
            experience: self.experience.clone(),
            importance: meta.importance,
            access_count: meta.access_count,
            created_at: self.created_at,
            last_accessed: meta.last_accessed,
            compressed: self.compressed,
            persistent: self.persistent,
            // Cognitive extensions
            tier: self.tier,
            entity_refs: self.entity_refs.clone(),
            activation: meta.activation,
            last_retrieval_id: self.last_retrieval_id,
            // Multi-tenancy
            agent_id: self.agent_id.clone(),
            run_id: self.run_id.clone(),
            actor_id: self.actor_id.clone(),
            temporal_relevance: meta.temporal_relevance,
            score: self.score,
            // External linking (mutable memories)
            external_id: self.external_id.clone(),
            version: self.version,
            history: self.history.clone(),
            // Todo system linking
            related_todo_ids: self.related_todo_ids.clone(),
            // Hierarchy
            parent_id: self.parent_id.clone(),
            // Anchor
            anchored: meta.anchored,
            // Bayesian confidence
            calibrated_confidence: Some(meta.calibrated_confidence),
            confidence_alpha: Some(meta.confidence_alpha),
            confidence_beta: Some(meta.confidence_beta),
            // Temporal invalidation
            valid_until: self.valid_until,
            // Access history
            access_history: if meta.access_history.is_empty() {
                None
            } else {
                Some(meta.access_history.clone())
            },
            // Elaboration + fragment demotion (FIX-R2)
            elaboration_score: if meta.elaboration_score != 0.0 {
                Some(meta.elaboration_score)
            } else {
                None
            },
            fragment_demotion: if meta.fragment_demotion < 1.0 {
                Some(meta.fragment_demotion)
            } else {
                None
            },
            // W3 facets — durable through bincode (W3.4)
            kind: self.kind,
            what: self.what.clone(),
            when: self.when.clone(),
            embedding_space: self.experience.embedding_space.clone(),
            embedding_space_secondary: self.experience.embedding_space_secondary.clone(),
            other_vectors: self.experience.other_vectors.clone(),
        };
        flat.serialize(serializer)
    }
}

// Custom deserialization for Memory to reconstruct Arc<Mutex<>>
impl<'de> Deserialize<'de> for Memory {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let flat = MemoryFlat::deserialize(deserializer)?;
        let mut experience = flat.experience;
        experience.embedding_space = flat.embedding_space;
        experience.embedding_space_secondary = flat.embedding_space_secondary;
        experience.other_vectors = flat.other_vectors;
        Ok(Memory {
            id: flat.id,
            experience,
            // W3 facets — restored from disk (W3.4)
            kind: flat.kind,
            what: flat.what,
            when: flat.when,
            metadata: Arc::new(parking_lot::Mutex::new(MemoryMetadata {
                importance: flat.importance,
                access_count: flat.access_count,
                last_accessed: flat.last_accessed,
                temporal_relevance: flat.temporal_relevance,
                activation: flat.activation,
                anchored: flat.anchored,
                access_history: flat.access_history.unwrap_or_default(),
                calibrated_confidence: flat
                    .calibrated_confidence
                    .unwrap_or_else(default_calibrated_confidence),
                confidence_alpha: flat
                    .confidence_alpha
                    .unwrap_or_else(default_confidence_alpha),
                confidence_beta: flat.confidence_beta.unwrap_or_else(default_confidence_beta),
                elaboration_score: flat.elaboration_score.unwrap_or(0.0),
                fragment_demotion: flat.fragment_demotion.unwrap_or(1.0),
            })),
            created_at: flat.created_at,
            compressed: flat.compressed,
            persistent: flat.persistent,
            // Cognitive extensions
            tier: flat.tier,
            entity_refs: flat.entity_refs,
            last_retrieval_id: flat.last_retrieval_id,
            // Multi-tenancy
            agent_id: flat.agent_id,
            run_id: flat.run_id,
            actor_id: flat.actor_id,
            score: flat.score,
            // External linking (mutable memories)
            external_id: flat.external_id,
            version: flat.version,
            history: flat.history,
            // Todo system linking
            related_todo_ids: flat.related_todo_ids,
            // Hierarchy
            parent_id: flat.parent_id,
            // Temporal invalidation
            valid_until: flat.valid_until,
        })
    }
}

/// Spatial filter for geo-based queries
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoFilter {
    /// Center latitude
    pub lat: f64,
    /// Center longitude
    pub lon: f64,
    /// Search radius in meters
    pub radius_meters: f64,
}

impl GeoFilter {
    pub fn new(lat: f64, lon: f64, radius_meters: f64) -> Self {
        Self {
            lat,
            lon,
            radius_meters,
        }
    }

    /// Calculate haversine distance between two points in meters
    pub fn haversine_distance(&self, other_lat: f64, other_lon: f64) -> f64 {
        const EARTH_RADIUS_METERS: f64 = 6_371_000.0;

        let lat1_rad = self.lat.to_radians();
        let lat2_rad = other_lat.to_radians();
        let delta_lat = (other_lat - self.lat).to_radians();
        let delta_lon = (other_lon - self.lon).to_radians();

        let a = (delta_lat / 2.0).sin().powi(2)
            + lat1_rad.cos() * lat2_rad.cos() * (delta_lon / 2.0).sin().powi(2);
        let c = 2.0 * a.sqrt().asin();

        EARTH_RADIUS_METERS * c
    }

    /// Check if a point is within the radius
    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        self.haversine_distance(lat, lon) <= self.radius_meters
    }
}

// ============================================================================
// Geohash utilities for efficient spatial indexing
// ============================================================================

/// Base32 character set for geohash encoding
const GEOHASH_CHARS: &[u8] = b"0123456789bcdefghjkmnpqrstuvwxyz";

/// Precision reference table (approximate cell dimensions at equator):
/// - 1 char: 5000km x 5000km
/// - 2 chars: 1250km x 625km
/// - 3 chars: 156km x 156km
/// - 4 chars: 39km x 20km
/// - 5 chars: 5km x 5km
/// - 6 chars: 1.2km x 600m
/// - 7 chars: 150m x 150m
/// - 8 chars: 38m x 19m
/// - 9 chars: 5m x 5m (warehouse aisle)
/// - 10 chars: 1.2m x 60cm (shelf location)
/// - 11 chars: 15cm x 15cm (sub-meter)
/// - 12 chars: 4cm x 2cm (high precision)
///
/// Encode latitude/longitude to geohash string
pub fn geohash_encode(lat: f64, lon: f64, precision: usize) -> String {
    let mut lat_range = (-90.0, 90.0);
    let mut lon_range = (-180.0, 180.0);
    let mut hash = String::with_capacity(precision);
    let mut bits = 0u8;
    let mut bit_count = 0;
    let mut is_lon = true;

    while hash.len() < precision {
        if is_lon {
            let mid = (lon_range.0 + lon_range.1) / 2.0;
            if lon >= mid {
                bits = (bits << 1) | 1;
                lon_range.0 = mid;
            } else {
                bits <<= 1;
                lon_range.1 = mid;
            }
        } else {
            let mid = (lat_range.0 + lat_range.1) / 2.0;
            if lat >= mid {
                bits = (bits << 1) | 1;
                lat_range.0 = mid;
            } else {
                bits <<= 1;
                lat_range.1 = mid;
            }
        }
        is_lon = !is_lon;
        bit_count += 1;

        if bit_count == 5 {
            hash.push(GEOHASH_CHARS[bits as usize] as char);
            bits = 0;
            bit_count = 0;
        }
    }

    hash
}

/// Decode geohash to bounding box (min_lat, min_lon, max_lat, max_lon)
/// Invalid characters are skipped to prevent silent data corruption
pub fn geohash_decode(hash: &str) -> (f64, f64, f64, f64) {
    let mut lat_range = (-90.0, 90.0);
    let mut lon_range = (-180.0, 180.0);
    let mut is_lon = true;

    for c in hash.chars() {
        // Skip invalid characters instead of silently using index 0
        let idx = match GEOHASH_CHARS.iter().position(|&x| x == c as u8) {
            Some(i) => i,
            None => continue, // Skip invalid characters
        };
        for i in (0..5).rev() {
            let bit = (idx >> i) & 1;
            if is_lon {
                let mid = (lon_range.0 + lon_range.1) / 2.0;
                if bit == 1 {
                    lon_range.0 = mid;
                } else {
                    lon_range.1 = mid;
                }
            } else {
                let mid = (lat_range.0 + lat_range.1) / 2.0;
                if bit == 1 {
                    lat_range.0 = mid;
                } else {
                    lat_range.1 = mid;
                }
            }
            is_lon = !is_lon;
        }
    }

    (lat_range.0, lon_range.0, lat_range.1, lon_range.1)
}

/// Get 8 neighboring geohashes (N, NE, E, SE, S, SW, W, NW)
pub fn geohash_neighbors(hash: &str) -> Vec<String> {
    if hash.is_empty() {
        return vec![];
    }

    let (min_lat, min_lon, max_lat, max_lon) = geohash_decode(hash);
    let lat_delta = max_lat - min_lat;
    let lon_delta = max_lon - min_lon;
    let center_lat = (min_lat + max_lat) / 2.0;
    let center_lon = (min_lon + max_lon) / 2.0;
    let precision = hash.len();

    let directions: [(f64, f64); 8] = [
        (1.0, 0.0),   // N
        (1.0, 1.0),   // NE
        (0.0, 1.0),   // E
        (-1.0, 1.0),  // SE
        (-1.0, 0.0),  // S
        (-1.0, -1.0), // SW
        (0.0, -1.0),  // W
        (1.0, -1.0),  // NW
    ];

    directions
        .iter()
        .map(|(lat_dir, lon_dir)| {
            let neighbor_lat = center_lat + lat_dir * lat_delta;
            let neighbor_lon = center_lon + lon_dir * lon_delta;
            geohash_encode(
                neighbor_lat.clamp(-90.0, 90.0),
                wrap_longitude(neighbor_lon),
                precision,
            )
        })
        .collect()
}

/// Wrap longitude to [-180, 180]
fn wrap_longitude(lon: f64) -> f64 {
    if lon > 180.0 {
        lon - 360.0
    } else if lon < -180.0 {
        lon + 360.0
    } else {
        lon
    }
}

/// Get optimal geohash precision for a given search radius
/// Returns precision that gives cells roughly matching the radius
pub fn geohash_precision_for_radius(radius_meters: f64) -> usize {
    // Validate input - clamp to reasonable bounds
    let radius = if !radius_meters.is_finite() || radius_meters <= 0.0 {
        1.0 // Default to 1 meter if invalid
    } else if radius_meters > 20_000_000.0 {
        20_000_000.0 // Cap at half Earth circumference
    } else {
        radius_meters
    };

    // Approximate cell sizes at equator (width in meters)
    const CELL_SIZES: [(usize, f64); 12] = [
        (1, 5_000_000.0),
        (2, 1_250_000.0),
        (3, 156_000.0),
        (4, 39_000.0),
        (5, 5_000.0),
        (6, 1_200.0),
        (7, 150.0),
        (8, 38.0),
        (9, 5.0),
        (10, 1.2),
        (11, 0.15),
        (12, 0.04),
    ];

    for (precision, cell_size) in CELL_SIZES.iter() {
        if *cell_size <= radius * 2.0 {
            return *precision;
        }
    }
    12 // Maximum precision
}

/// Get all geohash prefixes to scan for a radius search
/// Returns the center hash and its neighbors at appropriate precision
pub fn geohash_search_prefixes(lat: f64, lon: f64, radius_meters: f64) -> Vec<String> {
    // Clamp coordinates to valid ranges
    let lat = lat.clamp(-90.0, 90.0);
    // Normalize longitude to [-180, 180]
    let lon = if lon > 180.0 {
        lon - 360.0
    } else if lon < -180.0 {
        lon + 360.0
    } else {
        lon
    };

    let precision = geohash_precision_for_radius(radius_meters);
    let center = geohash_encode(lat, lon, precision);
    let mut prefixes = geohash_neighbors(&center);
    prefixes.push(center);
    prefixes
}

/// Query for retrieving memories
/// Retrieval ablation ladder: how much of the pipeline a query is allowed to
/// use. Each variant is the one before it plus one stage, so a recall delta
/// between adjacent modes is attributable to the stage that was added.
///
/// Ported from shodh-memory upstream, which drives its LoCoMo layer
/// attribution from these; the labels in `report_key` match so both projects'
/// reports are comparable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum LayerMode {
    /// Vector ANN only. Raw cosine; no graph, no BM25, no rerank, no fusion.
    VamanaOnly,
    /// + graph spreading activation.
    PlusSpreading,
    /// + BM25 lexical fusion.
    PlusBm25,
    /// + reranking (cross-encoder / ontological boost).
    PlusRerank,
    /// + fact-source prefetch and boost.
    PlusFacts,
    /// Production: everything, including scoring and Hebbian coactivation.
    #[default]
    Full,
}

impl LayerMode {
    /// Stable identifier emitted into harness reports.
    pub fn report_key(self) -> &'static str {
        match self {
            Self::VamanaOnly => "vamana_only",
            Self::PlusSpreading => "+spreading",
            Self::PlusBm25 => "+bm25",
            Self::PlusRerank => "+rerank",
            Self::PlusFacts => "+facts",
            Self::Full => "full",
        }
    }

    /// Variants in ascending pipeline coverage.
    pub const ALL: [LayerMode; 6] = [
        LayerMode::VamanaOnly,
        LayerMode::PlusSpreading,
        LayerMode::PlusBm25,
        LayerMode::PlusRerank,
        LayerMode::PlusFacts,
        LayerMode::Full,
    ];

    /// Does this mode run the given stage?
    pub fn allows(self, stage: LayerMode) -> bool {
        self >= stage
    }
}

/// Where a question is asked from: the repository the asker is working in and, when known,
/// the branch. Recall prefers memories from the same place and never hides the rest; the
/// filter is [`Query::repo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallScope {
    /// Repository slug, compared ASCII case-insensitively.
    pub repo: String,
    /// Branch the asker has checked out, compared exactly.
    pub branch: Option<String>,
}

impl RecallScope {
    /// How far a memory's recorded place agrees with this scope, in `[0, 1]`.
    ///
    /// `1.0` in the scope's repository and, when the scope names a branch, on that branch;
    /// `0.5` in the repository but on another branch or with no branch recorded; `0.0`
    /// in another repository or with no repository recorded. The half step is what
    /// separates two memories of one repository that differ only in their branch.
    pub fn agreement(&self, context: Option<&RichContext>) -> f32 {
        let Some(context) = context else {
            return 0.0;
        };
        if !context
            .repo_slug()
            .is_some_and(|slug| slug.eq_ignore_ascii_case(&self.repo))
        {
            return 0.0;
        }
        match &self.branch {
            None => 1.0,
            Some(branch) if context.repo_branch() == Some(branch.as_str()) => 1.0,
            Some(_) => 0.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Query {
    // === User Context ===
    /// User ID for per-user temporal fact lookup and personalized retrieval
    pub user_id: Option<String>,

    // === Semantic Search ===
    pub query_text: Option<String>,
    pub query_embedding: Option<Vec<f32>>,

    // === Ablation ===
    /// How much of the retrieval pipeline this query may use. None = Full.
    /// Set by the recall harness to attribute a change to one stage.
    pub layers: Option<LayerMode>,
    /// Pre-extracted entity names, so a harness can hold NER constant while
    /// varying the stages under test.
    pub ner_entities: Option<Vec<String>>,
    /// Latency-bounded recall for prompt hooks: the vector and BM25 legs only, whatever
    /// `layers` says. Spreading activation, query decomposition, cross-encoder and
    /// ontology rerank, and the fact layers are skipped; they are the stages that take a
    /// recall past a hook's budget.
    pub fast: bool,

    // === Evidence ===
    /// Who is recalling (session id, tool name, ingest id). Named on every synapse
    /// the recall strengthens; one source counts once per edge. `None` records the
    /// event as unattributed, which strengthens an edge at most once.
    pub evidence_source: Option<String>,

    // === Temporal Filters ===
    pub time_range: Option<(DateTime<Utc>, DateTime<Utc>)>,

    /// As-of point-in-time validity (R6 bi-temporal). When set, retrieval
    /// returns memories that were valid AS OF this instant (encoded by then and
    /// not yet invalidated), instead of the default "currently valid" filter.
    pub as_of: Option<DateTime<Utc>>,

    // === Content Filters ===
    pub experience_types: Option<Vec<ExperienceType>>,
    pub importance_threshold: Option<f32>,

    // === Robotics Filters ===
    /// Filter by robot/drone identifier
    pub robot_id: Option<String>,
    /// Filter by mission identifier
    pub mission_id: Option<String>,
    /// Spatial filter (geo_location within radius)
    pub geo_filter: Option<GeoFilter>,
    /// Filter by action type
    pub action_type: Option<String>,
    /// Filter by reward range (min, max) for RL-style queries
    pub reward_range: Option<(f32, f32)>,

    // === Decision & Learning Filters ===
    /// Filter by outcome type: success, failure, partial, aborted, timeout
    pub outcome_type: Option<String>,
    /// Filter for failures only
    pub failures_only: bool,
    /// Filter for anomalies only
    pub anomalies_only: bool,
    /// Filter by severity level: info, warning, error, critical
    pub severity: Option<String>,
    /// Filter by tags (any match)
    pub tags: Option<Vec<String>>,
    /// Filter by repository slug, ASCII case-insensitive. A memory with no repository does
    /// not match.
    pub repo: Option<String>,
    /// Where the question is asked from. A preference, not a filter: memories from this
    /// repository and branch are lifted by the `scope_boost` dial (Layer 5.375), and with the
    /// dial at `0` the field changes nothing.
    pub scope: Option<RecallScope>,
    /// What the caller is working on, as free text (a plan and task title, say). A field,
    /// not a filter: the graph walk conducts more strongly along edges between entities the
    /// objective names, weighed by the `objective_kappa` dial, and with the dial at `0` the
    /// field changes nothing.
    pub objective: Option<String>,
    /// Filter by pattern_id (for finding similar situations)
    pub pattern_id: Option<String>,
    /// Filter by terrain type
    pub terrain_type: Option<String>,
    /// Filter by confidence range (min, max)
    pub confidence_range: Option<(f32, f32)>,

    // === Prospective Memory Signals ===
    /// Future intention keywords/content from pending prospective tasks
    /// When set, memories matching these signals get boosted in retrieval
    /// This enables "future informs present" - pending reminders influence recall
    pub prospective_signals: Option<Vec<String>>,

    // === Episode Context (SHO-temporal) ===
    /// Episode ID for context-aware retrieval
    /// When set, memories from the same episode get a coherence boost
    /// This prevents episode bleeding where unrelated memories mix in results
    pub episode_id: Option<String>,

    // === Scoring Parameters ===
    /// Weight for recency boost in unified scoring (0.0-1.0)
    /// When None, uses hardcoded default (0.1 = 10% contribution)
    pub recency_weight: Option<f32>,

    /// Optional retrieval-time competition policy for entity-overlapping
    /// candidates. When unset, the current strongest-wins behavior is preserved.
    pub competition_mode: Option<CompetitionMode>,

    /// RRF k parameter for reciprocal rank fusion (default: 20.0)
    /// Higher k = more equal weighting across ranks
    /// Lower k = sharper discrimination favoring top-ranked results
    /// When None, uses hardcoded default (20.0)
    pub rrf_k: Option<f32>,

    /// Number of top results to rerank with cross-encoder (default: 20)
    /// Higher = more precise but slower. When None, uses config default.
    pub rerank_count: Option<usize>,

    /// Whether to include secondary Vamana index results in RRF fusion.
    /// When `true` (or `None` with secondary available), secondary 768d results
    /// are fused as a 4th RRF signal alongside graph, hybrid, and linguistic.
    /// Set to `false` to disable secondary index participation per-query.
    pub dual_index: Option<bool>,

    // === Result Control ===
    pub max_results: usize,
    pub retrieval_mode: RetrievalMode,

    // === Pagination (SHO-69) ===
    /// Offset for pagination (skip first N results)
    pub offset: usize,
}

/// Paginated search results with metadata for "load more" patterns (SHO-69)
#[derive(Debug, Clone)]
pub struct PaginatedResults<T> {
    /// The results for this page
    pub results: Vec<T>,
    /// Whether there are more results beyond this page
    pub has_more: bool,
    /// Total count of matching results (if available, may be expensive to compute)
    pub total_count: Option<usize>,
    /// The offset used for this query
    pub offset: usize,
    /// The limit used for this query
    pub limit: usize,
}

impl<T> PaginatedResults<T> {
    /// Create a new paginated result from a full result set
    pub fn from_results(all_results: Vec<T>, offset: usize, limit: usize) -> Self {
        let total_count = all_results.len();
        let end = (offset + limit).min(total_count);
        let results: Vec<T> = all_results.into_iter().skip(offset).take(limit).collect();
        let has_more = end < total_count;

        Self {
            results,
            has_more,
            total_count: Some(total_count),
            offset,
            limit,
        }
    }

    /// Create a paginated result when total count is unknown
    /// Uses limit+1 trick: request limit+1, return limit, has_more if got limit+1
    pub fn from_limited_results(mut results: Vec<T>, limit: usize, offset: usize) -> Self {
        let has_more = results.len() > limit;
        if has_more {
            results.pop(); // Remove the extra result we fetched
        }

        Self {
            results,
            has_more,
            total_count: None,
            offset,
            limit,
        }
    }
}

impl Default for Query {
    fn default() -> Self {
        Self {
            user_id: None,
            query_text: None,
            evidence_source: None,
            query_embedding: None,
            layers: None,
            ner_entities: None,
            fast: false,
            time_range: None,
            as_of: None,
            experience_types: None,
            importance_threshold: None,
            robot_id: None,
            mission_id: None,
            geo_filter: None,
            action_type: None,
            reward_range: None,
            outcome_type: None,
            failures_only: false,
            anomalies_only: false,
            severity: None,
            tags: None,
            repo: None,
            scope: None,
            objective: None,
            pattern_id: None,
            terrain_type: None,
            confidence_range: None,
            prospective_signals: None,
            episode_id: None,
            recency_weight: None,
            competition_mode: None,
            rrf_k: None,
            rerank_count: None,
            dual_index: None,
            max_results: DEFAULT_MAX_RESULTS,
            retrieval_mode: RetrievalMode::Hybrid,
            offset: 0,
        }
    }
}

impl Query {
    /// Resolve the effective competition policy for this retrieval.
    ///
    /// Defaulting to strongest-wins preserves current live behavior while still
    /// allowing explicit per-query overrides during 0.8 cleanup.
    pub fn effective_competition_mode(&self) -> CompetitionMode {
        // Competition is a Full-only stage; an ablated query must not run it.
        if !self.layer_mode().allows(LayerMode::Full) {
            return CompetitionMode::Coexist;
        }
        self.competition_mode
            .unwrap_or(CompetitionMode::ResolveStrongest)
    }

    /// The ablation rung this query runs at. None means the full pipeline.
    pub fn layer_mode(&self) -> LayerMode {
        self.layers.unwrap_or(LayerMode::Full)
    }

    /// Does this query run the given stage: its rung allows it, and a fast query keeps
    /// only the vector and BM25 legs.
    pub fn runs(&self, stage: LayerMode) -> bool {
        let skipped_when_fast = matches!(
            stage,
            LayerMode::PlusSpreading | LayerMode::PlusRerank | LayerMode::PlusFacts
        );
        self.layer_mode().allows(stage) && !(self.fast && skipped_when_fast)
    }

    /// Check if a memory matches all query filters
    ///
    /// This is the SINGLE source of truth for filtering.
    /// All memory tiers (working, session, long-term) should use this
    /// instead of implementing their own filter logic.
    ///
    /// # Arguments
    /// * `memory` - The memory to check
    ///
    /// # Returns
    /// * `true` if memory passes all filters, `false` otherwise
    pub fn matches(&self, memory: &Memory) -> bool {
        // Skip soft-deleted (forgotten) memories
        if memory.is_forgotten() {
            return false;
        }

        // Importance threshold
        if let Some(threshold) = self.importance_threshold {
            if memory.importance() < threshold {
                return false;
            }
        }

        // Experience type filter
        // By default, exclude Intention type from normal queries (prospective memory)
        // This makes reminders invisible to regular recall, surfacing only via dedicated APIs
        if let Some(types) = &self.experience_types {
            // Explicit filter: only include specified types
            if !types.iter().any(|t| {
                std::mem::discriminant(&memory.experience.experience_type)
                    == std::mem::discriminant(t)
            }) {
                return false;
            }
        } else {
            // Default filter: exclude Intention (prospective memory)
            if matches!(memory.experience.experience_type, ExperienceType::Intention) {
                return false;
            }
        }

        // Time range filter
        if let Some((start, end)) = &self.time_range {
            if memory.created_at < *start || memory.created_at > *end {
                return false;
            }
        }

        // === Robotics Filters ===

        // Robot ID filter — reads via resolved_robot_id so the W3 WhoFacet
        // (SelfAgent role) and the legacy flat field are both honored.
        if let Some(robot_id) = &self.robot_id {
            if memory.experience.resolved_robot_id() != Some(robot_id.as_str()) {
                return false;
            }
        }

        // Mission ID filter — reads via resolved_mission_id (WhyFacet goal_stack
        // first entry, or the legacy flat field).
        if let Some(mission_id) = &self.mission_id {
            if memory.experience.resolved_mission_id() != Some(mission_id.as_str()) {
                return false;
            }
        }

        // Geo filter (spatial) — reads via resolved_geo so both Place::Geo
        // (W3 WhereFacet) and the legacy flat geo_location are considered.
        if let Some(geo_filter) = &self.geo_filter {
            if let Some((lat, lon, _alt)) = memory.experience.resolved_geo() {
                if !geo_filter.contains(lat, lon) {
                    return false;
                }
            } else {
                // No spatial data on memory, and we have a geo filter = no match
                return false;
            }
        }

        // Action type filter
        if let Some(action_type) = &self.action_type {
            if memory.experience.action_type.as_ref() != Some(action_type) {
                return false;
            }
        }

        // Reward range filter
        if let Some((min_reward, max_reward)) = &self.reward_range {
            if let Some(reward) = memory.experience.reward {
                if reward < *min_reward || reward > *max_reward {
                    return false;
                }
            } else {
                // No reward on memory = no match
                return false;
            }
        }

        // === Decision & Learning Filters ===

        // Outcome type filter
        if let Some(outcome_type) = &self.outcome_type {
            if memory.experience.outcome_type.as_ref() != Some(outcome_type) {
                return false;
            }
        }

        // Failures only filter
        if self.failures_only {
            let is_failure = memory
                .experience
                .outcome_type
                .as_ref()
                .map(|o| o == "failure" || o == "failed" || o == "error")
                .unwrap_or(false);
            if !is_failure {
                return false;
            }
        }

        // Anomalies only filter
        if self.anomalies_only && !memory.experience.is_anomaly {
            return false;
        }

        // Severity filter
        if let Some(severity) = &self.severity {
            if memory.experience.severity.as_ref() != Some(severity) {
                return false;
            }
        }

        // Tags filter (any match)
        if let Some(query_tags) = &self.tags {
            let memory_tags = &memory.experience.tags;
            if memory_tags.is_empty() || !query_tags.iter().any(|qt| memory_tags.contains(qt)) {
                return false;
            }
        }

        if let Some(repo) = &self.repo {
            let memory_repo = memory
                .experience
                .context
                .as_ref()
                .and_then(RichContext::repo_slug);
            if !memory_repo.is_some_and(|slug| slug.eq_ignore_ascii_case(repo)) {
                return false;
            }
        }

        // Pattern ID filter
        if let Some(pattern_id) = &self.pattern_id {
            if memory.experience.pattern_id.as_ref() != Some(pattern_id) {
                return false;
            }
        }

        // Terrain type filter — reads via resolved_terrain_type so both the
        // W3 Place::Named "terrain:<t>" facet and the legacy flat field match.
        if let Some(terrain_type) = &self.terrain_type {
            if memory.experience.resolved_terrain_type() != Some(terrain_type.as_str()) {
                return false;
            }
        }

        // Confidence range filter
        if let Some((min_conf, max_conf)) = &self.confidence_range {
            if let Some(confidence) = memory.experience.confidence {
                if confidence < *min_conf || confidence > *max_conf {
                    return false;
                }
            } else {
                return false;
            }
        }

        true
    }

    /// Whether this query carries a caller filter that [`Self::matches`] applies, beyond the
    /// default exclusions (forgotten memories, intentions). Recall widens its candidate scan
    /// when it does, because a selective filter can discard most of a fixed-size pool.
    pub fn has_selective_filters(&self) -> bool {
        self.importance_threshold.is_some()
            || self.experience_types.is_some()
            || self.time_range.is_some()
            || self.robot_id.is_some()
            || self.mission_id.is_some()
            || self.geo_filter.is_some()
            || self.action_type.is_some()
            || self.reward_range.is_some()
            || self.outcome_type.is_some()
            || self.failures_only
            || self.anomalies_only
            || self.severity.is_some()
            || self.tags.as_ref().is_some_and(|t| !t.is_empty())
            || self.repo.is_some()
            || self.pattern_id.is_some()
            || self.terrain_type.is_some()
            || self.confidence_range.is_some()
    }

    /// Create a builder for Query
    pub fn builder() -> QueryBuilder {
        QueryBuilder::default()
    }
}

/// Builder for Query to make construction cleaner
#[derive(Default)]
pub struct QueryBuilder {
    query: Query,
}

impl QueryBuilder {
    /// Restrict the query to one rung of the ablation ladder.
    pub fn layers(mut self, mode: LayerMode) -> Self {
        self.query.layers = Some(mode);
        self
    }

    /// Supply entity names instead of letting retrieval extract them.
    pub fn ner_entities(mut self, entities: Vec<String>) -> Self {
        self.query.ner_entities = Some(entities);
        self
    }

    /// Set user ID for per-user temporal fact lookup and personalized retrieval
    pub fn user_id(mut self, id: impl Into<String>) -> Self {
        self.query.user_id = Some(id.into());
        self
    }

    pub fn query_text(mut self, text: impl Into<String>) -> Self {
        self.query.query_text = Some(text.into());
        self
    }

    pub fn importance_threshold(mut self, threshold: f32) -> Self {
        self.query.importance_threshold = Some(threshold);
        self
    }

    pub fn experience_types(mut self, types: Vec<ExperienceType>) -> Self {
        self.query.experience_types = Some(types);
        self
    }

    pub fn time_range(mut self, start: DateTime<Utc>, end: DateTime<Utc>) -> Self {
        self.query.time_range = Some((start, end));
        self
    }

    pub fn recency_weight(mut self, weight: f32) -> Self {
        self.query.recency_weight = Some(weight);
        self
    }

    pub fn competition_mode(mut self, mode: CompetitionMode) -> Self {
        self.query.competition_mode = Some(mode);
        self
    }

    pub fn max_results(mut self, max: usize) -> Self {
        self.query.max_results = max;
        self
    }

    pub fn robot_id(mut self, id: impl Into<String>) -> Self {
        self.query.robot_id = Some(id.into());
        self
    }

    pub fn mission_id(mut self, id: impl Into<String>) -> Self {
        self.query.mission_id = Some(id.into());
        self
    }

    pub fn failures_only(mut self, only: bool) -> Self {
        self.query.failures_only = only;
        self
    }

    pub fn anomalies_only(mut self, only: bool) -> Self {
        self.query.anomalies_only = only;
        self
    }

    pub fn tags(mut self, tags: Vec<String>) -> Self {
        self.query.tags = Some(tags);
        self
    }

    pub fn retrieval_mode(mut self, mode: RetrievalMode) -> Self {
        self.query.retrieval_mode = mode;
        self
    }

    /// Set offset for pagination (skip first N results)
    pub fn offset(mut self, offset: usize) -> Self {
        self.query.offset = offset;
        self
    }

    /// Set prospective memory signals (future intentions that boost related memories)
    pub fn prospective_signals(mut self, signals: Vec<String>) -> Self {
        self.query.prospective_signals = Some(signals);
        self
    }

    /// Set episode ID for context-aware retrieval
    /// Memories from the same episode get a coherence boost (prevents episode bleeding)
    pub fn episode_id(mut self, id: impl Into<String>) -> Self {
        self.query.episode_id = Some(id.into());
        self
    }

    pub fn build(self) -> Query {
        self.query
    }
}

/// Retrieval-time resolution policy for entity-overlapping candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompetitionMode {
    /// Keep all candidates and only annotate conflicts where needed.
    Coexist,
    /// Keep the most recent competing memory.
    ResolveNewest,
    /// Keep the strongest competing memory.
    ResolveStrongest,
    /// Keep both competitors but mark them for downstream inspection.
    SurfaceBoth,
}

/// Retrieval modes
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetrievalMode {
    Similarity,          // Vector similarity search
    Temporal,            // Time-based retrieval
    Causal,              // Cause-effect chains
    Associative,         // Related memories
    Hybrid,              // Combination of methods
    SpreadingActivation, // Graph spreading activation (Anderson & Pirolli 1984)
    // === Robotics-Specific Modes ===
    Spatial,       // Geo-location based retrieval
    Mission,       // Mission context retrieval
    ActionOutcome, // Reward-based learning retrieval
}

/// Criteria for forgetting memories
#[derive(Debug, Clone)]
pub enum ForgetCriteria {
    /// Delete a single memory by its ID
    ById(MemoryId),
    OlderThan(u32),     // Days
    LowImportance(f32), // Threshold
    Pattern(String),    // Regex pattern
    /// Delete memories matching ANY of these tags
    ByTags(Vec<String>),
    /// Delete memories within a date range (inclusive)
    ByDateRange {
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
    },
    /// Delete memories of a specific type
    ByType(ExperienceType),
    /// Delete ALL memories for a user (GDPR compliance - right to erasure)
    All,
}

/// Working memory - fast access, limited size
///
/// Now uses Arc<Memory> for zero-copy shared ownership.
/// Performance improvement: ~10x fewer allocations.
pub struct WorkingMemory {
    memories: HashMap<MemoryId, SharedMemory>,
    capacity: usize,
    access_order: Vec<MemoryId>,
}

impl WorkingMemory {
    pub fn new(capacity: usize) -> Self {
        Self {
            memories: HashMap::new(),
            capacity,
            access_order: Vec::new(),
        }
    }

    /// Add memory (convenience wrapper - use add_shared for zero-copy)
    #[allow(unused)] // Public API convenience method
    pub fn add(&mut self, memory: Memory) -> anyhow::Result<()> {
        self.add_shared(Arc::new(memory))
    }

    /// Add shared memory (zero-copy)
    pub fn add_shared(&mut self, memory: SharedMemory) -> anyhow::Result<()> {
        // Evict LRU if at capacity
        if self.memories.len() >= self.capacity {
            if let Some(oldest) = self.access_order.first().cloned() {
                self.memories.remove(&oldest);
                self.access_order.remove(0);
            }
        }

        let id = memory.id.clone();
        self.memories.insert(id.clone(), memory);
        self.access_order.push(id);
        Ok(())
    }

    /// Search memories (returns Arc<Memory> for zero-copy)
    ///
    /// Uses Query::matches() for filtering - SINGLE source of truth for all filter logic
    pub fn search(&self, query: &Query, limit: usize) -> anyhow::Result<Vec<SharedMemory>> {
        let mut results: Vec<SharedMemory> = self
            .memories
            .values()
            .filter(|m| query.matches(m))
            .cloned() // Arc::clone is cheap (just increments ref count)
            .collect();

        // Sort by importance and recency
        results.sort_by(|a, b| {
            b.importance()
                .total_cmp(&a.importance())
                .then(b.last_accessed().cmp(&a.last_accessed()))
        });

        results.truncate(limit);
        Ok(results)
    }

    pub fn size(&self) -> usize {
        self.memories.len()
    }

    /// Get the number of memories (alias for size())
    pub fn len(&self) -> usize {
        self.memories.len()
    }

    /// Check if the working memory is empty
    pub fn is_empty(&self) -> bool {
        self.memories.is_empty()
    }

    /// Clear all memories from working memory
    pub fn clear(&mut self) {
        self.memories.clear();
        self.access_order.clear();
    }

    pub fn contains(&self, id: &MemoryId) -> bool {
        self.memories.contains_key(id)
    }

    /// Get memory by ID (zero-copy Arc clone)
    pub fn get(&self, id: &MemoryId) -> Option<SharedMemory> {
        self.memories.get(id).map(Arc::clone)
    }

    pub fn update_access(&mut self, id: &MemoryId) -> anyhow::Result<()> {
        if let Some(shared_memory) = self.memories.get(id) {
            // ZERO-COPY: Update metadata through Arc without cloning Experience/embeddings
            shared_memory.update_access();

            // Update access order for LRU tracking
            if let Some(pos) = self.access_order.iter().position(|x| x == id) {
                self.access_order.remove(pos);
                self.access_order.push(id.clone());
            }
        }
        Ok(())
    }

    /// Get least recently used memories (zero-copy with Arc)
    pub fn get_lru(&self, count: usize) -> anyhow::Result<Vec<SharedMemory>> {
        let mut result = Vec::new();
        for id in self.access_order.iter().take(count) {
            if let Some(memory) = self.memories.get(id) {
                result.push(Arc::clone(memory)); // Cheap: just ref count increment
            }
        }
        Ok(result)
    }

    pub fn remove(&mut self, id: &MemoryId) -> anyhow::Result<()> {
        self.memories.remove(id);
        self.access_order.retain(|x| x != id);
        Ok(())
    }

    pub fn remove_older_than(&mut self, cutoff: DateTime<Utc>) -> anyhow::Result<usize> {
        let to_remove: Vec<MemoryId> = self
            .memories
            .iter()
            .filter(|(_, m)| m.created_at < cutoff)
            .map(|(id, _)| id.clone())
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            self.remove(&id)?;
        }
        Ok(count)
    }

    pub fn remove_below_importance(&mut self, threshold: f32) -> anyhow::Result<usize> {
        let to_remove: Vec<MemoryId> = self
            .memories
            .iter()
            .filter(|(_, m)| m.importance() < threshold)
            .map(|(id, _)| id.clone())
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            self.remove(&id)?;
        }
        Ok(count)
    }

    pub fn remove_matching(&mut self, regex: &regex::Regex) -> anyhow::Result<usize> {
        let to_remove: Vec<MemoryId> = self
            .memories
            .iter()
            .filter(|(_, m)| regex.is_match(&m.experience.content))
            .map(|(id, _)| id.clone())
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            self.remove(&id)?;
        }
        Ok(count)
    }

    /// Get all memories (for semantic search across all tiers)
    pub fn all_memories(&self) -> Vec<SharedMemory> {
        self.memories.values().cloned().collect()
    }
}

/// Entry in session memory - tracks size at insertion time
struct SessionMemoryEntry {
    memory: SharedMemory,
    /// Size in bytes when inserted (used for accurate size tracking)
    insertion_size: usize,
}

/// Session memory - medium-term storage
///
/// Now uses Arc<Memory> for zero-copy shared ownership.
/// Tracks insertion size separately to avoid overflow when memory is modified after insertion.
pub struct SessionMemory {
    memories: HashMap<MemoryId, SessionMemoryEntry>,
    max_size_mb: usize,
    current_size_bytes: usize,
}

impl SessionMemory {
    pub fn new(max_size_mb: usize) -> Self {
        Self {
            memories: HashMap::new(),
            max_size_mb,
            current_size_bytes: 0,
        }
    }

    /// Add memory (convenience wrapper - use add_shared for zero-copy)
    pub fn add(&mut self, memory: Memory) -> anyhow::Result<()> {
        self.add_shared(Arc::new(memory))
    }

    /// Add shared memory (zero-copy)
    pub fn add_shared(&mut self, memory: SharedMemory) -> anyhow::Result<()> {
        let memory_size =
            bincode::serde::encode_to_vec(&*memory, bincode::config::standard())?.len();

        // Check if adding would exceed limit
        if self.current_size_bytes + memory_size > self.max_size_mb * 1024 * 1024 {
            // Evict lowest importance memories until there's space
            self.evict_to_make_space(memory_size)?;
        }

        let id = memory.id.clone();
        self.memories.insert(
            id,
            SessionMemoryEntry {
                memory,
                insertion_size: memory_size,
            },
        );
        self.current_size_bytes += memory_size;
        Ok(())
    }

    fn evict_to_make_space(&mut self, needed_bytes: usize) -> anyhow::Result<()> {
        let mut sorted: Vec<(MemoryId, f32)> = self
            .memories
            .iter()
            .map(|(id, entry)| (id.clone(), entry.memory.importance()))
            .collect();

        sorted.sort_by(|a, b| a.1.total_cmp(&b.1));

        for (id, _) in sorted {
            if self.current_size_bytes + needed_bytes <= self.max_size_mb * 1024 * 1024 {
                break;
            }
            if let Some(entry) = self.memories.remove(&id) {
                // Use stored insertion_size for accurate tracking (not re-serialized size)
                self.current_size_bytes =
                    self.current_size_bytes.saturating_sub(entry.insertion_size);
            }
        }
        Ok(())
    }

    /// Search memories (returns Arc<Memory> for zero-copy)
    ///
    /// Uses Query::matches() for filtering - SINGLE source of truth for all filter logic
    pub fn search(&self, query: &Query, limit: usize) -> anyhow::Result<Vec<SharedMemory>> {
        let mut results: Vec<SharedMemory> = self
            .memories
            .values()
            .map(|entry| &entry.memory)
            .filter(|m| query.matches(m))
            .cloned() // Arc::clone is cheap
            .collect();

        results.sort_by(|a, b| b.importance().total_cmp(&a.importance()));
        results.truncate(limit);
        Ok(results)
    }

    pub fn size_mb(&self) -> usize {
        self.current_size_bytes / (1024 * 1024)
    }

    /// Get the number of memories
    pub fn len(&self) -> usize {
        self.memories.len()
    }

    /// Check if the session memory is empty
    pub fn is_empty(&self) -> bool {
        self.memories.is_empty()
    }

    /// Clear all memories from session memory
    pub fn clear(&mut self) {
        self.memories.clear();
        self.current_size_bytes = 0;
    }

    pub fn contains(&self, id: &MemoryId) -> bool {
        self.memories.contains_key(id)
    }

    /// Get memory by ID (zero-copy Arc clone)
    pub fn get(&self, id: &MemoryId) -> Option<SharedMemory> {
        self.memories.get(id).map(|entry| Arc::clone(&entry.memory))
    }

    pub fn update_access(&mut self, id: &MemoryId) -> anyhow::Result<()> {
        if let Some(entry) = self.memories.get(id) {
            // ZERO-COPY: Update metadata through Arc without cloning Experience/embeddings
            entry.memory.update_access();
        }
        Ok(())
    }

    /// Get important memories (zero-copy with Arc)
    pub fn get_important(&self, threshold: f32) -> anyhow::Result<Vec<SharedMemory>> {
        Ok(self
            .memories
            .values()
            .map(|entry| &entry.memory)
            .filter(|m| m.importance() >= threshold)
            .cloned() // Arc::clone is cheap
            .collect())
    }

    pub fn remove(&mut self, id: &MemoryId) -> anyhow::Result<()> {
        if let Some(entry) = self.memories.remove(id) {
            // Use stored insertion_size for accurate tracking (avoids overflow)
            self.current_size_bytes = self.current_size_bytes.saturating_sub(entry.insertion_size);
        }
        Ok(())
    }

    pub fn remove_older_than(&mut self, cutoff: DateTime<Utc>) -> anyhow::Result<usize> {
        let to_remove: Vec<MemoryId> = self
            .memories
            .iter()
            .filter(|(_, entry)| entry.memory.created_at < cutoff)
            .map(|(id, _)| id.clone())
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            self.remove(&id)?;
        }
        Ok(count)
    }

    pub fn remove_below_importance(&mut self, threshold: f32) -> anyhow::Result<usize> {
        let to_remove: Vec<MemoryId> = self
            .memories
            .iter()
            .filter(|(_, entry)| entry.memory.importance() < threshold)
            .map(|(id, _)| id.clone())
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            self.remove(&id)?;
        }
        Ok(count)
    }

    pub fn remove_matching(&mut self, regex: &regex::Regex) -> anyhow::Result<usize> {
        let to_remove: Vec<MemoryId> = self
            .memories
            .iter()
            .filter(|(_, entry)| regex.is_match(&entry.memory.experience.content))
            .map(|(id, _)| id.clone())
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            self.remove(&id)?;
        }
        Ok(count)
    }

    /// Iterate over all memories for access statistics
    pub fn iter(&self) -> impl Iterator<Item = (&MemoryId, &SharedMemory)> {
        self.memories.iter().map(|(id, entry)| (id, &entry.memory))
    }

    /// Get all memories (for semantic search across all tiers)
    pub fn all_memories(&self) -> Vec<SharedMemory> {
        self.memories
            .values()
            .map(|entry| entry.memory.clone())
            .collect()
    }
}

/// Memory statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    pub total_memories: usize,
    pub working_memory_count: usize,
    pub session_memory_count: usize,
    pub long_term_memory_count: usize,
    pub vector_index_count: usize,
    pub compressed_count: usize,
    pub promotions_to_session: usize,
    pub promotions_to_longterm: usize,
    pub total_retrievals: usize,
    pub average_importance: f32,
    /// Knowledge graph entity count
    #[serde(default)]
    pub graph_nodes: usize,
    /// Knowledge graph relationship count
    #[serde(default)]
    pub graph_edges: usize,
}

/// Report from index integrity verification
///
/// Used to diagnose vector index gaps where memories are stored in RocksDB
/// but missing from the vector index (orphaned memories).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexIntegrityReport {
    /// Total memories in RocksDB storage
    pub total_storage: usize,
    /// Total memories in vector index
    pub total_indexed: usize,
    /// Number of orphaned memories (storage - indexed)
    pub orphaned_count: usize,
    /// First 100 orphaned memory IDs for debugging
    pub orphaned_ids: Vec<MemoryId>,
    /// Whether the index is healthy (no orphans)
    pub is_healthy: bool,
    /// Compat alias for `is_healthy` (Cloudflare Worker clients use `healthy`)
    #[serde(default, skip_deserializing)]
    pub healthy: bool,
}

/// Retrieval statistics for SHO-26 associative retrieval (debugging/observability)
///
/// Returned with recall responses to expose the hybrid scoring internals.
/// Helps users understand why certain memories were retrieved and tune parameters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RetrievalStats {
    /// Mode used for this retrieval (semantic, associative, hybrid)
    pub mode: String,

    /// Number of memories retrieved via semantic similarity
    pub semantic_candidates: usize,

    /// Number of memories retrieved via graph traversal
    pub graph_candidates: usize,

    /// Graph density (edges per memory) - determines graph weight
    pub graph_density: f32,

    /// Actual graph weight used (density-dependent: 0.1 to 0.5)
    pub graph_weight: f32,

    /// Actual semantic weight used (1.0 - graph_weight - linguistic_weight)
    pub semantic_weight: f32,

    /// Linguistic weight used (fixed at 0.15)
    pub linguistic_weight: f32,

    /// Number of graph hops performed in spreading activation
    pub graph_hops: usize,

    /// Number of unique entities activated during graph traversal
    pub entities_activated: usize,

    /// Average salience boost applied to initial activations (0.0 if no entities)
    /// Tracks ACT-R inspired salience weighting effectiveness
    pub avg_salience_boost: f32,

    /// Total time spent on retrieval (microseconds)
    pub retrieval_time_us: u64,

    /// Time spent on embedding generation (microseconds)
    pub embedding_time_us: u64,

    /// Time spent on graph traversal (microseconds)
    pub graph_time_us: u64,

    /// Weight profile that was used: density, query_type:*, or default.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub weight_profile: String,

    /// Average percentage of final score contributed by semantic signal (0.0-1.0).
    #[serde(default)]
    pub semantic_variance_pct: f32,

    /// Average percentage of final score contributed by graph signal (0.0-1.0).
    #[serde(default)]
    pub graph_variance_pct: f32,

    /// Average percentage of final score contributed by linguistic signal (0.0-1.0).
    #[serde(default)]
    pub linguistic_variance_pct: f32,

    /// Number of suppressor events detected during reranking/competition.
    #[serde(default)]
    pub suppressor_count: usize,

    /// Edge UUIDs traversed during spreading activation (for Hebbian strengthening)
    /// Not serialized - internal use only for wiring strengthening calls
    #[serde(skip)]
    pub traversed_edges: Vec<uuid::Uuid>,

    /// Path-credit edges: (edge_uuid, activation_contribution) pairs collected
    /// during spreading activation.  Contributions are raw (not yet normalised);
    /// call `GraphMemory::apply_path_credit` to normalise and strengthen.
    /// Not serialized - internal use only.
    #[serde(skip)]
    pub path_credit_edges: Vec<(uuid::Uuid, f32)>,

    // === FIX-03: Interference notification ===
    /// Whether interference was detected during this retrieval
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub interference_detected: bool,

    /// Memory IDs that triggered interference (retroactive or proactive)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interference_events: Vec<InterferenceEvent>,

    // === FIX-08: Retrieval mode recommendation ===
    /// Recommended retrieval mode based on query analysis and graph state
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_mode: Option<String>,

    /// Rationale for the mode recommendation
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_rationale: Option<String>,

    // === FIX-09: Entity resolution feedback ===
    /// Entity lookup results: which query entities were found/not found in graph
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entity_resolution: Vec<EntityResolution>,
}

/// Interference event reported in retrieval stats (FIX-03)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterferenceEvent {
    /// Memory ID that was affected
    pub affected_memory_id: String,
    /// Memory ID that caused the interference
    pub interfering_memory_id: String,
    /// Cosine similarity between the two memories
    pub similarity: f32,
    /// Amount of importance decay applied
    pub decay_applied: f32,
    /// Type: "retroactive" or "proactive"
    pub interference_type: String,
}

/// Entity resolution result for retrieval feedback (FIX-09)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityResolution {
    /// Entity name from the query
    pub name: String,
    /// Whether the entity was found in the graph
    pub status: String, // "found", "not_found", "merged"
    /// UUID of the resolved entity (if found)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_to: Option<String>,
}

// =============================================================================
// PROSPECTIVE MEMORY - Future intentions and reminders (SHO-116)
// =============================================================================

/// Unique identifier for prospective tasks (reminders)
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProspectiveTaskId(pub Uuid);

impl ProspectiveTaskId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for ProspectiveTaskId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for ProspectiveTaskId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Trigger condition for prospective tasks
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProspectiveTrigger {
    /// Trigger at a specific time
    AtTime { at: DateTime<Utc> },
    /// Trigger after a duration from creation
    AfterDuration {
        seconds: u64,
        #[serde(default = "Utc::now")]
        from: DateTime<Utc>,
    },
    /// Trigger when context matches keywords or semantic similarity
    OnContext {
        keywords: Vec<String>,
        #[serde(default = "default_context_threshold")]
        threshold: f32,
    },
}

fn default_context_threshold() -> f32 {
    0.7
}

impl ProspectiveTrigger {
    /// Check if a time-based trigger is due
    pub fn is_due(&self) -> bool {
        let now = Utc::now();
        match self {
            ProspectiveTrigger::AtTime { at } => now >= *at,
            ProspectiveTrigger::AfterDuration { seconds, from } => {
                let due_at = *from + chrono::Duration::seconds(*seconds as i64);
                now >= due_at
            }
            ProspectiveTrigger::OnContext { .. } => false, // Context triggers are checked separately
        }
    }

    /// Get the due time for time-based triggers
    pub fn due_at(&self) -> Option<DateTime<Utc>> {
        match self {
            ProspectiveTrigger::AtTime { at } => Some(*at),
            ProspectiveTrigger::AfterDuration { seconds, from } => {
                Some(*from + chrono::Duration::seconds(*seconds as i64))
            }
            ProspectiveTrigger::OnContext { .. } => None,
        }
    }

    /// Check if this is a context-based trigger
    pub fn is_context_trigger(&self) -> bool {
        matches!(self, ProspectiveTrigger::OnContext { .. })
    }

    /// Check if context matches this trigger's keywords
    pub fn matches_context(&self, context: &str) -> bool {
        match self {
            ProspectiveTrigger::OnContext { keywords, .. } => {
                let context_lower = context.to_lowercase();
                keywords
                    .iter()
                    .any(|kw| context_lower.contains(&kw.to_lowercase()))
            }
            _ => false,
        }
    }
}

/// Status of a prospective task
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum ProspectiveTaskStatus {
    /// Waiting for trigger condition
    #[default]
    Pending,
    /// Trigger condition met, shown to user
    Triggered,
    /// User acknowledged/dismissed
    Dismissed,
    /// Task expired without being triggered (optional cleanup)
    Expired,
}

/// A prospective memory task (reminder/intention)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProspectiveTask {
    /// Unique identifier
    pub id: ProspectiveTaskId,

    /// User who created this task
    pub user_id: String,

    /// What to remember/remind about
    pub content: String,

    /// When/how to trigger this reminder
    pub trigger: ProspectiveTrigger,

    /// Current status
    #[serde(default)]
    pub status: ProspectiveTaskStatus,

    /// When the task was created
    pub created_at: DateTime<Utc>,

    /// When the trigger condition was met (if triggered)
    pub triggered_at: Option<DateTime<Utc>>,

    /// When the user dismissed the reminder
    pub dismissed_at: Option<DateTime<Utc>>,

    /// Optional tags for categorization
    #[serde(default)]
    pub tags: Vec<String>,

    /// Optional priority (1-5, higher = more important)
    #[serde(default = "default_priority")]
    pub priority: u8,

    /// Vector embedding for semantic search and context matching (MiniLM-L6-v2, 384 dimensions)
    /// Used for semantic similarity matching on context triggers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,

    /// Related memory IDs for bidirectional linking
    #[serde(default)]
    pub related_memory_ids: Vec<MemoryId>,
}

fn default_priority() -> u8 {
    3
}

impl ProspectiveTask {
    /// Create a new prospective task
    pub fn new(user_id: String, content: String, trigger: ProspectiveTrigger) -> Self {
        Self {
            id: ProspectiveTaskId::new(),
            user_id,
            content,
            trigger,
            status: ProspectiveTaskStatus::Pending,
            created_at: Utc::now(),
            triggered_at: None,
            dismissed_at: None,
            tags: Vec::new(),
            priority: default_priority(),
            embedding: None,
            related_memory_ids: Vec::new(),
        }
    }

    /// Check if this task is due (for time-based triggers)
    pub fn is_due(&self) -> bool {
        self.status == ProspectiveTaskStatus::Pending && self.trigger.is_due()
    }

    /// Mark as triggered
    pub fn mark_triggered(&mut self) {
        self.status = ProspectiveTaskStatus::Triggered;
        self.triggered_at = Some(Utc::now());
    }

    /// Mark as dismissed
    pub fn mark_dismissed(&mut self) {
        self.status = ProspectiveTaskStatus::Dismissed;
        self.dismissed_at = Some(Utc::now());
    }

    /// Get overdue duration in seconds (if time-based and overdue)
    pub fn overdue_seconds(&self) -> Option<i64> {
        if let Some(due_at) = self.trigger.due_at() {
            let now = Utc::now();
            if now > due_at {
                return Some((now - due_at).num_seconds());
            }
        }
        None
    }
}

// =============================================================================
// TODO/GTD SYSTEM TYPES (Linear-style)
// =============================================================================

/// Unique identifier for todos
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TodoId(pub Uuid);

impl TodoId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    /// Get short ID format (SHO-xxxx)
    pub fn short(&self) -> String {
        format!("SHO-{}", &self.0.to_string()[..4])
    }
}

impl Default for TodoId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for TodoId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.short())
    }
}

/// Unique identifier for projects
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProjectId(pub Uuid);

impl ProjectId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for ProjectId {
    fn default() -> Self {
        Self::new()
    }
}

/// Todo status (Linear-style workflow)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    /// ◌ Not started, someday/maybe
    Backlog,
    /// ○ Ready to do
    #[default]
    Todo,
    /// ◐ Actively working on
    InProgress,
    /// ⊘ Waiting for someone/something
    Blocked,
    /// ● Completed
    Done,
    /// ⊗ Won't do
    Cancelled,
}

impl TodoStatus {
    /// Get the status icon (Linear-style)
    pub fn icon(&self) -> &'static str {
        match self {
            TodoStatus::Backlog => "◌",
            TodoStatus::Todo => "○",
            TodoStatus::InProgress => "◐",
            TodoStatus::Blocked => "⊘",
            TodoStatus::Done => "●",
            TodoStatus::Cancelled => "⊗",
        }
    }

    /// Parse from string (case-insensitive)
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "backlog" | "someday" | "maybe" => Some(TodoStatus::Backlog),
            "todo" | "next" | "ready" => Some(TodoStatus::Todo),
            "in_progress" | "inprogress" | "active" | "doing" => Some(TodoStatus::InProgress),
            "blocked" | "waiting" | "waiting_for" => Some(TodoStatus::Blocked),
            "done" | "completed" | "complete" => Some(TodoStatus::Done),
            "cancelled" | "canceled" | "wont_do" => Some(TodoStatus::Cancelled),
            _ => None,
        }
    }
}

/// Todo priority (Linear-style)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TodoPriority {
    /// !!! Urgent (P1)
    Urgent,
    /// !! High (P2)
    High,
    /// ! Medium (P3) - default
    #[default]
    Medium,
    /// (none) Low (P4)
    Low,
    /// No priority set
    None,
}

impl TodoPriority {
    /// Get priority indicator (Linear-style)
    pub fn indicator(&self) -> &'static str {
        match self {
            TodoPriority::Urgent => "!!!",
            TodoPriority::High => "!!",
            TodoPriority::Medium => "!",
            TodoPriority::Low => "",
            TodoPriority::None => "",
        }
    }

    /// Get numeric value (1=urgent, 4=low, 5=none)
    pub fn value(&self) -> u8 {
        match self {
            TodoPriority::Urgent => 1,
            TodoPriority::High => 2,
            TodoPriority::Medium => 3,
            TodoPriority::Low => 4,
            TodoPriority::None => 5,
        }
    }

    /// Parse from string (case-insensitive)
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "urgent" | "p1" | "1" | "!!!" => Some(TodoPriority::Urgent),
            "high" | "p2" | "2" | "!!" => Some(TodoPriority::High),
            "medium" | "p3" | "3" | "!" => Some(TodoPriority::Medium),
            "low" | "p4" | "4" => Some(TodoPriority::Low),
            "none" | "no_priority" | "" => Some(TodoPriority::None),
            _ => None,
        }
    }
}

/// Recurrence pattern for repeating todos
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Recurrence {
    /// Every day
    Daily,
    /// Specific days of week (0=Sun, 6=Sat)
    Weekly { days: Vec<u8> },
    /// Specific day of month (1-31)
    Monthly { day: u8 },
    /// Every N days
    EveryNDays { n: u32 },
}

impl Recurrence {
    /// Calculate the next due date from a given date
    pub fn next_occurrence(&self, from: DateTime<Utc>) -> DateTime<Utc> {
        use chrono::{Datelike, Duration};

        match self {
            Recurrence::Daily => from + Duration::days(1),
            Recurrence::Weekly { days } => {
                if days.is_empty() {
                    return from + Duration::weeks(1);
                }
                let current_dow = from.weekday().num_days_from_sunday() as u8;
                // Find next day in the list
                let next_day = days
                    .iter()
                    .find(|&&d| d > current_dow)
                    .copied()
                    .unwrap_or(days[0]);

                let days_until = if next_day > current_dow {
                    (next_day - current_dow) as i64
                } else {
                    (7 - current_dow + next_day) as i64
                };
                from + Duration::days(days_until)
            }
            Recurrence::Monthly { day } => {
                let target_day = (*day).min(28) as u32; // Cap at 28 to avoid month overflow
                let mut next = from;
                // Move to next month if we're past the target day
                if from.day() >= target_day {
                    next = from + Duration::days(32); // Jump to next month
                }
                // Set to target day
                next.with_day(target_day).unwrap_or(next)
            }
            Recurrence::EveryNDays { n } => from + Duration::days(*n as i64),
        }
    }
}

/// Unique identifier for todo comments
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TodoCommentId(pub Uuid);

impl TodoCommentId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for TodoCommentId {
    fn default() -> Self {
        Self::new()
    }
}

/// A comment/activity on a todo item
/// Used to track progress, notes, and actions taken
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TodoComment {
    /// Unique identifier
    pub id: TodoCommentId,

    /// The todo this comment belongs to
    pub todo_id: TodoId,

    /// Author of the comment (user_id or system)
    pub author: String,

    /// Comment content (supports markdown)
    pub content: String,

    /// Type of activity/comment
    #[serde(default)]
    pub comment_type: TodoCommentType,

    /// When the comment was created
    pub created_at: DateTime<Utc>,

    /// When the comment was last edited (if ever)
    pub updated_at: Option<DateTime<Utc>>,
}

impl TodoComment {
    /// Create a new comment
    pub fn new(todo_id: TodoId, author: String, content: String) -> Self {
        Self {
            id: TodoCommentId::new(),
            todo_id,
            author,
            content,
            comment_type: TodoCommentType::Comment,
            created_at: Utc::now(),
            updated_at: None,
        }
    }

    /// Create a system activity comment
    pub fn system_activity(todo_id: TodoId, content: String) -> Self {
        Self {
            id: TodoCommentId::new(),
            todo_id,
            author: "system".to_string(),
            content,
            comment_type: TodoCommentType::Activity,
            created_at: Utc::now(),
            updated_at: None,
        }
    }
}

/// Type of todo comment
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TodoCommentType {
    /// User comment
    #[default]
    Comment,
    /// System-generated activity (status change, assignment, etc.)
    Activity,
    /// Progress update
    Progress,
    /// Resolution/fix description
    Resolution,
}

/// A GTD-style todo item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Todo {
    /// Unique identifier
    pub id: TodoId,

    /// Sequential number within project (BOLT-1, MEM-2, etc.)
    #[serde(default)]
    pub seq_num: u32,

    /// Cached project prefix for display (e.g., "BOLT", "MEM")
    /// Set when todo is created with a project
    #[serde(default)]
    pub project_prefix: Option<String>,

    /// Compat alias for `project_prefix` (Cloudflare Worker clients use `project`)
    #[serde(default, skip_deserializing)]
    pub project: Option<String>,

    /// User who owns this todo
    pub user_id: String,

    /// What needs to be done
    pub content: String,

    /// Current status (Linear-style workflow)
    #[serde(default)]
    pub status: TodoStatus,

    /// Priority level
    #[serde(default)]
    pub priority: TodoPriority,

    /// Associated project (optional)
    pub project_id: Option<ProjectId>,

    /// Parent todo for subtasks
    pub parent_id: Option<TodoId>,

    /// GTD contexts (@computer, @phone, @errands, etc.)
    #[serde(default)]
    pub contexts: Vec<String>,

    /// Tags for categorization
    #[serde(default)]
    pub tags: Vec<String>,

    /// External ID for linking to external systems (e.g., "todoist:123", "linear:SHO-39")
    /// Used for two-way sync with external todo/task management systems
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_id: Option<String>,

    /// Due date/time (optional)
    pub due_date: Option<DateTime<Utc>>,

    /// Recurrence pattern (optional)
    pub recurrence: Option<Recurrence>,

    /// Who/what this is blocked on (when status=Blocked)
    pub blocked_on: Option<String>,

    /// Additional notes
    pub notes: Option<String>,

    /// When created
    pub created_at: DateTime<Utc>,

    /// When last modified
    pub updated_at: DateTime<Utc>,

    /// When completed (if Done)
    pub completed_at: Option<DateTime<Utc>>,

    /// Manual sort order within status group (lower = higher in list)
    #[serde(default)]
    pub sort_order: i32,

    /// Comments and activity history for this todo
    #[serde(default)]
    pub comments: Vec<TodoComment>,

    /// Vector embedding for semantic search (MiniLM-L6-v2, 384 dimensions)
    /// Computed from content + notes + tags for similarity matching
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,

    /// Related memory IDs for bidirectional linking
    /// Memories that are semantically or explicitly linked to this todo
    #[serde(default)]
    pub related_memory_ids: Vec<MemoryId>,

    /// Structured dependencies: this todo cannot start until all listed todos are Done.
    /// Replaces freeform `blocked_on` for machine-readable dependency tracking.
    #[serde(default)]
    pub depends_on: Vec<TodoId>,
}

impl Todo {
    /// Create a new todo
    pub fn new(user_id: String, content: String) -> Self {
        let now = Utc::now();
        Self {
            id: TodoId::new(),
            seq_num: 0,           // Will be assigned by TodoStore on creation
            project_prefix: None, // Will be set by TodoStore based on project
            project: None,        // Synced from project_prefix
            user_id,
            content,
            status: TodoStatus::Todo,
            priority: TodoPriority::Medium,
            project_id: None,
            parent_id: None,
            contexts: Vec::new(),
            tags: Vec::new(),
            external_id: None,
            due_date: None,
            recurrence: None,
            blocked_on: None,
            notes: None,
            created_at: now,
            updated_at: now,
            completed_at: None,
            sort_order: 0,
            comments: Vec::new(),
            embedding: None,
            related_memory_ids: Vec::new(),
            depends_on: Vec::new(),
        }
    }

    /// Sync compat alias fields from their canonical counterparts.
    /// Call after construction or deserialization to keep aliases in sync.
    pub fn sync_compat_fields(&mut self) {
        self.project = self.project_prefix.clone();
    }

    /// Get the user-facing short ID (BOLT-1, MEM-2, SHO-3, etc.)
    /// Uses project prefix if available, otherwise "SHO" for standalone todos
    pub fn short_id(&self) -> String {
        if self.seq_num > 0 {
            let prefix = self.project_prefix.as_deref().unwrap_or("SHO");
            format!("{}-{}", prefix, self.seq_num)
        } else {
            // Fallback for legacy todos without seq_num
            self.id.short()
        }
    }

    /// Check if todo is overdue
    pub fn is_overdue(&self) -> bool {
        if let Some(due) = &self.due_date {
            Utc::now() > *due
                && self.status != TodoStatus::Done
                && self.status != TodoStatus::Cancelled
        } else {
            false
        }
    }

    /// Get overdue duration in seconds
    pub fn overdue_seconds(&self) -> Option<i64> {
        if let Some(due) = &self.due_date {
            let now = Utc::now();
            if now > *due && self.status != TodoStatus::Done && self.status != TodoStatus::Cancelled
            {
                return Some((now - *due).num_seconds());
            }
        }
        None
    }

    /// Check if due today
    pub fn is_due_today(&self) -> bool {
        if let Some(due) = &self.due_date {
            let now = Utc::now();
            due.date_naive() == now.date_naive()
        } else {
            false
        }
    }

    /// Mark as completed
    pub fn complete(&mut self) {
        self.status = TodoStatus::Done;
        self.completed_at = Some(Utc::now());
        self.updated_at = Utc::now();
    }

    /// Create next recurrence if applicable
    pub fn create_next_recurrence(&self) -> Option<Todo> {
        self.recurrence.as_ref().map(|r| {
            let base_date = self.due_date.unwrap_or_else(Utc::now);
            let next_due = r.next_occurrence(base_date);

            let mut next = self.clone();
            next.id = TodoId::new();
            next.seq_num = 0; // Reset so store_todo() assigns a fresh short ID
            next.status = TodoStatus::Todo;
            next.due_date = Some(next_due);
            next.completed_at = None;
            next.created_at = Utc::now();
            next.updated_at = Utc::now();
            next.comments = Vec::new(); // Fresh comments for new recurrence
            next
        })
    }

    /// Add a comment to this todo
    pub fn add_comment(&mut self, author: String, content: String) -> &TodoComment {
        let comment = TodoComment::new(self.id, author, content);
        self.comments.push(comment);
        self.updated_at = Utc::now();
        self.comments.last().unwrap()
    }

    /// Add a progress update
    pub fn add_progress(&mut self, author: String, content: String) -> &TodoComment {
        let mut comment = TodoComment::new(self.id, author, content);
        comment.comment_type = TodoCommentType::Progress;
        self.comments.push(comment);
        self.updated_at = Utc::now();
        self.comments.last().unwrap()
    }

    /// Add a resolution comment
    pub fn add_resolution(&mut self, author: String, content: String) -> &TodoComment {
        let mut comment = TodoComment::new(self.id, author, content);
        comment.comment_type = TodoCommentType::Resolution;
        self.comments.push(comment);
        self.updated_at = Utc::now();
        self.comments.last().unwrap()
    }

    /// Add a system activity entry
    pub fn add_activity(&mut self, content: String) {
        let comment = TodoComment::system_activity(self.id, content);
        self.comments.push(comment);
        self.updated_at = Utc::now();
    }

    /// Add a related memory ID (bidirectional link to memory system)
    pub fn add_related_memory(&mut self, memory_id: MemoryId) {
        if !self.related_memory_ids.contains(&memory_id) {
            self.related_memory_ids.push(memory_id);
            self.updated_at = Utc::now();
        }
    }

    /// Remove a related memory ID
    pub fn remove_related_memory(&mut self, memory_id: &MemoryId) {
        self.related_memory_ids.retain(|id| id != memory_id);
        self.updated_at = Utc::now();
    }

    /// Check if this todo is linked to a specific memory
    pub fn has_related_memory(&self, memory_id: &MemoryId) -> bool {
        self.related_memory_ids.contains(memory_id)
    }

    /// Add a dependency: this todo depends on `dep_id` completing first.
    pub fn add_dependency(&mut self, dep_id: TodoId) {
        if !self.depends_on.contains(&dep_id) && dep_id != self.id {
            self.depends_on.push(dep_id);
            self.updated_at = Utc::now();
        }
    }

    /// Remove a dependency.
    pub fn remove_dependency(&mut self, dep_id: &TodoId) {
        self.depends_on.retain(|id| id != dep_id);
        self.updated_at = Utc::now();
    }

    /// Check if this todo has unresolved dependencies (needs external resolver for status lookup).
    pub fn has_dependencies(&self) -> bool {
        !self.depends_on.is_empty()
    }
}

/// Project status
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProjectStatus {
    #[default]
    Active,
    OnHold,
    Completed,
    Archived,
}

/// A project that groups related todos
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    /// Unique identifier
    pub id: ProjectId,

    /// User who owns this project
    pub user_id: String,

    /// Project name
    pub name: String,

    /// Short prefix for todo IDs (e.g., "BOLT", "MEM")
    /// If not set, derived from first letters of project name
    #[serde(default)]
    pub prefix: Option<String>,

    /// Optional description
    pub description: Option<String>,

    /// Project status
    #[serde(default)]
    pub status: ProjectStatus,

    /// Optional color (hex)
    pub color: Option<String>,

    /// Parent project ID (for sub-projects)
    #[serde(default)]
    pub parent_id: Option<ProjectId>,

    /// When created
    pub created_at: DateTime<Utc>,

    /// When completed
    pub completed_at: Option<DateTime<Utc>>,

    // =========================================================================
    // CODEBASE INTEGRATION (MEM-30)
    // =========================================================================
    /// Absolute path to the codebase root directory
    #[serde(default)]
    pub codebase_path: Option<String>,

    /// Whether the codebase has been indexed
    #[serde(default)]
    pub codebase_indexed: bool,

    /// When the codebase was last indexed
    #[serde(default)]
    pub codebase_indexed_at: Option<DateTime<Utc>>,

    /// Number of files indexed in the codebase
    #[serde(default)]
    pub codebase_file_count: usize,

    /// Vector embedding for semantic search (MiniLM-L6-v2, 384 dimensions)
    /// Computed from name + description for similarity matching
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,

    /// Related memory IDs for project-level context
    #[serde(default)]
    pub related_memory_ids: Vec<MemoryId>,

    /// Aggregated todo count by status (cached for quick display)
    #[serde(default)]
    pub todo_counts: ProjectTodoCounts,
}

/// Cached todo counts for quick project display
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ProjectTodoCounts {
    pub total: usize,
    pub backlog: usize,
    pub todo: usize,
    pub in_progress: usize,
    pub blocked: usize,
    pub done: usize,
}

impl Project {
    /// Create a new project
    pub fn new(user_id: String, name: String) -> Self {
        let prefix = Self::derive_prefix(&name);
        Self {
            id: ProjectId::new(),
            user_id,
            name,
            prefix: Some(prefix),
            description: None,
            status: ProjectStatus::Active,
            color: None,
            parent_id: None,
            created_at: Utc::now(),
            completed_at: None,
            codebase_path: None,
            codebase_indexed: false,
            codebase_indexed_at: None,
            codebase_file_count: 0,
            embedding: None,
            related_memory_ids: Vec::new(),
            todo_counts: ProjectTodoCounts::default(),
        }
    }

    /// Create a new sub-project under a parent
    pub fn new_subproject(user_id: String, name: String, parent_id: ProjectId) -> Self {
        let prefix = Self::derive_prefix(&name);
        Self {
            id: ProjectId::new(),
            user_id,
            name,
            prefix: Some(prefix),
            description: None,
            status: ProjectStatus::Active,
            color: None,
            parent_id: Some(parent_id),
            created_at: Utc::now(),
            completed_at: None,
            codebase_path: None,
            codebase_indexed: false,
            codebase_indexed_at: None,
            codebase_file_count: 0,
            embedding: None,
            related_memory_ids: Vec::new(),
            todo_counts: ProjectTodoCounts::default(),
        }
    }

    /// Derive a short prefix from project name
    /// Examples: "bolt-parser" -> "BOLT", "Veld-memory" -> "MEM", "My Project" -> "MYP"
    pub fn derive_prefix(name: &str) -> String {
        let name_clean = name.trim().to_uppercase();

        // If name has a hyphen, use first part
        if let Some(first_part) = name_clean.split('-').next() {
            let first_part = first_part.trim();
            if first_part.len() >= 2 {
                // Take up to 4 chars from first part
                return first_part.chars().take(4).collect();
            }
        }

        // If name has spaces, use initials
        let words: Vec<&str> = name_clean.split_whitespace().collect();
        if words.len() > 1 {
            return words
                .iter()
                .filter_map(|w| w.chars().next())
                .take(4)
                .collect();
        }

        // Single word: take first 3-4 chars
        name_clean.chars().take(4).collect()
    }

    /// Get the effective prefix (derived if not explicitly set)
    pub fn effective_prefix(&self) -> String {
        self.prefix
            .clone()
            .unwrap_or_else(|| Self::derive_prefix(&self.name))
    }
}

// =============================================================================
// FILE MEMORY TYPES (MEM-29)
// Codebase integration - learned knowledge about files
// =============================================================================

/// Unique identifier for file memories
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FileMemoryId(pub Uuid);

impl FileMemoryId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for FileMemoryId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for FileMemoryId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Programming language / file type
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FileType {
    Rust,
    TypeScript,
    JavaScript,
    Python,
    Go,
    Java,
    CSharp,
    Cpp,
    C,
    Ruby,
    Markdown,
    Json,
    Yaml,
    Toml,
    Html,
    Css,
    Sql,
    Shell,
    Other(String),
}

impl FileType {
    /// Detect file type from extension
    pub fn from_extension(ext: &str) -> Self {
        match ext.to_lowercase().as_str() {
            "rs" => FileType::Rust,
            "ts" | "tsx" => FileType::TypeScript,
            "js" | "jsx" | "mjs" | "cjs" => FileType::JavaScript,
            "py" | "pyi" => FileType::Python,
            "go" => FileType::Go,
            "java" => FileType::Java,
            "cs" => FileType::CSharp,
            "cpp" | "cc" | "cxx" | "hpp" | "hxx" => FileType::Cpp,
            "c" | "h" => FileType::C,
            "rb" => FileType::Ruby,
            "md" | "mdx" => FileType::Markdown,
            "json" => FileType::Json,
            "yaml" | "yml" => FileType::Yaml,
            "toml" => FileType::Toml,
            "html" | "htm" => FileType::Html,
            "css" | "scss" | "sass" | "less" => FileType::Css,
            "sql" => FileType::Sql,
            "sh" | "bash" | "zsh" | "fish" | "ps1" => FileType::Shell,
            other => FileType::Other(other.to_string()),
        }
    }

    /// Check if this is a code file (vs config/doc)
    pub fn is_code(&self) -> bool {
        matches!(
            self,
            FileType::Rust
                | FileType::TypeScript
                | FileType::JavaScript
                | FileType::Python
                | FileType::Go
                | FileType::Java
                | FileType::CSharp
                | FileType::Cpp
                | FileType::C
                | FileType::Ruby
                | FileType::Shell
        )
    }
}

impl Default for FileType {
    fn default() -> Self {
        FileType::Other("unknown".to_string())
    }
}

/// How we learned about this file
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum LearnedFrom {
    /// User triggered batch indexing
    #[default]
    ManualIndex,
    /// AI read the file content
    ReadAccess,
    /// AI edited the file
    EditAccess,
    /// File was mentioned in conversation
    Mentioned,
}

/// Learned knowledge about a file in a codebase
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileMemory {
    /// Unique identifier
    pub id: FileMemoryId,

    /// Project this file belongs to
    pub project_id: ProjectId,

    /// User who owns this file memory
    pub user_id: String,

    // =========================================================================
    // FILE IDENTIFICATION
    // =========================================================================
    /// Relative path from codebase root (e.g., "src/main.rs")
    pub path: String,

    /// Absolute path for file access
    pub absolute_path: String,

    /// SHA256 hash of content (for change detection)
    pub file_hash: String,

    // =========================================================================
    // LEARNED CONTENT
    // =========================================================================
    /// AI-generated summary of what this file does
    #[serde(default)]
    pub summary: String,

    /// Key items in the file (functions, classes, exports, constants)
    #[serde(default)]
    pub key_items: Vec<String>,

    /// High-level purpose of this file
    #[serde(default)]
    pub purpose: Option<String>,

    /// Related files (imports, dependencies)
    #[serde(default)]
    pub connections: Vec<String>,

    /// Embedding vector for semantic search
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,

    // =========================================================================
    // METADATA
    // =========================================================================
    /// Detected file type
    pub file_type: FileType,

    /// Number of lines in the file
    pub line_count: usize,

    /// File size in bytes
    pub size_bytes: u64,

    // =========================================================================
    // USAGE TRACKING
    // =========================================================================
    /// Number of times this file was accessed by AI
    #[serde(default)]
    pub access_count: u32,

    /// When this file was last accessed
    pub last_accessed: DateTime<Utc>,

    /// When this FileMemory was created
    pub created_at: DateTime<Utc>,

    /// When this FileMemory was last updated
    pub updated_at: DateTime<Utc>,

    /// How we learned about this file
    #[serde(default)]
    pub learned_from: LearnedFrom,
}

impl FileMemory {
    /// Create a new FileMemory from a file path
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        project_id: ProjectId,
        user_id: String,
        path: String,
        absolute_path: String,
        file_hash: String,
        file_type: FileType,
        line_count: usize,
        size_bytes: u64,
    ) -> Self {
        let now = Utc::now();
        Self {
            id: FileMemoryId::new(),
            project_id,
            user_id,
            path,
            absolute_path,
            file_hash,
            summary: String::new(),
            key_items: Vec::new(),
            purpose: None,
            connections: Vec::new(),
            embedding: None,
            file_type,
            line_count,
            size_bytes,
            access_count: 1,
            last_accessed: now,
            created_at: now,
            updated_at: now,
            learned_from: LearnedFrom::ManualIndex,
        }
    }

    /// Record an access to this file
    pub fn record_access(&mut self, learned_from: LearnedFrom) {
        self.access_count += 1;
        self.last_accessed = Utc::now();
        self.updated_at = Utc::now();
        // Upgrade the learned_from if more meaningful
        // EditAccess > ReadAccess > Mentioned > ManualIndex
        let should_upgrade = matches!(
            (&self.learned_from, &learned_from),
            (LearnedFrom::ManualIndex, _)
                | (
                    LearnedFrom::Mentioned,
                    LearnedFrom::ReadAccess | LearnedFrom::EditAccess
                )
                | (LearnedFrom::ReadAccess, LearnedFrom::EditAccess)
        );
        if should_upgrade {
            self.learned_from = learned_from;
        }
    }

    /// Check if file content has changed (different hash)
    pub fn has_changed(&self, new_hash: &str) -> bool {
        self.file_hash != new_hash
    }

    /// Get a heat score (0-3) based on access count
    /// Used for TUI display: ● (1), ●● (2), ●●● (3+)
    pub fn heat_score(&self) -> u8 {
        match self.access_count {
            0..=2 => 1,
            3..=10 => 2,
            _ => 3,
        }
    }
}

/// Configuration for codebase indexing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodebaseConfig {
    /// Maximum files to index per project
    #[serde(default = "default_max_files")]
    pub max_files_per_project: usize,

    /// Maximum file size to embed (bytes)
    #[serde(default = "default_max_file_size")]
    pub max_file_size_for_embedding: usize,

    /// Patterns to exclude from indexing
    #[serde(default = "default_exclude_patterns")]
    pub exclude_patterns: Vec<String>,

    /// Whether to skip binary files
    #[serde(default = "default_true")]
    pub skip_binary: bool,
}

fn default_max_files() -> usize {
    1000
}

fn default_max_file_size() -> usize {
    524288 // 500KB
}

fn default_exclude_patterns() -> Vec<String> {
    vec![
        "target/".to_string(),
        "node_modules/".to_string(),
        ".git/".to_string(),
        "__pycache__/".to_string(),
        "dist/".to_string(),
        "build/".to_string(),
        "*.lock".to_string(),
        "*.min.js".to_string(),
        "*.min.css".to_string(),
        "*.map".to_string(),
    ]
}

fn default_true() -> bool {
    true
}

impl Default for CodebaseConfig {
    fn default() -> Self {
        Self {
            max_files_per_project: default_max_files(),
            max_file_size_for_embedding: default_max_file_size(),
            exclude_patterns: default_exclude_patterns(),
            skip_binary: true,
        }
    }
}

/// Result of scanning a codebase directory
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodebaseScanResult {
    /// Total files found (before filtering)
    pub total_files: usize,
    /// Files that passed filtering
    pub eligible_files: usize,
    /// Files skipped (excluded patterns, binary, etc.)
    pub skipped_files: usize,
    /// Reasons for skipping (pattern -> count)
    pub skip_reasons: HashMap<String, usize>,
    /// Whether limit was reached
    pub limit_reached: bool,
    /// List of eligible file paths
    pub file_paths: Vec<String>,
}

/// Progress update during indexing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexingProgress {
    /// Total files to process
    pub total: usize,
    /// Files processed so far
    pub processed: usize,
    /// Current file being processed
    pub current_file: Option<String>,
    /// Files that errored
    pub errors: Vec<String>,
    /// Whether indexing is complete
    pub complete: bool,
}

impl IndexingProgress {
    pub fn new(total: usize) -> Self {
        Self {
            total,
            processed: 0,
            current_file: None,
            errors: Vec::new(),
            complete: false,
        }
    }

    pub fn percentage(&self) -> f32 {
        if self.total == 0 {
            100.0
        } else {
            (self.processed as f32 / self.total as f32) * 100.0
        }
    }
}

/// Result of maintenance cycle including edge boosts for Hebbian learning
#[derive(Debug, Clone, Default)]
pub struct MaintenanceResult {
    /// Number of memories that had decay applied
    pub decayed_count: usize,
    /// Edge boosts from replay: (from_memory_id, to_memory_id, boost_value)
    /// These should be applied via GraphMemory.strengthen_memory_edge()
    pub edge_boosts: Vec<(String, String, f32)>,
    /// Memory IDs that were replayed — used for entity-entity edge strengthening
    pub replay_memory_ids: Vec<String>,
    /// Number of memories replayed during consolidation
    pub memories_replayed: usize,
    /// Total priority score of replayed memories
    pub total_priority_score: f32,
    /// Number of new semantic facts extracted during consolidation
    pub facts_extracted: usize,
    /// Number of existing facts reinforced (dedup hit) during consolidation
    pub facts_reinforced: usize,
}

/// Signal emitted when an edge tier promotion occurs during strengthen().
/// Used to propagate edge-tier promotions back to memory importance (Direction 1 coupling).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgePromotionBoost {
    /// The memory ID whose importance should be boosted
    pub memory_id: String,
    /// The entity name involved in the promoted edge
    pub entity_name: String,
    /// The old tier before promotion (e.g., "L1Working")
    pub old_tier: String,
    /// The new tier after promotion (e.g., "L2Episodic")
    pub new_tier: String,
    /// The importance boost to apply
    pub boost: f64,
}

/// Result of graph decay with details needed for orphan detection (Direction 2 coupling).
#[derive(Debug, Clone, Default)]
pub struct GraphDecayResult {
    /// Number of edges pruned during decay
    pub pruned_count: usize,
    /// Entity IDs that lost all their edges (became orphaned)
    pub orphaned_entity_ids: Vec<String>,
    /// Memory IDs associated with orphaned entities
    pub orphaned_memory_ids: Vec<String>,
}

#[cfg(test)]
mod tests {
    use crate::constants::{ANCHOR_IMPORTANCE_FLOOR, IMPORTANCE_FLOOR};

    fn memory_at(importance: f32) -> Memory {
        Memory::new(
            MemoryId(uuid::Uuid::new_v4()),
            Experience {
                content: "rotate the signing key every ninety days".into(),
                ..Default::default()
            },
            importance,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn a_tree_line_shortens_multi_byte_content_on_a_char_boundary() {
        let mut memory = memory_at(0.5);
        // One byte then three-byte chars: byte 57 falls inside the 19th, so the cut floors to 55.
        memory.experience.content = format!("x{}", "━".repeat(30));
        assert!(!memory.experience.content.is_char_boundary(57));

        let tree = super::MemoryTreeNode::new(memory, 0).format_tree();

        assert!(tree.contains(&format!("x{}...", "━".repeat(18))), "{tree}");
    }

    #[test]
    fn anchoring_lifts_importance_to_the_floor_and_releasing_keeps_it() {
        let memory = memory_at(0.3);
        memory.set_anchored(true);
        assert_eq!(memory.importance(), ANCHOR_IMPORTANCE_FLOOR);
        memory.set_anchored(false);
        assert_eq!(memory.importance(), ANCHOR_IMPORTANCE_FLOOR);

        let high = memory_at(0.9);
        high.set_anchored(true);
        assert_eq!(high.importance(), 0.9, "anchoring never lowers importance");
    }

    #[test]
    fn an_anchored_memory_decays_to_the_floor_and_no_further() {
        let memory = memory_at(0.9);
        memory.set_anchored(true);
        for _ in 0..20 {
            memory.decay_importance(0.5);
        }
        assert_eq!(memory.importance(), ANCHOR_IMPORTANCE_FLOOR);

        memory.set_anchored(false);
        for _ in 0..20 {
            memory.decay_importance(0.5);
        }
        assert_eq!(
            memory.importance(),
            IMPORTANCE_FLOOR,
            "released, it decays past the anchor floor"
        );
    }

    #[test]
    fn decay_neither_raises_nor_lowers_an_anchored_memory_already_below_the_floor() {
        let memory = memory_at(0.9);
        memory.set_anchored(true);
        memory.set_importance(0.3);
        memory.decay_importance(0.5);
        assert_eq!(memory.importance(), 0.3);
    }

    // ── LayerMode ablation ──

    /// The ladder must be strictly ordered, or `allows` silently admits a stage
    /// the caller ablated away.
    #[test]
    fn layer_ladder_is_ordered_and_each_rung_admits_only_itself_and_below() {
        use super::LayerMode::*;
        assert_eq!(LayerMode::ALL.len(), 6);
        for (i, mode) in LayerMode::ALL.iter().enumerate() {
            for (j, stage) in LayerMode::ALL.iter().enumerate() {
                assert_eq!(
                    mode.allows(*stage),
                    j <= i,
                    "{:?} vs {:?}: a rung must admit exactly the stages at or below it",
                    mode,
                    stage
                );
            }
        }
        assert!(!VamanaOnly.allows(PlusSpreading));
        assert!(Full.allows(PlusFacts));
        assert_eq!(LayerMode::default(), Full);
    }

    /// Report keys are a wire contract shared with shodh-memory's harness.
    #[test]
    fn layer_report_keys_are_stable_and_unique() {
        let keys: Vec<&str> = LayerMode::ALL.iter().map(|m| m.report_key()).collect();
        assert_eq!(
            keys,
            vec![
                "vamana_only",
                "+spreading",
                "+bm25",
                "+rerank",
                "+facts",
                "full"
            ]
        );
        let unique: std::collections::BTreeSet<_> = keys.iter().collect();
        assert_eq!(unique.len(), keys.len());
    }

    /// The switch must CHANGE something. An ablated query that still ran every
    /// stage would pass any test asserting only that it returns results, so this
    /// asserts the observable consequence: competition is a Full-only stage, and
    /// below Full it must not eliminate candidates.
    #[test]
    fn ablated_queries_do_not_run_full_only_stages() {
        let full = Query {
            layers: None,
            ..Default::default()
        };
        assert_eq!(
            full.effective_competition_mode(),
            CompetitionMode::ResolveStrongest,
            "an unablated query keeps production behaviour"
        );

        for mode in [
            LayerMode::VamanaOnly,
            LayerMode::PlusSpreading,
            LayerMode::PlusBm25,
            LayerMode::PlusRerank,
            LayerMode::PlusFacts,
        ] {
            let ablated = Query {
                layers: Some(mode),
                ..Default::default()
            };
            assert_eq!(
                ablated.effective_competition_mode(),
                CompetitionMode::Coexist,
                "{mode:?} must not eliminate candidates — competition is Full-only"
            );
        }

        // An explicit Full request behaves as production, not as an ablation.
        let explicit_full = Query {
            layers: Some(LayerMode::Full),
            ..Default::default()
        };
        assert_eq!(
            explicit_full.effective_competition_mode(),
            CompetitionMode::ResolveStrongest
        );
    }

    /// A caller's explicit competition_mode still loses to the ablation, or the
    /// harness would measure a stage it asked to remove.
    #[test]
    fn ablation_overrides_an_explicit_competition_mode() {
        let q = Query {
            layers: Some(LayerMode::VamanaOnly),
            competition_mode: Some(CompetitionMode::ResolveNewest),
            ..Default::default()
        };
        assert_eq!(q.effective_competition_mode(), CompetitionMode::Coexist);
    }

    use super::*;

    #[test]
    fn test_geo_filter_haversine_distance() {
        // San Francisco to Oakland (~13km)
        let sf = GeoFilter::new(37.7749, -122.4194, 100.0);
        let oakland_lat = 37.8044;
        let oakland_lon = -122.2712;

        let distance = sf.haversine_distance(oakland_lat, oakland_lon);
        // Should be approximately 13km (13000m)
        assert!(
            distance > 12000.0 && distance < 14000.0,
            "SF to Oakland should be ~13km, got {distance}m"
        );
    }

    #[test]
    fn test_geo_filter_same_point() {
        let filter = GeoFilter::new(37.7749, -122.4194, 100.0);
        let distance = filter.haversine_distance(37.7749, -122.4194);
        assert!(
            distance < 1.0,
            "Same point should have ~0 distance, got {distance}"
        );
    }

    #[test]
    fn test_geo_filter_contains() {
        // Center at SF with 100m radius
        let filter = GeoFilter::new(37.7749, -122.4194, 100.0);

        // Point within 100m should be contained
        // ~0.001 degrees latitude ≈ 111m
        let nearby_lat = 37.7750;
        let nearby_lon = -122.4194;
        assert!(
            filter.contains(nearby_lat, nearby_lon),
            "Point ~11m away should be within 100m radius"
        );

        // Point far away should NOT be contained
        let oakland_lat = 37.8044;
        let oakland_lon = -122.2712;
        assert!(
            !filter.contains(oakland_lat, oakland_lon),
            "Oakland (~13km) should NOT be within 100m radius"
        );
    }

    #[test]
    fn test_geo_filter_equator_distance() {
        // Test at equator where 1 degree longitude = 111km
        let equator = GeoFilter::new(0.0, 0.0, 1000.0);
        let distance = equator.haversine_distance(0.0, 0.01);
        // 0.01 degrees at equator ≈ 1.11km
        assert!(
            distance > 1000.0 && distance < 1200.0,
            "0.01 degrees at equator should be ~1.1km, got {distance}m"
        );
    }

    #[test]
    fn test_query_default() {
        let query = Query::default();
        assert!(query.query_text.is_none());
        assert!(query.robot_id.is_none());
        assert!(query.mission_id.is_none());
        assert!(query.geo_filter.is_none());
        assert!(query.action_type.is_none());
        assert!(query.reward_range.is_none());
        assert!(query.competition_mode.is_none());
        assert_eq!(query.max_results, DEFAULT_MAX_RESULTS);
        assert_eq!(
            query.effective_competition_mode(),
            CompetitionMode::ResolveStrongest
        );
    }

    #[test]
    fn test_query_with_robotics_filters() {
        let query = Query {
            robot_id: Some("drone_001".to_string()),
            mission_id: Some("recon_alpha".to_string()),
            geo_filter: Some(GeoFilter::new(37.7749, -122.4194, 500.0)),
            action_type: Some("landing".to_string()),
            reward_range: Some((0.5, 1.0)),
            ..Default::default()
        };

        assert_eq!(query.robot_id, Some("drone_001".to_string()));
        assert_eq!(query.mission_id, Some("recon_alpha".to_string()));
        assert!(query.geo_filter.is_some());
        assert_eq!(query.action_type, Some("landing".to_string()));
        assert_eq!(query.reward_range, Some((0.5, 1.0)));
    }

    #[test]
    fn test_query_explicit_competition_mode_override() {
        let query = Query {
            competition_mode: Some(CompetitionMode::SurfaceBoth),
            ..Default::default()
        };

        assert_eq!(
            query.effective_competition_mode(),
            CompetitionMode::SurfaceBoth
        );
    }
}

#[cfg(test)]
mod enrichment_merge_tests {
    use super::*;

    fn stored_rich() -> Experience {
        let mut e = Experience {
            content: "the gripper stalled on the third lift".to_string(),
            experience_type: ExperienceType::Decision,
            entities: vec!["gripper".to_string(), "lift".to_string()],
            tags: vec!["robotics".to_string()],
            geo_location: Some([39.2904, -76.6122, 3.0]),
            severity: Some("error".to_string()),
            is_failure: true,
            ..Default::default()
        };
        e.metadata
            .insert("source".to_string(), "telemetry".to_string());
        e
    }

    #[test]
    fn merge_unions_entities_and_reports_exactly_what_it_added() {
        let mut stored = stored_rich();
        let incoming = Experience {
            content: stored.content.clone(),
            entities: vec!["gripper".to_string(), "Baltimore Terminal".to_string()],
            tags: vec!["robotics".to_string(), "incident".to_string()],
            ..Default::default()
        };
        let delta = stored.merge_enrichment_from(&incoming);
        assert_eq!(delta.entities_added, vec!["Baltimore Terminal".to_string()]);
        assert_eq!(delta.tags_added, vec!["incident".to_string()]);
        assert_eq!(
            stored.entities,
            vec![
                "gripper".to_string(),
                "lift".to_string(),
                "Baltimore Terminal".to_string()
            ]
        );
    }

    #[test]
    fn merge_never_overwrites_or_nulls_what_was_already_asserted() {
        let mut stored = stored_rich();
        let before_geo = stored.geo_location;
        let impoverished = Experience {
            content: stored.content.clone(),
            experience_type: ExperienceType::Observation,
            geo_location: None,
            severity: Some("info".to_string()),
            is_failure: false,
            ..Default::default()
        };
        stored.merge_enrichment_from(&impoverished);
        assert_eq!(stored.geo_location, before_geo, "None is 'not provided'");
        assert_eq!(
            stored.severity.as_deref(),
            Some("error"),
            "first assertion wins"
        );
        assert!(
            stored.is_failure,
            "a flag cannot be retracted by its absence"
        );
        assert_eq!(stored.experience_type, ExperienceType::Decision);

        let relocating = Experience {
            content: stored.content.clone(),
            geo_location: Some([0.0, 0.0, 0.0]),
            ..Default::default()
        };
        stored.merge_enrichment_from(&relocating);
        assert_eq!(
            stored.geo_location, before_geo,
            "a merge cannot relocate a memory"
        );
    }

    #[test]
    fn merge_of_a_byte_identical_duplicate_changes_nothing() {
        let mut stored = stored_rich();
        let identical = stored.clone();
        assert!(stored.merge_enrichment_from(&identical).is_empty());
    }

    #[test]
    fn merge_fills_absent_scalars_and_keeps_stored_map_values() {
        let mut stored = Experience {
            content: "survey pass complete".to_string(),
            ..Default::default()
        };
        stored.metadata.insert("run".to_string(), "one".to_string());
        let mut incoming = Experience {
            content: stored.content.clone(),
            geo_location: Some([12.5, 77.5, 0.0]),
            robot_id: Some("drone-002".to_string()),
            reward: Some(0.5),
            ..Default::default()
        };
        incoming
            .metadata
            .insert("run".to_string(), "two".to_string());
        incoming
            .metadata
            .insert("operator".to_string(), "kestrel".to_string());

        let delta = stored.merge_enrichment_from(&incoming);
        assert_eq!(stored.geo_location, Some([12.5, 77.5, 0.0]));
        assert_eq!(stored.robot_id.as_deref(), Some("drone-002"));
        assert_eq!(stored.reward, Some(0.5));
        assert!(delta.fields_filled.contains(&"geo_location"));
        assert_eq!(stored.metadata.get("run").map(String::as_str), Some("one"));
        assert_eq!(
            stored.metadata.get("operator").map(String::as_str),
            Some("kestrel")
        );
        let place_is_geo = stored.context.as_ref().is_some_and(|c| {
            c.place
                .places
                .iter()
                .any(|p| matches!(p, Place::Geo { .. }))
        });
        assert!(place_is_geo, "a filled geo fix reaches the WHERE facet too");
    }
}

#[cfg(test)]
mod space_vector_tests {
    use super::*;

    #[test]
    fn a_vector_in_another_space_leaves_its_slot_and_is_kept() {
        let nomic = SpaceId::new("nomic-embed-text-v1.5", 4);
        let minilm = SpaceId::new("minilm-l6-v2", 4);
        let mut e = Experience::default();
        e.set_primary_vector(vec![1.0; 4], minilm.clone());
        assert!(e.move_foreign_to_kept(&nomic, None));
        assert!(e.embeddings.is_none());
        assert_eq!(e.vector_in(&minilm, None, None), Some(&vec![1.0; 4]));
        assert!(
            !e.move_foreign_to_kept(&nomic, None),
            "an empty slot has nothing to move"
        );

        let mut own = Experience::default();
        own.set_primary_vector(vec![1.0; 4], nomic.clone());
        assert!(!own.move_foreign_to_kept(&nomic, None));
        let mut legacy = Experience {
            embeddings: Some(vec![1.0; 4]),
            ..Default::default()
        };
        assert!(
            !legacy.move_foreign_to_kept(&nomic, None),
            "an unrecorded vector at the index width is the index's, as it always was"
        );
        let mut narrow = Experience {
            embeddings: Some(vec![1.0; 2]),
            ..Default::default()
        };
        assert!(narrow.move_foreign_to_kept(&nomic, None));
        assert!(narrow
            .vector_in(&SpaceId::unrecorded(2), None, None)
            .is_some());
    }
}

#[cfg(test)]
mod query_filter_tests {
    use super::{Experience, LayerMode, Memory, MemoryId, Place, Query, RecallScope, RichContext};

    #[test]
    fn a_fast_query_runs_only_the_vector_and_bm25_legs() {
        let fast = Query {
            fast: true,
            ..Default::default()
        };
        assert!(fast.runs(LayerMode::VamanaOnly));
        assert!(fast.runs(LayerMode::PlusBm25));
        for skipped in [
            LayerMode::PlusSpreading,
            LayerMode::PlusRerank,
            LayerMode::PlusFacts,
        ] {
            assert!(!fast.runs(skipped), "{skipped:?}");
            assert!(Query::default().runs(skipped), "{skipped:?}");
        }
        let vamana_only = Query {
            fast: true,
            layers: Some(LayerMode::VamanaOnly),
            ..Default::default()
        };
        assert!(!vamana_only.runs(LayerMode::PlusBm25));
    }

    #[test]
    fn has_selective_filters_ignores_defaults_and_empty_tags() {
        assert!(!Query::default().has_selective_filters());
        let q = Query {
            tags: Some(Vec::new()),
            ..Default::default()
        };
        assert!(!q.has_selective_filters());
        let q = Query {
            tags: Some(vec!["storage".into()]),
            ..Default::default()
        };
        assert!(q.has_selective_filters());
        let q = Query {
            failures_only: true,
            ..Default::default()
        };
        assert!(q.has_selective_filters());
        let q = Query {
            repo: Some("acme/one".into()),
            ..Default::default()
        };
        assert!(q.has_selective_filters());
    }

    fn memory_in(repo: Option<&str>) -> Memory {
        let mut ctx = crate::memory::context::ContextBuilder::new().build();
        if let Some(slug) = repo {
            ctx.set_repo(slug.to_string());
        }
        let experience = Experience {
            content: "scoped".into(),
            context: Some(ctx),
            ..Default::default()
        };
        Memory::new(
            MemoryId(uuid::Uuid::new_v4()),
            experience,
            0.5,
            None,
            None,
            None,
            None,
        )
    }

    #[test]
    fn scope_agreement_is_whole_on_the_branch_half_off_it_and_none_elsewhere() {
        let context_on = |repo: &str, branch: Option<&str>| {
            let mut memory = memory_in(None);
            let ctx = memory.experience.context.as_mut().expect("context");
            ctx.set_repo_on_branch(repo.to_string(), branch.map(str::to_string));
            memory.experience.context
        };
        let on_release = RecallScope {
            repo: "Acme/One".into(),
            branch: Some("release".into()),
        };
        let release = context_on("acme/one", Some("release"));
        let main = context_on("acme/one", Some("main"));
        let no_branch = context_on("acme/one", None);
        let elsewhere = context_on("acme/two", Some("release"));
        assert_eq!(on_release.agreement(release.as_ref()), 1.0);
        assert_eq!(on_release.agreement(main.as_ref()), 0.5);
        assert_eq!(on_release.agreement(no_branch.as_ref()), 0.5);
        assert_eq!(on_release.agreement(elsewhere.as_ref()), 0.0);
        assert_eq!(
            on_release.agreement(memory_in(None).experience.context.as_ref()),
            0.0,
            "a memory in no repository agrees with no scope"
        );
        assert_eq!(on_release.agreement(None), 0.0);

        let any_branch = RecallScope {
            repo: "acme/one".into(),
            branch: None,
        };
        assert_eq!(any_branch.agreement(main.as_ref()), 1.0);
        assert_eq!(any_branch.agreement(no_branch.as_ref()), 1.0);
        assert_eq!(any_branch.agreement(elsewhere.as_ref()), 0.0);
        assert_eq!(
            release.as_ref().and_then(RichContext::repo_branch),
            Some("release")
        );
    }

    #[test]
    fn repo_filter_matches_only_that_repo_ignoring_ascii_case() {
        let q = Query {
            repo: Some("Acme/One".into()),
            ..Default::default()
        };
        assert!(q.matches(&memory_in(Some("acme/one"))));
        assert!(!q.matches(&memory_in(Some("acme/two"))));
        assert!(
            !q.matches(&memory_in(None)),
            "an unscoped memory is not in any repo"
        );

        let mut no_context = memory_in(None);
        no_context.experience.context = None;
        assert!(!q.matches(&no_context));
        assert!(Query::default().matches(&no_context));
        assert!(Query::default().matches(&memory_in(Some("acme/two"))));
    }

    #[test]
    fn set_repo_leads_the_places_and_replaces_an_earlier_repo() {
        let mut ctx = crate::memory::context::ContextBuilder::new().build();
        ctx.place.places.push(Place::File {
            path: "src/lib.rs".into(),
            symbol: None,
        });
        ctx.set_repo("acme/one".into());
        ctx.set_repo("acme/two".into());
        assert_eq!(ctx.repo_slug(), Some("acme/two"));
        assert_eq!(ctx.place.places.len(), 2);
        assert!(matches!(ctx.place.places[0], Place::Repo { .. }));
    }
}
