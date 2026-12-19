//! `CognitiveDials` — the unified, runtime-tunable surface for Veld's cognitive system.
//!
//! One place to toggle/tune the parameters a human (via the monitor "Dials" tab) or
//! Sleight (via the automated tuning path) can drive at runtime — instead of a second
//! tuning system beside [`crate::memory::feedback::FeedbackStore`]'s learned weights and
//! the Sleight-pushed [`crate::memory::types::ExternalDimensionScores`].
//!
//! Two groups:
//! 1. **Reconsolidation (plasticity)** — gates the FIX-R1 labile-window close + the
//!    composable re-encode layers that run **only in `run_maintenance`** (off the
//!    synchronous recall hot path).
//! 2. **Retrieval (fast↔accurate)** — optional overrides for the hybrid-search knobs;
//!    `None` means "use the engine / learned-weight default" (no behavior change).
//!
//! [`Default`] is everything OFF / `None`, so a freshly-seeded `CognitiveDials` changes
//! nothing until a dial is explicitly turned on. Persisted as JSON (per user) via the
//! KV store; every field is `#[serde(default)]` so older blobs decode forward-compatibly.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::memory::hybrid_search::RefinerMode;

/// A fraction dial clamped to `0..=1`; a non-finite value is dropped so the default applies.
fn unit_interval(x: f32) -> Option<f32> {
    x.is_finite().then(|| x.clamp(0.0, 1.0))
}

/// Default labile-window length — mirrors [`crate::constants::RECONSOLIDATION_LABILE_WINDOW_SECS`].
fn default_window_secs() -> i64 {
    crate::constants::RECONSOLIDATION_LABILE_WINDOW_SECS
}

/// Default graph-strengthen boost scale (only applied when the toggle is on).
fn default_graph_boost_scale() -> f32 {
    0.5
}

/// Default embedding-nudge blend factor (only applied when the toggle is on).
fn default_embedding_blend() -> f32 {
    0.1
}

/// Default cap on simultaneous labile shadows — mirrors
/// [`crate::constants::RECONSOLIDATION_MAX_ACTIVE_SHADOWS`].
fn default_max_active_shadows() -> usize {
    crate::constants::RECONSOLIDATION_MAX_ACTIVE_SHADOWS
}

/// Default working-memory threshold — mirrors
/// [`crate::constants::RECONSOLIDATION_WORKING_MEMORY_THRESHOLD`].
fn default_working_memory_threshold() -> u32 {
    crate::constants::RECONSOLIDATION_WORKING_MEMORY_THRESHOLD
}

/// KV key under which a user's `CognitiveDials` are persisted. The store is per-user
/// (each `MemorySystem` opens that user's own database), so a bare key is sufficient.
pub const COGNITIVE_DIALS_KEY: &[u8] = b"cognitive_dials";

/// How recall Layer 4 joins its candidate lists into one fused score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FusionMode {
    /// Calibrated max (shodh-memory's FLAT fusion, #320). Each list enters at its weight
    /// times the candidate's score over the list's best score; the vector and BM25 lists
    /// join as the larger of the two plus [`crate::constants::FLAT_CONSENSUS`] of the
    /// smaller. Not the default: on veld's LoCoMo hold-out it cost p@1 (see
    /// [`crate::constants::FLAT_CONSENSUS`]).
    Flat,
    /// Reciprocal rank, the default: each list adds `weight / (k + rank)`, with k from
    /// `rrf_k_outer`.
    Rrf,
}

impl FusionMode {
    /// Parses `flat` or `rrf`, in any case.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "flat" => Some(Self::Flat),
            "rrf" => Some(Self::Rrf),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Rrf => "rrf",
        }
    }
}

/// Runtime-tunable cognitive parameters for a single user's [`crate::memory::MemorySystem`].
///
/// See the module docs. All reconsolidation toggles default OFF; all retrieval overrides
/// default to `None` (engine/learned default). Clamp with [`CognitiveDials::sanitized`]
/// after deserialize and before any application.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CognitiveDials {
    // ---- Reconsolidation (plasticity) — all OFF by default --------------------------
    /// Master switch for the FIX-R1 reconsolidation expiry + re-encode block in
    /// `run_maintenance`. When `false`, shadows are neither expired nor re-encoded
    /// (pre-feature behavior).
    #[serde(default)]
    pub reconsolidation_enabled: bool,

    /// Labile-window length in seconds (used when creating/extending shadows on recall).
    #[serde(default = "default_window_secs")]
    pub reconsolidation_window_secs: i64,

    /// Layer 1: strengthen Hebbian graph edges between the memory and the entities found
    /// in its accumulated `retrieval_context` at window close.
    #[serde(default)]
    pub re_encode_graph_strengthen: bool,

    /// Scale applied to the Layer-1 edge boost (× a function of retrieval count).
    #[serde(default = "default_graph_boost_scale")]
    pub graph_boost_scale: f32,

    /// Layer 2: merge genuinely-new `retrieval_context` entities into the memory's
    /// `entity_refs` and persist (re-index) via `update_memory`.
    #[serde(default)]
    pub re_encode_entity_enrich: bool,

    /// Layer 3: blend the memory's embedding toward the `retrieval_context` embedding
    /// and persist (re-index). Heaviest layer; bounded by the active-shadow cap.
    #[serde(default)]
    pub re_encode_embedding_nudge: bool,

    /// Blend factor for Layer 3 (`new = normalize((1-blend)·mem + blend·ctx)`).
    #[serde(default = "default_embedding_blend")]
    pub embedding_blend: f32,

    /// Max simultaneous labile shadows before the oldest (expired-first) are evicted
    /// on the recall path. Caps memory + per-cycle re-encode work.
    #[serde(default = "default_max_active_shadows")]
    pub max_active_shadows: usize,

    /// Consecutive-retrieval count at/above which a shadow is treated as *working
    /// memory* and kept labile (NOT drained at window close). Lower ⇒ drains sooner.
    #[serde(default = "default_working_memory_threshold")]
    pub working_memory_threshold: u32,

    // ---- Retrieval (fast↔accurate) — None = engine/learned default ------------------
    /// Override the post-fusion refiner stage. `None` keeps the engine default.
    #[serde(default)]
    pub refiner_mode: Option<RefinerMode>,

    /// Override whether the cross-encoder rerank runs. `None` keeps the engine default
    /// ([`crate::constants::RERANK_ENABLED_DEFAULT`], off).
    #[serde(default)]
    pub use_reranking: Option<bool>,

    /// Override whether Layer 5.4 MMR diversification runs. `None` keeps the engine default
    /// ([`crate::constants::MMR_ENABLED_DEFAULT`], off).
    #[serde(default)]
    pub use_mmr: Option<bool>,

    /// Override the initial candidate-pool size. `None` keeps the engine default.
    #[serde(default)]
    pub candidate_count: Option<usize>,

    /// Override the rerank top-k. `None` keeps the engine default.
    #[serde(default)]
    pub rerank_count: Option<usize>,

    /// Override ingest-time contextualisation of linked memories (conversation turns and
    /// episode-threaded memories): the embedding and BM25 document carry the memory's date
    /// and the memory that preceded it (see `memory::index_text`). `None` keeps the engine
    /// default, which is on; `Some(false)` indexes the bare content.
    #[serde(default)]
    pub turn_context: Option<bool>,

    /// Whether a contextualised turn's embedding also carries its date and the prior
    /// turn, on top of the BM25 document. `None` keeps the engine default, which is
    /// off: on the LoCoMo gate the prior turn's text pulled short turns' embeddings
    /// toward the turn they answered and cost more gold than it found.
    #[serde(default)]
    pub turn_context_embedding: Option<bool>,

    /// Whether `remember` writes into a linked memory the episode links its writer left
    /// out: the conversation key as `episode_id`, the prior turn resolved from that key as
    /// `preceding_memory_id`, and the next `sequence_number` (see
    /// `memory::index_text::thread_links`). The successor index and neighbour expansion
    /// read those links from the record. `None` keeps the engine default, which is on;
    /// `Some(false)` stores the record as the writer sent it.
    #[serde(default)]
    pub turn_derivation: Option<bool>,

    /// Whether recall runs neighbour expansion: for each of the top
    /// `neighbour_expansion_top` fused candidates that is a linked memory (a conversation
    /// turn or an episode-threaded memory), the memory recorded as following it (`memory::turn_successors`) joins the pre-rerank pool at
    /// the parent's fused score times a decay, so the cross-encoder judges it on its own
    /// text. `None` keeps the engine default, which is on.
    #[serde(default)]
    pub neighbour_expansion: Option<bool>,

    /// How many of the top fused candidates neighbour expansion reads. `None` keeps the
    /// engine default, [`crate::constants::NEIGHBOUR_EXPANSION_TOP_DEFAULT`]; sanitised
    /// to `1..=NEIGHBOUR_EXPANSION_TOP_MAX`.
    #[serde(default)]
    pub neighbour_expansion_top: Option<usize>,

    /// Whether neighbour expansion also brings in the turn each ranked turn follows (its
    /// `preceding_memory_id`). `None` keeps the engine default, which is on: a question
    /// asked in the words of a reply reaches the turn that caused it.
    #[serde(default)]
    pub neighbour_expansion_predecessor: Option<bool>,

    /// The fraction of its parent's fused score a successor joins the pool at. `None`
    /// keeps [`crate::constants::NEIGHBOUR_EXPANSION_SCORE_DECAY`]; sanitised to `0..=1`.
    #[serde(default)]
    pub neighbour_expansion_decay: Option<f32>,

    /// The fraction of its parent's fused score a predecessor joins the pool at. `None`
    /// keeps [`crate::constants::NEIGHBOUR_EXPANSION_SCORE_DECAY`] when the cross-encoder
    /// runs and [`crate::constants::NEIGHBOUR_EXPANSION_PREDECESSOR_DECAY_UNRERANKED`]
    /// when it does not: with nothing to re-sort the pool, a predecessor at 0.95 of the
    /// rank-1 hit takes rank 2 on no signal of its own. Sanitised to `0..=1`.
    #[serde(default)]
    pub neighbour_expansion_predecessor_decay: Option<f32>,

    /// Whether a predecessor is only lifted, never added: it is returned only when it is
    /// already in the fused pool. `None` keeps the engine default, which is off.
    #[serde(default)]
    pub neighbour_expansion_predecessor_lift_only: Option<bool>,

    /// Fused candidates kept for the cross-encoder layer (recall Layer 4's truncation).
    /// `None` keeps 30, or 50 for a decomposed query; the pool never drops below
    /// `rerank_count`. Raising `rerank_count` alone cannot reach gold that the truncation
    /// already cut.
    #[serde(default)]
    pub rerank_pool: Option<usize>,

    /// Which cross-encoder reranks, by registry id
    /// (`crate::embeddings::cross_encoder::lookup`). `None` keeps the process-wide choice
    /// (`VELD_CROSS_ENCODER`, else mxbai-rerank-xsmall-v1). Set to
    /// `ms-marco-MiniLM-L-6-v2` for the recall gate's parity arm against upstream.
    /// [`CognitiveDials::sanitized`] drops an id the registry does not know, so what
    /// `GET /api/dials` returns is what reranks.
    #[serde(default)]
    pub rerank_model: Option<String>,

    /// Override the RRF fusion weights `(bm25, vector, graph)`. `None` keeps the
    /// engine/learned weights.
    #[serde(default)]
    pub rrf_weights: Option<(f32, f32, f32)>,

    /// Whether recall adds the date window candidate leg: when a query names a
    /// calendar day or month-year, memories whose `created_at` falls in that window
    /// enter RRF fusion as their own candidate list (recall.rs Layer 4). `None` and
    /// `Some(true)` run it; `Some(false)` leaves the window to the temporal boost only.
    #[serde(default)]
    pub date_window_leg: Option<bool>,

    /// How recall Layer 4 fuses its candidate lists. `None` is [`FusionMode::Rrf`] unless
    /// `SHODH_FUSION_FLAT` asks for FLAT ([`crate::memory::ablation`]); a set dial wins over
    /// that variable.
    #[serde(default)]
    pub fusion: Option<FusionMode>,

    /// Whether the graph leg only admits candidates to recall Layer 4. A graph hit joins the
    /// pool, but its fused score comes from the vector and BM25 lists alone: a hit neither list
    /// returned is scored as the vector list would have scored it, its cosine over the list's
    /// best, and the graph's activation and hop weight add nothing anywhere. `None` and
    /// `Some(false)` score the graph leg.
    #[serde(default)]
    pub graph_candidates_only: Option<bool>,

    // ---- Recall ranking sliders (None = compile-time constant default) ---------------
    // Overlay the historical `const`s in recall.rs / hybrid_search.rs / constants.rs.
    // Rendered as sliders in the monitor "Dials" tab; see [`RECALL_SLIDER_SPECS`] for
    // each one's default / recommended / absolute range.
    /// RRF k for the outer graph+hybrid fusion (recall.rs Layer 4), read only under
    /// [`FusionMode::Rrf`]. Default 20.
    #[serde(default)]
    pub rrf_k_outer: Option<f32>,
    /// RRF k for the decomposed sub-query merge. Default 20.
    #[serde(default)]
    pub rrf_k_decomp: Option<f32>,
    /// RRF k for the inner BM25+vector fusion (hybrid_search). Default 45.
    #[serde(default)]
    pub rrf_k_inner: Option<f32>,
    /// Weight ratio of the secondary (768d) vector index signal. Default 0.5.
    #[serde(default)]
    pub secondary_rrf_ratio: Option<f32>,
    /// Per-space multiplier on a non-primary space's RRF contribution, keyed by space id
    /// (`<model>@<dimension>`); a space with no entry weighs 1.0. The primary space's vector
    /// weight is `rrf_weights`' second term.
    #[serde(default)]
    pub space_weights: std::collections::BTreeMap<String, f32>,
    /// Per-space candidate budget of a recall leg beyond the primary index, in multiples of
    /// the results asked for, keyed by space id. A space with no entry asks for what its own
    /// record of returned depth supports, 8 until it has one. The primary space's entry
    /// governs the leg through the secondary-to-primary map, not the primary search.
    #[serde(default)]
    pub space_candidates: std::collections::BTreeMap<String, f32>,
    /// BM25 minimum-score floor for lexical candidates. Default 0.1.
    #[serde(default)]
    pub bm25_min_score: Option<f32>,
    /// Ontological rerank boost per entity-label match, as a share of the memory's fused
    /// score. Default 0.15.
    #[serde(default)]
    pub onto_rerank_boost: Option<f32>,
    /// Ontological rerank boost cap, as a share of the fused score. Default 0.40.
    #[serde(default)]
    pub onto_rerank_max: Option<f32>,
    /// Ontological rerank mismatch penalty (negative), as a share of the fused score: -1
    /// zeroes it. Default -0.08.
    #[serde(default)]
    pub onto_rerank_penalty: Option<f32>,
    /// Cross-encoder share of the Layer 5.3 blend for every query shape at once, except that
    /// Abstract (decomposed) never drops below its own share. `None` lets the per-shape dials
    /// and `constants::CE_BLEND_*` decide. See `ce_share`.
    #[serde(default)]
    pub ce_blend: Option<f32>,
    /// Temporal-fact source-memory boost, as a share of the memory's fused score. Default 0.20.
    #[serde(default)]
    pub temporal_recall_boost: Option<f32>,
    /// Cross-encoder share for one query shape; each overrides its `constants::CE_BLEND_*`
    /// default and is itself overridden by `ce_blend`. See `ce_share`.
    #[serde(default)]
    pub ce_blend_identifier: Option<f32>,
    #[serde(default)]
    pub ce_blend_ordinal: Option<f32>,
    #[serde(default)]
    pub ce_blend_temporal: Option<f32>,
    #[serde(default)]
    pub ce_blend_people: Option<f32>,
    #[serde(default)]
    pub ce_blend_keyword: Option<f32>,
    #[serde(default)]
    pub ce_blend_exploratory: Option<f32>,
    #[serde(default)]
    pub ce_blend_attribute: Option<f32>,
    #[serde(default)]
    pub ce_blend_relational: Option<f32>,
    #[serde(default)]
    pub ce_blend_abstract: Option<f32>,
    /// Layer 5.97: a leading result within this fraction of rank 1's score joins the top
    /// `constants::CE_TOP_ORDER_COUNT` the cross-encoder orders; `0` leaves rank 1 alone.
    /// Default `constants::CE_TOP_MARGIN`. The `ce_top_order` signal switches the layer off.
    #[serde(default)]
    pub ce_top_margin: Option<f32>,
    /// Layer 5.36 query-term coverage weight; `0` disables. Default
    /// `constants::QUERY_COVERAGE_WEIGHT`.
    #[serde(default)]
    pub query_coverage_weight: Option<f32>,
    /// Layer 5.37 person-density boost ceiling for people questions; `0` disables. Default
    /// `constants::PEOPLE_BOOST_MAX`.
    #[serde(default)]
    pub people_boost_max: Option<f32>,
    /// Layer 5.375 scope preference weight for memories from the repository and branch a
    /// question is asked from; `0` disables. Default `constants::SCOPE_BOOST`.
    #[serde(default)]
    pub scope_boost: Option<f32>,
    /// Objective lensing weight for the graph walk: an edge between entities the query's
    /// objective names conducts up to `1 + objective_kappa` times its weight; `0` disables.
    /// Default `constants::OBJECTIVE_KAPPA`.
    #[serde(default)]
    pub objective_kappa: Option<f32>,
    /// Pseudo-relevance feedback leg. Default `constants::PRF_ENABLED_DEFAULT`.
    #[serde(default)]
    pub use_prf: Option<bool>,
    /// Top first-pass documents PRF reads terms from. Default `constants::PRF_DOCS`.
    #[serde(default)]
    pub prf_docs: Option<usize>,
    /// Expansion terms PRF appends. Default `constants::PRF_TERMS`.
    #[serde(default)]
    pub prf_terms: Option<usize>,
    /// PRF leg weight as a fraction of the hybrid weight. Default `constants::PRF_WEIGHT`.
    #[serde(default)]
    pub prf_weight: Option<f32>,
    /// MMR diversity λ for exploratory queries. Default 0.6.
    #[serde(default)]
    pub mmr_lambda_exploratory: Option<f32>,
    /// MMR diversity λ for abstract queries. Default 0.5.
    #[serde(default)]
    pub mmr_lambda_abstract: Option<f32>,
    /// MMR diversity λ for relationship queries. Default 0.7.
    #[serde(default)]
    pub mmr_lambda_relationship: Option<f32>,
    /// Linguistic weight in the density-adaptive fusion mix. Default 0.15.
    #[serde(default)]
    pub density_linguistic_w: Option<f32>,

    /// Last time these dials were set (set by the writer; informational).
    #[serde(default)]
    pub updated_at: Option<DateTime<Utc>>,

    // ---- Signal disable switches (ablation / benchmarking) -------------------
    /// Set of signal IDs that are disabled at runtime. An empty set (the
    /// default) means every signal runs exactly as compiled — **no behaviour
    /// change**.  Populated from `VELD_DIALS_DISABLE_SIGNALS` (comma-separated
    /// IDs) at startup, or via the `PUT /api/dials` HTTP endpoint at runtime.
    ///
    /// Stable signal IDs:
    /// `seq_proximity`, `context_richness`, `temporal_fact_density`,
    /// `entity_confidence`, `access_burstiness`, `valence`,
    /// `bm25_specificity_discount`, `episode_tcm`, `confidence_gate`,
    /// `content_fallback`, `mmr`, `ordinal_cliff`, `arousal`,
    /// `valence_credibility`, `session_continuity`, `hebbian`, `query_coverage`,
    /// `people_density`, `prf`, `entity_overlap`,
    /// `temporal_topic_dedup`, `temporal_fact_boost`, `temporal_fact_untimed_fallback`,
    /// `turn_context`, `neighbour_expansion`, `ce_top_order`.
    #[serde(default)]
    pub disabled_signals: HashSet<String>,

    /// Set of opt-in signal IDs switched on: ranking changes that did not earn a default
    /// but stay measurable on one build. Empty (the default) runs none of them. Populated
    /// from `VELD_DIALS_ENABLE_SIGNALS` (comma-separated IDs) or `PUT /api/dials`.
    ///
    /// Opt-in signal IDs (measured on locomo-holdout, 2026-10-21, see
    /// `docs/src/architecture/dials.md`): `topic_dedup_topical`, `competition_demote`,
    /// `rerank_context`.
    #[serde(default)]
    pub enabled_signals: HashSet<String>,
}

/// UI/range metadata for a recall slider (consumed by `GET /api/dials/schema`).
pub struct RecallSliderSpec {
    pub id: &'static str,
    pub group: &'static str,
    pub label: &'static str,
    pub default: f64,
    pub rec_lo: f64,
    pub rec_hi: f64,
    pub abs_lo: f64,
    pub abs_hi: f64,
    pub step: f64,
}

/// Default / recommended / absolute ranges for every recall slider. Defaults mirror the
/// historical constants; recommended bands are anchored on veld's value and shodh's
/// tuned counterpart; absolute bounds are where the stage no-ops or the math breaks.
pub const RECALL_SLIDER_SPECS: &[RecallSliderSpec] = &[
    RecallSliderSpec {
        id: "rrf_k_outer",
        group: "Fusion",
        label: "RRF k (graph+hybrid)",
        default: 20.0,
        rec_lo: 20.0,
        rec_hi: 35.0,
        abs_lo: 5.0,
        abs_hi: 100.0,
        step: 1.0,
    },
    RecallSliderSpec {
        id: "rrf_k_decomp",
        group: "Fusion",
        label: "RRF k (sub-query)",
        default: 20.0,
        rec_lo: 20.0,
        rec_hi: 30.0,
        abs_lo: 5.0,
        abs_hi: 100.0,
        step: 1.0,
    },
    RecallSliderSpec {
        id: "rrf_k_inner",
        group: "Fusion",
        label: "RRF k (BM25+vector)",
        default: 45.0,
        rec_lo: 30.0,
        rec_hi: 60.0,
        abs_lo: 5.0,
        abs_hi: 100.0,
        step: 1.0,
    },
    RecallSliderSpec {
        id: "secondary_rrf_ratio",
        group: "Fusion",
        label: "Secondary index weight",
        default: 0.5,
        rec_lo: 0.3,
        rec_hi: 0.7,
        abs_lo: 0.0,
        abs_hi: 2.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "bm25_min_score",
        group: "Candidates",
        label: "BM25 min score",
        default: 0.1,
        rec_lo: 0.0,
        rec_hi: 0.2,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.01,
    },
    RecallSliderSpec {
        id: "onto_rerank_boost",
        group: "Rerank",
        label: "Ontological boost / match",
        default: 0.15,
        rec_lo: 0.05,
        rec_hi: 0.15,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.01,
    },
    RecallSliderSpec {
        id: "onto_rerank_max",
        group: "Rerank",
        label: "Ontological boost cap",
        default: 0.40,
        rec_lo: 0.20,
        rec_hi: 0.40,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.01,
    },
    RecallSliderSpec {
        id: "onto_rerank_penalty",
        group: "Rerank",
        label: "Ontological mismatch penalty",
        default: -0.08,
        rec_lo: -0.20,
        rec_hi: 0.0,
        abs_lo: -1.0,
        abs_hi: 0.0,
        step: 0.01,
    },
    RecallSliderSpec {
        id: "ce_blend",
        group: "Rerank",
        label: "Cross-encoder blend (all shapes)",
        default: 0.18,
        rec_lo: 0.0,
        rec_hi: 0.6,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_identifier",
        group: "Rerank",
        label: "CE share · identifier",
        default: 0.0,
        rec_lo: 0.0,
        rec_hi: 0.1,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_ordinal",
        group: "Rerank",
        label: "CE share · ordinal",
        default: 0.05,
        rec_lo: 0.0,
        rec_hi: 0.2,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_temporal",
        group: "Rerank",
        label: "CE share · temporal",
        default: 0.18,
        rec_lo: 0.0,
        rec_hi: 0.3,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_people",
        group: "Rerank",
        label: "CE share · people",
        default: 0.18,
        rec_lo: 0.0,
        rec_hi: 0.3,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_keyword",
        group: "Rerank",
        label: "CE share · keyword",
        default: 0.10,
        rec_lo: 0.0,
        rec_hi: 0.3,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_exploratory",
        group: "Rerank",
        label: "CE share · exploratory",
        default: 0.18,
        rec_lo: 0.1,
        rec_hi: 0.4,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_attribute",
        group: "Rerank",
        label: "CE share · attribute",
        default: 0.30,
        rec_lo: 0.2,
        rec_hi: 0.5,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_relational",
        group: "Rerank",
        label: "CE share · relational",
        default: 0.35,
        rec_lo: 0.2,
        rec_hi: 0.6,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_blend_abstract",
        group: "Rerank",
        label: "CE share · abstract",
        default: 0.45,
        rec_lo: 0.3,
        rec_hi: 0.7,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "ce_top_margin",
        group: "Rerank",
        label: "CE orders the top three",
        default: 0.0,
        rec_lo: 0.2,
        rec_hi: 1.0,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "query_coverage_weight",
        group: "Weights",
        label: "Query-term coverage",
        default: 0.25,
        rec_lo: 0.1,
        rec_hi: 0.4,
        abs_lo: 0.0,
        abs_hi: 0.9,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "people_boost_max",
        group: "Weights",
        label: "People-question boost",
        default: 0.0,
        rec_lo: 0.05,
        rec_hi: 0.3,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "scope_boost",
        group: "Weights",
        label: "Scope preference",
        default: 0.0,
        rec_lo: 0.05,
        rec_hi: 0.3,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "objective_kappa",
        group: "Weights",
        label: "Objective lensing",
        default: 0.0,
        rec_lo: 0.25,
        rec_hi: 1.0,
        abs_lo: 0.0,
        abs_hi: 2.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "prf_docs",
        group: "Expansion",
        label: "PRF documents",
        default: 3.0,
        rec_lo: 2.0,
        rec_hi: 5.0,
        abs_lo: 1.0,
        abs_hi: 20.0,
        step: 1.0,
    },
    RecallSliderSpec {
        id: "prf_terms",
        group: "Expansion",
        label: "PRF terms",
        default: 5.0,
        rec_lo: 3.0,
        rec_hi: 10.0,
        abs_lo: 1.0,
        abs_hi: 30.0,
        step: 1.0,
    },
    RecallSliderSpec {
        id: "prf_weight",
        group: "Expansion",
        label: "PRF leg weight",
        default: 0.3,
        rec_lo: 0.1,
        rec_hi: 0.6,
        abs_lo: 0.0,
        abs_hi: 2.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "temporal_recall_boost",
        group: "Temporal",
        label: "Temporal source boost",
        default: 0.20,
        rec_lo: 0.10,
        rec_hi: 0.40,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.01,
    },
    RecallSliderSpec {
        id: "mmr_lambda_exploratory",
        group: "Diversity",
        label: "MMR λ exploratory",
        default: 0.6,
        rec_lo: 0.5,
        rec_hi: 0.9,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "mmr_lambda_abstract",
        group: "Diversity",
        label: "MMR λ abstract",
        default: 0.5,
        rec_lo: 0.5,
        rec_hi: 0.9,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "mmr_lambda_relationship",
        group: "Diversity",
        label: "MMR λ relationship",
        default: 0.7,
        rec_lo: 0.5,
        rec_hi: 0.9,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.05,
    },
    RecallSliderSpec {
        id: "density_linguistic_w",
        group: "Weights",
        label: "Linguistic weight",
        default: 0.15,
        rec_lo: 0.05,
        rec_hi: 0.25,
        abs_lo: 0.0,
        abs_hi: 1.0,
        step: 0.01,
    },
];

/// Outcome of one reconsolidation-expiry pass (a single `run_maintenance` cycle).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconsolidationStats {
    /// Shadows whose labile window expired and were drained this pass.
    pub expired: usize,
    /// Memories whose window was closed (activation decayed to resting) — Layer 0.
    pub applied: usize,
    /// Graph edges strengthened by Layer 1 (`re_encode_graph_strengthen`).
    pub graph_edges_strengthened: usize,
    /// Memories whose `entity_refs` were enriched by Layer 2 (`re_encode_entity_enrich`).
    pub entities_enriched: usize,
    /// Memories whose embedding was nudged by Layer 3 (`re_encode_embedding_nudge`).
    pub embeddings_nudged: usize,
}

impl Default for CognitiveDials {
    fn default() -> Self {
        Self {
            reconsolidation_enabled: false,
            reconsolidation_window_secs: default_window_secs(),
            re_encode_graph_strengthen: false,
            graph_boost_scale: default_graph_boost_scale(),
            re_encode_entity_enrich: false,
            re_encode_embedding_nudge: false,
            embedding_blend: default_embedding_blend(),
            max_active_shadows: default_max_active_shadows(),
            working_memory_threshold: default_working_memory_threshold(),
            refiner_mode: None,
            use_reranking: None,
            use_mmr: None,
            candidate_count: None,
            rerank_count: None,
            turn_context: None,
            turn_context_embedding: None,
            turn_derivation: None,
            neighbour_expansion: None,
            neighbour_expansion_top: None,
            neighbour_expansion_predecessor: None,
            neighbour_expansion_decay: None,
            neighbour_expansion_predecessor_decay: None,
            neighbour_expansion_predecessor_lift_only: None,
            rerank_pool: None,
            rerank_model: None,
            rrf_weights: None,
            date_window_leg: None,
            fusion: None,
            graph_candidates_only: None,
            rrf_k_outer: None,
            rrf_k_decomp: None,
            rrf_k_inner: None,
            secondary_rrf_ratio: None,
            space_weights: Default::default(),
            space_candidates: Default::default(),
            bm25_min_score: None,
            onto_rerank_boost: None,
            onto_rerank_max: None,
            onto_rerank_penalty: None,
            ce_blend: None,
            ce_blend_identifier: None,
            ce_blend_ordinal: None,
            ce_blend_temporal: None,
            ce_blend_people: None,
            ce_blend_keyword: None,
            ce_blend_exploratory: None,
            ce_blend_attribute: None,
            ce_blend_relational: None,
            ce_blend_abstract: None,
            ce_top_margin: None,
            query_coverage_weight: None,
            people_boost_max: None,
            scope_boost: None,
            objective_kappa: None,
            use_prf: None,
            prf_docs: None,
            prf_terms: None,
            prf_weight: None,
            temporal_recall_boost: None,
            mmr_lambda_exploratory: None,
            mmr_lambda_abstract: None,
            mmr_lambda_relationship: None,
            density_linguistic_w: None,
            updated_at: None,
            disabled_signals: HashSet::new(),
            enabled_signals: HashSet::new(),
        }
    }
}

impl CognitiveDials {
    /// Clamp every tunable into a safe range. Call after deserialize (untrusted JSON)
    /// and before applying anywhere. Idempotent.
    pub fn sanitized(mut self) -> Self {
        self.reconsolidation_window_secs = self.reconsolidation_window_secs.clamp(30, 3600);
        self.graph_boost_scale = self.graph_boost_scale.clamp(0.0, 1.0);
        self.embedding_blend = self.embedding_blend.clamp(0.0, 0.5);
        self.max_active_shadows = self.max_active_shadows.clamp(1, 500);
        self.working_memory_threshold = self.working_memory_threshold.clamp(1, 100);
        if let Some(c) = self.candidate_count {
            self.candidate_count = Some(c.clamp(1, 1000));
        }
        if let Some(r) = self.rerank_count {
            self.rerank_count = Some(r.clamp(1, 200));
        }
        if let Some(n) = self.neighbour_expansion_top {
            self.neighbour_expansion_top =
                Some(n.clamp(1, crate::constants::NEIGHBOUR_EXPANSION_TOP_MAX));
        }
        self.neighbour_expansion_decay = self.neighbour_expansion_decay.and_then(unit_interval);
        self.neighbour_expansion_predecessor_decay = self
            .neighbour_expansion_predecessor_decay
            .and_then(unit_interval);
        if let Some(p) = self.rerank_pool {
            self.rerank_pool = Some(p.clamp(10, 500));
        }
        self.rerank_model = self.rerank_model.take().and_then(|id| {
            let id = id.trim();
            if id.is_empty() {
                return None;
            }
            match crate::embeddings::cross_encoder::lookup(id) {
                Ok(_) => Some(id.to_string()),
                Err(e) => {
                    tracing::warn!("rerank_model dial dropped: {e:#}");
                    None
                }
            }
        });
        if let Some((b, v, g)) = self.rrf_weights {
            self.rrf_weights = Some((b.clamp(0.0, 1.0), v.clamp(0.0, 1.0), g.clamp(0.0, 1.0)));
        }
        // Recall sliders — clamp any override to its absolute range (mirrors RECALL_SLIDER_SPECS).
        fn cl(o: &mut Option<f32>, lo: f32, hi: f32) {
            if let Some(x) = o {
                *o = Some(x.clamp(lo, hi));
            }
        }
        cl(&mut self.rrf_k_outer, 5.0, 100.0);
        cl(&mut self.rrf_k_decomp, 5.0, 100.0);
        cl(&mut self.rrf_k_inner, 5.0, 100.0);
        cl(&mut self.secondary_rrf_ratio, 0.0, 2.0);
        self.space_weights
            .retain(|space, _| crate::embeddings::space::SpaceId::parse(space).is_some());
        for weight in self.space_weights.values_mut() {
            *weight = weight.clamp(0.0, 2.0);
        }
        self.space_candidates.retain(|space, factor| {
            crate::embeddings::space::SpaceId::parse(space).is_some() && factor.is_finite()
        });
        for factor in self.space_candidates.values_mut() {
            *factor = factor.clamp(1.0, crate::memory::space_legs::MAX_CANDIDATE_FACTOR);
        }
        cl(&mut self.bm25_min_score, 0.0, 1.0);
        cl(&mut self.onto_rerank_boost, 0.0, 1.0);
        cl(&mut self.onto_rerank_max, 0.0, 1.0);
        cl(&mut self.onto_rerank_penalty, -1.0, 0.0);
        cl(&mut self.ce_blend, 0.0, 1.0);
        cl(&mut self.ce_blend_identifier, 0.0, 1.0);
        cl(&mut self.ce_blend_ordinal, 0.0, 1.0);
        cl(&mut self.ce_blend_temporal, 0.0, 1.0);
        cl(&mut self.ce_blend_people, 0.0, 1.0);
        cl(&mut self.ce_blend_keyword, 0.0, 1.0);
        cl(&mut self.ce_blend_exploratory, 0.0, 1.0);
        cl(&mut self.ce_blend_attribute, 0.0, 1.0);
        cl(&mut self.ce_blend_relational, 0.0, 1.0);
        cl(&mut self.ce_blend_abstract, 0.0, 1.0);
        cl(&mut self.ce_top_margin, 0.0, 1.0);
        cl(&mut self.query_coverage_weight, 0.0, 0.9);
        cl(&mut self.people_boost_max, 0.0, 1.0);
        cl(&mut self.scope_boost, 0.0, 1.0);
        cl(&mut self.objective_kappa, 0.0, 2.0);
        cl(&mut self.prf_weight, 0.0, 2.0);
        self.prf_docs = self.prf_docs.map(|v| v.clamp(1, 20));
        self.prf_terms = self.prf_terms.map(|v| v.clamp(1, 30));
        cl(&mut self.temporal_recall_boost, 0.0, 1.0);
        cl(&mut self.mmr_lambda_exploratory, 0.0, 1.0);
        cl(&mut self.mmr_lambda_abstract, 0.0, 1.0);
        cl(&mut self.mmr_lambda_relationship, 0.0, 1.0);
        cl(&mut self.density_linguistic_w, 0.0, 1.0);
        self
    }

    /// True if any reconsolidation re-encode layer is enabled (Layer 0 close always runs
    /// when `reconsolidation_enabled`, regardless of this).
    pub fn any_re_encode_layer(&self) -> bool {
        self.re_encode_graph_strengthen
            || self.re_encode_entity_enrich
            || self.re_encode_embedding_nudge
    }

    /// Returns `true` when the named recall signal is **enabled** (i.e. not in the
    /// `disabled_signals` set). An empty set (the default) means every signal runs —
    /// the `if` guards in recall.rs that call this are always `true` by default, so
    /// they add zero overhead when no signals are disabled.
    #[inline]
    pub fn signal_enabled(&self, id: &str) -> bool {
        !self.disabled_signals.contains(id)
    }

    /// Returns `true` when the named opt-in signal is switched on (in `enabled_signals`).
    #[inline]
    pub fn signal_opted_in(&self, id: &str) -> bool {
        self.enabled_signals.contains(id)
    }

    /// Whether linked memories are contextualised at ingest (`turn_context`;
    /// the engine default is on). The `turn_context` signal switches it off too, so an
    /// ablation arm can run it both ways from one build.
    #[inline]
    pub fn turn_context_enabled(&self) -> bool {
        self.turn_context.unwrap_or(true) && self.signal_enabled("turn_context")
    }

    /// Whether a contextualised turn's embedding carries the context too
    /// (`turn_context_embedding`; the engine default is off).
    #[inline]
    pub fn turn_context_embedding_enabled(&self) -> bool {
        self.turn_context_enabled() && self.turn_context_embedding.unwrap_or(false)
    }

    /// Whether `remember` writes derived episode links into linked memories
    /// (`turn_derivation`; the engine default is on). The `turn_derivation` signal
    /// switches it off too.
    #[inline]
    pub fn turn_derivation_enabled(&self) -> bool {
        self.turn_derivation.unwrap_or(true) && self.signal_enabled("turn_derivation")
    }

    /// Whether recall runs neighbour expansion (`neighbour_expansion`; the engine
    /// default is on). The `neighbour_expansion` signal switches it off too.
    #[inline]
    pub fn neighbour_expansion_enabled(&self) -> bool {
        self.neighbour_expansion.unwrap_or(true) && self.signal_enabled("neighbour_expansion")
    }

    /// How many top fused candidates neighbour expansion reads (`neighbour_expansion_top`).
    #[inline]
    pub fn neighbour_expansion_top_n(&self) -> usize {
        self.neighbour_expansion_top
            .unwrap_or(crate::constants::NEIGHBOUR_EXPANSION_TOP_DEFAULT)
            .clamp(1, crate::constants::NEIGHBOUR_EXPANSION_TOP_MAX)
    }

    /// Whether neighbour expansion also brings in each ranked turn's predecessor
    /// (`neighbour_expansion_predecessor`; the engine default is on).
    #[inline]
    pub fn neighbour_expansion_predecessor_enabled(&self) -> bool {
        self.neighbour_expansion_enabled() && self.neighbour_expansion_predecessor.unwrap_or(true)
    }

    /// Whether the cross-encoder dial is on (`use_reranking`, else
    /// [`crate::constants::RERANK_ENABLED_DEFAULT`]).
    #[inline]
    pub fn rerank_enabled(&self) -> bool {
        self.use_reranking
            .unwrap_or(crate::constants::RERANK_ENABLED_DEFAULT)
    }

    /// The fraction of its parent's score a successor enters the pool at.
    #[inline]
    pub fn neighbour_expansion_successor_decay(&self) -> f32 {
        self.neighbour_expansion_decay
            .and_then(unit_interval)
            .unwrap_or(crate::constants::NEIGHBOUR_EXPANSION_SCORE_DECAY)
    }

    /// The fraction of its parent's score a predecessor enters the pool at: the dial, else
    /// the reranked or unreranked default.
    #[inline]
    pub fn neighbour_expansion_predecessor_decay_value(&self) -> f32 {
        self.neighbour_expansion_predecessor_decay
            .and_then(unit_interval)
            .unwrap_or(if self.rerank_enabled() {
                crate::constants::NEIGHBOUR_EXPANSION_SCORE_DECAY
            } else {
                crate::constants::NEIGHBOUR_EXPANSION_PREDECESSOR_DECAY_UNRERANKED
            })
    }

    /// Whether a predecessor may only lift a candidate already in the pool.
    #[inline]
    pub fn neighbour_expansion_predecessor_lift_only_enabled(&self) -> bool {
        self.neighbour_expansion_predecessor_lift_only
            .unwrap_or(false)
    }

    /// Cross-encoder share of the Layer 5.3 blend for a query shape: `ce_blend` when set,
    /// else the shape's own dial, else its `constants::CE_BLEND_*` default.
    pub fn ce_share(&self, shape: crate::memory::query_parser::RerankShape) -> f32 {
        use crate::constants as c;
        use crate::memory::query_parser::RerankShape as S;
        // A global share overrides every shape except Abstract (decomposed), which keeps its
        // own share as a floor: the reranker is what reads abstract membership ("is a Redis
        // fix a performance improvement?"), so lowering every shape must not lower that one.
        // Only `ce_blend_abstract` lowers it.
        if let Some(all) = self.ce_blend {
            return match shape {
                S::Abstract => all.max(self.ce_blend_abstract.unwrap_or(c::CE_BLEND_ABSTRACT)),
                _ => all,
            };
        }
        let (dial, default) = match shape {
            S::Identifier => (self.ce_blend_identifier, c::CE_BLEND_IDENTIFIER),
            S::Ordinal => (self.ce_blend_ordinal, c::CE_BLEND_ORDINAL),
            S::Temporal => (self.ce_blend_temporal, c::CE_BLEND_TEMPORAL),
            S::People => (self.ce_blend_people, c::CE_BLEND_PEOPLE),
            S::Keyword => (self.ce_blend_keyword, c::CE_BLEND_KEYWORD),
            S::Exploratory => (self.ce_blend_exploratory, c::CE_BLEND_EXPLORATORY),
            S::Attribute => (self.ce_blend_attribute, c::CE_BLEND_ATTRIBUTE),
            S::Relational => (self.ce_blend_relational, c::CE_BLEND_RELATIONAL),
            S::Abstract => (self.ce_blend_abstract, c::CE_BLEND_ABSTRACT),
        };
        dial.unwrap_or(default)
    }

    /// Seed dials from process environment (`VELD_*`), overlaying [`Default`]. Used at
    /// `MemorySystem` construction. Unset vars keep the (inert) default. Result is
    /// [`sanitized`](Self::sanitized). Recognized vars:
    /// `VELD_RECONSOLIDATION_{ENABLED,WINDOW_SECS,GRAPH_STRENGTHEN,GRAPH_BOOST_SCALE,
    /// ENTITY_ENRICH,EMBEDDING_NUDGE,EMBEDDING_BLEND,MAX_ACTIVE_SHADOWS,
    /// WORKING_MEMORY_THRESHOLD}`,
    /// `VELD_DIALS_{USE_RERANKING,CANDIDATE_COUNT,RERANK_COUNT,RERANK_POOL,RERANK_MODEL,
    /// DATE_WINDOW_LEG,FUSION,GRAPH_CANDIDATES_ONLY,TURN_CONTEXT,TURN_CONTEXT_EMBEDDING,
    /// NEIGHBOUR_EXPANSION,NEIGHBOUR_EXPANSION_TOP,NEIGHBOUR_EXPANSION_PREDECESSOR}`.
    pub fn from_env() -> Self {
        fn env_bool(key: &str) -> Option<bool> {
            std::env::var(key).ok().map(|v| {
                let v = v.trim();
                v.eq_ignore_ascii_case("true") || v == "1"
            })
        }
        fn env_parse<T: std::str::FromStr>(key: &str) -> Option<T> {
            std::env::var(key).ok().and_then(|v| v.trim().parse().ok())
        }

        let mut d = Self::default();
        if let Some(v) = env_bool("VELD_RECONSOLIDATION_ENABLED") {
            d.reconsolidation_enabled = v;
        }
        if let Some(v) = env_parse::<i64>("VELD_RECONSOLIDATION_WINDOW_SECS") {
            d.reconsolidation_window_secs = v;
        }
        if let Some(v) = env_bool("VELD_RECONSOLIDATION_GRAPH_STRENGTHEN") {
            d.re_encode_graph_strengthen = v;
        }
        if let Some(v) = env_parse::<f32>("VELD_RECONSOLIDATION_GRAPH_BOOST_SCALE") {
            d.graph_boost_scale = v;
        }
        if let Some(v) = env_bool("VELD_RECONSOLIDATION_ENTITY_ENRICH") {
            d.re_encode_entity_enrich = v;
        }
        if let Some(v) = env_bool("VELD_RECONSOLIDATION_EMBEDDING_NUDGE") {
            d.re_encode_embedding_nudge = v;
        }
        if let Some(v) = env_parse::<f32>("VELD_RECONSOLIDATION_EMBEDDING_BLEND") {
            d.embedding_blend = v;
        }
        if let Some(v) = env_parse::<usize>("VELD_RECONSOLIDATION_MAX_ACTIVE_SHADOWS") {
            d.max_active_shadows = v;
        }
        if let Some(v) = env_parse::<u32>("VELD_RECONSOLIDATION_WORKING_MEMORY_THRESHOLD") {
            d.working_memory_threshold = v;
        }
        if let Some(v) = env_bool("VELD_DIALS_USE_RERANKING") {
            d.use_reranking = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_USE_MMR") {
            d.use_mmr = Some(v);
        }
        if let Some(v) = env_parse::<usize>("VELD_DIALS_CANDIDATE_COUNT") {
            d.candidate_count = Some(v);
        }
        if let Some(v) = env_parse::<usize>("VELD_DIALS_RERANK_COUNT") {
            d.rerank_count = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_TURN_CONTEXT") {
            d.turn_context = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_TURN_CONTEXT_EMBEDDING") {
            d.turn_context_embedding = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_TURN_DERIVATION") {
            d.turn_derivation = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_NEIGHBOUR_EXPANSION") {
            d.neighbour_expansion = Some(v);
        }
        if let Some(v) = env_parse::<usize>("VELD_DIALS_NEIGHBOUR_EXPANSION_TOP") {
            d.neighbour_expansion_top = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_NEIGHBOUR_EXPANSION_PREDECESSOR") {
            d.neighbour_expansion_predecessor = Some(v);
        }
        if let Some(v) = env_parse::<f32>("VELD_DIALS_NEIGHBOUR_EXPANSION_DECAY") {
            d.neighbour_expansion_decay = Some(v);
        }
        if let Some(v) = env_parse::<f32>("VELD_DIALS_NEIGHBOUR_EXPANSION_PREDECESSOR_DECAY") {
            d.neighbour_expansion_predecessor_decay = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_NEIGHBOUR_EXPANSION_PREDECESSOR_LIFT_ONLY") {
            d.neighbour_expansion_predecessor_lift_only = Some(v);
        }
        if let Some(v) = env_parse::<usize>("VELD_DIALS_RERANK_POOL") {
            d.rerank_pool = Some(v);
        }
        if let Ok(v) = std::env::var("VELD_DIALS_RERANK_MODEL") {
            d.rerank_model = Some(v);
        }
        if let Some(v) = env_bool("VELD_DIALS_DATE_WINDOW_LEG") {
            d.date_window_leg = Some(v);
        }
        // Empty is unset in both, as the recall gate passes an unused workflow input.
        if let Some(v) = std::env::var("VELD_DIALS_GRAPH_CANDIDATES_ONLY")
            .ok()
            .filter(|v| !v.trim().is_empty())
        {
            let v = v.trim();
            d.graph_candidates_only = Some(v.eq_ignore_ascii_case("true") || v == "1");
        }
        if let Ok(raw) = std::env::var("VELD_DIALS_FUSION") {
            if !raw.trim().is_empty() {
                d.fusion = FusionMode::parse(&raw);
                if d.fusion.is_none() {
                    tracing::warn!("VELD_DIALS_FUSION={raw:?} is neither flat nor rrf (ignored)");
                }
            }
        }
        // Recall sliders — VELD_TUNE_* (unset keeps the const default).
        d.rrf_k_outer = env_parse::<f32>("VELD_TUNE_RRF_K_OUTER").or(d.rrf_k_outer);
        d.rrf_k_decomp = env_parse::<f32>("VELD_TUNE_RRF_K_DECOMP").or(d.rrf_k_decomp);
        d.rrf_k_inner = env_parse::<f32>("VELD_TUNE_RRF_K_INNER").or(d.rrf_k_inner);
        d.secondary_rrf_ratio =
            env_parse::<f32>("VELD_TUNE_SECONDARY_RRF_RATIO").or(d.secondary_rrf_ratio);
        d.bm25_min_score = env_parse::<f32>("VELD_TUNE_BM25_MIN_SCORE").or(d.bm25_min_score);
        d.onto_rerank_boost =
            env_parse::<f32>("VELD_TUNE_ONTO_RERANK_BOOST").or(d.onto_rerank_boost);
        d.onto_rerank_max = env_parse::<f32>("VELD_TUNE_ONTO_RERANK_MAX").or(d.onto_rerank_max);
        d.onto_rerank_penalty =
            env_parse::<f32>("VELD_TUNE_ONTO_RERANK_PENALTY").or(d.onto_rerank_penalty);
        d.ce_blend = env_parse::<f32>("VELD_TUNE_CE_BLEND").or(d.ce_blend);
        d.ce_blend_identifier =
            env_parse::<f32>("VELD_TUNE_CE_BLEND_IDENTIFIER").or(d.ce_blend_identifier);
        d.ce_blend_ordinal = env_parse::<f32>("VELD_TUNE_CE_BLEND_ORDINAL").or(d.ce_blend_ordinal);
        d.ce_blend_temporal =
            env_parse::<f32>("VELD_TUNE_CE_BLEND_TEMPORAL").or(d.ce_blend_temporal);
        d.ce_blend_people = env_parse::<f32>("VELD_TUNE_CE_BLEND_PEOPLE").or(d.ce_blend_people);
        d.ce_blend_keyword = env_parse::<f32>("VELD_TUNE_CE_BLEND_KEYWORD").or(d.ce_blend_keyword);
        d.ce_blend_exploratory =
            env_parse::<f32>("VELD_TUNE_CE_BLEND_EXPLORATORY").or(d.ce_blend_exploratory);
        d.ce_blend_attribute =
            env_parse::<f32>("VELD_TUNE_CE_BLEND_ATTRIBUTE").or(d.ce_blend_attribute);
        d.ce_blend_relational =
            env_parse::<f32>("VELD_TUNE_CE_BLEND_RELATIONAL").or(d.ce_blend_relational);
        d.ce_blend_abstract =
            env_parse::<f32>("VELD_TUNE_CE_BLEND_ABSTRACT").or(d.ce_blend_abstract);
        d.ce_top_margin = env_parse::<f32>("VELD_TUNE_CE_TOP_MARGIN").or(d.ce_top_margin);
        d.query_coverage_weight =
            env_parse::<f32>("VELD_TUNE_QUERY_COVERAGE_WEIGHT").or(d.query_coverage_weight);
        d.people_boost_max = env_parse::<f32>("VELD_TUNE_PEOPLE_BOOST_MAX").or(d.people_boost_max);
        d.scope_boost = env_parse::<f32>("VELD_TUNE_SCOPE_BOOST").or(d.scope_boost);
        d.objective_kappa = env_parse::<f32>("VELD_TUNE_OBJECTIVE_KAPPA").or(d.objective_kappa);
        if let Some(v) = env_bool("VELD_DIALS_USE_PRF") {
            d.use_prf = Some(v);
        }
        d.prf_docs = env_parse::<usize>("VELD_TUNE_PRF_DOCS").or(d.prf_docs);
        d.prf_terms = env_parse::<usize>("VELD_TUNE_PRF_TERMS").or(d.prf_terms);
        d.prf_weight = env_parse::<f32>("VELD_TUNE_PRF_WEIGHT").or(d.prf_weight);
        d.temporal_recall_boost =
            env_parse::<f32>("VELD_TUNE_TEMPORAL_RECALL_BOOST").or(d.temporal_recall_boost);
        d.mmr_lambda_exploratory =
            env_parse::<f32>("VELD_TUNE_MMR_LAMBDA_EXPLORATORY").or(d.mmr_lambda_exploratory);
        d.mmr_lambda_abstract =
            env_parse::<f32>("VELD_TUNE_MMR_LAMBDA_ABSTRACT").or(d.mmr_lambda_abstract);
        d.mmr_lambda_relationship =
            env_parse::<f32>("VELD_TUNE_MMR_LAMBDA_RELATIONSHIP").or(d.mmr_lambda_relationship);
        d.density_linguistic_w =
            env_parse::<f32>("VELD_TUNE_DENSITY_LINGUISTIC_W").or(d.density_linguistic_w);
        // Disable-signals: VELD_DIALS_DISABLE_SIGNALS=id1,id2,...
        // Empty string or unset → empty set (every signal enabled, default behaviour).
        if let Ok(raw) = std::env::var("VELD_DIALS_DISABLE_SIGNALS") {
            d.disabled_signals = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
        }
        if let Ok(raw) = std::env::var("VELD_DIALS_ENABLE_SIGNALS") {
            d.enabled_signals = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
        }
        d.sanitized()
    }
}

#[cfg(test)]
mod space_weight_tests {
    use super::*;

    #[test]
    fn space_weights_keep_valid_spaces_and_clamp() {
        let mut dials = CognitiveDials::default();
        dials
            .space_weights
            .insert("minilm-l6-v2@384".to_string(), 7.0);
        dials.space_weights.insert("not a space".to_string(), 1.0);
        let dials = dials.sanitized();
        assert_eq!(dials.space_weights.len(), 1);
        assert_eq!(dials.space_weights["minilm-l6-v2@384"], 2.0);
    }

    #[test]
    fn space_candidates_keep_valid_spaces_and_clamp() {
        let mut dials = CognitiveDials::default();
        for (space, factor) in [
            ("minilm-l6-v2@384", 0.2),
            ("nomic-embed-text-v1.5@768", 100.0),
            ("unrecorded@512", f32::NAN),
            ("not a space", 4.0),
        ] {
            dials.space_candidates.insert(space.to_string(), factor);
        }
        let dials = dials.sanitized();
        assert_eq!(dials.space_candidates.len(), 2);
        assert_eq!(dials.space_candidates["minilm-l6-v2@384"], 1.0);
        assert_eq!(
            dials.space_candidates["nomic-embed-text-v1.5@768"],
            crate::memory::space_legs::MAX_CANDIDATE_FACTOR
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_inert() {
        let d = CognitiveDials::default();
        assert!(!d.reconsolidation_enabled);
        assert!(!d.any_re_encode_layer());
        assert!(d.refiner_mode.is_none());
        assert!(d.use_reranking.is_none());
        assert!(d.turn_context.is_none());
        assert!(d.turn_context_enabled());
        assert!(d.turn_context_embedding.is_none());
        assert!(!d.turn_context_embedding_enabled());
        assert!(d.neighbour_expansion.is_none());
        assert!(d.neighbour_expansion_enabled());
        assert_eq!(
            d.neighbour_expansion_top_n(),
            crate::constants::NEIGHBOUR_EXPANSION_TOP_DEFAULT
        );
        assert!(d.neighbour_expansion_predecessor.is_none());
        assert!(d.neighbour_expansion_predecessor_enabled());
        assert!(d.neighbour_expansion_decay.is_none());
        assert!(d.neighbour_expansion_predecessor_decay.is_none());
        assert!(d.neighbour_expansion_predecessor_lift_only.is_none());
        assert!(!d.neighbour_expansion_predecessor_lift_only_enabled());
        assert!(d.turn_derivation.is_none());
        assert!(d.turn_derivation_enabled());
        assert!(d.use_mmr.is_none());
        assert!(d.candidate_count.is_none());
        assert!(d.rerank_count.is_none());
        assert!(d.rerank_pool.is_none());
        assert!(d.rerank_model.is_none());
        assert!(d.rrf_weights.is_none());
        assert!(d.date_window_leg.is_none());
        assert!(d.fusion.is_none());
        assert!(d.graph_candidates_only.is_none());
        assert_eq!(
            d.reconsolidation_window_secs,
            crate::constants::RECONSOLIDATION_LABILE_WINDOW_SECS
        );
        // disabled_signals must be empty by default — every signal enabled.
        assert!(d.disabled_signals.is_empty());
    }

    #[test]
    fn ce_share_resolves_global_then_shape_then_constant() {
        use crate::memory::query_parser::RerankShape as S;
        let mut d = CognitiveDials::default();
        assert_eq!(
            d.ce_share(S::Exploratory),
            crate::constants::CE_BLEND_EXPLORATORY
        );
        assert_eq!(
            d.ce_share(S::Identifier),
            crate::constants::CE_BLEND_IDENTIFIER
        );
        d.ce_blend_relational = Some(0.5);
        assert_eq!(d.ce_share(S::Relational), 0.5);
        assert_eq!(d.ce_share(S::Abstract), crate::constants::CE_BLEND_ABSTRACT);
        d.ce_blend = Some(0.2);
        assert_eq!(d.ce_share(S::Relational), 0.2);
        assert_eq!(d.ce_share(S::Identifier), 0.2);
        assert_eq!(d.ce_share(S::Abstract), crate::constants::CE_BLEND_ABSTRACT);
        d.ce_blend = Some(0.6);
        assert_eq!(d.ce_share(S::Abstract), 0.6);
        d.ce_blend = Some(0.2);
        d.ce_blend_abstract = Some(0.3);
        assert_eq!(d.ce_share(S::Abstract), 0.3);
    }

    /// SD-1: With empty disabled_signals, signal_enabled returns true for every
    /// known signal ID (default behaviour is fully unchanged).
    #[test]
    fn signal_enabled_all_on_by_default() {
        let d = CognitiveDials::default();
        let all_ids = [
            "seq_proximity",
            "context_richness",
            "temporal_fact_density",
            "entity_confidence",
            "access_burstiness",
            "valence",
            "bm25_specificity_discount",
            "episode_tcm",
            "confidence_gate",
            "content_fallback",
            "mmr",
            "ordinal_cliff",
            "arousal",
            "valence_credibility",
            "session_continuity",
            "hebbian",
            "query_coverage",
            "people_density",
            "scope",
            "competition_place",
            "objective",
            "prf",
            "duplicate_derank",
            "entity_overlap",
            "temporal_topic_dedup",
            "temporal_fact_boost",
            "temporal_fact_untimed_fallback",
            "turn_context",
            "turn_derivation",
            "neighbour_expansion",
            "ce_top_order",
        ];
        for id in &all_ids {
            assert!(
                d.signal_enabled(id),
                "signal '{}' must be enabled by default (empty disabled_signals)",
                id
            );
        }
    }

    /// SD-2: Constructing dials with disabled_signals containing specific IDs causes
    /// signal_enabled to return false for those IDs and true for all others.
    #[test]
    fn signal_enabled_respects_disabled_set() {
        let mut disabled = HashSet::new();
        disabled.insert("seq_proximity".to_string());
        disabled.insert("valence".to_string());

        let d = CognitiveDials {
            disabled_signals: disabled,
            ..Default::default()
        };

        // These two must be disabled.
        assert!(
            !d.signal_enabled("seq_proximity"),
            "seq_proximity should be disabled"
        );
        assert!(!d.signal_enabled("valence"), "valence should be disabled");

        // All others must remain enabled.
        for id in &[
            "context_richness",
            "temporal_fact_density",
            "entity_confidence",
            "access_burstiness",
            "bm25_specificity_discount",
            "episode_tcm",
            "confidence_gate",
            "content_fallback",
            "mmr",
            "ordinal_cliff",
            "arousal",
            "valence_credibility",
            "session_continuity",
            "hebbian",
        ] {
            assert!(
                d.signal_enabled(id),
                "signal '{}' must still be enabled",
                id
            );
        }
    }

    /// Opt-in signals stay off unless `enabled_signals` names them.
    #[test]
    fn opt_in_signals_are_off_by_default() {
        let d = CognitiveDials::default();
        for id in [
            "topic_dedup_topical",
            "competition_demote",
            "rerank_context",
        ] {
            assert!(!d.signal_opted_in(id), "{id}");
        }
        let d = CognitiveDials {
            enabled_signals: HashSet::from(["rerank_context".to_string()]),
            ..Default::default()
        };
        assert!(d.signal_opted_in("rerank_context"));
        assert!(!d.signal_opted_in("competition_demote"));
    }

    /// SD-3: VELD_DIALS_DISABLE_SIGNALS env var is parsed and produces the correct
    /// disabled set; all other env-reading behaviour is unchanged.
    #[test]
    fn from_env_parses_disable_signals() {
        // Temporarily set the env var for this test only. This is safe because
        // cargo test runs each #[test] in the same process, but serial tests
        // that set+unset the same var are racey only when run in parallel;
        // here we use a unique-enough var name and restore it after the call.
        std::env::set_var("VELD_DIALS_DISABLE_SIGNALS", "seq_proximity,valence");
        let d = CognitiveDials::from_env();
        std::env::remove_var("VELD_DIALS_DISABLE_SIGNALS");

        assert!(
            !d.signal_enabled("seq_proximity"),
            "seq_proximity must be disabled via env"
        );
        assert!(
            !d.signal_enabled("valence"),
            "valence must be disabled via env"
        );
        assert!(d.signal_enabled("arousal"), "arousal must remain enabled");
        assert!(d.signal_enabled("hebbian"), "hebbian must remain enabled");
        // Default reconsolidation state must be preserved.
        assert!(!d.reconsolidation_enabled);
    }

    #[test]
    fn sanitized_clamps_out_of_range() {
        let d = CognitiveDials {
            reconsolidation_window_secs: 10,
            graph_boost_scale: 5.0,
            embedding_blend: 0.9,
            candidate_count: Some(100_000),
            rerank_count: Some(0),
            rerank_pool: Some(5),
            rrf_weights: Some((2.0, -1.0, 0.5)),
            ..Default::default()
        }
        .sanitized();
        assert_eq!(d.rerank_pool, Some(10));
        assert_eq!(d.reconsolidation_window_secs, 30);
        assert_eq!(d.graph_boost_scale, 1.0);
        assert_eq!(d.embedding_blend, 0.5);
        assert_eq!(d.candidate_count, Some(1000));
        assert_eq!(d.rerank_count, Some(1));
        assert_eq!(d.rrf_weights, Some((1.0, 0.0, 0.5)));

        let none = CognitiveDials {
            neighbour_expansion_top: Some(0),
            ..Default::default()
        }
        .sanitized();
        assert_eq!(none.neighbour_expansion_top, Some(1));
        let wide = CognitiveDials {
            neighbour_expansion_top: Some(10_000),
            ..Default::default()
        }
        .sanitized();
        assert_eq!(
            wide.neighbour_expansion_top,
            Some(crate::constants::NEIGHBOUR_EXPANSION_TOP_MAX)
        );
    }

    #[test]
    fn the_predecessor_leg_needs_neighbour_expansion_on() {
        let d = CognitiveDials {
            neighbour_expansion: Some(false),
            neighbour_expansion_predecessor: Some(true),
            ..Default::default()
        };
        assert!(!d.neighbour_expansion_enabled());
        assert!(!d.neighbour_expansion_predecessor_enabled());
        let on = CognitiveDials {
            neighbour_expansion_predecessor: Some(true),
            ..Default::default()
        };
        assert!(on.neighbour_expansion_predecessor_enabled());
    }

    #[test]
    fn the_predecessor_decay_follows_the_rerank_dial_until_set() {
        use crate::constants::{
            NEIGHBOUR_EXPANSION_PREDECESSOR_DECAY_UNRERANKED as UNRERANKED,
            NEIGHBOUR_EXPANSION_SCORE_DECAY as RERANKED,
        };
        let off = CognitiveDials {
            use_reranking: Some(false),
            ..Default::default()
        };
        assert_eq!(
            off.neighbour_expansion_predecessor_decay_value(),
            UNRERANKED
        );
        assert_eq!(off.neighbour_expansion_successor_decay(), RERANKED);
        let on = CognitiveDials {
            use_reranking: Some(true),
            ..Default::default()
        };
        assert_eq!(on.neighbour_expansion_predecessor_decay_value(), RERANKED);
        let set = CognitiveDials {
            use_reranking: Some(false),
            neighbour_expansion_predecessor_decay: Some(0.3),
            neighbour_expansion_decay: Some(0.8),
            ..Default::default()
        };
        assert_eq!(set.neighbour_expansion_predecessor_decay_value(), 0.3);
        assert_eq!(set.neighbour_expansion_successor_decay(), 0.8);
    }

    #[test]
    fn a_neighbour_decay_is_clamped_to_the_unit_interval() {
        let d = CognitiveDials {
            neighbour_expansion_decay: Some(1.5),
            neighbour_expansion_predecessor_decay: Some(f32::NAN),
            ..Default::default()
        }
        .sanitized();
        assert_eq!(d.neighbour_expansion_decay, Some(1.0));
        assert_eq!(d.neighbour_expansion_predecessor_decay, None);
    }

    /// The reranker dials round-trip through the JSON the `/api/dials` routes carry, and
    /// sanitising keeps a registry id, trims it, and drops an unknown or empty one.
    #[test]
    fn rerank_model_and_count_round_trip_and_sanitise() {
        let set = CognitiveDials {
            rerank_model: Some("  ms-marco-MiniLM-L-6-v2 ".to_string()),
            rerank_count: Some(30),
            ..Default::default()
        };
        let json = serde_json::to_string(&set).unwrap();
        let back: CognitiveDials = serde_json::from_str(&json).unwrap();
        let back = back.sanitized();
        assert_eq!(back.rerank_model.as_deref(), Some("ms-marco-MiniLM-L-6-v2"));
        assert_eq!(back.rerank_count, Some(30));

        let unknown = CognitiveDials {
            rerank_model: Some("no-such-reranker".to_string()),
            ..Default::default()
        }
        .sanitized();
        assert_eq!(unknown.rerank_model, None);

        let empty = CognitiveDials {
            rerank_model: Some("   ".to_string()),
            ..Default::default()
        }
        .sanitized();
        assert_eq!(empty.rerank_model, None);
    }

    #[test]
    fn fusion_dial_parses_and_round_trips() {
        assert_eq!(FusionMode::parse(" RRF "), Some(FusionMode::Rrf));
        assert_eq!(FusionMode::parse("flat"), Some(FusionMode::Flat));
        assert_eq!(FusionMode::parse("sum"), None);
        let d: CognitiveDials = serde_json::from_str(r#"{"fusion": "rrf"}"#).unwrap();
        assert_eq!(d.fusion, Some(FusionMode::Rrf));
        let json = serde_json::to_string(&d).unwrap();
        assert!(json.contains(r#""fusion":"rrf""#), "{json}");
        let older: CognitiveDials = serde_json::from_str("{}").unwrap();
        assert_eq!(older.fusion, None);
    }

    #[test]
    fn json_forward_compat_missing_fields_default() {
        // An older persisted blob that only had the master toggle must still decode.
        let json = r#"{"reconsolidation_enabled": true}"#;
        let d: CognitiveDials = serde_json::from_str(json).expect("decode partial dials");
        assert!(d.reconsolidation_enabled);
        assert_eq!(
            d.reconsolidation_window_secs,
            crate::constants::RECONSOLIDATION_LABILE_WINDOW_SECS
        );
        assert!(d.refiner_mode.is_none());
    }
}
