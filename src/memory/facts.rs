//! Semantic Fact Storage
//!
//! Persistent storage for semantic facts extracted from episodic memories.
//! Facts represent durable knowledge distilled from multiple experiences.
//!
//! Storage schema:
//! - `facts:{user_id}:{fact_id}` - Primary fact storage
//! - `facts_by_entity:{user_id}:{entity}:{fact_id}` - Entity index for fast lookup
//! - `facts_by_type:{user_id}:{type}:{fact_id}` - Type index
//! - `facts_embedding:{user_id}:{fact_id}` - Embedding vector, then the [`SpaceId`] it is in

use anyhow::Result;
#[cfg(feature = "rocksdb")]
use rocksdb::DB;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::compression::{FactType, PurgeReason, SemanticFact};
use super::fact_gate::TextVectors;
use super::types::MemoryId;
use crate::embeddings::space::SpaceId;
use crate::similarity::bars::SimilarityBar;

/// Response for fact queries
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactQueryResponse {
    pub facts: Vec<SemanticFact>,
    pub total: usize,
}

/// Statistics about semantic facts
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FactStats {
    pub total_facts: usize,
    pub by_type: std::collections::HashMap<String, usize>,
    pub avg_confidence: f32,
    pub avg_support: f32,
}

/// How far a fact's confidence decay has been applied (see
/// [`SemanticFactStore::apply_decay`]). `last_decayed_at` is `None` until a step is recorded,
/// and decay then runs from the end of the grace period.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct FactDecayState {
    #[serde(default)]
    last_decayed_at: Option<chrono::DateTime<chrono::Utc>>,
}

/// Pre-bi-temporal `SemanticFact` shape (the OLDEST on-disk format). Used as
/// a fallback when decoding records written before `valid_from` / `valid_until`
/// / `superseded_by` / `supersedes` were appended to the struct.
///
/// Decoder chain on read: current shape → [`LegacySemanticFactV2`] (bi-temporal
/// but pre-purge) → `LegacySemanticFactV1` (pre-bi-temporal).
///
/// bincode 2 with `config::standard()` is positional — `#[serde(default)]`
/// does NOT cover trailing fields. We must explicitly decode against the
/// old shape, then promote the result via [`LegacySemanticFactV1::upgrade`].
#[derive(Deserialize)]
struct LegacySemanticFactV1 {
    id: String,
    fact: String,
    confidence: f32,
    support_count: usize,
    source_memories: Vec<MemoryId>,
    related_entities: Vec<String>,
    created_at: chrono::DateTime<chrono::Utc>,
    last_reinforced: chrono::DateTime<chrono::Utc>,
    fact_type: FactType,
}

impl LegacySemanticFactV1 {
    fn upgrade(self) -> SemanticFact {
        SemanticFact {
            id: self.id,
            fact: self.fact,
            confidence: self.confidence,
            support_count: self.support_count,
            source_memories: self.source_memories,
            related_entities: self.related_entities,
            created_at: self.created_at,
            last_reinforced: self.last_reinforced,
            fact_type: self.fact_type,
            valid_from: None,
            valid_until: None,
            superseded_by: None,
            supersedes: Vec::new(),
            purged_at: None,
            purge_reason: None,
        }
    }
}

/// Bi-temporal-but-pre-purge `SemanticFact` shape. Used as a fallback for
/// records written between the bi-temporal landing and the
/// `purged_at` / `purge_reason` schema bump.
#[derive(Deserialize)]
struct LegacySemanticFactV2 {
    id: String,
    fact: String,
    confidence: f32,
    support_count: usize,
    source_memories: Vec<MemoryId>,
    related_entities: Vec<String>,
    created_at: chrono::DateTime<chrono::Utc>,
    last_reinforced: chrono::DateTime<chrono::Utc>,
    fact_type: FactType,
    #[serde(default)]
    valid_from: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(default)]
    valid_until: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(default)]
    superseded_by: Option<String>,
    #[serde(default)]
    supersedes: Vec<String>,
}

impl LegacySemanticFactV2 {
    fn upgrade(self) -> SemanticFact {
        SemanticFact {
            id: self.id,
            fact: self.fact,
            confidence: self.confidence,
            support_count: self.support_count,
            source_memories: self.source_memories,
            related_entities: self.related_entities,
            created_at: self.created_at,
            last_reinforced: self.last_reinforced,
            fact_type: self.fact_type,
            valid_from: self.valid_from,
            valid_until: self.valid_until,
            superseded_by: self.superseded_by,
            supersedes: self.supersedes,
            purged_at: None,
            purge_reason: None,
        }
    }
}

/// `SemanticFact` as written while `PurgeReason` was internally tagged: bincode wrote
/// the reason as a struct, its `kind` string first and then that kind's fields.
#[derive(Deserialize)]
struct LegacySemanticFactV3 {
    id: String,
    fact: String,
    confidence: f32,
    support_count: usize,
    source_memories: Vec<MemoryId>,
    related_entities: Vec<String>,
    created_at: chrono::DateTime<chrono::Utc>,
    last_reinforced: chrono::DateTime<chrono::Utc>,
    fact_type: FactType,
    valid_from: Option<chrono::DateTime<chrono::Utc>>,
    valid_until: Option<chrono::DateTime<chrono::Utc>>,
    superseded_by: Option<String>,
    supersedes: Vec<String>,
    purged_at: Option<chrono::DateTime<chrono::Utc>>,
    purge_reason: Option<StructTaggedPurgeReason>,
}

impl LegacySemanticFactV3 {
    fn upgrade(self) -> SemanticFact {
        SemanticFact {
            id: self.id,
            fact: self.fact,
            confidence: self.confidence,
            support_count: self.support_count,
            source_memories: self.source_memories,
            related_entities: self.related_entities,
            created_at: self.created_at,
            last_reinforced: self.last_reinforced,
            fact_type: self.fact_type,
            valid_from: self.valid_from,
            valid_until: self.valid_until,
            superseded_by: self.superseded_by,
            supersedes: self.supersedes,
            purged_at: self.purged_at,
            purge_reason: self.purge_reason.map(|r| r.0),
        }
    }
}

/// A `PurgeReason` in the internally tagged binary layout; decode-only.
struct StructTaggedPurgeReason(PurgeReason);

impl<'de> Deserialize<'de> for StructTaggedPurgeReason {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = StructTaggedPurgeReason;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a purge-reason kind followed by that kind's fields")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                let kind: String = seq
                    .next_element()?
                    .ok_or_else(|| A::Error::invalid_length(0, &self))?;
                Ok(StructTaggedPurgeReason(match kind.as_str() {
                    "user_request" => PurgeReason::UserRequest,
                    "admin_cleanup" => PurgeReason::AdminCleanup,
                    "pattern_match" => PurgeReason::PatternMatch {
                        pattern_hash: seq
                            .next_element()?
                            .ok_or_else(|| A::Error::invalid_length(1, &self))?,
                    },
                    "confidence_floor" => PurgeReason::ConfidenceFloor {
                        threshold: seq
                            .next_element()?
                            .ok_or_else(|| A::Error::invalid_length(1, &self))?,
                    },
                    other => {
                        return Err(A::Error::unknown_variant(
                            other,
                            &[
                                "user_request",
                                "admin_cleanup",
                                "pattern_match",
                                "confidence_floor",
                            ],
                        ))
                    }
                }))
            }
        }

        deserializer.deserialize_tuple(2, Visitor)
    }
}

/// Decode a `SemanticFact` from RocksDB bytes with a fallback chain: current shape →
/// V3 (struct-tagged purge reason) → V2 (bi-temporal, no purge) → V1 (pre-bi-temporal). Returns
/// `(fact, is_legacy)` — when `is_legacy` is true, callers may opt to re-write
/// the record in the current shape to amortize future reads. Matches the
/// [crate::memory::storage::deserialize_with_fallback] pattern on `Memory`.
fn decode_semantic_fact_with_fallback(data: &[u8]) -> Result<(SemanticFact, bool)> {
    match bincode::serde::decode_from_slice::<SemanticFact, _>(data, bincode::config::standard()) {
        Ok((fact, _)) => Ok((fact, false)),
        Err(current_err) => {
            if let Ok((v3, read)) = bincode::serde::decode_from_slice::<LegacySemanticFactV3, _>(
                data,
                bincode::config::standard(),
            ) {
                if read == data.len() {
                    tracing::debug!(
                        "Migrated SemanticFact from struct-tagged purge_reason v3 shape"
                    );
                    return Ok((v3.upgrade(), true));
                }
            }
            // A legacy shape must consume the whole record: a newer record decoded as its prefix silently drops purged_at.
            if let Ok((v2, read)) = bincode::serde::decode_from_slice::<LegacySemanticFactV2, _>(
                data,
                bincode::config::standard(),
            ) {
                if read == data.len() {
                    tracing::debug!("Migrated SemanticFact from pre-purge v2 shape");
                    return Ok((v2.upgrade(), true));
                }
            }
            let (legacy, read): (LegacySemanticFactV1, _) =
                bincode::serde::decode_from_slice(data, bincode::config::standard())?;
            if read != data.len() {
                anyhow::bail!("SemanticFact matches no known shape: {current_err}");
            }
            tracing::debug!("Migrated SemanticFact from pre-bi-temporal v1 shape");
            Ok((legacy.upgrade(), true))
        }
    }
}

/// Decodes a stored `SemanticFact`, legacy shapes included, for the merge GC's citation
/// check, on either engine.
pub(super) fn decode_for_gc(data: &[u8]) -> anyhow::Result<SemanticFact> {
    decode_semantic_fact_with_fallback(data).map(|(fact, _)| fact)
}

/// Universal active-fact predicate used by every "currently-true" reader path
/// in [`SemanticFactStore`]. Excludes BOTH bi-temporally expired AND
/// administratively purged facts. Centralized so that adding future state
/// dimensions flows through one call site.
///
/// Direct delegate to [`super::compression::is_active`] kept here for ergonomic
/// access from this module without an additional import at every call site.
fn fact_is_active(fact: &SemanticFact, now: chrono::DateTime<chrono::Utc>) -> bool {
    super::compression::is_active(fact, now)
}

/// Returns `true` if the fact was valid at the given instant `at`:
/// `valid_from <= at` (or `valid_from` is None, treated as `created_at`)
/// AND (`valid_until` is None OR `valid_until > at`).
fn fact_is_valid_at(fact: &SemanticFact, at: chrono::DateTime<chrono::Utc>) -> bool {
    let from = fact.valid_from.unwrap_or(fact.created_at);
    if from > at {
        return false;
    }
    match fact.valid_until {
        Some(until) => until > at,
        None => true,
    }
}

/// What [`SemanticFactStore::ingest_candidate`] decided about one extracted fact. Every
/// variant reports writes already made.
#[derive(Debug, Clone)]
pub enum FactIngestOutcome {
    /// Matched an active fact and brought source memories it did not cite: reinforced.
    Reinforced {
        fact: SemanticFact,
        confidence_before: f32,
    },
    /// Matched an active fact without new evidence: nothing written.
    AlreadyAttested { fact_id: String },
    /// Matched a superseded, expired or purged fact: nothing written, and it stays retired.
    MatchedInactive {
        fact_id: String,
        superseded_by: Option<String>,
    },
    /// New and contradicting nothing: stored active.
    Stored { fact: SemanticFact },
    /// Contradicted an active fact and won: the loser is superseded, the winner stored.
    Superseded {
        winner: SemanticFact,
        loser_id: String,
    },
    /// Contradicted a better-supported fact and lost: stored superseded, for the record.
    Rejected {
        loser: SemanticFact,
        winner_id: String,
    },
}

impl FactIngestOutcome {
    /// The fact newly written and active: the only one a caller may connect to the graph or
    /// report as extracted. A rejected newcomer is excluded, or the losing claim would stay
    /// reachable by traversal.
    pub fn newly_active_fact(&self) -> Option<&SemanticFact> {
        match self {
            Self::Stored { fact } => Some(fact),
            Self::Superseded { winner, .. } => Some(winner),
            _ => None,
        }
    }

    /// The reinforced fact and its confidence before reinforcement.
    pub fn reinforced_fact(&self) -> Option<(&SemanticFact, f32)> {
        match self {
            Self::Reinforced {
                fact,
                confidence_before,
            } => Some((fact, *confidence_before)),
            _ => None,
        }
    }
}

/// Storage for semantic facts with indexing
pub struct SemanticFactStore {
    /// Default-keyspace rows under `facts:`/`facts_by_*:`/`facts_embedding:`
    /// prefixes, so this binds the DEFAULT keyspace handle — never `kv`.
    store: Arc<dyn crate::storage::KeyValueStore>,
}

impl SemanticFactStore {
    /// Create a new fact store backed by RocksDB
    #[cfg(feature = "rocksdb")]
    pub fn new(db: Arc<DB>) -> Self {
        Self {
            store: Arc::new(crate::storage::legacy_rocksdb::RocksDbDefaultKeyValueStore::new(db)),
        }
    }

    /// Bind a handle directly — the constructor a backend-agnostic caller uses.
    pub fn with_store(store: Arc<dyn crate::storage::KeyValueStore>) -> Self {
        Self { store }
    }

    /// Store a semantic fact
    pub fn store(&self, user_id: &str, fact: &SemanticFact) -> Result<()> {
        self.store.put_many(&Self::record_pairs(user_id, fact)?)
    }

    /// The primary row of a fact plus its entity and type index rows.
    fn record_pairs(user_id: &str, fact: &SemanticFact) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut pairs = vec![Self::primary_pair(user_id, fact)?];
        for entity in &fact.related_entities {
            let entity_key = format!(
                "facts_by_entity:{}:{}:{}",
                user_id,
                entity.to_lowercase(),
                fact.id
            );
            pairs.push((entity_key.into_bytes(), fact.id.as_bytes().to_vec()));
        }
        let type_key = format!("facts_by_type:{}:{:?}:{}", user_id, fact.fact_type, fact.id);
        pairs.push((type_key.into_bytes(), fact.id.as_bytes().to_vec()));
        Ok(pairs)
    }

    fn primary_pair(user_id: &str, fact: &SemanticFact) -> Result<(Vec<u8>, Vec<u8>)> {
        let key = format!("facts:{}:{}", user_id, fact.id);
        let value = bincode::serde::encode_to_vec(fact, bincode::config::standard())?;
        Ok((key.into_bytes(), value))
    }

    /// The space follows the vector, so a build that knows only the vector still reads the row,
    /// and a row such a build writes names no space.
    fn embedding_pair(
        user_id: &str,
        fact_id: &str,
        embedding: &[f32],
        space: &SpaceId,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let key = format!("facts_embedding:{user_id}:{fact_id}");
        let config = bincode::config::standard();
        let mut value = bincode::serde::encode_to_vec(embedding, config)?;
        value.extend(bincode::serde::encode_to_vec(space, config)?);
        Ok((key.into_bytes(), value))
    }

    /// Store multiple facts in a batch
    pub fn store_batch(&self, user_id: &str, facts: &[SemanticFact]) -> Result<usize> {
        let mut stored = 0;
        for fact in facts {
            if self.store(user_id, fact).is_ok() {
                stored += 1;
            }
        }
        Ok(stored)
    }

    /// Get a fact by ID
    pub fn get(&self, user_id: &str, fact_id: &str) -> Result<Option<SemanticFact>> {
        let key = format!("facts:{}:{}", user_id, fact_id);
        match self.store.get_bytes(key.as_bytes())? {
            Some(data) => {
                let (fact, _is_legacy) = decode_semantic_fact_with_fallback(&data)?;
                Ok(Some(fact))
            }
            None => Ok(None),
        }
    }

    /// Update an existing fact (for reinforcement). The entity and type indices are rebuilt,
    /// since the update may change the fact's entities or type.
    pub fn update(&self, user_id: &str, fact: &SemanticFact) -> Result<()> {
        if let Some(old) = self.get(user_id, &fact.id)? {
            for entity in &old.related_entities {
                let entity_key = format!(
                    "facts_by_entity:{}:{}:{}",
                    user_id,
                    entity.to_lowercase(),
                    fact.id
                );
                self.store.delete_bytes(entity_key.as_bytes())?;
            }
            let type_key = format!("facts_by_type:{}:{:?}:{}", user_id, old.fact_type, fact.id);
            self.store.delete_bytes(type_key.as_bytes())?;
        }
        self.store(user_id, fact)
    }

    /// Delete a fact
    pub fn delete(&self, user_id: &str, fact_id: &str) -> Result<bool> {
        // Get fact first to clean up indices
        if let Some(fact) = self.get(user_id, fact_id)? {
            // Delete entity indices
            for entity in &fact.related_entities {
                let entity_key = format!(
                    "facts_by_entity:{}:{}:{}",
                    user_id,
                    entity.to_lowercase(),
                    fact_id
                );
                self.store.delete_bytes(entity_key.as_bytes())?;
            }

            // Delete type index
            let type_name = format!("{:?}", fact.fact_type);
            let type_key = format!("facts_by_type:{}:{}:{}", user_id, type_name, fact_id);
            self.store.delete_bytes(type_key.as_bytes())?;

            // Delete primary record
            let key = format!("facts:{}:{}", user_id, fact_id);
            self.store.delete_bytes(key.as_bytes())?;

            // Delete embedding if present
            let _ = self.delete_embedding(user_id, fact_id);

            self.store
                .delete_bytes(Self::decay_state_key(user_id, fact_id).as_bytes())?;

            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// List all currently-active facts for a user (excludes expired AND purged).
    pub fn list(&self, user_id: &str, limit: usize) -> Result<Vec<SemanticFact>> {
        self.list_filtered(user_id, limit, false)
    }

    /// List facts for a user. When `include_inactive` is true the result also
    /// contains bi-temporally expired AND administratively purged facts —
    /// reserved for forensic / MIF-export / restore-replay paths. Active
    /// reader paths should call [`Self::list`].
    pub fn list_filtered(
        &self,
        user_id: &str,
        limit: usize,
        include_inactive: bool,
    ) -> Result<Vec<SemanticFact>> {
        let prefix = format!("facts:{}:", user_id);
        let mut facts = Vec::new();
        let now = chrono::Utc::now();

        // scan_prefix enforces the bound; the hand-written break is gone.
        for (key, value) in self.store.scan_prefix(prefix.as_bytes(), None)? {
            let key_str = String::from_utf8_lossy(&key);

            // Skip index keys (they contain extra colons)
            if key_str.matches(':').count() > 2 {
                continue;
            }

            if let Ok((fact, _is_legacy)) = decode_semantic_fact_with_fallback(&value) {
                if !include_inactive && !fact_is_active(&fact, now) {
                    continue;
                }
                facts.push(fact);
                if facts.len() >= limit {
                    break;
                }
            }
        }

        // Sort by confidence (highest first); id breaks ties so the order is repeatable
        facts.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.id.cmp(&b.id))
        });

        Ok(facts)
    }

    /// Find currently-active facts by related entity (excludes expired AND purged).
    pub fn find_by_entity(
        &self,
        user_id: &str,
        entity: &str,
        limit: usize,
    ) -> Result<Vec<SemanticFact>> {
        self.find_by_entity_filtered(user_id, entity, limit, false)
    }

    /// Find facts by related entity. When `include_inactive` is true the
    /// result also contains expired AND purged facts (forensic / MIF paths).
    pub fn find_by_entity_filtered(
        &self,
        user_id: &str,
        entity: &str,
        limit: usize,
        include_inactive: bool,
    ) -> Result<Vec<SemanticFact>> {
        let prefix = format!("facts_by_entity:{}:{}:", user_id, entity.to_lowercase());
        let mut facts = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();
        let now = chrono::Utc::now();

        // scan_prefix enforces the bound; the hand-written break is gone.
        for (_key, value) in self.store.scan_prefix(prefix.as_bytes(), None)? {
            let fact_id = String::from_utf8_lossy(&value);
            if seen_ids.insert(fact_id.to_string()) {
                if let Some(fact) = self.get(user_id, &fact_id)? {
                    if !include_inactive && !fact_is_active(&fact, now) {
                        continue;
                    }
                    facts.push(fact);
                    if facts.len() >= limit {
                        break;
                    }
                }
            }
        }

        Ok(facts)
    }

    /// Find currently-active facts by type (excludes expired AND purged).
    pub fn find_by_type(
        &self,
        user_id: &str,
        fact_type: FactType,
        limit: usize,
    ) -> Result<Vec<SemanticFact>> {
        self.find_by_type_filtered(user_id, fact_type, limit, false)
    }

    /// Find facts by type. When `include_inactive` is true the result also
    /// contains expired AND purged facts (forensic / MIF paths).
    pub fn find_by_type_filtered(
        &self,
        user_id: &str,
        fact_type: FactType,
        limit: usize,
        include_inactive: bool,
    ) -> Result<Vec<SemanticFact>> {
        let type_name = format!("{:?}", fact_type);
        let prefix = format!("facts_by_type:{}:{}:", user_id, type_name);
        let mut facts = Vec::new();
        let now = chrono::Utc::now();

        // scan_prefix enforces the bound; the hand-written break is gone.
        for (_key, value) in self.store.scan_prefix(prefix.as_bytes(), None)? {
            let fact_id = String::from_utf8_lossy(&value);
            if let Some(fact) = self.get(user_id, &fact_id)? {
                if !include_inactive && !fact_is_active(&fact, now) {
                    continue;
                }
                facts.push(fact);
                if facts.len() >= limit {
                    break;
                }
            }
        }

        Ok(facts)
    }

    /// Search currently-active facts by keyword (excludes expired AND purged).
    pub fn search(&self, user_id: &str, query: &str, limit: usize) -> Result<Vec<SemanticFact>> {
        self.search_filtered(user_id, query, limit, false)
    }

    /// Search facts by keyword. When `include_inactive` is true the result
    /// also contains expired AND purged facts (forensic / MIF paths).
    pub fn search_filtered(
        &self,
        user_id: &str,
        query: &str,
        limit: usize,
        include_inactive: bool,
    ) -> Result<Vec<SemanticFact>> {
        let query_lower = query.to_lowercase();
        let all_facts = self.list_filtered(user_id, 1000, include_inactive)?;

        let mut matching: Vec<SemanticFact> = all_facts
            .into_iter()
            .filter(|f| f.fact.to_lowercase().contains(&query_lower))
            .collect();

        matching.truncate(limit);
        Ok(matching)
    }

    /// Return facts that were valid at the given instant `at` (point-in-time
    /// query). A fact is valid at `at` when `valid_from <= at` and
    /// `valid_until` is `None` or strictly after `at`. Facts without an
    /// explicit `valid_from` use `created_at` as the start of their window.
    ///
    /// **Administrative-purge override** (security): facts with `purged_at`
    /// set are ALWAYS excluded, regardless of whether `at` predates the
    /// purge timestamp. Time-travel queries must not become an oracle for
    /// purged content (see `evaluations/breakers-revised-plan-p1-...json`
    /// TIME-TRAVEL-LEAK).
    pub fn as_of(
        &self,
        user_id: &str,
        at: chrono::DateTime<chrono::Utc>,
        limit: usize,
    ) -> Result<Vec<SemanticFact>> {
        let prefix = format!("facts:{}:", user_id);
        let mut facts = Vec::new();

        // scan_prefix enforces the bound; the hand-written break is gone.
        for (key, value) in self.store.scan_prefix(prefix.as_bytes(), None)? {
            let key_str = String::from_utf8_lossy(&key);
            if key_str.matches(':').count() > 2 {
                continue;
            }

            if let Ok((fact, _is_legacy)) = decode_semantic_fact_with_fallback(&value) {
                if fact.purged_at.is_some() {
                    continue;
                }
                if fact_is_valid_at(&fact, at) {
                    facts.push(fact);
                    if facts.len() >= limit {
                        break;
                    }
                }
            }
        }

        facts.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(facts)
    }

    /// Get statistics about stored facts
    pub fn stats(&self, user_id: &str) -> Result<FactStats> {
        let facts = self.list(user_id, 10000)?;

        if facts.is_empty() {
            return Ok(FactStats::default());
        }

        let mut by_type: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut total_confidence: f32 = 0.0;
        let mut total_support: usize = 0;

        for fact in &facts {
            let type_name = format!("{:?}", fact.fact_type);
            *by_type.entry(type_name).or_insert(0) += 1;
            total_confidence += fact.confidence;
            total_support += fact.support_count;
        }

        let count = facts.len();
        Ok(FactStats {
            total_facts: count,
            by_type,
            avg_confidence: total_confidence / count as f32,
            avg_support: total_support as f32 / count as f32,
        })
    }

    /// Find facts that should decay (no reinforcement for too long)
    pub fn find_decaying_facts(
        &self,
        user_id: &str,
        max_age_days: i64,
    ) -> Result<Vec<SemanticFact>> {
        let cutoff = chrono::Utc::now() - chrono::Duration::days(max_age_days);
        let all_facts = self.list(user_id, 10000)?;

        let decaying: Vec<SemanticFact> = all_facts
            .into_iter()
            .filter(|f| f.last_reinforced < cutoff)
            .collect();

        Ok(decaying)
    }

    /// Key of a fact's decay watermark. It lives beside the fact rather than in it because
    /// `SemanticFact` is bincode-positional: a new field would need another legacy decoder
    /// for every record on disk. The third colon keeps it out of every primary-row scan of
    /// `facts:{user}:`, which skip index-shaped keys, while the `facts:` prefix keeps it in
    /// erasure, corruption cleanup and backend migration.
    fn decay_state_key(user_id: &str, fact_id: &str) -> String {
        format!("facts:{user_id}:{fact_id}:decay")
    }

    /// When `fact` was last decayed, if a decay step has been recorded for it.
    pub fn last_decayed_at(
        &self,
        user_id: &str,
        fact_id: &str,
    ) -> Result<Option<chrono::DateTime<chrono::Utc>>> {
        let key = Self::decay_state_key(user_id, fact_id);
        match self.store.get_bytes(key.as_bytes())? {
            Some(data) => {
                let (state, _): (FactDecayState, _) =
                    bincode::serde::decode_from_slice(&data, bincode::config::standard())?;
                Ok(state.last_decayed_at)
            }
            None => Ok(None),
        }
    }

    /// Decay `fact` for the part of `elapsed_days` it has not already been decayed for, and
    /// return the factor to multiply its confidence by.
    ///
    /// `elapsed_days` is the time since the grace period after `fact.last_reinforced` ended,
    /// as the maintenance pass counts it; `half_life_days` the half-life that pass chose.
    /// Decay was computed over that whole span every pass and the decayed confidence written
    /// back, so each pass re-applied every earlier pass's decay. The watermark
    /// (`last_decayed_at`) marks how far into the span decay has been applied; a
    /// reinforcement moves the grace period past it, restarting the span.
    ///
    /// When the step is at least [`FACT_DECAY_MIN_STEP`](crate::constants::FACT_DECAY_MIN_STEP)
    /// the decayed fact and the advanced watermark are written in one batch, so the
    /// watermark only ever covers decay the stored confidence carries. A smaller step writes
    /// nothing and keeps accruing.
    pub fn apply_decay(
        &self,
        user_id: &str,
        fact: &SemanticFact,
        elapsed_days: f64,
        half_life_days: f64,
    ) -> Result<f32> {
        use crate::constants::{FACT_DECAY_GRACE_DAYS, FACT_DECAY_MIN_STEP};
        const SECONDS_PER_DAY: f64 = 86_400.0;

        if elapsed_days <= 0.0 || half_life_days <= 0.0 {
            return Ok(1.0);
        }
        let grace_end = fact.last_reinforced + chrono::Duration::days(FACT_DECAY_GRACE_DAYS);
        let already_days = self
            .last_decayed_at(user_id, &fact.id)?
            .map(|at| (at - grace_end).num_seconds() as f64 / SECONDS_PER_DAY)
            .unwrap_or(0.0)
            .clamp(0.0, elapsed_days);
        let interval_days = elapsed_days - already_days;
        if interval_days <= 0.0 {
            return Ok(1.0);
        }

        let factor = (0.5_f64).powf(interval_days / half_life_days) as f32;
        let decayed_confidence = (fact.confidence * factor).max(0.0);
        if fact.confidence - decayed_confidence > FACT_DECAY_MIN_STEP {
            let mut decayed = fact.clone();
            decayed.confidence = decayed_confidence;
            let state = FactDecayState {
                last_decayed_at: Some(
                    grace_end + chrono::Duration::seconds((elapsed_days * SECONDS_PER_DAY) as i64),
                ),
            };
            let mut pairs = Self::record_pairs(user_id, &decayed)?;
            pairs.push((
                Self::decay_state_key(user_id, &fact.id).into_bytes(),
                bincode::serde::encode_to_vec(state, bincode::config::standard())?,
            ));
            self.store.put_many(&pairs)?;
        }
        Ok(factor)
    }

    /// Check if a similar fact already exists (hybrid dedup)
    ///
    /// Inactive facts (superseded, expired or purged) match too. A retired claim is usually
    /// still in its source memories and is re-extracted every cycle; matching it back onto its
    /// own row keeps it retired, where a fresh row would meet its correction again and, on
    /// equal support, win.
    ///
    /// Multi-gate pipeline when embedding is provided:
    /// 1. Entity gate: at least 1 shared entity, OR both have zero entities
    /// 2. Polarity gate: same negation polarity (prevents merging contradictions)
    /// 3. Jaccard floor: word overlap >= FACT_DEDUP_JACCARD_FLOOR
    /// 4. Cosine gate: embedding similarity >= FACT_DEDUP_COSINE_THRESHOLD, between vectors of
    ///    one space ([`Self::embedding_in`])
    ///
    /// Falls back to pure Jaccard (`FACT_DEDUP_JACCARD_FALLBACK`) if no embedding is provided.
    pub fn find_similar(
        &self,
        user_id: &str,
        fact_content: &str,
        fact_entities: &[String],
        new_embedding: Option<&[f32]>,
        vectors: &mut TextVectors<'_>,
    ) -> Result<Option<SemanticFact>> {
        use crate::constants::{
            FACT_DEDUP_COSINE_THRESHOLD, FACT_DEDUP_JACCARD_FALLBACK, FACT_DEDUP_JACCARD_FLOOR,
        };
        use crate::similarity::cosine_similarity;

        let facts = self.list_filtered(user_id, 1000, true)?;
        let query_lower = fact_content.to_lowercase();
        let query_words: std::collections::HashSet<&str> = query_lower.split_whitespace().collect();
        let new_polarity = detect_polarity(&query_lower);
        let new_entity_set: std::collections::HashSet<&str> =
            fact_entities.iter().map(|s| s.as_str()).collect();

        let new_vector = new_embedding.map(|emb| (emb, vectors.space_of(emb)));
        let mut best_match: Option<(f32, SemanticFact)> = None;

        for fact in facts {
            let fact_lower = fact.fact.to_lowercase();
            let fact_words: std::collections::HashSet<&str> =
                fact_lower.split_whitespace().collect();

            // Compute Jaccard (needed in both modes)
            let intersection = query_words.intersection(&fact_words).count();
            let union = query_words.union(&fact_words).count();
            let jaccard = if union > 0 {
                intersection as f32 / union as f32
            } else {
                0.0
            };

            if let Some((new_emb, space)) = &new_vector {
                // Gate 1: Entity overlap — at least 1 shared entity, or both empty
                let existing_entity_set: std::collections::HashSet<&str> =
                    fact.related_entities.iter().map(|s| s.as_str()).collect();
                let both_empty = new_entity_set.is_empty() && existing_entity_set.is_empty();
                let has_overlap = !new_entity_set.is_disjoint(&existing_entity_set);
                if !both_empty && !has_overlap {
                    continue;
                }

                // Gate 2: Polarity match — prevents merging contradictions
                let existing_polarity = detect_polarity(&fact_lower);
                if new_polarity != existing_polarity {
                    continue;
                }

                // Gate 3: Jaccard sanity floor, ahead of the cosine because it costs no encode
                if jaccard < FACT_DEDUP_JACCARD_FLOOR {
                    continue;
                }

                // Gate 4: Cosine similarity
                match self.embedding_in(space, user_id, &fact, vectors) {
                    Some(existing_emb) => {
                        let cosine = crate::similarity::scale::to_reference(cosine_similarity(
                            new_emb,
                            &existing_emb,
                        ));
                        let below_bar = cosine < FACT_DEDUP_COSINE_THRESHOLD;
                        SimilarityBar::FactDedupSimilar.record(!below_bar);
                        if below_bar {
                            continue;
                        }

                        // Passed all gates — rank by cosine
                        if best_match.as_ref().is_none_or(|(s, _)| cosine > *s) {
                            best_match = Some((cosine, fact));
                        }
                    }
                    None => {
                        // No comparable embedding — fall back to Jaccard-only for this candidate
                        if jaccard >= FACT_DEDUP_JACCARD_FALLBACK
                            && best_match.as_ref().is_none_or(|(s, _)| jaccard > *s)
                        {
                            best_match = Some((jaccard, fact));
                        }
                    }
                }
            } else {
                // Fallback: pure Jaccard (legacy behavior when embedder unavailable)
                if jaccard >= FACT_DEDUP_JACCARD_FALLBACK {
                    return Ok(Some(fact));
                }
            }
        }

        Ok(best_match.map(|(_, fact)| fact))
    }

    /// The active fact that negates `fact_content`: the gates of [`Self::find_similar`] (a
    /// shared entity, cosine and Jaccard over their thresholds) with polarity inverted.
    ///
    /// Needs an embedding. Negation is often one word, so word overlap alone cannot tell a
    /// contradiction from a paraphrase, and a false positive retires a true fact; without an
    /// embedding the answer is None. Inactive facts are not evidence and are skipped.
    pub fn find_contradiction(
        &self,
        user_id: &str,
        fact_content: &str,
        fact_entities: &[String],
        new_embedding: Option<&[f32]>,
        vectors: &mut TextVectors<'_>,
    ) -> Result<Option<SemanticFact>> {
        use crate::constants::{FACT_DEDUP_COSINE_THRESHOLD, FACT_DEDUP_JACCARD_FLOOR};
        use crate::similarity::cosine_similarity;

        let Some(new_emb) = new_embedding else {
            return Ok(None);
        };
        let space = vectors.space_of(new_emb);

        let query_lower = fact_content.to_lowercase();
        let query_words: std::collections::HashSet<&str> = query_lower.split_whitespace().collect();
        let new_polarity = detect_polarity(&query_lower);
        let new_entity_set: std::collections::HashSet<&str> =
            fact_entities.iter().map(|s| s.as_str()).collect();

        let mut best_match: Option<(f32, SemanticFact)> = None;
        for fact in self.list(user_id, 1000)? {
            let fact_lower = fact.fact.to_lowercase();
            if detect_polarity(&fact_lower) == new_polarity {
                continue;
            }

            let existing_entity_set: std::collections::HashSet<&str> =
                fact.related_entities.iter().map(|s| s.as_str()).collect();
            let both_empty = new_entity_set.is_empty() && existing_entity_set.is_empty();
            if !both_empty && new_entity_set.is_disjoint(&existing_entity_set) {
                continue;
            }

            let fact_words: std::collections::HashSet<&str> =
                fact_lower.split_whitespace().collect();
            let intersection = query_words.intersection(&fact_words).count();
            let union = query_words.union(&fact_words).count();
            let jaccard = if union > 0 {
                intersection as f32 / union as f32
            } else {
                0.0
            };
            if jaccard < FACT_DEDUP_JACCARD_FLOOR {
                continue;
            }

            let Some(existing_emb) = self.embedding_in(&space, user_id, &fact, vectors) else {
                continue;
            };
            let cosine =
                crate::similarity::scale::to_reference(cosine_similarity(new_emb, &existing_emb));
            let below_bar = cosine < FACT_DEDUP_COSINE_THRESHOLD;
            SimilarityBar::FactDedupContradiction.record(!below_bar);
            if below_bar {
                continue;
            }

            if best_match.as_ref().is_none_or(|(s, _)| cosine > *s) {
                best_match = Some((cosine, fact));
            }
        }

        Ok(best_match.map(|(_, fact)| fact))
    }

    /// Admits one freshly extracted fact under the single arbitration policy that every
    /// ingest path shares.
    ///
    /// 1. Dedup ([`Self::find_similar`]). A match on an inactive fact absorbs the restatement
    ///    and writes nothing, so a retired claim stays retired. A match on an active fact is
    ///    reinforced only when the candidate brings source memories the fact does not cite:
    ///    re-deriving a fact from evidence already counted writes nothing, so a full re-scan
    ///    cannot ratchet confidence or hand out a fresh half-life.
    /// 2. Contradiction ([`Self::find_contradiction`]). The newer fact wins unless the stored
    ///    one has strictly greater support; ties go to the newcomer. Confidence is not the
    ///    tie-breaker: it rises with every re-derivation and would make an old claim ever
    ///    harder to correct. The loser is superseded, never deleted, and keeps its sources.
    /// 3. Otherwise the fact is new and is stored.
    ///
    /// Each outcome is one atomic write, so no crash leaves two active contradicting facts or
    /// a superseded fact without its winner. `now` lets a batch stamp one instant on every
    /// decision. `vectors` is the embedder `embedding` came from.
    pub fn ingest_candidate(
        &self,
        user_id: &str,
        candidate: &SemanticFact,
        embedding: Option<&[f32]>,
        vectors: &mut TextVectors<'_>,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<FactIngestOutcome> {
        use crate::constants::FACT_REINFORCEMENT_BOOST;

        let space = embedding.map(|emb| vectors.space_of(emb));
        let with_embedding = |mut pairs: Vec<(Vec<u8>, Vec<u8>)>, fact_id: &str| {
            if let (Some(emb), Some(space)) = (embedding, &space) {
                pairs.push(Self::embedding_pair(user_id, fact_id, emb, space)?);
            }
            Ok::<_, anyhow::Error>(pairs)
        };

        if let Some(mut existing) = self.find_similar(
            user_id,
            &candidate.fact,
            &candidate.related_entities,
            embedding,
            vectors,
        )? {
            if !fact_is_active(&existing, now) {
                return Ok(FactIngestOutcome::MatchedInactive {
                    fact_id: existing.id,
                    superseded_by: existing.superseded_by,
                });
            }

            let mut new_sources_added = false;
            for src in &candidate.source_memories {
                if !existing.source_memories.contains(src) {
                    existing.source_memories.push(src.clone());
                    new_sources_added = true;
                }
            }
            if !new_sources_added {
                return Ok(FactIngestOutcome::AlreadyAttested {
                    fact_id: existing.id,
                });
            }

            let confidence_before = existing.confidence;
            existing.support_count += 1;
            existing.last_reinforced = now;
            existing.confidence = (existing.confidence
                + FACT_REINFORCEMENT_BOOST * (1.0 - existing.confidence))
                .min(1.0);
            for entity in &candidate.related_entities {
                if !existing.related_entities.contains(entity) {
                    existing.related_entities.push(entity.clone());
                }
            }
            let pairs = with_embedding(Self::record_pairs(user_id, &existing)?, &existing.id)?;
            self.store.put_many(&pairs)?;
            return Ok(FactIngestOutcome::Reinforced {
                fact: existing,
                confidence_before,
            });
        }

        if let Some(mut existing) = self.find_contradiction(
            user_id,
            &candidate.fact,
            &candidate.related_entities,
            embedding,
            vectors,
        )? {
            if candidate.support_count >= existing.support_count {
                let mut winner = candidate.clone();
                winner.record_superseded(&existing.id);
                existing.supersede(Some(&winner.id), now);
                let mut pairs = vec![Self::primary_pair(user_id, &existing)?];
                pairs.extend(Self::record_pairs(user_id, &winner)?);
                self.store.put_many(&with_embedding(pairs, &winner.id)?)?;
                tracing::info!(
                    superseded = %existing.id,
                    winner = %winner.id,
                    "Fact contradiction: newer claim supersedes"
                );
                return Ok(FactIngestOutcome::Superseded {
                    winner,
                    loser_id: existing.id,
                });
            }

            let mut loser = candidate.clone();
            loser.supersede(Some(&existing.id), now);
            existing.record_superseded(&loser.id);
            let mut pairs = vec![Self::primary_pair(user_id, &existing)?];
            pairs.extend(Self::record_pairs(user_id, &loser)?);
            self.store.put_many(&with_embedding(pairs, &loser.id)?)?;
            tracing::info!(
                rejected = %loser.id,
                winner = %existing.id,
                "Fact contradiction: better-supported claim holds"
            );
            return Ok(FactIngestOutcome::Rejected {
                loser,
                winner_id: existing.id,
            });
        }

        let fact = candidate.clone();
        let pairs = with_embedding(Self::record_pairs(user_id, &fact)?, &fact.id)?;
        self.store.put_many(&pairs)?;
        Ok(FactIngestOutcome::Stored { fact })
    }

    // =========================================================================
    // BI-TEMPORAL INVALIDATION
    // =========================================================================

    /// Detect facts that contradict `new_fact` and return their invalidated
    /// snapshots (with `valid_until` and `superseded_by` set) without writing
    /// them. Caller is expected to persist via [`store_with_invalidation`]
    /// for atomicity.
    ///
    /// Contradiction criteria (mirrors the existing polarity-aware dedup path):
    /// 1. Shares ≥1 `related_entity` with `new_fact`
    /// 2. Has a stored embedding with cosine ≥ [`FACT_DEDUP_COSINE_THRESHOLD`]
    /// 3. Opposite polarity (detected via [`detect_polarity`])
    ///
    /// Skips silently if `new_embedding` is `None` — there's no robust way to
    /// detect a semantic contradiction without an embedding, and falling back
    /// to Jaccard is too aggressive for an invalidation decision (logs at
    /// `debug!` for observability).
    pub fn find_contradictions(
        &self,
        user_id: &str,
        new_fact: &SemanticFact,
        new_embedding: Option<&[f32]>,
    ) -> Result<Vec<SemanticFact>> {
        use crate::constants::FACT_DEDUP_COSINE_THRESHOLD;
        use crate::similarity::cosine_similarity;

        let Some(new_emb) = new_embedding else {
            tracing::debug!(
                user_id = user_id,
                fact_id = %new_fact.id,
                "No embedding for new fact — skipping contradiction detection"
            );
            return Ok(Vec::new());
        };

        let new_polarity = detect_polarity(&new_fact.fact.to_lowercase());
        let new_from = new_fact.valid_from.unwrap_or(new_fact.created_at);

        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut invalidated: Vec<SemanticFact> = Vec::new();

        for entity in &new_fact.related_entities {
            let candidates = self.find_by_entity_filtered(user_id, entity, 200, false)?;
            for candidate in candidates {
                if candidate.id == new_fact.id || !seen.insert(candidate.id.clone()) {
                    continue;
                }

                let Ok(Some(existing_emb)) = self.get_embedding(user_id, &candidate.id) else {
                    continue;
                };

                let cosine = crate::similarity::scale::to_reference(cosine_similarity(
                    new_emb,
                    &existing_emb,
                ));
                let below_bar = cosine < FACT_DEDUP_COSINE_THRESHOLD;
                SimilarityBar::FactDedupInvalidation.record(!below_bar);
                if below_bar {
                    continue;
                }

                let candidate_polarity = detect_polarity(&candidate.fact.to_lowercase());
                if candidate_polarity == new_polarity {
                    continue;
                }

                // Clamp valid_until to candidate.valid_from (or its created_at)
                // so contradictions from clock-skewed writers never produce
                // valid_until < valid_from windows.
                let candidate_from = candidate.valid_from.unwrap_or(candidate.created_at);
                let clamped = if new_from < candidate_from {
                    candidate_from
                } else {
                    new_from
                };

                let mut superseded = candidate.clone();
                superseded.valid_until = Some(clamped);
                superseded.superseded_by = Some(new_fact.id.clone());
                invalidated.push(superseded);
            }
        }

        Ok(invalidated)
    }

    /// Atomically store a new fact, invalidate any contradicting older facts,
    /// and stamp `supersedes` on the new fact. Uses a RocksDB `WriteBatch` so
    /// the invalidation half cannot land without the new fact landing.
    ///
    /// Returns the list of invalidated fact IDs. Equivalent to `store` when
    /// no contradictions are detected (and when `new_embedding` is `None`).
    pub fn store_with_invalidation(
        &self,
        user_id: &str,
        new_fact: &SemanticFact,
        new_embedding: Option<&[f32]>,
    ) -> Result<Vec<String>> {
        let mut to_invalidate = self.find_contradictions(user_id, new_fact, new_embedding)?;
        let invalidated_ids: Vec<String> = to_invalidate.iter().map(|f| f.id.clone()).collect();

        // Stamp the new fact with the forward-pointer to the facts it supersedes.
        let mut new_fact_owned = new_fact.clone();
        if !invalidated_ids.is_empty() {
            let mut combined = new_fact_owned.supersedes.clone();
            combined.extend(invalidated_ids.iter().cloned());
            combined.sort();
            combined.dedup();
            new_fact_owned.supersedes = combined;
        }

        let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        // Re-encode each invalidated fact with valid_until + superseded_by set.
        for old in to_invalidate.drain(..) {
            let key = format!("facts:{}:{}", user_id, old.id);
            let value = bincode::serde::encode_to_vec(&old, bincode::config::standard())?;
            pairs.push((key.into_bytes(), value));

            tracing::info!(
                user_id = user_id,
                old_fact_id = %old.id,
                new_fact_id = %new_fact_owned.id,
                "SemanticFact superseded — old fact invalidated"
            );
        }

        // Primary record for the new fact.
        let new_key = format!("facts:{}:{}", user_id, new_fact_owned.id);
        let new_value =
            bincode::serde::encode_to_vec(&new_fact_owned, bincode::config::standard())?;
        pairs.push((new_key.into_bytes(), new_value));

        // Entity indices for the new fact.
        for entity in &new_fact_owned.related_entities {
            let entity_key = format!(
                "facts_by_entity:{}:{}:{}",
                user_id,
                entity.to_lowercase(),
                new_fact_owned.id
            );
            pairs.push((
                entity_key.into_bytes(),
                new_fact_owned.id.as_bytes().to_vec(),
            ));
        }

        // Type index for the new fact.
        let type_name = format!("{:?}", new_fact_owned.fact_type);
        let type_key = format!(
            "facts_by_type:{}:{}:{}",
            user_id, type_name, new_fact_owned.id
        );
        pairs.push((type_key.into_bytes(), new_fact_owned.id.as_bytes().to_vec()));

        // Optional embedding for the new fact.
        if let Some(emb) = new_embedding {
            let emb_key = format!("facts_embedding:{}:{}", user_id, new_fact_owned.id);
            let emb_value = bincode::serde::encode_to_vec(emb, bincode::config::standard())?;
            pairs.push((emb_key.into_bytes(), emb_value));
        }

        self.store.put_many(&pairs)?;
        Ok(invalidated_ids)
    }

    // =========================================================================
    // EMBEDDING PERSISTENCE
    // =========================================================================

    /// The keyspace the facts live in, shared with the quality gate's text vectors.
    pub(crate) fn key_value_store(&self) -> &dyn crate::storage::KeyValueStore {
        self.store.as_ref()
    }

    /// Store a vector for a fact whose embedder the caller does not name, so dedup re-encodes
    /// the fact rather than compare it.
    pub fn store_embedding(&self, user_id: &str, fact_id: &str, embedding: &[f32]) -> Result<()> {
        let key = format!("facts_embedding:{user_id}:{fact_id}");
        let value = bincode::serde::encode_to_vec(embedding, bincode::config::standard())?;
        self.store.put_bytes(key.as_bytes(), &value)?;
        Ok(())
    }

    /// Get pre-computed embedding vector for a fact
    pub fn get_embedding(&self, user_id: &str, fact_id: &str) -> Result<Option<Vec<f32>>> {
        Ok(self
            .stored_embedding(user_id, fact_id)?
            .map(|(embedding, _)| embedding))
    }

    /// The stored vector and its space, `None` for rows written before spaces were recorded.
    fn stored_embedding(
        &self,
        user_id: &str,
        fact_id: &str,
    ) -> Result<Option<(Vec<f32>, Option<SpaceId>)>> {
        let key = format!("facts_embedding:{user_id}:{fact_id}");
        let Some(data) = self.store.get_bytes(key.as_bytes())? else {
            return Ok(None);
        };
        let config = bincode::config::standard();
        let (embedding, read): (Vec<f32>, usize) =
            bincode::serde::decode_from_slice(&data, config)?;
        let space = bincode::serde::decode_from_slice::<SpaceId, _>(&data[read..], config)
            .ok()
            .map(|(space, _)| space);
        Ok(Some((embedding, space)))
    }

    /// The fact's vector in `space`, the only one a vector of that space may be compared with.
    /// A fact stored without one is encoded once and keeps the result. `None` when it cannot be
    /// encoded now.
    fn embedding_in(
        &self,
        space: &SpaceId,
        user_id: &str,
        fact: &SemanticFact,
        vectors: &mut TextVectors<'_>,
    ) -> Option<Vec<f32>> {
        if let Ok(Some((embedding, Some(stored)))) = self.stored_embedding(user_id, &fact.id) {
            if stored == *space {
                return Some(embedding);
            }
        }
        let embedding = vectors.get(&fact.fact)?;
        if vectors.space_of(&embedding) != *space {
            return None;
        }
        let kept = Self::embedding_pair(user_id, &fact.id, &embedding, space)
            .and_then(|(key, value)| self.store.put_bytes(&key, &value));
        if let Err(e) = kept {
            tracing::debug!(fact_id = %fact.id, error = %e, "fact vector not stored");
        }
        Some(embedding)
    }

    /// Delete embedding for a fact (called during fact deletion)
    pub fn delete_embedding(&self, user_id: &str, fact_id: &str) -> Result<()> {
        let key = format!("facts_embedding:{user_id}:{fact_id}");
        self.store.delete_bytes(key.as_bytes())?;
        Ok(())
    }

    /// List all unique user IDs that have facts
    pub fn list_users(&self, limit: usize) -> Result<Vec<String>> {
        let prefix = "facts:";
        let mut users = std::collections::HashSet::new();

        // scan_prefix enforces the bound; the hand-written break is gone.
        for (key, _) in self.store.scan_prefix(prefix.as_bytes(), None)? {
            let key_str = String::from_utf8_lossy(&key);

            // Key format: facts:{user_id}:{fact_id}
            // Skip index keys (facts_by_entity, facts_by_type)
            if key_str.starts_with("facts_by_") {
                continue;
            }

            // Extract user_id from key
            let parts: Vec<&str> = key_str.splitn(3, ':').collect();
            if parts.len() >= 2 {
                users.insert(parts[1].to_string());
                if users.len() >= limit {
                    break;
                }
            }
        }

        Ok(users.into_iter().collect())
    }
}

/// Detect negation polarity of a fact statement.
///
/// Returns `true` for positive polarity (even negation count, including 0),
/// `false` for negative polarity (odd negation count).
/// Handles double-negation: "not unlike" = positive.
///
/// Extraction-time clustering uses the same notion as store-time dedup, so "the same claim
/// restated" is defined once.
pub(crate) fn detect_polarity(text_lower: &str) -> bool {
    use crate::constants::FACT_NEGATION_MARKERS;
    let words: Vec<&str> = text_lower.split_whitespace().collect();
    let negation_count = words
        .iter()
        .filter(|w| FACT_NEGATION_MARKERS.iter().any(|marker| *w == marker))
        .count();
    negation_count % 2 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run a store test on every backend. These tests built a rocksdb DB
    /// directly, so this store had never executed against redb even though
    /// its constructor has taken either engine.
    fn on_both_backends(body: fn(SemanticFactStore)) {
        let stores = crate::storage::test_support::key_value_stores("facts_test");
        crate::storage::test_support::assert_both_backends(&stores);
        for (_backend, kv, _keyspace) in stores {
            body(SemanticFactStore::with_store(kv));
        }
    }

    /// Gives every text the same vector, counting the encodes; a model named "down" fails.
    struct Fixed {
        id: &'static str,
        encodes: std::sync::atomic::AtomicUsize,
    }

    impl Fixed {
        fn new(id: &'static str) -> Self {
            Self {
                id,
                encodes: Default::default(),
            }
        }
        fn vectors(store: &SemanticFactStore) -> TextVectors<'_> {
            TextVectors::new(
                store.key_value_store(),
                Box::leak(Box::new(Self::new("model-a"))),
            )
        }
        fn encodes(&self) -> usize {
            self.encodes.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl crate::embeddings::Embedder for Fixed {
        fn encode(&self, _: &str) -> Result<Vec<f32>> {
            self.encodes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            anyhow::ensure!(self.id != "down", "embedder down");
            Ok(EMB.to_vec())
        }
        fn dimension(&self) -> usize {
            EMB.len()
        }
        fn id(&self) -> &str {
            self.id
        }
    }

    fn create_test_fact(id: &str, content: &str) -> SemanticFact {
        SemanticFact {
            id: id.to_string(),
            fact: content.to_string(),
            confidence: 0.8,
            support_count: 3,
            source_memories: vec![],
            related_entities: vec!["rust".to_string(), "memory".to_string()],
            created_at: chrono::Utc::now(),
            last_reinforced: chrono::Utc::now(),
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
    fn supersede_keeps_the_first_window_and_winner() {
        let mut fact = create_test_fact("f", "no crew were injured");
        let first = chrono::Utc::now();
        fact.supersede(Some("winner-a"), first);
        fact.supersede(Some("winner-b"), first + chrono::Duration::days(3));
        assert_eq!(fact.valid_until, Some(first.max(fact.created_at)));
        assert_eq!(fact.superseded_by.as_deref(), Some("winner-a"));
        assert!(!super::super::compression::is_active(
            &fact,
            first + chrono::Duration::seconds(1)
        ));

        let mut winner = create_test_fact("w", "four crew were injured");
        winner.record_superseded("f");
        winner.record_superseded("f");
        assert_eq!(winner.supersedes, vec!["f".to_string()]);
    }

    #[test]
    fn a_vector_of_no_recorded_or_another_space_is_replaced_once_before_dedup_compares_it() {
        on_both_backends(|store| {
            let claim = create_test_fact("c1", "four crew were injured in the incident");
            let paraphrase = "four crew were injured in the accident yesterday";
            store.store("u", &claim).unwrap();
            // What another model made of the claim: orthogonal to this one's vector.
            let foreign = [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5];
            let find = |model: &Fixed| {
                let mut vectors = TextVectors::new(store.key_value_store(), model);
                store
                    .find_similar("u", paraphrase, &["rust".into()], Some(EMB), &mut vectors)
                    .unwrap()
                    .map(|f| f.id)
            };

            store.store_embedding("u", "c1", &foreign).unwrap();
            let a = Fixed::new("model-a");
            assert_eq!(find(&a).as_deref(), Some("c1"), "no recorded space");
            assert_eq!(find(&a).as_deref(), Some("c1"));
            assert_eq!(a.encodes(), 1, "the new vector is kept");

            let b = Fixed::new("model-b");
            assert_eq!(find(&b).as_deref(), Some("c1"), "another space");
            assert_eq!(find(&b).as_deref(), Some("c1"));
            assert_eq!(b.encodes(), 1);
            let (_, space) = store.stored_embedding("u", "c1").unwrap().unwrap();
            assert_eq!(space, Some(SpaceId::new("model-b", EMB.len())));
        });
    }

    #[test]
    fn a_fact_that_cannot_be_re_encoded_dedups_by_words_alone() {
        on_both_backends(|store| {
            let claim = create_test_fact("c1", "four crew were injured in the incident");
            store.store("u", &claim).unwrap();
            store.store_embedding("u", "c1", EMB).unwrap();
            let down = Fixed::new("down");
            let mut vectors = TextVectors::new(store.key_value_store(), &down);
            let mut find = |text: &str| {
                store
                    .find_similar("u", text, &["rust".into()], Some(EMB), &mut vectors)
                    .unwrap()
                    .map(|f| f.id)
            };
            assert_eq!(find(&claim.fact).as_deref(), Some("c1"));
            assert_eq!(
                find("four crew were injured in the accident yesterday"),
                None
            );
            let (kept, space) = store.stored_embedding("u", "c1").unwrap().unwrap();
            assert_eq!((kept.as_slice(), space), (EMB, None));
        });
    }

    #[test]
    fn a_reader_that_knows_only_the_vector_still_reads_the_row() {
        let space = SpaceId::new("model-a", EMB.len());
        let (_, row) = SemanticFactStore::embedding_pair("u", "c1", EMB, &space).unwrap();
        let (vector, _): (Vec<f32>, usize) =
            bincode::serde::decode_from_slice(&row, bincode::config::standard()).unwrap();
        assert_eq!(vector, EMB);
    }

    #[test]
    fn find_contradiction_requires_an_embedding() {
        on_both_backends(find_contradiction_requires_an_embedding_body);
    }

    fn find_contradiction_requires_an_embedding_body(store: SemanticFactStore) {
        let claim = create_test_fact("c1", "four crew were injured in the incident");
        store.store("u", &claim).unwrap();
        store.store_embedding("u", "c1", &[0.5; 8]).unwrap();
        let found = store
            .find_contradiction(
                "u",
                "four crew were not injured in the incident",
                &["rust".into()],
                None,
                &mut Fixed::vectors(&store),
            )
            .unwrap();
        assert!(found.is_none(), "no embedding, no arbitration");
    }

    #[test]
    fn find_contradiction_matches_opposite_polarity_only() {
        on_both_backends(find_contradiction_matches_opposite_polarity_only_body);
    }

    fn find_contradiction_matches_opposite_polarity_only_body(store: SemanticFactStore) {
        // Identical embeddings satisfy every gate but polarity.
        let emb = [0.5_f32; 8];
        let claim = create_test_fact("c1", "four crew were injured in the incident");
        store.store("u", &claim).unwrap();
        store.store_embedding("u", "c1", &emb).unwrap();

        let hit = store
            .find_contradiction(
                "u",
                "four crew were not injured in the incident",
                &["rust".into()],
                Some(&emb),
                &mut Fixed::vectors(&store),
            )
            .unwrap();
        assert_eq!(hit.map(|f| f.id), Some("c1".to_string()));

        let miss = store
            .find_contradiction(
                "u",
                "four crew were injured in the incident today",
                &["rust".into()],
                Some(&emb),
                &mut Fixed::vectors(&store),
            )
            .unwrap();
        assert!(miss.is_none(), "same polarity is dedup's case");
    }

    #[test]
    fn a_superseded_fact_is_out_of_arbitration_but_still_absorbs_its_restatement() {
        on_both_backends(
            a_superseded_fact_is_out_of_arbitration_but_still_absorbs_its_restatement_body,
        );
    }

    fn a_superseded_fact_is_out_of_arbitration_but_still_absorbs_its_restatement_body(
        store: SemanticFactStore,
    ) {
        let emb = [0.5_f32; 8];
        let mut dead = create_test_fact("dead", "four crew were injured in the incident");
        dead.supersede(Some("winner"), chrono::Utc::now());
        store.store("u", &dead).unwrap();
        store.store_embedding("u", "dead", &emb).unwrap();

        let contradiction = store
            .find_contradiction(
                "u",
                "four crew were not injured in the incident",
                &["rust".into()],
                Some(&emb),
                &mut Fixed::vectors(&store),
            )
            .unwrap();
        assert!(contradiction.is_none(), "a retired fact cannot win or lose");

        let restated = store
            .find_similar(
                "u",
                "four crew were injured in the incident",
                &["rust".into()],
                Some(&emb),
                &mut Fixed::vectors(&store),
            )
            .unwrap();
        assert_eq!(restated.map(|f| f.id), Some("dead".to_string()));
    }

    // Identical embeddings satisfy every similarity gate, so only polarity, support and
    // liveness decide an outcome.
    const EMB: &[f32] = &[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];

    fn candidate(id: &str, text: &str, support: usize, sources: usize) -> SemanticFact {
        let mut fact = create_test_fact(id, text);
        fact.support_count = support;
        fact.source_memories = (0..sources)
            .map(|_| crate::memory::MemoryId(uuid::Uuid::new_v4()))
            .collect();
        fact
    }

    fn active_count(store: &SemanticFactStore, user: &str) -> usize {
        let now = chrono::Utc::now();
        store
            .list_filtered(user, 100, true)
            .unwrap()
            .iter()
            .filter(|f| fact_is_active(f, now))
            .count()
    }

    #[test]
    fn a_contradiction_ends_with_exactly_one_active_fact_the_newer_one() {
        on_both_backends(a_contradiction_ends_with_exactly_one_active_fact_the_newer_one_body);
    }

    fn a_contradiction_ends_with_exactly_one_active_fact_the_newer_one_body(
        store: SemanticFactStore,
    ) {
        let user = "arb";
        let claim = candidate("claim", "four crew were injured in the incident", 1, 1);
        store
            .ingest_candidate(
                user,
                &claim,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let correction = candidate(
            "correction",
            "four crew were not injured in the incident",
            1,
            1,
        );
        let outcome = store
            .ingest_candidate(
                user,
                &correction,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        match &outcome {
            FactIngestOutcome::Superseded { winner, loser_id } => {
                assert_eq!(winner.id, "correction");
                assert_eq!(loser_id, "claim");
            }
            other => panic!("expected the correction to supersede the claim, got {other:?}"),
        }
        assert_eq!(active_count(&store, user), 1);

        let settled_claim = store.get(user, "claim").unwrap().expect("kept");
        assert!(!fact_is_active(&settled_claim, chrono::Utc::now()));
        assert_eq!(settled_claim.superseded_by.as_deref(), Some("correction"));
        assert!(!settled_claim.source_memories.is_empty());
        let settled_correction = store.get(user, "correction").unwrap().expect("stored");
        assert!(fact_is_active(&settled_correction, chrono::Utc::now()));
        assert_eq!(settled_correction.supersedes, vec!["claim".to_string()]);
        assert!(store.get_embedding(user, "correction").unwrap().is_some());
    }

    #[test]
    fn a_better_supported_claim_holds_and_the_newcomer_is_stored_retired() {
        on_both_backends(a_better_supported_claim_holds_and_the_newcomer_is_stored_retired_body);
    }

    fn a_better_supported_claim_holds_and_the_newcomer_is_stored_retired_body(
        store: SemanticFactStore,
    ) {
        let user = "arb";
        let established = candidate(
            "established",
            "four crew were injured in the incident",
            5,
            5,
        );
        store
            .ingest_candidate(
                user,
                &established,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let stray = candidate("stray", "four crew were not injured in the incident", 1, 1);
        let outcome = store
            .ingest_candidate(
                user,
                &stray,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        match &outcome {
            FactIngestOutcome::Rejected { loser, winner_id } => {
                assert_eq!(loser.id, "stray");
                assert_eq!(winner_id, "established");
            }
            other => panic!("expected the better-supported claim to hold, got {other:?}"),
        }
        assert!(outcome.newly_active_fact().is_none());
        assert_eq!(active_count(&store, user), 1);
        let stray = store
            .get(user, "stray")
            .unwrap()
            .expect("kept for the record");
        assert!(!fact_is_active(&stray, chrono::Utc::now()));
        let established = store.get(user, "established").unwrap().unwrap();
        assert_eq!(established.supersedes, vec!["stray".to_string()]);
    }

    #[test]
    fn a_repeatedly_re_extracted_wrong_claim_does_not_flip_flop() {
        on_both_backends(a_repeatedly_re_extracted_wrong_claim_does_not_flip_flop_body);
    }

    fn a_repeatedly_re_extracted_wrong_claim_does_not_flip_flop_body(store: SemanticFactStore) {
        let user = "flipflop";
        let claim = candidate("claim", "four crew were injured in the incident", 1, 1);
        store
            .ingest_candidate(
                user,
                &claim,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let correction = candidate(
            "correction",
            "four crew were not injured in the incident",
            1,
            1,
        );
        store
            .ingest_candidate(
                user,
                &correction,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let retired_before = store.get(user, "claim").unwrap().unwrap();

        for cycle in 0..5 {
            let redo = candidate(
                &format!("redo-{cycle}"),
                "four crew were injured in the incident",
                1,
                1,
            );
            let outcome = store
                .ingest_candidate(
                    user,
                    &redo,
                    Some(EMB),
                    &mut Fixed::vectors(&store),
                    chrono::Utc::now(),
                )
                .unwrap();
            match &outcome {
                FactIngestOutcome::MatchedInactive { fact_id, .. } => {
                    assert_eq!(fact_id, "claim", "lands back on its own retired row");
                }
                other => {
                    panic!("cycle {cycle}: expected the retired row to absorb it, got {other:?}")
                }
            }
        }

        assert_eq!(active_count(&store, user), 1);
        assert!(fact_is_active(
            &store.get(user, "correction").unwrap().unwrap(),
            chrono::Utc::now()
        ));
        let retired_after = store.get(user, "claim").unwrap().unwrap();
        assert_eq!(
            retired_after.last_reinforced,
            retired_before.last_reinforced
        );
        assert_eq!(retired_after.support_count, retired_before.support_count);
        assert_eq!(store.list_filtered(user, 100, true).unwrap().len(), 2);
    }

    #[test]
    fn reinforcement_is_idempotent_when_no_new_evidence_arrives() {
        on_both_backends(reinforcement_is_idempotent_when_no_new_evidence_arrives_body);
    }

    fn reinforcement_is_idempotent_when_no_new_evidence_arrives_body(store: SemanticFactStore) {
        let user = "idem";
        let first = candidate("f1", "the reactor was scrammed at 04:12", 1, 1);
        store
            .ingest_candidate(
                user,
                &first,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let stored = store.get(user, "f1").unwrap().unwrap();

        for cycle in 0..4 {
            let mut redo = candidate(
                &format!("redo-{cycle}"),
                "the reactor was scrammed at 04:12",
                1,
                0,
            );
            redo.source_memories = stored.source_memories.clone();
            let later = chrono::Utc::now() + chrono::Duration::days(cycle + 1);
            let outcome = store
                .ingest_candidate(user, &redo, Some(EMB), &mut Fixed::vectors(&store), later)
                .unwrap();
            assert!(
                matches!(outcome, FactIngestOutcome::AlreadyAttested { .. }),
                "cycle {cycle}: already-counted evidence must be inert, got {outcome:?}"
            );
        }

        let after = store.get(user, "f1").unwrap().unwrap();
        assert_eq!(after.confidence, stored.confidence);
        assert_eq!(after.last_reinforced, stored.last_reinforced);
        assert_eq!(after.support_count, stored.support_count);
    }

    #[test]
    fn genuinely_new_evidence_still_reinforces() {
        on_both_backends(genuinely_new_evidence_still_reinforces_body);
    }

    fn genuinely_new_evidence_still_reinforces_body(store: SemanticFactStore) {
        let user = "reinforce";
        let first = candidate("f1", "the reactor was scrammed at 04:12", 1, 1);
        store
            .ingest_candidate(
                user,
                &first,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let before = store.get(user, "f1").unwrap().unwrap();

        let mut corroboration = candidate("f2", "the reactor was scrammed at 04:12", 1, 1);
        corroboration.related_entities.push("reactor".to_string());
        let outcome = store
            .ingest_candidate(
                user,
                &corroboration,
                Some(EMB),
                &mut Fixed::vectors(&store),
                chrono::Utc::now(),
            )
            .unwrap();
        let (fact, confidence_before) = outcome
            .reinforced_fact()
            .expect("new source evidence reinforces");
        assert_eq!(fact.id, "f1", "reinforcement lands on the existing row");
        assert_eq!(confidence_before, before.confidence);
        assert!(fact.confidence > before.confidence);
        assert_eq!(fact.support_count, before.support_count + 1);
        assert_eq!(store.list(user, 100).unwrap().len(), 1);
        assert_eq!(
            store.find_by_entity(user, "reactor", 10).unwrap().len(),
            1,
            "an entity the reinforcement adds is indexed"
        );
    }

    #[test]
    fn test_store_and_get() {
        on_both_backends(test_store_and_get_body);
    }

    fn test_store_and_get_body(store: SemanticFactStore) {
        let fact = create_test_fact("fact-1", "Rust is a systems programming language");

        store.store("user-1", &fact).unwrap();
        let retrieved = store.get("user-1", "fact-1").unwrap();

        assert!(retrieved.is_some());
        assert_eq!(
            retrieved.unwrap().fact,
            "Rust is a systems programming language"
        );
    }

    #[test]
    fn test_find_by_entity() {
        on_both_backends(test_find_by_entity_body);
    }

    fn test_find_by_entity_body(store: SemanticFactStore) {
        let fact = create_test_fact("fact-1", "Rust has efficient memory management");

        store.store("user-1", &fact).unwrap();
        let results = store.find_by_entity("user-1", "rust", 10).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "fact-1");
    }

    #[test]
    fn test_update_rebuilds_entity_and_type_indices() {
        on_both_backends(test_update_rebuilds_entity_and_type_indices_body);
    }

    fn test_update_rebuilds_entity_and_type_indices_body(store: SemanticFactStore) {
        let mut fact = create_test_fact("fact-1", "Rust has efficient memory management");
        store.store("user-1", &fact).unwrap();

        fact.related_entities = vec!["tokio".to_string()];
        fact.fact_type = FactType::Preference;
        store.update("user-1", &fact).unwrap();

        assert!(store
            .find_by_entity("user-1", "rust", 10)
            .unwrap()
            .is_empty());
        assert!(store
            .find_by_type("user-1", FactType::Pattern, 10)
            .unwrap()
            .is_empty());
        let by_entity = store.find_by_entity("user-1", "tokio", 10).unwrap();
        assert_eq!(by_entity.len(), 1);
        assert_eq!(by_entity[0].related_entities, vec!["tokio".to_string()]);
        let by_type = store
            .find_by_type("user-1", FactType::Preference, 10)
            .unwrap();
        assert_eq!(by_type.len(), 1);
        assert_eq!(by_type[0].id, "fact-1");
    }

    #[test]
    fn test_find_by_type() {
        on_both_backends(test_find_by_type_body);
    }

    fn test_find_by_type_body(store: SemanticFactStore) {
        let fact = create_test_fact("fact-1", "Pattern detected in codebase");

        store.store("user-1", &fact).unwrap();
        let results = store.find_by_type("user-1", FactType::Pattern, 10).unwrap();

        assert_eq!(results.len(), 1);
    }

    #[test]
    fn test_delete() {
        on_both_backends(test_delete_body);
    }

    fn test_delete_body(store: SemanticFactStore) {
        let fact = create_test_fact("fact-1", "Test fact");

        store.store("user-1", &fact).unwrap();
        assert!(store.get("user-1", "fact-1").unwrap().is_some());

        store.delete("user-1", "fact-1").unwrap();
        assert!(store.get("user-1", "fact-1").unwrap().is_none());

        // Entity index should also be cleaned up
        let by_entity = store.find_by_entity("user-1", "rust", 10).unwrap();
        assert!(by_entity.is_empty());
    }

    #[test]
    fn test_stats() {
        on_both_backends(test_stats_body);
    }

    fn test_stats_body(store: SemanticFactStore) {
        store
            .store("user-1", &create_test_fact("fact-1", "Fact one"))
            .unwrap();
        store
            .store("user-1", &create_test_fact("fact-2", "Fact two"))
            .unwrap();

        let stats = store.stats("user-1").unwrap();
        assert_eq!(stats.total_facts, 2);
        assert!(stats.avg_confidence > 0.0);
    }

    // =========================================================================
    // BI-TEMPORAL TESTS
    // =========================================================================

    /// Hand-crafted v1-shape blob (no bi-temporal fields) must decode through
    /// `decode_semantic_fact_with_fallback` and upgrade cleanly. This is the
    /// backup/restore regression test for the schema-evolution shim.
    #[test]
    fn test_semantic_fact_legacy_v1_decode_upgrades() {
        on_both_backends(test_semantic_fact_legacy_v1_decode_upgrades_body);
    }

    fn test_semantic_fact_legacy_v1_decode_upgrades_body(store: SemanticFactStore) {
        // Encode in the OLD shape (mirror of LegacySemanticFactV1 fields).
        #[derive(serde::Serialize)]
        struct V1 {
            id: String,
            fact: String,
            confidence: f32,
            support_count: usize,
            source_memories: Vec<MemoryId>,
            related_entities: Vec<String>,
            created_at: chrono::DateTime<chrono::Utc>,
            last_reinforced: chrono::DateTime<chrono::Utc>,
            fact_type: FactType,
        }

        let now = chrono::Utc::now();
        let v1 = V1 {
            id: "legacy-fact".to_string(),
            fact: "An old fact from before bi-temporal".to_string(),
            confidence: 0.7,
            support_count: 2,
            source_memories: vec![],
            related_entities: vec!["legacy".to_string()],
            created_at: now,
            last_reinforced: now,
            fact_type: FactType::Pattern,
        };

        let v1_bytes = bincode::serde::encode_to_vec(&v1, bincode::config::standard())
            .expect("encode v1 shape");

        // Put the v1 bytes directly into RocksDB under the canonical key,
        // then read via the store — must transparently upgrade.
        let key = format!("facts:{}:{}", "user-1", "legacy-fact");
        store.store.put_bytes(key.as_bytes(), &v1_bytes).unwrap();

        let got = store
            .get("user-1", "legacy-fact")
            .unwrap()
            .expect("legacy fact decodes");

        assert_eq!(got.id, "legacy-fact");
        assert_eq!(got.fact, "An old fact from before bi-temporal");
        assert_eq!(got.confidence, 0.7);
        assert_eq!(got.support_count, 2);
        assert_eq!(got.valid_from, None);
        assert_eq!(got.valid_until, None);
        assert_eq!(got.superseded_by, None);
        assert!(got.supersedes.is_empty());
    }

    /// A fact purged while `PurgeReason` was internally tagged must still read back
    /// purged, with its reason, for every kind.
    #[test]
    fn struct_tagged_purge_reason_records_decode_purged() {
        #[derive(serde::Serialize)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        enum OldReason {
            UserRequest,
            AdminCleanup,
            PatternMatch { pattern_hash: String },
            ConfidenceFloor { threshold: f32 },
        }

        #[derive(serde::Serialize)]
        struct V3 {
            id: String,
            fact: String,
            confidence: f32,
            support_count: usize,
            source_memories: Vec<MemoryId>,
            related_entities: Vec<String>,
            created_at: chrono::DateTime<chrono::Utc>,
            last_reinforced: chrono::DateTime<chrono::Utc>,
            fact_type: FactType,
            valid_from: Option<chrono::DateTime<chrono::Utc>>,
            valid_until: Option<chrono::DateTime<chrono::Utc>>,
            superseded_by: Option<String>,
            supersedes: Vec<String>,
            purged_at: Option<chrono::DateTime<chrono::Utc>>,
            purge_reason: Option<OldReason>,
        }

        let now = chrono::Utc::now();
        let cases = [
            (OldReason::UserRequest, PurgeReason::UserRequest),
            (OldReason::AdminCleanup, PurgeReason::AdminCleanup),
            (
                OldReason::PatternMatch {
                    pattern_hash: "h".to_string(),
                },
                PurgeReason::PatternMatch {
                    pattern_hash: "h".to_string(),
                },
            ),
            (
                OldReason::ConfidenceFloor { threshold: 0.5 },
                PurgeReason::ConfidenceFloor { threshold: 0.5 },
            ),
        ];
        for (old, expected) in cases {
            let record = V3 {
                id: "f".to_string(),
                fact: "purged".to_string(),
                confidence: 0.9,
                support_count: 1,
                source_memories: vec![],
                related_entities: vec!["e".to_string()],
                created_at: now,
                last_reinforced: now,
                fact_type: FactType::Pattern,
                valid_from: None,
                valid_until: None,
                superseded_by: None,
                supersedes: vec![],
                purged_at: Some(now),
                purge_reason: Some(old),
            };
            let bytes = bincode::serde::encode_to_vec(&record, bincode::config::standard())
                .expect("encode struct-tagged shape");
            let (got, is_legacy) =
                decode_semantic_fact_with_fallback(&bytes).expect("struct-tagged record decodes");
            assert!(is_legacy);
            assert_eq!(got.purged_at, Some(now), "{expected:?} lost purged_at");
            assert_eq!(got.purge_reason, Some(expected));
        }
    }

    /// Manual `valid_until` in the past must hide the fact from default
    /// `list()` but keep it visible under `list_filtered(include_expired=true)`.
    #[test]
    fn test_semantic_fact_list_excludes_expired() {
        on_both_backends(test_semantic_fact_list_excludes_expired_body);
    }

    fn test_semantic_fact_list_excludes_expired_body(store: SemanticFactStore) {
        let now = chrono::Utc::now();

        let mut alive = create_test_fact("alive", "Currently true");
        alive.valid_from = Some(now - chrono::Duration::days(2));
        store.store("user-1", &alive).unwrap();

        let mut dead = create_test_fact("dead", "No longer true");
        dead.valid_from = Some(now - chrono::Duration::days(5));
        dead.valid_until = Some(now - chrono::Duration::days(1));
        dead.superseded_by = Some("alive".to_string());
        store.store("user-1", &dead).unwrap();

        let visible = store.list("user-1", 100).unwrap();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, "alive");

        let all = store.list_filtered("user-1", 100, true).unwrap();
        assert_eq!(all.len(), 2);
    }

    /// Point-in-time query returns the fact valid at `at` and excludes facts
    /// that hadn't yet started or had already been invalidated.
    #[test]
    fn test_semantic_fact_as_of_returns_historical_state() {
        on_both_backends(test_semantic_fact_as_of_returns_historical_state_body);
    }

    fn test_semantic_fact_as_of_returns_historical_state_body(store: SemanticFactStore) {
        let now = chrono::Utc::now();
        let t1 = now - chrono::Duration::days(10);
        let t2 = now - chrono::Duration::days(5);
        let t_between = now - chrono::Duration::days(7);

        // Fact A: valid from t1 to t2 (then invalidated by B)
        let mut a = create_test_fact("fact-a", "Postgres v15 is supported");
        a.valid_from = Some(t1);
        a.valid_until = Some(t2);
        a.superseded_by = Some("fact-b".to_string());
        store.store("user-1", &a).unwrap();

        // Fact B: valid from t2 onward
        let mut b = create_test_fact("fact-b", "Postgres v16 is supported");
        b.valid_from = Some(t2);
        b.supersedes = vec!["fact-a".to_string()];
        store.store("user-1", &b).unwrap();

        let at_t_between = store.as_of("user-1", t_between, 100).unwrap();
        assert_eq!(at_t_between.len(), 1, "between t1 and t2: only A");
        assert_eq!(at_t_between[0].id, "fact-a");

        let at_now = store.as_of("user-1", now, 100).unwrap();
        assert_eq!(at_now.len(), 1, "now: only B (A invalidated)");
        assert_eq!(at_now[0].id, "fact-b");

        let before_t1 = store
            .as_of("user-1", t1 - chrono::Duration::days(1), 100)
            .unwrap();
        assert!(before_t1.is_empty(), "before t1: nothing yet");
    }

    /// `store_with_invalidation` with opposite-polarity high-cosine fact must
    /// invalidate the older fact and stamp `supersedes`/`superseded_by` links.
    #[test]
    fn test_semantic_fact_store_with_invalidation_supersedes_old() {
        on_both_backends(test_semantic_fact_store_with_invalidation_supersedes_old_body);
    }

    fn test_semantic_fact_store_with_invalidation_supersedes_old_body(store: SemanticFactStore) {
        let user = "user-1";

        // Embedding is the same vector for both, so cosine = 1.0 (above 0.80
        // threshold). Polarity differs because of the "not".
        let emb: Vec<f32> = (0..32).map(|i| (i as f32 + 1.0) * 0.01).collect();

        let mut old = create_test_fact("old", "Postgres v15 is supported");
        old.valid_from = Some(chrono::Utc::now() - chrono::Duration::hours(2));
        store.store(user, &old).unwrap();
        store.store_embedding(user, &old.id, &emb).unwrap();

        let new = SemanticFact {
            id: "new".to_string(),
            fact: "Postgres v15 is not supported".to_string(),
            confidence: 0.9,
            support_count: 1,
            source_memories: vec![],
            related_entities: vec!["rust".to_string(), "memory".to_string()],
            created_at: chrono::Utc::now(),
            last_reinforced: chrono::Utc::now(),
            fact_type: FactType::Pattern,
            valid_from: Some(chrono::Utc::now()),
            valid_until: None,
            superseded_by: None,
            supersedes: Vec::new(),
            purged_at: None,
            purge_reason: None,
        };

        let invalidated = store
            .store_with_invalidation(user, &new, Some(&emb))
            .unwrap();
        assert_eq!(invalidated, vec!["old".to_string()]);

        // Old fact is no longer in the default view.
        let visible = store.list(user, 100).unwrap();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, "new");

        // Old fact still readable directly, with the invalidation stamped.
        let old_back = store.get(user, "old").unwrap().unwrap();
        assert!(old_back.valid_until.is_some());
        assert_eq!(old_back.superseded_by.as_deref(), Some("new"));

        // New fact has the forward-pointer.
        let new_back = store.get(user, "new").unwrap().unwrap();
        assert_eq!(new_back.supersedes, vec!["old".to_string()]);
    }

    /// `find_contradictions` must skip silently when no embedding is provided.
    #[test]
    fn test_semantic_fact_no_embedding_skips_contradiction() {
        on_both_backends(test_semantic_fact_no_embedding_skips_contradiction_body);
    }

    fn test_semantic_fact_no_embedding_skips_contradiction_body(store: SemanticFactStore) {
        let user = "user-1";

        let mut old = create_test_fact("old", "Postgres v15 is supported");
        old.valid_from = Some(chrono::Utc::now() - chrono::Duration::hours(2));
        store.store(user, &old).unwrap();

        let new = SemanticFact {
            id: "new".to_string(),
            fact: "Postgres v15 is not supported".to_string(),
            confidence: 0.9,
            support_count: 1,
            source_memories: vec![],
            related_entities: vec!["rust".to_string(), "memory".to_string()],
            created_at: chrono::Utc::now(),
            last_reinforced: chrono::Utc::now(),
            fact_type: FactType::Pattern,
            valid_from: Some(chrono::Utc::now()),
            valid_until: None,
            superseded_by: None,
            supersedes: Vec::new(),
            purged_at: None,
            purge_reason: None,
        };

        // No embedding on either side — must not invalidate.
        let invalidated = store.store_with_invalidation(user, &new, None).unwrap();
        assert!(invalidated.is_empty());

        // Both visible.
        let visible = store.list(user, 100).unwrap();
        assert_eq!(visible.len(), 2);
    }

    /// One maintenance pass over a fact as `decay_facts_for_all_users` runs it at `now`,
    /// returning the confidence left in the store.
    fn decay_pass(
        store: &SemanticFactStore,
        user: &str,
        fact_id: &str,
        now: chrono::DateTime<chrono::Utc>,
    ) -> f32 {
        use crate::constants::{FACT_DECAY_GRACE_DAYS, FACT_DECAY_HALF_LIFE_BASE_DAYS};
        let mut fact = store.get(user, fact_id).unwrap().unwrap();
        let days_since_reinforcement = (now - fact.last_reinforced).num_days();
        if days_since_reinforcement > FACT_DECAY_GRACE_DAYS {
            let confidence_before = fact.confidence;
            let elapsed = (days_since_reinforcement - FACT_DECAY_GRACE_DAYS) as f64;
            let decay_factor = store
                .apply_decay(user, &fact, elapsed, FACT_DECAY_HALF_LIFE_BASE_DAYS)
                .unwrap();
            fact.confidence = (confidence_before * decay_factor).max(0.0);
            if (confidence_before - fact.confidence) > 0.001 {
                store.update(user, &fact).unwrap();
            }
        }
        store.get(user, fact_id).unwrap().unwrap().confidence
    }

    #[test]
    fn apply_decay_decays_each_interval_once() {
        on_both_backends(|store| {
            use crate::constants::FACT_DECAY_GRACE_DAYS;
            let user = "decay-user";
            let now = chrono::Utc::now();
            let mut fact = create_test_fact("f-decay", "tokio is the async runtime");
            fact.last_reinforced = now - chrono::Duration::days(FACT_DECAY_GRACE_DAYS + 90);
            store.store(user, &fact).unwrap();

            let once = decay_pass(&store, user, "f-decay", now);
            let expected = 0.8 * 0.5_f32.powf(90.0 / 180.0);
            assert!((once - expected).abs() < 1e-5, "{once} vs {expected}");

            // A second pass one second later owes nothing: the 90 days were applied once.
            let again = decay_pass(&store, user, "f-decay", now + chrono::Duration::seconds(1));
            assert_eq!(again, once);

            // Thirty days on, only those thirty days decay.
            let later = decay_pass(&store, user, "f-decay", now + chrono::Duration::days(30));
            let expected_later = once * 0.5_f32.powf(30.0 / 180.0);
            assert!(
                (later - expected_later).abs() < 1e-5,
                "{later} vs {expected_later}"
            );

            assert!(store.last_decayed_at(user, "f-decay").unwrap().is_some());
            assert!(store.delete(user, "f-decay").unwrap());
            assert!(
                store.last_decayed_at(user, "f-decay").unwrap().is_none(),
                "deleting a fact deletes its watermark"
            );
        });
    }

    #[test]
    fn decay_too_small_to_record_keeps_accruing() {
        on_both_backends(|store| {
            use crate::constants::FACT_DECAY_GRACE_DAYS;
            let user = "accrual-user";
            let now = chrono::Utc::now();
            let mut fact = create_test_fact("f-accrue", "a slowly fading fact");
            fact.confidence = 0.2;
            fact.last_reinforced = now - chrono::Duration::days(FACT_DECAY_GRACE_DAYS + 1);
            store.store(user, &fact).unwrap();

            // One day at a 180-day half-life drops 0.2 by under 0.001: nothing is recorded.
            assert_eq!(decay_pass(&store, user, "f-accrue", now), 0.2);
            assert!(store.last_decayed_at(user, "f-accrue").unwrap().is_none());

            // Two days later the three days owed are applied together.
            let after = decay_pass(&store, user, "f-accrue", now + chrono::Duration::days(2));
            let expected = 0.2 * 0.5_f32.powf(3.0 / 180.0);
            assert!((after - expected).abs() < 1e-6, "{after} vs {expected}");

            // The watermark is not a primary row: listings still see one fact.
            assert_eq!(store.list(user, 10).unwrap().len(), 1);
            assert_eq!(store.list_users(10).unwrap(), vec![user.to_string()]);
        });
    }
}
