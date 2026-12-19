//! Health and Infrastructure Handlers
//!
//! Kubernetes probes, metrics, and system health endpoints.

use axum::{
    extract::{Extension, Query, State},
    http::StatusCode,
    response::Json,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::state::MultiUserMemoryManager;
use super::types::{ContextStatus, MemoryEvent};
use super::utils::resolve_request_user_id;
use crate::auth::AuthenticatedUser;
use crate::errors::AppError;
use crate::metrics;

/// Application state type alias
pub type AppState = std::sync::Arc<MultiUserMemoryManager>;

/// Health response for main health endpoint
#[derive(serde::Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub build: String,
    pub built_at: String,
    pub requested_storage_backend: String,
    pub effective_storage_backend: String,
    pub users_count: usize,
    pub users_in_cache: usize,
    pub user_evictions: usize,
    pub max_cache_size: usize,
    /// The primary embedder this process chose (id, model, dimension, kind, reason). `null`
    /// until the first user's memory system has been constructed. Measured 2026-09-10: the
    /// running server was on hash-bigram vectors and nothing on this endpoint said so.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedder: Option<crate::embeddings::PrimaryEmbedderInfo>,
    /// The primary-embedder swap, once one has started in this process.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedder_swap: Option<super::embedder_swap::SwapStatus>,
    /// Whether any tenant holds data, at boot.
    ///
    /// A BOOLEAN, not the census. `users_count` over an empty store is the
    /// 2026-09-10 outage, and "is there data" is what tells the two apart — but
    /// this route is unauthenticated, and the count itself is a tenant census
    /// handed to any caller. The full census is on the authenticated
    /// `/api/health/index` route.
    pub has_tenant_data: bool,
    /// Embedding spaces across the users in cache, summed by space: memories each index holds,
    /// backlog rows waiting for a vector in the space, and memories stored in it that an index
    /// in another space refused. Space ids name models and widths, never a tenant.
    pub embedding_spaces: Vec<crate::embeddings::space::SpaceSummary>,
    /// Users in cache whose corpus no index here can search by vector: memories stored, none
    /// indexed, vectors waiting. Any makes `status` degraded. A count, never a tenant id.
    #[serde(skip_serializing_if = "is_zero")]
    pub orphaned_corpora: usize,
    /// Space migrations under way for users in cache: a change of embedder re-embedding in the
    /// background, or the one-time stamp of spaces. Absent when none is running.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub space_migrations: Vec<crate::memory::space_migration::MigrationProgress>,
    /// One entry per store currently refusing writes; absent when none is.
    /// Measured 2026-10-11: this endpoint served `healthy` through 11,088
    /// consecutive failed writes.
    ///
    /// An array rather than one object because this process runs one RocksDB per
    /// tenant: one latched store out of twelve is `degraded`, and the response
    /// has to say which. It says so by opaque `store` id — this route is
    /// unauthenticated, and `LatchSnapshot` documents why no path ships.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub write_latch: Vec<crate::storage::write_latch::LatchSnapshot>,
    /// Embeddings produced by the fallback path because the embedder was
    /// unavailable.
    ///
    /// Non-zero means recall quality is degraded: a fallback vector has the
    /// right dimension and the wrong meaning, so recall falls back to lexical
    /// noise, and every memory written while the counter climbs is
    /// permanently embedded with it. The write still succeeds, so this is the
    /// only place the degradation is visible.
    pub embedder_fallbacks: u64,
    /// Whether the store is encrypted at rest: `enabled` or `disabled`.
    ///
    /// The README's "your disk, your keys" is a claim about the DEFAULT
    /// configuration, and the default configuration is plaintext unless
    /// `VELD_KEYSTORE_PATH` is set. Reporting the posture is the difference
    /// between a claim and a fact.
    pub encryption_at_rest: &'static str,
    /// Writes that landed in the primary store but not in a derived store.
    ///
    /// The count, not the detail: the detail is in the log, and a body that
    /// carries it would leak the shape of a tenant's writes to an
    /// unauthenticated caller.
    pub write_divergences: u64,
}

/// `status` and the latch detail from one rule, so the handler and its tests
/// cannot disagree about what "degraded" means.
///
/// The status code is part of that rule, not a separate decision. `/health`
/// used to answer 200 with `"status": "degraded"` in the body, which is a
/// signal no orchestrator reads: a Kubernetes probe or a load balancer sees
/// 200 OK while every write on that node returns 503 `STORAGE_WRITE_LATCHED`.
/// A latched store means writes are failing *now*, so the endpoint that
/// reports the process's health has to fail with it. `/health/live` stays the
/// liveness probe (the process is alive) and `/health/ready` keeps its own
/// narrower rule (see [`ready_decision`]).
fn write_latch_fields(
    latch: &crate::storage::write_latch::WriteLatch,
) -> (
    StatusCode,
    String,
    Vec<crate::storage::write_latch::LatchSnapshot>,
) {
    let latched = latch.snapshot();
    if latched.is_empty() {
        (StatusCode::OK, "healthy".to_string(), latched)
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "degraded".to_string(),
            latched,
        )
    }
}

/// Readiness of the process, not of one tenant: 503 while the shared stores are
/// unusable or when ANY store is hard-latched. A soft latch is still inside its
/// bounded recovery and the next write may land; a tenant still opening delays
/// only that tenant's requests (they wait on the blocking pool, not on a worker),
/// so it is reported as `tenant_open_waiters` without failing readiness, which a
/// load balancer would otherwise apply to every tenant on every reopen after an
/// idle eviction. Returns the hard-latched store count, which the status code
/// cannot carry and which is the difference between one tenant affected and all
/// of them.
fn ready_decision(
    shared_stores_ready: bool,
    latch: &crate::storage::write_latch::WriteLatch,
) -> (StatusCode, &'static str, usize) {
    let hard_stores = latch.hard_count();
    if shared_stores_ready && hard_stores == 0 {
        (StatusCode::OK, "ready", 0)
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not_ready", hard_stores)
    }
}

/// Main health check endpoint.
///
/// Returns **503** when any store is latched: a latched store is refusing
/// writes, so the process is not healthy even though it is alive and
/// answering. `/health/live` is the liveness probe and stays 200; this is the
/// one an orchestrator should point its readiness check at.
pub async fn health(State(state): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    let users_in_cache = state.users_in_cache();
    let user_evictions = state.user_evictions();
    let config = state.server_config();
    let (mut code, status, write_latch) = write_latch_fields(crate::storage::write_latch::global());
    let (embedding_spaces, orphaned_corpora, space_migrations) = embedding_spaces(&state);
    let status = if orphaned_corpora > 0 {
        // "degraded" and a 200 are the same defect this endpoint existed to
        // fix: a body field no orchestrator reads. A degraded process fails.
        code = StatusCode::SERVICE_UNAVAILABLE;
        "degraded".to_string()
    } else {
        status
    };

    (
        code,
        Json(HealthResponse {
            status,
            version: env!("VELD_VERSION_FULL").to_string(),
            build: env!("VELD_BUILD_NUMBER").to_string(),
            built_at: env!("VELD_BUILD_TIMESTAMP").to_string(),
            requested_storage_backend: config.requested_storage_backend.to_string(),
            effective_storage_backend: config.effective_storage_backend.to_string(),
            users_count: state.list_users().len(),
            users_in_cache,
            user_evictions,
            max_cache_size: config.max_users_in_memory,
            embedder: crate::embeddings::primary_embedder_info(),
            embedder_swap: Some(state.embedder_swap.status())
                .filter(|s| s.state != super::embedder_swap::SwapState::Idle),
            has_tenant_data: !state.backend_census.is_empty(),
            embedding_spaces,
            orphaned_corpora,
            space_migrations,
            write_latch,
            embedder_fallbacks: crate::embeddings::embedder_fallbacks(),
            encryption_at_rest: encryption_at_rest(),
            write_divergences: crate::metrics::write_divergences(),
        }),
    )
}

/// Whether the store is encrypted at rest.
///
/// `enabled` when a keystore is configured. The keystore is what seals the
/// records, so its absence is the absence of encryption — there is no
/// separate switch to get wrong.
fn encryption_at_rest() -> &'static str {
    match std::env::var("VELD_KEYSTORE_PATH") {
        Ok(p) if !p.trim().is_empty() => "enabled",
        _ => "disabled",
    }
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Cached users only, and only those not busy: a probe must neither load a tenant nor wait on
/// one. Returns the summed spaces, how many corpora are cut off from vector search, and the
/// migrations under way.
fn embedding_spaces(
    state: &MultiUserMemoryManager,
) -> (
    Vec<crate::embeddings::space::SpaceSummary>,
    usize,
    Vec<crate::memory::space_migration::MigrationProgress>,
) {
    let mut summaries = Vec::new();
    let mut orphaned = 0usize;
    let mut migrations = Vec::new();
    for user_id in state.list_cached_users() {
        // The cache itself, not get_user_memory: a user evicted since the listing is skipped,
        // never loaded.
        let Some(memory) = state.user_memories.get(&user_id) else {
            continue;
        };
        let Some(guard) = memory.try_read() else {
            continue;
        };
        match guard.space_health() {
            Ok((spaces, cut_off)) => {
                summaries.extend(spaces);
                orphaned += usize::from(cut_off);
            }
            Err(e) => tracing::debug!("embedding spaces unreadable for a cached user: {e}"),
        }
        if let Some(m) = guard.space_migration().filter(|m| !m.is_finished()) {
            migrations.push((&m).into());
        }
    }
    (
        crate::embeddings::space::merge_summaries(summaries),
        orphaned,
        migrations,
    )
}

/// Liveness probe - indicates if process is alive and not deadlocked
/// Returns 200 OK if service is running (minimal check, always succeeds if reachable)
pub async fn health_live() -> (StatusCode, Json<LiveResponse>) {
    (
        StatusCode::OK,
        Json(LiveResponse {
            status: "alive",
            timestamp: chrono::Utc::now().to_rfc3339(),
        }),
    )
}

/// Reply of `GET /health/live`.
#[derive(Debug, Serialize)]
pub struct LiveResponse {
    /// Always `alive`.
    pub status: &'static str,
    /// RFC 3339.
    pub timestamp: String,
}

/// Reply of `GET /health/ready`. `reason` and `hard_latched_stores` appear only while a
/// store's write latch is hard-set, with the 503 that goes with it.
#[derive(Debug, Serialize)]
pub struct ReadyResponse {
    /// `ready`, `not_ready` or `degraded`.
    pub status: &'static str,
    pub version: &'static str,
    pub effective_storage_backend: &'static str,
    pub users_in_cache: usize,
    /// Requests waiting for a tenant store to open.
    pub tenant_open_waiters: usize,
    /// RFC 3339.
    pub timestamp: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hard_latched_stores: Option<usize>,
}

/// Readiness probe — system-level only. **PUBLIC, unauthenticated.**
///
/// Returns 503 if core shared storage was not initialized successfully.
///
/// Per-user readiness lives on the authenticated `/api/health/ready` route
/// (see `health_ready_user`). The previous `?user_id=` branch leaked
/// per-tenant cache residency, existence-on-disk, and memory/graph stats to
/// any unauthenticated caller. The structural rule is: nothing on the public
/// router reads `?user_id=` for per-tenant data — see `PUBLIC_PATHS` in
/// `router.rs` and the `public_router_has_no_per_user_handlers` test.
pub async fn health_ready(State(state): State<AppState>) -> (StatusCode, Json<ReadyResponse>) {
    let tenant_open_waiters = state.tenant_open_waiters();
    let (status_code, status_str, hard_stores) =
        ready_decision(state.is_ready(), crate::storage::write_latch::global());

    let latched = hard_stores > 0;
    let body = ReadyResponse {
        status: status_str,
        version: env!("VELD_VERSION_FULL"),
        effective_storage_backend: state.server_config().effective_storage_backend.as_str(),
        users_in_cache: state.users_in_cache(),
        tenant_open_waiters,
        timestamp: chrono::Utc::now().to_rfc3339(),
        reason: latched.then_some("storage_write_latched"),
        hard_latched_stores: latched.then_some(hard_stores),
    };
    (status_code, Json(body))
}

/// Reply of `GET /api/health/ready`. The counters are present only when the tenant is
/// cached and its store is not locked; `reason` says why they are absent.
#[derive(Debug, Serialize)]
pub struct UserReadyResponse {
    /// `ready` or `not_ready`: the server, not the tenant.
    pub status: &'static str,
    pub user_id: String,
    pub user_ready: bool,
    /// Whether the tenant's store is open in memory.
    pub cached: bool,
    /// Only when not cached.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exists_on_disk: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_stats: Option<UserMemoryCounts>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_health: Option<UserIndexHealth>,
    /// Present with the counters; `null` when the tenant has no graph.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_stats: Option<Option<GraphCounts>>,
    /// RFC 3339.
    pub timestamp: String,
}

/// Memory counts of one tenant.
#[derive(Debug, Serialize, Deserialize)]
pub struct UserMemoryCounts {
    pub total_memories: usize,
    pub working_memory_count: usize,
    pub session_memory_count: usize,
    pub long_term_memory_count: usize,
    pub vector_index_count: usize,
}

/// Vector-index health of one tenant.
#[derive(Debug, Serialize, Deserialize)]
pub struct UserIndexHealth {
    pub total_vectors: usize,
    pub incremental_inserts: usize,
    pub deleted_count: usize,
    pub deletion_ratio: f32,
    pub needs_rebuild: bool,
    pub needs_compaction: bool,
    /// `null` when there is no secondary index.
    pub secondary: Option<UserSecondaryIndexHealth>,
}

/// Health of a tenant's secondary vector index.
#[derive(Debug, Serialize, Deserialize)]
pub struct UserSecondaryIndexHealth {
    pub total_vectors: usize,
    pub incremental_inserts: usize,
    pub deleted_count: usize,
    pub deletion_ratio: f32,
    pub needs_rebuild: bool,
    pub needs_compaction: bool,
}

/// Node and edge counts of a tenant's graph.
#[derive(Debug, Serialize, Deserialize)]
pub struct GraphCounts {
    pub entity_count: usize,
    pub relationship_count: usize,
    pub episode_count: usize,
}

/// Per-user readiness probe — **authenticated**. Tenant binding is enforced
/// via `resolve_request_user_id` (same pattern as `delete_memory`), so a
/// multi-tenant caller cannot probe another tenant via `?user_id=`.
///
/// Only checks already-cached users — never triggers lazy initialisation,
/// which would let a caller spin up arbitrary RocksDB instances by probing.
pub async fn health_ready_user(
    State(state): State<AppState>,
    authenticated_user: Option<Extension<AuthenticatedUser>>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<(StatusCode, Json<UserReadyResponse>), AppError> {
    let user_id = resolve_request_user_id(
        params.get("user_id").map(String::as_str),
        authenticated_user.as_ref().map(|extension| &extension.0),
    )?;

    let ready = state.is_ready();
    let status_code = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let status_str = if ready { "ready" } else { "not_ready" };

    // The cache itself, never the accessors: a tenant evicted since it was last seen would
    // otherwise be reopened by this probe.
    let Some(memory) = state.user_memories.get(&user_id) else {
        let exists_on_disk = state.list_users().contains(&user_id);
        return Ok((
            status_code,
            Json(UserReadyResponse {
                status: status_str,
                user_id,
                user_ready: false,
                cached: false,
                exists_on_disk: Some(exists_on_disk),
                reason: Some(if exists_on_disk {
                    "user exists but is not loaded in cache"
                } else {
                    "user does not exist"
                }),
                memory_stats: None,
                index_health: None,
                graph_stats: None,
                timestamp: chrono::Utc::now().to_rfc3339(),
            }),
        ));
    };

    let Some(guard) = memory.try_read() else {
        return Ok((
            status_code,
            Json(UserReadyResponse {
                status: status_str,
                user_id,
                user_ready: true,
                cached: true,
                exists_on_disk: None,
                reason: Some("memory system is locked (concurrent operation in progress)"),
                memory_stats: None,
                index_health: None,
                graph_stats: None,
                timestamp: chrono::Utc::now().to_rfc3339(),
            }),
        ));
    };

    let stats = guard.stats();
    let index_health = guard.index_health();
    // The graph cache can expire a graph its tenant's memory still holds, so that handle is the
    // fallback; neither lookup opens anything.
    let graph = state
        .graph_memories
        .get(&user_id)
        .or_else(|| guard.graph_memory().cloned());
    let graph_stats = graph.map(|graph| {
        let g = graph.read();
        let gs = g.get_stats().unwrap_or_default();
        GraphCounts {
            entity_count: gs.entity_count,
            relationship_count: gs.relationship_count,
            episode_count: gs.episode_count,
        }
    });

    Ok((
        status_code,
        Json(UserReadyResponse {
            status: status_str,
            user_id,
            user_ready: true,
            cached: true,
            exists_on_disk: None,
            reason: None,
            memory_stats: Some(UserMemoryCounts {
                total_memories: stats.total_memories,
                working_memory_count: stats.working_memory_count,
                session_memory_count: stats.session_memory_count,
                long_term_memory_count: stats.long_term_memory_count,
                vector_index_count: stats.vector_index_count,
            }),
            index_health: Some(UserIndexHealth {
                total_vectors: index_health.total_vectors,
                incremental_inserts: index_health.incremental_inserts,
                deleted_count: index_health.deleted_count,
                deletion_ratio: index_health.deletion_ratio,
                needs_rebuild: index_health.needs_rebuild,
                needs_compaction: index_health.needs_compaction,
                secondary: index_health
                    .secondary
                    .as_ref()
                    .map(|s| UserSecondaryIndexHealth {
                        total_vectors: s.total_vectors,
                        incremental_inserts: s.incremental_inserts,
                        deleted_count: s.deleted_count,
                        deletion_ratio: s.deletion_ratio,
                        needs_rebuild: s.needs_rebuild,
                        needs_compaction: s.needs_compaction,
                    }),
            }),
            graph_stats: Some(graph_stats),
            timestamp: chrono::Utc::now().to_rfc3339(),
        }),
    ))
}

/// Reply of `GET /health/index`: vector-index health summed over the cached tenants.
#[derive(Debug, Serialize)]
pub struct IndexHealthResponse {
    /// Always `ok`.
    pub status: &'static str,
    pub users_checked: usize,
    pub total_vectors: usize,
    pub total_incremental_inserts: usize,
    pub users_needing_rebuild_count: usize,
    /// Tenants with memories stored but not in the vector or lexical index.
    pub users_with_index_shortfall_count: usize,
    pub users_coverage_unreadable_count: usize,
    pub rebuild_threshold: usize,
    /// RFC 3339.
    pub timestamp: String,
}

/// Reply of `GET /api/health/index`: one tenant's index coverage and health.
#[derive(Debug, Serialize, Deserialize)]
pub struct UserIndexHealthResponse {
    /// Always `ok`.
    pub status: String,
    pub user_id: String,
    pub index_coverage: IndexCoverage,
    pub total_vectors: usize,
    pub incremental_inserts: usize,
    pub needs_rebuild: bool,
    pub rebuild_threshold: usize,
    /// `incremental_inserts` as a percentage of `rebuild_threshold`, capped at 100.
    pub degradation_percent: f64,
    /// `null` when there is no secondary index.
    pub secondary: Option<SecondaryIndexSummary>,
    /// Every non-primary embedding space's index, the secondary's included.
    pub spaces: Vec<SpaceIndexSummary>,
    /// RFC 3339.
    pub timestamp: String,
}

/// Populations, not error counts: a memory stored and never indexed is unretrievable and
/// raises nothing for a counter to see.
#[derive(Debug, Serialize, Deserialize)]
pub struct IndexCoverage {
    pub stored: usize,
    pub vector_indexed: usize,
    pub lexically_indexed: usize,
    /// True when either index holds fewer memories than the store.
    pub shortfall: bool,
    /// `maintained` for the running count, `recount` when `exact=true` walked the store.
    pub stored_source: String,
}

/// One embedding space's index, as `GET /api/health/index` summarises it.
#[derive(Debug, Serialize, Deserialize)]
pub struct SpaceIndexSummary {
    pub space: String,
    /// `f32` or `pq`.
    pub codec: String,
    pub memories: usize,
    pub total_vectors: usize,
    pub vector_bytes: usize,
    pub deleted_count: usize,
    pub needs_rebuild: bool,
    pub needs_compaction: bool,
}

/// The secondary index, as `GET /api/health/index` summarises it.
#[derive(Debug, Serialize, Deserialize)]
pub struct SecondaryIndexSummary {
    pub total_vectors: usize,
    pub needs_rebuild: bool,
    pub deletion_ratio: f32,
}

/// Vector index health — aggregate-only. **PUBLIC, unauthenticated.**
///
/// Reports totals across currently-cached users without naming any of them.
/// The per-user branch (and the raw internal error body it leaked on the
/// failure path) has been moved behind auth in `health_index_user`. Same
/// disclosure class as the readiness probe: enumerating cached user IDs and
/// returning rebuild-threshold ratios is per-tenant metadata.
pub async fn health_index(
    State(state): State<AppState>,
) -> (StatusCode, Json<IndexHealthResponse>) {
    // Read health across cached users only — never trigger lazy init from a
    // public probe (otherwise every probe opens RocksDB for every on-disk
    // user, exhausting FDs).
    let mut total_vectors: usize = 0;
    let mut total_incremental: usize = 0;
    let mut users_checked: usize = 0;
    let mut users_needing_rebuild: usize = 0;
    let mut users_with_shortfall: usize = 0;
    for user_id in state.list_cached_users() {
        // The cache itself, not get_user_memory: a tenant evicted since the listing
        // would otherwise be reopened by this probe, on the worker serving it.
        if let Some(memory) = state.user_memories.get(&user_id) {
            let guard = memory.read();
            let h = guard.index_health();
            total_vectors += h.total_vectors;
            total_incremental += h.incremental_inserts;
            if h.needs_rebuild {
                users_needing_rebuild += 1;
            }
            // Stored-vs-indexed, counted the same aggregate way as the rebuild
            // flag above. `stored` is the maintained count, not a key scan: an
            // unauthenticated probe must not cost a store read per cached user.
            // The exact population check is the authenticated per-user route.
            let (stored, vec_idx, lex_idx) = guard.index_coverage_cached();
            if vec_idx < stored || lex_idx < stored {
                users_with_shortfall += 1;
            }
            users_checked += 1;
        }
    }

    (
        StatusCode::OK,
        Json(IndexHealthResponse {
            status: "ok",
            users_checked,
            total_vectors,
            total_incremental_inserts: total_incremental,
            users_needing_rebuild_count: users_needing_rebuild,
            users_with_index_shortfall_count: users_with_shortfall,
            // Kept for existing clients: a maintained count is never unreadable.
            users_coverage_unreadable_count: 0,
            rebuild_threshold: crate::vector_db::vamana::REBUILD_THRESHOLD,
            timestamp: chrono::Utc::now().to_rfc3339(),
        }),
    )
}

/// Per-user vector index health — **authenticated**. Same tenant-binding
/// pattern as `delete_memory`: `resolve_request_user_id` rejects a `?user_id=`
/// that does not match the API key's tenant binding.
pub async fn health_index_user(
    State(state): State<AppState>,
    authenticated_user: Option<Extension<AuthenticatedUser>>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<(StatusCode, Json<UserIndexHealthResponse>), AppError> {
    let user_id = resolve_request_user_id(
        params.get("user_id").map(String::as_str),
        authenticated_user.as_ref().map(|extension| &extension.0),
    )?;

    // Dashboards poll this per tenant every few seconds; a key walk per poll was the
    // largest route by total time on a 15k-memory store. The maintained count answers
    // them; `exact=true` recounts the store for a caller that must not trust it.
    let exact = params
        .get("exact")
        .is_some_and(|v| matches!(v.as_str(), "1" | "true"));

    let memory = state
        .get_user_memory_async(&user_id)
        .await
        .map_err(AppError::Internal)?;
    let (health, coverage) = tokio::task::spawn_blocking(move || {
        let guard = memory.read();
        let health = guard.index_health();
        // Populations, not error counts: a memory stored and never indexed is
        // unretrievable and raises nothing for a counter to see.
        let coverage = if exact {
            guard.index_coverage()?
        } else {
            guard.index_coverage_cached()
        };
        anyhow::Ok((health, coverage))
    })
    .await
    .map_err(|e| AppError::Internal(anyhow::anyhow!("index health task failed: {e}")))?
    .map_err(AppError::Internal)?;
    let (stored, vector_indexed, lexically_indexed) = coverage;
    let degradation_percent = if health.rebuild_threshold > 0 {
        (health.incremental_inserts as f64 / health.rebuild_threshold as f64 * 100.0).min(100.0)
    } else {
        0.0
    };
    Ok((
        StatusCode::OK,
        Json(UserIndexHealthResponse {
            status: "ok".to_string(),
            user_id,
            index_coverage: IndexCoverage {
                stored,
                vector_indexed,
                lexically_indexed,
                shortfall: vector_indexed < stored || lexically_indexed < stored,
                stored_source: if exact { "recount" } else { "maintained" }.to_string(),
            },
            total_vectors: health.total_vectors,
            incremental_inserts: health.incremental_inserts,
            needs_rebuild: health.needs_rebuild,
            rebuild_threshold: health.rebuild_threshold,
            degradation_percent,
            secondary: health.secondary.as_ref().map(|s| SecondaryIndexSummary {
                total_vectors: s.total_vectors,
                needs_rebuild: s.needs_rebuild,
                deletion_ratio: s.deletion_ratio,
            }),
            spaces: health
                .spaces
                .iter()
                .map(|s| SpaceIndexSummary {
                    space: s.space.to_string(),
                    codec: s.codec.to_string(),
                    memories: s.memories,
                    total_vectors: s.total_vectors,
                    vector_bytes: s.vector_bytes,
                    deleted_count: s.deleted_count,
                    needs_rebuild: s.needs_rebuild,
                    needs_compaction: s.needs_compaction,
                })
                .collect(),
            timestamp: chrono::Utc::now().to_rfc3339(),
        }),
    ))
}

/// Prometheus metrics endpoint for observability
pub async fn metrics_endpoint(State(state): State<AppState>) -> Result<String, StatusCode> {
    use prometheus::Encoder;

    // Update memory usage gauges before serving metrics
    let users_in_cache = state.users_in_cache();
    metrics::ACTIVE_USERS.set(users_in_cache as i64);

    // Aggregate metrics across all users
    let (mut total_working, mut total_session, mut total_longterm, mut total_heap) =
        (0i64, 0i64, 0i64, 0i64);
    let mut total_vectors = 0i64;

    // CACHED users only. `list_users()` is a FILESYSTEM listing, so pairing it with
    // `get_user_memory()` opened a RocksDB instance for every user not currently
    // resident — meaning a Prometheus scrape monotonically grew memory and FD usage
    // AND mutated the user cache. That churn drives eviction, which is the condition
    // the graph/user-memory reopen race needs, so scraping made an unrelated 500
    // more likely. Metrics now describe what is resident, which is also the honest
    // reading of a gauge that is set from resident state.
    //
    // The take(100) cap is retained from the original: it truncates the aggregate
    // silently, but max_users_in_memory bounds the cache well below it in practice.
    for user_id in state.list_cached_users().iter().take(100) {
        // The cache itself: a tenant evicted since the listing is skipped, not reopened.
        if let Some(memory_sys) = state.user_memories.get(user_id) {
            if let Some(guard) = memory_sys.try_read() {
                let stats = guard.stats();
                total_working += stats.working_memory_count as i64;
                total_session += stats.session_memory_count as i64;
                total_longterm += stats.long_term_memory_count as i64;
                total_heap += (stats.total_memories * 250) as i64;
                total_vectors += stats.total_memories as i64;
            }
        }
    }

    // Set aggregate metrics
    metrics::MEMORIES_BY_TIER
        .with_label_values(&["working"])
        .set(total_working);
    metrics::MEMORIES_BY_TIER
        .with_label_values(&["session"])
        .set(total_session);
    metrics::MEMORIES_BY_TIER
        .with_label_values(&["longterm"])
        .set(total_longterm);
    metrics::MEMORY_HEAP_BYTES_TOTAL.set(total_heap);
    metrics::VECTOR_INDEX_SIZE_TOTAL.set(total_vectors);

    // Gather and encode metrics
    let encoder = prometheus::TextEncoder::new();
    let metric_families = metrics::METRICS_REGISTRY.gather();

    let mut buffer = Vec::new();
    encoder
        .encode(&metric_families, &mut buffer)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    String::from_utf8(buffer).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

/// Context status request from Claude Code status line
#[derive(Debug, Deserialize)]
pub struct ContextStatusRequest {
    pub session_id: String,
    pub tokens_used: u64,
    pub tokens_budget: u64,
    pub current_dir: Option<String>,
    pub model: Option<String>,
}

/// Update context status from Claude Code status line script
pub async fn update_context_status(
    State(state): State<AppState>,
    Json(req): Json<ContextStatusRequest>,
) -> (StatusCode, Json<ContextStatusUpdateResponse>) {
    // Validate session_id length to prevent abuse
    if req.session_id.len() > 128 {
        return (
            StatusCode::BAD_REQUEST,
            Json(ContextStatusUpdateResponse::Rejected {
                error: "session_id must be 128 characters or fewer".to_string(),
            }),
        );
    }

    // Enforce size cap on context_sessions map to prevent memory exhaustion
    if !state.context_sessions().contains_key(&req.session_id)
        && state.context_sessions().len() >= 10_000
    {
        tracing::warn!(
            "context_sessions at capacity (10,000), rejecting new session_id={}",
            &req.session_id
        );
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ContextStatusUpdateResponse::Rejected {
                error: "too many active context sessions".to_string(),
            }),
        );
    }

    let percent_used = if req.tokens_budget > 0 {
        ((req.tokens_used as f64 / req.tokens_budget as f64) * 100.0) as u8
    } else {
        0
    };

    let status = ContextStatus {
        session_id: Some(req.session_id.clone()),
        tokens_used: req.tokens_used,
        tokens_budget: req.tokens_budget,
        percent_used,
        current_task: req.current_dir,
        model: req.model,
        updated_at: chrono::Utc::now(),
    };

    state
        .context_sessions()
        .insert(req.session_id.clone(), status.clone());

    state.broadcast_context(status);

    state.emit_event(MemoryEvent {
        event_type: "CONTEXT_UPDATE".to_string(),
        timestamp: chrono::Utc::now(),
        user_id: "system".to_string(),
        memory_id: Some(req.session_id),
        content_preview: Some(format!(
            "{}% ({}/{})",
            percent_used, req.tokens_used, req.tokens_budget
        )),
        memory_type: Some("Context".to_string()),
        importance: None,
        count: None,
        entities: None,
        results: None,
    });

    (
        StatusCode::OK,
        Json(ContextStatusUpdateResponse::Updated {
            success: true,
            percent_used,
        }),
    )
}

/// Reply of `POST /api/context/status`: `Updated` with 200, `Rejected` with 400 for a
/// `session_id` over 128 characters or 503 when 10 000 sessions are already tracked.
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ContextStatusUpdateResponse {
    Updated { success: bool, percent_used: u8 },
    Rejected { error: String },
}

/// Get all active context sessions (auto-cleans stale sessions > 5 mins old)
pub async fn get_context_status(State(state): State<AppState>) -> Json<Vec<ContextStatus>> {
    let now = chrono::Utc::now();
    let stale_threshold = chrono::Duration::minutes(5);

    let stale_ids: Vec<String> = state
        .context_sessions()
        .iter()
        .filter(|r| now - r.value().updated_at > stale_threshold)
        .map(|r| r.key().clone())
        .collect();

    for id in stale_ids {
        state.context_sessions().remove(&id);
    }

    let mut sessions: Vec<ContextStatus> = state
        .context_sessions()
        .iter()
        .map(|r| r.value().clone())
        .collect();
    sessions.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Json(sessions)
}

#[cfg(test)]
mod write_latch_reporting {
    use super::*;
    use crate::storage::write_latch::WriteLatch;
    use std::path::Path;

    const PRODUCTION_MESSAGE: &str =
        "IO error: No space left on device: While open a file for appending: /store/000585.log";

    /// Every field but `status` / `write_latch` is filler — the assertions are
    /// about the two the latch decides.
    fn response_json(latch: &WriteLatch) -> (StatusCode, serde_json::Value) {
        let (code, status, write_latch) = write_latch_fields(latch);
        let response = HealthResponse {
            status,
            version: "test".to_string(),
            build: "0".to_string(),
            built_at: "test".to_string(),
            requested_storage_backend: "rocksdb".to_string(),
            effective_storage_backend: "rocksdb".to_string(),
            users_count: 0,
            users_in_cache: 0,
            user_evictions: 0,
            max_cache_size: 0,
            embedder: None,
            embedder_swap: None,
            has_tenant_data: false,
            embedding_spaces: Vec::new(),
            orphaned_corpora: 0,
            space_migrations: Vec::new(),
            write_latch,
            embedder_fallbacks: 0,
            encryption_at_rest: "disabled",
            write_divergences: 0,
        };
        (
            code,
            serde_json::to_value(&response).expect("HealthResponse serializes"),
        )
    }

    fn latch_at(latch: &WriteLatch, path: &str) {
        latch.note_write_error(Path::new(path), &anyhow::anyhow!("{PRODUCTION_MESSAGE}"));
    }

    #[test]
    fn an_unlatched_store_serializes_as_healthy_with_no_latch_field() {
        let (code, body) = response_json(&WriteLatch::new());
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["status"], "healthy");
        assert!(body.get("write_latch").is_none());
    }

    /// The regression this endpoint existed to fail: a latched store used to
    /// answer 200 with "degraded" in the body, so a probe saw a healthy
    /// process while every write returned 503.
    #[test]
    fn a_latched_store_answers_503_not_200() {
        let latch = WriteLatch::new();
        latch_at(&latch, "/var/lib/veld/users/tenant-a/storage");

        let (code, body) = response_json(&latch);
        assert_eq!(
            code,
            StatusCode::SERVICE_UNAVAILABLE,
            "a latched store must fail the health endpoint, not report itself in the body"
        );
        assert_eq!(body["status"], "degraded");
    }

    #[test]
    fn a_latched_store_serializes_as_degraded_and_carries_the_latch() {
        let latch = WriteLatch::new();
        latch_at(&latch, "/var/lib/veld/users/tenant-a/storage");

        let (_code, body) = response_json(&latch);
        assert_eq!(body["status"], "degraded");
        let reported = body["write_latch"]
            .as_array()
            .expect("write_latch is an array");
        assert_eq!(reported.len(), 1);
        assert_eq!(
            reported[0]["store"],
            crate::storage::write_latch::store_id(Path::new(
                "/var/lib/veld/users/tenant-a/storage"
            ))
        );
        assert_eq!(reported[0]["condition"], "no_space_left_on_device");
        assert_eq!(reported[0]["failed_writes"], 1);
        assert_eq!(reported[0]["hard"], false);
    }

    #[test]
    fn two_latched_stores_both_appear_and_clearing_one_leaves_the_other() {
        let latch = WriteLatch::new();
        let a = "/var/lib/veld/users/tenant-a/storage";
        let b = "/var/lib/veld/users/tenant-b/storage";
        latch_at(&latch, a);
        latch_at(&latch, b);

        let (_code, body) = response_json(&latch);
        assert_eq!(body["status"], "degraded");
        assert_eq!(
            body["write_latch"].as_array().expect("array").len(),
            2,
            "one process runs one store per tenant; the response must name both"
        );

        latch.note_write_ok(Path::new(a));
        let (_code, body) = response_json(&latch);
        assert_eq!(
            body["status"], "degraded",
            "a write landing on one store says nothing about the other"
        );
        let remaining = body["write_latch"].as_array().expect("array");
        assert_eq!(remaining.len(), 1);
        assert_eq!(
            remaining[0]["store"],
            crate::storage::write_latch::store_id(Path::new(b))
        );
    }

    /// `/health` is on the unauthenticated probe router (`PROBE_PATHS`), and
    /// every per-user store directory is `base.join(user_id)`
    /// (`path_guard.rs:3`). The absence is asserted over the real serialized
    /// body rather than by checking that a redaction step ran.
    #[test]
    fn the_public_body_discloses_no_store_path_and_no_tenant_id() {
        const BASE: &str = "/var/lib/veld/users";
        const TENANT: &str = "tenant-7f3a9c2b";
        let store = format!("{BASE}/{TENANT}/storage");

        let latch = WriteLatch::new();
        latch.note_write_error(
            Path::new(&store),
            &anyhow::anyhow!(
                "IO error: No space left on device: While open a file for appending: {store}/000585.log"
            )
            .context("Failed to put memory 4c1f0b9e-77a2-4d35-9f10-8e2b6d4a1c33 in RocksDB"),
        );

        let (_code, body) = response_json(&latch);
        let latch_field = serde_json::to_string(&body["write_latch"]).expect("serializes");
        let whole_body = serde_json::to_string(&body).expect("serializes");

        // Floor first: without this the absences below pass over an empty array.
        assert_eq!(body["status"], "degraded");
        assert!(latch_field.contains(&crate::storage::write_latch::store_id(Path::new(&store))));
        assert!(latch_field.contains("\"failed_writes\":1"));

        assert!(
            !whole_body.contains(TENANT),
            "the tenant id reached an unauthenticated body: {whole_body}"
        );
        assert!(
            !whole_body.contains(BASE),
            "the host filesystem layout reached an unauthenticated body: {whole_body}"
        );
        assert!(
            !whole_body.contains("000585.log"),
            "the failing file reached an unauthenticated body: {whole_body}"
        );
        assert!(
            !whole_body.contains("4c1f0b9e"),
            "the failing memory's id reached an unauthenticated body: {whole_body}"
        );
        assert!(
            !latch_field.contains('/'),
            "a path separator survived in the published latch: {latch_field}"
        );
    }

    #[test]
    fn ready_stays_200_through_a_soft_latch() {
        let latch = WriteLatch::new();
        latch_at(&latch, "/var/lib/veld/users/tenant-a/storage");

        let (code, status, hard_stores) = ready_decision(true, &latch);
        assert_eq!(code, StatusCode::OK);
        assert_eq!(status, "ready");
        assert_eq!(hard_stores, 0);
    }

    #[test]
    fn ready_returns_503_when_any_store_is_hard_latched() {
        let latch = WriteLatch::new();
        let a = "/var/lib/veld/users/tenant-a/storage";
        let b = "/var/lib/veld/users/tenant-b/storage";
        latch_at(&latch, a);
        latch_at(&latch, b);
        latch.mark_hard(Path::new(b));

        let (code, status, hard_stores) = ready_decision(true, &latch);
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(status, "not_ready");
        assert_eq!(
            hard_stores, 1,
            "one of the two is hard, and that is the count"
        );
    }

    #[test]
    fn ready_is_unaffected_when_nothing_is_latched() {
        let latch = WriteLatch::new();
        assert_eq!(ready_decision(true, &latch).0, StatusCode::OK);
        assert_eq!(
            ready_decision(false, &latch).0,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(ready_decision(false, &latch).2, 0);
    }

    /// Every kind of store driven through its real write paths into a NoSpace
    /// refusal: the database the write targeted latches and `/health` names it.
    ///
    /// The latch these sites record into is the process-global one, so another
    /// test's store may be in the body too; each assertion looks for its own.
    #[cfg(feature = "rocksdb")]
    mod write_sites {
        use super::*;
        use crate::graph_memory::EntityNode;
        use crate::memory::storage::wire_fixtures::memory_with_session;
        use crate::memory::storage::{MemoryStorage, Modality};
        use crate::storage::legacy_rocksdb::{
            RocksDbAuditStore, RocksDbColumnFamilyStore, RocksDbColumnStore,
            RocksDbDefaultKeyValueStore, RocksDbGraphStore,
        };
        use crate::storage::write_latch::{chain_is_enospc, global, injected, store_id};
        use crate::storage::{AuditLogEntry, AuditStore, ColumnStore, GraphStore, KeyValueStore};
        use std::sync::Arc;

        fn assert_reported(store: &Path, site: &str) {
            let latch = global();
            let snapshot = latch
                .snapshot_at(store)
                .unwrap_or_else(|| panic!("{site}: the refusal did not latch its store"));

            let (_code, body) = response_json(latch);
            assert_eq!(body["status"], "degraded", "{site}");
            let entry = body["write_latch"]
                .as_array()
                .expect("write_latch is an array")
                .iter()
                .find(|entry| entry["store"] == store_id(store))
                .unwrap_or_else(|| panic!("{site}: /health does not name the store: {body}"));
            assert_eq!(entry["condition"], "no_space_left_on_device", "{site}");
            assert!(entry["failed_writes"].as_u64() >= Some(1), "{site}");

            // Hard only when the disk had room for the flush+retry, which then
            // met the same refusal; a full disk leaves it soft and ready.
            if snapshot.hard {
                let (code, _, hard_stores) = ready_decision(true, latch);
                assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{site}");
                assert!(hard_stores >= 1, "{site}");
            }
        }

        /// Refuse `write` for want of space and check the latch and the report;
        /// then let the same write through and check that it clears the store.
        fn drive(store: &Path, site: &str, write: impl Fn() -> anyhow::Result<()>) {
            let _latching = crate::storage::write_latch::test_serial::latching();
            injected::arm(store);
            let refused = write();
            injected::disarm(store);

            let err = refused
                .err()
                .unwrap_or_else(|| panic!("{site}: the refusal never reached the caller"));
            assert!(
                chain_is_enospc(&err),
                "{site}: the caller lost the NoSpace cause, so it answers 500, not 503: {err:#}"
            );
            assert_reported(store, site);

            write().unwrap_or_else(|e| panic!("{site}: the write after the refusal failed: {e:#}"));
            assert!(
                !global().is_latched_at(store),
                "{site}: a write that landed left the latch standing"
            );
        }

        #[test]
        fn index_delete_and_multimodal_writes_latch_the_memory_database() {
            let dir = tempfile::tempdir().expect("tempdir");
            let storage = MemoryStorage::new(dir.path(), None).expect("open storage");
            let db = storage.db();
            let store = db.path();
            let memory = memory_with_session("a memory the disk refuses");
            storage.store(&memory).expect("seed the memory");
            let facts = RocksDbDefaultKeyValueStore::new(Arc::clone(&db));
            let holder = memory.id.0.to_string();

            drive(store, "multimodal store", || {
                storage.store_with_multimodal_vectors(&memory, Modality::Text, vec![7])
            });
            drive(store, "modality vectors", || {
                storage.update_modality_vectors(&memory.id, Modality::Image, vec![8])
            });
            drive(store, "index rebuild", || {
                storage.rebuild_index().map(|_| ())
            });
            drive(store, "retrieval counter", || {
                storage.increment_retrieval_count().map(|_| ())
            });
            drive(store, "interference records", || {
                storage.save_interference_records(&holder, &[])
            });
            drive(store, "default-keyspace view", || {
                facts.put_bytes(b"facts:latch", b"1")
            });
            drive(store, "delete", || storage.delete_with_vectors(&memory.id));
        }

        /// The double key: `store` once latched the tenant directory while the
        /// batch writer over the same database cleared `<tenant>/storage`, so a
        /// latch raised by one stood after the other had written.
        #[test]
        fn a_write_through_any_adapter_clears_the_latch_on_its_database() {
            let dir = tempfile::tempdir().expect("tempdir");
            let storage = MemoryStorage::new(dir.path(), None).expect("open storage");
            let db = storage.db();
            let memory = memory_with_session("refused by the record write");

            let _latching = crate::storage::write_latch::test_serial::latching();
            injected::arm(db.path());
            let refused = storage.store(&memory);
            injected::disarm(db.path());
            assert!(chain_is_enospc(
                &refused.expect_err("the armed refusal reaches the caller")
            ));
            assert_reported(db.path(), "store");

            let mut batch = crate::storage::WriteBatch::new();
            batch.put_cf("kv", b"dials".to_vec(), b"1".to_vec());
            storage.write_batch(&batch).expect("the batch lands");
            assert!(
                !global().is_latched_at(db.path()),
                "the batch writer cleared a different key than the record write latched"
            );
        }

        #[test]
        fn graph_writes_latch_the_graph_database() {
            let dir = tempfile::tempdir().expect("tempdir");
            let graph = RocksDbGraphStore::open(dir.path(), None).expect("open graph");
            let store = graph
                .inner()
                .rocksdb_for_backup()
                .expect("a rocksdb graph")
                .path()
                .to_path_buf();
            let now = chrono::Utc::now();
            let entity = EntityNode {
                uuid: uuid::Uuid::new_v4(),
                name: "harbour".to_string(),
                labels: Vec::new(),
                created_at: now,
                last_seen_at: now,
                mention_count: 1,
                summary: String::new(),
                attributes: Default::default(),
                name_embedding: None,
                salience: 0.4,
                is_proper_noun: true,
                pii_classification: Default::default(),
            };

            drive(&store, "entity put", || graph.put_entity(&entity));
            drive(&store, "entity delete", || {
                graph.inner().delete_entity(&entity.uuid).map(|_| ())
            });
            drive(&store, "graph flush", || graph.flush());
        }

        /// One database behind todos, reminders, files, feedback, context
        /// blocks and audit, as `bootstrap_shared_stores` opens it.
        #[test]
        fn shared_store_writes_latch_the_shared_database() {
            let dir = tempfile::tempdir().expect("tempdir");
            let mut opts = rocksdb::Options::default();
            opts.create_if_missing(true);
            opts.create_missing_column_families(true);
            let db = Arc::new(
                rocksdb::DB::open_cf(&opts, dir.path(), ["default", "audit", "todos", "feedback"])
                    .expect("open the shared database"),
            );
            let store = db.path().to_path_buf();
            let columns = RocksDbColumnStore::new(Arc::clone(&db));
            let feedback = RocksDbColumnFamilyStore::new(Arc::clone(&db), "feedback");
            let audit = RocksDbAuditStore::new(Arc::clone(&db), "audit");
            let event = AuditLogEntry {
                timestamp: chrono::Utc::now(),
                event_type: "remember".to_string(),
                memory_id: "m-1".to_string(),
                details: String::new(),
            };

            drive(&store, "todo put", || columns.put_cf("todos", b"t-1", b"1"));
            drive(&store, "todo delete", || columns.delete_cf("todos", b"t-1"));
            drive(&store, "feedback put", || feedback.put_bytes(b"f-1", b"1"));
            drive(&store, "audit append", || {
                audit.append_event("tenant", &event)
            });
            drive(&store, "audit rotation", || {
                audit
                    .rotate_events("tenant", 0, chrono::Utc::now())
                    .map(|_| ())
            });
            drive(&store, "shared flush", || columns.flush_cf("todos"));
        }
    }

    /// Every kind of redb store driven through its real write path into a NoSpace
    /// failure at its file. redb poisons the handle, so the file latches hard at
    /// once, `/health` names it, readiness fails, and the next write on the handle
    /// is refused with the latch (503) rather than redb's `PreviousIo` (500).
    ///
    /// Each test ends by dropping the store and opening the file again, which
    /// clears the latch: it is process-global, and a hard entry left standing
    /// would fail the readiness assertions of every test after it.
    #[cfg(feature = "storage-redb")]
    mod redb_write_sites {
        use super::*;
        use crate::errors::AppError;
        use crate::graph_memory::EntityNode;
        use crate::memory::types::Experience;
        use crate::memory::{Memory, MemoryId};
        use crate::storage::redb::{
            open_shared_database, RedbAuditStore, RedbBatchWriter, RedbColumnStore, RedbGraphStore,
            RedbKeyValueStore, RedbPrimaryMemoryStore,
        };
        use crate::storage::redb_latch::injected;
        use crate::storage::write_latch::{chain_is_enospc, global, store_id, test_serial};
        use crate::storage::{
            AuditLogEntry, AuditStore, BatchWriter, ColumnStore, GraphStore, KeyValueStore,
            PrimaryMemoryStore,
        };
        use std::sync::Arc;

        /// A write on a poisoned handle answers what a latched RocksDB write does.
        fn assert_refused_with_the_latch(site: &str, refused: anyhow::Result<()>) {
            let err = refused
                .err()
                .unwrap_or_else(|| panic!("{site}: a poisoned handle took a write"));
            assert!(
                chain_is_enospc(&err),
                "{site}: refused with redb's own error, which answers 500: {err:#}"
            );
            let response = AppError::from(err);
            assert_eq!(
                response.status_code(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{site}"
            );
            assert_eq!(response.code(), "STORAGE_WRITE_LATCHED", "{site}");
        }

        /// Fail `write` at `file` for want of space and check every reader of the
        /// latch, then repeat it on the poisoned handle.
        fn drive(file: &Path, site: &str, write: impl Fn() -> anyhow::Result<()>) {
            injected::arm(file);
            let failed = write();
            injected::disarm(file);
            let err = failed
                .err()
                .unwrap_or_else(|| panic!("{site}: the refusal never reached the caller"));
            assert!(chain_is_enospc(&err), "{site}: {err:#}");

            let latch = global();
            let snapshot = latch
                .snapshot_at(file)
                .unwrap_or_else(|| panic!("{site}: the failed write did not latch its file"));
            assert!(
                snapshot.hard,
                "{site}: a poisoned redb handle is hard at once"
            );

            let (_code, body) = response_json(latch);
            assert_eq!(body["status"], "degraded", "{site}");
            let entry = body["write_latch"]
                .as_array()
                .expect("write_latch is an array")
                .iter()
                .find(|entry| entry["store"] == store_id(file))
                .unwrap_or_else(|| panic!("{site}: /health does not name the file: {body}"));
            assert_eq!(entry["condition"], "no_space_left_on_device", "{site}");
            assert_eq!(entry["hard"], true, "{site}");

            let (code, status, hard_stores) = ready_decision(true, latch);
            assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{site}");
            assert_eq!(status, "not_ready", "{site}");
            assert!(hard_stores >= 1, "{site}");

            assert_refused_with_the_latch(site, write());
        }

        fn memory(content: &str) -> Memory {
            let experience = Experience {
                content: content.to_string(),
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
        fn a_memory_write_latches_the_memory_store_file() {
            let _latching = test_serial::latching();
            let dir = tempfile::tempdir().expect("tempdir");
            let file = dir.path().join("storage.redb");
            let store = RedbPrimaryMemoryStore::open(dir.path()).expect("open");
            store.store(&memory("seed")).expect("seed write");
            let refused = memory("a memory the disk refuses");

            drive(&file, "memory store", || store.store(&refused));
            assert_refused_with_the_latch("memory delete", store.delete(&refused.id));
            assert_refused_with_the_latch("memory flush", store.flush());

            drop(store);
            RedbPrimaryMemoryStore::open(dir.path()).expect("reopen");
            assert!(
                !global().is_latched_at(&file),
                "the reopen did not clear it"
            );
        }

        #[test]
        fn a_graph_write_latches_the_graph_file() {
            let _latching = test_serial::latching();
            let dir = tempfile::tempdir().expect("tempdir");
            let file = dir.path().join("graph.redb");
            let graph = RedbGraphStore::open(dir.path()).expect("open");
            let now = chrono::Utc::now();
            let entity = EntityNode {
                uuid: uuid::Uuid::new_v4(),
                name: "harbour".to_string(),
                labels: Vec::new(),
                created_at: now,
                last_seen_at: now,
                mention_count: 1,
                summary: String::new(),
                attributes: Default::default(),
                name_embedding: None,
                salience: 0.4,
                is_proper_noun: true,
                pii_classification: Default::default(),
            };

            drive(&file, "entity put", || graph.put_entity(&entity));

            drop(graph);
            RedbGraphStore::open(dir.path()).expect("reopen");
            assert!(!global().is_latched_at(&file));
        }

        #[test]
        fn key_value_and_audit_writes_latch_their_files() {
            let _latching = test_serial::latching();
            let dir = tempfile::tempdir().expect("tempdir");
            let kv_file = dir.path().join("feedback.redb");
            let audit_file = dir.path().join("audit.redb");
            let kv = RedbKeyValueStore::open(dir.path(), "feedback").expect("open kv");
            let audit = RedbAuditStore::open(dir.path()).expect("open audit");
            let event = AuditLogEntry {
                timestamp: chrono::Utc::now(),
                event_type: "remember".to_string(),
                memory_id: "m-1".to_string(),
                details: String::new(),
            };

            drive(&kv_file, "kv put", || kv.put_bytes(b"f-1", b"1"));
            assert!(
                audit.append_event("tenant", &event).is_ok(),
                "a full disk under one file says nothing about another"
            );
            drive(&audit_file, "audit append", || {
                audit.append_event("tenant", &event)
            });

            drop(kv);
            drop(audit);
            RedbKeyValueStore::open(dir.path(), "feedback").expect("reopen kv");
            RedbAuditStore::open(dir.path()).expect("reopen audit");
            assert!(!global().is_latched_at(&kv_file));
            assert!(!global().is_latched_at(&audit_file));
        }

        /// One database behind todos, reminders, files, feedback, context blocks
        /// and audit, and every adapter over it is refused once it is poisoned.
        #[test]
        fn shared_store_writes_latch_the_shared_file() {
            let _latching = test_serial::latching();
            let dir = tempfile::tempdir().expect("tempdir");
            let file = dir.path().join("shared.redb");
            let database = open_shared_database(dir.path()).expect("open");
            let columns = RedbColumnStore::new(Arc::clone(&database));
            let writer = RedbBatchWriter::new(Arc::clone(&database));
            columns.put_cf("todos", b"t-0", b"1").expect("seed write");

            drive(&file, "todo put", || columns.put_cf("todos", b"t-1", b"1"));
            let mut batch = crate::storage::WriteBatch::new();
            batch.put_cf("todos", b"t-2".to_vec(), b"1".to_vec());
            assert_refused_with_the_latch("batch", writer.write_batch(&batch));
            assert_refused_with_the_latch("todo delete", columns.delete_cf("todos", b"t-0"));
            assert_refused_with_the_latch("shared flush", columns.flush_cf("todos"));

            drop(columns);
            drop(writer);
            drop(database);
            let reopened = open_shared_database(dir.path()).expect("reopen");
            assert!(!global().is_latched_at(&file));
            RedbColumnStore::new(reopened)
                .put_cf("todos", b"t-1", b"1")
                .expect("the reopened handle writes");
        }
    }
}

#[cfg(test)]
mod probes_while_a_tenant_opens {
    //! Each first request for a tenant still opening used to park a tokio worker on the
    //! tenant's init lock. On 2026-10-19 the live server took 11.7 s to open its largest
    //! tenant, and six websocket handshakes that had waited for a worker all logged within
    //! 0.4 ms of the open finishing; the redb replica's open of the same tenant took 10 min.
    use super::*;
    use crate::handlers::router::build_probe_routes;
    use crate::handlers::test_helpers::{get, get_unauthenticated, post_json, send, TestHarness};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    const WORKERS: usize = 2;
    const TENANT: &str = "tenant-mid-open";

    /// Sends `uri` from a spawned task, which needs a free worker as a real connection's
    /// does, and waits on this thread, which is not a worker.
    fn probe(app: &axum::Router, uri: &str) -> Option<(StatusCode, serde_json::Value)> {
        let (tx, rx) = mpsc::channel();
        let app = app.clone();
        let request = get_unauthenticated(uri);
        tokio::spawn(async move {
            let _ = tx.send(send(app, request).await);
        });
        rx.recv_timeout(Duration::from_secs(5)).ok()
    }

    fn wait_for_open_waiters(manager: &MultiUserMemoryManager, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while manager.tenant_open_waiters() < count {
            assert!(
                Instant::now() < deadline,
                "only {} of {count} requests reached the tenant open",
                manager.tenant_open_waiters()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn probes_answer_while_first_requests_wait_on_a_tenant_open() {
        let _quiet = crate::storage::write_latch::test_serial::quiet().await;
        let harness = TestHarness::new();
        let app = harness.router().merge(build_probe_routes(harness.state()));

        // An open holds the tenant's init lock until it is done. Hold it the same way.
        let init_lock = harness.manager.user_memory_init_lock(TENANT);
        let (held_tx, held_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let opener = std::thread::spawn(move || {
            let _open = init_lock.lock();
            held_tx.send(()).expect("test waits for the hold");
            let _ = release_rx.recv();
        });
        held_rx.recv().expect("init lock held");

        // Twice as many first requests as the runtime has workers, one per hot path.
        let requests = vec![
            post_json(
                "/api/remember",
                &serde_json::json!({"user_id": TENANT, "content": "written while the tenant opened"}),
            ),
            post_json(
                "/api/recall",
                &serde_json::json!({"user_id": TENANT, "query": "tenant opened"}),
            ),
            post_json(
                "/api/upsert",
                &serde_json::json!({"user_id": TENANT, "external_id": "probe:1", "content": "upserted while the tenant opened"}),
            ),
            get(&format!("/api/list/{TENANT}")),
        ];
        assert_eq!(requests.len(), WORKERS * 2);
        let waiters: Vec<_> = requests
            .into_iter()
            .map(|request| tokio::spawn(send(app.clone(), request)))
            .collect();
        wait_for_open_waiters(&harness.manager, WORKERS * 2);

        let health = probe(&app, "/health");
        let ready = probe(&app, "/health/ready");

        release_tx.send(()).expect("opener waits for release");
        opener.join().expect("opener thread");
        for waiter in waiters {
            let (status, body) = waiter.await.expect("request task");
            assert!(status.is_success(), "{status}: {body}");
        }
        let ready_after = probe(&app, "/health/ready");

        let (status, _) =
            health.expect("/health did not answer while requests waited on a tenant open");
        assert_eq!(status, StatusCode::OK);

        let (status, body) =
            ready.expect("/health/ready did not answer while requests waited on a tenant open");
        assert_eq!(
            status,
            StatusCode::OK,
            "an open delays its tenant, not the process: {body}"
        );
        assert_eq!(body["tenant_open_waiters"], WORKERS * 2);

        let (status, body) = ready_after.expect("/health/ready answers after the open");
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["tenant_open_waiters"], 0);
        assert!(body.get("reason").is_none(), "{body}");
    }

    #[tokio::test]
    async fn the_async_accessor_hands_back_the_one_cached_tenant() {
        let harness = TestHarness::new();
        let opened = harness
            .manager
            .get_user_memory_async("tenant-a")
            .await
            .expect("first open");
        let cached = harness
            .manager
            .get_user_memory_async("tenant-a")
            .await
            .expect("cached");
        let sync = harness.manager.get_user_memory("tenant-a").expect("sync");
        assert!(std::sync::Arc::ptr_eq(&opened, &cached));
        assert!(std::sync::Arc::ptr_eq(&opened, &sync));
        assert_eq!(harness.manager.tenant_open_waiters(), 0);
    }

    #[tokio::test]
    async fn a_failed_open_is_not_left_counted_as_opening() {
        let harness = TestHarness::new();
        assert!(harness
            .manager
            .get_user_memory_async("../escape")
            .await
            .is_err());
        assert_eq!(harness.manager.tenant_open_waiters(), 0);
    }

    #[test]
    fn a_cached_graph_comes_back_without_a_blocking_task() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        let harness = TestHarness::new();
        let opened = harness.manager.get_user_graph("tenant-g").expect("open");

        // One poll, outside any runtime: a lookup that went to the blocking pool would panic
        // in spawn_blocking, and one that waited would not be ready.
        let mut lookup = std::pin::pin!(harness.manager.get_user_graph_async("tenant-g"));
        let Poll::Ready(cached) = lookup
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("a cached graph did not come back on the first poll");
        };
        assert!(std::sync::Arc::ptr_eq(&opened, &cached.expect("cached")));
    }

    /// The test runtime has one thread. An open made on it would stall the timeout below
    /// until the init lock is let go, so the lock is let go after 5 s at most.
    #[tokio::test(flavor = "current_thread")]
    async fn an_uncached_graph_opens_off_the_runtime_thread_and_is_cached() {
        const GRAPH_TENANT: &str = "tenant-graph-mid-open";
        let harness = TestHarness::new();
        assert!(harness.manager.graph_memories.get(GRAPH_TENANT).is_none());

        let init_lock = harness.manager.user_graph_init_lock(GRAPH_TENANT);
        let (held_tx, held_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let opener = std::thread::spawn(move || {
            let _open = init_lock.lock();
            held_tx.send(()).expect("test waits for the hold");
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        });
        held_rx.recv().expect("init lock held");

        let manager = harness.manager.clone();
        let mut lookup =
            tokio::spawn(async move { manager.get_user_graph_async(GRAPH_TENANT).await });
        let waited = tokio::time::timeout(Duration::from_millis(200), &mut lookup).await;
        assert!(
            waited.is_err(),
            "the lookup finished while the graph's init lock was held, so it held the runtime \
             thread until the lock was let go"
        );

        release_tx.send(()).expect("opener waits for release");
        opener.join().expect("opener thread");
        let opened = lookup.await.expect("lookup task").expect("open");
        let cached = harness
            .manager
            .graph_memories
            .get(GRAPH_TENANT)
            .expect("the open cached the graph");
        assert!(std::sync::Arc::ptr_eq(&opened, &cached));
    }

    #[tokio::test]
    async fn per_user_readiness_and_metrics_leave_an_evicted_tenant_closed() {
        const EVICTED: &str = "tenant-evicted";
        let harness = TestHarness::new();
        harness
            .manager
            .get_user_memory_async(EVICTED)
            .await
            .expect("open");
        harness.manager.evict_user(EVICTED);

        let (status, body) = send(
            harness.router(),
            get(&format!("/api/health/ready?user_id={EVICTED}")),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["cached"], false, "{body}");
        assert_eq!(body["exists_on_disk"], true, "{body}");
        metrics_endpoint(State(harness.state()))
            .await
            .expect("metrics");

        assert!(
            harness.manager.user_memories.get(EVICTED).is_none(),
            "a cache-only probe reopened the tenant"
        );
        assert!(
            harness.manager.graph_memories.get(EVICTED).is_none(),
            "a cache-only probe reopened the tenant's graph"
        );
    }

    #[tokio::test]
    async fn per_user_readiness_reads_the_graph_its_tenant_holds() {
        const TENANT_G: &str = "tenant-graph-expired";
        let harness = TestHarness::new();
        harness
            .manager
            .get_user_memory_async(TENANT_G)
            .await
            .expect("open");
        harness.manager.graph_memories.invalidate(TENANT_G);
        harness.manager.graph_memories.run_pending_tasks();

        let (status, body) = send(
            harness.router(),
            get(&format!("/api/health/ready?user_id={TENANT_G}")),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["cached"], true, "{body}");
        assert!(body["graph_stats"].is_object(), "{body}");
        assert!(
            harness.manager.graph_memories.get(TENANT_G).is_none(),
            "the probe went through the graph accessor"
        );
    }

    #[test]
    fn a_cached_slow_store_comes_back_without_a_blocking_task() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        let harness = TestHarness::new();
        let opened = harness
            .manager
            .get_user_slow_store("tenant-s")
            .expect("open");

        // One poll, outside any runtime, as for the graph above.
        let mut lookup = std::pin::pin!(harness.manager.get_user_slow_store_async("tenant-s"));
        let Poll::Ready(cached) = lookup
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("a cached slow store did not come back on the first poll");
        };
        assert!(std::sync::Arc::ptr_eq(&opened, &cached.expect("cached")));
    }

    /// Holds `tenant`'s slow-store file exclusively from another connection until the returned
    /// sender fires or 5 s pass. An open waits out SQLite's busy timeout meanwhile.
    fn hold_slow_store_file(
        harness: &TestHarness,
        tenant: &str,
    ) -> (mpsc::Sender<()>, std::thread::JoinHandle<()>) {
        let db_path = harness
            .manager
            .user_dir(tenant)
            .expect("tenant dir")
            .join("slow_store.db");
        std::fs::create_dir_all(db_path.parent().expect("tenant dir")).expect("tenant dir");

        let (held_tx, held_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let conn = rusqlite::Connection::open(&db_path).expect("holder connection");
            conn.execute_batch("BEGIN EXCLUSIVE")
                .expect("exclusive hold");
            held_tx.send(()).expect("test waits for the hold");
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
            conn.execute_batch("COMMIT").expect("end the hold");
        });
        held_rx.recv().expect("file held");
        (release_tx, holder)
    }

    /// Made on the one runtime thread, the open would stall the timeout below until the hold on
    /// the store's file ends, after 5 s at most.
    #[tokio::test(flavor = "current_thread")]
    async fn an_uncached_slow_store_opens_off_the_runtime_thread_and_is_cached() {
        const SLOW_TENANT: &str = "tenant-slow-store-mid-open";
        let harness = TestHarness::new();
        let (release_tx, holder) = hold_slow_store_file(&harness, SLOW_TENANT);

        let manager = harness.manager.clone();
        let mut lookup =
            tokio::spawn(async move { manager.get_user_slow_store_async(SLOW_TENANT).await });
        let waited = tokio::time::timeout(Duration::from_millis(200), &mut lookup).await;
        assert!(
            waited.is_err(),
            "the lookup finished while the store's file was held, so it held the runtime thread \
             until the hold ended"
        );

        release_tx.send(()).expect("holder waits for release");
        holder.join().expect("holder thread");
        let opened = lookup.await.expect("lookup task").expect("open");
        let cached = std::sync::Arc::clone(
            &harness
                .manager
                .slow_stores
                .get(SLOW_TENANT)
                .expect("the open cached the store"),
        );
        assert!(std::sync::Arc::ptr_eq(&opened, &cached));
    }

    /// The file is held so the first open cannot finish before the second caller has missed the
    /// cache. Unserialised, both opened SQLite, each caller kept the store it opened, and the
    /// cache kept whichever was inserted last.
    #[test]
    fn concurrent_first_opens_of_a_slow_store_make_one_store() {
        const RACED_TENANT: &str = "tenant-slow-store-raced";
        let harness = TestHarness::new();
        let (release_tx, holder) = hold_slow_store_file(&harness, RACED_TENANT);

        let openers: Vec<_> = (0..2)
            .map(|_| {
                let manager = harness.manager.clone();
                std::thread::spawn(move || manager.get_user_slow_store(RACED_TENANT))
            })
            .collect();
        let deadline = Instant::now() + Duration::from_secs(5);
        while harness.manager.slow_store_opens() == 0 {
            assert!(Instant::now() < deadline, "neither caller reached the open");
            std::thread::sleep(Duration::from_millis(10));
        }
        // One caller is opening against the held file; this is the other's time to miss too.
        std::thread::sleep(Duration::from_millis(200));

        release_tx.send(()).expect("holder waits for release");
        holder.join().expect("holder thread");
        let stores: Vec<_> = openers
            .into_iter()
            .map(|opener| opener.join().expect("opener thread").expect("open"))
            .collect();
        let cached = std::sync::Arc::clone(
            &harness
                .manager
                .slow_stores
                .get(RACED_TENANT)
                .expect("the open cached the store"),
        );
        assert!(
            std::sync::Arc::ptr_eq(&stores[0], &stores[1]),
            "the two callers were handed different stores"
        );
        assert!(
            std::sync::Arc::ptr_eq(&stores[0], &cached),
            "the cache holds a store neither caller was handed"
        );
        assert_eq!(
            harness.manager.slow_store_opens(),
            1,
            "SQLite was opened twice"
        );
    }
}
