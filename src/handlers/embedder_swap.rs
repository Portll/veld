//! Moving the server's primary embedder at runtime.
//!
//! Each tenant, in turn and while its old primary serves: every memory gains a vector in the
//! target's space ([`MemorySystem::prepare_primary_swap`]), a primary index is built from those
//! beside the serving one, and the two are exchanged in one step. A re-embed migration then
//! promotes the kept vectors and embeds whatever changed meanwhile. When every tenant has moved,
//! the target becomes the process's primary for tenants opened later, across restarts.
//!
//! `POST /api/admin/embedder/swap {"id": …}` starts or resumes a swap, `GET` reports it and
//! `POST /api/admin/embedder/swap/cancel` pauses it. A paused or failed swap keeps its record:
//! the tenants it moved stay moved, and the next start or boot carries on from them. The swap
//! also pauses itself when the disk under the store falls below
//! `VELD_EMBEDDER_SWAP_MIN_FREE_BYTES` (default 4 GiB).
//!
//! A target that stops answering (a sidecar restarting, say) is waited for, up to
//! `VELD_EMBEDDER_SWAP_TARGET_WAIT_SECS` (default 15 min), and the tenant it interrupted is
//! retried; only a failure while the target answers counts against the tenant.
//!
//! [`MemorySystem::prepare_primary_swap`]: crate::memory::MemorySystem::prepare_primary_swap

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Json, Response},
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::state::MultiUserMemoryManager;
use crate::embeddings::space::SpaceId;
use crate::embeddings::{shared, Embedder, PrimaryEmbedderInfo};
use crate::memory::{StagedStep, SWAP_CANCELLED};

pub type AppState = Arc<MultiUserMemoryManager>;

/// Passes over the tenant list before a swap with failures is left for an operator.
const PASSES: usize = 3;
const PROMOTE_BATCH: usize = 128;
const PROMOTE_BUDGET: Duration = Duration::from_secs(30);
/// How long the promotion waits on an embedder that stopped answering before the tenant fails.
const PROMOTE_STALL_LIMIT: u32 = 30;
const PROMOTE_STALL_PAUSE: Duration = Duration::from_secs(10);
/// A swap writes a second vector for every memory, then an index and a compaction's worth more.
/// Running the disk out latches every tenant's writes until a restart, so the swap pauses first.
const DEFAULT_MIN_FREE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const DISK_CHECK_INTERVAL: Duration = Duration::from_secs(5);
/// How long the swap waits on a target that stopped answering before it ends `failed`. A local
/// model server takes minutes to load after a restart, and without the wait one outage fails
/// every remaining tenant on every pass inside those minutes.
const DEFAULT_TARGET_WAIT: Duration = Duration::from_secs(15 * 60);
const TARGET_RETRY: Duration = Duration::from_secs(15);
/// Outages one tenant may ride out before a failure with the target down counts as its own.
const TENANT_OUTAGE_RETRIES: u32 = 3;
const LIVENESS_TEXT: &str = "veld embedder swap liveness";

pub fn min_free_bytes() -> u64 {
    std::env::var("VELD_EMBEDDER_SWAP_MIN_FREE_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIN_FREE_BYTES)
}

pub fn target_wait() -> Duration {
    std::env::var("VELD_EMBEDDER_SWAP_TARGET_WAIT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_TARGET_WAIT, Duration::from_secs)
}

/// Why the swap must pause at `free` bytes left, if it must. Unmeasurable space lets it go on:
/// the write latch still stands behind it.
fn disk_shortfall(free: Option<u64>, floor: u64) -> Option<String> {
    const MIB: u64 = 1024 * 1024;
    let free = free?;
    (free < floor).then(|| {
        format!(
            "paused with {} MiB free, under the {} MiB floor (VELD_EMBEDDER_SWAP_MIN_FREE_BYTES); \
             free space and start the swap again to resume",
            free / MIB,
            floor / MIB
        )
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SwapState {
    #[default]
    Idle,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SwapPhase {
    Probe,
    Prepare,
    Walk,
    Chunks,
    Graph,
    CutOver,
    Promote,
}

impl From<StagedStep> for SwapPhase {
    fn from(step: StagedStep) -> Self {
        match step {
            StagedStep::Walk => Self::Walk,
            StagedStep::Chunks => Self::Chunks,
            StagedStep::Graph => Self::Graph,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TenantFailure {
    pub tenant: String,
    pub error: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SwapStatus {
    pub state: SwapState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<DateTime<Utc>>,
    pub pass: usize,
    pub tenants_total: usize,
    pub tenants_done: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<SwapPhase>,
    pub done: usize,
    pub total: usize,
    pub memories_kept: usize,
    pub memories_promoted: usize,
    pub failed: Vec<TenantFailure>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum StartRefused {
    Running,
    NotLeader,
    UnknownEmbedder(String),
    Unavailable(String),
}

/// The swap in force, if any, and its progress.
#[derive(Default)]
pub struct EmbedderSwap {
    status: parking_lot::RwLock<SwapStatus>,
    cancel: AtomicBool,
    running: AtomicBool,
    moving: parking_lot::Mutex<Option<String>>,
    disk_checked: parking_lot::Mutex<Option<Instant>>,
}

impl EmbedderSwap {
    pub fn status(&self) -> SwapStatus {
        self.status.read().clone()
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Whether the swap holds `user_id` now. Its migration is the swap's to drive meanwhile: a
    /// second driver re-embeds the same batch.
    pub fn is_moving(&self, user_id: &str) -> bool {
        self.moving.lock().as_deref() == Some(user_id)
    }

    /// Pause the swap at its next check. Returns whether one was running.
    pub fn cancel(&self) -> bool {
        self.cancel.store(true, Ordering::Release);
        self.is_running()
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    /// Pause the swap if the disk under `base_path` is short of the floor. Measures at most once
    /// per [`DISK_CHECK_INTERVAL`], since progress callbacks come far more often.
    fn pause_if_low_on_disk(&self, base_path: &Path) {
        {
            let mut checked = self.disk_checked.lock();
            if checked.is_some_and(|at| at.elapsed() < DISK_CHECK_INTERVAL) {
                return;
            }
            *checked = Some(Instant::now());
        }
        let free = crate::storage::write_latch::available_bytes(base_path);
        let Some(reason) = disk_shortfall(free, min_free_bytes()) else {
            return;
        };
        if !self.cancel.swap(true, Ordering::AcqRel) {
            tracing::warn!("Embedder swap {reason}");
            self.update(|s| s.last_error = Some(reason));
        }
    }

    /// Retry `attempt` every [`TARGET_RETRY`] until it succeeds, the swap is cancelled or `wait`
    /// has passed; the last error otherwise. `last_error` shows the wait while it lasts.
    fn wait_for_target<T>(
        &self,
        wait: Duration,
        retry: Duration,
        mut attempt: impl FnMut() -> anyhow::Result<T>,
    ) -> Result<T, String> {
        let deadline = Instant::now() + wait;
        let mut waited = false;
        loop {
            let error = match attempt() {
                Ok(value) => {
                    if waited {
                        tracing::info!("Embedder swap: the target embedder answers again");
                        self.update(|s| s.last_error = None);
                    }
                    return Ok(value);
                }
                Err(e) => format!("{e:#}"),
            };
            if self.cancelled() || Instant::now() >= deadline {
                return Err(error);
            }
            if !waited {
                tracing::warn!(
                    "Embedder swap waiting up to {}s for the target embedder: {error}",
                    wait.as_secs()
                );
                waited = true;
            }
            self.update(|s| {
                s.last_error = Some(format!("waiting for the target embedder: {error}"))
            });
            let next = (Instant::now() + retry).min(deadline);
            while Instant::now() < next && !self.cancelled() {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    fn update(&self, f: impl FnOnce(&mut SwapStatus)) {
        f(&mut self.status.write());
    }
}

/// Start a swap to the embedder `id` names, or resume the one under way, on its own thread.
/// The target is probed on that thread too: a loaded endpoint can take minutes to answer, and
/// the request that asked for the swap must not wait on it. A target that does not answer within
/// [`target_wait`] ends the swap `failed` with the reason in `last_error`. Returns the id as asked.
pub fn start(manager: &AppState, id: &str) -> Result<String, StartRefused> {
    let swap = &manager.embedder_swap;
    if !manager.replication.client_writes_allowed() {
        return Err(StartRefused::NotLeader);
    }
    let spec = crate::embeddings::spec_for_id(id)
        .map_err(|e| StartRefused::UnknownEmbedder(format!("{e:#}")))?;
    if swap
        .running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(StartRefused::Running);
    }
    swap.cancel.store(false, Ordering::Release);
    *swap.disk_checked.lock() = None;
    let from = crate::embeddings::primary_embedder_info().map(|info| info.id);
    swap.update(|s| {
        *s = SwapStatus {
            state: SwapState::Running,
            target: Some(id.to_string()),
            from,
            started_at: Some(Utc::now()),
            phase: Some(SwapPhase::Probe),
            ..SwapStatus::default()
        }
    });
    let thread_manager = Arc::clone(manager);
    let spawned = std::thread::Builder::new()
        .name("embedder-swap".into())
        .spawn(move || {
            let outcome = probe_and_run(&thread_manager, &spec);
            let swap = &thread_manager.embedder_swap;
            *swap.moving.lock() = None;
            swap.update(|s| {
                s.tenant = None;
                s.phase = None;
                s.finished_at = Some(Utc::now());
                s.state = outcome;
            });
            swap.running.store(false, Ordering::Release);
            tracing::info!(state = ?outcome, "Embedder swap ended");
        });
    if let Err(e) = spawned {
        swap.running.store(false, Ordering::Release);
        swap.update(|s| {
            s.state = SwapState::Failed;
            s.last_error = Some(format!("cannot start the swap thread: {e}"));
        });
        return Err(StartRefused::Unavailable(format!(
            "cannot start the swap thread: {e}"
        )));
    }
    Ok(id.to_string())
}

fn probe_and_run(manager: &AppState, spec: &shared::EmbedderSpec) -> SwapState {
    let swap = &manager.embedder_swap;
    let probed = swap
        .wait_for_target(target_wait(), TARGET_RETRY, || shared::embedder_for(spec))
        .map_err(|e| format!("the target embedder is unavailable: {e}"))
        .and_then(|embedder| {
            crate::embeddings::begin_swap(&manager.base_path, embedder.id())
                .map(|()| embedder)
                .map_err(|e| format!("cannot record the swap: {e:#}"))
        });
    let embedder = match probed {
        Ok(embedder) => embedder,
        Err(_) if swap.cancelled() => return SwapState::Cancelled,
        Err(reason) => {
            tracing::error!("Embedder swap cannot start: {reason}");
            swap.update(|s| s.last_error = Some(reason));
            return SwapState::Failed;
        }
    };
    swap.update(|s| {
        s.target = Some(embedder.id().to_string());
        s.phase = None;
    });
    if swap.cancelled() {
        return SwapState::Cancelled;
    }
    run(manager, embedder, crate::embeddings::spec_kind(spec))
}

/// Carry on with a swap a restart interrupted. Its moved tenants already open with the target.
pub fn resume(manager: &AppState) {
    let Some(target) = crate::embeddings::swap_target() else {
        return;
    };
    match start(manager, &target) {
        Ok(_) => tracing::info!(%target, "Resuming the embedder swap"),
        Err(refused) => {
            tracing::error!(%target, "The embedder swap cannot resume: {refused:?}");
            manager.embedder_swap.update(|s| {
                s.state = SwapState::Failed;
                s.target = Some(target);
                s.last_error = Some(format!("{refused:?}"));
            });
        }
    }
}

fn run(manager: &AppState, embedder: Arc<dyn Embedder>, kind: &'static str) -> SwapState {
    let swap = &manager.embedder_swap;
    let target = embedder.id().to_string();
    tracing::info!(%target, "Embedder swap started");
    for pass in 1..=PASSES {
        let failed = match move_all(manager, &embedder, pass) {
            Ok(failed) => failed,
            Err(lost) => return target_lost(swap, lost),
        };
        if swap.cancelled() {
            return SwapState::Cancelled;
        }
        if failed == 0 {
            break;
        }
        if pass == PASSES {
            return SwapState::Failed;
        }
    }

    let adopted = crate::embeddings::adopt_runtime_primary(&manager.base_path, &target)
        .and_then(|()| crate::embeddings::end_swap(&manager.base_path));
    if let Err(e) = adopted {
        swap.update(|s| s.last_error = Some(format!("cannot record the new primary: {e:#}")));
        return SwapState::Failed;
    }
    crate::embeddings::replace_primary_embedder(PrimaryEmbedderInfo {
        id: target.clone(),
        model: embedder.model_id().to_string(),
        dimension: embedder.dimension(),
        kind,
        reason: "runtime swap".to_string(),
    });
    crate::similarity::scale::set_active_embedder(&target);

    // A tenant first opened during the passes opened with the old primary.
    match move_all(manager, &embedder, PASSES + 1) {
        Ok(0) => {}
        Ok(_) => return SwapState::Failed,
        Err(lost) => return target_lost(swap, lost),
    }
    if swap.cancelled() {
        return SwapState::Cancelled;
    }
    SwapState::Completed
}

fn target_lost(swap: &EmbedderSwap, error: String) -> SwapState {
    if swap.cancelled() {
        return SwapState::Cancelled;
    }
    let reason = format!(
        "the target embedder stopped answering for {}s ({error}); start the swap again to resume",
        target_wait().as_secs()
    );
    tracing::error!("Embedder swap {reason}");
    swap.update(|s| s.last_error = Some(reason));
    SwapState::Failed
}

/// Why moving one tenant stopped.
enum MoveFailure {
    /// The tenant's own failure, with the target answering.
    Tenant(anyhow::Error),
    /// The target stopped answering and did not come back within [`target_wait`].
    TargetLost(String),
}

/// Move `user`, riding out outages of the target: a failure while the target answers is the
/// tenant's, and one while it is down is retried once it answers again.
fn move_tenant_through_outages(
    manager: &AppState,
    user: &str,
    embedder: &Arc<dyn Embedder>,
) -> Result<(), MoveFailure> {
    let swap = &manager.embedder_swap;
    let mut outages = 0;
    loop {
        let error = match move_tenant(manager, user, embedder) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        };
        if swap.cancelled()
            || outages == TENANT_OUTAGE_RETRIES
            || embedder.encode(LIVENESS_TEXT).is_ok()
        {
            return Err(MoveFailure::Tenant(error));
        }
        outages += 1;
        tracing::warn!(user, "Embedder swap lost the target mid-tenant: {error:#}");
        swap.wait_for_target(target_wait(), TARGET_RETRY, || {
            embedder.encode(LIVENESS_TEXT).map(drop)
        })
        .map_err(MoveFailure::TargetLost)?;
    }
}

/// One pass over every tenant. Returns how many failed, or why the target was lost.
fn move_all(
    manager: &AppState,
    embedder: &Arc<dyn Embedder>,
    pass: usize,
) -> Result<usize, String> {
    let swap = &manager.embedder_swap;
    let users = manager.list_users();
    swap.update(|s| {
        s.pass = pass;
        s.tenants_total = users.len();
        s.tenants_done = 0;
        s.failed.clear();
    });
    let mut failed = 0;
    for user in users {
        swap.pause_if_low_on_disk(&manager.base_path);
        if swap.cancelled() {
            break;
        }
        *swap.moving.lock() = Some(user.clone());
        swap.update(|s| {
            s.tenant = Some(user.clone());
            s.phase = None;
            s.done = 0;
            s.total = 0;
        });
        let moved = move_tenant_through_outages(manager, &user, embedder);
        *swap.moving.lock() = None;
        match moved {
            Ok(()) => swap.update(|s| s.tenants_done += 1),
            Err(_) if swap.cancelled() => break,
            Err(MoveFailure::TargetLost(lost)) => return Err(lost),
            Err(MoveFailure::Tenant(e)) => {
                failed += 1;
                let error = format!("{e:#}");
                tracing::warn!(user = %user, "Embedder swap could not move this tenant: {error}");
                swap.update(|s| {
                    s.last_error = Some(error.clone());
                    s.failed.push(TenantFailure {
                        tenant: user.clone(),
                        error,
                    });
                });
            }
        }
    }
    Ok(failed)
}

fn move_tenant(manager: &AppState, user: &str, embedder: &Arc<dyn Embedder>) -> anyhow::Result<()> {
    let swap = &manager.embedder_swap;
    let memory = manager.get_user_memory(user)?;
    let target_space = SpaceId::of(embedder.as_ref());
    // Moka evicts on idle time, and a second open of a held RocksDB store fails.
    let between_batches = || {
        let _ = manager.user_memories.get(user);
        swap.pause_if_low_on_disk(&manager.base_path);
    };

    let moved = {
        let guard = memory.read();
        guard.get_embedder().primary_id() == embedder.id() && guard.index_space() == target_space
    };
    if !moved {
        let guard = memory.read();
        swap.update(|s| s.phase = Some(SwapPhase::Prepare));
        let prepared =
            guard.prepare_primary_swap(embedder.as_ref(), &swap.cancel, &mut |done, total| {
                between_batches();
                swap.update(|s| {
                    s.done = done;
                    s.total = total;
                });
            })?;
        swap.update(|s| s.memories_kept += prepared.kept);
        tracing::info!(
            user = %user,
            total = prepared.total,
            kept = prepared.kept,
            skipped = prepared.skipped,
            failed = prepared.failed,
            "Embedder swap prepared a tenant"
        );
        // A cut-over now would leave these out of the new index until the migration reached them.
        anyhow::ensure!(
            prepared.failed == 0,
            "{} of {} memories could not be encoded by {}; the tenant stays on its current primary",
            prepared.failed,
            prepared.total,
            embedder.id()
        );

        let staged = guard.build_staged_primary(
            embedder.as_ref(),
            &swap.cancel,
            &mut |step, done, total| {
                between_batches();
                swap.update(|s| {
                    s.phase = Some(step.into());
                    s.done = done;
                    s.total = total;
                });
            },
        )?;
        if swap.cancelled() {
            anyhow::bail!(SWAP_CANCELLED);
        }
        swap.update(|s| {
            s.phase = Some(SwapPhase::CutOver);
            s.done = 0;
            s.total = 0;
        });
        let report = guard.cut_over_primary(staged, Arc::clone(embedder))?;
        tracing::info!(
            user = %user,
            from = %report.from,
            to = %report.to,
            built = report.built,
            unbuilt = report.unbuilt,
            dropped = report.dropped,
            "Embedder swap cut a tenant over"
        );
    }

    let (walked, total) = memory
        .read()
        .space_migration()
        .filter(|m| !m.is_finished())
        .map(|m| (m.walked, m.total))
        .unwrap_or_default();
    swap.update(|s| {
        s.phase = Some(SwapPhase::Promote);
        s.done = walked;
        s.total = total;
    });
    let mut stalls = 0u32;
    loop {
        if swap.cancelled() {
            anyhow::bail!(SWAP_CANCELLED);
        }
        between_batches();
        let step = memory
            .read()
            .run_space_migration(PROMOTE_BATCH, PROMOTE_BUDGET)?;
        let Some(step) = step else {
            return Ok(());
        };
        crate::handlers::remember::journal_stored(
            manager,
            &memory,
            user,
            &step.rewritten,
            crate::handlers::remember::SnapshotKind::Update,
        );
        swap.update(|s| {
            s.done += step.walked;
            s.memories_promoted += step.changed;
        });
        if step.finished {
            return Ok(());
        }
        if let Some(reason) = step.stopped {
            stalls += 1;
            anyhow::ensure!(
                stalls < PROMOTE_STALL_LIMIT,
                "the re-embed migration stopped {stalls} times, last: {reason}"
            );
            std::thread::sleep(PROMOTE_STALL_PAUSE);
        } else {
            stalls = 0;
        }
    }
}

fn refused(refusal: StartRefused) -> Response {
    let (status, error, detail) = match refusal {
        StartRefused::Running => (StatusCode::CONFLICT, "swap_running", None),
        StartRefused::NotLeader => (StatusCode::CONFLICT, "not_leader", None),
        StartRefused::UnknownEmbedder(e) => (StatusCode::BAD_REQUEST, "unknown_embedder", Some(e)),
        StartRefused::Unavailable(e) => (StatusCode::BAD_GATEWAY, "embedder_unavailable", Some(e)),
    };
    (status, Json(json!({"error": error, "detail": detail}))).into_response()
}

#[derive(Debug, Deserialize)]
pub struct StartRequest {
    /// A canonical embedder id: `nomic…`, `minilm…`, `arctic…` or `http(s)://host#model`.
    pub id: String,
}

/// `GET /api/admin/embedder/swap`
pub async fn status(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(denied) = super::admin::require_admin_key(&headers) {
        return denied;
    }
    Json(json!({
        "primary": crate::embeddings::primary_embedder_info(),
        "swap": state.embedder_swap.status(),
    }))
    .into_response()
}

/// `POST /api/admin/embedder/swap`
pub async fn begin(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<StartRequest>,
) -> Response {
    if let Err(denied) = super::admin::require_admin_key(&headers) {
        return denied;
    }
    let manager = Arc::clone(&state);
    match tokio::task::spawn_blocking(move || start(&manager, request.id.trim())).await {
        Ok(Ok(target)) => (
            StatusCode::ACCEPTED,
            Json(json!({"target": target, "swap": state.embedder_swap.status()})),
        )
            .into_response(),
        Ok(Err(refusal)) => refused(refusal),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "swap_start_panicked", "detail": e.to_string()})),
        )
            .into_response(),
    }
}

/// `POST /api/admin/embedder/swap/cancel`
pub async fn cancel(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(denied) = super::admin::require_admin_key(&headers) {
        return denied;
    }
    let was_running = state.embedder_swap.cancel();
    Json(json!({"cancelled": was_running, "swap": state.embedder_swap.status()})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_reports_whether_a_swap_was_running() {
        let swap = EmbedderSwap::default();
        assert!(!swap.cancel());
        swap.running.store(true, Ordering::Release);
        assert!(swap.cancel());
        assert!(swap.cancelled());
    }

    #[test]
    fn only_the_tenant_being_moved_is_held() {
        let swap = EmbedderSwap::default();
        *swap.moving.lock() = Some("alice".into());
        assert!(swap.is_moving("alice"));
        assert!(!swap.is_moving("bob"));
    }

    #[test]
    fn status_serializes_its_state_in_snake_case() {
        let status = SwapStatus {
            state: SwapState::Running,
            phase: Some(SwapPhase::CutOver),
            ..SwapStatus::default()
        };
        let value = serde_json::to_value(&status).unwrap();
        assert_eq!(value["state"], "running");
        assert_eq!(value["phase"], "cut_over");
        assert!(value.get("target").is_none());
    }

    #[test]
    fn the_swap_pauses_only_below_the_disk_floor() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let reason = disk_shortfall(Some(GIB), 4 * GIB).expect("1 GiB is under a 4 GiB floor");
        assert!(reason.contains("1024 MiB free"), "{reason}");
        assert!(reason.contains("4096 MiB floor"), "{reason}");
        assert_eq!(disk_shortfall(Some(4 * GIB), 4 * GIB), None);
        assert_eq!(disk_shortfall(None, 4 * GIB), None);
    }

    #[test]
    fn a_disk_check_inside_its_interval_is_skipped() {
        let swap = EmbedderSwap::default();
        *swap.disk_checked.lock() = Some(Instant::now());
        swap.pause_if_low_on_disk(Path::new("/"));
        assert!(!swap.cancelled());
    }

    #[test]
    fn a_target_that_comes_back_is_waited_for() {
        let swap = EmbedderSwap::default();
        let mut attempts = 0;
        let answer = swap.wait_for_target(Duration::from_secs(60), Duration::ZERO, || {
            attempts += 1;
            if attempts < 3 {
                anyhow::bail!("connection refused")
            }
            Ok(attempts)
        });
        assert_eq!(answer, Ok(3));
        assert_eq!(swap.status().last_error, None);
    }

    #[test]
    fn a_target_down_past_the_wait_is_given_up_on() {
        let swap = EmbedderSwap::default();
        let answer: Result<(), _> = swap.wait_for_target(Duration::ZERO, Duration::ZERO, || {
            anyhow::bail!("connection refused")
        });
        assert_eq!(answer, Err("connection refused".to_string()));
    }

    #[test]
    fn a_cancel_ends_the_wait_for_the_target() {
        let swap = EmbedderSwap::default();
        swap.cancel();
        let started = Instant::now();
        let answer: Result<(), _> =
            swap.wait_for_target(Duration::from_secs(60), Duration::from_secs(60), || {
                anyhow::bail!("connection refused")
            });
        assert!(answer.is_err());
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
