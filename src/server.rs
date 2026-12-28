//! Server bootstrap module — starts the Veld HTTP API server.
//!
//! Extracted from `main.rs` so that both `veld` (standalone)
//! and `veld server` (unified CLI) can start the server with identical behavior.

use anyhow::{Context, Result};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::signal;
use tower::ServiceBuilder;
use tracing::{error, info, warn};

use crate::{
    auth,
    config::{ServerConfig, StorageBackend},
    embeddings::minilm::pre_init_ort_runtime,
    metrics, middleware,
    rate_limit_governance::{RateLimitGovernanceLayer, ResetHandle},
    server_runtime::{AppState, ServerRuntime},
};

#[cfg(feature = "telemetry")]
use crate::tracing_setup;

use crate::constants::{
    BACKGROUND_TASK_DRAIN_TIMEOUT_SECS, DATABASE_FLUSH_TIMEOUT_SECS,
    GRACEFUL_SHUTDOWN_TIMEOUT_SECS, VECTOR_INDEX_SAVE_TIMEOUT_SECS,
};

// Timeout for draining in-flight requests (server-specific, not in constants.rs)
const SERVER_DRAIN_TIMEOUT_SECS: u64 = 5;

/// How long closing the tenants' write gates may take: one write per tenant, the one
/// in progress when the gate closes.
const WRITE_CLOSE_TIMEOUT_SECS: u64 = 10;

/// After the gates close, how long requests that were queued behind them get to send
/// their 503s before the server task is aborted.
const CLOSED_WRITES_DRAIN_TIMEOUT_SECS: u64 = 2;

// =============================================================================
// PUBLIC API
// =============================================================================

/// Configuration for starting the server via [`run`].
pub struct ServerRunConfig {
    pub host: String,
    pub port: u16,
    pub storage_path: PathBuf,
    pub storage_backend: StorageBackend,
    pub production: bool,
    pub rate_limit: u64,
    pub max_concurrent: usize,
    /// The optional TLS listener beside the plain one.
    pub tls: crate::config::TlsSettings,
}

/// Start the veld HTTP server.
///
/// This is a **blocking** call that runs until a shutdown signal (Ctrl-C / SIGTERM).
/// It sets environment variables, pre-initialises the ONNX runtime, builds a tokio
/// runtime, and then enters the async server loop.
///
/// # Safety
/// Environment variables are set **before** the tokio runtime is created, so no
/// threads exist yet. This avoids the `set_var` unsoundness on multi-threaded runtimes.

/// The size of tokio's blocking pool.
///
/// Read at call time, so an operator can raise it without a rebuild. The
/// default is the request limit plus headroom: every in-flight request can
/// have one blocking task outstanding, and the pool must not be the thing
/// that queues them. The floor keeps a small request limit from starving
/// the background work (replay, reconciliation, backups) that shares the
/// pool.
fn blocking_threads(max_concurrent_requests: usize) -> usize {
    std::env::var("VELD_MAX_BLOCKING_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or_else(|| max_concurrent_requests.saturating_mul(2).max(64))
}
pub fn run(config: ServerRunConfig) -> Result<()> {
    let file_limit = raise_open_file_limit();
    let rate_limit_env_set = std::env::var("VELD_RATE_LIMIT").is_ok();

    // SAFETY: These set_var calls run before any threads are spawned — the tokio
    // runtime is not yet built, and pre_init_ort_runtime (below) is also single-threaded.
    // `std::env::set_var` is marked unsafe starting in Rust 2024 edition because it is
    // unsound to call concurrently with `std::env::var` in other threads. Here, this
    // process is single-threaded, so the invariant holds.
    unsafe {
        std::env::set_var("VELD_HOST", &config.host);
        std::env::set_var("VELD_PORT", config.port.to_string());
        std::env::set_var(
            "VELD_MEMORY_PATH",
            config.storage_path.to_string_lossy().to_string(),
        );
        std::env::set_var("VELD_STORAGE_BACKEND", config.storage_backend.as_str());
        if config.production {
            std::env::set_var("VELD_ENV", "production");
        }
        std::env::set_var("VELD_MAX_CONCURRENT", config.max_concurrent.to_string());
        for (name, value) in config.tls.vars() {
            if let Some(value) = value {
                std::env::set_var(name, value);
            }
        }
    }

    // Pre-initialize ORT_DYLIB_PATH before any threads are spawned.
    pre_init_ort_runtime(false);

    // SAFETY: Still single-threaded — setting default log level before runtime construction.
    if std::env::var("RUST_LOG").is_err() {
        unsafe {
            std::env::set_var("RUST_LOG", "veld=info,tower_http=warn");
        }
    }

    // Load .env file if present (won't override CLI-set vars)
    let _ = dotenvy::dotenv();

    // Decided after .env loads, from what ServerConfig::from_env will read, so TLS
    // settings or VELD_ENV given only in .env count.
    let effective_rate_limit = if crate::config::local_dev_disables_rate_limit(
        crate::auth::is_production_mode(),
        &config.host,
        &crate::config::TlsSettings::from_lookup(|name| std::env::var(name).ok()),
        rate_limit_env_set,
        config.rate_limit,
    ) {
        0
    } else {
        config.rate_limit
    };
    // SAFETY: Still single-threaded — the runtime is built below.
    unsafe {
        std::env::set_var("VELD_RATE_LIMIT", effective_rate_limit.to_string());
    }

    // Build and enter the tokio runtime.
    //
    // The blocking pool is SIZED, not left at tokio's default of 512. The
    // write path spawns a blocking task per stage — 31 sites in
    // `handlers/remember.rs` alone — and the server admits
    // `max_concurrent_requests` concurrent requests. Past the pool's size,
    // `spawn_blocking` queues indefinitely: writes hang, no latch is raised,
    // and `/health` keeps reporting a healthy process. A pool that is too
    // small turns a slow disk into a stalled server; one that is too large
    // turns a slow disk into a fork bomb.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .max_blocking_threads(blocking_threads(config.max_concurrent))
        .build()
        .expect("Failed to build tokio runtime");
    let result = runtime.block_on(async_main(file_limit));
    // The gap between "Server shutdown complete" and exit was 10.2 s on 2026-10-20 and
    // 4.5 s on 2026-10-21 with nothing in flight. These two lines split it: up to the
    // first is async_main dropping its state, between them is blocking work outliving
    // the drain, after the second is process teardown. Tenant stores closed between
    // them, one at a time, until the shutdown sequence closed them (close_tenants).
    let stopping = std::time::Instant::now();
    info!("Shutdown sequence returned; stopping the runtime");
    // Dropping a runtime waits without limit for blocking work still running. On
    // 2026-10-18 a SlowStore sync and a gap detection kept the process alive 3 min 23 s
    // after "Server shutdown complete". Stores are flushed by now; give stragglers a
    // bounded moment, then exit. RocksDB's WAL and SQLite's journal keep an
    // interrupted write atomic.
    runtime.shutdown_timeout(std::time::Duration::from_secs(
        RUNTIME_SHUTDOWN_TIMEOUT_SECS,
    ));
    info!(
        waited_ms = stopping.elapsed().as_millis() as u64,
        bound_ms = RUNTIME_SHUTDOWN_TIMEOUT_SECS * 1000,
        "Runtime stopped"
    );
    result
}

/// How long the runtime waits for blocking work after the shutdown sequence ends.
const RUNTIME_SHUTDOWN_TIMEOUT_SECS: u64 = 10;

/// Set once the shutdown signal arrives; background schedulers start nothing new.
static SHUTTING_DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn shutting_down() -> bool {
    SHUTTING_DOWN.load(std::sync::atomic::Ordering::Acquire)
}

/// Build the optional relational backend selected by
/// `VELD_RELATIONAL_BACKEND` (see [`crate::config::RelationalBackendChoice`]).
///
/// Returns `Ok(None)` when unset — the default rusqlite-only path. When set,
/// connects (and, for SQLite, creates) the database and returns it
/// type-erased behind `Arc<dyn RelationalStore<Error = BoxError>>`; the
/// caller runs schema setup and wires it onto the manager. A misconfigured
/// backend (missing env vars, unknown value, Postgres requested without the
/// `postgres` feature) is a hard startup error rather than a silent fallback.
async fn build_relational_backend() -> Result<
    Option<
        Arc<
            dyn crate::storage::relational::RelationalStore<
                Error = crate::storage::relational::BoxError,
            >,
        >,
    >,
> {
    use crate::config::RelationalBackendChoice;
    use crate::storage::relational::{
        BoxError, ErasedRelationalStore, RelationalStore, SqliteRelationalStore,
    };

    let choice = match RelationalBackendChoice::from_env() {
        Ok(c) => c,
        Err(msg) => {
            error!("relational backend misconfigured: {msg}");
            anyhow::bail!("relational backend misconfigured: {msg}");
        }
    };

    let store: Option<Arc<dyn RelationalStore<Error = BoxError>>> = match choice {
        None => None,
        Some(RelationalBackendChoice::Sqlite { path }) => {
            let s = SqliteRelationalStore::open(&path)
                .await
                .with_context(|| format!("open relational sqlite at {path}"))?;
            info!(backend = "sqlite", path = %path, "relational backend connected");
            Some(Arc::new(ErasedRelationalStore::new(s)))
        }
        #[cfg(feature = "postgres")]
        Some(RelationalBackendChoice::Postgres { url }) => {
            let s = crate::storage::relational::PostgresRelationalStore::connect(&url)
                .await
                .context("connect relational postgres")?;
            info!(backend = "postgres", "relational backend connected");
            Some(Arc::new(ErasedRelationalStore::new(s)))
        }
        #[cfg(feature = "postgres")]
        Some(RelationalBackendChoice::Supabase {
            project_ref,
            db_password,
        }) => {
            let s = crate::storage::relational::SupabaseRelationalStore::connect(
                &project_ref,
                &db_password,
            )
            .await
            .context("connect relational supabase")?;
            info!(backend = "supabase", project_ref = %project_ref, "relational backend connected");
            Some(Arc::new(ErasedRelationalStore::new(s)))
        }
        #[cfg(feature = "mssql")]
        Some(RelationalBackendChoice::Mssql { ado_string }) => {
            let s = crate::storage::relational::MssqlRelationalStore::connect(&ado_string)
                .await
                .map_err(|e| anyhow::anyhow!("connect relational mssql: {e}"))?;
            info!(backend = "mssql", "relational backend connected");
            // MssqlRelationalStore already presents `Error = BoxError`.
            Some(Arc::new(s))
        }
    };
    Ok(store)
}

// =============================================================================
// ASYNC MAIN
// =============================================================================

async fn async_main(file_limit: FileLimit) -> Result<()> {
    // Initialize tracing
    #[cfg(feature = "telemetry")]
    {
        tracing_setup::init_tracing().expect("Failed to initialize tracing");
    }
    #[cfg(not(feature = "telemetry"))]
    {
        tracing_subscriber::fmt::init();
    }
    file_limit.log();

    // Print startup banner
    print_banner();

    // Log security/authentication status
    auth::log_security_status();

    // Register Prometheus metrics
    metrics::register_metrics().expect("Failed to register metrics");

    // Load configuration
    let server_config = ServerConfig::from_env();
    if server_config.requested_storage_backend != server_config.effective_storage_backend {
        warn!(
            requested = %server_config.requested_storage_backend,
            effective = %server_config.effective_storage_backend,
            "Requested storage backend is not active yet; running compatibility backend"
        );
    }
    log_production_security_warnings(&server_config);
    print_config(&server_config);

    // Before any store opens, so a TLS misconfiguration refuses the start at once.
    let tls_setup = server_config
        .tls_listener()
        .and_then(|listener| listener.map(|l| crate::tls::TlsSetup::load(&l)).transpose())
        .context("Refusing to start: the TLS listener is misconfigured")?;

    // Before any tenant opens: a tenant enrolled in the keyring may have no other way in.
    crate::keyring::install(&server_config.storage_path).context("Failed to unseal the keyring")?;

    // Initialize runtime-configurable decay scales from config
    crate::decay::init_runtime_scales(&server_config.log_periodic_scales);

    // Create orchestration runtime. Optionally wire a relational backend
    // (W4 cutover + W7 datasets + W6 query planner) when
    // VELD_RELATIONAL_BACKEND is set; otherwise the manager runs
    // rusqlite-only, exactly as before.
    let relational = build_relational_backend().await?;
    crate::embeddings::load_runtime_primary(&server_config.storage_path);
    let mut manager_inner = crate::handlers::MultiUserMemoryManager::new(
        server_config.storage_path.clone(),
        server_config.clone(),
    )?;
    if let Some(store) = relational {
        // Ensure the `memories` projection table exists in the backend (with
        // dialect-correct DDL) so the projection's first write doesn't hit a
        // missing table. Only the memories table is created here — the
        // gap-analysis tables stay in the rusqlite slow store.
        crate::memory::slow_store::RelationalSlowStoreAdapter::new(store.clone())
            .init_memories_schema()
            .await
            .context("initialise relational memories schema")?;
        let dataset_store = Arc::new(
            crate::datasets::RelationalDatasetStore::new(store.clone())
                .await
                .context("initialise relational dataset catalog")?,
        );
        let link_store = Arc::new(
            crate::datasets::RelationalLinkStore::new(store.clone())
                .await
                .context("initialise relational link table")?,
        );
        manager_inner = manager_inner.with_dataset_stores(dataset_store, link_store, store);
        info!(
            "relational backend wired: memories projection cutover + datasets + query planner active"
        );
    }
    let runtime = ServerRuntime::from_manager(Arc::new(manager_inner));
    let manager: AppState = runtime.state();

    // Print storage stats
    print_storage_stats(&server_config.storage_path);

    // Keep reference for shutdown cleanup
    let manager_for_shutdown = Arc::clone(&manager);

    // Start background maintenance scheduler
    start_maintenance_scheduler(
        Arc::clone(&manager),
        server_config.maintenance_interval_secs,
    );

    // Start active reminder scheduler (checks every 60s for due reminders)
    start_reminder_scheduler(Arc::clone(&manager));

    // Live replication: idle until this instance follows a leader, by
    // VELD_REPLICATE_FROM at boot or POST /api/admin/replication/follow later.
    match manager.replication.follow_from_env(&manager.base_path) {
        Ok(Some(status)) => {
            if let Some(t) = &status.target {
                info!("Replication: following {}", t.source);
            }
        }
        Ok(None) => {}
        Err(e) => error!("Replication: not following at boot: {e:#}"),
    }
    let replication_shutdown = tokio_util::sync::CancellationToken::new();
    manager.task_tracker.spawn(crate::replication::run_follower(
        Arc::clone(&manager),
        replication_shutdown.clone(),
    ));
    start_embedding_backlog_drainer(Arc::clone(&manager));
    {
        let manager = Arc::clone(&manager);
        tokio::task::spawn_blocking(move || crate::handlers::embedder_swap::resume(&manager));
    }
    start_embed_queue_drainer(Arc::clone(&manager));

    // Start backup scheduler if enabled
    if server_config.backup_enabled && server_config.backup_interval_secs > 0 {
        start_backup_scheduler(
            Arc::clone(&manager),
            server_config.backup_interval_secs,
            server_config.backup_max_count,
        );
    }

    // Start sleep-time / observational memory orchestrator (V1).
    // No-op when `SleepTimeConfig::enabled = false` (the default). On enable,
    // resolves the Anthropic API key from the configured env var, runs the
    // cold-start queue purge, and spawns the worker pool.
    start_sleep_time_orchestrator(Arc::clone(&manager));

    // Start Zenoh transport if feature-enabled and configured
    #[cfg(feature = "zenoh")]
    let zenoh_handle = {
        let zenoh_config = crate::zenoh_transport::ZenohConfig::from_env();
        if zenoh_config.enabled {
            // Create a shared MiniLM embedder for serving peer embedding requests
            let zenoh_embedder: Option<Arc<dyn crate::embeddings::Embedder>> = {
                match crate::embeddings::minilm::MiniLMEmbedder::new(
                    crate::embeddings::minilm::EmbeddingConfig::default(),
                ) {
                    Ok(e) => Some(Arc::new(e)),
                    Err(e) => {
                        warn!("Could not create embedder for Zenoh serving: {e}");
                        None
                    }
                }
            };
            match crate::zenoh_transport::start(Arc::clone(&manager), zenoh_config, zenoh_embedder)
                .await
            {
                Ok(handle) => {
                    info!("Zenoh transport started successfully");
                    // Share the transport session so the ZenohEmbedder cache can reuse it
                    crate::memory::set_shared_zenoh_session(handle.session().clone());
                    Some(handle)
                }
                Err(e) => {
                    error!("Failed to start Zenoh transport: {}. HTTP server will continue without Zenoh.", e);
                    None
                }
            }
        } else {
            info!("Zenoh transport: disabled (set VELD_ZENOH_ENABLED=true to enable)");
            None
        }
    };

    // Configure rate limiting (0 = disabled, for localhost/embedded use).
    //
    // We use the in-tree `rate_limit_governance` layer (which delegates the GCRA
    // decision to the `governor` crate) instead of `tower_governor::GovernorLayer`
    // so we can:
    //   1. cap the reported `Wait for {N}s` value at `burst_size * cell_interval`,
    //      preventing the runaway-wait_time class of bug;
    //   2. atomically swap the inner `Arc<RateLimiter>` from an admin endpoint
    //      to recover from a stuck bucket without a process restart.
    let rate_limit_enabled = server_config.rate_limit_per_second > 0;
    let (rate_limit_layer, reset_handle) = if rate_limit_enabled {
        let rps = server_config.rate_limit_per_second;
        let burst = server_config.rate_limit_burst;
        let cell_interval = std::time::Duration::from_nanos(1_000_000_000 / rps.max(1));
        let handle = ResetHandle::new(rps, burst);
        // Sweep the keyed-store every 5 minutes to drop per-IP entries that
        // have replenished to full burst. Without this the DashMap inside
        // governor grows one entry per distinct peer IP that has ever made a
        // request — unbounded at public scale.
        let _sweeper = handle.spawn_keyed_store_sweeper(std::time::Duration::from_secs(300));
        info!(
            "Rate limiting: enabled rps={} burst={} (cell interval: {:?}, wait_time cap: {}s, keyed-store sweep: 300s)",
            rps,
            burst,
            cell_interval,
            handle.cap_secs()
        );
        (
            Some(RateLimitGovernanceLayer::new(handle.clone())),
            Some(handle),
        )
    } else {
        info!("Rate limiting: disabled (VELD_RATE_LIMIT=0)");
        (None, None)
    };

    // Build CORS layer
    let cors = server_config.cors.to_layer();

    let requested_storage_backend = server_config.requested_storage_backend.to_string();
    let effective_storage_backend = server_config.effective_storage_backend.to_string();

    let metrics_public = server_config.metrics_public;
    let public_rate_limit = server_config.public_rate_limit;

    // Build routes using handlers module
    let probe_routes = runtime.probe_routes();

    let public_routes = runtime.public_routes(metrics_public).route(
        "/",
        axum::routing::get(move || {
            let requested_storage_backend = requested_storage_backend.clone();
            let effective_storage_backend = effective_storage_backend.clone();
            async move {
                axum::Json(serde_json::json!({
                    "name": "veld",
                    "version": env!("VELD_VERSION_FULL"),
                    "description": "Cognitive Memory for AI Agents",
                    "requested_storage_backend": requested_storage_backend,
                    "effective_storage_backend": effective_storage_backend,
                    "health": "/health",
                    "api": {
                        "remember": "POST /api/remember",
                        "recall": "POST /api/recall",
                        "forget": "POST /api/forget",
                        "todos": "GET /api/todos",
                        "graph": "GET /api/graph/stats"
                    },
                    "docs": "https://github.com/Portll/veld"
                }))
            }
        }),
    );

    // Protected routes: always rate-limited when rate limiting is enabled
    let protected_routes = if let Some(ref rate_limit) = rate_limit_layer {
        runtime
            .protected_routes(metrics_public)
            .layer(axum::middleware::from_fn(auth::auth_middleware))
            .layer(rate_limit.clone())
    } else {
        runtime
            .protected_routes(metrics_public)
            .layer(axum::middleware::from_fn(auth::auth_middleware))
    };

    // Public routes: rate-limited when rate limiting is enabled AND public_rate_limit=true.
    // The admin reset endpoint is always mounted on public routes so a stuck limiter can
    // never block its own recovery. If a ResetHandle exists, inject it via Extension.
    let public_routes = if let Some(ref handle) = reset_handle {
        public_routes.layer(axum::Extension(handle.clone()))
    } else {
        public_routes
    };
    let public_routes = if rate_limit_enabled && public_rate_limit {
        if let Some(rate_limit) = rate_limit_layer {
            public_routes.layer(rate_limit)
        } else {
            public_routes
        }
    } else {
        public_routes
    };

    // Probe routes: never rate-limited regardless of config
    // (Kubernetes must always be able to determine liveness/readiness)

    // Combine routes with global middleware
    let timeouts = middleware::Timeouts {
        general: std::time::Duration::from_secs(server_config.request_timeout_secs),
        gap: std::time::Duration::from_secs(server_config.gap_request_timeout_secs),
    };
    let app = axum::Router::new()
        .merge(probe_routes)
        .merge(public_routes)
        .merge(protected_routes)
        .layer(
            ServiceBuilder::new()
                .layer(axum::extract::DefaultBodyLimit::max(2 * 1024 * 1024)) // 2 MB
                .layer(axum::middleware::from_fn(middleware::security_headers))
                .layer(axum::middleware::from_fn(middleware::track_metrics))
                .layer(axum::middleware::from_fn_with_state(
                    timeouts,
                    middleware::request_timeout,
                ))
                .layer(tower::limit::ConcurrencyLimitLayer::new(
                    server_config.max_concurrent_requests,
                ))
                .layer(cors),
        );

    // Conditionally add trace propagation
    #[cfg(feature = "telemetry")]
    let app = app.layer(axum::middleware::from_fn(
        tracing_setup::trace_propagation::propagate_trace_context,
    ));

    // Start server
    let host = &server_config.host;
    let port = server_config.port;
    let addr: SocketAddr = format!("{}:{}", host, port).parse().unwrap_or_else(|_| {
        tracing::warn!("Invalid VELD_HOST '{}', falling back to 127.0.0.1", host);
        SocketAddr::from(([127, 0, 0, 1], port))
    });

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("Failed to bind TCP listener on {}", addr))?;
    let tls_listener = match &tls_setup {
        Some(setup) => {
            Some(crate::tls::TlsListener::bind(setup.addr, Arc::clone(&setup.config)).await?)
        }
        None => None,
    };
    let tls_ready = tls_listener
        .as_ref()
        .zip(tls_setup.as_ref())
        .map(|(listener, setup)| (listener.addr(), setup.client_auth));
    // A leader shows it beside this instance's id; polls made before the bind omit it.
    manager.replication.set_advertised_url(
        tls_ready.map(|(tls_addr, _)| crate::instance_registry::tls_url(tls_addr)),
    );

    // Small delay for log flush
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    print_ready_message(addr, tls_ready);

    // Make this instance discoverable to the Veld Monitor / statusline via the
    // shared filesystem registry. Best-effort: a failure here never blocks serving.
    // Registered only after a successful bind, so a port-collision loser never
    // advertises itself.
    let registry_guard = crate::instance_registry::register(
        host,
        port,
        tls_ready.map(|(tls_addr, _)| tls_addr),
        &server_config.storage_path,
    );

    // Cancelled to make every listener stop accepting new connections
    let stop_serving = tokio_util::sync::CancellationToken::new();

    let tls_server = tls_listener.map(|listener| {
        crate::tls::serve(
            listener,
            app.clone(),
            stop_serving.clone().cancelled_owned(),
        )
    });
    let server = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(stop_serving.clone().cancelled_owned());

    let mut servers = vec![ServerTask::spawn("http", async move { server.await })];
    if let Some(tls_server) = tls_server {
        servers.push(ServerTask::spawn("https", tls_server));
    }
    if let Some(setup) = tls_setup {
        crate::tls::spawn_reloader(setup.certs, stop_serving.clone());
    }

    // Wait for shutdown signal (Ctrl+C / SIGTERM)
    shutdown_signal_with_drain().await;
    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::Release);
    replication_shutdown.cancel();
    manager_for_shutdown.embedder_swap.cancel();

    // Tell the servers to stop accepting new connections
    stop_serving.cancel();

    // Give the servers a brief moment to finish in-flight requests
    info!(
        "Waiting up to {}s for in-flight requests...",
        SERVER_DRAIN_TIMEOUT_SECS
    );
    let drained = await_servers_stop(&mut servers, SERVER_DRAIN_TIMEOUT_SECS).await;

    // Requests accepted before the signal can still be queued on a tenant's write gate,
    // each served in turn. Aborting the server task does not stop them (each connection
    // is its own task), so on 2026-10-20 they kept writing for ten seconds after the
    // flush. Closing the gates before the flush makes the flush the last write either way.
    close_tenant_writes(&manager_for_shutdown).await;
    if !drained {
        info!(
            "Server drain timed out after {}s; writes are closed, waiting up to {}s for the queued requests' 503s",
            SERVER_DRAIN_TIMEOUT_SECS, CLOSED_WRITES_DRAIN_TIMEOUT_SECS
        );
        if !await_servers_stop(&mut servers, CLOSED_WRITES_DRAIN_TIMEOUT_SECS).await {
            info!("Connections still open (event streams, websockets); aborting server task");
            for server in &mut servers {
                server.abort();
            }
        }
    }

    // Stop heartbeating and remove our registry file so consumers see us go
    // offline promptly (heartbeat task is stopped before the file is unlinked).
    if let Some(guard) = registry_guard {
        guard.deregister().await;
    }

    // Shut down Zenoh transport before flushing databases
    #[cfg(feature = "zenoh")]
    if let Some(handle) = zenoh_handle {
        handle.shutdown().await;
    }

    // Graceful shutdown with cleanup (flush databases, save indices)
    run_shutdown_cleanup(manager_for_shutdown).await;

    Ok(())
}

/// One listener's `axum::serve` task; `handle` is `None` once it has been seen to end.
struct ServerTask {
    listener: &'static str,
    handle: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl ServerTask {
    fn spawn(
        listener: &'static str,
        serve: impl std::future::Future<Output = std::io::Result<()>> + Send + 'static,
    ) -> Self {
        Self {
            listener,
            handle: Some(tokio::spawn(serve)),
        }
    }

    fn abort(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

/// Wait up to `secs`, all told, for every server task to finish. False when one is
/// still running.
async fn await_servers_stop(servers: &mut [ServerTask], secs: u64) -> bool {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(secs);
    let mut stopped = true;
    for server in servers.iter_mut() {
        let Some(handle) = server.handle.as_mut() else {
            continue;
        };
        let Ok(outcome) = tokio::time::timeout_at(deadline, handle).await else {
            stopped = false;
            continue;
        };
        server.handle = None;
        match outcome {
            Ok(Ok(())) => info!(listener = server.listener, "Server stopped gracefully"),
            Ok(Err(e)) => error!(listener = server.listener, "Server error: {}", e),
            Err(e) => error!(listener = server.listener, "Server task panicked: {}", e),
        }
    }
    stopped
}

/// Close every tenant's write gate on the blocking pool; the wait is for the write in
/// progress in each.
async fn close_tenant_writes(manager: &AppState) {
    let manager = Arc::clone(manager);
    let closing = tokio::task::spawn_blocking(move || manager.close_all_writes());
    match tokio::time::timeout(
        std::time::Duration::from_secs(WRITE_CLOSE_TIMEOUT_SECS),
        closing,
    )
    .await
    {
        Ok(Ok(tenants)) => info!(tenants, "Tenant writes closed"),
        Ok(Err(e)) => error!("Closing tenant writes panicked: {}", e),
        Err(_) => error!(
            "Closing tenant writes timed out after {}s; a write is still running",
            WRITE_CLOSE_TIMEOUT_SECS
        ),
    }
}

/// Raise the soft open-file limit to the hard limit. Every tenant holds a redb or
/// RocksDB store, a SQLite projection and two Tantivy indexes (20 to 30 files
/// each), so sixty tenants need thousands of descriptors. A launchd agent starts
/// with a soft limit of 256; the redb replica hung on EMFILE under it on
/// 2026-10-19. Logged, never fatal: a server that cannot raise it still serves
/// what the limit allows.
#[cfg(unix)]
// rlim_t is u64 on macOS and 64-bit Linux but narrower on some targets, so the
// casts stay.
#[allow(clippy::unnecessary_cast)]
fn raise_open_file_limit() -> FileLimit {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit/setrlimit only read and write the struct passed to them.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) != 0 {
            return FileLimit::Unknown;
        }
        let want = if limit.rlim_max == libc::RLIM_INFINITY {
            65_536
        } else {
            limit.rlim_max
        };
        if limit.rlim_cur >= want {
            return FileLimit::Unchanged(limit.rlim_cur as u64);
        }
        let before = limit.rlim_cur as u64;
        limit.rlim_cur = want;
        if libc::setrlimit(libc::RLIMIT_NOFILE, &limit) == 0 {
            FileLimit::Raised {
                from: before,
                to: want as u64,
            }
        } else {
            FileLimit::Refused {
                at: before,
                wanted: want as u64,
            }
        }
    }
}

#[cfg(not(unix))]
fn raise_open_file_limit() -> FileLimit {
    FileLimit::Unknown
}

/// The outcome of [`raise_open_file_limit`], which runs before logging starts and
/// is reported once it has.
enum FileLimit {
    Unknown,
    Unchanged(u64),
    Raised { from: u64, to: u64 },
    Refused { at: u64, wanted: u64 },
}

impl FileLimit {
    fn log(&self) {
        match self {
            FileLimit::Unknown => {}
            FileLimit::Unchanged(n) => info!("Open-file limit: {n}"),
            FileLimit::Raised { from, to } => info!("Open-file limit raised from {from} to {to}"),
            FileLimit::Refused { at, wanted } => warn!(
                "Open-file limit stays at {at} (could not raise to {wanted}); \
                 many tenants will exhaust it"
            ),
        }
    }
}

// =============================================================================
// Background Schedulers
// =============================================================================

fn start_maintenance_scheduler(manager: AppState, interval_secs: u64) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(interval_secs));

        // Skip first immediate tick — let server warm up before running maintenance
        interval.tick().await;

        loop {
            interval.tick().await;

            // Cleanup stale streaming sessions
            let extractor = manager.streaming_extractor().clone();
            let cleaned = extractor.cleanup_stale_sessions().await;
            if cleaned > 0 {
                tracing::debug!("Cleaned {} stale streaming sessions", cleaned);
            }

            // Cleanup stale user sessions
            let session_cleaned = manager.session_store().cleanup_stale_sessions();
            if session_cleaned > 0 {
                tracing::debug!("Ended {} stale user sessions", session_cleaned);
            }

            if shutting_down() {
                break;
            }
            // Tracked, so the shutdown drain waits for a pass in progress instead of
            // leaving it to hold the process open after the stores are flushed.
            let manager_clone = Arc::clone(&manager);
            manager.task_tracker.spawn_blocking(move || {
                manager_clone.run_maintenance_all_users();
            });
        }
    });

    info!(
        "Background maintenance scheduler started (interval: {}s)",
        interval_secs
    );
}

fn start_backup_scheduler(manager: AppState, interval_secs: u64, max_backups: usize) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(interval_secs));

        // Skip first immediate tick
        interval.tick().await;

        loop {
            interval.tick().await;

            info!("Starting scheduled backup run...");
            let manager_clone = Arc::clone(&manager);
            let backed_up = tokio::task::spawn_blocking(move || {
                manager_clone.run_backup_all_users(max_backups)
            })
            .await
            .unwrap_or(0);

            if backed_up > 0 {
                info!("Scheduled backup completed: {} users backed up", backed_up);
            }
        }
    });

    info!(
        "Automatic backup scheduler started (interval: {}h, keep: {} backups)",
        interval_secs / 3600,
        max_backups
    );
}

fn start_reminder_scheduler(manager: AppState) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(60));

        // Skip first immediate tick — let server warm up
        interval.tick().await;

        loop {
            interval.tick().await;

            let manager_clone = Arc::clone(&manager);
            match tokio::task::spawn_blocking(move || manager_clone.check_and_emit_due_reminders())
                .await
            {
                Ok(triggered) => {
                    if triggered > 0 {
                        info!("Active reminder check: {} reminder(s) triggered", triggered);
                    }
                }
                Err(e) => {
                    error!("Reminder scheduler task panicked: {}", e);
                }
            }
        }
    });

    info!("Active reminder scheduler started (interval: 60s)");
}

/// Start the sleep-time / observational memory orchestrator (V1).
///
/// Reads [`SleepTimeConfig`] from env. When `enabled=false` (default) this
/// is a no-op. When enabled:
///   1. Resolves the Anthropic API key from the configured env var. Bails
///      with a warn-level log if missing — server continues without
///      sleep-time, the `/api/sleep_time/*` surface returns 503.
///   2. Constructs the [`AnthropicRewriter`] + [`SleepTimeOrchestrator`].
///   3. Runs the cold-start queue purge (drops items older than the
///      configured TTL — R31 + R67).
///   4. Spawns the worker pool.
///   5. Installs the orchestrator onto the shared `MultiUserMemoryManager`
///      so handlers can find it.
fn start_sleep_time_orchestrator(manager: AppState) {
    use crate::config::SleepTimeProfile;
    use crate::memory::sleep_time::rewriter::{AnthropicRewriter, Rewriter};
    use crate::memory::sleep_time::SleepTimeOrchestrator;

    // Env-driven preset selection (V1 minimum surface). Future: deserialize
    // the full SleepTimeConfig from a config file.
    let profile = match std::env::var("VELD_SLEEP_TIME_PROFILE")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "disabled" | "off" | "false" => SleepTimeProfile::Disabled,
        "conservative" => SleepTimeProfile::Conservative,
        "balanced" => SleepTimeProfile::Balanced,
        "aggressive" => SleepTimeProfile::Aggressive,
        other => {
            warn!(
                profile = %other,
                "Unknown VELD_SLEEP_TIME_PROFILE; defaulting to disabled"
            );
            SleepTimeProfile::Disabled
        }
    };

    let cfg = profile.to_config();
    if !cfg.enabled {
        info!("Sleep-time orchestrator: disabled (set VELD_SLEEP_TIME_PROFILE=conservative|balanced|aggressive to enable)");
        return;
    }

    let Ok(api_key) = std::env::var(&cfg.anthropic_api_key_env) else {
        warn!(
            env_var = %cfg.anthropic_api_key_env,
            "Sleep-time enabled but {} is not set; orchestrator NOT started", cfg.anthropic_api_key_env,
        );
        return;
    };

    let rewriter = match AnthropicRewriter::new(api_key, cfg.model.clone()) {
        Ok(r) => Rewriter::Anthropic(r),
        Err(e) => {
            error!(error = %e, "Failed to build AnthropicRewriter; sleep-time NOT started");
            return;
        }
    };

    let orch = match SleepTimeOrchestrator::new(
        cfg,
        manager.shared_db.column_store(),
        Arc::downgrade(&manager),
        Arc::clone(&manager.context_block_store),
        rewriter,
    ) {
        Ok(o) => Arc::new(o),
        Err(e) => {
            error!(error = %e, "Failed to construct SleepTimeOrchestrator; sleep-time NOT started");
            return;
        }
    };

    match orch.cold_start_purge() {
        Ok(purged) if purged > 0 => {
            info!(purged, "Sleep-time queue cold-start purge complete");
        }
        Ok(_) => {}
        Err(e) => {
            warn!(error = %e, "Sleep-time cold-start purge failed (continuing)");
        }
    }

    if let Err(e) = orch.start_workers() {
        error!(error = %e, "Failed to spawn sleep-time workers; sleep-time NOT started");
        return;
    }

    *manager.sleep_time_orchestrator.write() = Some(Arc::clone(&orch));
    info!(
        workers = orch.config().num_workers,
        model = %orch.config().model,
        "Sleep-time orchestrator started"
    );
}

// =============================================================================
// Shutdown Handling
// =============================================================================

/// Wait for shutdown signal (Ctrl+C or SIGTERM on Unix).
async fn shutdown_signal_with_drain() {
    let ctrl_c = async {
        match signal::ctrl_c().await {
            Ok(()) => {}
            Err(err) => {
                warn!(
                    "Ctrl+C shutdown handler unavailable ({}). Continuing without Ctrl+C shutdown support.",
                    err
                );
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match signal::unix::signal(signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(err) => {
                warn!(
                    "SIGTERM shutdown handler unavailable ({}). Continuing without SIGTERM shutdown support.",
                    err
                );
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    info!("Shutdown signal received, starting graceful shutdown");
}

/// How long shutdown waits for the tenants to close before it goes on; the runtime's
/// own bound then covers what is still closing. With the 10 s task drain and the
/// flush's 30 s + 60 s, the cleanup stays inside `GRACEFUL_SHUTDOWN_TIMEOUT_SECS`.
const TENANT_CLOSE_TIMEOUT_SECS: u64 = 10;

async fn close_tenants(manager: &AppState) {
    let started = std::time::Instant::now();
    let manager = Arc::clone(manager);
    let closing = tokio::task::spawn_blocking(move || manager.close_all_tenants());
    match tokio::time::timeout(
        std::time::Duration::from_secs(TENANT_CLOSE_TIMEOUT_SECS),
        closing,
    )
    .await
    {
        Ok(Ok(closed)) => info!(
            tenants = closed.tenants,
            held_elsewhere = closed.held_elsewhere,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Tenants closed"
        ),
        Ok(Err(e)) => error!("Tenant close task panicked: {e}"),
        Err(_) => warn!(
            "Tenants still closing after {TENANT_CLOSE_TIMEOUT_SECS}s; the runtime stop waits for the rest"
        ),
    }
}

async fn run_shutdown_cleanup(manager: AppState) {
    info!("Proceeding with database flush...");

    let cleanup_future = async {
        info!(
            "Waiting up to {}s for background tasks...",
            BACKGROUND_TASK_DRAIN_TIMEOUT_SECS
        );
        if manager
            .drain_background_tasks(std::time::Duration::from_secs(
                BACKGROUND_TASK_DRAIN_TIMEOUT_SECS,
            ))
            .await
        {
            info!("Background tasks completed");
        } else {
            warn!(
                "Background task drain timed out after {}s; flushing anyway",
                BACKGROUND_TASK_DRAIN_TIMEOUT_SECS
            );
        }

        // Flush databases (blocking operation, must use spawn_blocking)
        let manager_for_flush = Arc::clone(&manager);
        let mut flush_handle =
            tokio::task::spawn_blocking(move || manager_for_flush.flush_all_databases());

        let mut flush = await_flush(&mut flush_handle, DATABASE_FLUSH_TIMEOUT_SECS).await;
        if flush == FlushOutcome::StillRunning {
            // A timeout does not stop a blocking task: the flush goes on saving each
            // tenant's vector index. A fallback save beside it doubled every write and
            // raced it on the same files, so the flush gets the fallback's budget.
            warn!(
                "Database flush still running after {}s; waiting up to {}s more",
                DATABASE_FLUSH_TIMEOUT_SECS, VECTOR_INDEX_SAVE_TIMEOUT_SECS
            );
            flush = await_flush(&mut flush_handle, VECTOR_INDEX_SAVE_TIMEOUT_SECS).await;
        }

        // A successful flush already saved every vector index (flush_storage saves the
        // retriever). Saving again wrote the same 413 MB file a second time on every
        // stop; it is now only the fallback when the flush ended without finishing.
        match flush {
            FlushOutcome::Flushed => info!("Databases flushed successfully"),
            FlushOutcome::StillRunning => {
                error!(
                    "Database flush timed out after {}s; tenants it had not reached repair \
                     their vector index on the next start",
                    DATABASE_FLUSH_TIMEOUT_SECS + VECTOR_INDEX_SAVE_TIMEOUT_SECS
                );
                // The flush still holds the tenants it has not reached, so they are not
                // closed here: they close when it lets go, inside the runtime bound.
                #[cfg(feature = "telemetry")]
                tracing_setup::shutdown_tracing();
                return;
            }
            FlushOutcome::Failed => {
                info!("Persisting vector indices (the flush did not complete)...");
                let manager_for_save = Arc::clone(&manager);
                let save_handle =
                    tokio::task::spawn_blocking(move || manager_for_save.save_all_vector_indices());

                match tokio::time::timeout(
                    std::time::Duration::from_secs(VECTOR_INDEX_SAVE_TIMEOUT_SECS),
                    save_handle,
                )
                .await
                {
                    Ok(Ok(Ok(()))) => info!("Vector indices saved successfully"),
                    Ok(Ok(Err(e))) => error!("Failed to save vector indices: {}", e),
                    Ok(Err(e)) => error!("Save task panicked: {}", e),
                    Err(_) => error!(
                        "Vector index save timed out after {}s",
                        VECTOR_INDEX_SAVE_TIMEOUT_SECS
                    ),
                }
            }
        }

        close_tenants(&manager).await;

        #[cfg(feature = "telemetry")]
        tracing_setup::shutdown_tracing();
    };

    match tokio::time::timeout(
        std::time::Duration::from_secs(GRACEFUL_SHUTDOWN_TIMEOUT_SECS),
        cleanup_future,
    )
    .await
    {
        Ok(()) => info!("Server shutdown complete"),
        Err(_) => {
            error!(
                "Graceful shutdown timed out after {}s; aborting process. \
                 Cleanup tasks did not complete within the deadline, and continuing \
                 risks an indefinite hang. RocksDB WAL may not have been fully flushed.",
                GRACEFUL_SHUTDOWN_TIMEOUT_SECS
            );
            std::process::abort();
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum FlushOutcome {
    Flushed,
    Failed,
    StillRunning,
}

/// Wait up to `secs` for the shutdown flush. The handle stays valid after a timeout,
/// so a second call keeps waiting on the same flush rather than starting another.
async fn await_flush(handle: &mut tokio::task::JoinHandle<Result<()>>, secs: u64) -> FlushOutcome {
    match tokio::time::timeout(std::time::Duration::from_secs(secs), handle).await {
        Ok(Ok(Ok(()))) => FlushOutcome::Flushed,
        Ok(Ok(Err(e))) => {
            error!("Failed to flush databases: {}", e);
            FlushOutcome::Failed
        }
        Ok(Err(e)) => {
            error!("Flush task panicked: {}", e);
            FlushOutcome::Failed
        }
        Err(_) => FlushOutcome::StillRunning,
    }
}

#[cfg(test)]
mod flush_wait_tests {
    use super::{await_flush, FlushOutcome};

    #[tokio::test]
    async fn a_flush_that_outlives_its_wait_is_waited_on_again_not_restarted() {
        let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = std::sync::Arc::clone(&runs);
        let mut handle = tokio::task::spawn_blocking(move || {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(1_500));
            Ok(())
        });

        assert_eq!(
            await_flush(&mut handle, 1).await,
            FlushOutcome::StillRunning
        );
        assert_eq!(await_flush(&mut handle, 5).await, FlushOutcome::Flushed);
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_flush_that_errors_or_panics_is_failed_so_the_fallback_runs() {
        let mut errors = tokio::task::spawn_blocking(|| Err(anyhow::anyhow!("shared db")));
        assert_eq!(await_flush(&mut errors, 5).await, FlushOutcome::Failed);

        let mut panics =
            tokio::task::spawn_blocking(|| -> anyhow::Result<()> { panic!("flush panicked") });
        assert_eq!(await_flush(&mut panics, 5).await, FlushOutcome::Failed);
    }
}

// =============================================================================
// Startup Output
// =============================================================================

fn print_banner() {
    eprintln!();
    eprintln!("  ╔═══════════════════════════════════════════════════╗");
    eprintln!(
        "  ║            🧠 Veld Server v{}",
        env!("VELD_VERSION_FULL")
    );
    eprintln!("  ║       Cognitive Memory for AI Agents              ║");
    eprintln!("  ╚═══════════════════════════════════════════════════╝");
    eprintln!();
}

/// Whether record-level encryption-at-rest is actually wired up: the keystore
/// path is set and an unseal secret (passphrase or KMS wrap key) is available.
/// Mirrors the gate in `memory::storage` and `keystore::SecretCryptor::from_env`.
/// The legacy `VELD_ENCRYPTION_KEY` no longer drives any cipher.
fn encryption_at_rest_configured() -> bool {
    let set = |k: &str| {
        std::env::var(k)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    };
    set("VELD_KEYSTORE_PATH") && (set("VELD_MASTER_PASSPHRASE") || set("VELD_KMS_WRAP_KEY"))
}

fn print_config(config: &ServerConfig) {
    let encryption_enabled = encryption_at_rest_configured();

    eprintln!("  Configuration:");
    eprintln!(
        "     Mode:    {}",
        if config.is_production {
            "PRODUCTION"
        } else {
            "Development"
        }
    );
    eprintln!("     Host:    {}", config.host);
    eprintln!("     Port:    {}", config.port);
    eprintln!("     Storage: {}", config.storage_path.display());
    if config.requested_storage_backend == config.effective_storage_backend {
        eprintln!("     Backend: {}", config.effective_storage_backend);
    } else {
        eprintln!(
            "     Backend: {} requested, {} active",
            config.requested_storage_backend, config.effective_storage_backend
        );
    }
    eprintln!(
        "     Encryption: {}",
        if encryption_enabled {
            "enabled"
        } else {
            "disabled"
        }
    );
    if config.cors.deny_all {
        eprintln!("     CORS:    deny-all (set VELD_CORS_ORIGINS)");
    } else if config.cors.is_restricted() {
        eprintln!("     CORS:    restricted");
    } else {
        eprintln!("     CORS:    permissive");
    }
    if config.rate_limit_per_second > 0 {
        eprintln!(
            "     Rate:    {} req/sec (burst {})",
            config.rate_limit_per_second, config.rate_limit_burst
        );
    } else {
        eprintln!("     Rate:    disabled");
    }
    eprintln!();
}

fn log_production_security_warnings(config: &ServerConfig) {
    if !config.is_production {
        return;
    }

    if !encryption_at_rest_configured() {
        warn!(
            "PRODUCTION WARNING: encryption-at-rest is not configured (set VELD_KEYSTORE_PATH and VELD_MASTER_PASSPHRASE). Memory content will be stored in plaintext at rest."
        );
    }

    if config.rate_limit_per_second == 0 {
        warn!("PRODUCTION WARNING: rate limiting is disabled (VELD_RATE_LIMIT=0).");
    }

    // TLS posture: the plain listener does not terminate TLS. Binding it to a
    // non-local interface in production means the operator must have a
    // TLS-terminating reverse proxy in front (nginx/Caddy/ALB/Cloudflare) —
    // otherwise API keys, memory content, and webhook payloads cross the wire in
    // plaintext. The native alternative is the TLS listener (VELD_TLS_PORT) with
    // the plain listener left on loopback.
    //
    // Operators who have such a proxy can set `VELD_TLS_ACK=true` to silence
    // this warning. Localhost binds never warn because the loopback interface
    // is not a network attacker's vantage point.
    if !crate::config::is_local_bind_host(&config.host) {
        let tls_ack = std::env::var("VELD_TLS_ACK")
            .map(|v| {
                let lower = v.trim().to_ascii_lowercase();
                lower == "true" || lower == "1" || lower == "yes"
            })
            .unwrap_or(false);
        if !tls_ack {
            warn!(
                bind = %config.host,
                "PRODUCTION WARNING: the plain listener does not terminate TLS. Bind host \
                 '{}' is not a loopback interface — API keys and memory content will cross \
                 the wire in plaintext unless a TLS-terminating reverse proxy (nginx/Caddy/\
                 ALB/Cloudflare) is in front of this process. To serve TLS natively, set \
                 VELD_TLS_PORT, VELD_TLS_CERT and VELD_TLS_KEY and keep VELD_HOST on \
                 loopback. Set VELD_TLS_ACK=true to acknowledge and silence this warning.",
                config.host
            );
        }
    }
}

fn print_storage_stats(storage_path: &std::path::Path) {
    if storage_path.exists() {
        let disk_usage = calculate_dir_size(storage_path);
        let user_count = count_user_directories(storage_path);
        eprintln!("  💾 Storage Statistics:");
        eprintln!(
            "     Location:  {}",
            storage_path
                .canonicalize()
                .unwrap_or_else(|_| storage_path.to_path_buf())
                .display()
        );
        eprintln!("     Disk used: {}", format_bytes(disk_usage));
        eprintln!("     Users:     {}", user_count);
        eprintln!();
    } else {
        eprintln!("  💾 Storage: New database (no existing data)");
        eprintln!();
    }
}

/// `tls`: the TLS listener's address and whether it requires a client certificate.
fn print_ready_message(addr: SocketAddr, tls: Option<(SocketAddr, bool)>) {
    use std::io::Write;
    let _ = std::io::stderr().flush();
    eprintln!();
    eprintln!("  🚀 Server ready!");
    eprintln!("     API:       http://{}", addr);
    eprintln!("     Health:    http://{}/health", addr);
    eprintln!("     Stream:    ws://{}/api/stream", addr);
    if let Some((tls_addr, client_auth)) = tls {
        eprintln!(
            "     HTTPS:     https://{}{}",
            tls_addr,
            if client_auth {
                " (client certificate required)"
            } else {
                ""
            }
        );
        info!(addr = %tls_addr, client_auth, "TLS listener ready: https://{}", tls_addr);
    }
    #[cfg(feature = "zenoh")]
    {
        let zenoh_enabled = std::env::var("VELD_ZENOH_ENABLED")
            .map(|v| v == "true" || v == "1")
            .unwrap_or(false);
        if zenoh_enabled {
            let prefix = std::env::var("VELD_ZENOH_PREFIX").unwrap_or_else(|_| "veld".to_string());
            eprintln!(
                "     Zenoh:     {}/*/{{remember,recall,forget,stream,mission}}",
                prefix
            );
            eprintln!("     Fleet:     {}/fleet/*", prefix);
        }
    }
    eprintln!();
    eprintln!("     Tenants:   {}", tenant_isolation_posture());
    eprintln!();
    eprintln!("  Press Ctrl+C to stop");
    eprintln!();
    let _ = std::io::stderr().flush();
}

/// What tenant isolation is ACTUALLY doing in this binary, said out loud at every start.
///
/// Handlers call `resolve_request_user_id`, and a dozen doc comments say it "rejects a `user_id`
/// that does not match the API key's tenant binding". That is true of the source and says nothing
/// about the build: the binding is populated only by `attach_bound_user_to_request`, which is
/// `#[cfg(feature = "multi-tenant")]`, and `multi-tenant` is **not** in `default`. Without it
/// `authenticated_user` is always `None`, `resolve_request_user_id` returns whatever user_id the
/// caller asked for, and the `cross_tenant_rejected` audit warning is unreachable code.
///
/// Found 2026-08-27 by reading the deployed binary rather than the source: `strings` on it has
/// `cross_tenant_rejected` and neither `BOUND_USER_MISMATCH` nor `KeyUserBindings`. A check that is
/// compiled, tested, and fed by nothing reads exactly like a check that works, which is why this
/// line exists instead of another comment.
///
/// Single-tenant is a legitimate deployment and this is not a warning about it. It is a refusal to
/// let the two regimes look identical from outside.
fn tenant_isolation_posture() -> &'static str {
    if cfg!(feature = "multi-tenant") {
        "multi-tenant — API keys are bound to a user_id and a mismatch is refused"
    } else {
        "SINGLE-TENANT BUILD — any valid API key may name any user_id; per-handler \
         tenant binding is compiled but never fed (build with --features multi-tenant to enforce)"
    }
}

#[cfg(test)]
mod tenant_posture_tests {
    use super::tenant_isolation_posture;

    #[test]
    fn the_posture_line_tracks_the_feature_rather_than_asserting_one() {
        let posture = tenant_isolation_posture();

        if cfg!(feature = "multi-tenant") {
            assert!(
                posture.starts_with("multi-tenant"),
                "multi-tenant build must say so, got: {posture}"
            );
        } else {
            // The only failure that matters: a stock build claiming enforcement it does not have.
            assert!(
                posture.contains("SINGLE-TENANT"),
                "a build without the feature must name itself single-tenant, got: {posture}"
            );
            assert!(
                posture.contains("any valid API key may name any user_id"),
                "the consequence must be stated, not implied, got: {posture}"
            );
        }
    }
}

// =============================================================================
// Helper Functions
// =============================================================================

fn calculate_dir_size(path: &std::path::Path) -> u64 {
    let mut total = 0;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                total += calculate_dir_size(&path);
            } else if let Ok(metadata) = entry.metadata() {
                total += metadata.len();
            }
        }
    }
    total
}

fn count_user_directories(path: &std::path::Path) -> usize {
    std::fs::read_dir(path)
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| {
                    let name = e.file_name();
                    let name_str = name.to_string_lossy();
                    e.path().is_dir()
                        && name_str != "audit_logs"
                        && name_str != "backups"
                        && name_str != "feedback"
                        && name_str != "semantic_facts"
                        && name_str != "files"
                        && name_str != "prospective"
                        && name_str != "todos"
                })
                .count()
        })
        .unwrap_or(0)
}

fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} bytes", bytes)
    }
}

/// Gives memories written without a vector their vectors, a batch per tenant per tick, so one
/// embedder call carries many texts and no request waits on the embedder. Tick from
/// VELD_EMBED_QUEUE_INTERVAL_MS (default 250), batch from VELD_EMBED_BATCH (default 64, at
/// most 256). A tick that finds work runs the next at once; an idle one waits the interval.
fn start_embed_queue_drainer(manager: AppState) {
    let interval_ms = std::env::var("VELD_EMBED_QUEUE_INTERVAL_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .unwrap_or(250);
    let batch = std::env::var("VELD_EMBED_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(64)
        .min(256);
    tokio::spawn(async move {
        let idle = std::time::Duration::from_millis(interval_ms);
        loop {
            if shutting_down() {
                return;
            }
            let manager_clone = Arc::clone(&manager);
            let drained =
                match tokio::task::spawn_blocking(move || manager_clone.drain_embed_queues(batch))
                    .await
                {
                    Ok(n) => n,
                    Err(e) => {
                        error!("Embed queue drainer task panicked: {e}");
                        0
                    }
                };
            if drained == 0 {
                tokio::time::sleep(idle).await;
            }
        }
    });
}

/// Gives backlogged memories their vectors once the embedder answers again. Interval from
/// VELD_EMBED_BACKLOG_INTERVAL_SECS (default 60; 0 disables), batch from
/// VELD_EMBED_BACKLOG_BATCH (default 50). Every tenth tick reconciles the backlog against the
/// store and the index first, so a memory whose failure was never recorded is still found.
fn start_embedding_backlog_drainer(manager: AppState) {
    let interval_secs = std::env::var("VELD_EMBED_BACKLOG_INTERVAL_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(60);
    if interval_secs == 0 {
        info!("Embedding backlog drainer disabled (VELD_EMBED_BACKLOG_INTERVAL_SECS=0)");
        return;
    }
    let batch = std::env::var("VELD_EMBED_BACKLOG_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(50);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(interval_secs));
        interval.tick().await;
        let mut tick: u64 = 0;
        loop {
            interval.tick().await;
            tick += 1;
            let reconcile = tick % 10 == 1;
            let manager_clone = Arc::clone(&manager);
            match tokio::task::spawn_blocking(move || {
                manager_clone.drain_embedding_backlogs(batch, reconcile)
            })
            .await
            {
                Ok(results) => {
                    for (user, result) in results {
                        match result {
                            Ok(report) => {
                                if report.drained > 0 {
                                    crate::metrics::EMBEDDING_BACKLOG_DRAINED_TOTAL
                                        .inc_by(report.drained as u64);
                                }
                                if report.attempted > 0 {
                                    info!(
                                        user = %user,
                                        drained = report.drained,
                                        failed = report.failed,
                                        remaining = report.remaining,
                                        stopped = report.stopped.as_deref().unwrap_or(""),
                                        "Embedding backlog drain"
                                    );
                                }
                            }
                            Err(e) => error!(user = %user, "Embedding backlog drain failed: {e}"),
                        }
                    }
                }
                Err(e) => error!("Embedding backlog drainer task panicked: {e}"),
            }
        }
    });
}
