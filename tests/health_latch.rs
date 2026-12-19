//! The health endpoint must FAIL when a store is latched.
//!
//! This lives in its own integration-test binary on purpose. The write latch is
//! a process-global (`veld::storage::write_latch::global()`), so a test that
//! latches it would be visible to every other test in the same binary. A
//! separate binary is a separate process, so the latch this test raises cannot
//! make another test's `/health` answer 503.
//!
//! The regression: `/health` used to answer HTTP 200 with `"status": "degraded"`
//! in the body. A Kubernetes probe or a load balancer reads the status code, so
//! a node whose writes were all failing still looked healthy.

use std::sync::{Arc, Once};

use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
    Router,
};
use http_body_util::BodyExt;
use tempfile::TempDir;
use tower::ServiceExt;

use veld::{
    config::ServerConfig,
    handlers::{build_probe_routes, build_public_routes, MultiUserMemoryManager},
};

const TEST_KEY: &str = "health-latch-test-key";
static ENV_INIT: Once = Once::new();

fn init_env() {
    ENV_INIT.call_once(|| {
        // SAFETY: called once before any parallel tests start.
        unsafe {
            std::env::set_var("VELD_API_KEYS", TEST_KEY);
            std::env::set_var("VELD_LAZY_CROSS_ENCODER", "1");
        }
    });
}

struct Harness {
    mgr: Arc<MultiUserMemoryManager>,
    _dir: TempDir,
}

impl Harness {
    fn new() -> Self {
        init_env();
        let dir = TempDir::new().expect("create temp dir");
        let cfg = ServerConfig {
            storage_path: dir.path().to_path_buf(),
            backup_enabled: false,
            ..ServerConfig::default()
        };
        let mgr = MultiUserMemoryManager::new(dir.path().to_path_buf(), cfg)
            .expect("create MultiUserMemoryManager");
        Self {
            mgr: Arc::new(mgr),
            _dir: dir,
        }
    }

    fn app(&self) -> Router {
        let probes = build_probe_routes(self.mgr.clone());
        let public = build_public_routes(self.mgr.clone(), false);
        Router::new().merge(probes).merge(public)
    }
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(uri)
        .header("x-api-key", TEST_KEY)
        .body(Body::empty())
        .unwrap()
}

async fn status_of(app: Router, req: Request<Body>) -> (StatusCode, serde_json::Value) {
    let response = app.oneshot(req).await.expect("router responds");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, body)
}

/// The verbatim production message the latch classifies. Pinned so this test
/// fails if the classifier changes shape, rather than silently passing because
/// the latch stopped recognising the error.
const PRODUCTION_MESSAGE: &str =
    "IO error: No space left on device: While open a file for appending: /store/000585.log";

#[tokio::test]
async fn a_latched_store_makes_health_answer_503() {
    let h = Harness::new();
    let app = h.app();

    // Arrange: a healthy process.
    let (status, body) = status_of(app.clone(), get("/health")).await;
    assert_eq!(status, StatusCode::OK, "baseline: {body}");
    assert_eq!(body["status"], "healthy", "baseline: {body}");

    // Act: a store's writes start failing with a full disk.
    let latch = veld::storage::write_latch::global();
    let store = h._dir.path().join("users/tenant-a/storage");
    latch.note_write_error(&store, &anyhow::anyhow!("{PRODUCTION_MESSAGE}"));

    // Assert: the health endpoint fails, and says why.
    let (status, body) = status_of(app.clone(), get("/health")).await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "a latched store must fail /health, not report itself in the body: {body}"
    );
    assert_eq!(body["status"], "degraded", "{body}");
    let reported = body["write_latch"]
        .as_array()
        .expect("write_latch is an array");
    assert_eq!(reported.len(), 1, "{body}");
    assert_eq!(
        reported[0]["condition"], "no_space_left_on_device",
        "{body}"
    );

    // Liveness is a different question: the process is alive and answering.
    let (live_status, live_body) = status_of(app.clone(), get("/health/live")).await;
    assert_eq!(
        live_status,
        StatusCode::OK,
        "liveness must not fail on a latched store: {live_body}"
    );
    assert_eq!(live_body["status"], "alive", "{live_body}");

    // Act: the store recovers.
    latch.note_write_ok(&store);

    // Assert: health returns.
    let (status, body) = status_of(app, get("/health")).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "a recovered store must restore health: {body}"
    );
    assert_eq!(body["status"], "healthy", "{body}");
}
