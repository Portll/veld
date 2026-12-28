//! HTTP-backed embedding client for OpenAI-compatible embedding APIs.
//!
//! Supports any host declared in `manifests/llm-hosts.json` implementing the
//! `/v1/embeddings` endpoint: LM Studio (:1234), `llama-server --embedding`
//! (:8080), llamafile, LocalAI, vLLM. Eligible as the PRIMARY embedder (see
//! `MemorySystem` construction) when no local ONNX model is present or when
//! `VELD_EMBEDDER=http` / a URL asks for it; otherwise the secondary slot.
//!
//! Configuration via environment variables:
//! - VELD_EMBEDDING_API_URL: Base URL (default: http://127.0.0.1:1234)
//! - VELD_EMBEDDING_API_MODEL: Model name (default: text-embedding-nomic-embed-text-v1.5)
//! - VELD_EMBEDDING_API_KEY: Optional API key (default: none)
//! - VELD_EMBEDDING_API_TIMEOUT_MS: per-request timeout (default: 30000 — a cold
//!   model load on LM Studio's JIT path is the slow case, not the embed itself)
//! - VELD_EMBEDDING_API_TASK_PREFIXES: 1/0 to force the model's task prefixes on or off
//!   (default: on for nomic, whose `search_document: ` / `search_query: ` pair it silently
//!   degrades without, and for NV-Embed, whose queries carry an `Instruct: …\nQuery: ` line)
//! - VELD_EMBEDDING_API_MAX_TOKENS: the model's input window in tokens (default: 2048 for
//!   nomic and NV-Embed, 8192 for bge-m3, none for other models). A text longer than the window is embedded
//!   in pieces and given the mean of their vectors, because the server would otherwise keep
//!   only its opening; LM Studio does so silently.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::chunking::{chunk_text, ChunkConfig};
use super::Embedder;

const DEFAULT_BASE_URL: &str = "http://127.0.0.1:1234";
const DEFAULT_MODEL: &str = "text-embedding-nomic-embed-text-v1.5";
const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const AVAILABILITY_CACHE_TTL: Duration = Duration::from_secs(30);
/// The text a model was trained to see before a document and before a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TaskPrefixes {
    document: &'static str,
    query: &'static str,
}

/// nomic-embed-text is asymmetric: the same prefixes its ONNX path uses (`nomic.rs`).
const NOMIC_PREFIXES: TaskPrefixes = TaskPrefixes {
    document: "search_document: ",
    query: "search_query: ",
};

/// NV-Embed-v2 instructs only the query; `nvembed-server.py` splits this line off and passes it
/// as the instruction, which the model masks out of pooling.
const NV_EMBED_PREFIXES: TaskPrefixes = TaskPrefixes {
    document: "",
    query: "Instruct: Given a question, retrieve passages that answer the question\nQuery: ",
};

fn is_nv_embed(model: &str) -> bool {
    model.contains("nv-embed") || model.contains("nvembed")
}

fn model_prefixes(model: &str) -> Option<TaskPrefixes> {
    let model = model.to_ascii_lowercase();
    if model.contains("nomic") {
        Some(NOMIC_PREFIXES)
    } else if is_nv_embed(&model) {
        Some(NV_EMBED_PREFIXES)
    } else {
        None
    }
}

/// Whether a model wants task prefixes, judged from its name.
pub fn default_task_prefixes(model: &str) -> bool {
    model_prefixes(model).is_some()
}

fn with_prefix<'a>(prefix: &str, text: &'a str) -> std::borrow::Cow<'a, str> {
    if prefix.is_empty() || text.starts_with(prefix) {
        std::borrow::Cow::Borrowed(text)
    } else {
        std::borrow::Cow::Owned(format!("{prefix}{text}"))
    }
}

/// The input window a model was trained on, judged from its name: nomic-embed-text v1.5 was
/// trained at 2048 tokens and degrades past it even where a server accepts more; bge-m3 at 8192.
/// NV-Embed-v2 takes 32k, but its sidecar truncates at NVEMBED_MAX_TOKENS (2048), so a longer
/// text has to be windowed here or its tail is silently dropped.
pub fn default_max_tokens(model: &str) -> Option<usize> {
    let model = model.to_ascii_lowercase();
    if model.contains("nomic") || is_nv_embed(&model) {
        Some(2048)
    } else if model.contains("bge-m3") {
        Some(8192)
    } else {
        None
    }
}

/// Room left in the window for the special tokens a server adds and for a task prefix.
const WINDOW_MARGIN: usize = 8;
/// Bytes per token assumed where the server cannot count: this store's densest text (paths,
/// SHAs, JSON) runs under 2 characters per token (`chunking.rs`), so 2 never overruns.
const BYTES_PER_TOKEN_FLOOR: usize = 2;
/// How many times a piece that still does not fit is split again before it is sent as it is.
const MAX_SPLIT_DEPTH: usize = 4;

/// The mean of unit-length vectors, scaled to unit length.
fn mean_normalised(vectors: &[Vec<f32>]) -> Vec<f32> {
    let width = vectors.first().map_or(0, Vec::len);
    let mut sum = vec![0f32; width];
    for v in vectors {
        let norm = v
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(f32::EPSILON);
        for (s, x) in sum.iter_mut().zip(v) {
            *s += x / norm;
        }
    }
    let norm = sum
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt()
        .max(f32::EPSILON);
    sum.iter().map(|x| x / norm).collect()
}

/// `text` cut on `chunk_text`'s boundaries into pieces that each pass `fits`, a piece that does
/// not being cut again at half the size, up to `MAX_SPLIT_DEPTH` times.
fn pieces(text: &str, piece_bytes: usize, fits: &dyn Fn(&str) -> bool) -> Vec<String> {
    fn split(
        text: &str,
        size: usize,
        depth: usize,
        fits: &dyn Fn(&str) -> bool,
        out: &mut Vec<String>,
    ) {
        let config = ChunkConfig {
            chunk_size: size,
            overlap: size / 8,
            min_chunk_size: size / 4,
        };
        for chunk in chunk_text(text, &config).chunks {
            if depth < MAX_SPLIT_DEPTH && size > 64 && !fits(&chunk) {
                split(&chunk, size / 2, depth + 1, fits, out);
            } else {
                out.push(chunk);
            }
        }
    }
    let mut out = Vec::new();
    split(text, piece_bytes.max(64), 0, fits, &mut out);
    out
}

/// Configuration for HTTP embedding API
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HttpEmbedderConfig {
    /// Base URL of the embedding API
    pub base_url: String,
    /// Model name to pass in the request
    pub model: String,
    /// Optional API key
    pub api_key: Option<String>,
    /// Request timeout in milliseconds
    pub timeout_ms: u64,
    /// Prepend the model's document and query task prefixes.
    pub task_prefixes: bool,
    /// The model's input window in tokens; a longer text is embedded in pieces. None: no limit.
    pub max_input_tokens: Option<usize>,
    /// A second host asked the same question when the primary does not answer
    /// (VELD_EMBEDDING_API_FALLBACK_URL). Same model, same key; the embedder's id stays the primary's.
    pub fallback_url: Option<String>,
}

impl Default for HttpEmbedderConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl HttpEmbedderConfig {
    /// Create configuration from environment variables
    pub fn from_env() -> Self {
        // An insecure plain-http override to a non-localhost host is rejected
        // (fall back to the localhost default) because the embedder POSTs user
        // text to that URL. Opt back in with VELD_ALLOW_INSECURE_REMOTE_EMBEDDER=true;
        // VELD_ENFORCE_HTTPS governs the integration tokens, not this switch.
        let mut base_url = std::env::var("VELD_EMBEDDING_API_URL")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        if crate::integrations::is_insecure_remote_url(&base_url)
            && !std::env::var("VELD_ALLOW_INSECURE_REMOTE_EMBEDDER")
                .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
                .unwrap_or(false)
        {
            tracing::warn!(
                "VELD_EMBEDDING_API_URL points to insecure remote HTTP; using localhost default. \
                 Set VELD_ALLOW_INSECURE_REMOTE_EMBEDDER=true to override."
            );
            base_url = DEFAULT_BASE_URL.to_string();
        }
        let model = std::env::var("VELD_EMBEDDING_API_MODEL")
            .ok()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let task_prefixes = std::env::var("VELD_EMBEDDING_API_TASK_PREFIXES")
            .ok()
            .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
            .unwrap_or_else(|| default_task_prefixes(&model));
        let max_input_tokens = Self::max_tokens_env().unwrap_or_else(|| default_max_tokens(&model));
        Self {
            base_url,
            model,
            api_key: std::env::var("VELD_EMBEDDING_API_KEY").ok(),
            timeout_ms: std::env::var("VELD_EMBEDDING_API_TIMEOUT_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(DEFAULT_TIMEOUT_MS),
            task_prefixes,
            max_input_tokens,
            fallback_url: std::env::var("VELD_EMBEDDING_API_FALLBACK_URL")
                .ok()
                .map(|u| u.trim_end_matches('/').to_string())
                .filter(|u| !u.is_empty()),
        }
    }

    /// `VELD_EMBEDDING_API_MAX_TOKENS` when set: a count, or 0 for no limit.
    fn max_tokens_env() -> Option<Option<usize>> {
        let n: usize = std::env::var("VELD_EMBEDDING_API_MAX_TOKENS")
            .ok()?
            .trim()
            .parse()
            .ok()?;
        Some((n > 0).then_some(n))
    }

    /// Configuration from a canonical id, `<base_url>` or `<base_url>#<model>` — the form
    /// [`HttpEmbedder::id`] emits and `load_embedder_by_id` accepts. Everything not in the id
    /// comes from the environment. The model part re-derives `task_prefixes` unless the env
    /// forced it, so an id naming a nomic model gets nomic's prefixes.
    pub fn from_id(id: &str) -> Self {
        let env = Self::from_env();
        let mut cfg = env.clone();
        let (url, model) = match id.split_once('#') {
            Some((u, m)) if !m.is_empty() => (u, Some(m)),
            _ => (id, None),
        };
        cfg.base_url = url.trim_end_matches('/').to_string();
        if let Some(m) = model {
            cfg.model = m.to_string();
            if std::env::var("VELD_EMBEDDING_API_TASK_PREFIXES").is_err() {
                cfg.task_prefixes = default_task_prefixes(&cfg.model);
            }
            if Self::max_tokens_env().is_none() {
                cfg.max_input_tokens = default_max_tokens(&cfg.model);
            }
        }
        // The fallback serves the environment's model: behind another endpoint or model it
        // would answer in a different space.
        if cfg.base_url != env.base_url || cfg.model != env.model {
            cfg.fallback_url = None;
        }
        cfg
    }
}

/// OpenAI-compatible embedding request
#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a str,
}

/// OpenAI-compatible embedding response
#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
}

/// HTTP-backed embedder using OpenAI-compatible /v1/embeddings endpoint.
///
/// Connects to any declared OpenAI-compatible server — see `crate::llm_hosts`.
/// Falls back gracefully if server is unreachable.
pub struct HttpEmbedder {
    config: HttpEmbedderConfig,
    client: ureq::Agent,
    /// `<base_url>#<model>`: the URL alone is not an identity — one server can serve
    /// several models at one dimension, which is exactly the swap the corpus marker
    /// (`retrieval.rs`) exists to catch and could not with a URL-only id.
    canonical_id: String,
    /// Cached dimension from first successful call
    cached_dimension: std::sync::OnceLock<usize>,
    availability_cache: Mutex<Option<(Instant, bool)>>,
    /// Whether the server answers `POST /tokenize` (llama-server does, LM Studio does not),
    /// learned on the first text long enough to need counting.
    tokenizes: std::sync::OnceLock<bool>,
}

/// llama-server's `/tokenize` request and response.
#[derive(Serialize)]
struct TokenizeRequest<'a> {
    content: &'a str,
}

#[derive(Deserialize)]
struct TokenizeResponse {
    tokens: Vec<serde_json::Value>,
}

/// What `GET /v1/models` lists (OpenAI shape).
#[derive(Deserialize)]
struct ModelList {
    data: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
}

impl HttpEmbedder {
    /// Create a new HTTP embedder.
    pub fn new(config: HttpEmbedderConfig) -> Self {
        let client: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_millis(config.timeout_ms)))
            .build()
            .into();

        let canonical_id = format!("{}#{}", config.base_url.trim_end_matches('/'), config.model);
        Self {
            config,
            client,
            canonical_id,
            cached_dimension: std::sync::OnceLock::new(),
            availability_cache: Mutex::new(None),
            tokenizes: std::sync::OnceLock::new(),
        }
    }

    /// The server's token count for `text`, or None where it cannot count.
    fn count_tokens(&self, text: &str) -> Option<usize> {
        if self.tokenizes.get() == Some(&false) {
            return None;
        }
        let mut builder = self
            .client
            .post(&format!("{}/tokenize", self.config.base_url));
        if let Some(ref key) = self.config.api_key {
            builder = builder.header("Authorization", &format!("Bearer {key}"));
        }
        match builder.send_json(&TokenizeRequest { content: text }) {
            Ok(resp) => {
                let counted = resp
                    .into_body()
                    .read_json::<TokenizeResponse>()
                    .ok()
                    .map(|r| r.tokens.len());
                let _ = self.tokenizes.set(counted.is_some());
                counted
            }
            // A server without the endpoint says so; anything else may pass, and is not remembered.
            Err(ureq::Error::StatusCode(404 | 405 | 501)) => {
                let _ = self.tokenizes.set(false);
                None
            }
            Err(_) => None,
        }
    }

    /// Whether `sent`, the text as it goes to the server, fits the model's window. A text with
    /// fewer bytes than the window always fits, since every token covers at least one byte.
    fn fits(&self, sent: &str) -> bool {
        let Some(window) = self.config.max_input_tokens else {
            return true;
        };
        let room = window.saturating_sub(WINDOW_MARGIN);
        if sent.len() <= room {
            return true;
        }
        match self.count_tokens(sent) {
            Some(n) => n <= room,
            None => sent.len() / BYTES_PER_TOKEN_FLOOR <= room,
        }
    }

    /// `text` embedded with `prefixed` applied: whole when it fits the window, otherwise as the
    /// mean of pieces that each fit.
    fn encode_windowed(&self, text: &str, prefixed: impl Fn(&str) -> String) -> Result<Vec<f32>> {
        let sent = prefixed(text);
        if self.fits(&sent) {
            return self.encode_http(&sent);
        }
        let room = self
            .config
            .max_input_tokens
            .unwrap_or(usize::MAX)
            .saturating_sub(WINDOW_MARGIN);
        let split = pieces(text, room.saturating_mul(BYTES_PER_TOKEN_FLOOR), &|p| {
            self.fits(&prefixed(p))
        });
        tracing::debug!(
            "embedding {} bytes in {} pieces: longer than the {}-token window",
            text.len(),
            split.len(),
            room + WINDOW_MARGIN
        );
        let vectors = split
            .iter()
            .map(|p| self.encode_http(&prefixed(p)))
            .collect::<Result<Vec<_>>>()?;
        Ok(mean_normalised(&vectors))
    }

    pub fn base_url(&self) -> &str {
        &self.config.base_url
    }

    /// The prefixes in force: the model's own, or nomic's for an unknown model the env forced on.
    fn prefixes(&self) -> Option<TaskPrefixes> {
        self.config
            .task_prefixes
            .then(|| model_prefixes(&self.config.model).unwrap_or(NOMIC_PREFIXES))
    }

    /// The text actually sent for a DOCUMENT (stored content).
    fn document_text<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        with_prefix(self.prefixes().map_or("", |p| p.document), text)
    }

    /// The text actually sent for a QUERY (retrieval side).
    fn query_text<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        with_prefix(self.prefixes().map_or("", |p| p.query), text)
    }

    /// Prove the endpoint can serve THIS model, and learn the dimension, before anything is
    /// indexed against it. Two checks: `/v1/models` must list the model when the server
    /// offers a listing (a server that lists other models and not this one would otherwise
    /// answer the embed with whatever it loads by default), then one real embed returns the
    /// vector whose length becomes the reported dimension. Sends one short fixed string.
    pub fn probe(&self) -> Result<usize> {
        let models_url = format!("{}/v1/models", self.config.base_url);
        let mut builder = self.client.get(&models_url);
        if let Some(ref key) = self.config.api_key {
            builder = builder.header("Authorization", &format!("Bearer {key}"));
        }
        match builder.call() {
            Ok(resp) => {
                if let Ok(list) = resp.into_body().read_json::<ModelList>() {
                    if !list.data.iter().any(|m| m.id == self.config.model) {
                        let seen: Vec<&str> = list.data.iter().map(|m| m.id.as_str()).collect();
                        anyhow::bail!(
                            "{} does not list model {:?} (it lists {:?})",
                            models_url,
                            self.config.model,
                            seen
                        );
                    }
                }
            }
            Err(e) => anyhow::bail!("{models_url} unreachable: {e}"),
        }
        let v = self
            .encode_http(&self.document_text("veld embedder probe"))
            .with_context(|| {
                format!(
                    "{}/v1/embeddings with model {:?}",
                    self.config.base_url, self.config.model
                )
            })?;
        if v.is_empty() {
            anyhow::bail!(
                "{} returned an empty vector for model {:?}",
                self.config.base_url,
                self.config.model
            );
        }
        let _ = self.cached_dimension.set(v.len());
        Ok(v.len())
    }

    /// Check if the embedding server is reachable without sending billable text.
    pub fn is_available(&self) -> bool {
        if let Some((checked_at, available)) = *self.availability_cache.lock().unwrap() {
            if checked_at.elapsed() < AVAILABILITY_CACHE_TTL {
                return available;
            }
        }

        let mut builder = self.client.head(&self.config.base_url);
        if let Some(ref key) = self.config.api_key {
            builder = builder.header("Authorization", &format!("Bearer {key}"));
        }
        let available = builder.call().is_ok();
        *self.availability_cache.lock().unwrap() = Some((Instant::now(), available));
        available
    }

    /// POST /v1/embeddings to `base_url`; a transport failure is distinguished from a bad body.
    fn post_embeddings<T: Serialize>(&self, base_url: &str, req: &T) -> Result<EmbeddingResponse> {
        let url = format!("{base_url}/v1/embeddings");
        let mut builder = self.client.post(&url);
        if let Some(ref key) = self.config.api_key {
            builder = builder.header("Authorization", &format!("Bearer {key}"));
        }
        let resp = builder
            .send_json(req)
            .with_context(|| format!("HTTP embedding request to {base_url} failed"))?;
        resp.into_body()
            .read_json()
            .context("Failed to parse embedding response")
    }

    /// The primary first; when it does not answer and a fallback is configured, the fallback.
    fn post_embeddings_with_fallback<T: Serialize>(&self, req: &T) -> Result<EmbeddingResponse> {
        match self.post_embeddings(&self.config.base_url, req) {
            Ok(resp) => Ok(resp),
            Err(primary_err) => {
                let Some(fallback) = self.config.fallback_url.as_deref() else {
                    return Err(primary_err);
                };
                tracing::warn!(
                    primary = %self.config.base_url,
                    fallback = %fallback,
                    "embedder: primary failed ({primary_err:#}); asking the fallback"
                );
                let resp = self
                    .post_embeddings(fallback, req)
                    .with_context(|| format!("fallback after primary failure: {primary_err:#}"))?;
                crate::metrics::EMBEDDING_FALLBACK_TOTAL.inc();
                Ok(resp)
            }
        }
    }

    /// Encode a single text via the HTTP API.
    fn encode_http(&self, text: &str) -> Result<Vec<f32>> {
        let req = EmbeddingRequest {
            model: &self.config.model,
            input: text,
        };
        let parsed = self.post_embeddings_with_fallback(&req)?;
        parsed
            .data
            .into_iter()
            .next()
            .map(|d| d.embedding)
            .context("Empty embedding response")
    }
}

impl Embedder for HttpEmbedder {
    // `<base_url>#<model>` — `load_embedder_by_id` dispatches on the `http://`/`https://`
    // prefix and `HttpEmbedderConfig::from_id` splits the model back out.
    fn id(&self) -> &str {
        &self.canonical_id
    }

    fn model_id(&self) -> &str {
        &self.config.model
    }

    /// Document side: the model's document prefix when it wants one.
    fn encode(&self, text: &str) -> Result<Vec<f32>> {
        let embedding = self.encode_windowed(text, |t| self.document_text(t).into_owned())?;
        // Cache the dimension on first successful call
        let _ = self.cached_dimension.set(embedding.len());
        Ok(embedding)
    }

    /// Query side: the model's query prefix when it wants one.
    fn encode_for_query(&self, text: &str) -> Result<Vec<f32>> {
        let embedding = self.encode_windowed(text, |t| self.query_text(t).into_owned())?;
        let _ = self.cached_dimension.set(embedding.len());
        Ok(embedding)
    }

    /// Measured by `probe()` or the first successful call; 768 (nomic's width) until then.
    fn dimension(&self) -> usize {
        *self.cached_dimension.get().unwrap_or(&768)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_remote_embedder_opt_in_does_not_depend_on_enforce_https() {
        const REMOTE: &str = "http://gpu-box.invalid:1234";
        let opted_in = crate::integrations::with_override_env(
            None,
            &[
                ("VELD_EMBEDDING_API_URL", REMOTE),
                ("VELD_ALLOW_INSECURE_REMOTE_EMBEDDER", "true"),
            ],
            HttpEmbedderConfig::from_env,
        );
        assert_eq!(opted_in.base_url, REMOTE);

        let refused = crate::integrations::with_override_env(
            Some("false"),
            &[("VELD_EMBEDDING_API_URL", REMOTE)],
            HttpEmbedderConfig::from_env,
        );
        assert_eq!(refused.base_url, DEFAULT_BASE_URL);
    }

    #[test]
    fn an_id_keeps_the_fallback_only_for_the_environment_model() {
        let (same, other_url, other_model) = crate::integrations::with_override_env(
            None,
            &[
                ("VELD_EMBEDDING_API_URL", "http://127.0.0.1:8095"),
                ("VELD_EMBEDDING_API_MODEL", "nomic-embed-text-v1.5"),
                ("VELD_EMBEDDING_API_FALLBACK_URL", "http://127.0.0.1:1234"),
            ],
            || {
                (
                    HttpEmbedderConfig::from_id("http://127.0.0.1:8095#nomic-embed-text-v1.5"),
                    HttpEmbedderConfig::from_id("http://127.0.0.1:8096#nomic-embed-text-v1.5"),
                    HttpEmbedderConfig::from_id("http://127.0.0.1:8095#nv-embed-v2"),
                )
            },
        );
        assert_eq!(same.fallback_url.as_deref(), Some("http://127.0.0.1:1234"));
        assert_eq!(other_url.fallback_url, None);
        assert_eq!(other_model.fallback_url, None);
        assert_eq!(other_model.model, "nv-embed-v2");
    }

    fn cfg(model: &str) -> HttpEmbedderConfig {
        HttpEmbedderConfig {
            base_url: "http://localhost:9".into(), // unreachable
            model: model.into(),
            api_key: None,
            timeout_ms: 100,
            task_prefixes: default_task_prefixes(model),
            max_input_tokens: default_max_tokens(model),
            fallback_url: None,
        }
    }

    #[test]
    fn the_window_follows_the_model() {
        assert_eq!(
            default_max_tokens("text-embedding-nomic-embed-text-v1.5"),
            Some(2048)
        );
        assert_eq!(default_max_tokens("bge-m3"), Some(8192));
        assert_eq!(default_max_tokens("some-other-model"), None);
    }

    #[test]
    fn the_mean_of_pieces_is_unit_length_and_between_them() {
        let m = mean_normalised(&[vec![2.0, 0.0], vec![0.0, 3.0]]);
        assert!((m.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((m[0] - m[1]).abs() < 1e-6, "{m:?}");
    }

    /// Each piece fits, and together they reach from the text's start to its end.
    #[test]
    fn pieces_each_fit_and_cover_the_text() {
        let text: String = (0..3000).map(|i| format!("w{i} ")).collect();
        let fits = |p: &str| p.split_whitespace().count() <= 300;
        let split = pieces(&text, 4000, &fits);
        assert!(split.len() > 1);
        assert!(split.iter().all(|p| fits(p)), "a piece over the window");
        assert!(split.first().unwrap().starts_with("w0 "));
        assert!(split.last().unwrap().trim_end().ends_with("w2999"));
    }

    /// A text with fewer bytes than the window fits without asking the server; past that, a
    /// server that cannot count leaves the 2-bytes-per-token floor to decide.
    #[test]
    fn fits_counts_only_what_could_overrun() {
        let e = HttpEmbedder::new(cfg("text-embedding-nomic-embed-text-v1.5"));
        assert!(e.fits(&"a".repeat(2000)));
        assert!(
            e.fits(&"a ".repeat(1500)),
            "3000 bytes is at most 1500 tokens"
        );
        assert!(!e.fits(&"a ".repeat(3000)), "6000 bytes may be 3000 tokens");
        let unlimited = HttpEmbedder::new(cfg("some-other-model"));
        assert!(unlimited.fits(&"a ".repeat(100_000)));
    }

    #[test]
    fn test_config_defaults() {
        let config =
            crate::integrations::with_override_env(None, &[], HttpEmbedderConfig::from_env);
        assert!(config.base_url.contains("127.0.0.1"));
        assert!(config.model.contains("nomic"));
        assert!(
            config.task_prefixes,
            "a nomic model gets its task prefixes by default"
        );
    }

    #[test]
    fn test_dimension_default() {
        assert_eq!(HttpEmbedder::new(cfg("test")).dimension(), 768);
    }

    /// The identity carries the model: one server can serve two models at one width, and
    /// the corpus marker keys on this string.
    #[test]
    fn id_names_url_and_model_and_round_trips_through_from_id() {
        let e = HttpEmbedder::new(cfg("text-embedding-nomic-embed-text-v1.5"));
        assert_eq!(
            e.id(),
            "http://localhost:9#text-embedding-nomic-embed-text-v1.5"
        );
        let back = HttpEmbedderConfig::from_id(e.id());
        assert_eq!(back.base_url, "http://localhost:9");
        assert_eq!(back.model, "text-embedding-nomic-embed-text-v1.5");
        assert!(back.task_prefixes);
        let bare = HttpEmbedderConfig::from_id("http://localhost:8080/");
        assert_eq!(bare.base_url, "http://localhost:8080");
    }

    /// nomic silently degrades without its task prefixes; a non-nomic model must not get them.
    #[test]
    fn task_prefixes_follow_the_model_and_are_not_doubled() {
        let nomic = HttpEmbedder::new(cfg("text-embedding-nomic-embed-text-v1.5"));
        assert_eq!(nomic.document_text("hello"), "search_document: hello");
        assert_eq!(nomic.query_text("hello"), "search_query: hello");
        assert_eq!(
            nomic.document_text("search_document: hello"),
            "search_document: hello"
        );

        let other = HttpEmbedder::new(cfg("bge-m3"));
        assert_eq!(other.document_text("hello"), "hello");
        assert_eq!(other.query_text("hello"), "hello");
    }

    /// NV-Embed-v2 instructs the query and leaves documents bare, and windows at the sidecar's cap.
    #[test]
    fn nv_embed_instructs_only_the_query() {
        let nv = HttpEmbedder::new(cfg("nv-embed-v2"));
        assert_eq!(nv.document_text("hello"), "hello");
        let query = nv.query_text("hello");
        assert!(query.starts_with("Instruct: "), "{query}");
        assert!(query.ends_with("\nQuery: hello"), "{query}");
        assert_eq!(nv.query_text(&query), query);
        assert_eq!(default_max_tokens("nvidia/NV-Embed-v2"), Some(2048));
        let back = HttpEmbedderConfig::from_id("http://127.0.0.1:8096#nv-embed-v2");
        assert!(back.task_prefixes);
        assert_eq!(back.max_input_tokens, Some(2048));
    }

    /// An unreachable endpoint fails the probe with the URL in the error, never a guess.
    #[test]
    fn probe_refuses_an_unreachable_endpoint() {
        let e = HttpEmbedder::new(cfg("test"));
        let err = e.probe().unwrap_err().to_string();
        assert!(err.contains("localhost:9"), "{err}");
    }
}
