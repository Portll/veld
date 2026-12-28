# Deploying veld

Veld is a single binary. Deployment is "put the binary somewhere and run it
as a service."

> **⚠️ Production readiness**
>
> `v0.7.6-unstable` is not yet production-hardened. For desktop/developer use
> the current branch works well; for production multi-tenant deployment, wait
> for the v0.9 release. See [PROGRESS.md](https://github.com/Portll/veld/blob/main/PROGRESS.md)
> for status.

## Local desktop

The simplest deployment: a launchd/systemd/service unit that runs
`veld server` (the HTTP daemon) in the background. Note: `veld serve` is
the MCP stdio transport — different command.

| Platform | Approach |
|---|---|
| Linux | Systemd user unit (see `packaging/linux/veld.service`) |
| macOS | launchd agent (see `packaging/macos/net.portll.veld.plist`) |
| Windows | NSSM-managed service (`packaging/windows/install-service.ps1`) |

Each platform's packaging directory has the artifact and an install script.

## Docker

Pre-built image:

```sh
docker run -d \
  --name veld \
  -p 3030:3030 \
  -v veld_data:/data \
  ghcr.io/portll/veld
```

Data persists in the named volume. Config via env vars (`VELD_*` —
see [Configuration reference](../reference/config.md)).

## Cloud / multi-node

For multi-node deployments (rare for veld since it's edge-first), enable the
`telemetry` feature for distributed tracing:

```sh
cargo build --release --features telemetry
```

This pulls in OpenTelemetry exporters (~200 additional crates). Configure
via `OTEL_*` env vars.

For multi-tenant collective learning, enable `multi-tenant`:

```sh
cargo build --release --features multi-tenant
```

See [Multi-tenant](multi-tenant.md) for the operational model.

## Embedding backend

Veld picks its PRIMARY embedder at startup, in this order, and reports the choice on
`GET /health` as `embedder` (`id`, `model`, `dimension`, `kind`, `reason`):

1. `VELD_EMBEDDER`, when set: `nomic` (local ONNX), `minilm` (local ONNX),
   `arctic-embed-xs` (local ONNX), `http` (the endpoint below), or an
   `http(s)://host:port[#model]` URL. An explicit choice that cannot be honoured fails
   startup with the endpoint named; it never falls back. `arctic-embed-xs` is reached only
   this way, never by the automatic steps below.
2. Nomic-embed-text-v1.5 ONNX (768d) when its model files are present
   (`VELD_AUTO_DOWNLOAD_MODELS=true` fetches them).
3. The OpenAI-compatible HTTP endpoint, when it answers a probe for the configured
   model. This is the same nomic model served by a process that already holds it.
4. MiniLM-L6 ONNX (384d). With no model files at all veld refuses to start rather than
   run on hash vectors (`VELD_ALLOW_SIMPLIFIED_EMBEDDINGS=1` overrides, for tests only).

The local ONNX embedders are downloaded from Hugging Face by `model-fetch --minilm`,
`--arctic-xs` or `--nomic`, or on first use with `VELD_AUTO_DOWNLOAD_MODELS=true`.
MiniLM and arctic-embed-xs are fetched at a pinned commit and checked against a SHA-256
per file; Nomic still follows the repository's `main` branch without checksums.

| `VELD_EMBEDDER` | Model | Licence | Dim | Window | Pooling | Query prefix |
|---|---|---|---|---|---|---|
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` @ `c9745ed1` | Apache-2.0 | 384 | 256 | mean | none |
| `arctic-embed-xs` | `Snowflake/snowflake-arctic-embed-xs` @ `d8c86521` | Apache-2.0 | 384 | 512 | `[CLS]` | `Represent this sentence for searching relevant passages: ` |
| `nomic` | `nomic-ai/nomic-embed-text-v1.5` @ `main` | Apache-2.0 | 768 | 512 | mean | `search_query: ` (documents `search_document: `) |

`arctic-embed-xs` is MiniLM-L6's architecture (6 layers, 384 wide, the same vocabulary)
trained for retrieval, so it costs about what MiniLM does per token. It runs the int8
export by default, the precision MiniLM runs at; `VELD_ARCTIC_USE_QUANTIZED=false` loads
the fp32 one, and `VELD_ARCTIC_MODEL_PATH` points at a directory holding the files. Its
licence is stated in the model card's License section; the card has no `license:` tag,
so the Hub's licence filter does not show it. Switching the embedder of an existing store
re-embeds every memory on the next start, because the corpus marker records which model
wrote the vectors and a match on dimension alone is not accepted.

The HTTP endpoint is any server speaking `/v1/models` and `/v1/embeddings`. Give the
BASE URL, without `/v1`; the client appends the path:

| Backend | Start it | `VELD_EMBEDDING_API_URL` |
|---|---|---|
| LM Studio | load `text-embedding-nomic-embed-text-v1.5` (bundled) | `http://127.0.0.1:1234` (default) |
| llama.cpp | `scripts/embedder-server.sh`, as a LaunchAgent from `packaging/macos/net.portll.veld-embedder.plist` (below) | `http://127.0.0.1:8095` |
| vLLM / LocalAI / llamafile | serve the model under the same name | its base URL |

`VELD_EMBEDDING_API_MODEL` (default `text-embedding-nomic-embed-text-v1.5`) must match an
id the server lists under `/v1/models`; the probe refuses otherwise and prints what the
server does list. `--alias` is how llama-server is given that name. Nomic needs its task
prefixes (`search_document: ` / `search_query: `); they are applied automatically when the
model name contains `nomic`, and `VELD_EMBEDDING_API_TASK_PREFIXES=0|1` forces either way.
`VELD_EMBEDDING_API_TIMEOUT_MS` (default 30000) covers a cold model load, which is the
slow case, not the embed. Ollama is not supported: its native API is not OpenAI-shaped and
was removed on 2026-08-27.

**A text longer than the model's window is embedded in pieces.** `VELD_EMBEDDING_API_MAX_TOKENS`
is the window (default 2048 for nomic, 8192 for bge-m3, no limit for other models; 0 turns it
off). A longer text is cut on `chunk_text`'s boundaries, each piece is embedded, and the text gets
the normalised mean of the pieces. A server keeps only the opening of an over-long input, and LM
Studio does so without an error. Serving nomic past its trained 2048 tokens does not help: on 22
long documents, plain 8192 context halved recall@1 (0.34 to 0.14), and YaRN ×4 reached 0.39,
against 0.52 for the mean of pieces. Where the server answers `POST /tokenize` (llama-server),
veld counts exactly; elsewhere it assumes 2 bytes per token, the densest this store's text runs.
Only a text with more bytes than the window is counted at all.

### The embedder on its own llama-server

LM Studio serves embeddings from the same queue as any chat model it holds, so a busy LLM delays
every remember and recall. `scripts/embedder-server.sh` runs the embedding model on its own
llama-server, configured by `~/.config/veld/embedder.env`:

```sh
EMBEDDER_MODEL_PATH=/path/to/nomic-embed-text-v1.5.Q4_K_M.gguf
EMBEDDER_ALIAS=text-embedding-nomic-embed-text-v1.5   # = VELD_EMBEDDING_API_MODEL
EMBEDDER_WINDOW=2048     # the model's trained window; 8192 for bge-m3
EMBEDDER_POOLING=mean    # cls for bge-m3
```

The script sizes llama-server for embedding: `-c` is the window times the slots, because
llama-server divides `-c` among its slots, and `-b`/`-ub` are the window, because an embedding
input must fit in one micro-batch. With llama-server's defaults any input over 512 tokens is
refused. `packaging/macos/net.portll.veld-embedder.plist` runs it under launchd; then set
`VELD_EMBEDDING_API_URL=http://127.0.0.1:8095`.

### NV-Embed-v2 on its own server

llama.cpp cannot serve NV-Embed-v2, so `scripts/nvembed-server.py` runs it under transformers,
started by `scripts/nvembed-server.sh` and configured by `~/.config/veld/nvembed.env`; the keys are
listed at the top of the script. Its FP8 weights hold about 9 GB of GPU memory whether or not
anything is embedding. `NVEMBED_IDLE_UNLOAD_SECS=1800` frees them after 30 minutes without an
embedding request, and the next request waits while they load again, 7 to 15 s for the FP8
checkpoint. The server's own limits outlast that (`VELD_EMBEDDING_API_TIMEOUT_MS`, default 30 s;
60 s for an API request), but the Claude Code hook's do not (4 s on tool events, 8 s on a prompt), so
the first prompt after an unload usually gets no recalled context. It is off by default for that reason.

**Switching embedders re-embeds the store, in the background.** The embedder id and
dimension are recorded in `.veld_embedder` / `.veld_embedding_dim` beside each tenant's storage,
and every stored vector records its own [embedding space](../architecture/embedding-spaces.md).
When the markers differ from the active embedder, the tenant opens at once and the backlog drain
re-embeds every memory whose vector is in another space, a batch per tick. The cursor is saved
after every batch, so a restart resumes where it stopped. Progress is on `/health` under
`space_migrations`, in `veld spaces list`, and on the monitor's Data › Backend view. Until a
memory is re-embedded it is found by keyword and graph search, and through a map back into the
old space once the drain has fitted one. Once a corpus marker names an HTTP endpoint, later
boots use that endpoint or refuse, so an endpoint that happens to be down cannot silently swap
the store back to a local model and trigger a second full re-embed. A 2.5 GB tenant takes
minutes to tens of minutes against a local server; the server answers throughout.

**A second space costs a fraction of the first.** Every space but the primary keeps its index
as product-quantized codes, a 32nd of the vectors' size, and reranks each search's best
candidates against the full vectors in the records. `VELD_SPACE_CODEC=f32` keeps full vectors in
a graph instead; changing it rebuilds those indexes from the records at the next start. See
[codecs](../architecture/embedding-spaces.md#codecs).

## Reverse proxy

If you expose veld beyond localhost, put it behind a reverse proxy with TLS:

- **Caddy** — automatic HTTPS via Let's Encrypt
- **nginx** — manual cert management
- **Cloudflare Tunnel** — no public port

Veld checks the bind host via `is_local_bind_host()`; binding to
`0.0.0.0` is a deliberate choice that disables some safety defaults.

## Readiness while a tenant opens

A tenant's stores open on its first request, not at boot, and a large one takes a
while: 11.7 s for the live server's largest tenant on 2026-10-19, and 10 min for the
same tenant on a redb replica that had to rebuild its Vamana index. Requests for that
tenant wait for the open. The remember, recall, upsert, list and memory CRUD routes
and the streaming websockets wait on the blocking pool, so `/health`, `/health/live`
and requests for other tenants keep answering while it runs.

`GET /health/ready` stays `200 ready` during an open and reports how many requests are
waiting on one in `tenant_open_waiters`. Readiness is about the process: an open delays
only its own tenant, and a 503 would make a load balancer pull every tenant off the
instance on each reopen after an idle eviction. Readiness fails for conditions that
affect every tenant: shared stores that did not open, and a hard write latch (below).

## Disk full: the write latch

RocksDB stops accepting writes after a background IO error. For "no space left on
device" it never clears that by itself, so writes keep failing after the volume has
space back. Measured 2026-10-11: 11,088 consecutive failed writes against a 221 MB
store on a volume with 253 GiB free, cleared only by restarting the process, while
`/health` reported `healthy` the whole time.

Veld now notices and says so:

| Surface | Latched (soft) | Latched (hard) |
|---|---|---|
| `GET /health` | `status: "degraded"` plus a `write_latch` array, one entry per latched store (`store`, `condition`, `since`, `failed_writes`, `recovery_attempts`, `hard`) | same, with `"hard": true` |
| `GET /health/ready` | `200 ready` — recovery is still in progress | `503 not_ready`, `reason: "storage_write_latched"`, `hard_latched_stores: <n>` |
| `GET /health/live` | `200 alive` | `200 alive` — the process is alive either way |
| Write API calls | — | `503 STORAGE_WRITE_LATCHED` instead of `500 INTERNAL_ERROR` |

**The latch is per store, not per process.** RocksDB's own latch is per database,
and veld runs several: each tenant's memory store and graph under `base/<user_id>`,
and one shared store (`base/shared`) holding todos, reminders, files, feedback,
context blocks and the audit log. Every write to any of them goes through the
latch, keyed by that database's directory, so a write landing on one store says
nothing about another. One latched store out of twelve is `degraded`, and the
array names which.

**`/health` and `/health/ready` are unauthenticated** (`PROBE_PATHS`), so they
carry no store paths. Each entry names its store by `store` — the first 16 hex
characters of the path's SHA-256, stable across responses and restarts so you can
tell two latched stores apart and line them up with the log. The path itself is a
per-user directory and would disclose both your filesystem layout and a tenant id;
the RocksDB message would additionally disclose the failing file and the memory's
UUID. Both go to the WARN line raised when a store latches and the ERROR line
raised when it goes hard — `~/Library/Logs/veld/server.log` on macOS.

On a latched write veld checks free space on that store's filesystem. If space is
back it flushes and retries the write once; some RocksDB write errors are soft and
clear on a successful retry, and that retry is the unlatch. If the retry also fails
the latch is **hard** for that store, logged once at ERROR with the remedy, and
reported as above. Attempts and cooldowns are counted per store.

**A hard latch needs a process restart, and veld cannot fix it in-process.**
RocksDB's error handler bypasses its retryable-IO auto-resume path for the NoSpace
subcode (`db/error_handler.cc:446`), leaving `SstFileManager::StartErrorRecovery()`
as the only route to auto-recovery — and that requires an `SstFileManager` attached
to the options, for which the C API has no setter (`db/error_handler.cc:541`).
`DB::Resume()` is not exposed by rust-rocksdb 0.24. Reopening the database in the
same process cannot work either: RocksDB holds a directory lock and live handles are
still outstanding.

**On redb a NoSpace write latches hard at once.** redb poisons a database handle on
its first I/O error: from then on every write, and every read its page cache cannot
answer, fails with `PreviousIo` until the file is closed and reopened (redb 2.6.3,
`tree_store/page_store/cached_file.rs:129-180`). There is nothing to retry, so the
failing write latches its `.redb` file hard, and later writes to that file answer
`503 STORAGE_WRITE_LATCHED`. Veld does not reopen the file in place: every store over
it holds the same handle, and redb's file lock refuses a second open while any of them
does. With `VELD_WRITE_LATCH_RESTART=1` the process exits for a restart once space is
back, as it does for RocksDB. A tenant's files are also reopened when the tenant is
evicted from the cache and used again, and the first commit on the new handle clears
the latch.

| Variable | Default | Effect |
|---|---|---|
| `VELD_WRITE_LATCH_MIN_FREE_BYTES` | `268435456` (256 MiB) | Below this, the disk is treated as genuinely full and the write is not retried |
| `VELD_WRITE_LATCH_MAX_ATTEMPTS` | `3` | Flush+retry attempts per latch |
| `VELD_WRITE_LATCH_COOLDOWN_SECS` | `30` | Minimum gap between recovery probes, so a latched store under load does not spend every request on a doomed flush |
| `VELD_WRITE_LATCH_RESTART` | off | `1` makes a hard latch with space back exit `75` (`EX_TEMPFAIL`) so a supervisor restarts into a reopened store. Off by default — exiting is the operator's choice |

Set `VELD_WRITE_LATCH_RESTART=1` only where something restarts the process: a
launchd `KeepAlive`, a systemd `Restart=on-failure`, or a container orchestrator.

## See also

- [Configuration reference](../reference/config.md) — env vars
- [Multi-tenant](multi-tenant.md) — when one veld serves many users
- [Zenoh / robotics](zenoh-robotics.md) — multi-node edge deployments
