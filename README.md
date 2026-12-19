<p align="center">
  <img src="https://raw.githubusercontent.com/Portll/veld/main/assets/logo.png" width="120" alt="Veld">
</p>

<h1 align="center">Veld — Agentic Memory</h1>

<p align="center"><b>Persistent memory for coding agents. One binary, your disk, your keys. Nothing leaves the building.</b></p>

<p align="center">
  <a href="https://github.com/Portll/veld/actions/workflows/ci.yml"><img src="https://github.com/Portll/veld/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-AGPL--3.0-blue.svg" alt="Licence"></a>
  <a href="https://discord.gg/HrpzXqTtEp"><img src="https://img.shields.io/badge/Discord-chat-5865F2?logo=discord" alt="Discord"></a>
</p>

Veld gives an AI coding agent a memory that survives the session. Claude Code, Cursor and VS Code
Copilot start every conversation empty; Veld stores what was decided, what was learned and what is
still owed, ranks it when the next session starts, and lets the old and irrelevant fade. It runs as
a single Rust binary against files on your own disk. There is no cloud service, no API key to a
third party, and no external database.

Current version: `0.8.2`. `main` is the development branch and moves many times a day; build from a
tag for anything you depend on.

---

## Contents

1. [Why Veld was forked](#1-why-veld-was-forked)
2. [What Veld is for](#2-what-veld-is-for)
3. [How it works](#3-how-it-works)
4. [What it gives you](#4-what-it-gives-you)
5. [What you can do better with it](#5-what-you-can-do-better-with-it)
6. [Install](#6-install)
7. [Measured](#7-measured)
8. [Licence and who pays](#8-licence-and-who-pays)

---

## 1. Why Veld was forked

Veld is a fork of [shodh-memory](https://github.com/varun29ankuS/shodh-memory) by Varun Sharma and
contributors, Apache-2.0. The fork point is upstream commit `2737b4f` (2026-03-27), imported on
2026-04-08 as one squashed commit, so this repository's history does not show who wrote what
before that date. Upstream's history does. [NOTICE](NOTICE) carries the attribution.

The fork happened because the operator was running shodh-memory every day under Claude Code and
needed it to be two things upstream was not yet aiming at: safe to leave running on a developer's
machine, and operable by a team rather than one person.

**The first day was a security pass.** Audits run on 2026-04-08 found API keys echoed back in
HTTP 401 responses, a hard-coded fallback key in the hooks, the TUI crashing on any non-ASCII
text, a race in graph edge insertion, and the hook layer storing secrets from tool output as
memories. Those were fixed before anything else was built ([RECTIFICATION.md](RECTIFICATION.md)).

**Then the layers upstream has no equivalent of**, each kept behind a seam so upstream changes can
still be ported underneath it ([docs/upstream/PLAN.md](docs/upstream/PLAN.md)):

| Layer | What it adds |
|---|---|
| Storage | A trait boundary over the engine, a second engine (redb) beside RocksDB, `veld export`, `veld import`, `veld migrate`, and a boot guard that refuses to serve an empty store while the other engine holds data |
| Security | Record-level encryption at rest with a keystore, key rotation and a KMS wrap key; user login with password, TOTP and recovery codes; a separate admin key |
| Memory model | Who / what / when / where / why facets, record kinds, an append-only intent log every write goes through, bi-temporal "as of" queries, runtime dials |
| Durability | Store and log reconciled at startup, journaled hard deletes, one-way live replication to a follower |
| Embeddings | Nomic and Arctic embedders, HTTP embedding servers, cross-embedder alignment, a cross-encoder registry |
| Surfaces | A desktop monitor, a wiki rendered from the log with Obsidian edit-back, an instance registry so clients stop guessing ports |

Veld still follows upstream. Every upstream commit gets a recorded outcome in
[docs/upstream/LEDGER.tsv](docs/upstream/LEDGER.tsv), and fixes go back: ten Portll pull requests
have merged upstream and more are open. The two stores are not interchangeable, since upstream moved
to postcard and Veld keeps a pinned bincode layout with decoders for every old record shape.

While private the tree carried the Business Source License and then the AGPL. It was first made
public on 2026-10-11 under the evaluation licence, and is published under the AGPL from v0.8.2.
See [LICENSING.md](LICENSING.md).

---

## 2. What Veld is for

**A developer with a coding agent.** You tell Claude Code once that the auth middleware uses
API-key headers and not cookies. Three weeks later a new session already knows. Decisions,
preferences, project conventions and the thing you were in the middle of are there when you come
back.

**A team running coding agents.** Several developers and their agents write into one memory with
their own API keys. A follower on a second machine tails the leader. Backups, user login, an
audit log and an admin key separate from user keys are built in. Nobody has to stand up a vector
database, a graph database or an embedding service to get this.

**An organisation that cannot send its context out.** Regulated, air-gapped or simply careful.
Memory records are encrypted with a key you hold, deletions are journaled and propagate to
replicas, purges are recorded in an audit log, and the binary runs with no outbound network once
its models are on disk.

**Paired with [Spine](https://spine.commitwork.online).** Spine is the ledger of sessions, plans
and tasks that agent sessions file into: who is working, on what, holding which files, and what
happened. Veld is its memory. Spine mirrors each plan, task and session into Veld as one record
that is updated in place, off the ledger's write path, so an agent can ask "what was I doing on
this" and "who last touched this file" and get an answer from either side. Spine records what is
happening; Veld keeps what was learned.

Veld is not a hosted multi-tenant service, and this repository does not licence running it as one.
A Zenoh transport for ROS2 environments exists behind the `zenoh` feature flag and is documented in
[docs/src/guides/zenoh-robotics.md](docs/src/guides/zenoh-robotics.md); it is not the product's
focus.

---

## 3. How it works

```
 agent / hook / API
        │
        ▼
   remember ──► write gate ──► intent log (append-only, bincode, journaled)
                                   │
                    ┌──────────────┼───────────────┬──────────────┐
                    ▼              ▼               ▼              ▼
              primary store   HNSW vectors    BM25 (Tantivy)  knowledge graph
            (RocksDB | redb)                                  (Hebbian edges)
                    └──────────────┴───────────────┴──────────────┘
                                   │
   recall ◄── 20-signal scoring ◄── hybrid candidates ◄── cross-encoder rerank
                    │
          tiers · decay · consolidation · feedback
```

**Write.** A memory arrives over HTTP, MCP or a Claude Code hook. It is embedded (MiniLM runs
in-process through ONNX; Nomic, Arctic or any OpenAI-compatible HTTP embedder are alternatives),
entities and keywords are extracted, and the record is appended to the per-user intent log before
it is applied to the primary store and the indexes. The log is the source of truth. Indexes are
projections of it and can be rebuilt; a follower replicates by tailing it.

**Store.** RocksDB is the default engine. redb, a single-file pure-Rust engine, is the second and
is selected with `VELD_STORAGE_BACKEND=redb`. Both are built by default and sit behind the same
traits; `veld migrate` copies one into the other and verifies every unit by frame count and
digest. Record-level encryption works on both engines.

**Recall.** A query runs vector search, BM25 keyword search and spreading activation over the
graph at once, merges the candidates, reranks the top of the list with a cross-encoder, then scores
each memory on twenty signals: semantic similarity, recency, importance, access count, graph
strength, calibrated confidence, feedback momentum, entity and tag match, episode coherence,
temporal match, source credibility and the rest. The result carries, per memory, which signals put
it there.

**Remember and forget over time.** Memories move through `Working → Session → LongTerm →
Archive` on age, importance and use. Decay runs on several time scales. A background consolidation
pass extracts facts, replays and strengthens graph edges between memories that are recalled
together, and merges near-duplicates. A memory the agent anchors resists decay. Feedback on a
recall adjusts the ranking weights.

**Memory model.** Each record can carry facets for who, what, when, where and why, a record kind,
causal links and an agent reference. Context blocks hold mutable state (a current goal, a sprint
note) that is edited in place rather than remembered. Intentions are stored for the future and
surface only when asked for, as reminders. Session boundaries are detected from the gaps between
memories so "two sessions ago" resolves.

**Surfaces.**

| Surface | Where |
|---|---|
| HTTP API | `veld server` on `127.0.0.1:3030`; route table in [src/handlers/router.rs](src/handlers/router.rs), reference in [docs/src/reference/http-api.md](docs/src/reference/http-api.md) |
| MCP, stdio, in the binary | `veld serve`: 60 tools covering memories, recall, feedback, pinning and tiers, lineage, gap analysis, todos, reminders, projects, backups, index repair, dials and datasets |
| MCP, TypeScript | [mcp-server/](mcp-server/): the same 60 tools over the HTTP API for clients that run Node; a parity test on each side fails when the sets drift |
| Claude Code hooks | `veld hook session-start`, `veld hook prompt`, `veld hook commit`; `veld claude` launches Claude Code with everything wired |
| Git history | `veld hook commit` (the [.githooks/post-commit](.githooks/post-commit) hook) stores each commit as one memory; `veld commits backfill` stores a branch's existing history the same way |
| Terminal dashboard | `veld tui` |
| Desktop monitor | [monitor/](monitor/): instances, dials, backups, export and import, engine swap, replication |
| Wiki | `POST /api/wiki/render` writes a wiki from the log; edits in Obsidian flow back |
| Metrics | `/metrics`, Prometheus format, `veld_*` prefix |
| Python | [python/](python/), PyO3 bindings built with maturin behind the `python` feature |

**Security controls, all on by default.** API-key authentication with constant-time comparison; a
separate admin key for `/api/admin/*`; per-IP rate limiting; HMAC-SHA256 verification on Linear and
GitHub webhooks, with unsigned webhooks refused; HTTPS enforced for non-localhost upstreams; only
health probes on the unauthenticated router, enforced by a test. Details in
[SECURITY.md](SECURITY.md).

**Encryption at rest.** The keystore ([src/keystore.rs](src/keystore.rs)) derives a key-encryption
key from a passphrase with Argon2, wraps a data-encryption key under it, and seals each record with
AES-256-GCM or XChaCha20-Poly1305 with the record's context as associated data. The passphrase, the
DEK and the KEK can each be rotated. `VELD_KMS_WRAP_KEY` adds a wrap from a key management service
so the passphrase is not the only root.

**Erasure.** `/api/forget` and its by-age, by-importance, by-pattern, by-tag and by-date forms,
`DELETE /api/users/{id}` and `/api/facts/purge` are hard deletes written to the intent log, so a
follower drops the same records. Purge patterns are stored as SHA-256 hashes, never raw. A purged
fact is excluded from point-in-time queries even for instants before the purge. One caveat to plan
for: a backup taken before a purge re-introduces the purged records on restore, so take a fresh
backup after a purge or replay the audit log against the restored snapshot.

---

## 4. What it gives you

**Continuity.** The agent that helped you yesterday knows what it decided yesterday. Context is
surfaced at session start and before tool calls without the agent asking for it; the hooks record
command failures and sub-agent outcomes on their own.

**A memory that ranks instead of dumps.** Twenty signals and a reranker decide what is relevant
now; what is not relevant decays. You are not pasting a growing notes file into every prompt.

**One binary.** Vector index, keyword index, knowledge graph, embedder, API, MCP server and
dashboard are one process on one data directory. Linux, macOS and Windows; launchd, systemd and
Windows service recipes are in [packaging/](packaging/).

**Your data, provably.** Encryption with a key you hold. Deletions that are journaled, replicated
and auditable. No outbound traffic once models are on disk: the only downloads Veld ever makes are
models, from Hugging Face and the ONNX Runtime releases on GitHub, and each can be placed by hand
(see [Offline](#6-install)). Telemetry is a compile-time feature that is off.

**Operations without a platform team.** Backups and point-in-time restore on RocksDB; export and
import on both engines; migration between engines with verification; a live follower; an instance
registry so the monitor, the hooks and the status line find the right server.

**A record of what the memory did.** Signal attribution on every recall, a Prometheus endpoint,
a consolidation report, and an audit log for purges and admin actions.

**Portability.** The Memory Interchange Format ([src/mif/](src/mif/)) imports from Mem0 and
markdown and exports Veld's own records, so arriving and leaving are both supported.

---

## 5. What you can do better with it

Veld captures routinely on its own. These habits make the recall it gives back materially better.

- **Mark what matters, not everything.** `remember` is an emphasis signal. Use importance `0.7`
  to `0.8` for decisions and preferences, `0.9` and above only for invariants you never want to
  lose, and leave routine tool output to the hook layer. High-importance memories compete for the
  top of every recall, so spending them cheaply dilutes them.
- **Tag with one domain and one kind.** `["storage", "decision"]`, `["auth", "gotcha"]`. Tag match
  is a scoring signal; a small, repeated vocabulary makes it work. Conventions are in
  [docs/src/guides/encoding-conventions.md](docs/src/guides/encoding-conventions.md).
- **Put changing state in context blocks, not memories.** The current branch, the sprint goal,
  the open question: edit them in place. A memory is for something that was true and stays true.
- **Store intentions.** "When the migration lands, re-run the soak" becomes a reminder that
  surfaces when asked, not noise in ordinary recall. Todos and their comments persist across
  sessions and can be checked at session start.
- **Cite code the way the wiki expects.** `[src/auth.rs:42](src/auth.rs#L42)` in a memory becomes
  a link in the rendered wiki, and a decision cited as its ADR path stays traceable.
- **Ask in time.** "What did we decide two sessions ago about the write gate" resolves, because
  session boundaries are detected from the data. Date ranges and ordinal sessions are first-class.
- **Give feedback.** Reinforcing a recall that helped, and correcting one that did not, adjusts the
  ranking weights for your corpus. `forget` a memory that is wrong rather than remembering a
  correction next to it.
- **Tune the dials to your size.** Under a thousand memories, brute-force scanning of the working
  tiers covers everything. Past fifty thousand, rerank depth is the dominant cost; the dials panel
  in the monitor and `/api/dials` change it at runtime.
- **Render the wiki.** `POST /api/wiki/render` into an Obsidian vault gives you a browsable view of
  what the agent knows, page-typed by facet. Edit a page and the change flows back to the store.
- **Run it as a team.** One leader, a follower per site, backups before migrations, a passphrase
  rotation on a schedule, an admin key that is not a user key. The monitor's Data view drives
  backups, replication and engine swaps without the API.
- **With Spine, ask the ledger and the memory together.** Spine knows who holds which file and
  what every session reported; Veld knows what was learned. A session that opens with both can
  resume cold.

---

## 6. Install

Build from source today. The release workflow builds Linux, macOS and Windows binaries and a
Windows installer on each tag, but the last published release is `v0.2.0`, so until the next tag
is cut the checkout is the install.

**Prerequisites.** Rust stable. For the default build, a C++ toolchain and libclang for RocksDB.
A build without RocksDB needs neither: `--no-default-features --features storage-redb`.

```sh
git clone https://github.com/Portll/veld
cd veld
cargo build --release
# macOS: ./scripts/cargo-dev.sh build --release   (sets the libclang path RocksDB needs)

./target/release/veld init      # config, API key, embedding model and ONNX runtime
./target/release/veld server    # HTTP API on 127.0.0.1:3030
./target/release/veld status
./target/release/veld doctor
```

**Claude Code.** Either let Veld launch it:

```sh
veld claude
```

or register the in-binary MCP server and the hooks yourself:

```sh
claude mcp add veld -e VELD_API_KEY=$VELD_API_KEY -- veld serve
```

then register `veld hook session-start` as the SessionStart command and `veld hook prompt` as the
UserPromptSubmit command in `.claude/settings.json`. The fuller hook, which also records tool
failures and sub-agent outcomes across all six lifecycle events, is
[hooks/memory-hook.ts](hooks/memory-hook.ts); [hooks/claude-settings.json](hooks/claude-settings.json)
is a ready settings file for it and needs Bun and `VELD_HOOKS_DIR`.
Cursor and VS Code Copilot use the same `veld serve` stdio server; guides are in
[docs/src/guides/](docs/src/guides/).

**First memory over HTTP.**

```sh
curl -X POST http://127.0.0.1:3030/api/remember \
  -H "X-API-Key: $VELD_API_KEY" -H "Content-Type: application/json" \
  -d '{"user_id":"me","content":"The auth middleware uses API-key headers, not cookies.","importance":0.8}'

curl -X POST http://127.0.0.1:3030/api/recall \
  -H "X-API-Key: $VELD_API_KEY" -H "Content-Type: application/json" \
  -d '{"user_id":"me","query":"how does auth work"}'
```

**Offline.** Set `VELD_AUTO_DOWNLOAD_MODELS=false` and point Veld at files you placed yourself:
`VELD_MODEL_PATH` (MiniLM ONNX model and tokenizer), `ORT_DYLIB_PATH` (the ONNX Runtime library),
`VELD_NER_MODEL_PATH` (the entity model), `VELD_CROSS_ENCODER_CACHE` (the reranker), and
`VELD_NOMIC_MODEL_PATH` or `VELD_ARCTIC_MODEL_PATH` if you use those embedders. After that the
binary makes no outbound connection.

**Data directory.** Linux `~/.local/share/veld/`, macOS `~/Library/Application Support/veld/`,
Windows `%APPDATA%\veld\`. All configuration is environment variables or `config.toml`; the
reference is [docs/src/reference/config.md](docs/src/reference/config.md).

**Spine.** Spine is a Node 22 project with no runtime dependencies on its default SQLite store. Its
site is [spine.commitwork.online](https://spine.commitwork.online). Its install script links the
commands and hooks into `~/.claude`, and it writes to Veld through the server you started above.

---

## 7. Measured

Retrieval was last measured on LoCoMo, 1,531 questions over its 10 conversations, at commit
`3faec074` on 2026-10-20, with MiniLM and the mxbai cross-encoder at depth 20:

| p@1 | MRR | recall@10 | nDCG@10 |
|---|---|---|---|
| 0.406 | 0.492 | 0.589 | 0.493 |

These are retrieval metrics: whether the gold turn was ranked and where. They are not the
LLM-judged answer accuracy that Mem0, Zep and Letta publish for LoCoMo, so the numbers are not on
the same scale. The run includes the 100-question conversation that recall changes are tuned
against; a held-out measurement with confidence intervals is in progress and will replace this
table. Earlier figures on a 20-memory synthetic set were withdrawn. The trajectory and the
reasoning are in [PROGRESS.md](PROGRESS.md).

---

## 8. Licence and who pays

| You are | Terms |
|---|---|
| An individual using Veld with your own coding agent | Free — AGPL-3.0-or-later |
| An engineering team using it inside your organisation | AGPL-3.0-or-later, or [PolyForm Internal Use License 1.0.0](https://polyformproject.org/licenses/internal-use/1.0.0/) by a one-page agreement: licensee, components, versions, term, fee |
| An organisation that needs the compliance pack and support | The same licence plus a written capability statement, a support response time, and help with key management, replication and backup |
| Hosting Veld for others, or shipping it inside a product | AGPL-3.0-or-later, with the section 13 source offer; or a separate agreement, ask |

The licence text is in [LICENSE](LICENSE) and the full position in [LICENSING.md](LICENSING.md).
Veld is AGPL-3.0-or-later, or PolyForm Internal Use by agreement for organisations that cannot
take the AGPL.

Upstream portions remain Apache-2.0 and are listed in [NOTICE](NOTICE). All 719 crates in the
dependency tree are permissively licensed; the table is in LICENSING.md.

Contact: **john@portll.net**. Security reports: see [SECURITY.md](SECURITY.md).

---

Where to look next: [PROGRESS.md](PROGRESS.md) for what is real and what is in flight,
[docs/src/architecture/overview.md](docs/src/architecture/overview.md) for the pipeline,
[docs/src/decisions/](docs/src/decisions/) for why things are the way they are, and
[CONTRIBUTING.md](CONTRIBUTING.md) to send a change.
