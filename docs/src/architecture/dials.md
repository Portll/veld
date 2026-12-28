# Cognitive Dials

`CognitiveDials` is the unified, runtime-tunable surface for veld's cognitive
system. One place to toggle or tune the parameters a human (via the monitor's
"Dials" tab) or Spine (via the automated-tuning path) can drive at runtime —
rather than a second tuning system beside
[`FeedbackStore`](../reference/http-api.md)'s learned weights and the
Spine-pushed [`ExternalDimensionScores`](knowledge-graph.md#external-dimension-scores).

Source: [src/memory/dials.rs](https://github.com/Portll/veld/blob/main/src/memory/dials.rs).

## Two groups of dials

| Group | Touches | Where it runs |
|---|---|---|
| **Reconsolidation (plasticity)** | The FIX-R1 labile-window close and the composable re-encode layers | `run_maintenance` — background, off the synchronous recall hot path |
| **Retrieval (fast ↔ accurate)** | Optional overrides for the hybrid-search knobs (cross-encoder budget, RRF k, refiner mode, etc.) | The recall hot path itself, when set |

`Default` is everything OFF / `None`. A freshly-seeded `CognitiveDials`
changes nothing — every retrieval dial is `None` so the engine uses its
learned-weight default; every plasticity dial is `false`/zero so
reconsolidation behaves exactly as it did pre-dials.

### Ingest dial: `turn_context`

One retrieval dial acts at write time rather than on the recall path.
`turn_context: Option<bool>` controls whether a linked memory (a `Conversation`
turn, or any memory its writer threaded into an episode with an `episode_id` or
a `preceding_memory_id`) is indexed with its date and the memory it follows (`src/memory/index_text.rs`,
[ADR 0009](../decisions/0009-index-text-derived-not-stored.md)). `None`
keeps the engine default, which is **on**; `Some(false)` indexes the bare
content. Env seed: `VELD_DIALS_TURN_CONTEXT=0|1`. Flipping it changes what
the embedder is fed for turns written afterwards; records already written
keep their embedding until re-indexed. Prior-turn resolution is counted in
`veld_turn_context_total{source="preceding_id"|"conversation_key"|"none"}`.

### Ingest dial: `turn_derivation`

`turn_derivation: Option<bool>` controls whether `remember` writes into a
linked memory the episode links its writer left out: the conversation key as
`episode_id`, the prior turn resolved from that key as `preceding_memory_id`,
and the next `sequence_number` (`thread_links` in `src/memory/index_text.rs`).
The key is the memory's `episode_id`, else its first `conv-*` tag, else the
transcript (`transcript:<id>`) or session (`session:<id>`) its writer declared.
A field the writer sent is kept; a `preceding_memory_id` naming no stored
memory is replaced by the turn resolved from the key. Numbering continues the
prior turn's, or the chain tail's across a session gap, and starts at 1 for a
conversation with no tail. After a restart that evicted a conversation's tail
from working memory, its numbering starts again at 1. `None` keeps the engine
default, which is **on**; `Some(false)` stores the record as the writer sent
it. Env seed: `VELD_DIALS_TURN_DERIVATION=0|1`. `turn_context` governs only
the index text, so a record is threaded with `turn_context` off. Derived
fields are counted in
`veld_turn_derived_total{field="episode_id"|"sequence_number"|"preceding_memory_id"}`.

### Recall dials: neighbour expansion

An anaphoric reply ("Nate: I've had them for 3 years now!") shares no word
with the question about it ("How long has Nate had his turtles?"), but the
turn it answers usually does. Neighbour expansion (recall Layer 4.97, after
fusion and before the pre-rerank cut) brings the turn that followed a
well-ranked linked memory into the pool just below it, and the
cross-encoder judges it on its own text. A linked memory is a conversation
turn or an episode-threaded memory, so an agent session's fix follows the
error it fixed the way a reply follows its question.

| Dial | Env | Default | What it switches |
|---|---|---|---|
| `neighbour_expansion` | `VELD_DIALS_NEIGHBOUR_EXPANSION=0\|1` | `None` (on) | For each of the top `neighbour_expansion_top` fused candidates that is a live linked memory, the memories recorded as following it (at most two) join the pool at the parent's fused score × `NEIGHBOUR_EXPANSION_SCORE_DECAY` (0.95, `src/constants.rs`). A neighbour already in the pool below that score is lifted to it. A neighbour always scores below its parent, so the top fused candidate does not change. `Some(false)` leaves the pool as fusion built it. |
| `neighbour_expansion_top` | `VELD_DIALS_NEIGHBOUR_EXPANSION_TOP=<n>` | `None` (10) | How many top fused candidates are read as parents. Sanitised to `1..=50` (50 is the widest pre-rerank pool, a decomposed query's). |
| `neighbour_expansion_predecessor` | `VELD_DIALS_NEIGHBOUR_EXPANSION_PREDECESSOR=0\|1` | `None` (on) | Also brings in the turn each ranked turn follows (its `preceding_memory_id`), at the parent's score times `neighbour_expansion_predecessor_decay`, so a question asked in the words of a fix reaches the error it fixed. `Some(false)` runs the successor leg alone. Has no effect while `neighbour_expansion` is off. |
| `neighbour_expansion_decay` | `VELD_DIALS_NEIGHBOUR_EXPANSION_DECAY=<0..1>` | `None` (0.95) | The fraction of its parent's fused score a successor joins the pool at. |
| `neighbour_expansion_predecessor_decay` | `VELD_DIALS_NEIGHBOUR_EXPANSION_PREDECESSOR_DECAY=<0..1>` | `None` (0.95 with rerank on, 0.6 off) | The fraction of its parent's fused score a predecessor joins the pool at. Without the cross-encoder nothing re-sorts the pool, so at 0.95 a predecessor of the rank-1 hit takes rank 2 on no signal of its own. |
| `neighbour_expansion_predecessor_lift_only` | `VELD_DIALS_NEIGHBOUR_EXPANSION_PREDECESSOR_LIFT_ONLY=0\|1` | `None` (off) | A predecessor only lifts a candidate already in the fused pool; one the pool does not hold is left out. |

The successors come from a per-user index written by `remember`
(`src/memory/turn_successors.rs`, one KV row per prior → successor pair,
the same on RocksDB and redb), so a turn ranked after a restart still finds
its reply. A row is written only when the stored record names the turn it
follows, which its writer sent or `turn_derivation` derived: turns written
while `turn_derivation` is off have rows only where the writer threaded them.
A successor forgotten since its row was written is
skipped. The leg runs in the `Full` layer mode only, so the layer-attribution
rungs below it are unchanged. Turns placed are counted in
`veld_recall_neighbour_candidates_total{direction="successor"|"predecessor"}`,
and the gold funnel records the leg's own list as the `neighbour` stage.

### Scope preference

`scope_boost` (`VELD_TUNE_SCOPE_BOOST`, default `0`, off) weighs where a question is asked
from. A caller that sends `scope` (`{"repo": ..., "branch": ...}` on `` `POST /api/recall` ``
and `` `POST /api/proactive_context` ``) has every candidate from that repository multiplied by
`1 + scope_boost * agreement` at recall Layer 5.375: agreement is 1 on the asker's branch, or
in the repository when the scope names no branch, and 0.5 in the repository off that branch.
It is a preference and hides nothing; `repo` on the same routes is the filter. A memory's
repository and branch are the `repo` and `branch` it was written with. `` `POST /api/remember` ``,
`` `POST /api/remember/batch` `` (per item) and `` `POST /api/upsert` `` take `branch` beside
`repo`; a branch without a repo is refused (a 400, or a failed item in a batch). An upsert
update that sends `repo` replaces the repository and branch together, so one sent without
`branch` clears the stored branch, and an update that sends neither keeps both. Memories that
`` `POST /api/proactive_context` `` auto-ingests into its `repo` record the branch of its
`scope` when the scope names the same repository. A memory written with no branch scores the
half step whenever the scope names one.

The `scoped` recall suite measures it (`tests/recall/README.md`). With the dial at 0 the
suite reads p@1 0.167 on `scope_project`, 0.500 on `scope_branch` and 1.000 on `scope_cross`
(run 49986137665, 2026-12-17, both engines): the floor a retriever that ignores scope scores.

Retrieval competition respects the same places. Two memories recorded in different
repositories, or on different branches of one repository, do not compete: before this, a
competition between two projects' answers to the same question deleted one of them ahead of
the scope preference (in run 50011222902, at `scope_boost` 0.3, the gold led its twins in 29 of
33 missed `scope_project` cases until competition removed it). A memory with no repository,
and a pair where one side names no branch, compete as before. `competition_place` in
`disabled_signals` restores the old behaviour for an ablation arm.

### Objective lensing

`objective_kappa` (`VELD_TUNE_OBJECTIVE_KAPPA`, default `0`, off, range 0 to 2) weighs what the
caller is working on in the graph leg. A caller that sends `objective` (free text such as the
active plan and task title, at most 2000 characters, on `` `POST /api/recall` `` and
`` `POST /api/proactive_context` ``) has each edge of the personalized PageRank walk multiplied
by `1 + objective_kappa * a`, where `a` is the mean alignment of the edge's two endpoint
entities with the objective. An entity's alignment is the share of its name's content stems
(stopwords dropped, English stemmer) that the objective's content stems contain: `lantern`
against "fix the lantern relays" is 1, `lantern harbour` is 0.5, an entity the objective does
not name is 0.

It is a field and not a filter. The walk reaches the same entities and edges it does without
an objective, and an edge between two entities the objective does not name keeps its whole
weight; what moves is the share of each entity's out-flow its edges carry. With an objective
set, the walk reads each entity its edges touch once more to read its name, at most
`RECALL_PPR_MAX_NODES` (2000) entity reads per recall. With no objective, or the dial at 0,
no entity is read for it and the walk is unchanged.

Alignment is lexical. Entities carry a stored `name_embedding`, but only those written while
the embedder was reachable and not deferred, in whichever space was current then, so an
embedding alignment would read some entities as unaligned for reasons unrelated to the
objective; stems hold for every entity. Synonyms the objective does not spell out are not
matched. No value has been measured; the `disabled_signals` id is `objective`.

### Candidate-generation switches

| Dial | Env | Default | What it switches |
|---|---|---|---|
| `date_window_leg` | `VELD_DIALS_DATE_WINDOW_LEG` | `None` (on) | The date window candidate leg (recall Layer 3.7). When a query names a calendar day ("1 May, 2022") or month-year ("April 2022"), the memories whose `created_at` falls in that window — a day widened by one day either side, a month as written — enter Layer 4 fusion as their own list, ranked by similarity to the query and capped at `candidate_count` (or `max_results × 8`). Year-only mentions never fire it. `Some(false)` leaves dated queries to the Layer 4.55 temporal boost alone. |
| `fusion` | `VELD_DIALS_FUSION` (`rrf` or `flat`) | `None` (`rrf`) | How recall Layer 4 joins its lists. `rrf` adds `weight / (k + rank)` per list, k from `rrf_k_outer`. `flat`, shodh-memory's calibrated max: each list adds its weight times the candidate's score over the list's best score, and the vector and BM25 lists join as the stronger plus `FLAT_CONSENSUS` (0.3) of the weaker. On the LoCoMo hold-out FLAT lost p@1 −0.050 against main while gaining recall@10 +0.032; reciprocal rank under the same boosts gained both (+0.023, +0.043). Unset, upstream's `SHODH_FUSION_FLAT=1` also selects `flat`; a set dial wins. |
| `graph_candidates_only` | `VELD_DIALS_GRAPH_CANDIDATES_ONLY` | `None` (off) | Whether the graph leg only admits candidates. On, a graph hit joins the Layer 4 pool but its score comes from the vector and BM25 lists alone: a hit neither list returned is scored as the vector list would have scored it (its cosine over the list's best; under `rrf`, ranked after the hybrid list), and the graph's activation and hop weight add nothing, in Layer 4 or Layer 5. Off, the graph term is its weight times activation over the leg's highest, times `1 + graph_w × 0.3 × activation`. |

The recall gate records the overrides a run was measured under
(`retrieval_dials` in `tests/recall/locomo-gate-baseline.json`) and refuses to
diff two runs that overrode them differently.

### Signal switches

`disabled_signals` (`VELD_DIALS_DISABLE_SIGNALS=id,id`) switches named recall
signals off; every signal runs by default. `turn_context`,
`turn_derivation` and `neighbour_expansion` honour it too, so one build runs an
arm with them off.

`enabled_signals` (`VELD_DIALS_ENABLE_SIGNALS=id,id`) switches on opt-in
signals: ranking changes kept measurable on one build that did not earn a
default. Each was measured on `locomo-holdout` (1,166 cases) on 2026-10-21 at
pool 100 / count 50 / blend 0.4, by switching it off from the set of all of them:

| Opt-in signal | What it changes | Off from the full set |
|---|---|---|
| `rerank_context` | The cross-encoder reads a linked memory with its date and the memory it follows. | recall@10 −0.030 [−0.042, −0.018], MRR −0.019: it pays, but every reranked passage of a linked memory gets longer, so it waits for the rerank-depth decision and a paired latency measurement. |
| `topic_dedup_topical` | Layer 4.54 ignores entities that a quarter of the candidates carry. | 0 cases moved. |
| `competition_demote` | A competition's loser is kept, ×0.85, instead of deleted. | 1 case moved. |

The fourth signal measured then, `entity_overlap_relative`, is gone: Layer 4.525
now weighs every word match by how few candidates carry it and scales the fused
score by default, and Layer 4.54 demotes a memory once whatever the signal.

## Lifecycle

```mermaid
flowchart LR
    ENV[VELD_DIALS_*<br/>env vars] -->|from_env| INIT[Seed at startup]
    KV[(KV store<br/>per-user blob)] -->|deserialize + overlay| INIT
    INIT --> ARC["Arc<RwLock<CognitiveDials>>"]
    ARC --> HS[hybrid_search_engine.attach_dials]
    ARC --> MS[MemorySystem]
    PUT[PUT /api/dials] -->|sanitize + stamp updated_at| ARC
    ARC -->|serde_json::to_vec| KV
```

1. **Seed from env** — `CognitiveDials::from_env()` reads `VELD_DIALS_*`
   variables once at startup.
2. **Overlay from KV** — if the user has a persisted blob at
   `COGNITIVE_DIALS_KEY`, deserialize and `sanitized()`-overlay it. A corrupt
   blob is logged and skipped (not fatal).
3. **Attach** — the `Arc<RwLock<CognitiveDials>>` is handed to the hybrid
   search engine and stored on `MemorySystem`. The engine's recall path
   reads through this handle on every call, so a runtime change takes
   effect immediately.
4. **Persist** — `PUT /api/dials` replaces the in-memory state, calls
   `sanitized()` to clamp values into legal ranges, stamps `updated_at`,
   and writes the JSON blob back to the KV store.

## REST surface

Two routes on the **protected** router (per-user, X-API-Key required):

```
GET /api/dials?user_id=…   → CognitiveDials JSON
PUT /api/dials             → replace with the body's CognitiveDials JSON
```

Full-replace REST semantics — the client GETs, edits, and PUTs the whole
struct. There is no PATCH; partial updates would race against
Spine-driven updates on the same key.

Source: [src/handlers/dials.rs](https://github.com/Portll/veld/blob/main/src/handlers/dials.rs).

## TUI surface

The Veld Monitor exposes a **"Dials" tab** (see
[tui/src/tabs/dials.rs](https://github.com/Portll/veld/blob/main/tui/src/tabs/dials.rs))
that GETs the current dials, renders each value as a tunable widget, and
PUTs on commit. Real-time visibility on what's currently set + an easy way
to undo experiments.

## Reranker dials

Five retrieval dials drive the Layer 5.3 cross-encoder
([retrieval.md](retrieval.md#cross-encoder-reranking)):

| Dial | Type | `None` means | Env seed |
|---|---|---|---|
| `use_reranking` | `Option<bool>` | `RERANK_ENABLED_DEFAULT`: the layer is skipped | `VELD_DIALS_USE_RERANKING` |
| `rerank_count` | `Option<usize>`, clamped to 1..=200 | `RERANK_COUNT_DEFAULT` (30) candidates, whatever `max_results` is; a set value is the budget itself | `VELD_DIALS_RERANK_COUNT` |
| `rerank_pool` | `Option<usize>`, clamped to 10..=500 | Layer 4 keeps `RERANK_POOL_DEFAULT` (50) fused candidates for the layer; never fewer than `rerank_count` | `VELD_DIALS_RERANK_POOL` |
| `ce_blend` | `Option<f32>`, clamped to 0..=1 | each query shape takes its own cross-encoder share (`ce_blend_<shape>`, else `constants::CE_BLEND_*`); a set value is the share for every shape, and a decomposed query never takes less than its own | `VELD_TUNE_CE_BLEND` |
| `rerank_model` | `Option<String>`, a registry id | the process-wide model: `VELD_CROSS_ENCODER`, else `ms-marco-MiniLM-L-6-v2` | `VELD_DIALS_RERANK_MODEL` |

Depth takes all three of `rerank_pool`, `rerank_count` and `ce_blend`. On the LoCoMo
gate a quarter of all gold sits between rank 11 and rank 100. A larger `rerank_count`
cannot reach gold that Layer 4 already cut, and at a small share the cross-encoder moves a
candidate a few places, not from rank 40 into the top ten. Each candidate in the budget is one
cross-encoder forward pass, so latency grows with `rerank_count`. The shipped 0.5 share over the
top 30 of 50 was chosen by a sweep on the hold-out (2026-11-18): against the earlier 18% over 20 of
30 it gained p@1 +0.026 and MRR +0.023, and a share of 1.0, or a depth of 50 over a pool of 100,
gained no more.

`rerank_model` is applied when the dials are loaded at startup and on every
`PUT /api/dials`: the user's `CrossEncoderReranker` switches to the named
model, keeps every model it has selected before loaded, and pre-fetches a new
one in the background. `sanitized()` drops an id the registry does not know, and
a model that cannot be built clears the dial before it is stored, so
`GET /api/dials` never names a model that is not reranking. Both dials default to
`None`: the shipped pipeline is unchanged until someone turns them.

The recall gate records the model, cap, pool and blend it measured under
(`RerankSetting` in `src/recall_harness/report.rs`) and refuses to gate across
them. `recall.yml` takes `rerank_model`, `rerank_count`, `rerank_pool` and
`ce_blend` as dispatch inputs for a comparison run (`record=true`). The baseline
is `ms-marco-MiniLM-L-6-v2` at cap 30 with the shipped pool and blend, which is
also the parity arm against upstream shodh-memory. It replaced
`mxbai-rerank-xsmall-v1` at cap 20 on 2026-10-28: measured back to back on one
machine on the LoCoMo gate, ms-marco at 30 gave recall@10 0.5994 against 0.5589
and p50 505 ms against 647 ms.

Selectable models (`src/embeddings/cross_encoder.rs`). Two are pinned to a
revision and verified by SHA-256 before they load; the rest follow their
repository's `main` branch and should be pinned before they are relied on for a
measurement.

| Registry id | Params | Licence | Pinned |
|---|---|---|---|
| `mxbai-rerank-xsmall-v1` | 70 M | Apache-2.0 | `b5c6e9da` |
| `ms-marco-MiniLM-L-6-v2` (default, parity arm) | 22 M | Apache-2.0 | `233902d2` |
| `mxbai-rerank-base-v1` | 184 M | Apache-2.0 | no |
| `mxbai-rerank-large-v1` | 435 M | Apache-2.0 | no |
| `jina-reranker-v1-tiny-en` | 33 M | Apache-2.0 | no |
| `jina-reranker-v1-turbo-en` | 37 M | Apache-2.0 | no |
| `bge-reranker-v2-m3` (hooman650 ONNX export) | 568 M | Apache-2.0 | no |
| `jina-reranker-v2-base-multilingual` | 278 M | CC-BY-NC-4.0 (non-commercial; never a default) | no |

Each entry's licence is the `license` field of its `CrossEncoderConfig`, as the
model card declared it at the revision recorded here.

## Forward-compatible serialisation

Every field in `CognitiveDials` carries `#[serde(default)]` so older
persisted blobs decode forward-compatibly when new dials land. The
sanitisation pass clamps each retrieval dial to its valid range
(`None` is always valid) before the value reaches the engine — a corrupt
or out-of-range write cannot destabilise retrieval.

## Why dials, not just config

`ServerConfig` and the `VELD_*` env vars are *startup-time* knobs. Dials are
the *runtime* surface for things that benefit from being tweaked while the
server is live:

- Quick A/B sweeps without a restart.
- Spine-driven automated tuning that wants to push a new RRF k or
  cross-encoder budget every few minutes based on quality signals.
- Per-user overrides — every user's dials are independent.

The boundary is: structural choices (storage backend, embedder URL, bind
address) stay in config; behavioural-tuning choices (rerank budget, decay
factor, refiner mode) live in dials.

## Orphan repair mode

One runtime switch is process-wide rather than per user, so it is not a dial: the orphan
repair, which embeds and indexes memories stored without a vector at tenant load, in heavy
maintenance and on `` `POST /api/index/repair` ``. `VELD_ORPHAN_REPAIR` sets it at start:

| Mode | Effect |
|---|---|
| `on` (default) | Repairs run as they always have. |
| `off` | No repair starts on its own; one already running on its own stops before its next memory. `POST /api/index/repair` still runs. |
| `pause` | No repair starts; a running one saves its progress and waits before its next memory. `on` resumes it; `off` stops it unless it was requested. |

`` `GET /api/index/repair/mode` `` reads the mode and `` `POST /api/index/repair/mode` `` with
`{"mode": "on" | "off" | "pause"}` changes it until the process restarts. Both need an API key
and a loopback peer; any other peer gets 403. While a repair waits, the thread that runs it
waits too: a repair begun at tenant load holds that tenant's load, and one begun in
maintenance holds the maintenance pass, every later tenant's included, until the mode changes.

## See also

- [Retrieval pipeline](retrieval.md) — the 20-signal pipeline whose
  cross-encoder / RRF / refiner knobs the retrieval dials override.
- [Consolidation](consolidation.md) — the plasticity dials gate the
  reconsolidation paths that run inside `run_maintenance`.
- [Instance registry](instance-registry.md) — sibling subsystem that the
  monitor's other tabs read from.
