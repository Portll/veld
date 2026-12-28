# Change records

A change record is one memory per unit of version-control history. A Git commit is one
unit; a Nota ring is another. Both sources write change records through
`` `POST /api/upsert` `` in one shape, so recall treats a commit and a ring alike and a
source can resend its history without making duplicates.

This page is the contract between the server and the senders. The server tests that pin it
are the `a_change_record_*` and `a_tree_recalls_its_own_ring_first_and_still_sees_the_other_trees`
tests in [tests/handler_tests.rs](https://github.com/Portll/veld/blob/main/tests/handler_tests.rs).

## Fields

Every field is a field of `UpsertRequest`
([src/handlers/remember.rs](https://github.com/Portll/veld/blob/main/src/handlers/remember.rs)).

| Field | Git | Nota |
|---|---|---|
| source | `git` | `nota` |
| `external_id` | `git:<owner/name>:<full 40-hex commit sha>` | `nota:<repository slug>:<ring id>` |
| `repo` | `owner/name` from the origin remote | the repository slug (Nota calls a project a habitat) |
| `branch` | the branch the commit is filed under; omitted when unknown | the tree's name (a tree is Nota's named, registered worktree) |
| `changed_by` | commit author name | the gardener's id (a gardener is Nota's stable identity for a person or agent) |
| `created_at` | commit author date | the ring's date |
| `change_reason` | the value of an `Intent:` trailer when present | the ring's intent |
| `tags` | `git`, `commit` | `nota`, `ring` |
| `content` | the layout below, first word `Commit` | the layout below, first word `Ring` |

The source is not a request field of its own. It is the first segment of `external_id` and
the first tag.

`created_at` is an RFC 3339 timestamp. Fields the table does not list (`memory_type`,
`change_type`, `writer`, `entities`, `episode_id`, `agent_id`) are not part of the contract;
a sender that omits them gets the upsert defaults.

## Content layout

The content is built the same way on every send, so a resend of an unchanged unit is
byte-identical:

```text
Commit <short id> on <branch> of <repo> by <author>

<subject>

<body, when present>

Intent: <intent>            (only when present)

Files changed:
<one path per line>         (only when any)
```

- The first line omits `on <branch>` when the branch is unknown.
- A Nota ring uses the same layout with `Ring` as the first word, the tree as `<branch>`,
  the repository slug as `<repo>` and the gardener's id as `<author>`.
- `<short id>` is the first 12 characters of the commit sha or ring id, a fixed length so
  the content of a record already stored never changes as the repository grows. The full
  id is in `external_id`.
- A sender that re-sends a record first reads it with `` `GET /api/memory/by-external-id` ``
  and skips the send when the stored `content_sha256` equals the new content's, because an
  upsert of identical content still adds a revision.
- Paragraphs are separated by one blank line. A paragraph that is absent is left out
  together with its blank line.
- `Intent:` carries the same value as `change_reason`.

The server stores the content after credential redaction
(`redact_content_for_storage`, [src/redaction.rs](https://github.com/Portll/veld/blob/main/src/redaction.rs)),
which leaves content without credentials unchanged.

## Identity and idempotency

`external_id` is the identity. The upsert handler
([src/handlers/remember.rs:2876](https://github.com/Portll/veld/blob/main/src/handlers/remember.rs#L2876))
calls `MemorySystem::upsert_with_provenance_journaled`, which looks the id up under the
per-user write lock
([src/memory/mod.rs:8146](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8146)),
so two concurrent sends of one unit cannot both create a memory.

**First send.** No memory carries the `external_id`, so one is created
([src/memory/mod.rs:8255](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8255))
with `version` 1, `created_at` set from the request, and `repo` and `branch` recorded as the
memory's place. The response is `{"id", "success": true, "was_update": false, "version": 1}`.
`changed_by` and `change_reason` are not stored on a created memory: the create path takes
neither.

**Resend, content identical.** The memory is found and updated in place
([src/memory/mod.rs:8149](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8149)).
The send is not a no-op:

- `Memory::update_content`
  ([src/memory/types.rs:2512](https://github.com/Portll/veld/blob/main/src/memory/types.rs#L2512))
  appends a `MemoryRevision` to `history` whose `previous_content` is the content as stored
  before the send (here equal to the new content), with this send's `changed_by` and
  `change_reason`, and increments `version`.
- The memory keeps its vectors when its content is unchanged, it has an embedding and it is
  indexed (`keeps_vectors`,
  [src/memory/mod.rs:8152](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8152)).
- `created_at` is overwritten with the request's value
  ([src/memory/mod.rs:8169](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8169));
  `repo` and `branch` follow the rules under [Branch](#branch).
- Tags are replaced by the tags of this send when that list is non-empty
  ([src/memory/mod.rs:8188](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8188)).
  The list is the sent tags plus the tags Veld derives from the content.
- The graph episode is rebuilt from this send.

The response carries the same `id`, `"was_update": true`, and the new `version` (2 after
one resend). There is still exactly one memory for the `external_id`.

**Resend, content changed.** As above, and in addition the old vectors are dropped
([src/memory/mod.rs:8196](https://github.com/Portll/veld/blob/main/src/memory/mod.rs#L8196)),
the memory leaves the vector indexes, and it rejoins the embed queue for vectors of the new
content. `history` holds the replaced content.

A memory's `history` is held on the stored record (`Memory::history`). No route in
[src/handlers/router.rs](https://github.com/Portll/veld/blob/main/src/handlers/router.rs)
returns it.

## Scope

`repo` and `branch` are the memory's place
(`RichContext::repo_slug` and `RichContext::repo_branch`,
[src/memory/types.rs](https://github.com/Portll/veld/blob/main/src/memory/types.rs)).
Recall uses the place in two ways.

**Preference.** `` `POST /api/recall` `` and `` `POST /api/proactive_context` `` accept
`scope: {"repo", "branch"}`, where the question is asked from. With the `scope_boost` dial
above 0, every candidate is multiplied by `1 + scope_boost * agreement`
(`RecallScope::agreement`,
[src/memory/types.rs:3621](https://github.com/Portll/veld/blob/main/src/memory/types.rs#L3621)):
agreement is 1 in the scope's repository on the scope's branch (or anywhere in the
repository when the scope names no branch), 0.5 in the repository on another branch or with
no branch recorded, and 0 elsewhere. The repository is compared ASCII case-insensitively and
the branch exactly. A change record written with its tree as `branch` is therefore ranked
above the same repository's records from other trees when recall is asked from that tree,
and the other trees' records are still returned. The dial defaults to 0; see
[Cognitive dials](dials.md#scope-preference).

**Filter.** `repo` on the same routes is a hard filter: only memories whose repository
matches, ASCII case-insensitively, are returned, and a memory with no repository does not
match. There is no branch filter; a branch only ranks.

## Branch

- `branch` is accepted only with `repo`. A request with `branch` and no `repo` is refused
  with 400 (`validate_write_branch`,
  [src/handlers/remember.rs:2716](https://github.com/Portll/veld/blob/main/src/handlers/remember.rs#L2716)).
- Repository and branch are written together. An update that sends `repo` replaces the
  stored repository and branch, so a `repo` sent without `branch` clears the stored branch,
  even when the repository is the same one (`UpsertRequest::repo`,
  [src/handlers/remember.rs:614](https://github.com/Portll/veld/blob/main/src/handlers/remember.rs#L614)).
- An update that sends neither keeps both.

A Git sender that does not know a commit's branch omits `branch`. Because it still sends
`repo`, a resend without a branch clears a branch recorded by an earlier send.

## Nota

Nota does not send change records yet. This page is the target for it. When it does, a ring
is sent with these values:

| Field | Nota |
|---|---|
| `external_id` | `nota:<repository slug>:<ring id>` |
| `repo` | the repository slug (the habitat) |
| `branch` | the tree's name |
| `changed_by` | the gardener's id |
| `created_at` | the ring's date |
| `change_reason` | the ring's intent |
| `tags` | `nota`, `ring` |
| `content` | the layout above, first word `Ring` |
