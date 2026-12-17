#!/usr/bin/env python3
"""Build the `scoped` recall suite: can retrieval tell which project or branch is asking?

An agent working inside a project rarely names it. "What is the API rate limit?"
has a different right answer in every repository, and nothing in the question says
which one. This suite measures that case.

Every gold memory has TWINS: the same sentence, written in other projects (or on
another branch of one project), differing only in its value. The project and the
branch are carried in the memory's tags (`project:<name>`, `branch:<name>`) and in
each case's `scope`, never in the memory's text or in the question. No lexical or
semantic signal separates a gold from its twins, so only scope can.

Kinds, named by the case id's second part:
  proj    the same fact in each of 6 projects; asked once from each. A retriever
          that ignores scope scores 1/6 p@1 in expectation.
  branch  the same fact on two branches of one project; asked once from each.
          Chance is 1/2.
  cross   a fact that exists in ONE project, asked from another. Scope must not
          hide it: a hard scope filter scores 0 here, a scope-blind retriever is
          unaffected. This is the cost side of any scope boost.

`scope` on a case is the project and branch the question is asked from. A harness
that does not read `scope` runs the suite scope-blind, which is the floor.

Cases are split by template into `sc-dev-*` (tune on these) and `sc-ho-*` (report
these), so no sentence frame appears on both sides.

Deterministic (fixed seed). Stdlib only.

Usage:
    python benchmarks/build_scoped_suite.py
Writes tests/recall/corpora/scoped.jsonl and tests/recall/scoped_cases.jsonl.
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

SEED = 20261217
CORPUS_ID = "scoped"
ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "tests/recall/corpora/scoped.jsonl"
CASES_PATH = ROOT / "tests/recall/scoped_cases.jsonl"

PROJECTS = ["ledgerline", "tidepool", "orchard", "beacon", "quillpad", "harbour"]
BRANCHES = ("main", "release")
HOLDOUT_EVERY = 3  # every third template of a kind is held out

# (statement with {v}, question, six values, category, memory_type).
# The statement and the question never name a project.
PROJECT_FACTS = [
    ("The public API allows {v} requests per minute per key.",
     "What is the API rate limit per key?",
     ["60", "100", "250", "500", "1200", "3000"], "entity", "observation"),
    ("Database migrations are run with {v}.",
     "Which tool runs the database migrations?",
     ["sqlx", "diesel", "refinery", "flyway", "alembic", "goose"], "code", "observation"),
    ("Staging deploys from the {v} branch.",
     "Which branch does staging deploy from?",
     ["develop", "staging", "release", "main", "next", "candidate"], "decision", "decision"),
    ("The integration tests need {v} running locally.",
     "What has to be running locally for the integration tests?",
     ["Postgres", "Redis", "MinIO", "Kafka", "ClickHouse", "NATS"], "code", "observation"),
    ("Session tokens expire after {v} minutes.",
     "How long until a session token expires?",
     ["15", "30", "45", "60", "90", "120"], "entity", "observation"),
    ("The nightly job starts at {v} UTC.",
     "When does the nightly job start?",
     ["01:00", "02:30", "03:15", "04:00", "05:45", "23:30"], "temporal", "observation"),
    ("We chose {v} for background jobs because it needed no extra service.",
     "What did we choose for background jobs?",
     ["apalis", "sidekiq", "celery", "faktory", "oban", "river"], "decision", "decision"),
    ("Log lines are shipped to {v}.",
     "Where are the logs shipped?",
     ["Loki", "Datadog", "CloudWatch", "Honeycomb", "Elastic", "Axiom"], "entity", "observation"),
    ("The linter is {v}, run in the pre-commit hook.",
     "Which linter runs in the pre-commit hook?",
     ["clippy", "ruff", "eslint", "golangci-lint", "rubocop", "biome"], "code", "observation"),
    ("Uploads are capped at {v} MB.",
     "What is the upload size cap?",
     ["5", "10", "25", "50", "100", "250"], "entity", "observation"),
    ("The connection pool holds {v} connections.",
     "How many connections does the pool hold?",
     ["8", "16", "20", "32", "48", "64"], "entity", "observation"),
    ("Feature flags live in {v}.",
     "Where do the feature flags live?",
     ["LaunchDarkly", "Unleash", "a flags table", "flags.toml", "Flipt", "GrowthBook"],
     "entity", "observation"),
    ("Releases are cut every {v}.",
     "How often are releases cut?",
     ["Monday", "second Tuesday", "fortnight", "Thursday", "month", "sprint end"],
     "temporal", "observation"),
    ("The flaky end-to-end test was fixed by {v}.",
     "What fixed the flaky end-to-end test?",
     ["pinning the browser version", "seeding the clock", "waiting on the network idle event",
      "isolating the database per worker", "disabling animations", "retrying the login step once"],
     "multi_hop", "learning"),
    ("Secrets are read from {v} at start-up.",
     "Where are secrets read from at start-up?",
     ["Vault", "AWS Secrets Manager", "Doppler", "a sealed env file", "1Password", "SOPS"],
     "entity", "observation"),
    ("The build failed until we set {v}.",
     "What setting made the build pass?",
     ["LIBCLANG_PATH", "CARGO_BUILD_JOBS=1", "NODE_OPTIONS", "GOFLAGS=-mod=vendor",
      "PYTHONHASHSEED", "RUSTFLAGS"], "code", "error"),
    ("Requests time out after {v} seconds.",
     "What is the request timeout?",
     ["5", "10", "15", "30", "45", "60"], "entity", "observation"),
    ("We decided against {v} for the cache.",
     "What did we decide against for the cache?",
     ["memcached", "Redis Cluster", "an in-process LRU", "Varnish", "DragonflyDB", "Hazelcast"],
     "decision", "decision"),
    ("The CI runner image is {v}.",
     "Which CI runner image do we use?",
     ["ubuntu-22.04", "ubuntu-24.04", "macos-14", "debian-12", "alpine-3.20", "windows-2022"],
     "code", "observation"),
    ("Error reports go to {v}.",
     "Where do error reports go?",
     ["Sentry", "Bugsnag", "Rollbar", "GlitchTip", "Honeybadger", "Raygun"],
     "entity", "observation"),
    ("Schema changes need sign-off from the {v} team.",
     "Whose sign-off do schema changes need?",
     ["payments", "platform", "data", "security", "billing", "search"],
     "decision", "decision"),
    ("The default page size is {v} rows.",
     "What is the default page size?",
     ["20", "25", "50", "100", "200", "500"], "entity", "observation"),
    ("The slow query was fixed by an index on {v}.",
     "Which index fixed the slow query?",
     ["created_at", "merchant_id", "(tenant_id, status)", "email", "order_id", "updated_at"],
     "multi_hop", "learning"),
    ("Backups are kept for {v} days.",
     "How long are backups kept?",
     ["7", "14", "30", "60", "90", "365"], "temporal", "observation"),
    ("The API version header is {v}.",
     "What is the API version header called?",
     ["X-Api-Version", "Accept-Version", "X-Schema", "Api-Revision", "X-Contract", "Version"],
     "code", "observation"),
    ("Passwords are hashed with {v}.",
     "How are passwords hashed?",
     ["argon2id", "bcrypt", "scrypt", "PBKDF2", "yescrypt", "balloon"],
     "code", "observation"),
]

# (statement with {v}, question, (value on main, value on release), category, memory_type).
BRANCH_FACTS = [
    ("The minimum supported runtime is {v}.", "What is the minimum supported runtime?",
     ("1.84", "1.78"), "code", "observation"),
    ("The config file is named {v}.", "What is the config file named?",
     ("settings.toml", "config.yaml"), "code", "observation"),
    ("The health endpoint is {v}.", "What is the health endpoint?",
     ("/healthz", "/health"), "entity", "observation"),
    ("Export writes {v} files.", "What file format does export write?",
     ("Parquet", "CSV"), "entity", "observation"),
    ("The retry limit is {v} attempts.", "What is the retry limit?",
     ("5", "3"), "entity", "observation"),
    ("Auth uses {v} tokens.", "Which token type does auth use?",
     ("PASETO", "JWT"), "decision", "decision"),
    ("The queue table is called {v}.", "What is the queue table called?",
     ("jobs_v2", "jobs"), "code", "observation"),
    ("The default log level is {v}.", "What is the default log level?",
     ("info", "warn"), "entity", "observation"),
    ("Search is backed by {v}.", "What backs search?",
     ("Tantivy", "Postgres full-text"), "decision", "decision"),
    ("The storage engine is {v}.", "Which storage engine is in use?",
     ("redb", "RocksDB"), "decision", "decision"),
    ("The CLI entry point is {v}.", "What is the CLI entry point?",
     ("src/cli/main.rs", "src/main.rs"), "code", "observation"),
    ("Webhooks are signed with {v}.", "How are webhooks signed?",
     ("Ed25519", "HMAC-SHA256"), "code", "observation"),
]

# (statement, question, category, memory_type). One project holds each; another asks.
CROSS_FACTS = [
    ("Rotating the signing key means publishing the new public key a week before the switch.",
     "How do we rotate the signing key?", "decision", "decision"),
    ("The vendor's sandbox resets every Sunday, so fixtures created there do not last.",
     "Why do the vendor sandbox fixtures disappear?", "multi_hop", "learning"),
    ("A 409 from the ledger means the idempotency key was reused with a different body.",
     "What does a 409 from the ledger mean?", "entity", "observation"),
    ("The shared design tokens are published as the package ui-tokens.",
     "Which package publishes the shared design tokens?", "code", "observation"),
    ("Timezone bugs came from storing local time; everything is UTC at rest since the fix.",
     "What caused the timezone bugs?", "multi_hop", "learning"),
    ("The mobile client pins the certificate, so a renewal needs an app release first.",
     "Why does a certificate renewal need an app release?", "multi_hop", "learning"),
    ("Dependabot pull requests are reviewed together on Fridays.",
     "When are Dependabot pull requests reviewed?", "temporal", "observation"),
    ("The data warehouse is rebuilt from the event log, never patched by hand.",
     "How is the data warehouse corrected?", "decision", "decision"),
    ("Protobuf field numbers are never reused after a field is removed.",
     "What is the rule for removed protobuf fields?", "decision", "decision"),
    ("The load balancer drops idle connections at 350 seconds.",
     "When does the load balancer drop idle connections?", "entity", "observation"),
    ("Customer exports over a million rows go through the batch path.",
     "Which path handles very large customer exports?", "entity", "observation"),
    ("The audit trail is append-only and lives in its own schema.",
     "Where does the audit trail live?", "entity", "observation"),
    ("An out-of-memory kill in CI was the linker; one build job fixed it.",
     "What fixed the out-of-memory kill in CI?", "multi_hop", "error"),
    ("The style guide forbids abbreviations in public type names.",
     "What does the style guide say about abbreviations?", "decision", "decision"),
    ("Incident reviews are written within five working days.",
     "How soon is an incident review written?", "temporal", "observation"),
    ("The geocoder is rate limited upstream, so results are cached for a day.",
     "Why are geocoder results cached?", "multi_hop", "learning"),
    ("Third-party scripts are loaded only after consent is recorded.",
     "When are third-party scripts loaded?", "decision", "decision"),
    ("The payment provider retries webhooks for three days.",
     "How long does the payment provider retry webhooks?", "temporal", "observation"),
    ("Large fixtures are stored with Git LFS and skipped on shallow clones.",
     "How are large fixtures stored?", "code", "observation"),
    ("The on-call handbook is the wiki page named Runbook Zero.",
     "Where is the on-call handbook?", "entity", "observation"),
    ("Money is stored as integer minor units with the currency beside it.",
     "How is money stored?", "decision", "decision"),
    ("The email templates are compiled at build time, not at send time.",
     "When are the email templates compiled?", "temporal", "observation"),
    ("Tenant ids are UUIDv7 so that inserts stay ordered.",
     "Why are tenant ids UUIDv7?", "multi_hop", "learning"),
    ("The public changelog is generated from merged pull request titles.",
     "How is the public changelog produced?", "code", "observation"),
]

# One unscoped filler per project that names it, so a project's name in a tag is not
# the only place the name occurs in the store.
FILLERS = [
    "{p}: the README was rewritten for new contributors.",
    "{p}: sprint planning moved to Wednesday mornings.",
    "{p}: the repository was moved to the new organisation.",
]


def split_of(index: int) -> str:
    return "ho" if index % HOLDOUT_EVERY == HOLDOUT_EVERY - 1 else "dev"


def build() -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    start = datetime(2026, 2, 2, 9, 0, tzinfo=timezone.utc)
    corpus: list[dict] = []
    cases: list[dict] = []

    def stamp() -> str:
        # Spread over 120 days so that no project's twin is reliably the newest.
        when = start + timedelta(minutes=rng.randrange(0, 120 * 24 * 60))
        return when.strftime("%Y-%m-%dT%H:%M:%SZ")

    def memory(mem_id: str, content: str, memory_type: str, project: str, branch: str) -> None:
        corpus.append({
            "id": mem_id,
            "content": content,
            "memory_type": memory_type,
            "tags": ["claude-code", f"project:{project}", f"branch:{branch}"],
            "created_at": stamp(),
        })

    def case(case_id: str, category: str, query: str, gold: str, project: str, branch: str) -> None:
        cases.append({
            "id": case_id,
            "category": category,
            "query": query,
            "fixture_corpus_id": CORPUS_ID,
            "relevant": [{"corpus_item_id": gold, "grade": 3}],
            "scope": {"project": project, "branch": branch},
        })

    for t, (statement, question, values, category, memory_type) in enumerate(PROJECT_FACTS):
        assert len(values) == len(PROJECTS) and len(set(values)) == len(values), statement
        order = values[:]
        rng.shuffle(order)
        for project, value in zip(PROJECTS, order):
            mem_id = f"sc-proj-{t:02d}-{project}"
            memory(mem_id, statement.format(v=value), memory_type, project, "main")
            case(f"sc-{split_of(t)}-proj-{t:02d}-{project}", category, question, mem_id,
                 project, "main")

    for t, (statement, question, values, category, memory_type) in enumerate(BRANCH_FACTS):
        assert values[0] != values[1], statement
        project = PROJECTS[t % len(PROJECTS)]
        for branch, value in zip(BRANCHES, values):
            mem_id = f"sc-branch-{t:02d}-{branch}"
            memory(mem_id, statement.format(v=value), memory_type, project, branch)
            case(f"sc-{split_of(t)}-branch-{t:02d}-{branch}", category, question, mem_id,
                 project, branch)

    for t, (statement, question, category, memory_type) in enumerate(CROSS_FACTS):
        holder = PROJECTS[t % len(PROJECTS)]
        asker = PROJECTS[(t + 1 + t // len(PROJECTS)) % len(PROJECTS)]
        assert holder != asker, statement
        mem_id = f"sc-cross-{t:02d}"
        memory(mem_id, statement, memory_type, holder, "main")
        case(f"sc-{split_of(t)}-cross-{t:02d}", category, question, mem_id, asker, "main")

    for project in PROJECTS:
        for n, filler in enumerate(FILLERS):
            corpus.append({
                "id": f"sc-note-{project}-{n}",
                "content": filler.format(p=project),
                "memory_type": "observation",
                "tags": ["claude-code", project],
                "created_at": stamp(),
            })

    corpus.sort(key=lambda item: (item["created_at"], item["id"]))
    return corpus, cases


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def check(corpus: list[dict], cases: list[dict]) -> None:
    """The properties the suite's reading depends on. Fails loudly if a template breaks one."""
    by_id = {item["id"]: item for item in corpus}
    assert len(by_id) == len(corpus), "duplicate corpus id"
    assert len({c["id"] for c in cases}) == len(cases), "duplicate case id"
    scoped = [item for item in corpus if not item["id"].startswith("sc-note-")]
    for item in scoped:
        lowered = item["content"].lower()
        assert not any(p in lowered for p in PROJECTS), f"{item['id']} names a project"
    for c in cases:
        assert not any(p in c["query"].lower() for p in PROJECTS), f"{c['id']} names a project"
        (rel,) = c["relevant"]
        gold = by_id[rel["corpus_item_id"]]
        kind = c["id"].split("-")[2]
        scope_tags = {f"project:{c['scope']['project']}", f"branch:{c['scope']['branch']}"}
        if kind == "cross":
            assert not scope_tags <= set(gold["tags"]), f"{c['id']}: gold is inside the scope"
            continue
        assert scope_tags <= set(gold["tags"]), f"{c['id']}: gold is outside the scope"
        stem = gold["id"].rsplit("-", 1)[0]
        twins = [m for m in scoped if m["id"].rsplit("-", 1)[0] == stem and m["id"] != gold["id"]]
        assert len(twins) == (len(PROJECTS) - 1 if kind == "proj" else 1), c["id"]
        asked = words(c["query"])
        for twin in twins:
            assert len(asked & words(twin["content"])) == len(asked & words(gold["content"])), (
                f"{c['id']}: a twin shares more or fewer words with the question than the gold"
            )
            assert twin["content"] != gold["content"], f"{c['id']}: twin equals gold"
            assert twin["memory_type"] == gold["memory_type"], c["id"]
            assert not scope_tags <= set(twin["tags"]), f"{c['id']}: twin shares the scope"


def main() -> None:
    corpus, cases = build()
    check(corpus, cases)
    CORPUS_PATH.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in corpus))
    CASES_PATH.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    kinds: dict[str, int] = {}
    for c in cases:
        key = "-".join(c["id"].split("-")[1:3])
        kinds[key] = kinds.get(key, 0) + 1
    print(f"{len(corpus)} memories, {len(cases)} cases: {dict(sorted(kinds.items()))}")


if __name__ == "__main__":
    main()
