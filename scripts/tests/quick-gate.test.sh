#!/usr/bin/env bash
# Tests for scripts/quick-select.sh and the --quick mode of scripts/test-local.sh.
# The selector runs against this checkout with synthetic path lists; the gate runs in a
# throwaway repository with a stub cargo, so nothing compiles.
#
# Usage: bash scripts/tests/quick-gate.test.sh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
failed=0

check() { # name expected actual
  if [[ "$2" == "$3" ]]; then
    echo "ok - $1"
  else
    printf 'not ok - %s\n  expected: %s\n  actual:   %s\n' "$1" "$2" "$3"
    failed=$((failed + 1))
  fi
}

check_has() { # name needle haystack
  if [[ "$3" == *"$2"* ]]; then echo "ok - $1"; else check "$1" "...$2..." "$3"; fi
}

scans='^(scan|lib-test)'$'\t'

# The plan for the given paths on one line, notes reduced to their path, source scans left out.
plan() {
  printf '%s\n' "$@" | "$repo_root/scripts/quick-select.sh" | { grep -vE "$scans" || true; } \
    | awk -F'\t' '{ printf "%s%s%s", sep, $1, ($2 == "" ? "" : " " $2); sep = ", " }'
}

check "a module with tests runs its own tests" \
  "lint, lib memory::write_gate" "$(plan src/memory/write_gate.rs)"
check "mod.rs selects the module directory" \
  "lint, lib memory::gap_topology" "$(plan src/memory/gap_topology/mod.rs)"
check "a deleted file falls back to its top-level module" \
  "lint, lib recall_harness" "$(plan src/recall_harness/no_such_file.rs)"
check "a top-level module without tests falls back to the whole library" \
  "lint, lib-all" "$(plan src/constants.rs)"
check "a file with feature-gated tests falls back to its top-level module" \
  "lint, lib embeddings" "$(plan src/embeddings/zenoh_embedder.rs)"
check "a feature-gated module falls back to its top-level module" \
  "lint, lib storage" "$(plan src/storage/relational/postgres.rs)"
check "a handler change leaves the handler suite to GitHub" \
  "lint, lib handlers::health, note src/handlers/health.rs" "$(plan src/handlers/health.rs)"
check "a non-Rust file under src maps to its module" \
  "lint, lib handlers, note src/handlers/graph_view.html" "$(plan src/handlers/graph_view.html)"
check "the router runs every handler test, since several read its source" \
  "lint, lib handlers::router, lib handlers, note src/handlers/router.rs" "$(plan src/handlers/router.rs)"
check "a change to the handler suite runs it" \
  "lint, test handler_tests" "$(plan tests/handler_tests.rs)"
check "a changed integration test runs" \
  "lint, test ui_contracts" "$(plan tests/ui_contracts.rs)"
check "a deleted integration test is noted" \
  "lint, note tests/no_such_test.rs" "$(plan tests/no_such_test.rs)"
check "feature-gated integration tests are noted" \
  "lint, note tests/brutal_stress_tests.rs, note tests/zenoh_embed_test.rs" \
  "$(plan tests/brutal_stress_tests.rs tests/zenoh_embed_test.rs)"
check "a module outside the default build is noted" \
  "lint, note src/zenoh_transport/mod.rs" "$(plan src/zenoh_transport/mod.rs)"
check "the cli runs the veld binary's tests" "lint, bin veld" "$(plan src/cli.rs)"
check "a dependency change runs the whole library" "lint, lib-all" "$(plan Cargo.toml Cargo.lock)"
check "docs and workflows need no cargo" \
  "note README.md, note docs/src/intro.txt, note .github/workflows/ci.yml, note src/storage/README.md" \
  "$(plan README.md docs/src/intro.txt .github/workflows/ci.yml src/storage/README.md)"
check "a doc compiled into the crate is not documentation" \
  "lint, lib mcp::schema_conformance" "$(plan docs/src/reference/schemas.json)"
check "repeats collapse" \
  "lint, lib vector_db::pq, lib vector_db::hnsw" \
  "$(plan src/vector_db/pq.rs src/vector_db/hnsw.rs src/vector_db/pq.rs)"

for path in src/memory/write_gate.rs src/bin/recall_eval.rs src/cli.rs src/zenoh_transport/mod.rs; do
  check "$path selects every source scan" 5 \
    "$(echo "$path" | "$repo_root/scripts/quick-select.sh" | grep -cE "$scans")"
done
check "a docs change selects no source scan" 0 \
  "$(echo README.md | "$repo_root/scripts/quick-select.sh" | grep -cE "$scans" || true)"
while IFS=$'\t' read -r kind name; do
  case "$kind" in
    scan) found="$(ls "$repo_root/tests/$name.rs" 2>/dev/null || true)" ;;
    *) found="$(grep -rlE "fn ${name##*::}\(\)" "$repo_root/src" || true)" ;;
  esac
  check "$name exists" yes "$([[ -n "$found" ]] && echo yes || echo no)"
done < <(echo src/lib.rs | "$repo_root/scripts/quick-select.sh" | grep -E "$scans")

silent=0
while IFS= read -r path; do
  selection="$(plan "$path")"
  if [[ -z "$selection" || "$selection" == "lint" ]]; then
    echo "  selects nothing and says nothing: $path"
    silent=1
  fi
done < <(git -C "$repo_root" ls-files -- src tests benches build.rs Cargo.toml)
check "no tracked path is dropped in silence" 0 "$silent"

# The gate, with a stub cargo.

gate="$tmp/repo"
mkdir -p "$gate/scripts" "$gate/src" "$tmp/bin" "$tmp/tmp"
cp "$repo_root/scripts/"{test-local.sh,quick-select.sh,cargo-dev.sh,setup-libclang-env.sh} "$gate/scripts/"
cat >"$tmp/bin/cargo" <<EOF
#!/bin/sh
echo "\$*" >>"$tmp/cargo.log"
echo "\${CARGO_BUILD_INCREMENTAL:-}" >"$tmp/incremental"
[ "\$1" != "\${STUB_FAIL:-}" ]
EOF
cat >"$tmp/bin/rustc" <<'EOF'
#!/bin/sh
while [ "$1" != "-o" ]; do shift; done
printf '#!/bin/sh\n[ "%s" != "${STUB_FAIL:-}" ]\n' "$(basename "$2")" >"$2"
chmod +x "$2"
EOF
printf '#!/bin/sh\n' >"$tmp/bin/sccache"
chmod +x "$tmp/bin/"*
printf '#[test]\nfn t() {}\n' >"$gate/src/alpha.rs"
git_gate() { git -C "$gate" -c core.hooksPath=/dev/null "$@"; }
git_gate init --quiet
git_gate add -A
git_gate commit --quiet -m base
base="$(git -C "$gate" rev-parse HEAD)"
git_gate update-ref refs/remotes/origin/main "$base"

commit_change() { # path
  git_gate reset --quiet --hard "$base"
  mkdir -p "$(dirname "$gate/$1")"
  echo "// changed" >>"$gate/$1"
  git_gate add -A
  git_gate commit --quiet -m change
}

run_gate() {
  : >"$tmp/cargo.log"
  status=0
  output="$(env -u QUICK_SELECT_ROOT PATH="$tmp/bin:$PATH" TMPDIR="$tmp/tmp" \
    CARGO_TARGET_DIR="$tmp/target" "$@" "$gate/scripts/test-local.sh" --quick 2>&1)" || status=$?
  calls="$(cut -d' ' -f1 "$tmp/cargo.log" | tr '\n' ' ')"
}

commit_change src/alpha.rs
run_gate
check "a source change is green" 0 "$status"
check "it runs fmt, one clippy and one nextest" "fmt clippy nextest " "$calls"
check "it builds incrementally" true "$(cat "$tmp/incremental")"
check_has "nextest gets the module filter" \
  "--lib -E (binary_id(veld) & (test(/^alpha::/) | test(=redaction::tests::every_capping" "$(cat "$tmp/cargo.log")"
check_has "the gate says what GitHub still runs" "left to GitHub CI" "$output"

run_gate STUB_FAIL=nextest
check "a failing test is red" 1 "$status"
run_gate STUB_FAIL=orphan_modules
check "a failing source scan is red" 1 "$status"
run_gate STUB_FAIL=clippy
check "a failing clippy is red" 1 "$status"

mkdir "$tmp/tmp/veld-test-local-quick.lock"
echo "$$ peer" >"$tmp/tmp/veld-test-local-quick.lock/owner"
run_gate
check "a held quick lock is busy" 3 "$status"
rm -r "$tmp/tmp/veld-test-local-quick.lock"

commit_change README.md
run_gate
check "a docs change is green" 0 "$status"
check "a docs change runs no cargo" "" "$calls"

git_gate reset --quiet --hard "$base"
run_gate
check_has "an unknown change runs every library test" \
  "--lib -E binary_id(veld)" "$(cat "$tmp/cargo.log")"

if ((failed)); then
  echo "$failed failed"
  exit 1
fi
echo "all passed"
