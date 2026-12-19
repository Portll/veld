#!/usr/bin/env bash
# Maps changed paths (stdin, one per line, from the repository root) to the default-feature
# tests scripts/test-local.sh --quick runs. Runs no cargo. Prints tab-separated lines:
#   lint                   the change reaches a crate this gate compiles: run fmt and clippy
#   lib     <module>       library tests whose path starts with <module>
#   lib-all                every library test
#   test    <name>         the integration test tests/<name>.rs
#   bin     <name>         the unit tests of that binary
#   lib-test <path>        the one library test of that full name
#   scan    <name>         tests/<name>.rs, which reads src/ as text and builds with rustc alone
#   note    <path> <why>   a path no test was selected for, or whose tests are left to GitHub
set -euo pipefail

root="${QUICK_SELECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# Code and tests behind these features are absent from a default build.
gated='feature = "(zenoh|fortress|python|stress|embedded-docs|mssql|postgres|telemetry)"'

emit() {
  local IFS=$'\t'
  printf '%s\n' "$*"
}

# True when a file among the arguments, or under a directory among them, has a test a default
# build runs. A filter that matches nothing passes unnoticed beside one that does.
has_tests() {
  local file tests ignored
  while IFS= read -r file; do
    if grep -qE "cfg\(all\(test, $gated" "$file"; then continue; fi
    tests="$(grep -cE '#\[(tokio::)?test[](]' "$file" || true)"
    ignored="$(grep -cE '#\[ignore' "$file" || true)"
    if ((tests > ignored)); then return 0; fi
  done < <(find "$@" -type f -name '*.rs' 2>/dev/null)
  return 1
}

# True when the parent of src/<module> declares it behind a non-default feature.
gated_declaration() {
  local module="$1" parent declaration
  parent="$(dirname "$module")"
  declaration="$(grep -hsB1 -E "^(pub(\([a-z]+\))? )?mod $(basename "$module");" \
    "$root/src/$parent.rs" "$root/src/$parent/mod.rs" || true)"
  grep -qE "$gated" <<<"$declaration"
}

select_module() {
  local path="$1" rel="${1#src/}" top module
  top="${rel%%/*}"
  top="${top%.rs}"
  case "$top" in
    zenoh_transport | fortress | python)
      emit note "$path" "compiled only under its own feature, not in the default build"
      return
      ;;
    lib)
      emit lib-all
      return
      ;;
  esac

  module="${rel%.rs}"
  case "$rel" in
    */mod.rs) module="${rel%/mod.rs}" ;;
    *.rs) ;;
    *) module="$(dirname "$rel")" ;;
  esac
  if [[ "$module" == "." ]]; then
    emit lib-all
    return
  fi
  if ! has_tests "$root/src/$module.rs" "$root/src/$module" \
    || gated_declaration "$module"; then
    module="$top"
  fi
  if has_tests "$root/src/$module.rs" "$root/src/$module"; then
    emit lib "${module//\//::}"
  else
    emit lib-all
  fi
}

select_bin() {
  local path="$1" name="$2"
  if has_tests "$root/$path"; then
    emit bin "$name"
  else
    emit note "$path" "clippy only: the binary has no tests"
  fi
}

select_test() {
  local path="$1" name
  name="$(basename "$path" .rs)"
  if [[ ! -f "$root/$path" ]]; then
    emit note "$path" "deleted"
  elif grep -qE "^#!?\[cfg\(.*$gated" "$root/$path" \
    || grep -A3 "^name = \"$name\"$" "$root/Cargo.toml" | grep -q '^required-features'; then
    emit note "$path" "compiled only under a non-default feature"
  elif ! has_tests "$root/$path"; then
    emit note "$path" "clippy only: every test in it is ignored"
  else
    emit test "$name"
  fi
}

# Tests that read every file under src/, so a change to any module can fail them.
select_source_scans() {
  emit scan engine_refusal_ratchet
  emit scan orphan_modules
  emit scan rocksdb_ratchet
  emit lib-test redaction::tests::every_capping_path_redacts_before_it_caps
  emit lib-test recall_harness::runner::tests::every_ablation_arm_flag_is_read_in_src_or_declared_unavailable
}

select_path() {
  local path="$1" name
  case "$path" in
    docs/src/reference/schemas.json) emit lint; emit lib mcp::schema_conformance ;;
    manifests/llm-hosts.json) emit lint; emit lib llm_hosts ;;
    *.md | docs/* | .github/*) emit note "$path" "documentation or workflow: no cargo" ;;
    src/cli.rs) emit lint; select_bin "$path" veld ;;
    src/bin/*.rs)
      emit lint
      name="$(basename "$path" .rs)"
      select_bin "$path" "${name//_/-}"
      ;;
    src/*)
      emit lint
      select_module "$path"
      case "$path" in
        # Tests across the handlers read its source.
        src/handlers/router.rs) emit lib handlers ;;
      esac
      case "$path" in
        # As an integration test it builds the library again and links every binary.
        src/handlers/* | src/server.rs) emit note "$path" "handler_tests covers it: left to GitHub" ;;
      esac
      ;;
    tests/recall/*)
      emit lint
      emit lib recall_harness
      emit note "$path" "recall_engine_parity also replays it: left to GitHub"
      ;;
    tests/fixtures/persisted_layout/*) emit lint; emit test persisted_layout ;;
    tests/fixtures/tls/*) emit lint; emit lib replication ;;
    tests/datasets/*) emit lint; emit test dataset_loader ;;
    tests/*/*) emit lint; emit lib-all ;;
    tests/*.rs) emit lint; select_test "$path" ;;
    benches/*) emit lint; emit note "$path" "clippy only: the bench build is left to GitHub" ;;
    status-core/*) emit lint; emit bin veld ;;
    veld-py/*) emit lint; emit note "$path" "fmt only: maturin builds it, at release" ;;
    Cargo.toml | Cargo.lock | build.rs | .cargo/* | .config/* | proptest-regressions/*)
      emit lint
      emit lib-all
      ;;
    *) emit note "$path" "outside the veld crate: no cargo" ;;
  esac
  case "$path" in
    src/*.rs) select_source_scans ;;
  esac
}

while IFS= read -r path; do
  [[ -n "$path" ]] || continue
  select_path "$path"
done | awk '!seen[$0]++'
