#!/bin/sh
# What a pull request needs before it is pushed: the version and ledger checks, then fmt,
# default-feature clippy and the tests the change touches (scripts/test-local.sh --quick).
# GitHub CI runs the rest and must be green before the merge. Exits as ci-local.sh does:
# 0 green, 75 busy, anything else red.
set -eu
exec "$(dirname "$0")/ci-local.sh" --quick
