#!/bin/sh
# Appends one line per running `veld server` to a TSV, for telling a leak from a level. Read only:
# it runs ps, lsof and footprint, and writes nothing but the TSV. macOS.
#
#   scripts/veld-memory-sample.sh [FILE]     default ~/.spine/veld-memory.tsv
#
# Sizes are bytes of dirty memory as `footprint` reports them, swapped pages included, so a reading
# does not fall when macOS pages an idle server out; rss does. mimalloc tags veld's heap with
# MIMALLOC_OS_TAG: 240 reads as "App-Specific Tag 1" (heap_tag240). Its default, 100, is the number
# macOS gives GPU memory, so without that setting the same heap is counted under ioaccelerator.
set -eu

OUT="${1:-$HOME/.spine/veld-memory.tsv}"
HEADER='at	pid	port	elapsed	footprint	peak	heap_tag240	ioaccelerator	malloc_small	malloc_large	rss'

[ -s "$OUT" ] || printf '%s\n' "$HEADER" >"$OUT"

pids=$(ps -axo pid=,command= | awk '$2 ~ /\/veld$/ && $3 == "server" { print $1 }')
[ -n "$pids" ] || { echo "veld-memory-sample: no veld server is running" >&2; exit 1; }

for pid in $pids; do
    report=$(footprint -f bytes "$pid") || { echo "veld-memory-sample: footprint failed on $pid" >&2; continue; }
    port=$(lsof -nP -a -p "$pid" -iTCP -sTCP:LISTEN -Fn 2>/dev/null | sed -n 's/^n.*:\([0-9]*\)$/\1/p' | sort -u | paste -sd, -)
    elapsed=$(ps -o etime= -p "$pid" | tr -d ' ')
    rss=$(ps -o rss= -p "$pid" | awk '{ print $1 * 1024 }')
    printf '%s\n' "$report" | awk -v OFS='\t' -v at="$(date +%Y-%m-%dT%H:%M:%S%z)" -v pid="$pid" \
        -v port="${port:--}" -v elapsed="$elapsed" -v rss="$rss" '
        # A category row is: dirty B  clean B  reclaimable B  regions  name.
        $2 == "B" && $4 == "B" && $6 == "B" {
            name = $8; for (i = 9; i <= NF; i++) name = name " " $i
            if (name == "App-Specific Tag 1") heap += $1
            else if (name ~ /^IOAccelerator/) gpu += $1
            else if (name ~ /^Malloc Small/) small += $1
            else if (name ~ /^Malloc Large/) large += $1
        }
        $1 == "phys_footprint:" { total = $2 }
        $1 == "phys_footprint_peak:" { peak = $2 }
        END { print at, pid, port, elapsed, total + 0, peak + 0, heap + 0, gpu + 0, small + 0, large + 0, rss }
    ' >>"$OUT"
done
