# One supervisor per host, held as a lock directory with the holder's pid inside. Supervisors already
# running may hold pli-qwen-<host>.lock, so a live one there refuses too.
lane_lock_live() {
  [ -f "$1/pid" ] && kill -0 "$(cat "$1/pid")" 2>/dev/null
}

# acquire_lane_lock <dir> <host>: sets LOCK and takes it, or fails while a live supervisor holds the
# host under either name. A lock whose pid is dead is taken over.
acquire_lane_lock() {
  LOCK="$1/pli-lmstudio-$2.lock"
  lane_lock_live "$1/pli-qwen-$2.lock" && return 1
  if ! mkdir "$LOCK" 2>/dev/null; then
    lane_lock_live "$LOCK" && return 1
    rm -rf "$LOCK"; mkdir "$LOCK" || return 1
  fi
  echo $$ > "$LOCK/pid"
}
