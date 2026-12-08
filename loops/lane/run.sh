#!/bin/zsh
# Keeps one runner lane alive; it ends on STOP (every lane) or STOP-<host> (this lane). One
# supervisor per host: a second one exits at once. Code runs from this directory; the job bank,
# state, logs and STOP files live in the lane home (loops/paths.mjs).
CODE="${0:A:h}"
HOST=${1:-local}
source "$CODE/lock.zsh"
SETTINGS=$(node "$CODE/settings.mjs") || exit 1
LANE_HOME=${SETTINGS%%$'\n'*}
MODEL=${SETTINGS#*$'\n'}
cd "$LANE_HOME" || exit 1
acquire_lane_lock /tmp "$HOST" || exit 0
trap 'rm -rf "$LOCK"' EXIT
while [ ! -f STOP ] && [ ! -f "STOP-$HOST" ]; do
  # After a restart LM Studio may come up without the model.
  if [ "$HOST" = local ] && ! ~/.lmstudio/bin/lms ps 2>/dev/null | grep -qF -- "$MODEL"; then
    ~/.lmstudio/bin/lms load "$MODEL" -c 100096 --parallel 1 --gpu max -y > /dev/null 2>&1
  fi
  node "$CODE/runner.mjs" --host "$HOST" >> "runner-$HOST.out" 2>&1
  sleep 30
done
