#!/bin/sh
# NV-Embed-v2 for veld on its own transformers sidecar (nvembed-server.py), port 8096. Configured by
# ~/.config/veld/nvembed.env (or $VELD_NVEMBED_ENV); the keys are listed in nvembed-server.py.
#
#   NVEMBED_PYTHON   the venv interpreter with torch and transformers (default nvembed-venv)
set -eu

DIR="$HOME/.config/veld"
ENV_FILE="${VELD_NVEMBED_ENV:-$DIR/nvembed.env}"
if [ -f "$ENV_FILE" ]; then
    set -a
    . "$ENV_FILE"
    set +a
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
exec "${NVEMBED_PYTHON:-$DIR/nvembed-venv/bin/python}" -I "$DIR/nvembed-server.py"
