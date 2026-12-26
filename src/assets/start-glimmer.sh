#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
BASALT_DIR="$(cd "$DIR/../basalt" && pwd)"

export LD_LIBRARY_PATH="$BASALT_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

PACK="${GLIMMER_PACK:-$DIR/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.basalt}"
PORT="${PORT:-8099}"
CTX="${CTX:-131072}"

cd "$BASALT_DIR"
exec ./bin/basalt serve "$PACK" \
  --alias glimmer \
  --gpu 0 \
  --kv int8 \
  --max-context "$CTX" \
  --vision dynamic \
  --port "$PORT" \
  "$@"
