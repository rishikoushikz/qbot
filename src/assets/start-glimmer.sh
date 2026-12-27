#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

export CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"

MODEL="${GLIMMER_MODEL:-$DIR/models/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw}"
DRAFT="${GLIMMER_DRAFT:-$DIR/models/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed}"
PORT="${PORT:-8100}"
CTX="${CTX:-__CTX__}"
CHUNK="${CHUNK:-256}"
KV="${KV:-Q4}"
DRAFT_MAX="${DRAFT_MAX:-7}"
CACHE_RAM="${CACHE_RAM:-8192}"
EFFORT="${EFFORT:-low}"

DRAFT_ARGS=()
if [[ "$DRAFT_MAX" != "0" && -n "$DRAFT" ]]; then
  DRAFT_ARGS=(--draft-model "$DRAFT" --draft "$DRAFT_MAX")
else
  DRAFT_ARGS=(--draft 0)
fi

exec ./glimmer-exl3-cpp \
  -m "$MODEL" \
  "${DRAFT_ARGS[@]}" \
  --ctx "$CTX" \
  --chunk "$CHUNK" \
  --kv "$KV" \
  --cache-ram "$CACHE_RAM" \
  --vision ram \
  --effort "$EFFORT" \
  --engine native \
  --http cpp \
  --port "$PORT" \
  "$@"
