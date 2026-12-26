#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

export CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"

MODEL="${GLIMMER_MODEL:-$DIR/models/honkware-uncensored-sc}"
DRAFT="${GLIMMER_DRAFT:-$DIR/drafts/assistant}"
PORT="${PORT:-8099}"
CTX="${CTX:-262144}"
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
