#!/usr/bin/env bash
# Muse Glimmer 1.5 30B Uncensored on TabbyAPI + ExLlamaV3.
# `config.yml` (written by qbot for the chosen context) names the model, the DFlash 2
# drafter, Q8 KV and vision offload; the server reads it from this folder.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
exec "$DIR/.venv/bin/python" main.py "$@"
