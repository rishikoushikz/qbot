#!/usr/bin/env bash
# llm-panel one-line installer:
#   curl -fsSL https://raw.githubusercontent.com/Ryzen1998/llm_panel/main/install.sh | bash
#
# Env overrides:
#   INSTALL_DIR   where to put the binary   (default ~/.local/bin)
#   RUN_SETUP=1   also run `llm-panel setup` after installing
#   LLM_PANEL_REPO / LLM_PANEL_BRANCH   source repo / branch
set -euo pipefail

REPO="${LLM_PANEL_REPO:-Ryzen1998/llm_panel}"
BRANCH="${LLM_PANEL_BRANCH:-main}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
RUN_SETUP="${RUN_SETUP:-0}"

log() { printf '>> %s\n' "$*"; }

# 1. Rust toolchain (only if missing)
if ! command -v cargo >/dev/null 2>&1; then
  log "installing Rust toolchain via rustup"
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable </dev/null
  # shellcheck disable=SC1091
  [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
  export PATH="$HOME/.cargo/bin:$PATH"
fi
command -v cargo >/dev/null 2>&1 || { echo "error: cargo still not found after rustup install" >&2; exit 1; }

# 2. Get the sources (git if available, tarball otherwise)
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if command -v git >/dev/null 2>&1; then
  log "cloning $REPO ($BRANCH)"
  git clone --quiet --depth 1 --branch "$BRANCH" "https://github.com/$REPO" "$TMP/src"
else
  log "downloading $REPO ($BRANCH) tarball"
  curl -fsSL "https://github.com/$REPO/archive/refs/heads/$BRANCH.tar.gz" | tar -xz -C "$TMP"
  mv "$TMP/${REPO##*/}-$BRANCH" "$TMP/src"
fi

# 3. Build
log "building release binary"
( cd "$TMP/src" && cargo build --release )

# 4. Install
mkdir -p "$INSTALL_DIR"
install -m 755 "$TMP/src/target/release/llm-panel" "$INSTALL_DIR/llm-panel"
log "installed $INSTALL_DIR/llm-panel"
case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *) log "note: $INSTALL_DIR is not on PATH — add: export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac

# 5. Optional model stack
if [ "$RUN_SETUP" = "1" ]; then
  "$INSTALL_DIR/llm-panel" setup
else
  log "done. run: llm-panel setup   (or llm-panel for the TUI)"
fi
