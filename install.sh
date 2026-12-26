#!/usr/bin/env bash
# qbot installer — downloads the prebuilt static release when one exists,
# otherwise builds from source. Works on x86_64 Linux (Arch, Fedora, Ubuntu, ...).
#
#   curl -fsSL https://raw.githubusercontent.com/rishikoushikz/qbot/main/install.sh | bash
#
# Env overrides:
#   INSTALL_DIR     where to put the binary            (default ~/.local/bin)
#   RUN_SETUP=1     run `qbot setup` after installing
#   MODEL           model for RUN_SETUP: qwen4|muse|all (default: qbot's choice)
#   FORCE_SOURCE=1  skip the prebuilt release and build from source
#   LLM_PANEL_REPO / LLM_PANEL_BRANCH  repo / branch for source builds
set -euo pipefail

REPO="${LLM_PANEL_REPO:-rishikoushikz/qbot}"
BRANCH="${LLM_PANEL_BRANCH:-main}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
RUN_SETUP="${RUN_SETUP:-0}"
MODEL="${MODEL:-}"
FORCE_SOURCE="${FORCE_SOURCE:-0}"

log() { printf '>> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
  Linux) ;;
  *) die "qbot only runs on Linux (found $(uname -s))" ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) ;;
  *) die "qbot releases are x86_64 only (found $(uname -m))" ;;
esac

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

install_bin() {
  local src="$1"
  mkdir -p "$INSTALL_DIR"
  rm -f "$INSTALL_DIR/qbot"
  install -m 755 "$src" "$INSTALL_DIR/qbot"
  log "installed $INSTALL_DIR/qbot"
}

download_release() {
  command -v curl >/dev/null 2>&1 || return 1
  command -v tar >/dev/null 2>&1 || return 1

  # Resolve the latest tag from the redirect (no API rate limit).
  local tag asset url
  tag="$(curl -fsSIL -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" 2>/dev/null \
    | sed -n 's#.*/tag/##p')" || return 1
  [ -n "$tag" ] || return 1

  asset="qbot-${tag}-x86_64-unknown-linux-musl.tar.gz"
  url="https://github.com/$REPO/releases/download/${tag}/${asset}"
  log "downloading qbot $tag (static musl build)"
  curl -fL --retry 3 -o "$TMP/$asset" "$url" 2>/dev/null || return 1

  if curl -fsSL --retry 3 -o "$TMP/SHA256SUMS" \
    "https://github.com/$REPO/releases/download/${tag}/SHA256SUMS" 2>/dev/null \
    && awk -v a="$asset" '$2 == a { found = 1 } END { exit !found }' "$TMP/SHA256SUMS"; then
    log "verifying checksum"
    (cd "$TMP" && awk -v a="$asset" '$2 == a' SHA256SUMS | sha256sum -c - >/dev/null) \
      || die "checksum verification failed"
  fi

  tar -xzf "$TMP/$asset" -C "$TMP" || return 1
  local bin
  bin="$(find "$TMP" -type f -name qbot -perm -u+x | head -n1)"
  [ -n "$bin" ] || return 1
  install_bin "$bin"
}

build_from_source() {
  if ! command -v cargo >/dev/null 2>&1; then
    log "installing Rust toolchain via rustup"
    command -v curl >/dev/null 2>&1 || die "curl is needed to install Rust"
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable </dev/null
    # shellcheck disable=SC1091
    [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  command -v cargo >/dev/null 2>&1 || die "cargo still not found after rustup install"

  local missing=() have_git=0
  command -v cc >/dev/null 2>&1 || missing+=(cc)
  command -v cmake >/dev/null 2>&1 || missing+=(cmake)
  command -v curl >/dev/null 2>&1 || missing+=(curl)
  command -v git >/dev/null 2>&1 && have_git=1
  if [ "${#missing[@]}" -gt 0 ]; then
    die "source build needs: ${missing[*]}.
  Arch:   sudo pacman -S --needed base-devel cmake curl git
  Fedora: sudo dnf install gcc gcc-c++ cmake curl git"
  fi

  log "cloning $REPO ($BRANCH)"
  if [ "$have_git" = 1 ]; then
    git clone --quiet --depth 1 --branch "$BRANCH" "https://github.com/$REPO" "$TMP/src"
  else
    log "git not found; downloading $REPO ($BRANCH) tarball"
    curl -fsSL "https://github.com/$REPO/archive/refs/heads/$BRANCH.tar.gz" | tar -xz -C "$TMP"
    mv "$TMP/${REPO##*/}-$BRANCH" "$TMP/src"
  fi

  log "building release binary"
  (cd "$TMP/src" && cargo build --release --locked)
  install_bin "$TMP/src/target/release/qbot"
}

if [ "$FORCE_SOURCE" = "1" ]; then
  build_from_source
elif download_release; then
  :
else
  log "no prebuilt release available; building from source"
  build_from_source
fi

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *) log "note: $INSTALL_DIR is not on PATH — add: export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac

if [ "$RUN_SETUP" = "1" ]; then
  if [ -n "$MODEL" ]; then
    "$INSTALL_DIR/qbot" setup --model "$MODEL" --yes
  else
    "$INSTALL_DIR/qbot" setup --yes
  fi
else
  log "done. run: qbot setup --model qwen4|muse (or qbot for the TUI)"
fi
