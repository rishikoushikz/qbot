<div align="center">

# qbot

**A terminal-only control panel for a local AI studio on NVIDIA RTX 50-Series (Blackwell) GPUs.**  
Two models to choose from: **[Qwen4-35B-A3B Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt)** or **[Muse Glimmer 1.5 30B Uncensored](https://huggingface.co/mehultex/Muse-Glimmer-1.5-30B-Uncensored-Basalt)**, both as **[Basalt](https://github.com/jesdga95/basalt)** NVFP4 packs — wired to **[OpenCode v2](https://opencode.ai)**, installed and removed from your terminal.

[![CI](https://github.com/rishikoushikz/qbot/actions/workflows/ci.yml/badge.svg)](https://github.com/rishikoushikz/qbot/actions/workflows/ci.yml)
![RTX 50-Series](https://img.shields.io/badge/GPU-NVIDIA%20RTX%2050--Series%20(Blackwell)-76b900?style=flat-square)
![Engine](https://img.shields.io/badge/Engine-Basalt%20NVFP4-b4a1db?style=flat-square)
![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20Unbound-e58fbd?style=flat-square)
![Model](https://img.shields.io/badge/Model-Muse%20Glimmer%201.5%2030B-b4a1db?style=flat-square)
![Linux](https://img.shields.io/badge/OS-CachyOS%20%2F%20Arch%20%2F%20Linux%20x64-63c895?style=flat-square)
![Interface](https://img.shields.io/badge/UI-Terminal%20TUI%20%2B%20CLI-63c895?style=flat-square)

</div>

---

## Why Qwen4-35B-A3B Unbound + Basalt Is Ridiculously Good

Running local AI used to mean choosing between *smart* and *fast* — or crushing a model down to 3-bit GGUF and watching it crawl at 60–80 tok/s. **Basalt** on Blackwell changes the math completely:

| Metric | **Qwen4-35B-A3B Unbound on Basalt (RTX 5070 Ti)** |
| :--- | :--- |
| **Generation Speed** | **250 – 337 tokens/sec** *(with DFlash 2 speculative decoding — ~3× faster than llama.cpp)* |
| **Coding Benchmarks** | **~73–77% SWE-bench Verified** · **~67% SWE-bench Multilingual** · **~97% HumanEval** |
| **Architecture** | 35B total / **3B active MoE** in hardware-native **NVFP4** + **int8** dense layers |
| **Context Window** | **128K** default (scales up to **256K** with elastic `int8` KV cache) |
| **Uncensored & Polished** | **Unbound fine-tune** (~0.2% refusal rate) — also patches stock Qwen4's Chinese script leaks, empty replies, and broken tool loops |
| **API Compatibility** | Speaks **both OpenAI and Anthropic APIs** natively (`http://127.0.0.1:8080/v1`) |

> **What does 300+ tok/s actually feel like?**  
> Multi-file refactors, long reasoning chains, and full code explanations appear almost instantaneously — all 100% offline, private, and free on your own GPU.

### Or: Muse Glimmer 1.5 30B Uncensored

Meta's 30B open-weights model as a single 19.3 GB Basalt NVFP4 pack, with its refusals removed by directional ablation: 262K context, image and video input, tool use and Meta's DFlash 2 drafter for speed. It runs on the **same Basalt engine as Qwen4** — no CUDA toolkit and no build step — and qbot verifies the pack's SHA-256, resumes a cut-off download and starts it on port 8099, with Qwen4 and Glimmer able to live side by side and switch with `Tab`.

---

## Install

One line (downloads the latest static musl release — works on Arch, Fedora, Ubuntu and any x86_64 Linux; falls back to building from source if no release exists) and puts the binary in `~/.local/bin`:

```bash
curl -fsSL https://raw.githubusercontent.com/rishikoushikz/qbot/main/install.sh | bash
```

Env overrides: `INSTALL_DIR=...`, `RUN_SETUP=1` (then `qbot setup --yes`), `MODEL=muse|qwen4|all` with `RUN_SETUP=1`, `FORCE_SOURCE=1` to build instead of downloading.

Or from a local checkout:

```bash
cargo build --release
install -m 755 target/release/qbot ~/.local/bin/qbot   # or anywhere on PATH
qbot setup --yes              # installs Qwen4 on Basalt + OpenCode
qbot setup --model muse --yes # installs Muse Glimmer 1.5 30B instead
qbot setup --model all --yes  # both models
```

`qbot setup` handles everything with live progress and logs:

- **Qwen4**: installs `uv` + latest Basalt (Linux x64 Blackwell build), fetches CUDA 13 cuBLAS directly from PyPI into `~/local-llm/basalt/lib/` (**no `sudo`, no CUDA toolkit**), downloads `Qwen4-35B-A3B-Unbound-NVFP4.basalt` (~32 GiB, resumable), and auto-tunes context/RAM (`64K` on 12 GB, `128K` on 16 GB+, `--ple-io direct` and a 2 GiB resident-expert cap under 64 GB RAM).
- **Muse Glimmer**: makes sure Basalt and CUDA 13 cuBLAS are there (shared with Qwen4), downloads `Muse-Glimmer-1.5-30B-Uncensored-NVFP4.basalt` from Hugging Face at a pinned revision (~19.3 GB, SHA-256 checked and resumable), and starts it on port 8099 with `--kv int8` and `--vision dynamic` — the DFlash 2 drafter and the vision tower are inside the pack. It needs a **16 GB RTX 50-series card**; no CUDA toolkit or C++ compiler, and `qbot doctor` names exactly what is missing.
- **OpenCode v2** is installed once and both models are merged into `~/.config/opencode/opencode.json` as providers `basalt` and `glimmer` (**existing providers, MCP servers and settings are preserved** — switch anytime with `/models`).

Pinned facts (so an install is repeatable): Muse Glimmer is `mehultex/Muse-Glimmer-1.5-30B-Uncensored-Basalt` at `01e5f34c…`, one pack of 19,307,681,452 bytes with SHA-256 `af01bf2e…`; Basalt comes from its latest release. The packs are Apache 2.0 with Meta's usage policy; Basalt is AGPL-3.

Useful installer flags:

```bash
qbot setup --model muse --dry-run     # check GPU/cuBLAS/disk and show the plan
qbot setup --model muse --engine-only # install Basalt + cuBLAS before the ~19 GB download
```

State lives in `~/local-llm/` (same `panel-state.json` format as before).

---

## TUI Dashboard

Run `qbot` with no arguments for a full-screen terminal dashboard:

| Key | Action |
| :--- | :--- |
| `s` / `x` | Start / stop the model server |
| `1` / `2` / `3` | Switch context: **128K / 192K / 256K** (asks to restart if running) |
| `o` | Open **OpenCode v2** in a project folder (recent-folder history + type-a-path) |
| `Tab` | Switch the active **model/profile** (list from `~/local-llm/panel-state.json`) |
| `l` | Tail the server log (`↑/↓` or `j/k`, `PgUp/PgDn`, `Home/End` to scroll) |
| `u` | Install a model — pick Qwen4, Muse Glimmer or both |
| `U` | **Uninstall** models, with sizes, optional caches/engine and a confirmation |
| `q` / `Esc` | Quit |

The dashboard shows live status and a **VRAM gauge**, and handles:

- **Auto-start** — launching OpenCode from the picker starts the model first if it isn't ready.
- **Smart idle auto-unload** — the model unloads after the idle timeout, but the timer **pauses while any `opencode` process is alive**.

---

## CLI (scriptable)

```bash
qbot start [--ctx 192k] [--wait]   # start the server (optionally block until ready)
qbot stop                          # stop it
qbot status [--watch]              # status line, live-updating with --watch
qbot ctx 256k --restart            # change context, restart now if running
qbot log [-f] [--lines 100]        # tail the server log
qbot opencode [dir]                # launch OpenCode in a folder (auto-starts model)
qbot profiles                      # list saved model profiles (* = active)
qbot use <name|index> [--restart]  # switch the active model/profile
qbot setup [--ctx 128k] [--yes] [--model qwen4|muse|all]   # install
qbot setup --model muse --dry-run  # check requirements, change nothing
qbot setup --model muse --engine-only                      # install Basalt + cuBLAS only
qbot uninstall qwen4|muse|all [--engine] [--cache-all] [--dry-run] [--yes]
qbot doctor                        # check GPU / RAM / CUDA / engines / models / OpenCode
```

### Uninstall

`qbot uninstall` (or `U` in the TUI) removes exactly what qbot installed:

- the model pack (the drafter is inside it), qbot's own model folders and any resumable `.part` downloads;
- the model's profile from `panel-state.json` and its entry from `opencode.json`
  (a `.bak` is kept; other providers and settings are untouched);
- model caches (Hugging Face). Add `--cache-all` to also clear `~/.cache/uv` and `~/.cache/pip`.

The shared Basalt engine (`~/local-llm/basalt` with its cuBLAS and venv) is **kept by default**.
Add `--engine` (or tick `e` in the TUI) to remove it too — only when no model is left; if another
model still uses it, qbot says so and keeps it.

```bash
qbot uninstall all --engine   # both models and the shared Basalt engine
qbot uninstall --engine       # only the engine, when no model is installed
```

Chats, `server.log`, the qbot binary and everything outside `~/local-llm` are left alone. A folder
not made by qbot (no `.qbot-setup.json`) is refused, and `--dry-run` prints every path and its size
before anything is deleted.

---

## Requirements

| Component | Requirement |
| :--- | :--- |
| **GPU** | NVIDIA **RTX 50-Series (Blackwell, `sm_120+`)** — RTX 5070 / 5070 Ti / 5080 / 5090 |
| **Driver** | NVIDIA R580+ (CUDA 13+ compatible) |
| **VRAM** | 16 GB (Muse Glimmer's pack needs it all-in; Qwen4 scales down to 12 GB with n-gram streaming) |
| **OS** | Linux x86-64 with glibc 2.38+ (CachyOS, Arch, Fedora, Ubuntu 24.04+) |
| **RAM** | 32 GB recommended (16 GB works with automatic SSD n-gram streaming) |
| **Storage** | ~40 GB for Qwen4, ~21 GB for Muse Glimmer |
| **Toolchain** | None beyond `curl` and `uv` (qbot installs Basalt and CUDA 13 cuBLAS itself, no `sudo`, no CUDA toolkit) |

---

## Building From Source

```bash
cargo build --release
install -m 755 target/release/qbot ~/.local/bin/qbot
```

---

<div align="center">
<sub>Built with Rust, ratatui, Basalt for both models, and OpenCode v2.</sub>
</div>
