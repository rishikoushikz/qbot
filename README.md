<div align="center">

# qbot

**A terminal-only control panel for a local AI studio on NVIDIA RTX 50-Series (Blackwell) GPUs.**  
Two models to choose from: **[Qwen4-35B-A3B Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt)** on **[Basalt](https://github.com/jesdga95/basalt)**, or **[Muse Glimmer 1.5 30B Uncensored](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw)** as an EXL3 pack on the native **glimmer-exl3-cpp** engine (llm_panel's, built for your card) — wired to **[OpenCode v2](https://opencode.ai)**, installed and removed from your terminal.

[![CI](https://github.com/rishikoushikz/qbot/actions/workflows/ci.yml/badge.svg)](https://github.com/rishikoushikz/qbot/actions/workflows/ci.yml)
![RTX 50-Series](https://img.shields.io/badge/GPU-NVIDIA%20RTX%2050--Series%20(Blackwell)-76b900?style=flat-square)
![Engine](https://img.shields.io/badge/Engine-Basalt%20%2B%20glimmer--exl3--cpp-b4a1db?style=flat-square)
![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20Unbound-e58fbd?style=flat-square)
![Model](https://img.shields.io/badge/Model-Muse%20Glimmer%201.5%2030B%20Uncensored-b4a1db?style=flat-square)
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

### Or: Muse Glimmer 1.5 30B Uncensored (EXL3)

Meta's 30B dense multimodal model as Honkware's **EXL3 SC 3.0 bpw** build of the uncensored OpenUncensored fine-tune: **14.6 GB model + 1.7 GB DFlash 2 drafter**, served by the native **glimmer-exl3-cpp** engine (llm_panel's, built for your card), with image input, OpenAI-style tool calling, and **up to 256K context on a 16 GB card** via Q4 KV plus an 8 GiB host-RAM cache. Measured against its BF16 reference on wiki2: mean KL 0.0626, PPL +3.90% — essentially tied with the STQ 3.00 Basalt pack (0.0638), but on the abliterated base. Runs on port 8100 next to Qwen4 and switches with `Tab`.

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
- **Muse Glimmer**: fetches the native `glimmer-exl3-cpp` engine (llm_panel's) at a pinned commit into `~/local-llm/glimmer-exl3-cpp`, gives it its own Python 3.12 venv with PyTorch (`~4 GB`) and builds it for the card with the **CUDA toolkit + a C++ compiler**, downloads Honkware's `Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw` (~14.6 GB, SHA-256 checked and resumable) plus aktor-lab's `Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed` DFlash 2 drafter (~1.7 GB), and serves it on port **8100** with Q4 KV, an 8 GiB host-RAM cache (`--cache-ram 8192`) and no SSD KV tier (llm_panel's exact launch config). It starts on a **preset** (`--preset`): Automatic (default, picks Fast or Low memory from the card's free VRAM), Fast (Q4 KV, drafter), Low memory (no drafter) or Safe (32K, Q6 KV). It needs a **16 GB RTX 50-series card**; `qbot doctor` names exactly what is missing.
- **OpenCode v2** is installed once and both models are merged into `~/.config/opencode/opencode.json` as providers `basalt` and `glimmer` (**existing providers, MCP servers and settings are preserved** — switch anytime with `/models`).

Pinned facts (so an install is repeatable): Muse Glimmer is `Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw` at `b61140db…` (14,561,177,888 bytes across 10 files, shards SHA-256 `0e63731f…`/`6e916270…`) and its drafter is `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed` at `8412b274…` (1,707,469,880-byte `model.safetensors`, SHA-256 `0ece8452…`); the engine is `snirjhar-colab/glimmer-exl3-cpp` at commit `04113b91…`, built with PyTorch `2.10.0` (`cu130` on CUDA 13, `cu128` on 12.8+). The pack is Apache 2.0 with Meta's usage policy; the engine is AGPL-3.

Useful installer flags:

```bash
qbot setup --model muse --dry-run     # check GPU/disk and show the plan
qbot setup --model muse --engine-only # build glimmer-exl3-cpp before the ~16 GB download
qbot setup --model muse --preset fast # Automatic (default), fast, low or safe
```

State lives in `~/local-llm/` (same `panel-state.json` format as before).

---

## TUI Dashboard

Run `qbot` with no arguments for a full-screen terminal dashboard:

| Key | Action |
| :--- | :--- |
| `s` / `x` | Start / stop the model server |
| `1` / `2` / `3` | Switch context: **128K / 192K / 256K** (asks to restart if running) |
| `p` | Muse Glimmer preset: **Automatic / Fast / Low memory / Safe** — the dashboard shows what the next start will resolve to (DFlash, KV, context); changing asks to restart if running |
| `i` | Settings: idle auto-unload timeout and auto-start toggle |
| `o` | Open **OpenCode v2** in a project folder (recent-folder history + type-a-path) |
| `Tab` | Switch the active **model/profile** (list from `~/local-llm/panel-state.json`) |
| `l` | Tail the server log (`↑/↓` or `j/k`, `PgUp/PgDn`, `Home/End` to scroll) |
| `u` | Install a model — pick Qwen4, Muse Glimmer or both |
| `U` | **Uninstall** models, with sizes, optional caches/engine and a confirmation |
| `q` / `Esc` | Quit |

The dashboard shows live status, a **VRAM gauge**, and a **RAM gauge** (whole-system RAM, with the model's own share), and handles:

- **Auto-start** — launching OpenCode from the picker starts the model first if it isn't ready.
- **Smart idle auto-unload** — the model unloads after the idle timeout, but the timer **pauses while any `opencode` process is alive**.

---

## CLI (scriptable)

```bash
qbot start [--ctx 192k] [--wait]   # start the server (optionally block until ready)
qbot stop                          # stop it
qbot status [--watch]              # status line, live-updating with --watch
qbot ctx 256k --restart            # change context, restart now if running
qbot preset                        # show saved preset + what the next start resolves to
qbot preset low --restart          # set preset (auto/fast/low/safe), restart now if running
qbot idle 30                       # idle auto-unload timeout (minutes, or off)
qbot autostart on                  # start the model before OpenCode
qbot log [-f] [--lines 100]        # tail the server log
qbot opencode [dir]                # launch OpenCode in a folder (auto-starts model)
qbot profiles                      # list saved model profiles (* = active)
qbot use <name|index> [--restart]  # switch the active model/profile
qbot setup [--ctx 128k] [--yes] [--model qwen4|muse|all]   # install
qbot setup --model muse --dry-run  # check requirements, change nothing
qbot setup --model muse --engine-only                      # build glimmer-exl3-cpp only
qbot uninstall qwen4|muse|all [--engine] [--cache-all] [--dry-run] [--yes]
qbot doctor                        # check GPU / RAM / engines / models / OpenCode
```

### Uninstall

`qbot uninstall` (or `U` in the TUI) removes exactly what qbot installed:

- the model pack and (for Muse Glimmer) its DFlash 2 drafter, the engine's venv and build and qbot's folders, plus any resumable `.part` downloads;
- the model's profile from `panel-state.json` and its entry from `opencode.json`
  (a `.bak` is kept; other providers and settings are untouched);
- model caches (Hugging Face). Add `--cache-all` to also clear `~/.cache/uv` and `~/.cache/pip`.

The shared Basalt engine (`~/local-llm/basalt` with its cuBLAS and venv) is **kept by default** —
it only runs Qwen4. Muse Glimmer's glimmer-exl3-cpp install lives in its own `~/local-llm/glimmer-exl3-cpp` folder
and is removed with the model. Add `--engine` (or tick `e` in the TUI) to remove Basalt too — only
when no model is left; if Qwen4 still uses it, qbot says so and keeps it.

```bash
qbot uninstall all --engine   # both models, glimmer-exl3-cpp and the shared Basalt engine
qbot uninstall --engine       # only the engines, when no model is installed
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
| **VRAM** | 16 GB for Muse Glimmer's EXL3 pack with its drafter; Qwen4 scales down to 12 GB with n-gram streaming |
| **OS** | Linux x86-64 with glibc 2.38+ (CachyOS, Arch, Fedora, Ubuntu 24.04+) |
| **RAM** | 32 GB recommended (16 GB works with automatic SSD n-gram streaming) |
| **Storage** | ~40 GB for Qwen4, ~22 GB for Muse Glimmer (model, drafter, engine + venv) |
| **Toolchain** | `curl` and `uv` for both; Muse Glimmer's native engine also needs the **CUDA toolkit** (`nvcc`) and a **C++ compiler** to build. Basalt + cuBLAS is installed by qbot itself, no `sudo` |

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
