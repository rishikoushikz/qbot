<div align="center">

# LLM Panel

**A terminal-only control panel for a local AI studio on NVIDIA RTX 50-Series (Blackwell) GPUs.**  
Powered by **[Basalt](https://github.com/jesdga95/basalt)**, **[Qwen4-35B-A3B Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt)**, and **[OpenCode v2](https://opencode.ai)** — installed with one command, controlled from your terminal.

![RTX 50-Series](https://img.shields.io/badge/GPU-NVIDIA%20RTX%2050--Series%20(Blackwell)-76b900?style=flat-square)
![Engine](https://img.shields.io/badge/Engine-Basalt%20NVFP4-b4a1db?style=flat-square)
![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20Unbound-e58fbd?style=flat-square)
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

---

## Install

One line (installs Rust if missing, builds, puts the binary in `~/.local/bin`):

```bash
curl -fsSL https://raw.githubusercontent.com/Ryzen1998/llm_panel/main/install.sh | bash
```

Or from a local checkout:

```bash
cargo build --release
install -m 755 target/release/llm-panel ~/.local/bin/llm-panel   # or anywhere on PATH
llm-panel setup        # one-click installer: Basalt, cuBLAS 13, model, OpenCode
```

The installer handles everything with live progress and logs:

- **Installs `uv` + latest Basalt** (Linux x64 Blackwell build) and syncs its Python environment.
- **Fetches CUDA 13 cuBLAS** (`libcublas.so.13` / `libcublasLt.so.13`) directly from PyPI into `~/local-llm/basalt/lib/` — **no `sudo` and no 4 GB CUDA toolkit install needed**.
- **Downloads `Qwen4-35B-A3B-Unbound-NVFP4.basalt`** (~32.0 GiB, resumable if interrupted).
- **Installs OpenCode v2** and safely merges `basalt/qwen4-unbound` into `~/.config/opencode/opencode.json` (**preserving all your existing providers, MCP servers, and settings** — switch anytime with `/models`).
- **Auto-tunes** context (`64K` on 12 GB RTX 5070, `128K` on 16 GB+ RTX 5070 Ti) and RAM n-gram table caching (`--ple-io ram` on 32 GB+ RAM, `--ple-io direct` on 16 GB RAM).

State lives in `~/local-llm/` (same `panel-state.json` format as before).

---

## TUI Dashboard

Run `llm-panel` with no arguments for a full-screen terminal dashboard:

| Key | Action |
| :--- | :--- |
| `s` / `x` | Start / stop the model server |
| `1` / `2` / `3` | Switch context: **128K / 192K / 256K** (asks to restart if running) |
| `o` | Open **OpenCode v2** in a project folder (recent-folder history + type-a-path) |
| `Tab` | Switch the active **model/profile** (list from `~/local-llm/panel-state.json`) |
| `l` | Tail the server log (`↑/↓` or `j/k`, `PgUp/PgDn`, `Home/End` to scroll) |
| `u` | Run the one-click installer with live progress |
| `q` / `Esc` | Quit |

The dashboard shows live status and a **VRAM gauge**, and handles:

- **Auto-start** — launching OpenCode from the picker starts the model first if it isn't ready.
- **Smart idle auto-unload** — the model unloads after the idle timeout, but the timer **pauses while any `opencode` process is alive**.

## CLI (scriptable)

```bash
llm-panel start [--ctx 192k] [--wait]   # start the server (optionally block until ready)
llm-panel stop                          # stop it
llm-panel status [--watch]              # status line, live-updating with --watch
llm-panel ctx 256k --restart            # change context, restart now if running
llm-panel log [-f] [--lines 100]        # tail the server log
llm-panel opencode [dir]                # launch OpenCode in a folder (auto-starts model)
llm-panel profiles                      # list saved model profiles (* = active)
llm-panel use <name|index> [--restart]  # switch the active model/profile
llm-panel setup [--ctx 128k] [--yes]    # run the installer
llm-panel doctor                        # check GPU / RAM / Basalt / model / OpenCode
```

---

## Requirements

| Component | Requirement |
| :--- | :--- |
| **GPU** | NVIDIA **RTX 50-Series (Blackwell, `sm_120+`)** — RTX 5070 / 5070 Ti / 5080 / 5090 |
| **Driver** | NVIDIA R580+ (CUDA 13+ compatible) |
| **OS** | Linux x86-64 with glibc 2.38+ (CachyOS, Arch, Fedora, Ubuntu 24.04+) |
| **RAM** | 32 GB recommended (16 GB works with automatic SSD n-gram streaming) |
| **Storage** | ~40 GB free disk space |

---

## Building From Source

```bash
cargo build --release
install -m 755 target/release/llm-panel ~/.local/bin/llm-panel
```

---

<div align="center">
<sub>Built with Rust, ratatui, Basalt, and OpenCode v2.</sub>
</div>