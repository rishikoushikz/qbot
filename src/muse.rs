//! Muse Glimmer 1.5 30B (Meta) on its own engine, `glimmer-exl3-cpp`, into
//! `~/local-llm/glimmer-exl3-cpp`.
//!
//! The engine is fetched at one commit, then Python, PyTorch and the engine are prepared and built,
//! and finally the model and its small drafter are downloaded from Hugging Face at fixed revisions,
//! each file held to its SHA-256. The start script comes last, so a folder is whole only when all of
//! it worked. What was done is noted in `~/local-llm/glimmer-exl3-cpp/.qbot-setup.json`, so a run
//! that stopped carries on from there and a download from the byte it had.
use crate::setup::{self, Progress};
use crate::store::{Engine, ModelProfile};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

pub const FOLDER: &str = "glimmer-exl3-cpp";
pub const PROGRAM: &str = "glimmer-exl3-cpp";
pub const PORT: u16 = 8099;
pub const NAME: &str = "Muse Glimmer 1.5 30B";
pub const ID: &str = "glimmer";
pub const MODEL: &str = "models/honkware-uncensored-sc";
pub const DRAFTER: &str = "drafts/assistant";
pub const MARK: &str = ".qbot-setup.json";

pub const ENGINE_URL: &str = "https://github.com/snirjhar-colab/glimmer-exl3-cpp";
pub const ENGINE_COMMIT: &str = "04113b912328e2f0ce182750cb45cc2c0e1572ed";
pub const MODEL_URL: &str =
    "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw";
pub const MODEL_REVISION: &str = "b61140db64d924cf2bda9053f73ca1fcca32fa78";
pub const DRAFTER_URL: &str =
    "https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed";
pub const DRAFTER_REVISION: &str = "8412b274ab5db8d7e8ef2603a87ad240fed26adb";

/// Less memory on the card than this and the model does not fit, even in Low memory.
pub const CARD_MIB: u64 = 15_000;
/// What an install wants free before it starts (model, drafter, Python, build, a margin).
pub const DISK_BYTES: u64 = 25_000_000_000;

pub fn folder() -> PathBuf {
    crate::store::root().join(FOLDER)
}

pub fn profile(ctx: u64) -> ModelProfile {
    ModelProfile {
        name: NAME.into(),
        is_remote: false,
        model: format!("{FOLDER}/{MODEL}"),
        engine: Engine::Glimmer,
        mmproj: String::new(),
        use_script: true,
        port: PORT,
        base_url: String::new(),
        api_key: String::new(),
        default_ctx: ctx,
        extra_args: String::new(),
    }
}

/// The parts the folder lacks, in words; empty when the engine, its build, the model and the
/// drafter are all there.
pub fn missing(dir: &Path) -> Vec<&'static str> {
    let mut out = Vec::new();
    let has = |p: PathBuf| p.exists();
    if !has(dir.join(PROGRAM)) {
        out.push("the engine");
    }
    if !has(dir.join("start-glimmer.sh")) {
        out.push("start-glimmer.sh");
    }
    if !has(dir.join(".work").join("backend")) {
        out.push("its build");
    }
    let src = Source::real();
    if !complete(dir, MODEL, &src.model_files) {
        out.push("the model");
    }
    if !complete(dir, DRAFTER, &src.drafter_files) {
        out.push("the drafter");
    }
    out
}

/// Every file of a model or drafter is present with its expected size (an empty folder left by
/// a failed first download does not count).
fn complete(dir: &Path, to: &str, files: &[File]) -> bool {
    let base = dir.join(to);
    files.iter().all(|f| {
        std::fs::metadata(base.join(&f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes)
    })
}

pub fn is_installed() -> bool {
    missing(&folder()).is_empty()
}

pub fn missing_words(lacks: &[&str]) -> String {
    match lacks {
        [] => String::new(),
        [one] => format!("{one} is missing in ~/local-llm/{FOLDER}"),
        [a, b] => format!("{a} and {b} are missing in ~/local-llm/{FOLDER}"),
        _ => format!("{} are missing in ~/local-llm/{FOLDER}", lacks.join(", ")),
    }
}

/// Whether qbot made this folder (uninstall refuses to delete somebody else's build).
pub fn owns_folder() -> bool {
    folder().join(MARK).is_file()
}

/// The API key the engine writes at its first start; its own file, never logged.
pub fn key() -> Option<String> {
    let text = std::fs::read_to_string(folder().join(".work/tabby/api_tokens.yml")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v["api_key"]
        .as_str()
        .map(str::trim)
        .filter(|k| !k.is_empty() && k.bytes().all(|b| b.is_ascii_graphic()))
        .map(String::from)
}

/// The context a running engine reports in `GET /v1/models`.
pub fn context_in(body: &str) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let m = v["data"].as_array()?.first()?;
    Some(
        m["meta"]["n_ctx"]
            .as_u64()
            .or_else(|| m["max_model_len"].as_u64())
            .unwrap_or(0),
    )
}

pub fn free_vram_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines().next()?.trim().parse().ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Fast,
    Low,
}

impl Preset {
    pub fn needs(self) -> u64 {
        match self {
            // Measured on a 16 GB RTX 5070 Ti: the engine takes ~13.8 GB with the
            // drafter loaded at 256K context, while the desktop uses ~1.5 GB and the
            // driver reserves ~0.4 GB. Free VRAM also fluctuates by ~100 MiB, so the
            // old 14.6/14.25 GB thresholds fell back to Low memory (drafter off, ~4x
            // slower) even though Fast fits.
            Preset::Fast => 13_900,
            Preset::Low => 12_700,
        }
    }

    /// The start script's variables.
    pub fn env(self) -> [(&'static str, &'static str); 3] {
        match self {
            // 15 proposals is the engine maximum and gives the best speedup with the
            // 4.0 bpw drafter. Keep prefill chunks at 256: 512-token chunks need enough
            // extra scratch memory to OOM 256K + drafter on a 16 GB card when a client
            // like OpenCode sends a ~14K-token prompt.
            Preset::Fast => [("KV", "Q4"), ("DRAFT_MAX", "15"), ("CHUNK", "256")],
            Preset::Low => [("KV", "Q4"), ("DRAFT_MAX", "0"), ("CHUNK", "256")],
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Preset::Fast => "Fast",
            Preset::Low => "Low memory",
        }
    }
}

/// Fast when it fits on the card, else Low memory; an error when not even that fits.
pub fn choose(free: Option<u64>) -> Result<Preset, String> {
    match free {
        Some(f) if f < Preset::Low.needs() => Err(no_room(Preset::Low, Some(f))),
        Some(f) if f < Preset::Fast.needs() => Ok(Preset::Low),
        _ => Ok(Preset::Fast),
    }
}

pub fn no_room(p: Preset, free: Option<u64>) -> String {
    let gb = |mib: u64| format!("{:.1} GB", mib as f64 / 1024.0);
    let had = free
        .map(|f| format!(" and {} is free", gb(f)))
        .unwrap_or_default();
    format!(
        "Not enough memory on the graphics card: {} needs about {}{had}. Close what else uses the card.",
        p.name(),
        gb(p.needs())
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Source {
    pub model: String,
    pub drafter: String,
    pub model_files: Vec<File>,
    pub drafter_files: Vec<File>,
}

impl Source {
    pub fn real() -> Source {
        let files = |part: &str| {
            include_str!("assets/glimmer-files.txt")
                .lines()
                .filter_map(|l| {
                    if l.starts_with('#') || l.trim().is_empty() {
                        return None;
                    }
                    let mut w = l.split_whitespace();
                    (w.next() == Some(part)).then_some(())?;
                    Some(File {
                        sha256: w.next()?.into(),
                        bytes: w.next()?.parse().ok()?,
                        path: w.next()?.into(),
                    })
                })
                .collect::<Vec<_>>()
        };
        Source {
            model: format!("{MODEL_URL}/resolve/{MODEL_REVISION}"),
            drafter: format!("{DRAFTER_URL}/resolve/{DRAFTER_REVISION}"),
            model_files: files("model"),
            drafter_files: files("drafter"),
        }
    }

    pub fn model_bytes(&self) -> u64 {
        self.model_files.iter().map(|f| f.bytes).sum()
    }

    pub fn drafter_bytes(&self) -> u64 {
        self.drafter_files.iter().map(|f| f.bytes).sum()
    }
}

/// The build this computer needs.
#[derive(Clone, Debug)]
pub struct Plan {
    /// "src" (RTX 50) or "release".
    pub backend: &'static str,
    /// PyTorch's package list for the toolkit.
    pub torch: &'static str,
    /// The card's compute capability, "12.0".
    pub arch: String,
    pub cuda: PathBuf,
}

fn run_version(program: &Path) -> Option<String> {
    let out = Command::new(program).arg("--version").output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    Some(s)
}

pub fn find_cuda() -> Option<(PathBuf, (u32, u32))> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !p.is_empty() {
            candidates.push(PathBuf::from(p));
        }
    }
    candidates.push(PathBuf::from("/opt/cuda/bin/nvcc"));
    candidates.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    for e in std::fs::read_dir("/usr/local")
        .into_iter()
        .flatten()
        .flatten()
    {
        let p = e.path().join("bin/nvcc");
        if p.is_file() {
            candidates.push(p);
        }
    }
    for nvcc in candidates {
        if !nvcc.is_file() {
            continue;
        }
        let Some(text) = run_version(&nvcc) else {
            continue;
        };
        let Some(at) = text.find("release ") else {
            continue;
        };
        let v = &text[at + 8..];
        let num = v
            .split(|c: char| !c.is_ascii_digit() && c != '.')
            .next()
            .unwrap_or("");
        let mut parts = num.split('.');
        let (Some(a), Some(b)) = (
            parts.next().and_then(|s| s.parse().ok()),
            parts.next().and_then(|s| s.parse().ok()),
        ) else {
            continue;
        };
        // The toolkit's folder: /opt/cuda/bin/nvcc -> /opt/cuda
        if let Some(dir) = nvcc.parent().and_then(|p| p.parent()) {
            return Some((dir.to_path_buf(), (a, b)));
        }
    }
    None
}

pub fn has_compiler() -> bool {
    ["g++", "c++", "clang++"].iter().any(|p| {
        Command::new("which")
            .arg(p)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

pub fn has_git() -> bool {
    Command::new("git")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub fn has_curl() -> bool {
    Command::new("curl")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    let out = Command::new("df")
        .arg("-P")
        .arg("-B1")
        .arg(path)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    line.split_whitespace().nth(3)?.parse().ok()
}

/// Everything an install needs, checked in seconds and before anything is fetched.
pub fn plan() -> Result<Plan, String> {
    let Some((name, mib, cap)) = crate::server::detect_gpu_full() else {
        return Err(
            "No NVIDIA card was found. Muse Glimmer needs an RTX 50-series card with 16 GB.".into(),
        );
    };
    if mib < CARD_MIB {
        return Err(format!(
            "Muse Glimmer needs a card with 16 GB of memory. This one ({name}) has {:.0} GB.",
            mib as f64 / 1024.0
        ));
    }
    let blackwell = crate::setup::is_blackwell(&cap, &name);
    let Some((cuda, (major, minor))) = find_cuda() else {
        return Err("NVIDIA's CUDA toolkit is missing (nvcc wasn't found). Install CUDA 13 (or 12.8) first; qbot never runs sudo.".into());
    };
    let torch = match (blackwell, major, minor) {
        (true, 13, _) => "cu130",
        (_, 12, 8..) => "cu128",
        (true, ..) => {
            return Err(format!(
                "This card needs CUDA toolkit 12.8 or 13. Version {major}.{minor} is installed."
            ));
        }
        (false, ..) => {
            return Err(format!(
                "With this card the engine needs CUDA toolkit 12.8. Version {major}.{minor} is installed."
            ));
        }
    };
    if cap
        .split_once('.')
        .is_none_or(|(a, b)| a.parse::<u32>().is_err() || b.parse::<u32>().is_err())
    {
        return Err(
            "The card doesn't say its compute capability: its driver may be too old.".into(),
        );
    }
    if !has_compiler() {
        return Err("A C++ compiler is missing (g++). It builds the engine.".into());
    }
    if !has_git() {
        return Err("git is missing. It fetches the engine.".into());
    }
    if !has_curl() {
        return Err("curl is missing. It downloads the model.".into());
    }
    try_compiler(&cuda, &cap)?;
    Ok(Plan {
        backend: if blackwell { "src" } else { "release" },
        torch,
        arch: cap,
        cuda,
    })
}

/// Compiles a throwaway `.cu` so a CUDA/C++ mismatch is found in seconds, not after gigabytes.
fn try_compiler(cuda: &Path, arch: &str) -> Result<(), String> {
    let dir = std::env::temp_dir().join(format!("qbot-cuda-try-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    let src = dir.join("try.cu");
    std::fs::write(&src, "#include <vector>\n__global__ void one(float *x) { x[0] = 1.f; }\nint size() { return (int)std::vector<int>(3).size(); }\n")
        .map_err(|e| e.to_string())?;
    let mut cmd = Command::new(cuda.join("bin/nvcc"));
    cmd.current_dir(&dir)
        .args(["-std=c++17", "-c", "try.cu", "-o", "try.o"])
        .arg(format!("-arch=sm_{}", arch.replace('.', "")));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let dirs = std::iter::once(cuda.join("bin")).chain(std::env::split_paths(&path));
    cmd.env("PATH", std::env::join_paths(dirs).unwrap_or(path))
        .env("CUDA_HOME", cuda);
    let out = cmd
        .output()
        .map_err(|e| format!("Couldn't run nvcc: {e}"))?;
    let _ = std::fs::remove_dir_all(&dir);
    if out.status.success() {
        return Ok(());
    }
    let text = String::from_utf8_lossy(&out.stderr);
    let why = text
        .lines()
        .find(|l| l.to_lowercase().contains("error"))
        .unwrap_or("")
        .trim();
    Err(format!(
        "CUDA's compiler doesn't work with the C++ compiler here{}. The toolkit usually needs a compatible g++; install one, then try again.",
        if why.is_empty() {
            String::new()
        } else {
            format!(": {why}")
        }
    ))
}

/// One thing this computer has or lacks, for `qbot doctor` and the dry run.
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

pub fn checks() -> Vec<Check> {
    let gpu = crate::server::detect_gpu_full();
    let cuda = find_cuda();
    let mut out = vec![
        Check {
            name: "GPU",
            ok: gpu.as_ref().is_some_and(|g| g.1 >= CARD_MIB),
            detail: gpu
                .map(|(n, mib, _)| format!("{n} · {:.1} GB (16 GB needed)", mib as f64 / 1024.0))
                .unwrap_or_else(|| "no NVIDIA card found".into()),
        },
        Check {
            name: "CUDA toolkit",
            ok: cuda.is_some(),
            detail: cuda
                .map(|(d, (a, b))| format!("{a}.{b} in {}", d.display()))
                .unwrap_or_else(|| "nvcc not found — install CUDA 13 or 12.8".into()),
        },
        Check {
            name: "C++ compiler",
            ok: has_compiler(),
            detail: "g++ builds the engine".into(),
        },
        Check {
            name: "git",
            ok: has_git(),
            detail: "fetches the engine".into(),
        },
        Check {
            name: "curl",
            ok: has_curl(),
            detail: "downloads the model".into(),
        },
        Check {
            name: "Muse engine",
            ok: is_installed(),
            detail: if is_installed() {
                format!("~/local-llm/{FOLDER}")
            } else {
                missing_words(&missing(&folder()))
            },
        },
    ];
    let free = free_disk_bytes(&crate::store::root());
    out.push(Check {
        name: "Disk",
        ok: free.is_none_or(|f| f >= DISK_BYTES),
        detail: free
            .map(|f| {
                format!(
                    "{} free ({} needed)",
                    crate::models::human_bytes(f),
                    crate::models::human_bytes(DISK_BYTES)
                )
            })
            .unwrap_or_else(|| format!("{} needed", crate::models::human_bytes(DISK_BYTES))),
    });
    out
}

pub fn dry_run(p: &mut dyn Progress) -> Result<(), String> {
    for c in checks() {
        p.log(format!(
            "{:<14} {}  {}",
            c.name,
            if c.ok { "ok" } else { "MISSING" },
            c.detail
        ));
    }
    let plan = plan()?;
    let src = Source::real();
    p.log(format!(
        "Engine: {} at {}",
        ENGINE_URL,
        &ENGINE_COMMIT[..10]
    ));
    p.log(format!(
        "Backend: {} (CUDA {} · sm_{})",
        plan.backend,
        plan.torch,
        plan.arch.replace('.', "")
    ));
    p.log(format!(
        "Model: {MODEL_URL} ({} files, {})",
        src.model_files.len(),
        crate::models::human_bytes(src.model_bytes())
    ));
    p.log(format!(
        "Drafter: {DRAFTER_URL} ({} files, {})",
        src.drafter_files.len(),
        crate::models::human_bytes(src.drafter_bytes())
    ));
    p.log(format!("Tools: {}", plan.cuda.display()));
    if let Some(free) = free_disk_bytes(&crate::store::root()) {
        p.log(format!(
            "Disk: {} free, {} wanted",
            crate::models::human_bytes(free),
            crate::models::human_bytes(DISK_BYTES)
        ));
    }
    let lacks = missing(&folder());
    if lacks.is_empty() {
        p.log("Muse Glimmer is already installed.".into());
    } else {
        p.log(format!("Would install: {}", missing_words(&lacks)));
    }
    p.log("Dry run: nothing was downloaded or written.".into());
    Ok(())
}

fn read_mark(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(dir.join(MARK))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v["done"].as_array().cloned())
        .map(|a| {
            a.into_iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

fn is_done(dir: &Path, name: &str) -> bool {
    read_mark(dir).iter().any(|d| d == name)
}

fn set_done(dir: &Path, name: Option<&str>) -> Result<(), String> {
    let mut done = read_mark(dir);
    if let Some(n) = name
        && !done.iter().any(|d| d == n)
    {
        done.push(n.to_string());
    }
    let v = serde_json::json!({ "done": done, "engine": ENGINE_COMMIT });
    let tmp = dir.join(format!("{MARK}.tmp"));
    std::fs::write(&tmp, serde_json::to_string_pretty(&v).unwrap_or_default())
        .map_err(|e| format!("Couldn't write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dir.join(MARK))
        .map_err(|e| format!("Couldn't write {}: {e}", dir.join(MARK).display()))
}

/// A program of the build, with the toolkit first on the PATH and nobody else's Python settings.
fn build_command(program: impl AsRef<std::ffi::OsStr>, dir: &Path, plan: &Plan) -> Command {
    let mut c = Command::new(program);
    c.current_dir(dir);
    let path = std::env::var_os("PATH").unwrap_or_default();
    let dirs = std::iter::once(plan.cuda.join("bin")).chain(std::env::split_paths(&path));
    c.env("PATH", std::env::join_paths(dirs).unwrap_or(path))
        .env("CUDA_HOME", &plan.cuda)
        .env("TORCH_CUDA_ARCH_LIST", &plan.arch)
        .env("MAX_JOBS", "2")
        .env("PYTHONUNBUFFERED", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("UV_PYTHON_PREFERENCE", "only-managed")
        .env("UV_NO_CONFIG", "1")
        .env("UV_NO_PROGRESS", "1");
    for v in [
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "GLIMMER_VENV",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
    ] {
        c.env_remove(v);
    }
    c
}

/// "[12/45] Building CXX object…" → 0.27
fn ninja(line: &str) -> Option<f32> {
    let (a, b) = line
        .trim_start()
        .strip_prefix('[')?
        .split_once(']')?
        .0
        .split_once('/')?;
    let (a, b): (f32, f32) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (b > 0.0 && a <= b).then_some(a / b)
}

/// Runs a program to its end, streaming its lines to the progress log.
fn watch(
    cmd: &mut Command,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
    doing: &str,
    base: f32,
    span: f32,
) -> Result<(), String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{doing} couldn't start: {e}"))?;
    let (tx, rx) = mpsc::channel::<Option<String>>();
    let mut readers = Vec::new();
    if let Some(out) = child.stdout.take() {
        readers.push(reader(out, tx.clone()));
    }
    if let Some(err) = child.stderr.take() {
        readers.push(reader(err, tx.clone()));
    }
    drop(tx);
    let t0 = Instant::now();
    let mut frac = -1.0f32;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Cancelled. What's here is kept and can be resumed.".into());
        }
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(line)) => {
                frac = ninja(&line).unwrap_or(frac);
                let short: String = line.chars().take(220).collect();
                p.log(short);
            }
            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if frac >= 0.0 {
                    p.progress(
                        base + frac * span,
                        format!("{doing} · {} s", t0.elapsed().as_secs()),
                    );
                } else {
                    p.progress(base, format!("{doing} · {} s", t0.elapsed().as_secs()));
                }
            }
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {}
            Err(e) => return Err(format!("{doing} failed: {e}")),
        }
    };
    for r in readers {
        let _ = r.join();
    }
    if !status.success() {
        return Err(format!(
            "{doing} failed (exit {status}). See the lines above."
        ));
    }
    p.progress(base + span, format!("{doing}: done"));
    Ok(())
}

fn reader<R: Read + Send + 'static>(
    src: R,
    tx: Sender<Option<String>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        for line in BufReader::new(src).lines().map_while(Result::ok) {
            if tx.send(Some(line)).is_err() {
                break;
            }
        }
        let _ = tx.send(None);
    })
}

fn ensure_engine(
    dir: &Path,
    plan: &Plan,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let name = format!("engine {}", ENGINE_COMMIT);
    if is_done(dir, &name) && dir.join(PROGRAM).is_file() {
        p.log("Engine sources already fetched.".into());
        return Ok(());
    }
    if dir.symlink_metadata().is_err() {
        std::fs::create_dir(dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    }
    set_done(dir, None)?;
    p.step("1/5 · Fetching Muse Glimmer's engine…".into());
    p.log(format!("Fetching {ENGINE_URL} at {}", &ENGINE_COMMIT[..10]));
    let git = |args: &[&str]| {
        let mut c = build_command("git", dir, plan);
        c.args([
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.hooksPath=/dev/null",
        ])
        .args(args);
        c
    };
    watch(
        &mut git(&["init", "-q", "."]),
        cancel,
        p,
        "git init",
        0.02,
        0.01,
    )?;
    watch(
        &mut git(&["fetch", "-q", "--depth", "1", ENGINE_URL, ENGINE_COMMIT]),
        cancel,
        p,
        "Fetching the engine",
        0.03,
        0.05,
    )?;
    watch(
        &mut git(&["checkout", "-q", "--force", "--detach", ENGINE_COMMIT]),
        cancel,
        p,
        "Checking out the engine",
        0.08,
        0.01,
    )?;
    let serve = dir.join("scripts/serve.py");
    if let Ok(text) = std::fs::read_to_string(&serve) {
        const LINE: &str = "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)";
        const BIND: &str = "        s.bind((\"127.0.0.1\", a.port))\n";
        if !text.contains(LINE) && text.matches(BIND).count() == 1 {
            let _ = std::fs::write(
                &serve,
                text.replace(BIND, &format!("        {LINE}\n{BIND}")),
            );
        }
    }
    set_done(dir, Some(&name))
}

fn ensure_python(
    dir: &Path,
    plan: &Plan,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<PathBuf, String> {
    let uv = setup::ensure_uv(p)?;
    let py = dir.join(".venv/bin/python");
    let name = format!("python {}", ENGINE_COMMIT);
    if is_done(dir, &name) && py.is_file() {
        p.log("Python environment ready.".into());
        return Ok(py);
    }
    p.step("2/5 · Installing Python, PyTorch and the engine's packages…".into());
    if !py.is_file() {
        watch(
            build_command(&uv, dir, plan).args(["venv", "--python", "3.12", ".venv"]),
            cancel,
            p,
            "Making the Python environment",
            0.09,
            0.02,
        )?;
    }
    let list = format!("https://download.pytorch.org/whl/{}", plan.torch);
    p.log(format!(
        "Installing PyTorch 2.10.0 ({}), about 4 GB…",
        plan.torch
    ));
    watch(
        build_command(&uv, dir, plan)
            .args(["pip", "install", "--python"])
            .arg(&py)
            .args(["torch==2.10.0", "--index-url", &list]),
        cancel,
        p,
        "Installing PyTorch",
        0.11,
        0.05,
    )?;
    watch(
        build_command(&uv, dir, plan)
            .args(["pip", "install", "--python"])
            .arg(&py)
            .args(["-r", "requirements-linux.txt"]),
        cancel,
        p,
        "Installing the Python packages",
        0.16,
        0.03,
    )?;
    set_done(dir, Some(&name))?;
    Ok(py)
}

fn build_engine(
    dir: &Path,
    py: &Path,
    plan: &Plan,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let name = format!("build {}", ENGINE_COMMIT);
    if is_done(dir, &name) && dir.join(PROGRAM).is_file() {
        p.log("Engine already built.".into());
        return Ok(());
    }
    p.step("3/5 · Building the engine for this card…".into());
    // A download that was cut off would fail its checksum for good: these small ones start over.
    let work = dir.join(".work");
    let _ = std::fs::remove_dir_all(work.join("http"));
    for e in std::fs::read_dir(&work)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
    {
        if e.extension().is_some_and(|x| x == "zip" || x == "whl") {
            let _ = std::fs::remove_file(e);
        }
    }
    watch(
        build_command(py, dir, plan).args(["-B", "tools/prepare.py", "--backend", plan.backend]),
        cancel,
        p,
        "Preparing the engine's sources",
        0.20,
        0.03,
    )?;
    watch(
        build_command(py, dir, plan).args(["-B", "tools/build_linux.py"]),
        cancel,
        p,
        "Building the engine",
        0.23,
        0.10,
    )?;
    watch(
        build_command(dir.join(PROGRAM), dir, plan).arg("--version"),
        cancel,
        p,
        "Trying the engine",
        0.33,
        0.02,
    )?;
    set_done(dir, Some(&name))
}

fn len(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

fn verify_sha(path: &Path, want: &str) -> Result<(), String> {
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("Couldn't read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let got: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if got != want {
        return Err(format!(
            "The download of {} is corrupt (checksum mismatch). It was removed; try again.",
            path.display()
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn download_files(
    dir: &Path,
    part: &str,
    from: &str,
    files: &[File],
    to: &str,
    base: f32,
    span: f32,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let to = dir.join(to);
    let total = files.iter().map(|f| f.bytes).sum::<u64>().max(1);
    let mut had = 0u64;
    for f in files {
        let dest = to.join(&f.path);
        let name = format!("{part} {} {}", f.sha256, f.path);
        if is_done(dir, &name) && len(&dest) == f.bytes {
            had += f.bytes;
            continue;
        }
        if let Some(d) = dest.parent() {
            std::fs::create_dir_all(d)
                .map_err(|e| format!("Couldn't make {}: {e}", d.display()))?;
        }
        let tmp = {
            let mut os = dest.as_os_str().to_owned();
            os.push(".part");
            PathBuf::from(os)
        };
        if len(&tmp) > f.bytes {
            let _ = std::fs::remove_file(&tmp);
        }
        if len(&tmp) < f.bytes {
            p.log(format!("Downloading {}", f.path));
            let (t0, start) = (Instant::now(), len(&tmp));
            let mut child = Command::new("curl")
                .args([
                    "-fL",
                    "-sS",
                    "-C",
                    "-",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "20",
                    "--speed-limit",
                    "1000",
                    "--speed-time",
                    "60",
                    "--proto",
                    "=https",
                ])
                .arg("-o")
                .arg(&tmp)
                .arg(format!("{from}/{}", f.path))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("Couldn't start curl: {e}"))?;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("Cancelled. What's here is kept: try again to carry on.".into());
                }
                match child.try_wait() {
                    Ok(Some(st)) if st.success() => break,
                    Ok(Some(st)) => {
                        return Err(format!(
                            "The download of {} stopped ({st}). Try again to carry on.",
                            f.path
                        ));
                    }
                    Ok(None) => {
                        let cur = len(&tmp);
                        let mbps = cur.saturating_sub(start) as f64
                            / (1u64 << 20) as f64
                            / t0.elapsed().as_secs_f64().max(0.5);
                        p.progress(
                            base + (had + cur) as f32 / total as f32 * span,
                            format!(
                                "{} / {}  ({mbps:.1} MB/s)",
                                crate::models::human_bytes(had + cur),
                                crate::models::human_bytes(total)
                            ),
                        );
                        std::thread::sleep(Duration::from_millis(400));
                    }
                    Err(e) => return Err(format!("curl error: {e}")),
                }
            }
        }
        if len(&tmp) != f.bytes {
            return Err(format!(
                "The download of {} stopped early ({} of {} bytes). Try again to carry on.",
                f.path,
                len(&tmp),
                f.bytes
            ));
        }
        if f.bytes > 100 << 20 {
            p.progress(
                base + (had + f.bytes) as f32 / total as f32 * span,
                format!("Checking {}", f.path),
            );
        }
        if let Err(e) = verify_sha(&tmp, &f.sha256) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled. What's here is kept: try again to carry on.".into());
        }
        std::fs::rename(&tmp, &dest)
            .map_err(|e| format!("Couldn't put {} in place: {e}", f.path))?;
        set_done(dir, Some(&name))?;
        had += f.bytes;
    }
    Ok(())
}

fn write_script(dir: &Path, plan: &Plan) -> Result<(), String> {
    let text = include_str!("assets/start-glimmer.sh").replace(
        "${CUDA_HOME:-/opt/cuda}",
        &format!("${{CUDA_HOME:-{}}}", plan.cuda.display()),
    );
    let path = dir.join("start-glimmer.sh");
    std::fs::write(&path, text).map_err(|e| format!("Couldn't write {}: {e}", path.display()))?;
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
    Ok(())
}

/// Installs Muse Glimmer, resuming whatever an earlier run finished.
pub fn install(
    ctx_size: u64,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<ModelProfile, String> {
    let plan = plan()?;
    let src = Source::real();
    let dir = folder();
    let root = crate::store::root();
    std::fs::create_dir_all(&root).map_err(|e| format!("Couldn't make {}: {e}", root.display()))?;
    if let Some(free) = free_disk_bytes(&root)
        && free < DISK_BYTES
    {
        return Err(format!(
            "Not enough disk space: {} free, about {} needed. Free some space and try again.",
            crate::models::human_bytes(free),
            crate::models::human_bytes(DISK_BYTES)
        ));
    }
    p.log(format!(
        "Muse Glimmer 1.5 30B · {} backend · CUDA {} · {}",
        plan.backend,
        plan.torch,
        crate::models::human_bytes(src.model_bytes() + src.drafter_bytes())
    ));
    p.log(
        "The engine is under the AGPL-3; the model under Apache 2.0 and Meta's usage policy."
            .into(),
    );

    ensure_engine(&dir, &plan, cancel, p)?;
    let py = ensure_python(&dir, &plan, cancel, p)?;
    build_engine(&dir, &py, &plan, cancel, p)?;

    p.step("4/5 · Downloading Muse Glimmer and its drafter…".into());
    download_files(
        &dir,
        "model",
        &src.model,
        &src.model_files,
        MODEL,
        0.36,
        0.48,
        cancel,
        p,
    )?;
    download_files(
        &dir,
        "drafter",
        &src.drafter,
        &src.drafter_files,
        DRAFTER,
        0.84,
        0.12,
        cancel,
        p,
    )?;

    p.step("5/5 · Writing the launcher…".into());
    write_script(&dir, &plan)?;
    set_done(&dir, Some("done"))?;
    let lacks = missing(&dir);
    if !lacks.is_empty() {
        return Err(format!(
            "{}. Try again; if it stays so, move the folder away first.",
            missing_words(&lacks)
        ));
    }
    p.progress(1.0, "Muse Glimmer is installed.".into());
    Ok(profile(ctx_size))
}

/// Builds only the engine (no model download), to prove the toolchain before fetching ~15 GB.
pub fn install_engine_only(cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    let plan = plan()?;
    let dir = folder();
    std::fs::create_dir_all(crate::store::root()).map_err(|e| e.to_string())?;
    ensure_engine(&dir, &plan, cancel, p)?;
    let py = ensure_python(&dir, &plan, cancel, p)?;
    build_engine(&dir, &py, &plan, cancel, p)?;
    write_script(&dir, &plan)?;
    p.progress(1.0, "The engine is built.".into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_list_is_complete() {
        let src = Source::real();
        assert_eq!(src.model_files.len(), 15);
        assert_eq!(src.drafter_files.len(), 7);
        assert!(src.model_bytes() > 14_000_000_000);
    }

    #[test]
    fn empty_model_folders_are_missing() {
        let dir = std::env::temp_dir().join(format!("qbot-muse-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(MODEL)).unwrap();
        std::fs::create_dir_all(dir.join(DRAFTER)).unwrap();
        let lacks = missing(&dir);
        assert!(lacks.contains(&"the model"));
        assert!(lacks.contains(&"the drafter"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn launcher_uses_6gib_prompt_cache() {
        let script = include_str!("assets/start-glimmer.sh");
        assert!(script.contains("CACHE_RAM=\"${CACHE_RAM:-6144}\""));
    }

    #[test]
    fn presets_follow_free_memory() {
        assert_eq!(choose(Some(18_000)).unwrap(), Preset::Fast);
        // A 16 GB card with a normal desktop still gets the drafter, even with
        // desktop VRAM fluctuations.
        assert_eq!(choose(Some(14_445)).unwrap(), Preset::Fast);
        assert_eq!(choose(Some(14_000)).unwrap(), Preset::Fast);
        assert_eq!(choose(Some(13_900)).unwrap(), Preset::Fast);
        assert_eq!(choose(Some(13_500)).unwrap(), Preset::Low);
        assert_eq!(choose(Some(13_000)).unwrap(), Preset::Low);
        assert!(choose(Some(8_000)).is_err());
        assert_eq!(Preset::Fast.env()[1], ("DRAFT_MAX", "15"));
        assert_eq!(Preset::Low.env()[1], ("DRAFT_MAX", "0"));
    }

    #[test]
    fn context_from_the_engines_list() {
        let body = r#"{"data":[{"id":"glimmer","meta":{"n_ctx":262144}}]}"#;
        assert_eq!(context_in(body), Some(262144));
        assert_eq!(context_in("{}"), None);
    }
}
