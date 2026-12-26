//! Muse Glimmer 1.5 30B Uncensored (OpenUncensored) as an EXL3 pack served by
//! TabbyAPI + ExLlamaV3, into `~/local-llm/tabbyapi`.
//!
//! TabbyAPI is cloned at a pinned commit and installed into its own Python 3.12 venv
//! (`uv pip install .[cu12]`, which pins the ExLlamaV3 1.7.6 wheel). The 14.6 GB EXL3
//! pack and the 1.3 GB DFlash 2 drafter come from Honkware at fixed revisions, each file
//! held to its size and (for the big shards) its SHA-256. A `config.yml` is written for
//! the chosen context and rewritten before every start; `start-tabby.sh` runs the server.
//! What was done is noted in `~/local-llm/tabbyapi/.qbot-setup.json`, so a run that
//! stopped carries on from there.
use crate::setup::{self, Progress};
use crate::store::{Engine, ModelProfile};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const FOLDER: &str = "tabbyapi";
/// Folders the earlier Basalt and C++ engines used; removed once this install works.
pub const LEGACY_FOLDERS: [&str; 2] = ["glimmer-basalt", "glimmer-exl3-cpp"];
pub const PORT: u16 = 8100;
pub const NAME: &str = "Muse Glimmer 1.5 30B Uncensored";
pub const ID: &str = "glimmer";
pub const MARK: &str = ".qbot-setup.json";

pub const MODEL_REPO: &str = "Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw";
pub const MODEL_REVISION: &str = "b61140db64d924cf2bda9053f73ca1fcca32fa78";
pub const MODEL_DIR: &str = "Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw";
pub const DRAFT_REPO: &str = "Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw";
pub const DRAFT_REVISION: &str = "0bf84e090e902fe40e99c3c269f50bad18e38456";
pub const DRAFT_DIR: &str = "Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw";

pub const TABBY_REPO: &str = "https://github.com/theroyallab/tabbyAPI";
pub const TABBY_COMMIT: &str = "e3fead4f08b309e40693da7ecf071ce48c17bbd4";
/// Wheel group: CUDA 13.2 + PyTorch 2.11 (needs driver R580+, which every card qbot
/// supports has). `cu12` is the same code built against CUDA 12.8 if this ever has to fall back.
pub const TABBY_EXTRAS: &str = "cu13";
pub const EXLLAMA_MIN: (u32, u32, u32) = (1, 7, 6);

/// One file of a pack: exact size, and the SHA-256 HF publishes for the big shards.
pub struct FileSpec {
    pub name: &'static str,
    pub bytes: u64,
    pub sha256: Option<&'static str>,
}

pub const MODEL_FILES: &[FileSpec] = &[
    FileSpec {
        name: "config.json",
        bytes: 6_665,
        sha256: None,
    },
    FileSpec {
        name: "generation_config.json",
        bytes: 178,
        sha256: None,
    },
    FileSpec {
        name: "chat_template.jinja",
        bytes: 17_034,
        sha256: None,
    },
    FileSpec {
        name: "model.safetensors.index.json",
        bytes: 343_874,
        sha256: None,
    },
    FileSpec {
        name: "processor_config.json",
        bytes: 1_119,
        sha256: None,
    },
    FileSpec {
        name: "quantization_config.json",
        bytes: 613_885,
        sha256: None,
    },
    FileSpec {
        name: "tokenizer.json",
        bytes: 28_129_897,
        sha256: Some("c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"),
    },
    FileSpec {
        name: "tokenizer_config.json",
        bytes: 79_967,
        sha256: None,
    },
    FileSpec {
        name: "model-00001-of-00002.safetensors",
        bytes: 8_527_247_761,
        sha256: Some("0e63731f856b6642584614d6e5d5e16a6e8c88f1e74333561d6ba55ab3913df1"),
    },
    FileSpec {
        name: "model-00002-of-00002.safetensors",
        bytes: 6_004_737_508,
        sha256: Some("6e916270f605fab60f1442a1084f3ec56a433be97d0dbab3704ef3cefa02d6e2"),
    },
];

pub const DRAFT_FILES: &[FileSpec] = &[
    FileSpec {
        name: "config.json",
        bytes: 1_624,
        sha256: None,
    },
    FileSpec {
        name: "quantization_config.json",
        bytes: 53_211,
        sha256: None,
    },
    FileSpec {
        name: "model.safetensors",
        bytes: 1_387_982_328,
        sha256: Some("395c4c6dc18fe7479229feb2d334fdc090fc468135c1b012ca84d86458487c2f"),
    },
];

/// Less memory on the card than this and the 3.0 bpw EXL3 pack does not fit with the drafter.
pub const CARD_MIB: u64 = 15_000;
/// Model, drafter, TabbyAPI, PyTorch/ExLlamaV3 and a margin.
pub const DISK_BYTES: u64 = 21_000_000_000;

/// Context tiers; TabbyAPI takes the chosen length as the cache size in `config.yml`.
pub const CTX_CHOICES: [(u64, &str, &str); 3] = [
    (131072, "128K", "fast · DFlash 2 · Q4 KV"),
    (196608, "192K", "long context"),
    (262144, "256K", "max context"),
];

pub fn folder() -> PathBuf {
    crate::store::root().join(FOLDER)
}

pub fn legacy_paths() -> Vec<PathBuf> {
    let root = crate::store::root();
    LEGACY_FOLDERS.iter().map(|f| root.join(f)).collect()
}

pub fn model_dir() -> PathBuf {
    folder().join("models").join(MODEL_DIR)
}

pub fn draft_dir() -> PathBuf {
    folder().join("models").join(DRAFT_DIR)
}

fn hf_url(repo: &str, revision: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/{revision}/{file}")
}

pub fn model_url(file: &str) -> String {
    hf_url(MODEL_REPO, MODEL_REVISION, file)
}

pub fn draft_url(file: &str) -> String {
    hf_url(DRAFT_REPO, DRAFT_REVISION, file)
}

pub fn model_bytes() -> u64 {
    MODEL_FILES.iter().map(|f| f.bytes).sum()
}

pub fn draft_bytes() -> u64 {
    DRAFT_FILES.iter().map(|f| f.bytes).sum()
}

pub fn profile(ctx: u64) -> ModelProfile {
    ModelProfile {
        name: NAME.into(),
        is_remote: false,
        // The launcher's working folder; this is what process discovery matches.
        model: FOLDER.into(),
        engine: Engine::Exl3,
        mmproj: String::new(),
        use_script: true,
        port: PORT,
        base_url: String::new(),
        api_key: String::new(),
        default_ctx: crate::models::clamp_ctx(crate::models::ModelKind::Muse, ctx),
        extra_args: String::new(),
    }
}

/// The TabbyAPI config for a context: one slot, Q4 KV (llm_panel's fast format), a 6 GiB
/// host-RAM K/V staging tier and a 10 GiB SSD third tier. The
/// disk cache writes through the RAM tier, so it needs a nonzero staging buffer. Vision
/// streams from RAM, the DFlash 2 drafter loads from the pack folder next to the model.
/// The 512-token prefill chunk keeps the load scratch at 64 MiB instead of 256. The
/// drafter follows qbot's 7-proposal OpenCode tune: 15 proposals wasted verifications on
/// tool calls, and a lower confidence target widened the batch enough to OOM at 256K.
pub fn config_text(ctx: u64) -> String {
    let ctx = crate::models::clamp_ctx(crate::models::ModelKind::Muse, ctx);
    format!(
        "# Written by qbot; rewritten before every start.
network:
  host: 127.0.0.1
  port: {PORT}
  disable_auth: true
model:
  model_dir: models
  model_name: {MODEL_DIR}
  served_model_name: {ID}
  backend: exllamav3
  max_seq_len: {ctx}
  cache_size: {ctx}
  cache_mode: Q4
  chunk_size: 512
  vision: true
  vision_offload: true
  gpu_split_auto: true
draft_model:
  draft_mode: model
  draft_model_dir: models
  draft_model_name: {DRAFT_DIR}
  draft_cache_mode: Q8
  draft_num_tokens: 7
  dynamic_draft: true
memory:
  sysmem_recurrent_cache: 0
  sysmem_kv_cache: 6144
  sysmem_multimodal_cache: 256
  disk_cache_dir: disk-cache
  disk_cache_size: 10240
"
    )
}

/// Writes `config.yml` for the context about to start.
pub fn write_config(ctx: u64) -> Result<(), String> {
    let dir = folder();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    let path = dir.join("config.yml");
    let tmp = dir.join("config.yml.tmp");
    std::fs::write(&tmp, config_text(ctx))
        .map_err(|e| format!("Couldn't write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("Couldn't write {}: {e}", path.display()))
}

fn write_script(dir: &Path) -> Result<(), String> {
    let text = include_str!("assets/start-tabby.sh");
    let path = dir.join("start-tabby.sh");
    std::fs::write(&path, text).map_err(|e| format!("Couldn't write {}: {e}", path.display()))?;
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
    Ok(())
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

/// Everything the model needs, checked before anything is fetched.
pub fn plan() -> Result<(), String> {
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
    if !crate::setup::is_blackwell(&cap, &name) {
        return Err(format!(
            "Muse Glimmer's EXL3 pack runs on RTX 50-series (Blackwell) cards. This one ({name}) is sm_{}.",
            cap.replace('.', "")
        ));
    }
    if !has_curl() {
        return Err("curl is missing. It downloads TabbyAPI and the model.".into());
    }
    Ok(())
}

fn file_ok(dir: &Path, f: &FileSpec) -> bool {
    dir.join(f.name)
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == f.bytes)
}

fn set_ok(dir: &Path, files: &[FileSpec]) -> bool {
    files.iter().all(|f| file_ok(dir, f))
}

/// The TabbyAPI + ExLlamaV3 install: version marker, or nothing.
pub fn engine_version() -> Option<String> {
    let text = std::fs::read_to_string(folder().join("engine.txt")).ok()?;
    let mut lines = text.lines();
    let version = lines.next()?.trim().to_string();
    let commit = lines.next().unwrap_or_default().trim();
    let extras = lines.next().unwrap_or_default().trim();
    (commit == TABBY_COMMIT && extras == TABBY_EXTRAS && !version.is_empty()).then_some(version)
}

/// One thing this computer has or lacks, for `qbot doctor` and the dry run.
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

pub fn checks() -> Vec<Check> {
    let gpu = crate::server::detect_gpu_full();
    let mut out = vec![
        Check {
            name: "GPU",
            ok: gpu.as_ref().is_some_and(|g| g.1 >= CARD_MIB),
            detail: gpu
                .map(|(n, mib, _)| format!("{n} · {:.1} GB (16 GB needed)", mib as f64 / 1024.0))
                .unwrap_or_else(|| "no NVIDIA card found".into()),
        },
        Check {
            name: "TabbyAPI",
            ok: folder().join("main.py").is_file()
                && folder().join(".venv/bin/python").is_file()
                && folder().join("start-tabby.sh").is_file(),
            detail: format!(
                "~/local-llm/{FOLDER} · ExLlamaV3 {} ({TABBY_EXTRAS})",
                engine_version().unwrap_or_else(|| "missing".into())
            ),
        },
        Check {
            name: "Model",
            ok: set_ok(&model_dir(), MODEL_FILES),
            detail: format!(
                "EXL3 SC 3.0 bpw · {}",
                crate::models::human_bytes(model_bytes())
            ),
        },
        Check {
            name: "Drafter",
            ok: set_ok(&draft_dir(), DRAFT_FILES),
            detail: format!(
                "DFlash 2 EXL3 3.0 bpw · {}",
                crate::models::human_bytes(draft_bytes())
            ),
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
    p.log(format!(
        "Engine: TabbyAPI at {} + ExLlamaV3 {} in ~/local-llm/{FOLDER}",
        &TABBY_COMMIT[..10],
        "1.7.6+"
    ));
    p.log(format!(
        "Pack: {MODEL_REPO} at {} ({} bytes)",
        &MODEL_REVISION[..10],
        model_bytes()
    ));
    p.log(format!(
        "Drafter: {DRAFT_REPO} at {} ({} bytes)",
        &DRAFT_REVISION[..10],
        draft_bytes()
    ));
    p.log(format!(
        "URL: {}",
        model_url(MODEL_FILES.last().unwrap().name)
    ));
    let lacks = missing(&folder());
    if lacks.is_empty() {
        p.log("Muse Glimmer is already installed.".into());
    } else {
        p.log(format!("Would install: {}", missing_words(&lacks)));
    }
    p.log("Dry run: nothing was downloaded or written.".into());
    Ok(())
}

/// The parts the install lacks, in words; empty when TabbyAPI, the model and the drafter are
/// all there.
pub fn missing(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if engine_version().is_none() {
        out.push(format!(
            "TabbyAPI with ExLlamaV3 {} is missing",
            exllama_min_label()
        ));
    }
    if !dir.join("start-tabby.sh").is_file() {
        out.push("start-tabby.sh is missing".to_string());
    }
    if !set_ok(&model_dir(), MODEL_FILES) {
        out.push("the model is missing".to_string());
    }
    if !set_ok(&draft_dir(), DRAFT_FILES) {
        out.push("the DFlash 2 drafter is missing".to_string());
    }
    out
}

fn exllama_min_label() -> String {
    let (a, b, c) = EXLLAMA_MIN;
    format!("{a}.{b}.{c}")
}

/// Reads `1.7.6`, tolerating suffixes such as `1.7.6+cu128`.
fn parse_version(text: &str) -> Option<(u32, u32, u32)> {
    let num = |s: &str| -> Option<u32> {
        s.chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .ok()
    };
    let mut it = text.trim().split('.');
    Some((
        num(it.next()?)?,
        num(it.next()?)?,
        it.next().and_then(num).unwrap_or(0),
    ))
}

pub fn is_installed() -> bool {
    missing(&folder()).is_empty()
}

pub fn missing_words(lacks: &[String]) -> String {
    let fix = "run `qbot setup --model muse`";
    match lacks {
        [] => String::new(),
        [one] => format!("{one} in ~/local-llm ({fix})"),
        [a, b] => format!("{a} and {b} in ~/local-llm ({fix})"),
        _ => format!("{} in ~/local-llm ({fix})", lacks.join(", ")),
    }
}

/// Whether qbot made a folder (uninstall refuses to delete somebody else's).
pub fn owns(path: &Path) -> bool {
    path.join(MARK).is_file()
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

fn set_done(dir: &Path, name: Option<&str>) -> Result<(), String> {
    let mut done = read_mark(dir);
    if let Some(n) = name
        && !done.iter().any(|d| d == n)
    {
        done.push(n.to_string());
    }
    let v = serde_json::json!({
        "done": done,
        "engine": format!("tabbyapi {TABBY_COMMIT}"),
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "drafter": DRAFT_REPO,
        "drafter_revision": DRAFT_REVISION,
    });
    let tmp = dir.join(format!("{MARK}.tmp"));
    std::fs::write(&tmp, serde_json::to_string_pretty(&v).unwrap_or_default())
        .map_err(|e| format!("Couldn't write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dir.join(MARK))
        .map_err(|e| format!("Couldn't write {}: {e}", dir.join(MARK).display()))
}

fn engine_step() -> String {
    format!("engine {TABBY_COMMIT}")
}

fn model_step() -> String {
    format!("model {MODEL_REVISION}")
}

fn draft_step() -> String {
    format!("drafter {DRAFT_REVISION}")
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

/// Curl one file, resumable, into `<dir>/<name>`; verified by size (and SHA when known).
#[allow(clippy::too_many_arguments)]
fn download_file(
    dir: &Path,
    spec: &FileSpec,
    url: &str,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
    base: f32,
    span: f32,
    done: u64,
    total: u64,
) -> Result<(), String> {
    let dest = dir.join(spec.name);
    if file_ok(dir, spec) {
        p.progress(
            base + (done + spec.bytes) as f32 / total as f32 * span,
            format!("{} ({})", spec.name, crate::models::human_bytes(spec.bytes)),
        );
        return Ok(());
    }
    let tmp = {
        let mut os = dest.as_os_str().to_owned();
        os.push(".part");
        PathBuf::from(os)
    };
    if tmp.metadata().is_ok_and(|m| m.len() > spec.bytes) {
        let _ = std::fs::remove_file(&tmp);
    }
    let start = tmp.metadata().map(|m| m.len()).unwrap_or(0);
    p.log(format!(
        "Downloading {} (~{}, resumable)…",
        spec.name,
        crate::models::human_bytes(spec.bytes)
    ));
    let t0 = Instant::now();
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
        .arg(url)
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
                    spec.name
                ));
            }
            Ok(None) => {
                let cur = tmp.metadata().map(|m| m.len()).unwrap_or(0);
                let mbps = (cur.saturating_sub(start)) as f64
                    / (1u64 << 20) as f64
                    / t0.elapsed().as_secs_f64().max(0.5);
                p.progress(
                    base + (done + cur) as f32 / total as f32 * span,
                    format!(
                        "{} / {}  ({mbps:.1} MB/s)",
                        crate::models::human_bytes(cur),
                        crate::models::human_bytes(spec.bytes)
                    ),
                );
                std::thread::sleep(Duration::from_millis(400));
            }
            Err(e) => return Err(format!("curl error: {e}")),
        }
    }
    let got = tmp.metadata().map(|m| m.len()).unwrap_or(0);
    if got != spec.bytes {
        return Err(format!(
            "The download of {} stopped early ({} of {} bytes). Try again to carry on.",
            spec.name, got, spec.bytes
        ));
    }
    if let Some(want) = spec.sha256
        && let Err(e) = verify_sha(&tmp, want)
    {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled. What's here is kept: try again to carry on.".into());
    }
    std::fs::rename(&tmp, &dest)
        .map_err(|e| format!("Couldn't put {} in place: {e}", spec.name))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn download_set(
    dir: &Path,
    files: &[FileSpec],
    url_for: impl Fn(&str) -> String,
    total: u64,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
    base: f32,
    span: f32,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    let mut done = 0;
    for spec in files {
        download_file(
            dir,
            spec,
            &url_for(spec.name),
            cancel,
            p,
            base,
            span,
            done,
            total,
        )?;
        done += spec.bytes;
    }
    Ok(())
}

/// Installs TabbyAPI at the pinned commit into `~/local-llm/tabbyapi` with its venv.
fn ensure_tabby(
    cancel: &Arc<AtomicBool>,
    uv_bin: &Path,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let dir = folder();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    let venv = dir.join(".venv");
    let py = venv.join("bin/python");
    if let Some(v) = engine_version()
        && dir.join("main.py").is_file()
        && py.is_file()
    {
        p.log(format!("TabbyAPI with ExLlamaV3 {v} ready."));
        return Ok(());
    }
    // An earlier run may have finished the wheels but stopped before writing the marker.
    // Adopt a working venv instead of downloading the same 4 GB again.
    if dir.join("main.py").is_file()
        && py.is_file()
        && let Ok((v, cuda)) = probe_exllama(&py)
        && parse_version(&v).is_some_and(|v| v >= EXLLAMA_MIN)
        && cuda_major_ok(&cuda)
    {
        write_engine_marker(&dir, &v)?;
        p.log(format!(
            "Adopted the existing TabbyAPI with ExLlamaV3 {v} ({TABBY_EXTRAS})."
        ));
        return Ok(());
    }
    p.log(format!("Downloading TabbyAPI at {}…", &TABBY_COMMIT[..10]));
    let archive = crate::store::root().join(format!("tabbyapi-{}.tar.gz", &TABBY_COMMIT[..12]));
    let st = Command::new("curl")
        .args(["-fL", "-sS", "-o"])
        .arg(&archive)
        .arg(format!("{TABBY_REPO}/archive/{TABBY_COMMIT}.tar.gz"))
        .status()
        .map_err(|e| format!("Failed to download TabbyAPI: {e}"))?;
    if cancel.load(Ordering::Relaxed) {
        let _ = std::fs::remove_file(&archive);
        return Err("Cancelled. What's here is kept: try again to carry on.".into());
    }
    if !st.success() {
        return Err("Failed to download the TabbyAPI archive".into());
    }
    p.log("Extracting TabbyAPI…".into());
    let st = Command::new("tar")
        .args(["-xzf"])
        .arg(&archive)
        .arg("-C")
        .arg(&dir)
        .args(["--strip-components=1"])
        .status()
        .map_err(|e| format!("tar failed: {e}"))?;
    let _ = std::fs::remove_file(&archive);
    if !st.success() {
        return Err("Failed to extract the TabbyAPI archive".into());
    }

    p.log("Creating the Python 3.12 environment…".into());
    // A venv from an interrupted or older (cu12) run would mix torch versions; start clean.
    if venv.exists() {
        let _ = std::fs::remove_dir_all(&venv);
    }
    let _ = std::fs::remove_dir_all(dir.join("build"));
    let st = Command::new(uv_bin)
        .args(["venv", "--python", "3.12", "--allow-existing"])
        .arg(&venv)
        .current_dir(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .map_err(|e| format!("Failed to run uv venv: {e}"))?;
    if !st.success() {
        return Err("uv venv failed inside the TabbyAPI folder".into());
    }

    let py = venv.join("bin/python");
    p.log(format!(
        "Installing TabbyAPI, PyTorch and ExLlamaV3 ({TABBY_EXTRAS}, about 4 GB of wheels)…"
    ));
    p.log("On a slow link this takes a while; the lines below show uv's progress.".into());
    let mut cmd = Command::new(uv_bin);
    cmd.args(["pip", "install", "--python"])
        .arg(&py)
        .arg(format!(".[{TABBY_EXTRAS}]"))
        .current_dir(&dir);
    run_streamed(&mut cmd, cancel, p, "the TabbyAPI wheels")?;

    let (version, cuda) = probe_exllama(&py)
        .map_err(|e| format!("TabbyAPI was installed but ExLlamaV3 does not import:\n{e}"))?;
    let (a, b, c) = EXLLAMA_MIN;
    if !parse_version(&version).is_some_and(|v| v >= (a, b, c)) {
        return Err(format!(
            "ExLlamaV3 {version} was installed, but {a}.{b}.{c} or newer is needed for Muse Glimmer."
        ));
    }
    if !cuda_major_ok(&cuda) {
        return Err(format!(
            "The {TABBY_EXTRAS} wheels installed torch for CUDA {cuda}; run the setup again."
        ));
    }
    write_engine_marker(&dir, &version)?;
    p.log(format!(
        "TabbyAPI with ExLlamaV3 {version} ({TABBY_EXTRAS}) installed."
    ));
    Ok(())
}

/// Asks a venv's Python for the ExLlamaV3 version and torch's CUDA version; returns the
/// import error when it fails (exllamav3 has no `__version__`, so the wheel metadata is read).
fn probe_exllama(py: &Path) -> Result<(String, String), String> {
    let out = Command::new(py)
        .args([
            "-c",
            "import exllamav3, torch, importlib.metadata as md; \
             print(md.version('exllamav3')); print(torch.version.cuda or '')",
        ])
        .output()
        .map_err(|e| format!("Couldn't run the ExLlamaV3 check: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = err.lines().rev().take(8).collect();
        return Err(tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut lines = text.lines();
    let version = lines.next().unwrap_or_default().trim().to_string();
    let cuda = lines.next().unwrap_or_default().trim().to_string();
    if version.is_empty() {
        return Err("ExLlamaV3 reported no version".into());
    }
    Ok((version, cuda))
}

/// Whether torch's CUDA major matches the wheel group being installed.
fn cuda_major_ok(cuda: &str) -> bool {
    let want = if TABBY_EXTRAS == "cu13" { "13" } else { "12" };
    cuda.starts_with(want)
}

fn write_engine_marker(dir: &Path, version: &str) -> Result<(), String> {
    std::fs::write(
        dir.join("engine.txt"),
        format!("{version}\n{TABBY_COMMIT}\n{TABBY_EXTRAS}\n"),
    )
    .map_err(|e| format!("Couldn't write the engine marker: {e}"))
}

/// Runs a command whose stderr is a log, forwarding each line to the progress sink and a
/// heartbeat every 15 s (uv draws no progress bar when its output is piped).
fn run_streamed(
    cmd: &mut Command,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
    what: &str,
) -> Result<(), String> {
    use std::io::BufRead;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Couldn't start installing {what}: {e}"))?;
    let stderr = child.stderr.take().ok_or("no stderr pipe")?;
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let reader_thread = std::thread::spawn(move || {
        let reader = std::io::BufReader::new(stderr);
        for line in reader.lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let cache = PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/uv");
    let cache_start = crate::models::size_of(&cache);
    let mut last_beat = Instant::now();
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Cancelled. What's here is kept: try again to carry on.".into());
        }
        while let Ok(line) = rx.try_recv() {
            let line = strip_ansi(&line);
            if !line.trim().is_empty() {
                p.log(line);
            }
        }
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            // The pipe closes with the process; drain the last lines (uv's error, if any).
            let _ = reader_thread.join();
            while let Ok(line) = rx.try_recv() {
                let line = strip_ansi(&line);
                if !line.trim().is_empty() {
                    p.log(line);
                }
            }
            return if st.success() {
                Ok(())
            } else {
                Err(format!("Installing {what} failed ({st})"))
            };
        }
        if last_beat.elapsed() >= Duration::from_secs(15) {
            let got = crate::models::size_of(&cache).saturating_sub(cache_start);
            p.log(format!(
                "still installing {what}… ({} downloaded into the uv cache)",
                crate::models::human_bytes(got)
            ));
            last_beat = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Removes ANSI escapes (uv's spinner/progress when it decides to draw them).
fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            if it.peek() == Some(&'[') {
                let _ = it.next();
                for c in it.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else if c != '\r' {
            out.push(c);
        }
    }
    out
}

/// Removes the folders the Basalt and C++ engines used, once the new install works.
fn remove_legacy(p: &mut dyn Progress) {
    for path in legacy_paths() {
        if !path.exists() {
            continue;
        }
        if !owns(&path) {
            p.log(format!(
                "Left {} alone (qbot didn't create it).",
                path.display()
            ));
            continue;
        }
        match std::fs::remove_dir_all(&path) {
            Ok(()) => p.log(format!("Removed the old engine folder {}.", path.display())),
            Err(e) => p.log(format!("Couldn't remove {}: {e}", path.display())),
        }
    }
}

/// Installs Muse Glimmer, resuming whatever an earlier run finished.
pub fn install(
    ctx_size: u64,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<ModelProfile, String> {
    plan()?;
    let dir = folder();
    let root = crate::store::root();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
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
        "Muse Glimmer 1.5 30B Uncensored · EXL3 3.0 bpw · {} model + {} drafter",
        crate::models::human_bytes(model_bytes()),
        crate::models::human_bytes(draft_bytes())
    ));
    p.log(
        "The pack is Apache 2.0 with Meta's usage policy; TabbyAPI is AGPL-3, ExLlamaV3 MIT."
            .into(),
    );
    set_done(&dir, None)?;

    p.step("1/4 · Preparing TabbyAPI and ExLlamaV3…".into());
    let uv = setup::ensure_uv(p)?;
    ensure_tabby(cancel, &uv, p)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled. What's here is kept: try again to carry on.".into());
    }
    set_done(&dir, Some(&engine_step()))?;

    p.step("2/4 · Downloading the EXL3 model…".into());
    download_set(
        &model_dir(),
        MODEL_FILES,
        model_url,
        model_bytes(),
        cancel,
        p,
        0.20,
        0.62,
    )?;
    set_done(&dir, Some(&model_step()))?;

    p.step("3/4 · Downloading the DFlash 2 drafter…".into());
    download_set(
        &draft_dir(),
        DRAFT_FILES,
        draft_url,
        draft_bytes(),
        cancel,
        p,
        0.83,
        0.14,
    )?;
    set_done(&dir, Some(&draft_step()))?;

    p.step("4/4 · Writing the TabbyAPI config and launcher…".into());
    write_config(ctx_size)?;
    write_script(&dir)?;
    remove_legacy(p);
    set_done(&dir, Some("done"))?;

    let lacks = missing(&dir);
    if !lacks.is_empty() {
        return Err(format!(
            "The install finished, but {}.",
            missing_words(&lacks)
        ));
    }
    p.progress(1.0, "Muse Glimmer is installed.".into());
    Ok(profile(ctx_size))
}

/// Prepares only TabbyAPI + ExLlamaV3 and the launcher, without the 16 GB of packs.
pub fn install_engine_only(cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    plan()?;
    let dir = folder();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    set_done(&dir, None)?;
    let uv = setup::ensure_uv(p)?;
    ensure_tabby(cancel, &uv, p)?;
    write_script(&dir)?;
    p.progress(1.0, "TabbyAPI is ready.".into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packs_are_pinned() {
        assert_eq!(
            MODEL_FILES.iter().map(|f| f.bytes).sum::<u64>(),
            model_bytes()
        );
        assert_eq!(
            DRAFT_FILES.iter().map(|f| f.bytes).sum::<u64>(),
            draft_bytes()
        );
        assert_eq!(model_bytes(), 14_561_177_888);
        assert_eq!(
            model_url("config.json"),
            "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw/resolve/b61140db64d924cf2bda9053f73ca1fcca32fa78/config.json"
        );
        assert_eq!(
            draft_url("model.safetensors"),
            "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw/resolve/0bf84e090e902fe40e99c3c269f50bad18e38456/model.safetensors"
        );
        for f in MODEL_FILES.iter().chain(DRAFT_FILES) {
            if let Some(sha) = f.sha256 {
                assert_eq!(sha.len(), 64);
                assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    #[test]
    fn the_config_asks_for_the_tier_and_the_drafter() {
        let c = config_text(262_144);
        assert!(c.contains("max_seq_len: 262144"));
        assert!(c.contains("cache_size: 262144"));
        assert!(c.contains("cache_mode: Q4"));
        assert!(c.contains("chunk_size: 512"));
        assert!(c.contains("model_name: Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw"));
        assert!(c.contains("draft_model_name: Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw"));
        assert!(c.contains("served_model_name: glimmer"));
        assert!(c.contains("vision: true"));
        assert!(c.contains("draft_cache_mode: Q8"));
        assert!(c.contains("draft_num_tokens: 7"));
        assert!(c.contains("dynamic_draft: true"));
        assert!(c.contains("sysmem_recurrent_cache: 0"));
        assert!(c.contains("sysmem_kv_cache: 6144"));
        assert!(c.contains("sysmem_multimodal_cache: 256"));
        assert!(c.contains("disk_cache_dir: disk-cache"));
        assert!(c.contains("disk_cache_size: 10240"));
        // Out-of-range requests are clamped to the top tier.
        assert!(config_text(1 << 30).contains("max_seq_len: 262144"));
    }

    #[test]
    fn launcher_runs_tabbyapi() {
        let script = include_str!("assets/start-tabby.sh");
        assert!(script.contains("main.py"));
        assert!(script.contains(".venv/bin/python"));
        assert!(!script.contains("basalt"));
    }

    #[test]
    fn a_short_or_missing_file_is_not_ok() {
        let dir = std::env::temp_dir().join(format!("qbot-tabby-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!set_ok(&dir, DRAFT_FILES));
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        assert!(!file_ok(&dir, &DRAFT_FILES[0]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_the_exllama_version() {
        assert_eq!(parse_version("1.7.6"), Some((1, 7, 6)));
        assert_eq!(parse_version("1.7.6+cu128"), Some((1, 7, 6)));
        assert_eq!(parse_version("1.7.6+cu132.torch2.11.0"), Some((1, 7, 6)));
        assert_eq!(parse_version("1.8"), Some((1, 8, 0)));
        assert_eq!(parse_version("garbage"), None);
        assert!((1, 7, 6) >= EXLLAMA_MIN);
        assert!((1, 7, 5) < EXLLAMA_MIN);
    }

    #[test]
    fn streamed_output_reaches_the_log() {
        struct Print(Vec<String>);
        impl Progress for Print {
            fn log(&mut self, msg: String) {
                self.0.push(msg);
            }
            fn step(&mut self, _msg: String) {}
            fn progress(&mut self, _frac: f32, _detail: String) {}
        }
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo hello >&2; printf '\\033[31mred\\033[0m\\n' >&2"]);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut p = Print(Vec::new());
        run_streamed(&mut cmd, &cancel, &mut p, "the test").unwrap();
        assert!(p.0.iter().any(|l| l == "hello"), "logs: {:?}", p.0);
        assert!(p.0.iter().any(|l| l == "red"), "logs: {:?}", p.0);
    }

    #[test]
    fn missing_points_at_the_setup_command() {
        assert_eq!(
            missing_words(&["the model is missing".to_string()]),
            "the model is missing in ~/local-llm (run `qbot setup --model muse`)"
        );
        assert_eq!(
            missing_words(&["a".to_string(), "b".to_string()]),
            "a and b in ~/local-llm (run `qbot setup --model muse`)"
        );
    }
}
