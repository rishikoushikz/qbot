//! Muse Glimmer 1.5 30B Uncensored (OpenUncensored) as an EXL3 pack served by the native
//! `glimmer-exl3-cpp` engine (llm_panel's), into `~/local-llm/glimmer-exl3-cpp`.
//!
//! The engine is fetched at a pinned commit, its own Python 3.12 environment gets PyTorch
//! and `requirements-linux.txt`, then `tools/prepare.py` and `tools/build_linux.py` build
//! it for the card. The 14.6 GB EXL3 pack and the 1.7 GB DFlash 2 drafter come from
//! Hugging Face at fixed revisions, each file held to its size and (for the big shards) its
//! SHA-256. `start-glimmer.sh` runs the server with llm_panel's defaults: Q4 KV, an 8 GiB
//! host-RAM cache and no SSD tier. What was done is noted in
//! `~/local-llm/glimmer-exl3-cpp/.qbot-setup.json`, so a run that stopped carries on from there.
use crate::setup::{self, Progress};
use crate::store::{Engine, ModelProfile};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const FOLDER: &str = "glimmer-exl3-cpp";
/// Folders the earlier Basalt and TabbyAPI engines used; removed once this install works.
pub const LEGACY_FOLDERS: [&str; 2] = ["tabbyapi", "glimmer-basalt"];
pub const PORT: u16 = 8100;
pub const NAME: &str = "Muse Glimmer 1.5 30B Uncensored";
pub const ID: &str = "glimmer";
pub const MARK: &str = ".qbot-setup.json";

pub const MODEL_REPO: &str = "Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw";
pub const MODEL_REVISION: &str = "b61140db64d924cf2bda9053f73ca1fcca32fa78";
pub const MODEL_DIR: &str = "Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw";
pub const DRAFT_REPO: &str = "aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed";
pub const DRAFT_REVISION: &str = "8412b274ab5db8d7e8ef2603a87ad240fed26adb";
pub const DRAFT_DIR: &str = "Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed";

pub const ENGINE_URL: &str = "https://github.com/snirjhar-colab/glimmer-exl3-cpp";
pub const ENGINE_COMMIT: &str = "04113b912328e2f0ce182750cb45cc2c0e1572ed";
/// The built program, beside its sources in the engine folder.
pub const ENGINE_PROGRAM: &str = "glimmer-exl3-cpp";
pub const TORCH_VERSION: &str = "2.10.0";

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
        name: "LICENSE",
        bytes: 11_358,
        sha256: Some("cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    },
    FileSpec {
        name: "README.md",
        bytes: 7_775,
        sha256: Some("3c8d9fafe1aaed5cdedcaf46145d0f9317f75dc8ada70226a7b26065d7bbc84f"),
    },
    FileSpec {
        name: "SHA256SUMS.txt",
        bytes: 566,
        sha256: Some("278602c47c6cb479c5706e8bd0dba2269a86c7eaca7c2c5a21d17ab8971b704a"),
    },
    FileSpec {
        name: "USAGE_POLICY.md",
        bytes: 5_238,
        sha256: Some("d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af"),
    },
    FileSpec {
        name: "config.json",
        bytes: 1_623,
        sha256: Some("29db5fb50147f539510ea25d5fcbf7b3d8e2c998bb0e27f7259ee3667c637ae6"),
    },
    FileSpec {
        name: "model.safetensors",
        bytes: 1_707_469_880,
        sha256: Some("0ece8452e2bff63dd58ea6f1761b2f38d57b633b4d512dabd4ed9b9d6b84bc5d"),
    },
    FileSpec {
        name: "quantization_config.json",
        bytes: 53_210,
        sha256: Some("86f1577cdaf528cafaf6258619974760d65e7c417a1ba3f2ef93296800641b1d"),
    },
];

/// Less memory on the card than this and the 3.0 bpw EXL3 pack does not fit with the drafter.
pub const CARD_MIB: u64 = 15_000;
/// Model, drafter, engine, PyTorch and a margin.
pub const DISK_BYTES: u64 = 21_000_000_000;

/// Context tiers; the launcher takes the chosen length as its default CTX.
pub const CTX_CHOICES: [(u64, &str, &str); 3] = [
    (131072, "128K", "fast · DFlash 2 · Q4 KV"),
    (196608, "192K", "long context"),
    (262144, "256K", "max context"),
];

/// How Muse is started, llm_panel's presets: its context, how the cache is kept, and whether
/// the small drafter runs along.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preset {
    /// Fast when it fits on the card, else Low memory; never a shorter context.
    #[default]
    Auto,
    Fast,
    Low,
    Safe,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::Auto, Preset::Fast, Preset::Low, Preset::Safe];

    /// Its name in the settings ("" for Auto).
    pub fn key(self) -> &'static str {
        match self {
            Preset::Auto => "",
            Preset::Fast => "fast",
            Preset::Low => "low",
            Preset::Safe => "safe",
        }
    }

    /// What isn't known is Auto.
    pub fn parse(s: &str) -> Preset {
        Preset::ALL
            .into_iter()
            .find(|p| p.key() == s.trim())
            .unwrap_or_default()
    }

    pub fn name(self) -> &'static str {
        match self {
            Preset::Auto => "Automatic",
            Preset::Fast => "Fast",
            Preset::Low => "Low memory",
            Preset::Safe => "Safe",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Preset::Auto => "Fast if it fits, else Low memory",
            Preset::Fast => "about 14 GB of the card",
            Preset::Low => "about 12.5 GB, a third of the speed",
            Preset::Safe => "about 13.5 GB, short context",
        }
    }

    pub fn ctx(self) -> u64 {
        if self == Preset::Safe {
            32_768
        } else {
            262_144
        }
    }

    /// The start script's variables. [`Preset::Auto`] is settled before ([`choose`]).
    pub fn env(self) -> [(&'static str, &'static str); 3] {
        match self {
            Preset::Auto | Preset::Fast => [("CTX", "262144"), ("KV", "Q4"), ("DRAFT_MAX", "7")],
            Preset::Low => [("CTX", "262144"), ("KV", "Q4"), ("DRAFT_MAX", "0")],
            Preset::Safe => [("CTX", "32768"), ("KV", "Q6"), ("DRAFT_MAX", "7")],
        }
    }

    /// The card's free memory it wants, MiB: what the engine took at most in the measured runs
    /// (long prompts and a picture: 14,323, 12,555 and 13,485) and a little room.
    pub fn needs(self) -> u64 {
        match self {
            Preset::Auto | Preset::Fast => 14_600,
            Preset::Low => 12_700,
            Preset::Safe => 13_650,
        }
    }

    /// One-line launch summary for the TUI: context, KV, whether the DFlash 2 drafter runs,
    /// and roughly how much of the card it wants. Automatic's drafter depends on free VRAM.
    pub fn summary(self) -> String {
        let gb = |mib: u64| format!("{:.1} GB", mib as f64 / 1024.0);
        if self == Preset::Auto {
            return format!(
                "{} · Q4 · DFlash on/off · ~{}–{}",
                crate::store::fmt_k(self.ctx()),
                gb(Preset::Low.needs()),
                gb(Preset::Fast.needs()),
            );
        }
        let env = self.env();
        let kv = env
            .iter()
            .find(|(k, _)| *k == "KV")
            .map(|(_, v)| *v)
            .unwrap_or("Q4");
        let draft_on = env
            .iter()
            .find(|(k, _)| *k == "DRAFT_MAX")
            .map(|(_, v)| *v != "0")
            .unwrap_or(false);
        format!(
            "{} · {} · DFlash {} · ~{}",
            crate::store::fmt_k(self.ctx()),
            kv,
            if draft_on { "on" } else { "off" },
            gb(self.needs()),
        )
    }
}

/// The preset to start with `free` MiB of the card free (`None`: nobody can say), or why none is.
/// One the user picked is tried as it is.
pub fn choose(pick: Preset, free: Option<u64>) -> Result<Preset, String> {
    match (pick, free) {
        (Preset::Auto, Some(f)) if f < Preset::Low.needs() => Err(no_room(Preset::Low, Some(f))),
        (Preset::Auto, Some(f)) if f < Preset::Fast.needs() => Ok(Preset::Low),
        (Preset::Auto, _) => Ok(Preset::Fast),
        (p, _) => Ok(p),
    }
}

/// Not enough memory on the card, in words.
pub fn no_room(p: Preset, free: Option<u64>) -> String {
    let gb = |mib: u64| format!("{:.1} GB", mib as f64 / 1024.0);
    let had = free
        .map(|f| format!(" and {} is free", gb(f)))
        .unwrap_or_default();
    let tip = if p == Preset::Low {
        "Close what else uses the card."
    } else {
        "Close what else uses the card, or pick Low memory."
    };
    format!(
        "Not enough memory on the graphics card: {} needs about {}{had}. {tip}",
        p.name(),
        gb(p.needs())
    )
}

/// The card's free VRAM in MiB, from `nvidia-smi`, when it can say.
pub fn free_vram_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

pub fn folder() -> PathBuf {
    crate::store::root().join(FOLDER)
}

/// The key the engine's API expects. The engine makes it at its first start, in its own
/// `.work/tabby/api_tokens.yml` (JSON, despite the name); `None` before that, or if the
/// file can't be read. It's never kept in qbot's settings: the engine can regenerate it.
pub fn api_key() -> Option<String> {
    key_in(&folder())
}

fn key_in(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join(".work/tabby/api_tokens.yml")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v["api_key"]
        .as_str()
        .map(str::trim)
        .filter(|k| !k.is_empty() && k.bytes().all(|b| b.is_ascii_graphic()))
        .map(String::from)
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

pub fn profile(preset: Preset) -> ModelProfile {
    ModelProfile {
        name: NAME.into(),
        is_remote: false,
        // The launcher's working folder; this is what process discovery matches.
        model: FOLDER.into(),
        engine: Engine::Glimmer,
        mmproj: String::new(),
        use_script: true,
        port: PORT,
        base_url: String::new(),
        api_key: String::new(),
        default_ctx: crate::models::clamp_ctx(crate::models::ModelKind::Muse, preset.ctx()),
        preset: preset.key().into(),
        extra_args: String::new(),
    }
}

/// `start-glimmer.sh` with the chosen context as its default: llm_panel's launcher — Q4
/// KV, an 8 GiB host-RAM cache, no SSD tier, the drafter at 7 proposals.
pub fn script_text(ctx: u64) -> String {
    let ctx = crate::models::clamp_ctx(crate::models::ModelKind::Muse, ctx);
    include_str!("assets/start-glimmer.sh").replace("__CTX__", &ctx.to_string())
}

/// Writes `start-glimmer.sh` for the context about to start.
pub fn write_script(dir: &Path, ctx: u64) -> Result<(), String> {
    let path = dir.join("start-glimmer.sh");
    std::fs::write(&path, script_text(ctx))
        .map_err(|e| format!("Couldn't write {}: {e}", path.display()))?;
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
        return Err("curl is missing. It downloads the engine and the model.".into());
    }
    cuda_toolkit()?;
    if !has_compiler() {
        return Err("A C++ compiler is missing (g++ or c++). It builds the engine.".into());
    }
    Ok(())
}

/// The CUDA toolkit to build with: its folder and the version `nvcc --version` names.
fn cuda_toolkit() -> Result<(PathBuf, (u32, u32)), String> {
    let dir = std::env::var_os("CUDA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.join("bin/nvcc").is_file())
        .or_else(|| Some(PathBuf::from("/opt/cuda")).filter(|p| p.join("bin/nvcc").is_file()))
        .ok_or_else(|| {
            "NVIDIA's CUDA toolkit is missing (looked in $CUDA_HOME and /opt/cuda).".to_string()
        })?;
    let nvcc = dir.join("bin/nvcc");
    let out = Command::new(&nvcc)
        .arg("--version")
        .output()
        .map_err(|e| format!("Couldn't run {}: {e}", nvcc.display()))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let text = if stdout.trim().is_empty() {
        String::from_utf8_lossy(&out.stderr).into_owned()
    } else {
        stdout.into_owned()
    };
    let version = parse_nvcc(&text).ok_or_else(|| {
        format!(
            "Couldn't read the CUDA version from {} --version.",
            nvcc.display()
        )
    })?;
    Ok((dir, version))
}

/// "Cuda compilation tools, release 13.5, V13.5.79" → (13, 5)
fn parse_nvcc(text: &str) -> Option<(u32, u32)> {
    let (major, minor) = text
        .split("release ")
        .nth(1)?
        .split(',')
        .next()?
        .trim()
        .split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn has_compiler() -> bool {
    ["g++", "c++", "clang++"].iter().any(|c| {
        Command::new(c)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

/// PyTorch's wheel list for the toolkit (PyTorch refuses a toolkit of another major version).
fn torch_index(version: (u32, u32)) -> Result<&'static str, String> {
    match version {
        (13, _) => Ok("cu130"),
        (12, 8..) => Ok("cu128"),
        (major, minor) => Err(format!(
            "The engine needs CUDA toolkit 12.8 or 13; version {major}.{minor} is installed."
        )),
    }
}

fn file_ok(dir: &Path, f: &FileSpec) -> bool {
    dir.join(f.name)
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == f.bytes)
}

fn set_ok(dir: &Path, files: &[FileSpec]) -> bool {
    files.iter().all(|f| file_ok(dir, f))
}

/// The glimmer-exl3-cpp install: version marker, or nothing.
pub fn engine_version() -> Option<String> {
    let text = std::fs::read_to_string(folder().join("engine.txt")).ok()?;
    let mut lines = text.lines();
    let version = lines.next()?.trim().to_string();
    let commit = lines.next().unwrap_or_default().trim();
    (commit == ENGINE_COMMIT && !version.is_empty()).then_some(version)
}

/// One thing this computer has or lacks, for `qbot doctor` and the dry run.
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

pub fn checks() -> Vec<Check> {
    let gpu = crate::server::detect_gpu_full();
    let cuda = cuda_toolkit();
    let compiler = has_compiler();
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
            ok: cuda.is_ok(),
            detail: match &cuda {
                Ok((dir, (major, minor))) => format!("{major}.{minor} · {}", dir.display()),
                Err(e) => e.clone(),
            },
        },
        Check {
            name: "Compiler",
            ok: compiler,
            detail: if compiler {
                "a C++ compiler is installed".into()
            } else {
                "a C++ compiler is missing (g++ or c++)".to_string()
            },
        },
        Check {
            name: "Engine",
            ok: engine_version().is_some()
                && folder().join(ENGINE_PROGRAM).is_file()
                && folder().join(".venv/bin/python").is_file()
                && folder().join("start-glimmer.sh").is_file(),
            detail: format!(
                "~/local-llm/{FOLDER} · glimmer-exl3-cpp {}",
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
                "DFlash 2 EXL3 4.0 bpw · {}",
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
        "Engine: glimmer-exl3-cpp at {} in ~/local-llm/{FOLDER}",
        &ENGINE_COMMIT[..10]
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
    p.log(format!(
        "Presets: {}",
        Preset::ALL
            .iter()
            .map(|p| format!("{} ({})", p.name(), p.hint()))
            .collect::<Vec<_>>()
            .join(" · ")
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

/// The parts the install lacks, in words; empty when the engine, the model and the drafter are
/// all there.
pub fn missing(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if engine_version().is_none() {
        out.push("the glimmer-exl3-cpp engine is missing".to_string());
    }
    if !dir.join("start-glimmer.sh").is_file() {
        out.push("start-glimmer.sh is missing".to_string());
    }
    if !set_ok(&model_dir(), MODEL_FILES) {
        out.push("the model is missing".to_string());
    }
    if !set_ok(&draft_dir(), DRAFT_FILES) {
        out.push("the DFlash 2 drafter is missing".to_string());
    }
    out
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
        "engine": format!("glimmer-exl3-cpp {ENGINE_COMMIT}"),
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
    format!("engine {ENGINE_COMMIT}")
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

/// Installs the native glimmer-exl3-cpp engine at the pinned commit into
/// `~/local-llm/glimmer-exl3-cpp`, with its venv and a build for this card.
fn ensure_engine(
    cancel: &Arc<AtomicBool>,
    uv_bin: &Path,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let dir = folder();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    let venv = dir.join(".venv");
    let py = venv.join("bin/python");
    if let Some(v) = engine_version()
        && dir.join(ENGINE_PROGRAM).is_file()
        && py.is_file()
    {
        p.log(format!("glimmer-exl3-cpp {v} ready."));
        return Ok(());
    }
    let (cuda_dir, cuda_version) = cuda_toolkit()?;
    let torch_list = torch_index(cuda_version)?;

    if !dir.join("tools/build_linux.py").is_file() {
        p.log(format!(
            "Downloading glimmer-exl3-cpp at {}…",
            &ENGINE_COMMIT[..10]
        ));
        let archive =
            crate::store::root().join(format!("glimmer-{}.tar.gz", &ENGINE_COMMIT[..12]));
        let st = Command::new("curl")
            .args(["-fL", "-sS", "-o"])
            .arg(&archive)
            .arg(format!("{ENGINE_URL}/archive/{ENGINE_COMMIT}.tar.gz"))
            .status()
            .map_err(|e| format!("Failed to download glimmer-exl3-cpp: {e}"))?;
        if cancel.load(Ordering::Relaxed) {
            let _ = std::fs::remove_file(&archive);
            return Err("Cancelled. What's here is kept: try again to carry on.".into());
        }
        if !st.success() {
            return Err("Failed to download the glimmer-exl3-cpp archive".into());
        }
        p.log("Extracting glimmer-exl3-cpp…".into());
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
            return Err("Failed to extract the glimmer-exl3-cpp archive".into());
        }
    }

    p.log("Creating the Python 3.12 environment…".into());
    // A venv from an interrupted or older run would mix torch versions; start clean.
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
        return Err("uv venv failed inside the engine folder".into());
    }

    let py = venv.join("bin/python");
    p.log("Installing PyTorch (about 4 GB of wheels)…".into());
    let torch = format!("torch=={TORCH_VERSION}");
    let mut cmd = Command::new(uv_bin);
    cmd.args(["pip", "install", "--python"])
        .arg(&py)
        .arg(&torch)
        .args(["--index-url"])
        .arg(format!("https://download.pytorch.org/whl/{torch_list}"))
        .current_dir(&dir);
    run_streamed(&mut cmd, cancel, p, "PyTorch", Watch::Cache)?;

    p.log("Installing the engine's other Python packages…".into());
    let mut cmd = Command::new(uv_bin);
    cmd.args(["pip", "install", "--python"])
        .arg(&py)
        .args(["-r", "requirements-linux.txt"])
        .current_dir(&dir);
    run_streamed(&mut cmd, cancel, p, "the engine's packages", Watch::Cache)?;

    p.log("Preparing the engine's sources…".into());
    let mut cmd = Command::new(&py);
    cmd.args(["-B", "tools/prepare.py", "--backend", "src"])
        .current_dir(&dir);
    run_streamed(
        &mut cmd,
        cancel,
        p,
        "the engine's sources",
        Watch::Folder(dir.join(".work")),
    )?;

    p.log("Building the engine for this card (a few minutes)…".into());
    let mut cmd = Command::new(&py);
    cmd.args(["-B", "tools/build_linux.py"]).current_dir(&dir);
    run_streamed(
        &mut cmd,
        cancel,
        p,
        "the engine",
        Watch::Objects(vec![dir.join(".work/src/obj"), dir.join("native/obj")]),
    )?;

    let out = Command::new(dir.join(ENGINE_PROGRAM))
        .arg("--version")
        .env("CUDA_HOME", &cuda_dir)
        .output()
        .map_err(|e| format!("The engine was built, but it could not be run: {e}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let version = text.lines().next().unwrap_or_default().trim().to_string();
    if !out.status.success() || version.is_empty() {
        return Err(format!(
            "The engine was built, but `--version` failed:\n{}",
            text.trim()
        ));
    }
    write_engine_marker(&dir, &version)?;
    p.log(format!("glimmer-exl3-cpp {version} built ({torch_list})."));
    Ok(())
}

fn write_engine_marker(dir: &Path, version: &str) -> Result<(), String> {
    std::fs::write(
        dir.join("engine.txt"),
        format!("{version}\n{ENGINE_COMMIT}\n"),
    )
    .map_err(|e| format!("Couldn't write the engine marker: {e}"))
}

/// Runs a command whose stderr is a log, forwarding each line to the progress sink and a
/// heartbeat every 15 s (uv draws no progress bar when its output is piped).
/// What a step's progress beats report, so no stage looks frozen: the uv cache's bytes, a
/// folder that grows (sources being prepared), or the compiler's object files.
enum Watch {
    /// uv's download cache: bytes that arrived.
    Cache,
    /// A folder that grows as the step works.
    Folder(PathBuf),
    /// The compiler's object files, in these folders.
    Objects(Vec<PathBuf>),
}

/// "45s", "3m12s", "1h02m": how long a step has been going.
fn fmt_elapsed(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{}h{:02}m", s / 3600, s % 3600 / 60)
    }
}

/// How many `.o` files are under these folders, at any depth.
fn object_count(dirs: &[PathBuf]) -> usize {
    fn walk(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .map(|rd| {
                rd.flatten()
                    .map(|e| {
                        let p = e.path();
                        if p.is_dir() {
                            walk(&p)
                        } else {
                            usize::from(p.extension().is_some_and(|x| x == "o"))
                        }
                    })
                    .sum()
            })
            .unwrap_or(0)
    }
    dirs.iter().map(|d| walk(d)).sum()
}

fn run_streamed(
    cmd: &mut Command,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
    what: &str,
    watch: Watch,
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
    let started = Instant::now();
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
            let took = fmt_elapsed(started.elapsed());
            let msg = match &watch {
                Watch::Cache => {
                    let got = crate::models::size_of(&cache).saturating_sub(cache_start);
                    format!(
                        "still installing {what}… ({} downloaded, {took} elapsed)",
                        crate::models::human_bytes(got)
                    )
                }
                Watch::Folder(dir) => format!(
                    "still preparing {what}… ({} written, {took} elapsed)",
                    crate::models::human_bytes(crate::models::size_of(dir))
                ),
                Watch::Objects(dirs) => format!(
                    "still building {what}… ({} kernel objects done, {took} elapsed)",
                    object_count(dirs)
                ),
            };
            p.log(msg);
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
    preset: Preset,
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
        "The pack is Apache 2.0 with Meta's usage policy; the glimmer-exl3-cpp engine is AGPL-3."
            .into(),
    );
    set_done(&dir, None)?;

    p.step("1/4 · Preparing the glimmer-exl3-cpp engine…".into());
    let uv = setup::ensure_uv(p)?;
    ensure_engine(cancel, &uv, p)?;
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

    p.step("4/4 · Writing the launcher…".into());
    write_script(&dir, preset.ctx())?;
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
    Ok(profile(preset))
}

/// Prepares only the glimmer-exl3-cpp engine and the launcher, without the 16 GB of packs.
pub fn install_engine_only(cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    plan()?;
    let dir = folder();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    set_done(&dir, None)?;
    let uv = setup::ensure_uv(p)?;
    ensure_engine(cancel, &uv, p)?;
    let ctx = crate::models::default_ctx(crate::models::ModelKind::Muse);
    write_script(&dir, ctx)?;
    p.progress(1.0, "glimmer-exl3-cpp is ready.".into());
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
        assert_eq!(draft_bytes(), 1_707_549_650);
        assert_eq!(
            model_url("config.json"),
            "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw/resolve/b61140db64d924cf2bda9053f73ca1fcca32fa78/config.json"
        );
        assert_eq!(
            draft_url("model.safetensors"),
            "https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed/resolve/8412b274ab5db8d7e8ef2603a87ad240fed26adb/model.safetensors"
        );
        for f in MODEL_FILES.iter().chain(DRAFT_FILES) {
            if let Some(sha) = f.sha256 {
                assert_eq!(sha.len(), 64);
                assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    #[test]
    fn the_launcher_asks_for_the_tier_and_the_drafter() {
        let c = script_text(262_144);
        assert!(c.contains("CTX=\"${CTX:-262144}\""));
        assert!(c.contains("KV=\"${KV:-Q4}\""));
        assert!(c.contains("CACHE_RAM=\"${CACHE_RAM:-8192}\""));
        assert!(c.contains("DRAFT_MAX=\"${DRAFT_MAX:-7}\""));
        assert!(c.contains("--cache-ram"));
        assert!(c.contains("--vision ram"));
        assert!(c.contains("--engine native"));
        assert!(c.contains("--http cpp"));
        assert!(c.contains("Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw"));
        assert!(c.contains("Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"));
        assert!(!c.contains("disk_cache"));
        // Out-of-range requests are clamped to the top tier.
        assert!(script_text(1 << 30).contains("CTX=\"${CTX:-262144}\""));
    }

    #[test]
    fn launcher_runs_the_native_engine() {
        let script = include_str!("assets/start-glimmer.sh");
        assert!(script.contains("./glimmer-exl3-cpp"));
        assert!(script.contains("--engine native"));
        assert!(script.contains("--http cpp"));
        assert!(!script.contains("main.py"));
        assert!(!script.contains(".venv/bin/python"));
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
    fn reads_the_cuda_toolkit_version() {
        let text = "nvcc: NVIDIA (R) Cuda compiler driver\n\
                    Cuda compilation tools, release 13.5, V13.5.79\n\
                    Build cuda_13.5.r13.5/compiler.39514324_0";
        assert_eq!(parse_nvcc(text), Some((13, 5)));
        assert_eq!(
            parse_nvcc("Cuda compilation tools, release 12.8, V12.8.93"),
            Some((12, 8))
        );
        assert_eq!(parse_nvcc("garbage"), None);
        assert_eq!(torch_index((13, 5)), Ok("cu130"));
        assert_eq!(torch_index((12, 8)), Ok("cu128"));
        assert!(torch_index((12, 1)).is_err());
    }

    #[test]
    fn reads_the_engines_api_key() {
        let dir = std::env::temp_dir().join(format!("qbot-key-{}", std::process::id()));
        let kdir = dir.join(".work/tabby");
        std::fs::create_dir_all(&kdir).unwrap();
        assert_eq!(key_in(&dir), None);
        std::fs::write(
            kdir.join("api_tokens.yml"),
            r#"{"api_key": "abc_123", "admin_key": "x"}"#,
        )
        .unwrap();
        assert_eq!(key_in(&dir).as_deref(), Some("abc_123"));
        std::fs::write(kdir.join("api_tokens.yml"), r#"{"api_key": "  "}"#).unwrap();
        assert_eq!(key_in(&dir), None);
        std::fs::write(kdir.join("api_tokens.yml"), "not json").unwrap();
        assert_eq!(key_in(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn presets_set_the_launch_variables() {
        assert_eq!(
            Preset::Fast.env(),
            [("CTX", "262144"), ("KV", "Q4"), ("DRAFT_MAX", "7")]
        );
        assert_eq!(
            Preset::Low.env(),
            [("CTX", "262144"), ("KV", "Q4"), ("DRAFT_MAX", "0")]
        );
        assert_eq!(
            Preset::Safe.env(),
            [("CTX", "32768"), ("KV", "Q6"), ("DRAFT_MAX", "7")]
        );
        assert_eq!(Preset::Auto.ctx(), 262_144);
        assert_eq!(Preset::Safe.ctx(), 32_768);
        assert_eq!(Preset::parse("low"), Preset::Low);
        assert_eq!(Preset::parse("nonsense"), Preset::Auto);
        assert_eq!(profile(Preset::Safe).preset, "safe");
        assert_eq!(profile(Preset::Safe).default_ctx, 32_768);
        assert_eq!(profile(Preset::Fast).preset, "fast");
    }

    #[test]
    fn preset_summaries_mention_dflash_and_context() {
        assert_eq!(Preset::Fast.summary(), "256K · Q4 · DFlash on · ~14.3 GB");
        assert_eq!(Preset::Low.summary(), "256K · Q4 · DFlash off · ~12.4 GB");
        assert_eq!(Preset::Safe.summary(), "32K · Q6 · DFlash on · ~13.3 GB");
        assert!(Preset::Auto.summary().contains("DFlash on/off"));
    }

    #[test]
    fn automatic_picks_by_free_memory() {
        assert_eq!(choose(Preset::Auto, Some(15_000)), Ok(Preset::Fast));
        assert_eq!(choose(Preset::Auto, Some(13_000)), Ok(Preset::Low));
        assert!(choose(Preset::Auto, Some(12_000)).is_err());
        assert_eq!(choose(Preset::Auto, None), Ok(Preset::Fast));
        assert_eq!(choose(Preset::Safe, Some(100)), Ok(Preset::Safe));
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
        run_streamed(&mut cmd, &cancel, &mut p, "the test", Watch::Cache).unwrap();
        assert!(p.0.iter().any(|l| l == "hello"), "logs: {:?}", p.0);
        assert!(p.0.iter().any(|l| l == "red"), "logs: {:?}", p.0);
    }

    #[test]
    fn beats_say_progress_not_zero_bytes() {
        assert_eq!(fmt_elapsed(Duration::from_secs(45)), "45s");
        assert_eq!(fmt_elapsed(Duration::from_secs(192)), "3m12s");
        assert_eq!(fmt_elapsed(Duration::from_secs(3720)), "1h02m");
        let dir = std::env::temp_dir().join(format!("qbot-objects-{}", std::process::id()));
        let sub = dir.join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(dir.join("a.o"), b"x").unwrap();
        std::fs::write(sub.join("b.o"), b"x").unwrap();
        std::fs::write(sub.join("c.cu"), b"x").unwrap();
        assert_eq!(object_count(&[dir.clone()]), 2);
        let _ = std::fs::remove_dir_all(&dir);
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
