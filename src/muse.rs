//! Muse Glimmer 1.5 30B (Meta) as a Basalt NVFP4 pack, into
//! `~/local-llm/glimmer-basalt`.
//!
//! The pack is one 19.3 GB file from Hugging Face at a fixed revision, held to its SHA-256 and
//! resumed from the byte a cut-off download reached. Basalt does the serving; it is the same
//! engine Qwen4 uses (`~/local-llm/basalt`), so nothing is built for the card here: qbot makes
//! sure Basalt and its CUDA 13 cuBLAS are there, downloads the pack, and writes the launcher.
//! What was done is noted in `~/local-llm/glimmer-basalt/.qbot-setup.json`, so a run that stopped
//! carries on from there.
use crate::setup::{self, Progress};
use crate::store::{Engine, ModelProfile};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const FOLDER: &str = "glimmer-basalt";
/// The engine this model used before it moved to Basalt (kept so uninstall can reclaim it).
pub const LEGACY_FOLDER: &str = "glimmer-exl3-cpp";
pub const PORT: u16 = 8099;
pub const NAME: &str = "Muse Glimmer 1.5 30B";
pub const ID: &str = "glimmer";
pub const FILE: &str = "Muse-Glimmer-1.5-30B-Uncensored-NVFP4.basalt";
pub const MODEL: &str = "models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.basalt";
pub const MARK: &str = ".qbot-setup.json";

pub const MODEL_ID: &str = "mehultex/Muse-Glimmer-1.5-30B-Uncensored-Basalt";
pub const MODEL_REVISION: &str = "01e5f34cd5c4e762292a3bda809156a855ff8e39";
pub const MODEL_SHA256: &str = "af01bf2e46876b82bb15748ad3ed567d9dc2ecad39d65f3cc79190ed3f001917";
pub const MODEL_BYTES: u64 = 19_307_681_452;

/// Less memory on the card than this and the pack does not fit.
pub const CARD_MIB: u64 = 15_000;
/// What an install wants free before it starts (pack, Basalt, cuBLAS, Python, a margin).
pub const DISK_BYTES: u64 = 21_500_000_000;

pub fn folder() -> PathBuf {
    crate::store::root().join(FOLDER)
}

/// Where the pre-Basalt install lived (an exl3 engine somebody's disk may still carry).
pub fn legacy_folder() -> PathBuf {
    crate::store::root().join(LEGACY_FOLDER)
}

pub fn model_url() -> String {
    format!("https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{FILE}")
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

/// The parts the install lacks, in words; empty when Basalt, its cuBLAS, the launcher and the
/// pack are all there.
pub fn missing(dir: &Path) -> Vec<&'static str> {
    let mut out = Vec::new();
    if !crate::server::has_basalt() {
        out.push("the Basalt engine");
    }
    if !setup::has_cublas13() {
        out.push("the CUDA 13 cuBLAS library");
    }
    if !dir.join("start-glimmer.sh").is_file() {
        out.push("start-glimmer.sh");
    }
    if !complete(dir) {
        out.push("the model");
    }
    out
}

/// The pack is present at its exact size and its checksum was checked on this revision (an
/// empty or half-written file does not count).
fn complete(dir: &Path) -> bool {
    let path = dir.join(MODEL);
    path.metadata()
        .is_ok_and(|m| m.is_file() && m.len() == MODEL_BYTES)
        && is_done(dir, &model_step())
}

pub fn is_installed() -> bool {
    missing(&folder()).is_empty()
}

pub fn missing_words(lacks: &[&str]) -> String {
    let fix = "run `qbot setup --model muse`";
    match lacks {
        [] => String::new(),
        [one] => format!("{one} is missing in ~/local-llm ({fix})"),
        [a, b] => format!("{a} and {b} are missing in ~/local-llm ({fix})"),
        _ => format!("{} are missing in ~/local-llm ({fix})", lacks.join(", ")),
    }
}

/// Whether qbot made a folder (uninstall refuses to delete somebody else's).
pub fn owns(path: &Path) -> bool {
    path.join(MARK).is_file()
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

pub fn has_curl() -> bool {
    Command::new("curl")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Everything the pack needs, checked in seconds and before anything is fetched.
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
            "Muse Glimmer's Basalt pack runs on RTX 50-series (Blackwell) cards. This one ({name}) is sm_{}.",
            cap.replace('.', "")
        ));
    }
    if !has_curl() {
        return Err("curl is missing. It downloads the pack.".into());
    }
    Ok(())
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
            name: "Basalt engine",
            ok: crate::server::has_basalt(),
            detail: "~/local-llm/basalt/bin/basalt".into(),
        },
        Check {
            name: "CUDA 13 cuBLAS",
            ok: setup::has_cublas13(),
            detail: "~/local-llm/basalt/lib (fetched at install, no sudo)".into(),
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
    p.log("Engine: Basalt (shared with Qwen4 in ~/local-llm/basalt)".into());
    p.log(format!(
        "Pack: {} at {} ({} bytes, sha256 {}…)",
        MODEL_ID,
        &MODEL_REVISION[..10],
        MODEL_BYTES,
        &MODEL_SHA256[..12]
    ));
    p.log(format!("URL: {}", model_url()));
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
    let v = serde_json::json!({
        "done": done,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "sha256": MODEL_SHA256,
    });
    let tmp = dir.join(format!("{MARK}.tmp"));
    std::fs::write(&tmp, serde_json::to_string_pretty(&v).unwrap_or_default())
        .map_err(|e| format!("Couldn't write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, dir.join(MARK))
        .map_err(|e| format!("Couldn't write {}: {e}", dir.join(MARK).display()))
}

fn model_step() -> String {
    format!("model {MODEL_REVISION}")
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

/// The pack, one resumable file held to its SHA-256.
fn download_pack(dir: &Path, cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    let dest = dir.join(MODEL);
    let step = model_step();
    if is_done(dir, &step) && len(&dest) == MODEL_BYTES {
        p.log("The pack is already downloaded.".into());
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Couldn't make {}: {e}", parent.display()))?;
    }
    // A full file whose checksum step was cut off only needs the check again.
    if len(&dest) == MODEL_BYTES {
        p.log("Checking the pack's checksum…".into());
        verify_sha(&dest, MODEL_SHA256)?;
        set_done(dir, Some(&step))?;
        return Ok(());
    }
    let tmp = {
        let mut os = dest.as_os_str().to_owned();
        os.push(".part");
        PathBuf::from(os)
    };
    if len(&tmp) > MODEL_BYTES {
        let _ = std::fs::remove_file(&tmp);
    }
    if len(&tmp) < MODEL_BYTES {
        p.log(format!("Downloading {FILE} (~19.3 GB, resumable)…"));
        let t0 = Instant::now();
        let start = len(&tmp);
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
            .arg(model_url())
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
                        "The download of {FILE} stopped ({st}). Try again to carry on."
                    ));
                }
                Ok(None) => {
                    let cur = len(&tmp);
                    let mbps = cur.saturating_sub(start) as f64
                        / (1u64 << 20) as f64
                        / t0.elapsed().as_secs_f64().max(0.5);
                    p.progress(
                        0.10 + cur as f32 / MODEL_BYTES as f32 * 0.85,
                        format!(
                            "{} / {}  ({mbps:.1} MB/s)",
                            crate::models::human_bytes(cur),
                            crate::models::human_bytes(MODEL_BYTES)
                        ),
                    );
                    std::thread::sleep(Duration::from_millis(400));
                }
                Err(e) => return Err(format!("curl error: {e}")),
            }
        }
    }
    if len(&tmp) != MODEL_BYTES {
        return Err(format!(
            "The download of {FILE} stopped early ({} of {} bytes). Try again to carry on.",
            len(&tmp),
            MODEL_BYTES
        ));
    }
    p.progress(0.95, "Checking the pack's checksum…".into());
    if let Err(e) = verify_sha(&tmp, MODEL_SHA256) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled. What's here is kept: try again to carry on.".into());
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("Couldn't put {FILE} in place: {e}"))?;
    set_done(dir, Some(&step))?;
    Ok(())
}

fn write_script(dir: &Path) -> Result<(), String> {
    let text = include_str!("assets/start-glimmer.sh");
    let path = dir.join("start-glimmer.sh");
    std::fs::write(&path, text).map_err(|e| format!("Couldn't write {}: {e}", path.display()))?;
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
    Ok(())
}

/// Makes sure the shared Basalt engine and its cuBLAS are in place.
fn ensure_engine(cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    let uv = setup::ensure_uv(p)?;
    if crate::server::has_basalt() {
        p.log("Basalt engine already installed.".into());
    } else {
        setup::install_basalt(cancel, &uv, p)?;
    }
    if setup::has_cublas13() {
        p.log("CUDA 13 cuBLAS libraries ready.".into());
    } else {
        setup::install_cublas13(cancel, p)?;
    }
    Ok(())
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
        "Muse Glimmer 1.5 30B · Basalt NVFP4 pack · {}",
        crate::models::human_bytes(MODEL_BYTES)
    ));
    p.log("The pack is Apache 2.0 with Meta's usage policy; Basalt is under the AGPL-3.".into());

    if !dir.exists() {
        std::fs::create_dir(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    }
    set_done(&dir, None)?;
    p.step("1/3 · Preparing the Basalt engine and CUDA 13 cuBLAS…".into());
    ensure_engine(cancel, p)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled. What's here is kept: try again to carry on.".into());
    }

    p.step("2/3 · Downloading the Muse Glimmer pack…".into());
    download_pack(&dir, cancel, p)?;

    p.step("3/3 · Writing the launcher…".into());
    write_script(&dir)?;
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

/// Prepares only the shared Basalt engine and its launcher, without the 19 GB pack.
pub fn install_engine_only(cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    plan()?;
    let dir = folder();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't make {}: {e}", dir.display()))?;
    set_done(&dir, None)?;
    ensure_engine(cancel, p)?;
    write_script(&dir)?;
    p.progress(1.0, "The Basalt engine is ready.".into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pack_is_pinned() {
        assert!(MODEL.ends_with(FILE));
        assert_eq!(MODEL_SHA256.len(), 64);
        assert!(MODEL_SHA256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(MODEL_BYTES, 19_307_681_452);
        assert_eq!(
            model_url(),
            "https://huggingface.co/mehultex/Muse-Glimmer-1.5-30B-Uncensored-Basalt/resolve/01e5f34cd5c4e762292a3bda809156a855ff8e39/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.basalt"
        );
    }

    #[test]
    fn a_missing_or_short_pack_is_missing() {
        let dir = std::env::temp_dir().join(format!("qbot-muse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("models")).unwrap();
        assert!(!complete(&dir));
        std::fs::write(dir.join(MODEL), b"not the pack").unwrap();
        assert!(!complete(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn launcher_serves_the_pack_on_basalt() {
        let script = include_str!("assets/start-glimmer.sh");
        assert!(script.contains(FILE));
        assert!(script.contains("bin/basalt serve"));
        assert!(script.contains("--alias glimmer"));
        assert!(script.contains("--vision dynamic"));
        assert!(!script.contains("glimmer-exl3-cpp"));
        assert!(!script.contains("CUDA_HOME"));
        assert!(!script.contains("--draft"));
    }

    #[test]
    fn missing_points_at_the_setup_command() {
        assert_eq!(
            missing_words(&["the model"]),
            "the model is missing in ~/local-llm (run `qbot setup --model muse`)"
        );
    }
}
