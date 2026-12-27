//! Headless installer for NVIDIA RTX 50-series (Blackwell): installs uv, Basalt (latest
//! Linux x64) and CUDA 13 cuBLAS for Qwen4, the native glimmer-exl3-cpp engine for Muse Glimmer, the chosen
//! model packs, and wires OpenCode to the local endpoints.
use crate::server;
use crate::store::{ModelProfile, root};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MODEL_NAME: &str = "Qwen4-35B-A3B-Unbound-NVFP4.basalt";
const MODEL_URL: &str = "https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/resolve/main/Qwen4-35B-A3B-Unbound-NVFP4.basalt";
const MODEL_BYTES: u64 = 34_384_265_959;

/// Progress sink for the installer; implemented by the CLI (prints) and the TUI (channel).
pub trait Progress {
    fn log(&mut self, msg: String);
    fn step(&mut self, msg: String);
    fn progress(&mut self, frac: f32, detail: String);
}

pub fn has_basalt_model() -> bool {
    let p = root().join("models").join(MODEL_NAME);
    p.metadata().is_ok_and(|m| m.len() >= MODEL_BYTES) || !server::discover_basalts().is_empty()
}

pub fn has_opencode() -> bool {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    home.join(".local/bin/opencode").is_file()
        || home.join(".opencode/bin/opencode").is_file()
        || Command::new("which")
            .arg("opencode")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
}

fn find_uv() -> Option<PathBuf> {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    for cand in [
        home.join(".local/bin/uv"),
        home.join(".cargo/bin/uv"),
        PathBuf::from("/usr/bin/uv"),
    ] {
        if cand.is_file() {
            return Some(cand);
        }
    }
    let out = Command::new("which").arg("uv").output().ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return Some(PathBuf::from(s));
        }
    }
    None
}

pub fn has_cublas13() -> bool {
    let lib = root().join("basalt/lib");
    if lib.join("libcublas.so.13").is_file() && lib.join("libcublasLt.so.13").is_file() {
        return true;
    }
    Command::new("ldconfig")
        .arg("-p")
        .output()
        .ok()
        .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("libcublasLt.so.13"))
}

pub fn is_blackwell(cap: &str, name: &str) -> bool {
    if let Ok(v) = cap.parse::<f32>()
        && v >= 12.0
    {
        return true;
    }
    let low = name.to_lowercase();
    low.contains("rtx 50")
        || low.contains("blackwell")
        || low.contains("gb10")
        || low.contains("b200")
}

pub fn total_ram_gb() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|n| n.parse::<u64>().ok())
        })
        .map(|kb| kb / (1024 * 1024))
        .unwrap_or(16)
}

/// Copy the binary into ~/local-llm/bin and symlink it into ~/.local/bin.
fn self_install() {
    let dest = root();
    let bin_dir = dest.join("bin");
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let local_bin = home.join(".local/bin");
    let _ = std::fs::create_dir_all(&bin_dir);
    let _ = std::fs::create_dir_all(&local_bin);
    let target_bin = bin_dir.join("qbot");
    if let Ok(exe) = std::env::current_exe()
        && exe != target_bin
        && std::fs::copy(&exe, &target_bin).is_ok()
    {
        let _ = std::fs::set_permissions(&target_bin, std::fs::Permissions::from_mode(0o755));
    }
    let link = local_bin.join("qbot");
    let _ = std::fs::remove_file(&link);
    let _ = std::os::unix::fs::symlink(&target_bin, &link);
}

/// What `qbot setup` was asked to install.
#[derive(Clone, Debug)]
pub struct SetupOptions {
    pub models: Vec<crate::models::ModelKind>,
    pub ctx_size: u64,
    pub ram_gb: u64,
    pub install_opencode: bool,
    /// Muse Glimmer's starting preset.
    pub preset: crate::muse::Preset,
    /// Only say what would happen.
    pub dry_run: bool,
}

/// Installs the chosen models (both served by Basalt) and then wires OpenCode to them. What was
/// already installed is left alone.
pub fn run_setup(
    cancel: &Arc<AtomicBool>,
    opts: &SetupOptions,
    p: &mut dyn Progress,
) -> Result<Vec<ModelProfile>, String> {
    use crate::models::ModelKind;
    if opts.models.is_empty() {
        return Err("no model was chosen (use --model qwen4, muse or all)".into());
    }
    if opts.dry_run {
        if opts.models.contains(&ModelKind::Qwen4) {
            p.log(format!(
                "Would install Qwen4 35B Unbound on Basalt (~{}, resumable).",
                crate::models::human_bytes(ModelKind::Qwen4.approx_bytes())
            ));
            p.log(format!("Basalt engine, CUDA 13 cuBLAS, then {MODEL_NAME}."));
        }
        if opts.models.contains(&ModelKind::Muse) {
            crate::muse::dry_run(p)?;
        }
        p.log("Dry run finished; nothing was written.".into());
        return Ok(Vec::new());
    }

    // A card that can't run the pack should stop us before anything is written.
    if opts.models.contains(&ModelKind::Muse) {
        crate::muse::plan()?;
    }
    self_install();
    let _lock = Lock::acquire()?;
    ensure_uv(p)?;
    let mut profiles = Vec::new();

    if opts.models.contains(&ModelKind::Qwen4) {
        let mut prof = run_qwen4(cancel, opts.ctx_size, opts.ram_gb, p)?;
        prof.default_ctx = crate::models::clamp_ctx(ModelKind::Qwen4, opts.ctx_size);
        profiles.push(prof);
        persist_profiles(&profiles, &opts.models);
    }
    if opts.models.contains(&ModelKind::Muse) {
        profiles.push(crate::muse::install(opts.preset, cancel, p)?);
        persist_profiles(&profiles, &opts.models);
    }

    if opts.install_opencode {
        if !has_opencode() {
            p.step("Installing the OpenCode coding agent…".into());
            p.log("Installing OpenCode…".into());
            let st = Command::new("bash")
                .args(["-c", "curl -fsSL https://opencode.ai/v2/install | bash"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .status();
            match st {
                Ok(s) if s.success() => {
                    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
                    let oc = home.join(".opencode/bin/opencode");
                    if oc.is_file() {
                        let link = home.join(".local/bin/opencode");
                        let _ = std::fs::remove_file(&link);
                        let _ = std::os::unix::fs::symlink(&oc, &link);
                    }
                    p.log("OpenCode installed.".into());
                }
                _ => p.log(
                    "Warning: OpenCode install failed — run `curl -fsSL https://opencode.ai/v2/install | bash` later.".into(),
                ),
            }
        } else {
            p.log("OpenCode already installed.".into());
        }
        if opts.models.contains(&ModelKind::Qwen4) {
            merge_opencode_config(
                &format!("http://127.0.0.1:{}/v1", server::PORT),
                "local",
                "qwen4-unbound",
                "Qwen4 35B-A3B Unbound (NVFP4)",
                crate::models::clamp_ctx(ModelKind::Qwen4, opts.ctx_size),
            );
            p.log("Added the Basalt provider to ~/.config/opencode/opencode.json (existing settings preserved).".into());
        }
        if opts.models.contains(&ModelKind::Muse) {
            let key = crate::muse::api_key().unwrap_or_else(|| "local".into());
            merge_opencode(
                ("glimmer", "Glimmer (Local)"),
                &format!("http://127.0.0.1:{}/v1", crate::muse::PORT),
                &key,
                "glimmer",
                "Muse Glimmer 1.5 30B Uncensored (EXL3)",
                crate::models::clamp_ctx(ModelKind::Muse, opts.ctx_size.max(32768)),
            );
            p.log("Added the Glimmer provider to ~/.config/opencode/opencode.json (existing settings preserved).".into());
        }
    }

    p.progress(1.0, "Setup complete! Ready to chat.".into());
    Ok(profiles)
}

/// One install or uninstall at a time (two would fight over the same folders).
pub struct Lock(PathBuf);

impl Lock {
    pub fn acquire() -> Result<Self, String> {
        let root = crate::store::root();
        std::fs::create_dir_all(&root)
            .map_err(|e| format!("Couldn't make {}: {e}", root.display()))?;
        let path = root.join(".qbot.lock");
        for _ in 0..2 {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut f) => {
                    use std::io::Write;
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(Lock(path));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::read_to_string(&path)
                        .ok()
                        .and_then(|s| s.trim().parse::<u32>().ok())
                        .is_none_or(|pid| !Path::new(&format!("/proc/{pid}")).exists());
                    if stale {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    return Err(format!(
                        "another qbot install or uninstall is running (lock: {}). Stop it, or delete that file if it's stale.",
                        path.display()
                    ));
                }
                Err(e) => return Err(format!("Couldn't take {}: {e}", path.display())),
            }
        }
        Err("couldn't take the qbot install lock".into())
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Writes the profiles an install just finished, dropping a default Qwen4 profile that has no
/// model behind it (Muse-only installs) and making the newest model active.
fn persist_profiles(profiles: &[ModelProfile], kinds: &[crate::models::ModelKind]) {
    use crate::models::ModelKind;
    let mut settings = crate::store::Settings::load();
    for kind in [ModelKind::Qwen4, ModelKind::Muse] {
        if kind.installed() {
            continue;
        }
        settings.profiles.retain(|p| !kind.owns_profile(p));
    }
    for prof in profiles {
        // Replace the entry an older pack left behind (its name and pack path differ), so an
        // upgrade leaves exactly one profile per model.
        let kind = crate::models::kind_of(prof);
        settings.profiles.retain(|p| !kind.owns_profile(p));
        settings.profiles.push(prof.clone());
    }
    for kind in kinds {
        if let Some(i) = settings.profiles.iter().position(|p| kind.owns_profile(p)) {
            settings.active_profile = i;
            break;
        }
    }
    if settings.active_profile >= settings.profiles.len() {
        settings.active_profile = 0;
    }
    settings.save();
}

/// uv, for the Python environments Basalt and the Glimmer engine run in.
pub fn ensure_uv(p: &mut dyn Progress) -> Result<PathBuf, String> {
    if let Some(u) = find_uv() {
        p.log(format!("Found uv: {}", u.display()));
        return Ok(u);
    }
    p.step("Installing uv Python manager…".into());
    p.progress(0.01, "Downloading uv installer…".into());
    p.log("Installing uv to ~/.local/bin…".into());
    let st = Command::new("bash")
        .args(["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .map_err(|e| format!("Failed to install uv: {e}"))?;
    if !st.success() {
        return Err("Failed to install uv (needed for the model engines).".into());
    }
    find_uv().ok_or_else(|| "uv installed but binary was not found in ~/.local/bin/uv".into())
}

fn run_qwen4(
    cancel: &Arc<AtomicBool>,
    ctx_size: u64,
    ram_gb: u64,
    p: &mut dyn Progress,
) -> Result<ModelProfile, String> {
    let check_cancel = || -> Result<(), String> {
        if cancel.load(Ordering::Relaxed) {
            Err("Setup cancelled (downloads are saved and can be resumed anytime).".into())
        } else {
            Ok(())
        }
    };

    // 1. uv (already ensured by the caller)
    let uv_bin = ensure_uv(p)?;
    check_cancel()?;

    // 2. Install Basalt (latest Linux x64) + uv sync, or upgrade one that is too old
    p.step("2/5 · Installing or updating the Basalt engine…".into());
    p.progress(0.06, "Checking the Basalt release…".into());
    ensure_basalt(cancel, &uv_bin, p)?;
    check_cancel()?;

    // 3. Ensure CUDA 13 cuBLAS libraries exist in ~/local-llm/basalt/lib
    if !has_cublas13() {
        p.step("3/5 · Fetching CUDA 13 cuBLAS libraries…".into());
        p.progress(0.11, "Downloading nvidia-cublas (CUDA 13) wheel…".into());
        install_cublas13(cancel, p)?;
    } else {
        p.log("CUDA 13 cuBLAS libraries ready.".into());
    }
    check_cancel()?;

    // 4. Download Qwen4-35B-A3B-Unbound-NVFP4.basalt
    let models_dir = root().join("models");
    std::fs::create_dir_all(&models_dir)
        .map_err(|e| format!("Failed to create models dir: {e}"))?;
    let dest = models_dir.join(MODEL_NAME);
    if dest.metadata().is_ok_and(|m| m.len() >= MODEL_BYTES) {
        p.log(format!("Model already downloaded: {MODEL_NAME}"));
    } else {
        p.step("4/5 · Downloading Qwen4 35B-A3B Unbound (NVFP4)…".into());
        p.log(format!("Downloading {MODEL_NAME} (~32.0 GiB, resumable)…"));
        download_model(MODEL_URL, &dest, cancel, p)?;
    }
    check_cancel()?;

    // 5. Write optimized start-server.sh + basalt_config.json + install OpenCode
    p.step("5/5 · Configuring Basalt & OpenCode…".into());
    p.progress(0.94, "Writing Basalt launcher and config…".into());

    // `--ple-io ram` locks the whole 10.73 GiB IQ4_NL n-gram table in RAM. `direct` (Basalt's
    // own default) streams its rows from the NVMe drive and keeps host RAM around 12 GiB, so it
    // only pays off on machines with room to spare. On 32 GB systems `ram` pushed the total to
    // ~19 GiB and OOM-killed heavy sessions (browser + editor + compiler alongside the model).
    let ple_io = if ram_gb >= 64 { "ram" } else { "direct" };
    // Experts that do not fit on the GPU default to a page-locked RAM copy that grows to whatever
    // the machine has free: ~7 GiB at 128K/256K on a 16 GB card. Cap it on sub-64 GB machines so
    // the model's host footprint stays near 9 GiB and the desktop keeps ~17 GiB while it runs.
    let resident_budget_gib = if ram_gb >= 64 { None } else { Some(2) };
    write_basalt_configs(ctx_size, ple_io, resident_budget_gib)?;
    p.log(format!(
        "Configured Basalt (ctx={ctx_size}, kv=int8, ple-io={ple_io}, resident-expert cap={}, vision=dynamic).",
        resident_budget_gib.map(|g| format!("{g} GiB")).unwrap_or_else(|| "auto".into())
    ));

    let profile = ModelProfile {
        name: "Qwen4 35B Unbound".into(),
        is_remote: false,
        model: MODEL_NAME.into(),
        engine: crate::store::Engine::Basalt,
        mmproj: String::new(),
        use_script: true,
        port: server::PORT,
        base_url: String::new(),
        api_key: String::new(),
        default_ctx: ctx_size,
        preset: String::new(),
        extra_args: String::new(),
    };
    Ok(profile)
}

fn write_basalt_configs(
    ctx_size: u64,
    ple_io: &str,
    resident_budget_gib: Option<u64>,
) -> Result<(), String> {
    let dest = root();
    let basalt_dir = dest.join("basalt");
    let model_path = dest.join("models").join(MODEL_NAME);

    let mut model_cfg = serde_json::json!({
        "model": model_path.to_string_lossy(),
        "alias": "qwen4-unbound",
        "gpu": 0,
        "kv": "int8",
        "max-context": ctx_size,
        "ple-io": ple_io,
        "vision": "dynamic"
    });
    if let Some(gib) = resident_budget_gib {
        model_cfg["resident-budget-gib"] = gib.into();
    }
    let cfg = serde_json::json!({
        "version": 2,
        "models": [model_cfg],
        "server": { "port": server::PORT }
    });
    std::fs::write(
        basalt_dir.join("basalt_config.json"),
        serde_json::to_string_pretty(&cfg).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write basalt_config.json: {e}"))?;

    let budget_var = match resident_budget_gib {
        Some(gib) => format!("RESIDENT_BUDGET_GIB=\"${{RESIDENT_BUDGET_GIB:-{gib}}}\"\n"),
        None => String::new(),
    };
    let budget_arg = if resident_budget_gib.is_some() {
        " --resident-budget-gib \"$RESIDENT_BUDGET_GIB\""
    } else {
        ""
    };
    let script = format!(
        "#!/usr/bin/env bash\nset -euo pipefail\nDIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nBASALT_DIR=\"$DIR/basalt\"\nexport LD_LIBRARY_PATH=\"$BASALT_DIR/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\"\nCTX=\"${{CTX:-{ctx_size}}}\"\nPORT=\"${{PORT:-{port}}}\"\nPLE_IO=\"${{PLE_IO:-{ple_io}}}\"\n{budget_var}cd \"$BASALT_DIR\"\nexec ./bin/basalt serve \"$DIR/models/{MODEL_NAME}\" --alias qwen4-unbound --gpu 0 --kv int8 --max-context \"$CTX\" --ple-io \"$PLE_IO\"{budget_arg} --vision dynamic --port \"$PORT\" \"$@\"\n",
        port = server::PORT
    );
    let script_path = dest.join("start-server.sh");
    std::fs::write(&script_path, script)
        .map_err(|e| format!("Failed to write start-server.sh: {e}"))?;
    let _ = std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755));
    Ok(())
}

pub fn merge_opencode_config(
    base_url: &str,
    api_key: &str,
    model_id: &str,
    model_name: &str,
    ctx_size: u64,
) {
    merge_opencode(
        ("basalt", "Basalt (Local)"),
        base_url,
        api_key,
        model_id,
        model_name,
        ctx_size,
    );
}

/// The key OpenCode should send for `profile`: its own, else the Glimmer engine's generated
/// key, else the `local` placeholder (Basalt and llama.cpp need none).
pub fn opencode_key(profile: &ModelProfile) -> String {
    let own = profile.api_key.trim();
    if !own.is_empty() {
        return own.to_string();
    }
    if profile.is_glimmer() {
        return crate::muse::api_key().unwrap_or_else(|| "local".into());
    }
    "local".into()
}

/// Adds the active profile to OpenCode under its own provider (Glimmer has its own port and
/// needs the key its engine generated; Basalt keeps the `local` placeholder).
pub fn merge_opencode_for(profile: &ModelProfile, ctx_size: u64) {
    let base_url = if profile.is_remote {
        profile.base_url.trim_end_matches('/').to_string()
    } else {
        format!("http://127.0.0.1:{}/v1", profile.port)
    };
    if profile.is_glimmer() {
        merge_opencode(
            ("glimmer", "Glimmer (Local)"),
            &base_url,
            &opencode_key(profile),
            "glimmer",
            "Muse Glimmer 1.5 30B Uncensored (EXL3)",
            crate::models::clamp_ctx(crate::models::ModelKind::Muse, ctx_size.max(32768)),
        );
    } else {
        let api_key = if profile.api_key.trim().is_empty() {
            "local"
        } else {
            profile.api_key.trim()
        };
        merge_opencode_config(
            &base_url,
            api_key,
            profile.api_model_id(),
            &profile.name,
            ctx_size.max(4096),
        );
    }
}

/// Adds (or refreshes) one local model in OpenCode's config, preserving everything else.
pub fn merge_opencode(
    (provider, provider_name): (&str, &str),
    base_url: &str,
    api_key: &str,
    model_id: &str,
    model_name: &str,
    ctx_size: u64,
) {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    merge_opencode_at(
        &home,
        (provider, provider_name),
        base_url,
        api_key,
        model_id,
        model_name,
        ctx_size,
    );
}

fn merge_opencode_at(
    home: &Path,
    (provider, provider_name): (&str, &str),
    base_url: &str,
    api_key: &str,
    model_id: &str,
    model_name: &str,
    ctx_size: u64,
) {
    let cfg_dir = home.join(".config/opencode");
    let _ = std::fs::create_dir_all(&cfg_dir);
    let cfg_path = cfg_dir.join("opencode.json");

    let mut root = std::fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| serde_json::json!({}));

    let obj = root.as_object_mut().unwrap();
    obj.entry("$schema")
        .or_insert_with(|| serde_json::json!("https://opencode.ai/config.json"));
    obj.entry("model")
        .or_insert_with(|| serde_json::json!(format!("{provider}/{model_id}")));

    // Drop the legacy V1 `provider.<key>` block; V2 reads `providers`.
    if let Some(legacy) = obj.get_mut("provider").and_then(|p| p.as_object_mut()) {
        legacy.remove(provider);
        if legacy.is_empty() {
            obj.remove("provider");
        }
    }

    let providers = obj
        .entry("providers")
        .or_insert_with(|| serde_json::json!({}));
    if !providers.is_object() {
        *providers = serde_json::json!({});
    }
    let entry = providers
        .as_object_mut()
        .unwrap()
        .entry(provider)
        .or_insert_with(|| serde_json::json!({ "models": {} }));
    if !entry.is_object() {
        *entry = serde_json::json!({ "models": {} });
    }
    let entry = entry.as_object_mut().unwrap();
    entry.insert("name".into(), serde_json::json!(provider_name));
    entry.insert(
        "package".into(),
        serde_json::json!("@opencode/ai/providers/openai-compatible"),
    );
    entry.insert(
        "settings".into(),
        serde_json::json!({ "baseURL": base_url, "apiKey": api_key }),
    );
    let models = entry
        .entry("models")
        .or_insert_with(|| serde_json::json!({}));
    if !models.is_object() {
        *models = serde_json::json!({});
    }
    let model = serde_json::json!({
        "name": model_name,
        "modelID": model_id,
        "limit": { "context": ctx_size, "output": 32768 },
        "capabilities": {
            "input": ["text", "image", "video"],
            "output": ["text"],
            "tools": true
        }
    });
    models
        .as_object_mut()
        .unwrap()
        .insert(model_id.into(), model);

    // Older qbot builds wrote the Glimmer entry under Basalt and pointed Basalt at port 8099.
    // Clean that up whenever either local provider is refreshed.
    if (provider == "glimmer" || provider == "basalt")
        && let Some(providers) = obj.get_mut("providers").and_then(|p| p.as_object_mut())
        && let Some(basalt) = providers.get_mut("basalt").and_then(|p| p.as_object_mut())
    {
        if let Some(map) = basalt.get_mut("models").and_then(|m| m.as_object_mut()) {
            map.remove("glimmer");
        }
        let glimmer_url = format!("http://127.0.0.1:{}/v1", crate::muse::PORT);
        let basalt_url = format!("http://127.0.0.1:{}/v1", crate::server::PORT);
        // 8099 was Glimmer's port on the Basalt and C++ engines.
        let legacy_glimmer_url = "http://127.0.0.1:8099/v1";
        if let Some(settings) = basalt.get_mut("settings").and_then(|s| s.as_object_mut()) {
            let url = settings
                .get("baseURL")
                .and_then(|u| u.as_str())
                .unwrap_or_default();
            if url == glimmer_url || url == legacy_glimmer_url {
                settings.insert("baseURL".into(), serde_json::json!(basalt_url));
            }
        }
    }

    save_json(&cfg_path, &root);
}

/// Removes only the given models (and the provider, when it has no models left) from OpenCode's
/// config; every other provider and setting is kept. Returns whether anything changed.
pub fn remove_opencode_models(provider: &str, models: &[&str]) -> bool {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    remove_opencode_at(&home, provider, models)
}

fn remove_opencode_at(home: &Path, provider: &str, models: &[&str]) -> bool {
    let cfg_path = home.join(".config/opencode/opencode.json");
    let Some(mut root) = std::fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .filter(|v| v.is_object())
    else {
        return false;
    };
    let mut changed = false;
    let obj = root.as_object_mut().unwrap();
    if let Some(providers) = obj.get_mut("providers").and_then(|p| p.as_object_mut()) {
        let mut drop_provider = false;
        if let Some(entry) = providers.get_mut(provider).and_then(|p| p.as_object_mut())
            && let Some(map) = entry.get_mut("models").and_then(|m| m.as_object_mut())
        {
            for m in models {
                changed |= map.remove(*m).is_some();
            }
            drop_provider = map.is_empty();
        }
        if drop_provider {
            providers.remove(provider);
            changed = true;
        }
    }
    if let Some(legacy) = obj.get_mut("provider").and_then(|p| p.as_object_mut()) {
        changed |= legacy.remove(provider).is_some();
        if legacy.is_empty() {
            obj.remove("provider");
        }
    }
    if let Some(current) = obj.get("model").and_then(|m| m.as_str())
        && current.starts_with(&format!("{provider}/"))
    {
        obj.remove("model");
        changed = true;
    }
    if changed {
        save_json(&cfg_path, &root);
    }
    changed
}

/// Writes JSON with a `.bak` of the previous file and a temp+rename, so a crash can't truncate it.
fn save_json(path: &Path, value: &serde_json::Value) {
    if let Ok(pretty) = serde_json::to_string_pretty(value) {
        let _ = std::fs::copy(path, path.with_extension("json.bak"));
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, pretty).is_ok() {
            let _ = std::fs::rename(tmp, path);
        }
    }
}

/// Installs Basalt, or upgrades it when the one on disk is older than the packs need.
pub(crate) fn ensure_basalt(
    cancel: &Arc<AtomicBool>,
    uv_bin: &Path,
    p: &mut dyn Progress,
) -> Result<(), String> {
    match server::basalt_version() {
        Some(v) if v >= server::BASALT_MIN => {
            p.log(format!("Basalt engine v{}.{}.{} ready.", v.0, v.1, v.2));
            Ok(())
        }
        Some(v) => {
            p.log(format!(
                "Basalt v{}.{}.{} is older than {} (needed for the Glimmer STQ pack); upgrading…",
                v.0,
                v.1,
                v.2,
                server::basalt_min_label()
            ));
            install_basalt(cancel, uv_bin, p)
        }
        None if server::has_basalt() => {
            p.log("Couldn't read the Basalt engine's version; reinstalling…".into());
            install_basalt(cancel, uv_bin, p)
        }
        None => install_basalt(cancel, uv_bin, p),
    }
}

pub(crate) fn install_basalt(
    cancel: &Arc<AtomicBool>,
    uv_bin: &Path,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .into();
    let mut resp = agent
        .get("https://api.github.com/repos/jesdga95/basalt/releases/latest")
        .header("User-Agent", "qbot")
        .call()
        .map_err(|e| format!("Couldn't query Basalt releases: {e}"))?;
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let assets = v["assets"]
        .as_array()
        .ok_or("No Basalt release assets found")?;
    let pick = assets
        .iter()
        .find(|a| {
            let n = a["name"].as_str().unwrap_or("");
            n.contains("linux-x64") && n.ends_with(".tar.gz")
        })
        .ok_or("No Linux x64 Basalt release tarball found")?;
    let url = pick["browser_download_url"]
        .as_str()
        .ok_or("Missing Basalt download URL")?;
    let name = pick["name"].as_str().unwrap_or("basalt-linux-x64.tar.gz");
    p.log(format!("Downloading {name}…"));

    let basalt_dir = root().join("basalt");
    let _ = std::fs::create_dir_all(&basalt_dir);
    let archive = root().join(name);
    let st = Command::new("curl")
        .args(["-fL", "-sS", "-o"])
        .arg(&archive)
        .arg(url)
        .status()
        .map_err(|e| format!("Failed to download Basalt: {e}"))?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    if !st.success() {
        return Err("Failed to download Basalt release archive".into());
    }

    p.log("Extracting Basalt…".into());
    let st = Command::new("tar")
        .args(["-xzf"])
        .arg(&archive)
        .arg("-C")
        .arg(&basalt_dir)
        .args(["--strip-components=1"])
        .status()
        .map_err(|e| format!("tar failed: {e}"))?;
    let _ = std::fs::remove_file(&archive);
    if !st.success() {
        return Err("Failed to extract Basalt archive".into());
    }

    p.progress(0.09, "Syncing Basalt Python environment (uv sync)…".into());
    p.log("Running uv sync --locked…".into());
    let st = Command::new(uv_bin)
        .args(["sync", "--locked", "--directory"])
        .arg(&basalt_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .map_err(|e| format!("Failed to run uv sync: {e}"))?;
    if !st.success() {
        return Err("uv sync failed inside Basalt directory".into());
    }
    match server::basalt_version() {
        Some(v) if v >= server::BASALT_MIN => {
            p.log(format!("Basalt engine v{}.{}.{} installed.", v.0, v.1, v.2));
        }
        Some(v) => {
            return Err(format!(
                "Basalt v{}.{}.{} was installed, but {} or newer is needed for these packs.",
                v.0,
                v.1,
                v.2,
                server::basalt_min_label()
            ));
        }
        None => return Err("Basalt was installed but its version could not be read".into()),
    }
    Ok(())
}

pub(crate) fn install_cublas13(
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .into();
    let mut resp = agent
        .get("https://pypi.org/pypi/nvidia-cublas/json")
        .header("User-Agent", "qbot")
        .call()
        .map_err(|e| format!("Couldn't query PyPI nvidia-cublas: {e}"))?;
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let urls = v["urls"]
        .as_array()
        .ok_or("No nvidia-cublas wheels found")?;
    let pick = urls
        .iter()
        .find(|u| {
            let f = u["filename"].as_str().unwrap_or("");
            f.contains("manylinux") && f.contains("x86_64") && f.ends_with(".whl")
        })
        .ok_or("No Linux x86_64 nvidia-cublas wheel found")?;
    let whl_url = pick["url"].as_str().ok_or("Missing wheel URL")?;
    let whl_name = pick["filename"].as_str().unwrap_or("nvidia_cublas.whl");
    p.log(format!("Downloading {whl_name}…"));

    let lib_dir = root().join("basalt/lib");
    let _ = std::fs::create_dir_all(&lib_dir);
    let tmp_whl = root().join("basalt").join(whl_name);
    let st = Command::new("curl")
        .args(["-fL", "-sS", "-o"])
        .arg(&tmp_whl)
        .arg(whl_url)
        .status()
        .map_err(|e| format!("Failed to download nvidia-cublas wheel: {e}"))?;
    if cancel.load(Ordering::Relaxed) {
        let _ = std::fs::remove_file(&tmp_whl);
        return Err("Cancelled".into());
    }
    if !st.success() {
        let _ = std::fs::remove_file(&tmp_whl);
        return Err("Failed to download CUDA 13 cuBLAS wheel".into());
    }

    p.log("Extracting libcublas.so.13 & libcublasLt.so.13…".into());
    let py = root().join("basalt/.venv/bin/python");
    let python_bin = if py.is_file() {
        py
    } else {
        PathBuf::from("python3")
    };
    let extract_code = "import sys, zipfile, os, shutil\nwhl, out = sys.argv[1], sys.argv[2]\nwith zipfile.ZipFile(whl) as z:\n    for n in z.namelist():\n        b = os.path.basename(n)\n        if b in ('libcublas.so.13', 'libcublasLt.so.13', 'libnvblas.so.13'):\n            with z.open(n) as src, open(os.path.join(out, b), 'wb') as dst:\n                shutil.copyfileobj(src, dst)\n";
    let st = Command::new(python_bin)
        .args(["-c", extract_code])
        .arg(&tmp_whl)
        .arg(&lib_dir)
        .status()
        .map_err(|e| format!("Failed to extract cuBLAS wheel: {e}"))?;
    let _ = std::fs::remove_file(&tmp_whl);
    if !st.success() || !lib_dir.join("libcublasLt.so.13").is_file() {
        return Err("Failed to extract libcublasLt.so.13 from nvidia-cublas wheel".into());
    }
    p.log("CUDA 13 cuBLAS libraries installed into ~/local-llm/basalt/lib.".into());
    Ok(())
}

fn download_model(
    url: &str,
    dest: &Path,
    cancel: &Arc<AtomicBool>,
    p: &mut dyn Progress,
) -> Result<(), String> {
    let mut child = Command::new("curl")
        .args(["-fL", "-C", "-", "-sS", "-o"])
        .arg(dest)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to start curl: {e}"))?;

    let t0 = Instant::now();
    let start_bytes = dest.metadata().map(|m| m.len()).unwrap_or(0);
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Download cancelled (progress is saved and resumable).".into());
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                if st.success() {
                    return Ok(());
                }
                return Err(format!("Model download failed (curl exited with {st})"));
            }
            Ok(None) => {
                let cur = dest.metadata().map(|m| m.len()).unwrap_or(0);
                let frac = (cur as f64 / MODEL_BYTES as f64).clamp(0.0, 0.99) as f32;
                let elapsed = t0.elapsed().as_secs_f64().max(0.5);
                let mbps = (cur.saturating_sub(start_bytes) as f64 / (1024.0 * 1024.0)) / elapsed;
                let detail = format!(
                    "{:.2} / {:.2} GiB  ({:.1} MB/s)",
                    cur as f64 / (1024.0 * 1024.0 * 1024.0),
                    MODEL_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
                    mbps
                );
                p.progress(0.14 + frac * 0.78, detail);
                std::thread::sleep(Duration::from_millis(400));
            }
            Err(e) => return Err(format!("curl error: {e}")),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opencode_key_prefers_the_profiles_own_key() {
        let mut p = ModelProfile::default();
        p.is_remote = true;
        p.api_key = "sk-test".into();
        assert_eq!(opencode_key(&p), "sk-test");
        // Basalt and llama.cpp have no auth: the `local` placeholder.
        assert_eq!(opencode_key(&ModelProfile::default()), "local");
    }

    #[test]
    fn merge_writes_v2_providers_and_preserves_settings() {
        let dir = std::env::temp_dir().join(format!("qbot-test-{}", std::process::id()));
        let cfg_dir = dir.join(".config/opencode");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        let cfg_path = cfg_dir.join("opencode.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "$schema": "https://opencode.ai/config.json",
              "mcp": { "servers": { "x": { "type": "remote", "url": "https://example.invalid/mcp" } } },
              "model": "deeprelay/foo",
              "provider": { "basalt": { "npm": "@ai-sdk/openai-compatible" }, "other": {} },
              "providers": { "deeprelay": { "package": "@opencode/ai/providers/openai-compatible" } }
            }"#,
        )
        .unwrap();

        merge_opencode_at(
            &dir,
            ("basalt", "Basalt (Local)"),
            "http://127.0.0.1:1200/v1",
            "local",
            "qwen4-unbound",
            "Qwen4 35B Unbound",
            262144,
        );
        // Idempotent: running again must not duplicate or corrupt anything.
        merge_opencode_at(
            &dir,
            ("basalt", "Basalt (Local)"),
            "http://127.0.0.1:1200/v1",
            "local",
            "qwen4-unbound",
            "Qwen4 35B Unbound",
            262144,
        );

        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        // v2 providers.basalt present and complete
        let basalt = &root["providers"]["basalt"];
        assert_eq!(
            basalt["package"],
            "@opencode/ai/providers/openai-compatible"
        );
        assert_eq!(basalt["settings"]["baseURL"], "http://127.0.0.1:1200/v1");
        assert_eq!(basalt["settings"]["apiKey"], "local");
        assert_eq!(
            basalt["models"]["qwen4-unbound"]["limit"]["context"],
            262144
        );
        assert_eq!(basalt["models"]["qwen4-unbound"]["limit"]["output"], 32768);
        assert_eq!(
            basalt["models"]["qwen4-unbound"]["modelID"],
            "qwen4-unbound"
        );
        assert_eq!(
            basalt["models"]["qwen4-unbound"]["capabilities"]["tools"],
            true
        );
        // legacy provider.basalt removed, unrelated legacy entries kept
        assert!(root["provider"].get("basalt").is_none());
        assert!(root["provider"].get("other").is_some());
        // unrelated settings preserved
        assert_eq!(root["model"], "deeprelay/foo");
        assert_eq!(
            root["mcp"]["servers"]["x"]["url"],
            "https://example.invalid/mcp"
        );
        assert!(root["providers"].get("deeprelay").is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn removal_takes_only_our_model_and_keeps_the_rest() {
        let dir = std::env::temp_dir().join(format!("qbot-remove-{}", std::process::id()));
        let cfg_dir = dir.join(".config/opencode");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        let cfg_path = cfg_dir.join("opencode.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "mcp": { "servers": { "x": { "type": "remote", "url": "https://example.invalid/mcp" } } },
              "model": "glimmer/glimmer",
              "providers": {
                "glimmer": { "name": "Glimmer (Local)", "settings": { "apiKey": "k" }, "models": { "glimmer": { "name": "Muse" } } },
                "basalt": { "name": "Basalt (Local)", "models": { "qwen4-unbound": { "name": "Qwen4" } } },
                "deeprelay": { "package": "other" }
              }
            }"#,
        )
        .unwrap();

        assert!(remove_opencode_at(&dir, "glimmer", &["glimmer"]));
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert!(root["providers"].get("glimmer").is_none());
        assert!(root["providers"]["basalt"]["models"]["qwen4-unbound"].is_object());
        assert!(root["providers"].get("deeprelay").is_some());
        assert_eq!(
            root["mcp"]["servers"]["x"]["url"],
            "https://example.invalid/mcp"
        );
        assert!(root.get("model").is_none());

        assert!(!remove_opencode_at(&dir, "glimmer", &["glimmer"]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn glimmer_provider_repairs_misplaced_basalt_entry() {
        let dir = std::env::temp_dir().join(format!("qbot-glimmer-fix-{}", std::process::id()));
        let cfg_dir = dir.join(".config/opencode");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        let cfg_path = cfg_dir.join("opencode.json");
        std::fs::write(
            &cfg_path,
            r#"{
              "providers": {
                "basalt": {
                  "name": "Basalt (Local)",
                  "settings": { "baseURL": "http://127.0.0.1:8099/v1", "apiKey": "local" },
                  "models": { "glimmer": { "modelID": "glimmer" }, "qwen4-unbound": { "modelID": "qwen4-unbound" } }
                }
              }
            }"#,
        )
        .unwrap();

        merge_opencode_at(
            &dir,
            ("glimmer", "Glimmer (Local)"),
            "http://127.0.0.1:8099/v1",
            "real-key",
            "glimmer",
            "Muse Glimmer 1.5 30B (Local)",
            262144,
        );
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert!(
            root["providers"]["basalt"]["models"]
                .get("glimmer")
                .is_none()
        );
        assert!(root["providers"]["basalt"]["models"]["qwen4-unbound"].is_object());
        assert_eq!(
            root["providers"]["basalt"]["settings"]["baseURL"],
            "http://127.0.0.1:1200/v1"
        );
        assert_eq!(
            root["providers"]["glimmer"]["settings"]["apiKey"],
            "real-key"
        );
        assert_eq!(
            root["providers"]["glimmer"]["settings"]["baseURL"],
            "http://127.0.0.1:8099/v1"
        );
        assert!(root["providers"]["glimmer"]["models"]["glimmer"].is_object());
        assert!(
            root["providers"]["glimmer"]["models"]["glimmer"]
                .get("body")
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
