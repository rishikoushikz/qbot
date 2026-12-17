//! Headless installer for NVIDIA RTX 50-series (Blackwell): installs uv, Basalt (latest
//! Linux x64), CUDA 13 cuBLAS (no sudo needed), Qwen4-35B-A3B-Unbound-NVFP4.basalt, and
//! wires OpenCode to the local Basalt endpoint.
use crate::server;
use crate::store::{ModelProfile, root};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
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
    for cand in [home.join(".local/bin/uv"), home.join(".cargo/bin/uv"), PathBuf::from("/usr/bin/uv")] {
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
    if let Ok(v) = cap.parse::<f32>() {
        if v >= 12.0 {
            return true;
        }
    }
    let low = name.to_lowercase();
    low.contains("rtx 50") || low.contains("blackwell") || low.contains("gb10") || low.contains("b200")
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
    let target_bin = bin_dir.join("llm-panel");
    if let Ok(exe) = std::env::current_exe() {
        if exe != target_bin && std::fs::copy(&exe, &target_bin).is_ok() {
            let _ = std::fs::set_permissions(&target_bin, std::fs::Permissions::from_mode(0o755));
        }
    }
    let link = local_bin.join("llm-panel");
    let _ = std::fs::remove_file(&link);
    let _ = std::os::unix::fs::symlink(&target_bin, &link);
}

pub fn run_setup(
    cancel: &Arc<AtomicBool>,
    install_opencode: bool,
    ctx_size: u64,
    ram_gb: u64,
    p: &mut dyn Progress,
) -> Result<(ModelProfile, u64), String> {
    let check_cancel = || -> Result<(), String> {
        if cancel.load(Ordering::Relaxed) {
            Err("Setup cancelled (downloads are saved and can be resumed anytime).".into())
        } else {
            Ok(())
        }
    };

    self_install();

    // 1. Ensure uv is installed
    let uv_bin = if let Some(u) = find_uv() {
        p.log(format!("Found uv: {}", u.display()));
        u
    } else {
        p.step("1/5 · Installing uv Python manager…".into());
        p.progress(0.03, "Downloading uv installer…".into());
        p.log("Installing uv to ~/.local/bin…".into());
        let st = Command::new("bash")
            .args(["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .status()
            .map_err(|e| format!("Failed to install uv: {e}"))?;
        if !st.success() {
            return Err("Failed to install uv (needed for Basalt server environment).".into());
        }
        find_uv().ok_or("uv installed but binary was not found in ~/.local/bin/uv")?
    };
    check_cancel()?;

    // 2. Install Basalt (latest Linux x64) + uv sync
    if !server::has_basalt() {
        p.step("2/5 · Installing Basalt engine…".into());
        p.progress(0.06, "Fetching latest Basalt Linux x64 release…".into());
        install_basalt(cancel, &uv_bin, p)?;
    } else {
        p.log("Basalt engine already installed.".into());
    }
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
    std::fs::create_dir_all(&models_dir).map_err(|e| format!("Failed to create models dir: {e}"))?;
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

    let ple_io = if ram_gb >= 28 { "ram" } else { "direct" };
    write_basalt_configs(ctx_size, ple_io)?;
    p.log(format!("Configured Basalt (ctx={ctx_size}, kv=int8, ple-io={ple_io}, vision=dynamic)."));

    if install_opencode {
        if !has_opencode() {
            p.progress(0.96, "Installing OpenCode coding agent…".into());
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
        merge_opencode_config(
            &format!("http://127.0.0.1:{}/v1", server::PORT),
            "local",
            "qwen4-unbound",
            "Qwen4 35B-A3B Unbound (NVFP4)",
            ctx_size,
        );
        p.log("Added Basalt provider to ~/.config/opencode/opencode.json (existing settings preserved).".into());
    }

    p.progress(1.0, "Setup complete! Ready to chat.".into());

    let profile = ModelProfile {
        name: "Qwen4 35B Unbound".into(),
        is_remote: false,
        model: MODEL_NAME.into(),
        mmproj: String::new(),
        use_script: true,
        port: server::PORT,
        base_url: String::new(),
        api_key: String::new(),
        default_ctx: ctx_size,
        extra_args: String::new(),
    };
    Ok((profile, ctx_size))
}

fn write_basalt_configs(ctx_size: u64, ple_io: &str) -> Result<(), String> {
    let dest = root();
    let basalt_dir = dest.join("basalt");
    let model_path = dest.join("models").join(MODEL_NAME);

    let cfg = serde_json::json!({
        "version": 2,
        "models": [{
            "model": model_path.to_string_lossy(),
            "alias": "qwen4-unbound",
            "gpu": 0,
            "kv": "int8",
            "max-context": ctx_size,
            "ple-io": ple_io,
            "vision": "dynamic"
        }],
        "server": { "port": server::PORT }
    });
    std::fs::write(
        basalt_dir.join("basalt_config.json"),
        serde_json::to_string_pretty(&cfg).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write basalt_config.json: {e}"))?;

    let script = format!(
        "#!/usr/bin/env bash\nset -euo pipefail\nDIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nBASALT_DIR=\"$DIR/basalt\"\nexport LD_LIBRARY_PATH=\"$BASALT_DIR/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\"\nCTX=\"${{CTX:-{ctx_size}}}\"\nPORT=\"${{PORT:-{port}}}\"\ncd \"$BASALT_DIR\"\nexec ./bin/basalt serve \"$DIR/models/{MODEL_NAME}\" --alias qwen4-unbound --gpu 0 --kv int8 --max-context \"$CTX\" --ple-io {ple_io} --vision dynamic --port \"$PORT\" \"$@\"\n",
        port = server::PORT
    );
    let script_path = dest.join("start-server.sh");
    std::fs::write(&script_path, script).map_err(|e| format!("Failed to write start-server.sh: {e}"))?;
    let _ = std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755));
    Ok(())
}

pub fn merge_opencode_config(base_url: &str, api_key: &str, model_id: &str, model_name: &str, ctx_size: u64) {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    merge_opencode_config_at(&home, base_url, api_key, model_id, model_name, ctx_size);
}

fn merge_opencode_config_at(home: &Path, base_url: &str, api_key: &str, model_id: &str, model_name: &str, ctx_size: u64) {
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
        .or_insert_with(|| serde_json::json!(format!("basalt/{model_id}")));

    // Drop the legacy V1 `provider.basalt` block; V2 reads `providers`.
    if let Some(legacy) = obj.get_mut("provider").and_then(|p| p.as_object_mut()) {
        legacy.remove("basalt");
        if legacy.is_empty() {
            obj.remove("provider");
        }
    }

    let providers = obj.entry("providers").or_insert_with(|| serde_json::json!({}));
    if !providers.is_object() {
        *providers = serde_json::json!({});
    }
    providers.as_object_mut().unwrap().insert(
        "basalt".into(),
        serde_json::json!({
            "name": "Basalt (Local)",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": base_url,
                "apiKey": api_key
            },
            "models": {
                model_id: {
                    "name": model_name,
                    "modelID": model_id,
                    "limit": { "context": ctx_size, "output": 32768 },
                    "capabilities": {
                        "input": ["text", "image", "video"],
                        "output": ["text"],
                        "tools": true
                    }
                }
            }
        }),
    );

    if let Ok(pretty) = serde_json::to_string_pretty(&root) {
        let _ = std::fs::write(&cfg_path, pretty);
    }
}

fn install_basalt(cancel: &Arc<AtomicBool>, uv_bin: &Path, p: &mut dyn Progress) -> Result<(), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).build().into();
    let mut resp = agent
        .get("https://api.github.com/repos/jesdga95/basalt/releases/latest")
        .header("User-Agent", "llm-panel")
        .call()
        .map_err(|e| format!("Couldn't query Basalt releases: {e}"))?;
    let body = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let assets = v["assets"].as_array().ok_or("No Basalt release assets found")?;
    let pick = assets
        .iter()
        .find(|a| {
            let n = a["name"].as_str().unwrap_or("");
            n.contains("linux-x64") && n.ends_with(".tar.gz")
        })
        .ok_or("No Linux x64 Basalt release tarball found")?;
    let url = pick["browser_download_url"].as_str().ok_or("Missing Basalt download URL")?;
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
    p.log("Basalt engine installed.".into());
    Ok(())
}

fn install_cublas13(cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).build().into();
    let mut resp = agent
        .get("https://pypi.org/pypi/nvidia-cublas/json")
        .header("User-Agent", "llm-panel")
        .call()
        .map_err(|e| format!("Couldn't query PyPI nvidia-cublas: {e}"))?;
    let body = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let urls = v["urls"].as_array().ok_or("No nvidia-cublas wheels found")?;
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
    let python_bin = if py.is_file() { py } else { PathBuf::from("python3") };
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

fn download_model(url: &str, dest: &Path, cancel: &Arc<AtomicBool>, p: &mut dyn Progress) -> Result<(), String> {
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
    fn merge_writes_v2_providers_and_preserves_settings() {
        let dir = std::env::temp_dir().join(format!("llm-panel-test-{}", std::process::id()));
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

        merge_opencode_config_at(&dir, "http://127.0.0.1:1200/v1", "local", "qwen4-unbound", "Qwen4 35B Unbound", 262144);
        // Idempotent: running again must not duplicate or corrupt anything.
        merge_opencode_config_at(&dir, "http://127.0.0.1:1200/v1", "local", "qwen4-unbound", "Qwen4 35B Unbound", 262144);

        let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        // v2 providers.basalt present and complete
        let basalt = &root["providers"]["basalt"];
        assert_eq!(basalt["package"], "@opencode/ai/providers/openai-compatible");
        assert_eq!(basalt["settings"]["baseURL"], "http://127.0.0.1:1200/v1");
        assert_eq!(basalt["settings"]["apiKey"], "local");
        assert_eq!(basalt["models"]["qwen4-unbound"]["limit"]["context"], 262144);
        assert_eq!(basalt["models"]["qwen4-unbound"]["limit"]["output"], 32768);
        assert_eq!(basalt["models"]["qwen4-unbound"]["modelID"], "qwen4-unbound");
        assert_eq!(basalt["models"]["qwen4-unbound"]["capabilities"]["tools"], true);
        // legacy provider.basalt removed, unrelated legacy entries kept
        assert!(root["provider"].get("basalt").is_none());
        assert!(root["provider"].get("other").is_some());
        // unrelated settings preserved
        assert_eq!(root["model"], "deeprelay/foo");
        assert_eq!(root["mcp"]["servers"]["x"]["url"], "https://example.invalid/mcp");
        assert!(root["providers"].get("deeprelay").is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
