//! Starting/stopping llama-server (or using a remote OpenAI-compatible profile)
//! and watching its state on a background thread (polled every 1.5 s).
use crate::store::{ModelProfile, models_dir, root};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PORT: u16 = 1200;
pub const MODEL_FILE: &str = "Qwen4-35B-A3B-Unbound-NVFP4.basalt";
pub const MODEL_NAME: &str = "Qwen4 35B Unbound";
pub const CTX_CHOICES: [(u64, &str, &str); 3] = [
    (131072, "128K", "fast · DFlash2"),
    (196608, "192K", "long context"),
    (262144, "256K", "max context"),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Stopped,
    Loading,
    Ready,
    Stopping,
    Crashed,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Stopped => "Stopped",
            Status::Loading => "Loading…",
            Status::Ready => "Ready",
            Status::Stopping => "Stopping…",
            Status::Crashed => "Crashed",
        }
    }
    pub fn running(self) -> bool {
        matches!(self, Status::Loading | Status::Ready | Status::Stopping)
    }
}

#[derive(Clone, Debug)]
pub struct Info {
    pub status: Status,
    pub n_ctx: u64,
    pub vram: Option<(u64, u64)>, // MiB used, total
    pub mtp: bool,
}

pub struct Server {
    pub info: Arc<Mutex<Info>>,
    profile: Arc<Mutex<ModelProfile>>,
    child: Arc<Mutex<Option<std::process::Child>>>,
    stopping: Arc<Mutex<Option<Instant>>>,
}

pub fn log_file() -> PathBuf {
    root().join("server.log")
}

/// Two launcher fixes for machines that cannot spare the RAM, applied once and idempotently.
///
/// 1. `--ple-io ram` locks Basalt's whole 10.73 GiB n-gram table in RAM. Launchers generated before
///    v0.3.1 turned it on for any machine with >= 28 GB, which pushed 32 GB systems to ~19 GiB of
///    model RAM and OOM-killed heavy sessions. Skipped when the user asked for `ram` via `PLE_IO`.
/// 2. Experts that do not fit on the GPU default to a page-locked RAM copy that grows to whatever
///    is free (~7 GiB on a 16 GB card). Cap it at 2 GiB so the model stays near 9 GiB of host RAM.
///
/// Both are skipped on 64 GB+ machines.
fn heal_launcher_ram() -> Option<String> {
    let ram_gb = crate::setup::total_ram_gb();
    if ram_gb >= 64 {
        return None;
    }
    let path = root().join("start-server.sh");
    let script = std::fs::read_to_string(&path).ok()?;
    let mut fixed = script.clone();
    let mut notes = Vec::new();
    if std::env::var_os("PLE_IO").is_none() {
        let direct = fixed
            .replace("--ple-io=ram", "--ple-io=direct")
            .replace("--ple-io ram", "--ple-io direct")
            .replace("PLE_IO:-ram", "PLE_IO:-direct");
        if direct != fixed {
            fixed = direct;
            notes.push("--ple-io ram → direct (the 10.7 GiB n-gram table streams from the SSD)");
        }
    }
    if !fixed.contains("--resident-budget-gib") {
        let capped = fixed.replacen(
            "--ple-io ",
            "--resident-budget-gib \"${RESIDENT_BUDGET_GIB:-2}\" --ple-io ",
            1,
        );
        if capped != fixed {
            fixed = capped;
            notes.push("expert RAM copy capped at 2 GiB (RESIDENT_BUDGET_GIB overrides)");
        }
    }
    if notes.is_empty() {
        return None;
    }
    let mode = std::fs::metadata(&path).ok()?.permissions().mode();
    std::fs::write(&path, fixed).ok()?;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode));
    Some(format!("{ram_gb} GB RAM: {}", notes.join("; ")))
}

pub fn has_basalt() -> bool {
    root().join("basalt/bin/basalt").is_file()
}

/// The oldest Basalt that runs the packs qbot installs: Muse Glimmer's dense STQ (`PAIR1`)
/// pack needs v0.11.0, and it also gives Qwen4 its faster drafting and tool calls.
pub const BASALT_MIN: (u32, u32, u32) = (0, 11, 0);

pub fn basalt_min_label() -> String {
    let (a, b, c) = BASALT_MIN;
    format!("v{a}.{b}.{c}")
}

/// The installed engine's version, from `basalt --version`.
pub fn basalt_version() -> Option<(u32, u32, u32)> {
    let out = Command::new(root().join("basalt/bin/basalt"))
        .arg("--version")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_basalt_version(&String::from_utf8_lossy(&out.stdout))
}

/// Reads `v0.11.0` (the form `basalt --version` prints, followed by the commit hash).
pub fn parse_basalt_version(text: &str) -> Option<(u32, u32, u32)> {
    let first = text.split_whitespace().next()?;
    let first = first
        .strip_prefix('v')
        .or_else(|| first.strip_prefix('V'))
        .unwrap_or(first);
    let mut parts = first.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts
        .next()
        .map(|p| p.parse::<u32>().ok())
        .unwrap_or(Some(0))?;
    Some((major, minor, patch))
}

/// Whether the engine on disk is new enough for every pack qbot serves.
pub fn basalt_ready() -> bool {
    basalt_version().is_some_and(|v| v >= BASALT_MIN)
}

/// `v0.11.0`, or a phrase when the binary is missing or its version cannot be read.
pub fn basalt_version_label() -> String {
    match basalt_version() {
        Some((a, b, c)) => format!("v{a}.{b}.{c}"),
        None if has_basalt() => "an unreadable version".into(),
        None => "not installed".into(),
    }
}

pub fn discover_basalts() -> Vec<String> {
    let dir = root().join("models");
    let mut out = Vec::new();
    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_file()
            && let Some(name) = p.file_name().map(|n| n.to_string_lossy().into_owned())
            && name.to_lowercase().ends_with(".basalt")
        {
            out.push(name);
        }
    }
    out.sort();
    out
}

pub fn detect_gpu_full() -> Option<(String, u64, String)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut parts = s.lines().next()?.split(',');
    let name = parts.next()?.trim().to_string();
    let mib = parts.next()?.trim().parse::<u64>().ok()?;
    let cap = parts
        .next()
        .map(|c| c.trim().to_string())
        .unwrap_or_default();
    Some((name, mib, cap))
}

/// Whether something is listening on `port` on loopback.
///
/// `/proc/net/tcp` is used instead of trying to bind the port: a recently
/// closed connection can leave a TIME_WAIT entry, and a plain bind would then
/// report the port as busy even though the engine has already exited.
pub fn port_listening(port: u16) -> bool {
    ["/proc/net/tcp", "/proc/net/tcp6"].iter().any(|path| {
        std::fs::read_to_string(path).is_ok_and(|text| {
            text.lines().skip(1).any(|line| {
                let mut fields = line.split_whitespace();
                let _sl = fields.next();
                let Some(local) = fields.next() else {
                    return false;
                };
                let _remote = fields.next();
                let Some(state) = fields.next() else {
                    return false;
                };
                state == "0A"
                    && local
                        .rsplit_once(':')
                        .and_then(|(_, p)| u16::from_str_radix(p, 16).ok())
                        == Some(port)
            })
        })
    })
}

/// Wait until the engine's port is released after a stop.
pub fn wait_port_free(port: u16, timeout: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < timeout {
        if !port_listening(port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

pub fn find_pid(port: u16, model_file: &str) -> Option<i32> {
    let port_str = port.to_string();
    // A model can be one file (Basalt packs) or a folder; its last path part is what shows up
    // in the command line.
    let needle = model_file.rsplit('/').next().unwrap_or(model_file);
    let model_bytes = needle.as_bytes();
    for e in std::fs::read_dir("/proc").ok()?.flatten() {
        let name = e.file_name();
        let Some(pid) = name.to_str().and_then(|s| s.parse::<i32>().ok()) else {
            continue;
        };
        let Ok(cmd) = std::fs::read(e.path().join("cmdline")) else {
            continue;
        };
        let parts: Vec<&[u8]> = cmd.split(|&b| b == 0).collect();
        let program = parts
            .first()
            .map(|a| a.rsplit(|b| *b == b'/').next().unwrap_or(a));
        let is_llama = program == Some(b"llama-server");
        // Basalt's launcher is a Python program (`python -m serve.server`) or the `basalt`
        // binary itself; TabbyAPI runs `python main.py` from its own folder.
        let is_tabby = program.is_some_and(|p| p.starts_with(b"python"))
            && parts.iter().any(|a| a.ends_with(b"main.py"));
        let is_basalt_server = program == Some(b"basalt")
            || parts
                .iter()
                .any(|a| a.ends_with(b"/bin/basalt") || a.ends_with(b"serve.server"));
        if !is_llama && !is_basalt_server && !is_tabby {
            continue;
        }
        let matches_model =
            !model_bytes.is_empty() && cmd.windows(model_bytes.len()).any(|w| w == model_bytes);
        let matches_port = parts
            .windows(2)
            .any(|w| w[0] == b"--port" && w[1] == port_str.as_bytes());
        // TabbyAPI takes its port from config.yml, so its folder is the reliable marker.
        let matches_cwd = std::fs::read_link(e.path().join("cwd"))
            .ok()
            .and_then(|c| c.file_name().map(|n| n.to_string_lossy() == needle))
            .unwrap_or(false);
        if matches_model || matches_port || matches_cwd {
            return Some(pid);
        }
    }
    None
}

fn http_get(port: u16, path: &str) -> Option<(u16, String)> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(1200)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut r = agent
        .get(&format!("http://127.0.0.1:{port}{path}"))
        .call()
        .ok()?;
    let code = r.status().as_u16();
    let body = r.body_mut().read_to_string().unwrap_or_default();
    Some((code, body))
}

pub fn vram() -> Option<(u64, u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut it = s
        .lines()
        .next()?
        .split(',')
        .map(|x| x.trim().parse::<u64>().ok());
    Some((it.next()??, it.next()??))
}

impl Server {
    pub fn new(profile: ModelProfile, n_ctx: u64) -> Self {
        let is_remote = profile.is_remote;
        let init_ctx = if is_remote {
            profile.default_ctx.max(4096)
        } else {
            n_ctx
        };
        let s = Server {
            info: Arc::new(Mutex::new(Info {
                status: if is_remote {
                    Status::Ready
                } else {
                    Status::Stopped
                },
                n_ctx: init_ctx,
                vram: None,
                mtp: !is_remote,
            })),
            profile: Arc::new(Mutex::new(profile)),
            child: Arc::new(Mutex::new(None)),
            stopping: Arc::new(Mutex::new(None)),
        };
        let (info, prof, child, stopping) = (
            s.info.clone(),
            s.profile.clone(),
            s.child.clone(),
            s.stopping.clone(),
        );
        poll(&info, &prof, &child, &stopping);
        std::thread::spawn(move || {
            loop {
                poll(&info, &prof, &child, &stopping);
                std::thread::sleep(Duration::from_millis(1500));
            }
        });
        s
    }

    pub fn info(&self) -> Info {
        self.info.lock().unwrap().clone()
    }

    /// Swap the active profile in place; the poll thread picks it up on its next tick.
    pub fn set_profile(&self, p: ModelProfile) {
        let is_remote = p.is_remote;
        let def_ctx = p.default_ctx.max(4096);
        *self.profile.lock().unwrap() = p;
        let mut i = self.info.lock().unwrap();
        i.mtp = false;
        if is_remote {
            i.status = Status::Ready;
            i.n_ctx = def_ctx;
        } else {
            i.status = Status::Stopped;
        }
    }

    /// A lightweight handle sharing the same state (for background threads).
    pub fn handle(&self) -> Server {
        Server {
            info: self.info.clone(),
            profile: self.profile.clone(),
            child: self.child.clone(),
            stopping: self.stopping.clone(),
        }
    }

    pub fn start(&self, ctx_size: u64) -> Result<(), String> {
        let prof = self.profile.lock().unwrap().clone();
        let ctx_size = crate::models::clamp_ctx(crate::models::kind_of(&prof), ctx_size);
        if prof.is_remote {
            let mut i = self.info.lock().unwrap();
            i.status = Status::Ready;
            i.n_ctx = prof.default_ctx.max(4096);
            i.mtp = false;
            return Ok(());
        }
        // Guard against double-start (e.g. holding `s` while loading).
        let st = self.info.lock().unwrap().status;
        if matches!(st, Status::Ready | Status::Loading) {
            return Err(if st == Status::Ready {
                "model is already running".into()
            } else {
                "model is already starting".into()
            });
        }
        // Another qbot process (or an earlier CLI start) may already own the
        // engine. Without this check `qbot start` spawns a second copy, which
        // dies with `OSError: Address already in use` and leaves the first one
        // unmanaged.
        if let Some(pid) = find_pid(prof.port, &prof.model) {
            return Err(format!("model is already running (pid {pid})"));
        }
        if port_listening(prof.port) && !wait_port_free(prof.port, Duration::from_secs(5)) {
            return Err(format!("port {} is already in use", prof.port));
        }
        let mut log = std::fs::File::create(log_file()).map_err(|e| e.to_string())?;
        let log2 = log.try_clone().map_err(|e| e.to_string())?;
        if prof.engine() == crate::store::Engine::Basalt
            && let Some(note) = heal_launcher_ram()
        {
            let _ = writeln!(log, "[qbot] {note}");
            let _ = log.flush();
        }
        let child = if prof.engine() == crate::store::Engine::Exl3 {
            let lacks = crate::muse::missing(&crate::muse::folder());
            if !lacks.is_empty() {
                return Err(crate::muse::missing_words(&lacks));
            }
            // The context is a config value in TabbyAPI, so it is written before every start.
            crate::muse::write_config(ctx_size)?;
            let script = crate::store::root().join(prof.script_rel());
            let mut cmd = Command::new(&script);
            cmd.current_dir(crate::muse::folder())
                .env("PORT", prof.port.to_string());
            let extra: Vec<&str> = prof.extra_args.split_whitespace().collect();
            cmd.args(extra);
            let _ = writeln!(
                log,
                "[qbot] Muse Glimmer starts on TabbyAPI (EXL3 3.0 bpw, {} ctx)",
                ctx_size
            );
            let _ = log.flush();
            cmd.stdin(Stdio::null())
                .stdout(log)
                .stderr(log2)
                .process_group(0)
                .spawn()
                .map_err(|e| format!("couldn't start TabbyAPI: {e}"))?
        } else if prof.engine() == crate::store::Engine::Glimmer {
            return Err(
                "Muse Glimmer moved from Basalt to TabbyAPI — run `qbot setup --model muse` to install it."
                    .into(),
            );
        } else if prof.engine() == crate::store::Engine::Basalt {
            Command::new(root().join(prof.script_rel()))
                .env("CTX", ctx_size.to_string())
                .env("PORT", prof.port.to_string())
                .stdin(Stdio::null())
                .stdout(log)
                .stderr(log2)
                .process_group(0)
                .spawn()
                .map_err(|e| format!("couldn't start the model: {e}"))?
        } else {
            let bin_dir = root().join("llama.cpp").join("current");
            let local_bin = bin_dir.join("llama-server");
            let server_bin = if local_bin.is_file() {
                local_bin
            } else {
                PathBuf::from("llama-server")
            };
            let model_path = if PathBuf::from(&prof.model).is_absolute() {
                PathBuf::from(&prof.model)
            } else {
                models_dir().join(&prof.model)
            };
            let mut cmd = Command::new(&server_bin);
            if bin_dir.is_dir() {
                let ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
                let new_ld = if ld.is_empty() {
                    bin_dir.to_string_lossy().into_owned()
                } else {
                    format!("{}:{ld}", bin_dir.to_string_lossy())
                };
                cmd.env("LD_LIBRARY_PATH", new_ld);
            }
            let extra: Vec<&str> = prof.extra_args.split_whitespace().collect();
            let has_arg = |flag: &str| extra.contains(&flag);
            cmd.arg("-m")
                .arg(&model_path)
                .args(["-fa", "on", "-np", "1", "-c"])
                .arg(ctx_size.to_string())
                .args(["--jinja", "--host", "127.0.0.1", "--port"])
                .arg(prof.port.to_string());
            if !has_arg("-ngl")
                && !has_arg("--n-gpu-layers")
                && !has_arg("-fit")
                && !has_arg("--fit")
            {
                cmd.args(["-ngl", "99"]);
            }
            if !has_arg("-ctk") && !has_arg("--cache-type-k") {
                cmd.args(["-ctk", "q8_0"]);
            }
            if !has_arg("-ctv") && !has_arg("--cache-type-v") {
                cmd.args(["-ctv", "q4_0"]);
            }
            if !prof.mmproj.trim().is_empty() {
                let mp = if PathBuf::from(&prof.mmproj).is_absolute() {
                    PathBuf::from(&prof.mmproj)
                } else {
                    models_dir().join(&prof.mmproj)
                };
                if mp.is_file() {
                    cmd.arg("--mmproj").arg(mp).arg("--no-mmproj-offload");
                    if !has_arg("--image-min-tokens") {
                        cmd.args(["--image-min-tokens", "1024"]);
                    }
                }
            }
            for arg in extra {
                cmd.arg(arg);
            }
            cmd.stdin(Stdio::null())
                .stdout(log)
                .stderr(log2)
                .process_group(0)
                .spawn()
                .map_err(|e| format!("couldn't start llama-server: {e}"))?
        };
        *self.child.lock().unwrap() = Some(child);
        let mut i = self.info.lock().unwrap();
        i.status = Status::Loading;
        i.n_ctx = ctx_size;
        i.mtp = prof.use_script;
        Ok(())
    }

    pub fn stop(&self) {
        let prof = self.profile.lock().unwrap().clone();
        if prof.is_remote {
            return;
        }
        // Prefer the running server process; fall back to the child we spawned
        // (covers the brief window where the launcher exists but isn't detected yet).
        let mut group_kill = false;
        let pid = match find_pid(prof.port, &prof.model) {
            Some(p) => Some(p),
            None => {
                let mut guard = self.child.lock().unwrap();
                let mut pid = None;
                let mut done = false;
                if let Some(c) = guard.as_mut() {
                    match c.try_wait() {
                        Ok(None) => pid = Some(c.id() as i32),
                        Ok(Some(_)) => done = true,
                        Err(_) => {}
                    }
                }
                if done {
                    *guard = None;
                }
                if pid.is_some() {
                    group_kill = true;
                }
                pid
            }
        };
        if let Some(pid) = pid {
            let target = if group_kill { -pid } else { pid };
            unsafe { libc::kill(target, libc::SIGINT) };
            *self.stopping.lock().unwrap() = Some(Instant::now());
            self.info.lock().unwrap().status = Status::Stopping;
        }
    }
}

fn poll(
    info: &Mutex<Info>,
    profile: &Mutex<ModelProfile>,
    child: &Mutex<Option<std::process::Child>>,
    stopping: &Mutex<Option<Instant>>,
) {
    let prof = profile.lock().unwrap().clone();
    let v = vram();
    if prof.is_remote {
        let mut i = info.lock().unwrap();
        i.status = Status::Ready;
        i.n_ctx = prof.default_ctx.max(4096);
        i.mtp = false;
        i.vram = v;
        return;
    }

    let mut crashed = false;
    let mut guard = child.lock().unwrap();
    if let Some(Ok(Some(st))) = guard.as_mut().map(|c| c.try_wait()) {
        crashed = !st.success() && stopping.lock().unwrap().is_none() && st.code().is_some();
        *guard = None;
    }
    let child_alive = guard.is_some();
    drop(guard);
    let pid = find_pid(prof.port, &prof.model);
    let since_stop = *stopping.lock().unwrap();
    let status = match (pid, since_stop) {
        (None, _) => {
            let was_stopping = since_stop.is_some();
            *stopping.lock().unwrap() = None;
            if child_alive && !crashed && !was_stopping {
                // Our spawned launcher is alive but hasn't appeared in /proc yet —
                // keep showing Loading instead of flickering back to Stopped.
                Status::Loading
            } else {
                let prev = info.lock().unwrap().status;
                if crashed || prev == Status::Crashed {
                    Status::Crashed
                } else {
                    Status::Stopped
                }
            }
        }
        (Some(pid), Some(t)) => {
            if t.elapsed() > Duration::from_secs(10) {
                unsafe { libc::kill(pid, libc::SIGKILL) };
            }
            Status::Stopping
        }
        (Some(_), None) => match http_get(prof.port, "/health") {
            Some((200, ref body)) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
                    if v.get("loaded").and_then(|b| b.as_bool()) == Some(false) {
                        Status::Loading
                    } else {
                        Status::Ready
                    }
                } else {
                    Status::Ready
                }
            }
            _ => Status::Loading,
        },
    };
    let mut n_ctx = None;
    let mut mtp = None;
    if status == Status::Ready && info.lock().unwrap().status != Status::Ready {
        if let Some((200, body)) = http_get(prof.port, "/health")
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&body)
        {
            if let Some(mc) = v["max_context"].as_u64() {
                n_ctx = Some(mc);
            }
            if v["service"].as_str() == Some("basalt") {
                mtp = Some(true);
            }
        }
        if n_ctx.is_none()
            && let Some((200, body)) = http_get(prof.port, "/props")
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&body)
        {
            n_ctx = v["default_generation_settings"]["n_ctx"].as_u64();
        }
        if mtp.is_none()
            && let Some(pid) = pid
            && let Ok(cmd) = std::fs::read(format!("/proc/{pid}/cmdline"))
        {
            mtp = Some(cmd.windows(9).any(|w| w == b"draft-mtp"));
        }
    }
    let mut i = info.lock().unwrap();
    i.status = status;
    i.vram = v;
    if let Some(n) = n_ctx {
        i.n_ctx = n;
    }
    if let Some(m) = mtp {
        i.mtp = m;
    }
}

/// PIDs of running processes whose cmdline contains `needle` (used to detect OpenCode etc.).
pub fn pids_matching(needle: &str) -> Vec<i32> {
    let needle_b = needle.as_bytes();
    let my_pid = std::process::id() as i32;
    let mut pids = Vec::new();
    for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) else {
            continue;
        };
        if pid == my_pid {
            continue;
        }
        let Ok(cmd) = std::fs::read(e.path().join("cmdline")) else {
            continue;
        };
        if cmd.windows(needle_b.len()).any(|w| w == needle_b) {
            pids.push(pid);
        }
    }
    pids
}

pub fn tail_log(max_lines: usize) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(log_file()) else {
        return String::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(40_000);
    let _ = f.seek(SeekFrom::Start(start));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    let mut s = String::from_utf8_lossy(&buf).into_owned();
    if start > 0
        && let Some(nl) = s.find('\n')
    {
        s = s[nl + 1..].to_string();
    }
    let lines: Vec<&str> = s.lines().collect();
    lines[lines.len().saturating_sub(max_lines)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_version_basalt_prints() {
        assert_eq!(
            parse_basalt_version("v0.11.0 (14a54d7236)\n"),
            Some((0, 11, 0))
        );
        assert_eq!(parse_basalt_version("0.10.2"), Some((0, 10, 2)));
        assert_eq!(parse_basalt_version("v0.11"), Some((0, 11, 0)));
        assert_eq!(parse_basalt_version("garbage"), None);
        assert_eq!(parse_basalt_version(""), None);
    }

    #[test]
    fn the_minimum_engine_is_the_first_with_dense_stq() {
        assert_eq!(BASALT_MIN, (0, 11, 0));
        assert!((0, 10, 0) < BASALT_MIN);
        assert!((0, 11, 0) >= BASALT_MIN);
        assert!((1, 0, 0) >= BASALT_MIN);
    }
}
