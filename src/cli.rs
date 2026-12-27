//! Command-line front-end: start/stop/status/ctx/log/opencode/setup/doctor.
use clap::{Parser, Subcommand};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::server::{self, Server, Status};
use crate::setup;
use crate::store::{self, Settings};

#[derive(Parser)]
#[command(
    name = "qbot",
    version,
    about = "Terminal control for local model servers (Basalt and glimmer-exl3-cpp)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the local model server
    Start {
        /// Context size: 128k, 192k, 256k or a raw token count
        #[arg(long)]
        ctx: Option<String>,
        /// Wait until the model is ready before exiting
        #[arg(short, long)]
        wait: bool,
    },
    /// Stop the local model server
    Stop,
    /// Show server status (live with --watch)
    Status {
        /// Refresh every 1.5 s until Ctrl-C
        #[arg(short, long)]
        watch: bool,
    },
    /// Change the context size (128k / 192k / 256k)
    Ctx {
        size: String,
        /// Restart the model so the new context takes effect now
        #[arg(short, long)]
        restart: bool,
    },
    /// Show or set the Muse Glimmer preset (auto / fast / low / safe)
    Preset {
        /// New preset; omit to show the saved one and what the next start resolves to
        preset: Option<String>,
        /// Restart the model onto the new preset now
        #[arg(short, long)]
        restart: bool,
    },
    /// Set the idle auto-unload timeout (minutes, or off)
    Idle { mins: String },
    /// Turn auto-start (start the model before OpenCode) on or off
    Autostart { state: String },
    /// Tail the server log
    Log {
        /// Keep following the log
        #[arg(short, long)]
        follow: bool,
        #[arg(long, default_value_t = 50)]
        lines: usize,
    },
    /// Open OpenCode in a project folder (starts the model first if needed)
    Opencode { dir: Option<String> },
    /// List saved model profiles
    Profiles,
    /// Switch the active model profile
    Use {
        name: String,
        /// Restart the model onto the new profile now
        #[arg(short, long)]
        restart: bool,
    },
    /// Run the one-click installer (Qwen4 on Basalt, Muse Glimmer on glimmer-exl3-cpp, OpenCode)
    Setup {
        #[arg(long)]
        ctx: Option<String>,
        /// qwen4, muse or all (default: qwen4)
        #[arg(long, value_name = "MODEL")]
        model: Vec<String>,
        /// Say what would be installed, change nothing
        #[arg(long)]
        dry_run: bool,
        /// Build glimmer-exl3-cpp (or install Basalt for Qwen4) only, no model download
        #[arg(long)]
        engine_only: bool,
        /// Muse Glimmer's preset: automatic (default), fast, low or safe
        #[arg(long, value_name = "PRESET")]
        preset: Option<String>,
        /// Don't ask, install everything including OpenCode
        #[arg(long)]
        yes: bool,
    },
    /// Uninstall installed models (weights, engines, partial downloads, profiles and caches)
    Uninstall {
        /// qwen4, muse or all (default: ask, or all with --all)
        models: Vec<String>,
        /// Remove every model qbot installed
        #[arg(long)]
        all: bool,
        /// Also clear the shared uv/pip caches
        #[arg(long)]
        cache_all: bool,
        /// Also remove the shared Basalt engine (only when no model is left)
        #[arg(long)]
        engine: bool,
        /// Show what would be removed, change nothing
        #[arg(long)]
        dry_run: bool,
        /// Don't ask for confirmation
        #[arg(long)]
        yes: bool,
    },
    /// Check hardware and install state
    Doctor,
}

fn parse_ctx(s: &str) -> Option<u64> {
    let low = s.trim().to_lowercase();
    match low.as_str() {
        "32k" => Some(32768),
        "64k" => Some(65536),
        "128k" => Some(131072),
        "192k" => Some(196608),
        "256k" => Some(262144),
        _ => low.parse::<u64>().ok(),
    }
}

/// Human uptime for a duration: `45s`, `12m`, `1h12m`.
pub fn fmt_uptime(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m", secs / 60)
    } else {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    }
}

fn parse_preset_name(s: &str) -> Option<crate::muse::Preset> {
    match s.trim().to_lowercase().as_str() {
        "auto" | "automatic" => Some(crate::muse::Preset::Auto),
        "fast" => Some(crate::muse::Preset::Fast),
        "low" => Some(crate::muse::Preset::Low),
        "safe" => Some(crate::muse::Preset::Safe),
        _ => None,
    }
}

pub fn ctx_label(n: u64) -> &'static str {
    server::CTX_CHOICES
        .iter()
        .chain(crate::muse::CTX_CHOICES.iter())
        .find(|c| c.0 == n)
        .map(|c| c.1)
        .unwrap_or("custom")
}

pub fn status_line(info: &server::Info, prof: &store::ModelProfile) -> String {
    if prof.is_remote {
        let mut s = format!(
            "● Ready · remote · {}",
            store::fmt_k(prof.default_ctx.max(4096))
        );
        if let Some((used, total)) = info.ram {
            s.push_str(&format!(
                " · RAM {:.1}/{:.1} GB",
                used as f64 / 1024.0,
                total as f64 / 1024.0
            ));
        }
        return s;
    }
    let engine = if prof.is_glimmer() {
        "Glimmer"
    } else {
        "Basalt"
    };
    let mut s = match info.status {
        Status::Ready if info.mtp && prof.is_glimmer() => format!("● Ready · {engine} · drafter"),
        Status::Ready if info.mtp => format!("● Ready · {engine} · DFlash 2"),
        other => format!("● {} · {engine}", other.label()),
    };
    s.push_str(&format!(" · {} ctx", store::fmt_k(info.n_ctx.max(1))));
    if prof.is_glimmer() {
        // The preset this start resolved to; fall back to what the next start would pick.
        let resolved = info.preset.or_else(|| {
            crate::muse::choose(
                crate::muse::Preset::parse(&prof.preset),
                crate::muse::free_vram_mib(),
            )
            .ok()
        });
        if let Some(p) = resolved {
            s.push_str(&format!(" · {}", p.name()));
        }
    }
    if let Some(started) = info.started_at {
        s.push_str(&format!(" · up {}", fmt_uptime(started.elapsed())));
    }
    if let Some((used, total)) = info.vram {
        s.push_str(&format!(
            " · VRAM {:.1}/{:.1} GB",
            used as f64 / 1024.0,
            total as f64 / 1024.0
        ));
    }
    if let Some((used, total)) = info.ram {
        s.push_str(&format!(
            " · RAM {:.1}/{:.1} GB",
            used as f64 / 1024.0,
            total as f64 / 1024.0
        ));
        if let Some(m) = info.model_ram {
            s.push_str(&format!(" · model {:.1} GB", m as f64 / 1024.0));
        }
    }
    s
}

fn wait_ready(server: &Server, timeout: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < timeout {
        match server.info().status {
            Status::Ready => return true,
            Status::Crashed => return false,
            _ => {
                print!(".");
                use std::io::Write;
                let _ = std::io::stdout().flush();
                std::thread::sleep(Duration::from_millis(700));
            }
        }
    }
    false
}

/// Merge the active model's provider into ~/.config/opencode/opencode.json and run OpenCode in `dir`.
pub fn open_opencode_dir(dir: &str) -> Result<(), String> {
    let path = Path::new(dir);
    if !path.is_dir() {
        return Err(format!("{dir}: not a folder"));
    }
    let s = Settings::load();
    let prof = s.profile().clone();
    setup::merge_opencode_for(&prof, s.ctx);
    let api_key = setup::opencode_key(&prof);

    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let bin = if home.join(".local/bin/opencode").is_file() {
        home.join(".local/bin/opencode")
    } else if home.join(".opencode/bin/opencode").is_file() {
        home.join(".opencode/bin/opencode")
    } else {
        PathBuf::from("opencode")
    };
    let dir = std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| dir.to_string());
    let st = std::process::Command::new(bin)
        .current_dir(&dir)
        .env("OPENAI_API_KEY", api_key)
        .status()
        .map_err(|e| format!("Couldn't launch OpenCode: {e}"))?;
    let _ = st;

    let mut s = Settings::load();
    s.recent.retain(|r| r != &dir);
    s.recent.insert(0, dir);
    s.recent.truncate(8);
    s.save();
    Ok(())
}

pub fn run(args: Vec<String>) -> i32 {
    let cli = Cli::parse_from(std::iter::once("qbot".to_string()).chain(args));
    match cli.cmd {
        Cmd::Start { ctx, wait } => cmd_start(ctx, wait),
        Cmd::Stop => cmd_stop(),
        Cmd::Status { watch } => cmd_status(watch),
        Cmd::Ctx { size, restart } => cmd_ctx(&size, restart),
        Cmd::Preset { preset, restart } => cmd_preset(preset, restart),
        Cmd::Idle { mins } => cmd_idle(&mins),
        Cmd::Autostart { state } => cmd_autostart(&state),
        Cmd::Log { follow, lines } => cmd_log(follow, lines),
        Cmd::Opencode { dir } => cmd_opencode(dir),
        Cmd::Profiles => cmd_profiles(),
        Cmd::Use { name, restart } => cmd_use(&name, restart),
        Cmd::Setup {
            ctx,
            model,
            dry_run,
            engine_only,
            preset,
            yes,
        } => cmd_setup(ctx, model, dry_run, engine_only, preset, yes),
        Cmd::Uninstall {
            models,
            all,
            cache_all,
            engine,
            dry_run,
            yes,
        } => cmd_uninstall(models, all, cache_all, engine, dry_run, yes),
        Cmd::Doctor => cmd_doctor(),
    }
}

fn cmd_start(ctx: Option<String>, wait: bool) -> i32 {
    let s = Settings::load();
    if !s.has_models() {
        eprintln!("No model installed. Run `qbot setup --model qwen4` or `--model muse` first.");
        return 1;
    }
    let prof = s.profile();
    if prof.is_remote {
        println!("Active profile is remote — nothing to start.");
        return 0;
    }
    let kind = crate::models::kind_of(&prof);
    let requested = ctx
        .as_deref()
        .and_then(parse_ctx)
        .unwrap_or(crate::models::clamp_ctx(kind, s.ctx));
    let size = crate::models::clamp_ctx(kind, requested);
    if size != requested {
        println!(
            "{} tops out at {} ctx — starting with that.",
            prof.name,
            ctx_label(crate::models::max_ctx(kind))
        );
    }
    if let Some(pid) = server::find_pid(prof.port, &prof.model) {
        println!("Model is already running (pid {pid}).");
        return 0;
    }
    let server = Server::new(prof, size);
    if let Err(e) = server.start(size) {
        eprintln!("error: {e}");
        return 1;
    }
    println!("Starting model ({} ctx)…", ctx_label(size));
    if wait {
        if wait_ready(&server, Duration::from_secs(600)) {
            println!("\n{}", status_line(&server.info(), &s.profile()));
            0
        } else {
            println!("\nnot ready in time — check `qbot log`");
            1
        }
    } else {
        0
    }
}

fn cmd_stop() -> i32 {
    let s = Settings::load();
    let prof = s.profile().clone();
    if prof.is_remote {
        println!("Active profile is remote — nothing to stop.");
        return 0;
    }
    let server = Server::new(prof.clone(), s.ctx);
    server.stop();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(15) {
        if server::find_pid(prof.port, &prof.model).is_none() {
            println!("Stopped.");
            return 0;
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    println!("Still stopping…");
    0
}

fn cmd_status(watch: bool) -> i32 {
    let s = Settings::load();
    if !s.has_models() {
        println!("● no model installed · run `qbot setup --model qwen4|muse`");
        return 1;
    }
    let prof = s.profile();
    let server = Server::new(prof.clone(), s.ctx);
    let tty = std::io::stdout().is_terminal();
    loop {
        let line = status_line(&server.info(), &prof);
        if tty {
            print!("\x1b[K\r{line}");
        } else {
            println!("{line}");
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        if !watch {
            return 0;
        }
        std::thread::sleep(Duration::from_millis(1500));
    }
}

fn cmd_ctx(size: &str, restart: bool) -> i32 {
    let Some(n) = parse_ctx(size) else {
        eprintln!("error: use 32k, 64k, 128k, 192k, 256k or a raw token count");
        return 1;
    };
    let mut s = Settings::load();
    let kind = crate::models::kind_of(&s.profile());
    let n = crate::models::clamp_ctx(kind, n);
    s.ctx = n;
    s.save();
    println!("Context set to {}.", ctx_label(n));
    let prof = s.profile().clone();
    if !prof.is_remote && restart && server::find_pid(prof.port, &prof.model).is_some() {
        let server = Server::new(prof.clone(), n);
        server.stop();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(15)
            && server::find_pid(prof.port, &prof.model).is_some()
        {
            std::thread::sleep(Duration::from_millis(300));
        }
        if !server::wait_port_free(prof.port, Duration::from_secs(10)) {
            eprintln!("error: port {} is still in use", prof.port);
            return 1;
        }
        if let Err(e) = server.start(n) {
            eprintln!("error restarting: {e}");
            return 1;
        }
        println!("Restarting with new context…");
        if wait_ready(&server, Duration::from_secs(600)) {
            println!("{}", status_line(&server.info(), &prof));
        }
    }
    0
}

fn cmd_preset(preset: Option<String>, restart: bool) -> i32 {
    let mut s = Settings::load();
    if !s.has_models() {
        eprintln!("No model installed. Run `qbot setup --model muse` first.");
        return 1;
    }
    let prof = s.profile();
    if !prof.is_glimmer() {
        eprintln!(
            "error: preset is for Muse Glimmer only — active profile is {}",
            prof.name
        );
        return 1;
    }
    if let Some(name) = preset {
        let Some(new_pick) = parse_preset_name(&name) else {
            eprintln!("error: use auto, fast, low or safe");
            return 2;
        };
        if let Some(profile) = s.profiles.get_mut(s.active_profile) {
            profile.preset = new_pick.key().into();
        } else {
            return 1;
        }
        s.save();
        println!("Preset set to {}.", new_pick.name());
    }
    let pick = crate::muse::Preset::parse(&s.profile().preset);
    println!("Saved preset: {}", pick.name());
    let free = crate::muse::free_vram_mib();
    match crate::muse::choose(pick, free) {
        Ok(r) => {
            let free_text = free
                .map(|f| format!(" · {:.1} GB free", f as f64 / 1024.0))
                .unwrap_or_default();
            println!("Next start: {} · {}{free_text}", r.name(), r.summary());
        }
        Err(e) => println!("Next start: {e}"),
    }
    if restart && server::find_pid(prof.port, &prof.model).is_some() {
        let prof = s.profile().clone();
        let server = Server::new(prof.clone(), s.ctx);
        server.stop();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(15)
            && server::find_pid(prof.port, &prof.model).is_some()
        {
            std::thread::sleep(Duration::from_millis(300));
        }
        if !server::wait_port_free(prof.port, Duration::from_secs(10)) {
            eprintln!("error: port {} is still in use", prof.port);
            return 1;
        }
        if let Err(e) = server.start(s.ctx) {
            eprintln!("error restarting: {e}");
            return 1;
        }
        println!("Restarting…");
        if wait_ready(&server, Duration::from_secs(600)) {
            println!("{}", status_line(&server.info(), &prof));
        }
    }
    0
}

fn cmd_idle(mins: &str) -> i32 {
    let n = match mins.trim().to_lowercase().as_str() {
        "off" | "0" => 0,
        _ => match mins.trim().parse::<u32>() {
            Ok(n) => n,
            Err(_) => {
                eprintln!("error: use a number of minutes, or off");
                return 2;
            }
        },
    };
    let mut s = Settings::load();
    s.idle_unload_mins = n;
    s.save();
    let label = if n == 0 {
        "off".to_string()
    } else {
        format!("{n} min")
    };
    println!("Idle unload set to {label}.");
    0
}

fn cmd_autostart(state: &str) -> i32 {
    let on = match state.trim().to_lowercase().as_str() {
        "on" | "true" | "yes" => true,
        "off" | "false" | "no" => false,
        _ => {
            eprintln!("error: use on or off");
            return 2;
        }
    };
    let mut s = Settings::load();
    s.auto_start = on;
    s.save();
    println!("Auto-start {}.", if on { "on" } else { "off" });
    0
}

fn cmd_log(follow: bool, lines: usize) -> i32 {
    print!("{}", server::tail_log(lines));
    if !follow {
        return 0;
    }
    use std::io::{Read, Seek, SeekFrom};
    let path = server::log_file();
    let mut pos = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let Ok(mut f) = std::fs::File::open(&path) else {
            continue;
        };
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < pos {
            pos = 0;
        }
        if len == pos {
            continue;
        }
        if f.seek(SeekFrom::Start(pos)).is_err() {
            continue;
        }
        pos = len;
        let mut buf = Vec::new();
        if f.read_to_end(&mut buf).is_ok() {
            use std::io::Write;
            let _ = std::io::stdout().write_all(&buf);
            let _ = std::io::stdout().flush();
        }
    }
}

fn cmd_opencode(dir: Option<String>) -> i32 {
    let dir = dir.unwrap_or_else(|| {
        std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".into())
    });
    let s = Settings::load();
    let prof = s.profile().clone();
    if !prof.is_remote {
        let server = Server::new(prof.clone(), s.ctx);
        match server.info().status {
            Status::Ready => {}
            Status::Stopped | Status::Crashed if s.auto_start => {
                println!("Starting model before OpenCode…");
                if let Err(e) = server.start(s.ctx) {
                    eprintln!("error: {e}");
                    return 1;
                }
                if !wait_ready(&server, Duration::from_secs(600)) {
                    eprintln!("model not ready in time");
                    return 1;
                }
            }
            _ => println!("Model is loading — OpenCode will connect when ready."),
        }
    }
    match open_opencode_dir(&dir) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn cmd_profiles() -> i32 {
    let s = Settings::load();
    if s.profiles.is_empty() {
        println!("No profiles saved.");
        return 1;
    }
    for (i, p) in s.profiles.iter().enumerate() {
        let mark = if i == s.active_profile { "*" } else { " " };
        let end = if p.is_remote {
            "remote".to_string()
        } else {
            format!(":{}", p.port)
        };
        let preset = if p.is_glimmer() {
            let pick = crate::muse::Preset::parse(&p.preset);
            match crate::muse::choose(pick, crate::muse::free_vram_mib()) {
                Ok(r) if pick == crate::muse::Preset::Auto && r != pick => {
                    format!(" · Automatic → {}", r.name())
                }
                _ => format!(" · {}", pick.name()),
            }
        } else {
            String::new()
        };
        println!("{mark} [{i}] {}  ({end}{preset})", p.name);
    }
    0
}

fn cmd_use(name: &str, restart: bool) -> i32 {
    let mut s = Settings::load();
    let idx = match name.parse::<usize>() {
        Ok(i) if i < s.profiles.len() => i,
        _ => s
            .profiles
            .iter()
            .position(|p| p.name.eq_ignore_ascii_case(name))
            .unwrap_or(usize::MAX),
    };
    if idx == usize::MAX {
        eprintln!("error: no profile named '{name}' — see `qbot profiles`");
        return 1;
    }
    s.active_profile = idx;
    s.save();
    let prof = s.profile().clone();
    println!("Active profile: {}.", prof.name);
    if restart && !prof.is_remote && server::find_pid(prof.port, &prof.model).is_some() {
        let server = Server::new(prof.clone(), s.ctx);
        server.stop();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(15)
            && server::find_pid(prof.port, &prof.model).is_some()
        {
            std::thread::sleep(Duration::from_millis(300));
        }
        if !server::wait_port_free(prof.port, Duration::from_secs(10)) {
            eprintln!("error: port {} is still in use", prof.port);
            return 1;
        }
        if let Err(e) = server.start(s.ctx) {
            eprintln!("error restarting: {e}");
            return 1;
        }
        if wait_ready(&server, Duration::from_secs(600)) {
            println!("{}", status_line(&server.info(), &prof));
        }
    }
    0
}

struct PrintProgress;
impl setup::Progress for PrintProgress {
    fn log(&mut self, msg: String) {
        println!("{msg}");
    }
    fn step(&mut self, msg: String) {
        println!("\n== {msg}");
    }
    fn progress(&mut self, frac: f32, detail: String) {
        println!("{:>3.0}%  {detail}", frac * 100.0);
    }
}

fn cmd_setup(
    ctx: Option<String>,
    model: Vec<String>,
    dry_run: bool,
    engine_only: bool,
    preset: Option<String>,
    yes: bool,
) -> i32 {
    let preset = preset
        .as_deref()
        .map(crate::muse::Preset::parse)
        .unwrap_or_default();
    let ctx_size = ctx.as_deref().and_then(parse_ctx).unwrap_or_else(|| {
        match server::detect_gpu_full().map(|g| g.1) {
            Some(vram) if vram >= 15_000 => 131072,
            Some(vram) if vram >= 11_000 => 65536,
            _ => 32768,
        }
    });
    let kinds = if engine_only {
        vec![crate::models::ModelKind::Muse]
    } else if model.is_empty() {
        vec![crate::models::ModelKind::Qwen4]
    } else {
        match crate::models::parse_list(&model) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("error: {e}");
                return 2;
            }
        }
    };
    if engine_only {
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        return match crate::muse::install_engine_only(&cancel, &mut PrintProgress) {
            Ok(()) => {
                println!(
                    "\nglimmer-exl3-cpp is ready. Run `qbot setup --model muse` to fetch the EXL3 pack."
                );
                0
            }
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        };
    }
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opts = setup::SetupOptions {
        models: kinds,
        ctx_size,
        ram_gb: setup::total_ram_gb(),
        install_opencode: yes,
        preset,
        dry_run,
    };
    match setup::run_setup(&cancel, &opts, &mut PrintProgress) {
        Ok(_) => {
            if dry_run {
                println!("\nDry run complete; nothing was changed.");
            } else {
                println!("\nSetup complete.");
            }
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn ask(prompt: &str) -> Option<String> {
    use std::io::Write;
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).ok()? == 0 {
        return None;
    }
    Some(line.trim().to_string())
}

fn cmd_uninstall(
    models: Vec<String>,
    all: bool,
    cache_all: bool,
    engine: bool,
    dry_run: bool,
    yes: bool,
) -> i32 {
    use crate::models::ModelKind;
    let installed = crate::models::installed_all();
    let mut kinds = if all {
        installed.clone()
    } else if models.is_empty() {
        if installed.is_empty() && !engine {
            println!("Nothing is installed.");
            return 0;
        }
        if installed.is_empty() {
            Vec::new()
        } else if !std::io::stdin().is_terminal() {
            eprintln!("error: choose what to remove: qbot uninstall qwen4|muse|all");
            return 2;
        } else {
            println!("Installed:");
            for (i, k) in installed.iter().enumerate() {
                println!(
                    " {}) {} · {}",
                    i + 1,
                    k.label(),
                    crate::models::human_bytes(k.installed_bytes())
                );
            }
            let answer = ask("Remove which? (numbers, commas, or all): ").unwrap_or_default();
            if answer.eq_ignore_ascii_case("all") {
                installed.clone()
            } else {
                match crate::models::parse_list(std::slice::from_ref(&answer)) {
                    Ok(k) => k,
                    Err(_) => {
                        let mut picked = Vec::new();
                        for part in answer.split(',') {
                            if let Ok(i) = part.trim().parse::<usize>()
                                && let Some(k) = installed.get(i.saturating_sub(1))
                            {
                                picked.push(*k);
                            }
                        }
                        picked
                    }
                }
            }
        }
    } else {
        match crate::models::parse_list(&models) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("error: {e}");
                return 2;
            }
        }
    };
    kinds.retain(|k| k.has_files());
    if kinds.is_empty() && !engine {
        println!("Nothing to remove.");
        return 0;
    }

    let manifest = crate::uninstall::manifest(&kinds, cache_all, engine);
    let total: u64 = manifest.iter().map(|(_, _, b)| b).sum();
    println!("Will remove:");
    for (kind, path, bytes) in &manifest {
        println!(
            "  {:<20} {:>10}  {}",
            kind,
            crate::models::human_bytes(*bytes),
            path.display()
        );
    }
    println!("Total: {}", crate::models::human_bytes(total));
    if let Some(note) = crate::uninstall::engine_keep_note(&kinds, engine) {
        println!("{note}");
    }
    if manifest.is_empty() {
        println!("Nothing to remove.");
        return 0;
    }
    if cache_all {
        println!("Shared caches (~/.cache/uv, ~/.cache/pip) are included.");
    }
    if dry_run {
        println!("\nDry run: nothing was deleted.");
        return 0;
    }
    if !yes && std::io::stdin().is_terminal() {
        let answer = ask("Delete all of this? Type 'yes' to continue: ").unwrap_or_default();
        if answer != "yes" {
            println!("Nothing was deleted.");
            return 0;
        }
    } else if !yes {
        eprintln!("error: --yes is needed when not run from a terminal");
        return 2;
    }
    let mut p = PrintProgress;
    match crate::uninstall::run(&kinds, cache_all, engine, &mut p) {
        Ok(()) => {
            println!("\nUninstalled.");
            let kinds_now: Vec<ModelKind> = ModelKind::ALL
                .into_iter()
                .filter(|k| k.installed())
                .collect();
            if kinds_now.is_empty() {
                if !engine && store::root().join("basalt").exists() {
                    println!(
                        "The Basalt engine is still installed; `qbot uninstall --engine` removes it."
                    );
                }
                println!(
                    "No models are installed. Run `qbot setup --model muse` or `--model qwen4` when you want one."
                );
            }
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn ple_io_mode() -> String {
    let Ok(script) = std::fs::read_to_string(store::root().join("start-server.sh")) else {
        return "unknown".into();
    };
    let flat = script.split_whitespace().collect::<Vec<_>>().join(" ");
    let word = |i: usize| {
        flat[i..]
            .split(|c: char| c == '"' || c == '}' || c.is_whitespace())
            .find(|w| !w.is_empty())
            .unwrap_or("direct")
            .to_string()
    };
    if let Some(i) = flat.find("PLE_IO:-") {
        return word(i + 8);
    }
    if let Some(i) = flat.find("--ple-io ") {
        return word(i + 9);
    }
    "unknown".into()
}

/// The launcher's cap on page-locked experts in RAM, or `auto` when Basalt picks the size.
fn resident_cap() -> String {
    std::fs::read_to_string(store::root().join("start-server.sh"))
        .ok()
        .and_then(|s| {
            let i = s.find("RESIDENT_BUDGET_GIB:-")?;
            s[i..]
                .strip_prefix("RESIDENT_BUDGET_GIB:-")?
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .filter(|d| !d.is_empty())
                .map(|d| format!("{d} GiB"))
        })
        .unwrap_or_else(|| "auto".into())
}

fn cmd_doctor() -> i32 {
    let mut ok = true;
    let mut row = |name: &str, good: bool, detail: String| {
        if !good {
            ok = false;
        }
        println!(
            "{:<14} {}  {detail}",
            name,
            if good { "ok " } else { "MISSING" }
        );
    };
    let info = |name: &str, good: bool, detail: String| {
        println!("{:<14} {}  {detail}", name, if good { "ok " } else { "--" });
    };
    match server::detect_gpu_full() {
        Some((name, mib, cap)) => {
            let bw = setup::is_blackwell(&cap, &name);
            row(
                "GPU",
                bw,
                format!(
                    "{name} · {:.1} GB · sm_{}",
                    mib as f64 / 1024.0,
                    cap.replace('.', "")
                ),
            );
        }
        None => row("GPU", false, "no NVIDIA GPU detected".into()),
    }
    row(
        "RAM",
        setup::total_ram_gb() >= 16,
        format!("{} GB", setup::total_ram_gb()),
    );
    let ple = ple_io_mode();
    row(
        "n-gram I/O",
        ple != "ram" || setup::total_ram_gb() >= 64,
        format!(
            "{ple} · resident experts {} · {} GB RAM",
            resident_cap(),
            setup::total_ram_gb()
        ),
    );
    row(
        "Basalt engine",
        server::basalt_ready(),
        format!(
            "{} ({} or newer needed for both packs)",
            server::basalt_version_label(),
            server::basalt_min_label()
        ),
    );
    row(
        "OpenCode",
        setup::has_opencode(),
        "coding agent (optional for the CLI)".into(),
    );

    let qwen = setup::has_cublas13() && server::basalt_ready() && setup::has_basalt_model();
    info(
        "Qwen4",
        qwen,
        if qwen {
            "Basalt, cuBLAS 13 and the model are ready".into()
        } else if setup::has_basalt_model() && !server::basalt_ready() {
            format!(
                "the engine is {}; {} or newer is needed: qbot setup --model qwen4",
                server::basalt_version_label(),
                server::basalt_min_label()
            )
        } else {
            "not installed: qbot setup --model qwen4".into()
        },
    );
    info(
        "  cuBLAS 13",
        setup::has_cublas13(),
        "~/local-llm/basalt/lib".into(),
    );
    info(
        "  model",
        setup::has_basalt_model(),
        "Qwen4-35B-A3B-Unbound-NVFP4".into(),
    );

    let lacks = crate::muse::missing(&crate::muse::folder());
    let muse = lacks.is_empty();
    info(
        "Muse Glimmer",
        muse,
        if muse {
            format!("~/local-llm/{}", crate::muse::FOLDER)
        } else if crate::muse::folder().exists() {
            crate::muse::missing_words(&lacks)
        } else {
            "not installed: qbot setup --model muse".into()
        },
    );
    let prof = Settings::load().profile();
    if prof.is_glimmer() {
        let pick = crate::muse::Preset::parse(&prof.preset);
        info(
            "  preset",
            true,
            match crate::muse::choose(pick, crate::muse::free_vram_mib()) {
                Ok(r) => format!("{} → {} ({})", pick.name(), r.name(), r.summary()),
                Err(e) => format!("{} → {e}", pick.name()),
            },
        );
    } else {
        info("  preset", true, "n/a (Glimmer only)".into());
    }
    for check in crate::muse::checks() {
        // The GPU and the Basalt engine are already reported above (Qwen4's rows).
        if matches!(check.name, "GPU" | "Basalt engine" | "CUDA 13 cuBLAS") {
            continue;
        }
        let label = format!("  {}", check.name);
        info(&label, check.ok, check.detail);
    }

    let any_files =
        crate::models::ModelKind::ALL.iter().any(|k| k.has_files()) || setup::has_basalt_model();
    if ok && (qwen || muse) {
        println!("\nAll good.");
        0
    } else if !any_files {
        println!("\nNo model is installed. Run `qbot setup --model qwen4` or `--model muse`.");
        1
    } else if !ok {
        println!("\nFix the rows marked MISSING above.");
        1
    } else {
        println!("\nAll good.");
        0
    }
}

use std::sync::Arc;
