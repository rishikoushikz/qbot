//! Command-line front-end: start/stop/status/ctx/log/opencode/setup/doctor.
use clap::{Parser, Subcommand};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::server::{self, Server, Status};
use crate::setup;
use crate::store::{self, Settings};

#[derive(Parser)]
#[command(name = "llm-panel", version, about = "Terminal control for the local Basalt model server")]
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
    /// Tail the server log
    Log {
        /// Keep following the log
        #[arg(short, long)]
        follow: bool,
        #[arg(long, default_value_t = 50)]
        lines: usize,
    },
    /// Open OpenCode in a project folder (starts the model first if needed)
    Opencode {
        dir: Option<String>,
    },
    /// List saved model profiles
    Profiles,
    /// Switch the active model profile
    Use {
        name: String,
        /// Restart the model onto the new profile now
        #[arg(short, long)]
        restart: bool,
    },
    /// Run the one-click installer (Basalt, cuBLAS, model, OpenCode)
    Setup {
        #[arg(long)]
        ctx: Option<String>,
        /// Don't ask, install everything including OpenCode
        #[arg(long)]
        yes: bool,
    },
    /// Check hardware and install state
    Doctor,
}

fn parse_ctx(s: &str) -> Option<u64> {
    let low = s.trim().to_lowercase();
    match low.as_str() {
        "128k" => Some(131072),
        "192k" => Some(196608),
        "256k" => Some(262144),
        _ => low.parse::<u64>().ok(),
    }
}

pub fn ctx_label(n: u64) -> &'static str {
    server::CTX_CHOICES
        .iter()
        .find(|c| c.0 == n)
        .map(|c| c.1)
        .unwrap_or("custom")
}

pub fn status_line(info: &server::Info, prof: &store::ModelProfile) -> String {
    if prof.is_remote {
        return format!("● Ready · remote · {}", store::fmt_k(prof.default_ctx.max(4096)));
    }
    let mut s = match info.status {
        Status::Ready if info.mtp => "● Ready · Basalt · DFlash 2".to_string(),
        other => format!("● {} · Basalt", other.label()),
    };
    s.push_str(&format!(" · {} ctx", store::fmt_k(info.n_ctx.max(1))));
    if let Some((used, total)) = info.vram {
        s.push_str(&format!(" · VRAM {:.1}/{:.1} GB", used as f64 / 1024.0, total as f64 / 1024.0));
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

/// Merge the Basalt provider into ~/.config/opencode/opencode.json and run OpenCode in `dir`.
pub fn open_opencode_dir(dir: &str) -> Result<(), String> {
    let path = Path::new(dir);
    if !path.is_dir() {
        return Err(format!("{dir}: not a folder"));
    }
    let s = Settings::load();
    let prof = s.profile().clone();
    let base_url = if prof.is_remote {
        prof.base_url.trim_end_matches('/').to_string()
    } else {
        format!("http://127.0.0.1:{}/v1", prof.port)
    };
    let api_key = if prof.api_key.trim().is_empty() { "local" } else { prof.api_key.trim() };
    setup::merge_opencode_config(&base_url, api_key, prof.api_model_id(), &prof.name, s.ctx.max(4096));

    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let bin = if home.join(".local/bin/opencode").is_file() {
        home.join(".local/bin/opencode")
    } else if home.join(".opencode/bin/opencode").is_file() {
        home.join(".opencode/bin/opencode")
    } else {
        PathBuf::from("opencode")
    };
    let dir = std::fs::canonicalize(path).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| dir.to_string());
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
    let cli = Cli::parse_from(std::iter::once("llm-panel".to_string()).chain(args));
    match cli.cmd {
        Cmd::Start { ctx, wait } => cmd_start(ctx, wait),
        Cmd::Stop => cmd_stop(),
        Cmd::Status { watch } => cmd_status(watch),
        Cmd::Ctx { size, restart } => cmd_ctx(&size, restart),
        Cmd::Log { follow, lines } => cmd_log(follow, lines),
        Cmd::Opencode { dir } => cmd_opencode(dir),
        Cmd::Profiles => cmd_profiles(),
        Cmd::Use { name, restart } => cmd_use(&name, restart),
        Cmd::Setup { ctx, yes } => cmd_setup(ctx, yes),
        Cmd::Doctor => cmd_doctor(),
    }
}

fn cmd_start(ctx: Option<String>, wait: bool) -> i32 {
    let s = Settings::load();
    let prof = s.profile().clone();
    if prof.is_remote {
        println!("Active profile is remote — nothing to start.");
        return 0;
    }
    let size = ctx.as_deref().and_then(parse_ctx).unwrap_or(s.ctx);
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
            println!("\nnot ready in time — check `llm-panel log`");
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
    let prof = s.profile().clone();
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
        eprintln!("error: use 128k, 192k, 256k or a raw token count");
        return 1;
    };
    let mut s = Settings::load();
    s.ctx = n;
    s.save();
    println!("Context set to {}.", ctx_label(n));
    let prof = s.profile().clone();
    if !prof.is_remote && restart && server::find_pid(prof.port, &prof.model).is_some() {
        let server = Server::new(prof.clone(), n);
        server.stop();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(15) && server::find_pid(prof.port, &prof.model).is_some() {
            std::thread::sleep(Duration::from_millis(300));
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
        let Ok(mut f) = std::fs::File::open(&path) else { continue };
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
    let dir = dir.unwrap_or_else(|| std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| ".".into()));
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
        let end = if p.is_remote { "remote".to_string() } else { format!(":{}", p.port) };
        println!("{mark} [{i}] {}  ({end})", p.name);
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
        eprintln!("error: no profile named '{name}' — see `llm-panel profiles`");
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
        while t0.elapsed() < Duration::from_secs(15) && server::find_pid(prof.port, &prof.model).is_some() {
            std::thread::sleep(Duration::from_millis(300));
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

fn cmd_setup(ctx: Option<String>, yes: bool) -> i32 {
    let ctx_size = ctx.as_deref().and_then(parse_ctx).unwrap_or_else(|| match server::detect_gpu_full().map(|g| g.1) {
        Some(vram) if vram >= 15_000 => 131072,
        Some(vram) if vram >= 11_000 => 65536,
        _ => 32768,
    });
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    match setup::run_setup(&cancel, yes, ctx_size, setup::total_ram_gb(), &mut PrintProgress) {
        Ok(_) => {
            println!("\nSetup complete.");
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn cmd_doctor() -> i32 {
    let mut ok = true;
    let mut row = |name: &str, good: bool, detail: String| {
        if !good {
            ok = false;
        }
        println!("{:<14} {}  {detail}", name, if good { "ok " } else { "MISSING" });
    };
    match server::detect_gpu_full() {
        Some((name, mib, cap)) => {
            let bw = setup::is_blackwell(&cap, &name);
            row("GPU", bw, format!("{name} · {:.1} GB · sm_{}", mib as f64 / 1024.0, cap.replace('.', "")));
        }
        None => row("GPU", false, "no NVIDIA GPU detected".into()),
    }
    row("RAM", setup::total_ram_gb() >= 16, format!("{} GB", setup::total_ram_gb()));
    row("cuBLAS 13", setup::has_cublas13(), "~/local-llm/basalt/lib".into());
    row("Basalt", server::has_basalt(), "~/local-llm/basalt/bin/basalt".into());
    row("Model", setup::has_basalt_model(), "Qwen4-35B-A3B-Unbound-NVFP4".into());
    row("OpenCode", setup::has_opencode(), "coding agent".into());
    if ok {
        println!("\nAll good.");
        0
    } else {
        println!("\nRun `llm-panel setup` to install what's missing.");
        1
    }
}

use std::sync::Arc;