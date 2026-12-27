//! Full-screen terminal dashboard: start/stop the model, switch context, watch VRAM and RAM,
//! launch OpenCode, run the installer. No chat.
use ratatui::crossterm::event::{KeyCode, KeyEventKind};
use ratatui::{
    DefaultTerminal, Frame,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Gauge, List, ListItem, Paragraph},
};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use crate::server::{self, Server, Status};
use crate::setup;
use crate::store::{self, Settings};

enum SetupEv {
    Step(String),
    Progress(String),
    Log(String),
    Done(Result<String, String>),
}

struct ChannTx(Sender<SetupEv>);
impl setup::Progress for ChannTx {
    fn log(&mut self, m: String) {
        let _ = self.0.send(SetupEv::Log(m));
    }
    fn step(&mut self, m: String) {
        let _ = self.0.send(SetupEv::Step(m));
    }
    fn progress(&mut self, _: f32, d: String) {
        let _ = self.0.send(SetupEv::Progress(d));
    }
}

struct SetupTask {
    rx: Receiver<SetupEv>,
    step: String,
    progress: f32,
    logs: Vec<String>,
}

struct Picker {
    items: Vec<String>,
    sel: usize,
    input: String,
    editing: bool,
}

struct ModelPicker {
    items: Vec<String>,
    sel: usize,
}

struct InstallPicker {
    items: Vec<crate::models::ModelKind>,
    sel: usize,
    ticked: Vec<bool>,
}

struct UninstallPicker {
    items: Vec<(crate::models::ModelKind, u64)>,
    sel: usize,
    ticked: Vec<bool>,
    cache_all: bool,
    engine: bool,
    confirm: bool,
}

struct PresetPicker {
    sel: usize,
}

#[derive(Default)]
struct SettingsPicker {
    idle_options: Vec<u32>,
    idle_sel: usize,
    auto_start: bool,
}

fn idle_text(mins: u32) -> String {
    if mins == 0 {
        "off".into()
    } else {
        format!("{mins} min")
    }
}

enum Dialog {
    None,
    ConfirmRestart(u64),
    ConfirmPreset(crate::muse::Preset),
    Picker(Picker),
    Model(ModelPicker),
    Install(InstallPicker),
    Uninstall(UninstallPicker),
    Preset(PresetPicker),
    Settings(SettingsPicker),
    Log,
}

struct App {
    settings: Settings,
    server: Server,
    ctx_sel: u64,
    msg: String,
    dialog: Dialog,
    last_activity: Instant,
    pending_opencode: Option<String>,
    setup_task: Option<SetupTask>,
    log_scroll: usize,
    log_max: usize,
    quit: bool,
    /// Cached free VRAM for the preset preview; refreshed in `tick()`.
    preset_free: Option<u64>,
    preset_free_at: Option<Instant>,
    /// The preset the last start resolved to (Automatic → Fast/Low), while running.
    last_resolved: Option<crate::muse::Preset>,
}

impl App {
    fn new() -> Self {
        let s = Settings::load();
        let prof = s.profile().clone();
        let kind = crate::models::kind_of(&prof);
        let choices = crate::models::ctx_choices(kind);
        let ctx_sel = if choices.iter().any(|c| c.0 == s.ctx) {
            s.ctx
        } else {
            crate::models::default_ctx(kind)
        };
        let server = Server::new(prof, ctx_sel);
        Self {
            settings: s,
            server,
            ctx_sel,
            msg: String::new(),
            dialog: Dialog::None,
            last_activity: Instant::now(),
            pending_opencode: None,
            setup_task: None,
            log_scroll: 0,
            log_max: 0,
            quit: false,
            preset_free: None,
            preset_free_at: None,
            last_resolved: None,
        }
    }

    fn active_preset(&self) -> crate::muse::Preset {
        crate::muse::Preset::parse(&self.settings.profile().preset)
    }

    /// What the next start would resolve to, from the cached free VRAM.
    fn preset_preview(&self) -> Result<crate::muse::Preset, String> {
        crate::muse::choose(self.active_preset(), self.preset_free)
    }

    fn refresh_preset_free(&mut self) {
        if self
            .preset_free_at
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            self.preset_free = crate::muse::free_vram_mib();
            self.preset_free_at = Some(Instant::now());
        }
    }

    /// The preset line shown before start: saved pick, resolved preset (or a
    /// not-enough-VRAM warning), and the launch summary. Glimmer only.
    fn preset_display(&self) -> Option<(String, Color)> {
        let prof = self.settings.profile();
        if !prof.is_glimmer() {
            return None;
        }
        let pick = self.active_preset();
        let running = self.running();
        let resolved: Option<crate::muse::Preset> = if running {
            self.last_resolved
        } else {
            self.preset_preview().ok()
        };
        let mut text = format!("preset: {}", pick.name());
        if pick == crate::muse::Preset::Auto {
            match resolved {
                Some(r) => {
                    text.push_str(&format!(" → {} · {}", r.name(), r.summary()));
                    if running {
                        text.push_str(" (running)");
                    }
                }
                None => {
                    text.push_str(" → not enough free VRAM");
                    if running {
                        text.push_str(" (running)");
                    }
                }
            }
        } else if let Some(r) = resolved {
            text.push_str(&format!(" · {}", r.summary()));
            if running {
                text.push_str(" (running)");
            }
        }
        if !running {
            if let Some(free) = self.preset_free {
                text.push_str(&format!(" · {:.1} GB free", free as f64 / 1024.0));
            } else if pick == crate::muse::Preset::Auto {
                text.push_str(" · free VRAM unknown");
            }
        }
        let color = if !running && pick == crate::muse::Preset::Auto && resolved.is_none() {
            Color::Red
        } else {
            Color::Cyan
        };
        Some((text, color))
    }

    fn save_preset(&mut self, p: crate::muse::Preset) -> bool {
        if let Some(profile) = self.settings.profiles.get_mut(self.settings.active_profile) {
            profile.preset = p.key().into();
        } else {
            return false;
        }
        self.settings.save();
        true
    }

    fn running(&self) -> bool {
        self.server.info().status.running()
    }

    fn touch(&mut self) {
        self.last_activity = Instant::now();
    }

    fn start_model(&mut self) {
        if !self.settings.has_models() {
            self.msg = "No model installed — press u to install one.".into();
            return;
        }
        let prof = self.settings.profile();
        if prof.is_remote {
            self.msg = "Remote profile — nothing to start".into();
            return;
        }
        match self.server.info().status {
            Status::Ready => {
                self.msg = "Model is already running.".into();
                return;
            }
            Status::Loading => {
                self.msg = "Model is already starting…".into();
                return;
            }
            Status::Stopping => {
                self.msg = "Still stopping — try again in a moment.".into();
                return;
            }
            _ => {}
        }
        self.settings.ctx = self.ctx_sel;
        self.settings.save();
        // What this start will resolve to (fresh, not the cached preview).
        let resolved = if prof.is_glimmer() {
            crate::muse::choose(
                crate::muse::Preset::parse(&prof.preset),
                crate::muse::free_vram_mib(),
            )
            .ok()
        } else {
            None
        };
        match self.server.start(self.ctx_sel) {
            Ok(()) => {
                self.last_resolved = resolved;
                self.touch();
                self.msg = format!("Starting ({} ctx)…", crate::cli::ctx_label(self.ctx_sel));
            }
            Err(e) => self.msg = format!("error: {e}"),
        }
    }

    fn stop_model(&mut self) {
        self.last_resolved = None;
        match self.server.info().status {
            Status::Stopped => {
                self.msg = "Model is already stopped.".into();
                return;
            }
            Status::Stopping => {
                self.msg = "Already stopping…".into();
                return;
            }
            Status::Crashed => {
                self.msg = "Model is not running (crashed).".into();
                return;
            }
            _ => {}
        }
        self.server.stop();
        self.msg = "Stopping…".into();
    }

    fn pick_ctx(&mut self, n: u64) {
        self.ctx_sel = n;
        if self.running() {
            self.dialog = Dialog::ConfirmRestart(n);
        } else {
            self.settings.ctx = n;
            self.settings.save();
            self.msg = format!("Context set to {}.", crate::cli::ctx_label(n));
        }
    }

    fn apply_ctx_restart(&mut self, n: u64) {
        self.settings.ctx = n;
        self.settings.save();
        self.stop_model();
        self.msg = format!("Restarting with {} ctx…", crate::cli::ctx_label(n));
        let server = self.server.handle();
        let prof = self.settings.profile().clone();
        if prof.is_glimmer() {
            self.last_resolved = crate::muse::choose(
                crate::muse::Preset::parse(&prof.preset),
                crate::muse::free_vram_mib(),
            )
            .ok();
        }
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(20) {
                if server::find_pid(prof.port, &prof.model).is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            let _ = server.start(n);
        });
    }

    fn open_preset_picker(&mut self) {
        if self.setup_task.is_some() {
            return;
        }
        let prof = self.settings.profile();
        if !prof.is_glimmer() {
            self.msg = "Preset is for Muse Glimmer only.".into();
            return;
        }
        let sel = crate::muse::Preset::ALL
            .iter()
            .position(|p| *p == self.active_preset())
            .unwrap_or(0);
        self.dialog = Dialog::Preset(PresetPicker { sel });
    }

    fn apply_preset(&mut self, p: crate::muse::Preset) {
        if self.running() {
            self.dialog = Dialog::ConfirmPreset(p);
            return;
        }
        if self.save_preset(p) {
            self.last_resolved = None;
            self.msg = if p == crate::muse::Preset::Auto {
                match self.preset_preview() {
                    Ok(r) => format!(
                        "Preset set to Automatic — next start will use {} ({}).",
                        r.name(),
                        r.summary()
                    ),
                    Err(e) => format!("Preset set to Automatic — {e}"),
                }
            } else {
                format!("Preset set to {} — next start will use it.", p.name())
            };
        }
    }

    fn apply_preset_restart(&mut self, p: crate::muse::Preset) {
        self.save_preset(p);
        // Capture the resolved preset before stopping frees the card.
        let resolved = crate::muse::choose(p, crate::muse::free_vram_mib()).ok();
        self.stop_model();
        self.msg = format!("Restarting with {}…", p.name());
        let server = self.server.handle();
        let prof = self.settings.profile().clone();
        self.server.set_profile(prof.clone());
        self.last_resolved = resolved;
        let ctx = self.ctx_sel;
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(20) {
                if server::find_pid(prof.port, &prof.model).is_none() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            let _ = server.start(ctx);
        });
    }

    fn open_settings(&mut self) {
        if self.setup_task.is_some() {
            return;
        }
        let mut idle_options: Vec<u32> = vec![0, 5, 10, 20, 30, 60];
        if !idle_options.contains(&self.settings.idle_unload_mins) {
            idle_options.push(self.settings.idle_unload_mins);
            idle_options.sort_unstable();
        }
        let idle_sel = idle_options
            .iter()
            .position(|m| *m == self.settings.idle_unload_mins)
            .unwrap_or(0);
        self.dialog = Dialog::Settings(SettingsPicker {
            idle_options,
            idle_sel,
            auto_start: self.settings.auto_start,
        });
    }

    fn apply_settings(&mut self, picker: SettingsPicker) {
        self.settings.idle_unload_mins = picker.idle_options[picker.idle_sel];
        self.settings.auto_start = picker.auto_start;
        self.settings.save();
        self.msg = format!(
            "Settings saved: idle unload {} · auto-start {}.",
            idle_text(self.settings.idle_unload_mins),
            if self.settings.auto_start { "on" } else { "off" }
        );
    }

    fn open_picker(&mut self) {
        let mut items: Vec<String> = self.settings.recent.clone();
        if let Ok(cwd) = std::env::current_dir() {
            let cwd = cwd.to_string_lossy().into_owned();
            if !items.contains(&cwd) {
                items.insert(0, cwd);
            }
        }
        items.push("Type a path…".into());
        self.dialog = Dialog::Picker(Picker {
            items,
            sel: 0,
            input: String::new(),
            editing: false,
        });
    }

    fn open_model_picker(&mut self) {
        if !self.settings.has_models() {
            self.msg = "No model installed — press u to install one.".into();
            return;
        }
        let items: Vec<String> = self
            .settings
            .profiles
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let end = if p.is_remote {
                    format!("{} · remote", p.name)
                } else {
                    format!("{} · :{}", p.name, p.port)
                };
                if i == self.settings.active_profile {
                    format!("* {end}")
                } else {
                    end
                }
            })
            .collect();
        let sel = self
            .settings
            .active_profile
            .min(items.len().saturating_sub(1));
        self.dialog = Dialog::Model(ModelPicker { items, sel });
    }

    fn switch_profile(&mut self, idx: usize) {
        if idx >= self.settings.profiles.len() {
            return;
        }
        self.settings.active_profile = idx;
        let prof = self.settings.profile().clone();
        let kind = crate::models::kind_of(&prof);
        // Keep a saved or custom context inside what the active model serves.
        self.ctx_sel = crate::models::clamp_ctx(kind, self.ctx_sel);
        self.settings.ctx = self.ctx_sel;
        self.settings.save();
        self.last_resolved = None;
        let was_running = self.running();
        if was_running {
            self.server.stop();
        }
        self.server.set_profile(prof.clone());
        if was_running {
            self.start_model();
        }
        self.touch();
        self.msg = format!("Switched to {}.", prof.name);
    }

    fn tick(&mut self) {
        self.refresh_preset_free();
        // Settle transient start/stop messages once the state transition finishes.
        let st = self.server.info().status;
        let transient = self.msg == "Stopping…"
            || self.msg.starts_with("Starting (")
            || self.msg.starts_with("Restarting with");
        if transient {
            match st {
                Status::Ready => self.msg = "Model ready.".into(),
                Status::Stopped => self.msg = "Stopped.".into(),
                Status::Crashed => self.msg = "Model crashed — press l for the log.".into(),
                _ => {}
            }
        }
        // idle auto-unload, paused while OpenCode is running
        if self.settings.idle_unload_mins > 0
            && self.server.info().status == Status::Ready
            && self.last_activity.elapsed().as_secs() >= self.settings.idle_unload_mins as u64 * 60
        {
            if server::pids_matching("opencode").is_empty() {
                self.stop_model();
                self.msg = format!(
                    "Model unloaded after {} min idle",
                    self.settings.idle_unload_mins
                );
            } else {
                self.touch();
            }
        }
        // auto-start before OpenCode, then hand the terminal over
        if let Some(dir) = self.pending_opencode.take() {
            let prof = self.settings.profile().clone();
            match self.server.info().status {
                Status::Ready => {
                    self.dialog = Dialog::None;
                    ratatui::restore();
                    let r = crate::cli::open_opencode_dir(&dir);
                    ratatui::init();
                    self.msg = match r {
                        Ok(()) => String::new(),
                        Err(e) => format!("error: {e}"),
                    };
                    self.touch();
                }
                Status::Stopped | Status::Crashed
                    if self.settings.auto_start && !prof.is_remote =>
                {
                    self.start_model();
                }
                _ => {
                    // still loading/stopping: keep the request and retry next tick
                    self.pending_opencode = Some(dir);
                    self.msg = "Starting model before OpenCode…".into();
                }
            }
        }
        // setup progress
        if let Some(mut t) = self.setup_task.take() {
            let mut done = false;
            while let Ok(ev) = t.rx.try_recv() {
                match ev {
                    SetupEv::Step(s) => t.step = s,
                    SetupEv::Progress(d) => t.logs.push(d),
                    SetupEv::Log(l) => {
                        t.logs.push(l);
                        if t.logs.len() > 60 {
                            t.logs.remove(0);
                        }
                    }
                    SetupEv::Done(r) => {
                        self.msg = r.unwrap_or_else(|e| format!("setup error: {e}"));
                        // A finished install/uninstall changed the profiles on disk.
                        self.settings = Settings::load();
                        self.last_resolved = None;
                        self.server.set_profile(self.settings.profile());
                        done = true;
                    }
                }
            }
            if !done {
                self.setup_task = Some(t);
            }
        }
    }

    fn open_install(&mut self) {
        if self.setup_task.is_some() {
            return;
        }
        let items = crate::models::ModelKind::ALL.to_vec();
        let mut ticked: Vec<bool> = items.iter().map(|k| k.installed()).collect();
        if !ticked.iter().any(|t| *t) {
            ticked[0] = true;
        }
        self.dialog = Dialog::Install(InstallPicker {
            items,
            sel: 0,
            ticked,
        });
    }

    fn start_setup(&mut self, kinds: Vec<crate::models::ModelKind>) {
        if self.setup_task.is_some() || kinds.is_empty() {
            return;
        }
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        let ctx_sel = self.ctx_sel;
        std::thread::spawn(move || {
            let mut p = ChannTx(tx);
            let opts = setup::SetupOptions {
                models: kinds,
                ctx_size: ctx_sel,
                ram_gb: setup::total_ram_gb(),
                install_opencode: true,
                preset: crate::muse::Preset::default(),
                dry_run: false,
            };
            let r = setup::run_setup(&c2, &opts, &mut p).map(|_| "Setup complete.".to_string());
            let _ = p.0.send(SetupEv::Done(r));
        });
        self.setup_task = Some(SetupTask {
            rx,
            step: "Starting setup…".into(),
            progress: 0.0,
            logs: vec![],
        });
    }

    fn open_uninstall(&mut self) {
        if self.setup_task.is_some() {
            return;
        }
        let items: Vec<_> = crate::models::installed_all()
            .into_iter()
            .map(|k| (k, k.installed_bytes()))
            .collect();
        if items.is_empty() {
            self.msg = "Nothing is installed.".into();
            return;
        }
        let ticked = vec![true; items.len()];
        self.dialog = Dialog::Uninstall(UninstallPicker {
            items,
            sel: 0,
            ticked,
            cache_all: true,
            engine: false,
            confirm: false,
        });
    }

    fn start_uninstall(
        &mut self,
        kinds: Vec<crate::models::ModelKind>,
        cache_all: bool,
        engine: bool,
    ) {
        if self.setup_task.is_some() || (kinds.is_empty() && !engine) {
            return;
        }
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let mut p = ChannTx(tx);
            let r = crate::uninstall::run(&kinds, cache_all, engine, &mut p)
                .map(|_| "Uninstalled. Press u to install a model again.".to_string());
            let _ = p.0.send(SetupEv::Done(r));
        });
        self.setup_task = Some(SetupTask {
            rx,
            step: "Uninstalling…".into(),
            progress: 0.0,
            logs: vec![],
        });
    }
}

fn handle_key(app: &mut App, code: KeyCode) {
    match &mut app.dialog {
        Dialog::None => match code {
            KeyCode::Char('q') | KeyCode::Esc => app.quit = true,
            KeyCode::Char('s') => app.start_model(),
            KeyCode::Char('x') => app.stop_model(),
            KeyCode::Char(c @ '1'..='3') => {
                let kind = crate::models::kind_of(&app.settings.profile());
                let idx = (c as u8 - b'1') as usize;
                if let Some((n, _, _)) = crate::models::ctx_choices(kind).get(idx) {
                    app.pick_ctx(*n);
                }
            }
            KeyCode::Char('o') => app.open_picker(),
            KeyCode::Tab => app.open_model_picker(),
            KeyCode::Char('l') => {
                app.log_scroll = 0;
                app.dialog = Dialog::Log;
            }
            KeyCode::Char('u') => app.open_install(),
            KeyCode::Char('U') => app.open_uninstall(),
            KeyCode::Char('p') => app.open_preset_picker(),
            KeyCode::Char('i') => app.open_settings(),
            _ => {}
        },
        Dialog::ConfirmRestart(n) => match code {
            KeyCode::Char('y') | KeyCode::Enter => {
                let n = *n;
                app.dialog = Dialog::None;
                app.apply_ctx_restart(n);
            }
            KeyCode::Char('n') | KeyCode::Esc => app.dialog = Dialog::None,
            _ => {}
        },
        Dialog::ConfirmPreset(p) => match code {
            KeyCode::Char('y') | KeyCode::Enter => {
                let p = *p;
                app.dialog = Dialog::None;
                app.apply_preset_restart(p);
            }
            KeyCode::Char('n') | KeyCode::Esc => app.dialog = Dialog::None,
            _ => {}
        },
        Dialog::Preset(p) => match code {
            KeyCode::Up => p.sel = p.sel.saturating_sub(1),
            KeyCode::Down => {
                p.sel = (p.sel + 1).min(crate::muse::Preset::ALL.len() - 1);
            }
            KeyCode::Enter => {
                let preset = crate::muse::Preset::ALL[p.sel];
                app.dialog = Dialog::None;
                app.apply_preset(preset);
            }
            KeyCode::Esc => app.dialog = Dialog::None,
            _ => {}
        },
        Dialog::Settings(p) => match code {
            KeyCode::Up => p.idle_sel = p.idle_sel.saturating_sub(1),
            KeyCode::Down => {
                p.idle_sel = (p.idle_sel + 1).min(p.idle_options.len().saturating_sub(1));
            }
            KeyCode::Char('a') => p.auto_start = !p.auto_start,
            KeyCode::Enter => {
                let picker = std::mem::take(p);
                app.dialog = Dialog::None;
                app.apply_settings(picker);
            }
            KeyCode::Esc => app.dialog = Dialog::None,
            _ => {}
        },
        Dialog::Picker(p) => {
            if p.editing {
                match code {
                    KeyCode::Enter => {
                        let path = std::mem::take(&mut p.input);
                        app.dialog = Dialog::None;
                        if !path.is_empty() {
                            app.launch(path);
                        }
                    }
                    KeyCode::Esc => {
                        p.editing = false;
                        p.input.clear();
                    }
                    KeyCode::Char(c) => p.input.push(c),
                    KeyCode::Backspace => {
                        p.input.pop();
                    }
                    _ => {}
                }
                return;
            }
            match code {
                KeyCode::Up => p.sel = p.sel.saturating_sub(1),
                KeyCode::Down => p.sel = (p.sel + 1).min(p.items.len().saturating_sub(1)),
                KeyCode::Enter => {
                    let sel = p.items.get(p.sel).cloned();
                    app.dialog = Dialog::None;
                    match sel {
                        Some(s) if s == "Type a path…" => {
                            app.dialog = Dialog::Picker(Picker {
                                items: vec![],
                                sel: 0,
                                input: String::new(),
                                editing: true,
                            });
                        }
                        Some(s) => app.launch(s),
                        None => {}
                    }
                }
                KeyCode::Esc => app.dialog = Dialog::None,
                _ => {}
            }
        }
        Dialog::Model(m) => match code {
            KeyCode::Up => m.sel = m.sel.saturating_sub(1),
            KeyCode::Down => m.sel = (m.sel + 1).min(m.items.len().saturating_sub(1)),
            KeyCode::Enter => {
                let sel = m.sel;
                app.dialog = Dialog::None;
                app.switch_profile(sel);
            }
            KeyCode::Esc | KeyCode::Tab => app.dialog = Dialog::None,
            _ => {}
        },
        Dialog::Install(p) => match code {
            KeyCode::Up => p.sel = p.sel.saturating_sub(1),
            KeyCode::Down => p.sel = (p.sel + 1).min(p.items.len().saturating_sub(1)),
            KeyCode::Char(' ') => {
                if let Some(t) = p.ticked.get_mut(p.sel) {
                    *t = !*t;
                }
            }
            KeyCode::Enter => {
                let kinds: Vec<_> = p
                    .items
                    .iter()
                    .zip(&p.ticked)
                    .filter(|(_, t)| **t)
                    .map(|(k, _)| *k)
                    .collect();
                app.dialog = Dialog::None;
                app.start_setup(kinds);
            }
            KeyCode::Esc => app.dialog = Dialog::None,
            _ => {}
        },
        Dialog::Uninstall(p) => {
            if p.confirm {
                match code {
                    KeyCode::Char('y') | KeyCode::Enter => {
                        let kinds: Vec<_> = p
                            .items
                            .iter()
                            .zip(&p.ticked)
                            .filter(|(_, t)| **t)
                            .map(|((k, _), _)| *k)
                            .collect();
                        let cache = p.cache_all;
                        let engine = p.engine;
                        app.dialog = Dialog::None;
                        app.start_uninstall(kinds, cache, engine);
                    }
                    KeyCode::Esc | KeyCode::Char('n') => p.confirm = false,
                    _ => {}
                }
                return;
            }
            match code {
                KeyCode::Up => p.sel = p.sel.saturating_sub(1),
                KeyCode::Down => p.sel = (p.sel + 1).min(p.items.len().saturating_sub(1)),
                KeyCode::Char(' ') => {
                    if let Some(t) = p.ticked.get_mut(p.sel) {
                        *t = !*t;
                    }
                }
                KeyCode::Char('c') => p.cache_all = !p.cache_all,
                KeyCode::Char('e') => p.engine = !p.engine,
                KeyCode::Enter => p.confirm = true,
                KeyCode::Esc => app.dialog = Dialog::None,
                _ => {}
            }
        }
        Dialog::Log => match code {
            KeyCode::Esc | KeyCode::Char('l') | KeyCode::Char('q') => app.dialog = Dialog::None,
            KeyCode::Up | KeyCode::Char('k') => {
                app.log_scroll = (app.log_scroll + 1).min(app.log_max)
            }
            KeyCode::Down | KeyCode::Char('j') => app.log_scroll = app.log_scroll.saturating_sub(1),
            KeyCode::PageUp => app.log_scroll = (app.log_scroll + 10).min(app.log_max),
            KeyCode::PageDown => app.log_scroll = app.log_scroll.saturating_sub(10),
            KeyCode::Home => app.log_scroll = app.log_max,
            KeyCode::End => app.log_scroll = 0,
            _ => {}
        },
    }
}

impl App {
    fn launch(&mut self, dir: String) {
        self.pending_opencode = Some(dir);
    }
}

fn render(f: &mut Frame, app: &mut App) {
    let area = f.area();
    let info = app.server.info();
    let prof = app.settings.profile();

    let outer = Block::default().borders(Borders::ALL).title(" LLM Panel ");
    f.render_widget(outer, area);
    let inner = Rect::new(
        area.x + 1,
        area.y + 1,
        area.width.saturating_sub(2),
        area.height.saturating_sub(2),
    );
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(3),
            Constraint::Length(1),
        ])
        .split(inner);

    // status line
    let (status, status_style) = if !app.settings.has_models() {
        (
            "● no model installed · press u".to_string(),
            Style::default().fg(Color::Yellow),
        )
    } else if prof.is_remote {
        (
            format!("● remote · {}", store::fmt_k(prof.default_ctx.max(4096))),
            Style::default().fg(Color::Green),
        )
    } else {
        let engine = if prof.is_glimmer() {
            "Glimmer"
        } else {
            "Basalt"
        };
        let (dot, style) = match info.status {
            Status::Ready => ("●", Color::Green),
            Status::Loading | Status::Stopping => ("◐", Color::Yellow),
            Status::Crashed => ("✗", Color::Red),
            Status::Stopped => ("○", Color::DarkGray),
        };
        (
            format!(
                "{dot} {} · {engine} · {} ctx",
                info.status.label(),
                store::fmt_k(info.n_ctx.max(1))
            ),
            Style::default().fg(style),
        )
    };
    let mut status = status;
    if !prof.is_remote
        && let Some(started) = info.started_at
    {
        status.push_str(&format!(" · up {}", crate::cli::fmt_uptime(started.elapsed())));
    }
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(status, status_style),
            Span::raw(format!(
                "  ·  {}  ·  idle unload {}m",
                if app.settings.has_models() {
                    prof.name.as_str()
                } else {
                    "no model"
                },
                app.settings.idle_unload_mins
            )),
        ])),
        rows[0],
    );

    // VRAM gauge
    let gauge = match info.vram {
        Some((used, total)) => {
            let frac = (used as f32 / total.max(1) as f32).clamp(0.0, 1.0);
            Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(format!(
                    " VRAM {:.1}/{:.1} GB (whole GPU) ",
                    used as f64 / 1024.0,
                    total as f64 / 1024.0
                )))
                .gauge_style(Style::default().fg(if frac > 0.96 {
                    Color::Red
                } else {
                    Color::Cyan
                }))
                .ratio(frac as f64)
        }
        None => Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(" VRAM n/a "))
            .ratio(0.0),
    };
    f.render_widget(gauge, rows[1]);

    // RAM gauge (whole system, with the model's own share)
    let ram_gauge = match info.ram {
        Some((used, total)) => {
            let frac = (used as f32 / total.max(1) as f32).clamp(0.0, 1.0);
            let model_part = match info.model_ram {
                Some(m) => format!(" · model {:.1} GB", m as f64 / 1024.0),
                None => " · model —".to_string(),
            };
            Gauge::default()
                .block(Block::default().borders(Borders::ALL).title(format!(
                    " RAM {:.1}/{:.1} GB (whole system){model_part} ",
                    used as f64 / 1024.0,
                    total as f64 / 1024.0
                )))
                .gauge_style(Style::default().fg(if frac > 0.95 {
                    Color::Red
                } else {
                    Color::Green
                }))
                .ratio(frac as f64)
        }
        None => Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(" RAM n/a "))
            .ratio(0.0),
    };
    f.render_widget(ram_gauge, rows[2]);

    // context selector + hints + message
    let seg = |key: char, n: u64, label: &str| {
        Span::styled(
            format!(" [{key}] {label} "),
            if app.ctx_sel == n {
                Style::default().fg(Color::Black).bg(Color::Cyan)
            } else {
                Style::default()
            },
        )
    };
    let kind = crate::models::kind_of(&app.settings.profile());
    let mut ctx_row = vec![Span::raw(" ctx: ")];
    for (i, (n, label, _)) in crate::models::ctx_choices(kind).iter().enumerate() {
        if i > 0 {
            ctx_row.push(Span::raw(" "));
        }
        ctx_row.push(seg((b'1' + i as u8) as char, *n, label));
    }
    ctx_row.push(Span::raw(
        "  s start · x stop · p preset · i settings · o OpenCode · Tab model · l log · u install · U uninstall · q quit",
    ));
    let mut lines = vec![Line::from(ctx_row)];
    if let Some((text, color)) = app.preset_display() {
        lines.push(Line::from(Span::styled(text, Style::default().fg(color))));
    }
    let msg = if app.msg.is_empty() {
        " ".to_string()
    } else {
        app.msg.clone()
    };
    lines.push(Line::from(Span::styled(msg, Style::default().fg(Color::Yellow))));
    f.render_widget(Paragraph::new(lines), rows[3]);

    match &app.dialog {
        Dialog::ConfirmRestart(n) => {
            let r = center(area, 44, 6);
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default().borders(Borders::ALL).title(" Restart? "),
                r,
            );
            f.render_widget(
                Paragraph::new(vec![
                    Line::from(format!("Apply {} context now?", crate::cli::ctx_label(*n))),
                    Line::from("y: restart · n: cancel"),
                ]),
                Rect::new(
                    r.x + 1,
                    r.y + 1,
                    r.width.saturating_sub(2),
                    r.height.saturating_sub(2),
                ),
            );
        }
        Dialog::ConfirmPreset(p) => {
            let r = center(area, 52, 6);
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default().borders(Borders::ALL).title(" Restart? "),
                r,
            );
            f.render_widget(
                Paragraph::new(vec![
                    Line::from(format!(
                        "Restart with {} ({})?",
                        p.name(),
                        p.summary()
                    )),
                    Line::from("y: restart · n: cancel"),
                ]),
                Rect::new(
                    r.x + 1,
                    r.y + 1,
                    r.width.saturating_sub(2),
                    r.height.saturating_sub(2),
                ),
            );
        }
        Dialog::Preset(p) => {
            let r = center(area, 90, (crate::muse::Preset::ALL.len() as u16 + 4).min(16));
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Preset — ↑/↓ · Enter applies · Esc "),
                r,
            );
            let inner = Rect::new(
                r.x + 1,
                r.y + 1,
                r.width.saturating_sub(2),
                r.height.saturating_sub(2),
            );
            let items: Vec<ListItem> = crate::muse::Preset::ALL
                .iter()
                .enumerate()
                .map(|(i, preset)| {
                    let style = if i == p.sel {
                        Style::default().bg(Color::DarkGray)
                    } else {
                        Style::default()
                    };
                    ListItem::new(Line::from(Span::styled(
                        format!(" {:<12} {} · {}", preset.name(), preset.hint(), preset.summary()),
                        style,
                    )))
                })
                .collect();
            let list_h = crate::muse::Preset::ALL.len() as u16;
            f.render_widget(
                List::new(items),
                Rect::new(inner.x, inner.y, inner.width, list_h),
            );
            f.render_widget(
                Paragraph::new(format!(
                    "Current: {} · Enter saves — restarts if running",
                    crate::muse::Preset::parse(&app.settings.profile().preset).name()
                )),
                Rect::new(inner.x, inner.y + list_h, inner.width, 1),
            );
        }
        Dialog::Settings(p) => {
            let r = center(area, 56, 6);
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Settings — ↑/↓ idle · a auto-start · Enter saves "),
                r,
            );
            let idle = p.idle_options.get(p.idle_sel).copied().unwrap_or(0);
            f.render_widget(
                Paragraph::new(vec![
                    Line::from(format!(
                        "Idle unload: {}  (↑/↓ to change)",
                        idle_text(idle)
                    )),
                    Line::from(format!(
                        "Auto-start: {}  (a to toggle)",
                        if p.auto_start { "on" } else { "off" }
                    )),
                    Line::from("Enter: save · Esc: cancel"),
                ]),
                Rect::new(
                    r.x + 1,
                    r.y + 1,
                    r.width.saturating_sub(2),
                    r.height.saturating_sub(2),
                ),
            );
        }
        Dialog::Picker(p) => {
            let r = center(area, 60, (p.items.len() as u16 + 4).min(20));
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" OpenCode — choose folder "),
                r,
            );
            let items: Vec<ListItem> = p
                .items
                .iter()
                .enumerate()
                .map(|(i, it)| {
                    let style = if i == p.sel {
                        Style::default().bg(Color::DarkGray)
                    } else {
                        Style::default()
                    };
                    ListItem::new(Line::from(Span::styled(format!(" {it} "), style)))
                })
                .collect();
            f.render_widget(
                List::new(items),
                Rect::new(
                    r.x + 1,
                    r.y + 1,
                    r.width.saturating_sub(2),
                    r.height.saturating_sub(if p.editing { 3 } else { 1 }),
                ),
            );
            if p.editing {
                f.render_widget(
                    Paragraph::new(format!(" path: {}_", p.input)),
                    Rect::new(r.x + 1, r.y + r.height - 2, r.width.saturating_sub(2), 1),
                );
            }
        }
        Dialog::Model(m) => {
            let r = center(area, 50, (m.items.len() as u16 + 4).min(16));
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Model — Tab/Esc to close "),
                r,
            );
            let items: Vec<ListItem> = m
                .items
                .iter()
                .enumerate()
                .map(|(i, it)| {
                    let style = if i == m.sel {
                        Style::default().bg(Color::DarkGray)
                    } else {
                        Style::default()
                    };
                    ListItem::new(Line::from(Span::styled(format!(" {it} "), style)))
                })
                .collect();
            f.render_widget(
                List::new(items),
                Rect::new(
                    r.x + 1,
                    r.y + 1,
                    r.width.saturating_sub(2),
                    r.height.saturating_sub(2),
                ),
            );
        }
        Dialog::Install(p) => {
            let r = center(area, 72, (p.items.len() as u16 + 6).min(20));
            f.render_widget(Clear, r);
            f.render_widget(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Install a model — space ticks · Enter installs · Esc "),
                r,
            );
            let items: Vec<ListItem> = p
                .items
                .iter()
                .enumerate()
                .map(|(i, k)| {
                    let mark = if p.ticked[i] { "[x]" } else { "[ ]" };
                    let state = if k.installed() { " · installed" } else { "" };
                    let line = format!(
                        " {mark} {:<26} {:<44}",
                        k.label(),
                        format!("{}{state}", k.blurb())
                    );
                    let style = if i == p.sel {
                        Style::default().bg(Color::DarkGray)
                    } else {
                        Style::default()
                    };
                    ListItem::new(Line::from(Span::styled(line, style)))
                })
                .collect();
            f.render_widget(
                List::new(items),
                Rect::new(
                    r.x + 1,
                    r.y + 1,
                    r.width.saturating_sub(2),
                    r.height.saturating_sub(2),
                ),
            );
        }
        Dialog::Uninstall(p) => {
            let r = center(area, 74, (p.items.len() as u16 + 9).min(23));
            f.render_widget(Clear, r);
            let title = if p.confirm {
                " Uninstall — type y to confirm · n cancels "
            } else {
                " Uninstall — space ticks · c caches · e engine · Enter "
            };
            f.render_widget(Block::default().borders(Borders::ALL).title(title), r);
            let inner = Rect::new(
                r.x + 1,
                r.y + 1,
                r.width.saturating_sub(2),
                r.height.saturating_sub(2),
            );
            let items: Vec<ListItem> = p
                .items
                .iter()
                .enumerate()
                .map(|(i, (k, bytes))| {
                    let mark = if p.ticked[i] { "[x]" } else { "[ ]" };
                    let line = format!(
                        " {mark} {:<28} {:>10}",
                        k.label(),
                        crate::models::human_bytes(*bytes)
                    );
                    let style = if i == p.sel {
                        Style::default().bg(Color::DarkGray)
                    } else {
                        Style::default()
                    };
                    ListItem::new(Line::from(Span::styled(line, style)))
                })
                .collect();
            let list_h = p.items.len() as u16;
            f.render_widget(
                List::new(items),
                Rect::new(inner.x, inner.y, inner.width, list_h),
            );
            let mut foot = vec![
                Line::from(format!(
                    " {} shared uv/pip caches",
                    if p.cache_all { "[x]" } else { "[ ]" }
                )),
                Line::from(format!(
                    " {} Basalt engine (kept while a model is left)",
                    if p.engine { "[x]" } else { "[ ]" }
                )),
            ];
            if p.confirm {
                foot.push(Line::from(" Delete everything marked? y / n"));
            }
            f.render_widget(
                Paragraph::new(foot),
                Rect::new(inner.x, inner.y + list_h, inner.width, 3),
            );
        }
        Dialog::Log => {
            let r = center(
                area,
                area.width.saturating_sub(4),
                area.height.saturating_sub(4),
            );
            f.render_widget(Clear, r);
            let inner_h = r.height.saturating_sub(2) as usize;
            let full = server::tail_log(5000);
            let lines: Vec<&str> = if full.is_empty() {
                Vec::new()
            } else {
                full.lines().collect()
            };
            let total = lines.len();
            app.log_max = total.saturating_sub(inner_h);
            app.log_scroll = app.log_scroll.min(app.log_max);
            let end = total.saturating_sub(app.log_scroll);
            let start = end.saturating_sub(inner_h);
            let title = if total == 0 {
                " Server log · empty · Esc close ".to_string()
            } else {
                format!(
                    " Server log · {}-{} of {} · ↑/↓ PgUp/PgDn scroll · Esc close ",
                    start + 1,
                    end,
                    total
                )
            };
            let view = lines[start..end].join("\n");
            f.render_widget(
                Paragraph::new(view).block(Block::default().borders(Borders::ALL).title(title)),
                r,
            );
        }
        Dialog::None => {}
    }

    if let Some(t) = &app.setup_task {
        let r = center(area, 70, 10);
        f.render_widget(Clear, r);
        f.render_widget(Block::default().borders(Borders::ALL).title(" Setup "), r);
        let inner = Rect::new(
            r.x + 1,
            r.y + 1,
            r.width.saturating_sub(2),
            r.height.saturating_sub(2),
        );
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(1),
            ])
            .split(inner);
        f.render_widget(Paragraph::new(t.step.as_str()), rows[0]);
        f.render_widget(
            Gauge::default()
                .ratio(t.progress as f64)
                .gauge_style(Style::default().fg(Color::Cyan)),
            rows[1],
        );
        let logs: Vec<ListItem> = t
            .logs
            .iter()
            .map(|l| {
                ListItem::new(Line::from(Span::styled(
                    l.clone(),
                    Style::default().fg(Color::DarkGray),
                )))
            })
            .collect();
        f.render_widget(List::new(logs), rows[2]);
    }
}

fn center(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width);
    let h = h.min(area.height);
    Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    )
}

fn main_loop(term: &mut DefaultTerminal) -> Result<(), String> {
    let mut app = App::new();
    loop {
        if app.quit {
            return Ok(());
        }
        app.tick();
        term.draw(|f| render(f, &mut app))
            .map_err(|e| e.to_string())?;
        if ratatui::crossterm::event::poll(Duration::from_millis(250)).map_err(|e| e.to_string())?
            && let ratatui::crossterm::event::Event::Key(k) =
                ratatui::crossterm::event::read().map_err(|e| e.to_string())?
            && k.kind == KeyEventKind::Press
        {
            handle_key(&mut app, k.code);
        }
    }
}

pub fn run() -> i32 {
    let mut term = ratatui::init();
    let r = main_loop(&mut term);
    ratatui::restore();
    if let Err(e) = r {
        eprintln!("error: {e}");
        return 1;
    }
    0
}
