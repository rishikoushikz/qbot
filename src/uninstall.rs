//! Removing installed models and their caches, without touching anything else.
//!
//! Only paths inside `~/local-llm` that qbot made are removed (a Glimmer folder somebody else
//! built is refused), the running server is stopped first, and OpenCode's config only loses the
//! model entries qbot added. Weights are re-downloadable; `opencode.json` gets a `.bak`.
use crate::models::{self, ModelKind};
use crate::setup::{self, Progress};
use crate::store::{self, Settings};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub struct Target {
    pub kind: ModelKind,
    pub paths: Vec<PathBuf>,
}

/// Every install qbot can see, with what it would remove and how much that is.
pub fn targets(kinds: &[ModelKind]) -> Vec<Target> {
    kinds
        .iter()
        .copied()
        .filter(|k| k.has_files())
        .map(|kind| {
            let paths: Vec<PathBuf> = kind
                .owned_paths()
                .into_iter()
                .filter(|p| p.exists())
                .collect();
            Target { kind, paths }
        })
        .collect()
}

/// The Hugging Face cache folders the Muse releases use (the current EXL3 pack and its
/// drafter, then the Basalt packs and the pre-Basalt drafter an upgrade may still carry).
fn muse_cache_names() -> [&'static str; 5] {
    [
        "models--Honkware--Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw",
        "models--Honkware--Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw",
        "models--nokeepai--Muse-Glimmer-1.5-30B-Unbound-Basalt",
        "models--mehultex--Muse-Glimmer-1.5-30B-Uncensored-Basalt",
        "models--aktor-lab--Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed",
    ]
}

/// The caches that belong to these models (Hugging Face) and, when asked, the shared ones.
pub fn cache_paths(kinds: &[ModelKind], cache_all: bool) -> Vec<PathBuf> {
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let mut out = Vec::new();
    if kinds.contains(&ModelKind::Muse) {
        let hub = home.join(".cache/huggingface/hub");
        out.extend(muse_cache_names().map(|n| hub.join(n)));
    }
    if cache_all {
        out.push(home.join(".cache/uv"));
        out.push(home.join(".cache/pip"));
    }
    out.into_iter().filter(|p| p.exists()).collect()
}

/// Models that stay on disk because they were not selected for removal.
fn remaining_kinds(kinds: &[ModelKind]) -> Vec<ModelKind> {
    ModelKind::ALL
        .into_iter()
        .filter(|k| !kinds.contains(k) && k.has_files())
        .collect()
}

/// The shared Basalt runtime goes only when the user asked for it (or `all --engine`) and no
/// unselected model still needs it.
fn engine_wanted(engine: bool, remaining: &[ModelKind]) -> bool {
    engine && remaining.is_empty()
}

fn engine_paths(kinds: &[ModelKind], engine: bool) -> Vec<PathBuf> {
    if !engine_wanted(engine, &remaining_kinds(kinds)) {
        return Vec::new();
    }
    let basalt = store::root().join("basalt");
    basalt.exists().then_some(basalt).into_iter().collect()
}

fn keep_note(engine: bool, remaining: &[ModelKind]) -> Option<String> {
    if !engine || remaining.is_empty() {
        return None;
    }
    let names: Vec<&str> = remaining.iter().map(|k| k.label()).collect();
    Some(format!(
        "Basalt is kept: {} still uses it.",
        names.join(" and ")
    ))
}

/// Why `--engine` won't remove the runtime, when another model still needs it.
pub fn engine_keep_note(kinds: &[ModelKind], engine: bool) -> Option<String> {
    keep_note(engine, &remaining_kinds(kinds))
}

/// What would be removed, for a confirmation before anything is deleted.
pub fn manifest(kinds: &[ModelKind], cache_all: bool, engine: bool) -> Vec<(String, PathBuf, u64)> {
    let mut out = Vec::new();
    for t in targets(kinds) {
        for p in &t.paths {
            out.push((t.kind.label().to_string(), p.clone(), models::size_of(p)));
        }
    }
    for p in engine_paths(kinds, engine) {
        out.push(("engine".into(), p.clone(), models::size_of(&p)));
    }
    for p in cache_paths(kinds, cache_all) {
        out.push(("cache".into(), p.clone(), models::size_of(&p)));
    }
    out
}

fn stop_servers(kinds: &[ModelKind], p: &mut dyn Progress) -> Result<(), String> {
    let settings = Settings::load();
    let mut stopped = Vec::new();
    for prof in settings
        .profiles
        .iter()
        .filter(|p| kinds.iter().any(|k| k.owns_profile(p)))
    {
        if prof.is_remote {
            continue;
        }
        if let Some(pid) = crate::server::find_pid(prof.port, &prof.model) {
            p.log(format!("Stopping {} (pid {pid})…", prof.name));
            unsafe { libc::kill(pid, libc::SIGINT) };
            stopped.push((pid, prof.port, prof.model.clone()));
        }
    }
    for (pid, port, model) in stopped {
        let t0 = Instant::now();
        while crate::server::find_pid(port, &model).is_some() {
            if t0.elapsed() > Duration::from_secs(15) {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                std::thread::sleep(Duration::from_millis(500));
                if crate::server::find_pid(port, &model).is_some() {
                    return Err(format!(
                        "The running model (pid {pid}) wouldn't stop, so nothing was deleted. Stop it with `qbot stop`, then try again."
                    ));
                }
                break;
            }
            let _ = p;
            std::thread::sleep(Duration::from_millis(300));
        }
    }
    Ok(())
}

fn inside(path: &Path, root: &Path) -> bool {
    let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let r = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    p != r && p.starts_with(&r)
}

/// Removes the chosen models, their caches and their OpenCode entries.
pub fn run(
    kinds: &[ModelKind],
    cache_all: bool,
    engine: bool,
    p: &mut dyn Progress,
) -> Result<(), String> {
    if kinds.is_empty() && !engine {
        return Err("nothing was chosen".into());
    }
    let root = store::root();
    let _lock = setup::Lock::acquire()?;
    // The engine on its own is not behind a selected profile, so make sure nothing serves from it.
    if kinds.is_empty() {
        for prof in Settings::load().profiles.iter().filter(|p| !p.is_remote) {
            if let Some(pid) = crate::server::find_pid(prof.port, &prof.model) {
                return Err(format!(
                    "{} is still running (pid {pid}); stop it with `qbot stop`, then try again.",
                    prof.name
                ));
            }
        }
    }
    // Refuse somebody else's Glimmer folders before anything is changed.
    if kinds.contains(&ModelKind::Muse) {
        let mut dirs = vec![crate::muse::folder()];
        dirs.extend(crate::muse::legacy_paths());
        for dir in dirs {
            if dir.exists() && !crate::muse::owns(&dir) {
                return Err(format!(
                    "{} wasn't made by qbot (no {}). Move it away yourself, then uninstall.",
                    dir.display(),
                    crate::muse::MARK
                ));
            }
        }
    }

    stop_servers(kinds, p)?;

    let mut removed = 0u64;
    for t in targets(kinds) {
        p.step(format!("Removing {}…", t.kind.label()));
        for path in t.paths {
            if !inside(&path, &root) {
                p.log(format!(
                    "Skipped {}: it isn't inside ~/local-llm.",
                    path.display()
                ));
                continue;
            }
            let bytes = models::size_of(&path);
            let r = if path.is_dir() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
            match r {
                Ok(()) => {
                    removed += bytes;
                    p.log(format!(
                        "Removed {} ({})",
                        path.display(),
                        models::human_bytes(bytes)
                    ));
                }
                Err(e) => return Err(format!("Couldn't remove {}: {e}", path.display())),
            }
        }
    }

    // The shared Basalt runtime, only when asked for and no other model needs it.
    if let Some(note) = engine_keep_note(kinds, engine) {
        p.log(note);
    }
    for path in engine_paths(kinds, engine) {
        let bytes = models::size_of(&path);
        match std::fs::remove_dir_all(&path) {
            Ok(()) => {
                removed += bytes;
                p.log(format!(
                    "Removed the Basalt engine {} ({})",
                    path.display(),
                    models::human_bytes(bytes)
                ));
            }
            Err(e) => p.log(format!("Couldn't remove {}: {e}", path.display())),
        }
    }

    // Profiles: only the ones qbot wrote for these models.
    let mut settings = Settings::load();
    let before = settings.profiles.len();
    let active = settings.active_profile;
    settings
        .profiles
        .retain(|prof| !kinds.iter().any(|k| k.owns_profile(prof)));
    if settings.profiles.len() != before {
        settings.active_profile = if active >= settings.profiles.len() {
            0
        } else {
            active
        };
        settings.save();
        p.log(format!(
            "Removed {} model profile(s) from ~/local-llm/panel-state.json.",
            before - settings.profiles.len()
        ));
    }

    // OpenCode: only our model entries; other providers and settings stay.
    let mut changed = false;
    if kinds.contains(&ModelKind::Qwen4) {
        changed |= setup::remove_opencode_models("basalt", &["qwen4-unbound"]);
    }
    if kinds.contains(&ModelKind::Muse) {
        changed |= setup::remove_opencode_models("glimmer", &["glimmer"]);
    }
    if changed {
        p.log("Removed the model from ~/.config/opencode/opencode.json (a .bak was kept).".into());
    }

    for path in cache_paths(kinds, cache_all) {
        let bytes = models::size_of(&path);
        match std::fs::remove_dir_all(&path) {
            Ok(()) => {
                removed += bytes;
                p.log(format!(
                    "Cleared cache {} ({})",
                    path.display(),
                    models::human_bytes(bytes)
                ));
            }
            Err(e) => p.log(format!("Couldn't clear {}: {e}", path.display())),
        }
    }

    p.progress(
        1.0,
        format!("Uninstalled. {} freed.", models::human_bytes(removed)),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_paths_inside_the_root_are_deleted() {
        let base = std::env::temp_dir().join(format!("qbot-uninstall-{}", std::process::id()));
        let root = base.join("local-llm");
        let outside = base.join("keep.txt");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&outside, "keep me").unwrap();
        assert!(inside(&root.join("models"), &root));
        assert!(!inside(&outside, &root));
        assert!(!inside(&root, &root));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cache_list_names_the_muse_repositories() {
        let names = muse_cache_names();
        assert_eq!(names.len(), 5);
        assert!(names.iter().all(|n| n.contains("Muse-Glimmer")));
        assert!(names[0].starts_with("models--Honkware--Muse-Glimmer-1.5-30B-Uncensored-exl3"));
    }

    #[test]
    fn the_engine_goes_only_when_asked_and_unused() {
        let none: [ModelKind; 0] = [];
        assert!(!engine_wanted(false, &none), "not asked for");
        assert!(engine_wanted(true, &none), "asked for, nothing else left");
        assert!(
            !engine_wanted(true, &[ModelKind::Qwen4]),
            "Qwen4 still uses it"
        );
        assert!(
            !engine_wanted(true, &[ModelKind::Muse]),
            "Muse still uses it"
        );
    }

    #[test]
    fn the_keep_note_names_the_model_that_stays() {
        assert!(!keep_note(true, &[]).is_some());
        assert!(keep_note(false, &[ModelKind::Qwen4]).is_none());
        assert_eq!(
            keep_note(true, &[ModelKind::Qwen4]).unwrap(),
            "Basalt is kept: Qwen4 35B Unbound still uses it."
        );
    }
}
