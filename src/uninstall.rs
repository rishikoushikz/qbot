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

/// The Hugging Face cache folders the Muse releases use (the current Basalt pack, then the two
/// pre-Basalt repositories an upgrade may still carry).
fn muse_cache_names() -> [&'static str; 3] {
    [
        "models--mehultex--Muse-Glimmer-1.5-30B-Uncensored-Basalt",
        "models--Honkware--Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-3.0bpw",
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

/// The Basalt runtime is shared by both models: it goes only when neither stays installed.
fn shared_paths(kinds: &[ModelKind]) -> Vec<PathBuf> {
    let mut needed = ModelKind::ALL
        .into_iter()
        .filter(|k| !kinds.contains(k) && k.has_files());
    if needed.next().is_some() {
        return Vec::new();
    }
    let basalt = store::root().join("basalt");
    basalt.exists().then_some(basalt).into_iter().collect()
}

/// What would be removed, for a confirmation before anything is deleted.
pub fn manifest(kinds: &[ModelKind], cache_all: bool) -> Vec<(String, PathBuf, u64)> {
    let mut out = Vec::new();
    for t in targets(kinds) {
        for p in &t.paths {
            out.push((t.kind.label().to_string(), p.clone(), models::size_of(p)));
        }
    }
    for p in shared_paths(kinds) {
        out.push(("shared".into(), p.clone(), models::size_of(&p)));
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
pub fn run(kinds: &[ModelKind], cache_all: bool, p: &mut dyn Progress) -> Result<(), String> {
    if kinds.is_empty() {
        return Err("nothing was chosen".into());
    }
    let root = store::root();
    let _lock = setup::Lock::acquire()?;
    // Refuse somebody else's Glimmer folders before anything is changed.
    if kinds.contains(&ModelKind::Muse) {
        for dir in [crate::muse::folder(), crate::muse::legacy_folder()] {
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

    // The shared Basalt runtime, only once neither model needs it.
    for path in shared_paths(kinds) {
        let bytes = models::size_of(&path);
        match std::fs::remove_dir_all(&path) {
            Ok(()) => {
                removed += bytes;
                p.log(format!(
                    "Removed the shared Basalt runtime {} ({})",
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
        assert_eq!(names.len(), 3);
        assert!(names.iter().all(|n| n.contains("Muse-Glimmer")));
        assert!(names[0].starts_with("models--mehultex--"));
    }
}
