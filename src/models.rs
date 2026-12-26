//! The models qbot can install: what each one is, how big it is and whether it's here.
//!
//! Both models run on Basalt (`~/local-llm/basalt`): Qwen4 from `~/local-llm/models`, Muse
//! Glimmer 1.5 30B from its own `~/local-llm/glimmer-basalt` folder (see [`crate::muse`]).
use crate::muse;
use crate::server;
use crate::store::{self, Engine, ModelProfile};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    Qwen4,
    Muse,
}

impl ModelKind {
    pub const ALL: [ModelKind; 2] = [ModelKind::Qwen4, ModelKind::Muse];

    pub fn label(self) -> &'static str {
        match self {
            ModelKind::Qwen4 => "Qwen4 35B Unbound",
            ModelKind::Muse => "Muse Glimmer 1.5 30B",
        }
    }

    pub fn blurb(self) -> &'static str {
        match self {
            ModelKind::Qwen4 => "Basalt engine · NVFP4 · ~34 GB · fast coding",
            ModelKind::Muse => "Basalt engine · NVFP4 · ~19 GB · drafter bundled",
        }
    }

    /// Roughly what an install takes on disk, for the picker.
    pub fn approx_bytes(self) -> u64 {
        match self {
            ModelKind::Qwen4 => 36_500_000_000,
            ModelKind::Muse => 21_500_000_000,
        }
    }

    pub fn parse(s: &str) -> Option<ModelKind> {
        match s.trim().to_lowercase().as_str() {
            "qwen4" | "qwen" | "qwen4-35b" | "basalt" => Some(ModelKind::Qwen4),
            "muse" | "glimmer" | "muse-glimmer" | "muse-glimmer-1.5" => Some(ModelKind::Muse),
            _ => None,
        }
    }

    /// Whether an install of this model is complete.
    pub fn installed(self) -> bool {
        match self {
            ModelKind::Qwen4 => {
                crate::setup::has_basalt_model() || store::root().join("start-server.sh").is_file()
            }
            ModelKind::Muse => muse::is_installed(),
        }
    }

    /// Whether anything qbot may have installed for this model is on disk (a partial download
    /// counts, so uninstall can reclaim it).
    pub fn has_files(self) -> bool {
        self.owned_paths().iter().any(|p| p.exists())
    }

    /// What uninstalling this model removes: every path is inside `~/local-llm`.
    pub fn owned_paths(self) -> Vec<PathBuf> {
        let root = store::root();
        match self {
            ModelKind::Qwen4 => {
                let mut out = vec![
                    root.join("models").join(server::MODEL_FILE),
                    root.join("start-server.sh"),
                    root.join("basalt_config.json"),
                ];
                out.sort();
                out.dedup();
                out
            }
            ModelKind::Muse => {
                // The Basalt engine itself is shared with Qwen4; uninstall keeps it while the
                // other model still needs it. The pre-Basalt engine folder is ours to reclaim.
                vec![muse::folder(), muse::legacy_folder()]
            }
        }
    }

    /// Whether a profile is one qbot wrote for this model (so uninstall removes only its own).
    pub fn owns_profile(self, p: &ModelProfile) -> bool {
        if p.is_remote {
            return false;
        }
        match self {
            ModelKind::Qwen4 => {
                p.engine() == Engine::Basalt
                    && (p.model == server::MODEL_FILE
                        || p.name == server::MODEL_NAME
                        || p.api_model_id() == "qwen4-unbound")
            }
            ModelKind::Muse => {
                p.is_glimmer()
                    || p.model == muse::FOLDER
                    || p.model.starts_with(&format!("{}/", muse::FOLDER))
            }
        }
    }

    pub fn installed_bytes(self) -> u64 {
        self.owned_paths().iter().map(|p| size_of(p)).sum()
    }
}

/// Bytes on disk, following directories but never failing on one that's gone.
pub fn size_of(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0;
    for e in std::fs::read_dir(path).into_iter().flatten().flatten() {
        total += size_of(&e.path());
    }
    total
}

pub fn human_bytes(n: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let n = n as f64;
    if n >= GIB {
        format!("{:.1} GB", n / GIB)
    } else if n >= MIB {
        format!("{:.1} MB", n / MIB)
    } else if n >= KIB {
        format!("{:.1} KB", n / KIB)
    } else {
        format!("{n:.0} B")
    }
}

pub fn installed_all() -> Vec<ModelKind> {
    ModelKind::ALL
        .into_iter()
        .filter(|k| k.has_files())
        .collect()
}

/// Parses `--model` values: `qwen4`, `muse`, `all`, and commas.
pub fn parse_list(values: &[String]) -> Result<Vec<ModelKind>, String> {
    let mut out = Vec::new();
    for v in values {
        for part in v.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            if part.eq_ignore_ascii_case("all") {
                out.extend(ModelKind::ALL);
            } else if let Some(k) = ModelKind::parse(part) {
                out.push(k);
            } else {
                return Err(format!("unknown model '{part}' (use qwen4, muse or all)"));
            }
        }
    }
    out.sort_by_key(|k| ModelKind::ALL.iter().position(|x| x == k).unwrap_or(0));
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names_and_all() {
        assert_eq!(parse_list(&["all".into()]).unwrap().len(), 2);
        assert_eq!(
            parse_list(&["glimmer".into()]).unwrap(),
            vec![ModelKind::Muse]
        );
        assert_eq!(
            parse_list(&["qwen4,muse".into()]).unwrap(),
            vec![ModelKind::Qwen4, ModelKind::Muse]
        );
        assert!(parse_list(&["nope".into()]).is_err());
    }
}
