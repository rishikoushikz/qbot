//! Settings and model profiles — backward-compatible with existing JSON files.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub fn root() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join("local-llm")
}
pub fn models_dir() -> PathBuf {
    root().join("models").join("gguf")
}

/// Which engine runs a local model. Older settings files have no `engine` field: they were
/// written when qbot only knew Basalt, so `Basalt` is the default. `Exl3` marks the old
/// TabbyAPI build of Muse Glimmer (its profiles are asked to reinstall); `Glimmer` marks the
/// current native glimmer-exl3-cpp build.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    #[default]
    Basalt,
    Glimmer,
    Exl3,
    Llama,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(default)]
pub struct ModelProfile {
    pub name: String,
    pub is_remote: bool,
    /// Local: filename or path to GGUF. Remote: model ID sent in the API request.
    pub model: String,
    /// Local: the engine that serves the model (Basalt, Muse Glimmer's engine, or llama.cpp).
    pub engine: Engine,
    /// Local only: optional mmproj filename/path.
    pub mmproj: String,
    /// Local only: use `~/local-llm/start-server.sh` instead of launching `llama-server` directly.
    pub use_script: bool,
    /// Local: port (default 8080). Ignored for remote.
    pub port: u16,
    /// Remote only: OpenAI-compatible base URL, e.g. `http://127.0.0.1:11434/v1`.
    pub base_url: String,
    /// Remote only: optional Bearer API key.
    pub api_key: String,
    /// Context length for remote endpoints (or default for custom local models).
    pub default_ctx: u64,
    /// Muse Glimmer's preset: "", "fast", "low" or "safe" (Automatic when empty).
    pub preset: String,
    /// Local only: extra CLI args passed to llama-server.
    pub extra_args: String,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            name: crate::server::MODEL_NAME.into(),
            is_remote: false,
            model: crate::server::MODEL_FILE.into(),
            engine: Engine::Basalt,
            mmproj: String::new(),
            use_script: true,
            port: crate::server::PORT,
            base_url: String::new(),
            api_key: String::new(),
            default_ctx: 131072,
            preset: String::new(),
            extra_args: String::new(),
        }
    }
}

impl ModelProfile {
    /// The engine that really runs this profile, tolerating settings written before `engine`
    /// existed (a local script meant Basalt; no script meant llama.cpp).
    pub fn engine(&self) -> Engine {
        if self.is_remote {
            return Engine::Llama;
        }
        match self.engine {
            Engine::Glimmer => Engine::Glimmer,
            Engine::Exl3 => Engine::Exl3,
            _ if self.use_script => Engine::Basalt,
            _ => Engine::Llama,
        }
    }

    /// Whether this profile is Muse Glimmer, on either engine.
    pub fn is_glimmer(&self) -> bool {
        matches!(self.engine(), Engine::Glimmer | Engine::Exl3)
    }

    /// The launcher, relative to `~/local-llm`.
    pub fn script_rel(&self) -> &'static str {
        match self.engine() {
            Engine::Exl3 => "tabbyapi/start-tabby.sh",
            Engine::Glimmer => "glimmer-exl3-cpp/start-glimmer.sh",
            Engine::Basalt => "start-server.sh",
            Engine::Llama => "",
        }
    }

    pub fn api_model_id(&self) -> &str {
        if self.is_remote {
            if self.model.is_empty() {
                "default"
            } else {
                &self.model
            }
        } else if self.is_glimmer() {
            crate::muse::ID
        } else if self.use_script {
            "qwen4-unbound"
        } else if self.model.is_empty() {
            "local-model"
        } else {
            &self.model
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Settings {
    pub ctx: u64,
    #[serde(default = "default_idle_mins")]
    pub idle_unload_mins: u32,
    #[serde(default = "default_true")]
    pub auto_start: bool,
    pub profiles: Vec<ModelProfile>,
    pub active_profile: usize,
    pub recent: Vec<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_true() -> bool {
    true
}
fn default_idle_mins() -> u32 {
    20
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ctx: 131072,
            idle_unload_mins: 20,
            auto_start: true,
            profiles: vec![ModelProfile::default()],
            active_profile: 0,
            recent: vec![],
            extra: Default::default(),
        }
    }
}

impl Settings {
    fn path() -> PathBuf {
        root().join("panel-state.json")
    }
    pub fn load() -> Self {
        let mut s: Self = std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        // (kept empty on purpose: uninstalling every model must stay uninstalled)
        if s.active_profile >= s.profiles.len() {
            s.active_profile = 0;
        }
        s
    }
    pub fn save(&self) {
        let _ = std::fs::create_dir_all(root());
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let tmp = Self::path().with_extension("json.tmp");
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(tmp, Self::path());
            }
        }
    }
    /// The active profile, or a sensible default when no model is installed.
    pub fn profile(&self) -> ModelProfile {
        self.profiles
            .get(self.active_profile)
            .or_else(|| self.profiles.first())
            .cloned()
            .unwrap_or_default()
    }

    pub fn has_models(&self) -> bool {
        !self.profiles.is_empty()
    }
}

pub fn fmt_k(n: u64) -> String {
    if n >= 10_240 {
        format!("{:.0}K", n as f64 / 1024.0)
    } else if n >= 1024 {
        format!("{:.1}K", n as f64 / 1024.0)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_settings_get_the_basalt_engine() {
        let p: ModelProfile = serde_json::from_str(
            r#"{"name":"Qwen4 35B Unbound","is_remote":false,"model":"Qwen4.basalt","mmproj":"","use_script":true,"port":1200,"base_url":"","api_key":"","default_ctx":131072,"extra_args":""}"#,
        )
        .unwrap();
        assert_eq!(p.engine, Engine::Basalt);
        assert_eq!(p.engine(), Engine::Basalt);
        assert_eq!(p.api_model_id(), "qwen4-unbound");
    }

    #[test]
    fn an_empty_profile_list_stays_empty() {
        let s = Settings {
            profiles: vec![],
            active_profile: 3,
            ..Default::default()
        };
        assert!(!s.has_models());
        // The default is only a fallback for callers, never written back.
        assert_eq!(s.profile().name, crate::server::MODEL_NAME);
    }
}
