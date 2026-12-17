//! Settings and model profiles — backward-compatible with existing JSON files.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub fn root() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join("local-llm")
}
pub fn models_dir() -> PathBuf {
    root().join("models").join("gguf")
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(default)]
pub struct ModelProfile {
    pub name: String,
    pub is_remote: bool,
    /// Local: filename or path to GGUF. Remote: model ID sent in the API request.
    pub model: String,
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
    /// Local only: extra CLI args passed to llama-server.
    pub extra_args: String,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            name: crate::server::MODEL_NAME.into(),
            is_remote: false,
            model: crate::server::MODEL_FILE.into(),
            mmproj: String::new(),
            use_script: true,
            port: crate::server::PORT,
            base_url: String::new(),
            api_key: String::new(),
            default_ctx: 131072,
            extra_args: String::new(),
        }
    }
}

impl ModelProfile {
    pub fn api_model_id(&self) -> &str {
        if self.is_remote {
            if self.model.is_empty() { "default" } else { &self.model }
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
        if s.profiles.is_empty() {
            s.profiles.push(ModelProfile::default());
        }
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
    pub fn profile(&self) -> &ModelProfile {
        &self.profiles[self.active_profile.min(self.profiles.len() - 1)]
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