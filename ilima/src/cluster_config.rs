use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Optional per-model overrides applied when a discovered model path or filename
/// contains the map key (case-insensitive substring; longest match wins).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelOverride {
    pub tensor_split: Option<String>,
    pub ctx_size: Option<u32>,
    pub ngl: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub reasoning_budget: Option<i32>,
    pub n_cpu_moe: Option<u32>,
    pub cache_reuse: Option<u32>,
    pub draft_model: Option<String>,
    pub spec_type: Option<String>,
    pub draft_max: Option<u32>,
    pub extra_server_args: Option<Vec<String>>,
}

/// Settings for running one big model across several machines with llama.cpp.
/// Loaded from a JSON file (default: `ilima.json` in the working directory).
/// Any field missing from the JSON file uses the default value below.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterConfig {
    /// Folder that contains llama-server(.exe) and rpc-server(.exe).
    /// Native Windows example: "C:\\llama.cpp"
    /// WSL example (must be an absolute Linux path, no $HOME): "/home/me/llama.cpp/build/bin"
    pub llama_bin_dir: String,
    /// true = run the llama.cpp binaries inside WSL. false = run native binaries.
    pub use_wsl: bool,
    /// Model to load automatically when `ilima start` runs. null = wait for the dashboard.
    pub model_path: Option<String>,
    /// Directories (or direct `.gguf` file paths) scanned recursively for models
    /// (used by `/api/models` and `/v1/models`).
    pub models_dirs: Vec<String>,
    /// Optional per-model setting overrides keyed by case-insensitive substring match
    /// against the model path or filename (longest matching key wins).
    pub model_overrides: HashMap<String, ModelOverride>,
    /// Worker rpc-server addresses, e.g. ["192.168.1.50:50052"].
    /// If empty, Ilima uses peers discovered on the network with `rpc_port`.
    pub workers: Vec<String>,
    /// Port used by rpc-server on workers.
    pub rpc_port: u16,
    /// Port used by llama-server on the Queen.
    pub server_port: u16,
    /// Value for --tensor-split, e.g. "35,65". If null, Ilima computes an N-node split automatically.
    pub tensor_split: Option<String>,
    /// Number of layers to put on GPUs (99 = all).
    pub ngl: u32,
    /// Context size in tokens.
    pub ctx_size: u32,
    /// Optional small draft model for speculative decoding (same model family as the main model, or standalone drafter GGUF).
    pub draft_model: Option<String>,
    pub draft_max: u32,
    pub draft_min: u32,
    /// Device for the draft model, e.g. "Vulkan0". null = auto-pin to Queen's best local discrete GPU.
    pub draft_device: Option<String>,
    /// Speculative decoding type for llama-server (--spec-type), e.g. "draft-mtp", "draft-dflash2", "ngram-mod".
    pub spec_type: Option<String>,
    /// Reasoning effort passed to llama-server chat template (--reasoning-effort): "minimal", "low", "medium", "high", "xhigh".
    pub reasoning_effort: Option<String>,
    /// Token budget for thinking (--reasoning-budget): -1 for unrestricted, 0 to disable, N > 0 for cap.
    pub reasoning_budget: Option<i32>,
    /// For MoE models: keep the experts of this many layers on the CPU (--n-cpu-moe).
    pub n_cpu_moe: Option<u32>,
    /// Number of parallel request slots in llama-server.
    pub parallel_slots: u32,
    /// Value for --cache-reuse (reuse chat history between questions). 0 = do not pass the flag.
    pub cache_reuse: u32,
    /// How long to wait for llama-server to finish loading (seconds).
    pub load_timeout_secs: u64,
    /// Max tokens generated per answer.
    pub max_tokens: u32,
    /// Extra raw arguments appended to the llama-server command line.
    pub extra_server_args: Vec<String>,
    /// Queen's local GPU VRAM in MB (0 = auto-detect via `llama-server --list-devices`).
    pub local_vram_mb: u64,
    /// If true, only use --rpc workers when the model is too large to fit in local_vram_mb.
    pub auto_rpc: bool,
    /// If true, automatically start a local rpc-server in the background when ilima starts.
    pub auto_start_rpc_worker: bool,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            llama_bin_dir: "C:\\llama.cpp".to_string(),
            use_wsl: false,
            model_path: None,
            models_dirs: vec!["models".to_string()],
            model_overrides: HashMap::new(),
            workers: Vec::new(),
            rpc_port: 50052,
            server_port: 8081,
            tensor_split: None,
            ngl: 99,
            ctx_size: 8192,
            draft_model: None,
            draft_max: 3,
            draft_min: 0,
            draft_device: None,
            spec_type: None,
            reasoning_effort: None,
            reasoning_budget: None,
            n_cpu_moe: None,
            parallel_slots: 1,
            cache_reuse: 256,
            load_timeout_secs: 900,
            max_tokens: 1024,
            extra_server_args: Vec::new(),
            local_vram_mb: 0,
            auto_rpc: true,
            auto_start_rpc_worker: true,
        }
    }
}

impl ClusterConfig {
    /// Load the config from a JSON file. If the file is missing or invalid, use defaults.
    pub fn load(path: &str) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let clean = text.trim_start_matches('\u{feff}');
                match serde_json::from_str::<ClusterConfig>(clean) {
                    Ok(cfg) => {
                        println!("Loaded cluster config from {}", path);
                        cfg
                    }
                    Err(e) => {
                        eprintln!("Invalid cluster config {}: {}. Using defaults.", path, e);
                        Self::default()
                    }
                }
            }
            Err(_) => {
                println!("No cluster config found at {}. Using defaults.", path);
                Self::default()
            }
        }
    }

    /// Return the longest matching `ModelOverride` for `model_path` (case-insensitive substring).
    pub fn matching_model_override(&self, model_path: &str) -> Option<&ModelOverride> {
        let lower_path = model_path.to_ascii_lowercase();
        let lower_name = Path::new(model_path)
            .file_name()
            .and_then(|f| f.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        self.model_overrides
            .iter()
            .filter(|(key, _)| {
                let k = key.to_ascii_lowercase();
                !k.is_empty() && (lower_name.contains(&k) || lower_path.contains(&k))
            })
            .max_by_key(|(key, _)| key.len())
            .map(|(_, ov)| ov)
    }

    /// Return a cloned `ClusterConfig` with any matching `model_overrides` entry applied.
    pub fn effective_for_model(&self, model_path: &str) -> ClusterConfig {
        let mut eff = self.clone();
        if let Some(ov) = self.matching_model_override(model_path) {
            if let Some(v) = &ov.tensor_split {
                eff.tensor_split = Some(v.clone());
            }
            if let Some(v) = ov.ctx_size {
                eff.ctx_size = v;
            }
            if let Some(v) = ov.ngl {
                eff.ngl = v;
            }
            if let Some(v) = &ov.reasoning_effort {
                eff.reasoning_effort = Some(v.clone());
            }
            if let Some(v) = ov.reasoning_budget {
                eff.reasoning_budget = Some(v);
            }
            if let Some(v) = ov.n_cpu_moe {
                eff.n_cpu_moe = Some(v);
            }
            if let Some(v) = ov.cache_reuse {
                eff.cache_reuse = v;
            }
            if let Some(v) = &ov.draft_model {
                eff.draft_model = Some(v.clone());
            }
            if let Some(v) = &ov.spec_type {
                eff.spec_type = Some(v.clone());
            }
            if let Some(v) = ov.draft_max {
                eff.draft_max = v;
            }
            if let Some(v) = &ov.extra_server_args {
                eff.extra_server_args = v.clone();
            }
        }
        eff
    }

    /// Full path to a llama.cpp binary, e.g. binary("llama-server").
    pub fn binary(&self, name: &str) -> String {
        if self.use_wsl {
            format!("{}/{}", self.llama_bin_dir.trim_end_matches('/'), name)
        } else {
            let file_name = if cfg!(windows) {
                format!("{}.exe", name)
            } else {
                name.to_string()
            };
            let primary = Path::new(&self.llama_bin_dir).join(&file_name);
            if !primary.exists() && name == "rpc-server" {
                let alt = Path::new(&self.llama_bin_dir).join(if cfg!(windows) {
                    "ggml-rpc-server.exe"
                } else {
                    "ggml-rpc-server"
                });
                if alt.exists() {
                    return alt.to_string_lossy().to_string();
                }
            }
            primary.to_string_lossy().to_string()
        }
    }

    /// Discover all `.gguf` and `.bin` models across `models_dirs` and `model_path`.
    /// Entries in `models_dirs` may be directories (scanned recursively up to depth 4) or
    /// direct `.gguf`/`.bin` file paths.
    /// Returns a deduplicated list of `(file_name, full_path_string)`.
    pub fn discover_models(&self) -> Vec<(String, String)> {
        let mut found: Vec<(String, String)> = Vec::new();
        let mut entries = self.models_dirs.clone();
        if !entries.iter().any(|d| d == "models") {
            entries.push("models".to_string());
        }
        if let Some(mp) = &self.model_path {
            let p = Path::new(mp);
            if p.exists() {
                Self::maybe_add_model_file(p, &mut found);
                if let Some(parent) = p.parent() {
                    let parent_str = parent.to_string_lossy().to_string();
                    if !parent_str.is_empty() && !entries.contains(&parent_str) {
                        entries.push(parent_str);
                    }
                }
            }
        }

        const MAX_SCAN_DEPTH: usize = 4;
        for entry in entries {
            let path = Path::new(&entry);
            if path.is_file() {
                Self::maybe_add_model_file(path, &mut found);
            } else if path.is_dir() {
                Self::scan_dir_for_models(path, 0, MAX_SCAN_DEPTH, &mut found);
            }
        }
        found
    }

    fn maybe_add_model_file(path: &Path, found: &mut Vec<(String, String)>) {
        let Some(fname) = path.file_name().and_then(|f| f.to_str()) else {
            return;
        };
        let lower_fname = fname.to_ascii_lowercase();
        if !(lower_fname.ends_with(".gguf") || lower_fname.ends_with(".bin")) {
            return;
        }
        // Skip multimodal vision projectors (mmproj-*), standalone drafters (mtp-*, dflash-*),
        // and non-initial shards (*-00002-of-00003.gguf).
        if lower_fname.starts_with("mmproj")
            || lower_fname.starts_with("mtp-")
            || lower_fname.starts_with("dflash-")
        {
            return;
        }
        if lower_fname.contains("-of-") && !lower_fname.contains("-00001-of-") {
            return;
        }
        let full = path.to_string_lossy().to_string();
        if !found.iter().any(|(existing_name, _)| existing_name.eq_ignore_ascii_case(fname)) {
            found.push((fname.to_string(), full));
        }
    }

    fn scan_dir_for_models(
        dir: &Path,
        depth: usize,
        max_depth: usize,
        found: &mut Vec<(String, String)>,
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if ft.is_file() {
                Self::maybe_add_model_file(&path, found);
            } else if ft.is_dir() && depth < max_depth {
                let is_hidden = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .map(|n| n.starts_with('.'))
                    .unwrap_or(false);
                if !is_hidden {
                    Self::scan_dir_for_models(&path, depth + 1, max_depth, found);
                }
            }
        }
    }

    /// Resolve a model name or path (e.g. from `/v1/chat/completions` or `/api/models/load`)
    /// to an existing file path on disk.
    pub fn resolve_model_path(&self, raw: &str) -> String {
        if Path::new(raw).exists() {
            return raw.to_string();
        }
        for (fname, full_path) in self.discover_models() {
            if fname.eq_ignore_ascii_case(raw) || full_path.eq_ignore_ascii_case(raw) {
                return full_path;
            }
        }
        format!("models/{}", raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> std::path::PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ilima_test_{}_{}", label, stamp));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_discover_models_recursive_and_direct_file_paths() {
        let root = make_temp_dir("discover");
        let deep = root.join("family").join("variant");
        let hidden = root.join(".hidden");
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::create_dir_all(&hidden).unwrap();

        let direct_file = root.join("Direct-Shard-00001-of-00002.gguf");
        let second_shard = root.join("Direct-Shard-00002-of-00002.gguf");
        let nested_model = deep.join("Nested-Model-Q4_K_M.gguf");
        let dflash = deep.join("dflash-Nested-Model.gguf");
        let mmproj = deep.join("mmproj-Nested-Model.gguf");
        let mtp = deep.join("mtp-Nested-Model.gguf");
        let hidden_model = hidden.join("Should-Skip.gguf");

        for f in [
            &direct_file,
            &second_shard,
            &nested_model,
            &dflash,
            &mmproj,
            &mtp,
            &hidden_model,
        ] {
            std::fs::write(f, b"gguf").unwrap();
        }

        let mut cfg = ClusterConfig::default();
        cfg.models_dirs = vec![
            root.join("family").to_string_lossy().to_string(),
            direct_file.to_string_lossy().to_string(),
        ];

        let names: Vec<String> = cfg.discover_models().into_iter().map(|(n, _)| n).collect();
        assert!(names.contains(&"Direct-Shard-00001-of-00002.gguf".to_string()));
        assert!(names.contains(&"Nested-Model-Q4_K_M.gguf".to_string()));
        assert!(!names.contains(&"Direct-Shard-00002-of-00002.gguf".to_string()));
        assert!(!names.contains(&"dflash-Nested-Model.gguf".to_string()));
        assert!(!names.contains(&"mmproj-Nested-Model.gguf".to_string()));
        assert!(!names.contains(&"mtp-Nested-Model.gguf".to_string()));
        assert!(!names.contains(&"Should-Skip.gguf".to_string()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_effective_for_model_longest_key_wins_and_inherits_defaults() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 65536;
        cfg.tensor_split = Some("35,65".to_string());
        cfg.reasoning_effort = Some("medium".to_string());

        cfg.model_overrides.insert(
            "qwen".to_string(),
            ModelOverride {
                reasoning_effort: Some("low".to_string()),
                ..Default::default()
            },
        );
        cfg.model_overrides.insert(
            "qwen4-35b".to_string(),
            ModelOverride {
                reasoning_effort: Some("high".to_string()),
                n_cpu_moe: Some(12),
                ..Default::default()
            },
        );

        let eff = cfg.effective_for_model("/models/Qwen4-35B-A3B-UD-Q4_K_M.gguf");
        assert_eq!(eff.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(eff.n_cpu_moe, Some(12));
        // Unset override fields inherit global defaults
        assert_eq!(eff.ctx_size, 65536);
        assert_eq!(eff.tensor_split.as_deref(), Some("35,65"));

        let fallback = cfg.effective_for_model("/models/Other-Model.gguf");
        assert_eq!(fallback.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(fallback.n_cpu_moe, None);
    }
}
