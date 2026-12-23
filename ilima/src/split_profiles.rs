use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

/// Verified clean split profile saved for a `(model_filename, topology_key)` pair.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct SplitProfile {
    pub tensor_split: String,
    pub n_cpu_moe: Option<u32>,
    pub verified_spill_mb: u64,
    pub updated_ts_ms: u64,
}

/// Actionable optimization recommendation surfaced after a post-load spill check.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct SplitRecommendation {
    pub model: String,
    pub topology_key: String,
    pub reason: String,
    pub current_spill_mb: u64,
    pub current_tensor_split: Option<String>,
    pub recommended_tensor_split: Option<String>,
    pub recommended_n_cpu_moe: Option<u32>,
}

/// Builds a deterministic topology identifier from total VRAM (rounded to nearest GB).
/// Example: Coordinator 16 GB + 1 Worker 8 GB -> `"1w-16g-8g"`.
pub fn topology_key(queen_total_mb: u64, worker_totals_mb: &[u64]) -> String {
    let queen_gb = (queen_total_mb + 512) / 1024;
    if worker_totals_mb.is_empty() {
        return format!("0w-{}g", queen_gb);
    }
    let mut w_gbs: Vec<u64> = worker_totals_mb
        .iter()
        .map(|mb| (mb + 512) / 1024)
        .collect();
    w_gbs.sort_unstable_by(|a, b| b.cmp(a));
    let w_str = w_gbs
        .iter()
        .map(|g| format!("{}g", g))
        .collect::<Vec<_>>()
        .join("-");
    format!("{}w-{}g-{}", worker_totals_mb.len(), queen_gb, w_str)
}

fn profile_key(model_filename: &str, topo: &str) -> String {
    format!("{}|{}", model_filename, topo)
}

/// Persistent JSON-backed store mapping `(model_filename, topology_key)` -> `SplitProfile`.
pub struct SplitProfileStore {
    path: PathBuf,
    profiles: Mutex<HashMap<String, SplitProfile>>,
}

impl SplitProfileStore {
    pub fn new(path: PathBuf) -> Self {
        let profiles = std::fs::read_to_string(&path)
            .ok()
            .and_then(|txt| serde_json::from_str::<HashMap<String, SplitProfile>>(&txt).ok())
            .unwrap_or_default();
        Self {
            path,
            profiles: Mutex::new(profiles),
        }
    }

    pub fn get(&self, model_filename: &str, topo: &str) -> Option<SplitProfile> {
        let key = profile_key(model_filename, topo);
        self.profiles.lock().ok()?.get(&key).cloned()
    }

    pub fn upsert(&self, model_filename: &str, topo: &str, profile: SplitProfile) {
        let key = profile_key(model_filename, topo);
        let snapshot = {
            let Ok(mut map) = self.profiles.lock() else {
                return;
            };
            map.insert(key, profile);
            map.clone()
        };
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Ok(json) = serde_json::to_string_pretty(&snapshot) {
            let tmp_path = self.path.with_extension("json.tmp");
            if std::fs::write(&tmp_path, json.as_bytes()).is_ok() {
                let _ = std::fs::rename(&tmp_path, &self.path);
            } else {
                let _ = std::fs::write(&self.path, json.as_bytes());
            }
        }
    }
}

/// Evaluates steady-state post-load Coordinator WDDM spill and proposes a concrete split
/// or `--n-cpu-moe` adjustment when safe.
#[allow(clippy::too_many_arguments)]
pub fn compute_spill_recommendation(
    model: &str,
    topo: &str,
    current_split: Option<&str>,
    current_n_cpu_moe: Option<u32>,
    is_moe: bool,
    block_count: u32,
    queen_spill_mb: u64,
    worker_free_mb: Option<u64>,
) -> Option<SplitRecommendation> {
    if queen_spill_mb <= 200 {
        return None;
    }

    // 1. Prefer shifting weight to Worker when Worker has >= 600 MB free VRAM headroom
    if let Some(split_str) = current_split {
        let parsed: Option<Vec<u64>> = split_str
            .split(',')
            .map(|s| s.trim().parse::<u64>().ok())
            .collect();
        if let Some(mut parts) = parsed {
            if parts.len() >= 2 && worker_free_mb.unwrap_or(0) >= 600 {
                let last_idx = parts.len() - 1;
                let desired_delta: u64 = if queen_spill_mb >= 1000 { 6 } else { 4 };
                let max_from_queen = parts[last_idx].saturating_sub(40);
                let max_to_worker = 40u64.saturating_sub(parts[0]);
                let delta = desired_delta.min(max_from_queen).min(max_to_worker);

                if delta > 0 {
                    parts[0] += delta;
                    parts[last_idx] -= delta;
                    // Re-normalize defensively so parts always sum to 100
                    let sum_workers: u64 = parts[..last_idx].iter().sum();
                    if sum_workers < 100 {
                        parts[last_idx] = 100 - sum_workers;
                    }
                    let new_split = parts
                        .iter()
                        .map(|p| p.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    return Some(SplitRecommendation {
                        model: model.to_string(),
                        topology_key: topo.to_string(),
                        reason: format!(
                            "Coordinator spilled {} MB to shared RAM while Worker has {} MB free VRAM; shifting +{}% to Worker.",
                            queen_spill_mb,
                            worker_free_mb.unwrap_or(0),
                            delta
                        ),
                        current_spill_mb: queen_spill_mb,
                        current_tensor_split: Some(split_str.to_string()),
                        recommended_tensor_split: Some(new_split),
                        recommended_n_cpu_moe: current_n_cpu_moe,
                    });
                }
            }
        }
    }

    // 2. Otherwise, if the model is MoE, offload +4 additional expert layers to CPU
    if is_moe {
        let cap = block_count.max(4);
        let cur = current_n_cpu_moe.unwrap_or(0);
        let next = cur.saturating_add(4).min(cap);
        if next > cur {
            return Some(SplitRecommendation {
                model: model.to_string(),
                topology_key: topo.to_string(),
                reason: format!(
                    "Coordinator spilled {} MB and Worker VRAM is full; increasing --n-cpu-moe from {} to {}.",
                    queen_spill_mb, cur, next
                ),
                current_spill_mb: queen_spill_mb,
                current_tensor_split: current_split.map(|s| s.to_string()),
                recommended_tensor_split: current_split.map(|s| s.to_string()),
                recommended_n_cpu_moe: Some(next),
            });
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_topology_key_deterministic() {
        assert_eq!(topology_key(16304, &[]), "0w-16g");
        assert_eq!(topology_key(16304, &[8150]), "1w-16g-8g");
        assert_eq!(topology_key(16304, &[8150, 12288]), "2w-16g-12g-8g");
        assert_eq!(topology_key(16304, &[12288, 8150]), "2w-16g-12g-8g");
    }

    #[test]
    fn test_split_profile_store_round_trip() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("ilima_profiles_{}.json", stamp));

        let store = SplitProfileStore::new(path.clone());
        let profile = SplitProfile {
            tensor_split: "34,66".to_string(),
            n_cpu_moe: Some(8),
            verified_spill_mb: 12,
            updated_ts_ms: 123_456,
        };
        store.upsert("Model.gguf", "1w-16g-8g", profile.clone());

        let reloaded = SplitProfileStore::new(path.clone());
        assert_eq!(reloaded.get("Model.gguf", "1w-16g-8g"), Some(profile));
        assert_eq!(reloaded.get("Other.gguf", "1w-16g-8g"), None);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_compute_spill_recommendation_nudges_split_when_worker_has_headroom() {
        let rec = compute_spill_recommendation(
            "Model.gguf",
            "1w-16g-8g",
            Some("34,66"),
            None,
            false,
            64,
            450,
            Some(1500),
        )
        .expect("should recommend shift");
        assert_eq!(rec.recommended_tensor_split.as_deref(), Some("38,62"));
        assert_eq!(rec.recommended_n_cpu_moe, None);
        assert_eq!(rec.current_spill_mb, 450);

        // No recommendation when spill is low
        assert!(compute_spill_recommendation(
            "Model.gguf",
            "1w-16g-8g",
            Some("34,66"),
            None,
            false,
            64,
            150,
            Some(1500),
        )
        .is_none());
    }

    #[test]
    fn test_compute_spill_recommendation_nudges_cpu_moe_when_worker_full() {
        let rec = compute_spill_recommendation(
            "QwenMoE.gguf",
            "1w-16g-8g",
            Some("34,66"),
            Some(8),
            true,
            48,
            900,
            Some(200),
        )
        .expect("should recommend more cpu moe layers");
        assert_eq!(rec.recommended_tensor_split.as_deref(), Some("34,66"));
        assert_eq!(rec.recommended_n_cpu_moe, Some(12));
    }
}
