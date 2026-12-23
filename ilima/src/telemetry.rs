use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_NODE_SAMPLES: usize = 720; // ~1 hour at 5s interval
const MAX_REQUEST_RECORDS: usize = 500;

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeSample {
    pub ts_ms: u64,
    pub node_id: String,
    pub hostname: String,
    pub role: String,
    pub gpu_name: Option<String>,
    pub cpu_usage_pct: f32,
    pub cpu_cores: usize,
    pub used_ram_mb: u64,
    pub total_ram_mb: u64,
    pub used_vram_mb: u64,
    pub total_vram_mb: u64,
    pub shared_vram_mb: u64,
    pub gpu_util_pct: Option<f32>,
    #[serde(default)]
    pub net_rx_mbps: f64,
    #[serde(default)]
    pub net_tx_mbps: f64,
    #[serde(default)]
    pub rtt_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenMetricRecord {
    pub ts_ms: u64,
    pub model: String,
    pub drafter: Option<String>,
    pub tensor_split: Option<String>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub prompt_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub draft_acceptance_pct: Option<f64>,
    pub elapsed_secs: f64,
    pub streamed: bool,
    #[serde(default)]
    pub net_tx_mbps: Option<f64>,
    #[serde(default)]
    pub net_rx_mbps: Option<f64>,
    #[serde(default)]
    pub rpc_rtt_ms: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ParsedMetrics {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub prompt_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub draft_acceptance_pct: Option<f64>,
}

impl ParsedMetrics {
    pub fn has_data(&self) -> bool {
        self.prompt_tokens > 0
            || self.completion_tokens > 0
            || self.prompt_tok_s.is_some()
            || self.decode_tok_s.is_some()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LiveMetrics {
    pub is_processing: bool,
    pub live_decode_tok_s: Option<f64>,
    pub live_prompt_tok_s: Option<f64>,
    pub prompt_tokens_total: u64,
    pub predicted_tokens_total: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlamaServerMetrics {
    pub prompt_tokens_total: u64,
    pub prompt_seconds_total: f64,
    pub predicted_tokens_total: u64,
    pub predicted_seconds_total: f64,
    pub prompt_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub requests_processing: u64,
}

/// Parses Prometheus text emitted by `llama-server --metrics` (`llamacpp:*` metrics).
pub fn parse_prometheus_metrics(text: &str) -> LlamaServerMetrics {
    let mut out = LlamaServerMetrics::default();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(metric_full) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let metric = metric_full
            .split('{')
            .next()
            .unwrap_or(metric_full);
        match metric {
            "llamacpp:prompt_tokens_total" => out.prompt_tokens_total = val.max(0.0) as u64,
            "llamacpp:prompt_seconds_total" => out.prompt_seconds_total = val.max(0.0),
            "llamacpp:tokens_predicted_total" => out.predicted_tokens_total = val.max(0.0) as u64,
            "llamacpp:tokens_predicted_seconds_total" => out.predicted_seconds_total = val.max(0.0),
            "llamacpp:prompt_tokens_seconds" if val > 0.0 => out.prompt_tok_s = Some(val),
            "llamacpp:predicted_tokens_seconds" if val > 0.0 => out.decode_tok_s = Some(val),
            "llamacpp:requests_processing" => out.requests_processing = val.max(0.0) as u64,
            _ => {}
        }
    }
    out
}

struct TelemetryInner {
    node_history: HashMap<String, VecDeque<NodeSample>>,
    requests: VecDeque<TokenMetricRecord>,
    live: LiveMetrics,
    persist_path: PathBuf,
}

pub struct TelemetryStore {
    inner: Mutex<TelemetryInner>,
}

impl TelemetryStore {
    pub fn new(persist_path: PathBuf) -> Self {
        let requests = load_persisted_requests(&persist_path, MAX_REQUEST_RECORDS);
        Self {
            inner: Mutex::new(TelemetryInner {
                node_history: HashMap::new(),
                requests,
                live: LiveMetrics::default(),
                persist_path,
            }),
        }
    }

    pub fn set_live_metrics(&self, live: LiveMetrics) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.live = live;
        }
    }

    pub fn has_recent_request_within(&self, window: Duration) -> bool {
        let Ok(inner) = self.inner.lock() else {
            return false;
        };
        let Some(last) = inner.requests.back() else {
            return false;
        };
        let now = now_ms();
        now.saturating_sub(last.ts_ms) <= window.as_millis() as u64
    }

    /// Returns `(coordinator_tx_mbps, coordinator_rx_mbps, max_worker_rtt_ms)` from the latest node samples.
    pub fn latest_network_snapshot(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        let Ok(inner) = self.inner.lock() else {
            return (None, None, None);
        };
        let mut tx: Option<f64> = None;
        let mut rx: Option<f64> = None;
        let mut max_rtt: Option<f64> = None;
        for samples in inner.node_history.values() {
            let Some(latest) = samples.back() else {
                continue;
            };
            if latest.role == "Coordinator" {
                tx = Some(latest.net_tx_mbps);
                rx = Some(latest.net_rx_mbps);
            } else if let Some(rtt) = latest.rtt_ms {
                max_rtt = Some(max_rtt.map_or(rtt, |m| m.max(rtt)));
            }
        }
        (tx, rx, max_rtt)
    }

    /// Returns `(coordinator_total_vram_mb, coordinator_shared_spill_mb, first_worker_free_vram_mb)`
    /// from the latest node samples, selecting the freshest active Worker sample (within 30s)
    /// so stale disconnected peer IDs never skew split recommendations.
    pub fn latest_cluster_vram_snapshot(&self) -> (u64, u64, Option<u64>) {
        let Ok(inner) = self.inner.lock() else {
            return (0, 0, None);
        };
        let now = now_ms();
        let mut coord_total_mb = 0u64;
        let mut coord_spill_mb = 0u64;
        let mut best_worker_ts = 0u64;
        let mut worker_free_mb: Option<u64> = None;
        for samples in inner.node_history.values() {
            let Some(latest) = samples.back() else {
                continue;
            };
            if latest.role == "Coordinator" {
                coord_total_mb = latest.total_vram_mb;
                coord_spill_mb = latest.shared_vram_mb;
            } else if latest.total_vram_mb > 0
                && now.saturating_sub(latest.ts_ms) <= 30_000
                && latest.ts_ms >= best_worker_ts
            {
                best_worker_ts = latest.ts_ms;
                worker_free_mb = Some(latest.total_vram_mb.saturating_sub(latest.used_vram_mb));
            }
        }
        (coord_total_mb, coord_spill_mb, worker_free_mb)
    }

    pub fn record_node_sample(&self, sample: NodeSample) {
        if let Ok(mut inner) = self.inner.lock() {
            let entry = inner
                .node_history
                .entry(sample.node_id.clone())
                .or_insert_with(|| VecDeque::with_capacity(64));
            if entry.len() >= MAX_NODE_SAMPLES {
                entry.pop_front();
            }
            entry.push_back(sample);
        }
    }

    pub fn record_token_metric(&self, rec: TokenMetricRecord) {
        if let Ok(mut inner) = self.inner.lock() {
            if inner.requests.len() >= MAX_REQUEST_RECORDS {
                inner.requests.pop_front();
            }
            inner.requests.push_back(rec.clone());
            append_persisted_request(&inner.persist_path, &rec);
        }
    }

    pub fn clear_requests(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.requests.clear();
            if let Some(parent) = inner.persist_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let _ = std::fs::write(&inner.persist_path, b"");
        }
    }

    pub fn snapshot(&self) -> Value {
        let Ok(inner) = self.inner.lock() else {
            return json!({
                "nodes": [],
                "requests": [],
                "summary": {
                    "total_requests": 0,
                    "total_prompt_tokens": 0,
                    "total_completion_tokens": 0,
                    "avg_decode_tok_s": null,
                    "peak_decode_tok_s": null,
                    "avg_prompt_tok_s": null
                }
            });
        };

        // Order Coordinator first, then workers sorted by hostname/node_id
        let mut sortable: Vec<(u8, String, String, Value)> = inner
            .node_history
            .iter()
            .filter_map(|(node_id, samples)| {
                let latest = samples.back()?;
                Some((
                    if latest.role == "Coordinator" { 0 } else { 1 },
                    latest.hostname.clone(),
                    node_id.clone(),
                    json!({
                        "node_id": node_id,
                        "latest": latest,
                        "history": samples.iter().collect::<Vec<_>>(),
                    }),
                ))
            })
            .collect();
        sortable.sort_by(|a, b| (a.0, &a.1, &a.2).cmp(&(b.0, &b.1, &b.2)));
        let nodes: Vec<Value> = sortable.into_iter().map(|(_, _, _, v)| v).collect();

        let requests: Vec<&TokenMetricRecord> = inner.requests.iter().collect();
        let total_requests = requests.len();
        let total_prompt_tokens: u64 = requests.iter().map(|r| r.prompt_tokens).sum();
        let total_completion_tokens: u64 = requests.iter().map(|r| r.completion_tokens).sum();

        let decode_vals: Vec<f64> = requests.iter().filter_map(|r| r.decode_tok_s).collect();
        let avg_decode_tok_s = if decode_vals.is_empty() {
            None
        } else {
            Some(decode_vals.iter().sum::<f64>() / decode_vals.len() as f64)
        };
        let peak_decode_tok_s = decode_vals
            .iter()
            .copied()
            .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |m| m.max(v))));

        let prompt_vals: Vec<f64> = requests.iter().filter_map(|r| r.prompt_tok_s).collect();
        let avg_prompt_tok_s = if prompt_vals.is_empty() {
            None
        } else {
            Some(prompt_vals.iter().sum::<f64>() / prompt_vals.len() as f64)
        };

        json!({
            "nodes": nodes,
            "requests": requests,
            "live": inner.live,
            "summary": {
                "total_requests": total_requests,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "avg_decode_tok_s": avg_decode_tok_s,
                "peak_decode_tok_s": peak_decode_tok_s,
                "avg_prompt_tok_s": avg_prompt_tok_s,
            }
        })
    }
}

fn load_persisted_requests(path: &Path, max_records: usize) -> VecDeque<TokenMetricRecord> {
    let mut out = VecDeque::new();
    let Ok(file) = std::fs::File::open(path) else {
        return out;
    };
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<TokenMetricRecord>(trimmed) {
            if out.len() >= max_records {
                out.pop_front();
            }
            out.push_back(rec);
        }
    }
    out
}

fn append_persisted_request(path: &Path, rec: &TokenMetricRecord) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if let Ok(line) = serde_json::to_string(rec) {
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{}", line);
        }
    }
}

/// Extracts token counts, prefill/decode speeds, and speculative draft acceptance
/// from a `llama.cpp` or OpenAI-compatible JSON completion/chunk payload.
pub fn parse_timings_from_json(val: &Value) -> ParsedMetrics {
    let mut out = ParsedMetrics::default();

    if let Some(timings) = val.get("timings") {
        if let Some(n) = timings.get("prompt_n").and_then(|v| v.as_u64()) {
            out.prompt_tokens = n;
        }
        if let Some(n) = timings.get("predicted_n").and_then(|v| v.as_u64()) {
            out.completion_tokens = n;
        }
        if let Some(s) = timings.get("prompt_per_second").and_then(|v| v.as_f64()) {
            if s.is_finite() && s >= 0.0 {
                out.prompt_tok_s = Some(s);
            }
        }
        if let Some(s) = timings.get("predicted_per_second").and_then(|v| v.as_f64()) {
            if s.is_finite() && s >= 0.0 {
                out.decode_tok_s = Some(s);
            }
        }
        let draft_n = timings.get("draft_n").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let draft_acc = timings
            .get("draft_n_accepted")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if draft_n > 0.0 {
            out.draft_acceptance_pct = Some((draft_acc / draft_n * 100.0).clamp(0.0, 100.0));
        }
    }

    if let Some(usage) = val.get("usage") {
        if out.prompt_tokens == 0 {
            if let Some(n) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                out.prompt_tokens = n;
            }
        }
        if out.completion_tokens == 0 {
            if let Some(n) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                out.completion_tokens = n;
            }
        }
    }

    out
}

/// Incremental SSE line scanner used on streaming `/v1/chat/completions` responses
/// so metrics are captured with zero buffering delay to the client.
pub struct SseMetricsTap {
    store: Arc<TelemetryStore>,
    model: String,
    drafter: Option<String>,
    tensor_split: Option<String>,
    started: std::time::Instant,
    line_buf: String,
    latest: ParsedMetrics,
}

impl SseMetricsTap {
    pub fn new(
        store: Arc<TelemetryStore>,
        model: String,
        drafter: Option<String>,
        tensor_split: Option<String>,
        started: std::time::Instant,
    ) -> Self {
        Self {
            store,
            model,
            drafter,
            tensor_split,
            started,
            line_buf: String::new(),
            latest: ParsedMetrics::default(),
        }
    }

    pub fn feed(&mut self, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        self.line_buf.push_str(&text);
        while let Some(pos) = self.line_buf.find('\n') {
            let line = self.line_buf[..pos].trim().to_string();
            self.line_buf.drain(..=pos);
            self.process_line(&line);
        }
        // Prevent unbounded memory if a non-SSE chunk lacks newlines
        if self.line_buf.len() > 65536 {
            self.line_buf.clear();
        }
    }

    fn process_line(&mut self, line: &str) {
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let payload = data.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return;
        }
        if let Ok(val) = serde_json::from_str::<Value>(payload) {
            let parsed = parse_timings_from_json(&val);
            if parsed.prompt_tokens > 0 {
                self.latest.prompt_tokens = parsed.prompt_tokens;
            }
            if parsed.completion_tokens > 0 {
                self.latest.completion_tokens = parsed.completion_tokens;
            }
            if parsed.prompt_tok_s.is_some() {
                self.latest.prompt_tok_s = parsed.prompt_tok_s;
            }
            if parsed.decode_tok_s.is_some() {
                self.latest.decode_tok_s = parsed.decode_tok_s;
            }
            if parsed.draft_acceptance_pct.is_some() {
                self.latest.draft_acceptance_pct = parsed.draft_acceptance_pct;
            }
        }
    }
}

impl Drop for SseMetricsTap {
    fn drop(&mut self) {
        if !self.line_buf.trim().is_empty() {
            let tail = self.line_buf.trim().to_string();
            self.process_line(&tail);
        }
        if self.latest.has_data() {
            let elapsed_secs = self.started.elapsed().as_secs_f64();
            let decode_tok_s = self.latest.decode_tok_s.or_else(|| {
                if self.latest.completion_tokens > 0 && elapsed_secs > 0.05 {
                    Some(self.latest.completion_tokens as f64 / elapsed_secs)
                } else {
                    None
                }
            });
            let (net_tx_mbps, net_rx_mbps, rpc_rtt_ms) = self.store.latest_network_snapshot();
            self.store.record_token_metric(TokenMetricRecord {
                ts_ms: now_ms(),
                model: self.model.clone(),
                drafter: self.drafter.clone(),
                tensor_split: self.tensor_split.clone(),
                prompt_tokens: self.latest.prompt_tokens,
                completion_tokens: self.latest.completion_tokens,
                prompt_tok_s: self.latest.prompt_tok_s,
                decode_tok_s,
                draft_acceptance_pct: self.latest.draft_acceptance_pct,
                elapsed_secs,
                streamed: true,
                net_tx_mbps,
                net_rx_mbps,
                rpc_rtt_ms,
            });
        }
    }
}

/// Probes live GPU memory usage without requiring any vendor SDK.
/// Returns `(used_vram_mb, total_vram_mb, shared_vram_mb, gpu_util_pct)`.
pub fn probe_live_gpu_usage(fallback_total_vram_mb: u64) -> (u64, u64, u64, Option<f32>) {
    // 1. Fast NVIDIA probe via nvidia-smi (~25ms)
    if let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = text.lines().next() {
                let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 3 {
                    let used = parts[0].parse::<u64>().unwrap_or(0);
                    let total = parts[1]
                        .parse::<u64>()
                        .unwrap_or(fallback_total_vram_mb);
                    let util = parts[2].parse::<f32>().ok();
                    return (used, total.max(fallback_total_vram_mb), 0, util);
                }
            }
        }
    }

    // 2. Windows vendor-agnostic WDDM adapter memory counters (covers AMD, Intel, NVIDIA)
    #[cfg(windows)]
    {
        let ps = "$c = Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue; \
if ($c) { \
  $m = @{}; \
  foreach ($s in $c.CounterSamples) { \
    $k = $s.InstanceName; \
    if (-not $m.ContainsKey($k)) { $m[$k] = @{ d = 0.0; s = 0.0 } }; \
    if ($s.Path -like '*dedicated usage*') { $m[$k].d = $s.CookedValue } \
    elseif ($s.Path -like '*shared usage*') { $m[$k].s = $s.CookedValue } \
  }; \
  $best = $m.Values | Sort-Object { $_.d } -Descending | Select-Object -First 1; \
  if ($best) { Write-Output ('{0},{1}' -f [math]::Round($best.d / 1MB), [math]::Round($best.s / 1MB)) } \
}";
        if let Ok(output) = Command::new("powershell")
            .args(["-NoProfile", "-Command", ps])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Some(line) = text.lines().map(|l| l.trim()).find(|l| l.contains(',')) {
                    let mut parts = line.split(',');
                    let used = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    let shared = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    return (used, fallback_total_vram_mb, shared, None);
                }
            }
        }
    }

    // 3. Linux AMD/DRM sysfs probe
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            let mut best: Option<(u64, u64, Option<f32>)> = None;
            for entry in entries.flatten() {
                let dev_dir = entry.path().join("device");
                let used_bytes = std::fs::read_to_string(dev_dir.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                let total_bytes = std::fs::read_to_string(dev_dir.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                if let (Some(u), Some(t)) = (used_bytes, total_bytes) {
                    let util = std::fs::read_to_string(dev_dir.join("gpu_busy_percent"))
                        .ok()
                        .and_then(|s| s.trim().parse::<f32>().ok());
                    let cand = (u / (1024 * 1024), t / (1024 * 1024), util);
                    if best.map(|b| cand.1 > b.1).unwrap_or(true) {
                        best = Some(cand);
                    }
                }
            }
            if let Some((u, t, util)) = best {
                return (u, t.max(fallback_total_vram_mb), 0, util);
            }
        }
    }

    (0, fallback_total_vram_mb, 0, None)
}

/// Spawns a dedicated background OS thread that samples local CPU, RAM, and GPU VRAM
/// every 5 seconds without blocking the Tokio async runtime.
pub fn spawn_local_hardware_sampler(
    node_id: String,
    role: String,
    initial_total_vram_mb: u64,
    gpu_name: Option<String>,
    telemetry: Option<Arc<TelemetryStore>>,
) -> Arc<Mutex<NodeSample>> {
    let hostname = sysinfo::System::host_name().unwrap_or_else(|_| node_id.clone());
    let initial = NodeSample {
        ts_ms: now_ms(),
        node_id: node_id.clone(),
        hostname: hostname.clone(),
        role: role.clone(),
        gpu_name: gpu_name.clone(),
        cpu_usage_pct: 0.0,
        cpu_cores: num_cpus::get(),
        used_ram_mb: 0,
        total_ram_mb: 0,
        used_vram_mb: 0,
        total_vram_mb: initial_total_vram_mb,
        shared_vram_mb: 0,
        gpu_util_pct: None,
        net_rx_mbps: 0.0,
        net_tx_mbps: 0.0,
        rtt_ms: None,
    };
    let shared = Arc::new(Mutex::new(initial));
    let shared_bg = shared.clone();

    std::thread::spawn(move || {
        let mut sys = match sysinfo::System::new() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Warning: Failed to initialize sysinfo sampler: {}", e);
                return;
            }
        };
        let mut networks = sysinfo::Networks::new_with_refreshed_list().ok();
        let mut last_net_ts = std::time::Instant::now();
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        std::thread::sleep(Duration::from_millis(250));

        loop {
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            let cpu_usage_pct = sys.global_cpu_usage();
            let total_ram_mb = sys.total_memory() / (1024 * 1024);
            let used_ram_mb = sys.used_memory() / (1024 * 1024);

            let (net_rx_mbps, net_tx_mbps) = if let Some(ref mut nets) = networks {
                nets.refresh(true);
                let elapsed = last_net_ts.elapsed().as_secs_f64().max(0.05);
                last_net_ts = std::time::Instant::now();
                let mut rx_bytes: u64 = 0;
                let mut tx_bytes: u64 = 0;
                for (name, data) in nets.iter() {
                    let lower = name.to_string_lossy().to_ascii_lowercase();
                    if lower == "lo" || lower.contains("loopback") {
                        continue;
                    }
                    rx_bytes = rx_bytes.saturating_add(data.received());
                    tx_bytes = tx_bytes.saturating_add(data.transmitted());
                }
                let rx = (rx_bytes as f64 * 8.0) / (elapsed * 1_000_000.0);
                let tx = (tx_bytes as f64 * 8.0) / (elapsed * 1_000_000.0);
                (rx, tx)
            } else {
                (0.0, 0.0)
            };

            let (used_vram_mb, total_vram_mb, shared_vram_mb, gpu_util_pct) =
                probe_live_gpu_usage(initial_total_vram_mb);

            let sample = NodeSample {
                ts_ms: now_ms(),
                node_id: node_id.clone(),
                hostname: hostname.clone(),
                role: role.clone(),
                gpu_name: gpu_name.clone(),
                cpu_usage_pct,
                cpu_cores: num_cpus::get(),
                used_ram_mb,
                total_ram_mb,
                used_vram_mb,
                total_vram_mb,
                shared_vram_mb,
                gpu_util_pct,
                net_rx_mbps,
                net_tx_mbps,
                rtt_ms: None,
            };

            if let Ok(mut guard) = shared_bg.lock() {
                *guard = sample.clone();
            }
            if let Some(ref store) = telemetry {
                store.record_node_sample(sample);
            }

            std::thread::sleep(Duration::from_secs(5));
        }
    });

    shared
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_jsonl(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ilima_telemetry_{}_{}", label, now_ms()));
        let _ = std::fs::create_dir_all(&dir);
        dir.join("telemetry.jsonl")
    }

    #[test]
    fn test_parse_timings_from_llama_cpp_and_usage() {
        let llama_payload = json!({
            "timings": {
                "prompt_n": 1200,
                "predicted_n": 300,
                "prompt_per_second": 450.5,
                "predicted_per_second": 42.25,
                "draft_n": 100,
                "draft_n_accepted": 88
            }
        });
        let p = parse_timings_from_json(&llama_payload);
        assert_eq!(p.prompt_tokens, 1200);
        assert_eq!(p.completion_tokens, 300);
        assert_eq!(p.prompt_tok_s, Some(450.5));
        assert_eq!(p.decode_tok_s, Some(42.25));
        assert_eq!(p.draft_acceptance_pct, Some(88.0));

        let openai_payload = json!({
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 25
            }
        });
        let u = parse_timings_from_json(&openai_payload);
        assert_eq!(u.prompt_tokens, 50);
        assert_eq!(u.completion_tokens, 25);
        assert_eq!(u.decode_tok_s, None);
    }

    #[test]
    fn test_persistence_roundtrip_and_summary() {
        let path = temp_jsonl("roundtrip");
        {
            let store = TelemetryStore::new(path.clone());
            store.record_token_metric(TokenMetricRecord {
                ts_ms: 1,
                model: "Qwen3.8-27B.gguf".to_string(),
                drafter: Some("draft-mtp".to_string()),
                tensor_split: Some("35,65".to_string()),
                prompt_tokens: 100,
                completion_tokens: 200,
                prompt_tok_s: Some(300.0),
                decode_tok_s: Some(40.0),
                draft_acceptance_pct: Some(85.0),
                elapsed_secs: 5.0,
                streamed: false,
                net_tx_mbps: Some(210.5),
                net_rx_mbps: Some(180.2),
                rpc_rtt_ms: Some(0.45),
            });
            store.record_token_metric(TokenMetricRecord {
                ts_ms: 2,
                model: "Muse-30B.gguf".to_string(),
                drafter: Some("draft-dflash2".to_string()),
                tensor_split: Some("35,65".to_string()),
                prompt_tokens: 200,
                completion_tokens: 400,
                prompt_tok_s: Some(500.0),
                decode_tok_s: Some(80.0),
                draft_acceptance_pct: Some(90.0),
                elapsed_secs: 5.0,
                streamed: true,
                net_tx_mbps: None,
                net_rx_mbps: None,
                rpc_rtt_ms: None,
            });
        }

        let reloaded = TelemetryStore::new(path.clone());
        let snap = reloaded.snapshot();
        assert_eq!(snap["summary"]["total_requests"], 2);
        assert_eq!(snap["summary"]["total_prompt_tokens"], 300);
        assert_eq!(snap["summary"]["total_completion_tokens"], 600);
        assert_eq!(snap["summary"]["avg_decode_tok_s"], 60.0);
        assert_eq!(snap["summary"]["peak_decode_tok_s"], 80.0);
        assert_eq!(snap["summary"]["avg_prompt_tok_s"], 400.0);

        reloaded.clear_requests();
        assert_eq!(reloaded.snapshot()["summary"]["total_requests"], 0);
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_node_history_ring_buffer_eviction() {
        let path = temp_jsonl("ring");
        let store = TelemetryStore::new(path.clone());
        for i in 0..(MAX_NODE_SAMPLES + 10) {
            store.record_node_sample(NodeSample {
                ts_ms: i as u64,
                node_id: "coordinator".to_string(),
                hostname: "host".to_string(),
                role: "Coordinator".to_string(),
                gpu_name: None,
                cpu_usage_pct: 10.0,
                cpu_cores: 8,
                used_ram_mb: 1000,
                total_ram_mb: 16000,
                used_vram_mb: 2000,
                total_vram_mb: 16000,
                shared_vram_mb: 0,
                gpu_util_pct: None,
                net_rx_mbps: 12.0,
                net_tx_mbps: 15.0,
                rtt_ms: None,
            });
        }
        let snap = store.snapshot();
        let hist = snap["nodes"][0]["history"].as_array().unwrap();
        assert_eq!(hist.len(), MAX_NODE_SAMPLES);
        assert_eq!(hist[0]["ts_ms"], 10);
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_parse_prometheus_metrics() {
        let sample = "\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 2048
llamacpp:prompt_seconds_total 4.5
llamacpp:tokens_predicted_total 512
llamacpp:tokens_predicted_seconds_total 12.8
llamacpp:prompt_tokens_seconds 455.1
llamacpp:predicted_tokens_seconds 40.0
llamacpp:requests_processing 1
";
        let m = parse_prometheus_metrics(sample);
        assert_eq!(m.prompt_tokens_total, 2048);
        assert_eq!(m.prompt_seconds_total, 4.5);
        assert_eq!(m.predicted_tokens_total, 512);
        assert_eq!(m.predicted_seconds_total, 12.8);
        assert_eq!(m.prompt_tok_s, Some(455.1));
        assert_eq!(m.decode_tok_s, Some(40.0));
        assert_eq!(m.requests_processing, 1);
    }

    #[test]
    fn test_network_fields_default_and_snapshot() {
        // Legacy JSONL record without network fields must deserialize cleanly
        let legacy = json!({
            "ts_ms": 100,
            "model": "Qwen.gguf",
            "drafter": null,
            "tensor_split": null,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "prompt_tok_s": 50.0,
            "decode_tok_s": 25.0,
            "draft_acceptance_pct": null,
            "elapsed_secs": 1.0,
            "streamed": false
        });
        let rec: TokenMetricRecord = serde_json::from_value(legacy).unwrap();
        assert_eq!(rec.net_tx_mbps, None);
        assert_eq!(rec.net_rx_mbps, None);
        assert_eq!(rec.rpc_rtt_ms, None);

        let path = temp_jsonl("netsnap");
        let store = TelemetryStore::new(path.clone());
        store.record_node_sample(NodeSample {
            ts_ms: 1,
            node_id: "coordinator".to_string(),
            hostname: "coord".to_string(),
            role: "Coordinator".to_string(),
            gpu_name: None,
            cpu_usage_pct: 5.0,
            cpu_cores: 8,
            used_ram_mb: 1000,
            total_ram_mb: 16000,
            used_vram_mb: 2000,
            total_vram_mb: 16000,
            shared_vram_mb: 0,
            gpu_util_pct: None,
            net_rx_mbps: 120.0,
            net_tx_mbps: 240.0,
            rtt_ms: None,
        });
        store.record_node_sample(NodeSample {
            ts_ms: 2,
            node_id: "worker-1".to_string(),
            hostname: "worker".to_string(),
            role: "Worker".to_string(),
            gpu_name: None,
            cpu_usage_pct: 4.0,
            cpu_cores: 8,
            used_ram_mb: 1000,
            total_ram_mb: 16000,
            used_vram_mb: 3000,
            total_vram_mb: 8000,
            shared_vram_mb: 0,
            gpu_util_pct: None,
            net_rx_mbps: 230.0,
            net_tx_mbps: 115.0,
            rtt_ms: Some(0.62),
        });
        assert_eq!(
            store.latest_network_snapshot(),
            (Some(240.0), Some(120.0), Some(0.62))
        );
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn test_latest_cluster_vram_snapshot_prefers_freshest_active_worker() {
        let path = temp_jsonl("vramsnap");
        let store = TelemetryStore::new(path.clone());
        let now = now_ms();

        store.record_node_sample(NodeSample {
            ts_ms: now,
            node_id: "coordinator".to_string(),
            hostname: "coord".to_string(),
            role: "Coordinator".to_string(),
            gpu_name: None,
            cpu_usage_pct: 5.0,
            cpu_cores: 16,
            used_ram_mb: 16000,
            total_ram_mb: 49000,
            used_vram_mb: 15181,
            total_vram_mb: 16304,
            shared_vram_mb: 247,
            gpu_util_pct: None,
            net_rx_mbps: 0.0,
            net_tx_mbps: 0.0,
            rtt_ms: None,
        });
        // Stale disconnected peer ID (60s old, looks mostly free)
        store.record_node_sample(NodeSample {
            ts_ms: now.saturating_sub(60_000),
            node_id: "worker-stale".to_string(),
            hostname: "worker".to_string(),
            role: "Worker".to_string(),
            gpu_name: None,
            cpu_usage_pct: 2.0,
            cpu_cores: 16,
            used_ram_mb: 7466,
            total_ram_mb: 15982,
            used_vram_mb: 125,
            total_vram_mb: 8151,
            shared_vram_mb: 0,
            gpu_util_pct: Some(0.0),
            net_rx_mbps: 0.0,
            net_tx_mbps: 0.0,
            rtt_ms: Some(25.0),
        });
        // Fresh active peer ID (only 284 MB free)
        store.record_node_sample(NodeSample {
            ts_ms: now,
            node_id: "worker-fresh".to_string(),
            hostname: "worker".to_string(),
            role: "Worker".to_string(),
            gpu_name: None,
            cpu_usage_pct: 7.0,
            cpu_cores: 16,
            used_ram_mb: 8559,
            total_ram_mb: 15982,
            used_vram_mb: 7867,
            total_vram_mb: 8151,
            shared_vram_mb: 0,
            gpu_util_pct: Some(100.0),
            net_rx_mbps: 30.0,
            net_tx_mbps: 16.0,
            rtt_ms: Some(1.3),
        });

        assert_eq!(store.latest_cluster_vram_snapshot(), (16304, 247, Some(284)));
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}
