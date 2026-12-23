use std::collections::HashSet;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tracing::info;

use crate::cluster_config::ClusterConfig;
use crate::scheduler::{DiscoveredWorker, PeerInfo};

/// Result of the N-Node Greedy Placement & Split Engine.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementPlan {
    /// Ordered list of RPC worker endpoints (`ip:port`) recruited for this model.
    /// Empty if the model fits 100% inside the Queen's local VRAM.
    pub selected_workers: Vec<String>,
    /// Value for `--tensor-split` matching `[worker_1, ..., worker_{k-1}, queen]`.
    pub tensor_split: Option<String>,
    /// Recommended `--n-cpu-moe` layer count when an MoE model overflows combined cluster VRAM.
    pub recommended_n_cpu_moe: Option<u32>,
    /// Human-readable warning when a dense model overflows combined cluster VRAM.
    pub overflow_warning: Option<String>,
}

pub struct LlamaCppBackend;

impl LlamaCppBackend {
    /// Runs the setup script in WSL to build llama.cpp (only needed when use_wsl = true).
    pub fn setup() -> Result<(), String> {
        info!("Setting up llama.cpp in WSL...");

        let output = Command::new("wsl")
            .arg("find")
            .arg(".")
            .arg("-name")
            .arg("setup_llama.sh")
            .output()
            .map_err(|e| format!("Failed to run find command: {}", e))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let found_path = stdout
            .lines()
            .next()
            .ok_or("Could not find scripts/setup_llama.sh in current directory or subdirectories.")?
            .trim()
            .to_string();

        info!("Found setup script at: {}", found_path);

        let _ = Command::new("wsl")
            .arg("bash")
            .arg("-c")
            .arg(format!(
                "tr -d '\\r' < {} > {}.tmp && mv {}.tmp {}",
                found_path, found_path, found_path, found_path
            ))
            .status();

        let status = Command::new("wsl")
            .arg("bash")
            .arg(&found_path)
            .status()
            .map_err(|e| format!("Failed to execute wsl command: {}", e))?;

        if status.success() {
            info!("llama.cpp setup complete.");
            Ok(())
        } else {
            Err(format!("Setup script failed with status: {}", status))
        }
    }

    /// Convert a Windows path to a WSL path when use_wsl = true. Otherwise return it unchanged.
    fn to_backend_path(cfg: &ClusterConfig, path: &str) -> String {
        if !cfg.use_wsl {
            return path.to_string();
        }
        match Command::new("wsl").arg("wslpath").arg("-a").arg(path).output() {
            Ok(out) => String::from_utf8_lossy(&out.stdout).trim().to_string(),
            Err(_) => path.to_string(),
        }
    }

    /// Build a Command for a llama.cpp binary. No shell is used, so no quoting problems.
    fn build_command(cfg: &ClusterConfig, binary_name: &str, args: &[String]) -> Command {
        let bin = cfg.binary(binary_name);
        if cfg.use_wsl {
            let mut cmd = Command::new("wsl");
            cmd.arg("--").arg(bin).args(args);
            cmd
        } else {
            let mut cmd = Command::new(bin);
            cmd.args(args);
            cmd
        }
    }

    /// Arguments for rpc-server. `-c` turns on the local weight cache.
    pub fn worker_args(port: u16) -> Vec<String> {
        vec![
            "-H".to_string(),
            "0.0.0.0".to_string(),
            "-p".to_string(),
            port.to_string(),
            "-c".to_string(),
        ]
    }

    /// Starts the RPC Worker (rpc-server). Blocks until rpc-server exits.
    /// Automatically detects the best discrete GPU device (e.g. Vulkan0 / Vulkan1 / CUDA0)
    /// and passes `-d <device>` so rpc-server never falls back to CPU or an integrated GPU.
    pub fn start_worker(cfg: &ClusterConfig, port: u16) -> Result<(), String> {
        let mut args = Self::worker_args(port);
        if let Some(dev_id) = Self::probe_local_best_device_id(cfg) {
            info!("Binding rpc-server to discrete GPU device: {}", dev_id);
            args.push("-d".to_string());
            args.push(dev_id);
        }
        info!("Starting rpc-server: {} {}", cfg.binary("rpc-server"), args.join(" "));
        let status = Self::build_command(cfg, "rpc-server", &args)
            .status()
            .map_err(|e| format!("Failed to start rpc-server: {}", e))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("rpc-server exited with status: {}", status))
        }
    }

    /// Dynamically resolves speculative decoding settings (`spec_type`, `draft_model`, `draft_max`,
    /// `cache_reuse`, and `--spec-draft-sampling`) for the specific `model_path` being loaded so
    /// switching between different model families in OpenCode/Dashboard never pairs a mismatched drafter.
    /// Respects explicit per-model `spec_type` or `draft_model` overrides from `ilima.json`.
    pub fn resolve_speculative_for_model(cfg: &ClusterConfig, model_path: &str) -> ClusterConfig {
        let mut eff = cfg.effective_for_model(model_path);
        let explicit_spec_override = cfg
            .matching_model_override(model_path)
            .map(|o| o.spec_type.is_some() || o.draft_model.is_some())
            .unwrap_or(false);
        if explicit_spec_override {
            return eff;
        }

        let mp = Path::new(model_path);
        if !mp.exists() {
            return eff;
        }
        let model_dir = mp.parent();

        // Helper to strip any `--spec-draft-sampling <val>` pair from extra_server_args
        let strip_draft_sampling = |args: &mut Vec<String>| {
            let mut cleaned = Vec::with_capacity(args.len());
            let mut skip_next = false;
            for a in args.iter() {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if a == "--spec-draft-sampling" {
                    skip_next = true;
                    continue;
                }
                cleaned.push(a.clone());
            }
            *args = cleaned;
        };

        // 1. Check for a companion `dflash-*.gguf` drafter in the same folder as `model_path`
        let mut found_dflash: Option<std::path::PathBuf> = None;
        if let Some(dir) = model_dir {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() {
                        if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                            let lower = fname.to_ascii_lowercase();
                            if lower.starts_with("dflash-") && lower.ends_with(".gguf") {
                                found_dflash = Some(p);
                                break;
                            }
                        }
                    }
                }
            }
        }

        if let Some(df_path) = found_dflash {
            let is_v2 = std::fs::File::open(&df_path)
                .and_then(|mut f| {
                    use std::io::Read;
                    let mut buf = vec![0u8; 16384];
                    let n = f.read(&mut buf)?;
                    buf.truncate(n);
                    Ok(buf.windows(13).any(|w| w == b"selector_rank")
                        || buf.windows(8).any(|w| w == b"DFlash-2"))
                })
                .unwrap_or(true);

            let spec = if is_v2 { "draft-dflash2" } else { "draft-dflash" };
            eff.spec_type = Some(spec.to_string());
            eff.draft_model = Some(df_path.to_string_lossy().to_string());
            eff.draft_max = 15;
            eff.cache_reuse = 0; // dflash feature-extraction context does not support --cache-reuse
            if eff.draft_device.is_none() {
                eff.draft_device = Self::probe_local_best_device_id(cfg);
            }
            if !eff.extra_server_args.iter().any(|a| a == "--spec-draft-sampling") {
                eff.extra_server_args.push("--spec-draft-sampling".to_string());
                eff.extra_server_args.push("probabilistic".to_string());
            }
            info!(
                "Auto-configured {} drafter ({}) for {}",
                spec,
                df_path.display(),
                model_path
            );
            return eff;
        }

        // 2. Check if `model_path` embeds internal `.nextn.` MTP layers (e.g. Qwen3.8-27B `blk.64.nextn.*`)
        let has_builtin_mtp = std::fs::File::open(mp)
            .and_then(|mut f| {
                use std::io::Read;
                let mut buf = vec![0u8; 24 * 1024 * 1024];
                let n = f.read(&mut buf)?;
                buf.truncate(n);
                Ok(buf.windows(7).any(|w| w == b".nextn."))
            })
            .unwrap_or(false);

        if has_builtin_mtp {
            let is_moe = crate::gguf_meta::read_gguf_meta(model_path)
                .is_some_and(|m| m.is_moe());
            let draft_max = if is_moe { 3 } else { 2 };
            eff.spec_type = Some("draft-mtp".to_string());
            eff.draft_model = None;
            eff.draft_max = draft_max;
            strip_draft_sampling(&mut eff.extra_server_args);
            info!(
                "Auto-configured built-in draft-mtp (n_max={}) for {}",
                draft_max, model_path
            );
            return eff;
        }

        // 3. If user set an explicit `draft_model` in the SAME folder (e.g. small 0.5B draft GGUF), keep it;
        //    otherwise clear foreign drafter settings so standard models load cleanly.
        let same_dir_draft = eff
            .draft_model
            .as_ref()
            .map(|d| Path::new(d).parent() == model_dir && Path::new(d).exists())
            .unwrap_or(false);

        if !same_dir_draft {
            eff.draft_model = None;
            let keep_ngram = eff
                .spec_type
                .as_deref()
                .map(|s| s.starts_with("ngram-"))
                .unwrap_or(false);
            if !keep_ngram {
                eff.spec_type = None;
            }
            strip_draft_sampling(&mut eff.extra_server_args);
        }

        eff
    }

    /// Arguments for llama-server, built from the cluster config.
    /// If the Queen has multiple local GPUs (e.g. an iGPU `Vulkan0` + discrete `Vulkan1`) and the user
    /// did not specify `-dev` in `extra_server_args`, automatically pins `-dev` to the RPC devices +
    /// the Queen's best discrete GPU so `--tensor-split` never accidentally lands on an integrated GPU.
    pub fn server_args(raw_cfg: &ClusterConfig, model_path: &str, workers: &[String]) -> Vec<String> {
        let resolved_cfg = Self::resolve_speculative_for_model(raw_cfg, model_path);
        let cfg = &resolved_cfg;
        let meta = crate::gguf_meta::read_gguf_meta(model_path);
        // Zero-config MoE optimization: let llama.cpp's native --fit on + --load-mode none
        // pack GPU VRAM safely and keep host-pinned PLE/overflow experts in system RAM.
        let moe_auto_fit = meta.as_ref().is_some_and(|m| m.is_moe())
            && cfg.n_cpu_moe.is_none()
            && raw_cfg.tensor_split.is_none();

        let mut args: Vec<String> = vec![
            "-m".to_string(),
            Self::to_backend_path(cfg, model_path),
            "--host".to_string(),
            "0.0.0.0".to_string(),
            "--port".to_string(),
            cfg.server_port.to_string(),
        ];
        if !moe_auto_fit {
            args.push("-ngl".to_string());
            args.push(cfg.ngl.to_string());
        }
        args.extend([
            "-c".to_string(),
            cfg.ctx_size.to_string(),
            "-np".to_string(),
            cfg.parallel_slots.to_string(),
        ]);
        if cfg.cache_reuse > 0 {
            args.push("--cache-reuse".to_string());
            args.push(cfg.cache_reuse.to_string());
        }
        if !workers.is_empty() {
            args.push("--rpc".to_string());
            args.push(workers.join(","));
        }
        // If Queen has multiple local GPUs (e.g. iGPU + dGPU), explicitly bind -dev so the iGPU
        // does not steal a --tensor-split slot.
        let has_manual_dev = cfg
            .extra_server_args
            .iter()
            .any(|a| a == "-dev" || a == "--device");
        if !has_manual_dev {
            let (local_gpu_count, best_local_dev) = Self::probe_local_gpu_count_and_best_id(cfg);
            if local_gpu_count > 1 {
                if let Some(local_dev) = best_local_dev {
                    let mut dev_list: Vec<String> = workers
                        .iter()
                        .map(|w| format!("RPC[{}]", w))
                        .collect();
                    dev_list.push(local_dev);
                    args.push("-dev".to_string());
                    args.push(dev_list.join(","));
                }
            }
        }
        if !moe_auto_fit {
            if let Some(ts) = &cfg.tensor_split {
                args.push("--tensor-split".to_string());
                args.push(ts.clone());
            }
        }
        if let Some(n) = cfg.n_cpu_moe {
            args.push("--n-cpu-moe".to_string());
            args.push(n.to_string());
        }
        if let Some(st) = &cfg.spec_type {
            args.push("--spec-type".to_string());
            args.push(st.clone());
            let has_ctx_cp = cfg
                .extra_server_args
                .iter()
                .any(|a| a == "--ctx-checkpoints" || a == "-ctxcp");
            // On local-only MoE runs, preserve hybrid SSM prefix caching; inject --ctx-checkpoints 0
            // for dense models or whenever RPC workers are active to avoid TCP checkpoint stalls.
            if !has_ctx_cp && (!moe_auto_fit || !workers.is_empty()) {
                args.push("--ctx-checkpoints".to_string());
                args.push("0".to_string());
            }
        }
        if let Some(draft) = &cfg.draft_model {
            args.push("-md".to_string());
            args.push(Self::to_backend_path(cfg, draft));
            args.push("-ngld".to_string());
            args.push("99".to_string());
            if cfg.draft_max > 0 {
                args.push("--spec-draft-n-max".to_string());
                args.push(cfg.draft_max.to_string());
            }
            if cfg.draft_min > 0 {
                args.push("--spec-draft-n-min".to_string());
                args.push(cfg.draft_min.to_string());
            }
            if let Some(dev) = &cfg.draft_device {
                args.push("-devd".to_string());
                args.push(dev.clone());
            }
        } else if cfg.spec_type.is_some() && cfg.draft_max > 0 {
            args.push("--spec-draft-n-max".to_string());
            args.push(cfg.draft_max.to_string());
            if cfg.draft_min > 0 {
                args.push("--spec-draft-n-min".to_string());
                args.push(cfg.draft_min.to_string());
            }
        }
        if let Some(re) = &cfg.reasoning_effort {
            args.push("--reasoning-effort".to_string());
            args.push(re.clone());
        }
        if let Some(rb) = cfg.reasoning_budget {
            args.push("--reasoning-budget".to_string());
            args.push(rb.to_string());
        }
        if !cfg.extra_server_args.iter().any(|a| a == "--metrics") {
            args.push("--metrics".to_string());
        }
        if moe_auto_fit {
            // Strip any `--fit <val>` / `-fit <val>` override so MoE auto-fit always runs `--fit on`.
            let mut skip_next = false;
            for a in &cfg.extra_server_args {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if a == "--fit" || a == "-fit" {
                    skip_next = true;
                    continue;
                }
                args.push(a.clone());
            }
            args.push("--fit".to_string());
            args.push("on".to_string());
            if !args.iter().any(|a| a == "--load-mode") {
                args.push("--load-mode".to_string());
                args.push("none".to_string());
            }
            if !args.iter().any(|a| a == "--prio") {
                args.push("--prio".to_string());
                args.push("2".to_string());
            }
            if !args.iter().any(|a| a == "--poll") {
                args.push("--poll".to_string());
                args.push("100".to_string());
            }
        } else {
            args.extend(cfg.extra_server_args.iter().cloned());
        }
        args
    }

    /// Kill any stale llama-server still holding `cfg.server_port` (without killing unrelated
    /// llama-server instances on other ports, such as `llama-proxy.py` on port 9090).
    pub fn kill_stale_servers(cfg: &ClusterConfig) {
        if !crate::runtime_manager::is_local_port_open(cfg.server_port) {
            return;
        }
        if cfg.use_wsl {
            let _ = Command::new("wsl")
                .args([
                    "fuser",
                    "-k",
                    &format!("{}/tcp", cfg.server_port),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        } else if cfg!(windows) {
            let ps_cmd = format!(
                "Get-NetTCPConnection -LocalPort {} -State Listen -ErrorAction SilentlyContinue | ForEach-Object {{ Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }}",
                cfg.server_port
            );
            let _ = Command::new("powershell")
                .args(["-NoProfile", "-Command", &ps_cmd])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        } else {
            let _ = Command::new("fuser")
                .args(["-k", &format!("{}/tcp", cfg.server_port)])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    /// Starts llama-server in the background and returns the child process.
    pub fn start_server(cfg: &ClusterConfig, model_path: &str, workers: &[String]) -> Result<Child, String> {
        let args = Self::server_args(cfg, model_path, workers);
        info!("Starting llama-server: {} {}", cfg.binary("llama-server"), args.join(" "));
        Self::build_command(cfg, "llama-server", &args)
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("Failed to spawn llama-server: {}", e))
    }

    /// Parses `llama-server --list-devices` output and returns `(total_mb, free_mb, gpu_name)`
    /// for the best local non-RPC GPU (preferring discrete GPUs with the largest free VRAM over iGPUs).
    pub fn parse_best_gpu_from_device_list(combined_output: &str) -> (u64, u64, Option<String>) {
        let (total_mb, free_mb, clean_name, _dev_id) =
            Self::parse_best_gpu_with_id_from_device_list(combined_output);
        (total_mb, free_mb, clean_name)
    }

    /// Parses `llama-server --list-devices` output and returns `(total_mb, free_mb, gpu_name, device_id)`
    /// where `device_id` is e.g. `"Vulkan0"`, `"Vulkan1"`, or `"CUDA0"`.
    pub fn parse_best_gpu_with_id_from_device_list(
        combined_output: &str,
    ) -> (u64, u64, Option<String>, Option<String>) {
        let mut best: (u64, u64, Option<String>, Option<String>) = (0, 0, None, None);

        for line in combined_output.lines() {
            if line.contains("MiB free)") && !line.contains("RPC") && !line.contains("CPU") {
                let raw_name = line.split('(').next().map(|s| s.trim().to_string());
                let (dev_id, clean_name) = match raw_name {
                    Some(n) => {
                        if let Some((prefix, rest)) = n.split_once(':') {
                            (
                                Some(prefix.trim().to_string()),
                                Some(rest.trim().to_string()),
                            )
                        } else {
                            (None, Some(n))
                        }
                    }
                    None => (None, None),
                };
                if let Some(inside) = line.split('(').nth(1) {
                    // Format: "16384 MiB, 15800 MiB free)"
                    let nums: Vec<u64> = inside
                        .split(|c: char| !c.is_ascii_digit())
                        .filter(|s| !s.is_empty())
                        .filter_map(|s| s.parse::<u64>().ok())
                        .collect();
                    if nums.len() >= 2 {
                        let total_mb = nums[0];
                        let free_mb = nums[1];
                        let bw_mult = Self::gpu_bandwidth_multiplier(clean_name.as_deref());
                        let best_mult = Self::gpu_bandwidth_multiplier(best.2.as_deref());
                        let weighted_free = (free_mb as f64 * bw_mult) as u64;
                        let best_weighted = (best.1 as f64 * best_mult) as u64;
                        if weighted_free > best_weighted {
                            best = (total_mb, free_mb, clean_name, dev_id);
                        }
                    }
                }
            }
        }
        best
    }

    /// Runs a short-lived probe command (like `--list-devices`) with a strict wall-clock timeout,
    /// killing the child process if it hangs so a stalled RPC host or GPU driver never blocks the Queen.
    fn run_command_with_timeout(mut cmd: Command, timeout: Duration) -> Option<String> {
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => {
                    let out = child.wait_with_output().ok()?;
                    return Some(format!(
                        "{}\n{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    ));
                }
                Ok(None) => {
                    if start.elapsed() >= timeout {
                        let _ = child.kill();
                        let _ = child.wait();
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }
    }

    /// Returns `(non_rpc_gpu_count, best_device_id)` from `llama-server --list-devices`.
    pub fn probe_local_gpu_count_and_best_id(cfg: &ClusterConfig) -> (usize, Option<String>) {
        let args = vec!["--list-devices".to_string()];
        let Some(combined) = Self::run_command_with_timeout(
            Self::build_command(cfg, "llama-server", &args),
            Duration::from_secs(4),
        ) else {
            return (0, None);
        };
        let count = combined
            .lines()
            .filter(|l| l.contains("MiB free)") && !l.contains("RPC") && !l.contains("CPU"))
            .count();
        let best_id = Self::parse_best_gpu_with_id_from_device_list(&combined).3;
        (count, best_id)
    }

    /// Parses RPC device lines from `llama-server --rpc <endpoint> --list-devices` output.
    /// Matches lines like: `RPC0[192.168.1.50:50052]: Vulkan0 (8192 MiB, 7070 MiB free)`
    /// or `RPC[192.168.1.50:50052]: NVIDIA GeForce RTX 5050 (8150 MiB, 7070 MiB free)`.
    pub fn parse_rpc_device_from_list(combined_output: &str) -> Option<(u64, u64, Option<String>)> {
        for line in combined_output.lines() {
            if line.contains("RPC") && line.contains("MiB free)") {
                let raw_prefix = line.split('(').next().unwrap_or("").trim();
                let dev_name = raw_prefix
                    .rsplit_once(':')
                    .map(|(_, rest)| rest.trim().to_string())
                    .filter(|s| !s.is_empty() && !s.chars().all(|c| c.is_ascii_digit()));
                if let Some(inside) = line.split('(').nth(1) {
                    let nums: Vec<u64> = inside
                        .split(|c: char| !c.is_ascii_digit())
                        .filter(|s| !s.is_empty())
                        .filter_map(|s| s.parse::<u64>().ok())
                        .collect();
                    if nums.len() >= 2 {
                        return Some((nums[0], nums[1], dev_name));
                    }
                }
            }
        }
        None
    }

    /// Queries a remote RPC worker via `llama-server --rpc <endpoint> --list-devices`
    /// to get its exact `(total_vram_mb, free_vram_mb, device_name)` and verify RPC protocol compatibility.
    pub fn probe_rpc_worker_vram_mb(
        cfg: &ClusterConfig,
        endpoint: &str,
    ) -> Option<(u64, u64, Option<String>)> {
        let args = vec![
            "--rpc".to_string(),
            endpoint.to_string(),
            "--list-devices".to_string(),
        ];
        let combined = Self::run_command_with_timeout(
            Self::build_command(cfg, "llama-server", &args),
            Duration::from_secs(4),
        )?;
        Self::parse_rpc_device_from_list(&combined)
    }

    /// Looks up the Layer-2 MAC address for `ip` in the OS ARP table (`arp -a`).
    /// Used to distinguish two interfaces on the same multi-homed laptop vs. two separate machines
    /// that happen to have identical GPU models.
    pub fn lookup_arp_mac(ip: &str) -> Option<String> {
        let out = Command::new("arp").arg("-a").output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            if tokens.iter().any(|t| *t == ip || t.trim_matches(|c| c == '(' || c == ')') == ip) {
                for tok in &tokens {
                    let clean = tok.replace('-', ":").to_ascii_lowercase();
                    if clean.len() == 17 && clean.chars().filter(|&c| c == ':').count() == 5 {
                        return Some(clean);
                    }
                }
            }
        }
        None
    }

    /// Returns true if `ip` is on a physical home/office LAN subnet (`192.168.x.x` or `10.x.x.x`),
    /// skipping `172.16.0.0/12` virtual bridges (WSL2, Hyper-V, Docker) so `/24` sweeps never scan virtual adapters.
    pub fn is_physical_lan_ipv4(ip: &str) -> bool {
        let parts: Vec<u8> = ip
            .split('.')
            .filter_map(|s| s.parse::<u8>().ok())
            .collect();
        if parts.len() != 4 {
            return false;
        }
        parts[0] == 192 && parts[1] == 168 || parts[0] == 10
    }

    /// Returns the best local discrete GPU device identifier (e.g. `"Vulkan0"` or `"Vulkan1"`).
    pub fn probe_local_best_device_id(cfg: &ClusterConfig) -> Option<String> {
        let args = vec!["--list-devices".to_string()];
        let combined = Self::run_command_with_timeout(
            Self::build_command(cfg, "llama-server", &args),
            Duration::from_secs(4),
        )?;
        Self::parse_best_gpu_with_id_from_device_list(&combined).3
    }

    /// Bandwidth tier multiplier based on GPU model name so discrete GPUs outrank integrated GPUs.
    pub fn gpu_bandwidth_multiplier(gpu_name: Option<&str>) -> f64 {
        let Some(name) = gpu_name else {
            return 1.0;
        };
        let lower = name.to_ascii_lowercase();
        // Penalize integrated GPUs sharing system DDR4/DDR5 RAM
        if lower.contains("uhd graphics")
            || lower.contains("iris")
            || lower == "amd radeon(tm) graphics"
            || lower.contains("radeon(tm) graphics")
            || lower.contains("llvmpipe")
        {
            return 0.25;
        }
        // Boost high-bandwidth desktop/workstation GPUs
        if lower.contains("9070")
            || lower.contains("7900")
            || lower.contains("4090")
            || lower.contains("4080")
            || lower.contains("5090")
            || lower.contains("5080")
        {
            return 1.25;
        }
        1.0
    }

    /// Probe local GPU free VRAM (in MB) using `llama-server --list-devices` first,
    /// falling back to `cfg.local_vram_mb` only if `--list-devices` cannot be queried.
    pub fn probe_local_vram_mb(cfg: &ClusterConfig) -> (u64, u64, Option<String>) {
        let args = vec!["--list-devices".to_string()];
        if let Some(combined) = Self::run_command_with_timeout(
            Self::build_command(cfg, "llama-server", &args),
            Duration::from_secs(4),
        ) {
            let (total, free, name) = Self::parse_best_gpu_from_device_list(&combined);
            if total > 0 {
                return (total, free, name);
            }
        }
        if cfg.local_vram_mb > 0 {
            return (cfg.local_vram_mb, cfg.local_vram_mb, None);
        }
        (0, 0, None)
    }

    /// Measure TCP handshake round-trip time (RTT) in milliseconds to `endpoint` (`ip:port`).
    pub async fn measure_tcp_rtt_ms(endpoint: &str, timeout_ms: u64) -> Option<f64> {
        let start = Instant::now();
        let fut = tokio::net::TcpStream::connect(endpoint);
        match tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await {
            Ok(Ok(_stream)) => Some(start.elapsed().as_secs_f64() * 1000.0),
            _ => None,
        }
    }

    /// Fast parallel `/24` LAN sweep for standalone `rpc-server` instances on `rpc_port`.
    /// Only scans physical LAN subnets (`192.168.x.x` and `10.x.x.x`), skipping WSL/Hyper-V/Docker bridges.
    pub async fn sweep_subnet_for_rpc(local_ips: &[String], rpc_port: u16) -> Vec<(String, f64)> {
        let mut prefixes: Vec<String> = Vec::new();
        for ip in local_ips {
            if !Self::is_physical_lan_ipv4(ip) {
                continue;
            }
            let parts: Vec<&str> = ip.split('.').collect();
            if parts.len() == 4 {
                let prefix = format!("{}.{}.{}", parts[0], parts[1], parts[2]);
                if !prefixes.contains(&prefix) {
                    prefixes.push(prefix);
                }
            }
        }

        let local_set: HashSet<String> = local_ips.iter().cloned().collect();
        let mut handles = Vec::new();

        for prefix in prefixes {
            for host in 1..=254u8 {
                let candidate_ip = format!("{}.{}", prefix, host);
                if local_set.contains(&candidate_ip) {
                    continue;
                }
                let endpoint = format!("{}:{}", candidate_ip, rpc_port);
                handles.push(tokio::spawn(async move {
                    Self::measure_tcp_rtt_ms(&endpoint, 450)
                        .await
                        .map(|rtt| (endpoint, rtt))
                }));
            }
        }

        let mut found = Vec::new();
        for h in handles {
            if let Ok(Some(item)) = h.await {
                found.push(item);
            }
        }
        found
    }

    /// Autonomous N-Node Worker Discovery & Multi-Interface RTT Ranker.
    ///
    /// 1. Examines every discovered `libp2p` peer's `Multiaddr` IPs and `lan_ips` from heartbeats.
    /// 2. Benchmarks TCP RTT to all interfaces of each peer and selects the **fastest reachable IP**
    ///    per peer (e.g. Ethernet `0.3ms` over Wi-Fi `8.0ms`).
    /// 3. Also probes any static fallback entries in `cfg.workers`.
    /// 4. Sweeps local `/24` subnet when `cfg.workers` is empty to discover standalone `rpc-server`
    ///    instances, probing their real VRAM via `--list-devices` and deduplicating multi-homed interfaces.
    /// 5. Ranks all reachable workers by effective speed score (low RTT + high free VRAM first).
    pub async fn discover_and_rank_workers(
        cfg: &ClusterConfig,
        peers: &[PeerInfo],
        local_ips: &[String],
    ) -> Vec<DiscoveredWorker> {
        let mut local_set: HashSet<String> = local_ips.iter().cloned().collect();
        local_set.insert("127.0.0.1".to_string());
        local_set.insert("0.0.0.0".to_string());

        let mut discovered: Vec<DiscoveredWorker> = Vec::new();
        let mut seen_ips: HashSet<String> = HashSet::new();

        // 1. Evaluate libp2p peers (picking the lowest-RTT interface for each peer)
        for peer in peers {
            let port = if peer.capabilities.rpc_port > 0 {
                peer.capabilities.rpc_port
            } else {
                cfg.rpc_port
            };

            let mut candidate_ips: Vec<String> = Vec::new();
            for ip in &peer.capabilities.lan_ips {
                if !local_set.contains(ip) && !seen_ips.contains(ip) && !candidate_ips.contains(ip)
                {
                    candidate_ips.push(ip.clone());
                }
            }
            for addr in &peer.address {
                let s = addr.to_string();
                let parts: Vec<&str> = s.split('/').collect();
                if parts.len() >= 3 && parts[1] == "ip4" {
                    let ip = parts[2].to_string();
                    if !local_set.contains(&ip)
                        && !seen_ips.contains(&ip)
                        && !candidate_ips.contains(&ip)
                    {
                        candidate_ips.push(ip);
                    }
                }
            }

            let mut best_for_peer: Option<(String, f64)> = None;
            for ip in &candidate_ips {
                let endpoint = format!("{}:{}", ip, port);
                if let Some(rtt) = Self::measure_tcp_rtt_ms(&endpoint, 600).await {
                    match &best_for_peer {
                        Some((_, best_rtt)) if rtt >= *best_rtt => {}
                        _ => best_for_peer = Some((endpoint, rtt)),
                    }
                }
            }

            if let Some((best_endpoint, best_rtt)) = best_for_peer {
                if best_endpoint
                    .split(':')
                    .next()
                    .is_some_and(|ip| seen_ips.contains(ip))
                {
                    continue;
                }
                for ip in candidate_ips {
                    seen_ips.insert(ip);
                }
                if let Some(ip_only) = best_endpoint.split(':').next() {
                    seen_ips.insert(ip_only.to_string());
                }
                // Actively probe live free VRAM on the RPC endpoint instead of trusting
                // a potentially stale Gossipsub heartbeat from before the previous model exited.
                let probed = {
                    let cfg_clone = cfg.clone();
                    let ep_clone = best_endpoint.clone();
                    tokio::task::spawn_blocking(move || {
                        Self::probe_rpc_worker_vram_mb(&cfg_clone, &ep_clone)
                    })
                    .await
                    .ok()
                    .flatten()
                };
                let (total_vram_mb, available_vram_mb, gpu_name) = match probed {
                    Some((pt, pf, pg)) if pt > 0 => {
                        info!(
                            "Live RPC VRAM probe for {}: {} / {} MB free (RTT {:.2} ms)",
                            best_endpoint, pf, pt, best_rtt
                        );
                        (pt, pf, pg.or_else(|| peer.capabilities.gpu_name.clone()))
                    }
                    _ => (
                        peer.capabilities.total_vram_mb,
                        peer.capabilities.available_vram_mb,
                        peer.capabilities.gpu_name.clone(),
                    ),
                };
                discovered.push(DiscoveredWorker {
                    endpoint: best_endpoint,
                    rtt_ms: best_rtt,
                    total_vram_mb,
                    available_vram_mb,
                    gpu_name,
                });
            }
        }

        // 2. Evaluate any static workers listed in cfg.workers (if not already discovered above)
        for raw in &cfg.workers {
            let endpoint = if raw.contains(':') {
                raw.clone()
            } else {
                format!("{}:{}", raw, cfg.rpc_port)
            };
            let ip_only = endpoint.split(':').next().unwrap_or("").to_string();
            if local_set.contains(&ip_only) || seen_ips.contains(&ip_only) {
                continue;
            }
            if let Some(rtt) = Self::measure_tcp_rtt_ms(&endpoint, 600).await {
                seen_ips.insert(ip_only);
                let (total_vram_mb, available_vram_mb, gpu_name) =
                    Self::probe_rpc_worker_vram_mb(cfg, &endpoint).unwrap_or((0, 0, None));
                discovered.push(DiscoveredWorker {
                    endpoint,
                    rtt_ms: rtt,
                    total_vram_mb,
                    available_vram_mb,
                    gpu_name,
                });
            }
        }

        // 3. Also sweep local /24 subnet when cfg.workers is empty so any standalone `rpc-server`
        //    is discovered, queried for real VRAM via `--list-devices`, and deduplicated across
        //    multi-homed interfaces (e.g. Laptop connected via both Wi-Fi .142 and Ethernet .196).
        if cfg.workers.is_empty() {
            let mut swept = Self::sweep_subnet_for_rpc(local_ips, cfg.rpc_port).await;
            // Sort by lowest RTT first so Ethernet (<1ms) is evaluated before Wi-Fi (~8ms)
            swept.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut seen_macs: HashSet<String> = HashSet::new();
            let mut seen_eth_gpus: Vec<(u64, u64, Option<String>)> = discovered
                .iter()
                .filter(|w| w.total_vram_mb > 0)
                .map(|w| (w.total_vram_mb, w.available_vram_mb, w.gpu_name.clone()))
                .collect();

            for (endpoint, rtt_ms) in swept {
                let ip_only = endpoint.split(':').next().unwrap_or("").to_string();
                if seen_ips.contains(&ip_only) || local_set.contains(&ip_only) {
                    continue;
                }
                if let Some(mac) = Self::lookup_arp_mac(&ip_only) {
                    if !seen_macs.insert(mac) {
                        seen_ips.insert(ip_only);
                        continue;
                    }
                }

                let (total_vram_mb, available_vram_mb, gpu_name) =
                    Self::probe_rpc_worker_vram_mb(cfg, &endpoint).unwrap_or((0, 0, None));

                if total_vram_mb > 0 {
                    // If we already found a fast link (e.g. Ethernet) with the exact same GPU and nearly
                    // identical free VRAM (within 32 MB), and this second candidate is a slower Wi-Fi link
                    // (rtt_ms > 2.0), skip the redundant Wi-Fi interface of that multi-homed machine.
                    let is_dup_wifi = rtt_ms > 2.0
                        && seen_eth_gpus.iter().any(|(tot, free, name)| {
                            *tot == total_vram_mb
                                && *name == gpu_name
                                && (*free as i64 - available_vram_mb as i64).unsigned_abs() <= 32
                        });
                    if is_dup_wifi {
                        info!(
                            "Skipping duplicate Wi-Fi interface {} (RTT {:.2} ms) -- same GPU already discovered on faster Ethernet link.",
                            endpoint, rtt_ms
                        );
                        seen_ips.insert(ip_only);
                        continue;
                    }
                    seen_eth_gpus.push((total_vram_mb, available_vram_mb, gpu_name.clone()));
                }

                info!(
                    "Auto-discovered standalone RPC server at {} (RTT {:.2} ms, free VRAM {} MB)",
                    endpoint, rtt_ms, available_vram_mb
                );
                seen_ips.insert(ip_only);
                discovered.push(DiscoveredWorker {
                    endpoint,
                    rtt_ms,
                    total_vram_mb,
                    available_vram_mb,
                    gpu_name,
                });
            }
        }

        // 4. Sort workers by effective score: (VRAM * bandwidth_multiplier) / (1.0 + RTT_ms * 0.5)
        discovered.sort_by(|a, b| {
            let vram_a = a.available_vram_mb.max(6600) as f64
                * Self::gpu_bandwidth_multiplier(a.gpu_name.as_deref());
            let vram_b = b.available_vram_mb.max(6600) as f64
                * Self::gpu_bandwidth_multiplier(b.gpu_name.as_deref());
            let score_a = vram_a / (1.0 + a.rtt_ms * 0.5);
            let score_b = vram_b / (1.0 + b.rtt_ms * 0.5);
            score_b
                .partial_cmp(&score_a)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        discovered
    }

    /// Computes total model size in MB on disk, automatically summing all shards if `model_path`
    /// is a multi-part GGUF (e.g. `Model-00001-of-00003.gguf`) plus any configured `draft_model`.
    pub fn estimate_total_model_mb(cfg: &ClusterConfig, model_path: &str) -> u64 {
        let mut total_bytes: u64 = 0;
        let p = Path::new(model_path);

        if let (Some(parent), Some(fname)) = (p.parent(), p.file_name().and_then(|f| f.to_str())) {
            if let Some((prefix, rest)) = fname.rsplit_once("-00001-of-") {
                let suffix = rest.trim_start_matches(|c: char| c.is_ascii_digit());
                if let Ok(entries) = std::fs::read_dir(parent) {
                    for entry in entries.flatten() {
                        if let Some(en) = entry.file_name().to_str() {
                            if en.starts_with(prefix) && en.ends_with(suffix) && en.contains("-of-") {
                                total_bytes += entry.metadata().map(|m| m.len()).unwrap_or(0);
                            }
                        }
                    }
                }
            }
        }

        if total_bytes == 0 {
            total_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
        }

        let eff = Self::resolve_speculative_for_model(cfg, model_path);
        if let Some(draft) = &eff.draft_model {
            total_bytes += std::fs::metadata(draft).map(|m| m.len()).unwrap_or(0);
        }

        total_bytes / (1024 * 1024)
    }

    /// Estimates KV cache + compute buffer VRAM overhead in MB based on `cfg.ctx_size`.
    pub fn estimate_kv_and_compute_mb(cfg: &ClusterConfig) -> u64 {
        ((cfg.ctx_size as u64) * 38) / 1024 + 900
    }

    /// Architecture-aware KV cache + compute buffer estimate using GGUF metadata when available.
    /// Falls back to `estimate_kv_and_compute_mb` if `meta` is missing or incomplete.
    pub fn estimate_kv_and_compute_mb_for_model(
        cfg: &ClusterConfig,
        meta: Option<&crate::gguf_meta::GgufMeta>,
    ) -> u64 {
        if let Some(m) = meta {
            if m.block_count > 0 && m.head_count_kv > 0 {
                // FP16 K+V bytes per token (key_length + value_length already spans K and V).
                let kv_bytes_per_token = (m.kv_layer_count() as u64)
                    * (m.head_count_kv as u64)
                    * ((m.key_length + m.value_length) as u64)
                    * 2;
                let kv_mb = (kv_bytes_per_token * (cfg.ctx_size as u64)) / (1024 * 1024);
                return kv_mb + 900;
            }
        }
        Self::estimate_kv_and_compute_mb(cfg)
    }

    /// Core N-Node Greedy Placement & Split Planner (pure function for easy unit testing).
    pub fn plan_cluster_placement_with_vram(
        cfg: &ClusterConfig,
        model_mb: u64,
        local_free_vram_mb: u64,
        ranked_workers: &[DiscoveredWorker],
    ) -> PlacementPlan {
        Self::plan_cluster_placement_with_vram_and_meta(
            cfg,
            model_mb,
            local_free_vram_mb,
            ranked_workers,
            None,
        )
    }

    /// Core N-Node Greedy Placement & Split Planner with optional GGUF architecture metadata.
    ///
    /// - Always checks if the model + KV cache fits in Queen's free VRAM (`<= 92%`) first; if so, recruits **0 workers**.
    /// - If user hardcoded `tensor_split` (e.g. `"35,65"`), recruits at most `split_parts - 1` workers so the Queen is never starved.
    /// - If the model exceeds total combined usable cluster VRAM:
    ///   - For MoE models (when `cfg.n_cpu_moe` is unset), computes the minimum `--n-cpu-moe` layers to offload.
    ///   - For dense models, populates `overflow_warning` with the estimated VRAM deficit.
    /// - Otherwise, packs the Queen's local high-bandwidth GPU first, then greedily recruits
    ///   only the minimum subset of ranked workers ($1 \dots K-1$) required to hold the overflow,
    ///   reserving KV/compute buffer headroom on each worker so workers never OOM.
    /// - Emits `--tensor-split w_1,w_2,...,w_{k-1},queen` normalized to sum to 100.
    pub fn plan_cluster_placement_with_vram_and_meta(
        cfg: &ClusterConfig,
        model_mb: u64,
        local_free_vram_mb: u64,
        ranked_workers: &[DiscoveredWorker],
        meta: Option<&crate::gguf_meta::GgufMeta>,
    ) -> PlacementPlan {
        let kv_and_compute_mb = Self::estimate_kv_and_compute_mb_for_model(cfg, meta);
        let total_required_mb = model_mb.saturating_add(kv_and_compute_mb);

        // 1. Check if 100% of model + KV cache fits inside Queen's local GPU VRAM (even if tensor_split was set)
        if cfg.auto_rpc
            && model_mb > 0
            && local_free_vram_mb > 0
            && total_required_mb <= (local_free_vram_mb * 92) / 100
        {
            info!(
                "N-Node Planner: model ({} MB) + KV/compute ({} MB) = {} MB fits in Queen VRAM ({} MB) -> recruiting 0 RPC workers.",
                model_mb, kv_and_compute_mb, total_required_mb, local_free_vram_mb
            );
            return PlacementPlan {
                selected_workers: Vec::new(),
                tensor_split: None,
                recommended_n_cpu_moe: None,
                overflow_warning: None,
            };
        }

        if ranked_workers.is_empty() {
            let mut recommended_n_cpu_moe = None;
            let mut overflow_warning = None;
            if model_mb > 0 && local_free_vram_mb > 0 {
                let usable_local = (local_free_vram_mb * 90 / 100).saturating_sub(kv_and_compute_mb);
                if model_mb > usable_local {
                    let deficit_mb = model_mb.saturating_sub(usable_local);
                    if cfg.n_cpu_moe.is_none() {
                        if let Some(m) = meta.filter(|m| m.is_moe() && m.block_count > 0) {
                            let n_layers = (((deficit_mb as f64 / model_mb as f64)
                                * (m.block_count as f64)
                                * 1.15)
                                .ceil() as u32)
                                .clamp(1, m.block_count);
                            recommended_n_cpu_moe = Some(n_layers);
                        } else {
                            overflow_warning = Some(format!(
                                "Model ({} MB) + KV ({} MB) exceeds usable local VRAM by ~{} MB; expect system RAM spill or lower ctx_size.",
                                model_mb, kv_and_compute_mb, deficit_mb
                            ));
                        }
                    }
                }
            }
            return PlacementPlan {
                selected_workers: Vec::new(),
                tensor_split: None,
                recommended_n_cpu_moe,
                overflow_warning,
            };
        }

        // If user explicitly hardcoded tensor_split in ilima.json, honor it safely by recruiting
        // at most (num_parts - 1) workers so the last split value always belongs to the Queen GPU.
        if let Some(manual_ts) = &cfg.tensor_split {
            let num_parts = manual_ts.split(',').filter(|s| !s.trim().is_empty()).count();
            let max_workers = num_parts.saturating_sub(1).max(1);
            let selected: Vec<String> = ranked_workers
                .iter()
                .take(max_workers)
                .map(|w| w.endpoint.clone())
                .collect();
            return PlacementPlan {
                selected_workers: selected,
                tensor_split: Some(manual_ts.clone()),
                recommended_n_cpu_moe: None,
                overflow_warning: None,
            };
        }

        // If we don't know model size or local VRAM, recruit top worker and let llama.cpp split
        if model_mb == 0 || local_free_vram_mb == 0 {
            return PlacementPlan {
                selected_workers: vec![ranked_workers[0].endpoint.clone()],
                tensor_split: None,
                recommended_n_cpu_moe: None,
                overflow_warning: None,
            };
        }

        // 2. Greedy Queen-First Packing:
        // Keep ~90% of Queen free VRAM usable, minus ~55% of the KV/compute overhead on Queen.
        // When built-in MTP (--spec-type draft-mtp) is enabled, reserve an extra 2450 MB on Queen
        // for the in-place blk.64 MTP draft context, h_nextn buffer, multi-sequence recurrent state,
        // and desktop GUI headroom so Vulkan0 never spills into WDDM shared system RAM
        // (producing "35,65" on 16GB Queen + 8GB Worker).
        let mtp_queen_headroom_mb = if matches!(
            cfg.spec_type.as_deref(),
            Some("draft-mtp" | "draft-dflash" | "draft-dflash2")
        ) {
            2450
        } else {
            0
        };
        let queen_usable_for_weights = (local_free_vram_mb * 90 / 100)
            .saturating_sub((kv_and_compute_mb * 55) / 100)
            .saturating_sub(mtp_queen_headroom_mb);

        // Compute total usable VRAM across all ranked workers to detect cluster-wide overflow
        let worker_usables: Vec<u64> = ranked_workers
            .iter()
            .map(|w| {
                // If worker didn't report VRAM (e.g. standalone rpc-server on an 8GB laptop), assume ~6600 MB free
                let w_free = if w.available_vram_mb > 0 {
                    w.available_vram_mb
                } else {
                    6600
                };
                // Reserve ~550 MB on each worker for RPC compute graph buffers + KV cache share (prevents 8GB worker OOM)
                ((w_free * 85) / 100).saturating_sub(300).max(512)
            })
            .collect();
        let total_workers_usable_mb: u64 = worker_usables.iter().copied().sum();
        let total_cluster_usable_mb = queen_usable_for_weights.saturating_add(total_workers_usable_mb);

        let mut recommended_n_cpu_moe: Option<u32> = None;
        let mut overflow_warning: Option<String> = None;
        let mut gpu_model_mb = model_mb;

        if model_mb > total_cluster_usable_mb {
            let deficit_mb = model_mb.saturating_sub(total_cluster_usable_mb);
            if cfg.n_cpu_moe.is_none() {
                if meta.is_some_and(|m| m.is_moe()) && cfg.tensor_split.is_none() {
                    // Empirically, letting llama.cpp run native `--fit on --load-mode none --prio 2 --poll 100`
                    // across recruited worker(s) is ~2.7x faster decode / 3.2x faster prefill than rigid
                    // `--fit off --tensor-split ... --n-cpu-moe` on MoE architectures.
                    let selected_workers: Vec<String> = ranked_workers
                        .iter()
                        .map(|w| w.endpoint.clone())
                        .collect();
                    info!(
                        "Cluster Overflow (MoE): model={} MB > usable={} MB (deficit {} MB) -> deferring to llama.cpp --fit on --load-mode none across {:?}.",
                        model_mb, total_cluster_usable_mb, deficit_mb, selected_workers
                    );
                    return PlacementPlan {
                        selected_workers,
                        tensor_split: None,
                        recommended_n_cpu_moe: None,
                        overflow_warning: None,
                    };
                } else if meta.is_some_and(|m| m.is_moe() && m.block_count > 0) {
                    let m = meta.unwrap();
                    let n_layers = (((deficit_mb as f64 / model_mb as f64)
                        * (m.block_count as f64)
                        * 1.15)
                        .ceil() as u32)
                        .clamp(1, m.block_count);
                    let offloaded_mb = (model_mb as f64
                        * (n_layers as f64 / m.block_count as f64)
                        * 0.85) as u64;
                    gpu_model_mb = model_mb.saturating_sub(offloaded_mb).max(1024);
                    recommended_n_cpu_moe = Some(n_layers);
                    info!(
                        "Cluster Overflow (MoE): model={} MB > usable={} MB (deficit {} MB) -> auto-setting --n-cpu-moe {} (gpu_model={} MB).",
                        model_mb, total_cluster_usable_mb, deficit_mb, n_layers, gpu_model_mb
                    );
                } else {
                    overflow_warning = Some(format!(
                        "Model ({} MB) + KV ({} MB) exceeds usable cluster VRAM by ~{} MB; expect system RAM spill or lower ctx_size.",
                        model_mb, kv_and_compute_mb, deficit_mb
                    ));
                }
            }
        }

        let queen_weight_mb = queen_usable_for_weights
            .min(gpu_model_mb.saturating_sub(512))
            .max(gpu_model_mb / 4);

        let mut remaining_mb = gpu_model_mb.saturating_sub(queen_weight_mb);
        let mut selected_workers: Vec<String> = Vec::new();
        let mut worker_allocs_mb: Vec<u64> = Vec::new();

        for (w, w_usable_mb) in ranked_workers.iter().zip(worker_usables.iter().copied()) {
            if remaining_mb == 0 {
                break;
            }
            let alloc_mb = remaining_mb.min(w_usable_mb);

            selected_workers.push(w.endpoint.clone());
            worker_allocs_mb.push(alloc_mb);
            remaining_mb = remaining_mb.saturating_sub(alloc_mb);
        }

        // 3. Build --tensor-split in llama-server order: [worker_1, ..., worker_{k-1}, queen]
        let mut raw_parts = worker_allocs_mb;
        raw_parts.push(queen_weight_mb);
        let total_alloc: u64 = raw_parts.iter().sum::<u64>().max(1);

        let mut pcts: Vec<u64> = raw_parts
            .iter()
            .map(|x| ((x * 100 + total_alloc / 2) / total_alloc).max(1))
            .collect();

        // Adjust the last element (Queen) so the percentages sum to exactly 100
        let sum_workers: u64 = pcts[..pcts.len() - 1].iter().sum();
        if sum_workers < 100 {
            if let Some(last) = pcts.last_mut() {
                *last = 100 - sum_workers;
            }
        }

        let split_str = pcts
            .iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join(",");

        info!(
            "N-Node Planner: model={} MB (gpu={} MB), kv={} MB, ctx={} -> recruited {}/{} workers {:?} with --tensor-split {} (n_cpu_moe={:?})",
            model_mb,
            gpu_model_mb,
            kv_and_compute_mb,
            cfg.ctx_size,
            selected_workers.len(),
            ranked_workers.len(),
            selected_workers,
            split_str,
            recommended_n_cpu_moe
        );

        PlacementPlan {
            selected_workers,
            tensor_split: Some(split_str),
            recommended_n_cpu_moe,
            overflow_warning,
        }
    }

    /// Wrapper that reads the `.gguf` file size on disk (including shards and draft model),
    /// inspects GGUF architecture metadata, and probes local VRAM before calling
    /// `plan_cluster_placement_with_vram_and_meta`.
    /// Uses `local_free_vram_mb` when background apps consume > 1200 MB beyond normal
    /// Windows WDDM desktop reservation; otherwise keeps `total_vram_mb.max(local_free_vram_mb)`.
    pub fn plan_cluster_placement(
        cfg: &ClusterConfig,
        model_path: &str,
        ranked_workers: &[DiscoveredWorker],
    ) -> PlacementPlan {
        let eff = Self::resolve_speculative_for_model(cfg, model_path);
        let model_mb = Self::estimate_total_model_mb(&eff, model_path);
        let meta = crate::gguf_meta::read_gguf_meta(model_path);
        let (total_vram_mb, local_free_vram_mb, _) = Self::probe_local_vram_mb(&eff);
        let effective_queen_vram_mb = if local_free_vram_mb > 0 {
            if total_vram_mb == 0 || total_vram_mb.saturating_sub(local_free_vram_mb) > 1200 {
                info!(
                    "Queen VRAM probe: {} / {} MB free (background apps using ~{} MB); planning from live free VRAM.",
                    local_free_vram_mb,
                    total_vram_mb,
                    total_vram_mb.saturating_sub(local_free_vram_mb)
                );
                local_free_vram_mb
            } else {
                total_vram_mb.max(local_free_vram_mb)
            }
        } else {
            total_vram_mb
        };
        Self::plan_cluster_placement_with_vram_and_meta(
            &eff,
            model_mb,
            effective_queen_vram_mb,
            ranked_workers,
            meta.as_ref(),
        )
    }

    /// Pre-flight check: verify every RPC worker port accepts a TCP connection within 2 seconds.
    pub async fn check_workers_reachable(workers: &[String]) -> Result<(), String> {
        for worker in workers {
            let connect_fut = tokio::net::TcpStream::connect(worker);
            match tokio::time::timeout(Duration::from_secs(2), connect_fut).await {
                Ok(Ok(_stream)) => {
                    info!("Pre-flight RPC check passed for worker {}", worker);
                }
                Ok(Err(e)) => {
                    return Err(format!(
                        "Worker {} is unreachable ({}). Is `ilima worker` running and port 50052 open in the firewall?",
                        worker, e
                    ));
                }
                Err(_) => {
                    return Err(format!(
                        "Timed out connecting to worker {} (2s). Check the worker IP and firewall.",
                        worker
                    ));
                }
            }
        }
        Ok(())
    }

    /// Wait until llama-server answers /health with 200, or until the timeout,
    /// or returns immediately false if the child process exited prematurely.
    pub async fn wait_until_healthy(port: u16, timeout_secs: u64) -> bool {
        Self::wait_until_healthy_with_child(port, timeout_secs, None).await
    }

    /// Wait until llama-server answers /health with 200, or aborts immediately if child exited.
    pub async fn wait_until_healthy_with_child(
        port: u16,
        timeout_secs: u64,
        child_lock: Option<std::sync::Arc<std::sync::Mutex<Option<Child>>>>,
    ) -> bool {
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/health", port);
        let start = Instant::now();
        loop {
            // Check if child process has exited
            if let Some(ref lock) = child_lock {
                if let Ok(mut guard) = lock.lock() {
                    if let Some(child) = guard.as_mut() {
                        if let Ok(Some(status)) = child.try_wait() {
                            eprintln!("llama-server process exited prematurely: {}", status);
                            return false;
                        }
                    }
                }
            }

            if let Ok(resp) = client.get(&url).send().await {
                if resp.status().is_success() {
                    return true;
                }
            }
            if start.elapsed() >= Duration::from_secs(timeout_secs) {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// Sends a chat request to the running llama-server.
    /// Returns (answer text, tokens per second if llama-server reported it).
    pub async fn generate_completion(
        prompt: &str,
        server_port: u16,
        max_tokens: u32,
    ) -> Result<(String, Option<f64>), String> {
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", server_port);

        let body = serde_json::json!({
            "messages": [
                { "role": "system", "content": "You are a helpful assistant. Keep any internal reasoning concise and directly provide the complete, detailed final answer." },
                { "role": "user", "content": prompt }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "cache_prompt": true
        });

        let resp = client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Failed to connect to llama-server: {}. Is it running?", e))?;

        if !resp.status().is_success() {
            let code = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("llama-server returned {}: {}", code, text));
        }

        let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
        let content = {
            let c = json["choices"][0]["message"]["content"].as_str().unwrap_or("").trim();
            let r = json["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("").trim();
            if !c.is_empty() && !r.is_empty() {
                format!("<think>\n{}\n</think>\n\n{}", r, c)
            } else if !c.is_empty() {
                c.to_string()
            } else if !r.is_empty() {
                r.to_string()
            } else {
                String::new()
            }
        };
        let tps = json["timings"]["predicted_per_second"].as_f64();
        Ok((content, tps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_workers() -> Vec<DiscoveredWorker> {
        vec![
            DiscoveredWorker {
                endpoint: "192.168.1.50:50052".to_string(),
                rtt_ms: 0.35,
                total_vram_mb: 8192,
                available_vram_mb: 7000,
                gpu_name: Some("NVIDIA GeForce RTX 5050 Laptop GPU".to_string()),
            },
            DiscoveredWorker {
                endpoint: "192.168.1.51:50052".to_string(),
                rtt_ms: 9.5,
                total_vram_mb: 8192,
                available_vram_mb: 7000,
                gpu_name: Some("Secondary Wi-Fi Node".to_string()),
            },
        ]
    }

    #[test]
    fn test_small_model_runs_100_percent_locally() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 8192;
        cfg.tensor_split = Some("35,65".to_string()); // Even if manual split is set, small model runs locally!
        let workers = sample_workers();

        // 6.5 GB model on 16 GB Queen -> fits 100% locally, recruits 0 workers
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram(&cfg, 6500, 16304, &workers);
        assert!(plan.selected_workers.is_empty());
        assert_eq!(plan.tensor_split, None);
    }

    #[test]
    fn test_manual_split_caps_recruited_workers_count() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 64192;
        cfg.tensor_split = Some("35,65".to_string()); // 2-part split -> max 1 worker + 1 Queen
        let workers = sample_workers();

        let plan = LlamaCppBackend::plan_cluster_placement_with_vram(&cfg, 16500, 16304, &workers);
        assert_eq!(plan.selected_workers, vec!["192.168.1.50:50052".to_string()]);
        assert_eq!(plan.tensor_split, Some("35,65".to_string()));
    }

    #[test]
    fn test_27b_model_recruits_single_fastest_worker_with_22_78_split() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 64192;
        let workers = sample_workers();

        // 16.5 GB model (16500 MB) + 64k ctx on 16304 MB Queen -> recruits ONLY first worker (22,78)
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram(&cfg, 16500, 16304, &workers);
        assert_eq!(plan.selected_workers, vec!["192.168.1.50:50052".to_string()]);
        assert_eq!(plan.tensor_split, Some("22,78".to_string()));
    }

    #[test]
    fn test_27b_model_with_draft_mtp_computes_35_65_split() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 64192;
        cfg.spec_type = Some("draft-mtp".to_string());
        let workers = sample_workers();

        // 15.66 GB model (16035 MB) + 64k ctx + built-in MTP on 16304 MB Queen -> 32,68 split
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram(&cfg, 16035, 16304, &workers);
        assert_eq!(plan.selected_workers, vec!["192.168.1.50:50052".to_string()]);
        assert_eq!(plan.tensor_split, Some("35,65".to_string()));
    }

    #[test]
    fn test_70b_model_recruits_multiple_workers() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 32768;
        let workers = vec![
            DiscoveredWorker {
                endpoint: "192.168.1.50:50052".to_string(),
                rtt_ms: 0.35,
                total_vram_mb: 12288,
                available_vram_mb: 11000,
                gpu_name: None,
            },
            DiscoveredWorker {
                endpoint: "192.168.1.51:50052".to_string(),
                rtt_ms: 0.45,
                total_vram_mb: 12288,
                available_vram_mb: 11000,
                gpu_name: None,
            },
            DiscoveredWorker {
                endpoint: "192.168.1.52:50052".to_string(),
                rtt_ms: 0.55,
                total_vram_mb: 8192,
                available_vram_mb: 7500,
                gpu_name: None,
            },
        ];

        // 36 GB model (36000 MB) on 16 GB Queen + 3 workers -> recruits all 3 workers
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram(&cfg, 36000, 16304, &workers);
        assert_eq!(plan.selected_workers.len(), 3);
        assert!(plan.tensor_split.is_some());
        let parts: Vec<u64> = plan
            .tensor_split
            .unwrap()
            .split(',')
            .map(|s| s.parse::<u64>().unwrap())
            .collect();
        assert_eq!(parts.len(), 4); // 3 workers + 1 Queen
        assert_eq!(parts.iter().sum::<u64>(), 100);
    }

    #[test]
    fn test_parse_best_gpu_prefers_discrete_over_igpu() {
        let sample_output = "\
ggml_vulkan: Found 2 Vulkan devices:
Vulkan0: AMD Radeon(TM) Graphics (8192 MiB, 7900 MiB free)
Vulkan1: AMD Radeon RX 9070 XT (16384 MiB, 15800 MiB free)
";
        let (total, free, name) = LlamaCppBackend::parse_best_gpu_from_device_list(sample_output);
        assert_eq!(total, 16384);
        assert_eq!(free, 15800);
        assert_eq!(name.as_deref(), Some("AMD Radeon RX 9070 XT"));
    }

    #[test]
    fn test_parse_rpc_device_from_list() {
        let sample = "\
ggml_rpc: connecting to 192.168.1.50:50052
Available devices:
  RPC0[192.168.1.50:50052]: NVIDIA GeForce RTX 5050 Laptop GPU (8150 MiB, 7070 MiB free)
  Vulkan0: AMD Radeon RX 9070 XT (16384 MiB, 15800 MiB free)
";
        let parsed = LlamaCppBackend::parse_rpc_device_from_list(sample);
        assert_eq!(
            parsed,
            Some((
                8150,
                7070,
                Some("NVIDIA GeForce RTX 5050 Laptop GPU".to_string())
            ))
        );
    }

    #[test]
    fn test_is_physical_lan_ipv4_filters_virtual_subnets() {
        assert!(LlamaCppBackend::is_physical_lan_ipv4("192.168.1.10"));
        assert!(LlamaCppBackend::is_physical_lan_ipv4("10.0.0.15"));
        assert!(!LlamaCppBackend::is_physical_lan_ipv4("172.24.16.1")); // WSL2 / Hyper-V
        assert!(!LlamaCppBackend::is_physical_lan_ipv4("127.0.0.1"));
    }

    #[test]
    fn test_gpu_bandwidth_multiplier_penalizes_igpu() {
        assert!(LlamaCppBackend::gpu_bandwidth_multiplier(Some("AMD Radeon(TM) Graphics")) < 0.5);
        assert!(LlamaCppBackend::gpu_bandwidth_multiplier(Some("Intel(R) UHD Graphics 770")) < 0.5);
        assert!(LlamaCppBackend::gpu_bandwidth_multiplier(Some("AMD Radeon RX 9070 XT")) > 1.1);
        assert_eq!(LlamaCppBackend::gpu_bandwidth_multiplier(Some("NVIDIA GeForce RTX 5050 Laptop GPU")), 1.0);
    }

    #[test]
    fn test_resolve_speculative_for_model_auto_detects_dflash_mtp_and_plain() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("ilima_spec_test_{}", stamp));
        let dflash_dir = root.join("muse");
        let mtp_dir = root.join("qwen");
        let plain_dir = root.join("plain");
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::create_dir_all(&mtp_dir).unwrap();
        std::fs::create_dir_all(&plain_dir).unwrap();

        let muse_model = dflash_dir.join("Muse-30B.gguf");
        let muse_draft = dflash_dir.join("dflash-Muse-30B.gguf");
        std::fs::write(&muse_model, b"GGUF-muse").unwrap();
        std::fs::write(&muse_draft, b"GGUF-header-DFlash-2-meta").unwrap();

        let qwen_model = mtp_dir.join("Qwen-27B.gguf");
        std::fs::write(&qwen_model, b"GGUF-blk.64.nextn.weight").unwrap();

        let plain_model = plain_dir.join("Plain-8B.gguf");
        std::fs::write(&plain_model, b"GGUF-standard-layers").unwrap();

        let mut cfg = ClusterConfig::default();
        cfg.spec_type = Some("draft-mtp".to_string());
        cfg.draft_model = Some(muse_draft.to_string_lossy().to_string());
        cfg.cache_reuse = 256;
        cfg.draft_device = Some("Vulkan0".to_string());

        let muse_eff = LlamaCppBackend::resolve_speculative_for_model(
            &cfg,
            &muse_model.to_string_lossy(),
        );
        assert_eq!(muse_eff.spec_type.as_deref(), Some("draft-dflash2"));
        assert_eq!(muse_eff.draft_max, 15);
        assert_eq!(muse_eff.cache_reuse, 0);
        assert!(muse_eff
            .draft_model
            .as_deref()
            .unwrap()
            .ends_with("dflash-Muse-30B.gguf"));
        assert!(muse_eff
            .extra_server_args
            .iter()
            .any(|a| a == "--spec-draft-sampling"));

        let qwen_eff = LlamaCppBackend::resolve_speculative_for_model(
            &muse_eff,
            &qwen_model.to_string_lossy(),
        );
        assert_eq!(qwen_eff.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(qwen_eff.draft_model, None);
        assert_eq!(qwen_eff.draft_max, 2);
        assert!(!qwen_eff
            .extra_server_args
            .iter()
            .any(|a| a == "--spec-draft-sampling"));

        let plain_eff = LlamaCppBackend::resolve_speculative_for_model(
            &muse_eff,
            &plain_model.to_string_lossy(),
        );
        assert_eq!(plain_eff.spec_type, None);
        assert_eq!(plain_eff.draft_model, None);
        assert!(!plain_eff
            .extra_server_args
            .iter()
            .any(|a| a == "--spec-draft-sampling"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_moe_overflow_defers_to_native_fit_on() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 32768;
        cfg.n_cpu_moe = None;
        cfg.tensor_split = None;
        let workers = vec![DiscoveredWorker {
            endpoint: "192.168.1.50:50052".to_string(),
            rtt_ms: 0.4,
            total_vram_mb: 8150,
            available_vram_mb: 7200,
            gpu_name: Some("NVIDIA GeForce RTX 5050 Laptop GPU".to_string()),
        }];
        let moe = crate::gguf_meta::GgufMeta {
            architecture: "qwen3moe".to_string(),
            block_count: 48,
            head_count_kv: 4,
            key_length: 128,
            value_length: 128,
            embedding_length: 2048,
            expert_count: 128,
            expert_used_count: 8,
            full_attention_interval: 0,
        };
        // 22 GB MoE on 16 GB Queen + 8 GB Worker -> recruits workers and defers to llama.cpp `--fit on`
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram_and_meta(
            &cfg,
            22500,
            16304,
            &workers,
            Some(&moe),
        );
        assert_eq!(plan.selected_workers, vec!["192.168.1.50:50052".to_string()]);
        assert!(plan.tensor_split.is_none());
        assert!(plan.recommended_n_cpu_moe.is_none());
        assert!(plan.overflow_warning.is_none());
    }

    #[test]
    fn test_server_args_moe_auto_fit() {
        use std::io::Write;
        use std::time::{SystemTime, UNIX_EPOCH};

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
            push_str(buf, key);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, val);
        }
        fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
            push_str(buf, key);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }

        let mut kv = Vec::new();
        push_kv_str(&mut kv, "general.architecture", "qwen4exp");
        push_kv_u32(&mut kv, "qwen4exp.block_count", 41);
        push_kv_u32(&mut kv, "qwen4exp.expert_count", 256);

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("ilima_moe_args_{}.gguf", stamp));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();
        f.write_all(&3u64.to_le_bytes()).unwrap();
        f.write_all(&kv).unwrap();
        drop(f);

        let mut cfg = ClusterConfig::default();
        cfg.extra_server_args = vec!["-fa".to_string(), "on".to_string(), "--fit".to_string(), "off".to_string()];
        let workers = vec!["192.168.1.50:50052".to_string()];
        let args = LlamaCppBackend::server_args(&cfg, &path.to_string_lossy(), &workers);
        let _ = std::fs::remove_file(&path);

        assert!(!args.iter().any(|a| a == "-ngl"));
        assert!(!args.iter().any(|a| a == "--tensor-split"));
        assert!(args.windows(2).any(|w| w == ["--fit", "on"]));
        assert!(!args.windows(2).any(|w| w == ["--fit", "off"]));
        assert!(args.windows(2).any(|w| w == ["--load-mode", "none"]));
        assert!(args.windows(2).any(|w| w == ["--prio", "2"]));
        assert!(args.windows(2).any(|w| w == ["--poll", "100"]));
    }

    #[test]
    fn test_dense_overflow_sets_warning() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 32768;
        let workers = vec![DiscoveredWorker {
            endpoint: "192.168.1.50:50052".to_string(),
            rtt_ms: 0.4,
            total_vram_mb: 8150,
            available_vram_mb: 7200,
            gpu_name: Some("NVIDIA GeForce RTX 5050 Laptop GPU".to_string()),
        }];
        let dense = crate::gguf_meta::GgufMeta {
            architecture: "qwen2".to_string(),
            block_count: 64,
            head_count_kv: 8,
            key_length: 128,
            value_length: 128,
            embedding_length: 5120,
            expert_count: 0,
            expert_used_count: 0,
            full_attention_interval: 0,
        };
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram_and_meta(
            &cfg,
            26000,
            16304,
            &workers,
            Some(&dense),
        );
        assert!(plan.recommended_n_cpu_moe.is_none());
        assert!(plan.overflow_warning.is_some());
    }

    #[test]
    fn test_accurate_gguf_kv_sizing_gqa() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 65536;
        let flat = LlamaCppBackend::estimate_kv_and_compute_mb(&cfg);
        let gqa = crate::gguf_meta::GgufMeta {
            architecture: "qwen3moe".to_string(),
            block_count: 40,
            head_count_kv: 2,
            key_length: 128,
            value_length: 128,
            embedding_length: 2048,
            expert_count: 128,
            expert_used_count: 8,
            full_attention_interval: 0,
        };
        let accurate = LlamaCppBackend::estimate_kv_and_compute_mb_for_model(&cfg, Some(&gqa));
        // 40 * 2 * 256 * 2 bytes/tok = 40960 B/tok -> 2560 MB @ 64k + 900 = 3460 MB vs flat 3332 MB
        assert_eq!(accurate, 3460);
        // Smaller GQA model (e.g. 24 blocks, 2 kv heads -> 1536 + 900 = 2436 MB) is well below flat
        let small_gqa = crate::gguf_meta::GgufMeta { block_count: 24, ..gqa };
        let small_acc = LlamaCppBackend::estimate_kv_and_compute_mb_for_model(&cfg, Some(&small_gqa));
        assert!(small_acc < flat);
    }

    #[test]
    fn test_hybrid_qwen35_kv_sizing_and_clean_split() {
        let mut cfg = ClusterConfig::default();
        cfg.ctx_size = 65536;
        cfg.spec_type = Some("draft-mtp".to_string());
        let hybrid = crate::gguf_meta::GgufMeta {
            architecture: "qwen35".to_string(),
            block_count: 65,
            head_count_kv: 4,
            key_length: 256,
            value_length: 256,
            embedding_length: 5120,
            expert_count: 0,
            expert_used_count: 0,
            full_attention_interval: 4,
        };
        // 16 KV layers * 4 heads * 512 * 2 B/tok = 65536 B/tok -> 4096 MB @ 64k + 900 = 4996 MB
        let kv_mb = LlamaCppBackend::estimate_kv_and_compute_mb_for_model(&cfg, Some(&hybrid));
        assert_eq!(kv_mb, 4996);

        let workers = vec![DiscoveredWorker {
            endpoint: "192.168.1.50:50052".to_string(),
            rtt_ms: 1.3,
            total_vram_mb: 8123,
            available_vram_mb: 7070,
            gpu_name: Some("NVIDIA GeForce RTX 5050 Laptop GPU".to_string()),
        }];

        // At 64k ctx without draft-mtp headroom (or 32k ctx with draft-mtp), 2-node cluster fits cleanly.
        let mut cfg_no_mtp = cfg.clone();
        cfg_no_mtp.spec_type = None;
        let plan = LlamaCppBackend::plan_cluster_placement_with_vram_and_meta(
            &cfg_no_mtp,
            16031,
            16304,
            &workers,
            Some(&hybrid),
        );
        assert_eq!(plan.selected_workers.len(), 1);
        assert!(plan.overflow_warning.is_none());
        assert!(plan.tensor_split.is_some());
        let parts: Vec<u64> = plan
            .tensor_split
            .unwrap()
            .split(',')
            .map(|s| s.parse::<u64>().unwrap())
            .collect();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts.iter().sum::<u64>(), 100);

        // At 32k ctx with draft-mtp, 2-node cluster also fits with zero overflow warning (~34,66).
        let mut cfg_32k_mtp = cfg.clone();
        cfg_32k_mtp.ctx_size = 32768;
        let plan_32k = LlamaCppBackend::plan_cluster_placement_with_vram_and_meta(
            &cfg_32k_mtp,
            16031,
            16304,
            &workers,
            Some(&hybrid),
        );
        assert_eq!(plan_32k.selected_workers.len(), 1);
        assert!(plan_32k.overflow_warning.is_none());
        let parts_32k: Vec<u64> = plan_32k
            .tensor_split
            .unwrap()
            .split(',')
            .map(|s| s.parse::<u64>().unwrap())
            .collect();
        assert_eq!(parts_32k.len(), 2);
        assert_eq!(parts_32k.iter().sum::<u64>(), 100);
        assert!(parts_32k[0] >= 30 && parts_32k[0] <= 40);
    }
}