use axum::{
    extract::{Json, State},
    routing::{get, post},
    Router,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tower_http::cors::CorsLayer;
use crate::scheduler::Scheduler;
use crate::backend::llama_cpp::LlamaCppBackend;
use crate::cluster_config::ClusterConfig;
use crate::telemetry::{self, TelemetryStore, TokenMetricRecord};


#[derive(Clone)]
pub struct AppState {
    pub scheduler: Arc<Mutex<Scheduler>>,
    pub server_process: Arc<Mutex<Option<std::process::Child>>>,
    pub current_config: Arc<Mutex<Option<ServerConfig>>>,
    pub model_status: Arc<Mutex<ModelStatus>>,
    pub cluster: Arc<Mutex<ClusterConfig>>,
    pub telemetry: Arc<TelemetryStore>,
    /// Only one question is sent to llama-server at a time; others wait here (a simple queue).
    pub inference_queue: Arc<tokio::sync::Mutex<()>>,
    /// Serializes model loading so concurrent triggers (startup, watcher, API, OpenAI auto-switch) never race.
    pub load_lock: Arc<tokio::sync::Mutex<()>>,
    /// Verified clean `(model, topology)` split profiles persisted across restarts.
    pub split_profiles: Arc<crate::split_profiles::SplitProfileStore>,
    /// Pending post-load split optimization suggestion surfaced to the dashboard.
    pub split_recommendation: Arc<Mutex<Option<crate::split_profiles::SplitRecommendation>>>,
    /// Non-fatal overflow warning when a dense model exceeds combined usable cluster VRAM.
    pub overflow_warning: Arc<Mutex<Option<String>>>,
}

#[derive(Clone, PartialEq, serde::Serialize)]
pub enum ModelStatus {
    Offline,
    Loading,
    Active,
    Error(String),
}

/// What is currently loaded in llama-server.
#[derive(Clone, PartialEq)]
pub struct ServerConfig {
    pub model_path: String,
    pub workers: Vec<String>,
    pub worker_details: Vec<crate::scheduler::DiscoveredWorker>,
    pub tensor_split: Option<String>,
    pub spec_type: Option<String>,
    pub n_cpu_moe: Option<u32>,
}

/// Stop any running llama-server, autonomously discover & rank N-node workers,
/// compute the greedy placement plan for `model_path`, and wait until llama-server is healthy.
async fn load_model_and_wait(state: AppState, model_path: String) {
    // 0. Serialize all load attempts so concurrent callers never kill each other's llama-server
    let _load_guard = state.load_lock.lock().await;

    let mut cfg = state.cluster.lock().unwrap().clone();
    crate::runtime_manager::ensure_runtime_ready(&mut cfg).await;
    state.cluster.lock().unwrap().llama_bin_dir = cfg.llama_bin_dir.clone();
    let mut cfg = cfg.effective_for_model(&model_path);

    let peers_empty = state.scheduler.lock().unwrap().peers.is_empty();
    if cfg.workers.is_empty() && peers_empty {
        println!("No static workers in ilima.json; waiting up to 2s for mDNS peer discovery...");
        tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
    }

    *state.model_status.lock().unwrap() = ModelStatus::Loading;
    *state.split_recommendation.lock().unwrap() = None;
    *state.overflow_warning.lock().unwrap() = None;

    // 1. Stop the old server FIRST so its VRAM is freed before we probe local & worker free VRAM!
    let mut stopped_existing = false;
    {
        let mut guard = state.server_process.lock().unwrap();
        if let Some(mut child) = guard.take() {
            println!("Stopping current llama-server...");
            let _ = child.kill();
            let _ = child.wait();
            stopped_existing = true;
        }
    }
    LlamaCppBackend::kill_stale_servers(&cfg);
    if stopped_existing {
        println!("Waiting 1.0s for GPU & RPC worker VRAM to settle...");
        tokio::time::sleep(tokio::time::Duration::from_millis(1000)).await;
    }

    // Periodically prune stale Gossipsub peers while refreshing cluster placement
    state.scheduler.lock().unwrap().cleanup_stale_peers();

    // Take a Send-safe snapshot of peers before awaiting TCP RTT probes
    let peers_snapshot: Vec<crate::scheduler::PeerInfo> = {
        let sched = state.scheduler.lock().unwrap();
        sched.peers.values().cloned().collect()
    };
    let local_ips = crate::runtime_manager::detect_local_ipv4s();

    // 2. Discover & rank all reachable workers across all interfaces (Ethernet > Wi-Fi)
    let ranked_workers =
        LlamaCppBackend::discover_and_rank_workers(&cfg, &peers_snapshot, &local_ips).await;

    // 3. Compute N-node greedy placement plan (recruits 0..K-1 workers + normalized tensor_split)
    let user_pinned_split = cfg.tensor_split.is_some();
    let user_pinned_moe = cfg.n_cpu_moe.is_some();
    let plan = LlamaCppBackend::plan_cluster_placement(&cfg, &model_path, &ranked_workers);
    *state.overflow_warning.lock().unwrap() = plan.overflow_warning.clone();

    let workers = plan.selected_workers;
    let worker_details: Vec<crate::scheduler::DiscoveredWorker> = ranked_workers
        .into_iter()
        .filter(|w| workers.contains(&w.endpoint))
        .collect();
    if workers.is_empty() {
        cfg.tensor_split = None;
    } else if !user_pinned_split {
        cfg.tensor_split = plan.tensor_split;
    }
    if !user_pinned_moe {
        cfg.n_cpu_moe = plan.recommended_n_cpu_moe;
    }

    // Apply a verified clean split profile for this (model, topology) if user did not hardcode split
    let model_filename = std::path::Path::new(&model_path)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let (local_total_vram_mb, _, _) = LlamaCppBackend::probe_local_vram_mb(&cfg);
    let worker_totals_mb: Vec<u64> = worker_details.iter().map(|w| w.total_vram_mb).collect();
    let topo_key = crate::split_profiles::topology_key(local_total_vram_mb, &worker_totals_mb);
    if !user_pinned_split && !workers.is_empty() {
        if let Some(profile) = state.split_profiles.get(&model_filename, &topo_key) {
            let expected_parts = workers.len() + 1;
            let actual_parts = profile
                .tensor_split
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .count();
            if profile.verified_spill_mb <= 150 && actual_parts == expected_parts {
                println!(
                    "Applying verified split profile for {} [{}]: --tensor-split {} (n_cpu_moe={:?}, prev spill={} MB)",
                    model_filename,
                    topo_key,
                    profile.tensor_split,
                    profile.n_cpu_moe,
                    profile.verified_spill_mb
                );
                cfg.tensor_split = Some(profile.tensor_split);
                if !user_pinned_moe && profile.n_cpu_moe.is_some() {
                    cfg.n_cpu_moe = profile.n_cpu_moe;
                }
            }
        }
    }

    // 4. Pre-flight check: verify every selected RPC worker is reachable
    if !workers.is_empty() {
        if let Err(err_msg) = LlamaCppBackend::check_workers_reachable(&workers).await {
            println!("Pre-flight worker check failed: {}", err_msg);
            *state.model_status.lock().unwrap() = ModelStatus::Error(err_msg);
            return;
        }
    }

    let resolved_spec = LlamaCppBackend::resolve_speculative_for_model(&cfg, &model_path).spec_type;
    let active_tensor_split = cfg.tensor_split.clone();
    let active_n_cpu_moe = cfg.n_cpu_moe;
    *state.current_config.lock().unwrap() = Some(ServerConfig {
        model_path: model_path.clone(),
        workers: workers.clone(),
        worker_details,
        tensor_split: active_tensor_split.clone(),
        spec_type: resolved_spec,
        n_cpu_moe: active_n_cpu_moe,
    });

    println!(
        "Starting llama-server for {} with workers {:?}, tensor_split {:?}, n_cpu_moe {:?}",
        model_path, workers, cfg.tensor_split, cfg.n_cpu_moe
    );
    match LlamaCppBackend::start_server(&cfg, &model_path, &workers) {
        Ok(child) => {
            *state.server_process.lock().unwrap() = Some(child);
            println!("Waiting up to {} seconds for the model to load...", cfg.load_timeout_secs);
            let ok = LlamaCppBackend::wait_until_healthy_with_child(
                cfg.server_port,
                cfg.load_timeout_secs,
                Some(state.server_process.clone()),
            ).await;
            let mut status = state.model_status.lock().unwrap();
            if ok {
                println!("Model {} loaded and ready.", model_path);
                *status = ModelStatus::Active;
                drop(status);

                // Post-load settle check (10s): lets the 5s hardware sampler observe steady-state
                // WDDM shared spill and either save a verified clean profile or surface a 1-click recommendation.
                let check_state = state.clone();
                let check_model_path = model_path.clone();
                let check_model_name = model_filename;
                let check_topo = topo_key;
                let check_split = active_tensor_split;
                let check_moe = active_n_cpu_moe;
                tokio::spawn(async move {
                    tokio::time::sleep(tokio::time::Duration::from_secs(10)).await;
                    let still_same_active = {
                        let st = check_state.model_status.lock().unwrap().clone();
                        let cur = check_state.current_config.lock().unwrap().clone();
                        st == ModelStatus::Active
                            && cur.as_ref().map(|c| c.model_path.as_str())
                                == Some(check_model_path.as_str())
                    };
                    if !still_same_active {
                        return;
                    }
                    let (_, coord_spill_mb, worker_free_mb) =
                        check_state.telemetry.latest_cluster_vram_snapshot();
                    if coord_spill_mb <= 150 {
                        if let Some(ts) = check_split {
                            check_state.split_profiles.upsert(
                                &check_model_name,
                                &check_topo,
                                crate::split_profiles::SplitProfile {
                                    tensor_split: ts.clone(),
                                    n_cpu_moe: check_moe,
                                    verified_spill_mb: coord_spill_mb,
                                    updated_ts_ms: telemetry::now_ms(),
                                },
                            );
                            println!(
                                "Post-load check clean for {} [{}]: spill={} MB -> saved split profile {} (n_cpu_moe={:?}).",
                                check_model_name, check_topo, coord_spill_mb, ts, check_moe
                            );
                        }
                    } else if coord_spill_mb > 200 {
                        let meta = crate::gguf_meta::read_gguf_meta(&check_model_path);
                        let (is_moe, block_count) = meta
                            .as_ref()
                            .map(|m| (m.is_moe(), m.block_count))
                            .unwrap_or((false, 0));
                        // Under MoE auto-fit (`--fit on --load-mode none`), host-pinned PLE/expert
                        // tables show up in Windows shared GPU memory and are expected, not WDDM spill.
                        if is_moe && check_split.is_none() {
                            return;
                        }
                        if let Some(rec) = crate::split_profiles::compute_spill_recommendation(
                            &check_model_name,
                            &check_topo,
                            check_split.as_deref(),
                            check_moe,
                            is_moe,
                            block_count,
                            coord_spill_mb,
                            worker_free_mb,
                        ) {
                            println!(
                                "Post-load spill check recommendation for {}: {}",
                                check_model_name, rec.reason
                            );
                            *check_state.split_recommendation.lock().unwrap() = Some(rec);
                        }
                    }
                });
            } else {
                *status = ModelStatus::Error(
                    "llama-server exited or failed to become healthy. Check console logs for details."
                        .to_string(),
                );
            }
        }
        Err(e) => {
            println!("Failed to start llama-server: {}", e);
            *state.model_status.lock().unwrap() = ModelStatus::Error(format!("Failed to start: {}", e));
        }
    }
}

pub async fn start_server(
    scheduler: Arc<Mutex<Scheduler>>,
    cluster: ClusterConfig,
    telemetry: Arc<TelemetryStore>,
) {
    let state = AppState {
        scheduler,
        server_process: Arc::new(Mutex::new(None)),
        current_config: Arc::new(Mutex::new(None)),
        model_status: Arc::new(Mutex::new(ModelStatus::Offline)),
        cluster: Arc::new(Mutex::new(cluster.clone())),
        telemetry,
        inference_queue: Arc::new(tokio::sync::Mutex::new(())),
        load_lock: Arc::new(tokio::sync::Mutex::new(())),
        split_profiles: Arc::new(crate::split_profiles::SplitProfileStore::new(
            std::path::PathBuf::from(".ilima/split_profiles.json"),
        )),
        split_recommendation: Arc::new(Mutex::new(None)),
        overflow_warning: Arc::new(Mutex::new(None)),
    };

    // Auto-load the model from the config file (loaded ONCE, kept in memory)
    if let Some(model_path) = cluster.model_path.clone() {
        println!("Auto-loading model from config: {}", model_path);
        let load_state = state.clone();
        tokio::spawn(async move {
            load_model_and_wait(load_state, model_path).await;
        });
    }

    // Background cluster supervisor & hot-recruit watcher:
    // 1. Monitors the active llama-server child process; if a worker disconnects and llama-server
    //    exits unexpectedly, automatically recovers by reloading on the remaining healthy nodes.
    // 2. If the Queen loaded an overflowing model locally (0 workers) because the Worker laptop
    //    wasn't turned on yet, and a Worker joins the LAN later, automatically reloads once to recruit it.
    let watcher_state = state.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(tokio::time::Duration::from_secs(12)).await;

            // Check 1: Did an Active llama-server crash or exit because an RPC worker dropped?
            let crashed_model = {
                let status = watcher_state.model_status.lock().unwrap().clone();
                let current = watcher_state.current_config.lock().unwrap().clone();
                let mut proc_guard = watcher_state.server_process.lock().unwrap();
                match (status, current, proc_guard.as_mut()) {
                    (ModelStatus::Active, Some(c), Some(child)) => {
                        if let Ok(Some(exit_status)) = child.try_wait() {
                            eprintln!(
                                "Supervisor: Active llama-server exited unexpectedly ({}). Auto-recovering {}...",
                                exit_status, c.model_path
                            );
                            Some(c.model_path)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };

            if let Some(recover_path) = crashed_model {
                load_model_and_wait(watcher_state.clone(), recover_path).await;
                continue;
            }

            // Check 2: Hot-recruit only if active with 0 workers, inference_queue is idle,
            //          AND the model actually overflows local VRAM
            if watcher_state.inference_queue.try_lock().is_err() {
                // An inference request or SSE stream is currently in flight -> never interrupt it!
                continue;
            }

            let (is_active_with_zero_workers, active_model_path, cfg) = {
                let status = watcher_state.model_status.lock().unwrap().clone();
                let current = watcher_state.current_config.lock().unwrap().clone();
                let cfg = watcher_state.cluster.lock().unwrap().clone();
                match (status, current) {
                    (ModelStatus::Active, Some(c)) if c.workers.is_empty() => {
                        (true, c.model_path, cfg)
                    }
                    _ => (false, String::new(), cfg),
                }
            };

            if is_active_with_zero_workers {
                let model_mb = LlamaCppBackend::estimate_total_model_mb(&cfg, &active_model_path);
                let kv_and_compute_mb = LlamaCppBackend::estimate_kv_and_compute_mb(&cfg);
                // Use total_vram_mb (not free_vram_mb while loaded!) to check if model already fits locally
                let (total_vram_mb, _, _) = LlamaCppBackend::probe_local_vram_mb(&cfg);
                if total_vram_mb > 0
                    && model_mb > 0
                    && model_mb + kv_and_compute_mb <= (total_vram_mb * 92) / 100
                {
                    // Model fits 100% in local VRAM -> do not sweep or hot-recruit
                    continue;
                }

                let peers_snapshot: Vec<crate::scheduler::PeerInfo> = {
                    let sched = watcher_state.scheduler.lock().unwrap();
                    sched.peers.values().cloned().collect()
                };
                let local_ips = crate::runtime_manager::detect_local_ipv4s();
                let ranked =
                    LlamaCppBackend::discover_and_rank_workers(&cfg, &peers_snapshot, &local_ips)
                        .await;
                if !ranked.is_empty() {
                    let plan = LlamaCppBackend::plan_cluster_placement_with_vram(
                        &cfg,
                        model_mb,
                        total_vram_mb,
                        &ranked,
                    );
                    if !plan.selected_workers.is_empty() {
                        println!(
                            "Hot-Recruit: New GPU worker(s) {:?} detected on LAN for overflowing model! Upgrading cluster to --tensor-split {:?}...",
                            plan.selected_workers, plan.tensor_split
                        );
                        load_model_and_wait(watcher_state.clone(), active_model_path).await;
                    }
                }
            }
        }
    });

    // Background Prometheus /metrics poller: captures live in-flight speeds and completed turns
    // even when requests are sent directly to llama-server's native Chat UI (:8081).
    let metrics_state = state.clone();
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .unwrap_or_default();
        let mut prev_prompt_n: u64 = 0;
        let mut prev_prompt_s: f64 = 0.0;
        let mut prev_pred_n: u64 = 0;
        let mut prev_pred_s: f64 = 0.0;
        let mut prev_processing: u64 = 0;
        let mut turn_started_at: Option<std::time::Instant> = None;

        loop {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            let status = metrics_state.model_status.lock().unwrap().clone();
            if status != ModelStatus::Active {
                metrics_state.telemetry.set_live_metrics(telemetry::LiveMetrics::default());
                prev_processing = 0;
                turn_started_at = None;
                continue;
            }
            let port = metrics_state.cluster.lock().unwrap().server_port;
            let url = format!("http://127.0.0.1:{}/metrics", port);
            let Ok(resp) = client.get(&url).send().await else {
                continue;
            };
            if !resp.status().is_success() {
                continue;
            }
            let Ok(text) = resp.text().await else {
                continue;
            };
            let m = telemetry::parse_prometheus_metrics(&text);

            // Reset baseline if llama-server restarted or switched models
            if m.prompt_tokens_total < prev_prompt_n || m.predicted_tokens_total < prev_pred_n {
                prev_prompt_n = 0;
                prev_prompt_s = 0.0;
                prev_pred_n = 0;
                prev_pred_s = 0.0;
                prev_processing = 0;
                turn_started_at = None;
            }

            if m.requests_processing > 0 && prev_processing == 0 {
                turn_started_at = Some(std::time::Instant::now());
            }

            let d_prompt_n = m.prompt_tokens_total.saturating_sub(prev_prompt_n);
            let d_prompt_s = (m.prompt_seconds_total - prev_prompt_s).max(0.0);
            let d_pred_n = m.predicted_tokens_total.saturating_sub(prev_pred_n);
            let d_pred_s = (m.predicted_seconds_total - prev_pred_s).max(0.0);

            let live_prompt_tok_s = if d_prompt_n > 0 && d_prompt_s > 0.0 {
                Some(d_prompt_n as f64 / d_prompt_s)
            } else {
                m.prompt_tok_s
            };
            let live_decode_tok_s = if d_pred_n > 0 && d_pred_s > 0.0 {
                Some(d_pred_n as f64 / d_pred_s)
            } else {
                m.decode_tok_s
            };

            metrics_state.telemetry.set_live_metrics(telemetry::LiveMetrics {
                is_processing: m.requests_processing > 0,
                live_decode_tok_s,
                live_prompt_tok_s,
                prompt_tokens_total: m.prompt_tokens_total,
                predicted_tokens_total: m.predicted_tokens_total,
            });

            let turn_finished = (prev_processing > 0 && m.requests_processing == 0)
                || (m.requests_processing == 0 && (d_prompt_n > 0 || d_pred_n > 0));

            if turn_finished {
                if (d_prompt_n > 0 || d_pred_n > 0)
                    && !metrics_state
                        .telemetry
                        .has_recent_request_within(std::time::Duration::from_secs(4))
                {
                    let (model_name, drafter, tensor_split) = {
                        let current = metrics_state.current_config.lock().unwrap();
                        match current.as_ref() {
                            Some(c) => (
                                std::path::Path::new(&c.model_path)
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string(),
                                c.spec_type.clone(),
                                c.tensor_split.clone(),
                            ),
                            None => ("unknown".to_string(), None, None),
                        }
                    };
                    let elapsed = turn_started_at
                        .take()
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or_else(|| d_prompt_s + d_pred_s);
                    let (net_tx_mbps, net_rx_mbps, rpc_rtt_ms) =
                        metrics_state.telemetry.latest_network_snapshot();
                    metrics_state.telemetry.record_token_metric(TokenMetricRecord {
                        ts_ms: telemetry::now_ms(),
                        model: model_name,
                        drafter,
                        tensor_split,
                        prompt_tokens: d_prompt_n,
                        completion_tokens: d_pred_n,
                        prompt_tok_s: live_prompt_tok_s,
                        decode_tok_s: live_decode_tok_s,
                        draft_acceptance_pct: None,
                        elapsed_secs: elapsed,
                        streamed: true,
                        net_tx_mbps,
                        net_rx_mbps,
                        rpc_rtt_ms,
                    });
                }
                prev_prompt_n = m.prompt_tokens_total;
                prev_prompt_s = m.prompt_seconds_total;
                prev_pred_n = m.predicted_tokens_total;
                prev_pred_s = m.predicted_seconds_total;
                turn_started_at = None;
            }

            prev_processing = m.requests_processing;
        }
    });

    // Create models directory if it doesn't exist
    let _ = std::fs::create_dir_all("models");

    let dashboard_dir = ["ilima-dashboard/out", "ilima-dashboard/dist", "dashboard"]
        .into_iter()
        .find(|d| std::path::Path::new(d).exists())
        .unwrap_or("models");

    let app = Router::new()
        .route("/api/status", get(get_status))
        .route("/api/models", get(list_models))
        .route("/api/models/load", post(load_model_handler))
        .route("/api/peers", get(list_peers))
        .route("/api/inference", post(run_inference))
        .route("/v1/models", get(openai_list_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/api/cluster", get(get_cluster))
        .route("/api/cluster/reload", post(reload_cluster_handler))
        .route("/api/cluster/optimize", post(optimize_cluster_split))
        .route("/api/telemetry", get(get_telemetry))
        .route("/api/telemetry/clear", post(clear_telemetry))
        .route("/api/slots", get(proxy_slots))
        .route("/download/{filename}", get(download_agent_binary))
        .route("/join", get(join_worker_script))
        .nest_service("/runtime", tower_http::services::ServeDir::new(cluster.llama_bin_dir.clone()))
        .nest_service("/models", tower_http::services::ServeDir::new("models"))
        .fallback_service(tower_http::services::ServeDir::new(dashboard_dir))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = match tokio::net::TcpListener::bind("0.0.0.0:3000").await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind dashboard API on 0.0.0.0:3000: {}", e);
            return;
        }
    };
    println!("Dashboard API listening on http://0.0.0.0:3000");
    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("Dashboard API server error: {}", e);
    }
}

async fn get_cluster(State(state): State<AppState>) -> Json<Value> {
    let cfg = state.cluster.lock().unwrap().clone();
    let loaded = state.current_config.lock().unwrap().clone();
    Json(json!({
        "config": serde_json::to_value(&cfg).unwrap_or(json!({})),
        "loaded_model": loaded.as_ref().map(|c| c.model_path.clone()),
        "active_workers": loaded.as_ref().map(|c| c.workers.clone()).unwrap_or_default(),
        "active_tensor_split": loaded.and_then(|c| c.tensor_split),
    }))
}

async fn reload_cluster_handler(State(state): State<AppState>) -> Json<Value> {
    if matches!(*state.model_status.lock().unwrap(), ModelStatus::Loading)
        || state.load_lock.try_lock().is_err()
    {
        println!("Cluster reload requested, but a model load is already in progress. Skipping duplicate reload.");
        return Json(json!({ "status": "already_loading" }));
    }
    let model_to_reload = {
        let current = state.current_config.lock().unwrap().clone();
        let cfg = state.cluster.lock().unwrap().clone();
        current
            .map(|c| c.model_path)
            .or(cfg.model_path)
    };
    if let Some(model_path) = model_to_reload {
        println!("Cluster reload requested (worker joined/updated): reloading {}...", model_path);
        *state.model_status.lock().unwrap() = ModelStatus::Loading;
        let load_state = state.clone();
        tokio::spawn(async move {
            load_model_and_wait(load_state, model_path).await;
        });
        Json(json!({ "status": "reloading" }))
    } else {
        Json(json!({ "status": "no_model_selected" }))
    }
}

async fn get_telemetry(State(state): State<AppState>) -> Json<Value> {
    Json(state.telemetry.snapshot())
}

async fn clear_telemetry(State(state): State<AppState>) -> Json<Value> {
    state.telemetry.clear_requests();
    Json(json!({ "status": "cleared" }))
}

async fn proxy_slots(State(state): State<AppState>) -> Json<Value> {
    let port = state.cluster.lock().unwrap().server_port;
    let url = format!("http://127.0.0.1:{}/slots", port);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap_or_default();
    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let val: Value = resp.json().await.unwrap_or_else(|_| json!([]));
            Json(val)
        }
        _ => Json(json!([])),
    }
}

async fn get_status(State(state): State<AppState>) -> Json<Value> {
    let peers = state.scheduler.lock().unwrap().peers.len();
    let current_config = state.current_config.lock().unwrap().clone();
    let server_port = state.cluster.lock().unwrap().server_port;
    let active_model = current_config.as_ref().map(|c| c.model_path.clone());
    let active_workers = current_config.as_ref().map(|c| c.workers.clone()).unwrap_or_default();
    let active_spec_type = current_config.as_ref().and_then(|c| c.spec_type.clone());
    let active_n_cpu_moe = current_config.as_ref().and_then(|c| c.n_cpu_moe);
    let active_tensor_split = current_config.and_then(|c| c.tensor_split);
    let model_status = state.model_status.lock().unwrap().clone();
    let overflow_warning = state.overflow_warning.lock().unwrap().clone();
    let split_recommendation = state.split_recommendation.lock().unwrap().clone();
    
    // Normalize path to just filename for UI
    let active_model_name = active_model.map(|path| {
        std::path::Path::new(&path)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string()
    });

    Json(json!({
        "node_id": "local-node",
        "role": "Coordinator",
        "peers": peers,
        "status": "active",
        "server_port": server_port,
        "active_model": active_model_name,
        "active_workers": active_workers,
        "active_tensor_split": active_tensor_split,
        "active_spec_type": active_spec_type,
        "active_n_cpu_moe": active_n_cpu_moe,
        "overflow_warning": overflow_warning,
        "split_recommendation": split_recommendation,
        "model_status": model_status
    }))
}

async fn optimize_cluster_split(
    State(state): State<AppState>,
) -> (axum::http::StatusCode, Json<Value>) {
    let rec = state.split_recommendation.lock().unwrap().clone();
    let current = state.current_config.lock().unwrap().clone();
    let (Some(rec), Some(current)) = (rec, current) else {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(json!({ "error": "No pending split optimization recommendation." })),
        );
    };

    if matches!(*state.model_status.lock().unwrap(), ModelStatus::Loading)
        || state.load_lock.try_lock().is_err()
    {
        return (
            axum::http::StatusCode::CONFLICT,
            Json(json!({ "error": "A model load is already in progress." })),
        );
    }

    if let Some(ts) = rec.recommended_tensor_split.clone() {
        state.split_profiles.upsert(
            &rec.model,
            &rec.topology_key,
            crate::split_profiles::SplitProfile {
                tensor_split: ts,
                n_cpu_moe: rec.recommended_n_cpu_moe,
                verified_spill_mb: 0,
                updated_ts_ms: telemetry::now_ms(),
            },
        );
    }
    *state.split_recommendation.lock().unwrap() = None;

    let model_path = current.model_path.clone();
    let load_state = state.clone();
    tokio::spawn(async move {
        load_model_and_wait(load_state, model_path).await;
    });

    (
        axum::http::StatusCode::OK,
        Json(json!({
            "status": "optimizing",
            "tensor_split": rec.recommended_tensor_split,
            "n_cpu_moe": rec.recommended_n_cpu_moe
        })),
    )
}

async fn list_peers(State(state): State<AppState>) -> Json<Value> {
    let scheduler = state.scheduler.lock().unwrap();
    let current_cfg = state.current_config.lock().unwrap().clone();
    let mut peers: Vec<Value> = scheduler.peers.values().map(|p| {
        json!({
            "id": p.id.to_string(),
            "address": p.address.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", "),
            "lan_ips": p.capabilities.lan_ips,
            "rpc_port": p.capabilities.rpc_port,
            "gpu_name": p.capabilities.gpu_name,
            "available_vram_mb": p.capabilities.available_vram_mb,
            "total_vram_mb": p.capabilities.total_vram_mb,
            "role": "Worker",
            "latency": 1,
            "status": p.status
        })
    }).collect();

    // Also include any active standalone RPC workers discovered via the /24 port 50052 sweep
    if let Some(cfg) = current_cfg {
        for worker_endpoint in cfg.workers {
            let ip_only = worker_endpoint.split(':').next().unwrap_or("");
            let port_num: u16 = worker_endpoint
                .rsplit_once(':')
                .and_then(|(_, p)| p.parse::<u16>().ok())
                .unwrap_or(50052);
            let detail = cfg
                .worker_details
                .iter()
                .find(|d| d.endpoint == worker_endpoint);
            let already_listed = scheduler.peers.values().any(|p| {
                p.capabilities.lan_ips.iter().any(|ip| ip == ip_only)
                    || p.address.iter().any(|a| a.to_string().contains(ip_only))
            });
            if !already_listed {
                peers.push(json!({
                    "id": format!("rpc-{}", worker_endpoint),
                    "address": worker_endpoint,
                    "lan_ips": [ip_only],
                    "rpc_port": port_num,
                    "gpu_name": detail.and_then(|d| d.gpu_name.clone()).unwrap_or_else(|| "Active RPC Worker".to_string()),
                    "available_vram_mb": detail.map(|d| d.available_vram_mb).unwrap_or(0),
                    "total_vram_mb": detail.map(|d| d.total_vram_mb).unwrap_or(0),
                    "role": "Worker",
                    "latency": detail.map(|d| d.rtt_ms).unwrap_or(1.0),
                    "status": "active"
                }));
            }
        }
    }

    Json(json!({ 
        "peers": peers,
        "metrics": {
            "cpu_usage": 0.0,
            "total_mem": 0,
            "used_mem": 0,
            "gpu_usage": 0
        }
    }))
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let cfg = state.cluster.lock().unwrap().clone();
    let models: Vec<String> = cfg
        .discover_models()
        .into_iter()
        .map(|(fname, _)| fname)
        .collect();
    Json(json!({ "models": models }))
}

#[derive(serde::Deserialize)]
struct LoadModelRequest {
    model_path: String,
}

/// True if both paths point to the same model file (compares full path or file name).
fn same_model(a: &str, b: &str) -> bool {
    let name_a = std::path::Path::new(a).file_name().map(|f| f.to_string_lossy().to_string());
    let name_b = std::path::Path::new(b).file_name().map(|f| f.to_string_lossy().to_string());
    a == b || (name_a.is_some() && name_a == name_b)
}

async fn load_model_handler(
    State(state): State<AppState>,
    Json(payload): Json<LoadModelRequest>,
) -> Json<Value> {
    let cfg = state.cluster.lock().unwrap().clone();
    let model_path = cfg.resolve_model_path(&payload.model_path);
    println!("Request to load model: {}", model_path);

    // Do NOT reload if this model is already loaded or loading.
    let already_loaded = {
        let current = state.current_config.lock().unwrap();
        let status = state.model_status.lock().unwrap();
        match (&*current, &*status) {
            (Some(c), ModelStatus::Active) => same_model(&c.model_path, &model_path),
            (Some(c), ModelStatus::Loading) => same_model(&c.model_path, &model_path),
            _ => false,
        }
    };
    if already_loaded {
        println!("Model already loaded/loading. Skipping reload.");
        return Json(json!({ "status": "already_loaded", "message": "Model is already loaded (or loading). Not reloading." }));
    }

    *state.model_status.lock().unwrap() = ModelStatus::Loading;
    let load_state = state.clone();
    tokio::spawn(async move {
        load_model_and_wait(load_state, model_path).await;
    });

    Json(json!({ "status": "loading", "message": "Model load initiated" }))
}

#[allow(dead_code)]
#[derive(serde::Deserialize)]
struct InferenceRequest {
    model_path: Option<String>,
    tokenizer_path: Option<String>,
    prompt: String,
}

async fn run_inference(
    State(state): State<AppState>,
    Json(payload): Json<InferenceRequest>,
) -> Json<Value> {
    println!("Received inference request: {}", payload.prompt);

    let status_now = state.model_status.lock().unwrap().clone();
    match status_now {
        ModelStatus::Active => {}
        ModelStatus::Loading => {
            return Json(json!({ "error": "Model is still loading. Please wait." }));
        }
        ModelStatus::Offline => {
            return Json(json!({ "error": "No model loaded. Please select a model." }));
        }
        ModelStatus::Error(e) => {
            // The model may have finished loading after the timeout. Check once.
            let port = state.cluster.lock().unwrap().server_port;
            if LlamaCppBackend::wait_until_healthy(port, 1).await {
                println!("llama-server is healthy now. Recovering to Active.");
                *state.model_status.lock().unwrap() = ModelStatus::Active;
            } else {
                return Json(json!({ "error": format!("Model is not ready: {}", e) }));
            }
        }
    }

    let (port, max_tokens) = {
        let c = state.cluster.lock().unwrap();
        (c.server_port, c.max_tokens)
    };

    // Simple queue: wait for our turn instead of rejecting the request.
    let _turn = state.inference_queue.lock().await;

    let started = std::time::Instant::now();
    match LlamaCppBackend::generate_completion(&payload.prompt, port, max_tokens).await {
        Ok((text, tps)) => {
            let seconds = started.elapsed().as_secs_f64();
            let (model_name, drafter, tensor_split) = {
                let current = state.current_config.lock().unwrap();
                match current.as_ref() {
                    Some(c) => (
                        std::path::Path::new(&c.model_path)
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string(),
                        c.spec_type.clone(),
                        c.tensor_split.clone(),
                    ),
                    None => ("unknown".to_string(), None, None),
                }
            };
            if tps.is_some() {
                let (net_tx_mbps, net_rx_mbps, rpc_rtt_ms) =
                    state.telemetry.latest_network_snapshot();
                state.telemetry.record_token_metric(TokenMetricRecord {
                    ts_ms: telemetry::now_ms(),
                    model: model_name,
                    drafter,
                    tensor_split,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    prompt_tok_s: None,
                    decode_tok_s: tps,
                    draft_acceptance_pct: None,
                    elapsed_secs: seconds,
                    streamed: false,
                    net_tx_mbps,
                    net_rx_mbps,
                    rpc_rtt_ms,
                });
            }
            println!("Generated {} chars in {:.1}s ({:?} tok/s)", text.len(), seconds, tps);
            Json(json!({
                "content": text,
                "result": text,
                "tokens_per_second": tps,
                "seconds": seconds
            }))
        }
        Err(e) => {
            println!("Inference error: {}", e);
            Json(json!({ "error": e }))
        }
    }
}

async fn openai_list_models(State(state): State<AppState>) -> Json<Value> {
    let cfg = state.cluster.lock().unwrap().clone();
    let discovered = cfg.discover_models();
    let mut data: Vec<Value> = discovered
        .into_iter()
        .map(|(fname, _full)| {
            json!({
                "id": fname,
                "object": "model",
                "owned_by": "ilima-mesh"
            })
        })
        .collect();

    if data.is_empty() {
        let loaded = state
            .current_config
            .lock()
            .unwrap()
            .as_ref()
            .map(|c| c.model_path.clone())
            .unwrap_or_else(|| "ilima-default".to_string());
        data.push(json!({
            "id": loaded,
            "object": "model",
            "owned_by": "ilima-mesh"
        }));
    }

    Json(json!({
        "object": "list",
        "data": data
    }))
}

async fn openai_chat_completions(
    State(state): State<AppState>,
    Json(payload): Json<Value>,
) -> axum::response::Response {
    use axum::response::IntoResponse;

    let is_stream = payload.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    // Hold an owned mutex guard so streaming responses keep the queue locked until the stream finishes!
    let turn = state.inference_queue.clone().lock_owned().await;

    // Optional automatic model switching if the request specifies a different model that exists on disk
    if let Some(req_model) = payload.get("model").and_then(|v| v.as_str()) {
        if !req_model.is_empty() && req_model != "ilima-default" {
            let resolved = {
                let cfg = state.cluster.lock().unwrap();
                cfg.resolve_model_path(req_model)
            };
            if std::path::Path::new(&resolved).exists() {
                let (needs_switch, is_loading_same) = {
                    let current = state.current_config.lock().unwrap();
                    let status = state.model_status.lock().unwrap();
                    match (&*current, &*status) {
                        (Some(c), ModelStatus::Active) => (!same_model(&c.model_path, &resolved), false),
                        (Some(c), ModelStatus::Loading) if same_model(&c.model_path, &resolved) => (false, true),
                        _ => (true, false),
                    }
                };
                if is_loading_same {
                    // Wait for the in-progress load of this exact model to finish instead of restarting it
                    let _wait_load = state.load_lock.lock().await;
                } else if needs_switch {
                    println!("OpenAI API requested model '{}'; switching to {}...", req_model, resolved);
                    load_model_and_wait(state.clone(), resolved).await;
                }
            }
        }
    }

    // If a startup or hot-recruit model load is still in progress (e.g. when model="ilima-default"), wait for it
    if *state.model_status.lock().unwrap() == ModelStatus::Loading {
        let _wait_load = state.load_lock.lock().await;
    }

    let started = std::time::Instant::now();
    let port = state.cluster.lock().unwrap().server_port;
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", port);
    let client = reqwest::Client::new();
    let upstream = match client.post(&url).json(&payload).send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                axum::http::StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": format!("llama-server unreachable: {}", e) } })),
            )
                .into_response();
        }
    };

    let (model_name, drafter, tensor_split) = {
        let current = state.current_config.lock().unwrap();
        match current.as_ref() {
            Some(c) => (
                std::path::Path::new(&c.model_path)
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string(),
                c.spec_type.clone(),
                c.tensor_split.clone(),
            ),
            None => (
                payload
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string(),
                None,
                None,
            ),
        }
    };

    if is_stream {
        use futures::StreamExt;
        let mut tap = telemetry::SseMetricsTap::new(
            state.telemetry.clone(),
            model_name,
            drafter,
            tensor_split,
            started,
        );
        // Move `turn` and `tap` into the stream closure so `inference_queue` stays locked until SSE completes
        // and final timings/usage are recorded on stream drop.
        let stream = upstream.bytes_stream().map(move |chunk| {
            let _keep_alive = &turn;
            if let Ok(ref bytes) = chunk {
                tap.feed(bytes);
            }
            chunk
        });
        axum::response::Response::builder()
            .status(axum::http::StatusCode::OK)
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .body(axum::body::Body::from_stream(stream))
            .unwrap()
    } else {
        let status = axum::http::StatusCode::from_u16(upstream.status().as_u16())
            .unwrap_or(axum::http::StatusCode::OK);
        let body: Value = upstream.json().await.unwrap_or_else(|_| json!({}));
        let parsed = telemetry::parse_timings_from_json(&body);
        if parsed.has_data() {
            let elapsed_secs = started.elapsed().as_secs_f64();
            let (net_tx_mbps, net_rx_mbps, rpc_rtt_ms) =
                state.telemetry.latest_network_snapshot();
            state.telemetry.record_token_metric(TokenMetricRecord {
                ts_ms: telemetry::now_ms(),
                model: model_name,
                drafter,
                tensor_split,
                prompt_tokens: parsed.prompt_tokens,
                completion_tokens: parsed.completion_tokens,
                prompt_tok_s: parsed.prompt_tok_s,
                decode_tok_s: parsed.decode_tok_s,
                draft_acceptance_pct: parsed.draft_acceptance_pct,
                elapsed_secs,
                streamed: false,
                net_tx_mbps,
                net_rx_mbps,
                rpc_rtt_ms,
            });
        }
        drop(turn);
        (status, Json(body)).into_response()
    }
}

/// Streams the running `ilima.exe` binary and its companion MinGW runtime DLLs over the LAN.
async fn download_agent_binary(
    axum::extract::Path(filename): axum::extract::Path<String>,
) -> axum::response::Response {
    use axum::response::IntoResponse;

    let allowed = [
        "ilima.exe",
        "libstdc++-6.dll",
        "libgcc_s_seh-1.dll",
        "libwinpthread-1.dll",
    ];
    if !allowed.contains(&filename.as_str()) {
        return (
            axum::http::StatusCode::NOT_FOUND,
            format!("File not allowed: {}", filename),
        )
            .into_response();
    }

    let exe_path = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            return (
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to locate running executable: {}", e),
            )
                .into_response();
        }
    };

    let file_path = if filename == "ilima.exe" {
        exe_path
    } else {
        exe_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .join(&filename)
    };

    match tokio::fs::read(&file_path).await {
        Ok(bytes) => axum::response::Response::builder()
            .status(axum::http::StatusCode::OK)
            .header("content-type", "application/octet-stream")
            .header(
                "content-disposition",
                format!("attachment; filename=\"{}\"", filename),
            )
            .body(axum::body::Body::from(bytes))
            .unwrap(),
        Err(e) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to read {}: {}", filename, e),
        )
            .into_response(),
    }
}

/// Returns a PowerShell one-liner bootstrap script (`irm http://<coordinator-ip>:3000/join | iex`)
/// that downloads `ilima.exe` and its runtime DLLs, detects any existing `rpc-server.exe`
/// on the worker PC, and starts the worker node.
async fn join_worker_script(headers: axum::http::HeaderMap) -> axum::response::Response {
    // Prefer the exact IP/host the worker used in `irm http://<coordinator-ip>:3000/join`
    let host_ip = headers
        .get(axum::http::header::HOST)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.split(':').next())
        .filter(|ip| !ip.is_empty() && *ip != "localhost" && *ip != "127.0.0.1")
        .map(|s| s.to_string());

    let coordinator_ip = host_ip.unwrap_or_else(|| {
        let local_ips = crate::runtime_manager::detect_local_ipv4s();
        local_ips
            .into_iter()
            .find(|ip| crate::backend::llama_cpp::LlamaCppBackend::is_physical_lan_ipv4(ip))
            .unwrap_or_else(|| "127.0.0.1".to_string())
    });

    let script_template = r#"$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetErrorMode(uint uMode);' -Name WinErr -Namespace Ilima -ErrorAction SilentlyContinue
try { [Ilima.WinErr]::SetErrorMode(0x8003) | Out-Null } catch {}

$WorkDir = Join-Path $HOME "ilima-worker"
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
Set-Location $WorkDir
Get-Process ilima, rpc-server, ggml-rpc-server, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 400

Write-Host "[Ilima] Downloading ilima.exe and runtime DLLs from Coordinator (__COORDINATOR_IP__:3000)..." -ForegroundColor Cyan
Invoke-WebRequest -UseBasicParsing -Uri "http://__COORDINATOR_IP__:3000/download/ilima.exe" -OutFile "ilima.exe"
Unblock-File -Path "ilima.exe" -ErrorAction SilentlyContinue
foreach ($f in @("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll")) {
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "http://__COORDINATOR_IP__:3000/download/$f" -OutFile $f -ErrorAction Stop
        Unblock-File -Path $f -ErrorAction SilentlyContinue
    } catch {}
}
New-NetFirewallRule -DisplayName "Ilima Worker" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 50052,4001-4100 -Profile Private,Domain -ErrorAction SilentlyContinue | Out-Null
New-NetFirewallRule -DisplayName "Ilima mDNS" -Direction Inbound -Action Allow -Protocol UDP -LocalPort 5353 -Profile Private,Domain -ErrorAction SilentlyContinue | Out-Null

function Invoke-NativeQuiet([string]$ExePath, [string]$Arguments, [int]$TimeoutMs = 10000) {
    if (-not (Test-Path $ExePath)) { return $null }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ExePath
    $psi.Arguments = $Arguments
    $psi.WorkingDirectory = Split-Path $ExePath
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    try {
        if (-not $p.Start()) { return $null }
        $outTask = $p.StandardOutput.ReadToEndAsync()
        $errTask = $p.StandardError.ReadToEndAsync()
        if (-not $p.WaitForExit($TimeoutMs)) {
            try { $p.Kill() } catch {}
            return "__TIMEOUT__"
        }
        $p.WaitForExit()
        return ($outTask.Result + "`n" + $errTask.Result).Trim()
    } catch {
        try { $p.Kill() } catch {}
        return $null
    }
}

function Invoke-ProbeDevices([string]$ExePath, [int]$TimeoutMs = 10000) {
    return Invoke-NativeQuiet $ExePath "--list-devices" $TimeoutMs
}

Write-Host "[Ilima] Scanning local Downloads/Desktop for matching CUDA __TAG_PREFIX__* runtime..." -ForegroundColor Cyan
$SearchRoots = @("$HOME\Downloads", "$HOME\Desktop")
if (Test-Path "$HOME\Downloads") {
    $SubDirs = Get-ChildItem -Path "$HOME\Downloads" -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "llama-*" } | Select-Object -ExpandProperty FullName
    if ($SubDirs) { $SearchRoots += $SubDirs }
}

$SelectedBinDir = $null
$DevOut = ""

# 1. Check already-extracted matching CUDA folders (newest build first)
$CudaDirs = @()
foreach ($root in $SearchRoots) {
    if (Test-Path $root) {
        $CudaDirs += Get-ChildItem -Path $root -Directory -Filter "llama-__TAG_PREFIX__*cuda*" -ErrorAction SilentlyContinue
    }
}
$CudaDirs = $CudaDirs | Sort-Object Name -Descending

if (-not $CudaDirs -or $CudaDirs.Count -eq 0) {
    $CudaZip = $null
    foreach ($root in $SearchRoots) {
        if (Test-Path $root) {
            $z = Get-ChildItem -Path $root -File -Filter "llama-__TAG_PREFIX__*cuda*.zip" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
            if ($z) { $CudaZip = $z; break }
        }
    }
    if ($CudaZip) {
        $ExtractDir = Join-Path $WorkDir ($CudaZip.BaseName)
        New-Item -ItemType Directory -Force -Path $ExtractDir | Out-Null
        Write-Host "[Ilima] Extracting $($CudaZip.Name) -> $ExtractDir ..." -ForegroundColor Cyan
        & tar -xf $CudaZip.FullName -C $ExtractDir
        $CudaDirs = @(Get-Item $ExtractDir)
    }
}

foreach ($cd in $CudaDirs) {
    $cand = $cd.FullName
    if (-not (Test-Path "$cand\ggml-rpc-server.exe")) { continue }

    # Auto-unpack companion cudart-llama-bin-win-cuda-*.zip if cublas64_*.dll is missing
    $hasCublas = @(Get-ChildItem -Path $cand -File -Filter "cublas64_*.dll" -ErrorAction SilentlyContinue).Count -gt 0
    if (-not $hasCublas) {
        $parentDir = Split-Path $cand
        $cudartZip = Get-ChildItem -Path $parentDir, "$HOME\Downloads" -File -Filter "cudart-llama-bin-win-cuda-*.zip" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($cudartZip) {
            Write-Host "[Ilima] Unpacking companion CUDA runtime ($($cudartZip.Name)) into $cand ..." -ForegroundColor Cyan
            & tar -xf $cudartZip.FullName -C $cand
        }
    }

    Write-Host "[Ilima] Testing CUDA runtime at $cand ..." -ForegroundColor Cyan
    $probe = Invoke-ProbeDevices "$cand\llama-server.exe" 10000
    if ($probe -eq "__TIMEOUT__") {
        Write-Host "[Ilima] CUDA probe timed out at $cand; skipping." -ForegroundColor Yellow
        continue
    }
    if ($probe -and ($probe -match "CUDA\d*:")) {
        Write-Host "[Ilima] Detected working native CUDA runtime at $cand" -ForegroundColor Green
        $SelectedBinDir = $cand
        $DevOut = $probe
        break
    } else {
        Write-Host "[Ilima] CUDA runtime at $cand did not report a CUDA GPU (missing cudart DLLs or driver); trying fallback..." -ForegroundColor Yellow
    }
}

# 2. Fallback: sync matching Vulkan runtime from Coordinator
if (-not $SelectedBinDir) {
    $RuntimeDir = Join-Path $WorkDir "runtime"
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    Write-Host "[Ilima] Syncing matching Vulkan GPU runtime (__PINNED_TAG__) from Coordinator (__COORDINATOR_IP__:3000/runtime)..." -ForegroundColor Cyan
    $RuntimeFiles = @(
        "ggml-rpc-server.exe", "ggml-rpc.dll", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll",
        "ggml-cpu-x64.dll", "ggml-cpu-zen4.dll", "ggml-cpu-haswell.dll", "ggml-cpu-alderlake.dll",
        "ggml-cpu-icelake.dll", "ggml-cpu-skylakex.dll", "libomp.dll",
        "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll", "mtmd.dll"
    )
    foreach ($rf in $RuntimeFiles) {
        $dest = Join-Path $RuntimeDir $rf
        Invoke-WebRequest -UseBasicParsing -Uri "http://__COORDINATOR_IP__:3000/runtime/$rf" -OutFile $dest -ErrorAction SilentlyContinue
        Unblock-File -Path $dest -ErrorAction SilentlyContinue
    }
    $SelectedBinDir = $RuntimeDir
    $DevOut = Invoke-ProbeDevices "$SelectedBinDir\llama-server.exe" 10000
}

Write-Host "[Ilima] Verified GPU runtime ready:" -ForegroundColor Green
Write-Host $DevOut -ForegroundColor Gray
$VerOut = Invoke-NativeQuiet "$SelectedBinDir\llama-server.exe" "--version" 5000
if ($VerOut) { Write-Host $VerOut -ForegroundColor DarkGray }

$Json = @{ llama_bin_dir = $SelectedBinDir; use_wsl = $false; rpc_port = 50052 } | ConvertTo-Json
[System.IO.File]::WriteAllText((Join-Path $WorkDir "ilima.json"), $Json)
Write-Host "[Ilima] Starting Ilima Worker Node on port 50052..." -ForegroundColor Green
Start-Job -ScriptBlock {
    param($CoordIp)
    $ProgressPreference = 'SilentlyContinue'
    Start-Sleep -Seconds 4
    try { Invoke-RestMethod -Method Post -Uri "http://${CoordIp}:3000/api/cluster/reload" | Out-Null } catch {}
} -ArgumentList "__COORDINATOR_IP__" | Out-Null
$ErrorActionPreference = 'Continue'
& .\ilima.exe worker
if ($LASTEXITCODE -ne 0) {
    Write-Host "[Ilima] Worker exited with code: $LASTEXITCODE" -ForegroundColor Red
}
"#;
    let tag_prefix = &crate::runtime_manager::PINNED_LLAMA_TAG[..crate::runtime_manager::PINNED_LLAMA_TAG.len().min(5)];
    let script = script_template
        .replace("__COORDINATOR_IP__", &coordinator_ip)
        .replace("__PINNED_TAG__", crate::runtime_manager::PINNED_LLAMA_TAG)
        .replace("__TAG_PREFIX__", tag_prefix);

    axum::response::Response::builder()
        .status(axum::http::StatusCode::OK)
        .header("content-type", "text/plain; charset=utf-8")
        .body(axum::body::Body::from(script))
        .unwrap()
}
