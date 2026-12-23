mod p2p;
mod scheduler;
mod http_api;
mod cluster_config;
mod runtime_manager;
mod message;
mod backend;
mod telemetry;
mod gguf_meta;
mod split_profiles;

use clap::{Parser, Subcommand};
use libp2p::{
    core::upgrade,
    gossipsub, mdns, noise,
    swarm::SwarmEvent,
    tcp, yamux, PeerId, Transport,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Duration;
use tracing::info;
use p2p::IlimaBehavior;
use scheduler::Scheduler;
use futures::future::Either;
use futures::StreamExt;
use std::sync::{Arc, Mutex};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start the coordinator node. Reads cluster settings from a JSON file.
    Start {
        #[arg(long, default_value = "ilima.json")]
        config: String,
    },
    /// Setup the agent environment (builds llama.cpp in WSL)
    Setup,
    /// Start as a Worker (lends this machine's GPU via rpc-server)
    Worker {
        #[arg(long, default_value_t = 50052)]
        port: u16,
        #[arg(long, default_value = "ilima.json")]
        config: String,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    let scheduler = Arc::new(Mutex::new(Scheduler::new()));

    match args.command {
        Some(Commands::Setup) => {
            backend::llama_cpp::LlamaCppBackend::setup().map_err(|e| e.to_string())?;
            return Ok(());
        }
        Some(Commands::Worker { .. }) | None | Some(Commands::Start { .. }) => {
            // Continue to unified cluster config & P2P swarm startup below
        }
    }

    info!("Starting Ilima...");

    // Channel for internal P2P heartbeat messages to broadcast
    let (tx, mut rx) = tokio::sync::mpsc::channel::<message::Message>(32);
    let api_scheduler = scheduler.clone();

    // Load cluster settings (ilima.json by default)
    let (config_path, is_worker, worker_cli_port) = match &args.command {
        Some(Commands::Start { config }) => (config.clone(), false, None),
        Some(Commands::Worker { config, port }) => (config.clone(), true, Some(*port)),
        _ => ("ilima.json".to_string(), false, None),
    };
    let mut cluster_config = cluster_config::ClusterConfig::load(&config_path);
    if let Some(p) = worker_cli_port {
        cluster_config.rpc_port = p;
    }
    runtime_manager::ensure_runtime_ready(&mut cluster_config).await;
    if is_worker {
        // Dedicated workers never start llama-server; they run rpc-server in a self-healing supervisor loop.
        cluster_config.model_path = None;
        let worker_cfg = cluster_config.clone();
        let rpc_port = worker_cfg.rpc_port;
        std::thread::spawn(move || {
            loop {
                if !runtime_manager::is_local_port_open(rpc_port) {
                    info!("Starting Worker rpc-server on port {}...", rpc_port);
                    if let Err(e) = backend::llama_cpp::LlamaCppBackend::start_worker(&worker_cfg, rpc_port) {
                        eprintln!("Worker rpc-server exited ({}); restarting in 2s...", e);
                    }
                }
                std::thread::sleep(Duration::from_secs(2));
            }
        });
    } else if cluster_config.auto_start_rpc_worker
        && cluster_config.model_path.is_none()
        && !runtime_manager::is_local_port_open(cluster_config.rpc_port)
    {
        // Symmetric node startup: also run rpc-server in the background if port 50052 is free
        let bg_cfg = cluster_config.clone();
        let rpc_port = bg_cfg.rpc_port;
        std::thread::spawn(move || {
            info!("Auto-starting background rpc-server on port {}...", rpc_port);
            let _ = backend::llama_cpp::LlamaCppBackend::start_worker(&bg_cfg, rpc_port);
        });
    }

    let hb_config = cluster_config.clone();
    let hb_tx = tx.clone();
    let role_str = if is_worker { "Worker" } else { "Coordinator" }.to_string();
    let hostname = sysinfo::System::host_name().unwrap_or_else(|_| {
        if is_worker {
            "worker".to_string()
        } else {
            "coordinator".to_string()
        }
    });
    let local_node_id = if is_worker {
        format!("worker-{}", hostname)
    } else {
        "coordinator".to_string()
    };
    let telemetry_store = Arc::new(telemetry::TelemetryStore::new(std::path::PathBuf::from(
        ".ilima/telemetry.jsonl",
    )));
    let sampler_store = if is_worker {
        None
    } else {
        Some(telemetry_store.clone())
    };
    let (probe_total_vram_mb, probe_avail_vram_mb, probe_gpu_name) =
        backend::llama_cpp::LlamaCppBackend::probe_local_vram_mb(&hb_config);
    let local_sample = telemetry::spawn_local_hardware_sampler(
        local_node_id.clone(),
        role_str.clone(),
        probe_total_vram_mb,
        probe_gpu_name.clone(),
        sampler_store,
    );
    tokio::spawn(async move {
        let mut seq: u64 = 0;
        loop {
            seq = seq.wrapping_add(1);
            let lan_ips = runtime_manager::detect_local_ipv4s();
            let snap = local_sample.lock().unwrap().clone();
            let total_vram = snap.total_vram_mb.max(probe_total_vram_mb);
            let available_vram = if snap.used_vram_mb > 0 && total_vram >= snap.used_vram_mb {
                total_vram - snap.used_vram_mb
            } else {
                probe_avail_vram_mb
            };
            let caps = scheduler::NodeCapabilities {
                total_ram_mb: snap.total_ram_mb,
                available_ram_mb: snap.total_ram_mb.saturating_sub(snap.used_ram_mb),
                total_vram_mb: total_vram,
                available_vram_mb: available_vram,
                cpu_cores: snap.cpu_cores,
                has_gpu: total_vram > 0,
                gpu_name: snap.gpu_name.or_else(|| probe_gpu_name.clone()),
                lan_ips,
                rpc_port: hb_config.rpc_port,
                heartbeat_seq: seq,
                hostname: snap.hostname,
                role: snap.role,
                cpu_usage_pct: snap.cpu_usage_pct,
                used_ram_mb: snap.used_ram_mb,
                used_vram_mb: snap.used_vram_mb,
                shared_vram_mb: snap.shared_vram_mb,
                gpu_util_pct: snap.gpu_util_pct,
                net_rx_mbps: snap.net_rx_mbps,
                net_tx_mbps: snap.net_tx_mbps,
            };
            let msg = message::Message::NodeHeartbeat {
                rpc_port: hb_config.rpc_port,
                capabilities: caps,
            };
            let _ = hb_tx.send(msg).await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });

    let shutdown_cfg = cluster_config.clone();

    if !is_worker {
        let api_telemetry = telemetry_store.clone();
        tokio::spawn(async move {
            http_api::start_server(api_scheduler, cluster_config, api_telemetry).await;
        });
    }

    // Create a random PeerId
    let id_keys = libp2p::identity::Keypair::generate_ed25519();
    let local_peer_id = PeerId::from(id_keys.public());
    info!("Local peer id: {local_peer_id}");

    // Set up the transport
    let tcp_transport = tcp::tokio::Transport::new(tcp::Config::default().nodelay(true))
        .upgrade(upgrade::Version::V1)
        .authenticate(noise::Config::new(&id_keys).unwrap())
        .multiplex(yamux::Config::default())
        .boxed();

    let ws_transport = libp2p::websocket::Config::new(tcp::tokio::Transport::new(tcp::Config::default().nodelay(true)))
        .upgrade(upgrade::Version::V1)
        .authenticate(noise::Config::new(&id_keys).unwrap())
        .multiplex(yamux::Config::default())
        .boxed();

    let transport = tcp_transport
        .or_transport(ws_transport)
        .map(|either, _| match either {
            Either::Left((peer_id, muxer)) => (peer_id, libp2p::core::muxing::StreamMuxerBox::new(muxer)),
            Either::Right((peer_id, muxer)) => (peer_id, libp2p::core::muxing::StreamMuxerBox::new(muxer)),
        })
        .boxed();

    // Set up the behaviour
    let mdns = mdns::tokio::Behaviour::new(mdns::Config::default(), local_peer_id)?;

    // Gossipsub configuration
    let message_id_fn = |message: &gossipsub::Message| {
        let mut s = DefaultHasher::new();
        message.data.hash(&mut s);
        gossipsub::MessageId::from(s.finish().to_string())
    };
    let gossipsub_config = gossipsub::ConfigBuilder::default()
        .heartbeat_interval(Duration::from_secs(1))
        .validation_mode(gossipsub::ValidationMode::Strict)
        .message_id_fn(message_id_fn)
        .mesh_n_low(0)
        .mesh_n(2)
        .mesh_n_high(4)
        .mesh_outbound_min(0)
        .flood_publish(true)
        .build()
        .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?;
    let gossipsub = gossipsub::Behaviour::new(
        gossipsub::MessageAuthenticity::Signed(id_keys),
        gossipsub_config,
    )?;

    let behaviour = IlimaBehavior {
        gossipsub,
        mdns,
    };

    // Build the Swarm
    let mut swarm = libp2p::Swarm::new(
        transport,
        behaviour,
        local_peer_id,
        libp2p::swarm::Config::with_tokio_executor(),
    );

    // Listen on all interfaces
    swarm.listen_on("/ip4/0.0.0.0/tcp/0".parse()?)?;

    // Subscribe to gossipsub topic
    let topic = gossipsub::IdentTopic::new("ilima-main");
    swarm.behaviour_mut().gossipsub.subscribe(&topic)?;

    // Event loop
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("Ctrl+C received — stopping child llama-server processes and exiting gracefully...");
                if !is_worker {
                    backend::llama_cpp::LlamaCppBackend::kill_stale_servers(&shutdown_cfg);
                }
                break;
            }
            internal_msg = rx.recv() => {
                if let Some(msg) = internal_msg {
                    if let Ok(data) = serde_json::to_vec(&msg) {
                        if let Err(e) = swarm.behaviour_mut().gossipsub.publish(topic.clone(), data) {
                             info!("Failed to publish message: {:?}", e);
                        }
                    }
                }
            }
            event = swarm.select_next_some() => {
                match event {
                    SwarmEvent::NewListenAddr { address, .. } => {
                        info!("Listening on {address:?}");
                    }

                    SwarmEvent::Behaviour(p2p::IlimaBehaviorEvent::Mdns(mdns::Event::Discovered(list))) => {
                        for (peer_id, multiaddr) in list {
                            info!("mDNS discovered a new peer: {peer_id} at {multiaddr}");
                            swarm.behaviour_mut().gossipsub.add_explicit_peer(&peer_id);
                            let _ = swarm.dial(multiaddr.clone());
                            scheduler.lock().unwrap().add_peer(peer_id, multiaddr);
                        }
                    }
                    SwarmEvent::Behaviour(p2p::IlimaBehaviorEvent::Mdns(mdns::Event::Expired(list))) => {
                        for (peer_id, _multiaddr) in list {
                            info!("mDNS discover peer has expired: {peer_id}");
                            swarm.behaviour_mut().gossipsub.remove_explicit_peer(&peer_id);
                            scheduler.lock().unwrap().remove_peer(&peer_id);
                        }
                    }
                    SwarmEvent::Behaviour(p2p::IlimaBehaviorEvent::Gossipsub(gossipsub::Event::Message {
                        propagation_source,
                        message_id: _id,
                        message,
                    })) => {
                        if let Ok(msg) = serde_json::from_slice::<message::Message>(&message.data) {
                            match msg {
                                message::Message::NodeHeartbeat { rpc_port, mut capabilities } => {
                                    let origin_peer = message.source.unwrap_or(propagation_source);
                                    if capabilities.rpc_port == 0 {
                                        capabilities.rpc_port = rpc_port;
                                    }
                                    info!(
                                        "Peer {} heartbeat (seq={}): GPU={:?}, free VRAM={} MB, CPU={:.1}%, IPs={:?}",
                                        origin_peer,
                                        capabilities.heartbeat_seq,
                                        capabilities.gpu_name,
                                        capabilities.available_vram_mb,
                                        capabilities.cpu_usage_pct,
                                        capabilities.lan_ips
                                    );
                                    if !is_worker && origin_peer != local_peer_id {
                                        let host_label = if capabilities.hostname.is_empty() {
                                            origin_peer.to_string().chars().take(12).collect()
                                        } else {
                                            capabilities.hostname.clone()
                                        };
                                        let probe_ip = capabilities
                                            .lan_ips
                                            .iter()
                                            .find(|ip| backend::llama_cpp::LlamaCppBackend::is_physical_lan_ipv4(ip))
                                            .or_else(|| capabilities.lan_ips.first())
                                            .cloned();
                                        let probe_port = capabilities.rpc_port;
                                        let sample_base = telemetry::NodeSample {
                                            ts_ms: telemetry::now_ms(),
                                            node_id: origin_peer.to_string(),
                                            hostname: host_label,
                                            role: if capabilities.role.is_empty() {
                                                "Worker".to_string()
                                            } else {
                                                capabilities.role.clone()
                                            },
                                            gpu_name: capabilities.gpu_name.clone(),
                                            cpu_usage_pct: capabilities.cpu_usage_pct,
                                            cpu_cores: capabilities.cpu_cores,
                                            used_ram_mb: capabilities.used_ram_mb,
                                            total_ram_mb: capabilities.total_ram_mb,
                                            used_vram_mb: capabilities.used_vram_mb,
                                            total_vram_mb: capabilities.total_vram_mb,
                                            shared_vram_mb: capabilities.shared_vram_mb,
                                            gpu_util_pct: capabilities.gpu_util_pct,
                                            net_rx_mbps: capabilities.net_rx_mbps,
                                            net_tx_mbps: capabilities.net_tx_mbps,
                                            rtt_ms: None,
                                        };
                                        let store_bg = telemetry_store.clone();
                                        tokio::spawn(async move {
                                            let mut sample = sample_base;
                                            if let Some(ip) = probe_ip {
                                                let endpoint = format!("{}:{}", ip, probe_port);
                                                let start = std::time::Instant::now();
                                                if let Ok(Ok(_)) = tokio::time::timeout(
                                                    Duration::from_millis(500),
                                                    tokio::net::TcpStream::connect(&endpoint),
                                                )
                                                .await
                                                {
                                                    sample.rtt_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                                                }
                                            }
                                            store_bg.record_node_sample(sample);
                                        });
                                    }
                                    scheduler.lock().unwrap().update_peer_capabilities(&origin_peer, capabilities);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}
