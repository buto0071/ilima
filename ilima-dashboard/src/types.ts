export interface SplitRecommendation {
  model: string;
  topology_key: string;
  reason: string;
  current_spill_mb: number;
  current_tensor_split: string | null;
  recommended_tensor_split: string | null;
  recommended_n_cpu_moe: number | null;
}

export interface ClusterStatus {
  node_id: string;
  role: string;
  peers: number;
  status: string;
  server_port?: number;
  active_model: string | null;
  active_workers: string[];
  active_tensor_split: string | null;
  active_spec_type: string | null;
  active_n_cpu_moe?: number | null;
  overflow_warning?: string | null;
  split_recommendation?: SplitRecommendation | null;
  model_status: 'Offline' | 'Loading' | 'Active' | { Error: string };
}

export interface NodeSample {
  ts_ms: number;
  node_id: string;
  hostname: string;
  role: string;
  gpu_name: string | null;
  cpu_usage_pct: number;
  cpu_cores: number;
  used_ram_mb: number;
  total_ram_mb: number;
  used_vram_mb: number;
  total_vram_mb: number;
  shared_vram_mb: number;
  gpu_util_pct: number | null;
  net_rx_mbps?: number;
  net_tx_mbps?: number;
  rtt_ms?: number | null;
}

export interface NodeTelemetry {
  node_id: string;
  latest: NodeSample;
  history: NodeSample[];
}

export interface TokenMetricRecord {
  ts_ms: number;
  model: string;
  drafter: string | null;
  tensor_split: string | null;
  prompt_tokens: number;
  completion_tokens: number;
  prompt_tok_s: number | null;
  decode_tok_s: number | null;
  draft_acceptance_pct: number | null;
  elapsed_secs: number;
  streamed: boolean;
  net_tx_mbps?: number | null;
  net_rx_mbps?: number | null;
  rpc_rtt_ms?: number | null;
}

export interface TelemetrySummary {
  total_requests: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  avg_decode_tok_s: number | null;
  peak_decode_tok_s: number | null;
  avg_prompt_tok_s: number | null;
}

export interface LiveMetrics {
  is_processing: boolean;
  live_decode_tok_s: number | null;
  live_prompt_tok_s: number | null;
  prompt_tokens_total: number;
  predicted_tokens_total: number;
}

export interface TelemetryResponse {
  nodes: NodeTelemetry[];
  requests: TokenMetricRecord[];
  live?: LiveMetrics;
  summary: TelemetrySummary;
}

export interface SlotInfo {
  id: number;
  is_processing?: boolean;
  n_ctx?: number;
  next_token?: Array<{
    n_decoded?: number;
    n_remain?: number;
  }>;
  n_prompt_tokens?: number;
  n_prompt_tokens_processed?: number;
  n_prompt_tokens_cache?: number;
  prompt_tokens?: number;
  n_past?: number;
}
