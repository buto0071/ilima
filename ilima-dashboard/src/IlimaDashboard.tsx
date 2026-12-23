import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Check,
  Copy,
  ExternalLink,
  Gauge,
  Layers,
  RefreshCw,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react';
import type {
  ClusterStatus,
  SlotInfo,
  TelemetryResponse,
} from './types';
import { TimeSeriesChart } from './components/TimeSeriesChart';
import { StackedAreaChart } from './components/StackedAreaChart';
import { NodeTelemetryCard } from './components/NodeTelemetryCard';

const fmtTime = (tsMs: number) =>
  new Date(tsMs).toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });

const fmtInt = (n: number) => n.toLocaleString();

export default function IlimaDashboard() {
  const [status, setStatus] = useState<ClusterStatus | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [slots, setSlots] = useState<SlotInfo[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);
  const [switching, setSwitching] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [copiedJoin, setCopiedJoin] = useState(false);

  const fetchAll = useCallback(async () => {
    try {
      const [statusRes, modelsRes, telRes] = await Promise.all([
        fetch('/api/status'),
        fetch('/api/models'),
        fetch('/api/telemetry'),
      ]);
      if (!statusRes.ok) throw new Error(`API HTTP ${statusRes.status}`);
      const statusJson: ClusterStatus = await statusRes.json();
      setStatus(statusJson);
      setApiError(null);

      if (modelsRes.ok) {
        const modelsJson: { models?: string[] } = await modelsRes.json();
        const list = modelsJson.models ?? [];
        setModels(list);
        setSelectedModel((prev) =>
          prev || statusJson.active_model || list[0] || ''
        );
      }

      if (telRes.ok) {
        const telJson: TelemetryResponse = await telRes.json();
        setTelemetry(telJson);
      }
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Coordinator unreachable');
    }
  }, []);

  const fetchSlots = useCallback(async () => {
    try {
      const res = await fetch('/api/slots');
      if (res.ok) {
        const data = await res.json();
        setSlots(Array.isArray(data) ? data : []);
      }
    } catch {
      setSlots([]);
    }
  }, []);

  useEffect(() => {
    void fetchAll();
    void fetchSlots();
    const t1 = window.setInterval(() => void fetchAll(), 3000);
    const t2 = window.setInterval(() => void fetchSlots(), 2000);
    return () => {
      window.clearInterval(t1);
      window.clearInterval(t2);
    };
  }, [fetchAll, fetchSlots]);

  const handleLoadModel = async () => {
    if (!selectedModel) return;
    setSwitching(true);
    try {
      await fetch('/api/models/load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_path: selectedModel }),
      });
      await fetchAll();
    } finally {
      setSwitching(false);
    }
  };

  const handleReloadCluster = async () => {
    setReloading(true);
    try {
      await fetch('/api/cluster/reload', { method: 'POST' });
      await fetchAll();
    } finally {
      setReloading(false);
    }
  };

  const handleOptimizeSplit = async () => {
    setOptimizing(true);
    try {
      await fetch('/api/cluster/optimize', { method: 'POST' });
      await fetchAll();
    } finally {
      setOptimizing(false);
    }
  };

  const handleClearHistory = async () => {
    await fetch('/api/telemetry/clear', { method: 'POST' });
    await fetchAll();
  };

  const hostForLinks =
    typeof window !== 'undefined' ? window.location.hostname : 'localhost';
  const serverPort = status?.server_port ?? 8081;
  const llamaUiUrl = `http://${hostForLinks}:${serverPort}`;
  const joinCmd = `irm http://${hostForLinks}:3000/join | iex`;

  const handleCopyJoin = () => {
    void navigator.clipboard?.writeText(joinCmd);
    setCopiedJoin(true);
    window.setTimeout(() => setCopiedJoin(false), 1800);
  };

  const requests = useMemo(() => telemetry?.requests ?? [], [telemetry]);
  const summary = telemetry?.summary;
  const live = telemetry?.live;
  const nodes = useMemo(() => telemetry?.nodes ?? [], [telemetry]);
  const latestReq = requests.length > 0 ? requests[requests.length - 1] : null;
  const reqLabels = requests.map((r) => fmtTime(r.ts_ms));

  // Align all connected machines onto shared 5s buckets for the stacked cluster VRAM area chart
  const clusterVramChart = useMemo(() => {
    const BUCKET_MS = 5000;
    const MAX_BUCKETS = 120; // last ~10 minutes
    const palette = [
      { color: '#38bdf8', fillColor: 'rgba(56, 189, 248, 0.35)' }, // Coordinator (Blue)
      { color: '#f43f5e', fillColor: 'rgba(244, 63, 94, 0.38)' },  // Worker 1 (Red/Rose)
      { color: '#34d399', fillColor: 'rgba(52, 211, 153, 0.35)' }, // Worker 2 (Emerald)
      { color: '#fbbf24', fillColor: 'rgba(251, 191, 36, 0.35)' }, // Worker 3 (Amber)
      { color: '#a78bfa', fillColor: 'rgba(167, 139, 250, 0.35)' }, // Worker 4+ (Violet)
    ];

    const bucketSet = new Set<number>();
    for (const node of nodes) {
      for (const s of node.history) {
        bucketSet.add(Math.floor(s.ts_ms / BUCKET_MS) * BUCKET_MS);
      }
    }
    const buckets = Array.from(bucketSet)
      .sort((a, b) => a - b)
      .slice(-MAX_BUCKETS);

    const series = nodes.map((node, idx) => {
      const style =
        node.latest.role === 'Coordinator'
          ? palette[0]
          : palette[1 + (idx % (palette.length - 1))];
      const byBucket = new Map<number, number>();
      for (const s of node.history) {
        const b = Math.floor(s.ts_ms / BUCKET_MS) * BUCKET_MS;
        byBucket.set(b, s.used_vram_mb / 1024);
      }
      let lastVal = 0;
      const values = buckets.map((b) => {
        if (byBucket.has(b)) {
          lastVal = byBucket.get(b) ?? 0;
        }
        return lastVal;
      });
      const label = `${node.latest.hostname || node.node_id} (${node.latest.role})`;
      return {
        key: node.node_id,
        label,
        color: style.color,
        fillColor: style.fillColor,
        values,
      };
    });

    const totalCapacityGb =
      nodes.reduce((acc, n) => acc + (n.latest.total_vram_mb || 0), 0) / 1024;

    return {
      labels: buckets.map((b) => fmtTime(b)),
      series,
      totalCapacityGb,
    };
  }, [nodes]);

  // Network bandwidth (Coordinator TX/RX Mbps) and Worker RPC RTT (ms) over time
  const networkCharts = useMemo(() => {
    const BUCKET_MS = 5000;
    const MAX_BUCKETS = 120;
    const coord = nodes.find((n) => n.latest.role === 'Coordinator') ?? nodes[0];
    const coordHist = coord ? coord.history.slice(-MAX_BUCKETS) : [];

    const workers = nodes.filter((n) => n.latest.role !== 'Coordinator');
    const rttBucketSet = new Set<number>();
    for (const w of workers) {
      for (const s of w.history) {
        if (s.rtt_ms != null) {
          rttBucketSet.add(Math.floor(s.ts_ms / BUCKET_MS) * BUCKET_MS);
        }
      }
    }
    const rttBuckets = Array.from(rttBucketSet)
      .sort((a, b) => a - b)
      .slice(-MAX_BUCKETS);
    const workerColors = ['#f43f5e', '#fbbf24', '#a78bfa', '#34d399'];
    const rttSeries = workers.map((w, idx) => {
      const byBucket = new Map<number, number>();
      for (const s of w.history) {
        if (s.rtt_ms != null) {
          byBucket.set(Math.floor(s.ts_ms / BUCKET_MS) * BUCKET_MS, s.rtt_ms);
        }
      }
      return {
        key: w.node_id,
        label: `${w.latest.hostname || w.node_id} RTT`,
        color: workerColors[idx % workerColors.length],
        values: rttBuckets.map((b) => byBucket.get(b) ?? null),
      };
    });

    return {
      bwLabels: coordHist.map((s) => fmtTime(s.ts_ms)),
      txValues: coordHist.map((s) => s.net_tx_mbps ?? 0),
      rxValues: coordHist.map((s) => s.net_rx_mbps ?? 0),
      rttLabels: rttBuckets.map((b) => fmtTime(b)),
      rttSeries,
    };
  }, [nodes]);

  const activeSlot = slots.find((s) => s.is_processing) ?? slots[0];
  const slotBusy = Boolean(activeSlot?.is_processing);
  const slotDecoded = activeSlot?.next_token?.[0]?.n_decoded ?? 0;
  const slotPromptTokens =
    activeSlot?.n_prompt_tokens ??
    activeSlot?.n_past ??
    activeSlot?.prompt_tokens ??
    0;
  const slotCtxUsed = slotPromptTokens + (slotBusy ? slotDecoded : 0);
  const slotCtxMax = activeSlot?.n_ctx ?? 0;

  const displayDecodeTps =
    (slotBusy || !latestReq) && live?.live_decode_tok_s != null
      ? live.live_decode_tok_s
      : latestReq?.decode_tok_s ?? live?.live_decode_tok_s ?? null;
  const displayPrefillTps =
    (slotBusy || !latestReq) && live?.live_prompt_tok_s != null
      ? live.live_prompt_tok_s
      : latestReq?.prompt_tok_s ?? live?.live_prompt_tok_s ?? null;
  const totalInTokens = Math.max(
    summary?.total_prompt_tokens ?? 0,
    live?.prompt_tokens_total ?? 0
  );
  const totalOutTokens = Math.max(
    summary?.total_completion_tokens ?? 0,
    live?.predicted_tokens_total ?? 0
  );

  const modelStatusBadge = (() => {
    const ms = status?.model_status;
    if (ms === 'Active') {
      return { text: 'Active', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' };
    }
    if (ms === 'Loading') {
      return { text: 'Loading…', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/40' };
    }
    if (ms && typeof ms === 'object' && 'Error' in ms) {
      return { text: 'Error', cls: 'bg-rose-500/15 text-rose-300 border-rose-500/40' };
    }
    return { text: 'Offline', cls: 'bg-slate-800 text-slate-400 border-slate-700' };
  })();

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-5 flex flex-col gap-5">
        {/* Header & Model Controls */}
        <header className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-lg bg-emerald-500/10 border border-emerald-500/30">
                <Activity className="w-5 h-5 text-emerald-400" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-lg font-bold tracking-tight">Ilima Telemetry</h1>
                  <span
                    className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${modelStatusBadge.cls}`}
                  >
                    {modelStatusBadge.text}
                  </span>
                </div>
                <p className="text-xs text-slate-400">
                  Cluster metrics, token speeds &amp; hardware utilization — chat natively in llama.cpp or OpenCode
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <a
                href={llamaUiUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 transition"
              >
                Open llama.cpp Chat UI
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
              <button
                onClick={handleReloadCluster}
                disabled={reloading}
                className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-50 transition"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${reloading ? 'animate-spin' : ''}`} />
                Reload Cluster
              </button>
            </div>
          </div>

          {apiError && (
            <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
              Coordinator API error: {apiError}
            </div>
          )}

          {status?.model_status &&
            typeof status.model_status === 'object' &&
            'Error' in status.model_status && (
              <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
                Model error: {status.model_status.Error}
              </div>
            )}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/80">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="px-2.5 py-1 rounded-md bg-slate-950 border border-slate-800 text-slate-300">
                <span className="text-slate-500 mr-1">Model:</span>
                <span className="font-mono">{status?.active_model || 'none'}</span>
              </span>
              {status?.active_spec_type && (
                <span className="px-2.5 py-1 rounded-md bg-violet-500/10 border border-violet-500/30 text-violet-300 font-mono">
                  {status.active_spec_type}
                </span>
              )}
              <span className="px-2.5 py-1 rounded-md bg-slate-950 border border-slate-800 text-slate-300">
                <span className="text-slate-500 mr-1">Split:</span>
                <span className="font-mono">{status?.active_tensor_split || 'local'}</span>
              </span>
              <span className="px-2.5 py-1 rounded-md bg-slate-950 border border-slate-800 text-slate-300">
                <span className="text-slate-500 mr-1">Workers:</span>
                <span className="font-mono">{status?.active_workers?.length ?? 0}</span>
              </span>
              {status?.active_n_cpu_moe != null && status.active_n_cpu_moe > 0 && (
                <span className="px-2.5 py-1 rounded-md bg-amber-500/10 border border-amber-500/30 text-amber-300 font-mono">
                  CPU MoE: {status.active_n_cpu_moe}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="text-xs bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200 max-w-xs focus:outline-none focus:border-emerald-500"
              >
                {models.length === 0 ? (
                  <option value="">No models found</option>
                ) : (
                  models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))
                )}
              </select>
              <button
                onClick={handleLoadModel}
                disabled={switching || !selectedModel}
                className="text-xs font-medium px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 disabled:opacity-50 transition"
              >
                {switching ? 'Switching…' : 'Load Model'}
              </button>
            </div>
          </div>
        </header>

        {status?.overflow_warning && (
          <div className="text-xs text-rose-200 bg-rose-500/10 border border-rose-500/30 rounded-xl px-4 py-3 flex items-center justify-between gap-3">
            <span>
              <strong className="text-rose-300 mr-1.5">VRAM Overflow:</strong>
              {status.overflow_warning}
            </span>
          </div>
        )}

        {status?.split_recommendation && (
          <div className="text-xs text-amber-100 bg-amber-500/10 border border-amber-500/30 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-col gap-0.5">
              <div>
                <strong className="text-amber-300 mr-1.5">
                  Coordinator WDDM spill detected ({status.split_recommendation.current_spill_mb} MB)
                </strong>
                <span className="text-amber-100/80">{status.split_recommendation.reason}</span>
              </div>
              <div className="text-[11px] text-amber-200/80 font-mono flex flex-wrap gap-3">
                {status.split_recommendation.recommended_tensor_split && (
                  <span>
                    Split: {status.split_recommendation.current_tensor_split || 'auto'} →{' '}
                    <strong className="text-amber-300">
                      {status.split_recommendation.recommended_tensor_split}
                    </strong>
                  </span>
                )}
                {status.split_recommendation.recommended_n_cpu_moe != null && (
                  <span>
                    CPU MoE:{' '}
                    <strong className="text-amber-300">
                      {status.split_recommendation.recommended_n_cpu_moe}
                    </strong>
                  </span>
                )}
              </div>
            </div>
            <button
              onClick={handleOptimizeSplit}
              disabled={optimizing}
              className="text-xs font-semibold px-3 py-1.5 rounded-lg bg-amber-400 hover:bg-amber-300 text-slate-950 disabled:opacity-50 transition shrink-0"
            >
              {optimizing ? 'Applying…' : 'Apply Optimized Split'}
            </button>
          </div>
        )}

        {/* KPI Strip */}
        <section className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>
                Decode Speed{' '}
                {slotBusy && live?.live_decode_tok_s != null && (
                  <span className="ml-1 text-[10px] text-emerald-400 uppercase">live</span>
                )}
              </span>
              <Zap className="w-4 h-4 text-emerald-400" />
            </div>
            <div className="text-2xl font-bold font-mono mt-1.5 text-slate-100">
              {displayDecodeTps != null
                ? `${displayDecodeTps.toFixed(1)}`
                : '—'}
              <span className="text-xs font-normal text-slate-400 ml-1">tok/s</span>
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              Avg:{' '}
              {summary?.avg_decode_tok_s != null
                ? `${summary.avg_decode_tok_s.toFixed(1)} tok/s`
                : '—'}{' '}
              · Peak:{' '}
              {summary?.peak_decode_tok_s != null
                ? `${summary.peak_decode_tok_s.toFixed(1)}`
                : '—'}
            </div>
          </div>

          <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>
                Prompt Prefill{' '}
                {slotBusy && live?.live_prompt_tok_s != null && (
                  <span className="ml-1 text-[10px] text-sky-400 uppercase">live</span>
                )}
              </span>
              <Gauge className="w-4 h-4 text-sky-400" />
            </div>
            <div className="text-2xl font-bold font-mono mt-1.5 text-slate-100">
              {displayPrefillTps != null
                ? `${displayPrefillTps.toFixed(0)}`
                : '—'}
              <span className="text-xs font-normal text-slate-400 ml-1">tok/s</span>
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              Avg:{' '}
              {summary?.avg_prompt_tok_s != null
                ? `${summary.avg_prompt_tok_s.toFixed(0)} tok/s`
                : '—'}
            </div>
          </div>

          <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Tokens Processed</span>
              <Layers className="w-4 h-4 text-violet-400" />
            </div>
            <div className="text-2xl font-bold font-mono mt-1.5 text-slate-100">
              {fmtInt(totalInTokens + totalOutTokens)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              {fmtInt(totalInTokens)} in ·{' '}
              {fmtInt(totalOutTokens)} out (
              {summary?.total_requests ?? 0} reqs)
            </div>
          </div>

          <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Live Slot</span>
              <span
                className={`w-2 h-2 rounded-full ${
                  slotBusy ? 'bg-emerald-400 animate-pulse' : 'bg-slate-600'
                }`}
              />
            </div>
            <div className="text-2xl font-bold mt-1.5 text-slate-100">
              {slotBusy ? 'Generating' : 'Idle'}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              {slotCtxMax > 0
                ? `ctx ${fmtInt(slotCtxUsed)}/${fmtInt(slotCtxMax)} · dec ${slotDecoded}`
                : 'llama-server slots standby'}
            </div>
          </div>
        </section>

        {/* Split Token Speed & Volume Charts (2x2 so short prompts don't flatten under large completions) */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <TimeSeriesChart
            title="Decode Speed Over Time"
            subtitle="Generation throughput per request (tok/s)"
            labels={reqLabels}
            unit=" t/s"
            height={190}
            emptyMessage="Send a request via OpenCode or llama.cpp UI to plot decode speed."
            series={[
              {
                key: 'decode',
                label: 'Decode tok/s',
                color: '#34d399',
                values: requests.map((r) => r.decode_tok_s),
              },
            ]}
          />

          <TimeSeriesChart
            title="Prompt Prefill Speed Over Time"
            subtitle="Prompt ingestion throughput per request (tok/s)"
            labels={reqLabels}
            unit=" t/s"
            height={190}
            emptyMessage="Send a request via OpenCode or llama.cpp UI to plot prefill speed."
            series={[
              {
                key: 'prefill',
                label: 'Prefill tok/s',
                color: '#38bdf8',
                values: requests.map((r) => r.prompt_tok_s),
              },
            ]}
          />

          <TimeSeriesChart
            title="Prompt Tokens Over Time"
            subtitle="Input tokens per request (independent Y-axis scale)"
            labels={reqLabels}
            height={190}
            emptyMessage="No prompt token counts recorded yet."
            series={[
              {
                key: 'prompt',
                label: 'Prompt tokens',
                color: '#a78bfa',
                values: requests.map((r) => r.prompt_tokens),
              },
            ]}
          />

          <TimeSeriesChart
            title="Completion Tokens Over Time"
            subtitle="Generated output tokens per request"
            labels={reqLabels}
            height={190}
            emptyMessage="No completion token counts recorded yet."
            series={[
              {
                key: 'completion',
                label: 'Completion tokens',
                color: '#fbbf24',
                values: requests.map((r) => r.completion_tokens),
              },
            ]}
          />
        </section>

        {/* Combined Cluster VRAM Stacked Area Chart */}
        <section className="flex flex-col gap-3">
          <StackedAreaChart
            title="Combined Cluster VRAM Over Time"
            subtitle="Stacked dedicated VRAM allocation across Coordinator and connected Worker GPU(s)"
            labels={clusterVramChart.labels}
            series={clusterVramChart.series}
            unit=" GB"
            height={220}
            capacityLine={
              clusterVramChart.totalCapacityGb > 0
                ? {
                    value: clusterVramChart.totalCapacityGb,
                    label: 'Combined Capacity',
                  }
                : undefined
            }
          />
        </section>

        {/* Network Bandwidth & Worker RPC Latency Charts */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <TimeSeriesChart
            title="Network Bandwidth Over Time"
            subtitle="Coordinator transmit & receive throughput across LAN interfaces (Mbps)"
            labels={networkCharts.bwLabels}
            unit=" Mbps"
            height={190}
            emptyMessage="Waiting for network throughput samples…"
            series={[
              {
                key: 'tx',
                label: 'TX Mbps',
                color: '#38bdf8',
                values: networkCharts.txValues,
              },
              {
                key: 'rx',
                label: 'RX Mbps',
                color: '#34d399',
                values: networkCharts.rxValues,
              },
            ]}
          />

          <TimeSeriesChart
            title="Worker RPC Latency Over Time"
            subtitle="TCP round-trip time from Coordinator to Worker rpc-server (ms)"
            labels={networkCharts.rttLabels}
            unit=" ms"
            height={190}
            emptyMessage="Connect a Worker node to plot RPC latency."
            series={networkCharts.rttSeries}
          />
        </section>

        {/* Connected Machines */}
        <section className="flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-200">
              Connected Machines ({nodes.length})
            </h2>
            <span className="text-xs text-slate-500">
              Sampled every 5s · rolling 1h window
            </span>
          </div>
          {nodes.length === 0 ? (
            <div className="bg-slate-900/50 border border-dashed border-slate-800 rounded-xl p-6 text-center text-xs text-slate-500">
              Waiting for first hardware telemetry sample from Coordinator…
            </div>
          ) : (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              {nodes.map((n) => (
                <NodeTelemetryCard key={n.node_id} node={n} />
              ))}
            </div>
          )}
        </section>

        {/* Recent Requests Table */}
        <section className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Recent Requests Log
              </h2>
              <p className="text-xs text-slate-400">
                Persisted locally to <code className="text-slate-300">.ilima/telemetry.jsonl</code>
              </p>
            </div>
            <button
              onClick={handleClearHistory}
              disabled={requests.length === 0}
              className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-300 disabled:opacity-40 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear History
            </button>
          </div>

          {requests.length === 0 ? (
            <div className="text-xs text-slate-500 py-6 text-center border border-dashed border-slate-800 rounded-lg">
              No requests logged yet.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="text-slate-500 border-b border-slate-800">
                    <th className="py-2 pr-3 font-medium">Time</th>
                    <th className="py-2 pr-3 font-medium">Model</th>
                    <th className="py-2 pr-3 font-medium">Drafter</th>
                    <th className="py-2 pr-3 font-medium text-right">Prompt</th>
                    <th className="py-2 pr-3 font-medium text-right">Out</th>
                    <th className="py-2 pr-3 font-medium text-right">Prefill</th>
                    <th className="py-2 pr-3 font-medium text-right">Decode</th>
                    <th className="py-2 pr-3 font-medium text-right">Accept</th>
                    <th className="py-2 pr-3 font-medium text-right">RTT</th>
                    <th className="py-2 font-medium text-right">Duration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {[...requests]
                    .reverse()
                    .slice(0, 40)
                    .map((r, idx) => (
                      <tr key={`${r.ts_ms}-${idx}`} className="hover:bg-slate-800/30">
                        <td className="py-2 pr-3 text-slate-400 whitespace-nowrap">
                          {fmtTime(r.ts_ms)}
                        </td>
                        <td className="py-2 pr-3 text-slate-200 max-w-[220px] truncate">
                          {r.model}
                        </td>
                        <td className="py-2 pr-3 text-violet-300">
                          {r.drafter || 'plain'}
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-300">
                          {fmtInt(r.prompt_tokens)}
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-300">
                          {fmtInt(r.completion_tokens)}
                        </td>
                        <td className="py-2 pr-3 text-right text-sky-300">
                          {r.prompt_tok_s != null
                            ? `${r.prompt_tok_s.toFixed(0)} t/s`
                            : '—'}
                        </td>
                        <td className="py-2 pr-3 text-right text-emerald-300">
                          {r.decode_tok_s != null
                            ? `${r.decode_tok_s.toFixed(1)} t/s`
                            : '—'}
                        </td>
                        <td className="py-2 pr-3 text-right text-amber-300">
                          {r.draft_acceptance_pct != null
                            ? `${r.draft_acceptance_pct.toFixed(1)}%`
                            : '—'}
                        </td>
                        <td className="py-2 pr-3 text-right text-sky-300">
                          {r.rpc_rtt_ms != null
                            ? `${r.rpc_rtt_ms.toFixed(2)}ms`
                            : '—'}
                        </td>
                        <td className="py-2 text-right text-slate-400">
                          {r.elapsed_secs.toFixed(1)}s
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* Worker Join Strip */}
        <footer className="bg-slate-900/60 border border-slate-800 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Terminal className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>Add a Windows Worker on your LAN:</span>
            <code className="bg-slate-950 border border-slate-800 px-2 py-1 rounded text-emerald-300 font-mono">
              {joinCmd}
            </code>
          </div>
          <button
            onClick={handleCopyJoin}
            className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 transition"
          >
            {copiedJoin ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy
              </>
            )}
          </button>
        </footer>
      </div>
    </div>
  );
}
