import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Check,
  Copy,
  ExternalLink,
  Gauge,
  Layers,
  Moon,
  RefreshCw,
  Sun,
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
import { DualTrendSparkline, MiniSparkline } from './components/MiniSparkline';

const fmtTime = (tsMs: number) =>
  new Date(tsMs).toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });

const fmtInt = (n: number) => n.toLocaleString();

const shortModelLabel = (name: string) => {
  const cleaned = name
    .replace(/-00001-of-\d+/i, '')
    .replace(/\.gguf$/i, '')
    .replace(/-INT4-Q\d_K(_M)?/i, '')
    .replace(/-UD-Q\d_K(_M)?/i, '')
    .replace(/-Q\d_K(_M)?/i, '');
  return cleaned.length > 22 ? `${cleaned.slice(0, 20)}…` : cleaned;
};

type ThemeMode = 'dark' | 'light';

export default function IlimaDashboard() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    if (typeof window === 'undefined') return 'dark';
    const saved = window.localStorage.getItem('ilima-theme');
    return saved === 'light' ? 'light' : 'dark';
  });
  const [status, setStatus] = useState<ClusterStatus | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [selectedLogModel, setSelectedLogModel] = useState<string>('all');
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [slots, setSlots] = useState<SlotInfo[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);
  const [switching, setSwitching] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [copiedJoin, setCopiedJoin] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      window.localStorage.setItem('ilima-theme', theme);
    } catch {
      // Ignore storage errors in restricted contexts
    }
  }, [theme]);

  const palette = useMemo(
    () =>
      theme === 'light'
        ? {
            decode: '#047857',
            prefill: '#0369A1',
            prompt: '#6D28D9',
            completion: '#B45309',
            latency: '#BE123C',
            vram: [
              { color: '#0369A1', fillColor: 'rgba(3, 105, 161, 0.28)' },
              { color: '#047857', fillColor: 'rgba(4, 120, 87, 0.26)' },
              { color: '#6D28D9', fillColor: 'rgba(109, 40, 217, 0.22)' },
              { color: '#B45309', fillColor: 'rgba(180, 83, 9, 0.22)' },
              { color: '#BE123C', fillColor: 'rgba(190, 18, 60, 0.22)' },
            ],
            workers: ['#BE123C', '#B45309', '#6D28D9', '#047857'],
          }
        : {
            decode: '#34d399',
            prefill: '#38bdf8',
            prompt: '#a78bfa',
            completion: '#fbbf24',
            latency: '#f43f5e',
            vram: [
              { color: '#38bdf8', fillColor: 'rgba(56, 189, 248, 0.35)' },
              { color: '#f43f5e', fillColor: 'rgba(244, 63, 94, 0.38)' },
              { color: '#34d399', fillColor: 'rgba(52, 211, 153, 0.35)' },
              { color: '#fbbf24', fillColor: 'rgba(251, 191, 36, 0.35)' },
              { color: '#a78bfa', fillColor: 'rgba(167, 139, 250, 0.35)' },
            ],
            workers: ['#f43f5e', '#fbbf24', '#a78bfa', '#34d399'],
          },
    [theme]
  );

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
    setSelectedLogModel('all');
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

  // Unique models present in the request log (for interactive filter pills)
  const logModels = useMemo(() => {
    const counts = new Map<string, number>();
    for (const r of requests) {
      counts.set(r.model, (counts.get(r.model) ?? 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [requests]);

  useEffect(() => {
    if (
      selectedLogModel !== 'all' &&
      !logModels.some(([m]) => m === selectedLogModel)
    ) {
      setSelectedLogModel('all');
    }
  }, [logModels, selectedLogModel]);

  const filteredRequests = useMemo(
    () =>
      selectedLogModel === 'all'
        ? requests
        : requests.filter((r) => r.model === selectedLogModel),
    [requests, selectedLogModel]
  );

  // Rolling aggregate stats for the Dynamic Visual Summary Header
  const filteredSummary = useMemo(() => {
    const rows = filteredRequests;
    const count = rows.length;
    if (count === 0) {
      return {
        count: 0,
        avgDecode: null as number | null,
        peakDecode: null as number | null,
        avgPrefill: null as number | null,
        peakPrefill: null as number | null,
        avgAccept: null as number | null,
        totalTokens: 0,
        avgDuration: 0,
        decodeSeries: [] as number[],
        acceptSeries: [] as number[],
      };
    }
    let sumDecode = 0;
    let countDecode = 0;
    let peakDecode = 0;
    let sumPrefill = 0;
    let countPrefill = 0;
    let peakPrefill = 0;
    let sumAccept = 0;
    let countAccept = 0;
    let totalTokens = 0;
    let sumDur = 0;
    for (const r of rows) {
      if (r.decode_tok_s != null) {
        sumDecode += r.decode_tok_s;
        countDecode++;
        if (r.decode_tok_s > peakDecode) peakDecode = r.decode_tok_s;
      }
      if (r.prompt_tok_s != null) {
        sumPrefill += r.prompt_tok_s;
        countPrefill++;
        if (r.prompt_tok_s > peakPrefill) peakPrefill = r.prompt_tok_s;
      }
      if (r.draft_acceptance_pct != null) {
        sumAccept += r.draft_acceptance_pct;
        countAccept++;
      }
      totalTokens += r.prompt_tokens + r.completion_tokens;
      sumDur += r.elapsed_secs;
    }
    const windowRows = rows.slice(-24);
    return {
      count,
      avgDecode: countDecode > 0 ? sumDecode / countDecode : null,
      peakDecode: countDecode > 0 ? peakDecode : null,
      avgPrefill: countPrefill > 0 ? sumPrefill / countPrefill : null,
      peakPrefill: countPrefill > 0 ? peakPrefill : null,
      avgAccept: countAccept > 0 ? sumAccept / countAccept : null,
      totalTokens,
      avgDuration: sumDur / count,
      decodeSeries: windowRows.map((r) => r.decode_tok_s ?? 0),
      acceptSeries: windowRows.map((r) => r.draft_acceptance_pct ?? 0),
    };
  }, [filteredRequests]);

  // Align all connected machines onto shared 5s buckets for the stacked cluster VRAM area chart
  const clusterVramChart = useMemo(() => {
    const BUCKET_MS = 5000;
    const MAX_BUCKETS = 120;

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
          ? palette.vram[0]
          : palette.vram[1 + (idx % (palette.vram.length - 1))];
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
  }, [nodes, palette]);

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
        color: palette.workers[idx % palette.workers.length],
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
  }, [nodes, palette]);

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

  // Real data series for KPI inline sparklines
  const decodeSparkValues = useMemo(() => {
    const vals = requests
      .map((r) => r.decode_tok_s)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      .slice(-16);
    if (slotBusy && live?.live_decode_tok_s != null) {
      vals.push(live.live_decode_tok_s);
    }
    return vals;
  }, [requests, slotBusy, live]);

  const prefillSparkValues = useMemo(() => {
    const vals = requests
      .map((r) => r.prompt_tok_s)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      .slice(-16);
    if (slotBusy && live?.live_prompt_tok_s != null) {
      vals.push(live.live_prompt_tok_s);
    }
    return vals;
  }, [requests, slotBusy, live]);

  const volumeBars = useMemo(() => {
    const recent = requests.slice(-8);
    const totals = recent.map((r) => r.prompt_tokens + r.completion_tokens);
    const maxVal = Math.max(...totals, 1);
    return recent.map((r, i) => ({
      pct: Math.max(14, Math.round((totals[i] / maxVal) * 100)),
      isCompletionHeavy: r.completion_tokens >= r.prompt_tokens,
    }));
  }, [requests]);

  const modelStatusBadge = (() => {
    const ms = status?.model_status;
    if (ms === 'Active') {
      return {
        text: 'Active',
        style: {
          backgroundColor: 'var(--badge-ok-bg)',
          borderColor: 'var(--badge-ok-border)',
          color: 'var(--badge-ok-text)',
        },
        dot: true,
      };
    }
    if (ms === 'Loading') {
      return {
        text: 'Loading…',
        style: {
          backgroundColor: 'var(--badge-warn-bg)',
          borderColor: 'var(--badge-warn-border)',
          color: 'var(--badge-warn-text)',
        },
        dot: true,
      };
    }
    if (ms && typeof ms === 'object' && 'Error' in ms) {
      return {
        text: 'Error',
        style: {
          backgroundColor: 'var(--badge-err-bg)',
          borderColor: 'var(--badge-err-border)',
          color: 'var(--badge-err-text)',
        },
        dot: false,
      };
    }
    return {
      text: 'Offline',
      style: {
        backgroundColor: 'var(--bg-inset)',
        borderColor: 'var(--border-subtle)',
        color: 'var(--text-muted)',
      },
      dot: false,
    };
  })();

  return (
    <div className="min-h-screen bg-[var(--bg-page)] text-[var(--text-primary)] transition-colors duration-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-5 flex flex-col gap-5">
        {/* Header & Model Controls */}
        <header className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div
                className="p-2 rounded-lg border"
                style={{
                  backgroundColor: 'var(--badge-ok-bg)',
                  borderColor: 'var(--badge-ok-border)',
                  color: 'var(--badge-ok-text)',
                }}
              >
                <Activity className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-lg font-bold tracking-tight">Ilima Telemetry</h1>
                  <span
                    className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full border"
                    style={modelStatusBadge.style}
                  >
                    {modelStatusBadge.dot && (
                      <span
                        className="w-1.5 h-1.5 rounded-full ambient-dot"
                        style={{ backgroundColor: 'currentColor' }}
                      />
                    )}
                    {modelStatusBadge.text}
                  </span>
                </div>
                <p className="text-xs text-[var(--text-muted)]">
                  Cluster metrics, token speeds &amp; hardware utilization — chat natively in llama.cpp or OpenCode
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <a
                href={llamaUiUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg transition hover:opacity-90"
                style={{
                  backgroundColor: 'var(--primary)',
                  color: 'var(--primary-contrast)',
                }}
              >
                Open llama.cpp Chat UI
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
              <button
                onClick={handleReloadCluster}
                disabled={reloading}
                className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-inset)] hover:bg-[var(--bg-elevated)] text-[var(--text-primary)] disabled:opacity-50 transition"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${reloading ? 'animate-spin' : ''}`} />
                Reload Cluster
              </button>
              <button
                onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
                className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-inset)] hover:bg-[var(--bg-elevated)] text-[var(--text-secondary)] transition"
                title={theme === 'dark' ? 'Switch to Light Lavender theme' : 'Switch to Dark Slate theme'}
                aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              >
                {theme === 'dark' ? (
                  <>
                    <Sun className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">Light</span>
                  </>
                ) : (
                  <>
                    <Moon className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">Dark</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {apiError && (
            <div
              className="text-xs rounded-lg px-3 py-2 border"
              style={{
                backgroundColor: 'var(--banner-err-bg)',
                borderColor: 'var(--banner-err-border)',
                color: 'var(--banner-err-text)',
              }}
            >
              Coordinator API error: {apiError}
            </div>
          )}

          {status?.model_status &&
            typeof status.model_status === 'object' &&
            'Error' in status.model_status && (
              <div
                className="text-xs rounded-lg px-3 py-2 border"
                style={{
                  backgroundColor: 'var(--banner-err-bg)',
                  borderColor: 'var(--banner-err-border)',
                  color: 'var(--banner-err-text)',
                }}
              >
                Model error: {status.model_status.Error}
              </div>
            )}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-[var(--border-subtle)]">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="px-2.5 py-1 rounded-md bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                <span className="text-[var(--text-muted)] mr-1">Model:</span>
                <span className="font-mono text-[var(--text-primary)]">{status?.active_model || 'none'}</span>
              </span>
              {status?.active_spec_type && (
                <span
                  className="px-2.5 py-1 rounded-md border font-mono"
                  style={{
                    backgroundColor: 'var(--badge-violet-bg)',
                    borderColor: 'var(--badge-violet-border)',
                    color: 'var(--badge-violet-text)',
                  }}
                >
                  {status.active_spec_type}
                </span>
              )}
              <span className="px-2.5 py-1 rounded-md bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                <span className="text-[var(--text-muted)] mr-1">Split:</span>
                <span className="font-mono tabular-nums text-[var(--text-primary)]">
                  {status?.active_tensor_split || 'local'}
                </span>
              </span>
              <span className="px-2.5 py-1 rounded-md bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                <span className="text-[var(--text-muted)] mr-1">Workers:</span>
                <span className="font-mono tabular-nums text-[var(--text-primary)]">
                  {status?.active_workers?.length ?? 0}
                </span>
              </span>
              {status?.active_n_cpu_moe != null && status.active_n_cpu_moe > 0 && (
                <span
                  className="px-2.5 py-1 rounded-md border font-mono tabular-nums"
                  style={{
                    backgroundColor: 'var(--badge-warn-bg)',
                    borderColor: 'var(--badge-warn-border)',
                    color: 'var(--badge-warn-text)',
                  }}
                >
                  CPU MoE: {status.active_n_cpu_moe}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="text-xs font-mono bg-[var(--bg-inset)] border border-[var(--border-strong)] rounded-lg px-2.5 py-1.5 text-[var(--text-primary)] max-w-xs focus:outline-none"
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
                className="text-xs font-semibold px-3 py-1.5 rounded-lg disabled:opacity-50 transition hover:opacity-90"
                style={{
                  backgroundColor: 'var(--secondary)',
                  color: 'var(--secondary-contrast)',
                }}
              >
                {switching ? 'Switching…' : 'Load Model'}
              </button>
            </div>
          </div>
        </header>

        {/* Preserved Split Optimizer Banners */}
        {status?.overflow_warning && (
          <div
            className="text-xs border rounded-xl px-4 py-3 flex items-center justify-between gap-3"
            style={{
              backgroundColor: 'var(--banner-err-bg)',
              borderColor: 'var(--banner-err-border)',
              color: 'var(--banner-err-text)',
            }}
          >
            <span>
              <strong className="mr-1.5" style={{ color: 'var(--banner-err-strong)' }}>
                VRAM Overflow:
              </strong>
              {status.overflow_warning}
            </span>
          </div>
        )}

        {status?.split_recommendation && (
          <div
            className="text-xs border rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3"
            style={{
              backgroundColor: 'var(--banner-warn-bg)',
              borderColor: 'var(--banner-warn-border)',
              color: 'var(--banner-warn-text)',
            }}
          >
            <div className="flex flex-col gap-0.5">
              <div>
                <strong className="mr-1.5" style={{ color: 'var(--banner-warn-strong)' }}>
                  Coordinator WDDM spill detected ({status.split_recommendation.current_spill_mb} MB)
                </strong>
                <span className="opacity-90">{status.split_recommendation.reason}</span>
              </div>
              <div className="text-[11px] font-mono tabular-nums flex flex-wrap gap-3 opacity-90">
                {status.split_recommendation.recommended_tensor_split && (
                  <span>
                    Split: {status.split_recommendation.current_tensor_split || 'auto'} →{' '}
                    <strong style={{ color: 'var(--banner-warn-strong)' }}>
                      {status.split_recommendation.recommended_tensor_split}
                    </strong>
                  </span>
                )}
                {status.split_recommendation.recommended_n_cpu_moe != null && (
                  <span>
                    CPU MoE:{' '}
                    <strong style={{ color: 'var(--banner-warn-strong)' }}>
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

        {/* KPI Strip with Data-Driven Inline Sparklines */}
        <section
          aria-label="Live cluster performance metrics"
          className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4"
        >
          {/* Decode Speed */}
          <article className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
              <div className="flex items-center gap-2">
                <span>Decode Speed</span>
                {slotBusy && live?.live_decode_tok_s != null && (
                  <span
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-mono"
                    style={{
                      backgroundColor: 'var(--badge-ok-bg)',
                      borderColor: 'var(--badge-ok-border)',
                      color: 'var(--badge-ok-text)',
                    }}
                  >
                    <span
                      className="w-1.5 h-1.5 rounded-full ambient-dot"
                      style={{ backgroundColor: 'currentColor' }}
                    />
                    LIVE
                  </span>
                )}
              </div>
              <Zap className="w-4 h-4" style={{ color: 'var(--accent-decode)' }} />
            </div>
            <div className="flex items-end justify-between gap-3">
              <div>
                <div className="text-2xl font-bold font-mono tabular-nums text-[var(--text-primary)] leading-none">
                  {displayDecodeTps != null ? displayDecodeTps.toFixed(1) : '—'}
                  <span className="text-xs font-sans font-normal text-[var(--text-muted)] ml-1">
                    tok/s
                  </span>
                </div>
                <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)] mt-1.5">
                  Avg:{' '}
                  {summary?.avg_decode_tok_s != null
                    ? `${summary.avg_decode_tok_s.toFixed(1)}`
                    : '—'}{' '}
                  · Peak:{' '}
                  {summary?.peak_decode_tok_s != null
                    ? `${summary.peak_decode_tok_s.toFixed(1)}`
                    : '—'}
                </div>
              </div>
              <div className="w-24 h-10 shrink-0">
                <MiniSparkline
                  values={decodeSparkValues}
                  color={palette.decode}
                  gradientId="kpi-spark-decode"
                />
              </div>
            </div>
          </article>

          {/* Prompt Prefill */}
          <article className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
              <div className="flex items-center gap-2">
                <span>Prompt Prefill</span>
                {slotBusy && live?.live_prompt_tok_s != null && (
                  <span
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-mono"
                    style={{
                      backgroundColor: 'var(--badge-info-bg)',
                      borderColor: 'var(--badge-info-border)',
                      color: 'var(--badge-info-text)',
                    }}
                  >
                    STREAM
                  </span>
                )}
              </div>
              <Gauge className="w-4 h-4" style={{ color: 'var(--accent-prefill)' }} />
            </div>
            <div className="flex items-end justify-between gap-3">
              <div>
                <div className="text-2xl font-bold font-mono tabular-nums text-[var(--text-primary)] leading-none">
                  {displayPrefillTps != null ? displayPrefillTps.toFixed(0) : '—'}
                  <span className="text-xs font-sans font-normal text-[var(--text-muted)] ml-1">
                    tok/s
                  </span>
                </div>
                <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)] mt-1.5">
                  Avg:{' '}
                  {summary?.avg_prompt_tok_s != null
                    ? `${summary.avg_prompt_tok_s.toFixed(0)} tok/s`
                    : '—'}
                </div>
              </div>
              <div className="w-24 h-10 shrink-0">
                <MiniSparkline
                  values={prefillSparkValues}
                  color={palette.prefill}
                  gradientId="kpi-spark-prefill"
                />
              </div>
            </div>
          </article>

          {/* Tokens Processed */}
          <article className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
              <span>Tokens Processed</span>
              <Layers className="w-4 h-4" style={{ color: 'var(--accent-prompt)' }} />
            </div>
            <div className="flex items-end justify-between gap-3">
              <div>
                <div className="text-2xl font-bold font-mono tabular-nums text-[var(--text-primary)] leading-none">
                  {fmtInt(totalInTokens + totalOutTokens)}
                </div>
                <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)] mt-1.5">
                  {fmtInt(totalInTokens)} in · {fmtInt(totalOutTokens)} out (
                  {summary?.total_requests ?? 0})
                </div>
              </div>
              <div
                className="w-20 h-10 shrink-0 flex items-end justify-end gap-1"
                aria-hidden="true"
              >
                {volumeBars.length > 0 ? (
                  volumeBars.map((b, i) => (
                    <span
                      key={i}
                      className="w-1.5 rounded-t"
                      style={{
                        height: `${b.pct}%`,
                        backgroundColor: b.isCompletionHeavy
                          ? palette.completion
                          : palette.prompt,
                        opacity: 0.45 + (i / volumeBars.length) * 0.55,
                      }}
                    />
                  ))
                ) : (
                  <span className="text-[10px] text-[var(--text-muted)] font-mono">—</span>
                )}
              </div>
            </div>
          </article>

          {/* Live Slot */}
          <article className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
              <span>Live Slot</span>
              <span
                className={`w-2 h-2 rounded-full ${slotBusy ? 'ambient-dot' : ''}`}
                style={{
                  backgroundColor: slotBusy
                    ? 'var(--accent-decode)'
                    : 'var(--chart-axis)',
                }}
              />
            </div>
            <div className="flex items-end justify-between gap-3">
              <div>
                <div className="text-2xl font-bold text-[var(--text-primary)] leading-none">
                  {slotBusy ? 'Generating' : 'Idle'}
                </div>
                <div className="text-[11px] text-[var(--text-muted)] mt-1.5 font-mono tabular-nums">
                  {slotCtxMax > 0
                    ? `ctx ${fmtInt(slotCtxUsed)}/${fmtInt(slotCtxMax)} · dec ${fmtInt(slotDecoded)}`
                    : 'llama-server slots standby'}
                </div>
              </div>
              <div className="w-20 h-10 shrink-0" aria-hidden="true">
                <svg viewBox="0 0 96 40" className="w-full h-full overflow-visible">
                  {slotBusy ? (
                    <path
                      fill="none"
                      stroke={palette.decode}
                      strokeOpacity="0.8"
                      strokeWidth="1.6"
                      strokeLinecap="round"
                      d="M 2 24 L 12 24 L 18 12 L 24 30 L 30 16 L 36 24 L 48 24 L 54 10 L 60 28 L 66 18 L 72 24 L 82 24 L 88 14 L 94 22"
                    />
                  ) : (
                    <line
                      x1="2"
                      y1="22"
                      x2="94"
                      y2="22"
                      stroke="var(--chart-grid)"
                      strokeWidth="1.6"
                      strokeDasharray="3 3"
                    />
                  )}
                </svg>
              </div>
            </div>
          </article>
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
                color: palette.decode,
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
                color: palette.prefill,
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
                color: palette.prompt,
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
                color: palette.completion,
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
                color: palette.prefill,
                values: networkCharts.txValues,
              },
              {
                key: 'rx',
                label: 'RX Mbps',
                color: palette.decode,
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
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                Connected Machines
              </h2>
              <span className="inline-flex items-center px-2 py-0.5 rounded bg-[var(--bg-inset)] border border-[var(--border-strong)] font-mono tabular-nums text-xs text-[var(--text-primary)]">
                {nodes.length}
              </span>
            </div>
            <span className="text-xs font-mono text-[var(--text-muted)]">
              Sampled every 5s · rolling 1h window
            </span>
          </div>
          {nodes.length === 0 ? (
            <div className="bg-[var(--bg-card)] border border-dashed border-[var(--border-subtle)] rounded-xl p-6 text-center text-xs text-[var(--text-muted)]">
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

        {/* Recent Requests Log with Model Filter Pills & Dynamic Visual Summary Header */}
        <section className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl overflow-hidden flex flex-col">
          <div className="p-4 border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                Recent Requests Log
              </h2>
              <p className="text-xs font-mono text-[var(--text-muted)]">
                Persisted locally to .ilima/telemetry.jsonl
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {logModels.length > 0 && (
                <div
                  className="flex flex-wrap items-center gap-1.5"
                  role="group"
                  aria-label="Filter log by model"
                >
                  <button
                    type="button"
                    onClick={() => setSelectedLogModel('all')}
                    className="px-2.5 py-1 rounded border text-[11px] font-mono transition"
                    style={
                      selectedLogModel === 'all'
                        ? {
                            backgroundColor: 'var(--pill-active-bg)',
                            borderColor: 'var(--pill-active-border)',
                            color: 'var(--pill-active-text)',
                          }
                        : {
                            backgroundColor: 'var(--bg-inset)',
                            borderColor: 'var(--border-subtle)',
                            color: 'var(--text-muted)',
                          }
                    }
                  >
                    All ({requests.length})
                  </button>
                  {logModels.map(([model, count]) => (
                    <button
                      key={model}
                      type="button"
                      onClick={() => setSelectedLogModel(model)}
                      className="px-2.5 py-1 rounded border text-[11px] font-mono transition"
                      style={
                        selectedLogModel === model
                          ? {
                              backgroundColor: 'var(--pill-active-bg)',
                              borderColor: 'var(--pill-active-border)',
                              color: 'var(--pill-active-text)',
                            }
                          : {
                              backgroundColor: 'var(--bg-inset)',
                              borderColor: 'var(--border-subtle)',
                              color: 'var(--text-muted)',
                            }
                      }
                      title={model}
                    >
                      {shortModelLabel(model)} ({count})
                    </button>
                  ))}
                </div>
              )}
              <button
                onClick={handleClearHistory}
                disabled={requests.length === 0}
                className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-inset)] hover:bg-[var(--bg-elevated)] text-[var(--text-secondary)] disabled:opacity-40 transition"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear History
              </button>
            </div>
          </div>

          {/* Dynamic Visual Summary Header */}
          {filteredSummary.count > 0 && (
            <div className="bg-[var(--bg-inset)] border-b border-[var(--border-subtle)] px-4 py-3 grid grid-cols-1 xl:grid-cols-12 gap-4 items-center">
              <div className="xl:col-span-5 flex items-center gap-4">
                <div className="flex flex-col gap-0.5 shrink-0">
                  <div className="flex items-center gap-1.5">
                    <span
                      className="w-2 h-2 rounded-full ambient-dot"
                      style={{ backgroundColor: palette.decode }}
                    />
                    <span className="text-xs font-medium text-[var(--text-primary)]">
                      Performance Trend
                    </span>
                  </div>
                  <span className="text-[11px] font-mono tabular-nums text-[var(--text-muted)]">
                    {filteredSummary.count} req{filteredSummary.count === 1 ? '' : 's'} · Decode vs. Accept %
                  </span>
                  <div className="flex items-center gap-3 mt-1 text-[10px] font-mono">
                    <span className="inline-flex items-center gap-1" style={{ color: palette.decode }}>
                      <span className="w-2 h-0.5" style={{ backgroundColor: palette.decode }} />
                      Decode t/s
                    </span>
                    <span className="inline-flex items-center gap-1" style={{ color: palette.completion }}>
                      <span className="w-2 h-0.5" style={{ backgroundColor: palette.completion }} />
                      Accept %
                    </span>
                  </div>
                </div>
                <div className="flex-1 h-14 min-w-[140px]">
                  <DualTrendSparkline
                    primary={filteredSummary.decodeSeries}
                    secondary={filteredSummary.acceptSeries}
                    primaryColor={palette.decode}
                    secondaryColor={palette.completion}
                  />
                </div>
              </div>

              <div className="xl:col-span-7 grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg px-3 py-2 flex flex-col gap-0.5">
                  <span className="text-[10px] text-[var(--text-muted)]">Avg Decode</span>
                  <span
                    className="font-mono text-sm font-semibold tabular-nums"
                    style={{ color: palette.decode }}
                  >
                    {filteredSummary.avgDecode != null
                      ? `${filteredSummary.avgDecode.toFixed(1)} t/s`
                      : '—'}
                  </span>
                  <span className="text-[10px] font-mono tabular-nums text-[var(--text-muted)]">
                    Peak{' '}
                    {filteredSummary.peakDecode != null
                      ? `${filteredSummary.peakDecode.toFixed(1)} t/s`
                      : '—'}
                  </span>
                </div>

                <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg px-3 py-2 flex flex-col gap-0.5">
                  <span className="text-[10px] text-[var(--text-muted)]">Avg Prefill</span>
                  <span
                    className="font-mono text-sm font-semibold tabular-nums"
                    style={{ color: palette.prefill }}
                  >
                    {filteredSummary.avgPrefill != null
                      ? `${Math.round(filteredSummary.avgPrefill)} t/s`
                      : '—'}
                  </span>
                  <span className="text-[10px] font-mono tabular-nums text-[var(--text-muted)]">
                    Peak{' '}
                    {filteredSummary.peakPrefill != null
                      ? `${Math.round(filteredSummary.peakPrefill)} t/s`
                      : '—'}
                  </span>
                </div>

                <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg px-3 py-2 flex flex-col gap-0.5">
                  <span className="text-[10px] text-[var(--text-muted)]">Draft Accept</span>
                  <span
                    className="font-mono text-sm font-semibold tabular-nums"
                    style={{ color: palette.completion }}
                  >
                    {filteredSummary.avgAccept != null
                      ? `${filteredSummary.avgAccept.toFixed(1)}%`
                      : '—'}
                  </span>
                  <div
                    className="w-full h-1 rounded-full overflow-hidden mt-1"
                    style={{ backgroundColor: 'var(--track-bg)' }}
                  >
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.min(100, filteredSummary.avgAccept ?? 0)}%`,
                        backgroundColor: palette.completion,
                      }}
                    />
                  </div>
                </div>

                <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-lg px-3 py-2 flex flex-col gap-0.5">
                  <span className="text-[10px] text-[var(--text-muted)]">Window Volume</span>
                  <span className="font-mono text-sm font-semibold tabular-nums text-[var(--text-primary)]">
                    {(filteredSummary.totalTokens / 1000).toFixed(1)}k
                  </span>
                  <span className="text-[10px] font-mono tabular-nums text-[var(--text-muted)]">
                    Avg {filteredSummary.avgDuration.toFixed(1)}s / req
                  </span>
                </div>
              </div>
            </div>
          )}

          {filteredRequests.length === 0 ? (
            <div className="text-xs text-[var(--text-muted)] py-8 text-center">
              No requests logged yet.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="text-[var(--text-muted)] border-b border-[var(--border-subtle)] bg-[var(--bg-card)]">
                    <th className="py-2 px-4 font-medium">Time</th>
                    <th className="py-2 px-3 font-medium">Model</th>
                    <th className="py-2 px-3 font-medium">Drafter</th>
                    <th className="py-2 px-3 font-medium text-right">Prompt</th>
                    <th className="py-2 px-3 font-medium text-right">Out</th>
                    <th className="py-2 px-3 font-medium text-right">Prefill</th>
                    <th className="py-2 px-3 font-medium text-right">Decode</th>
                    <th className="py-2 px-3 font-medium text-right">Accept</th>
                    <th className="py-2 px-3 font-medium text-right">RTT</th>
                    <th className="py-2 px-4 font-medium text-right">Duration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] font-mono tabular-nums">
                  {[...filteredRequests]
                    .reverse()
                    .slice(0, 40)
                    .map((r, idx) => (
                      <tr
                        key={`${r.ts_ms}-${idx}`}
                        className="hover:bg-[var(--bg-hover)] transition-colors"
                      >
                        <td className="py-2 px-4 text-[var(--text-muted)] whitespace-nowrap">
                          {fmtTime(r.ts_ms)}
                        </td>
                        <td className="py-2 px-3 text-[var(--text-primary)] max-w-[220px] truncate">
                          {r.model}
                        </td>
                        <td className="py-2 px-3" style={{ color: palette.prompt }}>
                          {r.drafter || 'plain'}
                        </td>
                        <td className="py-2 px-3 text-right text-[var(--text-secondary)]">
                          {fmtInt(r.prompt_tokens)}
                        </td>
                        <td className="py-2 px-3 text-right text-[var(--text-secondary)]">
                          {fmtInt(r.completion_tokens)}
                        </td>
                        <td className="py-2 px-3 text-right" style={{ color: palette.prefill }}>
                          {r.prompt_tok_s != null
                            ? `${r.prompt_tok_s.toFixed(0)} t/s`
                            : '—'}
                        </td>
                        <td className="py-2 px-3 text-right" style={{ color: palette.decode }}>
                          {r.decode_tok_s != null
                            ? `${r.decode_tok_s.toFixed(1)} t/s`
                            : '—'}
                        </td>
                        <td className="py-2 px-3 text-right" style={{ color: palette.completion }}>
                          {r.draft_acceptance_pct != null
                            ? `${r.draft_acceptance_pct.toFixed(1)}%`
                            : '—'}
                        </td>
                        <td className="py-2 px-3 text-right text-[var(--text-muted)]">
                          {r.rpc_rtt_ms != null
                            ? `${r.rpc_rtt_ms.toFixed(2)}ms`
                            : '—'}
                        </td>
                        <td className="py-2 px-4 text-right text-[var(--text-muted)]">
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
        <footer className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
            <Terminal className="w-4 h-4 shrink-0" style={{ color: 'var(--primary)' }} />
            <span>Add a Windows Worker on your LAN:</span>
            <code
              className="bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-2 py-1 rounded font-mono"
              style={{ color: 'var(--accent-decode)' }}
            >
              {joinCmd}
            </code>
          </div>
          <button
            onClick={handleCopyJoin}
            className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-inset)] hover:bg-[var(--bg-elevated)] text-[var(--text-primary)] transition"
          >
            {copiedJoin ? (
              <>
                <Check className="w-3.5 h-3.5" style={{ color: 'var(--accent-decode)' }} />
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
