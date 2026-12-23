import React from 'react';
import { AlertTriangle, Cpu, HardDrive, Network, Server } from 'lucide-react';
import type { NodeTelemetry } from '../types';
import { TimeSeriesChart } from './TimeSeriesChart';

interface NodeTelemetryCardProps {
  node: NodeTelemetry;
}

const fmtGb = (mb: number) => `${(mb / 1024).toFixed(1)} GB`;

const fmtTime = (tsMs: number) => {
  const d = new Date(tsMs);
  return d.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
};

const pct = (used: number, total: number) =>
  total > 0 ? Math.min(100, Math.max(0, (used / total) * 100)) : 0;

export const NodeTelemetryCard: React.FC<NodeTelemetryCardProps> = ({ node }) => {
  const { latest, history } = node;
  const vramPct = pct(latest.used_vram_mb, latest.total_vram_mb);
  const ramPct = pct(latest.used_ram_mb, latest.total_ram_mb);
  const isCoordinator = latest.role === 'Coordinator';
  const hasSpill = latest.shared_vram_mb > 100;
  const severeSpill = latest.shared_vram_mb > 512;

  // Keep last 120 samples (~10 min at 5s interval) for crisp per-node chart
  const recent = history.slice(-120);
  const labels = recent.map((s) => fmtTime(s.ts_ms));

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 flex flex-col gap-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div
            className={`p-2 rounded-lg border ${
              isCoordinator
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                : 'bg-sky-500/10 border-sky-500/30 text-sky-400'
            }`}
          >
            <Server className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold text-sm text-slate-100">
                {latest.hostname || node.node_id}
              </span>
              <span
                className={`text-[10px] font-medium px-2 py-0.5 rounded-full border ${
                  isCoordinator
                    ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                    : 'bg-sky-500/10 border-sky-500/30 text-sky-300'
                }`}
              >
                {latest.role}
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              {latest.gpu_name || 'No GPU reported'}
              {latest.gpu_util_pct !== null &&
                latest.gpu_util_pct !== undefined && (
                  <span className="ml-2 text-slate-500">
                    GPU Util {latest.gpu_util_pct.toFixed(0)}%
                  </span>
                )}
            </p>
          </div>
        </div>

        {hasSpill && (
          <span
            className={`inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full border ${
              severeSpill
                ? 'bg-rose-500/15 border-rose-500/40 text-rose-300'
                : 'bg-amber-500/15 border-amber-500/40 text-amber-300'
            }`}
            title="Windows WDDM shared GPU memory spillover into system RAM"
          >
            <AlertTriangle className="w-3 h-3" />
            Shared Spill {latest.shared_vram_mb.toFixed(0)} MB
          </span>
        )}
      </div>

      {/* Live gauges */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="bg-slate-950/60 border border-slate-800/80 rounded-lg p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
            <span className="flex items-center gap-1">
              <HardDrive className="w-3 h-3 text-emerald-400" />
              VRAM
            </span>
            <span className="font-mono text-slate-200">
              {vramPct.toFixed(0)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                vramPct > 92 ? 'bg-rose-500' : 'bg-emerald-400'
              }`}
              style={{ width: `${vramPct}%` }}
            />
          </div>
          <div className="text-[10px] font-mono text-slate-500 mt-1">
            {fmtGb(latest.used_vram_mb)} / {fmtGb(latest.total_vram_mb)}
          </div>
        </div>

        <div className="bg-slate-950/60 border border-slate-800/80 rounded-lg p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
            <span className="flex items-center gap-1">
              <HardDrive className="w-3 h-3 text-sky-400" />
              System RAM
            </span>
            <span className="font-mono text-slate-200">
              {ramPct.toFixed(0)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-sky-400 transition-all duration-300"
              style={{ width: `${ramPct}%` }}
            />
          </div>
          <div className="text-[10px] font-mono text-slate-500 mt-1">
            {fmtGb(latest.used_ram_mb)} / {fmtGb(latest.total_ram_mb)}
          </div>
        </div>

        <div className="bg-slate-950/60 border border-slate-800/80 rounded-lg p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
            <span className="flex items-center gap-1">
              <Cpu className="w-3 h-3 text-amber-400" />
              CPU
            </span>
            <span className="font-mono text-slate-200">
              {latest.cpu_usage_pct.toFixed(1)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-amber-400 transition-all duration-300"
              style={{ width: `${Math.min(100, latest.cpu_usage_pct)}%` }}
            />
          </div>
          <div className="text-[10px] font-mono text-slate-500 mt-1">
            {latest.cpu_cores} logical cores
          </div>
        </div>
      </div>

      {/* Network strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-950/60 border border-slate-800/80 rounded-lg px-3 py-1.5 text-[11px]">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1 text-slate-400">
            <Network className="w-3.5 h-3.5 text-sky-400" />
            Network
          </span>
          <span className="font-mono text-sky-300">
            TX {(latest.net_tx_mbps ?? 0).toFixed(1)} Mbps
          </span>
          <span className="font-mono text-emerald-300">
            RX {(latest.net_rx_mbps ?? 0).toFixed(1)} Mbps
          </span>
        </div>
        {latest.rtt_ms != null && (
          <span
            className={`font-mono px-2 py-0.5 rounded-full border text-[10px] ${
              latest.rtt_ms < 2
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : latest.rtt_ms <= 10
                  ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                  : 'bg-rose-500/10 border-rose-500/30 text-rose-300'
            }`}
          >
            RTT {latest.rtt_ms.toFixed(2)} ms
          </span>
        )}
      </div>

      {/* Per-machine utilization chart */}
      <TimeSeriesChart
        title="Utilization History"
        subtitle={`Last ${recent.length} samples (~${Math.round((recent.length * 5) / 60)} min)`}
        labels={labels}
        unit="%"
        height={155}
        maxYOverride={100}
        series={[
          {
            key: 'vram',
            label: 'VRAM %',
            color: '#34d399',
            values: recent.map((s) =>
              s.total_vram_mb > 0 ? pct(s.used_vram_mb, s.total_vram_mb) : null
            ),
          },
          {
            key: 'ram',
            label: 'RAM %',
            color: '#38bdf8',
            values: recent.map((s) =>
              s.total_ram_mb > 0 ? pct(s.used_ram_mb, s.total_ram_mb) : null
            ),
          },
          {
            key: 'cpu',
            label: 'CPU %',
            color: '#fbbf24',
            values: recent.map((s) => s.cpu_usage_pct),
          },
        ]}
      />
    </div>
  );
};
