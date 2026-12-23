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
    <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col gap-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div
            className="p-2 rounded-lg border"
            style={
              isCoordinator
                ? {
                    backgroundColor: 'var(--badge-ok-bg)',
                    borderColor: 'var(--badge-ok-border)',
                    color: 'var(--badge-ok-text)',
                  }
                : {
                    backgroundColor: 'var(--badge-info-bg)',
                    borderColor: 'var(--badge-info-border)',
                    color: 'var(--badge-info-text)',
                  }
            }
          >
            <Server className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold text-sm text-[var(--text-primary)]">
                {latest.hostname || node.node_id}
              </span>
              <span
                className="text-[10px] font-medium px-2 py-0.5 rounded-full border"
                style={
                  isCoordinator
                    ? {
                        backgroundColor: 'var(--badge-ok-bg)',
                        borderColor: 'var(--badge-ok-border)',
                        color: 'var(--badge-ok-text)',
                      }
                    : {
                        backgroundColor: 'var(--badge-info-bg)',
                        borderColor: 'var(--badge-info-border)',
                        color: 'var(--badge-info-text)',
                      }
                }
              >
                {latest.role}
              </span>
            </div>
            <p className="text-xs text-[var(--text-muted)] mt-0.5">
              {latest.gpu_name || 'No GPU reported'}
              {latest.gpu_util_pct !== null &&
                latest.gpu_util_pct !== undefined && (
                  <span className="ml-2 font-mono tabular-nums opacity-85">
                    GPU Util {latest.gpu_util_pct.toFixed(0)}%
                  </span>
                )}
            </p>
          </div>
        </div>

        {hasSpill && (
          <span
            className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full border font-mono tabular-nums"
            style={
              severeSpill
                ? {
                    backgroundColor: 'var(--badge-err-bg)',
                    borderColor: 'var(--badge-err-border)',
                    color: 'var(--badge-err-text)',
                  }
                : {
                    backgroundColor: 'var(--badge-warn-bg)',
                    borderColor: 'var(--badge-warn-border)',
                    color: 'var(--badge-warn-text)',
                  }
            }
            title="Windows WDDM shared GPU memory spillover into system RAM"
          >
            <AlertTriangle className="w-3 h-3" />
            Shared Spill {latest.shared_vram_mb.toFixed(0)} MB
          </span>
        )}
      </div>

      {/* Live gauges */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="bg-[var(--bg-inset)] border border-[var(--border-subtle)] rounded-lg p-2.5">
          <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] mb-1.5">
            <span className="flex items-center gap-1">
              <HardDrive className="w-3 h-3" style={{ color: 'var(--accent-decode)' }} />
              VRAM
            </span>
            <span className="font-mono tabular-nums text-[var(--text-primary)]">
              {vramPct.toFixed(0)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full overflow-hidden" style={{ backgroundColor: 'var(--track-bg)' }}>
            <div
              className="h-full rounded-full transition-all duration-300"
              style={{
                width: `${vramPct}%`,
                backgroundColor: vramPct > 92 ? 'var(--accent-latency)' : 'var(--accent-decode)',
              }}
            />
          </div>
          <div className="text-[10px] font-mono tabular-nums text-[var(--text-muted)] mt-1">
            {fmtGb(latest.used_vram_mb)} / {fmtGb(latest.total_vram_mb)}
          </div>
        </div>

        <div className="bg-[var(--bg-inset)] border border-[var(--border-subtle)] rounded-lg p-2.5">
          <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] mb-1.5">
            <span className="flex items-center gap-1">
              <HardDrive className="w-3 h-3" style={{ color: 'var(--accent-prefill)' }} />
              System RAM
            </span>
            <span className="font-mono tabular-nums text-[var(--text-primary)]">
              {ramPct.toFixed(0)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full overflow-hidden" style={{ backgroundColor: 'var(--track-bg)' }}>
            <div
              className="h-full rounded-full transition-all duration-300"
              style={{ width: `${ramPct}%`, backgroundColor: 'var(--accent-prefill)' }}
            />
          </div>
          <div className="text-[10px] font-mono tabular-nums text-[var(--text-muted)] mt-1">
            {fmtGb(latest.used_ram_mb)} / {fmtGb(latest.total_ram_mb)}
          </div>
        </div>

        <div className="bg-[var(--bg-inset)] border border-[var(--border-subtle)] rounded-lg p-2.5">
          <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] mb-1.5">
            <span className="flex items-center gap-1">
              <Cpu className="w-3 h-3" style={{ color: 'var(--accent-completion)' }} />
              CPU
            </span>
            <span className="font-mono tabular-nums text-[var(--text-primary)]">
              {latest.cpu_usage_pct.toFixed(1)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full overflow-hidden" style={{ backgroundColor: 'var(--track-bg)' }}>
            <div
              className="h-full rounded-full transition-all duration-300"
              style={{
                width: `${Math.min(100, latest.cpu_usage_pct)}%`,
                backgroundColor: 'var(--accent-completion)',
              }}
            />
          </div>
          <div className="text-[10px] font-mono tabular-nums text-[var(--text-muted)] mt-1">
            {latest.cpu_cores} logical cores
          </div>
        </div>
      </div>

      {/* Network strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-[var(--bg-inset)] border border-[var(--border-subtle)] rounded-lg px-3 py-1.5 text-[11px]">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1 text-[var(--text-muted)]">
            <Network className="w-3.5 h-3.5" style={{ color: 'var(--accent-prefill)' }} />
            Network
          </span>
          <span className="font-mono tabular-nums" style={{ color: 'var(--accent-prefill)' }}>
            TX {(latest.net_tx_mbps ?? 0).toFixed(1)} Mbps
          </span>
          <span className="font-mono tabular-nums" style={{ color: 'var(--accent-decode)' }}>
            RX {(latest.net_rx_mbps ?? 0).toFixed(1)} Mbps
          </span>
        </div>
        {latest.rtt_ms != null && (
          <span
            className="font-mono tabular-nums px-2 py-0.5 rounded-full border text-[10px]"
            style={
              latest.rtt_ms < 2
                ? {
                    backgroundColor: 'var(--badge-ok-bg)',
                    borderColor: 'var(--badge-ok-border)',
                    color: 'var(--badge-ok-text)',
                  }
                : latest.rtt_ms <= 10
                  ? {
                      backgroundColor: 'var(--badge-warn-bg)',
                      borderColor: 'var(--badge-warn-border)',
                      color: 'var(--badge-warn-text)',
                    }
                  : {
                      backgroundColor: 'var(--badge-err-bg)',
                      borderColor: 'var(--badge-err-border)',
                      color: 'var(--badge-err-text)',
                    }
            }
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
            color: 'var(--accent-decode)',
            values: recent.map((s) =>
              s.total_vram_mb > 0 ? pct(s.used_vram_mb, s.total_vram_mb) : null
            ),
          },
          {
            key: 'ram',
            label: 'RAM %',
            color: 'var(--accent-prefill)',
            values: recent.map((s) =>
              s.total_ram_mb > 0 ? pct(s.used_ram_mb, s.total_ram_mb) : null
            ),
          },
          {
            key: 'cpu',
            label: 'CPU %',
            color: 'var(--accent-completion)',
            values: recent.map((s) => s.cpu_usage_pct),
          },
        ]}
      />
    </div>
  );
};
