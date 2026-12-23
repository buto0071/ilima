import React, { useMemo, useState } from 'react';

export interface StackedSeriesConfig {
  key: string;
  label: string;
  color: string;
  fillColor: string;
  values: number[];
}

interface StackedAreaChartProps {
  title: string;
  subtitle?: string;
  labels: string[];
  series: StackedSeriesConfig[];
  unit?: string;
  height?: number;
  capacityLine?: {
    value: number;
    label: string;
  };
  emptyMessage?: string;
}

export const StackedAreaChart: React.FC<StackedAreaChartProps> = ({
  title,
  subtitle,
  labels,
  series,
  unit = '',
  height = 230,
  capacityLine,
  emptyMessage = 'Waiting for VRAM telemetry samples…',
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 960;
  const padLeft = 56;
  const padRight = 18;
  const padTop = 18;
  const padBottom = 26;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;
  const count = labels.length;

  const { cumulative, maxY, hasData } = useMemo(() => {
    const cum: number[][] = [];
    let peak = capacityLine?.value ?? 0;
    let found = false;

    for (let sIdx = 0; sIdx < series.length; sIdx++) {
      const layer: number[] = [];
      for (let i = 0; i < count; i++) {
        const val = Math.max(0, series[sIdx].values[i] ?? 0);
        if (val > 0) found = true;
        const prev = sIdx > 0 ? cum[sIdx - 1][i] : 0;
        const sum = prev + val;
        if (sum > peak) peak = sum;
        layer.push(sum);
      }
      cum.push(layer);
    }

    const resolvedMax = peak <= 0 ? 10 : peak * 1.1;
    return { cumulative: cum, maxY: resolvedMax, hasData: found };
  }, [series, count, capacityLine]);

  const xAt = (i: number) =>
    count <= 1 ? padLeft + innerW / 2 : padLeft + (i / (count - 1)) * innerW;
  const yAt = (v: number) => {
    const clamped = Math.max(0, Math.min(maxY, v));
    return padTop + innerH - (clamped / maxY) * innerH;
  };

  const buildAreaPath = (sIdx: number) => {
    if (count === 0) return '';
    const top = cumulative[sIdx];
    const bottom = sIdx > 0 ? cumulative[sIdx - 1] : null;
    if (count === 1) {
      const yTop = yAt(top[0]).toFixed(1);
      const yBot = yAt(bottom ? bottom[0] : 0).toFixed(1);
      const xL = padLeft.toFixed(1);
      const xR = (padLeft + innerW).toFixed(1);
      return `M ${xL} ${yTop} L ${xR} ${yTop} L ${xR} ${yBot} L ${xL} ${yBot} Z`;
    }

    let d = `M ${xAt(0).toFixed(1)} ${yAt(top[0]).toFixed(1)}`;
    for (let i = 1; i < count; i++) {
      d += ` L ${xAt(i).toFixed(1)} ${yAt(top[i]).toFixed(1)}`;
    }
    for (let i = count - 1; i >= 0; i--) {
      const base = bottom ? bottom[i] : 0;
      d += ` L ${xAt(i).toFixed(1)} ${yAt(base).toFixed(1)}`;
    }
    return `${d} Z`;
  };

  const buildLinePath = (sIdx: number) => {
    if (count === 0) return '';
    const top = cumulative[sIdx];
    if (count === 1) {
      const yTop = yAt(top[0]).toFixed(1);
      return `M ${padLeft.toFixed(1)} ${yTop} L ${(padLeft + innerW).toFixed(1)} ${yTop}`;
    }
    let d = `M ${xAt(0).toFixed(1)} ${yAt(top[0]).toFixed(1)}`;
    for (let i = 1; i < count; i++) {
      d += ` L ${xAt(i).toFixed(1)} ${yAt(top[i]).toFixed(1)}`;
    }
    return d;
  };

  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (count === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(padLeft, Math.min(width - padRight, relX));
    const idx =
      count <= 1
        ? 0
        : Math.round(((clamped - padLeft) / innerW) * (count - 1));
    setHoverIdx(Math.max(0, Math.min(count - 1, idx)));
  };

  const hoverTotal =
    hoverIdx !== null && cumulative.length > 0
      ? cumulative[cumulative.length - 1][hoverIdx] ?? 0
      : 0;

  return (
    <div className="bg-[var(--bg-card)] border border-[var(--border-subtle)] rounded-xl p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">{title}</h3>
          {subtitle && (
            <p className="text-xs text-[var(--text-muted)] mt-0.5">{subtitle}</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {series.map((s) => (
            <span
              key={s.key}
              className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)]"
            >
              <span
                className="w-2.5 h-2.5 rounded-sm inline-block border"
                style={{
                  backgroundColor: s.fillColor,
                  borderColor: s.color,
                }}
              />
              {s.label}
            </span>
          ))}
          {capacityLine && (
            <span className="flex items-center gap-1.5 text-xs text-[var(--text-muted)]">
              <span
                className="w-3 border-t border-dashed inline-block"
                style={{ borderColor: 'var(--chart-capacity)' }}
              />
              {capacityLine.label} ({capacityLine.value.toFixed(1)}
              {unit})
            </span>
          )}
        </div>
      </div>

      {!hasData || count === 0 ? (
        <div
          className="flex items-center justify-center rounded-lg border border-dashed border-[var(--border-subtle)] text-xs text-[var(--text-muted)]"
          style={{ height }}
        >
          {emptyMessage}
        </div>
      ) : (
        <div className="relative">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto overflow-visible select-none"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Horizontal grid lines */}
            {ticks.map((t) => {
              const val = maxY * t;
              const y = yAt(val);
              return (
                <g key={t}>
                  <line
                    x1={padLeft}
                    y1={y}
                    x2={width - padRight}
                    y2={y}
                    stroke="var(--chart-grid)"
                    strokeDasharray={t === 0 ? undefined : '3 3'}
                    strokeWidth={1}
                  />
                  <text
                    x={padLeft - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="var(--chart-axis)"
                    className="text-[10px] font-mono"
                  >
                    {val.toFixed(maxY >= 10 ? 0 : 1)}
                    {t === 1 ? unit : ''}
                  </text>
                </g>
              );
            })}

            {/* Stacked area fills */}
            {series.map((s, sIdx) => (
              <path
                key={`area-${s.key}`}
                d={buildAreaPath(sIdx)}
                fill={s.fillColor}
              />
            ))}

            {/* Top edge strokes */}
            {series.map((s, sIdx) => (
              <path
                key={`line-${s.key}`}
                d={buildLinePath(sIdx)}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            ))}

            {/* Combined VRAM capacity line */}
            {capacityLine && capacityLine.value > 0 && (
              <line
                x1={padLeft}
                y1={yAt(capacityLine.value)}
                x2={width - padRight}
                y2={yAt(capacityLine.value)}
                stroke="var(--chart-capacity)"
                strokeDasharray="6 4"
                strokeWidth={1.25}
              />
            )}

            {/* Hover crosshair */}
            {hoverIdx !== null && (
              <line
                x1={xAt(hoverIdx)}
                y1={padTop}
                x2={xAt(hoverIdx)}
                y2={padTop + innerH}
                stroke="var(--chart-crosshair)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
            )}

            {/* X-axis labels */}
            <text
              x={padLeft}
              y={height - 6}
              textAnchor="start"
              fill="var(--chart-axis)"
              className="text-[10px] font-mono"
            >
              {labels[0]}
            </text>
            {count > 2 && (
              <text
                x={padLeft + innerW / 2}
                y={height - 6}
                textAnchor="middle"
                fill="var(--chart-axis)"
                className="text-[10px] font-mono"
              >
                {labels[Math.floor(count / 2)]}
              </text>
            )}
            {count > 1 && (
              <text
                x={width - padRight}
                y={height - 6}
                textAnchor="end"
                fill="var(--chart-axis)"
                className="text-[10px] font-mono"
              >
                {labels[count - 1]}
              </text>
            )}
          </svg>

          {hoverIdx !== null && (
            <div
              className="pointer-events-none absolute top-2 z-10 rounded-lg border px-2.5 py-1.5 text-xs shadow-lg"
              style={{
                backgroundColor: 'var(--chart-tooltip-bg)',
                borderColor: 'var(--chart-tooltip-border)',
                color: 'var(--chart-tooltip-text)',
                left:
                  hoverIdx > count / 2
                    ? undefined
                    : `calc(${((xAt(hoverIdx) / width) * 100).toFixed(1)}% + 8px)`,
                right:
                  hoverIdx > count / 2
                    ? `calc(${(((width - xAt(hoverIdx)) / width) * 100).toFixed(1)}% + 8px)`
                    : undefined,
              }}
            >
              <div className="text-[10px] font-medium text-[var(--text-muted)] mb-1">
                {labels[hoverIdx]}
              </div>
              {series.map((s) => {
                const v = s.values[hoverIdx] ?? 0;
                const share = hoverTotal > 0 ? (v / hoverTotal) * 100 : 0;
                return (
                  <div
                    key={s.key}
                    className="flex items-center justify-between gap-3 whitespace-nowrap"
                  >
                    <span className="flex items-center gap-1.5 text-[var(--text-secondary)]">
                      <span
                        className="w-2 h-2 rounded-sm"
                        style={{ backgroundColor: s.color }}
                      />
                      {s.label}
                    </span>
                    <span className="font-mono tabular-nums text-[var(--text-primary)]">
                      {v.toFixed(1)}
                      {unit}{' '}
                      <span className="text-[var(--text-muted)]">
                        ({share.toFixed(0)}%)
                      </span>
                    </span>
                  </div>
                );
              })}
              <div className="border-t border-[var(--border-subtle)] mt-1 pt-1 flex items-center justify-between gap-3 font-mono tabular-nums text-[var(--text-primary)]">
                <span>Total</span>
                <span>
                  {hoverTotal.toFixed(1)}
                  {unit}
                </span>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
