import React, { useMemo, useState } from 'react';

export interface SeriesConfig {
  key: string;
  label: string;
  color: string;
  values: Array<number | null>;
}

interface TimeSeriesChartProps {
  title: string;
  subtitle?: string;
  labels: string[];
  series: SeriesConfig[];
  unit?: string;
  height?: number;
  maxYOverride?: number;
  emptyMessage?: string;
}

export const TimeSeriesChart: React.FC<TimeSeriesChartProps> = ({
  title,
  subtitle,
  labels,
  series,
  unit = '',
  height = 200,
  maxYOverride,
  emptyMessage = 'Waiting for samples…',
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 640;
  const padLeft = 48;
  const padRight = 16;
  const padTop = 14;
  const padBottom = 26;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const { maxY, hasData } = useMemo(() => {
    let peak = 0;
    let found = false;
    for (const s of series) {
      for (const v of s.values) {
        if (typeof v === 'number' && Number.isFinite(v)) {
          found = true;
          if (v > peak) peak = v;
        }
      }
    }
    const resolvedMax =
      maxYOverride !== undefined
        ? maxYOverride
        : peak <= 0
          ? 10
          : peak * 1.12;
    return { maxY: resolvedMax, hasData: found };
  }, [series, maxYOverride]);

  const count = labels.length;
  const xAt = (i: number) =>
    count <= 1 ? padLeft + innerW / 2 : padLeft + (i / (count - 1)) * innerW;
  const yAt = (v: number) => {
    const clamped = Math.max(0, Math.min(maxY, v));
    return padTop + innerH - (clamped / maxY) * innerH;
  };

  const buildPath = (values: Array<number | null>) => {
    let d = '';
    let started = false;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = xAt(i).toFixed(1);
      const y = yAt(v).toFixed(1);
      d += started ? ` L ${x} ${y}` : `M ${x} ${y}`;
      started = true;
    }
    return d;
  };

  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const formatVal = (v: number) => {
    if (maxY >= 1000) return `${(v / 1000).toFixed(1)}k`;
    if (maxY >= 10) return `${Math.round(v)}`;
    return v.toFixed(1);
  };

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
                className="w-2.5 h-2.5 rounded-full inline-block"
                style={{ backgroundColor: s.color }}
              />
              {s.label}
            </span>
          ))}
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
            {/* Horizontal grid lines & Y-axis ticks */}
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
                    {formatVal(val)}
                    {t === 1 ? unit : ''}
                  </text>
                </g>
              );
            })}

            {/* Series paths */}
            {series.map((s) => {
              const d = buildPath(s.values);
              if (!d) return null;
              return (
                <path
                  key={s.key}
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              );
            })}

            {/* Points when few samples exist */}
            {count <= 40 &&
              series.map((s) =>
                s.values.map((v, i) =>
                  typeof v === 'number' && Number.isFinite(v) ? (
                    <circle
                      key={`${s.key}-${i}`}
                      cx={xAt(i)}
                      cy={yAt(v)}
                      r={hoverIdx === i ? 4 : 2.5}
                      fill={s.color}
                    />
                  ) : null
                )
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

            {/* X-axis edge labels */}
            {count > 0 && (
              <>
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
              </>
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
                const v = s.values[hoverIdx];
                if (typeof v !== 'number' || !Number.isFinite(v)) return null;
                return (
                  <div
                    key={s.key}
                    className="flex items-center justify-between gap-3 whitespace-nowrap"
                  >
                    <span className="flex items-center gap-1.5 text-[var(--text-secondary)]">
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{ backgroundColor: s.color }}
                      />
                      {s.label}
                    </span>
                    <span className="font-mono tabular-nums text-[var(--text-primary)]">
                      {v.toFixed(v >= 100 ? 0 : 1)}
                      {unit}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
