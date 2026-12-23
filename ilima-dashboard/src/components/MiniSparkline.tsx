import React from 'react';

interface MiniSparklineProps {
  values: number[];
  color: string;
  gradientId: string;
  width?: number;
  height?: number;
  showArea?: boolean;
}

function buildNormalizedPath(
  values: number[],
  width: number,
  height: number,
  padY: number
): { line: string; area: string; last: { x: number; y: number } } | null {
  if (values.length === 0) return null;
  if (values.length === 1) {
    const midY = (height / 2).toFixed(1);
    return {
      line: `M 0 ${midY} L ${width} ${midY}`,
      area: `M 0 ${midY} L ${width} ${midY} L ${width} ${height} L 0 ${height} Z`,
      last: { x: width, y: height / 2 },
    };
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const stepX = width / (values.length - 1);
  const pts = values.map((v, i) => ({
    x: Number((i * stepX).toFixed(1)),
    y: Number((height - padY - ((v - min) / span) * (height - padY * 2)).toFixed(1)),
  }));
  const line = pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`)
    .join(' ');
  const last = pts[pts.length - 1];
  const area = `${line} L ${last.x} ${height} L 0 ${height} Z`;
  return { line, area, last };
}

export const MiniSparkline: React.FC<MiniSparklineProps> = ({
  values,
  color,
  gradientId,
  width = 108,
  height = 44,
  showArea = true,
}) => {
  const path = buildNormalizedPath(values, width - 4, height, 5);
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-full overflow-visible"
      aria-hidden="true"
    >
      {showArea && (
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.28" />
            <stop offset="100%" stopColor={color} stopOpacity="0" />
          </linearGradient>
        </defs>
      )}
      {path ? (
        <>
          {showArea && <path d={path.area} fill={`url(#${gradientId})`} />}
          <path
            d={path.line}
            fill="none"
            stroke={color}
            strokeWidth={1.75}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx={path.last.x} cy={path.last.y} r={2.6} fill={color} />
        </>
      ) : (
        <line
          x1={0}
          y1={height / 2}
          x2={width - 4}
          y2={height / 2}
          stroke="var(--chart-grid)"
          strokeWidth={1.5}
          strokeDasharray="3 3"
        />
      )}
    </svg>
  );
};

interface DualTrendSparklineProps {
  primary: number[];
  secondary: number[];
  primaryColor: string;
  secondaryColor: string;
  width?: number;
  height?: number;
}

export const DualTrendSparkline: React.FC<DualTrendSparklineProps> = ({
  primary,
  secondary,
  primaryColor,
  secondaryColor,
  width = 260,
  height = 56,
}) => {
  const p = buildNormalizedPath(primary, width, height, 6);
  const s = buildNormalizedPath(secondary, width, height, 6);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-full overflow-visible"
      role="img"
      aria-label="Rolling decode speed and draft acceptance trend"
    >
      <defs>
        <linearGradient id="dual-summary-decode-grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={primaryColor} stopOpacity="0.24" />
          <stop offset="100%" stopColor={primaryColor} stopOpacity="0" />
        </linearGradient>
      </defs>
      <line
        x1={0}
        y1={height / 2}
        x2={width}
        y2={height / 2}
        stroke="var(--chart-grid)"
        strokeWidth={1}
        strokeDasharray="3 3"
      />
      {p && (
        <>
          <path d={p.area} fill="url(#dual-summary-decode-grad)" />
          <path
            d={p.line}
            fill="none"
            stroke={primaryColor}
            strokeWidth={1.8}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </>
      )}
      {s && (
        <path
          d={s.line}
          fill="none"
          stroke={secondaryColor}
          strokeWidth={1.4}
          strokeDasharray="3 2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
    </svg>
  );
};
