import React, { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { PerFrameMetric } from "../api/types";
import { computeRobustScaleSd, isOutlierFrame } from "./MetricsTable";

interface ScaleChartProps {
  perFrame: PerFrameMetric[];
  globalScale: number;
  relUncertainty: number;
  selectedFrameName?: string | null;
  onSelectFrame: (frameName: string) => void;
}

interface ChartDatum {
  frame: string;
  label: string;
  s_i: number;
  inlierPct: number;
  nPoints: number;
  isOutlier: boolean;
}

export const ScaleChart: React.FC<ScaleChartProps> = ({
  perFrame,
  globalScale,
  relUncertainty,
  selectedFrameName,
  onSelectFrame,
}) => {
  const robustSd = useMemo(
    () => computeRobustScaleSd(perFrame, globalScale, relUncertainty),
    [perFrame, globalScale, relUncertainty],
  );

  const data = useMemo<ChartDatum[]>(() => {
    return perFrame
      .filter((r) => typeof r.s_i === "number" && Number.isFinite(r.s_i))
      .map((r) => ({
        frame: r.frame,
        label: r.frame.replace(/\.[^.]+$/, ""),
        s_i: r.s_i as number,
        inlierPct: Math.round((r.inlier_ratio ?? 0) * 100),
        nPoints: r.n_points,
        isOutlier: isOutlierFrame(r, globalScale, robustSd),
      }));
  }, [perFrame, globalScale, robustSd]);

  if (data.length === 0) {
    return (
      <div className="empty-state" role="status">
        No per-frame scale estimates are available to plot.
      </div>
    );
  }

  const bandLo = Math.max(0, globalScale * (1 - relUncertainty));
  const bandHi = globalScale * (1 + relUncertainty);

  const allValues = [...data.map((d) => d.s_i), bandLo, bandHi, globalScale];
  const minVal = Math.min(...allValues);
  const maxVal = Math.max(...allValues);
  const pad = Math.max((maxVal - minVal) * 0.15, globalScale * 0.05);

  return (
    <div className="scale-chart-card">
      <div className="scale-chart-head">
        <div>
          <h3>Per-Frame Scale s<sub>i</sub> vs Global Scale s*</h3>
          <p className="muted" style={{ margin: "4px 0 0", fontSize: "0.84rem" }}>
            Shaded band shows s* &plusmn; {(relUncertainty * 100).toFixed(1)}% (&sigma;<sub>s</sub>). Click any point to jump to that frame in the Depth tab.
          </p>
        </div>
        <div className="scale-legend">
          <span className="legend-item">
            <span className="legend-dot legend-dot--si" /> s<sub>i</sub>
          </span>
          <span className="legend-item">
            <span className="legend-dot legend-dot--outlier" /> Outlier
          </span>
          <span className="legend-item">
            <span className="legend-dot legend-dot--sstar" /> s* ({globalScale.toFixed(4)})
          </span>
        </div>
      </div>

      <div className="scale-chart-wrap" data-testid="scale-chart-wrap">
        <ResponsiveContainer width="100%" height={290}>
          <LineChart
            data={data}
            margin={{ top: 14, right: 20, bottom: 8, left: 6 }}
            onClick={(state) => {
              const idx =
                typeof state?.activeTooltipIndex === "number"
                  ? state.activeTooltipIndex
                  : -1;
              if (idx >= 0 && data[idx]) {
                onSelectFrame(data[idx].frame);
              }
            }}
          >
            <CartesianGrid stroke="#26334d" strokeDasharray="3 3" />
            <XAxis
              dataKey="label"
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              interval="preserveStartEnd"
            />
            <YAxis
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              domain={[Math.max(0, minVal - pad), maxVal + pad]}
              tickFormatter={(v: number) => v.toFixed(3)}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                borderRadius: "8px",
                color: "#f1f5f9",
                fontSize: "12px",
              }}
              formatter={(value: unknown) => [Number(value).toFixed(5), "s_i"]}
              labelFormatter={(label: unknown, payload) => {
                const datum = payload?.[0]?.payload as ChartDatum | undefined;
                if (!datum) return String(label);
                return `${datum.frame} (${datum.inlierPct}% inliers, ${datum.nPoints} pts)`;
              }}
            />
            <ReferenceArea
              y1={bandLo}
              y2={bandHi}
              fill="#34d399"
              fillOpacity={0.14}
              strokeOpacity={0}
            />
            <ReferenceLine
              y={globalScale}
              stroke="#34d399"
              strokeDasharray="6 4"
              strokeWidth={2}
            />
            <Line
              type="monotone"
              dataKey="s_i"
              stroke="#38bdf8"
              strokeWidth={2}
              isAnimationActive={false}
              dot={(props) => {
                const { cx, cy, payload } = props as {
                  cx?: number;
                  cy?: number;
                  payload?: ChartDatum;
                };
                if (cx === undefined || cy === undefined || !payload) return <g />;
                const isSelected = selectedFrameName === payload.frame;
                const fill = payload.isOutlier ? "#f87171" : "#38bdf8";
                return (
                  <circle
                    key={`dot-${payload.frame}`}
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 7 : payload.isOutlier ? 5 : 4}
                    fill={fill}
                    stroke={isSelected ? "#ffffff" : "#0b1120"}
                    strokeWidth={isSelected ? 2 : 1.5}
                    style={{ cursor: "pointer" }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectFrame(payload.frame);
                    }}
                  />
                );
              }}
              activeDot={{
                r: 7,
                fill: "#ffffff",
                stroke: "#38bdf8",
                strokeWidth: 2,
                cursor: "pointer",
                onClick: (_evt: unknown, payload: unknown) => {
                  const p = (payload as { payload?: ChartDatum } | undefined)?.payload;
                  if (p?.frame) {
                    onSelectFrame(p.frame);
                  }
                },
              }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
