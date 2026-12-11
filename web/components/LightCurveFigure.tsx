"use client";

import { useMemo, useState } from "react";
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
import type { CurvePoint } from "@/lib/api";

type Props = {
  rawCurve: CurvePoint[];
  foldedCurve: CurvePoint[];
  durationHours: number;
  periodDays: number;
};

type View = "folded" | "raw";

const AXIS_STROKE = "#2b2f36";
const TICK_STYLE = {
  fill: "#8b8f98",
  fontSize: 10,
  fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
};

export default function LightCurveFigure({ rawCurve, foldedCurve, durationHours, periodDays }: Props) {
  const [view, setView] = useState<View>("folded");

  const series = view === "folded" ? foldedCurve : rawCurve;

  const yDomain = useMemo<[number, number]>(() => {
    if (series.length === 0) {
      return [0.99, 1.01];
    }
    const values = series.map((point) => point.flux);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const pad = Math.max((max - min) * 0.12, 0.0003);
    return [Number((min - pad).toFixed(6)), Number((max + pad).toFixed(6))];
  }, [series]);

  const localHalfPhase = Math.min((4 * (durationHours / 24)) / periodDays, 0.5);

  return (
    <figure className="mt-8 border border-rule bg-ink-1">
      <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-rule px-5 py-3">
        <figcaption className="label label-strong">
          Fig. 1 — {view === "folded" ? "Phase-folded flux" : "Normalised flux"}
        </figcaption>
        <div className="flex gap-5">
          <button
            type="button"
            onClick={() => setView("folded")}
            className={
              "border-b pb-1 font-mono text-[10px] uppercase tracking-label transition-colors " +
              (view === "folded"
                ? "border-amber text-paper"
                : "border-transparent text-paper-faint hover:text-paper-dim")
            }
          >
            Folded
          </button>
          <button
            type="button"
            onClick={() => setView("raw")}
            className={
              "border-b pb-1 font-mono text-[10px] uppercase tracking-label transition-colors " +
              (view === "raw"
                ? "border-amber text-paper"
                : "border-transparent text-paper-faint hover:text-paper-dim")
            }
          >
            Raw
          </button>
        </div>
      </div>

      <div className="h-[300px] px-2 py-5 sm:h-[340px] sm:px-3">
        {series.length === 0 ? (
          <div className="flex h-full items-center justify-center">
            <span className="label">No points returned</span>
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={series} margin={{ top: 8, right: 14, bottom: 22, left: 4 }}>
              <CartesianGrid vertical={false} stroke="#1c2026" />
              <XAxis
                dataKey="x"
                type="number"
                domain={["dataMin", "dataMax"]}
                tickFormatter={(value: number) =>
                  view === "folded" ? value.toFixed(2) : value.toFixed(0)
                }
                stroke={AXIS_STROKE}
                tick={TICK_STYLE}
                tickLine={{ stroke: AXIS_STROKE }}
                axisLine={{ stroke: AXIS_STROKE }}
                label={{
                  value: view === "folded" ? "orbital phase" : "days since first cadence",
                  position: "insideBottom",
                  offset: -14,
                  fill: "#6e6a63",
                  fontSize: 10,
                  fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                }}
              />
              <YAxis
                domain={yDomain}
                width={62}
                tickFormatter={(value: number) => value.toFixed(4)}
                stroke={AXIS_STROKE}
                tick={TICK_STYLE}
                tickLine={{ stroke: AXIS_STROKE }}
                axisLine={{ stroke: AXIS_STROKE }}
              />
              <Tooltip
                cursor={{ stroke: "#3a3f47", strokeWidth: 1 }}
                contentStyle={{
                  background: "#0b0c0e",
                  border: "1px solid #343941",
                  borderRadius: 0,
                  fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                  fontSize: 11,
                  color: "#e8e4db",
                }}
                labelStyle={{ color: "#6e6a63" }}
                formatter={(value: number | string) => [Number(value).toFixed(5), "flux"]}
                labelFormatter={(value: number | string) =>
                  (view === "folded" ? "phase " : "day ") + Number(value).toFixed(4)
                }
              />
              {view === "folded" ? (
                <>
                  <ReferenceArea
                    x1={-localHalfPhase}
                    x2={localHalfPhase}
                    fill="#dfa458"
                    fillOpacity={0.06}
                    stroke="none"
                  />
                  <ReferenceLine x={0} stroke="#a97b3f" strokeDasharray="3 3" />
                </>
              ) : null}
              <ReferenceLine y={1} stroke="#343941" strokeDasharray="2 4" />
              <Line
                type="linear"
                dataKey="flux"
                stroke={view === "folded" ? "#dfa458" : "#8fb3c4"}
                strokeWidth={1.3}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      <div className="border-t border-rule px-5 py-3">
        <p className="text-[11px] leading-relaxed text-paper-faint">
          {view === "folded"
            ? "Median-binned in 400 phase bins; shaded band marks the local window the CNN inspects (±4 transit durations). Dashed line is the out-of-transit baseline."
            : "Downsampled to 400 cadences by uniform stride; flux normalised to the out-of-transit median."}
        </p>
      </div>
    </figure>
  );
}
