"use client";

import type { Prediction } from "@/lib/api";

type Props = {
  prediction: Prediction;
};

function formatDecimal(value: number, digits: number): string {
  return value.toFixed(digits);
}

export default function VerdictPanel({ prediction }: Props) {
  const isPlanet = prediction.label === "PLANET";
  const probability = prediction.probabilities.ensemble;
  const accent = isPlanet ? "var(--amber)" : "var(--rust)";
  const pct = Math.min(Math.max(probability * 100, 0), 100);

  const localHalfPhase = Math.min(
    (4 * (prediction.duration_hours / 24)) / prediction.period_days,
    0.5,
  );

  const metadata: Array<[string, string]> = [
    ["Target", prediction.target],
    ["KOI", prediction.kepoi_name ?? "—"],
    ["Period", formatDecimal(prediction.period_days, 4) + " d"],
    ["Epoch", formatDecimal(prediction.t0_bkjd, 3) + " BKJD"],
    ["Duration", formatDecimal(prediction.duration_hours, 2) + " h"],
    ["Cadences", prediction.n_points.toLocaleString()],
    ["Local window", "±" + formatDecimal(localHalfPhase, 3) + " φ"],
  ];

  const models: Array<[string, number]> = [
    ["XGBoost", prediction.probabilities.xgboost],
    ["1D CNN", prediction.probabilities.cnn],
    ["Ensemble", prediction.probabilities.ensemble],
  ];

  return (
    <section aria-labelledby="verdict-heading" className="border border-rule bg-ink-1">
      <div className="flex items-baseline justify-between border-b border-rule px-5 py-3">
        <h2 id="verdict-heading" className="label label-strong">
          Classification
        </h2>
        <span className="label">Ensemble probability</span>
      </div>

      <div className="px-5 py-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p
              className={
                "font-serif text-[2.6rem] leading-none tracking-tight sm:text-[3rem] " +
                (isPlanet ? "text-amber" : "text-rust")
              }
            >
              {isPlanet ? "Planet" : "False positive"}
            </p>
            <p className="mt-3 font-mono text-[11px] uppercase tracking-label text-paper-faint">
              P(planet) = {formatDecimal(probability, 3)} · threshold 0.500
            </p>
          </div>
          <div className="text-right">
            <p className="label">Confidence</p>
            <p className="num mt-1 font-mono text-[2.1rem] leading-none text-paper">
              {formatDecimal(prediction.confidence, 3)}
            </p>
          </div>
        </div>

        <div
          className="relative mt-10 h-14"
          role="img"
          aria-label={
            "Probability of planet " + formatDecimal(probability, 3) + ", threshold 0.5"
          }
        >
          <div className="tick-rule absolute inset-x-0 top-7" aria-hidden="true" />
          <div
            className="absolute top-2 h-8 w-px"
            style={{ left: "50%", background: "var(--rule-strong)" }}
            aria-hidden="true"
          />
          <span
            className="label absolute top-10 -translate-x-1/2"
            style={{ left: "50%" }}
            aria-hidden="true"
          >
            θ
          </span>
          <div
            className="absolute top-0 -translate-x-1/2"
            style={{ left: pct + "%" }}
            aria-hidden="true"
          >
            <span className="num block text-center font-mono text-[11px] text-paper">
              {formatDecimal(probability, 3)}
            </span>
            <span
              className="mx-auto mt-1 block h-5 w-px"
              style={{ background: accent }}
            />
            <span
              className="mx-auto block h-1.5 w-1.5"
              style={{ background: accent }}
            />
          </div>
          <span className="label absolute bottom-0 left-0">0 — False positive</span>
          <span className="label absolute bottom-0 right-0">Planet — 1</span>
        </div>
      </div>

      <div className="border-t border-rule px-5 py-6">
        <h3 className="label label-strong">Model breakdown</h3>
        <dl className="mt-4 space-y-3">
          {models.map(([name, value]) => (
            <div key={name} className="grid grid-cols-[84px_1fr_52px] items-center gap-3">
              <dt className="font-mono text-[11px] uppercase tracking-label text-paper-dim">
                {name}
              </dt>
              <dd className="meter">
                <span style={{ width: value * 100 + "%", background: accent }} />
              </dd>
              <dd className="num text-right font-mono text-[11px] text-paper-dim">
                {formatDecimal(value, 3)}
              </dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="border-t border-rule px-5 py-6">
        <h3 className="label label-strong">Observation record</h3>
        <dl className="mt-4 space-y-2.5">
          {metadata.map(([term, value]) => (
            <div key={term} className="flex items-baseline gap-2">
              <dt className="label label-strong whitespace-nowrap">{term}</dt>
              <span className="leader flex-1" aria-hidden="true" />
              <dd className="num font-mono text-[12px] text-paper">{value}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}
