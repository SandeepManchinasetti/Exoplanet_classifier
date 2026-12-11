"use client";

import { useState } from "react";
import LightCurveFigure from "@/components/LightCurveFigure";
import Masthead from "@/components/Masthead";
import MethodSection from "@/components/MethodSection";
import ObservationForm from "@/components/ObservationForm";
import VerdictPanel from "@/components/VerdictPanel";
import { predictByKepid, predictByUpload, type Prediction } from "@/lib/api";

export default function HomePage() {
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(request: () => Promise<Prediction>) {
    setLoading(true);
    setError(null);
    try {
      setPrediction(await request());
    } catch (cause) {
      setPrediction(null);
      setError(cause instanceof Error ? cause.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <Masthead />

      <main className="mx-auto w-full max-w-[1180px] px-5 pb-24 pt-10 sm:px-8">
        <div className="grid gap-12 lg:grid-cols-[minmax(320px,392px)_minmax(0,1fr)] lg:gap-16">
          <div>
            <ObservationForm
              loading={loading}
              onSubmitKepid={(kepid) => run(() => predictByKepid(kepid))}
              onSubmitUpload={(file, periodDays) => run(() => predictByUpload(file, periodDays))}
            />
            <p className="mt-8 max-w-sm border-t border-rule pt-4 text-[11px] leading-relaxed text-paper-faint">
              Research demonstration, not a discovery claim. Predictions use catalog context for
              KIC lookups; uploaded curves are scored without stellar parameters or vetting flags,
              so they are the harder case.
            </p>
          </div>

          <div aria-live="polite" aria-busy={loading}>
            {error ? <ErrorPanel message={error} /> : null}
            {loading ? <LoadingPanel /> : null}
            {!loading && prediction ? (
              <>
                <VerdictPanel prediction={prediction} />
                <LightCurveFigure
                  rawCurve={prediction.raw_curve}
                  foldedCurve={prediction.folded_curve}
                  durationHours={prediction.duration_hours}
                  periodDays={prediction.period_days}
                />
              </>
            ) : null}
            {!loading && !prediction && !error ? <IdlePanel /> : null}
          </div>
        </div>

        <MethodSection />
      </main>

      <footer className="border-t border-rule">
        <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-3 px-5 py-7 sm:flex-row sm:items-center sm:justify-between sm:px-8">
          <p className="label">Data — NASA Exoplanet Archive · MAST</p>
          <p className="label">Light curves via lightkurve · XGBoost + 1D CNN, CPU-only</p>
          <p className="label">Code — MIT</p>
        </div>
      </footer>
    </>
  );
}

function IdlePanel() {
  return (
    <div className="border border-rule bg-ink-1">
      <div className="flex items-baseline justify-between border-b border-rule px-5 py-3">
        <span className="label label-strong">Fig. 1 — Awaiting observation</span>
        <span className="label">No data</span>
      </div>
      <div className="relative h-[320px] overflow-hidden px-5">
        <div className="absolute inset-x-5 top-1/2 h-px bg-rule-strong" aria-hidden="true" />
        <div
          className="absolute inset-x-5 top-1/2 h-2"
          style={{
            backgroundImage:
              "repeating-linear-gradient(90deg, #23262c 0, #23262c 1px, transparent 1px, transparent 22px)",
          }}
          aria-hidden="true"
        />
        <div className="relative flex h-full flex-col items-center justify-center bg-ink-1 px-8 text-center">
          <p className="font-serif text-xl text-paper-dim">Nothing on the table</p>
          <p className="mt-2 max-w-xs text-[12px] leading-relaxed text-paper-faint">
            Enter a KIC id, or drop a time/flux CSV, to receive a classification, a probability
            reading and the phase-folded curve.
          </p>
        </div>
      </div>
      <div className="border-t border-rule px-5 py-3">
        <p className="text-[11px] leading-relaxed text-paper-faint">
          Axis origin will sit on the out-of-transit baseline at flux = 1.000.
        </p>
      </div>
    </div>
  );
}

function LoadingPanel() {
  return (
    <div className="border border-rule bg-ink-1">
      <div className="flex items-baseline justify-between border-b border-rule px-5 py-3">
        <span className="label label-strong">Request in flight</span>
        <span className="label">POST /predict</span>
      </div>
      <div className="progress-track" role="progressbar" aria-label="Running inference" />
      <div className="px-5 py-10 font-mono text-[12px] leading-relaxed text-paper-dim">
        <p>&gt; resolving target</p>
        <p>&gt; loading light curve</p>
        <p>&gt; scoring xgboost + cnn</p>
        <p className="mt-2 text-paper-faint">
          &gt; awaiting response <span className="caret" aria-hidden="true" />
        </p>
      </div>
    </div>
  );
}

function ErrorPanel({ message }: { message: string }) {
  return (
    <div role="alert" className="border border-rule border-l-2 border-l-rust bg-ink-1">
      <div className="flex items-baseline justify-between border-b border-rule px-5 py-3">
        <span className="label text-rust">Request failed</span>
        <span className="label">No verdict</span>
      </div>
      <div className="px-5 py-6">
        <p className="max-w-xl text-[13px] leading-relaxed text-paper">{message}</p>
        <p className="mt-3 font-mono text-[11px] text-paper-faint">
          &gt; check the KIC id, the period field, or the CSV column names
        </p>
      </div>
    </div>
  );
}
