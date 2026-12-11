"use client";

import { useRef, useState } from "react";

type Props = {
  loading: boolean;
  onSubmitKepid: (kepid: number) => void;
  onSubmitUpload: (file: File, periodDays: number | null) => void;
};

type Mode = "kic" | "csv";

const MAX_BYTES = 2 * 1024 * 1024;

export default function ObservationForm({ loading, onSubmitKepid, onSubmitUpload }: Props) {
  const [mode, setMode] = useState<Mode>("kic");
  const [kepid, setKepid] = useState("757450");
  const [period, setPeriod] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  function chooseFile(next: File | null) {
    setError(null);
    if (!next) {
      setFile(null);
      return;
    }
    if (next.size > MAX_BYTES) {
      setFile(null);
      setError("File exceeds the 2 MB upload limit.");
      return;
    }
    const suffix = next.name.toLowerCase();
    if (!suffix.endsWith(".csv") && !suffix.endsWith(".txt")) {
      setFile(null);
      setError("Only .csv or .txt files are accepted.");
      return;
    }
    setFile(next);
  }

  function submitKic(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    const parsed = Number.parseInt(kepid.trim(), 10);
    if (!Number.isFinite(parsed) || parsed <= 0) {
      setError("Enter a positive integer KIC id.");
      return;
    }
    onSubmitKepid(parsed);
  }

  function submitCsv(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    if (!file) {
      setError("Select a light-curve CSV first.");
      return;
    }
    const trimmed = period.trim();
    let parsedPeriod: number | null = null;
    if (trimmed.length > 0) {
      parsedPeriod = Number.parseFloat(trimmed);
      if (!Number.isFinite(parsedPeriod) || parsedPeriod <= 0) {
        setError("Period must be a positive number of days, or left empty.");
        return;
      }
    }
    onSubmitUpload(file, parsedPeriod);
  }

  return (
    <section aria-labelledby="observation-heading">
      <div className="flex items-baseline justify-between">
        <h2 id="observation-heading" className="label label-strong">
          01 — Observation
        </h2>
        <span className="label">{mode === "kic" ? "Catalog target" : "Local file"}</span>
      </div>

      <div className="mt-4 flex gap-6 border-b border-rule">
        <button
          type="button"
          onClick={() => {
            setMode("kic");
            setError(null);
          }}
          className={
            "-mb-px border-b pb-2 font-mono text-[11px] uppercase tracking-label transition-colors " +
            (mode === "kic"
              ? "border-amber text-paper"
              : "border-transparent text-paper-faint hover:text-paper-dim")
          }
        >
          KIC identifier
        </button>
        <button
          type="button"
          onClick={() => {
            setMode("csv");
            setError(null);
          }}
          className={
            "-mb-px border-b pb-2 font-mono text-[11px] uppercase tracking-label transition-colors " +
            (mode === "csv"
              ? "border-amber text-paper"
              : "border-transparent text-paper-faint hover:text-paper-dim")
          }
        >
          Light-curve CSV
        </button>
      </div>

      {mode === "kic" ? (
        <form onSubmit={submitKic} className="mt-6">
          <label htmlFor="kepid" className="label block">
            Kepler input catalog id
          </label>
          <div className="mt-2 flex items-stretch border border-rule-strong bg-ink-1 focus-within:border-amber">
            <span className="flex items-center border-r border-rule px-3 font-mono text-[11px] uppercase tracking-label text-paper-faint">
              KIC
            </span>
            <input
              id="kepid"
              name="kepid"
              inputMode="numeric"
              autoComplete="off"
              spellCheck={false}
              value={kepid}
              onChange={(event) => setKepid(event.target.value)}
              disabled={loading}
              className="num w-full bg-transparent px-3 py-3 font-mono text-sm text-paper outline-none placeholder:text-paper-faint disabled:opacity-60"
              placeholder="757450"
            />
          </div>
          <p className="mt-3 text-[12px] leading-relaxed text-paper-faint">
            Fetches the Kepler long-cadence curve from MAST, folds it on the catalog period and
            scores both models. Cached targets return immediately.
          </p>
          <button type="submit" disabled={loading} className={primaryButtonClass}>
            {loading ? "Classifying" : "Classify target"}
          </button>
        </form>
      ) : (
        <form onSubmit={submitCsv} className="mt-6">
          <span className="label block">Light-curve file</span>
          <div
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              chooseFile(event.dataTransfer.files.item(0));
            }}
            className={
              "mt-2 border border-dashed px-4 py-6 text-center transition-colors " +
              (dragging ? "border-amber bg-ink-2" : "border-rule-strong bg-ink-1")
            }
          >
            <input
              ref={fileRef}
              id="curve"
              type="file"
              accept=".csv,.txt,text/csv"
              className="sr-only"
              onChange={(event) => chooseFile(event.target.files?.[0] ?? null)}
              disabled={loading}
            />
            <label htmlFor="curve" className="cursor-pointer">
              <span className="block font-mono text-[12px] text-paper-dim">
                {file ? file.name : "Drop a CSV here, or browse"}
              </span>
              <span className="mt-2 block text-[11px] text-paper-faint">
                {file
                  ? Math.max(1, Math.round(file.size / 1024)) + " KB selected"
                  : "time, flux — optional: period, t0, duration · max 2 MB"}
              </span>
            </label>
          </div>

          <label htmlFor="period" className="label mt-6 block">
            Period in days
          </label>
          <div className="mt-2 flex items-stretch border border-rule-strong bg-ink-1 focus-within:border-amber">
            <input
              id="period"
              name="period"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              value={period}
              onChange={(event) => setPeriod(event.target.value)}
              disabled={loading}
              className="num w-full bg-transparent px-3 py-3 font-mono text-sm text-paper outline-none placeholder:text-paper-faint disabled:opacity-60"
              placeholder="3.0032"
            />
            <span className="flex items-center border-l border-rule px-3 font-mono text-[11px] text-paper-faint">
              d
            </span>
          </div>
          <p className="mt-3 text-[12px] leading-relaxed text-paper-faint">
            Leave empty when the file already has a <span className="font-mono">period</span> column.
            Without catalog features, depth and duration are estimated from the folded curve.
          </p>
          <button type="submit" disabled={loading} className={primaryButtonClass}>
            {loading ? "Classifying" : "Classify curve"}
          </button>
        </form>
      )}

      {error ? (
        <div className="mt-5 border-l-2 border-rust pl-3" role="alert">
          <p className="label text-rust">Input rejected</p>
          <p className="mt-1 text-[13px] leading-relaxed text-paper-dim">{error}</p>
        </div>
      ) : null}
    </section>
  );
}

const primaryButtonClass =
  "mt-6 inline-flex w-full items-center justify-center bg-amber px-4 py-3 font-mono text-[11px] uppercase tracking-label text-ink-0 transition-colors hover:bg-[#eab266] disabled:cursor-not-allowed disabled:bg-amber-dim disabled:text-ink-2";
