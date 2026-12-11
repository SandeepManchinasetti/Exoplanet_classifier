"use client";

import { useEffect, useState } from "react";
import { apiBaseUrl, fetchHealth, type Health } from "@/lib/api";

export default function Masthead() {
  const [health, setHealth] = useState<Health | null>(null);
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetchHealth().then((result) => {
      if (!cancelled) {
        setHealth(result);
        setChecked(true);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const online = health !== null;

  return (
    <header>
      <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-6 px-5 pb-5 pt-10 sm:px-8 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="label label-strong flex items-center gap-3">
            <span>Kepler Object of Interest</span>
            <span className="h-px w-8 bg-rule-strong" aria-hidden="true" />
            <span>Vetting workbench</span>
          </div>
          <h1 className="mt-3 font-serif text-[2.1rem] leading-none tracking-tight text-paper sm:text-[2.6rem]">
            Exoplanet Classifier
          </h1>
          <p className="mt-3 max-w-md text-[13px] leading-relaxed text-paper-dim">
            Planet or impostor, from phase-folded Kepler photometry and thirteen catalog
            measurements.
          </p>
        </div>

        <dl className="flex flex-wrap items-end gap-x-8 gap-y-3">
          <div>
            <dt className="label">Api</dt>
            <dd className="mt-1 flex items-center gap-2 font-mono text-[11px] uppercase tracking-label text-paper-dim">
              <span
                className={
                  "inline-block h-[5px] w-[5px] " +
                  (checked ? (online ? "bg-amber" : "bg-rust") : "bg-paper-faint")
                }
                aria-hidden="true"
              />
              {checked ? (online ? "Online" : "Unreachable") : "Checking"}
            </dd>
          </div>
          <div>
            <dt className="label">Catalog</dt>
            <dd className="num mt-1 font-mono text-[11px] text-paper-dim">
              {health ? health.koi_catalog_rows.toLocaleString() + " KOI records" : "—"}
            </dd>
          </div>
          <div className="hidden sm:block">
            <dt className="label">Endpoint</dt>
            <dd className="mt-1 font-mono text-[11px] text-paper-faint">{apiBaseUrl()}</dd>
          </div>
        </dl>
      </div>
      <div className="tick-rule mx-auto w-full max-w-[1180px] px-0" aria-hidden="true" />
    </header>
  );
}
