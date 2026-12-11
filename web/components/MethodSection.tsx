const steps = [
  {
    index: "01",
    title: "Acquire",
    body:
      "The KOI cumulative table comes from the NASA Exoplanet Archive TAP service. Only CONFIRMED and FALSE POSITIVE rows are kept; CANDIDATE rows are dropped. Light curves are fetched from MAST and cached as compressed npz files.",
  },
  {
    index: "02",
    title: "Fold",
    body:
      "Each curve is cleaned, detrended, phase-folded on the catalog period and median-binned into a 2,001-bin global view (full phase) and a 201-bin local view (±4 transit durations). Both are rescaled so the deepest dip equals −1.",
  },
  {
    index: "03",
    title: "Score",
    body:
      "XGBoost reads 13 catalog features (period, depth, duration, SNR, planet radius, equilibrium temperature, stellar parameters and the four vetting flags). A 233,873-parameter dual-branch 1D CNN reads the two folded views. The served probability is their unweighted mean.",
  },
  {
    index: "04",
    title: "Evaluate",
    body:
      "Splits are grouped by host star, so no kepid appears in both training and test data. Accuracy is not reported: the task is imbalanced and precision-first, so PR-AUC, ROC-AUC and recall at 90% precision carry the verdict.",
  },
];

const rows = [
  { model: "XGBoost", pr: "0.9996", roc: "0.9998", r90: "1.000" },
  { model: "1D CNN", pr: "0.8076", roc: "0.8837", r90: "0.462" },
  { model: "Ensemble", pr: "0.9957", roc: "0.9978", r90: "0.989" },
];

export default function MethodSection() {
  return (
    <section aria-labelledby="method-heading" className="mt-20">
      <div className="flex items-baseline justify-between">
        <h2 id="method-heading" className="label label-strong">
          02 — Method
        </h2>
        <span className="label">Reproducible · seed 42</span>
      </div>
      <p className="mt-4 max-w-2xl font-serif text-2xl leading-snug text-paper">
        How the verdict is produced, and what it is worth.
      </p>

      <dl className="mt-8 border-t border-rule">
        {steps.map((step) => (
          <div
            key={step.index}
            className="grid gap-2 border-b border-rule py-5 sm:grid-cols-[64px_140px_1fr] sm:gap-6"
          >
            <dt className="font-mono text-[11px] text-amber-dim">{step.index}</dt>
            <dt className="font-mono text-[11px] uppercase tracking-label text-paper-dim">
              {step.title}
            </dt>
            <dd className="text-[13px] leading-relaxed text-paper-dim">{step.body}</dd>
          </div>
        ))}
      </dl>

      <div className="mt-10 max-w-xl">
        <div className="flex items-baseline justify-between">
          <h3 className="label label-strong">Held-out results</h3>
          <span className="label">307 KOIs · star-disjoint</span>
        </div>
        <table className="mt-4 w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-rule-strong">
              <th scope="col" className="label pb-2 font-normal">
                Model
              </th>
              <th scope="col" className="label pb-2 text-right font-normal">
                PR-AUC
              </th>
              <th scope="col" className="label pb-2 text-right font-normal">
                ROC-AUC
              </th>
              <th scope="col" className="label pb-2 text-right font-normal">
                R @ 90% P
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.model} className="border-b border-rule">
                <th
                  scope="row"
                  className="py-2.5 font-mono text-[11px] uppercase tracking-label text-paper-dim"
                >
                  {row.model}
                </th>
                <td className="num py-2.5 text-right font-mono text-[12px] text-paper">{row.pr}</td>
                <td className="num py-2.5 text-right font-mono text-[12px] text-paper-dim">
                  {row.roc}
                </td>
                <td className="num py-2.5 text-right font-mono text-[12px] text-paper-dim">
                  {row.r90}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-4 text-[11px] leading-relaxed text-paper-faint">
          The tabular model leans on Kepler&apos;s own vetting flags, so its score reflects catalog
          agreement rather than independent discovery. The light-curve CNN is the honest measure of
          what the folded photometry alone supports.
        </p>
      </div>
    </section>
  );
}
