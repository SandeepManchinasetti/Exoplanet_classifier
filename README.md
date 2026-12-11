# Exoplanet Classifier

Classify **Kepler Objects of Interest (KOI)** as **CONFIRMED planets** or **FALSE POSITIVES**
using NASA Exoplanet Archive catalog data and Kepler light curves from MAST.

Two models are trained — an XGBoost tabular baseline and a small dual-branch 1D CNN over
phase-folded light curves — and averaged into an ensemble. The whole stack runs on a laptop
with **8 GB RAM and no GPU**, and is served through a FastAPI backend with a Next.js front end.

---

## Why this problem is interesting

Kepler's vetting pipeline flags thousands of transit-like signals. Most are astrophysical or
instrumental impostors: eclipsing binaries, background blends, scattered light. Separating real
planets from these false positives is an **imbalanced, high-precision** problem — a classifier
that misses impostors wastes precious follow-up telescope time, so raw accuracy is meaningless.
Every metric below is reported at a precision-first operating point.

---

## Architecture

```mermaid
flowchart LR
    subgraph Data
        NASA[(NASA Exoplanet Archive<br/>TAP / cumulative table)]
        MAST[(MAST<br/>Kepler long-cadence curves)]
    end

    NASA --> DK[src/download_koi.py]
    DK --> SPL[(data/processed<br/>koi_filtered.csv + splits.json)]

    MAST --> DLC[src/download_lightcurves.py]
    DLC --> CACHE[(data/lightcurves<br/>kic_*.npz cache)]
    CACHE --> PRE[src/preprocess.py]
    PRE --> NPY[(train/val/test<br/>global + local .npy)]

    SPL --> XGB[src/train_xgb.py]
    NPY --> CNN[src/train_cnn.py]
    XGB --> XGM[(models/xgb_model.joblib)]
    CNN --> CNM[(models/cnn_model.pt)]

    XGM --> ENS[src/ensemble.py]
    CNM --> ENS
    ENS --> EVAL[src/evaluate.py]
    EVAL --> RES[(results/<br/>metrics.md + plots)]

    XGM --> API[api/main.py<br/>FastAPI]
    CNM --> API
    API --> WEB[web/<br/>Next.js 14]
```

**Splitting.** All splits are grouped by **star** (`kepid`) with `GroupShuffleSplit`: no star
contributes KOIs to more than one split, so test scores measure generalisation to unseen stars
rather than memorised transit shapes. A dedicated assertion in the evaluator fails loudly if
any star leaks across the boundary.

---

## Dataset

| Item | Value |
| --- | --- |
| Raw KOI cumulative table | 9,564 rows (CONFIRMED, FALSE POSITIVE, CANDIDATE) |
| Rows used | **7,587** — 2,748 CONFIRMED / 4,839 FALSE POSITIVE, CANDIDATE dropped |
| Unique host stars | 6,641 |
| Train / val / test rows | 5,126 / 915 / 1,546 |
| Train / val / test stars | 4,515 / 797 / 1,329 |
| Kepler light curves cached | 1,344 stars (capped, `MAX_LIGHTCURVES`) |
| Light-curve test rows (XGBoost, CNN, ensemble alike) | 307 |

**Tabular features (13).** `koi_period`, `koi_depth`, `koi_duration`, `koi_model_snr`,
`koi_prad`, `koi_teq`, `koi_steff`, `koi_slogg`, `koi_srad`, plus the four vetting flags
`koi_fpflag_nt`, `koi_fpflag_ss`, `koi_fpflag_co`, `koi_fpflag_ec`. Missing values are imputed
with the **training-set median** inside a `SimpleImputer` (fitted once, reused by the API).

**Light-curve views.** Each curve is cleaned, detrended, phase-folded on the catalog period and
median-binned twice:

- **global view** — 2,001 bins across one full phase, for periodicity and secondary eclipses;
- **local view** — 201 bins across ±4 transit durations, for transit shape (V vs U vs box).

Both views are rescaled so the deepest dip is −1 (stable CNN inputs).

---

## Results

Held-out, star-disjoint test set. Accuracy is deliberately **not** reported.

### Light-curve-aligned comparison (307 KOIs, identical rows for all three models)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ 90% precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost (tabular) | **0.9996** | 0.9998 | 0.9588 | 1.0000 | 0.9789 | 1.0000 |
| 1D CNN (light curve) | 0.8076 | 0.8837 | 0.5725 | 0.8065 | 0.6696 | 0.4624 |
| Ensemble (average) | 0.9957 | **0.9978** | **0.9780** | 0.9570 | 0.9674 | 0.9892 |

### Full tabular test set (1,546 KOIs)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ 90% precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.9993 | 0.9996 | 0.9653 | 0.9949 | 0.9799 | 1.0000 |

Reproduce with `make evaluate`; the table above is regenerated into
[`results/metrics.md`](results/metrics.md).

> **Read these numbers with the caveat in [Limitations](#limitations).** The KOI catalog's
> `koi_fpflag_*` columns already encode NASA's vetting decisions, so the tabular model is close
> to reading the answer key. The CNN sees only pixels-of-flux and is the honest baseline for
> "what can be learned from the light curve alone" (PR-AUC 0.81).

### Result gallery

| Precision-Recall curves | Confusion matrices |
| --- | --- |
| ![PR curves](results/pr_curves.png) | ![Confusion matrices](results/confusion_matrices.png) |

| XGBoost SHAP summary | XGBoost mean absorption |
| --- | --- |
| ![SHAP summary](results/shap_summary.png) | ![SHAP importance](results/shap_feature_importance.png) |

---

## Quick start

```bash
git clone <your-fork-url> exoplanet-classifier
cd exoplanet-classifier
make setup          # Python 3.11 venv + pinned requirements + npm install
make data           # KOI table -> light curves (MAST) -> .npy views  (~20-40 min first run)
make train          # XGBoost + 1D CNN
make evaluate       # metrics.md, PR curves, confusion matrices, SHAP plots
```

Then, in two terminals:

```bash
make api            # http://localhost:8000  (docs at /docs)
make web            # http://localhost:3000
```

Everything is pinned in `requirements.txt` and `web/package.json`; `random_state`/seeds are fixed
in `src/config.py` (`RANDOM_SEED = 42`) and applied to Python, NumPy and PyTorch.

### Make targets

| Target | What it does |
| --- | --- |
| `make setup` | Create `.venv`, install `requirements.txt`, `npm install` |
| `make data` | `download_koi` → `download_lightcurves` → `preprocess` |
| `make eda` | Execute `notebooks/01_eda.ipynb` in place |
| `make train` | `train_xgb` then `train_cnn` |
| `make evaluate` | Test metrics + plots into `results/` |
| `make api` | Uvicorn on :8000 with reload |
| `make web` | Next.js dev server on :3000 |
| `make docker` / `make docker-web` | Build the API / web image |
| `make compose-up` / `make compose-down` | API + web via docker compose |
| `make test` | Pytest suite |
| `make clean` | Remove caches and build output |

### Docker

Models and cached light curves are **mounted**, not baked in, so train first:

```bash
make train
docker compose up --build      # API :8000, web :3000
# no Compose plugin? use:  make compose-up COMPOSE=docker-compose
```

The API image is CPU-only; pass `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`
to `docker build` if you want to avoid CUDA wheels in the layer cache.

---

## API

Interactive docs at `http://localhost:8000/docs`.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service + model readiness, catalog size |
| `POST` | `/predict/koi` | Score a KOI from its KIC id (light curve fetched from MAST, cached) |
| `POST` | `/predict/upload` | Score an uploaded CSV of `time, flux` (+ `period`) |

```bash
# By KIC id
curl -s -X POST http://localhost:8000/predict/koi \
  -H "Content-Type: application/json" \
  -d '{"kepid": 757450}' | jq '{label, confidence, probabilities, period_days}'

# By CSV upload
curl -s -X POST http://localhost:8000/predict/upload \
  -F "file=@my_curve.csv" -F "period=3.0032" | jq '.label, .confidence'
```

Response (trimmed):

```json
{
  "target": "KIC 1572948",
  "kepoi_name": "K04924.01",
  "label": "FALSE POSITIVE",
  "confidence": 0.607,
  "probabilities": { "xgboost": 0.0359, "cnn": 0.7502, "ensemble": 0.393 },
  "period_days": 3.00318,
  "t0_bkjd": 132.1161,
  "duration_hours": 2.814,
  "n_points": 4211,
  "raw_curve": [{ "x": 0.0, "flux": 1.0001 }],
  "folded_curve": [{ "x": -0.4999, "flux": 1.00002 }],
  "global_view": [0.12, 0.09],
  "local_view": [0.03, -0.98]
}
```

**Hardening.** CORS is limited to configured origins; uploads are capped at 2 MB, validated by
content type and extension, parsed with `nrows`/`on_bad_lines` guards and numeric coercion;
both prediction routes are rate limited per client IP (30/min by default, `429` + `Retry-After`).
Models are loaded once during startup, never per request.

---

## Front end

An instrument-style workbench in Next.js 14 (App Router), Tailwind and Recharts: ink-black
surfaces, serif display type against monospace data, hairline rules and a single amber accent.
No gradients, glassmorphism or card grid.

- underlined input tabs: KIC id **or** drag-and-drop CSV, optional period, 2 MB client guard
- verdict block with a printed probability **ruler** (ticks, threshold θ, marker) and a per-model
  breakdown rendered as thin meters
- observation record as a dotted-leader specification list (target, KOI, period, epoch, duration,
  cadences, CNN local window)
- `Fig. 1` plots the **raw** or **phase-folded** curve, shaded where the CNN inspects and marked
  at the out-of-transit baseline
- numbered method section with the real held-out metrics table
- live API status from `/health`, honest in-flight and error states, mobile layout

Set the backend URL with `NEXT_PUBLIC_API_URL` (defaults to `http://localhost:8000`):

```bash
cd web && cp .env.example .env.local && npm run dev
```

---

## Project layout

```
exoplanet-classifier/
├── api/
│   ├── main.py            FastAPI app, validation, CORS, rate limiting
│   ├── catalog.py         KOI catalog loading / KIC lookup
│   ├── schemas.py         Pydantic request + response models
│   ├── rate_limit.py      In-process sliding-window limiter
│   └── Dockerfile         CPU-only API image
├── data/                  gitignored: raw KOI table, light-curve cache, .npy views
├── models/                gitignored: xgb_model.joblib, cnn_model.pt
├── notebooks/01_eda.ipynb EDA over dispositions, missingness, feature separation
├── results/               metrics.md + PR curves + SHAP plots
├── src/
│   ├── config.py          paths, feature lists, seeds
│   ├── runtime.py         OpenMP/matplotlib guard (see Troubleshooting)
│   ├── download_koi.py    TAP download, disposition filter, star-grouped splits
│   ├── download_lightcurves.py  MAST fetch with cache + retry + resume
│   ├── preprocess.py      flatten, fold, bin -> global/local .npy
│   ├── lc_utils.py        light-curve cleaning, folding, binning, plotting helpers
│   ├── train_xgb.py       tabular baseline
│   ├── train_cnn.py       dual-branch 1D CNN
│   ├── cnn_model.py       CNN architecture
│   ├── inference.py       shared loading + prediction for API/evaluation
│   ├── ensemble.py        probability averaging + aligned test predictions
│   ├── metrics_utils.py   PR-AUC, ROC-AUC, P/R/F1, recall @ precision
│   └── evaluate.py        results table, PR curves, confusion matrices, SHAP
├── tests/                 pytest: splits, views, metrics, API contract
├── web/                   Next.js 14 + Tailwind + Recharts
├── Dockerfile             root alias for the API image
├── docker-compose.yml     API + web
├── Makefile, requirements.txt, pyproject.toml
```

---

## Screenshots

Generated evaluation artefacts are committed and shown in [Result gallery](#result-gallery).
UI screenshots live in `docs/screenshots/` — drop captures from `make web` there:

| Screen | File |
| --- | --- |
| Landing state (empty result panel) | `docs/screenshots/home.png` |
| Verdict block + Fig. 1 (folded curve) | `docs/screenshots/prediction.png` |
| Mobile layout (≤ 640 px) | `docs/screenshots/mobile.png` |

---

## Reproducibility notes

- Seeds: `RANDOM_SEED = 42` in `src/config.py`, applied to Python, NumPy, PyTorch and every
  splitter/estimator.
- Splits are persisted to `data/processed/splits.json` with per-split row/star/label counts;
  `evaluate.py` recomputes metrics on the aligned intersection so XGBoost, CNN and ensemble are
  compared on exactly the same KOIs.
- Light-curve downloads are resumable: `download_lightcurves.py` keeps a manifest and skips any
  star already cached, so a failed run can simply be re-executed.
- `requirements.txt` and `web/package.json` pin every dependency.

---

## Limitations

1. **Vetting-flag leakage.** `koi_fpflag_*` columns are NASA's own diagnostic verdicts. Tree
   models exploit them, which is why XGBoost looks near-perfect on the tabular task. The CNN
   (light curve only) is the fairer measure of signal quality. Treat the tabular score as
   "catalog lookup plus corroboration", not as an independent discovery.
2. **Small, capped light-curve sample.** ~1.3 k cached curves (1,500 cap) yield a 307-KOI test
   set for the light-curve models; confidence intervals on the CNN metrics are wide.
3. **Kepler only, long cadence only.** Short-cadence curves, K2 and TESS are not represented, and
   the network has never seen a different instrument's noise model or pixel scale.
4. **Single-transit and grazing cases** are under-represented; folding on the catalog period
   means the model never has to search for the period itself.
5. **Uploads are weaker than catalog queries.** Without catalog depth, stellar parameters or
   vetting flags, `/predict/upload` estimates depth/duration/SNR from the folded curve and
   median-imputes the rest — expect lower precision there.
6. **No calibrated uncertainty.** Probabilities are not calibrated (no isotonic/Platt step), and
   the ensemble weight (0.5) is fixed rather than tuned.
7. **Research demo.** Not a discovery claim and not validated for pointing real telescopes.

---

## Future work

- **Add TESS data.** Ingest TESS SPOC light curves (2-minute and FFI), normalise them into the
  same global/local views, and re-train with an instrument embedding so one model can score both
  missions. TESS also enables a genuine test of cross-mission transfer.
- Replace fixed 0.5 averaging with **stacked/learned ensemble weights** plus probability
  calibration (isotonic regression on the validation split).
- **Period search**: run BLS/TLS when the period is unknown so uploads do not require a period.
- Attention pooling or a small transformer over the global view to localise secondary eclipses.
- Centroids, odd/even depth differences and transit-shape features to attack blends directly.
- Calibrated abstention: return "needs follow-up" for the 0.4–0.6 probability band.
- Track experiments (config + metrics) and add CI that reproduces `results/metrics.md`.

---


---

## Troubleshooting

**`zsh: segmentation fault` when running `python -m src.evaluate` on macOS.**
PyTorch and scikit-learn each ship their own `libomp.dylib`; XGBoost loads a second OpenMP
runtime and the process dies during runtime initialisation. `src/runtime.py` (imported first by
every entry point) pins OpenMP to one thread on macOS before any native extension loads. If you
add a new script, import `src` before `torch`/`xgboost`/`shap`.

**`KIC ... has no KOI entry`.** The KIC id is not in the catalog; use `/predict/upload` with a
`time, flux, period` CSV instead.

**Light-curve downloads slow or rate limited.** MAST throttles; `download_lightcurves.py` retries
with exponential backoff and resumes from the manifest. Re-run `make data`.

---

## License & attribution

Code released under the MIT License. Data courtesy of the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) (operated by Caltech/IPAC
under contract with NASA) and the Kepler mission via
[MAST](https://mast.stsci.edu/). Light curves are retrieved with
[lightkurve](https://lightkurve.github.io/).
# Exoplanet_classifier
