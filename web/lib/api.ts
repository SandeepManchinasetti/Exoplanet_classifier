export type CurvePoint = {
  x: number;
  flux: number;
};

export type ModelProbabilities = {
  xgboost: number;
  cnn: number;
  ensemble: number;
};

export type Prediction = {
  target: string;
  kepid: number | null;
  kepoi_name: string | null;
  label: "PLANET" | "FALSE POSITIVE";
  confidence: number;
  probabilities: ModelProbabilities;
  period_days: number;
  t0_bkjd: number;
  duration_hours: number;
  n_points: number;
  raw_curve: CurvePoint[];
  folded_curve: CurvePoint[];
  global_view: number[];
  local_view: number[];
};

export type Health = {
  status: string;
  models_loaded: boolean;
  xgboost_loaded: boolean;
  cnn_loaded: boolean;
  koi_catalog_rows: number;
  version: string;
};

type ErrorPayload = {
  detail?: string;
};

const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

export function apiBaseUrl(): string {
  return API_BASE;
}

async function readError(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as ErrorPayload;
    if (payload.detail) {
      return payload.detail;
    }
  } catch {
    // fall through to a status-based message
  }
  if (response.status === 429) {
    return "Rate limit reached. Wait a moment before the next request.";
  }
  return "Request failed with status " + response.status + ".";
}

export async function fetchHealth(): Promise<Health | null> {
  try {
    const response = await fetch(API_BASE + "/health", { cache: "no-store" });
    if (!response.ok) {
      return null;
    }
    return (await response.json()) as Health;
  } catch {
    return null;
  }
}

export async function predictByKepid(kepid: number): Promise<Prediction> {
  const response = await fetch(API_BASE + "/predict/koi", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kepid }),
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return (await response.json()) as Prediction;
}

export async function predictByUpload(file: File, periodDays: number | null): Promise<Prediction> {
  const form = new FormData();
  form.append("file", file);
  if (periodDays !== null && Number.isFinite(periodDays) && periodDays > 0) {
    form.append("period", String(periodDays));
  }
  const response = await fetch(API_BASE + "/predict/upload", {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return (await response.json()) as Prediction;
}
