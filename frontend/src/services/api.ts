import axios, { AxiosError } from "axios";
import type {
  BatchResponse, DatasetInfo, EvaluationResponse, FeaturesResponse, Health,
  PredictResponse, TrainResponse, TrainStatus,
} from "../types";

export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

const http = axios.create({ baseURL: API_BASE_URL, timeout: 120_000 });

export class ApiError extends Error {
  details: string[];
  status?: number;
  constructor(message: string, details: string[] = [], status?: number) {
    super(message);
    this.details = details;
    this.status = status;
  }
}

/** Convert any axios failure into a readable ApiError. */
function toApiError(err: unknown): ApiError {
  const e = err as AxiosError<{ detail?: { message?: string; errors?: string[] } | string }>;
  if (!e.response) {
    return new ApiError(
      `Cannot reach the PHISH-X backend at ${API_BASE_URL}. Start it with: ` +
        "cd backend && uvicorn app.main:app --reload --host 127.0.0.1 --port 8000",
    );
  }
  const d = e.response.data?.detail;
  if (typeof d === "string") return new ApiError(d, [], e.response.status);
  return new ApiError(
    d?.message ?? `Request failed (HTTP ${e.response.status}).`,
    d?.errors ?? [],
    e.response.status,
  );
}

async function call<T>(p: Promise<{ data: T }>): Promise<T> {
  try {
    return (await p).data;
  } catch (err) {
    throw toApiError(err);
  }
}

export const getHealth = () => call<Health>(http.get("/api/health"));
export const getDatasetInfo = () => call<DatasetInfo>(http.get("/api/dataset/info"));
export const getFeatures = () => call<FeaturesResponse>(http.get("/api/features"));
export const getEvaluation = () => call<EvaluationResponse>(http.get("/api/evaluation"));
export const getTrainStatus = () => call<TrainStatus>(http.get("/api/train/status"));
export const trainModels = () => call<TrainResponse>(http.post("/api/train", null, { timeout: 0 }));
export const predictSingle = (features: Record<string, number>) =>
  call<PredictResponse>(http.post("/api/predict", { features }));

function form(file: File) {
  const f = new FormData();
  f.append("file", file);
  return f;
}
export const predictBatch = (file: File) =>
  call<BatchResponse>(http.post("/api/predict/batch", form(file)));

/** Ask the backend for the downloadable CSV and return it as a Blob. */
export const downloadBatchCsv = (file: File) =>
  call<Blob>(http.post("/api/predict/batch?download=true", form(file), { responseType: "blob" }));

export function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
