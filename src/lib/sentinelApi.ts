import { BackendHealthResponse, EngineProvider, StandardAnalysisResponse } from "@/src/types";

const API_BASE = (import.meta.env.VITE_BACKEND_URL || "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return API_BASE ? `${API_BASE}${path}` : path;
}

export async function fetchBackendHealth(): Promise<BackendHealthResponse> {
  const res = await fetch(apiUrl("/health"));
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  return res.json() as Promise<BackendHealthResponse>;
}

export async function analyzeFileWithBackend(
  file: File,
  provider: EngineProvider,
  cameraId: string,
  sampleFps?: number,
  maxFrames?: number
): Promise<StandardAnalysisResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("provider", provider);
  form.append("camera_id", cameraId || "UNKNOWN");
  if (sampleFps) form.append("sample_fps", String(sampleFps));
  if (maxFrames) form.append("max_frames", String(maxFrames));

  const res = await fetch(apiUrl("/api/v1/analyze/file"), {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errBody.detail || `Backend analysis failed (HTTP ${res.status})`);
  }
  return res.json() as Promise<StandardAnalysisResponse>;
}

export async function analyzeLiveFrameWithBackend(
  frameBlob: Blob,
  provider: EngineProvider,
  timestampSeconds: number
): Promise<StandardAnalysisResponse> {
  const form = new FormData();
  form.append("frame", frameBlob, "frame.jpg");
  form.append("provider", provider);
  form.append("timestamp", String(Math.max(0, timestampSeconds)));

  const res = await fetch(apiUrl("/api/v1/analyze/live"), {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errBody.detail || `Backend live analysis failed (HTTP ${res.status})`);
  }
  return res.json() as Promise<StandardAnalysisResponse>;
}
