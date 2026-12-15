import {
  User,
  ModelStatus,
  ModelArchitecture,
  Assessment,
  DirectAssessmentResponse,
  PredictionResult,
  EvaluationResponse,
  AblationsResponse,
  LiteratureResponse,
} from "../types";

const BASE_URL = "/api";

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(`${BASE_URL}${endpoint}`, {
    ...options,
    credentials: "include",
    headers: {
      Accept: "application/json",
      ...options.headers,
    },
  });

  if (!res.ok) {
    let errorDetail = `Request failed with status ${res.status}`;
    try {
      const errJson = await res.json();
      if (errJson.detail) errorDetail = errJson.detail;
    } catch {
      // fallback
    }
    throw new Error(errorDetail);
  }

  if (res.status === 204) {
    return {} as T;
  }
  return res.json();
}

// Authentication
export async function login(credentials: { username: string; password: string }): Promise<User> {
  return request<User>("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(credentials),
  });
}

export async function register(data: { username: string; email: string; password: string; full_name?: string }): Promise<User> {
  return request<User>("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export async function logout(): Promise<{ message: string }> {
  return request<{ message: string }>("/auth/logout", { method: "POST" });
}

export async function fetchCurrentUser(): Promise<User | null> {
  try {
    return await request<User>("/auth/me");
  } catch {
    return null;
  }
}

// Model & Interpretability
export async function fetchModelStatus(): Promise<ModelStatus> {
  return request<ModelStatus>("/model/status");
}

export async function fetchModelArchitecture(): Promise<ModelArchitecture & { total_params?: number }> {
  return request<ModelArchitecture & { total_params?: number }>("/model/architecture");
}

export async function fetchLandmarksInspection(
  imageId: string,
  run?: string,
  sex?: string,
  normalizeOrientation: boolean = false,
): Promise<any> {
  const qs = new URLSearchParams();
  if (run) qs.set("run", run);
  if (sex) qs.set("sex", sex);
  if (normalizeOrientation) qs.set("normalize_orientation", "true");
  return request<any>(`/landmarks/${encodeURIComponent(imageId)}?${qs.toString()}`);
}

export async function fetchLandmarksValidation(
  run?: string,
  split: string = "val",
  maxSamples: number = 25,
): Promise<any> {
  const qs = new URLSearchParams({ split, max_samples: String(maxSamples) });
  if (run) qs.set("run", run);
  return request<any>(`/landmarks/validate?${qs.toString()}`);
}

export async function fetchGraphAttention(imageId: string, run?: string, sex?: string): Promise<any> {
  const qs = new URLSearchParams();
  if (run) qs.set("run", run);
  if (sex) qs.set("sex", sex);
  return request<any>(`/graph-attention/${encodeURIComponent(imageId)}?${qs.toString()}`);
}

// Assessments
export async function fetchAssessments(): Promise<Assessment[]> {
  return request<Assessment[]>("/assessments");
}

export async function fetchAssessment(id: string): Promise<Assessment> {
  return request<Assessment>(`/assessments/${id}`);
}

export async function createAssessment(data: {
  title?: string;
  patient_sex: "male" | "female";
  chronological_age_months?: number;
  reference_bone_age_months?: number;
  notes?: string;
}): Promise<Assessment> {
  return request<Assessment>("/assessments", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export async function uploadAssessmentImage(id: string, file: File): Promise<Assessment> {
  const formData = new FormData();
  formData.append("file", file);
  return request<Assessment>(`/assessments/${id}/image`, { method: "POST", body: formData });
}

export async function runInference(id: string): Promise<{ status: string; assessment_id: string; result_id: number }> {
  return request(`/assessments/${id}/infer`, { method: "POST" });
}

export async function runDemoInference(id: string): Promise<{ status: string; assessment_id: string; result_id: number; result_source: string }> {
  return request(`/assessments/${id}/demo-infer`, { method: "POST" });
}

export async function fetchAssessmentResults(id: string): Promise<PredictionResult> {
  return request<PredictionResult>(`/assessments/${id}/results`);
}

export async function deleteAssessment(id: string): Promise<void> {
  return request<void>(`/assessments/${id}`, { method: "DELETE" });
}

export async function directAssess(data: {
  file: File | Blob;
  sex: "male" | "female";
  chron_years?: number | null;
  run_demo?: boolean;
}): Promise<DirectAssessmentResponse> {
  const formData = new FormData();
  formData.append("file", data.file);
  formData.append("sex", data.sex);
  if (data.chron_years !== undefined && data.chron_years !== null) {
    formData.append("chron_years", String(data.chron_years));
  }
  if (data.run_demo) {
    formData.append("run_demo", "true");
  }
  const res = await fetch(`${BASE_URL}/assessments/direct-assess`, {
    method: "POST",
    credentials: "include",
    body: formData,
  });
  if (!res.ok) {
    let errDetail = `Direct assessment failed (${res.status})`;
    try {
      const j = await res.json();
      if (j.detail) errDetail = j.detail;
    } catch {}
    throw new Error(errDetail);
  }
  return res.json();
}

export async function runDirectPredict(data: {
  file?: File | null;
  sample_id?: string | null;
  sex: "male" | "female";
  chronological_age?: number | null;
  run_id?: string | null;
  ckpt_path?: string | null;
}): Promise<PredictionResult> {
  const formData = new FormData();
  if (data.file) formData.append("file", data.file);
  if (data.sample_id) formData.append("sample_id", data.sample_id);
  formData.append("sex", data.sex);
  if (data.chronological_age !== undefined && data.chronological_age !== null) {
    formData.append("chronological_age", String(data.chronological_age));
  }
  if (data.run_id) formData.append("run_id", data.run_id);
  if (data.ckpt_path) formData.append("ckpt_path", data.ckpt_path);

  const res = await fetch(`${BASE_URL}/predict`, {
    method: "POST",
    credentials: "include",
    body: formData,
  });
  if (!res.ok) {
    let errDetail = `Prediction failed (${res.status})`;
    try {
      const j = await res.json();
      if (j.detail) errDetail = j.detail;
    } catch {}
    throw new Error(errDetail);
  }
  return res.json();
}

export async function fetchPredictHistory(limit: number = 25): Promise<any> {
  return request<any>(`/predict/history?limit=${limit}`);
}

// Overview, Dataset & Samples
export async function fetchDashboardOverview(run?: string): Promise<any> {
  const q = run ? `?run=${encodeURIComponent(run)}` : "";
  return request<any>(`/dashboard/overview${q}`);
}

export async function fetchDatasetSummary(): Promise<any> {
  return request<any>("/dataset/summary");
}

export async function validateDataset(deep: boolean = false): Promise<any> {
  return request<any>(`/dataset/validate?deep=${deep}`);
}

export async function fetchDatasetSamples(params: {
  split?: string;
  sex?: string;
  search?: string;
  age_min?: number;
  age_max?: number;
  page?: number;
  limit?: number;
}): Promise<any> {
  const qs = new URLSearchParams();
  if (params.split) qs.set("split", params.split);
  if (params.sex) qs.set("sex", params.sex);
  if (params.search) qs.set("search", params.search);
  if (params.age_min !== undefined) qs.set("age_min", String(params.age_min));
  if (params.age_max !== undefined) qs.set("age_max", String(params.age_max));
  qs.set("page", String(params.page ?? 1));
  qs.set("limit", String(params.limit ?? 24));
  return request<any>(`/dataset/samples?${qs.toString()}`);
}

export function datasetImageUrl(imageId: string, mode: "raw" | "clahe" = "raw", size: number = 384): string {
  return `${BASE_URL}/dataset/image/${encodeURIComponent(imageId)}?mode=${mode}&size=${size}`;
}

// Training, Checkpoints & Experiments
export async function fetchTrainingStatus(): Promise<any> {
  return request<any>("/training/status");
}

export async function fetchTrainingHistory(run?: string): Promise<any> {
  const q = run ? `?run=${encodeURIComponent(run)}` : "";
  return request<any>(`/training/history${q}`);
}

export async function fetchTrainingLogs(run?: string, tail: number = 200): Promise<any> {
  const qs = new URLSearchParams({ tail: String(tail) });
  if (run) qs.set("run", run);
  return request<any>(`/training/logs?${qs.toString()}`);
}

export async function fetchCheckpoints(): Promise<any> {
  return request<any>("/checkpoints");
}

export async function loadCheckpointPath(path: string): Promise<any> {
  return request<any>(`/checkpoints/load?path=${encodeURIComponent(path)}`, { method: "POST" });
}

export async function fetchExperiments(): Promise<any> {
  return request<any>("/experiments");
}

export async function startTraining(config?: any): Promise<any> {
  return request<any>("/training/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config || {}),
  });
}

export async function startStage1Training(config: any): Promise<any> {
  return request<any>("/training/stage1/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config || {}),
  });
}

export async function startStage2Training(config: any): Promise<any> {
  return request<any>("/training/stage2/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config || {}),
  });
}

export async function pauseTraining(): Promise<any> {
  return request<any>("/training/pause", { method: "POST" });
}

export async function resumeTraining(run?: string): Promise<any> {
  const q = run ? `?run=${encodeURIComponent(run)}` : "";
  return request<any>(`/training/resume${q}`, { method: "POST" });
}

export async function stopTraining(): Promise<any> {
  return request<any>("/training/stop", { method: "POST" });
}

// Research, Evaluation, Subgroups, Calibration, Baselines, Bootstrap & Exports
export async function fetchEvaluation(split: string = "val", run?: string): Promise<EvaluationResponse> {
  const qs = new URLSearchParams({ split });
  if (run) qs.set("run", run);
  return request<EvaluationResponse>(`/research/evaluation?${qs.toString()}`);
}

export async function fetchAblations(split: string = "val"): Promise<AblationsResponse> {
  return request<AblationsResponse>(`/research/ablations?split=${split}`);
}

export async function fetchLiterature(): Promise<LiteratureResponse> {
  return request<LiteratureResponse>("/research/literature");
}

export async function fetchEvaluationPredictions(split: string = "val", run?: string): Promise<any> {
  const qs = new URLSearchParams({ split });
  if (run) qs.set("run", run);
  return request<any>(`/evaluation/predictions?${qs.toString()}`);
}

export async function runEvaluationNow(run_id: string, split: string): Promise<any> {
  return request<any>("/evaluation/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id, split }),
  });
}

export async function fetchSubgroupAnalysis(split: string = "test", run?: string): Promise<any> {
  const qs = new URLSearchParams({ split });
  if (run) qs.set("run", run);
  return request<any>(`/subgroup/analysis?${qs.toString()}`);
}

export async function fetchUncertaintyCalibration(split: string = "test", run?: string): Promise<any> {
  const qs = new URLSearchParams({ split });
  if (run) qs.set("run", run);
  return request<any>(`/uncertainty/calibration?${qs.toString()}`);
}

export async function fetchBaselinesComparison(split: string = "test"): Promise<any> {
  return request<any>(`/baselines/comparison?split=${split}`);
}

export async function runPairedBootstrap(payload: {
  run_a: string;
  run_b: string;
  split: string;
  n_resamples: number;
  seed?: number;
}): Promise<any> {
  return request<any>("/statistics/bootstrap", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchPaperExport(run: string = "ablation_osga_full", split: string = "test", regenerate: boolean = false): Promise<any> {
  const qs = new URLSearchParams({ run, split, regenerate: String(regenerate) });
  return request<any>(`/export/paper-results?${qs.toString()}`);
}

export async function fetchSystemResources(): Promise<any> {
  return request<any>("/system/resources");
}
