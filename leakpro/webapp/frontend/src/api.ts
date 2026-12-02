/** Typed fetch wrappers for the LeakPro backend API. */

const BASE = "";
const TOKEN_KEY = "leakpro_api_token";

/**
 * The backend requires a bearer token on every /jobs request. It prints one at
 * startup (or reads LEAKPRO_WEBAPP_TOKEN). We keep it in localStorage and ask
 * for it once per browser.
 */
export function getToken(): string {
  let token = localStorage.getItem(TOKEN_KEY);
  if (!token) {
    token = window.prompt("LeakPro API token (printed in the backend log at startup):") ?? "";
    if (token) localStorage.setItem(TOKEN_KEY, token);
  }
  return token;
}

export function clearToken(): void {
  localStorage.removeItem(TOKEN_KEY);
}

/**
 * Log-stream WebSocket URL for a job. Browsers cannot set an Authorization
 * header on a WebSocket, so the backend takes the token as a query parameter
 * on this one route. Every caller must go through here so an auth change
 * cannot miss a call site again.
 *
 * Every socket gets every line of the job's log. `since` (the `log_seq` returned by /train or
 * /start) starts the stream at that run, so lines of earlier runs (e.g. an old __TRAIN_DONE__)
 * are not replayed; without it the whole buffered history comes first.
 *
 * `kind`: an "audit" socket gets __STATUS__ lines and is closed by the server once the job is done
 * or failed. A "train" socket follows the log only (training never changes the job status), so it
 * stays open, even on a job whose audit already finished, until the caller closes it.
 */
export function logsSocketUrl(jobId: string, since?: number | null, kind: "audit" | "train" = "audit"): string {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const from = since != null ? `&since=${since}` : "";
  return `${scheme}://${location.host}/jobs/${jobId}/logs?token=${encodeURIComponent(getToken())}${from}&kind=${kind}`;
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  return { Authorization: `Bearer ${getToken()}`, ...(extra ?? {}) };
}

/** A failed request: `message` is the response body (see errorDetail), `status` the HTTP status. */
export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (res.status === 401) {
    // Stale or wrong token — drop it so the next call re-prompts.
    clearToken();
    throw new ApiError(401, "Unauthorized: check the API token printed in the backend log.");
  }
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json();
}

async function post<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(BASE + path, {
    method: "POST",
    headers: authHeaders(body ? { "Content-Type": "application/json" } : undefined),
    body: body ? JSON.stringify(body) : undefined,
  });
  return handle<T>(res);
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(BASE + path, { headers: authHeaders() });
  return handle<T>(res);
}

async function upload<T>(path: string, file: File, extra?: Record<string, string>): Promise<T> {
  const fd = new FormData();
  fd.append("file", file);
  const url = extra
    ? BASE + path + "?" + new URLSearchParams(extra).toString()
    : BASE + path;
  const res = await fetch(url, { method: "POST", body: fd, headers: authHeaders() });
  return handle<T>(res);
}

// ---------------------------------------------------------------------------

export const api = {
  createJob: () => post<{ job_id: string; status: string; created_at: string }>("/jobs"),
  listJobs: () => get<JobListItem[]>("/jobs"),
  // Deletes the job and all its files on the server (409 while an audit or training is queued/running).
  deleteJob: (id: string) =>
    fetch(`${BASE}/jobs/${id}`, { method: "DELETE", headers: authHeaders() }).then((r) => handle<{ ok: boolean }>(r)),
  // log_seq: where the job's log stands now (a `since` for logsSocketUrl).
  getStatus: (id: string) =>
    get<{ job_id: string; status: string; error?: string; queue_position?: number | null; log_seq: number }>(
      `/jobs/${id}/status`),

  // Step 1
  uploadData: (id: string, file: File) => upload<DataMeta>(`/jobs/${id}/upload/data`, file),
  setDataPath: (id: string, path: string) =>
    post<DataMeta>(`/jobs/${id}/data-path`, { path }),

  // Step 2
  setHandlerConfig: (id: string, config: HandlerConfig) =>
    post(`/jobs/${id}/handler-config`, config),

  // Step 1 (dataset handler)
  uploadDatasetHandler: (id: string, file: File) =>
    upload(`/jobs/${id}/upload/dataset-handler`, file),
  setDatasetHandlerPath: (id: string, path: string) =>
    post(`/jobs/${id}/dataset-handler-path`, { path }),

  // Step 3
  uploadArch: (id: string, file: File) => upload(`/jobs/${id}/upload/arch`, file),
  setArchPath: (id: string, path: string) => post(`/jobs/${id}/arch-path`, { path }),
  uploadHandler: (id: string, file: File) => upload(`/jobs/${id}/upload/handler`, file),
  setHandlerPath: (id: string, path: string) => post(`/jobs/${id}/handler-path`, { path }),
  setArchConfig: (id: string, config: ArchConfig) => post(`/jobs/${id}/arch-config`, config),

  // Step 4
  uploadWeights: (id: string, modelName: string, file: File) =>
    upload(`/jobs/${id}/upload/weights`, file, { model_name: modelName }),
  setWeightsPath: (id: string, modelName: string, path: string) =>
    post(`/jobs/${id}/weights-path`, { model_name: modelName, path }),
  uploadModelMetadata: (id: string, modelName: string, file: File) =>
    upload(`/jobs/${id}/upload/model-metadata`, file, { model_name: modelName }),
  setMetadataPath: (id: string, modelName: string, path: string) =>
    post(`/jobs/${id}/model-metadata-path`, { model_name: modelName, path }),
  validateModelMetadata: (id: string, modelName: string) =>
    post<MetaValidationResult>(`/jobs/${id}/validate/model-metadata?model_name=${encodeURIComponent(modelName)}`),
  checkCompat: (id: string, modelName: string) =>
    post<CompatResult>(`/jobs/${id}/check?model_name=${encodeURIComponent(modelName)}`),
  removeModel: (id: string, modelName: string) =>
    fetch(`/jobs/${id}/models/${encodeURIComponent(modelName)}`, {
      method: "DELETE",
      headers: authHeaders(),
    }).then((r) => handle<unknown>(r)),
  trainModel: (id: string, params: TrainParams) =>
    post<QueuedResponse & { model_name: string }>(`/jobs/${id}/train`, params),
  // Only a training that is still queued can be cancelled (409 once it runs).
  cancelTraining: (id: string, modelName: string) =>
    post<{ ok: boolean }>(`/jobs/${id}/models/${encodeURIComponent(modelName)}/cancel`),

  // Step 5
  setAttackConfig: (id: string, configs: ModelAttackConfig[]) =>
    post(`/jobs/${id}/attack-config`, configs),

  // Step 6
  startAudit: (id: string) => post<QueuedResponse>(`/jobs/${id}/start`),
  // Only an audit that is still queued can be cancelled (409 once it runs).
  cancelAudit: (id: string) => post<{ ok: boolean; status: string }>(`/jobs/${id}/cancel`),

  // Step 7
  getResults: (id: string) => get<{ job_id: string; results: ModelResult[] }>(`/jobs/${id}/results`),
  // Risk assessment. All scoring happens in leakpro/risk on the backend; this posts the declared
  // use-case profile and renders whatever comes back.
  assessRisk: (id: string, profile: RiskRequest) => post<RiskResponse>(`/jobs/${id}/risk`, profile),
  getSampleData: (jobId: string, index: number) =>
    get<{ index: number; label: number; features: number[]; feature_names?: string[] }>(`/jobs/${jobId}/sample_data/${index}`),
  // An <img src> cannot carry the Authorization header, so fetch the PNG with
  // the token and hand back an object URL (caller revokes it).
  getSampleImageUrl: async (jobId: string, index: number): Promise<string> => {
    const res = await fetch(`${BASE}/jobs/${jobId}/sample_image/${index}`, { headers: authHeaders() });
    if (res.status === 401) { clearToken(); throw new Error("Unauthorized"); }
    if (!res.ok) throw new Error(await res.text());
    return URL.createObjectURL(await res.blob());
  },
};

/** The server's `detail` text from a failed request (e.g. a 409 or 429), else the raw message. */
export function errorDetail(e: unknown): string {
  const msg = e instanceof Error ? e.message : String(e);
  try {
    const parsed = JSON.parse(msg);
    if (parsed && typeof parsed.detail === "string") return parsed.detail;
  } catch { /* not JSON */ }
  return msg;
}

// ---------------------------------------------------------------------------
// Types (mirrors backend models.py)
// ---------------------------------------------------------------------------

/**
 * Training and audits wait for a worker; queue_position is 1 for the next one to start.
 * log_seq is where this run's lines start in the job log (pass it to logsSocketUrl).
 */
export interface QueuedResponse {
  ok: boolean;
  status: string;
  queue_position?: number | null;
  log_seq?: number;
}

export interface DataMeta {
  data_type: string;
  shape: number[];
  n_samples: number;
  n_classes?: number;
  dtype: string;
  class_distribution?: Record<string, number>;
  label_column?: string;
}

export interface HandlerConfig {
  preset?: string;
  data_type: string;
  shape: number[];
  n_classes: number;
  normalise_mean?: number[];
  normalise_std?: number[];
  label_column?: string;
}

export interface ArchConfig {
  preset?: string;
  arch_filename?: string;
  handler_filename?: string;
}

export interface CompatResult {
  ok: boolean;
  input_shape?: number[];
  output_shape?: number[];
  param_count?: number;
  error?: string;
  sample_outputs?: Array<{ sample: number; top1_class: number; confidence: number; true_label: number | null }>;
  sample_error?: string;
}

export interface MetaValidationResult {
  ok: boolean;
  present_fields: string[];
  missing_fields: string[];
  // Fields that are present but fail validation (e.g. train_result.accuracy > 1), or unknown extra keys.
  invalid_fields?: string[];
  error?: string;
}

export interface TrainParams {
  name: string;
  epochs: number;
  learning_rate: number;
  batch_size: number;
  optimizer: string;
  f_train: number;
  f_test: number;
  dpsgd: boolean;
  target_epsilon?: number;
  target_delta?: number;
  max_grad_norm?: number;
  virtual_batch_size?: number;
  accountant?: string;
}

export interface AttackParams {
  attack: string;
  params: Record<string, unknown>;
}

export interface ModelAttackConfig {
  model_name: string;
  attacks: AttackParams[];
}

export interface AttackResult {
  attack_name: string;
  roc_auc?: number;
  tpr_at_fpr: Record<string, number>;
  fpr?: number[];
  tpr?: number[];
  signal_values?: number[];
  true_labels?: number[];
  audit_indices?: number[] | null;  // population index per signal entry
}

export interface JobListItem {
  job_id: string;
  status: string;
  created_at: string;
  model_names: string[];
  attacks_per_model?: Record<string, string[]>;
}

export interface TrainMeta {
  epochs?: number;
  learning_rate?: number;
  batch_size?: number;
  optimizer?: string;
  f_train?: number;
  f_test?: number;
  target_delta?: number;
  max_grad_norm?: number;
  virtual_batch_size?: number;
  data_type?: string;
  data_shape?: number[];
  n_classes?: number;
  n_samples?: number;
}

export interface ModelResult {
  model_name: string;
  source: string;
  dpsgd: boolean;
  target_epsilon?: number;
  train_accuracy?: number;
  test_accuracy?: number;
  model_class?: string;
  job_id?: string;
  train_meta?: TrainMeta;
  num_train?: number;
  attacks: AttackResult[];
  /** Measured block per operating point, keyed by String(alpha). Computed by leakpro.risk on the backend. */
  measured?: Record<string, MeasuredAtAlpha>;
}

// ---------------------------------------------------------------------------
// Risk assessment (mirrors leakpro/risk/schemas.py and backend models.py)
// ---------------------------------------------------------------------------

/** Declared harm parameters. Field names follow Sion et al.'s Loss Magnitude decomposition. */
export interface RiskRequest {
  model_name?: string;
  tolerated_fpr: number;          // alpha; required on purpose, no default
  attacker_prior?: number;        // pi
  n_subjects?: number;            // NDS
  records_per_subject?: number;   // NR
  data_type_sensitivity?: number; // DTS
  subject_type_weight?: number;   // DST
  cost_per_exposed_subject?: number;
  extrapolate_to_population?: boolean;
  notes?: string;
}

export interface RiskMeasured {
  attack_name: string;
  operating_point: number;
  success_rate: number;
  advantage: number;
  lift: number;
  resolvable: boolean;
  roc_auc?: number;
  n_members_audit: number;
  n_non_members_audit: number;
  n_exposed_audit?: number;
  min_resolvable_fpr: number;
}

/** Either the strongest attack's measured block (plus why others were skipped), or why none could be measured. */
export type MeasuredAtAlpha =
  | { measured: RiskMeasured; skipped: string[]; below_chance: string[]; error?: undefined }
  | { error: string; measured?: undefined; skipped?: undefined; below_chance?: undefined };

export interface RiskCombined {
  ppv?: number;
  ppv_balanced?: number;
  gamma: number;
  loss_magnitude?: number;
  loss_event_frequency: number;
  risk?: number;
  expected_exposed_subjects?: number;
  expected_cost?: number;
  extrapolated_exposed_records?: number;
  vulnerability_band?: string;
}

export interface RiskAssessment {
  measured: RiskMeasured;
  declared: Record<string, unknown> & { n_subjects?: number; n_subjects_source: string; attacker_prior: number };
  combined: RiskCombined;
  assumptions: string[];
  warnings: string[];
  policy_version: string;
  leakpro_version: string;
}

export interface RiskResponse {
  job_id: string;
  assessments: Record<string, RiskAssessment>;
  unassessable: Record<string, string>;
}
