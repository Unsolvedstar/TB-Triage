export type ThresholdSource = 'default' | 'learned' | 'site';

export interface Calibration {
  threshold: number;
  sensitivity: number;
  specificity: number;
  n_tb: number;
  n_normal: number;
  target_sensitivity?: number;
  /** Films uploaded for it ("site") or cases confirmed in the worklist ("learned"). */
  source?: 'learned' | 'site';
  calibrated_at?: number;
  accepted_by?: string | null;
  model_version?: string;
}

/** A threshold that the site's own films suggest, and what it changes. It is not in use until somebody accepts it. */
export interface Suggestion extends Calibration {
  source: 'learned' | 'site';
  target_sensitivity: number;
  /** The threshold in use, on the same films. */
  now: { sensitivity: number; specificity: number };
  /** Films that no reviewer has signed off yet. */
  waiting: { films: number; flagged_now: number; flagged: number };
}

export interface ExternalSummary {
  n: number;
  auc: number | null;
  auc_ci95: [number, number] | null;
}

export interface ModelInfo {
  architecture: string;
  version: string;
  test_auc: number | null;
  test_sensitivity_at_threshold: number;
  test_specificity_at_threshold: number;
  triage_threshold: number;
  target_sensitivity: number;
  lung_crop_enabled: boolean;
  ood_enabled: boolean;
  lung_check_enabled: boolean;
  active_threshold: number;
  threshold_source: ThresholdSource;
  /** The threshold that somebody accepted for this site. */
  site_calibration: Calibration | null;
  /** Accepted for a different model: kept for reference, not applied. */
  stale_site_calibration?: Calibration | null;
  external_validation: Record<string, ExternalSummary> | null;
}

export type CaseStatus = 'queued' | 'processing' | 'done' | 'error';

export interface Case {
  id: number;
  created_at: number;
  filename: string;
  source_format: string | null;
  is_sample: boolean;
  patient_id: string | null;
  accession: string | null;
  study_date: string | null;
  view_position: string | null;
  patient_sex: string | null;
  patient_age: string | null;
  width: number | null;
  height: number | null;
  status: CaseStatus;
  error: string | null;
  probability: number | null;
  threshold: number;
  flagged: boolean;
  borderline: boolean;
  unfamiliar: boolean | null;
  ood_distance: number | null;
  /** Second check: the film does not look healthy. Null on films flagged as TB and films it has not seen. */
  lung_changes: boolean | null;
  warnings: string[];
  model_version: string | null;
  scored_at: number | null;
  review_label: 0 | 1 | null;
  review_note: string | null;
  reviewer: string | null;
  reviewed_at: number | null;
}

export interface CaseList {
  cases: Case[];
  counts: Record<CaseStatus, number>;
  threshold: number;
  threshold_source: ThresholdSource;
}

export interface UploadResult {
  created: Case[];
  rejected: { filename: string; error: string }[];
}

export interface DayVolume {
  date: string;
  received: number;
  flagged: number;
  reviewed: number;
}

export interface HistogramBin {
  lo: number;
  hi: number;
  tb: number;
  not_tb: number;
  unreviewed: number;
}

export interface Insights {
  n_scans: number;
  threshold_source: ThresholdSource | null;
  threshold?: number;
  agreement: { n_labeled: number; sensitivity: number | null; specificity: number | null } | null;
  drift: {
    status: 'insufficient_data' | 'stable' | 'drift';
    recent_flag_rate: number | null;
    baseline_flag_rate: number | null;
  };
  arrival_forecast: {
    history_days: number;
    mean_per_day: number;
    next_days: { date: string; expected: number }[];
  } | null;
  labeled: { tb: number; not_tb: number };
  /** Confirmed films needed before they suggest a threshold. */
  needed: { tb: number; not_tb: number };
  suggestions: Suggestion[];
  daily_volume: DayVolume[];
  score_histogram: HistogramBin[];
  turnaround: {
    median_hours_flagged: number | null;
    median_hours_unflagged: number | null;
    n_reviewed_flagged: number;
    n_reviewed_unflagged: number;
    waiting_flagged: number;
    waiting_unflagged: number;
  } | null;
}

export interface EvalReport {
  n: number;
  n_tb: number;
  n_not_tb: number;
  threshold: number;
  sensitivity: number;
  specificity: number;
  flagged_fraction: number;
  auc?: number;
  auc_ci95?: [number, number];
  sensitivity_ci95?: [number, number];
  specificity_ci95?: [number, number];
  operating_points?: Record<string, { threshold: number; sensitivity: number; specificity: number; flagged_fraction: number }>;
  flag_rate_by_subgroup?: Record<string, { n: number; flag_rate: number }>;
  auc_within_source?: Record<string, { n: number; n_tb: number; auc: number; auc_ci95: [number, number] }>;
}

export interface ModelCard {
  config: Record<string, unknown> & {
    architecture: string;
    version?: string;
    training?: { method?: string; sources?: Record<string, number>; n_train?: number; lowres_copies?: { per_class: number; side_px: number }; [k: string]: unknown };
  };
  evaluation: Record<string, EvalReport> | null;
  previous: { version: string; evaluation: Record<string, EvalReport> } | null;
  lung_check: LungCheck | null;
}

/** The second check, "lung changes" or not, and how it did beside the TB model on films neither learned from. */
export interface LungCheck {
  tb_model: string;
  trained_on: string;
  results: { group: string; films: number; flagged: number; labelled: number }[];
}

async function unwrap<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${res.status})`);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export const api = {
  health: () => fetch('/api/health').then(unwrap<{ model_loaded: boolean; error: string | null }>),
  modelInfo: () => fetch('/api/model-info').then(unwrap<ModelInfo>),
  modelCard: () => fetch('/api/model-card').then(unwrap<ModelCard>),
  cases: () => fetch('/api/cases').then(unwrap<CaseList>),
  insights: () => fetch('/api/insights').then(unwrap<Insights>),

  upload(files: File[]): Promise<UploadResult> {
    const form = new FormData();
    for (const f of files) form.append('files', f, f.name);
    return fetch('/api/cases', { method: 'POST', body: form }).then(unwrap<UploadResult>);
  },
  loadSamples: () => fetch('/api/cases/samples', { method: 'POST' }).then(unwrap<UploadResult>),
  deleteSamples: () => fetch('/api/cases/samples', { method: 'DELETE' }).then(unwrap<{ deleted: number }>),
  rescoreAll: () => fetch('/api/cases/rescore', { method: 'POST' }).then(unwrap<{ requeued: number }>),
  deleteCase: (id: number) => fetch(`/api/cases/${id}`, { method: 'DELETE' }).then(unwrap<void>),
  review: (id: number, label: 0 | 1 | null, note: string | null, reviewer: string | null) =>
    fetch(`/api/cases/${id}/review`, { method: 'PUT', ...json({ label, note, reviewer }) }).then(unwrap<Case>),

  recalibrate(tb: File[], normal: File[], targetSensitivity: number): Promise<Suggestion & { skipped: number }> {
    const form = new FormData();
    for (const f of tb) form.append('tb_files', f);
    for (const f of normal) form.append('normal_files', f);
    form.append('target_sensitivity', String(targetSensitivity));
    return fetch('/api/recalibrate', { method: 'POST', body: form }).then(unwrap<Suggestion & { skipped: number }>);
  },
  discardUploadedFilms: () => fetch('/api/recalibrate', { method: 'DELETE' }).then(unwrap<void>),
  /** Sends the number that was on the screen, so that nobody accepts one they have not seen. */
  acceptThreshold: ({ source, threshold }: Suggestion, acceptedBy: string | null) =>
    fetch('/api/threshold', { method: 'PUT', ...json({ source, threshold, accepted_by: acceptedBy }) }).then(unwrap<void>),
  resetThreshold: () => fetch('/api/threshold', { method: 'DELETE' }).then(unwrap<void>),
};

export const imageUrl = (c: Case, kind: 'original' | 'heatmap' | 'model_input') =>
  `/api/cases/${c.id}/image/${kind}?v=${c.scored_at ?? c.created_at}`;

export const exportUrl = '/api/cases/export.csv';
