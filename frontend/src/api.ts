export interface SiteCalibration {
  threshold: number;
  sensitivity: number;
  specificity: number;
  n_tb: number;
  n_normal: number;
  target_sensitivity: number;
}

export interface ModelInfo {
  architecture: string;
  test_auc: number;
  test_sensitivity_at_threshold: number;
  test_specificity_at_threshold: number;
  triage_threshold: number;
  target_sensitivity: number;
  lung_crop_enabled: boolean;
  active_threshold: number;
  threshold_source: 'default' | 'learned' | 'site';
  site_calibration: SiteCalibration | null;
  learned_calibration: SiteCalibration | null;
}

export interface TriageResult {
  filename: string;
  tb_probability: number;
  threshold: number;
  flagged_for_priority_review: boolean;
  borderline: boolean;
  unfamiliar: boolean | null;
  ood_distance: number | null;
  quality_warnings: string[];
  site_calibrated: boolean;
  threshold_source: 'default' | 'learned' | 'site';
  scan_id: number | null;
  original_image: string;
  overlay_image: string;
}

export interface DemoCase {
  id: number;
  label_name: string;
}

async function unwrap<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed: ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export function fetchModelInfo(): Promise<ModelInfo> {
  return fetch('/api/model-info').then(unwrap<ModelInfo>);
}

export function runTriage(files: File[], log = true): Promise<TriageResult[]> {
  const form = new FormData();
  for (const file of files) form.append('files', file);
  return fetch(`/api/triage?log=${log}`, { method: 'POST', body: form }).then(unwrap<TriageResult[]>);
}

export function fetchDemoCases(): Promise<DemoCase[]> {
  return fetch('/api/demo-cases').then(unwrap<DemoCase[]>);
}

export async function fetchDemoFiles(cases: DemoCase[]): Promise<File[]> {
  return Promise.all(
    cases.map(async (c, i) => {
      const res = await fetch(`/api/demo-cases/${c.id}/image`);
      if (!res.ok) throw new Error(`Could not load demo case ${c.id}`);
      const blob = await res.blob();
      // Filenames are deliberately neutral so the label is not shown to the viewer.
      return new File([blob], `demo_case_${i + 1}.jpg`, { type: blob.type || 'image/jpeg' });
    }),
  );
}

export function recalibrate(
  tbFiles: File[],
  normalFiles: File[],
  targetSensitivity: number,
): Promise<SiteCalibration> {
  const form = new FormData();
  for (const f of tbFiles) form.append('tb_files', f);
  for (const f of normalFiles) form.append('normal_files', f);
  form.append('target_sensitivity', String(targetSensitivity));
  return fetch('/api/recalibrate', { method: 'POST', body: form }).then(unwrap<SiteCalibration>);
}

export function resetRecalibration(): Promise<void> {
  return fetch('/api/recalibrate', { method: 'DELETE' }).then(() => undefined);
}

export interface Insights {
  n_scans: number;
  threshold_source: 'default' | 'learned' | 'site';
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
  labels_needed_to_learn: number;
}

export function fetchInsights(): Promise<Insights> {
  return fetch('/api/insights').then(unwrap<Insights>);
}

export function submitFeedback(scanId: number, label: 0 | 1): Promise<void> {
  return fetch('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scan_id: scanId, label }),
  }).then(async (res) => {
    if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? 'Could not save feedback');
  });
}
