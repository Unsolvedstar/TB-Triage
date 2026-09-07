export interface ModelInfo {
  architecture: string;
  test_auc: number;
  test_sensitivity_at_threshold: number;
  test_specificity_at_threshold: number;
  triage_threshold: number;
  target_sensitivity: number;
  lung_crop_enabled: boolean;
}

export interface TriageResult {
  filename: string;
  tb_probability: number;
  threshold: number;
  flagged_for_priority_review: boolean;
  original_image: string;
  overlay_image: string;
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

export function runTriage(files: File[]): Promise<TriageResult[]> {
  const form = new FormData();
  for (const file of files) form.append('files', file);
  return fetch('/api/triage', { method: 'POST', body: form }).then(unwrap<TriageResult[]>);
}
