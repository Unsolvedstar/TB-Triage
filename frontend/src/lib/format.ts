import type { Case } from '../api';

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(digits)}%`;

/** Percent with enough precision that small thresholds don't round to 0%. */
export const pctFine = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : pct(v, v < 0.01 ? 2 : v < 0.1 ? 1 : 0);

export function relativeTime(ts: number, now = Date.now() / 1000): string {
  const s = Math.max(0, now - ts);
  if (s < 45) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 86400 * 7) return `${Math.round(s / 86400)} d ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

export const dateTime = (ts: number) =>
  new Date(ts * 1000).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });

export function hours(h: number | null | undefined): string {
  if (h === null || h === undefined) return '—';
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min`;
  if (h < 48) return `${h.toFixed(h < 10 ? 1 : 0)} h`;
  return `${(h / 24).toFixed(1)} d`;
}

export function dicomDate(d: string | null): string | null {
  if (!d || d.length !== 8) return d;
  const dt = new Date(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8));
  return Number.isNaN(dt.getTime()) ? d : dt.toLocaleDateString(undefined, { dateStyle: 'medium' });
}

/** The name a reviewer recognises: patient ID / accession for DICOM, file name otherwise. */
export function caseTitle(c: Case): string {
  return c.patient_id ?? c.filename;
}

export function caseSubtitle(c: Case): string {
  const parts: string[] = [];
  if (c.patient_id) parts.push(c.filename);
  if (c.accession) parts.push(`Acc ${c.accession}`);
  if (c.view_position) parts.push(c.view_position);
  return parts.join(' · ');
}
