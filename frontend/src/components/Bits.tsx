import type { Case } from '../api';
import { pct, pctFine } from '../lib/format';
import { Icon } from './Icon';

/** TB probability as a bar with the active threshold marked, so "how far over" is visible at a glance. */
export function ScoreBar({ p, threshold, flagged }: { p: number; threshold: number; flagged: boolean }) {
  return (
    <div className="score" aria-label={`TB score ${pct(p)}, threshold ${pctFine(threshold)}`}>
      <div className="score-track">
        <div className={`score-fill${flagged ? ' flagged' : ''}`} style={{ width: `${Math.max(2, p * 100)}%` }} />
        <div className="score-tick" style={{ left: `calc(${threshold * 100}% - 1px)` }} />
      </div>
      <span className="score-val">{pct(p)}</span>
    </div>
  );
}

export function CaseBadges({ c, compact = false }: { c: Case; compact?: boolean }) {
  if (c.status === 'queued' || c.status === 'processing') {
    return (
      <span className="pill">
        <span className="spinner" style={{ width: 10, height: 10, borderWidth: 1.5 }} />
        {c.status === 'queued' ? 'Queued' : 'Scoring'}
      </span>
    );
  }
  if (c.status === 'error') {
    return (
      <span className="pill critical" title={c.error ?? undefined}>
        <Icon name="xCircle" size={12} /> Could not score
      </span>
    );
  }
  return (
    <>
      {c.flagged && (
        <span className="pill critical">
          <Icon name="flag" size={12} /> Priority
        </span>
      )}
      {c.lung_changes && (
        <span className="pill info">
          <Icon name="lungs" size={12} /> Lung changes
        </span>
      )}
      {c.borderline && (
        <span className="pill warning">
          <Icon name="help" size={12} /> Borderline
        </span>
      )}
      {c.unfamiliar && (
        <span className="pill serious">
          <Icon name="alert" size={12} /> Unfamiliar
        </span>
      )}
      {c.warnings.length > 0 && (
        <span className="pill warning" title={c.warnings.join('\n')}>
          <Icon name="image" size={12} /> {compact ? 'Check' : 'Check image'}
        </span>
      )}
      {c.is_sample && <span className="pill">Sample</span>}
    </>
  );
}

export function ReviewBadge({ c }: { c: Case }) {
  if (c.review_label === 1)
    return (
      <span className="pill critical">
        <Icon name="check" size={12} /> TB confirmed
      </span>
    );
  if (c.review_label === 0)
    return (
      <span className="pill good">
        <Icon name="check" size={12} /> Not TB
      </span>
    );
  return null;
}
