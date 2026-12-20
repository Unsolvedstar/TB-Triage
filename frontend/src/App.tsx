import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchDemoCases,
  fetchDemoFiles,
  fetchInsights,
  fetchModelInfo,
  recalibrate,
  resetRecalibration,
  runTriage,
  submitFeedback,
  type DemoCase,
  type Insights,
  type ModelInfo,
  type TriageResult,
} from './api';
import { forecastQueue } from './forecast';
import './App.css';
import './polish.css';

function formatDays(d: number): string {
  if (d < 0.05) return 'same day';
  return `${d.toFixed(1)} days`;
}

function exportCsv(rows: TriageResult[]) {
  const header = ['rank', 'filename', 'tb_probability', 'threshold', 'flagged', 'borderline', 'warnings'];
  const lines = rows.map((r, i) =>
    [
      i + 1,
      `"${r.filename.replace(/"/g, '""')}"`,
      r.tb_probability.toFixed(4),
      r.threshold.toFixed(4),
      r.flagged_for_priority_review,
      r.borderline,
      `"${r.quality_warnings.join('; ').replace(/"/g, '""')}"`,
    ].join(','),
  );
  const blob = new Blob([[header.join(','), ...lines].join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'tb_triage_queue.csv';
  a.click();
  URL.revokeObjectURL(a.href);
}

function RecalibrationPanel({ info, onChanged }: { info: ModelInfo; onChanged: () => void }) {
  const [tb, setTb] = useState<File[]>([]);
  const [normal, setNormal] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const site = info.site_calibration;

  async function apply() {
    setBusy(true);
    setError(null);
    try {
      await recalibrate(tb, normal, info.target_sensitivity);
      onChanged();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function reset() {
    await resetRecalibration();
    setTb([]);
    setNormal([]);
    onChanged();
  }

  return (
    <div className="panel">
      <h2>Site calibration</h2>
      <p className="caption">
        Thresholds do not transfer between sites. Upload at least 20 confirmed TB and 20 confirmed
        normal films from your clinic to re-tune the flagging threshold.
      </p>
      {site ? (
        <>
          <p className="banner-ok">
            Calibrated on {site.n_tb} TB / {site.n_normal} normal films. Threshold{' '}
            {site.threshold.toFixed(3)} gives {(site.sensitivity * 100).toFixed(0)}% sensitivity /{' '}
            {(site.specificity * 100).toFixed(0)}% specificity on that set (in-sample estimate).
          </p>
          <button className="btn secondary" onClick={reset}>Revert to default threshold</button>
        </>
      ) : (
        <>
          <label className="file-label">
            Confirmed TB ({tb.length})
            <input
              type="file"
              accept="image/png,image/jpeg"
              multiple
              disabled={busy}
              onChange={(e) => setTb(Array.from(e.target.files ?? []))}
            />
          </label>
          <label className="file-label">
            Confirmed normal ({normal.length})
            <input
              type="file"
              accept="image/png,image/jpeg"
              multiple
              disabled={busy}
              onChange={(e) => setNormal(Array.from(e.target.files ?? []))}
            />
          </label>
          <button className="btn" disabled={busy || tb.length < 20 || normal.length < 20} onClick={apply}>
            {busy ? 'Calibrating…' : 'Calibrate threshold'}
          </button>
          {error && <p className="error-text">{error}</p>}
        </>
      )}
    </div>
  );
}

function Sidebar({
  info,
  infoError,
  onChanged,
}: {
  info: ModelInfo | null;
  infoError: string | null;
  onChanged: () => void;
}) {
  return (
    <aside className="sidebar">
      <h2>Model</h2>
      {infoError && <p className="error-text">{infoError}</p>}
      {info && (
        <>
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">Same-source AUC</span>
              <span className="metric-value">{info.test_auc.toFixed(3)}</span>
            </div>
            <div className="metric">
              <span className="metric-label">External AUC</span>
              <span className="metric-value">0.83–0.94</span>
            </div>
          </div>
          <p className="warning">
            The same-source figure is inflated by dataset shortcuts. On two unseen external sources the
            AUC was 0.83 (Montgomery) and 0.94 (Pakistan). Calibrate on local data before relying on
            the flags.
          </p>
          <p className="caption">
            Active threshold {info.active_threshold.toFixed(3)}
            {info.threshold_source === 'site'
              ? ' (site-calibrated)'
              : info.threshold_source === 'learned'
                ? ' (learned from reviewer feedback)'
                : ` (default, tuned for ~${(info.target_sensitivity * 100).toFixed(0)}% sensitivity)`}
            .
          </p>
          {!info.lung_crop_enabled && (
            <p className="warning">No lung-segmentation model found — running without lung-crop preprocessing.</p>
          )}
          <RecalibrationPanel info={info} onChanged={onChanged} />
        </>
      )}
    </aside>
  );
}

function FeedbackBar({ row, onSaved }: { row: TriageResult; onSaved: () => void }) {
  const [saved, setSaved] = useState<0 | 1 | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (row.scan_id === null) return <p className="caption">Sample film: feedback is not recorded.</p>;
  const scanId = row.scan_id;

  async function send(label: 0 | 1) {
    setError(null);
    try {
      await submitFeedback(scanId, label);
      setSaved(label);
      onSaved();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <div className="feedback-bar">
      <span>Reviewer outcome (tunes the flagging threshold):</span>
      <button className={`btn secondary${saved === 1 ? ' chosen' : ''}`} onClick={() => void send(1)}>
        Confirmed TB
      </button>
      <button className={`btn secondary${saved === 0 ? ' chosen' : ''}`} onClick={() => void send(0)}>
        Not TB
      </button>
      {saved !== null && <span className="caption">Saved.</span>}
      {error && <span className="error-text">{error}</span>}
    </div>
  );
}

function InsightsPanel({ insights }: { insights: Insights | null }) {
  if (!insights) return null;
  const { agreement, drift, arrival_forecast: fc } = insights;
  const pct = (v: number | null) => (v === null ? 'n/a' : `${(v * 100).toFixed(0)}%`);
  return (
    <section className="panel">
      <h3>What the app has learned</h3>
      <p className="caption">
        {insights.n_scans} films scored.{' '}
        {insights.threshold_source === 'learned'
          ? 'The flagging threshold is now tuned from reviewer-confirmed outcomes.'
          : insights.labels_needed_to_learn > 0
            ? `Confirm ${insights.labels_needed_to_learn} more case(s) of the rarer class (TB / not TB) and the threshold will tune itself.`
            : 'Using the current threshold.'}
      </p>
      {agreement && (
        <p>
          On {agreement.n_labeled} confirmed cases: sensitivity {pct(agreement.sensitivity)}, specificity{' '}
          {pct(agreement.specificity)}. Only reviewed films carry labels, so this can be biased.
        </p>
      )}
      {drift.status === 'drift' && (
        <p className="warning">
          Drift alert: flag rate moved from {pct(drift.baseline_flag_rate)} to {pct(drift.recent_flag_rate)} over
          recent films. Check for a new scanner, a changed patient mix, or a different image source.
        </p>
      )}
      {drift.status === 'stable' && (
        <p className="caption">
          Flag rate stable ({pct(drift.recent_flag_rate)} recent vs {pct(drift.baseline_flag_rate)} before).
        </p>
      )}
      {fc ? (
        <p className="caption">
          Expected volume next 7 days from {fc.history_days} days of history:{' '}
          {fc.next_days.map((d) => Math.round(d.expected)).join(', ')} films/day.
        </p>
      ) : (
        <p className="caption">Arrival forecast appears after 7 days of use.</p>
      )}
    </section>
  );
}

function ForecastPanel({ flaggedRate, learnedVolume }: { flaggedRate: number; learnedVolume: number | null }) {
  const [filmsPerDay, setFilmsPerDay] = useState(learnedVolume ? Math.round(learnedVolume) : 120);
  const [reviewsPerDay, setReviewsPerDay] = useState(80);
  const f = forecastQueue({ filmsPerDay, reviewsPerDay, flaggedRate });

  return (
    <section className="panel">
      <h3>Backlog forecast (30 days)</h3>
      <div className="forecast-inputs">
        <label>
          Films arriving / day
          <input type="number" min={0} value={filmsPerDay} onChange={(e) => setFilmsPerDay(+e.target.value)} />
        </label>
        <label>
          Films reviewed / day
          <input type="number" min={1} value={reviewsPerDay} onChange={(e) => setReviewsPerDay(+e.target.value)} />
        </label>
        <span className="caption">{learnedVolume ? 'Arrivals prefilled from your logged history. ' : ''}Flag rate from this batch: {(flaggedRate * 100).toFixed(0)}%</span>
      </div>
      {f.overCapacity ? (
        <p className="warning">Over capacity: about {Math.round(f.backlogFilms)} films unread after 30 days.</p>
      ) : (
        <p className="caption">Capacity covers arrivals; no backlog builds up.</p>
      )}
      <table className="forecast-table">
        <tbody>
          <tr>
            <td>Wait, first-come-first-served</td>
            <td>{formatDays(f.fifoWaitDays)}</td>
          </tr>
          <tr>
            <td>Wait, flagged films with triage</td>
            <td>{formatDays(f.flaggedWaitDays)}</td>
          </tr>
          <tr>
            <td>Wait, unflagged films with triage</td>
            <td>{formatDays(f.unflaggedWaitDays)}</td>
          </tr>
        </tbody>
      </table>
      <p className="caption">
        Simple steady-state model assuming this batch's flag rate holds. Illustrative, not a
        prediction for a specific site.
      </p>
    </section>
  );
}

export default function App() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [results, setResults] = useState<TriageResult[]>([]);
  const [selected, setSelected] = useState(0);
  const [scoring, setScoring] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);
  const [demoCases, setDemoCases] = useState<DemoCase[]>([]);
  const [dragging, setDragging] = useState(false);
  const [insights, setInsights] = useState<Insights | null>(null);

  const loadInfo = useCallback(() => {
    fetchModelInfo()
      .then((i) => {
        setModelInfo(i);
        setInfoError(null);
      })
      .catch((e: Error) => setInfoError(e.message));
  }, []);

  const loadInsights = useCallback(() => {
    fetchInsights()
      .then(setInsights)
      .catch(() => setInsights(null));
  }, []);

  const refreshLearning = useCallback(() => {
    loadInfo();
    loadInsights();
  }, [loadInfo, loadInsights]);

  useEffect(() => {
    loadInfo();
    loadInsights();
    fetchDemoCases()
      .then(setDemoCases)
      .catch(() => setDemoCases([]));
  }, [loadInfo, loadInsights]);

  const queue = useMemo(
    () => [...results].sort((a, b) => b.tb_probability - a.tb_probability),
    [results],
  );
  const flaggedCount = queue.filter((r) => r.flagged_for_priority_review).length;
  const current = queue[selected];

  async function score(files: File[], log = true) {
    if (files.length === 0) return;
    setScoring(true);
    setScoreError(null);
    try {
      setResults(await runTriage(files, log));
      if (log) loadInsights();
      setSelected(0);
    } catch (e) {
      setScoreError((e as Error).message);
      setResults([]);
    } finally {
      setScoring(false);
    }
  }

  async function loadDemo() {
    setScoring(true);
    setScoreError(null);
    try {
      const files = await fetchDemoFiles(demoCases);
      await score(files, false);
    } catch (e) {
      setScoreError((e as Error).message);
      setScoring(false);
    }
  }

  return (
    <div className="layout">
      <Sidebar info={modelInfo} infoError={infoError} onChanged={refreshLearning} />

      <main className="main">
        <header>
          <h1>🫁 TB Screening Triage</h1>
          <p className="disclaimer">
            Triage aid, not a diagnostic device. It re-orders the review queue; every film, flagged or
            not, still needs a clinician's read.
          </p>
        </header>

        <div
          className={`dropzone${dragging ? ' dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void score(Array.from(e.dataTransfer.files).filter((f) => f.type.startsWith('image/')));
          }}
        >
          <p>
            <strong>Drop chest X-rays here</strong> (PNG or JPEG), or
          </p>
          <input
            type="file"
            accept="image/png,image/jpeg"
            multiple
            disabled={scoring}
            onChange={(e) => void score(Array.from(e.target.files ?? []))}
          />
          {demoCases.length > 0 && (
            <p>
              <button className="btn secondary" disabled={scoring} onClick={() => void loadDemo()}>
                Try {demoCases.length} sample films
              </button>
              <span className="caption"> from an external hospital set the model never trained on</span>
            </p>
          )}
        </div>
        {scoring && (
          <p className="caption" role="status">
            Scoring films and generating heatmaps…
          </p>
        )}
        {scoreError && (
          <p className="error-text" role="alert">
            {scoreError}
          </p>
        )}

        {queue.length === 0 && !scoring && !scoreError && (
          <p className="caption">
            No films scored yet. Upload films or try the sample set to see the priority queue.
          </p>
        )}

        {queue.length > 0 && (
          <>
            <div className="queue-header">
              <h2>
                Priority queue — {flaggedCount} of {queue.length} flagged
              </h2>
              <div>
                <button className="btn secondary" onClick={() => exportCsv(queue)}>
                  Export CSV
                </button>{' '}
                <button className="btn secondary" onClick={() => window.print()}>
                  Print
                </button>
              </div>
            </div>
            <table className="queue-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>File</th>
                  <th>TB probability</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {queue.map((row, i) => (
                  <tr
                    key={row.filename + i}
                    className={i === selected ? 'selected' : ''}
                    onClick={() => setSelected(i)}
                  >
                    <td>{i + 1}</td>
                    <td>{row.filename}</td>
                    <td>
                      <div className="prob-bar-track">
                        <div className="prob-bar-fill" style={{ width: `${row.tb_probability * 100}%` }} />
                        <span className="prob-bar-label">{(row.tb_probability * 100).toFixed(1)}%</span>
                      </div>
                    </td>
                    <td>
                      {row.flagged_for_priority_review && <span className="badge flagged">Flagged</span>}
                      {row.borderline && <span className="badge borderline">Borderline</span>}
                      {row.unfamiliar && <span className="badge unfamiliar">Unfamiliar</span>}
                      {row.quality_warnings.length > 0 && <span className="badge warn">Check image</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {current && (
              <section className="case-detail">
                <h3>
                  Case detail: <code>{current.filename}</code>
                </h3>
                <div className="image-pair">
                  <figure>
                    <img src={current.original_image} alt="Original X-ray" />
                    <figcaption>Original</figcaption>
                  </figure>
                  <figure>
                    <img src={current.overlay_image} alt="Grad-CAM overlay" />
                    <figcaption>Grad-CAM (model attention)</figcaption>
                  </figure>
                </div>
                <p className={current.flagged_for_priority_review ? 'banner-flagged' : 'banner-ok'}>
                  {current.flagged_for_priority_review
                    ? `⚠️ FLAGGED FOR PRIORITY REVIEW — TB probability: ${(current.tb_probability * 100).toFixed(1)}%`
                    : `Not flagged — TB probability: ${(current.tb_probability * 100).toFixed(1)}%`}{' '}
                  (threshold {(current.threshold * 100).toFixed(1)}%
                  {current.threshold_source === 'site'
                    ? ', site-calibrated'
                    : current.threshold_source === 'learned'
                      ? ', learned from feedback'
                      : ''})
                </p>
                <FeedbackBar key={current.scan_id ?? current.filename} row={current} onSaved={refreshLearning} />
                {current.borderline && (
                  <p className="warning">
                    Borderline: the score is close to the threshold, so treat this call as uncertain.
                  </p>
                )}
                {current.unfamiliar && (
                  <p className="warning">
                    Unfamiliar image: this film looks unlike the data the model was trained on, so the TB
                    score is less reliable. Prioritise a human read.
                  </p>
                )}
                {current.quality_warnings.map((w) => (
                  <p className="warning" key={w}>
                    {w}
                  </p>
                ))}
              </section>
            )}

            <InsightsPanel insights={insights} />
            <ForecastPanel
              key={insights?.arrival_forecast?.mean_per_day ?? 'default'}
              flaggedRate={flaggedCount / queue.length}
              learnedVolume={insights?.arrival_forecast?.mean_per_day ?? null}
            />
          </>
        )}
      </main>
    </div>
  );
}
