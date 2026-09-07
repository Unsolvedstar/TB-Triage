import { useEffect, useMemo, useState } from 'react';
import { fetchModelInfo, runTriage, type ModelInfo, type TriageResult } from './api';
import './App.css';

function Sidebar({ info, infoError }: { info: ModelInfo | null; infoError: string | null }) {
  return (
    <aside className="sidebar">
      <h2>Model</h2>
      {infoError && <p className="error-text">{infoError}</p>}
      {info && (
        <>
          <div className="metric">
            <span className="metric-label">Test-set AUC</span>
            <span className="metric-value">{info.test_auc.toFixed(3)}</span>
          </div>
          <div className="metric-row">
            <div className="metric">
              <span className="metric-label">Sensitivity</span>
              <span className="metric-value">{info.test_sensitivity_at_threshold.toFixed(3)}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Specificity</span>
              <span className="metric-value">{info.test_specificity_at_threshold.toFixed(3)}</span>
            </div>
          </div>
          <p className="caption">
            Triage threshold {info.triage_threshold.toFixed(3)}, tuned for ~
            {(info.target_sensitivity * 100).toFixed(0)}% sensitivity on held-out validation data.
          </p>
          {!info.lung_crop_enabled && (
            <p className="warning">No lung-segmentation model found — running without lung-crop preprocessing.</p>
          )}
        </>
      )}
    </aside>
  );
}

export default function App() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [results, setResults] = useState<TriageResult[]>([]);
  const [selected, setSelected] = useState(0);
  const [scoring, setScoring] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);

  useEffect(() => {
    fetchModelInfo()
      .then(setModelInfo)
      .catch((e: Error) => setInfoError(e.message));
  }, []);

  const queue = useMemo(
    () => [...results].sort((a, b) => b.tb_probability - a.tb_probability),
    [results],
  );
  const flaggedCount = queue.filter((r) => r.flagged_for_priority_review).length;
  const current = queue[selected];

  async function handleFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setScoring(true);
    setScoreError(null);
    try {
      const scored = await runTriage(Array.from(fileList));
      setResults(scored);
      setSelected(0);
    } catch (e) {
      setScoreError((e as Error).message);
      setResults([]);
    } finally {
      setScoring(false);
    }
  }

  return (
    <div className="layout">
      <Sidebar info={modelInfo} infoError={infoError} />

      <main className="main">
        <header>
          <h1>🫁 TB Screening Triage</h1>
          <p className="caption">
            Flags chest X-rays with TB-suggestive findings for priority radiologist review. This is
            a triage aid, not a diagnostic device — every flagged and unflagged case still requires
            clinical review.
          </p>
        </header>

        <input
          type="file"
          accept="image/png,image/jpeg"
          multiple
          disabled={scoring}
          onChange={(e) => handleFiles(e.target.files)}
        />
        {scoring && <p className="caption">Scoring…</p>}
        {scoreError && <p className="error-text">{scoreError}</p>}

        {queue.length > 0 && (
          <>
            <h2>
              Priority queue — {flaggedCount} of {queue.length} flagged for priority review
            </h2>
            <table className="queue-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>File</th>
                  <th>TB probability</th>
                  <th>Flagged</th>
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
                    <td>{row.flagged_for_priority_review ? '✓' : ''}</td>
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
                    : `Not flagged — TB probability: ${(current.tb_probability * 100).toFixed(1)}%`}
                </p>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}
