import { useCallback, useEffect, useRef, useState } from 'react';
import { api, exportUrl, type Calibration as Accepted, type Insights, type Suggestion } from '../api';
import { Icon } from '../components/Icon';
import { useToast } from '../components/Toasts';
import { dateTime, pct, pctFine } from '../lib/format';
import { acceptable, filesFromDrop, useApp } from '../lib/store';

const MIN = 20;
/** Confirmed TB films needed to find this share of TB, as tb_films_needed() in src/recalibrate.py. */
const tbNeeded = (aim: number) => Math.max(MIN, Math.ceil(1 / (1 - aim) - 1 - 1e-9));

const films = (c: Accepted) =>
  `${c.n_tb} TB and ${c.n_normal} not-TB films ${c.source === 'learned' ? 'confirmed in the worklist' : 'uploaded here'}`;

function FileBucket({ label, files, min, onFiles, disabled }: { label: string; files: File[]; min: number; onFiles: (f: File[]) => void; disabled: boolean }) {
  const [over, setOver] = useState(false);
  const ok = files.length >= min;
  return (
    <div
      className={`dropbox${ok ? ' ok' : ''}${over ? ' over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); e.stopPropagation(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={async (e) => {
        e.preventDefault();
        e.stopPropagation();
        setOver(false);
        onFiles(await acceptable(await filesFromDrop(e.dataTransfer)));
      }}
    >
      <b>{label}</b>
      <span className={ok ? '' : 'muted'} style={{ fontSize: 13 }}>
        {ok ? <><Icon name="check" size={13} /> </> : null}
        {files.length} film{files.length === 1 ? '' : 's'} selected{ok ? '' : ` · need at least ${min}`}
      </span>
      <label className="btn sm" style={{ marginTop: 4 }}>
        Choose files or drop a folder
        <input type="file" multiple hidden disabled={disabled} accept=".png,.jpg,.jpeg,.dcm,.dicom" onChange={(e) => onFiles(Array.from(e.target.files ?? []))} />
      </label>
    </div>
  );
}

/** What the suggested threshold would change, beside the one in use. A person decides. */
function SuggestedThreshold({ s, inUse, onAccept, onDiscard }: { s: Suggestion; inUse: number; onAccept: () => void; onDiscard?: () => void }) {
  const rows: [string, number, number, number][] = [
    ['Confirmed TB films flagged', s.n_tb, s.now.sensitivity * s.n_tb, s.sensitivity * s.n_tb],
    ['Confirmed not-TB films flagged', s.n_normal, (1 - s.now.specificity) * s.n_normal, (1 - s.specificity) * s.n_normal],
    ['Films waiting for a reader, flagged', s.waiting.films, s.waiting.flagged_now, s.waiting.flagged],
  ];
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3>{pctFine(s.threshold)} instead of {pctFine(inUse)}</h3>
          <div className="card-sub">From {films(s)}. Set to find {pct(s.target_sensitivity)} of TB films.</div>
        </div>
      </div>
      <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <table className="data-table">
          <thead>
            <tr><th /><th className="num">In use: {pctFine(inUse)}</th><th className="num">Suggested: {pctFine(s.threshold)}</th></tr>
          </thead>
          <tbody>
            {rows.map(([label, of, now, then]) => (
              <tr key={label}><td>{label}</td><td className="num">{Math.round(now)} of {of}</td><td className="num">{Math.round(then)} of {of}</td></tr>
            ))}
          </tbody>
        </table>
        <p className="muted" style={{ fontSize: 13 }}>
          Expect it to flag about {pct(s.target_sensitivity)} of new TB films, whatever these few films show.
        </p>
        {s.threshold > inUse && (
          <div className="banner warning">
            <Icon name="alert" />
            <span>
              <b>Fewer films would be flagged.</b> Accept this only if films that the app did not flag were checked for TB as well. TB
              that was missed is not in these numbers.
            </span>
          </div>
        )}
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button className="btn primary" onClick={onAccept}>Use {pctFine(s.threshold)}</button>
          {onDiscard && <button className="btn" onClick={onDiscard}>Discard</button>}
        </div>
      </div>
    </div>
  );
}

export function Calibration() {
  const { info, refreshInfo, refresh, reviewer, setReviewer, list } = useApp();
  const toast = useToast();
  const [ins, setIns] = useState<Insights | null>(null);
  const suggestedRef = useRef<HTMLHeadingElement>(null);
  const [tb, setTb] = useState<File[]>([]);
  const [normal, setNormal] = useState<File[]>([]);
  const [target, setTarget] = useState(0.95);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState(reviewer);
  const samples = list?.cases.filter((c) => c.is_sample).length ?? 0;
  const minTb = tbNeeded(target);

  const loadSuggestions = useCallback(() => api.insights().then(setIns, () => undefined), []);
  useEffect(() => {
    void refreshInfo();
    void loadSuggestions();
  }, [refreshInfo, loadSuggestions]);

  async function calibrate() {
    setBusy(true);
    try {
      const r = await api.recalibrate(tb, normal, target);
      toast(
        'success', 'Threshold suggested',
        `Nothing has changed yet. Compare it with the one in use.${r.skipped ? ` ${r.skipped} files could not be opened and were left out.` : ''}`,
      );
      setTb([]);
      setNormal([]);
      await loadSuggestions();
      suggestedRef.current?.scrollIntoView({ behavior: 'smooth' });
    } catch (e) {
      toast('error', 'No threshold suggested', (e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  /** Change the threshold or what is suggested, then show how things stand, also when it was refused. */
  async function change(done: string, action: () => Promise<void>) {
    try {
      await action();
      toast('success', done);
    } catch (e) {
      toast('error', 'Nothing was changed', (e as Error).message);
    }
    await Promise.all([refreshInfo(), refresh(), loadSuggestions()]);
  }

  const site = info?.site_calibration;
  const stale = info?.stale_site_calibration;
  // Cases confirmed in the worklist go on suggesting the threshold that was accepted from them.
  const suggestions = info
    ? (ins?.suggestions ?? []).filter((s) => s.source === 'site' || pctFine(s.threshold) !== pctFine(info.active_threshold))
    : [];

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Calibration &amp; settings</h1>
          <p>
            A threshold that suits one hospital can miss TB or flag too many films at another. Calibrate on your own confirmed films
            before relying on the flags.
          </p>
        </div>
      </div>

      <div className="grid cols-3">
        <div className="card span-2">
          <div className="card-head">
            <div>
              <h2>Active flag threshold</h2>
              <div className="card-sub">Films scoring at or above this go to the priority queue. It changes only when someone accepts another one.</div>
            </div>
          </div>
          <div className="card-body" style={{ display: 'flex', gap: 32, alignItems: 'center', flexWrap: 'wrap' }}>
            <div>
              <div className="stat-value hero tnum">{info ? pctFine(info.active_threshold) : '—'}</div>
              <div className="muted">{site ? "This site's own" : 'Training default'}</div>
            </div>
            <dl className="kv" style={{ flex: 1, minWidth: 260 }}>
              <dt>Training default</dt><dd>{info ? pctFine(info.triage_threshold) : '—'} (set to find {info ? pct(info.target_sensitivity) : '—'} of TB films)</dd>
              {site && (
                <>
                  <dt>This site's own</dt>
                  <dd>{pctFine(site.threshold)} (set to find {pct(site.target_sensitivity)} of TB films), from {films(site)}</dd>
                  {site.calibrated_at && (
                    <>
                      <dt>Accepted</dt>
                      <dd>{dateTime(site.calibrated_at)}{site.accepted_by ? ` by ${site.accepted_by}` : ''}</dd>
                    </>
                  )}
                </>
              )}
            </dl>
            {site && <button className="btn" onClick={() => void change('Back to the training default', api.resetThreshold)}>Back to the default</button>}
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Reviewer</h2></div>
          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <label className="field">
              <span>Your name or initials (signs your reviews and a threshold you accept)</span>
              <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Dr N. Mokoena" maxLength={60} />
            </label>
            <button className="btn" style={{ alignSelf: 'flex-start' }} disabled={name === reviewer} onClick={() => { setReviewer(name.trim()); toast('success', 'Saved'); }}>
              Save
            </button>
            <p className="subtle" style={{ fontSize: 12.5 }}>Stored in this browser only.</p>
          </div>
        </div>
      </div>

      <h2 className="section-title" ref={suggestedRef}>Suggested threshold</h2>
      {stale && (
        <div className="banner warning" style={{ alignItems: 'center', marginBottom: 12 }}>
          <Icon name="alert" />
          <span style={{ flex: 1 }}>
            <b>This site's own threshold is paused.</b> It was made with {stale.model_version ?? 'an earlier model'}
            {stale.calibrated_at ? ` on ${dateTime(stale.calibrated_at)}` : ''}, and thresholds do not carry over between models. For a new
            one, {stale.source === 'learned' ? 're-score all cases' : 'upload the confirmed films again'} below.
          </span>
          <button className="btn sm" onClick={() => void change('Old threshold removed', api.resetThreshold)}>Discard</button>
        </div>
      )}
      {info && suggestions.length > 0 ? (
        <div className={suggestions.length > 1 ? 'grid cols-2' : undefined}>
          {suggestions.map((s) => (
            <SuggestedThreshold
              key={s.source}
              s={s}
              inUse={info.active_threshold}
              onAccept={() => void change(`Threshold changed to ${pctFine(s.threshold)}`, () => api.acceptThreshold(s, reviewer || null))}
              onDiscard={s.source === 'site' ? () => void change('Suggestion discarded', api.discardUploadedFilms) : undefined}
            />
          ))}
        </div>
      ) : (
        <p className="muted" style={{ fontSize: 13 }}>
          {ins?.suggestions.length
            ? 'None: the threshold in use fits the outcomes confirmed in the worklist.'
            : `None yet. The app suggests one once ${ins?.needed.tb ?? MIN} TB and ${ins?.needed.not_tb ?? MIN} not-TB films are confirmed in the worklist (so far ${ins?.labeled.tb ?? 0} and ${ins?.labeled.not_tb ?? 0}), or from films you upload below.`}
        </p>
      )}

      <h2 className="section-title">Site calibration</h2>
      <div className="card">
        <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <p className="muted" style={{ fontSize: 13 }}>
            Upload films from your own clinic whose outcome is known (bacteriologically confirmed TB, and films read as not TB). Include
            the TB films that this app did not flag, otherwise the suggested threshold is too high. The films are scored and then
            discarded; they are not added to the worklist.
          </p>
          <div className="grid cols-2">
            <FileBucket label="Confirmed TB" files={tb} min={minTb} onFiles={setTb} disabled={busy} />
            <FileBucket label="Confirmed not TB" files={normal} min={MIN} onFiles={setNormal} disabled={busy} />
          </div>
          <div style={{ display: 'flex', gap: 12, alignItems: 'flex-end', flexWrap: 'wrap' }}>
            <label className="field" style={{ width: 220 }}>
              <span>Share of TB films to find</span>
              <select className="select" value={target} onChange={(e) => setTarget(+e.target.value)}>
                {[0.85, 0.9, 0.95, 0.97].map((t) => <option key={t} value={t}>{pct(t)}</option>)}
              </select>
            </label>
            <button className="btn primary" disabled={busy || tb.length < minTb || normal.length < MIN} onClick={() => void calibrate()}>
              {busy ? <><span className="spinner" /> Scoring {tb.length + normal.length} films…</> : 'Suggest a threshold'}
            </button>
          </div>
        </div>
      </div>

      <h2 className="section-title">Data</h2>
      <div className="card">
        <div className="card-body" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <a className="btn" href={exportUrl}><Icon name="download" /> Export worklist (CSV)</a>
          <button
            className="btn"
            onClick={() => void api.rescoreAll().then((r) => { toast('info', `Re-scoring ${r.requeued} cases`, 'Reviews are kept.'); void refresh(); })}
          >
            <Icon name="refresh" /> Re-score all cases
          </button>
          <button className="btn danger" disabled={samples === 0} onClick={() => void api.deleteSamples().then((r) => { toast('info', `Removed ${r.deleted} sample films`); void refresh(); })}>
            <Icon name="trash" /> Remove {samples || ''} sample films
          </button>
          <span className="subtle" style={{ fontSize: 12.5, flexBasis: '100%' }}>
            Cases, images and settings are stored on this machine only (data/worklist.db, data/cases/, data/settings.json).
          </span>
        </div>
      </div>
    </div>
  );
}
