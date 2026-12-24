import { useState } from 'react';
import { api, exportUrl } from '../api';
import { Icon } from '../components/Icon';
import { useToast } from '../components/Toasts';
import { dateTime, pct, pctFine } from '../lib/format';
import { acceptable, filesFromDrop, useApp } from '../lib/store';

const MIN = 20;

function FileBucket({ label, files, onFiles, disabled }: { label: string; files: File[]; onFiles: (f: File[]) => void; disabled: boolean }) {
  const [over, setOver] = useState(false);
  const ok = files.length >= MIN;
  return (
    <div
      className={`dropbox${ok ? ' ok' : ''}${over ? ' over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); e.stopPropagation(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={async (e) => {
        e.preventDefault();
        e.stopPropagation();
        setOver(false);
        onFiles(acceptable(await filesFromDrop(e.dataTransfer)));
      }}
    >
      <b>{label}</b>
      <span className={ok ? '' : 'muted'} style={{ fontSize: 13 }}>
        {ok ? <><Icon name="check" size={13} /> </> : null}
        {files.length} film{files.length === 1 ? '' : 's'} selected{ok ? '' : ` · need at least ${MIN}`}
      </span>
      <label className="btn sm" style={{ marginTop: 4 }}>
        Choose files or drop a folder
        <input type="file" multiple hidden disabled={disabled} accept=".png,.jpg,.jpeg,.dcm,.dicom" onChange={(e) => onFiles(Array.from(e.target.files ?? []))} />
      </label>
    </div>
  );
}

export function Calibration() {
  const { info, refreshInfo, refresh, reviewer, setReviewer, list } = useApp();
  const toast = useToast();
  const [tb, setTb] = useState<File[]>([]);
  const [normal, setNormal] = useState<File[]>([]);
  const [target, setTarget] = useState(0.95);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState(reviewer);
  const samples = list?.cases.filter((c) => c.is_sample).length ?? 0;

  async function calibrate() {
    setBusy(true);
    try {
      const r = await api.recalibrate(tb, normal, target);
      toast('success', 'Site calibration applied', `Threshold ${pctFine(r.threshold)} · ${pct(r.sensitivity)} sensitivity / ${pct(r.specificity)} specificity on your films.`);
      setTb([]);
      setNormal([]);
      await refreshInfo();
      await refresh();
    } catch (e) {
      toast('error', 'Calibration failed', (e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const site = info?.site_calibration;
  const learned = info?.learned_calibration;
  const sourceText =
    info?.threshold_source === 'site' ? 'Site calibration' : info?.threshold_source === 'learned' ? 'Learned from reviewer outcomes' : 'Training default';

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Calibration &amp; settings</h1>
          <p>
            A threshold tuned on one hospital's films does not carry over to another: the same model flagged almost nothing at one
            external site and almost everything at another. Calibrate on your own confirmed films before relying on the flags.
          </p>
        </div>
      </div>

      <div className="grid cols-3">
        <div className="card span-2">
          <div className="card-head"><div><h2>Active flag threshold</h2><div className="card-sub">Films scoring at or above this go to the priority queue</div></div></div>
          <div className="card-body" style={{ display: 'flex', gap: 32, alignItems: 'center', flexWrap: 'wrap' }}>
            <div>
              <div className="stat-value hero tnum">{info ? pctFine(info.active_threshold) : '—'}</div>
              <div className="muted">{sourceText}</div>
            </div>
            <dl className="kv" style={{ flex: 1, minWidth: 260 }}>
              <dt>Training default</dt><dd>{info ? pctFine(info.triage_threshold) : '—'} (for {info ? pct(info.target_sensitivity) : '—'} sensitivity on validation films)</dd>
              <dt>Learned from reviews</dt>
              <dd>{learned ? `${pctFine(learned.threshold)} from ${learned.n_tb} TB / ${learned.n_normal} not-TB outcomes` : 'Not yet: needs 20 confirmed of each'}</dd>
              <dt>Site calibration</dt>
              <dd>{site ? `${pctFine(site.threshold)} from ${site.n_tb} TB / ${site.n_normal} normal films${site.calibrated_at ? `, ${dateTime(site.calibrated_at)}` : ''}` : 'None'}</dd>
              <dt>Priority order</dt><dd>Site calibration, then learned, then training default</dd>
            </dl>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Reviewer</h2></div>
          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <label className="field">
              <span>Your name or initials (signs your reviews)</span>
              <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Dr N. Mokoena" maxLength={60} />
            </label>
            <button className="btn" style={{ alignSelf: 'flex-start' }} disabled={name === reviewer} onClick={() => { setReviewer(name.trim()); toast('success', 'Saved'); }}>
              Save
            </button>
            <p className="subtle" style={{ fontSize: 12.5 }}>Stored in this browser only.</p>
          </div>
        </div>
      </div>

      <h2 className="section-title">Site calibration</h2>
      <div className="card">
        <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {info?.stale_site_calibration && (
            <div className="banner warning" style={{ alignItems: 'center' }}>
              <Icon name="alert" />
              <span style={{ flex: 1 }}>
                <b>Site calibration paused.</b> It was made with {info.stale_site_calibration.model_version ?? 'an earlier model'}
                {info.stale_site_calibration.calibrated_at ? ` on ${dateTime(info.stale_site_calibration.calibrated_at)}` : ''}, and
                thresholds do not carry over between models. Upload the confirmed films again below to calibrate {info.version}.
              </span>
              <button className="btn sm" onClick={() => void api.resetCalibration().then(async () => { await refreshInfo(); toast('info', 'Old calibration removed'); })}>
                Discard
              </button>
            </div>
          )}
          {site && (
            <div className="banner good" style={{ alignItems: 'center' }}>
              <Icon name="checkCircle" />
              <span style={{ flex: 1 }}>
                Calibrated on {site.n_tb} TB / {site.n_normal} normal films: threshold {pctFine(site.threshold)} gives {pct(site.sensitivity)} sensitivity /{' '}
                {pct(site.specificity)} specificity on that set. In-sample, so expect slightly lower on new films.
              </span>
              <button className="btn sm" onClick={() => void api.resetCalibration().then(async () => { await refreshInfo(); await refresh(); toast('info', 'Reverted to the default threshold'); })}>
                Revert
              </button>
            </div>
          )}
          <p className="muted" style={{ fontSize: 13 }}>
            Upload films from your own clinic whose outcome is known (bacteriologically confirmed TB, and films read as not TB). They are
            scored to choose a threshold and then discarded; they are not added to the worklist.
          </p>
          <div className="grid cols-2">
            <FileBucket label="Confirmed TB" files={tb} onFiles={setTb} disabled={busy} />
            <FileBucket label="Confirmed not TB" files={normal} onFiles={setNormal} disabled={busy} />
          </div>
          <div style={{ display: 'flex', gap: 12, alignItems: 'flex-end', flexWrap: 'wrap' }}>
            <label className="field" style={{ width: 220 }}>
              <span>Target sensitivity</span>
              <select className="select" value={target} onChange={(e) => setTarget(+e.target.value)}>
                {[0.85, 0.9, 0.95, 0.97].map((t) => <option key={t} value={t}>{pct(t)}</option>)}
              </select>
            </label>
            <button className="btn primary" disabled={busy || tb.length < MIN || normal.length < MIN} onClick={() => void calibrate()}>
              {busy ? <><span className="spinner" /> Scoring {tb.length + normal.length} films…</> : 'Calibrate threshold'}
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
