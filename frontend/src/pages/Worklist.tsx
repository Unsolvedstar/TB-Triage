import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, exportUrl, type Case } from '../api';
import { CaseBadges, ReviewBadge, ScoreBar } from '../components/Bits';
import { Icon } from '../components/Icon';
import { useToast } from '../components/Toasts';
import { Viewer } from '../components/Viewer';
import { caseSubtitle, caseTitle, dateTime, dicomDate, pct, pctFine, relativeTime } from '../lib/format';
import { useApp } from '../lib/store';

type Filter = 'todo' | 'priority' | 'all' | 'reviewed' | 'pending';
type Sort = 'priority' | 'newest' | 'oldest';

/** Ready for a reader. That includes a film that could not be scored: nothing else will look at it. */
const isReady = (c: Case) => c.status === 'done' || c.status === 'error';

const FILTERS: { id: Filter; label: string; test: (c: Case) => boolean }[] = [
  { id: 'todo', label: 'To review', test: (c) => isReady(c) && c.review_label === null },
  { id: 'priority', label: 'Priority', test: (c) => c.status === 'done' && c.flagged && c.review_label === null },
  { id: 'reviewed', label: 'Done', test: (c) => c.review_label !== null },
  { id: 'all', label: 'All', test: () => true },
  { id: 'pending', label: 'Scoring', test: (c) => !isReady(c) },
];

const STATUS_ORDER: Record<Case['status'], number> = { error: 0, done: 1, processing: 2, queued: 3 };

function sortCases(cases: Case[], sort: Sort): Case[] {
  const out = [...cases];
  if (sort === 'priority')
    out.sort((a, b) => STATUS_ORDER[a.status] - STATUS_ORDER[b.status] || (b.probability ?? -1) - (a.probability ?? -1) || a.id - b.id);
  else if (sort === 'newest') out.sort((a, b) => b.created_at - a.created_at || b.id - a.id);
  else out.sort((a, b) => a.created_at - b.created_at || a.id - b.id);
  return out;
}

const isTyping = (e: KeyboardEvent) => {
  const t = e.target as HTMLElement | null;
  return !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
};

export function Worklist({ caseId, onSelect }: { caseId: number | null; onSelect: (id: number | null) => void }) {
  const { list, listError, upload, uploadFiles, loadSamples, refresh, info } = useApp();
  const toast = useToast();
  const [filter, setFilter] = useState<Filter>(() => (localStorage.getItem('wl-filter') as Filter) ?? 'todo');
  const [sort, setSort] = useState<Sort>('priority');
  const [query, setQuery] = useState('');
  const searchRef = useRef<HTMLInputElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const cases = useMemo(() => list?.cases ?? [], [list]);
  const counts = useMemo(() => Object.fromEntries(FILTERS.map((f) => [f.id, cases.filter(f.test).length])) as Record<Filter, number>, [cases]);

  const visible = useMemo(() => {
    const f = FILTERS.find((x) => x.id === filter)!;
    const q = query.trim().toLowerCase();
    const filtered = cases.filter(
      (c) => f.test(c) && (!q || [c.filename, c.patient_id, c.accession].some((v) => v?.toLowerCase().includes(q))),
    );
    return sortCases(filtered, sort);
  }, [cases, filter, query, sort]);

  const selected = cases.find((c) => c.id === caseId) ?? null;

  // Keep something selected on wide screens once there is work to show.
  useEffect(() => {
    if (caseId === null && visible.length > 0 && window.innerWidth > 820) onSelect(visible[0].id);
  }, [caseId, visible, onSelect]);

  const step = useCallback(
    (delta: number) => {
      if (visible.length === 0) return;
      const i = visible.findIndex((c) => c.id === caseId);
      const next = i < 0 ? 0 : Math.min(visible.length - 1, Math.max(0, i + delta));
      onSelect(visible[next].id);
      document.querySelector(`[data-case="${visible[next].id}"]`)?.scrollIntoView({ block: 'nearest' });
    },
    [visible, caseId, onSelect],
  );

  /** After a review, move to the case that was below this one in the current list. */
  const advanceFrom = useCallback(
    (id: number) => {
      const i = visible.findIndex((c) => c.id === id);
      const rest = visible.filter((c) => c.id !== id);
      const target = rest[Math.min(Math.max(i, 0), rest.length - 1)];
      if (target) onSelect(target.id);
    },
    [visible, onSelect],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'j' || e.key === 'ArrowDown') step(1);
      else if (e.key === 'k' || e.key === 'ArrowUp') step(-1);
      else if (e.key === '/') searchRef.current?.focus();
      else if (e.key === 'u') fileRef.current?.click();
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [step]);

  const setFilterPersist = (f: Filter) => {
    setFilter(f);
    localStorage.setItem('wl-filter', f);
  };

  const pending = (list?.counts.queued ?? 0) + (list?.counts.processing ?? 0);
  const total = cases.length;
  // Cases scored by a model other than the one now in service rank on a different scale. Others were scored before the second check existed.
  const stale = info
    ? cases.filter((c) => c.status === 'done' && ((c.model_version && c.model_version !== info.version) || (info.lung_check_enabled && !c.flagged && c.lung_changes === null))).length
    : 0;
  const rescore = () =>
    void api.rescoreAll().then((r) => {
      toast('info', `Re-scoring ${r.requeued} cases with ${info?.version ?? 'the current model'}`, 'Reviews and notes are kept.');
      void refresh();
    });

  if (list && total === 0 && !upload) {
    return (
      <div className="empty">
        <div className="empty-inner">
          <div className="empty-icon"><Icon name="lungs" size={28} /></div>
          <h2>No films in the worklist</h2>
          <p>
            Drop chest X-rays anywhere on this page, or choose files. PNG, JPEG and DICOM are supported, including whole
            folders exported from PACS. Each film is scored in the background and placed in priority order.
          </p>
          <div style={{ display: 'flex', gap: 8 }}>
            <button className="btn primary" onClick={() => fileRef.current?.click()}>
              <Icon name="upload" /> Upload films
            </button>
            <button className="btn" onClick={() => void loadSamples().then((ids) => ids[0] && setFilterPersist('all'))}>
              <Icon name="sparkles" /> Try 12 sample films
            </button>
          </div>
          <p className="subtle" style={{ fontSize: 12.5 }}>
            Sample films come from a US tuberculosis screening programme that the TB model never trained on (Montgomery County set, National
            Library of Medicine). They are marked "Sample" and never used to suggest a threshold.
          </p>
          <HiddenFileInput inputRef={fileRef} onFiles={uploadFiles} />
        </div>
      </div>
    );
  }

  return (
    <div className={`worklist${selected ? ' has-selection' : ''}`}>
      <section className="queue" aria-label="Worklist">
        <div className="queue-tools">
          <div className="row">
            <div className="search">
              <Icon name="search" size={14} />
              <input
                ref={searchRef}
                className="input"
                placeholder="Search patient ID, accession, file"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                aria-label="Search worklist"
              />
            </div>
            <button className="btn primary" onClick={() => fileRef.current?.click()} title="Upload films (U)">
              <Icon name="upload" /> Upload
            </button>
          </div>
          <div className="seg seg-fill" role="group" aria-label="Filter">
            {FILTERS.filter((f) => f.id !== 'pending' || counts.pending > 0).map((f) => (
              <button key={f.id} aria-pressed={filter === f.id} onClick={() => setFilterPersist(f.id)}>
                {f.label} <span className="n">{counts[f.id]}</span>
              </button>
            ))}
          </div>
        </div>
        {stale > 0 && (
          <div className="banner warning queue-banner" role="status">
            <Icon name="refresh" />
            <span>
              {stale} {stale === 1 ? 'case was' : 'cases were'} scored by an earlier version.{' '}
              <button className="link-btn" onClick={rescore}>Re-score with the current version</button>
            </span>
          </div>
        )}
        <div className="queue-head">
          <span>{visible.length} {visible.length === 1 ? 'case' : 'cases'}{query && ' matching'}</span>
          <label>
            Sort
            <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} aria-label="Sort order">
              <option value="priority">by score</option>
              <option value="newest">newest first</option>
              <option value="oldest">oldest first</option>
            </select>
          </label>
        </div>

        {(pending > 0 || upload) && (
          <div className="queue-progress" role="status">
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className="spinner" />
              {upload ? `Uploading ${upload.sent} of ${upload.total}…` : `Scoring ${pending} film${pending === 1 ? '' : 's'}…`}
            </div>
            {upload && <div className="progress"><div style={{ width: `${(upload.sent / upload.total) * 100}%` }} /></div>}
          </div>
        )}
        {listError && <div className="banner critical" style={{ margin: 12 }}><Icon name="alert" /> {listError}</div>}

        <div className="queue-list" role="listbox" aria-label="Cases">
          {!list &&
            Array.from({ length: 6 }, (_, i) => (
              <div key={i} className="qrow"><span /><div className="qrow-main"><div className="skeleton" style={{ height: 14, width: '60%' }} /><div className="skeleton" style={{ height: 8 }} /></div></div>
            ))}
          {list && visible.length === 0 && (
            <div style={{ padding: 24, textAlign: 'center', color: 'var(--text-2)' }}>
              {filter === 'todo' || filter === 'priority' ? (
                <>
                  <Icon name="checkCircle" size={22} />
                  <p style={{ marginTop: 8 }}>Nothing waiting{query ? ' that matches your search' : ''}. </p>
                </>
              ) : (
                <p>No cases match.</p>
              )}
            </div>
          )}
          {visible.map((c, i) => (
            <QueueRow key={c.id} c={c} rank={sort === 'priority' && c.status === 'done' ? i + 1 : null} selected={c.id === caseId} onClick={() => onSelect(c.id)} />
          ))}
        </div>
        <div className="queue-foot">
          <span className="queue-keys">
            <span><kbd>J</kbd>/<kbd>K</kbd> move</span>
            <span><kbd>T</kbd> TB</span>
            <span><kbd>N</kbd> not TB</span>
            <span><kbd>H</kbd> heatmap</span>
          </span>
          <a href={exportUrl} className="queue-export" title="Download the worklist as CSV">
            <Icon name="download" size={13} /> CSV
          </a>
        </div>
        <HiddenFileInput inputRef={fileRef} onFiles={uploadFiles} />
      </section>

      {selected ? (
        <div className="reader">
          <Viewer key={`${selected.id}-${selected.scored_at ?? 0}`} c={selected} />
          <CasePanel
            key={selected.id}
            c={selected}
            onBack={() => onSelect(null)}
            onReviewed={(id) => {
              void refresh();
              if (filter === 'todo' || filter === 'priority') advanceFrom(id);
            }}
            onDeleted={(id) => {
              advanceFrom(id);
              void refresh();
            }}
          />
        </div>
      ) : (
        <div className="reader">
          <div className="viewer"><div className="viewer-empty">Select a case to start reading.</div></div>
        </div>
      )}
    </div>
  );
}

function HiddenFileInput({ inputRef, onFiles }: { inputRef: React.RefObject<HTMLInputElement | null>; onFiles: (f: File[]) => unknown }) {
  return (
    <input
      ref={inputRef}
      type="file"
      multiple
      accept=".png,.jpg,.jpeg,.dcm,.dicom,image/png,image/jpeg,application/dicom"
      hidden
      onChange={(e) => {
        const files = Array.from(e.target.files ?? []);
        e.target.value = '';
        if (files.length) void onFiles(files);
      }}
    />
  );
}

function QueueRow({ c, rank, selected, onClick }: { c: Case; rank: number | null; selected: boolean; onClick: () => void }) {
  const rail = c.status === 'done' ? (c.flagged ? 'flagged' : c.borderline ? 'borderline' : '') : '';
  return (
    <div className="qrow" role="option" aria-selected={selected} data-case={c.id} onClick={onClick}>
      <span className={`rail ${rail}`} />
      <div className="qrow-main">
        <div className="qrow-top">
          {rank !== null && <span className="subtle tnum" style={{ fontSize: 12, width: 22 }}>#{rank}</span>}
          <span className="qrow-title">{caseTitle(c)}</span>
          <span className="qrow-time" title={dateTime(c.created_at)}>{relativeTime(c.created_at)}</span>
        </div>
        {caseSubtitle(c) && <div className="qrow-sub">{caseSubtitle(c)}</div>}
        {c.status === 'done' && c.probability !== null && <ScoreBar p={c.probability} threshold={c.threshold} flagged={c.flagged} />}
        <div className="qrow-meta">
          <CaseBadges c={c} compact />
          <ReviewBadge c={c} />
        </div>
      </div>
    </div>
  );
}

function CasePanel({
  c, onBack, onReviewed, onDeleted,
}: { c: Case; onBack: () => void; onReviewed: (id: number) => void; onDeleted: (id: number) => void }) {
  const { reviewer, list } = useApp();
  const toast = useToast();
  const [note, setNote] = useState(c.review_note ?? '');
  const [saving, setSaving] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const source = list?.threshold_source ?? 'default';

  const review = useCallback(
    async (label: 0 | 1 | null) => {
      if (!isReady(c) || saving) return;
      setSaving(true);
      try {
        await api.review(c.id, label, label === null ? null : note.trim() || null, reviewer.trim() || null);
        if (label !== null) toast('success', label === 1 ? 'Recorded: TB confirmed' : 'Recorded: not TB', caseTitle(c));
        onReviewed(c.id);
      } catch (e) {
        toast('error', 'Could not save review', (e as Error).message);
      } finally {
        setSaving(false);
      }
    },
    [c, note, reviewer, saving, toast, onReviewed],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 't') void review(1);
      else if (e.key === 'n') void review(0);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [review]);

  const p = c.probability;
  const margin = p !== null ? p - c.threshold : 0;

  return (
    <aside className="case-panel" aria-label="Case details">
      <div className="case-section">
        <button className="btn ghost sm" style={{ alignSelf: 'flex-start', marginLeft: -8 }} onClick={onBack}>
          <Icon name="chevronLeft" size={14} /> Worklist
        </button>
        <div className="case-title">{caseTitle(c)}</div>
        <div className="muted" style={{ fontSize: 13 }}>
          {caseSubtitle(c) && <>{caseSubtitle(c)} · </>}Received {dateTime(c.created_at)}
        </div>
        <div className="qrow-meta"><CaseBadges c={c} /><ReviewBadge c={c} /></div>
      </div>

      <div className="case-section">
        <h3>Triage result</h3>
        {c.status === 'done' && p !== null ? (
          <>
            <div className={`decision${c.flagged ? ' flagged' : ''}`}>
              <div className="decision-value tnum">{pct(p)}</div>
              <div>
                <div className="decision-label">{c.flagged ? 'Priority review' : 'Routine queue'}</div>
                <div className="muted" style={{ fontSize: 12.5 }}>TB score · threshold {pctFine(c.threshold)}</div>
              </div>
            </div>
            <ScoreBar p={p} threshold={c.threshold} flagged={c.flagged} />
            <p className="muted" style={{ fontSize: 12.5 }}>
              {Math.abs(margin) < 0.005
                ? 'At the threshold.'
                : `${(Math.abs(margin) * 100).toFixed(1)} points ${margin > 0 ? 'above' : 'below'} the ${
                    source === 'default' ? 'default' : "site's own"
                  } threshold.`}{' '}
              The heatmap shows which regions raised the TB score; it is not a lesion outline.
            </p>
            {c.lung_changes && (
              <div className="banner info">
                <Icon name="lungs" />
                <span>
                  <b>Lung changes.</b> A second check found that the lungs do not look healthy, although the film is not flagged for TB. It
                  cannot tell which disease this is, and TB is still possible.
                </span>
              </div>
            )}
          </>
        ) : c.status === 'error' ? (
          <div className="banner critical">
            <Icon name="xCircle" />
            <span><b>Could not score this film.</b> It has no TB score, so read it yourself. ({c.error})</span>
          </div>
        ) : (
          <div className="banner info"><span className="spinner" /> <span>{c.status === 'queued' ? 'Waiting to be scored…' : 'Scoring…'}</span></div>
        )}
      </div>

      {c.status === 'done' && (
        <div className="case-section">
          <h3>Reliability</h3>
          {!c.borderline && !c.unfamiliar && c.warnings.length === 0 && (
            <div className="banner good"><Icon name="shield" /> <span>No input-quality concerns detected.</span></div>
          )}
          {c.borderline && (
            <div className="banner warning"><Icon name="help" /> <span><b>Borderline.</b> The score is within 7 points of the threshold; treat the flag as uncertain.</span></div>
          )}
          {c.unfamiliar && (
            <div className="banner warning"><Icon name="alert" /> <span><b>Unfamiliar image.</b> This film looks unlike the training data, so the score is less reliable. Prioritise a human read.</span></div>
          )}
          {c.warnings.map((w) => (
            <div className="banner warning" key={w}><Icon name="image" /> <span>{w}</span></div>
          ))}
        </div>
      )}

      <div className="case-section">
        <h3>Reviewer outcome</h3>
        <div className="review-buttons">
          <button className="btn review-btn tb" aria-pressed={c.review_label === 1} disabled={!isReady(c) || saving} onClick={() => void review(1)}>
            TB confirmed <kbd>T</kbd>
          </button>
          <button className="btn review-btn not-tb" aria-pressed={c.review_label === 0} disabled={!isReady(c) || saving} onClick={() => void review(0)}>
            Not TB <kbd>N</kbd>
          </button>
        </div>
        <label className="field">
          <span>Note (optional)</span>
          <textarea className="textarea" value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. RUL cavitation; refer for sputum Xpert" maxLength={1000} />
        </label>
        {c.review_label !== null && note !== (c.review_note ?? '') && (
          <button className="btn sm" style={{ alignSelf: 'flex-start' }} onClick={() => void review(c.review_label)}>Save note</button>
        )}
        {c.reviewed_at ? (
          <p className="muted" style={{ fontSize: 12.5 }}>
            Recorded {dateTime(c.reviewed_at)}{c.reviewer ? ` by ${c.reviewer}` : ''}.{' '}
            <button className="btn ghost sm" style={{ height: 22, padding: '0 6px' }} onClick={() => void review(null)}>Clear</button>
          </p>
        ) : (
          <p className="subtle" style={{ fontSize: 12.5 }}>
            Once 20 of each are confirmed, the app suggests a threshold for this site.{!reviewer && ' Set your name under Calibration to sign reviews.'}
          </p>
        )}
      </div>

      <div className="case-section">
        <h3>Study</h3>
        <dl className="meta-grid">
          {c.patient_id && <><dt>Patient ID</dt><dd>{c.patient_id}</dd></>}
          {c.accession && <><dt>Accession</dt><dd>{c.accession}</dd></>}
          {c.study_date && <><dt>Study date</dt><dd>{dicomDate(c.study_date)}</dd></>}
          {(c.patient_sex || c.patient_age) && <><dt>Sex / age</dt><dd>{[c.patient_sex, c.patient_age].filter(Boolean).join(' · ')}</dd></>}
          {c.view_position && <><dt>View</dt><dd>{c.view_position}</dd></>}
          <dt>File</dt><dd style={{ wordBreak: 'break-all' }}>{c.filename}</dd>
          <dt>Format</dt><dd>{(c.source_format ?? '').toUpperCase()}{c.width ? ` · ${c.width}×${c.height}` : ''}</dd>
          {c.model_version && <><dt>Model</dt><dd>{c.model_version}</dd></>}
          {c.ood_distance !== null && <><dt>OOD distance</dt><dd>{c.ood_distance.toFixed(1)}</dd></>}
          <dt>Case</dt><dd>#{c.id}</dd>
        </dl>
      </div>

      <div className="case-section" style={{ borderBottom: 0 }}>
        {confirmDelete ? (
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <span className="muted" style={{ fontSize: 13 }}>Delete this case and its images?</span>
            <button
              className="btn sm danger"
              onClick={() =>
                void api.deleteCase(c.id).then(() => {
                  toast('info', 'Case deleted');
                  onDeleted(c.id);
                }, (e: Error) => toast('error', 'Delete failed', e.message))
              }
            >
              Delete
            </button>
            <button className="btn sm" onClick={() => setConfirmDelete(false)}>Cancel</button>
          </div>
        ) : (
          <button className="btn ghost sm danger" style={{ alignSelf: 'flex-start' }} onClick={() => setConfirmDelete(true)}>
            <Icon name="trash" size={14} /> Delete case
          </button>
        )}
      </div>
    </aside>
  );
}
