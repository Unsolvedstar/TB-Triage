import { useEffect, useMemo, useState } from 'react';
import { api, type Insights } from '../api';
import { StackedColumns, type Column } from '../components/Charts';
import { Icon } from '../components/Icon';
import { forecastQueue } from '../forecast';
import { hours, pct, pctFine } from '../lib/format';
import { useApp } from '../lib/store';

const DAY_FMT = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short' });
const LONG_DAY = new Intl.DateTimeFormat(undefined, { weekday: 'short', day: 'numeric', month: 'short' });
const parseDay = (iso: string) => new Date(`${iso}T00:00:00`);

export function Dashboard() {
  const { list, info } = useApp();
  const [ins, setIns] = useState<Insights | null>(null);
  const [error, setError] = useState<string | null>(null);
  const version = list ? `${list.cases.length}-${list.cases.filter((c) => c.review_label !== null).length}-${list.counts.done}` : '';

  useEffect(() => {
    api.insights().then(setIns, (e: Error) => setError(e.message));
  }, [version]);

  const real = useMemo(() => (list?.cases ?? []).filter((c) => !c.is_sample), [list]);
  const waiting = real.filter((c) => c.status === 'done' && c.flagged && c.review_label === null);
  const oldestWaiting = waiting.reduce<number | null>((m, c) => (m === null || c.created_at < m ? c.created_at : m), null);
  const today = new Date().toDateString();
  const receivedToday = real.filter((c) => new Date(c.created_at * 1000).toDateString() === today).length;
  const reviewedToday = real.filter((c) => c.reviewed_at && new Date(c.reviewed_at * 1000).toDateString() === today).length;
  const scored = real.filter((c) => c.status === 'done');
  const flagRate = scored.length ? scored.filter((c) => c.flagged).length / scored.length : 0;

  const volume: Column[] = (ins?.daily_volume ?? []).map((d) => ({
    key: d.date,
    label: DAY_FMT.format(parseDay(d.date)),
    title: LONG_DAY.format(parseDay(d.date)),
    values: [d.received - d.flagged, d.flagged],
    extra: [{ label: 'Reviewed that day', value: String(d.reviewed) }],
  }));
  const histogram: Column[] = (ins?.score_histogram ?? []).map((b) => ({
    key: String(b.lo),
    label: `${Math.round(b.lo * 100)}%`,
    title: `TB score ${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%`,
    values: [b.not_tb, b.tb, b.unreviewed],
  }));
  const threshold = ins?.threshold ?? info?.active_threshold ?? 0.5;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Dashboard</h1>
          <p>Queue health and how the flags compare with your reviewers. Sample films are excluded.</p>
        </div>
      </div>
      {error && <div className="banner critical" style={{ marginBottom: 16 }}><Icon name="alert" /> {error}</div>}

      <div className="grid cols-4">
        <div className="card stat">
          <span className="stat-label">Priority films waiting</span>
          <span className="stat-value hero">{waiting.length.toLocaleString()}</span>
          <span className="stat-foot">
            {oldestWaiting ? `Oldest received ${hours((Date.now() / 1000 - oldestWaiting) / 3600)} ago` : 'Nothing flagged is waiting'}
          </span>
        </div>
        <div className="card stat">
          <span className="stat-label">Received today</span>
          <span className="stat-value">{receivedToday.toLocaleString()}</span>
          <span className="stat-foot">{reviewedToday.toLocaleString()} reviewed today · {pct(flagRate)} flagged overall</span>
        </div>
        <div className="card stat">
          <span className="stat-label">Median time to review</span>
          <span className="stat-value">{hours(ins?.turnaround?.median_hours_flagged)}</span>
          <span className="stat-foot">
            Priority films · routine films {hours(ins?.turnaround?.median_hours_unflagged)}
          </span>
        </div>
        <div className="card stat">
          <span className="stat-label">Agreement with reviewers</span>
          <span className="stat-value">{ins?.agreement ? pct(ins.agreement.sensitivity) : '—'}</span>
          <span className="stat-foot">
            {ins?.agreement
              ? `Sensitivity on ${ins.agreement.n_labeled} confirmed cases · specificity ${pct(ins.agreement.specificity)}`
              : 'Appears after reviewers confirm outcomes'}
          </span>
        </div>
      </div>

      <div className="grid cols-2" style={{ marginTop: 16 }}>
        <div className="card">
          <div className="card-head"><div><h2>Films received, last 30 days</h2><div className="card-sub">Split by whether the film was flagged when scored</div></div></div>
          <div className="card-body">
            <StackedColumns
              columns={volume}
              series={[{ name: 'Routine', color: 'var(--series-1)' }, { name: 'Priority', color: 'var(--series-2)' }]}
              tickEvery={7}
              caption="Films received per day"
              emptyText="No films received in the last 30 days"
            />
          </div>
        </div>
        <div className="card">
          <div className="card-head"><div><h2>Score distribution</h2><div className="card-sub">All scored films by TB score, coloured by reviewer outcome</div></div></div>
          <div className="card-body">
            <StackedColumns
              columns={histogram}
              series={[
                { name: 'Not TB', color: 'var(--series-1)' },
                { name: 'TB confirmed', color: 'var(--series-2)' },
                { name: 'Not reviewed', color: 'var(--series-neutral)' },
              ]}
              refLine={{ at: threshold, label: `Threshold ${pctFine(threshold)}` }}
              tickEvery={4}
              caption="Films per TB-score band (percent)"
              emptyText="No scored films yet"
            />
          </div>
        </div>
      </div>

      <div className="grid cols-3" style={{ marginTop: 16 }}>
        <SuggestionCard ins={ins} flagRate={flagRate} nScored={scored.length} />
        <DriftCard ins={ins} />
        <ForecastCard flagRate={scored.length ? flagRate : 0.3} observed={scored.length > 0} learned={ins?.arrival_forecast?.mean_per_day ?? null} />
      </div>
    </div>
  );
}

function SuggestionCard({ ins, flagRate, nScored }: { ins: Insights | null; flagRate: number; nScored: number }) {
  const need = ins?.needed ?? { tb: 20, not_tb: 20 };
  const suggested = ins?.suggestions.find((s) => s.source === 'learned')?.threshold;
  const inUse = ins?.threshold;
  // A threshold that flags most films keeps sensitivity but gives triage little to work with.
  const lowBenefit = nScored >= 30 && flagRate > 0.5;
  return (
    <div className="card">
      <div className="card-head"><h3>Suggested threshold</h3></div>
      <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <p className="muted" style={{ fontSize: 13 }}>
          {suggested === undefined || inUse === undefined ? (
            `Confirm ${need.tb} TB and ${need.not_tb} not-TB films, and the app suggests a threshold for this site. Nothing changes until someone accepts it.`
          ) : pctFine(suggested) === pctFine(inUse) ? (
            'The threshold in use fits your confirmed outcomes.'
          ) : (
            <>
              Your confirmed outcomes suggest a threshold of {pctFine(suggested)} instead of {pctFine(inUse)}.{' '}
              <a href="#/calibration">Compare the two</a>
            </>
          )}
        </p>
        {lowBenefit && (
          <div className="banner warning">
            <Icon name="alert" />
            <span>
              <b>{pct(flagRate)} of films are flagged,</b> so prioritisation helps little.{' '}
              {ins?.threshold_source === 'default' ? "A threshold of this site's own may help. If not, the" : 'The'} model may not
              separate TB well on these films; check image quality and the model card.
            </span>
          </div>
        )}
        {([['TB confirmed', ins?.labeled.tb ?? 0, need.tb], ['Not TB', ins?.labeled.not_tb ?? 0, need.not_tb]] as const).map(([label, n, of]) => (
          <div key={label}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
              <span>{label}</span>
              <span className="tnum muted">{Math.min(n, of)} / {of}</span>
            </div>
            <div className="meter" style={{ marginTop: 4 }}><div style={{ width: `${Math.min(1, n / of) * 100}%` }} /></div>
          </div>
        ))}
      </div>
    </div>
  );
}

function DriftCard({ ins }: { ins: Insights | null }) {
  const d = ins?.drift;
  return (
    <div className="card">
      <div className="card-head"><h3>Drift monitor</h3></div>
      <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {!d || d.status === 'insufficient_data' ? (
          <div className="banner"><Icon name="clock" /> <span>Needs 60 scored films to compare the latest 50 against the 50 before.</span></div>
        ) : d.status === 'drift' ? (
          <div className="banner warning">
            <Icon name="alert" />
            <span><b>Incoming films have shifted:</b> at the current threshold the flag rate moved from {pct(d.baseline_flag_rate)} to {pct(d.recent_flag_rate)}. Check for a new scanner, a changed patient mix, or a different image source.</span>
          </div>
        ) : (
          <div className="banner good">
            <Icon name="checkCircle" />
            <span><b>Stable.</b> At the current threshold, {pct(d.recent_flag_rate)} of the latest 50 films would be flagged vs {pct(d.baseline_flag_rate)} of the 50 before.</span>
          </div>
        )}
        {ins?.arrival_forecast && (
          <p className="muted" style={{ fontSize: 13 }}>
            Expected next 7 days: {ins.arrival_forecast.next_days.map((x) => Math.round(x.expected)).join(', ')} films/day
            (from {ins.arrival_forecast.history_days} days of history).
          </p>
        )}
      </div>
    </div>
  );
}

function ForecastCard({ flagRate, observed, learned }: { flagRate: number; observed: boolean; learned: number | null }) {
  const [films, setFilms] = useState(learned ? Math.round(learned) : 120);
  const [reviews, setReviews] = useState(80);
  const f = forecastQueue({ filmsPerDay: films, reviewsPerDay: reviews, flaggedRate: flagRate });
  const days = (d: number) =>
    !Number.isFinite(d) ? 'Not reached' : d < 0.05 ? 'same day' : d > 365 ? 'over a year' : `${d.toFixed(1)} days`;
  return (
    <div className="card">
      <div className="card-head"><h3>Backlog forecast, 30 days</h3></div>
      <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
          <label className="field"><span>Films / day</span><input className="input" type="number" min={0} value={films} onChange={(e) => setFilms(+e.target.value)} /></label>
          <label className="field"><span>Reads / day</span><input className="input" type="number" min={1} value={reviews} onChange={(e) => setReviews(+e.target.value)} /></label>
        </div>
        <dl className="kv">
          <dt>First come, first served</dt><dd>{days(f.fifoWaitDays)}</dd>
          <dt>Priority films, triaged</dt><dd><b>{days(f.flaggedWaitDays)}</b></dd>
          <dt>Routine films, triaged</dt><dd>{days(f.unflaggedWaitDays)}</dd>
        </dl>
        <p className="subtle" style={{ fontSize: 12 }}>
          {!Number.isFinite(f.unflaggedWaitDays)
            ? `Priority films alone exceed ${reviews} reads/day, so routine films are never reached. `
            : f.overCapacity ? `Over capacity: about ${Math.round(f.backlogFilms)} films unread after 30 days. ` : 'Capacity covers arrivals. '}
          {observed ? `Uses the observed flag rate (${pct(flagRate)})` : 'Assumes a 30% flag rate until films are scored'}; a steady-state sketch, not a site prediction.
        </p>
      </div>
    </div>
  );
}
