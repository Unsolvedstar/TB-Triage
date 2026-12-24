import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';

export interface Series {
  name: string;
  color: string; // CSS colour or var(--series-n)
}

export interface Column {
  key: string;
  label: string; // x tick label
  title: string; // tooltip heading
  values: number[]; // one per series, stacked bottom-up in series order
  extra?: { label: string; value: string }[]; // tooltip-only rows
}

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(600);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(240, e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

function niceMax(v: number): { max: number; step: number } {
  if (v <= 0) return { max: 4, step: 1 };
  const raw = v / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const nice = Math.max(1, step);
  return { max: Math.ceil(v / nice) * nice, step: nice };
}

const fmt = (n: number) => (n >= 10000 ? `${(n / 1000).toFixed(0)}K` : n.toLocaleString());

/** Column with only its data-end (top) corners rounded, square at the baseline. */
function topRounded(x: number, y: number, w: number, h: number, r: number) {
  const rr = Math.min(r, h, w / 2);
  return `M${x},${y + h}V${y + rr}Q${x},${y} ${x + rr},${y}H${x + w - rr}Q${x + w},${y} ${x + w},${y + rr}V${y + h}Z`;
}

/**
 * Stacked column chart. Thin columns (<= 24px), 4px rounded data-ends, a 2px
 * surface gap between stacked segments, hairline grid, optional dashed
 * reference line, per-column hover tooltip, legend and table view.
 */
export function StackedColumns({
  columns, series, height = 220, refLine, tickEvery = 1, caption, emptyText = 'No data yet.',
}: {
  columns: Column[];
  series: Series[];
  height?: number;
  refLine?: { at: number; label: string }; // at = fractional x position (0..1) across the plot
  tickEvery?: number;
  caption: string;
  emptyText?: string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);

  const pad = { l: 34, r: 8, t: 16, b: 24 };
  const pw = width - pad.l - pad.r;
  const ph = height - pad.t - pad.b;
  const totals = columns.map((c) => c.values.reduce((a, b) => a + b, 0));
  const { max, step } = niceMax(Math.max(0, ...totals));
  const band = pw / Math.max(1, columns.length);
  const barW = Math.min(24, Math.max(3, band - 2));
  const y = (v: number) => pad.t + ph - (v / max) * ph;
  const empty = totals.every((t) => t === 0);

  const ticks: number[] = [];
  for (let v = 0; v <= max + 1e-9; v += step) ticks.push(v);

  return (
    <figure className="chart" style={{ margin: 0 }} ref={ref} aria-label={caption}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 8 }}>
        <div className="legend">
          {series.map((s) => (
            <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>
          ))}
          {refLine && <span><i style={{ background: 'none', borderTop: '2px dashed var(--text-2)', height: 0, width: 14, borderRadius: 0 }} />{refLine.label}</span>}
        </div>
        <button className="btn ghost sm table-toggle" onClick={() => setTable((t) => !t)} aria-pressed={table}>
          {table ? 'Show chart' : 'Show table'}
        </button>
      </div>

      {table ? (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>{caption}</th>
                {series.map((s) => <th key={s.name} className="num">{s.name}</th>)}
                <th className="num">Total</th>
              </tr>
            </thead>
            <tbody>
              {columns.map((c, i) => (
                <tr key={c.key}>
                  <td>{c.title}</td>
                  {c.values.map((v, j) => <td key={j} className="num">{v.toLocaleString()}</td>)}
                  <td className="num">{totals[i].toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div style={{ position: 'relative' }}>
          <svg width={width} height={height} role="img" aria-label={caption} onMouseLeave={() => setHover(null)}>
            {ticks.map((t) => (
              <g key={t}>
                <line className={t === 0 ? 'baseline' : 'grid-line'} x1={pad.l} x2={width - pad.r} y1={y(t)} y2={y(t)} />
                <text x={pad.l - 6} y={y(t)} dy="0.32em" textAnchor="end" className="tnum">{fmt(t)}</text>
              </g>
            ))}
            {columns.map((c, i) => {
              const cx = pad.l + band * i + band / 2;
              let acc = 0;
              const top = c.values.reduce((last, v, j) => (v > 0 ? j : last), -1);
              return (
                <g key={c.key}>
                  {hover === i && <rect x={cx - band / 2} y={pad.t} width={band} height={ph} fill="var(--surface-hover)" />}
                  {c.values.map((v, j) => {
                    if (v <= 0) return null;
                    const y0 = y(acc);
                    acc += v;
                    const y1 = y(acc);
                    const gap = j < top ? 2 : 0; // surface gap above every segment that has another on top
                    const h = Math.max(0, y0 - y1 - gap);
                    const x = cx - barW / 2;
                    return j === top ? (
                      <path key={j} d={topRounded(x, y1, barW, y0 - y1, 4)} fill={series[j].color} />
                    ) : (
                      <rect key={j} x={x} y={y1 + gap} width={barW} height={h} fill={series[j].color} />
                    );
                  })}
                  {i % tickEvery === 0 && (
                    <text x={cx} y={height - 6} textAnchor="middle">{c.label}</text>
                  )}
                  <rect
                    className="hit" x={cx - band / 2} y={pad.t} width={band} height={ph}
                    onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} tabIndex={-1}
                  />
                </g>
              );
            })}
            {refLine && (
              <g pointerEvents="none">
                <line className="ref-line" x1={pad.l + pw * refLine.at} x2={pad.l + pw * refLine.at} y1={pad.t - 6} y2={pad.t + ph} />
                <text x={pad.l + pw * refLine.at + 4} y={pad.t - 4} style={{ fill: 'var(--text)' }}>{refLine.label}</text>
              </g>
            )}
            {empty && (
              <text x={pad.l + pw / 2} y={pad.t + ph / 2} textAnchor="middle" style={{ fontSize: 13 }}>{emptyText}</text>
            )}
          </svg>
          {hover !== null && !empty && (
            <Tooltip x={pad.l + band * hover + band / 2} y={y(totals[hover])} title={columns[hover].title}>
              {series.map((s, j) => (
                <div className="t-row" key={s.name}>
                  <span><i style={{ background: s.color }} />{s.name}</span>
                  <b className="tnum">{columns[hover].values[j].toLocaleString()}</b>
                </div>
              ))}
              {columns[hover].extra?.map((e) => (
                <div className="t-row" key={e.label}><span>{e.label}</span><b className="tnum">{e.value}</b></div>
              ))}
            </Tooltip>
          )}
        </div>
      )}
      <figcaption className="sr-only">{caption}</figcaption>
    </figure>
  );
}

function Tooltip({ x, y, title, children }: { x: number; y: number; title: string; children: ReactNode }) {
  return (
    <div className="tooltip" style={{ left: x, top: y }}>
      <div className="t-title">{title}</div>
      {children}
    </div>
  );
}
