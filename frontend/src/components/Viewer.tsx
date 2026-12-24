import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { imageUrl, type Case } from '../api';
import { Icon } from './Icon';

interface Prefs {
  heat: boolean;
  opacity: number;
  invert: boolean;
  brightness: number;
  contrast: number;
  inset: boolean;
}

const DEFAULT_PREFS: Prefs = { heat: true, opacity: 0.55, invert: false, brightness: 100, contrast: 100, inset: false };

function loadPrefs(): Prefs {
  try {
    return { ...DEFAULT_PREFS, ...JSON.parse(localStorage.getItem('viewer') ?? '{}') };
  } catch {
    return DEFAULT_PREFS;
  }
}

const isTyping = (e: KeyboardEvent) => {
  const t = e.target as HTMLElement | null;
  return !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable);
};

/**
 * Film viewer: wheel zoom about the cursor, drag to pan, double-click to fit.
 * The Grad-CAM layer is an RGBA image the same size as the film, so it stays
 * registered at every zoom level. Window/level adjustments apply to the film only.
 */
export function Viewer({ c }: { c: Case }) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState({ w: 0, h: 0 });
  const [view, setView] = useState<{ s: number; x: number; y: number } | null>(null);
  const [prefs, setPrefs] = useState<Prefs>(loadPrefs);
  const [loaded, setLoaded] = useState(false);
  const [adjusting, setAdjusting] = useState(false);
  const drag = useRef<{ x: number; y: number; vx: number; vy: number } | null>(null);
  const [dragging, setDragging] = useState(false);

  const w = c.width ?? 1024;
  const h = c.height ?? 1024;
  const scored = c.status === 'done';

  const update = (patch: Partial<Prefs>) =>
    setPrefs((p) => {
      const next = { ...p, ...patch };
      localStorage.setItem('viewer', JSON.stringify(next));
      return next;
    });

  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setStage({ w: entry.contentRect.width, h: entry.contentRect.height }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fitView = useCallback(() => {
    if (!stage.w || !stage.h) return null;
    const s = Math.min(stage.w / w, stage.h / h) * 0.96;
    return { s, x: (stage.w - w * s) / 2, y: (stage.h - h * s) / 2 };
  }, [stage, w, h]);

  const fitScale = fitView()?.s ?? 1;
  const reset = useCallback(() => setView(fitView()), [fitView]);
  // Fit when the stage first gets a size, and again whenever it is resized.
  useEffect(() => {
    reset();
  }, [reset]);

  const zoomAt = useCallback(
    (factor: number, px?: number, py?: number) =>
      setView((v) => {
        if (!v) return v;
        const cx = px ?? stage.w / 2;
        const cy = py ?? stage.h / 2;
        const s = Math.min(Math.max(v.s * factor, fitScale * 0.5), fitScale * 12);
        const k = s / v.s;
        return { s, x: cx - (cx - v.x) * k, y: cy - (cy - v.y) * k };
      }),
    [stage, fitScale],
  );

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === 'h' && scored) update({ heat: !prefs.heat });
      else if (k === 'i') update({ invert: !prefs.invert });
      else if (k === 'm' && scored) update({ inset: !prefs.inset });
      else if (k === '0' || k === 'f') reset();
      else if (k === '+' || k === '=') zoomAt(1.25);
      else if (k === '-') zoomAt(0.8);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const onPointerDown = (e: React.PointerEvent) => {
    if (!view || e.button !== 0) return;
    (e.target as Element).setPointerCapture?.(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y };
    setDragging(true);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    setView((v) => (v ? { ...v, x: d.vx + e.clientX - d.x, y: d.vy + e.clientY - d.y } : v));
  };
  const endDrag = () => {
    drag.current = null;
    setDragging(false);
  };

  const filmFilter = `brightness(${prefs.brightness}%) contrast(${prefs.contrast}%)${prefs.invert ? ' invert(1)' : ''}`;
  const zoomPct = view ? Math.round((view.s / fitScale) * 100) : 100;

  return (
    <div className="viewer">
      <div
        ref={stageRef}
        className={`viewer-stage${dragging ? ' dragging' : ''}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={reset}
        role="img"
        aria-label={`Chest film ${c.filename}${scored && prefs.heat ? ' with TB-evidence heatmap' : ''}`}
      >
        {view && (
          <div
            className="viewer-canvas"
            style={{ width: w, height: h, transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})` }}
          >
            <img src={imageUrl(c, 'original')} alt="" draggable={false} style={{ filter: filmFilter }} onLoad={() => setLoaded(true)} />
            {scored && prefs.heat && (
              <img src={imageUrl(c, 'heatmap')} alt="" draggable={false} style={{ opacity: prefs.opacity, mixBlendMode: 'normal' }} />
            )}
          </div>
        )}
        {!loaded && (
          <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center' }}>
            <span className="spinner" />
          </div>
        )}
        <div className="viewer-hud">
          <span>{c.width && c.height ? `${c.width} × ${c.height}` : ''}</span>
          <span>Zoom {zoomPct}%</span>
        </div>
        {scored && prefs.heat && (
          <div className="viewer-legend" aria-hidden>
            <span>Less</span>
            <span className="ramp" />
            <span>More TB evidence</span>
          </div>
        )}
        {scored && prefs.inset && (
          <figure
            style={{ position: 'absolute', right: 12, bottom: 12, margin: 0, background: '#000', border: '1px solid #333', borderRadius: 6, padding: 6, pointerEvents: 'none' }}
          >
            <img src={imageUrl(c, 'model_input')} alt="Model input" width={150} height={150} style={{ display: 'block', borderRadius: 3 }} />
            <figcaption style={{ fontSize: 11, color: '#bbb', marginTop: 4, textAlign: 'center' }}>Model's view (lung crop)</figcaption>
          </figure>
        )}
      </div>

      <div className="viewer-bar" role="toolbar" aria-label="Viewer controls">
        <button className="btn sm" aria-pressed={prefs.heat} disabled={!scored} onClick={() => update({ heat: !prefs.heat })} title="Toggle heatmap (H)">
          <Icon name="layers" size={14} /> Heatmap
        </button>
        <label title="Heatmap opacity">
          <input
            type="range" min={0.1} max={0.9} step={0.05} value={prefs.opacity} disabled={!scored || !prefs.heat}
            onChange={(e) => update({ opacity: +e.target.value })} aria-label="Heatmap opacity"
          />
        </label>
        <span className="sep" />
        <button className="btn icon sm" aria-pressed={prefs.invert} onClick={() => update({ invert: !prefs.invert })} title="Invert (I)" aria-label="Invert">
          <Icon name="contrast" size={14} />
        </button>
        <span style={{ position: 'relative' }}>
          <button
            className="btn icon sm" aria-pressed={adjusting || prefs.brightness !== 100 || prefs.contrast !== 100}
            onClick={() => setAdjusting((a) => !a)} title="Brightness and contrast" aria-label="Brightness and contrast" aria-expanded={adjusting}
          >
            <Icon name="sun" size={14} />
          </button>
          {adjusting && (
            <div className="viewer-pop" role="dialog" aria-label="Brightness and contrast">
              <label>Brightness
                <input type="range" min={50} max={170} value={prefs.brightness} onChange={(e) => update({ brightness: +e.target.value })} />
                <span className="tnum">{prefs.brightness}%</span>
              </label>
              <label>Contrast
                <input type="range" min={50} max={220} value={prefs.contrast} onChange={(e) => update({ contrast: +e.target.value })} />
                <span className="tnum">{prefs.contrast}%</span>
              </label>
              <button className="btn sm" onClick={() => update({ brightness: 100, contrast: 100 })}>Reset</button>
            </div>
          )}
        </span>
        <button className="btn icon sm" aria-pressed={prefs.inset} disabled={!scored} onClick={() => update({ inset: !prefs.inset })} title="Model's view: the lung crop the model scored (M)" aria-label="Model's view">
          <Icon name="eye" size={14} />
        </button>
        <span style={{ marginLeft: 'auto', display: 'inline-flex', gap: 4 }}>
          <button className="btn icon sm" onClick={() => zoomAt(0.8)} aria-label="Zoom out (-)"><Icon name="zoomOut" size={14} /></button>
          <button className="btn icon sm" onClick={() => zoomAt(1.25)} aria-label="Zoom in (+)"><Icon name="zoomIn" size={14} /></button>
          <button className="btn icon sm" onClick={reset} aria-label="Fit to screen (0)"><Icon name="maximize" size={14} /></button>
        </span>
      </div>
    </div>
  );
}
