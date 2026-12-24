import { useCallback, useEffect, useRef, useState } from 'react';
import { Icon, type IconName } from './components/Icon';
import { ToastProvider } from './components/Toasts';
import { pctFine } from './lib/format';
import { AppProvider, filesFromDrop, useApp } from './lib/store';
import { Calibration } from './pages/Calibration';
import { Dashboard } from './pages/Dashboard';
import { ModelCard } from './pages/ModelCard';
import { Worklist } from './pages/Worklist';

type Route = { page: 'worklist'; caseId: number | null } | { page: 'dashboard' | 'calibration' | 'model' };

function parseHash(hash: string): Route {
  const [, page, id] = hash.replace(/^#/, '').split('/');
  if (page === 'dashboard' || page === 'calibration' || page === 'model') return { page };
  const n = Number(id);
  return { page: 'worklist', caseId: id && Number.isFinite(n) ? n : null };
}

function useRoute(): [Route, (hash: string, replace?: boolean) => void] {
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parseHash(window.location.hash));
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  const go = useCallback((hash: string, replace = false) => {
    if (replace) {
      history.replaceState(null, '', hash);
      setRoute(parseHash(hash));
    } else window.location.hash = hash;
  }, []);
  return [route, go];
}

const NAV: { page: Route['page']; label: string; icon: IconName; hash: string }[] = [
  { page: 'worklist', label: 'Worklist', icon: 'list', hash: '#/worklist' },
  { page: 'dashboard', label: 'Dashboard', icon: 'chart', hash: '#/dashboard' },
  { page: 'calibration', label: 'Calibration', icon: 'sliders', hash: '#/calibration' },
  { page: 'model', label: 'Model card', icon: 'info', hash: '#/model' },
];

function Shell() {
  const { list, info, infoError, theme, toggleTheme, uploadFiles } = useApp();
  const [route, go] = useRoute();
  const [dragging, setDragging] = useState(false);
  const dragDepth = useRef(0);
  const mainRef = useRef<HTMLElement>(null);

  useEffect(() => {
    mainRef.current?.scrollTo(0, 0);
  }, [route.page]);

  const waiting = list?.cases.filter((c) => c.status === 'done' && c.flagged && c.review_label === null).length ?? 0;

  useEffect(() => {
    document.title = waiting ? `(${waiting}) TB Triage` : 'TB Triage';
  }, [waiting]);

  const selectCase = useCallback((id: number | null) => go(id === null ? '#/worklist' : `#/worklist/${id}`, true), [go]);

  return (
    <div
      className="shell"
      onDragEnter={(e) => {
        if (!e.dataTransfer.types.includes('Files')) return;
        dragDepth.current += 1;
        setDragging(true);
      }}
      onDragLeave={() => {
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (dragDepth.current === 0) setDragging(false);
      }}
      onDragOver={(e) => e.dataTransfer.types.includes('Files') && e.preventDefault()}
      onDrop={async (e) => {
        dragDepth.current = 0;
        setDragging(false);
        if (!e.dataTransfer.types.includes('Files')) return;
        e.preventDefault();
        const files = await filesFromDrop(e.dataTransfer);
        if (route.page !== 'worklist') go('#/worklist');
        void uploadFiles(files);
      }}
    >
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><Icon name="lungs" size={18} /></span>
          <span>
            TB Triage
            <small>Chest X-ray reading queue</small>
          </span>
        </div>
        <nav className="nav" aria-label="Main">
          {NAV.map((n) => (
            <a key={n.page} href={n.hash} aria-current={route.page === n.page ? 'page' : undefined}>
              <Icon name={n.icon} />
              <span className="label">{n.label}</span>
              {n.page === 'worklist' && waiting > 0 && <span className="count" title={`${waiting} priority films waiting`}>{waiting}</span>}
            </a>
          ))}
        </nav>
        <div className="topbar-right">
          {infoError ? (
            <span className="pill critical" title={infoError}><Icon name="alert" size={12} /> Model not loaded</span>
          ) : info ? (
            <a href="#/calibration" className="pill" style={{ textDecoration: 'none' }} title="Active flag threshold">
              <Icon name="sliders" size={12} />
              Threshold {pctFine(info.active_threshold)}
              <span className="subtle">· {info.threshold_source === 'site' ? 'site' : info.threshold_source === 'learned' ? 'learned' : 'default'}</span>
            </a>
          ) : null}
          <button className="btn ghost icon" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`} title="Theme">
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
          </button>
        </div>
      </header>

      <main ref={mainRef} className="main" style={route.page === 'worklist' ? { overflow: 'hidden' } : undefined}>
        {infoError && route.page !== 'worklist' && (
          <div className="banner critical" style={{ margin: 16 }}><Icon name="alert" /> {infoError}</div>
        )}
        {route.page === 'worklist' && <Worklist caseId={route.caseId} onSelect={selectCase} />}
        {route.page === 'dashboard' && <Dashboard />}
        {route.page === 'calibration' && <Calibration />}
        {route.page === 'model' && <ModelCard />}
      </main>

      {dragging && (
        <div className="drop-overlay">
          <div><Icon name="upload" size={20} /> Drop films or folders to add them to the worklist</div>
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <AppProvider>
        <Shell />
      </AppProvider>
    </ToastProvider>
  );
}
