import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { api, type CaseList, type ModelInfo } from '../api';
import { useToast } from '../components/Toasts';

const ACCEPTED = /\.(png|jpe?g|dcm|dicom)$/i;
const CHUNK = 8;

interface UploadState {
  total: number;
  sent: number;
}

interface AppState {
  list: CaseList | null;
  listError: string | null;
  info: ModelInfo | null;
  infoError: string | null;
  upload: UploadState | null;
  reviewer: string;
  setReviewer: (name: string) => void;
  theme: 'light' | 'dark';
  toggleTheme: () => void;
  refresh: () => Promise<void>;
  refreshInfo: () => Promise<void>;
  uploadFiles: (files: File[]) => Promise<number[]>;
  loadSamples: () => Promise<number[]>;
}

const Ctx = createContext<AppState | null>(null);

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error('useApp outside provider');
  return v;
}

/** Files from a drop, descending into folders (PACS exports are usually folders of .dcm files). */
export async function filesFromDrop(dt: DataTransfer): Promise<File[]> {
  const entries = Array.from(dt.items)
    .map((i) => (i.kind === 'file' ? i.webkitGetAsEntry?.() : null))
    .filter((e): e is FileSystemEntry => !!e);
  if (entries.length === 0) return Array.from(dt.files);

  const out: File[] = [];
  const walk = async (entry: FileSystemEntry): Promise<void> => {
    if (entry.isFile) {
      out.push(await new Promise<File>((res, rej) => (entry as FileSystemFileEntry).file(res, rej)));
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      for (;;) {
        const batch = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
        if (batch.length === 0) break;
        for (const e of batch) await walk(e);
      }
    }
  };
  for (const e of entries) await walk(e);
  return out;
}

/** The table of contents that every PACS export carries. It holds no film. */
const isDicomdir = (f: File) => f.name === 'DICOMDIR';

/** The films among these files. PACS exports often leave out ".dcm", so a file with any other name counts if it carries DICOM's mark. */
export async function acceptable(files: File[]): Promise<File[]> {
  const isFilm = await Promise.all(
    files.map(
      async (f) =>
        !isDicomdir(f) &&
        (ACCEPTED.test(f.name) || f.type.startsWith('image/') || f.type === 'application/dicom' ||
          (await f.slice(128, 132).text().catch(() => '')) === 'DICM'),
    ),
  );
  return files.filter((_, i) => isFilm[i]);
}

export function AppProvider({ children }: { children: ReactNode }) {
  const toast = useToast();
  const [list, setList] = useState<CaseList | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [upload, setUpload] = useState<UploadState | null>(null);
  const [reviewer, setReviewerState] = useState(() => localStorage.getItem('reviewer') ?? '');
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    (localStorage.getItem('theme') as 'light' | 'dark' | null) ??
    (window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
  );
  const busy = useRef(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
  }, [theme]);

  const refresh = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      setList(await api.cases());
      setListError(null);
    } catch (e) {
      setListError((e as Error).message);
    } finally {
      busy.current = false;
    }
  }, []);

  const refreshInfo = useCallback(async () => {
    try {
      setInfo(await api.modelInfo());
      setInfoError(null);
    } catch (e) {
      setInfoError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // At the start, and when somebody has accepted another threshold, perhaps on another computer.
  const threshold = list?.threshold;
  useEffect(() => {
    void refreshInfo();
  }, [threshold, refreshInfo]);

  // Poll quickly while films are being scored, slowly otherwise (other reviewers may add films).
  const pending = (list?.counts.queued ?? 0) + (list?.counts.processing ?? 0);
  useEffect(() => {
    const id = window.setInterval(() => void refresh(), pending > 0 ? 1500 : 15000);
    return () => window.clearInterval(id);
  }, [pending, refresh]);

  const uploadFiles = useCallback(
    async (raw: File[]) => {
      const files = await acceptable(raw);
      const others = raw.filter((f) => !isDicomdir(f)).length - files.length;
      if (files.length === 0) {
        toast('error', 'Nothing to upload', 'Drop PNG, JPEG or DICOM chest films.');
        return [];
      }
      const ids: number[] = [];
      const rejected: string[] = [];
      setUpload({ total: files.length, sent: 0 });
      try {
        for (let i = 0; i < files.length; i += CHUNK) {
          const res = await api.upload(files.slice(i, i + CHUNK));
          ids.push(...res.created.map((c) => c.id));
          rejected.push(...res.rejected.map((r) => `${r.filename}: ${r.error}`));
          setUpload({ total: files.length, sent: Math.min(files.length, i + CHUNK) });
          void refresh();
        }
        if (ids.length) toast('success', `${ids.length} film${ids.length === 1 ? '' : 's'} added`, 'Scoring in the background.');
        if (others) toast('info', `${others} other file${others === 1 ? '' : 's'} left out`, 'Not PNG, JPEG or DICOM.');
        // Somebody has to read these films another way, so name every one and keep the message until it is closed.
        if (rejected.length)
          toast('error', `${rejected.length} film${rejected.length === 1 ? ' was' : 's were'} not added`, rejected.join('\n'), true);
      } catch (e) {
        toast('error', 'Upload failed', (e as Error).message);
      } finally {
        setUpload(null);
        void refresh();
      }
      return ids;
    },
    [refresh, toast],
  );

  const loadSamples = useCallback(async () => {
    try {
      const res = await api.loadSamples();
      toast('info', `${res.created.length} sample films added`, 'From an external hospital set the model never trained on.');
      void refresh();
      return res.created.map((c) => c.id);
    } catch (e) {
      toast('error', 'Could not load samples', (e as Error).message);
      return [];
    }
  }, [refresh, toast]);

  const setReviewer = useCallback((name: string) => {
    setReviewerState(name);
    localStorage.setItem('reviewer', name);
  }, []);

  const value = useMemo<AppState>(
    () => ({
      list, listError, info, infoError, upload, reviewer, setReviewer, theme,
      toggleTheme: () => setTheme((t) => (t === 'dark' ? 'light' : 'dark')),
      refresh, refreshInfo, uploadFiles, loadSamples,
    }),
    [list, listError, info, infoError, upload, reviewer, setReviewer, theme, refresh, refreshInfo, uploadFiles, loadSamples],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
