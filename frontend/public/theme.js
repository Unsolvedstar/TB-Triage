// Runs before the page is drawn, so it never flashes in the wrong theme. A file of its own, because the backend forbids inline scripts.
try {
  document.documentElement.dataset.theme =
    localStorage.getItem('theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
} catch {
  // no storage: keep the default
}
