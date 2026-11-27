const KEY = 'neural-racer-champion-v1';

// Best brain per task, kept in localStorage so a good run survives a reload.
export const Champion = {
  load() {
    try {
      return JSON.parse(localStorage.getItem(KEY) ?? 'null');
    } catch {
      return null;
    }
  },

  save(champion) {
    try {
      localStorage.setItem(KEY, JSON.stringify(champion));
    } catch {
      /* storage full or blocked: saving is best effort */
    }
  },

  clear() {
    try {
      localStorage.removeItem(KEY);
    } catch {
      /* ignore */
    }
  },

  download(champion) {
    const blob = new Blob([JSON.stringify(champion, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `neural-racer-champion-${champion.lapTime.toFixed(2)}s.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
};
