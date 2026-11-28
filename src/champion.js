const KEY = 'neural-racer-champions-v2';
const OLD_KEY = 'neural-racer-champion-v1';

// A record is only usable if it carries the numbers the UI and Simulation.loadChampion read. Without
// this check one hand-edited entry throws during startup and takes the whole page down with it.
const valid = (c) =>
  !!c && Number.isFinite(c.lapTime) && Array.isArray(c.sizes) && Array.isArray(c.weights) && c.weights.every(Number.isFinite);

const read = (key) => {
  try {
    return JSON.parse(localStorage.getItem(key) ?? 'null');
  } catch {
    return null;
  }
};

const write = (all) => {
  try {
    localStorage.setItem(KEY, JSON.stringify(all));
  } catch {
    /* storage full or blocked: saving is best effort */
  }
};

// Lap times are not comparable between tracks or targets, so each task keeps its own champion.
// shortcut: 'Random' tracks share one slot because their layout changes every run; upgrade by keying
// on a hash of the layout.
const migrate = () => {
  const all = read(KEY);
  if (all && typeof all === 'object' && !Array.isArray(all)) return all;
  const legacy = read(OLD_KEY);
  const migrated = valid(legacy) && legacy.track ? { [`${legacy.track}|${legacy.laps}`]: legacy } : {};
  write(migrated);
  try {
    localStorage.removeItem(OLD_KEY);
  } catch {
    /* ignore */
  }
  return migrated;
};

export const Champion = {
  // `task` is the thing the brain was trained for, e.g. 'Serpent|3'.
  load(task) {
    const record = migrate()[task];
    return valid(record) ? record : null;
  },

  save(task, champion) {
    const all = migrate();
    all[task] = champion;
    write(all);
  },

  clear(task) {
    const all = migrate();
    delete all[task];
    write(all);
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
