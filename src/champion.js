import { brainFromJSON } from './neat.js';
import { readStorage, reportError, writeStorage } from './storage.js';

const KEY = 'neural-racer-champions-v3';
const records = () => {
  const all = readStorage(KEY);
  if (all === null) return {};
  if (typeof all !== 'object' || Array.isArray(all)) {
    reportError('Champion storage is not a record collection.', all);
    return {};
  }
  return all;
};

export const Champion = {
  has(task) {
    return Object.hasOwn(records(), task);
  },

  load(task) {
    const record = records()[task];
    if (record === undefined) return null;
    try {
      if (!record || !Number.isFinite(record.lapTime) || record.lapTime <= 0 || !Number.isInteger(record.laps) || record.laps < 1 || typeof record.track !== 'string') throw new Error('Invalid lap record');
      brainFromJSON(record.brain);
      if (record.ghosts !== undefined && (!Array.isArray(record.ghosts) || record.ghosts.some((g) => !g || typeof g.key !== 'string' || !Number.isFinite(g.time) || !Array.isArray(g.sectors) || g.sectors.some((s) => !Number.isFinite(s)) || !Array.isArray(g.trail) || g.trail.some((p) => !p || ![p.x, p.y, p.time, p.speed, p.brake].every(Number.isFinite))))) throw new Error('Invalid ghost telemetry');
      return record;
    } catch (error) {
      reportError('A damaged champion was ignored. Forget it to clear this warning.', error);
      return null;
    }
  },

  save(task, champion) {
    brainFromJSON(champion.brain);
    return writeStorage(KEY, { ...records(), [task]: champion });
  },

  clear(task) {
    const all = records();
    delete all[task];
    return writeStorage(KEY, all);
  },

  download(champion) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(champion, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `neural-racer-champion-${champion.lapTime.toFixed(2)}s.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
};
