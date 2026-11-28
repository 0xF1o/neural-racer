import { makeTrack, TRACK_NAMES } from './track.js';
import { Simulation, sizesFor } from './sim.js';
import { Cmaes } from './cmaes.js';
import { Net } from './net.js';
import { Renderer } from './render.js';
import { NetView } from './netview.js';
import { Champion } from './champion.js';
import { nextSteps } from './pace.js';
import { setSensors, SENSORS } from './car.js';
import { Race, RIVAL_COUNT } from './play.js';

let trackNames = ['Serpent']; // one or more; every brain trains on all of them at once
let tracks = trackNames.map((name) => makeTrack(name));
let sensorKind = setSensors('Normal'); // the ray layout every brain is built with
const renderer = new Renderer(document.getElementById('game'));
const netView = new NetView(document.getElementById('brain'));
const chart = /** @type {HTMLCanvasElement} */ (document.getElementById('chart'));
const chartCtx = chart.getContext('2d');

const SPEEDS = [1, 5, 25, 100, 600]; // 600 steps per frame is the loop's cap, so this is Max
const POP = 60;
// One CMA-ES generation costs O(dim^3) in the covariance eigendecomposition and runs on the UI thread:
// 90 weights is ~25ms, 450 is ~2s, 994 is ~84s. Above this the tab stops being interactive.
const CMA_MAX_DIM = 150;
const arch = { hidden: 1, width: 8 };
const task = { laps: 1 };
const breeding = { kind: 'ga' }; // 'ga' | 'neuro' | 'cma'
let sim = null;
let race = null;
let mode = 'train'; // 'train' | 'play'
let speed = 1;
let paused = false;
let acc = 0;
let selected = null; // car being inspected, null = follow the leader
let rewindIndex = null; // which past generation is being replayed, null = live
const keys = { left: false, right: false, gas: false, brake: false }; // only used in play mode
const histories = new Map(); // per-task learning curves, so switching back restores the chart
// The sensor set only joins the key when it is not the default, so champions saved before it existed
// still load. Lap times are not comparable across sensor sets, so they must not share a slot.
const taskKey = () => [sensorKind === 'Normal' ? null : sensorKind, trackNames.slice().sort().join('+'), task.laps].filter(Boolean).join('|');

// IDs are static in index.html, so a loose return type saves a per-element lookup table.
/** @param {string} id @returns {any} */
const el = (id) => document.getElementById(id);
const speedButtons = /** @type {NodeListOf<HTMLElement>} */ (document.querySelectorAll('[data-speed]'));
const hud = {
  gen: el('gen'), alive: el('alive'), best: el('best'), lap: el('lap'), record: el('record'), time: el('time'), netIo: el('net-io'),
  playLap: el('play-lap'), playTime: el('play-time'), playRivals: el('play-rivals'), playResult: el('play-result'),
};
const signed = (v) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(2);
const meters = (px) => Math.round(px / 4);
const seconds = (t) => (t == null ? '—' : `${t.toFixed(2)} s`);

// Only "new run" throws the population away; switching track or target keeps the trained brains.
function buildSim() {
  const sizes = sizesFor(arch.hidden, arch.width);
  const seed = (Math.random() * 1e9) | 0;
  const optimiser = breeding.kind === 'cma' ? new Cmaes({ dim: Net.sizeOf(sizes), popSize: POP, seed }) : null;
  return new Simulation({ tracks, popSize: POP, seed, netSizes: sizes, targetLaps: task.laps, breeding: breeding.kind, optimiser });
}

function newRun() {
  tracks = trackNames.map((name) => makeTrack(name));
  sim = buildSim();
  selected = null;
  rewindIndex = null;
  acc = 0;
  if (mode === 'play') startRace();
}

// R and the Reset button restart whatever is on screen: a fresh race in play mode, a new run in training.
function restart() {
  if (mode === 'play') startRace();
  else { goLive(); newRun(); }
}

function switchTracks() {
  histories.set(taskKey(), sim.history);
  tracks = trackNames.map((name) => makeTrack(name));
  sim.retask({ tracks });
  sim.history = histories.get(taskKey()) ?? [];
  selected = null;
  rewindIndex = null;
  acc = 0;
  if (mode === 'play') startRace();
  renderChampion();
}

function switchLaps(laps) {
  histories.set(taskKey(), sim.history);
  task.laps = laps;
  sim.retask({ targetLaps: laps });
  sim.history = histories.get(taskKey()) ?? [];
  rewindIndex = null;
  acc = 0;
  if (mode === 'play') startRace();
  renderChampion();
}

function setSpeed(value) {
  speed = value;
  acc = 0; // drop the banked steps, so the new speed starts on the next frame instead of draining the old one
  paused = false;
  speedButtons.forEach((b) => b.classList.toggle('active', +b.dataset.speed === value));
  el('pause').classList.remove('active');
}

function setPaused(value) {
  paused = value;
  el('pause').classList.toggle('active', paused);
}

// ---- generation replay: rewind through the last few populations ----
// While a past generation is on screen the live one is frozen: stepping it would evolve from a race
// nobody watched, so the replay owns the loop until Live is pressed.
function showGeneration(index) {
  if (!sim.previewAt(index)) return;
  rewindIndex = index;
  selected = null;
  acc = 0;
  setPaused(false);
  syncReplay();
}

function goLive() {
  if (rewindIndex === null) return;
  sim.resume();
  rewindIndex = null;
  selected = null;
  acc = 0;
  syncReplay();
}

function stepReplay(delta) {
  const target = (rewindIndex ?? sim.rewindable) + delta;
  if (target >= 0 && target < sim.rewindable) showGeneration(target);
}

function syncReplay() {
  const total = sim.rewindable;
  const at = rewindIndex ?? total;
  document.body.classList.toggle('replaying', rewindIndex !== null);
  el('gen').textContent = `${at + sim.generation - total}`;
  el('gen-prev').disabled = at <= 0;
  el('gen-next').disabled = at >= total;
  el('gen-live').disabled = rewindIndex === null;
}

// Rivals for play mode: the best brains of the population, with the saved champion in the front slot
// so you can race the record you are trying to beat.
function rivalNets() {
  const nets = sim.rankedNets(RIVAL_COUNT);
  const saved = Champion.load(taskKey());
  if (saved && saved.sizes.join() === sizesFor(arch.hidden, arch.width).join()) nets[0] = new Net(saved.sizes, saved.weights.slice());
  return nets;
}

function startRace() {
  race = new Race({ track: sim.tracks[0], nets: rivalNets(), keys: () => keys });
  for (const k of Object.keys(keys)) keys[k] = false;
}

function setMode(next) {
  mode = next;
  document.body.classList.toggle('play', mode === 'play');
  el('mode').textContent = mode === 'play' ? 'Train' : 'Play';
  selected = null;
  acc = 0;
  goLive(); // rivals are picked from the live population, so a preview must not be on screen
  if (mode === 'play') { setSpeed(1); startRace(); paused = false; setPaused(false); } // 25x is undrivable
  renderer.resize(); // the left panel is hidden in play mode, so the track gets the room back
  renderChampion();
}

function updateHud() {
  if (mode === 'play') return updatePlayHud();
  const best = sim.bestProgress;
  syncReplay();
  hud.alive.textContent = `${sim.alive}/${sim.cars.length}`;
  hud.best.textContent = `${meters(best)} m`;
  hud.lap.textContent = seconds(sim.bestLap ?? sim.history.at(-1)?.lapTime);
  hud.record.textContent = seconds(sim.recordLap);
  hud.time.textContent = `${sim.time.toFixed(1)} s`;
  const scope = sim.tracks.length > 1 ? 'all tracks' : sim.targetLaps === 1 ? 'lap' : sim.targetLabel;
  el('lap-label').textContent = `Best ${scope}`;
  el('record-label').textContent = `Record ${scope}`;
  drawChart();
}

el('gen-prev').addEventListener('click', () => stepReplay(-1));
el('gen-next').addEventListener('click', () => stepReplay(1));
el('gen-live').addEventListener('click', goLive);

function updatePlayHud() {
  hud.playLap.textContent = `${race.lapPercent}%`;
  hud.playTime.textContent = `${race.time.toFixed(1)} s`;
  hud.playRivals.textContent = `${race.rivalsRacing}/${race.rivals}`;
  hud.playResult.textContent = !race.done ? '—' : race.result === 'finished' ? `Finished · P${race.place}` : 'Crashed';
}

// Once someone has finished, lap time is the thing being optimised, so plot that instead of distance.
function drawChart() {
  const w = chart.width, h = chart.height;
  chartCtx.clearRect(0, 0, w, h);
  const hist = sim.history;
  if (hist.length < 2) return;
  const scope = sim.tracks.length > 1 ? 'all tracks' : sim.targetLabel;
  const x = (i) => (i / (hist.length - 1)) * (w - 4) + 2;
  const times = hist.map((p) => p.lapTime).filter((t) => t != null);

  if (times.length >= 2) {
    const hi = Math.max(...times), lo = Math.min(...times);
    const y = (t) => h - 3 - ((hi - t) / Math.max(0.2, hi - lo)) * (h - 8);
    chartCtx.strokeStyle = '#7fd4ff';
    chartCtx.lineWidth = 1.5;
    chartCtx.beginPath();
    let drawing = false;
    hist.forEach((p, i) => {
      if (p.lapTime == null) { drawing = false; return; }
      if (drawing) chartCtx.lineTo(x(i), y(p.lapTime)); else chartCtx.moveTo(x(i), y(p.lapTime));
      drawing = true;
    });
    chartCtx.stroke();
    const latest = times[times.length - 1];
    el('chart-hint').textContent = `Best ${scope} time per generation — latest ${latest.toFixed(2)}s, best ${lo.toFixed(2)}s.`;
    return;
  }

  const max = Math.max(sim.lapDistance, sim.bestEver) * 1.05;
  const y = (v) => h - 3 - (v / max) * (h - 8);
  chartCtx.setLineDash([2, 3]);
  chartCtx.strokeStyle = 'rgba(120, 170, 255, 0.35)';
  chartCtx.beginPath();
  chartCtx.moveTo(0, y(sim.lapDistance));
  chartCtx.lineTo(w, y(sim.lapDistance));
  chartCtx.stroke();
  chartCtx.setLineDash([]);

  chartCtx.strokeStyle = 'rgba(120, 160, 220, 0.5)';
  chartCtx.beginPath();
  hist.forEach((p, i) => (i ? chartCtx.lineTo(x(i), y(p.mean)) : chartCtx.moveTo(x(i), y(p.mean))));
  chartCtx.stroke();

  chartCtx.strokeStyle = '#7fd4ff';
  chartCtx.lineWidth = 1.5;
  chartCtx.beginPath();
  hist.forEach((p, i) => (i ? chartCtx.lineTo(x(i), y(p.best)) : chartCtx.moveTo(x(i), y(p.best))));
  chartCtx.stroke();
  el('chart-hint').textContent = 'Best and mean distance per generation. Dashed line = one lap on every track.';
}

speedButtons.forEach((b) => b.addEventListener('click', () => setSpeed(+b.dataset.speed)));
el('pause').addEventListener('click', () => setPaused(!paused));
el('reset').addEventListener('click', restart);

// Track chips: click to add or remove. At least one stays on; the brains survive every change.
const trackChips = el('tracks');
const chips = new Map();
for (const name of TRACK_NAMES) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = name;
  button.addEventListener('click', () => toggleTrack(name));
  trackChips.append(button);
  chips.set(name, button);
}
function syncChips() {
  for (const [name, button] of chips) button.classList.toggle('active', trackNames.includes(name));
}
function toggleTrack(name) {
  const on = trackNames.includes(name);
  if (on && trackNames.length === 1) return; // always keep one track selected
  trackNames = on ? trackNames.filter((n) => n !== name) : [...trackNames, name];
  syncChips();
  switchTracks();
}
syncChips();
const lapsSelect = el('laps');
lapsSelect.value = String(task.laps);
lapsSelect.addEventListener('change', () => switchLaps(+lapsSelect.value));

const breedingSelect = el('breeding');
breedingSelect.value = breeding.kind;
breedingSelect.addEventListener('change', () => {
  breeding.kind = breedingSelect.value;
  newRun();
});

// The ray layout decides the input count, so a switch has to start over with fresh brains.
const sensorsSelect = el('sensors');
for (const [name, set] of Object.entries(SENSORS)) sensorsSelect.append(new Option(`${name} · ${set.angles.length} rays`, name));
sensorsSelect.value = sensorKind;
sensorsSelect.addEventListener('change', () => {
  sensorKind = setSensors(sensorsSelect.value);
  newRun();
});

// ---- champion: auto-save the best brain of this task, load or export it later ----
function renderChampion() {
  const saved = Champion.load(taskKey());
  const info = el('champion-info');
  const [loadBtn, downloadBtn, clearBtn] = ['champion-load', 'champion-download', 'champion-clear'].map(el);
  const usable = saved && saved.sizes.join() === sizesFor(arch.hidden, arch.width).join();
  if (!saved) {
    info.textContent = 'No champion yet — finish a lap to save one.';
  } else {
    info.textContent = `${saved.lapTime.toFixed(2)}s · ${saved.laps} lap${saved.laps > 1 ? 's' : ''} · ${saved.track} · ${saved.sizes.join('→')}`;
  }
  loadBtn.disabled = !usable;
  loadBtn.title = saved && !usable ? 'Trained for a different brain shape' : 'Put this brain into the current run';
  downloadBtn.disabled = !saved;
  clearBtn.disabled = !saved;
}

function maybeSaveChampion() {
  const best = sim.champion();
  if (!best) return;
  const saved = Champion.load(taskKey());
  if (saved && saved.lapTime <= best.lapTime) return;
  Champion.save(taskKey(), { ...best, track: trackNames.join(' + ') });
  renderChampion();
}

el('champion-load').addEventListener('click', () => {
  const saved = Champion.load(taskKey());
  if (saved && sim.loadChampion(saved.weights)) {
    selected = null;
    renderChampion();
  }
});
el('champion-download').addEventListener('click', () => {
  const saved = Champion.load(taskKey());
  if (saved) Champion.download(saved);
});
el('champion-clear').addEventListener('click', () => {
  Champion.clear(taskKey());
  renderChampion();
});

// ---- pick a car to inspect its brain (pointer events cover mouse and touch) ----
renderer.canvas.addEventListener('pointerdown', (e) => {
  if (mode === 'play') return; // every click in play mode is a miss on the steering pad
  const car = renderer.pick(e.clientX, e.clientY, sim);
  selected = car && car !== selected ? car : null;
});
const depthInput = el('depth'), widthInput = el('width');
function showArch() {
  el('depth-out').textContent = depthInput.value;
  el('width-out').textContent = widthInput.value;
}
function applyArch() {
  arch.hidden = +depthInput.value;
  arch.width = +widthInput.value;
  syncBreeding();
  newRun();
}

// CMA-ES on a big brain blocks the tab for seconds per generation, so it is not offered there.
function syncBreeding() {
  const tooBig = Net.sizeOf(sizesFor(arch.hidden, arch.width)) > CMA_MAX_DIM;
  const option = breedingSelect.querySelector('[value="cma"]');
  option.disabled = tooBig;
  option.title = tooBig ? `CMA-ES needs a brain of at most ${CMA_MAX_DIM} weights` : '';
  if (tooBig && breeding.kind === 'cma') breeding.kind = breedingSelect.value = 'ga';
}
for (const input of [depthInput, widthInput]) {
  input.addEventListener('input', showArch);
  input.addEventListener('change', applyArch); // on release, so dragging does not restart constantly
}
showArch();
window.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return; // browser shortcuts (tab switching) win
  if (mode === 'play' && steerKey(e.key, true)) { e.preventDefault(); return; }
  const index = ['1', '2', '3', '4', '5'].indexOf(e.key);
  if (index >= 0) setSpeed(SPEEDS[index]);
  else if (e.code === 'Space') { e.preventDefault(); setPaused(!paused); }
  else if (e.key === 'r' || e.key === 'R') restart();
});
window.addEventListener('keyup', (e) => {
  if (mode === 'play') steerKey(e.key, false);
});

// Arrow keys and WASD both drive the human car.
const PLAY_KEYS = { ArrowLeft: 'left', a: 'left', ArrowRight: 'right', d: 'right', ArrowUp: 'gas', w: 'gas', ArrowDown: 'brake', s: 'brake' };
function steerKey(key, down) {
  const slot = PLAY_KEYS[key] ?? PLAY_KEYS[key.toLowerCase()];
  if (!slot) return false;
  keys[slot] = down;
  return true;
}

// On-screen pad, so the game is playable without a keyboard (phones). Pointer capture keeps the key
// held even when the finger slides off the button.
for (const button of /** @type {NodeListOf<HTMLElement>} */ (document.querySelectorAll('#pad button'))) {
  const slot = button.dataset.key;
  const set = (down) => (e) => { e.preventDefault(); keys[slot] = down; button.classList.toggle('active', down); };
  button.addEventListener('pointerdown', (e) => {
    set(true)(e); // before the capture: a capture failure must not swallow the press
    try { button.setPointerCapture(/** @type {PointerEvent} */ (e).pointerId); } catch { /* pointer already gone */ }
  });
  for (const type of ['pointerup', 'pointercancel', 'pointerleave']) button.addEventListener(type, set(false));
}
el('mode').addEventListener('click', () => setMode(mode === 'play' ? 'train' : 'play'));
window.addEventListener('resize', () => renderer.resize());
newRun();
setSpeed(1);
syncBreeding();
renderChampion();

let last = performance.now();
function frame(now) {
  requestAnimationFrame(frame); // schedule first: a throwing generation must not end the loop
  const elapsed = Math.min(0.25, (now - last) / 1000);
  last = now;
  if (!paused) {
    const [steps, bank] = nextSteps(acc, elapsed, speed);
    acc = bank;
    try {
      for (let i = 0; i < steps; i++) {
        if (mode === 'play') { race.step(1 / 60); continue; }
        sim.step(1 / 60);
        if (!sim.done) continue;
        if (rewindIndex !== null) { goLive(); continue; } // the replay is over, the live race is not
        maybeSaveChampion();
        sim.evolve();
      }
    } catch (err) {
      setPaused(true);
      console.error('simulation failed, paused', err);
    }
  }
  const world = mode === 'play' ? race : sim;
  renderer.selected = mode === 'play' ? race.player : selected;
  renderer.draw(world);
  if (mode === 'train') drawBrain();
  updateHud();
}

// The brain panel follows the leader, or the car you clicked.
function drawBrain() {
  const picked = selected && sim.cars.includes(selected) && selected.alive;
  const watched = picked ? selected : sim.leader;
  if (!watched) return;
  netView.draw(watched.net, watched.inputs);
  const [steer, gas] = watched.net.forward(watched.inputs);
  hud.netIo.textContent = `steer ${signed(steer)} · gas ${signed(gas)}`;
  el('brain-for').textContent = picked ? '(picked)' : '';
}
/** @type {any} */ (window).__racer = { get sim() { return sim; }, get race() { return race; }, get mode() { return mode; }, setMode, setSpeed, keys, renderer, get selected() { return selected; } };
requestAnimationFrame(frame);
