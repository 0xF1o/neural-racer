# Neural Racer

A 2D race track where a population of cars — each driven by a tiny neural network — learns to get
around the track without hitting the wall. No training data, no backprop: just mutation, crossover
and survival of the quickest.

## Run it

```bash
python3 -m http.server 8123
```

Then open <http://localhost:8123>. No build step, no dependencies.

**Controls:** `1`–`5` speed (1×, 5×, 25×, 100×, Max) · `space` pause · `R` new run. Max runs at most
600 steps per frame — the simulation, not the drawing, is what sets that ceiling (~22ms of physics for
600 steps × 60 cars on one track).

## How it learns

Each car has a fan of range sensors in front of it, plus its speed, its lateral offset from the
centreline and its heading error — so `rays + 3` inputs — a stack of hidden layers, and 2 outputs:
steering and throttle. The default brain is 8 → 8 → 2 (5 rays).

**Sensor sets:** the **Sensors** picker changes what the car can see. Each set is a list of ray angles
and a reach, and the rays are normalised by that reach, so a long one does not simply read bigger:

| Set | Rays | Reach | What it is |
| --- | --- | --- | --- |
| Simple | 3 | 90 | tight 90° fan — the cheapest brain, 6 inputs |
| Normal | 5 | 90 | 5 rays over the full half circle, the default |
| Far | 5 | 200 | same fan, more than twice the reach |
| Wide | 3 | 90 | only 3 rays, but spread over the half circle |
| Asymmetric | 4 | 120 | biased to the left, so the car sees its own corner earlier |
| Complex | 5 | 160 | uneven fan, long reach — the most information per ray |

A different set changes the input count, so switching starts a fresh run, and the champion is stored
per sensor set as well as per track and target (lap times are not comparable across them).

Those last two inputs matter more than they look. On a normal loop the cars are at the physics limit
either way, but on the **Figure 8** they cut the best lap from 5.77s to 3.97s (−31%), because at the
crossing the wall distances alone are ambiguous and knowing your heading relative to the track is
what lets you commit to the shortcut.

**Tuning the brain:** the two sliders under the network diagram set the number of hidden layers
(0–4) and the neurons per layer (1–16). Changing either starts a fresh run, since a different shape
is a different brain that has to be trained from scratch.

**Tracks:** click the chips — Speedway, Serpent, Twister, Hairpins, Orbit, Corridor, Grand Prix,
Slalom, Figure 8, Labyrinth, Catacombs, Gauntlet, Pinball, or Random (a fresh drivable loop every
run). Pick **several and the population trains on all
of them at once**: every brain drives one car per selected track, so a generation has `60 × tracks`
cars but still 60 brains. A brain's fitness is the sum of what it did on each track, so it cannot
specialise — it has to work everywhere. Changing the selection **keeps the population and its
generation** and just puts those brains on the new layouts, so you can watch a trained population try
a track it has never seen. Only **New run** (or `R`, or changing the brain shape) throws the brains
away. The fitness chart starts over on a track change, because distances are not comparable between
tasks.

Training on several tracks is what makes a brain generalise: one track is a single layout to memorise,
five are a driving problem. It is also slower per generation (five times the cars), so the usual
progression is to learn on one track and then add the ones you care about.

Labyrinth and Catacombs are generated from a grid maze: the lap follows one long winding cycle and
the other maze corridors hang off it as real, drivable **dead ends**. They cost the car the 4-second
idle timeout rather than a wall, so a wrong turn is survivable but never profitable. Gauntlet and
**Pinball** add **pillars**: the sensors see them, they sit on the track with a car-sized gap, and
touching one ends the run — Pinball has one in nearly every corner.

**Target:** 1, 3, 5 or 10 laps. The time cap scales with it (20s per lap), so a finisher is never cut
off. Switching target keeps the brains, like switching tracks.

**Replay a generation:** the arrows under the generation counter rewind through the last 24
populations and race them again. The live population is frozen while you watch — a replayed
population is not scored and cannot become the parent of the next generation — and **Live** (or the
end of the replayed race) puts you back on the current one. One generation of weights is about 43 KB,
which is why the history is capped rather than unlimited.

**Play:** the **Play** button puts you on the first selected track against seven of the population's
best brains, with the saved champion in the front slot — so you race the record you are trying to
beat. Arrow keys or WASD, or the on-screen pad on a phone. You get a **brake**, which no brain has:
the brains have two outputs (steer, throttle) and adding a third would change the input shape and
invalidate every saved champion. The brake is what makes the race winnable. Speed is forced to 1×
while you drive, `Space` pauses and `R` restarts.

**Champion:** the best lap **of the current task** — that track (or set of tracks) at that target — is
saved automatically (browser storage) with the brain shape it was trained for, and switching track or
target shows the champion of the task you switched to. Lap times are not comparable between tasks, so
a fast lap on Speedway never overwrites one on the Figure 8, and with several tracks selected the
champion is the best **total** over all of them. **Load** drops it into the current run,
**Download** exports it as JSON, **Forget** deletes it. A champion trained for a different brain
shape is greyed out rather than silently mismatched. Records saved by older versions are migrated to
their task on first load.

**Inspect a car:** click or tap any car on the track to watch *its* brain in the panel; click empty
space to go back to following the leader.

**Breeding:** three schemes, same task, same population:

- **Genetic** (default) — elitism + tournament selection + crossover + Gaussian mutation. Roughly 30%
  cheaper per generation.
- **Neuroevo** — the [FlappyLearning](https://github.com/xviniette/FlappyLearning) scheme, ported into
  our own net: elites unchanged, 20% fresh random brains each generation, and every other child is a
  ranked partner crossed with the champion instead of a tournament-picked pair. No tournament means no
  weak parent is ever ignored, which makes it the fastest to iterate and the weakest at the peak.
- **CMA-ES** — adapts a full covariance matrix over the weights. Reaches a better lap and, more
  importantly, reaches it *reliably*. Includes IPOP restarts: if it stops improving for 300
  generations it starts again around the best brain found, with a wider population.
  It is only offered for brains of up to 150 weights: the covariance eigendecomposition is O(dim³)
  and runs on the UI thread, so a 4×16 brain (994 weights) would block the page for over a minute
  per generation — and a population of 60 could not estimate a covariance that wide anyway.

Measured over three seeds on Serpent, equal wall-clock budget:

| | best lap | per-seed spread | gens in 8s |
| --- | --- | --- | --- |
| Genetic | **6.70 s** | 6.70 – 6.92 | ~200 |
| Neuroevo | 6.88 s | 6.88 – 7.07 | ~240 |
| CMA-ES | 6.75 s | 6.75 – 6.88 | ~120 |

On the harder 3-lap Twister GA and CMA-ES are level (24.29s GA vs 24.58s CMA-ES), so neither dominates:
CMA-ES is the more reliable finisher, the GA the quicker to iterate. Neuroevo gets the most generations
per second but is the weakest of the three on lap time, because polishing the current best and throwing
20% of the population away on fresh brains at the same time is a lot of wasted cars. That is why all
three are selectable rather than one replacing the others.

The **Figure 8** is the only track that crosses itself. Both passes meet at the centre, so a car that
turns hard there can hop onto the other pass and skip half a lap. That shortcut is deliberate, and the
physics do not police it: if the network finds it, it gets the distance. (Progress is counted along
the centreline, so a shortcut is worth exactly the distance saved.)

1. 60 cars spawn on the same spot. Every step each car reads its sensors, feeds them forward through
   its network and moves. With several tracks selected, each brain drives one car on each of them, so
   the same weights face every layout in the same generation.
2. A car dies when its body touches the wall, or when it has made no progress for 4 seconds. A car
   that reaches the target distance (one lap) is finished and parked for the rest of the generation.
3. The generation ends as soon as nobody is still racing — everyone crashed or finished. The 20 second
   cap is only a safety net for cars that survive but never finish.
4. The two best are copied unchanged (elitism), everyone else is a crossover of two tournament-picked
   parents plus a small mutation of every weight. (Neuroevo crosses the champion with every ranked
   parent in turn and injects 20% fresh brains.)
5. Fitness is **lap time**: finishers always outrank non-finishers, and among finishers the quicker
   lap wins. Non-finishers are ranked by distance, so the population first learns "don't crash",
   then "finish", then "finish faster". On several tracks a brain only counts as a finisher when it
   finished all of them, and its time is the **total** — so selection rewards consistency across the
   layouts rather than one lucky lap.

Scoring lap time rather than "distance in 20 seconds" is what stops the learning from flattening out.
Distance saturates at `maxSpeed × maxTime`, so once cars survive the full window every one of them
scores the same and selection has nothing left to choose between. Lap time has no ceiling: a finished
car can always be a little quicker. In practice the best lap falls from ~18s to ~7s over the first
few dozen generations, and the fitness chart shows that curve directly. The **Leader brain** panel draws the leading car's network
live: node brightness is the activation, edge colour and thickness the weight (cyan excites, red
inhibits), and the line under it shows what it is currently asking for (steer, gas).

## Code

| File | What it does |
| --- | --- |
| `src/track.js` | Tracks (presets, random loops, the figure 8, grid mazes with dead ends, obstacles), nearest-point lookup and the distance field used for sensors and collisions |
| `src/net.js` | Feed-forward network in a flat weight array: forward, trace, clone, mutate, crossover |
| `src/car.js` | Car physics, the sensor sets and their ray marching (walls and obstacles), lap and crash detection |
| `src/sim.js` | Population, step loop, scoring, selection and breeding (GA, Neuroevo or CMA-ES); one brain per car per selected track; the last 24 populations, for replay |
| `src/cmaes.js` | CMA-ES optimiser: Jacobi eigendecomposition of the covariance, IPOP restarts |
| `src/champion.js` | Best-brain storage in localStorage, plus JSON download |
| `src/render.js` | Canvas drawing: a cell per track, cars, leaders' sensor rays |
| `src/netview.js` | Canvas drawing of the leader's network: nodes, weights, activations |
| `src/main.js` | Loop, speed multiplier, mode switch, HUD, chart and generation replay |
| `src/play.js` | Play mode: one track, the human car, and the population's best brains as rivals |
| `src/pace.js` | Frame pacing: how many simulation steps a frame runs, without banking a backlog |

The simulation is DOM-free, so it also runs in Node:

```bash
npm test
npm run typecheck # JSDoc types checked over the plain JS, no build step
```
