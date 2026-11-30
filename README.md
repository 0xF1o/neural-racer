# Neural Racer

A browser-based driving and evolution lab. A population of 60 tiny neural networks learns to race:
first survive, then finish every circuit, then improve its time. No build step or runtime dependencies.

## Run

Serve this directory over HTTP, for example:

```powershell
uv run --python 3.13 python -m http.server 8123 --bind 127.0.0.1
```

Open <http://localhost:8123>. Controls: **1-5** simulation speed, **Space** pause, **R** new run.
Max is capped at 600 simulation steps per frame. **Play** races a human against seven trained brains;
use arrows/WASD or the touch pad. Down/S brakes. Everyone uses the same physics.

## Driving

Controllers produce two values: steering and **signed drive**. Positive drive accelerates, zero
coasts with rolling resistance, and negative drive brakes. Braking never reverses the car.
Steering is limited by speed and surface grip: enter too quickly and the car understeers and scrubs
speed. A parked car cannot rotate in place. This is lightweight arcade physics, not a tyre simulator.

The inputs are a configurable fan of range sensors, speed, lateral offset and heading error
(`rays + 3` inputs). Sensors see local road widths, walls and circular obstacles. Sensor sets:

| Set | Rays | Reach |
| --- | --- | --- |
| Simple | 3 | 90 |
| Normal | 5 | 90 |
| Far | 5 | 200 |
| Wide | 3 | 90 |
| Asymmetric | 4 | 120 |
| Complex | 5 | 160 |

Changing the sensor set or fixed brain architecture starts a new population.

## Circuits and editor

The original Speedway, Serpent, Twister, Hairpins, Orbit, Corridor, Grand Prix, Slalom, Figure 8,
Labyrinth, Catacombs, Gauntlet, Pinball and Random circuits remain available. Random produces a new
radial loop on a new run. Figure 8 intentionally permits shortcuts at its crossing; the mazes have
drivable dead ends, and Gauntlet/Pinball have sensor-visible pillars.

The new circuits use straights joined by rounded corners rather than just wavy radial loops:

- **Brakepoint:** long acceleration zones and tight corners that reward speed management.
- **Switchback:** linked changes of direction and a narrowing sector.
- **Alpine:** variable cornering demands and reduced-grip sectors.
- **Challenge:** seeded variations of technical layouts, widths and grip.

Blue road sectors have reduced grip. Narrowing and surface zones ramp through their transitions.

**Circuit editor** opens a control-point canvas. Click empty space to append a point in driving
order, drag a point to move it, or right-click it to remove it. Remove-last also works on touch
devices. Choose width and middle-sector grip, then **Save & drive**. At least four points are
required; intersections, overlapping road corridors and unviable corners are rejected with an
explanation. The sketch shows control points; the applied circuit rounds their corners.
**Use saved circuit** restores the last valid custom layout after reloading the page.

Track chips select several circuits at once. Each brain drives an independent car on each selected
track. Switching the selected circuits keeps the population but clears task-specific race history.
Targets of 1, 3, 5 and 10 laps have time budgets of 20 seconds per lap.

## Evolving brains

| Mode | What changes |
| --- | --- |
| **Adaptive genetic** | Weights, plus inherited mutation rate and strength |
| **Neuroevo** | Champion/partner crossover, elites and 20% fresh random brains |
| **CMA-ES** | Adaptive search distribution over a fixed vector of weights |
| **NEAT - growing brains** | Weights, connections and hidden neurons, with speciation |

Fixed brains start at **8 -> 8 -> 2** with Normal sensors. Sliders select 0-4 hidden layers and
1-16 neurons per layer. CMA-ES is limited to 150 weights because its full-covariance decomposition
runs on the UI thread. It retains stagnation-triggered population-expanding restarts.

NEAT starts with minimal input/output graphs. Mutations add connections or split an existing
connection with a new neuron; historical innovations align crossover. Compatibility-based species
and shared fitness protect distinct lineages. Graphs remain acyclic and are bounded to 32 hidden
neurons and 160 enabled connections. Complexity need not grow if a small brain already solves the
task. Architecture sliders are disabled in this mode.

Two optional experiments work with both fixed and growing brains:

- **Recurrent memory:** self-feedback retains recent neuron activity between driving steps.
  This is memory, not learning by itself.
- **Learn during race:** bounded Hebbian plasticity adjusts a car's runtime weights from activity.
  This is not reward-driven backpropagation and is not guaranteed to improve lap times.

Each car owns its memory, runtime weights and activations, even when several tracks share one
genome. Driving never changes the inherited weights. Every race resets runtime adaptation;
champions save the inherited genome and its learning settings, not a particular car's temporary
state. The network diagram observes the last activations without advancing memory or learning.
No network executes or rewrites JavaScript.

## Training and unseen evaluation

- **Selected circuits:** fixed layouts and starts; directly comparable lap records.
- **Selected + varied starts/grip:** identical conditions for all competitors in a generation,
  with reproducible changes to starting position, heading, lateral offset and grip.
- **Seeded challenge rotation:** a shared training batch rotates every five generations.

Selection normalises progress by track length. Finishing **every** track strictly outranks any
partial championship; among complete runs, total time decides. Partial runs balance completion,
worst-track progress and mean progress, so a long easy track cannot dominate the task.

**Test unseen circuits** evaluates eight frozen candidates on three fixed holdout layouts.
It reports finish rate, worst-track progress and total time when all tracks were completed.
Evaluation has independent cars/state and never contributes to breeding. These fixed tests, not
mixed-layout training lap records, are the comparison point for randomised training.
Compare algorithms using equal wall-clock budgets rather than generation counts.

Cars stop on a wall/pillar collision, after four seconds without progress, on finishing the target,
or at the generation time limit. A generation ends as soon as no cars remain racing.

## Watching evolution

- Click a car to inspect its brain; click empty space to follow the leader again.
- **Speed/brake trail:** the watched car's path, coloured by speed; red indicates braking.
- **Champion ghost:** the best previous trajectory on the same layout, plus sector-time deltas.
- **Crash heatmap:** a bounded rolling history of collision locations.
- **Evolution journal:** recent winning ancestors, species, first championship, records and
  structural-mutation summaries. NEAT cars are coloured by species.
- Generation arrows replay the last 24 populations without using them as parents.

Fixed-task champions are automatically saved to browser storage. **Load** injects a complete
genome, **Download** exports it as JSON, and **Forget** clears the current task's record.
Keys include actual geometry, widths, grip, obstacles, sensors, brain kind/architecture, learning
settings and lap target. Different random/custom layouts do not overwrite each other's records.
Saved ghost trajectories can be shown again after reload. Varied training does not save lap
champions because its conditions are not comparable.

The expanded physics uses a fresh save format. Old champions are deliberately not migrated.
Storage and simulation failures produce a visible warning instead of pretending to succeed.

## Development

```powershell
npm ci
npm test
npm run typecheck
```

The simulation is DOM-free and runs in Node. Tests cover learning, physics, task scoring, geometry,
structural mutation, species, controller-state isolation, genome persistence and held-out evaluation.

| Module | Responsibility |
| --- | --- |
| [track.js](src/track.js), [courses.js](src/courses.js) | Geometry, circuits, width/grip zones, distance fields and validation |
| [car.js](src/car.js) | Sensors, physics, progress and telemetry |
| [net.js](src/net.js), [neat.js](src/neat.js) | Fixed/adaptive brains, graph evolution and genome validation |
| [sim.js](src/sim.js), [cmaes.js](src/cmaes.js) | Selection, breeding, population replay and optimisation |
| [training.js](src/training.js) | Seeded training batches and independent holdout races |
| [editor.js](src/editor.js) | Custom circuit editing and persistence |
| [render.js](src/render.js), [netview.js](src/netview.js) | Track, telemetry and network visualisation |
| [champion.js](src/champion.js), [storage.js](src/storage.js) | Versioned records, downloads and visible storage errors |
| [main.js](src/main.js), [play.js](src/play.js), [pace.js](src/pace.js) | UI, human races and bounded frame pacing |
