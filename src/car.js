const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const DEG = Math.PI / 180;
const fan = (count, spread) => Array.from({ length: count }, (_, i) => -spread / 2 + (i * spread) / (count - 1));

// Sensor sets: ray angles relative to the heading, and the reach in px. Speed, lateral offset and
// heading error are always appended, so a brain has angles.length + 3 inputs.
export const SENSORS = {
  Simple: { angles: fan(3, 90 * DEG), max: 90 }, // 3 rays, tight fan
  Normal: { angles: fan(5, 180 * DEG), max: 90 }, // 5 rays over the half circle, the default
  Far: { angles: fan(5, 180 * DEG), max: 200 }, // same fan, sees more than twice as far
  Wide: { angles: fan(3, 180 * DEG), max: 90 }, // only 3 rays, but the whole half circle
  Asymmetric: { angles: [-90, -45, 0, 35].map((a) => a * DEG), max: 120 }, // biased to the left
  Complex: { angles: [-90, -55, -15, 35, 90].map((a) => a * DEG), max: 160 }, // uneven fan, long reach
};

export const CAR = {
  halfWidth: 7,
  maxSpeed: 240,
  accel: 240,
  braking: 460,
  drag: 18,
  lateralAccel: 440,
  turn: 2.8,
  sensorMax: SENSORS.Normal.max,
  sensorAngles: SENSORS.Normal.angles,
  inputs: SENSORS.Normal.angles.length + 3, // sensors + speed + lateral offset + heading error
};

// A different sensor set changes the input count, so this only applies to brains built afterwards.
export function setSensors(name = 'Normal') {
  const set = SENSORS[name] ?? SENSORS.Normal;
  CAR.sensorAngles = set.angles;
  CAR.sensorMax = set.max;
  CAR.inputs = set.angles.length + 3;
  return SENSORS[name] ? name : 'Normal';
}

export class Car {
  constructor(net, x, y, angle, startS, track) {
    this.net = net;
    this.x = x; this.y = y; this.angle = angle;
    this.speed = 0;
    this.alive = true;
    this.track = track;
    this.sPrev = startS;
    this.hint = -1;
    this.progress = 0;
    this.bestProgress = 0;
    this.idle = 0;
    this.age = 0;
    this.finished = false;
    this.finishTime = null;
    this.laps = 0;
    this.sensors = new Array(CAR.sensorAngles.length).fill(1);
    this.inputs = new Array(CAR.inputs).fill(0);
    this.brainState = net.createState?.();
    this.outputs = [0, 0];
    this.slip = 0;
    this.gas = 0;
    this.brake = 0;
    this.surfaceGrip = 1;
    this.gripScale = 1;
    this.trail = [{ x, y, speed: 0, brake: 0, time: 0, progress: 0 }];
    this.sectors = [];
    this.crashReason = '';
    this.traceClock = 0;
  }

  // Ray-march toward the wall; the distance field guarantees we never overshoot.
  readSensors() {
    const t = this.track, max = CAR.sensorMax;
    for (let i = 0; i < CAR.sensorAngles.length; i++) {
      const a = this.angle + CAR.sensorAngles[i];
      const dx = Math.cos(a), dy = Math.sin(a);
      let d = 0;
      for (let step = 0; step < 24; step++) {
        const clearance = t.clearanceAt(this.x + dx * d, this.y + dy * d) - CAR.halfWidth;
        if (clearance <= 0.5) break;
        d += Math.max(2, clearance * 0.9);
        if (d >= max) { d = max; break; }
      }
      this.sensors[i] = Math.max(0, Math.min(d, this.#obstacleDistance(dx, dy))) / max;
    }
    return this.sensors;
  }

  // Distance along a ray to the nearest obstacle circle, or Infinity if the ray misses them all.
  #obstacleDistance(dx, dy) {
    let best = Infinity;
    for (const o of this.track.obstacles) {
      const ox = o.x - this.x, oy = o.y - this.y;
      const proj = ox * dx + oy * dy;
      if (proj <= 0) continue;
      const half2 = o.r * o.r - (ox * ox + oy * oy - proj * proj);
      if (half2 >= 0) best = Math.min(best, proj - Math.sqrt(half2));
    }
    return best;
  }

  #hitsObstacle() {
    for (const o of this.track.obstacles) {
      const r = o.r + CAR.halfWidth;
      if ((this.x - o.x) ** 2 + (this.y - o.y) ** 2 < r * r) return true;
    }
    return false;
  }

  // Two extra inputs that local wall distances cannot express: how far off the centreline the car
  // sits, and how misaligned it is with the track. Uses last step's segment, which is close enough.
  #readTrackFrame() {
    const sg = this.track.segs[this.hint < 0 ? 0 : this.hint];
    const lateral = (this.x - sg.x) * -sg.uy + (this.y - sg.y) * sg.ux;
    let err = this.angle - Math.atan2(sg.uy, sg.ux);
    while (err > Math.PI) err -= 2 * Math.PI;
    while (err < -Math.PI) err += 2 * Math.PI;
    this.inputs[this.sensors.length + 1] = clamp(lateral / this.track.widthAt(this.sPrev), -1, 1);
    this.inputs[this.sensors.length + 2] = clamp(err, -1, 1);
  }

  update(dt, brake = 0) {
    this.age += dt;
    this.readSensors();
    this.#readTrackFrame();
    for (let i = 0; i < this.sensors.length; i++) this.inputs[i] = this.sensors[i];
    this.inputs[this.sensors.length] = this.speed / CAR.maxSpeed;
    this.outputs = this.net.forward(this.inputs, this.brainState);
    const [steer, drive] = this.outputs;
    this.gas = clamp(drive, 0, 1);
    this.brake = Math.max(clamp(-drive, 0, 1), clamp(brake, 0, 1));
    this.surfaceGrip = this.track.gripAt(this.sPrev) * (this.gripScale ?? 1);
    const wantedYaw = clamp(steer, -1, 1) * CAR.turn * this.speed / (this.speed + 35);
    const maxYaw = CAR.lateralAccel * this.surfaceGrip / Math.max(30, this.speed);
    this.slip = Math.max(0, Math.abs(wantedYaw) - maxYaw) / CAR.turn;
    const resistance = CAR.drag + this.speed * 0.025 + this.slip * 80;
    this.speed = clamp(this.speed + (this.gas * CAR.accel - this.brake * CAR.braking - resistance) * dt, 0, CAR.maxSpeed);
    this.angle += clamp(wantedYaw, -maxYaw, maxYaw) * dt;
    this.x += Math.cos(this.angle) * this.speed * dt;
    this.y += Math.sin(this.angle) * this.speed * dt;

    const near = this.#locate();
    this.hint = near.index;
    if (this.track.clearanceAt(this.x, this.y) < CAR.halfWidth) return this.#crash('wall');
    if (this.#hitsObstacle()) return this.#crash('obstacle');
    const L = this.track.length;
    // Only movement along the main loop is progress; a dead-end branch is drivable but gets you nowhere.
    if (near.dist <= this.track.widthAt(near.s)) {
      let ds = near.s - this.sPrev;
      if (near.switched) {
        // Crossed onto the other pass of a self-intersecting track: |ds| is huge, so the usual
        // wrap rule would flip its sign at the half-lap knife edge. Take the direction from heading.
        const sg = this.track.segs[near.index];
        const forward = Math.cos(this.angle - Math.atan2(sg.uy, sg.ux)) >= 0;
        ds = forward ? Math.abs(ds) : -Math.abs(ds);
      } else {
        if (ds > L / 2) ds -= L;
        if (ds < -L / 2) ds += L;
      }
      this.progress += ds;
    }
    this.sPrev = near.s;
    this.laps = Math.floor(this.progress / L);
    this.dist = near.dist;
    while (this.sectors.length < 3 && this.progress >= (this.sectors.length + 1) * L / 3) this.sectors.push(this.age);
    this.traceClock += dt;
    if (this.traceClock >= 0.08) {
      this.traceClock = 0;
      this.trail.push({ x: this.x, y: this.y, speed: this.speed, brake: this.brake, time: this.age, progress: this.progress });
      if (this.trail.length > 3000) this.trail = this.trail.filter((_, i) => i % 2 === 0);
    }

    if (this.progress > this.bestProgress + 0.5) { this.bestProgress = this.progress; this.idle = 0; }
    else if ((this.idle += dt) > 4) this.#crash('stalled');
  }

  #crash(reason) {
    this.alive = false;
    this.crashReason = reason;
    return false;
  }

  finish() {
    this.finished = true;
    this.finishTime = this.age;
    this.trail.push({ x: this.x, y: this.y, speed: this.speed, brake: this.brake, time: this.age, progress: this.progress });
  }

  // Nearest centreline point. The search window keeps it cheap, but on a self-intersecting track
  // the car can be on the other pass, which the window would mistake for a wall.
  #locate() {
    const limit = this.track.widthAt(this.sPrev) - CAR.halfWidth;
    const near = this.track.nearest(this.x, this.y, this.hint);
    if (near.dist <= limit) return near;
    const full = this.track.nearest(this.x, this.y);
    if (full.dist <= limit) return { ...full, switched: true };
    return near;
  }
}
