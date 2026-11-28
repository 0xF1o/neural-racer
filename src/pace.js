export const MAX_STEPS = 600;

// Steps to run this frame. The bank of unspent steps is capped at one frame's worth: an unbounded
// bank (what happens when the requested steps exceed the cap) keeps the old speed running for
// seconds after a slower one is picked. Returns [steps, leftover bank].
export function nextSteps(acc, elapsed, speed, cap = MAX_STEPS) {
  const banked = Math.min(acc + elapsed * 60 * speed, cap);
  const steps = Math.floor(banked);
  return [steps, banked - steps];
}
