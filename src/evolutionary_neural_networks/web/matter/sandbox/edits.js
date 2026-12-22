// Serializes sandbox edits and coalesces bursts into server batch ops.
// One in-flight request preserves pointer order; slow responses naturally
// coalesce more edits instead of building an unbounded HTTP request queue.
// The queue is the single edit queue: onChange fires on push, drop, batch
// start, and batch finish; onBatchCommitted(oldestPushMs, edits) after send.
// getEpoch, when given, tags each batch at pump time with the world epoch
// so the server can reject edits queued before a reset; a null or undefined
// epoch leaves the request untagged for backward compatibility.
// A stroke id joins the batches of one pointer stroke into one undo step,
// so a batch never mixes strokes.
export function tagEditBatch(edits, epoch, stroke) {
  const tags = {};
  if (epoch !== null && epoch !== undefined) tags.epoch = epoch;
  if (stroke) tags.stroke = stroke;
  return edits.length === 1 ? { ...edits[0], ...tags } : { op: "batch", ...tags, edits };
}
function takeBatch(state) {
  const stroke = state.pending[0].stroke;
  let n = 1;
  while (n < Math.min(state.pending.length, state.maxBatch) && state.pending[n].stroke === stroke) n += 1;
  return state.pending.splice(0, n);
}
function nowMs() { return typeof performance !== "undefined" ? performance.now() : Date.now(); }
function emit(state) { if (state.onChange) state.onChange(); }
function schedule(state) {
  if (state.running || state.timer !== null || !state.pending.length) return;
  state.timer = setTimeout(() => { state.timer = null; pump(state); }, state.delay);
}
async function sendBatch(state, batch) {
  state.inFlight = batch;
  const edits = batch.map((entry) => entry.edit);
  const epoch = state.getEpoch ? state.getEpoch() : undefined;
  emit(state); // batch start: pending preview now shows the in-flight batch
  let committed = true;
  try { await state.send(tagEditBatch(edits, epoch, batch[0].stroke)); }
  catch (error) { committed = false; if (state.onError) state.onError(error); }
  const oldestPushMs = batch.length ? nowMs() - batch[0].t0 : 0;
  state.inFlight = [];
  emit(state); // batch finish: preview drops the committed edits
  if (committed && state.onBatchCommitted) state.onBatchCommitted(oldestPushMs, edits);
}
async function pumpLoop(state) {
  while (state.pending.length) {
    await sendBatch(state, takeBatch(state));
  }
}
function pump(state) {
  if (state.running) return state.running;
  if (!state.pending.length) return Promise.resolve();
  state.running = (async () => {
    await Promise.resolve(); // install `running` before any synchronous send failure
    try { await pumpLoop(state); }
    finally { state.running = null; schedule(state); }
  })();
  return state.running;
}
export function createEditQueue(send, {
  delay = 32, maxBatch = 512, onError = null, onChange = null, onBatchCommitted = null, getEpoch = null,
} = {}) {
  const state = { send, delay, maxBatch, onError, onChange, onBatchCommitted, getEpoch,
    pending: [], inFlight: [], timer: null, running: null };
  return {
    push(edit, stroke) { state.pending.push({ edit, stroke, t0: nowMs() }); emit(state); schedule(state); },
    flush() {
      if (state.timer !== null) clearTimeout(state.timer);
      state.timer = null;
      return pump(state);
    },
    dropPending() {
      state.pending.length = 0;
      if (state.timer !== null) clearTimeout(state.timer);
      state.timer = null;
      emit(state);
    },
    activeEdits() { return [...state.inFlight.map((e) => e.edit), ...state.pending.map((e) => e.edit)]; },
    get pendingCount() { return state.pending.length; },
  };
}
