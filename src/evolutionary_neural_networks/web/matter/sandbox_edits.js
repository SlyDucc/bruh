// Serializes sandbox edits and coalesces bursts into server batch ops.
// One in-flight request preserves pointer order; slow responses naturally
// coalesce more edits instead of building an unbounded HTTP request queue.
// The queue is the single edit queue: onChange fires on push, drop, batch
// start, and batch finish; onBatchCommitted(oldestPushMs) fires after send.
export function createEditQueue(send, {
  delay = 32, maxBatch = 512, onError = null, onChange = null, onBatchCommitted = null,
} = {}) {
  const pending = [];
  let inFlight = [], timer = null, running = null;
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
  const emit = () => { if (onChange) onChange(); };

  function schedule() {
    if (running || timer !== null || !pending.length) return;
    timer = setTimeout(() => {
      timer = null;
      pump();
    }, delay);
  }

  function pump() {
    if (running) return running;
    if (!pending.length) return Promise.resolve();
    running = (async () => {
      await Promise.resolve(); // install `running` before any synchronous send failure
      try {
        while (pending.length) {
          const batch = pending.splice(0, maxBatch);
          inFlight = batch;
          const edits = batch.map((entry) => entry.edit);
          const edit = edits.length === 1 ? edits[0] : { op: "batch", edits };
          emit(); // batch start: pending preview now shows the in-flight batch
          let committed = true;
          try {
            await send(edit);
          } catch (error) {
            committed = false;
            if (onError) onError(error);
          }
          const oldestPushMs = batch.length ? now() - batch[0].t0 : 0;
          inFlight = [];
          emit(); // batch finish: preview drops the committed edits
          if (committed && onBatchCommitted) onBatchCommitted(oldestPushMs);
        }
      } finally {
        running = null;
        schedule();
      }
    })();
    return running;
  }

  function push(edit) {
    pending.push({ edit, t0: now() });
    emit();
    schedule();
  }

  function dropPending() {
    pending.length = 0;
    if (timer !== null) clearTimeout(timer);
    timer = null;
    emit();
  }

  function activeEdits() {
    return [...inFlight.map((entry) => entry.edit), ...pending.map((entry) => entry.edit)];
  }

  function flush() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    return pump();
  }

  return {
    push, flush, dropPending, activeEdits,
    get pendingCount() { return pending.length; },
  };
}
