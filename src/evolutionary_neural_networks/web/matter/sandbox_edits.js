// Serializes sandbox edits and coalesces bursts into server batch ops.
// One in-flight request preserves pointer order; slow responses naturally
// coalesce more edits instead of building an unbounded HTTP request queue.
export function createEditQueue(send, { delay = 32, maxBatch = 512, onError = null } = {}) {
  const pending = [];
  let timer = null, running = null;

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
          const edits = pending.splice(0, maxBatch);
          const edit = edits.length === 1 ? edits[0] : { op: "batch", edits };
          try {
            await send(edit);
          } catch (error) {
            if (onError) onError(error);
          }
        }
      } finally {
        running = null;
        schedule();
      }
    })();
    return running;
  }

  function push(edit) {
    pending.push(edit);
    schedule();
  }

  function flush() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    return pump();
  }

  return { push, flush, get pendingCount() { return pending.length; } };
}
