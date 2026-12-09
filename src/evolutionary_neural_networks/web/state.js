// The one shared mutable state object, and the polling timers that hang off it.
export const state = { schema: [], experiments: [], runs: [], view: null, compare: new Set(), timer: null };
export function stopPolling() {
  clearInterval(state.timer); state.timer = null;
  clearInterval(state.worldTimer); state.worldTimer = null;
}
