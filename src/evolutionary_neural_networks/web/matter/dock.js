// Build the tabs of the dock next to the 3D view, show one page at a time, and let the user resize the dock.
// The pages are in matter_viewer.html. A mode names the pages that it uses, and the other pages stay hidden.
const DOCK_WIDTH_KEY = "matter-dock-width";
const DEFAULT_WIDTH = 360;
const MIN_DOCK_WIDTH = 240;
const MIN_VIEW_WIDTH = 280;

function maxDockWidth(root) {
  const row = root.parentElement;
  const total = row ? row.getBoundingClientRect().width : window.innerWidth;
  return Math.max(MIN_DOCK_WIDTH, Math.round(total - MIN_VIEW_WIDTH));
}

function loadDockWidth() {
  try {
    const saved = Number(localStorage.getItem(DOCK_WIDTH_KEY));
    return Number.isFinite(saved) && saved >= MIN_DOCK_WIDTH ? saved : DEFAULT_WIDTH;
  } catch {
    return DEFAULT_WIDTH;
  }
}

function saveDockWidth(width) {
  try {
    localStorage.setItem(DOCK_WIDTH_KEY, String(width));
  } catch { /* Storage may be blocked. */ }
}

function initDockResize(root, onResize) {
  const handle = document.getElementById("dock-resizer");
  if (!handle) return;
  const apply = (width, persist = false) => {
    const max = maxDockWidth(root);
    const clamped = Math.min(max, Math.max(MIN_DOCK_WIDTH, Math.round(width)));
    root.style.setProperty("--dock-width", clamped + "px");
    handle.setAttribute("aria-valuemin", String(MIN_DOCK_WIDTH));
    handle.setAttribute("aria-valuemax", String(max));
    handle.setAttribute("aria-valuenow", String(clamped));
    if (persist) saveDockWidth(clamped);
    if (onResize) onResize();
    return clamped;
  };
  let wanted = loadDockWidth();
  apply(wanted);
  let pointer = null;
  const stop = (ev) => {
    if (pointer !== ev.pointerId) return;
    pointer = null;
    document.body.classList.remove("resizing-dock");
    saveDockWidth(wanted);
  };
  handle.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    ev.preventDefault();
    pointer = ev.pointerId;
    document.body.classList.add("resizing-dock");
    try { handle.setPointerCapture(ev.pointerId); } catch { /* Best effort. */ }
  });
  handle.addEventListener("pointermove", (ev) => {
    if (pointer !== ev.pointerId) return;
    const row = root.parentElement;
    const right = row ? row.getBoundingClientRect().right : window.innerWidth;
    wanted = apply(right - ev.clientX);
  });
  handle.addEventListener("pointerup", stop);
  handle.addEventListener("pointercancel", stop);
  handle.addEventListener("dblclick", () => { wanted = apply(DEFAULT_WIDTH, true); });
  handle.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 64 : 24;
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    ev.preventDefault();
    wanted = apply(apply(wanted) + (ev.key === "ArrowLeft" ? step : -step), true);
  });
  // A narrow window limits the shown width, but keeps the width that the user set.
  window.addEventListener("resize", () => apply(wanted));
}

export function createDock(names, onResize) {
  const root = document.getElementById("dock"), nav = root.querySelector(".dock-nav");
  const pages = new Map(names.map(name => [name, root.querySelector(`.dock-page[data-page="${name}"]`)]));
  const buttons = new Map();
  const open = name => {
    const shown = pages.has(name) ? name : names[0];
    for (const [key, page] of pages) {
      page.hidden = key !== shown;
      buttons.get(key).setAttribute("aria-pressed", String(key === shown));
    }
    // The address keeps the page, so a reload returns to it.
    history.replaceState(null, "", "#" + shown);
  };
  for (const name of names) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.onclick = () => open(name);
    buttons.set(name, button);
    nav.append(button);
  }
  initDockResize(root, onResize);
  open(location.hash.slice(1));
  return { open, page: name => pages.get(name) };
}
