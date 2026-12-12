// World-editor terrain tools (ADR 0008 section 6, step 7): poison, water, and land
// brushes, the patch and predator tools, the rules panel, the new-arena branch
// starter, and the save-map dialog. Mounted beside the slice-1 editor (editor.js);
// edits queue at the current step while paused and apply through the same branch
// routes. This module never steers an agent by hand: brains always choose actions.
//
// Visibility (from the replay meta, see edits2.js):
//   poison brush   only when meta.flags.FOOD_CUES is true
//   patch tool     only when FOOD_PATCHES is above 0
//   predator tool  only when the arena has predators
//   rules panel    inputs only for keys present in meta.rules
// Water and land brushes always show; land preview paints the final land look, and
// water preview paints the final water look, before anything is applied.
//
// Host adapter (the replay view passes this in):
//   canvas          the map canvas element (required)
//   container       element to put the toolbar in (default: a wrapper left of the canvas)
//   getReplay()     normalized replay ({mapW, mapH, agents, arrays, meta}) or null
//   getStep()       current step number
//   pause()         pause playback (called before any edit queues)
//   runName         run name for the API paths
//   replayName()    current replay file name (the branch parent)
//   getBranchId()   current branch id when the view shows a branch (optional)
//   getBranchRecord() branch record/state with modified_rules (optional)
//   getSeed()       default seed for the new-arena starter (optional)
//   getSavedMaps()  saved map names for the starter select (optional, sync array)
//   onBranchCreated(result) optional: a new-arena branch was started
//   api(path, body) optional fetch wrapper (default: ../../api.js)
//   announce(msg, err) optional toast (default: dom.js toast)
//
// Combined mount (mount.js, the replay card): host.combinedRail/combinedPanel/sharedQueue
// put this toolset's buttons and sections into the slice-1 editor's rail and panel, queue
// its edits in the shared queue, and apply through the slice-1 editor's one Apply; its own
// rail, list, and Undo/Redo/Apply row stay unmounted. Without them the toolset mounts its
// own standalone editor (the harness page).
//
// Apply flow: with a branch id, POST .../branches/{id}/control {action: "apply_edits"};
// otherwise POST .../replays/{name}/branch {step, seed, edits}. A successful apply
// dispatches "enn:branch-ready" (detail {id, state}) on the canvas. All page text
// goes in with textContent; nothing here uses innerHTML.

import { buildBrushSection, buildPatchSection, buildPredatorSection, wirePointer, destroyTools, refreshBrushButtons, refresh, setTool } from "./tools2_pointer.js";
import { api as defaultApi } from "../../api.js";
import { toast as defaultToast } from "../../dom.js";
import { EditQueue2, hasFoodCues, hasFoodPatches, hasPredators } from "./edits2.js";
import { buildToolsRail, buildRulesSection, buildArenaSection, buildMapSection, buildActionRow, buildHeadRow, mountCanvas, applyEdits, startNewArena, saveMap } from "./tools2_dialogs.js";
import { drawPreview } from "./tools2_preview.js";

export const BRUSH_SIZES = [1, 3, 5];

export const TOOL_DEFS = [
  { id: "poison", label: "Poison brush", hint: "Drag to paint poison (only in arenas with food cues)." },
  { id: "water", label: "Water brush",
    hint: "Drag to make cells water. Preview shows the final water look; food on those cells is deleted." },
  { id: "land", label: "Land brush", hint: "Drag to make water cells land again. Preview shows the final land look." },
  { id: "patch", label: "Patch tool", hint: "Add, move, or delete a food patch centre (mode below)." },
  { id: "predator", label: "Predator tool", hint: "Add, move, or delete a predator (mode below)." },
  { id: "rules", label: "Rules panel", hint: "Shows the rules panel: queue rule changes from this step." },
];

// The tool ids shown for a replay meta (pure; tools2.js filters its buttons by this).
export function slice2ToolsFor(replay) {
  const tools = [];
  if (hasFoodCues(replay)) tools.push("poison");
  tools.push("water", "land");
  if (hasFoodPatches(replay)) tools.push("patch");
  if (hasPredators(replay)) tools.push("predator");
  tools.push("rules");
  return tools;
}

export function createToolsState(host) {
  const combined = Boolean(host.combinedRail && host.combinedPanel && host.sharedQueue);
  const s = {
    host,
    canvas: host.canvas,
    apiFn: host.api || defaultApi,
    combined,
    queue: combined ? host.sharedQueue : new EditQueue2(),
    encRun: encodeURIComponent(host.runName || ""),
    tool: "water",
    brushIndex: 0,
    stroke: null,
    hoverCell: null,
    pendingPatch: null,
    pendingPredator: null,
    applying: false,
    destroyed: false,
    rulesReplay: null,
    toolButtons: new Map(),
    brushButtons: [],
  };
  s.announce = (msg, err) => {
    if (host.announce) host.announce(msg, err);
    else defaultToast(msg, err);
  };
  s.replay = () => (host.getReplay ? host.getReplay() : null);
  s.stepNow = () => (host.getStep ? host.getStep() : 0);
  s.brushSize = () => BRUSH_SIZES[s.brushIndex];
  return s;
}


export function createSlice2Tools(host) {
  if (!host || !host.canvas) throw new Error("createSlice2Tools needs a host with a map canvas");
  const s = createToolsState(host);
  buildToolsRail(s);
  buildBrushSection(s);
  buildPatchSection(s);
  buildPredatorSection(s);
  buildRulesSection(s);
  buildArenaSection(s);
  buildMapSection(s);
  buildActionRow(s);
  buildHeadRow(s);
  mountCanvas(s);
  wirePointer(s);
  refreshBrushButtons(s);
  refresh(s);
  setTool(s, s.toolButtons.get("poison") && !s.toolButtons.get("poison").hidden ? "poison" : s.tool);
  return {
    queue: s.queue,
    getEdits: () => s.queue.toJSON(),
    setTool: (next) => setTool(s, next),
    getTool: () => s.tool,
    refresh: () => refresh(s),
    drawPreview: () => drawPreview(s),
    applyEdits: () => applyEdits(s),
    startNewArena: () => startNewArena(s),
    saveMap: () => saveMap(s),
    destroy() { destroyTools(s); },
  };
}
