// The world editor for arena replays (ADR 0008 section 6, slice 1).
export { createEditor } from "./editor.js";
export { hostFromReplay, mountReplayEditor } from "./mount.js";
export {
  BRUSH_SIZES, EDIT_KINDS, EditQueue, ablationEdit, agentAddEdit, agentDeleteEdit,
  agentEnergyEdit, agentMoveEdit, brushCells, describeEdit, eraseEdit, foodEdit, validateEdit,
} from "./edits.js";
