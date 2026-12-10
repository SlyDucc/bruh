// Terrain editor tools (ADR 0008 section 6, step 7): poison/water/land brushes, patch
// and predator tools, rules panel, new-arena starter, and save-map dialog, plus the
// branch compare view. Mount beside the slice-1 editor (editor.js); integration
// wiring in the replay view is one call each:
//
//   import { createSlice2Tools } from "./editor/tools2.js";
//   const tools2 = createSlice2Tools({ canvas, container, getReplay, getStep, pause,
//     runName, replayName, getBranchId, getBranchRecord, getSavedMaps, api, announce });
//   import { openBranchCompare } from "./compare-branch.js";
//   openBranchCompare(el, { parent, branch, branchRecord, loadParent, loadBranch });
export { createSlice2Tools, slice2ToolsFor } from "./tools2.js";
export { openBranchCompare, statsAt, finalStats, drawMiniMap } from "../compare-branch.js";
export {
  EDIT2_KINDS, EditQueue2, currentRules, describeEdit2, flagOf, hasFoodCues,
  hasFoodPatches, hasPredators, isModifiedRules, landEdit, modifiedRulesLabel,
  newArenaRequest, patchAddEdit, patchCenters, patchDeleteEdit, patchMoveEdit,
  poisonEdit, predatorAddEdit, predatorDeleteEdit, predatorMoveEdit,
  predatorPositions, ruleKeys, rulesEdit, saveMapRequest, validateEdit2, waterEdit,
  RULE_KEYS, RULE_LABELS, nearestPatchIndex,
} from "./edits2.js";
