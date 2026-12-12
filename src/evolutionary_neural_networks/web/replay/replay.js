// The arena replay section of an evolution search run (ADR 0008 section 5): record a replay
// job from a genome file, poll the replay list, load one replay's data once, and play it back
// with the map, timeline, message raster, agent panel, and brain panel beside it.

import { $ } from "../dom.js";
import { state } from "../state.js";
import { collectEls, createReplayCtx, syncReplayGenomes } from "./replay_dom.js";
import { alive, wireTransport, wireMapPick, wireRasterAndKeys } from "./replay_playback.js";
import { loadList, schedulePoll, wireRecord, wireCompare } from "./replay_load.js";

export { replaySection, syncReplayGenomes } from "./replay_dom.js";

export function bindReplay(detail) {
  const card = $("#replayCard");
  if (!card) return;
  const runName = detail.name;
  const s = {
    detail,
    card,
    els: collectEls(card),
    ctx: createReplayCtx(),
    runName,
    encRun: encodeURIComponent(runName),
    view: state.view,
  };
  wireCompare(s);
  wireRecord(s);
  wireTransport(s);
  wireMapPick(s);
  wireRasterAndKeys(s);
  syncReplayGenomes(detail);
  loadList(s).then((busy) => {
    if (busy && alive(s)) schedulePoll(s);
  });
  return s.ctx;
}
