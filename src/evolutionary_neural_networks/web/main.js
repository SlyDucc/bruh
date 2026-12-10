// Boot: register the views, wire the window, load the option schema, and start the refresh timers.
import { toast } from "./dom.js";
import { api } from "./api.js";
import { state } from "./state.js";
import { register } from "./router.js";
import { refreshLists, refreshGpu } from "./sidebar.js";
import { openExperiment, openEditor } from "./editor.js";
import { openRun, loadRun } from "./run.js";
import { openCompare } from "./compare.js";
import { initThemeToggle } from "./theme.js";

register("experiment", openExperiment);
register("editor", openEditor);
register("run", openRun);
register("compare", openCompare);
register("lists", refreshLists);
initThemeToggle();

window.addEventListener("resize", () => { if (state.view?.kind === "run") loadRun(false).catch(() => {}); });
(async () => {
  try { state.schema = await api("/api/options"); } catch (e) { toast(e.message, true); }
  await refreshLists();
  refreshGpu();
  setInterval(refreshLists, 3000);
  setInterval(refreshGpu, 5000);
})();
