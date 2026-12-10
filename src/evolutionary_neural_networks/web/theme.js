// Header theme toggle. The inline script in index.html sets the saved theme before the first paint, so this
// module only keeps the button label in step with the effective theme (saved choice, else the system setting).
// Clicking cycles system -> light -> dark -> system; the system state clears the saved key so the page follows
// the operating system again.
import { $ } from "./dom.js";

const KEY = "enn-dashboard-theme"; // must match the inline script in index.html
const NEXT = { system: "light", light: "dark", dark: "system" };

export function initThemeToggle() {
  const button = $("#themeToggle");
  if (!button) return;
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  const mode = () => document.documentElement.dataset.theme || "system";
  const effectiveDark = () => (mode() === "system" ? media.matches : mode() === "dark");
  const sync = () => {
    button.textContent = `Theme: ${mode()}`;
    button.setAttribute("aria-pressed", String(effectiveDark()));
    button.title = "Theme: click to cycle system, light, dark";
  };
  button.onclick = () => {
    const next = NEXT[mode()];
    if (next === "system") {
      delete document.documentElement.dataset.theme;
      try { localStorage.removeItem(KEY); } catch { /* private window: still applies for this visit */ }
    } else {
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem(KEY, next); } catch { /* private window: still applies for this visit */ }
    }
    sync();
  };
  if (media.addEventListener) media.addEventListener("change", sync);
  else if (media.addListener) media.addListener(sync);
  sync();
}
