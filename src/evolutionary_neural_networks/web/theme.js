// Header theme toggle. The inline script in index.html sets the saved theme before the first paint, so this
// module only keeps the button label in step with the effective theme (saved choice, else the system setting).
import { $ } from "./dom.js";

const KEY = "enn-dashboard-theme"; // must match the inline script in index.html

export function initThemeToggle() {
  const button = $("#themeToggle");
  if (!button) return;
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  const effectiveDark = () =>
    document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark" : media.matches;
  const sync = () => {
    const dark = effectiveDark();
    button.textContent = dark ? "Light mode" : "Dark mode";
    button.setAttribute("aria-pressed", String(dark));
    button.title = document.documentElement.dataset.theme
      ? "Theme saved in this browser"
      : "Theme follows your system setting";
  };
  button.onclick = () => {
    const next = effectiveDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(KEY, next); } catch { /* private window: still applies for this visit */ }
    sync();
  };
  if (media.addEventListener) media.addEventListener("change", sync);
  else if (media.addListener) media.addListener(sync);
  sync();
}
