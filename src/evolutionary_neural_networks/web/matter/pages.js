// Show one page of the side panel at a time: Inspect, Metrics, or Training.
// A card with `data-page` shows only while the panel has the same value (workspace.css).
export function initPages() {
  const panel = document.querySelector("aside"), tabs = [...document.querySelectorAll("#side-tabs button")];
  const show = name => {
    const tab = tabs.find(item => item.dataset.goto === name && !item.hidden) ?? tabs[0];
    panel.dataset.page = tab.dataset.goto;
    for (const item of tabs) item.setAttribute("aria-pressed", String(item === tab));
    // The address keeps the page, so a reload returns to it.
    history.replaceState(null, "", "#" + tab.dataset.goto);
  };
  for (const tab of tabs) tab.onclick = () => show(tab.dataset.goto);
  show(location.hash.slice(1));
  return show;
}
