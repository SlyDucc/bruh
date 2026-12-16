// Show one page of the viewer at a time: World, Metrics, or Training.
// A section with `data-page` shows only while `body` has the same value (workspace.css).
export function initPages(onShow) {
  const tabs = [...document.querySelectorAll("#pages button")];
  const show = name => {
    const tab = tabs.find(item => item.dataset.goto === name && !item.hidden) ?? tabs[0];
    document.body.dataset.page = tab.dataset.goto;
    for (const item of tabs) item.setAttribute("aria-selected", String(item === tab));
    // The address keeps the page, so a reload returns to it.
    history.replaceState(null, "", "#" + tab.dataset.goto);
    onShow();
  };
  for (const tab of tabs) tab.onclick = () => show(tab.dataset.goto);
  show(location.hash.slice(1));
}
