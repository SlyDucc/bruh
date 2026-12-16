// Build the tabs of the dock next to the 3D view and show one of its pages at a time.
// The pages are in matter_viewer.html. A mode names the pages that it uses, and the other pages stay hidden.
export function createDock(names) {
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
  open(decodeURIComponent(location.hash.slice(1)));
  return { open, page: name => pages.get(name) };
}
