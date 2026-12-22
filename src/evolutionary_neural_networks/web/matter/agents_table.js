// Agents table of the Metrics tab. Rows and cells are updated in place, because
// a click is lost when its row is replaced between the press and the release.

export function createAgentsTable(body, onSelect) {
  const rows = [];

  function addTableRow() {
    const row = { node: document.createElement("tr"), cells: [], agent: null };
    row.node.addEventListener("click", () => onSelect(row.agent));
    body.appendChild(row.node);
    rows.push(row);
  }

  // `cellTexts` gives the texts of one agent's row, always the same number of them.
  function update(agents, current, cellTexts) {
    while (rows.length < agents.length) addTableRow();
    while (rows.length > agents.length) rows.pop().node.remove();
    agents.forEach((agent, i) => {
      const row = rows[i];
      row.agent = agent;
      row.node.className = agent === current ? "selected" : "";
      cellTexts(agent).forEach((text, column) => {
        if (!row.cells[column]) {
          row.cells[column] = document.createElement("td");
          row.node.appendChild(row.cells[column]);
        }
        if (row.cells[column].textContent !== text) row.cells[column].textContent = text;
      });
    });
  }

  return { update };
}
