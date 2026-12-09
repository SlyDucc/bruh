// The Notes card shared by every run view: its markup and its save binding.
import { $, toast } from "./dom.js";
import { api } from "./api.js";

export const notesCard = () => `<div class="card" style="margin-top:14px"><h3>Notes</h3>
      <textarea id="notes" rows="3" placeholder="What you saw, what to try next"></textarea>
      <div class="row" style="margin-top:6px"><button id="saveNotes">Save notes</button><span class="muted" id="notesState"></span></div></div>`;
export function bindNotes(d) {
  $("#notes").value = d.notes || "";
  $("#saveNotes").onclick = async () => {
    try { await api(`/api/runs/${encodeURIComponent(d.name)}/notes`, { notes: $("#notes").value }); $("#notesState").textContent = "saved"; }
    catch (e) { toast(e.message, true); }
  };
  $("#notes").oninput = () => ($("#notesState").textContent = "not saved");
}
