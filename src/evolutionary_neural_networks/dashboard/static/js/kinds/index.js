// Registry of run kinds. Every kind module exports the same shape:
//   renderShell(d)                  draw the run view's markup and bind its buttons (first load only)
//   update(d, rows, bench, log)     refresh the view from run detail, metric rows, bench rows and log text
//   sidebarProgress(r)              progress text of a run in the sidebar list
//   sidebarScore(r)                 score text of a run in the sidebar list ("" for none)
//   viewerHint                      idle text of the world viewer line
//   compareNote                     compare page note when only this kind is shown
//   compareTitles                   [skill chart title, food chart title] of the compare page
//   compareCharts                   extra compare charts: [[title, id, chart options], ...]
//   compareSeries(n, d, bench, rows, acc, i)
//                                   push this run's series into acc[chart id]; i is the next colour
//                                   index, return the updated one
// A new kind is one new file plus one line in KINDS.
import * as train from "./train.js";
import * as es from "./es.js";

export const KINDS = { train, es };
export const kindOf = (nameOrKind) => KINDS[nameOrKind] || train;
