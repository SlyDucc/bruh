// View registry so modules can open each other's views without importing each other.
// Views: "experiment", "editor", "run", "compare", and "lists" (refresh the sidebar lists).
const views = {};
export const register = (name, open) => { views[name] = open; };
export const go = (name, ...args) => views[name](...args);
