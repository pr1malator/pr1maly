/**
 * Which model does each page's AI settings preselect, and does saving keep it?
 *
 * Usage:  node tools/domtest/models.mjs <page>
 */

import { loadPage } from "./harness.mjs";

const { window, document, errors, restore } = await loadPage(process.argv[2]);

window.ACTIONS.openSettingsModal("ai");
await new Promise((done) => setTimeout(done, 300));

const read = () => {
  const select = document.getElementById("ai-settings-model");
  return { selected: select.value, options: [...select.options].map((o) => o.textContent) };
};
const result = { active: read(), sent: [] };

const realFetch = globalThis.fetch;
globalThis.fetch = (url, init) => {
  if (init?.method === "PUT") result.sent.push(JSON.parse(init.body));
  return realFetch(url, init);
};
window.ACTIONS.saveAISettings();
await new Promise((done) => setTimeout(done, 200));
globalThis.fetch = realFetch;

const tab = [...document.querySelectorAll("#ai-provider-tabs button")]
  .find((b) => b.textContent.startsWith("Anthropic"));
tab.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
result.other = read();
result.errors = errors;

restore();
window.close();
process.stdout.write(JSON.stringify(result, null, 2) + "\n", () => process.exit(0));
