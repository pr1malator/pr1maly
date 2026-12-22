/**
 * When Steam refuses a sign-in, does the page actually offer a way out?
 *
 * The wiring snapshot cannot see this: the buttons exist only once the backend
 * reports a problem. So this feeds the page one, reads the prompt, and presses
 * "Use Alt instead" to see what is sent.
 *
 * Usage:  node tools/domtest/signin.mjs <page>
 */

import { loadPage } from "./harness.mjs";

const { window, document, errors, restore } = await loadPage(process.argv[2]);

window.ACTIONS.openAutoSyncModal();
await new Promise((done) => setTimeout(done, 300));

const prompt = document.getElementById("auto-sync-signin");
const buttons = [...prompt.querySelectorAll("button")];
const result = {
  errors,
  shown: !prompt.classList.contains("hidden"),
  text: document.getElementById("auto-sync-signin-text").textContent,
  buttons: buttons.map((b) => [b.textContent, b.dataset.action]),
  selected: document.getElementById("auto-sync-account").value,
  account_rows: document.getElementById("steam-accounts").textContent,
  sent: [],
};

const realFetch = globalThis.fetch;
globalThis.fetch = (url, init) => {
  if (init?.method === "PUT") result.sent.push([String(url), JSON.parse(init.body)]);
  return realFetch(url, init);
};
buttons.find((b) => b.textContent.startsWith("Use "))
  ?.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
await new Promise((done) => setTimeout(done, 100));
globalThis.fetch = realFetch;

window.ACTIONS.closeAutoSyncModal();
restore();
window.close();
process.stdout.write(JSON.stringify(result, null, 2) + "\n", () => process.exit(0));
