/**
 * What a page shows for matches won, lost and drawn.
 *
 * Usage:  node tools/domtest/results.mjs <page>
 */

import { loadPage } from "./harness.mjs";

// The Trend page draws as it goes and stops at its first chart without this:
// a context that accepts every call and does nothing.
const context = new Proxy(() => context, { get: () => context, set: () => true });

const { window, document, errors, restore } = await loadPage(process.argv[2], {
  onDomReady: process.argv[2] === "breakdown.html" && ((_, page) => { page.HTMLCanvasElement.prototype.getContext = () => context; }),
});

const text = (el) => el?.textContent.replace(/\s+/g, " ").trim();
const leaf = (label) => [...document.querySelectorAll("div")]
  .find((el) => !el.children.length && text(el) === label);

const rows = [...document.querySelectorAll('[data-action="openMatch"]')].map((row) => {
  const status = [...row.querySelectorAll("div")]
    .find((el) => !el.children.length && text(el) === "STATUS").nextElementSibling;
  return [text(status), status.classList.contains("text-error"), row.classList.contains("border-error")];
});
const result = {
  rows,
  winRateCard: text(leaf("WIN RATE")?.parentElement.querySelector(".text-3xl")),
  trend: [text(document.getElementById("overall-winrate")),
          text(document.getElementById("overall-winrate-detail"))],
  header: text(document.querySelector("h1.text-5xl")),
  headerRed: !!document.querySelector("h1.text-5xl .text-error, section.border-l-8.border-error"),
  errors,
};

restore();
window.close();
process.stdout.write(JSON.stringify(result, null, 2) + "\n", () => process.exit(0));
