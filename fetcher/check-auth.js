'use strict';

// Asks Steam whether the stored sign-ins still work.
//
//   node check-auth.js                 every account with a stored token
//   node check-auth.js pr1me           just this one
//
// Exit code: 0  Steam accepted all of them
//            1  at least one was refused and needs signing in again
//            2  none refused, but Steam could not be asked about some
//
// Verdicts go to data/steam_auth_status.json, where the app reads them.
// Downloads nothing and never launches CS2 — see lib/signin.js.

const { loadAccounts } = require('./lib/paths');
const tokens = require('./lib/tokens');
const { verify } = require('./lib/signin');

const LABELS = { ok: 'signed in', invalid: 'NEEDS SIGNING IN AGAIN', unknown: 'could not check' };

async function main() {
  const wanted = process.argv.slice(2).map((name) => name.toLowerCase());
  const stored = tokens.loadAll();
  const accounts = loadAccounts().filter(
    (a) => stored[a.name] && (!wanted.length || wanted.includes(a.name.toLowerCase()))
  );

  if (!accounts.length) throw new Error('No signed-in account to check.');

  console.log('Asking Steam whether the stored sign-ins still work...');
  const states = [];
  for (const account of accounts) {
    const { state, detail } = await verify(account, stored[account.name]);
    states.push(state);
    console.log(`  ${account.name}: ${LABELS[state]}${detail ? ` — ${detail}` : ''}`);
  }

  if (states.includes('invalid')) return 1;
  return states.includes('unknown') ? 2 : 0;
}

main()
  .then((code) => process.exit(code))
  .catch((err) => {
    console.error(err.message);
    process.exit(2);
  });
