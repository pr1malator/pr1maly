'use strict';

// What Steam last said about each stored sign-in.
//
// A refresh token sitting in steam_tokens.json proves that a sign-in worked
// once. It says nothing about now: tokens expire, and a password change or
// "Deauthorize all devices" kills them without telling anybody. This file is
// the difference between "there is a token" and "Steam accepts it".
//
// Only definite answers are written. Steam being down, slow or rate limiting
// says nothing about the token, and recording it would turn an outage into a
// request to sign in again.
//
// Kept apart from the tokens so that a routine check never has to rewrite a
// file holding credentials. Each entry names the token it is about by its
// savedAt, so signing in again makes the old verdict stale by itself.

const fs = require('fs');
const path = require('path');

const { AUTH_STATUS_FILE } = require('./paths');

/** @typedef {'ok'|'invalid'} AuthState */

function loadAll() {
  try {
    const parsed = JSON.parse(fs.readFileSync(AUTH_STATUS_FILE, 'utf8'));
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    // Everything in here can be found out again by asking Steam.
    return {};
  }
}

/** The verdict on this exact token, or null if there is none. */
function current(label, tokenEntry) {
  const entry = loadAll()[label];
  return entry && entry.tokenSavedAt === tokenEntry.savedAt ? entry : null;
}

/**
 * @param {string} label       the account's "name" in data/accounts.json
 * @param {object} tokenEntry  the entry from steam_tokens.json that was tried
 * @param {{state: AuthState, detail?: string, expiresAt?: string|null}} verdict
 */
function record(label, tokenEntry, { state, detail = '', expiresAt = null }) {
  const all = loadAll();
  all[label] = {
    state,
    detail,
    expiresAt,
    checkedAt: new Date().toISOString(),
    tokenSavedAt: tokenEntry.savedAt,
  };

  // The app polls this file, so it must never see half of it.
  const tmp = `${AUTH_STATUS_FILE}.tmp`;
  try {
    fs.mkdirSync(path.dirname(AUTH_STATUS_FILE), { recursive: true });
    fs.writeFileSync(tmp, JSON.stringify(all, null, 2) + '\n', 'utf8');
    fs.renameSync(tmp, AUTH_STATUS_FILE);
  } catch (err) {
    // A note about the sign-in is not worth failing a download over.
    console.warn(`Could not record the sign-in status: ${err.message}`);
  }
}

module.exports = { loadAll, current, record };
