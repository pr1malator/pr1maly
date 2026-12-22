'use strict';

// Does Steam still accept a stored sign-in?
//
// The obvious cheap test, trading the refresh token for an access token, does
// not work here: since April 2025 Steam answers AccessDenied to that for every
// desktop-client token, dead or alive. So the check is a real client logon, the
// same one fetch.js makes.
//
// It stops short of launching CS2. Being "in game" is what claims the account's
// one game session and can drop a player out of a match; logging on is not.

const SteamUser = require('steam-user');

const authstatus = require('./authstatus');

const LOGON_TIMEOUT_MS = 30_000;
const LOGOFF_GRACE_MS = 2_000;

/** Steam results that mean "this refresh token is dead, log in again". */
function isDeadTokenError(err) {
  const E = SteamUser.EResult;
  const dead = [
    E.InvalidPassword,
    E.AccessDenied,
    E.Expired,
    E.Revoked,
    E.InvalidSignature,
  ].filter((v) => v !== undefined);
  return dead.includes(err.eresult);
}

/**
 * What the token says about itself, without asking Steam.
 *
 * steam-user throws from inside logOn() for a token it cannot parse, which
 * would take the process down before anything was recorded, so the same
 * conditions are caught here first.
 *
 * @returns {{usable: boolean, detail: string, expiresAt: string|null}}
 */
function inspectToken(refreshToken) {
  let claims;
  try {
    claims = JSON.parse(Buffer.from(refreshToken.split('.')[1], 'base64url').toString('utf8'));
  } catch {
    claims = null;
  }

  if (!claims || claims.iss !== 'steam' || !claims.sub || !(claims.aud || []).includes('client')) {
    return { usable: false, detail: 'The stored sign-in is damaged.', expiresAt: null };
  }

  const expiresAt = claims.exp ? new Date(claims.exp * 1000).toISOString() : null;
  if (expiresAt && claims.exp * 1000 <= Date.now()) {
    return {
      usable: false,
      detail: `The sign-in expired on ${expiresAt.slice(0, 10)}.`,
      expiresAt,
    };
  }
  return { usable: true, detail: '', expiresAt };
}

/** Remember that Steam let this account in. */
function recordAccepted(account, entry) {
  authstatus.record(account.name, entry, {
    state: 'ok',
    expiresAt: inspectToken(entry.refreshToken).expiresAt,
  });
}

/** Remember that this token is finished. */
function recordRefused(account, entry, detail) {
  authstatus.record(account.name, entry, {
    state: 'invalid',
    detail,
    expiresAt: inspectToken(entry.refreshToken).expiresAt,
  });
}

function refusalDetail(err) {
  return `Steam refused the sign-in (${err.message}).`;
}

/**
 * Log on, record the verdict if there is one, log off.
 *
 * @returns {Promise<{state: 'ok'|'invalid'|'unknown', detail: string}>}
 */
async function verify(account, entry) {
  const local = inspectToken(entry.refreshToken);
  if (!local.usable) {
    recordRefused(account, entry, local.detail);
    return { state: 'invalid', detail: local.detail };
  }

  const client = new SteamUser({ autoRelogin: false });

  const outcome = await new Promise((resolve) => {
    const timer = setTimeout(
      () => resolve({ state: 'unknown', detail: 'Steam did not answer in time.' }),
      LOGON_TIMEOUT_MS
    );
    const settle = (result) => {
      clearTimeout(timer);
      resolve(result);
    };

    client.once('loggedOn', () => settle({ state: 'ok', detail: '' }));
    // Stays attached: an unhandled 'error' during the logoff would crash us.
    client.on('error', (err) =>
      settle(
        isDeadTokenError(err)
          ? { state: 'invalid', detail: refusalDetail(err) }
          : { state: 'unknown', detail: `Could not check: ${err.message}.` }
      )
    );

    client.logOn({ refreshToken: entry.refreshToken });
  });

  if (outcome.state === 'ok') recordAccepted(account, entry);
  if (outcome.state === 'invalid') recordRefused(account, entry, outcome.detail);

  await new Promise((resolve) => {
    const timer = setTimeout(resolve, LOGOFF_GRACE_MS);
    client.once('disconnected', () => {
      clearTimeout(timer);
      resolve();
    });
    try {
      client.logOff();
    } catch {
      /* never connected */
    }
  });

  return outcome;
}

module.exports = {
  inspectToken,
  isDeadTokenError,
  recordAccepted,
  recordRefused,
  refusalDetail,
  verify,
};
