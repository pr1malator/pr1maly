"""Whether Steam still accepts the stored sign-ins, and what to do when it does not.

"Signed in" used to mean that a token was on disk, which is only evidence that
signing in worked once. Tokens expire, and a password change or "Deauthorize all
devices" ends them silently, so Auto-Sync would go on retrying a sign-in that
could never work again.

The fetcher asks Steam and writes down the answer; this module reads the answer
and decides what it means. No I/O here, so every rule below is a plain function
of what is on disk and what time it is.

States an account can be in:

  missing     never signed in
  unchecked   there is a token, but nobody has asked Steam about it lately
  ok          Steam accepted this token within the last day
  invalid     Steam refused it, or it has expired — only signing in again helps
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

# How long Steam's word is good for before Auto-Sync asks again.
RECHECK_AFTER = timedelta(hours=24)


def _parse(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def describe(token: Any, verdict: Any, now: datetime) -> dict[str, Any]:
    """One account's sign-in, from its stored token and Steam's last verdict."""
    signin: dict[str, Any] = {
        "state": "missing", "detail": "", "checked_at": None, "expires_at": None,
    }
    if not token:
        return signin
    saved_at = token.get("savedAt") if isinstance(token, dict) else None

    # A verdict is about one particular token. Signing in again replaces the
    # token, which is what makes an old refusal stop counting.
    if not isinstance(verdict, dict) or verdict.get("tokenSavedAt") != saved_at:
        verdict = {}

    # Completing a sign-in is Steam accepting it, so that counts as a check.
    signin["checked_at"] = verdict.get("checkedAt") or saved_at
    signin["expires_at"] = verdict.get("expiresAt")

    if verdict.get("state") == "invalid":
        signin.update(state="invalid", detail=verdict.get("detail") or "")
        return signin

    expires = _parse(signin["expires_at"])
    if expires and expires <= now:
        signin.update(
            state="invalid", detail=f"The sign-in expired on {expires.date().isoformat()}."
        )
        return signin

    checked = _parse(signin["checked_at"])
    fresh = checked is not None and now - checked < RECHECK_AFTER
    signin["state"] = "ok" if fresh else "unchecked"
    return signin


def _usable(signins: dict[str, dict[str, Any]]) -> list[str]:
    return [name for name, s in signins.items() if s["state"] in ("ok", "unchecked")]


def problem(signins: dict[str, dict[str, Any]], chosen: str | None) -> dict[str, Any] | None:
    """Why Auto-Sync cannot sign in, or None while it still can.

    With no account chosen any working one will do, so a single dead sign-in is
    not a problem as long as another account can take over.
    """
    if chosen:
        state = signins.get(chosen, {"state": "missing", "detail": ""})
        if state["state"] in ("ok", "unchecked"):
            return None
        detail = (
            f"{chosen} is not signed in to Steam."
            if state["state"] == "missing"
            else f"{chosen} has to sign in to Steam again. {state['detail']}".strip()
        )
        return {
            "reason": state["state"],
            # An account that has since been removed cannot be signed back in.
            "accounts": [chosen] if chosen in signins else [],
            "alternatives": _usable(signins),
            "detail": detail,
        }

    if _usable(signins):
        return None

    refused = [name for name, s in signins.items() if s["state"] == "invalid"]
    if not refused:
        return {
            "reason": "missing", "accounts": [], "alternatives": [],
            "detail": "No account is signed in to Steam.",
        }
    if len(refused) == 1:
        return problem(signins, refused[0])
    return {
        "reason": "invalid", "accounts": refused, "alternatives": [],
        "detail": f"Steam no longer accepts any stored sign-in ({', '.join(refused)}).",
    }


def due(signins: dict[str, dict[str, Any]], chosen: str | None) -> list[str]:
    """Accounts Auto-Sync relies on that nobody has asked Steam about lately."""
    return [
        name for name, s in signins.items()
        if s["state"] == "unchecked" and chosen in (None, "", name)
    ]
