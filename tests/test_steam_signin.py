"""Tests for deciding whether a stored Steam sign-in is still good.

"Signed in" used to mean "a token file exists", so a sign-in Steam had ended
looked healthy forever. Every rule that replaced it is a pure function of the
token, Steam's last verdict and the clock.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta

import pytest

os.environ.setdefault("DB_PATH", ":memory:")

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from src.api import deps  # noqa: E402
from src.api.routers import steam as steam_router  # noqa: E402
from src.config import store as store_module  # noqa: E402
from src.services.steam_signin import RECHECK_AFTER, describe, due, problem  # noqa: E402

client = TestClient(api.app)

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
# The format JavaScript's toISOString() writes, which is what is on disk.
SAVED = "2026-08-09T16:38:30.358Z"
TOKEN = {"refreshToken": "x", "savedAt": SAVED}


def _ago(delta: timedelta) -> str:
    return (NOW - delta).isoformat().replace("+00:00", "Z")


def _verdict(state="ok", ago=timedelta(hours=1), **extra):
    return {"state": state, "checkedAt": _ago(ago), "tokenSavedAt": SAVED, **extra}


# ---------------------------------------------------------------------------
# One account
# ---------------------------------------------------------------------------


def test_no_token_is_missing():
    assert describe(None, None, NOW)["state"] == "missing"


def test_an_old_token_nobody_has_checked_is_not_called_signed_in():
    """This is the bug: it used to be reported exactly like a working one."""
    assert describe(TOKEN, None, NOW)["state"] == "unchecked"


def test_completing_a_sign_in_counts_as_a_check():
    token = {"refreshToken": "x", "savedAt": _ago(timedelta(minutes=5))}
    assert describe(token, None, NOW)["state"] == "ok"


def test_an_acceptance_goes_stale():
    assert describe(TOKEN, _verdict(), NOW)["state"] == "ok"
    old = _verdict(ago=RECHECK_AFTER + timedelta(minutes=1))
    assert describe(TOKEN, old, NOW)["state"] == "unchecked"


def test_a_refusal_does_not_go_stale():
    refused = _verdict("invalid", ago=timedelta(days=90), detail="Steam refused it.")
    signin = describe(TOKEN, refused, NOW)
    assert signin["state"] == "invalid"
    assert signin["detail"] == "Steam refused it."


def test_signing_in_again_clears_a_refusal():
    renewed = {"refreshToken": "y", "savedAt": _ago(timedelta(minutes=1))}
    assert describe(renewed, _verdict("invalid"), NOW)["state"] == "ok"


def test_a_token_past_its_expiry_is_invalid_without_asking_steam():
    signin = describe(TOKEN, _verdict(expiresAt=_ago(timedelta(minutes=1))), NOW)
    assert signin["state"] == "invalid"
    assert "2026-12-22" in signin["detail"]


@pytest.mark.parametrize("junk", ["text", [], 3, {"tokenSavedAt": SAVED, "checkedAt": "soon"}])
def test_an_unreadable_verdict_is_no_verdict(junk):
    assert describe(TOKEN, junk, NOW)["state"] == "unchecked"


# ---------------------------------------------------------------------------
# What Auto-Sync makes of all of them together
# ---------------------------------------------------------------------------


def _signins(**states):
    return {name: {"state": state, "detail": ""} for name, state in states.items()}


def test_any_working_account_will_do_when_none_is_chosen():
    assert problem(_signins(a="invalid", b="ok"), None) is None
    assert problem(_signins(a="invalid", b="unchecked"), None) is None


def test_every_sign_in_refused_is_a_problem():
    found = problem(_signins(a="invalid", b="invalid", c="missing"), None)
    assert found["reason"] == "invalid"
    assert found["accounts"] == ["a", "b"]
    assert found["alternatives"] == []


def test_a_refused_chosen_account_offers_the_others():
    """It must not quietly use another account: the user picked this one."""
    found = problem(_signins(a="invalid", b="ok", c="invalid", d="missing"), "a")
    assert found["accounts"] == ["a"]
    assert found["alternatives"] == ["b"]


def test_a_chosen_account_that_was_removed_cannot_be_signed_back_in():
    found = problem(_signins(b="ok"), "gone")
    assert found["reason"] == "missing"
    assert found["accounts"] == []
    assert found["alternatives"] == ["b"]


def test_nobody_signed_in_is_a_problem():
    assert problem(_signins(a="missing"), None)["reason"] == "missing"


def test_only_accounts_auto_sync_relies_on_are_rechecked():
    signins = _signins(a="unchecked", b="ok", c="unchecked", d="invalid")
    assert due(signins, None) == ["a", "c"]
    assert due(signins, "a") == ["a"]
    assert due(signins, "b") == []


# ---------------------------------------------------------------------------
# Over HTTP
# ---------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Main was refused by Steam, Alt works, New never signed in."""
    monkeypatch.setattr(store_module, "DATA_DIR", tmp_path)
    fresh = datetime.now(UTC).isoformat()
    files = {
        "accounts.json": {"accounts": [
            {"name": "Main", "steam_id": "1", "active": True},
            {"name": "Alt", "steam_id": "2"},
            {"name": "New", "steam_id": "3"},
        ]},
        "steam_tokens.json": {
            "Main": {"refreshToken": "secret-main", "savedAt": SAVED},
            "Alt": {"refreshToken": "secret-alt", "savedAt": fresh},
        },
        "steam_auth_status.json": {"Main": {
            "state": "invalid", "detail": "Steam refused the sign-in (Revoked).",
            "checkedAt": fresh, "tokenSavedAt": SAVED,
        }},
    }
    for name, body in files.items():
        (tmp_path / name).write_text(json.dumps(body), encoding="utf-8")
    return tmp_path


@pytest.fixture
def started(monkeypatch):
    calls = []
    monkeypatch.setattr(
        steam_router, "_start_steam_job",
        lambda job_type, args: calls.append((job_type, args)) or {"running": True},
    )
    return calls


def test_status_reports_each_sign_in_and_never_the_token(data_dir):
    response = client.get("/api/steam/status")
    states = {a["name"]: a["signin"]["state"] for a in response.json()["accounts"]}
    assert states == {"Main": "invalid", "Alt": "ok", "New": "missing"}
    assert "secret-" not in response.text


def test_choosing_an_account_is_saved_and_can_be_undone(data_dir):
    body = client.put("/api/steam/auto-sync", json={"account": "Main"}).json()
    assert body["config"]["account"] == "Main"
    assert body["signin"]["problem"]["alternatives"] == ["Alt"]

    # Another setting must not disturb the choice; an empty string clears it.
    client.put("/api/steam/auto-sync", json={"interval_minutes": 7})
    assert deps._load_auto_sync_config()["account"] == "Main"
    body = client.put("/api/steam/auto-sync", json={"account": ""}).json()
    assert body["config"]["account"] is None
    assert body["signin"]["problem"] is None


def test_an_account_that_cannot_sign_in_is_not_accepted(data_dir):
    assert client.put("/api/steam/auto-sync", json={"account": "Nobody"}).status_code == 404
    assert client.put("/api/steam/auto-sync", json={"account": "New"}).status_code == 400


def test_checking_covers_every_stored_sign_in(data_dir, started):
    assert client.post("/api/steam/signin/check").status_code == 200
    assert started == [("signin", ["check-auth.js", "Main", "Alt"])]


def test_checking_one_account(data_dir, started):
    client.post("/api/steam/signin/check", json={"account": "Alt"})
    assert started == [("signin", ["check-auth.js", "Alt"])]
    assert client.post("/api/steam/signin/check", json={"account": "New"}).status_code == 400
    assert client.post("/api/steam/signin/check", json={"account": "Nobody"}).status_code == 404
