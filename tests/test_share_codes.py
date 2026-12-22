"""A share code Steam has forgotten, and the way back from it.

Steam stops accepting a share code after a few months, so an account that has
not played for that long can no longer be checked. That used to be reported as
"up to date", with advice (enter a new code) that did nothing when followed.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

import api
from src.api import deps
from src.config import store as store_module
from src.config.settings import FETCHER_DIR

OLD, NEW, NEXT = (f"CSGO-{c * 5}-{c * 5}-{c * 5}-{c * 5}-{c * 5}" for c in "ABC")
AUTH = "ABCD-EFGHJ-KLMN"
client = TestClient(api.app)


@pytest.fixture
def data(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setattr(store_module, "DATA_DIR", folder)
    (folder / "accounts.json").write_text(json.dumps({"accounts": [
        {"name": "Main", "steam_id": "76561198000000001", "active": True},
        {"name": "Alt", "steam_id": "76561198000000002"},
    ]}))
    _write(folder, {"Main": _entry(OLD), "Alt": _entry(NEW)})
    return folder


def _entry(code):
    return {"authCode": AUTH, "seedShareCode": code, "cursor": code, "matches": {}}


def _write(folder, accounts):
    (folder / "steam_sharecodes.json").write_text(
        json.dumps({"apiKey": "0" * 32, "accounts": accounts}))


def _account(folder, name="Main"):
    return json.loads((folder / "steam_sharecodes.json").read_text())["accounts"][name]


@pytest.fixture
def walk(data):
    """The real sharecodes.js, against a Steam that has forgotten OLD."""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    fetcher = data.parent / "fetcher"
    (fetcher / "lib").mkdir(parents=True)
    shutil.copy(FETCHER_DIR / "sharecodes.js", fetcher)
    for source in (FETCHER_DIR / "lib").glob("*.js"):
        shutil.copy(source, fetcher / "lib")
    (fetcher / "steam.js").write_text(
        "global.fetch = async (url) => {"
        " const code = new URL(url).searchParams.get('knowncode');"
        f" if (code === '{OLD}') return {{ status: 412, ok: false }};"
        f" if (code === '{NEW}') return {{ status: 200, ok: true, json: async () => ({{ result: {{ nextcode: '{NEXT}' }} }}) }};"
        " return { status: 202, ok: true }; };"
    )

    def run(*args):
        return subprocess.run(
            ["node", "-r", "./steam.js", "sharecodes.js", *args],
            cwd=fetcher, capture_output=True, text=True, check=False,
        )
    return run


def _row(name="Main"):
    return next(r for r in deps._steam_account_rows()[0] if r["name"] == name)


def test_one_forgotten_code_is_reported_without_stopping_the_others(data, walk):
    done = walk("--walk")
    assert done.returncode == 0, done.stdout + done.stderr
    assert _account(data, "Alt")["cursor"] == NEXT
    assert _row("Main")["walk_error"]["staleCode"] is True
    assert _row("Alt")["walk_error"] is None
    problem = deps._auto_sync_history_problem()
    assert "Main" in problem and "Alt" not in problem and "share code" in problem


def test_nothing_checked_is_a_failure(data, walk):
    """Exit 0 is what made Auto-Sync say it was up to date."""
    _write(data, {"Main": _entry(OLD)})
    assert walk("--walk").returncode == 1


def test_a_new_code_entered_in_the_app_is_the_one_used(data, walk):
    walk("--walk")
    res = client.put("/api/steam/accounts/Main", json={"share_code": NEW})
    assert res.status_code == 200, res.text
    assert _account(data)["authCode"] == AUTH
    assert _row()["walk_error"] is None

    assert walk("--walk").returncode == 0
    assert _account(data)["cursor"] == NEXT


def test_a_new_code_entered_in_the_terminal_is_too(data, walk):
    walk("--walk")
    walk("--set", "Main", "--auth-code", AUTH, "--share-code", NEW)
    assert _account(data)["cursor"] == NEW and "walkError" not in _account(data)


def test_the_auth_code_is_still_needed_the_first_time(data):
    _write(data, {})
    assert client.put("/api/steam/accounts/Main", json={"share_code": NEW}).status_code == 400


def test_an_account_that_is_not_tracked_is_not_a_problem(data, walk):
    walk("--walk")
    client.put("/api/steam/accounts/Main/toggles", json={"walk_enabled": False})
    assert deps._auto_sync_history_problem() is None
