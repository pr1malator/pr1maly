"""Backups: that one is made, that it can be put back, and that it is made in
time.

A backup nobody has restored is a guess, so most of this goes all the way
round: lose something, restore, look at what came back.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import zipfile

import pytest
from fastapi.testclient import TestClient

import api
from src import database
from src.api import deps
from src.api.routers import backups as backups_router
from src.config import store as store_module
from src.services import backup


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data directory with one imported match in it."""
    monkeypatch.setattr(store_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(backup, "_update_problem", None)
    monkeypatch.setattr(backups_router, "_DEFAULT_DB_PATH", tmp_path / "matches.db")
    monkeypatch.setattr(api, "_DEFAULT_DB_PATH", tmp_path / "matches.db")
    _add_match(tmp_path, "first")
    _write(tmp_path, "accounts.json", {"accounts": [{"name": "Main"}]})
    _write(tmp_path, "steam_tokens.json", {"Main": {"refreshToken": "secret"}})
    (tmp_path / "steamID").write_text("76561198012345678", encoding="utf-8")
    (tmp_path / "match.dem").write_bytes(b"a demo")
    return tmp_path


client = TestClient(api.app)


def _write(folder, name, content):
    (folder / name).write_text(json.dumps(content), encoding="utf-8")


def _add_match(folder, name):
    conn = database.get_connection(folder / "matches.db")
    database.save_match(conn, {"map_name": "de_mirage"}, filename=f"{name}.dem", steam_id="1")
    conn.commit()
    conn.close()


def _matches(folder) -> list[str]:
    conn = sqlite3.connect(folder / "matches.db")
    try:
        return [row[0] for row in conn.execute("SELECT filename FROM matches ORDER BY rowid")]
    finally:
        conn.close()


def _make(data, reason=backup.MANUAL):
    return backup.create(reason, data / "matches.db")


# ---------------------------------------------------------------------------
# All the way round
# ---------------------------------------------------------------------------


def test_a_lost_database_comes_back(data):
    """What happened on 2026-12-22, with a backup to go back to."""
    made = _make(data)
    assert made["matches"] == 1 and made["usable"]
    (data / "matches.db").unlink()
    (data / "steam_tokens.json").unlink()

    result = backup.restore(made["name"], data / "matches.db")

    assert result == {"restored": made["name"], "matches": 1, "saved": None}
    assert _matches(data) == ["first.dem"]
    assert json.loads((data / "steam_tokens.json").read_text())["Main"]["refreshToken"] == "secret"
    assert (data / "steamID").read_text() == "76561198012345678"


def test_a_factory_reset_can_be_undone(data, monkeypatch):
    monkeypatch.setattr(database, "_DEFAULT_DB_PATH", data / "matches.db")
    made = client.post("/api/backups").json()
    assert client.post("/api/factory-reset").json()["status"] == "ok"
    assert not (data / "matches.db").exists()

    assert client.post(f"/api/backups/{made['name']}/restore").status_code == 200
    assert _matches(data) == ["first.dem"]
    assert json.loads((data / "accounts.json").read_text())["accounts"] == [{"name": "Main"}]


def test_a_restore_can_itself_be_undone(data):
    old = _make(data)
    _add_match(data, "second")

    result = backup.restore(old["name"], data / "matches.db")
    assert _matches(data) == ["first.dem"]

    backup.restore(result["saved"], data / "matches.db")
    assert _matches(data) == ["first.dem", "second.dem"]


def test_a_damaged_database_can_be_replaced(data):
    """The case a restore exists for, and the one where backing up what is
    there now cannot work."""
    made = _make(data)
    (data / "matches.db").write_bytes(b"this is not a database" * 500)

    result = backup.restore(made["name"], data / "matches.db")

    assert _matches(data) == ["first.dem"]
    assert (data / "backups" / result["saved"]).read_bytes().startswith(b"this is not")


def test_files_newer_than_the_backup_are_left_alone(data):
    made = _make(data)
    _write(data, "ai_assessment.json", {"de_mirage": {}})
    backup.restore(made["name"], data / "matches.db")
    assert (data / "ai_assessment.json").exists()


# ---------------------------------------------------------------------------
# What is in it
# ---------------------------------------------------------------------------


def test_demos_and_other_backups_are_not_included(data):
    _make(data)
    with zipfile.ZipFile(data / "backups" / _make(data)["name"]) as zf:
        assert set(zf.namelist()) == {
            "backup.json", "database.db",
            "files/accounts.json", "files/steam_tokens.json", "files/steamID",
        }


def test_it_is_consistent_while_an_import_is_writing(data):
    """Copying the file instead gives something that opens and is wrong."""
    stop = threading.Event()

    def importing():
        n = 0
        while not stop.is_set():
            _add_match(data, f"busy-{n}")
            n += 1

    worker = threading.Thread(target=importing)
    worker.start()
    try:
        counts = [_make(data)["matches"] for _ in range(5)]
    finally:
        stop.set()
        worker.join()
    assert counts == sorted(counts) and counts[0] >= 1


def test_nothing_to_back_up_is_said_rather_than_saved(data):
    (data / "matches.db").unlink()
    res = client.post("/api/backups")
    assert res.status_code == 409 and "nothing to back up" in res.json()["detail"]
    assert client.get("/api/backups").json()["backups"] == []


def test_a_failed_backup_leaves_nothing_behind(data, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(zipfile.ZipFile, "write", full)
    res = client.post("/api/backups")
    assert res.status_code == 409 and "No space left" in res.json()["detail"]
    assert list((data / "backups").iterdir()) == []


# ---------------------------------------------------------------------------
# Before an update
# ---------------------------------------------------------------------------


def _start_app():
    with TestClient(api.app):
        pass


def test_a_new_version_backs_up_before_it_touches_the_database(data, monkeypatch):
    """The order is the feature: afterwards, the schema has already changed."""
    conn = sqlite3.connect(data / "matches.db")
    conn.execute("ALTER TABLE matches DROP COLUMN analyzer_version")
    conn.commit()
    conn.close()
    monkeypatch.setattr(api, "_resume_auto_sync", lambda: database.get_connection(data / "matches.db").close())

    _start_app()

    (made,) = backup.list_backups()
    assert made["reason"] == "update"
    with zipfile.ZipFile(data / "backups" / made["name"]) as zf:
        zf.extract("database.db", data / "unpacked")

    def columns(path):
        conn = sqlite3.connect(path)
        try:
            return {row[1] for row in conn.execute("PRAGMA table_info(matches)")}
        finally:
            conn.close()

    assert "analyzer_version" not in columns(data / "unpacked" / "database.db")
    assert "analyzer_version" in columns(data / "matches.db")


def test_an_ordinary_restart_does_not_make_one(data):
    _start_app()
    _add_match(data, "second")
    _start_app()
    assert len(backup.list_backups()) == 1


def test_a_rebuild_with_the_same_version_number_does(data, monkeypatch):
    _start_app()
    _add_match(data, "second")
    monkeypatch.setattr(backup, "running_build", lambda: "different code")
    _start_app()
    assert [b["matches"] for b in backup.list_backups()] == [2, 1]


def test_different_code_with_nothing_new_to_save_does_not(data, monkeypatch):
    """uvicorn --reload starts new code on every save."""
    _start_app()
    monkeypatch.setattr(backup, "running_build", lambda: "different code")
    _start_app()
    assert len(backup.list_backups()) == 1


def test_a_fresh_install_has_nothing_to_back_up(data):
    (data / "matches.db").unlink()
    _start_app()
    assert backup.list_backups() == [] and backup.update_problem() is None


def test_a_failure_is_reported_and_tried_again(data, monkeypatch):
    real = backup._create
    monkeypatch.setattr(backup, "_create", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    _start_app()
    assert "disk full" in client.get("/api/backups").json()["update_problem"]

    monkeypatch.setattr(backup, "_create", real)
    _start_app()
    assert client.get("/api/backups").json()["update_problem"] is None
    assert len(backup.list_backups()) == 1


def test_line_endings_are_not_an_update(tmp_path, monkeypatch):
    """The image is built from a Windows checkout, and the two must agree."""
    monkeypatch.setattr(backup, "PROJECT_ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "api.py").write_bytes(b"a\r\nb\r\n")
    windows = backup.running_build()
    (tmp_path / "api.py").write_bytes(b"a\nb\n")
    assert backup.running_build() == windows
    (tmp_path / "api.py").write_bytes(b"a\nc\n")
    assert backup.running_build() != windows


def test_a_new_demo_parser_is_an_update(tmp_path, monkeypatch):
    monkeypatch.setattr(backup, "PROJECT_ROOT", tmp_path)
    (tmp_path / "requirements.txt").write_text("demoparser2==0.41.2")
    before = backup.running_build()
    (tmp_path / "requirements.txt").write_text("demoparser2==0.42.2")
    assert backup.running_build() != before


# ---------------------------------------------------------------------------
# How long they are kept
# ---------------------------------------------------------------------------


def test_old_automatic_backups_go_and_manual_ones_stay(data):
    manual = [_make(data)["name"] for _ in range(7)]
    for _ in range(8):
        _make(data, backup.UPDATE)
    kept = backup.list_backups()
    assert {b["name"] for b in kept if b["reason"] == "manual"} == set(manual)
    # The limit; the fullest copy here is a tie, and the newest wins it.
    assert sum(b["reason"] == "update" for b in kept) == backup.KEEP[backup.UPDATE]


def test_copies_of_an_empty_database_never_push_out_the_full_one(data):
    """A history lost without anyone noticing, and then several updates."""
    full = _make(data, backup.UPDATE)
    (data / "matches.db").unlink()
    database.get_connection(data / "matches.db").close()
    for _ in range(10):
        _make(data, backup.UPDATE)
    assert full["name"] in {b["name"] for b in backup.list_backups()}


# ---------------------------------------------------------------------------
# Over HTTP
# ---------------------------------------------------------------------------


def test_the_folder_is_named_as_the_user_sees_it(data, monkeypatch):
    monkeypatch.setattr(backups_router, "PROJECT_ROOT", data.parent)
    assert client.get("/api/backups").json()["folder"] == f"{data.name}/backups"


def test_only_a_backup_can_be_named(data):
    (data / "backups").mkdir()
    for name in ("accounts.json", "..%2Faccounts.json", "..%5Caccounts.json",
                 "pr1maly-20260101-000000-manual.zip"):
        assert client.delete(f"/api/backups/{name}").status_code in (404, 405)
        assert client.post(f"/api/backups/{name}/restore").status_code in (404, 405)
    assert (data / "accounts.json").exists()


def test_a_file_that_is_not_a_backup_changes_nothing(data):
    (data / "backups").mkdir()
    (data / "backups" / "pr1maly-20260101-000000-manual.zip").write_bytes(b"not a zip")
    listed, = client.get("/api/backups").json()["backups"]
    assert not listed["usable"]
    assert client.post(f"/api/backups/{listed['name']}/restore").status_code == 409
    assert _matches(data) == ["first.dem"]


def test_a_backup_cannot_write_outside_the_data_folder(data):
    made = _make(data)
    with zipfile.ZipFile(data / "backups" / made["name"], "a") as zf:
        zf.writestr("files/../../escaped.json", "{}")
        zf.writestr("files/sub/escaped.json", "{}")
        zf.writestr("files/program.exe", "x")
    backup.restore(made["name"], data / "matches.db")
    assert not list(data.parent.glob("**/escaped.json")) and not (data / "program.exe").exists()


def test_a_restore_waits_its_turn(data):
    """Not in the middle of a download the user started."""
    made = _make(data)
    deps._steam_jobs.claim("download")
    try:
        res = client.post(f"/api/backups/{made['name']}/restore")
        assert res.status_code == 409 and "download" in res.json()["detail"]
    finally:
        deps._steam_jobs.release(0)
    assert client.post(f"/api/backups/{made['name']}/restore").status_code == 200
    assert deps._job_snapshot()["running"] is False
