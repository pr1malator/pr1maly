"""One match, one entry, however many files it arrives in.

CS2 saves a demo as match730_..., the fetcher saves the same bytes as
pr1maly_..., and both sit in the replay folder. Each used to become a match of
its own, counted twice in every average.
"""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

import api
from src import database
from src.api import deps
from src.api.routers import imports, matches
from src.config import store as store_module

ME, FRIEND = "76561198000000001", "76561198000000002"


def _stats(kills=20, rounds=24, who=ME):
    players = [
        {"steam_id": str(76561198000000001 + i), "name": f"p{i}", "team": 2 + i % 2,
         "kills": kills - i, "deaths": 10 + i, "assists": i, "kd_ratio": 1.0,
         "adr": 80.0, "kast": 70.0, "hltv_rating": 1.0}
        for i in range(10)
    ]
    mine = next(p for p in players if p["steam_id"] == who)
    return {
        "player_name": mine["name"], "map_name": "de_mirage", "total_rounds": rounds,
        "kills": mine["kills"], "deaths": mine["deaths"], "assists": mine["assists"],
        "all_players": players,
        "round_stats": [{"round": 1, "kills": 1, "deaths": 0, "assists": 0,
                         "damage": 100, "survived": 1, "traded": 0}],
        "replay_data": {1: {"frames": []}},
    }


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A folder of demos, whose content is decided by `demos[filename]`."""
    monkeypatch.setattr(store_module, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(deps, "DATA_DIR", tmp_path / "data")
    folder = tmp_path / "demos"
    folder.mkdir()
    deps._save_sync_config({"folder": str(folder)})
    deps._save_accounts([{"name": "Me", "steam_id": ME, "active": True}])

    path = tmp_path / "matches.db"
    monkeypatch.setattr(deps, "get_connection", lambda: database.get_connection(path))

    demos = {}

    def analyse(demo_path, steam_id):
        from pathlib import Path
        content = Path(demo_path).read_text()
        return copy.deepcopy(demos[content](steam_id))

    monkeypatch.setattr(imports, "analyse_demo", analyse)
    monkeypatch.setattr(matches, "analyse_demo", analyse)

    class App:
        client = TestClient(api.app)

        def add(self, name, content="match A"):
            (folder / name).write_text(content)

        def process(self, *names, steam_id=ME):
            res = self.client.post("/api/sync/process", json={"filenames": list(names), "steam_id": steam_id})
            return res.json()["results"]

        def matches(self):
            return self.client.get("/api/matches").json()

        def new(self):
            return [d["filename"] for d in self.client.get("/api/sync/scan").json()["new"]]

    app = App()
    demos["match A"] = lambda who: _stats(who=who)
    demos["match B"] = lambda who: _stats(kills=21, who=who)
    demos["shell"] = lambda who: {"map_name": "de_mirage", "total_rounds": 1, "partial_import": True}
    app.add("match730_1.dem")
    app.add("pr1maly_1.dem")
    return app


def test_the_same_match_under_two_names_is_one_match(app):
    first, second = app.process("match730_1.dem", "pr1maly_1.dem")
    assert first["status"] == second["status"] == "ok"
    assert "duplicate" not in first and second["duplicate"]
    assert second["match_id"] == first["match_id"]
    assert [m["filename"] for m in app.matches()] == ["match730_1.dem"]


def test_neither_name_is_offered_again(app):
    """Or Auto-Sync would analyse the second file on every round for ever."""
    app.process("match730_1.dem", "pr1maly_1.dem")
    assert app.new() == []
    assert deps._next_unimported_demo() is None


def test_uploading_it_again_opens_the_one_that_is_there(app):
    (first,) = app.process("match730_1.dem")
    res = app.client.post(
        "/api/matches/upload", files={"file": ("again.dem", b"match A")},
        data={"steam_id": ME, "tags": "ranked", "context_notes": "good one"},
    ).json()
    assert res["duplicate"] and res["match_id"] == first["match_id"]
    match = app.client.get(f"/api/matches/{first['match_id']}").json()
    assert "good one" in str(match) and "ranked" in str(match)


def test_different_matches_are_kept_apart(app):
    app.add("other.dem", "match B")
    app.process("match730_1.dem", "other.dem")
    assert len(app.matches()) == 2


def test_two_accounts_in_one_match_are_two_entries(app):
    app.process("match730_1.dem")
    (result,) = app.process("pr1maly_1.dem", steam_id=FRIEND)
    assert "duplicate" not in result
    assert len(app.matches()) == 2


def test_demos_that_could_not_be_read_are_not_the_same_match(app):
    """Every one of them is an empty scoreboard on the same map."""
    app.add("x.dem", "shell")
    app.add("y.dem", "shell")
    app.process("x.dem", "y.dem")
    assert len(app.matches()) == 2


def test_re_analysing_keeps_the_other_name(app):
    (first, _) = app.process("match730_1.dem", "pr1maly_1.dem")
    assert app.client.post(f"/api/matches/{first['match_id']}/reanalyze").status_code == 200
    assert app.new() == []


def test_deleting_the_match_offers_both_files_again(app):
    (first, _) = app.process("match730_1.dem", "pr1maly_1.dem")
    app.client.delete(f"/api/matches/{first['match_id']}")
    assert app.new() == ["match730_1.dem", "pr1maly_1.dem"]
