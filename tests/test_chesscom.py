"""Chess.com client and import, against an in-process fake of the HTTP layer.

The payloads below are synthetic and only mirror the documented response
shapes of the Published-Data API; no real player data is used.
"""
import io
import json
import urllib.error

import pytest

from phragmosis.chesscom.client import USER_AGENT, ChessComClient, ChessComError, NotFound, RateLimited, normalize_username
from phragmosis.chesscom.importer import import_games, parse_game
from phragmosis.core.db import Database

PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2024.01.05"]
[White "alpha_test"]
[Black "beta-test"]
[Result "1-0"]
[UTCDate "2024.01.05"]
[TimeControl "180+2"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0
"""


def game(url, accuracies=None, rules="chess"):
    g = {"url": url, "pgn": PGN, "time_control": "180+2", "end_time": 1704467000, "rated": True,
         "time_class": "blitz", "rules": rules,
         "white": {"rating": 1500, "result": "win", "username": "alpha_test"},
         "black": {"rating": 1490, "result": "resigned", "username": "beta-test"}}
    if accuracies:
        g["accuracies"] = accuracies
    return g


class FakeResp:
    def __init__(self, body: bytes, status=200, headers=None):
        self._body, self.status, self.headers = body, status, headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeServer:
    def __init__(self, routes):
        self.routes = routes  # url -> list of (status, body, headers) answered in order (last repeats)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        answers = self.routes.get(req.full_url)
        if answers is None:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"{}"))
        status, body, headers = answers.pop(0) if len(answers) > 1 else answers[0]
        if status >= 300:
            raise urllib.error.HTTPError(req.full_url, status, "err", headers, io.BytesIO(b""))
        return FakeResp(json.dumps(body).encode(), status, headers)


BASE = "https://api.chess.com/pub/player/alpha_test"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("PHRAGMOSIS_HOME", str(tmp_path))
    return Database(tmp_path / "t.db")


def client(db, server, sleeps=None):
    return ChessComClient(db, opener=server, min_interval=0.0, sleep=(sleeps.append if sleeps is not None else lambda s: None))


def test_username_validation():
    assert normalize_username(" Alpha_Test ") == "alpha_test"
    for bad in ("", "a", "has space", "x" * 40, "../etc", "name@mail"):
        with pytest.raises(ChessComError):
            normalize_username(bad)


def test_user_agent_is_generic():
    assert "phragmosis" in USER_AGENT and "@" not in USER_AGENT


def test_import_and_dedupe_and_official_accuracy(db):
    archives = {"archives": [f"{BASE}/games/2024/01", f"{BASE}/games/2024/02"]}
    server = FakeServer({
        f"{BASE}/games/archives": [(200, archives, {})],
        f"{BASE}/games/2024/01": [(200, {"games": [game("https://www.chess.com/game/live/1"),
                                                     game("https://www.chess.com/game/live/2", rules="chess960")]}, {})],
        f"{BASE}/games/2024/02": [(200, {"games": [game("https://www.chess.com/game/live/3",
                                                     {"white": 91.2, "black": 80.5})]}, {})],
    })
    c = client(db, server)
    res = import_games(c, db, "Alpha_Test", months=None)
    assert (res.new, res.skipped_variants, res.months) == (2, 1, 2)
    for r in server.requests:
        assert r.get_header("User-agent") == USER_AGENT
    rows = {r["external_id"]: r for r in db.query("SELECT * FROM games")}
    assert rows["https://www.chess.com/game/live/3"]["chesscom_accuracy_white"] == 91.2
    assert rows["https://www.chess.com/game/live/1"]["chesscom_accuracy_white"] is None  # never invented
    assert rows["https://www.chess.com/game/live/1"]["opening"].startswith("Ruy Lopez")  # from the CC0 database
    # Re-import: finished months come from the cache, nothing is duplicated
    before = len(server.requests)
    res2 = import_games(c, db, "alpha_test", months=None)
    assert res2.new == 0 and len(db.query("SELECT id FROM games")) == 2
    assert len(server.requests) == before + 1  # only the archive list was requested again


def test_conditional_request_uses_etag(db):
    url = f"{BASE}/games/archives"
    server = FakeServer({url: [(200, {"archives": []}, {"ETag": '"abc"'}), (304, None, {})]})
    c = client(db, server)
    assert c.archives("alpha_test") == []
    assert c.get_json(url).from_cache
    assert server.requests[1].get_header("If-none-match") == '"abc"'


def test_rate_limit_backoff_and_errors(db):
    url = f"{BASE}/games/archives"
    sleeps = []
    server = FakeServer({url: [(429, None, {"Retry-After": "3"}), (200, {"archives": ["x"]}, {})]})
    assert client(db, server, sleeps).archives("alpha_test") == ["x"]
    assert 3.0 in sleeps
    always_429 = FakeServer({url: [(429, None, {})]})
    with pytest.raises(RateLimited):
        client(db, always_429).archives("alpha_test")
    with pytest.raises(NotFound):
        client(db, FakeServer({})).archives("nobody_here")


def test_parse_game_skips_variants():
    assert parse_game(game("u", rules="crazyhouse"), "alpha_test") is None
    row = parse_game(game("u"), "alpha_test")
    assert row["white"] == "alpha_test" and row["result"] == "1-0" and row["time_class"] == "blitz"
