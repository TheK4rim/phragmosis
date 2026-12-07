"""Client for the Chess.com Published-Data API (https://api.chess.com/pub/...).

Only public data is read: a player's profile and finished games, which the
API publishes without authentication. phragmosis never asks for a Chess.com
password and never accesses anything behind a login.

API etiquette implemented here:
* one request at a time with a minimum interval between requests (the API
  allows serial access and answers parallel bursts with HTTP 429);
* on 429 the client waits (Retry-After when given, otherwise exponential
  back-off) and retries a few times before giving up;
* responses are cached in the local database together with their ETag /
  Last-Modified headers and refreshed with conditional requests, so data that
  did not change is not downloaded again (completed months never change);
* a descriptive, generic User-Agent identifies the application. It contains
  no personal data.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from .. import __version__
from ..core.db import Database, utcnow

log = logging.getLogger(__name__)

BASE_URL = "https://api.chess.com/pub"
USER_AGENT = f"phragmosis/{__version__} (open-source chess analysis desktop application)"
USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{2,30}$")


class ChessComError(RuntimeError):
    pass


class NotFound(ChessComError):
    pass


class RateLimited(ChessComError):
    pass


@dataclass
class Response:
    status: int
    data: object
    from_cache: bool


def normalize_username(name: str) -> str:
    name = (name or "").strip()
    if not USERNAME_RE.match(name):
        raise ChessComError("Chess.com usernames consist of 2-30 letters, digits, '_' or '-'.")
    return name.lower()


class ChessComClient:
    def __init__(
        self,
        db: Optional[Database] = None,
        *,
        min_interval: float = 1.0,
        timeout: float = 30.0,
        max_retries: int = 4,
        opener: Optional[Callable] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.db = db
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self._open = opener or urllib.request.urlopen
        self._sleep = sleep
        self._lock = threading.Lock()  # serial access
        self._last = 0.0
        self.requests_made = 0

    # ------------------------------------------------------------ http
    def _cached(self, url: str):
        if self.db is None:
            return None
        return self.db.query_one("SELECT * FROM http_cache WHERE url = ?", (url,))

    def _store(self, url: str, status: int, body: bytes, etag: Optional[str], modified: Optional[str]) -> None:
        if self.db is None:
            return
        self.db.execute(
            "INSERT INTO http_cache(url, etag, last_modified, fetched_at, status, body) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(url) DO UPDATE SET etag=excluded.etag, last_modified=excluded.last_modified, "
            "fetched_at=excluded.fetched_at, status=excluded.status, body=excluded.body",
            (url, etag, modified, utcnow(), status, body),
        )

    def get_json(self, url: str, *, immutable: bool = False) -> Response:
        """GET with caching. ``immutable`` responses (finished months) are served from the cache without a request."""
        cached = self._cached(url)
        if cached is not None and immutable and cached["status"] == 200:
            return Response(200, json.loads(cached["body"]), True)
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if cached is not None and cached["status"] == 200:
            if cached["etag"]:
                headers["If-None-Match"] = cached["etag"]
            if cached["last_modified"]:
                headers["If-Modified-Since"] = cached["last_modified"]
        attempt = 0
        with self._lock:
            while True:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    self._sleep(wait)
                self._last = time.monotonic()
                self.requests_made += 1
                req = urllib.request.Request(url, headers=headers, method="GET")
                try:
                    with self._open(req, timeout=self.timeout) as resp:
                        body = resp.read()
                        status = getattr(resp, "status", 200)
                        etag = resp.headers.get("ETag")
                        modified = resp.headers.get("Last-Modified")
                    self._store(url, status, body, etag, modified)
                    return Response(status, json.loads(body), False)
                except urllib.error.HTTPError as e:
                    if e.code == 304 and cached is not None:
                        return Response(200, json.loads(cached["body"]), True)
                    if e.code == 404:
                        raise NotFound(f"not found: {url}") from None
                    if e.code == 410:
                        raise NotFound(f"no longer available: {url}") from None
                    if e.code == 429 and attempt < self.max_retries:
                        retry_after = e.headers.get("Retry-After") if e.headers else None
                        try:
                            delay = float(retry_after) if retry_after else 2.0 * (2 ** attempt)
                        except ValueError:
                            delay = 2.0 * (2 ** attempt)
                        log.info("Chess.com rate limit (429); waiting %.1f s", delay)
                        self._sleep(min(delay, 120.0))
                        attempt += 1
                        continue
                    if e.code == 429:
                        raise RateLimited("Chess.com is rate limiting requests; try again later") from None
                    raise ChessComError(f"HTTP {e.code} for {url}") from None
                except urllib.error.URLError as e:
                    raise ChessComError(f"network error: {e.reason}") from None

    # ------------------------------------------------------------ endpoints
    def player(self, username: str) -> dict:
        u = normalize_username(username)
        return self.get_json(f"{BASE_URL}/player/{urllib.parse.quote(u)}").data  # type: ignore[return-value]

    def archives(self, username: str) -> list[str]:
        u = normalize_username(username)
        data = self.get_json(f"{BASE_URL}/player/{urllib.parse.quote(u)}/games/archives").data
        return list(data.get("archives", []))  # type: ignore[union-attr]

    def month_games(self, archive_url: str) -> list[dict]:
        if not archive_url.startswith(BASE_URL + "/player/"):
            raise ChessComError("unexpected archive URL")
        immutable = _month_is_finished(archive_url)
        data = self.get_json(archive_url, immutable=immutable).data
        return list(data.get("games", []))  # type: ignore[union-attr]


def _month_is_finished(archive_url: str) -> bool:
    m = re.search(r"/games/(\d{4})/(\d{2})$", archive_url)
    if not m:
        return False
    y, mo = int(m.group(1)), int(m.group(2))
    now = time.gmtime()
    return (y, mo) < (now.tm_year, now.tm_mon)
