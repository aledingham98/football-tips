"""Small download helper: retries, polite delays, and no secrets in errors."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (compatible; personal-football-stats)"

# These sites are only ever contacted from GitHub's servers. A computer on a
# filtered network must not call them, so local runs refuse up front.
GITHUB_ONLY = ("football-data.co.uk", "the-odds-api.com")


# Seconds between requests to a site. The Premier League feed refuses bursts.
PACE = {"sdp-prem-prod.premier-league-prod.pulselive.com": 0.25}
_next: dict[str, float] = {}
_lock = threading.Lock()


class FetchError(RuntimeError):
    pass


def _wait_turn(host: str) -> None:
    with _lock:
        at = max(time.monotonic(), _next.get(host, 0.0))
        _next[host] = at + PACE.get(host, 0.0)
    time.sleep(max(0.0, at - time.monotonic()))


def _hold(host: str, seconds: float) -> None:
    """Pause every request to a site that has asked us to slow down."""
    with _lock:
        _next[host] = max(_next.get(host, 0.0), time.monotonic() + seconds)


def get(url: str, *, tries: int = 3, timeout: int = 30) -> tuple[bytes, dict[str, str]]:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host.endswith(GITHUB_ONLY) and os.environ.get("GITHUB_ACTIONS") != "true":
        raise FetchError(f"{host} is only contacted from GitHub Actions, not from this computer")
    last = "unknown error"
    for attempt in range(tries):
        _wait_turn(host)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(), {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code < 500 and e.code != 429:
                break
            if e.code == 429:
                after = e.headers.get("Retry-After") or ""
                _hold(host, min(float(after), 60) if after.isdigit() else 8 * (attempt + 1))
                continue
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = type(getattr(e, "reason", e)).__name__
        time.sleep(2 * (attempt + 1))
    # Never include the query string: it can hold the odds key.
    raise FetchError(f"{last} from {host}{urllib.parse.urlsplit(url).path}")


def get_json(url: str, **kw):
    body, headers = get(url, **kw)
    try:
        return json.loads(body), headers
    except ValueError:
        raise FetchError(f"{urllib.parse.urlsplit(url).hostname} did not return JSON") from None
