"""Results, team stats and average odds for the four leagues (football-data.co.uk)."""

from __future__ import annotations

import csv
import datetime as dt
import io
from pathlib import Path
from zoneinfo import ZoneInfo

from tips.http import FetchError, get
from tips.names import club

BASE = "https://www.football-data.co.uk"
LEAGUES = {"E0": "Premier League", "E1": "Championship", "E2": "League One", "E3": "League Two"}
UK = ZoneInfo("Europe/London")
CACHE = Path("cache/results")


def season_start(today: dt.date) -> int:
    return today.year if today.month >= 7 else today.year - 1


def _num(row: dict, key: str) -> float | None:
    try:
        v = float(row.get(key) or "")
        return v if v == v else None
    except ValueError:
        return None


def _when(row: dict) -> dt.datetime | None:
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            d = dt.datetime.strptime((row.get("Date") or "").strip(), fmt)
            break
        except ValueError:
            continue
    else:
        return None
    try:
        t = dt.datetime.strptime((row.get("Time") or "").strip(), "%H:%M").time()
    except ValueError:
        t = dt.time(15, 0)
    return dt.datetime.combine(d.date(), t, UK).astimezone(dt.UTC)


def parse(body: bytes) -> list[dict]:
    """Rows for played matches and, from fixtures.csv, matches still to come."""
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = body.decode("latin-1")
    if "HomeTeam" not in text[:2000]:
        raise FetchError("football-data.co.uk sent something that is not a results file")
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        r = {(k or "").strip().lstrip("ï»¿"): v for k, v in r.items() if isinstance(v, str)}
        when = _when(r)
        if r.get("Div") not in LEAGUES or not when or not r.get("HomeTeam"):
            continue
        hg, ag = _num(r, "FTHG"), _num(r, "FTAG")
        out.append({
            "lg": r["Div"], "ko": when, "h": club(r["HomeTeam"]), "a": club(r["AwayTeam"]),
            "hg": None if hg is None else int(hg), "ag": None if ag is None else int(ag),
            "ref": (r.get("Referee") or "").strip(),
            "hc": _num(r, "HC"), "ac": _num(r, "AC"),
            "hk": _cards(r, "H"), "ak": _cards(r, "A"), "hr": _num(r, "HR"), "ar": _num(r, "AR"),
            "hs": _num(r, "HS"), "as": _num(r, "AS"), "hst": _num(r, "HST"), "ast": _num(r, "AST"),
            "avg": {"H": _num(r, "AvgH"), "D": _num(r, "AvgD"), "A": _num(r, "AvgA"),
                    "O": _num(r, "Avg>2.5"), "U": _num(r, "Avg<2.5")},
            "max": {"H": _num(r, "MaxH"), "D": _num(r, "MaxD"), "A": _num(r, "MaxA"),
                    "O": _num(r, "Max>2.5"), "U": _num(r, "Max<2.5")},
        })
    return out


def _cards(r: dict, side: str) -> float | None:
    y, red = _num(r, f"{side}Y"), _num(r, f"{side}R")
    return None if y is None else y + (red or 0)


def load(today: dt.date, seasons: int = 6) -> tuple[list[dict], list[dict], list[str]]:
    """(played matches, upcoming fixtures with average odds, problems)"""
    CACHE.mkdir(parents=True, exist_ok=True)
    played, problems = [], []
    start = season_start(today)
    for y in range(start - seasons + 1, start + 1):
        code = f"{y % 100:02d}{(y + 1) % 100:02d}"
        for div in LEAGUES:
            f = CACHE / f"{code}-{div}.csv"
            try:
                if y < start and f.exists():
                    rows = parse(f.read_bytes())
                else:
                    body, _ = get(f"{BASE}/mmz4281/{code}/{div}.csv")
                    rows = parse(body)
                    f.write_bytes(body)
            except FetchError as e:
                if not f.exists():
                    problems.append(f"{LEAGUES[div]} results {y}/{(y + 1) % 100:02d}: {e}")
                    continue
                problems.append(f"{LEAGUES[div]} results are from an earlier download: {e}")
                rows = parse(f.read_bytes())
            for r in rows:
                if r["hg"] is not None and r["ag"] is not None:
                    played.append({**r, "season": y})
    upcoming = []
    try:
        body, _ = get(f"{BASE}/fixtures.csv")
        upcoming = [r for r in parse(body) if r["hg"] is None]
    except FetchError as e:
        problems.append(f"Average odds file: {e}")
    played.sort(key=lambda r: r["ko"])
    return played, upcoming, problems
