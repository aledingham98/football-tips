"""Premier League match and player stats (premierleague.com) plus injury news (FPL)."""

from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

from tips.http import FetchError, get_json
from tips.names import club

API = "https://sdp-prem-prod.premier-league-prod.pulselive.com/api"
FPL = "https://fantasy.premierleague.com/api/bootstrap-static/"
CACHE = Path("cache/pl_matches.json")
UK = ZoneInfo("Europe/London")

POSITIONS = {"GK": "Goalkeeper", "CB": "Centre-back", "FB": "Full-back / wing-back",
             "CM": "Central midfield", "AM": "Winger / attacking mid", "ST": "Striker"}


def slots(rows: list[list[str]]) -> dict[str, str]:
    """Player id -> position, read from the place in the formation."""
    out: dict[str, str] = {}
    if len(rows) < 3:
        return out
    out.update({p: "GK" for p in rows[0]})
    back, mids, front = rows[1], rows[2:-1], rows[-1]
    for i, p in enumerate(back):
        wide = i in (0, len(back) - 1)
        out[p] = "FB" if wide and len(back) >= 4 else "CB"
    for j, row in enumerate(mids):
        advanced = j == len(mids) - 1 and len(mids) > 1
        for i, p in enumerate(row):
            wide = i in (0, len(row) - 1)
            if len(row) >= 4 and wide:
                out[p] = "FB" if len(back) == 3 else "AM"
            elif advanced and len(row) <= 3:
                out[p] = "AM"
            else:
                out[p] = "CM"
    for i, p in enumerate(front):
        out[p] = "AM" if len(front) >= 3 and i in (0, len(front) - 1) else "ST"
    return out


def _pages(url: str) -> list[dict]:
    rows, nxt = [], None
    for _ in range(30):
        page, _h = get_json(url + (f"&_next={nxt}" if nxt else ""))
        rows += page["data"]
        nxt = page["pagination"].get("_next")
        if not nxt:
            break
    return rows


def schedule(season: int) -> list[dict]:
    out = []
    for m in _pages(f"{API}/v2/matches?competition=8&season={season}&_limit=100"):
        ko = dt.datetime.fromisoformat(m["kickoff"]).replace(tzinfo=UK).astimezone(dt.UTC)
        out.append({"id": m["matchId"], "ko": ko, "season": season, "period": m["period"],
                    "h": club(m["homeTeam"]["name"]), "a": club(m["awayTeam"]["name"]),
                    "hg": m["homeTeam"].get("score"), "ag": m["awayTeam"].get("score")})
    return out


def referee(match_id: str) -> str:
    d, _ = get_json(f"{API}/v1/matches/{match_id}/officials", tries=2)
    return next((o["official"]["name"] for o in d.get("matchOfficials", [])
                 if o.get("type") == "Referee"), "")


def _stats(match_id: str) -> dict[str, dict]:
    stats, _ = get_json(f"{API}/v3/matches/{match_id}/stats")
    return {s["side"]: s["stats"] for s in stats}


def _add_saves(m: dict) -> bool:
    """Fill in goalkeeper saves for a match stored before we kept them."""
    try:
        side = _stats(m["id"])
        saves = [int(side[which].get("saves", 0)) for which in ("Home", "Away")]
    except (FetchError, KeyError, TypeError, ValueError):
        return False
    m["home"]["saves"], m["away"]["saves"] = saves
    return True


def _detail(m: dict) -> dict:
    i = m["id"]
    lines, _ = get_json(f"{API}/v3/matches/{i}/lineups")
    events, _ = get_json(f"{API}/v1/matches/{i}/events")
    side = _stats(i)

    def team(which: str, key: str) -> dict:
        s = side[which]
        pos = slots(lines[f"{key}_team"]["formation"].get("lineup") or [])
        ev = events[f"{key}Team"]
        return {
            "corners": int(s.get("wonCorners", 0)),
            "cards": int(s.get("totalYelCard", 0) + s.get("totalRedCard", 0)),
            "shots": int(s.get("totalScoringAtt", 0)), "sot": int(s.get("ontargetScoringAtt", 0)),
            "fouls": int(s.get("fkFoulLost", 0)), "saves": int(s.get("saves", 0)),
            "pos": pos, "subs": [x["playerOnId"] for x in ev.get("subs", [])],
            "carded": sorted({c["playerId"] for c in ev.get("cards", []) if c.get("playerId")}),
            "scored": sorted({g["playerId"] for g in ev.get("goals", [])
                              if g.get("playerId") and g.get("goalType") != "Own"}),
        }

    return {"id": i, "ko": m["ko"].isoformat(), "season": m["season"], "h": m["h"], "a": m["a"],
            "hg": m["hg"], "ag": m["ag"], "ref": referee(i),
            "home": team("Home", "home"), "away": team("Away", "away")}


def matches(sched: list[dict]) -> tuple[list[dict], list[str]]:
    """Full detail for finished matches; only new ones are downloaded."""
    have = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [m for m in sched if m["period"] == "FullTime" and m["id"] not in have]
    failed = 0

    def one(m):
        try:
            return _detail(m)
        except (FetchError, KeyError, TypeError, ValueError):
            return None

    def save():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(have, separators=(",", ":")))

    with ThreadPoolExecutor(4) as pool:  # the pace itself is set in tips.http
        for k, d in enumerate(pool.map(one, todo), 1):
            if d:
                have[d["id"]] = d
            else:
                failed += 1
            if k % 40 == 0:
                save()
        old = [have[m["id"]] for m in sched if m["id"] in have and "saves" not in have[m["id"]]["home"]]
        for k, _ in enumerate(pool.map(_add_saves, old), 1):
            if k % 40 == 0:
                save()
    save()
    ids = {m["id"] for m in sched}
    rows = sorted((m for k, m in have.items() if k in ids), key=lambda m: m["ko"])
    return rows, ([f"Detailed stats missing for {failed} Premier League matches"] if failed else [])


_STAT = {"apps": "appearances", "starts": "starts", "mins": "timePlayed", "shots": "totalShots",
         "sot": "shotsOnTargetIncGoals", "goals": "goals", "assists": "goalAssists",
         "fouls": "totalFoulsConceded", "fouled": "totalFoulsWon", "yel": "yellowCards",
         "red": "totalRedCards", "tackles": "totalTackles"}
_BLOCKED = "blockedShots"  # the feed leaves these out of a player's totalShots, but not a team's


def players(season: int) -> dict[str, dict]:
    url = (f"{API}/v3/competitions/8/seasons/{season}/players/stats/leaderboard"
           "?_sort=appearances:desc&_limit=100")
    out = {}
    for r in _pages(url):
        m, s = r["playerMetadata"], r["stats"]
        out[m["id"]] = {"id": m["id"], "name": m["name"], "team": club(m["currentTeam"]["name"]),
                        "role": m.get("position", ""),
                        **{k: s.get(v, 0) or 0 for k, v in _STAT.items()}}
        out[m["id"]]["shots"] += s.get(_BLOCKED, 0) or 0
    return out


def mismatches(totals: dict[str, dict], ms: list[dict], season: int) -> list[str]:
    """Stats where the players' totals do not add up to their teams', so cannot be trusted."""
    games = [m[v] for m in ms if m["season"] == season for v in ("home", "away")]
    out = []
    for k in ("shots", "sot", "fouls"):
        players, teams = sum(p[k] for p in totals.values()), sum(g[k] for g in games)
        if len(games) >= 100 and abs(players - teams) > 0.05 * teams:
            out.append(f"Player {k} add up to {players:.0f}, but team {k} to {teams:.0f}")
    return out


def availability() -> dict[str, dict]:
    """Player id -> injury/suspension news, expected goals and current club."""
    d, _ = get_json(FPL)
    teams = {t["id"]: club(t["name"]) for t in d["teams"]}
    return {str(e["code"]): {"status": e["status"], "news": e.get("news") or "",
                             "chance": e.get("chance_of_playing_next_round"),
                             "xg": float(e.get("expected_goals") or 0),
                             "pens": e.get("penalties_order") == 1,
                             "team": teams.get(e["team"], "")}
            for e in d["elements"]}
