"""The permanent record: player stats game by game, prices over time, and our own predictions.

None of this can be downloaded later. The Premier League feed only gives season totals, so a
player's shots in one game are worked out from how much his total moved. Everything lives in the
``history`` folder, which the update job saves to the repository's ``history`` branch.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

from tips import together

ROOT = Path("history")
COUNTS = ("mins", "shots", "sot", "goals", "assists", "fouls", "fouled", "tackles", "yel", "red")
SELS = "HDAOU"
KEEP_HOURS = 36  # a prediction is updated until kick-off, starting this long before


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x] if path.exists() else []


def _write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in rows))


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))


# ---------- players ----------

RULES = 2  # raise this if a stat in COUNTS starts being counted differently


def record_players(totals: dict[str, dict], ms: list[dict], season: int, playing: set[str],
                   root: Path = ROOT) -> list[dict]:
    """Turn movements in season totals into one row per player per game.

    ``playing`` holds teams with a match in progress: their totals are still moving, so they wait.
    A row is only written when exactly one finished match explains the movement.
    """
    base_path, games_path = root / f"players/{season}-totals.json", root / f"players/{season}-games.jsonl"
    base = json.loads(base_path.read_text()) if base_path.exists() else {}
    if base.pop("_v", 1) != RULES:
        base = {}  # totals were counted differently then, so start again from today's
    first = not base
    games = _read_lines(games_path)
    latest = {g["p"]: g for g in games}
    mine: dict[str, list] = defaultdict(list)
    for m in ms:
        if m["season"] == season:
            for v in ("home", "away"):
                for pid in [*m[v]["pos"], *m[v]["subs"]]:
                    mine[pid].append((m["ko"], m["id"], int(pid in m[v]["pos"])))
    for pid, t in totals.items():
        if t["team"] in playing:
            continue
        b, all_games = base.get(pid), mine[pid]
        if b is None:
            if t["apps"] != len(all_games):
                continue  # the two feeds disagree for now: try again next time
            b = {"apps": 0, "upto": "", **dict.fromkeys(COUNTS, 0)}
            if first or t["apps"] != 1:
                base[pid] = _snap(t, all_games)
                continue
        new = [g for g in all_games if g[0] > b["upto"]]
        moved = t["apps"] - b["apps"]
        if moved != len(new):
            continue
        if moved == 1:
            _, mid, started = new[0]
            row = {"p": pid, "m": mid, "s": started,
                   **{k: max(0, round(t[k] - b[k])) for k in COUNTS}}
            games.append(row)
            latest[pid] = row
        elif moved == 0 and pid in latest:  # stats are sometimes corrected after the match
            for k in COUNTS:
                latest[pid][k] = max(0, latest[pid][k] + round(t[k] - b[k]))
        base[pid] = _snap(t, all_games)
    _write(base_path, {"_v": RULES, **base})
    _write_lines(games_path, games)
    return games


def _snap(t: dict, games: list) -> dict:
    return {"apps": t["apps"], "upto": games[-1][0] if games else "", **{k: t[k] for k in COUNTS}}


# ---------- prices ----------

_HEAD = ["at", "lg", "ko", "h", "a", *(f"{b}{s}" for b in ("sky", "avg", "best") for s in SELS)]


def _odds_rows(root: Path, now: dt.datetime) -> list[dict]:
    last_month = now.replace(day=1) - dt.timedelta(days=1)
    rows = []
    for d in (last_month, now):
        f = root / f"odds/{d:%Y-%m}.csv"
        if f.exists():
            with f.open(newline="") as fh:
                rows += list(csv.DictReader(fh))
    return rows


def record_odds(events: list[dict], refreshed: list[str], now: dt.datetime, root: Path = ROOT) -> dict[str, list[dict]]:
    """Add a row for each match whose prices have changed. Returns every match's rows, oldest first."""
    seen: dict[str, list[dict]] = defaultdict(list)
    for r in _odds_rows(root, now):
        seen[f"{r['lg']}-{r['h']}-{r['a']}"].append(r)
    fresh = []
    for e in events:
        if e["lg"] not in refreshed:
            continue
        row = {"at": e["fetched"], "lg": e["lg"], "ko": e["ko"], "h": e["h"], "a": e["a"]}
        for b in ("sky", "avg", "best"):
            for s in SELS:
                row[f"{b}{s}"] = str((e["odds"].get(s) or {}).get(b) or "")
        past = seen[f"{e['lg']}-{e['h']}-{e['a']}"]
        if not past or any(past[-1][k] != row[k] for k in _HEAD[5:]):
            past.append(row)
            fresh.append(row)
    if fresh:
        f = root / f"odds/{now:%Y-%m}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        is_new = not f.exists()
        with f.open("a", newline="") as fh:
            w = csv.DictWriter(fh, _HEAD)
            if is_new:
                w.writeheader()
            w.writerows(fresh)
    return seen


def movement(past: list[dict], now: dt.datetime) -> dict[str, dict]:
    """First price we saw for this match in the last fortnight, for each selection."""
    past = [r for r in past if dt.datetime.fromisoformat(r["at"]) > now - dt.timedelta(days=14)]
    out = {}
    for s in SELS:
        ps = [(r["at"], float(r[f"avg{s}"])) for r in past if r[f"avg{s}"]]
        if len(ps) >= 2:
            out[s] = {"from": ps[0][1], "at": ps[0][0]}
    return out


# ---------- predictions ----------

_PLAYER_LEGS = (("shots", 1), ("shots", 2), ("sot", 1), ("fouls", 1), ("fouled", 1), ("fouled", 2), ("goals", 1), ("yel", 1))
_TEAM_LEGS = (("corners", {"t": 10, "h": 5, "a": 5}), ("cards", {"t": 4, "h": 2, "a": 2}), ("tshots", {"h": 12, "a": 12}),
              ("tsot", {"h": 4, "a": 4}), ("saves", {"h": 3, "a": 3}), ("most", {"h": 1, "a": 1}))


def _legs(fx: dict) -> dict[str, float]:
    bb = fx.get("bb")
    if not bb:
        return {}
    out = {f"{s}|{who}|{k}": bb["curve"][s][who][k] for s, ks in _TEAM_LEGS for who, k in ks.items()}
    out.update({f"{k}|{r['id']}|{n}": r[k][n - 1] for r in bb["players"] for k, n in _PLAYER_LEGS})
    return out


def record_predictions(fixtures: list[dict], rows: list[dict], ms: list[dict], games: list[dict],
                       season: int, now: dt.datetime, root: Path = ROOT) -> dict:
    """Keep our last word before each kick-off, mark it once the result is in, and sum up."""
    open_path, done_path = root / "predictions/open.json", root / f"predictions/{season}.jsonl"
    book = json.loads(open_path.read_text()) if open_path.exists() else {}
    for f in fixtures:
        ko = dt.datetime.fromisoformat(f["ko"])
        if now < ko <= now + dt.timedelta(hours=KEEP_HOURS):
            book[f["id"]] = {
                "id": f["id"], "lg": f["lg"], "ko": f["ko"], "h": f["h"], "a": f["a"],
                "at": now.isoformat(timespec="seconds"), "p": f["p"], "mk": f["mk"],
                "price": {s: o["avg"] for s, o in f["odds"].items()},
                "tips": [x["s"] for x in f["tips"]], "legs": _legs(f),
                "top": {x["key"]: x["p"] for x in (f.get("bb") or {}).get("legs", [])},
                "best": [x["s"] for x in f.get("best", [])],
                "ready": [{"name": x["name"], "p": x["p"], "legs": [y["key"] for y in x["legs"]]}
                          for x in (f.get("bb") or {}).get("ready", [])],
            }
    result = {(r["h"], r["a"]): r for r in rows if r["season"] == season}
    detail = {(m["h"], m["a"]): m for m in ms if m["season"] == season}
    by_match: dict[str, dict] = defaultdict(dict)
    for g in games:
        by_match[g["m"]][g["p"]] = g
    done = _read_lines(done_path)
    for key, q in list(book.items()):
        ago = now - dt.datetime.fromisoformat(q["ko"])
        if ago < dt.timedelta(hours=2):
            continue
        r, m = result.get((q["h"], q["a"])), detail.get((q["h"], q["a"]))
        if r is None:
            if ago > dt.timedelta(days=14):
                del book[key]  # postponed: it will be predicted afresh
            continue
        if q["legs"] and ago < dt.timedelta(days=2) and not (m and by_match[m["id"]]):
            continue  # wait for the player stats to come through
        done.append(_mark(q, r, m, by_match[m["id"]] if m else {}))
        del book[key]
    _write(open_path, book)
    _write_lines(done_path, done)
    return summary(done, len(book))


def _mark(q: dict, r: dict, m: dict | None, players: dict[str, dict]) -> dict:
    h, a = r["hg"], r["ag"]
    res = {"H": h > a, "D": h == a, "A": h < a, "O": h + a > 2, "U": h + a < 3,
           "O1": h + a > 1, "O3": h + a > 3, "B": h > 0 and a > 0, "HD": h >= a, "DA": h <= a}

    def hit(key: str) -> bool | None:
        k, who, n = key.split("|")
        if k == "res":
            return res[who]
        if m is None:
            return None
        if k in together.TEAM_BETS:
            return together.landed(m, key)
        side = next((m[v] for v in ("home", "away") if who in m[v]["pos"]), None)
        if side is None:
            return None  # our chances assume a start, so substitutes are not marked
        if k in ("yel", "goals") and int(n) == 1:
            return who in side["carded" if k == "yel" else "scored"]
        return players[who][k] >= int(n) if who in players else None

    def marked(legs: dict) -> list:
        return [[k, p, int(x)] for k, p in legs.items() if (x := hit(k)) is not None]

    # A builder with a player who did not start would be voided or changed, so it is not counted.
    ready = [{"name": x["name"], "p": x["p"], "won": int(all(hits))} for x in q["ready"]
             if None not in (hits := [hit(k) for k in x["legs"]])]
    return {**{k: q[k] for k in ("id", "lg", "ko", "at", "p", "mk", "price", "tips", "best")}, "score": [h, a],
            "won": [s for s, x in res.items() if x], "legs": marked(q["legs"]), "top": marked(q["top"]), "ready": ready}


GROUPS = {"result": "Match result", "goals": "Goals and both to score", "corners": "Corners", "cards": "Cards",
          "most": "Most corners", "tshots": "Team shots", "tsot": "Team shots on target", "saves": "Keeper saves",
          "shots": "Player shots", "sot": "Player shots on target", "fouls": "Player fouls", "fouled": "Player fouls won",
          "goal": "Player to score", "yel": "Player booked"}


def summary(done: list[dict], waiting: int) -> dict:
    """What we said against what happened, by type of bet."""
    logs: dict[str, list] = defaultdict(list)
    tips, top, best, ready = [], [], [], []
    for q in done:
        won = set(q["won"])
        logs["result"] += [(q["p"][s], s in won) for s in "HDA"]
        logs["goals"] += [(q["p"][s], s in won) for s in ("O1", "O", "O3", "B")]
        for k, p, x in q["legs"]:
            kind = k.split("|")[0]
            logs["goal" if kind == "goals" else kind].append((p, x))
        top += [(p, x) for _, p, x in q["top"]]
        best += [(q["p"][s], s in won) for s in q["best"]]
        ready += [(x["p"], x["won"]) for x in q["ready"]]
        tips += [q["price"][s] - 1 if s in won else -1 for s in q["tips"] if s in q["price"]]

    def line(xs: list) -> dict:
        return {"n": len(xs), "said": round(sum(p for p, _ in xs) / len(xs), 4),
                "did": round(sum(bool(x) for _, x in xs) / len(xs), 4)}

    bands = defaultdict(list)
    for xs in logs.values():
        for p, x in xs:
            bands[min(int(p * 5), 4)].append((p, x))
    return {"games": len(done), "waiting": waiting, "since": min((q["ko"][:10] for q in done), default=None),
            "groups": [{"name": name, **line(logs[k])} for k, name in GROUPS.items() if logs[k]],
            "bands": [{"from": b * 20, "to": b * 20 + 20, **line(xs)} for b, xs in sorted(bands.items())],
            "top": line(top) if top else None, "best": line(best) if best else None,
            "ready": line(ready) if ready else None,
            "tips": {"n": len(tips), "won": sum(x > 0 for x in tips), "profit": round(sum(tips), 2)} if tips else None}
