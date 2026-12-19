"""Plays recent matches back as if the app had been recording them. The shot counts are made up."""

from __future__ import annotations

import datetime as dt
import random
import shutil
from pathlib import Path

from tips import history


def made_up_totals(ms: list[dict], season: int) -> dict[str, dict]:
    """Season totals as the feed would give them after ``ms``, from made-up counts per game."""
    out: dict[str, dict] = {}
    for m in ms:
        if m["season"] != season:
            continue
        for v, team in (("home", m["h"]), ("away", m["a"])):
            for pid in [*m[v]["pos"], *m[v]["subs"]]:
                x = out.setdefault(pid, {"team": team, "apps": 0, **dict.fromkeys(history.COUNTS, 0)})
                x["apps"] += 1
                for k, n in game_stats(pid, m["id"]).items():
                    x[k] += n
    return out


def game_stats(pid: str, mid: str) -> dict[str, int]:
    rng = random.Random(f"{pid}-{mid}")
    shots = rng.choice([0, 0, 1, 1, 2, 3])
    return {**dict.fromkeys(history.COUNTS, 0), "mins": 90, "shots": shots, "sot": rng.randint(0, shots),
            "fouls": rng.choice([0, 1, 1, 2]), "fouled": rng.choice([0, 1, 1, 3])}


def replay(ms: list[dict], season: int, root: Path, days: int = 45) -> list[dict]:
    if not ms:
        return []
    shutil.rmtree(root, ignore_errors=True)
    end = dt.datetime.fromisoformat(ms[-1]["ko"])
    games: list[dict] = []
    for d in range(days, -1, -1):
        cut = (end - dt.timedelta(days=d)).isoformat()
        past = [m for m in ms if m["ko"] <= cut]
        games = history.record_players(made_up_totals(past, season), past, season, set(), root)
    return games
