"""Made-up results and prices, for trying the app without contacting any betting site."""

from __future__ import annotations

import datetime as dt
import math
import random

EFL = {
    "E1": "Ashford Barton Calder Dunmere Eastham Farley Granton Harwick Ilston Jarrold Kelby Larkhill "
          "Marlow Norwood Oakham Penrith Quorn Radley Selby Thorne Upton Verwood Wexcombe Yarmley",
    "E2": "Abbots Bexley Corby Denton Elstow Fenwick Garston Hadley Inkber Jedburn Keswick Lydd "
          "Malden Nairn Orford Pinner Quarley Rothby Saltash Tarrant Ulver Wadham Yateley Zeal",
    "E3": "Alder Birch Cedar Downs Elm Firth Gorse Heath Ivybridge Juniper Knoll Linden "
          "Maple Nettle Oakley Poplar Quay Rowan Sedge Thistle Umber Vale Willow Yew",
}


def _pois(rng: random.Random, mu: float) -> int:
    n, p, stop = 0, rng.random(), math.exp(-mu)
    while p > stop:
        n, p = n + 1, p * rng.random()
    return n


def _prices(rng: random.Random, lh: float, la: float) -> dict[str, float]:
    ph = [math.exp(-lh) * lh**i / math.factorial(i) for i in range(10)]
    pa = [math.exp(-la) * la**i / math.factorial(i) for i in range(10)]
    g = [(i, j, ph[i] * pa[j]) for i in range(10) for j in range(10)]
    p = {"H": sum(x for i, j, x in g if i > j), "D": sum(x for i, j, x in g if i == j),
         "A": sum(x for i, j, x in g if i < j), "O": sum(x for i, j, x in g if i + j > 2)}
    p["U"] = 1 - p["O"]
    return {s: round(max(1.02, 1 / (min(0.97, v * rng.uniform(0.96, 1.04)) * 1.055)), 2) for s, v in p.items()}


def fake_results(now: dt.datetime, season: int, sched: list[dict], ms: list[dict]):
    rng = random.Random(7)
    top = sorted({m["h"] for m in sched}) or [f"Club {i}" for i in range(20)]
    clubs = {"E0": top, **{k: v.split() for k, v in EFL.items()}}
    power = {t: (rng.gauss(0, 0.25), rng.gauss(0, 0.2)) for ts in clubs.values() for t in ts}

    def row(lg, ko, h, a, y, played):
        lh = math.exp(0.35 + power[h][0] - power[a][1])
        la = math.exp(0.12 + power[a][0] - power[h][1])
        avg = _prices(rng, lh, la)
        hg, ag = (_pois(rng, lh), _pois(rng, la)) if played else (None, None)
        hst, ast = _pois(rng, lh / 0.3), _pois(rng, la / 0.3)
        return {"lg": lg, "ko": ko, "h": h, "a": a, "season": y, "ref": "",
                "hg": hg, "ag": ag, "hst": hst, "ast": ast,
                "hc": _pois(rng, 5.3), "ac": _pois(rng, 4.6), "hk": _pois(rng, 1.9), "ak": _pois(rng, 2.1),
                "hs": hst + _pois(rng, 7), "as": ast + _pois(rng, 7), "avg": avg, "max": {s: round(p * 1.05, 2) for s, p in avg.items()}}

    played, coming = [], []
    for y in range(season - 3, season + 1):
        for lg, ts in clubs.items():
            if lg == "E0" and y == season:
                continue  # real Premier League results are used for this season
            pairs = [(h, a) for h in ts for a in ts if h != a]
            rng.shuffle(pairs)
            start = dt.datetime(y, 8, 10, 14, tzinfo=dt.UTC)
            for i, (h, a) in enumerate(pairs):
                ko = start + dt.timedelta(days=7 * (i // (len(ts) // 2)) * 0.9 // 1)
                if ko < now:
                    played.append(row(lg, ko, h, a, y, True))
    for lg in ("E1", "E2", "E3"):
        ts = clubs[lg][:]
        rng.shuffle(ts)
        for i in range(0, len(ts), 2):
            ko = (now + dt.timedelta(days=1 + (i % 3))).replace(hour=15, minute=0, second=0, microsecond=0)
            coming.append(row(lg, ko, ts[i], ts[i + 1], season, False))
    for m in sched:
        if m["period"] == "PreMatch" and now < m["ko"] < now + dt.timedelta(days=10):
            coming.append(row("E0", m["ko"], m["h"], m["a"], season, False))
    played.sort(key=lambda r: r["ko"])
    return played, coming


def fake_odds(now: dt.datetime, coming: list[dict]) -> list[dict]:
    rng = random.Random(11)
    out = []
    for r in coming:
        if r["lg"] == "E3":
            continue  # shows how matches look with daily averages only
        odds = {s: {"avg": p, "best": round(p * 1.06, 2), "book": "Demo Bookmaker", "n": 14,
                    "sky": round(p * rng.uniform(0.95, 1.06), 2)} for s, p in r["avg"].items()}
        out.append({"lg": r["lg"], "ko": r["ko"].isoformat(), "h": r["h"], "a": r["a"],
                    "odds": odds, "fetched": now.isoformat(timespec="seconds")})
    return out
