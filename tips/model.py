"""Goals model: turns results into match probabilities, and tests itself on the past.

Each club gets an attack and a defence rating from its results, recent games
counting most. Ratings are pulled towards the average for the club's division,
so a few odd results do not swing them far.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

HALF_LIFE = 240.0   # days for a result to lose half its weight
WINDOW = 365 * 3
RIDGE = 16.0        # strength of the pull towards the division average
MODEL_SHARE = 0.35  # the rest of each estimate comes from the bookmakers' average
GRID = 11
DIVS = ("E0", "E1", "E2", "E3")


class Ratings:
    def __init__(self, rows: list[dict], asof: dt.datetime, tiers: dict[str, str]):
        rows = [r for r in rows if r["ko"] < asof and (asof - r["ko"]).days <= WINDOW]
        self.n = len(rows)
        tier = {}
        for r in rows:
            tier[r["h"]] = tier[r["a"]] = r["lg"]
        tier.update(tiers)
        self.teams = {t: i for i, t in enumerate(sorted(tier))}
        self.tier = tier
        T, L = len(self.teams), len(DIVS)
        h = np.array([self.teams[r["h"]] for r in rows])
        a = np.array([self.teams[r["a"]] for r in rows])
        th = np.array([DIVS.index(tier[r["h"]]) for r in rows])
        ta = np.array([DIVS.index(tier[r["a"]]) for r in rows])
        age = np.array([(asof - r["ko"]).total_seconds() / 86400 for r in rows])
        w = 0.5 ** (age / HALF_LIFE)
        N = len(rows)
        X = np.zeros((2 * N, 2 + 2 * L + 2 * T))
        y = np.array([r["hg"] for r in rows] + [r["ag"] for r in rows], float)
        k = np.arange(N)
        X[:, 0] = 1
        X[k, 1] = 1
        A, D, TA, TD = 2, 2 + L, 2 + 2 * L, 2 + 2 * L + T
        X[k, A + th] = 1; X[k, D + ta] = -1; X[k, TA + h] = 1; X[k, TD + a] = -1
        X[N + k, A + ta] = 1; X[N + k, D + th] = -1; X[N + k, TA + a] = 1; X[N + k, TD + h] = -1
        W = np.concatenate([w, w])
        pen = np.full(X.shape[1], RIDGE)
        pen[0] = pen[1] = 1e-6
        pen[A:TA] = 1.0
        b = np.zeros(X.shape[1])
        b[0] = math.log(max(0.2, (W @ y) / W.sum()))
        for _ in range(12):
            mu = np.exp(np.clip(X @ b, -4, 3))
            g = X.T @ (W * (y - mu)) - pen * b
            H = (X * (W * mu)[:, None]).T @ X + np.diag(pen)
            step = np.linalg.solve(H, g)
            b += step
            if np.abs(step).max() < 1e-6:
                break
        self.mu0, self.home = b[0], b[1]
        tix = np.array([DIVS.index(tier[t]) for t in sorted(tier)])
        self.att = b[A + tix] + b[TA:TA + T]
        self.dfn = b[D + tix] + b[TD:TD + T]
        self.rho = self._rho(h, a, y[:N], y[N:], w)

    def _rho(self, h, a, hg, ag, w) -> float:
        lh = np.exp(self.mu0 + self.home + self.att[h] - self.dfn[a])
        la = np.exp(self.mu0 + self.att[a] - self.dfn[h])
        best, rho = -np.inf, 0.0
        for r in np.linspace(-0.15, 0.05, 21):
            t = np.ones(len(h))
            t = np.where((hg == 0) & (ag == 0), 1 - lh * la * r, t)
            t = np.where((hg == 0) & (ag == 1), 1 + lh * r, t)
            t = np.where((hg == 1) & (ag == 0), 1 + la * r, t)
            t = np.where((hg == 1) & (ag == 1), 1 - r, t)
            ll = float(w @ np.log(np.clip(t, 1e-6, None)))
            if ll > best:
                best, rho = ll, float(r)
        return rho

    def goals(self, home: str, away: str) -> tuple[float, float]:
        h, a = self.teams[home], self.teams[away]
        return (math.exp(self.mu0 + self.home + self.att[h] - self.dfn[a]),
                math.exp(self.mu0 + self.att[a] - self.dfn[h]))

    def predict(self, home: str, away: str) -> dict[str, float]:
        lh, la = self.goals(home, away)
        ph = np.array([math.exp(-lh) * lh**i / math.factorial(i) for i in range(GRID)])
        pa = np.array([math.exp(-la) * la**i / math.factorial(i) for i in range(GRID)])
        M = np.outer(ph, pa)
        M[0, 0] *= 1 - lh * la * self.rho
        M[0, 1] *= 1 + lh * self.rho
        M[1, 0] *= 1 + la * self.rho
        M[1, 1] *= 1 - self.rho
        M /= M.sum()
        i, j = np.indices(M.shape)
        tot = i + j
        return {"H": float(M[i > j].sum()), "D": float(M[i == j].sum()), "A": float(M[i < j].sum()),
                "O": float(M[tot > 2].sum()), "U": float(M[tot < 3].sum()),
                "O1": float(M[tot > 1].sum()), "O3": float(M[tot > 3].sum()),
                "B": float(M[(i > 0) & (j > 0)].sum())}


def fair(avg: dict) -> dict[str, float]:
    """Bookmakers' average odds with their margin taken out."""
    out = {}
    for group in (("H", "D", "A"), ("O", "U")):
        ps = [avg.get(s) for s in group]
        if all(p and p > 1 for p in ps):
            total = sum(1 / p for p in ps)
            out.update({s: 1 / p / total for s, p in zip(group, ps)})
    return out


def blend(model: dict[str, float], market: dict[str, float]) -> dict[str, float]:
    return {s: MODEL_SHARE * p + (1 - MODEL_SHARE) * market[s] if s in market else p
            for s, p in model.items()}


def generous(model_p: float, market_p: float, price: float) -> bool:
    """The one rule used both for live flags and for the test on past seasons."""
    both = MODEL_SHARE * model_p + (1 - MODEL_SHARE) * market_p
    return (1.3 <= price <= 5.0 and model_p * price >= 1.10 and both * price >= 1.02
            and abs(model_p - market_p) <= 0.15)


def backtest(rows: list[dict], now: dt.datetime, seasons: int = 2) -> dict:
    """Walk forward a week at a time, only ever using results already known."""
    latest = max(r["season"] for r in rows)
    test = [r for r in rows if r["season"] > latest - seasons and fair(r["avg"])]
    res = {"matches": 0, "flags": {"n": 0, "won": 0, "avg": 0.0, "max": 0.0, "sq": 0.0},
           "bands": {}, "loss": {"model": 0.0, "market": 0.0, "blend": 0.0}}
    weeks: dict[dt.date, list[dict]] = {}
    for r in test:
        d = r["ko"].date()
        weeks.setdefault(d - dt.timedelta(days=d.weekday()), []).append(r)
    for monday, games in sorted(weeks.items()):
        asof = dt.datetime.combine(monday, dt.time(0), dt.UTC)
        tiers = {t: g["lg"] for g in games for t in (g["h"], g["a"])}
        known = [r for r in rows if r["ko"] < asof]
        if len(known) < 1000:
            continue
        rt = Ratings(known, asof, tiers)
        for g in games:
            mp, mk = rt.predict(g["h"], g["a"]), fair(g["avg"])
            bl = blend(mp, mk)
            won = {"H": g["hg"] > g["ag"], "D": g["hg"] == g["ag"], "A": g["hg"] < g["ag"],
                   "O": g["hg"] + g["ag"] > 2, "U": g["hg"] + g["ag"] < 3}
            res["matches"] += 1
            actual = next(s for s in "HDA" if won[s])
            for name, p in (("model", mp), ("market", mk), ("blend", bl)):
                res["loss"][name] -= math.log(max(p[actual], 1e-9))
            for s in "HDAOU":
                if s not in mk:
                    continue
                if s != "D" and bl[s] >= 0.5:
                    band = f"{min(int(bl[s] * 10), 8) * 10}"
                    n, w_, p_, r_ = res["bands"].get(band, (0, 0, 0.0, 0.0))
                    res["bands"][band] = (n + 1, w_ + won[s], p_ + bl[s],
                                          r_ + (g["avg"][s] if won[s] else 0) - 1)
                if generous(mp[s], mk[s], g["avg"][s]):
                    f = res["flags"]
                    ret = (g["avg"][s] if won[s] else 0) - 1
                    f["n"] += 1
                    f["won"] += won[s]
                    f["avg"] += ret
                    f["sq"] += ret * ret
                    f["max"] += ((g["max"].get(s) or g["avg"][s]) if won[s] else 0) - 1
    n = max(res["matches"], 1)
    f = res["flags"]
    m = max(f["n"], 1)
    mean = f["avg"] / m
    return {
        "matches": res["matches"], "seasons": seasons, "run": now.date().isoformat(),
        "loss": {k: round(v / n, 4) for k, v in res["loss"].items()},
        "flags": {"n": f["n"], "won": f["won"], "roi": round(mean, 4), "roiBest": round(f["max"] / m, 4),
                  "se": round(math.sqrt(max(f["sq"] / m - mean**2, 0) / m), 4)},
        "bands": {k: {"n": v[0], "won": round(v[1] / v[0], 3), "said": round(v[2] / v[0], 3),
                      "roi": round(v[3] / v[0], 4)} for k, v in sorted(res["bands"].items())},
    }
