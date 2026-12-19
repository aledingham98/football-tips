"""Match statistics: turns results and shots into chances, and tests the tips on past seasons.

Each club gets an attack and a defence rating from its results, recent games counting most.
Goals are scarce and partly luck, so the ratings also use shots and shots on target. Ratings are
pulled towards the average for the club's division, so a few odd results do not swing them far.
Days of rest and each club's own home advantage are allowed for too.

A tip is a bet our statistics rate as likelier than its average market price implies.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

# These settings were chosen by tips/experiment.py on 2022-25 and then scored on 2025-26 onwards.
HALF_LIFE = 300.0   # days for a match to lose half its weight
WINDOW = 365 * 3
RIDGE = 6.0         # strength of the pull towards the division average
SHOT_MIX = 0.6      # 0 = rate teams on goals alone, 1 = on shots alone
REST = True         # allow for one side having had longer to recover
HOME_RIDGE = 60.0   # give each club its own home advantage, pulled this hard towards the usual one
SUMMER = 60.0       # extra days of ageing for results from before each summer break
FORM = 3.0          # extra weight for the latest results, halving every 30 days
EDGE, MAX_ODDS, MAX_GAP = 0.08, 4.5, 0.06
GRID = 11
_FACT = np.array([math.factorial(i) for i in range(GRID)], float)
_I, _J = np.indices((GRID, GRID))
DIVS = ("E0", "E1", "E2", "E3")


class Ratings:
    def __init__(self, rows: list[dict], asof: dt.datetime, tiers: dict[str, str], *,
                 mix: float = SHOT_MIX, half_life: float = HALF_LIFE, ridge: float = RIDGE,
                 rest: bool = REST, home_ridge: float | None = HOME_RIDGE,
                 summer: float = SUMMER, form: float = FORM, near: Ratings | None = None):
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
        if summer:
            age += summer * (_season(asof) - np.array([_season(r["ko"]) for r in rows]))
        w = 0.5 ** (age / half_life)
        if form:
            w *= 1 + form * 0.5 ** (age / 30)
        N = len(rows)
        X = np.zeros((2 * N, 3 + 2 * L + (3 if home_ridge else 2) * T))
        y = np.array([r["hg"] for r in rows] + [r["ag"] for r in rows], float)
        target = (1 - mix) * y + mix * shot_goals(rows, y) if mix else y
        k = np.arange(N)
        X[:, 0] = 1
        X[k, 1] = 1
        A, D, TA, TD, HT = 3, 3 + L, 3 + 2 * L, 3 + 2 * L + T, 3 + 2 * L + 2 * T
        X[k, A + th] = 1; X[k, D + ta] = -1; X[k, TA + h] = 1; X[k, TD + a] = -1
        X[N + k, A + ta] = 1; X[N + k, D + th] = -1; X[N + k, TA + a] = 1; X[N + k, TD + h] = -1
        # Rest and a club's own home advantage help one side exactly as much as they hurt the other.
        if rest:
            X[:N, 2] = [r.get("rest") or 0 for r in rows]
            X[N:, 2] = -X[:N, 2]
        if home_ridge:
            X[k, HT + h], X[N + k, HT + h] = 1, -1
        W = np.concatenate([w, w])
        pen = np.full(X.shape[1], ridge)
        pen[0] = pen[1] = 1e-6
        pen[2:TA] = 1.0
        if home_ridge:
            pen[HT:] = home_ridge
        b = np.zeros(X.shape[1])
        if near and near.teams == self.teams and len(near.b) == len(b):
            b = near.b.copy()  # last week's answer is close, so start from it
        else:
            b[0] = math.log(max(0.2, (W @ target) / W.sum()))
        for _ in range(12):
            mu = np.exp(np.clip(X @ b, -4, 3))
            g = X.T @ (W * (target - mu)) - pen * b
            H = (X * (W * mu)[:, None]).T @ X + np.diag(pen)
            step = np.linalg.solve(H, g)
            b += step
            if np.abs(step).max() < 1e-6:
                break
        self.b, self.mu0, self.home = b, b[0], b[1]
        tix = np.array([DIVS.index(tier[t]) for t in sorted(tier)])
        self.att = b[A + tix] + b[TA:TA + T]
        self.dfn = b[D + tix] + b[TD:TD + T]
        self.rest = b[2]
        self.own = b[HT:] if home_ridge else np.zeros(T)
        mu = np.exp(X @ b)
        self.rho = self._rho(mu[:N], mu[N:], y[:N], y[N:], w)

    @staticmethod
    def _rho(lh, la, hg, ag, w) -> float:
        best, rho = -np.inf, 0.0
        for r in np.linspace(-0.15, 0.05, 21):
            t = np.ones(len(lh))
            t = np.where((hg == 0) & (ag == 0), 1 - lh * la * r, t)
            t = np.where((hg == 0) & (ag == 1), 1 + lh * r, t)
            t = np.where((hg == 1) & (ag == 0), 1 + la * r, t)
            t = np.where((hg == 1) & (ag == 1), 1 - r, t)
            ll = float(w @ np.log(np.clip(t, 1e-6, None)))
            if ll > best:
                best, rho = ll, float(r)
        return rho

    def goals(self, home: str, away: str, rest: float = 0.0) -> tuple[float, float]:
        """Expected goals for each side; ``rest`` is the home side's extra days of recovery."""
        h, a = self.teams[home], self.teams[away]
        lift = self.own[h] + self.rest * rest
        return (math.exp(self.mu0 + self.home + self.att[h] - self.dfn[a] + lift),
                math.exp(self.mu0 + self.att[a] - self.dfn[h] - lift))

    def predict(self, home: str, away: str, rest: float = 0.0) -> dict[str, float]:
        return markets(*self.goals(home, away, rest), self.rho)


def _season(when: dt.datetime) -> int:
    return when.year if when.month >= 7 else when.year - 1


def mark_rest(games: list[dict]) -> None:
    """Note how many more days the home side has had since its last league match.

    Between 2 and 8 days: beyond a week, extra rest is not expected to matter. Cup and European
    matches are not in the data.
    """
    last: dict[str, dt.datetime] = {}
    for g in sorted(games, key=lambda g: g["ko"]):
        days = [min(max((g["ko"] - last[t]).total_seconds() / 86400, 2), 8) if t in last else 8
                for t in (g["h"], g["a"])]
        g["rest"] = round(days[0] - days[1], 2)
        last[g["h"]] = last[g["a"]] = g["ko"]


def shot_goals(rows: list[dict], goals: np.ndarray) -> np.ndarray:
    """What each side's shots were worth in goals, or its actual goals if shots are not recorded."""
    on = np.array([r.get("hst") for r in rows] + [r.get("ast") for r in rows], float)
    every = np.array([r.get("hs") for r in rows] + [r.get("as") for r in rows], float)
    ok = np.isfinite(on) & np.isfinite(every)
    if ok.sum() < 200:
        return goals
    S = np.column_stack([on[ok], np.maximum(every[ok] - on[ok], 0)])
    worth = np.clip(np.linalg.lstsq(S, goals[ok], rcond=None)[0], 0, None)  # goals per shot of each kind
    out = goals.copy()
    out[ok] = np.clip(S @ worth, 0.05, None)
    return out


def markets(lh: float, la: float, rho: float = 0.0) -> dict[str, float]:
    """Chances of each bet when the sides are expected to score ``lh`` and ``la``."""
    k = np.arange(GRID)
    M = np.outer(math.exp(-lh) * lh**k / _FACT, math.exp(-la) * la**k / _FACT)
    M[0, 0] *= 1 - lh * la * rho
    M[0, 1] *= 1 + lh * rho
    M[1, 0] *= 1 + la * rho
    M[1, 1] *= 1 - rho
    M /= M.sum()
    tot = _I + _J
    return {"H": float(M[_I > _J].sum()), "D": float(M[_I == _J].sum()), "A": float(M[_I < _J].sum()),
            "O": float(M[tot > 2].sum()), "U": float(M[tot < 3].sum()),
            "O1": float(M[tot > 1].sum()), "O3": float(M[tot > 3].sum()),
            "B": float(M[(_I > 0) & (_J > 0)].sum())}


def fair(avg: dict) -> dict[str, float]:
    """The bookmakers' average odds with their margin taken out.

    Long shots carry more of the margin than favourites do, so each chance is raised to whatever
    power makes the group add up to one, rather than all being scaled down alike.
    """
    out = {}
    for group in (("H", "D", "A"), ("O", "U")):
        odds = [avg.get(s) for s in group]
        if all(o and o > 1 for o in odds):
            lo, hi = 0.5, 2.0
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if sum(o**-mid for o in odds) > 1 else (lo, mid)
            total = sum(o**-lo for o in odds)
            out.update({s: o**-lo / total for s, o in zip(group, odds)})
    return out


def implied_goals(mk: dict[str, float], start: tuple[float, float], rho: float) -> tuple[float, float]:
    """The expected goals that would produce the market's own result and over/under chances."""
    if not {"H", "A", "O"} <= mk.keys():
        return start
    x = np.log(start)
    want = np.array([mk["H"] - mk["A"], mk["O"]])

    def got(v):
        m = markets(math.exp(v[0]), math.exp(v[1]), rho)
        return np.array([m["H"] - m["A"], m["O"]])

    for _ in range(8):
        now = got(x)
        if np.abs(now - want).max() < 1e-4:
            break
        J = np.column_stack([(got(x + d) - now) / 1e-4 for d in (np.array([1e-4, 0]), np.array([0, 1e-4]))])
        try:
            x = np.clip(x + np.clip(np.linalg.solve(J, want - now), -0.5, 0.5), -2.5, 1.8)
        except np.linalg.LinAlgError:
            return start
    return math.exp(x[0]), math.exp(x[1])


def market_view(avg: dict, rt: Ratings, home: str, away: str) -> dict[str, float]:
    """The chance the average price implies for every bet, including ones without a listed price."""
    mk = fair(avg)
    if not {"H", "A", "O"} <= mk.keys():
        return mk
    return {**markets(*implied_goals(mk, rt.goals(home, away), rt.rho), rt.rho), **mk}


def is_tip(ours: float, market: float, price: float, edge: float = EDGE, max_odds: float = MAX_ODDS,
           max_gap: float = MAX_GAP) -> bool:
    """Our statistics say this pays more than it should at the average price.

    A very big gap usually means the prices know something we do not, such as an injury, so it
    is not trusted.
    """
    return price <= max_odds and ours * price >= 1 + edge and ours - market <= max_gap


class Tally:
    def __init__(self):
        self.n = self.won = 0
        self.ret = self.sq = self.said = 0.0

    def add(self, price: float, won: bool, p: float) -> None:
        r = (price if won else 0) - 1
        self.n += 1
        self.won += won
        self.ret += r
        self.sq += r * r
        self.said += p

    def out(self) -> dict:
        n = max(self.n, 1)
        mean = self.ret / n
        return {"n": self.n, "won": self.won, "said": round(self.said / n, 4), "roi": round(mean, 4),
                "se": round(math.sqrt(max(self.sq / n - mean**2, 0) / n), 4)}


def walk(rows: list[dict], seasons: set[int], **settings):
    """Yield (match, our chances, the market's chances), week by week, using only earlier results."""
    mark_rest(rows)
    weeks: dict[dt.date, list[dict]] = {}
    for r in rows:
        if r["season"] in seasons and len(fair(r["avg"])) >= 3:
            d = r["ko"].date()
            weeks.setdefault(d - dt.timedelta(days=d.weekday()), []).append(r)
    rt = None
    for monday, games in sorted(weeks.items()):
        asof = dt.datetime.combine(monday, dt.time(0), dt.UTC)
        if sum(r["ko"] < asof for r in rows) < 1000:
            continue
        rt = Ratings(rows, asof, {t: g["lg"] for g in games for t in (g["h"], g["a"])}, near=rt, **settings)
        for g in games:
            yield g, rt.predict(g["h"], g["a"], g["rest"]), fair(g["avg"])


def outcome(g: dict) -> dict[str, bool]:
    h, a = g["hg"], g["ag"]
    return {"H": h > a, "D": h == a, "A": h < a, "O": h + a > 2, "U": h + a < 3}


VERSION = 4  # raise this when the test changes, so a saved result is not reused


def backtest(rows: list[dict], now: dt.datetime, seasons: int = 2) -> dict:
    """How the current settings would have done over the latest seasons, at average prices."""
    latest = max(r["season"] for r in rows)
    tips, likely = Tally(), Tally()
    loss, n = {"ours": 0.0, "market": 0.0}, 0
    hits: dict[str, dict] = {}
    bands: dict[int, list] = {}

    def hit(name, bets, won, ours, mk):
        x = hits.setdefault(name, {"n": 0, "ours": 0, "market": 0})
        x["n"] += 1
        x["ours"] += won[max(bets, key=lambda s: ours[s])]
        x["market"] += won[max(bets, key=lambda s: mk[s])]

    for g, ours, mk in walk(rows, set(range(latest - seasons + 1, latest + 1))):
        won = outcome(g)
        n += 1
        actual = next(s for s in "HDA" if won[s])
        loss["ours"] -= math.log(ours[actual])
        loss["market"] -= math.log(mk[actual])
        for s in mk:
            if is_tip(ours[s], mk[s], g["avg"][s]):
                tips.add(g["avg"][s], won[s], ours[s])
        for name in ("result", g["lg"]):
            hit(name, "HDA", won, ours, mk)
        if "O" in mk:
            hit("goals", "OU", won, ours, mk)
        for s in mk:
            band = bands.setdefault(min(int(ours[s] * 10) * 10, 70), [0, 0.0, 0])
            band[0] += 1
            band[1] += ours[s]
            band[2] += won[s]
        top = max((s for s in "HAOU" if s in mk), key=lambda s: ours[s])
        if ours[top] >= 0.5:
            likely.add(g["avg"][top], won[top], ours[top])
    return {"v": VERSION, "run": now.date().isoformat(), "matches": n, "seasons": seasons,
            "loss": {k: round(v / max(n, 1), 4) for k, v in loss.items()}, "tips": tips.out(), "likely": likely.out(),
            "hits": {k: {"n": x["n"], "ours": round(x["ours"] / x["n"], 4), "market": round(x["market"] / x["n"], 4)}
                     for k, x in hits.items()},
            "bands": [{"from": b, "n": x[0], "said": round(x[1] / x[0], 4), "did": round(x[2] / x[0], 4)}
                      for b, x in sorted(bands.items()) if x[0] >= 30]}
