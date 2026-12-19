"""The chance of several picks in one match all landing.

Picks in a bet builder are linked. A side on top has more shots, wins more corners, keeps the other
keeper busy and is likelier to win, so multiplying the separate chances gets the answer wrong.
Instead the match is played out thousands of times: both sides' totals move together the way they
have in real matches, and each shot, foul and card is then handed to a player. The app does the same
sums on the phone for whatever picks are tapped (``playOut`` in app.js), so keep the two in step.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

STATS = ("goals", "sot", "shots", "corners", "cards", "fouls")
TEAM_BETS = {"corners": "corners", "cards": "cards", "tshots": "shots", "tsot": "sot", "saves": "saves", "most": "corners"}
GAMES = 20_000
TOP = 60
_ND = NormalDist()
# How often a starter is booked after 0, 1, 2... fouls, in 1,140 matches of open data.
BOOKED = np.array([.03, .192, .296, .369, .425, .487, .519])


def chances_up_to(mean: float, spread: float) -> np.ndarray:
    """Chance of k or fewer, for k = 0..TOP-1. ``spread`` is variance / mean."""
    k = np.arange(1, TOP)
    if mean <= 0:
        return np.ones(TOP)
    if spread <= 1.02:
        first, steps = math.exp(-mean), mean / k
    else:
        r = mean / (spread - 1)
        first, steps = (1 / spread) ** r, (k - 1 + r) / k * (1 - 1 / spread)
    return np.minimum(1.0, np.cumsum(first * np.concatenate(([1.0], np.cumprod(steps)))))


def cuts(mean: float, spread: float) -> np.ndarray:
    """Points on a bell curve at which the count goes up by one."""
    return np.array([_ND.inv_cdf(min(max(c, 1e-9), 1 - 1e-9)) for c in chances_up_to(mean, spread)])


def _grip(mean: float, spread: float) -> float:
    """How closely a count follows the bell curve behind it (1 = exactly)."""
    return float(np.exp(-cuts(mean, spread) ** 2 / 2).sum() / math.sqrt(2 * math.pi) / math.sqrt(mean * spread))


def booked_usually(fouls: float) -> float:
    """The average of BOOKED for a player who gives away this many fouls a game."""
    c = chances_up_to(fouls, 1.0)[:len(BOOKED) - 1]
    return float(np.diff(np.concatenate(([0.0], c, [1.0]))) @ BOOKED)


def count(m: dict, v: str, s: str) -> int:
    """One side's total of something in a real match."""
    if s == "goals":
        return m["hg" if v == "home" else "ag"]
    if s == "saves" and s not in m[v]:  # near enough until the real figure has been fetched
        return max(0, m["away" if v == "home" else "home"]["sot"] - m["ag" if v == "home" else "hg"])
    return m[v][s]


def landed(m: dict, key: str) -> bool:
    """Did a team pick win in a real match?"""
    k, who, x = key.split("|")
    h, a = count(m, "home", TEAM_BETS[k]), count(m, "away", TEAM_BETS[k])
    if k == "most":
        return {"h": h > a, "a": a > h, "d": h == a}[who]
    return {"t": h + a, "h": h, "a": a}[who] >= int(x)


def learn(ms: list[dict], expect) -> dict:
    """How the totals move together, from real matches, once each side's strength is allowed for.

    ``expect(m)`` gives our expected totals for a match as {stat: (home, away)}.
    """
    n = len(STATS)
    mu = np.array([[[e[s][i] for s in STATS] for i in (0, 1)] for e in map(expect, ms)], float)
    got = np.array([[[count(m, v, s) for s in STATS] for v in ("home", "away")] for m in ms], float)
    spread = np.maximum(1.0, ((got - mu) ** 2 / mu).mean(axis=(0, 1)))
    z = (got - mu) / np.sqrt(mu * spread)
    own = (z[:, 0].T @ z[:, 0] + z[:, 1].T @ z[:, 1]) / (2 * len(ms))
    other = z[:, 0].T @ z[:, 1] / len(ms)
    other = (other + other.T) / 2
    grip = np.array([_grip(m, d) for m, d in zip(mu.mean(axis=(0, 1)), spread)])
    c = np.block([[own, other], [other, own]]) / np.outer(np.tile(grip, 2), np.tile(grip, 2))
    np.fill_diagonal(c, 1.0)
    vals, vecs = np.linalg.eigh(np.clip(c, -0.95, 0.95) + 0.05 * np.eye(2 * n) * (np.abs(c) >= 1))
    c = vecs @ np.diag(np.maximum(vals, 0.02)) @ vecs.T
    d = np.sqrt(np.diag(c))
    low = np.linalg.cholesky(c / np.outer(d, d))
    return {"spread": [round(float(x), 3) for x in spread], "low": [[round(float(x), 4) for x in row] for row in low]}


class Match:
    """One match played out many times. ``means`` is {stat: (home, away)}."""

    def __init__(self, means: dict, link: dict, games: int = GAMES, seed: int = 1):
        self.rng = np.random.default_rng(seed)
        z = self.rng.standard_normal((games, 2 * len(STATS))) @ np.array(link["low"]).T
        self.n = {}
        for i, who in enumerate("ha"):
            for j, s in enumerate(STATS):
                self.n[who, s] = np.searchsorted(cuts(means[s][i], link["spread"][j]), z[:, i * len(STATS) + j])
        for who, opp in ("ha", "ah"):
            # Saves are the other side's shots on target that did not go in.
            self.n[who, "saves"] = np.maximum(0, self.n[opp, "sot"] - self.n[opp, "goals"])
            self.n[who, "fouled"] = self.n[opp, "fouls"]
        self.players: dict = {}

    def share_out(self, who: str, players: dict[str, dict]) -> None:
        """Hand one side's shots, fouls and cards to its players, given {id: {stat: mean}}."""
        n, ids = self.n, list(players)
        g, saved = n[who, "goals"], np.maximum(0, n[who, "sot"] - n[who, "goals"])
        off = np.maximum(0, n[who, "shots"] - g - saved)
        mu = {k: np.array([players[i].get(k, 0.0) for i in ids]) for k in ("goals", "sot", "shots", "fouls", "fouled", "yel")}
        a = self._hand(g, mu["goals"])
        b = a + self._hand(saved, np.maximum(0, mu["sot"] - mu["goals"]))
        c = b + self._hand(off, np.maximum(0, mu["shots"] - mu["sot"]))
        f = self._hand(n[who, "fouls"], mu["fouls"])
        tilt = BOOKED[np.minimum(f, len(BOOKED) - 1)] / np.array([booked_usually(x) for x in mu["fouls"]])
        y = self._hand(n[who, "cards"], mu["yel"], tilt)
        w = self._hand(n[who, "fouled"], mu["fouled"])
        for j, i in enumerate(ids):
            self.players[i] = {"goals": a[:, j], "sot": b[:, j], "shots": c[:, j], "fouls": f[:, j],
                               "yel": y[:, j], "fouled": w[:, j]}

    def _hand(self, total: np.ndarray, mu: np.ndarray, tilt: np.ndarray | None = None) -> np.ndarray:
        share = np.broadcast_to(mu / max(total.mean(), 1e-9), (len(total), len(mu)))
        ends = np.cumsum(share if tilt is None else share * tilt, axis=1)
        ends = ends / np.maximum(1.0, ends[:, -1:]) if len(mu) else ends
        out = np.zeros((len(total), len(mu)), int)
        for k in range(int(total.max(initial=0))):  # one shot, foul or card at a time
            live = total > k
            u = self.rng.random(len(total))
            taker = (u[:, None] >= ends).sum(axis=1)
            hit = live & (taker < len(mu))
            out[np.nonzero(hit)[0], taker[hit]] += 1
        return out

    def lands(self, key: str) -> np.ndarray:
        """Which of the played-out matches a pick wins in."""
        k, who, x = key.split("|")
        h, a = self.n["h", "goals"], self.n["a", "goals"]
        if k == "res":
            return {"H": h > a, "D": h == a, "A": h < a, "HD": h >= a, "DA": h <= a, "O1": h + a > 1, "O": h + a > 2,
                    "O3": h + a > 3, "U": h + a < 3, "B": (h > 0) & (a > 0)}[who]
        if k in TEAM_BETS:
            h, a = self.n["h", TEAM_BETS[k]], self.n["a", TEAM_BETS[k]]
            if k == "most":
                return {"h": h > a, "a": a > h, "d": h == a}[who]
            return {"t": h + a, "h": h, "a": a}[who] >= int(x)
        return self.players[who][k] >= int(x)


def all_land(ps: list[float], hits: list[np.ndarray]) -> float:
    """Chance of every pick landing: the separate chances, times how much they help each other."""
    if len(ps) < 2:
        return ps[0] if ps else 1.0
    alone = math.prod(max(float(x.mean()), 1e-9) for x in hits)
    return min(*ps, math.prod(ps) * float(np.logical_and.reduce(hits).mean()) / alone)
