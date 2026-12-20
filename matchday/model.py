"""Team ratings and match probabilities.

Every team gets an attack and a defence rating. Expected goals for a match are

    home: exp(mu + home_adv[div] + attack[home] - defence[away])
    away: exp(mu + attack[away] - defence[home])

Ratings come from a weighted Poisson fit over recent matches in all four EFL
divisions, the Premier League and the National League together, so a promoted
team keeps a rating that is comparable with its new division. Recent games
count more (exponential decay with `half_life` days). Goals are blended with a
shots-on-target estimate because goals alone carry a lot of luck.

Goals become scorelines with a Poisson grid plus the Dixon-Coles correction,
which adds probability to 0-0 and 1-1 (the plain grid underrates low draws).
The same fit, without the blend, gives expected corners, cards and fouls.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import nbinom, poisson

from .data import LEAGUES


@dataclass
class Params:
    half_life: float = 240.0      # days for a match's weight to halve
    shots_weight: float = 0.4     # share of each team's "goals" taken from shots on target
    ridge: float = 1.0            # pulls thin-data teams towards average
    window_days: int = 760        # how far back to look
    draw_fit: bool = True         # estimate the Dixon-Coles low-score correction


@dataclass
class CountFit:
    """Attack/defence fit for one count: goals, corners, cards or fouls."""
    teams: dict[str, int]
    mu: float
    home: dict[str, float]
    att: np.ndarray
    dfn: np.ndarray
    team_div: dict[str, str]
    fallback: dict[str, tuple[float, float]] = field(default_factory=dict)
    size: dict[str, float] = field(default_factory=dict)  # negative binomial size per division

    def _rating(self, team: str, div: str) -> tuple[float, float]:
        i = self.teams.get(team)
        if i is not None:
            return self.att[i], self.dfn[i]
        return self.fallback.get(div, (0.0, 0.0))

    def means(self, home: str, away: str, div: str) -> tuple[float, float]:
        ah, dh = self._rating(home, div)
        aa, da = self._rating(away, div)
        hadv = self.home[div] if div in self.home else float(np.mean(list(self.home.values())))
        return float(np.exp(self.mu + hadv + ah - da)), float(np.exp(self.mu + aa - dh))

    def means_known(self, homes, aways, divs) -> np.ndarray:
        """Vectorised means for teams and divisions that were in the fit."""
        hi = np.array([self.teams[t] for t in homes])
        ai = np.array([self.teams[t] for t in aways])
        hadv = np.array([self.home[d] for d in divs])
        return np.column_stack([np.exp(self.mu + hadv + self.att[hi] - self.dfn[ai]),
                                np.exp(self.mu + self.att[ai] - self.dfn[hi])])

    def known(self, team: str) -> bool:
        return team in self.teams

    def p_over(self, mean: float, line: float, div: str) -> float:
        k = int(np.floor(line))
        size = self.size.get(div, np.inf)
        if not np.isfinite(size):
            return float(poisson.sf(k, mean))
        return float(nbinom.sf(k, size, size / (size + mean)))


def _solve(hi, ai, di, yh, ya, w, nt, nd, ridge, x0=None) -> np.ndarray:
    def f(x):
        mu, hm = x[0], x[1:1 + nd]
        att, dfn = x[1 + nd:1 + nd + nt], x[1 + nd + nt:]
        eh = mu + hm[di] + att[hi] - dfn[ai]
        ea = mu + att[ai] - dfn[hi]
        lh, la = np.exp(eh), np.exp(ea)
        nll = -np.sum(w * (yh * eh - lh + ya * ea - la)) + ridge * (att @ att + dfn @ dfn)
        rh, ra = w * (yh - lh), w * (ya - la)
        g = np.empty_like(x)
        g[0] = -(rh.sum() + ra.sum())
        g[1:1 + nd] = -np.bincount(di, rh, nd)
        g[1 + nd:1 + nd + nt] = -(np.bincount(hi, rh, nt) + np.bincount(ai, ra, nt)) + 2 * ridge * att
        g[1 + nd + nt:] = np.bincount(ai, rh, nt) + np.bincount(hi, ra, nt) + 2 * ridge * dfn
        return nll, g

    if x0 is None or len(x0) != 1 + nd + 2 * nt:
        x0 = np.zeros(1 + nd + 2 * nt)
        x0[0] = np.log(max(np.average(np.r_[yh, ya], weights=np.r_[w, w]), 1e-3))
    return minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x


def fit_counts(win: pd.DataFrame, yh: np.ndarray, ya: np.ndarray, w: np.ndarray,
               ridge: float, prev: CountFit | None = None, dispersion: bool = False) -> CountFit:
    teams = sorted(set(win["home"]) | set(win["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    divs = sorted(win["div"].unique())
    didx = {d: i for i, d in enumerate(divs)}
    hi = win["home"].map(idx).to_numpy()
    ai = win["away"].map(idx).to_numpy()
    di = win["div"].map(didx).to_numpy()
    nt, nd = len(teams), len(divs)

    x0 = None
    if prev is not None:  # warm start from the last fit
        x0 = np.zeros(1 + nd + 2 * nt)
        x0[0] = prev.mu
        for d, j in didx.items():
            x0[1 + j] = prev.home.get(d, 0.0)
        for t, j in idx.items():
            if t in prev.teams:
                x0[1 + nd + j] = prev.att[prev.teams[t]]
                x0[1 + nd + nt + j] = prev.dfn[prev.teams[t]]
    x = _solve(hi, ai, di, yh, ya, w, nt, nd, ridge, x0)
    att, dfn = x[1 + nd:1 + nd + nt], x[1 + nd + nt:]

    # Each team's latest division, and a fallback rating for teams never seen.
    last = pd.concat([win[["date", "home", "div"]].rename(columns={"home": "team"}),
                      win[["date", "away", "div"]].rename(columns={"away": "team"})])
    team_div = last.sort_values("date").groupby("team")["div"].last().to_dict()
    fallback = {}
    for d in divs:
        members = [idx[t] for t, dd in team_div.items() if dd == d]
        if members:
            fallback[d] = (float(np.quantile(att[members], 0.2)), float(np.quantile(dfn[members], 0.2)))

    fit = CountFit(idx, float(x[0]), {d: float(x[1 + j]) for d, j in didx.items()}, att, dfn, team_div, fallback)
    if dispersion:  # extra spread in match totals beyond Poisson (corners and cards have plenty)
        eh = fit.mu + x[1:1 + nd][di] + att[hi] - dfn[ai]
        ea = fit.mu + att[ai] - dfn[hi]
        mean = np.exp(eh) + np.exp(ea)
        tot = yh + ya
        for d, j in didx.items():
            m = di == j
            ww = w[m]
            excess = np.average((tot[m] - mean[m]) ** 2, weights=ww) - np.average(mean[m], weights=ww)
            fit.size[d] = float(np.average(mean[m] ** 2, weights=ww) / excess) if excess > 1e-9 else np.inf
    return fit


def _window(results: pd.DataFrame, as_of: pd.Timestamp, p: Params) -> tuple[pd.DataFrame, np.ndarray]:
    win = results[(results["date"] < as_of) & (results["date"] >= as_of - pd.Timedelta(days=p.window_days))]
    days = (as_of - win["date"]).dt.days.to_numpy(dtype=float)
    return win, 0.5 ** (days / p.half_life)


def tau(hg, ag, lh, la, rho):
    t = np.ones_like(lh, dtype=float)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    t = np.where((hg == 1) & (ag == 1), 1 - rho, t)
    return np.clip(t, 1e-9, None)


def score_matrix(lh: float, la: float, rho: float = 0.0, n: int = 10) -> np.ndarray:
    """Probability of every scoreline up to n-n; rows are home goals."""
    g = np.arange(n + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m[0, 0] *= 1 - lh * la * rho
    m[0, 1] *= 1 + lh * rho
    m[1, 0] *= 1 + la * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


def hda(m: np.ndarray) -> np.ndarray:
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


@dataclass
class GoalModel:
    fit: CountFit
    rho: dict[str, float]
    sot_rate: dict[str, float]
    as_of: pd.Timestamp
    params: Params

    def predict(self, home: str, away: str, div: str) -> dict:
        lh, la = self.fit.means(home, away, div)
        m = score_matrix(lh, la, self.rho.get(div, 0.0))
        return {"lam": (lh, la), "p": hda(m), "matrix": m}


def fit_goals(results: pd.DataFrame, as_of: pd.Timestamp, p: Params = Params(),
              prev: GoalModel | None = None) -> GoalModel:
    win, w = _window(results, as_of, p)
    if len(win) < 50:
        raise ValueError(f"only {len(win)} matches before {as_of.date()}; download earlier seasons")
    # Goals per shot on target, by division, turns shots into a goals estimate.
    has = win["hst"].notna() & win["ast"].notna()
    rate = {}
    for d, g in win[has].groupby("div"):
        sot = g["hst"].sum() + g["ast"].sum()
        if sot > 0:
            rate[d] = float((g["hg"].sum() + g["ag"].sum()) / sot)
    k = win["div"].map(rate).to_numpy(dtype=float)
    use = has.to_numpy() & np.isfinite(k)
    s = np.where(use, p.shots_weight, 0.0)
    hg, ag = win["hg"].to_numpy(float), win["ag"].to_numpy(float)
    yh = (1 - s) * hg + s * np.where(use, k * win["hst"].fillna(0).to_numpy(float), 0)
    ya = (1 - s) * ag + s * np.where(use, k * win["ast"].fillna(0).to_numpy(float), 0)

    fit = fit_counts(win, yh, ya, w, p.ridge, prev.fit if prev else None)

    rho = {}
    if p.draw_fit:
        lam = fit.means_known(win["home"], win["away"], win["div"])
        for d in LEAGUES:
            m = (win["div"] == d).to_numpy()
            if m.sum() < 100:
                continue
            args = (hg[m], ag[m], lam[m, 0], lam[m, 1])
            res = minimize_scalar(lambda r: -np.sum(w[m] * np.log(tau(*args, r))),
                                  bounds=(-0.3, 0.3), method="bounded")
            rho[d] = float(res.x)
    return GoalModel(fit, rho, rate, as_of, p)


@dataclass
class StatModels:
    """Expected corners, cards (yellow + red) and fouls per team."""
    fits: dict[str, CountFit]

    def predict(self, home: str, away: str, div: str, lines: dict[str, list[float]]) -> dict:
        out = {}
        for name, fit in self.fits.items():
            if div not in fit.home:
                continue
            mh, ma = fit.means(home, away, div)
            out[name] = {"exp": [round(mh, 2), round(ma, 2)],
                         "over": {str(x): round(fit.p_over(mh + ma, x, div), 3) for x in lines.get(name, [])},
                         "known": fit.known(home) and fit.known(away)}
        return out


STAT_COLS = {"corners": ("hc", "ac"), "cards": (("hy", "hr"), ("ay", "ar")), "fouls": ("hf", "af")}


def fit_stats(results: pd.DataFrame, as_of: pd.Timestamp, p: Params = Params()) -> StatModels:
    win, w = _window(results[results["div"].isin(LEAGUES)], as_of, p)
    fits = {}
    for name, (hc, ac) in STAT_COLS.items():
        if isinstance(hc, tuple):
            yh = win[hc[0]] + win[hc[1]].fillna(0)
            ya = win[ac[0]] + win[ac[1]].fillna(0)
        else:
            yh, ya = win[hc], win[ac]
        m = (yh.notna() & ya.notna()).to_numpy()
        if m.sum() < 200:
            continue
        sub = win[m]
        fits[name] = fit_counts(sub, yh[m].to_numpy(float), ya[m].to_numpy(float), w[m], p.ridge, dispersion=True)
    return StatModels(fits)
