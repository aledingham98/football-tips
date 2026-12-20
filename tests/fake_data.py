"""Writes made-up season files in the football-data.co.uk layout, for tests.

Teams have known strengths, move between divisions each season, and the
bookmaker odds come from the true probabilities plus noise and margin.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

DIVS = ["E0", "E1", "E2", "E3", "EC"]
SIZE = {"E0": 20, "E1": 24, "E2": 24, "E3": 24, "EC": 24}
LEVEL = {"E0": 0.35, "E1": 0.12, "E2": -0.05, "E3": -0.2, "EC": -0.35}
MOVES = {("E0", "E1"): 3, ("E1", "E2"): 3, ("E2", "E3"): 4, ("E3", "EC"): 2}
HOME = 0.25


def _probs(lh, la):
    g = np.arange(11)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m /= m.sum()
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


def _price(p, rng, margin, noise):
    q = p * np.exp(rng.normal(0, noise, 3))
    q = q / q.sum() * (1 + margin)
    return np.round(1 / q, 2)


def make(raw_dir: Path, first_season: int, today: dt.date, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    teams = {}
    for d in DIVS:
        teams[d] = []
        for _ in range(SIZE[d]):
            n += 1
            teams[d].append(f"Team {n:03d}")
    strength = {t: (LEVEL[d] + rng.normal(0, 0.18), -LEVEL[d] + rng.normal(0, 0.18))
                for d in DIVS for t in teams[d]}
    current = today.year if today.month >= 7 else today.year - 1
    fixtures = []
    for season in range(first_season, current + 1):
        start = dt.date(season, 8, 8)
        table = {}
        for d in DIVS:
            rows = []
            ts = teams[d]
            pairs = [(h, a) for h in ts for a in ts if h != a]
            rng.shuffle(pairs)
            per_week = len(ts) // 2
            for k, (h, a) in enumerate(pairs):
                date = start + dt.timedelta(days=7 * (k // per_week) + int(rng.integers(0, 3)))
                lh = np.exp(0.1 + HOME + strength[h][0] - strength[a][1])
                la = np.exp(0.1 + strength[a][0] - strength[h][1])
                p = _probs(lh, la)
                row = {"Div": d, "Date": date.strftime("%d/%m/%Y"), "Time": "15:00", "HomeTeam": h, "AwayTeam": a}
                for key, margin, noise in (("B365", .06, .08), ("PS", .03, .06), ("Max", .01, .07), ("Avg", .055, .06)):
                    o = _price(p, rng, margin, noise)
                    row[f"{key}H"], row[f"{key}D"], row[f"{key}A"] = o
                for key, margin, noise in (("B365C", .06, .05), ("PSC", .025, .03), ("MaxC", .01, .04), ("AvgC", .05, .03)):
                    o = _price(p, rng, margin, noise)
                    row[f"{key}H"], row[f"{key}D"], row[f"{key}A"] = o
                if date >= today:
                    if date <= today + dt.timedelta(days=8) and season == current and d != "EC":
                        fixtures.append({k: v for k, v in row.items() if "C" not in k[-2:-1] or k in ("Div",)})
                    continue
                hst, ast = rng.poisson(lh / 0.32), rng.poisson(la / 0.32)
                hg, ag = rng.binomial(hst, 0.32), rng.binomial(ast, 0.32)
                row.update({"FTHG": hg, "FTAG": ag, "FTR": "H" if hg > ag else "D" if hg == ag else "A",
                            "HS": hst + rng.poisson(7), "AS": ast + rng.poisson(6), "HST": hst, "AST": ast,
                            "HC": rng.poisson(max(1.0, 5.1 + 1.5 * (lh - la))), "AC": rng.poisson(max(1.0, 4.5 + 1.5 * (la - lh))),
                            "HF": rng.poisson(10.5), "AF": rng.poisson(11),
                            "HY": rng.negative_binomial(6, 6 / 7.7), "AY": rng.negative_binomial(6, 6 / 8),
                            "HR": int(rng.random() < .05), "AR": int(rng.random() < .06)})
                if d == "E0":
                    row["Referee"] = f"Ref {rng.integers(1, 20)}"
                rows.append(row)
                pts = table.setdefault(d, {t: 0 for t in ts})
                pts[h] += 3 if hg > ag else 1 if hg == ag else 0
                pts[a] += 3 if ag > hg else 1 if hg == ag else 0
            code = f"{season % 100:02d}{(season + 1) % 100:02d}"
            pd.DataFrame(rows).to_csv(raw_dir / f"{code}_{d}.csv", index=False)
        if season == current:
            break
        # promotion and relegation, plus a little drift in strength
        moves = [(up, down, sorted(teams[down], key=lambda t: -table[down][t])[:k],
                  sorted(teams[up], key=lambda t: table[up][t])[:k]) for (up, down), k in MOVES.items()]
        for up, down, top, bottom in moves:
            teams[up] = [t for t in teams[up] if t not in bottom] + top
            teams[down] = [t for t in teams[down] if t not in top] + bottom
        bottom = sorted(teams["EC"], key=lambda t: table["EC"].get(t, 999))[:2]
        teams["EC"] = [t for t in teams["EC"] if t not in bottom]
        for _ in range(2):
            n += 1
            t = f"Team {n:03d}"
            teams["EC"].append(t)
            strength[t] = (LEVEL["EC"] + rng.normal(0, .18), -LEVEL["EC"] + rng.normal(0, .18))
        for t in strength:
            a, b = strength[t]
            strength[t] = (a + rng.normal(0, .05), b + rng.normal(0, .05))
    pd.DataFrame(fixtures).to_csv(raw_dir / "fixtures.csv", index=False)
    return {"strength": strength, "teams": teams}
