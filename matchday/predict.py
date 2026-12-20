"""Turn a fitted model and the fixtures file into the JSON the web app reads."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .data import LEAGUES, devig, season_start
from .model import GoalModel, StatModels

STAT_LINES = {"corners": [8.5, 9.5, 10.5, 11.5], "cards": [2.5, 3.5, 4.5, 5.5], "fouls": [20.5, 22.5, 24.5]}


def _long(results: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match."""
    home = pd.DataFrame({"date": results["date"], "div": results["div"], "season": results["season"],
                         "team": results["home"], "opp": results["away"], "gf": results["hg"], "ga": results["ag"], "venue": "H"})
    away = pd.DataFrame({"date": results["date"], "div": results["div"], "season": results["season"],
                         "team": results["away"], "opp": results["home"], "gf": results["ag"], "ga": results["hg"], "venue": "A"})
    out = pd.concat([home, away], ignore_index=True)
    out["res"] = np.select([out["gf"] > out["ga"], out["gf"] == out["ga"]], ["W", "D"], "L")
    return out.sort_values("date").reset_index(drop=True)


def tables(results: pd.DataFrame, season: int) -> dict[str, list[dict]]:
    """League tables built from results (points deductions are not applied)."""
    long = _long(results[(results["season"] == season) & results["div"].isin(LEAGUES)])
    out = {}
    for d, g in long.groupby("div"):
        t = g.groupby("team").agg(p=("res", "size"), w=("res", lambda r: (r == "W").sum()),
                                  d=("res", lambda r: (r == "D").sum()), l=("res", lambda r: (r == "L").sum()),
                                  gf=("gf", "sum"), ga=("ga", "sum"))
        t["gd"] = t["gf"] - t["ga"]
        t["pts"] = 3 * t["w"] + t["d"]
        t = t.sort_values(["pts", "gd", "gf"], ascending=False).reset_index()
        t["pos"] = np.arange(1, len(t) + 1)
        out[d] = [{k: (int(v) if isinstance(v, (int, np.integer, float, np.floating)) else v) for k, v in r.items()}
                  for r in t.to_dict("records")]
    return out


def ratings(gm: GoalModel, results: pd.DataFrame, season: int) -> dict[str, list[dict]]:
    """Each team's expected goals for and against an average side, by division."""
    cur = results[(results["season"] == season) & results["div"].isin(LEAGUES)]
    team_div = pd.concat([cur[["date", "home", "div"]].rename(columns={"home": "team"}),
                          cur[["date", "away", "div"]].rename(columns={"away": "team"})]
                         ).sort_values("date").groupby("team")["div"].last()
    out = {d: [] for d in LEAGUES}
    f = gm.fit
    for team, d in team_div.items():
        if team not in f.teams:
            continue
        i = f.teams[team]
        out[d].append({"team": team, "att": round(float(np.exp(f.mu + f.att[i])), 2),
                       "def": round(float(np.exp(f.mu - f.dfn[i])), 2)})
    for d in out:
        out[d].sort(key=lambda r: r["def"] - r["att"])
    return out


def _odds(row, key):
    vals = [row[f"{key}_{s}"] for s in "hda"]
    return [round(float(v), 2) for v in vals] if all(np.isfinite(vals)) and min(vals) > 1 else None


def build(results: pd.DataFrame, fixtures: pd.DataFrame, gm: GoalModel, sm: StatModels,
          today: dt.date, alpha: float, report_summary: dict | None = None) -> dict:
    long = _long(results)
    form = long.groupby("team").tail(5).groupby("team")["res"].apply("".join).to_dict()
    last_game = long.groupby("team")["date"].max().to_dict()
    season = season_start(today)
    tabs = tables(results, season)
    pos = {r["team"]: r for rows in tabs.values() for r in rows}

    upcoming = fixtures[fixtures["date"].dt.date >= today]
    out = []
    for i, r in enumerate(upcoming.itertuples(index=False)):
        row = r._asdict()
        pr = gm.predict(r.home, r.away, r.div)
        p, (lh, la), m = pr["p"], pr["lam"], pr["matrix"]
        flat = np.argsort(m, axis=None)[::-1][:6]
        scores = [[f"{a}-{b}", round(float(m[a, b]), 3)] for a, b in zip(*np.unravel_index(flat, m.shape))]
        odds = {k: _odds(row, k) for k in ("max", "avg", "b365", "ps")}
        mk = odds["avg"] or odds["ps"] or odds["b365"]
        market = devig(*[[x] for x in mk])[0] if mk else None
        rest = {}
        for side, team in (("home", r.home), ("away", r.away)):
            lg = last_game.get(team)
            rest[side] = int((r.date - lg).days) if lg is not None else None
        out.append({
            "id": f"{r.div}-{i}",
            "div": r.div, "league": LEAGUES[r.div],
            "date": r.date.strftime("%Y-%m-%d"), "time": r.time if r.time and r.time != "nan" else "",
            "home": r.home, "away": r.away,
            "p": [round(float(x), 4) for x in p],
            "market": [round(float(x), 4) for x in market] if market is not None else None,
            "xg": [round(lh, 2), round(la, 2)],
            "draw_score": round(float(m[0, 0] + m[1, 1]), 3),
            "over25": round(float(m.sum() - sum(m[a, b] for a in range(3) for b in range(3) if a + b <= 2)), 3),
            "btts": round(float(m[1:, 1:].sum()), 3),
            "scores": scores,
            "odds": odds,
            "stats": sm.predict(r.home, r.away, r.div, STAT_LINES),
            "form": [form.get(r.home, ""), form.get(r.away, "")],
            "rest": [rest["home"], rest["away"]],
            "table": [{k: pos[t][k] for k in ("pos", "p", "pts", "gd")} if t in pos else None for t in (r.home, r.away)],
            "known": [gm.fit.known(r.home), gm.fit.known(r.away)],
        })
    return {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_to": results["date"].max().strftime("%Y-%m-%d"),
        "season": f"{season}-{str(season + 1)[2:]}",
        "alpha": alpha,
        "params": {"half_life": gm.params.half_life, "shots_weight": gm.params.shots_weight},
        "rho": {d: round(v, 3) for d, v in gm.rho.items()},
        "home_adv": {d: round(float(np.exp(gm.fit.home[d])), 3) for d in LEAGUES if d in gm.fit.home},
        "fixtures": out,
        "tables": tabs,
        "ratings": ratings(gm, results, season),
        "backtest": report_summary,
    }
