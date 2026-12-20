"""Walk-forward test: refit every week on past data only, predict the next week.

Then compare the predictions with what happened and with the bookmakers:
accuracy (log loss) against the market's own probabilities, calibration, and
what flat £1 bets on the model's edges would have returned, including how the
prices taken compare with the closing line.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .data import LEAGUES, ODDS_COLS, devig
from .model import Params, fit_goals

THRESHOLDS = [0.02, 0.05, 0.10]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def walk_forward(results: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, p: Params,
                 step_days: int = 7, log=None) -> pd.DataFrame:
    target = results[results["div"].isin(LEAGUES) & (results["date"] >= start) & (results["date"] < end)]
    rows, prev, t = [], None, start
    while t < end:
        t1 = t + pd.Timedelta(days=step_days)
        block = target[(target["date"] >= t) & (target["date"] < t1)]
        if len(block):
            gm = fit_goals(results, t, p, prev)
            prev = gm
            for r in block.itertuples(index=False):
                pr = gm.predict(r.home, r.away, r.div)
                rows.append({"date": r.date, "season": r.season, "div": r.div, "home": r.home, "away": r.away,
                             "hg": r.hg, "ag": r.ag, "pH": pr["p"][0], "pD": pr["p"][1], "pA": pr["p"][2],
                             "known": gm.fit.known(r.home) and gm.fit.known(r.away),
                             **{c: getattr(r, c) for c in ODDS_COLS}})
            if log:
                log(f"  {t.date()}: {len(block)} matches")
        t = t1
    return pd.DataFrame(rows)


def _probs(df: pd.DataFrame, key: str) -> np.ndarray:
    return devig(df[f"{key}_h"], df[f"{key}_d"], df[f"{key}_a"])


def _outcome(df: pd.DataFrame) -> np.ndarray:
    return np.select([df["hg"] > df["ag"], df["hg"] == df["ag"]], [0, 1], 2)


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def prepare(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep matches with opening and closing prices, and attach market probabilities."""
    df = preds.copy()
    valid = lambda k: (df[[f"{k}_{s}" for s in "hda"]] > 1).all(axis=1)  # NaN and broken prices fail
    open_ok, close_ps, close_avg = valid("avg"), valid("psc"), valid("avgc")
    df = df[open_ok & (close_ps | close_avg)].copy()
    po = _probs(df, "avg")
    pc = np.where((df[[f"psc_{s}" for s in "hda"]] > 1).all(axis=1).to_numpy()[:, None],
                  _probs(df.fillna({f"psc_{s}": 2.0 for s in "hda"}), "psc"),
                  _probs(df.fillna({f"avgc_{s}": 2.0 for s in "hda"}), "avgc"))
    for j, s in enumerate("HDA"):
        df[f"mo{s}"] = po[:, j]
        df[f"mc{s}"] = pc[:, j]
    df["y"] = _outcome(df)
    return df.reset_index(drop=True)


def blend(df: pd.DataFrame, alpha: float) -> np.ndarray:
    pm = df[["pH", "pD", "pA"]].to_numpy()
    po = df[["moH", "moD", "moA"]].to_numpy()
    return alpha * pm + (1 - alpha) * po


def bets(df: pd.DataFrame, probs: np.ndarray, price: str, threshold: float) -> dict:
    """Flat £1 on the outcome with the biggest edge, when it clears the threshold."""
    odds = df[[f"{price}_{s}" for s in "hda"]].to_numpy(float)
    ok = np.isfinite(odds).all(axis=1)
    edge = np.where(ok[:, None], probs * odds - 1, -np.inf)
    pick = edge.argmax(axis=1)
    best = edge[np.arange(len(df)), pick]
    take = best >= threshold
    if not take.any():
        return {"n": 0}
    idx = np.arange(len(df))[take]
    pk = pick[take]
    o = odds[idx, pk]
    win = df["y"].to_numpy()[idx] == pk
    profit = np.where(win, o - 1, -1.0)
    close = df[["mcH", "mcD", "mcA"]].to_numpy()[idx, pk]
    clv = o * close - 1
    res = {"n": int(take.sum()), "hit": round(float(win.mean()), 3), "avg_odds": round(float(o.mean()), 2),
           "profit": round(float(profit.sum()), 1), "roi": round(float(profit.mean()), 4),
           "roi_se": round(float(profit.std(ddof=1) / np.sqrt(len(profit))) if len(profit) > 1 else 0.0, 4),
           "clv": round(float(clv.mean()), 4), "clv_pos": round(float((clv > 0).mean()), 3)}
    res["by_outcome"] = {}
    for j, name in enumerate(["home", "draw", "away"]):
        m = pk == j
        if m.any():
            res["by_outcome"][name] = {"n": int(m.sum()), "roi": round(float(profit[m].mean()), 4),
                                       "clv": round(float(clv[m].mean()), 4)}
    res["by_div"] = {}
    divs = df["div"].to_numpy()[idx]
    for d in LEAGUES:
        m = divs == d
        if m.any():
            res["by_div"][d] = {"n": int(m.sum()), "roi": round(float(profit[m].mean()), 4),
                                "clv": round(float(clv[m].mean()), 4)}
    return res


def evaluate(preds: pd.DataFrame) -> dict:
    df = prepare(preds)
    y = df["y"].to_numpy()
    pm = df[["pH", "pD", "pA"]].to_numpy()
    po = df[["moH", "moD", "moA"]].to_numpy()
    pc = df[["mcH", "mcD", "mcA"]].to_numpy()
    base = np.bincount(y, minlength=3) / len(y)

    acc = {"model": _logloss(pm, y), "market_open": _logloss(po, y), "market_close": _logloss(pc, y),
           "base_rates": _logloss(np.tile(base, (len(y), 1)), y)}
    blends = {str(a): _logloss(blend(df, a), y) for a in ALPHAS}
    alpha = float(min(ALPHAS, key=lambda a: blends[str(a)]))

    by_div = {}
    for d in LEAGUES:
        m = (df["div"] == d).to_numpy()
        if m.sum() == 0:
            continue
        by_div[d] = {"n": int(m.sum()), "model": _logloss(pm[m], y[m]), "market_open": _logloss(po[m], y[m]),
                     "market_close": _logloss(pc[m], y[m]), "blend": _logloss(blend(df[m], alpha), y[m]),
                     "draw_rate": round(float((y[m] == 1).mean()), 3), "model_draw": round(float(pm[m, 1].mean()), 3),
                     "home_rate": round(float((y[m] == 0).mean()), 3), "model_home": round(float(pm[m, 0].mean()), 3)}
    by_season = {}
    for s, g in df.groupby("season"):
        yy = g["y"].to_numpy()
        by_season[str(int(s))] = {"n": len(g), "model": _logloss(g[["pH", "pD", "pA"]].to_numpy(), yy),
                                  "market_open": _logloss(g[["moH", "moD", "moA"]].to_numpy(), yy)}

    # Calibration: when the model says x%, how often does it happen?
    flat_p = pm.ravel()
    flat_y = (np.eye(3)[y]).ravel()
    bins = np.clip((flat_p * 10).astype(int), 0, 9)
    calib = []
    for b in range(10):
        m = bins == b
        if m.sum() >= 20:
            calib.append({"bin": f"{b * 10}-{b * 10 + 10}%", "pred": round(float(flat_p[m].mean()), 3),
                          "actual": round(float(flat_y[m].mean()), 3), "n": int(m.sum())})

    betting = []
    for strat, probs in (("model", pm), ("blend", blend(df, alpha))):
        for price, th in itertools.product(("max", "b365"), THRESHOLDS):
            if strat == "blend" and alpha == 1.0:
                continue
            r = bets(df, probs, price, th)
            betting.append({"strategy": strat, "price": price, "threshold": th, **r})

    return {
        "matches": len(df), "from": df["date"].min().strftime("%Y-%m-%d"), "to": df["date"].max().strftime("%Y-%m-%d"),
        "logloss": {k: round(v, 4) for k, v in acc.items()},
        "blends": {k: round(v, 4) for k, v in blends.items()},
        "alpha": alpha,
        "by_div": {d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for d, r in by_div.items()},
        "by_season": {s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for s, r in by_season.items()},
        "calibration": calib,
        "betting": betting,
    }


def tune(results: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, grid: dict, step_days: int = 14,
         log=print) -> tuple[Params, list[dict]]:
    """Pick model settings by log loss on a period kept apart from the main test."""
    trials = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        p = Params(**dict(zip(keys, values)))
        preds = walk_forward(results, start, end, p, step_days)
        y = _outcome(preds)
        ll = _logloss(preds[["pH", "pD", "pA"]].to_numpy(), y)
        trials.append({**dict(zip(keys, values)), "logloss": round(ll, 4), "n": len(preds)})
        log(f"  {dict(zip(keys, values))}: log loss {ll:.4f} over {len(preds)} matches")
    best = min(trials, key=lambda t: t["logloss"])
    return Params(**{k: best[k] for k in keys}), trials
