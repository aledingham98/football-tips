"""Command line: python -m matchday <command>

  download   fetch the season files and fixtures from football-data.co.uk
  backtest   tune the model, test it on past seasons, write web/data/report.json
  predict    fit on all results so far, write web/data/predictions.json
  players    fetch Premier League player stats from ESPN, write web/data/players.json
  update     download, players, then predict (the daily job)
  all        download, backtest, predict
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from . import backtest as bt
from . import players as pl
from .data import download, load_fixtures, load_results, season_start
from .model import Params, fit_goals, fit_stats
from .predict import build

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "web" / "data"
SETTINGS = ROOT / "model_settings.json"

GRID = {"shots_weight": [0.0, 0.25, 0.5, 0.75], "half_life": [180.0, 365.0, 730.0]}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_settings() -> tuple[Params, float]:
    if SETTINGS.exists():
        s = json.loads(SETTINGS.read_text())
        return Params(**s.get("params", {})), float(s.get("alpha", 1.0))
    return Params(), 1.0


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def cmd_download(args) -> None:
    today = dt.date.today()
    download(args.raw, season_start(today) - args.seasons, today, max_age_hours=args.max_age, log=log)


def cmd_backtest(args) -> None:
    results = load_results(args.raw)
    first = season_start(results["date"].min().date())
    last = season_start(dt.date.today())
    if last - first < 3:
        sys.exit("backtest needs at least three seasons of files before this one; run download with more --seasons")
    tune_start = pd.Timestamp(f"{first + 2}-08-01")
    test_start = pd.Timestamp(f"{first + 3}-07-01")
    end = pd.Timestamp(dt.date.today())
    log(f"tuning on {tune_start.date()} to {test_start.date()}")
    params, trials = bt.tune(results, tune_start, test_start, GRID, log=log)
    log(f"best settings: shots_weight={params.shots_weight}, half_life={params.half_life}")
    log(f"testing on {test_start.date()} to {end.date()}, refitting weekly")
    preds = bt.walk_forward(results, test_start, end, params)
    report = bt.evaluate(preds)
    report["settings"] = {"shots_weight": params.shots_weight, "half_life": params.half_life, "tuning": trials,
                          "tuned_on": [str(tune_start.date()), str(test_start.date())]}
    report["generated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(args.out / "report.json", report)
    SETTINGS.write_text(json.dumps({"params": asdict(params), "alpha": report["alpha"]}, indent=2) + "\n")
    ll = report["logloss"]
    log(f"log loss (lower is better): model {ll['model']:.4f}, opening market {ll['market_open']:.4f}, "
        f"closing market {ll['market_close']:.4f}, best blend alpha={report['alpha']}")
    for b in report["betting"]:
        if b.get("n"):
            log(f"  {b['strategy']:5} at {b['price']:4} price, edge >= {b['threshold']:.0%}: {b['n']} bets, "
                f"ROI {b['roi']:+.1%} (+/- {2 * b['roi_se']:.1%}), CLV {b['clv']:+.1%}")


def cmd_predict(args) -> None:
    params, alpha = load_settings()
    results = load_results(args.raw)
    fixtures = load_fixtures(args.raw)
    today = dt.date.today()
    as_of = pd.Timestamp(today) + pd.Timedelta(days=1)  # include today's finished games
    gm = fit_goals(results, as_of, params)
    sm = fit_stats(results, as_of, params)
    summary = None
    rp = args.out / "report.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        summary = {"matches": r["matches"], "from": r["from"], "to": r["to"], "logloss": r["logloss"], "alpha": r["alpha"]}
    data = build(results, fixtures, gm, sm, today, alpha, summary)
    write_json(args.out / "predictions.json", data)
    log(f"wrote {len(data['fixtures'])} fixtures to {args.out / 'predictions.json'} (results to {data['data_to']})")


def cmd_players(args) -> None:
    """Player stats are extra: if anything here fails, the rest of the update carries on."""
    try:
        today = dt.date.today()
        season = season_start(today)
        pl.download(args.raw, season, today, log=log)
        pl.download_news(args.raw, log=log)
        rows = pl.load_rows(args.raw, load_results(args.raw), log=log)
        cur = rows[rows["season"] == season]
        if cur.empty:
            log("ESPN: no player data for this season")
            return
        latest = cur.drop_duplicates("pid", keep="last").set_index("pid")[["name", "team"]]
        data = pl.players_json(rows, season, pl.news_for(args.raw, latest, log=log))
        write_json(args.out / "players.json", data)
        log(f"wrote {sum(map(len, data['teams'].values()))} players in {len(data['teams'])} teams "
            f"from {data['matches']} matches; positions seen: {data['positions_seen']}")
    except Exception:
        traceback.print_exc()
        log("player stats failed; the rest of the update carries on")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m matchday", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "backtest", "predict", "players", "update", "all"])
    ap.add_argument("--raw", type=Path, default=RAW, help="folder for downloaded CSVs")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for the JSON the web app reads")
    ap.add_argument("--seasons", type=int, default=5, help="past seasons to download besides this one")
    ap.add_argument("--max-age", type=float, default=6, help="re-download this and last season when older than this many hours")
    args = ap.parse_args(argv)
    steps = {"download": [cmd_download], "backtest": [cmd_backtest], "predict": [cmd_predict], "players": [cmd_players],
             "update": [cmd_download, cmd_players, cmd_predict], "all": [cmd_download, cmd_players, cmd_backtest, cmd_predict]}
    for step in steps[args.command]:
        step(args)


if __name__ == "__main__":
    main()
