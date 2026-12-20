"""End-to-end checks on made-up data: python -m pytest tests"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from matchday import backtest as bt
from matchday.data import load_fixtures, load_results
from matchday.model import Params, fit_goals, fit_stats, hda, score_matrix
from matchday.predict import build

from fake_data import make

TODAY = dt.date(2026, 12, 20)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    truth = make(raw, 2021, TODAY)
    return raw, truth, load_results(raw), load_fixtures(raw)


def test_loading(world):
    raw, truth, results, fixtures = world
    assert set(results["div"]) == {"E0", "E1", "E2", "E3", "EC"}
    assert results["date"].max() < pd.Timestamp(TODAY)
    assert results[["hg", "ag", "hst", "max_h", "psc_a"]].notna().all().all()
    assert len(fixtures) > 0 and set(fixtures["div"]) <= {"E0", "E1", "E2", "E3"}
    assert fixtures["hg"].isna().all() and fixtures["max_h"].notna().all()


def test_score_matrix():
    m = score_matrix(1.6, 1.1, -0.1)
    assert abs(m.sum() - 1) < 1e-9
    p = hda(m)
    assert abs(p.sum() - 1) < 1e-9 and p[0] > p[2]
    # the low-score correction adds to draws when rho is negative
    assert hda(score_matrix(1.3, 1.1, -0.1))[1] > hda(score_matrix(1.3, 1.1, 0.0))[1]


def test_ratings_recover_truth(world):
    raw, truth, results, _ = world
    gm = fit_goals(results, pd.Timestamp(TODAY), Params())
    teams = [t for d in ("E0", "E1", "E2", "E3") for t in truth["teams"][d]]
    true = np.array([truth["strength"][t][0] + truth["strength"][t][1] for t in teams])
    est = np.array([gm.fit.att[gm.fit.teams[t]] + gm.fit.dfn[gm.fit.teams[t]] for t in teams])
    assert np.corrcoef(true, est)[0, 1] > 0.85
    assert 0.15 < gm.fit.home["E1"] < 0.35  # true home advantage is 0.25


def test_backtest_and_report(world):
    raw, truth, results, _ = world
    preds = bt.walk_forward(results, pd.Timestamp("2025-08-01"), pd.Timestamp("2025-12-01"), Params())
    assert len(preds) > 500
    assert np.allclose(preds[["pH", "pD", "pA"]].sum(axis=1), 1)
    rep = bt.evaluate(preds)
    # the model should beat base rates; the fake market knows the truth, so it should beat the model
    assert rep["logloss"]["model"] < rep["logloss"]["base_rates"]
    assert rep["logloss"]["market_close"] < rep["logloss"]["model"]
    assert rep["calibration"] and rep["betting"]
    json.dumps(rep, allow_nan=False)


def test_tune_runs(world):
    raw, truth, results, _ = world
    p, trials = bt.tune(results, pd.Timestamp("2025-09-01"), pd.Timestamp("2025-10-15"),
                        {"shots_weight": [0.0, 0.5]}, step_days=21, log=lambda m: None)
    assert len(trials) == 2 and p.shots_weight in (0.0, 0.5)


def test_predictions_json(world):
    raw, truth, results, fixtures = world
    as_of = pd.Timestamp(TODAY)
    gm, sm = fit_goals(results, as_of), fit_stats(results, as_of)
    out = build(results, fixtures, gm, sm, TODAY, 0.5)
    text = json.dumps(out, allow_nan=False)
    assert len(out["fixtures"]) == len(fixtures[fixtures["date"].dt.date >= TODAY])
    f = out["fixtures"][0]
    assert abs(sum(f["p"]) - 1) < 1e-3 and abs(sum(f["market"]) - 1) < 1e-3
    assert set(f["stats"]) == {"corners", "cards", "fouls"}
    assert len(f["form"][0]) == 5 and f["table"][0]["pos"] >= 1
    assert sum(len(v) for v in out["tables"].values()) == 92
    assert len(text) < 2_000_000
