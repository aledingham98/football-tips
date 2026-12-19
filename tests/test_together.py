"""Picks in one match affect each other: check the sums against cases where the answer is known."""

import math

import numpy as np
import pytest

from tips import together as tg

EXP = {"goals": (1.5, 1.1), "sot": (4.8, 3.8), "shots": (14, 11), "corners": (5.5, 4.5), "cards": (2, 2.2), "fouls": (11, 11)}
FLAT = {"spread": [1.0] * 6, "low": np.eye(12).tolist()}
MU = {"goals": 0.3, "sot": 0.9, "shots": 2.4, "fouls": 1.1, "fouled": 1.5, "yel": 0.2}


def linked(r=0.6):
    """Each side's goals, shots on target, shots and corners rise together."""
    c = np.eye(12)
    for side in (0, 6):
        for i in range(4):
            for j in range(4):
                if i != j:
                    c[side + i, side + j] = r
    return {"spread": [1.0, 1.0, 1.4, 1.3, 1.0, 1.0], "low": np.linalg.cholesky(c).tolist()}


def chance(m, *keys):
    return tg.all_land([float(m.lands(k).mean()) for k in keys], [m.lands(k) for k in keys])


def test_totals_come_out_as_expected():
    m = tg.Match(EXP, linked())
    for s, both in EXP.items():
        for who, mean in zip("ha", both):
            assert m.n[who, s].mean() == pytest.approx(mean, rel=0.03)
    assert m.lands("tshots|h|10").mean() == pytest.approx(1 - tg.chances_up_to(14, 1.4)[9], abs=0.01)


def test_separate_things_multiply_and_linked_things_do_not():
    keys = ("corners|h|6", "tshots|h|15", "tsot|h|5")
    flat, tied = tg.Match(EXP, FLAT), tg.Match(EXP, linked())
    alone = math.prod(float(flat.lands(k).mean()) for k in keys)
    assert chance(flat, *keys) == pytest.approx(alone, rel=0.08)
    assert chance(tied, *keys) > 1.5 * math.prod(float(tied.lands(k).mean()) for k in keys)


def test_impossible_and_certain_pairs():
    m = tg.Match(EXP, linked())
    assert chance(m, "res|H|1", "res|A|1") == 0
    assert chance(m, "most|h|1", "most|a|1") == 0
    assert chance(m, "corners|h|3", "corners|h|6") <= m.lands("corners|h|6").mean() + 1e-9
    assert sum(m.lands(f"most|{w}|1").mean() for w in "had") == pytest.approx(1)


def test_players_share_their_sides_totals():
    m = tg.Match(EXP, FLAT)
    m.share_out("h", {"a": MU, "b": MU})
    for k, mean in MU.items():
        assert m.players["a"][k].mean() == pytest.approx(mean, rel=0.08), k
    assert (m.players["a"]["shots"] >= m.players["a"]["sot"]).all() and (m.players["a"]["sot"] >= m.players["a"]["goals"]).all()
    assert (m.players["a"]["shots"] + m.players["b"]["shots"] <= np.maximum(m.n["h", "shots"], m.n["h", "sot"] + m.n["h", "goals"])).all()
    # With steady totals, two players' shots have nothing to do with each other...
    both = (m.lands("shots|a|3") & m.lands("shots|b|3")).mean()
    assert both == pytest.approx(m.lands("shots|a|3").mean() * m.lands("shots|b|3").mean(), rel=0.1)
    # ...but a player's shots and shots on target do, and so do his fouls and bookings.
    exact = (1 - math.exp(-0.9)) - 0.9 * math.exp(-0.9) * math.exp(-1.5)  # on target at least once, but not his only shot
    assert chance(m, "shots|a|2", "sot|a|1") == pytest.approx(exact, abs=0.015)
    assert chance(m, "fouls|a|2", "yel|a|1") > 1.2 * m.lands("fouls|a|2").mean() * m.lands("yel|a|1").mean()


def test_learns_links_from_matches():
    link, ms = linked(0.5), []
    for i in range(60):
        m = tg.Match(EXP, link, 10, seed=i)
        for g in range(10):
            side = lambda w: {s: int(m.n[w, s][g]) for s in tg.STATS[1:]}
            ms.append({"hg": int(m.n["h", "goals"][g]), "ag": int(m.n["a", "goals"][g]), "home": side("h"), "away": side("a")})
    got = tg.learn(ms, lambda m: EXP)
    c = np.array(got["low"]) @ np.array(got["low"]).T
    assert c[1, 2] == pytest.approx(0.5, abs=0.1) and c[2, 3] == pytest.approx(0.5, abs=0.1)
    assert abs(c[2, 8]) < 0.1 and abs(c[4, 5]) < 0.1
    assert got["spread"][2] == pytest.approx(1.4, abs=0.15)


def test_real_matches_are_marked_for_every_team_bet():
    m = {"hg": 2, "ag": 1, "home": {"corners": 7, "cards": 4, "shots": 21, "sot": 7, "saves": 6},
         "away": {"corners": 5, "cards": 3, "shots": 18, "sot": 7}}
    won = {k: tg.landed(m, k) for k in ("most|h|1", "most|a|1", "tshots|a|10", "tsot|a|5", "corners|a|6", "corners|t|12", "saves|h|6", "saves|a|5", "saves|a|6")}
    assert won == {"most|h|1": True, "most|a|1": False, "tshots|a|10": True, "tsot|a|5": True, "corners|a|6": False,
                   "corners|t|12": True, "saves|h|6": True, "saves|a|5": True, "saves|a|6": False}
