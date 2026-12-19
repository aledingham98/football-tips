import datetime as dt
import json
import math
import random

import numpy as np
import pytest

from tests.replay import game_stats, made_up_totals, replay
from tips import builder, history, together

UTC = dt.UTC


def season(n=30):
    """Two teams' worth of matches, three days apart, with rotating line-ups."""
    rng, out = random.Random(1), []
    for i in range(n):
        def side(t):
            squad = [f"{t}{j}" for j in range(16)]
            rng.shuffle(squad)
            return {"pos": {p: "CM" for p in squad[:11]}, "subs": squad[11:14], "carded": squad[:1], "scored": squad[1:2],
                    "corners": 6, "cards": 2, "shots": 10, "sot": 4, "fouls": 10, "saves": 3}
        ko = dt.datetime(2026, 8, 15, 14, tzinfo=UTC) + dt.timedelta(days=3 * i)
        out.append({"id": str(i), "ko": ko.isoformat(), "season": 2026, "h": "A", "a": "B", "hg": 2, "ag": 1, "ref": "",
                    "home": side("a"), "away": side("b")})
    return out


def step(ms, root, playing=(), totals=None):
    return history.record_players(totals or made_up_totals(ms, 2026), ms, 2026, set(playing), root)


def test_replayed_games_match_what_really_happened(tmp_path):
    ms = season()
    games = replay(ms, 2026, tmp_path, days=30)
    assert len(games) == 10 * 28  # 14 players a side, 10 matches after the starting point
    for g in games:
        assert {k: g[k] for k in history.COUNTS} == game_stats(g["p"], g["m"])


def test_first_run_only_sets_the_starting_point_and_reruns_add_nothing(tmp_path):
    ms = season()
    assert step(ms[:5], tmp_path) == []
    assert len(step(ms[:6], tmp_path)) == 28
    assert len(step(ms[:6], tmp_path)) == 28


def test_totals_counted_the_old_way_are_not_compared_with_new_ones(tmp_path):
    ms = season()
    step(ms[:5], tmp_path)
    kept = step(ms[:6], tmp_path)
    f = tmp_path / "players/2026-totals.json"
    old = json.loads(f.read_text()) | {"_v": 1}
    f.write_text(json.dumps(old))
    assert step(ms[:7], tmp_path) == kept          # nothing invented from the change
    assert len(step(ms[:8], tmp_path)) > len(kept)  # and back to normal next time


def test_totals_moving_mid_match_are_left_alone(tmp_path):
    ms = season()
    step(ms[:5], tmp_path)
    live = made_up_totals(ms[:6], 2026)         # totals already include the match in progress
    assert step(ms[:5], tmp_path, {"A", "B"}, live) == []
    assert step(ms[:5], tmp_path, (), live) == []  # even if the match list is slow to notice
    assert len(step(ms[:6], tmp_path)) == 28


def test_late_corrections_amend_the_last_game(tmp_path):
    ms = season()
    step(ms[:5], tmp_path)
    g = step(ms[:6], tmp_path)[0]
    fixed = made_up_totals(ms[:6], 2026)
    fixed[g["p"]]["shots"] += 1
    rows = step(ms[:6], tmp_path, (), fixed)
    assert len(rows) == 28 and next(x for x in rows if x["p"] == g["p"])["shots"] == g["shots"] + 1
    assert len(step(ms[:7], tmp_path)) == 56


def test_two_missed_games_are_not_guessed_at(tmp_path):
    ms = season()
    step(ms[:5], tmp_path)
    both = {p for v in ("home", "away") for p in [*ms[5][v]["pos"], *ms[5][v]["subs"]]} & \
           {p for v in ("home", "away") for p in [*ms[6][v]["pos"], *ms[6][v]["subs"]]}
    rows = step(ms[:7], tmp_path)
    assert both and not both & {r["p"] for r in rows}
    for r in rows:
        assert {k: r[k] for k in history.COUNTS} == game_stats(r["p"], r["m"])
    assert both & {r["p"] for r in step(ms[:8], tmp_path)}  # back on track next time


def _event(h_price, at):
    return {"lg": "E0", "h": "A", "a": "B", "ko": "2026-12-20T15:00:00+00:00", "fetched": at.isoformat(),
            "odds": {s: {"sky": h_price, "avg": h_price, "best": h_price} for s in "HDA"}}


def test_prices_are_kept_only_when_they_change_and_across_months(tmp_path):
    t0 = dt.datetime(2026, 11, 30, 9, tzinfo=UTC)
    for day, p in ((0, 2.5), (1, 2.5), (2, 2.2)):
        now = t0 + dt.timedelta(days=day)
        seen = history.record_odds([_event(p, now)], ["E0"], now, tmp_path)
    assert len(seen["E0-A-B"]) == 2
    assert history.movement(seen["E0-A-B"], now)["H"]["from"] == 2.5
    assert history.record_odds([_event(9, now)], [], now, tmp_path)["E0-A-B"] == seen["E0-A-B"]  # not refreshed


def _fixture(m, p=0.6):
    chances = {"H": p, "D": 0.25, "A": 0.15, "O": 0.55, "U": 0.45, "O1": 0.8, "O3": 0.3, "B": 0.5, "HD": 0.85, "DA": 0.4}
    starter, sub = list(m["home"]["pos"])[0], m["home"]["subs"][0]
    players = [{"id": x, "side": "h", "shots": [0.7, 0.4, 0.1], "sot": [0.4], "fouls": [0.6], "fouled": [0.5, 0.2],
                "goals": [0.2], "yel": [0.2]}
               for x in (starter, sub)]
    curve = {s: {w: [0.5] * 19 for w in "tha"} for s in together.TEAM_BETS}
    ready = [{"name": "Safer", "p": 0.5, "legs": [{"key": "res|H|1"}, {"key": f"yel|{starter}|1"}]},
             {"name": "Balanced", "p": 0.3, "legs": [{"key": "res|H|1"}, {"key": f"shots|{sub}|1"}]}]
    return {"id": "E0-A-B", "lg": "E0", "h": "A", "a": "B", "ko": m["ko"], "p": chances, "best": [{"s": "H"}, {"s": "B"}],
            "odds": {"H": {"sky": 1.9, "avg": 1.8}}, "tips": [{"s": "H"}], "mk": {"H": 0.5},
            "bb": {"curve": curve, "players": players, "legs": [{"key": f"shots|{starter}|1", "p": 0.7}], "ready": ready}}


def test_predictions_lock_at_kickoff_and_are_marked_once(tmp_path):
    m = season()[10]
    ko = dt.datetime.fromisoformat(m["ko"])
    row = {"season": 2026, "h": "A", "a": "B", "hg": 2, "ag": 1}
    games = [{"p": p, "m": m["id"], **game_stats(p, m["id"])} for p in [*m["home"]["pos"], *m["home"]["subs"]]]

    def go(hours, fx=(), rows=(), ms=(), gs=()):
        return history.record_predictions(list(fx), list(rows), list(ms), list(gs), 2026, ko + dt.timedelta(hours=hours), tmp_path)

    assert go(-60, [_fixture(m)])["waiting"] == 0                # too early
    assert go(-20, [_fixture(m, 0.9)])["waiting"] == 1
    assert go(-1, [_fixture(m, 0.6)])["waiting"] == 1            # last word before kick-off wins
    assert go(1, [_fixture(m, 0.99)])["waiting"] == 1            # nothing changes after kick-off
    assert go(3, rows=[row], ms=[m])["games"] == 0               # player stats not in yet
    s = go(4, rows=[row], ms=[m], gs=games)
    assert (s["games"], s["waiting"]) == (1, 0)
    assert go(5, rows=[row], ms=[m], gs=games)["games"] == 1     # never marked twice
    (done,) = [json.loads(x) for x in (tmp_path / "predictions/2026.jsonl").read_text().splitlines()]
    assert done["p"]["H"] == 0.6 and set(done["won"]) == {"H", "O", "O1", "B", "HD"}
    sub = m["home"]["subs"][0]
    assert not any(sub in k for k, *_ in done["legs"])           # substitutes are not marked
    marks = {k: x for k, _, x in done["legs"]}
    assert (marks["saves|h|3"], marks["tshots|h|12"], marks["tsot|a|4"], marks["most|h|1"]) == (1, 0, 1, 0)
    assert [x["name"] for x in done["ready"]] == ["Safer"] and done["ready"][0]["won"] == 1
    assert s["tips"] == {"n": 1, "won": 1, "profit": 0.8}
    assert s["best"]["did"] == 1 and s["best"]["n"] == 2


def test_ready_made_builders_are_varied_and_near_their_target():
    rng = random.Random(4)
    legs = [{"key": f"{s}|p{i}|1", "p": rng.uniform(0.45, 0.88), "lift": rng.uniform(1.05, 1.5), "group": f"p{i}",
             "kind": "player", "why": ""} for i in range(9) for s in ("shots", "fouls", "yel")]
    legs += [{"key": f"res|{s}|1", "p": p, "lift": 1.2, "group": "result", "kind": "match", "why": ""} for s, p in (("H", 0.55), ("HD", 0.8))]
    mean = dict(goals=0.1, sot=0.4, shots=1.2, fouls=1.2, fouled=1.0, yel=0.2)
    rows = [{"id": f"p{i}", "side": "ha"[i % 2], **{k: [1 - math.exp(-m)] for k, m in mean.items()}} for i in range(9)]
    flat = {"spread": [1.0] * 6, "low": np.eye(12).tolist()}
    exp = {"goals": (2, 1), "sot": (5, 4), "shots": (14, 12), "corners": (5, 5), "cards": (2, 2), "fouls": (11, 11)}
    out = builder.ready_made(legs, together.Match(exp, flat, 4000), rows)
    assert [b["name"] for b in out] == ["Safer", "Balanced", "Bigger price"]
    for b, (_, target, _) in zip(out, builder.LADDER):
        keys = [x["key"] for x in b["legs"]]
        assert len({k.split("|")[1] if not k.startswith("res") else "result" for k in keys}) == len(keys)
        assert sum(k.startswith("fouls") for k in keys) <= 1
        assert b["p"] == pytest.approx(target, rel=0.31)
    assert len({tuple(sorted(x["key"] for x in b["legs"])) for b in out}) == 3
