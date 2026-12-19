import datetime as dt
import math
import random

import pytest

from tests.fake import fake_results
from tips import builder, build, http, model, odds, pl, results, together
from tips.names import club

NOW = dt.datetime(2026, 12, 19, 20, tzinfo=dt.UTC)


@pytest.mark.parametrize("a,b", [
    ("Manchester United", "Man United"), ("Nottingham Forest", "Nott'm Forest"),
    ("Sheffield Wednesday", "Sheffield Weds"), ("Brighton and Hove Albion", "Brighton"),
    ("Wolverhampton Wanderers", "Wolves"), ("Queens Park Rangers", "QPR"),
    ("Milton Keynes Dons", "MK Dons"), ("AFC Wimbledon", "Wimbledon"), ("AFC Bournemouth", "Bournemouth"),
    ("Tottenham Hotspur", "Tottenham"), ("Peterborough United", "Peterboro"),
    ("West Bromwich Albion", "West Brom"), ("Crewe Alexandra", "Crewe"), ("Oxford United", "Oxford"),
    ("Accrington Stanley", "Accrington"), ("Preston North End", "Preston"), ("Coventry City", "Coventry"),
])
def test_sources_agree_on_club_names(a, b):
    assert club(a) == club(b)


def test_similar_clubs_stay_apart():
    names = ["Man City", "Man United", "Bristol City", "Bristol Rvs", "Sheffield United", "Sheffield Weds"]
    assert len({club(n) for n in names}) == len(names)


CSV = ("\ufeffDiv,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HC,AC,HY,AY,HR,AR,MaxH,MaxD,MaxA,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5\n"
       "E0,15/08/2026,20:00,Man United,Leeds,2,1,H,14,9,7,3,1,2,0,1,2.1,3.6,4.0,2.0,3.5,3.8,1.8,2.0\n"
       "E1,20/12/2026,15:00,Derby,Stoke,,,,,,,,,,,,,,,2.4,3.2,3.0,,\n").encode()


def test_reads_results_and_fixtures():
    done, todo = results.parse(CSV)
    assert (done["h"], done["hg"], done["ag"], done["hc"], done["ak"]) == ("Man Utd", 2, 1, 7, 3)
    assert done["ko"].hour == 19  # 8pm British Summer Time
    assert todo["hg"] is None and todo["avg"]["H"] == 2.4 and todo["avg"]["O"] is None


def test_block_page_is_not_mistaken_for_results():
    with pytest.raises(http.FetchError):
        results.parse(b"<!DOCTYPE HTML><html>blocked</html>")


def test_betting_sites_are_never_contacted_outside_github(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    for url in ("https://www.football-data.co.uk/x.csv", "https://api.the-odds-api.com/v4/sports?apiKey=SECRET"):
        with pytest.raises(http.FetchError) as e:
            http.get(url)
        assert "SECRET" not in str(e.value)


def _event():
    def book(key, h, over):
        return {"key": key, "title": key, "markets": [
            {"key": "h2h", "outcomes": [{"name": "Arsenal", "price": h}, {"name": "Leeds United", "price": 5.0},
                                        {"name": "Draw", "price": 4.0}]},
            {"key": "totals", "outcomes": [{"name": "Over", "price": over, "point": 2.5},
                                           {"name": "Over", "price": 3.0, "point": 3.5},
                                           {"name": "Under", "price": 2.0, "point": 2.5}]},
            {"key": "h2h_lay", "outcomes": [{"name": "Arsenal", "price": 99}]}]}
    return {"home_team": "Arsenal", "away_team": "Leeds United", "commence_time": "2026-12-20T15:00:00Z",
            "bookmakers": [book("skybet", 1.5, 1.8), book("coral", 1.6, 1.9), book("betfair_ex_uk", 1.9, 2.4)]}


def test_odds_keep_sky_average_and_best():
    (e,) = odds.parse([_event()], "E0", "now")
    h = e["odds"]["H"]
    assert (h["sky"], h["avg"], h["best"], h["book"]) == (1.5, 1.55, 1.6, "coral")
    assert e["odds"]["O"]["best"] == 1.9 and e["a"] == "Leeds"


def test_odds_credits_last_the_month():
    assert odds.affordable(352, dt.date(2026, 12, 19))
    assert not odds.affordable(60, dt.date(2026, 12, 19))
    remaining, day = 500, dt.date(2026, 12, 1)
    for _ in range(31):
        refreshed = False
        for _run in range(3):
            for _lg in range(4):
                if odds.affordable(remaining, day):
                    remaining -= odds.COST
                    refreshed = True
        assert refreshed, f"no odds left on {day}"
        day += dt.timedelta(days=1)
    assert remaining >= 0


def test_refresh_plan():
    soon, later, far = (NOW + dt.timedelta(hours=h) for h in (5, 72, 24 * 9))
    today = NOW.isoformat()
    ks = {"E0": [soon], "E1": [later], "E2": [far], "E3": [later]}
    assert odds.plan(NOW, ks, {"E0": today, "E1": today}) == ["E0", "E3"]


def test_positions_from_formation():
    p = pl.slots([["g"], ["a", "b", "c"], ["rwb", "m1", "m2", "lwb"], ["rw", "st", "lw"]])
    assert (p["a"], p["rwb"], p["m1"], p["rw"], p["st"]) == ("CB", "FB", "CM", "AM", "ST")
    p = pl.slots([["g"], ["rb", "b", "c", "lb"], ["m1", "m2"], ["rw", "am", "lw"], ["st"]])
    assert (p["rb"], p["m1"], p["am"], p["lw"], p["st"]) == ("FB", "CM", "AM", "AM", "ST")


def test_count_chances():
    c = builder.at_least(10, 1.0, 18)
    assert c[0] == 1 and c[10] == pytest.approx(0.5421, abs=1e-3) and c == sorted(c, reverse=True)
    wide = builder.at_least(10, 1.5, 60)
    assert sum(wide[1:]) == pytest.approx(10, abs=0.05) and wide[16] > c[16]


def test_model_learns_strength_and_adds_up():
    rows, up = fake_results(NOW, 2026, [], [])
    rt = model.Ratings(rows, NOW, {})
    for f in up[:10]:
        p = rt.predict(f["h"], f["a"])
        assert p["H"] + p["D"] + p["A"] == pytest.approx(1) and p["O"] + p["U"] == pytest.approx(1)
        assert p["O1"] > p["O"] > p["O3"]
    gaps = [abs(rt.predict(f["h"], f["a"])["H"] - model.fair(f["avg"])["H"]) for f in up]
    assert sum(gaps) / len(gaps) < 0.09  # the made-up prices come from the true strengths


def test_past_test_never_sees_the_future():
    rows, _ = fake_results(NOW, 2026, [], [])
    cut = dt.datetime(2026, 10, 1, tzinfo=dt.UTC)
    a = model.Ratings(rows, cut, {}).goals("Ashford", "Barton")
    b = model.Ratings([r for r in rows if r["ko"] < cut], cut, {}).goals("Ashford", "Barton")
    assert a == pytest.approx(b)


def test_shots_make_the_ratings_better():
    rows, _ = fake_results(NOW, 2026, [], [])  # made-up shots reflect each team's true strength
    loss = {}
    for mix in (0.0, 0.7):
        xs = [-math.log(p[next(s for s in "HDA" if model.outcome(g)[s])]) for g, p, _ in model.walk(rows, {2026}, mix=mix)]
        loss[mix] = sum(xs) / len(xs)
    assert loss[0.7] < loss[0.0]


def test_ratings_find_rest_and_home_effects():
    """Build results where each effect is known, and check that the ratings recover it."""
    import numpy as np
    rng, clubs = np.random.default_rng(5), [f"T{i}" for i in range(20)]
    rows, start = [], dt.datetime(2024, 8, 1, 15, tzinfo=dt.UTC)
    for i in range(3000):
        h, a = rng.choice(20, 2, replace=False)
        rest = float(rng.integers(-4, 5))
        lift = 0.05 * rest + (0.35 if h == 0 else 0)
        rows.append({"lg": "E0", "ko": start + dt.timedelta(hours=6 * i), "h": clubs[h], "a": clubs[a], "rest": rest,
                     "hg": int(rng.poisson(1.5 * math.exp(lift))), "ag": int(rng.poisson(1.2 * math.exp(-lift)))})
    asof = rows[-1]["ko"] + dt.timedelta(days=1)
    rt = model.Ratings(rows, asof, {}, mix=0, half_life=5000, summer=0, form=0, rest=True, home_ridge=10)
    assert rt.rest == pytest.approx(0.05, abs=0.01)
    assert int(np.argmax(rt.own)) == rt.teams["T0"] and rt.own[rt.teams["T0"]] > 0.15
    tired, fresh = rt.predict("T1", "T2", -4)["H"], rt.predict("T1", "T2", 4)["H"]
    assert fresh > tired + 0.05


def test_rest_is_counted_from_each_sides_last_match():
    day = lambda d: dt.datetime(2026, 9, 1, 15, tzinfo=dt.UTC) + dt.timedelta(days=d)
    g = [{"h": "A", "a": "B", "ko": day(0)}, {"h": "C", "a": "D", "ko": day(3)}, {"h": "C", "a": "A", "ko": day(6)},
         {"h": "B", "a": "C", "ko": day(40)}, {"h": "B", "a": "D", "ko": day(41)}]
    model.mark_rest(g[::-1])
    assert [x["rest"] for x in g] == [0, 0, -3, 0, -6]


def test_margin_removal():
    p = model.fair({"H": 1.25, "D": 6.0, "A": 11.0, "O": 1.6, "U": 2.3})
    assert p["H"] + p["D"] + p["A"] == pytest.approx(1) and p["O"] + p["U"] == pytest.approx(1)
    plain = {s: (1 / o) / (1 / 1.25 + 1 / 6 + 1 / 11) for s, o in (("H", 1.25), ("A", 11.0))}
    assert p["H"] > plain["H"] and p["A"] < plain["A"]  # long shots carry more of the margin


def test_goals_agree_with_the_prices():
    true = model.markets(1.9, 0.8)
    lh, la = model.implied_goals({s: true[s] for s in "HDAOU"}, (1.3, 1.3), 0.0)
    assert (lh, la) == pytest.approx((1.9, 0.8), abs=0.01)


def test_tips_need_our_stats_to_beat_the_average_price():
    assert model.is_tip(0.55, 0.50, 2.0)
    assert not model.is_tip(0.51, 0.50, 2.0)   # not enough in it
    assert not model.is_tip(0.80, 0.50, 2.0)   # so far off that the price probably knows more
    assert not model.is_tip(0.20, 0.10, 9.0)   # long shot


def test_fixtures_merge_by_club_and_drop_started_games():
    _, csv_rows = results.parse(CSV)
    live = odds.parse([_event()], "E0", NOW.isoformat())
    sched = [{"id": "1", "ko": dt.datetime(2026, 12, 20, 15, tzinfo=dt.UTC), "period": "PreMatch",
              "h": "Arsenal", "a": "Leeds"}]
    out = build.merge_fixtures(NOW, sched, [csv_rows], live)
    assert [(f["h"], f["src"], f.get("pl")) for f in out] == [("Arsenal", "live", "1"), ("Derby", "daily averages", None)] \
        or [(f["h"]) for f in out] == ["Derby", "Arsenal"]
    assert build.merge_fixtures(NOW + dt.timedelta(days=2), sched, [csv_rows], live) == []


def _matches(n=240):
    import random
    rng, teams, out = random.Random(3), [f"T{i}" for i in range(10)], []
    for i in range(n):
        h, a = rng.sample(range(10), 2)
        side = lambda t: {"corners": sum(rng.random() < 0.2 + 0.06 * t for _ in range(10)), "cards": rng.randint(0, 4),
                          "shots": 12, "sot": 4, "fouls": 10, "pos": {}, "subs": [], "carded": [], "scored": []}
        out.append({"id": str(i), "ko": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", "season": 2026, "h": teams[h],
                    "a": teams[a], "hg": 1, "ag": 1, "ref": "R", "home": side(h), "away": side(a)})
    return out


def test_check_spots_real_patterns_and_noise():
    c = builder.check(_matches())
    assert c["corners|h"]["gain"] > 0.02   # corners depend on the team here
    assert c["cards|h"]["gain"] < 0.02     # cards are pure chance here


def test_failed_bet_types_are_not_suggested():
    ms = _matches()
    r = builder.Rates(ms, 2026)
    pr = builder.PlayerRates({})
    link = together.learn(ms, lambda m: r.expected(m["h"], m["a"]))
    fx, _ = builder.fixture("T9", "T0", "R", r, pr, {}, (1, 1), (1.5, 1.2), link)
    good = {f"{s}|{w}": {"gain": 1} for s in ("corners", "cards") for w in "tha"}
    legs = builder.all_legs(fx, "T9", "T0", {}, r, pr, good)
    assert any(x["key"].startswith("corners|h") for x in builder.stand_outs(legs))
    assert builder.all_legs(fx, "T9", "T0", {}, r, pr, {}) == []


def test_picks_are_few_varied_likely_and_out_of_the_ordinary():
    rng = random.Random(4)
    legs = [{"key": f"{s}|p{i}|{n}", "p": (p := rng.uniform(0.3, 0.99)), "usual": p * rng.uniform(0.6, 1.2), "group": f"p{i}",
             "kind": "player", "why": ""} for i in range(12) for s in ("shots", "fouls", "fouled") for n in (1, 2)]
    legs += [{"key": f"{s}|{w}|5", "p": 0.8, "usual": 0.4, "group": f"{s}-{w}", "kind": "team", "why": ""}
             for s in ("corners", "tshots", "cards") for w in "ha"]
    got = builder.stand_outs(legs)
    kinds = [x["key"].split("|")[0] for x in got]
    assert len(got) == builder.PICKS and [x["p"] for x in got] == sorted((x["p"] for x in got), reverse=True)
    assert all(0.6 <= x["p"] <= 0.92 and x["p"] > x["usual"] for x in got)
    assert max(kinds.count(k) for k in kinds) <= 2 and sum(k in together.TEAM_BETS for k in kinds) <= 2
    names = [x["key"].split("|")[1] for x in got if x["key"].split("|")[1].startswith("p")]
    assert len(set(names)) == len(names)


def test_players_get_more_shots_at_home():
    ms = _matches()
    for m in ms:
        m["home"] |= {"shots": 15, "sot": 5}
        m["away"] |= {"shots": 10, "sot": 4}
    r = builder.Rates(ms, 2026)
    link = together.learn(ms, lambda m: r.expected(m["h"], m["a"]))
    one = {"mins": 900, "starts": 10, "apps": 10, "shots": 20, "sot": 8, "goals": 2, "fouls": 10, "fouled": 10, "yel": 2, "xg": 2,
           "last": None, "pos": "ST", "status": "a", "reg": True}
    table = {t: {**one, "id": t, "team": t} for t in ("T1", "T2")}
    fx, _ = builder.fixture("T1", "T2", "R", r, builder.PlayerRates(table), table, (1, 1), (1.5, 1.2), link)
    home, away = (builder.means(x) for x in fx["players"])
    assert home["shots"] / away["shots"] == pytest.approx(1.5, abs=0.05)
    assert home["sot"] / away["sot"] == pytest.approx(1.25, abs=0.05)


def test_a_few_clean_games_do_not_make_a_player_unbookable():
    def p(i, yel, mins=810):
        return {"pos": "FB", "mins": mins, "shots": 5, "sot": 1, "goals": 0, "fouls": 9, "fouled": 9, "yel": yel, "xg": 0, "last": None}
    table = {str(i): p(i, 2) for i in range(40)} | {"clean": p(99, 0)}
    pr = builder.PlayerRates(table)
    usual = pr.norm["FB", "yel"]
    assert 0.6 * usual < pr.per90(table["clean"], "yel") < usual


def test_player_totals_must_add_up_to_their_teams():
    side = {"shots": 10, "sot": 4, "fouls": 10}
    ms = [{"season": 2025, "home": side, "away": side}] * 60
    fine = {"a": {"shots": 1200, "sot": 480, "fouls": 1190}}
    assert pl.mismatches(fine, ms, 2025) == []
    assert "shots" in pl.mismatches({"a": {**fine["a"], "shots": 850}}, ms, 2025)[0]
