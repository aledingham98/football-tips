"""Collects everything and writes site/data.json. Run: python -m tips.build [--demo]"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

from tips import builder, history, model, odds, pl, results, together
from tips.http import FetchError

OUT = Path("site/data.json")
BACKTEST = Path("cache/backtest.json")
DAYS_AHEAD = 10


def league_tables(rows: list[dict], season: int) -> dict[str, dict]:
    pts: dict = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))  # pts, gd, gf, played
    for r in rows:
        if r["season"] != season:
            continue
        for t, f, a in ((r["h"], r["hg"], r["ag"]), (r["a"], r["ag"], r["hg"])):
            x = pts[r["lg"]][t]
            x[0] += 3 if f > a else f == a
            x[1] += f - a
            x[2] += f
            x[3] += 1
    out = {}
    for lg, ts in pts.items():
        order = sorted(ts, key=lambda t: (ts[t][0], ts[t][1], ts[t][2]), reverse=True)
        for i, t in enumerate(order, 1):
            out[t] = {"lg": lg, "pos": i, "pts": ts[t][0], "gd": ts[t][1], "p": ts[t][3]}
    return out


def recent_games(rows: list[dict], teams: set[str], keep: int = 20) -> dict[str, list[dict]]:
    """Each team's latest league games, newest last."""
    out: dict[str, list] = defaultdict(list)
    for r in rows:
        c = None if r["hc"] is None or r["ac"] is None else int(r["hc"] + r["ac"])
        k = None if r["hk"] is None or r["ak"] is None else int(r["hk"] + r["ak"])
        for t, o, v, f, a, cf, kf in ((r["h"], r["a"], "H", r["hg"], r["ag"], r["hc"], r["hk"]),
                                      (r["a"], r["h"], "A", r["ag"], r["hg"], r["ac"], r["ak"])):
            if t in teams:
                out[t].append({"d": r["ko"].date().isoformat(), "o": o, "v": v, "f": f, "a": a,
                               "c": c, "k": k, "cf": None if c is None else int(cf),
                               "kf": None if k is None else int(kf)})
    return {t: g[-keep:] for t, g in out.items()}


def merge_pl(rows: list[dict], ms: list[dict]) -> list[dict]:
    """Premier League results arrive first from the Premier League's own feed."""
    have = {(r["season"], r["h"], r["a"]) for r in rows if r["lg"] == "E0"}
    none = {s: None for s in "HDAOU"}
    extra = [{"lg": "E0", "ko": dt.datetime.fromisoformat(m["ko"]), "h": m["h"], "a": m["a"],
              "hg": m["hg"], "ag": m["ag"], "ref": m["ref"], "season": m["season"],
              "hc": m["home"]["corners"], "ac": m["away"]["corners"],
              "hk": m["home"]["cards"], "ak": m["away"]["cards"],
              "hs": m["home"]["shots"], "as": m["away"]["shots"],
              "hst": m["home"]["sot"], "ast": m["away"]["sot"], "avg": none, "max": none}
             for m in ms if (m["season"], m["h"], m["a"]) not in have]
    return sorted(rows + extra, key=lambda r: r["ko"])


def merge_fixtures(now: dt.datetime, sched: list[dict], csv_rows: list[dict],
                   live: list[dict]) -> list[dict]:
    """One entry per upcoming match, with the freshest prices we have for it."""
    out: dict[tuple, dict] = {}
    end = now + dt.timedelta(days=DAYS_AHEAD)

    def slot(lg, h, a, ko):
        if not now < ko < end:
            return None
        return out.setdefault((lg, h, a), {"lg": lg, "h": h, "a": a, "ko": ko, "odds": {}, "src": None})

    for m in sched:
        if m["period"] == "PreMatch" and (x := slot("E0", m["h"], m["a"], m["ko"])):
            x["pl"] = m["id"]
    for r in csv_rows:
        if x := slot(r["lg"], r["h"], r["a"], r["ko"]):
            x["odds"] = {s: {"avg": v, "best": r["max"][s] or v, "book": None, "sky": None}
                         for s, v in r["avg"].items() if v}
            x["src"] = "daily averages"
    for e in live:
        ko = dt.datetime.fromisoformat(e["ko"])
        if x := slot(e["lg"], e["h"], e["a"], ko):
            x["odds"] = {**x["odds"], **e["odds"]}
            x["src"], x["fetched"] = "live", e["fetched"]
            if "pl" not in x:
                x["ko"] = ko
    return sorted(out.values(), key=lambda x: (x["ko"], x["lg"], x["h"]))


def _form(games: list[dict], n: int = 6) -> list[dict]:
    return games[-n:]


def _won(g: dict) -> str:
    return "W" if g["f"] > g["a"] else "L" if g["f"] < g["a"] else "D"


_GOALS = {"O": (lambda f, a: f + a > 2, "had 3 or more goals"), "U": (lambda f, a: f + a < 3, "had 2 or fewer goals"),
          "O1": (lambda f, a: f + a > 1, "had 2 or more goals"), "B": (lambda f, a: f > 0 and a > 0, "saw both teams score")}


def reasons(sel: str, fx: dict, recent: dict, h2h: list[dict]) -> list[str]:
    """Plain facts from the results that bear on one selection."""
    h, a = fx["h"], fx["a"]
    out = []
    if sel in _GOALS:
        test, words = _GOALS[sel]
        for t in (h, a):
            gs = recent.get(t, [])[-10:]
            if len(gs) >= 5:
                out.append(f"{sum(test(g['f'], g['a']) for g in gs)} of {t}'s last {len(gs)} {words}")
        if len(h2h) >= 3:
            out.append(f"{sum(test(m['hg'], m['ag']) for m in h2h)} of the last {len(h2h)} meetings {words}")
        return out
    lands = {"H": "W", "A": "L", "D": "D", "HD": "WD", "DA": "LD"}[sel]  # seen from the home side
    flip = {"W": "L", "L": "W", "D": "D"}
    words = {"W": "won", "L": "lost", "D": "drawn", "WD": "avoided defeat in", "LD": "failed to win"}
    for t, v, good in ((h, "H", lands), (a, "A", "".join(flip[x] for x in lands))):
        gs = [g for g in recent.get(t, []) if g["v"] == v][-8:]
        if len(gs) >= 4:
            out.append(f"{t} have {words[good]} {sum(_won(g) in good for g in gs)} of their last {len(gs)} "
                       f"{'at home' if v == 'H' else 'away'}")
    if len(h2h) >= 3 and sel != "D":
        back = h if "H" in sel else a
        n = sum((m["hg"] > m["ag"]) == (m["h"] == back) for m in h2h if m["hg"] != m["ag"])
        drew = sum(m["hg"] == m["ag"] for m in h2h)
        out.append(f"{back} won {n} of the last {len(h2h)} meetings" + (f" and drew {drew}" if len(sel) == 2 else ""))
    return out


RESULT = ("H", "D", "A", "HD", "DA")
# Bets that cannot both land, so one game never suggests two of them.
CLASH = {"H": "D A DA", "D": "H A", "A": "H D HD", "HD": "A", "DA": "H", "O": "U", "U": "O", "O1": "", "B": ""}


def clashes(s: str, others) -> bool:
    return any(s in CLASH[o].split() for o in others)


def assess(fx: dict, rt: model.Ratings, recent: dict, h2h: list[dict]) -> None:
    """Our chances for a match, the market's, and the bets worth suggesting."""
    avg = {s: o["avg"] for s, o in fx["odds"].items()}
    ours, mk = rt.predict(fx["h"], fx["a"], fx["rest"]), model.market_view(avg, rt, fx["h"], fx["a"])
    for x in (ours, mk):
        if x:
            x["HD"], x["DA"] = x["H"] + x["D"], x["A"] + x["D"]
    fx["p"] = {s: round(v, 4) for s, v in ours.items()}
    fx["mk"] = {s: round(v, 4) for s, v in mk.items()}
    fx["goals"] = [round(g, 2) for g in rt.goals(fx["h"], fx["a"], fx["rest"])]
    fx["tips"] = sorted(
        ({"s": s, "edge": round(ours[s] * avg[s] - 1, 4), "why": reasons(s, fx, recent, h2h)}
         for s in avg if s in mk and model.is_tip(ours[s], mk[s], avg[s])), key=lambda x: -x["edge"])
    picks = [s for s in "HAOU" if s in avg]
    if picks:
        s = max(picks, key=lambda s: ours[s])
        fx["pick"] = {"s": s, "why": reasons(s, fx, recent, h2h)}
    fx["best"] = best_options(fx, recent, h2h)


def best_options(fx: dict, recent: dict, h2h: list[dict]) -> list[dict]:
    """Up to three match bets: where our stats beat the price, the likeliest, and a safer one."""
    p, out = fx["p"], []
    if fx["tips"]:
        out.append({"kind": "tip", "s": fx["tips"][0]["s"], "why": fx["tips"][0]["why"]})
    pick = fx.get("pick")
    if pick and p[pick["s"]] >= 0.5 and not clashes(pick["s"], [x["s"] for x in out]) \
            and pick["s"] not in [x["s"] for x in out]:
        out.append({"kind": "likely", **pick})
    used = {x["s"] in RESULT for x in out}
    rest = [s for s in ("HD", "DA", "O1", "B", "U") if 0.58 <= p[s] <= 0.9 and p[s] > builder.USUAL[s] * 1.04
            and (s in RESULT) not in used]
    if not out and not rest:
        rest = [max(("HD", "DA", "O1"), key=lambda s: p[s] / builder.USUAL[s])]
    if rest:
        s = max(rest, key=lambda s: p[s] / builder.USUAL[s] * p[s])
        out.append({"kind": "safer", "s": s, "why": reasons(s, fx, recent, h2h)})
    return out


def run(now: dt.datetime, demo: bool = False) -> dict:
    today = now.date()
    season = results.season_start(today)
    problems: list[str] = []

    sched, ms, players_now, players_last, news = [], [], {}, {}, {}
    try:
        sched = pl.schedule(season)
        ms, p = pl.matches(sched + pl.schedule(season - 1))
        problems += p
        players_now, players_last = pl.players(season), pl.players(season - 1)
        problems += pl.mismatches(players_last, ms, season - 1)
    except (FetchError, KeyError) as e:
        problems.append(f"Premier League stats: {e}")
    try:
        news = pl.availability()
    except (FetchError, KeyError) as e:
        problems.append(f"Injury news: {e}")

    root = history.ROOT
    if demo:
        from tests.fake import fake_odds, fake_results
        from tests.replay import replay
        rows, csv_rows = fake_results(now, season, sched, ms)
        live, info = fake_odds(now, csv_rows), {"remaining": None, "fetched": {}, "refreshed": []}
    else:
        rows, csv_rows, p = results.load(today)
        problems += p
        kick: dict[str, list] = defaultdict(list)
        for r in csv_rows:
            kick[r["lg"]].append(r["ko"])
        live, info, p = odds.load(now, kick)
        problems += p
    if not rows and not ms:
        raise SystemExit("No results from any source: keeping the previous version of the app")
    rows = merge_pl(rows, ms)

    fixtures = merge_fixtures(now, sched, csv_rows, live)
    if demo:
        root = Path("cache/demo-history")
        games = replay(ms, season, root)
    else:
        playing = {t for m in sched if m["period"] not in ("PreMatch", "FullTime") and m["ko"] < now
                   for t in (m["h"], m["a"])}
        games = history.record_players(players_now, ms, season, playing, root) if ms and players_now else []
    prices = history.record_odds(live, info["refreshed"], now, root)
    tiers = {t: f["lg"] for f in fixtures for t in (f["h"], f["a"])}
    model.mark_rest([*rows, *fixtures])
    rt = model.Ratings(rows, now, tiers)
    unknown = sorted({t for f in fixtures for t in (f["h"], f["a"])
                      if not any(t in (r["h"], r["a"]) for r in rows[-4000:])})
    if unknown:
        problems.append("No results found for: " + ", ".join(unknown))

    tables = league_tables(rows, season)
    recent = recent_games(rows, set(tables) | set(tiers))
    meetings: dict[frozenset, list] = defaultdict(list)
    for r in rows:
        meetings[frozenset((r["h"], r["a"]))].append(
            {"d": r["ko"].date().isoformat(), "h": r["h"], "a": r["a"], "hg": r["hg"], "ag": r["ag"]})
    if BACKTEST.exists() and not demo:
        bt = json.loads(BACKTEST.read_text())
    else:
        bt = {}
    stale = bt.get("v") != model.VERSION or bt["run"] < (today - dt.timedelta(days=6)).isoformat()
    if stale and any(r["avg"]["H"] for r in rows):
        bt = model.backtest(rows, now, seasons=1 if demo else 2)
        if not demo:
            BACKTEST.write_text(json.dumps(bt))

    for f in fixtures:
        h2h = meetings[frozenset((f["h"], f["a"]))][-6:]
        f["h2h"] = h2h
        assess(f, rt, recent, h2h)

    plx: dict = {}
    if ms:
        rates = builder.Rates(ms, season)
        table = builder.player_table(players_now, players_last, news, ms, season, games)
        pr = builder.PlayerRates(table)
        checked = builder.check(ms)
        link = together.learn(ms, lambda m: rates.expected(m["h"], m["a"], m["ref"], rt.goals(m["h"], m["a"])))
        avg_goals = {}
        for t in {m["h"] for m in ms if m["season"] == season}:
            gs = [(m["hg"] if m["h"] == t else m["ag"]) for m in ms
                  if m["season"] == season and t in (m["h"], m["a"])]
            avg_goals[t] = (sum(gs) + 8 * 1.4) / (len(gs) + 8)
        for f in fixtures:
            if not f.get("pl"):
                continue
            try:
                ref = pl.referee(f["pl"])
            except FetchError:
                ref = ""
            g = f["goals"]
            ratio = (g[0] / avg_goals.get(f["h"], 1.4), g[1] / avg_goals.get(f["a"], 1.4))
            bb, played = builder.fixture(f["h"], f["a"], ref, rates, pr, table, ratio, tuple(g), link)
            legs = builder.all_legs(bb, f["h"], f["a"], f["p"], table, rates, pr, checked)
            shown = [x["s"] for x in f["best"]]
            legs = [x for x in legs if not (x["key"].startswith("res|") and clashes(x["key"].split("|")[1], shown))]
            bb["legs"], bb["ready"] = builder.suggest(legs), builder.ready_made(legs, played, bb["players"])
            f["bb"] = bb
        refs = defaultdict(lambda: [0, 0])
        for m in ms:
            refs[m["ref"]][0] += 1
            refs[m["ref"]][1] += m["home"]["cards"] + m["away"]["cards"]
        plx = {
            "teams": builder.team_table(ms, season), "pos": builder.position_cards(ms, season),
            "posNames": pl.POSITIONS, "players": table,
            "refs": {r: {"n": n, "avg": round(k / n, 2)} for r, (n, k) in refs.items() if r},
            "mean": {s: round(rates.mean["home", s] + rates.mean["away", s], 2) for s in builder.TEAM_STATS},
            "check": checked, "link": {**link, "booked": together.BOOKED.tolist()}, "playerCheck": builder.check_players(ms), "latest": ms[-1]["ko"],
        }

    for f in fixtures:
        f["id"] = f"{f['lg']}-{f['h']}-{f['a']}"
        f["ko"] = f["ko"].isoformat()
        f["moves"] = history.movement(prices.get(f["id"], []), now)
    record = history.record_predictions(fixtures, rows, ms, games, season, now, root)
    return {
        "built": now.isoformat(timespec="seconds"), "demo": demo, "season": season,
        "leagues": results.LEAGUES, "problems": problems,
        "odds": info, "resultsTo": {lg: max((r["ko"].date().isoformat() for r in rows if r["lg"] == lg), default=None)
                                    for lg in results.LEAGUES},
        "test": bt, "record": record, "gamesLogged": len(games), "fixtures": fixtures,
        "teams": {t: {**tables.get(t, {"lg": tiers.get(t)}), "recent": g} for t, g in recent.items()},
        "pl": plx,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="made-up odds and lower-league results")
    args = ap.parse_args()
    data = run(dt.datetime.now(dt.UTC), args.demo)
    OUT.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    # Counts only: no prices or tips in the log.
    fx = data["fixtures"]
    print(f"{len(fx)} fixtures: " + ", ".join(
        f"{n} {sum(f['lg'] == lg for f in fx)} ({sum(f['lg'] == lg and f['src'] == 'live' for f in fx)} live, "
        f"{sum(f['lg'] == lg and any(o['sky'] for o in f['odds'].values()) for f in fx)} with Sky Bet)"
        for lg, n in data["leagues"].items()))
    print("results up to", data["resultsTo"])
    print("test on past seasons:", json.dumps(data["test"]))
    print("builder check:", json.dumps(data["pl"].get("check")))
    print(f"{len(data['pl'].get('players', {}))} players; odds credits left: {data['odds']['remaining']}; "
          f"refreshed {data['odds']['refreshed']}; file {OUT.stat().st_size // 1024} KB")
    print(f"record: {data['gamesLogged']} player games, {data['record']['games']} predictions marked, "
          f"{data['record']['waiting']} waiting")
    for p in data["problems"]:
        print("::warning::" + p)


if __name__ == "__main__":
    main()
