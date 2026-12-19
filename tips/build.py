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
        for t, o, v, f, a in ((r["h"], r["a"], "H", r["hg"], r["ag"]), (r["a"], r["h"], "A", r["ag"], r["hg"])):
            if t in teams:
                out[t].append({"d": r["ko"].date().isoformat(), "o": o, "v": v, "f": f, "a": a})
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


def assess(fx: dict, rt: model.Ratings) -> None:
    """Our chances for a match, and the market's, which are kept in the record but not shown."""
    avg = {s: o["avg"] for s, o in fx["odds"].items()}
    ours, mk = rt.predict(fx["h"], fx["a"], fx["rest"]), model.market_view(avg, rt, fx["h"], fx["a"])
    for x in (ours, mk):
        if x:
            x["HD"], x["DA"] = x["H"] + x["D"], x["A"] + x["D"]
    fx["p"] = {s: round(v, 4) for s, v in ours.items()}
    fx["mk"] = {s: round(v, 4) for s, v in mk.items()}
    fx["goals"] = [round(g, 2) for g in rt.goals(fx["h"], fx["a"], fx["rest"])]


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
    history.record_odds(live, info["refreshed"], now, root)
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
    for f in fixtures:
        f["h2h"] = meetings[frozenset((f["h"], f["a"]))][-6:]
        assess(f, rt)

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
            bb, _ = builder.fixture(f["h"], f["a"], ref, rates, pr, table, ratio, tuple(g), link)
            bb["picks"] = builder.stand_outs(builder.all_legs(bb, f["h"], f["a"], table, rates, pr, checked))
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
    record = history.record_predictions(fixtures, rows, ms, games, season, now, root)
    return {
        "built": now.isoformat(timespec="seconds"), "demo": demo, "season": season,
        "problems": problems, "odds": info, "resultsTo": {lg: max((r["ko"].date().isoformat() for r in rows if r["lg"] == lg), default=None)
                                    for lg in results.LEAGUES},
        "record": record, "gamesLogged": len(games), "fixtures": fixtures,
        "teams": {t: {**tables.get(t, {"lg": tiers.get(t)}), "recent": g} for t, g in recent.items()},
        "pl": plx,
    }


def for_phone(data: dict) -> dict:
    """Only what the app shows: Premier League games, and the clubs in them."""
    fixtures = [{k: f[k] for k in ("id", "h", "a", "ko", "p", "goals", "h2h", "bb")} for f in data["fixtures"] if "bb" in f]
    clubs = {t for f in fixtures for t in (f["h"], f["a"])}
    return {**{k: data[k] for k in ("built", "demo", "problems", "record", "pl")}, "fixtures": fixtures,
            "teams": {t: x for t, x in data["teams"].items() if t in clubs}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="made-up odds and lower-league results")
    args = ap.parse_args()
    data = run(dt.datetime.now(dt.UTC), args.demo)
    OUT.write_text(json.dumps(for_phone(data), separators=(",", ":"), ensure_ascii=False))
    # Counts only: no prices or tips in the log.
    fx = data["fixtures"]
    print(f"{len(fx)} fixtures: " + ", ".join(
        f"{n} {sum(f['lg'] == lg for f in fx)} ({sum(f['lg'] == lg and f['src'] == 'live' for f in fx)} live, "
        f"{sum(f['lg'] == lg and any(o['sky'] for o in f['odds'].values()) for f in fx)} with Sky Bet)"
        for lg, n in results.LEAGUES.items()))
    print("results up to", data["resultsTo"])
    picks = [f["bb"]["picks"] for f in fx if "bb" in f]
    print(f"picks: {sum(map(len, picks))} over {len(picks)} games")
    print("builder check:", json.dumps(data["pl"].get("check")))
    print(f"{len(data['pl'].get('players', {}))} players; odds credits left: {data['odds']['remaining']}; "
          f"refreshed {data['odds']['refreshed']}; file {OUT.stat().st_size // 1024} KB")
    print(f"record: {data['gamesLogged']} player games, {data['record']['games']} predictions marked, "
          f"{data['record']['waiting']} waiting")
    for p in data["problems"]:
        print("::warning::" + p)


if __name__ == "__main__":
    main()
