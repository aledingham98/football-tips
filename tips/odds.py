"""Live prices from The Odds API: Sky Bet, the UK average and the best on offer.

The free plan allows 500 credits a month and each league refresh costs 2
(match result + goals). ``plan`` decides which leagues are worth refreshing.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import os
import statistics
from pathlib import Path

from tips.http import FetchError, get_json
from tips.names import club

API = "https://api.the-odds-api.com/v4/sports"
SPORTS = {"E0": "soccer_epl", "E1": "soccer_efl_champ",
          "E2": "soccer_england_league1", "E3": "soccer_england_league2"}
COST = 2
DAILY = COST * len(SPORTS)
CACHE = Path("cache/odds.json")
EXCHANGES = ("betfair_ex_uk", "matchbook", "smarkets")  # quoted before commission


def affordable(remaining: int, today: dt.date) -> bool:
    """Keep enough back for one full refresh on every remaining day of the month."""
    days_after = calendar.monthrange(today.year, today.month)[1] - today.day
    return remaining - COST >= days_after * DAILY * 0.75


def plan(now: dt.datetime, kickoffs: dict[str, list[dt.datetime]],
         fetched: dict[str, str]) -> list[str]:
    """Once a day for leagues playing within a week; more often close to kick-off."""
    want = []
    for lg in SPORTS:
        gaps = [(k - now).total_seconds() / 3600 for k in kickoffs.get(lg, [])]
        gaps = [g for g in gaps if g > 0]
        last = fetched.get(lg)
        if not gaps or min(gaps) > 24 * 7:
            continue
        done_today = last and dt.datetime.fromisoformat(last).date() == now.date()
        if not done_today or min(gaps) < 30:
            want.append(lg)
    return want


def parse(payload: list[dict], lg: str, fetched: str) -> list[dict]:
    out = []
    for ev in payload:
        prices: dict[str, list[tuple[float, str, str]]] = {}
        names = {ev.get("home_team"): "H", ev.get("away_team"): "A", "Draw": "D"}
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for oc in mk.get("outcomes", []):
                    if mk.get("key") == "h2h":
                        sel = names.get(oc.get("name"))
                    elif mk.get("key") == "totals" and oc.get("point") == 2.5:
                        sel = {"Over": "O", "Under": "U"}.get(oc.get("name"))
                    else:
                        sel = None
                    if sel and (oc.get("price") or 0) > 1:
                        prices.setdefault(sel, []).append((oc["price"], bk["key"], bk.get("title", bk["key"])))
        odds = {}
        for sel, ps in prices.items():
            books = [p for p in ps if p[1] not in EXCHANGES] or ps
            best = max(books)
            odds[sel] = {
                "avg": round(statistics.fmean(p[0] for p in books), 2),
                "best": best[0], "book": best[2], "n": len(books),
                "sky": next((p[0] for p in books if p[1] == "skybet"), None),
            }
        if {"H", "D", "A"} <= odds.keys():
            out.append({"lg": lg, "ko": ev["commence_time"].replace("Z", "+00:00"),
                        "h": club(ev["home_team"]), "a": club(ev["away_team"]),
                        "odds": odds, "fetched": fetched})
    return out


def load(now: dt.datetime, extra_kickoffs: dict[str, list[dt.datetime]]) -> tuple[list[dict], dict, list[str]]:
    key = os.environ.get("THE_ODDS_API_KEY", "")
    store = json.loads(CACHE.read_text()) if CACHE.exists() else {"events": {}, "fetched": {}}
    problems: list[str] = []
    info = {"remaining": store.get("remaining"), "fetched": store["fetched"], "refreshed": []}
    if not key:
        return _live(store, now), info, ["No odds key set, so prices are daily averages only"]

    kickoffs = {lg: list(v) for lg, v in extra_kickoffs.items()}
    remaining = None
    for lg, sport in SPORTS.items():  # listing events is free
        try:
            evs, h = get_json(f"{API}/{sport}/events?apiKey={key}")
            kickoffs.setdefault(lg, []).extend(
                dt.datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) for e in evs)
            remaining = int(float(h.get("x-requests-remaining", remaining or 0)))
        except FetchError as e:
            problems.append(f"Fixture list for {sport}: {e}")
    for lg in plan(now, kickoffs, store["fetched"]):
        if remaining is not None and not affordable(remaining, now.date()):
            problems.append("Saving odds credits: showing the last prices fetched")
            break
        try:
            body, h = get_json(f"{API}/{SPORTS[lg]}/odds?apiKey={key}&regions=uk"
                               "&markets=h2h,totals&oddsFormat=decimal&dateFormat=iso", tries=2)
        except FetchError as e:
            problems.append(f"Odds for {SPORTS[lg]}: {e}")
            continue
        stamp = now.isoformat(timespec="seconds")
        store["events"][lg] = parse(body, lg, stamp)
        store["fetched"][lg] = stamp
        info["refreshed"].append(lg)
        remaining = int(float(h.get("x-requests-remaining", remaining or 0)))
    store["remaining"] = info["remaining"] = remaining
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(store))
    return _live(store, now), info, problems


def _live(store: dict, now: dt.datetime) -> list[dict]:
    return [e for evs in store["events"].values() for e in evs
            if dt.datetime.fromisoformat(e["ko"]) > now]
