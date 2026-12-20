"""Premier League player stats and chances for bet builder player markets.

Data: ESPN's free match data (site.api.espn.com) gives, for every Premier
League match, each player's start or substitution, shots, shots on target,
fouls committed and won, cards, goals and assists. The Fantasy Premier League
API adds injury and suspension news. Both are downloaded by the GitHub job.

How a player's chance is built, with shots as the example:

    share    = his shots / (his team's shots x his minutes / 90)
               over recent matches, recent ones counting more, and pulled
               towards the average for his position while he has played little
    expected = share x (minutes he plays when he starts / 90)
               x shots the team model expects his team to take in this match
    chance   = P(count >= line), negative binomial with that mean

So a striker facing a weak defence gets more expected shots than usual, and
fouls won depend on how many fouls the opponent tends to commit. Every chance
assumes the player starts.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from .data import USER_AGENT, season_start

ESPN_API = "https://site.api.espn.com/apis/site/v2/sports/soccer"
FPL_API = "https://fantasy.premierleague.com/api"
SLUG = "eng.1"

STATS = ["shots", "sot", "fouls", "fouled", "cards", "goals", "assists"]
COUNT_STATS = ["shots", "sot", "fouls", "fouled"]      # bet on 1+, 2+, 3+
EVENT_STATS = ["cards", "goals", "assists"]            # bet on it happening at all
# ESPN's names for each figure (first one present wins).
ESPN_STAT = {"shots": ["totalShots", "shotsTotal", "shots"], "sot": ["shotsOnTarget", "shotsOnGoal"],
             "fouls": ["foulsCommitted", "fouls"], "fouled": ["foulsSuffered", "wasFouled", "foulsDrawn"],
             "yellow": ["yellowCards"], "red": ["redCards"], "goals": ["totalGoals", "goals"],
             "assists": ["goalAssists", "assists"]}
# The team total each player figure is a share of.
DENOM = {"shots": "t_shots", "sot": "t_sot", "fouls": "t_fouls", "fouled": "o_fouls",
         "cards": "t_cards", "goals": "t_goals", "assists": "t_goals"}
# The team model figure for this match that each player figure scales with.
TEAM_FIGURE = {"shots": ("shots", "own"), "sot": ("sot", "own"), "fouls": ("fouls", "own"),
               "fouled": ("fouls", "opp"), "cards": ("cards", "own"), "goals": ("goals", "own"),
               "assists": ("goals", "own")}
MARKETS = [("shots", 1), ("shots", 2), ("shots", 3), ("sot", 1), ("sot", 2), ("fouls", 1), ("fouls", 2),
           ("fouled", 1), ("fouled", 2), ("cards", 1), ("goals", 1), ("assists", 1)]
GROUPS = ["GK", "DEF", "MID", "FWD"]


# --------------------------------------------------------------------------- download

def _get_json(url: str, dest: Path | None = None, tries: int = 3):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                raw = resp.read()
            data = json.loads(raw)
            if dest is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(dest)
            return data
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def _event_info(e: dict) -> dict | None:
    """The parts of an ESPN scoreboard event we keep."""
    try:
        comp = e["competitions"][0]
        sides = {c.get("homeAway"): c for c in comp["competitors"]}
        st = ((comp.get("status") or e.get("status") or {}).get("type")) or {}
        name = str(st.get("name", "")).upper()
        team = lambda c: c["team"].get("displayName") or c["team"].get("name")
        return {"id": str(e["id"]), "date": e["date"], "home": team(sides["home"]), "away": team(sides["away"]),
                "done": bool(st.get("completed")) and not any(x in name for x in ("POSTPON", "CANCEL", "ABANDON"))}
    except (KeyError, IndexError, TypeError):
        return None


def _months(start: int):
    for k in range(12):
        y, m = start + (6 + k) // 12, (6 + k) % 12 + 1   # July of `start` to June of the next year
        first = dt.date(y, m, 1)
        last = (first + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
        yield first, last


def download(raw_dir: Path, first_season: int, today: dt.date | None = None, log=print,
             pause: float = 0.15) -> None:
    """List the Premier League matches from `first_season` on and fetch the match sheet of each finished one.

    A month's list is kept once the month is over; a match sheet is kept for good.
    """
    today = today or dt.date.today()
    base = Path(raw_dir) / "espn" / SLUG
    idx_path = base / "events.json"
    events = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    for start in range(first_season, season_start(today) + 1):
        n_season = 0
        for first, last in _months(start):
            if first > today + dt.timedelta(days=14):
                break
            final = last < today - dt.timedelta(days=3)
            dest = base / "scoreboard" / f"{first:%Y%m}.json"
            url = f"{ESPN_API}/{SLUG}/scoreboard?dates={first:%Y%m%d}-{last:%Y%m%d}&limit=500"
            try:
                data = json.loads(dest.read_text()) if dest.exists() and final else _get_json(url, dest, tries=1)
            except Exception:
                data = {}  # ESPN may not take a date range: ask day by day instead
            found = [i for i in map(_event_info, data.get("events") or []) if i and first <= _day(i) <= last]
            if not found and first.month not in (6, 7) and first <= today:
                found = _by_day(base, first, min(last, today + dt.timedelta(days=14)), today, log)
            for i in found:
                events[i["id"]] = i
            n_season += len(found)
        log(f"ESPN: {n_season} Premier League matches listed for {start}-{str(start + 1)[2:]}")
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(events))

    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=4)
    todo = sorted((i for i in events.values() if i["done"] and _kickoff(i) < cutoff
                   and not (base / "summaries" / f"{i['id']}.json").exists()), key=lambda i: i["date"])
    log(f"ESPN: fetching {len(todo)} new match sheets")
    fails = 0
    for i in todo:
        try:
            _get_json(f"{ESPN_API}/{SLUG}/summary?event={i['id']}", base / "summaries" / f"{i['id']}.json")
        except Exception as exc:
            fails += 1
            log(f"ESPN: could not fetch match {i['id']} ({i['home']} v {i['away']}): {exc}")
            if fails >= 10:
                log("ESPN: too many failures, stopping for now")
                break
        time.sleep(pause)


def _by_day(base: Path, first: dt.date, last: dt.date, today: dt.date, log) -> list[dict]:
    """Fallback when a month query returns nothing: ask day by day."""
    out, d = [], first
    while d <= last:
        dest = base / "scoreboard" / "days" / f"{d:%Y%m%d}.json"
        try:
            if dest.exists() and d < today - dt.timedelta(days=3):
                data = json.loads(dest.read_text())
            else:
                data = _get_json(f"{ESPN_API}/{SLUG}/scoreboard?dates={d:%Y%m%d}", dest)
            out += [i for i in map(_event_info, data.get("events") or []) if i and _day(i) == d]
        except Exception as exc:
            log(f"ESPN: could not list {d}: {exc}")
        d += dt.timedelta(days=1)
    return out


def _kickoff(info: dict) -> dt.datetime:
    return pd.Timestamp(info["date"]).tz_convert("UTC").to_pydatetime() if pd.Timestamp(info["date"]).tzinfo \
        else pd.Timestamp(info["date"]).tz_localize("UTC").to_pydatetime()


def _day(info: dict) -> dt.date:
    return _kickoff(info).date()


def download_news(raw_dir: Path, log=print) -> None:
    """Fantasy Premier League's player list, for injury and suspension news."""
    try:
        _get_json(f"{FPL_API}/bootstrap-static/", Path(raw_dir) / "fpl" / "bootstrap.json")
        log("FPL: downloaded player news")
    except Exception as exc:
        log(f"FPL: could not download player news: {exc}")


# --------------------------------------------------------------------------- parse

def _minute(play) -> int | None:
    txt = str(((play or {}).get("clock") or {}).get("displayValue", ""))
    nums = [int(x) for x in re.findall(r"\d{1,3}", txt)]
    return sum(nums) if nums else None


def _group(pos: dict | None) -> str:
    """Goalkeeper, defender, midfielder or forward from ESPN's position."""
    pos = pos or {}
    name = str(pos.get("name") or pos.get("displayName") or "").lower()
    abbr = str(pos.get("abbreviation") or "").upper().split("-")[0]
    if "substitute" in name or abbr == "SUB":
        return ""
    if "goal" in name or abbr in ("G", "GK"):
        return "GK"
    if "back" in name or "defen" in name:
        return "DEF"
    if "mid" in name:
        return "MID"
    if any(x in name for x in ("forward", "striker", "wing", "attack")):
        return "FWD"
    if abbr.endswith(("D", "B")):
        return "DEF"
    if abbr.endswith("M"):
        return "MID"
    if abbr in ("F", "CF", "ST", "LF", "RF", "LW", "RW", "S"):
        return "FWD"
    return ""


ROLE_ABBR = {"G": "GK", "GK": "GK", "RB": "RB", "RWB": "RB", "LB": "LB", "LWB": "LB", "CB": "CB", "CD": "CB",
             "SW": "CB", "DM": "DM", "CM": "CM", "AM": "AM", "RM": "RW", "RW": "RW", "RF": "RW", "LM": "LW",
             "LW": "LW", "LF": "LW", "F": "ST", "CF": "ST", "ST": "ST", "S": "ST"}
ROLES = ["GK", "RB", "CB", "LB", "DM", "CM", "AM", "RW", "LW", "ST"]


def _role(pos: dict | None) -> str:
    """Exact position (RB, CB, LW, ...) from ESPN's position for that match; blank for substitutes."""
    pos = pos or {}
    n = str(pos.get("name") or pos.get("displayName") or "").lower()
    a = str(pos.get("abbreviation") or "").upper().split("-")[0]
    if "substitute" in n or a == "SUB":
        return ""
    centre = "center" in n or "centre" in n or "central" in n
    side = "" if centre else "R" if "right" in n else "L" if "left" in n else ""
    if "goal" in n:
        return "GK"
    if "back" in n or "defender" in n:
        return side + "B" if side else "CB"
    if "defensive mid" in n:
        return "DM"
    if "attacking mid" in n:
        return "RW" if "right" in n else "LW" if "left" in n else "AM"
    if "mid" in n:
        return side + "W" if side else "CM"
    if "wing" in n:
        return side + "W" if side else "AM"
    if "forward" in n or "striker" in n:
        return side + "W" if side else "ST"
    return ROLE_ABBR.get(a, "")


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def parse_summary(data: dict, info: dict, seen: Counter | None = None) -> list[dict]:
    """One row per player who played, from an ESPN match sheet."""
    rows = []
    rosters = data.get("rosters") or []
    names = [((r.get("team") or {}).get("displayName") or (r.get("team") or {}).get("name")) for r in rosters]
    for k, r in enumerate(rosters):
        side = r.get("homeAway") or ("home" if k == 0 else "away")
        team = names[k] or (info["home"] if side == "home" else info["away"])
        opp = info["away"] if side == "home" else info["home"]
        for p in r.get("roster") or []:
            ath = p.get("athlete") or {}
            if not ath.get("id"):
                continue
            stats = {s.get("name"): s.get("value", s.get("displayValue")) for s in p.get("stats") or []}
            if seen is not None:
                seen.update(stats.keys())
            sin, sout = p.get("subbedIn"), p.get("subbedOut")
            did_in = sin.get("didSub") if isinstance(sin, dict) else bool(sin)
            did_out = sout.get("didSub") if isinstance(sout, dict) else bool(sout)
            subs = [x for x in (sin, sout) if isinstance(x, dict) and x.get("didSub")]
            if not subs:
                subs = [x for x in p.get("plays") or [] if isinstance(x, dict) and x.get("substitution")]
            mins = sorted(m for m in map(_minute, subs) if m is not None)
            starter = bool(p.get("starter"))
            if starter:
                on = 0
                off = (mins[0] if mins else 65) if did_out else 90
            elif did_in:
                on = mins[0] if mins else 70
                off = (mins[1] if len(mins) > 1 else 85) if did_out else 90
            else:
                continue  # unused substitute
            row = {"event": info["id"], "date": info["date"], "home": side == "home",
                   "team_espn": team, "opp_espn": opp, "pid": str(ath["id"]),
                   "name": ath.get("displayName") or ath.get("fullName") or "", "pos": _group(p.get("position")),
                   "role": _role(p.get("position")),
                   "posname": f"{(p.get('position') or {}).get('name')}/{(p.get('position') or {}).get('abbreviation')}",
                   "starter": starter, "minutes": float(max(1, min(off, 90) - min(on, 90)))}
            for ours, theirs in ESPN_STAT.items():
                row[ours] = next((_num(stats[t]) for t in theirs if t in stats), 0.0)
            row["cards"] = float(row["yellow"] + row["red"] > 0)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- team names

ALIAS = {"man utd": "manchester united", "man united": "manchester united", "man city": "manchester city",
         "nott m forest": "nottingham forest", "spurs": "tottenham hotspur", "wolves": "wolverhampton wanderers",
         "sheffield weds": "sheffield wednesday", "west brom": "west bromwich albion", "qpr": "queens park rangers"}


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    s = " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())
    s = ALIAS.get(s, s)
    return " ".join(t for t in s.split() if t not in ("fc", "afc", "the"))


def _sim(a: str, b: str) -> float:
    a, b = _plain(a), _plain(b)
    if not a or not b:
        return 0.0
    ta, tb = set(a.split()), set(b.split())
    contain = len(ta & tb) / min(len(ta), len(tb))
    return max(difflib.SequenceMatcher(None, a, b).ratio(), contain)


def team_map(events: pd.DataFrame, results: pd.DataFrame) -> dict[str, str]:
    """ESPN team name -> football-data name, from matches played on the same day."""
    fd = results[results["div"] == "E0"]
    by_day = {d: g[["home", "away"]].to_numpy() for d, g in fd.groupby(fd["date"].dt.date)}
    votes: dict[str, Counter] = defaultdict(Counter)
    for ev in events.itertuples(index=False):
        cands = [m for k in (-1, 0, 1) for m in by_day.get(ev.day + dt.timedelta(days=k), [])]
        best, score = None, 0.0
        for h, a in cands:
            sh, sa = _sim(ev.home, h), _sim(ev.away, a)
            if min(sh, sa) >= 0.5 and sh + sa > score:
                best, score = (h, a), sh + sa
        if best and score >= 1.3:
            votes[ev.home][best[0]] += 1
            votes[ev.away][best[1]] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}


# --------------------------------------------------------------------------- load

ROW_COLS = ["event", "date", "season", "home", "team", "opp", "team_espn", "opp_espn", "pid", "name", "pos", "role", "posname",
            "starter", "minutes", "shots", "sot", "fouls", "fouled", "yellow", "red", "cards", "goals", "assists"]


def load_rows(raw_dir: Path, results: pd.DataFrame | None = None, log=print) -> pd.DataFrame:
    """Every player appearance in the downloaded match sheets, with team totals, oldest first."""
    base = Path(raw_dir) / "espn" / SLUG
    idx_path = base / "events.json"
    if not idx_path.exists():
        return pd.DataFrame(columns=ROW_COLS)
    events = json.loads(idx_path.read_text())
    rows, seen, broken = [], Counter(), 0
    for eid, info in events.items():
        path = base / "summaries" / f"{eid}.json"
        if not (info.get("done") and path.exists()):
            continue
        try:
            rows += parse_summary(json.loads(path.read_text()), info, seen)
        except Exception:
            broken += 1
    if broken:
        log(f"ESPN: skipped {broken} unreadable match sheets")
    if not rows:
        return pd.DataFrame(columns=ROW_COLS)
    missing = [s for s, names in ESPN_STAT.items() if not any(n in seen for n in names)]
    if missing:
        log(f"ESPN: no data for {', '.join(missing)}; figures seen: {', '.join(sorted(seen))}")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()
    df["season"] = df["date"].apply(lambda d: season_start(d.date()))
    mapping = {}
    if results is not None and len(results):
        ev = pd.DataFrame(list(events.values()))
        ev["day"] = ev["date"].map(lambda s: _day({"date": s}))
        mapping = team_map(ev, results)
        unmapped = sorted(set(df["team_espn"]) - set(mapping))
        if unmapped:
            log(f"ESPN: no football-data name found for {', '.join(unmapped)}")
    df["team"] = df["team_espn"].map(lambda t: mapping.get(t, t))
    df["opp"] = df["opp_espn"].map(lambda t: mapping.get(t, t))
    tot = df.groupby(["event", "team"])[["shots", "sot", "fouls", "cards", "goals"]].sum()
    tot.columns = ["t_" + c for c in tot.columns]
    tot = tot.reset_index()
    opp = tot[["event", "team", "t_fouls"]].rename(columns={"team": "opp", "t_fouls": "o_fouls"})
    df = df.merge(tot, on=["event", "team"], how="left").merge(opp, on=["event", "opp"], how="left")
    df["o_fouls"] = df["o_fouls"].fillna(df["t_fouls"])
    return df.sort_values(["date", "event", "team", "starter"], ascending=[True, True, True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------- model

@dataclass
class PlayerSettings:
    half_life: dict = field(default_factory=lambda: {s: 365.0 for s in STATS})   # days
    prior: dict = field(default_factory=lambda: {s: 5.0 for s in STATS})        # team-matches of pull to the position average
    size: dict = field(default_factory=lambda: {"shots": 6.0, "sot": 8.0, "fouls": 8.0, "fouled": 6.0})
    window_days: int = 760

    @classmethod
    def from_dict(cls, d: dict | None) -> "PlayerSettings":
        d = d or {}
        out = cls()
        for k in ("half_life", "prior", "size"):
            getattr(out, k).update({s: (None if v is None else float(v)) for s, v in (d.get(k) or {}).items()})
        out.window_days = int(d.get("window_days", out.window_days))
        return out


@dataclass
class PlayerFit:
    table: pd.DataFrame            # one row per player: pos, team, name, start_min and share_<stat>
    prior: dict                    # share by position group, per stat
    start_min: dict                # usual minutes for a starter, by position group
    scale: dict                    # ESPN count per football-data count, per team figure
    team_avg: dict                 # average team total per match, per stat (ESPN counts)
    as_of: pd.Timestamp


def _ratio_scale(rows: pd.DataFrame, results: pd.DataFrame | None, as_of, days) -> dict:
    """ESPN and football-data can count shots or cards a little differently: line them up."""
    out = {"shots": 1.0, "sot": 1.0, "fouls": 1.0, "cards": 1.0, "goals": 1.0}
    if results is None:
        return out
    lo = as_of - pd.Timedelta(days=days)
    tg = rows[(rows["date"] < as_of) & (rows["date"] >= lo)].drop_duplicates(["event", "team"])
    fd = results[(results["div"] == "E0") & (results["date"] < as_of) & (results["date"] >= lo)]
    if len(tg) < 40 or len(fd) < 20:
        return out
    fdm = {"shots": np.r_[fd["hs"], fd["as_"]], "sot": np.r_[fd["hst"], fd["ast"]], "fouls": np.r_[fd["hf"], fd["af"]],
           "cards": np.r_[fd["hy"] + fd["hr"].fillna(0), fd["ay"] + fd["ar"].fillna(0)], "goals": np.r_[fd["hg"], fd["ag"]]}
    for k, v in fdm.items():
        m, e = np.nanmean(v) if np.isfinite(v).any() else np.nan, tg[f"t_{k}"].mean()
        if np.isfinite(m) and m > 0 and np.isfinite(e) and e > 0:
            out[k] = float(np.clip(e / m, 0.5, 2.0))
    return out


def fit_players(rows: pd.DataFrame, as_of: pd.Timestamp, ps: PlayerSettings = PlayerSettings(),
                results: pd.DataFrame | None = None) -> PlayerFit:
    win = rows[(rows["date"] < as_of) & (rows["date"] >= as_of - pd.Timedelta(days=ps.window_days))
               & (rows["minutes"] > 0)]
    if win.empty:
        raise ValueError("no player data before this date")
    days = (as_of - win["date"]).dt.days.to_numpy(float)
    expo = win["minutes"].to_numpy(float) / 90
    pid = win["pid"].to_numpy()

    # Position: the group he plays most often when he starts.
    known = win[win["pos"] != ""]
    pos = (known.groupby(["pid", "pos"]).size().reset_index(name="n")
           .sort_values("n").drop_duplicates("pid", keep="last").set_index("pid")["pos"])
    last = win.drop_duplicates("pid", keep="last").set_index("pid")
    table = pd.DataFrame(index=last.index)
    table["name"], table["team"], table["last"] = last["name"], last["team"], last["date"]
    table["pos"] = pos.reindex(table.index).fillna("")
    grp = table["pos"].reindex(pid).to_numpy()

    starts = win[win["starter"]]
    table["start_min"] = starts.groupby("pid").tail(10).groupby("pid")["minutes"].mean().reindex(table.index)
    sm = {g: float(starts[starts["pid"].map(table["pos"]) == g]["minutes"].mean()) for g in GROUPS}
    allm = float(starts["minutes"].mean()) if len(starts) else 80.0
    start_min = {g: (v if np.isfinite(v) else allm) for g, v in sm.items()} | {"": allm}
    table["start_min"] = table["start_min"].fillna(table["pos"].map(start_min)).fillna(allm)

    prior, team_avg = {}, {}
    tg = win.drop_duplicates(["event", "team"])
    for s in STATS:
        w = 0.5 ** (days / ps.half_life[s])
        y = win[s].to_numpy(float)
        den = win[DENOM[s]].to_numpy(float) * expo
        x = pd.Series(w * y).groupby(pid).sum()
        e = pd.Series(w * den).groupby(pid).sum()
        team_avg[s] = float(tg[DENOM[s]].mean())
        overall = float(x.sum() / e.sum()) if e.sum() > 0 else 0.0
        pr = {"": overall}
        for g in GROUPS:
            m = grp == g
            se = (w * den)[m].sum()
            pr[g] = float((w * y)[m].sum() / se) if se > 0 else overall
        prior[s] = pr
        strength = ps.prior[s] * team_avg[s]
        p0 = table["pos"].map(pr).fillna(overall)
        table[f"share_{s}"] = (x.reindex(table.index).fillna(0) + p0 * strength) / (e.reindex(table.index).fillna(0) + strength)
    return PlayerFit(table, prior, start_min, _ratio_scale(rows, results, as_of, ps.window_days), team_avg, as_of)


def team_figures(gm, sm, home: str, away: str, div: str = "E0") -> dict[str, dict]:
    """What the team models expect each side to do in this match (football-data counts)."""
    lh, la = gm.fit.means(home, away, div)
    out = {"home": {"goals": lh}, "away": {"goals": la}}
    for name in ("shots", "sot", "fouls", "cards"):
        fit = sm.fits.get(name)
        if fit is not None and div in fit.home:
            mh, ma = fit.means(home, away, div)
            out["home"][name], out["away"][name] = mh, ma
    return out


def player_means(pf: PlayerFit, figs: dict, side: str, shares: dict, minutes: float) -> dict[str, float]:
    """Expected count of each figure for a player who starts and plays `minutes`."""
    other = "away" if side == "home" else "home"
    out = {}
    for s in STATS:
        fig, whose = TEAM_FIGURE[s]
        src = figs[side] if whose == "own" else figs[other]
        team = src[fig] * pf.scale.get(fig, 1.0) if fig in src else pf.team_avg[s]
        out[s] = float(shares[s] * minutes / 90 * team)
    return out


def p_at_least(mean, k: int, size: float | None):
    mean = np.asarray(mean, float)
    if size is None or not np.isfinite(size):
        return poisson.sf(k - 1, mean)
    return nbinom.sf(k - 1, size, size / (size + mean))


# --------------------------------------------------------------------------- predictions for the app

def _r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def fixture_players(pf: PlayerFit, rows: pd.DataFrame, team: str, figs: dict, side: str, season: int,
                    news: dict, limit: int = 18) -> list[dict]:
    """Players likely to feature for `team`: anyone who started one of its last five matches."""
    hist = rows[rows["date"] < pf.as_of]
    games = hist[hist["team"] == team].drop_duplicates("event")["event"].tolist()[-5:]
    if not games:
        return []
    recent = hist[hist["event"].isin(games) & (hist["team"] == team)]
    st5 = recent[recent["starter"]].groupby("pid").size()
    current = pf.table[pf.table["team"] == team]
    ids = [p for p in st5.index if p in current.index and current.at[p, "pos"] != "GK"]
    mins5 = recent.groupby("pid")["minutes"].sum()
    ids.sort(key=lambda p: (-st5[p], -mins5.get(p, 0)))
    out = []
    by_pid = hist.groupby("pid")
    for p in ids[:limit]:
        t = pf.table.loc[p]
        shares = {s: t[f"share_{s}"] for s in STATS}
        mean = player_means(pf, figs, side, shares, t["start_min"])
        mine = by_pid.get_group(p)
        l5 = mine.tail(5)
        cur = mine[mine["season"] == season]
        out.append({
            "id": p, "n": t["name"], "pos": t["pos"] or "?", "st5": int(st5[p]), "min": int(round(t["start_min"])),
            "x": {s: _r(v) for s, v in mean.items()},
            "l5": {"o": l5["opp"].tolist(), "s": [int(b) for b in l5["starter"]], "m": [int(m) for m in l5["minutes"]],
                   **{s: [int(v) for v in l5[s]] for s in STATS}},
            "ssn": {"ap": int(len(cur)), "st": int(cur["starter"].sum()), "mn": int(cur["minutes"].sum()),
                    **{s: int(cur[s].sum()) for s in STATS}, "yc": int(cur["yellow"].sum()), "rc": int(cur["red"].sum())},
            "news": news.get(p),
        })
    return out


def news_for(raw_dir: Path, players: pd.DataFrame, log=print) -> dict[str, dict]:
    """Injury and suspension flags from Fantasy Premier League, matched to ESPN players by team and name."""
    path = Path(raw_dir) / "fpl" / "bootstrap.json"
    if not path.exists() or players.empty:
        return {}
    try:
        data = json.loads(path.read_text())
        fpl_teams = {t["id"]: t["name"] for t in data["teams"]}
    except Exception as exc:
        log(f"FPL: unreadable player list: {exc}")
        return {}
    ours = sorted(set(players["team"]))
    tmap = {}
    for tid, name in fpl_teams.items():
        best = max(ours, key=lambda o: _sim(name, o), default=None)
        if best is not None and _sim(name, best) >= 0.6:
            tmap[tid] = best
    by_team = defaultdict(list)
    for e in data.get("elements", []):
        if e.get("team") in tmap:
            by_team[tmap[e["team"]]].append(e)
    out, matched = {}, 0
    for pid, r in players.iterrows():
        e = _match_player(r["name"], by_team.get(r["team"], []))
        if e is None:
            continue
        matched += 1
        chance = e.get("chance_of_playing_next_round")
        if e.get("status", "a") != "a" or (chance is not None and chance < 100):
            out[pid] = {"st": e.get("status"), "c": chance, "t": (e.get("news") or "").strip()}
    log(f"FPL: matched {matched} of {len(players)} players, {len(out)} with news")
    return out


def _match_player(name: str, cands: list[dict]) -> dict | None:
    n = _plain(name)
    toks = n.split()
    if not toks or not cands:
        return None
    info = [(c, _plain(f"{c.get('first_name', '')} {c.get('second_name', '')}"), _plain(c.get("web_name", "")),
             _plain(c.get("second_name", "")), _plain(c.get("first_name", ""))) for c in cands]
    for test in (lambda full, web, sec, fst: full == n or web == n,
                 lambda full, web, sec, fst: (sec.split()[-1:] == toks[-1:] or web.split()[-1:] == toks[-1:])
                 and fst[:1] == toks[0][:1],
                 lambda full, web, sec, fst: sec.split()[-1:] == toks[-1:] or web.split()[-1:] == toks[-1:],
                 lambda full, web, sec, fst: bool(web) and set(web.split()) <= set(toks)):
        hit = [c for c, full, web, sec, fst in info if test(full, web, sec, fst)]
        if len(hit) == 1:
            return hit[0]
        if len(hit) > 1:
            return None
    return None


def players_json(rows: pd.DataFrame, season: int, news: dict) -> dict:
    """Each Premier League squad's season record, for the Players screen."""
    cur = rows[rows["season"] == season]
    teams: dict[str, list] = {}
    last = cur.drop_duplicates("pid", keep="last").set_index("pid")
    for pid, g in cur.groupby("pid", sort=False):
        starts = g[g["starter"]]
        roles = starts["role"][starts["role"] != ""]
        teams.setdefault(last.at[pid, "team"], []).append({
            "id": pid, "n": last.at[pid, "name"], "r": roles.value_counts().index[0] if len(roles) else "",
            "ap": int(len(g)), "st": int(len(starts)), "mn": int(g["minutes"].sum()), "bk": int(g["cards"].sum()),
            "t": {s: int(g[s].sum()) for s in ("shots", "sot", "fouls", "fouled", "goals", "assists", "yellow", "red")},
            "l10": [[d.strftime("%d %b"), o, int(h), r, int(m), int(fo), int(fd), int(c), int(sh), int(so)]
                    for d, o, h, r, m, fo, fd, c, sh, so in starts.tail(10)[
                        ["date", "opp", "home", "role", "minutes", "fouls", "fouled", "cards", "shots", "sot"]].itertuples(index=False)],
            "news": news.get(pid)})
    order = {r: i for i, r in enumerate(ROLES)}
    for ps in teams.values():
        ps.sort(key=lambda p: (order.get(p["r"], 99), -p["mn"]))
    return {"generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_to": cur["date"].max().strftime("%Y-%m-%d") if len(cur) else None,
            "season": f"{season}-{str(season + 1)[2:]}", "matches": int(cur["event"].nunique()),
            "teams": dict(sorted(teams.items())),
            "positions_seen": dict(Counter(cur["posname"]).most_common(40))}


# --------------------------------------------------------------------------- backtest

def _week_figures(rows, results, cutoffs, step, gparams, log=None):
    """Team model figures for every starter row in each test week, fitted on earlier games only."""
    from .model import fit_goals, fit_stats
    out, prev = [], None
    for c in cutoffs:
        block = rows[(rows["date"] >= c) & (rows["date"] < c + step) & rows["starter"]]
        if block.empty:
            continue
        gm = fit_goals(results, c, gparams, prev)
        prev = gm
        sm = fit_stats(results, c, gparams, names=["shots", "sot", "fouls", "cards"])
        figs = {}
        for ev, g in block.groupby("event"):
            h = g[g["home"]]["team"].iloc[0] if g["home"].any() else g["opp"].iloc[0]
            a = g[~g["home"]]["team"].iloc[0] if (~g["home"]).any() else g["opp"].iloc[0]
            figs[ev] = team_figures(gm, sm, h, a)
        out.append((c, block, figs))
        if log:
            log(f"  {c.date()}: {len(block)} starts")
    return out


def _predict_block(pf: PlayerFit, block: pd.DataFrame, figs: dict, ps: PlayerSettings) -> pd.DataFrame:
    t = pf.table
    known = block["pid"].isin(t.index)
    res = {}
    mins = np.where(known, block["pid"].map(t["start_min"]), block["pos"].map(pf.start_min).fillna(pf.start_min[""]))
    for s in STATS:
        prior = block["pos"].map(pf.prior[s]).fillna(pf.prior[s][""])
        share = np.where(known, block["pid"].map(t[f"share_{s}"]), prior)
        fig, whose = TEAM_FIGURE[s]
        team = []
        for r in block.itertuples(index=False):
            f = figs[r.event]
            side = "home" if r.home else "away"
            src = f[side] if whose == "own" else f["away" if r.home else "home"]
            team.append(src[fig] * pf.scale.get(fig, 1.0) if fig in src else pf.team_avg[s])
        res[f"x_{s}"] = share * mins / 90 * np.array(team)
    return pd.DataFrame(res, index=block.index)


def _hit_rates(rows: pd.DataFrame, c: pd.Timestamp, block: pd.DataFrame) -> pd.DataFrame:
    """The 'hit in N of his last 10 starts' figure punters use, pulled slightly towards the position average."""
    prior = rows[(rows["date"] < c) & (rows["date"] >= c - pd.Timedelta(days=365)) & rows["starter"]]
    last10 = prior.groupby("pid").tail(10)
    n = last10.groupby("pid").size().reindex(block["pid"]).fillna(0).to_numpy()
    out = {}
    for s, k in MARKETS:
        hit = (last10[s] >= k)
        base = hit.groupby(last10["pos"]).mean()
        b = block["pos"].map(base).fillna(hit.mean() if len(hit) else 0.5).to_numpy()
        h = hit.groupby(last10["pid"]).sum().reindex(block["pid"]).fillna(0).to_numpy()
        out[f"h_{s}{k}"] = (h + 2 * b) / (n + 2)
    return pd.DataFrame(out, index=block.index)


def walk_forward(weeks, rows, results, ps: PlayerSettings, hits: bool = False) -> pd.DataFrame:
    parts = []
    for c, block, figs in weeks:
        try:
            pf = fit_players(rows, c, ps, results)
        except ValueError:
            continue
        cols = [_predict_block(pf, block, figs, ps)]
        if hits:
            cols.append(_hit_rates(rows, c, block))
        parts.append(pd.concat([block[["date", "pid", "name", "team", "pos", "minutes", *STATS]], *cols], axis=1))
    return pd.concat(parts) if parts else pd.DataFrame()


def _loglik(pred: pd.DataFrame, s: str) -> float:
    x = np.clip(pred[f"x_{s}"].to_numpy(float), 1e-6, None)
    y = pred[s].to_numpy(float)
    if s in EVENT_STATS:
        p = np.clip(1 - np.exp(-x), 1e-6, 1 - 1e-6)
        return float(np.mean(np.where(y > 0, np.log(p), np.log(1 - p))))
    return float(np.mean(poisson.logpmf(y, x)))


def tune(weeks, rows, results, grid: dict, log=print) -> tuple[PlayerSettings, list[dict]]:
    """Pick, for each figure, how fast old matches fade and how hard to pull towards the position average."""
    trials, best = [], {}
    for hl in grid["half_life"]:
        for pr in grid["prior"]:
            ps = PlayerSettings(half_life={s: hl for s in STATS}, prior={s: pr for s in STATS})
            pred = walk_forward(weeks, rows, results, ps)
            scores = {s: _loglik(pred, s) for s in STATS}
            trials.append({"half_life": hl, "prior": pr, **{s: round(v, 5) for s, v in scores.items()}})
            for s, v in scores.items():
                if s not in best or v > best[s][0]:
                    best[s] = (v, hl, pr)
            log(f"  fade {hl:.0f} days, pull {pr:g} matches: " + ", ".join(f"{s} {v:.4f}" for s, v in scores.items()))
    ps = PlayerSettings(half_life={s: best[s][1] for s in STATS}, prior={s: best[s][2] for s in STATS})
    # Spread beyond Poisson for the count figures, from the tuning period.
    pred = walk_forward(weeks, rows, results, ps)
    for s in COUNT_STATS:
        x, y = pred[f"x_{s}"].to_numpy(float), pred[s].to_numpy(float)
        excess = np.mean((y - x) ** 2) - np.mean(x)
        ps.size[s] = float(np.clip(np.mean(x ** 2) / excess, 0.5, 200)) if excess > 1e-9 else None
    return ps, trials


def _calib(p, y, bins=10):
    out = []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() >= 20:
            out.append({"bin": f"{lo:.0%}–{hi:.0%}", "pred": round(float(p[m].mean()), 4),
                        "actual": round(float(y[m].mean()), 4), "n": int(m.sum())})
    return out


def evaluate(pred: pd.DataFrame, ps: PlayerSettings) -> dict:
    markets = []
    for s, k in MARKETS:
        y = (pred[s].to_numpy(float) >= k).astype(float)
        pm = np.clip(p_at_least(pred[f"x_{s}"], k, ps.size.get(s) if s in COUNT_STATS else None), 1e-6, 1 - 1e-6)
        ph = np.clip(pred[f"h_{s}{k}"].to_numpy(float), 1e-6, 1 - 1e-6)
        base = np.full_like(y, y.mean())
        brier = lambda p: float(np.mean((p - y) ** 2))
        ll = lambda p: float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        markets.append({"stat": s, "line": k, "n": int(len(y)), "rate": round(float(y.mean()), 4),
                        "brier": {"model": round(brier(pm), 5), "hits": round(brier(ph), 5), "base": round(brier(base), 5)},
                        "logloss": {"model": round(ll(pm), 5), "hits": round(ll(ph), 5),
                                    "base": round(ll(np.clip(base, 1e-6, 1 - 1e-6)), 5)},
                        "calibration": _calib(pm, y)})
    return {"starts": int(len(pred)), "players": int(pred["pid"].nunique()),
            "from": str(pred["date"].min().date()), "to": str(pred["date"].max().date()), "markets": markets}


def settings_dict(ps: PlayerSettings) -> dict:
    return asdict(ps)
