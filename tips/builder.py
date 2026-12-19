"""Premier League bet-builder numbers: corners, cards, shots, by team, position and player."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import combinations

from tips import together
from tips.pl import POSITIONS

# Chosen by testing on 2025/26 and 2026/27 matches: lighter mixing made total-corner
# estimates worse than the league average.
TEAM_LAST = 0.7     # how much a match from last season counts towards a team rate
PRIOR = 30          # matches' worth of "average team" mixed into each team rate
PLAYER_LAST = 1.0   # the same for players
LATEST = 100        # recent matches that set the overall level: shots have crept up since last season
# Full matches of "average for the position" mixed into each player's rate. Rarer events need
# more. Tested two ways: predicting 2026/27 from 2025/26, and match by match for bookings and goals.
PLAYER_PRIOR = {"shots": 10, "sot": 25, "fouls": 15, "fouled": 8, "goals": 25, "yel": 25}
TEAM_STATS = ("corners", "cards", "shots", "sot", "fouls")


def at_least(mean: float, spread: float, upto: int) -> list[float]:
    """Chance of k or more, for k = 0..upto. ``spread`` is variance / mean."""
    if mean <= 0:
        return [1.0] + [0.0] * upto
    probs = []
    if spread <= 1.02:
        p = math.exp(-mean)
        for k in range(upto):
            probs.append(p)
            p *= mean / (k + 1)
    else:
        r = mean / (spread - 1)
        q = 1 - 1 / spread
        p = (1 / spread) ** r
        for k in range(upto):
            probs.append(p)
            p *= (k + r) / (k + 1) * q
    out, total = [1.0], 0.0
    for p in probs:
        total += p
        out.append(round(max(0.0, 1 - total), 4))
    return out


class Rates:
    def __init__(self, ms: list[dict], season: int):
        self.season = season
        self.rows = [(m, 1.0 if m["season"] == season else TEAM_LAST) for m in ms]
        sums = defaultdict(float)
        for m, w in self.rows:
            for v in ("home", "away"):
                sums[v, "n"] += w
                for s in TEAM_STATS:
                    sums[v, s] += w * m[v][s]
        self.mean = {(v, s): sums[v, s] / max(sums[v, "n"], 1e-9)
                     for v in ("home", "away") for s in TEAM_STATS}
        num, den = defaultdict(float), defaultdict(float)
        rn, rd = defaultdict(float), defaultdict(float)
        for m, w in self.rows:
            for v, t, o in (("home", m["h"], m["a"]), ("away", m["a"], m["h"])):
                for s in TEAM_STATS:
                    mu = self.mean[v, s]
                    num["for", t, s] += w * m[v][s]
                    den["for", t, s] += w * mu
                    num["vs", o, s] += w * m[v][s]
                    den["vs", o, s] += w * mu
            rn[m["ref"]] += w * (m["home"]["cards"] + m["away"]["cards"])
            rd[m["ref"]] += w * (self.mean["home", "cards"] + self.mean["away", "cards"])
        self._num, self._den, self._rn, self._rd = num, den, rn, rd
        self.level = dict.fromkeys(TEAM_STATS, 1.0)
        for s in TEAM_STATS:
            lately = [(m[v][s], e) for m, _ in self.rows[-LATEST:]
                      for v, e in zip(("home", "away"), self.expect(m["h"], m["a"], s, m["ref"]))]
            if len(self.rows) >= LATEST and sum(e for _, e in lately):
                self.level[s] = sum(x for x, _ in lately) / sum(e for _, e in lately)
        self.spread = {}
        for s in TEAM_STATS:
            tot = [m["home"][s] + m["away"][s] for m, _ in self.rows]
            mu = sum(tot) / max(len(tot), 1)
            var = sum((x - mu) ** 2 for x in tot) / max(len(tot) - 1, 1)
            self.spread[s] = max(1.0, var / mu) if mu else 1.0

    def ratio(self, side: str, team: str, stat: str) -> float:
        k = PRIOR * (self.mean["home", stat] + self.mean["away", stat]) / 2
        return (self._num[side, team, stat] + k) / (self._den[side, team, stat] + k)

    def ref(self, name: str) -> float:
        k = PRIOR * (self.mean["home", "cards"] + self.mean["away", "cards"])
        return (self._rn[name] + k) / (self._rd[name] + k) if name else 1.0

    def expect(self, home: str, away: str, stat: str, ref: str = "") -> tuple[float, float]:
        f = self.level[stat] * (self.ref(ref) if stat == "cards" else 1.0)
        return (self.mean["home", stat] * self.ratio("for", home, stat) * self.ratio("vs", away, stat) * f,
                self.mean["away", stat] * self.ratio("for", away, stat) * self.ratio("vs", home, stat) * f)


    def expected(self, h: str, a: str, ref: str = "", goals: tuple[float, float] | None = None) -> dict:
        """Both sides' expected totals. Without ``goals`` the league's usual score is used."""
        return {"goals": goals or (1.55, 1.3), **{s: self.expect(h, a, s, ref) for s in TEAM_STATS}}


CHECKS = ("corners|t|10", "corners|h|5", "corners|a|5", "most|h|1", "most|a|1", "cards|t|4", "cards|h|2", "cards|a|2",
          "tshots|h|14", "tshots|a|11", "tsot|h|5", "tsot|a|4", "saves|h|3", "saves|a|3")


def curves(exp: dict, link: dict, spread: dict, played: together.Match) -> dict:
    """Chance of k or more for every team bet in one match."""
    out: dict = {}
    for bet, s in together.TEAM_BETS.items():
        if bet == "most":
            out[bet] = {w: {1: round(float(played.lands(f"most|{w}|1").mean()), 4)} for w in "had"}
        elif bet == "saves":  # what is left of the other side's shots on target after their goals
            out[bet] = {w: [round(float((played.n[w, s] >= k).mean()), 4) for k in range(9)] for w in "ha"}
        else:
            each = link["spread"][together.STATS.index(s)]
            upto = {"corners": 18, "cards": 10, "shots": 24, "sot": 12}[s]
            out[bet] = {w: at_least(mu, each, upto) for w, mu in zip("ha", exp[s])}
            if s in ("corners", "cards"):
                out[bet]["t"] = at_least(sum(exp[s]), spread[s], upto)
    return out


def check(ms: list[dict], skip: int = 150) -> dict:
    """Do the estimates beat just quoting the league average? Only past matches are used.

    ``gain`` is the cut in squared error; below zero means the estimates are no help.
    """
    logs: dict = defaultdict(list)
    for i in range(skip, len(ms), 10):
        past = ms[:i]
        r = Rates(past, ms[i]["season"])
        link = together.learn(past, lambda m: r.expected(m["h"], m["a"], m["ref"]))
        base = {c: sum(together.landed(x, c) for x in past) / i for c in CHECKS}
        for m in ms[i:i + 10]:
            exp = r.expected(m["h"], m["a"], m["ref"])
            curve = curves(exp, link, r.spread, together.Match(exp, link, 4000))
            for c in CHECKS:
                s, who, k = c.split("|")
                logs[c].append((curve[s][who][int(k)], base[c], together.landed(m, c)))
    out = {}
    for c, rows in logs.items():
        s, who, k = c.split("|")
        ours = sum((p - hit) ** 2 for p, _, hit in rows)
        average = sum((b - hit) ** 2 for _, b, hit in rows)
        out[f"{s}|{who}"] = {"line": int(k), "n": len(rows), "gain": round(1 - ours / average, 4) if average else 0.0,
                             "said": round(sum(p for p, *_ in rows) / len(rows), 3),
                             "did": round(sum(hit for *_, hit in rows) / len(rows), 3)}
    return out


BANDS = (0, .05, .1, .15, .2, .3, 1)


def check_players(ms: list[dict], skip: int = 150) -> dict:
    """What we would have said about each starter being booked or scoring, against what happened.

    Only earlier matches are used. Shots and fouls are not in the match data, so they cannot be
    checked this way until enough games have been recorded.
    """
    out: dict = {}
    for k, key in (("yel", "carded"), ("goals", "scored")):
        hits, starts = defaultdict(float), defaultdict(float)
        bands = [[0, 0.0, 0] for _ in BANDS[1:]]
        rates = None
        for i, m in enumerate(ms):
            if i >= skip and k == "yel" and (rates is None or i % 10 == 0):
                rates = Rates(ms[:i], m["season"])
            for side, v in enumerate(("home", "away")):
                if i < skip:
                    continue
                tilt = 1.0
                if rates:
                    usual = (rates.mean["home", "cards"] + rates.mean["away", "cards"]) / 2
                    usual *= rates.ratio("for", m["ha"[side]], "cards")
                    tilt = rates.expect(m["h"], m["a"], "cards", m["ref"])[side] / max(usual, 0.1)
                for pid, pos in m[v]["pos"].items():
                    if pos == "GK" or not starts[pos]:
                        continue
                    norm, prior = hits[pos] / starts[pos], PLAYER_PRIOR[k]
                    p = min(0.95, (hits[pid] + prior * norm) / (starts[pid] + prior) * tilt)
                    b = bands[max(n for n, low in enumerate(BANDS[:-1]) if p >= low)]
                    b[0] += 1
                    b[1] += p
                    b[2] += pid in m[v][key]
            for v in ("home", "away"):
                for pid, pos in m[v]["pos"].items():
                    for who in (pid, pos):
                        hits[who] += pid in m[v][key]
                        starts[who] += 1
        out[k] = [{"n": n, "said": round(s / n, 4), "did": round(d / n, 4)} for n, s, d in bands if n >= 50]
    return out


def team_table(ms: list[dict], season: int) -> dict[str, dict]:
    """Plain averages for this season: for, against, for at home, for away."""
    games: dict[str, list] = defaultdict(list)
    for m in ms:
        if m["season"] == season:
            games[m["h"]].append((True, m["home"], m["away"]))
            games[m["a"]].append((False, m["away"], m["home"]))

    def avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 2) if xs else None

    return {t: {"p": len(gs), **{s: {
        "for": avg([own[s] for _, own, _ in gs]), "vs": avg([opp[s] for *_, opp in gs]),
        "home": avg([own[s] for at_home, own, _ in gs if at_home]),
        "away": avg([own[s] for at_home, own, _ in gs if not at_home]),
    } for s in TEAM_STATS}} for t, gs in sorted(games.items())}


def position_cards(ms: list[dict], season: int) -> dict:
    """Starts and bookings by position, for each team and for teams facing them."""
    out: dict = {"for": {}, "vs": {}, "all": {}}
    for m in ms:
        idx = 0 if m["season"] == season else 2
        for v, team, opp in (("home", m["h"], m["a"]), ("away", m["a"], m["h"])):
            carded = set(m[v]["carded"])
            for pid, pos in m[v]["pos"].items():
                for box, key in (("for", team), ("vs", opp), ("all", "all")):
                    cell = out[box].setdefault(key, {}).setdefault(pos, [0, 0, 0, 0])
                    cell[idx] += 1
                    cell[idx + 1] += pid in carded
    out["all"] = out["all"].get("all", {})
    return out


def player_table(now: dict, last: dict, news: dict, ms: list[dict], season: int,
                 games: list[dict] = ()) -> dict[str, dict]:
    seen = {(g["p"], g["m"]): g for g in games}
    pos_count: dict[str, Counter] = defaultdict(Counter)
    log: dict[str, list] = defaultdict(list)
    for m in ms:
        for v, opp in (("home", m["a"]), ("away", m["h"])):
            s = m[v]
            for pid, pos in s["pos"].items():
                pos_count[pid][pos] += 3 if m["season"] == season else 1
            if m["season"] == season:
                for pid in list(s["pos"]) + s["subs"]:
                    log[pid].append({"d": m["ko"][:10], "o": opp, "v": v[0].upper(),
                                     "s": int(pid in s["pos"]), "k": int(pid in s["carded"]),
                                     "g": int(pid in s["scored"]),
                                     **{k: seen[pid, m["id"]][k] for k in ("shots", "sot", "fouls", "fouled")
                                        if (pid, m["id"]) in seen}})
    last_four: dict[str, list[dict]] = defaultdict(list)
    for m in ms:
        if m["season"] == season:
            last_four[m["h"]].append(m["home"]["pos"])
            last_four[m["a"]].append(m["away"]["pos"])
    role = {"Goalkeeper": "GK", "Defender": "CB", "Midfielder": "CM", "Forward": "ST"}
    out = {}
    for pid, p in now.items():
        if p["mins"] < 90:
            continue
        n = news.get(pid, {})
        starts = [x for x in log[pid] if x["s"]]
        team = n.get("team") or p["team"]
        out[pid] = {
            "reg": sum(pid in pos for pos in last_four[team][-4:]) >= 3,
            **{k: p[k] for k in ("id", "name", "apps", "starts", "mins", "shots", "sot", "goals",
                                 "assists", "fouls", "fouled", "yel", "red")},
            "team": team,
            "pos": pos_count[pid].most_common(1)[0][0] if pos_count[pid] else role.get(p["role"], "CM"),
            "xg": round(n.get("xg", 0), 1), "pens": bool(n.get("pens")),
            "status": n.get("status", "a"), "news": n.get("news", ""),
            "ks": sum(x["k"] for x in starts), "ls": len(starts),
            "log": log[pid][-10:],
            "last": {k: last[pid][k] for k in ("mins", "starts", "shots", "sot", "goals", "fouls", "fouled", "yel")}
            if pid in last else None,
        }
    return out


class PlayerRates:
    """Per-90 rates, mixed with last season and with what is normal for the position."""

    KEYS = ("shots", "sot", "goals", "fouls", "fouled", "yel")

    def __init__(self, players: dict[str, dict]):
        tot: dict = defaultdict(float)
        for p in players.values():
            tot[p["pos"], "n"] += p["mins"] / 90
            for k in self.KEYS:
                tot[p["pos"], k] += p[k]
        self.norm = {(pos, k): tot[pos, k] / max(tot[pos, "n"], 1) for pos in POSITIONS for k in self.KEYS}

    def per90(self, p: dict, k: str) -> float:
        n, x = p["mins"] / 90, p[k]
        if k == "goals":  # expected goals settle down faster than goals do
            x = 0.4 * p["goals"] + 0.6 * p["xg"] if p["xg"] else p["goals"]
        if p["last"]:
            n += PLAYER_LAST * p["last"]["mins"] / 90
            x += PLAYER_LAST * p["last"][k]
        return (x + PLAYER_PRIOR[k] * self.norm[p["pos"], k]) / (n + PLAYER_PRIOR[k])

    @staticmethod
    def minutes(p: dict) -> float:
        """Typical minutes when the player starts."""
        if not p["starts"]:
            return 60.0
        return min(90.0, max(55.0, (p["mins"] - 20 * (p["apps"] - p["starts"])) / p["starts"]))


def fixture(h: str, a: str, ref: str, rates: Rates, pr: PlayerRates, players: dict,
            goal_ratio: tuple[float, float], goals: tuple[float, float], link: dict) -> tuple[dict, together.Match]:
    """Everything the Build a bet screen needs for one match, and the match played out many times."""
    exp = rates.expected(h, a, ref, goals)
    played = together.Match(exp, link)
    out: dict = {"ref": ref, "refRate": round(rates.ref(ref), 3), "players": [],
                 "exp": {s: [round(x, 3) for x in both] for s, both in exp.items()},
                 "curve": curves(exp, link, rates.spread, played)}
    out["exp"]["saves"] = [round(float(played.n[w, "saves"].mean()), 2) for w in "ha"]
    for side, team, opp in ((0, h, a), (1, a, h)):
        cards_norm = (rates.mean["home", "cards"] + rates.mean["away", "cards"]) / 2 * rates.ratio("for", team, "cards")
        tilt = {**{s: rates.ratio("vs", opp, s) * rates.level[s] for s in ("shots", "sot", "fouls")},
                "fouled": rates.ratio("for", opp, "fouls") * rates.level["fouls"], "goals": goal_ratio[side],
                "yel": exp["cards"][side] / max(cards_norm, 0.1)}
        for p in players.values():
            if p["team"] != team or p["starts"] < 3 or p["status"] in "isun":
                continue
            share = pr.minutes(p) / 90
            row = {"id": p["id"], "side": "ha"[side], "mins": round(90 * share)}
            for k, upto in (("shots", 5), ("sot", 3), ("fouls", 4), ("fouled", 4), ("goals", 2), ("yel", 1)):
                row[k] = at_least(pr.per90(p, k) * share * tilt[k], 1.0, upto)[1:]
            out["players"].append(row)
    return out, played


def means(row: dict) -> dict[str, float]:
    """A player's expected count of each thing, worked back from his chance of at least one."""
    return {k: -math.log(1 - min(row[k][0], 0.999)) for k in PlayerRates.KEYS}


def _team_legs(fx: dict, names: dict[str, str], rates: Rates, checked: dict):
    for bet, s in together.TEAM_BETS.items():
        lines = {"corners": range(2, 13), "cards": range(2, 7), "tshots": range(6, 19), "tsot": range(2, 8),
                 "saves": range(2, 6), "most": (1,)}[bet]
        for who, curve in fx["curve"][bet].items():
            if checked.get(f"{bet}|{who}", {}).get("gain", 0) <= 0:
                continue
            for k in lines:
                if who == "t" and bet == "corners" and k < 7:
                    continue
                key = f"{bet}|{who}|{k}"
                usual = sum(together.landed(m, key) for m, _ in rates.rows) / len(rates.rows)
                seen = []
                for team in names.values() if who == "t" else (names[who],):
                    mine = [m for m, _ in rates.rows if team in (m["h"], m["a"])][-10:]
                    if mine:
                        n = sum(together.landed(m, key if who == "t" else f"{bet}|{'h' if m['h'] == team else 'a'}|{k}") for m in mine)
                        seen.append(f"{n} of {team}'s last {len(mine)}")
                # Shots, shots on target and the other keeper's saves are one idea: who is on top.
                group = {"tshots": f"attack-{who}", "tsot": f"attack-{who}", "saves": f"attack-{'a' if who == 'h' else 'h'}",
                         "most": "corners"}.get(bet, bet)
                yield {"key": key, "p": curve[k], "lift": curve[k] / max(usual, 0.01), "group": group, "kind": "team",
                       "why": "Landed in " + " and ".join(seen) if seen else ""}


def all_legs(fx: dict, h: str, a: str, chances: dict, players: dict, rates: Rates, pr: PlayerRates,
             checked: dict) -> list[dict]:
    """Every leg we would be willing to suggest for a match.

    ``lift`` is how much likelier the leg is here than in an average match. Kinds of bet whose
    estimates failed ``check`` are left out, and so are players who are not regular starters.
    """
    legs = []
    for s, usual in USUAL.items():
        p = chances[s]
        kind = "goals" if s in ("O1", "O", "U", "B") else "result"
        legs.append({"key": f"res|{s}|1", "p": p, "lift": p / usual, "group": kind, "kind": "match", "why": ""})
    legs += _team_legs(fx, {"h": h, "a": a}, rates, checked)
    for row in fx["players"]:
        p = players[row["id"]]
        if not p["reg"] or p["status"] == "d":
            continue
        share, n90 = pr.minutes(p) / 90, p["mins"] / 90
        for k in ("shots", "sot", "fouls", "fouled", "goals", "yel"):
            base = at_least(pr.norm[p["pos"], k] * share, 1.0, 4)
            why = (f"Booked in {p['ks']} of {p['ls']} starts this season" if k == "yel" else
                   f"{p['goals']:.0f} goals in {n90:.0f} full matches this season" if k == "goals" else
                   f"{p[k] / n90:.1f} a game over {n90:.0f} full matches this season")
            for n, chance in enumerate(row[k][:3], 1):
                legs.append({"key": f"{k}|{row['id']}|{n}", "p": chance, "lift": chance / max(base[n], 0.01),
                             "group": row["id"], "kind": "player", "why": why})
    return legs


# How often each of these lands in an average match, so ordinary things are not sold as special.
USUAL = {"H": 0.43, "A": 0.31, "HD": 0.69, "DA": 0.57, "O1": 0.76, "O": 0.53, "U": 0.47, "B": 0.53}


def _score(x: dict) -> float:
    return (x["lift"] - 1) * x["p"] ** 2


def _tidy(x: dict) -> dict:
    return {"key": x["key"], "p": round(x["p"], 4), "why": x["why"]}


def suggest(legs: list[dict]) -> list[dict]:
    """The strongest single options in a match, kept varied."""
    good = sorted((x for x in legs if x["kind"] != "match" and 0.6 <= x["p"] <= 0.92 and x["lift"] > 1.04),
                  key=_score, reverse=True)
    picked, used = [], Counter()
    for x in good:
        if used[x["group"]] or used[x["kind"]] >= (5 if x["kind"] == "player" else 3):
            continue
        used[x["group"]] += 1
        used[x["kind"]] += 1
        picked.append(_tidy(x))
    return picked


LADDER = (("Safer", 0.48, (2, 3)), ("Balanced", 0.28, (3, 4)), ("Bigger price", 0.12, (4, 5)))


def ready_made(legs: list[dict], played: together.Match, rows: list[dict]) -> list[dict]:
    """Three bet builders at different levels of risk, from legs that suit this match.

    One leg per player, one on the result, one on goals, one on each side's attack, and one each on
    corners and cards, so no two legs are versions of the same thing. Their chance of all landing
    allows for how they affect each other.
    """
    pool = sorted((x for x in legs if 0.4 <= x["p"] <= 0.9 and x["lift"] > 1.02), key=_score, reverse=True)
    kept, count = [], Counter()
    for x in pool:  # up to two versions of each idea, so the maths can choose the line
        stat = x["key"].split("|")[0]
        if count[x["group"]] < 2 and count[stat] < 5 and len(kept) < 18:
            count[x["group"]] += 1
            count[stat] += 1
            kept.append(x)
    picked = {x["key"].split("|")[1] for x in kept}
    for side in "ha":
        played.share_out(side, {r["id"]: means(r) for r in rows if r["side"] == side and r["id"] in picked})
    hits = {x["key"]: played.lands(x["key"]) for x in kept}

    def chance(combo) -> float:
        return together.all_land([x["p"] for x in combo], [hits[x["key"]] for x in combo])

    out, before = [], []
    for name, target, sizes in LADDER:
        best, best_score = None, -1.0
        for n in sizes:
            for combo in combinations(kept, n):
                stats = Counter(x["key"].split("|")[0] for x in combo)
                if len({x["group"] for x in combo}) < n or stats["fouls"] > 1 or max(stats.values()) > 2:
                    continue
                rough = math.prod(x["p"] for x in combo)
                if not target * 0.4 <= rough <= target * 1.5:
                    continue
                p = chance(combo)
                if not target * 0.8 <= p <= target * 1.3:
                    continue
                keys = {x["key"] for x in combo}
                fresh = min((len(keys - b) for b in before), default=n)
                score = sum(map(_score, combo)) / n * (1.0 if fresh else 0.5)
                if score > best_score:
                    best, best_score = combo, score
        if best:
            before.append({x["key"] for x in best})
            out.append({"name": name, "p": round(chance(best), 4), "legs": [_tidy(x) for x in best]})
    return out
