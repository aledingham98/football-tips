"""ESPN match sheets -> player rows -> the Players screen data."""
from __future__ import annotations

import json

from matchday import players as pl


def _player(pid, name, pos, abbr, starter, stats, sub_in=None, sub_out=None):
    plays = [{"substitution": True, "clock": {"displayValue": f"{m}'"}} for m in (sub_in, sub_out) if m]
    return {"athlete": {"id": pid, "displayName": name}, "position": {"name": pos, "abbreviation": abbr},
            "starter": starter, "subbedIn": bool(sub_in), "subbedOut": bool(sub_out), "plays": plays,
            "stats": [{"name": k, "value": v} for k, v in stats.items()]}


def _sheet(home_rb_fouls, card):
    home = [_player("1", "Rita Back", "Right Back", "RB", True,
                    {"foulsCommitted": home_rb_fouls, "foulsSuffered": 1, "yellowCards": card, "totalShots": 1}),
            _player("2", "Cal Centre", "Center Left Defender", "CD-L", True, {"foulsCommitted": 0}, sub_out=70),
            _player("3", "Sub Man", "Substitute", "SUB", False, {"foulsCommitted": 1}, sub_in=70),
            _player("4", "Bench Only", "Substitute", "SUB", False, {})]
    away = [_player("9", "Lou Wing", "Left Forward", "LF", True, {"foulsSuffered": 3, "totalShots": 2, "shotsOnTarget": 1}),
            _player("8", "Stan Striker", "Center Forward", "CF", True, {"totalGoals": 1, "totalShots": 3})]
    return {"rosters": [{"homeAway": "home", "team": {"displayName": "Home FC"}, "roster": home},
                        {"homeAway": "away", "team": {"displayName": "Away United"}, "roster": away}]}


def test_rows_and_screen_data(tmp_path):
    base = tmp_path / "espn" / "eng.1"
    (base / "summaries").mkdir(parents=True)
    events = {}
    for k, (date, fouls, card) in enumerate([("2026-09-13T14:00Z", 2, 1), ("2026-09-20T14:00Z", 1, 0)]):
        eid = str(100 + k)
        events[eid] = {"id": eid, "date": date, "home": "Home FC", "away": "Away United", "done": True}
        (base / "summaries" / f"{eid}.json").write_text(json.dumps(_sheet(fouls, card)))
    (base / "events.json").write_text(json.dumps(events))

    rows = pl.load_rows(tmp_path, None, log=lambda m: None)
    assert len(rows) == 10  # the unused substitute is left out
    first = rows[rows["event"] == "100"].set_index("name")
    assert first.at["Rita Back", "role"] == "RB" and first.at["Cal Centre", "role"] == "CB"
    assert first.at["Lou Wing", "role"] == "LW" and first.at["Stan Striker", "role"] == "ST"
    assert first.at["Cal Centre", "minutes"] == 70 and first.at["Sub Man", "minutes"] == 20
    assert first.at["Rita Back", "t_fouls"] == 3 and first.at["Lou Wing", "o_fouls"] == 3

    data = pl.players_json(rows, 2026, {"1": {"st": "d", "c": 75, "t": "Knock"}})
    json.dumps(data, allow_nan=False)
    rita = data["teams"]["Home FC"][0]
    assert rita["n"] == "Rita Back" and rita["r"] == "RB" and rita["st"] == 2
    assert rita["t"]["fouls"] == 3 and rita["bk"] == 1 and rita["news"]["c"] == 75
    assert len(rita["l10"]) == 2 and rita["l10"][0][5] == 2
    assert all(p["r"] != "" for p in data["teams"]["Away United"])
