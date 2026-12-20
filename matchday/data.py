"""Download and load the free CSVs from football-data.co.uk.

Each season and division is one CSV with results, match stats (shots, corners,
fouls, cards) and bookmaker odds. `fixtures.csv` lists the coming matches with
current odds.
"""
from __future__ import annotations

import datetime as dt
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://www.football-data.co.uk"
LEAGUES = {"E0": "Premier League", "E1": "Championship", "E2": "League One", "E3": "League Two"}
# The National League is only used to rate teams promoted into League Two.
LINK_DIVS = {"EC": "National League"}
ALL_DIVS = {**LEAGUES, **LINK_DIVS}
USER_AGENT = "matchday-lab/0.1"

STATS = {"hs": "HS", "as_": "AS", "hst": "HST", "ast": "AST", "hc": "HC", "ac": "AC",
         "hf": "HF", "af": "AF", "hy": "HY", "ay": "AY", "hr": "HR", "ar": "AR"}
# Our name -> source columns for home, draw, away (first one present wins).
ODDS = {
    "b365": (["B365H"], ["B365D"], ["B365A"]),
    "ps": (["PSH"], ["PSD"], ["PSA"]),
    "max": (["MaxH", "BbMxH"], ["MaxD", "BbMxD"], ["MaxA", "BbMxA"]),
    "avg": (["AvgH", "BbAvH"], ["AvgD", "BbAvD"], ["AvgA", "BbAvA"]),
    "b365c": (["B365CH"], ["B365CD"], ["B365CA"]),
    "psc": (["PSCH"], ["PSCD"], ["PSCA"]),
    "maxc": (["MaxCH"], ["MaxCD"], ["MaxCA"]),
    "avgc": (["AvgCH"], ["AvgCD"], ["AvgCA"]),
}
ODDS_COLS = [f"{k}_{s}" for k in ODDS for s in "hda"]


def season_start(day: dt.date) -> int:
    """First calendar year of the season a date falls in (seasons start in July)."""
    return day.year if day.month >= 7 else day.year - 1


def season_code(start: int) -> str:
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def _fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if not data.strip():
        raise OSError("empty file")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def download(raw_dir: Path, first_season: int, today: dt.date | None = None,
             max_age_hours: float = 6, log=print) -> None:
    """Fetch every season file from `first_season` on, plus the fixtures file.

    Finished seasons are fetched once; this season and last season are
    refreshed when the copy on disk is older than `max_age_hours`.
    """
    today = today or dt.date.today()
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    current = season_start(today)
    for start in range(first_season, current + 1):
        code = season_code(start)
        for div in ALL_DIVS:
            dest = raw_dir / f"{code}_{div}.csv"
            if dest.exists():
                age_h = (time.time() - dest.stat().st_mtime) / 3600
                if start < current - 1 or age_h < max_age_hours:
                    continue
            url = f"{BASE_URL}/mmz4281/{code}/{div}.csv"
            try:
                _fetch(url, dest)
                log(f"downloaded {url}")
            except Exception as exc:  # a season or division without a file yet
                log(f"could not download {url}: {exc}")
    dest = raw_dir / "fixtures.csv"
    try:
        _fetch(f"{BASE_URL}/fixtures.csv", dest)
        log("downloaded fixtures.csv")
    except Exception as exc:
        log(f"could not download fixtures.csv: {exc}")


def _read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, on_bad_lines="skip", low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot read {path}")


def _clean_col(c) -> str:
    """Column names without spaces or a byte-order mark (some files start with one)."""
    return str(c).replace("\ufeff", "").replace("ï»¿", "").strip()


def _num(df: pd.DataFrame, names: list[str] | str) -> pd.Series:
    for name in [names] if isinstance(names, str) else names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").astype(float)
    return pd.Series(np.nan, index=df.index, dtype=float)


def _normalise(df: pd.DataFrame, div: str | pd.Series, season: int | None) -> pd.DataFrame:
    df = df.rename(columns=_clean_col)
    if "HomeTeam" not in df or "Date" not in df:
        raise ValueError("file has no HomeTeam or Date column")
    df = df[df["HomeTeam"].notna() & df["AwayTeam"].notna()]
    out = pd.DataFrame(index=df.index)
    out["div"] = div if isinstance(div, str) else div.loc[df.index]
    out["season"] = season if season is not None else np.nan
    out["date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    out["time"] = df["Time"].astype(str).str.strip() if "Time" in df else ""
    out["home"] = df["HomeTeam"].astype(str).str.strip()
    out["away"] = df["AwayTeam"].astype(str).str.strip()
    out["hg"] = _num(df, "FTHG")
    out["ag"] = _num(df, "FTAG")
    for ours, theirs in STATS.items():
        out[ours] = _num(df, theirs)
    out["referee"] = df["Referee"].astype(str).str.strip() if "Referee" in df else None
    for key, (h, d, a) in ODDS.items():
        out[f"{key}_h"], out[f"{key}_d"], out[f"{key}_a"] = _num(df, h), _num(df, d), _num(df, a)
    out = out[out["date"].notna()]
    if season is None:
        out["season"] = out["date"].apply(lambda x: season_start(x.date()))
    return out.reset_index(drop=True)


def load_results(raw_dir: Path) -> pd.DataFrame:
    """All finished matches from the season files, oldest first."""
    frames = []
    for path in sorted(Path(raw_dir).glob("*_*.csv")):
        code, div = path.stem.split("_", 1)
        if div not in ALL_DIVS or len(code) != 4 or not code.isdigit():
            continue
        start = 2000 + int(code[:2])
        try:
            frames.append(_normalise(_read_csv(path), div, start))
        except Exception as exc:  # one broken file should not stop the rest
            print(f"skipped {path.name}: {exc}")
    if not frames:
        raise FileNotFoundError(f"no season files in {raw_dir}; run the download first")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["hg"].notna() & df["ag"].notna()]
    return df.sort_values(["date", "div", "home"]).reset_index(drop=True)


def load_fixtures(raw_dir: Path) -> pd.DataFrame:
    """Upcoming English league matches from fixtures.csv."""
    path = Path(raw_dir) / "fixtures.csv"
    if not path.exists():
        return _normalise(pd.DataFrame(columns=["Div", "Date", "HomeTeam", "AwayTeam"]), "E0", None)
    raw = _read_csv(path).rename(columns=_clean_col)
    raw = raw[raw["Div"].astype(str).str.strip().isin(LEAGUES)]
    df = _normalise(raw, raw["Div"].astype(str).str.strip(), None)
    return df.sort_values(["date", "time", "div"]).reset_index(drop=True)


def devig(h: np.ndarray, d: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Bookmaker odds -> fair probabilities, removing the margin in proportion."""
    inv = np.column_stack([1 / np.asarray(h, float), 1 / np.asarray(d, float), 1 / np.asarray(a, float)])
    return inv / inv.sum(axis=1, keepdims=True)
