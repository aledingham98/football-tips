"""One short display name per club, whatever each source calls it."""

from __future__ import annotations

import re

_ALIAS = {
    "man city": "Man City", "manchester city": "Man City",
    "man utd": "Man Utd", "man united": "Man Utd", "manchester united": "Man Utd",
    "manchester utd": "Man Utd",
    "spurs": "Tottenham", "tottenham hotspur": "Tottenham",
    "wolves": "Wolves", "wolverhampton wanderers": "Wolves", "wolverhampton": "Wolves",
    "nottm forest": "Nott'm Forest", "nottingham forest": "Nott'm Forest",
    "notts forest": "Nott'm Forest",
    "sheffield united": "Sheff Utd", "sheff utd": "Sheff Utd", "sheffield utd": "Sheff Utd",
    "sheff united": "Sheff Utd",
    "sheffield weds": "Sheff Wed", "sheff wed": "Sheff Wed", "sheffield wednesday": "Sheff Wed",
    "west brom": "West Brom", "west bromwich albion": "West Brom", "west bromwich": "West Brom",
    "qpr": "QPR", "queens park rangers": "QPR",
    "bristol rvs": "Bristol Rovers", "bristol rovers": "Bristol Rovers",
    "bristol city": "Bristol City",
    "milton keynes dons": "MK Dons", "mk dons": "MK Dons",
    "peterboro": "Peterborough",
    "notts county": "Notts County", "notts co": "Notts County",
    "dag and red": "Dagenham & Redbridge",
}
_SUFFIX = re.compile(
    r" (city|united|utd|town|rovers|wanderers|athletic|county|albion|hotspur|argyle|"
    r"alexandra|stanley|north end|and hove albion|hove albion)$"
)


def club(name: str) -> str:
    n = str(name).lower().replace("&", " and ").replace("'", "").replace("’", "")
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    n = re.sub(r"\b(fc|afc|cf)\b", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    if n in _ALIAS:
        return _ALIAS[n]
    short = _SUFFIX.sub("", n)
    return _ALIAS.get(short, short.title())
