"""Compare versions of the statistics on past seasons. Runs on GitHub: python -m tips.experiment

Settings and the tip rule are chosen on older seasons only, then scored on the newer seasons they
have never seen. Judging them on the seasons used to choose them would flatter them.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor

from tips import model, results

ROWS: list[dict] = []


def _rows(fake: bool) -> list[dict]:
    if fake:
        from tests.fake import fake_results
        return fake_results(dt.datetime(2026, 12, 19, tzinfo=dt.UTC), 2026, [], [])[0]
    return results.load(dt.date.today())[0]


def _start(fake: bool) -> None:
    ROWS[:] = _rows(fake)


def _run(job):
    cfg, seasons = job
    out = []
    for g, ours, mk in model.walk(ROWS, set(seasons), **cfg):
        out.append((g["lg"], {s: round(ours[s], 4) for s in "HDAOU"}, mk, g["avg"], model.outcome(g)))
    return cfg, out


def _loss(preds, which) -> float:
    """Error across result and over/under, with ``which`` mixing our chance and the market's."""
    x = n = 0
    for _, ours, mk, _, won in preds:
        for s in ("H", "D", "A", "O", "U"):
            if s in mk and won[s]:
                x -= math.log(max(which * ours[s] + (1 - which) * mk[s], 1e-9))
                n += 1
    return x / n


def _tips(preds, rule, only=None) -> dict:
    t = model.Tally()
    for lg, ours, mk, avg, won in preds:
        for s in mk:
            if (only is None or only in (lg, s)) and model.is_tip(ours[s], mk[s], avg[s], *rule):
                t.add(avg[s], won[s], ours[s])
    return t.out()


def _show(t: dict) -> str:
    return f"{t['n']:5} tips, said {t['said']:.0%}, won {t['won'] / max(t['n'], 1):.0%}, return {t['roi']:+.1%} (+/- {t['se']:.1%})"


def main() -> None:
    fake = "--fake" in sys.argv
    _start(fake)
    latest = max(r["season"] for r in ROWS)
    old, new = (latest - 3, latest - 2), (latest - 1, latest)
    if fake:
        old, new = (latest - 1,), (latest,)
    grid = [dict(mix=m, half_life=h, ridge=r) for m, h, r in
            itertools.product((0.0, 0.4, 0.7, 1.0), (150.0, 300.0, 500.0), (10.0, 25.0))]
    with ProcessPoolExecutor(4, initializer=_start, initargs=(fake,)) as pool:
        tried = list(pool.map(_run, [(c, old) for c in grid]))
        tried.sort(key=lambda x: _loss(x[1], 1.0))
        best, preds = tried[0]
        goals_only = next(c for c, _ in tried if c["mix"] == 0)
        (_, fresh), (_, plain) = pool.map(_run, [(best, new), (goals_only, new)])
    print(f"chosen on {old} from {len(preds)} matches, scored on {new} with {len(fresh)} matches")
    for c, p in tried[:4] + tried[-1:]:
        print(f"  {c} error {_loss(p, 1.0):.4f}")
    print(f"NEW SEASONS error: shots version {_loss(fresh, 1.0):.4f}, goals only {_loss(plain, 1.0):.4f}, market {_loss(fresh, 0.0):.4f}")
    print("our weight next to the market -> error:", {w: round(_loss(fresh, w), 4) for w in (0, 0.1, 0.2, 0.3, 0.5)})
    rules = list(itertools.product((0.03, 0.05, 0.08, 0.12), (2.2, 3.0, 4.5), (0.06, 0.1, 0.15, 0.25)))
    scored = [(r, _tips(preds, r)) for r in rules]
    scored = sorted((x for x in scored if x[1]["n"] >= 150), key=lambda x: -(x[1]["roi"] - x[1]["se"]))
    print("rule (edge, longest odds, biggest gap): older seasons | newer seasons")
    for r, t in scored[:5] + scored[-2:]:
        print(f"  {r}: {_show(t)} | {_show(_tips(fresh, r))}")
    rule = scored[0][0]
    for part in ("H", "D", "A", "O", "U", "E0", "E1", "E2", "E3"):
        print(f"  {part}: {_show(_tips(preds, rule, part))} | {_show(_tips(fresh, rule, part))}")


if __name__ == "__main__":
    main()
