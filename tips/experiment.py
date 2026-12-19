"""Compare versions of the statistics on past seasons. Runs on GitHub: python -m tips.experiment

Ideas are kept only if they cut the error in most of the older seasons. Settings and the tip rule
are chosen on those seasons too, then everything is scored on newer ones. Judging them on the seasons used to choose them would flatter them.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tips import model, results

ROWS: list[dict] = []


def _rows(fake: bool) -> list[dict]:
    if fake:
        from tests.fake import fake_results
        return fake_results(dt.datetime(2026, 12, 19, tzinfo=dt.UTC), 2026, [], [])[0]
    return results.load(dt.date.today(), seasons=8)[0]


def _start(fake: bool) -> None:
    ROWS[:] = _rows(fake)


def _run(job):
    cfg, seasons = job
    out = []
    for g, ours, mk in model.walk(ROWS, set(seasons), **cfg):
        out.append((g["lg"], {s: round(ours[s], 4) for s in "HDAOU"}, mk, g["avg"], model.outcome(g)))
    return cfg, out


def _loss(preds, which) -> float:
    """Average error across result and over/under, with ``which`` mixing our chance and the market's."""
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


def _errors(preds) -> np.ndarray:
    """Each match's error across the result and over/under."""
    return np.array([sum(-math.log(max(ours[s], 1e-9)) for s in mk if won[s]) for _, ours, mk, _, won in preds])


def _gain(preds, base) -> tuple[float, float]:
    """How much smaller the error is than ``base``, per 1,000 matches, and the margin for luck."""
    d = (_errors(base) - _errors(preds)) * 1000
    return d.mean(), d.std() / math.sqrt(len(d))


IDEAS = {
    "rest days": dict(rest=True),
    "own home advantage (strong pull)": dict(home_ridge=60.0),
    "own home advantage (weak pull)": dict(home_ridge=20.0),
    "red cards": dict(reds=True),
    "summer break, 60 days": dict(summer=60.0),
    "summer break, 150 days": dict(summer=150.0),
    "recent form counts double": dict(form=1.0),
    "recent form counts four times": dict(form=3.0),
}


def main() -> None:
    fake = "--fake" in sys.argv
    _start(fake)
    latest = max(r["season"] for r in ROWS)
    old, new = (latest - 4, latest - 3, latest - 2), (latest - 1, latest)
    if fake:
        old, new = (latest - 2, latest - 1), (latest,)
    with ProcessPoolExecutor(4, initializer=_start, initargs=(fake,)) as pool:
        def run(cfgs):  # one job per season, so the processors share the work evenly
            jobs = [(c, (y,)) for c in cfgs for y in old]
            got = [p for _, p in pool.map(_run, jobs)]
            return [got[i:i + len(old)] for i in range(0, len(got), len(old))]

        def flat(parts):
            return [x for p in parts for x in p]

        base, *tried = run([{}, *IDEAS.values()])
        print(f"older seasons {old}: {len(flat(base))} matches. Gain over the current version, by idea")
        kept: dict[str, tuple[float, dict]] = {}
        for (name, cfg), parts in zip(IDEAS.items(), tried):
            g, se = _gain(flat(parts), flat(base))
            by = [float(_gain(p, b)[0]) for p, b in zip(parts, base)]
            good = g > 0 and sum(x > 0 for x in by) > len(by) / 2
            print(f"  {name}: {g:+.2f} (+/- {se:.2f}), by season {[round(x, 2) for x in by]} {'KEEP' if good else 'drop'}")
            key = next(iter(cfg))
            if good and g > kept.get(key, (0,))[0]:
                kept[key] = (g, cfg)
        ideas = {k: v for _, c in kept.values() for k, v in c.items()}
        grid = [{**ideas, "mix": m, "half_life": h, "ridge": r} for m, h, r in
                itertools.product((0.4, 0.6), (200.0, 300.0, 450.0), (6.0, 10.0))]
        tuned = sorted(zip(grid, map(flat, run(grid))), key=lambda x: -_gain(x[1], flat(base))[0])
        for c, p in tuned[:3] + tuned[-1:]:
            print(f"  {c}: {_gain(p, flat(base))[0]:+.2f}")
        best, preds = tuned[0]
        (_, fresh), (_, before) = pool.map(_run, [(best, new), ({}, new)])
    print("CHOSEN", best)
    g, se = _gain(fresh, before)
    print(f"NEW SEASONS {new}: {len(fresh)} matches, gain {g:+.2f} (+/- {se:.2f}) per 1,000")
    print(f"  error: before {_loss(before, 1.0):.4f}, now {_loss(fresh, 1.0):.4f}, market {_loss(fresh, 0.0):.4f}")
    print("  our weight next to the market -> error:", {w: round(_loss(fresh, w), 4) for w in (0, 0.1, 0.2, 0.3, 0.5)})
    now_rule = (model.EDGE, model.MAX_ODDS, model.MAX_GAP)
    print(f"  current tip rule, before: {_show(_tips(before, now_rule))}")
    print(f"  current tip rule, now:    {_show(_tips(fresh, now_rule))}")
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
