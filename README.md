# Matchday Lab

**App: https://aledingham98.github.io/football-tips/** (updated every morning)

A research tool for betting on the Premier League and the EFL. It rates every
team, turns the ratings into home, draw and away chances for the coming
fixtures, and compares those chances with bookmaker prices. It also checks
accumulators, and it tests itself on past seasons, so you can see whether its
edges are real before you trust them.

Everything runs on the free CSV files from
[football-data.co.uk](https://www.football-data.co.uk), which cover results,
shots, corners, fouls, cards and bookmaker odds for all four English divisions.

## Run it

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

```bash
python -m matchday all
```

`all` downloads five past seasons plus this one, tunes and tests the model, and
writes the predictions. Day to day, `python -m matchday update` downloads the
latest results and fixtures and refreshes the predictions; it takes seconds.
Re-run `python -m matchday backtest` now and then (it takes a minute or two).

Then view the app:

```bash
python -m http.server 8000 --directory web
```

and open http://localhost:8000.

## What the model does

1. **Rates every team.** Each team gets an attack and a defence rating, and
   each division a home advantage, from a weighted Poisson fit over the last
   two seasons. The Premier League, the EFL and the National League are fitted
   together, so a promoted team's rating carries over to its new division.
   Recent matches count more: a match's weight halves every `half_life` days.
2. **Smooths out luck.** Each team's goals are blended with an estimate from
   its shots on target, because goals alone are noisy.
3. **Predicts goals and scorelines.** Expected goals for each side become a
   grid of scoreline chances, with the Dixon-Coles correction for 0-0 and 1-1.
   Summing the grid gives home, draw and away chances.
4. **Blends with the market.** The backtest also tries mixing the model with
   the bookmakers' own probabilities. The mix that tested best is used by
   default (the app can show the model alone).
5. **Compares with prices.** Edge = chance × decimal odds − 1.

The same fit, without the shots blend, gives expected corners, cards and fouls
per team, with negative binomial spreads for over/under lines.

## How it is tested

`python -m matchday backtest` replays past seasons week by week: it fits on
earlier matches only, predicts the next week, and moves on. The settings are
chosen on one season, and the results reported are from the seasons after it.
The report (the app's Model check screen) shows:

- accuracy (log loss) against the bookmakers' prices a few days before and at
  kick-off;
- calibration: whether 40% chances happen about 40% of the time;
- what £1 on every edge would have returned, at the best price and at Bet365,
  with a range for luck and the closing line value (how the price taken
  compares with the fair price at kick-off).

## What it does not know

- Injuries, suspensions, line-ups, managers or motivation.
- Cup games: rest days count league games only.
- Real xG: football-data.co.uk has shots but no xG, and none for the EFL.
- Prices are a snapshot from when the fixtures file was last updated.
- Points deductions: league tables are built from results.

## Layout

```
matchday/        the pipeline (data, model, backtest, predictions, command line)
web/index.html   the app; it reads web/data/predictions.json and report.json
tests/           checks on made-up data: python -m pytest
prototype/       the first clickable mock-up, with sample data
```

## Updating automatically

Everything runs on GitHub; nothing depends on your own computer.
`.github/workflows/update.yml` runs every morning at 07:41 UTC, after every
push to `main`, and whenever you start it from the Actions tab. Each run:

1. runs the tests;
2. downloads the latest results, fixtures and odds from football-data.co.uk;
3. refits the model and rewrites `web/data/predictions.json`;
4. re-runs the backtest on Mondays, on the very first run, or when you tick
   "Re-run the backtest" in a manual run;
5. commits the new numbers and publishes `web/` as the GitHub Pages site.

GitHub Pages must be set to deploy from GitHub Actions (Settings, Pages,
Build and deployment, Source). On a free GitHub plan, Pages needs a public
repository, and the site is public.

Data: football-data.co.uk. Please keep the credit if you share the app.
