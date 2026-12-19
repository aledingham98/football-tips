# Football Tips

A phone app for building Premier League bets. Pick a game and it shows the five bets that stand out, with the
reason for each. It runs free on GitHub: a scheduled job fetches the data, works out the chances and publishes
the page to GitHub Pages. It never places bets.

| Screen | What it does |
|---|---|
| **Picks** | Five bets that stand out in each game. Tap them for the chance of all landing, and the fair odds. "See everything" opens every chance for the game, plus form and past meetings |
| **Stats** | Corners and cards by team, bookings by position, players per 90 minutes, referees, and how our chances have turned out |

The version with match tips, accas and all four leagues is kept at the tag `full-app`.

## Where the data comes from

- **The Odds API**: live prices (`THE_ODDS_API_KEY` repository secret). Not shown in the app, only recorded. `tips/odds.py` spreads the free 500 credits over the month.
- **football-data.co.uk**: results, corners, cards and average odds for all four leagues.
- **premierleague.com**: line-ups, team match stats, player season stats, referees.
- **Fantasy Premier League**: injuries, suspensions and expected goals.

## How it decides

`tips/builder.py` works out every chance from Premier League match stats. A pick must be at least 60% likely and
likelier here than for an average team, or a typical player in that position. Types of bet that fail the test
against the league average are never picked; nor are bookings and saves, which are too close to guesswork.

`tips/model.py` rates each club's attack and defence from three seasons of results and shots in all four leagues.
Its result chances appear under "See everything" but are never picks: on 2,883 past matches they were slightly
less accurate than the bookmakers' average price. `tips/experiment.py` (the **test-the-stats** workflow)
compares versions of those ratings.

`tips/together.py` works out the chance of several picks in one game all landing. Picks are linked: a side on
top has more shots, more corners and a better chance of winning. So each match is played out thousands of
times with the totals moving together as they do in real games. The app does the same sums on the phone, and
`tests/screens.py` checks that the two agree. Tested on 385 Premier League games, on bets that one side plays
well: four or five picks landed 12.6% of the time, where this said 11.8% and multiplying said 5.9%.

`tips/history.py` keeps the permanent record on the `history` branch: each player's stats game by game, prices
over time, and every prediction with how it turned out.

## Working on it

```bash
uv run pytest
uv run python -m tips.build --demo   # real Premier League stats, made-up odds
python3 -m http.server 8765 --directory site
```

The betting sites are only ever contacted from GitHub Actions; local runs refuse.
