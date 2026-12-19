# Football Tips

A phone app for weighing up football bets. It runs free on GitHub: a scheduled job fetches the
data, works out the chances and publishes the page to GitHub Pages. It never places bets.

| Screen | What it does |
|---|---|
| **Best bets** | The best options for every game, led by tips our stats rate higher than the average price does |
| **Accas** | Ready-made accas, or build one from any game, with form and past meetings |
| **Build a bet** | Pick a Premier League game, then a heading (result, shots, on target, scorers, fouls, fouls won, cards, corners, saves) for a heatmap of how likely each player or team is to do it. Tap picks to see their chance of all landing, and the fair odds |
| **Stats** | Corners and cards by team, bookings by position, players per 90 minutes, referees |
| **Check** | How often a tip has landed lately, and what price would be fair |

## Where the data comes from

- **The Odds API**: live prices (`THE_ODDS_API_KEY` repository secret). `tips/odds.py` spreads the free 500 credits over the month.
- **football-data.co.uk**: results, corners, cards and average odds for all four leagues.
- **premierleague.com**: line-ups, team match stats, player season stats, referees.
- **Fantasy Premier League**: injuries, suspensions and expected goals.

## How it decides

`tips/model.py` rates each club's attack and defence from three seasons of results, shots and shots on target
in all four leagues, with the last few weeks counting most. Rest days and home advantage are allowed for. A tip is a bet those statistics rate as likelier than the average market price implies.

`tips/experiment.py` (the **test-the-stats** workflow) compares versions of the statistics: settings are chosen
on older seasons and scored on newer ones. The app shows how its tips would have done, good or bad.

Results on 19 December 2026, on 2,883 newer matches: giving recent form more weight made the ratings more
accurate, with small gains from rest days, each club's home advantage and ageing results over the summer.
Red cards did not help. The average market price was still more accurate than the ratings. The strongest tips
returned -5.6%, give or take 10%, so there is no sign yet that they beat the bookmakers.

`tips/builder.py` handles corners, cards and players, and puts together the ready-made bet builders. Types of
bet that fail its test against the league average are not suggested.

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
