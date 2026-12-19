# Football Tips

A phone app for weighing up football bets. It runs free on GitHub: a scheduled job fetches the
data, works out the chances and publishes the page to GitHub Pages. It never places bets.

| Screen | What it does |
|---|---|
| **Accas** | Upcoming games in the top four English leagues, with Sky Bet, average and best prices, form, past meetings, and picks where the odds look generous |
| **Build a bet** | Premier League corners, cards, shots, fouls and scorers, with the strongest options for each match |
| **Stats** | Corners and cards by team, bookings by position, players per 90 minutes, referees |
| **Check a tip** | How often a tip has landed lately, and what price would be fair |

## Where the data comes from

- **The Odds API**: live prices (`THE_ODDS_API_KEY` repository secret). `tips/odds.py` spreads the free 500 credits over the month.
- **football-data.co.uk**: results, corners, cards and average odds for all four leagues.
- **premierleague.com**: line-ups, team match stats, player season stats, referees.
- **Fantasy Premier League**: injuries, suspensions and expected goals.

## How it decides

`tips/model.py` rates each club's attack and defence from three seasons of results. Each chance is 35% that
model and 65% the bookmakers' average with their margin removed. The same rule that flags generous odds is
replayed over the last two seasons every week, and the app shows how it did, good or bad.

`tips/builder.py` handles corners, cards and players. Types of bet that fail its test against the league
average are not suggested.

## Working on it

```bash
uv run pytest
uv run python -m tips.build --demo   # real Premier League stats, made-up odds
python3 -m http.server 8765 --directory site
```

The betting sites are only ever contacted from GitHub Actions; local runs refuse.
