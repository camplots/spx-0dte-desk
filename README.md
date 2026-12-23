# SPX 0DTE desk

Research and visualisation tooling for SPX 0DTE options. It looks for statistically tested directional or volatility signals. It never places orders: paper trades are simulated at the bid/ask.

## Run

```
pip install -r requirements.txt
python desk.py data/spx_chain_2026-12-21_0DTE_fri-close_ibkr.csv --minutes 2085.7 --hv 0.2394 --out desk
python desk.py data/<chain>.csv --session session.csv      # fills the realised-vs-implied section from a live log
python rvtrade.py --selftest                                # false-alarm calibration table
```

`--minutes` is the pricing horizon in calendar minutes (2085.7 = one trading day, 1/252 of a year). `--hv` is trailing realised vol, used as a reference line. `desk.py` writes `desk.html` and `desk.png`.

## Research loop (paper trading and rule search)

```
python live.py --feed my_feed:MyFeed --reopt     # one session: engine + session log + paper trader + re-run research afterwards
python live.py --sim --date 2026-12-21           # simulated session, plumbing test only
python live.py --replay logs/2026-12-17.csv      # replay a logged session through the paper trader
python autolab.py --logs "logs/*.csv" --out lab  # walk-forward rule search -> lab/rules.json, lab/lab_report.json
python papertrade.py --summary paper_trades.csv  # summarise the journal
```

- `live.py` writes `logs/<date>.csv`, loads `lab/rules.json` if it exists (defaults otherwise), and journals paper trades to `paper_trades.csv`.
- `autolab.py` needs more than 12 logged sessions to optimise. A rule is labelled validated only with 10 or more out-of-sample sessions and a Holm-corrected p below 0.1. Everything else is a control.
- `--feed module:Class` expects your own real-time feed class: `__init__(engine)`, and a blocking `run()` that calls `engine.update(Snapshot)`.
- Nothing runs on a schedule. You start `live.py` yourself each session.
- The desk's last section (`lab_view.py`) shows sessions logged against the 22 needed, rule status, the journal and equity curves.

## Free hosting (Render Static Site)

Build command `pip install -r requirements.txt && python build_static.py`, publish directory `site`. It builds from the newest files in `data/series`, so pushing new snapshots updates the page.

## Auto update (your own computer, free)

`autofeed.py` pulls the SPXW 0DTE chain from a running IB Gateway about every 3 minutes, rebuilds the page and serves it behind a password. It connects read-only and places no orders. Not yet run against a real gateway.

Set `IB_HOST=127.0.0.1`, `IB_PORT=4001` (the Gateway default for live accounts) and `DESK_PASSWORD`, run `python autofeed.py`, then open `http://localhost:10000` (user `desk`).

## Always-on (no laptop needed)

The gateway runs headless in Docker (`ghcr.io/gnzsnz/ib-gateway`, auto-login and a daily restart) next to `autofeed.py`. It logs in with your IBKR **paper** username: paper logins need no phone approval, and get your live market data once you tick "share market data with paper account" in Client Portal (Settings > Paper Trading Account). Read-only API, no orders.

- Render: New > Blueprint > this repo (`render.yaml`). Enter `TWS_USERID`, `TWS_PASSWORD` (paper login) and `DESK_PASSWORD`. Gateway is a private service on the Standard plan (it needs 2 GB), the page is a Starter web service; free plans sleep and would stop the feed.
- Any VPS with Docker: copy `.env.example` to `.env`, fill it in, `docker compose up -d`, open `http://<server>/` (user `desk`).
- IBKR sends data to one session per user: while you are logged in to the live account elsewhere (TWS or the mobile app), the paper session can lose its quotes.

## Modules

| File | Role |
|---|---|
| desk.py | One page: command board, engine panels, chain dashboard, trade lens, session section, lab section |
| chain_snapshot.py | Chain panels: smile, implied density, parity check, open interest, dealer gamma, spreads, probability ladder |
| trade_lens.py | Prices defined-risk structures at bid/ask and shows what you have to believe to break even |
| engine_view.py | Live-engine panels: gamma field, ladder, density, hedge profile, flow, gauge, skew, components, realised vs implied, strike states |
| rvtrade.py | Realised vs implied estimators, variance ledger, hedged-straddle P&L estimate, false-alarm calibration |
| live.py, autolab.py, lab_view.py | Session runner, research loop, desk section for the loop |
| research.py, papertrade.py | Walk-forward machinery and the paper trader |
| spx0dte_field.py | Headless engine copy (no UI) used by engine_view and research. Replace it with your own full version if it differs |
| ticks.py | Trade-side classification from tick-by-tick prints and an IBKR subscription budget helper (untested live) |

## Data

- `data/spx_chain_2026-12-21_0DTE_fri-close_ibkr.csv`: Dec 21 SPXW chain, 7200-7405, Friday-close frozen quotes and prior-night open interest from the IBKR connector.
- `data/spx_chain_2026-12-17_1200ET.csv`: transcription of screenshots from Dec 17 around 12:00 ET. No open interest or volume. Not validated against IBKR.

## Caveats

- The account has delayed quotes. That is fine for testing the plumbing, not for evaluating 0DTE signals. Realised-vs-implied needs real-time spot.
- Dealer gamma signs are an assumption (dealers long calls, short puts) unless trades are available to infer from.
- Vote scores on the command board are equal-weight and untested. They show agreement between simple metrics, not edge.
- The simulator in `spx0dte_field.py` has realised vol about 2.7 times implied by construction, so simulated paper P&L (especially the long-gamma rule) is not evidence of anything.
- The research loop has only been tested on simulated sessions. The IBKR and Dash paths have not been tested against a live account.
