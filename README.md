# SPX 0DTE desk

Research and visualisation tooling for SPX 0DTE options. It looks for statistically tested directional or volatility signals. It does not place orders.

## Run

```
pip install -r requirements.txt
python desk.py data/spx_chain_2026-12-21_0DTE_fri-close_ibkr.csv --minutes 2085.7 --hv 0.2394 --out desk
python desk.py data/<chain>.csv --session session.csv      # fills the realised-vs-implied section from a live log
python rvtrade.py --selftest                                # false-alarm calibration table
```

`--minutes` is the pricing horizon in calendar minutes (2085.7 = one trading day, 1/252 of a year). `--hv` is trailing realised vol, used as a reference line. `desk.py` writes `desk.html` and `desk.png`.

## Modules

| File | Role |
|---|---|
| desk.py | One page: command board, engine panels, chain dashboard, trade lens, session section |
| chain_snapshot.py | Chain panels: smile, implied density, parity check, open interest, dealer gamma, spreads, probability ladder |
| trade_lens.py | Prices defined-risk structures at bid/ask and shows what you have to believe to break even |
| engine_view.py | Live-engine panels: gamma field, ladder, density, hedge profile, flow, gauge, skew, components, realised vs implied, strike states |
| rvtrade.py | Realised vs implied estimators, variance ledger, hedged-straddle P&L estimate, false-alarm calibration |
| spx0dte_field.py | Headless engine copy (no UI) used by engine_view. Replace it with your own full version if it differs |
| ticks.py | Trade-side classification from tick-by-tick prints and an IBKR subscription budget helper (untested live) |
| research.py, papertrade.py | Offline walk-forward research and simulated paper trades |

## Data

- `data/spx_chain_2026-12-21_0DTE_fri-close_ibkr.csv`: Dec 21 SPXW chain, 7200-7405, Friday-close frozen quotes and prior-night open interest from the IBKR connector.
- `data/spx_chain_2026-12-17_1200ET.csv`: transcription of screenshots from Dec 17 around 12:00 ET. No open interest or volume. Not validated against IBKR.

## Caveats

- The account has delayed quotes. That is fine for testing the plumbing, not for evaluating 0DTE signals. Realised-vs-implied needs real-time spot.
- Dealer gamma signs are an assumption (dealers long calls, short puts) unless trades are available to infer from.
- Vote scores on the command board are equal-weight and untested. They show agreement between simple metrics, not edge.
- The IBKR and Dash paths have not been tested against a live account.
