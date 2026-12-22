# ibkr_feed.py -- real-time (or ~15 min delayed) SPXW 0DTE feed for live.py. Read-only: connects with readonly=True and never places orders.
#   python live.py --feed ibkr_feed:IBKRFeed
# Env: IB_HOST (127.0.0.1), IB_PORT (4001 = IB Gateway live; 4002 = Gateway paper), IB_CLIENT_ID (18),
#      STRIKE_WIDTH (100 points either side of spot), STEP_SECONDS (60), IB_MKT_DATA_TYPE (3 = live if subscribed, else delayed)
# Uses about 2 x (2*STRIKE_WIDTH/5 + 1) + 1 market-data lines (83 at the default width). IBKR gives 100 lines to a standard account.
# UNTESTED against a live account: run it once with the market open and watch the printed status lines.
import math, os, time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from scipy.optimize import brentq
import spx0dte_field as sf

NY = ZoneInfo("America/New_York")
SPX_CONID = 416904
EARLY_CLOSE = {"20261224": 13}   # half days: expiry -> closing hour ET


def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def _px(x):
    # IB reports -1 (or 0) for "no quote"
    return float(x) if _fin(x) and x > 0 else np.nan


def _num(x, default=np.nan):
    return float(x) if _fin(x) and x >= 0 else default


def close_of(expiry):
    return datetime.strptime(expiry, "%Y%m%d").replace(hour=EARLY_CLOSE.get(expiry, 16), tzinfo=NY)


def implied_vol(price, S, K, T, right):
    # fallback when IB sends no model IV: solve Black-Scholes on the mid
    if not (_fin(price) and price > 0) or T <= 0:
        return np.nan
    intrinsic = max(S - K, 0.0) if right == "C" else max(K - S, 0.0)
    if price <= intrinsic + 0.01:
        return np.nan
    try:
        return float(brentq(lambda v: sf.bs_price(S, K, T, v, right) - price, 0.03, 3.0, xtol=1e-4, maxiter=60))
    except Exception:
        return np.nan


class IBKRFeed:
    def __init__(self, engine):
        self.engine = engine
        self.host = os.getenv("IB_HOST", "127.0.0.1")
        self.port = int(os.getenv("IB_PORT", "4001"))
        self.client_id = int(os.getenv("IB_CLIENT_ID", "18"))
        self.width = float(os.getenv("STRIKE_WIDTH", "100"))
        self.step = float(os.getenv("STEP_SECONDS", "60"))
        self.mkt_type = int(os.getenv("IB_MKT_DATA_TYPE", "3"))
        self.ib = None
        self.index_t = None
        self.tickers = {}      # (right, strike) -> Ticker
        self.expiry = None
        self.strikes = None

    # ---------------------------------------------------------------- connection and subscriptions
    def _connect(self):
        from ib_async import IB
        self.ib = IB()
        self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=30, readonly=True)
        self.ib.reqMarketDataType(self.mkt_type)

    def _spot_now(self):
        t = self.index_t
        for v in (t.marketPrice(), t.last, t.close):
            if _fin(v) and v > 0:
                return float(v)
        return np.nan

    def _subscribe(self):
        from ib_async import Index, Option
        ib = self.ib
        idx = Index("SPX", "CBOE", "USD")
        ib.qualifyContracts(idx)
        self.index_t = ib.reqMktData(idx, "", False, False)
        for _ in range(20):
            ib.sleep(1)
            if _fin(self._spot_now()):
                break
        spot = self._spot_now()
        if not _fin(spot):
            raise RuntimeError("no SPX index quote yet (market closed, or no data permission)")
        params = ib.reqSecDefOptParams("SPX", "", "IND", SPX_CONID)
        chain = next(p for p in params if p.tradingClass == "SPXW" and p.exchange == "SMART")
        now = datetime.now(NY)
        self.expiry = min(e for e in chain.expirations if close_of(e) > now)
        self.strikes = np.array(sorted(k for k in chain.strikes if abs(k - spot) <= self.width and k % 5 == 0), float)
        cons = [Option("SPX", self.expiry, float(k), r, "SMART", tradingClass="SPXW", currency="USD")
                for k in self.strikes for r in "CP"]
        ib.qualifyContracts(*cons)
        cons = [c for c in cons if c.conId]
        # 100 = option volume, 101 = open interest
        for c in cons:
            self.tickers[(c.right, float(c.strike))] = ib.reqMktData(c, "100,101", False, False)
        self.strikes = np.array([k for k in self.strikes if (("C", k) in self.tickers and ("P", k) in self.tickers)], float)
        print(f"[ibkr_feed] SPXW {self.expiry}: {len(self.strikes)} strikes around {spot:.2f}; "
              f"subscribed {len(self.tickers)} option lines (type {self.mkt_type})", flush=True)
        ib.sleep(10)   # let the first quotes and open interest arrive

    # ---------------------------------------------------------------- one snapshot
    def _snapshot(self):
        spot = self._spot_now()
        if not _fin(spot):
            return None
        delayed = any(getattr(t, "marketDataType", 1) in (3, 4) for t in self.tickers.values())
        t_now = datetime.now(NY) - (timedelta(minutes=15) if delayed else timedelta())
        t_naive = t_now.replace(tzinfo=None)
        T = sf.minutes_to_close(t_naive) / sf.MIN_PER_YEAR
        n = len(self.strikes)
        sides = {}
        for r in "CP":
            bid, ask, last, vol, oi, iv = (np.full(n, np.nan) for _ in range(6))
            for i, k in enumerate(self.strikes):
                t = self.tickers[(r, float(k))]
                bid[i], ask[i], last[i] = _px(t.bid), _px(t.ask), _px(t.last)
                vol[i] = _num(t.callVolume if r == "C" else t.putVolume, _num(t.volume, 0.0))
                oi[i] = _num(t.callOpenInterest if r == "C" else t.putOpenInterest, 0.0)
                g = t.modelGreeks
                v = g.impliedVol if g is not None else None
                if _fin(v) and 0.03 <= v <= 3.0:
                    iv[i] = v
                else:
                    iv[i] = implied_vol(np.nanmean([bid[i], ask[i]]) if np.isfinite(bid[i]) and np.isfinite(ask[i]) else np.nan, spot, k, T, r)
            sides[r] = dict(bid=bid, ask=ask, last=last, vol=vol, oi=oi, iv=iv)
        quoted = np.isfinite(sides["C"]["bid"]) & np.isfinite(sides["C"]["ask"]) & np.isfinite(sides["P"]["bid"]) & np.isfinite(sides["P"]["ask"])
        if quoted.sum() < 15 or not np.isfinite(sides["C"]["iv"]).any() or not np.isfinite(sides["P"]["iv"]).any():
            print(f"[ibkr_feed] skipped: only {int(quoted.sum())} strikes fully quoted", flush=True)
            return None
        return sf.Snapshot(t_naive, float(spot), self.strikes.copy(), sides["C"], sides["P"], None)

    # ---------------------------------------------------------------- main loop (blocks)
    def run(self):
        self._connect()
        try:
            self._subscribe()
            close = close_of(self.expiry)
            opening = close.replace(hour=9, minute=30)
            while True:
                now = datetime.now(NY)
                if now >= close:
                    print("[ibkr_feed] session closed; stopping.", flush=True)
                    break
                if now < opening:
                    self.ib.sleep(min(30.0, (opening - now).total_seconds()))
                    continue
                started = time.time()
                snap = self._snapshot()
                if snap is not None:
                    self.engine.update(snap)
                    L = self.engine.last
                    print(f"[ibkr_feed] {snap.t:%H:%M:%S} spot {snap.spot:.2f} straddle {L['straddle']:.2f} "
                          f"regime {L.get('regime')} bias {L.get('bias', float('nan')):+.2f}", flush=True)
                self.ib.sleep(max(1.0, self.step - (time.time() - started)))
        finally:
            if self.ib is not None and self.ib.isConnected():
                self.ib.disconnect()
