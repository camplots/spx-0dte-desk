# ticks.py -- trade-side classification from tick-by-tick prints, plus a budget allocator for IBKR's tick-by-tick limit.
#   python ticks.py --selftest
# Use: replace Engine with TickEngine in spx0dte_field.py's __main__ (and feed the classifier from the IBKR feed, see TickSubscriber).
import argparse
import numpy as np
from spx0dte_field import Engine

class TickClassifier:
    # Quote rule (price vs prevailing bid/ask), then mid rule inside the spread, then tick rule at the mid.
    def __init__(self, strikes):
        self.K = np.asarray(strikes, float); self.idx = {round(float(k), 4): i for i, k in enumerate(self.K)}; n = len(self.K)
        z = lambda v=0.0: {s: np.full(n, v) for s in "CP"}
        self.bid, self.ask, self.last_px = z(np.nan), z(np.nan), z(np.nan); self.last_dir = z(); self.vol, self.sgn = z(), z(); self.covered = {s: np.zeros(n, bool) for s in "CP"}
    def on_quote(self, side, strike, bid, ask):
        i = self.idx.get(round(float(strike), 4))
        if i is not None and np.isfinite(bid) and np.isfinite(ask): self.bid[side][i], self.ask[side][i] = bid, ask
    def on_trade(self, side, strike, price, size):
        i = self.idx.get(round(float(strike), 4))
        if i is None or not np.isfinite(price) or size <= 0: return 0
        b, a = self.bid[side][i], self.ask[side][i]; d = 0
        if np.isfinite(b) and np.isfinite(a) and a >= b:
            mid = (a + b) / 2
            if price >= a - 1e-9: d = 1
            elif price <= b + 1e-9: d = -1
            elif price > mid + 1e-9: d = 1
            elif price < mid - 1e-9: d = -1
        if d == 0:
            lp = self.last_px[side][i]
            d = int(np.sign(price - lp)) if np.isfinite(lp) and price != lp else int(self.last_dir[side][i])
        if d != 0: self.last_dir[side][i] = d
        self.last_px[side][i] = price; self.vol[side][i] += size; self.sgn[side][i] += d * size; self.covered[side][i] = True
        return d
    def take(self, side):
        v, s = self.vol[side].copy(), self.sgn[side].copy(); self.vol[side][:] = 0; self.sgn[side][:] = 0; return v, s

class TickEngine(Engine):
    # Strikes with tick coverage use tick-classified signed volume; the rest keep the snapshot (last vs mid) rule.
    def __init__(self, *a, clf=None, **k): super().__init__(*a, **k); self.clf = clf
    def _classify(self, s, side, d):
        dv, sgn, mid = super()._classify(s, side, d)
        if self.clf is None: return dv, sgn, mid
        tv, ts = self.clf.take(side); use = tv > 0
        return dv, np.where(use, np.clip(ts / np.maximum(tv, 1e-9), -1, 1), sgn), mid

class TickBudget:
    # IBKR allows tick-by-tick subscriptions up to 5% of your market-data lines (100 lines -> 5), and one request per instrument per 15 s.
    def __init__(self, lines=100, frac=0.05, streams_per_contract=1, min_resub_s=15.0):
        self.cap = max(1, int(lines * frac) // streams_per_contract); self.min_resub_s = min_resub_s; self.active = {}; self.last_req = {}
    def choose(self, recent_vol, spot, now_s, max_dist=40.0):
        # recent_vol: {(side, strike): contracts traded recently}. Keep the busiest near-the-money contracts, swap only on clear dominance.
        cand = sorted(((v, k) for k, v in recent_vol.items() if abs(k[1] - spot) <= max_dist), reverse=True)
        want = [k for _, k in cand[: self.cap]]
        for k in list(self.active):
            if k not in want and now_s - self.active[k] >= self.min_resub_s: del self.active[k]
        for k in want:
            if len(self.active) < self.cap and k not in self.active and now_s - self.last_req.get(k, -1e9) >= self.min_resub_s:
                self.active[k] = now_s; self.last_req[k] = now_s
        return list(self.active)

class TickSubscriber:
    # UNTESTED against a live account. Level-1 quotes (already streaming) supply bid/ask; tick-by-tick AllLast supplies prints.
    def __init__(self, ib, clf, contracts, budget):
        self.ib, self.clf, self.contracts, self.budget, self.subs = ib, clf, contracts, budget, {}      # contracts: {(side, strike): contract}
        ib.pendingTickersEvent += self.on_tickers
    def refresh(self, recent_vol, spot, now_s):
        want = set(self.budget.choose(recent_vol, spot, now_s))
        for k in list(self.subs):
            if k not in want: self.ib.cancelTickByTickData(self.contracts[k], "AllLast"); del self.subs[k]
        for k in want:
            if k not in self.subs: self.subs[k] = self.ib.reqTickByTickData(self.contracts[k], "AllLast", 0, False)
    def on_tickers(self, tickers):
        from ib_async import TickByTickAllLast
        for t in tickers:
            key = next((k for k, c in self.contracts.items() if c.conId == t.contract.conId), None)
            if key is None or key not in self.subs: continue
            self.clf.on_quote(key[0], key[1], t.bid, t.ask)
            for tick in t.tickByTicks:
                if isinstance(tick, TickByTickAllLast): self.clf.on_trade(key[0], key[1], tick.price, tick.size)

# ---------------------------------------------------------------- self-test on a simulated tick stream
def sim_stream(seed=0, hours=1.0, tick=0.05, p_improve=0.15, p_misprint=0.05, quote_lag=0.0, quote_rate=2.0, trade_rate=0.5):
    r = np.random.default_rng(seed); T = hours * 3600
    qt = np.cumsum(r.exponential(1 / quote_rate, int(T * quote_rate * 1.3))); qt = qt[qt < T]
    mid = 10.0 + np.cumsum(np.where(r.random(len(qt)) < 0.3, r.choice([-tick, tick], len(qt)), 0.0)); mid = np.round(mid / tick) * tick
    tt = np.cumsum(r.exponential(1 / trade_rate, int(T * trade_rate * 1.3))); tt = tt[tt < T]
    true = np.where(r.random(len(tt)) < 0.5, 1, -1); size = r.integers(1, 11, len(tt)).astype(float)
    qi = np.searchsorted(qt, tt, side="right") - 1; qi = np.clip(qi, 0, len(qt) - 1)
    bid_t, ask_t = mid[qi] - tick / 2, mid[qi] + tick / 2
    u = r.random(len(tt)); px = np.where(true > 0, ask_t, bid_t)
    px = np.where(u < p_improve, (bid_t + ask_t) / 2 + true * tick * 0.2, px)                    # price improvement inside the spread
    px = np.where((u >= p_improve) & (u < p_improve + p_misprint), np.where(true > 0, bid_t, ask_t), px)  # prints that look like the opposite side
    qj = np.clip(np.searchsorted(qt, tt - quote_lag, side="right") - 1, 0, len(qt) - 1)           # stale quote the classifier actually sees
    return dict(tt=tt, true=true, size=size, px=np.round(px, 4), bid=mid[qj] - tick / 2, ask=mid[qj] + tick / 2, qt=qt, mid=mid, T=T)

def accuracy(st, method, interval=5.0):
    tt, true, size, px = st["tt"], st["true"], st["size"], st["px"]
    if method == "tick":
        d = np.zeros(len(tt)); clf = TickClassifier([0.0])
        for i in range(len(tt)):
            clf.bid["C"][0], clf.ask["C"][0] = st["bid"][i], st["ask"][i]; d[i] = clf.on_trade("C", 0.0, px[i], size[i])
        return float((size * (d == true)).sum() / size.sum())
    # snapshot rule: every `interval` s, sign of the last print vs the end-of-interval mid is applied to all volume in the interval
    edges = np.arange(0, st["T"] + interval, interval); bins = np.digitize(tt, edges); num = 0.0
    for b in np.unique(bins):
        m = bins == b; i_last = np.where(m)[0][-1]; qi = max(np.searchsorted(st["qt"], edges[b], side="right") - 1, 0)
        mid_end = st["mid"][min(qi, len(st["mid"]) - 1)]; s_est = 1 if px[i_last] >= mid_end else -1
        num += (size[m] * (true[m] == s_est)).sum()
    return float(num / size.sum())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        rows = []
        for lag in (0.0, 0.25, 1.0):
            accs = [(accuracy(sim_stream(s, quote_lag=lag), "tick"), accuracy(sim_stream(s, quote_lag=lag), "snap")) for s in range(5)]
            rows.append((lag, np.mean([x[0] for x in accs]), np.mean([x[1] for x in accs])))
        print("quote staleness (s) | tick-by-tick rule | 5-s snapshot rule"); [print(f"{l:>6.2f} | {t:.1%} | {s:.1%}") for l, t, s in rows]
