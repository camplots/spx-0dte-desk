# archive_feed.py -- replays one day of archived IB Gateway chain snapshots (autofeed.py output) through the engine, for live.py's --feed interface.
#   ARCHIVE_DAY=/archive/20261223 python live.py --feed archive_feed:ArchiveFeed --date 2026-12-23 --reopt
# All snapshots go on one fixed strike grid (the union of the day); strikes a snapshot did not quote are NaN, as ibkr_feed.py leaves them.
import glob, os
import numpy as np, pandas as pd
import spx0dte_field as sf
from ibkr_feed import implied_vol


class ArchiveFeed:
    def __init__(self, engine):
        self.engine = engine
        self.files = sorted(glob.glob(os.path.join(os.environ["ARCHIVE_DAY"], "*.csv")))

    def run(self):
        days = [pd.read_csv(f) for f in self.files]
        K = np.array(sorted(set().union(*(set(d.strike) for d in days))), float)
        for d in days:
            t = pd.Timestamp(d.t.iloc[0]).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None).to_pydatetime()
            spot = float(d.spot_img.iloc[0]); T = sf.minutes_to_close(t) / sf.MIN_PER_YEAR
            x = d.set_index("strike").reindex(K); n = len(K); sides = {}
            for r, c in (("C", "c"), ("P", "p")):
                bid, ask = x[f"{c}_bid"].values.astype(float), x[f"{c}_ask"].values.astype(float)
                iv = np.array([implied_vol((b + a) / 2, spot, k, T, r) if np.isfinite(b) and np.isfinite(a) else np.nan for b, a, k in zip(bid, ask, K)])
                sides[r] = dict(bid=bid, ask=ask, last=np.full(n, np.nan), vol=np.zeros(n), oi=x[f"{c}_oi"].fillna(0).values.astype(float), iv=iv)
            if not (np.isfinite(sides["C"]["iv"]).any() and np.isfinite(sides["P"]["iv"]).any()): continue
            self.engine.update(sf.Snapshot(t, spot, K.copy(), sides["C"], sides["P"], None))
        print(f"[archive_feed] {os.environ['ARCHIVE_DAY']}: {len(days)} snapshots on {len(K)} strikes", flush=True)
