# build_static.py -- builds the page for a free static host from the newest snapshot set in data/series.
#   python build_static.py          # writes site/index.html
# Each snapshot is priced over its own share of the trading day left (from its t column, UTC): a full day before the open, then the remaining share of the 390-minute session.
# The session section (realised vs implied) is built from those same snapshots: t, spot, ATM implied vol.
import glob, os, re, subprocess, sys
import numpy as np, pandas as pd
import chain_snapshot as cs
from desk import pricing_minutes

files = sorted(glob.glob("data/series/spx_chain_*_s*.csv"))
expiry = re.search(r"spx_chain_(\d{4}-\d{2}-\d{2})_", os.path.basename(files[-1])).group(1)
day = f"data/series/spx_chain_{expiry}_s*.csv"
snaps = sorted(glob.glob(day)); latest = snaps[-1]
close_et = pd.Timestamp(f"{expiry} {13 if expiry == '2026-12-24' else 16}:00")   # session times are New York time, like the engine panels

rows = []
for p in snaps:
    t = pd.Timestamp(pd.read_csv(p, usecols=["t"]).t.iloc[0])
    m = pricing_minutes(t, expiry)
    df, F, spot, T = cs.load(p, m)
    rows.append((t.tz_localize("UTC").tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M:%S"), spot, float(np.interp(F, df.strike, df.iv_mid.interpolate().bfill().ffill()))))
os.makedirs("build", exist_ok=True)
pd.DataFrame(rows, columns=["t", "spot", "atm_iv"]).to_csv("build/session.csv", index=False)

last = pd.Timestamp(rows[-1][0])
label = f"SPXW {pd.Timestamp(expiry):%d %b %Y} expiry | {len(snaps)} snapshots, latest {last:%d %b %H:%M} ET, quotes about 15 minutes delayed"
cmd = [sys.executable, "desk.py", latest, "--history", day, "--expiry", expiry, "--label", label, "--no-png", "--out", "site/index"]
if len(rows) >= 2: cmd += ["--session", "build/session.csv", "--close", close_et.strftime("%Y-%m-%d %H:%M")]
subprocess.run(cmd, check=True)
if os.path.exists("LIVE_URL"):                       # one app: this address opens the always-on desk; the static build stays at /snapshot.html
    url = open("LIVE_URL").read().strip(); os.replace("site/index.html", "site/snapshot.html")
    open("site/index.html", "w").write(f'<!doctype html><meta charset="utf-8"><title>SPX 0DTE desk</title><meta http-equiv="refresh" content="0; url={url}"><script>location.replace({url!r} + location.hash)</script><a href="{url}">Open the SPX 0DTE desk</a>')
