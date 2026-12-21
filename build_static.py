# build_static.py -- builds the page for a free static host from the newest snapshot set in data/series.
#   python build_static.py          # writes site/index.html
import glob, os, re, subprocess, sys
from datetime import datetime

files = sorted(glob.glob("data/series/spx_chain_*_s*.csv"))
expiry = re.search(r"spx_chain_(\d{4}-\d{2}-\d{2})_", os.path.basename(files[-1])).group(1)
day = f"data/series/spx_chain_{expiry}_s*.csv"
latest = sorted(glob.glob(day))[-1]
label = f"SPXW {datetime.strptime(expiry, '%Y-%m-%d'):%d %b %Y} expiry | fixed snapshot, quotes about 15 minutes delayed"
subprocess.run([sys.executable, "desk.py", latest, "--history", day, "--minutes", "2085.7", "--label", label, "--no-png", "--out", "site/index"], check=True)
