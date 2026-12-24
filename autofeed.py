# autofeed.py -- pulls the SPXW 0DTE chain from IB Gateway, rebuilds the desk page on a timer and serves it.
#   python autofeed.py        (market data only: connects read-only and never places orders)
# Env: IB_HOST, IB_PORT (4001 for a local IB Gateway, live), DESK_PASSWORD (required), DESK_USER (desk),
#      REFRESH_SECONDS (180), STRIKE_WIDTH (100), PORT (set by Render)
import base64, glob, hmac, math, os, subprocess, sys, threading, time
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

NY = ZoneInfo("America/New_York")
SPX_CONID = 416904
DAY_MIN = 2085.7                              # pricing minutes for one full session (1/252 year)
EARLY_CLOSE = {"20261224": 13}                # half days: expiry -> closing hour ET
REFRESH = int(os.getenv("REFRESH_SECONDS", "180")); WIDTH = float(os.getenv("STRIKE_WIDTH", "100"))
ROOT = os.path.dirname(os.path.abspath(__file__)); PUB = os.path.join(ROOT, "public")

def close_of(expiry):
    return datetime.strptime(expiry, "%Y%m%d").replace(hour=EARLY_CLOSE.get(expiry, 16), tzinfo=NY)

def pick_expiry(expirations, now):
    return min(e for e in expirations if close_of(e) > now)

def pricing_minutes(expiry, now):
    close = close_of(expiry); opening = close.replace(hour=9, minute=30)
    if now < opening: return DAY_MIN
    return (close - now).total_seconds() / 60 / 390 * DAY_MIN

def ok(x): return x is not None and math.isfinite(x) and x >= 0

def chain_frame(quotes, stamp_utc, note):
    # quotes: {(strike, "C"|"P"): (bid, bid_size, ask, ask_size, open_interest)}
    rows = []
    for k in sorted({k for k, _ in quotes}):
        c, p = quotes.get((k, "C")), quotes.get((k, "P"))
        if not c or not p or not all(ok(v) for v in (*c[:4], *p[:4])) or c[2] <= 0 or p[2] <= 0 or c[1] + c[3] == 0 or p[1] + p[3] == 0: continue
        rows.append(dict(strike=int(k), c_bid=c[0], c_bid_sz=c[1], c_ask=c[2], c_ask_sz=c[3], c_oi=int(c[4]) if ok(c[4]) else 0,
                         p_bid=p[0], p_bid_sz=p[1], p_ask=p[2], p_ask_sz=p[3], p_oi=int(p[4]) if ok(p[4]) else 0))
    if len(rows) < 20: raise RuntimeError(f"only {len(rows)} complete strikes; keeping the last page")
    d = pd.DataFrame(rows)
    fwd = d.strike + (d.c_bid + d.c_ask) / 2 - (d.p_bid + d.p_ask) / 2
    d["spot_img"] = round(float(np.median(fwd[(d.strike - fwd.median()).abs() <= 60])), 2)
    d["img"] = "IB Gateway"; d["clock"] = note; d["flag"] = ""; d["t"] = stamp_utc
    return d

_HV = {"day": None, "tried": 0.0, "hv": None}

def trailing_hv(ib, days=20):
    # measured trailing realised vol: last `days` completed close-to-close SPX returns from IB daily bars, annualised by sqrt(252). None if IB does not supply them.
    today = f"{datetime.now(NY):%Y-%m-%d}"
    if _HV["day"] == today or time.time() - _HV["tried"] < 1800: return _HV["hv"]
    _HV.update(tried=time.time(), hv=None)                                       # never carry an old day's figure forward
    try:
        from ib_async import Index
        idx = Index("SPX", "CBOE", "USD"); ib.qualifyContracts(idx)
        bars = ib.reqHistoricalData(idx, endDateTime="", durationStr="3 M", barSizeSetting="1 day", whatToShow="TRADES", useRTH=True, timeout=30)
        hv = hv_from_closes([b.close for b in bars if str(b.date)[:10] < today], days)
        if hv is None: raise RuntimeError(f"only {len(bars)} daily bars")
        _HV.update(day=today, hv=hv); print(f"trailing realised vol: {hv:.2%} ({days} daily closes from IB)", flush=True)
    except Exception as e: print(f"trailing realised vol unavailable: {type(e).__name__}: {e}", flush=True)
    return _HV["hv"]

def hv_from_closes(closes, days=20):
    c = np.array([float(x) for x in closes if ok(x) and x > 0])
    return float(np.std(np.diff(np.log(c[-days - 1:])), ddof=1) * math.sqrt(252)) if len(c) > days else None

# Age banner: runs in the viewer's browser, so it still works when the feed, the gateway or the desk process has stopped.
STALE_AFTER_MIN = 5
BANNER = """<div id="age" role="status" style="position:sticky;top:0;z-index:9;padding:10px 16px;font:600 14px/1.4 sans-serif;text-align:center"></div><script>(function(){
var made=%d,limit=%d,e=document.getElementById('age');function show(){var m=Math.max(0,Math.floor((Date.now()-made)/60000));
var p={};new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',weekday:'short',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).formatToParts(new Date()).forEach(function(x){p[x.type]=x.value});
var t=+p.hour*60+ +p.minute,open=p.weekday!=='Sat'&&p.weekday!=='Sun'&&t>=570&&t<960;
var ago=m<60?m+' min':m<2880?Math.floor(m/60)+' h '+m%%60+' min':Math.floor(m/1440)+' days';
if(m<limit){e.textContent='Updating. Last update '+(m<1?'under 1 min':ago)+' ago. %s.';e.style.background='#12341b';e.style.color='#b9f5c4'}
else if(open){e.textContent='STALE: last update '+ago+' ago. Do not use these numbers. The feed has stopped, unless today is a US market holiday or early close.';e.style.background='#a11212';e.style.color='#fff'}
else{e.textContent='STALE: last update '+ago+' ago. US market is outside regular hours.';e.style.background='#5a4300';e.style.color='#ffe9a8'}
var n=document.querySelector('nav');if(n)n.style.top=e.offsetHeight+'px'}
show();document.addEventListener('DOMContentLoaded',show);setInterval(show,10000)})();</script>"""

def fetch(ib, centre):
    from ib_async import Index, Option
    params = ib.reqSecDefOptParams("SPX", "", "IND", SPX_CONID)
    chain = next(p for p in params if p.tradingClass == "SPXW" and p.exchange == "SMART")
    now = datetime.now(NY); expiry = pick_expiry(chain.expirations, now)
    if centre is None:                        # first pass: rough level from the index quote, refined by parity afterwards
        idx = Index("SPX", "CBOE", "USD"); ib.qualifyContracts(idx)
        t = ib.reqMktData(idx, "", False, False); ib.sleep(6); ib.cancelMktData(idx)
        centre = next((v for v in (t.marketPrice(), t.last, t.close) if ok(v) and v > 0), None)
        if centre is None: raise RuntimeError("no SPX index quote to centre the strikes on")
    strikes = [k for k in chain.strikes if abs(k - centre) <= WIDTH and k % 5 == 0]
    cons = [Option("SPX", expiry, k, r, "SMART", tradingClass="SPXW", currency="USD") for k in strikes for r in "CP"]
    ib.qualifyContracts(*cons); cons = [c for c in cons if c.conId]
    tickers = [(c, ib.reqMktData(c, "100,101", False, False)) for c in cons]       # 100 = option volume, 101 = open interest
    ib.sleep(15)
    quotes, extra, delayed = {}, {}, False
    for c, t in tickers:
        oi = t.callOpenInterest if c.right == "C" else t.putOpenInterest
        quotes[(c.strike, c.right)] = (t.bid, t.bidSize, t.ask, t.askSize, oi)
        g = t.modelGreeks; extra[(float(c.strike), c.right)] = dict(volume=t.volume, last=t.last, **({} if g is None else dict(iv=g.impliedVol, delta=g.delta, gamma=g.gamma, theta=g.theta, vega=g.vega)))
        delayed |= t.marketDataType in (3, 4)
        ib.cancelMktData(c)
    return expiry, quotes, delayed, extra

def log_session(folder, path, day):
    # whole-day session log (t New York time, like the engine panels; spot, ATM IV), one row per published snapshot, as build_static.py builds it; returned once it has two rows
    import chain_snapshot as cs
    from desk import pricing_minutes as pm
    t = pd.Timestamp(pd.read_csv(path, usecols=["t"]).t.iloc[0]); df, F, spot, _ = cs.load(path, pm(t, day))
    log = os.path.join(folder, "session.log"); new = not os.path.exists(log)
    with open(log, "a") as f:
        if new: f.write("t,spot,atm_iv\n")
        f.write(f"{t.tz_localize('UTC').tz_convert(NY):%Y-%m-%d %H:%M:%S},{spot},{float(np.interp(F, df.strike, df.iv_mid.interpolate().bfill().ffill()))}\n")
    return log if len(pd.read_csv(log)) >= 2 else None

def publish(expiry, quotes, delayed, extra=None, hv=None):
    now = datetime.now(timezone.utc); quoted = now - timedelta(minutes=15 if delayed else 0)
    mins = pricing_minutes(expiry, quoted.astimezone(NY))
    if mins < 20: raise RuntimeError("too close to expiry; keeping the last page")
    note = "quotes about 15 min delayed" if delayed else "live quotes"
    no_oi = sum(1 for q in quotes.values() if not ok(q[4]))
    if no_oi == len(quotes): raise RuntimeError("no open interest received; keeping the last page")      # zeros would draw false walls and gamma
    if no_oi: note += f", open interest missing on {no_oi} of {len(quotes)} options (counted as 0)"
    d = chain_frame(quotes, quoted.strftime("%Y-%m-%d %H:%M:%S"), note)
    folder = os.path.join(ROOT, "data", "live", expiry); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{now:%Y%m%dT%H%M%S}.csv"); d.to_csv(path, index=False)
    for old in sorted(glob.glob(os.path.join(folder, "*.csv")))[:-400]: os.remove(old)        # keeps a whole session at a 60 s refresh
    label = f"SPXW {close_of(expiry):%d %b %Y} | {note} | updated {now.astimezone(NY):%H:%M} ET"
    day = f"{close_of(expiry):%Y-%m-%d}"; session = log_session(folder, path, day)
    cmd = [sys.executable, "desk.py", path, "--history", os.path.join(folder, "*.csv"), "--expiry", day, "--label", label, "--no-png", "--out", "public/next"]
    if hv is not None: cmd += ["--hv", f"{hv:.6f}"]
    if session: cmd += ["--session", session, "--close", close_of(expiry).strftime("%Y-%m-%d %H:%M")]
    subprocess.run(cmd, cwd=ROOT, check=True, timeout=600)
    page = open(os.path.join(PUB, "next.html"), encoding="utf-8").read()
    page = page.replace('<meta charset="utf-8">', '<meta charset="utf-8"><meta http-equiv="refresh" content="120">', 1)
    page = page.replace("<body>", "<body>" + BANNER % (int(now.timestamp() * 1000), STALE_AFTER_MIN, note[0].upper() + note[1:]), 1)
    open(os.path.join(PUB, "next.html"), "w", encoding="utf-8").write(page)
    os.replace(os.path.join(PUB, "next.html"), os.path.join(PUB, "index.html"))
    print(f"published {expiry} {len(d)} strikes, level {d.spot_img.iloc[0]}, {note}", flush=True)
    if os.getenv("DESK_DB"):
        import store
        try: store.record(path, day, extra, delayed, f"{now:%Y-%m-%d %H:%M:%S}", hv=hv)
        except Exception as e: print(f"[store] snapshot not saved: {type(e).__name__}: {e}", flush=True)
    return float(d.spot_img.iloc[0])

class Handler(SimpleHTTPRequestHandler):
    def send_head(self):                      # password gate for GET and HEAD
        pw = os.getenv("DESK_PASSWORD", "")
        want = "Basic " + base64.b64encode(f"{os.getenv('DESK_USER', 'desk')}:{pw}".encode()).decode()
        if not pw or not hmac.compare_digest(self.headers.get("Authorization", "").encode(), want.encode()):
            self.send_response(401); self.send_header("WWW-Authenticate", 'Basic realm="desk"'); self.send_header("Content-Length", "0"); self.end_headers()
            return None
        return super().send_head()

def serve():
    os.makedirs(PUB, exist_ok=True)
    index = os.path.join(PUB, "index.html")
    if not os.path.exists(index):
        open(index, "w").write('<meta http-equiv="refresh" content="30"><p>Waiting for the first chain from IB Gateway.</p>')
    srv = ThreadingHTTPServer(("0.0.0.0", int(os.getenv("PORT", "10000"))), partial(Handler, directory=PUB))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

def main():
    from ib_async import IB
    serve()
    ib = IB(); centre = None
    while True:
        started = time.time()
        try:
            if not ib.isConnected():
                ib.connect(os.environ["IB_HOST"], int(os.getenv("IB_PORT", "4003")), clientId=17, timeout=30, readonly=True)
                ib.reqMarketDataType(3)       # live if subscribed, otherwise delayed
            data = fetch(ib, centre); centre = publish(*data, hv=trailing_hv(ib))
        except Exception as e:
            print(f"update failed: {type(e).__name__}: {e}", flush=True); centre = None
        wait = max(10, REFRESH - (time.time() - started))
        ib.sleep(wait) if ib.isConnected() else time.sleep(wait)

if __name__ == "__main__":
    main()
