# store.py -- the desk's database (SQLite at DESK_DB): every chain snapshot at full detail, the engine reading, every ranked opportunity
# from the opportunity board and how each one would have done (marked at bid/ask on every later snapshot, settled after the close).
#   python store.py backfill /archive/20261223      # load archived snapshots that were taken before the database existed
#   python store.py settle 2026-12-23               # settle that expiry's opportunities at the closing index level
#   python store.py report 2026-12-23               # per-structure results for that day
import glob, json, math, os, sqlite3, sys
import numpy as np, pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (id INTEGER PRIMARY KEY, expiry TEXT NOT NULL, quote_utc TEXT NOT NULL, captured_utc TEXT NOT NULL,
  delayed INTEGER, spot REAL, forward REAL, atm_iv REAL, straddle REAL, minutes_left REAL, n_strikes INTEGER, source TEXT, UNIQUE (expiry, quote_utc));
CREATE TABLE IF NOT EXISTS quotes (snapshot_id INTEGER NOT NULL REFERENCES snapshots(id), strike REAL NOT NULL, right TEXT NOT NULL,
  bid REAL, bid_size REAL, ask REAL, ask_size REAL, open_interest REAL, volume REAL, last REAL, iv_mid REAL,
  ib_iv REAL, delta REAL, gamma REAL, theta REAL, vega REAL, PRIMARY KEY (snapshot_id, strike, right));
CREATE TABLE IF NOT EXISTS engine (snapshot_id INTEGER PRIMARY KEY REFERENCES snapshots(id), regime TEXT, bias REAL, conf REAL, flip REAL,
  g REAL, straddle REAL, rv5 REAL, rv15 REAL, iv_atm REAL, z_rv REAL, net_gamma_bn REAL, call_wall REAL, put_wall REAL);
CREATE TABLE IF NOT EXISTS opportunities (id INTEGER PRIMARY KEY, snapshot_id INTEGER NOT NULL REFERENCES snapshots(id), expiry TEXT NOT NULL,
  quote_utc TEXT NOT NULL, rank INTEGER, name TEXT, kind TEXT, legs TEXT, entry_usd REAL, mid_usd REAL, cross_cost_usd REAL, max_loss_usd REAL,
  max_gain_usd REAL, pop_08 REAL, pop_10 REAL, pop_12 REAL, needs_rv_iv REAL, needs_drift_pts REAL, votes_net INTEGER, votes TEXT, belief_gap REAL,
  min_size REAL, UNIQUE (snapshot_id, name));
CREATE TABLE IF NOT EXISTS outcomes (opportunity_id INTEGER PRIMARY KEY REFERENCES opportunities(id), marks INTEGER, last_mark_utc TEXT,
  exit_now_usd REAL, best_exit_usd REAL, worst_exit_usd REAL, settle_spot REAL, settle_source TEXT, settle_pnl_usd REAL, win INTEGER);
CREATE TABLE IF NOT EXISTS paper_trades (session TEXT, rule TEXT, open_t TEXT, close_t TEXT, data TEXT, PRIMARY KEY (session, rule, open_t));
CREATE INDEX IF NOT EXISTS opp_expiry ON opportunities (expiry);
"""


def db():
    con = sqlite3.connect(os.environ["DESK_DB"], timeout=60)
    con.execute("PRAGMA journal_mode=WAL"); con.executescript(SCHEMA)
    return con


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _leg_px(row, side, qty, closing):
    # opening: buy at the ask, sell at the bid; closing reverses it
    buy = (qty > 0) != closing
    return row[f"{side.lower()}_ask"] if buy else row[f"{side.lower()}_bid"]


def _value(by_strike, legs, closing):
    tot = 0.0
    for k, side, qty in legs:
        r = by_strike.get(float(k))
        if r is None: return None
        px = _f(_leg_px(r, side, qty, closing))
        if px is None: return None
        tot += qty * px
    return tot * 100


_ENG = {}


def _engine_step(day, df, spot, minutes, t):
    # one engine per expiry, fed every snapshot in order (as live.py does), on a fixed 5-point grid set by the first snapshot; strikes a snapshot lacks are NaN
    import spx0dte_field as sf
    if day not in _ENG:
        c = round(float(df.strike.median()) / 5) * 5; _ENG.clear(); _ENG[day] = (sf.Engine(mode="convention"), np.arange(c - 250, c + 250.1, 5.0))
    eng, K = _ENG[day]; sf.minutes_to_close = lambda tt: minutes; sf.RV_MIN_PER_YEAR = 252 * 390.0      # realised vol per trading minute, the same basis as the implied vol
    d = df.set_index("strike").reindex(K); n = len(K); nn = np.full(n, np.nan); z = np.zeros(n)
    side = lambda c: dict(bid=d[f"{c}_bid"].values.astype(float), ask=d[f"{c}_ask"].values.astype(float), last=nn.copy(), vol=z.copy(),
                          oi=d[f"{c}_oi"].fillna(0).values.astype(float), iv=d[f"{c}_iv_mid"].values.astype(float))
    eng.update(sf.Snapshot(t, float(spot), K.copy(), side("c"), side("p"), None))
    return eng.last


def record(path, day, extra=None, delayed=True, captured_utc=None, source="IB Gateway", hv=None):
    """Store one snapshot file: quotes, engine reading, ranked opportunities, and mark every open opportunity of this expiry."""
    import chain_snapshot as cs, trade_lens as tl, desk
    t = pd.Timestamp(pd.read_csv(path, usecols=["t"]).t.iloc[0]); minutes = desk.pricing_minutes(t, day)
    df, F, spot, T = cs.load(path, minutes); _, info = cs.dashboard(df, F, spot, T, minutes); Kg, ivg, q, sp, xr = cs.smile_density(df, F, T)
    iv_atm = float(np.interp(F, df.strike, df.iv_mid.interpolate().bfill().ffill())); g = info["gex"] or {}
    res, _, _ = tl.analyse(df, F, T, iv_atm, Kg, q); board = desk.votes(df, res, hv / iv_atm if hv else float("nan"), g.get("total", 0.0), F)
    con = db(); cur = con.cursor()
    cur.execute("INSERT OR IGNORE INTO snapshots (expiry, quote_utc, captured_utc, delayed, spot, forward, atm_iv, straddle, minutes_left, n_strikes, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (day, f"{t:%Y-%m-%d %H:%M:%S}", captured_utc or f"{t:%Y-%m-%d %H:%M:%S}", int(delayed), spot, F, iv_atm, _f(info["straddle"]), minutes, len(df), source))
    if not cur.rowcount: con.close(); return None
    sid = cur.lastrowid; extra = extra or {}
    for r in df.itertuples():
        for side, c in (("C", "c"), ("P", "p")):
            e = extra.get((float(r.strike), side), {})
            cur.execute("INSERT INTO quotes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (sid, float(r.strike), side, _f(getattr(r, f"{c}_bid")), _f(getattr(r, f"{c}_bid_sz")),
                        _f(getattr(r, f"{c}_ask")), _f(getattr(r, f"{c}_ask_sz")), _f(getattr(r, f"{c}_oi")), _f(e.get("volume")), _f(e.get("last")),
                        _f(getattr(r, f"{c}_iv_mid")), _f(e.get("iv")), _f(e.get("delta")), _f(e.get("gamma")), _f(e.get("theta")), _f(e.get("vega"))))
    try:
        L = _engine_step(day, df, spot, minutes, desk._t_et(df))
        cur.execute("INSERT INTO engine VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (sid, str(L.get("regime")), _f(L.get("bias")), _f(L.get("conf")), _f(L.get("flip")), _f(L.get("g")),
                    _f(L.get("straddle")), _f(L.get("rv5")), _f(L.get("rv15")), _f(L.get("iv_atm")), _f(L.get("z_rv")), _f(g.get("total")), _f(g.get("call_wall")), _f(g.get("put_wall"))))
    except Exception as e:
        print(f"[store] engine reading skipped: {type(e).__name__}: {e}", flush=True)
    by = {float(r["strike"]): r for _, r in df.iterrows()}
    for rank, o in enumerate(board, 1):
        r = o["res"]; legs = [(float(k), s, int(qq)) for k, s, qq in r["legs"]]; mid = _f(r["cost"] - r["spread_cost"])
        if len({(k, s) for k, s, _ in legs}) < len(legs): continue      # at the edge of the quoted strikes a spread can collapse onto one strike: not a real trade
        cur.execute("INSERT INTO opportunities (snapshot_id, expiry, quote_utc, rank, name, kind, legs, entry_usd, mid_usd, cross_cost_usd, max_loss_usd, max_gain_usd, pop_08, pop_10, pop_12, needs_rv_iv, needs_drift_pts, votes_net, votes, belief_gap, min_size) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sid, day, f"{t:%Y-%m-%d %H:%M:%S}", rank, o["name"], o["k"], json.dumps(legs), _f(r["cost"]), mid, _f(r["spread_cost"]), _f(r["maxloss"]), _f(r["maxgain"]),
                     _f(r["pop"][0]), _f(r["pop"][1]), _f(r["pop"][2]), _f(r["req_v"]), _f(r["req_d"]), int(o["total"]), json.dumps(o["v"]), _f(o["gap"]), _f(o["minsize"])))
    stamp = f"{t:%Y-%m-%d %H:%M:%S}"
    for oid, legs, entry in cur.execute("SELECT o.id, o.legs, o.entry_usd FROM opportunities o LEFT JOIN outcomes u ON u.opportunity_id = o.id WHERE o.expiry = ? AND u.settle_pnl_usd IS NULL", (day,)).fetchall():
        v = _value(by, json.loads(legs), closing=True)
        if v is None or entry is None: continue
        pnl = v - entry
        con.execute("""INSERT INTO outcomes (opportunity_id, marks, last_mark_utc, exit_now_usd, best_exit_usd, worst_exit_usd) VALUES (?,1,?,?,?,?)
                       ON CONFLICT(opportunity_id) DO UPDATE SET marks = marks + 1, last_mark_utc = excluded.last_mark_utc, exit_now_usd = excluded.exit_now_usd,
                       best_exit_usd = MAX(best_exit_usd, excluded.exit_now_usd), worst_exit_usd = MIN(worst_exit_usd, excluded.exit_now_usd)""", (oid, stamp, pnl, pnl, pnl))
    con.commit(); con.close()
    return sid


def closing_level(day):
    # SPXW settles on the closing index level: ask IB Gateway for the daily bar, otherwise use the last snapshot's forward
    try:
        from ib_async import IB, Index
        ib = IB(); ib.connect(os.environ["IB_HOST"], int(os.environ["IB_PORT"]), clientId=31, timeout=20, readonly=True)
        idx = Index("SPX", "CBOE", "USD"); ib.qualifyContracts(idx)
        bars = ib.reqHistoricalData(idx, endDateTime="", durationStr="5 D", barSizeSetting="1 day", whatToShow="TRADES", useRTH=True)
        ib.disconnect()
        bar = next((b for b in bars if str(b.date) == day), None)
        if bar and bar.close > 0: return float(bar.close), "IB daily close"
    except Exception as e:
        print(f"[store] IB close unavailable: {type(e).__name__}: {e}", flush=True)
    con = db(); row = con.execute("SELECT forward FROM snapshots WHERE expiry = ? ORDER BY quote_utc DESC LIMIT 1", (day,)).fetchone(); con.close()
    return (float(row[0]), "last snapshot forward") if row else (None, None)


def settle(day):
    S, src = closing_level(day)
    if S is None: return 0
    con = db(); n = 0
    for oid, legs, entry in con.execute("SELECT id, legs, entry_usd FROM opportunities WHERE expiry = ?", (day,)).fetchall():
        payoff = sum(q * (max(S - k, 0.0) if side == "C" else max(k - S, 0.0)) for k, side, q in json.loads(legs)) * 100
        pnl = payoff - entry
        con.execute("""INSERT INTO outcomes (opportunity_id, marks, settle_spot, settle_source, settle_pnl_usd, win) VALUES (?,0,?,?,?,?)
                       ON CONFLICT(opportunity_id) DO UPDATE SET settle_spot = excluded.settle_spot, settle_source = excluded.settle_source,
                       settle_pnl_usd = excluded.settle_pnl_usd, win = excluded.win""", (oid, S, src, pnl, int(pnl > 0))); n += 1
    con.commit(); con.close(); print(f"[store] settled {n} opportunities for {day} at {S:.2f} ({src})", flush=True)
    return n


def import_journal(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0: return 0
    j = pd.read_csv(path); con = db(); n = 0
    ses = next((c for c in ("session", "date") if c in j), None); rule = next((c for c in ("rule", "name") if c in j), None)
    op = next((c for c in ("entry_time", "open_t", "t_open", "entry_t", "opened") if c in j), None); cl = next((c for c in ("exit_time", "close_t", "t_close", "exit_t", "closed") if c in j), None)
    for _, r in j.iterrows():
        key = (str(r[ses]) if ses else "", str(r[rule]) if rule else "", str(r[op]) if op else str(_))
        n += con.execute("INSERT OR REPLACE INTO paper_trades VALUES (?,?,?,?,?)", (*key[:3], str(r[cl]) if cl else None, r.to_json())).rowcount
    con.commit(); con.close(); return n


def report(day):
    con = db()
    q = """SELECT o.name, COUNT(*) n, AVG(o.rank) avg_rank, SUM(u.win) wins, ROUND(AVG(u.settle_pnl_usd),1) avg_settle_usd,
           ROUND(AVG(u.best_exit_usd),1) avg_best_exit_usd, ROUND(AVG(o.pop_10),3) avg_pop FROM opportunities o JOIN outcomes u ON u.opportunity_id = o.id
           WHERE o.expiry = ? GROUP BY o.name ORDER BY avg_settle_usd DESC"""
    out = pd.read_sql_query(q, con, params=(day,)); con.close(); return out


def backfill(folder):
    import re
    d = os.path.basename(folder.rstrip("/")); day = f"{d[:4]}-{d[4:6]}-{d[6:8]}"; files = sorted(glob.glob(os.path.join(folder, "*.csv"))); n = 0
    for i, p in enumerate(files):
        cap = re.sub(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})", r"\1-\2-\3 \4:\5:\6", os.path.basename(p)[:-4])
        if record(p, day, captured_utc=cap, delayed=True, source="IB Gateway (archive)"): n += 1
    print(f"[store] backfilled {n} of {len(files)} snapshots for {day}", flush=True)


def results_figure():
    """Desk section: how the opportunity board's picks actually did, from the database."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    con = db(); rd = lambda q, *a: pd.read_sql_query(q, con, params=a)
    kinds = rd("""SELECT o.kind, COUNT(*) n, ROUND(100.0 * AVG(u.win), 1) win_pct, ROUND(AVG(u.settle_pnl_usd), 0) avg_usd, ROUND(SUM(u.settle_pnl_usd), 0) total_usd,
                  ROUND(AVG(u.best_exit_usd), 0) best_exit_usd FROM opportunities o JOIN outcomes u ON u.opportunity_id = o.id WHERE u.settle_pnl_usd IS NOT NULL GROUP BY o.kind""")
    ranks = rd("""SELECT o.expiry, o.rank, COUNT(*) n, ROUND(100.0 * AVG(u.win), 1) win_pct, ROUND(AVG(u.settle_pnl_usd), 0) avg_usd FROM opportunities o
                  JOIN outcomes u ON u.opportunity_id = o.id WHERE u.settle_pnl_usd IS NOT NULL AND o.rank <= 3 GROUP BY o.expiry, o.rank ORDER BY o.expiry DESC, o.rank LIMIT 15""")
    live = rd("""SELECT o.quote_utc t_utc, o.name, o.votes_net, ROUND(o.entry_usd, 0) entry_usd, ROUND(u.exit_now_usd, 0) pnl_now_usd, ROUND(u.best_exit_usd, 0) best_usd
                 FROM opportunities o LEFT JOIN outcomes u ON u.opportunity_id = o.id WHERE o.rank = 1 AND u.settle_pnl_usd IS NULL
                 AND o.expiry = (SELECT MAX(expiry) FROM opportunities) ORDER BY o.quote_utc DESC LIMIT 12""")
    if len(live): live["t_utc"] = [pd.Timestamp(x).tz_localize("UTC").tz_convert("America/New_York").strftime("%H:%M") for x in live.t_utc]
    days = rd("SELECT COUNT(DISTINCT o.expiry) d FROM opportunities o JOIN outcomes u ON u.opportunity_id = o.id WHERE u.settle_pnl_usd IS NOT NULL").d.iloc[0]
    con.close()
    fig = make_subplots(rows=3, cols=1, specs=[[{"type": "table"}]] * 3, vertical_spacing=0.06, row_heights=[0.25, 0.4, 0.35], subplot_titles=(
        f"SETTLED PICKS BY TYPE ({days} day{'s' if days != 1 else ''}, every ranked structure, entered at bid/ask, held to the close)",
        "BOARD RANK 1-3 BY DAY", "TODAY'S #1 PICKS, MARKED AT BID/ASK NOW (exit value minus entry)"))
    hdr = lambda cols: dict(values=cols, fill_color="#16213a", font=dict(color="#ddd", size=11), align="left")
    cell = lambda d: dict(values=[d[c].astype(str).tolist() for c in d.columns], fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left", height=24)
    for i, (d, cols) in enumerate(((kinds, ["Type", "Picks", "Win %", "Avg $", "Total $", "Avg best exit $"]), (ranks, ["Expiry", "Rank", "Picks", "Win %", "Avg $"]),
                                   (live, ["Entry (ET)", "Structure", "Net votes", "Entry $", "P&L now $", "Best so far $"])), 1):
        fig.add_trace(go.Table(header=hdr(cols), cells=cell(d.fillna("-"))), i, 1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", height=1100, width=1700, margin=dict(t=60, l=30, r=30, b=20))
    return fig


def has_results():
    try:
        con = db(); n = con.execute("SELECT COUNT(*) FROM opportunities").fetchone()[0]; con.close(); return n > 0
    except Exception:
        return False


if __name__ == "__main__":
    cmd, arg = sys.argv[1], sys.argv[2]
    if cmd == "backfill": backfill(arg)
    elif cmd == "settle": settle(arg)
    elif cmd == "journal": print(import_journal(arg))
    elif cmd == "report": print(report(arg).to_string(index=False))
