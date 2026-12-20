# research.py -- record sessions, simulate rule-based trades with realistic fills, walk-forward test, report.
#   python research.py --selftest                 # null vs planted-edge worlds (checks the machinery itself; needs SimFeed link/base_iv args)
#   python research.py --logs "logs/*.csv"        # replay logged live sessions (spx0dte_field.py --log), one CSV per session
import argparse, glob, itertools, time
import numpy as np, pandas as pd
import plotly.graph_objects as go
from spx0dte_field import Engine, Snapshot, minutes_to_close

FEATS = ["bias", "conf", "g", "s_dens", "s_rr", "s_flow", "s_reg", "z_rv", "straddle", "flipd", "mtc", "agree"]
IDX = {k: i for i, k in enumerate(FEATS)}
MIN_OOS_SESSIONS = 10      # below this the session-bootstrap is meaningless; p is forced to 1.0
FEE = 0.0065          # index points per contract per side (about $0.65)
GRIDS = {
    "vert": dict(b=[0.15, 0.3], c=[0.3, 0.6], w=[10, 20], tp=[0.5, 1.0], hold=[15, 45]),
    "gamma": dict(z=[1.0, 2.0, 3.0], trend=[0, 1], tp_pts=[1.0, 2.0], hold=[10, 30]),
    "fly": dict(g=[0.25, 0.6], w=[15, 25], tp=[0.3, 0.6], hold=[30, 60]),
}
def configs(fam):
    g = GRIDS[fam]; ks = list(g)
    return [dict(zip(ks, v)) for v in itertools.product(*[g[k] for k in ks])]

def replay_csv(path):
    df = pd.read_csv(path); df["t"] = pd.to_datetime(df["t"])
    for t, g in df.groupby("t", sort=True):
        K = np.sort(g["strike"].unique()); d = {}
        for side in "CP":
            x = g[g["right"] == side].set_index("strike").reindex(K)
            d[side] = {k: x[k].values.astype(float) for k in ("bid", "ask", "last", "vol", "oi", "iv")}
        yield Snapshot(t.to_pydatetime(), float(g["spot"].iloc[0]), K, d["C"], d["P"])

def record_session(snaps, mode="inferred"):
    eng = Engine(mode=mode); rows = []; t = []; S = []; bc = []; ac = []; bp = []; ap = []
    for s in snaps:
        eng.update(s); L = eng.last; cm = list(L["comps"].values())
        fd = (L["S"] - L["flip"]) / L["straddle"] if np.isfinite(L["flip"]) else np.nan
        rows.append([L["bias"], L["conf"], L["g"], cm[0], cm[1], cm[2], cm[3], L["z_rv"], L["straddle"], fd, minutes_to_close(L["t"]), L["sign_agree"]])
        t.append(L["t"]); S.append(L["S"])
        bc.append(np.asarray(s.c["bid"], float)); ac.append(np.asarray(s.c["ask"], float)); bp.append(np.asarray(s.p["bid"], float)); ap.append(np.asarray(s.p["ask"], float))
    t0 = t[0]
    return dict(F=np.array(rows, float), K=eng.K.copy(), S=np.array(S), t=t, tmin=np.array([(x - t0).total_seconds() / 60 for x in t]),
                bc=np.array(bc), ac=np.array(ac), bp=np.array(bp), ap=np.array(ap))

def _legs(fam, p, dirn, rec, i):
    K, S = rec["K"], rec["S"][i]; dK = K[1] - K[0]; a = int(np.argmin(np.abs(K - S))); n = len(K)
    if fam == "vert":
        k = int(round(p["w"] / dK))
        if dirn > 0 and a + k < n: return [("C", a, 1), ("C", a + k, -1)]
        if dirn < 0 and a - k >= 0: return [("P", a, 1), ("P", a - k, -1)]
        return None
    if fam == "gamma":
        ic = a if K[a] >= S else a + 1
        return [("C", ic, 1), ("P", ic - 1, 1)] if 1 <= ic < n else None
    k = int(round(p["w"] / dK))
    return [("C", a, -1), ("P", a, -1), ("C", a + k, 1), ("P", a - k, 1)] if a - k >= 0 and a + k < n else None

def _entryq(rec, side, long_): return rec["ac" if side == "C" else "ap"] if long_ else rec["bc" if side == "C" else "bp"]
def _exitq(rec, side, long_): return rec["bc" if side == "C" else "bp"] if long_ else rec["ac" if side == "C" else "ap"]

def sim_trades(rec, fam, p, mask=None, rng=None):
    F = rec["F"]; n = len(F); tm = rec["tmin"]; mtc = F[:, IDX["mtc"]]
    bias, conf, g, z = F[:, 0], F[:, 1], F[:, 2], F[:, IDX["z_rv"]]
    with np.errstate(invalid="ignore"):
        if mask is None:
            if fam == "vert": cond = (np.abs(bias) >= p["b"]) & (conf >= p["c"])
            elif fam == "gamma": cond = (z >= p["z"]) & ((g < -0.25) if p["trend"] else np.ones(n, bool))
            else: cond = g >= p["g"]
            dirs = np.sign(bias)
        else:
            cond = mask; dirs = rng.choice([-1, 1], n)
        cond = cond & (tm >= 10) & (mtc >= 45)
    cand = np.where(cond)[0]; tc = tm[cand]; out = []; k = 0
    close5 = np.where(mtc <= 5)[0]; c5 = close5[0] if len(close5) else n - 1
    while k < len(cand):
        i = cand[k]; legs = _legs(fam, p, dirs[i], rec, i)
        if legs is None: k += 1; continue
        cost = 0.0; ok = True
        for side, idx, q in legs:
            px = _entryq(rec, side, q > 0)[i, idx]
            if not np.isfinite(px) or px <= 0: ok = False; break
            cost += q * px
        fees = FEE * 2 * sum(abs(q) for _, _, q in legs)
        if not ok: k += 1; continue
        if fam == "vert":
            if cost < 0.2: k += 1; continue
            tp, sl = p["tp"] * cost, 0.5 * cost
        elif fam == "gamma":
            if cost < 0.2: k += 1; continue
            tp, sl = p["tp_pts"], 0.5 * cost
        else:
            cr = -cost
            if cr < 0.3: k += 1; continue
            tp, sl = p["tp"] * cr, cr
        jend = min(int(np.searchsorted(tm, tm[i] + p["hold"], side="left")), c5, n - 1)
        if jend <= i: k += 1; continue
        js = np.arange(i + 1, jend + 1); proceeds = np.zeros(len(js))
        for side, idx, q in legs: proceeds += q * _exitq(rec, side, q > 0)[js, idx]
        pnl = proceeds - cost - fees; valid = np.isfinite(pnl)
        trig = ((pnl >= tp) | (pnl <= -sl)) & valid
        if trig.any(): e = int(np.argmax(trig))
        else:
            v = np.where(valid)[0]
            if len(v) == 0: k += 1; continue
            e = int(v[-1])
        out.append(100.0 * pnl[e])
        k = int(np.searchsorted(tc, tm[js[e]] + 5, side="left"))
    return np.array(out)

def cluster_boot(by_sess, B=2000, seed=0):
    ss = [np.asarray(x, float) for x in by_sess if len(x) > 0]
    if not ss: return dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=0)
    sums = np.array([x.sum() for x in ss]); ns = np.array([len(x) for x in ss]); m = len(ss)
    r = np.random.default_rng(seed).integers(0, m, (B, m)); means = sums[r].sum(1) / ns[r].sum(1)
    return dict(mean=float(sums.sum() / ns.sum()), lo=float(np.percentile(means, 2.5)), hi=float(np.percentile(means, 97.5)), p=float((means <= 0).mean()), n=int(ns.sum()))

def cluster_boot_diff(a_by, b_by, B=2000, seed=0):
    idx = [i for i in range(len(a_by)) if a_by[i] is not None and b_by[i] is not None and len(a_by[i]) + len(b_by[i]) > 0]
    if not idx: return dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    sa = np.array([np.sum(a_by[i]) for i in idx]); na = np.array([len(a_by[i]) for i in idx])
    sb = np.array([np.sum(b_by[i]) for i in idx]); nb = np.array([len(b_by[i]) for i in idx]); m = len(idx)
    r = np.random.default_rng(seed).integers(0, m, (B, m))
    d = sa[r].sum(1) / np.maximum(na[r].sum(1), 1) - sb[r].sum(1) / np.maximum(nb[r].sum(1), 1)
    return dict(mean=float(sa.sum() / max(na.sum(), 1) - sb.sum() / max(nb.sum(), 1)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=float((d <= 0).mean()))

def holm(ps):
    ps = np.array(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0; m = len(ps)
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj

def build_cache(recs, cache, budget_s=24):
    t0 = time.time()
    for fam in GRIDS:
        for ci, p in enumerate(configs(fam)):
            for si, rec in enumerate(recs):
                if (fam, ci, si) in cache: continue
                cache[(fam, ci, si)] = sim_trades(rec, fam, p)
                if time.time() - t0 > budget_s: return False
    return True

def walk_forward(recs, cache, min_train=12, block=5, min_trades=25, baseline_seed=1):
    M = len(recs); res = {fam: dict(oos=[None] * M, base=[None] * M, chosen=[]) for fam in GRIDS}
    rng = np.random.default_rng(baseline_seed)
    for b in range(min_train, M, block):
        for fam in GRIDS:
            cf = configs(fam); best = None; bm = -1e9
            for ci in range(len(cf)):
                tr = [cache[(fam, ci, si)] for si in range(b)]; n = sum(len(x) for x in tr)
                if n < min_trades: continue
                m = sum(x.sum() for x in tr) / n
                if m > bm: bm, best, bn = m, ci, n
            if best is None: continue
            res[fam]["chosen"].append((b, cf[best], bm, bn))
            q = min(0.5, 1.5 * bn / max(b, 1) / len(recs[0]["S"]))
            for si in range(b, min(b + block, M)):
                res[fam]["oos"][si] = cache[(fam, best, si)]
                mk = rng.random(len(recs[si]["S"])) < q
                res[fam]["base"][si] = sim_trades(recs[si], fam, cf[best], mask=mk, rng=rng)
    return res

def report(res):
    rows = []; ps = []
    for fam, r in res.items():
        oos = [x for x in r["oos"] if x is not None]; base = [x for x in r["base"] if x is not None]
        c = cluster_boot(oos); bse = cluster_boot(base, seed=2); ex = cluster_boot_diff(r["oos"], r["base"], seed=3)
        n_sess = sum(1 for x in oos if len(x) > 0)
        if n_sess < MIN_OOS_SESSIONS: ex = dict(ex, p=1.0)
        allp = np.concatenate(oos) if oos else np.array([]); sd = allp.std() if len(allp) > 1 else np.nan
        need = (2.8 * sd / ex["mean"]) ** 2 if c["n"] and ex["mean"] > 0 else np.nan
        rows.append(dict(family=fam, oos_sessions=n_sess, oos_trades=c["n"], mean_usd=c["mean"], random_entry_usd=bse["mean"], excess_usd=ex["mean"],
                         excess_lo=ex["lo"], excess_hi=ex["hi"], p_excess=ex["p"], win=float((allp > 0).mean()) if len(allp) else np.nan, trades_needed=need))
        ps.append(ex["p"] if np.isfinite(ex["p"]) else 1.0)
    df = pd.DataFrame(rows); df["p_holm"] = holm(ps); return df

def equity_figure(res, title):
    fig = go.Figure()
    for fam, r in res.items():
        a = [x for x in r["oos"] if x is not None]; bb = [x for x in r["base"] if x is not None]
        if a: fig.add_trace(go.Scatter(y=np.cumsum(np.concatenate(a)), name=f"{fam} (signal)"))
        if bb: fig.add_trace(go.Scatter(y=np.cumsum(np.concatenate(bb)), name=f"{fam} (random entry)", line=dict(dash="dot")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#070a12", plot_bgcolor="#070a12", height=420, title=title,
                      xaxis_title="out-of-sample trade #", yaxis_title="cumulative P&L ($ per 1-lot package)")
    return fig

def selftest_sessions(link, n, seed0):
    from spx0dte_field import SimFeed
    recs = []
    for k in range(n):
        r = np.random.default_rng(seed0 + k)
        eng = Engine(); feed = SimFeed(eng, regime=r.choice(["neg", "pos"]), seed=int(seed0 + k), link=link, base_iv=float(r.uniform(0.12, 0.2)))
        snaps = []
        while minutes_to_close(feed.t) > 1.5: snaps.append(feed.step())
        recs.append(record_session(snaps))
    return recs

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--logs"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--export-rules", default=None); a = ap.parse_args()
    if a.selftest:
        for link in (0.0, 0.25, 1.0):
            recs = selftest_sessions(link, 30, 1000); cache = {}; build_cache(recs, cache, 1e9)
            print("link", link); print(report(walk_forward(recs, cache)).round(2).to_string())
    elif a.logs:
        recs = [record_session(replay_csv(f)) for f in sorted(glob.glob(a.logs))]; cache = {}; build_cache(recs, cache, 1e9)
        res = walk_forward(recs, cache); rep = report(res); print(rep.round(2).to_string()); equity_figure(res, "Out-of-sample equity").write_html("research_report.html")
        if a.export_rules:
            from papertrade import export_rules
            export_rules(res, rep, a.export_rules)
