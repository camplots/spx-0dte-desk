# chain_snapshot.py -- analysis dashboard from a digitised option-chain snapshot (e.g. phone screenshots).
#   python chain_snapshot.py spx_chain_2026-12-17_1200ET.csv --minutes-to-close 240 --html chain_dashboard.html --png chain_dashboard.png
# CSV columns: strike,c_bid,c_bid_sz,c_ask,c_ask_sz,p_bid,p_bid_sz,p_ask,p_ask_sz,spot_img (flag/img/clock optional)
import argparse
import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.interpolate import UnivariateSpline
import plotly.graph_objects as go
from plotly.subplots import make_subplots

MIN_YR = 525600.0
FEE = 0.0065

def bsp(S, K, T, v, right):
    d1 = (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T)); d2 = d1 - v * np.sqrt(T)
    return S * ndtr(d1) - K * ndtr(d2) if right == "C" else K * ndtr(-d2) - S * ndtr(-d1)
def bsd(S, K, T, v, right):
    d1 = (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T)); return ndtr(d1) if right == "C" else ndtr(d1) - 1
def bsg(S, K, T, v):
    d1 = (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T)); return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S * v * np.sqrt(T))
def ivsolve(price, S, K, T, right):
    intr = max(S - K, 0) if right == "C" else max(K - S, 0)
    if not np.isfinite(price) or price <= intr + 1e-6: return np.nan
    try: return brentq(lambda v: bsp(S, K, T, v, right) - price, 1e-4, 5.0)
    except Exception: return np.nan

def level_name(df):
    # autofeed.py derives the level from put-call parity; it is not the published index
    return "options-implied index" if "img" in df.columns and (df.img == "IB Gateway").all() else "index"

def load(path, minutes_to_close):
    df = pd.read_csv(path).sort_values("strike").reset_index(drop=True)
    T = minutes_to_close / MIN_YR
    df["c_mid"] = (df.c_bid + df.c_ask) / 2; df["p_mid"] = (df.p_bid + df.p_ask) / 2
    df["parity_fwd"] = df.strike + df.c_mid - df.p_mid
    spot = float(np.median(df.spot_img.unique()))
    near = df[np.abs(df.strike - spot) <= 60]; F = float(np.median(near.parity_fwd))
    for col, right in (("c", "C"), ("p", "P")):
        for side in ("bid", "mid", "ask"):
            df[f"{col}_iv_{side}"] = [ivsolve(r[f"{col}_{side}"], F, r.strike, T, right) for _, r in df.iterrows()]
    otm = df.strike >= F
    for side in ("bid", "mid", "ask"):
        df[f"iv_{side}"] = np.where(otm, df[f"c_iv_{side}"], df[f"p_iv_{side}"])
    # quote pressure: microprice leans toward the thinner side
    for col in ("c", "p"):
        b, a, sb, sa = df[f"{col}_bid"], df[f"{col}_ask"], df[f"{col}_bid_sz"], df[f"{col}_ask_sz"]
        df[f"{col}_imb"] = (sb - sa) / (sb + sa)
        df[f"{col}_micro_minus_mid"] = (a * sb + b * sa) / (sb + sa) - (a + b) / 2
        df[f"{col}_spread"] = a - b
    return df, F, spot, T

def smile_density(df, F, T):
    d = df[(df.iv_mid.notna()) & (np.where(df.strike >= F, df.c_mid, df.p_mid) >= 0.5)]
    x = np.log(d.strike.values / F); y = d.iv_mid.values
    sp = UnivariateSpline(x, y, k=3, s=len(x) * (0.012 ** 2))
    Kg = np.arange(F - 300, F + 300.5, 1.0); xg = np.log(Kg / F)
    ivg = np.where(xg < x.min(), float(sp(x.min())), np.where(xg > x.max(), float(sp(x.max())), sp(np.clip(xg, x.min(), x.max()))))
    ivg = np.clip(ivg, 0.05, 2.0)
    C = np.array([bsp(F, k, T, v, "C") for k, v in zip(Kg, ivg)])
    q = np.clip(np.gradient(np.gradient(C, Kg), Kg), 0, None); q = q / np.trapezoid(q, Kg)
    return Kg, ivg, q, sp, (x.min(), x.max())

def moments(Kg, q, F):
    m = np.trapezoid(Kg * q, Kg); sd = np.sqrt(np.trapezoid((Kg - m) ** 2 * q, Kg)); sk = np.trapezoid(((Kg - m) / sd) ** 3 * q, Kg)
    cdf = np.cumsum(q) / np.sum(q); med = float(np.interp(0.5, cdf, Kg)); mode = float(Kg[np.argmax(q)])
    P = lambda lo, hi: float(np.trapezoid(q[(Kg >= lo) & (Kg <= hi)], Kg[(Kg >= lo) & (Kg <= hi)]))
    return dict(mean=float(m), sd=float(sd), skew=float(sk), median=med, mode=mode, p_up=P(F, 1e9), p_dn50=P(0, F - 50), p_up50=P(F + 50, 1e9), p_dn25=P(0, F - 25), p_up25=P(F + 25, 1e9))

def packages(df, F, T, iv_atm, horizon=10.0, tp=1.0, mults=(0.6, 0.8, 1.0, 1.2, 1.5, 2.0), N=4000, seed=1):
    K = df.strike.values; n = len(K); h = horizon / MIN_YR
    ivc = df.c_iv_mid.values; ivp = df.p_iv_mid.values
    ok_c = np.isfinite(df.c_ask) & np.isfinite(df.c_bid) & np.isfinite(ivc) & (df.c_ask > 0.3)
    ok_p = np.isfinite(df.p_ask) & np.isfinite(df.p_bid) & np.isfinite(ivp) & (df.p_ask > 0.3)
    ci = [i for i in range(n) if ok_c[i] and F - 10 <= K[i] <= F + 40]; pi = [i for i in range(n) if ok_p[i] and F - 40 <= K[i] <= F + 10]
    cands = []
    for i in ci:
        for j in pi:
            for a in (1, 2, 3, 4):
                for b in (1, 2, 3, 4):
                    dl = a * bsd(F, K[i], T, ivc[i], "C") + b * bsd(F, K[j], T, ivp[j], "P")
                    if abs(dl) > 0.06: continue
                    cost = a * df.c_ask[i] + b * df.p_ask[j]; spr = a * df.c_spread[i] + b * df.p_spread[j] + FEE * 2 * (a + b)
                    gam = a * bsg(F, K[i], T, ivc[i]) + b * bsg(F, K[j], T, ivp[j])
                    th = a * (bsp(F, K[i], T, ivc[i], "C") - bsp(F, K[i], T - h, ivc[i], "C")) + b * (bsp(F, K[j], T, ivp[j], "P") - bsp(F, K[j], T - h, ivp[j], "P"))
                    req = np.sqrt(max(2 * (th + spr) / (gam * F * F * h), 0))
                    cands.append(dict(name=f"+{a} C{K[i]:.0f} +{b} P{K[j]:.0f}", fam="long gamma", legs=[("C", i, a), ("P", j, b)], cost=cost, spr=spr, delta=dl, gamma=gam, theta=th, req=req))
    for c in cands: c["gp15"] = 0.5 * c["gamma"] * (1.5 * iv_atm) ** 2 * F * F * h      # gamma P&L (pts) at 1.5x vol over the horizon
    cands = [c for c in cands if c["gp15"] >= tp]                                   # take-profit must be reachable
    best = min((c["req"] for c in cands), default=np.nan)                          # late in the day no long-gamma package may reach take-profit
    pool = sorted([c for c in cands if c["req"] <= best + 0.05 * iv_atm], key=lambda c: c["cost"])
    long_c, seen = [], set()
    for c in pool:
        if c["name"] not in seen: long_c.append(c); seen.add(c["name"])
        if len(long_c) == 5: break
    a_ = int(np.argmin(np.abs(K - F)))
    st_ = [c for c in cands if c["name"] == f"+1 C{K[a_]:.0f} +1 P{K[a_]:.0f}"]
    if st_ and st_[0]["name"] not in seen: long_c.append(st_[0])
    a0 = int(np.argmin(np.abs(K - F))); idx = {float(k): i for i, k in enumerate(K)}; flies = []
    for w in (15, 20, 25, 30):
        ic, ip = idx.get(float(K[a0] + w)), idx.get(float(K[a0] - w))
        if ic is None or ip is None: continue
        legs = [("C", a0, -1), ("P", a0, -1), ("C", ic, 1), ("P", ip, 1)]
        cr = df.c_bid[a0] + df.p_bid[a0] - df.c_ask[ic] - df.p_ask[ip]
        spr = df.c_spread[a0] + df.p_spread[a0] + df.c_spread[ic] + df.p_spread[ip] + FEE * 8
        flies.append(dict(name=f"fly {K[a0]:.0f} w{w}", fam="iron fly", legs=legs, cost=-cr, spr=spr, delta=np.nan, gamma=np.nan, theta=np.nan, req=np.nan, width=w, risk=w + (-cr)))
    rng = np.random.default_rng(seed); steps = int(horizon); dt = h / steps; res = []
    ivmap = lambda s, i: (ivc if s == "C" else ivp)[i]
    for c in long_c + flies:
        row = dict(name=c["name"], fam=c["fam"], outlay=100 * (c["risk"] if c["fam"] == "iron fly" else c["cost"]), credit=(-100 * c["cost"] if c["fam"] == "iron fly" else 0.0), spread=c["spr"], req_ratio=c["req"] / iv_atm if np.isfinite(c["req"]) else np.nan, delta=c["delta"], E={}, P={})
        credit = -c["cost"] if c["fam"] == "iron fly" else None
        tpv = tp if c["fam"] == "long gamma" else 0.3 * credit; slv = 0.5 * c["cost"] if c["fam"] == "long gamma" else c["risk"]
        for m in mults:
            z = rng.standard_normal((N, steps)); S = F * np.exp(np.cumsum(-0.5 * (m * iv_atm) ** 2 * dt + m * iv_atm * np.sqrt(dt) * z, axis=1))
            Tt = np.maximum(T - dt * np.arange(1, steps + 1), 0.25 / MIN_YR)[None, :]
            pnl = np.zeros((N, steps))
            for s, i, q in c["legs"]:
                v = bsp(S, K[i], Tt, ivmap(s, i), s) - float(bsp(F, K[i], T, ivmap(s, i), s)); pnl += q * v
            pnl -= c["spr"]
            hit = ((pnl >= tpv) | (pnl <= -slv)); first = np.where(hit.any(1), hit.argmax(1), steps - 1)
            fin = pnl[np.arange(N), first]
            row["E"][m] = 100 * float(fin.mean()); row["P"][m] = float((pnl.max(1) >= tpv).mean())
        res.append(row)
    return res

def dashboard(df, F, spot, T, minutes_to_close):
    iv_atm = float(np.nanmean([df.c_iv_mid[np.argmin(np.abs(df.strike - F))], df.p_iv_mid[np.argmin(np.abs(df.strike - F))]]))
    a0 = int(np.argmin(np.abs(df.strike - F))); straddle = float(df.c_mid[a0] + df.p_mid[a0])
    Kg, ivg, q, sp, xr = smile_density(df, F, T); mo = moments(Kg, q, F)
    ln_q = np.exp(-0.5 * ((np.log(Kg / F) + 0.5 * iv_atm ** 2 * T) / (iv_atm * np.sqrt(T))) ** 2) / (Kg * iv_atm * np.sqrt(T) * np.sqrt(2 * np.pi))
    ln_q = ln_q / np.trapezoid(ln_q, Kg)
    has_oi = "c_oi" in df.columns
    gex = None
    if has_oi:
        ivf = pd.Series(df.iv_mid.values).interpolate().bfill().ffill().clip(0.03, 3.0).values
        Kx = df.strike.values; pos = df.c_oi.values - df.p_oi.values       # convention: dealers long calls, short puts
        gam = bsg(F, Kx, T, ivf); df["gex"] = pos * gam * 100 * F * F * 0.01 / 1e9
        grid = F * (1 + np.linspace(-0.03, 0.03, 121))
        prof = np.array([np.sum(pos * bsg(g_, Kx, T, ivf)) * 100 * g_ * g_ * 0.01 / 1e9 for g_ in grid])
        sc_ = np.where(np.sign(prof[:-1]) * np.sign(prof[1:]) < 0)[0]
        flip = np.nan
        if len(sc_):
            j = sc_[np.argmin(np.abs(grid[sc_] - F))]; flip = grid[j] - prof[j] * (grid[j + 1] - grid[j]) / (prof[j + 1] - prof[j])
        otm_c = df[df.strike >= F]; otm_p = df[df.strike <= F]
        gex = dict(total=float(df.gex.sum()), flip=float(flip), call_wall=float(otm_c.strike[otm_c.c_oi.idxmax()]), call_wall_oi=float(otm_c.c_oi.max()),
                   put_wall=float(otm_p.strike[otm_p.p_oi.idxmax()]), put_wall_oi=float(otm_p.p_oi.max()), grid=grid, prof=prof)
    long_h = minutes_to_close > 600          # quotes priced more than ~10 trading hours out: short-horizon package maths is not meaningful
    pk = [] if long_h else packages(df, F, T, iv_atm)
    mults = list(pk[0]["E"].keys()) if pk else []
    fig = make_subplots(rows=3, cols=3, row_heights=[0.36, 0.30, 0.34], vertical_spacing=0.09, horizontal_spacing=0.07,
        specs=[[{}, {}, {}], [{}, {}, {}], [{"colspan": 2}, None, {"type": "table"}]],
        subplot_titles=("IMPLIED VOL SMILE (OTM mids; band = bid/ask)", "IMPLIED DENSITY TO THE CLOSE vs lognormal at ATM vol", "DATA CHECK: put-call parity forward by strike",
                        *(("OPEN INTEREST: calls left, puts right", "DEALER GAMMA BY STRIKE (OI convention), $bn per 1%") if has_oi else ("QUOTE PRESSURE: calls (bid-heavy right, ask-heavy left)", "QUOTE PRESSURE: puts")), "COST TO CROSS: bid-ask spread (index pts)",
                        ("PROBABILITY LADDER: chance of finishing beyond each distance from the forward" if long_h else "EDGE MAP: expected $ per package over 10 min vs realised/implied vol multiple"), ("KEY LEVELS" if long_h else "")))
    d = df[df.iv_mid.notna()]
    fig.add_trace(go.Scatter(x=d.strike, y=d.iv_ask * 100, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=d.strike, y=d.iv_bid * 100, mode="lines", fill="tonexty", fillcolor="rgba(155,231,255,0.25)", line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=d.strike, y=d.iv_mid * 100, mode="markers", marker=dict(color="#9be7ff", size=5), name="OTM mid IV"), 1, 1)
    fig.add_trace(go.Scatter(x=Kg, y=ivg * 100, mode="lines", line=dict(color="#f5d300", width=1.5), name="fit"), 1, 1)
    fig.add_vline(x=F, line=dict(color="white", width=1), row=1, col=1)
    lo_iv, hi_iv = np.nanmin(d.iv_bid.values) * 100, np.nanmax(d.iv_ask.values) * 100; pad = max(1.0, 0.1 * (hi_iv - lo_iv))
    fig.update_xaxes(range=[d.strike.min() - 5, d.strike.max() + 5], row=1, col=1); fig.update_yaxes(range=[max(0, lo_iv - pad), hi_iv + pad], title_text="IV %", row=1, col=1)
    fig.add_trace(go.Scatter(x=Kg, y=q, fill="tozeroy", line=dict(color="#9be7ff"), fillcolor="rgba(155,231,255,0.3)", name="market-implied"), 1, 2)
    fig.add_trace(go.Scatter(x=Kg, y=ln_q, line=dict(color="#aaa", dash="dot"), name="lognormal"), 1, 2)
    fig.add_vline(x=F, line=dict(color="white", width=1), row=1, col=2); fig.update_xaxes(range=[F - 130, F + 130], row=1, col=2)
    fig.add_trace(go.Scatter(x=df.strike, y=df.parity_fwd, mode="markers", marker=dict(size=5, color="#ffb347"), name="parity fwd"), 1, 3)
    fig.add_hline(y=F, line=dict(color="white", width=1), row=1, col=3); fig.add_hline(y=spot, line=dict(color="#888", dash="dot"), row=1, col=3)
    lo_f, hi_f = min(df.parity_fwd.min(), F - 0.5), max(df.parity_fwd.max(), F + 0.5)      # fit the data; still show any bad strike
    fig.update_yaxes(range=[lo_f - 0.25, hi_f + 0.25], row=1, col=3); fig.update_xaxes(range=[df.strike.min() - 5, df.strike.max() + 5], row=1, col=3)
    w = df[np.abs(df.strike - F) <= 110]
    if has_oi:
        fig.add_trace(go.Bar(x=-w.c_oi, y=w.strike, orientation="h", marker_color="#2e9be6", hovertemplate="K %{y:.0f}<br>call OI %{customdata:,.0f}<extra></extra>", customdata=w.c_oi), 2, 1)
        fig.add_trace(go.Bar(x=w.p_oi, y=w.strike, orientation="h", marker_color="#e8472b", hovertemplate="K %{y:.0f}<br>put OI %{x:,.0f}<extra></extra>"), 2, 1)
        fig.add_hline(y=F, line=dict(color="white", width=1), row=2, col=1)
        fig.add_trace(go.Bar(x=w.gex, y=w.strike, orientation="h", marker_color=np.where(w.gex > 0, "#7CFC00", "#ff4fd8"), hovertemplate="K %{y:.0f}<br>%{x:.3f} $bn/1%<extra></extra>"), 2, 2)
        fig.add_hline(y=F, line=dict(color="white", width=1), row=2, col=2)
        if np.isfinite(gex["flip"]): fig.add_hline(y=gex["flip"], line=dict(color="#f5d300", dash="dash"), row=2, col=2)
    for col, c, cid in (() if has_oi else (("c", "#2e9be6", 1), ("p", "#e8472b", 2))):
        fig.add_trace(go.Bar(x=w[f"{col}_imb"], y=w.strike, orientation="h", marker_color=np.where(w[f"{col}_imb"] > 0, "#7CFC00", "#ff4fd8"),
                             customdata=np.c_[w[f"{col}_bid_sz"], w[f"{col}_ask_sz"], w[f"{col}_micro_minus_mid"]],
                             hovertemplate="K %{y:.0f}<br>bid x%{customdata[0]:.0f} / ask x%{customdata[1]:.0f}<br>microprice - mid %{customdata[2]:+.3f}<extra></extra>"), 2, cid)
        fig.add_hline(y=F, line=dict(color="white", width=1), row=2, col=cid); fig.update_xaxes(range=[-1, 1], row=2, col=cid)
    x = df[np.abs(df.strike - F) <= 60]
    fig.add_trace(go.Bar(x=x.strike, y=x.c_spread, marker_color="#2e9be6", name="call spread"), 2, 3)
    fig.add_trace(go.Bar(x=x.strike, y=x.p_spread, marker_color="#e8472b", name="put spread"), 2, 3)
    fig.add_hline(y=1.0, line=dict(color="#f5d300", dash="dot"), row=2, col=3)
    if long_h:
        xs = np.arange(10, 105, 10)
        P = lambda qq, lo, hi: float(np.trapezoid(qq[(Kg >= lo) & (Kg <= hi)], Kg[(Kg >= lo) & (Kg <= hi)]))
        dn = [P(q, 0, F - x) for x in xs]; up = [P(q, F + x, 1e9) for x in xs]; ldn = [P(ln_q, 0, F - x) for x in xs]; lup = [P(ln_q, F + x, 1e9) for x in xs]
        fig.add_trace(go.Bar(x=[f"-{x}" for x in xs], y=dn, marker_color="#e8472b", name="below"), 3, 1)
        fig.add_trace(go.Bar(x=[f"+{x}" for x in xs], y=up, marker_color="#2e9be6", name="above"), 3, 1)
        fig.add_trace(go.Scatter(x=[f"-{x}" for x in xs], y=ldn, mode="lines+markers", line=dict(color="#aaa", dash="dot")), 3, 1)
        fig.add_trace(go.Scatter(x=[f"+{x}" for x in xs], y=lup, mode="lines+markers", line=dict(color="#aaa", dash="dot")), 3, 1)
        fig.update_yaxes(tickformat=".0%", row=3, col=1); fig.update_xaxes(title_text="points from forward<br>dotted = lognormal at ATM vol", row=3, col=1, categoryorder="array", categoryarray=[f"-{x}" for x in xs[::-1]] + [f"+{x}" for x in xs])
        lv = [("Forward (parity)", f"{F:.1f}"), (level_name(df).capitalize(), f"{spot:.1f}"), ("ATM straddle", f"{straddle:.1f} pts (±{straddle / F:.2%})"),
              ("Density 1-sd", f"±{mo['sd']:.0f} pts"), ("Density median / mode", f"{mo['median']:.0f} / {mo['mode']:.0f}")]
        if has_oi:
            lv += [("Call wall (OTM OI)", f"{gex['call_wall']:.0f} ({gex['call_wall_oi']:,.0f})"), ("Put wall (OTM OI)", f"{gex['put_wall']:.0f} ({gex['put_wall_oi']:,.0f})"),
                   ("Convention net gamma", f"{gex['total']:+.2f} $bn/1%"), ("Gamma flip", "none within ±3%" if not np.isfinite(gex["flip"]) else f"{gex['flip']:.0f}")]
        fig.add_trace(go.Table(header=dict(values=["Level", "Value"], fill_color="#16213a", font=dict(color="#ddd", size=11), align="left"),
            cells=dict(values=[[a for a, _ in lv], [b for _, b in lv]], fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left")), 3, 3)
    else:
        names = [r["name"] for r in pk]; Z = np.array([[r["E"][m] for m in mults] for r in pk]); zm = max(abs(Z).max(), 1)
        fig.add_trace(go.Heatmap(z=Z, x=[f"{m:.1f}x" for m in mults], y=names, zmin=-zm, zmax=zm, colorscale=[[0, "#e8472b"], [0.5, "#0b0f1a"], [1, "#2e9be6"]], showscale=False,
                                 text=[[f"{v:+.0f}" for v in row] for row in Z], texttemplate="%{text}", hovertemplate="%{y}<br>RV = %{x} of IV<br>%{z:+.0f} $<extra></extra>"), 3, 1)
        fig.update_yaxes(autorange="reversed", row=3, col=1); fig.update_xaxes(title_text="realised vol as a multiple of ATM implied vol", row=3, col=1)
        fig.add_trace(go.Table(header=dict(values=["Package", "Capital $", "Spread pts", "Break-even RV / IV"], fill_color="#16213a", font=dict(color="#ddd", size=11), align="left"),
            cells=dict(values=[names, [f"{r['outlay']:.0f}" for r in pk], [f"{r['spread']:.2f}" for r in pk], [("-" if not np.isfinite(r["req_ratio"]) else f"{r['req_ratio']:.2f}x") for r in pk]],
                       fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left")), 3, 3)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#070a12", plot_bgcolor="#070a12", height=1180, showlegend=False, margin=dict(l=55, r=20, t=110, b=40), font=dict(size=11),
        title=dict(text=(f"SPX chain snapshot  |  forward {F:.1f} ({level_name(df)} {spot:.1f})  |  priced over {minutes_to_close:.0f} min  |  ATM IV {iv_atm:.1%}  |  straddle {straddle:.1f} pts"
                         f"<br><sup>density: mean {mo['mean']:.1f}, sd {mo['sd']:.1f}, skew {mo['skew']:+.2f}, median {mo['median']:.1f}, P(up) {mo['p_up']:.0%}, P(&lt;-25) {mo['p_dn25']:.1%} vs P(&gt;+25) {mo['p_up25']:.1%}, "
                         f"P(&lt;-50) {mo['p_dn50']:.1%} vs P(&gt;+50) {mo['p_up50']:.1%}</sup>"
                         + (f"<br><sup>open interest (OTM walls): calls {gex['call_wall']:.0f}, puts {gex['put_wall']:.0f}; OI-convention net gamma {gex['total']:+.2f} $bn per 1% (dealers long calls, short puts)</sup>" if has_oi else "")), x=0.01, xanchor="left", font=dict(size=14)))
    fig.update_layout(barmode="overlay", margin=dict(t=130))
    return fig, dict(F=F, spot=spot, iv_atm=iv_atm, straddle=straddle, mo=mo, pk=pk, gex=gex)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--minutes-to-close", type=float, default=240.0)
    ap.add_argument("--html", default="chain_dashboard.html"); ap.add_argument("--png", default=None); a = ap.parse_args()
    df, F, spot, T = load(a.csv, a.minutes_to_close); fig, info = dashboard(df, F, spot, T, a.minutes_to_close)
    fig.write_html(a.html)
    if a.png: fig.write_image(a.png, width=1700, height=1180)
    print({k: v for k, v in info.items() if k != "pk"})
