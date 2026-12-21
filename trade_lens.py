# trade_lens.py -- "what you need to believe" lens for the chain dashboard.
#   python trade_lens.py chain.csv --minutes 2085.7 --out lens
# Prices a set of defined-risk structures at the quotes (buy at ask, sell at bid), holds to the close, and shows
# P(profit) and expected P&L under the market-implied density and under lognormal densities at k x ATM vol.
import argparse, numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
import chain_snapshot as cs

MULT = 100
def structures(df, F):
    K = lambda x: float(df.strike.iloc[(df.strike - x).abs().argmin()])
    a = K(F)
    return {
        "Long straddle": [(a, "C", 1), (a, "P", 1)],
        f"Long strangle {K(a-25):.0f}P/{K(a+25):.0f}C": [(K(a-25), "P", 1), (K(a+25), "C", 1)],
        f"Iron fly {a:.0f} +/-25": [(a, "C", -1), (a, "P", -1), (K(a+25), "C", 1), (K(a-25), "P", 1)],
        f"Iron condor {K(a-35):.0f}/{K(a+35):.0f} w25": [(K(a-35), "P", -1), (K(a-60), "P", 1), (K(a+35), "C", -1), (K(a+60), "C", 1)],
        f"Call debit {a:.0f}/{K(a+30):.0f}": [(a, "C", 1), (K(a+30), "C", -1)],
        f"Put debit {a:.0f}/{K(a-30):.0f}": [(a, "P", 1), (K(a-30), "P", -1)],
        f"Put credit {K(a-35):.0f}/{K(a-60):.0f}": [(K(a-35), "P", -1), (K(a-60), "P", 1)],
        f"Call credit {K(a+35):.0f}/{K(a+60):.0f}": [(K(a+35), "C", -1), (K(a+60), "C", 1)],
    }

def entry(df, legs):
    cost = 0.0
    for k, side, q in legs:
        r = df.loc[df.strike == k].iloc[0]; px = r[f"{side.lower()}_ask"] if q > 0 else r[f"{side.lower()}_bid"]; cost += q * px
    return cost

def pnl(S, legs, cost):  # cost is in index points; result in dollars
    p = np.zeros_like(S)
    for k, side, q in legs: p += q * (np.maximum(S - k, 0) if side == "C" else np.maximum(k - S, 0))
    return (p - cost) * MULT

def scenario_dist(Kg, q, F, m=1.0, drift=0.0):
    # Market-implied density with its log-moves scaled by m (keeps the skew), re-centred on the forward, then shifted by `drift` points.
    w = q * np.gradient(Kg); w = w / w.sum(); x = np.log(Kg / F)
    c = np.log(np.sum(w * np.exp(m * x))); return w, F * np.exp(m * x - c) + drift

def analyse(df, F, T, iv_atm, Kg, q, mults=np.round(np.arange(0.5, 2.01, 0.1), 2), drifts=np.arange(-40, 41, 10)):
    out = []
    w1, S1 = scenario_dist(Kg, q, F)
    for name, legs in structures(df, F).items():
        cost = entry(df, legs); P = pnl(Kg, legs, cost)
        mid = 0.0
        for k, side, qty in legs:
            r = df.loc[df.strike == k].iloc[0]; mid += qty * (r[f"{side.lower()}_bid"] + r[f"{side.lower()}_ask"]) / 2
        err = float(np.sum(w1 * pnl(S1, legs, 0.0)) - mid * MULT)            # how far the fitted density is from the quoted mids for this structure
        adj = lambda w, S: float(np.sum(w * pnl(S, legs, 0.0))) - err - cost * MULT
        ev_v = [adj(*scenario_dist(Kg, q, F, m=m)) for m in mults]; ev_d = [adj(*scenario_dist(Kg, q, F, drift=d)) for d in drifts]
        win = lambda m: float(np.sum(scenario_dist(Kg, q, F, m=m)[0] * (pnl(scenario_dist(Kg, q, F, m=m)[1], legs, cost) > 0)))
        be = [float(Kg[i]) for i in np.where(np.sign(P[:-1]) * np.sign(P[1:]) < 0)[0]]
        cross = lambda arr, xs: next((xs[j] - arr[j] * (xs[j + 1] - xs[j]) / (arr[j + 1] - arr[j]) for j in range(len(arr) - 1) if np.sign(arr[j]) * np.sign(arr[j + 1]) < 0), np.nan)
        lo, hi = P.min(), P.max(); unb = (P[0] > 0.9 * hi or P[-1] > 0.9 * hi) and hi > 5000
        out.append(dict(name=name, legs=legs, cost=cost * MULT, spread_cost=(cost - mid) * MULT, maxloss=float(lo), maxgain=(np.inf if unb else float(hi)), be=be,
                        pop=[win(0.8), win(1.0), win(1.2)], ev_v=ev_v, ev_d=ev_d, req_v=cross(np.array(ev_v), mults), req_d=cross(np.array(ev_d), drifts), P=P))
    return out, mults, drifts

def render(df, F, spot, T, iv_atm, Kg, q, res, mults, drifts, title):
    fig = make_subplots(rows=3, cols=2, row_heights=[0.38, 0.31, 0.31], vertical_spacing=0.09, horizontal_spacing=0.05,
        specs=[[{"secondary_y": True}, {"type": "table"}], [{"colspan": 2}, None], [{"colspan": 2}, None]],
        subplot_titles=("PAYOFF AT THE CLOSE vs implied density (1 lot)", "WHAT EACH STRUCTURE COSTS AND WHAT YOU HAVE TO BELIEVE",
                        "EXPECTED $ IF REALISED MOVES ARE k x WHAT THE MARKET PRICES (shape and skew kept; 1.0x = cost of crossing the spread)",
                        "EXPECTED $ IF THE WHOLE DISTRIBUTION SHIFTS BY d POINTS (market centre = 0)"))
    lo, hi = F - 130, F + 130; mk = (Kg >= lo) & (Kg <= hi)
    fig.add_trace(go.Scatter(x=Kg[mk], y=q[mk] / np.trapezoid(q, Kg), fill="tozeroy", line=dict(width=0), fillcolor="rgba(120,160,255,0.18)", name="implied density", showlegend=False), 1, 1, secondary_y=True)
    for r in res[:6]: fig.add_trace(go.Scatter(x=Kg[mk], y=r["P"][mk], mode="lines", name=r["name"]), 1, 1)
    fig.add_vline(x=F, line=dict(color="white", width=1), row=1, col=1); fig.add_hline(y=0, line=dict(color="#888", width=1), row=1, col=1)
    fig.update_yaxes(title_text="P&L $", row=1, col=1, secondary_y=False); fig.update_yaxes(showticklabels=False, secondary_y=True, row=1, col=1)
    fm = lambda v: ("unbounded" if not np.isfinite(v) else f"{v:,.0f}"); nn = lambda v, f: ("never" if not np.isfinite(v) else f.format(v))
    fig.add_trace(go.Table(header=dict(values=["Structure", "Debit(+)/credit(-) $", "Cost to cross $", "Max loss $", "Max gain $", "Break-evens", "P(win) 0.8x/1.0x/1.2x", "Needs RV/IV", "Needs drift pts"], fill_color="#16213a", font=dict(color="#ddd", size=10), align="left"),
        cells=dict(values=[[r["name"] for r in res], [f"{r['cost']:+.0f}" for r in res], [f"{r['spread_cost']:.0f}" for r in res], [fm(r["maxloss"]) for r in res], [fm(r["maxgain"]) for r in res],
                           [" / ".join(f"{b:.0f}" for b in r["be"]) for r in res], [" / ".join(f"{p:.0%}" for p in r["pop"]) for r in res],
                           [nn(r["req_v"], "{:.2f}x") for r in res], [nn(r["req_d"], "{:+.0f}") for r in res]], fill_color="#0b0f1a", font=dict(color="#ddd", size=10), align="left")), 1, 2)
    names = [r["name"] for r in res]
    for row, key, xs, fmt, xt in ((2, "ev_v", mults, "{:.1f}x", "realised move as a multiple of what the market prices"), (3, "ev_d", drifts, "{:+.0f}", "shift of the close vs the market's centre (index points)")):
        Z = np.array([r[key] for r in res]); zm = max(abs(Z).max(), 1)
        fig.add_trace(go.Heatmap(z=Z, x=[fmt.format(x) for x in xs], y=names, zmin=-zm, zmax=zm, colorscale=[[0, "#e8472b"], [0.5, "#0b0f1a"], [1, "#2e9be6"]], showscale=False,
            text=[[f"{v:+.0f}" for v in rw] for rw in Z], texttemplate="%{text}", hovertemplate="%{y}<br>%{x}<br>%{z:+.0f} $<extra></extra>"), row, 1)
        fig.update_yaxes(autorange="reversed", row=row, col=1); fig.update_xaxes(title_text=xt, row=row, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", plot_bgcolor="#0b0f1a", height=1300, width=1700, margin=dict(t=90, l=60, r=20, b=50),
                      legend=dict(orientation="h", y=1.05, x=0), title=dict(text=title, x=0.01, xanchor="left", font=dict(size=14)))
    return fig

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--minutes", type=float, default=2085.7); ap.add_argument("--out", default="lens"); a = ap.parse_args()
    df, F, spot, T = cs.load(a.csv, a.minutes); Kg, ivg, q, sp, xr = cs.smile_density(df, F, T); iv_atm = float(np.interp(F, df.strike, df.iv_mid.interpolate().bfill().ffill()))
    res, mults, drifts = analyse(df, F, T, iv_atm, Kg, q)
    fig = render(df, F, spot, T, iv_atm, Kg, q, res, mults, drifts, f"Trade lens | forward {F:.1f} | ATM IV {iv_atm:.1%} | held to the close, filled at bid/ask")
    fig.write_html(a.out + ".html"); fig.write_image(a.out + ".png", width=1700, height=1300)
