# desk.py -- one page: command board (where the metrics agree), the chain dashboard with confluence strikes marked, and the trade lens.
#   python desk.py chain.csv --minutes 2085.7 --hv 0.2394 --out desk
# Votes are equal-weight and UNTESTED. They show how many simple metrics lean the same way, not statistical edge.
import argparse, io, numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
import chain_snapshot as cs, trade_lens as tl, rvtrade as rt, engine_view as ev, lab_view as lw
from datetime import datetime

def confluence(df, F, Kg, q, win=60):
    w = df[np.abs(df.strike - F) <= win].copy()
    w["oi"] = w.c_oi + w.p_oi; w["g"] = w.gex.abs(); w["dens"] = np.interp(w.strike, Kg, q); w["tight"] = -(w.c_spread + w.p_spread) / 2
    for c in ("oi", "g", "dens", "tight"): w["r_" + c] = w[c].rank(pct=True)
    w["score"] = w[["r_oi", "r_g", "r_dens", "r_tight"]].mean(axis=1)
    return w.sort_values("score", ascending=False)

def kind(name):
    return "long" if name.startswith("Long") else ("short" if name.startswith(("Iron", "Put credit", "Call credit")) else "dir")

def votes(df, res, rv_ratio, gex_total, F):
    out = []
    for r in res:
        k = kind(r["name"]); v = {}
        v["Trailing RV vs IV"] = 0 if (k == "dir" or 0.87 <= rv_ratio <= 1.15) else (1 if (k == "long") == (rv_ratio > 1) else -1)
        v["Dealer gamma (assumed sign)"] = 0 if (k == "dir" or abs(gex_total) < 0.5) else (1 if (k == "short") == (gex_total > 0) else -1)
        v["Skew"] = 1 if r["name"].startswith("Put credit") else (-1 if r["name"].startswith("Put debit") else 0)
        cr = r["spread_cost"] / max(abs(r["maxloss"]), 1); v["Cost to cross"] = 1 if cr < 0.025 else (-1 if cr > 0.08 else 0)
        sz = []
        for kk, side, qty in r["legs"]:
            x = df.loc[df.strike == kk].iloc[0]; sz.append(x[f"{side.lower()}_ask_sz"] if qty > 0 else x[f"{side.lower()}_bid_sz"])
        v["Displayed size"] = 1 if min(sz) >= 5 else (-1 if min(sz) <= 1 else 0)
        gap = (r["req_v"] - 1 if k == "long" else (1 - r["req_v"] if k == "short" else abs(r["req_d"]))) if np.isfinite(r["req_v"] if k != "dir" else r["req_d"]) else np.nan
        out.append(dict(name=r["name"], k=k, v=v, total=sum(v.values()), gap=gap, res=r, minsize=min(sz)))
    return sorted(out, key=lambda o: (-o["total"], o["gap"] if np.isfinite(o["gap"]) else 9))

def engine_from_chain(df, spot, minutes, t=None, history=()):
    # run the live engine on the chain(s): earlier snapshots first (history = [(chain, spot, time)]), then this one, so the time-based panels have something to show
    import spx0dte_field as sf
    sf.minutes_to_close = lambda tt: minutes
    eng = sf.Engine(mode="convention")
    def snap(d, sp, tt):
        k = d.strike.values.astype(float); nn = np.full(len(k), np.nan); z = np.zeros(len(k))
        c_ = dict(bid=d.c_bid.values, ask=d.c_ask.values, last=nn.copy(), vol=z.copy(), oi=d.c_oi.values, iv=d.c_iv_mid.values)
        p_ = dict(bid=d.p_bid.values, ask=d.p_ask.values, last=nn.copy(), vol=z.copy(), oi=d.p_oi.values, iv=d.p_iv_mid.values)
        eng.update(sf.Snapshot(tt or datetime(2026, 12, 21, 9, 31), float(sp), k, c_, p_, None))
    for hd, hs, ht in history: snap(hd, hs, ht)
    snap(df, spot, t); return eng

def _t_et(d):
    # quote time from the optional "t" column (UTC) as a naive New York time, which is what the engine panels expect
    return pd.Timestamp(d.t.iloc[0]).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None).to_pydatetime() if "t" in d.columns else None

def build(csv, minutes, hv, out, history=(), label="frozen Friday-close quotes, Monday expiry"):
    import os
    df, F, spot, T = cs.load(csv, minutes); fig_c, info = cs.dashboard(df, F, spot, T, minutes); Kg, ivg, q, sp, xr = cs.smile_density(df, F, T)
    iv_atm = float(np.interp(F, df.strike, df.iv_mid.interpolate().bfill().ffill())); g = info["gex"]; rv_ratio = hv / iv_atm
    res, mults, drifts = tl.analyse(df, F, T, iv_atm, Kg, q); fig_l = tl.render(df, F, spot, T, iv_atm, Kg, q, res, mults, drifts, f"TRADE LENS | held to the close, filled at bid/ask")
    cf = confluence(df, F, Kg, q); top = cf.head(3); board = votes(df, res, rv_ratio, g["total"], F)
    for _, r in top.iterrows():                                     # mark confluence strikes on every strike-indexed panel
        for rc in ((1, 1), (1, 2), (1, 3), (2, 3)): fig_c.add_vrect(x0=r.strike - 2.5, x1=r.strike + 2.5, fillcolor="#f5d300", opacity=0.14, line_width=0, row=rc[0], col=rc[1], exclude_empty_subplots=False)
        for rc in ((2, 1), (2, 2)): fig_c.add_hrect(y0=r.strike - 2.5, y1=r.strike + 2.5, fillcolor="#f5d300", opacity=0.14, line_width=0, row=rc[0], col=rc[1], exclude_empty_subplots=False)
    names = list(board[0]["v"].keys()); sg = lambda x: {1: "+1", 0: "0", -1: "-1"}[x]
    fig_b = make_subplots(rows=1, cols=2, column_widths=[0.60, 0.40], specs=[[{"type": "table"}, {"type": "table"}]], horizontal_spacing=0.02,
        subplot_titles=("OPPORTUNITY BOARD: where metrics agree (untested votes)", "CONFLUENCE STRIKES (yellow bands)"))
    star = ["★ " if i == 0 else ("☆ " if i == 1 else "") for i in range(len(board))]
    fig_b.add_trace(go.Table(columnwidth=[2.2, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.9], header=dict(values=["Structure"] + [n.replace(" (assumed sign)", "") for n in names] + ["Net", "Belief gap"], fill_color="#16213a", font=dict(color="#ddd", size=10), align="left"),
        cells=dict(values=[[s_ + o["name"] for s_, o in zip(star, board)]] + [[sg(o["v"][n]) for o in board] for n in names] + [[f"{o['total']:+d}" for o in board],
                    [("-" if not np.isfinite(o["gap"]) else (f"{o['gap']:.0%} vol" if o["k"] != "dir" else f"{o['gap']:.0f} pts")) for o in board]],
                   fill_color=[["#1d2b1d" if i < 2 else "#0b0f1a" for i in range(len(board))]] * (len(names) + 3), font=dict(color="#ddd", size=11), align="left", height=24)), 1, 1)
    fig_b.add_trace(go.Table(header=dict(values=["Strike", "Call OI", "Put OI", "Net gamma $bn/1%", "Dens/pt", "Quote spread"], fill_color="#16213a", font=dict(color="#ddd", size=10), align="left"),
        cells=dict(values=[[f"{r.strike:.0f}" for _, r in top.iterrows()], [f"{r.c_oi:,.0f}" for _, r in top.iterrows()], [f"{r.p_oi:,.0f}" for _, r in top.iterrows()], [f"{r.gex:+.2f}" for _, r in top.iterrows()],
                           [f"{r.dens:.4f}" for _, r in top.iterrows()], [f"{(r.c_spread + r.p_spread) / 2:.2f}" for _, r in top.iterrows()]], fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left", height=24)), 1, 2)
    notes = (f"Reading: net = sum of 5 votes (+1 supports, -1 opposes). Trailing realised vol {hv:.1%} vs ATM implied {iv_atm:.1%} = {rv_ratio:.2f}x (window of the realised figure unknown). "
             f"Assumed-sign net gamma {g['total']:+.1f} $bn/1%. Belief gap = how far realised moves (or the close, for directional structures) must differ from the market to break even.")
    import textwrap; notes = "<br>".join(textwrap.wrap(notes, 170))
    fig_c.update_layout(height=1340, margin=dict(b=90))
    fig_b.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", height=520, width=1700, margin=dict(t=70, l=40, r=40, b=120),
                        title=dict(text=f"SPX 0DTE DESK | forward {F:.1f} | index {spot:.2f} | straddle {info['straddle']:.1f} | {label}", x=0.01, font=dict(size=15)),
                        annotations=list(fig_b.layout.annotations) + [dict(text=notes, x=0.0, y=-0.02, xref="paper", yref="paper", showarrow=False, xanchor="left", yanchor="top", font=dict(size=11, color="#aaa"))])
    hist = []
    for p in sorted(history):
        if os.path.samefile(p, csv): continue
        h, _, hsp, _ = cs.load(p, minutes); hist.append((h, hsp, _t_et(h)))
    try: fig_e = ev.engine_figure(engine_from_chain(df, spot, minutes, _t_et(df), hist), hv=hv, note=(label if hist else "Friday-close quotes shown at Monday's open"))
    except Exception as e: fig_e = go.Figure(); fig_e.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", height=200, width=1700, title=f"Engine panels unavailable: {e} (spx0dte_field.py must sit next to desk.py)")
    fig_l.update_layout(margin=dict(t=90)); build.extra = [fig_e]
    return fig_b, fig_c, fig_l, board, top, dict(F=F, spot=spot, iv_atm=iv_atm, rv_ratio=rv_ratio, g=g, straddle=info["straddle"])

def save(figs, out, png=True):
    import os; os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if png:
        from PIL import Image
        ims = [Image.open(io.BytesIO(f.to_image(format="png", width=1700, height=f.layout.height, scale=1))) for f in figs]
    for f in figs: f.update_layout(width=None, autosize=True)          # responsive in the browser
    parts = [f.to_html(full_html=False, include_plotlyjs=(i == 0), config={"responsive": True}) for i, f in enumerate(figs)]
    open(out + ".html", "w").write("<html><body style='background:#0b0f1a;margin:0'>" + "".join(parts) + "</body></html>")
    if png:
        H = sum(i.height for i in ims); canvas = Image.new("RGB", (1700, H), (11, 15, 26)); y = 0
        for i in ims: canvas.paste(i, (0, y)); y += i.height
        canvas.save(out + ".png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--minutes", type=float, default=2085.7); ap.add_argument("--hv", type=float, default=0.2394); ap.add_argument("--out", default="desk"); ap.add_argument("--session", default=None, help="intraday log: t, spot, atm_iv [, straddle]"); ap.add_argument("--close", default=None, help="session close as a timestamp in the same clock as the log, e.g. \"2026-12-21 21:00\" (default: 16:00 on the first day)")
    ap.add_argument("--logs", default="logs/*.csv"); ap.add_argument("--lab-dir", default="lab"); ap.add_argument("--journal", default="paper_trades.csv")
    ap.add_argument("--no-png", action="store_true", help="skip the PNG (no Chrome/kaleido needed)")
    ap.add_argument("--history", default=None, help="glob of earlier chain snapshots (same format, with a t column) fed to the engine before the main one"); ap.add_argument("--label", default="frozen Friday-close quotes, Monday expiry", help="short description of the data, shown in the board title")
    ap.add_argument("--scale", type=float, default=1.5, help="vertical size of each section relative to the original (1.0 = old compact layout)"); a = ap.parse_args()
    import glob; fb, fc, fl, board, top, meta = build(a.csv, a.minutes, a.hv, a.out, glob.glob(a.history) if a.history else (), a.label); figs = [fb] + build.extra + [fc, fl]
    figs.append(rt.render(rt.analyse(rt.load_session(a.session, close=a.close)), "SESSION: realised vs implied", False) if a.session else rt.render_pending(rt.calibration(days=60)))
    figs.append(lw.lab_figure(a.logs, a.lab_dir, a.journal))
    for f in figs[1:]: f.update_layout(height=int(f.layout.height * a.scale), font=dict(size=13))      # taller sections, bigger text; the command board (first figure) is left as is
    save(figs, a.out, png=not a.no_png)
