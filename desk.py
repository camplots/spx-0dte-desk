# desk.py -- one page: command board (where the metrics agree), the chain dashboard with confluence strikes marked, and the trade lens.
#   python desk.py chain.csv --minutes 2085.7 --hv 0.2394 --out desk
# Votes are equal-weight and UNTESTED. They show how many simple metrics lean the same way, not statistical edge.
import argparse, io, numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
import chain_snapshot as cs, trade_lens as tl, rvtrade as rt, engine_view as ev, lab_view as lw, mobile as mb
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
        v["Trailing RV vs IV"] = 0 if (k == "dir" or not np.isfinite(rv_ratio) or 0.87 <= rv_ratio <= 1.15) else (1 if (k == "long") == (rv_ratio > 1) else -1)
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
    cur = [minutes]; sf.minutes_to_close = lambda tt: cur[0]; sf.RV_MIN_PER_YEAR = 252 * 390.0      # realised vol per trading minute, the same basis as the implied vol; each snapshot is priced over its own time to the close
    eng = sf.Engine(mode="convention")
    def snap(d, sp, tt, mm):
        cur[0] = mm
        k = d.strike.values.astype(float); nn = np.full(len(k), np.nan); z = np.zeros(len(k))
        c_ = dict(bid=d.c_bid.values, ask=d.c_ask.values, last=nn.copy(), vol=z.copy(), oi=d.c_oi.values, iv=d.c_iv_mid.values)
        p_ = dict(bid=d.p_bid.values, ask=d.p_ask.values, last=nn.copy(), vol=z.copy(), oi=d.p_oi.values, iv=d.p_iv_mid.values)
        eng.update(sf.Snapshot(tt or datetime(2026, 12, 21, 9, 31), float(sp), k, c_, p_, None))
    # the engine compares snapshots strike by strike, so every snapshot goes on the day's union strike grid (NaN where a snapshot has no quote, as ibkr_feed.py does)
    ks = sorted(set(df.strike).union(*(set(h[0].strike) for h in history)))
    cut = lambda d: d.set_index("strike").reindex(ks).rename_axis("strike").reset_index().fillna({"c_oi": 0, "p_oi": 0})
    for hd, hs, ht, *hm in history: snap(cut(hd), hs, ht, hm[0] if hm else minutes)
    snap(cut(df), spot, t, minutes); return eng

def _t_et(d):
    # quote time from the optional "t" column (UTC) as a naive New York time, which is what the engine panels expect
    return pd.Timestamp(d.t.iloc[0]).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None).to_pydatetime() if "t" in d.columns else None

DAY_MIN = 2085.7                                     # one trading day = 1/252 of a year, in calendar minutes (same convention as autofeed.py and the README)

def pricing_minutes(t_utc, expiry):
    # pricing horizon for a snapshot: a full day before the open on the expiry date, then the remaining share of the 390-minute session times a full day
    NY = "America/New_York"; t = pd.Timestamp(t_utc).tz_localize("UTC").tz_convert(NY); d = pd.Timestamp(expiry).tz_localize(NY)
    opening, close = d.replace(hour=9, minute=30), d.replace(hour=13 if expiry == "2026-12-24" else 16)
    if t < opening: return DAY_MIN
    return max((close - t).total_seconds() / 60.0 / 390.0 * DAY_MIN, 1.0)

def _mins(path, default, expiry):
    # horizon for the snapshot in this file, from its t column (UTC); without --expiry the fixed --minutes value is used
    if not expiry: return default
    return pricing_minutes(pd.read_csv(path, usecols=["t"]).t.iloc[0], expiry)

def build(csv, minutes, hv, out, history=(), expiry=None, label="snapshot from file"):
    import os
    minutes0 = minutes; minutes = _mins(csv, minutes0, expiry)
    df, F, spot, T = cs.load(csv, minutes); fig_c, info = cs.dashboard(df, F, spot, T, minutes); Kg, ivg, q, sp, xr = cs.smile_density(df, F, T)
    iv_atm = float(np.interp(F, df.strike, df.iv_mid.interpolate().bfill().ffill())); g = info["gex"]; rv_ratio = hv / iv_atm if hv else np.nan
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
    notes = (f"Reading: net = sum of 5 votes (+1 supports, -1 opposes). " + (f"Trailing realised vol {hv:.1%} (last 20 daily closes) vs ATM implied {iv_atm:.1%} = {rv_ratio:.2f}x. " if hv else f"Trailing realised vol: not available, so that vote is 0 for every structure. ATM implied {iv_atm:.1%}. ") +
             f"Assumed-sign net gamma {g['total']:+.1f} $bn/1%. Belief gap = how far realised moves (or the close, for directional structures) must differ from the market to break even.")
    import textwrap; notes = "<br>".join(textwrap.wrap(notes, 170))
    fig_c.update_layout(height=1340, margin=dict(b=90))
    fig_b.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", height=520, width=1700, margin=dict(t=70, l=40, r=40, b=120),
                        title=dict(text=f"SPX 0DTE DESK | forward {F:.1f} | {cs.level_name(df)} {spot:.2f} | straddle {info['straddle']:.1f} | {label}", x=0.01, font=dict(size=15)),
                        annotations=list(fig_b.layout.annotations) + [dict(text=notes, x=0.0, y=-0.02, xref="paper", yref="paper", showarrow=False, xanchor="left", yanchor="top", font=dict(size=11, color="#aaa"))])
    hist = []
    for p in sorted(history):
        if os.path.samefile(p, csv): continue
        mh = _mins(p, minutes0, expiry); h, _, hsp, _ = cs.load(p, mh); hist.append((h, hsp, _t_et(h), mh))
    try: fig_e = ev.engine_figure(engine_from_chain(df, spot, minutes, _t_et(df), hist), hv=hv, note=label)
    except Exception as e: fig_e = go.Figure(); fig_e.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", height=200, width=1700, title=f"Engine panels unavailable: {e} (spx0dte_field.py must sit next to desk.py)")
    fig_l.update_layout(margin=dict(t=90)); build.extra = [fig_e]
    return fig_b, fig_c, fig_l, board, top, dict(F=F, spot=spot, iv_atm=iv_atm, rv_ratio=rv_ratio, g=g, straddle=info["straddle"])

FONT = "Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

def notes_for(has_session):
    # plain-language reading guide for each section, in the order the figures are drawn
    return [
     ("Command board", "Which structures the simple signals agree on, and which strikes stand out.", [
       "Each row is a trade structure. Five checks vote +1 (supports it), 0 (neutral) or -1 (against): trailing realised vs implied vol, dealer gamma, skew, cost to cross the spread, and displayed size.",
       "Net is the sum of the five votes. The top two rows are starred. The votes have equal weight and are untested, so a high net means the checks agree with each other, not that the trade has an edge.",
       "Belief gap is how far realised moves (or, for directional trades, the close) have to differ from what the market prices for the trade to break even. Smaller is easier to believe.",
       "The second table lists the confluence strikes: where open interest, gamma, implied density and tight quotes all rank high. They are the yellow bands on the chain panels below."]),
     ("Live engine panels", "Dealer positioning and how it has changed across the snapshots taken.", [
       "Field: net dealer gamma by strike over time. Red is net short gamma, where dealer hedging tends to add to moves. Blue is net long, where it tends to damp them. Call wall, put wall and gamma flip are drawn as lines.",
       "Ladder: open interest by strike, calls to the left of zero and puts to the right. Implied density: where the options market says the index is likely to finish. Hedge $ / 1%: the dealer hedging dollars a 1% move would trigger at each price.",
       "Skew, signal components and realised vs implied vol are measured against the snapshots taken so far. Each needs more than three snapshots to show anything, and they get more reliable the more snapshots there are.",
       "Aggressor flow needs trade-by-trade prints. The chain snapshots don't include them, so that panel is not shown.",
       "Dealer gamma signs are an assumption (dealers long calls, short puts), not observed positioning."]),
     ("Chain dashboard", "What the option chain says about the rest of the session.", [
       "Implied vol smile: implied vol by strike. A steeper left side means downside protection costs more. The band is the bid/ask range.",
       "Implied density: the market's implied distribution for where the index finishes, against a lognormal curve at at-the-money vol. Fatter tails or a lean to one side show up as differences between the two.",
       "Data check: the forward implied by put-call parity at each strike. It should be flat. Jumps point to stale or wide quotes at those strikes.",
       "Open interest and dealer gamma by strike show where positioning is concentrated. Large bars near the forward matter most.",
       "Cost to cross: bid-ask spread in index points. The yellow line is 1.0 point, the cost of paying the spread.",
       "Probability ladder: the chance of finishing beyond each distance from the forward. Bars are the market's own numbers, dotted lines are lognormal. Key levels summarises forward, straddle, density width, walls and gamma flip. Yellow bands mark the confluence strikes."]),
     ("Trade lens", "What you would have to believe for each defined-risk structure to make money.", [
       "Payoff at the close: each structure's profit and loss at expiry for one lot, drawn over the market's implied density. Where the density is thick, the payoff matters most.",
       "Cost and belief table: what each structure costs at the bid/ask and what you have to believe for it to break even.",
       "Realised-move chart: expected dollars if the day moves k times what the market prices. At 1.0x, the result is the cost of crossing the spread. Moving right shows what a bigger or smaller move is worth.",
       "Shift chart: expected dollars if the whole distribution moves d points up or down. Where a line crosses zero is the break-even shift.",
       "All fills are assumed at the bid or ask and held to the close. Nothing here sends orders."]),
     ("Session: realised vs implied" if has_session else "Session: false-alarm calibration",
      "Whether the index is moving more or less than the options priced." if has_session else "No session log was supplied, so this section shows the simulated calibration only.", ([
       "SPX vs the opening move: the index path against the band set by the opening straddle. Leaving the band means the day is moving more than priced.",
       "Realised vs implied vol: 5-minute and 15-minute realised vol against at-the-money implied vol. Flags only appear where the 15-minute test is significant (|z| of 2 or more).",
       "Variance pace: the share of the day's priced variance already used up. Above the time elapsed means the day is running hot.",
       "Hedged straddle P&L: a rough estimate of gamma minus theta, with no vega and no costs.",
       "Caution: spot here is the index level implied by the option quotes, not the published index, so short-window realised vol includes some quote noise. Quotes are about 15 minutes delayed."] if has_session else [
       "False-alarm table: from simulated data, how often a realised-above-implied flag fires when nothing is wrong, by window and threshold.",
       "Use it to judge how much weight to give a flag. Flags at low thresholds on short windows are frequent and mean little.",
       "Provide a session log (--session) to fill the live panels."])),
     ("Research loop", "How much evidence has been logged, and whether any rule has held up.", [
       "Sessions logged: 12 sessions to train and 10 out-of-sample, 22 in total.",
       "Rules: the parameters the paper trader uses and whether they hold up. A rule only counts as validated with 10 or more out-of-sample sessions and a Holm-corrected p-value below 0.1. Everything else is a control.",
       "Equity, journal and recent trades are simulated fills at the bid/ask. No orders are ever sent.",
       "Until enough sessions are logged, the paper-trade panels stay empty."]),
     ("Results: how the board's picks did", "Every structure the opportunity board ranked, from the database: entered at the bid/ask when ranked, then marked on every later snapshot and settled at the closing index level.", [
       "Settled picks by type: short premium, long premium and directional structures, with the win rate and average P&L per one-lot after the close.",
       "Board rank 1-3 by day: whether the top of the board did better than the rest.",
       "Today's #1 picks: what each top pick would be worth if closed now at the bid/ask, and the best it has been.",
       "Settlement uses IB's official daily close for SPX when it is available, otherwise the last snapshot's forward."]),
    ]

CSS = """
:root{color-scheme:dark}
*{box-sizing:border-box}
html,body{margin:0;background:#05070d;color:#cfd6e6;font-family:%FONT%;-webkit-text-size-adjust:100%;touch-action:pan-x pan-y}
.js-plotly-plot .plotly .nsewdrag,.js-plotly-plot .plotly .drag{touch-action:pan-x pan-y !important}
header.top{padding:22px 16px 6px;max-width:1760px;margin:0 auto}
header.top h1{margin:0;font-size:26px;font-weight:650;letter-spacing:.2px;color:#fff}
header.top p{margin:6px 0 0;font-size:14px;color:#8d98b0;line-height:1.5}
nav{position:sticky;top:0;z-index:5;background:rgba(5,7,13,.92);backdrop-filter:blur(6px);border-bottom:1px solid #1a2236;margin-top:12px}
nav div{display:flex;gap:6px;overflow-x:auto;max-width:1760px;margin:0 auto;padding:8px 16px;-webkit-overflow-scrolling:touch}
nav a{flex:0 0 auto;color:#aeb8cf;text-decoration:none;font-size:13px;padding:6px 12px;border:1px solid #1f2a42;border-radius:999px}
nav a:active,nav a:hover{background:#12192b;color:#fff}
main{max-width:1760px;margin:0 auto;padding:16px}
.card{scroll-margin-top:64px;background:#0b0f1a;border:1px solid #1a2236;border-radius:14px;margin:0 0 26px;overflow:hidden}
.card>.head{padding:18px 20px 4px}
.card .head .row{display:flex;align-items:center;gap:12px}
.num{flex:0 0 auto;width:28px;height:28px;border-radius:50%;background:#16213a;color:#9ec1ff;font-size:14px;font-weight:600;display:flex;align-items:center;justify-content:center}
.card h2{margin:0;font-size:20px;font-weight:650;color:#fff}
.lead{margin:8px 0 0 40px;font-size:14.5px;color:#9aa6bf;line-height:1.5}
.plot{overflow-x:auto;overflow-y:hidden;-webkit-overflow-scrolling:touch;padding:6px 0 0}
.plotin{min-width:880px}
details{border-top:1px solid #1a2236;margin-top:6px}
summary{cursor:pointer;padding:14px 20px;font-size:14px;font-weight:600;color:#9ec1ff;list-style:none}
summary::-webkit-details-marker{display:none}
summary::before{content:"+";display:inline-block;width:18px;color:#6f86b6}
details[open] summary::before{content:"\\2212"}
details ul{margin:0;padding:0 22px 18px 42px}
details li{margin:0 0 9px;font-size:14.5px;line-height:1.6;color:#c3cbdd}
.hint{display:none;margin:0 20px 8px;font-size:12px;color:#6f7b95}
footer{max-width:1760px;margin:0 auto;padding:4px 16px 36px;font-size:12.5px;color:#6f7b95;line-height:1.6}
@media (max-width:900px){.hint{display:block}header.top h1{font-size:22px}.card>.head{padding:16px 16px 2px}.lead{margin-left:0}.card h2{font-size:18px}details ul{padding-left:36px}}
""".replace("%FONT%", FONT)

SCRIPT = """
document.addEventListener('gesturestart',function(e){e.preventDefault()},{passive:false});
document.addEventListener('gesturechange',function(e){e.preventDefault()},{passive:false});
document.addEventListener('touchmove',function(e){if(e.touches&&e.touches.length>1)e.preventDefault()},{passive:false});
"""

def save(figs, out, png=True, notes=None, subtitle=""):
    import os, html as H; from plotly.offline import get_plotlyjs; os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if png:
        from PIL import Image
        ims = [Image.open(io.BytesIO(f.to_image(format="png", width=1700, height=f.layout.height, scale=1))) for f in figs]
    import json
    notes = notes or [(f"Section {i + 1}", "", []) for i in range(len(figs))]
    cards, links, charts, template = [], [], [], {}
    for i, (f, (title, lead, bullets)) in enumerate(zip(figs, notes)):
        fj = json.loads(f.to_json()); template = fj["layout"].pop("template", template)
        body, drawn = mb.section(fj, i); charts += drawn
        lis = "".join(f"<li>{H.escape(b)}</li>" for b in bullets)
        links.append(f'<a href="#s{i}">{H.escape(title.split(":")[0])}</a>')
        cards.append(f'<section class="card" id="s{i}"><div class="head"><div class="row"><span class="num">{i + 1}</span><h2>{H.escape(title)}</h2></div>'
                     f'<p class="lead">{H.escape(lead)}</p></div><div class="body">{body}</div>'
                     + (f'<details><summary>How to read this</summary><ul>{lis}</ul></details>' if lis else "") + "</section>")
    payload = json.dumps(dict(template=template, charts=charts)).replace("</", "<\\/")
    draw = ("const P=" + payload + ";const CFG={responsive:true,scrollZoom:false,doubleClick:false,displaylogo:false,"
            "modeBarButtons:[['zoomIn2d','zoomOut2d','autoScale2d']]};"
            "for(const [id,data,layout] of P.charts){const l=Object.assign({template:P.template},layout);"
            "const c=data.some(t=>t.type==='indicator')?Object.assign({},CFG,{displayModeBar:false}):CFG;Plotly.newPlot(id,data,l,c);}")
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>SPX 0DTE desk</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, minimum-scale=1, user-scalable=no">'
            f'<style>{CSS}{mb.CSS}</style></head><body><header class="top"><h1>SPX 0DTE desk</h1><p>{H.escape(subtitle)}</p></header>'
            f'<nav><div>{"".join(links)}</div></nav><main>{"".join(cards)}</main>'
            '<footer>Research and visualisation only. No orders are placed. Paper trades are simulated at the bid and ask. Votes and signals are untested and show agreement between simple measures, not edge.</footer>'
            f'<script>{get_plotlyjs()}</script><script>{draw}</script><script>{SCRIPT}</script></body></html>')
    open(out + ".html", "w", encoding="utf-8").write(page)
    if png:
        H_ = sum(i.height for i in ims); canvas = Image.new("RGB", (1700, H_), (11, 15, 26)); y = 0
        for i in ims: canvas.paste(i, (0, y)); y += i.height
        canvas.save(out + ".png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--minutes", type=float, default=2085.7); ap.add_argument("--hv", type=float, default=None, help="measured trailing realised vol, annualised; left out = shown as not available"); ap.add_argument("--out", default="desk"); ap.add_argument("--session", default=None, help="intraday log: t, spot, atm_iv [, straddle]"); ap.add_argument("--close", default=None, help="session close as a timestamp in the same clock as the log, e.g. \"2026-12-21 21:00\" (default: 16:00 on the first day)")
    ap.add_argument("--logs", default="logs/*.csv"); ap.add_argument("--lab-dir", default="lab"); ap.add_argument("--journal", default="paper_trades.csv")
    ap.add_argument("--no-png", action="store_true", help="skip the PNG (no Chrome/kaleido needed)"); ap.add_argument("--expiry", default=None, help="YYYY-MM-DD: price each snapshot over its own share of the trading day left before the close on this date (needs a t column); overrides --minutes")
    ap.add_argument("--history", default=None, help="glob of earlier chain snapshots (same format, with a t column) fed to the engine before the main one"); ap.add_argument("--label", default="snapshot from file", help="short description of the data, shown in the board title")
    ap.add_argument("--scale", type=float, default=1.5, help="vertical size of each section relative to the original (1.0 = old compact layout)"); a = ap.parse_args()
    import glob; fb, fc, fl, board, top, meta = build(a.csv, a.minutes, a.hv, a.out, glob.glob(a.history) if a.history else (), a.expiry, a.label); figs = [fb] + build.extra + [fc, fl]
    keep = [0, 1, 2, 3]                                             # only sections with real data are drawn: no simulated calibration, no empty research loop
    if a.session: figs.append(rt.render(rt.analyse(rt.load_session(a.session, close=a.close, expiry=a.expiry)), "SESSION: realised vs implied", False)); keep.append(4)
    if glob.glob(a.logs): figs.append(lw.lab_figure(a.logs, a.lab_dir, a.journal)); keep.append(5)
    import os, store
    if os.getenv("DESK_DB") and store.has_results(): figs.append(store.results_figure()); keep.append(6)
    for f in figs[1:]: f.update_layout(height=int(f.layout.height * a.scale), font=dict(size=13))      # taller sections, bigger text; the command board (first figure) is left as is
    for f in figs: f.update_layout(dragmode=False, font=dict(family=FONT), modebar=dict(bgcolor="rgba(0,0,0,0)", color="#9aa4b8", activecolor="#ffffff"))      # no drag or pinch zoom inside the charts
    save(figs, a.out, png=not a.no_png, notes=[notes_for(True)[i] for i in keep], subtitle=a.label)
