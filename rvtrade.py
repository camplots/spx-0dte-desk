# rvtrade.py -- realised vs implied through the session: estimators, variance ledger, hedged-straddle P&L estimate, and the false-alarm calibration.
#   python rvtrade.py session.csv --out session        (columns: t, spot, atm_iv [, straddle]; atm_iv annualised on the calendar-minute basis)
#   python rvtrade.py --selftest                       (simulated calibration table)
import argparse, numpy as np, pandas as pd, plotly.graph_objects as go
from scipy.special import ndtr
from plotly.subplots import make_subplots
MPY = 525600.0
phi = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)
def bs_straddle(S, K, T, v):
    d1 = (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T)); d2 = d1 - v * np.sqrt(T); c = S * ndtr(d1) - K * ndtr(d2); return c + (c - S + K)
def bs_gamma(S, K, T, v): d1 = (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T)); return phi(d1) / (S * v * np.sqrt(T))

def rv_window(t, S, minutes, mpy=MPY):
    r = np.r_[0.0, np.diff(np.log(S))]; dt = np.r_[0.0, np.diff(t)]; C = np.cumsum(r * r); D = np.cumsum(dt)
    j = np.searchsorted(t, t - minutes, side="right"); i = np.arange(len(t)); n = i - j; ok = n >= 3
    rv = np.where(ok, np.sqrt((C - C[j]) / np.maximum((D - D[j]) / mpy, 1e-12)), np.nan); return rv, np.where(ok, n, 0)

def load_session(src, close_hhmm=(16, 0), close=None, expiry=None):
    df = pd.read_csv(src) if isinstance(src, str) else src.copy(); df["t"] = pd.to_datetime(df["t"]); t0 = df.t.iloc[0]
    close = pd.Timestamp(close) if close else t0.normalize() + pd.Timedelta(hours=close_hhmm[0], minutes=close_hhmm[1])      # close: full timestamp, for a session that starts the evening before
    df["tmin"] = (df.t - t0).dt.total_seconds() / 60; df["T_rem"] = ((close - df.t).dt.total_seconds() / 60).clip(lower=0.5) / MPY
    df.attrs["rv_mpy"] = MPY
    if expiry:                                           # desk logs (New York time): implied vol is quoted on trading time, so time left and realised vol must be too
        from desk import pricing_minutes
        utc = df.t.dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None)
        df["T_rem"] = [pricing_minutes(x, expiry) / MPY for x in utc]; df.attrs["rv_mpy"] = 252 * 390.0
    if "straddle" not in df: df["straddle"] = 0.7979 * df.spot * df.atm_iv * np.sqrt(df.T_rem)
    df.attrs["T_total"] = float(df.T_rem.iloc[0]) if expiry else (close - t0).total_seconds() / 60 / MPY; return df

def analyse(df, price_vol=None):
    t, S, iv = df.tmin.values, df.spot.values, df.atm_iv.values; iv0 = float(price_vol if price_vol else iv[0]); out = df.copy()
    for w in (5, 15, 30): out[f"rv{w}"], out[f"n{w}"] = rv_window(t, S, w, df.attrs["rv_mpy"]); out[f"z{w}"] = np.log(out[f"rv{w}"] / iv) * np.sqrt(2 * out[f"n{w}"])
    r = np.r_[0.0, np.diff(np.log(S))]; dt = np.r_[0.0, -np.diff(df.T_rem.values)]; Tt = df.attrs["T_total"]
    out["rvar_cum"] = np.cumsum(r * r); out["priced_frac"] = out.rvar_cum / (iv0 ** 2 * Tt); out["elapsed_frac"] = np.cumsum(dt) / Tt
    out["proj_ratio"] = (out.rvar_cum + iv ** 2 * df.T_rem) / (iv0 ** 2 * Tt)                       # projected day variance vs the variance priced at the start
    gam = 2 * bs_gamma(np.r_[S[0], S[:-1]], np.r_[S[0], S[:-1]], np.maximum(np.r_[df.T_rem.iloc[0], df.T_rem.values[:-1]], 1e-9), np.r_[iv[0], iv[:-1]])
    out["hedged_pnl"] = np.cumsum(0.5 * gam * np.r_[S[0], S[:-1]] ** 2 * (r * r - iv0 ** 2 * dt)) * 100          # delta-hedged long ATM straddle, gamma vs theta only (no vega, no costs)
    K0 = round(S[0] / 5) * 5; val = bs_straddle(S, K0, df.T_rem.values, iv); out["straddle_pnl"] = (val - val[0]) * 100          # fixed-strike ATM-at-start straddle, model-marked at the current ATM vol, mid, no costs
    out.attrs.update(iv0=iv0, K0=K0); return out

def simulate_session(seed=3, iv0=0.16, mult=None, n=389, S0=7300.0, lag_min=30.0):
    rng = np.random.default_rng(seed); t = np.arange(n + 1, dtype=float)
    if mult is None: mult = np.select([t < 90, t < 150, t < 260, t < 330], [0.7, 1.8, 1.0, 1.4], 0.9)
    sig = iv0 * mult; dtY = 1 / MPY; z = rng.normal(size=n + 1); z[0] = 0
    S = S0 * np.exp(np.cumsum(sig * np.sqrt(dtY) * z - 0.5 * sig ** 2 * dtY)); a = 1 - 0.5 ** (1 / lag_min); sm = np.empty(n + 1); sm[0] = 1.0
    for i in range(1, n + 1): sm[i] = sm[i - 1] + a * (mult[i] - sm[i - 1])
    iv = iv0 * (1 + 0.35 * (sm - 1)) * (1 + 0.01 * rng.normal(size=n + 1))
    return pd.DataFrame(dict(t=pd.Timestamp("2026-12-21 09:31") + pd.to_timedelta(t, unit="m"), spot=S, atm_iv=iv)), mult

def calibration(thresholds=(1.0, 1.5, 2.0, 2.5), windows=(5, 15, 30), days=300, seed=11):
    rng = np.random.default_rng(seed); null = {w: [] for w in windows}; det = {w: [] for w in windows}; dly = {w: [] for w in windows}
    for d in range(days):
        for tag, mult in (("null", np.ones(390)), ("burst", np.where((np.arange(390) >= 100) & (np.arange(390) < 160), 1.6, 1.0))):
            df, _ = simulate_session(int(rng.integers(1e9)), mult=mult, lag_min=1e6); df["atm_iv"] = 0.16                                   # IV held flat at the open level
            df = load_session(df); t, S = df.tmin.values, df.spot.values
            for w in windows:
                rv, n = rv_window(t, S, w); z = np.log(rv / 0.16) * np.sqrt(2 * n)
                if tag == "null": null[w].append(z)
                else: det[w].append(z[100:160]); dly[w].append(z)
    rows = []
    for w in windows:
        zn = np.concatenate(null[w]); zn = zn[np.isfinite(zn)]; zb = np.concatenate(det[w]); zb = zb[np.isfinite(zb)]
        for th in thresholds: rows.append(dict(window_min=w, z_threshold=th, false_alarm=float((zn >= th).mean()), flagged_in_burst=float((zb >= th).mean())))
    return pd.DataFrame(rows)

def render(res, title, simulated):
    t = res.t; fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.26, 0.27, 0.23, 0.24],
        subplot_titles=("SPX vs the move priced at the start (band = opening straddle)", "REALISED vs IMPLIED VOL (flags only where the 15-min test is significant, |z| >= 2)", "VARIANCE PACE: share of the day's priced variance already realised",
                        "HEDGED LONG-STRADDLE P&L ESTIMATE ($/lot, gamma minus theta) and straddle mark ($/lot)"))
    s0, st0 = res.spot.iloc[0], res.straddle.iloc[0]
    fig.add_trace(go.Scatter(x=t, y=res.spot, line=dict(color="white", width=1.3), name="SPX"), 1, 1)
    for sgn in (1, -1): fig.add_trace(go.Scatter(x=t, y=np.full(len(t), s0 + sgn * st0), line=dict(color="#f5d300", dash="dot", width=1), showlegend=False), 1, 1)
    for w, col in ((5, "#ff9f1c"), (15, "#c08457"), (30, "#a9a9a9")): fig.add_trace(go.Scatter(x=t, y=res[f"rv{w}"] * 100, line=dict(color=col, width=1.2), name=f"RV {w}m"), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=res.atm_iv * 100, line=dict(color="#9be7ff", width=2), name="ATM IV"), 2, 1)
    up = res.z15 >= 2; dn = res.z15 <= -2
    fig.add_trace(go.Scatter(x=t[up], y=res.rv15[up] * 100, mode="markers", marker=dict(color="#7CFC00", size=6), name="RV > IV (z>=2)"), 2, 1)
    fig.add_trace(go.Scatter(x=t[dn], y=res.rv15[dn] * 100, mode="markers", marker=dict(color="#ff4fd8", size=6), name="RV < IV (z<=-2)"), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=res.priced_frac * 100, line=dict(color="#7CFC00"), name="realised, % of priced"), 3, 1)
    fig.add_trace(go.Scatter(x=t, y=res.elapsed_frac * 100, line=dict(color="#aaa", dash="dot"), name="time elapsed, %"), 3, 1)
    fig.add_trace(go.Scatter(x=t, y=res.hedged_pnl, line=dict(color="#2e9be6"), name="hedged gamma-theta est"), 4, 1)
    fig.add_trace(go.Scatter(x=t, y=res.straddle_pnl, line=dict(color="#ffb347"), name="fixed-strike straddle mark (model)"), 4, 1)
    fig.add_hline(y=0, line=dict(color="#888", width=1), row=4, col=1); fig.update_yaxes(title_text="vol %", row=2, col=1); fig.update_yaxes(title_text="%", row=3, col=1)
    z15, rv15, iv = res.z15.iloc[-1], res.rv15.iloc[-1], res.atm_iv.iloc[-1]
    state = "no significant gap" if not np.isfinite(z15) or abs(z15) < 2 else ("realised ABOVE implied" if z15 > 0 else "realised BELOW implied")
    txt = f"{'SIMULATED DATA - ' if simulated else ''}now: 15m RV {rv15:.0%} vs IV {iv:.0%} (z {z15:+.1f}) -> {state}; {res.priced_frac.iloc[-1]:.0%} of priced variance used at {res.elapsed_frac.iloc[-1]:.0%} of the day; projected day variance {res.proj_ratio.iloc[-1]:.2f}x priced"
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", plot_bgcolor="#0b0f1a", height=1250, width=1700, margin=dict(t=110, l=60, r=20, b=40), legend=dict(orientation="h", y=1.06, x=0),
                      title=dict(text=f"{title}<br><sup>{txt}</sup>", x=0.01, font=dict(size=14)))
    return fig

def render_pending(cal, msg="Waiting for a live session: needs >= 2 snapshots of spot and ATM implied vol (delayed data cannot supply this)"):
    fig = make_subplots(rows=3, cols=2, row_heights=[0.34, 0.33, 0.33], vertical_spacing=0.12, horizontal_spacing=0.06, specs=[[{}, {}], [{}, {}], [{"colspan": 2, "type": "table"}, None]],
        subplot_titles=("SPX vs the move priced at the start", "REALISED vs IMPLIED VOL (flags only where the 15-min test is significant)", "VARIANCE PACE: share of the day's priced variance realised", "HEDGED LONG-STRADDLE P&L ESTIMATE ($/lot)",
                        "FALSE-ALARM CALIBRATION (simulated; implied held flat, 1.6x realised burst for 60 min): how much to trust a realised > implied flag"))
    for r_, c_ in ((1, 1), (1, 2), (2, 1), (2, 2)):
        fig.add_annotation(text=msg, xref="x domain", yref="y domain", x=0.5, y=0.5, showarrow=False, font=dict(color="#aaa", size=11), exclude_empty_subplots=False, row=r_, col=c_)
    fig.add_trace(go.Table(header=dict(values=["Window (min)", "z threshold", "False alarms (% of minutes)", "Burst minutes flagged"], fill_color="#16213a", font=dict(color="#ddd", size=10), align="left"),
        cells=dict(values=[[f"{int(x)}" for x in cal.window_min], [f"{x:.1f}" for x in cal.z_threshold], [f"{x:.1%}" for x in cal.false_alarm], [f"{x:.0%}" for x in cal.flagged_in_burst]], fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left")), 3, 1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", plot_bgcolor="#0b0f1a", height=1150, width=1700, margin=dict(t=100, l=60, r=20, b=40), title=dict(text="SESSION: realised vs implied, variance ledger, hedged straddle P&L", x=0.01, font=dict(size=14)))
    for r_, c_ in ((1, 1), (1, 2), (2, 1), (2, 2)): fig.update_xaxes(showticklabels=False, row=r_, col=c_); fig.update_yaxes(showticklabels=False, row=r_, col=c_)
    return fig

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv", nargs="?"); ap.add_argument("--out", default="session"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest: print(calibration().to_string(index=False))
    if a.csv:
        res = analyse(load_session(a.csv)); f = render(res, "SESSION: realised vs implied", False); f.write_html(a.out + ".html"); f.write_image(a.out + ".png", width=1700, height=1250)
