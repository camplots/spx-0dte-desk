# engine_view.py -- every panel of the live engine dashboard (field, ladder, density, hedge, flow, gauge, skew, components, realised vs implied, strike states),
# drawn from whatever the engine holds. With one snapshot the time-series panels show a single point and say what they are waiting for.
import numpy as np, plotly.graph_objects as go
from datetime import timedelta
from plotly.subplots import make_subplots

STATE = {"fresh": ("circle", "#ffd60a"), "tested": ("diamond", "#2e9be6"), "breached": ("x", "#ff3b30"), "decaying": ("triangle-down", "#aaaaaa")}

def engine_figure(eng, hv=None, note="", close_hhmm=(16, 0)):
    L = eng.last; K = L["K"]; S = L["S"]; times = list(eng.times); n = len(times); t0 = times[0]
    day0 = t0.replace(hour=9, minute=30, second=0, microsecond=0); close = t0.replace(hour=close_hhmm[0], minute=close_hhmm[1], second=0, microsecond=0)
    
    # Time axis. In session: a clock axis spanning only what was logged. Outside it (overnight snapshots): one evenly spaced column per snapshot.
    in_session = t0 >= day0 and times[-1] <= close
    if in_session:
        pad = max(timedelta(minutes=3), (times[-1] - t0) * 0.15)
        tx = times; wall_x = [t0 - pad / 4, times[-1] + pad]; magnet_x = times[-1] + pad * 0.35; glyph_x = times[-1] + pad * 0.7
    else:
        tx = [f"{t:%H:%M}" for t in times]
        if len(set(tx)) < n: tx = [f"{t:%H:%M:%S}" for t in times]
        wall_x = [tx[0], "levels"]; magnet_x = glyph_x = "levels"
    win = np.abs(K - S) <= 110; Kw = K[win]; st = L["straddle"]
    ylo, yhi = max(S - 110, Kw.min() - 5), min(S + 110, Kw.max() + 5)      # no empty band beyond the strikes we have
    fig = make_subplots(rows=4, cols=4, column_widths=[0.46, 0.18, 0.18, 0.18], row_heights=[0.40, 0.17, 0.17, 0.26], horizontal_spacing=0.03, vertical_spacing=0.075,
        specs=[[{}, {}, {}, {}], [{"secondary_y": True}, {"type": "indicator", "colspan": 3}, None, None], [{"secondary_y": True}, {"colspan": 3}, None, None], [{}, {"type": "table", "colspan": 3}, None, None]],
        subplot_titles=("FIELD: net dealer gamma by strike (red short, blue long)", "LADDER: calls left, puts right (OI)", "IMPLIED DENSITY", "HEDGE $ / 1% BY PRICE",
                        "AGGRESSOR FLOW: cumulative delta ($M) vs SPX", "", "SKEW: 25-delta risk reversal (orange, vol pts) vs straddle (grey)", "SIGNAL COMPONENTS (-1 down ... +1 up)",
                        "REALISED vs IMPLIED VOL: 5-min RV, 15-min RV, ATM IV", "STRIKE STATES (top 8 by peak gamma)"))
    # field
    Z = np.array(eng.terrain)[:, win].T; xs = list(tx)
    if n == 1 and in_session: Z = np.hstack([Z, Z]); xs = [times[0], times[0] + timedelta(minutes=2)]
    zm = max(np.percentile(np.abs(Z), 98), 1e-6)
    fig.add_trace(go.Heatmap(z=Z, x=xs, y=Kw, zmin=-zm, zmax=zm, colorscale=[[0, "#e8472b"], [0.5, "#0b0f1a"], [1, "#2e9be6"]], showscale=False, hovertemplate="%{y}<br>%{z:.3f} $bn/1%<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=tx, y=eng.spots, mode="lines+markers", line=dict(color="white", width=1.5), marker=dict(size=6, color="white"), showlegend=False), 1, 1)
    f_ = np.linspace(0, 1, 40); xc = [t0 + (close - t0) * float(a) for a in f_]; sd = st * 1.2533 * np.sqrt(f_)
    if in_session: fig.add_trace(go.Scatter(x=xc + xc[::-1], y=list(S + sd) + list((S - sd)[::-1]), fill="toself", fillcolor="rgba(200,200,200,0.12)", line=dict(color="#888", dash="dot", width=1), showlegend=False, hoverinfo="skip"), 1, 1)
    oc, op = L["oi_c"], L["oi_p"]; cw = K[K >= S][int(np.argmax(oc[K >= S]))]; pw = K[K <= S][int(np.argmax(op[K <= S]))]
    for y, txt, col in ((cw, "call wall", "#2e9be6"), (pw, "put wall", "#e8472b")): fig.add_trace(go.Scatter(x=wall_x, y=[y, y], mode="lines+text", line=dict(color=col, dash="dash", width=1), text=["", txt], textposition="top left", textfont=dict(color=col, size=10), showlegend=False), 1, 1)
    if np.isfinite(L["flip"]): fig.add_trace(go.Scatter(x=wall_x, y=[L["flip"]] * 2, mode="lines", line=dict(color="#f5d300", dash="dash", width=1), showlegend=False), 1, 1)
    if np.isfinite(L.get("magnet", np.nan)): fig.add_trace(go.Scatter(x=[magnet_x], y=[L["magnet"]], mode="markers+text", marker=dict(symbol="star", size=14, color="#ffd60a"), text=["magnet"], textposition="middle left", textfont=dict(color="#ffd60a", size=10), showlegend=False), 1, 1)
    for k_, lab in L["glyphs"]:
        if abs(k_ - S) <= 110: fig.add_trace(go.Scatter(x=[glyph_x], y=[k_], mode="markers", marker=dict(symbol=STATE[lab][0], size=9, color=STATE[lab][1]), showlegend=False, hovertemplate=f"{k_:.0f} {lab}<extra></extra>"), 1, 1)
    if in_session: fig.update_xaxes(range=wall_x, row=1, col=1)
    else: fig.update_xaxes(type="category", categoryorder="array", categoryarray=tx + ["levels"], title_text="snapshot time (ET)", row=1, col=1)
    fig.update_yaxes(range=[ylo, yhi], row=1, col=1)
    # ladder, density, hedge
    fig.add_trace(go.Bar(x=-oc[win], y=Kw, orientation="h", marker_color="#2e9be6", showlegend=False), 1, 2); fig.add_trace(go.Bar(x=op[win], y=Kw, orientation="h", marker_color="#e8472b", showlegend=False), 1, 2)
    fig.add_hline(y=S, line=dict(color="white", width=1), exclude_empty_subplots=False, row=1, col=2)
    q = L["dens"]; sdT = st / (0.7979 * S); lnq = np.exp(-0.5 * ((np.log(K / S) + 0.5 * sdT ** 2) / sdT) ** 2) / (K * sdT * np.sqrt(2 * np.pi)); lnq = lnq / np.trapezoid(lnq, K) * np.trapezoid(q, K)
    fig.add_trace(go.Scatter(x=q[win], y=Kw, fill="tozerox", line=dict(color="#9be7ff"), fillcolor="rgba(155,231,255,0.3)", showlegend=False), 1, 3); fig.add_trace(go.Scatter(x=lnq[win], y=Kw, line=dict(color="#aaa", dash="dot"), showlegend=False), 1, 3)
    fig.add_hline(y=S, line=dict(color="white", width=1), exclude_empty_subplots=False, row=1, col=3)
    g, pr = L["grid"], L["prof"]; fig.add_trace(go.Scatter(x=pr, y=g, fill="tozerox", line=dict(color="#2e9be6"), fillcolor="rgba(46,155,230,0.35)", showlegend=False), 1, 4); fig.add_hline(y=S, line=dict(color="white", width=1), exclude_empty_subplots=False, row=1, col=4)
    for c_ in (2, 3, 4): fig.update_yaxes(range=[ylo, yhi], showticklabels=False, row=1, col=c_)
    # flow
    flow_ok = n > 1 and np.any(np.abs(eng.flow_cum) > 0)
    if flow_ok:
        fig.add_trace(go.Scatter(x=tx, y=eng.flow_cum, mode="lines+markers", line=dict(color="#00e5ff"), showlegend=False), 2, 1, secondary_y=False); fig.add_trace(go.Scatter(x=tx, y=eng.spots, mode="lines+markers", line=dict(color="#888", width=1), showlegend=False), 2, 1, secondary_y=True)
    if not flow_ok: fig.add_annotation(text="no trade prints yet: needs live trades (delayed data cannot supply this)", xref="x domain", yref="y domain", x=0.5, y=0.5, showarrow=False, font=dict(color="#aaa", size=11), exclude_empty_subplots=False, row=2, col=1)
    # gauge
    bias, conf = L["bias"], L["conf"]; lab = "UP" if bias > 0.1 else ("DOWN" if bias < -0.1 else "NEUTRAL")
    fig.add_trace(go.Indicator(mode="gauge+number", value=bias, number=dict(valueformat="+.2f", font=dict(size=34)), title=dict(text=f"Bias: {lab}  |  confidence {conf:.0%}", font=dict(size=13)),
        gauge=dict(axis=dict(range=[-1, 1]), bar=dict(color="#ff4fd8"), steps=[dict(range=[-1, -0.1], color="#3a1530"), dict(range=[-0.1, 0.1], color="#1b2230"), dict(range=[0.1, 1], color="#12341b")])), 2, 2)
    # skew
    fig.add_trace(go.Scatter(x=tx, y=np.array(eng.rr_hist) * 100, mode="lines+markers", line=dict(color="#ffa726"), showlegend=False), 3, 1, secondary_y=False); fig.add_trace(go.Scatter(x=tx, y=eng.straddle_hist, mode="lines+markers", line=dict(color="#999", width=1), showlegend=False), 3, 1, secondary_y=True)
    # components
    names = list(L["comps"].keys()); vals = list(L["comps"].values())
    fig.add_trace(go.Bar(x=vals, y=names, orientation="h", marker_color=["#7CFC00" if v > 0 else "#ff4fd8" for v in vals], text=[f"{v:+.2f}" for v in vals], textposition="outside", showlegend=False), 3, 2)
    fig.update_xaxes(range=[-1.1, 1.1], row=3, col=2); fig.update_yaxes(autorange="reversed", row=3, col=2)
    if n <= 3: fig.add_annotation(text="density tilt, risk-reversal and flow are measured against the session's own history: 0 until >3 snapshots", xref="x domain", yref="y domain", x=0.5, y=-0.28, showarrow=False, font=dict(color="#aaa", size=10), exclude_empty_subplots=False, row=3, col=2)
    # realised vs implied
    iv = np.array(eng.iv_hist) * 100; fig.add_trace(go.Scatter(x=tx, y=iv, mode="lines+markers", line=dict(color="#9be7ff", width=2), name="ATM IV"), 4, 1)
    for hist, col, nm in ((eng.rv5_hist, "#ff9f1c", "RV 5m"), (eng.rv15_hist, "#c08457", "RV 15m")): fig.add_trace(go.Scatter(x=tx, y=np.array(hist, float) * 100, mode="lines", line=dict(color=col), name=nm), 4, 1)
    z = np.array(eng.z_hist, float); up = np.isfinite(z) & (z >= 2); fig.add_trace(go.Scatter(x=np.array(tx, dtype=object)[up], y=np.array(eng.rv5_hist, float)[up] * 100, mode="markers", marker=dict(color="#7CFC00", size=6), name="RV above IV (z>=2)"), 4, 1)
    hv_text = f"trailing realised {hv:.1%} (last 20 daily closes)" if hv else ""
    if hv and np.any(np.isfinite(np.array(eng.rv5_hist, float))): fig.add_hline(y=hv * 100, line=dict(color="#ff4fd8", dash="dot", width=1), annotation_text=hv_text, annotation_position="top left", exclude_empty_subplots=False, row=4, col=1)
    elif hv: fig.add_annotation(text=hv_text, xref="x domain", yref="y domain", x=0, y=1, showarrow=False, font=dict(color="#aaa", size=11), exclude_empty_subplots=False, row=4, col=1)      # no realised series yet: a far-off line would only squash the implied vol
    if not np.any(np.isfinite(np.array(eng.rv5_hist, float))): fig.add_annotation(text="no intraday returns yet: realised vol needs a live spot series", xref="x domain", yref="y domain", x=0.5, y=0.25, showarrow=False, font=dict(color="#aaa", size=11), exclude_empty_subplots=False, row=4, col=1)
    for r_ in (2, 3, 4):
        if in_session: fig.update_xaxes(range=[t0 - pad / 4, times[-1] + pad / 4], row=r_, col=1)
        else: fig.update_xaxes(type="category", categoryorder="array", categoryarray=tx, row=r_, col=1)
    # strike states
    rows = []
    for k_, lab_ in L["glyphs"]:
        i = int(np.argmin(np.abs(K - k_))); rows.append((f"{k_:.0f}", lab_, f"{L['net'][i]:+.3f}", f"{oc[i]:,.0f} / {op[i]:,.0f}"))
    fig.add_trace(go.Table(header=dict(values=["Strike", "State", "Net gamma $bn/1%", "Call / put OI"], fill_color="#16213a", font=dict(color="#ddd", size=10), align="left"),
        cells=dict(values=[[r[j] for r in rows] for j in range(4)], fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left")), 4, 2)
    # header
    dist = (S - L["flip"]) if np.isfinite(L["flip"]) else np.nan
    flip_txt = f"{abs(dist):.0f} pts {'above' if dist > 0 else 'below'} the gamma flip" if np.isfinite(dist) else "no gamma flip within +/-2%"
    strongest = max(L["comps"].items(), key=lambda kv: abs(kv[1])); mode = "convention (no trades to infer from)" if L["mode"] == "convention" else L["mode"]
    flip_s = f"{L['flip']:.0f}" if np.isfinite(L["flip"]) else "none"
    head = (f"SPX 0DTE {times[-1]:%H:%M} ET | spot {S:.1f} | gamma flip {flip_s} | straddle {st:.1f} | net dealer gamma {L['total']:+.2f} $bn per 1%"
            f"<br><sup>Read: {L['regime']} regime ({flip_txt}); bias {lab} ({bias:+.2f}, confidence {conf:.0%}); strongest input: {strongest[0]} ({strongest[1]:+.2f}); magnet {L.get('magnet', float('nan')):.0f}</sup>"
            f"<br><sup>dealer sign source: {mode} | snapshots in engine: {n}{' | ' + note if note else ''}</sup>")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", plot_bgcolor="#0b0f1a", height=1500, width=1700, barmode="overlay", margin=dict(t=120, l=60, r=30, b=50),
                      legend=dict(orientation="h", y=0.265, x=0.0), title=dict(text=head, x=0.01, xanchor="left", font=dict(size=14)))
    return fig
