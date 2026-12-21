# lab_view.py -- desk section for the research loop: sessions logged vs target, rule status, paper-trade journal, equity curves, recent trades.
import glob, json, os
import numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots

def _tbl(header, cols, widths=None):
    return go.Table(columnwidth=widths, header=dict(values=header, fill_color="#16213a", font=dict(color="#ddd", size=10), align="left"),
                    cells=dict(values=cols, fill_color="#0b0f1a", font=dict(color="#ddd", size=11), align="left"))

def lab_figure(logs_glob="logs/*.csv", lab_dir="lab", journal="paper_trades.csv", target=22, simulated=False):
    n_logs = len(glob.glob(logs_glob)); rp = os.path.join(lab_dir, "lab_report.json"); ru = os.path.join(lab_dir, "rules.json")
    rep = json.load(open(rp)) if os.path.exists(rp) else None; rules = json.load(open(ru)) if os.path.exists(ru) else None
    jr = pd.read_csv(journal) if os.path.exists(journal) and os.path.getsize(journal) > 0 else None
    fig = make_subplots(rows=3, cols=2, row_heights=[0.27, 0.40, 0.33], vertical_spacing=0.09, horizontal_spacing=0.05,
        specs=[[{"type": "xy"}, {"type": "table"}], [{"type": "xy"}, {"type": "table"}], [{"colspan": 2, "type": "table"}, None]],
        subplot_titles=(f"SESSIONS LOGGED vs {target} NEEDED (12 to train, 10 out-of-sample)", "RULES (what the paper trader uses) AND WHETHER THEY HOLD UP",
                        "PAPER-TRADE EQUITY BY RULE ($ per 1-lot package, simulated fills)", "JOURNAL SUMMARY", "RECENT PAPER TRADES"))
    fig.add_trace(go.Bar(y=["sessions"], x=[min(n_logs, 12)], orientation="h", marker_color="#2e9be6", name="training", text=[f"{min(n_logs, 12)}"], textposition="inside"), 1, 1)
    fig.add_trace(go.Bar(y=["sessions"], x=[max(min(n_logs, target) - 12, 0)], orientation="h", marker_color="#7CFC00", name="out-of-sample", text=[f"{max(min(n_logs, target) - 12, 0)}"], textposition="inside"), 1, 1)
    fig.add_trace(go.Bar(y=["sessions"], x=[max(target - n_logs, 0)], orientation="h", marker_color="#2a3350", name="still needed", text=[f"{max(target - n_logs, 0)} to go"], textposition="inside"), 1, 1)
    fig.update_xaxes(range=[0, max(target, n_logs)], row=1, col=1); fig.update_yaxes(showticklabels=False, row=1, col=1)
    if rules:
        meta = lambda r, k: r.get("meta", {}).get(k, "-")
        fig.add_trace(_tbl(["Rule", "Parameters", "OOS sessions", "OOS trades", "Excess vs random $", "p (Holm)", "Status"],
            [[r["name"] for r in rules], [json.dumps(r["p"]) for r in rules], [str(meta(r, "oos_sessions")) for r in rules], [str(meta(r, "oos_trades")) for r in rules],
             [str(meta(r, "excess_usd")) for r in rules], [str(meta(r, "p_holm")) for r in rules], [r.get("status", "") for r in rules]], [0.7, 2.2, 0.8, 0.8, 1.0, 0.7, 2.6]), 1, 2)
    else:
        fig.add_trace(_tbl(["Rule", "Status"], [["vert", "gamma", "fly"], ["default control: no rules.json yet (run autolab.py once >12 sessions are logged)"] * 3]), 1, 2)
    if jr is not None and len(jr):
        for rule, g in jr.groupby("rule"): fig.add_trace(go.Scatter(y=np.cumsum(g.pnl_usd.values), mode="lines", name=rule), 2, 1)
        fig.add_hline(y=0, line=dict(color="#888", width=1), exclude_empty_subplots=False, row=2, col=1)
        from papertrade import summarize
        s = summarize(journal)
        fig.add_trace(_tbl(list(s.columns), [s[c].astype(str).tolist() for c in s.columns]), 2, 2)
        rc = jr.tail(12).iloc[::-1]
        fig.add_trace(_tbl(["Entry", "Rule", "Legs", "P&L $", "Exit reason", "Held (min)"], [rc.entry_time.str[:16].tolist(), rc.rule.tolist(), rc.legs.tolist(), rc.pnl_usd.round(0).astype(int).tolist(), rc.reason.tolist(), rc.hold_min.tolist()]), 3, 1)
    else:
        for r_, c_ in ((2, 1),): fig.add_annotation(text="no paper trades journalled yet: run live.py during a session (paper trading only, no orders)", xref="x domain", yref="y domain", x=0.5, y=0.5, showarrow=False, font=dict(color="#aaa", size=11), exclude_empty_subplots=False, row=2, col=1)
        fig.add_trace(_tbl(["Journal"], [["empty"]]), 2, 2); fig.add_trace(_tbl(["Entry", "Rule", "Legs", "P&L $", "Exit reason"], [[], [], [], [], []]), 3, 1)
    state = f"{n_logs} sessions logged" + (f", rules last updated {rep['updated']}" if rep else ", no research run yet")
    head = ("SIMULATED DATA - plumbing demo, not market evidence | " if simulated else "") + f"PAPER TRADING AND RULE RESEARCH | {state}"
    sub = "Rules are labelled validated only with >= 10 out-of-sample sessions and Holm-corrected p < 0.1; all fills are simulated at the bid/ask. No orders are ever sent."
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f1a", plot_bgcolor="#0b0f1a", height=1250, width=1700, barmode="stack", margin=dict(t=110, l=60, r=20, b=40),
                      legend=dict(orientation="h", y=1.04, x=0), title=dict(text=f"{head}<br><sup>{sub}</sup>", x=0.01, font=dict(size=14)))
    return fig
