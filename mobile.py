# mobile.py -- turns each multi-panel Plotly figure into separate, phone-friendly blocks:
# an HTML heading per panel, charts that fit the screen width, and real HTML tables (stacked rows on narrow screens).
import base64, copy, html, json, re
import numpy as np

def _values(v):
    if isinstance(v, dict) and "bdata" in v:          # plotly's compact array encoding
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"]).tolist()
    return list(v) if isinstance(v, (list, tuple)) else [v]

def _grid(v):                                         # 2-D arrays keep their shape
    if isinstance(v, dict) and "bdata" in v:
        a = np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"])
        return a.reshape([int(n) for n in str(v["shape"]).split(",")]).tolist()
    return [_values(row) for row in v]

def _text(s):
    return re.sub(r"<[^>]+>", " ", re.sub(r"<br\s*/?>", " ", str(s if s is not None else ""))).strip()

def _axis(ref):                                       # "x2" -> "xaxis2"
    return ref[0] + "axis" + ref[1:]

def table_html(t):
    heads = [_text(h) for h in _values(t.get("header", {}).get("values", []))]
    cols = [_values(c) for c in _values(t.get("cells", {}).get("values", []))]
    n = max((len(c) for c in cols), default=0)
    if not n: return '<p class="note">Nothing to show yet.</p>'
    fill = t.get("cells", {}).get("fill", {}).get("color")
    marked = [isinstance(fill, list) and bool(fill) and isinstance(fill[0], list) and i < len(fill[0]) and fill[0][i] == "#1d2b1d" for i in range(n)]
    rows = []
    for i in range(n):
        tds = "".join(f'<td data-label="{html.escape(heads[j] if j < len(heads) else "")}">{html.escape(_text(c[i] if i < len(c) else ""))}</td>' for j, c in enumerate(cols))
        rows.append(f'<tr{" class=mark" if marked[i] else ""}>{tds}</tr>')
    kind = "wide" if len(heads) > 3 else "narrow"
    return f'<table class="{kind}"><thead><tr>{"".join(f"<th>{html.escape(h)}</th>" for h in heads)}</tr></thead><tbody>{"".join(rows)}</tbody></table>'

def panels(fig):
    # fig: the figure as plain JSON -> (section caption, [panel, ...]) in reading order
    layout, data = fig.get("layout", {}), fig.get("data", [])
    notes_ = [a for a in layout.get("annotations", [])]
    cells = {}                                        # y-axis ref -> panel
    for name, ax in layout.items():
        m = re.fullmatch(r"yaxis(\d*)", name)
        if not m or ax.get("overlaying"): continue
        yref = "y" + m.group(1); xref = ax.get("anchor", "x" + m.group(1))
        xdom = layout.get(_axis(xref), {}).get("domain", [0, 1]); ydom = ax.get("domain", [0, 1])
        cells[yref] = dict(kind="chart", x=xref, y=yref, xdom=xdom, ydom=ydom, title="", traces=[], notes=[])
    others = []
    for t in data:
        if t.get("type") in ("table", "indicator"):
            d = t.get("domain", {})
            others.append(dict(kind=t["type"], x=None, y=None, xdom=d.get("x", [0, 1]), ydom=d.get("y", [0, 1]), title="", traces=[t], notes=[]))
            continue
        yref = t.get("yaxis", "y")
        yref = layout.get(_axis(yref), {}).get("overlaying") or yref
        if yref not in cells: cells[yref] = dict(kind="chart", x=t.get("xaxis", "x"), y=yref, xdom=[0, 1], ydom=[0, 1], title="", traces=[], notes=[])
        cells[yref]["traces"].append(t)
    # table and indicator slots have no axes, so every axis pair is a real chart slot
    items = list(cells.values()) + others
    used = set()
    for p in items:                                   # match subplot titles (paper annotations above each slot)
        cx = sum(p["xdom"]) / 2
        for i, a in enumerate(notes_):
            if i not in used and a.get("xref") == "paper" and a.get("yref") == "paper" and abs(a.get("x", -9) - cx) < 0.02 and abs(a.get("y", -9) - p["ydom"][1]) < 0.02:
                p["title"] = _text(a.get("text")); used.add(i); break
    caption = []
    for i, a in enumerate(notes_):                    # messages inside a panel move under its heading; footnotes go to the section caption
        if i in used: continue
        xr = str(a.get("xref", ""))
        if xr.endswith(" domain"):
            for p in items:
                if p["x"] == xr.split()[0] and str(a.get("yref", "")).split()[0] == p["y"]:
                    p["notes"].append(_text(a.get("text"))); used.add(i); break
        elif xr == "paper": caption.append(_text(a.get("text"))); used.add(i)
    for p in items:
        if p["kind"] == "indicator" and not p["title"]: p["title"] = _text(p["traces"][0].get("title", {}).get("text"))
    items = [p for p in items if p["traces"] or p["notes"] or p["title"]]
    items = [p for p in items if not any("no trade prints yet" in n for n in p["notes"])]      # a panel that only says it has no data is left out
    items.sort(key=lambda p: (-round(p["ydom"][1], 2), p["xdom"][0]))
    for p in items:
        if p["kind"] == "chart": p["spec"] = _chart(p, layout, [a for i, a in enumerate(notes_) if i not in used])
    title = _text(layout.get("title", {}).get("text"))
    return " ".join(([title] if title else []) + caption), items

def _chart(p, layout, inline):
    x, y = p["x"], p["y"]
    extra = [n for n, a in layout.items() if re.fullmatch(r"yaxis\d*", n) and a.get("overlaying") == y]
    names = {y: "y", **{"y" + n[5:]: "y2" for n in extra}}
    def clean(name):
        a = copy.deepcopy(layout.get(name, {}))
        for k in ("domain", "anchor", "matches", "scaleanchor", "overlaying", "position", "showticklabels"): a.pop(k, None)
        a["automargin"] = True
        return a
    out = {"xaxis": clean(_axis(x)), "yaxis": clean(_axis(y))}
    if extra: out["yaxis2"] = {**clean(extra[0]), "overlaying": "y", "side": "right", "showgrid": False,
                               "showticklabels": layout[extra[0]].get("showticklabels", True)}
    traces = []
    for t in p["traces"]:
        t = copy.deepcopy(t); t["xaxis"] = "x"; t["yaxis"] = names.get(t.get("yaxis", "y"), "y"); t.pop("colorbar", None)
        traces.append(t)
    def mine(obj):                                    # shapes and labels that belong to this slot, re-pointed at x/y
        xr, yr = str(obj.get("xref", "")), str(obj.get("yref", ""))
        if xr.split(" ")[0] != x or names.get(yr.split(" ")[0]) is None: return None
        o = copy.deepcopy(obj); o["xref"] = "x" + xr[len(x):]; o["yref"] = names[yr.split(" ")[0]] + yr[len(yr.split(" ")[0]):]
        return o
    out["shapes"] = [o for o in (mine(s) for s in layout.get("shapes", [])) if o]
    out["annotations"] = [o for o in (mine(a) for a in inline) if o]
    for k in ("barmode", "paper_bgcolor", "plot_bgcolor"):
        if k in layout: out[k] = layout[k]
    named = sum(bool(t.get("name")) and t.get("showlegend", True) for t in traces)
    legend = layout.get("showlegend", True) and named > 1
    if any(t.get("name") == "call spread" for t in traces):          # side by side: overlaid bars hid the calls behind the puts
        out["barmode"] = "group"; legend = True
    out.update(showlegend=bool(legend), legend=dict(orientation="h", x=0, y=-0.22, font=dict(size=11)), margin=dict(l=44, r=12, t=36, b=40), font=dict(size=11), dragmode=False)     # t: keep the zoom buttons off the data
    height = 346
    flat = [t for t in traces if t.get("type") == "bar" and t.get("orientation") == "h"]
    cats = {str(v) for t in flat for v in _values(t.get("y", []))}
    if len(cats) > 20: height = 480                                   # one readable bar per strike
    if len(cats) == 1: height = 170
    if legend: height += 22 * named                                   # the legend wraps below; give it its own room
    for t in traces:
        if t.get("type") != "heatmap": continue
        if "text" not in t: height = 446; continue
        # A labelled grid (structures x scenarios): turn it on its side so every cell is wide enough to read on a phone.
        rows, cols = _values(t["y"]), _values(t["x"])
        t["z"] = [list(c) for c in zip(*_grid(t["z"]))]; t["text"] = [list(c) for c in zip(*_grid(t["text"]))]
        t["x"], t["y"] = rows, cols; t["textfont"] = dict(size=10); t["hovertemplate"] = "%{x}<br>%{y}<br>%{z:+.0f} $<extra></extra>"
        out["xaxis"] = dict(tickangle=-60, automargin=True); out["yaxis"] = dict(autorange="reversed", automargin=True)
        height = 24 * len(cols) + 190
    return dict(data=traces, layout=out, height=height)

def section(fig_json, index):
    # -> (html for one card body, list of [element id, data, layout] charts to draw)
    caption, items = panels(fig_json)
    parts, charts = [], []
    if caption: parts.append(f'<p class="caption">{html.escape(caption)}</p>')
    for j, p in enumerate(items):
        parts.append('<div class="panel">' + (f'<h3>{html.escape(p["title"])}</h3>' if p["title"] else ""))
        parts += [f'<p class="note">{html.escape(n)}</p>' for n in p["notes"]]
        if p["kind"] == "table": parts.append(table_html(p["traces"][0]))
        elif p["kind"] == "indicator":
            t = copy.deepcopy(p["traces"][0]); t["domain"] = {"x": [0, 1], "y": [0, 1]}; t.pop("title", None)
            lay = {k: fig_json["layout"][k] for k in ("paper_bgcolor",) if k in fig_json["layout"]}; lay.update(margin=dict(l=30, r=30, t=20, b=10))
            charts.append([f"c{index}_{j}", [t], lay, 220]); parts.append(f'<div id="c{index}_{j}" style="height:220px"></div>')
        elif p["traces"]:
            s = p["spec"]; charts.append([f"c{index}_{j}", s["data"], s["layout"], s["height"]]); parts.append(f'<div id="c{index}_{j}" style="height:{s["height"]}px"></div>')
        parts.append("</div>")
    return "".join(parts), charts

CSS = """
main{max-width:1100px}
.caption{margin:6px 0 4px;font-size:13px;line-height:1.55;color:#8d98b0}
.body{padding:4px 14px 8px}
.panel{margin:14px 0 0;padding:14px 0 0;border-top:1px solid #1a2236;min-width:0}
.panel h3{margin:0 0 10px;font-size:15px;line-height:1.4;font-weight:650;color:#e8edf8}
.note{margin:0 0 10px;font-size:13px;line-height:1.5;color:#8d98b0}
table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.4}
th{background:#16213a;color:#dbe3f5;text-align:left;font-weight:600;padding:8px}
td{padding:8px;border-bottom:1px solid #1a2236;vertical-align:top;overflow-wrap:anywhere}
tr.mark td{background:#1d2b1d}
@media (max-width:700px){
main{padding:10px 8px}
.body{padding:2px 10px 8px}
table.wide thead{display:none}
table.wide,table.wide tbody,table.wide tr,table.wide td{display:block;width:100%}
table.wide tr{margin:0 0 10px;border:1px solid #1f2a42;border-radius:10px;overflow:hidden}
table.wide td{display:flex;justify-content:space-between;gap:14px;padding:6px 10px;text-align:right}
table.wide td::before{content:attr(data-label);flex:0 0 44%;text-align:left;color:#8d98b0}
table.wide td:first-child{display:block;text-align:left;font-weight:650;color:#fff;background:#111a2e}
table.wide td:first-child::before{content:none}
table.wide tr.mark td:first-child{background:#1d2b1d}
}
"""
