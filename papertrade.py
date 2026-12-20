# papertrade.py -- paper-trade the rule families live (or on replay) and journal every trade.
# Hook into spx0dte_field.py with two lines in __main__, right after `eng = Engine(...)`:
#     from papertrade import attach; trader = attach(eng, journal="paper_trades.csv")
# Summarise later:  python papertrade.py --summary paper_trades.csv
import argparse, csv, json, os
import numpy as np, pandas as pd
from spx0dte_field import minutes_to_close
from research import _legs, FEE

DEFAULT_RULES = [
    dict(name="vert", fam="vert", p=dict(b=0.3, c=0.3, w=20, tp=0.5, hold=45)),
    dict(name="gamma", fam="gamma", p=dict(z=2.0, trend=1, tp_pts=2.0, hold=30)),
    dict(name="fly", fam="fly", p=dict(g=0.6, w=25, tp=0.3, hold=30)),
]
COLS = ["session", "rule", "entry_time", "exit_time", "legs", "entry_cost_pts", "exit_value_pts", "pnl_usd", "reason", "hold_min",
        "bias", "conf", "g", "z_rv", "spot_in", "spot_out", "params"]

REQUIRED = {"vert": {"b", "c", "w", "tp", "hold"}, "gamma": {"z", "trend", "tp_pts", "hold"}, "fly": {"g", "w", "tp", "hold"}}

def validate_rules(rules):
    if not isinstance(rules, list) or not rules: raise ValueError("rules must be a non-empty list of {name, fam, p}")
    seen = set()
    for r in rules:
        for k in ("name", "fam", "p"):
            if k not in r: raise ValueError(f"rule {r!r} is missing '{k}'")
        if r["fam"] not in REQUIRED: raise ValueError(f"rule '{r['name']}': fam must be one of {sorted(REQUIRED)}, got '{r['fam']}'")
        miss = REQUIRED[r["fam"]] - set(r["p"])
        if miss: raise ValueError(f"rule '{r['name']}' ({r['fam']}) is missing parameters: {sorted(miss)}")
        if r["name"] in seen: raise ValueError(f"duplicate rule name '{r['name']}'")
        seen.add(r["name"])
        p = r["p"]
        if p["hold"] <= 0: raise ValueError(f"rule '{r['name']}': hold must be > 0 minutes")
        if r["fam"] in ("vert", "fly") and p["w"] <= 0: raise ValueError(f"rule '{r['name']}': width w must be > 0")
        if r["fam"] in ("vert", "fly") and p["tp"] <= 0: raise ValueError(f"rule '{r['name']}': tp must be > 0")
        if r["fam"] == "gamma" and p["tp_pts"] <= 0: raise ValueError(f"rule '{r['name']}': tp_pts must be > 0")
    return rules

def rules_from_walkforward(res, rep=None):
    out = []
    for fam, r in res.items():
        if not r["chosen"]: continue
        rule = dict(name=fam, fam=fam, p=r["chosen"][-1][1])
        if rep is not None:
            row = rep[rep.family == fam]
            if len(row): rule["meta"] = dict(oos_sessions=int(row.oos_sessions.iloc[0]), oos_trades=int(row.oos_trades.iloc[0]), excess_usd=round(float(row.excess_usd.iloc[0]), 1), p_holm=round(float(row.p_holm.iloc[0]), 3))
        out.append(rule)
    return out

def save_rules(rules, path): json.dump(rules, open(path, "w"), indent=1)

def load_rules(path):
    data = json.load(open(path))
    if isinstance(data, dict) and "rules" in data: data = data["rules"]
    if isinstance(data, dict): data = [dict(name=k, fam=k, p=v) for k, v in data.items()]       # {"vert": {...}} shorthand
    return validate_rules(data)

def export_rules(res, rep, path):
    rules = rules_from_walkforward(res, rep); save_rules(rules, path)
    for r in rules:
        m = r.get("meta", {})
        if m.get("oos_sessions", 0) < 10: flag = f"   <-- only {m.get('oos_sessions')} out-of-sample sessions: too few to judge"
        else: flag = "" if m.get("p_holm", 1) < 0.1 else "   <-- not significant after Holm correction; paper-trade only as a control"
        print(f"exported {r['name']}: {r['p']}  oos_trades={m.get('oos_trades')} excess=${m.get('excess_usd')} p_holm={m.get('p_holm')}{flag}")
    print("saved", path)

def add_args(ap):
    ap.add_argument("--paper", action="store_true", help="paper-trade the default rule set and journal trades")
    ap.add_argument("--rules", default=None, help="rules.json to paper-trade (implies --paper)")
    ap.add_argument("--journal", default="paper_trades.csv"); ap.add_argument("--paper-quiet", action="store_true")

def attach_from_args(eng, a):
    if not (a.paper or a.rules): return None
    try:
        rules = load_rules(a.rules) if a.rules else None
    except (OSError, ValueError, json.JSONDecodeError) as e:
        raise SystemExit(f"--rules {a.rules}: {e}")
    tr = attach(eng, rules, a.journal, verbose=not a.paper_quiet)
    print("paper trading", [f"{r['name']}({r['fam']})" for r in tr.rules], "->", a.journal)
    return tr

class PaperTrader:
    def __init__(self, rules=None, journal="paper_trades.csv", verbose=True):
        self.rules = rules or DEFAULT_RULES; self.journal = journal; self.verbose = verbose
        self.state = {r["name"]: dict(pos=None, cool=-1e9) for r in self.rules}; self.trades = []; self.t0 = None

    def _px(self, q, side, long_, entry):
        ask = q["ac"] if side == "C" else q["ap"]; bid = q["bc"] if side == "C" else q["bp"]
        return (ask if long_ else bid) if entry else (bid if long_ else ask)

    def step(self, eng):
        with eng.lock:
            if not eng.last: return
            L = dict(eng.last); t0 = eng.times[0]
        t = L["t"]; tm = (t - t0).total_seconds() / 60; mtc = minutes_to_close(t); q = L["quote"]; K = L["K"]; S = L["S"]
        bias, conf, g, z = L["bias"], L["conf"], L["g"], L["z_rv"]
        for r in self.rules:
            st = self.state[r["name"]]; fam, p = r["fam"], r["p"]
            if st["pos"] is not None:
                pos = st["pos"]; proceeds = 0.0; ok = True
                for side, idx, qty in pos["legs"]:
                    px = self._px(q, side, qty > 0, False)[idx]
                    if not np.isfinite(px): ok = False; break
                    proceeds += qty * px
                if not ok: continue
                pnl = proceeds - pos["cost"] - pos["fees"]
                held = tm - pos["tm"]
                reason = "tp" if pnl >= pos["tp"] else "sl" if pnl <= -pos["sl"] else ("time" if held >= p["hold"] else "close" if mtc <= 5 else None)
                if reason: self._close(r, st, L, t, tm, proceeds, pnl, reason, held)
                continue
            if tm < 10 or mtc < 45 or tm < st["cool"]: continue
            with np.errstate(invalid="ignore"):
                if fam == "vert": cond = abs(bias) >= p["b"] and conf >= p["c"]
                elif fam == "gamma": cond = np.isfinite(z) and z >= p["z"] and ((g < -0.25) if p["trend"] else True)
                else: cond = g >= p["g"]
            if not cond: continue
            legs = _legs(fam, p, np.sign(bias), dict(K=K, S=[S]), 0)
            if legs is None: continue
            cost = 0.0; ok = True
            for side, idx, qty in legs:
                px = self._px(q, side, qty > 0, True)[idx]
                if not np.isfinite(px) or px <= 0: ok = False; break
                cost += qty * px
            if not ok: continue
            fees = FEE * 2 * sum(abs(x) for _, _, x in legs)
            if fam == "vert":
                if cost < 0.2: continue
                tp, sl = p["tp"] * cost, 0.5 * cost
            elif fam == "gamma":
                if cost < 0.2: continue
                tp, sl = p["tp_pts"], 0.5 * cost
            else:
                if -cost < 0.3: continue
                tp, sl = p["tp"] * -cost, -cost
            st["pos"] = dict(legs=legs, cost=cost, fees=fees, tp=tp, sl=sl, tm=tm, t=t, S=S, f=(bias, conf, g, z), K=K)
            if self.verbose: print(f"[paper] {t:%H:%M:%S} OPEN  {r['name']:6s} {self._fmt(legs, K)} cost {cost:+.2f} pts")

    def _fmt(self, legs, K): return " ".join(f"{'+' if q > 0 else '-'}{abs(q)}{s}{K[i]:.0f}" for s, i, q in legs)

    def _close(self, r, st, L, t, tm, proceeds, pnl, reason, held):
        pos = st["pos"]; st["pos"] = None; st["cool"] = tm + 5
        row = dict(session=pos["t"].date().isoformat(), rule=r["name"], entry_time=pos["t"].isoformat(), exit_time=t.isoformat(), legs=self._fmt(pos["legs"], pos["K"]),
                   entry_cost_pts=round(pos["cost"], 3), exit_value_pts=round(proceeds, 3), pnl_usd=round(100 * pnl, 2), reason=reason, hold_min=round(held, 1),
                   bias=round(pos["f"][0], 3), conf=round(pos["f"][1], 3), g=round(pos["f"][2], 3), z_rv=round(pos["f"][3], 2) if np.isfinite(pos["f"][3]) else "",
                   spot_in=round(pos["S"], 2), spot_out=round(L["S"], 2), params=json.dumps(r["p"]))
        self.trades.append(row)
        if self.journal:
            new = not os.path.exists(self.journal)
            with open(self.journal, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS)
                if new: w.writeheader()
                w.writerow(row)
        if self.verbose: print(f"[paper] {t:%H:%M:%S} CLOSE {r['name']:6s} {reason:4s} pnl ${row['pnl_usd']:+.0f}")

def attach(engine, rules=None, journal="paper_trades.csv", verbose=True):
    tr = PaperTrader(rules, journal, verbose); orig = engine.update
    def upd(s): orig(s); tr.step(engine)
    engine.update = upd; engine.paper = tr; return tr

def summarize(path):
    df = pd.read_csv(path); rows = []
    for rule, g in df.groupby("rule"):
        pn = g["pnl_usd"].values; eq = np.cumsum(pn); dd = float((np.maximum.accumulate(eq) - eq).max())
        by = [x.values for _, x in g.groupby("session")["pnl_usd"]]
        from research import cluster_boot
        c = cluster_boot(by)
        rows.append(dict(rule=rule, trades=len(pn), sessions=g["session"].nunique(), mean_usd=round(pn.mean(), 1), ci_lo=round(c["lo"], 1), ci_hi=round(c["hi"], 1),
                         win_pct=round(100 * (pn > 0).mean(), 1), total_usd=round(pn.sum(), 0), max_drawdown_usd=round(dd, 0), tp=int((g.reason == "tp").sum()), sl=int((g.reason == "sl").sum())))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary"); a = ap.parse_args()
    if a.summary: print(summarize(a.summary).to_string(index=False))
