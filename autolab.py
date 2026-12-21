# autolab.py -- the research loop: logged sessions -> walk-forward rule search -> rules.json + lab_report.json (resumable, cached).
#   python autolab.py --logs "logs/*.csv" --out lab            # writes lab/rules.json, lab/lab_report.json, lab/lab_history.jsonl
# Rules are only labelled "validated" when there are >= 10 out-of-sample sessions AND the Holm-corrected p < 0.1 AND the excess over random entry is positive.
# Everything else is paper-traded as a "control" so you can still collect a journal, but the desk shows it is not validated.
import argparse, glob, json, os, pickle, time
import numpy as np, pandas as pd
from research import replay_csv, record_session, build_cache, walk_forward, report, MIN_OOS_SESSIONS
from papertrade import rules_from_walkforward, save_rules, DEFAULT_RULES

TARGET_SESSIONS = 22          # 12 to train + 10 out-of-sample (the minimum the significance test accepts)
MIN_TRAIN = 12

def _load_pkl(path, default):
    try: return pickle.load(open(path, "rb"))
    except Exception: return default

def status_of(row):
    if row["oos_sessions"] < MIN_OOS_SESSIONS: return f"too few sessions ({int(row['oos_sessions'])} of {MIN_OOS_SESSIONS} out-of-sample)"
    if row["p_holm"] < 0.1 and row["excess_usd"] > 0: return "validated (still simulated fills)"
    return "control: not significant after Holm correction"

def run(logs_glob, out_dir="lab", budget_s=None, verbose=True):
    t0 = time.time(); over = lambda: budget_s is not None and time.time() - t0 > budget_s
    os.makedirs(out_dir, exist_ok=True); cdir = os.path.join(out_dir, ".cache"); os.makedirs(cdir, exist_ok=True)
    paths = sorted(glob.glob(logs_glob)); n = len(paths)
    if n == 0: return dict(status="no_logs", n=0)
    recs = []
    for p in paths:                                                              # stage 1: per-session records (cached per file)
        key = os.path.join(cdir, os.path.basename(p) + f".{int(os.path.getmtime(p))}.rec.pkl"); rec = _load_pkl(key, None)
        if rec is None:
            if over(): return dict(status="incomplete", stage="records", n=n)
            rec = record_session(replay_csv(p)); pickle.dump(rec, open(key, "wb"))
        recs.append(rec)
    names = [os.path.basename(p) for p in paths]
    saved = _load_pkl(os.path.join(cdir, "trades.pkl"), dict(names=[], cache={}))         # stage 2: simulated trades per (family, config, session)
    keep = len(saved["names"]) if saved["names"] == names[:len(saved["names"])] else 0
    cache = {k: v for k, v in saved["cache"].items() if k[2] < keep}
    done = build_cache(recs, cache, budget_s=(max(budget_s - (time.time() - t0), 1) if budget_s else 1e9))
    pickle.dump(dict(names=names, cache=cache), open(os.path.join(cdir, "trades.pkl"), "wb"))
    if not done: return dict(status="incomplete", stage="trade_cache", n=n)
    now = time.strftime("%Y-%m-%d %H:%M:%S"); out = dict(updated=now, n_sessions=n, target=TARGET_SESSIONS, sessions=names)
    if n > MIN_TRAIN:                                                            # stage 3: walk-forward
        res = walk_forward(recs, cache, min_train=MIN_TRAIN); rep = report(res); rules = rules_from_walkforward(res, rep)
        for r in rules:
            row = rep[rep.family == r["name"]].iloc[0]; r["status"] = status_of(row)
        out["report"] = json.loads(rep.to_json(orient="records")); out["chosen"] = {f: [dict(at_session=int(b), params=p, train_mean=float(m), train_trades=int(nt)) for b, p, m, nt in r["chosen"]] for f, r in res.items()}
    else:
        rules = [dict(r, status=f"default control: only {n} sessions logged, need > {MIN_TRAIN} to optimise") for r in DEFAULT_RULES]; out["report"] = []; out["chosen"] = {}
    save_rules(rules, os.path.join(out_dir, "rules.json")); out["rules"] = rules
    json.dump(out, open(os.path.join(out_dir, "lab_report.json"), "w"), indent=1, default=str)
    with open(os.path.join(out_dir, "lab_history.jsonl"), "a") as f: f.write(json.dumps(dict(updated=now, n_sessions=n, rules=[dict(name=r["name"], p=r["p"], status=r["status"]) for r in rules])) + "\n")
    if verbose:
        for r in rules: print(f"{r['name']:6s} {r['p']}  -> {r['status']}")
    return dict(status="done", n=n, rules=rules)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--logs", default="logs/*.csv"); ap.add_argument("--out", default="lab"); ap.add_argument("--budget", type=float, default=None); a = ap.parse_args()
    print(run(a.logs, a.out, a.budget))
