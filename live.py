# live.py -- run one session end to end: engine + session log + paper trader (latest rules) + optional re-optimisation afterwards.
#   python live.py --sim --date 2026-12-21 --reopt                  # simulated session (plumbing test; sim data is NOT market data)
#   python live.py --replay logs/2026-12-17.csv                     # replay a logged session through the paper trader
#   python live.py --feed my_feed:IBKRFeed                          # your real-time feed class: __init__(engine), run() blocks and calls engine.update(Snapshot)
# Outputs: logs/<date>.csv (session log), paper_trades.csv (journal), lab/rules.json + lab/lab_report.json (after --reopt).
import argparse, importlib, os
from datetime import datetime
import spx0dte_field as sf
from papertrade import attach, load_rules, summarize
from research import replay_csv

def run_session(mode="sim", date=None, replay=None, feed_spec=None, logs_dir="logs", rules="lab/rules.json", journal="paper_trades.csv", engine_mode="inferred", seed=7, link=1.0, base_iv=0.16, verbose=True, reopt=False, lab_dir="lab"):
    os.makedirs(logs_dir, exist_ok=True); day = date or datetime.now().date().isoformat()
    log_path = None if mode == "replay" else os.path.join(logs_dir, f"{day}.csv")
    eng = sf.Engine(mode=engine_mode, log_path=log_path)
    rl = load_rules(rules) if rules and os.path.exists(rules) else None
    trader = attach(eng, rl, journal=journal, verbose=verbose)
    if verbose: print("rules:", [f"{r['name']}:{r['p']}" for r in trader.rules], "(from file)" if rl else "(defaults, no rules.json yet)")
    if mode == "sim":
        feed = sf.SimFeed(eng, seed=seed, link=link, base_iv=base_iv)
        if date: y, m, d = (int(x) for x in date.split("-")); feed.t = feed.t.replace(year=y, month=m, day=d)
        while sf.minutes_to_close(feed.t) > 1.5: eng.update(feed.step())
    elif mode == "replay":
        for s in replay_csv(replay): eng.update(s)
    else:
        mod, cls = feed_spec.split(":"); feed = getattr(importlib.import_module(mod), cls)(eng); feed.run()
    if verbose and os.path.exists(journal): print(summarize(journal).to_string(index=False))
    if reopt:
        from autolab import run as relab
        print(relab(os.path.join(logs_dir, "*.csv"), lab_dir))
    return trader

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true"); g.add_argument("--replay"); g.add_argument("--feed")
    ap.add_argument("--date"); ap.add_argument("--logs-dir", default="logs"); ap.add_argument("--rules", default="lab/rules.json"); ap.add_argument("--journal", default="paper_trades.csv")
    ap.add_argument("--mode", default="inferred", choices=["inferred", "blend", "convention"]); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--reopt", action="store_true"); a = ap.parse_args()
    if a.sim:                                           # simulated output never shares a folder or journal with real sessions
        a.logs_dir, a.journal, lab = os.path.join("sim", "logs"), os.path.join("sim", "paper_trades.csv"), os.path.join("sim", "lab"); a.rules = os.path.join(lab, "rules.json")
    else: lab = "lab"
    mode = "sim" if a.sim else ("replay" if a.replay else "feed")
    run_session(mode, a.date, a.replay, a.feed, a.logs_dir, a.rules, a.journal, a.mode, a.seed, reopt=a.reopt, lab_dir=lab)
