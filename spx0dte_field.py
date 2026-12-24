# spx0dte_field.py -- headless copy of the engine (no dashboard UI). Replace with your full version if it differs.
# Note: SimFeed uses sig = 0.0006 per minute (about 43% annualised) against base_iv 0.16, so simulated realised vol sits far above implied.
import threading, csv, os, time
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from scipy.special import ndtr
from scipy.signal import savgol_filter
ET = ZoneInfo("America/New_York"); MULT = 100; MIN_PER_YEAR = 525600.0
RV_MIN_PER_YEAR = MIN_PER_YEAR      # basis for realised vol; the desk sets 252*390 because it prices options on trading time
def _d1(S, K, T, v): return (np.log(S / K) + 0.5 * v * v * T) / (v * np.sqrt(T))
def bs_price(S, K, T, v, right):
    d1 = _d1(S, K, T, v); d2 = d1 - v * np.sqrt(T)
    return S * ndtr(d1) - K * ndtr(d2) if right == "C" else K * ndtr(-d2) - S * ndtr(-d1)
def bs_gamma(S, K, T, v):
    d1 = _d1(S, K, T, v); return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S * v * np.sqrt(T))
def bs_delta(S, K, T, v, right):
    d1 = _d1(S, K, T, v); return ndtr(d1) if right == "C" else ndtr(d1) - 1.0
@dataclass
class Snapshot:
    t: datetime
    spot: float
    strikes: np.ndarray
    c: dict
    p: dict
    books: list = None
def minutes_to_close(t):
    close = t.replace(hour=16, minute=0, second=0, microsecond=0); return max((close - t).total_seconds() / 60.0, 0.5)
def fill_nan(a):
    a = np.asarray(a, float).copy(); m = np.isfinite(a)
    if m.sum() == 0: return a
    idx = np.arange(len(a)); a[~m] = np.interp(idx[~m], idx[m], a[m]); return a

class Engine:
    def __init__(self, blend=0.5, log_path=None, mode="inferred"):
        self.lock = threading.Lock(); self.blend = blend; self.log_path = log_path; self.mode = mode; self.reset()
    def reset(self):
        self.K = None; self.times, self.spots, self.terrain = [], [], []
        self.flip_hist, self.straddle_hist, self.rr_hist = [], [], []
        self.flow_cum, self.flow_inc = [], []; self.tilt_hist, self.events = [], []
        self.density_open = None; self.last = {}
        self.prev_vol = {"C": None, "P": None}; self.cum = {"C": None, "P": None}
        self.h_cumc, self.h_cump, self.h_volc, self.h_volp = [], [], [], []
        self.rv5_hist, self.rv15_hist, self.iv_hist, self.z_hist = [], [], [], []; self.st = None
    def set_blend(self, w): self.blend = float(w)
    def set_mode(self, m): self.mode = m
    def _classify(self, s, side, d):
        n = len(s.strikes); vol = np.nan_to_num(np.asarray(d["vol"], float)); prev = self.prev_vol[side]
        dv = np.zeros(n) if prev is None else np.clip(vol - prev, 0, None); self.prev_vol[side] = vol
        bid, ask, last = (np.asarray(d[k], float) for k in ("bid", "ask", "last"))
        mid = (bid + ask) / 2.0; half = np.maximum((ask - bid) / 2.0, 1e-6)
        sgn = np.clip((last - mid) / half, -1, 1); sgn = np.where(np.isfinite(sgn) & (dv > 0), sgn, 0.0)
        return dv, sgn, mid
    def update(self, s):
        with self.lock:
            if self.K is None:
                self.K = np.asarray(s.strikes, float)
                self.cum = {"C": np.zeros(len(self.K)), "P": np.zeros(len(self.K))}
                self.cumvol = {"C": np.zeros(len(self.K)), "P": np.zeros(len(self.K))}
            K, S, t = self.K, s.spot, s.t; Tm = minutes_to_close(t); T = Tm / MIN_PER_YEAR
            iv_c, iv_p = fill_nan(s.c["iv"]), fill_nan(s.p["iv"])
            iv = np.clip(fill_nan(np.where(K >= S, iv_c, iv_p)), 0.03, 3.0)
            inc = 0.0
            for side, d in (("C", s.c), ("P", s.p)):
                dv, sgn, mid = self._classify(s, side, d); signed = dv * sgn
                self.cum[side] += signed; self.cumvol[side] += dv
                delta = bs_delta(S, K, T, iv, side); inc += float(np.sum(signed * delta * MULT * S) / 1e6)
                for i in np.where(dv > 0)[0]:
                    dirn = np.sign(signed[i] * delta[i]); prem = dv[i] * (mid[i] if np.isfinite(mid[i]) else 0) * MULT
                    if dirn != 0 and prem > 0: self.events.append((t, K[i], prem, dirn))
            prev_cum = self.flow_cum[-1] if self.flow_cum else 0.0
            self.flow_inc.append(inc); self.flow_cum.append(prev_cum + inc)
            gam = bs_gamma(S, K, T, iv)
            oi_c = np.nan_to_num(np.asarray(s.c["oi"], float)); oi_p = np.nan_to_num(np.asarray(s.p["oi"], float))
            w = 0.0 if self.mode == "convention" else self.blend
            inf_c = np.tanh(1.0 - 0.6 * self.cum["C"] / np.sqrt(self.cumvol["C"] + 1.0)) * oi_c
            inf_p = np.tanh(-1.0 - 0.6 * self.cum["P"] / np.sqrt(self.cumvol["P"] + 1.0)) * oi_p
            if self.mode == "inferred": pos_c, pos_p = inf_c, inf_p
            else:
                pos_c = (1 - w) * oi_c + w * (-self.cum["C"]); pos_p = (1 - w) * (-oi_p) + w * (-self.cum["P"])
            scale = MULT * S * S * 0.01 / 1e9
            gex_c, gex_p = pos_c * gam * scale, pos_p * gam * scale; net = gex_c + gex_p; total = float(net.sum())
            net_inf = (inf_c + inf_p) * gam * scale; net_cv = (oi_c - oi_p) * gam * scale
            wgt = np.abs(net_inf) * (np.abs(K - S) <= 1.5 * max(0.002 * S, 1.0) * 10)
            agree = float(np.sum(wgt * (np.sign(net_inf) == np.sign(net_cv))) / max(np.sum(wgt), 1e-12))
            grid = S * (1 + np.linspace(-0.02, 0.02, 81))
            prof = ((pos_c + pos_p)[None, :] * bs_gamma(grid[:, None], K[None, :], T, iv[None, :]) * MULT * grid[:, None] ** 2 * 0.01 / 1e9).sum(axis=1)
            flip = np.nan; sc = np.where(np.sign(prof[:-1]) * np.sign(prof[1:]) < 0)[0]
            if len(sc):
                j = sc[np.argmin(np.abs(grid[sc] - S))]; flip = grid[j] - prof[j] * (grid[j + 1] - grid[j]) / (prof[j + 1] - prof[j])
            mid_c = (np.asarray(s.c["bid"], float) + np.asarray(s.c["ask"], float)) / 2
            mid_p = (np.asarray(s.p["bid"], float) + np.asarray(s.p["ask"], float)) / 2
            mid_c = fill_nan(np.where(mid_c > 0, mid_c, np.nan)); mid_p = fill_nan(np.where(mid_p > 0, mid_p, np.nan))
            a = int(np.argmin(np.abs(K - S))); straddle = float(mid_c[a] + mid_p[a])
            curve = np.where(K >= S, mid_c, mid_p + S - K); win = min(9, len(K) // 2 * 2 - 1)
            sm = savgol_filter(curve, win, 3) if win >= 5 else curve
            q = np.clip(np.gradient(np.gradient(sm, K), K), 0, None); q = savgol_filter(q, win, 2) if win >= 5 else q; q = np.clip(q, 0, None)
            mass = np.trapezoid(q, K); q = q / mass if mass > 0 else q
            p_up = float(np.trapezoid(q[K >= S], K[K >= S]) / max(np.trapezoid(q, K), 1e-12)) if mass > 0 else 0.5
            if self.density_open is None and mass > 0: self.density_open = (K.copy(), q.copy())
            rr = np.nan
            try:
                dc = bs_delta(S, K, T, iv_c, "C"); dp = bs_delta(S, K, T, iv_p, "P"); oc = np.argsort(dc); op = np.argsort(-dp)
                rr = float(np.interp(0.25, dc[oc], iv_c[oc]) - np.interp(0.25, (-dp)[op], iv_p[op]))
            except Exception: pass
            glyphs = self._track(net, S, straddle)
            self.h_cumc.append(self.cum["C"].copy()); self.h_cump.append(self.cum["P"].copy())
            self.h_volc.append(self.prev_vol["C"].copy()); self.h_volp.append(self.prev_vol["P"].copy())
            self.times.append(t); self.spots.append(S); self.terrain.append(net)
            self.flip_hist.append(flip); self.straddle_hist.append(straddle); self.rr_hist.append(rr); self.tilt_hist.append(p_up)
            self.last = dict(K=K, S=S, t=t, T=T, net=net, gex_c=gex_c, gex_p=gex_p, total=total, flip=flip, straddle=straddle, dens=q, p_up=p_up, rr=rr,
                             oi_c=oi_c, oi_p=oi_p, vol_c=self.prev_vol["C"].copy(), vol_p=self.prev_vol["P"].copy(), cum_c=self.cum["C"].copy(),
                             cum_p=self.cum["P"].copy(), grid=grid, prof=prof, glyphs=glyphs, books=s.books, pos_net=pos_c + pos_p, mode=self.mode,
                             sign_agree=agree, net_inf=net_inf, net_cv=net_cv,
                             quote=dict(bc=np.asarray(s.c["bid"], float), ac=np.asarray(s.c["ask"], float), bp=np.asarray(s.p["bid"], float), ap=np.asarray(s.p["ask"], float), ivc=iv_c, ivp=iv_p))
            self.last.update(self._signals()); self._vol_track(iv_c, iv_p, a)
            if self.log_path: self._log(s)
    def realised_vol(self, minutes):
        t_, S_ = self.times, self.spots; cut = t_[-1] - timedelta(minutes=minutes)
        i0 = max(0, next((i for i, x in enumerate(t_) if x >= cut), len(t_) - 1) - 1); tt, ss = t_[i0:], np.array(S_[i0:], float)
        if len(ss) < 4: return np.nan, 0
        r = np.diff(np.log(ss)); dt = np.array([(tt[i + 1] - tt[i]).total_seconds() / 60 for i in range(len(tt) - 1)]); ok = dt > 0
        if ok.sum() < 3: return np.nan, 0
        return float(np.sqrt(np.sum(r[ok] ** 2) / (dt[ok].sum() / RV_MIN_PER_YEAR))), int(ok.sum())
    def _vol_track(self, iv_c, iv_p, a):
        iv_atm = float(np.nanmean([iv_c[a], iv_p[a]])); rv5, n5 = self.realised_vol(5); rv15, _ = self.realised_vol(15)
        z = float(np.log(rv5 / iv_atm) * np.sqrt(2 * n5)) if np.isfinite(rv5) and rv5 > 0 and n5 > 0 else np.nan
        self.rv5_hist.append(rv5); self.rv15_hist.append(rv15); self.iv_hist.append(iv_atm); self.z_hist.append(z)
        self.last.update(rv5=rv5, rv15=rv15, iv_atm=iv_atm, z_rv=z, n_rv=n5)
    def _track(self, net, S, straddle):
        K = self.K; n = len(K)
        if self.st is None:
            self.st = dict(last_side=np.sign(S - K).copy(), pre_side=np.zeros(n), was_in=np.zeros(n, bool), state=np.array(["fresh"] * n, dtype=object), maxabs=np.zeros(n))
        st = self.st; tol = max(2.5, 0.08 * straddle); dist = S - K; inband = np.abs(dist) <= tol; side_now = np.sign(dist)
        entry = inband & ~st["was_in"]; exit_ = st["was_in"] & ~inband
        st["pre_side"][entry] = st["last_side"][entry]; st["state"][inband] = "tested"
        for i in np.where(exit_)[0]:
            held = st["pre_side"][i] == 0 or side_now[i] == st["pre_side"][i]; st["state"][i] = "tested" if held else "breached"
        st["last_side"][~inband] = side_now[~inband]; st["was_in"] = inband; st["maxabs"] = np.maximum(st["maxabs"], np.abs(net))
        out = []
        for i in np.argsort(-st["maxabs"])[:8]:
            if st["maxabs"][i] <= 0: continue
            lab = st["state"][i]
            if lab == "fresh" and abs(net[i]) < 0.5 * st["maxabs"][i]: lab = "decaying"
            out.append((float(K[i]), lab))
        return out
    def _signals(self):
        L = self.last; S, K, st = L["S"], L["K"], max(L["straddle"], 1e-6); n = len(self.spots); W = 10
        base = np.nanmedian(self.tilt_hist) if n > 3 else self.tilt_hist[-1]
        s_dens = float(np.tanh((self.tilt_hist[-1] - base) * 12)); rrh = np.array(self.rr_hist, float)
        s_rr = float(np.tanh((rrh[-1] - np.nanmedian(rrh)) / 0.01)) if n > 3 and np.isfinite(rrh[-1]) else 0.0
        inc = np.array(self.flow_inc)
        if n > W: sd = np.std(inc) * np.sqrt(W) + 1e-9; s_flow = float(np.tanh((self.flow_cum[-1] - self.flow_cum[-W]) / (1.5 * sd)))
        else: s_flow = 0.0
        flip = L["flip"]; g = float(np.tanh(1.5 * (S - flip) / st)) if np.isfinite(flip) else 0.6 * float(np.sign(L["total"]))
        near = np.abs(K - S) <= 1.5 * st; pos = np.where(near & (L["net"] > 0), L["net"], 0)
        if pos.max() > 0: km = K[int(np.argmax(pos))]; s_mag = float(np.tanh((km - S) / (0.5 * st)))
        else: km, s_mag = np.nan, 0.0
        s_mom = float(np.tanh((S - self.spots[-W]) / (0.35 * st))) if n > W else 0.0
        pin_w = (g + 1) / 2; s_reg = pin_w * s_mag + (1 - pin_w) * s_mom
        comps = {"density tilt": s_dens, "25d risk-rev": s_rr, "aggressor flow": s_flow, ("magnet pull" if pin_w >= 0.5 else "momentum"): s_reg}
        wts = np.array([0.25, 0.15, 0.30, 0.30]); vals = np.array(list(comps.values())); bias = float(np.dot(wts, vals))
        agree = abs(np.dot(wts, vals)) / max(np.dot(wts, np.abs(vals)), 1e-9); conf = min(float(agree * np.mean(np.abs(vals)) * 2), 1.0)
        return dict(g=g, regime="PIN" if g > 0.25 else ("TREND" if g < -0.25 else "TRANSITION"), bias=bias, conf=conf, comps=comps, magnet=km)
    def _log(self, s):
        new = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="") as f:
            wr = csv.writer(f)
            if new: wr.writerow(["t", "spot", "right", "strike", "bid", "ask", "last", "vol", "oi", "iv"])
            for side, d in (("C", s.c), ("P", s.p)):
                for i, k in enumerate(s.strikes): wr.writerow([s.t.isoformat(), s.spot, side, k] + [d[x][i] for x in ("bid", "ask", "last", "vol", "oi", "iv")])

class SimFeed(threading.Thread):
    def __init__(self, engine, regime="neg", seed=7, step_min=1.0, delay=0.5, spot0=7600.0, daemon=True, link=1.0, base_iv=0.16):
        super().__init__(daemon=daemon); self.link = link
        self.e, self.rng, self.step_min, self.delay, self.regime = engine, np.random.default_rng(seed), step_min, delay, regime
        self.S = spot0; self.K = spot0 // 5 * 5 + np.arange(-100, 101, 5.0)
        self.t = datetime.now(ET).replace(hour=9, minute=31, second=0, microsecond=0, tzinfo=None); n = len(self.K)
        heavy = np.exp(-((self.K - spot0) / 60) ** 2) * (1 + 3 * (self.K % 25 == 0))
        self.oi_c = (heavy * self.rng.uniform(200, 900, n) * (self.K >= spot0 - 10)).round(); self.oi_p = (heavy * self.rng.uniform(200, 900, n) * (self.K <= spot0 + 10)).round()
        self.vol = {"C": np.zeros(n), "P": np.zeros(n)}; self.last = {"C": np.full(n, np.nan), "P": np.full(n, np.nan)}
        self.press = 0.0; self.base_iv = base_iv; self.stop = False
    def step(self):
        r = self.rng; dtm = self.step_min; self.press += -0.08 * self.press + 0.35 * r.normal()
        sig = 0.0006 if self.regime == "neg" else 0.00035; pull = 0.0
        if self.regime == "pos": tgt = self.K[np.argmax(self.oi_c + self.oi_p)]; pull = 0.03 * (tgt - self.S) / self.S
        self.S *= 1 + sig * r.normal() + 0.00012 * self.press * self.link + pull * 0.02
        self.t += timedelta(minutes=dtm); T = minutes_to_close(self.t) / MIN_PER_YEAR; sd = self.S * self.base_iv * np.sqrt(T); m = np.log(self.K / self.S)
        iv_base = self.base_iv * (1 - 3.0 * m / max(self.base_iv * np.sqrt(T), 1e-4) * 0.05 + 4 * (m / max(self.base_iv * np.sqrt(T), 1e-4)) ** 2 * 0.01)
        iv_base = np.clip(iv_base + 0.0015 * self.press * self.link * np.sign(-m), 0.05, 1.5); out = {}
        for side in ("C", "P"):
            mid = np.maximum(bs_price(self.S, self.K, T, iv_base, side), 0.05); h = np.maximum(0.05, 0.012 * mid); bid, ask = np.maximum(mid - h, 0.0), mid + h
            lam = 1.5 * np.exp(-0.5 * ((self.K - self.S) / (1.1 * sd + 5)) ** 2) * (1 + 40 * dtm / 390); n = r.poisson(lam * 12); side_dir = 1 if side == "C" else -1
            p_buy = np.clip(0.5 + 0.28 * np.tanh(self.press) * side_dir * self.link, 0.1, 0.9); buy = r.random(len(self.K)) < p_buy; px = np.where(buy, ask, bid)
            self.last[side] = np.where(n > 0, px, self.last[side]); self.vol[side] += n * r.integers(1, 6, len(self.K))
            out[side] = dict(bid=bid, ask=ask, last=self.last[side].copy(), vol=self.vol[side].copy(), oi=(self.oi_c if side == "C" else self.oi_p).copy(), iv=iv_base.copy())
        return Snapshot(self.t, float(self.S), self.K, out["C"], out["P"], None)
