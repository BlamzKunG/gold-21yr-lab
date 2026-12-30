#!/usr/bin/env python3
"""
ROUND 11: 4-PILLAR GLOBAL POS<=2 HIGH-CONVICTION CONSENSUS (|NetVote| >= 2 TO UNHEDGE, |NetVote| <= 1 LOCK 1v1!)
          + CONVICTION-SCALED EQUAL-LOT SIZING + 4-PILLAR SHARED-ACCOUNT PORTFOLIO
          + OFFICIAL EXNESS EURUSD MACRO REGIME FILTER (2020-2026, CONSTITUTION SECTION 2.1)!
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` on `hedge_tick_lab2`!
"""
import concurrent.futures
import io
import json
import os
import time
import urllib.request
import warnings
import zipfile
import numpy as np
import pandas as pd
import polars as pl
from numba import njit

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZIP_DIR = "/content/exness_zips"
EUR_DIR = "/content/exness_eur_zips"
CACHE_BARS = "/content/exness_hedge_bars_2020_2026.npz"
CACHE_EUR = "/content/exness_eur_h4_2020_2026.npz"
os.makedirs(EUR_DIR, exist_ok=True)
MONTHS = [(y, m) for y in range(2020, 2027) for m in range(1, 13)]


def parse_month_ticks(zip_path: str):
    with zipfile.ZipFile(zip_path, "r") as z:
        raw_bytes = z.read(z.namelist()[0])
    df = pl.read_csv(
        io.BytesIO(raw_bytes),
        columns=["Timestamp", "Bid", "Ask"],
        schema_overrides={"Timestamp": pl.String, "Bid": pl.Float64, "Ask": pl.Float64},
    )
    ts_ms = df["Timestamp"].str.to_datetime(time_zone="UTC", strict=False).dt.epoch("ms").to_numpy()
    bid = df["Bid"].to_numpy()
    ask = df["Ask"].to_numpy()
    ok = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid) & (ts_ms > 0)
    return ts_ms[ok].astype(np.int64), bid[ok].astype(np.float64), ask[ok].astype(np.float64)


@njit
def agg_close_h4(ts_ms, bid):
    n = len(ts_ms)
    if n == 0: return (np.zeros(0, np.int64), np.zeros(0, np.float64))
    bar_ms = 14_400_000
    b0 = ts_ms[0] // bar_ms; b1 = ts_ms[n - 1] // bar_ms
    ots = np.empty(int(b1 - b0 + 2), np.int64); oc = np.empty(int(b1 - b0 + 2), np.float64)
    nb = 0; cb = b0; c = bid[0]
    for i in range(1, n):
        bk = ts_ms[i] // bar_ms
        if bk != cb:
            ots[nb] = cb * bar_ms; oc[nb] = c; nb += 1; cb = bk; c = bid[i]
        else:
            c = bid[i]
    ots[nb] = cb * bar_ms; oc[nb] = c; nb += 1
    return ots[:nb], oc[:nb]


def load_or_build_eurusd_h4():
    """Fetch official Exness EURUSD_Raw_Spread 2020-2026 H4 closes for Cross-Asset USD Macro Regime Filter."""
    if os.path.exists(CACHE_EUR):
        z = np.load(CACHE_EUR)
        return z["ts_ms"], z["c"]
    t0 = time.time()
    def dl_eur(ym):
        y, m = ym
        fn = f"Exness_EURUSD_Raw_Spread_{y:04d}_{m:02d}.zip"
        lp = os.path.join(EUR_DIR, fn)
        if os.path.exists(lp) and os.path.getsize(lp) > 20_000: return lp
        url = f"https://ticks.ex2archive.com/ticks/EURUSD_Raw_Spread/{y:04d}/{m:02d}/{fn}"
        for att in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=45) as r: raw = r.read()
                with open(lp + ".tmp", "wb") as f: f.write(raw)
                os.replace(lp + ".tmp", lp)
                return lp
            except Exception:
                if att == 2: return None
                time.sleep(1.5)
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        paths = [p for p in ex.map(dl_eur, MONTHS) if p is not None]
    if len(paths) < 70:
        print(f"  [WARN] EURUSD archive partial ({len(paths)}/84) — skipping EURUSD macro filter.", flush=True)
        return None, None
    _ = agg_close_h4(np.array([0, 1000], np.int64), np.array([1.1, 1.1], np.float64))
    def proc_e(zp):
        ts, bd, _ = parse_month_ticks(zp)
        return agg_close_h4(ts, bd)
    ts_l, c_l = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for bt, bc in ex.map(proc_e, paths):
            ts_l.append(bt); c_l.append(bc)
    df = pd.DataFrame({"ts_ms": np.concatenate(ts_l), "c": np.concatenate(c_l)}).groupby("ts_ms", as_index=False).last().sort_values("ts_ms")
    ts_a = df["ts_ms"].to_numpy(np.int64); c_a = df["c"].to_numpy(np.float64)
    np.savez_compressed(CACHE_EUR, ts_ms=ts_a, c=c_a)
    print(f"  Built Official Exness EURUSD H4 Macro Filter ({len(ts_a):,} bars) in {time.time()-t0:.1f}s!", flush=True)
    return ts_a, c_a


@njit
def calc_ema(c, span):
    n = len(c); out = np.empty(n, np.float64)
    if span <= 1:
        for i in range(n): out[i] = c[i]
        return out
    a = 2.0 / (span + 1.0); out[0] = c[0]
    for i in range(1, n): out[i] = a * c[i] + (1.0 - a) * out[i - 1]
    return out


@njit
def calc_don(h, l, win):
    n = len(h); hi = np.empty(n, np.float64); lo = np.empty(n, np.float64)
    for i in range(n):
        s = i - win if i >= win else 0
        mx = h[s]; mn = l[s]
        for j in range(s + 1, i):
            if h[j] > mx: mx = h[j]
            if l[j] < mn: mn = l[j]
        hi[i] = mx; lo[i] = mn
    return hi, lo


@njit
def calc_zz(h, l, atr, k):
    n = len(h); sig = np.zeros(n, np.int8)
    d = 1; ex = h[14]
    for t in range(15, n):
        at = atr[t]
        if at <= 1e-9: continue
        if d == 1:
            if h[t] > ex: ex = h[t]
            if (ex - l[t]) >= k * at: d = -1; ex = l[t]; sig[t] = -1
        else:
            if l[t] < ex: ex = l[t]
            if (h[t] - ex) >= k * at: d = 1; ex = h[t]; sig[t] = 1
    return sig


@njit
def calc_supertrend(h, l, c, atr, mult):
    n = len(c); st_dir = np.ones(n, np.int8)
    up_b = np.empty(n, np.float64); dn_b = np.empty(n, np.float64)
    for i in range(n):
        hl2 = 0.5 * (h[i] + l[i])
        ub = hl2 + mult * atr[i]; lb = hl2 - mult * atr[i]
        if i == 0: up_b[i] = ub; dn_b[i] = lb; st_dir[i] = 1
        else:
            up_b[i] = ub if (ub < up_b[i - 1] or c[i - 1] > up_b[i - 1]) else up_b[i - 1]
            dn_b[i] = lb if (lb > dn_b[i - 1] or c[i - 1] < dn_b[i - 1]) else dn_b[i - 1]
            if st_dir[i - 1] == 1: st_dir[i] = -1 if c[i] < dn_b[i] else 1
            else: st_dir[i] = 1 if c[i] > up_b[i] else -1
    return st_dir


@njit
def gen_e1_r3c(c, atr5, atr50, ema50, zz25, lo8, hi12, lo12):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            if zz25[i] == 1 and c[i] > ema50[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo12[i] or bh >= 160: bs = 0; bh = 0
        if ss == 0:
            if (atr5[i - 1] / max(1e-9, atr50[i - 1])) < 0.85 and c[i] < lo8[i] and c[i] < ema50[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi12[i] or sh >= 160: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e2_r7a(c, vr, hi8, lo8, ema100, sp, atr):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        sp_ok = (sp[i] / max(1e-6, atr[i])) <= 0.15
        comp = vr[i - 1] < 0.95
        if bs == 0:
            if sp_ok and comp and c[i] > hi8[i] and c[i] > ema100[i]: bs = 1; bh = 0
        else:
            bh += 1
            if bh >= 80: bs = 0; bh = 0
        if ss == 0:
            if sp_ok and comp and c[i] < lo8[i] and c[i] < ema100[i]: ss = 1; sh = 0
        else:
            sh += 1
            if sh >= 80: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e3_keltslope(c, atr, ema_fast, ema_slow, slope_k, band_m, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        at = max(1e-6, atr[i]); slp = (ema_fast[i] - ema_fast[i - 5]) / at
        if bs == 0:
            if slp >= slope_k and c[i] > ema_fast[i] + band_m * at and c[i] > ema_slow[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < ema_fast[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if slp <= -slope_k and c[i] < ema_fast[i] - band_m * at and c[i] < ema_slow[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > ema_fast[i] or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e4_supertrend(c, st_dir, ema, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            if st_dir[i] == 1 and st_dir[i - 1] == -1 and c[i] > ema[i]: bs = 1; bh = 0
        else:
            bh += 1
            if st_dir[i] == -1 or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if st_dir[i] == -1 and st_dir[i - 1] == 1 and c[i] < ema[i]: ss = 1; sh = 0
        else:
            sh += 1
            if st_dir[i] == 1 or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def fuse_4pillar_global_1v1(b1, s1, b2, s2, b3, s3, b4, s4, eur_bias, min_votes, use_eur, always_1v1):
    """
    4-Pillar Global Pos<=2 State Machine (STRICT MAX 1 BUY + MAX 1 SELL ACCOUNT-WIDE!):
      vote = sum(b_k == 1) - sum(s_k == 1) + (eur_bias if use_eur==1 else 0)
      If vote >= +min_votes  -> Unhedge LONG  (1 Buy, 0 Sell) with conviction weight w = min(3, vote)!
      If vote <= -min_votes  -> Unhedge SHORT (0 Buy, 1 Sell) with conviction weight w = min(3, -vote)!
      Else (|vote| < min_votes) -> Lock 1 Buy + 1 Sell Equal-Lot Hedge (if always_1v1==1) or Flat!
    """
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    prev_idle = 1
    for i in range(n):
        nb = (1 if b1[i]==1 else 0) + (1 if b2[i]==1 else 0) + (1 if b3[i]==1 else 0) + (1 if b4[i]==1 else 0)
        ns = (1 if s1[i]==1 else 0) + (1 if s2[i]==1 else 0) + (1 if s3[i]==1 else 0) + (1 if s4[i]==1 else 0)
        v = nb - ns + (eur_bias[i] if use_eur == 1 else 0)
        if v >= min_votes:
            cb[i] = 1; cs[i] = -1; prev_idle = 0
            conv[i] = 1.0 if v == 1 else (1.5 if v == 2 else 2.0)
        elif v <= -min_votes:
            cb[i] = -1; cs[i] = 1; prev_idle = 0
            conv[i] = 1.0 if -v == 1 else (1.5 if -v == 2 else 2.0)
        else:
            if always_1v1 == 1:
                cb[i] = 2 if prev_idle == 0 else 1
                cs[i] = 2 if prev_idle == 0 else 1
            else:
                cb[i] = -1; cs[i] = -1
            conv[i] = 1.0; prev_idle = 1
    return cb, cs, conv


@njit
def eval_eq_stats(eq_curve, yr_arr, ym_arr):
    n = len(eq_curve)
    if n < 2: return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0)
    net = eq_curve[n - 1] - eq_curve[0]
    pk = eq_curve[0]; max_dd = 0.0
    for i in range(n):
        if eq_curve[i] > pk: pk = eq_curve[i]
        dd = pk - eq_curve[i]
        if dd > max_dd: max_dd = dd
    romad = net / max_dd if max_dd > 1e-6 else 0.0
    pnl_2122 = 0.0; pnl_2324 = 0.0
    m_pos = 0; m_tot = 0; m25_pos = 0; m25_tot = 0; m26_pos = 0; m26_tot = 0
    g_w = 0.0; g_l = 0.0
    cur_ym = ym_arr[0]; cur_yr = yr_arr[0]; m_start = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym or i == n - 1:
            end_e = eq_curve[i - 1] if ym_arr[i] != cur_ym else eq_curve[i]
            dm = end_e - m_start; m_tot += 1
            if dm > 0.0: m_pos += 1; g_w += dm
            else: g_l -= dm
            if cur_yr == 2021 or cur_yr == 2022: pnl_2122 += dm
            elif cur_yr == 2023 or cur_yr == 2024: pnl_2324 += dm
            elif cur_yr == 2025:
                m25_tot += 1
                if dm > 0.0: m25_pos += 1
            elif cur_yr == 2026:
                m26_tot += 1
                if dm > 0.0: m26_pos += 1
            cur_ym = ym_arr[i]; cur_yr = yr_arr[i]; m_start = end_e
    m_pf = g_w / g_l if g_l > 1e-6 else 9.99
    mcr = 100.0 * m_pos / m_tot if m_tot > 0 else 0.0
    return (net, max_dd, romad, m_pf, mcr, pnl_2122, pnl_2324, m25_pos, m25_tot, m26_pos, m26_tot)


@njit
def sim_bar_global(o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym, cb_a, cs_a, conv_a, use_conv, sl_atr, risk_usd, i_start, i_end):
    comm_half = 0.035; sw_l = -0.12; sw_s = -0.02
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0
    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b]; at = atr[b]; slp = min(0.50, max(0.03, 0.03 * at))
        if b > i_start and sday[b] != sday[b - 1]:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]; cv = conv_a[b - 1] if use_conv == 1 else 1.0
            if (cb == -1 or cb == 2) and b_on == 1:
                bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz; b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz; s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0
            if b_on == 0 and s_on == 0 and at > 1e-6:
                coz = max(1.0, min(80.0, np.floor((risk_usd * cv) / (sl_atr * at))))
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = 0.0; b_sl = 0.0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = 0.0; s_sl = 0.0; bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = o[b] - sl_atr * at
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = o[b] + sl_atr * at
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0
        if b_on == 1 and s_on == 0 and b_sl > 0.0 and l[b] <= b_sl:
            bal += (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz; b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
        elif s_on == 1 and b_on == 0 and s_sl > 0.0 and h[b] + sp >= s_sl:
            bal += (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz; s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eval_eq_stats(eq_c, yr[i_start:i_end], ym[i_start:i_end])


@njit
def replay_global_conv_month_ticks(
    ts_ms, bid, ask, exec_ts, exec_cb, exec_cs, exec_cv, exec_at,
    use_conv, sl_atr, risk_pct, fixed_usd, swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
    cyc_oz, bal, last_sday, last_dow
):
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    n_cl = 0; n_w = 0; min_fm = 1e9; t_both = 0; t_one = 0
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq
    tr_pnls = np.empty(512, np.float64); n_tr = 0

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        if stress > 1.0:
            ex_sp = 0.5 * (stress - 1.0) * max(0.05, ak - bd)
            bd -= ex_sp; ak += ex_sp
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            cb = exec_cb[bp]; cs = exec_cs[bp]; cv = exec_cv[bp] if use_conv == 1 else 1.0; at = exec_at[bp]; bp += 1
            if (cb == -1 or cb == 2) and b_on == 1:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0

            if b_on == 0 and s_on == 0 and at > 1e-6:
                r_u = ((cur_eq * risk_pct) if risk_pct > 0.0 else fixed_usd) * cv
                cyc_oz = max(1.0, min(120.0, np.floor(r_u / (sl_atr * at))))
            elif b_on == 1 and s_on == 0: cyc_oz = b_oz
            elif s_on == 1 and b_on == 0: cyc_oz = s_oz

            hr_utc = int((t // 3600000) % 24)
            if hr_utc != 21 and hr_utc != 22:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = ak; b_oz = cyc_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = bd; s_oz = cyc_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = bd - sl_atr * at
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = ak + sl_atr * at
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0

        if b_on == 1 and s_on == 0 and b_sl > 0.0 and bd <= b_sl:
            pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
            bal += pnl; n_cl += 1
            if pnl > 0: n_w += 1
            if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
            b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
        elif s_on == 1 and b_on == 0 and s_sl > 0.0 and ak >= s_sl:
            pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
            bal += pnl; n_cl += 1
            if pnl > 0: n_w += 1
            if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
            s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0

        if (i & 255) == 0 or i == nt - 1:
            if b_on == 1 and s_on == 1: t_both += 1
            elif b_on == 1 or s_on == 1: t_one += 1
            fl = 0.0
            if b_on == 1: fl += (bd - b_px) * b_oz + b_sw - comm_half * b_oz
            if s_on == 1: fl += (s_px - ak) * s_oz + s_sw - comm_half * s_oz
            cur_eq = bal + fl; end_eq = cur_eq
            if cur_eq > mx_eq: mx_eq = cur_eq
            if cur_eq < mn_eq: mn_eq = cur_eq
            fm = cur_eq - (abs((b_oz if b_on == 1 else 0.0) - (s_oz if s_on == 1 else 0.0)) * bd) / 200.0
            if fm < min_fm: min_fm = fm

    return (b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
            cyc_oz, bal, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, t_both, t_one, tr_pnls[:n_tr])


def main():
    t0 = time.time()
    z = np.load(CACHE_BARS)
    bdata = {}
    for tf in ["h1", "h4"]:
        d = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]}
        oos_s = int(np.argmax(d["yr"] >= 2025))
        d["is_start"] = 210; d["is_end"] = oos_s; d["oos_start"] = oos_s; d["oos_end"] = len(d["c"])
        bdata[tf] = d
    h4 = bdata["h4"]; h1 = bdata["h1"]

    report = []
    def log(s=""):
        print(s, flush=True); report.append(s)

    log("=" * 128)
    log("ROUND 11: 4-PILLAR GLOBAL POS<=2 HIGH-CONVICTION CONSENSUS + CONVICTION SIZING + EXNESS EURUSD MACRO FILTER")
    log("=" * 128)

    # 1. Load/Build Exness EURUSD H4 Macro Regime Filter (Constitution 2.1!)
    eur_ts, eur_c = load_or_build_eurusd_h4()
    eur_bias_h1 = np.zeros(len(h1["c"]), np.int8)
    has_eur = eur_ts is not None
    if has_eur:
        eur_em50 = calc_ema(eur_c, 50)
        eur_em200 = calc_ema(eur_c, 200)
        # +1 when EURUSD > EMA50 & EMA50 > EMA200 (weak USD = gold tailwind!), -1 when opposite, 0 neutral
        eur_sig4 = np.where((eur_c > eur_em50) & (eur_em50 > eur_em200), 1,
                   np.where((eur_c < eur_em50) & (eur_em50 < eur_em200), -1, 0)).astype(np.int8)
        idx_e = np.clip(np.searchsorted(eur_ts + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(eur_ts) - 1)
        eur_bias_h1 = eur_sig4[idx_e]
        log(f"  EURUSD H4 Macro Regime aligned to H1: BullUSD(Gold-Headwind)={100*(eur_bias_h1==-1).mean():.1f}% | WeakUSD(Gold-Tailwind)={100*(eur_bias_h1==1).mean():.1f}% | Neutral={100*(eur_bias_h1==0).mean():.1f}%")

    # 2. Build all 4 Verified 100%-Plateau Pillars mapped causally onto H1
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8)
    h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])

    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)

    cb1_4, cs1_4 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2_4, cs2_4 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"])
    cb3_1, cs3_1 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4_1, cs4_1 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140)

    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    b1, s1 = cb1_4[idx4], cs1_4[idx4]
    b2, s2 = cb2_4[idx4], cs2_4[idx4]

    # 3. Strict IS 2020-2024 Screening of 4-Pillar Fusion Designs (Zero OOS peeking!)
    log("\n[R11_A] STRICT IS (2020-2024) COMPARISON OF 4-PILLAR GLOBAL Pos<=2 FUSION DESIGNS")
    designs = [
        ("4P_V1_NAT",      1, 0, 0, 0),
        ("4P_V1_ALW1v1",   1, 0, 1, 0),
        ("4P_V1_CONV_ALW", 1, 0, 1, 1),
        ("4P_V2_NAT",      2, 0, 0, 0),
        ("4P_V2_ALW1v1",   2, 0, 1, 0),
        ("4P_V2_CONV_ALW", 2, 0, 1, 1),
    ]
    if has_eur:
        designs += [
            ("4P_V2_EUR_ALW",  2, 1, 1, 0),
            ("4P_V2_EUR_NAT",  2, 1, 0, 0),
        ]

    built = {}
    for dname, mv, ueur, alw, ucv in designs:
        cb, cs, cv = fuse_4pillar_global_1v1(b1, s1, b2, s2, cb3_1, cs3_1, cb4_1, cs4_1, eur_bias_h1, mv, ueur, alw)
        ri = sim_bar_global(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, cv, ucv, 5.0, 150.0, h1["is_start"], h1["is_end"])
        log(f"  {dname:16s} | IS 20-24: Eq=${ri[0]:+7.0f} (21-22:${ri[5]:+.0f}, 23-24:${ri[6]:+.0f}) | DD=${ri[1]:5.0f} | RoMaD={ri[2]:4.2f} | M_PF={ri[3]:4.2f} | MCR={ri[4]:4.1f}%")
        built[dname] = (cb, cs, cv, ucv)

    # 4. Exact Millisecond Real-Tick Verification on ALL 24 OOS Months (2025-2026)
    log("\n" + "=" * 128)
    log("EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (STRICT GLOBAL MAX 1 BUY + 1 SELL!)")
    log("=" * 128)
    os0, os1 = h1["oos_start"], h1["oos_end"]
    ets = h1["ts_ms"][os0 + 1 : os1]; eat = h1["atr14"][os0 : os1 - 1]

    jobs = []
    for dname, (cb, cs, cv, ucv) in built.items():
        jobs.append((f"{dname} [1xSwap,150ms]", cb, cs, cv, ucv, 5.0, 0.0, 150.0, 1.0, 150, 1.0))
        if dname in ("4P_V2_ALW1v1", "4P_V1_CONV_ALW", "4P_V2_EUR_ALW"):
            jobs.append((f"{dname} [1xSwFr,150ms]", cb, cs, cv, ucv, 5.0, 0.0, 150.0, 0.0, 150, 1.0))
            jobs.append((f"{dname} [2xHARSH,300ms]", cb, cs, cv, ucv, 5.0, 0.0, 150.0, 1.0, 300, 2.0))
            jobs.append((f"{dname} [1.5%Comp,SwFr]", cb, cs, cv, ucv, 5.0, 0.015, 150.0, 0.0, 150, 1.0))

    states = {
        j[0]: {
            "s": (0,0.0,0.0,0.0,0.0, 0,0.0,0.0,0.0,0.0, 1.0, 10000.0, 0, 0),
            "pk": 10000.0, "max_dd": 0.0, "max_pdd": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9, "tb": 0, "to": 0, "tt": 0, "pnls": []
        } for j in jobs
    }

    rt_t0 = time.time()
    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]
            msk = (ets >= t_lo) & (ets <= t_hi)
            m_ets = ets[msk]; m_eat = eat[msk]; nsamp = (len(ts) // 256) + 1
            for (jid, cb_a, cs_a, cv_a, ucv, slv, rpct, fusd, swm, lms, strs) in jobs:
                st = states[jid]
                res = replay_global_conv_month_ticks(
                    ts, bd, ak, m_ets, cb_a[os0:os1-1][msk], cs_a[os0:os1-1][msk], cv_a[os0:os1-1][msk], m_eat,
                    ucv, slv, rpct, fusd, swm, lms, strs, *st["s"]
                )
                st["s"] = res[:14]
                end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, tb, to, tpnl = res[14:]
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["to"] += to; st["tt"] += nsamp
                if len(tpnl) > 0: st["pnls"].append(tpnl)
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd_lo = st["pk"] - min(mn_eq, end_eq)
                if dd_lo > st["max_dd"]: st["max_dd"] = dd_lo
                pdd = 100.0 * dd_lo / max(1.0, st["pk"])
                if pdd > st["max_pdd"]: st["max_pdd"] = pdd
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                st["m_eq"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq

    log(f"4-Pillar Global Pos<=2 Real-Tick Replay ({len(jobs)} jobs x 24 OOS mos) done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    rng = np.random.default_rng(2026)
    for (jid, *_) in jobs:
        st = states[jid]; me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); tdd = float(st["max_dd"]); rom = net / tdd if tdd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        pb = 100.0 * st["tb"] / max(1, st["tt"]); po = 100.0 * st["to"] / max(1, st["tt"])
        all_p = np.concatenate(st["pnls"]) if st["pnls"] else np.zeros(1)
        mc_ppos = 0.0
        if len(all_p) > 20:
            idx_m = rng.integers(0, len(all_p), size=(10000, len(all_p)))
            mc_ppos = 100.0 * float((all_p[idx_m].sum(axis=1) > 0).mean())
        out_json[jid] = {"net_eq": net, "tick_dd": tdd, "max_pct_dd": float(st["max_pdd"]), "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "pct_both": pb, "pct_one": po, "mc_p_pos": mc_ppos, "m_eq": me.tolist()}
        log(f"  {jid:34s} | TrueEq=${net:+7.0f} | TickDD=${tdd:5.0f} ({st['max_pdd']:4.1f}%) | RoMaD={rom:4.2f} | M_PF={mpf:4.2f} | 25={m25} 26={m26} | Cl={st['cl']:3d} | Both={pb:4.1f}% One={po:4.1f}% | MC={mc_ppos:4.1f}%")

    for jid in ["4P_V2_ALW1v1 [1xSwap,150ms]", "4P_V1_CONV_ALW [1xSwap,150ms]", "4P_V2_EUR_ALW [1xSwap,150ms]"]:
        if jid in out_json:
            me = out_json[jid]["m_eq"]
            log(f"\n  Monthly True Equity ({jid}):")
            log("    2025 ($): " + " | ".join(f"{i+1:02d}:{me[i]:+5.0f}" for i in range(12)))
            log("    2026 ($): " + " | ".join(f"{i+1:02d}:{me[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r11_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r11_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=135)
    for jid, clr, ls in [
        ("4P_V1_CONV_ALW [1xSwap,150ms]", "black", "-"),
        ("4P_V2_ALW1v1 [1xSwap,150ms]", "#1f77b4", "-"),
        ("4P_V2_EUR_ALW [1xSwap,150ms]", "#2ca02c", "--"),
        ("4P_V2_ALW1v1 [2xHARSH,300ms]", "#d62728", ":"),
        ("4P_V2_ALW1v1 [1.5%Comp,SwFr]", "#9467bd", "-"),
    ]:
        if jid in out_json:
            eqp = 10000.0 + np.cumsum([0.0] + out_json[jid]["m_eq"])
            ax.plot(range(len(eqp)), eqp, lw=2.2, color=clr, ls=ls, label=f"{jid} (${out_json[jid]['net_eq']:+.0f}, RoMaD={out_json[jid]['romad']:.2f}, Both={out_json[jid]['pct_both']:.0f}%)")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.6, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 11: 4-Pillar Global Pos<=2 High-Conviction 1v1 + EURUSD Macro Filter — Real-Tick OOS (2025-2026)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r11_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 11 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
