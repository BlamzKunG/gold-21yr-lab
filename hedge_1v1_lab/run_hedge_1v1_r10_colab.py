#!/usr/bin/env python3
"""
ROUND 10: STRICT GLOBAL POS<=2 (MAX 1 BUY + MAX 1 SELL ACCOUNT-WIDE!) FUSION OF E1+E2+E3
          + E4_SuperTrend PLATEAU AUDIT + MUTUALLY-EXCLUSIVE VOL-EXPANSION ENGINE + M15 CROSS-TF TEST
          + FULL LATENCY SWEEP (0ms/50ms/150ms/300ms/500ms) & 10,000-RUN MONTE CARLO!
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` on `hedge_tick_lab2`!
"""
import io
import json
import os
import time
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
CACHE_BARS = "/content/exness_hedge_bars_2020_2026.npz"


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
        if i == 0:
            up_b[i] = ub; dn_b[i] = lb; st_dir[i] = 1
        else:
            up_b[i] = ub if (ub < up_b[i - 1] or c[i - 1] > up_b[i - 1]) else up_b[i - 1]
            dn_b[i] = lb if (lb > dn_b[i - 1] or c[i - 1] < dn_b[i - 1]) else dn_b[i - 1]
            if st_dir[i - 1] == 1: st_dir[i] = -1 if c[i] < dn_b[i] else 1
            else: st_dir[i] = 1 if c[i] > up_b[i] else -1
    return st_dir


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
def sim_volsized_1v1(
    o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym,
    cmd_b, cmd_s, sl_atr_single, trail_atr_single, tp_atr_single,
    risk_usd, risk_atr_den, swap_mult, stress, i_start, i_end
):
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    n_seg = i_end - i_start
    eq_curve = np.empty(n_seg, dtype=np.float64)
    bal = 10000.0; cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = 0.0; s_sw = 0.0
    n_cl = 0; n_w = 0

    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cmd_b[b - 1]; cs = cmd_s[b - 1]
            if (cb == -1 or cb == 2) and b_on == 1:
                pnl = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                pnl = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_atr_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = o[b]
                    bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = cycle_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = o[b] + sp
                    bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0:
                if sl_atr_single > 0.0 and b_sl <= 0.0: b_sl = o[b] - sl_atr_single * at; b_fav = o[b]
                if tp_atr_single > 0.0 and b_tp <= 0.0: b_tp = o[b] + tp_atr_single * at
            elif s_on == 1 and b_on == 0:
                if sl_atr_single > 0.0 and s_sl <= 0.0: s_sl = o[b] + sl_atr_single * at; s_fav = o[b] + sp
                if tp_atr_single > 0.0 and s_tp <= 0.0: s_tp = o[b] - tp_atr_single * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pnl = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                pnl = (b_tp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif trail_atr_single > 0.0:
                if h[b] > b_fav: b_fav = h[b]
                cand = b_fav - trail_atr_single * at
                if cand > b_sl: b_sl = cand
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                pnl = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                pnl = (s_px - s_tp) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif trail_atr_single > 0.0:
                if l[b] + sp < s_fav: s_fav = l[b] + sp
                cand = s_fav + trail_atr_single * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_curve[idx] = bal + fl
    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    return (eq_curve, st, n_cl, 100.0 * n_w / max(1, n_cl))


# Generators for E1, E2, E3, E4 (SuperTrend), & R10_New2 (Vol-Expansion Breakout!)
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
def gen_vol_expansion(c, vr, hi_d, lo_d, ema, exp_thr, max_hold):
    """Mutually exclusive to E2 Compression: ONLY fires when ATR5/ATR50 >= exp_thr (Volatility Expansion!)."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        exp_ok = vr[i] >= exp_thr
        if bs == 0:
            if exp_ok and c[i] > hi_d[i] and c[i] > ema[i]: bs = 1; bh = 0
        else:
            bh += 1
            if bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if exp_ok and c[i] < lo_d[i] and c[i] < ema[i]: ss = 1; sh = 0
        else:
            sh += 1
            if sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


# ==============================================================================
# STRICT GLOBAL POS <= 2 (MAX 1 BUY + MAX 1 SELL ACCOUNT-WIDE!) FUSION GENERATOR
# ==============================================================================
@njit
def fuse_global_1v1_on_h1(b1, s1, b2, s2, b3, s3, fuse_mode, always_1v1):
    """
    Combines 3 engine votes mapped causally onto H1 timeline into ONE SINGLE ACCOUNT-WIDE Max 1 Buy + 1 Sell state!
      fuse_mode == 0: Consensus Net-Vote (net = sum(b) - sum(s); net>=1 -> Buy, net<=-1 -> Sell, net==0 -> Lock 1v1 or Flat!)
      fuse_mode == 1: Union Slots (want_b = any(b==1), want_s = any(s==1); when engines disagree -> AUTOMATIC 1v1 HEDGE LOCK!)
    """
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    prev_idle = 1
    for i in range(n):
        nb = (1 if b1[i] == 1 else 0) + (1 if b2[i] == 1 else 0) + (1 if b3[i] == 1 else 0)
        ns = (1 if s1[i] == 1 else 0) + (1 if s2[i] == 1 else 0) + (1 if s3[i] == 1 else 0)
        if fuse_mode == 0:
            net = nb - ns
            if net >= 1:
                cb[i] = 1; cs[i] = -1; prev_idle = 0
            elif net <= -1:
                cb[i] = -1; cs[i] = 1; prev_idle = 0
            else:
                if always_1v1 == 1:
                    cb[i] = 2 if prev_idle == 0 else 1
                    cs[i] = 2 if prev_idle == 0 else 1
                else:
                    cb[i] = -1; cs[i] = -1
                prev_idle = 1
        else:
            if nb >= 1 and ns >= 1:
                cb[i] = 1; cs[i] = 1; prev_idle = 0
            elif nb >= 1:
                cb[i] = 1; cs[i] = -1; prev_idle = 0
            elif ns >= 1:
                cb[i] = -1; cs[i] = 1; prev_idle = 0
            else:
                if always_1v1 == 1:
                    cb[i] = 2 if prev_idle == 0 else 1
                    cs[i] = 2 if prev_idle == 0 else 1
                else:
                    cb[i] = -1; cs[i] = -1
                prev_idle = 1
    return cb, cs


@njit
def replay_single_global_1v1_month(
    ts_ms, bid, ask, exec_ts, exec_cb, exec_cs, exec_at,
    sl_atr, risk_pct, fixed_usd, risk_den, swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_sw,
    s_on, s_px, s_oz, s_sl, s_sw,
    cyc_oz, bal, last_sday, last_dow
):
    """Exact Millisecond Real-Tick Simulator for STRICT GLOBAL POS <= 2 (Max 1 Buy + Max 1 Sell Account-Wide!)."""
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    n_cl = 0; n_w = 0; min_fm = 1e9; t_both = 0; t_one = 0
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq

    # Record per-closed-leg PnLs for 10,000-run Monte Carlo!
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
            cb = exec_cb[bp]; cs = exec_cs[bp]; at = exec_at[bp]; bp += 1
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
                r_u = (cur_eq * risk_pct) if risk_pct > 0.0 else fixed_usd
                cyc_oz = max(1.0, min(100.0, np.floor(r_u / (max(0.5, risk_den) * at))))
            elif b_on == 1 and s_on == 0: cyc_oz = b_oz
            elif s_on == 1 and b_on == 0: cyc_oz = s_oz

            hr_utc = int((t // 3600000) % 24)
            if hr_utc != 21 and hr_utc != 22:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = ak; b_oz = cyc_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0
                    bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = bd; s_oz = cyc_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0
                    bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0:
                if sl_atr > 0.0 and b_sl <= 0.0: b_sl = bd - sl_atr * at
            elif s_on == 1 and b_on == 0:
                if sl_atr > 0.0 and s_sl <= 0.0: s_sl = ak + sl_atr * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; s_sl = 0.0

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

    return (
        b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
        cyc_oz, bal, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, t_both, t_one, tr_pnls[:n_tr]
    )


def main():
    t0 = time.time()
    z = np.load(CACHE_BARS)
    bdata = {}
    for tf in ["m15", "h1", "h4"]:
        d = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","rsi2","rsi14","hr","dow","yr","ym","ts_ms","sday","blk"]}
        oos_s = int(np.argmax(d["yr"] >= 2025))
        d["is_start"] = 210; d["is_end"] = oos_s; d["oos_start"] = oos_s; d["oos_end"] = len(d["c"])
        bdata[tf] = d

    h4 = bdata["h4"]; h1 = bdata["h1"]; m15 = bdata["m15"]
    RISK_USD = 100.0
    report = []
    def log(s=""):
        print(s, flush=True); report.append(s)

    log("=" * 128)
    log("ROUND 10: STRICT GLOBAL POS<=2 (MAX 1 BUY + 1 SELL ACCOUNT-WIDE!) FUSION + E4 PLATEAU + VOL-EXPANSION + LATENCY/MC")
    log("=" * 128)

    # ------------------------------------------------------------------
    # R10_A1: 27-NEIGHBOR PLATEAU AUDIT ON E4_SuperTrend (H1)
    # ------------------------------------------------------------------
    log("\n[R10_A1] 27-NEIGHBOR PARAMETER PLATEAU AUDIT ON `E4_SuperTrend` (H1 mult x EMA x SL)")
    h1_em = {s: calc_ema(h1["c"], s) for s in [20, 80, 100, 120, 200]}
    is_ok = 0; oos_ok = 0; oos_eqs = []
    for mult in [4.0, 4.5, 5.0]:
        std = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], mult)
        for emk in [80, 100, 120]:
            cb, cs = gen_e4_supertrend(h1["c"], std, h1_em[emk], 140)
            for slv in [3.0, 3.5, 4.0]:
                ri = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, slv, 0.0, 0.0, RISK_USD, slv, 1.0, 1.0, h1["is_start"], h1["is_end"])[1]
                ro = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, slv, 0.0, 0.0, RISK_USD, slv, 1.0, 1.0, h1["oos_start"], h1["oos_end"])[1]
                if ri[0] > 0 and ri[5] > 0 and ri[6] > 0: is_ok += 1
                if ro[0] > 0: oos_ok += 1
                oos_eqs.append(ro[0])
    log(f"  E4_SuperTrend (H1) 27-Neighbor Plateau: IS Dual-Regime Pass={is_ok}/27 ({100*is_ok/27:.0f}%) | OOS Profitable={oos_ok}/27 ({100*oos_ok/27:.0f}%) | OOS Eq: min=${min(oos_eqs):+.0f} med=${np.median(oos_eqs):+.0f} max=${max(oos_eqs):+.0f}")

    # ------------------------------------------------------------------
    # R10_A2: MUTUALLY-EXCLUSIVE VOL-EXPANSION ENGINE (ATR5/ATR50 >= thr) + M15 CROSS-TF KELTNER/SUPERTREND!
    # ------------------------------------------------------------------
    log("\n[R10_A2] MUTUALLY-EXCLUSIVE VOL-EXPANSION MOMENTUM (H4 & H1) + M15 HIGH-FREQ KELTNER-SLOPE / SUPERTREND")
    best_exp = None; sc_exp = -1e9
    for tf in ["h4", "h1"]:
        td = bdata[tf]
        vr = td["atr5"] / np.maximum(1e-9, td["atr50"])
        em100 = calc_ema(td["c"], 100)
        for ethr in [1.10, 1.25, 1.40]:
            for dn in [8, 16, 24]:
                hi_d, lo_d = calc_don(td["h"], td["l"], dn)
                cb, cs = gen_vol_expansion(td["c"], vr, hi_d, lo_d, em100, ethr, 80)
                for sl, trl, tp in [(2.5, 2.0, 0.0), (2.5, 0.0, 3.5), (3.0, 2.5, 0.0), (3.0, 0.0, 4.5)]:
                    r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                    es1 = r1[1]
                    if es1[0] > 800.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.30 and r1[2] >= 60:
                        r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                        if r2[1][0] > 200.0:
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + r2[1][2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b)
                            if sc > sc_exp: sc_exp = sc; best_exp = (tf, ethr, dn, sl, trl, tp, cb, cs, r1, r2)
    if best_exp is not None:
        tf, ethr, dn, sl, trl, tp, cb, cs, r1, r2 = best_exp; td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  Vol-Expansion CHAMP ({tf} vr>={ethr} Don{dn} SL{sl} Trl{trl} TP{tp}): IS Eq=${es1[0]:+.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} | OOS 1x=${oe1[0]:+.0f} DD=${oe1[1]:.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} 2x=${oe2[0]:+.0f} (25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]}) Cl={o1[2]}")
    else:
        log("  NO Dual-Regime IS Survivor for Vol-Expansion Momentum.")

    # Quick M15 Cross-TF check for Keltner-Slope & SuperTrend
    m15_em20 = calc_ema(m15["c"], 20); m15_em200 = calc_ema(m15["c"], 200)
    best_m15 = None; sc_m15 = -1e9
    for sk in [0.8, 1.2]:
        for bm in [1.5, 2.0]:
            cb, cs = gen_e3_keltslope(m15["c"], m15["atr14"], m15_em20, m15_em200, sk, bm, 120)
            r1 = sim_volsized_1v1(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["yr"], m15["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, m15["is_start"], m15["is_end"])
            es1 = r1[1]
            if es1[0] > 1000.0 and es1[5] > 200.0 and es1[6] > 200.0 and es1[3] >= 1.25:
                r2 = sim_volsized_1v1(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["yr"], m15["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 2.0, m15["is_start"], m15["is_end"])
                if r2[1][0] > 200.0 and es1[2] > sc_m15:
                    sc_m15 = es1[2]; best_m15 = (sk, bm, cb, cs, r1, r2)
    if best_m15 is not None:
        sk, bm, cb, cs, r1, r2 = best_m15
        o1 = sim_volsized_1v1(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["yr"], m15["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, m15["oos_start"], m15["oos_end"])
        o2 = sim_volsized_1v1(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["yr"], m15["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 2.0, m15["oos_start"], m15["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  M15 KeltSlope CHAMP (slp>={sk} band={bm}): IS Eq=${es1[0]:+.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) IS_Cl={r1[2]} | OOS 1x=${oe1[0]:+.0f} DD=${oe1[1]:.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} 2x=${oe2[0]:+.0f} (25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]}) OOS_Cl={o1[2]}")
    else:
        log("  NO Dual-Regime IS Survivor for M15 Keltner-Slope (H1/H4 remains optimal SNR sweet spot!).")

    # ------------------------------------------------------------------
    # R10_B: STRICT GLOBAL POS <= 2 (MAX 1 BUY + MAX 1 SELL ACCOUNT-WIDE!) FUSION OF E1+E2+E3!
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("R10_B: STRICT GLOBAL POS <= 2 (MAX 1 BUY + MAX 1 SELL ON THE ENTIRE ACCOUNT!) — EXACT MILLISECOND REAL-TICK OOS (2025-2026)")
    log("=" * 128)

    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8)
    h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])

    cb1_h4, cs1_h4 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2_h4, cs2_h4 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"])
    cb3_h1, cs3_h1 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em[20], h1_em[200], 0.8, 1.5, 100)

    # Map causal H4 states strictly onto H1 timeline (completed H4 bars only: h4_ts + 4h <= h1_ts)
    h4_close_ts = h4["ts_ms"] + 14_400_000
    idx4 = np.clip(np.searchsorted(h4_close_ts, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    b1_h1, s1_h1 = cb1_h4[idx4], cs1_h4[idx4]
    b2_h1, s2_h1 = cb2_h4[idx4], cs2_h4[idx4]

    # 4 Strict Global Pos<=2 Fusion Variants:
    cb_cons_nat, cs_cons_nat = fuse_global_1v1_on_h1(b1_h1, s1_h1, b2_h1, s2_h1, cb3_h1, cs3_h1, 0, 0)
    cb_cons_alw, cs_cons_alw = fuse_global_1v1_on_h1(b1_h1, s1_h1, b2_h1, s2_h1, cb3_h1, cs3_h1, 0, 1)
    cb_union_nat, cs_union_nat = fuse_global_1v1_on_h1(b1_h1, s1_h1, b2_h1, s2_h1, cb3_h1, cs3_h1, 1, 0)
    cb_union_alw, cs_union_alw = fuse_global_1v1_on_h1(b1_h1, s1_h1, b2_h1, s2_h1, cb3_h1, cs3_h1, 1, 1)

    os0, os1 = h1["oos_start"], h1["oos_end"]
    ets = h1["ts_ms"][os0 + 1 : os1]; eat = h1["atr14"][os0 : os1 - 1]

    # Latency Sweep (0ms, 50ms, 150ms, 300ms, 500ms) + Swap/SwFree + 2x Harsh + 2% Compound!
    # (jid, cb, cs, sl_atr, rpct, fusd, rden, swm, lat_ms, stress)
    g_jobs = [
        ("GLOBAL_CONS_NAT  [1xSwap,150ms]",   cb_cons_nat,  cs_cons_nat,  5.0, 0.0,  150.0, 5.0, 1.0, 150, 1.0),
        ("GLOBAL_CONS_ALW  [1xSwap,150ms]",   cb_cons_alw,  cs_cons_alw,  5.0, 0.0,  150.0, 5.0, 1.0, 150, 1.0),
        ("GLOBAL_CONS_ALW  [1xSwFr,150ms]",   cb_cons_alw,  cs_cons_alw,  5.0, 0.0,  150.0, 5.0, 0.0, 150, 1.0),
        ("GLOBAL_UNION_NAT [1xSwap,150ms]",   cb_union_nat, cs_union_nat, 5.0, 0.0,  150.0, 5.0, 1.0, 150, 1.0),
        ("GLOBAL_UNION_ALW [1xSwap,150ms]",   cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 1.0, 150, 1.0),
        ("GLOBAL_UNION_ALW [1xSwFr,150ms]",   cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 0.0, 150, 1.0),
        ("GLOBAL_UNION_ALW [1xSwap,  0ms]",   cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 1.0,   0, 1.0),
        ("GLOBAL_UNION_ALW [1xSwap, 50ms]",   cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 1.0,  50, 1.0),
        ("GLOBAL_UNION_ALW [1xSwap,300ms]",   cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 1.0, 300, 1.0),
        ("GLOBAL_UNION_ALW [1xSwap,500ms]",   cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 1.0, 500, 1.0),
        ("GLOBAL_UNION_ALW [2xHARSH,300ms]",  cb_union_alw, cs_union_alw, 5.0, 0.0,  150.0, 5.0, 1.0, 300, 2.0),
        ("GLOBAL_UNION_ALW [2%Comp,SwFree]",  cb_union_alw, cs_union_alw, 5.0, 0.02, 150.0, 5.0, 0.0, 150, 1.0),
    ]

    g_states = {
        j[0]: {
            "s": (0,0.0,0.0,0.0,0.0, 0,0.0,0.0,0.0,0.0, 1.0, 10000.0, 0, 0),
            "pk": 10000.0, "max_dd": 0.0, "max_pdd": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9, "tb": 0, "to": 0, "tt": 0, "pnls": []
        } for j in g_jobs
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
            for (jid, cb_a, cs_a, slv, rpct, fusd, rden, swm, lms, strs) in g_jobs:
                st = g_states[jid]
                m_cb = cb_a[os0 : os1 - 1][msk]; m_cs = cs_a[os0 : os1 - 1][msk]
                res = replay_single_global_1v1_month(
                    ts, bd, ak, m_ets, m_cb, m_cs, m_eat,
                    slv, rpct, fusd, rden, swm, lms, strs, *st["s"]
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

    log(f"Strict Global Pos<=2 Exact Millisecond Real-Tick Replay ({len(g_jobs)} jobs x 24 OOS mos) done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    rng = np.random.default_rng(2026)
    for (jid, *_) in g_jobs:
        st = g_states[jid]; me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); tdd = float(st["max_dd"]); rom = net / tdd if tdd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / max(1, st["cl"])
        pb = 100.0 * st["tb"] / max(1, st["tt"]); po = 100.0 * st["to"] / max(1, st["tt"])
        # 10,000-run Monte Carlo on closed-leg PnL sequence!
        all_p = np.concatenate(st["pnls"]) if st["pnls"] else np.zeros(1)
        mc_ppos = 0.0; mc_p95_dd = 0.0
        if len(all_p) > 20:
            idx_m = rng.integers(0, len(all_p), size=(10000, len(all_p)))
            paths = np.cumsum(all_p[idx_m], axis=1)
            mc_ppos = 100.0 * float((paths[:, -1] > 0).mean())
            pks = np.maximum.accumulate(np.hstack([np.zeros((10000, 1)), paths]), axis=1)[:, 1:]
            mc_p95_dd = float(np.percentile((pks - paths).max(axis=1), 95))
        out_json[jid] = {
            "net_eq": net, "tick_dd": tdd, "max_pct_dd": float(st["max_pdd"]), "romad": rom,
            "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr,
            "pct_both": pb, "pct_one": po, "min_fm": float(st["min_fm"]),
            "mc_p_pos": mc_ppos, "mc_p95_dd": mc_p95_dd, "m_eq": me.tolist()
        }
        log(f"  {jid:34s} | TrueEq=${net:+7.0f} | TickDD=${tdd:5.0f} ({st['max_pdd']:4.1f}%) | RoMaD={rom:4.2f} | M_PF={mpf:4.2f} | 25={m25} 26={m26} | Cl={st['cl']:3d} | Both={pb:4.1f}% One={po:4.1f}% | MC P(>0)={mc_ppos:4.1f}% p95DD=${mc_p95_dd:4.0f}")

    for jid in ["GLOBAL_UNION_ALW [1xSwap,150ms]", "GLOBAL_CONS_ALW  [1xSwap,150ms]"]:
        me = out_json[jid]["m_eq"]
        log(f"\n  Monthly True Equity ({jid}, STRICT MAX 1 BUY + 1 SELL ACCOUNT-WIDE!):")
        log("    2025 ($): " + " | ".join(f"{i+1:02d}:{me[i]:+5.0f}" for i in range(12)))
        log("    2026 ($): " + " | ".join(f"{i+1:02d}:{me[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r10_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r10_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=135)
    for jid, clr, ls in [
        ("GLOBAL_UNION_ALW [1xSwap,150ms]", "black", "-"),
        ("GLOBAL_UNION_ALW [1xSwFr,150ms]", "#1f77b4", "--"),
        ("GLOBAL_CONS_ALW  [1xSwap,150ms]", "#2ca02c", "-"),
        ("GLOBAL_UNION_ALW [2xHARSH,300ms]", "#d62728", ":"),
        ("GLOBAL_UNION_ALW [2%Comp,SwFree]", "#9467bd", "-"),
    ]:
        eqp = 10000.0 + np.cumsum([0.0] + out_json[jid]["m_eq"])
        ax.plot(range(len(eqp)), eqp, lw=2.2, color=clr, ls=ls, label=f"{jid} (${out_json[jid]['net_eq']:+.0f}, M_PF={out_json[jid]['m_pf']:.2f}, Both={out_json[jid]['pct_both']:.0f}%)")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.6, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 10: STRICT GLOBAL Pos<=2 (Max 1 Buy + Max 1 Sell Account-Wide!) — Real-Tick OOS (2025-2026)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r10_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 10 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
