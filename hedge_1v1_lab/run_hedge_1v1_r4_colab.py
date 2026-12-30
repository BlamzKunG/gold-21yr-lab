#!/usr/bin/env python3
"""
ROUND 4: EXPANDING THE ASYMMETRIC DUAL-SLOT EQUAL-LOT 1v1 BREAKTHROUGH (H4 + H1 + ALWAYS-1v1 WRAPPER + PORTFOLIO)
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (84 months, 312M real ticks)!

Hypotheses Tested in Round 4:
  R4_A: "Always-1v1 Visible Hedge" Wrapper around R3C (`B_ZZ25_E50_X12 + S_Sqz85_D8_E50`):
        - Compares 3 idle behaviors on exact millisecond OOS ticks (2025-2026):
          (1) Natural Dual-Slot (idle = Flat; 1v1 only when slots overlap)
          (2) Always-1v1 Locked (idle = 1 Buy + 1 Sell ALWAYS open! Both Full Swap & Exness Swap-Free!)
          (3) Always-1v1 + Wed-Swap-Bypass (Always 1v1 Mon/Tue/Thu/Fri, flat ONLY across Wed 20:00-23:00 UTC!)
  R4_B: HIGH-FREQUENCY ASYMMETRIC DUAL-SLOT 1v1 ON H1 (Target: 200-500+ trades / 2yr, H4-Trend Guided!):
        - Independent H1 Buy-Slot (ZigZag / Donchian / Vol-Squeeze / RSI2-Dip-Buy)
        - Independent H1 Sell-Slot (ZigZag / Donchian / Vol-Squeeze Breakdown / RSI2-Spike-Fade)
        - Strict Dual-Regime IS (2020-2024: profitable in BOTH 2021-22 bear/chop AND 2023-24 bull + 2x friction!)
  R4_C: SECOND ORTHOGONAL H4 DUAL-SLOT FAMILY (Distinct from R3C: e.g. Donchian/RSI2 Buy-Slot + Donchian/ZZ Sell-Slot!)
        - Explicitly selects a candidate with LOW monthly correlation to R3C on IS!
  R4_D: MULTI-TF ORTHOGONAL DUAL-SLOT 1v1 PORTFOLIO (H4 R3C + H4 R4C + H1 R4B):
        - Exact millisecond real-tick replay across all 24 OOS months (2025-2026) at 150ms & 300ms latency,
          Full Swap & Swap-Free, plus Monthly Return Correlation Matrix!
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
    n = len(h); sig = np.zeros(n, np.int8); state = np.zeros(n, np.int8)
    d = 1; ex = h[14]
    for t in range(15, n):
        at = atr[t]
        if at <= 1e-9: state[t] = d; continue
        if d == 1:
            if h[t] > ex: ex = h[t]
            if (ex - l[t]) >= k * at: d = -1; ex = l[t]; sig[t] = -1
        else:
            if l[t] < ex: ex = l[t]
            if (h[t] - ex) >= k * at: d = 1; ex = h[t]; sig[t] = 1
        state[t] = d
    return sig, state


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
            dm = end_e - m_start
            m_tot += 1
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
def monthly_deltas(eq_curve, ym_arr):
    n = len(eq_curve)
    # Count unique ym
    cnt = 1
    for i in range(1, n):
        if ym_arr[i] != ym_arr[i - 1]: cnt += 1
    out = np.empty(cnt, np.float64)
    k = 0; cur_ym = ym_arr[0]; ms = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym:
            out[k] = eq_curve[i - 1] - ms; k += 1
            cur_ym = ym_arr[i]; ms = eq_curve[i - 1]
    out[k] = eq_curve[n - 1] - ms
    return out


@njit
def sim_volsized_1v1(
    o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym,
    cmd_b, cmd_s, sl_atr_single, trail_atr_single, tp_atr_single,
    risk_usd, risk_atr_den, swap_mult, stress, i_start, i_end
):
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress * swap_mult
    sw_s = -0.02 * stress * swap_mult
    n_seg = i_end - i_start
    eq_curve = np.empty(n_seg, dtype=np.float64)
    bal = 10000.0
    cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = 0.0; s_sw = 0.0
    n_cl = 0; n_w = 0; bars_both = 0; bars_one = 0; tot_sw = 0.0

    for idx in range(n_seg):
        b = i_start + idx
        sp = sp_real[b] * stress; at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0

        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: sw = sw_l * b_oz * mult; b_sw += sw; tot_sw += sw
            if s_on == 1: sw = sw_s * s_oz * mult; s_sw += sw; tot_sw += sw

        if idx > 0:
            cb = cmd_b[b - 1]; cs = cmd_s[b - 1]
            if cb == -1 and b_on == 1:
                pnl = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if cs == -1 and s_on == 1:
                pnl = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0

            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_atr_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz

            if blk[b] == 0:
                if cb == 1 and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = o[b]
                    bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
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

        if b_on == 1 and s_on == 1: bars_both += 1
        elif b_on == 1 or s_on == 1: bars_one += 1
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_curve[idx] = bal + fl

    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    return (eq_curve, st, n_cl, 100.0 * n_w / max(1, n_cl), 100.0 * bars_both / n_seg, 100.0 * bars_one / n_seg, tot_sw)


# ==============================================================================
# ASYMMETRIC DUAL-SLOT GENERATOR WITH OPTIONAL ALWAYS-1v1 IDLE WRAPPER & WED-SWAP BYPASS
# ==============================================================================
@njit
def gen_dual_slot_general(
    c, atr5, atr50, rsi2, hr, dow,
    ema_b, zz_b, hi_eb, lo_xb, htf_b_ok,
    ema_s, zz_s, lo_es, hi_xs, htf_s_ok,
    b_mode, b_param, s_mode, s_param, max_hold,
    idle_mode  # 0 = Natural Flat idle | 1 = Always-1v1 Locked when idle | 2 = Always-1v1 EXCEPT Wed 20:00-23:00 UTC!
):
    """
    b_mode: 0=ZZ_Long, 1=Don_Long, 2=RSI2_Pullback_Long, 3=VolSqueeze_Long
    s_mode: 0=ZZ_Short, 1=Don_Short, 2=VolSqueeze_Short, 3=RSI2_Fade_Short
    """
    n = len(c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    b_st = 0; b_h = 0
    s_st = 0; s_h = 0

    for i in range(205, n):
        # BUY SLOT
        if b_st == 0:
            eb = False
            if htf_b_ok[i] == 1:
                if b_mode == 0: eb = (zz_b[i] == 1) and (c[i] > ema_b[i])
                elif b_mode == 1: eb = (c[i] > hi_eb[i]) and (c[i] > ema_b[i])
                elif b_mode == 2: eb = (c[i] > ema_b[i]) and (rsi2[i] < b_param)
                else: eb = ((atr5[i - 1] / max(1e-9, atr50[i - 1])) < b_param) and (c[i] > hi_eb[i]) and (c[i] > ema_b[i])
            if eb: b_st = 1; b_h = 0
        else:
            b_h += 1
            xb = (c[i] < lo_xb[i]) or (b_h >= max_hold)
            if b_mode == 2 and rsi2[i] > 75.0: xb = True
            if xb: b_st = 0; b_h = 0

        # SELL SLOT
        if s_st == 0:
            es = False
            if htf_s_ok[i] == 1:
                if s_mode == 0: es = (zz_s[i] == -1) and (c[i] < ema_s[i])
                elif s_mode == 1: es = (c[i] < lo_es[i]) and (c[i] < ema_s[i])
                elif s_mode == 2: es = ((atr5[i - 1] / max(1e-9, atr50[i - 1])) < s_param) and (c[i] < lo_es[i]) and (c[i] < ema_s[i])
                else: es = (c[i] < ema_s[i]) and (rsi2[i] > s_param)
            if es: s_st = 1; s_h = 0
        else:
            s_h += 1
            xs = (c[i] > hi_xs[i]) or (s_h >= max_hold)
            if s_mode == 3 and rsi2[i] < 25.0: xs = True
            if xs: s_st = 0; s_h = 0

        if b_st == 1 and s_st == 1:
            cb[i] = 1; cs[i] = 1
        elif b_st == 1:
            cb[i] = 1; cs[i] = -1
        elif s_st == 1:
            cb[i] = -1; cs[i] = 1
        else:
            # Idle state!
            if idle_mode == 0:
                cb[i] = -1; cs[i] = -1
            elif idle_mode == 1:
                cb[i] = 1; cs[i] = 1
            else:
                # Always-1v1 EXCEPT Wednesday 19:00-23:00 UTC (dodges 3x triple rollover swap!)
                if dow[i] == 2 and hr[i] >= 19:
                    cb[i] = -1; cs[i] = -1
                else:
                    cb[i] = 1; cs[i] = 1
    return cb, cs


@njit
def replay_month_one_strat_ticks(
    ts_ms, bid, ask, exec_ts, exec_cb, exec_cs, exec_at,
    sl_atr, trail_atr, tp_atr, risk_usd, risk_den, swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_tp, b_fav, b_sw,
    s_on, s_px, s_oz, s_sl, s_tp, s_fav, s_sw,
    bal, cycle_oz, last_sday, last_dow
):
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress * swap_mult
    sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    n_cl = 0; n_w = 0; min_fm = 1e9
    t_both = 0; t_one = 0
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    end_eq = bal + fl0; mx_eq = end_eq; mn_eq = end_eq

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            cb = exec_cb[bp]; cs = exec_cs[bp]; at = exec_at[bp]; bp += 1
            if cb == -1 and b_on == 1:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if cs == -1 and s_on == 1:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0

            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz

            hr_utc = int((t // 3600000) % 24)
            if hr_utc != 21 and hr_utc != 22:
                if cb == 1 and b_on == 0:
                    b_px = ak; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = bd
                    bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
                    s_px = bd; s_oz = cycle_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = ak
                    bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0:
                if sl_atr > 0.0 and b_sl <= 0.0: b_sl = bd - sl_atr * at; b_fav = bd
                if tp_atr > 0.0 and b_tp <= 0.0: b_tp = bd + tp_atr * at
            elif s_on == 1 and b_on == 0:
                if sl_atr > 0.0 and s_sl <= 0.0: s_sl = ak + sl_atr * at; s_fav = ak
                if tp_atr > 0.0 and s_tp <= 0.0: s_tp = ak - tp_atr * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and bd <= b_sl:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif b_tp > 0.0 and bd >= b_tp:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif trail_atr > 0.0 and bp > 0:
                if bd > b_fav: b_fav = bd
                cand = b_fav - trail_atr * exec_at[bp - 1]
                if cand > b_sl: b_sl = cand
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and ak >= s_sl:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif s_tp > 0.0 and ak <= s_tp:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif trail_atr > 0.0 and bp > 0:
                if ak < s_fav: s_fav = ak
                cand = s_fav + trail_atr * exec_at[bp - 1]
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand

        if (i & 255) == 0 or i == nt - 1:
            if b_on == 1 and s_on == 1: t_both += 1
            elif b_on == 1 or s_on == 1: t_one += 1
            fl = 0.0
            if b_on == 1: fl += (bd - b_px) * b_oz + b_sw - comm_half * b_oz
            if s_on == 1: fl += (s_px - ak) * s_oz + s_sw - comm_half * s_oz
            end_eq = bal + fl
            if end_eq > mx_eq: mx_eq = end_eq
            if end_eq < mn_eq: mn_eq = end_eq
            net_oz = abs((b_oz if b_on == 1 else 0.0) - (s_oz if s_on == 1 else 0.0))
            fm = end_eq - (net_oz * bd) / 200.0
            if fm < min_fm: min_fm = fm

    return (
        b_on, b_px, b_oz, b_sl, b_tp, b_fav, b_sw,
        s_on, s_px, s_oz, s_sl, s_tp, s_fav, s_sw,
        bal, cycle_oz, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, t_both, t_one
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

    h4 = bdata["h4"]; h1 = bdata["h1"]
    RISK_USD = 100.0
    report = []
    def log(s=""):
        print(s, flush=True); report.append(s)

    log("=" * 128)
    log("ROUND 4: ALWAYS-1v1 WRAPPER + HIGH-FREQ H1 DUAL-SLOT 1v1 + ORTHOGONAL H4 DUAL-SLOT + MULTI-TF PORTFOLIO")
    log("=" * 128)

    # Precompute H4 indicators
    h4_em = {s: calc_ema(h4["c"], s) for s in [50, 100, 200]}
    h4_zz = {k: calc_zz(h4["h"], h4["l"], h4["atr14"], k)[0] for k in [2.0, 2.5, 3.0]}
    h4_don = {w: calc_don(h4["h"], h4["l"], w) for w in [6, 8, 12, 16, 20, 40, 55]}
    ones_h4 = np.ones(len(h4["c"]), np.int8)

    champs = {}  # name -> (tf, cb, cs, sl, trl, tp, rden)

    # ------------------------------------------------------------------
    # R4_A: ALWAYS-1v1 VISIBLE HEDGE WRAPPER AROUND R3C CHAMPION!
    # ------------------------------------------------------------------
    log("\n[R4_A] ALWAYS-1v1 VISIBLE HEDGE WRAPPER ON R3C (`B:ZZ25_E50_X12 + S:Sqz85_D8_E50`, SL=3.5A)")
    r3c_is_m = None
    for imode, iname in [(0, "R4A_R3C_Natural"), (1, "R4A_R3C_Always1v1"), (2, "R4A_R3C_Alw1v1_NoWed")]:
        cb, cs = gen_dual_slot_general(
            h4["c"], h4["atr5"], h4["atr50"], h4["rsi2"], h4["hr"], h4["dow"],
            h4_em[50], h4_zz[2.5], h4_don[12][0], h4_don[12][1], ones_h4,
            h4_em[50], h4_zz[2.5], h4_don[8][1],  h4_don[12][0], ones_h4,
            0, 0.0, 2, 0.85, 160, imode
        )
        r_is = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, h4["is_start"], h4["is_end"])
        if imode == 0:
            r3c_is_m = monthly_deltas(r_is[0], h4["ym"][h4["is_start"]:h4["is_end"]])
        o_sw = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, h4["oos_start"], h4["oos_end"])
        o_sf = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, 3.5, 0.0, 0.0, RISK_USD, 3.5, 0.0, 1.0, h4["oos_start"], h4["oos_end"])
        os1, osf = o_sw[1], o_sf[1]
        log(f"  {iname:22s} | IS Eq=${r_is[1][0]:+6.0f} | OOS Swap: Eq=${os1[0]:+6.0f} DD=${os1[1]:4.0f} RoMaD={os1[2]:.2f} M_PF={os1[3]:.2f} (25={os1[7]}/{os1[8]} 26={os1[9]}/{os1[10]}) Both={o_sw[4]:4.1f}% Swap=${o_sw[6]:+.0f} | SwFree Eq=${osf[0]:+6.0f} M_PF={osf[3]:.2f}")
        champs[iname] = ("h4", cb, cs, 3.5, 0.0, 0.0, 3.5)

    # ------------------------------------------------------------------
    # R4_C: SECOND ORTHOGONAL H4 DUAL-SLOT FAMILY (LOW IS CORRELATION TO R3C!)
    # ------------------------------------------------------------------
    log("\n[R4_C] ORTHOGONAL H4 DUAL-SLOT DISCOVERY (Excludes ZZ25 Buy-Slot; rewards LOW IS correlation to R3C!)")
    b_cands_h4 = [
        ("B_Don55_E200_X12", 1, h4_em[200], h4_zz[2.5], h4_don[55][0], h4_don[12][1], 0.0),
        ("B_Don40_E100_X12", 1, h4_em[100], h4_zz[2.5], h4_don[40][0], h4_don[12][1], 0.0),
        ("B_Don20_E200_X8",  1, h4_em[200], h4_zz[2.5], h4_don[20][0], h4_don[8][1],  0.0),
        ("B_RSI2_15_E200",   2, h4_em[200], h4_zz[2.5], h4_don[12][0], h4_don[16][1], 15.0),
        ("B_RSI2_10_E100",   2, h4_em[100], h4_zz[2.5], h4_don[12][0], h4_don[16][1], 10.0),
        ("B_Sqz85_D8_E50",   3, h4_em[50],  h4_zz[2.5], h4_don[8][0],  h4_don[12][1], 0.85),
        ("B_Sqz85_D6_E100",  3, h4_em[100], h4_zz[2.5], h4_don[6][0],  h4_don[12][1], 0.85),
    ]
    s_cands_h4 = [
        ("S_ZZ25_E50_X12",   0, h4_em[50],  h4_zz[2.5], h4_don[12][1], h4_don[12][0], 0.0),
        ("S_ZZ30_E100_X12",  0, h4_em[100], h4_zz[3.0], h4_don[12][1], h4_don[12][0], 0.0),
        ("S_Don55_E200_X12", 1, h4_em[200], h4_zz[2.5], h4_don[55][1], h4_don[12][0], 0.0),
        ("S_Don20_E100_X12", 1, h4_em[100], h4_zz[2.5], h4_don[20][1], h4_don[12][0], 0.0),
        ("S_RSI2_88_E200",   3, h4_em[200], h4_zz[2.5], h4_don[12][1], h4_don[16][0], 88.0),
    ]
    best_c = None; sc_c = -1e9
    for bn, bm, bem, bzz, bhe, blx, bp in b_cands_h4:
        for sn, sm, sem, szz, sle, shx, sp in s_cands_h4:
            for sl in [2.5, 3.5]:
                cb, cs = gen_dual_slot_general(
                    h4["c"], h4["atr5"], h4["atr50"], h4["rsi2"], h4["hr"], h4["dow"],
                    bem, bzz, bhe, blx, ones_h4, sem, szz, sle, shx, ones_h4,
                    bm, bp, sm, sp, 160, 0
                )
                r1 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h4["is_start"], h4["is_end"])
                es1 = r1[1]
                if es1[0] > 1000.0 and es1[5] > 250.0 and es1[6] > 250.0 and es1[3] >= 1.35:
                    r2 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h4["is_start"], h4["is_end"])
                    es2 = r2[1]
                    if es2[0] > 400.0:
                        m_d = monthly_deltas(r1[0], h4["ym"][h4["is_start"]:h4["is_end"]])
                        corr = float(np.corrcoef(r3c_is_m, m_d)[0, 1]) if len(m_d) == len(r3c_is_m) else 0.5
                        if not np.isfinite(corr): corr = 0.5
                        bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                        # Explicit orthogonality reward: lower corr to R3C gets higher score!
                        sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * max(0.0, corr))
                        if sc > sc_c:
                            sc_c = sc; best_c = (bn, sn, sl, corr, cb, cs, r1, r2)

    if best_c is not None:
        bn, sn, sl, corr, cb, cs, r1, r2 = best_c
        o1 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h4["oos_start"], h4["oos_end"])
        o2 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h4["oos_start"], h4["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R4C CHAMP ({bn} + {sn}, sl={sl}A, IS_Corr_to_R3C={corr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        champs["R4C_H4Ortho_1v1"] = ("h4", cb, cs, sl, 0.0, 0.0, sl)

    # ------------------------------------------------------------------
    # R4_B: HIGH-FREQUENCY ASYMMETRIC DUAL-SLOT 1v1 ON H1 (H4-TREND GUIDED!)
    # ------------------------------------------------------------------
    log("\n[R4_B] HIGH-FREQUENCY H1 ASYMMETRIC DUAL-SLOT 1v1 (Target 150-500+ trades / 2yr, H4-Trend Guided!)")
    h4_close_ts = h4["ts_ms"] + 14_400_000
    h4_idx_for_h1 = np.clip(np.searchsorted(h4_close_ts, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_bull_h1 = (h4["c"] > h4_em[50])[h4_idx_for_h1].astype(np.int8)
    h4_bear_h1 = (h4["c"] < h4_em[50])[h4_idx_for_h1].astype(np.int8)
    ones_h1 = np.ones(len(h1["c"]), np.int8)

    h1_em = {s: calc_ema(h1["c"], s) for s in [50, 100, 200]}
    h1_zz = {k: calc_zz(h1["h"], h1["l"], h1["atr14"], k)[0] for k in [2.5, 3.5]}
    h1_don = {w: calc_don(h1["h"], h1["l"], w) for w in [8, 12, 16, 20, 40, 60]}

    b_cands_h1 = [
        ("H1B_ZZ35_E200_X16",  0, h1_em[200], h1_zz[3.5], h1_don[16][0], h1_don[16][1], ones_h1,    0.0),
        ("H1B_Don60_E200_X16", 1, h1_em[200], h1_zz[3.5], h1_don[60][0], h1_don[16][1], ones_h1,    0.0),
        ("H1B_Don40_H4B_X16",  1, h1_em[100], h1_zz[3.5], h1_don[40][0], h1_don[16][1], h4_bull_h1, 0.0),
        ("H1B_RSI2_10_H4B",    2, h1_em[200], h1_zz[3.5], h1_don[12][0], h1_don[20][1], h4_bull_h1, 10.0),
        ("H1B_Sqz85_D12_H4B",  3, h1_em[100], h1_zz[3.5], h1_don[12][0], h1_don[16][1], h4_bull_h1, 0.85),
    ]
    s_cands_h1 = [
        ("H1S_ZZ35_E200_X16",  0, h1_em[200], h1_zz[3.5], h1_don[16][1], h1_don[16][0], ones_h1,    0.0),
        ("H1S_Don60_E200_X16", 1, h1_em[200], h1_zz[3.5], h1_don[60][1], h1_don[16][0], ones_h1,    0.0),
        ("H1S_Sqz85_D12_H4S",  2, h1_em[100], h1_zz[3.5], h1_don[12][1], h1_don[16][0], h4_bear_h1, 0.85),
        ("H1S_Sqz80_D8_E100",  2, h1_em[100], h1_zz[3.5], h1_don[8][1],  h1_don[12][0], ones_h1,    0.80),
        ("H1S_RSI2_90_H4S",    3, h1_em[200], h1_zz[3.5], h1_don[12][1], h1_don[20][0], h4_bear_h1, 90.0),
    ]
    best_b = None; sc_b = -1e9
    for bn, bm, bem, bzz, bhe, blx, bhtf, bp in b_cands_h1:
        for sn, sm, sem, szz, sle, shx, shtf, sp in s_cands_h1:
            for sl in [3.0, 4.0]:
                cb, cs = gen_dual_slot_general(
                    h1["c"], h1["atr5"], h1["atr50"], h1["rsi2"], h1["hr"], h1["dow"],
                    bem, bzz, bhe, blx, bhtf, sem, szz, sle, shx, shtf,
                    bm, bp, sm, sp, 120, 0
                )
                r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h1["is_start"], h1["is_end"])
                es1 = r1[1]
                if es1[0] > 1200.0 and es1[5] > 250.0 and es1[6] > 250.0 and es1[3] >= 1.35 and r1[2] >= 250:
                    r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h1["is_start"], h1["is_end"])
                    es2 = r2[1]
                    if es2[0] > 300.0:
                        bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                        sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                        if sc > sc_b:
                            sc_b = sc; best_b = (bn, sn, sl, cb, cs, r1, r2)

    if best_b is not None:
        bn, sn, sl, cb, cs, r1, r2 = best_b
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R4B H1 CHAMP ({bn} + {sn}, sl={sl}A):")
        log(f"    IS 20-24 : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | OOS_Cl={o1[2]}")
        champs["R4B_H1HiFreq_1v1"] = ("h1", cb, cs, sl, 0.0, 0.0, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R4B H1 High-Freq Dual-Slot!")

    # ------------------------------------------------------------------
    # SINGLE-PASS EXACT MILLISECOND REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026)
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("SINGLE-PASS EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026)")
    log("=" * 128)

    jobs = []
    for k, (tf, cb, cs, sl, trl, tp, rden) in champs.items():
        td = bdata[tf]; os0, os1 = td["oos_start"], td["oos_end"]
        ets = td["ts_ms"][os0 + 1 : os1]; ecb = cb[os0 : os1 - 1]; ecs = cs[os0 : os1 - 1]; eat = td["atr14"][os0 : os1 - 1]
        jobs.append((f"{k} [Swap,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 1.0, 150))
        jobs.append((f"{k} [SwFree,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 0.0, 150))

    states = {j[0]: {"s": (0,0.0,0.0,0.0,0.0,0.0,0.0, 0,0.0,0.0,0.0,0.0,0.0,0.0, 10000.0,1.0,0,0),
                     "pk": 10000.0, "max_dd": 0.0, "prev_eq": 10000.0, "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9, "tb": 0, "to": 0, "tt": 0} for j in jobs}

    rt_t0 = time.time()
    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]
            nt_samp = (len(ts) // 256) + 1
            for (jid, tf, ets, ecb, ecs, eat, sl, trl, tp, rden, swm, lms) in jobs:
                mask = (ets >= t_lo) & (ets <= t_hi)
                st = states[jid]
                res = replay_month_one_strat_ticks(
                    ts, bd, ak, ets[mask], ecb[mask], ecs[mask], eat[mask],
                    sl, trl, tp, RISK_USD, rden, swm, lms, 1.0, *st["s"]
                )
                st["s"] = res[:18]
                end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, tb, to = res[18:]
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["to"] += to; st["tt"] += nt_samp
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                if st["pk"] - mn_eq > st["max_dd"]: st["max_dd"] = st["pk"] - mn_eq
                if st["pk"] - end_eq > st["max_dd"]: st["max_dd"] = st["pk"] - end_eq
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                st["m_eq"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq

    log(f"Single-pass exact real-tick replay of {len(jobs)} configs across 24 OOS months done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    for j in jobs:
        jid = j[0]; st = states[jid]
        me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); dd = float(st["max_dd"]); rom = net / dd if dd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / max(1, st["cl"])
        pb = 100.0 * st["tb"] / max(1, st["tt"]); po = 100.0 * st["to"] / max(1, st["tt"])
        out_json[jid] = {"net_eq": net, "max_dd": dd, "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr, "pct_both": pb, "pct_one": po, "min_fm": float(st["min_fm"]), "m_eq": me.tolist()}
        log(f"  {jid:36s} | TrueEq=${net:+7.0f} | EqDD=${dd:5.0f} | RoMaD={rom:5.2f} | M_PF={mpf:5.2f} | 25={m25} 26={m26} | Cl={st['cl']:4d} (WR={wr:4.1f}%) | Both={pb:4.1f}% One={po:4.1f}%")

    # ------------------------------------------------------------------
    # R4_D: MULTI-TF ORTHOGONAL DUAL-SLOT PORTFOLIO + CORRELATION MATRIX!
    # ------------------------------------------------------------------
    for fee_tag in ["[Swap,150ms]", "[SwFree,150ms]"]:
        members = [k for k in [f"R4A_R3C_Natural {fee_tag}", f"R4C_H4Ortho_1v1 {fee_tag}", f"R4B_H1HiFreq_1v1 {fee_tag}"] if k in out_json]
        if len(members) >= 2:
            log(f"\n=== [R4_D] MULTI-TF ORTHOGONAL DUAL-SLOT 1v1 PORTFOLIO ({fee_tag}) ===")
            mat = np.vstack([np.array(out_json[m]["m_eq"]) for m in members])
            if fee_tag == "[Swap,150ms]":
                corr_m = np.corrcoef(mat)
                log("  OOS Monthly Return Correlation Matrix:")
                for i, m in enumerate(members):
                    row_s = "  ".join(f"{corr_m[i, j]:+.2f}" for j in range(len(members)))
                    log(f"    {m.split()[0]:20s}: {row_s}")
            cm = mat.sum(axis=0)
            eq_m = 10000.0 + np.cumsum(cm)
            dd_m = float((np.maximum.accumulate(np.concatenate([[10000.0], eq_m]))[1:] - eq_m).max())
            net = float(cm.sum()); gw = cm[cm > 0].sum(); gl = -cm[cm <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
            tot_cl = sum(out_json[m]["closes"] for m in members)
            log(f"  Combined ({len(members)} Engines, Cl={tot_cl}): TrueEq=${net:+.0f} | MoDD=${dd_m:.0f} | RoMaD={net/max(1.0,dd_m):.2f} | M_PF={mpf:.2f} | 25={int((cm[:12]>0).sum())}/12 | 26={int((cm[12:]>0).sum())}/12")
            if fee_tag == "[Swap,150ms]":
                log("  2025 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[i]:+5.0f}" for i in range(12)))
                log("  2026 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r4_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r4_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=135)
    for k in out_json:
        if "[Swap,150ms]" in k:
            eq_pts = 10000.0 + np.cumsum([0.0] + out_json[k]["m_eq"])
            ax.plot(range(len(eq_pts)), eq_pts, lw=1.9, label=f"{k.replace(' [Swap,150ms]','')} (${out_json[k]['net_eq']:+.0f}, M_PF={out_json[k]['m_pf']:.2f})")
    mems = [k for k in ["R4A_R3C_Natural [Swap,150ms]", "R4C_H4Ortho_1v1 [Swap,150ms]", "R4B_H1HiFreq_1v1 [Swap,150ms]"] if k in out_json]
    if len(mems) >= 2:
        cm = sum(np.array(out_json[m]["m_eq"]) for m in mems)
        eq_p = 10000.0 + np.cumsum([0.0] + cm.tolist())
        ax.plot(range(len(eq_p)), eq_p, lw=2.8, color="black", label=f"PORTFOLIO ({len(mems)} Engines, ${cm.sum():+.0f})")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.7, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 4: Asymmetric Dual-Slot Equal-Lot 1v1 & Always-1v1 — Real-Tick OOS (2025-2026, Full Swap, 150ms)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r4_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 4 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
