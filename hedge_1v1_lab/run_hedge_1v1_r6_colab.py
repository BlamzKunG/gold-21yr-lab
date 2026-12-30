#!/usr/bin/env python3
"""
ROUND 6: PROVEN NON-FADE ORTHOGONAL GOLD EDGES IN EQUAL-LOT 1v1 ARCHITECTURE
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (84 months, 312M real ticks)!

Round 5 falsified counter-trend fading on XAUUSD (0/3). Round 6 builds 4 genuinely DIFFERENT, proven-physics
non-fade Equal-Lot 1v1 engines designed for LOW correlation to R3C (H4 Trend ZigZag/Squeeze):

  R6_A: PULLBACK-WITH-TREND CONTINUATION 1v1 (H4 & H1 — Macro-Trend Aligned RSI2 / BB Dip-Buy & Rally-Sell!)
        -> Buy-Slot: ONLY in Macro Bull (Close > EMA100/200) when RSI2 < r_thr (sharp dip!) -> fast exit RSI2 > ex_r or TP!
        -> Sell-Slot: ONLY in Macro Bear (Close < EMA100/200) when RSI2 > 100-r_thr (sharp bounce!) -> fast exit RSI2 < 100-ex_r or TP!
  R6_B: POST-ROLLOVER ASIAN-DRIFT & SESSION-FLOW 1v1 (H1 — Zero Overnight Swap, 21-Yr Edge Atlas S14!)
        -> 23:00 UTC -> 05:00/06:00 UTC (AFTER 21-22 UTC rollover -> ZERO swap & ZERO rollover spread spike!):
           Buy-Slot harvests Gold's 4/4-era Asia Drift (+1.18bps @ 05:00 UTC);
           Sell-Slot harvests 06:00-12:00 UTC London-AM Negative Drift when macro/H1 trend is Bearish!
  R6_C: H1 IMPULSE-BAR CONTINUATION 1v1 (H1 — 21-Yr Edge Atlas S07, Fast 4-12h Hold!)
        -> Buy-Slot: Strong bullish impulse bar ((C-O)/ATR >= k_imp, close in top 25% of bar) -> ride 4-12h with SL/TP!
        -> Sell-Slot: Strong bearish impulse bar ((O-C)/ATR >= k_imp, close in bottom 25% of bar) -> ride 4-12h with SL/TP!
  R6_D: FIXED-TP / CHANDELIER-TRAIL ASYMMETRIC DUAL-SLOT 1v1 (H4 — Locks Gains Inside Chop Boxes!)
        -> Tests Buy-Slot + Sell-Slot with Fixed TP (2.5-5.0 ATR) OR ATR Trailing Stop (2.0-3.0 ATR) instead of Depth-12!
  R6_E: TRUE ORTHOGONAL MULTI-EDGE 1v1 PORTFOLIO (R3C + All R6 Survivors)
        -> Exact Single-Pass Millisecond Real-Tick Verification (2025-2026, 150ms, Full Swap & Swap-Free) + Correlation Matrix!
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
    n = len(eq_curve); cnt = 1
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
    bal = 10000.0; cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = 0.0; s_sw = 0.0
    n_cl = 0; n_w = 0; tot_sw = 0.0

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

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_curve[idx] = bal + fl

    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    return (eq_curve, st, n_cl, 100.0 * n_w / max(1, n_cl), tot_sw)


# ==============================================================================
# R6_A..R6_D GENERATORS
# ==============================================================================
@njit
def gen_r6a_pullback_with_trend(c, rsi2, ema, htf_bull, htf_bear, r_thr, ex_r, max_hold):
    """R6_A: Pullback-WITH-Trend RSI2 Continuation 1v1 (Buys dips in bull, sells rallies in bear!)."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            if htf_bull[i] == 1 and c[i] > ema[i] and rsi2[i] <= r_thr:
                bs = 1; bh = 0
        else:
            bh += 1
            if (ex_r > 0.0 and rsi2[i] >= ex_r) or bh >= max_hold:
                bs = 0; bh = 0
        if ss == 0:
            if htf_bear[i] == 1 and c[i] < ema[i] and rsi2[i] >= (100.0 - r_thr):
                ss = 1; sh = 0
        else:
            sh += 1
            if (ex_r > 0.0 and rsi2[i] <= (100.0 - ex_r)) or sh >= max_hold:
                ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r6b_asia_drift_session(c, ema, hr, dow, asia_start, asia_end, lon_short, fri_long, trend_mode):
    """
    R6_B: Post-Rollover Asian Drift (23:00 -> 05:00/06:00 UTC, ZERO Swap!) + Optional London-AM Short / Friday Long.
      trend_mode: 0=unconditional, 1=EMA aligned, 2=Asia unconditional + London Short only when Bearish!
    """
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    for i in range(210, n):
        hh = hr[i]; dw = dow[i]
        in_asia = (hh >= asia_start) or (hh < asia_end)
        # Skip rollover 21-22 UTC strictly
        if hh == 21 or hh == 22:
            cb[i] = -1; cs[i] = -1; continue
        want = 0
        if in_asia and hh != 21 and hh != 22:
            if trend_mode == 0 or trend_mode == 2 or c[i] > ema[i]:
                want = 1
        elif lon_short == 1 and (hh >= 6 and hh <= 10) and dw != 4:
            if trend_mode == 0 or c[i] < ema[i]:
                want = -1
        elif fri_long == 1 and dw == 4 and (hh >= 12 and hh <= 19):
            if trend_mode == 0 or c[i] > ema[i]:
                want = 1
        cb[i] = 1 if want == 1 else -1
        cs[i] = 1 if want == -1 else -1
    return cb, cs


@njit
def gen_r6c_impulse_follow(o, h, l, c, atr, ema, k_imp, close_pos_thr, use_ema, hold_bars):
    """R6_C: H1 Impulse-Bar Continuation 1v1 (21-Yr Edge Atlas S07 — fast 4-12h burst harvest!)."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        at = max(1e-6, atr[i])
        rng = max(1e-6, h[i] - l[i])
        body = (c[i] - o[i]) / at
        if bs == 0:
            up_ok = (body >= k_imp) and ((h[i] - c[i]) / rng <= close_pos_thr) and (use_ema == 0 or c[i] > ema[i])
            if up_ok: bs = 1; bh = 0
        else:
            bh += 1
            if bh >= hold_bars: bs = 0; bh = 0
        if ss == 0:
            dn_ok = (-body >= k_imp) and ((c[i] - l[i]) / rng <= close_pos_thr) and (use_ema == 0 or c[i] < ema[i])
            if dn_ok: ss = 1; sh = 0
        else:
            sh += 1
            if sh >= hold_bars: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r6d_tp_trail_dualslot(c, atr5, atr50, ema_b, ema_s, zz, hi_b, lo_s, b_mode, s_mode, comp_thr, max_hold):
    """
    R6_D: Fixed-TP / Chandelier-Trail Dual-Slot 1v1 (exits strictly by TP / Trail / SL in simulator, NOT Depth-12!).
      b_mode: 0=ZZ_Long, 1=Don_Long, 2=VolSqz_Long
      s_mode: 0=ZZ_Short, 1=Don_Short, 2=VolSqz_Short
    """
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            eb = False
            if b_mode == 0: eb = (zz[i] == 1) and (c[i] > ema_b[i])
            elif b_mode == 1: eb = (c[i] > hi_b[i]) and (c[i] > ema_b[i])
            else: eb = ((atr5[i - 1] / max(1e-9, atr50[i - 1])) < comp_thr) and (c[i] > hi_b[i]) and (c[i] > ema_b[i])
            if eb: bs = 1; bh = 0
        else:
            bh += 1
            if bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            es = False
            if s_mode == 0: es = (zz[i] == -1) and (c[i] < ema_s[i])
            elif s_mode == 1: es = (c[i] < lo_s[i]) and (c[i] < ema_s[i])
            else: es = ((atr5[i - 1] / max(1e-9, atr50[i - 1])) < comp_thr) and (c[i] < lo_s[i]) and (c[i] < ema_s[i])
            if es: ss = 1; sh = 0
        else:
            sh += 1
            if sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r3c(c, atr5, atr50, ema50, zz25, lo8, hi12, lo12):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(205, n):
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
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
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
        bal, cycle_oz, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm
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
    log("ROUND 6: PROVEN NON-FADE ORTHOGONAL GOLD EDGES (PULLBACK-WITH-TREND + ASIAN DRIFT + H1 IMPULSE + FIXED-TP/TRAIL DUAL-SLOT)")
    log("=" * 128)

    h4_em = {s: calc_ema(h4["c"], s) for s in [50, 100, 200]}
    h1_em = {s: calc_ema(h1["c"], s) for s in [50, 100, 200]}
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_don = {w: calc_don(h4["h"], h4["l"], w) for w in [6, 8, 12, 20, 40]}
    ones_h4 = np.ones(len(h4["c"]), np.int8); ones_h1 = np.ones(len(h1["c"]), np.int8)

    # R3C Anchor IS monthly series
    cb_r3c, cs_r3c = gen_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em[50], h4_zz25, h4_don[8][1], h4_don[12][0], h4_don[12][1])
    r3c_is = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_r3c, cs_r3c, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, h4["is_start"], h4["is_end"])
    r3c_is_m = monthly_deltas(r3c_is[0], h4["ym"][h4["is_start"]:h4["is_end"]])

    def is_corr(eq_arr, ym_arr):
        md = monthly_deltas(eq_arr, ym_arr); ml = min(len(md), len(r3c_is_m))
        if ml < 12: return 0.5
        cv = float(np.corrcoef(r3c_is_m[-ml:], md[-ml:])[0, 1])
        return cv if np.isfinite(cv) else 0.5

    h4_close_ts = h4["ts_ms"] + 14_400_000
    h4_idx_h1 = np.clip(np.searchsorted(h4_close_ts, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_bull_h1 = (h4["c"] > h4_em[100])[h4_idx_h1].astype(np.int8)
    h4_bear_h1 = (h4["c"] < h4_em[100])[h4_idx_h1].astype(np.int8)

    champs = {"R3C_Trend_1v1": ("h4", cb_r3c, cs_r3c, 3.5, 0.0, 0.0, 3.5)}

    # ------------------------------------------------------------------
    # R6_A: PULLBACK-WITH-TREND RSI2 CONTINUATION 1v1 (H4 & H1!)
    # ------------------------------------------------------------------
    log("\n[R6_A] PULLBACK-WITH-TREND RSI2 CONTINUATION 1v1 (Buys dips in bull / Sells rallies in bear!)")
    best_a = None; sc_a = -1e9
    for tf in ["h4", "h1"]:
        td = bdata[tf]
        ema_map = h4_em if tf == "h4" else h1_em
        hb = ones_h4 if tf == "h4" else h4_bull_h1
        hs = ones_h4 if tf == "h4" else h4_bear_h1
        for em_s in [50, 100, 200]:
            for rt in [5.0, 10.0, 15.0, 20.0]:
                for exr in [65.0, 75.0, 85.0, 0.0]:
                    cb, cs = gen_r6a_pullback_with_trend(td["c"], td["rsi2"], ema_map[em_s], hb, hs, rt, exr, 40)
                    for sl, tp in [(2.0, 3.0), (2.5, 4.0), (3.0, 0.0), (3.5, 4.5)]:
                        if exr == 0.0 and tp == 0.0: continue
                        r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                        es1 = r1[1]
                        if es1[0] > 600.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.25 and r1[2] >= 60:
                            r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                            es2 = r2[1]
                            if es2[0] > 150.0:
                                cr = is_corr(r1[0], td["ym"][td["is_start"]:td["is_end"]])
                                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * cr)
                                if sc > sc_a:
                                    sc_a = sc; best_a = (tf, em_s, rt, exr, sl, tp, cr, cb, cs, r1, r2)
    if best_a is not None:
        tf, em_s, rt, exr, sl, tp, cr, cb, cs, r1, r2 = best_a
        td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R6A CHAMP ({tf} EMA{em_s} RSI2<={rt} ex={exr} sl={sl} tp={tp} IS_Corr={cr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        champs["R6A_Pullback_1v1"] = (tf, cb, cs, sl, 0.0, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R6_A Pullback-With-Trend!")

    # ------------------------------------------------------------------
    # R6_B: POST-ROLLOVER ASIAN DRIFT (23:00 -> 05:00/06:00 UTC, ZERO SWAP!)
    # ------------------------------------------------------------------
    log("\n[R6_B] POST-ROLLOVER ASIAN DRIFT & SESSION-FLOW 1v1 (H1 — 23:00 -> 06:00 UTC, ZERO OVERNIGHT SWAP!)")
    best_b = None; sc_b = -1e9
    for as_s in [23, 0]:
        for as_e in [5, 6, 7]:
            for ls_on in [0, 1]:
                for fl_on in [0, 1]:
                    for tm in [0, 1, 2]:
                        for em_s in [50, 200]:
                            cb, cs = gen_r6b_asia_drift_session(h1["c"], h1_em[em_s], h1["hr"], h1["dow"], as_s, as_e, ls_on, fl_on, tm)
                            for sl in [2.5, 4.0]:
                                r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h1["is_start"], h1["is_end"])
                                es1 = r1[1]
                                if es1[0] > 600.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.25:
                                    r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h1["is_start"], h1["is_end"])
                                    es2 = r2[1]
                                    if es2[0] > 150.0:
                                        cr = is_corr(r1[0], h1["ym"][h1["is_start"]:h1["is_end"]])
                                        bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                        sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * cr)
                                        if sc > sc_b:
                                            sc_b = sc; best_b = (as_s, as_e, ls_on, fl_on, tm, em_s, sl, cr, cb, cs, r1, r2)
    if best_b is not None:
        as_s, as_e, ls_on, fl_on, tm, em_s, sl, cr, cb, cs, r1, r2 = best_b
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R6B CHAMP (asia={as_s}->{as_e} lonSh={ls_on} fri={fl_on} tm={tm} ema={em_s} sl={sl} IS_Corr={cr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]} Swap=${o1[4]:+.0f}")
        champs["R6B_AsiaDrift_1v1"] = ("h1", cb, cs, sl, 0.0, 0.0, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R6_B Asian Drift!")

    # ------------------------------------------------------------------
    # R6_C: H1 IMPULSE-BAR CONTINUATION 1v1 (21-Yr Edge Atlas S07!)
    # ------------------------------------------------------------------
    log("\n[R6_C] H1 IMPULSE-BAR CONTINUATION 1v1 (Fast 4-12h Momentum Burst Harvest!)")
    best_c = None; sc_c = -1e9
    for k_imp in [1.2, 1.6, 2.0]:
        for cpos in [0.25, 0.35]:
            for uem in [0, 1]:
                for hb in [6, 12, 24]:
                    cb, cs = gen_r6c_impulse_follow(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1_em[100], k_imp, cpos, uem, hb)
                    for sl, trl, tp in [(2.0, 0.0, 3.0), (2.5, 0.0, 4.0), (2.0, 1.8, 0.0), (2.5, 0.0, 0.0)]:
                        r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, h1["is_start"], h1["is_end"])
                        es1 = r1[1]
                        if es1[0] > 600.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.25 and r1[2] >= 100:
                            r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, h1["is_start"], h1["is_end"])
                            es2 = r2[1]
                            if es2[0] > 150.0:
                                cr = is_corr(r1[0], h1["ym"][h1["is_start"]:h1["is_end"]])
                                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * cr)
                                if sc > sc_c:
                                    sc_c = sc; best_c = (k_imp, cpos, uem, hb, sl, trl, tp, cr, cb, cs, r1, r2)
    if best_c is not None:
        k_imp, cpos, uem, hb, sl, trl, tp, cr, cb, cs, r1, r2 = best_c
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R6C CHAMP (k={k_imp} cpos={cpos} ema={uem} hold={hb}h sl={sl} trl={trl} tp={tp} IS_Corr={cr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        champs["R6C_Impulse_1v1"] = ("h1", cb, cs, sl, trl, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R6_C H1 Impulse Continuation!")

    # ------------------------------------------------------------------
    # R6_D: FIXED-TP / CHANDELIER-TRAIL ASYMMETRIC DUAL-SLOT 1v1 (H4!)
    # ------------------------------------------------------------------
    log("\n[R6_D] FIXED-TP / CHANDELIER-TRAIL ASYMMETRIC DUAL-SLOT 1v1 (H4 — Harvests Gains Inside Chop Boxes!)")
    best_d = None; sc_d = -1e9
    for bm in [0, 1, 2]:
        for sm in [0, 1, 2]:
            for em_s in [50, 100]:
                hi_b = h4_don[20][0] if bm == 1 else h4_don[8][0]
                lo_s = h4_don[20][1] if sm == 1 else h4_don[8][1]
                cb, cs = gen_r6d_tp_trail_dualslot(h4["c"], h4["atr5"], h4["atr50"], h4_em[em_s], h4_em[em_s], h4_zz25, hi_b, lo_s, bm, sm, 0.85, 80)
                for sl, trl, tp in [(2.5, 0.0, 3.5), (3.0, 0.0, 4.5), (2.5, 2.2, 0.0), (3.0, 2.8, 0.0)]:
                    r1 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, h4["is_start"], h4["is_end"])
                    es1 = r1[1]
                    if es1[0] > 800.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.35 and r1[2] >= 60:
                        r2 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, h4["is_start"], h4["is_end"])
                        es2 = r2[1]
                        if es2[0] > 300.0:
                            cr = is_corr(r1[0], h4["ym"][h4["is_start"]:h4["is_end"]])
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * cr)
                            if sc > sc_d:
                                sc_d = sc; best_d = (bm, sm, em_s, sl, trl, tp, cr, cb, cs, r1, r2)
    if best_d is not None:
        bm, sm, em_s, sl, trl, tp, cr, cb, cs, r1, r2 = best_d
        o1 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, h4["oos_start"], h4["oos_end"])
        o2 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, h4["oos_start"], h4["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        mn = ["ZZ25", "Don20", "Sqz85"]
        log(f"  R6D CHAMP (B:{mn[bm]} + S:{mn[sm]} EMA{em_s} sl={sl} trl={trl} tp={tp} IS_Corr={cr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        champs["R6D_TpTrail_1v1"] = ("h4", cb, cs, sl, trl, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R6_D Fixed-TP/Trail Dual-Slot!")

    # ------------------------------------------------------------------
    # SINGLE-PASS EXACT MILLISECOND REAL-TICK OOS VERIFICATION (2025-2026)
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("SINGLE-PASS EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026, 150ms)")
    log("=" * 128)

    jobs = []
    for k, (tf, cb, cs, sl, trl, tp, rden) in champs.items():
        td = bdata[tf]; os0, os1 = td["oos_start"], td["oos_end"]
        ets = td["ts_ms"][os0 + 1 : os1]; ecb = cb[os0 : os1 - 1]; ecs = cs[os0 : os1 - 1]; eat = td["atr14"][os0 : os1 - 1]
        jobs.append((f"{k} [Swap,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 1.0, 150))
        jobs.append((f"{k} [SwFree,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 0.0, 150))

    states = {j[0]: {"s": (0,0.0,0.0,0.0,0.0,0.0,0.0, 0,0.0,0.0,0.0,0.0,0.0,0.0, 10000.0,1.0,0,0),
                     "pk": 10000.0, "max_dd": 0.0, "prev_eq": 10000.0, "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9} for j in jobs}

    rt_t0 = time.time()
    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]
            for (jid, tf, ets, ecb, ecs, eat, sl, trl, tp, rden, swm, lms) in jobs:
                mask = (ets >= t_lo) & (ets <= t_hi)
                st = states[jid]
                res = replay_month_one_strat_ticks(
                    ts, bd, ak, ets[mask], ecb[mask], ecs[mask], eat[mask],
                    sl, trl, tp, RISK_USD, rden, swm, lms, 1.0, *st["s"]
                )
                st["s"] = res[:18]
                end_eq, mx_eq, mn_eq, n_cl, n_w, mfm = res[18:]
                st["cl"] += n_cl; st["w"] += n_w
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
        out_json[jid] = {"net_eq": net, "max_dd": dd, "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr, "min_fm": float(st["min_fm"]), "m_eq": me.tolist()}
        log(f"  {jid:36s} | TrueEq=${net:+7.0f} | EqDD=${dd:5.0f} | RoMaD={rom:5.2f} | M_PF={mpf:5.2f} | 25={m25} 26={m26} | Cl={st['cl']:4d} (WR={wr:4.1f}%) | MinFM=${st['min_fm']:6.0f}")

    # R6_E: TRUE ORTHOGONAL MULTI-EDGE PORTFOLIO!
    for ftag in ["[Swap,150ms]", "[SwFree,150ms]"]:
        mems = [f"{k} {ftag}" for k in champs.keys()]
        if len(mems) >= 2:
            log(f"\n=== [R6_E] ORTHOGONAL MULTI-EDGE 1v1 PORTFOLIO ({ftag}) ===")
            mat = np.vstack([np.array(out_json[m]["m_eq"]) for m in mems])
            if ftag == "[Swap,150ms]":
                cm_corr = np.corrcoef(mat)
                log("  OOS Monthly Return Correlation Matrix:")
                for i, m in enumerate(mems):
                    log(f"    {m.split()[0]:20s}: " + "  ".join(f"{cm_corr[i, j]:+.2f}" for j in range(len(mems))))
            cm = mat.sum(axis=0)
            eq_m = 10000.0 + np.cumsum(cm)
            dd_m = float((np.maximum.accumulate(np.concatenate([[10000.0], eq_m]))[1:] - eq_m).max())
            net = float(cm.sum()); gw = cm[cm > 0].sum(); gl = -cm[cm <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
            tot_cl = sum(out_json[m]["closes"] for m in mems)
            log(f"  ALL ({len(mems)} Engines, Cl={tot_cl}): TrueEq=${net:+.0f} | MoDD=${dd_m:.0f} | RoMaD={net/max(1.0,dd_m):.2f} | M_PF={mpf:.2f} | 25={int((cm[:12]>0).sum())}/12 | 26={int((cm[12:]>0).sum())}/12")
            if ftag == "[Swap,150ms]":
                log("  2025 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[i]:+5.0f}" for i in range(12)))
                log("  2026 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r6_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r6_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=135)
    mems = [f"{k} [Swap,150ms]" for k in champs.keys()]
    for m in mems:
        eq_pts = 10000.0 + np.cumsum([0.0] + out_json[m]["m_eq"])
        ax.plot(range(len(eq_pts)), eq_pts, lw=1.9, label=f"{m.split()[0]} (${out_json[m]['net_eq']:+.0f}, M_PF={out_json[m]['m_pf']:.2f})")
    if len(mems) >= 2:
        cm = sum(np.array(out_json[m]["m_eq"]) for m in mems)
        eq_p = 10000.0 + np.cumsum([0.0] + cm.tolist())
        ax.plot(range(len(eq_p)), eq_p, lw=2.8, color="black", label=f"MULTI-EDGE PORTFOLIO (${cm.sum():+.0f}, RoMaD={cm.sum()/max(1.0,float((np.maximum.accumulate(eq_p)-eq_p).max())):.2f})")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.7, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 6: Orthogonal Multi-Edge Equal-Lot 1v1 Portfolio — Exact Real-Tick OOS (2025-2026, Full Swap, 150ms)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r6_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 6 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
