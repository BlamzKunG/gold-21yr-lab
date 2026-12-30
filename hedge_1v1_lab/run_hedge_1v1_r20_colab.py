#!/usr/bin/env python3
"""
ROUND 20:
  [R20_A] 21-YEAR HOLIDAY THIN-LIQUIDITY MICROSTRUCTURE AUDIT (Dec 20 - Jan 2 Blackout across 2004-2024 IS -> OOS!)
  [R20_B] 3 BRAND-NEW STATISTICAL / FUTURES QUANT ENGINE FAMILIES (21-YR 2004-2024 + EXNESS 2020-2024 IS GATE + CORR!):
          - E6A: Larry Williams Dual-Thrust (H4 Open +/- k * Range(N))
          - E6B: OLS Linear-Regression R^2 >= 0.65 Trend-Purity Breakout (Pure Statistical Rule!)
          - E6C: Kaufman Efficiency Ratio (ER(20) >= 0.45) Institutional-Flow Breakout
  [R20_C] SEALED EXACT MILLISECOND REAL-TICK OOS (2025-2026):
          - Risk-Parity Allocation Shootout on ALL-TIME CHAMPION (`PORT_SMART_BE2 + N2_BE20`)
          - Add any IS-passing E6 Engine!
          - EXTREME BROKER TORTURE TEST (`2x HARSH + 2000ms Lag + $5.00 CPI/NFP Stop Slippage + 1:50 Leverage Drop`)!
Runs on `hedge_tick_lab3`.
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
MEGA_NPZ = "/content/mega_bundle.npz"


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
def gen_e2_r7a(c, vr, hi8, lo8, ema100, sp, atr, use_sp_gate):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        sp_ok = (use_sp_gate == 0) or ((sp[i] / max(1e-6, atr[i])) <= 0.15)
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
def gen_n2_session_orb(h, l, c, hr, h4_ema50, h1_atr, asian_end_hr, flat_hr, min_rng_k, max_rng_k):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0; box_hi = -1e9; box_lo = 1e9; traded_day = 0; cur_day_flag = -1
    for i in range(210, n):
        h_i = hr[i]
        if h_i < cur_day_flag:
            box_hi = -1e9; box_lo = 1e9; traded_day = 0; bs = 0; ss = 0
        cur_day_flag = h_i
        if h_i < asian_end_hr:
            if h[i] > box_hi: box_hi = h[i]
            if l[i] < box_lo: box_lo = l[i]
            bs = 0; ss = 0
        elif h_i >= flat_hr:
            bs = 0; ss = 0
        else:
            if bs == 0 and ss == 0 and traded_day == 0 and box_hi > box_lo and h_i <= flat_hr - 2:
                rng = box_hi - box_lo; at = max(1e-6, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at:
                    if c[i] > box_hi and c[i] > h4_ema50[i]: bs = 1; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]: ss = 1; traded_day = 1
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


# =============================================================================
# [R20_B] 3 BRAND-NEW STATISTICAL / FUTURES QUANT ENGINE FAMILIES ON H4!
# =============================================================================
@njit
def gen_e6a_dual_thrust(o, h, l, c, ema100, win, k_mult, max_hold):
    """E6A: Larry Williams / Michael Chalek Dual-Thrust (Range = max(HH-LC, HC-LL) over win H4 bars; Trigger = Open +/- k*Range)"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        hh = h[i - win]; ll = l[i - win]; hc = c[i - win]; lc = c[i - win]
        for j in range(i - win + 1, i):
            if h[j] > hh: hh = h[j]
            if l[j] < ll: ll = l[j]
            if c[j] > hc: hc = c[j]
            if c[j] < lc: lc = c[j]
        rng = max(hh - lc, hc - ll)
        buy_lvl = o[i] + k_mult * rng
        sell_lvl = o[i] - k_mult * rng
        if bs == 0:
            if c[i] > buy_lvl and c[i] > ema100[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < sell_lvl or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if c[i] < sell_lvl and c[i] < ema100[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > buy_lvl or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e6b_ols_r2_purity(c, atr, ema100, win, r2_entry, r2_exit, max_hold):
    """E6B: Pure Statistical OLS Linear-Regression Slope + R^2 Trend-Purity Breakout on H4!"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    xm = 0.5 * (win - 1.0)
    sxx = 0.0
    for k in range(win):
        dx = k - xm; sxx += dx * dx
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        ym = 0.0
        for k in range(win): ym += c[i - win + 1 + k]
        ym /= win
        sxy = 0.0; syy = 0.0
        for k in range(win):
            dx = k - xm; dy = c[i - win + 1 + k] - ym
            sxy += dx * dy; syy += dy * dy
        slope = sxy / max(1e-12, sxx)
        r2 = (sxy * sxy) / max(1e-12, sxx * syy) if syy > 1e-12 else 0.0
        norm_slp = slope / max(1e-6, atr[i])
        if bs == 0:
            if r2 >= r2_entry and norm_slp > 0.05 and c[i] > ema100[i]: bs = 1; bh = 0
        else:
            bh += 1
            if norm_slp < 0.0 or r2 < r2_exit or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if r2 >= r2_entry and norm_slp < -0.05 and c[i] < ema100[i]: ss = 1; sh = 0
        else:
            sh += 1
            if norm_slp > 0.0 or r2 < r2_exit or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e6c_kaufman_er(c, ema100, win, er_entry, er_exit, max_hold):
    """E6C: Kaufman Efficiency Ratio (ER = |Close[t]-Close[t-N]| / sum(|diff|)) Institutional-Flow Breakout on H4!"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        net_chg = c[i] - c[i - win]
        vol_sum = 0.0
        for j in range(i - win + 1, i + 1):
            vol_sum += abs(c[j] - c[j - 1])
        er = abs(net_chg) / max(1e-9, vol_sum)
        if bs == 0:
            if er >= er_entry and net_chg > 0.0 and c[i] > ema100[i]: bs = 1; bh = 0
        else:
            bh += 1
            if net_chg < 0.0 or er < er_exit or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if er >= er_entry and net_chg < 0.0 and c[i] < ema100[i]: ss = 1; sh = 0
        else:
            sh += 1
            if net_chg > 0.0 or er < er_exit or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def fuse_4p(b1, s1, b2, s2, b3, s3, b4, s4, mode):
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    for i in range(n):
        v = ((1 if b1[i] == 1 else 0) - (1 if s1[i] == 1 else 0)
           + (1 if b2[i] == 1 else 0) - (1 if s2[i] == 1 else 0)
           + (1 if b3[i] == 1 else 0) - (1 if s3[i] == 1 else 0)
           + (1 if b4[i] == 1 else 0) - (1 if s4[i] == 1 else 0))
        if v >= 1:
            cb[i] = 1; cs[i] = -1
            conv[i] = 1.0 if v == 1 else (1.4 if v == 2 else 1.8)
        elif v <= -1:
            cb[i] = -1; cs[i] = 1
            conv[i] = 1.0 if -v == 1 else (1.4 if -v == 2 else 1.8)
        else:
            if mode == 2: cb[i] = 1; cs[i] = 1
            else: cb[i] = -1; cs[i] = -1
            conv[i] = 1.0
    return cb, cs, conv


@njit
def eval_eq_stats(eq_curve, ym_arr):
    n = len(eq_curve)
    if n < 2: return (0.0, 0.0, 0.0, 0.0, 0.0)
    net = eq_curve[n - 1] - eq_curve[0]
    pk = eq_curve[0]; max_dd = 0.0
    for i in range(n):
        if eq_curve[i] > pk: pk = eq_curve[i]
        dd = pk - eq_curve[i]
        if dd > max_dd: max_dd = dd
    romad = net / max_dd if max_dd > 1e-6 else 0.0
    m_pos = 0; m_tot = 0; g_w = 0.0; g_l = 0.0
    cur_ym = ym_arr[0]; m_start = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym or i == n - 1:
            end_e = eq_curve[i - 1] if ym_arr[i] != cur_ym else eq_curve[i]
            dm = end_e - m_start; m_tot += 1
            if dm > 0.0: m_pos += 1; g_w += dm
            else: g_l -= dm
            cur_ym = ym_arr[i]; m_start = end_e
    m_pf = g_w / g_l if g_l > 1e-6 else 9.99
    mcr = 100.0 * m_pos / m_tot if m_tot > 0 else 0.0
    return (net, max_dd, romad, m_pf, mcr)


@njit
def sim_bar_notional(o, h, l, c, ref_atr, sp_real, blk, hol_blk, dow, sday, ym,
                     cb_a, cs_a, conv_a, use_conv, sl_atr, drift_rebal, be_trig,
                     risk_usd, swap_mult, stress, i_start, i_end):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0; s_be = 0
    n_tr = 0; n_w = 0
    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = ref_atr[b]; px_ref = c[b]
        comm_half = 0.000014 * px_ref * stress
        sw_l = -0.000048 * px_ref * stress * swap_mult
        sw_s = -0.000008 * px_ref * stress * swap_mult
        slp = min(0.50, max(0.01, 0.015 * at)) * stress
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]; cv = conv_a[b - 1] if use_conv == 1 else 1.0
            if hol_blk[b] == 1:
                if drift_rebal > 0.0: cb = 1; cs = 1
                else: cb = -1; cs = -1
            tgt_oz = max(1.0, min(150.0, np.floor((risk_usd * cv) / max(1e-6, sl_atr * at))))
            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    b_on = s_on = b_be = s_be = 0; b_sl = s_sl = b_sw = s_sw = 0.0
            if (cb == -1 or cb == 2) and b_on == 1:
                pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = s_be = 0; s_sl = s_sw = 0.0
            if b_on == 0 and s_on == 0: coz = tgt_oz
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = b_sl = 0.0; b_be = 0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = s_sl = 0.0; s_be = 0; bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = o[b] - sl_atr * at; b_be = 0
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = o[b] + sl_atr * at; s_be = 0
            elif b_on == 1 and s_on == 1: b_sl = s_sl = 0.0; b_be = s_be = 0
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pb = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_sw = 0.0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ps = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = s_be = 0; s_sl = s_sw = 0.0
            elif be_trig > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_trig * at:
                cand = s_px - 0.10 * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
                s_be = 1
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, ym[i_start:i_end]), n_tr, (100.0 * n_w / max(1, n_tr))


@njit
def replay_r20_torture_ticks(
    ts_ms, bid, ask, exec_ts, hol_arr, use_hol,
    cb1, cs1, cv1, at1, sl1, dr1, be1_t, r1_u,
    cb2, cs2, at2, sl2, be2_t, r2_u,
    cb3, cs3, at3, sl3, r3_u,
    news_slip, news_prob, lev_tier,
    swap_mult, lat_ms, stress, st_arr
):
    """
    3-Sleeve Real-Tick Simulator WITH Full Extreme Torture ($5 CPI/NFP Stop Slippage, 1:50 Lev Tier, 2000ms Lag, Holiday Blackout!).
    st_arr (40 floats):
      [0..11]  S1 (4P SMART_LOCK_BE)
      [12..23] S2 (N2 ORB_BE)
      [24..33] S3 (Optional E6 Statistical Engine)
      [34..39] bal, last_sday, last_dow, rng_state, cur_at1, cur_at2
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16], int(st_arr[17])
    s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be = int(st_arr[18]), st_arr[19], st_arr[20], st_arr[21], st_arr[22], int(st_arr[23])
    b3_on, b3_px, b3_oz, b3_sl, b3_sw = int(st_arr[24]), st_arr[25], st_arr[26], st_arr[27], st_arr[28]
    s3_on, s3_px, s3_oz, s3_sl, s3_sw = int(st_arr[29]), st_arr[30], st_arr[31], st_arr[32], st_arr[33]
    bal = st_arr[34]; last_sday = int(st_arr[35]); last_dow = int(st_arr[36]); rng = int(st_arr[37])
    cur_at1 = st_arr[38] if st_arr[38] > 0 else (at1[0] if nb > 0 else 20.0)
    cur_at2 = st_arr[39] if st_arr[39] > 0 else (at2[0] if nb > 0 else 8.0)

    n_cl = 0; n_w = 0; min_fm = 1e9
    fl0 = 0.0
    if nt > 0:
        if b1_on == 1: fl0 += (bid[0] - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl0 += (s1_px - ask[0]) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl0 += (bid[0] - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl0 += (s2_px - ask[0]) * s2_oz + s2_sw - comm_half * s2_oz
        if b3_on == 1: fl0 += (bid[0] - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
        if s3_on == 1: fl0 += (s3_px - ask[0]) * s3_oz + s3_sw - comm_half * s3_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq
    tr_pnls = np.empty(1024, np.float64); n_tr = 0

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        if stress > 1.0:
            ex_sp = 0.5 * (stress - 1.0) * max(0.05, ak - bd)
            bd -= ex_sp; ak += ex_sp
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b1_on == 1: b1_sw += sw_l * b1_oz * mult
            if s1_on == 1: s1_sw += sw_s * s1_oz * mult
            if b2_on == 1: b2_sw += sw_l * b2_oz * mult
            if s2_on == 1: s2_sw += sw_s * s2_oz * mult
            if b3_on == 1: b3_sw += sw_l * b3_oz * mult
            if s3_on == 1: s3_sw += sw_s * s3_oz * mult
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            hol = 1 if (use_hol == 1 and hol_arr[bp] == 1) else 0
            if r1_u > 0.0:
                c_b = cb1[bp]; c_s = cs1[bp]; cv = cv1[bp]; cur_at1 = at1[bp]
                if hol == 1: c_b = 1 if dr1 > 0 else -1; c_s = 1 if dr1 > 0 else -1
                tgt1 = max(1.0, min(150.0, np.floor((r1_u * cv) / max(1e-6, sl1 * cur_at1))))
                if dr1 > 0.0 and c_b == 1 and c_s == 1 and b1_on == 1 and s1_on == 1:
                    if abs(b1_oz - tgt1) / max(1.0, tgt1) > dr1:
                        pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                        ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        if n_tr < 1020: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b1_on = s1_on = b1_be = s1_be = 0; b1_sl = s1_sl = b1_sw = s1_sw = 0.0
                if (c_b == -1 or c_b == 2) and b1_on == 1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
                if (c_s == -1 or c_s == 2) and s1_on == 1:
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
                coz1 = tgt1 if (b1_on == 0 and s1_on == 0) else (b1_oz if b1_on == 1 else s1_oz)
                if (c_b == 1 or c_b == 2) and b1_on == 0:
                    b1_px = ak; b1_oz = coz1; b1_on = 1; b1_sw = b1_sl = 0.0; b1_be = 0; bal -= comm_half * b1_oz
                if (c_s == 1 or c_s == 2) and s1_on == 0:
                    s1_px = bd; s1_oz = coz1; s1_on = 1; s1_sw = s1_sl = 0.0; s1_be = 0; bal -= comm_half * s1_oz
                if b1_on == 1 and s1_on == 0 and b1_sl <= 0.0: b1_sl = bd - sl1 * cur_at1; b1_be = 0
                elif s1_on == 1 and b1_on == 0 and s1_sl <= 0.0: s1_sl = ak + sl1 * cur_at1; s1_be = 0
                elif b1_on == 1 and s1_on == 1: b1_sl = s1_sl = 0.0; b1_be = s1_be = 0

            if r2_u > 0.0:
                c_b2 = -1 if hol == 1 else cb2[bp]; c_s2 = -1 if hol == 1 else cs2[bp]; cur_at2 = at2[bp]
                tgt2 = max(1.0, min(100.0, np.floor(r2_u / max(1e-6, sl2 * cur_at2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = tgt2; b2_on = 1; b2_sw = 0.0; b2_sl = bd - sl2 * cur_at2; b2_be = 0; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = tgt2; s2_on = 1; s2_sw = 0.0; s2_sl = ak + sl2 * cur_at2; s2_be = 0; bal -= comm_half * s2_oz

            if r3_u > 0.0:
                c_b3 = -1 if hol == 1 else cb3[bp]; c_s3 = -1 if hol == 1 else cs3[bp]; a3 = at3[bp]
                tgt3 = max(1.0, min(100.0, np.floor(r3_u / max(1e-6, sl3 * a3))))
                if c_b3 == -1 and b3_on == 1:
                    pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b3_on = 0; b3_sl = b3_sw = 0.0
                if c_s3 == -1 and s3_on == 1:
                    ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s3_on = 0; s3_sl = s3_sw = 0.0
                if c_b3 == 1 and b3_on == 0:
                    b3_px = ak; b3_oz = tgt3; b3_on = 1; b3_sw = 0.0; b3_sl = bd - sl3 * a3; bal -= comm_half * b3_oz
                if c_s3 == 1 and s3_on == 0:
                    s3_px = bd; s3_oz = tgt3; s3_on = 1; s3_sw = 0.0; s3_sl = ak + sl3 * a3; bal -= comm_half * s3_oz
            bp += 1

        # Tick SL & BE checks (+ optional $5 CPI/NFP stop slippage!)
        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                ex = 0.0
                if news_slip > 0.0:
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    if (rng / 2147483647.0) < news_prob: ex = news_slip
                pb = (bd - ex - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
            elif be1_t > 0.0 and b1_be == 0 and (bd - b1_px) >= be1_t * cur_at1:
                cand = b1_px + 0.10 * cur_at1
                if cand > b1_sl: b1_sl = cand
                b1_be = 1
        elif s1_on == 1 and b1_on == 0:
            if s1_sl > 0.0 and ak >= s1_sl:
                ex = 0.0
                if news_slip > 0.0:
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    if (rng / 2147483647.0) < news_prob: ex = news_slip
                ps = (s1_px - (ak + ex)) * s1_oz + s1_sw - comm_half * s1_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
            elif be1_t > 0.0 and s1_be == 0 and (s1_px - ak) >= be1_t * cur_at1:
                cand = s1_px - 0.10 * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1

        if b2_on == 1:
            if b2_sl > 0.0 and bd <= b2_sl:
                ex = 0.0
                if news_slip > 0.0:
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    if (rng / 2147483647.0) < news_prob: ex = news_slip
                pb = (bd - ex - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
            elif be2_t > 0.0 and b2_be == 0 and (bd - b2_px) >= be2_t * cur_at2:
                cand = b2_px + 0.10 * cur_at2
                if cand > b2_sl: b2_sl = cand
                b2_be = 1
        if s2_on == 1:
            if s2_sl > 0.0 and ak >= s2_sl:
                ex = 0.0
                if news_slip > 0.0:
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    if (rng / 2147483647.0) < news_prob: ex = news_slip
                ps = (s2_px - (ak + ex)) * s2_oz + s2_sw - comm_half * s2_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
            elif be2_t > 0.0 and s2_be == 0 and (s2_px - ak) >= be2_t * cur_at2:
                cand = s2_px - 0.10 * cur_at2
                if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand
                s2_be = 1

        if b3_on == 1 and b3_sl > 0.0 and bd <= b3_sl:
            pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
            bal += pb; n_cl += 1
            if pb > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
            b3_on = 0; b3_sl = b3_sw = 0.0
        if s3_on == 1 and s3_sl > 0.0 and ak >= s3_sl:
            ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
            bal += ps; n_cl += 1
            if ps > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
            s3_on = 0; s3_sl = s3_sw = 0.0

        fl = 0.0
        if b1_on == 1: fl += (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl += (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl += (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl += (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
        if b3_on == 1: fl += (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
        if s3_on == 1: fl += (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
        cur_eq = bal + fl
        if cur_eq > mx_eq: mx_eq = cur_eq
        if cur_eq < mn_eq: mn_eq = cur_eq
        end_eq = cur_eq
        if (i & 127) == 0:
            net_oz = abs((b1_oz if b1_on == 1 else 0.0) - (s1_oz if s1_on == 1 else 0.0)
                       + (b2_oz if b2_on == 1 else 0.0) - (s2_oz if s2_on == 1 else 0.0)
                       + (b3_oz if b3_on == 1 else 0.0) - (s3_oz if s3_on == 1 else 0.0))
            fm = cur_eq - (net_oz * ak / lev_tier)
            if fm < min_fm: min_fm = fm

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be, s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be,
        b3_on, b3_px, b3_oz, b3_sl, b3_sw, s3_on, s3_px, s3_oz, s3_sl, s3_sw,
        bal, last_sday, last_dow, rng, cur_at1, cur_at2
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, tr_pnls[:n_tr]


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def make_holiday_mask(ts_ms):
    dt = pd.to_datetime(ts_ms, unit="ms", utc=True)
    return np.asarray(((dt.month == 12) & (dt.day >= 20)) | ((dt.month == 1) & (dt.day <= 2)), dtype=np.int8)


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 20: 21-YR HOLIDAY LIQUIDITY AUDIT + 3 NEW STATISTICAL/FUTURES ENGINES (E6A/B/C) + CHAMPION EXTREME TORTURE!")
    log("=" * 128)

    # 1. Load 21-Year Mega Bundle (2004-2024)
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    ones_m = np.ones(len(mh1["c"]), np.float64)
    zeros_hol_m = np.zeros(len(mh1["c"]), np.int8)
    hol_m = make_holiday_mask(mh1["ts_ms"])

    mh4_em50 = calc_ema(mh4["c"], 50); mh4_em100 = calc_ema(mh4["c"], 100)
    mh4_zz25 = calc_zz(mh4["h"], mh4["l"], mh4["atr14"], 2.5)
    mh4_hi8, mh4_lo8 = calc_don(mh4["h"], mh4["l"], 8); mh4_hi12, mh4_lo12 = calc_don(mh4["h"], mh4["l"], 12)
    mh4_vr = mh4["atr5"] / np.maximum(1e-9, mh4["atr50"])
    mh1_em20 = calc_ema(mh1["c"], 20); mh1_em100 = calc_ema(mh1["c"], 100); mh1_em200 = calc_ema(mh1["c"], 200)
    mh1_st45 = calc_supertrend(mh1["h"], mh1["l"], mh1["c"], mh1["atr14"], 4.5)
    mb1, ms1 = gen_e1_r3c(mh4["c"], mh4["atr5"], mh4["atr50"], mh4_em50, mh4_zz25, mh4_lo8, mh4_hi12, mh4_lo12)
    mb2, ms2 = gen_e2_r7a(mh4["c"], mh4_vr, mh4_hi8, mh4_lo8, mh4_em100, mh4["sp"], mh4["atr14"], 0)
    mb3, ms3 = gen_e3_keltslope(mh1["c"], mh1["atr14"], mh1_em20, mh1_em200, 0.8, 1.5, 100)
    mb4, ms4 = gen_e4_supertrend(mh1["c"], mh1_st45, mh1_em100, 140)
    idx4m = np.clip(np.searchsorted(mh4["ts_ms"] + 14_400_000, mh1["ts_ms"], side="right") - 1, 0, len(mh4["c"]) - 1)
    m_h4atr = mh4["atr14"][idx4m]
    cb_sm, cs_sm, cv_sm = fuse_4p(mb1[idx4m], ms1[idx4m], mb2[idx4m], ms2[idx4m], mb3, ms3, mb4, ms4, 2)

    # [R20_A] 21-YEAR HOLIDAY THIN-LIQUIDITY AUDIT (Dec 20 - Jan 2)
    log("\n[R20_A] 21-YEAR HOLIDAY THIN-LIQUIDITY AUDIT (2004-2024: Dec 20 - Jan 2 Blackout vs OFF)")
    eq_h0, st_h0, _, _ = sim_bar_notional(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], zeros_hol_m, mh1["dow"], mh1["sday"], mh1["ym"], cb_sm, cs_sm, cv_sm, 1, 2.5, 0.35, 2.0, 200.0, 0.0, 1.0, idx_2004, idx_2025)
    eq_h1, st_h1, _, _ = sim_bar_notional(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], hol_m,       mh1["dow"], mh1["sday"], mh1["ym"], cb_sm, cs_sm, cv_sm, 1, 2.5, 0.35, 2.0, 200.0, 0.0, 1.0, idx_2004, idx_2025)
    log(f"  SMART_BE2 [21-Yr] HolidayBlk OFF: Net=${st_h0[0]:+7.0f} | DD=${st_h0[1]:5.0f} | RoM={st_h0[2]:4.2f} | MPF={st_h0[3]:4.2f}")
    log(f"  SMART_BE2 [21-Yr] HolidayBlk ON : Net=${st_h1[0]:+7.0f} | DD=${st_h1[1]:5.0f} | RoM={st_h1[2]:4.2f} | MPF={st_h1[3]:4.2f} (Delta=${st_h1[0]-st_h0[0]:+.0f})")

    # [R20_B] 3 BRAND-NEW STATISTICAL / FUTURES ENGINES ON H4 (21-YR AUDIT + CORR TO 4P!)
    log("\n[R20_B] 3 BRAND-NEW STATISTICAL / FUTURES QUANT ENGINES (2004-2024 = 21 FULL YEARS + CORRELATION TO 4P!)")
    m_base = pd.DataFrame({"ym": mh1["ym"][idx_2004:idx_2025], "eq": eq_h0}).groupby("ym")["eq"].last().diff().dropna()
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]

    e6a_b, e6a_s = gen_e6a_dual_thrust(mh4["o"], mh4["h"], mh4["l"], mh4["c"], mh4_em100, 12, 0.55, 80)
    e6b_b, e6b_s = gen_e6b_ols_r2_purity(mh4["c"], mh4["atr14"], mh4_em100, 20, 0.65, 0.25, 80)
    e6c_b, e6c_s = gen_e6c_kaufman_er(mh4["c"], mh4_em100, 20, 0.45, 0.20, 80)

    r20b = {}
    for nm, b_h4, s_h4 in [("E6A_DualThrust_H4  ", e6a_b, e6a_s), ("E6B_OLS_R2_65_H4   ", e6b_b, e6b_s), ("E6C_Kaufman_ER45_H4", e6c_b, e6c_s)]:
        b1m, s1m = b_h4[idx4m], s_h4[idx4m]
        eq_e, st_e, ntr, wr = sim_bar_notional(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], zeros_hol_m, mh1["dow"], mh1["sday"], mh1["ym"], b1m, s1m, ones_m, 0, 2.5, 0.0, 0.0, 100.0, 1.0, 1.0, idx_2004, idx_2025)
        eq_2x, st_2x, _, _  = sim_bar_notional(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], zeros_hol_m, mh1["dow"], mh1["sday"], mh1["ym"], b1m, s1m, ones_m, 0, 2.5, 0.0, 0.0, 100.0, 1.0, 2.0, idx_2004, idx_2025)
        m_e = pd.DataFrame({"ym": mh1["ym"][idx_2004:idx_2025], "eq": eq_e}).groupby("ym")["eq"].last().diff().dropna()
        corr = float(m_base.corr(m_e))
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, se, _, _ = sim_bar_notional(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], zeros_hol_m, mh1["dow"], mh1["sday"], mh1["ym"], b1m, s1m, ones_m, 0, 2.5, 0.0, 0.0, 100.0, 1.0, 1.0, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | 21y:${st_e[0]:+6.0f} (2x:${st_2x[0]:+6.0f}) RoM={st_e[2]:4.2f} PF={st_e[3]:4.2f} ({pe}/5) Tr={ntr:4d} WR={wr:4.1f}% | r4P={corr:+.2f}")
        r20b[nm.strip()] = {"eras": enets, "tot": float(st_e[0]), "tot2x": float(st_2x[0]), "romad": float(st_e[2]), "m_pf": float(st_e[3]), "pe": pe, "corr": corr}

    # [R20_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026):
    #   1) Champion `PORT_SMART_BE2 + N2_BE20` Risk-Parity Allocations (200:100 vs 200:150 vs 150:150) + Holiday Blackout
    #   2) Standalone & Portfolio test of E6A/E6B/E6C on Real Millisecond Ticks
    #   3) EXTREME BROKER TORTURE TEST (`2x HARSH + 2000ms Lag + $5.00 CPI/NFP Stop Slippage + 1:50 Leverage Drop`!)
    log("\n" + "=" * 128)
    log("[R20_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): RISK-PARITY + E6 ENGINES + EXTREME BROKER TORTURE!")
    log("=" * 128)
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["h1", "h4"]}
    h1 = bdata["h1"]; h4 = bdata["h4"]
    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])

    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)
    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 1)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_at1 = h4["atr14"][idx4]

    e_cb_sm, e_cs_sm, e_cv_sm = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, 2)
    n2_b, n2_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0)
    ex_e6a_b, ex_e6a_s = gen_e6a_dual_thrust(h4["o"], h4["h"], h4["l"], h4["c"], h4_em100, 12, 0.55, 80)
    ex_e6b_b, ex_e6b_s = gen_e6b_ols_r2_purity(h4["c"], h4["atr14"], h4_em100, 20, 0.65, 0.25, 80)
    ex_e6c_b, ex_e6c_s = gen_e6c_kaufman_er(h4["c"], h4_em100, 20, 0.45, 0.20, 80)

    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    hol_ex = make_holiday_mask(ets)
    def sl_a(a): return a[os0 : os1 - 1][keep_all]

    s1 = (sl_a(e_cb_sm), sl_a(e_cs_sm), sl_a(e_cv_sm), sl_a(h4_at1))
    s2 = (sl_a(n2_b), sl_a(n2_s), sl_a(h1["atr14"]))
    s_e6a = (sl_a(ex_e6a_b[idx4]), sl_a(ex_e6a_s[idx4]), sl_a(h4_at1))
    s_e6b = (sl_a(ex_e6b_b[idx4]), sl_a(ex_e6b_s[idx4]), sl_a(h4_at1))
    s_e6c = (sl_a(ex_e6c_b[idx4]), sl_a(ex_e6c_s[idx4]), sl_a(h4_at1))

    specs = [
        # (lbl, use_hol, r1_u, be2_t, r2_u, s3_tup, r3_u, n_slp, n_pr, lev, swm, lms, strs)
        ("CHAMP_200_100_BE20    [1xSwFr]", 0, 200.0, 2.0, 100.0, s_e6a,   0.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("CHAMP_200_100_HolBlk  [1xSwFr]", 1, 200.0, 2.0, 100.0, s_e6a,   0.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("CHAMP_200_150_RP      [1xSwFr]", 0, 200.0, 2.0, 150.0, s_e6a,   0.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("CHAMP_150_150_EqRisk  [1xSwFr]", 0, 150.0, 2.0, 150.0, s_e6a,   0.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("CHAMP_150_150_EqRisk  [2xHRSH]", 0, 150.0, 2.0, 150.0, s_e6a,   0.0, 0.0, 0.00, 200.0, 0.0,  300, 2.0),
        ("TORTURE_CHAMP_200_100 [2x+2s+$5]", 0, 200.0, 2.0, 100.0, s_e6a, 0.0, 5.0, 0.15,  50.0, 1.0, 2000, 2.0),
        ("TORTURE_CHAMP_150_150 [2x+2s+$5]", 0, 150.0, 2.0, 150.0, s_e6a, 0.0, 5.0, 0.15,  50.0, 1.0, 2000, 2.0),
        ("STANDALONE_E6A_DualTh [1xSwap]", 0,   0.0, 0.0,   0.0, s_e6a, 100.0, 0.0, 0.00, 200.0, 1.0,  150, 1.0),
        ("STANDALONE_E6B_OLS_R2 [1xSwap]", 0,   0.0, 0.0,   0.0, s_e6b, 100.0, 0.0, 0.00, 200.0, 1.0,  150, 1.0),
        ("STANDALONE_E6C_KaufER [1xSwap]", 0,   0.0, 0.0,   0.0, s_e6c, 100.0, 0.0, 0.00, 200.0, 1.0,  150, 1.0),
        ("PORT_CHAMP + E6A      [1xSwFr]", 0, 200.0, 2.0, 100.0, s_e6a,  75.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("PORT_CHAMP + E6B      [1xSwFr]", 0, 200.0, 2.0, 100.0, s_e6b,  75.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("PORT_CHAMP + E6C      [1xSwFr]", 0, 200.0, 2.0, 100.0, s_e6c,  75.0, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
    ]

    states = {}
    for sp in specs:
        st0 = np.zeros(40, dtype=np.float64); st0[34] = 10000.0; st0[37] = 20250101.0
        states[sp[0]] = {
            "s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "min_fm": 1e9, "pnls": []
        }

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]; m_hol = hol_ex[msk]
            for lbl, uhol, r1u, be2, r2u, s3t, r3u, nslp, npr, lev, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, trp = replay_r20_torture_ticks(
                    ts_ms, bid, ask, m_ets, m_hol, uhol,
                    s1[0][msk], s1[1][msk], s1[2][msk], s1[3][msk], 2.5, 0.35, 2.0, r1u,
                    s2[0][msk], s2[1][msk], s2[2][msk], 2.5, be2, r2u,
                    s3t[0][msk], s3t[1][msk], s3t[2][msk], 2.5, r3u,
                    nslp, npr, lev, swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w
                if len(trp) > 0: st["pnls"].append(trp)

    r20c = {}
    rng = np.random.default_rng(42)
    for sp in specs:
        lbl = sp[0]; st = states[lbl]
        m_pnl = np.array(st["m_pnl"]); tr_arr = np.concatenate(st["pnls"]) if len(st["pnls"]) > 0 else np.zeros(1)
        net = st["m_eq"][-1] - 10000.0
        gw = float(m_pnl[m_pnl > 0].sum()); gl = float(-m_pnl[m_pnl <= 0].sum())
        boots = rng.choice(tr_arr, size=(10000, len(tr_arr)), replace=True).sum(axis=1)
        res = {
            "net": float(net), "dd": float(st["max_dd"]), "dd_pct": float(st["max_dd_pct"]),
            "romad": float(net / st["max_dd"]) if st["max_dd"] > 1e-6 else 0.0,
            "m_pf": float(gw / gl) if gl > 1e-6 else 9.99,
            "m25": int((m_pnl[:12] > 0).sum()), "m26": int((m_pnl[12:] > 0).sum()),
            "cl": int(st["cl"]), "wr": float(100.0 * st["w"] / max(1, st["cl"])),
            "min_fm": float(st["min_fm"]), "mc_pos": float(100.0 * (boots > 0).mean()),
            "m_eq": [float(x) for x in st["m_eq"]],
        }
        r20c[lbl] = res
        log(f"  {lbl:34s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | MinFM=${res['min_fm']:5.0f} | MC={res['mc_pos']:5.1f}%")

    log(f"\nRound 20 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    # Save text & JSON FIRST!
    with open("/content/hedge_1v1_r20_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r20_results.json", "w") as f:
        json.dump({"r20b": r20b, "r20c": r20c}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("CHAMP_200_100_BE20    [1xSwFr]", "#1976D2", "--", 2.0),
        ("CHAMP_200_150_RP      [1xSwFr]", "#2E7D32", "-", 2.6),
        ("CHAMP_150_150_EqRisk  [1xSwFr]", "#00897B", "-", 2.4),
        ("TORTURE_CHAMP_200_100 [2x+2s+$5]", "#D32F2F", "-.", 2.2),
        ("PORT_CHAMP + E6B      [1xSwFr]", "#7B1FA2", ":", 2.2),
    ]:
        axes[0].plot(x_m, r20c[lbl]["m_eq"], label=f"{lbl.strip()} (${r20c[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 20 Exact Millisecond Real-Tick OOS (2025-2026): Risk-Parity & Extreme Torture")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Shared-Account Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    names_e = ["E6A\nDualThrust", "E6B\nOLS R²>=.65", "E6C\nKaufman ER"]
    keys_e  = ["E6A_DualThrust_H4", "E6B_OLS_R2_65_H4", "E6C_Kaufman_ER45_H4"]
    tots_e  = [r20b[k]["tot"] for k in keys_e]
    corrs_e = [r20b[k]["corr"] for k in keys_e]
    bars = axes[1].bar(names_e, tots_e, color=["#1976D2", "#7B1FA2", "#00897B"])
    for b_r, cr in zip(bars, corrs_e):
        hv = b_r.get_height()
        axes[1].text(b_r.get_x() + b_r.get_width()/2, hv + (200 if hv >= 0 else -400), f"r={cr:+.2f}", ha="center", fontsize=9, fontweight="bold")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("21-Year Standalone PnL & Corr to 4P: 3 New Statistical/Futures Engines")
    axes[1].set_ylabel("21-Year Net PnL ($)"); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r20_oos_2025_2026.png", dpi=150)


if __name__ == "__main__":
    main()
