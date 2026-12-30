#!/usr/bin/env python3
"""
ROUND 21:
  [R21_A] 5-PILLAR GLOBAL Pos<=2 FUSION (4P + E6A_DualThrust / + E6B_OLS_R2 / + E6C_KaufmanER inside ONE SMART_LOCK_1v1
          engine — ZERO extra DD slots!) across 21 YEARS (2004-2024) + SEALED MILLISECOND REAL-TICK OOS (2025-2026)!
  [R21_B] TRUE EQUAL-LOT 1v1 INTRADAY ASIAN-BOX HEDGE (`N2_1v1_BOX`: Open 1 Buy + 1 Sell Equal Lot at 06:00 UTC before
          London Open -> Unhedge on Breakout -> Flat 20:00 UTC, ZERO Overnight Swap!) + N2 Intraday Trail/TP Audit!
  [R21_C] 10,000-PATH BLOCK-BOOTSTRAP COMPOUNDING FRONTIER (`0.5% .. 2.5%` risk/sleeve) ON ALL-TIME CHAMPION
          `CHAMP_200_150_RP` (Exact Real-Tick Compounding + P(DD>20%), P(DD>30%), p05/med/p95 2-Year Equity!)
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
def gen_e6a_dual_thrust(o, h, l, c, ema100, win, k_mult, max_hold):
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
        buy_lvl = o[i] + k_mult * rng; sell_lvl = o[i] - k_mult * rng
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
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    xm = 0.5 * (win - 1.0); sxx = 0.0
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
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        net_chg = c[i] - c[i - win]; vol_sum = 0.0
        for j in range(i - win + 1, i + 1): vol_sum += abs(c[j] - c[j - 1])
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
def gen_n2_session_orb(h, l, c, hr, h4_ema50, h1_atr, asian_end_hr, flat_hr, min_rng_k, max_rng_k, hedge_box_mode):
    """
    hedge_box_mode == 0: Standard Directional ORB (flat until breakout)
    hedge_box_mode == 1: TRUE EQUAL-LOT 1v1 ASIAN-BOX HEDGE!
      - At hr == asian_end_hr - 1 (06:00 UTC, right before London Open), if Asian Box is valid, OPEN 1 Buy + 1 Sell Equal Lot!
      - On Breakout > box_hi (& > H4_EMA50): CLOSE Sell (keep Buy running!).
      - On Breakout < box_lo (& < H4_EMA50): CLOSE Buy (keep Sell running!).
      - At flat_hr (20:00 UTC): Close all (ZERO Overnight Swap!).
    """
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
            if hedge_box_mode == 1 and h_i == asian_end_hr - 1 and box_hi > box_lo:
                rng = box_hi - box_lo; at = max(1e-6, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at:
                    bs = 1; ss = 1  # Pre-arm 1v1 equal-lot hedge right before London Open!
                else:
                    bs = 0; ss = 0
            else:
                bs = 0; ss = 0
        elif h_i >= flat_hr:
            bs = 0; ss = 0
        else:
            if traded_day == 0 and box_hi > box_lo and h_i <= flat_hr - 2:
                rng = box_hi - box_lo; at = max(1e-6, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at:
                    if c[i] > box_hi and c[i] > h4_ema50[i]:
                        bs = 1; ss = 0; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]:
                        bs = 0; ss = 1; traded_day = 1
            elif traded_day == 0 and h_i > flat_hr - 2:
                bs = 0; ss = 0  # Close un-triggered 1v1 box cleanly before evening
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def fuse_kp_smart(bs_mat, ss_mat, mode):
    K, n = bs_mat.shape
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    for i in range(n):
        v = 0
        for p in range(K):
            v += (1 if bs_mat[p, i] == 1 else 0) - (1 if ss_mat[p, i] == 1 else 0)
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
def sim_bar_be(o, h, l, c, ref_atr, sp_real, blk, dow, sday, ym,
               cb_a, cs_a, conv_a, use_conv, sl_atr, drift_rebal, be_trig,
               risk_usd, swap_mult, stress, i_start, i_end):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0; s_be = 0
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
            tgt_oz = max(1.0, min(150.0, np.floor((risk_usd * cv) / max(1e-6, sl_atr * at))))
            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    b_on = s_on = b_be = s_be = 0; b_sl = s_sl = b_sw = s_sw = 0.0
            if (cb == -1 or cb == 2) and b_on == 1:
                bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = b_be = 0; b_sl = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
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
                bal += (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = b_be = 0; b_sl = b_sw = 0.0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                bal += (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = s_be = 0; s_sl = s_sw = 0.0
            elif be_trig > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_trig * at:
                cand = s_px - 0.10 * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
                s_be = 1
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, ym[i_start:i_end])


@njit
def replay_r21_dual_ticks(
    ts_ms, bid, ask, exec_ts,
    # Sleeve 1: 4P/5P SMART_LOCK_BE
    cb1, cs1, cv1, at1, sl1, dr1, be1_t, r1_u, r1_p,
    # Sleeve 2: N2 ORB (supports Directional OR 1v1 Asian-Box Hedge + Optional TP & Chandelier Trail!)
    cb2, cs2, at2, sl2, tp2, be2_t, tr2_trig, tr2_dist, r2_u, r2_p,
    swap_mult, lat_ms, stress, st_arr
):
    """
    st_arr (32 floats):
      [0..11]  S1: b_on,b_px,b_oz,b_sl,b_sw,b_be, s_on,s_px,s_oz,s_sl,s_sw,s_be
      [12..27] S2: b_on,b_px,b_oz,b_sl,b_tp,b_fav,b_sw,b_be, s_on,s_px,s_oz,s_sl,s_tp,s_fav,s_sw,s_be
      [28..31] Acc: bal, last_sday, last_dow, cur_at1
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_tp, b2_fav, b2_sw, b2_be = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16], st_arr[17], st_arr[18], int(st_arr[19])
    s2_on, s2_px, s2_oz, s2_sl, s2_tp, s2_fav, s2_sw, s2_be = int(st_arr[20]), st_arr[21], st_arr[22], st_arr[23], st_arr[24], st_arr[25], st_arr[26], int(st_arr[27])
    bal = st_arr[28]; last_sday = int(st_arr[29]); last_dow = int(st_arr[30])
    cur_at1 = st_arr[31] if st_arr[31] > 0 else (at1[0] if nb > 0 else 20.0)
    cur_at2 = at2[0] if nb > 0 else 8.0

    n_cl = 0; n_w = 0
    fl0 = 0.0
    if nt > 0:
        if b1_on == 1: fl0 += (bid[0] - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl0 += (s1_px - ask[0]) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl0 += (bid[0] - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl0 += (s2_px - ask[0]) * s2_oz + s2_sw - comm_half * s2_oz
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
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            if r1_u > 0.0 or r1_p > 0.0:
                c_b = cb1[bp]; c_s = cs1[bp]; cv = cv1[bp]; cur_at1 = at1[bp]
                rk1 = (cur_eq * r1_p * cv) if r1_p > 0.0 else (r1_u * cv)
                tgt1 = max(1.0, min(150.0, np.floor(rk1 / max(1e-6, sl1 * cur_at1))))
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

            if r2_u > 0.0 or r2_p > 0.0:
                c_b2 = cb2[bp]; c_s2 = cs2[bp]; cur_at2 = at2[bp]
                rk2 = (cur_eq * r2_p) if r2_p > 0.0 else r2_u
                tgt2 = max(1.0, min(150.0, np.floor(rk2 / max(1e-6, sl2 * cur_at2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = b2_be = 0; b2_sl = b2_tp = b2_fav = b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = s2_be = 0; s2_sl = s2_tp = s2_fav = s2_sw = 0.0
                coz2 = tgt2 if (b2_on == 0 and s2_on == 0) else (b2_oz if b2_on == 1 else s2_oz)
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = coz2; b2_on = 1; b2_sw = b2_sl = b2_tp = 0.0; b2_fav = bd; b2_be = 0; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = coz2; s2_on = 1; s2_sw = s2_sl = s2_tp = 0.0; s2_fav = ak; s2_be = 0; bal -= comm_half * s2_oz
                if b2_on == 1 and s2_on == 0 and b2_sl <= 0.0:
                    b2_sl = bd - sl2 * cur_at2; b2_tp = (ak + tp2 * cur_at2) if tp2 > 0.0 else 0.0; b2_fav = bd; b2_be = 0
                elif s2_on == 1 and b2_on == 0 and s2_sl <= 0.0:
                    s2_sl = ak + sl2 * cur_at2; s2_tp = (bd - tp2 * cur_at2) if tp2 > 0.0 else 0.0; s2_fav = ak; s2_be = 0
                elif b2_on == 1 and s2_on == 1:
                    b2_sl = s2_sl = b2_tp = s2_tp = 0.0; b2_be = s2_be = 0
            bp += 1

        # Tick SL / BE / TP / Trail Checks
        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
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
                ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
            elif be1_t > 0.0 and s1_be == 0 and (s1_px - ak) >= be1_t * cur_at1:
                cand = s1_px - 0.10 * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1

        if b2_on == 1 and s2_on == 0:
            if (b2_sl > 0.0 and bd <= b2_sl) or (b2_tp > 0.0 and bd >= b2_tp):
                pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = b2_be = 0; b2_sl = b2_tp = b2_fav = b2_sw = 0.0
            else:
                if bd > b2_fav: b2_fav = bd
                if be2_t > 0.0 and b2_be == 0 and (bd - b2_px) >= be2_t * cur_at2:
                    cand = b2_px + 0.10 * cur_at2
                    if cand > b2_sl: b2_sl = cand
                    b2_be = 1
                if tr2_trig > 0.0 and (b2_fav - b2_px) >= tr2_trig * cur_at2:
                    cand = b2_fav - tr2_dist * cur_at2
                    if cand > b2_sl: b2_sl = cand
        elif s2_on == 1 and b2_on == 0:
            if (s2_sl > 0.0 and ak >= s2_sl) or (s2_tp > 0.0 and ak <= s2_tp):
                ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = s2_be = 0; s2_sl = s2_tp = s2_fav = s2_sw = 0.0
            else:
                if ak < s2_fav: s2_fav = ak
                if be2_t > 0.0 and s2_be == 0 and (s2_px - ak) >= be2_t * cur_at2:
                    cand = s2_px - 0.10 * cur_at2
                    if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand
                    s2_be = 1
                if tr2_trig > 0.0 and (s2_px - s2_fav) >= tr2_trig * cur_at2:
                    cand = s2_fav + tr2_dist * cur_at2
                    if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand

        fl = 0.0
        if b1_on == 1: fl += (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl += (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl += (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl += (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
        cur_eq = bal + fl
        if cur_eq > mx_eq: mx_eq = cur_eq
        if cur_eq < mn_eq: mn_eq = cur_eq
        end_eq = cur_eq

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_tp, b2_fav, b2_sw, b2_be, s2_on, s2_px, s2_oz, s2_sl, s2_tp, s2_fav, s2_sw, s2_be,
        bal, last_sday, last_dow, cur_at1
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, tr_pnls[:n_tr]


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 21: 5-PILLAR GLOBAL Pos<=2 FUSION + TRUE 1v1 ASIAN-BOX HEDGE + N2 TRAIL/TP + 10K BLOCK-BOOTSTRAP COMPOUNDING!")
    log("=" * 128)

    # [R21_A] 21-YEAR 5-PILLAR GLOBAL Pos<=2 FUSION (ZERO EXTRA SLOTS!)
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]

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
    me6a_b, me6a_s = gen_e6a_dual_thrust(mh4["o"], mh4["h"], mh4["l"], mh4["c"], mh4_em100, 12, 0.55, 80)
    me6b_b, me6b_s = gen_e6b_ols_r2_purity(mh4["c"], mh4["atr14"], mh4_em100, 20, 0.65, 0.25, 80)
    me6c_b, me6c_s = gen_e6c_kaufman_er(mh4["c"], mh4_em100, 20, 0.45, 0.20, 80)
    idx4m = np.clip(np.searchsorted(mh4["ts_ms"] + 14_400_000, mh1["ts_ms"], side="right") - 1, 0, len(mh4["c"]) - 1)
    m_h4atr = mh4["atr14"][idx4m]

    log("\n[R21_A] 21-YEAR 5-PILLAR GLOBAL Pos<=2 FUSION (SMART_LOCK_BE2, 1xSwFr, ZERO EXTRA SLOTS!)")
    r21a = {}
    for nm, extra_b, extra_s in [
        ("4P_Baseline_SMART_BE2   ", None, None),
        ("5P_Plus_E6A_DualThrust  ", me6a_b[idx4m], me6a_s[idx4m]),
        ("5P_Plus_E6B_OLS_R2      ", me6b_b[idx4m], me6b_s[idx4m]),
        ("5P_Plus_E6C_KaufmanER   ", me6c_b[idx4m], me6c_s[idx4m]),
    ]:
        if extra_b is None:
            bs = np.vstack([mb1[idx4m], mb2[idx4m], mb3, mb4]); ss = np.vstack([ms1[idx4m], ms2[idx4m], ms3, ms4])
        else:
            bs = np.vstack([mb1[idx4m], mb2[idx4m], mb3, mb4, extra_b]); ss = np.vstack([ms1[idx4m], ms2[idx4m], ms3, ms4, extra_s])
        cb, cs, cv = fuse_kp_smart(bs, ss, 2)
        _, st_a = sim_bar_be(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"], cb, cs, cv, 1, 2.5, 0.35, 2.0, 200.0, 0.0, 1.0, idx_2004, idx_2025)
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, se = sim_bar_be(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"], cb, cs, cv, 1, 2.5, 0.35, 2.0, 200.0, 0.0, 1.0, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | TOT:${st_a[0]:+7.0f} DD:${st_a[1]:5.0f} RoM={st_a[2]:4.2f} PF={st_a[3]:4.2f} ({pe}/5)")
        r21a[nm.strip()] = {"eras": enets, "tot": float(st_a[0]), "dd": float(st_a[1]), "romad": float(st_a[2]), "m_pf": float(st_a[3]), "pe": pe}

    # [R21_B & R21_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026)
    log("\n" + "=" * 128)
    log("[R21_B/C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): 5P FUSION + TRUE 1v1 ASIAN-BOX HEDGE + COMPOUNDING FRONTIER!")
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
    ex_e6a_b, ex_e6a_s = gen_e6a_dual_thrust(h4["o"], h4["h"], h4["l"], h4["c"], h4_em100, 12, 0.55, 80)
    ex_e6b_b, ex_e6b_s = gen_e6b_ols_r2_purity(h4["c"], h4["atr14"], h4_em100, 20, 0.65, 0.25, 80)
    ex_e6c_b, ex_e6c_s = gen_e6c_kaufman_er(h4["c"], h4_em100, 20, 0.45, 0.20, 80)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_at1 = h4["atr14"][idx4]

    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    def sl_a(a): return a[os0 : os1 - 1][keep_all]

    def mk_s1(ex_b=None, ex_s=None):
        if ex_b is None:
            bs = np.vstack([cb1[idx4], cb2[idx4], cb3, cb4]); ss = np.vstack([cs1[idx4], cs2[idx4], cs3, cs4])
        else:
            bs = np.vstack([cb1[idx4], cb2[idx4], cb3, cb4, ex_b[idx4]]); ss = np.vstack([cs1[idx4], cs2[idx4], cs3, cs4, ex_s[idx4]])
        cb, cs, cv = fuse_kp_smart(bs, ss, 2)
        return (sl_a(cb), sl_a(cs), sl_a(cv), sl_a(h4_at1))

    s1_4p  = mk_s1()
    s1_5pa = mk_s1(ex_e6a_b, ex_e6a_s)
    s1_5pb = mk_s1(ex_e6b_b, ex_e6b_s)
    s1_5pc = mk_s1(ex_e6c_b, ex_e6c_s)

    n2_dir_b, n2_dir_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0, 0)
    n2_box_b, n2_box_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0, 1)
    s2_dir = (sl_a(n2_dir_b), sl_a(n2_dir_s), sl_a(h1["atr14"]))
    s2_box = (sl_a(n2_box_b), sl_a(n2_box_s), sl_a(h1["atr14"]))

    specs = [
        # (lbl, s1, r1_u, r1_p, s2, tp2, be2, tr2_t, tr2_d, r2_u, r2_p, swm, lms, strs)
        # 1. 5-Pillar Global Pos<=2 Standalone vs 4P
        ("4P_SMART_BE2          [1xSwFr]", s1_4p,  200.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.000, 0.0, 150, 1.0),
        ("5P_Plus_E6A_DualTh    [1xSwFr]", s1_5pa, 200.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.000, 0.0, 150, 1.0),
        ("5P_Plus_E6B_OLS_R2    [1xSwFr]", s1_5pb, 200.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.000, 0.0, 150, 1.0),
        ("5P_Plus_E6C_KaufER    [1xSwFr]", s1_5pc, 200.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.000, 0.0, 150, 1.0),
        # 2. N2 Directional vs True 1v1 Asian-Box Hedge + Intraday TP/Trail Audit
        ("N2_Dir_BE20           [1xSwFr]", s1_4p,    0.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("N2_1v1_ASIAN_BOX      [1xSwFr]", s1_4p,    0.0, 0.000, s2_box, 0.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("N2_Dir_TP4.0A_BE20    [1xSwFr]", s1_4p,    0.0, 0.000, s2_dir, 4.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("N2_Dir_Trail2.5_1.5A  [1xSwFr]", s1_4p,    0.0, 0.000, s2_dir, 0.0, 2.0, 2.5, 1.5, 150.0, 0.000, 0.0, 150, 1.0),
        # 3. Full DUAL-1v1-HEDGE Champion (BOTH Sleeves Equal-Lot 1v1!) vs Directional N2 Champion
        ("CHAMP_200_150_DirN2   [1xSwFr]", s1_4p,  200.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_200_150_DUAL1v1 [1xSwFr]", s1_4p,  200.0, 0.000, s2_box, 0.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_200_150_DUAL1v1 [2xHRSH]", s1_4p,  200.0, 0.000, s2_box, 0.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 300, 2.0),
        ("CHAMP_5PC + N2_BE20   [1xSwFr]", s1_5pc, 200.0, 0.000, s2_dir, 0.0, 2.0, 0.0, 0.0, 150.0, 0.000, 0.0, 150, 1.0),
        # 4. Exact Real-Tick Compounding Frontier on CHAMP_200_150 (Ratio 4:3 -> 0.8/0.6, 1.2/0.9, 1.6/1.2, 2.0/1.5, 2.4/1.8%)
        ("COMP_0.8%_0.6%        [SwFr  ]", s1_4p,    0.0, 0.008, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.006, 0.0, 150, 1.0),
        ("COMP_1.2%_0.9%        [SwFr  ]", s1_4p,    0.0, 0.012, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.009, 0.0, 150, 1.0),
        ("COMP_1.6%_1.2%        [SwFr  ]", s1_4p,    0.0, 0.016, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.012, 0.0, 150, 1.0),
        ("COMP_2.0%_1.5%        [SwFr  ]", s1_4p,    0.0, 0.020, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.015, 0.0, 150, 1.0),
        ("COMP_2.4%_1.8%        [SwFr  ]", s1_4p,    0.0, 0.024, s2_dir, 0.0, 2.0, 0.0, 0.0,   0.0, 0.018, 0.0, 150, 1.0),
    ]

    states = {}
    for sp in specs:
        st0 = np.zeros(32, dtype=np.float64); st0[28] = 10000.0
        states[sp[0]] = {
            "s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "pnls": []
        }

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]
            for lbl, s1t, r1u, r1p, s2t, tp2, be2, tr2t, tr2d, r2u, r2p, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, trp = replay_r21_dual_ticks(
                    ts_ms, bid, ask, m_ets,
                    s1t[0][msk], s1t[1][msk], s1t[2][msk], s1t[3][msk], 2.5, 0.35, 2.0, r1u, r1p,
                    s2t[0][msk], s2t[1][msk], s2t[2][msk], 2.5, tp2, be2, tr2t, tr2d, r2u, r2p,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w
                if len(trp) > 0: st["pnls"].append(trp)

    r21bc = {}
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
            "mc_pos": float(100.0 * (boots > 0).mean()),
            "m_eq": [float(x) for x in st["m_eq"]], "m_pnl": [float(x) for x in m_pnl],
        }
        r21bc[lbl] = res
        log(f"  {lbl:32s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | WR={res['wr']:4.1f}% | MC={res['mc_pos']:5.1f}%")

    # [R21_C] 10,000-PATH BLOCK-BOOTSTRAP (block=3 trades) RISK-OF-RUIN & DRAWDOWN FRONTIER ON CHAMPION!
    log("\n[R21_C] 10,000-PATH BLOCK-BOOTSTRAP (block=3 trades) RISK-OF-DRAWDOWN FRONTIER ON CHAMP_200_150_DirN2!")
    base_tr = np.concatenate(states["CHAMP_200_150_DirN2   [1xSwFr]"]["pnls"])
    n_t = len(base_tr); blk_sz = 3; n_blks = n_t // blk_sz
    blocks = base_tr[:n_blks * blk_sz].reshape(n_blks, blk_sz)
    for scale_lbl, scale_f in [("0.5x ($100/$75)", 0.50), ("0.75x ($150/$112)", 0.75), ("1.0x ($200/$150)", 1.00), ("1.25x ($250/$187)", 1.25), ("1.5x ($300/$225)", 1.50)]:
        idx_b = rng.integers(0, n_blks, size=(10000, n_blks))
        paths = blocks[idx_b].reshape(10000, n_blks * blk_sz) * scale_f
        cum = 10000.0 + np.cumsum(paths, axis=1)
        pks = np.maximum.accumulate(np.hstack([np.full((10000, 1), 10000.0), cum]), axis=1)[:, 1:]
        dds_pct = 100.0 * np.max((pks - cum) / np.maximum(1.0, pks), axis=1)
        fin_net = cum[:, -1] - 10000.0
        log(f"  Scale {scale_lbl:18s} | MedNet=${np.median(fin_net):+7.0f} (p05=${np.percentile(fin_net,5):+6.0f}, p95=${np.percentile(fin_net,95):+7.0f}) | "
            f"MedDD={np.median(dds_pct):4.1f}% | P(DD>20%)={100*(dds_pct>20).mean():4.1f}% | P(DD>30%)={100*(dds_pct>30).mean():4.1f}%")

    log(f"\nRound 21 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    with open("/content/hedge_1v1_r21_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r21_results.json", "w") as f:
        json.dump({"r21a": r21a, "r21bc": r21bc}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("CHAMP_200_150_DirN2   [1xSwFr]", "#1976D2", "-", 2.6),
        ("CHAMP_200_150_DUAL1v1 [1xSwFr]", "#00897B", "--", 2.2),
        ("CHAMP_5PC + N2_BE20   [1xSwFr]", "#7B1FA2", "-.", 2.2),
        ("COMP_1.6%_1.2%        [SwFr  ]", "#2E7D32", "-", 2.6),
        ("COMP_2.0%_1.5%        [SwFr  ]", "#E65100", "-", 2.6),
    ]:
        axes[0].plot(x_m, r21bc[lbl]["m_eq"], label=f"{lbl.strip()} (${r21bc[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 21 Exact Millisecond Real-Tick OOS: Dual-1v1 & Compounding Frontier")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Shared-Account Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    c_lbls = ["0.8/0.6%", "1.2/0.9%", "1.6/1.2%", "2.0/1.5%", "2.4/1.8%"]
    c_keys = ["COMP_0.8%_0.6%        [SwFr  ]", "COMP_1.2%_0.9%        [SwFr  ]", "COMP_1.6%_1.2%        [SwFr  ]", "COMP_2.0%_1.5%        [SwFr  ]", "COMP_2.4%_1.8%        [SwFr  ]"]
    c_nets = [r21bc[k]["net"] for k in c_keys]; c_dds = [r21bc[k]["dd_pct"] for k in c_keys]
    ax2 = axes[1].twinx()
    axes[1].bar(c_lbls, c_nets, color="#2E7D32", alpha=0.75, label="2-Yr Net Equity ($)")
    ax2.plot(c_lbls, c_dds, color="#D32F2F", marker="o", lw=2.4, label="Max TickDD (%)")
    axes[1].set_title("Exact Real-Tick Compounding Frontier (2025-2026)")
    axes[1].set_ylabel("Net Profit ($)", color="#2E7D32"); ax2.set_ylabel("Max TickDD (%)", color="#D32F2F")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r21_oos_2025_2026.png", dpi=150)


if __name__ == "__main__":
    main()
