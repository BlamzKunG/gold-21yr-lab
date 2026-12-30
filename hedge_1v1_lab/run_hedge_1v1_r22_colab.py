#!/usr/bin/env python3
"""
ROUND 22:
  [R22_A] N2_TP PLATEAU AUDIT (OFF / 3.0A / 3.5A / 4.0A / 4.5A / 5.0A) ACROSS 7-YR EXNESS (2020-2026)
          + ULTIMATE CHAMPION `CHAMP_200_150_TP4` (`4P_SMART_BE2 + N2_TP4.0A_BE20`) ON EXACT REAL TICKS (1x / 2x / Comp)!
  [R22_B] 21-YEAR & REAL-TICK LONG vs SHORT FORENSIC ATTRIBUTION + ASYMMETRIC SHORT-CAPTURE HYPOTHESIS!
  [R22_C] ZERO-RE-TUNING CROSS-ASSET GENERALIZATION PROOF ON OFFICIAL EXNESS `XAGUSD` (SILVER) & `EURUSD` (2025-2026)!
Runs on `hedge_tick_lab3`.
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
def agg_bars_from_ticks(ts_ms, bid, ask, bar_ms):
    n = len(ts_ms)
    if n == 0: return (np.zeros(0, np.int64), np.zeros((0, 6), np.float64))
    b0 = ts_ms[0] // bar_ms; b1 = ts_ms[n - 1] // bar_ms
    max_b = int(b1 - b0 + 2)
    out_ts = np.empty(max_b, np.int64); out_v = np.empty((max_b, 6), np.float64)
    nb = 0; cur_b = ts_ms[0] // bar_ms
    o = h = l = c = bid[0]; sp0 = ask[0] - bid[0]; sp_sum = sp0; sp_max = sp0; cnt = 1
    for i in range(1, n):
        bk = ts_ms[i] // bar_ms; bv = bid[i]; sp = ask[i] - bv
        if bk != cur_b:
            out_ts[nb] = cur_b * bar_ms
            out_v[nb, 0] = o; out_v[nb, 1] = h; out_v[nb, 2] = l; out_v[nb, 3] = c
            out_v[nb, 4] = sp_sum / cnt; out_v[nb, 5] = sp_max
            nb += 1; cur_b = bk; o = h = l = c = bv; sp_sum = sp; sp_max = sp; cnt = 1
        else:
            if bv > h: h = bv
            if bv < l: l = bv
            c = bv; sp_sum += sp
            if sp > sp_max: sp_max = sp
            cnt += 1
    out_ts[nb] = cur_b * bar_ms
    out_v[nb, 0] = o; out_v[nb, 1] = h; out_v[nb, 2] = l; out_v[nb, 3] = c
    out_v[nb, 4] = sp_sum / cnt; out_v[nb, 5] = sp_max
    nb += 1
    return out_ts[:nb], out_v[:nb]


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
        sp_ok = (use_sp_gate == 0) or ((sp[i] / max(1e-9, atr[i])) <= 0.15)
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
        at = max(1e-9, atr[i]); slp = (ema_fast[i] - ema_fast[i - 5]) / at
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
                rng = box_hi - box_lo; at = max(1e-9, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at:
                    if c[i] > box_hi and c[i] > h4_ema50[i]: bs = 1; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]: ss = 1; traded_day = 1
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
def sim_bar_asym(o, h, l, c, ref_atr, sp_real, blk, dow, sday, ym,
                 cb_a, cs_a, conv_a, use_conv, sl_atr, tp_long, tp_short, be_long, be_short, drift_rebal,
                 risk_usd, swap_mult, stress, i_start, i_end):
    """Universal scale-invariant bar simulator (works identically for Gold $2500, Silver $30, EURUSD $1.10!)."""
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_sw = 0.0; s_be = 0
    long_pnl = 0.0; short_pnl = 0.0; n_l = 0; n_s = 0; w_l = 0; w_s = 0

    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = ref_atr[b]; px_ref = c[b]
        comm_half = 0.000014 * px_ref * stress
        sw_l = -0.000048 * px_ref * stress * swap_mult
        sw_s = -0.000008 * px_ref * stress * swap_mult
        slp = 0.015 * at * stress
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]; cv = conv_a[b - 1] if use_conv == 1 else 1.0
            tgt_oz = (risk_usd * cv) / max(1e-9, sl_atr * at)
            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1e-9, tgt_oz) > drift_rebal:
                    pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    bal += pb + ps; long_pnl += pb; short_pnl += ps; n_l += 1; n_s += 1
                    if pb > 0: w_l += 1
                    if ps > 0: w_s += 1
                    b_on = s_on = b_be = s_be = 0; b_sl = b_tp = s_sl = s_tp = b_sw = s_sw = 0.0
            if (cb == -1 or cb == 2) and b_on == 1:
                pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; long_pnl += pb; n_l += 1
                if pb > 0: w_l += 1
                b_on = b_be = 0; b_sl = b_tp = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; short_pnl += ps; n_s += 1
                if ps > 0: w_s += 1
                s_on = s_be = 0; s_sl = s_tp = s_sw = 0.0
            if b_on == 0 and s_on == 0: coz = tgt_oz
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = b_sl = b_tp = 0.0; b_be = 0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = s_sl = s_tp = 0.0; s_be = 0; bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0 and b_sl <= 0.0:
                b_sl = o[b] - sl_atr * at; b_tp = (o[b] + tp_long * at) if tp_long > 0.0 else 0.0; b_be = 0
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0:
                s_sl = o[b] + sl_atr * at; s_tp = (o[b] - tp_short * at) if tp_short > 0.0 else 0.0; s_be = 0
            elif b_on == 1 and s_on == 1:
                b_sl = b_tp = s_sl = s_tp = 0.0; b_be = s_be = 0
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pb = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; long_pnl += pb; n_l += 1
                if pb > 0: w_l += 1
                b_on = b_be = 0; b_sl = b_tp = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                pb = (b_tp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; long_pnl += pb; n_l += 1
                if pb > 0: w_l += 1
                b_on = b_be = 0; b_sl = b_tp = b_sw = 0.0
            elif be_long > 0.0 and b_be == 0 and (h[b] - b_px) >= be_long * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ps = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; short_pnl += ps; n_s += 1
                if ps > 0: w_s += 1
                s_on = s_be = 0; s_sl = s_tp = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                ps = (s_px - s_tp) * s_oz + s_sw - comm_half * s_oz
                bal += ps; short_pnl += ps; n_s += 1
                if ps > 0: w_s += 1
                s_on = s_be = 0; s_sl = s_tp = s_sw = 0.0
            elif be_short > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_short * at:
                cand = s_px - 0.10 * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
                s_be = 1
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, ym[i_start:i_end]), (long_pnl, short_pnl, n_l, n_s, 100.0*w_l/max(1,n_l), 100.0*w_s/max(1,n_s))


@njit
def replay_r22_champ_ticks(
    ts_ms, bid, ask, exec_ts,
    cb1, cs1, cv1, at1, sl1, dr1, be1_l, be1_s, tp1_s, r1_u, r1_p,
    cb2, cs2, at2, sl2, tp2_l, tp2_s, be2_t, r2_u, r2_p,
    swap_mult, lat_ms, stress, st_arr
):
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_tp, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], st_arr[11], int(st_arr[12])
    b2_on, b2_px, b2_oz, b2_sl, b2_tp, b2_sw, b2_be = int(st_arr[13]), st_arr[14], st_arr[15], st_arr[16], st_arr[17], st_arr[18], int(st_arr[19])
    s2_on, s2_px, s2_oz, s2_sl, s2_tp, s2_sw, s2_be = int(st_arr[20]), st_arr[21], st_arr[22], st_arr[23], st_arr[24], st_arr[25], int(st_arr[26])
    bal = st_arr[27]; last_sday = int(st_arr[28]); last_dow = int(st_arr[29])
    cur_at1 = st_arr[30] if st_arr[30] > 0 else (at1[0] if nb > 0 else 20.0)
    cur_at2 = st_arr[31] if st_arr[31] > 0 else (at2[0] if nb > 0 else 8.0)

    n_cl = 0; n_w = 0; long_net = 0.0; short_net = 0.0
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
                        bal += pb + ps; long_net += pb; short_net += ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        if n_tr < 1020: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b1_on = s1_on = b1_be = s1_be = 0; b1_sl = s1_sl = s1_tp = b1_sw = s1_sw = 0.0
                if (c_b == -1 or c_b == 2) and b1_on == 1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                    bal += pb; long_net += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
                if (c_s == -1 or c_s == 2) and s1_on == 1:
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                    bal += ps; short_net += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s1_on = s1_be = 0; s1_sl = s1_tp = s1_sw = 0.0
                coz1 = tgt1 if (b1_on == 0 and s1_on == 0) else (b1_oz if b1_on == 1 else s1_oz)
                if (c_b == 1 or c_b == 2) and b1_on == 0:
                    b1_px = ak; b1_oz = coz1; b1_on = 1; b1_sw = b1_sl = 0.0; b1_be = 0; bal -= comm_half * b1_oz
                if (c_s == 1 or c_s == 2) and s1_on == 0:
                    s1_px = bd; s1_oz = coz1; s1_on = 1; s1_sw = s1_sl = s1_tp = 0.0; s1_be = 0; bal -= comm_half * s1_oz
                if b1_on == 1 and s1_on == 0 and b1_sl <= 0.0: b1_sl = bd - sl1 * cur_at1; b1_be = 0
                elif s1_on == 1 and b1_on == 0 and s1_sl <= 0.0:
                    s1_sl = ak + sl1 * cur_at1; s1_tp = (bd - tp1_s * cur_at1) if tp1_s > 0.0 else 0.0; s1_be = 0
                elif b1_on == 1 and s1_on == 1: b1_sl = s1_sl = s1_tp = 0.0; b1_be = s1_be = 0

            if r2_u > 0.0 or r2_p > 0.0:
                c_b2 = cb2[bp]; c_s2 = cs2[bp]; cur_at2 = at2[bp]
                rk2 = (cur_eq * r2_p) if r2_p > 0.0 else r2_u
                tgt2 = max(1.0, min(150.0, np.floor(rk2 / max(1e-6, sl2 * cur_at2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; long_net += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = b2_be = 0; b2_sl = b2_tp = b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; short_net += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = s2_be = 0; s2_sl = s2_tp = s2_sw = 0.0
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = tgt2; b2_on = 1; b2_sw = 0.0; b2_sl = bd - sl2 * cur_at2
                    b2_tp = (ak + tp2_l * cur_at2) if tp2_l > 0.0 else 0.0; b2_be = 0; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = tgt2; s2_on = 1; s2_sw = 0.0; s2_sl = ak + sl2 * cur_at2
                    s2_tp = (bd - tp2_s * cur_at2) if tp2_s > 0.0 else 0.0; s2_be = 0; bal -= comm_half * s2_oz
            bp += 1

        # Tick SL / TP / BE checks
        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                bal += pb; long_net += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
            elif be1_l > 0.0 and b1_be == 0 and (bd - b1_px) >= be1_l * cur_at1:
                cand = b1_px + 0.10 * cur_at1
                if cand > b1_sl: b1_sl = cand
                b1_be = 1
        elif s1_on == 1 and b1_on == 0:
            if (s1_sl > 0.0 and ak >= s1_sl) or (s1_tp > 0.0 and ak <= s1_tp):
                ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                bal += ps; short_net += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = s1_be = 0; s1_sl = s1_tp = s1_sw = 0.0
            elif be1_s > 0.0 and s1_be == 0 and (s1_px - ak) >= be1_s * cur_at1:
                cand = s1_px - 0.10 * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1

        if b2_on == 1:
            if (b2_sl > 0.0 and bd <= b2_sl) or (b2_tp > 0.0 and bd >= b2_tp):
                pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                bal += pb; long_net += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = b2_be = 0; b2_sl = b2_tp = b2_sw = 0.0
            elif be2_t > 0.0 and b2_be == 0 and (bd - b2_px) >= be2_t * cur_at2:
                cand = b2_px + 0.10 * cur_at2
                if cand > b2_sl: b2_sl = cand
                b2_be = 1
        if s2_on == 1:
            if (s2_sl > 0.0 and ak >= s2_sl) or (s2_tp > 0.0 and ak <= s2_tp):
                ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                bal += ps; short_net += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = s2_be = 0; s2_sl = s2_tp = s2_sw = 0.0
            elif be2_t > 0.0 and s2_be == 0 and (s2_px - ak) >= be2_t * cur_at2:
                cand = s2_px - 0.10 * cur_at2
                if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand
                s2_be = 1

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
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_tp, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_tp, b2_sw, b2_be, s2_on, s2_px, s2_oz, s2_sl, s2_tp, s2_sw, s2_be,
        bal, last_sday, last_dow, cur_at1, cur_at2
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, long_net, short_net, tr_pnls[:n_tr]


def fetch_cross_asset_bars(symbol: str, years=(2024, 2025, 2026)):
    """Download Official Exness Real-Tick ZIPs for XAGUSD / EURUSD (2024-2026) and aggregate exact H1 & H4 bars!"""
    out_dir = f"/content/exness_{symbol.lower()}"
    os.makedirs(out_dir, exist_ok=True)
    yms = [(y, m) for y in years for m in range(1, 13)]

    def dl_one(ym):
        y, m = ym
        fn = f"Exness_{symbol}_Raw_Spread_{y:04d}_{m:02d}.zip"
        lp = os.path.join(out_dir, fn)
        if os.path.exists(lp) and os.path.getsize(lp) > 20_000: return lp
        url = f"https://ticks.ex2archive.com/ticks/{symbol}_Raw_Spread/{y:04d}/{m:02d}/{fn}"
        for att in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=45) as r: raw = r.read()
                with open(lp + ".tmp", "wb") as f: f.write(raw)
                os.replace(lp + ".tmp", lp)
                return lp
            except Exception:
                time.sleep(1.5 * (att + 1))
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        paths = [p for p in ex.map(dl_one, yms) if p is not None]
    if len(paths) < 12:
        return None

    _t = np.array([0, 1000, 2000], np.int64); _b = np.array([1.0, 1.1, 1.2], np.float64)
    _ = agg_bars_from_ticks(_t, _b, _b + 0.001, 3600000)

    buckets = {"h1": ([], []), "h4": ([], [])}
    def proc(zp):
        ts, bd, ak = parse_month_ticks(zp)
        return {"h1": agg_bars_from_ticks(ts, bd, ak, 3_600_000), "h4": agg_bars_from_ticks(ts, bd, ak, 14_400_000)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(proc, paths):
            for tf in ("h1", "h4"):
                buckets[tf][0].append(res[tf][0]); buckets[tf][1].append(res[tf][1])

    out = {}
    for tf in ("h1", "h4"):
        ts_c = np.concatenate(buckets[tf][0]); v_c = np.concatenate(buckets[tf][1])
        df = pd.DataFrame(v_c, columns=["o","h","l","c","sp","sp_max"]); df["ts_ms"] = ts_c
        df = df.groupby("ts_ms", as_index=False).agg(o=("o","first"), h=("h","max"), l=("l","min"), c=("c","last"), sp=("sp","mean")).sort_values("ts_ms").reset_index(drop=True)
        dt = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
        o, h, l, c = df["o"].to_numpy(), df["h"].to_numpy(), df["l"].to_numpy(), df["c"].to_numpy()
        pc = np.concatenate([[c[0]], c[:-1]])
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        out[tf] = {
            "o": o, "h": h, "l": l, "c": c, "sp": np.maximum(1e-6, df["sp"].to_numpy()),
            "atr5": pd.Series(tr).rolling(5, min_periods=1).mean().to_numpy(),
            "atr14": pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy(),
            "atr50": pd.Series(tr).rolling(50, min_periods=1).mean().to_numpy(),
            "hr": dt.dt.hour.to_numpy(np.int32), "dow": dt.dt.dayofweek.to_numpy(np.int32),
            "yr": dt.dt.year.to_numpy(np.int32), "ym": (dt.dt.year * 100 + dt.dt.month).to_numpy(np.int32),
            "ts_ms": df["ts_ms"].to_numpy(np.int64),
            "sday": ((df["ts_ms"].to_numpy(np.int64) // 1000 + 7200) // 86400).astype(np.int32),
            "blk": ((dt.dt.hour >= 21) & (dt.dt.hour <= 22)).astype(np.int8).to_numpy(),
        }
    return out


def build_4p_n2(h1, h4, use_sp_gate=1):
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)
    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], use_sp_gate)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    cb_sm, cs_sm, cv_sm = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, 2)
    n2_b, n2_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0)
    return cb_sm, cs_sm, cv_sm, n2_b, n2_s, h4["atr14"][idx4]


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
    log("ROUND 22: N2_TP PLATEAU + LONG/SHORT FORENSIC ATTRIBUTION + ZERO-RETUNE CROSS-ASSET PROOF (XAGUSD SILVER & EURUSD!)")
    log("=" * 128)

    # [R22_A] N2_TP Plateau across 7-Year Exness (2020-2024 IS vs 2025-2026 OOS)
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["h1", "h4"]}
    h1 = bdata["h1"]; h4 = bdata["h4"]
    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])
    ones_h1 = np.ones(len(h1["c"]), np.float64)
    cb_sm, cs_sm, cv_sm, n2_b, n2_s, h4_at1 = build_4p_n2(h1, h4, use_sp_gate=1)

    log("\n[R22_A] N2_SessionORB TP PLATEAU AUDIT ON EXNESS REAL-SPREAD BARS (2020-2024 IS vs 2025-2026 OOS, BE=2.0A)")
    r22a = {}
    for tp_k in [0.0, 3.0, 3.5, 4.0, 4.5, 5.0]:
        _, st_is, ls_is = sim_bar_asym(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], n2_b, n2_s, ones_h1, 0, 2.5, tp_k, tp_k, 2.0, 2.0, 0.0, 150.0, 1.0, 1.0, 210, os0)
        _, st_oo, ls_oo = sim_bar_asym(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], n2_b, n2_s, ones_h1, 0, 2.5, tp_k, tp_k, 2.0, 2.0, 0.0, 150.0, 1.0, 1.0, os0, os1)
        lbl = f"N2_TP={('OFF' if tp_k==0 else f'{tp_k:.1f}A')}"
        log(f"  {lbl:12s} | IS(20-24): Net=${st_is[0]:+6.0f} RoM={st_is[2]:4.2f} PF={st_is[3]:4.2f} (L:${ls_is[0]:+5.0f}, S:${ls_is[1]:+5.0f}) | "
            f"OOS(25-26): Net=${st_oo[0]:+6.0f} RoM={st_oo[2]:4.2f} PF={st_oo[3]:4.2f} (L:${ls_oo[0]:+5.0f}, S:${ls_oo[1]:+5.0f})")
        r22a[lbl] = {"is": float(st_is[0]), "oos": float(st_oo[0]), "oos_rom": float(st_oo[2])}

    # [R22_B] 21-YEAR LONG vs SHORT FORENSIC ATTRIBUTION & ASYMMETRIC SHORT-CAPTURE TEST (2004-2024)
    log("\n[R22_B] 21-YEAR LONG vs SHORT FORENSIC ATTRIBUTION & ASYMMETRIC SHORT-CAPTURE AUDIT (2004-2024)")
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    m_cb_sm, m_cs_sm, m_cv_sm, m_n2_b, m_n2_s, m_h4at = build_4p_n2(mh1, mh4, use_sp_gate=0)
    for tag, tp_s, be_s in [("SYM_Baseline  (S_TP=OFF, S_BE=2.0A)", 0.0, 2.0), ("ASYM_ShortBE  (S_TP=OFF, S_BE=1.5A)", 0.0, 1.5), ("ASYM_ShortTP5 (S_TP=5.0A, S_BE=1.5A)", 5.0, 1.5), ("ASYM_ShortTP4 (S_TP=4.0A, S_BE=1.5A)", 4.0, 1.5)]:
        _, st_m, ls_m = sim_bar_asym(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4at, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"], m_cb_sm, m_cs_sm, m_cv_sm, 1, 2.5, 0.0, tp_s, 2.0, be_s, 0.35, 200.0, 0.0, 1.0, idx_2004, idx_2025)
        log(f"  {tag:38s} | 21y:${st_m[0]:+7.0f} DD:${st_m[1]:5.0f} RoM={st_m[2]:4.2f} PF={st_m[3]:4.2f} | "
            f"Long:${ls_m[0]:+7.0f} (n={ls_m[2]:4d}, WR={ls_m[4]:4.1f}%) | Short:${ls_m[1]:+6.0f} (n={ls_m[3]:4d}, WR={ls_m[5]:4.1f}%)")

    # [R22_C] ZERO-RE-TUNING CROSS-ASSET GENERALIZATION PROOF ON OFFICIAL EXNESS XAGUSD (SILVER) & EURUSD (2025-2026)!
    log("\n[R22_C] ZERO-RE-TUNING CROSS-ASSET GENERALIZATION PROOF (EXNESS OFFICIAL TICKS 2025-2026: XAGUSD SILVER & EURUSD!)")
    r22c = {}
    for sym in ["XAGUSD", "EURUSD"]:
        t_ca = time.time()
        ca = fetch_cross_asset_bars(sym, years=(2024, 2025, 2026))
        if ca is None:
            log(f"  {sym}: Download unavailable on ex2archive, skipped.")
            continue
        ch1, ch4 = ca["h1"], ca["h4"]
        c_os0 = max(210, int(np.argmax(ch1["yr"] >= 2025))); c_os1 = len(ch1["c"])
        c_cb_sm, c_cs_sm, c_cv_sm, c_n2_b, c_n2_s, c_h4at = build_4p_n2(ch1, ch4, use_sp_gate=1)
        ones_c = np.ones(len(ch1["c"]), np.float64)
        eq_c1, st_c1, ls_c1 = sim_bar_asym(ch1["o"], ch1["h"], ch1["l"], ch1["c"], c_h4at, ch1["sp"], ch1["blk"], ch1["dow"], ch1["sday"], ch1["ym"], c_cb_sm, c_cs_sm, c_cv_sm, 1, 2.5, 0.0, 0.0, 2.0, 2.0, 0.35, 200.0, 0.0, 1.0, c_os0, c_os1)
        eq_c2, st_c2, ls_c2 = sim_bar_asym(ch1["o"], ch1["h"], ch1["l"], ch1["c"], ch1["atr14"], ch1["sp"], ch1["blk"], ch1["dow"], ch1["sday"], ch1["ym"], c_n2_b, c_n2_s, ones_c, 0, 2.5, 4.0, 4.0, 2.0, 2.0, 0.0, 150.0, 1.0, 1.0, c_os0, c_os1)
        eq_cb = 10000.0 + (eq_c1 - 10000.0) + (eq_c2 - 10000.0)
        st_cb = eval_eq_stats(eq_cb, ch1["ym"][c_os0:c_os1])
        eq_cb2x_1, _, _ = sim_bar_asym(ch1["o"], ch1["h"], ch1["l"], ch1["c"], c_h4at, ch1["sp"], ch1["blk"], ch1["dow"], ch1["sday"], ch1["ym"], c_cb_sm, c_cs_sm, c_cv_sm, 1, 2.5, 0.0, 0.0, 2.0, 2.0, 0.35, 200.0, 0.0, 2.0, c_os0, c_os1)
        eq_cb2x_2, _, _ = sim_bar_asym(ch1["o"], ch1["h"], ch1["l"], ch1["c"], ch1["atr14"], ch1["sp"], ch1["blk"], ch1["dow"], ch1["sday"], ch1["ym"], c_n2_b, c_n2_s, ones_c, 0, 2.5, 4.0, 4.0, 2.0, 2.0, 0.0, 150.0, 1.0, 2.0, c_os0, c_os1)
        st_cb2x = eval_eq_stats(10000.0 + (eq_cb2x_1 - 10000.0) + (eq_cb2x_2 - 10000.0), ch1["ym"][c_os0:c_os1])
        log(f"  {sym} (2025-2026 ZERO-RETUNE, fetched in {time.time()-t_ca:.0f}s):")
        log(f"    4P_SMART_BE2   [1xSwFr]: Net=${st_c1[0]:+7.0f} | DD=${st_c1[1]:5.0f} | RoM={st_c1[2]:4.2f} | MPF={st_c1[3]:4.2f} | MCR={st_c1[4]:4.1f}% | (L:${ls_c1[0]:+6.0f}, S:${ls_c1[1]:+6.0f})")
        log(f"    N2_ORB_TP4_BE2 [1xSwap]: Net=${st_c2[0]:+7.0f} | DD=${st_c2[1]:5.0f} | RoM={st_c2[2]:4.2f} | MPF={st_c2[3]:4.2f} | MCR={st_c2[4]:4.1f}% | (L:${ls_c2[0]:+6.0f}, S:${ls_c2[1]:+6.0f})")
        log(f"    COMBINED CHAMP [1x    ]: Net=${st_cb[0]:+7.0f} | DD=${st_cb[1]:5.0f} | RoM={st_cb[2]:4.2f} | MPF={st_cb[3]:4.2f} | MCR={st_cb[4]:4.1f}% | [2x HARSH: ${st_cb2x[0]:+7.0f}, RoM={st_cb2x[2]:4.2f}]!")
        r22c[sym] = {"s1": float(st_c1[0]), "s2": float(st_c2[0]), "comb": float(st_cb[0]), "comb_rom": float(st_cb[2]), "comb_2x": float(st_cb2x[0])}

    # [R22_OOS] EXACT MILLISECOND REAL-TICK OOS (2025-2026) ON XAUUSD: CHAMP_200_150_TP4 + ASYMMETRIC VARIANTS!
    log("\n" + "=" * 128)
    log("[R22_OOS] EXACT MILLISECOND REAL-TICK OOS ON XAUUSD (2025-2026): CHAMP_200_150_TP4 (1x / 2x / Comp / Asym)!")
    log("=" * 128)
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    def sl_a(a): return a[os0 : os1 - 1][keep_all]
    s1 = (sl_a(cb_sm), sl_a(cs_sm), sl_a(cv_sm), sl_a(h4_at1))
    s2 = (sl_a(n2_b), sl_a(n2_s), sl_a(h1["atr14"]))

    specs = [
        # (lbl, be1_l, be1_s, tp1_s, r1_u, r1_p, tp2_l, tp2_s, be2, r2_u, r2_p, swm, lms, strs)
        ("CHAMP_200_150_TP_OFF  [1xSwFr]", 2.0, 2.0, 0.0, 200.0, 0.000, 0.0, 0.0, 2.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_200_150_TP4.0A  [1xSwFr]", 2.0, 2.0, 0.0, 200.0, 0.000, 4.0, 4.0, 2.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_200_150_TP4.0A  [1xSwap]", 2.0, 2.0, 0.0, 200.0, 0.000, 4.0, 4.0, 2.0, 150.0, 0.000, 1.0, 150, 1.0),
        ("CHAMP_200_150_TP4.0A  [2xHRSH]", 2.0, 2.0, 0.0, 200.0, 0.000, 4.0, 4.0, 2.0, 150.0, 0.000, 0.0, 300, 2.0),
        ("CHAMP_200_150_TP3.5A  [1xSwFr]", 2.0, 2.0, 0.0, 200.0, 0.000, 3.5, 3.5, 2.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_200_150_TP4.5A  [1xSwFr]", 2.0, 2.0, 0.0, 200.0, 0.000, 4.5, 4.5, 2.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_ASYM_SBE1.5_TP4 [1xSwFr]", 2.0, 1.5, 0.0, 200.0, 0.000, 4.0, 4.0, 2.0, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_TP4_COMP1.2_0.9 [SwFr  ]", 2.0, 2.0, 0.0,   0.0, 0.012, 4.0, 4.0, 2.0,   0.0, 0.009, 0.0, 150, 1.0),
        ("CHAMP_TP4_COMP1.6_1.2 [SwFr  ]", 2.0, 2.0, 0.0,   0.0, 0.016, 4.0, 4.0, 2.0,   0.0, 0.012, 0.0, 150, 1.0),
        ("CHAMP_TP4_COMP2.0_1.5 [SwFr  ]", 2.0, 2.0, 0.0,   0.0, 0.020, 4.0, 4.0, 2.0,   0.0, 0.015, 0.0, 150, 1.0),
    ]
    states = {}
    for sp in specs:
        st0 = np.zeros(32, dtype=np.float64); st0[27] = 10000.0
        states[sp[0]] = {
            "s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "lnet": 0.0, "snet": 0.0, "pnls": []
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
            for lbl, b1l, b1s, t1s, r1u, r1p, t2l, t2s, b2, r2u, r2p, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, lnet, snet, trp = replay_r22_champ_ticks(
                    ts_ms, bid, ask, m_ets,
                    s1[0][msk], s1[1][msk], s1[2][msk], s1[3][msk], 2.5, 0.35, b1l, b1s, t1s, r1u, r1p,
                    s2[0][msk], s2[1][msk], s2[2][msk], 2.5, t2l, t2s, b2, r2u, r2p,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w; st["lnet"] += lnet; st["snet"] += snet
                if len(trp) > 0: st["pnls"].append(trp)

    r22_oos = {}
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
            "lnet": float(st["lnet"]), "snet": float(st["snet"]),
            "mc_pos": float(100.0 * (boots > 0).mean()), "m_eq": [float(x) for x in st["m_eq"]],
        }
        r22_oos[lbl] = res
        log(f"  {lbl:32s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"L:${res['lnet']:+6.0f} S:${res['snet']:+6.0f} | MC={res['mc_pos']:5.1f}%")

    log(f"\nRound 22 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    with open("/content/hedge_1v1_r22_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r22_results.json", "w") as f:
        json.dump({"r22a": r22a, "r22c": r22c, "r22_oos": r22_oos}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("CHAMP_200_150_TP_OFF  [1xSwFr]", "#1976D2", "--", 2.0),
        ("CHAMP_200_150_TP4.0A  [1xSwFr]", "#2E7D32", "-", 2.6),
        ("CHAMP_200_150_TP4.0A  [2xHRSH]", "#00897B", "-.", 2.2),
        ("CHAMP_TP4_COMP2.0_1.5 [SwFr  ]", "#E65100", "-", 2.6),
    ]:
        axes[0].plot(x_m, r22_oos[lbl]["m_eq"], label=f"{lbl.strip()} (${r22_oos[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 22 Exact Millisecond Real-Tick OOS: CHAMP_200_150_TP4.0A")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    if len(r22c) > 0:
        syms = ["XAUUSD (Gold)"] + list(r22c.keys())
        vals = [r22_oos["CHAMP_200_150_TP4.0A  [1xSwFr]"]["net"]] + [r22c[s]["comb"] for s in r22c.keys()]
        axes[1].bar(syms, vals, color=["#F9A825", "#78909C", "#1976D2"][:len(syms)])
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_title("ZERO-RE-TUNING Cross-Asset Generalization (2025-2026)")
        axes[1].set_ylabel("2-Year Net Profit ($)"); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r22_oos_2025_2026.png", dpi=150)


if __name__ == "__main__":
    main()
