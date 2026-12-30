#!/usr/bin/env python3
"""
ROUND 23:
  [R23_A] SYMMETRIC `D1 EMA200` MACRO-REGIME HIGH-CONVICTION GUARD ON `4P_SMART_BE2`:
          - When Close > D1 EMA200 (Secular Bull): Long needs v >= +1, Short needs v <= -2 (stays locked 1v1 on weak dips!)
          - When Close < D1 EMA200 (Secular Bear): Short needs v <= -1, Long needs v >= +2 (stays locked 1v1 on dead-cat rips!)
          - Tested across: 21-Yr XAUUSD (2004-2024, all 5 Eras) + Exact Real-Tick OOS XAUUSD (2025-2026) + Zero-Retune XAGUSD Silver!
  [R23_B] OFFICIAL 5-TIMEFRAME SNR MATRIX (M1 / M5 / M15 / H1 / H4 from Official Exness Real Ticks 2025-2026, Constitution 2.2!)
          - Maps exact Edge-to-Friction Curve across M1, M5, M15, H1, H4 for E2_SqzBreak, E3_KeltSlope, E4_SuperTrend (1x & 2x HARSH)!
  [R23_C] DUAL-METAL PORTFOLIO SYNERGY CHECK (`XAUUSD` + `XAGUSD` Zero-Retune Correlation & Combined RoMaD)!
Runs on `hedge_tick_lab3` (uses already-cached XAUUSD & XAGUSD Exness tick ZIPs!).
"""
import concurrent.futures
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
XAG_DIR = "/content/exness_xagusd"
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
def fuse_4p_macro_asym(b1, s1, b2, s2, b3, s3, b4, s4, c, d1_ema, counter_min_v, mode):
    """
    SYMMETRIC MACRO-REGIME HIGH-CONVICTION GUARD:
      - counter_min_v == 1: Baseline (symmetric |v| >= 1 in both directions)
      - counter_min_v == 2:
          If Close > D1_EMA (Macro Bull): Long needs v >= +1, Short needs v <= -2 (stays locked 1v1 on weak dips!)
          If Close < D1_EMA (Macro Bear): Short needs v <= -1, Long needs v >= +2 (stays locked 1v1 on dead-cat bounces!)
      - counter_min_v == 3: Strict Macro Alignment (only trade with D1_EMA unless 3+ pillars agree!)
    """
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    for i in range(n):
        v = ((1 if b1[i] == 1 else 0) - (1 if s1[i] == 1 else 0)
           + (1 if b2[i] == 1 else 0) - (1 if s2[i] == 1 else 0)
           + (1 if b3[i] == 1 else 0) - (1 if s3[i] == 1 else 0)
           + (1 if b4[i] == 1 else 0) - (1 if s4[i] == 1 else 0))
        bull_macro = (c[i] >= d1_ema[i])
        req_b = 1 if bull_macro else counter_min_v
        req_s = counter_min_v if bull_macro else 1
        if v >= req_b:
            cb[i] = 1; cs[i] = -1
            conv[i] = 1.0 if v == 1 else (1.4 if v == 2 else 1.8)
        elif -v >= req_s:
            cb[i] = -1; cs[i] = 1
            conv[i] = 1.0 if -v == 1 else (1.4 if -v == 2 else 1.8)
        else:
            if mode == 2: cb[i] = 1; cs[i] = 1
            else: cb[i] = -1; cs[i] = -1
            conv[i] = 1.0
    return cb, cs, conv


def build_d1_ema_on_h1(h4, h1, span_days):
    df = pd.DataFrame({"ts_ms": h4["ts_ms"], "c": h4["c"], "day": h4["ts_ms"] // 86_400_000})
    g = df.groupby("day", sort=True)
    d1_c = g["c"].last().to_numpy(np.float64)
    d1_ts_close = (g["day"].first().to_numpy(np.int64) + 1) * 86_400_000
    d1_em = calc_ema(d1_c, span_days)
    idx = np.clip(np.searchsorted(d1_ts_close, h1["ts_ms"], side="right") - 1, 0, len(d1_c) - 1)
    return d1_em[idx]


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
def sim_bar_univ(o, h, l, c, ref_atr, sp_real, blk, dow, sday, ym,
                 cb_a, cs_a, conv_a, use_conv, sl_atr, tp_atr, be_trig, drift_rebal,
                 risk_usd, swap_mult, stress, i_start, i_end):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_sw = 0.0; s_be = 0
    n_tr = 0; n_w = 0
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
                    bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    b_on = s_on = b_be = s_be = 0; b_sl = b_tp = s_sl = s_tp = b_sw = s_sw = 0.0
            if (cb == -1 or cb == 2) and b_on == 1:
                pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_tp = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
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
                b_sl = o[b] - sl_atr * at; b_tp = (o[b] + tp_atr * at) if tp_atr > 0.0 else 0.0; b_be = 0
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0:
                s_sl = o[b] + sl_atr * at; s_tp = (o[b] - tp_atr * at) if tp_atr > 0.0 else 0.0; s_be = 0
            elif b_on == 1 and s_on == 1: b_sl = b_tp = s_sl = s_tp = 0.0; b_be = s_be = 0
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pb = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_tp = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                pb = (b_tp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_tp = b_sw = 0.0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ps = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = s_be = 0; s_sl = s_tp = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                ps = (s_px - s_tp) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = s_be = 0; s_sl = s_tp = s_sw = 0.0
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
def replay_r23_dual_ticks(
    ts_ms, bid, ask, exec_ts,
    cb1, cs1, cv1, at1, sl1, dr1, be1, r1_u, r1_p,
    cb2, cs2, at2, sl2, be2, r2_u, r2_p,
    swap_mult, lat_ms, stress, st_arr
):
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16], int(st_arr[17])
    s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be = int(st_arr[18]), st_arr[19], st_arr[20], st_arr[21], st_arr[22], int(st_arr[23])
    bal = st_arr[24]; last_sday = int(st_arr[25]); last_dow = int(st_arr[26])
    cur_at1 = st_arr[27] if st_arr[27] > 0 else (at1[0] if nb > 0 else 20.0)
    cur_at2 = st_arr[28] if st_arr[28] > 0 else (at2[0] if nb > 0 else 8.0)

    n_cl = 0; n_w = 0; t_both = 0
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
            bp += 1

        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
            elif be1 > 0.0 and b1_be == 0 and (bd - b1_px) >= be1 * cur_at1:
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
            elif be1 > 0.0 and s1_be == 0 and (s1_px - ak) >= be1 * cur_at1:
                cand = s1_px - 0.10 * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1

        if b2_on == 1:
            if b2_sl > 0.0 and bd <= b2_sl:
                pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
            elif be2 > 0.0 and b2_be == 0 and (bd - b2_px) >= be2 * cur_at2:
                cand = b2_px + 0.10 * cur_at2
                if cand > b2_sl: b2_sl = cand
                b2_be = 1
        if s2_on == 1:
            if s2_sl > 0.0 and ak >= s2_sl:
                ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
            elif be2 > 0.0 and s2_be == 0 and (s2_px - ak) >= be2 * cur_at2:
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
        if b1_on == 1 and s1_on == 1: t_both += 1

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be, s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be,
        bal, last_sday, last_dow, cur_at1, cur_at2
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, t_both, tr_pnls[:n_tr]


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def build_raw_4p(h1, h4, use_sp_gate):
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
    n2_b, n2_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0)
    return cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, n2_b, n2_s, h4["atr14"][idx4]


def build_tf_dict_from_agg(ts_c, v_c):
    df = pd.DataFrame(v_c, columns=["o","h","l","c","sp","sp_max"]); df["ts_ms"] = ts_c
    df = df.groupby("ts_ms", as_index=False).agg(o=("o","first"), h=("h","max"), l=("l","min"), c=("c","last"), sp=("sp","mean")).sort_values("ts_ms").reset_index(drop=True)
    dt = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    o, h, l, c = df["o"].to_numpy(), df["h"].to_numpy(), df["l"].to_numpy(), df["c"].to_numpy()
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return {
        "o": o, "h": h, "l": l, "c": c, "sp": np.maximum(1e-6, df["sp"].to_numpy()),
        "atr5": pd.Series(tr).rolling(5, min_periods=1).mean().to_numpy(),
        "atr14": pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy(),
        "atr50": pd.Series(tr).rolling(50, min_periods=1).mean().to_numpy(),
        "hr": dt.dt.hour.to_numpy(np.int32), "dow": dt.dt.dayofweek.to_numpy(np.int32),
        "yr": dt.dt.year.to_numpy(np.int32), "ym": (dt.dt.year * 100 + dt.dt.month).to_numpy(np.int32),
        "ts_ms": df["ts_ms"].to_numpy(np.int64),
        "sday": ((df["ts_ms"].to_numpy(np.int64) // 1000 + 7200) // 86400).astype(np.int32),
        "blk": np.asarray((dt.dt.hour >= 21) & (dt.dt.hour <= 22), dtype=np.int8),
    }


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 23: SYMMETRIC D1-EMA200 MACRO-CONVICTION GUARD (21-YR + REAL TICKS + XAGUSD) + OFFICIAL 5-TF MATRIX (M1->H4)!")
    log("=" * 128)

    # [R23_A] 21-YEAR XAUUSD AUDIT OF SYMMETRIC D1-EMA MACRO-CONVICTION GUARD (2004-2024)
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]
    mb1, ms1, mb2, ms2, mb3, ms3, mb4, ms4, _, _, m_h4at = build_raw_4p(mh1, mh4, use_sp_gate=0)
    m_d1_em100 = build_d1_ema_on_h1(mh4, mh1, 100)
    m_d1_em200 = build_d1_ema_on_h1(mh4, mh1, 200)

    log("\n[R23_A1] 21-YEAR XAUUSD AUDIT (2004-2024, SMART_LOCK_BE2 [1xSwFr]): SYMMETRIC D1-EMA MACRO-CONVICTION GUARD!")
    r23a = {}
    for tag, d1_em, cmin in [
        ("BASE_Sym_v>=1      (OFF) ", m_d1_em200, 1),
        ("MACRO_D1_EMA200_v>=2     ", m_d1_em200, 2),
        ("MACRO_D1_EMA200_v>=3     ", m_d1_em200, 3),
        ("MACRO_D1_EMA100_v>=2     ", m_d1_em100, 2),
    ]:
        cb, cs, cv = fuse_4p_macro_asym(mb1, ms1, mb2, ms2, mb3, ms3, mb4, ms4, mh1["c"], d1_em, cmin, 2)
        _, st_a, ntr, wr = sim_bar_univ(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4at, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"], cb, cs, cv, 1, 2.5, 0.0, 2.0, 0.35, 200.0, 0.0, 1.0, idx_2004, idx_2025)
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, se, _, _ = sim_bar_univ(mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4at, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"], cb, cs, cv, 1, 2.5, 0.0, 2.0, 0.35, 200.0, 0.0, 1.0, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {tag:27s} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | TOT:${st_a[0]:+7.0f} DD:${st_a[1]:5.0f} RoM={st_a[2]:4.2f} PF={st_a[3]:4.2f} ({pe}/5) WR={wr:4.1f}%")
        r23a[tag.strip()] = {"eras": enets, "tot": float(st_a[0]), "dd": float(st_a[1]), "romad": float(st_a[2]), "m_pf": float(st_a[3]), "pe": pe}

    # [R23_C] ZERO-RETUNE XAGUSD SILVER CHECK + DUAL-METAL CORRELATION & PORTFOLIO!
    log("\n[R23_C] ZERO-RETUNE XAGUSD SILVER CHECK + DUAL-METAL (XAUUSD + XAGUSD) PORTFOLIO SYNERGY (2025-2026)!")
    xag_zips = sorted([os.path.join(XAG_DIR, f) for f in os.listdir(XAG_DIR) if f.endswith(".zip")]) if os.path.exists(XAG_DIR) else []
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["m15", "h1", "h4"]}
    h1 = bdata["h1"]; h4 = bdata["h4"]; m15 = bdata["m15"]
    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])

    eb1, es1, eb2, es2, eb3, es3, eb4, es4, en2_b, en2_s, e_h4at = build_raw_4p(h1, h4, use_sp_gate=1)
    e_d1_em200 = build_d1_ema_on_h1(h4, h1, 200)
    e_d1_em100 = build_d1_ema_on_h1(h4, h1, 100)

    if len(xag_zips) >= 24:
        _t = np.array([0, 1000, 2000], np.int64); _b = np.array([1.0, 1.1, 1.2], np.float64)
        _ = agg_bars_from_ticks(_t, _b, _b + 0.001, 3600000)
        b_xag = {"h1": ([], []), "h4": ([], [])}
        def px(zp):
            ts, bd, ak = parse_month_ticks(zp)
            return {"h1": agg_bars_from_ticks(ts, bd, ak, 3_600_000), "h4": agg_bars_from_ticks(ts, bd, ak, 14_400_000)}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for res in ex.map(px, xag_zips):
                for tf in ("h1", "h4"): b_xag[tf][0].append(res[tf][0]); b_xag[tf][1].append(res[tf][1])
        xh1 = build_tf_dict_from_agg(np.concatenate(b_xag["h1"][0]), np.concatenate(b_xag["h1"][1]))
        xh4 = build_tf_dict_from_agg(np.concatenate(b_xag["h4"][0]), np.concatenate(b_xag["h4"][1]))
        xos0 = max(210, int(np.argmax(xh1["yr"] >= 2025))); xos1 = len(xh1["c"])
        xb1, xs1, xb2, xs2, xb3, xs3, xb4, xs4, _, _, x_h4at = build_raw_4p(xh1, xh4, use_sp_gate=1)
        x_d1_em200 = build_d1_ema_on_h1(xh4, xh1, 200)
        for cmin in (1, 2):
            xcb, xcs, xcv = fuse_4p_macro_asym(xb1, xs1, xb2, xs2, xb3, xs3, xb4, xs4, xh1["c"], x_d1_em200, cmin, 2)
            eq_x, st_x, _, _ = sim_bar_univ(xh1["o"], xh1["h"], xh1["l"], xh1["c"], x_h4at, xh1["sp"], xh1["blk"], xh1["dow"], xh1["sday"], xh1["ym"], xcb, xcs, xcv, 1, 2.5, 0.0, 2.0, 0.35, 200.0, 0.0, 1.0, xos0, xos1)
            log(f"  XAGUSD Silver 4P_SMART_BE2 (Macro cmin={cmin}): Net=${st_x[0]:+7.0f} | DD=${st_x[1]:5.0f} | RoM={st_x[2]:4.2f} | MPF={st_x[3]:4.2f} | MCR={st_x[4]:4.1f}%")
            if cmin == 1: eq_xag_base = eq_x; ym_xag = xh1["ym"][xos0:xos1]
        # Monthly correlation between XAUUSD & XAGUSD 4P_SMART_BE2
        ecb0, ecs0, ecv0 = fuse_4p_macro_asym(eb1, es1, eb2, es2, eb3, es3, eb4, es4, h1["c"], e_d1_em200, 1, 2)
        eq_au, _, _, _ = sim_bar_univ(h1["o"], h1["h"], h1["l"], h1["c"], e_h4at, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], ecb0, ecs0, ecv0, 1, 2.5, 0.0, 2.0, 0.35, 200.0, 0.0, 1.0, os0, os1)
        m_au = pd.DataFrame({"ym": h1["ym"][os0:os1], "eq": eq_au}).groupby("ym")["eq"].last().diff().fillna(0.0)
        m_ag = pd.DataFrame({"ym": ym_xag, "eq": eq_xag_base}).groupby("ym")["eq"].last().diff().fillna(0.0)
        idx_c = m_au.index.intersection(m_ag.index)
        corr_au_ag = float(m_au.loc[idx_c].corr(m_ag.loc[idx_c]))
        m_comb = m_au.loc[idx_c] + 0.5 * m_ag.loc[idx_c]
        log(f"  Dual-Metal Monthly Corr(XAUUSD, XAGUSD) = {corr_au_ag:+.2f} | Combined (1.0x Gold + 0.5x Silver) Net=${m_comb.sum():+7.0f} | MCR={(m_comb>0).sum()}/{len(m_comb)} ({100*(m_comb>0).mean():.1f}%)")

    # [R23_B] OFFICIAL 5-TIMEFRAME SNR MATRIX (M1 / M5 / M15 / H1 / H4 from Official Exness Real Ticks 2025-2026!)
    log("\n" + "=" * 128)
    log("[R23_B] OFFICIAL 5-TIMEFRAME MATRIX (M1 / M5 / M15 / H1 / H4 — CONSTITUTION 2.2) ON OFFICIAL EXNESS TICKS (2025-2026)!")
    log("=" * 128)
    t_mtf = time.time()
    oos_zips = [os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip") for y in (2025, 2026) for m in range(1, 13)]
    _t = np.array([0, 1000, 2000], np.int64); _b = np.array([2000.0, 2000.1, 2000.2], np.float64)
    _ = agg_bars_from_ticks(_t, _b, _b + 0.1, 60000)
    b_m15 = {"m1": ([], []), "m5": ([], [])}
    def pm15(zp):
        ts, bd, ak = parse_month_ticks(zp)
        return {"m1": agg_bars_from_ticks(ts, bd, ak, 60_000), "m5": agg_bars_from_ticks(ts, bd, ak, 300_000)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(pm15, oos_zips):
            for tf in ("m1", "m5"): b_m15[tf][0].append(res[tf][0]); b_m15[tf][1].append(res[tf][1])
    d_m1 = build_tf_dict_from_agg(np.concatenate(b_m15["m1"][0]), np.concatenate(b_m15["m1"][1]))
    d_m5 = build_tf_dict_from_agg(np.concatenate(b_m15["m5"][0]), np.concatenate(b_m15["m5"][1]))
    log(f"  Built Exact Exness M1 ({len(d_m1['c']):,} bars) & M5 ({len(d_m5['c']):,} bars) in {time.time()-t_mtf:.1f}s!")

    r23b = {}
    tf_map = [("M1", d_m1, 210), ("M5", d_m5, 210), ("M15", m15, int(np.argmax(m15["yr"] >= 2025))), ("H1", h1, os0), ("H4", h4, int(np.argmax(h4["yr"] >= 2025)))]
    for tf_nm, dt_d, s0 in tf_map:
        c = dt_d["c"]; h = dt_d["h"]; l = dt_d["l"]; at = dt_d["atr14"]; sp = dt_d["sp"]
        em20 = calc_ema(c, 20); em100 = calc_ema(c, 100); em200 = calc_ema(c, 200)
        hi8, lo8 = calc_don(h, l, 8); vr = dt_d["atr5"] / np.maximum(1e-9, dt_d["atr50"])
        st45 = calc_supertrend(h, l, c, at, 4.5)
        b_e2, s_e2 = gen_e2_r7a(c, vr, hi8, lo8, em100, sp, at, 1)
        b_e3, s_e3 = gen_e3_keltslope(c, at, em20, em200, 0.8, 1.5, 100)
        b_e4, s_e4 = gen_e4_supertrend(c, st45, em100, 140)
        ones_t = np.ones(len(c), np.float64)
        med_sp_atr = float(np.median(sp[s0:] / np.maximum(1e-6, at[s0:]))) * 100.0
        row_parts = [f"  {tf_nm:3s} (sp/ATR={med_sp_atr:4.1f}%)"]
        r23b[tf_nm] = {"sp_atr_pct": med_sp_atr}
        for enm, eb, es, slk, tpk in [("E2_Sqz", b_e2, s_e2, 2.5, 3.5), ("E3_Kelt", b_e3, s_e3, 3.0, 0.0), ("E4_SupT", b_e4, s_e4, 3.5, 0.0)]:
            _, st1, ntr, _ = sim_bar_univ(dt_d["o"], h, l, c, at, sp, dt_d["blk"], dt_d["dow"], dt_d["sday"], dt_d["ym"], eb, es, ones_t, 0, slk, tpk, 0.0, 0.0, 100.0, 1.0, 1.0, s0, len(c))
            _, st2, _, _   = sim_bar_univ(dt_d["o"], h, l, c, at, sp, dt_d["blk"], dt_d["dow"], dt_d["sday"], dt_d["ym"], eb, es, ones_t, 0, slk, tpk, 0.0, 0.0, 100.0, 1.0, 2.0, s0, len(c))
            row_parts.append(f"{enm}:1x=${st1[0]:+6.0f}(2x=${st2[0]:+6.0f},n={ntr:4d})")
            r23b[tf_nm][enm] = {"net1x": float(st1[0]), "net2x": float(st2[0]), "ntr": int(ntr)}
        log(" | ".join(row_parts))

    # [R23_A2] EXACT MILLISECOND REAL-TICK OOS (2025-2026) ON XAUUSD: SYMMETRIC D1-EMA MACRO GUARD!
    log("\n" + "=" * 128)
    log("[R23_A2] EXACT MILLISECOND REAL-TICK OOS ON XAUUSD (2025-2026): SYMMETRIC D1-EMA MACRO GUARD (STANDALONE & CHAMPION)!")
    log("=" * 128)
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    def sl_a(a): return a[os0 : os1 - 1][keep_all]

    def mk_s1_m(d1_em, cmin):
        cb, cs, cv = fuse_4p_macro_asym(eb1, es1, eb2, es2, eb3, es3, eb4, es4, h1["c"], d1_em, cmin, 2)
        return (sl_a(cb), sl_a(cs), sl_a(cv), sl_a(e_h4at))

    s1_base = mk_s1_m(e_d1_em200, 1)
    s1_m200_2 = mk_s1_m(e_d1_em200, 2)
    s1_m200_3 = mk_s1_m(e_d1_em200, 3)
    s1_m100_2 = mk_s1_m(e_d1_em100, 2)
    s2_n2 = (sl_a(en2_b), sl_a(en2_s), sl_a(h1["atr14"]))

    specs = [
        ("4P_BASE_Sym_v>=1      [1xSwFr]", s1_base,   200.0, 0.000,   0.0, 0.000, 0.0, 150, 1.0),
        ("4P_MACRO200_v>=2      [1xSwFr]", s1_m200_2, 200.0, 0.000,   0.0, 0.000, 0.0, 150, 1.0),
        ("4P_MACRO200_v>=2      [2xHRSH]", s1_m200_2, 200.0, 0.000,   0.0, 0.000, 0.0, 300, 2.0),
        ("4P_MACRO200_v>=3      [1xSwFr]", s1_m200_3, 200.0, 0.000,   0.0, 0.000, 0.0, 150, 1.0),
        ("4P_MACRO100_v>=2      [1xSwFr]", s1_m100_2, 200.0, 0.000,   0.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_BASE + N2_OFF   [1xSwFr]", s1_base,   200.0, 0.000, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_M200v2 + N2_OFF [1xSwFr]", s1_m200_2, 200.0, 0.000, 150.0, 0.000, 0.0, 150, 1.0),
        ("CHAMP_M200v2 + N2_OFF [1xSwap]", s1_m200_2, 200.0, 0.000, 150.0, 0.000, 1.0, 150, 1.0),
        ("CHAMP_M200v2 + N2_OFF [2xHRSH]", s1_m200_2, 200.0, 0.000, 150.0, 0.000, 0.0, 300, 2.0),
        ("CHAMP_M200v2 + N2_OFF [C1.6/12]", s1_m200_2,  0.0, 0.016,   0.0, 0.012, 0.0, 150, 1.0),
    ]
    states = {}
    for sp in specs:
        st0 = np.zeros(29, dtype=np.float64); st0[24] = 10000.0
        states[sp[0]] = {"s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0, "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "tb": 0, "tt": 0, "pnls": []}

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]; nt_m = len(ts_ms)
            for lbl, s1t, r1u, r1p, r2u, r2p, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, tb, trp = replay_r23_dual_ticks(
                    ts_ms, bid, ask, m_ets,
                    s1t[0][msk], s1t[1][msk], s1t[2][msk], s1t[3][msk], 2.5, 0.35, 2.0, r1u, r1p,
                    s2_n2[0][msk], s2_n2[1][msk], s2_n2[2][msk], 2.5, 2.0, r2u, r2p,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["tt"] += nt_m
                if len(trp) > 0: st["pnls"].append(trp)

    r23_oos = {}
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
            "both_pct": float(100.0 * st["tb"] / max(1, st["tt"])),
            "mc_pos": float(100.0 * (boots > 0).mean()), "m_eq": [float(x) for x in st["m_eq"]],
        }
        r23_oos[lbl] = res
        log(f"  {lbl:32s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Both={res['both_pct']:4.1f}% | MC={res['mc_pos']:5.1f}%")

    log(f"\nRound 23 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    with open("/content/hedge_1v1_r23_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r23_results.json", "w") as f:
        json.dump({"r23a": r23a, "r23b": r23b, "r23_oos": r23_oos}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("4P_BASE_Sym_v>=1      [1xSwFr]", "#1976D2", "--", 2.0),
        ("4P_MACRO200_v>=2      [1xSwFr]", "#00897B", "-", 2.4),
        ("CHAMP_BASE + N2_OFF   [1xSwFr]", "#7B1FA2", "--", 2.0),
        ("CHAMP_M200v2 + N2_OFF [1xSwFr]", "#2E7D32", "-", 2.6),
        ("CHAMP_M200v2 + N2_OFF [C1.6/12]", "#E65100", "-", 2.6),
    ]:
        axes[0].plot(x_m, r23_oos[lbl]["m_eq"], label=f"{lbl.strip()} (${r23_oos[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 23 Exact Millisecond Real-Tick OOS: Symmetric D1-EMA200 Macro Guard")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    tfs = ["M1", "M5", "M15", "H1", "H4"]
    x_t = np.arange(len(tfs)); w_b = 0.25
    axes[1].bar(x_t - w_b, [r23b[t]["E2_Sqz"]["net1x"] for t in tfs], w_b, label="E2_Sqz (1x)", color="#1976D2")
    axes[1].bar(x_t,       [r23b[t]["E3_Kelt"]["net1x"] for t in tfs], w_b, label="E3_Kelt (1x)", color="#2E7D32")
    axes[1].bar(x_t + w_b, [r23b[t]["E4_SupT"]["net1x"] for t in tfs], w_b, label="E4_SupT (1x)", color="#E65100")
    axes[1].axhline(0, color="black", lw=0.8); axes[1].set_xticks(x_t); axes[1].set_xticklabels(tfs)
    axes[1].set_title("Official 5-Timeframe SNR Matrix (M1 -> H4, Exness Real Ticks 2025-2026)")
    axes[1].set_ylabel("2-Year Net PnL ($)"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r23_oos_2025_2026.png", dpi=150)


if __name__ == "__main__":
    main()
