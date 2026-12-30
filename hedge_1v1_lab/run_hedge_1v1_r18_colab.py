#!/usr/bin/env python3
"""
ROUND 18:
  [R18_A] BREAKEVEN PLATEAU (1.5A / 2.0A / 2.5A / 3.0A) ACROSS 21 YEARS (2004-2024) + EXACT MILLISECOND REAL-TICK
          BREAKEVEN AUDIT (Testing intrabar shadow wick stop-outs on 80M+ Real Exness Ticks 2025-2026!)
  [R18_B] N2_SessionORB FORENSIC 27-NEIGHBOR PLATEAU (Exness 2020-2024 IS + 2025-2026 Real-Tick OOS 1x & 2x HARSH!)
  [R18_C] ULTIMATE MULTI-HORIZON SHARED-ACCOUNT REAL-TICK SUPER-PORTFOLIOS:
          - 4P_SMART_LOCK_BE (Strict Global Pos<=2 Equal-Lot 1v1 Hedge!)
          - PORT_SMART_BE + N2_ORB (Zero-Churn 1v1 Hedge + Zero-Swap Intraday ORB!)
          - PORT_SMART_BE + D1_Don20 (BOTH 6/6-Era 22.5-Year Engines!)
          - PORT_TRIPLE_CROWN (Intraday ORB + H1/H4 1v1 Hedge + D1 Macro — 3 Orthogonal Horizons!)
          All tested under 1x Swap, 1x SwFree, 2x HARSH+300ms, and 1.5% Compounding on Exact Millisecond Real Ticks!
Runs on `hedge_tick_lab2`.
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
def gen_d1_donchian(c, hi_e, lo_e, hi_x, lo_x, ema50, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(60, n):
        if bs == 0:
            if c[i] > hi_e[i] and c[i] > ema50[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo_x[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if c[i] < lo_e[i] and c[i] < ema50[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi_x[i] or sh >= max_hold: ss = 0; sh = 0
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


def build_d1_from_h4(h4):
    df = pd.DataFrame({
        "ts_ms": h4["ts_ms"], "o": h4["o"], "h": h4["h"], "l": h4["l"], "c": h4["c"],
        "day": (h4["ts_ms"] // 86_400_000)
    })
    g = df.groupby("day", sort=True)
    d1_o = g["o"].first().to_numpy(np.float64); d1_h = g["h"].max().to_numpy(np.float64)
    d1_l = g["l"].min().to_numpy(np.float64); d1_c = g["c"].last().to_numpy(np.float64)
    d1_ts_close = (g["day"].first().to_numpy(np.int64) + 1) * 86_400_000
    pc = np.roll(d1_c, 1); pc[0] = d1_c[0]
    tr = np.maximum(d1_h - d1_l, np.maximum(np.abs(d1_h - pc), np.abs(d1_l - pc)))
    d1_atr14 = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy(np.float64)
    return {"o": d1_o, "h": d1_h, "l": d1_l, "c": d1_c, "atr14": d1_atr14, "ts_close": d1_ts_close}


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
def sim_bar_be(o, h, l, c, ref_atr, sp_real, blk, dow, sday, ym,
               cb_a, cs_a, conv_a, use_conv, sl_atr, drift_rebal, be_trig, be_off,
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
                    b_on = 0; s_on = 0; b_sl = 0.0; s_sl = 0.0; b_sw = 0.0; s_sw = 0.0; b_be = 0; s_be = 0
            if (cb == -1 or cb == 2) and b_on == 1:
                bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = 0; b_sl = 0.0; b_sw = 0.0; b_be = 0
            if (cs == -1 or cs == 2) and s_on == 1:
                bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = 0; s_sl = 0.0; s_sw = 0.0; s_be = 0
            if b_on == 0 and s_on == 0: coz = tgt_oz
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_be = 0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_be = 0; bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = o[b] - sl_atr * at; b_be = 0
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = o[b] + sl_atr * at; s_be = 0
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0; b_be = 0; s_be = 0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                bal += (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = 0; b_sl = 0.0; b_sw = 0.0; b_be = 0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + be_off * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                bal += (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = 0; s_sl = 0.0; s_sw = 0.0; s_be = 0
            elif be_trig > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_trig * at:
                cand = s_px - be_off * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
                s_be = 1

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, ym[i_start:i_end])


@njit
def replay_r18_triple_ticks(
    ts_ms, bid, ask, exec_ts,
    # Sleeve 1: 4P Core (NAT or SMART_LOCK_1v1 + Exact Tick-Level Breakeven!)
    cb1, cs1, cv1, at1, sl1, dr1, be1_trig, be1_off, r1_usd, r1_pct,
    # Sleeve 2: N2 Intraday Session ORB (Zero Swap!)
    cb2, cs2, at2, sl2, r2_usd, r2_pct,
    # Sleeve 3: D1 Macro Donchian20 (6/6-Era Macro!)
    cb3, cs3, at3, sl3, r3_usd, r3_pct,
    swap_mult, lat_ms, stress, st_arr
):
    """
    EXACT MILLISECOND REAL-TICK 3-SLEEVE SHARED-ACCOUNT SIMULATOR ($10,000 Account!):
      - Sleeve 1 has EXACT MILLISECOND TICK-LEVEL BREAKEVEN (`b1_be`, `s1_be` evaluated on every live Bid/Ask tick!)
      - Supports Fixed USD Risk OR Compounding % of Live Mark-to-Market Equity (`r_pct > 0`)!
    st_arr (36 floats):
      [0..11]  Sleeve 1: b_on, b_px, b_oz, b_sl, b_sw, b_be, s_on, s_px, s_oz, s_sl, s_sw, s_be
      [12..21] Sleeve 2: b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw
      [22..31] Sleeve 3: b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw
      [32..35] Account:  bal, last_sday, last_dow, cur_at1
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_sw = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16]
    s2_on, s2_px, s2_oz, s2_sl, s2_sw = int(st_arr[17]), st_arr[18], st_arr[19], st_arr[20], st_arr[21]
    b3_on, b3_px, b3_oz, b3_sl, b3_sw = int(st_arr[22]), st_arr[23], st_arr[24], st_arr[25], st_arr[26]
    s3_on, s3_px, s3_oz, s3_sl, s3_sw = int(st_arr[27]), st_arr[28], st_arr[29], st_arr[30], st_arr[31]
    bal = st_arr[32]; last_sday = int(st_arr[33]); last_dow = int(st_arr[34]); cur_at1 = st_arr[35]
    if cur_at1 <= 0.0: cur_at1 = at1[0] if nb > 0 else 20.0

    n_cl = 0; n_w = 0; t_both = 0; n_be_hits = 0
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
            # --- SLEEVE 1 ---
            if r1_usd > 0.0 or r1_pct > 0.0:
                c_b = cb1[bp]; c_s = cs1[bp]; cv = cv1[bp]; cur_at1 = at1[bp]
                rk1 = (cur_eq * r1_pct * cv) if r1_pct > 0.0 else (r1_usd * cv)
                tgt1 = max(1.0, min(150.0, np.floor(rk1 / max(1e-6, sl1 * cur_at1))))
                if dr1 > 0.0 and c_b == 1 and c_s == 1 and b1_on == 1 and s1_on == 1:
                    if abs(b1_oz - tgt1) / max(1.0, tgt1) > dr1:
                        pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                        ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        if n_tr < 1020: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b1_on = 0; s1_on = 0; b1_sl = 0.0; s1_sl = 0.0; b1_sw = 0.0; s1_sw = 0.0; b1_be = 0; s1_be = 0
                if (c_b == -1 or c_b == 2) and b1_on == 1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b1_on = 0; b1_sl = 0.0; b1_sw = 0.0; b1_be = 0
                if (c_s == -1 or c_s == 2) and s1_on == 1:
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s1_on = 0; s1_sl = 0.0; s1_sw = 0.0; s1_be = 0
                coz1 = tgt1 if (b1_on == 0 and s1_on == 0) else (b1_oz if b1_on == 1 else s1_oz)
                if (c_b == 1 or c_b == 2) and b1_on == 0:
                    b1_px = ak; b1_oz = coz1; b1_on = 1; b1_sw = 0.0; b1_sl = 0.0; b1_be = 0; bal -= comm_half * b1_oz
                if (c_s == 1 or c_s == 2) and s1_on == 0:
                    s1_px = bd; s1_oz = coz1; s1_on = 1; s1_sw = 0.0; s1_sl = 0.0; s1_be = 0; bal -= comm_half * s1_oz
                if b1_on == 1 and s1_on == 0 and b1_sl <= 0.0: b1_sl = bd - sl1 * cur_at1; b1_be = 0
                elif s1_on == 1 and b1_on == 0 and s1_sl <= 0.0: s1_sl = ak + sl1 * cur_at1; s1_be = 0
                elif b1_on == 1 and s1_on == 1: b1_sl = 0.0; s1_sl = 0.0; b1_be = 0; s1_be = 0

            # --- SLEEVE 2 (N2 ORB) ---
            if r2_usd > 0.0 or r2_pct > 0.0:
                c_b2 = cb2[bp]; c_s2 = cs2[bp]; a2 = at2[bp]
                rk2 = (cur_eq * r2_pct) if r2_pct > 0.0 else r2_usd
                tgt2 = max(1.0, min(100.0, np.floor(rk2 / max(1e-6, sl2 * a2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = 0; b2_sl = 0.0; b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = 0; s2_sl = 0.0; s2_sw = 0.0
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = tgt2; b2_on = 1; b2_sw = 0.0; b2_sl = bd - sl2 * a2; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = tgt2; s2_on = 1; s2_sw = 0.0; s2_sl = ak + sl2 * a2; bal -= comm_half * s2_oz

            # --- SLEEVE 3 (D1 Donchian20) ---
            if r3_usd > 0.0 or r3_pct > 0.0:
                c_b3 = cb3[bp]; c_s3 = cs3[bp]; a3 = at3[bp]
                rk3 = (cur_eq * r3_pct) if r3_pct > 0.0 else r3_usd
                tgt3 = max(1.0, min(100.0, np.floor(rk3 / max(1e-6, sl3 * a3))))
                if c_b3 == -1 and b3_on == 1:
                    pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b3_on = 0; b3_sl = 0.0; b3_sw = 0.0
                if c_s3 == -1 and s3_on == 1:
                    ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s3_on = 0; s3_sl = 0.0; s3_sw = 0.0
                if c_b3 == 1 and b3_on == 0:
                    b3_px = ak; b3_oz = tgt3; b3_on = 1; b3_sw = 0.0; b3_sl = bd - sl3 * a3; bal -= comm_half * b3_oz
                if c_s3 == 1 and s3_on == 0:
                    s3_px = bd; s3_oz = tgt3; s3_on = 1; s3_sw = 0.0; s3_sl = ak + sl3 * a3; bal -= comm_half * s3_oz

            bp += 1

        # EXACT MILLISECOND TICK-LEVEL SL & BREAKEVEN CHECKS!
        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = 0; b1_sl = 0.0; b1_sw = 0.0; b1_be = 0
            elif be1_trig > 0.0 and b1_be == 0 and (bd - b1_px) >= be1_trig * cur_at1:
                cand = b1_px + be1_off * cur_at1
                if cand > b1_sl: b1_sl = cand
                b1_be = 1; n_be_hits += 1
        elif s1_on == 1 and b1_on == 0:
            if s1_sl > 0.0 and ak >= s1_sl:
                ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = 0; s1_sl = 0.0; s1_sw = 0.0; s1_be = 0
            elif be1_trig > 0.0 and s1_be == 0 and (s1_px - ak) >= be1_trig * cur_at1:
                cand = s1_px - be1_off * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1; n_be_hits += 1

        if b2_on == 1 and b2_sl > 0.0 and bd <= b2_sl:
            pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
            bal += pb; n_cl += 1
            if pb > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
            b2_on = 0; b2_sl = 0.0; b2_sw = 0.0
        if s2_on == 1 and s2_sl > 0.0 and ak >= s2_sl:
            ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
            bal += ps; n_cl += 1
            if ps > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
            s2_on = 0; s2_sl = 0.0; s2_sw = 0.0

        if b3_on == 1 and b3_sl > 0.0 and bd <= b3_sl:
            pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
            bal += pb; n_cl += 1
            if pb > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
            b3_on = 0; b3_sl = 0.0; b3_sw = 0.0
        if s3_on == 1 and s3_sl > 0.0 and ak >= s3_sl:
            ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
            bal += ps; n_cl += 1
            if ps > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
            s3_on = 0; s3_sl = 0.0; s3_sw = 0.0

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
        if b1_on == 1 and s1_on == 1: t_both += 1

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_sw, s2_on, s2_px, s2_oz, s2_sl, s2_sw,
        b3_on, b3_px, b3_oz, b3_sl, b3_sw, s3_on, s3_px, s3_oz, s3_sl, s3_sw,
        bal, last_sday, last_dow, cur_at1
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, t_both, n_be_hits, tr_pnls[:n_tr]


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def build_core(h1, h4, use_sp_gate):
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
    d1 = build_d1_from_h4(h4); d1_em50 = calc_ema(d1["c"], 50)
    d1_hi20, d1_lo20 = calc_don(d1["h"], d1["l"], 20); d1_hi10, d1_lo10 = calc_don(d1["h"], d1["l"], 10)
    d1_b, d1_s = gen_d1_donchian(d1["c"], d1_hi20, d1_lo20, d1_hi10, d1_lo10, d1_em50, 40)
    idx_d1 = np.clip(np.searchsorted(d1["ts_close"], h1["ts_ms"], side="right") - 1, 0, len(d1["c"]) - 1)
    return {
        "b1": cb1[idx4], "s1": cs1[idx4], "b2": cb2[idx4], "s2": cs2[idx4],
        "b3": cb3, "s3": cs3, "b4": cb4, "s4": cs4,
        "h4_atr": h4["atr14"][idx4], "h4_em50": h4_em50[idx4],
        "d1_b": d1_b[idx_d1], "d1_s": d1_s[idx_d1], "d1_atr": d1["atr14"][idx_d1],
    }


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 18: BREAKEVEN PLATEAU (21-YR + REAL-TICK WICK AUDIT) + N2_ORB 27-NEIGHBOR PLATEAU + MULTI-HORIZON SUPER-PORTFOLIOS!")
    log("=" * 128)

    # 1. [R18_A] 21-Year Breakeven Plateau Check (2004-2024)
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    ms = build_core(mh1, mh4, use_sp_gate=0)
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]
    cb_m_nat, cs_m_nat, cv_m_nat = fuse_4p(ms["b1"], ms["s1"], ms["b2"], ms["s2"], ms["b3"], ms["s3"], ms["b4"], ms["s4"], 0)
    cb_m_sm,  cs_m_sm,  cv_m_sm  = fuse_4p(ms["b1"], ms["s1"], ms["b2"], ms["s2"], ms["b3"], ms["s3"], ms["b4"], ms["s4"], 2)

    log("\n[R18_A] 21-YEAR BREAKEVEN PLATEAU AUDIT (2004-2024, NAT [1xSwap] & SMART_LOCK_BASE135 [1xSwFr & 2xHarsh])")
    r18a = {}
    for arch_lbl, cb, cs, cv, dr, rusd, swm, strs in [
        ("NAT [1xSwap]",       cb_m_nat, cs_m_nat, cv_m_nat, 0.00, 150.0, 1.0, 1.0),
        ("SMART135 [1xSwFr]",  cb_m_sm,  cs_m_sm,  cv_m_sm,  0.35, 200.0, 0.0, 1.0),
        ("SMART135 [2xHarsh]", cb_m_sm,  cs_m_sm,  cv_m_sm,  0.35, 200.0, 0.0, 2.0),
    ]:
        for be_t in [0.0, 1.5, 2.0, 2.5, 3.0]:
            _, st_a = sim_bar_be(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"],
                cb, cs, cv, 1, 2.5, dr, be_t, 0.10, rusd, swm, strs, idx_2004, idx_2025
            )
            enets = []
            for _, y0, y1 in eras:
                j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
                j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
                _, se = sim_bar_be(
                    mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["ym"],
                    cb, cs, cv, 1, 2.5, dr, be_t, 0.10, rusd, swm, strs, j0, j1
                )
                enets.append(float(se[0]))
            pe = sum(1 for x in enets if x > 0)
            tag = f"{arch_lbl} BE={('OFF' if be_t==0 else f'{be_t:.1f}A')}"
            log(f"  {tag:28s} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | TOT:${st_a[0]:+7.0f} DD:${st_a[1]:5.0f} RoM={st_a[2]:4.2f} PF={st_a[3]:4.2f} ({pe}/5)")
            r18a[tag] = {"tot": float(st_a[0]), "dd": float(st_a[1]), "romad": float(st_a[2]), "m_pf": float(st_a[3]), "pe": pe}

    # 2. [R18_B] N2_SessionORB 27-Neighbor Plateau Check on Exness Real-Spread Bars (2020-2024 IS vs 2025-2026 OOS!)
    log("\n[R18_B] N2_SessionORB FORENSIC 27-NEIGHBOR PLATEAU ON EXNESS REAL-SPREAD BARS (2020-2024 IS & 2025-2026 OOS!)")
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["h1", "h4"]}
    h1 = bdata["h1"]; h4 = bdata["h4"]
    es = build_core(h1, h4, use_sp_gate=1)
    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])
    ones_ex = np.ones(len(h1["c"]), np.float64)

    n2_is_pos = 0; n2_oos_pos = 0; n2_oos_2x_pos = 0
    n2_is_vals = []; n2_oos_vals = []; n2_oos_2x_vals = []
    for a_end in [6, 7, 8]:
        for max_rk in [3.0, 4.0, 5.0]:
            for sl_k in [2.0, 2.5, 3.0]:
                nb, ns = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], es["h4_em50"], h1["atr14"], a_end, 20, 0.5, max_rk)
                _, st_is = sim_bar_be(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], nb, ns, ones_ex, 0, sl_k, 0.0, 0.0, 0.0, 100.0, 1.0, 1.0, 210, os0)
                _, st_oo = sim_bar_be(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], nb, ns, ones_ex, 0, sl_k, 0.0, 0.0, 0.0, 100.0, 1.0, 1.0, os0, os1)
                _, st_2x = sim_bar_be(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], nb, ns, ones_ex, 0, sl_k, 0.0, 0.0, 0.0, 100.0, 1.0, 2.0, os0, os1)
                if st_is[0] > 0: n2_is_pos += 1
                if st_oo[0] > 0: n2_oos_pos += 1
                if st_2x[0] > 0: n2_oos_2x_pos += 1
                n2_is_vals.append(st_is[0]); n2_oos_vals.append(st_oo[0]); n2_oos_2x_vals.append(st_2x[0])
    log(f"  N2_SessionORB 27-Neighbor Plateau:")
    log(f"    Exness IS (2020-2024, 1x): {n2_is_pos:2d}/27 ({100*n2_is_pos/27:4.1f}%) profitable | min=${min(n2_is_vals):+6.0f} | med=${np.median(n2_is_vals):+6.0f} | max=${max(n2_is_vals):+6.0f}")
    log(f"    Exness OOS(2025-2026, 1x): {n2_oos_pos:2d}/27 ({100*n2_oos_pos/27:4.1f}%) profitable | min=${min(n2_oos_vals):+6.0f} | med=${np.median(n2_oos_vals):+6.0f} | max=${max(n2_oos_vals):+6.0f}")
    log(f"    Exness OOS(2025-2026, 2x): {n2_oos_2x_pos:2d}/27 ({100*n2_oos_2x_pos/27:4.1f}%) profitable | min=${min(n2_oos_2x_vals):+6.0f} | med=${np.median(n2_oos_2x_vals):+6.0f} | max=${max(n2_oos_2x_vals):+6.0f}")

    # 3. [R18_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): BREAKEVEN WICK AUDIT + MULTI-HORIZON SUPER-PORTFOLIOS!
    log("\n" + "=" * 128)
    log("[R18_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): TICK-LEVEL BREAKEVEN AUDIT + ULTIMATE MULTI-HORIZON SUPER-PORTFOLIOS!")
    log("=" * 128)
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    def sl_arr(a): return a[os0 : os1 - 1][keep_all]

    e_cb_nat, e_cs_nat, e_cv_nat = fuse_4p(es["b1"], es["s1"], es["b2"], es["s2"], es["b3"], es["s3"], es["b4"], es["s4"], 0)
    e_cb_sm,  e_cs_sm,  e_cv_sm  = fuse_4p(es["b1"], es["s1"], es["b2"], es["s2"], es["b3"], es["s3"], es["b4"], es["s4"], 2)
    n2_b, n2_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], es["h4_em50"], h1["atr14"], 7, 20, 0.5, 4.0)

    s_nat = (sl_arr(e_cb_nat), sl_arr(e_cs_nat), sl_arr(e_cv_nat), sl_arr(es["h4_atr"]))
    s_sm  = (sl_arr(e_cb_sm),  sl_arr(e_cs_sm),  sl_arr(e_cv_sm),  sl_arr(es["h4_atr"]))
    s_n2  = (sl_arr(n2_b), sl_arr(n2_s), sl_arr(h1["atr14"]))
    s_d1  = (sl_arr(es["d1_b"]), sl_arr(es["d1_s"]), sl_arr(es["d1_atr"]))

    specs = [
        # (lbl, s1, dr1, be1_t, be1_o, r1_u, r1_p, r2_u, r2_p, r3_u, r3_p, swm, lms, strs)
        # Part 1: Exact Millisecond Tick-Level Breakeven Audit (NAT & SMART_LOCK_BASE135!)
        ("NAT_BE_OFF            [1xSwap]", s_nat, 0.00, 0.0, 0.10, 150.0, 0.000,   0.0, 0.000,  0.0, 0.000, 1.0, 150, 1.0),
        ("NAT_BE_2.0A           [1xSwap]", s_nat, 0.00, 2.0, 0.10, 150.0, 0.000,   0.0, 0.000,  0.0, 0.000, 1.0, 150, 1.0),
        ("NAT_BE_2.5A           [1xSwap]", s_nat, 0.00, 2.5, 0.10, 150.0, 0.000,   0.0, 0.000,  0.0, 0.000, 1.0, 150, 1.0),
        ("SMART135_BE_OFF       [1xSwFr]", s_sm,  0.35, 0.0, 0.10, 200.0, 0.000,   0.0, 0.000,  0.0, 0.000, 0.0, 150, 1.0),
        ("SMART135_BE_1.5A      [1xSwFr]", s_sm,  0.35, 1.5, 0.10, 200.0, 0.000,   0.0, 0.000,  0.0, 0.000, 0.0, 150, 1.0),
        ("SMART135_BE_2.0A      [1xSwFr]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000,   0.0, 0.000,  0.0, 0.000, 0.0, 150, 1.0),
        ("SMART135_BE_2.0A      [1xSwap]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000,   0.0, 0.000,  0.0, 0.000, 1.0, 150, 1.0),
        ("SMART135_BE_2.0A      [2xHRSH]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000,   0.0, 0.000,  0.0, 0.000, 0.0, 300, 2.0),
        ("SMART135_BE_2.5A      [1xSwFr]", s_sm,  0.35, 2.5, 0.10, 200.0, 0.000,   0.0, 0.000,  0.0, 0.000, 0.0, 150, 1.0),
        ("SMART135_BE_2.0A      [2%Comp]", s_sm,  0.35, 2.0, 0.10,   0.0, 0.020,   0.0, 0.000,  0.0, 0.000, 0.0, 150, 1.0),
        # Part 2: N2_ORB 2x HARSH Real-Tick Check & Ultimate Shared-Account Multi-Horizon Super-Portfolios!
        ("N2_ORB_Standalone     [2xHRSH]", s_sm,  0.00, 0.0, 0.00,   0.0, 0.000, 100.0, 0.000,  0.0, 0.000, 1.0, 300, 2.0),
        ("PORT_SMART_BE2 + N2   [1xSwFr]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000, 100.0, 0.000,  0.0, 0.000, 0.0, 150, 1.0),
        ("PORT_SMART_BE2 + N2   [2xHRSH]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000, 100.0, 0.000,  0.0, 0.000, 0.0, 300, 2.0),
        ("PORT_SMART_BE2 + D1   [1xSwFr]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000,   0.0, 0.000, 75.0, 0.000, 0.0, 150, 1.0),
        ("PORT_TRIPLE_CROWN     [1xSwFr]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000, 100.0, 0.000, 75.0, 0.000, 0.0, 150, 1.0),
        ("PORT_TRIPLE_CROWN     [2xHRSH]", s_sm,  0.35, 2.0, 0.10, 200.0, 0.000, 100.0, 0.000, 75.0, 0.000, 0.0, 300, 2.0),
        ("PORT_TRIPLE_CROWN     [Comp! ]", s_sm,  0.35, 2.0, 0.10,   0.0, 0.015,   0.0, 0.008,  0.0, 0.006, 0.0, 150, 1.0),
    ]

    states = {}
    for sp in specs:
        st0 = np.zeros(36, dtype=np.float64); st0[32] = 10000.0
        states[sp[0]] = {
            "s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "tb": 0, "tt": 0, "be": 0, "pnls": []
        }

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]; nt_m = len(ts_ms)
            for lbl, (cb1, cs1, cv1, at1), dr1, be_t, be_o, r1u, r1p, r2u, r2p, r3u, r3p, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, tb, nbe, trp = replay_r18_triple_ticks(
                    ts_ms, bid, ask, m_ets,
                    cb1[msk], cs1[msk], cv1[msk], at1[msk], 2.5, dr1, be_t, be_o, r1u, r1p,
                    s_n2[0][msk], s_n2[1][msk], s_n2[2][msk], 2.5, r2u, r2p,
                    s_d1[0][msk], s_d1[1][msk], s_d1[2][msk], 2.0, r3u, r3p,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["tt"] += nt_m; st["be"] += nbe
                if len(trp) > 0: st["pnls"].append(trp)

    r18c = {}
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
            "be_hits": int(st["be"]), "mc_pos": float(100.0 * (boots > 0).mean()),
            "m_eq": [float(x) for x in st["m_eq"]],
        }
        r18c[lbl] = res
        log(f"  {lbl:32s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | WR={res['wr']:4.1f}% | BE={res['be_hits']:2d} | MC={res['mc_pos']:5.1f}%")

    log(f"\nRound 18 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    # Plot Summary
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("SMART135_BE_OFF       [1xSwFr]", "#1976D2", "--", 2.0),
        ("SMART135_BE_2.0A      [1xSwFr]", "#00897B", "-", 2.4),
        ("PORT_SMART_BE2 + N2   [1xSwFr]", "#2E7D32", "-", 2.6),
        ("PORT_TRIPLE_CROWN     [1xSwFr]", "#7B1FA2", "-.", 2.4),
        ("PORT_TRIPLE_CROWN     [Comp! ]", "#E65100", "-", 2.8),
    ]:
        axes[0].plot(x_m, r18c[lbl]["m_eq"], label=f"{lbl.strip()} (${r18c[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 18 Exact Millisecond Real-Tick OOS (2025-2026): BE & Triple-Crown Portfolios")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Shared-Account Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    # Bar chart of 21-Yr Breakeven Plateau RoMaD (OFF, 1.5A, 2.0A, 2.5A, 3.0A)
    be_lbls = ["OFF", "1.5A", "2.0A", "2.5A", "3.0A"]
    rom_nat = [r18a[f"NAT [1xSwap] BE={b}"]["romad"] for b in be_lbls]
    rom_sm  = [r18a[f"SMART135 [1xSwFr] BE={b}"]["romad"] for b in be_lbls]
    x_b = np.arange(len(be_lbls))
    axes[1].bar(x_b - 0.18, rom_nat, 0.36, label="NAT [1xSwap]", color="#1976D2")
    axes[1].bar(x_b + 0.18, rom_sm,  0.36, label="SMART_LOCK_1v1 [1xSwFr]", color="#00897B")
    axes[1].set_xticks(x_b); axes[1].set_xticklabels(be_lbls)
    axes[1].set_title("21-Year Breakeven Plateau (2004-2024 RoMaD)")
    axes[1].set_ylabel("21-Year RoMaD"); axes[1].legend(); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r18_oos_2025_2026.png", dpi=150)

    with open("/content/hedge_1v1_r18_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r18_results.json", "w") as f:
        json.dump({"r18a": r18a, "r18c": r18c, "n2_plateau": {"is": n2_is_pos, "oos": n2_oos_pos, "oos2x": n2_oos_2x_pos}}, f, indent=2)


if __name__ == "__main__":
    main()
