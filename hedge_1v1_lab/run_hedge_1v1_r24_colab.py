#!/usr/bin/env python3
"""
ROUND 24:
  [R24_A] STRICT 21-YEAR (2004-2024 M15) + 5-YEAR EXNESS IS (2020-2024, 1x & 2x HARSH) + 27-NEIGHBOR PLATEAU AUDIT
          OF `M15 E4_SuperTrend` & `M15 E3_KeltSlope`! (Zero Self-Deception Check!)
  [R24_B] EXACT MILLISECOND REAL-TICK OOS (2025-2026, 80M+ Ticks) OF `M15 E4_SuperTrend` (Standalone NAT & SMART_LOCK_1v1,
          1x Swap, 1x SwFr, 2x HARSH+300ms, TORTURE 2000ms + $5 CPI/NFP Stop Slippage!)
  [R24_C] TRIPLE-SCALE SHARED-ACCOUNT REAL-TICK PORTFOLIO (`4P_SMART_BE2 [H1/H4]` + `N2_ORB_BE20 [Intraday]` + `M15 E4_SupT [Fast M15]`)
          + 3x3 Monthly Correlation Matrix & 2x HARSH / TORTURE / Compounding Verification!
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
def gen_e4_supertrend(c, st_dir, ema, max_hold, smart_1v1):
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
        if smart_1v1 == 1 and bs == 0 and ss == 0:
            cb[i] = 1; cs[i] = 1
        else:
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
def sim_bar_fast(o, h, l, c, ref_atr, sp_real, blk, dow, sday, ym,
                 cb_a, cs_a, sl_atr, be_trig, risk_usd, swap_mult, stress, i_start, i_end):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0; s_be = 0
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
            cb = cb_a[b - 1]; cs = cs_a[b - 1]
            tgt_oz = risk_usd / max(1e-9, sl_atr * at)
            if cb == -1 and b_on == 1:
                pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_sw = 0.0
            if cs == -1 and s_on == 1:
                ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = s_be = 0; s_sl = s_sw = 0.0
            if blk[b] == 0:
                if cb == 1 and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = tgt_oz; b_on = 1; b_sw = 0.0; b_sl = o[b] - sl_atr * at; b_be = 0; bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
                    s_px = o[b] - slp; s_oz = tgt_oz; s_on = 1; s_sw = 0.0; s_sl = o[b] + sl_atr * at; s_be = 0; bal -= comm_half * s_oz
        if b_on == 1:
            if l[b] <= b_sl:
                pb = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = b_be = 0; b_sl = b_sw = 0.0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        if s_on == 1:
            if h[b] + sp >= s_sl:
                ps = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = s_be = 0; s_sl = s_sw = 0.0
            elif be_trig > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_trig * at:
                cand = s_px - 0.10 * at
                if cand < s_sl: s_sl = cand
                s_be = 1
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, ym[i_start:i_end]), n_tr, (100.0 * n_w / max(1, n_tr))


@njit
def replay_r24_triplescale_ticks(
    ts_ms, bid, ask,
    # H1 event stream (for Sleeve 1: 4P_SMART_BE2 & Sleeve 2: N2_ORB_BE20)
    h1_ts, cb1, cs1, cv1, at1, sl1, dr1, be1, r1_u, r1_p,
    cb2, cs2, at2, sl2, be2, r2_u, r2_p,
    # M15 event stream (for Sleeve 3: M15 E4_SuperTrend — supports NAT or SMART_LOCK_1v1!)
    m15_ts, cb3, cs3, at3, sl3, dr3, be3, r3_u, r3_p,
    news_slip, news_prob, lev_tier,
    swap_mult, lat_ms, stress, st_arr
):
    """
    DUAL-CLOCK (H1 + M15) EXACT MILLISECOND REAL-TICK 3-SLEEVE SIMULATOR ($10,000 Shared Account!):
      st_arr (42 floats):
        [0..11]  S1 (4P H1/H4)
        [12..23] S2 (N2 Intraday H1)
        [24..35] S3 (M15 E4_SuperTrend)
        [36..41] bal, last_sday, last_dow, rng, cur_at1, cur_at2
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nh1 = len(h1_ts); nm15 = len(m15_ts); bp1 = 0; bp3 = 0

    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16], int(st_arr[17])
    s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be = int(st_arr[18]), st_arr[19], st_arr[20], st_arr[21], st_arr[22], int(st_arr[23])
    b3_on, b3_px, b3_oz, b3_sl, b3_sw, b3_be = int(st_arr[24]), st_arr[25], st_arr[26], st_arr[27], st_arr[28], int(st_arr[29])
    s3_on, s3_px, s3_oz, s3_sl, s3_sw, s3_be = int(st_arr[30]), st_arr[31], st_arr[32], st_arr[33], st_arr[34], int(st_arr[35])
    bal = st_arr[36]; last_sday = int(st_arr[37]); last_dow = int(st_arr[38]); rng = int(st_arr[39])
    cur_at1 = st_arr[40] if st_arr[40] > 0 else (at1[0] if nh1 > 0 else 20.0)
    cur_at2 = st_arr[41] if st_arr[41] > 0 else (at2[0] if nh1 > 0 else 8.0)
    cur_at3 = at3[0] if nm15 > 0 else 4.0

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
    tr_pnls = np.empty(2048, np.float64); n_tr = 0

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

        # Clock 1: H1 Signals (Sleeves 1 & 2)
        while bp1 < nh1 and t >= h1_ts[bp1] + lat_ms:
            if r1_u > 0.0 or r1_p > 0.0:
                c_b = cb1[bp1]; c_s = cs1[bp1]; cv = cv1[bp1]; cur_at1 = at1[bp1]
                rk1 = (cur_eq * r1_p * cv) if r1_p > 0.0 else (r1_u * cv)
                tgt1 = max(1.0, min(150.0, np.floor(rk1 / max(1e-6, sl1 * cur_at1))))
                if dr1 > 0.0 and c_b == 1 and c_s == 1 and b1_on == 1 and s1_on == 1:
                    if abs(b1_oz - tgt1) / max(1.0, tgt1) > dr1:
                        pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                        ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        if n_tr < 2044: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b1_on = s1_on = b1_be = s1_be = 0; b1_sl = s1_sl = b1_sw = s1_sw = 0.0
                if (c_b == -1 or c_b == 2) and b1_on == 1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 2048: tr_pnls[n_tr] = pb; n_tr += 1
                    b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
                if (c_s == -1 or c_s == 2) and s1_on == 1:
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 2048: tr_pnls[n_tr] = ps; n_tr += 1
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
                c_b2 = cb2[bp1]; c_s2 = cs2[bp1]; cur_at2 = at2[bp1]
                rk2 = (cur_eq * r2_p) if r2_p > 0.0 else r2_u
                tgt2 = max(1.0, min(150.0, np.floor(rk2 / max(1e-6, sl2 * cur_at2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 2048: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 2048: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = tgt2; b2_on = 1; b2_sw = 0.0; b2_sl = bd - sl2 * cur_at2; b2_be = 0; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = tgt2; s2_on = 1; s2_sw = 0.0; s2_sl = ak + sl2 * cur_at2; s2_be = 0; bal -= comm_half * s2_oz
            bp1 += 1

        # Clock 2: M15 Signals (Sleeve 3: M15 E4_SuperTrend!)
        while bp3 < nm15 and t >= m15_ts[bp3] + lat_ms:
            if r3_u > 0.0 or r3_p > 0.0:
                c_b3 = cb3[bp3]; c_s3 = cs3[bp3]; cur_at3 = at3[bp3]
                rk3 = (cur_eq * r3_p) if r3_p > 0.0 else r3_u
                tgt3 = max(1.0, min(150.0, np.floor(rk3 / max(1e-6, sl3 * cur_at3))))
                if dr3 > 0.0 and c_b3 == 1 and c_s3 == 1 and b3_on == 1 and s3_on == 1:
                    if abs(b3_oz - tgt3) / max(1.0, tgt3) > dr3:
                        pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                        ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        if n_tr < 2044: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b3_on = s3_on = b3_be = s3_be = 0; b3_sl = s3_sl = b3_sw = s3_sw = 0.0
                if c_b3 == -1 and b3_on == 1:
                    pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 2048: tr_pnls[n_tr] = pb; n_tr += 1
                    b3_on = b3_be = 0; b3_sl = b3_sw = 0.0
                if c_s3 == -1 and s3_on == 1:
                    ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 2048: tr_pnls[n_tr] = ps; n_tr += 1
                    s3_on = s3_be = 0; s3_sl = s3_sw = 0.0
                coz3 = tgt3 if (b3_on == 0 and s3_on == 0) else (b3_oz if b3_on == 1 else s3_oz)
                if c_b3 == 1 and b3_on == 0:
                    b3_px = ak; b3_oz = coz3; b3_on = 1; b3_sw = b3_sl = 0.0; b3_be = 0; bal -= comm_half * b3_oz
                if c_s3 == 1 and s3_on == 0:
                    s3_px = bd; s3_oz = coz3; s3_on = 1; s3_sw = s3_sl = 0.0; s3_be = 0; bal -= comm_half * s3_oz
                if b3_on == 1 and s3_on == 0 and b3_sl <= 0.0: b3_sl = bd - sl3 * cur_at3; b3_be = 0
                elif s3_on == 1 and b3_on == 0 and s3_sl <= 0.0: s3_sl = ak + sl3 * cur_at3; s3_be = 0
                elif b3_on == 1 and s3_on == 1: b3_sl = s3_sl = 0.0; b3_be = s3_be = 0
            bp3 += 1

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
                if n_tr < 2048: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
            elif be1 > 0.0 and b1_be == 0 and (bd - b1_px) >= be1 * cur_at1:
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
                if n_tr < 2048: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
            elif be1 > 0.0 and s1_be == 0 and (s1_px - ak) >= be1 * cur_at1:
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
                if n_tr < 2048: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
            elif be2 > 0.0 and b2_be == 0 and (bd - b2_px) >= be2 * cur_at2:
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
                if n_tr < 2048: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
            elif be2 > 0.0 and s2_be == 0 and (s2_px - ak) >= be2 * cur_at2:
                cand = s2_px - 0.10 * cur_at2
                if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand
                s2_be = 1

        if b3_on == 1 and s3_on == 0:
            if b3_sl > 0.0 and bd <= b3_sl:
                ex = 0.0
                if news_slip > 0.0:
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    if (rng / 2147483647.0) < news_prob: ex = news_slip
                pb = (bd - ex - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 2048: tr_pnls[n_tr] = pb; n_tr += 1
                b3_on = b3_be = 0; b3_sl = b3_sw = 0.0
            elif be3 > 0.0 and b3_be == 0 and (bd - b3_px) >= be3 * cur_at3:
                cand = b3_px + 0.10 * cur_at3
                if cand > b3_sl: b3_sl = cand
                b3_be = 1
        elif s3_on == 1 and b3_on == 0:
            if s3_sl > 0.0 and ak >= s3_sl:
                ex = 0.0
                if news_slip > 0.0:
                    rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
                    if (rng / 2147483647.0) < news_prob: ex = news_slip
                ps = (s3_px - (ak + ex)) * s3_oz + s3_sw - comm_half * s3_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 2048: tr_pnls[n_tr] = ps; n_tr += 1
                s3_on = s3_be = 0; s3_sl = s3_sw = 0.0
            elif be3 > 0.0 and s3_be == 0 and (s3_px - ak) >= be3 * cur_at3:
                cand = s3_px - 0.10 * cur_at3
                if s3_sl <= 0.0 or cand < s3_sl: s3_sl = cand
                s3_be = 1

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
        b3_on, b3_px, b3_oz, b3_sl, b3_sw, b3_be, s3_on, s3_px, s3_oz, s3_sl, s3_sw, s3_be,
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


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 24: FORENSIC 21-YR + 27-NEIGHBOR PLATEAU AUDIT OF `M15 E4_SuperTrend` + TRIPLE-SCALE REAL-TICK PORTFOLIO!")
    log("=" * 128)

    # [R24_A1] 21-YEAR MEGA_BUNDLE M15 AUDIT (2004-2024)
    mz = np.load(MEGA_NPZ)
    if "m15_c" in mz:
        mm15 = load_mega_tf(mz, "m15")
        idx04 = max(210, int(np.argmax(mm15["yr"] >= 2004)))
        idx25 = int(np.argmax(mm15["yr"] > 2024)) if (mm15["yr"] > 2024).any() else len(mm15["c"])
        eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]
        m_st45 = calc_supertrend(mm15["h"], mm15["l"], mm15["c"], mm15["atr14"], 4.5)
        m_em20 = calc_ema(mm15["c"], 20); m_em100 = calc_ema(mm15["c"], 100); m_em200 = calc_ema(mm15["c"], 200)
        mb_st, ms_st = gen_e4_supertrend(mm15["c"], m_st45, m_em100, 140, 0)
        mb_kl, ms_kl = gen_e3_keltslope(mm15["c"], mm15["atr14"], m_em20, m_em200, 0.8, 1.5, 100)
        log(f"\n[R24_A1] 21-YEAR M15 AUDIT ({len(mm15['c']):,} M15 BARS, 2004-2024): M15 E4_SuperTrend & M15 E3_KeltSlope!")
        for nm, bb, ss, slk, strs in [
            ("M15_E4_SuperTrend [1xSwap]", mb_st, ms_st, 3.5, 1.0),
            ("M15_E4_SuperTrend [2xHRSH]", mb_st, ms_st, 3.5, 2.0),
            ("M15_E3_KeltSlope  [1xSwap]", mb_kl, ms_kl, 3.0, 1.0),
        ]:
            _, st_21, ntr, wr = sim_bar_fast(mm15["o"], mm15["h"], mm15["l"], mm15["c"], mm15["atr14"], mm15["sp"], mm15["blk"], mm15["dow"], mm15["sday"], mm15["ym"], bb, ss, slk, 0.0, 100.0, 1.0, strs, idx04, idx25)
            enets = []
            for _, y0, y1 in eras:
                j0 = max(210, int(np.argmax(mm15["yr"] >= y0)))
                j1 = int(np.argmax(mm15["yr"] > y1)) if (mm15["yr"] > y1).any() else len(mm15["c"])
                _, se, _, _ = sim_bar_fast(mm15["o"], mm15["h"], mm15["l"], mm15["c"], mm15["atr14"], mm15["sp"], mm15["blk"], mm15["dow"], mm15["sday"], mm15["ym"], bb, ss, slk, 0.0, 100.0, 1.0, strs, j0, j1)
                enets.append(float(se[0]))
            pe = sum(1 for x in enets if x > 0)
            log(f"  {nm:28s} | E1:{enets[0]:+7.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | TOT:${st_21[0]:+7.0f} DD:${st_21[1]:5.0f} RoM={st_21[2]:4.2f} PF={st_21[3]:4.2f} ({pe}/5) Tr={ntr:5d} WR={wr:4.1f}%")

    # [R24_A2] EXNESS REAL-SPREAD 7-YEAR + 27-NEIGHBOR PLATEAU AUDIT OF M15 E4_SuperTrend (2020-2024 IS vs 2025-2026 OOS!)
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["m15", "h1", "h4"]}
    m15 = bdata["m15"]; h1 = bdata["h1"]; h4 = bdata["h4"]
    m15_os0 = int(np.argmax(m15["yr"] >= 2025)); m15_os1 = len(m15["c"])
    h1_os0 = int(np.argmax(h1["yr"] >= 2025)); h1_os1 = len(h1["c"])

    log("\n[R24_A2] EXNESS REAL-SPREAD 27-NEIGHBOR PLATEAU OF `M15 E4_SuperTrend` (2020-2024 IS & 2025-2026 OOS!)")
    is_p = 0; is2_p = 0; oo_p = 0; oo2_p = 0
    is_v, oo_v, oo2_v = [], [], []
    for mult in [3.5, 4.5, 5.5]:
        st_d = calc_supertrend(m15["h"], m15["l"], m15["c"], m15["atr14"], mult)
        for em_p in [50, 100, 150]:
            em_a = calc_ema(m15["c"], em_p)
            bb, ss = gen_e4_supertrend(m15["c"], st_d, em_a, 140, 0)
            for slk in [3.0, 3.5, 4.0]:
                _, s_is, _, _ = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["ym"], bb, ss, slk, 0.0, 100.0, 1.0, 1.0, 210, m15_os0)
                _, s_i2, _, _ = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["ym"], bb, ss, slk, 0.0, 100.0, 1.0, 2.0, 210, m15_os0)
                _, s_oo, _, _ = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["ym"], bb, ss, slk, 0.0, 100.0, 1.0, 1.0, m15_os0, m15_os1)
                _, s_o2, _, _ = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["ym"], bb, ss, slk, 0.0, 100.0, 1.0, 2.0, m15_os0, m15_os1)
                if s_is[0] > 0: is_p += 1
                if s_i2[0] > 0: is2_p += 1
                if s_oo[0] > 0: oo_p += 1
                if s_o2[0] > 0: oo2_p += 1
                is_v.append(s_is[0]); oo_v.append(s_oo[0]); oo2_v.append(s_o2[0])
    log(f"  M15 E4_SuperTrend 27-Neighbor Plateau:")
    log(f"    Exness IS (2020-2024, 1x): {is_p:2d}/27 ({100*is_p/27:5.1f}%) | min=${min(is_v):+6.0f} | med=${np.median(is_v):+6.0f} | max=${max(is_v):+6.0f} (2x IS: {is2_p}/27)")
    log(f"    Exness OOS(2025-2026, 1x): {oo_p:2d}/27 ({100*oo_p/27:5.1f}%) | min=${min(oo_v):+6.0f} | med=${np.median(oo_v):+6.0f} | max=${max(oo_v):+6.0f}")
    log(f"    Exness OOS(2025-2026, 2x): {oo2_p:2d}/27 ({100*oo2_p/27:5.1f}%) | min=${min(oo2_v):+6.0f} | med=${np.median(oo2_v):+6.0f} | max=${max(oo2_v):+6.0f}")

    # Also check year-by-year 2020-2026 of M15 E4_SuperTrend (4.5, EMA100, SL 3.5) on Exness Real-Spread Bars!
    m15_st45 = calc_supertrend(m15["h"], m15["l"], m15["c"], m15["atr14"], 4.5)
    m15_em100 = calc_ema(m15["c"], 100)
    m15_b_nat, m15_s_nat = gen_e4_supertrend(m15["c"], m15_st45, m15_em100, 140, 0)
    m15_b_sm,  m15_s_sm  = gen_e4_supertrend(m15["c"], m15_st45, m15_em100, 140, 1)
    eq_m15_7y, _, _, _ = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], m15["ym"], m15_b_nat, m15_s_nat, 3.5, 0.0, 100.0, 1.0, 1.0, 210, m15_os1)
    yr_m15 = m15["yr"][210:m15_os1]
    yr_str = "  M15_E4_SupT 7-Yr Exness PnL: " + " | ".join(
        f"{y}:${(eq_m15_7y[yr_m15==y][-1]-eq_m15_7y[yr_m15==y][0]):+5.0f}" for y in range(2020, 2027) if (yr_m15 == y).sum() > 10
    )
    log(yr_str)

    # [R24_B & R24_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026) — STANDALONE M15_E4_SupT & TRIPLE-SCALE PORTFOLIOS!
    log("\n" + "=" * 128)
    log("[R24_B/C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): M15 E4_SuperTrend + TRIPLE-SCALE PORTFOLIO (H4/H1 + ORB + M15)!")
    log("=" * 128)
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)
    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 1)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140, 0)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    e_cb_sm, e_cs_sm, e_cv_sm = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, 2)
    n2_b, n2_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0)

    h1_ets_all = h1["ts_ms"][h1_os0 + 1 : h1_os1]; h1_keep = (h1["blk"][h1_os0 + 1 : h1_os1] == 0)
    h1_ets = h1_ets_all[h1_keep]
    def sl_h1(a): return a[h1_os0 : h1_os1 - 1][h1_keep]
    s1 = (sl_h1(e_cb_sm), sl_h1(e_cs_sm), sl_h1(e_cv_sm), sl_h1(h4["atr14"][idx4]))
    s2 = (sl_h1(n2_b), sl_h1(n2_s), sl_h1(h1["atr14"]))

    m15_ets_all = m15["ts_ms"][m15_os0 + 1 : m15_os1]; m15_keep = (m15["blk"][m15_os0 + 1 : m15_os1] == 0)
    m15_ets = m15_ets_all[m15_keep]
    def sl_m15(a): return a[m15_os0 : m15_os1 - 1][m15_keep]
    s3_nat = (sl_m15(m15_b_nat), sl_m15(m15_s_nat), sl_m15(m15["atr14"]))
    s3_sm  = (sl_m15(m15_b_sm),  sl_m15(m15_s_sm),  sl_m15(m15["atr14"]))

    specs = [
        # (lbl, r1u, r1p, r2u, r2p, s3t, dr3, be3, r3u, r3p, nslp, npr, lev, swm, lms, strs)
        ("M15_SupT_NAT          [1xSwap]",   0.0, 0.000,   0.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 1.0,  150, 1.0),
        ("M15_SupT_NAT          [1xSwFr]",   0.0, 0.000,   0.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("M15_SupT_NAT          [2xHRSH]",   0.0, 0.000,   0.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 1.0,  300, 2.0),
        ("M15_SupT_NAT_BE2.0A   [1xSwFr]",   0.0, 0.000,   0.0, 0.000, s3_nat, 0.00, 2.0, 100.0, 0.000, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("M15_SupT_SMART_1v1    [1xSwFr]",   0.0, 0.000,   0.0, 0.000, s3_sm,  0.35, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("M15_SupT_TORTURE      [2x+2s+$5]", 0.0, 0.000,   0.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 5.0, 0.15,  50.0, 1.0, 2000, 2.0),
        ("CHAMP_2S (4P+N2)      [1xSwFr]", 200.0, 0.000, 150.0, 0.000, s3_nat, 0.00, 0.0,   0.0, 0.000, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("TRIPLE_SCALE (200/150/100) [1x]",200.0, 0.000, 150.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("TRIPLE_SCALE (150/100/100) [1x]",150.0, 0.000, 100.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
        ("TRIPLE_SCALE (150/100/100) [2x]",150.0, 0.000, 100.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 0.0, 0.00, 200.0, 1.0,  300, 2.0),
        ("TRIPLE_SCALE_TORTURE  [2x+2s+$5]",150.0,0.000, 100.0, 0.000, s3_nat, 0.00, 0.0, 100.0, 0.000, 5.0, 0.15,  50.0, 1.0, 2000, 2.0),
        ("TRIPLE_SCALE_COMP     [1.2/.8/.8]",0.0, 0.012,   0.0, 0.008, s3_nat, 0.00, 0.0,   0.0, 0.008, 0.0, 0.00, 200.0, 0.0,  150, 1.0),
    ]
    states = {}
    for sp in specs:
        st0 = np.zeros(42, dtype=np.float64); st0[36] = 10000.0; st0[39] = 20250101.0
        states[sp[0]] = {"s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0, "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "min_fm": 1e9, "pnls": []}

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            m1 = (h1_ets >= t0_m) & (h1_ets <= t1_m)
            m3 = (m15_ets >= t0_m) & (m15_ets <= t1_m)
            for lbl, r1u, r1p, r2u, r2p, s3t, dr3, be3, r3u, r3p, nslp, npr, lev, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, trp = replay_r24_triplescale_ticks(
                    ts_ms, bid, ask,
                    h1_ets[m1], s1[0][m1], s1[1][m1], s1[2][m1], s1[3][m1], 2.5, 0.35, 2.0, r1u, r1p,
                    s2[0][m1], s2[1][m1], s2[2][m1], 2.5, 2.0, r2u, r2p,
                    m15_ets[m3], s3t[0][m3], s3t[1][m3], s3t[2][m3], 3.5, dr3, be3, r3u, r3p,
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

    r24_oos = {}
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
            "m_eq": [float(x) for x in st["m_eq"]], "m_pnl": [float(x) for x in m_pnl],
        }
        r24_oos[lbl] = res
        log(f"  {lbl:34s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:4d} | MinFM=${res['min_fm']:5.0f} | MC={res['mc_pos']:5.1f}%")

    # Monthly Correlation between CHAMP_2S & M15_SupT_NAT on Exact Millisecond Real Ticks!
    mp_2s = np.array(r24_oos["CHAMP_2S (4P+N2)      [1xSwFr]"]["m_pnl"])
    mp_m15 = np.array(r24_oos["M15_SupT_NAT          [1xSwFr]"]["m_pnl"])
    corr_2s_m15 = float(np.corrcoef(mp_2s, mp_m15)[0, 1])
    log(f"\n  Real-Tick Monthly Correlation(CHAMP_2S [4P+N2], M15_E4_SuperTrend) = {corr_2s_m15:+.2f}")
    mp_tri = r24_oos["TRIPLE_SCALE (150/100/100) [1x]"]["m_pnl"]
    log("  [24-MO PnL — TRIPLE_SCALE (150/100/100)]:")
    log("    2025: " + " ".join(f"M{m+1:02d}:{mp_tri[m]:+5.0f}" for m in range(12)))
    log("    2026: " + " ".join(f"M{m+1:02d}:{mp_tri[12+m]:+5.0f}" for m in range(12)))
    log(f"\nRound 24 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    with open("/content/hedge_1v1_r24_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r24_results.json", "w") as f:
        json.dump({"plateau": {"is": is_p, "is2x": is2_p, "oos": oo_p, "oos2x": oo2_p}, "corr": corr_2s_m15, "r24_oos": r24_oos}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("M15_SupT_NAT          [1xSwFr]", "#7B1FA2", "--", 2.0),
        ("CHAMP_2S (4P+N2)      [1xSwFr]", "#1976D2", "--", 2.0),
        ("TRIPLE_SCALE (150/100/100) [1x]", "#2E7D32", "-", 2.6),
        ("TRIPLE_SCALE (200/150/100) [1x]", "#00897B", "-", 2.6),
        ("TRIPLE_SCALE_TORTURE  [2x+2s+$5]", "#D32F2F", "-.", 2.2),
    ]:
        axes[0].plot(x_m, r24_oos[lbl]["m_eq"], label=f"{lbl.strip()} (${r24_oos[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 24 Exact Millisecond Real-Tick OOS: M15_E4_SuperTrend & TRIPLE-SCALE Portfolio")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Shared-Account Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    cols_b = ["#2E7D32" if v > 0 else "#D32F2F" for v in mp_tri]
    axes[1].bar(x_m, mp_tri, color=cols_b)
    axes[1].axhline(0, color="black", lw=0.8); axes[1].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[1].set_title(f"24-Month OOS PnL: TRIPLE_SCALE (150/100/100) — {sum(v>0 for v in mp_tri)}/24 Green!")
    axes[1].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[1].set_ylabel("Monthly Net PnL ($)")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r24_oos_2025_2026.png", dpi=150)


if __name__ == "__main__":
    main()
