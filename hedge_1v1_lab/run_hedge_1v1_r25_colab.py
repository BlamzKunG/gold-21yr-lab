#!/usr/bin/env python3
"""
ROUND 25:
  [R25_A] VOLATILITY-GATED `M15 E4_SuperTrend` CRISIS-ALPHA PLATEAU (2020-2026 = ALL 7 YEARS!):
          - Absolute Vol Gate: H4_ATR14 / Close >= {0.45%, 0.50%, 0.55%, 0.60%, 0.65%}
          - Parameter-Free Relative Vol Gate: H4_ATR14 / Trailing-1Yr-Median(H4_ATR14) >= {1.15, 1.25, 1.35}
          - Must turn 2020-2024 IS POSITIVE (at BOTH 1x AND 2x HARSH!) while capturing 2020, 2025, 2026 Crisis Alpha!
  [R25_B] FULL 7-YEAR (2020-01 -> 2026-12, ALL 84 MONTHS, 312,019,963 OFFICIAL EXNESS REAL MILLISECOND TICKS!!)
          EXACT MILLISECOND REAL-TICK REPLAY OF OUR PRODUCTION CHAMPIONS:
          - 4P_SMART_BE2 (Standalone Strict Global Pos<=2 Equal-Lot 1v1 Hedge!)
          - CHAMP_2S (4P_SMART_BE2 [$200] + N2_ORB_BE20 [$150], 1x SwFr, 1x Swap, 2x HARSH+300ms!)
          - CHAMP_2S_DUAL1v1 (BOTH Sleeves Equal-Lot 1v1!)
          - CHAMP_3S_CRISIS (CHAMP_2S + Best IS-Validated M15 Crisis-Alpha Sleeve, 1x SwFr & 2x HARSH+300ms!)
          Complete 7-Year Year-by-Year (2020..2026) Exact Real-Tick Equity, TickDD, RoMaD, M_PF, MCR Table!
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
def gen_e4_supertrend_gated(c, st_dir, ema, vol_metric, vol_th, max_hold):
    """Crisis-Alpha Gated SuperTrend: ONLY enters fresh trades when vol_metric[i] >= vol_th! Once open, exits normally on flip."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        v_ok = (vol_th <= 0.0) or (vol_metric[i] >= vol_th)
        if bs == 0:
            if v_ok and st_dir[i] == 1 and st_dir[i - 1] == -1 and c[i] > ema[i]: bs = 1; bh = 0
        else:
            bh += 1
            if st_dir[i] == -1 or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if v_ok and st_dir[i] == -1 and st_dir[i - 1] == 1 and c[i] < ema[i]: ss = 1; sh = 0
        else:
            sh += 1
            if st_dir[i] == 1 or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_n2_session_orb(h, l, c, hr, h4_ema50, h1_atr, asian_end_hr, flat_hr, min_rng_k, max_rng_k, hedge_box_mode):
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
                rng = box_hi - box_lo; at = max(1e-9, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at: bs = 1; ss = 1
                else: bs = 0; ss = 0
            else:
                bs = 0; ss = 0
        elif h_i >= flat_hr:
            bs = 0; ss = 0
        else:
            if traded_day == 0 and box_hi > box_lo and h_i <= flat_hr - 2:
                rng = box_hi - box_lo; at = max(1e-9, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at:
                    if c[i] > box_hi and c[i] > h4_ema50[i]: bs = 1; ss = 0; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]: bs = 0; ss = 1; traded_day = 1
            elif traded_day == 0 and h_i > flat_hr - 2:
                bs = 0; ss = 0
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
def sim_bar_fast(o, h, l, c, ref_atr, sp_real, blk, dow, sday, cb_a, cs_a, sl_atr, risk_usd, swap_mult, stress, i_start, i_end):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0; n_tr = 0
    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = ref_atr[b]
        comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
        slp = min(0.50, max(0.01, 0.015 * at)) * stress
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]
            tgt_oz = max(1.0, min(150.0, np.floor(risk_usd / max(1e-6, sl_atr * at))))
            if cb == -1 and b_on == 1:
                bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz; b_on = 0; n_tr += 1
            if cs == -1 and s_on == 1:
                bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz; s_on = 0; n_tr += 1
            if blk[b] == 0:
                if cb == 1 and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = tgt_oz; b_on = 1; b_sw = 0.0; b_sl = o[b] - sl_atr * at; bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
                    s_px = o[b] - slp; s_oz = tgt_oz; s_on = 1; s_sw = 0.0; s_sl = o[b] + sl_atr * at; bal -= comm_half * s_oz
        if b_on == 1 and l[b] <= b_sl:
            bal += (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz; b_on = 0; n_tr += 1
        if s_on == 1 and h[b] + sp >= s_sl:
            bal += (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz; s_on = 0; n_tr += 1
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, n_tr


@njit
def replay_r25_84mo_ticks(
    ts_ms, bid, ask,
    h1_ts, cb1, cs1, cv1, at1, sl1, dr1, be1, r1_u,
    cb2, cs2, at2, sl2, be2, r2_u,
    m15_ts, cb3, cs3, at3, sl3, r3_u,
    swap_mult, lat_ms, stress, st_arr
):
    """Ultra-fast 3-sleeve dual-clock millisecond tick replay for ALL 84 MONTHS (312,019,963 Ticks!)."""
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nh1 = len(h1_ts); nm15 = len(m15_ts); bp1 = 0; bp3 = 0

    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16], int(st_arr[17])
    s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be = int(st_arr[18]), st_arr[19], st_arr[20], st_arr[21], st_arr[22], int(st_arr[23])
    b3_on, b3_px, b3_oz, b3_sl, b3_sw = int(st_arr[24]), st_arr[25], st_arr[26], st_arr[27], st_arr[28]
    s3_on, s3_px, s3_oz, s3_sl, s3_sw = int(st_arr[29]), st_arr[30], st_arr[31], st_arr[32], st_arr[33]
    bal = st_arr[34]; last_sday = int(st_arr[35]); last_dow = int(st_arr[36])
    cur_at1 = st_arr[37] if st_arr[37] > 0 else (at1[0] if nh1 > 0 else 15.0)
    cur_at2 = st_arr[38] if st_arr[38] > 0 else (at2[0] if nh1 > 0 else 6.0)

    n_cl = 0; n_w = 0
    fl0 = 0.0
    if nt > 0:
        if b1_on == 1: fl0 += (bid[0] - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl0 += (s1_px - ask[0]) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl0 += (bid[0] - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl0 += (s2_px - ask[0]) * s2_oz + s2_sw - comm_half * s2_oz
        if b3_on == 1: fl0 += (bid[0] - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
        if s3_on == 1: fl0 += (s3_px - ask[0]) * s3_oz + s3_sw - comm_half * s3_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq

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

        while bp1 < nh1 and t >= h1_ts[bp1] + lat_ms:
            if r1_u > 0.0:
                c_b = cb1[bp1]; c_s = cs1[bp1]; cv = cv1[bp1]; cur_at1 = at1[bp1]
                tgt1 = max(1.0, min(150.0, np.floor((r1_u * cv) / max(1e-6, sl1 * cur_at1))))
                if dr1 > 0.0 and c_b == 1 and c_s == 1 and b1_on == 1 and s1_on == 1:
                    if abs(b1_oz - tgt1) / max(1.0, tgt1) > dr1:
                        pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                        ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        b1_on = s1_on = b1_be = s1_be = 0; b1_sl = s1_sl = b1_sw = s1_sw = 0.0
                if (c_b == -1 or c_b == 2) and b1_on == 1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz; bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
                if (c_s == -1 or c_s == 2) and s1_on == 1:
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz; bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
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
                c_b2 = cb2[bp1]; c_s2 = cs2[bp1]; cur_at2 = at2[bp1]
                tgt2 = max(1.0, min(150.0, np.floor(r2_u / max(1e-6, sl2 * cur_at2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz; bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz; bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
                coz2 = tgt2 if (b2_on == 0 and s2_on == 0) else (b2_oz if b2_on == 1 else s2_oz)
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = coz2; b2_on = 1; b2_sw = b2_sl = 0.0; b2_be = 0; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = coz2; s2_on = 1; s2_sw = s2_sl = 0.0; s2_be = 0; bal -= comm_half * s2_oz
                if b2_on == 1 and s2_on == 0 and b2_sl <= 0.0: b2_sl = bd - sl2 * cur_at2; b2_be = 0
                elif s2_on == 1 and b2_on == 0 and s2_sl <= 0.0: s2_sl = ak + sl2 * cur_at2; s2_be = 0
                elif b2_on == 1 and s2_on == 1: b2_sl = s2_sl = 0.0; b2_be = s2_be = 0
            bp1 += 1

        while bp3 < nm15 and t >= m15_ts[bp3] + lat_ms:
            if r3_u > 0.0:
                c_b3 = cb3[bp3]; c_s3 = cs3[bp3]; a3 = at3[bp3]
                tgt3 = max(1.0, min(150.0, np.floor(r3_u / max(1e-6, sl3 * a3))))
                if c_b3 == -1 and b3_on == 1:
                    pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz; bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    b3_on = 0; b3_sl = b3_sw = 0.0
                if c_s3 == -1 and s3_on == 1:
                    ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz; bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    s3_on = 0; s3_sl = s3_sw = 0.0
                if c_b3 == 1 and b3_on == 0:
                    b3_px = ak; b3_oz = tgt3; b3_on = 1; b3_sw = 0.0; b3_sl = bd - sl3 * a3; bal -= comm_half * b3_oz
                if c_s3 == 1 and s3_on == 0:
                    s3_px = bd; s3_oz = tgt3; s3_on = 1; s3_sw = 0.0; s3_sl = ak + sl3 * a3; bal -= comm_half * s3_oz
            bp3 += 1

        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz; bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
            elif be1 > 0.0 and b1_be == 0 and (bd - b1_px) >= be1 * cur_at1:
                cand = b1_px + 0.10 * cur_at1
                if cand > b1_sl: b1_sl = cand
                b1_be = 1
        elif s1_on == 1 and b1_on == 0:
            if s1_sl > 0.0 and ak >= s1_sl:
                ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz; bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
            elif be1 > 0.0 and s1_be == 0 and (s1_px - ak) >= be1 * cur_at1:
                cand = s1_px - 0.10 * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1

        if b2_on == 1 and s2_on == 0:
            if b2_sl > 0.0 and bd <= b2_sl:
                pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz; bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
            elif be2 > 0.0 and b2_be == 0 and (bd - b2_px) >= be2 * cur_at2:
                cand = b2_px + 0.10 * cur_at2
                if cand > b2_sl: b2_sl = cand
                b2_be = 1
        elif s2_on == 1 and b2_on == 0:
            if s2_sl > 0.0 and ak >= s2_sl:
                ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz; bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
            elif be2 > 0.0 and s2_be == 0 and (s2_px - ak) >= be2 * cur_at2:
                cand = s2_px - 0.10 * cur_at2
                if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand
                s2_be = 1

        if b3_on == 1 and b3_sl > 0.0 and bd <= b3_sl:
            pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz; bal += pb; n_cl += 1
            if pb > 0: n_w += 1
            b3_on = 0; b3_sl = b3_sw = 0.0
        if s3_on == 1 and s3_sl > 0.0 and ak >= s3_sl:
            ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz; bal += ps; n_cl += 1
            if ps > 0: n_w += 1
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

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be, s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be,
        b3_on, b3_px, b3_oz, b3_sl, b3_sw, s3_on, s3_px, s3_oz, s3_sl, s3_sw,
        bal, last_sday, last_dow, cur_at1, cur_at2
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 25: M15 VOLATILITY-CRISIS ALPHA PLATEAU + FULL 7-YEAR (ALL 84 MONTHS, 312 MILLION REAL TICKS!) EXACT REPLAY!")
    log("=" * 128)

    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["m15", "h1", "h4"]}
    m15 = bdata["m15"]; h1 = bdata["h1"]; h4 = bdata["h4"]
    m15_os0 = int(np.argmax(m15["yr"] >= 2025)); m15_os1 = len(m15["c"])

    # Compute H4_ATR14/Close AND Parameter-Free Relative H4_ATR/1Yr-Median mapped causally onto M15!
    h4_vp = h4["atr14"] / np.maximum(1.0, h4["c"])
    h4_vp_med = pd.Series(h4_vp).rolling(1500, min_periods=200).median().bfill().to_numpy(np.float64)
    h4_rel_vol = h4_vp / np.maximum(1e-6, h4_vp_med)
    idx4_m15 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, m15["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    m15_vp = h4_vp[idx4_m15]
    m15_rv = h4_rel_vol[idx4_m15]

    m15_st45 = calc_supertrend(m15["h"], m15["l"], m15["c"], m15["atr14"], 4.5)
    m15_em100 = calc_ema(m15["c"], 100)

    # =========================================================================
    # [R25_A] VOLATILITY-GATED M15 CRISIS-ALPHA PLATEAU ACROSS ALL 7 YEARS (2020-2026!)
    # =========================================================================
    log("\n[R25_A] VOLATILITY-GATED `M15 E4_SuperTrend` CRISIS-ALPHA PLATEAU (ALL 7 YEARS EXNESS 2020-2026: 1x & 2x HARSH!)")
    r25a = {}
    best_crisis_sig = None; best_crisis_lbl = ""
    best_is_2x = -1e9
    gate_tests = [
        ("M15_Ungated      (OFF) ", m15_vp, 0.0000),
        ("M15_AbsVol >= 0.45%    ", m15_vp, 0.0045),
        ("M15_AbsVol >= 0.50%    ", m15_vp, 0.0050),
        ("M15_AbsVol >= 0.55%    ", m15_vp, 0.0055),
        ("M15_AbsVol >= 0.60%    ", m15_vp, 0.0060),
        ("M15_AbsVol >= 0.65%    ", m15_vp, 0.0065),
        ("M15_RelVol >= 1.15x1Yr ", m15_rv, 1.15),
        ("M15_RelVol >= 1.25x1Yr ", m15_rv, 1.25),
        ("M15_RelVol >= 1.35x1Yr ", m15_rv, 1.35),
    ]
    for lbl, vmet, vth in gate_tests:
        bb, ss = gen_e4_supertrend_gated(m15["c"], m15_st45, m15_em100, vmet, vth, 140)
        eq1, n1 = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], bb, ss, 3.5, 100.0, 1.0, 1.0, 210, m15_os1)
        eq2, _  = sim_bar_fast(m15["o"], m15["h"], m15["l"], m15["c"], m15["atr14"], m15["sp"], m15["blk"], m15["dow"], m15["sday"], bb, ss, 3.5, 100.0, 1.0, 2.0, 210, m15_os1)
        yr_s = m15["yr"][210:m15_os1]
        is_end_i = int(np.argmax(yr_s >= 2025))
        is1 = float(eq1[is_end_i] - 10000.0); is2 = float(eq2[is_end_i] - 10000.0)
        oo1 = float(eq1[-1] - eq1[is_end_i]); oo2 = float(eq2[-1] - eq2[is_end_i])
        y_pnls = [float(eq1[yr_s == y][-1] - eq1[yr_s == y][0]) for y in range(2020, 2027) if (yr_s == y).sum() > 10]
        yp_str = " ".join(f"{y}:{p:+5.0f}" for y, p in zip(range(2020, 2027), y_pnls))
        log(f"  {lbl} | IS1x:${is1:+6.0f}(2x:${is2:+6.0f}) | OOS1x:${oo1:+6.0f}(2x:${oo2:+6.0f}) | Tr={n1:4d} | {yp_str}")
        r25a[lbl.strip()] = {"is1": is1, "is2": is2, "oo1": oo1, "oo2": oo2, "tr": int(n1), "yr": y_pnls}
        if vth > 0.0 and is2 > best_is_2x:
            best_is_2x = is2; best_crisis_sig = (bb, ss); best_crisis_lbl = lbl.strip()

    log(f"  >>> Best Strictly IS-Selected M15 Crisis-Alpha Gate (by IS 2x HARSH): {best_crisis_lbl} (IS 2x = ${best_is_2x:+.0f})")

    # =========================================================================
    # [R25_B] FULL 7-YEAR (2020-01 -> 2026-12, ALL 84 MONTHS, 312 MILLION REAL TICKS!) EXACT REPLAY!
    # =========================================================================
    log("\n" + "=" * 128)
    log("[R25_B] FULL 7-YEAR EXACT MILLISECOND REAL-TICK REPLAY (ALL 84 MONTHS: 2020-01 -> 2026-12, 312,000,000+ REAL TICKS!!)")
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
    cb4, cs4 = gen_e4_supertrend_gated(h1["c"], h1_st45, h1_em100, np.ones(len(h1["c"])), 0.0, 140)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    e_cb_sm, e_cs_sm, e_cv_sm = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, 2)
    n2_dir_b, n2_dir_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0, 0)
    n2_box_b, n2_box_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], 7, 20, 0.5, 4.0, 1)

    h1_keep = (h1["blk"][1:] == 0)
    h1_ets = h1["ts_ms"][1:][h1_keep]
    s1 = (e_cb_sm[:-1][h1_keep], e_cs_sm[:-1][h1_keep], e_cv_sm[:-1][h1_keep], h4["atr14"][idx4][:-1][h1_keep])
    s2_dir = (n2_dir_b[:-1][h1_keep], n2_dir_s[:-1][h1_keep], h1["atr14"][:-1][h1_keep])
    s2_box = (n2_box_b[:-1][h1_keep], n2_box_s[:-1][h1_keep], h1["atr14"][:-1][h1_keep])

    m15_keep = (m15["blk"][1:] == 0)
    m15_ets = m15["ts_ms"][1:][m15_keep]
    s3_cr = (best_crisis_sig[0][:-1][m15_keep], best_crisis_sig[1][:-1][m15_keep], m15["atr14"][:-1][m15_keep])

    specs = [
        # (lbl, r1u, s2t, r2u, r3u, swm, lms, strs)
        ("4P_SMART_BE2          [1xSwFr]", 200.0, s2_dir,   0.0,   0.0, 0.0, 150, 1.0),
        ("4P_SMART_BE2          [1xSwap]", 200.0, s2_dir,   0.0,   0.0, 1.0, 150, 1.0),
        ("4P_SMART_BE2          [2xHRSH]", 200.0, s2_dir,   0.0,   0.0, 0.0, 300, 2.0),
        ("CHAMP_2S (200/150)    [1xSwFr]", 200.0, s2_dir, 150.0,   0.0, 0.0, 150, 1.0),
        ("CHAMP_2S (200/150)    [1xSwap]", 200.0, s2_dir, 150.0,   0.0, 1.0, 150, 1.0),
        ("CHAMP_2S (200/150)    [2xHRSH]", 200.0, s2_dir, 150.0,   0.0, 0.0, 300, 2.0),
        ("CHAMP_2S_DUAL1v1      [1xSwFr]", 200.0, s2_box, 150.0,   0.0, 0.0, 150, 1.0),
        ("CHAMP_3S_CRISIS       [1xSwFr]", 200.0, s2_dir, 150.0, 100.0, 0.0, 150, 1.0),
        ("CHAMP_3S_CRISIS       [2xHRSH]", 200.0, s2_dir, 150.0, 100.0, 0.0, 300, 2.0),
    ]
    states = {}
    for sp in specs:
        st0 = np.zeros(39, dtype=np.float64); st0[34] = 10000.0
        states[sp[0]] = {"s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0, "m_eq": [], "m_pnl": [], "m_yr": [], "cl": 0, "w": 0}

    t_rt = time.time(); tot_ticks = 0
    for y in range(2020, 2027):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            tot_ticks += len(ts_ms)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            m1 = (h1_ets >= t0_m) & (h1_ets <= t1_m)
            m3 = (m15_ets >= t0_m) & (m15_ets <= t1_m)
            for lbl, r1u, s2t, r2u, r3u, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w = replay_r25_84mo_ticks(
                    ts_ms, bid, ask,
                    h1_ets[m1], s1[0][m1], s1[1][m1], s1[2][m1], s1[3][m1], 2.5, 0.35, 2.0, r1u,
                    s2t[0][m1], s2t[1][m1], s2t[2][m1], 2.5, 2.0, r2u,
                    m15_ets[m3], s3_cr[0][m3], s3_cr[1][m3], s3_cr[2][m3], 3.5, r3u,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq); st["m_yr"].append(y)
                st["cl"] += n_cl; st["w"] += n_w

    log(f"  Replayed {tot_ticks:,} OFFICIAL EXNESS MILLISECOND TICKS (84 Months: 2020-01 -> 2026-12) in {time.time()-t_rt:.1f}s!\n")
    r25b = {}
    for sp in specs:
        lbl = sp[0]; st = states[lbl]
        mp = np.array(st["m_pnl"]); my = np.array(st["m_yr"])
        net = st["m_eq"][-1] - 10000.0
        gw = float(mp[mp > 0].sum()); gl = float(-mp[mp <= 0].sum())
        yr_nets = [float(mp[my == y].sum()) for y in range(2020, 2027)]
        pos_yrs = sum(1 for x in yr_nets if x > 0)
        y_str = " ".join(f"{str(y)[2:]}:{v:+5.0f}" for y, v in zip(range(2020, 2027), yr_nets))
        res = {
            "net": float(net), "dd": float(st["max_dd"]), "dd_pct": float(st["max_dd_pct"]),
            "romad": float(net / st["max_dd"]) if st["max_dd"] > 1e-6 else 0.0,
            "m_pf": float(gw / gl) if gl > 1e-6 else 9.99,
            "mcr": float(100.0 * (mp > 0).mean()), "pos_m": int((mp > 0).sum()), "tot_m": len(mp),
            "pos_yrs": pos_yrs, "yr_nets": yr_nets, "cl": int(st["cl"]),
            "wr": float(100.0 * st["w"] / max(1, st["cl"])), "m_eq": [float(x) for x in st["m_eq"]],
        }
        r25b[lbl] = res
        log(f"  {lbl:32s} | 7Yr:${res['net']:+7.0f} | TickDD:${res['dd']:5.0f}({res['dd_pct']:4.1f}%) | RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | "
            f"MCR={res['pos_m']:2d}/84({res['mcr']:4.1f}%) | {pos_yrs}/7Y | Cl={res['cl']:4d} | {y_str}")

    log(f"\nROUND 25 COMPLETE in {time.time()-t_all:.1f}s!")

    with open("/content/hedge_1v1_r25_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r25_results.json", "w") as f:
        json.dump({"tot_ticks": int(tot_ticks), "best_crisis": best_crisis_lbl, "r25a": r25a, "r25b": r25b}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 85)
    for lbl, col, ls, lw in [
        ("4P_SMART_BE2          [1xSwFr]", "#1976D2", "--", 2.0),
        ("CHAMP_2S (200/150)    [1xSwFr]", "#2E7D32", "-", 2.6),
        ("CHAMP_2S (200/150)    [2xHRSH]", "#00897B", "-.", 2.0),
        ("CHAMP_2S_DUAL1v1      [1xSwFr]", "#7B1FA2", ":", 2.2),
        ("CHAMP_3S_CRISIS       [1xSwFr]", "#E65100", "-", 2.6),
    ]:
        axes[0].plot(x_m, r25b[lbl]["m_eq"], label=f"{lbl.strip()} (${r25b[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(60.5, color="black", ls="--", alpha=0.5, label="Sealed OOS Start (2025)")
    axes[0].set_title(f"FULL 7-YEAR EXACT REAL-TICK EQUITY ({tot_ticks/1e6:.0f}M Exness Ticks, 2020-2026!)")
    axes[0].set_xlabel("Month (1=Jan 2020 .. 60=Dec 2024 IS | 61..84=2025-2026 Sealed OOS)"); axes[0].set_ylabel("TRUE Mark-to-Market Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    yrs = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    x_y = np.arange(7); w_b = 0.25
    axes[1].bar(x_y - w_b, r25b["4P_SMART_BE2          [1xSwFr]"]["yr_nets"], w_b, label="4P_SMART_BE2 [1xSwFr]", color="#1976D2")
    axes[1].bar(x_y,       r25b["CHAMP_2S (200/150)    [1xSwFr]"]["yr_nets"], w_b, label="CHAMP_2S [1xSwFr]", color="#2E7D32")
    axes[1].bar(x_y + w_b, r25b["CHAMP_3S_CRISIS       [1xSwFr]"]["yr_nets"], w_b, label="CHAMP_3S_CRISIS [1xSwFr]", color="#E65100")
    axes[1].axhline(0, color="black", lw=0.8); axes[1].set_xticks(x_y); axes[1].set_xticklabels(yrs)
    axes[1].set_title("7-Year Exact Real-Tick Annual PnL Breakdown (2020-2026)")
    axes[1].set_ylabel("Annual Net PnL ($)"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r25_7yr_312m_ticks.png", dpi=150)


if __name__ == "__main__":
    main()
