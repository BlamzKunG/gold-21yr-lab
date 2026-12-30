#!/usr/bin/env python3
"""
ROUND 26: THE 312-MILLION-TICK `RoMaD >= 8.0 / TickDD <= 17%` GRAND ARCHITECTURAL SHOOTOUT (2020-2026 = ALL 84 MONTHS!)
  [R26_A] 4-INDEPENDENT `SMART_LOCK_1v1` ENGINES (`E1+E2+E3+E4` running as 4 independent equal-lot 1v1 slots + BE2.0A
          inside ONE $10,000 account — pairwise corr only +0.26..+0.45!) vs Fused Global Pos<=2 `4P_SMART_BE2`!
  [R26_B] CORE-SATELLITE RISK BUDGETING (`4P_SMART_BE2 [$200]` + `N2_ORB [$50/$75, with & without VolGate]`
          + `M15_Crisis [$50/$75]`) — slashing 7-Yr TickDD from 31.1% back to ~16-18% while keeping 7/7 Years & 300+/yr!
  [R26_C] EXACT 7-YEAR REAL-TICK COMPOUNDING (`1.0% / 1.5%`) ON THE LOW-DD MONARCH (`2020-01 -> 2026-12`, 312M TICKS!)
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
def gen_n2_orb_gated(h, l, c, hr, h4_ema50, h1_atr, vol_metric, vol_th):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0; box_hi = -1e9; box_lo = 1e9; traded_day = 0; cur_day_flag = -1
    for i in range(210, n):
        h_i = hr[i]
        if h_i < cur_day_flag:
            box_hi = -1e9; box_lo = 1e9; traded_day = 0; bs = 0; ss = 0
        cur_day_flag = h_i
        if h_i < 7:
            if h[i] > box_hi: box_hi = h[i]
            if l[i] < box_lo: box_lo = l[i]
            bs = 0; ss = 0
        elif h_i >= 20:
            bs = 0; ss = 0
        else:
            v_ok = (vol_th <= 0.0) or (vol_metric[i] >= vol_th)
            if v_ok and bs == 0 and ss == 0 and traded_day == 0 and box_hi > box_lo and h_i <= 18:
                rng = box_hi - box_lo; at = max(1e-9, h1_atr[i])
                if rng >= 0.5 * at and rng <= 4.0 * at:
                    if c[i] > box_hi and c[i] > h4_ema50[i]: bs = 1; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]: ss = 1; traded_day = 1
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def wrap_smart_1v1(cb_in, cs_in):
    n = len(cb_in); cb = np.empty(n, np.int8); cs = np.empty(n, np.int8)
    for i in range(n):
        if cb_in[i] == -1 and cs_in[i] == -1:
            cb[i] = 1; cs[i] = 1  # Zero-Churn SMART_LOCK_1v1 when idle!
        else:
            cb[i] = cb_in[i]; cs[i] = cs_in[i]
    return cb, cs


@njit
def fuse_4p(b1, s1, b2, s2, b3, s3, b4, s4):
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    for i in range(n):
        v = ((1 if b1[i] == 1 else 0) - (1 if s1[i] == 1 else 0)
           + (1 if b2[i] == 1 else 0) - (1 if s2[i] == 1 else 0)
           + (1 if b3[i] == 1 else 0) - (1 if s3[i] == 1 else 0)
           + (1 if b4[i] == 1 else 0) - (1 if s4[i] == 1 else 0))
        if v >= 1:
            cb[i] = 1; cs[i] = -1; conv[i] = 1.0 if v == 1 else (1.4 if v == 2 else 1.8)
        elif v <= -1:
            cb[i] = -1; cs[i] = 1; conv[i] = 1.0 if -v == 1 else (1.4 if -v == 2 else 1.8)
        else:
            cb[i] = 1; cs[i] = 1; conv[i] = 1.0
    return cb, cs, conv


@njit
def replay_r26_multi_engine_ticks(
    ts_ms, bid, ask,
    # Up to K=4 H1/H4 engines + 1 M15 engine in ONE TRUE SHARED $10,000 ACCOUNT!
    h1_ts, cb_mat, cs_mat, cv_mat, at_mat, sl_arr, tp_arr, dr_arr, be_arr, ru_arr, rp_arr,
    m15_ts, cb_m, cs_m, at_m, sl_m, ru_m, rp_m,
    swap_mult, lat_ms, stress, st_eng, st_acc
):
    """
    GENERIC 5-ENGINE (4 H1/H4 + 1 M15) SHARED-ACCOUNT MILLISECOND REAL-TICK SIMULATOR!
      st_eng: shape (5, 14) -> [b_on,b_px,b_oz,b_sl,b_tp,b_sw,b_be, s_on,s_px,s_oz,s_sl,s_tp,s_sw,s_be]
      st_acc: shape (8,)    -> [bal, last_sday, last_dow, at0, at1, at2, at3, at4]
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nh1 = len(h1_ts); nm15 = len(m15_ts); bp1 = 0; bp3 = 0
    K = 4

    bal = st_acc[0]; last_sday = int(st_acc[1]); last_dow = int(st_acc[2])
    cur_at = np.empty(5, np.float64)
    for k in range(5): cur_at[k] = st_acc[3 + k] if st_acc[3 + k] > 0.0 else 15.0

    n_cl = 0; n_w = 0
    fl0 = 0.0
    if nt > 0:
        for k in range(5):
            if st_eng[k, 0] == 1.0: fl0 += (bid[0] - st_eng[k, 1]) * st_eng[k, 2] + st_eng[k, 5] - comm_half * st_eng[k, 2]
            if st_eng[k, 7] == 1.0: fl0 += (st_eng[k, 8] - ask[0]) * st_eng[k, 9] + st_eng[k, 12] - comm_half * st_eng[k, 9]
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
            for k in range(5):
                if st_eng[k, 0] == 1.0: st_eng[k, 5] += sw_l * st_eng[k, 2] * mult
                if st_eng[k, 7] == 1.0: st_eng[k, 12] += sw_s * st_eng[k, 9] * mult
        last_sday = sd; last_dow = dw

        while bp1 < nh1 and t >= h1_ts[bp1] + lat_ms:
            for k in range(K):
                if ru_arr[k] <= 0.0 and rp_arr[k] <= 0.0: continue
                c_b = cb_mat[k, bp1]; c_s = cs_mat[k, bp1]; cv = cv_mat[k, bp1]; at = at_mat[k, bp1]; cur_at[k] = at
                rk = (cur_eq * rp_arr[k] * cv) if rp_arr[k] > 0.0 else (ru_arr[k] * cv)
                tgt = max(1.0, min(150.0, np.floor(rk / max(1e-6, sl_arr[k] * at))))
                dr = dr_arr[k]; slk = sl_arr[k]; tpk = tp_arr[k]

                if dr > 0.0 and c_b == 1 and c_s == 1 and st_eng[k, 0] == 1.0 and st_eng[k, 7] == 1.0:
                    if abs(st_eng[k, 2] - tgt) / max(1.0, tgt) > dr:
                        pb = (bd - st_eng[k, 1]) * st_eng[k, 2] + st_eng[k, 5] - comm_half * st_eng[k, 2]
                        ps = (st_eng[k, 8] - ak) * st_eng[k, 9] + st_eng[k, 12] - comm_half * st_eng[k, 9]
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        st_eng[k, 0] = 0.0; st_eng[k, 3] = 0.0; st_eng[k, 4] = 0.0; st_eng[k, 5] = 0.0; st_eng[k, 6] = 0.0
                        st_eng[k, 7] = 0.0; st_eng[k, 10] = 0.0; st_eng[k, 11] = 0.0; st_eng[k, 12] = 0.0; st_eng[k, 13] = 0.0

                if c_b == -1 and st_eng[k, 0] == 1.0:
                    pb = (bd - st_eng[k, 1]) * st_eng[k, 2] + st_eng[k, 5] - comm_half * st_eng[k, 2]
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    st_eng[k, 0] = 0.0; st_eng[k, 3] = 0.0; st_eng[k, 4] = 0.0; st_eng[k, 5] = 0.0; st_eng[k, 6] = 0.0
                if c_s == -1 and st_eng[k, 7] == 1.0:
                    ps = (st_eng[k, 8] - ak) * st_eng[k, 9] + st_eng[k, 12] - comm_half * st_eng[k, 9]
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    st_eng[k, 7] = 0.0; st_eng[k, 10] = 0.0; st_eng[k, 11] = 0.0; st_eng[k, 12] = 0.0; st_eng[k, 13] = 0.0

                coz = tgt if (st_eng[k, 0] == 0.0 and st_eng[k, 7] == 0.0) else (st_eng[k, 2] if st_eng[k, 0] == 1.0 else st_eng[k, 9])
                if c_b == 1 and st_eng[k, 0] == 0.0:
                    st_eng[k, 0] = 1.0; st_eng[k, 1] = ak; st_eng[k, 2] = coz; st_eng[k, 3] = 0.0; st_eng[k, 4] = 0.0; st_eng[k, 5] = 0.0; st_eng[k, 6] = 0.0; bal -= comm_half * coz
                if c_s == 1 and st_eng[k, 7] == 0.0:
                    st_eng[k, 7] = 1.0; st_eng[k, 8] = bd; st_eng[k, 9] = coz; st_eng[k, 10] = 0.0; st_eng[k, 11] = 0.0; st_eng[k, 12] = 0.0; st_eng[k, 13] = 0.0; bal -= comm_half * coz

                if st_eng[k, 0] == 1.0 and st_eng[k, 7] == 0.0 and st_eng[k, 3] <= 0.0:
                    st_eng[k, 3] = bd - slk * at; st_eng[k, 4] = (ak + tpk * at) if tpk > 0.0 else 0.0; st_eng[k, 6] = 0.0
                elif st_eng[k, 7] == 1.0 and st_eng[k, 0] == 0.0 and st_eng[k, 10] <= 0.0:
                    st_eng[k, 10] = ak + slk * at; st_eng[k, 11] = (bd - tpk * at) if tpk > 0.0 else 0.0; st_eng[k, 13] = 0.0
                elif st_eng[k, 0] == 1.0 and st_eng[k, 7] == 1.0:
                    st_eng[k, 3] = 0.0; st_eng[k, 4] = 0.0; st_eng[k, 6] = 0.0; st_eng[k, 10] = 0.0; st_eng[k, 11] = 0.0; st_eng[k, 13] = 0.0
            bp1 += 1

        # M15 Engine (k=4)
        while bp3 < nm15 and t >= m15_ts[bp3] + lat_ms:
            if ru_m > 0.0 or rp_m > 0.0:
                c_b = cb_m[bp3]; c_s = cs_m[bp3]; at = at_m[bp3]; cur_at[4] = at
                rk = (cur_eq * rp_m) if rp_m > 0.0 else ru_m
                tgt = max(1.0, min(150.0, np.floor(rk / max(1e-6, sl_m * at))))
                if c_b == -1 and st_eng[4, 0] == 1.0:
                    pb = (bd - st_eng[4, 1]) * st_eng[4, 2] + st_eng[4, 5] - comm_half * st_eng[4, 2]
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    st_eng[4, 0] = 0.0; st_eng[4, 3] = 0.0; st_eng[4, 5] = 0.0
                if c_s == -1 and st_eng[4, 7] == 1.0:
                    ps = (st_eng[4, 8] - ak) * st_eng[4, 9] + st_eng[4, 12] - comm_half * st_eng[4, 9]
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    st_eng[4, 7] = 0.0; st_eng[4, 10] = 0.0; st_eng[4, 12] = 0.0
                if c_b == 1 and st_eng[4, 0] == 0.0:
                    st_eng[4, 0] = 1.0; st_eng[4, 1] = ak; st_eng[4, 2] = tgt; st_eng[4, 3] = bd - sl_m * at; st_eng[4, 5] = 0.0; bal -= comm_half * tgt
                if c_s == 1 and st_eng[4, 7] == 0.0:
                    st_eng[4, 7] = 1.0; st_eng[4, 8] = bd; st_eng[4, 9] = tgt; st_eng[4, 10] = ak + sl_m * at; st_eng[4, 12] = 0.0; bal -= comm_half * tgt
            bp3 += 1

        # Tick SL / TP / BE Checks across all 5 engines
        fl = 0.0
        for k in range(5):
            if st_eng[k, 0] == 1.0 and st_eng[k, 7] == 0.0:
                if (st_eng[k, 3] > 0.0 and bd <= st_eng[k, 3]) or (st_eng[k, 4] > 0.0 and bd >= st_eng[k, 4]):
                    pb = (bd - st_eng[k, 1]) * st_eng[k, 2] + st_eng[k, 5] - comm_half * st_eng[k, 2]
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    st_eng[k, 0] = 0.0; st_eng[k, 3] = 0.0; st_eng[k, 4] = 0.0; st_eng[k, 5] = 0.0; st_eng[k, 6] = 0.0
                elif k < 4 and be_arr[k] > 0.0 and st_eng[k, 6] == 0.0 and (bd - st_eng[k, 1]) >= be_arr[k] * cur_at[k]:
                    cand = st_eng[k, 1] + 0.10 * cur_at[k]
                    if cand > st_eng[k, 3]: st_eng[k, 3] = cand
                    st_eng[k, 6] = 1.0
            elif st_eng[k, 7] == 1.0 and st_eng[k, 0] == 0.0:
                if (st_eng[k, 10] > 0.0 and ak >= st_eng[k, 10]) or (st_eng[k, 11] > 0.0 and ak <= st_eng[k, 11]):
                    ps = (st_eng[k, 8] - ak) * st_eng[k, 9] + st_eng[k, 12] - comm_half * st_eng[k, 9]
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    st_eng[k, 7] = 0.0; st_eng[k, 10] = 0.0; st_eng[k, 11] = 0.0; st_eng[k, 12] = 0.0; st_eng[k, 13] = 0.0
                elif k < 4 and be_arr[k] > 0.0 and st_eng[k, 13] == 0.0 and (st_eng[k, 8] - ak) >= be_arr[k] * cur_at[k]:
                    cand = st_eng[k, 8] - 0.10 * cur_at[k]
                    if st_eng[k, 10] <= 0.0 or cand < st_eng[k, 10]: st_eng[k, 10] = cand
                    st_eng[k, 13] = 1.0

            if st_eng[k, 0] == 1.0: fl += (bd - st_eng[k, 1]) * st_eng[k, 2] + st_eng[k, 5] - comm_half * st_eng[k, 2]
            if st_eng[k, 7] == 1.0: fl += (st_eng[k, 8] - ak) * st_eng[k, 9] + st_eng[k, 12] - comm_half * st_eng[k, 9]

        cur_eq = bal + fl
        if cur_eq > mx_eq: mx_eq = cur_eq
        if cur_eq < mn_eq: mn_eq = cur_eq
        end_eq = cur_eq

    st_acc[0] = bal; st_acc[1] = last_sday; st_acc[2] = last_dow
    for k in range(5): st_acc[3 + k] = cur_at[k]
    return end_eq, mx_eq, mn_eq, n_cl, n_w


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 26: 312-MILLION-TICK GRAND ARCHITECTURAL SHOOTOUT — 4-INDEP SMART_1v1 vs CORE-SATELLITE vs 7-YR COMPOUNDING!")
    log("=" * 128)

    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["m15", "h1", "h4"]}
    m15 = bdata["m15"]; h1 = bdata["h1"]; h4 = bdata["h4"]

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
    h4_at1 = h4["atr14"][idx4]

    # Relative Vol metric (H4_ATR/Close vs 1Yr Median)
    h4_vp = h4["atr14"] / np.maximum(1.0, h4["c"])
    h4_vp_med = pd.Series(h4_vp).rolling(1500, min_periods=200).median().bfill().to_numpy(np.float64)
    h4_rv = h4_vp / np.maximum(1e-6, h4_vp_med)
    h1_vp = h4_vp[idx4]; h1_rv = h4_rv[idx4]

    # Fused 4P SMART_LOCK_1v1
    f_cb, f_cs, f_cv = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4)
    # 4 Independent SMART_LOCK_1v1 Pillars (each runs its own 1v1 equal-lot engine!)
    i1_b, i1_s = wrap_smart_1v1(cb1[idx4], cs1[idx4])
    i2_b, i2_s = wrap_smart_1v1(cb2[idx4], cs2[idx4])
    i3_b, i3_s = wrap_smart_1v1(cb3, cs3)
    i4_b, i4_s = wrap_smart_1v1(cb4, cs4)

    # N2 ORB: Ungated vs Vol-Gated (H4_ATR/Price >= 0.42%)
    n2_b0, n2_s0 = gen_n2_orb_gated(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], h1_vp, 0.0)
    n2_bv, n2_sv = gen_n2_orb_gated(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50[idx4], h1["atr14"], h1_vp, 0.0042)

    # M15 Crisis-Alpha (Parameter-Free RelVol >= 1.15x1Yr)
    idx4_m15 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, m15["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    m15_st45 = calc_supertrend(m15["h"], m15["l"], m15["c"], m15["atr14"], 4.5)
    m15_em100 = calc_ema(m15["c"], 100)
    m15_bc, m15_sc = gen_e4_supertrend_gated(m15["c"], m15_st45, m15_em100, h4_rv[idx4_m15], 1.15, 140)

    h1_keep = (h1["blk"][1:] == 0)
    h1_ets = h1["ts_ms"][1:][h1_keep]
    def sh(a): return a[:-1][h1_keep]
    ones_h = np.ones(len(h1_ets), np.float64); z_h = np.zeros(len(h1_ets), np.int8)

    m15_keep = (m15["blk"][1:] == 0)
    m15_ets = m15["ts_ms"][1:][m15_keep]
    s_m15 = (m15_bc[:-1][m15_keep], m15_sc[:-1][m15_keep], m15["atr14"][:-1][m15_keep])

    # Build 2 Engine-Matrix Templates:
    # Template A: 4 Independent Pillars (E1[H4,SL3.5], E2[H4,SL2.5/TP3.5], E3[H1,SL3.0], E4[H1,SL3.5])
    mat_4ind_cb = np.vstack([sh(i1_b), sh(i2_b), sh(i3_b), sh(i4_b)])
    mat_4ind_cs = np.vstack([sh(i1_s), sh(i2_s), sh(i3_s), sh(i4_s)])
    mat_4ind_cv = np.vstack([ones_h, ones_h, ones_h, ones_h])
    mat_4ind_at = np.vstack([sh(h4_at1), sh(h4_at1), sh(h1["atr14"]), sh(h1["atr14"])])
    # Also NAT version of 4 Independent Pillars!
    mat_4nat_cb = np.vstack([sh(cb1[idx4]), sh(cb2[idx4]), sh(cb3), sh(cb4)])
    mat_4nat_cs = np.vstack([sh(cs1[idx4]), sh(cs2[idx4]), sh(cs3), sh(cs4)])

    # Template B: Core-Satellite (Slot 0 = Fused 4P_SMART_BE2, Slot 1 = N2_ORB [ungated or VolGated], Slot 2,3 = off)
    mat_cs0_cb = np.vstack([sh(f_cb), sh(n2_b0), z_h, z_h])
    mat_cs0_cs = np.vstack([sh(f_cs), sh(n2_s0), z_h, z_h])
    mat_csv_cb = np.vstack([sh(f_cb), sh(n2_bv), z_h, z_h])
    mat_csv_cs = np.vstack([sh(f_cs), sh(n2_sv), z_h, z_h])
    mat_cs_cv  = np.vstack([sh(f_cv), ones_h, ones_h, ones_h])
    mat_cs_at  = np.vstack([sh(h4_at1), sh(h1["atr14"]), sh(h1["atr14"]), sh(h1["atr14"])])

    # Configs: (lbl, cb_m, cs_m, cv_m, at_m, sl_a, tp_a, dr_a, be_a, ru_a, rp_a, ru_m, rp_m, swm, lms, strs)
    sl_4ind = np.array([3.5, 2.5, 3.0, 3.5]); tp_4ind = np.array([0.0, 3.5, 0.0, 0.0])
    dr_4ind = np.array([0.35, 0.35, 0.35, 0.35]); dr_0 = np.array([0.0, 0.0, 0.0, 0.0])
    be_4ind = np.array([2.0, 0.0, 2.0, 2.0]); be_0 = np.array([0.0, 0.0, 0.0, 0.0])
    sl_cs   = np.array([2.5, 2.5, 2.5, 2.5]); tp_cs = np.array([0.0, 0.0, 0.0, 0.0])
    dr_cs   = np.array([0.35, 0.0, 0.0, 0.0]); be_cs = np.array([2.0, 2.0, 0.0, 0.0])

    specs = [
        ("4P_FUSED_SMART_BE2    [1xSwFr]", mat_cs0_cb,  mat_cs0_cs,  mat_cs_cv,   mat_cs_at,   sl_cs,   tp_cs,   dr_cs,   be_cs,   np.array([200.,0.,0.,0.]),  np.zeros(4), 0.0, 0.0, 0.0, 150, 1.0),
        ("4P_INDEP_SMART1v1_BE2 [1xSwFr]", mat_4ind_cb, mat_4ind_cs, mat_4ind_cv, mat_4ind_at, sl_4ind, tp_4ind, dr_4ind, be_4ind, np.array([75.,75.,75.,75.]), np.zeros(4), 0.0, 0.0, 0.0, 150, 1.0),
        ("4P_INDEP_SMART1v1_BE2 [2xHRSH]", mat_4ind_cb, mat_4ind_cs, mat_4ind_cv, mat_4ind_at, sl_4ind, tp_4ind, dr_4ind, be_4ind, np.array([75.,75.,75.,75.]), np.zeros(4), 0.0, 0.0, 0.0, 300, 2.0),
        ("4P_INDEP_NAT_NO_BE    [1xSwap]", mat_4nat_cb, mat_4nat_cs, mat_4ind_cv, mat_4ind_at, sl_4ind, tp_4ind, dr_0,    be_0,    np.array([75.,75.,75.,75.]), np.zeros(4), 0.0, 0.0, 1.0, 150, 1.0),
        ("4P_INDEP_NAT_NO_BE    [2xHRSH]", mat_4nat_cb, mat_4nat_cs, mat_4ind_cv, mat_4ind_at, sl_4ind, tp_4ind, dr_0,    be_0,    np.array([75.,75.,75.,75.]), np.zeros(4), 0.0, 0.0, 1.0, 300, 2.0),
        ("CORE_SAT (200/60/0)   [1xSwFr]", mat_cs0_cb,  mat_cs0_cs,  mat_cs_cv,   mat_cs_at,   sl_cs,   tp_cs,   dr_cs,   be_cs,   np.array([200.,60.,0.,0.]),  np.zeros(4), 0.0, 0.0, 0.0, 150, 1.0),
        ("CORE_SAT_VG(200/60/0) [1xSwFr]", mat_csv_cb,  mat_csv_cs,  mat_cs_cv,   mat_cs_at,   sl_cs,   tp_cs,   dr_cs,   be_cs,   np.array([200.,60.,0.,0.]),  np.zeros(4), 0.0, 0.0, 0.0, 150, 1.0),
        ("CORE_SAT_3S(200/60/60)[1xSwFr]", mat_csv_cb,  mat_csv_cs,  mat_cs_cv,   mat_cs_at,   sl_cs,   tp_cs,   dr_cs,   be_cs,   np.array([200.,60.,0.,0.]),  np.zeros(4), 60.0, 0.0, 0.0, 150, 1.0),
        ("CORE_SAT_3S(200/60/60)[2xHRSH]", mat_csv_cb,  mat_csv_cs,  mat_cs_cv,   mat_cs_at,   sl_cs,   tp_cs,   dr_cs,   be_cs,   np.array([200.,60.,0.,0.]),  np.zeros(4), 60.0, 0.0, 0.0, 300, 2.0),
        ("7YR_COMP_4P_FUSED_1.5%[SwFr  ]", mat_cs0_cb,  mat_cs0_cs,  mat_cs_cv,   mat_cs_at,   sl_cs,   tp_cs,   dr_cs,   be_cs,   np.zeros(4), np.array([0.015,0.,0.,0.]), 0.0, 0.0, 0.0, 150, 1.0),
        ("7YR_COMP_4P_INDEP_0.6%[SwFr  ]", mat_4ind_cb, mat_4ind_cs, mat_4ind_cv, mat_4ind_at, sl_4ind, tp_4ind, dr_4ind, be_4ind, np.zeros(4), np.array([0.006,0.006,0.006,0.006]), 0.0, 0.0, 0.0, 150, 1.0),
    ]

    states = {}
    for sp in specs:
        acc0 = np.zeros(8, dtype=np.float64); acc0[0] = 10000.0
        states[sp[0]] = {"eng": np.zeros((5, 14), dtype=np.float64), "acc": acc0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0, "m_eq": [], "m_pnl": [], "m_yr": [], "cl": 0, "w": 0}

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
            ets1_m = h1_ets[m1]; ets3_m = m15_ets[m3]
            m15_b_m = s_m15[0][m3]; m15_s_m = s_m15[1][m3]; m15_a_m = s_m15[2][m3]
            for lbl, cbm, csm, cvm, atm, sla, tpa, dra, bea, rua, rpa, rum, rpm, swm, lms, strs in specs:
                st = states[lbl]
                end_eq, mx_eq, mn_eq, n_cl, n_w = replay_r26_multi_engine_ticks(
                    ts_ms, bid, ask,
                    ets1_m, cbm[:, m1], csm[:, m1], cvm[:, m1], atm[:, m1], sla, tpa, dra, bea, rua, rpa,
                    ets3_m, m15_b_m, m15_s_m, m15_a_m, 3.5, rum, rpm,
                    swm, lms, strs, st["eng"], st["acc"]
                )
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq); st["m_yr"].append(y)
                st["cl"] += n_cl; st["w"] += n_w

    log(f"  Replayed {tot_ticks:,} OFFICIAL EXNESS REAL TICKS (84 Months: 2020-2026) in {time.time()-t_rt:.1f}s!\n")
    r26 = {}
    for sp in specs:
        lbl = sp[0]; st = states[lbl]
        mp = np.array(st["m_pnl"]); my = np.array(st["m_yr"])
        net = st["m_eq"][-1] - 10000.0
        gw = float(mp[mp > 0].sum()); gl = float(-mp[mp <= 0].sum())
        yr_nets = [float(mp[my == y].sum()) for y in range(2020, 2027)]
        pos_yrs = sum(1 for x in yr_nets if x > 0)
        oos_net = float(mp[my >= 2025].sum())
        oos_m = int((mp[my >= 2025] > 0).sum())
        y_str = " ".join(f"{str(y)[2:]}:{v:+5.0f}" for y, v in zip(range(2020, 2027), yr_nets))
        res = {
            "net": float(net), "oos_net": oos_net, "oos_m": oos_m,
            "dd": float(st["max_dd"]), "dd_pct": float(st["max_dd_pct"]),
            "romad": float(net / st["max_dd"]) if st["max_dd"] > 1e-6 else 0.0,
            "m_pf": float(gw / gl) if gl > 1e-6 else 9.99,
            "mcr": float(100.0 * (mp > 0).mean()), "pos_m": int((mp > 0).sum()),
            "pos_yrs": pos_yrs, "yr_nets": yr_nets, "cl": int(st["cl"]),
            "wr": float(100.0 * st["w"] / max(1, st["cl"])), "m_eq": [float(x) for x in st["m_eq"]],
        }
        r26[lbl] = res
        log(f"  {lbl:32s} | 7Yr:${res['net']:+8.0f} | DD:${res['dd']:5.0f}({res['dd_pct']:4.1f}%) | RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | "
            f"MCR={res['pos_m']:2d}/84({res['mcr']:4.1f}%) | {pos_yrs}/7Y | OOS:${oos_net:+6.0f}({oos_m:2d}/24) | Cl={res['cl']:4d}")
        log(f"      Annual PnL -> {y_str}")

    log(f"\nROUND 26 COMPLETE in {time.time()-t_all:.1f}s!")

    with open("/content/hedge_1v1_r26_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r26_results.json", "w") as f:
        json.dump({"tot_ticks": int(tot_ticks), "r26": r26}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 85)
    for lbl, col, ls, lw in [
        ("4P_FUSED_SMART_BE2    [1xSwFr]", "#1976D2", "--", 2.0),
        ("4P_INDEP_SMART1v1_BE2 [1xSwFr]", "#2E7D32", "-", 2.6),
        ("4P_INDEP_NAT_NO_BE    [1xSwap]", "#00897B", "-.", 2.2),
        ("CORE_SAT_3S(200/60/60)[1xSwFr]", "#7B1FA2", "-", 2.4),
    ]:
        axes[0].plot(x_m, r26[lbl]["m_eq"], label=f"{lbl.strip()} (${r26[lbl]['net']:+,.0f}, DD {r26[lbl]['dd_pct']:.1f}%)", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(60.5, color="black", ls="--", alpha=0.5)
    axes[0].set_title("Round 26 — 312M Real-Tick 7-Year Fixed-Risk Equity (2020-2026)")
    axes[0].set_xlabel("Month (1-60=IS 2020-24 | 61-84=Sealed OOS 2025-26)"); axes[0].set_ylabel("TRUE Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    for lbl, col, lw in [
        ("7YR_COMP_4P_FUSED_1.5%[SwFr  ]", "#1976D2", 2.4),
        ("7YR_COMP_4P_INDEP_0.6%[SwFr  ]", "#E65100", 2.6),
    ]:
        axes[1].plot(x_m, r26[lbl]["m_eq"], label=f"{lbl.strip()} (${r26[lbl]['net']:+,.0f}, DD {r26[lbl]['dd_pct']:.1f}%)", color=col, lw=lw)
    axes[1].axhline(10000, color="gray", ls=":", lw=1); axes[1].axvline(60.5, color="black", ls="--", alpha=0.5)
    axes[1].set_title("Round 26 — 7-Year Real-Tick Compounding Growth ($10,000 -> ?)")
    axes[1].set_xlabel("Month (1=Jan 2020 .. 84=Dec 2026)"); axes[1].set_ylabel("TRUE Compounded Equity ($)")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r26_7yr_312m_shootout.png", dpi=150)


if __name__ == "__main__":
    main()
