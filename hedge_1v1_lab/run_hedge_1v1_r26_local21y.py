#!/usr/bin/env python3
"""
ROUND 26A (LOCAL ZERO-CU 21-YEAR PROOF ON mega_bundle.npz: 2004 -> 2024!):
  Tests the exact Round 26 Architectural Shootout across 21 FULL YEARS (ALL 5 ERAS: GFC, Peak, -45% Crash, Chop, IS!):
    1) 4P_FUSED_SMART_BE2    (Strict Global Pos<=2 Zero-Churn Equal-Lot 1v1 Hedge)
    2) 4P_INDEP_SMART1v1_BE2 (4 Independent Equal-Lot 1v1 Engines: E1+E2+E3+E4 in ONE $10,000 Account!)
    3) 4P_INDEP_NAT_NO_BE    (4 Independent Natural Engines: E1+E2+E3+E4 in ONE $10,000 Account!)
    4) 4P_INDEP_NAT_BE2      (4 Independent Natural Engines + BE 2.0A!)
    5) Pairwise 4x4 Monthly Correlation Matrix between E1, E2, E3, E4 across ALL 21 YEARS (252 Months!)
    6) 21-Year Realistic Compounding ($10,000 -> ? across 2004-2024!)
"""
import json
import time
import numpy as np
import pandas as pd

MEGA_NPZ = "/root/gold_21yr_lab/quant_mega_lab/mega_bundle.npz"

try:
    from numba import njit
except ImportError:
    def njit(fn):
        return fn


@njit
def calc_ema(c, span):
    n = len(c); out = np.empty(n, np.float64)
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
def gen_e2_r7a(c, vr, hi8, lo8, ema100):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        comp = vr[i - 1] < 0.95
        if bs == 0:
            if comp and c[i] > hi8[i] and c[i] > ema100[i]: bs = 1; bh = 0
        else:
            bh += 1
            if bh >= 80: bs = 0; bh = 0
        if ss == 0:
            if comp and c[i] < lo8[i] and c[i] < ema100[i]: ss = 1; sh = 0
        else:
            sh += 1
            if sh >= 80: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e3_keltslope(c, atr, ema_fast, ema_slow):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        at = max(1e-9, atr[i]); slp = (ema_fast[i] - ema_fast[i - 5]) / at
        if bs == 0:
            if slp >= 0.8 and c[i] > ema_fast[i] + 1.5 * at and c[i] > ema_slow[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < ema_fast[i] or bh >= 100: bs = 0; bh = 0
        if ss == 0:
            if slp <= -0.8 and c[i] < ema_fast[i] - 1.5 * at and c[i] < ema_slow[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > ema_fast[i] or sh >= 100: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e4_supertrend(c, st_dir, ema):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            if st_dir[i] == 1 and st_dir[i - 1] == -1 and c[i] > ema[i]: bs = 1; bh = 0
        else:
            bh += 1
            if st_dir[i] == -1 or bh >= 140: bs = 0; bh = 0
        if ss == 0:
            if st_dir[i] == -1 and st_dir[i - 1] == 1 and c[i] < ema[i]: ss = 1; sh = 0
        else:
            sh += 1
            if st_dir[i] == 1 or sh >= 140: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def wrap_smart_1v1(cb_in, cs_in):
    n = len(cb_in); cb = np.empty(n, np.int8); cs = np.empty(n, np.int8)
    for i in range(n):
        if cb_in[i] == -1 and cs_in[i] == -1: cb[i] = 1; cs[i] = 1
        else: cb[i] = cb_in[i]; cs[i] = cs_in[i]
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
def sim_4eng_bars(
    o, h, l, c, sp_real, blk, dow, sday, ym,
    cb_mat, cs_mat, cv_mat, at_mat, sl_arr, tp_arr, dr_arr, be_arr, ru_arr, rp_arr,
    swap_mult, stress, i_start, i_end
):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    st = np.zeros((4, 14), np.float64)
    bal = 10000.0; cur_eq = 10000.0; n_tr = 0; n_w = 0
    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; px_ref = c[b]
        comm_half = 0.000014 * px_ref * stress
        sw_l = -0.000048 * px_ref * stress * swap_mult
        sw_s = -0.000008 * px_ref * stress * swap_mult
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            for k in range(4):
                if st[k, 0] == 1.0: st[k, 5] += sw_l * st[k, 2] * mult
                if st[k, 7] == 1.0: st[k, 12] += sw_s * st[k, 9] * mult

        if idx > 0:
            for k in range(4):
                if ru_arr[k] <= 0.0 and rp_arr[k] <= 0.0: continue
                at = at_mat[k, b]; slp = 0.015 * at * stress
                c_b = cb_mat[k, b - 1]; c_s = cs_mat[k, b - 1]; cv = cv_mat[k, b - 1]
                rk = (cur_eq * rp_arr[k] * cv) if rp_arr[k] > 0.0 else (ru_arr[k] * cv)
                tgt = rk / max(1e-9, sl_arr[k] * at)
                dr = dr_arr[k]; slk = sl_arr[k]; tpk = tp_arr[k]

                if dr > 0.0 and c_b == 1 and c_s == 1 and st[k, 0] == 1.0 and st[k, 7] == 1.0 and blk[b] == 0:
                    if abs(st[k, 2] - tgt) / max(1e-9, tgt) > dr:
                        pb = (o[b] - slp - st[k, 1]) * st[k, 2] + st[k, 5] - comm_half * st[k, 2]
                        ps = (st[k, 8] - (o[b] + sp + slp)) * st[k, 9] + st[k, 12] - comm_half * st[k, 9]
                        bal += pb + ps; n_tr += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        for q in range(14): st[k, q] = 0.0
                if c_b == -1 and st[k, 0] == 1.0:
                    pb = (o[b] - slp - st[k, 1]) * st[k, 2] + st[k, 5] - comm_half * st[k, 2]
                    bal += pb; n_tr += 1
                    if pb > 0: n_w += 1
                    for q in range(7): st[k, q] = 0.0
                if c_s == -1 and st[k, 7] == 1.0:
                    ps = (st[k, 8] - (o[b] + sp + slp)) * st[k, 9] + st[k, 12] - comm_half * st[k, 9]
                    bal += ps; n_tr += 1
                    if ps > 0: n_w += 1
                    for q in range(7, 14): st[k, q] = 0.0

                coz = tgt if (st[k, 0] == 0.0 and st[k, 7] == 0.0) else (st[k, 2] if st[k, 0] == 1.0 else st[k, 9])
                if blk[b] == 0:
                    if c_b == 1 and st[k, 0] == 0.0:
                        st[k, 0] = 1.0; st[k, 1] = o[b] + sp + slp; st[k, 2] = coz; st[k, 3] = 0.0; st[k, 4] = 0.0; st[k, 5] = 0.0; st[k, 6] = 0.0; bal -= comm_half * coz
                    if c_s == 1 and st[k, 7] == 0.0:
                        st[k, 7] = 1.0; st[k, 8] = o[b] - slp; st[k, 9] = coz; st[k, 10] = 0.0; st[k, 11] = 0.0; st[k, 12] = 0.0; st[k, 13] = 0.0; bal -= comm_half * coz
                if st[k, 0] == 1.0 and st[k, 7] == 0.0 and st[k, 3] <= 0.0:
                    st[k, 3] = o[b] - slk * at; st[k, 4] = (o[b] + tpk * at) if tpk > 0.0 else 0.0; st[k, 6] = 0.0
                elif st[k, 7] == 1.0 and st[k, 0] == 0.0 and st[k, 10] <= 0.0:
                    st[k, 10] = o[b] + slk * at; st[k, 11] = (o[b] - tpk * at) if tpk > 0.0 else 0.0; st[k, 13] = 0.0
                elif st[k, 0] == 1.0 and st[k, 7] == 1.0:
                    st[k, 3] = st[k, 4] = st[k, 6] = st[k, 10] = st[k, 11] = st[k, 13] = 0.0

        fl = 0.0
        for k in range(4):
            at = at_mat[k, b]; slp = 0.015 * at * stress
            if st[k, 0] == 1.0 and st[k, 7] == 0.0:
                if st[k, 3] > 0.0 and l[b] <= st[k, 3]:
                    pb = (min(o[b], st[k, 3]) - slp - st[k, 1]) * st[k, 2] + st[k, 5] - comm_half * st[k, 2]
                    bal += pb; n_tr += 1
                    if pb > 0: n_w += 1
                    for q in range(7): st[k, q] = 0.0
                elif st[k, 4] > 0.0 and h[b] >= st[k, 4]:
                    pb = (st[k, 4] - st[k, 1]) * st[k, 2] + st[k, 5] - comm_half * st[k, 2]
                    bal += pb; n_tr += 1
                    if pb > 0: n_w += 1
                    for q in range(7): st[k, q] = 0.0
                elif be_arr[k] > 0.0 and st[k, 6] == 0.0 and (h[b] - st[k, 1]) >= be_arr[k] * at:
                    cand = st[k, 1] + 0.10 * at
                    if cand > st[k, 3]: st[k, 3] = cand
                    st[k, 6] = 1.0
            elif st[k, 7] == 1.0 and st[k, 0] == 0.0:
                if st[k, 10] > 0.0 and h[b] + sp >= st[k, 10]:
                    ps = (st[k, 8] - (max(o[b] + sp, st[k, 10]) + slp)) * st[k, 9] + st[k, 12] - comm_half * st[k, 9]
                    bal += ps; n_tr += 1
                    if ps > 0: n_w += 1
                    for q in range(7, 14): st[k, q] = 0.0
                elif st[k, 11] > 0.0 and l[b] + sp <= st[k, 11]:
                    ps = (st[k, 8] - st[k, 11]) * st[k, 9] + st[k, 12] - comm_half * st[k, 9]
                    bal += ps; n_tr += 1
                    if ps > 0: n_w += 1
                    for q in range(7, 14): st[k, q] = 0.0
                elif be_arr[k] > 0.0 and st[k, 13] == 0.0 and (st[k, 8] - (l[b] + sp)) >= be_arr[k] * at:
                    cand = st[k, 8] - 0.10 * at
                    if st[k, 10] <= 0.0 or cand < st[k, 10]: st[k, 10] = cand
                    st[k, 13] = 1.0
            if st[k, 0] == 1.0: fl += (c[b] - st[k, 1]) * st[k, 2] + st[k, 5] - comm_half * st[k, 2]
            if st[k, 7] == 1.0: fl += (st[k, 8] - (c[b] + sp)) * st[k, 9] + st[k, 12] - comm_half * st[k, 9]
        cur_eq = bal + fl; eq_c[idx] = cur_eq

    # Stats
    net = eq_c[-1] - 10000.0; pk = eq_c[0]; max_dd = 0.0; max_ddp = 0.0
    for i in range(n_seg):
        if eq_c[i] > pk: pk = eq_c[i]
        dd = pk - eq_c[i]
        if dd > max_dd: max_dd = dd
        ddp = 100.0 * dd / max(1.0, pk)
        if ddp > max_ddp: max_ddp = ddp
    m_pos = 0; m_tot = 0; g_w = 0.0; g_l = 0.0; cur_ym = ym[i_start]; ms = eq_c[0]
    for i in range(1, n_seg):
        if ym[i_start + i] != cur_ym or i == n_seg - 1:
            ee = eq_c[i - 1] if ym[i_start + i] != cur_ym else eq_c[i]
            dm = ee - ms; m_tot += 1
            if dm > 0.0: m_pos += 1; g_w += dm
            else: g_l -= dm
            cur_ym = ym[i_start + i]; ms = ee
    return eq_c, (net, max_dd, max_ddp, net / max(1e-6, max_dd), g_w / max(1e-6, g_l), 100.0 * m_pos / max(1, m_tot), n_tr, 100.0 * n_w / max(1, n_tr))


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def main():
    t0 = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 26A (LOCAL ZERO-CU 21-YEAR PROOF: 2004-2024): 4-INDEP SMART_1v1 vs FUSED GLOBAL Pos<=2 + 4x4 CORR MATRIX!")
    log("=" * 128)

    mz = np.load(MEGA_NPZ)
    h4 = load_mega_tf(mz, "h4"); h1 = load_mega_tf(mz, "h1")
    i0 = max(210, int(np.argmax(h1["yr"] >= 2004)))
    i1 = int(np.argmax(h1["yr"] > 2024)) if (h1["yr"] > 2024).any() else len(h1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]

    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)

    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_at1 = h4["atr14"][idx4]

    f_cb, f_cs, f_cv = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4)
    i1_b, i1_s = wrap_smart_1v1(cb1[idx4], cs1[idx4]); i2_b, i2_s = wrap_smart_1v1(cb2[idx4], cs2[idx4])
    i3_b, i3_s = wrap_smart_1v1(cb3, cs3); i4_b, i4_s = wrap_smart_1v1(cb4, cs4)

    n = len(h1["c"]); ones = np.ones(n, np.float64); z_i = np.zeros(n, np.int8)
    m_fus_cb = np.vstack([f_cb, z_i, z_i, z_i]); m_fus_cs = np.vstack([f_cs, z_i, z_i, z_i])
    m_fus_cv = np.vstack([f_cv, ones, ones, ones]); m_fus_at = np.vstack([h4_at1, h4_at1, h4_at1, h4_at1])

    m_ind_cb = np.vstack([i1_b, i2_b, i3_b, i4_b]); m_ind_cs = np.vstack([i1_s, i2_s, i3_s, i4_s])
    m_nat_cb = np.vstack([cb1[idx4], cb2[idx4], cb3, cb4]); m_nat_cs = np.vstack([cs1[idx4], cs2[idx4], cs3, cs4])
    m_ind_cv = np.vstack([ones, ones, ones, ones]); m_ind_at = np.vstack([h4_at1, h4_at1, h1["atr14"], h1["atr14"]])

    sl_4 = np.array([3.5, 2.5, 3.0, 3.5]); tp_4 = np.array([0.0, 3.5, 0.0, 0.0])
    dr_4 = np.array([0.35, 0.35, 0.35, 0.35]); dr_0 = np.zeros(4)
    be_4 = np.array([2.0, 0.0, 2.0, 2.0]); be_0 = np.zeros(4)
    sl_f = np.array([2.5, 2.5, 2.5, 2.5]); tp_f = np.zeros(4); dr_f = np.array([0.35, 0., 0., 0.]); be_f = np.array([2.0, 0., 0., 0.])

    # 1. Pairwise 21-Year (252-Month) Correlation Matrix of E1, E2, E3, E4!
    p_mon = {}
    for k, pnm in enumerate(["E1_H4_R3C", "E2_H4_SqzTP", "E3_H1_Kelt", "E4_H1_SupT"]):
        ru = np.zeros(4); ru[k] = 100.0
        eq_k, st_k = sim_4eng_bars(h1["o"], h1["h"], h1["l"], h1["c"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                   m_nat_cb, m_nat_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_0, be_0, ru, np.zeros(4), 1.0, 1.0, i0, i1)
        p_mon[pnm] = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq_k}).groupby("ym")["eq"].last().diff().fillna(0.0)
        log(f"  STANDALONE {pnm:14s} (21yr, $100) | Net=${st_k[0]:+7.0f} | DD=${st_k[1]:5.0f} | RoM={st_k[3]:4.2f} | MPF={st_k[4]:4.2f} | Tr={int(st_k[6]):4d} | WR={st_k[7]:4.1f}%")
    corr_df = pd.DataFrame(p_mon).corr()
    log("\n  21-Year (252-Month) Pairwise Monthly Correlation Matrix:")
    for r_nm in corr_df.index:
        log("    " + f"{r_nm:14s}: " + "  ".join(f"{c_nm[:6]}={corr_df.loc[r_nm, c_nm]:+.2f}" for c_nm in corr_df.columns))

    # 2. 21-Year Architectural Shootout (ALL 5 ERAS + 1x & 2x HARSH + Compounding!)
    log("\n[21-YEAR ARCHITECTURAL SHOOTOUT (2004-2024, ALL 5 ERAS, REALISTIC NOTIONAL SWAP!)]")
    cfgs = [
        ("4P_FUSED_SMART_BE2    [1xSwFr]", m_fus_cb, m_fus_cs, m_fus_cv, m_fus_at, sl_f, tp_f, dr_f, be_f, np.array([200.,0.,0.,0.]), np.zeros(4), 0.0, 1.0),
        ("4P_FUSED_SMART_BE2    [2xHRSH]", m_fus_cb, m_fus_cs, m_fus_cv, m_fus_at, sl_f, tp_f, dr_f, be_f, np.array([200.,0.,0.,0.]), np.zeros(4), 0.0, 2.0),
        ("4P_INDEP_SMART1v1_BE2 [1xSwFr]", m_ind_cb, m_ind_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_4, be_4, np.array([75.,75.,75.,75.]), np.zeros(4), 0.0, 1.0),
        ("4P_INDEP_SMART1v1_BE2 [1xSwap]", m_ind_cb, m_ind_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_4, be_4, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 1.0),
        ("4P_INDEP_SMART1v1_BE2 [2xHRSH]", m_ind_cb, m_ind_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_4, be_4, np.array([75.,75.,75.,75.]), np.zeros(4), 0.0, 2.0),
        ("4P_INDEP_NAT_NO_BE    [1xSwap]", m_nat_cb, m_nat_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 1.0),
        ("4P_INDEP_NAT_NO_BE    [2xHRSH]", m_nat_cb, m_nat_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 2.0),
        ("4P_INDEP_NAT_BE2      [1xSwap]", m_nat_cb, m_nat_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_0, be_4, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 1.0),
        ("21YR_COMP_FUSED_1.0%  [SwFr  ]", m_fus_cb, m_fus_cs, m_fus_cv, m_fus_at, sl_f, tp_f, dr_f, be_f, np.zeros(4), np.array([0.010,0.,0.,0.]), 0.0, 1.0),
        ("21YR_COMP_INDEP_0.5%  [SwFr  ]", m_ind_cb, m_ind_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_4, be_4, np.zeros(4), np.array([0.005,0.005,0.005,0.005]), 0.0, 1.0),
        ("21YR_COMP_INDEP_NAT.5%[Swap  ]", m_nat_cb, m_nat_cs, m_ind_cv, m_ind_at, sl_4, tp_4, dr_0, be_0, np.zeros(4), np.array([0.005,0.005,0.005,0.005]), 1.0, 1.0),
    ]
    res_map = {}
    for nm, cbm, csm, cvm, atm, sla, tpa, dra, bea, rua, rpa, swm, strs in cfgs:
        _, st_all = sim_4eng_bars(h1["o"], h1["h"], h1["l"], h1["c"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                  cbm, csm, cvm, atm, sla, tpa, dra, bea, rua, rpa, swm, strs, i0, i1)
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(h1["yr"] >= y0)))
            j1 = int(np.argmax(h1["yr"] > y1)) if (h1["yr"] > y1).any() else len(h1["c"])
            _, se = sim_4eng_bars(h1["o"], h1["h"], h1["l"], h1["c"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                  cbm, csm, cvm, atm, sla, tpa, dra, bea, rua, rpa, swm, strs, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm:32s} | E1:{enets[0]:+7.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+7.0f} | "
            f"21Y:${st_all[0]:+9.0f} DD:{st_all[2]:4.1f}% RoM={st_all[3]:5.2f} PF={st_all[4]:4.2f} MCR={st_all[5]:4.1f}% ({pe}/5) Tr={int(st_all[6]):4d}")
        res_map[nm.strip()] = {"eras": enets, "net": float(st_all[0]), "dd_pct": float(st_all[2]), "romad": float(st_all[3]), "m_pf": float(st_all[4]), "mcr": float(st_all[5]), "pe": pe, "tr": int(st_all[6])}

    log(f"\nROUND 26A LOCAL 21-YEAR PROOF COMPLETE in {time.time()-t0:.1f}s!")
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r26a_local21y_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r26a_local21y_results.json", "w") as f:
        json.dump(res_map, f, indent=2)


if __name__ == "__main__":
    main()
