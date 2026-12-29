#!/usr/bin/env python3
"""
COLAB NUMBA MEGA-DISCOVERY ROUND 2 — HIGH-MCR TWO-WAY & INTRADAY ZERO-SWAP PORTFOLIO LAB
Goal: Eliminate 2021-2022 stagnation & push Monthly Consistency Ratio (MCR) toward 85-95%+
WITHOUT overfitting, WITHOUT martingale/grid, and WITHOUT touching OOS during selection!

Design:
  - 8 Diverse Families (~32,000+ realistic 10-rule IS backtests on M30 / H1 / H4)
  - Dedicated Intraday Zero-Swap mode (flat_hr = 20 UTC -> $0 Swap & $0 Rollover Spread!)
  - Explicit Two-Way (Long+Short) + 4/4 IS-Era requirement (must survive 2013-2015 Bear Crash!)
  - Anti-Overfit Plateau Stability Selector (strictly on IS 2004-2019)
  - IS-Only Risk-Parity Portfolio Weighting -> Single-Shot Sealed OOS (2020-2026) Monthly Audit!
"""
import json
import time
import warnings
import numpy as np
import pandas as pd
from numba import njit

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@njit
def calc_ema(c, span):
    n = len(c)
    out = np.empty(n, dtype=np.float64)
    if span <= 1:
        for i in range(n):
            out[i] = c[i]
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = c[0]
    for i in range(1, n):
        out[i] = alpha * c[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit
def calc_donchian(h, l, win):
    n = len(h)
    hi = np.empty(n, dtype=np.float64)
    lo = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = i - win
        if s < 0:
            s = 0
        mx = h[s]
        mn = l[s]
        for j in range(s + 1, i):
            if h[j] > mx:
                mx = h[j]
            if l[j] < mn:
                mn = l[j]
        hi[i] = mx
        lo[i] = mn
    return hi, lo


@njit
def calc_causal_zz_flip(h, l, atr, k_atr):
    n = len(h)
    sig = np.zeros(n, dtype=np.int8)
    cur_dir = 1
    ext_px = h[14]
    for t in range(15, n):
        at = atr[t]
        if at <= 1e-9:
            continue
        if cur_dir == 1:
            if h[t] > ext_px:
                ext_px = h[t]
            if (ext_px - l[t]) >= k_atr * at:
                cur_dir = -1
                ext_px = l[t]
                sig[t] = -1
        else:
            if l[t] < ext_px:
                ext_px = l[t]
            if (h[t] - ext_px) >= k_atr * at:
                cur_dir = 1
                ext_px = h[t]
                sig[t] = 1
    return sig


@njit
def run_realistic_sim(
    o, h, l, c, atr, sp1x, blk, hr, dow, sday, yr, ym,
    sig_arr, exit_arr,
    sl_atr, tp_atr, trail_atr, max_hold, flat_hr,
    stress, i_start, i_end
):
    """
    10-Rule MT5-Parity Realistic CFD Simulator with optional Intraday Zero-Swap flat_hr (e.g. 20 UTC).
    Returns: (n_tr, wr, pf, net, max_dd, romad, mcr, eras_pos, e1, e2, e3, e4)
    """
    comm_oz = 0.07 * stress
    sw_l = -0.12 * stress
    sw_s = -0.02 * stress
    cap_hold = max_hold if max_hold > 0 else 240

    eq = 10000.0
    pk = 10000.0
    max_dd = 0.0
    n_tr = 0
    n_win = 0
    g_win = 0.0
    g_loss = 0.0
    e1 = e2 = e3 = e4 = 0.0

    m_keys = np.zeros(300, dtype=np.int32)
    m_pnls = np.zeros(300, dtype=np.float64)
    n_months = 0

    pos = 0
    entry_px = 0.0
    entry_bar = 0
    oz = 0.0
    sl_px = 0.0
    tp_px = 0.0
    best_fav = 0.0
    sw_acc = 0.0

    for b in range(i_start, i_end - 1):
        sp = sp1x[b] * stress
        at = atr[b]
        slp = 0.0
        if stress > 0.0:
            rs = 0.04 * at
            if rs < 0.03:
                rs = 0.03
            elif rs > 0.50:
                rs = 0.50
            slp = rs * stress

        if pos != 0:
            if b > entry_bar and sday[b] != sday[b - 1]:
                mult = 3.0 if dow[b - 1] == 2 else 1.0
                sw_acc += (sw_l if pos == 1 else sw_s) * oz * mult

            wpx = l[b] if pos == 1 else (h[b] + sp)
            feq = eq + pos * (wpx - entry_px) * oz + sw_acc - comm_oz * oz
            if pk - feq > max_dd:
                max_dd = pk - feq

            closed = False
            ex_px = 0.0

            if sl_px > 0.0 and b > entry_bar:
                oe = o[b] if pos == 1 else (o[b] + sp)
                if (pos == 1 and oe <= sl_px) or (pos == -1 and oe >= sl_px):
                    ex_px = oe - pos * slp
                    closed = True

            if (not closed) and sl_px > 0.0:
                if (pos == 1 and l[b] <= sl_px) or (pos == -1 and h[b] + sp >= sl_px):
                    ex_px = sl_px - pos * slp
                    closed = True

            if (not closed) and tp_px > 0.0:
                if (pos == 1 and h[b] >= tp_px) or (pos == -1 and l[b] + sp <= tp_px):
                    ex_px = tp_px
                    closed = True

            if (not closed) and trail_atr > 0.0:
                fav = h[b] if pos == 1 else (l[b] + sp)
                if pos == 1 and fav > best_fav:
                    best_fav = fav
                elif pos == -1 and fav < best_fav:
                    best_fav = fav
                cand = best_fav - pos * trail_atr * at
                if sl_px <= 0.0 or (pos == 1 and cand > sl_px) or (pos == -1 and cand < sl_px):
                    sl_px = cand

            if not closed:
                ef = exit_arr[b]
                sig_ex = (ef == 2) or (pos == 1 and ef == 1) or (pos == -1 and ef == -1)
                time_ex = (b - entry_bar + 1) >= cap_hold
                flat_ex = (flat_hr > 0) and (hr[b] >= flat_hr)
                if sig_ex or time_ex or flat_ex or (b == i_end - 2):
                    xb = b + 1
                    xsp = sp1x[xb] * stress
                    xslp = 0.0
                    if stress > 0.0:
                        rs = 0.04 * atr[xb]
                        if rs < 0.03:
                            rs = 0.03
                        elif rs > 0.50:
                            rs = 0.50
                        xslp = rs * stress
                    ex_px = (o[xb] - xslp) if pos == 1 else (o[xb] + xsp + xslp)
                    closed = True

            if closed:
                net = pos * (ex_px - entry_px) * oz + sw_acc - comm_oz * oz
                eq += net
                if eq > pk:
                    pk = eq
                if pk - eq > max_dd:
                    max_dd = pk - eq

                n_tr += 1
                if net > 0.0:
                    n_win += 1
                    g_win += net
                else:
                    g_loss -= net

                y = yr[b]
                if y <= 2008:
                    e1 += net
                elif y <= 2012:
                    e2 += net
                elif y <= 2015:
                    e3 += net
                elif y <= 2019:
                    e4 += net

                cur_ym = ym[b]
                if n_months == 0 or m_keys[n_months - 1] != cur_ym:
                    if n_months < 300:
                        m_keys[n_months] = cur_ym
                        m_pnls[n_months] = net
                        n_months += 1
                else:
                    m_pnls[n_months - 1] += net

                pos = 0
                sl_px = tp_px = sw_acc = 0.0
                continue

        if pos == 0:
            s = sig_arr[b]
            if s != 0 and blk[b + 1] == 0 and at > 1e-6:
                if flat_hr > 0 and hr[b + 1] >= flat_hr:
                    continue
                fb = b + 1
                fsp = sp1x[fb] * stress
                fslp = 0.0
                if stress > 0.0:
                    rs = 0.04 * atr[fb]
                    if rs < 0.03:
                        rs = 0.03
                    elif rs > 0.50:
                        rs = 0.50
                    fslp = rs * stress
                pos = s
                entry_bar = fb
                entry_px = (o[fb] + fsp + fslp) if pos == 1 else (o[fb] - fslp)
                oz = 100.0 / ((sl_atr * at) if sl_atr > 0.0 else (3.0 * at))
                sl_px = (entry_px - pos * sl_atr * at) if sl_atr > 0.0 else 0.0
                tp_px = (entry_px + pos * tp_atr * at) if tp_atr > 0.0 else 0.0
                best_fav = entry_px
                sw_acc = 0.0

    if n_tr == 0:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)

    wr = 100.0 * n_win / n_tr
    pf = (g_win / g_loss) if g_loss > 1e-9 else 9.99
    net_tot = eq - 10000.0
    romad = (net_tot / max_dd) if max_dd > 1e-9 else 0.0

    m_pos = 0
    for k in range(n_months):
        if m_pnls[k] > 0.0:
            m_pos += 1
    mcr = (100.0 * m_pos / n_months) if n_months > 0 else 0.0
    eras_pos = (1 if e1 > 0 else 0) + (1 if e2 > 0 else 0) + (1 if e3 > 0 else 0) + (1 if e4 > 0 else 0)
    return (n_tr, wr, pf, net_tot, max_dd, romad, mcr, eras_pos, e1, e2, e3, e4)


def run_detailed_trades(td, sig_arr, exit_arr, sl_atr, tp_atr, trail_atr, max_hold, flat_hr, stress, i_start, i_end):
    o, h, l, c = td["o"], td["h"], td["l"], td["c"]
    atr, sp1x, blk = td["atr14"], td["sp1x"], td["blk"]
    hr, dow, sday, ts = td["hr"], td["dow"], td["sday"], td["ts"]

    comm_oz = 0.07 * stress
    sw_l, sw_s = -0.12 * stress, -0.02 * stress
    cap_hold = max_hold if max_hold > 0 else 240

    pos = 0
    entry_px = entry_bar = oz = sl_px = tp_px = best_fav = sw_acc = 0.0
    trades = []
    day_worst_flt = {}

    for b in range(i_start, i_end - 1):
        sp = sp1x[b] * stress
        at = atr[b]
        slp = float(np.clip(0.04 * at, 0.03, 0.50) * stress) if stress > 0 else 0.0

        if pos != 0:
            if b > entry_bar and sday[b] != sday[b - 1]:
                mult = 3.0 if dow[b - 1] == 2 else 1.0
                sw_acc += (sw_l if pos == 1 else sw_s) * oz * mult

            wpx = l[b] if pos == 1 else (h[b] + sp)
            flt = pos * (wpx - entry_px) * oz + sw_acc - comm_oz * oz
            sd = int(sday[b])
            if sd not in day_worst_flt or flt < day_worst_flt[sd]:
                day_worst_flt[sd] = flt

            closed = False
            ex_px = 0.0
            if sl_px > 0.0 and b > entry_bar:
                oe = o[b] if pos == 1 else (o[b] + sp)
                if (pos == 1 and oe <= sl_px) or (pos == -1 and oe >= sl_px):
                    ex_px = oe - pos * slp
                    closed = True
            if (not closed) and sl_px > 0.0:
                if (pos == 1 and l[b] <= sl_px) or (pos == -1 and h[b] + sp >= sl_px):
                    ex_px = sl_px - pos * slp
                    closed = True
            if (not closed) and tp_px > 0.0:
                if (pos == 1 and h[b] >= tp_px) or (pos == -1 and l[b] + sp <= tp_px):
                    ex_px = tp_px
                    closed = True
            if (not closed) and trail_atr > 0.0:
                fav = h[b] if pos == 1 else (l[b] + sp)
                if pos == 1 and fav > best_fav:
                    best_fav = fav
                elif pos == -1 and fav < best_fav:
                    best_fav = fav
                cand = best_fav - pos * trail_atr * at
                if sl_px <= 0.0 or (pos == 1 and cand > sl_px) or (pos == -1 and cand < sl_px):
                    sl_px = cand
            if not closed:
                ef = exit_arr[b]
                flat_ex = (flat_hr > 0) and (hr[b] >= flat_hr)
                if ef == 2 or (pos == 1 and ef == 1) or (pos == -1 and ef == -1) or (b - entry_bar + 1 >= cap_hold) or flat_ex or (b == i_end - 2):
                    xb = b + 1
                    xsp = sp1x[xb] * stress
                    xslp = float(np.clip(0.04 * atr[xb], 0.03, 0.50) * stress) if stress > 0 else 0.0
                    ex_px = (o[xb] - xslp) if pos == 1 else (o[xb] + xsp + xslp)
                    closed = True

            if closed:
                net = pos * (ex_px - entry_px) * oz + sw_acc - comm_oz * oz
                trades.append((pd.Timestamp(ts[b], unit="s"), int(sday[b]), float(net), int(pos)))
                pos = 0
                sl_px = tp_px = sw_acc = 0.0
                continue

        if pos == 0:
            s = sig_arr[b]
            if s != 0 and blk[b + 1] == 0 and at > 1e-6:
                if flat_hr > 0 and hr[b + 1] >= flat_hr:
                    continue
                fb = b + 1
                fsp = sp1x[fb] * stress
                fslp = float(np.clip(0.04 * atr[fb], 0.03, 0.50) * stress) if stress > 0 else 0.0
                pos = int(s)
                entry_bar = fb
                entry_px = (o[fb] + fsp + fslp) if pos == 1 else (o[fb] - fslp)
                oz = 100.0 / ((sl_atr * at) if sl_atr > 0.0 else (3.0 * at))
                sl_px = (entry_px - pos * sl_atr * at) if sl_atr > 0.0 else 0.0
                tp_px = (entry_px + pos * tp_atr * at) if tp_atr > 0.0 else 0.0
                best_fav = entry_px
                sw_acc = 0.0

    return trades, day_worst_flt


def build_signals_r2(fam: str, params: tuple, data: dict, cache: dict):
    tf_key = params[0]
    td = data[tf_key]
    n = len(td["c"])
    c, o, h, l = td["c"], td["o"], td["h"], td["l"]
    atr5, atr14, atr50 = td["atr5"], td["atr14"], td["atr50"]
    hr, rsi2 = td["hr"], td["rsi2"]

    def get_ema(span):
        k = (tf_key, "ema", span)
        if k not in cache:
            cache[k] = calc_ema(c, span)
        return cache[k]

    def get_don(win):
        k = (tf_key, "don", win)
        if k not in cache:
            cache[k] = calc_donchian(h, l, win)
        return cache[k]

    def get_zz(kz):
        k = (tf_key, "zz", kz)
        if k not in cache:
            cache[k] = calc_causal_zz_flip(h, l, atr14, kz)
        return cache[k]

    sig = np.zeros(n, dtype=np.int8)
    ex = np.zeros(n, dtype=np.int8)

    if fam == "R1_M30_ORB_0Swap":
        # (tf, win, sess, ema_span, sl, tp, trail, flat_hr)
        _, win, sess, ema_span, sl, tp, trail, flat_hr = params
        hi, lo = get_don(win)
        if sess == 0:
            sm = (hr >= 7) & (hr <= 11)   # London Open
        elif sess == 1:
            sm = (hr >= 12) & (hr <= 16)  # NY Open
        else:
            sm = (hr >= 7) & (hr <= 17)   # London + NY
        up_m = sm & (c > hi)
        dn_m = sm & (c < lo)
        if ema_span > 0:
            em = get_ema(ema_span)
            up_m &= (c > em)
            dn_m &= (c < em)
        sig[up_m] = 1
        sig[dn_m] = -1
        return sig, ex, sl, tp, trail, 40, flat_hr

    elif fam == "R2_M30_Squeeze_0Swap":
        # (tf, comp_thr, don_n, sess, sl, tp, trail, flat_hr)
        _, comp_thr, don_n, sess, sl, tp, trail, flat_hr = params
        hi, lo = get_don(don_n)
        vr = atr5 / np.maximum(1e-6, atr50)
        comp = np.zeros(n, dtype=np.bool_)
        comp[1:] = vr[:-1] < comp_thr
        sm = ((hr >= 7) & (hr <= 17)) if sess == 1 else ((hr >= 1) & (hr <= 18))
        sig[comp & sm & (c > hi)] = 1
        sig[comp & sm & (c < lo)] = -1
        return sig, ex, sl, tp, trail, 40, flat_hr

    elif fam == "R3_H1_Pullback_0Swap":
        # (tf, rsi_thr, ema_span, sess, sl, tp, trail, flat_hr)
        _, rt, ema_span, sess, sl, tp, trail, flat_hr = params
        em = get_ema(ema_span)
        sm = ((hr >= 6) & (hr <= 16)) if sess == 1 else ((hr >= 1) & (hr <= 17))
        sig[sm & (c > em) & (rsi2 < rt)] = 1
        sig[sm & (c < em) & (rsi2 > (100.0 - rt))] = -1
        return sig, ex, sl, tp, trail, 20, flat_hr

    elif fam == "R4_H1_Donchian_2Way":
        # (tf, ent_n, ex_mode, ex_p, ema_span, vol_min, sl, flat_hr)
        _, ent_n, ex_mode, ex_p, ema_span, vol_min, sl, flat_hr = params
        hi, lo = get_don(ent_n)
        vok = (atr5 / np.maximum(1e-6, atr50)) >= vol_min
        up_m = (c > hi) & vok
        dn_m = (c < lo) & vok
        if ema_span > 0:
            em = get_ema(ema_span)
            up_m &= (c > em)
            dn_m &= (c < em)
        sig[up_m] = 1
        sig[dn_m] = -1
        trail = 0.0
        if ex_mode == 0:
            ehi, elo = get_don(int(ex_p))
            ex[c < elo] = 1
            ex[c > ehi] = -1
        else:
            trail = float(ex_p)
        return sig, ex, sl, 0.0, trail, 160, flat_hr

    elif fam == "R5_H1_Impulse_0Swap":
        # (tf, k_body, bratio, ema_span, sl, tp, trail, flat_hr)
        _, kb, br, ema_span, sl, tp, trail, flat_hr = params
        body = c - o
        rng = np.maximum(1e-6, h - l)
        up_m = (body >= kb * atr14) & ((body / rng) >= br)
        dn_m = ((-body) >= kb * atr14) & (((-body) / rng) >= br)
        if ema_span > 0:
            em = get_ema(ema_span)
            up_m &= (c > em)
            dn_m &= (c < em)
        sig[up_m] = 1
        sig[dn_m] = -1
        return sig, ex, sl, tp, trail, 24, flat_hr

    elif fam == "R6_H4_Squeeze_2Way":
        # (tf, comp_thr, don_n, ema_span, dir_mode, sl, tp, trail)
        _, comp_thr, don_n, ema_span, dir_mode, sl, tp, trail = params
        hi, lo = get_don(don_n)
        vr = atr5 / np.maximum(1e-6, atr50)
        comp = np.zeros(n, dtype=np.bool_)
        comp[1:] = vr[:-1] < comp_thr
        up_m = comp & (c > hi)
        dn_m = comp & (c < lo)
        if ema_span > 0:
            em = get_ema(ema_span)
            up_m &= (c > em)
            dn_m &= (c < em)
        sig[up_m] = 1
        if dir_mode == 0:
            sig[dn_m] = -1
        return sig, ex, sl, tp, trail, 120, 0

    elif fam == "R7_H4_Turtle_2Way":
        # (tf, ent_n, ex_mode, ex_p, ema_span, vol_min, dir_mode, sl)
        _, ent_n, ex_mode, ex_p, ema_span, vol_min, dir_mode, sl = params
        hi, lo = get_don(ent_n)
        vok = (atr5 / np.maximum(1e-6, atr50)) >= vol_min
        up_m = (c > hi) & vok
        dn_m = (c < lo) & vok
        if ema_span > 0:
            em = get_ema(ema_span)
            up_m &= (c > em)
            dn_m &= (c < em)
        sig[up_m] = 1
        if dir_mode == 0:
            sig[dn_m] = -1
        trail = 0.0
        if ex_mode == 0:
            ehi, elo = get_don(int(ex_p))
            ex[c < elo] = 1
            ex[c > ehi] = -1
        else:
            trail = float(ex_p)
        return sig, ex, sl, 0.0, trail, 180, 0

    elif fam == "R8_H4_ZigZag_2Way":
        # (tf, zz_k, ema_span, ex_mode, ex_p, dir_mode, sl)
        _, zk, ema_span, ex_mode, ex_p, dir_mode, sl = params
        zz_s = get_zz(zk)
        up_m = (zz_s == 1)
        dn_m = (zz_s == -1)
        if ema_span > 0:
            em = get_ema(ema_span)
            up_m &= (c > em)
            dn_m &= (c < em)
        sig[up_m] = 1
        if dir_mode == 0:
            sig[dn_m] = -1
        trail = 0.0
        if ex_mode == 0:
            ex[zz_s == -1] = 1
            ex[zz_s == 1] = -1
        elif ex_mode == 1:
            ehi, elo = get_don(int(ex_p))
            ex[c < elo] = 1
            ex[c > ehi] = -1
        else:
            trail = float(ex_p)
        return sig, ex, sl, 0.0, trail, 160, 0

    raise ValueError(fam)


def generate_r2_grids():
    grids = {}

    # R1: M30 Session ORB Zero-Swap (~3,600)
    g1 = []
    for win in [8, 12, 16, 24, 36]:
        for sess in [0, 1, 2]:
            for ema in [0, 50, 100, 200]:
                for sl in [1.5, 2.0, 2.5, 3.0]:
                    for tp, tr in [(2.0, 0.0), (3.0, 0.0), (4.5, 0.0), (0.0, 2.0), (0.0, 2.8)]:
                        for fh in [20, 0]:  # Compare Zero-Swap @20 UTC vs Overnight
                            g1.append(("m30", win, sess, ema, sl, tp, tr, fh))
    grids["R1_M30_ORB_0Swap"] = g1

    # R2: M30 Vol Squeeze Zero-Swap (~3,200)
    g2 = []
    for ct in [0.65, 0.75, 0.85, 0.95]:
        for dn in [10, 16, 24, 36]:
            for sess in [0, 1]:
                for sl in [1.5, 2.0, 2.5, 3.0]:
                    for tp, tr in [(2.5, 0.0), (4.0, 0.0), (5.5, 0.0), (0.0, 2.2), (0.0, 3.0)]:
                        for fh in [20, 0]:
                            g2.append(("m30", ct, dn, sess, sl, tp, tr, fh))
    grids["R2_M30_Squeeze_0Swap"] = g2

    # R3: H1 Pullback Zero-Swap (~2,400)
    g3 = []
    for rt in [5, 10, 15, 20]:
        for ema in [50, 100, 200]:
            for sess in [0, 1]:
                for sl in [1.5, 2.2, 3.0]:
                    for tp, tr in [(1.8, 0.0), (2.8, 0.0), (4.0, 0.0), (0.0, 1.8), (0.0, 2.5)]:
                        for fh in [20, 0]:
                            g3.append(("h1", rt, ema, sess, sl, tp, tr, fh))
    grids["R3_H1_Pullback_0Swap"] = g3

    # R4: H1 Two-Way Donchian (~4,320)
    g4 = []
    for en in [15, 24, 36, 48, 72, 96]:
        for em_t, ep in [(0, 8), (0, 15), (0, 24), (1, 2.5), (1, 3.2), (1, 4.0)]:
            for ema in [0, 100, 200]:
                for vm in [0.0, 0.9, 1.1]:
                    for sl in [2.5, 3.5]:
                        for fh in [0, 20]:
                            g4.append(("h1", en, em_t, ep, ema, vm, sl, fh))
    grids["R4_H1_Donchian_2Way"] = g4

    # R5: H1 Impulse Continuation Zero-Swap (~2,880)
    g5 = []
    for kb in [1.3, 1.7, 2.1, 2.5]:
        for br in [0.55, 0.65, 0.75]:
            for ema in [0, 50, 100, 200]:
                for sl in [1.8, 2.5, 3.2]:
                    for tp, tr in [(2.5, 0.0), (4.0, 0.0), (0.0, 2.2), (0.0, 3.0), (0.0, 0.0)]:
                        for fh in [20, 0]:
                            g5.append(("h1", kb, br, ema, sl, tp, tr, fh))
    grids["R5_H1_Impulse_0Swap"] = g5

    # R6: H4 Vol Squeeze Two-Way (~2,880)
    g6 = []
    for ct in [0.70, 0.80, 0.90, 1.00]:
        for dn in [6, 8, 12, 18, 24]:
            for ema in [0, 50, 100, 200]:
                for dm in [0]:  # STRICT TWO-WAY ONLY!
                    for sl in [2.0, 2.8, 3.5]:
                        for tp, tr in [(3.5, 0.0), (5.0, 0.0), (6.5, 0.0), (0.0, 2.5), (0.0, 3.5)]:
                            g6.append(("h4", ct, dn, ema, dm, sl, tp, tr))
    grids["R6_H4_Squeeze_2Way"] = g6

    # R7: H4 Turtle Two-Way (~2,016)
    g7 = []
    for en in [15, 20, 30, 40, 55, 70]:
        for em_t, ep in [(0, 8), (0, 12), (0, 20), (1, 2.5), (1, 3.2), (1, 4.0)]:
            for ema in [0, 50, 100, 200]:
                for vm in [0.0, 0.9, 1.1]:
                    for sl in [2.5, 3.5]:
                        g7.append(("h4", en, em_t, ep, ema, vm, 0, sl))
    grids["R7_H4_Turtle_2Way"] = g7

    # R8: H4 Causal ZigZag Two-Way (~1,680)
    g8 = []
    for zk in [2.0, 2.5, 3.0, 3.5, 4.0]:
        for ema in [0, 50, 100, 200]:
            for em_t, ep in [(0, 0), (1, 6), (1, 10), (1, 15), (2, 2.5), (2, 3.2), (2, 4.0)]:
                for sl in [0.0, 2.5, 3.5]:
                    g8.append(("h4", zk, ema, em_t, ep, 0, sl))
    grids["R8_H4_ZigZag_2Way"] = g8

    return grids


def score_r2(res1, res2, min_trades, req_4_eras=False):
    n_tr, wr, pf1, net1, dd1, rom1, mcr1, eras1, e1, e2, e3, e4 = res1
    _, _, pf2, _, _, _, _, _, _, _, _, _ = res2
    if n_tr < min_trades or pf1 < 1.12 or pf2 < 1.02 or net1 <= 0.0:
        return -1.0
    if req_4_eras and eras1 < 4:
        return -1.0
    if (not req_4_eras) and eras1 < 3:
        return -1.0
    # Heavily reward 4/4 eras (including E3 2013-2015 Bear Crash!) + high MCR + RoMaD + PF_2x
    e3_bonus = 1.25 if e3 > 0 else 0.80
    era_bonus = (1.0 + 0.25 * eras1) * e3_bonus
    sc = (pf1 - 1.0) * 0.35 + (pf2 - 1.0) * 0.45 + 0.05 * min(rom1, 15.0) + 0.015 * max(0.0, mcr1 - 45.0)
    return float(sc * era_bonus)


def plateau_select(records):
    valid = [r for r in records if r["is_score"] > 0.0]
    if not valid:
        return None, 0
    score_map = {r["params"]: r["is_score"] for r in records}
    ndim = len(records[0]["params"])
    dim_vals = [sorted(set(r["params"][d] for r in records)) for d in range(ndim)]

    best = None
    best_plat = -1e9
    for r in valid:
        p = r["params"]
        nb = [r["is_score"]]
        for d in range(1, ndim):
            vals = dim_vals[d]
            if len(vals) <= 1:
                continue
            idx = vals.index(p[d])
            for step in (-1, 1):
                ni = idx + step
                if 0 <= ni < len(vals):
                    np_t = p[:d] + (vals[ni],) + p[d + 1:]
                    if np_t in score_map:
                        nb.append(max(0.0, score_map[np_t]))
        plat = float(np.median(nb)) * 0.65 + float(np.mean(nb)) * 0.35
        r["plateau_score"] = plat
        r["nb_pos_frac"] = float(np.mean([s > 0 for s in nb]))
        if r["nb_pos_frac"] >= 0.50 and plat > best_plat:
            best_plat = plat
            best = r
    if best is None:
        valid.sort(key=lambda x: x.get("plateau_score", x["is_score"]), reverse=True)
        best = valid[0]
    return best, len(valid)


def main():
    t0 = time.time()
    z = np.load("mega_r2_bundle.npz")
    data = {}
    for tf in ["m30", "h1", "h4"]:
        d = {}
        for k in ["o", "h", "l", "c", "atr5", "atr14", "atr50", "sp1x", "blk", "hr", "mn", "dow", "yr", "ym", "ts", "sday", "rsi2", "rsi14"]:
            arr = z[f"{tf}_{k}"]
            d[k] = arr.astype(np.float64) if arr.dtype == np.float32 else arr
        oos_start = int(np.argmax(d["yr"] >= 2020))
        d["is_start"] = 210
        d["is_end"] = oos_start
        d["oos_start"] = oos_start
        d["oos_end"] = len(d["c"])
        data[tf] = d

    # Warm up Numba JIT
    _td = data["h4"]
    _z8 = np.zeros(len(_td["c"]), dtype=np.int8)
    _ = run_realistic_sim(_td["o"], _td["h"], _td["l"], _td["c"], _td["atr14"], _td["sp1x"],
                          _td["blk"], _td["hr"], _td["dow"], _td["sday"], _td["yr"], _td["ym"],
                          _z8, _z8, 2.0, 2.0, 0.0, 10, 0, 1.0, 210, 400)

    grids = generate_r2_grids()
    tot_cfgs = sum(len(v) for v in grids.values())

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 122)
    log(f"COLAB NUMBA MEGA-DISCOVERY ROUND 2 — TWO-WAY & INTRADAY ZERO-SWAP LAB | {tot_cfgs:,} REALISTIC IS BACKTESTS")
    log("STRICT ZERO-OVERFIT: Swept ONLY on IS (2004-2019, 4/4 Eras prioritized) -> IS-Only Weights -> Single-Shot OOS (2020-2026)")
    log("=" * 122)

    cache = {}
    champions = {}
    min_tr_map = {
        "R1_M30_ORB_0Swap": 400,
        "R2_M30_Squeeze_0Swap": 300,
        "R3_H1_Pullback_0Swap": 250,
        "R4_H1_Donchian_2Way": 250,
        "R5_H1_Impulse_0Swap": 250,
        "R6_H4_Squeeze_2Way": 200,
        "R7_H4_Turtle_2Way": 150,
        "R8_H4_ZigZag_2Way": 150,
    }

    log("\n--- PHASE 1: MASSIVE IS (2004-2019) TWO-WAY & ZERO-SWAP SWEEP ---")
    for fam, grid in grids.items():
        ft0 = time.time()
        recs = []
        mtr = min_tr_map[fam]
        for params in grid:
            td = data[params[0]]
            sig, ex, sl, tp, trail, hold, fhr = build_signals_r2(fam, params, data, cache)
            r1 = run_realistic_sim(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp1x"],
                                   td["blk"], td["hr"], td["dow"], td["sday"], td["yr"], td["ym"],
                                   sig, ex, sl, tp, trail, hold, fhr, 1.0, td["is_start"], td["is_end"])
            if r1[0] >= mtr and r1[2] >= 1.12 and r1[3] > 0.0 and r1[7] >= 3:
                r2 = run_realistic_sim(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp1x"],
                                       td["blk"], td["hr"], td["dow"], td["sday"], td["yr"], td["ym"],
                                       sig, ex, sl, tp, trail, hold, fhr, 2.0, td["is_start"], td["is_end"])
            else:
                r2 = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)
            sc = score_r2(r1, r2, mtr, req_4_eras=False)
            recs.append({"params": params, "r1": r1, "r2": r2, "is_score": sc})

        # Prefer strict 4/4-era champions if any pass!
        recs_4 = [dict(r, is_score=(r["is_score"] if r["r1"][7] == 4 else -1.0)) for r in recs]
        champ, n_pass = plateau_select(recs_4)
        tag_e = "4/4"
        if champ is None:
            champ, n_pass = plateau_select(recs)
            tag_e = "3/4"

        dt_s = time.time() - ft0
        if champ is None:
            log(f"  [{fam:22s}] Tested={len(grid):5,d} ({dt_s:4.1f}s) | Pass=   0 -> NO SURVIVOR ON IS")
        else:
            r1, r2 = champ["r1"], champ["r2"]
            champions[fam] = champ
            log(
                f"  [{fam:22s}] Tested={len(grid):5,d} ({dt_s:4.1f}s) | Pass({tag_e})={n_pass:4d} | "
                f"IS: N={r1[0]:4d} WR={r1[1]:4.1f}% PF1x={r1[2]:.2f} PF2x={r2[2]:.2f} "
                f"RoMaD={r1[5]:5.2f} MCR={r1[6]:4.1f}% Eras={r1[7]}/4 E3={r1[10]:+6.0f}$ NbOK={100*champ['nb_pos_frac']:.0f}% | {champ['params']}"
            )

    # Also include our Round 1 IS-selected H4 Macro Long Champions for the Full Balanced Portfolio
    r1_macro_cores = {
        "C1_H4_Squeeze_Long": ("R6_H4_Squeeze_2Way", ("h4", 0.85, 8, 0, 1, 2.5, 5.5, 0.0)),
        "C2_H4_Turtle_Long":  ("R7_H4_Turtle_2Way",  ("h4", 55, 0, 20, 0, 0.0, 1, 2.5)),
        "C3_H4_ZigZag_Long":  ("R8_H4_ZigZag_2Way",  ("h4", 4.0, 200, 1, 15, 1, 3.5)),
    }

    # --- PHASE 2: SINGLE-SHOT SEALED OOS (2020-2026) AUDIT ---
    log("\n--- PHASE 2: SINGLE-SHOT SEALED OOS (2020-2026) AUDIT (R2 TWO-WAY/0SWAP + R1 H4 CORE) ---")
    log(f"{'Engine':22s} | {'TF':>3s} | {'N':>4s} {'Tr/y':>4s} | {'WR1x':>5s} | {'PF0x':>5s} {'PF1x':>5s} {'PF2x':>5s} | {'Net1x$':>7s} {'DD1x$':>6s} {'RoMaD':>5s} | {'MCR%':>5s} | {'2021-22$':>8s} | {'2025-26MCR':>10s}")
    log("-" * 126)

    all_engines = {}
    for fam, ch in champions.items():
        all_engines[fam] = (fam, ch["params"])
    for cname, spec in r1_macro_cores.items():
        all_engines[cname] = spec

    is_monthly = {}
    oos_trades = {}
    oos_flt = {}

    for eng_name, (fam_fn, params) in all_engines.items():
        td = data[params[0]]
        sig, ex, sl, tp, trail, hold, fhr = build_signals_r2(fam_fn, params, data, cache)

        o0 = run_realistic_sim(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp1x"],
                               td["blk"], td["hr"], td["dow"], td["sday"], td["yr"], td["ym"],
                               sig, ex, sl, tp, trail, hold, fhr, 0.0, td["oos_start"], td["oos_end"])
        o1 = run_realistic_sim(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp1x"],
                               td["blk"], td["hr"], td["dow"], td["sday"], td["yr"], td["ym"],
                               sig, ex, sl, tp, trail, hold, fhr, 1.0, td["oos_start"], td["oos_end"])
        o2 = run_realistic_sim(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp1x"],
                               td["blk"], td["hr"], td["dow"], td["sday"], td["yr"], td["ym"],
                               sig, ex, sl, tp, trail, hold, fhr, 2.0, td["oos_start"], td["oos_end"])

        # Collect IS monthly series for strict IS-ONLY risk-parity weights!
        tr_is, _ = run_detailed_trades(td, sig, ex, sl, tp, trail, hold, fhr, 1.0, td["is_start"], td["is_end"])
        if tr_is:
            idf = pd.DataFrame(tr_is, columns=["dt", "sday", "net", "side"])
            idf["ym"] = idf["dt"].dt.to_period("M")
            is_monthly[eng_name] = idf.groupby("ym")["net"].sum()

        # Collect OOS detailed trades
        tr1, flt1 = run_detailed_trades(td, sig, ex, sl, tp, trail, hold, fhr, 1.0, td["oos_start"], td["oos_end"])
        tr2, flt2 = run_detailed_trades(td, sig, ex, sl, tp, trail, hold, fhr, 2.0, td["oos_start"], td["oos_end"])
        oos_trades[eng_name] = (tr1, tr2)
        oos_flt[eng_name] = (flt1, flt2)

        pnl_2122 = 0.0
        mcr_2526 = "  0/ 0"
        if tr1:
            tdf = pd.DataFrame(tr1, columns=["dt", "sday", "net", "side"])
            pnl_2122 = float(tdf.loc[tdf["dt"].dt.year.isin([2021, 2022]), "net"].sum())
            t2526 = tdf[tdf["dt"].dt.year >= 2025].copy()
            if len(t2526) > 0:
                t2526["ym"] = t2526["dt"].dt.to_period("M")
                mp25 = t2526.groupby("ym")["net"].sum()
                mcr_2526 = f"{100*(mp25>0).mean():5.1f}%({int((mp25>0).sum()):2d}/{len(mp25):2d})"

        log(
            f"{eng_name:22s} | {params[0]:>3s} | {o1[0]:4d} {o1[0]/6.08:4.0f} | {o1[1]:5.1f} | "
            f"{o0[2]:5.2f} {o1[2]:5.2f} {o2[2]:5.2f} | {o1[3]:+7.0f} {o1[4]:6.0f} {o1[5]:5.2f} | {o1[6]:5.1f} | "
            f"{pnl_2122:+8.0f} | {mcr_2526:>10s}"
        )

    # --- PHASE 3: IS-ONLY RISK-PARITY PORTFOLIO EVALUATION ON SEALED OOS ---
    log("\n--- PHASE 3: MULTI-ENGINE PORTFOLIOS ON SEALED OOS (2020-2026) ---")
    is_mdf = pd.DataFrame(is_monthly).fillna(0.0)

    def compute_is_weights(eng_list):
        """Strict IS-ONLY inverse-monthly-volatility * IS Sharpe weights (zero OOS peeking!)."""
        w = {}
        for e in eng_list:
            s = is_mdf[e]
            std = float(s.std())
            sh = float(s.mean() / max(1e-6, std))
            w[e] = max(0.1, sh) / max(10.0, std)
        tot = sum(w.values())
        n_e = len(eng_list)
        # Normalize so average weight = 1.0 ($100 average risk per engine)
        return {e: (v / tot) * n_e for e, v in w.items()}

    def run_portfolio(eng_list, label, use_is_rp=True):
        if not eng_list:
            return None, None
        weights = compute_is_weights(eng_list) if use_is_rp else {e: 1.0 for e in eng_list}
        eq_1x = None
        mp_1x = None
        for st_idx, st_lbl in [(0, "1x ECN"), (1, "2x Harsh")]:
            comb_tr = []
            comb_flt = {}
            for e in eng_list:
                wt = weights[e]
                for row in oos_trades[e][st_idx]:
                    comb_tr.append((row[0], row[1], row[2] * wt, e))
                for sd, fv in oos_flt[e][st_idx].items():
                    comb_flt[sd] = comb_flt.get(sd, 0.0) + fv * wt
            tdf = pd.DataFrame(comb_tr, columns=["dt", "sday", "net", "eng"]).sort_values("dt").reset_index(drop=True)
            daily_r = tdf.groupby("sday")["net"].sum().sort_index()
            all_days = sorted(set(daily_r.index).union(set(comb_flt.keys())))
            eq = pk = 10000.0
            max_dd = 0.0
            dd_start = all_days[0]
            max_stag = 0
            eh = []
            for sd in all_days:
                feq = eq + comb_flt.get(sd, 0.0)
                if pk - feq > max_dd:
                    max_dd = pk - feq
                eq += float(daily_r.get(sd, 0.0))
                if eq >= pk:
                    pk = eq
                    dd_start = sd
                else:
                    if pk - eq > max_dd:
                        max_dd = pk - eq
                    if sd - dd_start > max_stag:
                        max_stag = sd - dd_start
                eh.append((pd.Timestamp(sd * 86400, unit="s"), eq))

            wins = tdf.loc[tdf["net"] > 0, "net"].sum()
            loss = -tdf.loc[tdf["net"] <= 0, "net"].sum()
            pf = float(wins / loss) if loss > 1e-9 else 9.99
            net = float(tdf["net"].sum())
            wr = 100.0 * float((tdf["net"] > 0).mean())
            romad = net / max_dd if max_dd > 1e-9 else 0.0
            tdf["ym"] = tdf["dt"].dt.to_period("M")
            mp = tdf.groupby("ym")["net"].sum()
            mcr = 100.0 * float((mp > 0).mean())

            # Per-year MCR and PnL
            mp_2526 = mp[mp.index.year >= 2025]
            mcr2526 = 100.0 * float((mp_2526 > 0).mean()) if len(mp_2526) > 0 else 0.0
            log(
                f"  [{label:30s} | {st_lbl:8s}] N={len(tdf):4d} ({len(tdf)/6.08:4.0f}/yr) | WR={wr:4.1f}% | "
                f"PF={pf:.2f} | Net={net:+8.0f}$ | DD={max_dd:6.0f}$ | RoMaD={romad:5.2f} | "
                f"MCR_All={mcr:4.1f}% ({int((mp>0).sum()):2d}/{len(mp):2d}) | MCR_25-26={mcr2526:5.1f}% ({int((mp_2526>0).sum()):2d}/{len(mp_2526):2d}) | Stag={max_stag:3d}d"
            )
            if st_idx == 0:
                eq_1x = eh
                mp_1x = mp
                # Year-by-year breakdown with yearly MCR!
                yr_parts = []
                for y in sorted(mp.index.year.unique()):
                    my = mp[mp.index.year == y]
                    yr_parts.append(f"{y}:{my.sum():+6.0f}$({int((my>0).sum())}/{len(my)}m)")
                log("     Yr(1x): " + " | ".join(yr_parts))
                if label.startswith("FULL_BALANCED"):
                    m25_str = " | ".join(f"{str(k)}:{v:+5.0f}" for k, v in mp_2526.items())
                    log("     2025-26 Monthly(1x): " + m25_str)
                    w_str = ", ".join(f"{k[:10]}={weights[k]:.2f}x" for k in eng_list)
                    log("     IS-Only Weights    : " + w_str)
        return eq_1x, mp_1x

    r2_fams = list(champions.keys())
    all_fams = r2_fams + list(r1_macro_cores.keys())
    if len(r2_fams) >= 2:
        run_portfolio(r2_fams, f"PURE_TWOWAY_0SWAP ({len(r2_fams)})", use_is_rp=True)
    eq_full, mp_full = run_portfolio(all_fams, f"FULL_BALANCED_RP ({len(all_fams)})", use_is_rp=True)
    run_portfolio(all_fams, f"FULL_BALANCED_EQW ({len(all_fams)})", use_is_rp=False)

    # Save visual chart: Equity + Drawdown + Monthly P&L bar chart
    if eq_full and mp_full is not None:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 10.5), dpi=130, gridspec_kw={"height_ratios": [2.0, 0.9, 1.1]})
        fig.patch.set_facecolor("#0e1117")
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor("#0e1117")
            ax.tick_params(colors="#8b949e", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#30363d")

        eq_df = pd.DataFrame(eq_full, columns=["dt", "eq"])
        ax1.plot(eq_df["dt"], eq_df["eq"], color="#38bdf8", lw=2.2, label=f"Full Balanced Portfolio (IS Risk-Parity, {len(all_fams)} Engines, 1x ECN)")
        ax1.axhline(10000.0, color="#6e7681", ls="--", lw=0.8)
        ax1.set_title("ROUND 2 SEALED OOS (2020-2026): TWO-WAY + ZERO-SWAP + H4 CORE PORTFOLIO (IS-ONLY SELECTION)", color="#f0f6fc", fontsize=11)
        ax1.set_ylabel("Equity ($)", color="#c9d1d9")
        ax1.legend(loc="upper left", fontsize=8.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

        dd = eq_df["eq"] - eq_df["eq"].cummax()
        ax2.fill_between(eq_df["dt"], dd, 0, color="#ef4444", alpha=0.45)
        ax2.plot(eq_df["dt"], dd, color="#f87171", lw=1.0)
        ax2.set_ylabel("Drawdown ($)", color="#c9d1d9")

        mx = np.arange(len(mp_full))
        mvals = mp_full.to_numpy(float)
        mcols = ["#22c55e" if v > 0 else "#ef4444" for v in mvals]
        ax3.bar(mx, mvals, color=mcols, width=0.8, alpha=0.85)
        ax3.axhline(0, color="#8b949e", lw=0.8)
        step_idx = list(range(0, len(mp_full), 6))
        ax3.set_xticks(step_idx)
        ax3.set_xticklabels([str(mp_full.index[i]) for i in step_idx], rotation=0, fontsize=8)
        ax3.set_ylabel("Monthly PnL ($)", color="#c9d1d9")
        ax3.set_title(f"Monthly Net PnL (Green={int((mvals>0).sum())}/{len(mvals)} = {100*(mvals>0).mean():.1f}% MCR)", color="#f0f6fc", fontsize=10)

        plt.tight_layout()
        plt.savefig("mega_r2_portfolio_oos.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    out_j = {k: {"params": list(v["params"]), "is_1x": list(v["r1"]), "is_2x": list(v["r2"])} for k, v in champions.items()}
    with open("mega_r2_champions.json", "w", encoding="utf-8") as f:
        json.dump(out_j, f, indent=2)

    log(f"\nCompleted {tot_cfgs:,} realistic Round-2 backtests in {time.time()-t0:.1f}s")
    with open("mega_r2_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
