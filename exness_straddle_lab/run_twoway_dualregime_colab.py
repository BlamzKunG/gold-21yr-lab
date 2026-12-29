#!/usr/bin/env python3
"""
Fast 30-second Symmetric Two-Way + Bear-Verified (IS 2021-2022 Positive!) Multi-Regime Portfolio Lab
Runs directly on cached /content/exness_bars_2020_2026.npz (Exact Exness Real Spreads 2020-2026).
Goal: Fix the 5/5 Long-Only bias so BOTH 2025 (bull) AND 2026 (post-peak correction/chop) achieve high MCR!
"""
import json
import time
import numpy as np
import pandas as pd
from numba import njit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE_BARS = "/content/exness_bars_2020_2026.npz"


@njit
def calc_ema(c, span):
    n = len(c)
    out = np.empty(n, dtype=np.float64)
    if span <= 1:
        for i in range(n): out[i] = c[i]
        return out
    a = 2.0 / (span + 1.0)
    out[0] = c[0]
    for i in range(1, n):
        out[i] = a * c[i] + (1.0 - a) * out[i - 1]
    return out


@njit
def calc_don(h, l, win):
    n = len(h)
    hi = np.empty(n, dtype=np.float64)
    lo = np.empty(n, dtype=np.float64)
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
    n = len(h)
    sig = np.zeros(n, dtype=np.int8)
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
def calc_bb_z(c, win):
    n = len(c)
    z = np.zeros(n, dtype=np.float64)
    for i in range(win, n):
        s = 0.0
        for j in range(i - win, i): s += c[j]
        mu = s / win
        v = 0.0
        for j in range(i - win, i):
            d = c[j] - mu
            v += d * d
        sd = np.sqrt(v / win)
        if sd > 1e-9:
            z[i] = (c[i] - mu) / sd
    return z


@njit
def sim_engine(
    o, h, l, c, atr, sp_real, blk, hr, dow, sday, yr, ym, ts_ms,
    sig_arr, exit_arr, sl_atr, tp_atr, trail_atr, max_hold, flat_hr,
    stress, i_start, i_end
):
    comm_oz = 0.07 * stress
    sw_l = -0.12 * stress
    sw_s = -0.02 * stress
    cap_hold = max_hold if max_hold > 0 else 240

    max_tr = (i_end - i_start) + 2
    tr_ts = np.empty(max_tr, dtype=np.int64)
    tr_net = np.empty(max_tr, dtype=np.float64)
    nt = 0
    eq = pk = 10000.0
    max_dd = 0.0
    g_w = g_l = 0.0
    n_w = 0
    pnl_2122 = 0.0
    pnl_2324 = 0.0

    pos = 0
    entry_px = oz = sl_px = tp_px = best_fav = sw_acc = 0.0
    eb_i = 0

    for b in range(i_start, i_end - 1):
        sp = sp_real[b] * stress
        at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0

        if pos != 0:
            if b > eb_i and sday[b] != sday[b - 1]:
                mult = 3.0 if dow[b - 1] == 2 else 1.0
                sw_acc += (sw_l if pos == 1 else sw_s) * oz * mult
            wpx = l[b] if pos == 1 else (h[b] + sp)
            feq = eq + pos * (wpx - entry_px) * oz + sw_acc - comm_oz * oz
            if pk - feq > max_dd: max_dd = pk - feq

            closed = False; ex_px = 0.0
            if sl_px > 0.0 and b > eb_i:
                oe = o[b] if pos == 1 else (o[b] + sp)
                if (pos == 1 and oe <= sl_px) or (pos == -1 and oe >= sl_px):
                    ex_px = oe - pos * slp; closed = True
            if (not closed) and sl_px > 0.0:
                if (pos == 1 and l[b] <= sl_px) or (pos == -1 and h[b] + sp >= sl_px):
                    ex_px = sl_px - pos * slp; closed = True
            if (not closed) and tp_px > 0.0:
                if (pos == 1 and h[b] >= tp_px) or (pos == -1 and l[b] + sp <= tp_px):
                    ex_px = tp_px; closed = True
            if (not closed) and trail_atr > 0.0:
                fav = h[b] if pos == 1 else (l[b] + sp)
                if pos == 1 and fav > best_fav: best_fav = fav
                elif pos == -1 and fav < best_fav: best_fav = fav
                cand = best_fav - pos * trail_atr * at
                if sl_px <= 0.0 or (pos == 1 and cand > sl_px) or (pos == -1 and cand < sl_px):
                    sl_px = cand
            if not closed:
                ef = exit_arr[b]
                flat_ex = (flat_hr > 0) and (hr[b] >= flat_hr)
                if ef == 2 or (pos == 1 and ef == 1) or (pos == -1 and ef == -1) or (b - eb_i + 1 >= cap_hold) or flat_ex or (b == i_end - 2):
                    xb = b + 1
                    xsp = sp_real[xb] * stress
                    xslp = min(0.50, max(0.03, 0.03 * atr[xb])) * stress if stress > 0 else 0.0
                    ex_px = (o[xb] - xslp) if pos == 1 else (o[xb] + xsp + xslp)
                    closed = True

            if closed:
                net = pos * (ex_px - entry_px) * oz + sw_acc - comm_oz * oz
                eq += net
                if eq > pk: pk = eq
                if pk - eq > max_dd: max_dd = pk - eq
                if net > 0: n_w += 1; g_w += net
                else: g_l -= net
                y = yr[b]
                if y == 2021 or y == 2022: pnl_2122 += net
                elif y == 2023 or y == 2024: pnl_2324 += net
                tr_ts[nt] = ts_ms[b]; tr_net[nt] = net; nt += 1
                pos = 0; sl_px = tp_px = sw_acc = 0.0
                continue

        if pos == 0:
            s = sig_arr[b]
            if s != 0 and blk[b + 1] == 0 and at > 1e-6:
                if flat_hr > 0 and hr[b + 1] >= flat_hr: continue
                fb = b + 1
                fsp = sp_real[fb] * stress
                fslp = min(0.50, max(0.03, 0.03 * atr[fb])) * stress if stress > 0 else 0.0
                pos = s; eb_i = fb
                entry_px = (o[fb] + fsp + fslp) if pos == 1 else (o[fb] - fslp)
                oz = 100.0 / (sl_atr * at if sl_atr > 0.0 else 3.0 * at)
                sl_px = (entry_px - pos * sl_atr * at) if sl_atr > 0.0 else 0.0
                tp_px = (entry_px + pos * tp_atr * at) if tp_atr > 0.0 else 0.0
                best_fav = entry_px; sw_acc = 0.0

    if nt == 0:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tr_ts[:0], tr_net[:0])
    wr = 100.0 * n_w / nt
    pf = g_w / g_l if g_l > 1e-9 else 9.99
    net_tot = eq - 10000.0
    rom = net_tot / max_dd if max_dd > 1e-9 else 0.0
    return (nt, wr, pf, net_tot, max_dd, rom, pnl_2122, pnl_2324, tr_ts[:nt], tr_net[:nt])


def stats(ts_a, net_a):
    if len(net_a) == 0:
        return (0, 0, 0, 0, 0, 0, 0, "0/0", "0/0", pd.Series(dtype=float))
    w = net_a[net_a > 0].sum(); ls = -net_a[net_a <= 0].sum()
    pf = float(w / ls) if ls > 1e-9 else 9.99
    wr = 100.0 * float((net_a > 0).mean())
    net = float(net_a.sum())
    eq = 10000.0 + np.cumsum(net_a)
    dd = float((np.maximum.accumulate(np.concatenate([[10000.0], eq]))[1:] - eq).max())
    rom = net / dd if dd > 1e-9 else 0.0
    dts = pd.to_datetime(ts_a, unit="ms", utc=True)
    mp = pd.Series(net_a, index=dts.to_period("M")).groupby(level=0).sum()
    mcr = 100.0 * float((mp > 0).mean())
    m25 = mp[mp.index.year == 2025]; m26 = mp[mp.index.year == 2026]
    return (len(net_a), wr, pf, net, dd, rom, mcr, f"{int((m25>0).sum())}/{len(m25)}", f"{int((m26>0).sum())}/{len(m26)}", mp)


def main():
    t0 = time.time()
    z = np.load(CACHE_BARS)
    bdata = {}
    for tf in ["m30", "h1", "h4"]:
        d = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","rsi2","hr","dow","yr","ym","ts_ms","sday","blk"]}
        oos_s = int(np.argmax(d["yr"] >= 2025))
        d["is_start"] = 210; d["is_end"] = oos_s; d["oos_start"] = oos_s; d["oos_end"] = len(d["c"])
        bdata[tf] = d

    # Quick glance at what gold actually did in 2025 vs 2026!
    h4 = bdata["h4"]
    dt_h4 = pd.to_datetime(h4["ts_ms"], unit="ms", utc=True)
    for y in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        m = h4["yr"] == y
        c_y = h4["c"][m]
        print(f"XAUUSD {y}: Open={c_y[0]:.1f} | High={c_y.max():.1f} | Low={c_y.min():.1f} | Close={c_y[-1]:.1f} | Ret={100*(c_y[-1]/c_y[0]-1):+.1f}%", flush=True)

    cache = {}
    def get_ema(tf, s):
        k = (tf, "e", s)
        if k not in cache: cache[k] = calc_ema(bdata[tf]["c"], s)
        return cache[k]
    def get_don(tf, w):
        k = (tf, "d", w)
        if k not in cache: cache[k] = calc_don(bdata[tf]["h"], bdata[tf]["l"], w)
        return cache[k]
    def get_zz(tf, kz):
        k = (tf, "z", kz)
        if k not in cache: cache[k] = calc_zz(bdata[tf]["h"], bdata[tf]["l"], bdata[tf]["atr14"], kz)
        return cache[k]
    def get_bbz(tf, w):
        k = (tf, "b", w)
        if k not in cache: cache[k] = calc_bb_z(bdata[tf]["c"], w)
        return cache[k]

    # Define 6 STRICT TWO-WAY (Long+Short) + Mean-Reversion Chop Families!
    # Every family MUST be PROFITABLE in BOTH IS Bear/Chop (2021-2022) AND IS Bull (2023-2024)!
    def build_sig(fam, p):
        tf = p[0]; td = bdata[tf]; n = len(td["c"])
        c, h, l, atr5, atr14, atr50, hr, rsi2 = td["c"], td["h"], td["l"], td["atr5"], td["atr14"], td["atr50"], td["hr"], td["rsi2"]
        sig = np.zeros(n, np.int8); ex = np.zeros(n, np.int8)

        if fam == "TW1_H4_Squeeze_2Way":
            _, ct, dn, ema, sl, tp, tr = p
            hi, lo = get_don(tf, dn)
            vr = atr5 / np.maximum(1e-6, atr50)
            comp = np.zeros(n, bool); comp[1:] = vr[:-1] < ct
            up = comp & (c > hi); dn_m = comp & (c < lo)
            if ema > 0:
                em = get_ema(tf, ema); up &= (c > em); dn_m &= (c < em)
            sig[up] = 1; sig[dn_m] = -1
            return sig, ex, sl, tp, tr, 120, 0

        elif fam == "TW2_H4_Turtle_2Way":
            _, en, ext, ep, ema, sl = p
            hi, lo = get_don(tf, en)
            up = c > hi; dn_m = c < lo
            if ema > 0:
                em = get_ema(tf, ema); up &= (c > em); dn_m &= (c < em)
            sig[up] = 1; sig[dn_m] = -1
            tr = 0.0
            if ext == 0: ehi, elo = get_don(tf, int(ep)); ex[c < elo] = 1; ex[c > ehi] = -1
            else: tr = float(ep)
            return sig, ex, sl, 0.0, tr, 180, 0

        elif fam == "TW3_H4_ZigZag_2Way":
            _, zk, ema, ext, ep, sl = p
            zz = get_zz(tf, zk)
            up = zz == 1; dn_m = zz == -1
            if ema > 0:
                em = get_ema(tf, ema); up &= (c > em); dn_m &= (c < em)
            sig[up] = 1; sig[dn_m] = -1
            tr = 0.0
            if ext == 0: ex[zz == -1] = 1; ex[zz == 1] = -1
            elif ext == 1: ehi, elo = get_don(tf, int(ep)); ex[c < elo] = 1; ex[c > ehi] = -1
            else: tr = float(ep)
            return sig, ex, sl, 0.0, tr, 160, 0

        elif fam == "TW4_H1_BB_MeanRev":
            # Counter-trend Mean-Reversion strictly in LOW-TREND / CHOP regime (|c-ema200| < cap) -> thrives in 2021-22 & 2026 chop!
            _, bb_w, z_thr, ema_cap, sl, tp, fh = p
            bz = get_bbz(tf, bb_w)
            em = get_ema(tf, 200)
            chop_ok = np.abs(c - em) / np.maximum(1e-6, atr14) <= ema_cap
            sig[chop_ok & (bz <= -z_thr)] = 1
            sig[chop_ok & (bz >= z_thr)] = -1
            ex[bz >= 0.0] = 1
            ex[bz <= 0.0] = -1
            return sig, ex, sl, tp, 0.0, 36, fh

        elif fam == "TW5_H4_RSI2_Pullback_2Way":
            _, rt, ema, exr, sl, tp = p
            em = get_ema(tf, ema)
            sig[(c > em) & (rsi2 < rt)] = 1
            sig[(c < em) & (rsi2 > 100.0 - rt)] = -1
            if exr > 0: ex[rsi2 > exr] = 1; ex[rsi2 < 100.0 - exr] = -1
            return sig, ex, sl, tp, 0.0, 60, 0

        elif fam == "TW6_H1_Trend_Pullback_0Swap":
            _, rt, ema, sl, tp, tr = p
            em = get_ema(tf, ema)
            sm = (hr >= 6) & (hr <= 17)
            sig[sm & (c > em) & (rsi2 < rt)] = 1
            sig[sm & (c < em) & (rsi2 > 100.0 - rt)] = -1
            return sig, ex, sl, tp, tr, 20, 20

        raise ValueError(fam)

    grids = {
        "TW1_H4_Squeeze_2Way": [("h4", ct, dn, ema, sl, tp, tr)
                                for ct in [0.75, 0.85, 0.95, 1.05] for dn in [6, 8, 12, 18]
                                for ema in [0, 50, 100, 200] for sl in [2.0, 2.8, 3.5]
                                for tp, tr in [(3.5, 0.0), (5.0, 0.0), (0.0, 2.5), (0.0, 3.5)]],
        "TW2_H4_Turtle_2Way":  [("h4", en, ext, ep, ema, sl)
                                for en in [15, 20, 30, 40, 55] for ext, ep in [(0, 8), (0, 12), (0, 20), (1, 2.5), (1, 3.5)]
                                for ema in [0, 50, 100, 200] for sl in [2.5, 3.5]],
        "TW3_H4_ZigZag_2Way":  [("h4", zk, ema, ext, ep, sl)
                                for zk in [2.0, 2.5, 3.0, 3.5, 4.0] for ema in [0, 50, 100, 200]
                                for ext, ep in [(0, 0), (1, 8), (1, 12), (1, 15), (2, 2.5), (2, 3.5)] for sl in [2.5, 3.5]],
        "TW4_H1_BB_MeanRev":   [("h1", bw, zt, ec, sl, tp, fh)
                                for bw in [20, 40, 60] for zt in [1.8, 2.2, 2.6]
                                for ec in [4.0, 8.0, 15.0, 99.0] for sl in [2.0, 3.0, 4.0]
                                for tp in [0.0, 2.0, 3.0] for fh in [0, 20]],
        "TW5_H4_RSI2_Pullback_2Way":[("h4", rt, ema, exr, sl, tp)
                                     for rt in [5, 10, 15, 20] for ema in [50, 100, 200]
                                     for exr in [65, 75, 85, 0] for sl in [2.0, 3.0, 4.0]
                                     for tp in ([2.5, 4.0] if exr == 0 else [0.0, 3.5])],
        "TW6_H1_Trend_Pullback_0Swap":[("h1", rt, ema, sl, tp, tr)
                                       for rt in [5, 10, 15, 20] for ema in [50, 100, 200]
                                       for sl in [1.8, 2.5, 3.5] for tp, tr in [(2.5, 0.0), (4.0, 0.0), (0.0, 2.0), (0.0, 2.8)]],
    }

    print(f"\n=== STRICT TWO-WAY (MUST PROFIT IN BOTH IS 2021-22 BEAR/CHOP AND IS 2023-24 BULL!) -> SEALED OOS 2025-2026 ===", flush=True)
    print(f"{'Family':28s} | {'IS_N':>4s} {'IS_PF1':>6s} {'21-22$':>7s} {'23-24$':>7s} | {'OOS_N':>5s} {'WR%':>5s} {'PF1x':>5s} {'PF2x':>5s} {'Net1x$':>7s} {'DD$':>6s} | {'MCR25':>5s} {'MCR26':>5s}", flush=True)
    print("-" * 124, flush=True)

    oos_tr = {}
    is_m = {}
    tw_champs = {}

    for fam, grid in grids.items():
        best_c = None; best_sc = -1e9
        for p in grid:
            td = bdata[p[0]]
            sig, ex, sl, tp, tr, hd, fh = build_sig(fam, p)
            r1 = sim_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                            td["hr"], td["dow"], td["sday"], td["yr"], td["ym"], td["ts_ms"],
                            sig, ex, sl, tp, tr, hd, fh, 1.0, td["is_start"], td["is_end"])
            # STRICT DUAL-REGIME REQUIREMENT: profitable in BOTH 2021-22 bear/chop AND 2023-24 bull!
            if r1[0] >= 80 and r1[2] >= 1.15 and r1[6] > 200.0 and r1[7] > 200.0:
                r2 = sim_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                td["hr"], td["dow"], td["sday"], td["yr"], td["ym"], td["ts_ms"],
                                sig, ex, sl, tp, tr, hd, fh, 2.0, td["is_start"], td["is_end"])
                if r2[2] >= 1.05:
                    # Balance 2021-22 and 2023-24 profits equally!
                    bal_bonus = min(r1[6], r1[7]) / max(1.0, max(r1[6], r1[7]))
                    sc = ((r1[2] - 1.0) * 0.4 + (r2[2] - 1.0) * 0.6 + 0.08 * min(r1[5], 12.0)) * (0.7 + 0.6 * bal_bonus)
                    if sc > best_sc:
                        best_sc = sc; best_c = (p, r1, r2)
        if best_c is None:
            print(f"{fam:28s} | NO DUAL-REGIME IS SURVIVOR", flush=True)
            continue
        p, r1, r2 = best_c
        tw_champs[fam] = list(p)
        td = bdata[p[0]]
        sig, ex, sl, tp, tr, hd, fh = build_sig(fam, p)
        o1 = sim_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                        td["hr"], td["dow"], td["sday"], td["yr"], td["ym"], td["ts_ms"],
                        sig, ex, sl, tp, tr, hd, fh, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                        td["hr"], td["dow"], td["sday"], td["yr"], td["ym"], td["ts_ms"],
                        sig, ex, sl, tp, tr, hd, fh, 2.0, td["oos_start"], td["oos_end"])
        st1 = stats(o1[8], o1[9]); st2 = stats(o2[8], o2[9])
        oos_tr[fam] = (o1[8], o1[9], o2[8], o2[9])
        is_m[fam] = stats(r1[8], r1[9])[9]
        print(
            f"{fam:28s} | {r1[0]:4d} {r1[2]:6.2f} {r1[6]:+7.0f} {r1[7]:+7.0f} | "
            f"{st1[0]:5d} {st1[1]:5.1f} {st1[2]:5.2f} {st2[2]:5.2f} {st1[3]:+7.0f} {st1[4]:6.0f} | {st1[7]:>5s} {st1[8]:>5s}",
            flush=True,
        )

    if len(oos_tr) >= 2:
        print("\n=== COMBINED STRICT TWO-WAY DUAL-REGIME PORTFOLIO ON SEALED OOS (2025-2026) ===", flush=True)
        for ci, cl in [(0, "1x Real"), (1, "2x Harsh")]:
            ts_l = [oos_tr[k][0 if ci == 0 else 2] for k in oos_tr]
            nt_l = [oos_tr[k][1 if ci == 0 else 3] for k in oos_tr]
            ats = np.concatenate(ts_l); ant = np.concatenate(nt_l)
            ord_i = np.argsort(ats)
            st = stats(ats[ord_i], ant[ord_i])
            print(f"  [TW_PORTFOLIO ({len(oos_tr)}) | {cl:8s}] N={st[0]:4d} | WR={st[1]:4.1f}% | PF={st[2]:.2f} | Net={st[3]:+7.0f}$ | DD={st[4]:5.0f}$ | RoMaD={st[5]:5.2f} | MCR24m={st[6]:4.1f}% | 2025={st[7]} | 2026={st[8]}", flush=True)
            if ci == 0:
                mp = st[9]
                for y in [2025, 2026]:
                    my = mp[mp.index.year == y]
                    print(f"    {y} ({int((my>0).sum()):2d}/{len(my):2d}m, ${my.sum():+7.0f}): " + " | ".join(f"{str(k)[5:]}:{v:+5.0f}" for k, v in my.items()), flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s | Champions: {json.dumps(tw_champs)}", flush=True)


if __name__ == "__main__":
    main()
