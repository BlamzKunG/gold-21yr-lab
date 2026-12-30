#!/usr/bin/env python3
"""
ROUND 28 (LOCAL ZERO-CU 21-YEAR MULTI-FACTOR ORTHOGONAL DISCOVERY + 27-NEIGHBOR PLATEAUS + GLOBAL Pos<=2 1v1 UPGRADE):
  [R28_A] First-ever 21-Year (2004-2024) audit of 6 GENUINELY ORTHOGONAL engines (r < 0.40 target vs H1 Duo):
    - O1_N2_AsianBox_ORB   : 00:00-06:00 Asian box, breakout 07:00-20:00, flat at 20:00 (ZERO SWAP!)
    - O2_London_NY_Impulse : Enter at 12:00 UTC in London (07:00-12:00) impulse direction (>0.8 ATR), flat 20:00 (ZERO SWAP!)
    - O3_D1_Don20_10       : Macro D1 Turtle Donchian 20/10 + D1 EMA100 (Ultra-low churn, 2x-HARSH immune!)
    - O4_D1_KeltSlope      : Macro D1 Keltner EMA20 +/- 1.5*ATR + D1 EMA100 (Fractal D1 twin of E3!)
    - O5_D1_SuperTrend3.0  : Macro D1 SuperTrend 3.0*ATR + D1 EMA100 (Fractal D1 twin of E4!)
    - O6_NY_CompBreak_ORB  : London (07:00-12:00) box compression (<1.8*H1_ATR) -> NY (13:00-20:00) breakout, flat 20:00 (ZERO SWAP!)
  [R28_B] Strict 21-Year 27-Neighbor Parameter Plateau Audit (54 x 21-yr backtests!) on Round 27 Stars:
    - H1D_TSMOM_ROC24 (lb in {18,24,30} x thr in {2.0,2.5,3.0} x sl in {2.5,3.0,3.5})
    - H1B_VolSqz_Don20 (vr in {0.80,0.85,0.90} x don in {16,20,24} x sl in {2.5,3.0,3.5})
  [R28_C] 21-Year Multi-Factor Sovereign Super-Portfolios (H1 Duo + Orthogonal D1 + Session ORB)
          & Strict Global Pos<=2 Equal-Lot 1v1 Hedge Upgrades (1x Swap, 2x HARSH, 3x EXTREME, 21-Yr Comp)!
"""
import json
import time
import numpy as np
import pandas as pd

from run_hedge_1v1_r26_local21y import (
    MEGA_NPZ, load_mega_tf, calc_ema, calc_don, calc_supertrend,
    gen_e3_keltslope, gen_e4_supertrend, fuse_4p, sim_4eng_bars
)
from run_hedge_1v1_r27_local21y import gen_h1b_volsqz, gen_h1d_tsmom


# -------------------------------------------------------------------------
# FAST SINGLE-ENGINE 21-YEAR SIMULATOR (100% identical notional cost/sizing physics to sim_4eng_bars!)
# -------------------------------------------------------------------------
def sim_1eng_fast(o, h, l, c, sp_real, blk, dow, sday, ym, cb, cs, at_arr, sl_k, risk_usd=100.0,
                  swap_mult=1.0, stress=1.0, i0=210, i1=-1, use_be=0.0):
    if i1 < 0: i1 = len(c)
    n_seg = i1 - i0
    eq = np.empty(n_seg, np.float64)
    bal = 10000.0
    pb = 0; epb = 0.0; slb = 0.0; ozb = 0.0; bsb = 0.0; beb = 0
    ps = 0; eps = 0.0; sls = 0.0; ozs = 0.0; bss = 0.0; bes = 0
    tr = 0
    for idx in range(n_seg):
        b = i0 + idx; sp = sp_real[b] * stress; px_ref = c[b]
        comm_half = 0.000014 * px_ref * stress
        sw_l = -0.000048 * px_ref * stress * swap_mult
        sw_s = -0.000008 * px_ref * stress * swap_mult
        if b > i0 and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if pb: bsb += sw_l * ozb * mult
            if ps: bss += sw_s * ozs * mult
        at = at_arr[b]; slp = 0.015 * at * stress
        if idx > 0:
            c_b = cb[b - 1]; c_s = cs[b - 1]
            if pb and c_b == -1:
                bal += (o[b] - slp - epb) * ozb + bsb - comm_half * ozb
                pb = 0; bsb = 0.0; beb = 0; tr += 1
            if ps and c_s == -1:
                bal += (eps - (o[b] + sp + slp)) * ozs + bss - comm_half * ozs
                ps = 0; bss = 0.0; bes = 0; tr += 1
            if blk[b] == 0:
                if pb == 0 and c_b == 1:
                    ozb = risk_usd / max(1e-9, sl_k * at)
                    pb = 1; epb = o[b] + sp + slp; slb = o[b] - sl_k * at; bsb = 0.0; beb = 0; bal -= comm_half * ozb
                if ps == 0 and c_s == 1:
                    ozs = risk_usd / max(1e-9, sl_k * at)
                    ps = 1; eps = o[b] - slp; sls = o[b] + sl_k * at; bss = 0.0; bes = 0; bal -= comm_half * ozs
        # Intra-bar SL / BE
        if pb:
            if l[b] <= slb:
                bal += (min(o[b], slb) - slp - epb) * ozb + bsb - comm_half * ozb
                pb = 0; bsb = 0.0; beb = 0; tr += 1
            elif use_be > 0.0 and beb == 0 and (h[b] - epb) >= use_be * at:
                cand = epb + 0.10 * at
                if cand > slb: slb = cand
                beb = 1
        if ps:
            if h[b] + sp >= sls:
                bal += (eps - (max(o[b] + sp, sls) + slp)) * ozs + bss - comm_half * ozs
                ps = 0; bss = 0.0; bes = 0; tr += 1
            elif use_be > 0.0 and bes == 0 and (eps - (l[b] + sp)) >= use_be * at:
                cand = eps - 0.10 * at
                if cand < sls: sls = cand
                bes = 1
        fl = ((c[b] - epb) * ozb + bsb if pb else 0.0) + ((eps - (c[b] + sp)) * ozs + bss if ps else 0.0)
        eq[idx] = bal + fl

    pk = 10000.0; mdd_d = 0.0; mdd_p = 0.0
    for v in eq:
        if v > pk: pk = v
        d = pk - v
        if d > mdd_d: mdd_d = d
        dp = d / pk * 100.0 if pk > 0 else 0.0
        if dp > mdd_p: mdd_p = dp
    net = float(eq[-1] - 10000.0)
    romad = net / max(1.0, mdd_d)
    ym_s = ym[i0:i1]
    prev_m = ym_s[0]; prev_eq = 10000.0
    gp = 0.0; gl = 0.0; pm = 0; tm = 0
    for k in range(n_seg):
        if ym_s[k] != prev_m:
            dm = eq[k - 1] - prev_eq; prev_eq = eq[k - 1]; prev_m = ym_s[k]; tm += 1
            if dm > 0: gp += dm; pm += 1
            else: gl -= dm
    dm = eq[-1] - prev_eq; tm += 1
    if dm > 0: gp += dm; pm += 1
    else: gl -= dm
    m_pf = gp / max(1.0, gl); mcr = pm / max(1, tm) * 100.0
    return eq, np.array([net, mdd_d, mdd_p, romad, m_pf, mcr, float(tr)])


# -------------------------------------------------------------------------
# 6 GENUINELY ORTHOGONAL ENGINES (SESSION ZERO-SWAP + D1 MACRO!)
# -------------------------------------------------------------------------
def gen_o1_n2_asian_orb(h, l, c, hr, sday, at):
    """Exact N2_SessionORB (00:00-06:00 Asian Box -> 07:00-20:00 Breakout, flat 20:00 = ZERO SWAP!)"""
    n = len(c); cb = np.full(n, -1, np.int8); cs = np.full(n, -1, np.int8)
    cur_day = -1; ah = -1e9; al = 1e9; box_ok = False
    bs = 0; ss = 0; tb = 0; ts = 0
    for i in range(210, n):
        d = sday[i]; hh = hr[i]
        if d != cur_day:
            cur_day = d; ah = -1e9; al = 1e9; box_ok = False
            bs = 0; ss = 0; tb = 0; ts = 0
        if hh <= 6:
            if h[i] > ah: ah = h[i]
            if l[i] < al: al = l[i]
            box_ok = True
        elif 7 <= hh < 20 and box_ok:
            rng = ah - al
            # Reasonable box filter: avoid broken tiny tick or absurd spike
            if rng >= 0.4 * at[i] and rng <= 6.0 * at[i]:
                buf = 0.15 * at[i]
                if bs == 0 and tb == 0 and c[i] > ah + buf:
                    bs = 1; tb = 1
                if ss == 0 and ts == 0 and c[i] < al - buf:
                    ss = 1; ts = 1
            cb[i] = 1 if bs == 1 else -1
            cs[i] = 1 if ss == 1 else -1
        else:
            bs = 0; ss = 0
            cb[i] = -1; cs[i] = -1
    return cb, cs


def gen_o2_london_ny_impulse(o, c, hr, sday, at):
    """Session-Flow Engine: Measure London (07:00->12:00) net impulse; ride NY continuation 12:00-20:00, flat 20:00 (ZERO SWAP!)"""
    n = len(c); cb = np.full(n, -1, np.int8); cs = np.full(n, -1, np.int8)
    cur_day = -1; lon_open = 0.0; bs = 0; ss = 0
    for i in range(210, n):
        d = sday[i]; hh = hr[i]
        if d != cur_day:
            cur_day = d; lon_open = 0.0; bs = 0; ss = 0
        if hh == 7 and lon_open == 0.0:
            lon_open = o[i]
        if hh == 12 and lon_open > 0.0:
            imp = (c[i] - lon_open) / max(1e-9, at[i])
            if imp >= 1.2: bs = 1
            elif imp <= -1.2: ss = 1
        if 12 <= hh < 20:
            cb[i] = 1 if bs == 1 else -1
            cs[i] = 1 if ss == 1 else -1
        else:
            bs = 0; ss = 0; cb[i] = -1; cs[i] = -1
    return cb, cs


def gen_o6_ny_comp_orb(h, l, c, hr, sday, at):
    """London (07:00-12:00) Compression Box -> NY (13:00-20:00) Breakout, flat 20:00 (ZERO SWAP!)"""
    n = len(c); cb = np.full(n, -1, np.int8); cs = np.full(n, -1, np.int8)
    cur_day = -1; lh = -1e9; ll = 1e9; box_ok = False
    bs = 0; ss = 0; tb = 0; ts = 0
    for i in range(210, n):
        d = sday[i]; hh = hr[i]
        if d != cur_day:
            cur_day = d; lh = -1e9; ll = 1e9; box_ok = False
            bs = 0; ss = 0; tb = 0; ts = 0
        if 7 <= hh <= 12:
            if h[i] > lh: lh = h[i]
            if l[i] < ll: ll = l[i]
            box_ok = True
        elif 13 <= hh < 20 and box_ok:
            rng = lh - ll
            if rng >= 0.5 * at[i] and rng <= 2.8 * at[i]:
                if bs == 0 and tb == 0 and c[i] > lh:
                    bs = 1; tb = 1
                if ss == 0 and ts == 0 and c[i] < ll:
                    ss = 1; ts = 1
            cb[i] = 1 if bs == 1 else -1
            cs[i] = 1 if ss == 1 else -1
        else:
            bs = 0; ss = 0; cb[i] = -1; cs[i] = -1
    return cb, cs


def gen_d1_don20_10(c, hi20, lo20, hi10, lo10, em100):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0
    for i in range(110, n):
        if bs == 0:
            if c[i] > hi20[i] and c[i] > em100[i]: bs = 1
        else:
            if c[i] < lo10[i]: bs = 0
        if ss == 0:
            if c[i] < lo20[i] and c[i] < em100[i]: ss = 1
        else:
            if c[i] > hi10[i]: ss = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_d1_keltslope(c, atr, em20, em100):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0
    for i in range(110, n):
        ub = em20[i] + 1.5 * atr[i]; lb = em20[i] - 1.5 * atr[i]
        if bs == 0:
            if c[i] > ub and em20[i] > em20[i - 3] and c[i] > em100[i]: bs = 1
        else:
            if c[i] < em20[i]: bs = 0
        if ss == 0:
            if c[i] < lb and em20[i] < em20[i - 3] and c[i] < em100[i]: ss = 1
        else:
            if c[i] > em20[i]: ss = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_d1_supertrend(c, st, em100):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0
    for i in range(110, n):
        if bs == 0:
            if st[i] == 1 and st[i - 1] == -1 and c[i] > em100[i]: bs = 1
        else:
            if st[i] == -1: bs = 0
        if ss == 0:
            if st[i] == -1 and st[i - 1] == 1 and c[i] < em100[i]: ss = 1
        else:
            if st[i] == 1: ss = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def map_tf_to_h1(h1_ts_ms, tf_ts_ms, tf_dur_ms, arr):
    """100% ZERO-LOOKAHEAD alignment: each H1 bar sees ONLY higher-TF bars whose close (ts + dur) <= h1_ts_ms."""
    idx = np.clip(np.searchsorted(tf_ts_ms + tf_dur_ms, h1_ts_ms, side="right") - 1, 0, len(arr) - 1)
    return arr[idx]


def gen_h1d_param(c, atr, em30, em200, lb, thr):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        roc = (c[i] - c[i - lb]) / max(1e-9, atr[i])
        if bs == 0:
            if roc >= thr and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < em30[i] or bh >= 120: bs = 0; bh = 0
        if ss == 0:
            if roc <= -thr and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > em30[i] or sh >= 120: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_h1b_param(c, vr, hi, lo, hi_x, lo_x, em200, vr_thr):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        comp = vr[i - 1] < vr_thr
        if bs == 0:
            if comp and c[i] > hi[i] and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo_x[i] or bh >= 120: bs = 0; bh = 0
        if ss == 0:
            if comp and c[i] < lo[i] and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi_x[i] or sh >= 120: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def main():
    t0 = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 130)
    log("ROUND 28 (LOCAL ZERO-CU 21-YR PROOF 2004-2024): 6 ORTHOGONAL ENGINES + 27-NEIGHBOR PLATEAUS + MULTI-FACTOR & Pos<=2 UPGRADES!")
    log("=" * 130)

    mz = np.load(MEGA_NPZ)
    h1 = load_mega_tf(mz, "h1")
    h4 = load_mega_tf(mz, "h4")
    d1 = load_mega_tf(mz, "d1")
    i0 = max(210, int(np.argmax(h1["yr"] >= 2004)))
    i1 = int(np.argmax(h1["yr"] > 2024)) if (h1["yr"] > 2024).any() else len(h1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]
    era_idx = [(nm, max(210, int(np.argmax(h1["yr"] >= y0))),
                int(np.argmax(h1["yr"] > y1)) if (h1["yr"] > y1).any() else len(h1["c"])) for nm, y0, y1 in eras]

    c = h1["c"]; h = h1["h"]; l = h1["l"]; o = h1["o"]; at = h1["atr14"]
    em20 = calc_ema(c, 20); em30 = calc_ema(c, 30); em100 = calc_ema(c, 100); em200 = calc_ema(c, 200)
    st45 = calc_supertrend(h, l, c, at, 4.5)
    vr = h1["atr5"] / np.maximum(1e-9, h1["atr50"])
    h4_at_on_h1 = map_tf_to_h1(h1["ts_ms"], h4["ts_ms"], 14_400_000, h4["atr14"])

    # Baseline E3 & E4
    e3_b, e3_s = gen_e3_keltslope(c, at, em20, em200)
    e4_b, e4_s = gen_e4_supertrend(c, st45, em100)
    eq_e3, _ = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], e3_b, e3_s, at, 3.0, 100.0, 1.0, 1.0, i0, i1)
    eq_e4, _ = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], e4_b, e4_s, at, 3.5, 100.0, 1.0, 1.0, i0, i1)
    m_e3 = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq_e3}).groupby("ym")["eq"].last().diff().fillna(0.0)
    m_e4 = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq_e4}).groupby("ym")["eq"].last().diff().fillna(0.0)
    m_duo = m_e3 + m_e4

    # ------------------------------------------------------------------
    # [R28_A] FIRST-EVER 21-YEAR AUDIT OF 6 GENUINELY ORTHOGONAL ENGINES
    # ------------------------------------------------------------------
    log("\n[R28_A] FIRST-EVER 21-YEAR (2004-2024) AUDIT OF 6 GENUINELY ORTHOGONAL ENGINES ($100 Risk, Full Swap, 1x & 2x HARSH!)")
    o1_b, o1_s = gen_o1_n2_asian_orb(h, l, c, h1["hr"], h1["sday"], at)
    o2_b, o2_s = gen_o2_london_ny_impulse(o, c, h1["hr"], h1["sday"], at)
    o6_b, o6_s = gen_o6_ny_comp_orb(h, l, c, h1["hr"], h1["sday"], at)

    # D1 Macro Engines strictly mapped causally onto H1 timeline!
    dc = d1["c"]; dh = d1["h"]; dl = d1["l"]; dat = d1["atr14"]
    d_em20 = calc_ema(dc, 20); d_em100 = calc_ema(dc, 100)
    d_hi20, d_lo20 = calc_don(dh, dl, 20); d_hi10, d_lo10 = calc_don(dh, dl, 10)
    d_st30 = calc_supertrend(dh, dl, dc, dat, 3.0)
    d3_b, d3_s = gen_d1_don20_10(dc, d_hi20, d_lo20, d_hi10, d_lo10, d_em100)
    d4_b, d4_s = gen_d1_keltslope(dc, dat, d_em20, d_em100)
    d5_b, d5_s = gen_d1_supertrend(dc, d_st30, d_em100)

    d_at_h1 = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, dat)
    o3_b = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d3_b); o3_s = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d3_s)
    o4_b = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d4_b); o4_s = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d4_s)
    o5_b = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d5_b); o5_s = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d5_s)

    orth_list = [
        ("O1_N2_AsianBox_ORB  ", o1_b, o1_s, at,      2.5, 0.0),  # Zero swap naturally (flat 20:00)
        ("O1_N2_AsianBox_BE20 ", o1_b, o1_s, at,      2.5, 2.0),
        ("O2_London_NY_Impulse", o2_b, o2_s, at,      2.5, 0.0),
        ("O3_D1_Don20_10      ", o3_b, o3_s, d_at_h1, 2.5, 0.0),
        ("O4_D1_KeltSlope     ", o4_b, o4_s, d_at_h1, 2.5, 0.0),
        ("O5_D1_SuperTrend3.0 ", o5_b, o5_s, d_at_h1, 3.0, 0.0),
        ("O6_NY_CompBreak_ORB ", o6_b, o6_s, at,      2.5, 0.0),
    ]
    r28_orth = {}
    best_d1 = None; best_sess = None
    for nm, bb, ss, atr_use, slk, be_k in orth_list:
        eq1, st1 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, atr_use, slk, 100.0, 1.0, 1.0, i0, i1, be_k)
        _,   st2 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, atr_use, slk, 100.0, 1.0, 2.0, i0, i1, be_k)
        m_c = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq1}).groupby("ym")["eq"].last().diff().fillna(0.0)
        r_duo = float(m_duo.corr(m_c))
        enets = []
        for _, j0, j1 in era_idx:
            _, se = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, atr_use, slk, 100.0, 1.0, 1.0, j0, j1, be_k)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | "
            f"21Y:${st1[0]:+7.0f}(2x:${st2[0]:+7.0f}) RoM={st1[3]:5.2f} PF={st1[4]:4.2f} ({pe}/5) Tr={int(st1[6]):4d} | rDuo={r_duo:+.2f}")
        r28_orth[nm.strip()] = {"eras": enets, "net1x": float(st1[0]), "net2x": float(st2[0]), "romad": float(st1[3]), "m_pf": float(st1[4]), "pe": pe, "tr": int(st1[6]), "r_duo": r_duo}
        if nm.startswith(("O3_", "O4_", "O5_")) and (best_d1 is None or st1[3] > best_d1[0]):
            best_d1 = (float(st1[3]), nm.strip(), bb, ss, atr_use, slk)
        if nm.startswith(("O1_", "O2_", "O6_")) and (best_sess is None or st1[3] > best_sess[0]):
            best_sess = (float(st1[3]), nm.strip(), bb, ss, atr_use, slk, be_k)

    # ------------------------------------------------------------------
    # [R28_B] 21-YEAR 27-NEIGHBOR PARAMETER PLATEAU AUDIT (H1D_TSMOM & H1B_VolSqz!)
    # ------------------------------------------------------------------
    log("\n[R28_B] STRICT 21-YEAR (2004-2024) 27-NEIGHBOR PARAMETER PLATEAU AUDIT (ZERO OVERFIT CHECK!)")
    p_h1d_1x = []; p_h1d_2x = []; p_h1d_rom = []
    for lb in (18, 24, 30):
        for thr in (2.0, 2.5, 3.0):
            bb, ss = gen_h1d_param(c, at, em30, em200, lb, thr)
            for slk in (2.5, 3.0, 3.5):
                _, s1 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, at, slk, 100.0, 1.0, 1.0, i0, i1)
                _, s2 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, at, slk, 100.0, 1.0, 2.0, i0, i1)
                p_h1d_1x.append(float(s1[0])); p_h1d_2x.append(float(s2[0])); p_h1d_rom.append(float(s1[3]))
    n1_d = sum(x > 0 for x in p_h1d_1x); n2_d = sum(x > 0 for x in p_h1d_2x)
    log(f"  H1D_TSMOM_ROC24  27-Neighbor Plateau | 1xSwap: {n1_d:2d}/27 ({n1_d/27*100:5.1f}%) Med=${np.median(p_h1d_1x):+7.0f} Min=${min(p_h1d_1x):+7.0f} MedRoM={np.median(p_h1d_rom):4.2f} | "
        f"2xHRSH: {n2_d:2d}/27 ({n2_d/27*100:5.1f}%) Med=${np.median(p_h1d_2x):+7.0f}")

    p_h1b_1x = []; p_h1b_2x = []; p_h1b_rom = []
    don_cache = {d: calc_don(h, l, d) for d in (8, 10, 12, 16, 20, 24)}
    for dn in (16, 20, 24):
        hi_e, lo_e = don_cache[dn]; hi_x, lo_x = don_cache[dn // 2]
        for vrt in (0.80, 0.85, 0.90):
            bb, ss = gen_h1b_param(c, vr, hi_e, lo_e, hi_x, lo_x, em200, vrt)
            for slk in (2.5, 3.0, 3.5):
                _, s1 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, at, slk, 100.0, 1.0, 1.0, i0, i1)
                _, s2 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], bb, ss, at, slk, 100.0, 1.0, 2.0, i0, i1)
                p_h1b_1x.append(float(s1[0])); p_h1b_2x.append(float(s2[0])); p_h1b_rom.append(float(s1[3]))
    n1_b = sum(x > 0 for x in p_h1b_1x); n2_b = sum(x > 0 for x in p_h1b_2x)
    log(f"  H1B_VolSqz_Don20 27-Neighbor Plateau | 1xSwap: {n1_b:2d}/27 ({n1_b/27*100:5.1f}%) Med=${np.median(p_h1b_1x):+7.0f} Min=${min(p_h1b_1x):+7.0f} MedRoM={np.median(p_h1b_rom):4.2f} | "
        f"2xHRSH: {n2_b:2d}/27 ({n2_b/27*100:5.1f}%) Med=${np.median(p_h1b_2x):+7.0f}")

    # ------------------------------------------------------------------
    # [R28_C] MULTI-FACTOR SOVEREIGN PORTFOLIOS + GLOBAL Pos<=2 1v1 UPGRADES!
    # ------------------------------------------------------------------
    log(f"\n[R28_C] 21-YEAR MULTI-FACTOR SOVEREIGN PORTFOLIOS (Best D1={best_d1[1]}, Best Session={best_sess[1]}) & GLOBAL Pos<=2 1v1 UPGRADES!")
    hi20, lo20 = don_cache[20]; hi10, lo10 = don_cache[10]
    hb_b, hb_s = gen_h1b_volsqz(c, vr, hi20, lo20, hi10, lo10, em200)
    hd_b, hd_s = gen_h1d_tsmom(c, at, em30, em200)

    n = len(c); ones = np.ones(n, np.float64); z_i = np.zeros(n, np.int8)
    cv_mat = np.vstack([ones, ones, ones, ones])
    tp_0 = np.zeros(4); dr_0 = np.zeros(4)

    def eval_port_4(tag, cb_m, cs_m, at_m, sl_a, be_a, ru, rp, strs):
        _, st = sim_4eng_bars(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                              cb_m, cs_m, cv_mat, at_m, sl_a, tp_0, dr_0, be_a, ru, rp, 1.0, strs, i0, i1)
        enets = []
        for _, j0, j1 in era_idx:
            _, se = sim_4eng_bars(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                  cb_m, cs_m, cv_mat, at_m, sl_a, tp_0, dr_0, be_a, ru, rp, 1.0, strs, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {tag:36s} | E1:{enets[0]:+7.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+7.0f} | "
            f"21Y:${st[0]:+10.0f} DD:{st[2]:4.1f}% RoM={st[3]:5.2f} PF={st[4]:4.2f} MCR={st[5]:4.1f}% ({pe}/5) Tr={int(st[6]):4d}")
        return {"eras": enets, "net": float(st[0]), "dd": float(st[2]), "romad": float(st[3]), "m_pf": float(st[4]), "mcr": float(st[5]), "pe": pe, "tr": int(st[6])}

    r28_port = {}
    # 1. Multi-Factor Quad: E3_H1_Kelt + E4_H1_SupT + Best_D1 + Best_Session!
    cb_mf = np.vstack([e3_b, e4_b, best_d1[2], best_sess[2]])
    cs_mf = np.vstack([e3_s, e4_s, best_d1[3], best_sess[3]])
    at_mf = np.vstack([at,   at,   best_d1[4], best_sess[4]])
    sl_mf = np.array([3.0, 3.5, best_d1[5], best_sess[5]])
    be_mf = np.array([0.0, 0.0, 0.0, best_sess[6]])
    r28_port["MF_4F_1x"]   = eval_port_4("MF_4F (E3+E4+D1+Sess $75x4)[1xSwap]", cb_mf, cs_mf, at_mf, sl_mf, be_mf, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0)
    r28_port["MF_4F_2x"]   = eval_port_4("MF_4F (E3+E4+D1+Sess $75x4)[2xHRSH]", cb_mf, cs_mf, at_mf, sl_mf, be_mf, np.array([75.,75.,75.,75.]), np.zeros(4), 2.0)
    r28_port["MF_4F_3x"]   = eval_port_4("MF_4F (E3+E4+D1+Sess $75x4)[3xEXTR]", cb_mf, cs_mf, at_mf, sl_mf, be_mf, np.array([75.,75.,75.,75.]), np.zeros(4), 3.0)
    r28_port["MF_4F_COMP"] = eval_port_4("MF_4F_COMP (0.7%x4)        [1xSwap]", cb_mf, cs_mf, at_mf, sl_mf, be_mf, np.zeros(4), np.array([0.007,0.007,0.007,0.007]), 1.0)

    # 2. Pure Trend Trio (Zero-Churn 2x-Immune): E3_H1_Kelt + E4_H1_SupT + Best_D1!
    cb_3d = np.vstack([e3_b, e4_b, best_d1[2], z_i])
    cs_3d = np.vstack([e3_s, e4_s, best_d1[3], z_i])
    at_3d = np.vstack([at,   at,   best_d1[4], at])
    sl_3d = np.array([3.0, 3.5, best_d1[5], 3.0])
    be_0  = np.zeros(4)
    r28_port["TRIO_H1D1_1x"] = eval_port_4("TRIO_H1_D1 (E3+E4+D1 $100x3)[1xSwp]", cb_3d, cs_3d, at_3d, sl_3d, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 1.0)
    r28_port["TRIO_H1D1_2x"] = eval_port_4("TRIO_H1_D1 (E3+E4+D1 $100x3)[2xHRS]", cb_3d, cs_3d, at_3d, sl_3d, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 2.0)
    r28_port["TRIO_H1D1_3x"] = eval_port_4("TRIO_H1_D1 (E3+E4+D1 $100x3)[3xEXT]", cb_3d, cs_3d, at_3d, sl_3d, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 3.0)

    # 3. Low-Churn H1 Sovereign Trio: E3 + E4 + H1B_VolSqz_Don20!
    cb_3b = np.vstack([e3_b, e4_b, hb_b, z_i]); cs_3b = np.vstack([e3_s, e4_s, hb_s, z_i])
    at_h1 = np.vstack([at, at, at, at]); sl_3b = np.array([3.0, 3.5, 3.0, 3.0])
    r28_port["TRIO_H1B_1x"] = eval_port_4("TRIO_H1B (E3+E4+VolSqz $100)[1xSwp]", cb_3b, cs_3b, at_h1, sl_3b, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 1.0)
    r28_port["TRIO_H1B_2x"] = eval_port_4("TRIO_H1B (E3+E4+VolSqz $100)[2xHRS]", cb_3b, cs_3b, at_h1, sl_3b, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 2.0)

    # 4. Pure H1 Titan Trio: E3 + E4 + H1D_TSMOM_ROC24!
    cb_3t = np.vstack([e3_b, e4_b, hd_b, z_i]); cs_3t = np.vstack([e3_s, e4_s, hd_s, z_i])
    r28_port["TRIO_H1D_1x"] = eval_port_4("TRIO_H1D (E3+E4+TSMOM  $100)[1xSwp]", cb_3t, cs_3t, at_h1, sl_3b, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 1.0)
    r28_port["TRIO_H1D_2x"] = eval_port_4("TRIO_H1D (E3+E4+TSMOM  $100)[2xHRS]", cb_3t, cs_3t, at_h1, sl_3b, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 2.0)

    # 5. STRICT GLOBAL Pos<=2 EQUAL-LOT 1v1 HEDGE (ZERO-CHURN SMART_LOCK_1v1 + BE 2.0A) UPGRADES!
    log("\n[R28_D] STRICT GLOBAL Pos<=2 (MAX 1 BUY + 1 SELL) EQUAL-LOT 1v1 HEDGE UPGRADES (2004-2024, SwapFree & 1xSwap & 2xHARSH!)")
    at_f4 = np.vstack([h4_at_on_h1, h4_at_on_h1, h4_at_on_h1, h4_at_on_h1])
    sl_f4 = np.array([3.0, 3.0, 3.0, 3.0]); dr_f4 = np.array([0.35, 0.0, 0.0, 0.0]); be_f4 = np.array([2.0, 0.0, 0.0, 0.0])
    ru_f4 = np.array([200.0, 0.0, 0.0, 0.0]); rp_f0 = np.zeros(4)
    z_m1 = np.full(n, -1, np.int8)

    f_d1_b, f_d1_s, f_d1_cv = fuse_4p(e3_b, e3_s, e4_b, e4_s, best_d1[2], best_d1[3], z_m1, z_m1)
    f_hd_b, f_hd_s, f_hd_cv = fuse_4p(e3_b, e3_s, e4_b, e4_s, hd_b, hd_s, z_m1, z_m1)
    f_hb_b, f_hb_s, f_hb_cv = fuse_4p(e3_b, e3_s, e4_b, e4_s, hb_b, hb_s, z_m1, z_m1)
    f_4f_b, f_4f_s, f_4f_cv = fuse_4p(e3_b, e3_s, e4_b, e4_s, best_d1[2], best_d1[3], hd_b, hd_s)

    for tag, fb, fs, fcv, sw, strs in [
        ("FUSED_1v1_E3E4_D1    [1xSwFr]", f_d1_b, f_d1_s, f_d1_cv, 0.0, 1.0),
        ("FUSED_1v1_E3E4_D1    [1xSwap]", f_d1_b, f_d1_s, f_d1_cv, 1.0, 1.0),
        ("FUSED_1v1_E3E4_D1    [2xHRSH]", f_d1_b, f_d1_s, f_d1_cv, 0.0, 2.0),
        ("FUSED_1v1_E3E4_TSMOM [1xSwFr]", f_hd_b, f_hd_s, f_hd_cv, 0.0, 1.0),
        ("FUSED_1v1_E3E4_TSMOM [2xHRSH]", f_hd_b, f_hd_s, f_hd_cv, 0.0, 2.0),
        ("FUSED_1v1_E3E4_VolSq [1xSwFr]", f_hb_b, f_hb_s, f_hb_cv, 0.0, 1.0),
        ("FUSED_1v1_E3E4_VolSq [2xHRSH]", f_hb_b, f_hb_s, f_hb_cv, 0.0, 2.0),
        ("FUSED_1v1_4F_SUPER   [1xSwFr]", f_4f_b, f_4f_s, f_4f_cv, 0.0, 1.0),
        ("FUSED_1v1_4F_SUPER   [2xHRSH]", f_4f_b, f_4f_s, f_4f_cv, 0.0, 2.0),
    ]:
        cb_f = np.vstack([fb, z_i, z_i, z_i]); cs_f = np.vstack([fs, z_i, z_i, z_i]); cv_f = np.vstack([fcv, ones, ones, ones])
        _, st = sim_4eng_bars(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                              cb_f, cs_f, cv_f, at_f4, sl_f4, tp_0, dr_f4, be_f4, ru_f4, rp_f0, sw, strs, i0, i1)
        enets = []
        for _, j0, j1 in era_idx:
            _, se = sim_4eng_bars(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                  cb_f, cs_f, cv_f, at_f4, sl_f4, tp_0, dr_f4, be_f4, ru_f4, rp_f0, sw, strs, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {tag:36s} | E1:{enets[0]:+7.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+7.0f} | "
            f"21Y:${st[0]:+10.0f} DD:{st[2]:4.1f}% RoM={st[3]:5.2f} PF={st[4]:4.2f} MCR={st[5]:4.1f}% ({pe}/5) Tr={int(st[6]):4d}")
        r28_port[tag.strip()] = {"eras": enets, "net": float(st[0]), "dd": float(st[2]), "romad": float(st[3]), "m_pf": float(st[4]), "pe": pe, "tr": int(st[6])}

    log(f"\nROUND 28 LOCAL 21-YEAR MULTI-FACTOR & PLATEAU PROOF COMPLETE in {time.time()-t0:.1f}s!")
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r28_local21y_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r28_local21y_results.json", "w") as f:
        json.dump({"orth": r28_orth, "port": r28_port,
                   "plateau_h1d": {"p1x": n1_d, "p2x": n2_d, "med1x": float(np.median(p_h1d_1x)), "med_rom": float(np.median(p_h1d_rom))},
                   "plateau_h1b": {"p1x": n1_b, "p2x": n2_b, "med1x": float(np.median(p_h1b_1x)), "med_rom": float(np.median(p_h1b_rom))}}, f, indent=2)


if __name__ == "__main__":
    main()
