#!/usr/bin/env python3
"""
ROUND 27 (LOCAL ZERO-CU 21-YEAR `H1` SOVEREIGN ENGINE DISCOVERY ON mega_bundle.npz: 2004 -> 2024!):
  Round 26B proved `H1` is Gold's 21-Year Sovereign Timeframe (`E3_H1_Kelt RoM 7.43`, `E4_H1_SupT RoM 6.89`,
  Combined Duo RoM = 11.51, $10k -> $231k over 21 years!).
  Now hunt 5 genuinely distinct `H1` engine families across ALL 21 YEARS (2004-2024, 1x Swap & 2x HARSH)
  + 252-Month Correlations to E3 & E4:
    - H1A: Classic H1 Turtle Donchian (48/24 + EMA200, SL 3.5A)
    - H1B: H1 Volatility-Compression Breakout (ATR5/ATR50 < 0.85 + Don20 + EMA200, SL 3.0A)
    - H1C: H1 Chandelier Structure Flip (22-bar HH - 3.5*ATR / LL + 3.5*ATR + EMA200, SL 3.5A)
    - H1D: H1 Time-Series Momentum TSMOM (24h ROC > 2.0*H1_ATR + EMA200, Exit < EMA30, SL 3.0A)
    - H1E: H1 Bollinger 2.2-Sigma Statistical Expansion Breakout (Exit < SMA20, SL 3.0A)
  Then combine top low-corr survivors with `E3+E4` aiming for 21-Yr RoMaD > 12.5 & 5/5 Eras at 2x HARSH!
"""
import json
import time
import numpy as np
import pandas as pd

from run_hedge_1v1_r26_local21y import (
    MEGA_NPZ, load_mega_tf, calc_ema, calc_don, calc_supertrend,
    gen_e3_keltslope, gen_e4_supertrend, sim_4eng_bars
)


def gen_h1a_turtle(c, hi48, lo48, hi24, lo24, em200):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            if c[i] > hi48[i] and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo24[i] or bh >= 160: bs = 0; bh = 0
        if ss == 0:
            if c[i] < lo48[i] and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi24[i] or sh >= 160: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_h1b_volsqz(c, vr, hi20, lo20, hi10, lo10, em200):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        comp = vr[i - 1] < 0.85
        if bs == 0:
            if comp and c[i] > hi20[i] and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo10[i] or bh >= 120: bs = 0; bh = 0
        if ss == 0:
            if comp and c[i] < lo20[i] and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi10[i] or sh >= 120: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_h1c_chandelier(h, l, c, atr, hi22, lo22, em200):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    ch_dir = 1; bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        long_stop = hi22[i] - 3.5 * atr[i]
        short_stop = lo22[i] + 3.5 * atr[i]
        prev_d = ch_dir
        if ch_dir == 1 and c[i] < long_stop: ch_dir = -1
        elif ch_dir == -1 and c[i] > short_stop: ch_dir = 1
        if bs == 0:
            if ch_dir == 1 and prev_d == -1 and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if ch_dir == -1 or bh >= 140: bs = 0; bh = 0
        if ss == 0:
            if ch_dir == -1 and prev_d == 1 and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if ch_dir == 1 or sh >= 140: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_h1d_tsmom(c, atr, em30, em200):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        roc = (c[i] - c[i - 24]) / max(1e-9, atr[i])
        if bs == 0:
            if roc >= 2.5 and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < em30[i] or bh >= 120: bs = 0; bh = 0
        if ss == 0:
            if roc <= -2.5 and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > em30[i] or sh >= 120: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def gen_h1e_bollinger(c, sma20, sd20, em200):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        ub = sma20[i] + 2.2 * sd20[i]; lb = sma20[i] - 2.2 * sd20[i]
        if bs == 0:
            if c[i] > ub and c[i - 1] <= (sma20[i - 1] + 2.2 * sd20[i - 1]) and c[i] > em200[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < sma20[i] or bh >= 100: bs = 0; bh = 0
        if ss == 0:
            if c[i] < lb and c[i - 1] >= (sma20[i - 1] - 2.2 * sd20[i - 1]) and c[i] < em200[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > sma20[i] or sh >= 100: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def main():
    t0 = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 27 (LOCAL ZERO-CU 21-YEAR `H1` SOVEREIGN DISCOVERY: 2004-2024): 5 NEW H1 ENGINE FAMILIES + TITAN SUPER-PORTFOLIO!")
    log("=" * 128)

    mz = np.load(MEGA_NPZ)
    h1 = load_mega_tf(mz, "h1")
    i0 = max(210, int(np.argmax(h1["yr"] >= 2004)))
    i1 = int(np.argmax(h1["yr"] > 2024)) if (h1["yr"] > 2024).any() else len(h1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]

    c = h1["c"]; h = h1["h"]; l = h1["l"]; at = h1["atr14"]
    em20 = calc_ema(c, 20); em30 = calc_ema(c, 30); em100 = calc_ema(c, 100); em200 = calc_ema(c, 200)
    st45 = calc_supertrend(h, l, c, at, 4.5)
    vr = h1["atr5"] / np.maximum(1e-9, h1["atr50"])
    hi48, lo48 = calc_don(h, l, 48); hi24, lo24 = calc_don(h, l, 24)
    hi22, lo22 = calc_don(h, l, 22); hi20, lo20 = calc_don(h, l, 20); hi10, lo10 = calc_don(h, l, 10)
    s_c = pd.Series(c)
    sma20 = s_c.rolling(20, min_periods=1).mean().to_numpy(np.float64)
    sd20  = s_c.rolling(20, min_periods=1).std().fillna(0.0).to_numpy(np.float64)

    e3_b, e3_s = gen_e3_keltslope(c, at, em20, em200)
    e4_b, e4_s = gen_e4_supertrend(c, st45, em100)
    ha_b, ha_s = gen_h1a_turtle(c, hi48, lo48, hi24, lo24, em200)
    hb_b, hb_s = gen_h1b_volsqz(c, vr, hi20, lo20, hi10, lo10, em200)
    hc_b, hc_s = gen_h1c_chandelier(h, l, c, at, hi22, lo22, em200)
    hd_b, hd_s = gen_h1d_tsmom(c, at, em30, em200)
    he_b, he_s = gen_h1e_bollinger(c, sma20, sd20, em200)

    n = len(c); ones = np.ones(n, np.float64); z_i = np.zeros(n, np.int8)
    at_mat = np.vstack([at, at, at, at]); cv_mat = np.vstack([ones, ones, ones, ones])
    tp_0 = np.zeros(4); dr_0 = np.zeros(4); be_0 = np.zeros(4)

    def run_single(bb, ss, slk, strs=1.0, j0=i0, j1=i1):
        cbm = np.vstack([bb, z_i, z_i, z_i]); csm = np.vstack([ss, z_i, z_i, z_i])
        return sim_4eng_bars(h1["o"], h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                             cbm, csm, cv_mat, at_mat, np.array([slk, 3., 3., 3.]), tp_0, dr_0, be_0,
                             np.array([100., 0., 0., 0.]), np.zeros(4), 1.0, strs, j0, j1)

    # First baseline E3 & E4 monthly series for correlation
    eq_e3, _ = run_single(e3_b, e3_s, 3.0)
    eq_e4, _ = run_single(e4_b, e4_s, 3.5)
    m_e3 = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq_e3}).groupby("ym")["eq"].last().diff().fillna(0.0)
    m_e4 = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq_e4}).groupby("ym")["eq"].last().diff().fillna(0.0)
    m_duo = m_e3 + m_e4

    log("\n[R27_A] 21-YEAR STANDALONE AUDIT OF 5 NEW `H1` ENGINE FAMILIES (2004-2024, $100 Risk, Full Swap, 1x & 2x HARSH!)")
    cands = [
        ("H1A_Turtle48_24  ", ha_b, ha_s, 3.5),
        ("H1B_VolSqz_Don20 ", hb_b, hb_s, 3.0),
        ("H1C_Chandelier3.5", hc_b, hc_s, 3.5),
        ("H1D_TSMOM_ROC24  ", hd_b, hd_s, 3.0),
        ("H1E_Bollinger2.2s", he_b, he_s, 3.0),
    ]
    r27a = {}; survivors = []
    for nm, bb, ss, slk in cands:
        eq1, st1 = run_single(bb, ss, slk, 1.0)
        _,   st2 = run_single(bb, ss, slk, 2.0)
        m_c = pd.DataFrame({"ym": h1["ym"][i0:i1], "eq": eq1}).groupby("ym")["eq"].last().diff().fillna(0.0)
        r_duo = float(m_duo.corr(m_c))
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(h1["yr"] >= y0)))
            j1 = int(np.argmax(h1["yr"] > y1)) if (h1["yr"] > y1).any() else len(c)
            _, se = run_single(bb, ss, slk, 1.0, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | "
            f"21Y:${st1[0]:+7.0f}(2x:${st2[0]:+7.0f}) RoM={st1[3]:4.2f} PF={st1[4]:4.2f} ({pe}/5) Tr={int(st1[6]):4d} | rDuo={r_duo:+.2f}")
        r27a[nm.strip()] = {"eras": enets, "net1x": float(st1[0]), "net2x": float(st2[0]), "romad": float(st1[3]), "m_pf": float(st1[4]), "pe": pe, "r_duo": r_duo}
        if st1[3] >= 3.0 and st2[0] > 0 and pe >= 4:
            survivors.append((nm.strip(), bb, ss, slk, float(st1[3])))

    survivors.sort(key=lambda x: -x[4])
    log(f"\n  >>> H1 Sovereign Survivors (21-Yr RoM >= 3.0 & 2x > 0 & >=4/5 Eras): {[x[0] for x in survivors]}")

    # [R27_B] BUILD THE ULTIMATE 21-YEAR H1 SOVEREIGN QUAD (E3 + E4 + Top 2 Survivors!)
    if len(survivors) >= 2:
        sA = survivors[0]; sB = survivors[1]
        log(f"\n[R27_B] 21-YEAR H1 SOVEREIGN QUAD: E3_Kelt + E4_SupT + {sA[0]} + {sB[0]} (ALL 5 ERAS, 1x & 2x HARSH & COMP!)")
        cb_q = np.vstack([e3_b, e4_b, sA[1], sB[1]]); cs_q = np.vstack([e3_s, e4_s, sA[2], sB[2]])
        sl_q = np.array([3.0, 3.5, sA[3], sB[3]])
        for tag, ru, rp, strs in [
            ("H1_QUAD_INDEP ($75x4) [1xSwap]", np.array([75.,75.,75.,75.]), np.zeros(4), 1.0),
            ("H1_QUAD_INDEP ($75x4) [2xHRSH]", np.array([75.,75.,75.,75.]), np.zeros(4), 2.0),
            ("H1_QUAD_COMP  (0.5%x4)[1xSwap]", np.zeros(4), np.array([0.005,0.005,0.005,0.005]), 1.0),
            ("H1_QUAD_COMP  (0.8%x4)[1xSwap]", np.zeros(4), np.array([0.008,0.008,0.008,0.008]), 1.0),
        ]:
            _, st_q = sim_4eng_bars(h1["o"], h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                    cb_q, cs_q, cv_mat, at_mat, sl_q, tp_0, dr_0, be_0, ru, rp, 1.0, strs, i0, i1)
            enets = []
            for _, y0, y1 in eras:
                j0 = max(210, int(np.argmax(h1["yr"] >= y0)))
                j1 = int(np.argmax(h1["yr"] > y1)) if (h1["yr"] > y1).any() else len(c)
                _, se = sim_4eng_bars(h1["o"], h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                      cb_q, cs_q, cv_mat, at_mat, sl_q, tp_0, dr_0, be_0, ru, rp, 1.0, strs, j0, j1)
                enets.append(float(se[0]))
            pe = sum(1 for x in enets if x > 0)
            log(f"  {tag:32s} | E1:{enets[0]:+7.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+7.0f} | "
                f"21Y:${st_q[0]:+10.0f} DD:{st_q[2]:4.1f}% RoM={st_q[3]:5.2f} PF={st_q[4]:4.2f} MCR={st_q[5]:4.1f}% ({pe}/5) Tr={int(st_q[6]):4d}")

    log(f"\nROUND 27 LOCAL 21-YEAR H1 SOVEREIGN DISCOVERY COMPLETE in {time.time()-t0:.1f}s!")
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r27_local21y_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r27_local21y_results.json", "w") as f:
        json.dump(r27a, f, indent=2)


if __name__ == "__main__":
    main()
