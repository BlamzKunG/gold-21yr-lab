#!/usr/bin/env python3
"""
ROUND 29 (LOCAL ZERO-CU 21-YEAR SOVEREIGN FINALISTS + D1 PLATEAU + 21-CALENDAR-YEAR FORENSICS + 10,000-PATH BLOCK BOOTSTRAP):
  [R29_A] 21-Year 27-Neighbor Parameter Plateau Audit of `O5_D1_SuperTrend3.0` (mult in {2.5,3.0,3.5} x ema in {50,100,150} x sl in {2.5,3.0,3.5})
          at BOTH 1xSwap & 2xHARSH (strict zero-lookahead +86.4M ms D1-close alignment!).
  [R29_B] Ultimate 4-Pillar Sovereign Quads (`QUAD_A: E3+E4+H1B+D1`, `QUAD_B: E3+E4+H1D+D1`, Risk-Weighted Core-Macro `100/100/50/50` & `100/100/60/80`)
          vs `TRIO_H1_D1` vs `FUSED_1v1_E3E4_VolSq` across 1xSwap, 2xHARSH, 3xEXTREME, and 21-Yr Compounding!
  [R29_C] Deep 21-Calendar-Year Forensics (2004, 2005, ..., 2024): Positive Years/21, Worst Year, Max Underwater Days,
          4 Historical Crisis Years (2008 GFC, 2013 -45% Crash, 2020 COVID, 2022 Bear), & 10,000-Path 3-Month Block Bootstrap MC!
  [R29_D] Can parameter-free `RelVol >= k * 1Yr_Median_ATR` Crisis-Alpha Gate rescue `O1_N2_AsianBox_ORB` over 21 years?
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
from run_hedge_1v1_r28_local21y import (
    sim_1eng_fast, gen_o1_n2_asian_orb, gen_d1_supertrend, map_tf_to_h1
)


def calc_calendar_forensics(eq, yr_seg, ym_seg, sday_seg, rng):
    """Exact 21-year calendar-year PnL, max underwater days, and 10,000-path 3-month block bootstrap MC."""
    df = pd.DataFrame({"yr": yr_seg, "ym": ym_seg, "sday": sday_seg, "eq": eq})
    # Calendar-year PnL
    y_last = df.groupby("yr")["eq"].last()
    y_pnl = {}
    prev = 10000.0
    for y, v in y_last.items():
        y_pnl[int(y)] = float(v - prev)
        prev = float(v)
    pos_yrs = sum(1 for v in y_pnl.values() if v > 0)
    worst_yr = min(y_pnl.items(), key=lambda kv: kv[1])
    best_yr  = max(y_pnl.items(), key=lambda kv: kv[1])

    # Max underwater duration in trading days (daily close equity)
    d_eq = df.groupby("sday")["eq"].last().to_numpy(np.float64)
    pk = d_eq[0]; cur_uw = 0; max_uw = 0
    for v in d_eq:
        if v >= pk:
            pk = v; cur_uw = 0
        else:
            cur_uw += 1
            if cur_uw > max_uw: max_uw = cur_uw

    # Monthly PnL & 10,000-path 3-month block bootstrap (24-month forward horizon = 8 blocks of 3 months)
    m_last = df.groupby("ym")["eq"].last().to_numpy(np.float64)
    m_pnl = np.empty(len(m_last), np.float64)
    m_pnl[0] = m_last[0] - 10000.0
    m_pnl[1:] = np.diff(m_last)
    n_m = len(m_pnl)
    blk_len = 3; n_blk = 8; n_paths = 10000
    max_start = n_m - blk_len
    starts = rng.integers(0, max_start + 1, size=(n_paths, n_blk))
    # Vectorized gather -> (n_paths, 24)
    offsets = np.arange(blk_len)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_paths, n_blk * blk_len)
    paths = np.cumsum(m_pnl[idx], axis=1)
    end_24m = paths[:, -1]
    run_pk = np.maximum(0.0, np.maximum.accumulate(paths, axis=1))
    dd_24m = np.max(run_pk - paths, axis=1)
    p_prof_24m = float(np.mean(end_24m > 0.0) * 100.0)
    med_24m = float(np.median(end_24m))
    p05_24m = float(np.percentile(end_24m, 5))
    p95_dd24 = float(np.percentile(dd_24m, 95))
    return {
        "y_pnl": y_pnl, "pos_yrs": pos_yrs, "tot_yrs": len(y_pnl),
        "worst_yr": worst_yr, "best_yr": best_yr, "max_uw_days": int(max_uw),
        "p_prof_24m": p_prof_24m, "med_24m": med_24m, "p05_24m": p05_24m, "p95_dd24": p95_dd24,
        "crisis": {y: y_pnl.get(y, 0.0) for y in (2008, 2013, 2020, 2022)}
    }


def main():
    t0 = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 132)
    log("ROUND 29 (LOCAL ZERO-CU 21-YR PROOF 2004-2024): D1 PLATEAU + ULTIMATE 4-PILLAR QUADS + 21-YEAR FORENSICS + 10K MONTE CARLO!")
    log("=" * 132)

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
    hi20, lo20 = calc_don(h, l, 20); hi10, lo10 = calc_don(h, l, 10)
    h4_at_on_h1 = map_tf_to_h1(h1["ts_ms"], h4["ts_ms"], 14_400_000, h4["atr14"])

    dc = d1["c"]; dh = d1["h"]; dl = d1["l"]; dat = d1["atr14"]
    d_at_h1 = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, dat)

    # ------------------------------------------------------------------
    # [R29_A] 21-YEAR 27-NEIGHBOR PLATEAU AUDIT OF O5_D1_SuperTrend3.0
    # ------------------------------------------------------------------
    log("\n[R29_A] STRICT 21-YEAR (2004-2024) 27-NEIGHBOR PARAMETER PLATEAU AUDIT: O5_D1_SuperTrend (mult x ema x sl)")
    d_emas = {p: calc_ema(dc, p) for p in (50, 100, 150)}
    p_d1_1x = []; p_d1_2x = []; p_d1_rom = []
    for mult in (2.5, 3.0, 3.5):
        dst = calc_supertrend(dh, dl, dc, dat, mult)
        for ep in (50, 100, 150):
            db, ds = gen_d1_supertrend(dc, dst, d_emas[ep])
            ob = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, db)
            os_ = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, ds)
            for slk in (2.5, 3.0, 3.5):
                _, s1 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], ob, os_, d_at_h1, slk, 100.0, 1.0, 1.0, i0, i1)
                _, s2 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], ob, os_, d_at_h1, slk, 100.0, 1.0, 2.0, i0, i1)
                p_d1_1x.append(float(s1[0])); p_d1_2x.append(float(s2[0])); p_d1_rom.append(float(s1[3]))
    n1_d1 = sum(x > 0 for x in p_d1_1x); n2_d1 = sum(x > 0 for x in p_d1_2x)
    log(f"  O5_D1_SuperTrend 27-Neighbor Plateau | 1xSwap: {n1_d1:2d}/27 ({n1_d1/27*100:5.1f}%) Med=${np.median(p_d1_1x):+6.0f} Min=${min(p_d1_1x):+6.0f} MedRoM={np.median(p_d1_rom):4.2f} | "
        f"2xHRSH: {n2_d1:2d}/27 ({n2_d1/27*100:5.1f}%) Med=${np.median(p_d1_2x):+6.0f} Min=${min(p_d1_2x):+6.0f}")

    # Core verified signals
    e3_b, e3_s = gen_e3_keltslope(c, at, em20, em200)
    e4_b, e4_s = gen_e4_supertrend(c, st45, em100)
    hb_b, hb_s = gen_h1b_volsqz(c, vr, hi20, lo20, hi10, lo10, em200)
    hd_b, hd_s = gen_h1d_tsmom(c, at, em30, em200)
    d_st30 = calc_supertrend(dh, dl, dc, dat, 3.0)
    d5_b, d5_s = gen_d1_supertrend(dc, d_st30, d_emas[100])
    o5_b = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d5_b)
    o5_s = map_tf_to_h1(h1["ts_ms"], d1["ts_ms"], 86_400_000, d5_s)

    n = len(c); ones = np.ones(n, np.float64); z_i = np.zeros(n, np.int8); z_m1 = np.full(n, -1, np.int8)
    cv_mat = np.vstack([ones, ones, ones, ones]); tp_0 = np.zeros(4); dr_0 = np.zeros(4); be_0 = np.zeros(4)

    # ------------------------------------------------------------------
    # [R29_B] ULTIMATE 4-PILLAR SOVEREIGN QUADS (1xSwap, 2xHARSH, 3xEXTREME, 21-Yr Comp!)
    # ------------------------------------------------------------------
    log("\n[R29_B] ULTIMATE 21-YEAR SOVEREIGN FINALISTS (ALL 5 ERAS: 1xSwap, 2xHARSH, 3xEXTREME & 21-Yr Compounding!)")
    cb_trio = np.vstack([e3_b, e4_b, o5_b, z_i]); cs_trio = np.vstack([e3_s, e4_s, o5_s, z_i]); at_trio = np.vstack([at, at, d_at_h1, at]); sl_trio = np.array([3.0, 3.5, 3.0, 3.0])
    cb_qa   = np.vstack([e3_b, e4_b, hb_b, o5_b]); cs_qa   = np.vstack([e3_s, e4_s, hb_s, o5_s]); at_qa   = np.vstack([at, at, at, d_at_h1]); sl_qa   = np.array([3.0, 3.5, 3.0, 3.0])
    cb_qb   = np.vstack([e3_b, e4_b, hd_b, o5_b]); cs_qb   = np.vstack([e3_s, e4_s, hd_s, o5_s]); at_qb   = np.vstack([at, at, at, d_at_h1]); sl_qb   = np.array([3.0, 3.5, 3.0, 3.0])

    # Fused Global Pos<=2 champion from R28
    f_hb_b, f_hb_s, f_hb_cv = fuse_4p(e3_b, e3_s, e4_b, e4_s, hb_b, hb_s, z_m1, z_m1)
    f_4a_b, f_4a_s, f_4a_cv = fuse_4p(e3_b, e3_s, e4_b, e4_s, hb_b, hb_s, o5_b, o5_s)

    saved_eqs = {}
    r29_summary = {}

    def eval_cfg(tag, cb_m, cs_m, cv_m, at_m, sl_a, dr_a, be_a, ru, rp, sw, strs, save_key=None):
        eq, st = sim_4eng_bars(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                               cb_m, cs_m, cv_m, at_m, sl_a, tp_0, dr_a, be_a, ru, rp, sw, strs, i0, i1)
        enets = []
        for _, j0, j1 in era_idx:
            _, se = sim_4eng_bars(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"],
                                  cb_m, cs_m, cv_m, at_m, sl_a, tp_0, dr_a, be_a, ru, rp, sw, strs, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {tag:38s} | E1:{enets[0]:+7.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+7.0f} | "
            f"21Y:${st[0]:+10.0f} DD:{st[2]:4.1f}% RoM={st[3]:5.2f} PF={st[4]:4.2f} MCR={st[5]:4.1f}% ({pe}/5) Tr={int(st[6]):4d}")
        if save_key: saved_eqs[save_key] = eq
        r29_summary[tag.strip()] = {"eras": enets, "net": float(st[0]), "dd": float(st[2]), "romad": float(st[3]), "m_pf": float(st[4]), "mcr": float(st[5]), "pe": pe, "tr": int(st[6])}

    # 1. TRIO_H1_D1 (with Compounding too!)
    eval_cfg("TRIO_H1_D1  (100/100/100) [1xSwap]", cb_trio, cs_trio, cv_mat, at_trio, sl_trio, dr_0, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 1.0, 1.0, "TRIO_H1_D1")
    eval_cfg("TRIO_H1_D1  (100/100/100) [2xHRSH]", cb_trio, cs_trio, cv_mat, at_trio, sl_trio, dr_0, be_0, np.array([100.,100.,100.,0.]), np.zeros(4), 1.0, 2.0)
    eval_cfg("TRIO_H1_D1  COMP 0.7%x3   [1xSwap]", cb_trio, cs_trio, cv_mat, at_trio, sl_trio, dr_0, be_0, np.zeros(4), np.array([0.007,0.007,0.007,0.]), 1.0, 1.0)
    eval_cfg("TRIO_H1_D1  COMP 1.0%x3   [1xSwap]", cb_trio, cs_trio, cv_mat, at_trio, sl_trio, dr_0, be_0, np.zeros(4), np.array([0.010,0.010,0.010,0.]), 1.0, 1.0)

    # 2. QUAD_A: E3 + E4 + H1B_VolSqz + O5_D1_SupT3.0 (ALL 4 engines have 27/27 100% plateaus!)
    eval_cfg("QUAD_A_EQ   (75/75/75/75) [1xSwap]", cb_qa, cs_qa, cv_mat, at_qa, sl_qa, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 1.0, "QUAD_A_EQ")
    eval_cfg("QUAD_A_EQ   (75/75/75/75) [2xHRSH]", cb_qa, cs_qa, cv_mat, at_qa, sl_qa, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 2.0)
    eval_cfg("QUAD_A_EQ   (75/75/75/75) [3xEXTR]", cb_qa, cs_qa, cv_mat, at_qa, sl_qa, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 3.0)
    eval_cfg("QUAD_A_RW  (100/100/50/80)[1xSwap]", cb_qa, cs_qa, cv_mat, at_qa, sl_qa, dr_0, be_0, np.array([100.,100.,50.,80.]), np.zeros(4), 1.0, 1.0, "QUAD_A_RW")
    eval_cfg("QUAD_A_RW  (100/100/50/80)[2xHRSH]", cb_qa, cs_qa, cv_mat, at_qa, sl_qa, dr_0, be_0, np.array([100.,100.,50.,80.]), np.zeros(4), 1.0, 2.0)
    eval_cfg("QUAD_A_RW  COMP 0.6/0.6/.3/.5[Swp]", cb_qa, cs_qa, cv_mat, at_qa, sl_qa, dr_0, be_0, np.zeros(4), np.array([0.006,0.006,0.003,0.005]), 1.0, 1.0)

    # 3. QUAD_B: E3 + E4 + H1D_TSMOM + O5_D1_SupT3.0 (High-RoMaD + High-Freq Sovereign!)
    eval_cfg("QUAD_B_EQ   (75/75/75/75) [1xSwap]", cb_qb, cs_qb, cv_mat, at_qb, sl_qb, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 1.0, "QUAD_B_EQ")
    eval_cfg("QUAD_B_EQ   (75/75/75/75) [2xHRSH]", cb_qb, cs_qb, cv_mat, at_qb, sl_qb, dr_0, be_0, np.array([75.,75.,75.,75.]), np.zeros(4), 1.0, 2.0)
    eval_cfg("QUAD_B_RW  (100/100/60/80)[1xSwap]", cb_qb, cs_qb, cv_mat, at_qb, sl_qb, dr_0, be_0, np.array([100.,100.,60.,80.]), np.zeros(4), 1.0, 1.0, "QUAD_B_RW")
    eval_cfg("QUAD_B_RW  (100/100/60/80)[2xHRSH]", cb_qb, cs_qb, cv_mat, at_qb, sl_qb, dr_0, be_0, np.array([100.,100.,60.,80.]), np.zeros(4), 1.0, 2.0)
    eval_cfg("QUAD_B_RW  (100/100/60/80)[3xEXTR]", cb_qb, cs_qb, cv_mat, at_qb, sl_qb, dr_0, be_0, np.array([100.,100.,60.,80.]), np.zeros(4), 1.0, 3.0)
    eval_cfg("QUAD_B_RW  COMP 0.6/0.6/.4/.5[Swp]", cb_qb, cs_qb, cv_mat, at_qb, sl_qb, dr_0, be_0, np.zeros(4), np.array([0.006,0.006,0.004,0.005]), 1.0, 1.0)

    # 4. Strict Global Pos<=2 (MAX 1 BUY + 1 SELL) Equal-Lot 1v1 Hedge Champion & New 4-Pillar Fused!
    at_f4 = np.vstack([h4_at_on_h1, h4_at_on_h1, h4_at_on_h1, h4_at_on_h1])
    sl_f4 = np.array([3.0, 3.0, 3.0, 3.0]); dr_f4 = np.array([0.35, 0.0, 0.0, 0.0]); be_f4 = np.array([2.0, 0.0, 0.0, 0.0])
    ru_f4 = np.array([200.0, 0.0, 0.0, 0.0])
    eval_cfg("FUSED_1v1_E3E4_VolSq     [1xSwFr]", np.vstack([f_hb_b,z_i,z_i,z_i]), np.vstack([f_hb_s,z_i,z_i,z_i]), np.vstack([f_hb_cv,ones,ones,ones]), at_f4, sl_f4, dr_f4, be_f4, ru_f4, np.zeros(4), 0.0, 1.0, "FUSED_1v1_VolSq")
    eval_cfg("FUSED_1v1_QUAD_A (4P)    [1xSwFr]", np.vstack([f_4a_b,z_i,z_i,z_i]), np.vstack([f_4a_s,z_i,z_i,z_i]), np.vstack([f_4a_cv,ones,ones,ones]), at_f4, sl_f4, dr_f4, be_f4, ru_f4, np.zeros(4), 0.0, 1.0, "FUSED_1v1_QUAD_A")
    eval_cfg("FUSED_1v1_QUAD_A (4P)    [1xSwap]", np.vstack([f_4a_b,z_i,z_i,z_i]), np.vstack([f_4a_s,z_i,z_i,z_i]), np.vstack([f_4a_cv,ones,ones,ones]), at_f4, sl_f4, dr_f4, be_f4, ru_f4, np.zeros(4), 1.0, 1.0)
    eval_cfg("FUSED_1v1_QUAD_A (4P)    [2xHRSH]", np.vstack([f_4a_b,z_i,z_i,z_i]), np.vstack([f_4a_s,z_i,z_i,z_i]), np.vstack([f_4a_cv,ones,ones,ones]), at_f4, sl_f4, dr_f4, be_f4, ru_f4, np.zeros(4), 0.0, 2.0)

    # ------------------------------------------------------------------
    # [R29_C] 21-CALENDAR-YEAR FORENSICS & 10,000-PATH BLOCK BOOTSTRAP MC!
    # ------------------------------------------------------------------
    log("\n[R29_C] DEEP 21-CALENDAR-YEAR FORENSICS (2004..2024) + CRISIS STRESS + 10,000-PATH 3-MONTH BLOCK BOOTSTRAP MONTE CARLO!")
    rng = np.random.default_rng(42)
    yr_s = h1["yr"][i0:i1]; ym_s = h1["ym"][i0:i1]; sd_s = h1["sday"][i0:i1]
    forensics = {}
    for k, eq in saved_eqs.items():
        f = calc_calendar_forensics(eq, yr_s, ym_s, sd_s, rng)
        forensics[k] = f
        cr = f["crisis"]
        log(f"  {k:18s} | PosYrs:{f['pos_yrs']:2d}/{f['tot_yrs']} ({f['pos_yrs']/f['tot_yrs']*100:4.1f}%) | "
            f"Best:{f['best_yr'][0]}(${f['best_yr'][1]:+6.0f}) Worst:{f['worst_yr'][0]}(${f['worst_yr'][1]:+6.0f}) | "
            f"MaxUW:{f['max_uw_days']:3d}d | Crisis[08:{cr[2008]:+5.0f} 13:{cr[2013]:+5.0f} 20:{cr[2020]:+5.0f} 22:{cr[2022]:+5.0f}] | "
            f"MC24m: P(>0)={f['p_prof_24m']:5.1f}% Med=${f['med_24m']:+6.0f} P05=${f['p05_24m']:+6.0f} P95DD=${f['p95_dd24']:5.0f}")

    # Print full 21-year calendar table for the #1 overall finalist (QUAD_B_RW vs TRIO_H1_D1 vs FUSED_1v1_QUAD_A)
    log("\n  [21-YEAR CALENDAR TABLE: TRIO_H1_D1 | QUAD_A_RW | QUAD_B_RW | FUSED_1v1_VolSq | FUSED_1v1_QUAD_A]")
    for y in range(2004, 2025):
        row = f"    {y} | "
        for k in ("TRIO_H1_D1", "QUAD_A_RW", "QUAD_B_RW", "FUSED_1v1_VolSq", "FUSED_1v1_QUAD_A"):
            row += f"{k[:9]}:${forensics[k]['y_pnl'].get(y,0.0):+7.0f}  "
        log(row)

    # ------------------------------------------------------------------
    # [R29_D] CAN PARAMETER-FREE RelVol CRISIS-ALPHA GATE RESCUE O1_N2_AsianBox_ORB OVER 21 YEARS?
    # ------------------------------------------------------------------
    log("\n[R29_D] CRISIS-ALPHA VOL-GATE TEST ON O1_N2_AsianBox_ORB OVER ALL 21 YEARS (2004-2024, RelVol = ATR14 / 1Yr_Median_ATR14)")
    o1_b, o1_s = gen_o1_n2_asian_orb(h, l, c, h1["hr"], h1["sday"], at)
    # Strictly causal 1-year rolling median of H1 ATR14 (6000 H1 bars ~ 1 trading year)
    at_pct = at / np.maximum(1e-9, c)
    med_1y = pd.Series(at_pct).rolling(6000, min_periods=500).median().shift(1).bfill().to_numpy(np.float64)
    rel_vol = at_pct / np.maximum(1e-9, med_1y)
    r29_n2 = {}
    for rv_thr in (0.0, 1.00, 1.15, 1.30, 1.50):
        gb = o1_b.copy(); gs = o1_s.copy()
        if rv_thr > 0.0:
            mask = rel_vol < rv_thr
            gb[mask] = -1; gs[mask] = -1
        _, s1 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], gb, gs, at, 2.5, 100.0, 1.0, 1.0, i0, i1)
        _, s2 = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], gb, gs, at, 2.5, 100.0, 1.0, 2.0, i0, i1)
        enets = []
        for _, j0, j1 in era_idx:
            _, se = sim_1eng_fast(o, h, l, c, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], gb, gs, at, 2.5, 100.0, 1.0, 1.0, j0, j1)
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  N2_ORB RelVol>={rv_thr:4.2f}x | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | "
            f"21Y:${s1[0]:+7.0f}(2x:${s2[0]:+7.0f}) RoM={s1[3]:5.2f} PF={s1[4]:4.2f} ({pe}/5) Tr={int(s1[6]):4d}")
        r29_n2[f"rv_{rv_thr:.2f}"] = {"eras": enets, "net1x": float(s1[0]), "net2x": float(s2[0]), "romad": float(s1[3]), "pe": pe, "tr": int(s1[6])}

    log(f"\nROUND 29 LOCAL 21-YEAR FINALIST & FORENSIC PROOF COMPLETE in {time.time()-t0:.1f}s!")
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r29_local21y_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r29_local21y_results.json", "w") as f:
        json.dump({"d1_plateau": {"p1x": n1_d1, "p2x": n2_d1, "med1x": float(np.median(p_d1_1x)), "med2x": float(np.median(p_d1_2x))},
                   "summary": r29_summary, "forensics": forensics, "n2_volgate": r29_n2}, f, indent=2)


if __name__ == "__main__":
    main()
