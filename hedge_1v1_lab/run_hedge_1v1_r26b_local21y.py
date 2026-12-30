#!/usr/bin/env python3
"""
ROUND 26B (LOCAL ZERO-CU 21-YEAR PROOF ON mega_bundle.npz: 2004 -> 2024!):
  Dropping E2 (-$2,998 21-yr dead weight!) -> Testing the PURE 21-YEAR TITAN TRIO (`E1 + E3 + E4`)
  & H1 TITAN DUO (`E3 + E4`) across ALL 21 YEARS (ALL 5 ERAS, 1x Swap, 2x HARSH, Fused SMART_1v1, & Compounding!)
"""
import json
import time
import numpy as np
import pandas as pd

from run_hedge_1v1_r26_local21y import (
    MEGA_NPZ, load_mega_tf, calc_ema, calc_don, calc_zz, calc_supertrend,
    gen_e1_r3c, gen_e3_keltslope, gen_e4_supertrend, sim_4eng_bars
)


def fuse_kp_smart(bs_list, ss_list):
    K = len(bs_list); n = len(bs_list[0])
    v = np.zeros(n, np.int32)
    for k in range(K):
        v += (bs_list[k] == 1).astype(np.int32) - (ss_list[k] == 1).astype(np.int32)
    cb = np.where(v >= 1, 1, np.where(v <= -1, -1, 1)).astype(np.int8)
    cs = np.where(v <= -1, 1, np.where(v >= 1, -1, 1)).astype(np.int8)
    av = np.abs(v)
    cv = np.where(av <= 1, 1.0, np.where(av == 2, 1.4, 1.8)).astype(np.float64)
    return cb, cs, cv


def main():
    t0 = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 26B (LOCAL ZERO-CU 21-YEAR PROOF: 2004-2024): PURE 21-YR TITAN TRIO (E1+E3+E4) & H1 TITAN DUO (E3+E4) — NO E2!")
    log("=" * 128)

    mz = np.load(MEGA_NPZ)
    h4 = load_mega_tf(mz, "h4"); h1 = load_mega_tf(mz, "h1")
    i0 = max(210, int(np.argmax(h1["yr"] >= 2004)))
    i1 = int(np.argmax(h1["yr"] > 2024)) if (h1["yr"] > 2024).any() else len(h1["c"])
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]

    h4_em50 = calc_ema(h4["c"], 50)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)

    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_at1 = h4["atr14"][idx4]; b1 = cb1[idx4]; s1 = cs1[idx4]

    n = len(h1["c"]); ones = np.ones(n, np.float64); z_i = np.zeros(n, np.int8)
    f3_cb, f3_cs, f3_cv = fuse_kp_smart([b1, cb3, cb4], [s1, cs3, cs4])
    f2_cb, f2_cs, f2_cv = fuse_kp_smart([cb3, cb4], [cs3, cs4])

    m_f3_cb = np.vstack([f3_cb, z_i, z_i, z_i]); m_f3_cs = np.vstack([f3_cs, z_i, z_i, z_i]); m_f3_cv = np.vstack([f3_cv, ones, ones, ones])
    m_f2_cb = np.vstack([f2_cb, z_i, z_i, z_i]); m_f2_cs = np.vstack([f2_cs, z_i, z_i, z_i]); m_f2_cv = np.vstack([f2_cv, ones, ones, ones])
    m_at_h4 = np.vstack([h4_at1, h4_at1, h4_at1, h4_at1])

    m_t3_cb = np.vstack([b1, cb3, cb4, z_i]); m_t3_cs = np.vstack([s1, cs3, cs4, z_i])
    m_t3_cv = np.vstack([ones, ones, ones, ones]); m_t3_at = np.vstack([h4_at1, h1["atr14"], h1["atr14"], h1["atr14"]])

    sl_t3 = np.array([3.5, 3.0, 3.5, 2.5]); tp_0 = np.zeros(4); dr_0 = np.zeros(4); be_0 = np.zeros(4)
    be_t3 = np.array([2.0, 2.0, 2.0, 0.0])
    sl_f  = np.array([2.5, 2.5, 2.5, 2.5]); dr_f = np.array([0.35, 0., 0., 0.]); be_f = np.array([2.0, 0., 0., 0.])

    cfgs = [
        ("3P_TITAN_INDEP_NAT    [1xSwap]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_0,  np.array([100.,100.,100.,0.]), np.zeros(4), 1.0, 1.0),
        ("3P_TITAN_INDEP_NAT    [2xHRSH]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_0,  np.array([100.,100.,100.,0.]), np.zeros(4), 1.0, 2.0),
        ("3P_TITAN_INDEP_BE2    [1xSwap]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_t3, np.array([100.,100.,100.,0.]), np.zeros(4), 1.0, 1.0),
        ("2P_H1_DUO_INDEP_NAT   [1xSwap]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_0,  np.array([  0.,150.,150.,0.]), np.zeros(4), 1.0, 1.0),
        ("2P_H1_DUO_INDEP_NAT   [2xHRSH]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_0,  np.array([  0.,150.,150.,0.]), np.zeros(4), 1.0, 2.0),
        ("3P_TITAN_FUSED_SMART  [1xSwFr]", m_f3_cb, m_f3_cs, m_f3_cv, m_at_h4, sl_f,  tp_0, dr_f, be_f,  np.array([200.,  0.,  0.,0.]), np.zeros(4), 0.0, 1.0),
        ("3P_TITAN_FUSED_SMART  [2xHRSH]", m_f3_cb, m_f3_cs, m_f3_cv, m_at_h4, sl_f,  tp_0, dr_f, be_f,  np.array([200.,  0.,  0.,0.]), np.zeros(4), 0.0, 2.0),
        ("2P_H1_DUO_FUSED_SMART [1xSwFr]", m_f2_cb, m_f2_cs, m_f2_cv, m_at_h4, sl_f,  tp_0, dr_f, be_f,  np.array([200.,  0.,  0.,0.]), np.zeros(4), 0.0, 1.0),
        ("21Y_COMP_3P_TITAN_0.6%[1xSwap]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_0,  np.zeros(4), np.array([0.006,0.006,0.006,0.]), 1.0, 1.0),
        ("21Y_COMP_2P_DUO_1.0%  [1xSwap]", m_t3_cb, m_t3_cs, m_t3_cv, m_t3_at, sl_t3, tp_0, dr_0, be_0,  np.zeros(4), np.array([0.000,0.010,0.010,0.]), 1.0, 1.0),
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
            f"21Y:${st_all[0]:+10.0f} DD:{st_all[2]:4.1f}% RoM={st_all[3]:5.2f} PF={st_all[4]:4.2f} MCR={st_all[5]:4.1f}% ({pe}/5) Tr={int(st_all[6]):4d}")
        res_map[nm.strip()] = {"eras": enets, "net": float(st_all[0]), "dd_pct": float(st_all[2]), "romad": float(st_all[3]), "m_pf": float(st_all[4]), "mcr": float(st_all[5]), "pe": pe, "tr": int(st_all[6])}

    log(f"\nROUND 26B LOCAL 21-YEAR TITAN PROOF COMPLETE in {time.time()-t0:.1f}s!")
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r26b_local21y_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/root/gold_21yr_lab/hedge_1v1_lab/hedge_1v1_r26b_local21y_results.json", "w") as f:
        json.dump(res_map, f, indent=2)


if __name__ == "__main__":
    main()
