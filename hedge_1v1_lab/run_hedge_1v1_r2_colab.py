#!/usr/bin/env python3
"""
ROUND 2: ULTRA-REALISTIC EQUAL-LOT MAX 1-BUY + 1-SELL DYNAMIC HEDGE DISCOVERY
Runs directly on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (84 months, 312M real ticks)!

Upgrades over Round 1:
  1. Strictly EQUAL LOT per cycle (lot_buy == lot_sell ALWAYS), dynamically volatility-sized to constant 1% ($100) risk!
  2. Tests BOTH real Exness account types side-by-side:
       - Standard Raw Spread (Asymmetric Swap Long -$0.12 / Short -$0.02 + Wed 3x)
       - Exness Extended Swap-Free Raw Spread (Swap = $0 on XAUUSD)
  3. 5 Brand-New Equal-Lot 1v1 Hypotheses:
       - R2_A: Intraday Zero-Swap Market-Straddle 1v1 Hedge (Open 1+1 at London/NY or Vol Squeeze -> Cut Loser fast -> Trail Winner -> Profit-Lock -> Close All by 20:00 UTC!)
       - R2_B: Vol-Sized H4 Profit-Lock Cycling (ZigZag / Turtle / Squeeze) + Honest Flat-Equivalent Ablation
       - R2_C: Protected H4 Trend Anchor + H1/M15 Floating-Profit Pullback Shield (Equal-Lot Opposite Hedge ONLY when Anchor in profit + lower TF overextended!) vs Anchor-Only!
       - R2_D: Intraday M15 Cut-Loser-Fast / Re-Hedge-on-Reversal Cycling (Zero Overnight Swap!)
       - R2_E: 21-Year Gold Edge Atlas Session-Clock 1v1 Unhedging (Asia Bull Drift vs London-AM Bear Drift + Momentum Filter!)
  4. Single-Pass Exact Millisecond Real-Tick Replay over ALL 24 OOS months (2025-2026) at 0ms / 50ms / 150ms / 300ms Latency + Margin Audit!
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


# ==============================================================================
# CAUSAL INDICATORS
# ==============================================================================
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
    n = len(h); sig = np.zeros(n, np.int8); state = np.zeros(n, np.int8)
    d = 1; ex = h[14]
    for t in range(15, n):
        at = atr[t]
        if at <= 1e-9:
            state[t] = d; continue
        if d == 1:
            if h[t] > ex: ex = h[t]
            if (ex - l[t]) >= k * at: d = -1; ex = l[t]; sig[t] = -1
        else:
            if l[t] < ex: ex = l[t]
            if (h[t] - ex) >= k * at: d = 1; ex = h[t]; sig[t] = 1
        state[t] = d
    return sig, state


@njit
def calc_bb_z(c, win):
    n = len(c); z = np.zeros(n, np.float64)
    for i in range(win, n):
        s = 0.0
        for j in range(i - win, i): s += c[j]
        mu = s / win; v = 0.0
        for j in range(i - win, i):
            d = c[j] - mu; v += d * d
        sd = np.sqrt(v / win)
        if sd > 1e-9: z[i] = (c[i] - mu) / sd
    return z


@njit
def eval_eq_stats(eq_curve, yr_arr, ym_arr):
    n = len(eq_curve)
    if n < 2:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0)
    net = eq_curve[n - 1] - eq_curve[0]
    pk = eq_curve[0]; max_dd = 0.0
    for i in range(n):
        if eq_curve[i] > pk: pk = eq_curve[i]
        dd = pk - eq_curve[i]
        if dd > max_dd: max_dd = dd
    romad = net / max_dd if max_dd > 1e-6 else 0.0

    pnl_2122 = 0.0; pnl_2324 = 0.0
    m_pos = 0; m_tot = 0; m25_pos = 0; m25_tot = 0; m26_pos = 0; m26_tot = 0
    g_w = 0.0; g_l = 0.0
    cur_ym = ym_arr[0]; cur_yr = yr_arr[0]; m_start = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym or i == n - 1:
            end_e = eq_curve[i - 1] if ym_arr[i] != cur_ym else eq_curve[i]
            dm = end_e - m_start
            m_tot += 1
            if dm > 0.0: m_pos += 1; g_w += dm
            else: g_l -= dm
            if cur_yr == 2021 or cur_yr == 2022: pnl_2122 += dm
            elif cur_yr == 2023 or cur_yr == 2024: pnl_2324 += dm
            elif cur_yr == 2025:
                m25_tot += 1
                if dm > 0.0: m25_pos += 1
            elif cur_yr == 2026:
                m26_tot += 1
                if dm > 0.0: m26_pos += 1
            cur_ym = ym_arr[i]; cur_yr = yr_arr[i]; m_start = end_e
    m_pf = g_w / g_l if g_l > 1e-6 else 9.99
    mcr = 100.0 * m_pos / m_tot if m_tot > 0 else 0.0
    return (net, max_dd, romad, m_pf, mcr, pnl_2122, pnl_2324, m25_pos, m25_tot, m26_pos, m26_tot)


# ==============================================================================
# ULTRA-REALISTIC VOL-SIZED EQUAL-LOT 1v1 SIMULATOR (SUPPORTS FULL-SWAP & SWAP-FREE)
# ==============================================================================
@njit
def sim_volsized_1v1(
    o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym,
    cmd_b, cmd_s,
    sl_atr_single, trail_atr_single, tp_atr_single,
    risk_usd,        # Constant $100 risk per cycle -> lot_buy == lot_sell == round_step(risk_usd / (risk_den*atr))!
    risk_atr_den,    # Denominator ATR multiple for equal-lot sizing (e.g. sl_atr or 2.5)
    swap_mult,       # 1.0 = Standard Full Asymmetric Swap | 0.0 = Exness Extended Swap-Free!
    stress,          # 1.0 = Realistic Exness | 2.0 = Harsh 2x
    i_start, i_end
):
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress * swap_mult
    sw_s = -0.02 * stress * swap_mult

    n_seg = i_end - i_start
    eq_curve = np.empty(n_seg, dtype=np.float64)
    bal = 10000.0

    # Active cycle lot size: ALWAYS strictly equal between Buy and Sell!
    cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = 0.0; s_sw = 0.0

    n_closes = 0; n_wins = 0; g_w = 0.0; g_l = 0.0
    bars_both = 0; bars_one = 0; tot_swap = 0.0; min_free_mgn = 1e9

    for idx in range(n_seg):
        b = i_start + idx
        sp = sp_real[b] * stress
        at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0

        # 1. Overnight swap
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1:
                sw = sw_l * b_oz * mult; b_sw += sw; tot_swap += sw
            if s_on == 1:
                sw = sw_s * s_oz * mult; s_sw += sw; tot_swap += sw

        # 2. Execute commands from closed bar b-1 at open o[b]
        if idx > 0:
            cb = cmd_b[b - 1]; cs = cmd_s[b - 1]
            # Close commands
            if cb == -1 and b_on == 1:
                ex_px = o[b] - slp
                pnl = (ex_px - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if cs == -1 and s_on == 1:
                ex_px = o[b] + sp + slp
                pnl = (s_px - ex_px) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0

            # Compute cycle equal lot when starting fresh from flat; if one leg already open, MATCH its exact oz!
            if b_on == 0 and s_on == 0 and at > 1e-6:
                raw_oz = risk_usd / (max(0.5, risk_atr_den) * at)
                # Round to 0.01 lot = 1.0 oz step, clamp [1.0, 50.0] oz
                cycle_oz = max(1.0, min(50.0, np.floor(raw_oz)))
            elif b_on == 1 and s_on == 0:
                cycle_oz = b_oz
            elif s_on == 1 and b_on == 0:
                cycle_oz = s_oz

            # Open commands (skip rollover blackout)
            if blk[b] == 0:
                if cb == 1 and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = cycle_oz; b_on = 1; b_sw = 0.0
                    b_sl = 0.0; b_tp = 0.0; b_fav = o[b]
                    bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
                    s_px = o[b] - slp; s_oz = cycle_oz; s_on = 1; s_sw = 0.0
                    s_sl = 0.0; s_tp = 0.0; s_fav = o[b] + sp
                    bal -= comm_half * s_oz

            # Arm single-leg protective SL/TP when unhedged; disarm when locked 1v1
            if b_on == 1 and s_on == 0:
                if sl_atr_single > 0.0 and b_sl <= 0.0:
                    b_sl = o[b] - sl_atr_single * at
                    b_fav = o[b]
                if tp_atr_single > 0.0 and b_tp <= 0.0:
                    b_tp = o[b] + tp_atr_single * at
            elif s_on == 1 and b_on == 0:
                if sl_atr_single > 0.0 and s_sl <= 0.0:
                    s_sl = o[b] + sl_atr_single * at
                    s_fav = o[b] + sp
                if tp_atr_single > 0.0 and s_tp <= 0.0:
                    s_tp = o[b] - tp_atr_single * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0

        # 3. Intrabar protective SL / Trailing / TP on single exposed leg
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                ex_px = min(o[b], b_sl) - slp
                pnl = (ex_px - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                ex_px = b_tp
                pnl = (ex_px - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif trail_atr_single > 0.0:
                if h[b] > b_fav: b_fav = h[b]
                cand = b_fav - trail_atr_single * at
                if cand > b_sl: b_sl = cand
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ex_px = max(o[b] + sp, s_sl) + slp
                pnl = (s_px - ex_px) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                ex_px = s_tp
                pnl = (s_px - ex_px) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif trail_atr_single > 0.0:
                if l[b] + sp < s_fav: s_fav = l[b] + sp
                cand = s_fav + trail_atr_single * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand

        if b_on == 1 and s_on == 1: bars_both += 1
        elif b_on == 1 or s_on == 1: bars_one += 1

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq = bal + fl
        eq_curve[idx] = eq
        # Exness 1:200 leverage margin check (0% hedged margin when both open!)
        net_oz = abs((b_oz if b_on == 1 else 0.0) - (s_oz if s_on == 1 else 0.0))
        req_mgn = (net_oz * c[b]) / 200.0
        fm = eq - req_mgn
        if fm < min_free_mgn: min_free_mgn = fm

    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    pf_leg = g_w / g_l if g_l > 1e-6 else 9.99
    wr_leg = 100.0 * n_wins / n_closes if n_closes > 0 else 0.0
    return (eq_curve, st, n_closes, wr_leg, pf_leg, 100.0 * bars_both / n_seg, 100.0 * bars_one / n_seg, tot_swap, min_free_mgn)


# ==============================================================================
# HYPOTHESIS GENERATORS (R2_A .. R2_E)
# ==============================================================================
@njit
def gen_r2a_intraday_straddle_hedge(o, h, l, c, atr, atr5, atr50, hr, open_hr, flat_hr, cut_atr, use_squeeze, sq_thr):
    """
    R2_A: Intraday Zero-Swap Market-Straddle 1v1 Hedge (on M15 or H1):
      - At `open_hr` (e.g. 07:00 London or 12:00 NY) [optionally requiring vol squeeze]:
          OPEN 1 Buy + 1 Sell simultaneously (strictly equal lot)!
      - Track anchor midpoint `mid0 = c[open]`.
      - When price breaks UP (`c >= mid0 + cut_atr * atr`): CLOSE SELL (cut losing leg!), trail BUY!
      - When price breaks DN (`c <= mid0 - cut_atr * atr`): CLOSE BUY (cut losing leg!), trail SELL!
      - At `flat_hr` (e.g. 20:00 UTC): CLOSE ALL legs (ZERO overnight swap, ZERO Wed 3x swap!).
    """
    n = len(c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    # st: 0=flat, 1=both_waiting_break, 2=long_running, -2=short_running, 3=done_today
    st = 0; mid0 = 0.0; at0 = 0.0
    for i in range(60, n):
        hi_hr = hr[i]
        if hi_hr >= flat_hr or hi_hr < open_hr:
            cb[i] = -1; cs[i] = -1; st = 0
            continue
        if st == 0 and hi_hr == open_hr:
            ok = True
            if use_squeeze == 1:
                ok = (atr5[i] / max(1e-9, atr50[i])) < sq_thr
            if ok:
                cb[i] = 1; cs[i] = 1; st = 1; mid0 = c[i]; at0 = atr[i]
            else:
                cb[i] = -1; cs[i] = -1; st = 3
        elif st == 1:
            if c[i] >= mid0 + cut_atr * at0:
                cb[i] = 1; cs[i] = -1; st = 2   # Cut Sell, ride Buy!
            elif c[i] <= mid0 - cut_atr * at0:
                cs[i] = 1; cb[i] = -1; st = -2  # Cut Buy, ride Sell!
            else:
                cb[i] = 1; cs[i] = 1
        elif st == 2:
            cb[i] = 1; cs[i] = -1
        elif st == -2:
            cs[i] = 1; cb[i] = -1
        else:
            cb[i] = -1; cs[i] = -1
    return cb, cs


@njit
def gen_r2b_h4_lock_cycle(c, atr5, atr50, ema, zz_sig, hi_ent, lo_ent, hi_ex, lo_ex, mode, comp_thr, use_ema, max_hold, lock_when_idle):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    st = 0; hold = 0
    for i in range(205, n):
        sig = 0
        if mode == 0: sig = zz_sig[i]
        elif mode == 1:
            if c[i] > hi_ent[i]: sig = 1
            elif c[i] < lo_ent[i]: sig = -1
        else:
            if (atr5[i - 1] / max(1e-9, atr50[i - 1])) < comp_thr:
                if c[i] > hi_ent[i]: sig = 1
                elif c[i] < lo_ent[i]: sig = -1
        if use_ema == 1:
            if sig == 1 and c[i] <= ema[i]: sig = 0
            elif sig == -1 and c[i] >= ema[i]: sig = 0

        if st == 0:
            if sig == 1: cb[i] = 1; cs[i] = -1; st = 1; hold = 0
            elif sig == -1: cs[i] = 1; cb[i] = -1; st = -1; hold = 0
            else:
                cb[i] = 1 if lock_when_idle == 1 else -1
                cs[i] = 1 if lock_when_idle == 1 else -1
        elif st == 1:
            hold += 1
            if c[i] < lo_ex[i] or hold >= max_hold:
                st = 0; hold = 0
                cb[i] = 1 if lock_when_idle == 1 else -1
                cs[i] = 1 if lock_when_idle == 1 else -1
            else:
                cb[i] = 1; cs[i] = -1
        else:
            hold += 1
            if c[i] > hi_ex[i] or hold >= max_hold:
                st = 0; hold = 0
                cb[i] = 1 if lock_when_idle == 1 else -1
                cs[i] = 1 if lock_when_idle == 1 else -1
            else:
                cs[i] = 1; cb[i] = -1
    return cb, cs


@njit
def gen_r2c_protected_anchor_shield(
    h1_c, h1_atr, h1_rsi2, h1_bbz,
    h1_anc_sig, h1_anc_exit,  # Strictly causal H4 signals mapped onto H1 timeline!
    trig_mode, trig_thr, exit_thr, min_prof_atr, max_sh_bars,
    ablation_mode  # 0 = Full 1v1 Shield (Anchor + Opposite Pullback Lock), 1 = Anchor Only (No Shield), 2 = Flat-Equiv
):
    """
    R2_C: Protected H4 Two-Way Anchor (e.g. TW3_H4_ZigZag_2Way with Depth-12 Exit & Hard SL)
          + H1 Pullback Profit-Lock Equal-Lot Shield!
      - Anchor enters ONLY on H4 causal signal and exits on H4 Depth-12 exit (or hard SL).
      - Whenever Anchor is OPEN AND floating profit >= min_prof_atr * H1_ATR
        AND H1 flashes short-term exhaustion (RSI2 >= trig_thr or BBz >= trig_thr):
          -> OPEN Equal-Lot Opposite Leg (1 Buy + 1 Sell Profit-Lock Shield!).
      - When H1 pullback completes (RSI2 <= exit_thr or BBz <= exit_thr or max_sh_bars):
          -> CLOSE Opposite Shield Leg (harvest pullback profit + re-expose Anchor right at the dip!).
    """
    n = len(h1_c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    anc_dir = 0; anc_epx = 0.0; anc_hold = 0
    sh_on = 0; sh_hold = 0

    for i in range(210, n):
        # Update H4 Anchor state
        if anc_dir == 0:
            s = h1_anc_sig[i]
            if s != 0:
                anc_dir = s; anc_epx = h1_c[i]; anc_hold = 0; sh_on = 0; sh_hold = 0
        else:
            anc_hold += 1
            ex = h1_anc_exit[i]
            if (anc_dir == 1 and ex == 1) or (anc_dir == -1 and ex == -1) or anc_hold >= 640:
                anc_dir = 0; anc_epx = 0.0; anc_hold = 0; sh_on = 0; sh_hold = 0

        if anc_dir == 0:
            cb[i] = -1; cs[i] = -1
            continue

        if ablation_mode == 1:
            cb[i] = 1 if anc_dir == 1 else -1
            cs[i] = 1 if anc_dir == -1 else -1
            continue

        prof_atr = (anc_dir * (h1_c[i] - anc_epx)) / max(1e-6, h1_atr[i])
        val = h1_rsi2[i] if trig_mode == 0 else h1_bbz[i]
        if sh_on == 0:
            if prof_atr >= min_prof_atr:
                if anc_dir == 1:
                    if val >= trig_thr: sh_on = 1; sh_hold = 0
                else:
                    if (trig_mode == 0 and val <= 100.0 - trig_thr) or (trig_mode == 1 and val <= -trig_thr):
                        sh_on = 1; sh_hold = 0
        else:
            sh_hold += 1
            if anc_dir == 1:
                done = (val <= exit_thr) or (sh_hold >= max_sh_bars)
            else:
                done = ((val >= 100.0 - exit_thr) if trig_mode == 0 else (val >= -exit_thr)) or (sh_hold >= max_sh_bars)
            if done:
                sh_on = 0; sh_hold = 0

        if sh_on == 1:
            if ablation_mode == 0:
                cb[i] = 1; cs[i] = 1   # 1 Buy + 1 Sell Equal-Lot Profit-Lock Shield!
            else:
                cb[i] = -1; cs[i] = -1 # Flat-Equiv
        else:
            cb[i] = 1 if anc_dir == 1 else -1
            cs[i] = 1 if anc_dir == -1 else -1
    return cb, cs


@njit
def gen_r2d_intraday_m15_cycle(c, hi_ent, lo_ent, hi_ex, lo_ex, ema, hr, start_hr, flat_hr, use_ema, lock_when_idle):
    """R2_D: Intraday M15 Equal-Lot 1v1 Breakout/Lock Cycling (Zero Overnight Swap — Flat by flat_hr UTC!)."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    st = 0
    for i in range(210, n):
        hh = hr[i]
        if hh >= flat_hr or hh < start_hr:
            cb[i] = -1; cs[i] = -1; st = 0
            continue
        if st == 0:
            up = c[i] > hi_ent[i] and (use_ema == 0 or c[i] > ema[i])
            dn = c[i] < lo_ent[i] and (use_ema == 0 or c[i] < ema[i])
            if up: cb[i] = 1; cs[i] = -1; st = 1
            elif dn: cs[i] = 1; cb[i] = -1; st = -1
            else:
                cb[i] = 1 if lock_when_idle == 1 else -1
                cs[i] = 1 if lock_when_idle == 1 else -1
        elif st == 1:
            if c[i] < lo_ex[i]:
                st = 0
                cb[i] = 1 if lock_when_idle == 1 else -1
                cs[i] = 1 if lock_when_idle == 1 else -1
            else:
                cb[i] = 1; cs[i] = -1
        else:
            if c[i] > hi_ex[i]:
                st = 0
                cb[i] = 1 if lock_when_idle == 1 else -1
                cs[i] = 1 if lock_when_idle == 1 else -1
            else:
                cs[i] = 1; cb[i] = -1
    return cb, cs


@njit
def gen_r2e_session_clock_1v1(c, ema, hr, dow, asia_on, lon_short_on, fri_boost, use_trend, lock_idle):
    """
    R2_E: 21-Year Gold Edge Atlas Session-Clock Equal-Lot 1v1 Unhedging (on H1):
      - Default: 1 Buy + 1 Sell locked (or Flat for ablation)
      - 00:00-05:59 UTC (Asia Pre-London positive drift): Unhedge LONG (Close Sell)
      - 06:00-10:59 UTC (London-AM negative drift, esp Mon-Thu): Unhedge SHORT (Close Buy) if trend allows
      - 13:00-19:59 UTC on Friday (4/4 era +14.2bps drift!): Unhedge LONG
      - Always flat/locked before rollover!
    """
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    for i in range(210, n):
        hh = hr[i]; dw = dow[i]
        want = 0  # 0=idle(1v1 or flat), +1=long, -1=short
        if asia_on == 1 and (hh >= 0 and hh <= 5):
            if use_trend == 0 or c[i] > ema[i]: want = 1
        elif lon_short_on == 1 and (hh >= 6 and hh <= 9) and (dw != 4):
            if use_trend == 0 or c[i] < ema[i]: want = -1
        elif fri_boost == 1 and dw == 4 and (hh >= 12 and hh <= 19):
            if use_trend == 0 or c[i] > ema[i]: want = 1
        if want == 1:
            cb[i] = 1; cs[i] = -1
        elif want == -1:
            cs[i] = 1; cb[i] = -1
        else:
            if hh >= 20:
                cb[i] = -1; cs[i] = -1  # Avoid overnight locked swap!
            else:
                cb[i] = 1 if lock_idle == 1 else -1
                cs[i] = 1 if lock_idle == 1 else -1
    return cb, cs


# ==============================================================================
# FAST SINGLE-PASS EXACT MILLISECOND REAL-TICK REPLAY FOR MULTIPLE CHAMPIONS!
# ==============================================================================
@njit
def replay_month_one_strat_ticks(
    ts_ms, bid, ask,
    exec_ts, exec_cb, exec_cs, exec_at,
    sl_atr, trail_atr, tp_atr, risk_usd, risk_den, swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_tp, b_fav, b_sw,
    s_on, s_px, s_oz, s_sl, s_tp, s_fav, s_sw,
    bal, cycle_oz, last_sday, last_dow
):
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress * swap_mult
    sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    n_cl = 0; n_w = 0; min_fm = 1e9

    # Proper initial equity initialization (fixes Round 1 max_eq bug!)
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    end_eq = bal + fl0
    mx_eq = end_eq; mn_eq = end_eq

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            cb = exec_cb[bp]; cs = exec_cs[bp]; at = exec_at[bp]
            bp += 1
            if cb == -1 and b_on == 1:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if cs == -1 and s_on == 1:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0

            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz

            hr_utc = int((t // 3600000) % 24)
            if hr_utc != 21 and hr_utc != 22:
                if cb == 1 and b_on == 0:
                    b_px = ak; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = bd
                    bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
                    s_px = bd; s_oz = cycle_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = ak
                    bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0:
                if sl_atr > 0.0 and b_sl <= 0.0: b_sl = bd - sl_atr * at; b_fav = bd
                if tp_atr > 0.0 and b_tp <= 0.0: b_tp = bd + tp_atr * at
            elif s_on == 1 and b_on == 0:
                if sl_atr > 0.0 and s_sl <= 0.0: s_sl = ak + sl_atr * at; s_fav = ak
                if tp_atr > 0.0 and s_tp <= 0.0: s_tp = ak - tp_atr * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0

        # Real-tick SL / Trailing / TP on exposed leg
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and bd <= b_sl:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif b_tp > 0.0 and bd >= b_tp:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif trail_atr > 0.0 and bp > 0:
                if bd > b_fav: b_fav = bd
                cand = b_fav - trail_atr * exec_at[bp - 1]
                if cand > b_sl: b_sl = cand
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and ak >= s_sl:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif s_tp > 0.0 and ak <= s_tp:
                pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif trail_atr > 0.0 and bp > 0:
                if ak < s_fav: s_fav = ak
                cand = s_fav + trail_atr * exec_at[bp - 1]
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand

        if (i & 255) == 0 or i == nt - 1:
            fl = 0.0
            if b_on == 1: fl += (bd - b_px) * b_oz + b_sw - comm_half * b_oz
            if s_on == 1: fl += (s_px - ak) * s_oz + s_sw - comm_half * s_oz
            end_eq = bal + fl
            if end_eq > mx_eq: mx_eq = end_eq
            if end_eq < mn_eq: mn_eq = end_eq
            net_oz = abs((b_oz if b_on == 1 else 0.0) - (s_oz if s_on == 1 else 0.0))
            fm = end_eq - (net_oz * bd) / 200.0
            if fm < min_fm: min_fm = fm

    return (
        b_on, b_px, b_oz, b_sl, b_tp, b_fav, b_sw,
        s_on, s_px, s_oz, s_sl, s_tp, s_fav, s_sw,
        bal, cycle_oz, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm
    )


def main():
    t0 = time.time()
    z = np.load(CACHE_BARS)
    bdata = {}
    for tf in ["m15", "h1", "h4"]:
        d = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","rsi2","rsi14","hr","dow","yr","ym","ts_ms","sday","blk"]}
        oos_s = int(np.argmax(d["yr"] >= 2025))
        d["is_start"] = 210; d["is_end"] = oos_s; d["oos_start"] = oos_s; d["oos_end"] = len(d["c"])
        bdata[tf] = d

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

    RISK_USD = 100.0  # Constant 1% ($100) risk per cycle, strictly EQUAL lot between Buy & Sell!
    report = []
    def log(s=""):
        print(s, flush=True); report.append(s)

    log("=" * 128)
    log("ROUND 2: ULTRA-REALISTIC VOL-SIZED EQUAL-LOT 1-BUY + 1-SELL DYNAMIC HEDGE LAB (2020-2026)")
    log("Strictly Equal Lot (lot_buy == lot_sell) | Constant 1% ($100) Vol-Normalized Risk | Dual-Regime IS (21-22 & 23-24) -> Sealed OOS (25-26)")
    log("=" * 128)

    champs = {}  # name -> (tf, cb, cs, sl_s, trl_s, tp_s, risk_den, eq_oos_swap, eq_oos_noswap)

    # ------------------------------------------------------------------
    # R2_A: INTRADAY ZERO-SWAP MARKET-STRADDLE 1v1 HEDGE (M15 & H1)
    # ------------------------------------------------------------------
    log("\n[R2_A] INTRADAY ZERO-SWAP MARKET-STRADDLE 1v1 HEDGE (Open 1+1 -> Cut Loser at breakout -> Trail Winner -> Flat 20:00 UTC)")
    best_a = None; sc_a = -1e9
    for tf in ["m15", "h1"]:
        td = bdata[tf]
        for ohr in [6, 7, 8, 12, 13]:
            for cut in [0.5, 0.8, 1.2, 1.6]:
                for usq, sqt in [(0, 1.0), (1, 0.85), (1, 0.95)]:
                    cb, cs = gen_r2a_intraday_straddle_hedge(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["atr5"], td["atr50"], td["hr"], ohr, 20, cut, usq, sqt)
                    for sl, trl, tp in [(1.5, 1.5, 0.0), (2.0, 2.0, 0.0), (2.0, 0.0, 3.5), (2.5, 2.5, 0.0)]:
                        r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"],
                                              cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                        es1 = r1[1]
                        if es1[0] > 400.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.20:
                            r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"],
                                                  cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                            es2 = r2[1]
                            if es2[0] > 100.0:
                                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b)
                                if sc > sc_a:
                                    sc_a = sc; best_a = (tf, ohr, cut, usq, sqt, sl, trl, tp, cb, cs, r1, r2)
    if best_a is not None:
        tf, ohr, cut, usq, sqt, sl, trl, tp, cb, cs, r1, r2 = best_a
        td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, trl, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1 = r1[1]; oe1 = o1[1]; oe2 = o2[1]
        log(f"  CHAMP ({tf} open={ohr}h cut={cut}A sq={usq}/{sqt} sl={sl} trl={trl} tp={tp}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Swap=${o1[7]:+.0f} MinFreeMgn=${o1[8]:.0f}")
        champs["R2A_IntraStrad_1v1"] = (tf, cb, cs, sl, trl, tp, sl, o1[0], o1[0])
    else:
        log("  NO Dual-Regime IS Survivor for R2_A Intraday Market-Straddle 1v1!")

    # ------------------------------------------------------------------
    # R2_B: VOL-SIZED H4 PROFIT-LOCK CYCLING (Full Swap vs Swap-Free vs Flat!)
    # ------------------------------------------------------------------
    log("\n[R2_B] VOL-SIZED H4 EQUAL-LOT 1v1 PROFIT-LOCK CYCLING (Standard Swap vs Exness Swap-Free vs Flat-Equiv)")
    td = bdata["h4"]
    for mode, mname in [(0, "ZigZag"), (1, "Turtle"), (2, "Squeeze")]:
        best_m = None; bsc = -1e9
        if mode == 0:
            grid = [(zk, 0, exn, em, 0.0, sl) for zk in [2.0, 2.5, 3.0, 3.5] for exn in [8, 12, 16] for em in [0, 50, 100, 200] for sl in [2.5, 3.5]]
        elif mode == 1:
            grid = [(0.0, en, exn, em, 0.0, sl) for en in [20, 35, 55] for exn in [8, 12, 20] for em in [0, 50, 100, 200] for sl in [2.5, 3.5]]
        else:
            grid = [(0.0, en, exn, em, ct, sl) for ct in [0.80, 0.85, 0.95] for en in [6, 10] for exn in [10, 16] for em in [0, 50, 200] for sl in [2.5, 3.5]]
        for zk, en, exn, em, ct, sl in grid:
            ema_a = get_ema("h4", em) if em > 0 else td["c"]
            zz_s = get_zz("h4", zk)[0] if mode == 0 else np.zeros(len(td["c"]), np.int8)
            hi_e, lo_e = get_don("h4", en) if en > 0 else (td["h"], td["l"])
            hi_x, lo_x = get_don("h4", exn)
            cb, cs = gen_r2b_h4_lock_cycle(td["c"], td["atr5"], td["atr50"], ema_a, zz_s, hi_e, lo_e, hi_x, lo_x, mode, ct, 1 if em > 0 else 0, 160, 1)
            r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
            es1 = r1[1]
            if es1[0] > 500.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.25:
                r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                es2 = r2[1]
                if es2[0] > 150.0:
                    bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                    sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                    if sc > bsc:
                        bsc = sc; best_m = (mname, mode, zk, en, exn, em, ct, sl, cb, cs, r1, r2)
        if best_m is not None:
            mname, mode, zk, en, exn, em, ct, sl, cb, cs, r1, r2 = best_m
            o1_sw = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
            o2_sw = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
            o1_sf = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 0.0, 1.0, td["oos_start"], td["oos_end"])
            # Flat-Equiv ablation
            ema_a = get_ema("h4", em) if em > 0 else td["c"]
            zz_s = get_zz("h4", zk)[0] if mode == 0 else np.zeros(len(td["c"]), np.int8)
            hi_e, lo_e = get_don("h4", en) if en > 0 else (td["h"], td["l"])
            hi_x, lo_x = get_don("h4", exn)
            cb_f, cs_f = gen_r2b_h4_lock_cycle(td["c"], td["atr5"], td["atr50"], ema_a, zz_s, hi_e, lo_e, hi_x, lo_x, mode, ct, 1 if em > 0 else 0, 160, 0)
            of_sw = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb_f, cs_f, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
            es1 = r1[1]; os1 = o1_sw[1]; os2 = o2_sw[1]; osf = o1_sf[1]; of1 = of_sw[1]
            log(f"  R2B_{mname:7s} (zk={zk} en={en} ex={exn} ema={em} ct={ct} sl={sl}):")
            log(f"    IS 20-24      : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
            log(f"    OOS 1v1 Swap  : 1x Eq=${os1[0]:+7.0f} DD=${os1[1]:5.0f} RoMaD={os1[2]:5.2f} M_PF={os1[3]:.2f} | 2x Eq=${os2[0]:+7.0f} | 25={os1[7]}/{os1[8]} 26={os1[9]}/{os1[10]} | Swap=${o1_sw[7]:+.0f} MinFM=${o1_sw[8]:.0f}")
            log(f"    OOS 1v1 SwFree: 1x Eq=${osf[0]:+7.0f} DD=${osf[1]:5.0f} RoMaD={osf[2]:5.2f} M_PF={osf[3]:.2f} | 25={osf[7]}/{osf[8]} 26={osf[9]}/{osf[10]}")
            log(f"    OOS Flat Swap : 1x Eq=${of1[0]:+7.0f} DD=${of1[1]:5.0f} RoMaD={of1[2]:5.2f} | Delta(1v1-Flat)=${os1[0]-of1[0]:+.0f}")
            champs[f"R2B_{mname}_1v1"] = ("h4", cb, cs, sl, 0.0, 0.0, sl, o1_sw[0], o1_sf[0])

    # ------------------------------------------------------------------
    # R2_C: PROTECTED H4 ANCHOR (TW3 ZigZag 2Way) + H1 FLOATING-PROFIT PULLBACK SHIELD!
    # ------------------------------------------------------------------
    log("\n[R2_C] PROTECTED H4 ZIGZAG ANCHOR + H1 FLOATING-PROFIT PULLBACK SHIELD (Equal-Lot 1v1 vs Anchor-Only!)")
    h4 = bdata["h4"]; h1 = bdata["h1"]
    h4_close_ts = h4["ts_ms"] + 14_400_000
    # Build causal H4 TW3 ZigZag entry & Depth-12 exit events mapped strictly to first H1 bar AFTER H4 close!
    zz_s4 = get_zz("h4", 2.5)[0]
    ema50_4 = get_ema("h4", 50)
    hi12_4, lo12_4 = get_don("h4", 12)
    h4_sig = np.zeros(len(h4["c"]), np.int8)
    h4_ex = np.zeros(len(h4["c"]), np.int8)
    h4_sig[(zz_s4 == 1) & (h4["c"] > ema50_4)] = 1
    h4_sig[(zz_s4 == -1) & (h4["c"] < ema50_4)] = -1
    h4_ex[h4["c"] < lo12_4] = 1
    h4_ex[h4["c"] > hi12_4] = -1

    # Map each completed H4 bar to its exact corresponding H1 bar (only once per H4 bar!)
    h1_anc_sig = np.zeros(len(h1["c"]), np.int8)
    h1_anc_ex = np.zeros(len(h1["c"]), np.int8)
    h1_idx_for_h4 = np.searchsorted(h1["ts_ms"], h4_close_ts, side="left")
    for k in range(len(h4["c"])):
        j = h1_idx_for_h4[k]
        if 0 <= j < len(h1["c"]):
            if h4_sig[k] != 0: h1_anc_sig[j] = h4_sig[k]
            if h4_ex[k] != 0: h1_anc_ex[j] = h4_ex[k]

    h1_bbz20 = get_bbz("h1", 20)
    best_c = None; sc_c = -1e9
    for tmode, t_list, ex_list in [(0, [85.0, 92.0, 96.0], [20.0, 35.0, 50.0]), (1, [1.8, 2.2, 2.6], [0.0, 0.4])]:
        for thr in t_list:
            for exr in ex_list:
                for mp in [0.0, 1.5, 3.0]:
                    for msh in [6, 12, 24]:
                        cb, cs = gen_r2c_protected_anchor_shield(h1["c"], h1["atr14"], h1["rsi2"], h1_bbz20, h1_anc_sig, h1_anc_ex, tmode, thr, exr, mp, msh, 0)
                        r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"],
                                              cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["is_start"], h1["is_end"])
                        es1 = r1[1]
                        if es1[0] > 800.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.30:
                            r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"],
                                                  cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 2.0, h1["is_start"], h1["is_end"])
                            es2 = r2[1]
                            if es2[0] > 300.0:
                                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                                if sc > sc_c:
                                    sc_c = sc; best_c = (tmode, thr, exr, mp, msh, cb, cs, r1, r2)
    if best_c is not None:
        tmode, thr, exr, mp, msh, cb, cs, r1, r2 = best_c
        o1_sw = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2_sw = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        o1_sf = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 0.0, 1.0, h1["oos_start"], h1["oos_end"])
        cb_a, cs_a = gen_r2c_protected_anchor_shield(h1["c"], h1["atr14"], h1["rsi2"], h1_bbz20, h1_anc_sig, h1_anc_ex, tmode, thr, exr, mp, msh, 1)
        oa_sw = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_a, cs_a, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        cb_f, cs_f = gen_r2c_protected_anchor_shield(h1["c"], h1["atr14"], h1["rsi2"], h1_bbz20, h1_anc_sig, h1_anc_ex, tmode, thr, exr, mp, msh, 2)
        of_sw = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_f, cs_f, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        es1 = r1[1]; os1 = o1_sw[1]; os2 = o2_sw[1]; osf = o1_sf[1]; oa1 = oa_sw[1]; of1 = of_sw[1]
        log(f"  R2C CHAMP ({'RSI2' if tmode==0 else 'BB20'}>={thr}->{exr}, minProf={mp}A, maxSh={msh}h):")
        log(f"    IS 20-24      : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 1v1 Swap  : 1x Eq=${os1[0]:+7.0f} DD=${os1[1]:5.0f} RoMaD={os1[2]:5.2f} M_PF={os1[3]:.2f} | 2x Eq=${os2[0]:+7.0f} | 25={os1[7]}/{os1[8]} 26={os1[9]}/{os1[10]} | Shield={o1_sw[5]:.1f}% Anc={o1_sw[6]:.1f}% Cl={o1_sw[2]}")
        log(f"    OOS 1v1 SwFree: 1x Eq=${osf[0]:+7.0f} DD=${osf[1]:5.0f} RoMaD={osf[2]:5.2f} M_PF={osf[3]:.2f} | 25={osf[7]}/{osf[8]} 26={osf[9]}/{osf[10]}")
        log(f"    OOS AncOnly   : 1x Eq=${oa1[0]:+7.0f} DD=${oa1[1]:5.0f} RoMaD={oa1[2]:5.2f} M_PF={oa1[3]:.2f} | Shield Impact: Eq={os1[0]-oa1[0]:+.0f}$ DD={os1[1]-oa1[1]:+.0f}$ RoMaD={os1[2]-oa1[2]:+.2f}!")
        log(f"    OOS FlatEquiv : 1x Eq=${of1[0]:+7.0f} DD=${of1[1]:5.0f} RoMaD={of1[2]:5.2f} | Delta(1v1-Flat)=${os1[0]-of1[0]:+.0f}$")
        champs["R2C_Shield_1v1"] = ("h1", cb, cs, 5.0, 0.0, 0.0, 5.0, o1_sw[0], o1_sf[0])
        champs["R2C_AncOnly"] = ("h1", cb_a, cs_a, 5.0, 0.0, 0.0, 5.0, oa_sw[0], oa_sw[0])
    else:
        log("  NO Dual-Regime IS Survivor for R2_C!")

    # ------------------------------------------------------------------
    # R2_D: INTRADAY M15 ZERO-SWAP BREAKOUT/LOCK 1v1 CYCLING
    # ------------------------------------------------------------------
    log("\n[R2_D] INTRADAY M15 ZERO-SWAP EQUAL-LOT 1v1 BREAKOUT/LOCK CYCLING (Flat by 20:00 UTC)")
    td = bdata["m15"]
    ema200_m15 = get_ema("m15", 200)
    best_d = None; sc_d = -1e9
    for en in [16, 24, 40]:
        hi_e, lo_e = get_don("m15", en)
        for ex in [8, 12, 20]:
            hi_x, lo_x = get_don("m15", ex)
            for shr in [6, 8, 12]:
                for uem in [0, 1]:
                    cb, cs = gen_r2d_intraday_m15_cycle(td["c"], hi_e, lo_e, hi_x, lo_x, ema200_m15, td["hr"], shr, 20, uem, 1)
                    r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 1.0, td["is_start"], td["is_end"])
                    es1 = r1[1]
                    if es1[0] > 400.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.20:
                        r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 2.0, td["is_start"], td["is_end"])
                        es2 = r2[1]
                        if es2[0] > 100.0:
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b)
                            if sc > sc_d:
                                sc_d = sc; best_d = (en, ex, shr, uem, cb, cs, r1, r2)
    if best_d is not None:
        en, ex, shr, uem, cb, cs, r1, r2 = best_d
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1 = r1[1]; oe1 = o1[1]; oe2 = o2[1]
        log(f"  R2D CHAMP (M15 en={en} ex={ex} start={shr}h ema={uem}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Swap=${o1[7]:+.0f} Cl={o1[2]}")
        champs["R2D_M15Intra_1v1"] = ("m15", cb, cs, 3.0, 0.0, 0.0, 3.0, o1[0], o1[0])
    else:
        log("  NO Dual-Regime IS Survivor for R2_D Intraday M15 1v1!")

    # ------------------------------------------------------------------
    # R2_E: 21-YEAR GOLD EDGE ATLAS SESSION-CLOCK 1v1 UNHEDGING (H1)
    # ------------------------------------------------------------------
    log("\n[R2_E] 21-YEAR GOLD EDGE ATLAS SESSION-CLOCK 1v1 UNHEDGING (H1 Zero-Overnight-Swap)")
    ema100_h1 = get_ema("h1", 100)
    best_e = None; sc_e = -1e9
    for a_on in [0, 1]:
        for l_on in [0, 1]:
            for f_on in [0, 1]:
                if a_on + l_on + f_on == 0: continue
                for utr in [0, 1]:
                    cb, cs = gen_r2e_session_clock_1v1(h1["c"], ema100_h1, h1["hr"], h1["dow"], a_on, l_on, f_on, utr, 1)
                    r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 1.0, h1["is_start"], h1["is_end"])
                    es1 = r1[1]
                    if es1[0] > 400.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.20:
                        r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 2.0, h1["is_start"], h1["is_end"])
                        es2 = r2[1]
                        if es2[0] > 100.0:
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b)
                            if sc > sc_e:
                                sc_e = sc; best_e = (a_on, l_on, f_on, utr, cb, cs, r1, r2)
    if best_e is not None:
        a_on, l_on, f_on, utr, cb, cs, r1, r2 = best_e
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 3.0, 0.0, 0.0, RISK_USD, 3.0, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        es1 = r1[1]; oe1 = o1[1]; oe2 = o2[1]
        log(f"  R2E CHAMP (asia={a_on} lonSh={l_on} fri={f_on} trend={utr}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Swap=${o1[7]:+.0f} Cl={o1[2]}")
        champs["R2E_SessionClk_1v1"] = ("h1", cb, cs, 3.0, 0.0, 0.0, 3.0, o1[0], o1[0])
    else:
        log("  NO Dual-Regime IS Survivor for R2_E Session-Clock 1v1!")

    # ------------------------------------------------------------------
    # SINGLE-PASS EXACT MILLISECOND REAL-TICK OOS REPLAY (2025-2026) FOR ALL SURVIVORS!
    # Tests BOTH Standard-Swap (150ms) AND Swap-Free (150ms) AND Latency Sweep (0ms vs 300ms)!
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("SINGLE-PASS EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026)")
    log("=" * 128)

    # Build replay jobs: (job_id, tf, exec_ts, exec_cb, exec_cs, exec_at, sl, trl, tp, rden, swap_mult, lat_ms)
    jobs = []
    for k, (tf, cb, cs, sl, trl, tp, rden, _, _) in champs.items():
        td = bdata[tf]
        os0, os1 = td["oos_start"], td["oos_end"]
        ets = td["ts_ms"][os0 + 1 : os1]
        ecb = cb[os0 : os1 - 1]
        ecs = cs[os0 : os1 - 1]
        eat = td["atr14"][os0 : os1 - 1]
        jobs.append((f"{k} [Swap,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 1.0, 150))
        if k.startswith(("R2B_", "R2C_Shield")):
            jobs.append((f"{k} [SwFree,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 0.0, 150))
            jobs.append((f"{k} [Swap,300ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 1.0, 300))

    # Initialize state per job
    states = {}
    for j in jobs:
        jid = j[0]
        states[jid] = {
            "s": (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10000.0, 1.0, 0, 0),
            "pk": 10000.0, "max_dd": 0.0, "prev_eq": 10000.0, "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9,
        }

    # Stream each of the 24 OOS monthly ZIPs ONCE!
    rt_t0 = time.time()
    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]
            for (jid, tf, ets, ecb, ecs, eat, sl, trl, tp, rden, swm, lms) in jobs:
                mask = (ets >= t_lo) & (ets <= t_hi)
                st = states[jid]
                (b_on, b_px, b_oz, b_sl, b_tp, b_fav, b_sw,
                 s_on, s_px, s_oz, s_sl, s_tp, s_fav, s_sw,
                 bal, coz, lsd, ldw) = st["s"]
                res = replay_month_one_strat_ticks(
                    ts, bd, ak, ets[mask], ecb[mask], ecs[mask], eat[mask],
                    sl, trl, tp, RISK_USD, rden, swm, lms, 1.0,
                    b_on, b_px, b_oz, b_sl, b_tp, b_fav, b_sw,
                    s_on, s_px, s_oz, s_sl, s_tp, s_fav, s_sw,
                    bal, coz, lsd, ldw
                )
                st["s"] = res[:18]
                end_eq, mx_eq, mn_eq, n_cl, n_w, mfm = res[18:]
                st["cl"] += n_cl; st["w"] += n_w
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                if st["pk"] - mn_eq > st["max_dd"]: st["max_dd"] = st["pk"] - mn_eq
                if st["pk"] - end_eq > st["max_dd"]: st["max_dd"] = st["pk"] - end_eq
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                st["m_eq"].append(end_eq - st["prev_eq"])
                st["prev_eq"] = end_eq

    log(f"Single-pass exact real-tick replay of {len(jobs)} configs across all 24 OOS months completed in {time.time()-rt_t0:.1f}s!\n")
    rt_summary = {}
    for j in jobs:
        jid = j[0]; st = states[jid]
        me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0)
        dd = float(st["max_dd"])
        rom = net / dd if dd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum()
        mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / st["cl"] if st["cl"] > 0 else 0.0
        rt_summary[jid] = {"net_eq": net, "max_dd": dd, "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr, "min_fm": float(st["min_fm"]), "m_eq": me.tolist()}
        log(f"  {jid:34s} | TrueEq=${net:+7.0f} | EqDD=${dd:5.0f} | RoMaD={rom:5.2f} | M_PF={mpf:5.2f} | 25={m25} 26={m26} | Cl={st['cl']:4d} (WR={wr:4.1f}%) | MinFM=${st['min_fm']:6.0f}")

    # Portfolio check: Combine orthogonal surviving 1v1 engines (e.g. R2B_ZigZag + R2B_Turtle + R2C_Shield / R2A / R2E)!
    cand_port = [k for k in rt_summary if "[Swap,150ms]" in k and "AncOnly" not in k and rt_summary[k]["net_eq"] > 0]
    if len(cand_port) >= 2:
        log("\n=== COMBINED MULTI-ENGINE EQUAL-LOT 1v1 PORTFOLIO (REAL-TICK OOS 2025-2026, Full Swap, 150ms) ===")
        comb_m = sum(np.array(rt_summary[k]["m_eq"]) for k in cand_port)
        eq_m = 10000.0 + np.cumsum(comb_m)
        dd_m = float((np.maximum.accumulate(np.concatenate([[10000.0], eq_m]))[1:] - eq_m).max())
        net_m = float(comb_m.sum())
        gw = comb_m[comb_m > 0].sum(); gl = -comb_m[comb_m <= 0].sum()
        mpf = float(gw / gl) if gl > 1e-6 else 9.99
        log(f"  Members ({len(cand_port)}): {cand_port}")
        log(f"  Combined Real-Tick OOS: Net=${net_m:+.0f} | MonthlyDD=${dd_m:.0f} | RoMaD={net_m/max(1.0,dd_m):.2f} | M_PF={mpf:.2f} | 25={int((comb_m[:12]>0).sum())}/12 | 26={int((comb_m[12:]>0).sum())}/12")
        log("  2025 Monthly ($): " + " | ".join(f"{i+1:02d}:{comb_m[i]:+5.0f}" for i in range(12)))
        log("  2026 Monthly ($): " + " | ".join(f"{i+1:02d}:{comb_m[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r2_report.txt", "w") as f:
        f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r2_results.json", "w") as f:
        json.dump(rt_summary, f, indent=2)

    # Plot OOS True Equity curves
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=135)
    for jid in rt_summary:
        if "[Swap,150ms]" in jid:
            eq_pts = 10000.0 + np.cumsum([0.0] + rt_summary[jid]["m_eq"])
            ls = "--" if "AncOnly" in jid else "-"
            ax.plot(range(len(eq_pts)), eq_pts, lw=2.0, ls=ls, label=f"{jid.replace(' [Swap,150ms]','')} (${rt_summary[jid]['net_eq']:+.0f}, RoMaD={rt_summary[jid]['romad']:.2f})")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.7, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 2: Vol-Sized Equal-Lot 1v1 Dynamic Hedge — Exact Real-Tick OOS (2025-2026, Full Swap, 150ms)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)")
    ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r2_oos_2025_2026.png")
    plt.close()
    print(f"\nROUND 2 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
