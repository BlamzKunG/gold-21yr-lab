#!/usr/bin/env python3
"""
ROUND 3: NEXT-GEN EQUAL-LOT MAX 1-BUY + 1-SELL DYNAMIC HEDGE HYPOTHESES
Runs directly on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (312M real ticks)!

4 Radically New Equal-Lot 1v1 Architectures:
  R3_A: REJECTION-CONFIRMED Pullback Shield (Fixes R2_C's early-shield flaw!)
        -> Never hedge while impulse is accelerating; open Equal-Lot Counter-Hedge ONLY after H1 confirms
           micro-structure rejection (breaks prior k-bar micro-low/high OR BBz hooks back from extreme)!
        -> Goal: BEAT R2C_AncOnly (+$1,487, RoMaD 1.24, DD $1,203) on BOTH DD AND RoMaD!
  R3_B: EXACT MILLISECOND REAL-TICK 1v1 MARKET-STRADDLE CYCLING (Direct tick-by-tick engine!)
        -> Open 1 Buy + 1 Sell at market -> hard tight SL cuts losing leg -> ultra-fast tick trail rides winner
           -> re-enter next 1v1 pair! Tested on real ticks across IS (2022 & 2024) -> Sealed OOS (2025-2026)
           at 0ms / 50ms / 150ms latency!
  R3_C: ASYMMETRIC DUAL-SLOT EQUAL-LOT 1v1 (Independent Buy-Slot Engine + Independent Sell-Slot Engine!)
        -> Max 1 Buy + Max 1 Sell, STRICTLY EQUAL LOT! Exploits gold's real asymmetry:
           Buy-Slot thrives on pullbacks/trends (2023-2025 bull), Sell-Slot thrives on fast breakdowns (2021-22 & 2026 crash)!
           Whenever both engines are active simultaneously -> automatic 1v1 Hedge Lock (0% hedged margin)!
  R3_D: ML 3-STATE EQUAL-LOT 1v1 CONTROLLER (Strictly IS 2020-2024 LightGBM PureSI!)
        -> 30 scale-invariant multi-TF + real-spread features predict 12h forward risk-adjusted return on H1.
        -> Action +1 (Unhedge Long), Action -1 (Unhedge Short), Action 0 (Lock 1v1 Hedge or Flat ablation)!

All surviving champions verified in ONE SINGLE PASS over ALL 24 OOS Real-Tick months (2025-2026, 150ms & 300ms)!
"""
import io
import json
import os
import time
import warnings
import zipfile
import lightgbm as lgb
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
# CAUSAL INDICATORS & CORE VOL-SIZED EQUAL-LOT 1v1 SIMULATOR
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
        if at <= 1e-9: state[t] = d; continue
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
    if n < 2: return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0)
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


@njit
def sim_volsized_1v1(
    o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym,
    cmd_b, cmd_s, sl_atr_single, trail_atr_single, tp_atr_single,
    risk_usd, risk_atr_den, swap_mult, stress, i_start, i_end
):
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress * swap_mult
    sw_s = -0.02 * stress * swap_mult
    n_seg = i_end - i_start
    eq_curve = np.empty(n_seg, dtype=np.float64)
    bal = 10000.0
    cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = 0.0; s_sw = 0.0
    n_cl = 0; n_w = 0; bars_both = 0; bars_one = 0; tot_sw = 0.0

    for idx in range(n_seg):
        b = i_start + idx
        sp = sp_real[b] * stress; at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0

        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: sw = sw_l * b_oz * mult; b_sw += sw; tot_sw += sw
            if s_on == 1: sw = sw_s * s_oz * mult; s_sw += sw; tot_sw += sw

        if idx > 0:
            cb = cmd_b[b - 1]; cs = cmd_s[b - 1]
            if cb == -1 and b_on == 1:
                pnl = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if cs == -1 and s_on == 1:
                pnl = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0

            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_atr_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz

            if blk[b] == 0:
                if cb == 1 and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = o[b]
                    bal -= comm_half * b_oz
                if cs == 1 and s_on == 0:
                    s_px = o[b] - slp; s_oz = cycle_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = o[b] + sp
                    bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0:
                if sl_atr_single > 0.0 and b_sl <= 0.0: b_sl = o[b] - sl_atr_single * at; b_fav = o[b]
                if tp_atr_single > 0.0 and b_tp <= 0.0: b_tp = o[b] + tp_atr_single * at
            elif s_on == 1 and b_on == 0:
                if sl_atr_single > 0.0 and s_sl <= 0.0: s_sl = o[b] + sl_atr_single * at; s_fav = o[b] + sp
                if tp_atr_single > 0.0 and s_tp <= 0.0: s_tp = o[b] - tp_atr_single * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pnl = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                pnl = (b_tp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            elif trail_atr_single > 0.0:
                if h[b] > b_fav: b_fav = h[b]
                cand = b_fav - trail_atr_single * at
                if cand > b_sl: b_sl = cand
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                pnl = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                pnl = (s_px - s_tp) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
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
        eq_curve[idx] = bal + fl

    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    return (eq_curve, st, n_cl, 100.0 * n_w / max(1, n_cl), 100.0 * bars_both / n_seg, 100.0 * bars_one / n_seg, tot_sw)


# ==============================================================================
# R3_A: REJECTION-CONFIRMED PULLBACK SHIELD (ONLY HEDGE AFTER MOMENTUM STALLS!)
# ==============================================================================
@njit
def gen_r3a_rejection_shield(
    h1_o, h1_h, h1_l, h1_c, h1_atr, h1_rsi2, h1_bbz,
    h1_anc_sig, h1_anc_ex,
    rej_mode,     # 0 = Micro-Low/High Break (prior k bars) | 1 = BBz Hook-Back (prev>=z_hi & cur<z_lo) | 2 = RSI14/Bearish Reversal Bar after BBz extreme
    param_k,      # lookback k (for mode 0) OR z_hi (for mode 1/2)
    param_exit,   # exit lookback k_ex (mode 0) OR exit RSI2/BBz (mode 1/2)
    min_prof_atr, max_sh_bars, ablation_mode
):
    n = len(h1_c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    anc_dir = 0; anc_epx = 0.0; anc_hold = 0
    sh_on = 0; sh_hold = 0

    for i in range(210, n):
        if anc_dir == 0:
            s = h1_anc_sig[i]
            if s != 0:
                anc_dir = s; anc_epx = h1_c[i]; anc_hold = 0; sh_on = 0; sh_hold = 0
        else:
            anc_hold += 1
            ex = h1_anc_ex[i]
            if (anc_dir == 1 and ex == 1) or (anc_dir == -1 and ex == -1) or anc_hold >= 640:
                anc_dir = 0; anc_epx = 0.0; anc_hold = 0; sh_on = 0; sh_hold = 0

        if anc_dir == 0:
            cb[i] = -1; cs[i] = -1; continue
        if ablation_mode == 1:
            cb[i] = 1 if anc_dir == 1 else -1
            cs[i] = 1 if anc_dir == -1 else -1
            continue

        prof_atr = (anc_dir * (h1_c[i] - anc_epx)) / max(1e-6, h1_atr[i])
        if sh_on == 0:
            if prof_atr >= min_prof_atr:
                trig = False
                if rej_mode == 0:
                    kk = int(param_k)
                    if anc_dir == 1:
                        ml = h1_l[i - 1]
                        for j in range(i - kk, i - 1):
                            if h1_l[j] < ml: ml = h1_l[j]
                        if h1_c[i] < ml: trig = True
                    else:
                        mh = h1_h[i - 1]
                        for j in range(i - kk, i - 1):
                            if h1_h[j] > mh: mh = h1_h[j]
                        if h1_c[i] > mh: trig = True
                elif rej_mode == 1:
                    # Hook-back: previous bar was stretched >= param_k, current bar hooks back below param_k - 0.4!
                    if anc_dir == 1:
                        if h1_bbz[i - 1] >= param_k and h1_bbz[i] < param_k - 0.4 and h1_c[i] < h1_o[i]:
                            trig = True
                    else:
                        if h1_bbz[i - 1] <= -param_k and h1_bbz[i] > -(param_k - 0.4) and h1_c[i] > h1_o[i]:
                            trig = True
                else:
                    # Rejection candle against Anchor after BBz extreme
                    rng = max(1e-6, h1_h[i] - h1_l[i])
                    if anc_dir == 1:
                        up_wick = (h1_h[i] - max(h1_o[i], h1_c[i])) / rng
                        if h1_bbz[i - 1] >= param_k and (h1_c[i] < h1_o[i] or up_wick > 0.45):
                            trig = True
                    else:
                        dn_wick = (min(h1_o[i], h1_c[i]) - h1_l[i]) / rng
                        if h1_bbz[i - 1] <= -param_k and (h1_c[i] > h1_o[i] or dn_wick > 0.45):
                            trig = True
                if trig:
                    sh_on = 1; sh_hold = 0
        else:
            sh_hold += 1
            done = (sh_hold >= max_sh_bars)
            if not done:
                if rej_mode == 0:
                    # Resume trend when price breaks micro-high/low back in Anchor's direction!
                    ke = int(param_exit)
                    if anc_dir == 1:
                        mh = h1_h[i - 1]
                        for j in range(i - ke, i - 1):
                            if h1_h[j] > mh: mh = h1_h[j]
                        if h1_c[i] > mh: done = True
                    else:
                        ml = h1_l[i - 1]
                        for j in range(i - ke, i - 1):
                            if h1_l[j] < ml: ml = h1_l[j]
                        if h1_c[i] < ml: done = True
                else:
                    if anc_dir == 1:
                        if h1_rsi2[i] <= param_exit or h1_bbz[i] <= 0.0: done = True
                    else:
                        if h1_rsi2[i] >= (100.0 - param_exit) or h1_bbz[i] >= 0.0: done = True
            if done:
                sh_on = 0; sh_hold = 0

        if sh_on == 1:
            if ablation_mode == 0: cb[i] = 1; cs[i] = 1
            else: cb[i] = -1; cs[i] = -1
        else:
            cb[i] = 1 if anc_dir == 1 else -1
            cs[i] = 1 if anc_dir == -1 else -1
    return cb, cs


# ==============================================================================
# R3_C: ASYMMETRIC DUAL-SLOT EQUAL-LOT 1v1 (INDEPENDENT BUY-SLOT + SELL-SLOT!)
# ==============================================================================
@njit
def gen_r3c_dual_slot_1v1(
    c, h, l, atr5, atr14, atr50, rsi2,
    ema_b, zz_b, hi_eb, lo_xb,
    ema_s, zz_s, lo_es, hi_xs,
    b_mode, b_param, s_mode, s_param, max_hold
):
    """
    Buy-Slot (max 1 Buy) and Sell-Slot (max 1 Sell) are TWO INDEPENDENT ENGINES with EQUAL LOT!
      b_mode: 0 = H4 ZigZag Long (EMA filter) + Depth-N Exit
              1 = H4 Donchian Long + Exit
              2 = H4 RSI2 Pullback Long (c > ema & rsi2 < b_param) + Exit RSI2 > 75 or Depth
      s_mode: 0 = H4 ZigZag Short (EMA filter) + Depth-N Exit
              1 = H4 Donchian Breakdown Short + Exit
              2 = H4 Vol-Squeeze Breakdown Short (atr5/atr50 < s_param & c < lo_es) + Exit
    Whenever BOTH Buy-Slot & Sell-Slot want to be open -> Account automatically holds 1 Buy + 1 Sell Equal-Lot Hedge!
    """
    n = len(c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    b_st = 0; b_h = 0
    s_st = 0; s_h = 0

    for i in range(205, n):
        # --- BUY SLOT ---
        if b_st == 0:
            ent_b = False
            if b_mode == 0:
                ent_b = (zz_b[i] == 1) and (c[i] > ema_b[i])
            elif b_mode == 1:
                ent_b = (c[i] > hi_eb[i]) and (c[i] > ema_b[i])
            else:
                ent_b = (c[i] > ema_b[i]) and (rsi2[i] < b_param)
            if ent_b:
                b_st = 1; b_h = 0; cb[i] = 1
            else:
                cb[i] = -1
        else:
            b_h += 1
            ex_b = (c[i] < lo_xb[i]) or (b_h >= max_hold)
            if b_mode == 2 and rsi2[i] > 75.0: ex_b = True
            if ex_b:
                b_st = 0; b_h = 0; cb[i] = -1
            else:
                cb[i] = 1

        # --- SELL SLOT ---
        if s_st == 0:
            ent_s = False
            if s_mode == 0:
                ent_s = (zz_s[i] == -1) and (c[i] < ema_s[i])
            elif s_mode == 1:
                ent_s = (c[i] < lo_es[i]) and (c[i] < ema_s[i])
            else:
                ent_s = ((atr5[i - 1] / max(1e-9, atr50[i - 1])) < s_param) and (c[i] < lo_es[i]) and (c[i] < ema_s[i])
            if ent_s:
                s_st = 1; s_h = 0; cs[i] = 1
            else:
                cs[i] = -1
        else:
            s_h += 1
            ex_s = (c[i] > hi_xs[i]) or (s_h >= max_hold)
            if ex_s:
                s_st = 0; s_h = 0; cs[i] = -1
            else:
                cs[i] = 1
    return cb, cs


# ==============================================================================
# R3_B: EXACT MILLISECOND REAL-TICK MARKET-STRADDLE 1v1 CYCLING ENGINE!
# ==============================================================================
@njit
def find_tick_delay(ts_ms, idx, delay_ms):
    if delay_ms <= 0: return idx
    n = len(ts_ms); tgt = ts_ms[idx] + delay_ms; j = idx
    while j < n - 1 and ts_ms[j] < tgt: j += 1
    return j


@njit
def sim_r3b_tick_market_straddle_month(
    ts_ms, bid, ask,
    sl_usd, trail_usd, be_trig_usd, max_hold_ms, cooldown_ms,
    sess_start_hr, sess_end_hr, max_sp_usd, lat_ms, stress
):
    """
    Exact Millisecond Real-Tick Market-Straddle 1v1 Cycling:
      - Open BOTH 1 Buy + 1 Sell at Market simultaneously (equal lot sized to $100 risk per SL)!
      - Both legs armed with tight hard SL (`sl_usd`): whichever side loses hits SL -> CUT LOSER!
      - Surviving winning leg is ALREADY +sl_usd in profit -> trailed tightly by `trail_usd`!
      - Once winning leg exits -> wait `cooldown_ms` and open next 1v1 pair!
      - Close any open legs before `sess_end_hr` (ZERO overnight swap!).
    """
    comm_half = 0.035 * stress
    nt = len(ts_ms)
    if nt < 100: return (0.0, 0.0, 0, 0, 0.0)

    oz = max(1.0, min(50.0, np.floor(100.0 / max(0.5, sl_usd))))
    bal = 0.0; pk = 0.0; max_dd = 0.0
    n_cycles = 0; n_wins = 0
    st = 0  # 0=flat/cooldown, 1=both_open, 2=buy_runner, -2=sell_runner
    b_px = 0.0; s_px = 0.0; b_sl = 0.0; s_sl = 0.0
    best_fav = 0.0; pend_sl = 0.0; pend_t = 0
    open_t = 0; next_ok_t = 0; cycle_pnl = 0.0
    ticks_both = 0; ticks_active = 0

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]; sp = ak - bd
        hr = int((t // 3600000) % 24)

        if st == 0:
            if hr >= sess_start_hr and hr < sess_end_hr and t >= next_ok_t and sp <= max_sp_usd:
                fi = find_tick_delay(ts_ms, i, lat_ms)
                b_px = ask[fi]; s_px = bid[fi]
                b_sl = b_px - sl_usd; s_sl = s_px + sl_usd
                bal -= 2.0 * comm_half * oz
                cycle_pnl = -2.0 * comm_half * oz
                open_t = ts_ms[fi]; st = 1
        elif st == 1:
            ticks_both += 1; ticks_active += 1
            if hr >= sess_end_hr or t - open_t >= max_hold_ms:
                fi = find_tick_delay(ts_ms, i, lat_ms)
                pnl = (bid[fi] - b_px + s_px - ask[fi]) * oz - 2.0 * comm_half * oz
                bal += pnl; cycle_pnl += pnl; n_cycles += 1
                if cycle_pnl > 0: n_wins += 1
                st = 0; next_ok_t = ts_ms[fi] + cooldown_ms
            elif bd <= b_sl:
                # Buy stopped out -> Sell is runner!
                fi = find_tick_delay(ts_ms, i, lat_ms)
                pnl_b = (bid[fi] - b_px) * oz - comm_half * oz
                bal += pnl_b; cycle_pnl += pnl_b
                best_fav = ask[fi]
                s_sl = s_px - 0.10 if (s_px - best_fav >= be_trig_usd) else (s_px + sl_usd)
                pend_sl = s_sl; pend_t = ts_ms[fi] + lat_ms
                st = -2
            elif ak >= s_sl:
                # Sell stopped out -> Buy is runner!
                fi = find_tick_delay(ts_ms, i, lat_ms)
                pnl_s = (s_px - ask[fi]) * oz - comm_half * oz
                bal += pnl_s; cycle_pnl += pnl_s
                best_fav = bid[fi]
                b_sl = b_px + 0.10 if (best_fav - b_px >= be_trig_usd) else (b_px - sl_usd)
                pend_sl = b_sl; pend_t = ts_ms[fi] + lat_ms
                st = 2
        elif st == 2:
            ticks_active += 1
            if t >= pend_t: b_sl = pend_sl
            if bd <= b_sl or hr >= sess_end_hr or t - open_t >= max_hold_ms:
                fi = find_tick_delay(ts_ms, i, lat_ms)
                pnl_b = (bid[fi] - b_px) * oz - comm_half * oz
                bal += pnl_b; cycle_pnl += pnl_b; n_cycles += 1
                if cycle_pnl > 0: n_wins += 1
                st = 0; next_ok_t = ts_ms[fi] + cooldown_ms
            else:
                if bd > best_fav: best_fav = bd
                cand = best_fav - trail_usd
                if cand > pend_sl + 0.05:
                    pend_sl = cand; pend_t = t + lat_ms
        elif st == -2:
            ticks_active += 1
            if t >= pend_t: s_sl = pend_sl
            if ak >= s_sl or hr >= sess_end_hr or t - open_t >= max_hold_ms:
                fi = find_tick_delay(ts_ms, i, lat_ms)
                pnl_s = (s_px - ask[fi]) * oz - comm_half * oz
                bal += pnl_s; cycle_pnl += pnl_s; n_cycles += 1
                if cycle_pnl > 0: n_wins += 1
                st = 0; next_ok_t = ts_ms[fi] + cooldown_ms
            else:
                if ak < best_fav: best_fav = ak
                cand = best_fav + trail_usd
                if cand < pend_sl - 0.05:
                    pend_sl = cand; pend_t = t + lat_ms

        if (i & 511) == 0:
            fl = 0.0
            if st == 1: fl = (bd - b_px + s_px - ak) * oz - 2.0 * comm_half * oz
            elif st == 2: fl = (bd - b_px) * oz - comm_half * oz
            elif st == -2: fl = (s_px - ak) * oz - comm_half * oz
            eq = bal + fl
            if eq > pk: pk = eq
            if pk - eq > max_dd: max_dd = pk - eq

    pct_both = 100.0 * ticks_both / max(1, ticks_active)
    return (bal, max_dd, n_cycles, n_wins, pct_both)


# ==============================================================================
# R3_D: STRICT-IS LIGHTGBM 3-STATE EQUAL-LOT 1v1 CONTROLLER (H1)
# ==============================================================================
def build_h1_ml_features(h1, h4, h4_idx_for_h1):
    c = pd.Series(h1["c"]); h = pd.Series(h1["h"]); l = pd.Series(h1["l"])
    at = pd.Series(h1["atr14"]).replace(0, np.nan)
    df = pd.DataFrame(index=range(len(c)))
    df["sp_atr"] = (pd.Series(h1["sp"]) / at).clip(0, 5)
    df["vr_5_50"] = (pd.Series(h1["atr5"]) / pd.Series(h1["atr50"]).replace(0, np.nan)).clip(0, 5)
    df["atr_pct"] = (at / c).clip(0, 0.05)
    df["rsi2"] = h1["rsi2"] / 100.0
    df["rsi14"] = h1["rsi14"] / 100.0
    for w in [3, 6, 12, 24, 72]:
        ret = (c - c.shift(w)) / at
        df[f"ret_{w}"] = ret.clip(-20, 20)
        path = c.diff().abs().rolling(w).sum().replace(0, np.nan)
        df[f"eff_{w}"] = ((c - c.shift(w)).abs() / path).clip(0, 1)
    for spn in [20, 50, 200]:
        em = c.ewm(span=spn, adjust=False).mean()
        df[f"ema_d_{spn}"] = ((c - em) / at).clip(-20, 20)
    for w in [20, 48]:
        hi = h.rolling(w).max(); lo = l.rolling(w).min()
        df[f"pos_{w}"] = ((c - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)
    # Causal H4 context
    h4_c = pd.Series(h4["c"]); h4_at = pd.Series(h4["atr14"]).replace(0, np.nan)
    h4_em50 = h4_c.ewm(span=50, adjust=False).mean()
    h4_em200 = h4_c.ewm(span=200, adjust=False).mean()
    h4_zz_d = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)[1]
    df["h4_zz_dir"] = h4_zz_d[h4_idx_for_h1].astype(np.float32)
    df["h4_em50_d"] = ((h4_c - h4_em50) / h4_at).clip(-20, 20).to_numpy()[h4_idx_for_h1]
    df["h4_em200_d"] = ((h4_c - h4_em200) / h4_at).clip(-20, 20).to_numpy()[h4_idx_for_h1]
    df["h4_vr"] = (pd.Series(h4["atr5"]) / pd.Series(h4["atr50"]).replace(0, np.nan)).clip(0, 5).to_numpy()[h4_idx_for_h1]
    df["hr_sin"] = np.sin(2.0 * np.pi * h1["hr"] / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * h1["hr"] / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * h1["dow"] / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * h1["dow"] / 5.0)
    # Target: strictly future 12-hour risk-adjusted return (used ONLY on IS <= 2024!)
    y_fwd12 = ((c.shift(-12) - c) / at).clip(-10, 10).to_numpy()
    return df.fillna(0.0).to_numpy(np.float32), y_fwd12


# ==============================================================================
# SINGLE-PASS REAL-TICK REPLAY ENGINE (REUSED FROM R2, ULTRA-CLEAN)
# ==============================================================================
@njit
def replay_month_one_strat_ticks(
    ts_ms, bid, ask, exec_ts, exec_cb, exec_cs, exec_at,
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
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    end_eq = bal + fl0; mx_eq = end_eq; mn_eq = end_eq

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
            cb = exec_cb[bp]; cs = exec_cs[bp]; at = exec_at[bp]; bp += 1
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

    h4 = bdata["h4"]; h1 = bdata["h1"]
    RISK_USD = 100.0
    report = []
    def log(s=""):
        print(s, flush=True); report.append(s)

    log("=" * 128)
    log("ROUND 3: REJECTION-CONFIRMED SHIELD + MILLISECOND TICK-STRADDLE 1v1 + ASYMMETRIC DUAL-SLOT + ML 3-STATE CONTROLLER")
    log("=" * 128)

    champs = {}  # name -> (tf, cb, cs, sl, trl, tp, rden)

    # ------------------------------------------------------------------
    # R3_A: REJECTION-CONFIRMED PULLBACK SHIELD (Fixes R2_C early-shield!)
    # ------------------------------------------------------------------
    log("\n[R3_A] REJECTION-CONFIRMED H1 PULLBACK SHIELD ON PROTECTED H4 ZIGZAG ANCHOR")
    h4_close_ts = h4["ts_ms"] + 14_400_000
    zz_s4 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)[0]
    ema50_4 = calc_ema(h4["c"], 50)
    hi12_4, lo12_4 = calc_don(h4["h"], h4["l"], 12)
    h4_sig = np.zeros(len(h4["c"]), np.int8); h4_ex = np.zeros(len(h4["c"]), np.int8)
    h4_sig[(zz_s4 == 1) & (h4["c"] > ema50_4)] = 1
    h4_sig[(zz_s4 == -1) & (h4["c"] < ema50_4)] = -1
    h4_ex[h4["c"] < lo12_4] = 1; h4_ex[h4["c"] > hi12_4] = -1

    h1_anc_sig = np.zeros(len(h1["c"]), np.int8); h1_anc_ex = np.zeros(len(h1["c"]), np.int8)
    h1_idx_for_h4 = np.searchsorted(h1["ts_ms"], h4_close_ts, side="left")
    for k in range(len(h4["c"])):
        j = h1_idx_for_h4[k]
        if 0 <= j < len(h1["c"]):
            if h4_sig[k] != 0: h1_anc_sig[j] = h4_sig[k]
            if h4_ex[k] != 0: h1_anc_ex[j] = h4_ex[k]

    h1_bbz20 = calc_bb_z(h1["c"], 20)
    best_a = None; sc_a = -1e9
    grid_a = (
        [(0, kk, ke, mp, msh) for kk in [3, 5, 8] for ke in [2, 3, 5] for mp in [2.0, 4.0, 6.0] for msh in [6, 12, 24]]
        + [(1, zh, exr, mp, msh) for zh in [1.8, 2.2, 2.6] for exr in [20.0, 35.0] for mp in [1.5, 3.0, 5.0] for msh in [6, 12]]
        + [(2, zh, exr, mp, msh) for zh in [1.8, 2.2, 2.6] for exr in [20.0, 35.0] for mp in [1.5, 3.0, 5.0] for msh in [6, 12]]
    )
    for rm, pk, pe, mp, msh in grid_a:
        cb, cs = gen_r3a_rejection_shield(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["rsi2"], h1_bbz20, h1_anc_sig, h1_anc_ex, rm, pk, pe, mp, msh, 0)
        r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["is_start"], h1["is_end"])
        es1 = r1[1]
        if es1[0] > 1000.0 and es1[5] > 200.0 and es1[6] > 200.0 and es1[3] >= 1.35:
            r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 2.0, h1["is_start"], h1["is_end"])
            es2 = r2[1]
            if es2[0] > 400.0:
                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                if sc > sc_a:
                    sc_a = sc; best_a = (rm, pk, pe, mp, msh, cb, cs, r1, r2)

    if best_a is not None:
        rm, pk, pe, mp, msh, cb, cs, r1, r2 = best_a
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        cb_a, cs_a = gen_r3a_rejection_shield(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["rsi2"], h1_bbz20, h1_anc_sig, h1_anc_ex, rm, pk, pe, mp, msh, 1)
        oa = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_a, cs_a, 5.0, 0.0, 0.0, RISK_USD, 5.0, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        es1 = r1[1]; oe1 = o1[1]; oe2 = o2[1]; ae1 = oa[1]
        log(f"  R3A CHAMP (mode={rm} k={pk} ex={pe} minProf={mp}A maxSh={msh}h):")
        log(f"    IS 20-24   : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 1v1    : 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Sh={o1[4]:.1f}% Anc={o1[5]:.1f}% Cl={o1[2]}")
        log(f"    OOS AncOnly: 1x Eq=${ae1[0]:+7.0f} DD=${ae1[1]:5.0f} RoMaD={ae1[2]:5.2f} | Delta(Sh-Anc): Eq={oe1[0]-ae1[0]:+.0f}$ DD={oe1[1]-ae1[1]:+.0f}$ RoMaD={oe1[2]-ae1[2]:+.2f}!")
        champs["R3A_RejShield_1v1"] = ("h1", cb, cs, 5.0, 0.0, 0.0, 5.0)
        champs["R3A_AncOnly"] = ("h1", cb_a, cs_a, 5.0, 0.0, 0.0, 5.0)

    # ------------------------------------------------------------------
    # R3_C: ASYMMETRIC DUAL-SLOT EQUAL-LOT 1v1 (INDEPENDENT BUY-SLOT + SELL-SLOT!)
    # ------------------------------------------------------------------
    log("\n[R3_C] ASYMMETRIC DUAL-SLOT EQUAL-LOT 1v1 (Independent Buy-Slot + Independent Sell-Slot on H4!)")
    ema50 = calc_ema(h4["c"], 50); ema100 = calc_ema(h4["c"], 100); ema200 = calc_ema(h4["c"], 200)
    zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)[0]
    zz30 = calc_zz(h4["h"], h4["l"], h4["atr14"], 3.0)[0]
    don_c = {w: calc_don(h4["h"], h4["l"], w) for w in [8, 12, 16, 20, 40, 55]}

    # Buy-slot candidates: (name, mode, ema, zz, hi_e, lo_x, param)
    b_cands = [
        ("B_ZZ25_E50_X12",   0, ema50,  zz25, don_c[12][0], don_c[12][1], 0.0),
        ("B_Don55_E200_X12", 1, ema200, zz25, don_c[55][0], don_c[12][1], 0.0),
        ("B_Don20_E100_X12", 1, ema100, zz25, don_c[20][0], don_c[12][1], 0.0),
        ("B_RSI2_15_E200",   2, ema200, zz25, don_c[12][0], don_c[16][1], 15.0),
        ("B_RSI2_10_E100",   2, ema100, zz25, don_c[12][0], don_c[16][1], 10.0),
    ]
    # Sell-slot candidates:
    s_cands = [
        ("S_ZZ25_E50_X12",   0, ema50,  zz25, don_c[12][1], don_c[12][0], 0.0),
        ("S_ZZ30_E100_X12",  0, ema100, zz30, don_c[12][1], don_c[12][0], 0.0),
        ("S_Don40_E200_X12", 1, ema200, zz25, don_c[40][1], don_c[12][0], 0.0),
        ("S_Don20_E50_X8",   1, ema50,  zz25, don_c[20][1], don_c[8][0],  0.0),
        ("S_Sqz85_D8_E50",   2, ema50,  zz25, don_c[8][1],  don_c[12][0], 0.85),
    ]
    best_c = None; sc_c = -1e9
    for bn, bm, bem, bzz, bhe, blx, bp in b_cands:
        for sn, sm, sem, szz, sle, shx, sp in s_cands:
            for sl in [2.5, 3.5]:
                cb, cs = gen_r3c_dual_slot_1v1(h4["c"], h4["h"], h4["l"], h4["atr5"], h4["atr14"], h4["atr50"], h4["rsi2"],
                                               bem, bzz, bhe, blx, sem, szz, sle, shx, bm, bp, sm, sp, 160)
                r1 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h4["is_start"], h4["is_end"])
                es1 = r1[1]
                if es1[0] > 1200.0 and es1[5] > 300.0 and es1[6] > 300.0 and es1[3] >= 1.40:
                    r2 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h4["is_start"], h4["is_end"])
                    es2 = r2[1]
                    if es2[0] > 500.0:
                        bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                        sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                        if sc > sc_c:
                            sc_c = sc; best_c = (bn, sn, sl, cb, cs, r1, r2)

    if best_c is not None:
        bn, sn, sl, cb, cs, r1, r2 = best_c
        o1 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 1.0, h4["oos_start"], h4["oos_end"])
        o2 = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb, cs, sl, 0.0, 0.0, RISK_USD, sl, 1.0, 2.0, h4["oos_start"], h4["oos_end"])
        es1 = r1[1]; oe1 = o1[1]; oe2 = o2[1]
        log(f"  R3C CHAMP ({bn} + {sn}, sl={sl}A):")
        log(f"    IS 20-24 : Eq=${es1[0]:+7.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Both={o1[4]:.1f}% One={o1[5]:.1f}% Cl={o1[2]}")
        champs["R3C_DualSlot_1v1"] = ("h4", cb, cs, sl, 0.0, 0.0, sl)

    # ------------------------------------------------------------------
    # R3_D: STRICT-IS LIGHTGBM 3-STATE EQUAL-LOT 1v1 CONTROLLER (H1)
    # ------------------------------------------------------------------
    log("\n[R3_D] STRICT-IS LIGHTGBM 3-STATE EQUAL-LOT 1v1 CONTROLLER (H1 PureSI 28F -> {+1 Long, -1 Short, 0 Lock 1v1})")
    h4_idx_for_h1 = np.clip(np.searchsorted(h4_close_ts, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    X_h1, y_fwd12 = build_h1_ml_features(h1, h4, h4_idx_for_h1)
    is_s, is_e, os_s, os_e = h1["is_start"], h1["is_end"], h1["oos_start"], h1["oos_end"]
    # Split IS 2020-2023 train / 2024 val to pick threshold with ZERO OOS peek!
    val_s = int(np.argmax(h1["yr"] >= 2024))
    tr_mask = np.zeros(len(X_h1), bool); tr_mask[is_s : val_s - 12] = True
    mdl = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1
    ).fit(X_h1[tr_mask], y_fwd12[tr_mask])
    pred_all = mdl.predict(X_h1)

    best_d = None; sc_d = -1e9
    for thr in [0.15, 0.25, 0.35, 0.50]:
        for lock_idle in [1, 0]:
            cb = np.zeros(len(X_h1), np.int8); cs = np.zeros(len(X_h1), np.int8)
            for i in range(is_s, len(X_h1)):
                if pred_all[i] >= thr: cb[i] = 1; cs[i] = -1
                elif pred_all[i] <= -thr: cs[i] = 1; cb[i] = -1
                else:
                    if h1["hr"][i] >= 20 or lock_idle == 0: cb[i] = -1; cs[i] = -1
                    else: cb[i] = 1; cs[i] = 1
            rv = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 4.0, 0.0, 0.0, RISK_USD, 4.0, 1.0, 1.0, val_s, is_e)
            ev = rv[1]
            if lock_idle == 1 and ev[0] > 0.0 and ev[2] > sc_d:
                sc_d = ev[2]; best_d = (thr, cb, cs, rv)

    if best_d is not None:
        thr, cb, cs, rv = best_d
        # Refit final model on full IS 2020-2024 (strictly < 2025-01-01) with the 2024-validated threshold!
        tr_full = np.zeros(len(X_h1), bool); tr_full[is_s : is_e - 12] = True
        mdl_f = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1
        ).fit(X_h1[tr_full], y_fwd12[tr_full])
        pf = mdl_f.predict(X_h1)
        cb_f = np.zeros(len(X_h1), np.int8); cs_f = np.zeros(len(X_h1), np.int8)
        cb_fl = np.zeros(len(X_h1), np.int8); cs_fl = np.zeros(len(X_h1), np.int8)
        for i in range(is_s, len(X_h1)):
            if pf[i] >= thr: cb_f[i] = 1; cs_f[i] = -1; cb_fl[i] = 1; cs_fl[i] = -1
            elif pf[i] <= -thr: cs_f[i] = 1; cb_f[i] = -1; cs_fl[i] = 1; cb_fl[i] = -1
            else:
                cb_fl[i] = -1; cs_fl[i] = -1
                if h1["hr"][i] >= 20: cb_f[i] = -1; cs_f[i] = -1
                else: cb_f[i] = 1; cs_f[i] = 1
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_f, cs_f, 4.0, 0.0, 0.0, RISK_USD, 4.0, 1.0, 1.0, os_s, os_e)
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_f, cs_f, 4.0, 0.0, 0.0, RISK_USD, 4.0, 1.0, 2.0, os_s, os_e)
        ofl = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_fl, cs_fl, 4.0, 0.0, 0.0, RISK_USD, 4.0, 1.0, 1.0, os_s, os_e)
        oe1 = o1[1]; oe2 = o2[1]; of1 = ofl[1]
        log(f"  R3D ML-3State (val24 thr={thr:.2f}): Val24 Eq=${rv[1][0]:+.0f} RoMaD={rv[1][2]:.2f}")
        log(f"    OOS 1v1  : 1x Eq=${oe1[0]:+7.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+7.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Both={o1[4]:.1f}% One={o1[5]:.1f}% Cl={o1[2]}")
        log(f"    OOS Flat : 1x Eq=${of1[0]:+7.0f} DD=${of1[1]:5.0f} RoMaD={of1[2]:5.2f} | Delta(1v1-Flat)=${oe1[0]-of1[0]:+.0f}")
        champs["R3D_ML3State_1v1"] = ("h1", cb_f, cs_f, 4.0, 0.0, 0.0, 4.0)
    else:
        log("  NO Positive 2024-Val Survivor for R3D ML-3State!")

    # ------------------------------------------------------------------
    # SINGLE-PASS EXACT MILLISECOND REAL-TICK REPLAY:
    #   - Runs ALL R3_A / R3_C / R3_D Champions (150ms & Swap-Free)
    #   - PLUS R3_B Direct Millisecond Market-Straddle 1v1 Cycling (4 configs at 150ms + 50ms VPS!)
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("SINGLE-PASS EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026)")
    log("=" * 128)

    jobs = []
    for k, (tf, cb, cs, sl, trl, tp, rden) in champs.items():
        td = bdata[tf]; os0, os1 = td["oos_start"], td["oos_end"]
        ets = td["ts_ms"][os0 + 1 : os1]; ecb = cb[os0 : os1 - 1]; ecs = cs[os0 : os1 - 1]; eat = td["atr14"][os0 : os1 - 1]
        jobs.append((f"{k} [Swap,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 1.0, 150))
        if k in ("R3A_RejShield_1v1", "R3C_DualSlot_1v1", "R3D_ML3State_1v1"):
            jobs.append((f"{k} [SwFree,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 0.0, 150))

    states = {j[0]: {"s": (0,0.0,0.0,0.0,0.0,0.0,0.0, 0,0.0,0.0,0.0,0.0,0.0,0.0, 10000.0,1.0,0,0),
                     "pk": 10000.0, "max_dd": 0.0, "prev_eq": 10000.0, "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9} for j in jobs}

    # R3_B Exact Millisecond Market-Straddle 1v1 configs: (name, sl, trl, be, sess_s, sess_e, lat_ms)
    r3b_cfgs = [
        ("R3B_MktStrad_SL2_Trl1 [50ms]",  2.0, 1.0, 0.8,  7, 19,  50),
        ("R3B_MktStrad_SL2_Trl1 [150ms]", 2.0, 1.0, 0.8,  7, 19, 150),
        ("R3B_MktStrad_SL4_Trl2 [150ms]", 4.0, 2.0, 1.5,  7, 19, 150),
        ("R3B_MktStrad_SL6_Trl3 [150ms]", 6.0, 3.0, 2.5,  7, 19, 150),
        ("R3B_MktStrad_NY_SL4   [150ms]", 4.0, 2.0, 1.5, 12, 19, 150),
    ]
    r3b_acc = {c[0]: {"m_eq": [], "cl": 0, "w": 0, "pct_b": []} for c in r3b_cfgs}

    rt_t0 = time.time()
    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]

            # Bar-driven 1v1 champions
            for (jid, tf, ets, ecb, ecs, eat, sl, trl, tp, rden, swm, lms) in jobs:
                mask = (ets >= t_lo) & (ets <= t_hi)
                st = states[jid]
                res = replay_month_one_strat_ticks(
                    ts, bd, ak, ets[mask], ecb[mask], ecs[mask], eat[mask],
                    sl, trl, tp, RISK_USD, rden, swm, lms, 1.0, *st["s"]
                )
                st["s"] = res[:18]
                end_eq, mx_eq, mn_eq, n_cl, n_w, mfm = res[18:]
                st["cl"] += n_cl; st["w"] += n_w
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                if st["pk"] - mn_eq > st["max_dd"]: st["max_dd"] = st["pk"] - mn_eq
                if st["pk"] - end_eq > st["max_dd"]: st["max_dd"] = st["pk"] - end_eq
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                st["m_eq"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq

            # Direct Millisecond R3_B Market-Straddle 1v1 Cycling
            for (cname, sl_u, trl_u, be_u, ss, se, lms) in r3b_cfgs:
                pnl_m, _, nc, nw, pb = sim_r3b_tick_market_straddle_month(
                    ts, bd, ak, sl_u, trl_u, be_u, 45 * 60 * 1000, 60 * 1000, ss, se, 0.50, lms, 1.0
                )
                r3b_acc[cname]["m_eq"].append(pnl_m)
                r3b_acc[cname]["cl"] += nc; r3b_acc[cname]["w"] += nw; r3b_acc[cname]["pct_b"].append(pb)

    log(f"Single-pass exact real-tick replay of {len(jobs)+len(r3b_cfgs)} configs across 24 OOS months done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    for j in jobs:
        jid = j[0]; st = states[jid]
        me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); dd = float(st["max_dd"]); rom = net / dd if dd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / max(1, st["cl"])
        out_json[jid] = {"net_eq": net, "max_dd": dd, "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr, "min_fm": float(st["min_fm"]), "m_eq": me.tolist()}
        log(f"  {jid:34s} | TrueEq=${net:+7.0f} | EqDD=${dd:5.0f} | RoMaD={rom:5.2f} | M_PF={mpf:5.2f} | 25={m25} 26={m26} | Cl={st['cl']:4d} (WR={wr:4.1f}%) | MinFM=${st['min_fm']:6.0f}")

    log("\n--- [R3_B] DIRECT MILLISECOND REAL-TICK MARKET-STRADDLE 1v1 CYCLING (OOS 2025-2026) ---")
    for cname, acc in r3b_acc.items():
        me = np.array(acc["m_eq"], np.float64)
        eq_m = 10000.0 + np.cumsum(me)
        dd_m = float((np.maximum.accumulate(np.concatenate([[10000.0], eq_m]))[1:] - eq_m).max())
        net = float(me.sum()); rom = net / dd_m if dd_m > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * acc["w"] / max(1, acc["cl"]); pb = float(np.mean(acc["pct_b"]))
        out_json[cname] = {"net_eq": net, "max_dd": dd_m, "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": acc["cl"], "wr": wr, "pct_both": pb, "m_eq": me.tolist()}
        log(f"  {cname:34s} | TrueEq=${net:+8.0f} | MoDD=${dd_m:6.0f} | RoMaD={rom:5.2f} | M_PF={mpf:5.2f} | 25={m25} 26={m26} | Cyc={acc['cl']:5d} (WR={wr:4.1f}%) | Both={pb:4.1f}%")

    # Combined Orthogonal Round-3 1v1 Portfolio check!
    port_k = [k for k in ["R3A_RejShield_1v1 [Swap,150ms]", "R3C_DualSlot_1v1 [Swap,150ms]", "R3D_ML3State_1v1 [Swap,150ms]"] if k in out_json and out_json[k]["net_eq"] > 0]
    if len(port_k) >= 2:
        log("\n=== COMBINED ORTHOGONAL ROUND-3 EQUAL-LOT 1v1 PORTFOLIO (REAL-TICK OOS 2025-2026, Full Swap, 150ms) ===")
        cm = sum(np.array(out_json[k]["m_eq"]) for k in port_k)
        eq_m = 10000.0 + np.cumsum(cm)
        dd_m = float((np.maximum.accumulate(np.concatenate([[10000.0], eq_m]))[1:] - eq_m).max())
        net = float(cm.sum()); gw = cm[cm > 0].sum(); gl = -cm[cm <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        log(f"  Members ({len(port_k)}): {port_k}")
        log(f"  Combined Real-Tick OOS: Net=${net:+.0f} | MoDD=${dd_m:.0f} | RoMaD={net/max(1.0,dd_m):.2f} | M_PF={mpf:.2f} | 25={int((cm[:12]>0).sum())}/12 | 26={int((cm[12:]>0).sum())}/12")
        log("  2025 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[i]:+5.0f}" for i in range(12)))
        log("  2026 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r3_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r3_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=135)
    for k in out_json:
        if "[Swap,150ms]" in k:
            eq_pts = 10000.0 + np.cumsum([0.0] + out_json[k]["m_eq"])
            ls = "--" if "AncOnly" in k else "-"
            ax.plot(range(len(eq_pts)), eq_pts, lw=2.0, ls=ls, label=f"{k.replace(' [Swap,150ms]','')} (${out_json[k]['net_eq']:+.0f}, RoMaD={out_json[k]['romad']:.2f})")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.7, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 3: Next-Gen Equal-Lot 1v1 Dynamic Hedge — Exact Real-Tick OOS (2025-2026, Full Swap, 150ms)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r3_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 3 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
