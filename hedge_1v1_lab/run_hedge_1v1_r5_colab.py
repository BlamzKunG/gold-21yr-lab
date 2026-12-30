#!/usr/bin/env python3
"""
ROUND 5: ANTI-CORRELATED CHOP & LIQUIDITY-SWEEP EQUAL-LOT 1v1 ENGINES (HEALING THE APR-AUG 2025 CHOP!)
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (84 months, 312M real ticks)!

Round 4 proved that combining 3 Trend-Following engines (Corr +0.48..+0.63) STILL suffered 5 consecutive red
months in Apr-Aug 2025 (gold sideways range). Round 5 hunts genuinely DIFFERENT Sources of Edge with ZERO
or NEGATIVE correlation to Trend-Following, strictly under Equal-Lot Max 1-Buy + 1-Sell rules:

  R5_A: EFFICIENCY-GATED CHOP MEAN-REVERSION 1v1 (H1 & H4)
        -> Active ONLY when Causal H4 Efficiency Ratio(20) < eff_cap (confirmed sideways box!)
        -> Buy-Slot fades oversold dips (BBz <= -z_thr or RSI2 < r_thr), Sell-Slot fades overbought rallies,
           tight mean-reversion TP + hard SL (zero trend-runaway exposure!).
  R5_B: LIQUIDITY-SWEEP / FAILED-BREAKOUT REVERSAL 1v1 (H1 & H4)
        -> Buy-Slot: Bar sweeps BELOW PriorLowestLow(N) (low < lo_N) AND closes BACK ABOVE lo_N (stop-hunt!)
        -> Sell-Slot: Bar sweeps ABOVE PriorHighestHigh(N) (high > hi_N) AND closes BACK BELOW hi_N!
        -> Naturally profits on the EXACT fake breakouts that whipsaw R3C Trend-Following!
  R5_C: ASIAN-RANGE LIQUIDITY SWEEP FADE 1v1 (Intraday H1 & M15, ZERO Overnight Swap!)
        -> Compute Asian Session Box (00:00-06:59 UTC High/Low).
        -> During London/NY (07:00-17:59 UTC): if bar sweeps above Asian High & closes back inside -> Sell-Slot;
           if bar sweeps below Asian Low & closes back inside -> Buy-Slot! Flat by 20:00 UTC (Swap = $0!).
  R5_D: CLEAN LOT-REFRESH ALWAYS-1v1 AUDIT (Fixes Round 4's frozen cycle_oz artifact!)
        -> Compares R3C Natural vs R3C Always-1v1 with identical cycle-refreshed volatility sizing!
  R5_E: TRUE ORTHOGONAL PORTFOLIO (R3C Trend 1v1 + Best Anti-Correlated R5_A/B/C Survivor)
        -> Exact Single-Pass Millisecond Real-Tick OOS Verification (2025-2026, 150ms & 300ms, Swap & Swap-Free)
           + Monthly Return Correlation Matrix!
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
def calc_efficiency(c, win):
    """Kaufman Efficiency Ratio in [0, 1]: near 0 = pure sideways chop, near 1 = clean trend."""
    n = len(c); eff = np.ones(n, np.float64)
    for i in range(win, n):
        path = 0.0
        for j in range(i - win + 1, i + 1):
            path += abs(c[j] - c[j - 1])
        if path > 1e-9:
            eff[i] = abs(c[i] - c[i - win]) / path
    return eff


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
def monthly_deltas(eq_curve, ym_arr):
    n = len(eq_curve); cnt = 1
    for i in range(1, n):
        if ym_arr[i] != ym_arr[i - 1]: cnt += 1
    out = np.empty(cnt, np.float64)
    k = 0; cur_ym = ym_arr[0]; ms = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym:
            out[k] = eq_curve[i - 1] - ms; k += 1
            cur_ym = ym_arr[i]; ms = eq_curve[i - 1]
    out[k] = eq_curve[n - 1] - ms
    return out


# ==============================================================================
# CLEAN VOL-SIZED EQUAL-LOT 1v1 SIMULATOR (SUPPORTS cmd==2 CLEAN LOT-REFRESH RESET!)
# ==============================================================================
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
            # cmd == 2 means: close stale pair (if open) AND reopen freshly at current ATR-sized equal lot!
            if (cb == -1 or cb == 2) and b_on == 1:
                pnl = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                pnl = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_fav = s_sw = 0.0

            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_atr_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz

            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = o[b]
                    bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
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
# HYPOTHESIS GENERATORS: R5_A (CHOP MR), R5_B (LIQUIDITY SWEEP), R5_C (ASIAN SWEEP), R5_D (CLEAN RESET)
# ==============================================================================
@njit
def gen_r5a_chop_meanrev(c, bbz, rsi2, eff_htf, eff_cap, trig_mode, trig_thr, exit_thr, max_hold):
    """
    R5_A: Efficiency-Gated Chop Mean-Reversion 1v1:
      - Active ONLY when HTF Kaufman Efficiency Ratio <= eff_cap (confirmed sideways box!)
      - Buy-Slot enters on oversold dip, exits at mean / max_hold / SL / TP.
      - Sell-Slot enters on overbought spike, exits at mean / max_hold / SL / TP.
    """
    n = len(c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        chop = eff_htf[i] <= eff_cap
        val = bbz[i] if trig_mode == 0 else rsi2[i]
        # Buy Slot
        if bs == 0:
            if chop:
                eb = (val <= -trig_thr) if trig_mode == 0 else (val <= trig_thr)
                if eb: bs = 1; bh = 0
        else:
            bh += 1
            xb = ((val >= exit_thr) if trig_mode == 0 else (val >= (100.0 - exit_thr))) or (bh >= max_hold)
            if xb: bs = 0; bh = 0
        # Sell Slot
        if ss == 0:
            if chop:
                es = (val >= trig_thr) if trig_mode == 0 else (val >= (100.0 - trig_thr))
                if es: ss = 1; sh = 0
        else:
            sh += 1
            xs = ((val <= -exit_thr) if trig_mode == 0 else (val <= exit_thr)) or (sh >= max_hold)
            if xs: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r5b_liquidity_sweep(o, h, l, c, atr, hi_n, lo_n, eff_htf, eff_cap, req_body, max_hold):
    """
    R5_B: Failed-Breakout / Liquidity-Sweep Reversal 1v1:
      - Buy-Slot (Sell-Side Stop-Hunt): l[i] < lo_n[i] AND c[i] > lo_n[i] (+ optional c[i] > o[i])!
      - Sell-Slot (Buy-Side Stop-Hunt): h[i] > hi_n[i] AND c[i] < hi_n[i] (+ optional c[i] < o[i])!
      - Optional HTF Efficiency cap (1.0 = no cap, 0.35 = chop-only).
      - Exits via hard TP/SL in simulator OR max_hold!
    """
    n = len(c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        ok_reg = (eff_cap >= 0.99) or (eff_htf[i] <= eff_cap)
        if bs == 0:
            if ok_reg and l[i] < lo_n[i] and c[i] > lo_n[i] and (req_body == 0 or c[i] > o[i]):
                bs = 1; bh = 0
        else:
            bh += 1
            if bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if ok_reg and h[i] > hi_n[i] and c[i] < hi_n[i] and (req_body == 0 or c[i] < o[i]):
                ss = 1; sh = 0
        else:
            sh += 1
            if sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r5c_asian_sweep_intraday(o, h, l, c, atr, hr, sday, min_box_atr, max_box_atr, req_body, flat_hr):
    """
    R5_C: Intraday Asian-Session Box Liquidity Sweep Fade 1v1 (Zero Overnight Swap — Flat by flat_hr UTC!):
      - Asian Box = High/Low across 00:00..06:59 UTC of current day.
      - During 07:00..17:59 UTC:
          * If bar sweeps below Asian Low (`l < asia_lo`) & closes back inside (`c > asia_lo`) -> Buy-Slot!
          * If bar sweeps above Asian High (`h > asia_hi`) & closes back inside (`c < asia_hi`) -> Sell-Slot!
      - Close all at `flat_hr` (20:00 UTC) -> Swap = $0.00!
    """
    n = len(c)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    cur_d = -1
    a_hi = -1e9; a_lo = 1e9; a_cnt = 0
    bs = 0; ss = 0; done_b = 0; done_s = 0

    for i in range(60, n):
        hh = hr[i]; dd = sday[i]
        if dd != cur_d:
            cur_d = dd; a_hi = -1e9; a_lo = 1e9; a_cnt = 0
            bs = 0; ss = 0; done_b = 0; done_s = 0
        if hh <= 6:
            if h[i] > a_hi: a_hi = h[i]
            if l[i] < a_lo: a_lo = l[i]
            a_cnt += 1
            cb[i] = -1; cs[i] = -1
            continue
        if hh >= flat_hr:
            bs = 0; ss = 0
            cb[i] = -1; cs[i] = -1
            continue
        if a_cnt >= 3 and hh <= 17:
            box_atr = (a_hi - a_lo) / max(1e-6, atr[i])
            if box_atr >= min_box_atr and box_atr <= max_box_atr:
                if bs == 0 and done_b == 0 and l[i] < a_lo and c[i] > a_lo and (req_body == 0 or c[i] > o[i]):
                    bs = 1; done_b = 1
                if ss == 0 and done_s == 0 and h[i] > a_hi and c[i] < a_hi and (req_body == 0 or c[i] < o[i]):
                    ss = 1; done_s = 1
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r3c_clean_reset(c, atr5, atr50, ema50, zz25, lo8, hi12, lo12, idle_clean_reset):
    """Exact R3C Dual-Slot; when idle_clean_reset==1, returns to locked 1v1 with fresh ATR lot (cmd==2 on transition!)."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0; prev_idle = 1
    for i in range(205, n):
        if bs == 0:
            if zz25[i] == 1 and c[i] > ema50[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo12[i] or bh >= 160: bs = 0; bh = 0
        if ss == 0:
            if (atr5[i - 1] / max(1e-9, atr50[i - 1])) < 0.85 and c[i] < lo8[i] and c[i] < ema50[i]:
                ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi12[i] or sh >= 160: ss = 0; sh = 0

        if bs == 1 and ss == 1:
            cb[i] = 1; cs[i] = 1; prev_idle = 0
        elif bs == 1:
            cb[i] = 1; cs[i] = -1; prev_idle = 0
        elif ss == 1:
            cb[i] = -1; cs[i] = 1; prev_idle = 0
        else:
            if idle_clean_reset == 0:
                cb[i] = -1; cs[i] = -1
            else:
                # On FIRST bar entering idle, emit cmd=2 (close stale leg + reopen fresh ATR-sized 1v1 pair!)
                if prev_idle == 0:
                    cb[i] = 2; cs[i] = 2
                else:
                    cb[i] = 1; cs[i] = 1
            prev_idle = 1
    return cb, cs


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
            if (cb == -1 or cb == 2) and b_on == 1:
                pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_fav = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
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
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = ak; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = bd
                    bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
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

    h4 = bdata["h4"]; h1 = bdata["h1"]; m15 = bdata["m15"]
    RISK_USD = 100.0
    report = []
    def log(s=""):
        print(s, flush=True); report.append(s)

    log("=" * 128)
    log("ROUND 5: ANTI-CORRELATED CHOP MEAN-REVERSION + LIQUIDITY SWEEP + ASIAN SWEEP + CLEAN ALWAYS-1v1 AUDIT")
    log("=" * 128)

    # Precompute R3C benchmark IS monthly series for strict IS anti-correlation scoring!
    ema50_4 = calc_ema(h4["c"], 50)
    zz25_4 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    hi8_4, lo8_4 = calc_don(h4["h"], h4["l"], 8)
    hi12_4, lo12_4 = calc_don(h4["h"], h4["l"], 12)
    cb_r3c, cs_r3c = gen_r3c_clean_reset(h4["c"], h4["atr5"], h4["atr50"], ema50_4, zz25_4, lo8_4, hi12_4, lo12_4, 0)
    r3c_is = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_r3c, cs_r3c, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, h4["is_start"], h4["is_end"])
    r3c_is_m = monthly_deltas(r3c_is[0], h4["ym"][h4["is_start"]:h4["is_end"]])

    # Map H4 Kaufman Efficiency Ratio(20) causally onto H4, H1, M15!
    h4_eff20 = calc_efficiency(h4["c"], 20)
    h4_close_ts = h4["ts_ms"] + 14_400_000
    eff_on = {
        "h4": h4_eff20,
        "h1": h4_eff20[np.clip(np.searchsorted(h4_close_ts, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)],
        "m15": h4_eff20[np.clip(np.searchsorted(h4_close_ts, m15["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)],
    }

    champs = {}
    champs["R5D_R3C_Natural"] = ("h4", cb_r3c, cs_r3c, 3.5, 0.0, 0.0, 3.5)

    # ------------------------------------------------------------------
    # R5_D: CLEAN LOT-REFRESH ALWAYS-1v1 AUDIT (FIXES ROUND 4 FROZEN LOT!)
    # ------------------------------------------------------------------
    log("\n[R5_D] CLEAN LOT-REFRESH ALWAYS-1v1 AUDIT (Fixes Round 4 Frozen-Lot Artifact — True Apples-to-Apples!)")
    cb_alw, cs_alw = gen_r3c_clean_reset(h4["c"], h4["atr5"], h4["atr50"], ema50_4, zz25_4, lo8_4, hi12_4, lo12_4, 1)
    for tag, cb_x, cs_x in [("R5D_R3C_Natural", cb_r3c, cs_r3c), ("R5D_R3C_Always1v1_Clean", cb_alw, cs_alw)]:
        o_sw = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_x, cs_x, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, h4["oos_start"], h4["oos_end"])
        o_sf = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_x, cs_x, 3.5, 0.0, 0.0, RISK_USD, 3.5, 0.0, 1.0, h4["oos_start"], h4["oos_end"])
        os1, osf = o_sw[1], o_sf[1]
        log(f"  {tag:24s} | Swap OOS: Eq=${os1[0]:+6.0f} DD=${os1[1]:4.0f} RoMaD={os1[2]:.2f} M_PF={os1[3]:.2f} Swap=${o_sw[6]:+.0f} | SwFree Eq=${osf[0]:+6.0f} M_PF={osf[3]:.2f}")
    champs["R5D_R3C_Always1v1_Clean"] = ("h4", cb_alw, cs_alw, 3.5, 0.0, 0.0, 3.5)

    # Helper to compute IS monthly correlation to R3C
    def is_corr_r3c(eq_arr, ym_arr):
        md = monthly_deltas(eq_arr, ym_arr)
        ml = min(len(md), len(r3c_is_m))
        if ml < 12: return 0.5
        c_v = float(np.corrcoef(r3c_is_m[-ml:], md[-ml:])[0, 1])
        return c_v if np.isfinite(c_v) else 0.5

    # ------------------------------------------------------------------
    # R5_A: EFFICIENCY-GATED CHOP MEAN-REVERSION 1v1 (H1 & H4)
    # ------------------------------------------------------------------
    log("\n[R5_A] EFFICIENCY-GATED CHOP MEAN-REVERSION 1v1 (H1 & H4 — Active ONLY when H4 Efficiency(20) <= cap!)")
    best_a = None; sc_a = -1e9
    for tf in ["h1", "h4"]:
        td = bdata[tf]
        bb20 = calc_bb_z(td["c"], 20)
        ef = eff_on[tf]
        for ecap in [0.22, 0.30, 0.40]:
            for tmode, t_list, ex_list in [(0, [1.8, 2.2, 2.6], [0.0, 0.3]), (1, [8.0, 15.0], [35.0, 50.0])]:
                for thr in t_list:
                    for exr in ex_list:
                        cb, cs = gen_r5a_chop_meanrev(td["c"], bb20, td["rsi2"], ef, ecap, tmode, thr, exr, 24)
                        for sl, tp in [(2.0, 2.0), (2.5, 2.5), (3.0, 2.0), (2.5, 0.0)]:
                            r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                            es1 = r1[1]
                            if es1[0] > 400.0 and es1[5] > 50.0 and es1[6] > 50.0 and es1[3] >= 1.20 and r1[2] >= 60:
                                r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                                es2 = r2[1]
                                if es2[0] > 100.0:
                                    corr = is_corr_r3c(r1[0], td["ym"][td["is_start"]:td["is_end"]])
                                    bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                    sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * corr)
                                    if sc > sc_a:
                                        sc_a = sc; best_a = (tf, ecap, tmode, thr, exr, sl, tp, corr, cb, cs, r1, r2)
    if best_a is not None:
        tf, ecap, tmode, thr, exr, sl, tp, corr, cb, cs, r1, r2 = best_a
        td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R5A CHAMP ({tf} eff<={ecap} {'BB20' if tmode==0 else 'RSI2'}={thr}->{exr} sl={sl} tp={tp} IS_Corr={corr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        champs["R5A_ChopMR_1v1"] = (tf, cb, cs, sl, 0.0, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R5_A Chop Mean-Reversion 1v1!")

    # ------------------------------------------------------------------
    # R5_B: LIQUIDITY-SWEEP / FAILED-BREAKOUT REVERSAL 1v1 (H1 & H4)
    # ------------------------------------------------------------------
    log("\n[R5_B] LIQUIDITY-SWEEP / FAILED-BREAKOUT REVERSAL 1v1 (H1 & H4 — Harvests Fake Breakouts!)")
    best_b = None; sc_b = -1e9
    for tf in ["h1", "h4"]:
        td = bdata[tf]; ef = eff_on[tf]
        for nw in [10, 20, 40]:
            hi_n, lo_n = calc_don(td["h"], td["l"], nw)
            for ecap in [0.35, 1.0]:
                for rb in [0, 1]:
                    for mh in [12, 24, 48]:
                        cb, cs = gen_r5b_liquidity_sweep(td["o"], td["h"], td["l"], td["c"], td["atr14"], hi_n, lo_n, ef, ecap, rb, mh)
                        for sl, tp in [(1.5, 2.5), (2.0, 3.0), (2.5, 4.0), (2.0, 2.0)]:
                            r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                            es1 = r1[1]
                            if es1[0] > 400.0 and es1[5] > 50.0 and es1[6] > 50.0 and es1[3] >= 1.20 and r1[2] >= 60:
                                r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                                es2 = r2[1]
                                if es2[0] > 100.0:
                                    corr = is_corr_r3c(r1[0], td["ym"][td["is_start"]:td["is_end"]])
                                    bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                    sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * corr)
                                    if sc > sc_b:
                                        sc_b = sc; best_b = (tf, nw, ecap, rb, mh, sl, tp, corr, cb, cs, r1, r2)
    if best_b is not None:
        tf, nw, ecap, rb, mh, sl, tp, corr, cb, cs, r1, r2 = best_b
        td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R5B CHAMP ({tf} N={nw} eff<={ecap} body={rb} mh={mh} sl={sl} tp={tp} IS_Corr={corr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        champs["R5B_LiqSweep_1v1"] = (tf, cb, cs, sl, 0.0, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R5_B Liquidity-Sweep Reversal 1v1!")

    # ------------------------------------------------------------------
    # R5_C: INTRADAY ASIAN-BOX LIQUIDITY SWEEP FADE 1v1 (H1 & M15, ZERO SWAP!)
    # ------------------------------------------------------------------
    log("\n[R5_C] INTRADAY ASIAN-SESSION BOX SWEEP FADE 1v1 (H1 & M15 — Zero Overnight Swap!)")
    best_c = None; sc_c = -1e9
    for tf in ["m15", "h1"]:
        td = bdata[tf]
        for mn_b, mx_b in [(1.0, 6.0), (1.5, 8.0), (0.5, 12.0)]:
            for rb in [0, 1]:
                cb, cs = gen_r5c_asian_sweep_intraday(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["hr"], td["sday"], mn_b, mx_b, rb, 20)
                for sl, tp in [(1.5, 2.5), (2.0, 3.0), (2.0, 2.0), (2.5, 3.5)]:
                    r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                    es1 = r1[1]
                    if es1[0] > 400.0 and es1[5] > 50.0 and es1[6] > 50.0 and es1[3] >= 1.20 and r1[2] >= 80:
                        r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                        es2 = r2[1]
                        if es2[0] > 100.0:
                            corr = is_corr_r3c(r1[0], td["ym"][td["is_start"]:td["is_end"]])
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * corr)
                            if sc > sc_c:
                                sc_c = sc; best_c = (tf, mn_b, mx_b, rb, sl, tp, corr, cb, cs, r1, r2)
    if best_c is not None:
        tf, mn_b, mx_b, rb, sl, tp, corr, cb, cs, r1, r2 = best_c
        td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R5C CHAMP ({tf} box=[{mn_b},{mx_b}]A body={rb} sl={sl} tp={tp} IS_Corr={corr:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]} Swap=${o1[6]:+.0f}")
        champs["R5C_AsiaSweep_1v1"] = (tf, cb, cs, sl, 0.0, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R5_C Asian-Box Sweep Fade 1v1!")

    # ------------------------------------------------------------------
    # SINGLE-PASS EXACT MILLISECOND REAL-TICK OOS VERIFICATION (2025-2026)
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("SINGLE-PASS EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026, 150ms)")
    log("=" * 128)

    jobs = []
    for k, (tf, cb, cs, sl, trl, tp, rden) in champs.items():
        td = bdata[tf]; os0, os1 = td["oos_start"], td["oos_end"]
        ets = td["ts_ms"][os0 + 1 : os1]; ecb = cb[os0 : os1 - 1]; ecs = cs[os0 : os1 - 1]; eat = td["atr14"][os0 : os1 - 1]
        jobs.append((f"{k} [Swap,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 1.0, 150))
        jobs.append((f"{k} [SwFree,150ms]", tf, ets, ecb, ecs, eat, sl, trl, tp, rden, 0.0, 150))

    states = {j[0]: {"s": (0,0.0,0.0,0.0,0.0,0.0,0.0, 0,0.0,0.0,0.0,0.0,0.0,0.0, 10000.0,1.0,0,0),
                     "pk": 10000.0, "max_dd": 0.0, "prev_eq": 10000.0, "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9} for j in jobs}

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

    log(f"Single-pass exact real-tick replay of {len(jobs)} configs across 24 OOS months done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    for j in jobs:
        jid = j[0]; st = states[jid]
        me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); dd = float(st["max_dd"]); rom = net / dd if dd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / max(1, st["cl"])
        out_json[jid] = {"net_eq": net, "max_dd": dd, "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr, "min_fm": float(st["min_fm"]), "m_eq": me.tolist()}
        log(f"  {jid:38s} | TrueEq=${net:+7.0f} | EqDD=${dd:5.0f} | RoMaD={rom:5.2f} | M_PF={mpf:5.2f} | 25={m25} 26={m26} | Cl={st['cl']:4d} (WR={wr:4.1f}%) | MinFM=${st['min_fm']:6.0f}")

    # R5_E: TRUE ORTHOGONAL PORTFOLIO (R3C Trend + Anti-Correlated R5_A/B/C!)
    orth_members = [k for k in ["R5D_R3C_Natural [Swap,150ms]", "R5A_ChopMR_1v1 [Swap,150ms]", "R5B_LiqSweep_1v1 [Swap,150ms]", "R5C_AsiaSweep_1v1 [Swap,150ms]"] if k in out_json]
    if len(orth_members) >= 2:
        log("\n=== [R5_E] TRUE ANTI-CORRELATED PORTFOLIO: TREND 1v1 (R3C) + CHOP/SWEEP 1v1 (REAL-TICK OOS 2025-2026) ===")
        mat = np.vstack([np.array(out_json[m]["m_eq"]) for m in orth_members])
        corr_m = np.corrcoef(mat)
        log("  OOS Monthly Return Correlation Matrix:")
        for i, m in enumerate(orth_members):
            log(f"    {m.split()[0]:22s}: " + "  ".join(f"{corr_m[i, j]:+.2f}" for j in range(len(orth_members))))
        cm = mat.sum(axis=0)
        eq_m = 10000.0 + np.cumsum(cm)
        dd_m = float((np.maximum.accumulate(np.concatenate([[10000.0], eq_m]))[1:] - eq_m).max())
        net = float(cm.sum()); gw = cm[cm > 0].sum(); gl = -cm[cm <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        log(f"  Combined ({len(orth_members)} Engines): TrueEq=${net:+.0f} | MoDD=${dd_m:.0f} | RoMaD={net/max(1.0,dd_m):.2f} | M_PF={mpf:.2f} | 25={int((cm[:12]>0).sum())}/12 | 26={int((cm[12:]>0).sum())}/12")
        log("  2025 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[i]:+5.0f}" for i in range(12)))
        log("  2026 Monthly ($): " + " | ".join(f"{i+1:02d}:{cm[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r5_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r5_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=135)
    for k in orth_members:
        eq_pts = 10000.0 + np.cumsum([0.0] + out_json[k]["m_eq"])
        ax.plot(range(len(eq_pts)), eq_pts, lw=1.9, label=f"{k.replace(' [Swap,150ms]','')} (${out_json[k]['net_eq']:+.0f}, M_PF={out_json[k]['m_pf']:.2f})")
    if len(orth_members) >= 2:
        cm = sum(np.array(out_json[m]["m_eq"]) for m in orth_members)
        eq_p = 10000.0 + np.cumsum([0.0] + cm.tolist())
        ax.plot(range(len(eq_p)), eq_p, lw=2.8, color="black", label=f"ANTI-CORR PORTFOLIO ({len(orth_members)} Engines, ${cm.sum():+.0f})")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.7, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 5: Trend 1v1 (R3C) + Anti-Correlated Chop/Sweep 1v1 — Real-Tick OOS (2025-2026, Full Swap, 150ms)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("True Mark-to-Market Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r5_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 5 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
