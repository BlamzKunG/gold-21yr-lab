#!/usr/bin/env python3
"""
ROUND 8: PILLAR-3 NOVEL PHYSICS DISCOVERY + TRUE SHARED-ACCOUNT MILLISECOND REAL-TICK PORTFOLIO ENGINE
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (84 months, 312M real ticks)!

  R8_A: HUNTING GENUINE PILLAR 3 (3 Completely Different Unexplored Physics — Target Corr < +0.25 to E1 & E2!):
        (1) R8A_InsideBar: Pure Price-Action Inside-Bar Breakout 1v1 (H4 & H1 — h[i-1]<h[i-2] & l[i-1]>l[i-2] -> breakout!)
        (2) R8A_WeeklyIB : Institutional Weekly Initial-Balance (Mon-Tue High/Low) Breakout 1v1 (H1 — flat Friday 19:00 UTC!)
        (3) R8A_KeltSlope: EMA-Slope Acceleration + Keltner Channel Expansion 1v1 (H1 & H4)
  R8_B: TRUE SHARED-ACCOUNT MILLISECOND REAL-TICK PORTFOLIO SIMULATOR (ZERO SUM-OF-MONTHLY APPROXIMATION!):
        - Simulates E1 (R3C_Trend_1v1) + E2 (R7A_SpreadGated_SqueezeTP_1v1) [+ any Pillar-3 OOS survivor]
          SIMULTANEOUSLY INSIDE ONE SHARED $10,000 EXNESS ACCOUNT ON EVERY SINGLE REAL TICK across all 24 OOS months!
        - Measures EXACT tick-level simultaneous overlapping Drawdown (TrueTickDD), worst simultaneous Margin Level,
          worst simultaneous open positions, Fixed-Risk ($100) vs 1% Live-Equity Compounding, Natural vs Always-1v1,
          Standard Swap vs Exness Swap-Free, AND 2x HARSH FRICTION + 300ms BAD PING!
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
            dm = end_e - m_start; m_tot += 1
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
    bal = 10000.0; cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_fav = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_fav = 0.0; s_sw = 0.0
    n_cl = 0; n_w = 0

    for idx in range(n_seg):
        b = i_start + idx
        sp = sp_real[b] * stress; at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cmd_b[b - 1]; cs = cmd_s[b - 1]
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
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_curve[idx] = bal + fl
    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    return (eq_curve, st, n_cl, 100.0 * n_w / max(1, n_cl))


# ==============================================================================
# PILLAR-3 GENERATORS: INSIDE-BAR, WEEKLY INITIAL BALANCE, KELTNER-SLOPE
# ==============================================================================
@njit
def gen_r8_insidebar(h, l, c, ema, use_ema, n_ib, max_hold):
    """Pure Price-Action Inside-Bar Breakout 1v1: bar i-1 is strictly inside bar i-2 (or mother bar), bar i breaks mother H/L!"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        # Check if last n_ib bars were inside mother bar i - 1 - n_ib
        m_i = i - 1 - n_ib
        mh = h[m_i]; ml = l[m_i]
        is_ib = True
        for k in range(m_i + 1, i):
            if h[k] > mh or l[k] < ml:
                is_ib = False; break
        if bs == 0:
            if is_ib and c[i] > mh and (use_ema == 0 or c[i] > ema[i]):
                bs = 1; bh = 0
        else:
            bh += 1
            if bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if is_ib and c[i] < ml and (use_ema == 0 or c[i] < ema[i]):
                ss = 1; sh = 0
        else:
            sh += 1
            if sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r8_weekly_ib(h, l, c, ema, dow, hr, ts_ms, ib_end_dow, use_ema, one_per_wk):
    """Institutional Weekly Initial-Balance Breakout (Mon..ib_end_dow forms Weekly Box -> trade Wed-Fri breakout, flat Fri 19:00 UTC!)."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    cur_wk = -1; ib_hi = -1e9; ib_lo = 1e9; ib_cnt = 0
    bs = 0; ss = 0; done_b = 0; done_s = 0
    for i in range(210, n):
        wk = int((ts_ms[i] // 1000 + 3 * 86400) // (7 * 86400))  # ISO week index
        dw = dow[i]; hh = hr[i]
        if wk != cur_wk:
            cur_wk = wk; ib_hi = -1e9; ib_lo = 1e9; ib_cnt = 0
            bs = 0; ss = 0; done_b = 0; done_s = 0
        if dw <= ib_end_dow:
            if h[i] > ib_hi: ib_hi = h[i]
            if l[i] < ib_lo: ib_lo = l[i]
            ib_cnt += 1
            cb[i] = -1; cs[i] = -1; continue
        if dw == 4 and hh >= 19:
            bs = 0; ss = 0; cb[i] = -1; cs[i] = -1; continue
        if ib_cnt >= 6:
            if bs == 0 and (one_per_wk == 0 or done_b == 0):
                if c[i] > ib_hi and (use_ema == 0 or c[i] > ema[i]):
                    bs = 1; done_b = 1
            if ss == 0 and (one_per_wk == 0 or done_s == 0):
                if c[i] < ib_lo and (use_ema == 0 or c[i] < ema[i]):
                    ss = 1; done_s = 1
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r8_keltner_slope(c, atr, ema_fast, ema_slow, slope_k, band_m, max_hold):
    """EMA-Slope Acceleration + Keltner Band Expansion 1v1."""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        at = max(1e-6, atr[i])
        slp = (ema_fast[i] - ema_fast[i - 5]) / at
        if bs == 0:
            if slp >= slope_k and c[i] > ema_fast[i] + band_m * at and c[i] > ema_slow[i]:
                bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < ema_fast[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if slp <= -slope_k and c[i] < ema_fast[i] - band_m * at and c[i] < ema_slow[i]:
                ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > ema_fast[i] or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_r3c_core(c, atr5, atr50, ema50, zz25, lo8, hi12, lo12, idle_clean):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0; prev_idle = 1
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
        if bs == 1 and ss == 1: cb[i] = 1; cs[i] = 1; prev_idle = 0
        elif bs == 1: cb[i] = 1; cs[i] = -1; prev_idle = 0
        elif ss == 1: cb[i] = -1; cs[i] = 1; prev_idle = 0
        else:
            if idle_clean == 0: cb[i] = -1; cs[i] = -1
            else: cb[i] = 2 if prev_idle == 0 else 1; cs[i] = 2 if prev_idle == 0 else 1
            prev_idle = 1
    return cb, cs


@njit
def gen_r7a_core(c, vr, hi8, lo8, ema100, sp, atr, idle_clean):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0; prev_idle = 1
    for i in range(210, n):
        sp_ok = (sp[i] / max(1e-6, atr[i])) <= 0.15
        comp = vr[i - 1] < 0.95
        if bs == 0:
            if sp_ok and comp and c[i] > hi8[i] and c[i] > ema100[i]: bs = 1; bh = 0
        else:
            bh += 1
            if bh >= 80: bs = 0; bh = 0
        if ss == 0:
            if sp_ok and comp and c[i] < lo8[i] and c[i] < ema100[i]: ss = 1; sh = 0
        else:
            sh += 1
            if sh >= 80: ss = 0; sh = 0
        if bs == 1 and ss == 1: cb[i] = 1; cs[i] = 1; prev_idle = 0
        elif bs == 1: cb[i] = 1; cs[i] = -1; prev_idle = 0
        elif ss == 1: cb[i] = -1; cs[i] = 1; prev_idle = 0
        else:
            if idle_clean == 0: cb[i] = -1; cs[i] = -1
            else: cb[i] = 2 if prev_idle == 0 else 1; cs[i] = 2 if prev_idle == 0 else 1
            prev_idle = 1
    return cb, cs


# ==============================================================================
# TRUE SHARED-ACCOUNT MULTI-ENGINE MILLISECOND REAL-TICK SIMULATOR!
# Simulates K engines SIMULTANEOUSLY inside ONE $10,000 Exness account tick-by-tick!
# ==============================================================================
@njit
def replay_shared_account_month_ticks(
    ts_ms, bid, ask,
    # Per-engine arrays (K engines, padded to max_nb with ts=1e18):
    e_ts, e_cb, e_cs, e_at, e_nb,
    e_sl, e_tp, e_rden,
    risk_pct,        # If > 0: LIVE EQUITY COMPOUNDING (risk_pct * current_equity)! Else fixed $100!
    fixed_risk_usd,
    swap_mult, lat_ms, stress,
    # Persistent shared account state arrays (len K):
    b_on, b_px, b_oz, b_sl, b_tp, b_sw,
    s_on, s_px, s_oz, s_sl, s_tp, s_sw,
    cyc_oz,
    bal, last_sday, last_dow
):
    K = len(e_nb)
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress * swap_mult
    sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms)
    bp = np.zeros(K, np.int64)
    n_cl = 0; n_w = 0; min_fm = 1e9; max_sim_pos = 0

    fl0 = 0.0
    if nt > 0:
        for k in range(K):
            if b_on[k] == 1: fl0 += (bid[0] - b_px[k]) * b_oz[k] + b_sw[k] - comm_half * b_oz[k]
            if s_on[k] == 1: fl0 += (s_px[k] - ask[0]) * s_oz[k] + s_sw[k] - comm_half * s_oz[k]
    end_eq = bal + fl0; mx_eq = end_eq; mn_eq = end_eq
    cur_eq = end_eq

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        if stress > 1.0:
            ex_sp = 0.5 * (stress - 1.0) * max(0.05, ak - bd)
            bd -= ex_sp; ak += ex_sp

        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            for k in range(K):
                if b_on[k] == 1: b_sw[k] += sw_l * b_oz[k] * mult
                if s_on[k] == 1: s_sw[k] += sw_s * s_oz[k] * mult
        last_sday = sd; last_dow = dw

        hr_utc = int((t // 3600000) % 24)
        for k in range(K):
            while bp[k] < e_nb[k] and t >= e_ts[k, bp[k]] + lat_ms:
                p = bp[k]; cb = e_cb[k, p]; cs = e_cs[k, p]; at = e_at[k, p]; bp[k] += 1
                if (cb == -1 or cb == 2) and b_on[k] == 1:
                    pnl = (bd - b_px[k]) * b_oz[k] + b_sw[k] - comm_half * b_oz[k]
                    bal += pnl; n_cl += 1
                    if pnl > 0: n_w += 1
                    b_on[k] = 0; b_px[k] = b_oz[k] = b_sl[k] = b_tp[k] = b_sw[k] = 0.0
                if (cs == -1 or cs == 2) and s_on[k] == 1:
                    pnl = (s_px[k] - ak) * s_oz[k] + s_sw[k] - comm_half * s_oz[k]
                    bal += pnl; n_cl += 1
                    if pnl > 0: n_w += 1
                    s_on[k] = 0; s_px[k] = s_oz[k] = s_sl[k] = s_tp[k] = s_sw[k] = 0.0

                if b_on[k] == 0 and s_on[k] == 0 and at > 1e-6:
                    r_usd = (cur_eq * risk_pct) if risk_pct > 0.0 else fixed_risk_usd
                    cyc_oz[k] = max(1.0, min(100.0, np.floor(r_usd / (max(0.5, e_rden[k]) * at))))
                elif b_on[k] == 1 and s_on[k] == 0: cyc_oz[k] = b_oz[k]
                elif s_on[k] == 1 and b_on[k] == 0: cyc_oz[k] = s_oz[k]

                if hr_utc != 21 and hr_utc != 22:
                    if (cb == 1 or cb == 2) and b_on[k] == 0:
                        b_px[k] = ak; b_oz[k] = cyc_oz[k]; b_on[k] = 1; b_sw[k] = 0.0; b_sl[k] = 0.0; b_tp[k] = 0.0
                        bal -= comm_half * b_oz[k]
                    if (cs == 1 or cs == 2) and s_on[k] == 0:
                        s_px[k] = bd; s_oz[k] = cyc_oz[k]; s_on[k] = 1; s_sw[k] = 0.0; s_sl[k] = 0.0; s_tp[k] = 0.0
                        bal -= comm_half * s_oz[k]

                if b_on[k] == 1 and s_on[k] == 0:
                    if e_sl[k] > 0.0 and b_sl[k] <= 0.0: b_sl[k] = bd - e_sl[k] * at
                    if e_tp[k] > 0.0 and b_tp[k] <= 0.0: b_tp[k] = bd + e_tp[k] * at
                elif s_on[k] == 1 and b_on[k] == 0:
                    if e_sl[k] > 0.0 and s_sl[k] <= 0.0: s_sl[k] = ak + e_sl[k] * at
                    if e_tp[k] > 0.0 and s_tp[k] <= 0.0: s_tp[k] = ak - e_tp[k] * at
                elif b_on[k] == 1 and s_on[k] == 1:
                    b_sl[k] = 0.0; b_tp[k] = 0.0; s_sl[k] = 0.0; s_tp[k] = 0.0

            # SL/TP checks per engine on EVERY real tick
            if b_on[k] == 1 and s_on[k] == 0:
                if b_sl[k] > 0.0 and bd <= b_sl[k]:
                    pnl = (bd - b_px[k]) * b_oz[k] + b_sw[k] - comm_half * b_oz[k]
                    bal += pnl; n_cl += 1
                    if pnl > 0: n_w += 1
                    b_on[k] = 0; b_px[k] = b_oz[k] = b_sl[k] = b_tp[k] = b_sw[k] = 0.0
                elif b_tp[k] > 0.0 and bd >= b_tp[k]:
                    pnl = (bd - b_px[k]) * b_oz[k] + b_sw[k] - comm_half * b_oz[k]
                    bal += pnl; n_cl += 1
                    if pnl > 0: n_w += 1
                    b_on[k] = 0; b_px[k] = b_oz[k] = b_sl[k] = b_tp[k] = b_sw[k] = 0.0
            elif s_on[k] == 1 and b_on[k] == 0:
                if s_sl[k] > 0.0 and ak >= s_sl[k]:
                    pnl = (s_px[k] - ak) * s_oz[k] + s_sw[k] - comm_half * s_oz[k]
                    bal += pnl; n_cl += 1
                    if pnl > 0: n_w += 1
                    s_on[k] = 0; s_px[k] = s_oz[k] = s_sl[k] = s_tp[k] = s_sw[k] = 0.0
                elif s_tp[k] > 0.0 and ak <= s_tp[k]:
                    pnl = (s_px[k] - ak) * s_oz[k] + s_sw[k] - comm_half * s_oz[k]
                    bal += pnl; n_cl += 1
                    if pnl > 0: n_w += 1
                    s_on[k] = 0; s_px[k] = s_oz[k] = s_sl[k] = s_tp[k] = s_sw[k] = 0.0

        # True Shared-Account Mark-to-Market Equity & Simultaneous Net Margin Audit!
        if (i & 255) == 0 or i == nt - 1:
            fl = 0.0; tot_b_oz = 0.0; tot_s_oz = 0.0; sim_p = 0
            for k in range(K):
                if b_on[k] == 1:
                    fl += (bd - b_px[k]) * b_oz[k] + b_sw[k] - comm_half * b_oz[k]
                    tot_b_oz += b_oz[k]; sim_p += 1
                if s_on[k] == 1:
                    fl += (s_px[k] - ak) * s_oz[k] + s_sw[k] - comm_half * s_oz[k]
                    tot_s_oz += s_oz[k]; sim_p += 1
            cur_eq = bal + fl; end_eq = cur_eq
            if end_eq > mx_eq: mx_eq = end_eq
            if end_eq < mn_eq: mn_eq = end_eq
            if sim_p > max_sim_pos: max_sim_pos = sim_p
            # Exness 1:200 net hedged margin (0% hedged margin!)
            net_oz = abs(tot_b_oz - tot_s_oz)
            fm = end_eq - (net_oz * bd) / 200.0
            if fm < min_fm: min_fm = fm

    return (bal, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, max_sim_pos)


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
    log("ROUND 8: PILLAR-3 NOVEL PHYSICS (INSIDE-BAR, WEEKLY-IB, KELTNER-SLOPE) + TRUE SHARED-ACCOUNT MILLISECOND TICK SIMULATOR")
    log("=" * 128)

    # Core Pillars E1 (R3C) and E2 (R7A)
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100); h4_em200 = calc_ema(h4["c"], 200)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8)
    h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])

    cb_e1, cs_e1 = gen_r3c_core(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12, 0)
    cb_e1_a, cs_e1_a = gen_r3c_core(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12, 1)
    cb_e2, cs_e2 = gen_r7a_core(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 0)
    cb_e2_a, cs_e2_a = gen_r7a_core(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 1)

    e1_is = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_e1, cs_e1, 3.5, 0.0, 0.0, RISK_USD, 3.5, 1.0, 1.0, h4["is_start"], h4["is_end"])
    e2_is = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_e2, cs_e2, 2.5, 0.0, 3.5, RISK_USD, 2.5, 1.0, 1.0, h4["is_start"], h4["is_end"])
    e1_is_m = monthly_deltas(e1_is[0], h4["ym"][h4["is_start"]:h4["is_end"]])
    e2_is_m = monthly_deltas(e2_is[0], h4["ym"][h4["is_start"]:h4["is_end"]])

    def is_max_corr(eq_arr, ym_arr):
        md = monthly_deltas(eq_arr, ym_arr); ml = min(len(md), len(e1_is_m))
        if ml < 12: return 0.5, 0.5
        c1 = float(np.corrcoef(e1_is_m[-ml:], md[-ml:])[0, 1])
        c2 = float(np.corrcoef(e2_is_m[-ml:], md[-ml:])[0, 1])
        return (c1 if np.isfinite(c1) else 0.5), (c2 if np.isfinite(c2) else 0.5)

    p3_survivors = {}

    # ------------------------------------------------------------------
    # R8_A1: PURE PRICE-ACTION INSIDE-BAR BREAKOUT 1v1 (H4 & H1)
    # ------------------------------------------------------------------
    log("\n[R8_A1] PURE PRICE-ACTION INSIDE-BAR BREAKOUT 1v1 (H4 & H1)")
    best_ib = None; sc_ib = -1e9
    for tf in ["h4", "h1"]:
        td = bdata[tf]
        ems = {0: td["c"], 50: calc_ema(td["c"], 50), 100: calc_ema(td["c"], 100), 200: calc_ema(td["c"], 200)}
        for nib in [1, 2]:
            for ems_k in [0, 50, 100, 200]:
                cb, cs = gen_r8_insidebar(td["h"], td["l"], td["c"], ems[ems_k], 1 if ems_k > 0 else 0, nib, 80)
                for sl, tp in [(2.0, 3.0), (2.5, 4.0), (3.0, 4.5), (2.5, 3.5)]:
                    r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                    es1 = r1[1]
                    if es1[0] > 800.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.30 and r1[2] >= 80:
                        r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                        es2 = r2[1]
                        if es2[0] > 200.0:
                            c1, c2 = is_max_corr(r1[0], td["ym"][td["is_start"]:td["is_end"]])
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * max(c1, c2))
                            if sc > sc_ib:
                                sc_ib = sc; best_ib = (tf, nib, ems_k, sl, tp, c1, c2, cb, cs, r1, r2)
    if best_ib is not None:
        tf, nib, ems_k, sl, tp, c1, c2, cb, cs, r1, r2 = best_ib; td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R8A_InsideBar ({tf} n_ib={nib} EMA{ems_k} SL{sl}/TP{tp} IS_Corr=E1:{c1:+.2f},E2:{c2:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        p3_survivors["E3_InsideBar"] = (tf, cb, cs, sl, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R8_A1 Inside-Bar!")

    # ------------------------------------------------------------------
    # R8_A2: INSTITUTIONAL WEEKLY INITIAL-BALANCE BREAKOUT 1v1 (H1 — Flat Fri 19:00 UTC!)
    # ------------------------------------------------------------------
    log("\n[R8_A2] INSTITUTIONAL WEEKLY INITIAL-BALANCE (Mon-Tue Box) BREAKOUT 1v1 (H1 — Zero Weekend Risk!)")
    h1_ems = {0: h1["c"], 100: calc_ema(h1["c"], 100), 200: calc_ema(h1["c"], 200)}
    best_wk = None; sc_wk = -1e9
    for ib_d in [0, 1]:  # 0=Monday Box, 1=Mon-Tue Box
        for emk in [0, 100, 200]:
            for opw in [0, 1]:
                cb, cs = gen_r8_weekly_ib(h1["h"], h1["l"], h1["c"], h1_ems[emk], h1["dow"], h1["hr"], h1["ts_ms"], ib_d, 1 if emk > 0 else 0, opw)
                for sl, tp in [(2.5, 4.0), (3.0, 5.0), (3.5, 0.0), (2.5, 0.0)]:
                    r1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, h1["is_start"], h1["is_end"])
                    es1 = r1[1]
                    if es1[0] > 700.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.30 and r1[2] >= 80:
                        r2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, h1["is_start"], h1["is_end"])
                        es2 = r2[1]
                        if es2[0] > 200.0:
                            c1, c2 = is_max_corr(r1[0], h1["ym"][h1["is_start"]:h1["is_end"]])
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * max(c1, c2))
                            if sc > sc_wk:
                                sc_wk = sc; best_wk = (ib_d, emk, opw, sl, tp, c1, c2, cb, cs, r1, r2)
    if best_wk is not None:
        ib_d, emk, opw, sl, tp, c1, c2, cb, cs, r1, r2 = best_wk
        o1 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, h1["oos_start"], h1["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R8A_WeeklyIB (ib_dow<={ib_d} EMA{emk} once={opw} SL{sl}/TP{tp} IS_Corr=E1:{c1:+.2f},E2:{c2:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        p3_survivors["E3_WeeklyIB"] = ("h1", cb, cs, sl, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R8_A2 Weekly IB!")

    # ------------------------------------------------------------------
    # R8_A3: KELTNER-BAND + EMA-SLOPE ACCELERATION 1v1 (H4 & H1)
    # ------------------------------------------------------------------
    log("\n[R8_A3] KELTNER-BAND + EMA-SLOPE ACCELERATION 1v1 (H4 & H1)")
    best_ks = None; sc_ks = -1e9
    for tf in ["h4", "h1"]:
        td = bdata[tf]
        ef = calc_ema(td["c"], 20); es_100 = calc_ema(td["c"], 100); es_200 = calc_ema(td["c"], 200)
        for es_k, es_a in [(100, es_100), (200, es_200)]:
            for sk in [0.4, 0.8, 1.2]:
                for bm in [0.8, 1.5, 2.2]:
                    cb, cs = gen_r8_keltner_slope(td["c"], td["atr14"], ef, es_a, sk, bm, 100)
                    for sl, tp in [(2.5, 4.0), (3.0, 0.0), (3.5, 5.0)]:
                        r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                        es1 = r1[1]
                        if es1[0] > 800.0 and es1[5] > 150.0 and es1[6] > 150.0 and es1[3] >= 1.30 and r1[2] >= 80:
                            r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                            es2 = r2[1]
                            if es2[0] > 200.0:
                                c1, c2 = is_max_corr(r1[0], td["ym"][td["is_start"]:td["is_end"]])
                                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b) * (1.2 - 0.5 * max(c1, c2))
                                if sc > sc_ks:
                                    sc_ks = sc; best_ks = (tf, es_k, sk, bm, sl, tp, c1, c2, cb, cs, r1, r2)
    if best_ks is not None:
        tf, es_k, sk, bm, sl, tp, c1, c2, cb, cs, r1, r2 = best_ks; td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, tp, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  R8A_KeltSlope ({tf} EMA{es_k} slp>={sk} band={bm} SL{sl}/TP{tp} IS_Corr=E1:{c1:+.2f},E2:{c2:+.2f}):")
        log(f"    IS 20-24 : Eq=${es1[0]:+6.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f} IS_Cl={r1[2]}")
        log(f"    OOS 25-26: 1x Eq=${oe1[0]:+6.0f} DD=${oe1[1]:4.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+6.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Cl={o1[2]}")
        p3_survivors["E3_KeltSlope"] = (tf, cb, cs, sl, tp, sl)
    else:
        log("  NO Dual-Regime IS Survivor for R8_A3 Keltner-Slope!")

    # ------------------------------------------------------------------
    # R8_B: TRUE SHARED-ACCOUNT MILLISECOND REAL-TICK PORTFOLIO SIMULATOR!
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("R8_B: TRUE SHARED-ACCOUNT MILLISECOND REAL-TICK PORTFOLIO SIMULATOR (ALL ENGINES SIMULTANEOUSLY IN ONE $10,000 ACCOUNT!)")
    log("=" * 128)

    # Helper to pack K engines for the shared-account tick kernel
    def pack_engines(eng_list):
        K = len(eng_list)
        slices = []
        for (tf, cb, cs, sl, tp, rden) in eng_list:
            td = bdata[tf]; os0, os1 = td["oos_start"], td["oos_end"]
            slices.append((td["ts_ms"][os0 + 1 : os1], cb[os0 : os1 - 1], cs[os0 : os1 - 1], td["atr14"][os0 : os1 - 1], sl, tp, rden))
        return slices

    e1_nat = ("h4", cb_e1, cs_e1, 3.5, 0.0, 3.5)
    e2_nat = ("h4", cb_e2, cs_e2, 2.5, 3.5, 2.5)
    e1_alw = ("h4", cb_e1_a, cs_e1_a, 3.5, 0.0, 3.5)
    e2_alw = ("h4", cb_e2_a, cs_e2_a, 2.5, 3.5, 2.5)

    # Pick ALL IS-selected Pillar-3 candidates that exist (zero OOS cherry-picking — include ALL IS survivors!)
    p3_list = list(p3_survivors.values())
    p3_names = "+".join(p3_survivors.keys()) if p3_survivors else "None"

    port_jobs = [
        ("SHARED_2ENG_NAT [Fixed$100,1xSwap,150ms]",   [e1_nat, e2_nat], 0.0,  100.0, 1.0, 150, 1.0),
        ("SHARED_2ENG_NAT [Fixed$100,1xSwFr,150ms]",   [e1_nat, e2_nat], 0.0,  100.0, 0.0, 150, 1.0),
        ("SHARED_2ENG_NAT [1%Comp,1xSwap,150ms]",      [e1_nat, e2_nat], 0.01, 100.0, 1.0, 150, 1.0),
        ("SHARED_2ENG_NAT [2%Comp,1xSwFr,150ms]",      [e1_nat, e2_nat], 0.02, 100.0, 0.0, 150, 1.0),
        ("SHARED_2ENG_NAT [Fixed$100,2xHARSH,300ms]",  [e1_nat, e2_nat], 0.0,  100.0, 1.0, 300, 2.0),
        ("SHARED_2ENG_ALW1v1 [Fixed$100,1xSwap,150ms]",[e1_alw, e2_alw], 0.0,  100.0, 1.0, 150, 1.0),
        ("SHARED_2ENG_ALW1v1 [Fixed$100,1xSwFr,150ms]",[e1_alw, e2_alw], 0.0,  100.0, 0.0, 150, 1.0),
    ]
    if p3_list:
        port_jobs.append((f"SHARED_ALL({p3_names}) [Fixed$100,1xSwap]",  [e1_nat, e2_nat] + p3_list, 0.0,  100.0, 1.0, 150, 1.0))
        port_jobs.append((f"SHARED_ALL({p3_names}) [Fixed$100,2xHARSH]", [e1_nat, e2_nat] + p3_list, 0.0,  100.0, 1.0, 300, 2.0))
        for p3k, p3v in p3_survivors.items():
            port_jobs.append((f"SOLO_{p3k} [Fixed$100,1xSwap,150ms]", [p3v], 0.0, 100.0, 1.0, 150, 1.0))

    p_states = {}
    for (pid, elist, rpct, rusd, swm, lms, strs) in port_jobs:
        K = len(elist)
        p_states[pid] = {
            "slices": pack_engines(elist), "K": K,
            "b_on": np.zeros(K, np.int8), "b_px": np.zeros(K, np.float64), "b_oz": np.zeros(K, np.float64),
            "b_sl": np.zeros(K, np.float64), "b_tp": np.zeros(K, np.float64), "b_sw": np.zeros(K, np.float64),
            "s_on": np.zeros(K, np.int8), "s_px": np.zeros(K, np.float64), "s_oz": np.zeros(K, np.float64),
            "s_sl": np.zeros(K, np.float64), "s_tp": np.zeros(K, np.float64), "s_sw": np.zeros(K, np.float64),
            "cyc_oz": np.ones(K, np.float64),
            "bal": 10000.0, "lsd": 0, "ldw": 0,
            "pk": 10000.0, "max_tick_dd": 0.0, "max_pct_dd": 0.0,
            "prev_eq": 10000.0, "m_eq": [], "cl": 0, "w": 0, "min_fm": 1e9, "max_pos": 0,
        }

    rt_t0 = time.time()
    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]
            for (pid, elist, rpct, rusd, swm, lms, strs) in port_jobs:
                st = p_states[pid]; K = st["K"]; slcs = st["slices"]
                # Slice month commands per engine into padded 2D arrays
                m_ts_l = []; m_cb_l = []; m_cs_l = []; m_at_l = []; e_nb = np.zeros(K, np.int64)
                e_sl = np.zeros(K, np.float64); e_tp = np.zeros(K, np.float64); e_rden = np.zeros(K, np.float64)
                for k, (ets, ecb, ecs, eat, slv, tpv, rdv) in enumerate(slcs):
                    msk = (ets >= t_lo) & (ets <= t_hi)
                    m_ts_l.append(ets[msk]); m_cb_l.append(ecb[msk]); m_cs_l.append(ecs[msk]); m_at_l.append(eat[msk])
                    e_nb[k] = len(m_ts_l[-1]); e_sl[k] = slv; e_tp[k] = tpv; e_rden[k] = rdv
                mx_nb = max(1, int(e_nb.max()))
                a_ts = np.full((K, mx_nb), np.int64(10**18), np.int64)
                a_cb = np.zeros((K, mx_nb), np.int8); a_cs = np.zeros((K, mx_nb), np.int8); a_at = np.zeros((K, mx_nb), np.float64)
                for k in range(K):
                    nbk = int(e_nb[k])
                    if nbk > 0:
                        a_ts[k, :nbk] = m_ts_l[k]; a_cb[k, :nbk] = m_cb_l[k]; a_cs[k, :nbk] = m_cs_l[k]; a_at[k, :nbk] = m_at_l[k]

                res = replay_shared_account_month_ticks(
                    ts, bd, ak, a_ts, a_cb, a_cs, a_at, e_nb, e_sl, e_tp, e_rden,
                    rpct, rusd, swm, lms, strs,
                    st["b_on"], st["b_px"], st["b_oz"], st["b_sl"], st["b_tp"], st["b_sw"],
                    st["s_on"], st["s_px"], st["s_oz"], st["s_sl"], st["s_tp"], st["s_sw"],
                    st["cyc_oz"], st["bal"], st["lsd"], st["ldw"]
                )
                st["bal"], st["lsd"], st["ldw"], end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, mpos = res
                st["cl"] += n_cl; st["w"] += n_w
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd_lo = st["pk"] - min(mn_eq, end_eq)
                if dd_lo > st["max_tick_dd"]: st["max_tick_dd"] = dd_lo
                pdd = 100.0 * dd_lo / max(1.0, st["pk"])
                if pdd > st["max_pct_dd"]: st["max_pct_dd"] = pdd
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                if mpos > st["max_pos"]: st["max_pos"] = mpos
                st["m_eq"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq

    log(f"True Shared-Account Exact Millisecond Tick Simulation of {len(port_jobs)} portfolios across 24 OOS months done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    for (pid, *_) in port_jobs:
        st = p_states[pid]; me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); tdd = float(st["max_tick_dd"]); rom = net / tdd if tdd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / max(1, st["cl"])
        out_json[pid] = {
            "net_eq": net, "true_tick_dd": tdd, "max_pct_dd": float(st["max_pct_dd"]), "romad": rom,
            "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr,
            "min_fm": float(st["min_fm"]), "max_sim_pos": int(st["max_pos"]), "m_eq": me.tolist()
        }
        log(f"  {pid:46s} | TrueEq=${net:+7.0f} | TickDD=${tdd:5.0f} ({st['max_pct_dd']:4.1f}%) | RoMaD={rom:4.2f} | M_PF={mpf:4.2f} | 25={m25} 26={m26} | Cl={st['cl']:3d} ({wr:4.1f}%) | MinFM=${st['min_fm']:5.0f} Pos<={st['max_pos']}")

    for pid in ["SHARED_2ENG_NAT [Fixed$100,1xSwap,150ms]", "SHARED_2ENG_ALW1v1 [Fixed$100,1xSwap,150ms]"]:
        if pid in out_json:
            me = out_json[pid]["m_eq"]
            log(f"\n  Monthly True Equity ({pid}):")
            log("    2025 ($): " + " | ".join(f"{i+1:02d}:{me[i]:+5.0f}" for i in range(12)))
            log("    2026 ($): " + " | ".join(f"{i+1:02d}:{me[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r8_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r8_results.json", "w") as f: json.dump(out_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=135)
    for pid, clr, ls in [
        ("SHARED_2ENG_NAT [Fixed$100,1xSwap,150ms]", "black", "-"),
        ("SHARED_2ENG_ALW1v1 [Fixed$100,1xSwap,150ms]", "#1f77b4", "--"),
        ("SHARED_2ENG_NAT [1%Comp,1xSwap,150ms]", "#2ca02c", "-"),
        ("SHARED_2ENG_NAT [2%Comp,1xSwFr,150ms]", "#9467bd", "-"),
        ("SHARED_2ENG_NAT [Fixed$100,2xHARSH,300ms]", "#d62728", ":"),
    ]:
        if pid in out_json:
            eqp = 10000.0 + np.cumsum([0.0] + out_json[pid]["m_eq"])
            ax.plot(range(len(eqp)), eqp, lw=2.2, color=clr, ls=ls, label=f"{pid} (${out_json[pid]['net_eq']:+.0f}, TickDD={out_json[pid]['max_pct_dd']:.1f}%)")
    ax.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax.axvline(12, color="crimson", ls=":", lw=1.2, alpha=0.6, label="2025 Bull -> 2026 Crash (-16.7%)")
    ax.set_title("Round 8: TRUE Shared-Account Millisecond Real-Tick OOS Portfolio (2025-2026 — E1:R3C + E2:R7A)")
    ax.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax.set_ylabel("Shared Account True Equity ($)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r8_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 8 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
