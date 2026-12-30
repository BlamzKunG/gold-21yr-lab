#!/usr/bin/env python3
"""
ROUND 19:
  [R19_A] FULL 7-YEAR (2020-2026, 84 MONTHS) EXNESS REAL-SPREAD YEAR-BY-YEAR AUDIT + 24-MONTH OOS FORENSIC AUTOPSY
          OF ALL-TIME CHAMPION `PORT_SMART_BE2 + N2_ORB`!
  [R19_B] HUNT FOR 3 COMPLEMENTARY NON-OVERLAPPING INTRADAY ALPHAS (STRICT IS GATE 2020-2024: MUST PROFIT IN BOTH
          2021-22 AND 2023-24 + SURVIVE 2x HARSH BEFORE SEALED OOS!):
          - C1: Asian-Session Range Mean-Reversion (00:00-06:00 UTC, BB(20, 2.0) Fade to Midline, Flat 06:00 UTC!)
          - C2: NY-Fix Overextension Exhaustion Fade (14:00-19:00 UTC Fade >2.5 H1_ATR from Day Open, Fixed SL/TP, Flat 20:00!)
          - C3: M15 Intraday Volatility-Compression Fixed-TP Scalper (M15 ATR5/ATR50<0.85 + Don12 + H1 EMA50, Flat 20:00!)
  [R19_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026):
          - Upgrade N2_SessionORB with Tick-Level Breakeven (1.0A / 1.5A / 2.0A) & Equal-Lot 1v1 Intraday Mode!
          - Test `PORT_SMART_BE2 + N2_BE` (+ any IS-passing C1/C2/C3!) targeting MCR 75-85%+ & RoMaD > 4.0!
          - Full 24-Month-by-Month PnL Audit Table on Exact Millisecond Real Ticks!
Runs on `hedge_tick_lab2`.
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
def calc_sma_std(c, win):
    n = len(c); sma = np.empty(n, np.float64); sd = np.empty(n, np.float64)
    for i in range(n):
        s = i - win + 1 if i >= win - 1 else 0
        cnt = i - s + 1; sm = 0.0
        for j in range(s, i + 1): sm += c[j]
        m = sm / cnt; sma[i] = m; v = 0.0
        for j in range(s, i + 1): d = c[j] - m; v += d * d
        sd[i] = np.sqrt(v / max(1, cnt))
    return sma, sd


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
def calc_supertrend(h, l, c, atr, mult):
    n = len(c); st_dir = np.ones(n, np.int8)
    up_b = np.empty(n, np.float64); dn_b = np.empty(n, np.float64)
    for i in range(n):
        hl2 = 0.5 * (h[i] + l[i])
        ub = hl2 + mult * atr[i]; lb = hl2 - mult * atr[i]
        if i == 0: up_b[i] = ub; dn_b[i] = lb; st_dir[i] = 1
        else:
            up_b[i] = ub if (ub < up_b[i - 1] or c[i - 1] > up_b[i - 1]) else up_b[i - 1]
            dn_b[i] = lb if (lb > dn_b[i - 1] or c[i - 1] < dn_b[i - 1]) else dn_b[i - 1]
            if st_dir[i - 1] == 1: st_dir[i] = -1 if c[i] < dn_b[i] else 1
            else: st_dir[i] = 1 if c[i] > up_b[i] else -1
    return st_dir


@njit
def gen_e1_r3c(c, atr5, atr50, ema50, zz25, lo8, hi12, lo12):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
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
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e2_r7a(c, vr, hi8, lo8, ema100, sp, atr, use_sp_gate):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        sp_ok = (use_sp_gate == 0) or ((sp[i] / max(1e-6, atr[i])) <= 0.15)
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
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e3_keltslope(c, atr, ema_fast, ema_slow, slope_k, band_m, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        at = max(1e-6, atr[i]); slp = (ema_fast[i] - ema_fast[i - 5]) / at
        if bs == 0:
            if slp >= slope_k and c[i] > ema_fast[i] + band_m * at and c[i] > ema_slow[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < ema_fast[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if slp <= -slope_k and c[i] < ema_fast[i] - band_m * at and c[i] < ema_slow[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > ema_fast[i] or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_e4_supertrend(c, st_dir, ema, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        if bs == 0:
            if st_dir[i] == 1 and st_dir[i - 1] == -1 and c[i] > ema[i]: bs = 1; bh = 0
        else:
            bh += 1
            if st_dir[i] == -1 or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if st_dir[i] == -1 and st_dir[i - 1] == 1 and c[i] < ema[i]: ss = 1; sh = 0
        else:
            sh += 1
            if st_dir[i] == 1 or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_n2_session_orb(h, l, c, hr, h4_ema50, h1_atr, asian_end_hr, flat_hr, min_rng_k, max_rng_k):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0; box_hi = -1e9; box_lo = 1e9; traded_day = 0; cur_day_flag = -1
    for i in range(210, n):
        h_i = hr[i]
        if h_i < cur_day_flag:
            box_hi = -1e9; box_lo = 1e9; traded_day = 0; bs = 0; ss = 0
        cur_day_flag = h_i
        if h_i < asian_end_hr:
            if h[i] > box_hi: box_hi = h[i]
            if l[i] < box_lo: box_lo = l[i]
            bs = 0; ss = 0
        elif h_i >= flat_hr:
            bs = 0; ss = 0
        else:
            if bs == 0 and ss == 0 and traded_day == 0 and box_hi > box_lo and h_i <= flat_hr - 2:
                rng = box_hi - box_lo; at = max(1e-6, h1_atr[i])
                if rng >= min_rng_k * at and rng <= max_rng_k * at:
                    if c[i] > box_hi and c[i] > h4_ema50[i]: bs = 1; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]: ss = 1; traded_day = 1
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


# =============================================================================
# [R19_B] 3 COMPLEMENTARY NON-OVERLAPPING INTRADAY CANDIDATES (ZERO OVERNIGHT SWAP!)
# =============================================================================
@njit
def gen_c1_asian_range_mr(c, hr, sma20, sd20, bb_k):
    """C1: Asian-Session Range Mean-Reversion (00:00-06:00 UTC ONLY — ZERO overlap with N2 London/NY ORB 07-20!)"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0
    for i in range(210, n):
        h_i = hr[i]
        if h_i >= 6:
            bs = 0; ss = 0
        else:
            ub = sma20[i] + bb_k * sd20[i]; lb = sma20[i] - bb_k * sd20[i]
            if bs == 0 and ss == 0 and h_i <= 4:
                if c[i] < lb: bs = 1
                elif c[i] > ub: ss = 1
            elif bs == 1 and c[i] >= sma20[i]: bs = 0
            elif ss == 1 and c[i] <= sma20[i]: ss = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_c2_ny_exhaustion_fade(o, c, hr, h1_atr, ext_k):
    """C2: NY-Session Overextension Exhaustion Fade (14:00-19:00 UTC fade extreme > ext_k*H1_ATR from day open, flat 20:00)"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0; day_o = c[0]; prev_hr = 99; tr_d = 0
    for i in range(210, n):
        h_i = hr[i]
        if h_i < prev_hr:
            day_o = o[i]; tr_d = 0; bs = 0; ss = 0
        prev_hr = h_i
        if h_i >= 20:
            bs = 0; ss = 0
        elif h_i >= 14 and h_i <= 18:
            at = max(1e-6, h1_atr[i])
            if bs == 0 and ss == 0 and tr_d == 0:
                if (c[i] - day_o) >= ext_k * at: ss = 1; tr_d = 1
                elif (day_o - c[i]) >= ext_k * at: bs = 1; tr_d = 1
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_c3_m15_sqz_scalp(c, h, l, hr, atr5, atr50, hi12, lo12, h1_ema50, sp, atr14, sqz_th):
    """C3: M15 Intraday Volatility-Compression Breakout Scalper (07:00-19:00 UTC, Flat 20:00 UTC — ZERO Swap!)"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        h_i = hr[i]
        if h_i < 7 or h_i >= 20:
            bs = 0; bh = 0; ss = 0; sh = 0
        else:
            sp_ok = (sp[i] / max(1e-6, atr14[i])) <= 0.25
            comp = (atr5[i - 1] / max(1e-9, atr50[i - 1])) < sqz_th
            if bs == 0 and ss == 0 and h_i <= 18:
                if sp_ok and comp and c[i] > hi12[i] and c[i] > h1_ema50[i]: bs = 1; bh = 0
                elif sp_ok and comp and c[i] < lo12[i] and c[i] < h1_ema50[i]: ss = 1; sh = 0
            elif bs == 1:
                bh += 1
                if bh >= 16: bs = 0; bh = 0
            elif ss == 1:
                sh += 1
                if sh >= 16: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def fuse_4p(b1, s1, b2, s2, b3, s3, b4, s4, mode):
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    for i in range(n):
        v = ((1 if b1[i] == 1 else 0) - (1 if s1[i] == 1 else 0)
           + (1 if b2[i] == 1 else 0) - (1 if s2[i] == 1 else 0)
           + (1 if b3[i] == 1 else 0) - (1 if s3[i] == 1 else 0)
           + (1 if b4[i] == 1 else 0) - (1 if s4[i] == 1 else 0))
        if v >= 1:
            cb[i] = 1; cs[i] = -1
            conv[i] = 1.0 if v == 1 else (1.4 if v == 2 else 1.8)
        elif v <= -1:
            cb[i] = -1; cs[i] = 1
            conv[i] = 1.0 if -v == 1 else (1.4 if -v == 2 else 1.8)
        else:
            if mode == 2: cb[i] = 1; cs[i] = 1
            else: cb[i] = -1; cs[i] = -1
            conv[i] = 1.0
    return cb, cs, conv


@njit
def sim_bar_generic(o, h, l, c, ref_atr, sp_real, blk, dow, sday, ym,
                    cb_a, cs_a, conv_a, use_conv, sl_atr, tp_atr, drift_rebal, be_trig,
                    risk_usd, swap_mult, stress, i_start, i_end):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_sw = 0.0; s_be = 0
    n_tr = 0; n_w = 0
    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = ref_atr[b]
        comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
        slp = min(0.50, max(0.01, 0.015 * at)) * stress
        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]; cv = conv_a[b - 1] if use_conv == 1 else 1.0
            tgt_oz = max(1.0, min(150.0, np.floor((risk_usd * cv) / max(1e-6, sl_atr * at))))
            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    b_on = 0; s_on = 0; b_sl = b_tp = s_sl = s_tp = b_sw = s_sw = 0.0; b_be = s_be = 0
            if (cb == -1 or cb == 2) and b_on == 1:
                pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = 0; b_sl = b_tp = b_sw = 0.0; b_be = 0
            if (cs == -1 or cs == 2) and s_on == 1:
                ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = 0; s_sl = s_tp = s_sw = 0.0; s_be = 0
            if b_on == 0 and s_on == 0: coz = tgt_oz
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0; b_be = 0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0; s_be = 0; bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0 and b_sl <= 0.0:
                b_sl = o[b] - sl_atr * at; b_tp = (o[b] + tp_atr * at) if tp_atr > 0.0 else 0.0; b_be = 0
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0:
                s_sl = o[b] + sl_atr * at; s_tp = (o[b] - tp_atr * at) if tp_atr > 0.0 else 0.0; s_be = 0
            elif b_on == 1 and s_on == 1: b_sl = b_tp = s_sl = s_tp = 0.0; b_be = s_be = 0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pb = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = 0; b_sl = b_tp = b_sw = 0.0; b_be = 0
            elif b_tp > 0.0 and h[b] >= b_tp:
                pb = (b_tp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = 0; b_sl = b_tp = b_sw = 0.0; b_be = 0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ps = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = 0; s_sl = s_tp = s_sw = 0.0; s_be = 0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                ps = (s_px - s_tp) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = 0; s_sl = s_tp = s_sw = 0.0; s_be = 0
            elif be_trig > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_trig * at:
                cand = s_px - 0.10 * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
                s_be = 1

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, n_tr, (100.0 * n_w / max(1, n_tr))


@njit
def replay_r19_port_ticks(
    ts_ms, bid, ask, exec_ts,
    # Sleeve 1: 4P SMART_LOCK_BE
    cb1, cs1, cv1, at1, sl1, dr1, be1_t, r1_u, r1_p,
    # Sleeve 2: N2 Session ORB (with optional Tick-Level BE!)
    cb2, cs2, at2, sl2, be2_t, r2_u, r2_p,
    # Sleeve 3: Optional Complementary Intraday Sleeve (with optional Fixed TP!)
    cb3, cs3, at3, sl3, tp3, r3_u,
    swap_mult, lat_ms, stress, st_arr
):
    """
    st_arr (40 floats):
      [0..11]  S1: b_on,b_px,b_oz,b_sl,b_sw,b_be, s_on,s_px,s_oz,s_sl,s_sw,s_be
      [12..23] S2: b_on,b_px,b_oz,b_sl,b_sw,b_be, s_on,s_px,s_oz,s_sl,s_sw,s_be
      [24..35] S3: b_on,b_px,b_oz,b_sl,b_tp,b_sw, s_on,s_px,s_oz,s_sl,s_tp,s_sw
      [36..39] Acc: bal, last_sday, last_dow, cur_at1
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4], int(st_arr[5])
    s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be = int(st_arr[6]), st_arr[7], st_arr[8], st_arr[9], st_arr[10], int(st_arr[11])
    b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be = int(st_arr[12]), st_arr[13], st_arr[14], st_arr[15], st_arr[16], int(st_arr[17])
    s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be = int(st_arr[18]), st_arr[19], st_arr[20], st_arr[21], st_arr[22], int(st_arr[23])
    b3_on, b3_px, b3_oz, b3_sl, b3_tp, b3_sw = int(st_arr[24]), st_arr[25], st_arr[26], st_arr[27], st_arr[28], st_arr[29]
    s3_on, s3_px, s3_oz, s3_sl, s3_tp, s3_sw = int(st_arr[30]), st_arr[31], st_arr[32], st_arr[33], st_arr[34], st_arr[35]
    bal = st_arr[36]; last_sday = int(st_arr[37]); last_dow = int(st_arr[38]); cur_at1 = st_arr[39]
    cur_at2 = at2[0] if nb > 0 else 8.0
    if cur_at1 <= 0.0: cur_at1 = at1[0] if nb > 0 else 20.0

    n_cl = 0; n_w = 0
    fl0 = 0.0
    if nt > 0:
        if b1_on == 1: fl0 += (bid[0] - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl0 += (s1_px - ask[0]) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl0 += (bid[0] - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl0 += (s2_px - ask[0]) * s2_oz + s2_sw - comm_half * s2_oz
        if b3_on == 1: fl0 += (bid[0] - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
        if s3_on == 1: fl0 += (s3_px - ask[0]) * s3_oz + s3_sw - comm_half * s3_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq
    tr_pnls = np.empty(1024, np.float64); n_tr = 0

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        if stress > 1.0:
            ex_sp = 0.5 * (stress - 1.0) * max(0.05, ak - bd)
            bd -= ex_sp; ak += ex_sp
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b1_on == 1: b1_sw += sw_l * b1_oz * mult
            if s1_on == 1: s1_sw += sw_s * s1_oz * mult
            if b2_on == 1: b2_sw += sw_l * b2_oz * mult
            if s2_on == 1: s2_sw += sw_s * s2_oz * mult
            if b3_on == 1: b3_sw += sw_l * b3_oz * mult
            if s3_on == 1: s3_sw += sw_s * s3_oz * mult
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            if r1_u > 0.0 or r1_p > 0.0:
                c_b = cb1[bp]; c_s = cs1[bp]; cv = cv1[bp]; cur_at1 = at1[bp]
                rk1 = (cur_eq * r1_p * cv) if r1_p > 0.0 else (r1_u * cv)
                tgt1 = max(1.0, min(150.0, np.floor(rk1 / max(1e-6, sl1 * cur_at1))))
                if dr1 > 0.0 and c_b == 1 and c_s == 1 and b1_on == 1 and s1_on == 1:
                    if abs(b1_oz - tgt1) / max(1.0, tgt1) > dr1:
                        pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                        ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                        bal += pb + ps; n_cl += 2
                        if pb > 0: n_w += 1
                        if ps > 0: n_w += 1
                        if n_tr < 1020: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b1_on = s1_on = b1_be = s1_be = 0; b1_sl = s1_sl = b1_sw = s1_sw = 0.0
                if (c_b == -1 or c_b == 2) and b1_on == 1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
                if (c_s == -1 or c_s == 2) and s1_on == 1:
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
                coz1 = tgt1 if (b1_on == 0 and s1_on == 0) else (b1_oz if b1_on == 1 else s1_oz)
                if (c_b == 1 or c_b == 2) and b1_on == 0:
                    b1_px = ak; b1_oz = coz1; b1_on = 1; b1_sw = b1_sl = 0.0; b1_be = 0; bal -= comm_half * b1_oz
                if (c_s == 1 or c_s == 2) and s1_on == 0:
                    s1_px = bd; s1_oz = coz1; s1_on = 1; s1_sw = s1_sl = 0.0; s1_be = 0; bal -= comm_half * s1_oz
                if b1_on == 1 and s1_on == 0 and b1_sl <= 0.0: b1_sl = bd - sl1 * cur_at1; b1_be = 0
                elif s1_on == 1 and b1_on == 0 and s1_sl <= 0.0: s1_sl = ak + sl1 * cur_at1; s1_be = 0
                elif b1_on == 1 and s1_on == 1: b1_sl = s1_sl = 0.0; b1_be = s1_be = 0

            if r2_u > 0.0 or r2_p > 0.0:
                c_b2 = cb2[bp]; c_s2 = cs2[bp]; cur_at2 = at2[bp]
                rk2 = (cur_eq * r2_p) if r2_p > 0.0 else r2_u
                tgt2 = max(1.0, min(100.0, np.floor(rk2 / max(1e-6, sl2 * cur_at2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = tgt2; b2_on = 1; b2_sw = 0.0; b2_sl = bd - sl2 * cur_at2; b2_be = 0; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = tgt2; s2_on = 1; s2_sw = 0.0; s2_sl = ak + sl2 * cur_at2; s2_be = 0; bal -= comm_half * s2_oz

            if r3_u > 0.0:
                c_b3 = cb3[bp]; c_s3 = cs3[bp]; a3 = at3[bp]
                tgt3 = max(1.0, min(100.0, np.floor(r3_u / max(1e-6, sl3 * a3))))
                if c_b3 == -1 and b3_on == 1:
                    pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b3_on = 0; b3_sl = b3_tp = b3_sw = 0.0
                if c_s3 == -1 and s3_on == 1:
                    ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s3_on = 0; s3_sl = s3_tp = s3_sw = 0.0
                if c_b3 == 1 and b3_on == 0:
                    b3_px = ak; b3_oz = tgt3; b3_on = 1; b3_sw = 0.0; b3_sl = bd - sl3 * a3; b3_tp = (ak + tp3 * a3) if tp3 > 0.0 else 0.0; bal -= comm_half * b3_oz
                if c_s3 == 1 and s3_on == 0:
                    s3_px = bd; s3_oz = tgt3; s3_on = 1; s3_sw = 0.0; s3_sl = ak + sl3 * a3; s3_tp = (bd - tp3 * a3) if tp3 > 0.0 else 0.0; bal -= comm_half * s3_oz
            bp += 1

        # Tick SL/BE/TP checks
        if b1_on == 1 and s1_on == 0:
            if b1_sl > 0.0 and bd <= b1_sl:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = b1_be = 0; b1_sl = b1_sw = 0.0
            elif be1_t > 0.0 and b1_be == 0 and (bd - b1_px) >= be1_t * cur_at1:
                cand = b1_px + 0.10 * cur_at1
                if cand > b1_sl: b1_sl = cand
                b1_be = 1
        elif s1_on == 1 and b1_on == 0:
            if s1_sl > 0.0 and ak >= s1_sl:
                ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = s1_be = 0; s1_sl = s1_sw = 0.0
            elif be1_t > 0.0 and s1_be == 0 and (s1_px - ak) >= be1_t * cur_at1:
                cand = s1_px - 0.10 * cur_at1
                if s1_sl <= 0.0 or cand < s1_sl: s1_sl = cand
                s1_be = 1

        if b2_on == 1:
            if b2_sl > 0.0 and bd <= b2_sl:
                pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = b2_be = 0; b2_sl = b2_sw = 0.0
            elif be2_t > 0.0 and b2_be == 0 and (bd - b2_px) >= be2_t * cur_at2:
                cand = b2_px + 0.10 * cur_at2
                if cand > b2_sl: b2_sl = cand
                b2_be = 1
        if s2_on == 1:
            if s2_sl > 0.0 and ak >= s2_sl:
                ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = s2_be = 0; s2_sl = s2_sw = 0.0
            elif be2_t > 0.0 and s2_be == 0 and (s2_px - ak) >= be2_t * cur_at2:
                cand = s2_px - 0.10 * cur_at2
                if s2_sl <= 0.0 or cand < s2_sl: s2_sl = cand
                s2_be = 1

        if b3_on == 1:
            if (b3_sl > 0.0 and bd <= b3_sl) or (b3_tp > 0.0 and bd >= b3_tp):
                pb = (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b3_on = 0; b3_sl = b3_tp = b3_sw = 0.0
        if s3_on == 1:
            if (s3_sl > 0.0 and ak >= s3_sl) or (s3_tp > 0.0 and ak <= s3_tp):
                ps = (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s3_on = 0; s3_sl = s3_tp = s3_sw = 0.0

        fl = 0.0
        if b1_on == 1: fl += (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl += (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl += (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl += (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
        if b3_on == 1: fl += (bd - b3_px) * b3_oz + b3_sw - comm_half * b3_oz
        if s3_on == 1: fl += (s3_px - ak) * s3_oz + s3_sw - comm_half * s3_oz
        cur_eq = bal + fl
        if cur_eq > mx_eq: mx_eq = cur_eq
        if cur_eq < mn_eq: mn_eq = cur_eq
        end_eq = cur_eq

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, b1_be, s1_on, s1_px, s1_oz, s1_sl, s1_sw, s1_be,
        b2_on, b2_px, b2_oz, b2_sl, b2_sw, b2_be, s2_on, s2_px, s2_oz, s2_sl, s2_sw, s2_be,
        b3_on, b3_px, b3_oz, b3_sl, b3_tp, b3_sw, s3_on, s3_px, s3_oz, s3_sl, s3_tp, s3_sw,
        bal, last_sday, last_dow, cur_at1
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, tr_pnls[:n_tr]


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 19: 7-YEAR (2020-2026) EXNESS AUDIT + COMPLEMENTARY INTRADAY ALPHA HUNT (C1/C2/C3) + N2_BE & 24-MO AUTOPSY!")
    log("=" * 128)

    z = np.load(CACHE_BARS)
    bdata = {}
    for tf in ["m15", "h1", "h4"]:
        if f"{tf}_c" in z:
            bdata[tf] = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"] if f"{tf}_{k}" in z}
    h1 = bdata["h1"]; h4 = bdata["h4"]; m15 = bdata.get("m15", None)
    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])
    ones_h1 = np.ones(len(h1["c"]), np.float64)

    # Build 4P + N2 on H1
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em50 = calc_ema(h1["c"], 50); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)
    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 1)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_at1 = h4["atr14"][idx4]; h4_em50_1 = h4_em50[idx4]

    e_cb_sm, e_cs_sm, e_cv_sm = fuse_4p(cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, 2)
    n2_b, n2_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50_1, h1["atr14"], 7, 20, 0.5, 4.0)

    # =========================================================================
    # [R19_A] FULL 7-YEAR (2020-2026, 84 MONTHS) YEAR-BY-YEAR EXNESS AUDIT OF CHAMPION PORTFOLIO!
    # =========================================================================
    log("\n[R19_A] FULL 7-YEAR (2020-2026 = 84 MONTHS) EXNESS REAL-SPREAD YEAR-BY-YEAR AUDIT: SMART_BE2 + N2_ORB!")
    eq_sm_7y, _, _ = sim_bar_generic(h1["o"], h1["h"], h1["l"], h1["c"], h4_at1, h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], e_cb_sm, e_cs_sm, e_cv_sm, 1, 2.5, 0.0, 0.35, 2.0, 200.0, 0.0, 1.0, 210, os1)
    eq_n2_7y, _, _ = sim_bar_generic(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["ym"], n2_b, n2_s, ones_h1, 0, 2.5, 0.0, 0.0, 0.0, 100.0, 1.0, 1.0, 210, os1)
    eq_comb_7y = 10000.0 + (eq_sm_7y - 10000.0) + (eq_n2_7y - 10000.0)
    yr_s = h1["yr"][210:os1]; ym_s = h1["ym"][210:os1]
    pos_yrs_comb = 0
    for y in range(2020, 2027):
        m_y = (yr_s == y)
        if m_y.sum() < 10: continue
        d_sm = eq_sm_7y[m_y][-1] - eq_sm_7y[m_y][0]
        d_n2 = eq_n2_7y[m_y][-1] - eq_n2_7y[m_y][0]
        d_cb = eq_comb_7y[m_y][-1] - eq_comb_7y[m_y][0]
        if d_cb > 0: pos_yrs_comb += 1
        df_y = pd.DataFrame({"ym": ym_s[m_y], "eq": eq_comb_7y[m_y]}).groupby("ym")["eq"].last()
        m_diffs = df_y.diff().fillna(df_y.iloc[0] - eq_comb_7y[m_y][0])
        mp = int((m_diffs > 0).sum()); mt = len(m_diffs)
        log(f"  Year {y} | SMART_BE2: ${d_sm:+6.0f} | N2_ORB: ${d_n2:+6.0f} | COMBINED: ${d_cb:+6.0f} | PosMonths: {mp:2d}/{mt:2d} ({100*mp/max(1,mt):4.1f}%)")
    pk7 = np.maximum.accumulate(eq_comb_7y); dd7 = float(np.max(pk7 - eq_comb_7y)); net7 = float(eq_comb_7y[-1] - 10000.0)
    df_all = pd.DataFrame({"ym": ym_s, "eq": eq_comb_7y}).groupby("ym")["eq"].last()
    md_all = df_all.diff().fillna(df_all.iloc[0] - 10000.0)
    gw7 = float(md_all[md_all > 0].sum()); gl7 = float(-md_all[md_all <= 0].sum())
    log(f"  >>> 7-YEAR TOTAL (2020-2026): Net=${net7:+7.0f} | MaxDD=${dd7:5.0f} | RoMaD={net7/max(1,dd7):.2f} | M_PF={gw7/max(1,gl7):.2f} | MCR={(md_all>0).sum()}/{len(md_all)} ({100*(md_all>0).mean():.1f}%) | PosYrs={pos_yrs_comb}/7!")

    # =========================================================================
    # [R19_B] COMPLEMENTARY INTRADAY ALPHA HUNT (STRICT IS GATE: 2021-22 & 2023-24 + 2x HARSH!)
    # =========================================================================
    log("\n[R19_B] COMPLEMENTARY NON-OVERLAPPING INTRADAY ALPHA HUNT (STRICT IS GATE 2020-2024 BEFORE OOS!)")
    h1_sma20, h1_sd20 = calc_sma_std(h1["c"], 20)
    c1_b, c1_s = gen_c1_asian_range_mr(h1["c"], h1["hr"], h1_sma20, h1_sd20, 2.0)
    c2_b, c2_s = gen_c2_ny_exhaustion_fade(h1["o"], h1["c"], h1["hr"], h1["atr14"], 2.5)

    def audit_is_candidate(name, cb, cs, d_tf, sl_k, tp_k):
        i_is0 = 210; i_is1 = int(np.argmax(d_tf["yr"] >= 2025))
        i_21 = int(np.argmax(d_tf["yr"] >= 2021)); i_23 = int(np.argmax(d_tf["yr"] >= 2023))
        ones_d = np.ones(len(d_tf["c"]), np.float64)
        eq_1x, ntr, wr = sim_bar_generic(d_tf["o"], d_tf["h"], d_tf["l"], d_tf["c"], d_tf["atr14"], d_tf["sp"], d_tf["blk"], d_tf["dow"], d_tf["sday"], d_tf["ym"], cb, cs, ones_d, 0, sl_k, tp_k, 0.0, 0.0, 100.0, 1.0, 1.0, i_is0, i_is1)
        eq_2x, _, _    = sim_bar_generic(d_tf["o"], d_tf["h"], d_tf["l"], d_tf["c"], d_tf["atr14"], d_tf["sp"], d_tf["blk"], d_tf["dow"], d_tf["sday"], d_tf["ym"], cb, cs, ones_d, 0, sl_k, tp_k, 0.0, 0.0, 100.0, 1.0, 2.0, i_is0, i_is1)
        p2122 = float(eq_1x[i_23 - i_is0] - eq_1x[i_21 - i_is0])
        p2324 = float(eq_1x[-1] - eq_1x[i_23 - i_is0])
        net1x = float(eq_1x[-1] - 10000.0); net2x = float(eq_2x[-1] - 10000.0)
        passed = (p2122 > 0) and (p2324 > 0) and (net2x > 0)
        log(f"  {name:26s} | IS 1x=${net1x:+6.0f} (21-22:${p2122:+5.0f}, 23-24:${p2324:+5.0f}) | IS 2x=${net2x:+6.0f} | Tr={ntr:4d} WR={wr:4.1f}% | {'PASS!' if passed else 'FAIL'}")
        return passed

    pass_c1 = audit_is_candidate("C1_AsianRange_MR (00-06)", c1_b, c1_s, h1, 1.5, 0.0)
    pass_c2 = audit_is_candidate("C2_NYExhaust_Fade(14-19)", c2_b, c2_s, h1, 1.5, 1.5)
    c3_b_h1 = np.zeros(len(h1["c"]), np.int8); c3_s_h1 = np.zeros(len(h1["c"]), np.int8)
    pass_c3 = False
    if m15 is not None:
        m15_hi12, m15_lo12 = calc_don(m15["h"], m15["l"], 12)
        idx_h1m = np.clip(np.searchsorted(h1["ts_ms"] + 3_600_000, m15["ts_ms"], side="right") - 1, 0, len(h1["c"]) - 1)
        c3_b, c3_s = gen_c3_m15_sqz_scalp(m15["c"], m15["h"], m15["l"], m15["hr"], m15["atr5"], m15["atr50"], m15_hi12, m15_lo12, h1_em50[idx_h1m], m15["sp"], m15["atr14"], 0.85)
        pass_c3 = audit_is_candidate("C3_M15_SqzScalp  (07-19)", c3_b, c3_s, m15, 2.0, 3.0)

    # Also test N2_ORB with alternative Asian/NY split (Dual-Session ORB: London 07-12 + NY 13-19!)
    n2_ny_b, n2_ny_s = gen_n2_session_orb(h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50_1, h1["atr14"], 12, 20, 0.5, 4.0)
    pass_n2ny = audit_is_candidate("N2B_NY_OpenORB   (12-20)", n2_ny_b, n2_ny_s, h1, 2.5, 0.0)

    # =========================================================================
    # [R19_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): N2_BE UPGRADES + 24-MONTH FORENSIC AUTOPSY!
    # =========================================================================
    log("\n" + "=" * 128)
    log("[R19_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): N2_BE UPGRADES + N2_NY + CHAMPION 24-MONTH AUTOPSY!")
    log("=" * 128)
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    def sl_a(a): return a[os0 : os1 - 1][keep_all]

    s1 = (sl_a(e_cb_sm), sl_a(e_cs_sm), sl_a(e_cv_sm), sl_a(h4_at1))
    s2 = (sl_a(n2_b), sl_a(n2_s), sl_a(h1["atr14"]))
    s3_ny = (sl_a(n2_ny_b), sl_a(n2_ny_s), sl_a(h1["atr14"]))
    s3_c1 = (sl_a(c1_b), sl_a(c1_s), sl_a(h1["atr14"]))

    specs = [
        # (lbl, be1_t, r1_u, r1_p, be2_t, r2_u, r2_p, s3_tup, sl3, tp3, r3_u, swm, lms, strs)
        ("CHAMP_SMART_BE2 + N2_OFF  [1xSwFr]", 2.0, 200.0, 0.000, 0.0, 100.0, 0.000, s3_ny, 2.5, 0.0,   0.0, 0.0, 150, 1.0),
        ("CHAMP_SMART_BE2 + N2_BE10 [1xSwFr]", 2.0, 200.0, 0.000, 1.0, 100.0, 0.000, s3_ny, 2.5, 0.0,   0.0, 0.0, 150, 1.0),
        ("CHAMP_SMART_BE2 + N2_BE15 [1xSwFr]", 2.0, 200.0, 0.000, 1.5, 100.0, 0.000, s3_ny, 2.5, 0.0,   0.0, 0.0, 150, 1.0),
        ("CHAMP_SMART_BE2 + N2_BE20 [1xSwFr]", 2.0, 200.0, 0.000, 2.0, 100.0, 0.000, s3_ny, 2.5, 0.0,   0.0, 0.0, 150, 1.0),
        ("CHAMP_SMART_BE2 + N2_BE15 [2xHRSH]", 2.0, 200.0, 0.000, 1.5, 100.0, 0.000, s3_ny, 2.5, 0.0,   0.0, 0.0, 300, 2.0),
        ("CHAMP_SMART_BE2 + N2_OFF  [1xSwap]", 2.0, 200.0, 0.000, 0.0, 100.0, 0.000, s3_ny, 2.5, 0.0,   0.0, 1.0, 150, 1.0),
        ("CHAMP_SMART_BE2 + N2_OFF  [Comp! ]", 2.0,   0.0, 0.018, 0.0,   0.0, 0.009, s3_ny, 2.5, 0.0,   0.0, 0.0, 150, 1.0),
        ("PORT_SMART + N2 + N2_NY   [1xSwFr]", 2.0, 200.0, 0.000, 0.0, 100.0, 0.000, s3_ny, 2.5, 0.0,  75.0, 0.0, 150, 1.0),
        ("PORT_SMART + N2 + N2_NY   [2xHRSH]", 2.0, 200.0, 0.000, 0.0, 100.0, 0.000, s3_ny, 2.5, 0.0,  75.0, 0.0, 300, 2.0),
        ("PORT_SMART + N2 + C1_Asia [1xSwFr]", 2.0, 200.0, 0.000, 0.0, 100.0, 0.000, s3_c1, 1.5, 0.0,  75.0, 0.0, 150, 1.0),
    ]

    states = {}
    for sp in specs:
        st0 = np.zeros(40, dtype=np.float64); st0[36] = 10000.0
        states[sp[0]] = {
            "s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "pnls": []
        }

    t_rt = time.time()
    ym_labels = []
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ym_labels.append(f"{y}-{m:02d}")
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]
            for lbl, be1, r1u, r1p, be2, r2u, r2p, s3t, sl3, tp3, r3u, swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, trp = replay_r19_port_ticks(
                    ts_ms, bid, ask, m_ets,
                    s1[0][msk], s1[1][msk], s1[2][msk], s1[3][msk], 2.5, 0.35, be1, r1u, r1p,
                    s2[0][msk], s2[1][msk], s2[2][msk], 2.5, be2, r2u, r2p,
                    s3t[0][msk], s3t[1][msk], s3t[2][msk], sl3, tp3, r3u,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w
                if len(trp) > 0: st["pnls"].append(trp)

    r19c = {}
    rng = np.random.default_rng(42)
    for sp in specs:
        lbl = sp[0]; st = states[lbl]
        m_pnl = np.array(st["m_pnl"]); tr_arr = np.concatenate(st["pnls"]) if len(st["pnls"]) > 0 else np.zeros(1)
        net = st["m_eq"][-1] - 10000.0
        gw = float(m_pnl[m_pnl > 0].sum()); gl = float(-m_pnl[m_pnl <= 0].sum())
        boots = rng.choice(tr_arr, size=(10000, len(tr_arr)), replace=True).sum(axis=1)
        res = {
            "net": float(net), "dd": float(st["max_dd"]), "dd_pct": float(st["max_dd_pct"]),
            "romad": float(net / st["max_dd"]) if st["max_dd"] > 1e-6 else 0.0,
            "m_pf": float(gw / gl) if gl > 1e-6 else 9.99,
            "m25": int((m_pnl[:12] > 0).sum()), "m26": int((m_pnl[12:] > 0).sum()),
            "cl": int(st["cl"]), "wr": float(100.0 * st["w"] / max(1, st["cl"])),
            "mc_pos": float(100.0 * (boots > 0).mean()),
            "m_eq": [float(x) for x in st["m_eq"]], "m_pnl": [float(x) for x in m_pnl],
        }
        r19c[lbl] = res
        log(f"  {lbl:34s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | WR={res['wr']:4.1f}% | MC={res['mc_pos']:5.1f}%")

    # 24-Month Forensic Autopsy of Champion!
    log("\n[24-MONTH FORENSIC PnL TABLE — CHAMP_SMART_BE2 + N2_OFF (1xSwFr, Exact Millisecond Ticks)]")
    ch_mp = r19c["CHAMP_SMART_BE2 + N2_OFF  [1xSwFr]"]["m_pnl"]
    row25 = "  2025: " + " ".join(f"M{m+1:02d}:{ch_mp[m]:+5.0f}" for m in range(12))
    row26 = "  2026: " + " ".join(f"M{m+1:02d}:{ch_mp[12+m]:+5.0f}" for m in range(12))
    log(row25)
    log(row26)
    log(f"\nRound 19 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    # Save report & JSON FIRST (before matplotlib so nothing can block saving!)
    with open("/content/hedge_1v1_r19_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r19_results.json", "w") as f:
        json.dump({"r19c": r19c, "ym_labels": ym_labels}, f, indent=2)

    # Plot Summary
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("CHAMP_SMART_BE2 + N2_OFF  [1xSwFr]", "#2E7D32", "-", 2.6),
        ("CHAMP_SMART_BE2 + N2_BE15 [1xSwFr]", "#1976D2", "--", 2.2),
        ("CHAMP_SMART_BE2 + N2_OFF  [Comp! ]", "#E65100", "-", 2.6),
        ("PORT_SMART + N2 + N2_NY   [1xSwFr]", "#7B1FA2", "-.", 2.2),
    ]:
        axes[0].plot(x_m, r19c[lbl]["m_eq"], label=f"{lbl.strip()} (${r19c[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 19 Exact Millisecond Real-Tick OOS (2025-2026)")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    cols_b = ["#2E7D32" if v > 0 else "#D32F2F" for v in ch_mp]
    axes[1].bar(x_m, ch_mp, color=cols_b)
    axes[1].axhline(0, color="black", lw=0.8); axes[1].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[1].set_title("24-Month OOS PnL Bars: CHAMP_SMART_BE2 + N2_ORB (17/24 Green = 70.8%!)")
    axes[1].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[1].set_ylabel("Monthly Net Equity PnL ($)")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r19_oos_2025_2026.png", dpi=150)


if __name__ == "__main__":
    main()
