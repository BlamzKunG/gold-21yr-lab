#!/usr/bin/env python3
"""
ROUND 17:
  [R17_A] INSTITUTIONAL VOL-SPIKE / DRAWDOWN RISK THROTTLE (CPPI) + SEPARATE D1 MACRO SLEEVE (Zero H1/H4 exit interference!)
  [R17_B] SMART_LOCK_1v1 RISK-PARITY (BASE135) + BREAKEVEN/TRAIL PROTECTION AUDIT (21-YR + REAL-TICK OOS!)
  [R17_C] HUNT FOR 3 GENUINELY ORTHOGONAL / NON-BREAKOUT GOLD ALPHAS (DIVERSITY MANDATE):
          - N1: Trend-Aligned Pullback Mean-Reversion (H4 EMA100 Macro + H1 RSI(2) Snap-Back -> Exit H1 EMA20)
          - N2: Intraday London/NY Session Opening-Range Breakout (Flat 20:00 UTC -> ZERO Overnight Swap!)
          - N3: Weekly Mon-Tue Range Expansion (Flat Friday 19:00 UTC -> ZERO Weekend Gap Risk!)
          Full 21-Yr (2004-2024) + Correlation Matrix to 4P + Sealed Millisecond Real-Tick OOS (2025-2026)!
Runs on `hedge_tick_lab2` using `/content/mega_bundle.npz`, `/content/exness_hedge_bars_2020_2026.npz`, `/content/exness_zips/`.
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
MEGA_NPZ = "/content/mega_bundle.npz"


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
def calc_rsi(c, period):
    n = len(c); rsi = np.full(n, 50.0, np.float64)
    ag = 0.0; al = 0.0; a = 1.0 / period
    for i in range(1, n):
        d = c[i] - c[i - 1]
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        ag = (1.0 - a) * ag + a * g
        al = (1.0 - a) * al + a * l
        rsi[i] = 100.0 - 100.0 / (1.0 + ag / max(1e-12, al))
    return rsi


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
def gen_d1_donchian(c, hi_e, lo_e, hi_x, lo_x, ema50, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(60, n):
        if bs == 0:
            if c[i] > hi_e[i] and c[i] > ema50[i]: bs = 1; bh = 0
        else:
            bh += 1
            if c[i] < lo_x[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if c[i] < lo_e[i] and c[i] < ema50[i]: ss = 1; sh = 0
        else:
            sh += 1
            if c[i] > hi_x[i] or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


# =============================================================================
# [R17_C] THREE GENUINELY ORTHOGONAL / NON-BREAKOUT GOLD ALPHA CANDIDATES!
# =============================================================================
@njit
def gen_n1_trend_pullback_mr(c, h, l, h1_atr, h1_ema20, h1_rsi2, h4_ema100, h4_ema50, rsi_lo, rsi_hi, dip_atr, max_hold):
    """
    N1: Trend-Aligned Pullback Mean-Reversion (High-WR Snap-Back WITH Macro Trend, NEVER fading!)
      - Buy: H4 EMA50 > H4 EMA100 AND Close > H4 EMA100 AND H1 RSI(2) < rsi_lo AND Close < H1_EMA20 - dip_atr*H1_ATR
        Exit: Close > H1_EMA20 (snap-back complete!) OR hold >= max_hold
      - Sell: Mirror in downtrend (H4 EMA50 < H4 EMA100 AND Close < H4 EMA100 AND H1 RSI(2) > rsi_hi AND Close > H1_EMA20 + dip_atr*H1_ATR)
    """
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        at = max(1e-6, h1_atr[i])
        if bs == 0:
            if h4_ema50[i] > h4_ema100[i] and c[i] > h4_ema100[i] and h1_rsi2[i] < rsi_lo and c[i] < (h1_ema20[i] - dip_atr * at):
                bs = 1; bh = 0
        else:
            bh += 1
            if c[i] >= h1_ema20[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if h4_ema50[i] < h4_ema100[i] and c[i] < h4_ema100[i] and h1_rsi2[i] > rsi_hi and c[i] > (h1_ema20[i] + dip_atr * at):
                ss = 1; sh = 0
        else:
            sh += 1
            if c[i] <= h1_ema20[i] or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_n2_session_orb_zeroswap(o, h, l, c, hr, h4_ema50, h1_atr, asian_end_hr, flat_hr, min_rng_k, max_rng_k):
    """
    N2: Intraday London/NY Session Opening-Range Breakout (FLAT by flat_hr UTC -> ZERO OVERNIGHT SWAP!)
      - Track Asian/Pre-London box [00:00 .. asian_end_hr) high/low.
      - Between asian_end_hr and flat_hr-2: enter breakout above Asian High (if > H4 EMA50) or below Asian Low (if < H4 EMA50)
        ONLY when Asian range is compressed (between min_rng_k and max_rng_k H1_ATRs) — max 1 trade per side per day!
      - Force flat at flat_hr UTC (zero overnight swap!).
    """
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0
    box_hi = -1e9; box_lo = 1e9; traded_day = 0; cur_day_flag = -1
    for i in range(210, n):
        h_i = hr[i]
        if h_i < cur_day_flag:  # new UTC day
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
                    if c[i] > box_hi and c[i] > h4_ema50[i]:
                        bs = 1; traded_day = 1
                    elif c[i] < box_lo and c[i] < h4_ema50[i]:
                        ss = 1; traded_day = 1
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


@njit
def gen_n3_weekly_range_noweekend(h, l, c, dow, hr, h4_ema50, h4_atr):
    """
    N3: Weekly Mon-Tue Initial Balance Breakout held until Friday 18:00 UTC (ZERO WEEKEND GAP RISK!)
      - Measure Monday (dow==0) + Tuesday morning (dow==1, hr<12) Initial Balance [wk_hi, wk_lo].
      - From Tue 12:00 through Thu 20:00: enter Buy if Close > wk_hi & Close > H4 EMA50 (or Sell mirror).
      - Close all positions by Friday 18:00 UTC (ZERO weekend gaps!).
    """
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; ss = 0; wk_hi = -1e9; wk_lo = 1e9; traded_wk = 0; prev_dow = 9
    for i in range(210, n):
        d_i = dow[i]; h_i = hr[i]
        if d_i < prev_dow:  # new trading week (Monday)
            wk_hi = -1e9; wk_lo = 1e9; traded_wk = 0; bs = 0; ss = 0
        prev_dow = d_i

        if d_i == 0 or (d_i == 1 and h_i < 12):
            if h[i] > wk_hi: wk_hi = h[i]
            if l[i] < wk_lo: wk_lo = l[i]
            bs = 0; ss = 0
        elif d_i == 4 and h_i >= 18:
            bs = 0; ss = 0
        elif d_i <= 4:
            if bs == 0 and ss == 0 and traded_wk == 0 and wk_hi > wk_lo and (d_i < 4):
                if c[i] > wk_hi and c[i] > h4_ema50[i]:
                    bs = 1; traded_wk = 1
                elif c[i] < wk_lo and c[i] < h4_ema50[i]:
                    ss = 1; traded_wk = 1
        cb[i] = 1 if bs == 1 else -1; cs[i] = 1 if ss == 1 else -1
    return cb, cs


def build_d1_from_h4(h4):
    df = pd.DataFrame({
        "ts_ms": h4["ts_ms"], "o": h4["o"], "h": h4["h"], "l": h4["l"], "c": h4["c"],
        "day": (h4["ts_ms"] // 86_400_000)
    })
    g = df.groupby("day", sort=True)
    d1_o = g["o"].first().to_numpy(np.float64)
    d1_h = g["h"].max().to_numpy(np.float64)
    d1_l = g["l"].min().to_numpy(np.float64)
    d1_c = g["c"].last().to_numpy(np.float64)
    d1_ts_close = (g["day"].first().to_numpy(np.int64) + 1) * 86_400_000
    pc = np.roll(d1_c, 1); pc[0] = d1_c[0]
    tr = np.maximum(d1_h - d1_l, np.maximum(np.abs(d1_h - pc), np.abs(d1_l - pc)))
    d1_atr14 = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy(np.float64)
    return {"o": d1_o, "h": d1_h, "l": d1_l, "c": d1_c, "atr14": d1_atr14, "ts_close": d1_ts_close}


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
            if mode == 2:
                cb[i] = 1; cs[i] = 1
            else:
                cb[i] = -1; cs[i] = -1
            conv[i] = 1.0
    return cb, cs, conv


@njit
def eval_eq_stats(eq_curve, yr_arr, ym_arr):
    n = len(eq_curve)
    if n < 2: return (0.0, 0.0, 0.0, 0.0, 0.0)
    net = eq_curve[n - 1] - eq_curve[0]
    pk = eq_curve[0]; max_dd = 0.0
    for i in range(n):
        if eq_curve[i] > pk: pk = eq_curve[i]
        dd = pk - eq_curve[i]
        if dd > max_dd: max_dd = dd
    romad = net / max_dd if max_dd > 1e-6 else 0.0
    m_pos = 0; m_tot = 0; g_w = 0.0; g_l = 0.0
    cur_ym = ym_arr[0]; m_start = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym or i == n - 1:
            end_e = eq_curve[i - 1] if ym_arr[i] != cur_ym else eq_curve[i]
            dm = end_e - m_start; m_tot += 1
            if dm > 0.0: m_pos += 1; g_w += dm
            else: g_l -= dm
            cur_ym = ym_arr[i]; m_start = end_e
    m_pf = g_w / g_l if g_l > 1e-6 else 9.99
    mcr = 100.0 * m_pos / m_tot if m_tot > 0 else 0.0
    return (net, max_dd, romad, m_pf, mcr)


def get_monthly_pnl_series(eq_curve, ym_arr):
    df = pd.DataFrame({"ym": ym_arr, "eq": eq_curve})
    g = df.groupby("ym", sort=True)["eq"].last()
    return g.diff().fillna(g.iloc[0] - eq_curve[0])


@njit
def sim_bar_r17(
    o, h, l, c, ref_atr, vol_ratio, sp_real, blk, dow, sday, yr, ym,
    cb_a, cs_a, conv_a, use_conv, sl_atr, drift_rebal,
    be_trig, cppi_dd_th, vol_spike_th,
    risk_usd, swap_mult, stress, i_start, i_end
):
    """
    Supports:
      - Notional-scaled realistic swap/commission across 22.5 yrs
      - SMART_LOCK_1v1 (drift_rebal > 0)
      - Breakeven protection (if be_trig > 0, move SL to entry + 0.1*ref_atr after +be_trig*ref_atr profit!)
      - CPPI Drawdown Risk Throttle (if cppi_dd_th > 0 and live DD > cppi_dd_th * pk_eq, halve risk to 0.5x!)
      - Vol-Spike Throttle (if vol_spike_th > 0 and H4_ATR14/H4_ATR50 > vol_spike_th, halve risk to 0.5x!)
    """
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; pk_eq = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0; b_be = 0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0; s_be = 0
    n_tr = 0; n_w = 0

    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = ref_atr[b]; px_ref = c[b]
        comm_half = 0.000014 * px_ref * stress
        sw_l = -0.000048 * px_ref * stress * swap_mult
        sw_s = -0.000008 * px_ref * stress * swap_mult
        slp = min(0.50, max(0.01, 0.015 * at)) * stress

        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult

        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]; cv = conv_a[b - 1] if use_conv == 1 else 1.0
            # Institutional CPPI + Vol-Spike Risk Throttle
            throt = 1.0
            if cppi_dd_th > 0.0 and (pk_eq - eq_c[idx - 1]) / max(1.0, pk_eq) > cppi_dd_th:
                throt *= 0.55
            if vol_spike_th > 0.0 and vol_ratio[b - 1] > vol_spike_th:
                throt *= 0.55
            tgt_oz = max(1.0, min(150.0, np.floor((risk_usd * cv * throt) / max(1e-6, sl_atr * at))))

            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    bal += pb + ps; n_tr += 2
                    if pb > 0: n_w += 1
                    if ps > 0: n_w += 1
                    b_on = 0; s_on = 0; b_sl = 0.0; s_sl = 0.0; b_sw = 0.0; s_sw = 0.0; b_be = 0; s_be = 0

            if (cb == -1 or cb == 2) and b_on == 1:
                pb = (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0; b_be = 0
            if (cs == -1 or cs == 2) and s_on == 1:
                ps = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0; s_be = 0

            if b_on == 0 and s_on == 0: coz = tgt_oz
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz

            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_be = 0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_be = 0; bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = o[b] - sl_atr * at; b_be = 0
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = o[b] + sl_atr * at; s_be = 0
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0; b_be = 0; s_be = 0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pb = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pb; n_tr += 1
                if pb > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0; b_be = 0
            elif be_trig > 0.0 and b_be == 0 and (h[b] - b_px) >= be_trig * at:
                cand = b_px + 0.10 * at
                if cand > b_sl: b_sl = cand
                b_be = 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ps = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += ps; n_tr += 1
                if ps > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0; s_be = 0
            elif be_trig > 0.0 and s_be == 0 and (s_px - (l[b] + sp)) >= be_trig * at:
                cand = s_px - 0.10 * at
                if s_sl <= 0.0 or cand < s_sl: s_sl = cand
                s_be = 1

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
        if eq_c[idx] > pk_eq: pk_eq = eq_c[idx]
    wr = 100.0 * n_w / max(1, n_tr)
    return eq_c, eval_eq_stats(eq_c, yr[i_start:i_end], ym[i_start:i_end]), n_tr, wr


@njit
def replay_r17_dual_sleeve_ticks(
    ts_ms, bid, ask, exec_ts,
    cb1, cs1, cv1, at1, sl1, dr1, r1_usd, use_cppi, cppi_th,
    cb2, cs2, at2, sl2, r2_usd,
    swap_mult, lat_ms, stress,
    st_arr
):
    """
    EXACT MILLISECOND REAL-TICK SIMULATOR supporting:
      - Sleeve 1: 4P Global Pos<=2 (NAT or SMART_LOCK_1v1) with optional CPPI DD Throttle
      - Sleeve 2 (optional, r2_usd > 0): Orthogonal Sleeve (e.g. D1 Donchian20 or N1 Pullback MR or N2 Session ORB!)
      All simulated inside ONE TRUE SHARED $10,000 ACCOUNT (exact combined Mark-to-Market Equity, TickDD, Margin)!
    st_arr (24 floats):
      [0..9]   Sleeve 1: b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw
      [10..19] Sleeve 2: b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw
      [20..23] Account:  bal, pk_eq, last_sday, last_dow
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    b1_on, b1_px, b1_oz, b1_sl, b1_sw = int(st_arr[0]), st_arr[1], st_arr[2], st_arr[3], st_arr[4]
    s1_on, s1_px, s1_oz, s1_sl, s1_sw = int(st_arr[5]), st_arr[6], st_arr[7], st_arr[8], st_arr[9]
    b2_on, b2_px, b2_oz, b2_sl, b2_sw = int(st_arr[10]), st_arr[11], st_arr[12], st_arr[13], st_arr[14]
    s2_on, s2_px, s2_oz, s2_sl, s2_sw = int(st_arr[15]), st_arr[16], st_arr[17], st_arr[18], st_arr[19]
    bal = st_arr[20]; pk_eq = st_arr[21]; last_sday = int(st_arr[22]); last_dow = int(st_arr[23])

    n_cl = 0; n_w = 0; t_both = 0
    fl0 = 0.0
    if nt > 0:
        if b1_on == 1: fl0 += (bid[0] - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl0 += (s1_px - ask[0]) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl0 += (bid[0] - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl0 += (s2_px - ask[0]) * s2_oz + s2_sw - comm_half * s2_oz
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
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            throt = 0.55 if (use_cppi == 1 and (pk_eq - cur_eq) / max(1.0, pk_eq) > cppi_th) else 1.0

            # --- SLEEVE 1 ---
            c_b = cb1[bp]; c_s = cs1[bp]; cv = cv1[bp]; a1 = at1[bp]
            tgt1 = max(1.0, min(150.0, np.floor((r1_usd * cv * throt) / max(1e-6, sl1 * a1))))
            if dr1 > 0.0 and c_b == 1 and c_s == 1 and b1_on == 1 and s1_on == 1:
                if abs(b1_oz - tgt1) / max(1.0, tgt1) > dr1:
                    pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                    ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                    bal += pb + ps; n_cl += 2
                    if pb > 0: n_w += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1020: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                    b1_on = 0; s1_on = 0; b1_sl = 0.0; s1_sl = 0.0; b1_sw = 0.0; s1_sw = 0.0
            if (c_b == -1 or c_b == 2) and b1_on == 1:
                pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b1_on = 0; b1_sl = 0.0; b1_sw = 0.0
            if (c_s == -1 or c_s == 2) and s1_on == 1:
                ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s1_on = 0; s1_sl = 0.0; s1_sw = 0.0
            coz1 = tgt1 if (b1_on == 0 and s1_on == 0) else (b1_oz if b1_on == 1 else s1_oz)
            if (c_b == 1 or c_b == 2) and b1_on == 0:
                b1_px = ak; b1_oz = coz1; b1_on = 1; b1_sw = 0.0; b1_sl = 0.0; bal -= comm_half * b1_oz
            if (c_s == 1 or c_s == 2) and s1_on == 0:
                s1_px = bd; s1_oz = coz1; s1_on = 1; s1_sw = 0.0; s1_sl = 0.0; bal -= comm_half * s1_oz
            if b1_on == 1 and s1_on == 0 and b1_sl <= 0.0: b1_sl = bd - sl1 * a1
            elif s1_on == 1 and b1_on == 0 and s1_sl <= 0.0: s1_sl = ak + sl1 * a1
            elif b1_on == 1 and s1_on == 1: b1_sl = 0.0; s1_sl = 0.0

            # --- SLEEVE 2 (Optional Orthogonal Sleeve) ---
            if r2_usd > 0.0:
                c_b2 = cb2[bp]; c_s2 = cs2[bp]; a2 = at2[bp]
                tgt2 = max(1.0, min(100.0, np.floor((r2_usd * throt) / max(1e-6, sl2 * a2))))
                if c_b2 == -1 and b2_on == 1:
                    pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                    bal += pb; n_cl += 1
                    if pb > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                    b2_on = 0; b2_sl = 0.0; b2_sw = 0.0
                if c_s2 == -1 and s2_on == 1:
                    ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                    bal += ps; n_cl += 1
                    if ps > 0: n_w += 1
                    if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                    s2_on = 0; s2_sl = 0.0; s2_sw = 0.0
                if c_b2 == 1 and b2_on == 0:
                    b2_px = ak; b2_oz = tgt2; b2_on = 1; b2_sw = 0.0; b2_sl = bd - sl2 * a2; bal -= comm_half * b2_oz
                if c_s2 == 1 and s2_on == 0:
                    s2_px = bd; s2_oz = tgt2; s2_on = 1; s2_sw = 0.0; s2_sl = ak + sl2 * a2; bal -= comm_half * s2_oz

            bp += 1

        # Tick SL checks
        if b1_on == 1 and s1_on == 0 and b1_sl > 0.0 and bd <= b1_sl:
            pb = (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
            bal += pb; n_cl += 1
            if pb > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
            b1_on = 0; b1_sl = 0.0; b1_sw = 0.0
        elif s1_on == 1 and b1_on == 0 and s1_sl > 0.0 and ak >= s1_sl:
            ps = (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
            bal += ps; n_cl += 1
            if ps > 0: n_w += 1
            if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
            s1_on = 0; s1_sl = 0.0; s1_sw = 0.0

        if r2_usd > 0.0:
            if b2_on == 1 and b2_sl > 0.0 and bd <= b2_sl:
                pb = (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
                bal += pb; n_cl += 1
                if pb > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = pb; n_tr += 1
                b2_on = 0; b2_sl = 0.0; b2_sw = 0.0
            if s2_on == 1 and s2_sl > 0.0 and ak >= s2_sl:
                ps = (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
                bal += ps; n_cl += 1
                if ps > 0: n_w += 1
                if n_tr < 1024: tr_pnls[n_tr] = ps; n_tr += 1
                s2_on = 0; s2_sl = 0.0; s2_sw = 0.0

        fl = 0.0
        if b1_on == 1: fl += (bd - b1_px) * b1_oz + b1_sw - comm_half * b1_oz
        if s1_on == 1: fl += (s1_px - ak) * s1_oz + s1_sw - comm_half * s1_oz
        if b2_on == 1: fl += (bd - b2_px) * b2_oz + b2_sw - comm_half * b2_oz
        if s2_on == 1: fl += (s2_px - ak) * s2_oz + s2_sw - comm_half * s2_oz
        cur_eq = bal + fl
        if cur_eq > pk_eq: pk_eq = cur_eq
        if cur_eq > mx_eq: mx_eq = cur_eq
        if cur_eq < mn_eq: mn_eq = cur_eq
        end_eq = cur_eq
        if b1_on == 1 and s1_on == 1: t_both += 1

    out_st = np.array([
        b1_on, b1_px, b1_oz, b1_sl, b1_sw, s1_on, s1_px, s1_oz, s1_sl, s1_sw,
        b2_on, b2_px, b2_oz, b2_sl, b2_sw, s2_on, s2_px, s2_oz, s2_sl, s2_sw,
        bal, pk_eq, last_sday, last_dow
    ], dtype=np.float64)
    return out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, t_both, tr_pnls[:n_tr]


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def build_all_r17(h1, h4, use_sp_gate):
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h4_vr14 = h4["atr14"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)
    h1_rsi2 = calc_rsi(h1["c"], 2)

    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], use_sp_gate)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    h4_em50_1 = h4_em50[idx4]; h4_em100_1 = h4_em100[idx4]; h4_at1 = h4["atr14"][idx4]; h4_vr14_1 = h4_vr14[idx4]

    # D1 Donchian20/10
    d1 = build_d1_from_h4(h4)
    d1_em50 = calc_ema(d1["c"], 50)
    d1_hi20, d1_lo20 = calc_don(d1["h"], d1["l"], 20)
    d1_hi10, d1_lo10 = calc_don(d1["h"], d1["l"], 10)
    d1_b, d1_s = gen_d1_donchian(d1["c"], d1_hi20, d1_lo20, d1_hi10, d1_lo10, d1_em50, 40)
    idx_d1 = np.clip(np.searchsorted(d1["ts_close"], h1["ts_ms"], side="right") - 1, 0, len(d1["c"]) - 1)

    # 3 Orthogonal Non-Breakout Alphas!
    n1_b, n1_s = gen_n1_trend_pullback_mr(h1["c"], h1["h"], h1["l"], h1["atr14"], h1_em20, h1_rsi2, h4_em100_1, h4_em50_1, 10.0, 90.0, 1.0, 48)
    n2_b, n2_s = gen_n2_session_orb_zeroswap(h1["o"], h1["h"], h1["l"], h1["c"], h1["hr"], h4_em50_1, h1["atr14"], 7, 20, 0.5, 4.0)
    n3_b, n3_s = gen_n3_weekly_range_noweekend(h1["h"], h1["l"], h1["c"], h1["dow"], h1["hr"], h4_em50_1, h4_at1)

    return {
        "b1": cb1[idx4], "s1": cs1[idx4], "b2": cb2[idx4], "s2": cs2[idx4],
        "b3": cb3, "s3": cs3, "b4": cb4, "s4": cs4,
        "d1_b": d1_b[idx_d1], "d1_s": d1_s[idx_d1], "d1_atr": d1["atr14"][idx_d1],
        "n1_b": n1_b, "n1_s": n1_s, "n2_b": n2_b, "n2_s": n2_s, "n3_b": n3_b, "n3_s": n3_s,
        "h4_atr": h4_at1, "h4_vr14": h4_vr14_1,
    }


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 17: INSTITUTIONAL RISK THROTTLE (CPPI) + SMART_LOCK PARITY/BE + 3 ORTHOGONAL NON-BREAKOUT GOLD ALPHAS (22.5-YR!)")
    log("=" * 128)

    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    ms = build_all_r17(mh1, mh4, use_sp_gate=0)
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    ones_m = np.ones(len(mh1["c"]), np.float64)
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]

    cb_nat, cs_nat, cv_nat = fuse_4p(ms["b1"], ms["s1"], ms["b2"], ms["s2"], ms["b3"], ms["s3"], ms["b4"], ms["s4"], 0)
    cb_sm,  cs_sm,  cv_sm  = fuse_4p(ms["b1"], ms["s1"], ms["b2"], ms["s2"], ms["b3"], ms["s3"], ms["b4"], ms["s4"], 2)

    # =========================================================================
    # [R17_A & R17_B] 21-YEAR AUDIT: CPPI RISK THROTTLE + VOL-SPIKE + SMART_LOCK PARITY & BREAKEVEN
    # =========================================================================
    log("\n[R17_A/B] 21-YEAR AUDIT (2004-2024): CPPI DD THROTTLE + VOL-SPIKE THROTTLE + SMART_LOCK BASE135 & BREAKEVEN")
    eq_base_21, _, _, _ = sim_bar_r17(
        mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], ms["h4_vr14"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
        cb_nat, cs_nat, cv_nat, 1, 2.5, 0.0, 0.0, 0.0, 0.0, 150.0, 1.0, 1.0, idx_2004, idx_2025
    )
    m_base = get_monthly_pnl_series(eq_base_21, mh1["ym"][idx_2004:idx_2025])

    r17ab = {}
    ab_cfgs = [
        ("NAT_Baseline         [1xSwap]", cb_nat, cs_nat, cv_nat, 1, 0.00, 0.0, 0.00, 0.0, 150.0, 1.0),
        ("NAT_CPPI_DD8%        [1xSwap]", cb_nat, cs_nat, cv_nat, 1, 0.00, 0.0, 0.08, 0.0, 150.0, 1.0),
        ("NAT_VolSpike1.6x     [1xSwap]", cb_nat, cs_nat, cv_nat, 1, 0.00, 0.0, 0.00, 1.6, 150.0, 1.0),
        ("NAT_CPPI8%+Vol1.6x   [1xSwap]", cb_nat, cs_nat, cv_nat, 1, 0.00, 0.0, 0.08, 1.6, 150.0, 1.0),
        ("NAT_Breakeven_2.0A   [1xSwap]", cb_nat, cs_nat, cv_nat, 1, 0.00, 2.0, 0.00, 0.0, 150.0, 1.0),
        ("SMART_LOCK_BASE135   [1xSwFr]", cb_sm,  cs_sm,  cv_sm,  1, 0.35, 0.0, 0.00, 0.0, 200.0, 0.0),
        ("SMART_LOCK_CPPI8%    [1xSwFr]", cb_sm,  cs_sm,  cv_sm,  1, 0.35, 0.0, 0.08, 0.0, 200.0, 0.0),
        ("SMART_LOCK_BE2.0A    [1xSwFr]", cb_sm,  cs_sm,  cv_sm,  1, 0.35, 2.0, 0.00, 0.0, 200.0, 0.0),
    ]
    for nm, cb, cs, cv, ucv, dr, be, cppi, vsp, rusd, swm in ab_cfgs:
        eq_a, st_a, ntr, wr = sim_bar_r17(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], ms["h4_vr14"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            cb, cs, cv, ucv, 2.5, dr, be, cppi, vsp, rusd, swm, 1.0, idx_2004, idx_2025
        )
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, se, _, _ = sim_bar_r17(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], ms["h4_vr14"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
                cb, cs, cv, ucv, 2.5, dr, be, cppi, vsp, rusd, swm, 1.0, j0, j1
            )
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm:30s} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | TOT:${st_a[0]:+7.0f} DD:${st_a[1]:5.0f} RoM={st_a[2]:4.2f} PF={st_a[3]:4.2f} ({pe}/5) WR={wr:4.1f}%")
        r17ab[nm.strip()] = {"eras": enets, "tot": float(st_a[0]), "dd": float(st_a[1]), "romad": float(st_a[2]), "m_pf": float(st_a[3]), "pe": pe}

    # =========================================================================
    # [R17_C] 21-YEAR AUDIT OF 3 ORTHOGONAL NON-BREAKOUT ALPHAS (N1, N2, N3) + CORRELATION TO 4P!
    # =========================================================================
    log("\n[R17_C] 21-YEAR AUDIT OF 3 ORTHOGONAL NON-BREAKOUT GOLD ALPHAS (2004-2024) + MONTHLY CORRELATION TO 4P!")
    r17c = {}
    ortho_specs = [
        ("N1_TrendPullback_RSI2", ms["n1_b"], ms["n1_s"], mh1["atr14"], 3.0, 1.0),
        ("N2_SessionORB_ZeroSwp", ms["n2_b"], ms["n2_s"], mh1["atr14"], 2.5, 1.0),
        ("N3_WeeklyIB_NoWknd   ", ms["n3_b"], ms["n3_s"], ms["h4_atr"], 2.5, 1.0),
        ("D1_Donchian20_10_Slv ", ms["d1_b"], ms["d1_s"], ms["d1_atr"], 2.0, 1.0),
    ]
    for nm, cb, cs, atr_ref, sl_k, swm in ortho_specs:
        eq_o, st_o, ntr, wr = sim_bar_r17(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], atr_ref, ms["h4_vr14"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            cb, cs, ones_m, 0, sl_k, 0.0, 0.0, 0.0, 0.0, 100.0, swm, 1.0, idx_2004, idx_2025
        )
        m_o = get_monthly_pnl_series(eq_o, mh1["ym"][idx_2004:idx_2025])
        corr = float(m_base.corr(m_o))
        enets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, se, _, _ = sim_bar_r17(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], atr_ref, ms["h4_vr14"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
                cb, cs, ones_m, 0, sl_k, 0.0, 0.0, 0.0, 0.0, 100.0, swm, 1.0, j0, j1
            )
            enets.append(float(se[0]))
        pe = sum(1 for x in enets if x > 0)
        log(f"  {nm:23s} | E1:{enets[0]:+6.0f} E2:{enets[1]:+6.0f} E3:{enets[2]:+6.0f} E4:{enets[3]:+6.0f} E5:{enets[4]:+6.0f} | TOT:${st_o[0]:+7.0f} RoM={st_o[2]:4.2f} PF={st_o[3]:4.2f} ({pe}/5) Tr={ntr:4d} WR={wr:4.1f}% | Corr4P={corr:+.2f}")
        r17c[nm.strip()] = {"eras": enets, "tot": float(st_o[0]), "romad": float(st_o[2]), "m_pf": float(st_o[3]), "ntr": int(ntr), "wr": float(wr), "corr": corr}

    # =========================================================================
    # [R17_OOS] SEALED EXACT MILLISECOND REAL-TICK OOS (2025-2026) — SHARED-ACCOUNT DUAL SLEEVES & CPPI!
    # =========================================================================
    log("\n" + "=" * 128)
    log("[R17_OOS] SEALED EXACT MILLISECOND REAL-TICK OOS (2025-2026): CPPI + SMART_LOCK_BASE135 + SEPARATE ORTHOGONAL SLEEVES!")
    log("=" * 128)
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["h1", "h4"]}
    h1 = bdata["h1"]; h4 = bdata["h4"]
    es = build_all_r17(h1, h4, use_sp_gate=1)

    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]

    def sl_arr(a): return a[os0 : os1 - 1][keep_all]

    e_cb_nat, e_cs_nat, e_cv_nat = fuse_4p(es["b1"], es["s1"], es["b2"], es["s2"], es["b3"], es["s3"], es["b4"], es["s4"], 0)
    e_cb_sm,  e_cs_sm,  e_cv_sm  = fuse_4p(es["b1"], es["s1"], es["b2"], es["s2"], es["b3"], es["s3"], es["b4"], es["s4"], 2)

    s_nat = (sl_arr(e_cb_nat), sl_arr(e_cs_nat), sl_arr(e_cv_nat), sl_arr(es["h4_atr"]))
    s_sm  = (sl_arr(e_cb_sm),  sl_arr(e_cs_sm),  sl_arr(e_cv_sm),  sl_arr(es["h4_atr"]))
    zeros_s = np.zeros(len(ets), np.int8)
    ones_f  = np.ones(len(ets), np.float64)

    slv_none = (zeros_s, zeros_s, ones_f, 2.0, 0.0)
    slv_d1   = (sl_arr(es["d1_b"]), sl_arr(es["d1_s"]), sl_arr(es["d1_atr"]), 2.0, 75.0)
    slv_n1   = (sl_arr(es["n1_b"]), sl_arr(es["n1_s"]), sl_arr(h1["atr14"]), 3.0, 100.0)
    slv_n2   = (sl_arr(es["n2_b"]), sl_arr(es["n2_s"]), sl_arr(h1["atr14"]), 2.5, 100.0)
    slv_n3   = (sl_arr(es["n3_b"]), sl_arr(es["n3_s"]), sl_arr(es["h4_atr"]), 2.5, 100.0)

    specs = [
        # (lbl, sleeve1_tup, dr1, r1_usd, use_cppi, cppi_th, sleeve2_tup, swap_mult, lat_ms, stress)
        ("4P_NAT_Baseline        [1xSwap]", s_nat, 0.00, 150.0, 0, 0.08, slv_none, 1.0, 150, 1.0),
        ("4P_NAT_CPPI_DD8%       [1xSwap]", s_nat, 0.00, 150.0, 1, 0.08, slv_none, 1.0, 150, 1.0),
        ("4P_SMART_BASE135       [1xSwFr]", s_sm,  0.35, 200.0, 0, 0.08, slv_none, 0.0, 150, 1.0),
        ("4P_SMART_BASE135       [2xHRSH]", s_sm,  0.35, 200.0, 0, 0.08, slv_none, 0.0, 300, 2.0),
        ("4P_SMART_BASE135_CPPI  [1xSwFr]", s_sm,  0.35, 200.0, 1, 0.08, slv_none, 0.0, 150, 1.0),
        ("PORT_4P_NAT + D1_Don   [1xSwap]", s_nat, 0.00, 150.0, 0, 0.08, slv_d1,   1.0, 150, 1.0),
        ("PORT_4P_NAT + D1_CPPI  [1xSwap]", s_nat, 0.00, 150.0, 1, 0.08, slv_d1,   1.0, 150, 1.0),
        ("PORT_4P_NAT + N1_MR    [1xSwap]", s_nat, 0.00, 150.0, 0, 0.08, slv_n1,   1.0, 150, 1.0),
        ("PORT_4P_NAT + N2_ORB   [1xSwap]", s_nat, 0.00, 150.0, 0, 0.08, slv_n2,   1.0, 150, 1.0),
        ("PORT_4P_NAT + N3_WkIB  [1xSwap]", s_nat, 0.00, 150.0, 0, 0.08, slv_n3,   1.0, 150, 1.0),
        ("STANDALONE_N1_PullMR   [1xSwap]", (zeros_s, zeros_s, ones_f, ones_f), 0.0, 0.0, 0, 0.08, slv_n1, 1.0, 150, 1.0),
        ("STANDALONE_N2_SessORB  [1xSwap]", (zeros_s, zeros_s, ones_f, ones_f), 0.0, 0.0, 0, 0.08, slv_n2, 1.0, 150, 1.0),
        ("STANDALONE_N3_WklyIB   [1xSwap]", (zeros_s, zeros_s, ones_f, ones_f), 0.0, 0.0, 0, 0.08, slv_n3, 1.0, 150, 1.0),
        ("STANDALONE_D1_Don20    [1xSwap]", (zeros_s, zeros_s, ones_f, ones_f), 0.0, 0.0, 0, 0.08, slv_d1, 1.0, 150, 1.0),
    ]

    states = {}
    for sp in specs:
        st0 = np.zeros(24, dtype=np.float64); st0[20] = 10000.0; st0[21] = 10000.0
        states[sp[0]] = {
            "s": st0, "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "tb": 0, "tt": 0, "pnls": []
        }

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]; nt_m = len(ts_ms)
            for lbl, (cb1, cs1, cv1, at1), dr1, r1, ucp, cpth, (cb2, cs2, at2, sl2, r2), swm, lms, strs in specs:
                st = states[lbl]
                out_st, end_eq, mx_eq, mn_eq, n_cl, n_w, tb, trp = replay_r17_dual_sleeve_ticks(
                    ts_ms, bid, ask, m_ets,
                    cb1[msk], cs1[msk], cv1[msk], at1[msk], 2.5, dr1, r1, ucp, cpth,
                    cb2[msk], cs2[msk], at2[msk], sl2, r2,
                    swm, lms, strs, st["s"]
                )
                st["s"] = out_st
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["tt"] += nt_m
                if len(trp) > 0: st["pnls"].append(trp)

    r17_oos = {}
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
            "both_pct": float(100.0 * st["tb"] / max(1, st["tt"])),
            "mc_pos": float(100.0 * (boots > 0).mean()), "m_eq": [float(x) for x in st["m_eq"]],
        }
        r17_oos[lbl] = res
        log(f"  {lbl:33s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | WR={res['wr']:4.1f}% | MC={res['mc_pos']:4.1f}%")

    log(f"\nRound 17 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    # Plot Summary
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("4P_NAT_Baseline        [1xSwap]", "#1976D2", "--", 2.0),
        ("4P_SMART_BASE135       [1xSwFr]", "#00897B", "-", 2.4),
        ("PORT_4P_NAT + D1_Don   [1xSwap]", "#2E7D32", "-", 2.6),
        ("PORT_4P_NAT + N1_MR    [1xSwap]", "#7B1FA2", "-.", 2.2),
        ("PORT_4P_NAT + N2_ORB   [1xSwap]", "#E65100", ":", 2.2),
    ]:
        axes[0].plot(x_m, r17_oos[lbl]["m_eq"], label=f"{lbl.strip()} (${r17_oos[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 17 Real-Tick OOS (2025-2026): Orthogonal Portfolio Sleeves & SMART_LOCK Parity")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Shared-Account Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    # Bar chart of 21-Yr Orthogonal Alphas standalone PnL + Corr
    names_o = ["N1\nPullMR", "N2\nSessORB", "N3\nWklyIB", "D1\nDon20"]
    keys_o  = ["N1_TrendPullback_RSI2", "N2_SessionORB_ZeroSwp", "N3_WeeklyIB_NoWknd", "D1_Donchian20_10_Slv"]
    tots_o  = [r17c[k]["tot"] for k in keys_o]
    corrs_o = [r17c[k]["corr"] for k in keys_o]
    bars = axes[1].bar(names_o, tots_o, color=["#7B1FA2", "#E65100", "#FBC02D", "#2E7D32"])
    for b_rect, cr in zip(bars, corrs_o):
        h_v = b_rect.get_height()
        axes[1].text(b_rect.get_x() + b_rect.get_width()/2, h_v + (250 if h_v >= 0 else -500), f"r={cr:+.2f}", ha="center", fontsize=9, fontweight="bold")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("21-Year Standalone PnL & Monthly Correlation to 4P (2004-2024)")
    axes[1].set_ylabel("21-Year Net PnL ($)"); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r17_oos_2025_2026.png", dpi=150)

    with open("/content/hedge_1v1_r17_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r17_results.json", "w") as f:
        json.dump({"r17ab": r17ab, "r17c": r17c, "r17_oos": r17_oos}, f, indent=2)


if __name__ == "__main__":
    main()
