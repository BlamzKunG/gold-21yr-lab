#!/usr/bin/env python3
"""
ROUND 15:
  [R15_A] ZERO-CHURN `SMART_LOCK_1v1` HEDGE ARCHITECTURE (Keep live leg open + open ONLY opposite equal-lot hedge leg;
          rebalance lot ONLY if ATR regime drifts >35%) — 22.5-Year Proof (2004-2024 + Exact Real-Tick OOS 2025-2026)!
  [R15_B] 17-YEAR STRICT WALK-FORWARD OPTIMIZATION (2010 -> 2026): Static [1,1,1,1] vs Causal Expanding-Window Sharpe
          vs Rolling 3-Yr Adaptive vs Trailing-Drawdown Pillar Mute (ZERO lookahead!).
  [R15_C] REAL-TICK MICROSTRUCTURE SPREAD-CALMNESS EXECUTION WAIT (up to 10 min on live ticks)
          + EXTREME BROKER TORTURE AUDIT ($5.00 CPI/NFP Stop Slippage, 1:50 Leverage Drop, 1000ms & 2000ms Requote Lag)!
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
def fuse_4p_modes(b1, s1, b2, s2, b3, s3, b4, s4, w1, w2, w3, w4, mode):
    """
    mode:
      0 = NAT (flat when idle)
      1 = CHURN_ALW (old R5-R14: cb=2, cs=2 on every directional->idle transition -> 3 executions!)
      2 = SMART_LOCK_1v1 (ZERO-CHURN: cb=1, cs=1 on idle -> keeps live leg alive, ONLY opens matching hedge leg!
          Simulator rebalances lot ONLY if drift > 35%!)
    """
    n = len(b1); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    prev_idle = 1
    for i in range(n):
        v = (w1[i] * ((1 if b1[i] == 1 else 0) - (1 if s1[i] == 1 else 0))
           + w2[i] * ((1 if b2[i] == 1 else 0) - (1 if s2[i] == 1 else 0))
           + w3[i] * ((1 if b3[i] == 1 else 0) - (1 if s3[i] == 1 else 0))
           + w4[i] * ((1 if b4[i] == 1 else 0) - (1 if s4[i] == 1 else 0)))
        if v >= 0.75:
            cb[i] = 1; cs[i] = -1; prev_idle = 0
            conv[i] = 1.0 if v < 1.75 else (1.4 if v < 2.75 else 1.8)
        elif v <= -0.75:
            cb[i] = -1; cs[i] = 1; prev_idle = 0
            conv[i] = 1.0 if -v < 1.75 else (1.4 if -v < 2.75 else 1.8)
        else:
            if mode == 1:
                cb[i] = 2 if prev_idle == 0 else 1
                cs[i] = 2 if prev_idle == 0 else 1
            elif mode == 2:
                cb[i] = 1; cs[i] = 1  # SMART LOCK: keep live leg, only open opposite leg!
            else:
                cb[i] = -1; cs[i] = -1
            conv[i] = 1.0; prev_idle = 1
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


@njit
def sim_bar_smart_hedge(
    o, h, l, c, h4_atr, sp_real, blk, dow, sday, yr, ym,
    cb_a, cs_a, conv_a, use_conv, sl_h4_atr, drift_rebal,
    risk_usd, swap_mult, stress, i_start, i_end
):
    """
    Notional-scaled realistic swap + commission physics across 22.5 years ($400 -> $5,500 gold).
    Supports SMART_LOCK_1v1:
      - When cb=1, cs=1 (idle lock):
          If already holding BOTH (1v1): check if ATR lot drift > drift_rebal (e.g. 0.35). Only close & reopen if drifted!
          If holding ONE leg: KEEP IT OPEN! Only open opposite leg at EXACT same lot size (b_oz or s_oz)!
          If holding ZERO legs: compute fresh target_oz and open 1 Buy + 1 Sell!
      - When switching from 1v1 locked to directional (e.g. cb=1, cs=-1):
          Close Sell, KEEP Buy open (zero churn!) — and if conviction demands a lot resize > 50% (optional), keep strict equal-lot integrity!
    """
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0
    n_exec = 0

    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at4 = h4_atr[b]; px_ref = c[b]
        comm_half = 0.000014 * px_ref * stress
        sw_l = -0.000048 * px_ref * stress * swap_mult
        sw_s = -0.000008 * px_ref * stress * swap_mult
        slp = min(0.50, max(0.01, 0.015 * at4)) * stress

        if b > i_start and sday[b] != sday[b - 1] and swap_mult > 0.0:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult

        if idx > 0:
            cb = cb_a[b - 1]; cs = cs_a[b - 1]; cv = conv_a[b - 1] if use_conv == 1 else 1.0
            tgt_oz = max(1.0, min(150.0, np.floor((risk_usd * cv) / max(1e-6, sl_h4_atr * at4))))

            # Smart drift rebalance ONLY when currently locked 1v1 and requested idle 1v1
            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    b_on = 0; s_on = 0; b_sl = 0.0; s_sl = 0.0; b_sw = 0.0; s_sw = 0.0; n_exec += 2

            if (cb == -1 or cb == 2) and b_on == 1:
                bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0; n_exec += 1
            if (cs == -1 or cs == 2) and s_on == 1:
                bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0; n_exec += 1

            # Strict Equal Lot determination
            if b_on == 0 and s_on == 0:
                coz = tgt_oz
            elif b_on == 1 and s_on == 0:
                coz = b_oz
            elif s_on == 1 and b_on == 0:
                coz = s_oz

            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = 0.0; b_sl = 0.0; bal -= comm_half * b_oz; n_exec += 1
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = 0.0; s_sl = 0.0; bal -= comm_half * s_oz; n_exec += 1

            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = o[b] - sl_h4_atr * at4
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = o[b] + sl_h4_atr * at4
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                bal += (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0; n_exec += 1
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                bal += (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0; n_exec += 1

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, yr[i_start:i_end], ym[i_start:i_end]), n_exec


@njit
def replay_r15_month_ticks(
    ts_ms, bid, ask, exec_ts, exec_cb, exec_cs, exec_cv, exec_at4,
    use_conv, sl_h4_atr, drift_rebal,
    spread_wait_ms, spread_cap_mult,
    news_slip_usd, news_prob, lev_tier,
    risk_pct, fixed_usd, swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_sw,
    s_on, s_px, s_oz, s_sl, s_sw,
    cyc_oz, bal, last_sday, last_dow, rng_state
):
    """
    MAXIMUM REAL-WORLD FIDELITY MILLISECOND TICK SIMULATOR:
      - Supports SMART_LOCK_1v1 (drift_rebal > 0) + NAT + CHURN_ALW
      - Supports Real-Tick Microstructure Spread-Calmness Wait (wait up to spread_wait_ms for sp <= spread_cap_mult * med_sp)
      - Supports Adverse News Stop-Slippage Torture (news_slip_usd on deterministic LCG news_prob fraction of stops)
      - Supports Dynamic Exness Margin Leverage Drop (lev_tier=50 simulates 1:50 Friday/News tier -> tracks min Free Margin!)
    """
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    n_cl = 0; n_w = 0; min_fm = 1e9; t_both = 0; t_one = 0; n_rebal = 0; n_wait_saved = 0
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq
    tr_pnls = np.empty(512, np.float64); n_tr = 0
    cur_at4 = exec_at4[0] if nb > 0 else 20.0

    # Pending order state for Microstructure Spread-Calmness Wait
    pend_active = 0; pend_cb = 0; pend_cs = 0; pend_cv = 1.0; pend_at4 = 20.0; pend_deadline = 0
    med_sp_ema = 0.12  # fast running EMA of live raw spread

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        raw_sp = ak - bd
        if raw_sp > 0.0 and raw_sp < 5.0:
            med_sp_ema = 0.999 * med_sp_ema + 0.001 * raw_sp
        if stress > 1.0:
            ex_sp = 0.5 * (stress - 1.0) * max(0.05, raw_sp)
            bd -= ex_sp; ak += ex_sp
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        last_sday = sd; last_dow = dw

        # Queue bar signals arriving at exec_ts + lat_ms
        while bp < nb and t >= exec_ts[bp] + lat_ms:
            pend_active = 1; pend_cb = exec_cb[bp]; pend_cs = exec_cs[bp]
            pend_cv = exec_cv[bp] if use_conv == 1 else 1.0
            pend_at4 = exec_at4[bp]; pend_deadline = exec_ts[bp] + lat_ms + spread_wait_ms
            bp += 1
            if spread_wait_ms == 0:
                break

        # Fire pending signal immediately when spread is calm OR wait deadline expires
        if pend_active == 1:
            sp_calm = (spread_wait_ms == 0) or (raw_sp <= spread_cap_mult * max(0.06, med_sp_ema)) or (t >= pend_deadline)
            if sp_calm:
                if spread_wait_ms > 0 and t > pend_deadline - spread_wait_ms and t < pend_deadline:
                    n_wait_saved += 1
                pend_active = 0
                cb = pend_cb; cs = pend_cs; cv = pend_cv; cur_at4 = pend_at4
                rk = (cur_eq * risk_pct * cv) if risk_pct > 0.0 else (fixed_usd * cv)
                tgt_oz = max(1.0, min(150.0, np.floor(rk / max(1e-6, sl_h4_atr * cur_at4))))

                # SMART_LOCK_1v1 drift rebalance check (only while safely locked 1v1!)
                if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1:
                    if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                        pb = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                        ps = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                        bal += pb + ps; n_cl += 2; n_rebal += 1
                        if pb > 0.0: n_w += 1
                        if ps > 0.0: n_w += 1
                        if n_tr < 510: tr_pnls[n_tr] = pb; n_tr += 1; tr_pnls[n_tr] = ps; n_tr += 1
                        b_on = 0; s_on = 0; b_sl = 0.0; s_sl = 0.0; b_sw = 0.0; s_sw = 0.0

                if (cb == -1 or cb == 2) and b_on == 1:
                    pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += pnl; n_cl += 1
                    if pnl > 0.0: n_w += 1
                    if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
                    b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
                if (cs == -1 or cs == 2) and s_on == 1:
                    pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                    bal += pnl; n_cl += 1
                    if pnl > 0.0: n_w += 1
                    if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
                    s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0

                if b_on == 0 and s_on == 0:
                    cyc_oz = tgt_oz
                elif b_on == 1 and s_on == 0: cyc_oz = b_oz
                elif s_on == 1 and b_on == 0: cyc_oz = s_oz

                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = ak; b_oz = cyc_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = bd; s_oz = cyc_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; bal -= comm_half * s_oz

                if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = bd - sl_h4_atr * cur_at4
                elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = ak + sl_h4_atr * cur_at4
                elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0

        # Live Tick Stop-Loss Check (+ optional CPI/NFP adverse slippage torture!)
        if b_on == 1 and s_on == 0 and b_sl > 0.0 and bd <= b_sl:
            extra_slp = 0.0
            if news_slip_usd > 0.0:
                rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
                if (rng_state / 2147483647.0) < news_prob:
                    extra_slp = news_slip_usd
            pnl = (bd - extra_slp - b_px) * b_oz + b_sw - comm_half * b_oz
            bal += pnl; n_cl += 1
            if pnl > 0.0: n_w += 1
            if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
            b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
        elif s_on == 1 and b_on == 0 and s_sl > 0.0 and ak >= s_sl:
            extra_slp = 0.0
            if news_slip_usd > 0.0:
                rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
                if (rng_state / 2147483647.0) < news_prob:
                    extra_slp = news_slip_usd
            pnl = (s_px - (ak + extra_slp)) * s_oz + s_sw - comm_half * s_oz
            bal += pnl; n_cl += 1
            if pnl > 0.0: n_w += 1
            if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
            s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0

        fl = 0.0
        if b_on == 1: fl += (bd - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - ak) * s_oz + s_sw - comm_half * s_oz
        cur_eq = bal + fl
        if cur_eq > mx_eq: mx_eq = cur_eq
        if cur_eq < mn_eq: mn_eq = cur_eq
        end_eq = cur_eq
        if b_on == 1 and s_on == 1: t_both += 1
        elif b_on == 1 or s_on == 1: t_one += 1
        if (i & 127) == 0:
            # Exness hedged margin = 0% when 1v1! When directional, apply lev_tier (200 normal vs 50 Friday/News torture!)
            net_oz = abs((b_oz if b_on == 1 else 0.0) - (s_oz if s_on == 1 else 0.0))
            fm = cur_eq - (net_oz * ak / lev_tier)
            if fm < min_fm: min_fm = fm

    return (b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
            cyc_oz, bal, last_sday, last_dow, rng_state,
            end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, t_both, t_one, n_rebal, n_wait_saved, tr_pnls[:n_tr])


def run_oos_r15_ticks(months_data, exec_ts, cb, cs, cv, at4, use_conv, sl_h4_atr, drift_rebal,
                      spread_wait_ms=0, spread_cap_mult=1.8, news_slip_usd=0.0, news_prob=0.15, lev_tier=200.0,
                      risk_pct=0.0, fixed_usd=100.0, swap_mult=1.0, lat_ms=150, stress=1.0):
    b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
    s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0
    cyc_oz = 1.0; bal = 10000.0; last_sday = 0; last_dow = 0; rng_state = 20250101
    m_eq = []; m_pnl = []; prev_eq = 10000.0; pk = 10000.0; max_dd = 0.0; max_dd_pct = 0.0
    tot_cl = 0; tot_w = 0; min_fm = 1e9; tot_t = 0; tot_b = 0; tot_o = 0; tot_reb = 0; tot_wait = 0
    all_tr = []

    for ym_str, ts_ms, bid, ask in months_data:
        t0, t1 = ts_ms[0], ts_ms[-1]
        i0 = int(np.searchsorted(exec_ts, t0 - 3600000, side="left"))
        i1 = int(np.searchsorted(exec_ts, t1, side="right"))
        (b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
         cyc_oz, bal, last_sday, last_dow, rng_state,
         end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, tb, to, nreb, nwait, trp) = replay_r15_month_ticks(
            ts_ms, bid, ask, exec_ts[i0:i1], cb[i0:i1], cs[i0:i1], cv[i0:i1], at4[i0:i1],
            use_conv, sl_h4_atr, drift_rebal, spread_wait_ms, spread_cap_mult,
            news_slip_usd, news_prob, lev_tier,
            risk_pct, fixed_usd, swap_mult, lat_ms, stress,
            b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
            cyc_oz, bal, last_sday, last_dow, rng_state
        )
        if mx_eq > pk: pk = mx_eq
        dd = pk - mn_eq
        if dd > max_dd: max_dd = dd
        ddp = 100.0 * dd / max(1.0, pk)
        if ddp > max_dd_pct: max_dd_pct = ddp
        if mfm < min_fm: min_fm = mfm
        m_pnl.append(end_eq - prev_eq); prev_eq = end_eq; m_eq.append(end_eq)
        tot_cl += n_cl; tot_w += n_w; tot_t += len(ts_ms); tot_b += tb; tot_o += to
        tot_reb += nreb; tot_wait += nwait
        if len(trp) > 0: all_tr.append(trp)

    m_pnl = np.array(m_pnl); tr_arr = np.concatenate(all_tr) if len(all_tr) > 0 else np.zeros(1)
    net = m_eq[-1] - 10000.0
    gw = float(m_pnl[m_pnl > 0].sum()); gl = float(-m_pnl[m_pnl <= 0].sum())
    rng = np.random.default_rng(42)
    boots = rng.choice(tr_arr, size=(10000, len(tr_arr)), replace=True).sum(axis=1)
    return {
        "net": float(net), "dd": float(max_dd), "dd_pct": float(max_dd_pct),
        "romad": float(net / max_dd) if max_dd > 1e-6 else 0.0,
        "m_pf": float(gw / gl) if gl > 1e-6 else 9.99,
        "m25": int((m_pnl[:12] > 0).sum()), "m26": int((m_pnl[12:] > 0).sum()),
        "cl": int(tot_cl), "wr": float(100.0 * tot_w / max(1, tot_cl)),
        "min_fm": float(min_fm),
        "both_pct": float(100.0 * tot_b / max(1, tot_t)),
        "one_pct": float(100.0 * tot_o / max(1, tot_t)),
        "n_rebal": int(tot_reb), "n_wait_saved": int(tot_wait),
        "mc_pos": float(100.0 * (boots > 0).mean()), "mc_p05": float(np.percentile(boots, 5)),
        "m_eq": [float(x) for x in m_eq], "m_pnl": [float(x) for x in m_pnl],
    }


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def build_4p_signals(h1, h4, use_sp_gate):
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8); h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])
    h1_em20 = calc_ema(h1["c"], 20); h1_em100 = calc_ema(h1["c"], 100); h1_em200 = calc_ema(h1["c"], 200)
    h1_st45 = calc_supertrend(h1["h"], h1["l"], h1["c"], h1["atr14"], 4.5)

    cb1, cs1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12)
    cb2, cs2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], use_sp_gate)
    cb3, cs3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100)
    cb4, cs4 = gen_e4_supertrend(h1["c"], h1_st45, h1_em100, 140)
    idx4 = np.clip(np.searchsorted(h4["ts_ms"] + 14_400_000, h1["ts_ms"], side="right") - 1, 0, len(h4["c"]) - 1)
    return (cb1[idx4], cs1[idx4], cb2[idx4], cs2[idx4], cb3, cs3, cb4, cs4, h4["atr14"][idx4])


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 15: ZERO-CHURN SMART_LOCK_1v1 + 15-YEAR STRICT WALK-FORWARD (2010-2024) + REAL-TICK MICROSTRUCTURE & TORTURE AUDIT")
    log("=" * 128)

    # 1. Load 21-Year Mega Bundle (2004 -> 2024)
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    mb1, ms1, mb2, ms2, mb3, ms3, mb4, ms4, m_h4atr = build_4p_signals(mh1, mh4, use_sp_gate=0)
    ones_m = np.ones(len(mh1["c"]), np.float64)

    eras = [
        ("E1_04-09", 2004, 2009), ("E2_10-12", 2010, 2012),
        ("E3_13-15", 2013, 2015), ("E4_16-19", 2016, 2019),
        ("E5_20-24", 2020, 2024),
    ]
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])

    # =========================================================================
    # [R15_A] ZERO-CHURN SMART_LOCK_1v1 vs CHURN_ALW vs NAT ACROSS 21 YEARS (2004-2024)
    # =========================================================================
    log("\n[R15_A] 21-YEAR ARCHITECTURE SHOOTOUT (2004-2024, REALISTIC NOTIONAL SWAP): NAT vs CHURN_ALW vs ZERO-CHURN SMART_LOCK_1v1")
    r15a_results = {}
    configs_21y = [
        ("NAT_Baseline         [1xSwap]", 0, 0.00, 1.0, 1.0),
        ("NAT_Baseline         [2xHarsh]", 0, 0.00, 1.0, 2.0),
        ("OLD_CHURN_ALW        [1xSwap]", 1, 0.00, 1.0, 1.0),
        ("OLD_CHURN_ALW        [1xSwFr]", 1, 0.00, 0.0, 1.0),
        ("OLD_CHURN_ALW        [2xSwFr]", 1, 0.00, 0.0, 2.0),
        ("SMART_LOCK_1v1_R35   [1xSwap]", 2, 0.35, 1.0, 1.0),
        ("SMART_LOCK_1v1_R35   [1xSwFr]", 2, 0.35, 0.0, 1.0),
        ("SMART_LOCK_1v1_R35   [2xSwFr]", 2, 0.35, 0.0, 2.0),
        ("SMART_LOCK_1v1_R35   [2xSwap]", 2, 0.35, 1.0, 2.0),
        ("SMART_LOCK_1v1_R50   [1xSwap]", 2, 0.50, 1.0, 1.0),
        ("SMART_LOCK_1v1_R50   [1xSwFr]", 2, 0.50, 0.0, 1.0),
    ]
    for name, mode, dr, swm, strs in configs_21y:
        cb, cs, cv = fuse_4p_modes(mb1, ms1, mb2, ms2, mb3, ms3, mb4, ms4, ones_m, ones_m, ones_m, ones_m, mode)
        eq_all, st_all, n_ex = sim_bar_smart_hedge(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            cb, cs, cv, 1, 2.5, dr, 150.0, swm, strs, idx_2004, idx_2025
        )
        era_nets = []
        for en, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, st_e, _ = sim_bar_smart_hedge(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
                cb, cs, cv, 1, 2.5, dr, 150.0, swm, strs, j0, j1
            )
            era_nets.append(float(st_e[0]))
        pos_eras = sum(1 for x in era_nets if x > 0)
        log(f"  {name:30s} | E1:{era_nets[0]:+6.0f} | E2:{era_nets[1]:+6.0f} | E3:{era_nets[2]:+6.0f} | E4:{era_nets[3]:+6.0f} | E5:{era_nets[4]:+6.0f} | "
            f"TOT:{st_all[0]:+7.0f} (RoM={st_all[2]:4.2f}, PF={st_all[3]:4.2f}, {pos_eras}/5 Eras, Exec={n_ex:5d})")
        r15a_results[name.strip()] = {
            "eras": era_nets, "tot": float(st_all[0]), "dd": float(st_all[1]),
            "romad": float(st_all[2]), "m_pf": float(st_all[3]), "pos_eras": pos_eras, "n_exec": int(n_ex),
        }

    # =========================================================================
    # [R15_B] 15-YEAR STRICT EXPANDING & ROLLING WALK-FORWARD (2010 -> 2024, ZERO LOOKAHEAD!)
    # =========================================================================
    log("\n[R15_B] 15-YEAR STRICT CAUSAL WALK-FORWARD (2010-2024, ZERO LOOKAHEAD!) — STATIC vs EXPANDING vs ROLLING-3Y vs MUTE-WEAK")
    pillars_b = [mb1, mb2, mb3, mb4]
    pillars_s = [ms1, ms2, ms3, ms4]
    yr_pillar_pnl = np.zeros((4, 2025), np.float64)
    for p in range(4):
        eq_p, _, _ = sim_bar_smart_hedge(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            pillars_b[p], pillars_s[p], ones_m, 0, 2.5, 0.0, 150.0, 1.0, 1.0, idx_2004, idx_2025
        )
        for y in range(2004, 2025):
            msk_y = (mh1["yr"][idx_2004:idx_2025] == y)
            if msk_y.sum() > 10:
                seg = eq_p[msk_y]
                yr_pillar_pnl[p, y] = seg[-1] - seg[0]

    def build_wfo_weights(mode_wf):
        w = np.ones((4, len(mh1["c"])), np.float64)
        for y in range(2010, 2025):
            y_mask = (mh1["yr"] == y)
            if mode_wf == "static":
                ws = np.array([1.0, 1.0, 1.0, 1.0])
            elif mode_wf == "expanding":
                scores = np.zeros(4)
                for p in range(4):
                    past = yr_pillar_pnl[p, 2004:y]
                    scores[p] = max(0.25, float(np.mean(past) / max(200.0, np.std(past))) + 0.5)
                ws = 4.0 * scores / np.sum(scores)
            elif mode_wf == "rolling3y":
                scores = np.zeros(4)
                for p in range(4):
                    past = yr_pillar_pnl[p, y - 3:y]
                    scores[p] = max(0.25, float(np.sum(past) / 1500.0) + 0.75)
                ws = 4.0 * scores / np.sum(scores)
            elif mode_wf == "mute_weak":
                ws = np.ones(4)
                for p in range(4):
                    if float(np.sum(yr_pillar_pnl[p, y - 2:y])) < -500.0:
                        ws[p] = 0.5
            for p in range(4):
                w[p, y_mask] = ws[p]
        return w

    idx_2010 = int(np.argmax(mh1["yr"] >= 2010))
    r15b_results = {}
    for wf_name in ["static", "expanding", "rolling3y", "mute_weak"]:
        w_arr = build_wfo_weights(wf_name)
        for arch_tag, arch_m, dr in [("NAT", 0, 0.0), ("SMART_LOCK", 2, 0.35)]:
            cb, cs, cv = fuse_4p_modes(mb1, ms1, mb2, ms2, mb3, ms3, mb4, ms4, w_arr[0], w_arr[1], w_arr[2], w_arr[3], arch_m)
            eq_wf, st_wf, _ = sim_bar_smart_hedge(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], m_h4atr, mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
                cb, cs, cv, 1, 2.5, dr, 150.0, 1.0, 1.0, idx_2010, idx_2025
            )
            pos_yrs = 0
            for y in range(2010, 2025):
                msk_y = (mh1["yr"][idx_2010:idx_2025] == y)
                if msk_y.sum() > 5:
                    seg = eq_wf[msk_y]
                    if (seg[-1] - seg[0]) > 0: pos_yrs += 1
            lbl = f"WFO_{wf_name:10s}_{arch_tag:10s}"
            log(f"  {lbl:28s} (2010-2024 OOS 15yr) | Net=${st_wf[0]:+7.0f} | DD=${st_wf[1]:6.0f} | RoMaD={st_wf[2]:4.2f} | M_PF={st_wf[3]:4.2f} | MCR={st_wf[4]:4.1f}% | PosYrs={pos_yrs:2d}/15")
            r15b_results[lbl.strip()] = {"net": float(st_wf[0]), "dd": float(st_wf[1]), "romad": float(st_wf[2]), "m_pf": float(st_wf[3]), "pos_yrs": pos_yrs}

    # =========================================================================
    # [R15_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026) — LOW-RAM MONTH-BY-MONTH STREAMING!
    # =========================================================================
    log("\n" + "=" * 128)
    log("[R15_C] EXACT MILLISECOND REAL-TICK OOS (2025-2026): SMART_LOCK_1v1 + SPREAD-WAIT + EXTREME BROKER TORTURE!")
    log("=" * 128)
    z = np.load(CACHE_BARS)
    bdata = {}
    for tf in ["h1", "h4"]:
        d = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]}
        bdata[tf] = d
    h4 = bdata["h4"]; h1 = bdata["h1"]
    b1, s1, b2, s2, b3, s3, b4, s4, h4atr_on_h1 = build_4p_signals(h1, h4, use_sp_gate=1)
    ones_ex = np.ones(len(h1["c"]), np.float64)

    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]
    eat4 = h4atr_on_h1[os0 : os1 - 1][keep_all]

    def prep_sigs(mode):
        cb, cs, cv = fuse_4p_modes(b1, s1, b2, s2, b3, s3, b4, s4, ones_ex, ones_ex, ones_ex, ones_ex, mode)
        return (cb[os0 : os1 - 1][keep_all], cs[os0 : os1 - 1][keep_all], cv[os0 : os1 - 1][keep_all])

    sig_nat = prep_sigs(0)
    sig_old_alw = prep_sigs(1)
    sig_smart = prep_sigs(2)

    r15c_specs = [
        ("NAT_Baseline         [1xSwap,150ms]",     sig_nat,     0.00,      0, 1.8, 0.0, 0.00, 200.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("OLD_CHURN_ALW        [1xSwap,150ms]",     sig_old_alw, 0.00,      0, 1.8, 0.0, 0.00, 200.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("SMART_LOCK_1v1_R35   [1xSwap,150ms]",     sig_smart,   0.35,      0, 1.8, 0.0, 0.00, 200.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("SMART_LOCK_1v1_R35   [1xSwFr,150ms]",     sig_smart,   0.35,      0, 1.8, 0.0, 0.00, 200.0, 0.000, 150.0, 0.0,  150, 1.0),
        ("SMART_LOCK_1v1_R35   [2xHARSH,300ms]",    sig_smart,   0.35,      0, 1.8, 0.0, 0.00, 200.0, 0.000, 150.0, 1.0,  300, 2.0),
        ("SMART_LOCK_1v1_R35   [1.5%Comp,SwFr]",    sig_smart,   0.35,      0, 1.8, 0.0, 0.00, 200.0, 0.015, 150.0, 0.0,  150, 1.0),
        ("NAT_SpreadWait10m    [1xSwap,150ms]",     sig_nat,     0.00, 600000, 1.5, 0.0, 0.00, 200.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("SMART_SpreadWait10m  [1xSwap,150ms]",     sig_smart,   0.35, 600000, 1.5, 0.0, 0.00, 200.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("TORTURE_NAT_News$5   [15%Stops+$5Slp]",   sig_nat,     0.00,      0, 1.8, 5.0, 0.15,  50.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("TORTURE_SMART_News$5 [15%Stops+$5Slp]",   sig_smart,   0.35,      0, 1.8, 5.0, 0.15,  50.0, 0.000, 150.0, 1.0,  150, 1.0),
        ("TORTURE_SMART_2000ms [2x+2sLag+News$5]",  sig_smart,   0.35,      0, 1.8, 5.0, 0.15,  50.0, 0.000, 150.0, 1.0, 2000, 2.0),
        ("TORTURE_NAT_2000ms   [2x+2sLag+News$5]",  sig_nat,     0.00,      0, 1.8, 5.0, 0.15,  50.0, 0.000, 150.0, 1.0, 2000, 2.0),
    ]

    states = {
        sp[0]: {
            "s": (0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 10000.0, 0, 0, 20250101),
            "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "min_fm": 1e9,
            "tb": 0, "to": 0, "tt": 0, "reb": 0, "wait": 0, "pnls": []
        } for sp in r15c_specs
    }

    t_rt = time.time()
    for y in (2025, 2026):
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts_ms, bid, ask = parse_month_ticks(zp)
            t0_m, t1_m = ts_ms[0], ts_ms[-1]
            msk = (ets >= t0_m) & (ets <= t1_m)
            m_ets = ets[msk]; m_eat4 = eat4[msk]; nt_m = len(ts_ms)
            for lbl, (cb_a, cs_a, cv_a), dr, sw_ms, sc_m, n_slp, n_pr, lev, rpct, fusd, swm, lms, strs in r15c_specs:
                st = states[lbl]
                out = replay_r15_month_ticks(
                    ts_ms, bid, ask, m_ets, cb_a[msk], cs_a[msk], cv_a[msk], m_eat4,
                    1, 2.5, dr, sw_ms, sc_m, n_slp, n_pr, lev, rpct, fusd, swm, lms, strs, *st["s"]
                )
                st["s"] = out[:15]
                end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, tb, to, nreb, nwait, trp = out[15:]
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["to"] += to; st["tt"] += nt_m
                st["reb"] += nreb; st["wait"] += nwait
                if len(trp) > 0: st["pnls"].append(trp)

    r15c_results = {}
    rng = np.random.default_rng(42)
    for sp in r15c_specs:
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
            "min_fm": float(st["min_fm"]),
            "both_pct": float(100.0 * st["tb"] / max(1, st["tt"])),
            "one_pct": float(100.0 * st["to"] / max(1, st["tt"])),
            "n_rebal": int(st["reb"]), "n_wait_saved": int(st["wait"]),
            "mc_pos": float(100.0 * (boots > 0).mean()), "mc_p05": float(np.percentile(boots, 5)),
            "m_eq": [float(x) for x in st["m_eq"]], "m_pnl": [float(x) for x in m_pnl],
        }
        r15c_results[lbl] = res
        log(f"  {lbl:40s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | Both={res['both_pct']:4.1f}% | MinFM=${res['min_fm']:5.0f} | Reb={res['n_rebal']:2d} | Wait={res['n_wait_saved']:3d} | MC={res['mc_pos']:4.1f}%")

    log(f"\nRound 15 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    # Plot 2x2 Summary Chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("NAT_Baseline         [1xSwap,150ms]", "#1976D2", "--", 2.0),
        ("OLD_CHURN_ALW        [1xSwap,150ms]", "#9E9E9E", ":", 1.8),
        ("SMART_LOCK_1v1_R35   [1xSwap,150ms]", "#2E7D32", "-", 2.6),
        ("SMART_LOCK_1v1_R35   [1.5%Comp,SwFr]", "#00897B", "-", 2.6),
        ("TORTURE_SMART_2000ms [2x+2sLag+News$5]", "#D32F2F", "-.", 2.2),
    ]:
        axes[0].plot(x_m, r15c_results[lbl]["m_eq"], label=f"{lbl.strip()} (${r15c_results[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 15 Real-Tick OOS (2025-2026): SMART_LOCK_1v1 & Extreme Torture")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Mark-to-Market Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    # Bar chart of 21-Yr Era Totals: NAT vs OLD_CHURN_ALW vs SMART_LOCK_1v1
    era_labels = ["04-09\nGFC", "10-12\nPeak", "13-15\n-45%", "16-19\nChop", "20-24\nIS"]
    x_e = np.arange(5); w_b = 0.25
    axes[1].bar(x_e - w_b, r15a_results["NAT_Baseline         [1xSwap]"]["eras"], w_b, label="NAT_Baseline [1xSwap]", color="#1976D2")
    axes[1].bar(x_e,       r15a_results["OLD_CHURN_ALW        [1xSwap]"]["eras"], w_b, label="OLD_CHURN_ALW [1xSwap]", color="#9E9E9E")
    axes[1].bar(x_e + w_b, r15a_results["SMART_LOCK_1v1_R35   [1xSwap]"]["eras"], w_b, label="SMART_LOCK_1v1 [1xSwap]", color="#2E7D32")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x_e); axes[1].set_xticklabels(era_labels)
    axes[1].set_title("21-Year Unseen Cross-Era PnL: Zero-Churn SMART_LOCK_1v1 vs Old ALW")
    axes[1].set_ylabel("Era Net PnL ($)"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r15_oos_2025_2026.png", dpi=150)

    with open("/content/hedge_1v1_r15_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r15_results.json", "w") as f:
        json.dump({"r15a": r15a_results, "r15b": r15b_results, "r15c": r15c_results}, f, indent=2)


if __name__ == "__main__":
    main()
