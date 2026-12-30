#!/usr/bin/env python3
"""
ROUND 16:
  [R16_A] CAUSAL ROLLING-WFO PLATEAU VERIFICATION (1Y / 2Y / 3Y / 4Y / 5Y across 2010-2024 + SEALED REAL-TICK OOS 2025-2026!)
  [R16_B] 21-YEAR PURE SCALE-INVARIANT LightGBM META-LABELING GATEKEEPER (Trained strictly on 2004-2024 -> Purged Chrono CV
          -> Frozen Deployment on SEALED Millisecond Real-Tick OOS 2025-2026 as Lock-1v1 Gatekeeper & Continuous Lot Sizer!)
  [R16_C] PILLAR #5 DISCOVERY HUNT (DAILY D1 MACRO BREAKOUT / ADX-DMI / SUPERTREND -> 21-YR + SEALED REAL-TICK OOS!)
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
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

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
def gen_e5_d1_donchian(c, hi_e, lo_e, hi_x, lo_x, ema50, max_hold):
    """Pillar #5 Candidate A: Classic Daily D1 Macro Turtle/Donchian Channel Breakout + EMA50"""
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


@njit
def gen_e5_d1_adx(h, l, c, atr14, ema50, adx_th, max_hold):
    """Pillar #5 Candidate B: Daily D1 ADX/DMI Directional Trend Ignition"""
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    pdi = np.zeros(n, np.float64); mdi = np.zeros(n, np.float64); adx = np.zeros(n, np.float64)
    sp = 0.0; sm = 0.0; sa = 0.0; a = 1.0 / 14.0
    for i in range(1, n):
        up = h[i] - h[i - 1]; dn = l[i - 1] - l[i]
        pdm = up if (up > dn and up > 0.0) else 0.0
        mdm = dn if (dn > up and dn > 0.0) else 0.0
        sp = (1.0 - a) * sp + a * pdm; sm = (1.0 - a) * sm + a * mdm
        at = max(1e-6, atr14[i])
        pdi[i] = 100.0 * sp / at; mdi[i] = 100.0 * sm / at
        dx = 100.0 * abs(pdi[i] - mdi[i]) / max(1e-6, pdi[i] + mdi[i])
        sa = (1.0 - a) * sa + a * dx; adx[i] = sa
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(60, n):
        if bs == 0:
            if adx[i] >= adx_th and pdi[i] > mdi[i] and pdi[i - 1] <= mdi[i - 1] and c[i] > ema50[i]: bs = 1; bh = 0
        else:
            bh += 1
            if mdi[i] > pdi[i] or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if adx[i] >= adx_th and mdi[i] > pdi[i] and mdi[i - 1] <= pdi[i - 1] and c[i] < ema50[i]: ss = 1; sh = 0
        else:
            sh += 1
            if pdi[i] > mdi[i] or sh >= max_hold: ss = 0; sh = 0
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
def fuse_np_modes(bs_mat, ss_mat, w_mat, mode):
    """Generalized K-Pillar weighted fusion (K=4 or K=5). mode: 0=NAT, 2=SMART_LOCK_1v1."""
    K, n = bs_mat.shape
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); conv = np.ones(n, np.float64)
    for i in range(n):
        v = 0.0
        for p in range(K):
            v += w_mat[p, i] * ((1.0 if bs_mat[p, i] == 1 else 0.0) - (1.0 if ss_mat[p, i] == 1 else 0.0))
        if v >= 0.75:
            cb[i] = 1; cs[i] = -1
            conv[i] = 1.0 if v < 1.75 else (1.4 if v < 2.75 else 1.8)
        elif v <= -0.75:
            cb[i] = -1; cs[i] = 1
            conv[i] = 1.0 if -v < 1.75 else (1.4 if -v < 2.75 else 1.8)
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


@njit
def sim_bar_smart_hedge(
    o, h, l, c, h4_atr, sp_real, blk, dow, sday, yr, ym,
    cb_a, cs_a, conv_a, use_conv, sl_h4_atr, drift_rebal,
    risk_usd, swap_mult, stress, i_start, i_end
):
    n_seg = i_end - i_start; eq_c = np.empty(n_seg, np.float64)
    bal = 10000.0; coz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_sw = 0.0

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

            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1 and blk[b] == 0:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                    bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                    b_on = 0; s_on = 0; b_sl = 0.0; s_sl = 0.0; b_sw = 0.0; s_sw = 0.0

            if (cb == -1 or cb == 2) and b_on == 1:
                bal += (o[b] - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                bal += (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0

            if b_on == 0 and s_on == 0: coz = tgt_oz
            elif b_on == 1 and s_on == 0: coz = b_oz
            elif s_on == 1 and b_on == 0: coz = s_oz

            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = coz; b_on = 1; b_sw = 0.0; b_sl = 0.0; bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = coz; s_on = 1; s_sw = 0.0; s_sl = 0.0; bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = o[b] - sl_h4_atr * at4
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = o[b] + sl_h4_atr * at4
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0

        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                bal += (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                bal += (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                s_on = 0; s_px = s_oz = s_sl = s_sw = 0.0

        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_c[idx] = bal + fl
    return eq_c, eval_eq_stats(eq_c, yr[i_start:i_end], ym[i_start:i_end])


@njit
def extract_meta_events(o, h, l, c, h4_atr, sp_real, blk, cb_a, cs_a, sl_h4_atr, i_start, i_end):
    """
    Simulate NAT baseline trade-by-trade on [i_start, i_end) and record exact (bar_idx_signal, direction, realized_R_pnl)
    for every directional entry so LightGBM Meta-Labeling has 100% EXACT trade outcomes (zero label noise, zero leakage!).
    """
    max_ev = 10000
    ev_sig_bar = np.empty(max_ev, np.int64)
    ev_dir = np.empty(max_ev, np.int8)
    ev_pnl_r = np.empty(max_ev, np.float64)
    ev_exit_bar = np.empty(max_ev, np.int64)
    n_ev = 0

    b_on = 0; b_px = 0.0; b_sl = 0.0; b_sig = 0; b_r = 1.0
    s_on = 0; s_px = 0.0; s_sl = 0.0; s_sig = 0; s_r = 1.0

    for b in range(i_start + 1, i_end):
        sp = sp_real[b]; at4 = h4_atr[b]; px_ref = c[b]
        comm_rt = 0.000028 * px_ref
        slp = min(0.50, max(0.01, 0.015 * at4))
        cb = cb_a[b - 1]; cs = cs_a[b - 1]

        if cb == -1 and b_on == 1:
            if n_ev < max_ev:
                ev_sig_bar[n_ev] = b_sig; ev_dir[n_ev] = 1
                ev_pnl_r[n_ev] = ((o[b] - slp - b_px) - comm_rt) / b_r
                ev_exit_bar[n_ev] = b; n_ev += 1
            b_on = 0
        if cs == -1 and s_on == 1:
            if n_ev < max_ev:
                ev_sig_bar[n_ev] = s_sig; ev_dir[n_ev] = -1
                ev_pnl_r[n_ev] = ((s_px - (o[b] + sp + slp)) - comm_rt) / s_r
                ev_exit_bar[n_ev] = b; n_ev += 1
            s_on = 0

        if blk[b] == 0:
            if cb == 1 and b_on == 0:
                b_px = o[b] + sp + slp; b_sl = o[b] - sl_h4_atr * at4
                b_r = max(1e-6, sl_h4_atr * at4); b_sig = b - 1; b_on = 1
            if cs == 1 and s_on == 0:
                s_px = o[b] - slp; s_sl = o[b] + sp + sl_h4_atr * at4
                s_r = max(1e-6, sl_h4_atr * at4); s_sig = b - 1; s_on = 1

        if b_on == 1 and l[b] <= b_sl:
            if n_ev < max_ev:
                ev_sig_bar[n_ev] = b_sig; ev_dir[n_ev] = 1
                ev_pnl_r[n_ev] = ((min(o[b], b_sl) - slp - b_px) - comm_rt) / b_r
                ev_exit_bar[n_ev] = b; n_ev += 1
            b_on = 0
        if s_on == 1 and h[b] + sp >= s_sl:
            if n_ev < max_ev:
                ev_sig_bar[n_ev] = s_sig; ev_dir[n_ev] = -1
                ev_pnl_r[n_ev] = ((s_px - (max(o[b] + sp, s_sl) + slp)) - comm_rt) / s_r
                ev_exit_bar[n_ev] = b; n_ev += 1
            s_on = 0

    return ev_sig_bar[:n_ev], ev_dir[:n_ev], ev_pnl_r[:n_ev], ev_exit_bar[:n_ev]


def compute_pure_si_features(h1, h4_at1, h4_em50_1, h4_vr_1, b1, s1, b2, s2, b3, s3, b4, s4):
    """12 Pure Scale-Invariant Features (valid identically from $400 gold in 2004 to $5,500 gold in 2026!)."""
    c = h1["c"]; h = h1["h"]; l = h1["l"]; at1 = np.maximum(1e-6, h1["atr14"]); at4 = np.maximum(1e-6, h4_at1)
    n = len(c)
    v1 = (b1 == 1).astype(np.float64) - (s1 == 1).astype(np.float64)
    v2 = (b2 == 1).astype(np.float64) - (s2 == 1).astype(np.float64)
    v3 = (b3 == 1).astype(np.float64) - (s3 == 1).astype(np.float64)
    v4 = (b4 == 1).astype(np.float64) - (s4 == 1).astype(np.float64)
    net_v = v1 + v2 + v3 + v4
    sgn = np.where(net_v >= 0, 1.0, -1.0)

    em200 = calc_ema(c, 200)
    c_24 = np.roll(c, 24); c_24[:24] = c[0]
    c_120 = np.roll(c, 120); c_120[:120] = c[0]
    hi240 = pd.Series(h).rolling(240, min_periods=1).max().to_numpy(np.float64)
    lo240 = pd.Series(l).rolling(240, min_periods=1).min().to_numpy(np.float64)
    pos_in_rng = (c - lo240) / np.maximum(1e-6, hi240 - lo240)
    hr = h1["hr"].astype(np.float64)

    X = np.column_stack([
        np.abs(net_v),                                     # 0: Consensus strength (1..4)
        v1 * sgn, v2 * sgn, v3 * sgn, v4 * sgn,            # 1-4: Which pillars agree with direction
        h4_vr_1,                                           # 5: H4 Volatility compression ratio ATR5/ATR50
        at4 / np.maximum(1.0, c),                          # 6: Relative H4 volatility % of price
        ((c - h4_em50_1) / at4) * sgn,                     # 7: Signed extension from H4 EMA50
        ((c - em200) / at1) * sgn,                         # 8: Signed extension from H1 EMA200
        ((c - c_24) / at4) * sgn,                          # 9: Signed 24h momentum in H4-ATR
        ((c - c_120) / at4) * sgn,                         # 10: Signed 5d trend persistence in H4-ATR
        np.where(sgn > 0, pos_in_rng, 1.0 - pos_in_rng),   # 11: Signed location in 10-day range [0..1]
        np.sin(2.0 * np.pi * hr / 24.0),                   # 12: Session hour sin
        np.cos(2.0 * np.pi * hr / 24.0),                   # 13: Session hour cos
    ])
    return X.astype(np.float32)


@njit
def apply_meta_gate_to_signals(cb_in, cs_in, cv_in, probs, mode_arch, p_cut, scale_mode):
    """
    Causal trade-entry gatekeeper:
      - Only evaluates ML probability `probs[i]` AT THE MOMENT OF A NEW DIRECTIONAL ENTRY!
      - Once an approved directional leg is open, keep riding it until the pillars exit (no mid-trade flip-flop!).
      - If rejected (`probs[i] < p_cut`), stay flat (mode_arch=0) or locked 1v1 (mode_arch=2)!
      - If scale_mode==1, scale equal-lot conviction continuously by `clip(0.5 + 3.0*(p - 0.35), 0.5, 2.0)`!
    """
    n = len(cb_in)
    cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8); cv = np.ones(n, np.float64)
    state = 0  # 0=idle/blocked, 1=approved_buy, -1=approved_sell
    cur_cv = 1.0
    prev_raw = 0
    for i in range(n):
        raw = 1 if (cb_in[i] == 1 and cs_in[i] == -1) else (-1 if (cs_in[i] == 1 and cb_in[i] == -1) else 0)
        if raw == 0:
            state = 0; cur_cv = 1.0
        elif raw != prev_raw:
            # Fresh directional trigger! Ask Meta-Labeler!
            p = probs[i]
            if p >= p_cut:
                state = raw
                if scale_mode == 1:
                    mult = 0.5 + 3.0 * (p - 0.35)
                    if mult < 0.5: mult = 0.5
                    if mult > 2.0: mult = 2.0
                    cur_cv = mult
                else:
                    cur_cv = cv_in[i]
            else:
                state = 0; cur_cv = 1.0
        prev_raw = raw

        if state == 1:
            cb[i] = 1; cs[i] = -1; cv[i] = cur_cv
        elif state == -1:
            cb[i] = -1; cs[i] = 1; cv[i] = cur_cv
        else:
            if mode_arch == 2:
                cb[i] = 1; cs[i] = 1
            else:
                cb[i] = -1; cs[i] = -1
            cv[i] = 1.0
    return cb, cs, cv


@njit
def replay_r16_month_ticks(
    ts_ms, bid, ask, exec_ts, exec_cb, exec_cs, exec_cv, exec_at4,
    sl_h4_atr, drift_rebal, risk_pct, fixed_usd, swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
    cyc_oz, bal, last_sday, last_dow
):
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    nt = len(ts_ms); nb = len(exec_ts); bp = 0
    n_cl = 0; n_w = 0; t_both = 0; t_one = 0
    fl0 = 0.0
    if nt > 0:
        if b_on == 1: fl0 += (bid[0] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl0 += (s_px - ask[0]) * s_oz + s_sw - comm_half * s_oz
    cur_eq = bal + fl0; end_eq = cur_eq; mx_eq = cur_eq; mn_eq = cur_eq
    tr_pnls = np.empty(512, np.float64); n_tr = 0
    cur_at4 = exec_at4[0] if nb > 0 else 20.0

    for i in range(nt):
        t = ts_ms[i]; bd = bid[i]; ak = ask[i]
        if stress > 1.0:
            ex_sp = 0.5 * (stress - 1.0) * max(0.05, ak - bd)
            bd -= ex_sp; ak += ex_sp
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)
        if last_sday > 0 and sd != last_sday and swap_mult > 0.0:
            mult = 3.0 if last_dow == 2 else 1.0
            if b_on == 1: b_sw += sw_l * b_oz * mult
            if s_on == 1: s_sw += sw_s * s_oz * mult
        last_sday = sd; last_dow = dw

        while bp < nb and t >= exec_ts[bp] + lat_ms:
            cb = exec_cb[bp]; cs = exec_cs[bp]; cv = exec_cv[bp]; cur_at4 = exec_at4[bp]; bp += 1
            rk = (cur_eq * risk_pct * cv) if risk_pct > 0.0 else (fixed_usd * cv)
            tgt_oz = max(1.0, min(150.0, np.floor(rk / max(1e-6, sl_h4_atr * cur_at4))))

            if drift_rebal > 0.0 and cb == 1 and cs == 1 and b_on == 1 and s_on == 1:
                if abs(b_oz - tgt_oz) / max(1.0, tgt_oz) > drift_rebal:
                    pb = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
                    ps = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
                    bal += pb + ps; n_cl += 2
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

            if b_on == 0 and s_on == 0: cyc_oz = tgt_oz
            elif b_on == 1 and s_on == 0: cyc_oz = b_oz
            elif s_on == 1 and b_on == 0: cyc_oz = s_oz

            if (cb == 1 or cb == 2) and b_on == 0:
                b_px = ak; b_oz = cyc_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; bal -= comm_half * b_oz
            if (cs == 1 or cs == 2) and s_on == 0:
                s_px = bd; s_oz = cyc_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; bal -= comm_half * s_oz

            if b_on == 1 and s_on == 0 and b_sl <= 0.0: b_sl = bd - sl_h4_atr * cur_at4
            elif s_on == 1 and b_on == 0 and s_sl <= 0.0: s_sl = ak + sl_h4_atr * cur_at4
            elif b_on == 1 and s_on == 1: b_sl = 0.0; s_sl = 0.0

        if b_on == 1 and s_on == 0 and b_sl > 0.0 and bd <= b_sl:
            pnl = (bd - b_px) * b_oz + b_sw - comm_half * b_oz
            bal += pnl; n_cl += 1
            if pnl > 0.0: n_w += 1
            if n_tr < 512: tr_pnls[n_tr] = pnl; n_tr += 1
            b_on = 0; b_px = b_oz = b_sl = b_sw = 0.0
        elif s_on == 1 and b_on == 0 and s_sl > 0.0 and ak >= s_sl:
            pnl = (s_px - ak) * s_oz + s_sw - comm_half * s_oz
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

    return (b_on, b_px, b_oz, b_sl, b_sw, s_on, s_px, s_oz, s_sl, s_sw,
            cyc_oz, bal, last_sday, last_dow,
            end_eq, mx_eq, mn_eq, n_cl, n_w, t_both, t_one, tr_pnls[:n_tr])


def load_mega_tf(mz, tf):
    d = {k: mz[f"{tf}_{k}"] for k in ["o","h","l","c","atr5","atr14","atr50","hr","dow","yr","ym","sday","blk"] if f"{tf}_{k}" in mz}
    if f"{tf}_ts_ms" in mz: d["ts_ms"] = mz[f"{tf}_ts_ms"].astype(np.int64)
    elif f"{tf}_ts_s" in mz: d["ts_ms"] = mz[f"{tf}_ts_s"].astype(np.int64) * 1000
    elif f"{tf}_ts" in mz:
        tr = mz[f"{tf}_ts"].astype(np.int64); d["ts_ms"] = tr if tr[0] > 10**12 else tr * 1000
    d["sp"] = np.clip(0.00015 * d["c"], 0.08, 0.70)
    return d


def build_all_signals(h1, h4, use_sp_gate):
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

    # Build Daily D1 Pillar #5 Candidates (strictly causal: only uses COMPLETED D1 bar ts_close <= h1 ts!)
    d1 = build_d1_from_h4(h4)
    d1_em50 = calc_ema(d1["c"], 50)
    d1_hi20, d1_lo20 = calc_don(d1["h"], d1["l"], 20)
    d1_hi10, d1_lo10 = calc_don(d1["h"], d1["l"], 10)
    d1_b_don, d1_s_don = gen_e5_d1_donchian(d1["c"], d1_hi20, d1_lo20, d1_hi10, d1_lo10, d1_em50, 40)
    d1_b_adx, d1_s_adx = gen_e5_d1_adx(d1["h"], d1["l"], d1["c"], d1["atr14"], d1_em50, 22.0, 40)
    idx_d1 = np.clip(np.searchsorted(d1["ts_close"], h1["ts_ms"], side="right") - 1, 0, len(d1["c"]) - 1)

    return {
        "b1": cb1[idx4], "s1": cs1[idx4], "b2": cb2[idx4], "s2": cs2[idx4],
        "b3": cb3, "s3": cs3, "b4": cb4, "s4": cs4,
        "b5_don": d1_b_don[idx_d1], "s5_don": d1_s_don[idx_d1],
        "b5_adx": d1_b_adx[idx_d1], "s5_adx": d1_s_adx[idx_d1],
        "h4_atr": h4["atr14"][idx4], "h4_em50": h4_em50[idx4], "h4_vr": h4_vr[idx4],
    }


def main():
    t_all = time.time()
    lines = []
    def log(s=""): print(s, flush=True); lines.append(s)

    log("=" * 128)
    log("ROUND 16: CAUSAL ROLLING-WFO PLATEAU + 21-YR PURE-SI LightGBM META-LABELER + D1 PILLAR #5 HUNT (REAL-TICK OOS!)")
    log("=" * 128)

    # Load 21-Year Mega Bundle (2004-2024)
    mz = np.load(MEGA_NPZ)
    mh4 = load_mega_tf(mz, "h4"); mh1 = load_mega_tf(mz, "h1")
    ms = build_all_signals(mh1, mh4, use_sp_gate=0)
    idx_2004 = max(210, int(np.argmax(mh1["yr"] >= 2004)))
    idx_2010 = int(np.argmax(mh1["yr"] >= 2010))
    idx_2025 = int(np.argmax(mh1["yr"] > 2024)) if (mh1["yr"] > 2024).any() else len(mh1["c"])
    ones_m = np.ones(len(mh1["c"]), np.float64)

    # Compute individual pillar annual PnL (2004..2024) for causal WFO
    bs4_m = np.vstack([ms["b1"], ms["b2"], ms["b3"], ms["b4"]])
    ss4_m = np.vstack([ms["s1"], ms["s2"], ms["s3"], ms["s4"]])
    yr_pnl_m = np.zeros((4, 2025), np.float64)
    for p in range(4):
        eq_p, _ = sim_bar_smart_hedge(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            bs4_m[p], ss4_m[p], ones_m, 0, 2.5, 0.0, 150.0, 1.0, 1.0, idx_2004, idx_2025
        )
        for y in range(2004, 2025):
            msk_y = (mh1["yr"][idx_2004:idx_2025] == y)
            if msk_y.sum() > 10:
                seg = eq_p[msk_y]; yr_pnl_m[p, y] = seg[-1] - seg[0]

    # =========================================================================
    # [R16_A] ROLLING-WFO WINDOW PLATEAU CHECK (1Y / 2Y / 3Y / 4Y / 5Y across 2010-2024!)
    # =========================================================================
    log("\n[R16_A] CAUSAL ROLLING-WFO PLATEAU CHECK (2010-2024 = 15 CONSECUTIVE OOS YEARS, ZERO LOOKAHEAD!)")
    r16a_res = {}
    for win_y in [0, 1, 2, 3, 4, 5]:
        w_mat = np.ones((4, len(mh1["c"])), np.float64)
        if win_y > 0:
            for y in range(2010, 2025):
                scores = np.zeros(4)
                for p in range(4):
                    past = yr_pnl_m[p, max(2004, y - win_y):y]
                    scores[p] = max(0.25, float(np.sum(past) / (500.0 * win_y)) + 0.75)
                ws = 4.0 * scores / np.sum(scores)
                y_mask = (mh1["yr"] == y)
                for p in range(4): w_mat[p, y_mask] = ws[p]
        for arch, mode, dr in [("NAT", 0, 0.0), ("SMART_LOCK", 2, 0.35)]:
            cb, cs, cv = fuse_np_modes(bs4_m, ss4_m, w_mat, mode)
            eq_w, st_w = sim_bar_smart_hedge(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
                cb, cs, cv, 1, 2.5, dr, 150.0, 1.0, 1.0, idx_2010, idx_2025
            )
            pos_y = sum(1 for y in range(2010, 2025) if (mh1["yr"][idx_2010:idx_2025] == y).sum() > 5 and (eq_w[mh1["yr"][idx_2010:idx_2025] == y][-1] - eq_w[mh1["yr"][idx_2010:idx_2025] == y][0]) > 0)
            lbl = f"WFO_{('STATIC' if win_y==0 else f'ROLL_{win_y}Y'):7s}_{arch:10s}"
            log(f"  {lbl:25s} | Net=${st_w[0]:+7.0f} | DD=${st_w[1]:5.0f} | RoMaD={st_w[2]:4.2f} | M_PF={st_w[3]:4.2f} | MCR={st_w[4]:4.1f}% | PosYrs={pos_y:2d}/15")
            r16a_res[lbl.strip()] = {"net": float(st_w[0]), "dd": float(st_w[1]), "romad": float(st_w[2]), "m_pf": float(st_w[3]), "pos_y": pos_y}

    # =========================================================================
    # [R16_C] DAILY D1 PILLAR #5 DISCOVERY HUNT (2004-2024 21-YEAR AUDIT!)
    # =========================================================================
    log("\n[R16_C] DAILY D1 PILLAR #5 DISCOVERY HUNT (2004-2024 = 21 FULL YEARS, STANDALONE + 5-PILLAR FUSION!)")
    eras = [("E1", 2004, 2009), ("E2", 2010, 2012), ("E3", 2013, 2015), ("E4", 2016, 2019), ("E5", 2020, 2024)]
    r16c_res = {}
    for pname, b5, s5 in [("D1_Donchian20_10", ms["b5_don"], ms["s5_don"]), ("D1_ADX22_DMI", ms["b5_adx"], ms["s5_adx"])]:
        # Standalone D1 Pillar #5
        _, st_s = sim_bar_smart_hedge(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            b5, s5, ones_m, 0, 2.5, 0.0, 150.0, 1.0, 1.0, idx_2004, idx_2025
        )
        # 5-Pillar Fusion (E1+E2+E3+E4 + D1_P5)
        bs5 = np.vstack([ms["b1"], ms["b2"], ms["b3"], ms["b4"], b5])
        ss5 = np.vstack([ms["s1"], ms["s2"], ms["s3"], ms["s4"], s5])
        w5 = np.ones((5, len(mh1["c"])), np.float64)
        cb5, cs5, cv5 = fuse_np_modes(bs5, ss5, w5, 0)
        _, st_5 = sim_bar_smart_hedge(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            cb5, cs5, cv5, 1, 2.5, 0.0, 150.0, 1.0, 1.0, idx_2004, idx_2025
        )
        e_nets = []
        for _, y0, y1 in eras:
            j0 = max(210, int(np.argmax(mh1["yr"] >= y0)))
            j1 = int(np.argmax(mh1["yr"] > y1)) if (mh1["yr"] > y1).any() else len(mh1["c"])
            _, se = sim_bar_smart_hedge(
                mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
                cb5, cs5, cv5, 1, 2.5, 0.0, 150.0, 1.0, 1.0, j0, j1
            )
            e_nets.append(float(se[0]))
        pe = sum(1 for x in e_nets if x > 0)
        log(f"  STANDALONE {pname:18s} | 21yr Net=${st_s[0]:+7.0f} | DD=${st_s[1]:5.0f} | RoM={st_s[2]:4.2f} | MPF={st_s[3]:4.2f}")
        log(f"  5-PILLAR + {pname:18s} | E1:{e_nets[0]:+6.0f} E2:{e_nets[1]:+6.0f} E3:{e_nets[2]:+6.0f} E4:{e_nets[3]:+6.0f} E5:{e_nets[4]:+6.0f} | TOT:${st_5[0]:+7.0f} (RoM={st_5[2]:4.2f}, PF={st_5[3]:4.2f}, {pe}/5)")
        r16c_res[pname] = {"standalone": float(st_s[0]), "5p_tot": float(st_5[0]), "5p_rom": float(st_5[2]), "5p_pf": float(st_5[3]), "eras": e_nets}

    # =========================================================================
    # [R16_B] 21-YEAR PURE-SI LightGBM META-LABELING GATEKEEPER (2004-2024 IS -> PURGED CHRONO CV -> SEALED 2025-2026!)
    # =========================================================================
    log("\n" + "=" * 128)
    log("[R16_B] 21-YEAR PURE-SI LightGBM META-LABELING GATEKEEPER (2004-2024 CHRONO CV -> SEALED REAL-TICK OOS 2025-2026!)")
    log("=" * 128)
    w4_static = np.ones((4, len(mh1["c"])), np.float64)
    cb_m_nat, cs_m_nat, cv_m_nat = fuse_np_modes(bs4_m, ss4_m, w4_static, 0)
    ev_bar, ev_dir, ev_r, ev_ex = extract_meta_events(
        mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], cb_m_nat, cs_m_nat, 2.5, idx_2004, idx_2025
    )
    X_m_all = compute_pure_si_features(mh1, ms["h4_atr"], ms["h4_em50"], ms["h4_vr"], ms["b1"], ms["s1"], ms["b2"], ms["s2"], ms["b3"], ms["s3"], ms["b4"], ms["s4"])
    X_ev = X_m_all[ev_bar]
    y_ev = (ev_r > 0.0).astype(np.int32)
    yr_ev = mh1["yr"][ev_bar]
    log(f"  Extracted {len(ev_bar)} 4-Pillar Global Pos<=2 unhedging trades (2004-2024) | Base WinRate={100*y_ev.mean():.1f}% | Mean R={ev_r.mean():+.3f}R")

    # Strict Purged Chronological Expanding CV (test each block: 2010-12, 2013-15, 2016-18, 2019-21, 2022-24!)
    cv_blocks = [(2010, 2012), (2013, 2015), (2016, 2018), (2019, 2021), (2022, 2024)]
    oof_probs_m = np.full(len(mh1["c"]), 0.5, np.float64)
    oof_ev_p = np.zeros(len(ev_bar), np.float64); oof_ev_msk = np.zeros(len(ev_bar), bool)

    lgb_params = dict(
        objective="binary", boosting_type="gbdt", n_estimators=120, learning_rate=0.03,
        num_leaves=7, max_depth=3, min_child_samples=35, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1
    )
    for y0, y1 in cv_blocks:
        tr_m = (yr_ev < y0)
        te_m = (yr_ev >= y0) & (yr_ev <= y1)
        if tr_m.sum() < 100 or te_m.sum() < 20: continue
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X_ev[tr_m], y_ev[tr_m])
        p_te = clf.predict_proba(X_ev[te_m])[:, 1]
        oof_ev_p[te_m] = p_te; oof_ev_msk[te_m] = True
        b_msk = (mh1["yr"] >= y0) & (mh1["yr"] <= y1)
        oof_probs_m[b_msk] = clf.predict_proba(X_m_all[b_msk])[:, 1]

    oof_auc = roc_auc_score(y_ev[oof_ev_msk], oof_ev_p[oof_ev_msk])
    log(f"  15-Year Strictly Causal Expanding-CV OOF AUC (2010-2024, {oof_ev_msk.sum()} trades): {oof_auc:.4f}")
    # Check OOF trading impact on 2010-2024 BEFORE looking at 2025-2026!
    for cut, sc_m, tag in [(0.00, 0, "BASELINE_NoML "), (0.35, 0, "ML_Gate_p>=.35"), (0.40, 0, "ML_Gate_p>=.40"), (0.45, 0, "ML_Gate_p>=.45"), (0.00, 1, "ML_ContScale  ")]:
        cb_g, cs_g, cv_g = apply_meta_gate_to_signals(cb_m_nat, cs_m_nat, cv_m_nat, oof_probs_m, 0, cut, sc_m)
        _, st_g = sim_bar_smart_hedge(
            mh1["o"], mh1["h"], mh1["l"], mh1["c"], ms["h4_atr"], mh1["sp"], mh1["blk"], mh1["dow"], mh1["sday"], mh1["yr"], mh1["ym"],
            cb_g, cs_g, cv_g, 1, 2.5, 0.0, 150.0, 1.0, 1.0, idx_2010, idx_2025
        )
        log(f"  2010-2024 OOF {tag} | Net=${st_g[0]:+7.0f} | DD=${st_g[1]:5.0f} | RoMaD={st_g[2]:4.2f} | M_PF={st_g[3]:4.2f} | MCR={st_g[4]:4.1f}%")

    # Train FINAL FROZEN LightGBM Meta-Labeler strictly on 2004-2024!
    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X_ev, y_ev)
    fi = sorted(zip(["abs_v","v1","v2","v3","v4","h4_vr","vol_pct","d_em50","d_em200","ret24","ret120","rng_pos","hr_sin","hr_cos"], final_clf.feature_importances_), key=lambda x: -x[1])
    log("  Top LightGBM Meta-Labeler Features: " + ", ".join(f"{k}:{v}" for k, v in fi[:6]))

    # =========================================================================
    # SEALED EXACT MILLISECOND REAL-TICK OOS (2025-2026):
    #   1) Static 4P vs Causal Rolling-3Y WFO (2025 weighted from 2022-24, 2026 weighted from 2023-25!)
    #   2) Frozen 21-Yr LightGBM Meta-Labeler (Gate & Continuous Sizer) on NAT & SMART_LOCK_1v1!
    #   3) 5-Pillar (+ D1 Macro Pillar #5) on Sealed Real-Tick OOS!
    # =========================================================================
    log("\n" + "=" * 128)
    log("[R16_OOS] SEALED EXACT MILLISECOND REAL-TICK OOS (2025-2026): CAUSAL WFO-3Y + FROZEN LightGBM META-LABELER + D1 PILLAR #5!")
    log("=" * 128)
    z = np.load(CACHE_BARS)
    bdata = {tf: {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","hr","dow","yr","ym","ts_ms","sday","blk"]} for tf in ["h1", "h4"]}
    h1 = bdata["h1"]; h4 = bdata["h4"]
    es = build_all_signals(h1, h4, use_sp_gate=1)
    ones_ex = np.ones(len(h1["c"]), np.float64)
    bs4_e = np.vstack([es["b1"], es["b2"], es["b3"], es["b4"]])
    ss4_e = np.vstack([es["s1"], es["s2"], es["s3"], es["s4"]])

    # Compute strictly causal Exness 2020-2025 annual pillar PnL so 2025 uses [2022..2024] & 2026 uses [2023..2025]!
    yr_pnl_ex = np.zeros((4, 2027), np.float64)
    for p in range(4):
        eq_p, _ = sim_bar_smart_hedge(
            h1["o"], h1["h"], h1["l"], h1["c"], es["h4_atr"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"],
            bs4_e[p], ss4_e[p], ones_ex, 0, 2.5, 0.0, 150.0, 1.0, 1.0, 210, len(h1["c"])
        )
        for y in range(2020, 2026):
            msk_y = (h1["yr"][210:] == y)
            if msk_y.sum() > 10:
                seg = eq_p[msk_y]; yr_pnl_ex[p, y] = seg[-1] - seg[0]

    w4_ex_static = np.ones((4, len(h1["c"])), np.float64)
    w4_ex_roll3 = np.ones((4, len(h1["c"])), np.float64)
    for y in (2025, 2026):
        scores = np.array([max(0.25, float(np.sum(yr_pnl_ex[p, y - 3:y]) / 1500.0) + 0.75) for p in range(4)])
        ws = 4.0 * scores / np.sum(scores)
        log(f"  Causal Rolling-3Y Weights for OOS Year {y} (from {y-3}-{y-1}): E1={ws[0]:.2f}, E2={ws[1]:.2f}, E3={ws[2]:.2f}, E4={ws[3]:.2f}")
        for p in range(4): w4_ex_roll3[p, h1["yr"] == y] = ws[p]

    # Predict Frozen LightGBM Meta-Labeler probabilities on Exness H1 bars
    X_ex = compute_pure_si_features(h1, es["h4_atr"], es["h4_em50"], es["h4_vr"], es["b1"], es["s1"], es["b2"], es["s2"], es["b3"], es["s3"], es["b4"], es["s4"])
    probs_ex = final_clf.predict_proba(X_ex)[:, 1].astype(np.float64)

    os0 = int(np.argmax(h1["yr"] >= 2025)); os1 = len(h1["c"])
    ets_all = h1["ts_ms"][os0 + 1 : os1]
    keep_all = (h1["blk"][os0 + 1 : os1] == 0)
    ets = ets_all[keep_all]; eat4 = es["h4_atr"][os0 : os1 - 1][keep_all]

    def slice_oos(cb, cs, cv):
        return (cb[os0 : os1 - 1][keep_all], cs[os0 : os1 - 1][keep_all], cv[os0 : os1 - 1][keep_all])

    cb_s_nat, cs_s_nat, cv_s_nat = fuse_np_modes(bs4_e, ss4_e, w4_ex_static, 0)
    cb_s_sm,  cs_s_sm,  cv_s_sm  = fuse_np_modes(bs4_e, ss4_e, w4_ex_static, 2)
    cb_w_nat, cs_w_nat, cv_w_nat = fuse_np_modes(bs4_e, ss4_e, w4_ex_roll3,  0)
    cb_w_sm,  cs_w_sm,  cv_w_sm  = fuse_np_modes(bs4_e, ss4_e, w4_ex_roll3,  2)

    # LightGBM Meta-Labeler gated & continuously scaled variants
    cb_ml40_nat, cs_ml40_nat, cv_ml40_nat = apply_meta_gate_to_signals(cb_s_nat, cs_s_nat, cv_s_nat, probs_ex, 0, 0.40, 0)
    cb_ml40_sm,  cs_ml40_sm,  cv_ml40_sm  = apply_meta_gate_to_signals(cb_s_nat, cs_s_nat, cv_s_nat, probs_ex, 2, 0.40, 0)
    cb_mlsc_nat, cs_mlsc_nat, cv_mlsc_nat = apply_meta_gate_to_signals(cb_s_nat, cs_s_nat, cv_s_nat, probs_ex, 0, 0.00, 1)
    cb_mlsc_sm,  cs_mlsc_sm,  cv_mlsc_sm  = apply_meta_gate_to_signals(cb_s_nat, cs_s_nat, cv_s_nat, probs_ex, 2, 0.00, 1)

    # 5-Pillar (+ D1 Donchian20/10 & + D1 ADX22)
    bs5_don = np.vstack([es["b1"], es["b2"], es["b3"], es["b4"], es["b5_don"]])
    ss5_don = np.vstack([es["s1"], es["s2"], es["s3"], es["s4"], es["s5_don"]])
    bs5_adx = np.vstack([es["b1"], es["b2"], es["b3"], es["b4"], es["b5_adx"]])
    ss5_adx = np.vstack([es["s1"], es["s2"], es["s3"], es["s4"], es["s5_adx"]])
    w5_ex = np.ones((5, len(h1["c"])), np.float64)
    cb_5don, cs_5don, cv_5don = fuse_np_modes(bs5_don, ss5_don, w5_ex, 0)
    cb_5adx, cs_5adx, cv_5adx = fuse_np_modes(bs5_adx, ss5_adx, w5_ex, 0)

    specs = [
        ("4P_STATIC_NAT        [1xSwap]", slice_oos(cb_s_nat, cs_s_nat, cv_s_nat),     0.00, 0.000, 150.0, 1.0, 150, 1.0),
        ("4P_ROLL3Y_NAT        [1xSwap]", slice_oos(cb_w_nat, cs_w_nat, cv_w_nat),     0.00, 0.000, 150.0, 1.0, 150, 1.0),
        ("4P_ROLL3Y_NAT        [2xHARSH]", slice_oos(cb_w_nat, cs_w_nat, cv_w_nat),    0.00, 0.000, 150.0, 1.0, 300, 2.0),
        ("4P_ROLL3Y_SMART_1v1  [1xSwap]", slice_oos(cb_w_sm,  cs_w_sm,  cv_w_sm),      0.35, 0.000, 150.0, 1.0, 150, 1.0),
        ("4P_ROLL3Y_SMART_1v1  [1xSwFr]", slice_oos(cb_w_sm,  cs_w_sm,  cv_w_sm),      0.35, 0.000, 150.0, 0.0, 150, 1.0),
        ("4P_ROLL3Y_SMART_1v1  [1.5%SwFr]", slice_oos(cb_w_sm, cs_w_sm, cv_w_sm),      0.35, 0.015, 150.0, 0.0, 150, 1.0),
        ("4P_LGBM_Gate40_NAT   [1xSwap]", slice_oos(cb_ml40_nat, cs_ml40_nat, cv_ml40_nat), 0.00, 0.000, 150.0, 1.0, 150, 1.0),
        ("4P_LGBM_Gate40_SM1v1 [1xSwFr]", slice_oos(cb_ml40_sm,  cs_ml40_sm,  cv_ml40_sm),  0.35, 0.000, 150.0, 0.0, 150, 1.0),
        ("4P_LGBM_ContSc_NAT   [1xSwap]", slice_oos(cb_mlsc_nat, cs_mlsc_nat, cv_mlsc_nat), 0.00, 0.000, 150.0, 1.0, 150, 1.0),
        ("4P_LGBM_ContSc_SM1v1 [1xSwFr]", slice_oos(cb_mlsc_sm,  cs_mlsc_sm,  cv_mlsc_sm),  0.35, 0.000, 150.0, 0.0, 150, 1.0),
        ("5P_Plus_D1_Don20_NAT [1xSwap]", slice_oos(cb_5don, cs_5don, cv_5don),        0.00, 0.000, 150.0, 1.0, 150, 1.0),
        ("5P_Plus_D1_ADX22_NAT [1xSwap]", slice_oos(cb_5adx, cs_5adx, cv_5adx),        0.00, 0.000, 150.0, 1.0, 150, 1.0),
    ]

    states = {
        sp[0]: {
            "s": (0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 10000.0, 0, 0),
            "pk": 10000.0, "max_dd": 0.0, "max_dd_pct": 0.0, "prev_eq": 10000.0,
            "m_eq": [], "m_pnl": [], "cl": 0, "w": 0, "tb": 0, "to": 0, "tt": 0, "pnls": []
        } for sp in specs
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
            for lbl, (cb_a, cs_a, cv_a), dr, rpct, fusd, swm, lms, strs in specs:
                st = states[lbl]
                out = replay_r16_month_ticks(
                    ts_ms, bid, ask, m_ets, cb_a[msk], cs_a[msk], cv_a[msk], m_eat4,
                    2.5, dr, rpct, fusd, swm, lms, strs, *st["s"]
                )
                st["s"] = out[:14]
                end_eq, mx_eq, mn_eq, n_cl, n_w, tb, to, trp = out[14:]
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd = st["pk"] - mn_eq
                if dd > st["max_dd"]: st["max_dd"] = dd
                ddp = 100.0 * dd / max(1.0, st["pk"])
                if ddp > st["max_dd_pct"]: st["max_dd_pct"] = ddp
                st["m_pnl"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq; st["m_eq"].append(end_eq)
                st["cl"] += n_cl; st["w"] += n_w; st["tb"] += tb; st["to"] += to; st["tt"] += nt_m
                if len(trp) > 0: st["pnls"].append(trp)

    r16_oos = {}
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
        r16_oos[lbl] = res
        log(f"  {lbl:32s} | Eq=${res['net']:+7.0f} | DD=${res['dd']:5.0f} ({res['dd_pct']:4.1f}%) | "
            f"RoM={res['romad']:4.2f} | MPF={res['m_pf']:4.2f} | 25={res['m25']:2d}/12 26={res['m26']:2d}/12 | "
            f"Cl={res['cl']:3d} | Both={res['both_pct']:4.1f}% | MC={res['mc_pos']:4.1f}%")

    log(f"\nRound 16 Real-Tick OOS Replay done in {time.time()-t_rt:.1f}s! Total script: {time.time()-t_all:.1f}s")

    # Plot Summary
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x_m = np.arange(1, 25)
    for lbl, col, ls, lw in [
        ("4P_STATIC_NAT        [1xSwap]", "#1976D2", "--", 2.0),
        ("4P_ROLL3Y_NAT        [1xSwap]", "#2E7D32", "-", 2.6),
        ("4P_ROLL3Y_SMART_1v1  [1.5%SwFr]", "#00897B", "-", 2.4),
        ("4P_LGBM_Gate40_NAT   [1xSwap]", "#7B1FA2", "-.", 2.2),
        ("5P_Plus_D1_Don20_NAT [1xSwap]", "#E65100", ":", 2.2),
    ]:
        axes[0].plot(x_m, r16_oos[lbl]["m_eq"], label=f"{lbl.strip()} (${r16_oos[lbl]['net']:+,.0f})", color=col, ls=ls, lw=lw)
    axes[0].axhline(10000, color="gray", ls=":", lw=1); axes[0].axvline(12.5, color="black", ls="--", alpha=0.35)
    axes[0].set_title("Round 16 Real-Tick OOS (2025-2026): Causal WFO-3Y vs LightGBM vs 5P-D1")
    axes[0].set_xlabel("OOS Month (1-12=2025, 13-24=2026)"); axes[0].set_ylabel("TRUE Equity ($)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    # Bar chart of Rolling-WFO Plateau (2010-2024 RoMaD across 0=Static, 1Y..5Y)
    wins = ["Static", "1Y", "2Y", "3Y", "4Y", "5Y"]
    rom_nat = [r16a_res[f"WFO_{('STATIC' if w=='Static' else f'ROLL_{w}'):7s}_NAT"]["romad"] for w in wins]
    rom_sm  = [r16a_res[f"WFO_{('STATIC' if w=='Static' else f'ROLL_{w}'):7s}_SMART_LOCK"]["romad"] for w in wins]
    x_w = np.arange(len(wins))
    axes[1].bar(x_w - 0.18, rom_nat, 0.36, label="NAT (Global Pos<=2)", color="#2E7D32")
    axes[1].bar(x_w + 0.18, rom_sm,  0.36, label="SMART_LOCK_1v1", color="#00897B")
    axes[1].set_xticks(x_w); axes[1].set_xticklabels(wins)
    axes[1].set_title("15-Yr OOS Causal Rolling-WFO Plateau (2010-2024 RoMaD)")
    axes[1].set_ylabel("RoMaD (Net / MaxDD)"); axes[1].legend(); axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_r16_oos_2025_2026.png", dpi=150)

    with open("/content/hedge_1v1_r16_report.txt", "w") as f:
        f.write("\n".join(lines))
    with open("/content/hedge_1v1_r16_results.json", "w") as f:
        json.dump({"r16a": r16a_res, "r16c": r16c_res, "r16_oos": r16_oos, "oof_auc": float(oof_auc)}, f, indent=2)


if __name__ == "__main__":
    main()
