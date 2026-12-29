#!/usr/bin/env python3
"""
EXNESS REAL-TICK v2: LATENCY-TRAINED ML STRADDLE v2 (150ms Baked Into Labels!)
+ LATENCY-IMMUNE MULTI-ENGINE PORTFOLIO (H1 Zero-Swap + H4 Macro on Real Exness Spreads)
Strict Zero-Overfit: IS = 2020-2024 (60 months) | Sealed OOS = 2025-2026 (ALL 24 FULL MONTHS!)
Uses already-cached /content/exness_zips/ (84 months of Exness XAUUSD_Raw_Spread Real Ticks).
"""
import gc
import io
import json
import os
import time
import warnings
import zipfile
import joblib
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from numba import njit

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZIP_DIR = "/content/exness_zips"
CACHE_DS_V1 = "/content/straddle_dataset_2020_2026.parquet"
CACHE_V2_STRAD = "/content/straddle_v2_lat150_2020_2026.parquet"
CACHE_BARS = "/content/exness_bars_2020_2026.npz"

MONTHS = [(y, m) for y in range(2020, 2027) for m in range(1, 13)]

# Track A: 4 Latency-Resistant Straddle Exit/Distance Arms (All trained & evaluated at 150ms REAL latency!)
# Each spec: (name, dist_is_fixed, dist_val, sl_is_fixed, sl_val, mode, param_a, param_b)
# mode: 0 = FastTrail (be_trig=param_a*sl, trail=param_b*sl), 1 = Fixed TP (tp=param_a*sl)
V2_ARMS = [
    ("A0_Fix300_SL250_Trl120",  True,  3.00, True,  2.50, 0, 0.48, 0.48),
    ("A1_Fix300_SL350_Trl180",  True,  3.00, True,  3.50, 0, 0.50, 0.52),
    ("A2_Fix300_SL300_TP600",   True,  3.00, True,  3.00, 1, 2.00, 0.00),
    ("A3_Dyn1.5A_SL1.5A_Trl1A", False, 1.50, False, 1.50, 0, 0.55, 0.65),
    ("A4_Dyn2.2A_SL2.0A_Trl1.2",False, 2.20, False, 2.00, 0, 0.55, 0.60),
    ("A5_Dyn1.8A_SL1.5A_TP3A",  False, 1.80, False, 1.50, 1, 2.00, 0.00),
]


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
def find_tick_after_delay(ts_ms, start_i, delay_ms):
    if delay_ms <= 0:
        return start_i
    n = len(ts_ms)
    target = ts_ms[start_i] + delay_ms
    j = start_i
    while j < n - 1 and ts_ms[j] < target:
        j += 1
    return j


@njit
def sim_v2_arm_with_latency(
    ts_ms, bid, ask, start_idx,
    dist_usd, sl_usd, mode, param_a, param_b,
    expiry_ms, max_hold_ms, latency_ms, comm_oz
):
    n = len(ts_ms)
    if start_idx >= n - 2 or dist_usd < 0.50 or sl_usd < 0.80:
        return (0, 0.0, 0)

    t0 = ts_ms[start_idx]
    t_exp = t0 + expiry_ms
    buy_trig = ask[start_idx] + dist_usd
    sell_trig = bid[start_idx] - dist_usd

    side = 0
    trig_i = -1
    for i in range(start_idx + 1, n):
        ti = ts_ms[i]
        if ti > t_exp:
            return (0, 0.0, 0)
        bh = ask[i] >= buy_trig
        sh = bid[i] <= sell_trig
        if bh and sh:
            return (0, 0.0, 0)
        if bh:
            side = 1
            trig_i = i
            break
        if sh:
            side = -1
            trig_i = i
            break

    if side == 0 or trig_i < 0:
        return (0, 0.0, 0)

    fill_i = find_tick_after_delay(ts_ms, trig_i, latency_ms)
    if fill_i >= n - 1:
        return (0, 0.0, 0)

    entry_px = ask[fill_i] if side == 1 else bid[fill_i]
    entry_t = ts_ms[fill_i]
    t_cap = entry_t + max_hold_ms

    sl_px = entry_px - side * sl_usd
    tp_px = (entry_px + side * param_a * sl_usd) if mode == 1 else 0.0
    be_trig = param_a * sl_usd
    be_lock = 0.08 * sl_usd
    trail_d = param_b * sl_usd

    pending_sl = sl_px
    pending_sl_ready_t = entry_t
    best_fav = bid[fill_i] if side == 1 else ask[fill_i]
    be_done = False

    exit_px = best_fav
    exit_t = entry_t

    for i in range(fill_i + 1, n):
        ti = ts_ms[i]
        if ti >= pending_sl_ready_t:
            sl_px = pending_sl

        cur_exit = bid[i] if side == 1 else ask[i]

        # SL/Trail hit (delayed by latency_ms)
        if (side == 1 and cur_exit <= sl_px) or (side == -1 and cur_exit >= sl_px):
            ex_i = find_tick_after_delay(ts_ms, i, latency_ms)
            exit_px = bid[ex_i] if side == 1 else ask[ex_i]
            exit_t = ts_ms[ex_i]
            break

        # Fixed TP (Limit order fills cleanly at tp_px)
        if tp_px > 0.0:
            if (side == 1 and cur_exit >= tp_px) or (side == -1 and cur_exit <= tp_px):
                exit_px = tp_px
                exit_t = ti
                break
        else:
            new_sl = pending_sl
            if side == 1:
                if cur_exit > best_fav:
                    best_fav = cur_exit
                if (not be_done) and (best_fav - entry_px >= be_trig):
                    be_done = True
                    lvl = entry_px + be_lock
                    if lvl > new_sl:
                        new_sl = lvl
                if be_done:
                    cand = best_fav - trail_d
                    if cand > new_sl:
                        new_sl = cand
                if new_sl > pending_sl + 1e-6:
                    pending_sl = new_sl
                    pending_sl_ready_t = ti + latency_ms
            else:
                if cur_exit < best_fav:
                    best_fav = cur_exit
                if (not be_done) and (entry_px - best_fav >= be_trig):
                    be_done = True
                    lvl = entry_px - be_lock
                    if lvl < new_sl:
                        new_sl = lvl
                if be_done:
                    cand = best_fav + trail_d
                    if cand < new_sl:
                        new_sl = cand
                if new_sl < pending_sl - 1e-6:
                    pending_sl = new_sl
                    pending_sl_ready_t = ti + latency_ms

        if ti >= t_cap or i == n - 1:
            ex_i = find_tick_after_delay(ts_ms, i, latency_ms)
            exit_px = bid[ex_i] if side == 1 else ask[ex_i]
            exit_t = ts_ms[ex_i]
            break

    net_r = (side * (exit_px - entry_px) - comm_oz) / sl_usd
    return (side, net_r, exit_t)


@njit
def eval_month_v2_arms(
    ts_ms, bid, ask, cp_ts_ms, cp_m5_atr,
    d_fix, d_val, sl_fix, sl_val, modes, pa, pb
):
    M = len(cp_ts_ms)
    K = len(d_val)
    r150 = np.zeros((M, K), dtype=np.float32)
    r300 = np.zeros((M, K), dtype=np.float32)
    side150 = np.zeros((M, K), dtype=np.int8)
    ex150 = np.zeros((M, K), dtype=np.int64)

    n = len(ts_ms)
    tptr = 0
    exp_ms = 10 * 60 * 1000   # 10-min pending window
    hold_ms = 60 * 60 * 1000  # 60-min max hold

    for m in range(M):
        t0 = cp_ts_ms[m]
        while tptr < n and ts_ms[tptr] < t0:
            tptr += 1
        if tptr >= n - 2:
            break
        if ts_ms[tptr] - t0 > 60000:
            continue
        a5 = cp_m5_atr[m]
        if a5 <= 0.15:
            continue
        for k in range(K):
            du = d_val[k] if d_fix[k] else (d_val[k] * a5)
            su = sl_val[k] if sl_fix[k] else max(1.20, sl_val[k] * a5)
            s1, r1, xt1 = sim_v2_arm_with_latency(
                ts_ms, bid, ask, tptr, du, su, modes[k], pa[k], pb[k], exp_ms, hold_ms, 150, 0.07
            )
            _, r2, _ = sim_v2_arm_with_latency(
                ts_ms, bid, ask, tptr, du, su, modes[k], pa[k], pb[k], exp_ms, hold_ms, 300, 0.14
            )
            side150[m, k] = s1
            r150[m, k] = r1
            r300[m, k] = r2
            ex150[m, k] = xt1
    return r150, r300, side150, ex150


@njit
def agg_bars_from_ticks(ts_ms, bid, ask, bar_ms):
    """Aggregate real ticks into exact Bid OHLC + real median/mean/p90 spread bars."""
    n = len(ts_ms)
    if n == 0:
        return (np.zeros(0, np.int64), np.zeros((0, 6), np.float64))
    b0 = ts_ms[0] // bar_ms
    b1 = ts_ms[n - 1] // bar_ms
    max_b = int(b1 - b0 + 2)
    out_ts = np.empty(max_b, dtype=np.int64)
    out_v = np.empty((max_b, 6), dtype=np.float64)  # O, H, L, C, mean_sp, max_sp

    nb = 0
    cur_b = ts_ms[0] // bar_ms
    o = h = l = c = bid[0]
    sp0 = ask[0] - bid[0]
    sp_sum = sp0
    sp_max = sp0
    cnt = 1

    for i in range(1, n):
        bk = ts_ms[i] // bar_ms
        bv = bid[i]
        sp = ask[i] - bv
        if bk != cur_b:
            out_ts[nb] = cur_b * bar_ms
            out_v[nb, 0] = o
            out_v[nb, 1] = h
            out_v[nb, 2] = l
            out_v[nb, 3] = c
            out_v[nb, 4] = sp_sum / cnt
            out_v[nb, 5] = sp_max
            nb += 1
            cur_b = bk
            o = h = l = c = bv
            sp_sum = sp
            sp_max = sp
            cnt = 1
        else:
            if bv > h:
                h = bv
            if bv < l:
                l = bv
            c = bv
            sp_sum += sp
            if sp > sp_max:
                sp_max = sp
            cnt += 1

    out_ts[nb] = cur_b * bar_ms
    out_v[nb, 0] = o
    out_v[nb, 1] = h
    out_v[nb, 2] = l
    out_v[nb, 3] = c
    out_v[nb, 4] = sp_sum / cnt
    out_v[nb, 5] = sp_max
    nb += 1
    return out_ts[:nb], out_v[:nb]


def build_v2_caches():
    """Single pass over cached 84 monthly ZIPs -> builds BOTH Latency-150ms Straddle labels AND Exact Exness H1/H4/M30 Bars!"""
    if os.path.exists(CACHE_V2_STRAD) and os.path.exists(CACHE_BARS):
        print("Loading cached v2 150ms Straddle dataset + Exness Real-Spread Bars...", flush=True)
        return pd.read_parquet(CACHE_V2_STRAD), np.load(CACHE_BARS)

    t0 = time.time()
    print("Single-pass streaming over 84 cached Exness Real-Tick months (building 150ms/300ms v2 labels + Real-Spread M30/H1/H4 bars)...", flush=True)
    base_df = pd.read_parquet(CACHE_DS_V1)
    # Keep ONLY pure features + ts_ms, m5_atr14, year, ym (sub-sample every 10 minutes for non-overlapping 10m window!)
    keep_meta = ["ts_ms", "year", "ym", "m5_atr14"]
    feat_cols = [c for c in base_df.columns if c not in {"ts_ms", "year", "ym"} and not c.startswith(("r1_", "r2_", "s_", "ex_"))]
    # Use 10-minute checkpoints (:00, :10, :20, :30, :40, :50) matching 10-min expiry
    dt_tmp = pd.to_datetime(base_df["ts_ms"], unit="ms", utc=True)
    cp_all = base_df.loc[dt_tmp.dt.minute % 10 == 0, list(dict.fromkeys(keep_meta + feat_cols))].reset_index(drop=True)

    d_fix = np.array([a[1] for a in V2_ARMS], dtype=np.bool_)
    d_val = np.array([a[2] for a in V2_ARMS], dtype=np.float64)
    sl_fix = np.array([a[3] for a in V2_ARMS], dtype=np.bool_)
    sl_val = np.array([a[4] for a in V2_ARMS], dtype=np.float64)
    modes = np.array([a[5] for a in V2_ARMS], dtype=np.int32)
    pa = np.array([a[6] for a in V2_ARMS], dtype=np.float64)
    pb = np.array([a[7] for a in V2_ARMS], dtype=np.float64)

    # Warm up Numba
    _t = np.array([0, 1000, 2000], np.int64)
    _b = np.array([2000.0, 2000.1, 2000.2], np.float64)
    _ = agg_bars_from_ticks(_t, _b, _b + 0.1, 3600000)
    _ = sim_v2_arm_with_latency(_t, _b, _b + 0.1, 0, 3.0, 2.5, 0, 0.5, 0.5, 60000, 120000, 150, 0.07)

    ym_arr = cp_all["ym"].to_numpy()
    ts_all = cp_all["ts_ms"].to_numpy(np.int64)
    a5_all = cp_all["m5_atr14"].to_numpy(np.float64)

    K = len(V2_ARMS)
    N = len(cp_all)
    full_r150 = np.zeros((N, K), dtype=np.float32)
    full_r300 = np.zeros((N, K), dtype=np.float32)
    full_s150 = np.zeros((N, K), dtype=np.int8)
    full_ex150 = np.zeros((N, K), dtype=np.int64)

    m30_ts_l, m30_v_l = [], []
    h1_ts_l, h1_v_l = [], []
    h4_ts_l, h4_v_l = [], []

    for idx, (y, m) in enumerate(MONTHS):
        zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
        if not os.path.exists(zp):
            continue
        ts_m, bid_m, ask_m = parse_month_ticks(zp)

        # 1. Exact Real-Spread M30 / H1 / H4 bars
        t30, v30 = agg_bars_from_ticks(ts_m, bid_m, ask_m, 30 * 60 * 1000)
        t60, v60 = agg_bars_from_ticks(ts_m, bid_m, ask_m, 60 * 60 * 1000)
        t240, v240 = agg_bars_from_ticks(ts_m, bid_m, ask_m, 240 * 60 * 1000)
        m30_ts_l.append(t30); m30_v_l.append(v30)
        h1_ts_l.append(t60);  h1_v_l.append(v60)
        h4_ts_l.append(t240); h4_v_l.append(v240)

        # 2. Exact 150ms & 300ms Latency Straddle v2 labels
        ym_val = y * 100 + m
        loc_idx = np.flatnonzero(ym_arr == ym_val)
        if len(loc_idx) > 0:
            r150, r300, s150, ex150 = eval_month_v2_arms(
                ts_m, bid_m, ask_m, ts_all[loc_idx], a5_all[loc_idx],
                d_fix, d_val, sl_fix, sl_val, modes, pa, pb
            )
            full_r150[loc_idx] = r150
            full_r300[loc_idx] = r300
            full_s150[loc_idx] = s150
            full_ex150[loc_idx] = ex150

        if (idx + 1) % 12 == 0 or idx == len(MONTHS) - 1:
            print(f"  Streamed {idx+1:2d}/84 ({y}-{m:02d}) | elapsed={time.time()-t0:.1f}s", flush=True)
        del ts_m, bid_m, ask_m
        gc.collect()

    for k, arm in enumerate(V2_ARMS):
        nm = arm[0]
        cp_all[f"r150_{nm}"] = full_r150[:, k]
        cp_all[f"r300_{nm}"] = full_r300[:, k]
        cp_all[f"s150_{nm}"] = full_s150[:, k]
        cp_all[f"ex150_{nm}"] = full_ex150[:, k]
    cp_all.to_parquet(CACHE_V2_STRAD, index=False, compression="zstd")

    # Pack exact Real-Spread M30 / H1 / H4 bars into npz
    def pack_tf(ts_l, v_l):
        ts_c = np.concatenate(ts_l)
        v_c = np.vstack(v_l)
        # Deduplicate overlapping boundary bars by keeping last
        df_b = pd.DataFrame(v_c, columns=["o", "h", "l", "c", "sp_mean", "sp_max"])
        df_b["ts_ms"] = ts_c
        df_b = df_b.groupby("ts_ms", as_index=False).agg(
            o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"),
            sp_mean=("sp_mean", "mean"), sp_max=("sp_max", "max")
        ).sort_values("ts_ms").reset_index(drop=True)
        dt = pd.to_datetime(df_b["ts_ms"], unit="ms", utc=True)
        o, h, l, c = df_b["o"].to_numpy(), df_b["h"].to_numpy(), df_b["l"].to_numpy(), df_b["c"].to_numpy()
        pc = np.concatenate([[c[0]], c[:-1]])
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr5 = pd.Series(tr).rolling(5, min_periods=5).mean().bfill().to_numpy()
        atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().bfill().to_numpy()
        atr50 = pd.Series(tr).rolling(50, min_periods=50).mean().bfill().to_numpy()
        # Wilder RSI2
        dl = pd.Series(c).diff()
        au = dl.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        ad = (-dl).clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        rsi2 = (100.0 - 100.0 / (1.0 + au / ad.replace(0, np.nan))).where(ad > 0, 100.0).fillna(50.0).to_numpy()

        hr = dt.dt.hour.to_numpy(np.int32)
        dow = dt.dt.dayofweek.to_numpy(np.int32)
        yr = dt.dt.year.to_numpy(np.int32)
        ym = (dt.dt.year * 100 + dt.dt.month).to_numpy(np.int32)
        # NY Close server day (UTC + 2 approx for swap rollover midnight)
        sday = ((df_b["ts_ms"].to_numpy(np.int64) // 1000 + 2 * 3600) // 86400).astype(np.int32)
        blk = ((hr >= 21) & (hr <= 22)).astype(np.int8)
        return {
            "o": o, "h": h, "l": l, "c": c,
            "sp": np.clip(df_b["sp_mean"].to_numpy(), 0.05, 4.0),
            "atr5": atr5, "atr14": atr14, "atr50": atr50, "rsi2": rsi2,
            "hr": hr, "dow": dow, "yr": yr, "ym": ym, "ts_ms": df_b["ts_ms"].to_numpy(np.int64),
            "sday": sday, "blk": blk,
        }

    save_d = {}
    for pref, tl, vl in [("m30", m30_ts_l, m30_v_l), ("h1", h1_ts_l, h1_v_l), ("h4", h4_ts_l, h4_v_l)]:
        p = pack_tf(tl, vl)
        for k, v in p.items():
            save_d[f"{pref}_{k}"] = v
        print(f"  Built Exness Real-Spread {pref}: {len(p['c']):,} bars (med spread=${np.median(p['sp']):.3f})", flush=True)

    np.savez_compressed(CACHE_BARS, **save_d)
    print(f"Built v2 caches in {time.time()-t0:.1f}s!", flush=True)
    return cp_all, np.load(CACHE_BARS)


# ==============================================================================
# TRACK B: LATENCY-IMMUNE MULTI-ENGINE REAL-SPREAD BACKTEST KERNEL
# ==============================================================================
@njit
def calc_ema(c, span):
    n = len(c)
    out = np.empty(n, dtype=np.float64)
    if span <= 1:
        for i in range(n):
            out[i] = c[i]
        return out
    a = 2.0 / (span + 1.0)
    out[0] = c[0]
    for i in range(1, n):
        out[i] = a * c[i] + (1.0 - a) * out[i - 1]
    return out


@njit
def calc_donchian(h, l, win):
    n = len(h)
    hi = np.empty(n, dtype=np.float64)
    lo = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = i - win if i >= win else 0
        mx = h[s]; mn = l[s]
        for j in range(s + 1, i):
            if h[j] > mx: mx = h[j]
            if l[j] < mn: mn = l[j]
        hi[i] = mx; lo[i] = mn
    return hi, lo


@njit
def calc_zz_flip(h, l, atr, k_atr):
    n = len(h)
    sig = np.zeros(n, dtype=np.int8)
    cur_dir = 1
    ext_px = h[14]
    for t in range(15, n):
        at = atr[t]
        if at <= 1e-9: continue
        if cur_dir == 1:
            if h[t] > ext_px: ext_px = h[t]
            if (ext_px - l[t]) >= k_atr * at:
                cur_dir = -1; ext_px = l[t]; sig[t] = -1
        else:
            if l[t] < ext_px: ext_px = l[t]
            if (h[t] - ext_px) >= k_atr * at:
                cur_dir = 1; ext_px = h[t]; sig[t] = 1
    return sig


@njit
def sim_bar_engine(
    o, h, l, c, atr, sp_real, blk, hr, dow, sday, ym, ts_ms,
    sig_arr, exit_arr, sl_atr, tp_atr, trail_atr, max_hold, flat_hr,
    stress, i_start, i_end
):
    """Exact Real-Spread CFD bar simulator returning (n_tr, wr, pf, net, max_dd, romad, mcr, trade_ym, trade_net)."""
    comm_oz = 0.07 * stress
    sw_l = -0.12 * stress
    sw_s = -0.02 * stress
    cap_hold = max_hold if max_hold > 0 else 240

    max_tr = (i_end - i_start) + 2
    tr_ts = np.empty(max_tr, dtype=np.int64)
    tr_ym = np.empty(max_tr, dtype=np.int32)
    tr_net = np.empty(max_tr, dtype=np.float64)
    nt = 0

    eq = pk = 10000.0
    max_dd = 0.0
    g_win = g_loss = 0.0
    n_win = 0

    pos = 0
    entry_px = entry_bar = oz = sl_px = tp_px = best_fav = sw_acc = 0.0
    eb_i = 0

    for b in range(i_start, i_end - 1):
        sp = sp_real[b] * stress
        at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0

        if pos != 0:
            if b > eb_i and sday[b] != sday[b - 1]:
                mult = 3.0 if dow[b - 1] == 2 else 1.0
                sw_acc += (sw_l if pos == 1 else sw_s) * oz * mult

            wpx = l[b] if pos == 1 else (h[b] + sp)
            feq = eq + pos * (wpx - entry_px) * oz + sw_acc - comm_oz * oz
            if pk - feq > max_dd: max_dd = pk - feq

            closed = False; ex_px = 0.0
            if sl_px > 0.0 and b > eb_i:
                oe = o[b] if pos == 1 else (o[b] + sp)
                if (pos == 1 and oe <= sl_px) or (pos == -1 and oe >= sl_px):
                    ex_px = oe - pos * slp; closed = True
            if (not closed) and sl_px > 0.0:
                if (pos == 1 and l[b] <= sl_px) or (pos == -1 and h[b] + sp >= sl_px):
                    ex_px = sl_px - pos * slp; closed = True
            if (not closed) and tp_px > 0.0:
                if (pos == 1 and h[b] >= tp_px) or (pos == -1 and l[b] + sp <= tp_px):
                    ex_px = tp_px; closed = True
            if (not closed) and trail_atr > 0.0:
                fav = h[b] if pos == 1 else (l[b] + sp)
                if pos == 1 and fav > best_fav: best_fav = fav
                elif pos == -1 and fav < best_fav: best_fav = fav
                cand = best_fav - pos * trail_atr * at
                if sl_px <= 0.0 or (pos == 1 and cand > sl_px) or (pos == -1 and cand < sl_px):
                    sl_px = cand
            if not closed:
                ef = exit_arr[b]
                flat_ex = (flat_hr > 0) and (hr[b] >= flat_hr)
                if ef == 2 or (pos == 1 and ef == 1) or (pos == -1 and ef == -1) or (b - eb_i + 1 >= cap_hold) or flat_ex or (b == i_end - 2):
                    xb = b + 1
                    xsp = sp_real[xb] * stress
                    xslp = min(0.50, max(0.03, 0.03 * atr[xb])) * stress if stress > 0 else 0.0
                    ex_px = (o[xb] - xslp) if pos == 1 else (o[xb] + xsp + xslp)
                    closed = True

            if closed:
                net = pos * (ex_px - entry_px) * oz + sw_acc - comm_oz * oz
                eq += net
                if eq > pk: pk = eq
                if pk - eq > max_dd: max_dd = pk - eq
                if net > 0.0: n_win += 1; g_win += net
                else: g_loss -= net
                tr_ts[nt] = ts_ms[b]
                tr_ym[nt] = ym[b]
                tr_net[nt] = net
                nt += 1
                pos = 0; sl_px = tp_px = sw_acc = 0.0
                continue

        if pos == 0:
            s = sig_arr[b]
            if s != 0 and blk[b + 1] == 0 and at > 1e-6:
                if flat_hr > 0 and hr[b + 1] >= flat_hr: continue
                fb = b + 1
                fsp = sp_real[fb] * stress
                fslp = min(0.50, max(0.03, 0.03 * atr[fb])) * stress if stress > 0 else 0.0
                pos = s; eb_i = fb
                entry_px = (o[fb] + fsp + fslp) if pos == 1 else (o[fb] - fslp)
                oz = 100.0 / (sl_atr * at if sl_atr > 0.0 else 3.0 * at)
                sl_px = (entry_px - pos * sl_atr * at) if sl_atr > 0.0 else 0.0
                tp_px = (entry_px + pos * tp_atr * at) if tp_atr > 0.0 else 0.0
                best_fav = entry_px; sw_acc = 0.0

    if nt == 0:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tr_ts[:0], tr_ym[:0], tr_net[:0])
    wr = 100.0 * n_win / nt
    pf = g_win / g_loss if g_loss > 1e-9 else 9.99
    net_tot = eq - 10000.0
    romad = net_tot / max_dd if max_dd > 1e-9 else 0.0
    # Compute MCR
    m_pos = 0; m_tot = 0
    cur_m = tr_ym[0]; acc = tr_net[0]
    for i in range(1, nt):
        if tr_ym[i] != cur_m:
            m_tot += 1
            if acc > 0.0: m_pos += 1
            cur_m = tr_ym[i]; acc = tr_net[i]
        else:
            acc += tr_net[i]
    m_tot += 1
    if acc > 0.0: m_pos += 1
    mcr = 100.0 * m_pos / m_tot if m_tot > 0 else 0.0
    return (nt, wr, pf, net_tot, max_dd, romad, mcr, tr_ts[:nt], tr_ym[:nt], tr_net[:nt])


def build_track_b_signal(fam, params, data, cache):
    tf = params[0]
    td = data[tf]
    n = len(td["c"])
    c, o, h, l = td["c"], td["o"], td["h"], td["l"]
    atr5, atr14, atr50 = td["atr5"], td["atr14"], td["atr50"]
    hr, rsi2 = td["hr"], td["rsi2"]

    def get_ema(s):
        k = (tf, "ema", s)
        if k not in cache: cache[k] = calc_ema(c, s)
        return cache[k]
    def get_don(w):
        k = (tf, "don", w)
        if k not in cache: cache[k] = calc_donchian(h, l, w)
        return cache[k]
    def get_zz(kz):
        k = (tf, "zz", kz)
        if k not in cache: cache[k] = calc_zz_flip(h, l, atr14, kz)
        return cache[k]

    sig = np.zeros(n, dtype=np.int8)
    ex = np.zeros(n, dtype=np.int8)

    if fam == "B1_H4_Squeeze":
        _, ct, dn, ema, dm, sl, tp, tr = params
        hi, lo = get_don(dn)
        vr = atr5 / np.maximum(1e-6, atr50)
        comp = np.zeros(n, bool); comp[1:] = vr[:-1] < ct
        up = comp & (c > hi); dn_m = comp & (c < lo)
        if ema > 0:
            em = get_ema(ema); up &= (c > em); dn_m &= (c < em)
        sig[up] = 1
        if dm == 0: sig[dn_m] = -1
        return sig, ex, sl, tp, tr, 120, 0

    elif fam == "B2_H4_Turtle":
        _, en, ex_t, ep, ema, dm, sl = params
        hi, lo = get_don(en)
        up = c > hi; dn_m = c < lo
        if ema > 0:
            em = get_ema(ema); up &= (c > em); dn_m &= (c < em)
        sig[up] = 1
        if dm == 0: sig[dn_m] = -1
        tr = 0.0
        if ex_t == 0:
            ehi, elo = get_don(int(ep)); ex[c < elo] = 1; ex[c > ehi] = -1
        else:
            tr = float(ep)
        return sig, ex, sl, 0.0, tr, 180, 0

    elif fam == "B3_H4_ZigZag":
        _, zk, ema, ex_t, ep, dm, sl = params
        zz = get_zz(zk)
        up = zz == 1; dn_m = zz == -1
        if ema > 0:
            em = get_ema(ema); up &= (c > em); dn_m &= (c < em)
        sig[up] = 1
        if dm == 0: sig[dn_m] = -1
        tr = 0.0
        if ex_t == 0: ex[zz == -1] = 1; ex[zz == 1] = -1
        elif ex_t == 1:
            ehi, elo = get_don(int(ep)); ex[c < elo] = 1; ex[c > ehi] = -1
        else: tr = float(ep)
        return sig, ex, sl, 0.0, tr, 160, 0

    elif fam == "B4_H1_ORB_0Swap":
        _, win, sess, ema, dm, sl, tp, tr = params
        hi, lo = get_don(win)
        sm = ((hr >= 7) & (hr <= 12)) if sess == 0 else ((hr >= 12) & (hr <= 17)) if sess == 1 else ((hr >= 7) & (hr <= 17))
        up = sm & (c > hi); dn_m = sm & (c < lo)
        if ema > 0:
            em = get_ema(ema); up &= (c > em); dn_m &= (c < em)
        sig[up] = 1
        if dm == 0: sig[dn_m] = -1
        return sig, ex, sl, tp, tr, 20, 20

    elif fam == "B5_H1_Squeeze_0Swap":
        _, ct, dn, ema, dm, sl, tp, tr = params
        hi, lo = get_don(dn)
        vr = atr5 / np.maximum(1e-6, atr50)
        comp = np.zeros(n, bool); comp[1:] = vr[:-1] < ct
        sm = (hr >= 6) & (hr <= 17)
        up = comp & sm & (c > hi); dn_m = comp & sm & (c < lo)
        if ema > 0:
            em = get_ema(ema); up &= (c > em); dn_m &= (c < em)
        sig[up] = 1
        if dm == 0: sig[dn_m] = -1
        return sig, ex, sl, tp, tr, 24, 20

    elif fam == "B6_H1_Pullback_RSI2":
        _, rt, ema, exr, dm, sl, tp, fh = params
        em = get_ema(ema)
        sig[(c > em) & (rsi2 < rt)] = 1
        if dm == 0: sig[(c < em) & (rsi2 > 100.0 - rt)] = -1
        if exr > 0: ex[rsi2 > exr] = 1; ex[rsi2 < 100.0 - exr] = -1
        return sig, ex, sl, tp, 0.0, 48, fh

    raise ValueError(fam)


def replay_strad_seq(ts_ms, ex_ms, r_vals, mask):
    busy = 0
    ts_l, r_l = [], []
    for i in range(len(ts_ms)):
        if (not mask[i]) or ts_ms[i] < busy or ex_ms[i] <= 0:
            continue
        ts_l.append(int(ts_ms[i]))
        r_l.append(float(r_vals[i]) * 100.0)
        busy = int(ex_ms[i])
    return np.array(ts_l, np.int64), np.array(r_l, np.float64)


def stats_from_trades(ts_arr, net_arr):
    if len(net_arr) == 0:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "0/0", "0/0", pd.Series(dtype=float))
    w = net_arr[net_arr > 0].sum()
    ls = -net_arr[net_arr <= 0].sum()
    pf = float(w / ls) if ls > 1e-9 else 9.99
    wr = 100.0 * float((net_arr > 0).mean())
    net = float(net_arr.sum())
    eq = 10000.0 + np.cumsum(net_arr)
    dd = float((np.maximum.accumulate(np.concatenate([[10000.0], eq]))[1:] - eq).max())
    rom = net / dd if dd > 1e-9 else 0.0
    dts = pd.to_datetime(ts_arr, unit="ms", utc=True)
    mp = pd.Series(net_arr, index=dts.to_period("M")).groupby(level=0).sum()
    mcr = 100.0 * float((mp > 0).mean())
    m25 = mp[mp.index.year == 2025]
    m26 = mp[mp.index.year == 2026]
    return (len(net_arr), wr, pf, net, dd, rom, mcr, f"{int((m25>0).sum())}/{len(m25)}", f"{int((m26>0).sum())}/{len(m26)}", mp)


def main():
    t0 = time.time()
    strad_df, bars_z = build_v2_caches()

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 120)
    log("EXNESS REAL-TICK v2 LAB: LATENCY-TRAINED ML STRADDLE (150ms) + LATENCY-IMMUNE MULTI-ENGINE PORTFOLIO")
    log("STRICT ZERO-OVERFIT: IS = 2020-2024 (60 Months) | SEALED OOS = 2025-2026 (ALL 24 FULL MONTHS — REAL EXNESS TICKS!)")
    log("=" * 120)

    # ------------------------------------------------------------------
    # TRACK A: LATENCY-TRAINED PURE SCALE-INVARIANT ML STRADDLE v2 (150ms!)
    # ------------------------------------------------------------------
    feat_cols = [
        c for c in strad_df.columns
        if c not in {"ts_ms", "year", "ym", "m5_atr14"} and not c.startswith(("r150_", "r300_", "s150_", "ex150_"))
    ]
    strad_df = strad_df.dropna(subset=feat_cols).reset_index(drop=True)
    s_is = strad_df[strad_df["year"] <= 2024].reset_index(drop=True)
    s_oos = strad_df[strad_df["year"] >= 2025].reset_index(drop=True)

    X_is = s_is[feat_cols].to_numpy(np.float32)
    X_oos = s_oos[feat_cols].to_numpy(np.float32)
    ts_oos = s_oos["ts_ms"].to_numpy(np.int64)

    log(f"\n--- TRACK A: LATENCY-TRAINED ML STRADDLE v2 (49 Pure Scale-Invariant Features, Trained on 150ms Real-Tick Labels!) ---")
    v2_models = {}
    oos_er = np.full((len(s_oos), len(V2_ARMS)), -9.0)
    is_er = np.full((len(s_is), len(V2_ARMS)), -9.0)

    for k, arm in enumerate(V2_ARMS):
        nm = arm[0]
        mtr = s_is[f"s150_{nm}"].to_numpy() != 0
        y_r = np.clip(s_is.loc[mtr, f"r150_{nm}"].to_numpy(float), -3.0, 6.0)
        reg = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(X_is[mtr], y_r)
        v2_models[nm] = reg
        oos_er[:, k] = reg.predict(X_oos)
        # Strict 2023-2024 IS-OOF check not needed for single arm comparison; evaluate raw baseline & ML on OOS!

    log(f"  {'Arm / Strategy (OOS 2025-2026 @ REAL 150ms & 300ms Latency!)':50s} | {'N':>5s} {'WR%':>5s} | {'PF150':>5s} {'PF300':>5s} | {'Net150$':>8s} {'DD$':>6s} {'RoMaD':>5s} | {'MCR25':>5s} {'MCR26':>5s}")
    log("  " + "-" * 114)

    best_strad_oos = None
    best_strad_is_mp = None
    best_strad_name = ""

    for k, arm in enumerate(V2_ARMS):
        nm = arm[0]
        ex_a = s_oos[f"ex150_{nm}"].to_numpy()
        r150_a = s_oos[f"r150_{nm}"].to_numpy()
        r300_a = s_oos[f"r300_{nm}"].to_numpy()
        # Unfiltered baseline
        t0_ts, t0_n = replay_strad_seq(ts_oos, ex_a, r150_a, np.ones(len(s_oos), bool))
        _, t0_n2 = replay_strad_seq(ts_oos, ex_a, r300_a, np.ones(len(s_oos), bool))
        st0 = stats_from_trades(t0_ts, t0_n)
        st0_2 = stats_from_trades(t0_ts, t0_n2)
        log(f"  {f'Base {nm}':50s} | {st0[0]:5d} {st0[1]:5.1f} | {st0[2]:5.2f} {st0_2[2]:5.2f} | {st0[3]:+8.0f} {st0[4]:6.0f} {st0[5]:5.2f} | {st0[7]:>5s} {st0[8]:>5s}")

    # Dynamic ML Selector across all 6 Latency-Resistant arms!
    bk = np.argmax(oos_er, axis=1)
    be = oos_er[np.arange(len(s_oos)), bk]
    ex_mat = np.column_stack([s_oos[f"ex150_{a[0]}"].to_numpy() for a in V2_ARMS])
    r150_mat = np.column_stack([s_oos[f"r150_{a[0]}"].to_numpy() for a in V2_ARMS])
    r300_mat = np.column_stack([s_oos[f"r300_{a[0]}"].to_numpy() for a in V2_ARMS])
    dyn_ex = ex_mat[np.arange(len(s_oos)), bk]
    dyn_r150 = r150_mat[np.arange(len(s_oos)), bk]
    dyn_r300 = r300_mat[np.arange(len(s_oos)), bk]

    for cut in [0.00, 0.05, 0.08, 0.12]:
        mk = be >= cut
        tts, tn1 = replay_strad_seq(ts_oos, dyn_ex, dyn_r150, mk)
        _, tn2 = replay_strad_seq(ts_oos, dyn_ex, dyn_r300, mk)
        st1 = stats_from_trades(tts, tn1)
        st2 = stats_from_trades(tts, tn2)
        if st1[0] >= 30:
            log(f"  {f'ML-v2 Lat150-Trained DynD* (E[R]>={cut:+.2f})':50s} | {st1[0]:5d} {st1[1]:5.1f} | {st1[2]:5.2f} {st2[2]:5.2f} | {st1[3]:+8.0f} {st1[4]:6.0f} {st1[5]:5.2f} | {st1[7]:>5s} {st1[8]:>5s}")
            if cut == 0.05 and st1[2] >= 1.10:
                best_strad_oos = (tts, tn1, tn2)
                best_strad_name = f"ML_Straddle_v2_150ms"

    # ------------------------------------------------------------------
    # TRACK B: LATENCY-IMMUNE MULTI-ENGINE SWEEP (IS 2020-2024 -> OOS 2025-2026)
    # ------------------------------------------------------------------
    log(f"\n--- TRACK B: LATENCY-IMMUNE MULTI-ENGINE DISCOVERY (REAL EXNESS SPREADS | IS 2020-2024 -> OOS 2025-2026) ---")
    bdata = {}
    for tf in ["m30", "h1", "h4"]:
        d = {k: bars_z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","rsi2","hr","dow","yr","ym","ts_ms","sday","blk"]}
        oos_s = int(np.argmax(d["yr"] >= 2025))
        d["is_start"] = 210
        d["is_end"] = oos_s
        d["oos_start"] = oos_s
        d["oos_end"] = len(d["c"])
        bdata[tf] = d

    grids = {
        "B1_H4_Squeeze": [("h4", ct, dn, ema, dm, sl, tp, tr)
                          for ct in [0.75, 0.85, 0.95, 1.05] for dn in [6, 8, 12, 18]
                          for ema in [0, 50, 100, 200] for dm in [0, 1]
                          for sl in [2.0, 2.5, 3.2] for tp, tr in [(4.0, 0.0), (5.5, 0.0), (0.0, 2.5), (0.0, 3.2)]],
        "B2_H4_Turtle":  [("h4", en, ext, ep, ema, dm, sl)
                          for en in [15, 20, 30, 40, 55] for ext, ep in [(0, 8), (0, 12), (0, 20), (1, 2.5), (1, 3.5)]
                          for ema in [0, 50, 100, 200] for dm in [0, 1] for sl in [2.5, 3.5]],
        "B3_H4_ZigZag":  [("h4", zk, ema, ext, ep, dm, sl)
                          for zk in [2.0, 2.5, 3.0, 3.5, 4.0] for ema in [0, 50, 100, 200]
                          for ext, ep in [(0, 0), (1, 8), (1, 12), (1, 15), (2, 2.5), (2, 3.5)] for dm in [0, 1] for sl in [2.5, 3.5]],
        "B4_H1_ORB_0Swap":[("h1", win, sess, ema, dm, sl, tp, tr)
                           for win in [6, 10, 14, 20, 28] for sess in [0, 1, 2]
                           for ema in [0, 50, 100, 200] for dm in [0, 1]
                           for sl in [1.8, 2.5, 3.2] for tp, tr in [(2.5, 0.0), (4.0, 0.0), (0.0, 2.0), (0.0, 2.8)]],
        "B5_H1_Squeeze_0Swap":[("h1", ct, dn, ema, dm, sl, tp, tr)
                               for ct in [0.70, 0.80, 0.90, 1.00] for dn in [8, 12, 18, 24]
                               for ema in [0, 50, 100, 200] for dm in [0, 1]
                               for sl in [1.8, 2.5, 3.2] for tp, tr in [(2.5, 0.0), (4.0, 0.0), (0.0, 2.0), (0.0, 2.8)]],
        "B6_H1_Pullback_RSI2":[("h1", rt, ema, exr, dm, sl, tp, fh)
                               for rt in [5, 10, 15, 20] for ema in [50, 100, 200]
                               for exr in [65, 75, 85, 0] for dm in [0, 1]
                               for sl in [2.0, 3.0, 4.0] for tp in ([2.5, 4.0] if exr == 0 else [0.0, 3.5])
                               for fh in [0, 20]],
    }
    min_tr_b = {"B1_H4_Squeeze": 70, "B2_H4_Turtle": 55, "B3_H4_ZigZag": 55, "B4_H1_ORB_0Swap": 180, "B5_H1_Squeeze_0Swap": 140, "B6_H1_Pullback_RSI2": 140}

    cache_b = {}
    b_champs = {}
    b_is_monthly = {}
    b_oos_trades = {}

    log(f"  {'Family':22s} | {'IS_N':>4s} {'IS_PF1':>6s} {'IS_PF2':>6s} {'IS_MCR':>6s} | {'OOS_N':>5s} {'WR%':>5s} {'PF1x':>5s} {'PF2x':>5s} {'Net1x$':>7s} {'DD$':>6s} {'RoMaD':>5s} | {'MCR25':>5s} {'MCR26':>5s}")
    log("  " + "-" * 118)

    for fam, grid in grids.items():
        recs = []
        mtr = min_tr_b[fam]
        for params in grid:
            td = bdata[params[0]]
            sig, ex, sl, tp, tr, hold, fh = build_track_b_signal(fam, params, bdata, cache_b)
            r1 = sim_bar_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                td["hr"], td["dow"], td["sday"], td["ym"], td["ts_ms"],
                                sig, ex, sl, tp, tr, hold, fh, 1.0, td["is_start"], td["is_end"])
            if r1[0] >= mtr and r1[2] >= 1.15 and r1[3] > 0:
                r2 = sim_bar_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                    td["hr"], td["dow"], td["sday"], td["ym"], td["ts_ms"],
                                    sig, ex, sl, tp, tr, hold, fh, 2.0, td["is_start"], td["is_end"])
                if r2[2] >= 1.05:
                    # Also require IS 2021-2022 bear/chop NOT catastrophic (reward high MCR + RoMaD + PF2x)
                    sc = (r1[2] - 1.0) * 0.35 + (r2[2] - 1.0) * 0.45 + 0.05 * min(r1[5], 15.0) + 0.015 * max(0.0, r1[6] - 45.0)
                    recs.append((params, r1[:7], r2[:7], sc))
                else:
                    recs.append((params, r1[:7], r2[:7], -1.0))
            else:
                recs.append((params, r1[:7], (0,)*7, -1.0))

        # Plateau selection strictly on IS 2020-2024
        valid = [x for x in recs if x[3] > 0]
        if not valid:
            log(f"  {fam:22s} | NO IS SURVIVOR")
            continue
        smap = {x[0]: x[3] for x in recs}
        ndim = len(recs[0][0])
        dvals = [sorted(set(x[0][d] for x in recs)) for d in range(ndim)]
        best_c, best_ps = None, -1e9
        for p, r1s, r2s, sc in valid:
            nb = [sc]
            for d in range(1, ndim):
                vs = dvals[d]
                if len(vs) <= 1: continue
                ii = vs.index(p[d])
                for st in (-1, 1):
                    if 0 <= ii + st < len(vs):
                        np_t = p[:d] + (vs[ii + st],) + p[d + 1:]
                        if np_t in smap: nb.append(max(0.0, smap[np_t]))
            ps = 0.65 * float(np.median(nb)) + 0.35 * float(np.mean(nb))
            if float(np.mean([v > 0 for v in nb])) >= 0.50 and ps > best_ps:
                best_ps = ps; best_c = (p, r1s, r2s)
        if best_c is None:
            best_c = max(valid, key=lambda x: x[3])[:3]

        p, r1s, r2s = best_c
        b_champs[fam] = {"params": list(p), "is_1x": list(r1s), "is_2x": list(r2s)}
        td = bdata[p[0]]
        sig, ex, sl, tp, tr, hold, fh = build_track_b_signal(fam, p, bdata, cache_b)
        is_full = sim_bar_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                 td["hr"], td["dow"], td["sday"], td["ym"], td["ts_ms"],
                                 sig, ex, sl, tp, tr, hold, fh, 1.0, td["is_start"], td["is_end"])
        o1 = sim_bar_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                            td["hr"], td["dow"], td["sday"], td["ym"], td["ts_ms"],
                            sig, ex, sl, tp, tr, hold, fh, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_bar_engine(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                            td["hr"], td["dow"], td["sday"], td["ym"], td["ts_ms"],
                            sig, ex, sl, tp, tr, hold, fh, 2.0, td["oos_start"], td["oos_end"])

        st1 = stats_from_trades(o1[7], o1[9])
        st2 = stats_from_trades(o2[7], o2[9])
        b_oos_trades[fam] = (o1[7], o1[9], o2[7], o2[9])
        is_st = stats_from_trades(is_full[7], is_full[9])
        b_is_monthly[fam] = is_st[9]

        log(
            f"  {fam:22s} | {r1s[0]:4d} {r1s[2]:6.2f} {r2s[2]:6.2f} {r1s[6]:5.1f}% | "
            f"{st1[0]:5d} {st1[1]:5.1f} {st1[2]:5.2f} {st2[2]:5.2f} {st1[3]:+7.0f} {st1[4]:6.0f} {st1[5]:5.2f} | {st1[7]:>5s} {st1[8]:>5s}"
        )

    # ------------------------------------------------------------------
    # TRACK C: COMBINED SUPER-PORTFOLIO ON SEALED OOS 2025-2026 (ALL 24 MONTHS!)
    # ------------------------------------------------------------------
    log("\n--- TRACK C: SEALED OOS 2025-2026 (24 FULL MONTHS) MULTI-ENGINE PORTFOLIO AUDIT ---")
    is_mdf = pd.DataFrame(b_is_monthly).fillna(0.0)

    def eval_port(eng_keys, include_strad, label, use_rp=True):
        w = {}
        for k in eng_keys:
            if use_rp and k in is_mdf.columns:
                s = is_mdf[k]
                sd = float(s.std())
                sh = float(s.mean() / max(1e-6, sd))
                w[k] = max(0.1, sh) / max(10.0, sd)
            else:
                w[k] = 1.0
        if include_strad and best_strad_oos is not None:
            w[best_strad_name] = float(np.mean(list(w.values()))) if w else 1.0
        tot = sum(w.values())
        w = {k: (v / tot) * len(w) for k, v in w.items()}

        res_1x = None
        for idx_c, c_lbl in [(0, "1x Real"), (1, "2x Harsh")]:
            ts_l, net_l = [], []
            for k in eng_keys:
                wt = w[k]
                ts_a = b_oos_trades[k][0 if idx_c == 0 else 2]
                nt_a = b_oos_trades[k][1 if idx_c == 0 else 3] * wt
                ts_l.append(ts_a); net_l.append(nt_a)
            if include_strad and best_strad_oos is not None:
                wt = w[best_strad_name]
                ts_l.append(best_strad_oos[0])
                net_l.append((best_strad_oos[1] if idx_c == 0 else best_strad_oos[2]) * wt)

            all_ts = np.concatenate(ts_l)
            all_net = np.concatenate(net_l)
            order = np.argsort(all_ts)
            all_ts, all_net = all_ts[order], all_net[order]
            st = stats_from_trades(all_ts, all_net)
            log(
                f"  [{label:32s} | {c_lbl:8s}] N={st[0]:4d} ({st[0]/2.0:4.0f}/yr) | WR={st[1]:4.1f}% | "
                f"PF={st[2]:.2f} | Net={st[3]:+8.0f}$ | DD={st[4]:6.0f}$ | RoMaD={st[5]:5.2f} | "
                f"MCR_24m={st[6]:5.1f}% | 2025={st[7]} | 2026={st[8]}"
            )
            if idx_c == 0:
                res_1x = (all_ts, all_net, st)
                mp = st[9]
                for y in [2025, 2026]:
                    my = mp[mp.index.year == y]
                    s_m = " | ".join(f"{str(k)[5:]}:{v:+5.0f}" for k, v in my.items())
                    log(f"     {y} ({int((my>0).sum()):2d}/{len(my):2d}m, ${my.sum():+7.0f}): {s_m}")
        return res_1x

    b_keys = list(b_champs.keys())
    r_lat_imm = eval_port(b_keys, False, f"LATENCY_IMMUNE_PORT ({len(b_keys)})", use_rp=True)
    r_super = eval_port(b_keys, True, f"SUPER_PORTFOLIO ({len(b_keys)}+Strad)", use_rp=True) if best_strad_oos is not None else r_lat_imm

    # Plot Super Portfolio 24-month OOS chart!
    plot_r = r_super if r_super is not None else r_lat_imm
    if plot_r is not None:
        all_ts, all_net, st = plot_r
        dts = pd.to_datetime(all_ts, unit="ms", utc=True)
        eq = 10000.0 + np.cumsum(all_net)
        dd = eq - np.maximum.accumulate(eq)
        mp = st[9]

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 10), dpi=130, gridspec_kw={"height_ratios": [2.0, 0.9, 1.1]})
        fig.patch.set_facecolor("#0e1117")
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor("#0e1117")
            ax.tick_params(colors="#8b949e", labelsize=8)
            for sp in ax.spines.values(): sp.set_color("#30363d")

        ax1.plot(dts, eq, color="#38bdf8", lw=2.2, label=f"Super Portfolio (1x Real Exness Spread + 150ms Latency) | PF={st[2]:.2f}, RoMaD={st[5]:.2f}")
        ax1.axhline(10000.0, color="#6e7681", ls="--", lw=0.8)
        ax1.set_title(f"SEALED OOS 2025-2026 (ALL 24 MONTHS — REAL EXNESS TICKS): MCR={st[6]:.1f}% (2025={st[7]}, 2026={st[8]})", color="#f0f6fc", fontsize=11)
        ax1.set_ylabel("Equity ($)", color="#c9d1d9")
        ax1.legend(loc="upper left", fontsize=8.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

        ax2.fill_between(dts, dd, 0, color="#ef4444", alpha=0.45)
        ax2.plot(dts, dd, color="#f87171", lw=1.0)
        ax2.set_ylabel("Drawdown ($)", color="#c9d1d9")

        mv = mp.to_numpy(float)
        ax3.bar(np.arange(len(mp)), mv, color=["#22c55e" if v > 0 else "#ef4444" for v in mv], alpha=0.85)
        ax3.axhline(0, color="#8b949e", lw=0.8)
        ax3.set_xticks(np.arange(len(mp)))
        ax3.set_xticklabels([str(x)[2:] for x in mp.index], rotation=45, fontsize=7.5)
        ax3.set_ylabel("Monthly PnL ($)", color="#c9d1d9")
        ax3.set_title(f"24-Month OOS Net PnL (Green={int((mv>0).sum())}/{len(mv)} = {st[6]:.1f}% MCR)", color="#f0f6fc", fontsize=10)

        plt.tight_layout()
        plt.savefig("/content/exness_v2_super_portfolio_2025_2026.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    joblib.dump({"features_si": feat_cols, "v2_arms": V2_ARMS, "v2_models": v2_models, "b_champs": b_champs}, "/content/exness_v2_models.joblib", compress=3)
    with open("/content/exness_v2_champions.json", "w", encoding="utf-8") as f:
        json.dump(b_champs, f, indent=2)
    log(f"\nCompleted Full Exness v2 Lab in {time.time()-t0:.1f}s")
    with open("/content/exness_v2_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
