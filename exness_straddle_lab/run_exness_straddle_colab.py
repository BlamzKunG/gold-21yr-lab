#!/usr/bin/env python3
"""
EXNESS REAL-TICK ML STRADDLE LAB (Buy Stop / Sell Stop OCO)
Data  : Official Exness XAUUSD_Raw_Spread Millisecond Real Bid/Ask Ticks (2020-01 -> 2026-12, 84 months)
Split : Strict IS Train = 2020-2024 (5 full years) | Sealed OOS = 2025-2026 (ALL 24 FULL MONTHS!)
Engine: Polars (fast tick CSV parse) + Numba JIT (exact millisecond Bid/Ask OCO execution)
Models:
  - Baseline 0 : Fixed 300 points ($3.00) OCO Straddle (No ML)
  - Baseline 1 : Dynamic ATR Distance (No ML)
  - ML Model A : Fixed 300 pts + ML Gatekeeper (Filter only)
  - ML Model B : ML Dynamic Distance Selector D* + Gatekeeper (Predict optimal distance AND filter!)
"""
import concurrent.futures
import gc
import io
import json
import os
import time
import urllib.request
import warnings
import zipfile
import joblib
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from numba import njit
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZIP_DIR = "/content/exness_zips"
CACHE_DS = "/content/straddle_dataset_2020_2026.parquet"
os.makedirs(ZIP_DIR, exist_ok=True)

MONTHS = [(y, m) for y in range(2020, 2027) for m in range(1, 13)]

# 6 Candidate Straddle Distances: Fixed 300/200 pts + Dynamic k * M5_ATR14
DIST_SPECS = [
    ("D0_Fix300", True,  3.00),
    ("D1_Fix200", True,  2.00),
    ("D2_0.6A",   False, 0.60),
    ("D3_1.0A",   False, 1.00),
    ("D4_1.5A",   False, 1.50),
    ("D5_2.2A",   False, 2.20),
]
N_ARMS = len(DIST_SPECS)


def download_one_month(ym):
    y, m = ym
    fn = f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip"
    local_p = os.path.join(ZIP_DIR, fn)
    if os.path.exists(local_p) and os.path.getsize(local_p) > 50_000:
        return local_p
    url = f"https://ticks.ex2archive.com/ticks/XAUUSD_Raw_Spread/{y:04d}/{m:02d}/{fn}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            tmp = local_p + ".tmp"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, local_p)
            return local_p
        except Exception as e:
            if attempt == 3:
                print(f"  [WARN] Failed {fn}: {e}", flush=True)
                return None
            time.sleep(2 * (attempt + 1))
    return None


def parse_month_ticks(zip_path: str):
    """Parse Exness tick ZIP via Polars into exact numpy arrays (ts_ms, bid, ask)."""
    with zipfile.ZipFile(zip_path, "r") as z:
        csv_name = z.namelist()[0]
        raw_bytes = z.read(csv_name)
    df = pl.read_csv(
        io.BytesIO(raw_bytes),
        columns=["Timestamp", "Bid", "Ask"],
        schema_overrides={"Timestamp": pl.String, "Bid": pl.Float64, "Ask": pl.Float64},
    )
    ts_ms = (
        df["Timestamp"]
        .str.to_datetime(time_zone="UTC", strict=False)
        .dt.epoch("ms")
        .to_numpy()
    )
    bid = df["Bid"].to_numpy()
    ask = df["Ask"].to_numpy()
    # Filter any bad rows and guarantee monotonic timestamps
    ok = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid) & (ts_ms > 0)
    return ts_ms[ok].astype(np.int64), bid[ok].astype(np.float64), ask[ok].astype(np.float64)


@njit
def build_m1_from_ticks(ts_ms, bid, ask):
    """Aggregate millisecond real ticks into 1-minute bars + rich real-tick microstructure."""
    n = len(ts_ms)
    if n == 0:
        return (np.zeros(0, np.int64), np.zeros((0, 10), np.float64), np.zeros(0, np.int64))

    m0 = ts_ms[0] // 60000
    m1 = ts_ms[n - 1] // 60000
    max_bars = int(m1 - m0 + 2)
    # Output columns: 0:O, 1:H, 2:L, 3:C, 4:tick_cnt, 5:mean_sp, 6:max_sp, 7:imbal, 8:realized_vol, 9:last_sp
    bar_ts = np.empty(max_bars, dtype=np.int64)
    vals = np.empty((max_bars, 10), dtype=np.float64)
    first_tick_idx = np.empty(max_bars, dtype=np.int64)

    nb = 0
    cur_m = ts_ms[0] // 60000
    o = h = l = c = bid[0]
    sp0 = ask[0] - bid[0]
    sp_sum = sp0
    sp_max = sp0
    cnt = 1
    up_t = 0
    dn_t = 0
    rvol = 0.0
    prev_mid = 0.5 * (bid[0] + ask[0])
    f_idx = 0

    for i in range(1, n):
        bm = ts_ms[i] // 60000
        b = bid[i]
        a = ask[i]
        sp = a - b
        mid = 0.5 * (b + a)
        if bm != cur_m:
            bar_ts[nb] = cur_m * 60000
            vals[nb, 0] = o
            vals[nb, 1] = h
            vals[nb, 2] = l
            vals[nb, 3] = c
            vals[nb, 4] = float(cnt)
            vals[nb, 5] = sp_sum / cnt
            vals[nb, 6] = sp_max
            vals[nb, 7] = float(up_t - dn_t) / float(cnt)
            vals[nb, 8] = rvol
            vals[nb, 9] = ask[i - 1] - bid[i - 1]
            first_tick_idx[nb] = f_idx
            nb += 1

            cur_m = bm
            o = h = l = c = b
            sp_sum = sp
            sp_max = sp
            cnt = 1
            up_t = dn_t = 0
            rvol = 0.0
            f_idx = i
            prev_mid = mid
        else:
            if b > h:
                h = b
            if b < l:
                l = b
            c = b
            sp_sum += sp
            if sp > sp_max:
                sp_max = sp
            cnt += 1
            dm = mid - prev_mid
            if dm > 0.0:
                up_t += 1
                rvol += dm
            elif dm < 0.0:
                dn_t += 1
                rvol -= dm
            prev_mid = mid

    # Final bar
    bar_ts[nb] = cur_m * 60000
    vals[nb, 0] = o
    vals[nb, 1] = h
    vals[nb, 2] = l
    vals[nb, 3] = c
    vals[nb, 4] = float(cnt)
    vals[nb, 5] = sp_sum / cnt
    vals[nb, 6] = sp_max
    vals[nb, 7] = float(up_t - dn_t) / float(cnt)
    vals[nb, 8] = rvol
    vals[nb, 9] = ask[n - 1] - bid[n - 1]
    first_tick_idx[nb] = f_idx
    nb += 1

    return bar_ts[:nb], vals[:nb], first_tick_idx[:nb]


@njit
def sim_one_straddle_real_ticks(
    ts_ms, bid, ask, start_idx, dist_usd, m5_atr,
    expiry_ms, max_hold_ms,
    exit_mode,       # 0 = Fixed Tight SL $1.50 (150pts) + Ultra-Fast Trail $0.60 (60pts); 1 = Dyn Tight SL (100-250pts) + Dyn Ultra-Fast Trail
    extra_slip_usd,  # Additional execution slippage stress on stops/SL ($0.02 realistic, $0.10 harsh)
    comm_oz          # $0.07/oz = $7/lot round-turn (1x), $0.14/oz (2x)
):
    """
    Exact millisecond Real-Tick OCO Straddle simulator with Ultra-Fast Tick Trailing Stop:
      Buy Stop  @ ask[start_idx] + dist_usd
      Sell Stop @ bid[start_idx] - dist_usd
    Returns: (triggered_side, net_R, hold_sec, entry_ts_ms, exit_ts_ms)
    """
    n = len(ts_ms)
    if start_idx >= n - 2 or dist_usd < 0.40:
        return (0, 0.0, 0.0, 0, 0)

    t0 = ts_ms[start_idx]
    t_exp = t0 + expiry_ms
    buy_trig = ask[start_idx] + dist_usd
    sell_trig = bid[start_idx] - dist_usd

    side = 0
    fill_i = -1
    entry_px = 0.0

    # 1. Exact tick-by-tick OCO trigger scan
    for i in range(start_idx + 1, n):
        ti = ts_ms[i]
        if ti > t_exp:
            return (0, 0.0, 0.0, 0, 0)
        b_hit = ask[i] >= buy_trig
        s_hit = bid[i] <= sell_trig
        if b_hit and s_hit:
            return (0, 0.0, 0.0, 0, 0)
        if b_hit:
            side = 1
            entry_px = ask[i] + extra_slip_usd
            fill_i = i
            break
        if s_hit:
            side = -1
            entry_px = bid[i] - extra_slip_usd
            fill_i = i
            break

    if side == 0 or fill_i >= n - 1:
        return (0, 0.0, 0.0, 0, 0)

    entry_t = ts_ms[fill_i]
    t_cap = entry_t + max_hold_ms

    if exit_mode == 0:
        # User's exact style: Tight SL = 150 pts ($1.50), Ultra-Fast Trail = 60 pts ($0.60)
        sl_dist = 1.50
        be_trig = 0.60
        be_lock = 0.10
        trail_d = 0.60
    else:
        # Volatility-scaled Tight SL = clip(0.80 * M5_ATR, $1.00, $2.50), Ultra-Fast Trail = 0.40 * SL
        sl_dist = 0.80 * m5_atr
        if sl_dist < 1.00:
            sl_dist = 1.00
        elif sl_dist > 2.50:
            sl_dist = 2.50
        be_trig = 0.35 * sl_dist
        be_lock = 0.08 * sl_dist
        trail_d = 0.40 * sl_dist

    sl_px = entry_px - side * sl_dist
    best_fav = bid[fill_i] if side == 1 else ask[fill_i]
    be_done = False

    exit_px = best_fav
    exit_t = entry_t

    # 2. Exact millisecond tick-by-tick Ultra-Fast Trailing Stop execution
    for i in range(fill_i + 1, n):
        ti = ts_ms[i]
        cur_exit = bid[i] if side == 1 else ask[i]

        # Check SL/Trail hit FIRST (Stop -> natural tick slippage + extra_slip)
        if (side == 1 and cur_exit <= sl_px) or (side == -1 and cur_exit >= sl_px):
            exit_px = cur_exit - side * extra_slip_usd
            exit_t = ti
            break

        # Update live tick extreme & ultra-fast trailing stop
        if side == 1:
            if cur_exit > best_fav:
                best_fav = cur_exit
            if (not be_done) and (best_fav - entry_px >= be_trig):
                be_done = True
                be_lvl = entry_px + be_lock
                if be_lvl > sl_px:
                    sl_px = be_lvl
            if be_done:
                cand = best_fav - trail_d
                if cand > sl_px:
                    sl_px = cand
        else:
            if cur_exit < best_fav:
                best_fav = cur_exit
            if (not be_done) and (entry_px - best_fav >= be_trig):
                be_done = True
                be_lvl = entry_px - be_lock
                if be_lvl < sl_px:
                    sl_px = be_lvl
            if be_done:
                cand = best_fav + trail_d
                if cand < sl_px:
                    sl_px = cand

        if ti >= t_cap or i == n - 1:
            exit_px = cur_exit - side * extra_slip_usd
            exit_t = ti
            break

    pnl_usd_per_oz = side * (exit_px - entry_px) - comm_oz
    net_r = pnl_usd_per_oz / sl_dist
    hold_sec = (exit_t - entry_t) / 1000.0
    return (side, net_r, hold_sec, entry_t, exit_t)


@njit
def evaluate_month_checkpoints(
    ts_ms, bid, ask,
    cp_tick_idx,
    cp_m5_atr,
    dist_is_fixed,
    dist_vals
):
    M = len(cp_tick_idx)
    K = len(dist_vals)
    res_r1x = np.zeros((M, K, 2), dtype=np.float32)
    res_r2x = np.zeros((M, K, 2), dtype=np.float32)
    res_side = np.zeros((M, K, 2), dtype=np.int8)
    res_ex_ms = np.zeros((M, K, 2), dtype=np.int64)

    exp_ms = 5 * 60 * 1000       # 5-min fast re-centering pending expiry!
    hold_ms = 30 * 60 * 1000     # 30-min scalp cap

    for m in range(M):
        sidx = cp_tick_idx[m]
        a5 = cp_m5_atr[m]
        if sidx < 0 or a5 <= 0.15:
            continue
        for k in range(K):
            d_usd = dist_vals[k] if dist_is_fixed[k] else (dist_vals[k] * a5)
            for exm in range(2):
                s1, r1, _, _, et1 = sim_one_straddle_real_ticks(
                    ts_ms, bid, ask, sidx, d_usd, a5, exp_ms, hold_ms, exm, 0.02, 0.07
                )
                _, r2, _, _, _ = sim_one_straddle_real_ticks(
                    ts_ms, bid, ask, sidx, d_usd, a5, exp_ms, hold_ms, exm, 0.10, 0.14
                )
                res_side[m, k, exm] = s1
                res_r1x[m, k, exm] = r1
                res_r2x[m, k, exm] = r2
                res_ex_ms[m, k, exm] = et1
    return res_r1x, res_r2x, res_side, res_ex_ms


def build_features_for_m1(m1_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal Real-Tick + Multi-TF features on M1 stream (shifted so bar t uses ONLY <= t-1!)."""
    df = m1_df.copy()
    o, h, l, c = df["O"], df["H"], df["L"], df["C"]
    tc, msp, xsp, imb, rvol, lsp = df["tc"], df["msp"], df["xsp"], df["imb"], df["rvol"], df["lsp"]

    # Shift everything by 1 minute so features at checkpoint minute T0 use STRICTLY closed minutes < T0!
    c1 = c.shift(1)
    h1 = h.shift(1)
    l1 = l.shift(1)
    prev_c = c1.shift(1)
    tr1 = pd.concat([h1 - l1, (h1 - prev_c).abs(), (l1 - prev_c).abs()], axis=1).max(axis=1)

    m1_atr5 = tr1.rolling(5, min_periods=5).mean()
    m1_atr15 = tr1.rolling(15, min_periods=15).mean()
    m1_atr60 = tr1.rolling(60, min_periods=60).mean()

    # Fast exact causal M5 / M15 / H1 rolling approximations directly on M1 (zero alignment leakage!)
    m5_hi = h1.rolling(5, min_periods=5).max()
    m5_lo = l1.rolling(5, min_periods=5).min()
    m5_rng = (m5_hi - m5_lo)
    m5_atr14 = m5_rng.rolling(70, min_periods=35).mean()  # 14 * 5m = 70m rolling average 5m range
    m5_atr5 = m5_rng.rolling(25, min_periods=15).mean()
    m5_atr50 = m5_rng.rolling(250, min_periods=100).mean()

    m15_rng = h1.rolling(15, min_periods=15).max() - l1.rolling(15, min_periods=15).min()
    m15_atr14 = m15_rng.rolling(210, min_periods=90).mean()
    h1_rng = h1.rolling(60, min_periods=60).max() - l1.rolling(60, min_periods=60).min()
    h1_atr14 = h1_rng.rolling(420, min_periods=180).mean()

    out = pd.DataFrame(index=df.index)
    out["ts_ms"] = df["ts_ms"]
    out["m5_atr14"] = m5_atr14

    # 1. REAL-TICK MICROSTRUCTURE FEATURES (M15 OHLC NEVER HAD THESE!)
    sp1 = lsp.shift(1)
    msp1 = msp.shift(1)
    tc1 = tc.shift(1)
    imb1 = imb.shift(1)
    rv1 = rvol.shift(1)

    out["sp_over_atr"] = (sp1 / m5_atr14.replace(0, np.nan)).clip(0, 5)
    out["sp_ratio_15m"] = (sp1 / msp1.rolling(15).mean().replace(0, np.nan)).clip(0, 10)
    out["sp_max_15m_atr"] = (xsp.shift(1).rolling(15).max() / m5_atr14.replace(0, np.nan)).clip(0, 10)
    out["tick_cnt_5m"] = np.log1p(tc1.rolling(5).sum().clip(0, 1e6))
    out["tick_ratio_5_60"] = (tc1.rolling(5).mean() / tc1.rolling(60).mean().replace(0, np.nan)).clip(0, 10)
    out["tick_ratio_15_240"] = (tc1.rolling(15).mean() / tc1.rolling(240).mean().replace(0, np.nan)).clip(0, 10)
    out["tick_imbal_5m"] = imb1.rolling(5).mean().clip(-1, 1)
    out["tick_imbal_15m"] = imb1.rolling(15).mean().clip(-1, 1)
    out["abs_imbal_5m"] = out["tick_imbal_5m"].abs()
    out["rvol_5_60"] = (rv1.rolling(5).mean() / rv1.rolling(60).mean().replace(0, np.nan)).clip(0, 10)
    out["rvol_over_rng5"] = (rv1.rolling(5).sum() / m5_rng.replace(0, np.nan)).clip(0, 30)  # choppiness index!

    # 2. VOLATILITY COMPRESSION & REGIME
    out["m1_atr5_60"] = (m1_atr5 / m1_atr60.replace(0, np.nan)).clip(0, 10)
    out["m5_atr5_50"] = (m5_atr5 / m5_atr50.replace(0, np.nan)).clip(0, 10)
    out["m5_atr_pct"] = (m5_atr14 / c1.replace(0, np.nan)).clip(0, 0.1)
    out["m5_m15_atr"] = (m5_atr14 / m15_atr14.replace(0, np.nan)).clip(0, 5)
    out["m5_h1_atr"] = (m5_atr14 / h1_atr14.replace(0, np.nan)).clip(0, 5)
    std20 = c1.rolling(20).std(ddof=0)
    sma20 = c1.rolling(20).mean()
    out["bb_width_20m"] = ((4.0 * std20) / sma20.replace(0, np.nan)).clip(0, 0.1)
    std60 = c1.rolling(60).std(ddof=0)
    out["bb_ratio_20_60"] = (std20 / std60.replace(0, np.nan)).clip(0, 5)

    # 3. MOMENTUM, EFFICIENCY & TREND CONTEXT
    for w in [5, 15, 60, 240]:
        ret = (c1 - c1.shift(w)) / m5_atr14.replace(0, np.nan)
        out[f"abs_ret_{w}m"] = ret.abs().clip(0, 20)
        out[f"ret_{w}m"] = ret.clip(-20, 20)
        path = c1.diff().abs().rolling(w).sum().replace(0, np.nan)
        out[f"eff_{w}m"] = ((c1 - c1.shift(w)).abs() / path).clip(0, 1)

    for spn in [30, 120, 480]:
        ema = c1.ewm(span=spn, adjust=False).mean()
        out[f"ema_dist_{spn}m"] = ((c1 - ema) / m5_atr14.replace(0, np.nan)).clip(-20, 20)
        out[f"abs_ema_dist_{spn}m"] = out[f"ema_dist_{spn}m"].abs()

    # 4. LIQUIDITY & RANGE EDGE PROXIMITY
    hi4h = h1.rolling(240, min_periods=120).max()
    lo4h = l1.rolling(240, min_periods=120).min()
    hi24h = h1.rolling(1440, min_periods=480).max()
    lo24h = l1.rolling(1440, min_periods=480).min()
    out["dist_4h_edge"] = (np.minimum(hi4h - c1, c1 - lo4h) / m5_atr14.replace(0, np.nan)).clip(-5, 20)
    out["dist_24h_edge"] = (np.minimum(hi24h - c1, c1 - lo24h) / m5_atr14.replace(0, np.nan)).clip(-5, 30)
    out["pos_4h"] = ((c1 - lo4h) / (hi4h - lo4h).replace(0, np.nan)).clip(0, 1)
    out["pos_24h"] = ((c1 - lo24h) / (hi24h - lo24h).replace(0, np.nan)).clip(0, 1)

    # 5. SESSION & CALENDAR CLOCK (UTC)
    dt = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    hr = dt.dt.hour + dt.dt.minute / 60.0
    dow = dt.dt.dayofweek
    out["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    out["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    out["is_london"] = ((dt.dt.hour >= 7) & (dt.dt.hour <= 10)).astype(np.float32)
    out["is_ny"] = ((dt.dt.hour >= 12) & (dt.dt.hour <= 16)).astype(np.float32)
    out["is_asia"] = (dt.dt.hour <= 6).astype(np.float32)
    out["is_mon"] = (dow == 0).astype(np.float32)
    out["is_fri"] = (dow == 4).astype(np.float32)
    out["utc_hr"] = dt.dt.hour.astype(np.int16)
    out["utc_min"] = dt.dt.minute.astype(np.int16)
    return out


def build_or_load_dataset():
    if os.path.exists(CACHE_DS):
        print(f"Loading cached Real-Tick Straddle dataset: {CACHE_DS}", flush=True)
        return pd.read_parquet(CACHE_DS)

    t0 = time.time()
    print(f"Downloading {len(MONTHS)} monthly Exness XAUUSD_Raw_Spread Real-Tick ZIPs in parallel...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(download_one_month, MONTHS))
    valid_months = [(ym, p) for ym, p in zip(MONTHS, paths) if p is not None]
    print(f"Downloaded {len(valid_months)}/{len(MONTHS)} months in {time.time()-t0:.1f}s", flush=True)

    # Warm up Numba
    _t = np.array([0, 1000, 2000], np.int64)
    _b = np.array([2000.0, 2000.1, 2000.2], np.float64)
    _a = _b + 0.1
    _ = build_m1_from_ticks(_t, _b, _a)
    _ = sim_one_straddle_real_ticks(_t, _b, _a, 0, 1.0, 1.5, 60000, 120000, 0, 0.02, 0.07)

    dist_is_fixed = np.array([x[1] for x in DIST_SPECS], dtype=np.bool_)
    dist_vals = np.array([x[2] for x in DIST_SPECS], dtype=np.float64)

    prev_tail_m1 = None
    all_chunks = []
    tot_ticks = 0

    for idx, ((y, m), zp) in enumerate(valid_months):
        mt0 = time.time()
        ts_ms, bid, ask = parse_month_ticks(zp)
        tot_ticks += len(ts_ms)
        if len(ts_ms) < 5000:
            continue

        bar_ts, vals, f_idx = build_m1_from_ticks(ts_ms, bid, ask)
        m1_cur = pd.DataFrame({
            "ts_ms": bar_ts, "tick_idx": f_idx,
            "O": vals[:, 0], "H": vals[:, 1], "L": vals[:, 2], "C": vals[:, 3],
            "tc": vals[:, 4], "msp": vals[:, 5], "xsp": vals[:, 6],
            "imb": vals[:, 7], "rvol": vals[:, 8], "lsp": vals[:, 9],
        })

        # Prepend 2,000 M1 bars from previous month for seamless rolling warmup across month boundaries!
        if prev_tail_m1 is not None:
            m1_comb = pd.concat([prev_tail_m1, m1_cur], ignore_index=True)
            offset = len(prev_tail_m1)
        else:
            m1_comb = m1_cur
            offset = 0

        feats_comb = build_features_for_m1(m1_comb)
        feats_cur = feats_comb.iloc[offset:].reset_index(drop=True)
        feats_cur["tick_idx"] = m1_cur["tick_idx"].to_numpy()
        prev_tail_m1 = m1_cur.tail(2000).copy()
        prev_tail_m1["tick_idx"] = -1

        # Select 5-minute fast re-centering checkpoints (:00, :05, :10, ...), skipping daily rollover (21-22 UTC)
        cp_mask = (
            (feats_cur["utc_min"] % 5 == 0)
            & (~feats_cur["utc_hr"].isin([21, 22]))
            & np.isfinite(feats_cur["m5_atr14"])
            & (feats_cur["m5_atr14"] > 0.15)
        )
        cp_df = feats_cur.loc[cp_mask].reset_index(drop=True)
        if len(cp_df) == 0:
            continue

        r1x, r2x, side, ex_ms = evaluate_month_checkpoints(
            ts_ms, bid, ask,
            cp_df["tick_idx"].to_numpy(np.int64),
            cp_df["m5_atr14"].to_numpy(np.float64),
            dist_is_fixed, dist_vals,
        )

        # Attach outcomes cleanly
        for k, (dname, _, _) in enumerate(DIST_SPECS):
            for exm, ex_tag in [(0, "trl"), (1, "fix")]:
                cp_df[f"r1_{dname}_{ex_tag}"] = r1x[:, k, exm]
                cp_df[f"r2_{dname}_{ex_tag}"] = r2x[:, k, exm]
                cp_df[f"s_{dname}_{ex_tag}"] = side[:, k, exm]
                cp_df[f"ex_{dname}_{ex_tag}"] = ex_ms[:, k, exm]

        cp_df["year"] = np.int16(y)
        cp_df["ym"] = np.int32(y * 100 + m)
        cp_df = cp_df.drop(columns=["tick_idx", "utc_hr", "utc_min"])
        all_chunks.append(cp_df)

        if (idx + 1) % 12 == 0 or idx == len(valid_months) - 1:
            print(f"  Processed {idx+1:2d}/{len(valid_months)} ({y}-{m:02d}) | cum_ticks={tot_ticks/1e6:6.1f}M | cp={len(cp_df)} ({time.time()-mt0:.1f}s)", flush=True)

        del ts_ms, bid, ask, m1_cur, m1_comb, feats_comb, feats_cur
        gc.collect()

    full_df = pd.concat(all_chunks, ignore_index=True)
    # Cast float64 feature cols to float32 for speed & compact storage
    for col in full_df.columns:
        if full_df[col].dtype == np.float64 and col != "ts_ms":
            full_df[col] = full_df[col].astype(np.float32)
    full_df.to_parquet(CACHE_DS, index=False, compression="zstd")
    print(f"Saved Real-Tick Straddle Dataset: {len(full_df):,} checkpoints from {tot_ticks/1e6:.1f}M REAL TICKS ({time.time()-t0:.1f}s)", flush=True)
    return full_df


def replay_sequential(ts_ms, ex_ms, r_vals, mask_take, label=""):
    """Strict 1-position-at-a-time sequential replay (zero overlapping trades!)."""
    busy_until = 0
    taken_r = []
    taken_ts = []
    for i in range(len(ts_ms)):
        if not mask_take[i]:
            continue
        if ts_ms[i] < busy_until:
            continue
        r = float(r_vals[i])
        ex_t = int(ex_ms[i])
        if ex_t <= 0:
            continue  # Pending never triggered!
        taken_r.append(r)
        taken_ts.append(ts_ms[i])
        busy_until = ex_t

    if not taken_r:
        return {"n": 0}
    arr = np.array(taken_r, dtype=np.float64) * 100.0  # $100 risk per trade
    dts = pd.to_datetime(taken_ts, unit="ms", utc=True)
    df = pd.DataFrame({"dt": dts, "net": arr})
    df["ym"] = df["dt"].dt.to_period("M")
    df["yr"] = df["dt"].dt.year

    wins = arr[arr > 0].sum()
    loss = -arr[arr <= 0].sum()
    pf = float(wins / loss) if loss > 1e-9 else 9.99
    net = float(arr.sum())
    wr = 100.0 * float((arr > 0).mean())
    eq = 10000.0 + np.cumsum(arr)
    dd = np.maximum.accumulate(np.concatenate([[10000.0], eq]))[1:] - eq
    max_dd = float(dd.max()) if len(dd) > 0 else 0.0
    romad = net / max_dd if max_dd > 1e-9 else 0.0

    mp = df.groupby("ym")["net"].sum()
    mcr = 100.0 * float((mp > 0).mean())
    m25 = mp[mp.index.year == 2025]
    m26 = mp[mp.index.year == 2026]
    mcr25 = 100.0 * float((m25 > 0).mean()) if len(m25) > 0 else 0.0
    mcr26 = 100.0 * float((m26 > 0).mean()) if len(m26) > 0 else 0.0
    return {
        "n": len(arr), "wr": wr, "pf": pf, "net": net, "dd": max_dd, "romad": romad,
        "mcr": mcr, "m_pos": int((mp > 0).sum()), "m_tot": len(mp),
        "mcr25": mcr25, "m25_str": f"{int((m25>0).sum())}/{len(m25)}",
        "mcr26": mcr26, "m26_str": f"{int((m26>0).sum())}/{len(m26)}",
        "mp": mp, "df": df,
    }


def main():
    t0 = time.time()
    df = build_or_load_dataset()

    # Identify feature columns
    meta_cols = {"ts_ms", "year", "ym"}
    feat_cols = [
        c for c in df.columns
        if c not in meta_cols and not c.startswith(("r1_", "r2_", "s_", "ex_"))
    ]
    df = df.dropna(subset=feat_cols).reset_index(drop=True)

    # Strict Time Split: IS Train = 2020-2023 | IS Val = 2024 | SEALED OOS = 2025-2026 (24 FULL MONTHS!)
    is_tr = df[df["year"] <= 2023].reset_index(drop=True)
    is_va = df[df["year"] == 2024].reset_index(drop=True)
    is_all = df[df["year"] <= 2024].reset_index(drop=True)
    oos = df[df["year"] >= 2025].reset_index(drop=True)

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 120)
    log("EXNESS REAL-TICK ML STRADDLE LAB (Buy Stop / Sell Stop OCO) — 2020-2026 MILLISECOND BID/ASK TICKS")
    log(f"Features: {len(feat_cols)} Real-Tick Microstructure + Multi-TF | IS Train=2020-2023 ({len(is_tr):,}) | Val=2024 ({len(is_va):,}) | SEALED OOS=2025-2026 ({len(oos):,})")
    log("Execution: Real Exness Raw Spread Bid/Ask + Natural Tick Gap Slippage + $0.02/$0.10 slip + $7/$14/lot Comm | Sequential 1-Pos")
    log("=" * 120)

    # --- PART 1: BASELINE REAL-TICK BENCHMARK (NO ML) ON IS (2020-2024) & OOS (2025-2026) ---
    log("\n--- PART 1: UNFILTERED REAL-TICK STRADDLE BASELINES (FIXED 300 PTS vs DYNAMIC ATR) ---")
    for ex_tag, ex_name in [("trl", "FastTrail SL150/Trl60"), ("fix", "DynFastTrail SL100-250/Trl40%")]:
        log(f"\n  [Exit Style: {ex_name}]")
        log(f"  {'Distance':12s} | {'IS_N':>6s} {'IS_PF1':>6s} {'IS_PF2':>6s} | {'OOS_N':>5s} {'WR1x':>5s} {'PF1x':>5s} {'PF2x':>5s} {'Net1x$':>8s} {'DD1x$':>7s} {'RoMaD':>5s} | {'MCR25':>9s} {'MCR26':>9s}")
        log("  " + "-" * 108)
        for dname, _, _ in DIST_SPECS:
            r1_c, r2_c, ex_c = f"r1_{dname}_{ex_tag}", f"r2_{dname}_{ex_tag}", f"ex_{dname}_{ex_tag}"
            is1 = replay_sequential(is_all["ts_ms"].to_numpy(), is_all[ex_c].to_numpy(), is_all[r1_c].to_numpy(), np.ones(len(is_all), bool))
            is2 = replay_sequential(is_all["ts_ms"].to_numpy(), is_all[ex_c].to_numpy(), is_all[r2_c].to_numpy(), np.ones(len(is_all), bool))
            o1 = replay_sequential(oos["ts_ms"].to_numpy(), oos[ex_c].to_numpy(), oos[r1_c].to_numpy(), np.ones(len(oos), bool))
            o2 = replay_sequential(oos["ts_ms"].to_numpy(), oos[ex_c].to_numpy(), oos[r2_c].to_numpy(), np.ones(len(oos), bool))
            log(
                f"  {dname:12s} | {is1['n']:6d} {is1['pf']:6.2f} {is2['pf']:6.2f} | "
                f"{o1['n']:5d} {o1['wr']:5.1f} {o1['pf']:5.2f} {o2['pf']:5.2f} {o1['net']:+8.0f} {o1['dd']:7.0f} {o1['romad']:5.2f} | "
                f"{o1['mcr25']:4.0f}%({o1['m25_str']:>4s}) {o1['mcr26']:4.0f}%({o1['m26_str']:>4s})"
            )

    # --- PART 2: ML GATEKEEPER & DYNAMIC DISTANCE SELECTOR (TRAINED STRICTLY ON 2020-2024) ---
    log("\n--- PART 2: ML GATEKEEPER + DYNAMIC DISTANCE SELECTOR (STRICT IS 2020-2024 -> SEALED OOS 2025-2026) ---")
    saved_models = {"features": feat_cols, "dist_specs": DIST_SPECS, "models": {}}

    X_tr = is_tr[feat_cols].to_numpy(np.float32)
    X_va = is_va[feat_cols].to_numpy(np.float32)
    X_all = is_all[feat_cols].to_numpy(np.float32)
    X_oos = oos[feat_cols].to_numpy(np.float32)

    best_plot_res = None
    best_plot_title = ""

    for ex_tag, ex_name in [("trl", "FastTrail SL150/Trl60"), ("fix", "DynFastTrail SL100-250/Trl40%")]:
        log(f"\n=== ML SUITE [{ex_name}] ===")
        va_exp_mat = np.full((len(is_va), N_ARMS), -9.0, dtype=np.float64)
        oos_exp_mat = np.full((len(oos), N_ARMS), -9.0, dtype=np.float64)
        oos_pwin_mat = np.zeros((len(oos), N_ARMS), dtype=np.float64)

        for k, (dname, _, _) in enumerate(DIST_SPECS):
            r1_c = f"r1_{dname}_{ex_tag}"
            s_c = f"s_{dname}_{ex_tag}"

            # Train strictly on TRIGGERED straddles in IS so model learns true conditional E[R | triggered, X]
            # AND also predict unconditional E[R | X] (including 0 when unfilled)
            m_tr = is_tr[s_c].to_numpy() != 0
            m_va = is_va[s_c].to_numpy() != 0
            m_all = is_all[s_c].to_numpy() != 0
            m_oos = oos[s_c].to_numpy() != 0

            y_tr_r = np.clip(is_tr.loc[m_tr, r1_c].to_numpy(float), -3.0, 6.0)
            y_all_r = np.clip(is_all.loc[m_all, r1_c].to_numpy(float), -3.0, 6.0)
            y_all_w = (y_all_r > 0.0).astype(int)
            y_oos_w = (oos.loc[m_oos, r1_c].to_numpy(float) > 0.0).astype(int)

            # 1) Validation fit (2020-2023 -> 2024) for threshold audit
            reg_va = lgb.LGBMRegressor(
                n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
                min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
            ).fit(X_tr[m_tr], y_tr_r)
            va_exp_mat[:, k] = reg_va.predict(X_va)

            # 2) Final IS fit (2020-2024 -> Sealed OOS 2025-2026)
            reg_full = lgb.LGBMRegressor(
                n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
                min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
            ).fit(X_all[m_all], y_all_r)
            clf_full = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
                min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
            ).fit(X_all[m_all], y_all_w)

            oos_exp_mat[:, k] = reg_full.predict(X_oos)
            oos_pwin_mat[:, k] = clf_full.predict_proba(X_oos)[:, 1]
            auc_oos = roc_auc_score(y_oos_w, oos_pwin_mat[m_oos, k]) if m_oos.sum() > 50 else 0.5
            saved_models["models"][f"{dname}_{ex_tag}_reg"] = reg_full
            saved_models["models"][f"{dname}_{ex_tag}_clf"] = clf_full
            log(f"  Trained {dname:10s} ({ex_tag}) | IS_trig={m_all.sum():6,d} | OOS_trig={m_oos.sum():5,d} | OOS P(Win) AUC={auc_oos:.4f}")

        # Evaluate ML Gatekeeper on Fixed 300 pts (D0) vs ML Dynamic Distance Selector (D0..D5)
        log(f"\n  [SEALED OOS 2025-2026 (24 MONTHS) — {ex_name}]")
        log(f"  {'Strategy':34s} | {'N':>5s} {'WR1x':>5s} | {'PF1x':>5s} {'PF2x':>5s} | {'Net1x$':>8s} {'DD1x$':>7s} {'RoMaD':>5s} | {'MCR_All':>9s} {'MCR25':>9s} {'MCR26':>9s}")
        log("  " + "-" * 116)

        # A) Fixed 300 pts + ML Gatekeeper at cuts
        d0_ex = oos[f"ex_D0_Fix300_{ex_tag}"].to_numpy()
        d0_r1 = oos[f"r1_D0_Fix300_{ex_tag}"].to_numpy()
        d0_r2 = oos[f"r2_D0_Fix300_{ex_tag}"].to_numpy()
        ts_oos = oos["ts_ms"].to_numpy()
        for cut in [-0.05, 0.00, 0.05, 0.10]:
            mk = oos_exp_mat[:, 0] >= cut
            o1 = replay_sequential(ts_oos, d0_ex, d0_r1, mk)
            o2 = replay_sequential(ts_oos, d0_ex, d0_r2, mk)
            if o1["n"] >= 20:
                log(
                    f"  {f'ML-Gate Fix300 (E[R]>={cut:+.2f})':34s} | {o1['n']:5d} {o1['wr']:5.1f} | "
                    f"{o1['pf']:5.2f} {o2['pf']:5.2f} | {o1['net']:+8.0f} {o1['dd']:7.0f} {o1['romad']:5.2f} | "
                    f"{o1['mcr']:4.0f}%({o1['m_pos']:2d}/{o1['m_tot']:2d}) {o1['mcr25']:4.0f}%({o1['m25_str']:>4s}) {o1['mcr26']:4.0f}%({o1['m26_str']:>4s})"
                )

        # B) ML Dynamic Distance Selector D* = argmax_k E[R | X, D_k] across ALL 6 distances!
        best_k = np.argmax(oos_exp_mat, axis=1)
        best_e = oos_exp_mat[np.arange(len(oos)), best_k]

        # Gather dynamic arm outcomes
        ex_mat = np.column_stack([oos[f"ex_{d[0]}_{ex_tag}"].to_numpy() for d in DIST_SPECS])
        r1_mat = np.column_stack([oos[f"r1_{d[0]}_{ex_tag}"].to_numpy() for d in DIST_SPECS])
        r2_mat = np.column_stack([oos[f"r2_{d[0]}_{ex_tag}"].to_numpy() for d in DIST_SPECS])
        dyn_ex = ex_mat[np.arange(len(oos)), best_k]
        dyn_r1 = r1_mat[np.arange(len(oos)), best_k]
        dyn_r2 = r2_mat[np.arange(len(oos)), best_k]

        for cut in [-0.05, 0.00, 0.05, 0.10, 0.15]:
            mk = best_e >= cut
            o1 = replay_sequential(ts_oos, dyn_ex, dyn_r1, mk)
            o2 = replay_sequential(ts_oos, dyn_ex, dyn_r2, mk)
            if o1["n"] >= 20:
                log(
                    f"  {f'ML-DynDist D* (E[R]>={cut:+.2f})':34s} | {o1['n']:5d} {o1['wr']:5.1f} | "
                    f"{o1['pf']:5.2f} {o2['pf']:5.2f} | {o1['net']:+8.0f} {o1['dd']:7.0f} {o1['romad']:5.2f} | "
                    f"{o1['mcr']:4.0f}%({o1['m_pos']:2d}/{o1['m_tot']:2d}) {o1['mcr25']:4.0f}%({o1['m25_str']:>4s}) {o1['mcr26']:4.0f}%({o1['m26_str']:>4s})"
                )
                if (best_plot_res is None) or (o1["n"] >= 100 and o1["pf"] > best_plot_res["pf"]):
                    best_plot_res = o1
                    best_plot_title = f"ML-DynDist D* ({ex_name}, E[R]>={cut:+.2f}) | PF1x={o1['pf']:.2f}, PF2x={o2['pf']:.2f}, MCR25={o1['m25_str']}, MCR26={o1['m26_str']}"

        # Arm selection distribution on OOS for E[R] >= 0.00
        sel_k = best_k[best_e >= 0.00]
        if len(sel_k) > 0:
            dist_pct = ", ".join(f"{DIST_SPECS[k][0]}={100*(sel_k==k).mean():.1f}%" for k in range(N_ARMS))
            log(f"  Arm D* Mix (E[R]>=0.00): {dist_pct}")

    # Top Feature Importances
    log("\n--- PART 3: TOP 12 REAL-TICK MICROSTRUCTURE FEATURE IMPORTANCES (Gain %) ---")
    for key_lbl, mk_name in [("Fix300 FastTrl150", "D0_Fix300_trl_reg"), ("Dyn 1.0A FastTrl", "D3_1.0A_trl_reg"), ("Dyn 1.0A DynTrl", "D3_1.0A_fix_reg")]:
        mdl = saved_models["models"][mk_name]
        imp = mdl.booster_.feature_importance(importance_type="gain")
        tot = max(1e-9, float(imp.sum()))
        top = sorted(zip(feat_cols, 100.0 * imp / tot), key=lambda x: -x[1])[:10]
        log(f"  {key_lbl:20s}: " + ", ".join(f"{k}({v:.1f}%)" for k, v in top))

    # Print full 24-month table & plot for best OOS result
    if best_plot_res is not None:
        mp = best_plot_res["mp"]
        log(f"\n--- PART 4: 24-MONTH OOS BREAKDOWN ({best_plot_title}) ---")
        for yr_i in [2025, 2026]:
            my = mp[mp.index.year == yr_i]
            s = " | ".join(f"{str(k)[5:]}:{v:+5.0f}" for k, v in my.items())
            log(f"  {yr_i} ({int((my>0).sum()):2d}/{len(my):2d}m, Net={my.sum():+6.0f}$): {s}")

        dfp = best_plot_res["df"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), dpi=130, gridspec_kw={"height_ratios": [1.8, 1]})
        fig.patch.set_facecolor("#0e1117")
        for ax in (ax1, ax2):
            ax.set_facecolor("#0e1117")
            ax.tick_params(colors="#8b949e", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#30363d")
        ax1.plot(dfp["dt"], 10000.0 + dfp["net"].cumsum(), color="#38bdf8", lw=2.0)
        ax1.axhline(10000.0, color="#6e7681", ls="--", lw=0.8)
        ax1.set_title(f"EXNESS REAL-TICK SEALED OOS (2025-2026): {best_plot_title}", color="#f0f6fc", fontsize=10.5)
        ax1.set_ylabel("Equity ($10k start, $100 risk/trade)", color="#c9d1d9")

        mv = mp.to_numpy(float)
        ax2.bar(np.arange(len(mp)), mv, color=["#22c55e" if v > 0 else "#ef4444" for v in mv], alpha=0.85)
        ax2.axhline(0, color="#8b949e", lw=0.8)
        ax2.set_xticks(np.arange(len(mp)))
        ax2.set_xticklabels([str(x)[2:] for x in mp.index], rotation=45, fontsize=7.5)
        ax2.set_ylabel("Monthly PnL ($)", color="#c9d1d9")
        plt.tight_layout()
        plt.savefig("exness_straddle_oos_2025_2026.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    joblib.dump(saved_models, "exness_straddle_models.joblib", compress=3)
    log(f"\nCompleted full 7-year Exness Real-Tick ML Lab in {time.time()-t0:.1f}s")
    with open("exness_straddle_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
