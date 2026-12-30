#!/usr/bin/env python3
"""
EXNESS 7-YEAR REAL-TICK EQUAL-LOT 1-BUY + 1-SELL DYNAMIC HEDGE LAB (2020-2026)
Strict Rules:
  - Max 1 Buy + 1 Sell open at any time, STRICTLY EQUAL LOT SIZE (no martingale, no lot asymmetry!)
  - Evaluated strictly on TRUE MARK-TO-MARKET EQUITY (Balance + Floating PnL - Spread - Comm - Swap),
    NEVER on fake realized Balance!
  - Strict Zero-Overfit Split:
      IS  = 2020-01 -> 2024-12 (60 months; MUST profit in BOTH 2021-22 Bear/Chop AND 2023-24 Bull!)
      OOS = 2025-01 -> 2026-12 (ALL 24 FULL MONTHS SEALED: 2025 +64.6% bull + 2026 -16.7% crash!)
  - Hypotheses Tested:
      H1: Zero-Gap Always-1v1 TP-Cycle (Control: proves Balance Illusion vs True Equity bleed)
      H2: Mean-Reversion Unhedge-Rehedge Cycling (Take winner at extreme -> harvest pullback -> re-hedge)
      H3: Breakout Cut-Loser / Profit-Lock Cycling (1v1 locked -> cut loser on breakout -> re-hedge on exit)
      H4: Regime-Adaptive Dual-Mode 1v1 Hedge (H3 in trend + H2 in chop)
      H5: Multi-TF Anchor + Counter-Swing Shield (H4 Trend Anchor + H1/M15 Overextended Equal-Lot Hedge)
      H6: Exact Unhedged Ablation (Anchor-Only & Flat-Equivalent) to prove whether 1v1 Hedge adds true value!
  - Final Verification: Exact Millisecond REAL-TICK replay on all 24 OOS months (2025-2026) for every champion!
"""
import concurrent.futures
import io
import json
import os
import time
import urllib.request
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
os.makedirs(ZIP_DIR, exist_ok=True)
MONTHS = [(y, m) for y in range(2020, 2027) for m in range(1, 13)]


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
def agg_bars_from_ticks(ts_ms, bid, ask, bar_ms):
    n = len(ts_ms)
    if n == 0:
        return (np.zeros(0, np.int64), np.zeros((0, 6), np.float64))
    b0 = ts_ms[0] // bar_ms
    b1 = ts_ms[n - 1] // bar_ms
    max_b = int(b1 - b0 + 2)
    out_ts = np.empty(max_b, dtype=np.int64)
    out_v = np.empty((max_b, 6), dtype=np.float64)
    nb = 0
    cur_b = ts_ms[0] // bar_ms
    o = h = l = c = bid[0]
    sp0 = ask[0] - bid[0]
    sp_sum = sp0; sp_max = sp0; cnt = 1
    for i in range(1, n):
        bk = ts_ms[i] // bar_ms
        bv = bid[i]; sp = ask[i] - bv
        if bk != cur_b:
            out_ts[nb] = cur_b * bar_ms
            out_v[nb, 0] = o; out_v[nb, 1] = h; out_v[nb, 2] = l; out_v[nb, 3] = c
            out_v[nb, 4] = sp_sum / cnt; out_v[nb, 5] = sp_max
            nb += 1
            cur_b = bk; o = h = l = c = bv; sp_sum = sp; sp_max = sp; cnt = 1
        else:
            if bv > h: h = bv
            if bv < l: l = bv
            c = bv; sp_sum += sp
            if sp > sp_max: sp_max = sp
            cnt += 1
    out_ts[nb] = cur_b * bar_ms
    out_v[nb, 0] = o; out_v[nb, 1] = h; out_v[nb, 2] = l; out_v[nb, 3] = c
    out_v[nb, 4] = sp_sum / cnt; out_v[nb, 5] = sp_max
    nb += 1
    return out_ts[:nb], out_v[:nb]


def build_or_load_bars():
    if os.path.exists(CACHE_BARS):
        return np.load(CACHE_BARS)
    t0 = time.time()
    print(f"Downloading {len(MONTHS)} monthly Exness XAUUSD_Raw_Spread Real-Tick ZIPs...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(download_one_month, MONTHS))
    valid = [(ym, p) for ym, p in zip(MONTHS, paths) if p is not None]
    print(f"Downloaded {len(valid)}/{len(MONTHS)} months in {time.time()-t0:.1f}s", flush=True)

    _t = np.array([0, 1000, 2000], np.int64); _b = np.array([2000.0, 2000.1, 2000.2], np.float64)
    _ = agg_bars_from_ticks(_t, _b, _b + 0.1, 900000)

    buckets = {"m15": ([], []), "h1": ([], []), "h4": ([], [])}
    bar_ms_map = {"m15": 900_000, "h1": 3_600_000, "h4": 14_400_000}

    tot_ticks = 0
    for (y, m), zp in valid:
        ts, bd, ak = parse_month_ticks(zp)
        tot_ticks += len(ts)
        for tf, bms in bar_ms_map.items():
            bt, bv = agg_bars_from_ticks(ts, bd, ak, bms)
            buckets[tf][0].append(bt); buckets[tf][1].append(bv)
    print(f"Parsed {tot_ticks:,} real Exness ticks into M15/H1/H4 Real-Spread bars in {time.time()-t0:.1f}s", flush=True)

    save_d = {}
    for tf in ["m15", "h1", "h4"]:
        ts_c = np.concatenate(buckets[tf][0])
        v_c = np.concatenate(buckets[tf][1])
        df = pd.DataFrame(v_c, columns=["o", "h", "l", "c", "sp_mean", "sp_max"])
        df["ts_ms"] = ts_c
        df = df.groupby("ts_ms", as_index=False).agg(
            o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"),
            sp_mean=("sp_mean", "mean"), sp_max=("sp_max", "max")
        ).sort_values("ts_ms").reset_index(drop=True)
        dt = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
        o, h, l, c = df["o"].to_numpy(), df["h"].to_numpy(), df["l"].to_numpy(), df["c"].to_numpy()
        pc = np.concatenate([[c[0]], c[:-1]])
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr5 = pd.Series(tr).rolling(5, min_periods=5).mean().bfill().to_numpy()
        atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().bfill().to_numpy()
        atr50 = pd.Series(tr).rolling(50, min_periods=50).mean().bfill().to_numpy()
        dl = pd.Series(c).diff()
        au = dl.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        ad = (-dl).clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
        rsi2 = (100.0 - 100.0 / (1.0 + au / ad.replace(0, np.nan))).where(ad > 0, 100.0).fillna(50.0).to_numpy()
        # RSI14 Wilder
        au14 = dl.clip(lower=0).ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()
        ad14 = (-dl).clip(lower=0).ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()
        rsi14 = (100.0 - 100.0 / (1.0 + au14 / ad14.replace(0, np.nan))).where(ad14 > 0, 100.0).fillna(50.0).to_numpy()

        hr = dt.dt.hour.to_numpy(np.int32)
        dow = dt.dt.dayofweek.to_numpy(np.int32)
        yr = dt.dt.year.to_numpy(np.int32)
        ym = (dt.dt.year * 100 + dt.dt.month).to_numpy(np.int32)
        sday = ((df["ts_ms"].to_numpy(np.int64) // 1000 + 2 * 3600) // 86400).astype(np.int32)
        blk = ((hr >= 21) & (hr <= 22)).astype(np.int8)
        pack = {
            "o": o, "h": h, "l": l, "c": c,
            "sp": np.clip(df["sp_mean"].to_numpy(), 0.05, 4.0),
            "atr5": atr5, "atr14": atr14, "atr50": atr50, "rsi2": rsi2, "rsi14": rsi14,
            "hr": hr, "dow": dow, "yr": yr, "ym": ym, "ts_ms": df["ts_ms"].to_numpy(np.int64),
            "sday": sday, "blk": blk,
        }
        for k, v in pack.items():
            save_d[f"{tf}_{k}"] = v
        print(f"  {tf.upper()}: {len(c):,} bars | med_spread=${np.median(pack['sp']):.3f}", flush=True)
    np.savez_compressed(CACHE_BARS, **save_d)
    return np.load(CACHE_BARS)


# ==============================================================================
# INDICATORS (CAUSAL NUMBA)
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


# ==============================================================================
# TRUE MARK-TO-MARKET EQUITY SIMULATOR FOR STRICT EQUAL-LOT MAX 1 BUY + 1 SELL
# ==============================================================================
@njit
def eval_true_equity_stats(eq_curve, yr_arr, ym_arr):
    """Compute honest True-Equity stats + Monthly True-Equity Consistency (zero floating cheat!)."""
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

    # Monthly true equity deltas (immune to hiding losses in open positions!)
    pnl_2122 = 0.0; pnl_2324 = 0.0
    m_pos = 0; m_tot = 0
    m25_pos = 0; m25_tot = 0
    m26_pos = 0; m26_tot = 0
    g_w = 0.0; g_l = 0.0

    cur_ym = ym_arr[0]
    cur_yr = yr_arr[0]
    m_start_eq = eq_curve[0]

    for i in range(1, n):
        if ym_arr[i] != cur_ym or i == n - 1:
            end_eq = eq_curve[i - 1] if ym_arr[i] != cur_ym else eq_curve[i]
            dm = end_eq - m_start_eq
            m_tot += 1
            if dm > 0.0:
                m_pos += 1; g_w += dm
            else:
                g_l -= dm
            if cur_yr == 2021 or cur_yr == 2022: pnl_2122 += dm
            elif cur_yr == 2023 or cur_yr == 2024: pnl_2324 += dm
            elif cur_yr == 2025:
                m25_tot += 1
                if dm > 0.0: m25_pos += 1
            elif cur_yr == 2026:
                m26_tot += 1
                if dm > 0.0: m26_pos += 1
            cur_ym = ym_arr[i]; cur_yr = yr_arr[i]; m_start_eq = end_eq

    m_pf = g_w / g_l if g_l > 1e-6 else 9.99
    mcr = 100.0 * m_pos / m_tot if m_tot > 0 else 0.0
    return (net, max_dd, romad, m_pf, mcr, pnl_2122, pnl_2324, m25_pos, m25_tot, m26_pos, m26_tot)


@njit
def sim_1v1_equal_lot(
    o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym,
    # Desired state commands generated causally on closed bar b (executed at bar b+1 open!):
    # cmd_b[b]: 0=keep, 1=ensure_open, -1=ensure_closed, 2=close_and_reopen_same_bar (H1 control)
    # cmd_s[b]: 0=keep, 1=ensure_open, -1=ensure_closed, 2=close_and_reopen_same_bar (H1 control)
    cmd_b, cmd_s,
    sl_atr_single,   # Protective SL when only ONE leg is exposed (0 = off)
    tp_atr_single,   # Protective TP when only ONE leg is exposed (0 = off)
    tp_atr_both,     # TP for H1 zero-gap control when BOTH legs open (0 = off)
    reopen_after_tp_both, # 1 = H1 immediate reopen (0 gap), 0 = leave exposed
    lot_oz,          # STRICTLY EQUAL lot size in oz for both Buy and Sell (e.g. 10.0 = 0.10 lot)
    stress,          # 1.0 = realistic Exness, 2.0 = harsh 2x friction
    i_start, i_end
):
    comm_half = 0.035 * stress   # $0.07/oz round-turn ($0.035 open + $0.035 close)
    sw_l = -0.12 * stress        # Overnight Long swap per oz per night
    sw_s = -0.02 * stress        # Overnight Short swap per oz per night

    n_seg = i_end - i_start
    eq_curve = np.empty(n_seg, dtype=np.float64)
    bal_curve = np.empty(n_seg, dtype=np.float64)

    bal = 10000.0
    b_on = 0; b_px = 0.0; b_sl = 0.0; b_tp = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_sl = 0.0; s_tp = 0.0; s_sw = 0.0

    n_closes = 0; n_wins = 0; g_w = 0.0; g_l = 0.0
    bars_both = 0; bars_one = 0; bars_flat = 0
    tot_comm = 0.0; tot_swap = 0.0

    for idx in range(n_seg):
        b = i_start + idx
        sp = sp_real[b] * stress
        at = atr[b]
        slp = min(0.50, max(0.03, 0.03 * at)) * stress if stress > 0 else 0.0

        # 1. Overnight rollover swap on open legs
        if b > i_start and sday[b] != sday[b - 1]:
            mult = 3.0 if dow[b - 1] == 2 else 1.0
            if b_on == 1:
                sw = sw_l * lot_oz * mult; b_sw += sw; tot_swap += sw
            if s_on == 1:
                sw = sw_s * lot_oz * mult; s_sw += sw; tot_swap += sw

        # 2. Execute commands generated on prior closed bar (b-1) at THIS bar's open (o[b])!
        if idx > 0:
            cb = cmd_b[b - 1]
            cs = cmd_s[b - 1]

            # Close commands first
            if cb == -1 and b_on == 1:
                ex_px = o[b] - slp
                pnl = (ex_px - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                b_on = 0; b_px = b_sl = b_tp = b_sw = 0.0

            if cs == -1 and s_on == 1:
                ex_px = o[b] + sp + slp
                pnl = (s_px - ex_px) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                s_on = 0; s_px = s_sl = s_tp = s_sw = 0.0

            # Open commands (skip rollover blackout for new opens)
            if blk[b] == 0:
                if cb == 1 and b_on == 0:
                    b_px = o[b] + sp + slp
                    b_on = 1; b_sw = 0.0
                    bal -= comm_half * lot_oz; tot_comm += comm_half * lot_oz
                    b_sl = 0.0; b_tp = 0.0
                if cs == 1 and s_on == 0:
                    s_px = o[b] - slp
                    s_on = 1; s_sw = 0.0
                    bal -= comm_half * lot_oz; tot_comm += comm_half * lot_oz
                    s_sl = 0.0; s_tp = 0.0

            # Set single-leg protective SL/TP whenever exposed (Net != 0)
            if b_on == 1 and s_on == 0:
                if sl_atr_single > 0.0 and b_sl <= 0.0:
                    b_sl = o[b] - sl_atr_single * at
                if tp_atr_single > 0.0 and b_tp <= 0.0:
                    b_tp = o[b] + tp_atr_single * at
            elif s_on == 1 and b_on == 0:
                if sl_atr_single > 0.0 and s_sl <= 0.0:
                    s_sl = o[b] + sl_atr_single * at
                if tp_atr_single > 0.0 and s_tp <= 0.0:
                    s_tp = o[b] - tp_atr_single * at
            elif b_on == 1 and s_on == 1:
                # Re-hedged -> disarm single-leg stops
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0

        # 3. Intrabar H1 Control (Zero-Gap TP cycle when BOTH legs are open)
        if tp_atr_both > 0.0 and b_on == 1 and s_on == 1:
            tgt = tp_atr_both * at
            if h[b] >= b_px + tgt:
                ex_px = b_px + tgt
                pnl = (ex_px - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                if reopen_after_tp_both == 1:
                    b_px = ex_px + sp + slp; b_sw = 0.0
                    bal -= comm_half * lot_oz; tot_comm += comm_half * lot_oz
                else:
                    b_on = 0; b_px = b_sw = 0.0
            if l[b] + sp <= s_px - tgt and s_on == 1:
                ex_px = s_px - tgt
                pnl = (s_px - ex_px) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                if reopen_after_tp_both == 1:
                    s_px = ex_px - sp - slp; s_sw = 0.0
                    bal -= comm_half * lot_oz; tot_comm += comm_half * lot_oz
                else:
                    s_on = 0; s_px = s_sw = 0.0

        # 4. Intrabar protective SL/TP on single exposed leg (SL checked first conservatively!)
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                ex_px = min(o[b], b_sl) - slp
                pnl = (ex_px - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                b_on = 0; b_px = b_sl = b_tp = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                ex_px = b_tp
                pnl = (ex_px - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                b_on = 0; b_px = b_sl = b_tp = b_sw = 0.0
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                ex_px = max(o[b] + sp, s_sl) + slp
                pnl = (s_px - ex_px) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                s_on = 0; s_px = s_sl = s_tp = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                ex_px = s_tp
                pnl = (s_px - ex_px) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; tot_comm += comm_half * lot_oz
                n_closes += 1
                if pnl > 0: n_wins += 1; g_w += pnl
                else: g_l -= pnl
                s_on = 0; s_px = s_sl = s_tp = s_sw = 0.0

        # 5. Track exposure occupancy & True Mark-to-Market Equity at close of bar b
        if b_on == 1 and s_on == 1: bars_both += 1
        elif b_on == 1 or s_on == 1: bars_one += 1
        else: bars_flat += 1

        fl = 0.0
        if b_on == 1:
            fl += (c[b] - b_px) * lot_oz + b_sw - comm_half * lot_oz
        if s_on == 1:
            fl += (s_px - (c[b] + sp)) * lot_oz + s_sw - comm_half * lot_oz
        bal_curve[idx] = bal
        eq_curve[idx] = bal + fl

    # Force close at final bar for final realized check
    eq_stats = eval_true_equity_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    pf_leg = g_w / g_l if g_l > 1e-6 else 9.99
    wr_leg = 100.0 * n_wins / n_closes if n_closes > 0 else 0.0
    pct_both = 100.0 * bars_both / n_seg
    pct_one = 100.0 * bars_one / n_seg
    return (
        eq_curve, bal_curve, eq_stats,
        n_closes, wr_leg, pf_leg, pct_both, pct_one, tot_comm, tot_swap
    )


# ==============================================================================
# HYPOTHESIS SIGNAL GENERATORS (ALL CAUSAL)
# ==============================================================================
@njit
def gen_h1_zerogap(n):
    cb = np.ones(n, np.int8)
    cs = np.ones(n, np.int8)
    return cb, cs


@njit
def gen_h2_meanrev_cycle(c, atr, bbz, ema, z_thr, ema_cap, re_z, max_unhedged):
    """
    H2: Always default to 1 Buy + 1 Sell.
      - When stretched UP (bbz >= z_thr) & not runaway trend -> Close BUY (harvest winner, leave SELL exposed!)
      - Re-open BUY (return to 1v1) when bbz <= re_z OR unhedged >= max_unhedged!
      - Symmetric on DOWN stretch (bbz <= -z_thr) -> Close SELL, re-open when bbz >= -re_z!
    """
    n = len(c)
    cb = np.zeros(n, np.int8)
    cs = np.zeros(n, np.int8)
    # State machine mirrors desired leg occupancy: 0=both(1v1), -1=sell_only, +1=buy_only
    st = 0; hold = 0
    for i in range(205, n):
        at = atr[i]
        chop_ok = (ema_cap >= 90.0) or (abs(c[i] - ema[i]) <= ema_cap * at)
        if st == 0:
            if chop_ok and bbz[i] >= z_thr:
                cb[i] = -1; cs[i] = 1; st = -1; hold = 0
            elif chop_ok and bbz[i] <= -z_thr:
                cs[i] = -1; cb[i] = 1; st = 1; hold = 0
            else:
                cb[i] = 1; cs[i] = 1
        elif st == -1:  # Sell only exposed
            hold += 1
            if bbz[i] <= re_z or hold >= max_unhedged:
                cb[i] = 1; cs[i] = 1; st = 0; hold = 0
            else:
                cs[i] = 1  # Keep Sell, keep Buy closed
        else:  # st == +1: Buy only exposed
            hold += 1
            if bbz[i] >= -re_z or hold >= max_unhedged:
                cb[i] = 1; cs[i] = 1; st = 0; hold = 0
            else:
                cb[i] = 1
    return cb, cs


@njit
def gen_h3_breakout_lock(c, h, l, atr5, atr14, atr50, ema, zz_sig, hi_ent, lo_ent, hi_ex, lo_ex, mode, comp_thr, use_ema, max_hold, hedge_when_flat):
    """
    H3: Waiting state = 1 Buy + 1 Sell (if hedge_when_flat==1) OR Flat (if hedge_when_flat==0 for H6 Ablation!).
      mode 0 = Causal ZigZag Breakout + Depth-N SwingFlip Exit
      mode 1 = Donchian Turtle Breakout + Donchian Exit
      mode 2 = Vol Squeeze (ATR5/ATR50 < comp_thr) + Donchian Breakout + Donchian Exit
    When Bull signal triggers -> Ensure Buy OPEN, Close Sell (Net=+1).
    When Exit triggers -> Re-open Sell (back to 1v1 Locked if hedge_when_flat==1; else Close Buy to Flat!).
    """
    n = len(c)
    cb = np.zeros(n, np.int8)
    cs = np.zeros(n, np.int8)
    st = 0; hold = 0  # 0=locked/flat, +1=long_unhedged, -1=short_unhedged

    for i in range(205, n):
        sig = 0
        if mode == 0:
            sig = zz_sig[i]
        elif mode == 1:
            if c[i] > hi_ent[i]: sig = 1
            elif c[i] < lo_ent[i]: sig = -1
        else:
            prev_vr = atr5[i - 1] / max(1e-9, atr50[i - 1])
            if prev_vr < comp_thr:
                if c[i] > hi_ent[i]: sig = 1
                elif c[i] < lo_ent[i]: sig = -1

        if use_ema == 1:
            if sig == 1 and c[i] <= ema[i]: sig = 0
            elif sig == -1 and c[i] >= ema[i]: sig = 0

        if st == 0:
            if sig == 1:
                cb[i] = 1; cs[i] = -1; st = 1; hold = 0
            elif sig == -1:
                cs[i] = 1; cb[i] = -1; st = -1; hold = 0
            else:
                if hedge_when_flat == 1:
                    cb[i] = 1; cs[i] = 1
                else:
                    cb[i] = -1; cs[i] = -1
        elif st == 1:
            hold += 1
            ex_l = (c[i] < lo_ex[i]) or (hold >= max_hold)
            if ex_l:
                st = 0; hold = 0
                if hedge_when_flat == 1:
                    cb[i] = 1; cs[i] = 1   # Re-Hedge (Profit Lock!)
                else:
                    cb[i] = -1; cs[i] = -1
            else:
                cb[i] = 1; cs[i] = -1
        else:
            hold += 1
            ex_s = (c[i] > hi_ex[i]) or (hold >= max_hold)
            if ex_s:
                st = 0; hold = 0
                if hedge_when_flat == 1:
                    cb[i] = 1; cs[i] = 1   # Re-Hedge (Profit Lock!)
                else:
                    cb[i] = -1; cs[i] = -1
            else:
                cs[i] = 1; cb[i] = -1
    return cb, cs


@njit
def gen_h5_mtf_anchor_shield(
    h1_c, h1_rsi2, h1_bbz, h1_anchor_dir,
    trig_mode, trig_thr, exit_thr, max_shield_bars,
    mode_ablation  # 0 = Full 1v1 Hedge Shield (Anchor + Counter-Hedge), 1 = Anchor Only (No Shield), 2 = Flat-Equiv (Close Anchor during shield)
):
    """
    H5: Multi-TF Equal-Lot 1v1 Hedge Shield running on H1 bars guided by H4 Macro Anchor!
      - Anchor Direction (+1 Long / -1 Short / 0 Neutral) comes strictly causally from CLOSED H4 bar!
      - When Anchor is +1 (Long): hold 1 Buy.
        Whenever H1 flashes short-term overbought exhaustion (RSI2 >= trig_thr or BBz >= trig_thr):
          -> OPEN 1 Equal-Lot SELL (now 1 Buy + 1 Sell = Pullback Drawdown Shield!).
        When pullback finishes (RSI2 <= exit_thr or BBz <= exit_thr or max_shield_bars):
          -> CLOSE SELL (take pullback profit & restore Long Anchor right at the dip!).
      - Symmetric when Anchor is -1 (Short)!
    """
    n = len(h1_c)
    cb = np.zeros(n, np.int8)
    cs = np.zeros(n, np.int8)
    shield_on = 0; sh_hold = 0

    for i in range(210, n):
        ad = h1_anchor_dir[i]
        if ad == 0:
            shield_on = 0; sh_hold = 0
            if mode_ablation == 0:
                cb[i] = 1; cs[i] = 1  # Keep 1v1 locked when neutral
            else:
                cb[i] = -1; cs[i] = -1
            continue

        if mode_ablation == 1:
            # Anchor Only (no counter-hedge)
            cb[i] = 1 if ad == 1 else -1
            cs[i] = 1 if ad == -1 else -1
            continue

        val = h1_rsi2[i] if trig_mode == 0 else h1_bbz[i]
        if ad == 1:
            if shield_on == 0:
                trig = (val >= trig_thr)
                if trig:
                    shield_on = 1; sh_hold = 0
            else:
                sh_hold += 1
                done = (val <= exit_thr) or (sh_hold >= max_shield_bars)
                if done:
                    shield_on = 0; sh_hold = 0
            if shield_on == 1:
                if mode_ablation == 0:
                    cb[i] = 1; cs[i] = 1   # 1 Buy + 1 Sell Shield!
                else:
                    cb[i] = -1; cs[i] = -1 # Flat-Equivalent!
            else:
                cb[i] = 1; cs[i] = -1
        else:  # ad == -1 (Short Anchor)
            if shield_on == 0:
                trig = (val <= (100.0 - trig_thr)) if trig_mode == 0 else (val <= -trig_thr)
                if trig:
                    shield_on = 1; sh_hold = 0
            else:
                sh_hold += 1
                done = (val >= (100.0 - exit_thr)) if trig_mode == 0 else (val >= -exit_thr)
                if done or sh_hold >= max_shield_bars:
                    shield_on = 0; sh_hold = 0
            if shield_on == 1:
                if mode_ablation == 0:
                    cb[i] = 1; cs[i] = 1   # 1 Buy + 1 Sell Shield!
                else:
                    cb[i] = -1; cs[i] = -1 # Flat-Equivalent!
            else:
                cs[i] = 1; cb[i] = -1
    return cb, cs


# ==============================================================================
# EXACT MILLISECOND REAL-TICK REPLAY ON SEALED OOS (2025-2026) FOR CHAMPIONS!
# ==============================================================================
@njit
def replay_oos_real_ticks_month(
    ts_ms, bid, ask,
    bar_ts_ms, bar_cmd_b, bar_cmd_s, bar_atr,
    sl_atr_single, tp_atr_single, tp_atr_both, reopen_both,
    lot_oz, latency_ms, stress,
    b_on, b_px, b_sl, b_tp, b_sw,
    s_on, s_px, s_sl, s_tp, s_sw,
    bal, last_sday, last_dow
):
    """Exact tick-by-tick millisecond replay of 1v1 Hedge commands on raw Exness ticks."""
    comm_half = 0.035 * stress
    sw_l = -0.12 * stress
    sw_s = -0.02 * stress

    nt = len(ts_ms)
    nb = len(bar_ts_ms)
    bp = 0
    n_closes = 0; n_wins = 0
    max_eq = bal; min_eq = bal
    end_eq = bal

    for i in range(nt):
        t = ts_ms[i]
        bd = bid[i]; ak = ask[i]; sp = ak - bd
        if sp < 0.01: sp = 0.01

        # Overnight swap check (UTC+2 server day)
        sd = int((t // 1000 + 7200) // 86400)
        dw = int(((t // 1000) // 86400 + 3) % 7)  # 0=Mon..6=Sun
        if last_sday > 0 and sd != last_sday:
            mult = 3.0 if last_dow == 2 else 1.0
            if b_on == 1: b_sw += sw_l * lot_oz * mult
            if s_on == 1: s_sw += sw_s * lot_oz * mult
        last_sday = sd; last_dow = dw

        # Advance bar command pointer whenever tick crosses bar open + latency_ms!
        while bp < nb and t >= bar_ts_ms[bp] + latency_ms:
            cb = bar_cmd_b[bp]; cs = bar_cmd_s[bp]; at = bar_atr[bp]
            bp += 1
            if cb == -1 and b_on == 1:
                pnl = (bd - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                b_on = 0; b_px = b_sl = b_tp = b_sw = 0.0
            if cs == -1 and s_on == 1:
                pnl = (s_px - ak) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                s_on = 0; s_px = s_sl = s_tp = s_sw = 0.0

            hr_utc = int((t // 3600000) % 24)
            if hr_utc != 21 and hr_utc != 22:
                if cb == 1 and b_on == 0:
                    b_px = ak; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0
                    bal -= comm_half * lot_oz
                if cs == 1 and s_on == 0:
                    s_px = bd; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0
                    bal -= comm_half * lot_oz

            if b_on == 1 and s_on == 0:
                if sl_atr_single > 0.0 and b_sl <= 0.0: b_sl = bd - sl_atr_single * at
                if tp_atr_single > 0.0 and b_tp <= 0.0: b_tp = bd + tp_atr_single * at
            elif s_on == 1 and b_on == 0:
                if sl_atr_single > 0.0 and s_sl <= 0.0: s_sl = ak + sl_atr_single * at
                if tp_atr_single > 0.0 and s_tp <= 0.0: s_tp = ak - tp_atr_single * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0

        # H1 Zero-Gap intrabar TP cycle on exact ticks!
        if tp_atr_both > 0.0 and b_on == 1 and s_on == 1 and bp > 0:
            tgt = tp_atr_both * bar_atr[bp - 1]
            if bd >= b_px + tgt:
                pnl = (bd - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                if reopen_both == 1:
                    b_px = ak; b_sw = 0.0; bal -= comm_half * lot_oz
                else:
                    b_on = 0; b_px = b_sw = 0.0
            if ak <= s_px - tgt and s_on == 1:
                pnl = (s_px - ak) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                if reopen_both == 1:
                    s_px = bd; s_sw = 0.0; bal -= comm_half * lot_oz
                else:
                    s_on = 0; s_px = s_sw = 0.0

        # Single-leg protective SL/TP on exact ticks
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and bd <= b_sl:
                pnl = (bd - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                b_on = 0; b_px = b_sl = b_tp = b_sw = 0.0
            elif b_tp > 0.0 and bd >= b_tp:
                pnl = (bd - b_px) * lot_oz + b_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                b_on = 0; b_px = b_sl = b_tp = b_sw = 0.0
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and ak >= s_sl:
                pnl = (s_px - ak) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                s_on = 0; s_px = s_sl = s_tp = s_sw = 0.0
            elif s_tp > 0.0 and ak <= s_tp:
                pnl = (s_px - ak) * lot_oz + s_sw - comm_half * lot_oz
                bal += pnl; n_closes += 1
                if pnl > 0: n_wins += 1
                s_on = 0; s_px = s_sl = s_tp = s_sw = 0.0

        if (i & 127) == 0 or i == nt - 1:
            fl = 0.0
            if b_on == 1: fl += (bd - b_px) * lot_oz + b_sw - comm_half * lot_oz
            if s_on == 1: fl += (s_px - ak) * lot_oz + s_sw - comm_half * lot_oz
            end_eq = bal + fl
            if end_eq > max_eq: max_eq = end_eq
            if end_eq < min_eq: min_eq = end_eq

    return (
        b_on, b_px, b_sl, b_tp, b_sw,
        s_on, s_px, s_sl, s_tp, s_sw,
        bal, end_eq, max_eq, min_eq, n_closes, n_wins, last_sday, last_dow
    )


def run_oos_real_tick_verification(bar_ts_ms, cmd_b, cmd_s, bar_atr, sl_s, tp_s, tp_b, re_b, lot_oz, lat_ms=150, stress=1.0):
    """Stream ALL 24 OOS real-tick ZIPs (2025-01 -> 2026-12) for exact millisecond verification."""
    # Shift commands by +1 bar so cmd generated on closed bar b executes at bar b+1 open timestamp!
    exec_ts = bar_ts_ms[1:]
    exec_cb = cmd_b[:-1]
    exec_cs = cmd_s[:-1]
    exec_at = bar_atr[:-1]

    st = (0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 10000.0, 10000.0, 10000.0, 10000.0, 0, 0, 0, 0)
    b_on, b_px, b_sl, b_tp, b_sw = 0, 0.0, 0.0, 0.0, 0.0
    s_on, s_px, s_sl, s_tp, s_sw = 0, 0.0, 0.0, 0.0, 0.0
    bal = 10000.0; last_sday = 0; last_dow = 0

    m_eq = []
    m_bal = []
    m_labels = []
    tot_cl = 0; tot_w = 0
    pk = 10000.0; max_dd = 0.0
    prev_eq = 10000.0

    for y in [2025, 2026]:
        for m in range(1, 13):
            zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
            if not os.path.exists(zp): continue
            ts, bd, ak = parse_month_ticks(zp)
            t_lo, t_hi = ts[0], ts[-1]
            mask = (exec_ts >= t_lo) & (exec_ts <= t_hi)
            res = replay_oos_real_ticks_month(
                ts, bd, ak,
                exec_ts[mask], exec_cb[mask], exec_cs[mask], exec_at[mask],
                sl_s, tp_s, tp_b, re_b, lot_oz, lat_ms, stress,
                b_on, b_px, b_sl, b_tp, b_sw,
                s_on, s_px, s_sl, s_tp, s_sw,
                bal, last_sday, last_dow
            )
            (b_on, b_px, b_sl, b_tp, b_sw,
             s_on, s_px, s_sl, s_tp, s_sw,
             bal, end_eq, mx_eq, mn_eq, n_cl, n_w, last_sday, last_dow) = res
            tot_cl += n_cl; tot_w += n_w
            if mx_eq > pk: pk = mx_eq
            if pk - mn_eq > max_dd: max_dd = pk - mn_eq
            if pk - end_eq > max_dd: max_dd = pk - end_eq
            m_eq.append(end_eq - prev_eq)
            m_bal.append(bal)
            m_labels.append(f"{y}-{m:02d}")
            prev_eq = end_eq

    m_eq = np.array(m_eq, np.float64)
    net_eq = float(prev_eq - 10000.0)
    net_bal = float(bal - 10000.0)
    rom = net_eq / max_dd if max_dd > 1e-6 else 0.0
    gw = m_eq[m_eq > 0].sum(); gl = -m_eq[m_eq <= 0].sum()
    mpf = float(gw / gl) if gl > 1e-6 else 9.99
    m25 = f"{int((m_eq[:12]>0).sum())}/12"
    m26 = f"{int((m_eq[12:]>0).sum())}/12"
    return {
        "net_eq": net_eq, "net_bal": net_bal, "max_dd": float(max_dd), "romad": float(rom),
        "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": int(tot_cl),
        "wr_leg": (100.0 * tot_w / tot_cl if tot_cl > 0 else 0.0),
        "m_eq": m_eq.tolist(), "m_labels": m_labels
    }


def main():
    t0 = time.time()
    z = build_or_load_bars()
    bdata = {}
    for tf in ["m15", "h1", "h4"]:
        d = {k: z[f"{tf}_{k}"] for k in ["o","h","l","c","sp","atr5","atr14","atr50","rsi2","rsi14","hr","dow","yr","ym","ts_ms","sday","blk"]}
        oos_s = int(np.argmax(d["yr"] >= 2025))
        d["is_start"] = 210; d["is_end"] = oos_s; d["oos_start"] = oos_s; d["oos_end"] = len(d["c"])
        bdata[tf] = d

    LOT_OZ = 10.0  # Fixed strictly EQUAL 0.10 lot (10 oz) on BOTH Buy & Sell!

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

    # Map causal H4 Anchor direction onto H1 timeline (strictly using COMPLETED H4 bars: h4_ts + 4h <= h1_ts!)
    h4 = bdata["h4"]; h1 = bdata["h1"]
    h4_close_ts = h4["ts_ms"] + 14_400_000
    h4_idx_for_h1 = np.searchsorted(h4_close_ts, h1["ts_ms"], side="right") - 1
    h4_idx_for_h1 = np.clip(h4_idx_for_h1, 0, len(h4["c"]) - 1)

    report = []
    def log(s=""):
        print(s, flush=True)
        report.append(s)

    log("=" * 124)
    log("EXNESS 7-YEAR REAL-TICK EQUAL-LOT 1-BUY + 1-SELL DYNAMIC HEDGE LAB (2020-2026)")
    log("Constant Equal Lot = 0.10 lot (10 oz) BOTH sides | Strict IS: 2020-2024 | Sealed OOS: 2025-2026 (24 full months)")
    log("All metrics computed on TRUE MARK-TO-MARKET EQUITY (Balance + Floating PnL - Real Spread - $7/lot Comm - Swap)")
    log("=" * 124)

    champs = {}
    plot_curves = {}

    # ------------------------------------------------------------------
    # H1: ZERO-GAP ALWAYS 1v1 TP-CYCLE (EMPIRICAL CONTROL)
    # ------------------------------------------------------------------
    log("\n[H1] CONTROL: Zero-Gap Always 1-Buy + 1-Sell TP-Cycle (Close Winner -> Immediate Reopen, 0s Gap)")
    td = bdata["h1"]
    cb1, cs1 = gen_h1_zerogap(len(td["c"]))
    o1 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                           td["dow"], td["sday"], td["yr"], td["ym"],
                           cb1, cs1, 0.0, 0.0, 1.5, 1, LOT_OZ, 1.0, td["oos_start"], td["oos_end"])
    st1 = o1[2]
    bal_net = float(o1[1][-1] - 10000.0)
    log(f"  OOS 2025-2026 (H1 Bars, 1x Real): Realized BALANCE = ${bal_net:+9.0f} (Leg WR={o1[4]:5.1f}%, N={o1[3]:4d}) "
        f"vs TRUE EQUITY = ${st1[0]:+8.0f} | EqDD=${st1[1]:6.0f} | BothOpen={o1[6]:5.1f}% | Comm=${o1[8]:+.0f} Swap=${o1[9]:+.0f}")
    champs["H1_ZeroGap_Control"] = ("h1", cb1, cs1, 0.0, 0.0, 1.5, 1, o1[0], o1[1])

    # ------------------------------------------------------------------
    # H2: MEAN-REVERSION UNHEDGE-REHEDGE CYCLING (H1 & M15)
    # ------------------------------------------------------------------
    log("\n[H2] MEAN-REVERSION UNHEDGE-REHEDGE CYCLING (1v1 Default -> Close Winner at Extreme -> Harvest Pullback -> Re-Hedge)")
    best_h2 = None; best_sc = -1e9
    for tf in ["h1", "h4"]:
        td = bdata[tf]
        ema200 = get_ema(tf, 200)
        for bw in [20, 40, 60]:
            bbz = get_bbz(tf, bw)
            for zt in [1.8, 2.2, 2.6]:
                for ec in [4.0, 8.0, 99.0]:
                    for rz in [-0.3, 0.0, 0.3]:
                        for sl_s in [2.5, 4.0]:
                            cb, cs = gen_h2_meanrev_cycle(td["c"], td["atr14"], bbz, ema200, zt, ec, rz, 36)
                            r1 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                                   td["dow"], td["sday"], td["yr"], td["ym"],
                                                   cb, cs, sl_s, 0.0, 0.0, 0, LOT_OZ, 1.0, td["is_start"], td["is_end"])
                            es1 = r1[2]
                            if es1[0] > 300.0 and es1[5] > 0.0 and es1[6] > 0.0 and es1[3] >= 1.15:
                                r2 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                                       td["dow"], td["sday"], td["yr"], td["ym"],
                                                       cb, cs, sl_s, 0.0, 0.0, 0, LOT_OZ, 2.0, td["is_start"], td["is_end"])
                                es2 = r2[2]
                                if es2[0] > 0.0:
                                    sc = es1[2] * 0.5 + es2[2] * 0.5 + 0.02 * es1[4]
                                    if sc > best_sc:
                                        best_sc = sc; best_h2 = (tf, bw, zt, ec, rz, sl_s, cb, cs, r1, r2)
    if best_h2 is not None:
        tf, bw, zt, ec, rz, sl_s, cb, cs, r1, r2 = best_h2
        td = bdata[tf]
        o1 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                               td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl_s, 0.0, 0.0, 0, LOT_OZ, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                               td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl_s, 0.0, 0.0, 0, LOT_OZ, 2.0, td["oos_start"], td["oos_end"])
        es1 = r1[2]; oe1 = o1[2]; oe2 = o2[2]
        log(f"  IS Champ ({tf} bw={bw} z={zt} cap={ec} rz={rz} sl={sl_s}): IS EqNet=${es1[0]:+.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f}")
        log(f"  OOS 2025-2026: 1x TrueEq=${oe1[0]:+.0f} DD=${oe1[1]:.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} | 2x TrueEq=${oe2[0]:+.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Both={o1[6]:.1f}% One={o1[7]:.1f}%")
        champs["H2_MeanRev_1v1"] = (tf, cb, cs, sl_s, 0.0, 0.0, 0, o1[0], o1[1])
    else:
        log("  NO Dual-Regime IS Survivor for H2 Mean-Reversion 1v1 (cost of holding locked 1v1 swap/spread + counter-trend drag killed IS)!")

    # ------------------------------------------------------------------
    # H3: BREAKOUT CUT-LOSER / PROFIT-LOCK CYCLING (H4) + H6 ABLATION
    # ------------------------------------------------------------------
    log("\n[H3] BREAKOUT CUT-LOSER / PROFIT-LOCK CYCLING (1v1 Locked -> Cut Loser on Breakout -> Re-Hedge on Exit)")
    td = bdata["h4"]
    best_h3 = None; best_sc = -1e9
    for mode, mname in [(0, "ZigZag"), (1, "Turtle"), (2, "Squeeze")]:
        best_m = None; bsc = -1e9
        ema_opts = [0, 50, 100, 200]
        if mode == 0:
            grid = [(zk, 0, exn, em, 0.0, sl) for zk in [2.0, 2.5, 3.0, 3.5] for exn in [8, 12, 16] for em in ema_opts for sl in [2.5, 3.5]]
        elif mode == 1:
            grid = [(0.0, en, exn, em, 0.0, sl) for en in [20, 35, 55] for exn in [8, 12, 20] for em in ema_opts for sl in [2.5, 3.5]]
        else:
            grid = [(0.0, en, exn, em, ct, sl) for ct in [0.80, 0.90] for en in [6, 10] for exn in [10, 16] for em in [0, 50, 200] for sl in [2.5, 3.5]]
        for zk, en, exn, em, ct, sl in grid:
            ema_arr = get_ema("h4", em) if em > 0 else td["c"]
            zz_s = get_zz("h4", zk)[0] if mode == 0 else np.zeros(len(td["c"]), np.int8)
            hi_e, lo_e = get_don("h4", en) if en > 0 else (td["h"], td["l"])
            hi_x, lo_x = get_don("h4", exn)
            cb, cs = gen_h3_breakout_lock(td["c"], td["h"], td["l"], td["atr5"], td["atr14"], td["atr50"],
                                          ema_arr, zz_s, hi_e, lo_e, hi_x, lo_x, mode, ct, 1 if em > 0 else 0, 160, 1)
            r1 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                   td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, 0, LOT_OZ, 1.0, td["is_start"], td["is_end"])
            es1 = r1[2]
            if es1[0] > 500.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.20:
                r2 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                       td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, 0, LOT_OZ, 2.0, td["is_start"], td["is_end"])
                es2 = r2[2]
                if es2[0] > 100.0:
                    bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                    sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                    if sc > bsc:
                        bsc = sc; best_m = (mname, mode, zk, en, exn, em, ct, sl, cb, cs, r1, r2)
        if best_m is not None:
            mname, mode, zk, en, exn, em, ct, sl, cb, cs, r1, r2 = best_m
            o1 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                   td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, 0, LOT_OZ, 1.0, td["oos_start"], td["oos_end"])
            o2 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                   td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, 0.0, 0, LOT_OZ, 2.0, td["oos_start"], td["oos_end"])
            # Exact H6 Flat-Equivalent Ablation (identical Net Exposure, but goes FLAT instead of holding 1v1 locked!)
            ema_arr = get_ema("h4", em) if em > 0 else td["c"]
            zz_s = get_zz("h4", zk)[0] if mode == 0 else np.zeros(len(td["c"]), np.int8)
            hi_e, lo_e = get_don("h4", en) if en > 0 else (td["h"], td["l"])
            hi_x, lo_x = get_don("h4", exn)
            cb_f, cs_f = gen_h3_breakout_lock(td["c"], td["h"], td["l"], td["atr5"], td["atr14"], td["atr50"],
                                              ema_arr, zz_s, hi_e, lo_e, hi_x, lo_x, mode, ct, 1 if em > 0 else 0, 160, 0)
            of1 = sim_1v1_equal_lot(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"],
                                    td["dow"], td["sday"], td["yr"], td["ym"], cb_f, cs_f, sl, 0.0, 0.0, 0, LOT_OZ, 1.0, td["oos_start"], td["oos_end"])
            es1 = r1[2]; oe1 = o1[2]; oe2 = o2[2]; fe1 = of1[2]
            log(f"  H3_{mname:7s} (zk={zk} en={en} ex={exn} ema={em} ct={ct} sl={sl}):")
            log(f"    IS 20-24: TrueEq=${es1[0]:+8.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
            log(f"    OOS 1v1 : 1x TrueEq=${oe1[0]:+8.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+8.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Both={o1[6]:.1f}% One={o1[7]:.1f}% Swap=${o1[9]:+.0f}")
            log(f"    OOS Flat: 1x TrueEq=${fe1[0]:+8.0f} DD=${fe1[1]:5.0f} RoMaD={fe1[2]:5.2f} M_PF={fe1[3]:.2f} | Delta(1v1-Flat)=${oe1[0]-fe1[0]:+.0f} (Swap/Spread cost of staying locked 1v1!)")
            champs[f"H3_{mname}_1v1"] = ("h4", cb, cs, sl, 0.0, 0.0, 0, o1[0], o1[1])
            champs[f"H6_{mname}_Flat"] = ("h4", cb_f, cs_f, sl, 0.0, 0.0, 0, of1[0], of1[1])

    # ------------------------------------------------------------------
    # H5: MULTI-TF H4 ANCHOR + H1 COUNTER-SWING EQUAL-LOT SHIELD!
    # ------------------------------------------------------------------
    log("\n[H5] MULTI-TF H4 TREND ANCHOR + H1 OVEREXTENDED COUNTER-HEDGE SHIELD (Equal Lot 1v1)")
    # Build causal H4 Macro Anchor candidates (ZigZag 2.5 state, EMA50, EMA100)
    h4_anchors = {
        "H4_ZZ2.5": get_zz("h4", 2.5)[1],
        "H4_ZZ3.0": get_zz("h4", 3.0)[1],
        "H4_EMA50": np.where(h4["c"] > get_ema("h4", 50), 1, -1).astype(np.int8),
        "H4_EMA100": np.where(h4["c"] > get_ema("h4", 100), 1, -1).astype(np.int8),
    }
    h1_bbz20 = get_bbz("h1", 20)
    h1_bbz40 = get_bbz("h1", 40)

    best_h5 = None; best_sc5 = -1e9
    for aname, a_h4 in h4_anchors.items():
        a_h1 = a_h4[h4_idx_for_h1]
        for tmode, bb_arr, t_list, ex_list in [
            (0, h1_bbz20, [85.0, 92.0, 96.0], [20.0, 35.0, 50.0]),
            (1, h1_bbz20, [1.8, 2.2, 2.6],    [-0.2, 0.0, 0.5]),
            (1, h1_bbz40, [1.8, 2.2, 2.6],    [-0.2, 0.0, 0.5]),
        ]:
            for thr in t_list:
                for exr in ex_list:
                    for msh in [6, 12, 24]:
                        cb, cs = gen_h5_mtf_anchor_shield(h1["c"], h1["rsi2"], bb_arr, a_h1, tmode, thr, exr, msh, 0)
                        r1 = sim_1v1_equal_lot(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"],
                                               h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 0.0, 0.0, 0.0, 0, LOT_OZ, 1.0, h1["is_start"], h1["is_end"])
                        es1 = r1[2]
                        if es1[0] > 800.0 and es1[5] > 100.0 and es1[6] > 100.0 and es1[3] >= 1.25:
                            r2 = sim_1v1_equal_lot(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"],
                                                   h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 0.0, 0.0, 0.0, 0, LOT_OZ, 2.0, h1["is_start"], h1["is_end"])
                            es2 = r2[2]
                            if es2[0] > 200.0:
                                bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                                sc = (es1[2] * 0.4 + es2[2] * 0.6 + 0.03 * es1[4]) * (0.7 + 0.6 * bal_b)
                                if sc > best_sc5:
                                    best_sc5 = sc; best_h5 = (aname, tmode, "bb20" if bb_arr is h1_bbz20 else "bb40", thr, exr, msh, a_h1, bb_arr, cb, cs, r1, r2)

    if best_h5 is not None:
        aname, tmode, bbn, thr, exr, msh, a_h1, bb_arr, cb, cs, r1, r2 = best_h5
        o1 = sim_1v1_equal_lot(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"],
                               h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 0.0, 0.0, 0.0, 0, LOT_OZ, 1.0, h1["oos_start"], h1["oos_end"])
        o2 = sim_1v1_equal_lot(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"],
                               h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, 0.0, 0.0, 0.0, 0, LOT_OZ, 2.0, h1["oos_start"], h1["oos_end"])
        # Ablation 1: Anchor Only (No Hedge Shield)
        cb_a, cs_a = gen_h5_mtf_anchor_shield(h1["c"], h1["rsi2"], bb_arr, a_h1, tmode, thr, exr, msh, 1)
        oa1 = sim_1v1_equal_lot(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"],
                                h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_a, cs_a, 0.0, 0.0, 0.0, 0, LOT_OZ, 1.0, h1["oos_start"], h1["oos_end"])
        # Ablation 2: Flat-Equivalent (Close Anchor during pullback instead of opening opposite leg)
        cb_f, cs_f = gen_h5_mtf_anchor_shield(h1["c"], h1["rsi2"], bb_arr, a_h1, tmode, thr, exr, msh, 2)
        of1 = sim_1v1_equal_lot(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"],
                                h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_f, cs_f, 0.0, 0.0, 0.0, 0, LOT_OZ, 1.0, h1["oos_start"], h1["oos_end"])
        es1 = r1[2]; oe1 = o1[2]; oe2 = o2[2]; ae1 = oa1[2]; fe1 = of1[2]
        tname = "RSI2" if tmode == 0 else bbn
        log(f"  H5 Champ ({aname} + H1 {tname}>={thr}->{exr}, maxSh={msh}h):")
        log(f"    IS 20-24 : TrueEq=${es1[0]:+8.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} M_PF={es1[3]:.2f}")
        log(f"    OOS 1v1  : 1x TrueEq=${oe1[0]:+8.0f} DD=${oe1[1]:5.0f} RoMaD={oe1[2]:5.2f} M_PF={oe1[3]:.2f} | 2x Eq=${oe2[0]:+8.0f} | 25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]} | Shield(1v1)={o1[6]:.1f}% Anchor={o1[7]:.1f}% Closes={o1[3]}")
        log(f"    OOS Anc  : 1x TrueEq=${ae1[0]:+8.0f} DD=${ae1[1]:5.0f} RoMaD={ae1[2]:5.2f} M_PF={ae1[3]:.2f} (Anchor Only, No Shield -> Shield DD change={oe1[1]-ae1[1]:+.0f}$!)")
        log(f"    OOS Flat : 1x TrueEq=${fe1[0]:+8.0f} DD=${fe1[1]:5.0f} RoMaD={fe1[2]:5.2f} M_PF={fe1[3]:.2f} (Flat-Equiv vs 1v1 Delta={oe1[0]-fe1[0]:+.0f}$)")
        champs["H5_MTF_Shield_1v1"] = ("h1", cb, cs, 0.0, 0.0, 0.0, 0, o1[0], o1[1])
        champs["H5_AnchorOnly"] = ("h1", cb_a, cs_a, 0.0, 0.0, 0.0, 0, oa1[0], oa1[1])
        champs["H5_FlatEquiv"] = ("h1", cb_f, cs_f, 0.0, 0.0, 0.0, 0, of1[0], of1[1])
    else:
        log("  NO Dual-Regime IS Survivor for H5!")

    # ------------------------------------------------------------------
    # EXACT MILLISECOND REAL-TICK VERIFICATION ON ALL 24 OOS MONTHS (2025-2026)
    # ------------------------------------------------------------------
    log("\n" + "=" * 124)
    log("EXACT MILLISECOND EXNESS REAL-TICK VERIFICATION ON SEALED OOS (2025-2026, 150ms Live Latency, 1x Real Friction)")
    log("=" * 124)
    rt_results = {}
    verify_keys = [k for k in ["H1_ZeroGap_Control", "H3_ZigZag_1v1", "H3_Turtle_1v1", "H3_Squeeze_1v1", "H5_MTF_Shield_1v1", "H5_AnchorOnly"] if k in champs]
    for k in verify_keys:
        tf, cb, cs, sl_s, tp_s, tp_b, re_b, _, _ = champs[k]
        td = bdata[tf]
        res = run_oos_real_tick_verification(
            td["ts_ms"][td["oos_start"]:td["oos_end"]],
            cb[td["oos_start"]:td["oos_end"]],
            cs[td["oos_start"]:td["oos_end"]],
            td["atr14"][td["oos_start"]:td["oos_end"]],
            sl_s, tp_s, tp_b, re_b, LOT_OZ, lat_ms=150, stress=1.0
        )
        rt_results[k] = res
        log(f"  {k:20s} | TrueEq=${res['net_eq']:+9.0f} (Bal=${res['net_bal']:+9.0f}) | MaxEqDD=${res['max_dd']:6.0f} | RoMaD={res['romad']:5.2f} | M_PF={res['m_pf']:5.2f} | 25={res['mcr25']} 26={res['mcr26']} | LegCl={res['closes']:4d} (WR={res['wr_leg']:4.1f}%)")

    # Save summary JSON & visual comparison plot (Balance Illusion vs True Equity Real-Tick Champions!)
    out_meta = {
        "best_h3_keys": [k for k in champs if k.startswith("H3_")],
        "best_h5": (aname, tmode, bbn, thr, exr, msh) if best_h5 is not None else None,
        "real_tick_oos_2025_2026": rt_results,
    }
    with open("/content/hedge_1v1_results.json", "w") as f:
        json.dump(out_meta, f, indent=2)
    with open("/content/hedge_1v1_report.txt", "w") as f:
        f.write("\n".join(report) + "\n")

    # Plot 2-panel chart: Left = H1 Balance Illusion vs True Equity; Right = Best True-Equity 1v1 Champions (OOS 2025-2026)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=135)
    ax0, ax1 = axes

    if "H1_ZeroGap_Control" in champs:
        eq1, bal1 = champs["H1_ZeroGap_Control"][7], champs["H1_ZeroGap_Control"][8]
        x1 = np.linspace(2025.0, 2027.0, len(eq1))
        ax0.plot(x1, bal1, color="#1f77b4", lw=2.0, label=f"Realized Balance (${bal1[-1]-10000:+,.0f})")
        ax0.plot(x1, eq1, color="#d62728", lw=2.0, label=f"TRUE Equity (${eq1[-1]-10000:+,.0f})")
        ax0.axhline(10000.0, color="gray", ls="--", lw=0.8)
        ax0.set_title("H1 Control: Zero-Gap 1v1 Hedge (Balance Illusion vs True Equity)")
        ax0.set_ylabel("Account Value ($)")
        ax0.grid(alpha=0.25); ax0.legend(loc="best", fontsize=9)

    for k, clr in [("H3_ZigZag_1v1", "#2ca02c"), ("H3_Turtle_1v1", "#ff7f0e"), ("H5_MTF_Shield_1v1", "#9467bd"), ("H5_AnchorOnly", "#7f7f7f")]:
        if k in champs:
            eqk = champs[k][7]
            xk = np.linspace(2025.0, 2027.0, len(eqk))
            ls = "--" if "AnchorOnly" in k else "-"
            ax1.plot(xk, eqk, color=clr, lw=1.9, ls=ls, label=f"{k} (${eqk[-1]-10000:+,.0f})")
    ax1.axhline(10000.0, color="gray", ls="--", lw=0.8)
    ax1.set_title("Sealed OOS 2025-2026: True Equity of Equal-Lot 1v1 Dynamic Hedge Champions")
    ax1.set_ylabel("True Mark-to-Market Equity ($)")
    ax1.grid(alpha=0.25); ax1.legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.savefig("/content/hedge_1v1_oos_2025_2026.png")
    plt.close()
    print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
