#!/usr/bin/env python3
"""
ROUND 9: CLEAN 3-PILLAR MULTI-TF SHARED-ACCOUNT PORTFOLIO (E1:H4-R3C + E2:H4-R7A + E3:H1-KeltSlope)
         + 27-NEIGHBOR PLATEAU AUDIT ON E3 + PORTFOLIO RISK BUDGET (NET CAP / DD THROTTLE)
         + PILLAR-4 SUPERTREND-FLIP 1v1 + FULL 7-YEAR (2020-2026, ALL 84 MONTHS) AUDIT!
Runs on cached `/content/exness_hedge_bars_2020_2026.npz` + `/content/exness_zips/` (312M real ticks)!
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
    lp = os.path.join(ZIP_DIR, fn)
    if os.path.exists(lp) and os.path.getsize(lp) > 50_000: return lp
    url = f"https://ticks.ex2archive.com/ticks/XAUUSD_Raw_Spread/{y:04d}/{m:02d}/{fn}"
    for att in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r: raw = r.read()
            tmp = lp + ".tmp"
            with open(tmp, "wb") as f: f.write(raw)
            os.replace(tmp, lp)
            return lp
        except Exception:
            if att == 3: return None
            time.sleep(2 * (att + 1))
    return None


@njit
def agg_bars_from_ticks(ts_ms, bid, ask, bar_ms):
    n = len(ts_ms)
    if n == 0: return (np.zeros(0, np.int64), np.zeros((0, 6), np.float64))
    b0 = ts_ms[0] // bar_ms; b1 = ts_ms[n - 1] // bar_ms
    max_b = int(b1 - b0 + 2)
    out_ts = np.empty(max_b, np.int64); out_v = np.empty((max_b, 6), np.float64)
    nb = 0; cur_b = ts_ms[0] // bar_ms
    o = h = l = c = bid[0]; sp0 = ask[0] - bid[0]; sp_sum = sp0; sp_max = sp0; cnt = 1
    for i in range(1, n):
        bk = ts_ms[i] // bar_ms; bv = bid[i]; sp = ask[i] - bv
        if bk != cur_b:
            out_ts[nb] = cur_b * bar_ms
            out_v[nb, 0] = o; out_v[nb, 1] = h; out_v[nb, 2] = l; out_v[nb, 3] = c
            out_v[nb, 4] = sp_sum / cnt; out_v[nb, 5] = sp_max
            nb += 1; cur_b = bk; o = h = l = c = bv; sp_sum = sp; sp_max = sp; cnt = 1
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


def ensure_cache_ready():
    if os.path.exists(CACHE_BARS) and len(os.listdir(ZIP_DIR)) >= 84:
        return
    t0 = time.time()
    print(f"Bootstrapping 84 Exness Real-Tick months on fresh VM...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(download_one_month, MONTHS))
    valid = [p for p in paths if p is not None]
    print(f"Downloaded {len(valid)}/84 ZIPs in {time.time()-t0:.1f}s", flush=True)
    if os.path.exists(CACHE_BARS): return
    _t = np.array([0, 1000, 2000], np.int64); _b = np.array([2000.0, 2000.1, 2000.2], np.float64)
    _ = agg_bars_from_ticks(_t, _b, _b + 0.1, 900000)

    def proc_one(zp):
        ts, bd, ak = parse_month_ticks(zp)
        return {tf: agg_bars_from_ticks(ts, bd, ak, bms) for tf, bms in [("m15", 900_000), ("h1", 3_600_000), ("h4", 14_400_000)]}

    buckets = {"m15": ([], []), "h1": ([], []), "h4": ([], [])}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(proc_one, valid):
            for tf in ["m15", "h1", "h4"]:
                buckets[tf][0].append(res[tf][0]); buckets[tf][1].append(res[tf][1])

    save_d = {}
    for tf in ["m15", "h1", "h4"]:
        ts_c = np.concatenate(buckets[tf][0]); v_c = np.concatenate(buckets[tf][1])
        df = pd.DataFrame(v_c, columns=["o", "h", "l", "c", "sp_mean", "sp_max"])
        df["ts_ms"] = ts_c
        df = df.groupby("ts_ms", as_index=False).agg(o=("o","first"), h=("h","max"), l=("l","min"), c=("c","last"), sp_mean=("sp_mean","mean"), sp_max=("sp_max","max")).sort_values("ts_ms").reset_index(drop=True)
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
        au14 = dl.clip(lower=0).ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()
        ad14 = (-dl).clip(lower=0).ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()
        rsi14 = (100.0 - 100.0 / (1.0 + au14 / ad14.replace(0, np.nan))).where(ad14 > 0, 100.0).fillna(50.0).to_numpy()
        hr = dt.dt.hour.to_numpy(np.int32); dow = dt.dt.dayofweek.to_numpy(np.int32)
        yr = dt.dt.year.to_numpy(np.int32); ym = (dt.dt.year * 100 + dt.dt.month).to_numpy(np.int32)
        sday = ((df["ts_ms"].to_numpy(np.int64) // 1000 + 7200) // 86400).astype(np.int32)
        blk = ((hr >= 21) & (hr <= 22)).astype(np.int8)
        for k, v in [("o",o),("h",h),("l",l),("c",c),("sp",np.clip(df["sp_mean"].to_numpy(),0.05,4.0)),
                     ("atr5",atr5),("atr14",atr14),("atr50",atr50),("rsi2",rsi2),("rsi14",rsi14),
                     ("hr",hr),("dow",dow),("yr",yr),("ym",ym),("ts_ms",df["ts_ms"].to_numpy(np.int64)),("sday",sday),("blk",blk)]:
            save_d[f"{tf}_{k}"] = v
    np.savez_compressed(CACHE_BARS, **save_d)
    print(f"Parallel Polars+Numba bootstrap complete in {time.time()-t0:.1f}s!", flush=True)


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
        if i == 0:
            up_b[i] = ub; dn_b[i] = lb; st_dir[i] = 1
        else:
            up_b[i] = ub if (ub < up_b[i - 1] or c[i - 1] > up_b[i - 1]) else up_b[i - 1]
            dn_b[i] = lb if (lb > dn_b[i - 1] or c[i - 1] < dn_b[i - 1]) else dn_b[i - 1]
            if st_dir[i - 1] == 1:
                st_dir[i] = -1 if c[i] < dn_b[i] else 1
            else:
                st_dir[i] = 1 if c[i] > up_b[i] else -1
    return st_dir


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
def monthly_deltas_with_ym(eq_curve, ym_arr):
    n = len(eq_curve); cnt = 1
    for i in range(1, n):
        if ym_arr[i] != ym_arr[i - 1]: cnt += 1
    vals = np.empty(cnt, np.float64); yms = np.empty(cnt, np.int32)
    k = 0; cur_ym = ym_arr[0]; ms = eq_curve[0]
    for i in range(1, n):
        if ym_arr[i] != cur_ym:
            vals[k] = eq_curve[i - 1] - ms; yms[k] = cur_ym; k += 1
            cur_ym = ym_arr[i]; ms = eq_curve[i - 1]
    vals[k] = eq_curve[n - 1] - ms; yms[k] = cur_ym
    return yms, vals


@njit
def sim_volsized_1v1(
    o, h, l, c, atr, sp_real, blk, dow, sday, yr, ym,
    cmd_b, cmd_s, sl_atr_single, tp_atr_single,
    risk_usd, risk_atr_den, swap_mult, stress, i_start, i_end
):
    comm_half = 0.035 * stress; sw_l = -0.12 * stress * swap_mult; sw_s = -0.02 * stress * swap_mult
    n_seg = i_end - i_start
    eq_curve = np.empty(n_seg, dtype=np.float64)
    bal = 10000.0; cycle_oz = 1.0
    b_on = 0; b_px = 0.0; b_oz = 0.0; b_sl = 0.0; b_tp = 0.0; b_sw = 0.0
    s_on = 0; s_px = 0.0; s_oz = 0.0; s_sl = 0.0; s_tp = 0.0; s_sw = 0.0
    n_cl = 0; n_w = 0

    for idx in range(n_seg):
        b = i_start + idx; sp = sp_real[b] * stress; at = atr[b]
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
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_sw = 0.0
            if (cs == -1 or cs == 2) and s_on == 1:
                pnl = (s_px - (o[b] + sp + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_sw = 0.0
            if b_on == 0 and s_on == 0 and at > 1e-6:
                cycle_oz = max(1.0, min(50.0, np.floor(risk_usd / (max(0.5, risk_atr_den) * at))))
            elif b_on == 1 and s_on == 0: cycle_oz = b_oz
            elif s_on == 1 and b_on == 0: cycle_oz = s_oz
            if blk[b] == 0:
                if (cb == 1 or cb == 2) and b_on == 0:
                    b_px = o[b] + sp + slp; b_oz = cycle_oz; b_on = 1; b_sw = 0.0; b_sl = 0.0; b_tp = 0.0
                    bal -= comm_half * b_oz
                if (cs == 1 or cs == 2) and s_on == 0:
                    s_px = o[b] - slp; s_oz = cycle_oz; s_on = 1; s_sw = 0.0; s_sl = 0.0; s_tp = 0.0
                    bal -= comm_half * s_oz
            if b_on == 1 and s_on == 0:
                if sl_atr_single > 0.0 and b_sl <= 0.0: b_sl = o[b] - sl_atr_single * at
                if tp_atr_single > 0.0 and b_tp <= 0.0: b_tp = o[b] + tp_atr_single * at
            elif s_on == 1 and b_on == 0:
                if sl_atr_single > 0.0 and s_sl <= 0.0: s_sl = o[b] + sl_atr_single * at
                if tp_atr_single > 0.0 and s_tp <= 0.0: s_tp = o[b] - tp_atr_single * at
            elif b_on == 1 and s_on == 1:
                b_sl = 0.0; b_tp = 0.0; s_sl = 0.0; s_tp = 0.0
        if b_on == 1 and s_on == 0:
            if b_sl > 0.0 and l[b] <= b_sl:
                pnl = (min(o[b], b_sl) - slp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_sw = 0.0
            elif b_tp > 0.0 and h[b] >= b_tp:
                pnl = (b_tp - b_px) * b_oz + b_sw - comm_half * b_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                b_on = 0; b_px = b_oz = b_sl = b_tp = b_sw = 0.0
        elif s_on == 1 and b_on == 0:
            if s_sl > 0.0 and h[b] + sp >= s_sl:
                pnl = (s_px - (max(o[b] + sp, s_sl) + slp)) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_sw = 0.0
            elif s_tp > 0.0 and l[b] + sp <= s_tp:
                pnl = (s_px - s_tp) * s_oz + s_sw - comm_half * s_oz
                bal += pnl; n_cl += 1
                if pnl > 0: n_w += 1
                s_on = 0; s_px = s_oz = s_sl = s_tp = s_sw = 0.0
        fl = 0.0
        if b_on == 1: fl += (c[b] - b_px) * b_oz + b_sw - comm_half * b_oz
        if s_on == 1: fl += (s_px - (c[b] + sp)) * s_oz + s_sw - comm_half * s_oz
        eq_curve[idx] = bal + fl
    st = eval_eq_stats(eq_curve, yr[i_start:i_end], ym[i_start:i_end])
    return (eq_curve, st, n_cl, 100.0 * n_w / max(1, n_cl))


# ==============================================================================
# 3-PILLAR + PILLAR-4 GENERATORS
# ==============================================================================
@njit
def gen_e1_r3c(c, atr5, atr50, ema50, zz25, lo8, hi12, lo12, idle_clean):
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
def gen_e2_r7a(c, vr, hi8, lo8, ema100, sp, atr, idle_clean):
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


@njit
def gen_e3_keltslope(c, atr, ema_fast, ema_slow, slope_k, band_m, max_hold, idle_clean):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0; prev_idle = 1
    for i in range(210, n):
        at = max(1e-6, atr[i])
        slp = (ema_fast[i] - ema_fast[i - 5]) / at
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
        if bs == 1 and ss == 1: cb[i] = 1; cs[i] = 1; prev_idle = 0
        elif bs == 1: cb[i] = 1; cs[i] = -1; prev_idle = 0
        elif ss == 1: cb[i] = -1; cs[i] = 1; prev_idle = 0
        else:
            if idle_clean == 0: cb[i] = -1; cs[i] = -1
            else: cb[i] = 2 if prev_idle == 0 else 1; cs[i] = 2 if prev_idle == 0 else 1
            prev_idle = 1
    return cb, cs


@njit
def gen_r9_supertrend(c, st_dir, ema, use_ema, max_hold):
    n = len(c); cb = np.zeros(n, np.int8); cs = np.zeros(n, np.int8)
    bs = 0; bh = 0; ss = 0; sh = 0
    for i in range(210, n):
        flip_up = (st_dir[i] == 1) and (st_dir[i - 1] == -1)
        flip_dn = (st_dir[i] == -1) and (st_dir[i - 1] == 1)
        if bs == 0:
            if flip_up and (use_ema == 0 or c[i] > ema[i]): bs = 1; bh = 0
        else:
            bh += 1
            if st_dir[i] == -1 or bh >= max_hold: bs = 0; bh = 0
        if ss == 0:
            if flip_dn and (use_ema == 0 or c[i] < ema[i]): ss = 1; sh = 0
        else:
            sh += 1
            if st_dir[i] == 1 or sh >= max_hold: ss = 0; sh = 0
        cb[i] = 1 if bs == 1 else -1
        cs[i] = 1 if ss == 1 else -1
    return cb, cs


# ==============================================================================
# TRUE SHARED-ACCOUNT MILLISECOND REAL-TICK SIMULATOR WITH RISK BUDGET & EXPOSURE CAP!
# ==============================================================================
@njit
def replay_shared_account_month_ticks(
    ts_ms, bid, ask,
    e_ts, e_cb, e_cs, e_at, e_nb,
    e_sl, e_tp, e_rden,
    risk_pct, fixed_risk_usd,
    max_same_dir_net,  # 0 = unlimited | 2 = max 2 net same-direction engines open simultaneously!
    dd_throttle_pct,   # 0 = off | 6.0 = halve new trade risk when live equity DD > 6%!
    swap_mult, lat_ms, stress,
    b_on, b_px, b_oz, b_sl, b_tp, b_sw,
    s_on, s_px, s_oz, s_sl, s_tp, s_sw,
    cyc_oz, bal, eq_pk_in, last_sday, last_dow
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
    cur_eq = bal + fl0; end_eq = cur_eq
    mx_eq = cur_eq; mn_eq = cur_eq
    eq_pk = max(eq_pk_in, cur_eq)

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

                # Compute current net directional count across all K engines
                net_long_cnt = 0; net_short_cnt = 0
                for j in range(K):
                    if b_on[j] == 1 and s_on[j] == 0: net_long_cnt += 1
                    elif s_on[j] == 1 and b_on[j] == 0: net_short_cnt += 1

                if b_on[k] == 0 and s_on[k] == 0 and at > 1e-6:
                    r_usd = (cur_eq * risk_pct) if risk_pct > 0.0 else fixed_risk_usd
                    if dd_throttle_pct > 0.0 and eq_pk > 0.0:
                        if 100.0 * (eq_pk - cur_eq) / eq_pk >= dd_throttle_pct:
                            r_usd *= 0.5
                    cyc_oz[k] = max(1.0, min(100.0, np.floor(r_usd / (max(0.5, e_rden[k]) * at))))
                elif b_on[k] == 1 and s_on[k] == 0: cyc_oz[k] = b_oz[k]
                elif s_on[k] == 1 and b_on[k] == 0: cyc_oz[k] = s_oz[k]

                if hr_utc != 21 and hr_utc != 22:
                    want_b = (cb == 1 or cb == 2) and b_on[k] == 0
                    want_s = (cs == 1 or cs == 2) and s_on[k] == 0
                    # Exposure cap applies ONLY to unhedged directional entries (NOT 1v1 locked pairs!)
                    if max_same_dir_net > 0 and (want_b != want_s):
                        if want_b and s_on[k] == 0 and net_long_cnt >= max_same_dir_net: want_b = False
                        if want_s and b_on[k] == 0 and net_short_cnt >= max_same_dir_net: want_s = False
                    if want_b:
                        b_px[k] = ak; b_oz[k] = cyc_oz[k]; b_on[k] = 1; b_sw[k] = 0.0; b_sl[k] = 0.0; b_tp[k] = 0.0
                        bal -= comm_half * b_oz[k]
                    if want_s:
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

        if (i & 255) == 0 or i == nt - 1:
            fl = 0.0; tot_b = 0.0; tot_s = 0.0; sim_p = 0
            for k in range(K):
                if b_on[k] == 1: fl += (bd - b_px[k]) * b_oz[k] + b_sw[k] - comm_half * b_oz[k]; tot_b += b_oz[k]; sim_p += 1
                if s_on[k] == 1: fl += (s_px[k] - ak) * s_oz[k] + s_sw[k] - comm_half * s_oz[k]; tot_s += s_oz[k]; sim_p += 1
            cur_eq = bal + fl; end_eq = cur_eq
            if cur_eq > mx_eq: mx_eq = cur_eq
            if cur_eq < mn_eq: mn_eq = cur_eq
            if cur_eq > eq_pk: eq_pk = cur_eq
            if sim_p > max_sim_pos: max_sim_pos = sim_p
            fm = cur_eq - (abs(tot_b - tot_s) * bd) / 200.0
            if fm < min_fm: min_fm = fm

    return (bal, eq_pk, last_sday, last_dow, end_eq, mx_eq, mn_eq, n_cl, n_w, min_fm, max_sim_pos)


def main():
    t0 = time.time()
    ensure_cache_ready()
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
    log("ROUND 9: CLEAN 3-PILLAR MULTI-TF SHARED-ACCOUNT PORTFOLIO (E1+E2+E3) + E3 PLATEAU + RISK BUDGET + 7-YEAR AUDIT")
    log("=" * 128)

    # 1. Build E1, E2, E3 (Natural & Always1v1)
    h4_em50 = calc_ema(h4["c"], 50); h4_em100 = calc_ema(h4["c"], 100)
    h4_zz25 = calc_zz(h4["h"], h4["l"], h4["atr14"], 2.5)
    h4_hi8, h4_lo8 = calc_don(h4["h"], h4["l"], 8)
    h4_hi12, h4_lo12 = calc_don(h4["h"], h4["l"], 12)
    h4_vr = h4["atr5"] / np.maximum(1e-9, h4["atr50"])

    h1_em20 = calc_ema(h1["c"], 20); h1_em200 = calc_ema(h1["c"], 200)

    cb_e1, cs_e1 = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12, 0)
    cb_e1_a, cs_e1_a = gen_e1_r3c(h4["c"], h4["atr5"], h4["atr50"], h4_em50, h4_zz25, h4_lo8, h4_hi12, h4_lo12, 1)
    cb_e2, cs_e2 = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 0)
    cb_e2_a, cs_e2_a = gen_e2_r7a(h4["c"], h4_vr, h4_hi8, h4_lo8, h4_em100, h4["sp"], h4["atr14"], 1)
    cb_e3, cs_e3 = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100, 0)
    cb_e3_a, cs_e3_a = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, 0.8, 1.5, 100, 1)

    # ------------------------------------------------------------------
    # 2. 27-NEIGHBOR PARAMETER PLATEAU AUDIT ON E3_KeltSlope (H1)
    # ------------------------------------------------------------------
    log("\n[R9_A] 27-NEIGHBOR PARAMETER PLATEAU AUDIT ON PILLAR-3 `E3_KeltSlope` (H1 slope x band x SL)")
    is_ok = 0; oos_ok = 0; oos_eqs = []
    for sk in [0.6, 0.8, 1.0]:
        for bm in [1.2, 1.5, 1.8]:
            for slv in [2.5, 3.0, 3.5]:
                cb, cs = gen_e3_keltslope(h1["c"], h1["atr14"], h1_em20, h1_em200, sk, bm, 100, 0)
                ri = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, slv, 0.0, RISK_USD, slv, 1.0, 1.0, h1["is_start"], h1["is_end"])[1]
                ro = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb, cs, slv, 0.0, RISK_USD, slv, 1.0, 1.0, h1["oos_start"], h1["oos_end"])[1]
                if ri[0] > 0 and ri[5] > 0 and ri[6] > 0: is_ok += 1
                if ro[0] > 0: oos_ok += 1
                oos_eqs.append(ro[0])
    log(f"  E3_KeltSlope (H1) 27-Neighbor Plateau: IS Dual-Regime Pass={is_ok}/27 ({100*is_ok/27:.0f}%) | OOS Profitable={oos_ok}/27 ({100*oos_ok/27:.0f}%) | OOS Eq: min=${min(oos_eqs):+.0f} med=${np.median(oos_eqs):+.0f} max=${max(oos_eqs):+.0f}")

    # ------------------------------------------------------------------
    # 3. PILLAR-4 CANDIDATE: SUPERTREND-FLIP 1v1 (H4 & H1)
    # ------------------------------------------------------------------
    log("\n[R9_D] PILLAR-4 CANDIDATE: SUPERTREND-FLIP 1v1 (H4 & H1)")
    best_st = None; sc_st = -1e9
    for tf in ["h4", "h1"]:
        td = bdata[tf]
        ems = {0: td["c"], 100: calc_ema(td["c"], 100), 200: calc_ema(td["c"], 200)}
        for mult in [2.5, 3.5, 4.5]:
            st_d = calc_supertrend(td["h"], td["l"], td["c"], td["atr14"], mult)
            for emk in [0, 100, 200]:
                cb, cs = gen_r9_supertrend(td["c"], st_d, ems[emk], 1 if emk > 0 else 0, 140)
                for sl in [2.5, 3.5]:
                    r1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, RISK_USD, sl, 1.0, 1.0, td["is_start"], td["is_end"])
                    es1 = r1[1]
                    if es1[0] > 1000.0 and es1[5] > 200.0 and es1[6] > 200.0 and es1[3] >= 1.35 and r1[2] >= 60:
                        r2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, RISK_USD, sl, 1.0, 2.0, td["is_start"], td["is_end"])
                        if r2[1][0] > 300.0:
                            bal_b = min(es1[5], es1[6]) / max(1.0, max(es1[5], es1[6]))
                            sc = (es1[2] * 0.4 + r2[1][2] * 0.6 + 0.02 * es1[4]) * (0.7 + 0.6 * bal_b)
                            if sc > sc_st:
                                sc_st = sc; best_st = (tf, mult, emk, sl, cb, cs, r1, r2)
    if best_st is not None:
        tf, mult, emk, sl, cb, cs, r1, r2 = best_st; td = bdata[tf]
        o1 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, RISK_USD, sl, 1.0, 1.0, td["oos_start"], td["oos_end"])
        o2 = sim_volsized_1v1(td["o"], td["h"], td["l"], td["c"], td["atr14"], td["sp"], td["blk"], td["dow"], td["sday"], td["yr"], td["ym"], cb, cs, sl, 0.0, RISK_USD, sl, 1.0, 2.0, td["oos_start"], td["oos_end"])
        es1, oe1, oe2 = r1[1], o1[1], o2[1]
        log(f"  SuperTrend CHAMP ({tf} mult={mult} EMA{emk} SL={sl}A): IS Eq=${es1[0]:+.0f} (21-22:${es1[5]:+.0f}, 23-24:${es1[6]:+.0f}) RoMaD={es1[2]:.2f} | OOS 1x Eq=${oe1[0]:+.0f} DD=${oe1[1]:.0f} RoMaD={oe1[2]:.2f} M_PF={oe1[3]:.2f} 2x=${oe2[0]:+.0f} (25={oe1[7]}/{oe1[8]} 26={oe1[9]}/{oe1[10]})")
    else:
        log("  NO Dual-Regime IS Survivor for SuperTrend-Flip 1v1.")

    # ------------------------------------------------------------------
    # 4. FULL 7-YEAR YEAR-BY-YEAR AUDIT (2020-2026, ALL 84 MONTHS!) ON E1 + E2 + E3!
    # ------------------------------------------------------------------
    log("\n[R9_B] FULL 7-YEAR YEAR-BY-YEAR REAL-SPREAD AUDIT (2020 -> 2026, ALL 84 MONTHS, $100 Risk/Engine)")
    eq1_full = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_e1, cs_e1, 3.5, 0.0, RISK_USD, 3.5, 1.0, 1.0, 210, len(h4["c"]))[0]
    eq2_full = sim_volsized_1v1(h4["o"], h4["h"], h4["l"], h4["c"], h4["atr14"], h4["sp"], h4["blk"], h4["dow"], h4["sday"], h4["yr"], h4["ym"], cb_e2, cs_e2, 2.5, 3.5, RISK_USD, 2.5, 1.0, 1.0, 210, len(h4["c"]))[0]
    eq3_full = sim_volsized_1v1(h1["o"], h1["h"], h1["l"], h1["c"], h1["atr14"], h1["sp"], h1["blk"], h1["dow"], h1["sday"], h1["yr"], h1["ym"], cb_e3, cs_e3, 3.0, 0.0, RISK_USD, 3.0, 1.0, 1.0, 210, len(h1["c"]))[0]

    ym1, m1 = monthly_deltas_with_ym(eq1_full, h4["ym"][210:])
    ym2, m2 = monthly_deltas_with_ym(eq2_full, h4["ym"][210:])
    ym3, m3 = monthly_deltas_with_ym(eq3_full, h1["ym"][210:])
    df_m = pd.DataFrame({"E1": pd.Series(m1, index=ym1), "E2": pd.Series(m2, index=ym2), "E3": pd.Series(m3, index=ym3)}).dropna()
    df_m["PORT3"] = df_m["E1"] + df_m["E2"] + df_m["E3"]
    df_m["yr"] = df_m.index // 100
    log(f"  Full 7-Yr Monthly Correlation Matrix (N={len(df_m)} months): E1↔E2={df_m['E1'].corr(df_m['E2']):+.2f} | E1↔E3={df_m['E1'].corr(df_m['E3']):+.2f} | E2↔E3={df_m['E2'].corr(df_m['E3']):+.2f}")
    log(f"  {'Year':>6s} | {'E1_R3C($)':>10s} | {'E2_R7A($)':>10s} | {'E3_Kelt($)':>10s} | {'PORT3($)':>10s} | {'MCR':>7s} | {'Regime':16s}")
    log("  " + "-" * 86)
    regimes = {2020: "IS COVID Rally", 2021: "IS Bear/Chop", 2022: "IS Bear/Chop", 2023: "IS Bull", 2024: "IS Bull", 2025: "OOS +64.6% Bull", 2026: "OOS -16.7% Crash"}
    for y in range(2020, 2027):
        sub = df_m[df_m["yr"] == y]
        if len(sub) == 0: continue
        log(f"  {y:6d} | {sub['E1'].sum():+10.0f} | {sub['E2'].sum():+10.0f} | {sub['E3'].sum():+10.0f} | {sub['PORT3'].sum():+10.0f} | {int((sub['PORT3']>0).sum()):2d}/{len(sub):2d}m | {regimes[y]}")
    tot_pos = int((df_m["PORT3"] > 0).sum())
    log(f"  {'TOTAL':>6s} | {df_m['E1'].sum():+10.0f} | {df_m['E2'].sum():+10.0f} | {df_m['E3'].sum():+10.0f} | {df_m['PORT3'].sum():+10.0f} | {tot_pos:2d}/{len(df_m):2d}m ({100*tot_pos/len(df_m):.1f}%)")

    # ------------------------------------------------------------------
    # 5. TRUE SHARED-ACCOUNT MILLISECOND REAL-TICK SIMULATOR: CLEAN 3-PILLAR (E1+E2+E3)!
    # ------------------------------------------------------------------
    log("\n" + "=" * 128)
    log("R9_C: CLEAN 3-PILLAR MULTI-TF SHARED-ACCOUNT REAL-TICK SIMULATOR (E1:H4-R3C + E2:H4-R7A + E3:H1-KeltSlope)")
    log("=" * 128)

    def pack_engines(eng_list):
        slices = []
        for (tf, cb, cs, sl, tp, rden) in eng_list:
            td = bdata[tf]; os0, os1 = td["oos_start"], td["oos_end"]
            slices.append((td["ts_ms"][os0 + 1 : os1], cb[os0 : os1 - 1], cs[os0 : os1 - 1], td["atr14"][os0 : os1 - 1], sl, tp, rden))
        return slices

    e1_n = ("h4", cb_e1, cs_e1, 3.5, 0.0, 3.5); e1_a = ("h4", cb_e1_a, cs_e1_a, 3.5, 0.0, 3.5)
    e2_n = ("h4", cb_e2, cs_e2, 2.5, 3.5, 2.5); e2_a = ("h4", cb_e2_a, cs_e2_a, 2.5, 3.5, 2.5)
    e3_n = ("h1", cb_e3, cs_e3, 3.0, 0.0, 3.0); e3_a = ("h1", cb_e3_a, cs_e3_a, 3.0, 0.0, 3.0)

    # (pid, elist, risk_pct, fixed_usd, max_same_dir, dd_thr_pct, swap_mult, lat_ms, stress)
    port_jobs = [
        ("3PILLAR_NAT  [Fixed$100,1xSwap,150ms]",       [e1_n, e2_n, e3_n], 0.0,   100.0, 0, 0.0, 1.0, 150, 1.0),
        ("3PILLAR_NAT  [Fixed$100,1xSwFr,150ms]",       [e1_n, e2_n, e3_n], 0.0,   100.0, 0, 0.0, 0.0, 150, 1.0),
        ("3PILLAR_NAT  [Fixed$100,2xHARSH,300ms]",      [e1_n, e2_n, e3_n], 0.0,   100.0, 0, 0.0, 1.0, 300, 2.0),
        ("3PILLAR_ALW  [Fixed$100,1xSwap,150ms]",       [e1_a, e2_a, e3_a], 0.0,   100.0, 0, 0.0, 1.0, 150, 1.0),
        ("3PILLAR_ALW  [Fixed$100,1xSwFr,150ms]",       [e1_a, e2_a, e3_a], 0.0,   100.0, 0, 0.0, 0.0, 150, 1.0),
        ("3PILLAR_CAP2 [Max2SameDir,1xSwap,150ms]",     [e1_n, e2_n, e3_n], 0.0,   100.0, 2, 0.0, 1.0, 150, 1.0),
        ("3PILLAR_THR6 [DD6%Throttle,1xSwap,150ms]",    [e1_n, e2_n, e3_n], 0.0,   100.0, 0, 6.0, 1.0, 150, 1.0),
        ("3PILLAR_C075 [0.75%Comp,1xSwap,150ms]",       [e1_n, e2_n, e3_n], 0.0075,100.0, 0, 0.0, 1.0, 150, 1.0),
        ("3PILLAR_C100 [1.00%Comp,1xSwFr,150ms]",       [e1_n, e2_n, e3_n], 0.01,  100.0, 0, 0.0, 0.0, 150, 1.0),
        ("3PILLAR_C150 [1.50%Comp+Cap2,SwFr,150ms]",    [e1_n, e2_n, e3_n], 0.015, 100.0, 2, 0.0, 0.0, 150, 1.0),
    ]

    p_states = {}
    for (pid, elist, *_) in port_jobs:
        K = len(elist)
        p_states[pid] = {
            "slices": pack_engines(elist), "K": K,
            "b_on": np.zeros(K, np.int8), "b_px": np.zeros(K, np.float64), "b_oz": np.zeros(K, np.float64),
            "b_sl": np.zeros(K, np.float64), "b_tp": np.zeros(K, np.float64), "b_sw": np.zeros(K, np.float64),
            "s_on": np.zeros(K, np.int8), "s_px": np.zeros(K, np.float64), "s_oz": np.zeros(K, np.float64),
            "s_sl": np.zeros(K, np.float64), "s_tp": np.zeros(K, np.float64), "s_sw": np.zeros(K, np.float64),
            "cyc_oz": np.ones(K, np.float64),
            "bal": 10000.0, "eq_pk": 10000.0, "lsd": 0, "ldw": 0,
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
            for (pid, elist, rpct, rusd, mcap, dthr, swm, lms, strs) in port_jobs:
                st = p_states[pid]; K = st["K"]; slcs = st["slices"]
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
                    rpct, rusd, mcap, dthr, swm, lms, strs,
                    st["b_on"], st["b_px"], st["b_oz"], st["b_sl"], st["b_tp"], st["b_sw"],
                    st["s_on"], st["s_px"], st["s_oz"], st["s_sl"], st["s_tp"], st["s_sw"],
                    st["cyc_oz"], st["bal"], st["eq_pk"], st["lsd"], st["ldw"]
                )
                st["bal"], st["eq_pk"], st["lsd"], st["ldw"], end_eq, mx_eq, mn_eq, n_cl, n_w, mfm, mpos = res
                st["cl"] += n_cl; st["w"] += n_w
                if mx_eq > st["pk"]: st["pk"] = mx_eq
                dd_lo = st["pk"] - min(mn_eq, end_eq)
                if dd_lo > st["max_tick_dd"]: st["max_tick_dd"] = dd_lo
                pdd = 100.0 * dd_lo / max(1.0, st["pk"])
                if pdd > st["max_pct_dd"]: st["max_pct_dd"] = pdd
                if mfm < st["min_fm"]: st["min_fm"] = mfm
                if mpos > st["max_pos"]: st["max_pos"] = mpos
                st["m_eq"].append(end_eq - st["prev_eq"]); st["prev_eq"] = end_eq

    log(f"3-Pillar Shared-Account Exact Millisecond Tick Simulation done in {time.time()-rt_t0:.1f}s!\n")
    out_json = {}
    for (pid, *_) in port_jobs:
        st = p_states[pid]; me = np.array(st["m_eq"], np.float64)
        net = float(st["prev_eq"] - 10000.0); tdd = float(st["max_tick_dd"]); rom = net / tdd if tdd > 1e-6 else 0.0
        gw = me[me > 0].sum(); gl = -me[me <= 0].sum(); mpf = float(gw / gl) if gl > 1e-6 else 9.99
        m25 = f"{int((me[:12]>0).sum())}/12"; m26 = f"{int((me[12:]>0).sum())}/12"
        wr = 100.0 * st["w"] / max(1, st["cl"])
        out_json[pid] = {"net_eq": net, "true_tick_dd": tdd, "max_pct_dd": float(st["max_pct_dd"]), "romad": rom, "m_pf": mpf, "mcr25": m25, "mcr26": m26, "closes": st["cl"], "wr": wr, "min_fm": float(st["min_fm"]), "max_sim_pos": int(st["max_pos"]), "m_eq": me.tolist()}
        log(f"  {pid:42s} | TrueEq=${net:+7.0f} | TickDD=${tdd:5.0f} ({st['max_pct_dd']:4.1f}%) | RoMaD={rom:4.2f} | M_PF={mpf:4.2f} | 25={m25} 26={m26} | Cl={st['cl']:3d} ({wr:4.1f}%) | MinFM=${st['min_fm']:5.0f} Pos<={st['max_pos']}")

    for pid in ["3PILLAR_NAT  [Fixed$100,1xSwap,150ms]", "3PILLAR_CAP2 [Max2SameDir,1xSwap,150ms]"]:
        me = out_json[pid]["m_eq"]
        log(f"\n  Monthly True Equity ({pid}):")
        log("    2025 ($): " + " | ".join(f"{i+1:02d}:{me[i]:+5.0f}" for i in range(12)))
        log("    2026 ($): " + " | ".join(f"{i+1:02d}:{me[12+i]:+5.0f}" for i in range(12)))

    with open("/content/hedge_1v1_r9_report.txt", "w") as f: f.write("\n".join(report) + "\n")
    with open("/content/hedge_1v1_r9_results.json", "w") as f: json.dump(out_json, f, indent=2)

    # 2-panel plot: Left = Full 7-Year 2020-2026 Equity (84 months); Right = Shared-Account Real-Tick OOS 2025-2026!
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=135)
    ax0, ax1 = axes
    eq7 = 10000.0 + np.cumsum([0.0] + df_m["PORT3"].tolist())
    ax0.plot(range(len(eq7)), eq7, lw=2.3, color="black", label=f"3-Pillar 7-Yr (${df_m['PORT3'].sum():+,.0f})")
    for k, clr in [("E1", "#1f77b4"), ("E2", "#2ca02c"), ("E3", "#ff7f0e")]:
        ax0.plot(range(len(eq7)), 10000.0 + np.cumsum([0.0] + df_m[k].tolist()), lw=1.4, alpha=0.8, color=clr, label=f"{k} (${df_m[k].sum():+,.0f})")
    oos_m_idx = int((df_m["yr"] < 2025).sum())
    ax0.axvline(oos_m_idx, color="crimson", ls="--", lw=1.3, label="IS 20-24 | Sealed OOS 25-26")
    ax0.set_title("Full 7-Year Walk-Forward Equity (2020-2026, 84 Months)")
    ax0.set_xlabel("Month Index"); ax0.set_ylabel("True Equity ($)")
    ax0.grid(alpha=0.25); ax0.legend(loc="best", fontsize=8)

    for pid, clr, ls in [
        ("3PILLAR_NAT  [Fixed$100,1xSwap,150ms]", "black", "-"),
        ("3PILLAR_CAP2 [Max2SameDir,1xSwap,150ms]", "#1f77b4", "--"),
        ("3PILLAR_C100 [1.00%Comp,1xSwFr,150ms]", "#2ca02c", "-"),
        ("3PILLAR_C150 [1.50%Comp+Cap2,SwFr,150ms]", "#9467bd", "-"),
        ("3PILLAR_NAT  [Fixed$100,2xHARSH,300ms]", "#d62728", ":"),
    ]:
        eqp = 10000.0 + np.cumsum([0.0] + out_json[pid]["m_eq"])
        ax1.plot(range(len(eqp)), eqp, lw=2.1, color=clr, ls=ls, label=f"{pid.split()[0]} ({out_json[pid]['net_eq']:+.0f}$, DD={out_json[pid]['max_pct_dd']:.1f}%)")
    ax1.axvline(12, color="crimson", ls=":", lw=1.1, alpha=0.6)
    ax1.set_title("Shared-Account Real-Tick OOS (2025-2026, 150ms & 2xHarsh+300ms)")
    ax1.set_xlabel("OOS Month (0=2025-01 .. 24=2026-12)"); ax1.set_ylabel("Shared Account True Equity ($)")
    ax1.grid(alpha=0.25); ax1.legend(loc="best", fontsize=8)
    plt.tight_layout(); plt.savefig("/content/hedge_1v1_r9_oos_2025_2026.png"); plt.close()
    print(f"\nROUND 9 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
