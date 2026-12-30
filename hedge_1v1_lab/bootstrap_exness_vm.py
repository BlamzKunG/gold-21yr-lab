#!/usr/bin/env python3
"""Fast Parallel Polars+Numba Bootstrap of all 84 Exness XAUUSD Real-Tick Months (2020-2026) + M15/H1/H4 Bars."""
import concurrent.futures
import io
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

ZIP_DIR = "/content/exness_zips"
CACHE_BARS = "/content/exness_hedge_bars_2020_2026.npz"
os.makedirs(ZIP_DIR, exist_ok=True)
MONTHS = [(y, m) for y in range(2020, 2027) for m in range(1, 13)]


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


def download_one_month(ym):
    y, m = ym
    fn = f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip"
    lp = os.path.join(ZIP_DIR, fn)
    if os.path.exists(lp) and os.path.getsize(lp) > 50_000:
        return lp
    url = f"https://ticks.ex2archive.com/ticks/XAUUSD_Raw_Spread/{y:04d}/{m:02d}/{fn}"
    for att in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            tmp = lp + ".tmp"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, lp)
            return lp
        except Exception:
            if att == 3:
                return None
            time.sleep(2 * (att + 1))
    return None


@njit
def agg_bars_from_ticks(ts_ms, bid, ask, bar_ms):
    n = len(ts_ms)
    if n == 0:
        return (np.zeros(0, np.int64), np.zeros((0, 6), np.float64))
    b0 = ts_ms[0] // bar_ms
    b1 = ts_ms[n - 1] // bar_ms
    max_b = int(b1 - b0 + 2)
    out_ts = np.empty(max_b, np.int64)
    out_v = np.empty((max_b, 6), np.float64)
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


def main():
    t0 = time.time()
    print("Bootstrapping 84 Exness XAUUSD Real-Tick months on fresh VM...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(download_one_month, MONTHS))
    valid = [p for p in paths if p is not None]
    print(f"Downloaded {len(valid)}/84 ZIPs in {time.time()-t0:.1f}s", flush=True)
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
        hr = dt.dt.hour.to_numpy(np.int32); dow = dt.dt.dayofweek.to_numpy(np.int32)
        yr = dt.dt.year.to_numpy(np.int32); ym = (dt.dt.year * 100 + dt.dt.month).to_numpy(np.int32)
        sday = ((df["ts_ms"].to_numpy(np.int64) // 1000 + 7200) // 86400).astype(np.int32)
        blk = ((hr >= 21) & (hr <= 22)).astype(np.int8)
        for k, v in [
            ("o", o), ("h", h), ("l", l), ("c", c), ("sp", np.clip(df["sp_mean"].to_numpy(), 0.05, 4.0)),
            ("atr5", atr5), ("atr14", atr14), ("atr50", atr50),
            ("hr", hr), ("dow", dow), ("yr", yr), ("ym", ym),
            ("ts_ms", df["ts_ms"].to_numpy(np.int64)), ("sday", sday), ("blk", blk),
        ]:
            save_d[f"{tf}_{k}"] = v
    np.savez_compressed(CACHE_BARS, **save_d)
    print(f"BOOTSTRAP COMPLETE in {time.time()-t0:.1f}s -> {CACHE_BARS}!", flush=True)


if __name__ == "__main__":
    main()
