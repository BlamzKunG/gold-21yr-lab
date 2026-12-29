#!/usr/bin/env python3
"""
Prepare compact M30 / H1 / H4 / D1 realistic CFD bundle for Round 2 High-MCR Discovery Lab.
Runs locally in ~8s and outputs compact mega_r2_bundle.npz (~9 MB).
"""
import os
import time
import numpy as np
import pandas as pd

DATA_CSV = "/root/Zerith-Selene/data/XAU_15m_data.csv"
OUT_DIR = "/root/gold_21yr_lab/quant_mega_lab_r2"
OUT_NPZ = os.path.join(OUT_DIR, "mega_r2_bundle.npz")


def wilder_rsi_np(close: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(close)
    delta = s.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    alpha = 1.0 / period
    au = up.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    ad = dn.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = au / ad.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(ad > 0, 100.0).fillna(50.0).to_numpy(np.float32)


def compute_atr_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int) -> np.ndarray:
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return pd.Series(tr).rolling(period, min_periods=period).mean().bfill().to_numpy(np.float32)


def pack_tf(df: pd.DataFrame, is_daily: bool = False) -> dict:
    o = df["Open"].to_numpy(np.float64)
    h = df["High"].to_numpy(np.float64)
    l = df["Low"].to_numpy(np.float64)
    c = df["Close"].to_numpy(np.float64)
    atr5 = compute_atr_np(h, l, c, 5)
    atr14 = compute_atr_np(h, l, c, 14)
    atr50 = compute_atr_np(h, l, c, 50)
    vol_mult = np.clip(atr5.astype(np.float64) / np.maximum(1e-6, atr50.astype(np.float64)), 0.8, 2.5)

    dt_utc = pd.to_datetime(df["dt_utc"])
    hr = dt_utc.dt.hour.to_numpy(np.int32)
    mn = dt_utc.dt.minute.to_numpy(np.int32)
    dow = dt_utc.dt.dayofweek.to_numpy(np.int32)
    yr = dt_utc.dt.year.to_numpy(np.int32)
    ym = (dt_utc.dt.year * 100 + dt_utc.dt.month).to_numpy(np.int32)
    ts_sec = (dt_utc.astype("int64") // 10**9).to_numpy(np.int64)
    srv_day = (pd.to_datetime(df["srv_date"]).astype("int64").to_numpy(np.int64) // (86400 * 10**9)).astype(np.int32)

    base_sp = np.maximum(0.22, 0.00009 * c) * vol_mult
    if is_daily:
        sess_mult = np.ones_like(c) * 1.2
        blackout = np.zeros(len(c), dtype=np.int8)
    else:
        sess_mult = np.where((hr >= 21) & (hr <= 22), 4.5, np.where(hr < 7, 1.4, 1.0))
        blackout = ((hr >= 21) & (hr <= 22)).astype(np.int8)
    sp1x = np.clip(base_sp * sess_mult, 0.18, 4.0).astype(np.float32)

    return {
        "o": o, "h": h, "l": l, "c": c,
        "atr5": atr5, "atr14": atr14, "atr50": atr50, "sp1x": sp1x, "blk": blackout,
        "hr": hr, "mn": mn, "dow": dow, "yr": yr, "ym": ym, "ts": ts_sec, "sday": srv_day,
        "rsi2": wilder_rsi_np(c, 2), "rsi14": wilder_rsi_np(c, 14),
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_CSV, sep=";")
    df["dt_srv"] = pd.to_datetime(df["Date"], format="%Y.%m.%d %H:%M")
    df = df.sort_values("dt_srv").drop_duplicates(subset=["dt_srv"]).reset_index(drop=True)
    ny_wall = df["dt_srv"] - pd.Timedelta(hours=7)
    df["dt_utc"] = (
        ny_wall.dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    df["srv_date"] = df["dt_srv"].dt.normalize()

    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum", "srv_date": "last"}
    m30 = df.set_index("dt_utc").resample("30min", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h1 = df.set_index("dt_utc").resample("1h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h4 = df.set_index("dt_utc").resample("4h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()

    save_dict = {}
    for pref, frame in [("m30", m30), ("h1", h1), ("h4", h4)]:
        p = pack_tf(frame, is_daily=False)
        for k, v in p.items():
            save_dict[f"{pref}_{k}"] = v
        print(f"Packed {pref}: {len(frame):,} bars", flush=True)

    np.savez_compressed(OUT_NPZ, **save_dict)
    print(f"Saved {OUT_NPZ}: {os.path.getsize(OUT_NPZ)/1024/1024:.2f} MB in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
