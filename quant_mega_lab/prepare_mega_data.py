#!/usr/bin/env python3
"""
Prepare compact multi-timeframe realistic CFD bundle for Colab Numba Mega-Discovery Lab:
  - H1 bars (125,206 bars, 2004-06 -> 2026-01) with exact NY-Close srv_day, UTC hour/dow,
    dynamic realistic Bid/Ask spread (with 4.5x rollover spike), rollover blackout, and ATRs.
  - H4 bars (~32,000 bars) and D1 NY-Close bars (~5,600 bars) with aligned indices.
  - Strictly leak-free ML Block-10 (H1) predictions:
      * OOS (2020-2026): exact frozen ml_block10/block10_bundle.onnx!
      * IS  (2010-2019): strict 5-fold expanding Walk-Forward OOF (purge=30 H1 bars)!
Saves compact /root/gold_21yr_lab/quant_mega_lab/mega_bundle.npz (~7 MB) for fast Colab upload.
"""
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import onnxruntime as ort

warnings.filterwarnings("ignore")

DATA_CSV = "/root/Zerith-Selene/data/XAU_15m_data.csv"
B10_PQ = "/root/gold_21yr_lab/ml_block10/xau_h1_2004_2026.parquet"
B10_ONNX = "/root/gold_21yr_lab/ml_block10/block10_bundle.onnx"
B10_JSON = "/root/gold_21yr_lab/ml_block10/block10_onnx_embed.json"
OUT_DIR = "/root/gold_21yr_lab/quant_mega_lab"
OUT_NPZ = os.path.join(OUT_DIR, "mega_bundle.npz")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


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


def build_block10_features(h1: pd.DataFrame, d1: pd.DataFrame, feat_names: list[str]) -> np.ndarray:
    """Reproduce exact 35 features matching ml_block10/train_block10_colab.py."""
    df = h1.copy()
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr5 = tr.rolling(5, min_periods=5).mean()
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr50 = tr.rolling(50, min_periods=50).mean()
    atr100 = tr.rolling(100, min_periods=100).mean()

    for k in [1, 2, 3, 5, 10, 20, 48, 120]:
        df[f"ret_atr_{k}"] = ((c - c.shift(k)) / atr14).clip(-20, 20)
    for sp in [10, 20, 50, 200]:
        ema = c.ewm(span=sp, adjust=False).mean()
        df[f"ema_dist_{sp}"] = ((c - ema) / atr14).clip(-20, 20)

    df["body_atr"] = ((c - o) / atr14).clip(-20, 20)
    df["up_wick_atr"] = ((h - np.maximum(o, c)) / atr14).clip(-20, 20)
    df["dn_wick_atr"] = ((np.minimum(o, c) - l) / atr14).clip(-20, 20)
    df["rng_atr"] = ((h - l) / atr14).clip(-20, 20)
    df["body3_atr"] = ((c - o.shift(2)) / atr14).clip(-20, 20)

    for w in [10, 20]:
        path = c.diff().abs().rolling(w).sum().replace(0.0, np.nan)
        df[f"eff{w}"] = (c - c.shift(w)).abs() / path

    df["atr5_50"] = (atr5 / atr50).clip(-20, 20)
    df["atr14_100"] = (atr14 / atr100).clip(-20, 20)
    df["atr_pct"] = (atr14 / c).clip(-20, 20)
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std(ddof=0)
    df["bb_width20"] = ((4.0 * std20) / sma20).clip(-20, 20)
    df["rsi2"] = wilder_rsi_np(c.to_numpy(float), 2)
    df["rsi14"] = wilder_rsi_np(c.to_numpy(float), 14)
    hi20 = h.rolling(20).max()
    lo20 = l.rolling(20).min()
    df["don20_pos"] = (c - lo20) / (hi20 - lo20).replace(0.0, np.nan)
    df["vol_ratio"] = (v / v.rolling(20).mean().replace(0.0, np.nan)).clip(0, 10)

    # Strictly closed previous D1 context
    d1c = d1[["d1_close_utc", "d1_prev_close", "d1_prev_atr14"]].sort_values("d1_close_utc")
    df["h1_close_utc"] = df["dt_utc"] + pd.Timedelta(hours=1)
    df = pd.merge_asof(df.sort_values("h1_close_utc"), d1c, left_on="h1_close_utc", right_on="d1_close_utc", direction="backward")
    df["d1_dist_atr"] = ((df["Close"] - df["d1_prev_close"]) / df["d1_prev_atr14"]).clip(-20, 20)
    df["h1_d1_atr"] = (atr14 / df["d1_prev_atr14"]).clip(-20, 20)

    hr = df["dt_utc"].dt.hour
    dow = df["dt_utc"].dt.dayofweek
    df["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    df["is_mon"] = (dow == 0).astype(float)
    df["is_fri"] = (dow == 4).astype(float)

    missing = [f for f in feat_names if f not in df.columns]
    if missing:
        raise ValueError(f"Missing block10 features: {missing}")
    return df[feat_names].to_numpy(np.float32)


def pack_tf(df: pd.DataFrame, is_daily: bool = False) -> dict:
    o = df["Open"].to_numpy(np.float64)
    h = df["High"].to_numpy(np.float64)
    l = df["Low"].to_numpy(np.float64)
    c = df["Close"].to_numpy(np.float64)
    atr5 = compute_atr_np(h, l, c, 5).astype(np.float64)
    atr14 = compute_atr_np(h, l, c, 14).astype(np.float64)
    atr50 = compute_atr_np(h, l, c, 50).astype(np.float64)
    vol_mult = np.clip(atr5 / np.maximum(1e-6, atr50), 0.8, 2.5)

    dt_utc = pd.to_datetime(df["dt_utc"])
    hr = dt_utc.dt.hour.to_numpy(np.int32)
    dow = dt_utc.dt.dayofweek.to_numpy(np.int32)
    yr = dt_utc.dt.year.to_numpy(np.int32)
    ym = (dt_utc.dt.year * 100 + dt_utc.dt.month).to_numpy(np.int32)
    ts_sec = (dt_utc.astype("int64") // 10**9).to_numpy(np.int64)
    srv_day = pd.to_datetime(df["srv_date"]).astype("int64").to_numpy(np.int64) // (86400 * 10**9)

    base_sp = np.maximum(0.22, 0.00009 * c) * vol_mult
    if is_daily:
        sess_mult = np.ones_like(c) * 1.2
        blackout = np.zeros(len(c), dtype=np.int8)
    else:
        sess_mult = np.where((hr >= 21) & (hr <= 22), 4.5, np.where(hr < 7, 1.4, 1.0))
        blackout = ((hr >= 21) & (hr <= 22)).astype(np.int8)
    sp1x = np.clip(base_sp * sess_mult, 0.18, 4.0)

    return {
        "o": o, "h": h, "l": l, "c": c,
        "atr5": atr5, "atr14": atr14, "atr50": atr50,
        "sp1x": sp1x, "blk": blackout,
        "hr": hr, "dow": dow, "yr": yr, "ym": ym, "ts": ts_sec, "sday": srv_day,
        "rsi2": wilder_rsi_np(c, 2).astype(np.float64),
        "rsi14": wilder_rsi_np(c, 14).astype(np.float64),
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading 21.6yr M15 CSV and resampling exact causal H1 / H4 / D1...", flush=True)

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
    h1 = df.set_index("dt_utc").resample("1h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h4 = df.set_index("dt_utc").resample("4h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    d1 = df.groupby("srv_date", as_index=False).agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), Volume=("Volume", "sum"),
        dt_utc=("dt_utc", "first"), last_utc=("dt_utc", "max"),
    ).sort_values("srv_date").reset_index(drop=True)
    d1["d1_close_utc"] = d1["last_utc"] + pd.Timedelta(minutes=15)
    d1["d1_prev_close"] = d1["Close"]
    d1["d1_prev_atr14"] = compute_atr_np(d1["High"].to_numpy(float), d1["Low"].to_numpy(float), d1["Close"].to_numpy(float), 14)

    print(f"Resampled: H1={len(h1):,}, H4={len(h4):,}, D1={len(d1):,} ({time.time()-t0:.1f}s)", flush=True)

    # Strictly leak-free ML Block-10 predictions on H1
    with open(B10_JSON, "r", encoding="utf-8") as f:
        b10_meta = json.load(f)
    b10_feats = b10_meta["features"]
    print(f"Computing ML Block-10 ({len(b10_feats)} features): strict OOS ONNX + IS Walk-Forward OOF...", flush=True)
    X_h1 = build_block10_features(h1, d1, b10_feats)

    yr_h1 = h1["dt_utc"].dt.year.to_numpy()
    p_up = np.full(len(h1), 0.5, dtype=np.float64)
    q50_atr = np.zeros(len(h1), dtype=np.float64)
    b10_valid = np.zeros(len(h1), dtype=np.int8)

    # 1. Exact OOS (2020-2026) via frozen block10_bundle.onnx
    oos_idx = np.flatnonzero((yr_h1 >= 2020) & np.all(np.isfinite(X_h1), axis=1))
    sess = ort.InferenceSession(B10_ONNX, providers=["CPUExecutionProvider"])
    X_oos = X_h1[oos_idx]
    y_ort = np.vstack([sess.run(["Y"], {"X": X_oos[i : i + 1]})[0][0] for i in range(len(X_oos))]).astype(np.float64)
    p_up[oos_idx] = sigmoid(y_ort[:, 0])
    q50_atr[oos_idx] = y_ort[:, 2]
    b10_valid[oos_idx] = 1

    # 2. Strict IS Walk-Forward OOF (2008-2019, 6 expanding 2-yr folds, purge=30 H1 bars, phase stride=10!)
    c_h1 = h1["Close"].to_numpy(float)
    atr14_h1 = compute_atr_np(h1["High"].to_numpy(float), h1["Low"].to_numpy(float), c_h1, 14).astype(float)
    y_ret10 = np.full(len(h1), np.nan)
    y_ret10[:-10] = (c_h1[10:] - c_h1[:-10]) / np.maximum(1e-6, atr14_h1[:-10])
    y_up10 = (y_ret10 > 0).astype(int)
    finite_m = np.all(np.isfinite(X_h1), axis=1) & np.isfinite(y_ret10)

    for y0, y1 in [(2008, 2009), (2010, 2011), (2012, 2013), (2014, 2015), (2016, 2017), (2018, 2019)]:
        va_idx = np.flatnonzero((yr_h1 >= y0) & (yr_h1 <= y1) & finite_m)
        if len(va_idx) == 0:
            continue
        tr_end = max(0, int(va_idx[0]) - 30)
        # Non-overlapping stride 10 in training just like train_block10_colab.py (all 10 phases or stride 5)
        tr_idx = np.flatnonzero(finite_m[:tr_end])
        tr_idx = tr_idx[::5]  # low-overlap clean training
        Xtr, Xva = X_h1[tr_idx], X_h1[va_idx]
        m_clf = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=2.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(Xtr, y_up10[tr_idx])
        m_q50 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.50,
            n_estimators=180, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=2.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(Xtr, y_ret10[tr_idx])
        p_up[va_idx] = sigmoid(m_clf.booster_.predict(Xva, raw_score=True))
        q50_atr[va_idx] = m_q50.predict(Xva)
        b10_valid[va_idx] = 1

    print(f"ML Block-10 ready: IS valid={int(b10_valid[yr_h1 < 2020].sum()):,} | OOS valid={int(b10_valid[yr_h1 >= 2020].sum()):,}", flush=True)

    p_h1 = pack_tf(h1, is_daily=False)
    p_h4 = pack_tf(h4, is_daily=False)
    p_d1 = pack_tf(d1, is_daily=True)

    save_dict = {}
    for pref, d in [("h1", p_h1), ("h4", p_h4), ("d1", p_d1)]:
        for k, v in d.items():
            # Float32 for compact fast upload (OHLC stays float64 for exact precision!)
            if k in ("o", "h", "l", "c", "sp1x", "atr5", "atr14", "atr50", "rsi2", "rsi14"):
                save_dict[f"{pref}_{k}"] = v.astype(np.float64 if k in ("o", "h", "l", "c") else np.float32)
            else:
                save_dict[f"{pref}_{k}"] = v

    save_dict["h1_b10_pup"] = p_up.astype(np.float32)
    save_dict["h1_b10_q50"] = q50_atr.astype(np.float32)
    save_dict["h1_b10_valid"] = b10_valid

    np.savez_compressed(OUT_NPZ, **save_dict)
    sz = os.path.getsize(OUT_NPZ) / (1024 * 1024)
    print(f"Saved {OUT_NPZ}: {sz:.2f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
