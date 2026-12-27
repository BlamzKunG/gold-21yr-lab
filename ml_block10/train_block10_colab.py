#!/usr/bin/env python3
"""
10-Bar Non-Overlapping H1 Gold ML Forecaster (Colab Training & Evaluation)
- Strict IS (2004-2019) 5-fold Expanding Purged Walk-Forward CV (purge=10)
- Sealed OOS (2020-2026) evaluated ONCE using final IS-trained models
- Phase-invariance evaluated across all 10 starting phases (phase=0..9)
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss

WORK_DIR = "/content" if os.path.exists("/content/xau_h1_2004_2026.parquet") else os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(WORK_DIR, "xau_h1_2004_2026.parquet")
REPORT_PATH = os.path.join(WORK_DIR, "block10_report.txt")
MODEL_PATH = os.path.join(WORK_DIR, "block10_models.joblib")
OOS_CSV_PATH = os.path.join(WORK_DIR, "block10_oos_phase0.csv")

HORIZON = 10
COST_1X_BPS = 1.5
COST_2X_BPS = 3.0

WF_FOLDS = [
    (2010, 2011),
    (2012, 2013),
    (2014, 2015),
    (2016, 2017),
    (2018, 2019),
]


def wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    alpha = 1.0 / period
    avg_up = up.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_dn = dn.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_dn.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_dn > 0, 100.0)


def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    prev_c = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_c).abs(),
            (df["Low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def build_features_and_targets(df: pd.DataFrame):
    df = df.sort_values("dt_utc").reset_index(drop=True).copy()
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    atr5 = compute_atr(df, 5)
    atr14 = compute_atr(df, 14)
    atr50 = compute_atr(df, 50)
    atr100 = compute_atr(df, 100)
    df["atr14"] = atr14

    feat_cols = []
    scale_clip_cols = []

    # Returns in ATR
    for k in [1, 2, 3, 5, 10, 20, 48, 120]:
        col = f"ret_atr_{k}"
        df[col] = (c - c.shift(k)) / atr14
        feat_cols.append(col)
        scale_clip_cols.append(col)

    # EMA distances in ATR
    for k in [10, 20, 50, 200]:
        col = f"ema_dist_{k}"
        ema = c.ewm(span=k, adjust=False).mean()
        df[col] = (c - ema) / atr14
        feat_cols.append(col)
        scale_clip_cols.append(col)

    # Candle anatomy
    df["body_atr"] = (c - o) / atr14
    df["up_wick_atr"] = (h - np.maximum(o, c)) / atr14
    df["dn_wick_atr"] = (np.minimum(o, c) - l) / atr14
    df["rng_atr"] = (h - l) / atr14
    df["body3_atr"] = (c - o.shift(2)) / atr14
    for col in ["body_atr", "up_wick_atr", "dn_wick_atr", "rng_atr", "body3_atr"]:
        feat_cols.append(col)
        scale_clip_cols.append(col)

    # Volatility & efficiency regime
    df["atr5_50"] = atr5 / atr50
    df["atr14_100"] = atr14 / atr100
    df["atr_pct"] = atr14 / c
    for w in [10, 20]:
        col = f"eff{w}"
        path = c.diff().abs().rolling(w).sum()
        df[col] = (c - c.shift(w)).abs() / path.replace(0.0, np.nan)
        feat_cols.append(col)
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std(ddof=0)
    df["bb_width20"] = (4.0 * std20) / sma20
    for col in ["atr5_50", "atr14_100", "atr_pct", "bb_width20"]:
        feat_cols.append(col)
        scale_clip_cols.append(col)

    # Momentum
    df["rsi2"] = wilder_rsi(c, 2)
    df["rsi14"] = wilder_rsi(c, 14)
    hi20 = h.rolling(20).max()
    lo20 = l.rolling(20).min()
    df["don20_pos"] = (c - lo20) / (hi20 - lo20).replace(0.0, np.nan)
    feat_cols.extend(["rsi2", "rsi14", "don20_pos"])

    # Volume
    vol_ma = v.rolling(20).mean().replace(0.0, np.nan)
    df["vol_ratio"] = (v / vol_ma).clip(0.0, 10.0)
    feat_cols.append("vol_ratio")

    # Daily context (strictly previous closed D1 bar)
    df["d1_dist_atr"] = (c - df["d1_prev_close"]) / df["d1_prev_atr14"]
    df["h1_d1_atr"] = atr14 / df["d1_prev_atr14"]
    feat_cols.extend(["d1_dist_atr", "h1_d1_atr"])
    scale_clip_cols.extend(["d1_dist_atr", "h1_d1_atr"])

    # Calendar / Session (UTC)
    hr = df["dt_utc"].dt.hour
    dow = df["dt_utc"].dt.dayofweek
    df["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    df["is_mon"] = (dow == 0).astype(float)
    df["is_fri"] = (dow == 4).astype(float)
    feat_cols.extend(["hr_sin", "hr_cos", "dow_sin", "dow_cos", "is_mon", "is_fri"])

    for col in scale_clip_cols:
        df[col] = df[col].clip(-20.0, 20.0)

    # Targets (H = 10 H1 bars forward)
    c_fwd = c.shift(-HORIZON)
    df["close_fwd10"] = c_fwd
    df["open_next1"] = o.shift(-1)
    df["y_delta_atr"] = (c_fwd - c) / atr14
    df["y_delta_clip"] = df["y_delta_atr"].clip(-12.0, 12.0)
    df["y_up"] = (c_fwd > c).astype(float)
    df["y_bps"] = 10000.0 * (c_fwd / c - 1.0)
    df["y_bps_open"] = 10000.0 * (c_fwd / o.shift(-1) - 1.0)

    # Max High / Min Low over [t+1 .. t+10]
    h_fwd10 = h.shift(-1).rolling(HORIZON).max().shift(-(HORIZON - 1))
    l_fwd10 = l.shift(-1).rolling(HORIZON).min().shift(-(HORIZON - 1))
    df["y_max_up_atr"] = (h_fwd10 - c) / atr14
    df["y_max_dn_atr"] = (c - l_fwd10) / atr14

    req = feat_cols + ["atr14", "y_delta_atr", "y_up", "y_bps", "y_bps_open", "y_max_up_atr", "y_max_dn_atr"]
    df = df.dropna(subset=req).reset_index(drop=True)
    df["y_up"] = df["y_up"].astype(int)
    return df, feat_cols


def make_lgb_clf(stride: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        max_depth=3,
        num_leaves=7,
        min_child_samples=150 if stride >= 10 else 800,
        learning_rate=0.02,
        n_estimators=350,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def make_lgb_q(alpha: float, stride: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        max_depth=3,
        num_leaves=7,
        min_child_samples=150 if stride >= 10 else 800,
        learning_rate=0.02,
        n_estimators=350,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def calc_pf(arr: np.ndarray) -> float:
    pos = float(arr[arr > 0].sum())
    neg = float(-arr[arr < 0].sum())
    return pos / neg if neg > 0 else (99.0 if pos > 0 else 0.0)


def eval_phases_dir(df_eval: pd.DataFrame, prob: np.ndarray) -> dict:
    y_up = df_eval["y_up"].to_numpy()
    y_bps = df_eval["y_bps"].to_numpy()
    cutoffs = [0.00, 0.05, 0.08]

    accs, aucs, briers = [], [], []
    trade_stats = {c: [] for c in cutoffs}

    for ph in range(HORIZON):
        idx = np.arange(ph, len(df_eval), HORIZON)
        if len(idx) < 20:
            continue
        p_ph = prob[idx]
        y_ph = y_up[idx]
        b_ph = y_bps[idx]

        pred_dir = (p_ph >= 0.5).astype(int)
        accs.append(100.0 * float((pred_dir == y_ph).mean()))
        try:
            aucs.append(float(roc_auc_score(y_ph, p_ph)))
        except ValueError:
            aucs.append(0.5)
        briers.append(float(brier_score_loss(y_ph, p_ph)))

        for cut in cutoffs:
            mask = np.abs(p_ph - 0.5) >= cut
            if mask.sum() < 10:
                trade_stats[cut].append((0, np.nan, np.nan, np.nan, np.nan, np.nan))
                continue
            side = np.where(p_ph[mask] >= 0.5, 1.0, -1.0)
            raw = side * b_ph[mask]
            r1 = raw - COST_1X_BPS
            r2 = raw - COST_2X_BPS
            wr1 = 100.0 * float((r1 > 0).mean())
            trade_stats[cut].append((int(mask.sum()), wr1, calc_pf(raw), calc_pf(r1), calc_pf(r2), float(r1.mean())))

    out = {
        "acc_mean": np.mean(accs),
        "acc_std": np.std(accs),
        "auc_mean": np.mean(aucs),
        "auc_std": np.std(aucs),
        "auc_pos": sum(1 for a in aucs if a > 0.5),
        "brier": np.mean(briers),
        "n_phases": len(accs),
    }
    for cut in cutoffs:
        arr = trade_stats[cut]
        valid = [x for x in arr if x[0] > 0 and np.isfinite(x[3])]
        out[cut] = {
            "n_avg": np.mean([x[0] for x in valid]) if valid else 0.0,
            "wr1": np.mean([x[1] for x in valid]) if valid else np.nan,
            "pf_raw": np.mean([x[2] for x in valid]) if valid else np.nan,
            "pf_1x": np.mean([x[3] for x in valid]) if valid else np.nan,
            "pf_1x_std": np.std([x[3] for x in valid]) if valid else np.nan,
            "pf_2x": np.mean([x[4] for x in valid]) if valid else np.nan,
            "bps1": np.mean([x[5] for x in valid]) if valid else np.nan,
            "pass_1x": sum(1 for x in valid if x[3] > 1.0),
        }
    return out


def eval_phases_quantile(df_eval: pd.DataFrame, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> dict:
    y = df_eval["y_delta_atr"].to_numpy()
    below10, in_band, above90, mae_m, mae_0, width_med, cross_rate = [], [], [], [], [], [], []
    for ph in range(HORIZON):
        idx = np.arange(ph, len(df_eval), HORIZON)
        if len(idx) < 20:
            continue
        yp = y[idx]
        p10, p50, p90 = q10[idx], q50[idx], q90[idx]
        cross_rate.append(100.0 * float(((p10 > p50) | (p50 > p90)).mean()))
        lo = np.minimum(p10, p90)
        hi = np.maximum(p10, p90)
        below10.append(100.0 * float((yp < lo).mean()))
        in_band.append(100.0 * float(((yp >= lo) & (yp <= hi)).mean()))
        above90.append(100.0 * float((yp > hi).mean()))
        mae_m.append(float(np.abs(yp - p50).mean()))
        mae_0.append(float(np.abs(yp).mean()))
        width_med.append(float(np.median(hi - lo)))
    m_m = float(np.mean(mae_m))
    m_0 = float(np.mean(mae_0))
    return {
        "below10": float(np.mean(below10)),
        "in_80": float(np.mean(in_band)),
        "above90": float(np.mean(above90)),
        "cross%": float(np.mean(cross_rate)),
        "mae_q50": m_m,
        "mae_0": m_0,
        "skill%": 100.0 * (1.0 - m_m / m_0) if m_0 > 0 else 0.0,
        "width_atr": float(np.mean(width_med)),
    }


def main():
    t0 = time.time()
    lines = []

    def log(msg: str = ""):
        lines.append(msg)
        print(msg)

    raw = pd.read_parquet(DATA_PATH)
    df, feat_cols = build_features_and_targets(raw)
    is_mask = df["dt_utc"] < pd.Timestamp("2020-01-01")
    df_is = df[is_mask].reset_index(drop=True)
    df_oos = df[~is_mask].reset_index(drop=True)

    log("==========================================================================")
    log("10-BAR NON-OVERLAPPING H1 GOLD ML FORECASTER (IS 2004-2019 | OOS 2020-2026)")
    log("==========================================================================")
    log(f"Features: {len(feat_cols)} scale-invariant features | Horizon: {HORIZON} H1 bars")
    log(f"IS  rows: {len(df_is):,} ({df_is['dt_utc'].min()} -> {df_is['dt_utc'].max()}) | base Up={100*df_is['y_up'].mean():.2f}%")
    log(f"OOS rows: {len(df_oos):,} ({df_oos['dt_utc'].min()} -> {df_oos['dt_utc'].max()}) | base Up={100*df_oos['y_up'].mean():.2f}%")

    # ------------------------------------------------------------------
    # 1. Expanding Purged Walk-Forward CV on IS (2010-2019, 5 folds)
    # ------------------------------------------------------------------
    is_yrs = df_is["dt_utc"].dt.year.to_numpy()
    wf_mask = np.zeros(len(df_is), dtype=bool)
    p_s10_wf = np.full(len(df_is), np.nan)
    p_s1_wf = np.full(len(df_is), np.nan)
    p_log_wf = np.full(len(df_is), np.nan)

    q10_s10_wf = np.full(len(df_is), np.nan)
    q50_s10_wf = np.full(len(df_is), np.nan)
    q90_s10_wf = np.full(len(df_is), np.nan)
    q50_s1_wf = np.full(len(df_is), np.nan)

    X_is = df_is[feat_cols].to_numpy(dtype=np.float32)
    y_up_is = df_is["y_up"].to_numpy()
    y_dc_is = df_is["y_delta_clip"].to_numpy()

    for y0, y1 in WF_FOLDS:
        val_idx = np.flatnonzero((is_yrs >= y0) & (is_yrs <= y1))
        tr_end = int(val_idx[0]) - HORIZON
        assert tr_end > 500
        tr_idx_s1 = np.arange(0, tr_end + 1)
        tr_idx_s10 = np.arange(0, tr_end + 1, HORIZON)

        # Classifiers
        m_s10 = make_lgb_clf(10)
        m_s10.fit(X_is[tr_idx_s10], y_up_is[tr_idx_s10])
        p_s10_wf[val_idx] = m_s10.predict_proba(X_is[val_idx])[:, 1]

        m_s1 = make_lgb_clf(1)
        m_s1.fit(X_is[tr_idx_s1], y_up_is[tr_idx_s1])
        p_s1_wf[val_idx] = m_s1.predict_proba(X_is[val_idx])[:, 1]

        m_log = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))])
        m_log.fit(X_is[tr_idx_s10], y_up_is[tr_idx_s10])
        p_log_wf[val_idx] = m_log.predict_proba(X_is[val_idx])[:, 1]

        # Quantile regressors
        for alpha, arr in [(0.10, q10_s10_wf), (0.50, q50_s10_wf), (0.90, q90_s10_wf)]:
            mq = make_lgb_q(alpha, 10)
            mq.fit(X_is[tr_idx_s10], y_dc_is[tr_idx_s10])
            arr[val_idx] = mq.predict(X_is[val_idx])

        mq50_s1 = make_lgb_q(0.50, 1)
        mq50_s1.fit(X_is[tr_idx_s1], y_dc_is[tr_idx_s1])
        q50_s1_wf[val_idx] = mq50_s1.predict(X_is[val_idx])

        wf_mask[val_idx] = True

    df_wf = df_is[wf_mask].reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2. Final Full-IS Fit (2004-2019) -> Single Evaluation on OOS (2020-2026)
    # ------------------------------------------------------------------
    is_s10 = np.arange(0, len(df_is), HORIZON)
    final_dir_s10 = make_lgb_clf(10).fit(X_is[is_s10], y_up_is[is_s10])
    final_dir_s1 = make_lgb_clf(1).fit(X_is, y_up_is)
    final_log = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(X_is[is_s10], y_up_is[is_s10])

    final_q10_s10 = make_lgb_q(0.10, 10).fit(X_is[is_s10], y_dc_is[is_s10])
    final_q50_s10 = make_lgb_q(0.50, 10).fit(X_is[is_s10], y_dc_is[is_s10])
    final_q90_s10 = make_lgb_q(0.90, 10).fit(X_is[is_s10], y_dc_is[is_s10])

    final_q10_s1 = make_lgb_q(0.10, 1).fit(X_is, y_dc_is)
    final_q50_s1 = make_lgb_q(0.50, 1).fit(X_is, y_dc_is)
    final_q90_s1 = make_lgb_q(0.90, 1).fit(X_is, y_dc_is)

    X_oos = df_oos[feat_cols].to_numpy(dtype=np.float32)
    p_s10_oos = final_dir_s10.predict_proba(X_oos)[:, 1]
    p_s1_oos = final_dir_s1.predict_proba(X_oos)[:, 1]
    p_log_oos = final_log.predict_proba(X_oos)[:, 1]

    q10_s10_oos = final_q10_s10.predict(X_oos)
    q50_s10_oos = final_q50_s10.predict(X_oos)
    q90_s10_oos = final_q90_s10.predict(X_oos)

    q10_s1_oos = final_q10_s1.predict(X_oos)
    q50_s1_oos = final_q50_s1.predict(X_oos)
    q90_s1_oos = final_q90_s1.predict(X_oos)

    # ------------------------------------------------------------------
    # 3. Print Phase-Invariance Comparison Tables
    # ------------------------------------------------------------------
    def print_dir_block(title: str, df_ev: pd.DataFrame, preds_dict: dict):
        log(f"\n--- {title} (Mean +/- Std Across All 10 Non-Overlapping Phases) ---")
        log(f"{'Model':11s} {'Acc%':>11s} {'AUC':>12s} {'Ph>0.5':>6s} | {'Cut0.00 PF1x (PF2x / bps / Ph>1)':>33s} | {'Cut0.05 PF1x (n / PF2x / Ph>1)':>31s} | {'Cut0.08 PF1x (n / PF2x / Ph>1)':>31s}")
        for name, pr in preds_dict.items():
            res = eval_phases_dir(df_ev, pr)
            c0, c5, c8 = res[0.00], res[0.05], res[0.08]
            s0 = f"{c0['pf_1x']:.2f} ({c0['pf_2x']:.2f} / {c0['bps1']:+.2f} / {c0['pass_1x']:2d}/10)"
            s5 = f"{c5['pf_1x']:.2f} ({c5['n_avg']:4.0f} / {c5['pf_2x']:.2f} / {c5['pass_1x']:2d}/10)"
            s8 = f"{c8['pf_1x']:.2f} ({c8['n_avg']:4.0f} / {c8['pf_2x']:.2f} / {c8['pass_1x']:2d}/10)"
            log(
                f"{name:11s} {res['acc_mean']:5.2f}+/-{res['acc_std']:4.2f} "
                f"{res['auc_mean']:.4f}+/-{res['auc_std']:.3f} {res['auc_pos']:3d}/10 | "
                f"{s0:33s} | {s5:31s} | {s8:31s}"
            )

    print_dir_block(
        "IS WALK-FORWARD OOF (2010-2019)",
        df_wf,
        {
            "LGBM_S10": p_s10_wf[wf_mask],
            "LGBM_S1": p_s1_wf[wf_mask],
            "Logistic": p_log_wf[wf_mask],
            "AlwaysUp": np.full(len(df_wf), 0.51),
        },
    )

    print_dir_block(
        "SEALED OUT-OF-SAMPLE (2020-2026)",
        df_oos,
        {
            "LGBM_S10": p_s10_oos,
            "LGBM_S1": p_s1_oos,
            "Logistic": p_log_oos,
            "AlwaysUp": np.full(len(df_oos), 0.51),
        },
    )

    # Check Open[t+1] execution gap sanity on OOS LGBM_S10
    bps_open_oos = df_oos["y_bps_open"].to_numpy()
    gap_pfs = []
    for ph in range(HORIZON):
        idx = np.arange(ph, len(df_oos), HORIZON)
        side = np.where(p_s10_oos[idx] >= 0.5, 1.0, -1.0)
        gap_pfs.append(calc_pf(side * bps_open_oos[idx] - COST_1X_BPS))
    log(f"  [Execution Sanity Open[t+1] OOS LGBM_S10 Cut0.00]: mean PF_1x={np.mean(gap_pfs):.3f} (pass {sum(x>1 for x in gap_pfs)}/10 phases)")

    # Quantile Calibration Tables
    log("\n--- QUANTILE TARGET BAND CALIBRATION (q10 / q50 / q90 in ATR Units) ---")
    for label, d_ev, q10, q50, q90 in [
        ("IS-WF LGBM_S10", df_wf, q10_s10_wf[wf_mask], q50_s10_wf[wf_mask], q90_s10_wf[wf_mask]),
        ("OOS   LGBM_S10", df_oos, q10_s10_oos, q50_s10_oos, q90_s10_oos),
        ("OOS   LGBM_S1 ", df_oos, q10_s1_oos, q50_s1_oos, q90_s1_oos),
    ]:
        qs = eval_phases_quantile(d_ev, q10, q50, q90)
        log(
            f"  {label:15s}: <q10={qs['below10']:4.1f}% | in[q10,q90]={qs['in_80']:4.1f}% (ideal 80%) | >q90={qs['above90']:4.1f}% | "
            f"cross={qs['cross%']:4.1f}% | MAE(q50)={qs['mae_q50']:.4f} vs MAE(0)={qs['mae_0']:.4f} (skill={qs['skill%']:+.2f}%) | MedWidth={qs['width_atr']:.2f} ATR"
        )

    # Top 12 Feature Importances
    log("\n--- TOP 12 FEATURE IMPORTANCES (Gain — Final IS LGBM_S10 Classifier) ---")
    imp = pd.Series(final_dir_s10.booster_.feature_importance(importance_type="gain"), index=feat_cols).sort_values(ascending=False)
    tot_imp = float(imp.sum())
    for k, v in imp.head(12).items():
        log(f"  {k:16s}: {100.0 * v / tot_imp:5.2f}%")

    # Save OOS Phase 0 predictions & print last 12 blocks in 2026-01
    ph0_idx = np.arange(0, len(df_oos), HORIZON)
    df_ph0 = df_oos.iloc[ph0_idx].copy()
    df_ph0["p_up_s10"] = p_s10_oos[ph0_idx]
    df_ph0["pred_dir"] = np.where(df_ph0["p_up_s10"] >= 0.5, "UP", "DN")
    df_ph0["q10_atr"] = np.minimum(q10_s10_oos[ph0_idx], q90_s10_oos[ph0_idx])
    df_ph0["q50_atr"] = q50_s10_oos[ph0_idx]
    df_ph0["q90_atr"] = np.maximum(q10_s10_oos[ph0_idx], q90_s10_oos[ph0_idx])
    df_ph0["q10_px"] = df_ph0["Close"] + df_ph0["q10_atr"] * df_ph0["atr14"]
    df_ph0["q50_px"] = df_ph0["Close"] + df_ph0["q50_atr"] * df_ph0["atr14"]
    df_ph0["q90_px"] = df_ph0["Close"] + df_ph0["q90_atr"] * df_ph0["atr14"]
    df_ph0["hit_dir"] = ((df_ph0["p_up_s10"] >= 0.5).astype(int) == df_ph0["y_up"])
    df_ph0["in_band"] = (df_ph0["close_fwd10"] >= df_ph0["q10_px"]) & (df_ph0["close_fwd10"] <= df_ph0["q90_px"])

    cols_csv = ["dt_utc", "Close", "atr14", "p_up_s10", "pred_dir", "q10_px", "q50_px", "q90_px", "close_fwd10", "y_bps", "hit_dir", "in_band"]
    df_ph0[cols_csv].to_csv(OOS_CSV_PATH, index=False)

    log("\n--- SAMPLE LAST 12 NON-OVERLAPPING 10-BAR BLOCKS (Phase 0, 2026-01) ---")
    log(f"  {'dt_utc':19s} {'Close':>8s} {'ATR':>6s} {'P(Up)':>6s} {'Dir':>3s} {'q50_px':>8s} {'Band [q10 .. q90]':>19s} {'Actual':>8s} {'Hit':>4s} {'In80':>4s}")
    for r in df_ph0.tail(12).itertuples():
        band = f"[{r.q10_px:7.1f}..{r.q90_px:7.1f}]"
        log(
            f"  {str(r.dt_utc):19s} {r.Close:8.2f} {r.atr14:6.2f} {r.p_up_s10:6.3f} {r.pred_dir:>3s} "
            f"{r.q50_px:8.2f} {band:>19s} {r.close_fwd10:8.2f} {str(r.hit_dir):>4s} {str(r.in_band):>4s}"
        )

    # Save models & report
    joblib.dump(
        {
            "horizon": HORIZON,
            "features": feat_cols,
            "dir_s10": final_dir_s10,
            "q10": final_q10_s10,
            "q50": final_q50_s10,
            "q90": final_q90_s10,
        },
        MODEL_PATH,
    )
    log(f"\nCompleted in {time.time() - t0:.1f}s | Saved models -> {MODEL_PATH}")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
