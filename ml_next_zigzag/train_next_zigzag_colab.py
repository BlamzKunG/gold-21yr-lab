#!/usr/bin/env python3
"""
ML Next ZigZag (M15, 4.0 ATR) + 50-Path Conditional Analog Fan — Colab Benchmark
- Strict IS (2004-2019) 5-fold Expanding Purged Walk-Forward CV (purge=20 legs)
- Sealed OOS (2020-2026) evaluated ONCE using final IS-trained models
- Benchmarks LightGBM vs Naive Historical-Median Baseline, Logistic, PullbackFrac-Only,
  and 50-Path Conditional Analog Fan vs Random Unconditional 50 Paths.
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

WORK_DIR = "/content" if os.path.exists("/content/zz_on_confirm.parquet") else os.path.dirname(os.path.abspath(__file__))
CONF_PATH = os.path.join(WORK_DIR, "zz_on_confirm.parquet")
MID_PATH = os.path.join(WORK_DIR, "zz_mid_leg.parquet")
JAN_PATH = os.path.join(WORK_DIR, "m15_2026_jan.parquet")
REPORT_PATH = os.path.join(WORK_DIR, "zz_report.txt")
MODEL_PATH = os.path.join(WORK_DIR, "zz_models.joblib")
PLOT_PATH = os.path.join(WORK_DIR, "sample_next_zigzag_2026.png")

COST_1X_BPS = 1.5
COST_2X_BPS = 3.0
PURGE_LEGS = 20

WF_FOLDS = [
    (2010, 2011),
    (2012, 2013),
    (2014, 2015),
    (2016, 2017),
    (2018, 2019),
]

FEAT_COLS = [
    # Causal ZigZag history & current leg state
    "zz_dir",
    "prev_leg1_atr", "prev_leg1_bars",
    "prev_leg2_atr", "prev_leg2_bars",
    "prev_leg3_atr", "prev_leg3_bars",
    "retrace_12", "retrace_23",
    "speed_1", "speed_2", "struct_break_atr",
    "cur_leg_atr", "cur_leg_bars", "bars_since_ext",
    "pullback_atr", "pullback_frac",
    # Direction-aligned M15 / H1 / D1 regime & momentum
    "dir_ema20", "dir_ema50", "dir_ema200",
    "dir_h1_ema50", "dir_d1_dist",
    "dir_body_atr", "dir_rsi14", "dir_rsi2",
    "eff12", "eff24", "h1_eff12",
    "atr5_50", "atr_pct", "bb_width20", "rng_atr", "vol_ratio",
    "m15_h1_atr", "m15_d1_atr",
    # Calendar UTC
    "hr_sin", "hr_cos", "dow_sin", "dow_cos", "is_mon", "is_fri",
]

ANALOG_COLS = [
    "prev_leg1_atr", "prev_leg1_bars", "prev_leg2_atr", "retrace_12", "speed_1",
    "struct_break_atr", "cur_leg_atr", "cur_leg_bars", "dir_ema50", "dir_h1_ema50",
    "dir_rsi14", "eff24", "h1_eff12", "atr5_50", "m15_h1_atr", "hr_sin", "hr_cos",
]


def make_lgb_clf() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        max_depth=3,
        num_leaves=7,
        min_child_samples=80,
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


def make_lgb_q(alpha: float) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        max_depth=3,
        num_leaves=7,
        min_child_samples=80,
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


def eval_clf(y_true: np.ndarray, p: np.ndarray) -> str:
    acc = 100.0 * float(((p >= 0.5).astype(int) == y_true).mean())
    auc = float(roc_auc_score(y_true, p))
    br = float(brier_score_loss(y_true, p))
    return f"Acc={acc:5.2f}% | AUC={auc:.4f} | Brier={br:.4f}"


def eval_quantiles(y_true: np.ndarray, qmap: dict, const_med: float, log_space: bool = False) -> dict:
    def inv(x):
        return np.maximum(0.0, np.expm1(x)) if log_space else np.maximum(0.0, x)

    yt = inv(y_true) if log_space else y_true
    q10 = inv(qmap[0.10])
    q25 = inv(qmap[0.25])
    q50 = inv(qmap[0.50])
    q75 = inv(qmap[0.75])
    q90 = inv(qmap[0.90])
    base = float(np.expm1(const_med)) if log_space else float(const_med)

    cross = 100.0 * float(((q10 > q25) | (q25 > q50) | (q50 > q75) | (q75 > q90)).mean())
    lo80, hi80 = np.minimum(q10, q90), np.maximum(q10, q90)
    lo50, hi50 = np.minimum(q25, q75), np.maximum(q25, q75)

    in50 = 100.0 * float(((yt >= lo50) & (yt <= hi50)).mean())
    in80 = 100.0 * float(((yt >= lo80) & (yt <= hi80)).mean())
    mae_m = float(np.abs(yt - q50).mean())
    mae_b = float(np.abs(yt - base).mean())
    skill = 100.0 * (1.0 - mae_m / mae_b) if mae_b > 0 else 0.0
    return {
        "mae": mae_m, "mae_base": mae_b, "skill%": skill,
        "in50%": in50, "in80%": in80, "cross%": cross,
        "med_pred": float(np.median(q50)), "med_true": float(np.median(yt)),
    }


def main():
    t0 = time.time()
    lines = []

    def log(msg: str = ""):
        lines.append(msg)
        print(msg)

    df_conf = pd.read_parquet(CONF_PATH).sort_values("bar_idx").reset_index(drop=True)
    df_mid = pd.read_parquet(MID_PATH).sort_values("bar_idx").reset_index(drop=True)
    df_jan = pd.read_parquet(JAN_PATH).sort_values("bar_idx").reset_index(drop=True)

    c_is = df_conf[df_conf["dt_utc"] < pd.Timestamp("2020-01-01")].reset_index(drop=True)
    c_oos = df_conf[df_conf["dt_utc"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)

    m_is = df_mid[df_mid["dt_utc"] < pd.Timestamp("2020-01-01")].reset_index(drop=True)
    m_oos = df_mid[df_mid["dt_utc"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)

    log("=============================================================================")
    log("ML NEXT ZIGZAG (M15, 4.0 ATR) + 50-PATH ANALOG FAN — COLAB BENCHMARK")
    log("=============================================================================")
    log(f"Features: {len(FEAT_COLS)} strictly causal scale-invariant features | Purge={PURGE_LEGS} legs")
    log(f"OnConfirm: IS={len(c_is):,} ({c_is['dt_utc'].min().date()}->{c_is['dt_utc'].max().date()}) | OOS={len(c_oos):,} ({c_oos['dt_utc'].min().date()}->{c_oos['dt_utc'].max().date()})")
    log(f"MidLeg   : IS={len(m_is):,} | OOS={len(m_oos):,} (first bar in leg with pullback_frac >= 0.30)")
    log(
        f"IS OnConfirm Ground Truth: turned={100*c_is['y_turned'].mean():.1f}% | "
        f"med_ext={c_is['y_ext_atr'].median():.2f} ATR | med_bars_p1={c_is['y_bars_p1'].median():.0f} | "
        f"med_leg2={c_is['y_leg2_atr'].median():.2f} ATR ({c_is['y_bars_p2'].median():.0f} bars = {c_is['y_bars_p2'].median()*0.25:.1f}h)"
    )
    log(
        f"OOS OnConfirm Ground Truth: turned={100*c_oos['y_turned'].mean():.1f}% | "
        f"med_ext={c_oos['y_ext_atr'].median():.2f} ATR | med_bars_p1={c_oos['y_bars_p1'].median():.0f} | "
        f"med_leg2={c_oos['y_leg2_atr'].median():.2f} ATR ({c_oos['y_bars_p2'].median():.0f} bars = {c_oos['y_bars_p2'].median()*0.25:.1f}h)"
    )

    # =========================================================================
    # PART 1: OnConfirm 2-Leg Next ZigZag Models (IS-WF & OOS)
    # =========================================================================
    Xc_is = c_is[FEAT_COLS].to_numpy(dtype=np.float32)
    Xc_oos = c_oos[FEAT_COLS].to_numpy(dtype=np.float32)
    c_yrs = c_is["dt_utc"].dt.year.to_numpy()

    y_targets_is = {
        "y_ext_atr": c_is["y_ext_atr"].clip(0, 25).to_numpy(),
        "log_bars_p1": np.log1p(c_is["y_bars_p1"].clip(0, 500).to_numpy()),
        "y_leg2_atr": c_is["y_leg2_atr"].clip(0, 35).to_numpy(),
        "log_bars_p2": np.log1p(c_is["y_bars_p2"].clip(1, 500).to_numpy()),
    }
    y_targets_oos = {
        "y_ext_atr": c_oos["y_ext_atr"].to_numpy(),
        "log_bars_p1": np.log1p(c_oos["y_bars_p1"].to_numpy()),
        "y_leg2_atr": c_oos["y_leg2_atr"].to_numpy(),
        "log_bars_p2": np.log1p(c_oos["y_bars_p2"].to_numpy()),
    }

    y_turn_c_is = c_is["y_turned"].to_numpy()
    y_big_c_is = (c_is["y_ext_atr"] >= 2.0).astype(int).to_numpy()
    y_turn_c_oos = c_oos["y_turned"].to_numpy()
    y_big_c_oos = (c_oos["y_ext_atr"] >= 2.0).astype(int).to_numpy()

    wf_c_mask = np.zeros(len(c_is), dtype=bool)
    p_turn_lgb_wf = np.full(len(c_is), np.nan)
    p_turn_log_wf = np.full(len(c_is), np.nan)
    p_big_lgb_wf = np.full(len(c_is), np.nan)
    p_big_log_wf = np.full(len(c_is), np.nan)

    alphas = [0.10, 0.25, 0.50, 0.75, 0.90]
    q_wf = {tk: {a: np.full(len(c_is), np.nan) for a in alphas} for tk in y_targets_is}
    base_med_wf = {tk: np.full(len(c_is), np.nan) for tk in y_targets_is}

    for y0, y1 in WF_FOLDS:
        v_idx = np.flatnonzero((c_yrs >= y0) & (c_yrs <= y1))
        tr_end = int(v_idx[0]) - PURGE_LEGS
        tr_idx = np.arange(0, tr_end + 1)
        wf_c_mask[v_idx] = True

        # Classifiers
        p_turn_lgb_wf[v_idx] = make_lgb_clf().fit(Xc_is[tr_idx], y_turn_c_is[tr_idx]).predict_proba(Xc_is[v_idx])[:, 1]
        p_turn_log_wf[v_idx] = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(Xc_is[tr_idx], y_turn_c_is[tr_idx]).predict_proba(Xc_is[v_idx])[:, 1]
        p_big_lgb_wf[v_idx] = make_lgb_clf().fit(Xc_is[tr_idx], y_big_c_is[tr_idx]).predict_proba(Xc_is[v_idx])[:, 1]
        p_big_log_wf[v_idx] = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(Xc_is[tr_idx], y_big_c_is[tr_idx]).predict_proba(Xc_is[v_idx])[:, 1]

        # Quantile regressors
        for tk, yarr in y_targets_is.items():
            base_med_wf[tk][v_idx] = float(np.median(yarr[tr_idx]))
            for a in alphas:
                q_wf[tk][a][v_idx] = make_lgb_q(a).fit(Xc_is[tr_idx], yarr[tr_idx]).predict(Xc_is[v_idx])

    # Final IS Fit -> OOS
    fin_turn_c = make_lgb_clf().fit(Xc_is, y_turn_c_is)
    fin_turn_c_log = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(Xc_is, y_turn_c_is)
    fin_big_c = make_lgb_clf().fit(Xc_is, y_big_c_is)
    fin_big_c_log = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(Xc_is, y_big_c_is)

    p_turn_lgb_oos = fin_turn_c.predict_proba(Xc_oos)[:, 1]
    p_turn_log_oos = fin_turn_c_log.predict_proba(Xc_oos)[:, 1]
    p_big_lgb_oos = fin_big_c.predict_proba(Xc_oos)[:, 1]
    p_big_log_oos = fin_big_c_log.predict_proba(Xc_oos)[:, 1]

    fin_q_models = {tk: {} for tk in y_targets_is}
    q_oos = {tk: {} for tk in y_targets_is}
    base_med_is = {}
    for tk, yarr in y_targets_is.items():
        base_med_is[tk] = float(np.median(yarr))
        for a in alphas:
            m = make_lgb_q(a).fit(Xc_is, yarr)
            fin_q_models[tk][a] = m
            q_oos[tk][a] = m.predict(Xc_oos)

    log("\n--- PART 1A: ON-CONFIRM CLASSIFIERS (P(Already Turned) & P(Ext >= 2.0 ATR)) ---")
    for label, yt, plgb, plog in [
        ("IS-WF P(Turned)   ", y_turn_c_is[wf_c_mask], p_turn_lgb_wf[wf_c_mask], p_turn_log_wf[wf_c_mask]),
        ("OOS   P(Turned)   ", y_turn_c_oos,           p_turn_lgb_oos,           p_turn_log_oos),
        ("IS-WF P(Ext>=2ATR)", y_big_c_is[wf_c_mask],  p_big_lgb_wf[wf_c_mask],  p_big_log_wf[wf_c_mask]),
        ("OOS   P(Ext>=2ATR)", y_big_c_oos,            p_big_lgb_oos,            p_big_log_oos),
    ]:
        br_const = float(brier_score_loss(yt, np.full(len(yt), yt.mean())))
        log(f"  {label} | BaseRate={100*yt.mean():4.1f}% (Brier={br_const:.4f})")
        log(f"    LGBM    : {eval_clf(yt, plgb)}")
        log(f"    Logistic: {eval_clf(yt, plog)}")

    log("\n--- PART 1B: ON-CONFIRM 2-LEG QUANTILE FORECASTS (ML q50 vs Constant Median Baseline) ---")
    for tk, log_sp, unit in [
        ("y_ext_atr", False, "ATR"),
        ("log_bars_p1", True, "bars"),
        ("y_leg2_atr", False, "ATR"),
        ("log_bars_p2", True, "bars"),
    ]:
        # IS-WF
        q_sub_wf = {a: q_wf[tk][a][wf_c_mask] for a in alphas}
        yt_wf_raw = c_is[tk.replace("log_", "y_")].to_numpy()[wf_c_mask] if not log_sp else y_targets_is[tk][wf_c_mask]
        bm_wf = float(np.median(base_med_wf[tk][wf_c_mask]))
        r_wf = eval_quantiles(yt_wf_raw, q_sub_wf, bm_wf, log_space=log_sp)
        # OOS
        yt_oos = y_targets_oos[tk]
        r_oos = eval_quantiles(yt_oos, q_oos[tk], base_med_is[tk], log_space=log_sp)
        log(f"  [{tk:12s} ({unit})]")
        log(f"    IS-WF: MAE={r_wf['mae']:6.3f} vs Base={r_wf['mae_base']:6.3f} (Skill={r_wf['skill%']:+5.2f}%) | in50={r_wf['in50%']:4.1f}% | in80={r_wf['in80%']:4.1f}% | cross={r_wf['cross%']:4.1f}%")
        log(f"    OOS  : MAE={r_oos['mae']:6.3f} vs Base={r_oos['mae_base']:6.3f} (Skill={r_oos['skill%']:+5.2f}%) | in50={r_oos['in50%']:4.1f}% | in80={r_oos['in80%']:4.1f}% | cross={r_oos['cross%']:4.1f}%")

    # Conditional check on OOS extending legs (y_turned == 0)
    ext_mask = (y_turn_c_oos == 0)
    mae_ext_m = float(np.abs(c_oos.loc[ext_mask, "y_ext_atr"] - np.maximum(0.0, q_oos["y_ext_atr"][0.50][ext_mask])).mean())
    mae_ext_b = float(np.abs(c_oos.loc[ext_mask, "y_ext_atr"] - c_is.loc[c_is["y_turned"] == 0, "y_ext_atr"].median()).mean())
    log(f"  [OOS Extending-Only (y_turned==0, n={ext_mask.sum()}) y_ext_atr]: MAE={mae_ext_m:.3f} vs CondMedBase={mae_ext_b:.3f} (Skill={100*(1-mae_ext_m/mae_ext_b):+.2f}%)")

    # =========================================================================
    # PART 2: MidLeg Turning-Point Classifier (pullback_frac >= 0.30) + Trading Reality Check
    # =========================================================================
    Xm_is = m_is[FEAT_COLS].to_numpy(dtype=np.float32)
    Xm_oos = m_oos[FEAT_COLS].to_numpy(dtype=np.float32)
    ym_is = m_is["y_turned"].to_numpy()
    ym_oos = m_oos["y_turned"].to_numpy()
    m_yrs = m_is["dt_utc"].dt.year.to_numpy()

    wf_m_mask = np.zeros(len(m_is), dtype=bool)
    pm_lgb_wf = np.full(len(m_is), np.nan)
    pm_log_wf = np.full(len(m_is), np.nan)
    pm_pb_wf = np.full(len(m_is), np.nan)
    pb_col_idx = FEAT_COLS.index("pullback_frac")

    for y0, y1 in WF_FOLDS:
        v_idx = np.flatnonzero((m_yrs >= y0) & (m_yrs <= y1))
        tr_end = int(v_idx[0]) - PURGE_LEGS
        tr_idx = np.arange(0, tr_end + 1)
        wf_m_mask[v_idx] = True

        pm_lgb_wf[v_idx] = make_lgb_clf().fit(Xm_is[tr_idx], ym_is[tr_idx]).predict_proba(Xm_is[v_idx])[:, 1]
        pm_log_wf[v_idx] = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(Xm_is[tr_idx], ym_is[tr_idx]).predict_proba(Xm_is[v_idx])[:, 1]
        pm_pb_wf[v_idx] = LogisticRegression(C=1.0).fit(Xm_is[tr_idx, pb_col_idx : pb_col_idx + 1], ym_is[tr_idx]).predict_proba(Xm_is[v_idx, pb_col_idx : pb_col_idx + 1])[:, 1]

    fin_mid_lgb = make_lgb_clf().fit(Xm_is, ym_is)
    fin_mid_log = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=500))]).fit(Xm_is, ym_is)
    fin_mid_pb = LogisticRegression(C=1.0).fit(Xm_is[:, pb_col_idx : pb_col_idx + 1], ym_is)

    pm_lgb_oos = fin_mid_lgb.predict_proba(Xm_oos)[:, 1]
    pm_log_oos = fin_mid_log.predict_proba(Xm_oos)[:, 1]
    pm_pb_oos = fin_mid_pb.predict_proba(Xm_oos[:, pb_col_idx : pb_col_idx + 1])[:, 1]

    log("\n--- PART 2A: MID-LEG TURNING-POINT CLASSIFIER P(Turned) (pullback >= 0.30*4ATR) ---")
    for tag, yt, plgb, plog, ppb in [
        ("IS-WF (2010-2019)", ym_is[wf_m_mask], pm_lgb_wf[wf_m_mask], pm_log_wf[wf_m_mask], pm_pb_wf[wf_m_mask]),
        ("OOS   (2020-2026)", ym_oos,           pm_lgb_oos,           pm_log_oos,           pm_pb_oos),
    ]:
        log(f"  [{tag}] BaseRate P(Turned)={100*yt.mean():.1f}% (n={len(yt):,})")
        log(f"    LGBM        : {eval_clf(yt, plgb)}")
        log(f"    Logistic    : {eval_clf(yt, plog)}")
        log(f"    PullbackOnly: {eval_clf(yt, ppb)}")

    log("\n--- PART 2B: MID-LEG TRADING REALITY CHECK (Causal Exit at Next ZZ Confirm) ---")
    # y_net_confirm_bps is PnL in bps when following cur_dir until next ZZ confirmation!
    # So Fade (betting reversal) gets -y_net_confirm_bps!
    for tag, df_ev, p_arr in [
        ("IS-WF", m_is[wf_m_mask], pm_lgb_wf[wf_m_mask]),
        ("OOS  ", m_oos,           pm_lgb_oos),
    ]:
        bps_follow = df_ev["y_net_confirm_bps"].to_numpy()
        for mode_lbl, mask, sign in [
            ("Follow All (Baseline)", np.ones(len(p_arr), dtype=bool), +1.0),
            ("Follow P(Turn)<=0.35 ", p_arr <= 0.35, +1.0),
            ("Follow P(Turn)<=0.30 ", p_arr <= 0.30, +1.0),
            ("Fade   P(Turn)>=0.65 ", p_arr >= 0.65, -1.0),
            ("Fade   P(Turn)>=0.70 ", p_arr >= 0.70, -1.0),
        ]:
            cnt = int(mask.sum())
            if cnt < 10:
                log(f"  {tag} | {mode_lbl}: n={cnt} (too few)")
                continue
            raw = sign * bps_follow[mask]
            r1 = raw - COST_1X_BPS
            r2 = raw - COST_2X_BPS
            wr1 = 100.0 * float((r1 > 0).mean())
            log(f"  {tag} | {mode_lbl}: n={cnt:5d} | WR1x={wr1:5.1f}% | PFraw={calc_pf(raw):4.2f} | PF1x={calc_pf(r1):4.2f} | PF2x={calc_pf(r2):4.2f} | mean1x={r1.mean():+6.2f} bps")

    # =========================================================================
    # PART 3: 50-Path Conditional Historical Analog ZigZag Fan (Query IS Bank Only!)
    # =========================================================================
    log("\n--- PART 3: 50-PATH CONDITIONAL ANALOG ZIGZAG FAN vs RANDOM 50 PATHS (OOS 2020-2026) ---")
    sc_an = StandardScaler()
    Xa_is = sc_an.fit_transform(c_is[ANALOG_COLS].to_numpy(dtype=np.float32))
    Xa_oos = sc_an.transform(c_oos[ANALOG_COLS].to_numpy(dtype=np.float32))
    nn = NearestNeighbors(n_neighbors=50, metric="euclidean", n_jobs=-1)
    nn.fit(Xa_is)
    _, nbr_idx = nn.kneighbors(Xa_oos)  # shape (len(c_oos), 50)

    # Random unconditional 50 paths from IS for honest comparison
    rng = np.random.default_rng(42)
    rand_idx = rng.integers(0, len(c_is), size=nbr_idx.shape)

    is_ext = c_is["y_ext_atr"].to_numpy()
    is_l2 = c_is["y_leg2_atr"].to_numpy()
    is_b1 = c_is["y_bars_p1"].to_numpy()
    is_b2 = c_is["y_bars_p2"].to_numpy()
    is_net2 = is_ext - is_l2  # net displacement at P_next2 from ext_px along zz_dir

    oos_ext = c_oos["y_ext_atr"].to_numpy()
    oos_l2 = c_oos["y_leg2_atr"].to_numpy()
    oos_net2 = oos_ext - oos_l2

    for tname, is_vec, oos_vec, lgb_q in [
        ("Leg1 Ext (ATR) ", is_ext, oos_ext, q_oos["y_ext_atr"]),
        ("Leg2 Rev (ATR) ", is_l2,  oos_l2,  q_oos["y_leg2_atr"]),
        ("P_next2 Net ATR", is_net2, oos_net2, None),
    ]:
        # Conditional K=50 fan
        fan_vals = is_vec[nbr_idx]  # (N_oos, 50)
        f_q10, f_q50, f_q90 = np.percentile(fan_vals, [10, 50, 90], axis=1)
        f_mae = float(np.abs(oos_vec - f_q50).mean())
        f_in80 = 100.0 * float(((oos_vec >= f_q10) & (oos_vec <= f_q90)).mean())

        # Random 50 paths
        rnd_vals = is_vec[rand_idx]
        r_q10, r_q50, r_q90 = np.percentile(rnd_vals, [10, 50, 90], axis=1)
        r_mae = float(np.abs(oos_vec - r_q50).mean())
        r_in80 = 100.0 * float(((oos_vec >= r_q10) & (oos_vec <= r_q90)).mean())

        skill_vs_rnd = 100.0 * (1.0 - f_mae / r_mae) if r_mae > 0 else 0.0
        extra = ""
        if lgb_q is not None:
            l_mae = float(np.abs(oos_vec - np.maximum(0.0, lgb_q[0.50])).mean())
            extra = f" | LGBM_q50 MAE={l_mae:.3f}"
        log(f"  {tname}: CondFan50 MAE={f_mae:.3f} (in80={f_in80:4.1f}%) vs Rand50 MAE={r_mae:.3f} (in80={r_in80:4.1f}%) -> Skill={skill_vs_rnd:+5.2f}%{extra}")

    # =========================================================================
    # PART 4: Top 12 Feature Importances + Render 3-Panel Visual Proof PNG (2026-01)
    # =========================================================================
    log("\n--- PART 4: TOP 12 FEATURE IMPORTANCES (Gain) ---")
    for label, mdl in [("MidLeg P(Turned)  ", fin_mid_lgb), ("OnConf y_leg2 q50 ", fin_q_models["y_leg2_atr"][0.50])]:
        imp = pd.Series(mdl.booster_.feature_importance(importance_type="gain"), index=FEAT_COLS).sort_values(ascending=False)
        tot = float(imp.sum())
        top_str = ", ".join(f"{k}({100*v/tot:.1f}%)" for k, v in imp.head(8).items())
        log(f"  {label}: {top_str}")

    # Visual Chart: 3 sample OnConfirm moments inside 2026-01
    jan_min_idx = int(df_jan["bar_idx"].min())
    jan_max_idx = int(df_jan["bar_idx"].max())
    jan_events = c_oos[(c_oos["bar_idx"] >= jan_min_idx + 80) & (c_oos["bar_idx"] <= jan_max_idx - 120)].copy()

    if len(jan_events) >= 3:
        pick_positions = [int(len(jan_events) * f) for f in (0.20, 0.50, 0.80)]
        fig, axes = plt.subplots(3, 1, figsize=(13, 12), facecolor="#12161c")
        jan_lookup = df_jan.set_index("bar_idx")

        for ax, pos in zip(axes, pick_positions):
            ev = jan_events.iloc[pos]
            oos_row_i = int(ev.name)  # index in c_oos
            t_bar = int(ev["bar_idx"])
            zz_d = float(ev["zz_dir"])
            atr_t = float(ev["atr14"])
            ext_px = float(ev["ext_px"])
            piv_px = float(ev["piv_px"])
            piv_b = int(ev["piv_bar"])
            close_t = float(ev["Close"])

            ax.set_facecolor("#12161c")
            # Past 60 bars and Future 80 bars
            past_sl = df_jan[(df_jan["bar_idx"] >= t_bar - 60) & (df_jan["bar_idx"] <= t_bar)]
            fut_sl = df_jan[(df_jan["bar_idx"] >= t_bar) & (df_jan["bar_idx"] <= t_bar + 80)]

            # Plot past close (white) & future actual close (dashed cyan)
            ax.plot(past_sl["bar_idx"] - t_bar, past_sl["Close"], color="#d8dee9", lw=1.4, label="Past M15 Close")
            ax.plot(fut_sl["bar_idx"] - t_bar, fut_sl["Close"], color="#88c0d0", lw=1.2, ls="--", alpha=0.85, label="Actual Future")

            # Past confirmed ZigZag leg into current anchor
            ax.plot([piv_b - t_bar, 0], [piv_px, close_t], color="#ebcb8b", lw=2.0, label="Confirmed ZZ Leg")
            ax.axvline(0, color="#4c566a", ls=":", lw=1.0)

            # 50 Conditional Analog Fan ZigZag paths (translucent)
            nb = nbr_idx[oos_row_i]
            for k_i in nb:
                b1 = float(is_b1[k_i])
                b2 = float(is_b2[k_i])
                p1 = ext_px + zz_d * float(is_ext[k_i]) * atr_t
                p2 = p1 - zz_d * float(is_l2[k_i]) * atr_t
                ax.plot([0, b1, b1 + b2], [close_t, p1, p2], color="#a3be8c" if zz_d > 0 else "#bf616a", lw=0.7, alpha=0.14)

            # Bold ML Next ZigZag 2-Leg (q50) + [q25..q75] boxes
            ml_ext25 = max(0.0, float(q_oos["y_ext_atr"][0.25][oos_row_i]))
            ml_ext50 = max(0.0, float(q_oos["y_ext_atr"][0.50][oos_row_i]))
            ml_ext75 = max(0.0, float(q_oos["y_ext_atr"][0.75][oos_row_i]))
            ml_b1_50 = max(1.0, float(np.expm1(q_oos["log_bars_p1"][0.50][oos_row_i])))
            ml_b1_25 = max(0.0, float(np.expm1(q_oos["log_bars_p1"][0.25][oos_row_i])))
            ml_b1_75 = max(ml_b1_25 + 1.0, float(np.expm1(q_oos["log_bars_p1"][0.75][oos_row_i])))

            ml_l2_25 = max(4.0, float(q_oos["y_leg2_atr"][0.25][oos_row_i]))
            ml_l2_50 = max(4.0, float(q_oos["y_leg2_atr"][0.50][oos_row_i]))
            ml_l2_75 = max(4.0, float(q_oos["y_leg2_atr"][0.75][oos_row_i]))
            ml_b2_50 = max(2.0, float(np.expm1(q_oos["log_bars_p2"][0.50][oos_row_i])))
            ml_b2_25 = max(1.0, float(np.expm1(q_oos["log_bars_p2"][0.25][oos_row_i])))
            ml_b2_75 = max(ml_b2_25 + 2.0, float(np.expm1(q_oos["log_bars_p2"][0.75][oos_row_i])))

            p1_50 = ext_px + zz_d * ml_ext50 * atr_t
            p2_50 = p1_50 - zz_d * ml_l2_50 * atr_t

            # Shaded q25..q75 boxes for P_next and P_next2
            y1_lo = min(ext_px + zz_d * ml_ext25 * atr_t, ext_px + zz_d * ml_ext75 * atr_t)
            y1_hi = max(ext_px + zz_d * ml_ext25 * atr_t, ext_px + zz_d * ml_ext75 * atr_t)
            ax.add_patch(Rectangle((ml_b1_25, y1_lo), max(2.0, ml_b1_75 - ml_b1_25), max(atr_t * 0.5, y1_hi - y1_lo),
                                   facecolor="#ebcb8b", edgecolor="#ebcb8b", alpha=0.22, lw=1.0))

            y2_lo = min(p1_50 - zz_d * ml_l2_25 * atr_t, p1_50 - zz_d * ml_l2_75 * atr_t)
            y2_hi = max(p1_50 - zz_d * ml_l2_25 * atr_t, p1_50 - zz_d * ml_l2_75 * atr_t)
            ax.add_patch(Rectangle((ml_b1_50 + ml_b2_25, y2_lo), max(3.0, ml_b2_75 - ml_b2_25), max(atr_t * 0.5, y2_hi - y2_lo),
                                   facecolor="#d08770", edgecolor="#d08770", alpha=0.22, lw=1.0))

            ax.plot([0, ml_b1_50, ml_b1_50 + ml_b2_50], [close_t, p1_50, p2_50],
                    color="#ffcb6b", lw=2.5, marker="o", ms=5, label="ML Next ZigZag (q50)")

            # Actual ground-truth pivots P_next and P_next2
            act_b1 = int(ev["p1_bar"]) - t_bar
            act_b2 = int(ev["p2_bar"]) - t_bar
            ax.scatter([act_b1, act_b2], [float(ev["p1_px"]), float(ev["p2_px"])],
                       color="#00e5ff", s=45, zorder=6, label="Actual True Pivots")

            dir_s = "UP" if zz_d > 0 else "DN"
            ax.set_title(
                f"OOS 2026-01 OnConfirm @ {ev['dt_utc']} UTC | Leg={dir_s} | ATR={atr_t:.1f} | "
                f"P(Turned)={100*p_turn_lgb_oos[oos_row_i]:.1f}% | ML P1={p1_50:.1f} -> P2={p2_50:.1f}",
                color="#eceff4", fontsize=10, pad=6,
            )
            ax.tick_params(colors="#d8dee9", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#3b4252")
            ax.grid(color="#2e3440", alpha=0.5, lw=0.6)
            ax.set_xlim(-60, 80)
            if ax is axes[0]:
                ax.legend(loc="upper left", fontsize=8, facecolor="#1d222b", edgecolor="#3b4252", labelcolor="#eceff4", ncol=3)

        plt.tight_layout()
        fig.savefig(PLOT_PATH, dpi=130, facecolor="#12161c")
        plt.close(fig)
        log(f"\nSaved visual chart -> {PLOT_PATH}")

    joblib.dump(
        {
            "features": FEAT_COLS,
            "analog_cols": ANALOG_COLS,
            "on_confirm_turn": fin_turn_c,
            "on_confirm_bigext": fin_big_c,
            "on_confirm_q": fin_q_models,
            "mid_leg_turn": fin_mid_lgb,
        },
        MODEL_PATH,
    )
    log(f"Completed in {time.time() - t0:.1f}s | Saved models -> {MODEL_PATH}")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
