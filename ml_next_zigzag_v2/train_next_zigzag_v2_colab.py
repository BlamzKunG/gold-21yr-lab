#!/usr/bin/env python3
"""
ML Next ZigZag v2 — Colab Head-to-Head Benchmark (v1 41f vs v2 64f + Hurdle + Calibration + Ensemble)
Strictly causal IS (2004-2019) | Zero OOS tuning on OOS (2020-2026).
"""
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V1_FEATS = [
    "zz_dir",
    "prev_leg1_atr", "prev_leg1_bars", "prev_leg2_atr", "prev_leg2_bars",
    "prev_leg3_atr", "prev_leg3_bars", "retrace_12", "retrace_23",
    "speed_1", "speed_2", "struct_break_atr",
    "cur_leg_atr", "cur_leg_bars", "bars_since_ext", "pullback_atr", "pullback_frac",
    "dir_ema20", "dir_ema50", "dir_ema200", "dir_h1_ema50", "dir_d1_dist",
    "dir_body_atr", "dir_rsi14", "dir_rsi2",
    "eff12", "eff24", "h1_eff12",
    "atr5_50", "atr_pct", "bb_width20", "rng_atr", "vol_ratio",
    "m15_h1_atr", "m15_d1_atr",
    "hr_sin", "hr_cos", "dow_sin", "dow_cos", "is_mon", "is_fri",
]

V2_NEW_FEATS = [
    # +12 Price Structure, Liquidity Pools & Rejection Microstructure
    "ahead_d1_lvl", "behind_d1_lvl", "ahead_w1_lvl", "ahead_h8_lvl", "ahead_h24_lvl",
    "dist_prev_same_piv", "dist_prev2_same_piv", "swept_recent_piv", "piv_cluster_cnt",
    "dir_rej_wick", "dir_close_pos", "ext_bar_rej_wick",
    # +11 H1 Causal ZigZag + H4 Trend + IS Session Vol Clock
    "h1_zz_dir", "m15_h1_aligned", "h1_cur_leg_atr", "h1_pullback_frac",
    "h1_prev_leg1_atr", "h1_bars_since_piv", "dir_h1_ema200", "dir_h1_ret24",
    "exp_vol_next2h", "exp_vol_next6h", "vol_accel_2h_6h",
]

V2_FEATS = V1_FEATS + V2_NEW_FEATS
assert len(V1_FEATS) == 41 and len(V2_FEATS) == 64

PURGE_LEGS = 20
WF_YEARS = [(2010, 2011), (2012, 2013), (2014, 2015), (2016, 2017), (2018, 2019)]


def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def make_lgb_clf():
    return lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )


def make_lgb_q(alpha: float):
    return lgb.LGBMRegressor(
        objective="quantile", alpha=alpha,
        n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )


def make_xgb_clf():
    return xgb.XGBClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=4, min_child_weight=60,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=8.0,
        tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=-1,
    )


def make_lr_clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=500))


def wf_clf_eval(df_is: pd.DataFrame, df_oos: pd.DataFrame, feat_cols: list[str], y_col: str, kind: str):
    """Run expanding IS-WF (2010-2019) + OOS (2020-2026) and return logits + Platt calibration."""
    yr = df_is["dt_utc"].dt.year.to_numpy()
    oof_logits = np.full(len(df_is), np.nan)

    for y0, y1 in WF_YEARS:
        val_m = (yr >= y0) & (yr <= y1)
        val_idx = np.flatnonzero(val_m)
        if len(val_idx) == 0:
            continue
        tr_end = max(0, int(val_idx[0]) - PURGE_LEGS)
        tr_df = df_is.iloc[:tr_end]
        va_df = df_is.iloc[val_idx]
        X_tr, y_tr = tr_df[feat_cols].to_numpy(np.float32), tr_df[y_col].to_numpy(int)
        X_va = va_df[feat_cols].to_numpy(np.float32)

        if kind == "lgb":
            m = make_lgb_clf().fit(X_tr, y_tr)
            oof_logits[val_idx] = m.booster_.predict(X_va, raw_score=True)
        elif kind == "xgb":
            m = make_xgb_clf().fit(X_tr, y_tr)
            oof_logits[val_idx] = m.predict(X_va, output_margin=True)
        elif kind == "lr":
            m = make_lr_clf().fit(X_tr, y_tr)
            oof_logits[val_idx] = m.decision_function(X_va)

    # Full IS fit -> OOS
    X_full, y_full = df_is[feat_cols].to_numpy(np.float32), df_is[y_col].to_numpy(int)
    X_oos = df_oos[feat_cols].to_numpy(np.float32)
    if kind == "lgb":
        full_m = make_lgb_clf().fit(X_full, y_full)
        oos_logits = full_m.booster_.predict(X_oos, raw_score=True)
    elif kind == "xgb":
        full_m = make_xgb_clf().fit(X_full, y_full)
        oos_logits = full_m.predict(X_oos, output_margin=True)
    else:
        full_m = make_lr_clf().fit(X_full, y_full)
        oos_logits = full_m.decision_function(X_oos)

    # Strict IS-OOF Platt calibration
    ok = np.isfinite(oof_logits)
    platt = LogisticRegression(C=10.0)
    platt.fit(oof_logits[ok].reshape(-1, 1), df_is[y_col].to_numpy(int)[ok])
    pa = float(platt.coef_[0, 0])
    pb = float(platt.intercept_[0])
    return oof_logits, oos_logits, full_m, (pa, pb)


def clf_metrics(y_true, p):
    return (
        accuracy_score(y_true, p >= 0.5),
        roc_auc_score(y_true, p),
        brier_score_loss(y_true, p),
    )


def wf_quant_eval(df_is: pd.DataFrame, df_oos: pd.DataFrame, feat_cols: list[str], y_col: str,
                  is_log: bool = False, cond_mask_col: str | None = None):
    """Evaluate quantile [0.25, 0.50, 0.75] models on IS-WF and OOS."""
    if cond_mask_col is not None:
        df_is = df_is[df_is[cond_mask_col] == 0].reset_index(drop=True)
        df_oos = df_oos[df_oos[cond_mask_col] == 0].reset_index(drop=True)

    y_is_raw = df_is[y_col].to_numpy(float)
    y_oos_raw = df_oos[y_col].to_numpy(float)
    y_is_t = np.log1p(np.maximum(0.0, y_is_raw)) if is_log else y_is_raw

    yr = df_is["dt_utc"].dt.year.to_numpy()
    oof_q = {q: np.full(len(df_is), np.nan) for q in [0.25, 0.50, 0.75]}
    oof_base = np.full(len(df_is), np.nan)

    for y0, y1 in WF_YEARS:
        val_idx = np.flatnonzero((yr >= y0) & (yr <= y1))
        if len(val_idx) == 0:
            continue
        tr_end = max(0, int(val_idx[0]) - PURGE_LEGS)
        X_tr = df_is.iloc[:tr_end][feat_cols].to_numpy(np.float32)
        y_tr = y_is_t[:tr_end]
        X_va = df_is.iloc[val_idx][feat_cols].to_numpy(np.float32)
        oof_base[val_idx] = np.median(y_is_raw[:tr_end])
        for q in [0.25, 0.50, 0.75]:
            m = make_lgb_q(q).fit(X_tr, y_tr)
            oof_q[q][val_idx] = m.predict(X_va)

    # Full IS -> OOS
    X_full = df_is[feat_cols].to_numpy(np.float32)
    X_oos = df_oos[feat_cols].to_numpy(np.float32)
    oos_q = {}
    full_models = {}
    for q in [0.25, 0.50, 0.75]:
        m = make_lgb_q(q).fit(X_full, y_is_t)
        oos_q[q] = m.predict(X_oos)
        full_models[q] = m

    def summarize(y_true_raw, qdict, base_pred, mask=None):
        if mask is None:
            mask = np.ones(len(y_true_raw), dtype=bool)
        yt = y_true_raw[mask]
        q25 = qdict[0.25][mask]
        q50 = qdict[0.50][mask]
        q75 = qdict[0.75][mask]
        if is_log:
            p25 = np.expm1(np.maximum(0.0, q25))
            p50 = np.expm1(np.maximum(0.0, q50))
            p75 = np.expm1(np.maximum(0.0, q75))
        else:
            p25, p50, p75 = np.maximum(0.0, q25), np.maximum(0.0, q50), np.maximum(0.0, q75)
        lo = np.minimum(p25, p75)
        hi = np.maximum(p25, p75)
        mae_ml = float(np.mean(np.abs(yt - p50)))
        mae_b = float(np.mean(np.abs(yt - base_pred[mask])))
        skill = 100.0 * (1.0 - mae_ml / mae_b)
        in50 = 100.0 * float(np.mean((yt >= lo) & (yt <= hi)))
        cross = 100.0 * float(np.mean((p25 > p50) | (p50 > p75)))
        return mae_ml, mae_b, skill, in50, cross

    ok = np.isfinite(oof_q[0.50])
    is_res = summarize(y_is_raw, oof_q, oof_base, ok)
    oos_base = np.full(len(df_oos), float(np.median(y_is_raw)))
    oos_res = summarize(y_oos_raw, oos_q, oos_base)
    return is_res, oos_res, oos_q, full_models


def sample_quartiles_vec(u, q25, q50, q75, lo_clamp):
    u = np.clip(u, 0.05, 0.95)
    out = np.where(
        u < 0.25,
        q25 - (0.25 - u) * np.maximum(0.05, q50 - q25) / 0.25,
        np.where(
            u < 0.50,
            q25 + ((u - 0.25) / 0.25) * (q50 - q25),
            np.where(
                u < 0.75,
                q50 + ((u - 0.50) / 0.25) * (q75 - q50),
                q75 + (u - 0.75) * np.maximum(0.05, q75 - q50) / 0.25,
            ),
        ),
    )
    return np.maximum(lo_clamp, out)


def halton_seq(n: int, base: int) -> np.ndarray:
    res = np.zeros(n)
    for idx in range(1, n + 1):
        f, r, k = 1.0, 0.0, idx
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        res[idx - 1] = r
    return res


def eval_bimodal_correlated_fan(df_oos, p_turn, ext_c, b1_c, leg2_q, b2_q, priors, n_paths=50):
    """Compare v2 Bimodal Two-Branch Correlated Fan vs v1 Unimodal Independent Fan on OOS."""
    chol = np.array(priors["ext_branch_chol_4x4"], dtype=np.float64)
    rho_t = float(priors["turn_branch_corr_leg2_b2"])
    chol2 = np.array([[1.0, 0.0], [rho_t, np.sqrt(max(1e-6, 1.0 - rho_t * rho_t))]])

    u_raw = np.column_stack([halton_seq(n_paths, b) for b in [2, 3, 5, 7]])
    z_ind = norm.ppf(np.clip(u_raw, 0.01, 0.99))
    u_corr = norm.cdf(z_ind @ chol.T)
    u_corr2 = norm.cdf(z_ind[:, :2] @ chol2.T)

    y_ext = df_oos["y_ext_atr"].to_numpy(float)
    y_leg2 = df_oos["y_leg2_atr"].to_numpy(float)
    y_net2 = y_ext - y_leg2  # net signed move from ext_px to P_next2 in cur_dir units

    n = len(df_oos)
    med_ext_bi, med_net2_bi = np.zeros(n), np.zeros(n)
    in80_ext_bi, in80_net2_bi = np.zeros(n), np.zeros(n)
    med_ext_uni, med_net2_uni = np.zeros(n), np.zeros(n)
    in80_ext_uni, in80_net2_uni = np.zeros(n), np.zeros(n)

    for i in range(n):
        e25, e50, e75 = max(0.0, ext_c[0.25][i]), max(0.0, ext_c[0.50][i]), max(0.0, ext_c[0.75][i])
        e50, e75 = max(e25, e50), max(e50, e75)
        l25, l50, l75 = max(4.0, leg2_q[0.25][i]), max(4.0, leg2_q[0.50][i]), max(4.0, leg2_q[0.75][i])
        l50, l75 = max(l25, l50), max(l50, l75)

        # Unimodal independent fan (like v1)
        ue = sample_quartiles_vec(u_raw[:, 0], e25, e50, e75, 0.0)
        ul = sample_quartiles_vec(u_raw[:, 2], l25, l50, l75, 4.0)
        unet = ue - ul
        med_ext_uni[i] = np.median(ue)
        med_net2_uni[i] = np.median(unet)
        in80_ext_uni[i] = float(np.percentile(ue, 10) <= y_ext[i] <= np.percentile(ue, 90))
        in80_net2_uni[i] = float(np.percentile(unet, 10) <= y_net2[i] <= np.percentile(unet, 90))

        # Bimodal Two-Branch Correlated Fan (v2!)
        n_turn = int(round(n_paths * p_turn[i]))
        n_turn = max(0, min(n_paths, n_turn))
        n_ext = n_paths - n_turn

        be_list, bl_list = [], []
        if n_turn > 0:
            be_list.append(np.zeros(n_turn))
            bl_list.append(sample_quartiles_vec(u_corr2[:n_turn, 0], l25, l50, l75, 4.0))
        if n_ext > 0:
            be_list.append(sample_quartiles_vec(u_corr[:n_ext, 0], e25, e50, e75, 0.0))
            bl_list.append(sample_quartiles_vec(u_corr[:n_ext, 2], l25, l50, l75, 4.0))
        be = np.concatenate(be_list)
        bl = np.concatenate(bl_list)
        bnet = be - bl
        med_ext_bi[i] = np.median(be)
        med_net2_bi[i] = np.median(bnet)
        in80_ext_bi[i] = float(np.percentile(be, 10) <= y_ext[i] <= np.percentile(be, 90))
        in80_net2_bi[i] = float(np.percentile(bnet, 10) <= y_net2[i] <= np.percentile(bnet, 90))

    base_ext = float(np.mean(np.abs(y_ext - np.median(y_ext))))
    base_net2 = float(np.mean(np.abs(y_net2 - np.median(y_net2))))
    return {
        "uni_ext_mae": float(np.mean(np.abs(y_ext - med_ext_uni))),
        "bi_ext_mae": float(np.mean(np.abs(y_ext - med_ext_bi))),
        "uni_ext_in80": 100.0 * float(np.mean(in80_ext_uni)),
        "bi_ext_in80": 100.0 * float(np.mean(in80_ext_bi)),
        "uni_net2_mae": float(np.mean(np.abs(y_net2 - med_net2_uni))),
        "bi_net2_mae": float(np.mean(np.abs(y_net2 - med_net2_bi))),
        "uni_net2_in80": 100.0 * float(np.mean(in80_net2_uni)),
        "bi_net2_in80": 100.0 * float(np.mean(in80_net2_bi)),
        "base_ext_mae": base_ext,
        "base_net2_mae": base_net2,
    }


def make_visual_v2(df_jan, df_oos, p_turn, ext_c, b1_c, leg2_q, b2_q, priors, out_png):
    chol = np.array(priors["ext_branch_chol_4x4"], dtype=np.float64)
    rho_t = float(priors["turn_branch_corr_leg2_b2"])
    chol2 = np.array([[1.0, 0.0], [rho_t, np.sqrt(max(1e-6, 1.0 - rho_t * rho_t))]])
    n_paths = 24
    u_raw = np.column_stack([halton_seq(n_paths, b) for b in [2, 3, 5, 7]])
    z_ind = norm.ppf(np.clip(u_raw, 0.01, 0.99))
    u_corr = norm.cdf(z_ind @ chol.T)
    u_corr2 = norm.cdf(z_ind[:, :2] @ chol2.T)

    jan_start = int(df_jan["bar_idx"].min())
    jan_end = int(df_jan["bar_idx"].max())
    jan_evs = df_oos[(df_oos["bar_idx"] >= jan_start + 80) & (df_oos["p2_bar"] <= jan_end - 10)]
    if len(jan_evs) < 3:
        return
    picks = [jan_evs.index[len(jan_evs) // 5], jan_evs.index[len(jan_evs) // 2], jan_evs.index[4 * len(jan_evs) // 5]]

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), dpi=130)
    fig.patch.set_facecolor("#0e1117")
    for ax, ridx in zip(axes, picks):
        ax.set_facecolor("#0e1117")
        row = df_oos.loc[ridx]
        pos = df_oos.index.get_loc(ridx)
        t0 = int(row["bar_idx"])
        win = df_jan[(df_jan["bar_idx"] >= t0 - 70) & (df_jan["bar_idx"] <= t0 + 90)].copy()
        win["x"] = win["bar_idx"] - t0
        ax.plot(win["x"], win["Close"], color="#d0d7de", lw=1.1, alpha=0.9, label="Actual M15 Close")
        ax.axvline(0, color="#8b949e", ls=":", lw=0.9)

        d = float(row["zz_dir"])
        at = float(row["atr14"])
        ext_px = float(row["ext_px"])
        pt = float(p_turn[pos])
        e25, e50, e75 = max(0.0, ext_c[0.25][pos]), max(0.0, ext_c[0.50][pos]), max(0.0, ext_c[0.75][pos])
        b1_25, b1_50, b1_75 = max(0.0, b1_c[0.25][pos]), max(0.0, b1_c[0.50][pos]), max(0.0, b1_c[0.75][pos])
        l25, l50, l75 = max(4.0, leg2_q[0.25][pos]), max(4.0, leg2_q[0.50][pos]), max(4.0, leg2_q[0.75][pos])
        b2_25, b2_50, b2_75 = max(0.0, b2_q[0.25][pos]), max(0.0, b2_q[0.50][pos]), max(0.0, b2_q[0.75][pos])

        n_t = int(round(n_paths * pt))
        n_e = n_paths - n_t
        for k in range(n_t):
            sl2 = float(sample_quartiles_vec(u_corr2[k, 0], l25, l50, l75, 4.0))
            sb2 = max(1, int(round(np.expm1(float(sample_quartiles_vec(u_corr2[k, 1], b2_25, b2_50, b2_75, 0.0))))))
            ax.plot([0, sb2], [ext_px, ext_px - d * sl2 * at], color="#f59e0b", lw=0.8, alpha=0.40)
        for k in range(n_e):
            se = float(sample_quartiles_vec(u_corr[k, 0], e25, e50, e75, 0.0))
            sb1 = max(1, int(round(np.expm1(float(sample_quartiles_vec(u_corr[k, 1], b1_25, b1_50, b1_75, 0.0))))))
            sl2 = float(sample_quartiles_vec(u_corr[k, 2], l25, l50, l75, 4.0))
            sb2 = max(1, int(round(np.expm1(float(sample_quartiles_vec(u_corr[k, 3], b2_25, b2_50, b2_75, 0.0))))))
            fp1 = ext_px + d * se * at
            fp2 = fp1 - d * sl2 * at
            ax.plot([0, sb1, sb1 + sb2], [ext_px, fp1, fp2], color="#38bdf8" if d > 0 else "#fb7185", lw=0.8, alpha=0.35)

        # Actual next 2 pivots
        ax.plot([0, int(row["p1_bar"]) - t0, int(row["p2_bar"]) - t0],
                [ext_px, float(row["p1_px"]), float(row["p2_px"])],
                color="#22c55e", lw=2.3, ls="--", marker="o", ms=5, label="Actual Next ZZ")
        # Median Branch B path
        mb1 = max(1, int(round(np.expm1(b1_50))))
        mb2 = max(1, int(round(np.expm1(b2_50))))
        mp1 = ext_px + d * e50 * at
        mp2 = mp1 - d * l50 * at
        ax.plot([0, mb1, mb1 + mb2], [ext_px, mp1, mp2], color="#00e5ff" if d > 0 else "#ff5252",
                lw=2.5, marker="s", ms=4, label=f"v2 Branch-B Median (1-pTurn={100*(1-pt):.0f}%)")
        if pt >= 0.25:
            ax.plot([0, mb2], [ext_px, ext_px - d * l50 * at], color="#fbbf24",
                    lw=2.0, ls="-.", label=f"v2 Branch-A Turn Now (pTurn={100*pt:.0f}%)")

        ax.set_title(
            f"OOS 2026-01 | {row['dt_utc']} UTC | Dir={'UP' if d>0 else 'DN'} | P(Turn)={100*pt:.1f}% | "
            f"H1_Align={'YES' if row['m15_h1_aligned']>0 else 'NO'} | AheadD1={row['ahead_d1_lvl']:+.1f}A",
            color="#f0f6fc", fontsize=9.5,
        )
        ax.tick_params(colors="#8b949e", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.legend(loc="upper left", fontsize=7.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    t0 = time.time()
    conf = pd.read_parquet("zz_v2_on_confirm.parquet")
    mid = pd.read_parquet("zz_v2_mid_leg.parquet")
    jan26 = pd.read_parquet("m15_2026_jan.parquet")
    with open("zz_v2_is_priors.json", "r", encoding="utf-8") as f:
        priors = json.load(f)

    conf_is = conf[conf["dt_utc"] < pd.Timestamp("2020-01-01")].reset_index(drop=True)
    conf_oos = conf[conf["dt_utc"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)
    mid_is = mid[mid["dt_utc"] < pd.Timestamp("2020-01-01")].reset_index(drop=True)
    mid_oos = mid[mid["dt_utc"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)

    conf_is["y_bigext"] = (conf_is["y_ext_atr"] >= 2.0).astype(int)
    conf_oos["y_bigext"] = (conf_oos["y_ext_atr"] >= 2.0).astype(int)

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 82)
    log("ML NEXT ZIGZAG v2 (64 FEATURES + HURDLE + BIMODAL CORRELATED FAN) vs v1 (41F)")
    log("=" * 82)
    log(f"Has XGBoost: {HAS_XGB} | Purge={PURGE_LEGS} legs")
    log(f"OnConfirm: IS={len(conf_is):,} (2004-2019) | OOS={len(conf_oos):,} (2020-2026)")
    log(f"MidLeg   : IS={len(mid_is):,} | OOS={len(mid_oos):,}")

    saved = {"v2_features": V2_FEATS, "v1_features": V1_FEATS, "priors": priors, "platt": {}}

    # --- PART 1: CLASSIFIERS HEAD-TO-HEAD ---
    log("\n--- PART 1: CLASSIFIERS HEAD-TO-HEAD (OOS 2020-2026 | Zero OOS Tuning) ---")
    clf_specs = [
        ("conf_turn", conf_is, conf_oos, "y_turned"),
        ("conf_bigext", conf_is, conf_oos, "y_bigext"),
        ("mid_turn", mid_is, mid_oos, "y_turned"),
    ]
    oos_p_best = {}
    for name, d_is, d_oos, ycol in clf_specs:
        y_oos = d_oos[ycol].to_numpy(int)
        y_is = d_is[ycol].to_numpy(int)
        log(f"\n[{name}] OOS BaseRate={100*y_oos.mean():.1f}% (Brier={y_oos.mean()*(1-y_oos.mean()):.4f})")

        oof_v1, oos_v1, _, _ = wf_clf_eval(d_is, d_oos, V1_FEATS, ycol, "lgb")
        oof_v2, oos_v2, m_v2_lgb, (pa_lgb, pb_lgb) = wf_clf_eval(d_is, d_oos, V2_FEATS, ycol, "lgb")
        oof_lr, oos_lr, m_v2_lr, _ = wf_clf_eval(d_is, d_oos, V2_FEATS, ycol, "lr")

        a1, u1, b1 = clf_metrics(y_oos, sigmoid(oos_v1))
        a2, u2, b2 = clf_metrics(y_oos, sigmoid(oos_v2))
        a2c, u2c, b2c = clf_metrics(y_oos, sigmoid(pa_lgb * oos_v2 + pb_lgb))
        alr, ulr, blr = clf_metrics(y_oos, sigmoid(oos_lr))

        # LGBM + Logistic 70/30 logit blend
        ok = np.isfinite(oof_v2) & np.isfinite(oof_lr)
        blend_lr_oof = 0.70 * oof_v2[ok] + 0.30 * oof_lr[ok]
        pl_bl = LogisticRegression(C=10.0).fit(blend_lr_oof.reshape(-1, 1), y_is[ok])
        p_bl_lr = sigmoid(float(pl_bl.coef_[0, 0]) * (0.70 * oos_v2 + 0.30 * oos_lr) + float(pl_bl.intercept_[0]))
        abl, ubl, bbl = clf_metrics(y_oos, p_bl_lr)

        log(f"  v1 LGBM (41f)           : Acc={100*a1:5.2f}% | AUC={u1:.4f} | Brier={b1:.4f}")
        log(f"  v2 LGBM (64f) raw       : Acc={100*a2:5.2f}% | AUC={u2:.4f} ({u2-u1:+.4f}) | Brier={b2:.4f}")
        log(f"  v2 LGBM (64f) Platt     : Acc={100*a2c:5.2f}% | AUC={u2c:.4f} | Brier={b2c:.4f} ({b2c-b1:+.4f})")
        log(f"  v2 Logistic (64f)       : Acc={100*alr:5.2f}% | AUC={ulr:.4f} | Brier={blr:.4f}")
        log(f"  v2 Blend 70LGB+30LR     : Acc={100*abl:5.2f}% | AUC={ubl:.4f} ({ubl-u1:+.4f}) | Brier={bbl:.4f}")

        if HAS_XGB:
            oof_xb, oos_xb, m_v2_xb, _ = wf_clf_eval(d_is, d_oos, V2_FEATS, ycol, "xgb")
            axb, uxb, bxb = clf_metrics(y_oos, sigmoid(oos_xb))
            blend_xb_oof = 0.55 * oof_v2[ok] + 0.45 * oof_xb[ok]
            pl_xb = LogisticRegression(C=10.0).fit(blend_xb_oof.reshape(-1, 1), y_is[ok])
            p_bl_xb = sigmoid(float(pl_xb.coef_[0, 0]) * (0.55 * oos_v2 + 0.45 * oos_xb) + float(pl_xb.intercept_[0]))
            axbb, uxbb, bxbb = clf_metrics(y_oos, p_bl_xb)
            log(f"  v2 XGBoost (64f)        : Acc={100*axb:5.2f}% | AUC={uxb:.4f} ({uxb-u1:+.4f}) | Brier={bxb:.4f}")
            log(f"  v2 Blend 55LGB+45XGB    : Acc={100*axbb:5.2f}% | AUC={uxbb:.4f} ({uxbb-u1:+.4f}) | Brier={bxbb:.4f}")
            saved[f"{name}_xgb"] = m_v2_xb
            saved["platt"][f"{name}_lgb_xgb"] = (float(pl_xb.coef_[0, 0]), float(pl_xb.intercept_[0]))

        saved[f"{name}_lgb"] = m_v2_lgb
        saved[f"{name}_lr"] = m_v2_lr
        saved["platt"][f"{name}_lgb"] = (pa_lgb, pb_lgb)
        saved["platt"][f"{name}_lgb_lr"] = (float(pl_bl.coef_[0, 0]), float(pl_bl.intercept_[0]))
        oos_p_best[name] = p_bl_xb if HAS_XGB else p_bl_lr

    # --- PART 2: QUANTILE REGRESSORS HEAD-TO-HEAD (v1 vs v2 vs v2 Hurdle Conditional) ---
    log("\n--- PART 2: QUANTILE REGRESSORS (v1 41f vs v2 64f + Hurdle Conditional) ---")
    q_specs = [
        ("y_ext_atr (ALL)", "y_ext_atr", False, None),
        ("y_ext_atr (EXT-ONLY y_turned=0)", "y_ext_atr", False, "y_turned"),
        ("log_bars_p1 (ALL)", "y_bars_p1", True, None),
        ("log_bars_p1 (EXT-ONLY y_turned=0)", "y_bars_p1", True, "y_turned"),
        ("y_leg2_atr (ALL)", "y_leg2_atr", False, None),
        ("log_bars_p2 (ALL)", "y_bars_p2", True, None),
    ]
    saved["q_models"] = {}
    oos_q_store = {}
    for label, ycol, is_log, cond in q_specs:
        is1, oos1, _, _ = wf_quant_eval(conf_is, conf_oos, V1_FEATS, ycol, is_log, cond)
        is2, oos2, oos_q2, m2 = wf_quant_eval(conf_is, conf_oos, V2_FEATS, ycol, is_log, cond)
        log(f"\n  [{label}]")
        log(f"    v1 (41f) IS-WF: MAE={is1[0]:.3f} vs Base={is1[1]:.3f} (Skill={is1[2]:+5.2f}%) | OOS: MAE={oos1[0]:.3f} vs Base={oos1[1]:.3f} (Skill={oos1[2]:+5.2f}%) | in50={oos1[3]:.1f}%")
        log(f"    v2 (64f) IS-WF: MAE={is2[0]:.3f} vs Base={is2[1]:.3f} (Skill={is2[2]:+5.2f}%) | OOS: MAE={oos2[0]:.3f} vs Base={oos2[1]:.3f} (Skill={oos2[2]:+5.2f}%) | in50={oos2[3]:.1f}% | dSkill={oos2[2]-oos1[2]:+.2f}%")
        saved["q_models"][label] = m2
        oos_q_store[label] = oos_q2

    # --- PART 3: BIMODAL TWO-BRANCH CORRELATED FAN vs UNIMODAL INDEPENDENT FAN ---
    log("\n--- PART 3: BIMODAL TWO-BRANCH CORRELATED FAN vs UNIMODAL FAN (OOS 2020-2026) ---")
    # Predict conditional ext & b1 on ALL OOS rows using EXT-ONLY models
    X_oos_v2 = conf_oos[V2_FEATS].to_numpy(np.float32)
    ext_c_all = {q: saved["q_models"]["y_ext_atr (EXT-ONLY y_turned=0)"][q].predict(X_oos_v2) for q in [0.25, 0.50, 0.75]}
    b1_c_all = {q: saved["q_models"]["log_bars_p1 (EXT-ONLY y_turned=0)"][q].predict(X_oos_v2) for q in [0.25, 0.50, 0.75]}
    leg2_all = oos_q_store["y_leg2_atr (ALL)"]
    b2_all = oos_q_store["log_bars_p2 (ALL)"]

    fan_res = eval_bimodal_correlated_fan(conf_oos, oos_p_best["conf_turn"], ext_c_all, b1_c_all, leg2_all, b2_all, priors, n_paths=50)
    log(f"  Leg1 Ext MAE : Unimodal={fan_res['uni_ext_mae']:.3f} (in80={fan_res['uni_ext_in80']:.1f}%) vs Bimodal-v2={fan_res['bi_ext_mae']:.3f} (in80={fan_res['bi_ext_in80']:.1f}%) | Base={fan_res['base_ext_mae']:.3f}")
    log(f"  P_next2 Net  : Unimodal={fan_res['uni_net2_mae']:.3f} (in80={fan_res['uni_net2_in80']:.1f}%) vs Bimodal-v2={fan_res['bi_net2_mae']:.3f} (in80={fan_res['bi_net2_in80']:.1f}%) | Base={fan_res['base_net2_mae']:.3f}")

    # --- PART 4: TOP GAIN FEATURES IN v2 ---
    log("\n--- PART 4: TOP 12 v2 FEATURE IMPORTANCES (Gain %) ---")
    for label, mdl in [
        ("OnConf P(Turned)", saved["conf_turn_lgb"]),
        ("MidLeg P(Turned)", saved["mid_turn_lgb"]),
        ("Ext-Only q50", saved["q_models"]["y_ext_atr (EXT-ONLY y_turned=0)"][0.50]),
        ("Leg2 q50", saved["q_models"]["y_leg2_atr (ALL)"][0.50]),
        ("Bars P2 q50", saved["q_models"]["log_bars_p2 (ALL)"][0.50]),
    ]:
        imp = mdl.booster_.feature_importance(importance_type="gain")
        tot = max(1e-9, float(imp.sum()))
        top = sorted(zip(V2_FEATS, 100.0 * imp / tot), key=lambda x: -x[1])[:10]
        s = ", ".join(f"{k}({v:.1f}%)" for k, v in top)
        log(f"  {label:18s}: {s}")

    make_visual_v2(jan26, conf_oos, oos_p_best["conf_turn"], ext_c_all, b1_c_all, leg2_all, b2_all, priors, "sample_next_zigzag_v2_2026.png")
    joblib.dump(saved, "zz_v2_models.joblib", compress=3)
    log(f"\nCompleted in {time.time() - t0:.1f}s | Saved zz_v2_models.joblib & sample_next_zigzag_v2_2026.png")

    with open("zz_v2_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
