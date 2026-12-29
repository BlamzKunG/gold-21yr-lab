#!/usr/bin/env python3
"""
Realistic XAUUSD CFD Event-Driven Bar-by-Bar Backtester (MT5 Real-Ticks Parity Design)
Tests ALL 4 ML Next ZigZag v2 Trading Architectures + Unfiltered Baselines
on strict IS Walk-Forward (2010-2019, OOF predictions) and Sealed OOS (2020-2026, frozen ONNX+LR).

10 Institutional Realism Rules Enforced:
  1. Dynamic Bid/Ask Spread by UTC hour + volatility ratio + 4.5x Rollover spike (21:00-22:59 UTC)
  2. Exact MT5 Bid/Ask Trigger Asymmetry (Long SL/TP on Bid; Short SL/TP on Ask = Bid + spread)
  3. ECN Commission ($7/lot round-turn = $0.07/oz)
  4. Volatility-Scaled Adverse Slippage on Market / Stop Entry / Stop Loss (1x Realistic & 2x Harsh Stress)
  5. Weekend & Rollover Gap Fill (if Open gaps past SL/Stop, fills at gapped Open + slippage)
  6. Strict Limit Order Fill-Through Penalty (price must penetrate limit by >= max($0.10, 0.05*ATR14))
  7. Pessimistic Intrabar Path Resolution (SL always beats TP if both touched in same M15 bar)
  8. Overnight Financing Swap (-$12/lot Long, -$2/lot Short) + Wednesday Triple Swap (3x)
  9. Strict Sequential Single-Position Engine + Rollover Entry Blackout (21:30-23:00 UTC)
 10. Fixed $100 Risk/Trade (1% of $10k) + True Intrabar Floating Equity Max Drawdown (RoMaD / MCR)
"""
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_CSV = "/root/Zerith-Selene/data/XAU_15m_data.csv"
DIR = "/root/gold_21yr_lab/ml_next_zigzag_v2"
CONF_PQ = os.path.join(DIR, "zz_v2_on_confirm.parquet")
MID_PQ = os.path.join(DIR, "zz_v2_mid_leg.parquet")
ONNX_PATH = os.path.join(DIR, "zz_v2_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "zz_v2_onnx_embed.json")
OUT_REPORT = os.path.join(DIR, "sim_4_strategies_report.txt")

PURGE_LEGS = 20
WF_YEARS = [(2010, 2011), (2012, 2013), (2014, 2015), (2016, 2017), (2018, 2019)]


def sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_m15_market():
    df = pd.read_csv(DATA_CSV, sep=";")
    df["dt_srv"] = pd.to_datetime(df["Date"], format="%Y.%m.%d %H:%M")
    df = df.sort_values("dt_srv").drop_duplicates(subset=["dt_srv"]).reset_index(drop=True)
    ny_wall = df["dt_srv"] - pd.Timedelta(hours=7)
    df["dt_utc"] = (
        ny_wall.dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    prev_c = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_c).abs(), (df["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    atr5 = tr.rolling(5, min_periods=5).mean()
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr50 = tr.rolling(50, min_periods=50).mean()
    vol_mult = (atr5 / atr50).clip(0.8, 2.5).fillna(1.0).to_numpy(np.float64)

    hr = df["dt_utc"].dt.hour.to_numpy()
    mn = df["dt_utc"].dt.minute.to_numpy()
    dow = df["dt_utc"].dt.dayofweek.to_numpy()  # 0=Mon..4=Fri
    srv_day = df["dt_srv"].dt.floor("D").astype("int64").to_numpy()

    # Dynamic Realistic Raw-ECN XAUUSD Spread (in USD/oz)
    c_arr = df["Close"].to_numpy(np.float64)
    base_sp = np.maximum(0.22, 0.00009 * c_arr) * vol_mult
    sess_mult = np.where((hr >= 21) & (hr <= 22), 4.5, np.where(hr < 7, 1.4, 1.0))
    spread_1x = np.clip(base_sp * sess_mult, 0.18, 4.0)

    # Rollover blackout for NEW entries: 21:30 - 23:00 UTC
    blackout = ((hr == 21) & (mn >= 30)) | (hr == 22)

    return {
        "o": df["Open"].to_numpy(np.float64),
        "h": df["High"].to_numpy(np.float64),
        "l": df["Low"].to_numpy(np.float64),
        "c": c_arr,
        "atr14": atr14.bfill().to_numpy(np.float64),
        "spread_1x": spread_1x,
        "blackout": blackout,
        "dow": dow,
        "srv_day": srv_day,
        "dt_utc": df["dt_utc"].to_numpy(),
        "n": len(df),
    }


def build_strict_predictions(conf_df: pd.DataFrame, mid_df: pd.DataFrame, meta: dict):
    """
    Generate 100% leak-free predictions:
      - OOS (2020-2026): exact frozen zz_v2_bundle.onnx + folded LR + Platt!
      - IS  (2010-2019): strict 5-fold expanding Walk-Forward OOF (purge=20 legs)!
    """
    feats = meta["features"]
    lr = meta["lr_blend"]

    conf = conf_df.copy()
    conf["y_bigext"] = (conf["y_ext_atr"] >= 2.0).astype(int)
    is_m = conf["dt_utc"] < pd.Timestamp("2020-01-01")
    oos_m = ~is_m

    for col in ["p_turn", "p_bigext", "ext_q50", "b1_q50", "leg2_q50", "b2_q50"]:
        conf[col] = np.nan

    # 1. Exact OOS predictions via frozen ONNX + folded LR + Platt
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    X_oos = conf.loc[oos_m, feats].to_numpy(np.float32)
    y_ort = np.vstack([sess.run(["Y"], {"X": X_oos[i : i + 1]})[0][0] for i in range(len(X_oos))]).astype(np.float64)

    def blend_p(lgb_l, X64, cfg):
        lr_l = X64 @ np.array(cfg["w"], np.float64) + float(cfg["b"])
        return sigmoid(float(cfg["platt_a"]) * (0.70 * lgb_l + 0.30 * lr_l) + float(cfg["platt_b"]))

    X_oos64 = X_oos.astype(np.float64)
    conf.loc[oos_m, "p_turn"] = blend_p(y_ort[:, 0], X_oos64, lr["conf_turn"])
    conf.loc[oos_m, "p_bigext"] = blend_p(y_ort[:, 1], X_oos64, lr["conf_bigext"])
    conf.loc[oos_m, "ext_q50"] = np.maximum(0.0, y_ort[:, 4])
    conf.loc[oos_m, "b1_q50"] = np.maximum(1.0, np.round(np.expm1(np.maximum(0.0, y_ort[:, 7]))))
    conf.loc[oos_m, "leg2_q50"] = np.maximum(4.0, y_ort[:, 10])
    conf.loc[oos_m, "b2_q50"] = np.maximum(1.0, np.round(np.expm1(np.maximum(0.0, y_ort[:, 13]))))

    # MidLeg OOS predictions
    mid = mid_df.copy()
    mid["p_mid_turn"] = np.nan
    mid_is_m = mid["dt_utc"] < pd.Timestamp("2020-01-01")
    mid_oos_m = ~mid_is_m
    Xm_oos = mid.loc[mid_oos_m, feats].to_numpy(np.float32)
    ym_ort = np.vstack([sess.run(["Y"], {"X": Xm_oos[i : i + 1]})[0][0] for i in range(len(Xm_oos))]).astype(np.float64)
    mid.loc[mid_oos_m, "p_mid_turn"] = blend_p(ym_ort[:, 2], Xm_oos.astype(np.float64), lr["mid_turn"])

    # 2. Strict IS Walk-Forward OOF (2010-2019)
    def lgb_c():
        return lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=2.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
        )

    def lgb_q50():
        return lgb.LGBMRegressor(
            objective="quantile", alpha=0.50,
            n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=2.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
        )

    def lr_c():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=400))

    c_is = conf.loc[is_m].reset_index(drop=True)
    yr_c = c_is["dt_utc"].dt.year.to_numpy()
    p_turn_oof = np.full(len(c_is), np.nan)
    p_big_oof = np.full(len(c_is), np.nan)
    ext_oof = np.full(len(c_is), np.nan)
    b1_oof = np.full(len(c_is), np.nan)
    leg2_oof = np.full(len(c_is), np.nan)

    for y0, y1 in WF_YEARS:
        vidx = np.flatnonzero((yr_c >= y0) & (yr_c <= y1))
        tr_end = max(0, int(vidx[0]) - PURGE_LEGS)
        tr = c_is.iloc[:tr_end]
        va = c_is.iloc[vidx]
        Xtr, Xva = tr[feats].to_numpy(np.float32), va[feats].to_numpy(np.float32)

        for ycol, arr in [("y_turned", p_turn_oof), ("y_bigext", p_big_oof)]:
            m_g = lgb_c().fit(Xtr, tr[ycol].to_numpy(int))
            m_l = lr_c().fit(Xtr, tr[ycol].to_numpy(int))
            bl = 0.70 * m_g.booster_.predict(Xva, raw_score=True) + 0.30 * m_l.decision_function(Xva)
            arr[vidx] = sigmoid(bl)

        tr_ext = tr[tr["y_turned"] == 0]
        Xe = tr_ext[feats].to_numpy(np.float32)
        ext_oof[vidx] = np.maximum(0.0, lgb_q50().fit(Xe, tr_ext["y_ext_atr"].to_numpy(float)).predict(Xva))
        b1_oof[vidx] = np.maximum(1.0, np.round(np.expm1(np.maximum(0.0, lgb_q50().fit(Xe, np.log1p(tr_ext["y_bars_p1"].to_numpy(float))).predict(Xva)))))
        leg2_oof[vidx] = np.maximum(4.0, lgb_q50().fit(Xtr, tr["y_leg2_atr"].to_numpy(float)).predict(Xva))

    conf.loc[is_m, "p_turn"] = p_turn_oof
    conf.loc[is_m, "p_bigext"] = p_big_oof
    conf.loc[is_m, "ext_q50"] = ext_oof
    conf.loc[is_m, "b1_q50"] = b1_oof
    conf.loc[is_m, "leg2_q50"] = leg2_oof

    # MidLeg IS WF OOF
    m_is = mid.loc[mid_is_m].reset_index(drop=True)
    yr_m = m_is["dt_utc"].dt.year.to_numpy()
    pm_oof = np.full(len(m_is), np.nan)
    for y0, y1 in WF_YEARS:
        vidx = np.flatnonzero((yr_m >= y0) & (yr_m <= y1))
        tr_end = max(0, int(vidx[0]) - PURGE_LEGS)
        tr = m_is.iloc[:tr_end]
        va = m_is.iloc[vidx]
        Xtr, Xva = tr[feats].to_numpy(np.float32), va[feats].to_numpy(np.float32)
        m_g = lgb_c().fit(Xtr, tr["y_turned"].to_numpy(int))
        m_l = lr_c().fit(Xtr, tr["y_turned"].to_numpy(int))
        pm_oof[vidx] = sigmoid(0.70 * m_g.booster_.predict(Xva, raw_score=True) + 0.30 * m_l.decision_function(Xva))
    mid.loc[mid_is_m, "p_mid_turn"] = pm_oof

    # Fast lookup: bar_idx -> p_mid_turn
    mid_ok = mid.dropna(subset=["p_mid_turn"])
    mid_map = dict(zip(mid_ok["bar_idx"].to_numpy(int), mid_ok["p_mid_turn"].to_numpy(float)))
    return conf, mid_map


def simulate_strategy(mkt: dict, events: pd.DataFrame, mid_map: dict, cfg: dict, stress_mult: float = 1.0):
    """
    Event-driven realistic bar-by-bar XAUUSD CFD simulator.
    Supports:
      - S1_MomTrail   : Market @ Confirm (next bar Open) + Partial TP 50% @ ML P_next*f -> BE + ATR Trail + MidLeg Exit
      - S2_BreakStop  : Pending Stop @ ext_px + 0.15*ATR (expires in N bars) -> TP @ ML P_next or Trail
      - S3_PullLimit  : Pending Limit @ Close - 0.70*ATR (strict fill-through penalty!) -> SL 1.5A / TP ML P_next
      - S4_TwoBranch  : Branch B (S2 or S1) + Branch A (Fade @ Confirm break when P(Turn)>=0.55 -> TP 0.6*Leg2)
    """
    o, h, l, c = mkt["o"], mkt["h"], mkt["l"], mkt["c"]
    atr = mkt["atr14"]
    sp_arr = mkt["spread_1x"] * stress_mult
    blk = mkt["blackout"]
    dow = mkt["dow"]
    sday = mkt["srv_day"]
    dt_utc = mkt["dt_utc"]
    n_bars = mkt["n"]

    comm_per_oz = 0.07 * stress_mult  # $7/lot round-turn = $0.07/oz
    swap_long_oz = -0.12 * stress_mult  # -$12/lot/night
    swap_short_oz = -0.02 * stress_mult
    risk_usd = 100.0  # Fixed $100 risk (1% of $10,000)

    ev_rows = events.to_dict("records")
    trades = []
    busy_until_bar = -1

    equity = 10000.0
    peak_eq = 10000.0
    max_dd_usd = 0.0
    tot_spread_drag = 0.0
    tot_slip_drag = 0.0
    tot_comm_drag = 0.0
    tot_swap_drag = 0.0

    def slip_at(b):
        return float(np.clip(0.04 * atr[b], 0.03, 0.50) * stress_mult)

    for r in ev_rows:
        t0 = int(r["bar_idx"])
        if t0 <= busy_until_bar or t0 + 2 >= n_bars:
            continue
        if blk[t0 + 1]:
            continue  # Rollover entry blackout

        at = float(r["atr14"])
        if at <= 1e-6:
            continue
        zz_dir = int(r["zz_dir"])
        pt = float(r["p_turn"])
        pb = float(r["p_bigext"])
        ext_q = max(0.8, float(r["ext_q50"]))
        leg2_q = max(4.0, float(r["leg2_q50"]))
        h1_al = float(r["m15_h1_aligned"])
        vol_acc = float(r["vol_accel_2h_6h"])

        mode = cfg["mode"]
        use_ml = cfg.get("use_ml", True)

        # Determine direction & order setup
        side = 0        # +1 long, -1 short
        ord_type = ""   # "market", "stop", "limit"
        trig_px = 0.0
        exp_bars = 6
        sl_atr = cfg.get("sl_atr", 2.0)
        tp_atr = 0.0
        use_partial = cfg.get("partial", False)
        trail_atr = cfg.get("trail_atr", 0.0)
        use_mid_exit = cfg.get("mid_exit", False)
        branch_tag = "B"

        if mode == "S1_MomTrail":
            if use_ml:
                if pt > cfg["pt_max"] or pb < cfg["pb_min"]:
                    continue
                if cfg.get("h1_req", False) and h1_al < 0:
                    continue
                if vol_acc < cfg.get("vol_min", 0.0):
                    continue
            side = zz_dir
            ord_type = "market"
            tp_atr = max(1.2, cfg.get("tp_mult", 0.80) * ext_q)

        elif mode == "S2_BreakStop":
            if use_ml:
                if pt > cfg["pt_max"] or pb < cfg["pb_min"]:
                    continue
                if cfg.get("h1_req", False) and h1_al < 0:
                    continue
            side = zz_dir
            ord_type = "stop"
            trig_px = float(r["ext_px"]) + side * 0.15 * at
            exp_bars = cfg.get("exp_bars", 6)
            tp_atr = max(1.2, cfg.get("tp_mult", 0.90) * ext_q)

        elif mode == "S3_PullLimit":
            if use_ml:
                if pt > cfg["pt_max"] or pb < cfg["pb_min"]:
                    continue
                if cfg.get("h1_req", False) and h1_al < 0:
                    continue
            side = zz_dir
            ord_type = "limit"
            trig_px = c[t0] - side * cfg.get("pull_atr", 0.70) * at
            exp_bars = cfg.get("exp_bars", 8)
            tp_atr = max(1.5, cfg.get("tp_mult", 1.00) * ext_q + cfg.get("pull_atr", 0.70))

        elif mode == "S4_BranchA_Fade":
            # Fade immediate-turn high-P(Turn) setups via reverse stop break of confirm bar
            if use_ml and pt < cfg["pt_min"]:
                continue
            if cfg.get("sweep_or_wick", False):
                if float(r["swept_recent_piv"]) < 0.5 and float(r["dir_rej_wick"]) < 0.35:
                    continue
            side = -zz_dir
            branch_tag = "A"
            ord_type = "stop"
            # Wait for break of confirm candle's opposite extreme (confirmation of reversal!)
            trig_px = (l[t0] - 0.10 * at) if side == -1 else (h[t0] + 0.10 * at)
            exp_bars = 4
            sl_atr = cfg.get("sl_atr", 1.8)
            tp_atr = max(2.0, cfg.get("tp_mult", 0.55) * leg2_q)

        # --- ORDER FILL SIMULATION (Starting at bar t0 + 1) ---
        fill_bar = -1
        entry_px = 0.0
        entry_sp = 0.0
        entry_slip = 0.0

        if ord_type == "market":
            fb = t0 + 1
            sp = sp_arr[fb]
            slp = slip_at(fb)
            # Market fills at next bar Open (Ask for Buy, Bid for Sell) + adverse slippage
            entry_px = (o[fb] + sp + slp) if side == 1 else (o[fb] - slp)
            fill_bar = fb
            entry_sp = sp
            entry_slip = slp

        elif ord_type == "stop":
            for b in range(t0 + 1, min(n_bars - 1, t0 + 1 + exp_bars)):
                if blk[b]:
                    continue
                sp = sp_arr[b]
                slp = slip_at(b)
                if side == 1:
                    # Buy Stop triggers on Ask >= trig_px
                    ask_o = o[b] + sp
                    ask_h = h[b] + sp
                    if ask_o >= trig_px:
                        entry_px = ask_o + slp  # Gap fill!
                        fill_bar, entry_sp, entry_slip = b, sp, slp
                        break
                    elif ask_h >= trig_px:
                        entry_px = trig_px + slp
                        fill_bar, entry_sp, entry_slip = b, sp, slp
                        break
                else:
                    # Sell Stop triggers on Bid <= trig_px
                    if o[b] <= trig_px:
                        entry_px = o[b] - slp  # Gap fill!
                        fill_bar, entry_sp, entry_slip = b, sp, slp
                        break
                    elif l[b] <= trig_px:
                        entry_px = trig_px - slp
                        fill_bar, entry_sp, entry_slip = b, sp, slp
                        break

        elif ord_type == "limit":
            # STRICT FILL-THROUGH PENALTY: price must trade strictly past limit by fill_buf!
            fill_buf = max(0.10, 0.05 * at) * stress_mult
            for b in range(t0 + 1, min(n_bars - 1, t0 + 1 + exp_bars)):
                if blk[b]:
                    continue
                sp = sp_arr[b]
                if side == 1:
                    # Buy Limit fills on Ask <= trig_px - fill_buf (or gap below)
                    ask_o = o[b] + sp
                    ask_l = l[b] + sp
                    if ask_o <= trig_px:
                        entry_px = ask_o  # Positive gap fill on limit
                        fill_bar, entry_sp, entry_slip = b, sp, 0.0
                        break
                    elif ask_l <= trig_px - fill_buf:
                        entry_px = trig_px
                        fill_bar, entry_sp, entry_slip = b, sp, 0.0
                        break
                else:
                    # Sell Limit fills on Bid >= trig_px + fill_buf
                    if o[b] >= trig_px:
                        entry_px = o[b]
                        fill_bar, entry_sp, entry_slip = b, sp, 0.0
                        break
                    elif h[b] >= trig_px + fill_buf:
                        entry_px = trig_px
                        fill_bar, entry_sp, entry_slip = b, sp, 0.0
                        break

        if fill_bar < 0:
            continue  # Unfilled pending order

        sl_dist = sl_atr * at
        sl_px = entry_px - side * sl_dist
        tp_px = entry_px + side * tp_atr * at
        partial_px = entry_px + side * (0.75 * tp_atr * at)
        oz_total = risk_usd / max(1e-6, sl_dist)
        oz_rem = oz_total
        partial_done = False
        realized_pnl = 0.0
        swap_acc = 0.0
        exit_bar = fill_bar
        exit_reason = "TIME"
        best_fav = entry_px
        max_hold = cfg.get("max_hold", 64)  # 16h cap

        # --- BAR-BY-BAR POSITION MANAGEMENT (Exact MT5 Bid/Ask Triggers + Pessimistic SL-First) ---
        for b in range(fill_bar, min(n_bars - 1, fill_bar + max_hold + 1)):
            sp = sp_arr[b]
            slp = slip_at(b)

            # Overnight swap when NY server day rolls over
            if b > fill_bar and sday[b] != sday[b - 1]:
                mult = 3.0 if dow[b - 1] == 2 else 1.0  # Wednesday triple swap
                sw = (swap_long_oz if side == 1 else swap_short_oz) * oz_rem * mult
                swap_acc += sw

            # Intrabar worst floating equity check (Long exits on Bid=l[b]; Short exits on Ask=h[b]+sp)
            worst_px = l[b] if side == 1 else (h[b] + sp)
            flt_pnl = side * (worst_px - entry_px) * oz_rem + realized_pnl + swap_acc - comm_per_oz * oz_total
            cur_worst_eq = equity + flt_pnl
            if cur_worst_eq < peak_eq:
                dd = peak_eq - cur_worst_eq
                if dd > max_dd_usd:
                    max_dd_usd = dd

            # 1. Check GAP SL at bar Open (for b > fill_bar)
            if b > fill_bar:
                open_exit = o[b] if side == 1 else (o[b] + sp)
                if (side == 1 and open_exit <= sl_px) or (side == -1 and open_exit >= sl_px):
                    ex_px = open_exit - side * slp
                    realized_pnl += side * (ex_px - entry_px) * oz_rem
                    tot_slip_drag += slp * oz_rem
                    exit_bar, exit_reason = b, "SL_GAP"
                    oz_rem = 0.0
                    break

            # 2. PESSIMISTIC SL-FIRST CHECK inside bar b
            sl_hit = (l[b] <= sl_px) if side == 1 else (h[b] + sp >= sl_px)
            if sl_hit:
                ex_px = sl_px - side * slp
                realized_pnl += side * (ex_px - entry_px) * oz_rem
                tot_slip_drag += slp * oz_rem
                exit_bar, exit_reason = b, ("BE_TRAIL" if partial_done else "SL")
                oz_rem = 0.0
                break

            # 3. On fill_bar, disallow optimistic same-bar TP/Partial (strict anti-ambiguity!)
            if b > fill_bar:
                # Partial TP (50% -> move SL to Breakeven + buffer)
                if use_partial and (not partial_done):
                    part_hit = (h[b] >= partial_px) if side == 1 else (l[b] + sp <= partial_px)
                    if part_hit:
                        oz_half = 0.5 * oz_rem
                        realized_pnl += side * (partial_px - entry_px) * oz_half
                        oz_rem -= oz_half
                        partial_done = True
                        sl_px = entry_px + side * 0.05 * at  # Move SL to Breakeven+

                # Full TP (only when NOT running pure trail runner)
                if trail_atr <= 0.0:
                    tp_hit = (h[b] >= tp_px) if side == 1 else (l[b] + sp <= tp_px)
                    if tp_hit:
                        realized_pnl += side * (tp_px - entry_px) * oz_rem
                        exit_bar, exit_reason = b, "TP"
                        oz_rem = 0.0
                        break
                else:
                    # Update trailing stop strictly at bar CLOSE for next bar (zero intrabar lookahead!)
                    fav_now = h[b] if side == 1 else (l[b] + sp)
                    if side == 1 and fav_now > best_fav:
                        best_fav = fav_now
                    elif side == -1 and fav_now < best_fav:
                        best_fav = fav_now
                    if partial_done or (side * (best_fav - entry_px) >= 1.2 * at):
                        cand_sl = best_fav - side * trail_atr * atr[b]
                        if (side == 1 and cand_sl > sl_px) or (side == -1 and cand_sl < sl_px):
                            sl_px = cand_sl

                # Optional MidLeg P(Turn) exit at bar Close!
                if use_mid_exit and (b in mid_map) and (mid_map[b] >= cfg.get("mid_cut", 0.60)):
                    ex_px = (c[b] - slp) if side == 1 else (c[b] + sp + slp)
                    realized_pnl += side * (ex_px - entry_px) * oz_rem
                    tot_slip_drag += slp * oz_rem
                    exit_bar, exit_reason = b, "MID_EXIT"
                    oz_rem = 0.0
                    break

            # 4. Time cap exit
            if b == min(n_bars - 2, fill_bar + max_hold):
                ex_px = (c[b] - slp) if side == 1 else (c[b] + sp + slp)
                realized_pnl += side * (ex_px - entry_px) * oz_rem
                tot_slip_drag += slp * oz_rem
                exit_bar, exit_reason = b, "TIME"
                oz_rem = 0.0
                break

        comm_cost = comm_per_oz * oz_total
        net_usd = realized_pnl + swap_acc - comm_cost
        equity += net_usd
        if equity > peak_eq:
            peak_eq = equity
        if peak_eq - equity > max_dd_usd:
            max_dd_usd = peak_eq - equity

        tot_spread_drag += entry_sp * oz_total
        tot_slip_drag += entry_slip * oz_total
        tot_comm_drag += comm_cost
        tot_swap_drag += abs(swap_acc)

        busy_until_bar = exit_bar
        trades.append({
            "dt": pd.Timestamp(dt_utc[exit_bar]),
            "net": net_usd,
            "reason": exit_reason,
            "branch": branch_tag,
            "bars": exit_bar - fill_bar,
        })

    if not trades:
        return {"n": 0}

    tdf = pd.DataFrame(trades)
    wins = tdf.loc[tdf["net"] > 0, "net"].sum()
    loss = -tdf.loc[tdf["net"] <= 0, "net"].sum()
    pf = float(wins / loss) if loss > 1e-9 else 99.0
    net = float(tdf["net"].sum())
    wr = 100.0 * float((tdf["net"] > 0).mean())
    romad = float(net / max_dd_usd) if max_dd_usd > 1e-9 else 0.0

    tdf["ym"] = tdf["dt"].dt.to_period("M")
    m_pnl = tdf.groupby("ym")["net"].sum()
    mcr = 100.0 * float((m_pnl > 0).mean()) if len(m_pnl) > 0 else 0.0
    yrs = max(0.5, (tdf["dt"].max() - tdf["dt"].min()).days / 365.25)

    tdf["yr"] = tdf["dt"].dt.year
    yr_pnl = tdf.groupby("yr")["net"].sum()
    pos_yrs = int((yr_pnl > 0).sum())

    return {
        "n": len(tdf),
        "tpy": len(tdf) / yrs,
        "wr": wr,
        "pf": pf,
        "net": net,
        "max_dd": max_dd_usd,
        "romad": romad,
        "mcr": mcr,
        "m_pos": int((m_pnl > 0).sum()),
        "m_tot": int(len(m_pnl)),
        "pos_yrs": f"{pos_yrs}/{len(yr_pnl)}",
        "drag": tot_spread_drag + tot_slip_drag + tot_comm_drag + tot_swap_drag,
        "yr_pnl": yr_pnl.to_dict(),
    }


def main():
    t0 = time.time()
    print("Loading 21.6yr M15 OHLC + dynamic spread/swap tables...", flush=True)
    mkt = load_m15_market()
    conf = pd.read_parquet(CONF_PQ)
    mid = pd.read_parquet(MID_PQ)
    with open(EMBED_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    print("Generating strict leak-free IS Walk-Forward (2010-2019) & frozen OOS (2020-2026) predictions...", flush=True)
    conf, mid_map = build_strict_predictions(conf, mid, meta)

    ev_is = conf[(conf["dt_utc"] >= pd.Timestamp("2010-01-01")) & (conf["dt_utc"] < pd.Timestamp("2020-01-01"))].dropna(subset=["p_turn"]).reset_index(drop=True)
    ev_oos = conf[conf["dt_utc"] >= pd.Timestamp("2020-01-01")].dropna(subset=["p_turn"]).reset_index(drop=True)

    configs = [
        # --- Strategy 1: Momentum Impulse + Partial TP & ML-Trail ---
        ("S1_Base (NoML Market+Trail)",  dict(mode="S1_MomTrail", use_ml=False, sl_atr=2.0, partial=True, tp_mult=0.80, trail_atr=1.6, mid_exit=False)),
        ("S1_ML   (Mom+Partial+Trail)",  dict(mode="S1_MomTrail", use_ml=True, pt_max=0.14, pb_min=0.52, h1_req=False, sl_atr=2.0, partial=True, tp_mult=0.80, trail_atr=1.6, mid_exit=True, mid_cut=0.60)),
        ("S1_ML_H1(Mom+H1Align+Trail)",  dict(mode="S1_MomTrail", use_ml=True, pt_max=0.14, pb_min=0.52, h1_req=True,  sl_atr=2.0, partial=True, tp_mult=0.80, trail_atr=1.6, mid_exit=True, mid_cut=0.60)),
        ("S1_ML_TP(Mom+Fixed ML P_next)",dict(mode="S1_MomTrail", use_ml=True, pt_max=0.14, pb_min=0.52, h1_req=False, sl_atr=2.0, partial=False, tp_mult=0.85, trail_atr=0.0, mid_exit=False)),

        # --- Strategy 2: Breakout Stop @ ext_px ---
        ("S2_Base (NoML Stop@ext+Trail)",dict(mode="S2_BreakStop", use_ml=False, sl_atr=1.8, partial=True, tp_mult=0.85, trail_atr=1.6, exp_bars=6, mid_exit=False)),
        ("S2_ML   (Stop@ext+Trail+Mid)", dict(mode="S2_BreakStop", use_ml=True, pt_max=0.16, pb_min=0.50, h1_req=False, sl_atr=1.8, partial=True, tp_mult=0.85, trail_atr=1.6, exp_bars=6, mid_exit=True, mid_cut=0.60)),
        ("S2_ML_H1(Stop@ext+H1+Trail)",  dict(mode="S2_BreakStop", use_ml=True, pt_max=0.16, pb_min=0.50, h1_req=True,  sl_atr=1.8, partial=True, tp_mult=0.85, trail_atr=1.6, exp_bars=6, mid_exit=True, mid_cut=0.60)),
        ("S2_ML_TP(Stop@ext+ML P_next)", dict(mode="S2_BreakStop", use_ml=True, pt_max=0.16, pb_min=0.50, h1_req=False, sl_atr=1.8, partial=False, tp_mult=0.90, trail_atr=0.0, exp_bars=6, mid_exit=False)),

        # --- Strategy 3: Post-Confirm Pullback Limit Sniper ---
        ("S3_Base (NoML Limit -0.7A)",   dict(mode="S3_PullLimit", use_ml=False, pull_atr=0.70, sl_atr=1.5, tp_mult=1.0, trail_atr=0.0, exp_bars=8)),
        ("S3_ML   (Limit -0.7A+ML TP)",  dict(mode="S3_PullLimit", use_ml=True, pt_max=0.15, pb_min=0.50, h1_req=False, pull_atr=0.70, sl_atr=1.5, tp_mult=1.0, trail_atr=0.0, exp_bars=8)),
        ("S3_ML_H1(Limit -0.7A+H1+Trl)", dict(mode="S3_PullLimit", use_ml=True, pt_max=0.15, pb_min=0.50, h1_req=True,  pull_atr=0.70, sl_atr=1.5, partial=True, tp_mult=0.90, trail_atr=1.6, exp_bars=8)),

        # --- Strategy 4: Branch-A High-P(Turn) Reversal Fade into Leg 2 ---
        ("S4_Fade (P(Turn)>=0.45->Leg2)",dict(mode="S4_BranchA_Fade", use_ml=True, pt_min=0.45, sweep_or_wick=False, sl_atr=1.8, tp_mult=0.55, trail_atr=0.0)),
        ("S4_FadeW(P(Turn)>=0.45+Wick)", dict(mode="S4_BranchA_Fade", use_ml=True, pt_min=0.45, sweep_or_wick=True,  sl_atr=1.8, tp_mult=0.55, trail_atr=0.0)),
        ("S4_FadeT(P(Turn)>=0.45+Trail)",dict(mode="S4_BranchA_Fade", use_ml=True, pt_min=0.45, sweep_or_wick=False, sl_atr=1.8, partial=True, tp_mult=0.55, trail_atr=1.8)),
    ]

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 114)
    log("REALISTIC XAUUSD CFD BACKTEST — ALL 4 ML NEXT ZIGZAG v2 STRATEGIES (10-RULE MT5-PARITY ENGINE)")
    log("Fixed Risk=$100/trade (1% of $10k) | Dynamic Spread+4.5x Rollover | Comm $7/lot | Vol Slippage | Gap Fill | SL-First | Wed 3x Swap")
    log("=" * 114)
    log(f"IS Walk-Forward (2010-2019): {len(ev_is):,} OnConfirm legs | Sealed OOS (2020-2026): {len(ev_oos):,} OnConfirm legs")

    for split_name, ev_df in [("IS WALK-FORWARD (2010-2019, Strict OOF)", ev_is), ("SEALED OOS (2020-2026, Frozen ONNX+LR)", ev_oos)]:
        log(f"\n=== {split_name} ===")
        log(f"{'Strategy':30s} | {'N':>5s} {'Tr/yr':>5s} | {'WR%':>5s} | {'PF_1x':>5s} {'PF_2x':>5s} | {'Net1x$':>8s} {'MaxDD$':>7s} {'RoMaD':>5s} | {'MCR%':>5s} {'Yrs+':>5s}")
        log("-" * 114)
        for name, cfg in configs:
            r1 = simulate_strategy(mkt, ev_df, mid_map, cfg, stress_mult=1.0)
            r2 = simulate_strategy(mkt, ev_df, mid_map, cfg, stress_mult=2.0)
            if r1["n"] == 0:
                log(f"{name:30s} |     0")
                continue
            log(
                f"{name:30s} | {r1['n']:5d} {r1['tpy']:5.0f} | {r1['wr']:5.1f} | "
                f"{r1['pf']:5.2f} {r2['pf']:5.2f} | {r1['net']:+8.0f} {r1['max_dd']:7.0f} {r1['romad']:5.2f} | "
                f"{r1['mcr']:5.1f} {r1['pos_yrs']:>5s}"
            )

    # Print Year-by-Year for top OOS strategies
    log("\n=== OOS (2020-2026) YEAR-BY-YEAR NET USD ($100 Risk/Trade, Realistic 1x Cost) ===")
    for name, cfg in configs:
        r1 = simulate_strategy(mkt, ev_oos, mid_map, cfg, stress_mult=1.0)
        if r1["n"] >= 50 and r1["pf"] >= 1.05:
            ystr = " | ".join(f"{yr}:{val:+6.0f}" for yr, val in sorted(r1["yr_pnl"].items()))
            log(f"  {name:30s} (PF1x={r1['pf']:.2f}, PF2x={simulate_strategy(mkt, ev_oos, mid_map, cfg, 2.0)['pf']:.2f}) -> {ystr}")

    log(f"\nCompleted in {time.time() - t0:.1f}s")
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {OUT_REPORT}")


if __name__ == "__main__":
    main()
