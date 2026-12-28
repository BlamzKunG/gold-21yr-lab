#!/usr/bin/env python3
"""
ML Next ZigZag v2 — Strictly Causal 64-Feature Dataset Builder (IS 2004-2019 | OOS 2020-2026)
Upgrades over v1 (41 features):
  +12 Price Structure, Liquidity Pools & Candle Rejection features:
      ahead_d1_lvl, behind_d1_lvl, ahead_w1_lvl, ahead_h8_lvl, ahead_h24_lvl,
      dist_prev_same_piv, dist_prev2_same_piv, swept_recent_piv, piv_cluster_cnt,
      dir_rej_wick, dir_close_pos, ext_bar_rej_wick
  +11 Multi-Timeframe Causal H1 ZigZag + H4 Trend + IS Session Volatility Clock:
      h1_zz_dir, m15_h1_aligned, h1_cur_leg_atr, h1_pullback_frac,
      h1_prev_leg1_atr, h1_bars_since_piv, dir_h1_ema200, dir_h1_ret24,
      exp_vol_next2h, exp_vol_next6h, vol_accel_2h_6h
  + Exports strict-IS 24h Session Volatility LUT & 4x4 Gaussian Copula Cholesky matrix
    for Bimodal Two-Branch Correlated Fan generation in Colab and MQL5.
"""
import json
import os
import time
import numpy as np
import pandas as pd

DATA_PATH = "/root/Zerith-Selene/data/XAU_15m_data.csv"
OUT_DIR = "/root/gold_21yr_lab/ml_next_zigzag_v2"
ZZ_K = 4.0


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


def run_h1_causal_zigzag(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray, k_atr: float) -> pd.DataFrame:
    """Strictly causal H1 ATR-ZigZag state vector at every closed H1 bar."""
    n = len(c)
    zz_dir = np.full(n, np.nan)
    cur_leg_atr = np.full(n, np.nan)
    pb_frac = np.full(n, np.nan)
    prev_leg1_atr = np.full(n, np.nan)
    bars_since_piv = np.full(n, np.nan)

    start = int(np.argmax(np.isfinite(atr) & (atr > 0)))
    cur_dir = 1
    piv_bar = start
    piv_px = float(l[start])
    ext_bar = start
    ext_px = float(h[start])
    last_leg_atr = np.nan

    for t in range(start + 1, n):
        at = float(atr[t])
        if not np.isfinite(at) or at <= 1e-9:
            continue
        ht, lt, ct = float(h[t]), float(l[t]), float(c[t])
        if cur_dir == 1:
            if ht > ext_px:
                ext_px, ext_bar = ht, t
            if (ext_px - lt) >= k_atr * at:
                last_leg_atr = (ext_px - piv_px) / at
                cur_dir = -1
                piv_bar, piv_px = ext_bar, ext_px
                ext_bar, ext_px = t, lt
        else:
            if lt < ext_px:
                ext_px, ext_bar = lt, t
            if (ht - ext_px) >= k_atr * at:
                last_leg_atr = (piv_px - ext_px) / at
                cur_dir = 1
                piv_bar, piv_px = ext_bar, ext_px
                ext_bar, ext_px = t, ht

        if np.isfinite(last_leg_atr):
            zz_dir[t] = float(cur_dir)
            cur_leg_atr[t] = float(cur_dir) * (ext_px - piv_px) / at
            pb = max(0.0, float(cur_dir) * (ext_px - ct) / at)
            pb_frac[t] = pb / k_atr
            prev_leg1_atr[t] = last_leg_atr
            bars_since_piv[t] = float(t - piv_bar)

    return pd.DataFrame(
        {
            "h1_zz_dir": zz_dir,
            "h1_cur_leg_atr": np.clip(cur_leg_atr, -30, 30),
            "h1_pullback_frac": np.clip(pb_frac, 0, 5),
            "h1_prev_leg1_atr": np.clip(prev_leg1_atr, 0, 40),
            "h1_bars_since_piv": np.clip(bars_since_piv, 0, 500),
        }
    )


def run_m15_causal_zigzag(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray, k_atr: float):
    """Causal M15 ATR-ZigZag capturing both v1 state and v2 pivot-structure/sweep features."""
    n = len(c)
    start = int(np.argmax(np.isfinite(atr) & (atr > 0)))
    cur_dir = 1
    piv_bar = start
    piv_px = float(l[start])
    ext_bar = start
    ext_px = float(h[start])
    confirm_bar = start

    pivots = []       # (piv_bar, piv_px, piv_dir, confirm_bar)
    leg_hist = []     # (leg_atr, leg_bars, piv_px, piv_dir)
    on_confirm_meta = []
    mid_leg_meta = []
    mid_captured_for_leg = False

    for t in range(start + 1, n):
        at = float(atr[t])
        if not np.isfinite(at) or at <= 1e-9:
            continue
        ht, lt, ct = float(h[t]), float(l[t]), float(c[t])

        flipped = False
        if cur_dir == 1:
            if ht > ext_px:
                ext_px, ext_bar = ht, t
            if (ext_px - lt) >= k_atr * at:
                leg_size_atr = (ext_px - piv_px) / at
                leg_dur = max(1, ext_bar - piv_bar)
                pivots.append((ext_bar, ext_px, 1, t))
                leg_hist.append((leg_size_atr, leg_dur, ext_px, 1))
                cur_dir = -1
                piv_bar, piv_px = ext_bar, ext_px
                ext_bar, ext_px = t, lt
                confirm_bar = t
                flipped = True
                mid_captured_for_leg = False
        else:
            if lt < ext_px:
                ext_px, ext_bar = lt, t
            if (ht - ext_px) >= k_atr * at:
                leg_size_atr = (piv_px - ext_px) / at
                leg_dur = max(1, ext_bar - piv_bar)
                pivots.append((ext_bar, ext_px, -1, t))
                leg_hist.append((leg_size_atr, leg_dur, ext_px, -1))
                cur_dir = 1
                piv_bar, piv_px = ext_bar, ext_px
                ext_bar, ext_px = t, ht
                confirm_bar = t
                flipped = True
                mid_captured_for_leg = False

        if len(leg_hist) < 4:
            continue

        cur_leg_id = len(pivots)
        pl1_atr, pl1_bars, px1, _ = leg_hist[-1]
        pl2_atr, pl2_bars, px2, _ = leg_hist[-2]
        pl3_atr, pl3_bars, px3, _ = leg_hist[-3]
        _, _, px4, _ = leg_hist[-4]

        struct_break = (px1 - px3) / at if cur_dir == -1 else (px3 - px1) / at
        cur_leg_atr = cur_dir * (ext_px - piv_px) / at
        cur_leg_bars = t - piv_bar
        bars_since_ext = t - ext_bar
        pullback_atr = max(0.0, cur_dir * (ext_px - ct) / at)
        pullback_frac = pullback_atr / k_atr

        # --- NEW v2 Structure, Liquidity Pool & Sweep features ---
        # px2 is the most recent prior pivot in the SAME direction as cur_dir!
        # (e.g. if cur_dir == +1, px1 is the Low we started from, px2 is the prior High, px4 is the High before that)
        dist_prev_same_piv = float(np.clip(cur_dir * (px2 - ext_px) / at, -20.0, 20.0))
        dist_prev2_same_piv = float(np.clip(cur_dir * (px4 - ext_px) / at, -20.0, 20.0))

        # Classic Liquidity Sweep: ext_px poked 0..1.2 ATR beyond px2, but Close[t] closed back inside px2
        beyond_atr = cur_dir * (ext_px - px2) / at
        closed_inside = (cur_dir * (px2 - ct) > 0.0)
        swept_recent_piv = 1.0 if (0.0 <= beyond_atr <= 1.2 and closed_inside) else 0.0

        # Pivot cluster density: how many of the last 10 confirmed pivots sit within +-1.5 ATR of ext_px
        recent_pivs = leg_hist[-10:]
        piv_cluster_cnt = float(sum(1 for lp in recent_pivs if abs(lp[2] - ext_px) <= 1.5 * at))

        # Rejection wick specifically on the extreme bar of the current leg
        eo, eh, el, ec = float(o[ext_bar]), float(h[ext_bar]), float(l[ext_bar]), float(c[ext_bar])
        if cur_dir == 1:
            ext_rej = (eh - max(eo, ec)) / at
        else:
            ext_rej = (min(eo, ec) - el) / at
        ext_bar_rej_wick = float(np.clip(ext_rej, 0.0, 10.0))

        def make_state_row():
            return {
                "bar_idx": t,
                "leg_id": cur_leg_id,
                "zz_dir": cur_dir,
                "piv_bar": piv_bar,
                "piv_px": piv_px,
                "ext_bar": ext_bar,
                "ext_px": ext_px,
                "confirm_bar": confirm_bar,
                "prev_leg1_atr": pl1_atr,
                "prev_leg1_bars": pl1_bars,
                "prev_leg2_atr": pl2_atr,
                "prev_leg2_bars": pl2_bars,
                "prev_leg3_atr": pl3_atr,
                "prev_leg3_bars": pl3_bars,
                "retrace_12": pl1_atr / max(0.5, pl2_atr),
                "retrace_23": pl2_atr / max(0.5, pl3_atr),
                "speed_1": pl1_atr / max(1.0, pl1_bars),
                "speed_2": pl2_atr / max(1.0, pl2_bars),
                "struct_break_atr": struct_break,
                "cur_leg_atr": cur_leg_atr,
                "cur_leg_bars": cur_leg_bars,
                "bars_since_ext": bars_since_ext,
                "pullback_atr": pullback_atr,
                "pullback_frac": pullback_frac,
                "dist_prev_same_piv": dist_prev_same_piv,
                "dist_prev2_same_piv": dist_prev2_same_piv,
                "swept_recent_piv": swept_recent_piv,
                "piv_cluster_cnt": piv_cluster_cnt,
                "ext_bar_rej_wick": ext_bar_rej_wick,
            }

        if flipped:
            on_confirm_meta.append(make_state_row())
        elif (not mid_captured_for_leg) and (pullback_frac >= 0.30) and (t > confirm_bar):
            mid_leg_meta.append(make_state_row())
            mid_captured_for_leg = True

    return pivots, on_confirm_meta, mid_leg_meta


def attach_targets(rows: list[dict], pivots: list[tuple], c: np.ndarray, atr: np.ndarray) -> pd.DataFrame:
    n_piv = len(pivots)
    out = []
    for r in rows:
        lid = r["leg_id"]
        if lid + 1 >= n_piv:
            continue
        p1_bar, p1_px, p1_dir, p1_conf = pivots[lid]
        p2_bar, p2_px, p2_dir, p2_conf = pivots[lid + 1]
        cur_dir = r["zz_dir"]
        assert p1_dir == cur_dir and p2_dir == -cur_dir

        t = r["bar_idx"]
        at = float(atr[t])
        ct = float(c[t])
        ext_bar = r["ext_bar"]
        ext_px = r["ext_px"]

        y_turned = 1 if (p1_bar <= ext_bar) else 0
        y_ext_atr = max(0.0, cur_dir * (p1_px - ext_px) / at)
        y_bars_p1 = max(0, p1_bar - t)
        y_leg2_atr = max(0.0, (-cur_dir) * (p2_px - p1_px) / at)
        y_bars_p2 = max(1, p2_bar - p1_bar)
        y_to_p1_atr = cur_dir * (p1_px - ct) / at
        y_to_p2_atr = cur_dir * (p2_px - ct) / at

        row = dict(r)
        row.update(
            {
                "p1_bar": p1_bar, "p1_px": p1_px, "p1_conf_bar": p1_conf,
                "p2_bar": p2_bar, "p2_px": p2_px,
                "y_turned": y_turned,
                "y_ext_atr": y_ext_atr,
                "y_bars_p1": y_bars_p1,
                "y_leg2_atr": y_leg2_atr,
                "y_bars_p2": y_bars_p2,
                "y_to_p1_atr": y_to_p1_atr,
                "y_to_p2_atr": y_to_p2_atr,
            }
        )
        out.append(row)
    return pd.DataFrame(out)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=";")
    df["dt_srv"] = pd.to_datetime(df["Date"], format="%Y.%m.%d %H:%M")
    df = df.sort_values("dt_srv").drop_duplicates(subset=["dt_srv"]).reset_index(drop=True)
    assert int(df[["Open", "High", "Low", "Close", "Volume"]].isna().sum().sum()) == 0

    ny_wall = df["dt_srv"] - pd.Timedelta(hours=7)
    df["dt_utc"] = (
        ny_wall.dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    df["m15_close_utc"] = df["dt_utc"] + pd.Timedelta(minutes=15)
    df["srv_date"] = df["dt_srv"].dt.normalize()

    # M15 stationary features (v1 + v2)
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    atr5 = compute_atr(df, 5)
    atr14 = compute_atr(df, 14)
    atr50 = compute_atr(df, 50)
    df["atr14"] = atr14
    df["atr5_50"] = (atr5 / atr50).clip(-20, 20)
    df["atr_pct"] = (atr14 / c).clip(-20, 20)
    for k in [20, 50, 200]:
        ema = c.ewm(span=k, adjust=False).mean()
        df[f"ema_dist_{k}"] = ((c - ema) / atr14).clip(-20, 20)
    for w in [12, 24]:
        path = c.diff().abs().rolling(w).sum().replace(0.0, np.nan)
        df[f"eff{w}"] = (c - c.shift(w)).abs() / path
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std(ddof=0)
    df["bb_width20"] = ((4.0 * std20) / sma20).clip(0, 20)
    df["rsi2"] = wilder_rsi(c, 2)
    df["rsi14"] = wilder_rsi(c, 14)
    df["body_atr"] = ((c - o) / atr14).clip(-20, 20)
    df["rng_atr"] = ((h - l) / atr14).clip(0, 20)
    vol_ma = v.rolling(20).mean().replace(0.0, np.nan)
    df["vol_ratio"] = (v / vol_ma).clip(0, 10)

    # Prior 8h (32 M15) and 24h (96 M15) highs/lows strictly BEFORE bar t (shift(1))
    df["hi32_prev"] = h.shift(1).rolling(32, min_periods=32).max()
    df["lo32_prev"] = l.shift(1).rolling(32, min_periods=32).min()
    df["hi96_prev"] = h.shift(1).rolling(96, min_periods=96).max()
    df["lo96_prev"] = l.shift(1).rolling(96, min_periods=96).min()

    # Candle rejection anatomy
    df["up_wick_atr"] = ((h - np.maximum(o, c)) / atr14).clip(0, 10)
    df["dn_wick_atr"] = ((np.minimum(o, c) - l) / atr14).clip(0, 10)
    df["close_pos"] = ((c - l) / (h - l).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)

    # Strictly closed H1 context + Causal H1 ZigZag + H4-equivalent trend
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    h1 = df.set_index("dt_utc").resample("1h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h1["h1_close_utc"] = h1["dt_utc"] + pd.Timedelta(hours=1)
    h1["h1_atr14"] = compute_atr(h1, 14)
    h1_ema50 = h1["Close"].ewm(span=50, adjust=False).mean()
    h1_ema200 = h1["Close"].ewm(span=200, adjust=False).mean()
    h1["h1_ema50_dist"] = ((h1["Close"] - h1_ema50) / h1["h1_atr14"]).clip(-20, 20)
    h1["h1_ema200_dist"] = ((h1["Close"] - h1_ema200) / h1["h1_atr14"]).clip(-20, 20)
    h1["h1_ret24"] = ((h1["Close"] - h1["Close"].shift(24)) / h1["h1_atr14"]).clip(-20, 20)
    h1_path = h1["Close"].diff().abs().rolling(12).sum().replace(0.0, np.nan)
    h1["h1_eff12"] = (h1["Close"] - h1["Close"].shift(12)).abs() / h1_path

    h1_zz = run_h1_causal_zigzag(
        h1["High"].to_numpy(), h1["Low"].to_numpy(), h1["Close"].to_numpy(), h1["h1_atr14"].to_numpy(), ZZ_K
    )
    h1 = pd.concat([h1, h1_zz], axis=1)
    h1_ctx = h1[
        [
            "h1_close_utc", "h1_atr14", "h1_ema50_dist", "h1_ema200_dist", "h1_ret24", "h1_eff12",
            "h1_zz_dir", "h1_cur_leg_atr", "h1_pullback_frac", "h1_prev_leg1_atr", "h1_bars_since_piv",
        ]
    ].sort_values("h1_close_utc")

    # Strictly closed D1 NY-Close context (PDH/PDL + 5-day rolling Weekly H/L)
    d1 = df.groupby("srv_date", as_index=False).agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), last_utc=("dt_utc", "max"),
    ).sort_values("srv_date").reset_index(drop=True)
    d1["d1_close_utc"] = d1["last_utc"] + pd.Timedelta(minutes=15)
    d1["d1_prev_atr14"] = compute_atr(d1, 14)
    d1["d1_prev_close"] = d1["Close"]
    d1["d1_prev_high"] = d1["High"]
    d1["d1_prev_low"] = d1["Low"]
    d1["w1_prev_high"] = d1["High"].rolling(5, min_periods=5).max()
    d1["w1_prev_low"] = d1["Low"].rolling(5, min_periods=5).min()
    d1_ctx = d1[
        ["d1_close_utc", "d1_prev_close", "d1_prev_high", "d1_prev_low", "w1_prev_high", "w1_prev_low", "d1_prev_atr14"]
    ].sort_values("d1_close_utc")

    df = pd.merge_asof(df.sort_values("m15_close_utc"), h1_ctx, left_on="m15_close_utc", right_on="h1_close_utc", direction="backward")
    df = pd.merge_asof(df, d1_ctx, left_on="m15_close_utc", right_on="d1_close_utc", direction="backward")
    df = df.sort_values("dt_srv").reset_index(drop=True)

    df["m15_h1_atr"] = (df["atr14"] / df["h1_atr14"]).clip(0, 10)
    df["d1_dist_atr"] = ((df["Close"] - df["d1_prev_close"]) / df["d1_prev_atr14"]).clip(-20, 20)
    df["m15_d1_atr"] = (df["atr14"] / df["d1_prev_atr14"]).clip(0, 10)

    # Strict IS (2004-2019) 24-hour UTC Session Volatility Clock LUT
    df["utc_hr_int"] = df["dt_utc"].dt.hour
    is_mask = df["dt_utc"] < pd.Timestamp("2020-01-01")
    is_rel = (df.loc[is_mask, "atr14"] / df.loc[is_mask, "d1_prev_atr14"]).replace([np.inf, -np.inf], np.nan)
    hr_means = is_rel.groupby(df.loc[is_mask, "utc_hr_int"]).mean()
    overall_mean = float(hr_means.mean())
    vol_lut = [float(hr_means.get(hr_i, overall_mean) / overall_mean) for hr_i in range(24)]

    # Expected upcoming 2h and 6h volatility from strict-IS LUT (deterministic function of UTC hour!)
    hr_int = df["utc_hr_int"].to_numpy()
    lut_arr = np.array(vol_lut, dtype=np.float64)
    exp2 = np.array([(lut_arr[(hi + 0) % 24] + lut_arr[(hi + 1) % 24]) / 2.0 for hi in hr_int])
    exp6 = np.array([np.mean([lut_arr[(hi + k) % 24] for k in range(6)]) for hi in hr_int])
    df["exp_vol_next2h"] = exp2
    df["exp_vol_next6h"] = exp6
    df["vol_accel_2h_6h"] = (exp2 / np.maximum(0.1, exp6)).clip(0.2, 5.0)

    # Calendar (UTC)
    hr = df["dt_utc"].dt.hour + df["dt_utc"].dt.minute / 60.0
    dow = df["dt_utc"].dt.dayofweek
    df["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    df["is_mon"] = (dow == 0).astype(float)
    df["is_fri"] = (dow == 4).astype(float)

    # Run Causal M15 4.0-ATR ZigZag
    o_arr = df["Open"].to_numpy()
    h_arr = df["High"].to_numpy()
    l_arr = df["Low"].to_numpy()
    c_arr = df["Close"].to_numpy()
    a_arr = df["atr14"].to_numpy()

    pivots, on_conf_rows, mid_leg_rows = run_m15_causal_zigzag(o_arr, h_arr, l_arr, c_arr, a_arr, ZZ_K)
    print(f"Causal M15 {ZZ_K}-ATR ZigZag v2 finished in {time.time() - t0:.1f}s | pivots={len(pivots):,}")

    bar_feat_cols = [
        "dt_utc", "Open", "High", "Low", "Close", "atr14",
        "atr5_50", "atr_pct", "ema_dist_20", "ema_dist_50", "ema_dist_200",
        "eff12", "eff24", "bb_width20", "rsi2", "rsi14", "body_atr", "rng_atr", "vol_ratio",
        "h1_ema50_dist", "h1_ema200_dist", "h1_ret24", "h1_eff12",
        "h1_zz_dir", "h1_cur_leg_atr", "h1_pullback_frac", "h1_prev_leg1_atr", "h1_bars_since_piv",
        "m15_h1_atr", "d1_dist_atr", "m15_d1_atr",
        "d1_prev_high", "d1_prev_low", "w1_prev_high", "w1_prev_low",
        "hi32_prev", "lo32_prev", "hi96_prev", "lo96_prev",
        "up_wick_atr", "dn_wick_atr", "close_pos",
        "exp_vol_next2h", "exp_vol_next6h", "vol_accel_2h_6h",
        "hr_sin", "hr_cos", "dow_sin", "dow_cos", "is_mon", "is_fri",
    ]
    bar_tbl = df[bar_feat_cols]

    def finalize_ds(rows, name, fname):
        ev = attach_targets(rows, pivots, c_arr, a_arr)
        joined = pd.concat([ev.reset_index(drop=True), bar_tbl.iloc[ev["bar_idx"].to_numpy()].reset_index(drop=True)], axis=1)
        d = joined["zz_dir"].astype(float)
        at = joined["atr14"]
        cl = joined["Close"]

        # v1 directional features
        joined["dir_ema20"] = d * joined["ema_dist_20"]
        joined["dir_ema50"] = d * joined["ema_dist_50"]
        joined["dir_ema200"] = d * joined["ema_dist_200"]
        joined["dir_h1_ema50"] = d * joined["h1_ema50_dist"]
        joined["dir_d1_dist"] = d * joined["d1_dist_atr"]
        joined["dir_body_atr"] = d * joined["body_atr"]
        joined["dir_rsi14"] = np.where(d > 0, joined["rsi14"], 100.0 - joined["rsi14"])
        joined["dir_rsi2"] = np.where(d > 0, joined["rsi2"], 100.0 - joined["rsi2"])

        # v2 directional structure / liquidity / H1-H4 features
        joined["ahead_d1_lvl"] = np.where(d > 0, (joined["d1_prev_high"] - cl) / at, (cl - joined["d1_prev_low"]) / at).clip(-20, 20)
        joined["behind_d1_lvl"] = np.where(d > 0, (cl - joined["d1_prev_low"]) / at, (joined["d1_prev_high"] - cl) / at).clip(-20, 20)
        joined["ahead_w1_lvl"] = np.where(d > 0, (joined["w1_prev_high"] - cl) / at, (cl - joined["w1_prev_low"]) / at).clip(-20, 20)
        joined["ahead_h8_lvl"] = np.where(d > 0, (joined["hi32_prev"] - cl) / at, (cl - joined["lo32_prev"]) / at).clip(-20, 20)
        joined["ahead_h24_lvl"] = np.where(d > 0, (joined["hi96_prev"] - cl) / at, (cl - joined["lo96_prev"]) / at).clip(-20, 20)
        joined["dir_rej_wick"] = np.where(d > 0, joined["up_wick_atr"], joined["dn_wick_atr"])
        joined["dir_close_pos"] = np.where(d > 0, joined["close_pos"], 1.0 - joined["close_pos"])
        joined["m15_h1_aligned"] = d * joined["h1_zz_dir"]
        joined["dir_h1_ema200"] = d * joined["h1_ema200_dist"]
        joined["dir_h1_ret24"] = d * joined["h1_ret24"]

        joined = joined.dropna().reset_index(drop=True)
        out_p = os.path.join(OUT_DIR, fname)
        joined.to_parquet(out_p, index=False)
        is_s = joined[joined["dt_utc"] < pd.Timestamp("2020-01-01")]
        oos_s = joined[joined["dt_utc"] >= pd.Timestamp("2020-01-01")]
        print(
            f"  [{name:10s}] {fname} ({os.path.getsize(out_p)/1024/1024:.2f} MB) | "
            f"IS={len(is_s):,}, OOS={len(oos_s):,} | IS turned={100*is_s['y_turned'].mean():.1f}%"
        )
        return joined

    conf_df = finalize_ds(on_conf_rows, "OnConfirm", "zz_v2_on_confirm.parquet")
    finalize_ds(mid_leg_rows, "MidLeg", "zz_v2_mid_leg.parquet")

    # Compute strict-IS 4x4 Gaussian Copula Cholesky matrix for correlated Extending-Branch paths
    is_ext = conf_df[(conf_df["dt_utc"] < pd.Timestamp("2020-01-01")) & (conf_df["y_turned"] == 0)].copy()
    mat = np.column_stack([
        is_ext["y_ext_atr"].to_numpy(),
        np.log1p(is_ext["y_bars_p1"].to_numpy()),
        is_ext["y_leg2_atr"].to_numpy(),
        np.log1p(is_ext["y_bars_p2"].to_numpy()),
    ])
    # Spearman rank correlation -> Gaussian copula correlation (2*sin(pi*rho/6))
    ranks = np.apply_along_axis(lambda x: pd.Series(x).rank(pct=True).to_numpy(), 0, mat)
    rho_s = np.corrcoef(ranks, rowvar=False)
    corr_g = 2.0 * np.sin(np.pi * rho_s / 6.0)
    np.fill_diagonal(corr_g, 1.0)
    chol = np.linalg.cholesky(corr_g)

    # Also compute strict-IS 2x2 correlation for Turn-Branch (leg2, log_bars_p2)
    is_turn = conf_df[(conf_df["dt_utc"] < pd.Timestamp("2020-01-01")) & (conf_df["y_turned"] == 1)].copy()
    mat_t = np.column_stack([is_turn["y_leg2_atr"].to_numpy(), np.log1p(is_turn["y_bars_p2"].to_numpy())])
    ranks_t = np.apply_along_axis(lambda x: pd.Series(x).rank(pct=True).to_numpy(), 0, mat_t)
    rho_t = float(np.corrcoef(ranks_t, rowvar=False)[0, 1])
    corr_t = float(2.0 * np.sin(np.pi * rho_t / 6.0))

    priors = {
        "session_vol_lut_24h": [round(x, 6) for x in vol_lut],
        "ext_branch_corr_4x4": np.round(corr_g, 6).tolist(),
        "ext_branch_chol_4x4": np.round(chol, 6).tolist(),
        "turn_branch_corr_leg2_b2": round(corr_t, 6),
        "is_ext_n": int(len(is_ext)),
        "is_turn_n": int(len(is_turn)),
    }
    priors_p = os.path.join(OUT_DIR, "zz_v2_is_priors.json")
    with open(priors_p, "w", encoding="utf-8") as f:
        json.dump(priors, f, indent=2)
    print(f"  [IS Priors ] Saved {priors_p}")
    print(f"    IS 24h Vol LUT min={min(vol_lut):.3f} (hr {int(np.argmin(vol_lut)):02d} UTC) | max={max(vol_lut):.3f} (hr {int(np.argmax(vol_lut)):02d} UTC)")
    print(f"    IS Ext-Branch corr (ext,b1,leg2,b2): ext-b1={corr_g[0,1]:+.3f}, ext-leg2={corr_g[0,2]:+.3f}, leg2-b2={corr_g[2,3]:+.3f}")

    # Save 2026-01 slice for plotting
    jan26 = df[df["dt_utc"] >= pd.Timestamp("2026-01-01")][["dt_utc", "Open", "High", "Low", "Close", "atr14"]].copy()
    jan26["bar_idx"] = jan26.index.to_numpy()
    jan26.to_parquet(os.path.join(OUT_DIR, "m15_2026_jan.parquet"), index=False)


if __name__ == "__main__":
    main()
