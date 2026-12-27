#!/usr/bin/env python3
"""
Build strictly causal M15 4.0-ATR ZigZag event datasets (IS 2004-2019 | OOS 2020-2026)
Zero look-ahead:
  - Features at bar t use ONLY closed bars <= t (M15, prev closed H1, prev closed D1)
  - ZigZag state at bar t uses ONLY pivots confirmed at bar <= t
  - 2 non-overlapping event sets (1 row per ZigZag leg):
      1) zz_on_confirm.parquet : exact bar when a new ZigZag leg confirms
      2) zz_mid_leg.parquet    : first bar inside a leg where pullback_frac >= 0.30
  - Also exports m15_2026_jan.parquet for visual sample plotting on Colab.
"""
import os
import time
import numpy as np
import pandas as pd

DATA_PATH = "/root/Zerith-Selene/data/XAU_15m_data.csv"
OUT_DIR = "/root/gold_21yr_lab/ml_next_zigzag"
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


def run_causal_zigzag(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray, k_atr: float):
    """
    Causal ATR-ZigZag state machine.
    Returns:
      pivots: list of tuples (piv_bar, piv_px, piv_dir, confirm_bar)
              piv_dir = +1 means Pivot High; -1 means Pivot Low
      on_confirm_rows: list of dicts captured strictly at confirm_bar (1 per leg)
      mid_leg_rows:    list of dicts captured at first bar in leg with pullback_frac >= 0.30 (<=1 per leg)
    """
    n = len(c)
    start = int(np.argmax(np.isfinite(atr) & (atr > 0)))
    cur_dir = 1
    piv_bar = start
    piv_px = float(l[start])
    ext_bar = start
    ext_px = float(h[start])
    confirm_bar = start

    pivots = []  # (piv_bar, piv_px, piv_dir, confirm_bar)
    leg_hist = []  # list of (leg_atr, leg_bars, piv_px, piv_dir)
    on_confirm_meta = []  # dicts indexed by leg_id = len(pivots) (waiting for next 2 pivots)
    mid_leg_meta = []

    mid_captured_for_leg = False

    for t in range(start + 1, n):
        at = float(atr[t])
        if not np.isfinite(at) or at <= 1e-9:
            continue
        ht = float(h[t])
        lt = float(l[t])
        ct = float(c[t])

        flipped = False
        if cur_dir == 1:
            if ht > ext_px:
                ext_px = ht
                ext_bar = t
            if (ext_px - lt) >= k_atr * at:
                # Confirm Pivot High at ext_bar
                leg_size_atr = (ext_px - piv_px) / at
                leg_dur = max(1, ext_bar - piv_bar)
                pivots.append((ext_bar, ext_px, 1, t))
                leg_hist.append((leg_size_atr, leg_dur, ext_px, 1))
                # Start new DOWN leg
                cur_dir = -1
                piv_bar = ext_bar
                piv_px = ext_px
                ext_bar = t
                ext_px = lt
                confirm_bar = t
                flipped = True
                mid_captured_for_leg = False
        else:
            if lt < ext_px:
                ext_px = lt
                ext_bar = t
            if (ht - ext_px) >= k_atr * at:
                # Confirm Pivot Low at ext_bar
                leg_size_atr = (piv_px - ext_px) / at
                leg_dur = max(1, ext_bar - piv_bar)
                pivots.append((ext_bar, ext_px, -1, t))
                leg_hist.append((leg_size_atr, leg_dur, ext_px, -1))
                # Start new UP leg
                cur_dir = 1
                piv_bar = ext_bar
                piv_px = ext_px
                ext_bar = t
                ext_px = ht
                confirm_bar = t
                flipped = True
                mid_captured_for_leg = False

        # Only start recording once we have at least 4 confirmed pivots for clean history
        if len(leg_hist) < 4:
            continue

        cur_leg_id = len(pivots)  # this leg will be completed by pivots[cur_leg_id]
        pl1_atr, pl1_bars, px1, _ = leg_hist[-1]
        pl2_atr, pl2_bars, px2, _ = leg_hist[-2]
        pl3_atr, pl3_bars, px3, _ = leg_hist[-3]
        _, _, px4, _ = leg_hist[-4]

        # Structure: did the most recent confirmed pivot break the same-side pivot 2 swings ago?
        # If cur_dir == -1, last pivot (px1) was a High, and px3 was the previous High.
        # If cur_dir == +1, last pivot (px1) was a Low,  and px3 was the previous Low.
        struct_break = (px1 - px3) / at if cur_dir == -1 else (px3 - px1) / at
        cur_leg_atr = cur_dir * (ext_px - piv_px) / at
        cur_leg_bars = t - piv_bar
        bars_since_ext = t - ext_bar
        pullback_atr = max(0.0, cur_dir * (ext_px - ct) / at)
        pullback_frac = pullback_atr / k_atr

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
        assert p1_dir == cur_dir and p2_dir == -cur_dir, f"Pivot alternation broken at leg {lid}"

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

        # Price targets from Close[t]
        y_to_p1_atr = cur_dir * (p1_px - ct) / at
        y_to_p2_atr = cur_dir * (p2_px - ct) / at
        y_net_p1_bps = 10000.0 * cur_dir * (p1_px - ct) / ct
        y_net_confirm_bps = 10000.0 * cur_dir * (float(c[p1_conf]) - ct) / ct

        row = dict(r)
        row.update(
            {
                "p1_bar": p1_bar,
                "p1_px": p1_px,
                "p1_conf_bar": p1_conf,
                "p2_bar": p2_bar,
                "p2_px": p2_px,
                "y_turned": y_turned,
                "y_ext_atr": y_ext_atr,
                "y_bars_p1": y_bars_p1,
                "y_leg2_atr": y_leg2_atr,
                "y_bars_p2": y_bars_p2,
                "y_to_p1_atr": y_to_p1_atr,
                "y_to_p2_atr": y_to_p2_atr,
                "y_net_p1_bps": y_net_p1_bps,
                "y_net_confirm_bps": y_net_confirm_bps,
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

    # M15 stationary features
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

    # Strictly closed previous H1 context
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    h1 = df.set_index("dt_utc").resample("1h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h1["h1_close_utc"] = h1["dt_utc"] + pd.Timedelta(hours=1)
    h1["h1_atr14"] = compute_atr(h1, 14)
    h1_ema50 = h1["Close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema50_dist"] = ((h1["Close"] - h1_ema50) / h1["h1_atr14"]).clip(-20, 20)
    h1_path = h1["Close"].diff().abs().rolling(12).sum().replace(0.0, np.nan)
    h1["h1_eff12"] = (h1["Close"] - h1["Close"].shift(12)).abs() / h1_path
    h1_ctx = h1[["h1_close_utc", "h1_atr14", "h1_ema50_dist", "h1_eff12"]].sort_values("h1_close_utc")

    # Strictly closed previous D1 NY-Close context
    d1 = df.groupby("srv_date", as_index=False).agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), last_utc=("dt_utc", "max"),
    ).sort_values("srv_date").reset_index(drop=True)
    d1["d1_close_utc"] = d1["last_utc"] + pd.Timedelta(minutes=15)
    d1["d1_prev_atr14"] = compute_atr(d1, 14)
    d1["d1_prev_close"] = d1["Close"]
    d1_ctx = d1[["d1_close_utc", "d1_prev_close", "d1_prev_atr14"]].sort_values("d1_close_utc")

    df = pd.merge_asof(df.sort_values("m15_close_utc"), h1_ctx, left_on="m15_close_utc", right_on="h1_close_utc", direction="backward")
    df = pd.merge_asof(df, d1_ctx, left_on="m15_close_utc", right_on="d1_close_utc", direction="backward")
    df = df.sort_values("dt_srv").reset_index(drop=True)

    df["m15_h1_atr"] = (df["atr14"] / df["h1_atr14"]).clip(0, 10)
    df["d1_dist_atr"] = ((df["Close"] - df["d1_prev_close"]) / df["d1_prev_atr14"]).clip(-20, 20)
    df["m15_d1_atr"] = (df["atr14"] / df["d1_prev_atr14"]).clip(0, 10)

    # Calendar (UTC)
    hr = df["dt_utc"].dt.hour + df["dt_utc"].dt.minute / 60.0
    dow = df["dt_utc"].dt.dayofweek
    df["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    df["is_mon"] = (dow == 0).astype(float)
    df["is_fri"] = (dow == 4).astype(float)

    # Run Causal 4.0-ATR ZigZag
    h_arr = df["High"].to_numpy()
    l_arr = df["Low"].to_numpy()
    c_arr = df["Close"].to_numpy()
    a_arr = df["atr14"].to_numpy()

    pivots, on_conf_rows, mid_leg_rows = run_causal_zigzag(h_arr, l_arr, c_arr, a_arr, ZZ_K)
    print(f"Causal {ZZ_K}-ATR ZigZag finished in {time.time() - t0:.1f}s | total confirmed pivots={len(pivots):,}")

    # Verify strict alternation
    for i in range(1, len(pivots)):
        assert pivots[i][2] == -pivots[i - 1][2], f"Non-alternating pivots at {i}"
        assert pivots[i][0] >= pivots[i - 1][0], f"Non-monotonic pivot bars at {i}"

    # Join bar features to event snapshots
    bar_feat_cols = [
        "dt_utc", "Open", "High", "Low", "Close", "atr14",
        "atr5_50", "atr_pct", "ema_dist_20", "ema_dist_50", "ema_dist_200",
        "eff12", "eff24", "bb_width20", "rsi2", "rsi14", "body_atr", "rng_atr", "vol_ratio",
        "h1_ema50_dist", "h1_eff12", "m15_h1_atr", "d1_dist_atr", "m15_d1_atr",
        "hr_sin", "hr_cos", "dow_sin", "dow_cos", "is_mon", "is_fri",
    ]
    bar_tbl = df[bar_feat_cols]

    def finalize_ds(rows, name, fname):
        ev = attach_targets(rows, pivots, c_arr, a_arr)
        joined = pd.concat([ev.reset_index(drop=True), bar_tbl.iloc[ev["bar_idx"].to_numpy()].reset_index(drop=True)], axis=1)
        # Signed directional features (aligned with current zz_dir!)
        d = joined["zz_dir"].astype(float)
        joined["dir_ema20"] = d * joined["ema_dist_20"]
        joined["dir_ema50"] = d * joined["ema_dist_50"]
        joined["dir_ema200"] = d * joined["ema_dist_200"]
        joined["dir_h1_ema50"] = d * joined["h1_ema50_dist"]
        joined["dir_d1_dist"] = d * joined["d1_dist_atr"]
        joined["dir_body_atr"] = d * joined["body_atr"]
        joined["dir_rsi14"] = np.where(d > 0, joined["rsi14"], 100.0 - joined["rsi14"])
        joined["dir_rsi2"] = np.where(d > 0, joined["rsi2"], 100.0 - joined["rsi2"])

        joined = joined.dropna().reset_index(drop=True)
        out_p = os.path.join(OUT_DIR, fname)
        joined.to_parquet(out_p, index=False)
        is_s = joined[joined["dt_utc"] < pd.Timestamp("2020-01-01")]
        oos_s = joined[joined["dt_utc"] >= pd.Timestamp("2020-01-01")]
        sz = os.path.getsize(out_p) / (1024 * 1024)
        print(
            f"  [{name:10s}] {fname} ({sz:.2f} MB) | IS={len(is_s):,}, OOS={len(oos_s):,} | "
            f"IS turned={100*is_s['y_turned'].mean():.1f}% | med_ext={is_s['y_ext_atr'].median():.2f} ATR | "
            f"med_bars_p1={is_s['y_bars_p1'].median():.0f} | med_leg2={is_s['y_leg2_atr'].median():.2f} ATR ({is_s['y_bars_p2'].median():.0f} bars = {is_s['y_bars_p2'].median()*0.25:.1f}h)"
        )

    finalize_ds(on_conf_rows, "OnConfirm", "zz_on_confirm.parquet")
    finalize_ds(mid_leg_rows, "MidLeg", "zz_mid_leg.parquet")

    # Save 2026-01 M15 OHLC slice + bar_idx for visual plotting
    jan26 = df[df["dt_utc"] >= pd.Timestamp("2026-01-01")][["dt_utc", "Open", "High", "Low", "Close", "atr14"]].copy()
    jan26["bar_idx"] = jan26.index.to_numpy()
    jan_p = os.path.join(OUT_DIR, "m15_2026_jan.parquet")
    jan26.to_parquet(jan_p, index=False)
    print(f"  [PlotSlice ] m15_2026_jan.parquet ({os.path.getsize(jan_p)/1024:.1f} KB, {len(jan26):,} bars)")


if __name__ == "__main__":
    main()
