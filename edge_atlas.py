#!/usr/bin/env python3
"""
21-Year Gold Edge Atlas (In-Sample Discovery Only: 2004-06-11 -> 2019-12-31)
Reads /root/Zerith-Selene/data/XAU_15m_data.csv (read-only).
Out-of-Sample (2020-01-01 -> 2026-01-30) remains STRICTLY SEALED during discovery.
"""
import os
import sys
import numpy as np
import pandas as pd

DATA_PATH = "/root/Zerith-Selene/data/XAU_15m_data.csv"
OUT_DIR = "/root/gold_21yr_lab"
REPORT_PATH = os.path.join(OUT_DIR, "atlas_report_is_2004_2019.txt")

ERAS = [
    ("E1", "2004-06-11", "2008-12-31", "Early Bull + GFC 2008"),
    ("E2", "2009-01-01", "2012-12-31", "QE Bull + 2011 Peak"),
    ("E3", "2013-01-01", "2015-12-31", "Bear Crash 2013-2015"),
    ("E4", "2016-01-01", "2019-12-31", "Sideways / Recovery"),
]

COST_BPS_1X = 1.5
COST_BPS_2X = 3.0


def wilder_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    alpha = 1.0 / period
    avg_up = up.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_dn = dn.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_dn.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_dn > 0, 100.0)
    return rsi


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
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


def assign_era(ts: pd.Timestamp) -> str:
    if ts <= pd.Timestamp("2008-12-31 23:59:59"):
        return "E1"
    if ts <= pd.Timestamp("2012-12-31 23:59:59"):
        return "E2"
    if ts <= pd.Timestamp("2015-12-31 23:59:59"):
        return "E3"
    return "E4"


def simulate_trades_numpy(
    times_ns: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
    sig: np.ndarray,
    sl_mult: float = 1.5,
    tp_mult: float | None = 3.0,
    tp_price_arr: np.ndarray | None = None,
    exit_long_cond: np.ndarray | None = None,
    exit_short_cond: np.ndarray | None = None,
    max_hold_bars: int = 500,
    sl_price_arr: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Signal checked at closed bar i -> market entry at Open[i+1].
    Worst-case intra-bar: SL checked before TP on every bar j >= i+1.
    """
    n = len(o)
    trades = []
    i = 0
    while i < n - 2:
        side = int(sig[i])
        if side == 0 or not np.isfinite(atr[i]) or atr[i] <= 0.0:
            i += 1
            continue

        entry_idx = i + 1
        entry_px = float(o[entry_idx])
        risk = float(sl_mult * atr[i])
        if sl_price_arr is not None and np.isfinite(sl_price_arr[i]):
            sl_px = float(sl_price_arr[i])
            risk = abs(entry_px - sl_px)
        else:
            sl_px = entry_px - side * risk

        if risk <= 1e-9:
            i += 1
            continue

        if tp_price_arr is not None and np.isfinite(tp_price_arr[i]):
            tp_px = float(tp_price_arr[i])
            if (side == 1 and tp_px <= entry_px) or (side == -1 and tp_px >= entry_px):
                i += 1
                continue
        elif tp_mult is not None:
            tp_px = entry_px + side * (tp_mult * float(atr[i]))
        else:
            tp_px = None

        exit_idx = min(n - 1, entry_idx + max_hold_bars - 1)
        exit_px = float(c[exit_idx])
        reason = "TIME"

        max_j = min(n - 1, entry_idx + max_hold_bars - 1)
        for j in range(entry_idx, max_j + 1):
            oj = float(o[j])
            hj = float(h[j])
            lj = float(l[j])

            # 1. Check Open gap past SL (worst-case)
            if side == 1 and oj <= sl_px:
                exit_idx, exit_px, reason = j, oj, "SL_GAP"
                break
            if side == -1 and oj >= sl_px:
                exit_idx, exit_px, reason = j, oj, "SL_GAP"
                break

            # 2. Check intra-bar SL before TP (worst-case!)
            if side == 1 and lj <= sl_px:
                exit_idx, exit_px, reason = j, sl_px, "SL"
                break
            if side == -1 and hj >= sl_px:
                exit_idx, exit_px, reason = j, sl_px, "SL"
                break

            # 3. Check Open gap past TP or intra-bar TP
            if tp_px is not None:
                if side == 1 and oj >= tp_px:
                    exit_idx, exit_px, reason = j, oj, "TP_GAP"
                    break
                if side == -1 and oj <= tp_px:
                    exit_idx, exit_px, reason = j, oj, "TP_GAP"
                    break
                if side == 1 and hj >= tp_px:
                    exit_idx, exit_px, reason = j, tp_px, "TP"
                    break
                if side == -1 and lj <= tp_px:
                    exit_idx, exit_px, reason = j, tp_px, "TP"
                    break

            # 4. Signal-based exit evaluated at Close[j] -> exit Open[j+1]
            if j + 1 < n:
                if side == 1 and exit_long_cond is not None and exit_long_cond[j]:
                    exit_idx, exit_px, reason = j + 1, float(o[j + 1]), "SIG"
                    break
                if side == -1 and exit_short_cond is not None and exit_short_cond[j]:
                    exit_idx, exit_px, reason = j + 1, float(o[j + 1]), "SIG"
                    break

            if j == max_j:
                exit_idx, exit_px, reason = j, float(c[j]), "TIME"

        raw_pnl = side * (exit_px - entry_px)
        raw_r = raw_pnl / risk
        cost1_r = (COST_BPS_1X * 1e-4 * entry_px) / risk
        cost2_r = (COST_BPS_2X * 1e-4 * entry_px) / risk
        bps_1x = 10000.0 * (raw_pnl / entry_px) - COST_BPS_1X

        trades.append(
            {
                "entry_ns": int(times_ns[entry_idx]),
                "exit_ns": int(times_ns[exit_idx]),
                "side": side,
                "entry_px": entry_px,
                "exit_px": exit_px,
                "risk": risk,
                "r_raw": raw_r,
                "r_1x": raw_r - cost1_r,
                "r_2x": raw_r - cost2_r,
                "bps_1x": bps_1x,
                "reason": reason,
            }
        )
        i = exit_idx + 1

    if not trades:
        return pd.DataFrame(
            columns=["entry_dt", "exit_dt", "side", "entry_px", "exit_px", "risk", "r_raw", "r_1x", "r_2x", "bps_1x", "era"]
        )
    tdf = pd.DataFrame(trades)
    tdf["entry_dt"] = pd.to_datetime(tdf["entry_ns"])
    tdf["exit_dt"] = pd.to_datetime(tdf["exit_ns"])
    tdf["era"] = tdf["entry_dt"].map(assign_era)
    return tdf


def calc_pf(s: pd.Series) -> float:
    pos = float(s[s > 0].sum())
    neg = float(-s[s < 0].sum())
    return pos / neg if neg > 0 else (float("inf") if pos > 0 else 0.0)


def summarize_strategy(name: str, tdf: pd.DataFrame, years_span: float) -> tuple[dict, pd.Series]:
    if len(tdf) == 0:
        return {"name": name, "n": 0}, pd.Series(dtype=float)

    n = len(tdf)
    r_raw = tdf["r_raw"]
    r1 = tdf["r_1x"]
    r2 = tdf["r_2x"]
    wr1 = 100.0 * float((r1 > 0).mean())
    pf_raw = calc_pf(r_raw)
    pf_1x = calc_pf(r1)
    pf_2x = calc_pf(r2)
    exp1 = float(r1.mean())
    std1 = float(r1.std(ddof=1)) if n > 1 else 0.0
    t_stat = float(exp1 / (std1 / np.sqrt(n))) if std1 > 0 else 0.0

    # Monthly R consistency
    t_sorted = tdf.sort_values("exit_dt").reset_index(drop=True)
    t_sorted["ym"] = t_sorted["exit_dt"].dt.to_period("M")
    mo = t_sorted.groupby("ym")["r_1x"].sum()
    mcr = 100.0 * float((mo > 0).mean()) if len(mo) else 0.0

    # Max DD & Max Stagnation (calendar days) in R (1x)
    eq = t_sorted["r_1x"].cumsum().values
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = pk - eq
    max_dd = float(dd.max()) if len(dd) else 0.0
    uw = dd > 1e-9
    max_stag = 0.0
    if uw.any():
        ep = pd.Series(uw & ~np.r_[False, uw[:-1]]).cumsum()
        for _, g in t_sorted[uw].groupby(ep[uw]):
            d = (g["exit_dt"].iloc[-1] - g["exit_dt"].iloc[0]).total_seconds() / 86400.0
            if d > max_stag:
                max_stag = d

    era_pfs = {}
    eras_pos = 0
    for eid, _, _, _ in ERAS:
        sub = t_sorted[t_sorted["era"] == eid]["r_1x"]
        epf = calc_pf(sub) if len(sub) >= 10 else np.nan
        era_pfs[eid] = epf
        if np.isfinite(epf) and epf > 1.0:
            eras_pos += 1

    res = {
        "name": name,
        "n": n,
        "tr/yr": n / years_span,
        "WR1x%": wr1,
        "PF_raw": pf_raw,
        "PF_1x": pf_1x,
        "PF_2x": pf_2x,
        "ExpR": exp1,
        "t_stat": t_stat,
        "MCR%": mcr,
        "MaxDD_R": max_dd,
        "MaxStagD": max_stag,
        "Eras>1": f"{eras_pos}/4",
        "E1": era_pfs["E1"],
        "E2": era_pfs["E2"],
        "E3": era_pfs["E3"],
        "E4": era_pfs["E4"],
        "eras_pos": eras_pos,
    }
    return res, mo


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []

    def log(msg: str = ""):
        lines.append(msg)
        print(msg)

    # ------------------------------------------------------------------
    # 1. Load & Clean Raw Data
    # ------------------------------------------------------------------
    df_all = pd.read_csv(DATA_PATH, sep=";")
    df_all["dt_srv"] = pd.to_datetime(df_all["Date"], format="%Y.%m.%d %H:%M")
    df_all = df_all.sort_values("dt_srv").drop_duplicates(subset=["dt_srv"]).reset_index(drop=True)
    nans = int(df_all[["Open", "High", "Low", "Close", "Volume"]].isna().sum().sum())
    bad_hl = int(((df_all["High"] < df_all[["Open", "Close"]].max(axis=1)) | (df_all["Low"] > df_all[["Open", "Close"]].min(axis=1))).sum())

    # Convert Server Time (America/New_York + 7h) -> UTC
    ny_wall = df_all["dt_srv"] - pd.Timedelta(hours=7)
    df_all["dt_utc"] = (
        ny_wall.dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )

    is_mask = df_all["dt_srv"] < pd.Timestamp("2020-01-01")
    df_is = df_all[is_mask].copy().reset_index(drop=True)
    oos_count = int((~is_mask).sum())

    log("==========================================================================")
    log("21-YEAR GOLD EDGE ATLAS — STRICT IN-SAMPLE DISCOVERY (2004-06-11 -> 2019-12-31)")
    log("==========================================================================")
    log(f"Source        : {DATA_PATH}")
    log(f"Total rows    : {len(df_all):,} | NaNs={nans}, BadOHLC={bad_hl}")
    log(f"In-Sample (IS): {len(df_is):,} rows | {df_is['dt_srv'].min()} -> {df_is['dt_srv'].max()} | Price ${df_is['Close'].min():.2f} -> ${df_is['Close'].max():.2f}")
    log(f"Out-of-Sample : {oos_count:,} rows (2020-01-01 -> {df_all['dt_srv'].max()}) [SEALED — NOT READ FOR P&L]")
    years_span = (df_is["dt_srv"].max() - df_is["dt_srv"].min()).total_seconds() / (365.25 * 86400.0)

    # ------------------------------------------------------------------
    # PART 0: Timezone / DST & Session Audit (Volatility/Volume Only)
    # ------------------------------------------------------------------
    log("\n--- PART 0: TIMEZONE & ROLLOVER AUDIT (Volatility/Volume Only, Across Full Span) ---")
    for yr in [2005, 2010, 2015, 2019, 2021, 2024]:
        for mo, mname in [(1, "Jan"), (7, "Jul")]:
            sub = df_all[(df_all["dt_srv"].dt.year == yr) & (df_all["dt_srv"].dt.month == mo)]
            rng = sub["High"] - sub["Low"]
            srv_hr_rng = rng.groupby(sub["dt_srv"].dt.hour).median()
            utc_hr_rng = rng.groupby(sub["dt_utc"].dt.hour).median()
            mon_s = sub[sub["dt_srv"].dt.dayofweek == 0]["dt_srv"].dt.strftime("%H:%M").min()
            log(
                f"  {yr} {mname}: srv_mon_start={mon_s} | srv_peak_H{int(srv_hr_rng.idxmax()):02d} ({srv_hr_rng.max():.2f}) "
                f"-> utc_peak_H{int(utc_hr_rng.idxmax()):02d} ({utc_hr_rng.max():.2f})"
            )
    log("  -> Confirmed: Raw server time is NY Close + 7h (UTC+2 winter / UTC+3 US DST summer); rollover gap 00:00-00:45 Server = 17:00-18:00 NY.")

    # ------------------------------------------------------------------
    # Resample strictly on IS M15 -> H1 (UTC), H4 (UTC), D1 (NY Close day)
    # ------------------------------------------------------------------
    m15_utc = df_is.set_index("dt_utc")
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}

    h1 = m15_utc.resample("1h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h1["atr14"] = compute_atr(h1, 14)

    h4 = m15_utc.resample("4h", label="left", closed="left").agg(agg).dropna(subset=["Open"]).reset_index()
    h4["atr14"] = compute_atr(h4, 14)

    # D1 aligned to NY-Close day (dt_srv calendar date: 01:00..23:45 Server)
    df_is["srv_date"] = df_is["dt_srv"].dt.normalize()
    d1 = df_is.groupby("srv_date", as_index=False).agg(agg).rename(columns={"srv_date": "dt_d1"})
    d1["atr14"] = compute_atr(d1, 14)

    log(f"\nIS Resampled Bars: M15={len(df_is):,}, H1={len(h1):,}, H4={len(h4):,}, D1={len(d1):,}")

    # ------------------------------------------------------------------
    # PART A: Calendar, Session & Autocorrelation Statistical Profiles (IS)
    # ------------------------------------------------------------------
    log("\n--- PART A1: HOUR-OF-DAY DRIFT (H1 UTC, IS 2004-2019) ---")
    h1["ret_bps"] = 10000.0 * (h1["Close"] / h1["Open"] - 1.0)
    h1["utc_hr"] = h1["dt_utc"].dt.hour
    h1["era"] = h1["dt_utc"].map(assign_era)
    log(f"  {'UTC_Hr':>6s} {'n':>6s} {'Mean_bps':>9s} {'Std_bps':>8s} {'t_stat':>7s} {'PosEras':>8s} {'E1/E2/E3/E4 (bps)':>28s}")
    for hr in range(24):
        g = h1[h1["utc_hr"] == hr]
        if len(g) < 50:
            continue
        mu = float(g["ret_bps"].mean())
        sd = float(g["ret_bps"].std(ddof=1))
        ts = mu / (sd / np.sqrt(len(g))) if sd > 0 else 0.0
        em = [float(g[g["era"] == eid]["ret_bps"].mean()) for eid, _, _, _ in ERAS]
        pos_e = sum(1 for v in em if v > 0)
        e_str = "/".join(f"{v:+5.1f}" for v in em)
        flag = " *" if abs(ts) >= 2.0 and pos_e in (0, 4) else ""
        log(f"  H{hr:02d}    {len(g):6d} {mu:+9.2f} {sd:8.1f} {ts:+7.2f} {pos_e:5d}/4  {e_str}{flag}")

    log("\n--- PART A2: DAY-OF-WEEK DRIFT (D1 NY-Close, IS 2004-2019) ---")
    d1["ret_bps"] = 10000.0 * (d1["Close"] / d1["Open"] - 1.0)
    d1["dow"] = d1["dt_d1"].dt.dayofweek
    d1["era"] = d1["dt_d1"].map(assign_era)
    dow_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri"}
    for dow in range(5):
        g = d1[d1["dow"] == dow]
        mu = float(g["ret_bps"].mean())
        sd = float(g["ret_bps"].std(ddof=1))
        ts = mu / (sd / np.sqrt(len(g)))
        em = [float(g[g["era"] == eid]["ret_bps"].mean()) for eid, _, _, _ in ERAS]
        pos_e = sum(1 for v in em if v > 0)
        log(f"  {dow_names[dow]}: n={len(g):4d}, mean={mu:+6.2f} bps, t={ts:+5.2f}, PosEras={pos_e}/4 | {'/'.join(f'{v:+.1f}' for v in em)}")

    log("\n--- PART A3: TURN-OF-MONTH EFFECT (D1, Last 2 + First 3 Trading Days vs Rest) ---")
    d1["ym"] = d1["dt_d1"].dt.to_period("M")
    d1["td_fwd"] = d1.groupby("ym").cumcount() + 1
    d1["td_rev"] = d1.groupby("ym").cumcount(ascending=False)
    d1["is_tom"] = (d1["td_fwd"] <= 3) | (d1["td_rev"] <= 1)
    for tag, sub in [("Turn-of-Month", d1[d1["is_tom"]]), ("Rest of Month", d1[~d1["is_tom"]])]:
        mu = float(sub["ret_bps"].mean())
        sd = float(sub["ret_bps"].std(ddof=1))
        ts = mu / (sd / np.sqrt(len(sub)))
        em = [float(sub[sub["era"] == eid]["ret_bps"].mean()) for eid, _, _, _ in ERAS]
        pos_e = sum(1 for v in em if v > 0)
        log(f"  {tag:14s}: n={len(sub):4d}, mean={mu:+6.2f} bps, t={ts:+5.2f}, PosEras={pos_e}/4 | {'/'.join(f'{v:+.1f}' for v in em)}")

    log("\n--- PART A4: RETURN AUTOCORRELATION corr(r_t, r_{{t-k}}) (IS 2004-2019) ---")
    for tf_name, tf_df, dt_col in [("M15", df_is, "dt_utc"), ("H1", h1, "dt_utc"), ("H4", h4, "dt_utc"), ("D1", d1, "dt_d1")]:
        lr = np.log(tf_df["Close"] / tf_df["Close"].shift(1))
        era_s = tf_df[dt_col].map(assign_era)
        lag_strs = []
        for k in [1, 2, 4, 8, 12]:
            c_all = float(lr.corr(lr.shift(k)))
            pos_e = sum(
                1
                for eid, _, _, _ in ERAS
                if lr[era_s == eid].corr(lr.shift(k)[era_s == eid]) > 0
            )
            lag_strs.append(f"k={k}:{c_all:+.4f}({pos_e}/4)")
        e1_4 = [f"{eid}:{lr[era_s == eid].corr(lr.shift(1)[era_s == eid]):+.4f}" for eid, _, _, _ in ERAS]
        log(f"  {tf_name:3s} | " + " | ".join(lag_strs))
        log(f"      Lag-1 by Era: {' | '.join(e1_4)}")

    # ------------------------------------------------------------------
    # PART B: 14 Canonical Un-Tuned Rule-Based Strategies (IS 2004-2019)
    # ------------------------------------------------------------------
    results = []
    monthly_curves = {}

    def run_and_store(name, times_ns, o, h, l, c, atr, sig, **kwargs):
        tdf = simulate_trades_numpy(times_ns, o, h, l, c, atr, sig, **kwargs)
        res, mo = summarize_strategy(name, tdf, years_span)
        results.append(res)
        if res["n"] >= 100:
            monthly_curves[name] = mo

    # Pre-extract numpy arrays for H1, H4, D1
    h1_t = h1["dt_utc"].astype("int64").to_numpy()
    h1_o, h1_h, h1_l, h1_c, h1_a = [h1[x].to_numpy() for x in ["Open", "High", "Low", "Close", "atr14"]]

    h4_t = h4["dt_utc"].astype("int64").to_numpy()
    h4_o, h4_h, h4_l, h4_c, h4_a = [h4[x].to_numpy() for x in ["Open", "High", "Low", "Close", "atr14"]]

    d1_t = d1["dt_d1"].astype("int64").to_numpy()
    d1_o, d1_h, d1_l, d1_c, d1_a = [d1[x].to_numpy() for x in ["Open", "High", "Low", "Close", "atr14"]]

    # S01: Donchian(20) Breakout H1
    hi20_h1 = h1["High"].rolling(20).max().shift(1).to_numpy()
    lo20_h1 = h1["Low"].rolling(20).min().shift(1).to_numpy()
    sig01 = np.where(h1_c > hi20_h1, 1, np.where(h1_c < lo20_h1, -1, 0))
    run_and_store("S01_Donchian20_H1", h1_t, h1_o, h1_h, h1_l, h1_c, h1_a, sig01, sl_mult=1.5, tp_mult=3.0)

    # S02: Donchian(20) Breakout H4
    hi20_h4 = h4["High"].rolling(20).max().shift(1).to_numpy()
    lo20_h4 = h4["Low"].rolling(20).min().shift(1).to_numpy()
    sig02 = np.where(h4_c > hi20_h4, 1, np.where(h4_c < lo20_h4, -1, 0))
    run_and_store("S02_Donchian20_H4", h4_t, h4_o, h4_h, h4_l, h4_c, h4_a, sig02, sl_mult=2.0, tp_mult=4.0)

    # S03: Turtle Classic H4 (Entry Donchian20, Exit Donchian10, SL=2.5 ATR)
    hi10_h4 = h4["High"].rolling(10).max().shift(1).to_numpy()
    lo10_h4 = h4["Low"].rolling(10).min().shift(1).to_numpy()
    run_and_store(
        "S03_Turtle20_10_H4", h4_t, h4_o, h4_h, h4_l, h4_c, h4_a, sig02,
        sl_mult=2.5, tp_mult=None, exit_long_cond=(h4_c < lo10_h4), exit_short_cond=(h4_c > hi10_h4), max_hold_bars=300
    )

    # S04: RSI(2) Mean Reversion D1
    rsi2_d1 = wilder_rsi(d1["Close"], 2).to_numpy()
    sma50_d1 = d1["Close"].rolling(50).mean().to_numpy()
    sma5_d1 = d1["Close"].rolling(5).mean().to_numpy()
    sig04 = np.where((rsi2_d1 < 10.0) & (d1_c > sma50_d1), 1, np.where((rsi2_d1 > 90.0) & (d1_c < sma50_d1), -1, 0))
    run_and_store(
        "S04_RSI2_D1_MR", d1_t, d1_o, d1_h, d1_l, d1_c, d1_a, sig04,
        sl_mult=2.5, tp_mult=None, exit_long_cond=(d1_c > sma5_d1), exit_short_cond=(d1_c < sma5_d1), max_hold_bars=30
    )

    # S05: RSI(2) Mean Reversion H4
    rsi2_h4 = wilder_rsi(h4["Close"], 2).to_numpy()
    sma50_h4 = h4["Close"].rolling(50).mean().to_numpy()
    sma5_h4 = h4["Close"].rolling(5).mean().to_numpy()
    sig05 = np.where((rsi2_h4 < 10.0) & (h4_c > sma50_h4), 1, np.where((rsi2_h4 > 90.0) & (h4_c < sma50_h4), -1, 0))
    run_and_store(
        "S05_RSI2_H4_MR", h4_t, h4_o, h4_h, h4_l, h4_c, h4_a, sig05,
        sl_mult=2.0, tp_mult=None, exit_long_cond=(h4_c > sma5_h4), exit_short_cond=(h4_c < sma5_h4), max_hold_bars=40
    )

    # S06 & S07: Large-Candle Spike Fade vs Follow H1 (|C-O| > 2.5 * prev_ATR14)
    prev_atr_h1 = h1["atr14"].shift(1).to_numpy()
    body_h1 = h1_c - h1_o
    spike_up = body_h1 > (2.5 * prev_atr_h1)
    spike_dn = body_h1 < (-2.5 * prev_atr_h1)
    sig06 = np.where(spike_up, -1, np.where(spike_dn, 1, 0))
    sig07 = np.where(spike_up, 1, np.where(spike_dn, -1, 0))
    run_and_store("S06_SpikeFade_H1", h1_t, h1_o, h1_h, h1_l, h1_c, h1_a, sig06, sl_mult=1.5, tp_mult=1.0)
    run_and_store("S07_SpikeFollow_H1", h1_t, h1_o, h1_h, h1_l, h1_c, h1_a, sig07, sl_mult=1.5, tp_mult=2.5)

    # S08: Bollinger Chop Mean Reversion H1 (Eff20 < 0.30, exit at SMA20)
    sma20_h1 = h1["Close"].rolling(20).mean().to_numpy()
    std20_h1 = h1["Close"].rolling(20).std(ddof=0).to_numpy()
    abs_chg = h1["Close"].diff().abs().rolling(20).sum().to_numpy()
    eff20_h1 = np.abs(h1_c - h1["Close"].shift(20).to_numpy()) / np.where(abs_chg > 0, abs_chg, np.nan)
    sig08 = np.where(
        (eff20_h1 < 0.30) & (h1_c < sma20_h1 - 2.0 * std20_h1), 1,
        np.where((eff20_h1 < 0.30) & (h1_c > sma20_h1 + 2.0 * std20_h1), -1, 0)
    )
    run_and_store("S08_BB_ChopMR_H1", h1_t, h1_o, h1_h, h1_l, h1_c, h1_a, sig08, sl_mult=1.5, tp_price_arr=sma20_h1)

    # S09: Volatility Squeeze Breakout H1 (ATR5/ATR50 < 0.65 & break prev 6-bar)
    atr5_h1 = compute_atr(h1, 5).shift(1).to_numpy()
    atr50_h1 = compute_atr(h1, 50).shift(1).to_numpy()
    hi6_h1 = h1["High"].rolling(6).max().shift(1).to_numpy()
    lo6_h1 = h1["Low"].rolling(6).min().shift(1).to_numpy()
    sqz_h1 = (atr5_h1 / atr50_h1) < 0.65
    sig09 = np.where(sqz_h1 & (h1_c > hi6_h1), 1, np.where(sqz_h1 & (h1_c < lo6_h1), -1, 0))
    run_and_store("S09_Squeeze_H1_BO", h1_t, h1_o, h1_h, h1_l, h1_c, h1_a, sig09, sl_mult=1.5, tp_mult=2.5)

    # S10: Volatility Squeeze Breakout H4 (ATR5/ATR50 < 0.70 & break prev 6-bar)
    atr5_h4 = compute_atr(h4, 5).shift(1).to_numpy()
    atr50_h4 = compute_atr(h4, 50).shift(1).to_numpy()
    hi6_h4 = h4["High"].rolling(6).max().shift(1).to_numpy()
    lo6_h4 = h4["Low"].rolling(6).min().shift(1).to_numpy()
    sqz_h4 = (atr5_h4 / atr50_h4) < 0.70
    sig10 = np.where(sqz_h4 & (h4_c > hi6_h4), 1, np.where(sqz_h4 & (h4_c < lo6_h4), -1, 0))
    run_and_store("S10_Squeeze_H4_BO", h4_t, h4_o, h4_h, h4_l, h4_c, h4_a, sig10, sl_mult=2.0, tp_mult=3.5)

    # S11: Swing Liquidity Sweep Reversal H1 (wick breaks 12-bar H/L, close back inside)
    hi12_h1 = h1["High"].rolling(12).max().shift(1).to_numpy()
    lo12_h1 = h1["Low"].rolling(12).min().shift(1).to_numpy()
    sw_short = (h1_h > hi12_h1) & (h1_c < hi12_h1)
    sw_long = (h1_l < lo12_h1) & (h1_c > lo12_h1)
    sig11 = np.where(sw_long & ~sw_short, 1, np.where(sw_short & ~sw_long, -1, 0))
    run_and_store("S11_SweepFade_H1", h1_t, h1_o, h1_h, h1_l, h1_c, h1_a, sig11, sl_mult=1.5, tp_mult=2.0)

    # S12 & S13: Asian Range Breakout vs Fakeout Fade on M15 (UTC aligned)
    # Build H1 ATR lookup onto M15 without look-ahead (closed H1 bar prior to M15 bar)
    h1_atr_s = pd.Series(h1["atr14"].shift(1).to_numpy(), index=h1["dt_utc"])
    df_is["h1_atr_prev"] = df_is["dt_utc"].dt.floor("1h").map(h1_atr_s).ffill().to_numpy()
    df_is["utc_date"] = df_is["dt_utc"].dt.normalize()
    df_is["utc_min"] = df_is["dt_utc"].dt.hour * 60 + df_is["dt_utc"].dt.minute

    m_t = df_is["dt_utc"].astype("int64").to_numpy()
    m_o, m_h, m_l, m_c, m_h1a = [df_is[x].to_numpy() for x in ["Open", "High", "Low", "Close", "h1_atr_prev"]]
    m_min = df_is["utc_min"].to_numpy()
    m_day = df_is["utc_date"].to_numpy()

    # Pre-split day start/end indices
    day_changes = np.flatnonzero(m_day[1:] != m_day[:-1]) + 1
    starts = np.r_[0, day_changes]
    ends = np.r_[day_changes, len(m_day)]

    asia_bo_trades = []
    asia_fade_trades = []
    for ds, de in zip(starts, ends):
        if de - ds < 20:
            continue
        sub_min = m_min[ds:de]
        asia_mask = (sub_min >= 0) & (sub_min <= 405)  # 00:00..06:45 UTC
        if asia_mask.sum() < 8:
            continue
        a_hi = float(m_h[ds:de][asia_mask].max())
        a_lo = float(m_l[ds:de][asia_mask].min())
        a_rng = a_hi - a_lo
        a_mid = 0.5 * (a_hi + a_lo)

        # Anchor H1 ATR at 06:45
        ref_atr = float(m_h1a[ds:de][asia_mask][-1])
        if not np.isfinite(ref_atr) or a_rng <= 0.0 or a_rng < 0.1 * ref_atr:
            continue

        # Trigger window: 07:00 (420) .. 14:00 (840), exit cutoff 20:00 UTC (1200)
        trig_rel = np.flatnonzero((sub_min >= 420) & (sub_min <= 840))
        if len(trig_rel) == 0:
            continue

        def sim_day(mode: str):
            for rk in trig_rel:
                idx = ds + rk
                if idx + 1 >= de:
                    break
                # Stop before 20:00 UTC
                if m_min[idx + 1] >= 1200:
                    break
                ci, hi, li = float(m_c[idx]), float(m_h[idx]), float(m_l[idx])
                side = 0
                if mode == "BO":
                    if ci > a_hi:
                        side = 1
                    elif ci < a_lo:
                        side = -1
                else:
                    sh = (hi > a_hi) and (ci < a_hi)
                    lg = (li < a_lo) and (ci > a_lo)
                    if lg and not sh:
                        side = 1
                    elif sh and not lg:
                        side = -1
                if side == 0:
                    continue

                e_idx = idx + 1
                e_px = float(m_o[e_idx])
                if mode == "BO":
                    risk = max(a_rng, 1.0 * ref_atr)
                    sl_px = e_px - side * risk
                    tp_px = e_px + side * (1.5 * a_rng)
                else:
                    risk = 0.75 * a_rng
                    sl_px = e_px - side * risk
                    tp_px = a_mid
                    if (side == 1 and tp_px <= e_px) or (side == -1 and tp_px >= e_px):
                        continue

                ex_idx = e_idx
                ex_px = float(m_c[e_idx])
                for j in range(e_idx, de):
                    if m_min[j] >= 1200:
                        ex_idx, ex_px = j, float(m_o[j])
                        break
                    oj, hj, lj = float(m_o[j]), float(m_h[j]), float(m_l[j])
                    if (side == 1 and oj <= sl_px) or (side == -1 and oj >= sl_px):
                        ex_idx, ex_px = j, oj
                        break
                    if (side == 1 and lj <= sl_px) or (side == -1 and hj >= sl_px):
                        ex_idx, ex_px = j, sl_px
                        break
                    if (side == 1 and oj >= tp_px) or (side == -1 and oj <= tp_px):
                        ex_idx, ex_px = j, oj
                        break
                    if (side == 1 and hj >= tp_px) or (side == -1 and lj <= tp_px):
                        ex_idx, ex_px = j, tp_px
                        break
                    if j == de - 1:
                        ex_idx, ex_px = j, float(m_c[j])

                raw_pnl = side * (ex_px - e_px)
                raw_r = raw_pnl / risk
                c1 = (COST_BPS_1X * 1e-4 * e_px) / risk
                c2 = (COST_BPS_2X * 1e-4 * e_px) / risk
                return {
                    "entry_ns": int(m_t[e_idx]), "exit_ns": int(m_t[ex_idx]), "side": side,
                    "entry_px": e_px, "exit_px": ex_px, "risk": risk,
                    "r_raw": raw_r, "r_1x": raw_r - c1, "r_2x": raw_r - c2,
                    "bps_1x": 10000.0 * (raw_pnl / e_px) - COST_BPS_1X,
                }
            return None

        r_bo = sim_day("BO")
        if r_bo:
            asia_bo_trades.append(r_bo)
        r_fd = sim_day("FADE")
        if r_fd:
            asia_fade_trades.append(r_fd)

    for nm, lst in [("S12_AsiaBO_M15", asia_bo_trades), ("S13_AsiaFade_M15", asia_fade_trades)]:
        tdf = pd.DataFrame(lst)
        tdf["entry_dt"] = pd.to_datetime(tdf["entry_ns"])
        tdf["exit_dt"] = pd.to_datetime(tdf["exit_ns"])
        tdf["era"] = tdf["entry_dt"].map(assign_era)
        res, mo = summarize_strategy(nm, tdf, years_span)
        results.append(res)
        monthly_curves[nm] = mo

    # S14 & S14b: Timed Session Long Hold (scaled by closed D1 ATR14)
    # Map previous closed D1 ATR onto H1
    d1_atr_map = pd.Series(d1["atr14"].shift(1).to_numpy(), index=d1["dt_d1"])
    h1["d1_atr_prev"] = h1["dt_utc"].dt.normalize().map(d1_atr_map).ffill().to_numpy()
    h1_utc_hr = h1["dt_utc"].dt.hour.to_numpy()
    h1_d1a = h1["d1_atr_prev"].to_numpy()

    def run_session_hold(name: str, entry_open_hr: int, exit_open_hr: int):
        trades = []
        n_h1 = len(h1)
        i = 0
        while i < n_h1 - 2:
            if h1_utc_hr[i] == entry_open_hr and np.isfinite(h1_d1a[i]) and h1_d1a[i] > 0:
                # find exit_open_hr within next 16 bars
                ex_idx = None
                for j in range(i + 1, min(n_h1, i + 18)):
                    if h1_utc_hr[j] == exit_open_hr:
                        ex_idx = j
                        break
                if ex_idx is not None:
                    e_px = float(h1_o[i])
                    ex_px = float(h1_o[ex_idx])
                    risk = float(h1_d1a[i])
                    raw_pnl = ex_px - e_px
                    raw_r = raw_pnl / risk
                    c1 = (COST_BPS_1X * 1e-4 * e_px) / risk
                    c2 = (COST_BPS_2X * 1e-4 * e_px) / risk
                    trades.append({
                        "entry_ns": int(h1_t[i]), "exit_ns": int(h1_t[ex_idx]), "side": 1,
                        "entry_px": e_px, "exit_px": ex_px, "risk": risk,
                        "r_raw": raw_r, "r_1x": raw_r - c1, "r_2x": raw_r - c2,
                        "bps_1x": 10000.0 * (raw_pnl / e_px) - COST_BPS_1X,
                    })
                    i = ex_idx
                    continue
            i += 1
        tdf = pd.DataFrame(trades)
        tdf["entry_dt"] = pd.to_datetime(tdf["entry_ns"])
        tdf["exit_dt"] = pd.to_datetime(tdf["exit_ns"])
        tdf["era"] = tdf["entry_dt"].map(assign_era)
        res, mo = summarize_strategy(name, tdf, years_span)
        results.append(res)
        monthly_curves[name] = mo
        log(f"  [{name}] mean_bps_1x={tdf['bps_1x'].mean():+.2f} bps (n={len(tdf)})")

    log("\n--- PART B: 14+ CANONICAL RULE-BASED STRATEGY PROTOTYPES (IS 2004-2019, ZERO TUNING) ---")
    run_session_hold("S14_Overnight_21_07", 21, 7)
    run_session_hold("S14b_USSess_12_20", 12, 20)

    hdr = f"{'Strategy':20s} {'n':>5s} {'tr/y':>5s} {'WR1x%':>6s} {'PFraw':>6s} {'PF1x':>6s} {'PF2x':>6s} {'ExpR':>7s} {'t_st':>6s} {'MCR%':>5s} {'DD_R':>6s} {'StagD':>6s} {'Eras':>4s} {'E1/E2/E3/E4 (PF1x)':>26s}"
    log(hdr)
    log("-" * len(hdr))
    for r in sorted(results, key=lambda x: -x.get("PF_1x", 0)):
        if r["n"] == 0:
            continue
        es = "/".join(f"{r[k]:4.2f}" if np.isfinite(r[k]) else "  - " for k in ["E1", "E2", "E3", "E4"])
        log(
            f"{r['name']:20s} {r['n']:5d} {r['tr/yr']:5.0f} {r['WR1x%']:5.1f}% {r['PF_raw']:6.2f} {r['PF_1x']:6.2f} "
            f"{r['PF_2x']:6.2f} {r['ExpR']:+7.3f} {r['t_stat']:+6.2f} {r['MCR%']:4.0f}% {r['MaxDD_R']:6.1f} "
            f"{r['MaxStagD']:6.0f} {r['Eras>1']:>4s}  {es}"
        )

    # ------------------------------------------------------------------
    # PART C: Monthly R-Return Correlation Matrix (PF_1x >= 1.05 & n >= 200)
    # ------------------------------------------------------------------
    cands = [r["name"] for r in results if r["n"] >= 200 and r["PF_1x"] >= 1.05]
    log(f"\n--- PART C: MONTHLY R CORRELATION MATRIX (n>=200 & PF_1x>=1.05: {len(cands)} candidates) ---")
    if len(cands) >= 2:
        df_mo = pd.DataFrame({k: monthly_curves[k] for k in cands}).fillna(0.0)
        corr = df_mo.corr()
        short = {k: k.split("_")[0] for k in cands}
        corr_disp = corr.rename(index=short, columns=short)
        log(corr_disp.round(2).to_string())
        low_pairs = []
        for a_i in range(len(cands)):
            for b_i in range(a_i + 1, len(cands)):
                cval = corr.iloc[a_i, b_i]
                if cval < 0.25:
                    low_pairs.append((cands[a_i], cands[b_i], cval))
        log("  Low-corr pairs (<0.25): " + (", ".join(f"{a.split('_')[0]}-{b.split('_')[0]} ({v:+.2f})" for a, b, v in low_pairs) or "None"))

    # ------------------------------------------------------------------
    # PART D: Surviving Candidates Shortlist
    # ------------------------------------------------------------------
    survivors = [r for r in results if r["PF_1x"] >= 1.10 and r["PF_2x"] >= 1.02 and r["eras_pos"] >= 3]
    log(f"\n--- PART D: SURVIVING CANDIDATES SHORTLIST (PF_1x>=1.10, PF_2x>=1.02, Eras>=3/4) ---")
    if survivors:
        for r in sorted(survivors, key=lambda x: -x["t_stat"]):
            log(f"  PASS: {r['name']:20s} | n={r['n']} ({r['tr/yr']:.0f}/yr) | PF_1x={r['PF_1x']:.2f}, PF_2x={r['PF_2x']:.2f} | t={r['t_stat']:+.2f} | MCR={r['MCR%']:.0f}% | Eras={r['Eras>1']}")
    else:
        log("  No candidate met strict >=1.10/3-era threshold; check top PF>=1.05 in Part B.")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"\nSaved full IS report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
