#!/usr/bin/env python3
"""
Prepare UTC H1 parquet + strictly-closed previous D1 context from XAU_15m_data.csv.
Zero look-ahead: D1 close/ATR14 only becomes visible after its exact closing M15 bar finishes.
"""
import os
import pandas as pd
import numpy as np

DATA_PATH = "/root/Zerith-Selene/data/XAU_15m_data.csv"
OUT_PATH = "/root/gold_21yr_lab/ml_block10/xau_h1_2004_2026.parquet"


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


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df = pd.read_csv(DATA_PATH, sep=";")
    df["dt_srv"] = pd.to_datetime(df["Date"], format="%Y.%m.%d %H:%M")
    df = df.sort_values("dt_srv").drop_duplicates(subset=["dt_srv"]).reset_index(drop=True)

    nans = int(df[["Open", "High", "Low", "Close", "Volume"]].isna().sum().sum())
    assert nans == 0, f"Found {nans} NaNs"

    # Server = America/New_York + 7h -> UTC naive
    ny_wall = df["dt_srv"] - pd.Timedelta(hours=7)
    df["dt_utc"] = (
        ny_wall.dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    df["srv_date"] = df["dt_srv"].dt.normalize()

    # 1. Resample M15 -> H1 UTC
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    h1 = (
        df.set_index("dt_utc")
        .resample("1h", label="left", closed="left")
        .agg(agg)
        .dropna(subset=["Open"])
        .reset_index()
    )
    h1["h1_close_utc"] = h1["dt_utc"] + pd.Timedelta(hours=1)

    # 2. Build D1 NY-Close bars with exact closing timestamp (last M15 bar + 15m)
    d1 = df.groupby("srv_date", as_index=False).agg(
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
        last_utc=("dt_utc", "max"),
    )
    d1 = d1.sort_values("srv_date").reset_index(drop=True)
    d1["d1_close_utc"] = d1["last_utc"] + pd.Timedelta(minutes=15)
    d1["d1_prev_atr14"] = compute_atr(d1, 14)
    d1["d1_prev_close"] = d1["Close"]

    d1_ctx = d1[["d1_close_utc", "d1_prev_close", "d1_prev_atr14"]].sort_values("d1_close_utc")
    h1 = pd.merge_asof(
        h1.sort_values("h1_close_utc"),
        d1_ctx,
        left_on="h1_close_utc",
        right_on="d1_close_utc",
        direction="backward",
    ).drop(columns=["h1_close_utc", "d1_close_utc"])

    h1 = h1.sort_values("dt_utc").reset_index(drop=True)
    h1.to_parquet(OUT_PATH, index=False)
    sz_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    is_n = int((h1["dt_utc"] < pd.Timestamp("2020-01-01")).sum())
    oos_n = int((h1["dt_utc"] >= pd.Timestamp("2020-01-01")).sum())
    print(f"Saved {OUT_PATH} ({sz_mb:.2f} MB)")
    print(f"Rows: total={len(h1):,} | IS(<2020)={is_n:,} | OOS(>=2020)={oos_n:,}")
    print(f"UTC range: {h1['dt_utc'].min()} -> {h1['dt_utc'].max()}")
    print("Non-null D1 context:", int(h1["d1_prev_atr14"].notna().sum()))


if __name__ == "__main__":
    main()
