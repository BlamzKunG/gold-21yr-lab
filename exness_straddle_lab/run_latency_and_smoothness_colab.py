#!/usr/bin/env python3
"""
EXNESS REAL-TICK LATENCY STRESS TEST (0ms / 50ms / 150ms / 300ms / 500ms)
+ PURE SCALE-INVARIANT ML (dropping raw-$ m5_atr14) + SL/TRAIL SENSITIVITY
Runs directly on cached /content/exness_zips/ & /content/straddle_dataset_2020_2026.parquet!
"""
import gc
import io
import os
import time
import warnings
import zipfile
import joblib
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from numba import njit

warnings.filterwarnings("ignore")

ZIP_DIR = "/content/exness_zips"
CACHE_DS = "/content/straddle_dataset_2020_2026.parquet"
DIST_SPECS = [
    ("D0_Fix300", True,  3.00),
    ("D1_Fix200", True,  2.00),
    ("D2_0.6A",   False, 0.60),
    ("D3_1.0A",   False, 1.00),
    ("D4_1.5A",   False, 1.50),
    ("D5_2.2A",   False, 2.20),
]


def parse_month_ticks(zip_path: str):
    with zipfile.ZipFile(zip_path, "r") as z:
        raw_bytes = z.read(z.namelist()[0])
    df = pl.read_csv(
        io.BytesIO(raw_bytes),
        columns=["Timestamp", "Bid", "Ask"],
        schema_overrides={"Timestamp": pl.String, "Bid": pl.Float64, "Ask": pl.Float64},
    )
    ts_ms = df["Timestamp"].str.to_datetime(time_zone="UTC", strict=False).dt.epoch("ms").to_numpy()
    bid = df["Bid"].to_numpy()
    ask = df["Ask"].to_numpy()
    ok = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid) & (ts_ms > 0)
    return ts_ms[ok].astype(np.int64), bid[ok].astype(np.float64), ask[ok].astype(np.float64)


@njit
def find_tick_after_delay(ts_ms, start_i, delay_ms):
    """Return first tick index j >= start_i such that ts_ms[j] >= ts_ms[start_i] + delay_ms."""
    if delay_ms <= 0:
        return start_i
    n = len(ts_ms)
    target = ts_ms[start_i] + delay_ms
    j = start_i
    while j < n - 1 and ts_ms[j] < target:
        j += 1
    return j


@njit
def sim_straddle_with_latency(
    ts_ms, bid, ask, start_idx, dist_usd,
    sl_usd, be_trig_usd, be_lock_usd, trail_usd,
    expiry_ms, max_hold_ms, latency_ms, comm_oz
):
    """
    True Millisecond Real-Tick OCO Straddle simulator WITH server execution latency:
      - Trigger occurs when live tick touches BuyStop/SellStop -> actual fill occurs at ts + latency_ms!
      - SL/Trail breach at tick i -> actual exit fill occurs at ts + latency_ms!
      - Trailing SL update only takes effect AFTER latency_ms (so rapid snapbacks hit the OLD SL!).
    """
    n = len(ts_ms)
    if start_idx >= n - 2 or dist_usd < 0.40:
        return (0, 0.0, 0, 0)

    t0 = ts_ms[start_idx]
    t_exp = t0 + expiry_ms
    buy_trig = ask[start_idx] + dist_usd
    sell_trig = bid[start_idx] - dist_usd

    side = 0
    trig_i = -1
    for i in range(start_idx + 1, n):
        ti = ts_ms[i]
        if ti > t_exp:
            return (0, 0.0, 0, 0)
        bh = ask[i] >= buy_trig
        sh = bid[i] <= sell_trig
        if bh and sh:
            return (0, 0.0, 0, 0)
        if bh:
            side = 1
            trig_i = i
            break
        if sh:
            side = -1
            trig_i = i
            break

    if side == 0 or trig_i < 0:
        return (0, 0.0, 0, 0)

    # Apply real execution latency to entry fill!
    fill_i = find_tick_after_delay(ts_ms, trig_i, latency_ms)
    if fill_i >= n - 1:
        return (0, 0.0, 0, 0)

    entry_px = ask[fill_i] if side == 1 else bid[fill_i]
    entry_t = ts_ms[fill_i]
    t_cap = entry_t + max_hold_ms

    sl_px = entry_px - side * sl_usd
    pending_sl = sl_px
    pending_sl_ready_t = entry_t
    best_fav = bid[fill_i] if side == 1 else ask[fill_i]
    be_done = False

    exit_px = best_fav
    exit_t = entry_t

    for i in range(fill_i + 1, n):
        ti = ts_ms[i]
        # Activate pending SL modification once server ack latency has elapsed
        if ti >= pending_sl_ready_t:
            sl_px = pending_sl

        cur_exit = bid[i] if side == 1 else ask[i]

        # Check SL/Trail hit -> execute at ts + latency_ms!
        if (side == 1 and cur_exit <= sl_px) or (side == -1 and cur_exit >= sl_px):
            ex_i = find_tick_after_delay(ts_ms, i, latency_ms)
            exit_px = bid[ex_i] if side == 1 else ask[ex_i]
            exit_t = ts_ms[ex_i]
            break

        # Compute desired new trailing SL (applied after latency_ms!)
        new_sl = pending_sl
        if side == 1:
            if cur_exit > best_fav:
                best_fav = cur_exit
            if (not be_done) and (best_fav - entry_px >= be_trig_usd):
                be_done = True
                lvl = entry_px + be_lock_usd
                if lvl > new_sl:
                    new_sl = lvl
            if be_done:
                cand = best_fav - trail_usd
                if cand > new_sl:
                    new_sl = cand
            if new_sl > pending_sl + 1e-6:
                pending_sl = new_sl
                pending_sl_ready_t = ti + latency_ms
        else:
            if cur_exit < best_fav:
                best_fav = cur_exit
            if (not be_done) and (entry_px - best_fav >= be_trig_usd):
                be_done = True
                lvl = entry_px - be_lock_usd
                if lvl < new_sl:
                    new_sl = lvl
            if be_done:
                cand = best_fav + trail_usd
                if cand < new_sl:
                    new_sl = cand
            if new_sl < pending_sl - 1e-6:
                pending_sl = new_sl
                pending_sl_ready_t = ti + latency_ms

        if ti >= t_cap or i == n - 1:
            ex_i = find_tick_after_delay(ts_ms, i, latency_ms)
            exit_px = bid[ex_i] if side == 1 else ask[ex_i]
            exit_t = ts_ms[ex_i]
            break

    net_r = (side * (exit_px - entry_px) - comm_oz) / sl_usd
    return (side, net_r, entry_t, exit_t)


@njit
def replay_month_plan(
    ts_ms, bid, ask,
    plan_ts_ms, plan_dist_usd,
    sl_usd, be_trig, be_lock, trail_usd,
    latency_ms, comm_oz
):
    """Strictly sequential 1-pos-at-a-time real-tick replay of ML-selected checkpoints in one month."""
    M = len(plan_ts_ms)
    out_r = np.empty(M, dtype=np.float64)
    out_cnt = 0
    n = len(ts_ms)
    tick_ptr = 0
    busy_until = 0
    exp_ms = 5 * 60 * 1000
    hold_ms = 30 * 60 * 1000

    for m in range(M):
        t0 = plan_ts_ms[m]
        if t0 < busy_until:
            continue
        while tick_ptr < n and ts_ms[tick_ptr] < t0:
            tick_ptr += 1
        if tick_ptr >= n - 2:
            break
        # Require tick within 60s of checkpoint (not across weekend gap)
        if ts_ms[tick_ptr] - t0 > 60000:
            continue
        s, r, et, xt = sim_straddle_with_latency(
            ts_ms, bid, ask, tick_ptr, plan_dist_usd[m],
            sl_usd, be_trig, be_lock, trail_usd,
            exp_ms, hold_ms, latency_ms, comm_oz
        )
        if s != 0 and xt > 0:
            out_r[out_cnt] = r
            out_cnt += 1
            busy_until = xt
    return out_r[:out_cnt]


def summarize_month_results(m_dict):
    all_r = np.concatenate([v for v in m_dict.values() if len(v) > 0]) if any(len(v) > 0 for v in m_dict.values()) else np.zeros(0)
    if len(all_r) == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, "0/0", "0/0"
    usd = all_r * 100.0
    w = usd[usd > 0].sum()
    ls = -usd[usd <= 0].sum()
    pf = float(w / ls) if ls > 1e-9 else 9.99
    wr = 100.0 * float((usd > 0).mean())
    net = float(usd.sum())
    eq = 10000.0 + np.cumsum(usd)
    dd = float((np.maximum.accumulate(np.concatenate([[10000.0], eq]))[1:] - eq).max())
    romad = net / dd if dd > 1e-9 else 0.0
    p25 = sum(1 for (y, m), v in m_dict.items() if y == 2025 and len(v) > 0 and v.sum() > 0)
    t25 = sum(1 for (y, m), v in m_dict.items() if y == 2025 and len(v) > 0)
    p26 = sum(1 for (y, m), v in m_dict.items() if y == 2026 and len(v) > 0 and v.sum() > 0)
    t26 = sum(1 for (y, m), v in m_dict.items() if y == 2026 and len(v) > 0)
    return len(all_r), wr, pf, net, dd, romad, f"{p25}/{t25}", f"{p26}/{t26}"


def main():
    t0 = time.time()
    df = pd.read_parquet(CACHE_DS)
    m_orig = joblib.load("/content/exness_straddle_models.joblib")
    feats_all = m_orig["features"]
    # Pure scale-invariant features (DROP raw dollar m5_atr14!)
    feats_si = [f for f in feats_all if f != "m5_atr14"]

    is_all = df[df["year"] <= 2024].dropna(subset=feats_all).reset_index(drop=True)
    oos = df[df["year"] >= 2025].dropna(subset=feats_all).reset_index(drop=True)

    # Train Pure Scale-Invariant (49f) models strictly on IS 2020-2024
    print(f"Training Pure Scale-Invariant ({len(feats_si)}f, NO raw-$ m5_atr14) models on IS 2020-2024...", flush=True)
    X_is_si = is_all[feats_si].to_numpy(np.float32)
    X_oos_si = oos[feats_si].to_numpy(np.float32)
    X_oos_all = oos[feats_all].to_numpy(np.float32)

    si_models = {}
    oos_er_si = np.full((len(oos), len(DIST_SPECS)), -9.0)
    oos_er_orig = np.full((len(oos), len(DIST_SPECS)), -9.0)
    for k, (dname, _, _) in enumerate(DIST_SPECS):
        r1_c = f"r1_{dname}_trl"
        s_c = f"s_{dname}_trl"
        mtr = is_all[s_c].to_numpy() != 0
        y_r = np.clip(is_all.loc[mtr, r1_c].to_numpy(float), -3.0, 6.0)
        reg = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
        ).fit(X_is_si[mtr], y_r)
        si_models[dname] = reg
        oos_er_si[:, k] = reg.predict(X_oos_si)
        oos_er_orig[:, k] = m_orig["models"][f"{dname}_trl_reg"].predict(X_oos_all)

    # Prepare selection plans for OOS 2025-2026 (24 months)
    m5_atr_oos = oos["m5_atr14"].to_numpy(np.float64)
    ts_oos = oos["ts_ms"].to_numpy(np.int64)
    ym_oos = oos["ym"].to_numpy(np.int32)

    def make_plan(er_mat, cut, is_fix300=False):
        if is_fix300:
            ok = er_mat[:, 0] >= cut
            d_usd = np.full(len(oos), 3.00, dtype=np.float64)
        else:
            bk = np.argmax(er_mat, axis=1)
            be = er_mat[np.arange(len(oos)), bk]
            ok = be >= cut
            d_usd = np.empty(len(oos), dtype=np.float64)
            for i in range(len(oos)):
                k = bk[i]
                d_usd[i] = DIST_SPECS[k][2] if DIST_SPECS[k][1] else (DIST_SPECS[k][2] * m5_atr_oos[i])
        return ok, d_usd

    plans = {
        "Orig50f_Fix300_c0.10": make_plan(oos_er_orig, 0.10, True),
        "Orig50f_DynD*_c0.15":  make_plan(oos_er_orig, 0.15, False),
        "PureSI49_Fix300_c0.08":make_plan(oos_er_si,   0.08, True),
        "PureSI49_Fix300_c0.12":make_plan(oos_er_si,   0.12, True),
        "PureSI49_DynD*_c0.10": make_plan(oos_er_si,   0.10, False),
        "PureSI49_DynD*_c0.15": make_plan(oos_er_si,   0.15, False),
    }

    # Test matrix:
    # Part A: Latency sweep (0ms, 50ms, 150ms, 300ms, 500ms) on SL150/Trl60
    # Part B: SL/Trail configs at realistic 150ms live Exness latency!
    latencies = [0, 50, 150, 300, 500]
    exit_cfgs = [
        ("SL150_Trl60",  1.50, 0.60, 0.10, 0.60),
        ("SL100_Trl40",  1.00, 0.40, 0.08, 0.40),
        ("SL200_Trl80",  2.00, 0.80, 0.15, 0.80),
        ("SL200_Trl100", 2.00, 1.00, 0.15, 1.00),
    ]

    # Results storage: (plan_name, exit_name, lat_ms) -> {(y,m): r_arr}
    res_lat = {(pn, lat): {} for pn in plans for lat in latencies}
    res_ex = {(pn, en): {} for pn in plans for (en, _, _, _, _) in exit_cfgs}

    # Warm up numba
    _t = np.array([0, 1000, 2000], np.int64)
    _b = np.array([2000.0, 2000.1, 2000.2], np.float64)
    _ = replay_month_plan(_t, _b, _b + 0.1, np.array([0], np.int64), np.array([3.0]), 1.5, 0.6, 0.1, 0.6, 50, 0.07)

    # Stream through ALL 24 OOS months (2025-01 .. 2026-12) ONCE!
    oos_months = [(y, m) for y in (2025, 2026) for m in range(1, 13)]
    print("Streaming 24 sealed OOS months (2025-2026) with TRUE MILLISECOND LATENCY simulation...", flush=True)
    for idx, (y, m) in enumerate(oos_months):
        zp = os.path.join(ZIP_DIR, f"Exness_XAUUSD_Raw_Spread_{y:04d}_{m:02d}.zip")
        ts_m, bid_m, ask_m = parse_month_ticks(zp)
        ym_val = y * 100 + m
        m_mask = (ym_oos == ym_val)

        for pn, (ok_all, d_all) in plans.items():
            sel = m_mask & ok_all
            p_ts = ts_oos[sel]
            p_d = d_all[sel]
            # Part A: Latency sweep on SL150_Trl60 (comm=$7/lot = $0.07/oz)
            for lat in latencies:
                res_lat[(pn, lat)][(y, m)] = replay_month_plan(
                    ts_m, bid_m, ask_m, p_ts, p_d, 1.50, 0.60, 0.10, 0.60, lat, 0.07
                )
            # Part B: SL/Trail sweep at realistic 150ms server latency!
            for en, sl_u, bt_u, bl_u, tr_u in exit_cfgs:
                res_ex[(pn, en)][(y, m)] = replay_month_plan(
                    ts_m, bid_m, ask_m, p_ts, p_d, sl_u, bt_u, bl_u, tr_u, 150, 0.07
                )

        if (idx + 1) % 6 == 0:
            print(f"  Completed {idx+1:2d}/24 OOS months ({y}-{m:02d}) | elapsed={time.time()-t0:.1f}s", flush=True)
        del ts_m, bid_m, ask_m
        gc.collect()

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 116)
    log("EXNESS REAL-TICK EXECUTION LATENCY STRESS TEST (0ms -> 500ms) & PURE SCALE-INVARIANT ML AUDIT (OOS 2025-2026)")
    log("Exact Real Exness Raw Spread Bid/Ask Ticks + $7/lot Comm + Delayed Entry Fill, Delayed Trail Ack, Delayed SL Fill")
    log("=" * 116)

    log("\n--- PART A: TRUE EXECUTION LATENCY STRESS TEST (SL=150pts, Trail=60pts | OOS 2025-2026) ---")
    log(f"{'Model Plan':24s} | {'Lat':>5s} | {'N':>5s} {'WR%':>5s} | {'PF':>5s} | {'Net$':>8s} {'DD$':>7s} {'RoMaD':>6s} | {'MCR25':>6s} {'MCR26':>6s}")
    log("-" * 102)
    for pn in plans:
        for lat in latencies:
            n, wr, pf, net, dd, rom, m25, m26 = summarize_month_results(res_lat[(pn, lat)])
            log(f"{pn:24s} | {lat:3d}ms | {n:5d} {wr:5.1f} | {pf:5.2f} | {net:+8.0f} {dd:7.0f} {rom:6.2f} | {m25:>6s} {m26:>6s}")
        log("-" * 102)

    log("\n--- PART B: SL/TRAIL COMPARISON AT REALISTIC 150ms EXNESS LIVE LATENCY (OOS 2025-2026) ---")
    log(f"{'Model Plan':24s} | {'Exit Config':12s} | {'N':>5s} {'WR%':>5s} | {'PF':>5s} | {'Net$':>8s} {'DD$':>7s} {'RoMaD':>6s} | {'MCR25':>6s} {'MCR26':>6s}")
    log("-" * 110)
    for pn in ["Orig50f_Fix300_c0.10", "Orig50f_DynD*_c0.15", "PureSI49_Fix300_c0.12", "PureSI49_DynD*_c0.15"]:
        for en, _, _, _, _ in exit_cfgs:
            n, wr, pf, net, dd, rom, m25, m26 = summarize_month_results(res_ex[(pn, en)])
            log(f"{pn:24s} | {en:12s} | {n:5d} {wr:5.1f} | {pf:5.2f} | {net:+8.0f} {dd:7.0f} {rom:6.2f} | {m25:>6s} {m26:>6s}")
        log("-" * 110)

    # Print monthly breakdown of top 150ms winner!
    best_k = max(res_ex.keys(), key=lambda k: summarize_month_results(res_ex[k])[5] if summarize_month_results(res_ex[k])[0] >= 300 else -999)
    log(f"\n--- PART C: 24-MONTH BREAKDOWN OF TOP 150ms SURVIVOR: {best_k[0]} | {best_k[1]} (150ms Real Latency) ---")
    md = res_ex[best_k]
    for y in [2025, 2026]:
        parts = []
        tot_y = 0.0
        pos_m = 0
        for m in range(1, 13):
            v = md[(y, m)]
            pnl = float(v.sum() * 100.0) if len(v) > 0 else 0.0
            tot_y += pnl
            if pnl > 0:
                pos_m += 1
            parts.append(f"{m:02d}:{pnl:+5.0f}({len(v)}t)")
        log(f"  {y} ({pos_m:2d}/12m, ${tot_y:+7.0f}): " + " | ".join(parts))

    joblib.dump({"features_si": feats_si, "dist_specs": DIST_SPECS, "si_models": si_models}, "/content/exness_si_models.joblib", compress=3)
    log(f"\nCompleted Latency Stress Test + Pure SI Audit in {time.time()-t0:.1f}s")
    with open("/content/exness_latency_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
