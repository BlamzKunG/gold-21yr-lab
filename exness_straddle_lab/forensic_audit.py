import joblib, numpy as np, pandas as pd

df = pd.read_parquet('/content/straddle_dataset_2020_2026.parquet')
m = joblib.load('/content/exness_straddle_models.joblib')
feats = m['features']
oos = df[df['year'] >= 2025].dropna(subset=feats).reset_index(drop=True)
X = oos[feats].to_numpy(np.float32)

for lbl, ex_tag, cut, is_dyn in [
    ('ML-Gate Fix300 (SL150/Trl60, >=0.10)', 'trl', 0.10, False),
    ('ML-DynDist D*  (SL150/Trl60, >=0.15)', 'trl', 0.15, True),
    ('ML-DynDist D*  (DynFastTrl,  >=0.15)', 'fix', 0.15, True),
    ('ML-Gate Fix300 (DynFastTrl,  >=0.10)', 'fix', 0.10, False),
]:
    if not is_dyn:
        er = m['models'][f'D0_Fix300_{ex_tag}_reg'].predict(X)
        r1 = oos[f'r1_D0_Fix300_{ex_tag}'].to_numpy()
        r2 = oos[f'r2_D0_Fix300_{ex_tag}'].to_numpy()
        ex = oos[f'ex_D0_Fix300_{ex_tag}'].to_numpy()
    else:
        mats = [m['models'][f'{d[0]}_{ex_tag}_reg'].predict(X) for d in m['dist_specs']]
        em = np.column_stack(mats)
        bk = np.argmax(em, axis=1)
        er = em[np.arange(len(oos)), bk]
        r1 = np.column_stack([oos[f'r1_{d[0]}_{ex_tag}'].to_numpy() for d in m['dist_specs']])[np.arange(len(oos)), bk]
        r2 = np.column_stack([oos[f'r2_{d[0]}_{ex_tag}'].to_numpy() for d in m['dist_specs']])[np.arange(len(oos)), bk]
        ex = np.column_stack([oos[f'ex_{d[0]}_{ex_tag}'].to_numpy() for d in m['dist_specs']])[np.arange(len(oos)), bk]
    ts = oos['ts_ms'].to_numpy()
    busy = 0
    rows = []
    for i in range(len(oos)):
        if er[i] < cut or ts[i] < busy or ex[i] <= 0:
            continue
        rows.append((ts[i], float(r1[i]), float(r2[i]), float(oos['m5_atr14'].iloc[i]), float(oos['sp_over_atr'].iloc[i]), float(oos['sp_max_15m_atr'].iloc[i])))
        busy = int(ex[i])
    tdf = pd.DataFrame(rows, columns=['ts','r1','r2','m5_atr','sp_atr','spmax_atr'])
    tdf['dt'] = pd.to_datetime(tdf['ts'], unit='ms', utc=True)
    tdf['ym'] = tdf['dt'].dt.to_period('M')
    print(f'\n=== FORENSIC AUDIT: {lbl} (N={len(tdf)}) ===')
    print(f'  R1 quantiles: min={tdf.r1.min():.2f}, p10={tdf.r1.quantile(0.1):.2f}, med={tdf.r1.median():.2f}, p90={tdf.r1.quantile(0.9):.2f}, p99={tdf.r1.quantile(0.99):.2f}, max={tdf.r1.max():.2f}')
    print(f'  Mean win R={tdf.loc[tdf.r1>0,"r1"].mean():.3f} | Mean loss R={tdf.loc[tdf.r1<=0,"r1"].mean():.3f}')
    print(f'  Mean m5_atr=${tdf.m5_atr.mean():.2f} (OOS med=${oos.m5_atr14.median():.2f}) | sp_over_atr={tdf.sp_atr.mean():.4f} (OOS med={oos.sp_over_atr.median():.4f})')
    cap_r1 = np.clip(tdf.r1.to_numpy(), -5.0, 3.0)
    pf_cap = cap_r1[cap_r1>0].sum() / max(1e-9, -cap_r1[cap_r1<=0].sum())
    cap_r2 = np.clip(tdf.r2.to_numpy(), -5.0, 3.0)
    pf_cap2 = cap_r2[cap_r2>0].sum() / max(1e-9, -cap_r2[cap_r2<=0].sum())
    print(f'  CAPPED-R (max +3R): PF_1x={pf_cap:.2f} | PF_2x={pf_cap2:.2f} | Net_cap1x=${cap_r1.sum()*100:+,.0f}')
    mp = tdf.groupby('ym')['r1'].sum() * 100.0
    mc = tdf.groupby('ym')['r1'].count()
    for y in [2025, 2026]:
        my = mp[mp.index.year == y]
        cy = mc[mc.index.year == y]
        print(f'  {y} ({(my>0).sum():2d}/{len(my):2d}m, ${my.sum():+7.0f}): ' + ' | '.join(f'{str(k)[5:]}:{v:+5.0f}({int(cy[k])}t)' for k,v in my.items()))
