# Equal-Lot 1v1 Dynamic Hedge & 21-Year Sovereign Quant Lab (`hedge_1v1_lab/`)

30-Round Autonomous Quantitative Research Campaign on **XAUUSD** (and zero-retune cross-asset **XAGUSD Silver**) validated across:
- **21 Full Years (`2004–2024`, 252 Months, All 5 Macro Eras):** GFC (`2004–09`), Bull Peak (`2010–12`), `-45%` Crash (`2013–15`), Dead Chop (`2016–19`), Modern Volatility (`2020–24`) with notional interest-rate swap & strict zero-lookahead higher-TF bar-close alignment.
- **`312,019,963` Official Exness XAUUSD Real Millisecond Ticks (`2020-01 -> 2026-12`, ALL 84 Months)** including **Sealed OOS (`2025–2026`)**, `2x HARSH + 300ms` latency, and **Apocalyptic Broker Torture (`2x + 2000ms + $5.00 Stop Slippage + 1:50 Leverage + Full Swap`)**.
- **`53,501,180` Official Exness XAGUSD (Silver) Real Ticks (`2025–2026`, Zero Retuning)** — `9/9 (100%)` systems profitable at BOTH `1x` and `2x HARSH+300ms`!

## Production MT5 Expert Advisor
- **File:** [`Gold_Sovereign_EqualLot_1v1_Hedge_EA.mq5`](Gold_Sovereign_EqualLot_1v1_Hedge_EA.mq5) (4 verified modes in one strict MQL5 file; zero external files, zero lookahead, works natively on `XAUUSD` & `XAGUSD`)
- **All 4 Sovereign Pillars Hold `100%` (`27/27`) 21-Year Parameter Plateaus:**
  - `E3_H1_KeltSlope` (`21Y RoM = 7.43`)
  - `E4_H1_SuperTrend` (`4.5x + EMA100`, `21Y RoM = 6.89`)
  - `H1B_VolSqz_Don20` (`ATR5/50 < 0.85 + Don20/10`, `27/27` at `1x` AND `27/27` at `2x HARSH`)
  - `H1D_TSMOM_ROC24` (`24h ROC >= 2.5*ATR`, `21Y RoM = 7.42`, `27/27` at `1x`)
  - `O5_D1_SuperTrend3.0` (`D1 3.0x + EMA100`, `r = +0.25` to H1 Duo, `27/27` at BOTH `1x` & `2x HARSH`)

## Grand Final Scorecard (21 Years `2004–2024` + `312M` Real Ticks `2020–2026` + `53.5M` Silver)

| Champion Architecture | 21-Yr Net (`1xSwap`) | **21-Yr RoMaD** | 21-Yr Green Yrs | **7-Yr `312M` Ticks (`1xSwap`)** | 7-Yr TickDD | 7-Yr Green Yrs | **Sealed OOS `25–26`** | **Zero-Retune Silver (`53.5M`)** |
|---|---:|---:|:---:|---:|---:|:---:|---:|---:|
| **`QUAD_B_RW`** (`E3+E4+H1D+D1`) | **`+$50,805`** | **`12.79`** | `17/21 (81%)` | **`+$22,945`** (`2x: +$18,686`) | `21.4%` | **`7/7 (100%)`** | **`+$9,470`** (`25=9/12, 26=7/12`) | **`+$5,762`** (`2x: +$3,481`) |
| **`QUAD_A_RW`** (`E3+E4+H1B+D1`) | **`+$46,136`** | `10.88` | **`19/21 (90.5%)`** | **`+$20,426`** (`2x: +$16,599`) | `22.1%` | `6/7` (`21:-$227`) | **`+$9,482`** (`25=9/12, 26=8/12`) | **`+$5,140`** (`2x: +$3,179`) |
| **`TRIO_H1_D1`** (`E3+E4+D1`) | **`+$40,135`** (`2x: 5/5`) | `11.69` | `17/21` (Min `-$842`) | **`+$17,428`** (**`2x: +$14,156, 7/7!`**) | `20.9%` | **`7/7 (100%)`** | **`+$7,704`** (`25=9/12, 26=7/12`) | **`+$5,436`** (`2x: +$3,800`) |
| **`FUSED_1v1_VolSq`** (`Pos<=2 1v1`) | **`+$20,991`** (`SwFr`) | **`7.02`** | `13/21` | **`+$14,358`** (`TORTURE: +$4,624!`) | **`16.6%`** | `6/7` | **`+$5,483`** (`25=8/12, 26=8/12`) | **`+$3,254`** (`DD 18.5%`) |
| **`FUSED_1v1_QUAD_A`** (`Pos<=2 1v1`) | **`+$21,614`** (`SwFr`) | `4.56` | `14/21` | **`+$14,725`** (`SwFr`) | **`16.5%`** | `6/7` | **`+$5,439`** | **`+$4,661` (`RoM 2.10, PF 1.99!`)** |

![Round 30 Grand 312M Real-Tick & XAGUSD Silver Verification](hedge_1v1_r30_312m_sovereign.png)

## Full Research Log & Reproducibility
- Complete 30-Round scientific audit (including all falsified hypotheses: Balance Illusion `H1`, Counter-Trend Fading, `LightGBM AUC=0.5067`, `E2_H4_SqzTP` 21-yr drag, ungated `N2_ORB` 21-yr bleed, `4P_INDEP_SMART1v1` diurnal churn): [`RESEARCH_LOG.md`](RESEARCH_LOG.md)
- Final Round 30 Report: [`hedge_1v1_r30_report.txt`](hedge_1v1_r30_report.txt) | Round 29 21-Year Forensics: [`hedge_1v1_r29_local21y_report.txt`](hedge_1v1_r29_local21y_report.txt)
