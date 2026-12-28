# Gold 21-Year Quant & ML Research Lab (`gold-21yr-lab`)

คลังวิจัยเชิงปริมาณและ Machine Learning บนข้อมูลทองคำ `XAUUSD M15` ระยะเวลายาว **21.6 ปี** (`2004-06-11 -> 2026-01-30`, `494,235` แท่ง, 0 NaN, 0 Bad OHLC) ภายใต้กติกา **Zero-Overfit (Strict IS 2004–2019 | OOS 2020–2026)** และสร้างเป็น **Display-Only Embedded-ONNX MT5 EA** (ฝัง ONNX bytecode ในตัว ไม่มี `#resource` ไม่มีไฟล์ภายนอก และไม่มีคำสั่งส่งออเดอร์)

---

## โครงสร้างโปรเจกต์

| โมดูล | คำอธิบาย | ไฟล์สำคัญ |
|---|---|---|
| **1. 21-Year Edge Atlas** | สแกน Session/Calendar Drift, Autocorrelation และกลยุทธ์ฐาน 15 ตัวบน IS `2004–2019` | [`edge_atlas.py`](edge_atlas.py), [`atlas_report_is_2004_2019.txt`](atlas_report_is_2004_2019.txt) |
| **2. ML Block-10 Forecaster (`H1`)** | ทำนายทิศทาง + ช่วงความเชื่อมั่น `[q10..q90]` แบบล็อกกรอบทีละ **10 แท่ง H1 ไม่ทับซ้อน** | [`ml_block10/Gold_Block10_ML_Radar.mq5`](ml_block10/Gold_Block10_ML_Radar.mq5), [`ml_block10/block10_report.txt`](ml_block10/block10_report.txt) |
| **3. ML Next ZigZag v1 (`M15`)** | ทำนายจุดกลับตัวถัดไป 2 ขา (`P_next -> P_next2`), ความน่าจะเป็นกลับตัว (`OnConfirm` & `MidLeg`) และพัดจำลองเส้นทางอนาคต | [`ml_next_zigzag/Gold_NextZigZag_ML_Radar.mq5`](ml_next_zigzag/Gold_NextZigZag_ML_Radar.mq5), [`ml_next_zigzag/zz_report.txt`](ml_next_zigzag/zz_report.txt) |
| **4. ML Next ZigZag v2 (`M15`, Recommended)** | อัปเกรด 64 ฟีเจอร์ (Structure/Liquidity/H1-ZZ/Session Vol Clock) + Two-Stage Hurdle + **Bimodal Two-Branch Correlated Fan** + `70% LGBM + 30% Logistic` Platt Blend | [`ml_next_zigzag_v2/Gold_NextZigZag_ML_Radar_v2.mq5`](ml_next_zigzag_v2/Gold_NextZigZag_ML_Radar_v2.mq5), [`ml_next_zigzag_v2/zz_v2_report.txt`](ml_next_zigzag_v2/zz_v2_report.txt) |

---

## กติกา Zero-Overfit & Timezone
- **In-Sample (IS):** `2004-06-11 -> 2019-12-31` (`353,315` แท่ง M15, ราคา `$381.30 -> $1,919.75`) ครอบคลุม 4 ยุคตลาด (`E1` Early Bull+GFC, `E2` QE Bull+2011 Peak, `E3` 2013–2015 Crash, `E4` 2016–2019 Sideways)
- **Out-of-Sample (OOS):** `2020-01-01 -> 2026-01-30` (`140,920` แท่ง M15, ราคาขึ้นไปถึง `$5,500+`) — ใช้ประเมินแบบไม่ปรับจูนพารามิเตอร์บน OOS และใช้ Feature แบบ **Scale-Invariant (หน่วย ATR / Ratio / Sine-Cosine)** เท่านั้น
- **Timezone:** ข้อมูลดิบเป็น Broker NY-Close + 7h (`UTC+2` ฤดูหนาว / `UTC+3` US DST ฤดูร้อน)

---

## 1. 21-Year Gold Edge Atlas (`IS 2004–2019`)
- **Session & Calendar Drifts (4/4 ยุค):**
  - ชั่วโมงบวก: `01:00 UTC (+0.75 bps)`, `02:00 UTC (+0.58 bps)`, **`05:00 UTC (+1.18 bps, t=+4.30)`**
  - ชั่วโมงลบ: `06:00 UTC (-0.68 bps)`, `09:00 UTC (-0.69 bps)`, `13:00 UTC (-1.15 bps)`
  - วันในสัปดาห์: จันทร์ **`-8.09 bps (0/4)`** vs ศุกร์ **`+14.22 bps (4/4)`**
- **Trend/Momentum รอด — Intraday Fade พังหมด (`0/4` ยุค):**
  - `S14_Overnight_21_07` (`PF_1x 1.34`), `S03_Turtle20_10_H4` (`PF_1x 1.27`), `S07_SpikeFollow_H1` (`PF_1x 1.13, 4/4`), `S01_Donchian20_H1` (`PF_1x 1.10, 4/4`) มี Monthly Correlation ระหว่างกันใกล้ `0.00`

---

## 2. ML Block-10 Non-Overlapping H1 Radar (`ml_block10/`)
- **แนวคิด:** ไม่คำนวณใหม่ทุกแท่ง แต่ล็อกคำทำนายไว้จนครบ **10 แท่ง H1** แล้วค่อยเริ่มกรอบใหม่ (ทดสอบครบทั้ง 10 Phase ที่ไม่ทับซ้อนกัน)
- **ผล OOS (`2020–2026`):**
  - `LGBM_S10` เมื่อคัดเฉพาะกรอบที่มั่นใจ `|P(Up) - 0.5| >= 0.08` (~411 บล็อก/เฟส) ได้ **`PF_1x = 1.34` (`PF_2x = 1.27`, ชนะ `10/10` เฟส)** เหนือ Baseline `AlwaysUp (1.09)`
  - ช่วงความเชื่อมั่น `[q10..q90]` Calibrated แม่นยำที่ **`78.4%`** บน OOS (`cross = 0%`), ขณะที่ค่าทำนายจุด `q50` มี MAE skill `-0.06%` (เน้นใช้บอก Directional Bias + Risk Band)
- **MT5 EA (Display-Only):** [`ml_block10/Gold_Block10_ML_Radar.mq5`](ml_block10/Gold_Block10_ML_Radar.mq5)
  - ฝัง 4 โมเดล LightGBM (`dir_margin, q10, q50, q90`, 35 Features) ใน `block10_bundle.onnx` (`642.5 KB`, max parity diff `<= 5.07e-6`)

---

## 3. ML Next ZigZag + Multi-Path Fan (`ml_next_zigzag/`)
- **แนวคิด:** ใช้ Causal `4.0-ATR` ZigZag บน `M15` (`18,225` Pivots) ร่วมกับ **41 Scale-Invariant Features** เพื่อทำนายโครงสร้างขาถัดไป 2 ขาล่วงหน้า (`P_next -> P_next2`) แบบไม่ Repaint (ล็อกผลตอนจบขาใหม่แต่ละครั้ง) พร้อมตัววัด `MidLeg P(Turned)` แบบ Real-time เมื่อราคาเริ่มย่อตัว `>= 30%` ของระยะกลับตัว
- **ผล OOS (`2020–2026`, Zero OOS Tuning):**
  - `OnConfirm P(Already Turned)`: **`AUC 0.7820`**, `Acc 86.00%`, `Brier 0.1090` (Baseline `0.1367`)
  - `OnConfirm P(Ext >= 2.0 ATR)`: **`AUC 0.6277`**, `Acc 59.15%`
  - `OnConfirm y_leg2_atr` (ขนาดขากลับตัวถัดไป): **`MAE 3.685` vs Base `4.172` (`Skill +11.67%` OOS, `+13.44%` IS-WF)**, `in50 = 50.5%`, `in80 = 80.5%`, `cross = 0.0%`
  - `OnConfirm y_ext_atr`: `Skill +3.68%` (`in80 = 81.5%`); `bars_p1`: `Skill +3.60%` (`in80 = 82.3%`); `bars_p2`: `Skill +0.88%`
  - `MidLeg P(Turned)` (`pullback >= 30%`): **`OOS AUC 0.6312`** vs `PullbackOnly 0.5921`
  - `50-Path Conditional Analog Fan`: `Leg2 Rev Skill +9.14% (in80=79.8%)`, `P_next2 Net Skill +4.80% (in80=78.5%)`
  - *ข้อจำกัดที่รายงานตรงไปตรงมา:* การเทรดออกด้วย ZigZag Confirm ถัดไปตรงๆ ยังไม่ชนะต้นทุน (`PF_1x = 0.86–0.97` เพราะมี Confirmation Lag 4 ATR) จึงออกแบบเป็น **Visual Structure/Projection Radar EA** สำหรับช่วยอ่านโครงสร้างตลาด
- **MT5 EA (Display-Only):** [`ml_next_zigzag/Gold_NextZigZag_ML_Radar.mq5`](ml_next_zigzag/Gold_NextZigZag_ML_Radar.mq5)
  - ฝัง **15 โมเดล LightGBM** (`conf_turn, conf_bigext, mid_turn` + `q25/q50/q75` ของ `ext, b1, leg2, b2`) ใน `zz_bundle.onnx` (`2.29 MB`, max parity diff `<= 1.49e-5` บน 1,500 แถว OOS)
  - วาด Past Causal ZigZag (สีทอง), 2-Leg ML Next ZigZag (`P_next -> P_next2`), กล่อง `q25..q75`, พัดจำลอง **35 เส้น** (Halton Quasi-Monte Carlo) และ HUD แสดงผล (แนะนำเปิด **Chart Shift** ใน MT5 เพื่อเห็นพื้นที่อนาคตด้านขวาชัดเจน)

![Sample ML Next ZigZag 2026 OOS](ml_next_zigzag/sample_next_zigzag_2026.png)

---

## 4. ML Next ZigZag v2 — 64F + Hurdle + Bimodal Correlated Fan (`ml_next_zigzag_v2/`)
- **การอัปเกรดหลักจาก v1 (คงกฎ Strictly Locked `OnConfirm` — Zero Mid-Leg Repainting):**
  1. **+12 ฟีเจอร์โครงสร้างราคา & Liquidity:** `PDH/PDL`, `5-Day W1 H/L`, `8h/24h H/L`, ระยะถึงสวิงเก่า (`px2, px4`), ตัวจับ Liquidity Sweep, Cluster ยอดสวิง, และไส้เทียนปฏิเสธราคา
  2. **+11 ฟีเจอร์ Multi-TF & Session Vol Clock:** `H1 4-ATR Causal ZigZag` (`m15_h1_aligned`), `H1 EMA200 / Ret24`, และตารางความผันผวนล่วงหน้า 2h/6h จาก IS `2004–2019` (`vol_accel_2h_6h` ขึ้นเป็นฟีเจอร์อันดับ 1 ของ `Ext-Only` ที่ `19.2%` Gain!)
  3. **Two-Stage Hurdle + Bimodal Two-Branch Correlated Fan:** แยกโมเดลขยายขา (`EXT-ONLY y_turned==0`) + เมทริกซ์ Gaussian Copula `4x4` (`ext↔b1 = +0.666`, `ext↔leg2 = +0.251`) แบ่งเส้นพัดเป็น 2 แขนงจริงตาม `P(Turn)` (สีทอง = กลับตัวทันที, สีฟ้า/แดง = วิ่งต่อแล้วค่อยกลับตัว)
  4. **Calibrated Blend (`70% LGBM + 30% Logistic` + IS-OOF Platt Calibration):** ฝังทั้ง 15 โมเดล ONNX (`zz_v2_bundle.onnx`, `3.07 MB`) + เวคเตอร์ Logistic 3 ตัวในไฟล์เดียว
- **เทียบผล OOS (`2020–2026`, `4,822` ขา, Zero OOS Tuning) — v2 vs v1:**
  - `y_ext_atr (EXT-ONLY y_turned==0)`: v1 `-0.83%` -> **v2 `+1.61%` Skill** (`+2.44%` jump!)
  - `Bimodal Correlated Fan (Leg1 Ext)`: Unimodal MAE `3.094 (in80=65.2%)` -> **Bimodal v2 MAE `2.947` (`in80=79.9%` เป๊ะ!)**
  - `Bimodal Correlated Fan (P_next2 Net)`: Unimodal MAE `4.784` -> **Bimodal v2 MAE `4.714`** (vs Base `4.960`)
  - `conf_bigext (P(Ext>=2ATR))`: v1 `AUC 0.6270` -> **v2 Blend `AUC 0.6322 (+0.0051)`, `Acc 59.87%`, `Brier 0.2346`**
  - `y_leg2_atr`: **`+11.72%` OOS Skill** (`in50=50.2%`); `Platt Calibration` ลด Brier Score ดีขึ้นครบ `3/3` ตัวชี้วัด
- **MT5 EA (Display-Only):** [`ml_next_zigzag_v2/Gold_NextZigZag_ML_Radar_v2.mq5`](ml_next_zigzag_v2/Gold_NextZigZag_ML_Radar_v2.mq5)

![Sample ML Next ZigZag v2 2026 OOS](ml_next_zigzag_v2/sample_next_zigzag_v2_2026.png)
