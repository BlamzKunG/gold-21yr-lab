#!/usr/bin/env python3
"""
Generate self-contained, display-only MT5 EA `Gold_NextZigZag_ML_Radar_v2.mq5`
with:
  - Embedded 15-model ONNX bytecode (64 features -> 15 outputs, zero #resource, zero trading)
  - Folded 3x Logistic Regression + IS-OOF Platt Calibration (exact 70% LGBM + 30% LR + Platt blend)
  - Causal M15 + H1 4.0-ATR ZigZag, Structure/Liquidity/Sweep features, IS 24h Session Volatility Clock
  - Two-Stage Hurdle Regime Separation + Bimodal Two-Branch Gaussian-Copula Correlated Fan
  - Strictly Locked OnConfirm (zero mid-leg repainting) + Strategy Tester Visual Mode SafeCopyRates
"""
import json
import os

DIR = "/root/gold_21yr_lab/ml_next_zigzag_v2"
ONNX_PATH = os.path.join(DIR, "zz_v2_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "zz_v2_onnx_embed.json")
OUT_LOCAL = os.path.join(DIR, "Gold_NextZigZag_ML_Radar_v2.mq5")
OUT_EA = "/storage/emulated/0/Download/EA/Gold_NextZigZag_ML_Radar_v2.mq5"


def format_bytes_array(raw_bytes: bytes, per_line: int = 128) -> str:
    lines = [f"const uchar gZzV2OnnxBytes[{len(raw_bytes)}] =", "{"]
    n = len(raw_bytes)
    for off in range(0, n, per_line):
        chunk = ",".join(str(b) for b in raw_bytes[off : off + per_line])
        comma = "," if off + per_line < n else ""
        lines.append(f"   {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def fmt_double_arr(vals, per_line=8):
    rows = []
    for off in range(0, len(vals), per_line):
        chunk = ", ".join(f"{v:.9g}" for v in vals[off : off + per_line])
        comma = "," if off + per_line < len(vals) else ""
        rows.append(f"   {chunk}{comma}")
    return "\n".join(rows)


def main():
    with open(ONNX_PATH, "rb") as f:
        raw_bytes = f.read()
    with open(EMBED_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert len(raw_bytes) == meta["n_bytes"]
    assert meta["n_features"] == 64 and meta["n_outputs"] == 15

    bytes_block = format_bytes_array(raw_bytes, per_line=128)
    probe_x_str = ",".join(f"(float){v:.9g}" for v in meta["probe_x"])
    probe_y_str = ",".join(f"{v:.9g}" for v in meta["probe_y"])

    lr = meta["lr_blend"]
    priors = meta["priors"]
    vol_lut_str = fmt_double_arr(priors["session_vol_lut_24h"], per_line=6)
    chol = priors["ext_branch_chol_4x4"]
    chol_flat = [chol[r][c] for r in range(4) for c in range(4)]
    chol_str = fmt_double_arr(chol_flat, per_line=4)
    rho_turn = float(priors["turn_branch_corr_leg2_b2"])

    w_ct = fmt_double_arr(lr["conf_turn"]["w"], per_line=8)
    w_cb = fmt_double_arr(lr["conf_bigext"]["w"], per_line=8)
    w_mt = fmt_double_arr(lr["mid_turn"]["w"], per_line=8)

    mq5_head = f'''//+------------------------------------------------------------------+
//|                                  Gold_NextZigZag_ML_Radar_v2.mq5 |
//|   ML Next ZigZag v2: 64F + Hurdle + Bimodal Correlated Fan       |
//|   Strictly Locked OnConfirm | Display-Only Embedded ONNX         |
//+------------------------------------------------------------------+
#property copyright "Gold 21Yr Lab"
#property version   "2.00"
#property strict
#property description "Gold M15 ML Next ZigZag v2 (64 Causal Features + Hurdle + Bimodal Two-Branch Correlated Fan)"
#property description "70% LGBM + 30% Logistic + IS Platt Calibration | Strictly Locked per Confirmed Leg."

//--- User Inputs
input double           InpZzAtrMult       = 4.0;               // Causal ZigZag Threshold (x ATR14)
input int              InpHistoryPivots   = 12;                // Past Confirmed ZigZag Legs Drawn
input int              InpFanPaths        = 20;                // Total Bimodal Fan Paths (0 = Off)
input bool             InpShowFan         = true;              // Draw Bimodal Two-Branch Correlated Fan
input bool             InpShowTurnBranch  = true;              // Show Branch-A (Immediate Turn) Median if P(Turn)>=25%
input bool             InpShowTargetBoxes = true;              // Draw q25..q75 Target Boxes (Branch-B)
input bool             InpFillTargetBoxes = true;              // Fill Target Boxes (Dark Muted Tint)
input bool             InpShowPastZigZag  = true;              // Draw Confirmed Causal Past ZigZag
input int              InpWinterUtcOffset = 2;                 // Broker UTC Offset in US Winter (EST = +2)
input bool             InpAutoUsDst       = true;              // Auto +1h During US DST
input bool             InpShowHud         = true;              // Show HUD Dashboard
input ENUM_BASE_CORNER InpHudCorner       = CORNER_LEFT_UPPER; // HUD Corner Position
input int              InpHudFontSize     = 9;                 // HUD Font Size
input color            InpColPastZz       = clrGold;           // Past Confirmed ZigZag Line Color
input color            InpColLiveLeg      = clrKhaki;          // Current Developing Leg Color
input color            InpColProjUp       = clrDeepSkyBlue;    // Branch-B Extending Projection (UP Leg)
input color            InpColProjDn       = clrTomato;         // Branch-B Extending Projection (DN Leg)
input color            InpColTurnBranch   = clrGold;           // Branch-A Immediate Turn Color
input color            InpColTurnFan      = C'135,98,28';      // Branch-A Immediate Turn Fan Color
input color            InpColBoxUp        = C'14,38,56';       // Target Box Tint (UP Leg, Dark Muted)
input color            InpColBoxDn        = C'52,20,14';       // Target Box Tint (DN Leg, Dark Muted)
input color            InpColFanUp        = C'38,76,108';      // Branch-B Fan Color (UP Leg)
input color            InpColFanDn        = C'118,52,32';      // Branch-B Fan Color (DN Leg)
input color            InpColLabelTxt     = clrWhite;          // Target Label Text Color

//--- Embedded 15-Model ONNX Bundle (64 Features -> 15 Outputs)
//--- sha256: {meta["sha256"]}
{bytes_block}

//--- Strict-IS (2004-2019) Session Volatility Clock LUT (24 UTC Hours)
const double gSessionVolLut[24] =
{{
{vol_lut_str}
}};

//--- Strict-IS Gaussian Copula Cholesky 4x4 (ext, b1, leg2, b2) & 2x2 Turn-Branch rho
const double gCholExt[16] =
{{
{chol_str}
}};
const double gRhoTurn = {rho_turn:.9g};

//--- Folded StandardScaler+LogisticRegression Weights & IS-OOF Platt Calibration (70% LGBM + 30% LR)
const double gLrW_ConfTurn[64] =
{{
{w_ct}
}};
const double gLrB_ConfTurn = {lr["conf_turn"]["b"]:.9g};
const double gPlattA_ConfTurn = {lr["conf_turn"]["platt_a"]:.9g};
const double gPlattB_ConfTurn = {lr["conf_turn"]["platt_b"]:.9g};

const double gLrW_ConfBigExt[64] =
{{
{w_cb}
}};
const double gLrB_ConfBigExt = {lr["conf_bigext"]["b"]:.9g};
const double gPlattA_ConfBigExt = {lr["conf_bigext"]["platt_a"]:.9g};
const double gPlattB_ConfBigExt = {lr["conf_bigext"]["platt_b"]:.9g};

const double gLrW_MidTurn[64] =
{{
{w_mt}
}};
const double gLrB_MidTurn = {lr["mid_turn"]["b"]:.9g};
const double gPlattA_MidTurn = {lr["mid_turn"]["platt_a"]:.9g};
const double gPlattB_MidTurn = {lr["mid_turn"]["platt_b"]:.9g};

//--- Structs
struct ZzPivot
{{
   int      bar;
   datetime time;
   double   px;
   int      dir;
   int      confirmBar;
}};

struct ZzLegHist
{{
   double legAtr;
   int    legBars;
   double pivPx;
   int    pivDir;
}};

struct ZzSnapshot
{{
   bool     valid;
   int      barIdx;
   datetime barTime;
   int      zzDir;
   int      pivBar;
   datetime pivTime;
   double   pivPx;
   int      extBar;
   datetime extTime;
   double   extPx;
   int      confirmBar;
   datetime confirmTime;
   double   atr14;
   double   closePx;
   double   prevLeg1Atr;
   int      prevLeg1Bars;
   double   prevLeg2Atr;
   int      prevLeg2Bars;
   double   prevLeg3Atr;
   int      prevLeg3Bars;
   double   structBreakAtr;
   double   curLegAtr;
   int      curLegBars;
   int      barsSinceExt;
   double   pullbackAtr;
   double   pullbackFrac;
   double   distPrevSamePiv;
   double   distPrev2SamePiv;
   double   sweptRecentPiv;
   double   pivClusterCnt;
   double   extBarRejWick;
}};

struct H1ZzState
{{
   bool   valid;
   double zzDir;
   double curLegAtr;
   double pbFrac;
   double prevLeg1Atr;
   double barsSincePiv;
}};

//--- Global State
long     gOnnxHandle        = INVALID_HANDLE;
datetime gLastClosedM15     = 0;
datetime gLockedConfirmTime = 0;
bool     gHasProjection     = false;
datetime gLastHudRedraw     = 0;
string   gStatusReason      = "Initializing...";
string   gLastDiagPrinted   = "";

//--- Locked OnConfirm Forecast State
int      gProjDir           = 0;
datetime gProjConfirmTime   = 0;
datetime gProjAnchorTime    = 0;
double   gProjAnchorPx      = 0.0;
double   gProjAtr14         = 0.0;
double   gConfProbTurn      = 0.0;
double   gConfProbBigExt    = 0.0;
double   gP1Q25Px           = 0.0;
double   gP1Q50Px           = 0.0;
double   gP1Q75Px           = 0.0;
double   gP2Q25Px           = 0.0;
double   gP2Q50Px           = 0.0;
double   gP2Q75Px           = 0.0;
double   gTurnP2Q50Px       = 0.0;
int      gB1Q50             = 0;
int      gB2Q50             = 0;
int      gFanTurnCnt        = 0;
int      gFanExtCnt         = 0;
double   gLastH1Align       = 0.0;
double   gLastAheadD1       = 0.0;
double   gLastVolAccel      = 1.0;

//--- Live MidLeg Monitor State
bool     gMidLegActive      = false;
double   gMidProbTurn       = 0.0;
double   gLivePullbackFrac  = 0.0;
int      gBarsSinceConfirm  = 0;

const string GNZZ_PREFIX = "GNZZ2_";
'''

    mq5_body = f'''
//+------------------------------------------------------------------+
//| Math Helpers                                                     |
//+------------------------------------------------------------------+
double SigmoidSafe(const double m)
{{
   if(m >= 0.0) return 1.0 / (1.0 + MathExp(-m));
   const double e = MathExp(m);
   return e / (1.0 + e);
}}

double ClipRange(const double v, const double lo, const double hi)
{{
   if(v < lo) return lo;
   if(v > hi) return hi;
   return v;
}}

double HaltonSeq(int index, const int base)
{{
   double f = 1.0, r = 0.0;
   while(index > 0)
   {{
      f /= (double)base;
      r += f * (double)(index % base);
      index /= base;
   }}
   return r;
}}

// Accurate standard normal CDF (Abramowitz & Stegun 7.1.26)
double NormCdf(const double x)
{{
   const double ax = MathAbs(x) / MathSqrt(2.0);
   const double t = 1.0 / (1.0 + 0.3275911 * ax);
   const double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
   const double erfVal = 1.0 - poly * MathExp(-ax * ax);
   return 0.5 * (1.0 + ((x >= 0.0) ? erfVal : -erfVal));
}}

// Accurate inverse standard normal CDF (Acklam rational approximation)
double InvNormCdf(const double pRaw)
{{
   const double p = ClipRange(pRaw, 0.005, 0.995);
   const double a1 = -3.969683028665376e+01, a2 =  2.209460984245205e+02, a3 = -2.759285104469687e+02;
   const double a4 =  1.383577518672690e+02, a5 = -3.066479806614716e+01, a6 =  2.506628277459239e+00;
   const double b1 = -5.447609879822406e+01, b2 =  1.615858368580409e+02, b3 = -1.556989798598866e+02;
   const double b4 =  6.680131188771972e+01, b5 = -1.328068155288572e+01;
   const double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01, c3 = -2.400758277161838e+00;
   const double c4 = -2.549732539343734e+00, c5 =  4.374664141464968e+00, c6 =  2.938163982698783e+00;
   const double d1 =  7.784695709041462e-03, d2 =  3.224671290700398e-01, d3 =  2.445134137142996e+00;
   const double d4 =  3.754408661907416e+00;

   const double pLow = 0.02425, pHigh = 1.0 - pLow;
   double q, r;
   if(p < pLow)
   {{
      q = MathSqrt(-2.0 * MathLog(p));
      return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
             ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
   }}
   if(p <= pHigh)
   {{
      q = p - 0.5;
      r = q * q;
      return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
             (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
   }}
   q = MathSqrt(-2.0 * MathLog(1.0 - p));
   return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}}

double SampleFromQuartiles(const double uRaw, const double q25, const double q50,
                           const double q75, const double loClamp)
{{
   const double u = ClipRange(uRaw, 0.05, 0.95);
   double val = q50;
   if(u < 0.25)
      val = q25 - (0.25 - u) * MathMax(0.05, q50 - q25) / 0.25;
   else if(u < 0.50)
      val = q25 + ((u - 0.25) / 0.25) * (q50 - q25);
   else if(u < 0.75)
      val = q50 + ((u - 0.50) / 0.25) * (q75 - q50);
   else
      val = q75 + (u - 0.75) * MathMax(0.05, q75 - q50) / 0.25;
   return MathMax(loClamp, val);
}}

double DotLr(const vectorf &x, const double &w[], const double b)
{{
   double s = b;
   for(int i = 0; i < 64; i++) s += w[i] * (double)x[i];
   return s;
}}

double BlendedProb(const double lgbLogit, const vectorf &x, const double &w[],
                   const double b, const double pa, const double pb)
{{
   const double lrLogit = DotLr(x, w, b);
   const double blendLogit = 0.70 * lgbLogit + 0.30 * lrLogit;
   return SigmoidSafe(pa * blendLogit + pb);
}}

//+------------------------------------------------------------------+
//| Helper: Safe CopyRates clamped to available bars (Tester-safe!)  |
//+------------------------------------------------------------------+
int SafeCopyRates(const ENUM_TIMEFRAMES tf, const int startPos, const int desiredCount,
                  const bool asSeries, MqlRates &outArr[])
{{
   ArraySetAsSeries(outArr, asSeries);
   const int totalAvail = Bars(_Symbol, tf);
   if(totalAvail <= startPos) return 0;
   const int req = MathMin(desiredCount, totalAvail - startPos);
   if(req <= 0) return 0;
   ResetLastError();
   int copied = CopyRates(_Symbol, tf, startPos, req, outArr);
   if(copied <= 0 && req > 50)
      copied = CopyRates(_Symbol, tf, startPos, MathMin(req, 200), outArr);
   return copied;
}}

void SetStatusOnce(const string msg)
{{
   gStatusReason = msg;
   if(msg != gLastDiagPrinted)
   {{
      gLastDiagPrinted = msg;
      Print("Gold NextZigZag ML Radar v2 [Status]: ", msg);
   }}
}}

bool IsUsDstServer(const datetime srvTime)
{{
   MqlDateTime mt;
   TimeToStruct(srvTime, mt);
   if(mt.mon > 3 && mt.mon < 11) return true;
   if(mt.mon < 3 || mt.mon > 11) return false;
   const int lastSun = mt.day - mt.day_of_week;
   if(mt.mon == 3)
   {{
      if(lastSun < 8) return false;
      if(mt.day_of_week == 0 && mt.day <= 14 && mt.hour < 9) return false;
      return true;
   }}
   if(lastSun < 1) return true;
   if(mt.day_of_week == 0 && mt.day <= 7 && mt.hour < 9) return true;
   return false;
}}

datetime ServerToUtc(const datetime srvTime)
{{
   int offsetH = InpWinterUtcOffset;
   if(InpAutoUsDst && IsUsDstServer(srvTime)) offsetH += 1;
   return (datetime)((long)srvTime - (long)offsetH * 3600);
}}

//+------------------------------------------------------------------+
//| Technical Helpers                                                |
//+------------------------------------------------------------------+
double ComputeSmaAtrChrono(const MqlRates &bars[], const int idx, const int period)
{{
   if(idx < period || period <= 0) return -1.0;
   double sum = 0.0;
   for(int k = 0; k < period; k++)
   {{
      const int b = idx - k;
      const double tr1 = bars[b].high - bars[b].low;
      const double tr2 = MathAbs(bars[b].high - bars[b - 1].close);
      const double tr3 = MathAbs(bars[b].low  - bars[b - 1].close);
      sum += MathMax(tr1, MathMax(tr2, tr3));
   }}
   return sum / (double)period;
}}

double ComputeSmaAtrSeries(const MqlRates &bars[], const int idx, const int period, const int totalBars)
{{
   if(period <= 0 || idx + period >= totalBars) return -1.0;
   double sum = 0.0;
   for(int k = 0; k < period; k++)
   {{
      const int b = idx + k;
      const double tr1 = bars[b].high - bars[b].low;
      const double tr2 = MathAbs(bars[b].high - bars[b + 1].close);
      const double tr3 = MathAbs(bars[b].low  - bars[b + 1].close);
      sum += MathMax(tr1, MathMax(tr2, tr3));
   }}
   return sum / (double)period;
}}

double ComputeEmaChrono(const MqlRates &bars[], const int idx, const int span)
{{
   const int start = MathMax(0, idx - MathMax(span * 3, 250));
   const double alpha = 2.0 / ((double)span + 1.0);
   double ema = bars[start].close;
   for(int b = start + 1; b <= idx; b++)
      ema = alpha * bars[b].close + (1.0 - alpha) * ema;
   return ema;
}}

double ComputeEmaSeries(const MqlRates &bars[], const int idx, const int span, const int totalBars)
{{
   const int start = MathMin(totalBars - 1, idx + MathMax(span * 3, 300));
   const double alpha = 2.0 / ((double)span + 1.0);
   double ema = bars[start].close;
   for(int b = start - 1; b >= idx; b--)
      ema = alpha * bars[b].close + (1.0 - alpha) * ema;
   return ema;
}}

double ComputeWilderRsiChrono(const MqlRates &bars[], const int idx, const int period)
{{
   const int start = MathMax(1, idx - MathMax(period * 12, 180));
   if(idx <= start) return 50.0;
   const double alpha = 1.0 / (double)period;
   double d0 = bars[start].close - bars[start - 1].close;
   double avgUp = (d0 > 0.0) ? d0 : 0.0;
   double avgDn = (d0 < 0.0) ? -d0 : 0.0;
   for(int b = start + 1; b <= idx; b++)
   {{
      const double d = bars[b].close - bars[b - 1].close;
      avgUp = alpha * ((d > 0.0) ? d : 0.0) + (1.0 - alpha) * avgUp;
      avgDn = alpha * ((d < 0.0) ? -d : 0.0) + (1.0 - alpha) * avgDn;
   }}
   if(avgDn <= 1e-12) return 100.0;
   return 100.0 - (100.0 / (1.0 + avgUp / avgDn));
}}

//+------------------------------------------------------------------+
//| Initialize ONNX Model & Run Startup Self-Check Probe             |
//+------------------------------------------------------------------+
bool InitZzV2Onnx()
{{
   if(gOnnxHandle != INVALID_HANDLE)
   {{
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
   }}
   ResetLastError();
   gOnnxHandle = OnnxCreateFromBuffer(gZzV2OnnxBytes, ONNX_USE_CPU_ONLY);
   if(gOnnxHandle == INVALID_HANDLE)
   {{
      Print("Gold NextZigZag ML Radar v2: OnnxCreateFromBuffer failed | err=", GetLastError());
      return false;
   }}
   const long inShape[2]  = {{1, 64}};
   const long outShape[2] = {{1, 15}};
   if(!OnnxSetInputShape(gOnnxHandle, 0, inShape) ||
      !OnnxSetOutputShape(gOnnxHandle, 0, outShape))
   {{
      Print("Gold NextZigZag ML Radar v2: OnnxSetShape failed | err=", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   const float probeX[64] = {{{probe_x_str}}};
   const double expectedY[15] = {{{probe_y_str}}};
   vectorf vx(64), vy(15);
   for(int i = 0; i < 64; i++) vx[i] = probeX[i];

   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, vx, vy))
   {{
      Print("Gold NextZigZag ML Radar v2: Startup probe OnnxRun failed | err=", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   double maxDiff = 0.0;
   for(int j = 0; j < 15; j++)
      maxDiff = MathMax(maxDiff, MathAbs((double)vy[j] - expectedY[j]));

   const double pTurnProbe = BlendedProb((double)vy[0], vx, gLrW_ConfTurn, gLrB_ConfTurn, gPlattA_ConfTurn, gPlattB_ConfTurn);
   const double pTurnRef   = {meta["probe_blend_p"]["conf_turn"]:.9g};
   const double pDiff      = MathAbs(pTurnProbe - pTurnRef);

   if(!MathIsValidNumber(maxDiff) || maxDiff > 1e-4 || !MathIsValidNumber(pDiff) || pDiff > 1e-4)
   {{
      Print("Gold NextZigZag ML Radar v2: Probe mismatch | onnx_diff=", DoubleToString(maxDiff, 8),
            " | blend_diff=", DoubleToString(pDiff, 8));
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   Print("Gold NextZigZag ML Radar v2: ONNX+LR Blend Ready (15 trees + 3 LR, self_check_diff=",
         DoubleToString(maxDiff, 8), ", probe P(Turn)=", DoubleToString(pTurnProbe * 100.0, 2), "%)");
   return true;
}}

//+------------------------------------------------------------------+
//| Causal H1 ATR-ZigZag on Series H1 Array (0=newest closed H1)     |
//+------------------------------------------------------------------+
H1ZzState ComputeH1CausalZz(const MqlRates &h1Series[], const int n, const double kAtr)
{{
   H1ZzState st;
   st.valid = false;
   st.zzDir = 1.0;
   st.curLegAtr = 4.0;
   st.pbFrac = 0.1;
   st.prevLeg1Atr = 6.0;
   st.barsSincePiv = 10.0;
   if(n < 30) return st;

   // Traverse chronologically from oldest (n-1) down to newest (0)
   int start = -1;
   for(int s = n - 15; s >= 0; s--)
   {{
      if(ComputeSmaAtrSeries(h1Series, s, 14, n) > 1e-9) {{ start = s; break; }}
   }}
   if(start <= 1) return st;

   int curDir = 1;
   int pivS = start;
   double pivPx = h1Series[start].low;
   int extS = start;
   double extPx = h1Series[start].high;
   double lastLegAtr = -1.0;

   for(int s = start - 1; s >= 0; s--)
   {{
      const double at = ComputeSmaAtrSeries(h1Series, s, 14, n);
      if(at <= 1e-9) continue;
      const double ht = h1Series[s].high;
      const double lt = h1Series[s].low;
      const double ct = h1Series[s].close;

      if(curDir == 1)
      {{
         if(ht > extPx) {{ extPx = ht; extS = s; }}
         if((extPx - lt) >= kAtr * at)
         {{
            lastLegAtr = (extPx - pivPx) / at;
            curDir = -1;
            pivS = extS; pivPx = extPx;
            extS = s;    extPx = lt;
         }}
      }}
      else
      {{
         if(lt < extPx) {{ extPx = lt; extS = s; }}
         if((ht - extPx) >= kAtr * at)
         {{
            lastLegAtr = (pivPx - extPx) / at;
            curDir = 1;
            pivS = extS; pivPx = extPx;
            extS = s;    extPx = ht;
         }}
      }}

      if(s == 0 && lastLegAtr > 0.0)
      {{
         st.valid        = true;
         st.zzDir        = (double)curDir;
         st.curLegAtr    = ClipRange((double)curDir * (extPx - pivPx) / at, -30.0, 30.0);
         const double pb = MathMax(0.0, (double)curDir * (extPx - ct) / at);
         st.pbFrac       = ClipRange(pb / kAtr, 0.0, 5.0);
         st.prevLeg1Atr  = ClipRange(lastLegAtr, 0.0, 40.0);
         st.barsSincePiv = ClipRange((double)(pivS - 0), 0.0, 500.0);
      }}
   }}
   return st;
}}

//+------------------------------------------------------------------+
//| Causal M15 ATR-ZigZag State Machine (Exact match to Python v2)   |
//+------------------------------------------------------------------+
bool RunCausalZigZag(const MqlRates &m15[], const int n, const double kAtr,
                     ZzPivot &pivots[], ZzSnapshot &lastConfirmSnap, ZzSnapshot &liveSnap)
{{
   ArrayResize(pivots, 0);
   lastConfirmSnap.valid = false;
   liveSnap.valid = false;
   if(n < 30) return false;

   double atr[];
   ArrayResize(atr, n);
   ArrayInitialize(atr, -1.0);
   for(int t = 14; t < n; t++)
      atr[t] = ComputeSmaAtrChrono(m15, t, 14);

   int start = -1;
   for(int t = 14; t < n; t++)
   {{
      if(atr[t] > 1e-9) {{ start = t; break; }}
   }}
   if(start < 0 || start >= n - 2) return false;

   int curDir = 1;
   int pivBar = start;
   double pivPx = m15[start].low;
   int extBar = start;
   double extPx = m15[start].high;
   int confirmBar = start;

   ZzLegHist legHist[];
   ArrayResize(legHist, 0);

   for(int t = start + 1; t < n; t++)
   {{
      const double at = atr[t];
      if(at <= 1e-9) continue;
      const double ht = m15[t].high;
      const double lt = m15[t].low;
      const double ct = m15[t].close;

      bool flipped = false;
      if(curDir == 1)
      {{
         if(ht > extPx) {{ extPx = ht; extBar = t; }}
         if((extPx - lt) >= kAtr * at)
         {{
            const double legSizeAtr = (extPx - pivPx) / at;
            const int legDur = MathMax(1, extBar - pivBar);
            const int pIdx = ArraySize(pivots);
            ArrayResize(pivots, pIdx + 1);
            pivots[pIdx].bar = extBar; pivots[pIdx].time = m15[extBar].time;
            pivots[pIdx].px = extPx;   pivots[pIdx].dir = 1; pivots[pIdx].confirmBar = t;

            const int lIdx = ArraySize(legHist);
            ArrayResize(legHist, lIdx + 1);
            legHist[lIdx].legAtr = legSizeAtr; legHist[lIdx].legBars = legDur;
            legHist[lIdx].pivPx = extPx;       legHist[lIdx].pivDir = 1;

            curDir = -1;
            pivBar = extBar; pivPx = extPx;
            extBar = t;      extPx = lt;
            confirmBar = t;
            flipped = true;
         }}
      }}
      else
      {{
         if(lt < extPx) {{ extPx = lt; extBar = t; }}
         if((ht - extPx) >= kAtr * at)
         {{
            const double legSizeAtr = (pivPx - extPx) / at;
            const int legDur = MathMax(1, extBar - pivBar);
            const int pIdx = ArraySize(pivots);
            ArrayResize(pivots, pIdx + 1);
            pivots[pIdx].bar = extBar; pivots[pIdx].time = m15[extBar].time;
            pivots[pIdx].px = extPx;   pivots[pIdx].dir = -1; pivots[pIdx].confirmBar = t;

            const int lIdx = ArraySize(legHist);
            ArrayResize(legHist, lIdx + 1);
            legHist[lIdx].legAtr = legSizeAtr; legHist[lIdx].legBars = legDur;
            legHist[lIdx].pivPx = extPx;       legHist[lIdx].pivDir = -1;

            curDir = 1;
            pivBar = extBar; pivPx = extPx;
            extBar = t;      extPx = ht;
            confirmBar = t;
            flipped = true;
         }}
      }}

      const int nh = ArraySize(legHist);
      if(nh < 4) continue;

      if(flipped || t == n - 1)
      {{
         const double pl1Atr  = legHist[nh - 1].legAtr;
         const int    pl1Bars = legHist[nh - 1].legBars;
         const double px1     = legHist[nh - 1].pivPx;
         const double pl2Atr  = legHist[nh - 2].legAtr;
         const int    pl2Bars = legHist[nh - 2].legBars;
         const double px2     = legHist[nh - 2].pivPx;
         const double pl3Atr  = legHist[nh - 3].legAtr;
         const int    pl3Bars = legHist[nh - 3].legBars;
         const double px3     = legHist[nh - 3].pivPx;
         const double px4     = legHist[nh - 4].pivPx;

         const double structBreak = (curDir == -1) ? ((px1 - px3) / at) : ((px3 - px1) / at);
         const double curLegAtr   = (double)curDir * (extPx - pivPx) / at;
         const double pbAtr       = MathMax(0.0, (double)curDir * (extPx - ct) / at);

         const double distPrevSame  = ClipRange((double)curDir * (px2 - extPx) / at, -20.0, 20.0);
         const double distPrev2Same = ClipRange((double)curDir * (px4 - extPx) / at, -20.0, 20.0);
         const double beyondAtr     = (double)curDir * (extPx - px2) / at;
         const bool   closedInside  = ((double)curDir * (px2 - ct) > 0.0);
         const double sweptPiv      = (beyondAtr >= 0.0 && beyondAtr <= 1.2 && closedInside) ? 1.0 : 0.0;

         int clusterCnt = 0;
         const int cStart = MathMax(0, nh - 10);
         for(int cIdx = cStart; cIdx < nh; cIdx++)
            if(MathAbs(legHist[cIdx].pivPx - extPx) <= 1.5 * at) clusterCnt++;

         const double eo = m15[extBar].open, eh = m15[extBar].high, el = m15[extBar].low, ec = m15[extBar].close;
         const double extRej = (curDir == 1) ? ((eh - MathMax(eo, ec)) / at) : ((MathMin(eo, ec) - el) / at);

         ZzSnapshot snap;
         snap.valid            = true;
         snap.barIdx           = t;
         snap.barTime          = m15[t].time;
         snap.zzDir            = curDir;
         snap.pivBar           = pivBar;
         snap.pivTime          = m15[pivBar].time;
         snap.pivPx            = pivPx;
         snap.extBar           = extBar;
         snap.extTime          = m15[extBar].time;
         snap.extPx            = extPx;
         snap.confirmBar       = confirmBar;
         snap.confirmTime      = m15[confirmBar].time;
         snap.atr14            = at;
         snap.closePx          = ct;
         snap.prevLeg1Atr      = pl1Atr;
         snap.prevLeg1Bars     = pl1Bars;
         snap.prevLeg2Atr      = pl2Atr;
         snap.prevLeg2Bars     = pl2Bars;
         snap.prevLeg3Atr      = pl3Atr;
         snap.prevLeg3Bars     = pl3Bars;
         snap.structBreakAtr   = structBreak;
         snap.curLegAtr        = curLegAtr;
         snap.curLegBars       = t - pivBar;
         snap.barsSinceExt     = t - extBar;
         snap.pullbackAtr      = pbAtr;
         snap.pullbackFrac     = pbAtr / kAtr;
         snap.distPrevSamePiv  = distPrevSame;
         snap.distPrev2SamePiv = distPrev2Same;
         snap.sweptRecentPiv   = sweptPiv;
         snap.pivClusterCnt    = (double)clusterCnt;
         snap.extBarRejWick    = ClipRange(extRej, 0.0, 10.0);

         if(flipped) lastConfirmSnap = snap;
         if(t == n - 1) liveSnap = snap;
      }}
   }}
   return (lastConfirmSnap.valid && liveSnap.valid);
}}

//+------------------------------------------------------------------+
//| Build Exact 64 Scale-Invariant v2 Features                       |
//+------------------------------------------------------------------+
bool BuildNextZzV2Features(const MqlRates &m15[], const ZzSnapshot &snap,
                           vectorf &feat, string &failReason,
                           double &outH1Align, double &outAheadD1, double &outVolAccel)
{{
   failReason = "";
   feat.Resize(64);
   feat.Fill(0.0f);
   const int idx = snap.barIdx;
   if(!snap.valid || idx < 51)
   {{
      failReason = StringFormat("Warm-up M15 confirm idx=%d (<51)", idx);
      return false;
   }}

   const double c0 = m15[idx].close, o0 = m15[idx].open, h0 = m15[idx].high, l0 = m15[idx].low;
   const double atr14 = snap.atr14;
   const double atr5  = ComputeSmaAtrChrono(m15, idx, 5);
   const double atr50 = ComputeSmaAtrChrono(m15, idx, 50);
   if(c0 <= 0.0 || atr14 <= 1e-9 || atr5 <= 0.0 || atr50 <= 1e-9)
   {{
      failReason = "Invalid M15 ATR";
      return false;
   }}

   const double emaDist20  = ClipRange((c0 - ComputeEmaChrono(m15, idx, 20))  / atr14, -20.0, 20.0);
   const double emaDist50  = ClipRange((c0 - ComputeEmaChrono(m15, idx, 50))  / atr14, -20.0, 20.0);
   const double emaDist200 = ClipRange((c0 - ComputeEmaChrono(m15, idx, 200)) / atr14, -20.0, 20.0);

   double path12 = 0.0, path24 = 0.0;
   for(int k = 0; k < 24; k++)
   {{
      const double step = MathAbs(m15[idx - k].close - m15[idx - k - 1].close);
      if(k < 12) path12 += step;
      path24 += step;
   }}
   const double eff12 = (path12 > 1e-12) ? MathAbs(c0 - m15[idx - 12].close) / path12 : 0.0;
   const double eff24 = (path24 > 1e-12) ? MathAbs(c0 - m15[idx - 24].close) / path24 : 0.0;

   double sma20 = 0.0;
   for(int k = 0; k < 20; k++) sma20 += m15[idx - k].close;
   sma20 /= 20.0;
   double var20 = 0.0;
   for(int k = 0; k < 20; k++) {{ const double df = m15[idx - k].close - sma20; var20 += df * df; }}
   const double bbWidth20 = ClipRange((sma20 > 1e-12) ? (4.0 * MathSqrt(var20 / 20.0)) / sma20 : 0.0, 0.0, 20.0);

   const double rsi2  = ComputeWilderRsiChrono(m15, idx, 2);
   const double rsi14 = ComputeWilderRsiChrono(m15, idx, 14);
   const double bodyAtr = ClipRange((c0 - o0) / atr14, -20.0, 20.0);
   const double rngAtr  = ClipRange((h0 - l0) / atr14, 0.0, 20.0);

   double volMean = 0.0;
   for(int k = 0; k < 20; k++) volMean += (double)m15[idx - k].tick_volume;
   volMean /= 20.0;
   const double volRatio = (volMean > 1e-9) ? ClipRange((double)m15[idx].tick_volume / volMean, 0.0, 10.0) : 1.0;

   // Prior 8h (32 bars) and 24h (96 bars) strictly BEFORE bar idx
   const int lb32 = MathMin(32, idx);
   const int lb96 = MathMin(96, idx);
   double hi32 = m15[idx - 1].high, lo32 = m15[idx - 1].low;
   double hi96 = hi32, lo96 = lo32;
   for(int k = 1; k <= lb96; k++)
   {{
      const double bkH = m15[idx - k].high;
      const double bkL = m15[idx - k].low;
      if(k <= lb32)
      {{
         if(bkH > hi32) hi32 = bkH;
         if(bkL < lo32) lo32 = bkL;
      }}
      if(bkH > hi96) hi96 = bkH;
      if(bkL < lo96) lo96 = bkL;
   }}

   const double upWickAtr = ClipRange((h0 - MathMax(o0, c0)) / atr14, 0.0, 10.0);
   const double dnWickAtr = ClipRange((MathMin(o0, c0) - l0) / atr14, 0.0, 10.0);
   const double closePos  = (h0 - l0 > 1e-9) ? ClipRange((c0 - l0) / (h0 - l0), 0.0, 1.0) : 0.5;

   // Strictly closed H1 context + H1 Causal ZigZag + H4 Trend
   MqlDateTime mtSrv;
   TimeToStruct(snap.barTime, mtSrv);
   double h1Atr14      = atr14 * 2.0;
   double h1Ema50Dist  = emaDist50;
   double h1Ema200Dist = emaDist200;
   double h1Ret24      = 0.0;
   double h1Eff12      = eff24;
   H1ZzState h1Zz;
   h1Zz.valid = false; h1Zz.zzDir = (double)snap.zzDir; h1Zz.curLegAtr = 4.0;
   h1Zz.pbFrac = 0.1; h1Zz.prevLeg1Atr = 6.0; h1Zz.barsSincePiv = 10.0;

   const int h1RawShift = iBarShift(_Symbol, PERIOD_H1, snap.barTime, false);
   if(h1RawShift >= 0)
   {{
      const int h1ClosedShift = (mtSrv.min >= 45) ? h1RawShift : (h1RawShift + 1);
      MqlRates h1[];
      const int h1Copied = SafeCopyRates(PERIOD_H1, h1ClosedShift, 420, true, h1);
      if(h1Copied >= 16)
      {{
         const double ha = ComputeSmaAtrSeries(h1, 0, 14, h1Copied);
         if(ha > 1e-9)
         {{
            h1Atr14      = ha;
            h1Ema50Dist  = ClipRange((h1[0].close - ComputeEmaSeries(h1, 0, 50, h1Copied))  / h1Atr14, -20.0, 20.0);
            h1Ema200Dist = ClipRange((h1[0].close - ComputeEmaSeries(h1, 0, 200, h1Copied)) / h1Atr14, -20.0, 20.0);
            if(h1Copied > 24)
               h1Ret24 = ClipRange((h1[0].close - h1[24].close) / h1Atr14, -20.0, 20.0);
            double h1Path12 = 0.0;
            for(int k = 0; k < 12; k++) h1Path12 += MathAbs(h1[k].close - h1[k + 1].close);
            h1Eff12 = (h1Path12 > 1e-12) ? MathAbs(h1[0].close - h1[12].close) / h1Path12 : 0.0;
            H1ZzState tmpZz = ComputeH1CausalZz(h1, h1Copied, MathMax(1.0, InpZzAtrMult));
            if(tmpZz.valid) h1Zz = tmpZz;
         }}
      }}
   }}

   // Strictly closed D1 NY-Close context (PDH/PDL + 5-Day W1 H/L)
   double d1PrevClose = m15[0].close;
   double d1PrevHigh  = hi96;
   double d1PrevLow   = lo96;
   double w1PrevHigh  = hi96;
   double w1PrevLow   = lo96;
   double d1PrevAtr14 = atr14 * 9.0;

   const int d1RawShift = iBarShift(_Symbol, PERIOD_D1, snap.barTime, false);
   if(d1RawShift >= 0)
   {{
      const int d1ClosedShift = (mtSrv.hour == 23 && mtSrv.min >= 45) ? d1RawShift : (d1RawShift + 1);
      MqlRates d1[];
      const int d1Copied = SafeCopyRates(PERIOD_D1, d1ClosedShift, 20, true, d1);
      if(d1Copied >= 2)
      {{
         d1PrevClose = d1[0].close;
         d1PrevHigh  = d1[0].high;
         d1PrevLow   = d1[0].low;
         const int wN = MathMin(5, d1Copied);
         w1PrevHigh = d1[0].high;
         w1PrevLow  = d1[0].low;
         for(int k = 1; k < wN; k++)
         {{
            if(d1[k].high > w1PrevHigh) w1PrevHigh = d1[k].high;
            if(d1[k].low  < w1PrevLow)  w1PrevLow  = d1[k].low;
         }}
         const double da = ComputeSmaAtrSeries(d1, 0, MathMin(14, d1Copied - 1), d1Copied);
         if(da > 1e-9) d1PrevAtr14 = da;
      }}
   }}

   const double m15H1Atr  = ClipRange(atr14 / h1Atr14, 0.0, 10.0);
   const double d1DistAtr = ClipRange((c0 - d1PrevClose) / d1PrevAtr14, -20.0, 20.0);
   const double m15D1Atr  = ClipRange(atr14 / d1PrevAtr14, 0.0, 10.0);

   // UTC Calendar & Strict-IS Session Volatility Clock
   const datetime utcT = ServerToUtc(snap.barTime);
   MqlDateTime mtUtc;
   TimeToStruct(utcT, mtUtc);
   const double twoPi = 2.0 * M_PI;
   const double hrFrac = (double)mtUtc.hour + (double)mtUtc.min / 60.0;
   const int hrInt = MathMax(0, MathMin(23, mtUtc.hour));
   const int dowPy = (mtUtc.day_of_week == 0) ? 6 : (mtUtc.day_of_week - 1);

   const double expVol2h = 0.5 * (gSessionVolLut[hrInt] + gSessionVolLut[(hrInt + 1) % 24]);
   double expVol6h = 0.0;
   for(int k = 0; k < 6; k++) expVol6h += gSessionVolLut[(hrInt + k) % 24];
   expVol6h /= 6.0;
   const double volAccel = ClipRange(expVol2h / MathMax(0.1, expVol6h), 0.2, 5.0);

   const double d = (double)snap.zzDir;
   const double aheadD1  = ClipRange((d > 0.0) ? ((d1PrevHigh - c0) / atr14) : ((c0 - d1PrevLow)  / atr14), -20.0, 20.0);
   const double behindD1 = ClipRange((d > 0.0) ? ((c0 - d1PrevLow)  / atr14) : ((d1PrevHigh - c0) / atr14), -20.0, 20.0);
   const double aheadW1  = ClipRange((d > 0.0) ? ((w1PrevHigh - c0) / atr14) : ((c0 - w1PrevLow)  / atr14), -20.0, 20.0);
   const double aheadH8  = ClipRange((d > 0.0) ? ((hi32 - c0) / atr14)       : ((c0 - lo32) / atr14),       -20.0, 20.0);
   const double aheadH24 = ClipRange((d > 0.0) ? ((hi96 - c0) / atr14)       : ((c0 - lo96) / atr14),       -20.0, 20.0);
   const double h1Align  = d * h1Zz.zzDir;

   double rf[64];
   // [0..40] v1 core features
   rf[0]  = d;
   rf[1]  = snap.prevLeg1Atr;
   rf[2]  = (double)snap.prevLeg1Bars;
   rf[3]  = snap.prevLeg2Atr;
   rf[4]  = (double)snap.prevLeg2Bars;
   rf[5]  = snap.prevLeg3Atr;
   rf[6]  = (double)snap.prevLeg3Bars;
   rf[7]  = snap.prevLeg1Atr / MathMax(0.5, snap.prevLeg2Atr);
   rf[8]  = snap.prevLeg2Atr / MathMax(0.5, snap.prevLeg3Atr);
   rf[9]  = snap.prevLeg1Atr / MathMax(1.0, (double)snap.prevLeg1Bars);
   rf[10] = snap.prevLeg2Atr / MathMax(1.0, (double)snap.prevLeg2Bars);
   rf[11] = snap.structBreakAtr;
   rf[12] = snap.curLegAtr;
   rf[13] = (double)snap.curLegBars;
   rf[14] = (double)snap.barsSinceExt;
   rf[15] = snap.pullbackAtr;
   rf[16] = snap.pullbackFrac;
   rf[17] = d * emaDist20;
   rf[18] = d * emaDist50;
   rf[19] = d * emaDist200;
   rf[20] = d * h1Ema50Dist;
   rf[21] = d * d1DistAtr;
   rf[22] = d * bodyAtr;
   rf[23] = (d > 0.0) ? rsi14 : (100.0 - rsi14);
   rf[24] = (d > 0.0) ? rsi2  : (100.0 - rsi2);
   rf[25] = eff12;
   rf[26] = eff24;
   rf[27] = h1Eff12;
   rf[28] = ClipRange(atr5 / atr50, -20.0, 20.0);
   rf[29] = ClipRange(atr14 / c0, -20.0, 20.0);
   rf[30] = bbWidth20;
   rf[31] = rngAtr;
   rf[32] = volRatio;
   rf[33] = m15H1Atr;
   rf[34] = m15D1Atr;
   rf[35] = MathSin(twoPi * hrFrac / 24.0);
   rf[36] = MathCos(twoPi * hrFrac / 24.0);
   rf[37] = MathSin(twoPi * (double)dowPy / 5.0);
   rf[38] = MathCos(twoPi * (double)dowPy / 5.0);
   rf[39] = (dowPy == 0) ? 1.0 : 0.0;
   rf[40] = (dowPy == 4) ? 1.0 : 0.0;
   // [41..52] v2 Price Structure, Liquidity Pools & Rejection
   rf[41] = aheadD1;
   rf[42] = behindD1;
   rf[43] = aheadW1;
   rf[44] = aheadH8;
   rf[45] = aheadH24;
   rf[46] = snap.distPrevSamePiv;
   rf[47] = snap.distPrev2SamePiv;
   rf[48] = snap.sweptRecentPiv;
   rf[49] = snap.pivClusterCnt;
   rf[50] = (d > 0.0) ? upWickAtr : dnWickAtr;
   rf[51] = (d > 0.0) ? closePos  : (1.0 - closePos);
   rf[52] = snap.extBarRejWick;
   // [53..63] v2 H1 ZigZag + H4 Trend + IS Session Volatility Clock
   rf[53] = h1Zz.zzDir;
   rf[54] = h1Align;
   rf[55] = h1Zz.curLegAtr;
   rf[56] = h1Zz.pbFrac;
   rf[57] = h1Zz.prevLeg1Atr;
   rf[58] = h1Zz.barsSincePiv;
   rf[59] = d * h1Ema200Dist;
   rf[60] = d * h1Ret24;
   rf[61] = expVol2h;
   rf[62] = expVol6h;
   rf[63] = volAccel;

   for(int i = 0; i < 64; i++)
   {{
      if(!MathIsValidNumber(rf[i]))
      {{
         failReason = StringFormat("NaN feature #%d", i);
         return false;
      }}
      feat[i] = (float)rf[i];
   }}

   outH1Align  = h1Align;
   outAheadD1  = aheadD1;
   outVolAccel = volAccel;
   return true;
}}

//+------------------------------------------------------------------+
//| Draw Past Confirmed ZigZag + Current Developing Leg              |
//+------------------------------------------------------------------+
void DrawPastZigZag(const ZzPivot &pivots[], const ZzSnapshot &liveSnap)
{{
   ObjectsDeleteAll(0, GNZZ_PREFIX + "PAST_");
   ObjectsDeleteAll(0, GNZZ_PREFIX + "LIVE_");
   if(!InpShowPastZigZag) return;

   const int np = ArraySize(pivots);
   if(np >= 2)
   {{
      const int legsToDraw = MathMax(1, MathMin(60, InpHistoryPivots));
      const int startIdx = MathMax(1, np - legsToDraw);
      for(int i = startIdx; i < np; i++)
      {{
         const string nm = GNZZ_PREFIX + "PAST_" + IntegerToString(i);
         if(ObjectCreate(0, nm, OBJ_TREND, 0, pivots[i - 1].time, pivots[i - 1].px,
                         pivots[i].time, pivots[i].px))
         {{
            ObjectSetInteger(0, nm, OBJPROP_COLOR, InpColPastZz);
            ObjectSetInteger(0, nm, OBJPROP_STYLE, STYLE_SOLID);
            ObjectSetInteger(0, nm, OBJPROP_WIDTH, 2);
            ObjectSetInteger(0, nm, OBJPROP_RAY_RIGHT, false);
            ObjectSetInteger(0, nm, OBJPROP_SELECTABLE, false);
         }}
      }}
   }}
   if(liveSnap.valid)
   {{
      const string lnm = GNZZ_PREFIX + "LIVE_LEG";
      if(ObjectCreate(0, lnm, OBJ_TREND, 0, liveSnap.pivTime, liveSnap.pivPx,
                      liveSnap.extTime, liveSnap.extPx))
      {{
         ObjectSetInteger(0, lnm, OBJPROP_COLOR, InpColLiveLeg);
         ObjectSetInteger(0, lnm, OBJPROP_STYLE, STYLE_DOT);
         ObjectSetInteger(0, lnm, OBJPROP_WIDTH, 2);
         ObjectSetInteger(0, lnm, OBJPROP_RAY_RIGHT, false);
         ObjectSetInteger(0, lnm, OBJPROP_SELECTABLE, false);
      }}
   }}
}}

//+------------------------------------------------------------------+
//| Run Strictly Locked OnConfirm v2 Projection + Bimodal Fan        |
//+------------------------------------------------------------------+
bool UpdateLockedProjection(const MqlRates &m15[], const ZzSnapshot &confSnap)
{{
   vectorf feat(64), out(15);
   string failReason = "";
   double h1Align = 0.0, aheadD1 = 0.0, volAccel = 1.0;
   if(!BuildNextZzV2Features(m15, confSnap, feat, failReason, h1Align, aheadD1, volAccel))
   {{
      SetStatusOnce("Feature wait: " + failReason);
      return false;
   }}
   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, feat, out))
   {{
      SetStatusOnce(StringFormat("OnnxRun failed err=%d", GetLastError()));
      return false;
   }}

   const double d = (double)confSnap.zzDir;
   const double at = confSnap.atr14;
   const double extPx = confSnap.extPx;
   const datetime tAnchor = confSnap.extTime;
   const datetime tConf   = confSnap.confirmTime;
   const double kMinLeg2  = MathMax(1.0, InpZzAtrMult);

   // Calibrated 70% LGBM + 30% Logistic + Platt probabilities
   const double pTurn   = BlendedProb((double)out[0], feat, gLrW_ConfTurn,   gLrB_ConfTurn,   gPlattA_ConfTurn,   gPlattB_ConfTurn);
   const double pBigExt = BlendedProb((double)out[1], feat, gLrW_ConfBigExt, gLrB_ConfBigExt, gPlattA_ConfBigExt, gPlattB_ConfBigExt);

   // Hurdle EXT-ONLY (Branch-B) conditional quantiles
   const double e25 = MathMax(0.0, (double)out[3]);
   const double e50 = MathMax(e25, (double)out[4]);
   const double e75 = MathMax(e50, (double)out[5]);

   const double lb1_25 = MathMax(0.0, (double)out[6]);
   const double lb1_50 = MathMax(lb1_25, (double)out[7]);
   const double lb1_75 = MathMax(lb1_50, (double)out[8]);

   // Leg2 & Bars-P2 quantiles
   const double l2_25 = MathMax(kMinLeg2, (double)out[9]);
   const double l2_50 = MathMax(l2_25, (double)out[10]);
   const double l2_75 = MathMax(l2_50, (double)out[11]);

   const double lb2_25 = MathMax(0.0, (double)out[12]);
   const double lb2_50 = MathMax(lb2_25, (double)out[13]);
   const double lb2_75 = MathMax(lb2_50, (double)out[14]);

   const int b1_25 = MathMax(1, (int)MathRound(MathExp(lb1_25) - 1.0));
   const int b1_50 = MathMax(b1_25, (int)MathRound(MathExp(lb1_50) - 1.0));
   const int b1_75 = MathMax(b1_50, (int)MathRound(MathExp(lb1_75) - 1.0));

   const int b2_25 = MathMax(1, (int)MathRound(MathExp(lb2_25) - 1.0));
   const int b2_50 = MathMax(b2_25, (int)MathRound(MathExp(lb2_50) - 1.0));
   const int b2_75 = MathMax(b2_50, (int)MathRound(MathExp(lb2_75) - 1.0));

   const double p1_25 = extPx + d * e25 * at;
   const double p1_50 = extPx + d * e50 * at;
   const double p1_75 = extPx + d * e75 * at;

   const double p2_25 = p1_50 - d * l2_25 * at;
   const double p2_50 = p1_50 - d * l2_50 * at;
   const double p2_75 = p1_50 - d * l2_75 * at;

   const double turnP2_50 = extPx - d * l2_50 * at;

   const datetime tP1_25 = (datetime)((long)tConf + (long)b1_25 * 900);
   const datetime tP1_50 = (datetime)((long)tConf + (long)b1_50 * 900);
   const datetime tP1_75 = (datetime)((long)tConf + (long)b1_75 * 900);

   const datetime tP2_25 = (datetime)((long)tP1_50 + (long)b2_25 * 900);
   const datetime tP2_50 = (datetime)((long)tP1_50 + (long)b2_50 * 900);
   const datetime tP2_75 = (datetime)((long)tP1_50 + (long)b2_75 * 900);
   const datetime tTurn2 = (datetime)((long)tConf  + (long)b2_50 * 900);

   // Save locked state
   gLockedConfirmTime = tConf;
   gHasProjection     = true;
   gStatusReason      = "OK";
   gProjDir           = confSnap.zzDir;
   gProjConfirmTime   = tConf;
   gProjAnchorTime    = tAnchor;
   gProjAnchorPx      = extPx;
   gProjAtr14         = at;
   gConfProbTurn      = pTurn;
   gConfProbBigExt    = pBigExt;
   gP1Q25Px           = MathMin(p1_25, p1_75);
   gP1Q50Px           = p1_50;
   gP1Q75Px           = MathMax(p1_25, p1_75);
   gP2Q25Px           = MathMin(p2_25, p2_75);
   gP2Q50Px           = p2_50;
   gP2Q75Px           = MathMax(p2_25, p2_75);
   gTurnP2Q50Px       = turnP2_50;
   gB1Q50             = b1_50;
   gB2Q50             = b2_50;
   gLastH1Align       = h1Align;
   gLastAheadD1       = aheadD1;
   gLastVolAccel      = volAccel;

   ObjectsDeleteAll(0, GNZZ_PREFIX + "PROJ_");
   ObjectsDeleteAll(0, GNZZ_PREFIX + "FAN_");

   const color mainCol = (confSnap.zzDir > 0) ? InpColProjUp : InpColProjDn;
   const color boxCol  = (confSnap.zzDir > 0) ? InpColBoxUp  : InpColBoxDn;
   const color fanCol  = (confSnap.zzDir > 0) ? InpColFanUp  : InpColFanDn;
   const int digits    = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   // 1. Dark Muted q25..q75 Target Boxes (Branch-B)
   if(InpShowTargetBoxes)
   {{
      const string box1 = GNZZ_PREFIX + "PROJ_BOX1";
      const datetime b1R = (tP1_75 > tP1_25) ? tP1_75 : (datetime)((long)tP1_25 + 900);
      if(ObjectCreate(0, box1, OBJ_RECTANGLE, 0, tP1_25, gP1Q25Px, b1R, gP1Q75Px))
      {{
         ObjectSetInteger(0, box1, OBJPROP_COLOR, InpFillTargetBoxes ? boxCol : mainCol);
         ObjectSetInteger(0, box1, OBJPROP_STYLE, STYLE_DOT);
         ObjectSetInteger(0, box1, OBJPROP_WIDTH, 1);
         ObjectSetInteger(0, box1, OBJPROP_FILL, InpFillTargetBoxes);
         ObjectSetInteger(0, box1, OBJPROP_BACK, true);
         ObjectSetInteger(0, box1, OBJPROP_SELECTABLE, false);
      }}
      const string box2 = GNZZ_PREFIX + "PROJ_BOX2";
      const datetime b2R = (tP2_75 > tP2_25) ? tP2_75 : (datetime)((long)tP2_25 + 900);
      if(ObjectCreate(0, box2, OBJ_RECTANGLE, 0, tP2_25, gP2Q25Px, b2R, gP2Q75Px))
      {{
         ObjectSetInteger(0, box2, OBJPROP_COLOR, InpFillTargetBoxes ? boxCol : mainCol);
         ObjectSetInteger(0, box2, OBJPROP_STYLE, STYLE_DOT);
         ObjectSetInteger(0, box2, OBJPROP_WIDTH, 1);
         ObjectSetInteger(0, box2, OBJPROP_FILL, InpFillTargetBoxes);
         ObjectSetInteger(0, box2, OBJPROP_BACK, true);
         ObjectSetInteger(0, box2, OBJPROP_SELECTABLE, false);
      }}
   }}

   // 2. Bimodal Two-Branch Gaussian-Copula Correlated Fan
   gFanTurnCnt = 0;
   gFanExtCnt  = 0;
   if(InpShowFan && InpFanPaths > 0)
   {{
      const int nTot  = MathMax(1, MathMin(60, InpFanPaths));
      const int nTurn = MathMax(0, MathMin(nTot, (int)MathRound((double)nTot * pTurn)));
      const int nExt  = nTot - nTurn;
      gFanTurnCnt = nTurn;
      gFanExtCnt  = nExt;

      const double turnC11 = MathSqrt(MathMax(1e-6, 1.0 - gRhoTurn * gRhoTurn));

      // Branch A: Immediate Turn paths (Amber/Gold)
      for(int k = 1; k <= nTurn; k++)
      {{
         const double z0 = InvNormCdf(HaltonSeq(k, 2));
         const double z1 = InvNormCdf(HaltonSeq(k, 3));
         const double uL2 = NormCdf(z0);
         const double uB2 = NormCdf(gRhoTurn * z0 + turnC11 * z1);

         const double sLeg2 = SampleFromQuartiles(uL2, l2_25, l2_50, l2_75, kMinLeg2);
         const double sLb2  = SampleFromQuartiles(uB2, lb2_25, lb2_50, lb2_75, 0.0);
         const int sb2 = MathMax(1, MathMin(600, (int)MathRound(MathExp(sLb2) - 1.0)));

         const double fp2   = extPx - d * sLeg2 * at;
         const datetime ft2 = (datetime)((long)tConf + (long)sb2 * 900);
         const string ftName = GNZZ_PREFIX + "FAN_T_" + IntegerToString(k);
         if(ObjectCreate(0, ftName, OBJ_TREND, 0, tAnchor, extPx, ft2, fp2))
         {{
            ObjectSetInteger(0, ftName, OBJPROP_COLOR, InpColTurnFan);
            ObjectSetInteger(0, ftName, OBJPROP_STYLE, STYLE_DOT);
            ObjectSetInteger(0, ftName, OBJPROP_WIDTH, 1);
            ObjectSetInteger(0, ftName, OBJPROP_RAY_RIGHT, false);
            ObjectSetInteger(0, ftName, OBJPROP_BACK, true);
            ObjectSetInteger(0, ftName, OBJPROP_SELECTABLE, false);
         }}
      }}

      // Branch B: Extending + Reversing correlated paths (Gaussian Copula 4x4)
      for(int k = 1; k <= nExt; k++)
      {{
         const double z0 = InvNormCdf(HaltonSeq(k, 2));
         const double z1 = InvNormCdf(HaltonSeq(k, 3));
         const double z2 = InvNormCdf(HaltonSeq(k, 5));
         const double z3 = InvNormCdf(HaltonSeq(k, 7));

         const double uExt  = NormCdf(gCholExt[0]  * z0);
         const double uB1   = NormCdf(gCholExt[4]  * z0 + gCholExt[5]  * z1);
         const double uLeg2 = NormCdf(gCholExt[8]  * z0 + gCholExt[9]  * z1 + gCholExt[10] * z2);
         const double uB2   = NormCdf(gCholExt[12] * z0 + gCholExt[13] * z1 + gCholExt[14] * z2 + gCholExt[15] * z3);

         const double sExt  = SampleFromQuartiles(uExt,  e25, e50, e75, 0.0);
         const double sLb1  = SampleFromQuartiles(uB1,   lb1_25, lb1_50, lb1_75, 0.0);
         const double sLeg2 = SampleFromQuartiles(uLeg2, l2_25, l2_50, l2_75, kMinLeg2);
         const double sLb2  = SampleFromQuartiles(uB2,   lb2_25, lb2_50, lb2_75, 0.0);

         const int sb1 = MathMax(1, MathMin(600, (int)MathRound(MathExp(sLb1) - 1.0)));
         const int sb2 = MathMax(1, MathMin(600, (int)MathRound(MathExp(sLb2) - 1.0)));

         const double fp1   = extPx + d * sExt * at;
         const double fp2   = fp1   - d * sLeg2 * at;
         const datetime ft1 = (datetime)((long)tConf + (long)sb1 * 900);
         const datetime ft2 = (datetime)((long)ft1   + (long)sb2 * 900);

         const string f1 = GNZZ_PREFIX + "FAN_EA_" + IntegerToString(k);
         if(ObjectCreate(0, f1, OBJ_TREND, 0, tAnchor, extPx, ft1, fp1))
         {{
            ObjectSetInteger(0, f1, OBJPROP_COLOR, fanCol);
            ObjectSetInteger(0, f1, OBJPROP_STYLE, STYLE_DOT);
            ObjectSetInteger(0, f1, OBJPROP_WIDTH, 1);
            ObjectSetInteger(0, f1, OBJPROP_RAY_RIGHT, false);
            ObjectSetInteger(0, f1, OBJPROP_BACK, true);
            ObjectSetInteger(0, f1, OBJPROP_SELECTABLE, false);
         }}
         const string f2 = GNZZ_PREFIX + "FAN_EB_" + IntegerToString(k);
         if(ObjectCreate(0, f2, OBJ_TREND, 0, ft1, fp1, ft2, fp2))
         {{
            ObjectSetInteger(0, f2, OBJPROP_COLOR, fanCol);
            ObjectSetInteger(0, f2, OBJPROP_STYLE, STYLE_DOT);
            ObjectSetInteger(0, f2, OBJPROP_WIDTH, 1);
            ObjectSetInteger(0, f2, OBJPROP_RAY_RIGHT, false);
            ObjectSetInteger(0, f2, OBJPROP_BACK, true);
            ObjectSetInteger(0, f2, OBJPROP_SELECTABLE, false);
         }}
      }}
   }}

   // 3. Foreground Anchor Marker + Branch-B Median + Branch-A Immediate Turn Median
   const string ancDot = GNZZ_PREFIX + "PROJ_ANCHOR";
   if(ObjectCreate(0, ancDot, OBJ_ARROW, 0, tAnchor, extPx))
   {{
      ObjectSetInteger(0, ancDot, OBJPROP_ARROWCODE, 159);
      ObjectSetInteger(0, ancDot, OBJPROP_COLOR, mainCol);
      ObjectSetInteger(0, ancDot, OBJPROP_WIDTH, 2);
      ObjectSetInteger(0, ancDot, OBJPROP_SELECTABLE, false);
   }}

   const string leg1 = GNZZ_PREFIX + "PROJ_LEG1";
   if(ObjectCreate(0, leg1, OBJ_TREND, 0, tAnchor, extPx, tP1_50, p1_50))
   {{
      ObjectSetInteger(0, leg1, OBJPROP_COLOR, mainCol);
      ObjectSetInteger(0, leg1, OBJPROP_STYLE, STYLE_SOLID);
      ObjectSetInteger(0, leg1, OBJPROP_WIDTH, 3);
      ObjectSetInteger(0, leg1, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, leg1, OBJPROP_BACK, false);
      ObjectSetInteger(0, leg1, OBJPROP_SELECTABLE, false);
   }}

   const string leg2 = GNZZ_PREFIX + "PROJ_LEG2";
   if(ObjectCreate(0, leg2, OBJ_TREND, 0, tP1_50, p1_50, tP2_50, p2_50))
   {{
      ObjectSetInteger(0, leg2, OBJPROP_COLOR, mainCol);
      ObjectSetInteger(0, leg2, OBJPROP_STYLE, STYLE_DASH);
      ObjectSetInteger(0, leg2, OBJPROP_WIDTH, 2);
      ObjectSetInteger(0, leg2, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, leg2, OBJPROP_BACK, false);
      ObjectSetInteger(0, leg2, OBJPROP_SELECTABLE, false);
   }}

   if(InpShowTurnBranch && pTurn >= 0.25)
   {{
      const string tLeg = GNZZ_PREFIX + "PROJ_TURN";
      if(ObjectCreate(0, tLeg, OBJ_TREND, 0, tAnchor, extPx, tTurn2, turnP2_50))
      {{
         ObjectSetInteger(0, tLeg, OBJPROP_COLOR, InpColTurnBranch);
         ObjectSetInteger(0, tLeg, OBJPROP_STYLE, STYLE_DASHDOT);
         ObjectSetInteger(0, tLeg, OBJPROP_WIDTH, 2);
         ObjectSetInteger(0, tLeg, OBJPROP_RAY_RIGHT, false);
         ObjectSetInteger(0, tLeg, OBJPROP_BACK, false);
         ObjectSetInteger(0, tLeg, OBJPROP_SELECTABLE, false);
      }}
      const string tLbl = GNZZ_PREFIX + "PROJ_TLBL";
      if(ObjectCreate(0, tLbl, OBJ_TEXT, 0, tTurn2, turnP2_50))
      {{
         ObjectSetString(0, tLbl, OBJPROP_TEXT,
                         StringFormat(" TurnNow(%.0f%%) %s", pTurn * 100.0, DoubleToString(turnP2_50, digits)));
         ObjectSetString(0, tLbl, OBJPROP_FONT, "Consolas");
         ObjectSetInteger(0, tLbl, OBJPROP_FONTSIZE, MathMax(7, InpHudFontSize - 1));
         ObjectSetInteger(0, tLbl, OBJPROP_COLOR, InpColTurnBranch);
         ObjectSetInteger(0, tLbl, OBJPROP_ANCHOR, (d > 0.0) ? ANCHOR_LEFT_UPPER : ANCHOR_LEFT_LOWER);
         ObjectSetInteger(0, tLbl, OBJPROP_SELECTABLE, false);
      }}
   }}

   // 4. Target Price Labels
   const string lbl1 = GNZZ_PREFIX + "PROJ_LBL1";
   if(ObjectCreate(0, lbl1, OBJ_TEXT, 0, tP1_50, p1_50))
   {{
      ObjectSetString(0, lbl1, OBJPROP_TEXT,
                      StringFormat(" P_next %s (+%.1fA, %db)", DoubleToString(p1_50, digits), e50, b1_50));
      ObjectSetString(0, lbl1, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, lbl1, OBJPROP_FONTSIZE, MathMax(7, InpHudFontSize - 1));
      ObjectSetInteger(0, lbl1, OBJPROP_COLOR, InpColLabelTxt);
      ObjectSetInteger(0, lbl1, OBJPROP_ANCHOR, (d > 0.0) ? ANCHOR_LEFT_LOWER : ANCHOR_LEFT_UPPER);
      ObjectSetInteger(0, lbl1, OBJPROP_SELECTABLE, false);
   }}

   const string lbl2 = GNZZ_PREFIX + "PROJ_LBL2";
   if(ObjectCreate(0, lbl2, OBJ_TEXT, 0, tP2_50, p2_50))
   {{
      ObjectSetString(0, lbl2, OBJPROP_TEXT,
                      StringFormat(" P_next2 %s (-%.1fA, %db)", DoubleToString(p2_50, digits), l2_50, b2_50));
      ObjectSetString(0, lbl2, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, lbl2, OBJPROP_FONTSIZE, MathMax(7, InpHudFontSize - 1));
      ObjectSetInteger(0, lbl2, OBJPROP_COLOR, InpColLabelTxt);
      ObjectSetInteger(0, lbl2, OBJPROP_ANCHOR, (d > 0.0) ? ANCHOR_LEFT_UPPER : ANCHOR_LEFT_LOWER);
      ObjectSetInteger(0, lbl2, OBJPROP_SELECTABLE, false);
   }}

   const datetime confUtc = ServerToUtc(tConf);
   PrintFormat("GNZZv2 Locked [%s] @ %s UTC | P(Turn)=%.1f%% | Fan=%dT/%dE | H1=%s | P_next=%.2f | P_next2=%.2f",
               (confSnap.zzDir > 0) ? "UP" : "DN",
               TimeToString(confUtc, TIME_DATE | TIME_MINUTES),
               pTurn * 100.0, gFanTurnCnt, gFanExtCnt, (h1Align > 0.0) ? "ALIGN" : "CNTR", p1_50, p2_50);
   return true;
}}

//+------------------------------------------------------------------+
//| Update Live MidLeg P(Turned) (HUD only — NEVER repaints lines!)  |
//+------------------------------------------------------------------+
void UpdateMidLegMonitor(const MqlRates &m15[], const ZzSnapshot &liveSnap)
{{
   gLivePullbackFrac = liveSnap.pullbackFrac;
   gBarsSinceConfirm = MathMax(0, liveSnap.barIdx - liveSnap.confirmBar);

   if(liveSnap.pullbackFrac >= 0.30 && liveSnap.barIdx > liveSnap.confirmBar)
   {{
      vectorf feat(64), out(15);
      string tmpErr = "";
      double a1 = 0.0, a2 = 0.0, a3 = 1.0;
      if(BuildNextZzV2Features(m15, liveSnap, feat, tmpErr, a1, a2, a3) &&
         OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, feat, out))
      {{
         gMidLegActive = true;
         gMidProbTurn  = BlendedProb((double)out[2], feat, gLrW_MidTurn, gLrB_MidTurn, gPlattA_MidTurn, gPlattB_MidTurn);
         return;
      }}
   }}
   gMidLegActive = false;
   gMidProbTurn  = 0.0;
}}

//+------------------------------------------------------------------+
//| HUD Helper (4-Corner Support + Warm-Up Diagnostic Display)       |
//+------------------------------------------------------------------+
void SetHudRow(const int rowIdx, const string txt, const color col, const int totalRows)
{{
   const string name = GNZZ_PREFIX + "HUD_R" + IntegerToString(rowIdx);
   const int rowH = InpHudFontSize + 7;
   const int panelW = 435;
   const int panelH = totalRows * rowH + 18;
   const bool isRight = (InpHudCorner == CORNER_RIGHT_UPPER || InpHudCorner == CORNER_RIGHT_LOWER);
   const bool isLower = (InpHudCorner == CORNER_LEFT_LOWER  || InpHudCorner == CORNER_RIGHT_LOWER);

   const int xPos = isRight ? (panelW + 2) : 18;
   const int yPos = isLower ? (panelH + 14 - rowIdx * rowH) : (30 + rowIdx * rowH);

   if(ObjectFind(0, name) < 0)
   {{
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, InpHudCorner);
      ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_LEFT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_XDISTANCE, xPos);
      ObjectSetInteger(0, name, OBJPROP_YDISTANCE, yPos);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, InpHudFontSize);
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 11);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   }}
   ObjectSetString(0, name, OBJPROP_TEXT, txt);
   ObjectSetInteger(0, name, OBJPROP_COLOR, col);
}}

void UpdateHud()
{{
   if(!InpShowHud) return;
   const int totalRows = 10;
   const int rowH = InpHudFontSize + 7;
   const int panelW = 435;
   const int panelH = totalRows * rowH + 18;
   const bool isRight = (InpHudCorner == CORNER_RIGHT_UPPER || InpHudCorner == CORNER_RIGHT_LOWER);
   const bool isLower = (InpHudCorner == CORNER_LEFT_LOWER  || InpHudCorner == CORNER_RIGHT_LOWER);

   const string bgName = GNZZ_PREFIX + "HUD_BG";
   if(ObjectFind(0, bgName) < 0)
   {{
      ObjectCreate(0, bgName, OBJ_RECTANGLE_LABEL, 0, 0, 0);
      ObjectSetInteger(0, bgName, OBJPROP_CORNER, InpHudCorner);
      ObjectSetInteger(0, bgName, OBJPROP_XDISTANCE, isRight ? (panelW + 10) : 10);
      ObjectSetInteger(0, bgName, OBJPROP_YDISTANCE, isLower ? (panelH + 22) : 22);
      ObjectSetInteger(0, bgName, OBJPROP_XSIZE, panelW);
      ObjectSetInteger(0, bgName, OBJPROP_YSIZE, panelH);
      ObjectSetInteger(0, bgName, OBJPROP_BGCOLOR, C'16,20,26');
      ObjectSetInteger(0, bgName, OBJPROP_BORDER_TYPE, BORDER_FLAT);
      ObjectSetInteger(0, bgName, OBJPROP_COLOR, clrDimGray);
      ObjectSetInteger(0, bgName, OBJPROP_BACK, false);
      ObjectSetInteger(0, bgName, OBJPROP_ZORDER, 10);
      ObjectSetInteger(0, bgName, OBJPROP_SELECTABLE, false);
   }}

   if(!gHasProjection)
   {{
      SetHudRow(0, "GOLD ML NEXT ZIGZAG v2 (64F | HURDLE | BIMODAL)", clrGold, totalRows);
      SetHudRow(1, "Status  : Warming up history...", clrOrange, totalRows);
      SetHudRow(2, "Detail  : " + gStatusReason, clrSilver, totalRows);
      SetHudRow(3, StringFormat("Bars    : M15=%d | H1=%d | D1=%d",
                                Bars(_Symbol, PERIOD_M15), Bars(_Symbol, PERIOD_H1),
                                Bars(_Symbol, PERIOD_D1)), clrLightSkyBlue, totalRows);
      for(int r = 4; r < totalRows; r++) SetHudRow(r, "", clrDarkGray, totalRows);
      return;
   }}

   const int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   const color dirCol = (gProjDir > 0) ? InpColProjUp : InpColProjDn;
   const string dirTxt = (gProjDir > 0) ? "UP LEG" : "DOWN LEG";
   const double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   const datetime confUtc = ServerToUtc(gProjConfirmTime);

   string midTxt = StringFormat("MidLeg  : Wait (PB %.0f%% < 30%%)", gLivePullbackFrac * 100.0);
   color midCol = clrSilver;
   if(gMidLegActive)
   {{
      midTxt = StringFormat("MidLeg  : P(Turn)=%.1f%% (PB %.0f%%)", gMidProbTurn * 100.0, gLivePullbackFrac * 100.0);
      midCol = (gMidProbTurn >= 0.50) ? clrOrange : clrLightGreen;
   }}

   SetHudRow(0, "GOLD ML NEXT ZIGZAG v2 (64F | HURDLE | BIMODAL)", clrGold, totalRows);
   SetHudRow(1, StringFormat("Active  : %s | H1=%s | AheadD1=%+.1fA",
                             dirTxt, (gLastH1Align > 0.0) ? "ALIGN" : "COUNTER", gLastAheadD1), dirCol, totalRows);
   SetHudRow(2, StringFormat("OnConf  : P(Turn)=%.1f%% | P(Ext>=2A)=%.1f%% [Platt]",
                             gConfProbTurn * 100.0, gConfProbBigExt * 100.0), clrWhite, totalRows);
   SetHudRow(3, midTxt, midCol, totalRows);
   SetHudRow(4, StringFormat("BranchB : P_next %s [%.1f..%.1f] (~%db)",
                             DoubleToString(gP1Q50Px, digits), gP1Q25Px, gP1Q75Px, gB1Q50), dirCol, totalRows);
   SetHudRow(5, StringFormat("        : P_next2 %s [%.1f..%.1f] (~%db)",
                             DoubleToString(gP2Q50Px, digits), gP2Q25Px, gP2Q75Px, gB2Q50), clrWhite, totalRows);
   SetHudRow(6, StringFormat("BranchA : TurnNow %s | Fan: %d Turn / %d Ext",
                             DoubleToString(gTurnP2Q50Px, digits), gFanTurnCnt, gFanExtCnt), InpColTurnBranch, totalRows);
   SetHudRow(7, StringFormat("Anchor  : %s | Now: %s | VolClk=%.2fx",
                             DoubleToString(gProjAnchorPx, digits), DoubleToString(bid, digits), gLastVolAccel), clrSilver, totalRows);
   SetHudRow(8, StringFormat("Elapsed : %d M15 bars since confirm (ATR14=%s)",
                             gBarsSinceConfirm, DoubleToString(gProjAtr14, digits)), clrLightSkyBlue, totalRows);
   SetHudRow(9, StringFormat("Locked@ : %s UTC (Zero Repaint)", TimeToString(confUtc, TIME_DATE | TIME_MINUTES)), clrDarkGray, totalRows);
}}

//+------------------------------------------------------------------+
//| Refresh Causal ZigZag & Update Locked/Live Projections           |
//+------------------------------------------------------------------+
void ProcessClosedM15Bar(const bool forceRedraw)
{{
   MqlRates m15[];
   const int copied = SafeCopyRates(PERIOD_M15, 1, 1200, false, m15);
   if(copied < 60)
   {{
      SetStatusOnce(StringFormat("Waiting M15 bars (%d / 60, avail=%d)", copied, Bars(_Symbol, PERIOD_M15)));
      UpdateHud();
      ChartRedraw(0);
      return;
   }}

   ZzPivot pivots[];
   ZzSnapshot confSnap, liveSnap;
   const bool zzReady = RunCausalZigZag(m15, copied, MathMax(1.0, InpZzAtrMult), pivots, confSnap, liveSnap);
   DrawPastZigZag(pivots, liveSnap);

   if(!zzReady)
   {{
      SetStatusOnce(StringFormat("Waiting >=4 ZigZag pivots (have %d in %d M15 bars)", ArraySize(pivots), copied));
      UpdateHud();
      ChartRedraw(0);
      return;
   }}

   if(forceRedraw || !gHasProjection || confSnap.confirmTime != gLockedConfirmTime)
      UpdateLockedProjection(m15, confSnap);

   UpdateMidLegMonitor(m15, liveSnap);
   UpdateHud();
   ChartRedraw(0);
}}

int OnInit()
{{
   ObjectsDeleteAll(0, GNZZ_PREFIX);
   if(!InitZzV2Onnx()) return INIT_FAILED;

   gHasProjection     = false;
   gLockedConfirmTime = 0;
   gStatusReason      = "Initializing...";
   gLastDiagPrinted   = "";
   gLastClosedM15     = 0;

   ProcessClosedM15Bar(true);
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   if(gOnnxHandle != INVALID_HANDLE)
   {{
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
   }}
   ObjectsDeleteAll(0, GNZZ_PREFIX);
   Comment("");
}}

void OnTick()
{{
   const datetime curClosed = iTime(_Symbol, PERIOD_M15, 1);
   if(curClosed <= 0) return;

   if(curClosed != gLastClosedM15)
   {{
      gLastClosedM15 = curClosed;
      ProcessClosedM15Bar(!gHasProjection);
   }}
   else
   {{
      const datetime now = TimeCurrent();
      if(now != gLastHudRedraw && (!MQLInfoInteger(MQL_TESTER) || MQLInfoInteger(MQL_VISUAL_MODE)))
      {{
         gLastHudRedraw = now;
         UpdateHud();
      }}
   }}
}}
//+------------------------------------------------------------------+
'''

    full_src = mq5_head + mq5_body
    os.makedirs(os.path.dirname(OUT_LOCAL), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_EA), exist_ok=True)
    with open(OUT_LOCAL, "w", encoding="utf-8") as f:
        f.write(full_src)
    with open(OUT_EA, "w", encoding="utf-8") as f:
        f.write(full_src)

    print(f"Generated {OUT_LOCAL}: {len(full_src):,} bytes, {len(full_src.splitlines()):,} lines")
    print(f"Synced to {OUT_EA}")


if __name__ == "__main__":
    main()
