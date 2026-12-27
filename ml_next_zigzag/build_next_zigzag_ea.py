#!/usr/bin/env python3
"""
Generate self-contained, display-only MT5 EA `Gold_NextZigZag_ML_Radar.mq5`
with embedded 15-model ONNX bytecode (no #resource, no external files, no trading calls).
v1.10: Fixed Strategy Tester Visual Mode history clamping, warm-up fallback,
       diagnostic HUD/logging, and clean dark-tinted visual styling.
"""
import json
import os

DIR = "/root/gold_21yr_lab/ml_next_zigzag"
ONNX_PATH = os.path.join(DIR, "zz_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "zz_onnx_embed.json")
OUT_LOCAL = os.path.join(DIR, "Gold_NextZigZag_ML_Radar.mq5")
OUT_EA = "/storage/emulated/0/Download/EA/Gold_NextZigZag_ML_Radar.mq5"


def format_bytes_array(raw_bytes: bytes, per_line: int = 128) -> str:
    lines = [f"const uchar gZzOnnxBytes[{len(raw_bytes)}] =", "{"]
    n = len(raw_bytes)
    for off in range(0, n, per_line):
        chunk = ",".join(str(b) for b in raw_bytes[off : off + per_line])
        comma = "," if off + per_line < n else ""
        lines.append(f"   {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def main():
    with open(ONNX_PATH, "rb") as f:
        raw_bytes = f.read()
    with open(EMBED_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert len(raw_bytes) == meta["n_bytes"], "ONNX byte size mismatch"
    assert meta["n_features"] == 41, "Expected 41 features"
    assert meta["n_outputs"] == 15, "Expected 15 outputs"

    bytes_block = format_bytes_array(raw_bytes, per_line=128)
    probe_x_str = ",".join(f"(float){v:.9g}" for v in meta["probe_x"])
    probe_y_str = ",".join(f"{v:.9g}" for v in meta["probe_y"])

    mq5_head = f'''//+------------------------------------------------------------------+
//|                                     Gold_NextZigZag_ML_Radar.mq5 |
//|   ML Next ZigZag (M15 4.0-ATR) + Multi-Path Fan (Display-Only)   |
//|   Trained strictly on 2004-2019 IS | OOS 2020-2026 verified      |
//+------------------------------------------------------------------+
#property copyright "Gold 21Yr Lab"
#property version   "1.10"
#property strict
#property description "Gold M15 ML Next ZigZag Predictor + Multi-Path Fan (Display-Only, Embedded ONNX)"
#property description "Locks 2-leg future ZigZag projection (P_next -> P_next2) per confirmed leg."

//--- User Inputs
input double           InpZzAtrMult       = 4.0;               // Causal ZigZag Threshold (x M15 ATR14)
input int              InpHistoryPivots   = 12;                // Past Confirmed ZigZag Legs Drawn
input int              InpFanPaths        = 18;                // Future Multi-Path Fan Count (0 = Off)
input bool             InpShowFan         = true;              // Draw Multi-Path Future ZigZag Fan
input bool             InpShowTargetBoxes = true;              // Draw q25..q75 Target Boxes
input bool             InpFillTargetBoxes = true;              // Fill Target Boxes (Dark Muted Tint)
input bool             InpShowPastZigZag  = true;              // Draw Confirmed Causal Past ZigZag
input int              InpWinterUtcOffset = 2;                 // Broker UTC Offset in US Winter (EST = +2)
input bool             InpAutoUsDst       = true;              // Auto +1h During US DST (2nd Sun Mar -> 1st Sun Nov)
input bool             InpShowHud         = true;              // Show HUD Dashboard
input ENUM_BASE_CORNER InpHudCorner       = CORNER_LEFT_UPPER; // HUD Corner Position
input int              InpHudFontSize     = 9;                 // HUD Font Size
input color            InpColPastZz       = clrGold;           // Past Confirmed ZigZag Line Color
input color            InpColLiveLeg      = clrKhaki;          // Current Developing Leg Color
input color            InpColProjUp       = clrDeepSkyBlue;    // Projected Next ZigZag (Active Leg UP)
input color            InpColProjDn       = clrTomato;         // Projected Next ZigZag (Active Leg DN)
input color            InpColBoxUp        = C'14,38,56';       // Target Box Tint (UP Leg, Dark Muted)
input color            InpColBoxDn        = C'52,20,14';       // Target Box Tint (DN Leg, Dark Muted)
input color            InpColFanUp        = C'38,76,108';      // Multi-Path Fan Color (UP Leg)
input color            InpColFanDn        = C'118,52,32';      // Multi-Path Fan Color (DN Leg)
input color            InpColLabelTxt     = clrWhite;          // Target Label Text Color

//--- Embedded ONNX Bundle (15 LightGBM Models, 41 Features -> 15 Outputs)
//--- sha256: {meta["sha256"]}
{bytes_block}

//--- Structs for Causal ZigZag State Machine
struct ZzPivot
{{
   int      bar;
   datetime time;
   double   px;
   int      dir;        // +1 = Pivot High, -1 = Pivot Low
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
int      gB1Q50             = 0;
int      gB2Q50             = 0;

//--- Live MidLeg Monitor State
bool     gMidLegActive      = false;
double   gMidProbTurn       = 0.0;
double   gLivePullbackFrac  = 0.0;
int      gBarsSinceConfirm  = 0;

const string GNZZ_PREFIX = "GNZZ_";
'''

    mq5_body = f'''
//+------------------------------------------------------------------+
//| Helper: Sigmoid with overflow guard                              |
//+------------------------------------------------------------------+
double SigmoidSafe(const double m)
{{
   if(m >= 0.0) return 1.0 / (1.0 + MathExp(-m));
   const double e = MathExp(m);
   return e / (1.0 + e);
}}

//+------------------------------------------------------------------+
//| Helper: Clip to [lo, hi]                                         |
//+------------------------------------------------------------------+
double ClipRange(const double v, const double lo, const double hi)
{{
   if(v < lo) return lo;
   if(v > hi) return hi;
   return v;
}}

//+------------------------------------------------------------------+
//| Helper: Halton low-discrepancy sequence in (0, 1)                |
//+------------------------------------------------------------------+
double HaltonSeq(int index, const int base)
{{
   double f = 1.0;
   double r = 0.0;
   while(index > 0)
   {{
      f /= (double)base;
      r += f * (double)(index % base);
      index /= base;
   }}
   return r;
}}

//+------------------------------------------------------------------+
//| Helper: Piecewise quantile interpolation from (q25, q50, q75)    |
//+------------------------------------------------------------------+
double SampleFromQuartiles(const double uRaw, const double q25, const double q50,
                           const double q75, const double loClamp)
{{
   const double u = ClipRange(uRaw, 0.05, 0.95);
   double val = q50;
   if(u < 0.25)
   {{
      const double slope = MathMax(0.05, q50 - q25) / 0.25;
      val = q25 - (0.25 - u) * slope;
   }}
   else if(u < 0.50)
   {{
      val = q25 + ((u - 0.25) / 0.25) * (q50 - q25);
   }}
   else if(u < 0.75)
   {{
      val = q50 + ((u - 0.50) / 0.25) * (q75 - q50);
   }}
   else
   {{
      const double slope = MathMax(0.05, q75 - q50) / 0.25;
      val = q75 + (u - 0.75) * slope;
   }}
   return MathMax(loClamp, val);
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
   {{
      // Fallback retry with smaller chunk if tester history cache is still syncing
      copied = CopyRates(_Symbol, tf, startPos, MathMin(req, 200), outArr);
   }}
   return copied;
}}

//+------------------------------------------------------------------+
//| Helper: Log status change once (avoids spamming Journal)         |
//+------------------------------------------------------------------+
void SetStatusOnce(const string msg)
{{
   gStatusReason = msg;
   if(msg != gLastDiagPrinted)
   {{
      gLastDiagPrinted = msg;
      Print("Gold NextZigZag ML Radar [Status]: ", msg);
   }}
}}

//+------------------------------------------------------------------+
//| Helper: US Daylight Saving Time check (NY + 7h broker server)    |
//+------------------------------------------------------------------+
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

//+------------------------------------------------------------------+
//| Helper: Convert Broker Server Time -> UTC                        |
//+------------------------------------------------------------------+
datetime ServerToUtc(const datetime srvTime)
{{
   int offsetH = InpWinterUtcOffset;
   if(InpAutoUsDst && IsUsDstServer(srvTime)) offsetH += 1;
   return (datetime)((long)srvTime - (long)offsetH * 3600);
}}

//+------------------------------------------------------------------+
//| Helper: SMA ATR on chronological MqlRates[0..n-1] at bar idx     |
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

//+------------------------------------------------------------------+
//| Helper: SMA ATR on Series MqlRates[0..total-1] at shift idx      |
//+------------------------------------------------------------------+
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

//+------------------------------------------------------------------+
//| Helper: EMA (adjust=False) on chronological array up to idx      |
//+------------------------------------------------------------------+
double ComputeEmaChrono(const MqlRates &bars[], const int idx, const int span)
{{
   const int start = MathMax(0, idx - MathMax(span * 3, 250));
   const double alpha = 2.0 / ((double)span + 1.0);
   double ema = bars[start].close;
   for(int b = start + 1; b <= idx; b++)
      ema = alpha * bars[b].close + (1.0 - alpha) * ema;
   return ema;
}}

//+------------------------------------------------------------------+
//| Helper: EMA (adjust=False) on series array down to idx           |
//+------------------------------------------------------------------+
double ComputeEmaSeries(const MqlRates &bars[], const int idx, const int span, const int totalBars)
{{
   const int start = MathMin(totalBars - 1, idx + MathMax(span * 3, 250));
   const double alpha = 2.0 / ((double)span + 1.0);
   double ema = bars[start].close;
   for(int b = start - 1; b >= idx; b--)
      ema = alpha * bars[b].close + (1.0 - alpha) * ema;
   return ema;
}}

//+------------------------------------------------------------------+
//| Helper: Wilder RSI (ewm alpha=1/p) on chronological array        |
//+------------------------------------------------------------------+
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
      const double up = (d > 0.0) ? d : 0.0;
      const double dn = (d < 0.0) ? -d : 0.0;
      avgUp = alpha * up + (1.0 - alpha) * avgUp;
      avgDn = alpha * dn + (1.0 - alpha) * avgDn;
   }}
   if(avgDn <= 1e-12) return 100.0;
   const double rs = avgUp / avgDn;
   return 100.0 - (100.0 / (1.0 + rs));
}}

//+------------------------------------------------------------------+
//| Initialize ONNX Model & Run Startup Self-Check Probe             |
//+------------------------------------------------------------------+
bool InitZzOnnx()
{{
   if(gOnnxHandle != INVALID_HANDLE)
   {{
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
   }}
   ResetLastError();
   gOnnxHandle = OnnxCreateFromBuffer(gZzOnnxBytes, ONNX_USE_CPU_ONLY);
   if(gOnnxHandle == INVALID_HANDLE)
   {{
      Print("Gold NextZigZag ML Radar: OnnxCreateFromBuffer failed | err=", GetLastError());
      return false;
   }}
   const long inShape[2]  = {{1, 41}};
   const long outShape[2] = {{1, 15}};
   if(!OnnxSetInputShape(gOnnxHandle, 0, inShape) ||
      !OnnxSetOutputShape(gOnnxHandle, 0, outShape))
   {{
      Print("Gold NextZigZag ML Radar: OnnxSetShape failed | err=", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   const float probeX[41] = {{{probe_x_str}}};
   const double expectedY[15] = {{{probe_y_str}}};

   vectorf vx(41), vy(15);
   for(int i = 0; i < 41; i++) vx[i] = probeX[i];

   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, vx, vy))
   {{
      Print("Gold NextZigZag ML Radar: Startup probe OnnxRun failed | err=", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   double maxDiff = 0.0;
   for(int j = 0; j < 15; j++)
      maxDiff = MathMax(maxDiff, MathAbs((double)vy[j] - expectedY[j]));

   if(!MathIsValidNumber(maxDiff) || maxDiff > 1e-4)
   {{
      Print("Gold NextZigZag ML Radar: Startup probe mismatch | diff=", DoubleToString(maxDiff, 8));
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   Print("Gold NextZigZag ML Radar: ONNX Ready (15 models, self_check_diff=",
         DoubleToString(maxDiff, 8), ", probe P(Turn)=",
         DoubleToString(SigmoidSafe((double)vy[0]) * 100.0, 2), "%)");
   return true;
}}

//+------------------------------------------------------------------+
//| Causal M15 ATR-ZigZag State Machine (Exact match to Python)      |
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
            pivots[pIdx].bar = extBar;
            pivots[pIdx].time = m15[extBar].time;
            pivots[pIdx].px = extPx;
            pivots[pIdx].dir = 1;
            pivots[pIdx].confirmBar = t;

            const int lIdx = ArraySize(legHist);
            ArrayResize(legHist, lIdx + 1);
            legHist[lIdx].legAtr = legSizeAtr;
            legHist[lIdx].legBars = legDur;
            legHist[lIdx].pivPx = extPx;
            legHist[lIdx].pivDir = 1;

            curDir = -1;
            pivBar = extBar;
            pivPx = extPx;
            extBar = t;
            extPx = lt;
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
            pivots[pIdx].bar = extBar;
            pivots[pIdx].time = m15[extBar].time;
            pivots[pIdx].px = extPx;
            pivots[pIdx].dir = -1;
            pivots[pIdx].confirmBar = t;

            const int lIdx = ArraySize(legHist);
            ArrayResize(legHist, lIdx + 1);
            legHist[lIdx].legAtr = legSizeAtr;
            legHist[lIdx].legBars = legDur;
            legHist[lIdx].pivPx = extPx;
            legHist[lIdx].pivDir = -1;

            curDir = 1;
            pivBar = extBar;
            pivPx = extPx;
            extBar = t;
            extPx = ht;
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
         const double pl3Atr  = legHist[nh - 3].legAtr;
         const int    pl3Bars = legHist[nh - 3].legBars;
         const double px3     = legHist[nh - 3].pivPx;

         const double structBreak = (curDir == -1) ? ((px1 - px3) / at) : ((px3 - px1) / at);
         const double curLegAtr   = (double)curDir * (extPx - pivPx) / at;
         const double pbAtr       = MathMax(0.0, (double)curDir * (extPx - ct) / at);

         ZzSnapshot snap;
         snap.valid          = true;
         snap.barIdx         = t;
         snap.barTime        = m15[t].time;
         snap.zzDir          = curDir;
         snap.pivBar         = pivBar;
         snap.pivTime        = m15[pivBar].time;
         snap.pivPx          = pivPx;
         snap.extBar         = extBar;
         snap.extTime        = m15[extBar].time;
         snap.extPx          = extPx;
         snap.confirmBar     = confirmBar;
         snap.confirmTime    = m15[confirmBar].time;
         snap.atr14          = at;
         snap.closePx        = ct;
         snap.prevLeg1Atr    = pl1Atr;
         snap.prevLeg1Bars   = pl1Bars;
         snap.prevLeg2Atr    = pl2Atr;
         snap.prevLeg2Bars   = pl2Bars;
         snap.prevLeg3Atr    = pl3Atr;
         snap.prevLeg3Bars   = pl3Bars;
         snap.structBreakAtr = structBreak;
         snap.curLegAtr      = curLegAtr;
         snap.curLegBars     = t - pivBar;
         snap.barsSinceExt   = t - extBar;
         snap.pullbackAtr    = pbAtr;
         snap.pullbackFrac   = pbAtr / kAtr;

         if(flipped) lastConfirmSnap = snap;
         if(t == n - 1) liveSnap = snap;
      }}
   }}
   return (lastConfirmSnap.valid && liveSnap.valid);
}}

//+------------------------------------------------------------------+
//| Build Exact 41 Scale-Invariant Features at Snapshot Bar          |
//| Uses full history when available + graceful warm-up in Tester    |
//+------------------------------------------------------------------+
bool BuildNextZzFeatures(const MqlRates &m15[], const ZzSnapshot &snap,
                         vectorf &feat, string &failReason)
{{
   failReason = "";
   feat.Resize(41);
   feat.Fill(0.0f);
   const int idx = snap.barIdx;
   if(!snap.valid || idx < 51)
   {{
      failReason = StringFormat("Warm-up M15 confirm idx=%d (<51)", idx);
      return false;
   }}

   const double c0 = m15[idx].close;
   const double o0 = m15[idx].open;
   const double h0 = m15[idx].high;
   const double l0 = m15[idx].low;
   const double atr14 = snap.atr14;
   const double atr5  = ComputeSmaAtrChrono(m15, idx, 5);
   const double atr50 = ComputeSmaAtrChrono(m15, idx, 50);
   if(c0 <= 0.0 || atr14 <= 1e-9 || atr5 <= 0.0 || atr50 <= 1e-9)
   {{
      failReason = "Invalid M15 ATR";
      return false;
   }}

   const double ema20  = ComputeEmaChrono(m15, idx, 20);
   const double ema50  = ComputeEmaChrono(m15, idx, 50);
   const double ema200 = ComputeEmaChrono(m15, idx, 200);
   const double emaDist20  = ClipRange((c0 - ema20)  / atr14, -20.0, 20.0);
   const double emaDist50  = ClipRange((c0 - ema50)  / atr14, -20.0, 20.0);
   const double emaDist200 = ClipRange((c0 - ema200) / atr14, -20.0, 20.0);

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
   for(int k = 0; k < 20; k++)
   {{
      const double df = m15[idx - k].close - sma20;
      var20 += df * df;
   }}
   const double std20 = MathSqrt(var20 / 20.0);
   const double bbWidth20 = ClipRange((sma20 > 1e-12) ? (4.0 * std20) / sma20 : 0.0, 0.0, 20.0);

   const double rsi2  = ComputeWilderRsiChrono(m15, idx, 2);
   const double rsi14 = ComputeWilderRsiChrono(m15, idx, 14);
   const double bodyAtr = ClipRange((c0 - o0) / atr14, -20.0, 20.0);
   const double rngAtr  = ClipRange((h0 - l0) / atr14, 0.0, 20.0);

   double volMean = 0.0;
   for(int k = 0; k < 20; k++) volMean += (double)m15[idx - k].tick_volume;
   volMean /= 20.0;
   const double volRatio = (volMean > 1e-9) ? ClipRange((double)m15[idx].tick_volume / volMean, 0.0, 10.0) : 1.0;

   // Strictly closed H1 context (clamped to available bars + warm-up fallback)
   MqlDateTime mtSrv;
   TimeToStruct(snap.barTime, mtSrv);
   double h1Atr14     = atr14 * 2.0;
   double h1Ema50Dist = emaDist50;
   double h1Eff12     = eff24;

   const int h1RawShift = iBarShift(_Symbol, PERIOD_H1, snap.barTime, false);
   if(h1RawShift >= 0)
   {{
      const int h1ClosedShift = (mtSrv.min >= 45) ? h1RawShift : (h1RawShift + 1);
      MqlRates h1[];
      const int h1Copied = SafeCopyRates(PERIOD_H1, h1ClosedShift, 260, true, h1);
      if(h1Copied >= 16)
      {{
         const double ha = ComputeSmaAtrSeries(h1, 0, 14, h1Copied);
         if(ha > 1e-9)
         {{
            h1Atr14 = ha;
            const double h1Ema50 = ComputeEmaSeries(h1, 0, 50, h1Copied);
            h1Ema50Dist = ClipRange((h1[0].close - h1Ema50) / h1Atr14, -20.0, 20.0);
            double h1Path12 = 0.0;
            for(int k = 0; k < 12; k++)
               h1Path12 += MathAbs(h1[k].close - h1[k + 1].close);
            h1Eff12 = (h1Path12 > 1e-12) ? MathAbs(h1[0].close - h1[12].close) / h1Path12 : 0.0;
         }}
      }}
   }}

   // Strictly closed D1 NY-Close context (clamped + warm-up fallback)
   double d1PrevClose = m15[0].close;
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
         const int d1Per = MathMin(14, d1Copied - 1);
         const double da = ComputeSmaAtrSeries(d1, 0, d1Per, d1Copied);
         if(da > 1e-9) d1PrevAtr14 = da;
      }}
   }}

   const double m15H1Atr  = ClipRange(atr14 / h1Atr14, 0.0, 10.0);
   const double d1DistAtr = ClipRange((c0 - d1PrevClose) / d1PrevAtr14, -20.0, 20.0);
   const double m15D1Atr  = ClipRange(atr14 / d1PrevAtr14, 0.0, 10.0);

   // UTC Calendar features (fractional hour matching Python)
   const datetime utcT = ServerToUtc(snap.barTime);
   MqlDateTime mtUtc;
   TimeToStruct(utcT, mtUtc);
   const double twoPi = 2.0 * M_PI;
   const double hrFrac = (double)mtUtc.hour + (double)mtUtc.min / 60.0;
   const int dowPy = (mtUtc.day_of_week == 0) ? 6 : (mtUtc.day_of_week - 1);

   const double d = (double)snap.zzDir;
   double rf[41];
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

   for(int i = 0; i < 41; i++)
   {{
      if(!MathIsValidNumber(rf[i]))
      {{
         failReason = StringFormat("NaN feature #%d", i);
         return false;
      }}
      feat[i] = (float)rf[i];
   }}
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
//| Run Locked OnConfirm Projection + Draw 2-Leg Next ZZ & Fan       |
//+------------------------------------------------------------------+
bool UpdateLockedProjection(const MqlRates &m15[], const ZzSnapshot &confSnap)
{{
   vectorf feat(41), out(15);
   string failReason = "";
   if(!BuildNextZzFeatures(m15, confSnap, feat, failReason))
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

   const double pTurn   = SigmoidSafe((double)out[0]);
   const double pBigExt = SigmoidSafe((double)out[1]);

   const double e25 = MathMax(0.0, (double)out[3]);
   const double e50 = MathMax(e25, (double)out[4]);
   const double e75 = MathMax(e50, (double)out[5]);

   const double lb1_25 = MathMax(0.0, (double)out[6]);
   const double lb1_50 = MathMax(lb1_25, (double)out[7]);
   const double lb1_75 = MathMax(lb1_50, (double)out[8]);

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

   const datetime tP1_25 = (datetime)((long)tConf + (long)b1_25 * 900);
   const datetime tP1_50 = (datetime)((long)tConf + (long)b1_50 * 900);
   const datetime tP1_75 = (datetime)((long)tConf + (long)b1_75 * 900);

   const datetime tP2_25 = (datetime)((long)tP1_50 + (long)b2_25 * 900);
   const datetime tP2_50 = (datetime)((long)tP1_50 + (long)b2_50 * 900);
   const datetime tP2_75 = (datetime)((long)tP1_50 + (long)b2_75 * 900);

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
   gB1Q50             = b1_50;
   gB2Q50             = b2_50;

   // Redraw projection objects cleanly
   ObjectsDeleteAll(0, GNZZ_PREFIX + "PROJ_");
   ObjectsDeleteAll(0, GNZZ_PREFIX + "FAN_");

   const color mainCol = (confSnap.zzDir > 0) ? InpColProjUp : InpColProjDn;
   const color boxCol  = (confSnap.zzDir > 0) ? InpColBoxUp  : InpColBoxDn;
   const color fanCol  = (confSnap.zzDir > 0) ? InpColFanUp  : InpColFanDn;
   const int digits    = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   // 1. Shaded q25..q75 Target Boxes (dark muted tint in background so candles & text stay crisp)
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

   // 2. Multi-Path Future ZigZag Fan (subtle background paths)
   if(InpShowFan && InpFanPaths > 0)
   {{
      const int nPaths = MathMax(1, MathMin(60, InpFanPaths));
      for(int k = 1; k <= nPaths; k++)
      {{
         const double uExt  = HaltonSeq(k, 2);
         const double uB1   = HaltonSeq(k, 3);
         const double uLeg2 = HaltonSeq(k, 5);
         const double uB2   = HaltonSeq(k, 7);

         const double sExt  = SampleFromQuartiles(uExt, e25, e50, e75, 0.0);
         const double sLb1  = SampleFromQuartiles(uB1, lb1_25, lb1_50, lb1_75, 0.0);
         const double sLeg2 = SampleFromQuartiles(uLeg2, l2_25, l2_50, l2_75, kMinLeg2);
         const double sLb2  = SampleFromQuartiles(uB2, lb2_25, lb2_50, lb2_75, 0.0);

         const int sb1 = MathMax(1, MathMin(600, (int)MathRound(MathExp(sLb1) - 1.0)));
         const int sb2 = MathMax(1, MathMin(600, (int)MathRound(MathExp(sLb2) - 1.0)));

         const double fp1   = extPx + d * sExt * at;
         const double fp2   = fp1   - d * sLeg2 * at;
         const datetime ft1 = (datetime)((long)tConf + (long)sb1 * 900);
         const datetime ft2 = (datetime)((long)ft1   + (long)sb2 * 900);

         const string f1 = GNZZ_PREFIX + "FAN_A_" + IntegerToString(k);
         if(ObjectCreate(0, f1, OBJ_TREND, 0, tAnchor, extPx, ft1, fp1))
         {{
            ObjectSetInteger(0, f1, OBJPROP_COLOR, fanCol);
            ObjectSetInteger(0, f1, OBJPROP_STYLE, STYLE_DOT);
            ObjectSetInteger(0, f1, OBJPROP_WIDTH, 1);
            ObjectSetInteger(0, f1, OBJPROP_RAY_RIGHT, false);
            ObjectSetInteger(0, f1, OBJPROP_BACK, true);
            ObjectSetInteger(0, f1, OBJPROP_SELECTABLE, false);
         }}
         const string f2 = GNZZ_PREFIX + "FAN_B_" + IntegerToString(k);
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

   // 3. Main ML Next ZigZag Median Path: Anchor -> P_next -> P_next2 (Foreground)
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

   // 4. Target Price Labels (High-Contrast White)
   const string lbl1 = GNZZ_PREFIX + "PROJ_LBL1";
   if(ObjectCreate(0, lbl1, OBJ_TEXT, 0, tP1_50, p1_50))
   {{
      ObjectSetString(0, lbl1, OBJPROP_TEXT,
                      StringFormat(" P_next %s (+%.1fA, %db)",
                                   DoubleToString(p1_50, digits), e50, b1_50));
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
                      StringFormat(" P_next2 %s (-%.1fA, %db)",
                                   DoubleToString(p2_50, digits), l2_50, b2_50));
      ObjectSetString(0, lbl2, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, lbl2, OBJPROP_FONTSIZE, MathMax(7, InpHudFontSize - 1));
      ObjectSetInteger(0, lbl2, OBJPROP_COLOR, InpColLabelTxt);
      ObjectSetInteger(0, lbl2, OBJPROP_ANCHOR, (d > 0.0) ? ANCHOR_LEFT_UPPER : ANCHOR_LEFT_LOWER);
      ObjectSetInteger(0, lbl2, OBJPROP_SELECTABLE, false);
   }}

   const datetime confUtc = ServerToUtc(tConf);
   PrintFormat("GNZZ Locked [%s] @ %s UTC | P(Turn)=%.1f%% | P_next=%.2f [%.1f..%.1f] | P_next2=%.2f [%.1f..%.1f]",
               (confSnap.zzDir > 0) ? "UP" : "DN",
               TimeToString(confUtc, TIME_DATE | TIME_MINUTES),
               pTurn * 100.0, p1_50, gP1Q25Px, gP1Q75Px, p2_50, gP2Q25Px, gP2Q75Px);
   return true;
}}

//+------------------------------------------------------------------+
//| Update Live MidLeg P(Turned) When Pullback >= 30% of 4.0-ATR     |
//+------------------------------------------------------------------+
void UpdateMidLegMonitor(const MqlRates &m15[], const ZzSnapshot &liveSnap)
{{
   gLivePullbackFrac = liveSnap.pullbackFrac;
   gBarsSinceConfirm = MathMax(0, liveSnap.barIdx - liveSnap.confirmBar);

   if(liveSnap.pullbackFrac >= 0.30 && liveSnap.barIdx > liveSnap.confirmBar)
   {{
      vectorf feat(41), out(15);
      string tmpErr = "";
      if(BuildNextZzFeatures(m15, liveSnap, feat, tmpErr) &&
         OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, feat, out))
      {{
         gMidLegActive = true;
         gMidProbTurn  = SigmoidSafe((double)out[2]);
         return;
      }}
   }}
   gMidLegActive = false;
   gMidProbTurn  = 0.0;
}}

//+------------------------------------------------------------------+
//| HUD Helper (Supports all 4 chart corners + warm-up status)       |
//+------------------------------------------------------------------+
void SetHudRow(const int rowIdx, const string txt, const color col, const int totalRows)
{{
   const string name = GNZZ_PREFIX + "HUD_R" + IntegerToString(rowIdx);
   const int rowH = InpHudFontSize + 7;
   const int panelW = 410;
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
   const int totalRows = 9;
   const int rowH = InpHudFontSize + 7;
   const int panelW = 410;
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
      SetHudRow(0, "GOLD ML NEXT ZIGZAG RADAR (M15 4-ATR)", clrGold, totalRows);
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

   string midTxt = StringFormat("MidLeg  : Wait (Pullback %.0f%% < 30%%)", gLivePullbackFrac * 100.0);
   color midCol = clrSilver;
   if(gMidLegActive)
   {{
      midTxt = StringFormat("MidLeg  : P(Turn)=%.1f%% (PB %.0f%%)",
                            gMidProbTurn * 100.0, gLivePullbackFrac * 100.0);
      midCol = (gMidProbTurn >= 0.50) ? clrOrange : clrLightGreen;
   }}

   SetHudRow(0, "GOLD ML NEXT ZIGZAG RADAR (M15 4-ATR)", clrGold, totalRows);
   SetHudRow(1, StringFormat("Active  : %s (Locked | Display-Only)", dirTxt), dirCol, totalRows);
   SetHudRow(2, StringFormat("OnConf  : P(Turn)=%.1f%% | P(Ext>=2A)=%.1f%%",
                             gConfProbTurn * 100.0, gConfProbBigExt * 100.0), clrWhite, totalRows);
   SetHudRow(3, midTxt, midCol, totalRows);
   SetHudRow(4, StringFormat("P_next  : %s [%.1f..%.1f] (~%db)",
                             DoubleToString(gP1Q50Px, digits), gP1Q25Px, gP1Q75Px, gB1Q50), dirCol, totalRows);
   SetHudRow(5, StringFormat("P_next2 : %s [%.1f..%.1f] (~%db)",
                             DoubleToString(gP2Q50Px, digits), gP2Q25Px, gP2Q75Px, gB2Q50), clrWhite, totalRows);
   SetHudRow(6, StringFormat("Anchor  : %s | Now: %s | ATR14: %s",
                             DoubleToString(gProjAnchorPx, digits), DoubleToString(bid, digits),
                             DoubleToString(gProjAtr14, digits)), clrSilver, totalRows);
   SetHudRow(7, StringFormat("Elapsed : %d M15 bars since confirm (Fan: %d)",
                             gBarsSinceConfirm, InpShowFan ? InpFanPaths : 0), clrLightSkyBlue, totalRows);
   SetHudRow(8, StringFormat("Locked@ : %s UTC", TimeToString(confUtc, TIME_DATE | TIME_MINUTES)), clrDarkGray, totalRows);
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

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{{
   ObjectsDeleteAll(0, GNZZ_PREFIX);
   if(!InitZzOnnx()) return INIT_FAILED;

   gHasProjection     = false;
   gLockedConfirmTime = 0;
   gStatusReason      = "Initializing...";
   gLastDiagPrinted   = "";
   gLastClosedM15     = 0;

   ProcessClosedM15Bar(true);
   return INIT_SUCCEEDED;
}}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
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

//+------------------------------------------------------------------+
//| Expert tick function (Updates strictly once per closed M15 bar)  |
//+------------------------------------------------------------------+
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
