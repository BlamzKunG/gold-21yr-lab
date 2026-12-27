#!/usr/bin/env python3
"""
Generate self-contained, display-only MT5 EA `Gold_Block10_ML_Radar.mq5`
with embedded ONNX bytecode (no #resource, no external files, no trading calls).
"""
import json
import os

DIR = "/root/gold_21yr_lab/ml_block10"
ONNX_PATH = os.path.join(DIR, "block10_bundle.onnx")
EMBED_JSON = os.path.join(DIR, "block10_onnx_embed.json")
OUT_LOCAL = os.path.join(DIR, "Gold_Block10_ML_Radar.mq5")
OUT_EA = "/storage/emulated/0/Download/EA/Gold_Block10_ML_Radar.mq5"


def format_bytes_array(raw_bytes: bytes, per_line: int = 64) -> str:
    lines = [f"const uchar gBlock10OnnxBytes[{len(raw_bytes)}] =", "{"]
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
    assert meta["n_features"] == 35, "Expected 35 features"

    bytes_block = format_bytes_array(raw_bytes, per_line=64)
    probe_x_str = ",".join(f"(float){v:.9g}" for v in meta["probe_x"])
    probe_y_str = ",".join(f"{v:.9g}" for v in meta["probe_y"])

    mq5_head = f'''//+------------------------------------------------------------------+
//|                                        Gold_Block10_ML_Radar.mq5 |
//|   Gold H1 10-Bar Non-Overlapping ML Forecast Radar (DisplayOnly) |
//|   Trained strictly on 2004-2019 IS | OOS 2020-2026 verified      |
//+------------------------------------------------------------------+
#property copyright "Gold 21Yr Lab"
#property version   "1.00"
#property strict
#property description "Gold H1 10-Bar Non-Overlapping ML Forecast Radar (Display-Only, Embedded ONNX)"
#property description "Locks prediction for 10 closed H1 bars (no bar-by-bar recalculation)."

//--- User Inputs
input int    InpHorizonBars     = 10;               // Locked Forecast Horizon (H1 Bars)
input double InpStrongConf      = 0.08;             // Strong Signal |P(Up)-0.5| >= 0.08 (PF 1.34 OOS)
input double InpWeakConf        = 0.05;             // Weak Signal |P(Up)-0.5| >= 0.05 (else Neutral)
input int    InpWinterUtcOffset = 2;                // Broker UTC Offset in US Winter (EST = +2)
input bool   InpAutoUsDst       = true;             // Auto +1h During US DST (2nd Sun Mar -> 1st Sun Nov)
input int    InpHistoryBlocks   = 5;                // Past Completed 10-Bar Blocks Drawn on Init
input bool   InpShowHud         = true;             // Show Top-Left HUD Dashboard
input int    InpHudFontSize     = 9;                // HUD Font Size
input color  InpColBull         = clrMediumSeaGreen;// Bullish Block Color
input color  InpColBear         = clrIndianRed;     // Bearish Block Color
input color  InpColNeutral      = clrSlateGray;     // Neutral Zone Color

//--- Embedded ONNX Bundle (4 LightGBM Trees: dir_margin, q10, q50, q90)
//--- sha256: {meta["sha256"]}
{bytes_block}

//--- Global State
long     gOnnxHandle        = INVALID_HANDLE;
datetime gLastClosedH1      = 0;
datetime gActiveAnchorTime  = 0;
double   gAnchorClose       = 0.0;
double   gAtr14             = 0.0;
double   gProbUp            = 0.5;
double   gQ10Px             = 0.0;
double   gQ50Px             = 0.0;
double   gQ90Px             = 0.0;
int      gActiveBlockId     = 0;
int      gBarsElapsed       = 0;
bool     gHasActiveBlock    = false;
datetime gLastHudRedraw     = 0;

const string GB10_PREFIX = "GB10_";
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
//| Helper: US Daylight Saving Time check (NY + 7h broker server)    |
//+------------------------------------------------------------------+
bool IsUsDstServer(const datetime srvTime)
{{
   MqlDateTime mt;
   TimeToStruct(srvTime, mt);
   if(mt.mon > 3 && mt.mon < 11) return true;
   if(mt.mon < 3 || mt.mon > 11) return false;

   // lastSun = Sunday on or before mt.day (0=Sun..6=Sat)
   const int lastSun = mt.day - mt.day_of_week;
   if(mt.mon == 3)
   {{
      // 2nd Sunday of March has day in [8..14]; transitions at 02:00 NY = 09:00 Server
      if(lastSun < 8) return false;
      if(mt.day_of_week == 0 && mt.day <= 14 && mt.hour < 9) return false;
      return true;
   }}
   // mt.mon == 11: 1st Sunday of November has day in [1..7]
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
//| Helper: Mean True Range (SMA) on Series MqlRates[idx..idx+p-1]   |
//+------------------------------------------------------------------+
double ComputeSmaAtr(const MqlRates &bars[], const int idx, const int period, const int totalBars)
{{
   if(idx + period >= totalBars) return -1.0;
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
//| Helper: EMA with adjust=False from oldest bar down to idx        |
//+------------------------------------------------------------------+
double ComputeEmaAt(const MqlRates &bars[], const int idx, const int span, const int totalBars)
{{
   const int start = MathMin(totalBars - 1, idx + MathMax(span * 3, 250));
   const double alpha = 2.0 / ((double)span + 1.0);
   double ema = bars[start].close;
   for(int b = start - 1; b >= idx; b--)
      ema = alpha * bars[b].close + (1.0 - alpha) * ema;
   return ema;
}}

//+------------------------------------------------------------------+
//| Helper: Wilder RSI (ewm alpha=1/p, adjust=False) matching Python |
//+------------------------------------------------------------------+
double ComputeWilderRsiAt(const MqlRates &bars[], const int idx, const int period, const int totalBars)
{{
   const int start = MathMin(totalBars - 2, idx + MathMax(period * 12, 180));
   if(start <= idx) return 50.0;
   const double alpha = 1.0 / (double)period;

   double d0 = bars[start].close - bars[start + 1].close;
   double avgUp = (d0 > 0.0) ? d0 : 0.0;
   double avgDn = (d0 < 0.0) ? -d0 : 0.0;

   for(int b = start - 1; b >= idx; b--)
   {{
      const double d = bars[b].close - bars[b + 1].close;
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
bool InitBlock10Onnx()
{{
   if(gOnnxHandle != INVALID_HANDLE)
   {{
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
   }}
   ResetLastError();
   gOnnxHandle = OnnxCreateFromBuffer(gBlock10OnnxBytes, ONNX_USE_CPU_ONLY);
   if(gOnnxHandle == INVALID_HANDLE)
   {{
      Print("Gold Block10 ML Radar: OnnxCreateFromBuffer failed | err=", GetLastError());
      return false;
   }}
   const long inShape[2]  = {{1, 35}};
   const long outShape[2] = {{1, 4}};
   if(!OnnxSetInputShape(gOnnxHandle, 0, inShape) ||
      !OnnxSetOutputShape(gOnnxHandle, 0, outShape))
   {{
      Print("Gold Block10 ML Radar: OnnxSetShape failed | err=", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   const float probeX[35] = {{{probe_x_str}}};
   const double expectedY[4] = {{{probe_y_str}}};

   vectorf vx(35), vy(4);
   for(int i = 0; i < 35; i++) vx[i] = probeX[i];

   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, vx, vy))
   {{
      Print("Gold Block10 ML Radar: Startup probe OnnxRun failed | err=", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   double maxErr = 0.0;
   for(int j = 0; j < 4; j++)
      maxErr = MathMax(maxErr, MathAbs((double)vy[j] - expectedY[j]));

   if(!MathIsValidNumber(maxErr) || maxErr > 1e-4)
   {{
      Print("Gold Block10 ML Radar: Startup probe mismatch | maxErr=", DoubleToString(maxErr, 8));
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   Print("Gold Block10 ML Radar: ONNX probe OK (max_err=", DoubleToString(maxErr, 8),
         ", probe P(Up)=", DoubleToString(SigmoidSafe((double)vy[0]) * 100.0, 2), "%)");
   return true;
}}

//+------------------------------------------------------------------+
//| Build Exact 35 Scale-Invariant Features at Closed H1 Shift       |
//| h1Shift=0 -> latest closed H1 bar (shift 1 on PERIOD_H1)         |
//+------------------------------------------------------------------+
bool BuildBlock10Features(const int h1Shift, vectorf &feat, double &outClose,
                          double &outAtr14, datetime &outSrvTime, datetime &outUtcTime)
{{
   outClose = 0.0;
   outAtr14 = 0.0;
   outSrvTime = 0;
   outUtcTime = 0;
   feat.Resize(35);
   feat.Fill(0.0f);

   const int needBars = 520;
   MqlRates h1[];
   ArraySetAsSeries(h1, true);
   const int copied = CopyRates(_Symbol, PERIOD_H1, h1Shift + 1, needBars, h1);
   if(copied < 250) return false;

   const double c0 = h1[0].close;
   const double o0 = h1[0].open;
   const double h0 = h1[0].high;
   const double l0 = h1[0].low;
   if(c0 <= 0.0) return false;

   const double atr5   = ComputeSmaAtr(h1, 0, 5, copied);
   const double atr14  = ComputeSmaAtr(h1, 0, 14, copied);
   const double atr50  = ComputeSmaAtr(h1, 0, 50, copied);
   const double atr100 = ComputeSmaAtr(h1, 0, 100, copied);
   if(atr14 <= 1e-9 || atr50 <= 1e-9 || atr100 <= 1e-9) return false;

   // Daily context: strictly closed NY-Close D1 bar relative to h1[0] close
   const int d1RawShift = iBarShift(_Symbol, PERIOD_D1, h1[0].time, false);
   if(d1RawShift < 0) return false;
   MqlDateTime mtSrv;
   TimeToStruct(h1[0].time, mtSrv);
   // 23:00 Server bar closes at midnight NY close (completes that D1 bar)
   const int d1ClosedShift = (mtSrv.hour >= 23) ? d1RawShift : (d1RawShift + 1);
   MqlRates d1[];
   ArraySetAsSeries(d1, true);
   const int d1Copied = CopyRates(_Symbol, PERIOD_D1, d1ClosedShift, 20, d1);
   if(d1Copied < 15) return false;
   const double d1PrevClose = d1[0].close;
   const double d1PrevAtr14 = ComputeSmaAtr(d1, 0, 14, d1Copied);
   if(d1PrevAtr14 <= 1e-9) return false;

   double rf[35];

   // [0..7] Returns in ATR (k = 1, 2, 3, 5, 10, 20, 48, 120)
   const int retLags[8] = {{1, 2, 3, 5, 10, 20, 48, 120}};
   for(int i = 0; i < 8; i++)
      rf[i] = ClipRange((c0 - h1[retLags[i]].close) / atr14, -20.0, 20.0);

   // [8..11] EMA distances in ATR (10, 20, 50, 200)
   const int emaSpans[4] = {{10, 20, 50, 200}};
   for(int i = 0; i < 4; i++)
      rf[8 + i] = ClipRange((c0 - ComputeEmaAt(h1, 0, emaSpans[i], copied)) / atr14, -20.0, 20.0);

   // [12..16] Candle anatomy in ATR
   rf[12] = ClipRange((c0 - o0) / atr14, -20.0, 20.0);
   rf[13] = ClipRange((h0 - MathMax(o0, c0)) / atr14, -20.0, 20.0);
   rf[14] = ClipRange((MathMin(o0, c0) - l0) / atr14, -20.0, 20.0);
   rf[15] = ClipRange((h0 - l0) / atr14, -20.0, 20.0);
   rf[16] = ClipRange((c0 - h1[2].open) / atr14, -20.0, 20.0);

   // [17..18] Efficiency ratio 10 & 20
   double path10 = 0.0, path20 = 0.0;
   for(int b = 0; b < 20; b++)
   {{
      const double step = MathAbs(h1[b].close - h1[b + 1].close);
      if(b < 10) path10 += step;
      path20 += step;
   }}
   rf[17] = (path10 > 1e-12) ? MathAbs(c0 - h1[10].close) / path10 : 0.0;
   rf[18] = (path20 > 1e-12) ? MathAbs(c0 - h1[20].close) / path20 : 0.0;

   // [19..22] Volatility & BB width
   rf[19] = ClipRange(atr5 / atr50, -20.0, 20.0);
   rf[20] = ClipRange(atr14 / atr100, -20.0, 20.0);
   rf[21] = ClipRange(atr14 / c0, -20.0, 20.0);

   double sma20 = 0.0;
   for(int b = 0; b < 20; b++) sma20 += h1[b].close;
   sma20 /= 20.0;
   double var20 = 0.0;
   for(int b = 0; b < 20; b++)
   {{
      const double diff = h1[b].close - sma20;
      var20 += diff * diff;
   }}
   const double std20 = MathSqrt(var20 / 20.0);
   rf[22] = ClipRange((sma20 > 1e-12) ? (4.0 * std20) / sma20 : 0.0, -20.0, 20.0);

   // [23..25] Momentum & Channel position
   rf[23] = ComputeWilderRsiAt(h1, 0, 2, copied);
   rf[24] = ComputeWilderRsiAt(h1, 0, 14, copied);
   double hi20 = h1[0].high, lo20 = h1[0].low;
   for(int b = 1; b < 20; b++)
   {{
      if(h1[b].high > hi20) hi20 = h1[b].high;
      if(h1[b].low  < lo20) lo20 = h1[b].low;
   }}
   rf[25] = (c0 - lo20) / MathMax(1e-9, hi20 - lo20);

   // [26] Volume ratio (tick_volume)
   double volMean = 0.0;
   for(int b = 0; b < 20; b++) volMean += (double)h1[b].tick_volume;
   volMean /= 20.0;
   rf[26] = (volMean > 1e-9) ? ClipRange((double)h1[0].tick_volume / volMean, 0.0, 10.0) : 1.0;

   // [27..28] Daily context
   rf[27] = ClipRange((c0 - d1PrevClose) / d1PrevAtr14, -20.0, 20.0);
   rf[28] = ClipRange(atr14 / d1PrevAtr14, -20.0, 20.0);

   // [29..34] UTC Calendar features
   const datetime utcT = ServerToUtc(h1[0].time);
   MqlDateTime mtUtc;
   TimeToStruct(utcT, mtUtc);
   const double twoPi = 2.0 * M_PI;
   const int dowPy = (mtUtc.day_of_week == 0) ? 6 : (mtUtc.day_of_week - 1); // 0=Mon..4=Fri
   rf[29] = MathSin(twoPi * (double)mtUtc.hour / 24.0);
   rf[30] = MathCos(twoPi * (double)mtUtc.hour / 24.0);
   rf[31] = MathSin(twoPi * (double)dowPy / 5.0);
   rf[32] = MathCos(twoPi * (double)dowPy / 5.0);
   rf[33] = (dowPy == 0) ? 1.0 : 0.0;
   rf[34] = (dowPy == 4) ? 1.0 : 0.0;

   for(int i = 0; i < 35; i++)
   {{
      if(!MathIsValidNumber(rf[i])) return false;
      feat[i] = (float)rf[i];
   }}

   outClose   = c0;
   outAtr14   = atr14;
   outSrvTime = h1[0].time;
   outUtcTime = utcT;
   return true;
}}

//+------------------------------------------------------------------+
//| Run ONNX Inference on Closed H1 Shift                            |
//+------------------------------------------------------------------+
bool PredictBlockAtShift(const int h1Shift, datetime &outSrvTime, datetime &outUtcTime,
                         double &outAnchorClose, double &outAtr14,
                         double &outProbUp, double &outQ10Px, double &outQ50Px, double &outQ90Px)
{{
   vectorf feat(35), out(4);
   if(!BuildBlock10Features(h1Shift, feat, outAnchorClose, outAtr14, outSrvTime, outUtcTime))
      return false;
   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, feat, out))
      return false;

   outProbUp = SigmoidSafe((double)out[0]);
   const double q10A = MathMin((double)out[1], (double)out[3]);
   const double q90A = MathMax((double)out[1], (double)out[3]);
   const double q50A = (double)out[2];

   outQ10Px = outAnchorClose + q10A * outAtr14;
   outQ50Px = outAnchorClose + q50A * outAtr14;
   outQ90Px = outAnchorClose + q90A * outAtr14;
   return true;
}}

//+------------------------------------------------------------------+
//| Classify Signal Color & Tag                                      |
//+------------------------------------------------------------------+
color SignalColor(const double probUp)
{{
   const double conf = MathAbs(probUp - 0.5);
   if(conf < InpWeakConf) return InpColNeutral;
   return (probUp >= 0.5) ? InpColBull : InpColBear;
}}

string SignalText(const double probUp)
{{
   const double conf = MathAbs(probUp - 0.5);
   if(conf >= InpStrongConf) return (probUp >= 0.5) ? "STRONG UP" : "STRONG DN";
   if(conf >= InpWeakConf)   return (probUp >= 0.5) ? "WEAK UP"   : "WEAK DN";
   return "NEUTRAL";
}}

//+------------------------------------------------------------------+
//| Draw or Finalize a 10-Bar Block Box & Target Lines on Chart      |
//+------------------------------------------------------------------+
void DrawBlockOnChart(const int blockId, const datetime tStart, const datetime tEnd,
                      const double anchorPx, const double probUp,
                      const double q10Px, const double q50Px, const double q90Px,
                      const bool completed, const double actualClose)
{{
   const int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   const color col = SignalColor(probUp);
   const string tag = GB10_PREFIX + "B" + IntegerToString(blockId) + "_";

   // 1. 80% Quantile Corridor Rectangle [q10 .. q90]
   const string rName = tag + "BAND";
   ObjectDelete(0, rName);
   if(ObjectCreate(0, rName, OBJ_RECTANGLE, 0, tStart, q10Px, tEnd, q90Px))
   {{
      ObjectSetInteger(0, rName, OBJPROP_COLOR, col);
      ObjectSetInteger(0, rName, OBJPROP_STYLE, completed ? STYLE_DOT : STYLE_SOLID);
      ObjectSetInteger(0, rName, OBJPROP_WIDTH, 1);
      ObjectSetInteger(0, rName, OBJPROP_FILL, true);
      ObjectSetInteger(0, rName, OBJPROP_BACK, true);
      ObjectSetInteger(0, rName, OBJPROP_SELECTABLE, false);
   }}

   // 2. q50 Median Target Line (solid)
   const string mName = tag + "Q50";
   ObjectDelete(0, mName);
   if(ObjectCreate(0, mName, OBJ_TREND, 0, tStart, q50Px, tEnd, q50Px))
   {{
      ObjectSetInteger(0, mName, OBJPROP_COLOR, col);
      ObjectSetInteger(0, mName, OBJPROP_STYLE, STYLE_SOLID);
      ObjectSetInteger(0, mName, OBJPROP_WIDTH, completed ? 1 : 2);
      ObjectSetInteger(0, mName, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, mName, OBJPROP_SELECTABLE, false);
   }}

   // 3. Anchor Close Line (dotted gray)
   const string aName = tag + "ANCHOR";
   ObjectDelete(0, aName);
   if(ObjectCreate(0, aName, OBJ_TREND, 0, tStart, anchorPx, tEnd, anchorPx))
   {{
      ObjectSetInteger(0, aName, OBJPROP_COLOR, clrSilver);
      ObjectSetInteger(0, aName, OBJPROP_STYLE, STYLE_DOT);
      ObjectSetInteger(0, aName, OBJPROP_WIDTH, 1);
      ObjectSetInteger(0, aName, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, aName, OBJPROP_SELECTABLE, false);
   }}

   // 4. Label above box
   const string lName = tag + "TXT";
   ObjectDelete(0, lName);
   string lbl = StringFormat("%s %.1f%% | q50 %s",
                             SignalText(probUp), probUp * 100.0, DoubleToString(q50Px, digits));
   if(completed && actualClose > 0.0)
   {{
      const bool hit = (probUp >= 0.5 && actualClose > anchorPx) || (probUp < 0.5 && actualClose < anchorPx);
      const bool in80 = (actualClose >= q10Px && actualClose <= q90Px);
      lbl += StringFormat(" [%s | %s]", hit ? "HIT" : "MISS", in80 ? "IN80" : "OUT");
   }}
   if(ObjectCreate(0, lName, OBJ_TEXT, 0, tStart, q90Px))
   {{
      ObjectSetString(0, lName, OBJPROP_TEXT, lbl);
      ObjectSetString(0, lName, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, lName, OBJPROP_FONTSIZE, MathMax(7, InpHudFontSize - 1));
      ObjectSetInteger(0, lName, OBJPROP_COLOR, col);
      ObjectSetInteger(0, lName, OBJPROP_ANCHOR, ANCHOR_LEFT_LOWER);
      ObjectSetInteger(0, lName, OBJPROP_SELECTABLE, false);
   }}
}}

//+------------------------------------------------------------------+
//| Update Top-Left HUD Panel                                        |
//+------------------------------------------------------------------+
void SetHudRow(const int rowIdx, const string txt, const color col)
{{
   const string name = GB10_PREFIX + "HUD_R" + IntegerToString(rowIdx);
   if(ObjectFind(0, name) < 0)
   {{
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 18);
      ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 30 + rowIdx * (InpHudFontSize + 7));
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
   if(!InpShowHud || !gHasActiveBlock) return;
   const string bgName = GB10_PREFIX + "HUD_BG";
   const int rowH = InpHudFontSize + 7;
   if(ObjectFind(0, bgName) < 0)
   {{
      ObjectCreate(0, bgName, OBJ_RECTANGLE_LABEL, 0, 0, 0);
      ObjectSetInteger(0, bgName, OBJPROP_CORNER, CORNER_LEFT_UPPER);
      ObjectSetInteger(0, bgName, OBJPROP_XDISTANCE, 10);
      ObjectSetInteger(0, bgName, OBJPROP_YDISTANCE, 22);
      ObjectSetInteger(0, bgName, OBJPROP_XSIZE, 365);
      ObjectSetInteger(0, bgName, OBJPROP_YSIZE, 8 * rowH + 18);
      ObjectSetInteger(0, bgName, OBJPROP_BGCOLOR, C'18,22,28');
      ObjectSetInteger(0, bgName, OBJPROP_BORDER_TYPE, BORDER_FLAT);
      ObjectSetInteger(0, bgName, OBJPROP_COLOR, clrDimGray);
      ObjectSetInteger(0, bgName, OBJPROP_BACK, false);
      ObjectSetInteger(0, bgName, OBJPROP_ZORDER, 10);
      ObjectSetInteger(0, bgName, OBJPROP_SELECTABLE, false);
   }}

   const int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   const double conf = (gProbUp - 0.5) * 100.0;
   const color sigCol = SignalColor(gProbUp);
   const double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   const int remBars = MathMax(0, InpHorizonBars - gBarsElapsed);
   const datetime anchorUtc = ServerToUtc(gActiveAnchorTime);

   SetHudRow(0, "GOLD BLOCK-10 ML RADAR (H1 LOCKED)", clrGold);
   SetHudRow(1, StringFormat("Signal  : %s  (Display-Only)", SignalText(gProbUp)), sigCol);
   SetHudRow(2, StringFormat("P(Up)   : %.2f%%  | Edge: %+.2f%%", gProbUp * 100.0, conf), clrWhite);
   SetHudRow(3, StringFormat("Anchor  : %s | Now: %s", DoubleToString(gAnchorClose, digits), DoubleToString(bid, digits)), clrSilver);
   SetHudRow(4, StringFormat("q50 Tgt : %s | ATR14: %s", DoubleToString(gQ50Px, digits), DoubleToString(gAtr14, digits)), clrWhite);
   SetHudRow(5, StringFormat("80%% Band: [%s .. %s]", DoubleToString(gQ10Px, 1), DoubleToString(gQ90Px, 1)), sigCol);
   SetHudRow(6, StringFormat("Progress: %d / %d H1 bars (Left: %d)", gBarsElapsed, InpHorizonBars, remBars), clrLightSkyBlue);
   SetHudRow(7, StringFormat("Anchored: %s UTC (Block #%d)", TimeToString(anchorUtc, TIME_DATE | TIME_MINUTES), gActiveBlockId), clrDarkGray);
}}

//+------------------------------------------------------------------+
//| Start New Locked 10-Bar Block at Closed H1 Bar                   |
//+------------------------------------------------------------------+
bool StartActiveBlock()
{{
   datetime srvT = 0, utcT = 0;
   double anc = 0.0, atr = 0.0, pup = 0.5, q10 = 0.0, q50 = 0.0, q90 = 0.0;
   if(!PredictBlockAtShift(0, srvT, utcT, anc, atr, pup, q10, q50, q90))
      return false;

   gActiveBlockId++;
   gActiveAnchorTime = srvT;
   gAnchorClose      = anc;
   gAtr14            = atr;
   gProbUp           = pup;
   gQ10Px            = q10;
   gQ50Px            = q50;
   gQ90Px            = q90;
   gBarsElapsed      = 0;
   gHasActiveBlock   = true;

   const datetime tEnd = (datetime)((long)srvT + (long)MathMax(1, InpHorizonBars) * 3600);
   DrawBlockOnChart(gActiveBlockId, srvT, tEnd, anc, pup, q10, q50, q90, false, 0.0);
   UpdateHud();
   ChartRedraw(0);
   PrintFormat("GB10 New Block #%d @ %s UTC | Close=%.2f | P(Up)=%.2f%% (%s) | q50=%.2f | 80%%=[%.1f..%.1f]",
               gActiveBlockId, TimeToString(utcT, TIME_DATE | TIME_MINUTES),
               anc, pup * 100.0, SignalText(pup), q50, q10, q90);
   return true;
}}

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{{
   ObjectsDeleteAll(0, GB10_PREFIX);
   if(!InitBlock10Onnx()) return INIT_FAILED;

   const int hor = MathMax(1, InpHorizonBars);
   const int histN = MathMax(0, MathMin(50, InpHistoryBlocks));
   for(int k = histN; k >= 1; k--)
   {{
      const int h1Shift = k * hor;
      datetime srvT = 0, utcT = 0;
      double anc = 0.0, atr = 0.0, pup = 0.5, q10 = 0.0, q50 = 0.0, q90 = 0.0;
      if(PredictBlockAtShift(h1Shift, srvT, utcT, anc, atr, pup, q10, q50, q90))
      {{
         gActiveBlockId++;
         const int targetShift = h1Shift + 1 - hor;
         const double actualC = (targetShift >= 1) ? iClose(_Symbol, PERIOD_H1, targetShift) : 0.0;
         const datetime tEnd = (targetShift >= 1) ? iTime(_Symbol, PERIOD_H1, targetShift) : (datetime)((long)srvT + (long)hor * 3600);
         DrawBlockOnChart(gActiveBlockId, srvT, tEnd, anc, pup, q10, q50, q90, true, actualC);
      }}
   }}

   gLastClosedH1 = iTime(_Symbol, PERIOD_H1, 1);
   StartActiveBlock();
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
   ObjectsDeleteAll(0, GB10_PREFIX);
   Comment("");
}}

//+------------------------------------------------------------------+
//| Expert tick function (No recalculation until 10 H1 bars close!)  |
//+------------------------------------------------------------------+
void OnTick()
{{
   const datetime curClosed = iTime(_Symbol, PERIOD_H1, 1);
   if(curClosed <= 0) return;

   if(!gHasActiveBlock)
   {{
      gLastClosedH1 = curClosed;
      StartActiveBlock();
      return;
   }}

   if(curClosed > gLastClosedH1)
   {{
      gLastClosedH1 = curClosed;
      const int anchorBarShift = iBarShift(_Symbol, PERIOD_H1, gActiveAnchorTime, false);
      gBarsElapsed = (anchorBarShift > 1) ? (anchorBarShift - 1) : (gBarsElapsed + 1);

      if(gBarsElapsed >= MathMax(1, InpHorizonBars))
      {{
         // Finalize finished block on chart before starting next 10-bar block
         const int endShift = anchorBarShift - MathMax(1, InpHorizonBars);
         const double actualC = (endShift >= 1) ? iClose(_Symbol, PERIOD_H1, endShift) : iClose(_Symbol, PERIOD_H1, 1);
         const datetime tEnd  = (endShift >= 1) ? iTime(_Symbol, PERIOD_H1, endShift)  : curClosed;
         DrawBlockOnChart(gActiveBlockId, gActiveAnchorTime, tEnd,
                          gAnchorClose, gProbUp, gQ10Px, gQ50Px, gQ90Px, true, actualC);
         StartActiveBlock();
         return;
      }}
      UpdateHud();
      ChartRedraw(0);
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
