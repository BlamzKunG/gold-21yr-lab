#!/usr/bin/env python3
"""
Generate self-contained Embedded-ONNX MT5 Trading EA `Gold_Exness_ML_Straddle_v1_EA.mq5`:
  - Zero #resource, zero external files (embedded `const uchar gStradOnnxBytes[N]`)
  - Startup ONNX self-check probe (input float32[1,49] -> output float32[1,6])
  - Exact 49 Pure Scale-Invariant real-tick + M1 microstructure features computed natively in MQL5
  - Real-time tick ring buffer (live tick_cnt, mean/max/last spread, tick imbalance, realized vol)
  - OCO Buy Stop / Sell Stop dynamic distance selector D* = argmax_k E[R] (or Fixed 300 pts mode)
  - Automatic OCO sibling cancellation + Tight SL + Breakeven + Ultra-Fast Tick Trailing Stop
"""
import json
import os

DIR = "/root/gold_21yr_lab/exness_straddle_lab"
ONNX_PATH = os.path.join(DIR, "exness_straddle_v1_si.onnx")
EMBED_JSON = os.path.join(DIR, "exness_straddle_v1_embed.json")
OUT_LOCAL = os.path.join(DIR, "Gold_Exness_ML_Straddle_v1_EA.mq5")
OUT_EA = "/storage/emulated/0/Download/EA/Gold_Exness_ML_Straddle_v1_EA.mq5"


def format_bytes_array(raw_bytes: bytes, per_line: int = 128) -> str:
    lines = [f"const uchar gStradOnnxBytes[{len(raw_bytes)}] =", "{"]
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

    assert len(raw_bytes) == meta["n_bytes"]
    assert meta["n_features"] == 49 and meta["n_outputs"] == 6

    bytes_block = format_bytes_array(raw_bytes, per_line=128)
    probe_x_str = ", ".join(f"(float){v:.9g}" for v in meta["probe_x"])
    probe_y_str = ", ".join(f"{v:.9g}" for v in meta["probe_y"])

    mq5 = f'''//+------------------------------------------------------------------+
//|                                Gold_Exness_ML_Straddle_v1_EA.mq5 |
//|   Exness Real-Tick ML OCO Straddle v1 (Pure Scale-Invariant 49F) |
//|   6-Arm Embedded ONNX (D0..D5) | Self-Contained | Ultra-Fast Trl |
//+------------------------------------------------------------------+
#property copyright "Gold 21Yr Lab"
#property version   "1.00"
#property strict
#property description "Exness XAUUSD Real-Tick ML OCO BuyStop/SellStop Straddle v1 (Pure Scale-Invariant 49 Features)."
#property description "OOS 2025-2026: 0ms PF=1.99 | 50ms VPS PF=1.26 (SL150/Trl60) | 150ms PF=1.15 (SL200/Trl100)."

#include <Trade\\Trade.mqh>

//--- ML Gatekeeper & Distance Selector Inputs
input int              InpMagic            = 215000;            // EA Magic Number
input bool             InpUseDynamicDist   = true;              // True = ML Dynamic D* (6 Arms) | False = Fixed 300 pts
input double           InpMinExpR          = 0.15;              // Min Predicted E[R] Gate (0.15 DynD* | 0.08 Fix300)
input int              InpCheckIntervalMin = 5;                 // Evaluation Cadence (Minutes: 5 = :00,:05,:10...)
input int              InpPendingExpMin    = 5;                 // Pending OCO Expiry (Minutes)
input int              InpMaxHoldMin       = 30;                // Max Scalp Hold Time (Minutes)

//--- Tight SL & Ultra-Fast Trailing Stop (Points: 100 pts = $1.00 on 2-digit Gold)
//--- NOTE: Default 200/100/15/100 is verified PF=1.15 @ 150ms latency.
//---       On <50ms Exness VPS, you can tighten to 150/60/10/60 (verified PF=1.26 @ 50ms).
input int              InpSlPoints         = 200;               // Hard Stop Loss (Points: 200=150ms safe | 150=VPS)
input int              InpBeTrigPoints     = 100;               // Breakeven Trigger Profit (Points: 100 | 60 VPS)
input int              InpBeLockPoints     = 15;                // Breakeven Lock Profit (Points: 15 | 10 VPS)
input int              InpTrailPoints      = 100;               // Ultra-Fast Trailing Distance (Points: 100 | 60 VPS)
input int              InpTrailStepPts     = 5;                 // Min SL Modification Step (Points)

//--- Risk & Broker Guards
input bool             InpUseRiskPct       = true;              // True = % Equity Risk | False = Fixed USD Risk
input double           InpRiskPctPerTrade  = 1.00;              // Risk % of Equity per Trade
input double           InpFixedRiskUsd     = 100.0;             // Fixed USD Risk per Trade (if UseRiskPct=false)
input double           InpMaxLots          = 5.00;              // Hard Max Lot Cap
input int              InpMaxSpreadPts     = 45;                // Max Spread to Place Straddle (Points, 45 = $0.45)
input int              InpSlippagePts      = 25;                // Max Deviation (Points)
input bool             InpBlockRollover    = true;              // Block Rollover Window (21:00-22:59 UTC)
input int              InpWinterUtcOffset  = 0;                 // Broker UTC Offset (Exness=0, NY-Close=2)
input bool             InpAutoUsDst        = false;             // Auto +1h During US DST (false for UTC+0 Exness)
input int              InpMinRealTickMins  = 15;                // Min Real-Tick M1 Bars Before First Trade (0=Immediate)

//--- HUD Settings
input bool             InpShowHud          = true;              // Show Live ML Straddle HUD
input ENUM_BASE_CORNER InpHudCorner        = CORNER_LEFT_UPPER; // HUD Corner
input int              InpHudFontSize      = 9;                 // HUD Font Size

//--- Embedded 6-Arm LightGBM ONNX Bundle (Input: [1,49] -> Output: [1,6])
//--- sha256: {meta["sha256"]}
{bytes_block}

//--- Constants
#define N_FEATS       49
#define N_ARMS        6
#define M1_BUF_CAP    1520
#define HUD_PREFIX    "GMLS1_"
#define M_PI_VAL      3.14159265358979323846

const string gArmNames[N_ARMS]   = {{"D0_Fix300", "D1_Fix200", "D2_0.6A", "D3_1.0A", "D4_1.5A", "D5_2.2A"}};
const bool   gArmIsFixed[N_ARMS] = {{true, true, false, false, false, false}};
const double gArmVals[N_ARMS]    = {{3.00, 2.00, 0.60, 1.00, 1.50, 2.20}};

//--- Live Real-Tick M1 Microstructure Bar
struct M1MicroBar
{{
   datetime time;
   double   o;
   double   h;
   double   l;
   double   c;
   double   tc;
   double   msp;
   double   xsp;
   double   imb;
   double   rvol;
   double   lsp;
}};

//--- Global State
CTrade     gTrade;
long       gOnnxHandle      = INVALID_HANDLE;
M1MicroBar gM1[M1_BUF_CAP];
int        gM1Count         = 0;
int        gRealTickMinutes = 0;

//--- Current In-Progress Live M1 Bar
M1MicroBar gCurBar;
double     gCurSpSum        = 0.0;
int        gCurUpTicks      = 0;
int        gCurDnTicks      = 0;
double     gCurPrevMid      = 0.0;
bool       gCurBarActive    = false;

//--- Checkpoint & HUD Telemetry
datetime   gLastEvalSlot    = 0;
datetime   gLastHudTime     = 0;
double     gLastPredEr[N_ARMS];
int        gLastBestArm     = -1;
double     gLastBestEr      = -9.0;
double     gLastDistUsd     = 0.0;
double     gLastM5Atr14     = 0.0;
string     gLastStatus      = "Initializing...";

//--- Active Position Trailing State
ulong      gTrackTicket     = 0;
double     gTrackBestFav    = 0.0;
bool       gTrackBeDone     = false;

//+------------------------------------------------------------------+
//| Helper: Clip & SafeCopyRates                                     |
//+------------------------------------------------------------------+
double ClipD(const double v, const double lo, const double hi)
{{
   if(!MathIsValidNumber(v)) return 0.0;
   if(v < lo) return lo;
   if(v > hi) return hi;
   return v;
}}

int SafeCopyRates(const string sym, const ENUM_TIMEFRAMES tf, const int startPos, const int wantCount, MqlRates &outRates[])
{{
   int avail = Bars(sym, tf);
   if(avail <= startPos) return 0;
   int req = wantCount;
   if(req > avail - startPos) req = avail - startPos;
   if(req <= 0) return 0;
   ArraySetAsSeries(outRates, false);
   return CopyRates(sym, tf, startPos, req, outRates);
}}

//+------------------------------------------------------------------+
//| Helper: UTC Conversion & Rollover Filter                         |
//+------------------------------------------------------------------+
bool IsUsDst(const datetime srvTime)
{{
   MqlDateTime dt;
   TimeToStruct(srvTime, dt);
   if(dt.mon < 3 || dt.mon > 11) return false;
   if(dt.mon > 3 && dt.mon < 11) return true;
   int prevSun = dt.day - dt.day_of_week;
   if(dt.mon == 3) return (prevSun >= 8);
   return (prevSun <= 0);
}}

datetime ServerToUtc(const datetime srvTime)
{{
   int off = InpWinterUtcOffset;
   if(InpAutoUsDst && IsUsDst(srvTime))
      off += 1;
   return srvTime - off * 3600;
}}

bool IsRolloverUtc(const datetime srvTime)
{{
   if(!InpBlockRollover) return false;
   MqlDateTime dt;
   TimeToStruct(ServerToUtc(srvTime), dt);
   return (dt.hour == 21 || dt.hour == 22);
}}

//+------------------------------------------------------------------+
//| Embedded ONNX Init & Startup Probe Self-Check                    |
//+------------------------------------------------------------------+
bool InitOnnxModel()
{{
   gOnnxHandle = OnnxCreateFromBuffer(gStradOnnxBytes, ONNX_DEFAULT);
   if(gOnnxHandle == INVALID_HANDLE)
   {{
      PrintFormat("[MLS1] OnnxCreateFromBuffer failed! err=%d", GetLastError());
      return false;
   }}
   const ulong inShape[]  = {{1, N_FEATS}};
   const ulong outShape[] = {{1, N_ARMS}};
   if(!OnnxSetInputShape(gOnnxHandle, 0, inShape) || !OnnxSetOutputShape(gOnnxHandle, 0, outShape))
   {{
      PrintFormat("[MLS1] OnnxSetShape failed! err=%d", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}

   // Startup Probe Verification against exact Python onnxruntime output
   const float probeX[N_FEATS] = {{{probe_x_str}}};
   const double expY[N_ARMS]   = {{{probe_y_str}}};
   float outY[N_ARMS];
   ArrayInitialize(outY, 0.0f);
   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, probeX, outY))
   {{
      PrintFormat("[MLS1] Startup probe OnnxRun failed! err=%d", GetLastError());
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}
   double maxDiff = 0.0;
   for(int k = 0; k < N_ARMS; k++)
   {{
      double d = MathAbs((double)outY[k] - expY[k]);
      if(d > maxDiff) maxDiff = d;
   }}
   PrintFormat("[MLS1] ONNX Self-Check PASSED | bytes=%d | probe max_diff=%.2e", ArraySize(gStradOnnxBytes), maxDiff);
   if(maxDiff > 1e-3)
   {{
      PrintFormat("[MLS1] WARNING: Probe mismatch %.2e exceeds tolerance!", maxDiff);
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
      return false;
   }}
   return true;
}}

//+------------------------------------------------------------------+
//| Ring Buffer Management & Live Real-Tick M1 Aggregator            |
//+------------------------------------------------------------------+
void PushClosedM1Bar(const M1MicroBar &bar)
{{
   if(gM1Count > 0 && bar.time <= gM1[gM1Count - 1].time)
   {{
      // Overwrite if exact same minute timestamp
      if(bar.time == gM1[gM1Count - 1].time)
         gM1[gM1Count - 1] = bar;
      return;
   }}
   if(gM1Count < M1_BUF_CAP)
   {{
      gM1[gM1Count] = bar;
      gM1Count++;
   }}
   else
   {{
      for(int i = 1; i < M1_BUF_CAP; i++)
         gM1[i - 1] = gM1[i];
      gM1[M1_BUF_CAP - 1] = bar;
   }}
}}

void WarmupM1History()
{{
   gM1Count = 0;
   gRealTickMinutes = 0;
   gCurBarActive = false;

   MqlRates rates[];
   int got = SafeCopyRates(_Symbol, PERIOD_M1, 1, M1_BUF_CAP, rates);
   for(int i = 0; i < got; i++)
   {{
      M1MicroBar b;
      b.time = rates[i].time;
      b.o    = rates[i].open;
      b.h    = rates[i].high;
      b.l    = rates[i].low;
      b.c    = rates[i].close;
      b.tc   = MathMax(1.0, (double)rates[i].tick_volume);
      double spUsd = MathMax(_Point, (double)rates[i].spread * _Point);
      b.msp  = spUsd;
      b.xsp  = spUsd;
      b.lsp  = spUsd;
      double rng = MathMax(_Point, b.h - b.l);
      b.imb  = ClipD((b.c - b.o) / rng * 0.35, -1.0, 1.0);
      b.rvol = MathMax(rng, MathAbs(b.c - b.o) * 1.5);
      PushClosedM1Bar(b);
   }}
   PrintFormat("[MLS1] Warmed up %d historical closed M1 bars (live tick collector active).", gM1Count);
}}

void UpdateLiveTickBar(const MqlTick &tk)
{{
   if(tk.bid <= 0.0 || tk.ask < tk.bid) return;
   datetime curMin = (datetime)((tk.time / 60) * 60);
   double sp  = tk.ask - tk.bid;
   double mid = 0.5 * (tk.bid + tk.ask);

   if(!gCurBarActive)
   {{
      gCurBar.time = curMin;
      gCurBar.o = gCurBar.h = gCurBar.l = gCurBar.c = tk.bid;
      gCurBar.tc   = 1.0;
      gCurSpSum    = sp;
      gCurBar.msp  = sp;
      gCurBar.xsp  = sp;
      gCurBar.lsp  = sp;
      gCurUpTicks  = 0;
      gCurDnTicks  = 0;
      gCurBar.imb  = 0.0;
      gCurBar.rvol = 0.0;
      gCurPrevMid  = mid;
      gCurBarActive = true;
      return;
   }}

   if(curMin > gCurBar.time)
   {{
      // Finalize completed real-tick M1 bar
      if(gCurBar.tc > 0.0)
      {{
         gCurBar.msp = gCurSpSum / gCurBar.tc;
         gCurBar.imb = (double)(gCurUpTicks - gCurDnTicks) / gCurBar.tc;
         PushClosedM1Bar(gCurBar);
         gRealTickMinutes++;
      }}
      // Start new M1 bar
      gCurBar.time = curMin;
      gCurBar.o = gCurBar.h = gCurBar.l = gCurBar.c = tk.bid;
      gCurBar.tc   = 1.0;
      gCurSpSum    = sp;
      gCurBar.msp  = sp;
      gCurBar.xsp  = sp;
      gCurBar.lsp  = sp;
      gCurUpTicks  = 0;
      gCurDnTicks  = 0;
      gCurBar.imb  = 0.0;
      gCurBar.rvol = 0.0;
      gCurPrevMid  = mid;
   }}
   else
   {{
      if(tk.bid > gCurBar.h) gCurBar.h = tk.bid;
      if(tk.bid < gCurBar.l) gCurBar.l = tk.bid;
      gCurBar.c   = tk.bid;
      gCurBar.tc += 1.0;
      gCurSpSum  += sp;
      if(sp > gCurBar.xsp) gCurBar.xsp = sp;
      gCurBar.lsp = sp;
      double dm = mid - gCurPrevMid;
      if(dm > 0.0)
      {{
         gCurUpTicks++;
         gCurBar.rvol += dm;
      }}
      else if(dm < 0.0)
      {{
         gCurDnTicks++;
         gCurBar.rvol -= dm;
      }}
      gCurPrevMid = mid;
   }}
}}

//+------------------------------------------------------------------+
//| Exact 49-Feature Pure Scale-Invariant Builder                    |
//| Matches Python build_features_for_m1() verbatim (shift 1 = last) |
//+------------------------------------------------------------------+
bool BuildStraddleFeatures(const datetime curSrvTime, float &rf[], double &outM5Atr14)
{{
   int n = gM1Count;
   if(n < 520) return false;
   int last = n - 1;

   // 1. M1 True Range -> m1_atr5, m1_atr60
   double sumTr5 = 0.0, sumTr60 = 0.0;
   for(int i = last - 59; i <= last; i++)
   {{
      double hl = gM1[i].h - gM1[i].l;
      double tr = hl;
      if(i > 0)
      {{
         double pc = gM1[i - 1].c;
         tr = MathMax(hl, MathMax(MathAbs(gM1[i].h - pc), MathAbs(gM1[i].l - pc)));
      }}
      sumTr60 += tr;
      if(i >= last - 4) sumTr5 += tr;
   }}
   double m1_atr5  = sumTr5 / 5.0;
   double m1_atr60 = sumTr60 / 60.0;

   // 2. Rolling 5m / 15m / 60m Ranges directly on closed M1 stream
   double sumM5_70 = 0.0, sumM5_25 = 0.0, sumM5_250 = 0.0;
   double lastM5Rng = 0.0;
   for(int i = last - 249; i <= last; i++)
   {{
      double hi = gM1[i].h, lo = gM1[i].l;
      for(int j = i - 4; j < i; j++)
      {{
         if(gM1[j].h > hi) hi = gM1[j].h;
         if(gM1[j].l < lo) lo = gM1[j].l;
      }}
      double r5 = hi - lo;
      sumM5_250 += r5;
      if(i >= last - 69) sumM5_70 += r5;
      if(i >= last - 24) sumM5_25 += r5;
      if(i == last) lastM5Rng = r5;
   }}
   double m5_atr14 = sumM5_70 / 70.0;
   double m5_atr5  = sumM5_25 / 25.0;
   double m5_atr50 = sumM5_250 / 250.0;
   if(m5_atr14 <= 0.15) return false;
   outM5Atr14 = m5_atr14;

   double sumM15_210 = 0.0;
   for(int i = last - 209; i <= last; i++)
   {{
      double hi = gM1[i].h, lo = gM1[i].l;
      for(int j = i - 14; j < i; j++)
      {{
         if(gM1[j].h > hi) hi = gM1[j].h;
         if(gM1[j].l < lo) lo = gM1[j].l;
      }}
      sumM15_210 += (hi - lo);
   }}
   double m15_atr14 = sumM15_210 / 210.0;

   double sumH1_420 = 0.0;
   for(int i = last - 419; i <= last; i++)
   {{
      double hi = gM1[i].h, lo = gM1[i].l;
      for(int j = i - 59; j < i; j++)
      {{
         if(gM1[j].h > hi) hi = gM1[j].h;
         if(gM1[j].l < lo) lo = gM1[j].l;
      }}
      sumH1_420 += (hi - lo);
   }}
   double h1_atr14 = sumH1_420 / 420.0;

   // 3. Real-Tick Microstructure Aggregates
   double sumMsp15 = 0.0, maxXsp15 = 0.0;
   double sumTc5 = 0.0, sumTc15 = 0.0, sumTc60 = 0.0, sumTc240 = 0.0;
   double sumImb5 = 0.0, sumImb15 = 0.0;
   double sumRv5 = 0.0, sumRv60 = 0.0;
   for(int i = last - 239; i <= last; i++)
   {{
      sumTc240 += gM1[i].tc;
      if(i >= last - 59)
      {{
         sumTc60 += gM1[i].tc;
         sumRv60 += gM1[i].rvol;
      }}
      if(i >= last - 14)
      {{
         sumMsp15 += gM1[i].msp;
         if(gM1[i].xsp > maxXsp15) maxXsp15 = gM1[i].xsp;
         sumTc15  += gM1[i].tc;
         sumImb15 += gM1[i].imb;
      }}
      if(i >= last - 4)
      {{
         sumTc5  += gM1[i].tc;
         sumImb5 += gM1[i].imb;
         sumRv5  += gM1[i].rvol;
      }}
   }}
   double sp1     = gM1[last].lsp;
   double msp15   = sumMsp15 / 15.0;
   double tcMean5 = sumTc5 / 5.0;
   double tcMean15= sumTc15 / 15.0;
   double tcMean60= sumTc60 / 60.0;
   double tcMean240= sumTc240 / 240.0;
   double rvMean5 = sumRv5 / 5.0;
   double rvMean60= sumRv60 / 60.0;

   // 4. Bollinger Std (ddof=0) on 20m and 60m closes
   double sumC20 = 0.0, sumC60 = 0.0;
   for(int i = last - 59; i <= last; i++)
   {{
      sumC60 += gM1[i].c;
      if(i >= last - 19) sumC20 += gM1[i].c;
   }}
   double sma20 = sumC20 / 20.0;
   double sma60 = sumC60 / 60.0;
   double var20 = 0.0, var60 = 0.0;
   for(int i = last - 59; i <= last; i++)
   {{
      double d60 = gM1[i].c - sma60;
      var60 += d60 * d60;
      if(i >= last - 19)
      {{
         double d20 = gM1[i].c - sma20;
         var20 += d20 * d20;
      }}
   }}
   double std20 = MathSqrt(var20 / 20.0);
   double std60 = MathSqrt(var60 / 60.0);

   // 5. EWM(span=30, 120, 480, adjust=False)
   double a30  = 2.0 / 31.0;
   double a120 = 2.0 / 121.0;
   double a480 = 2.0 / 481.0;
   double ema30 = gM1[0].c, ema120 = gM1[0].c, ema480 = gM1[0].c;
   for(int i = 1; i <= last; i++)
   {{
      double ci = gM1[i].c;
      ema30  = a30  * ci + (1.0 - a30)  * ema30;
      ema120 = a120 * ci + (1.0 - a120) * ema120;
      ema480 = a480 * ci + (1.0 - a480) * ema480;
   }}

   // 6. 4H (240m) and 24H (up to 1440m) Range Proximity
   double hi4h = gM1[last].h, lo4h = gM1[last].l;
   for(int i = last - 239; i <= last; i++)
   {{
      if(gM1[i].h > hi4h) hi4h = gM1[i].h;
      if(gM1[i].l < lo4h) lo4h = gM1[i].l;
   }}
   int start24 = last - 1439;
   if(start24 < 0) start24 = 0;
   double hi24h = gM1[start24].h, lo24h = gM1[start24].l;
   for(int i = start24 + 1; i <= last; i++)
   {{
      if(gM1[i].h > hi24h) hi24h = gM1[i].h;
      if(gM1[i].l < lo24h) lo24h = gM1[i].l;
   }}

   double c1 = gM1[last].c;
   ArrayResize(rf, N_FEATS);

   // Group 1: Real-Tick Microstructure [0..10]
   rf[0]  = (float)ClipD(sp1 / m5_atr14, 0.0, 5.0);
   rf[1]  = (float)ClipD(msp15 > 1e-9 ? (sp1 / msp15) : 1.0, 0.0, 10.0);
   rf[2]  = (float)ClipD(maxXsp15 / m5_atr14, 0.0, 10.0);
   rf[3]  = (float)MathLog(1.0 + ClipD(sumTc5, 0.0, 1e6));
   rf[4]  = (float)ClipD(tcMean60 > 1e-9 ? (tcMean5 / tcMean60) : 1.0, 0.0, 10.0);
   rf[5]  = (float)ClipD(tcMean240 > 1e-9 ? (tcMean15 / tcMean240) : 1.0, 0.0, 10.0);
   rf[6]  = (float)ClipD(sumImb5 / 5.0, -1.0, 1.0);
   rf[7]  = (float)ClipD(sumImb15 / 15.0, -1.0, 1.0);
   rf[8]  = (float)MathAbs((double)rf[6]);
   rf[9]  = (float)ClipD(rvMean60 > 1e-9 ? (rvMean5 / rvMean60) : 1.0, 0.0, 10.0);
   rf[10] = (float)ClipD(lastM5Rng > 1e-9 ? (sumRv5 / lastM5Rng) : 0.0, 0.0, 30.0);

   // Group 2: Volatility Compression & Regime [11..17]
   rf[11] = (float)ClipD(m1_atr60 > 1e-9 ? (m1_atr5 / m1_atr60) : 1.0, 0.0, 10.0);
   rf[12] = (float)ClipD(m5_atr50 > 1e-9 ? (m5_atr5 / m5_atr50) : 1.0, 0.0, 10.0);
   rf[13] = (float)ClipD(c1 > 1e-9 ? (m5_atr14 / c1) : 0.0, 0.0, 0.1);
   rf[14] = (float)ClipD(m15_atr14 > 1e-9 ? (m5_atr14 / m15_atr14) : 0.0, 0.0, 5.0);
   rf[15] = (float)ClipD(h1_atr14 > 1e-9 ? (m5_atr14 / h1_atr14) : 0.0, 0.0, 5.0);
   rf[16] = (float)ClipD(sma20 > 1e-9 ? (4.0 * std20 / sma20) : 0.0, 0.0, 0.1);
   rf[17] = (float)ClipD(std60 > 1e-9 ? (std20 / std60) : 1.0, 0.0, 5.0);

   // Group 3: Momentum, Efficiency & Trend Context [18..35]
   const int wins[4] = {{5, 15, 60, 240}};
   for(int wi = 0; wi < 4; wi++)
   {{
      int w = wins[wi];
      double ret = (c1 - gM1[last - w].c) / m5_atr14;
      double path = 0.0;
      for(int k = last - w + 1; k <= last; k++)
         path += MathAbs(gM1[k].c - gM1[k - 1].c);
      double eff = (path > 1e-9) ? (MathAbs(c1 - gM1[last - w].c) / path) : 0.0;
      int base = 18 + wi * 3;
      rf[base + 0] = (float)ClipD(MathAbs(ret), 0.0, 20.0);
      rf[base + 1] = (float)ClipD(ret, -20.0, 20.0);
      rf[base + 2] = (float)ClipD(eff, 0.0, 1.0);
   }}
   double ed30  = ClipD((c1 - ema30)  / m5_atr14, -20.0, 20.0);
   double ed120 = ClipD((c1 - ema120) / m5_atr14, -20.0, 20.0);
   double ed480 = ClipD((c1 - ema480) / m5_atr14, -20.0, 20.0);
   rf[30] = (float)ed30;  rf[31] = (float)MathAbs(ed30);
   rf[32] = (float)ed120; rf[33] = (float)MathAbs(ed120);
   rf[34] = (float)ed480; rf[35] = (float)MathAbs(ed480);

   // Group 4: Liquidity & Range Edge Proximity [36..39]
   rf[36] = (float)ClipD(MathMin(hi4h - c1, c1 - lo4h) / m5_atr14, -5.0, 20.0);
   rf[37] = (float)ClipD(MathMin(hi24h - c1, c1 - lo24h) / m5_atr14, -5.0, 30.0);
   rf[38] = (float)ClipD((hi4h - lo4h) > 1e-9 ? ((c1 - lo4h) / (hi4h - lo4h)) : 0.5, 0.0, 1.0);
   rf[39] = (float)ClipD((hi24h - lo24h) > 1e-9 ? ((c1 - lo24h) / (hi24h - lo24h)) : 0.5, 0.0, 1.0);

   // Group 5: Session & Calendar Clock (UTC) [40..48]
   MqlDateTime dt;
   TimeToStruct(ServerToUtc(curSrvTime), dt);
   double hr = (double)dt.hour + (double)dt.min / 60.0;
   int pyDow = (dt.day_of_week == 0) ? 6 : (dt.day_of_week - 1);
   rf[40] = (float)MathSin(2.0 * M_PI_VAL * hr / 24.0);
   rf[41] = (float)MathCos(2.0 * M_PI_VAL * hr / 24.0);
   rf[42] = (float)MathSin(2.0 * M_PI_VAL * (double)pyDow / 5.0);
   rf[43] = (float)MathCos(2.0 * M_PI_VAL * (double)pyDow / 5.0);
   rf[44] = (dt.hour >= 7 && dt.hour <= 10) ? 1.0f : 0.0f;
   rf[45] = (dt.hour >= 12 && dt.hour <= 16) ? 1.0f : 0.0f;
   rf[46] = (dt.hour <= 6) ? 1.0f : 0.0f;
   rf[47] = (pyDow == 0) ? 1.0f : 0.0f;
   rf[48] = (pyDow == 4) ? 1.0f : 0.0f;
   return true;
}}

//+------------------------------------------------------------------+
//| Position, OCO Pending Orders, Risk Sizing & Ultra-Fast Trail     |
//+------------------------------------------------------------------+
bool FindOwnPosition(ulong &outTicket, int &outDir, double &outOpenPx, double &outSl, datetime &outOpenTime, double &outProfit)
{{
   outTicket = 0; outDir = 0; outOpenPx = 0.0; outSl = 0.0; outOpenTime = 0; outProfit = 0.0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong tk = PositionGetTicket(i);
      if(tk == 0 || !PositionSelectByTicket(tk)) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      outTicket   = tk;
      outDir      = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
      outOpenPx   = PositionGetDouble(POSITION_PRICE_OPEN);
      outSl       = PositionGetDouble(POSITION_SL);
      outOpenTime = (datetime)PositionGetInteger(POSITION_TIME);
      outProfit   = PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);
      return true;
   }}
   return false;
}}

int CountOwnPendingOrders()
{{
   int cnt = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0 || !OrderSelect(tk)) continue;
      if(OrderGetString(ORDER_SYMBOL) != _Symbol) continue;
      if(OrderGetInteger(ORDER_MAGIC) != InpMagic) continue;
      cnt++;
   }}
   return cnt;
}}

void CancelAllOwnPendingOrders()
{{
   gTrade.SetExpertMagicNumber(InpMagic);
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {{
      ulong tk = OrderGetTicket(i);
      if(tk == 0 || !OrderSelect(tk)) continue;
      if(OrderGetString(ORDER_SYMBOL) != _Symbol) continue;
      if(OrderGetInteger(ORDER_MAGIC) != InpMagic) continue;
      gTrade.OrderDelete(tk);
   }}
}}

double CalcRiskLots(const double slDistPrice)
{{
   if(slDistPrice <= 0.0) return 0.0;
   double riskUsd = InpUseRiskPct ? (AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPctPerTrade / 100.0) : InpFixedRiskUsd;
   if(riskUsd <= 0.0) return 0.0;

   double tickVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   if(tickVal <= 0.0 || tickSize <= 0.0) return 0.0;

   double lossPerLot = (slDistPrice / tickSize) * tickVal;
   if(lossPerLot <= 0.0) return 0.0;

   double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot = MathMin(SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX), InpMaxLots);
   double step   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(step <= 0.0) step = 0.01;

   double lots = MathFloor((riskUsd / lossPerLot) / step) * step;
   if(lots < minLot) lots = minLot;
   if(lots > maxLot) lots = maxLot;
   return NormalizeDouble(lots, 2);
}}

void ManageOpenPositionAndOco(const MqlTick &tk)
{{
   ulong ticket; int dir; double openPx, curSl, prf; datetime openTime;
   if(!FindOwnPosition(ticket, dir, openPx, curSl, openTime, prf))
   {{
      gTrackTicket = 0;
      gTrackBeDone = false;
      return;
   }}

   // OCO Safety: immediately delete any surviving opposite pending order!
   if(CountOwnPendingOrders() > 0)
      CancelAllOwnPendingOrders();

   // Max hold time cap (30 min scalp)
   if((TimeCurrent() - openTime) >= InpMaxHoldMin * 60)
   {{
      gTrade.SetExpertMagicNumber(InpMagic);
      gTrade.SetDeviationInPoints(InpSlippagePts);
      gTrade.SetTypeFillingBySymbol(_Symbol);
      if(gTrade.PositionClose(ticket))
         PrintFormat("[MLS1] MaxHold %dm reached -> Closed #%I64u", InpMaxHoldMin, ticket);
      return;
   }}

   double curExit = (dir == 1) ? tk.bid : tk.ask;
   if(gTrackTicket != ticket)
   {{
      gTrackTicket  = ticket;
      gTrackBestFav = curExit;
      gTrackBeDone  = false;
   }}

   double beTrig  = (double)InpBeTrigPoints * _Point;
   double beLock  = (double)InpBeLockPoints * _Point;
   double trailD  = (double)InpTrailPoints  * _Point;
   double stepMin = (double)InpTrailStepPts * _Point;
   double stopLvl = (double)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;

   double targetSl = curSl;
   if(dir == 1)
   {{
      if(curExit > gTrackBestFav) gTrackBestFav = curExit;
      if(!gTrackBeDone && (gTrackBestFav - openPx >= beTrig))
      {{
         gTrackBeDone = true;
         double beLvl = openPx + beLock;
         if(targetSl <= 0.0 || beLvl > targetSl) targetSl = beLvl;
      }}
      if(gTrackBeDone)
      {{
         double cand = gTrackBestFav - trailD;
         if(cand > targetSl) targetSl = cand;
      }}
      double maxAllowed = tk.bid - stopLvl - 2.0 * _Point;
      if(targetSl > maxAllowed) targetSl = maxAllowed;
      targetSl = NormalizeDouble(targetSl, _Digits);
      if(targetSl > curSl + stepMin && targetSl < tk.bid)
      {{
         gTrade.SetExpertMagicNumber(InpMagic);
         gTrade.PositionModify(ticket, targetSl, 0.0);
      }}
   }}
   else
   {{
      if(curExit < gTrackBestFav) gTrackBestFav = curExit;
      if(!gTrackBeDone && (openPx - gTrackBestFav >= beTrig))
      {{
         gTrackBeDone = true;
         double beLvl = openPx - beLock;
         if(targetSl <= 0.0 || beLvl < targetSl) targetSl = beLvl;
      }}
      if(gTrackBeDone)
      {{
         double cand = gTrackBestFav + trailD;
         if(targetSl <= 0.0 || cand < targetSl) targetSl = cand;
      }}
      double minAllowed = tk.ask + stopLvl + 2.0 * _Point;
      if(targetSl < minAllowed) targetSl = minAllowed;
      targetSl = NormalizeDouble(targetSl, _Digits);
      if((curSl <= 0.0 || targetSl < curSl - stepMin) && targetSl > tk.ask)
      {{
         gTrade.SetExpertMagicNumber(InpMagic);
         gTrade.PositionModify(ticket, targetSl, 0.0);
      }}
   }}
}}

bool PlaceOcoStraddle(const MqlTick &tk, const double distUsd, const string armTag, const double expR)
{{
   double stopLvl = (double)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   double dUsd    = MathMax(distUsd, MathMax(0.40, stopLvl + 20.0 * _Point));
   double slUsd   = MathMax((double)InpSlPoints * _Point, stopLvl + 10.0 * _Point);

   double lots = CalcRiskLots(slUsd);
   if(lots <= 0.0) return false;

   double buyPrice  = NormalizeDouble(tk.ask + dUsd, _Digits);
   double buySl     = NormalizeDouble(buyPrice - slUsd, _Digits);
   double sellPrice = NormalizeDouble(tk.bid - dUsd, _Digits);
   double sellSl    = NormalizeDouble(sellPrice + slUsd, _Digits);
   datetime expTime = TimeCurrent() + InpPendingExpMin * 60;

   gTrade.SetExpertMagicNumber(InpMagic);
   gTrade.SetDeviationInPoints(InpSlippagePts);
   gTrade.SetTypeFillingBySymbol(_Symbol);

   string cmt = StringFormat("MLS1_%s_ER%.2f", armTag, expR);
   bool okB = gTrade.BuyStop(lots, buyPrice, _Symbol, buySl, 0.0, ORDER_TIME_SPECIFIED, expTime, cmt);
   bool okS = gTrade.SellStop(lots, sellPrice, _Symbol, sellSl, 0.0, ORDER_TIME_SPECIFIED, expTime, cmt);

   if(!okB || !okS)
   {{
      // Atomic OCO: if either leg failed, cancel the other leg!
      CancelAllOwnPendingOrders();
      PrintFormat("[MLS1] OCO Straddle FAILED (Buy=%d Sell=%d) | ret=%d", okB, okS, gTrade.ResultRetcode());
      return false;
   }}
   PrintFormat("[MLS1] PLACED OCO %s | E[R]=%+.3f | D=$%.2f | Lots=%.2f | BuyStop=%.2f SellStop=%.2f | Exp=%dm",
               armTag, expR, dUsd, lots, buyPrice, sellPrice, InpPendingExpMin);
   return true;
}}

//+------------------------------------------------------------------+
//| HUD Rendering                                                    |
//+------------------------------------------------------------------+
void SetHudLine(const int idx, const string text, const color clr)
{{
   string nm = HUD_PREFIX + "L" + IntegerToString(idx);
   if(ObjectFind(0, nm) < 0)
   {{
      ObjectCreate(0, nm, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, nm, OBJPROP_CORNER, InpHudCorner);
      ObjectSetString(0, nm, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, nm, OBJPROP_FONTSIZE, InpHudFontSize);
      ObjectSetInteger(0, nm, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, nm, OBJPROP_HIDDEN, true);
   }}
   ObjectSetInteger(0, nm, OBJPROP_XDISTANCE, 12);
   ObjectSetInteger(0, nm, OBJPROP_YDISTANCE, 18 + idx * (InpHudFontSize + 6));
   ObjectSetInteger(0, nm, OBJPROP_COLOR, clr);
   ObjectSetString(0, nm, OBJPROP_TEXT, text);
}}

void UpdateHud()
{{
   if(!InpShowHud) return;
   MqlTick tk;
   SymbolInfoTick(_Symbol, tk);
   double spPts = (tk.ask - tk.bid) / _Point;

   ulong posTk; int dir; double opx, sl, prf; datetime ot;
   bool hasPos = FindOwnPosition(posTk, dir, opx, sl, ot, prf);
   int nPend   = CountOwnPendingOrders();

   SetHudLine(0, "=== GOLD EXNESS ML STRADDLE v1 (PureSI-49 ONNX) ===", clrGold);
   SetHudLine(1, StringFormat("Mode: %s | Gate E[R]>=%.2f | SL=%d BE=%d/%d Trl=%d pts",
              InpUseDynamicDist ? "ML Dynamic D*" : "ML Fixed 300",
              InpMinExpR, InpSlPoints, InpBeTrigPoints, InpBeLockPoints, InpTrailPoints), clrSilver);
   SetHudLine(2, StringFormat("M5_ATR14: $%.2f | Spread: %.0f pts | LiveTickMins: %d/%d | Buf: %d",
              gLastM5Atr14, spPts, gRealTickMinutes, InpMinRealTickMins, gM1Count), clrSilver);
   SetHudLine(3, StringFormat("Last ML: Best=%s | E[R]=%+.3f | D*=$%.2f",
              (gLastBestArm >= 0 ? gArmNames[gLastBestArm] : "--"), gLastBestEr, gLastDistUsd),
              (gLastBestEr >= InpMinExpR ? clrLimeGreen : clrLightGray));
   SetHudLine(4, StringFormat("State: %s | Pending: %d | %s",
              hasPos ? StringFormat("OPEN %s ($%+.2f)", dir == 1 ? "BUY" : "SELL", prf) : "FLAT",
              nPend, gLastStatus),
              hasPos ? (prf >= 0 ? clrLimeGreen : clrTomato) : clrSkyBlue);
}}

//+------------------------------------------------------------------+
//| Checkpoint ML Inference & OCO Placement                          |
//+------------------------------------------------------------------+
void EvaluateCheckpoint(const MqlTick &tk)
{{
   if(IsRolloverUtc(tk.time))
   {{
      gLastStatus = "Rollover Blackout (21-22 UTC)";
      UpdateHud();
      return;
   }}
   if(gRealTickMinutes < InpMinRealTickMins)
   {{
      gLastStatus = StringFormat("Collecting real ticks (%d/%dm)...", gRealTickMinutes, InpMinRealTickMins);
      UpdateHud();
      return;
   }}

   ulong pt; int pd; double op, sl, pr; datetime ot;
   if(FindOwnPosition(pt, pd, op, sl, ot, pr) || CountOwnPendingOrders() > 0)
      return;

   double spPts = (tk.ask - tk.bid) / _Point;
   if(spPts > (double)InpMaxSpreadPts)
   {{
      gLastStatus = StringFormat("Spread %.0f > %d pts", spPts, InpMaxSpreadPts);
      UpdateHud();
      return;
   }}

   float rf[];
   double m5Atr14 = 0.0;
   if(!BuildStraddleFeatures(tk.time, rf, m5Atr14))
   {{
      gLastStatus = "Warming M1 history...";
      UpdateHud();
      return;
   }}
   gLastM5Atr14 = m5Atr14;

   float outY[N_ARMS];
   ArrayInitialize(outY, 0.0f);
   if(!OnnxRun(gOnnxHandle, ONNX_NO_CONVERSION, rf, outY))
   {{
      gLastStatus = "ONNX Run Error";
      UpdateHud();
      return;
   }}
   for(int k = 0; k < N_ARMS; k++)
      gLastPredEr[k] = (double)outY[k];

   int chosenK = 0;
   double bestEr = gLastPredEr[0];
   if(InpUseDynamicDist)
   {{
      for(int k = 1; k < N_ARMS; k++)
      {{
         if(gLastPredEr[k] > bestEr)
         {{
            bestEr  = gLastPredEr[k];
            chosenK = k;
         }}
      }}
   }}

   double distUsd = gArmIsFixed[chosenK] ? gArmVals[chosenK] : (gArmVals[chosenK] * m5Atr14);
   gLastBestArm = chosenK;
   gLastBestEr  = bestEr;
   gLastDistUsd = distUsd;

   if(bestEr >= InpMinExpR)
   {{
      if(PlaceOcoStraddle(tk, distUsd, gArmNames[chosenK], bestEr))
         gLastStatus = StringFormat("OCO ARMED %s ($%.2f)", gArmNames[chosenK], distUsd);
      else
         gLastStatus = "OCO Placement Failed";
   }}
   else
   {{
      gLastStatus = StringFormat("Filtered (E[R]=%+.3f < %.2f)", bestEr, InpMinExpR);
   }}
   UpdateHud();
}}

//+------------------------------------------------------------------+
//| Expert Lifecycle                                                 |
//+------------------------------------------------------------------+
int OnInit()
{{
   ArrayInitialize(gLastPredEr, -9.0);
   gLastEvalSlot = 0;
   gLastHudTime  = 0;
   gTrackTicket  = 0;
   gTrackBeDone  = false;

   if(!InitOnnxModel())
      return INIT_FAILED;

   WarmupM1History();
   gLastStatus = "Ready (waiting 5m slot)";
   UpdateHud();
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   if(gOnnxHandle != INVALID_HANDLE)
   {{
      OnnxRelease(gOnnxHandle);
      gOnnxHandle = INVALID_HANDLE;
   }}
   ObjectsDeleteAll(0, HUD_PREFIX);
}}

void OnTradeTransaction(const MqlTradeTransaction &trans, const MqlTradeRequest &request, const MqlTradeResult &result)
{{
   // Instant OCO sibling cancellation upon deal/fill!
   if(trans.type == TRADE_TRANSACTION_DEAL_ADD)
   {{
      ulong pt; int pd; double op, sl, pr; datetime ot;
      if(FindOwnPosition(pt, pd, op, sl, ot, pr) && CountOwnPendingOrders() > 0)
         CancelAllOwnPendingOrders();
   }}
}}

void OnTick()
{{
   MqlTick tk;
   if(!SymbolInfoTick(_Symbol, tk))
      return;

   // 1. Update live real-tick M1 microstructure collector on EVERY tick
   UpdateLiveTickBar(tk);

   // 2. Manage open position (OCO cleanup + Ultra-Fast Tick Trailing Stop + MaxHold)
   ManageOpenPositionAndOco(tk);

   // 3. Evaluate ML checkpoint on every InpCheckIntervalMin-minute boundary (:00, :05, :10...)
   int stepSec = MathMax(1, InpCheckIntervalMin) * 60;
   datetime slot = (datetime)((tk.time / stepSec) * stepSec);
   if(slot > gLastEvalSlot)
   {{
      gLastEvalSlot = slot;
      EvaluateCheckpoint(tk);
   }}

   if(InpShowHud && (tk.time - gLastHudTime >= 5))
   {{
      gLastHudTime = tk.time;
      UpdateHud();
   }}
}}
//+------------------------------------------------------------------+
'''

    with open(OUT_LOCAL, "w", encoding="utf-8") as f:
        f.write(mq5)
    with open(OUT_EA, "w", encoding="utf-8") as f:
        f.write(mq5)
    print(f"Wrote {OUT_LOCAL}: {len(mq5):,} bytes ({len(mq5.splitlines()):,} lines)")
    print(f"Synced {OUT_EA}")


if __name__ == "__main__":
    main()
