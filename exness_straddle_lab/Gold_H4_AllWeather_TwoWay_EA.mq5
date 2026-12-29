//+------------------------------------------------------------------+
//|                                Gold_H4_AllWeather_TwoWay_EA.mq5 |
//|   3-Engine Strict Two-Way Dual-Regime H4 Portfolio for XAUUSD    |
//|   Engines: TW3_H4_ZigZag + TW2_H4_Turtle + TW1_H4_Squeeze        |
//|   100% Rule-Based | Latency-Immune | Verified IS 20-24 / OOS 25-26|
//+------------------------------------------------------------------+
#property copyright "Gold 21Yr Lab"
#property version   "1.00"
#property strict
#property description "XAUUSD H4 All-Weather Two-Way 3-Engine Portfolio (ZigZag 2Way + Turtle 2Way + Squeeze 2Way)"
#property description "Selected strictly on IS 2020-2024 (profitable in BOTH 21-22 bear/chop AND 23-24 bull). Sealed OOS 2025-2026 PF_1x=1.42, PF_2x=1.38."

#include <Trade\Trade.mqh>

//--- Portfolio & Risk Inputs
input int              InpMagicBase       = 214000;            // Base Magic Number (E1=+1, E2=+2, E3=+3)
input bool             InpUseRiskPct      = true;              // True = % Equity Risk | False = Fixed USD Risk
input double           InpRiskPctPerTrade = 1.00;              // Risk % of Equity per Engine Trade
input double           InpFixedRiskUsd    = 100.0;             // Fixed USD Risk per Trade (if UseRiskPct=false)
input double           InpMaxLots         = 5.00;              // Hard Maximum Lot Cap per Trade
input double           InpMaxSpreadUsd    = 1.50;              // Max Allowed Spread ($) for New Entry
input int              InpSlippagePts     = 30;                // Max Deviation (Points)
input bool             InpBlockRollover   = true;              // Block New Entries During 21:00-22:59 UTC
input int              InpWinterUtcOffset = 0;                 // Broker UTC Offset (Exness=0, NY-Close=2)
input bool             InpAutoUsDst       = false;             // Auto +1h During US DST (false for UTC+0 Exness)

//--- Engine 1: TW3_H4_ZigZag_2Way (OOS PF_1x=1.77, PF_2x=1.69, MCR26=8/12)
input bool             InpEnableE1_ZigZag = true;              // [E1] Enable H4 Causal ZigZag Two-Way
input double           InpE1_ZzAtrMult    = 2.50;              // [E1] Causal ZigZag Reversal (x ATR14)
input int              InpE1_EmaSpan      = 50;                // [E1] Trend Filter EMA Span (0 = Off)
input int              InpE1_ExitDepth    = 12;                // [E1] Depth-N SwingFlip Exit Lookback
input double           InpE1_SlAtr        = 2.50;              // [E1] Hard Stop Loss (x ATR14)
input int              InpE1_MaxHoldBars  = 160;               // [E1] Max Hold (H4 Bars)

//--- Engine 2: TW2_H4_Turtle_2Way (OOS PF_1x=1.45, PF_2x=1.38, MCR25=8/12)
input bool             InpEnableE2_Turtle = true;              // [E2] Enable H4 Donchian Turtle Two-Way
input int              InpE2_EntryDon     = 55;                // [E2] Entry Donchian Channel Lookback
input int              InpE2_ExitDon      = 12;                // [E2] Exit Donchian Channel Lookback
input int              InpE2_EmaSpan      = 200;               // [E2] Trend Filter EMA Span (0 = Off)
input double           InpE2_SlAtr        = 3.50;              // [E2] Hard Stop Loss (x ATR14)
input int              InpE2_MaxHoldBars  = 180;               // [E2] Max Hold (H4 Bars)

//--- Engine 3: TW1_H4_Squeeze_2Way (IS PF_1x=1.81, OOS PF_1x=1.06, PF_2x=1.08)
input bool             InpEnableE3_Squeeze= true;              // [E3] Enable H4 Volatility Squeeze Two-Way
input double           InpE3_CompThr      = 0.85;              // [E3] Compression Threshold (ATR5 / ATR50 < thr)
input int              InpE3_BreakDon     = 6;                 // [E3] Breakout Donchian Lookback
input int              InpE3_EmaSpan      = 0;                 // [E3] Trend Filter EMA Span (0 = Off)
input double           InpE3_SlAtr        = 3.50;              // [E3] Hard Stop Loss (x ATR14)
input double           InpE3_TpAtr        = 5.00;              // [E3] Fixed Take Profit (x ATR14)
input int              InpE3_MaxHoldBars  = 120;               // [E3] Max Hold (H4 Bars)

//--- HUD Display
input bool             InpShowHud         = true;              // Show Live Portfolio HUD
input ENUM_BASE_CORNER InpHudCorner       = CORNER_LEFT_UPPER; // HUD Corner
input int              InpHudFontSize     = 9;                 // HUD Font Size

//--- Constants & Globals
#define H4_LOOKBACK_BARS 600
#define HUD_PREFIX       "GH4TW_"

CTrade   gTrade;
datetime gLastClosedH4 = 0;
datetime gLastHudTime  = 0;
string   gLastStatus   = "Warming up...";
double   gLastAtr14    = 0.0;
double   gLastVolRatio = 0.0;
int      gLastZzDir    = 0;

//+------------------------------------------------------------------+
//| Helper: Safe CopyRates clamped to available history              |
//+------------------------------------------------------------------+
int SafeCopyRates(const string sym, const ENUM_TIMEFRAMES tf, const int startPos, const int wantCount, MqlRates &outRates[])
{
   int avail = Bars(sym, tf);
   if(avail <= startPos)
      return 0;
   int req = wantCount;
   if(req > avail - startPos)
      req = avail - startPos;
   if(req <= 0)
      return 0;
   ArraySetAsSeries(outRates, false);
   return CopyRates(sym, tf, startPos, req, outRates);
}

//+------------------------------------------------------------------+
//| Helper: US DST detection & Broker Time -> UTC conversion         |
//+------------------------------------------------------------------+
bool IsUsDst(const datetime srvTime)
{
   MqlDateTime dt;
   TimeToStruct(srvTime, dt);
   if(dt.mon < 3 || dt.mon > 11) return false;
   if(dt.mon > 3 && dt.mon < 11) return true;
   int prevSun = dt.day - dt.day_of_week;
   if(dt.mon == 3) return (prevSun >= 8);
   return (prevSun <= 0);
}

datetime ServerToUtc(const datetime srvTime)
{
   int off = InpWinterUtcOffset;
   if(InpAutoUsDst && IsUsDst(srvTime))
      off += 1;
   return srvTime - off * 3600;
}

bool IsRolloverUtc(const datetime srvTime)
{
   if(!InpBlockRollover)
      return false;
   MqlDateTime dt;
   TimeToStruct(ServerToUtc(srvTime), dt);
   return (dt.hour == 21 || dt.hour == 22);
}

//+------------------------------------------------------------------+
//| Exact Math Helpers matching Python Numba Research Engine         |
//+------------------------------------------------------------------+
void ComputeSmaAtr(const MqlRates &r[], const int n, const int period, double &outAtr[])
{
   ArrayResize(outAtr, n);
   double tr[];
   ArrayResize(tr, n);
   for(int i = 0; i < n; i++)
   {
      double hl = r[i].high - r[i].low;
      if(i == 0)
         tr[i] = hl;
      else
      {
         double pc = r[i - 1].close;
         double hc = MathAbs(r[i].high - pc);
         double lc = MathAbs(r[i].low - pc);
         tr[i] = MathMax(hl, MathMax(hc, lc));
      }
   }
   double sum = 0.0;
   for(int i = 0; i < n; i++)
   {
      sum += tr[i];
      if(i >= period)
         sum -= tr[i - period];
      int cnt = (i + 1 < period) ? (i + 1) : period;
      outAtr[i] = sum / (double)cnt;
   }
}

void ComputeEma(const MqlRates &r[], const int n, const int span, double &outEma[])
{
   ArrayResize(outEma, n);
   if(n <= 0) return;
   if(span <= 1)
   {
      for(int i = 0; i < n; i++) outEma[i] = r[i].close;
      return;
   }
   double a = 2.0 / ((double)span + 1.0);
   outEma[0] = r[0].close;
   for(int i = 1; i < n; i++)
      outEma[i] = a * r[i].close + (1.0 - a) * outEma[i - 1];
}

// Strictly prior `win` bars before index `idx`: [idx - win .. idx - 1]
double PriorHighestHigh(const MqlRates &r[], const int idx, const int win)
{
   int s = idx - win;
   if(s < 0) s = 0;
   double mx = r[s].high;
   for(int j = s + 1; j < idx; j++)
      if(r[j].high > mx) mx = r[j].high;
   return mx;
}

double PriorLowestLow(const MqlRates &r[], const int idx, const int win)
{
   int s = idx - win;
   if(s < 0) s = 0;
   double mn = r[s].low;
   for(int j = s + 1; j < idx; j++)
      if(r[j].low < mn) mn = r[j].low;
   return mn;
}

void ComputeCausalZigZag(const MqlRates &r[], const double &atr14[], const int n, const double kMult, int &outSig[], int &outLastDir)
{
   ArrayResize(outSig, n);
   ArrayInitialize(outSig, 0);
   outLastDir = 0;
   if(n <= 15) return;

   int d = 1;
   double ex = r[14].high;
   for(int t = 15; t < n; t++)
   {
      double at = atr14[t];
      if(at <= 1e-9) continue;
      if(d == 1)
      {
         if(r[t].high > ex) ex = r[t].high;
         if((ex - r[t].low) >= kMult * at)
         {
            d = -1;
            ex = r[t].low;
            outSig[t] = -1;
         }
      }
      else
      {
         if(r[t].low < ex) ex = r[t].low;
         if((r[t].high - ex) >= kMult * at)
         {
            d = 1;
            ex = r[t].high;
            outSig[t] = 1;
         }
      }
   }
   outLastDir = d;
}

//+------------------------------------------------------------------+
//| Position Lookup & Risk-Based Lot Sizing                          |
//+------------------------------------------------------------------+
bool FindEnginePosition(const long magic, ulong &outTicket, int &outDir, datetime &outOpenTime, double &outProfit)
{
   outTicket = 0;
   outDir = 0;
   outOpenTime = 0;
   outProfit = 0.0;
   int total = PositionsTotal();
   for(int i = total - 1; i >= 0; i--)
   {
      ulong tk = PositionGetTicket(i);
      if(tk == 0) continue;
      if(!PositionSelectByTicket(tk)) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != magic) continue;
      long ptype = PositionGetInteger(POSITION_TYPE);
      outTicket = tk;
      outDir = (ptype == POSITION_TYPE_BUY) ? 1 : -1;
      outOpenTime = (datetime)PositionGetInteger(POSITION_TIME);
      outProfit = PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);
      return true;
   }
   return false;
}

double CalcRiskLots(const double slDistPrice)
{
   if(slDistPrice <= 0.0) return 0.0;
   double riskUsd = InpUseRiskPct ? (AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPctPerTrade / 100.0) : InpFixedRiskUsd;
   if(riskUsd <= 0.0) return 0.0;

   double tickVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   if(tickVal <= 0.0 || tickSize <= 0.0) return 0.0;

   double lossPerLot = (slDistPrice / tickSize) * tickVal;
   if(lossPerLot <= 0.0) return 0.0;

   double rawLots = riskUsd / lossPerLot;
   double minLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot  = MathMin(SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX), InpMaxLots);
   double step    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(step <= 0.0) step = 0.01;

   double lots = MathFloor(rawLots / step) * step;
   if(lots < minLot) lots = minLot;
   if(lots > maxLot) lots = maxLot;
   return NormalizeDouble(lots, 2);
}

bool OpenEngineTrade(const long magic, const string tag, const int dir, const double slDistPrice, const double tpDistPrice)
{
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if(ask <= 0.0 || bid <= 0.0) return false;

   double spreadUsd = ask - bid;
   if(spreadUsd > InpMaxSpreadUsd)
   {
      PrintFormat("[H4_TW] %s entry skipped: spread=%.3f > max=%.3f", tag, spreadUsd, InpMaxSpreadUsd);
      return false;
   }

   double minStop = (double)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   double slDist  = MathMax(slDistPrice, minStop + 10.0 * _Point);
   double tpDist  = (tpDistPrice > 0.0) ? MathMax(tpDistPrice, minStop + 10.0 * _Point) : 0.0;

   double lots = CalcRiskLots(slDist);
   if(lots <= 0.0) return false;

   double entry = (dir == 1) ? ask : bid;
   double slPx  = NormalizeDouble(entry - dir * slDist, _Digits);
   double tpPx  = (tpDist > 0.0) ? NormalizeDouble(entry + dir * tpDist, _Digits) : 0.0;

   gTrade.SetExpertMagicNumber(magic);
   gTrade.SetDeviationInPoints(InpSlippagePts);
   gTrade.SetTypeFillingBySymbol(_Symbol);

   bool ok = (dir == 1)
      ? gTrade.Buy(lots, _Symbol, 0.0, slPx, tpPx, tag)
      : gTrade.Sell(lots, _Symbol, 0.0, slPx, tpPx, tag);

   if(ok)
      PrintFormat("[H4_TW] OPEN %s %s %.2f lots | Entry=%.2f SL=%.2f TP=%.2f",
                  tag, (dir == 1 ? "BUY" : "SELL"), lots, entry, slPx, tpPx);
   else
      PrintFormat("[H4_TW] OPEN FAILED %s | ret=%d (%s)",
                  tag, gTrade.ResultRetcode(), gTrade.ResultRetcodeDescription());
   return ok;
}

bool CloseEngineTrade(const long magic, const ulong ticket, const string tag, const string reason)
{
   gTrade.SetExpertMagicNumber(magic);
   gTrade.SetDeviationInPoints(InpSlippagePts);
   gTrade.SetTypeFillingBySymbol(_Symbol);
   bool ok = gTrade.PositionClose(ticket);
   if(ok)
      PrintFormat("[H4_TW] CLOSE %s #%I64u | Reason=%s", tag, ticket, reason);
   else
      PrintFormat("[H4_TW] CLOSE FAILED %s #%I64u | ret=%d", tag, ticket, gTrade.ResultRetcode());
   return ok;
}

//+------------------------------------------------------------------+
//| HUD Rendering                                                    |
//+------------------------------------------------------------------+
void SetHudLine(const int idx, const string text, const color clr)
{
   string nm = HUD_PREFIX + "L" + IntegerToString(idx);
   if(ObjectFind(0, nm) < 0)
   {
      ObjectCreate(0, nm, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, nm, OBJPROP_CORNER, InpHudCorner);
      ObjectSetString(0, nm, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, nm, OBJPROP_FONTSIZE, InpHudFontSize);
      ObjectSetInteger(0, nm, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, nm, OBJPROP_HIDDEN, true);
   }
   ObjectSetInteger(0, nm, OBJPROP_XDISTANCE, 12);
   ObjectSetInteger(0, nm, OBJPROP_YDISTANCE, 18 + idx * (InpHudFontSize + 6));
   ObjectSetInteger(0, nm, OBJPROP_COLOR, clr);
   ObjectSetString(0, nm, OBJPROP_TEXT, text);
}

void UpdateHud()
{
   if(!InpShowHud) return;
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double sp  = ask - bid;

   ulong t1, t2, t3; int d1, d2, d3; datetime ot1, ot2, ot3; double p1, p2, p3;
   bool o1 = FindEnginePosition(InpMagicBase + 1, t1, d1, ot1, p1);
   bool o2 = FindEnginePosition(InpMagicBase + 2, t2, d2, ot2, p2);
   bool o3 = FindEnginePosition(InpMagicBase + 3, t3, d3, ot3, p3);

   SetHudLine(0, "=== GOLD H4 ALL-WEATHER TWO-WAY PORTFOLIO (v1.00) ===", clrGold);
   SetHudLine(1, StringFormat("H4 ATR14: $%.2f | VolRatio(5/50): %.2f | ZZ Dir: %s | Spread: $%.2f",
              gLastAtr14, gLastVolRatio, (gLastZzDir == 1 ? "UP" : (gLastZzDir == -1 ? "DN" : "--")), sp), clrSilver);
   SetHudLine(2, StringFormat("[E1 ZigZag ] %s | %s",
              InpEnableE1_ZigZag ? "ON " : "OFF",
              o1 ? StringFormat("%s ($%+.2f)", d1 == 1 ? "LONG " : "SHORT", p1) : "FLAT"),
              o1 ? (p1 >= 0 ? clrLimeGreen : clrTomato) : clrLightGray);
   SetHudLine(3, StringFormat("[E2 Turtle ] %s | %s",
              InpEnableE2_Turtle ? "ON " : "OFF",
              o2 ? StringFormat("%s ($%+.2f)", d2 == 1 ? "LONG " : "SHORT", p2) : "FLAT"),
              o2 ? (p2 >= 0 ? clrLimeGreen : clrTomato) : clrLightGray);
   SetHudLine(4, StringFormat("[E3 Squeeze] %s | %s",
              InpEnableE3_Squeeze ? "ON " : "OFF",
              o3 ? StringFormat("%s ($%+.2f)", d3 == 1 ? "LONG " : "SHORT", p3) : "FLAT"),
              o3 ? (p3 >= 0 ? clrLimeGreen : clrTomato) : clrLightGray);
   SetHudLine(5, "Status: " + gLastStatus + (IsRolloverUtc(TimeCurrent()) ? " [ROLLOVER BLOCK]" : ""), clrSkyBlue);
}

//+------------------------------------------------------------------+
//| Core H4 Bar Evaluation (Zero Lookahead — Closed H4 Bars Only)    |
//+------------------------------------------------------------------+
void EvaluateClosedH4Bar()
{
   MqlRates r[];
   int n = SafeCopyRates(_Symbol, PERIOD_H4, 1, H4_LOOKBACK_BARS, r);
   if(n < 220)
   {
      gLastStatus = StringFormat("Warming H4 history (%d/220 bars)...", n);
      UpdateHud();
      return;
   }

   int b = n - 1; // Latest CLOSED H4 bar
   double atr5[], atr14[], atr50[];
   ComputeSmaAtr(r, n, 5, atr5);
   ComputeSmaAtr(r, n, 14, atr14);
   ComputeSmaAtr(r, n, 50, atr50);

   double at = atr14[b];
   if(at <= 1e-6) return;

   gLastAtr14    = at;
   gLastVolRatio = (atr50[b] > 1e-9) ? (atr5[b] / atr50[b]) : 1.0;

   int zzSig[];
   ComputeCausalZigZag(r, atr14, n, InpE1_ZzAtrMult, zzSig, gLastZzDir);

   double emaE1[], emaE2[], emaE3[];
   if(InpE1_EmaSpan > 0) ComputeEma(r, n, InpE1_EmaSpan, emaE1);
   if(InpE2_EmaSpan > 0) ComputeEma(r, n, InpE2_EmaSpan, emaE2);
   if(InpE3_EmaSpan > 0) ComputeEma(r, n, InpE3_EmaSpan, emaE3);

   double closeB   = r[b].close;
   bool   rollover = IsRolloverUtc(TimeCurrent());

   //------------------------------------------------------------------
   // ENGINE 1: TW3_H4_ZigZag_2Way (MagicBase + 1)
   //------------------------------------------------------------------
   if(InpEnableE1_ZigZag)
   {
      long magic = InpMagicBase + 1;
      ulong tk; int dir; datetime ot; double prf;
      if(FindEnginePosition(magic, tk, dir, ot, prf))
      {
         int barsHeld = iBarShift(_Symbol, PERIOD_H4, ot, false);
         double exHi = PriorHighestHigh(r, b, InpE1_ExitDepth);
         double exLo = PriorLowestLow(r, b, InpE1_ExitDepth);
         bool sigExit = (dir == 1 && closeB < exLo) || (dir == -1 && closeB > exHi);
         if(sigExit)
            CloseEngineTrade(magic, tk, "H4_TW3_ZigZag", "Depth12_SwingFlip");
         else if(barsHeld >= InpE1_MaxHoldBars)
            CloseEngineTrade(magic, tk, "H4_TW3_ZigZag", "MaxHold");
      }
      else if(!rollover)
      {
         int s = zzSig[b];
         if(s == 1 && (InpE1_EmaSpan <= 0 || closeB > emaE1[b]))
            OpenEngineTrade(magic, "H4_TW3_ZigZag", 1, InpE1_SlAtr * at, 0.0);
         else if(s == -1 && (InpE1_EmaSpan <= 0 || closeB < emaE1[b]))
            OpenEngineTrade(magic, "H4_TW3_ZigZag", -1, InpE1_SlAtr * at, 0.0);
      }
   }

   //------------------------------------------------------------------
   // ENGINE 2: TW2_H4_Turtle_2Way (MagicBase + 2)
   //------------------------------------------------------------------
   if(InpEnableE2_Turtle)
   {
      long magic = InpMagicBase + 2;
      ulong tk; int dir; datetime ot; double prf;
      if(FindEnginePosition(magic, tk, dir, ot, prf))
      {
         int barsHeld = iBarShift(_Symbol, PERIOD_H4, ot, false);
         double exHi = PriorHighestHigh(r, b, InpE2_ExitDon);
         double exLo = PriorLowestLow(r, b, InpE2_ExitDon);
         bool sigExit = (dir == 1 && closeB < exLo) || (dir == -1 && closeB > exHi);
         if(sigExit)
            CloseEngineTrade(magic, tk, "H4_TW2_Turtle", "Donchian12_Exit");
         else if(barsHeld >= InpE2_MaxHoldBars)
            CloseEngineTrade(magic, tk, "H4_TW2_Turtle", "MaxHold");
      }
      else if(!rollover)
      {
         double entHi = PriorHighestHigh(r, b, InpE2_EntryDon);
         double entLo = PriorLowestLow(r, b, InpE2_EntryDon);
         bool buyOk  = (closeB > entHi) && (InpE2_EmaSpan <= 0 || closeB > emaE2[b]);
         bool sellOk = (closeB < entLo) && (InpE2_EmaSpan <= 0 || closeB < emaE2[b]);
         if(buyOk && !sellOk)
            OpenEngineTrade(magic, "H4_TW2_Turtle", 1, InpE2_SlAtr * at, 0.0);
         else if(sellOk && !buyOk)
            OpenEngineTrade(magic, "H4_TW2_Turtle", -1, InpE2_SlAtr * at, 0.0);
      }
   }

   //------------------------------------------------------------------
   // ENGINE 3: TW1_H4_Squeeze_2Way (MagicBase + 3)
   //------------------------------------------------------------------
   if(InpEnableE3_Squeeze)
   {
      long magic = InpMagicBase + 3;
      ulong tk; int dir; datetime ot; double prf;
      if(FindEnginePosition(magic, tk, dir, ot, prf))
      {
         int barsHeld = iBarShift(_Symbol, PERIOD_H4, ot, false);
         if(barsHeld >= InpE3_MaxHoldBars)
            CloseEngineTrade(magic, tk, "H4_TW1_Squeeze", "MaxHold");
      }
      else if(!rollover && b >= 2)
      {
         // Compression on prior bar (b-1) strictly matching Python comp[1:] = vr[:-1] < ct
         double prevVr = (atr50[b - 1] > 1e-9) ? (atr5[b - 1] / atr50[b - 1]) : 9.99;
         if(prevVr < InpE3_CompThr)
         {
            double brkHi = PriorHighestHigh(r, b, InpE3_BreakDon);
            double brkLo = PriorLowestLow(r, b, InpE3_BreakDon);
            bool buyOk  = (closeB > brkHi) && (InpE3_EmaSpan <= 0 || closeB > emaE3[b]);
            bool sellOk = (closeB < brkLo) && (InpE3_EmaSpan <= 0 || closeB < emaE3[b]);
            if(buyOk && !sellOk)
               OpenEngineTrade(magic, "H4_TW1_Squeeze", 1, InpE3_SlAtr * at, InpE3_TpAtr * at);
            else if(sellOk && !buyOk)
               OpenEngineTrade(magic, "H4_TW1_Squeeze", -1, InpE3_SlAtr * at, InpE3_TpAtr * at);
         }
      }
   }

   gLastStatus = StringFormat("Evaluated H4 %s", TimeToString(r[b].time, TIME_DATE | TIME_MINUTES));
   UpdateHud();
}

//+------------------------------------------------------------------+
//| Expert Lifecycle                                                 |
//+------------------------------------------------------------------+
int OnInit()
{
   gLastClosedH4 = 0;
   gLastHudTime  = 0;

   ENUM_ACCOUNT_MARGIN_MODE mmode = (ENUM_ACCOUNT_MARGIN_MODE)AccountInfoInteger(ACCOUNT_MARGIN_MODE);
   if(mmode != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING)
      Print("[H4_TW] WARNING: Account is NOT Hedging mode! Multi-engine simultaneous positions work best on a Hedging account.");

   PrintFormat("[H4_TW] Initialized on %s | MagicBase=%d | E1_ZZ=%s E2_Turtle=%s E3_Squeeze=%s | Risk=%s",
               _Symbol, InpMagicBase,
               InpEnableE1_ZigZag ? "ON" : "OFF",
               InpEnableE2_Turtle ? "ON" : "OFF",
               InpEnableE3_Squeeze ? "ON" : "OFF",
               InpUseRiskPct ? StringFormat("%.2f%%", InpRiskPctPerTrade) : StringFormat("$%.2f", InpFixedRiskUsd));

   UpdateHud();
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   ObjectsDeleteAll(0, HUD_PREFIX);
}

void OnTick()
{
   datetime latestClosed = iTime(_Symbol, PERIOD_H4, 1);
   if(latestClosed > 0 && latestClosed != gLastClosedH4)
   {
      gLastClosedH4 = latestClosed;
      EvaluateClosedH4Bar();
      return;
   }

   datetime now = TimeCurrent();
   if(InpShowHud && (now - gLastHudTime >= 10))
   {
      gLastHudTime = now;
      UpdateHud();
   }
}
//+------------------------------------------------------------------+
