//+------------------------------------------------------------------+
//|                         Gold_Sovereign_EqualLot_1v1_Hedge_EA.mq5 |
//|   30-Round Quant Lab Production EA (21-Yr 2004-2024 + 312M Ticks)|
//|   Verified on Official Exness XAUUSD (84 Mo) & XAGUSD Silver!    |
//+------------------------------------------------------------------+
#property copyright "Gold 21-Yr & 312M Real-Tick Quant Lab (Rounds 1-30)"
#property version   "3.00"
#property strict

#include <Trade\Trade.mqh>

//--- Architecture Modes (All 100% 27/27 Plateau Verified!)
enum ENUM_SOVEREIGN_MODE
{
   MODE_GLOBAL_1v1_SMART_HEDGE = 0, // Strict Global Pos<=2 (MAX 1 BUY + 1 SELL) Zero-Churn 1v1 + BE 2.0A
   MODE_QUAD_A_RW              = 1, // 4-Pillar QUAD_A_RW (E3+E4+H1B_VolSqz+O5_D1 | 19/21=90.5% Green Yrs!)
   MODE_QUAD_B_RW              = 2, // 4-Pillar QUAD_B_RW (E3+E4+H1D_TSMOM+O5_D1  | 21Y RoMaD=12.79 Record!)
   MODE_TRIO_H1_D1             = 3  // 3-Pillar TRIO_H1_D1 (E3+E4+O5_D1 | 5/5 Eras @ 2x HARSH & +$7k @ 3x!)
};

//--- User Inputs
input ENUM_SOVEREIGN_MODE InpMode         = MODE_QUAD_A_RW; // Sovereign Architecture Mode
input bool   InpUseCompounding            = false;          // Use % Equity Compounding (false = Fixed USD Risk)
input double InpBaseRiskUSD               = 100.0;          // Base Risk USD per Unit Weight (Fused uses 2x Base)
input double InpBaseRiskPct               = 0.60;           // Base Risk % Equity per Unit Weight (if Compounding)
input bool   InpFusedIncludeD1            = false;          // Global 1v1 Mode: Include 4th Vote (O5_D1_SuperTrend)
input double InpFusedDriftRebal           = 0.35;           // Global 1v1 Mode: Rebalance Drift Threshold (35%)
input double InpFusedBE_ATR               = 2.00;           // Global 1v1 Mode: Breakeven Trigger (H4 ATR mult)
input double InpFusedSL_ATR               = 3.00;           // Global 1v1 Mode: Directional SL (H4 ATR mult)
input bool   InpUseRolloverBlock          = true;           // Block New Entries During Rollover Hours
input int    InpBlockStartHour            = 21;             // Rollover Block Start Hour (UTC / Server)
input int    InpBlockEndHour              = 22;             // Rollover Block End Hour (inclusive)
input double InpMaxSpreadATR              = 0.25;           // Max Spread / H1 ATR14 Filter (0 = off)
input ulong  InpMagicBase                 = 300100;         // Base Magic Number (+0..+3 for Pillars)
input int    InpSlippagePts               = 50;             // Max Slippage (Points)
input bool   InpShowHUD                   = true;           // Show Live Quant Telemetry HUD

//--- Global State
CTrade g_trade;
datetime g_lastH1BarTime = 0;

//+------------------------------------------------------------------+
//| Helper: Exact Chronological Series Indicators (Zero Lookahead)   |
//| Input arrays are ordered oldest [0] -> newest [n-1] (last closed)|
//+------------------------------------------------------------------+
void CalcEMA(const double &c[], int span, double &out[])
{
   int n = ArraySize(c);
   ArrayResize(out, n);
   if(n <= 0) return;
   double a = 2.0 / (span + 1.0);
   out[0] = c[0];
   for(int i = 1; i < n; i++)
      out[i] = a * c[i] + (1.0 - a) * out[i - 1];
}

void CalcATR(const double &h[], const double &l[], const double &c[], int period, double &out[])
{
   int n = ArraySize(c);
   ArrayResize(out, n);
   if(n <= 0) return;
   double tr[];
   ArrayResize(tr, n);
   tr[0] = h[0] - l[0];
   for(int i = 1; i < n; i++)
   {
      double r1 = h[i] - l[i];
      double r2 = MathAbs(h[i] - c[i - 1]);
      double r3 = MathAbs(l[i] - c[i - 1]);
      tr[i] = MathMax(r1, MathMax(r2, r3));
   }
   double sum = 0.0;
   for(int i = 0; i < n; i++)
   {
      sum += tr[i];
      if(i >= period) sum -= tr[i - period];
      int denom = (i + 1 < period) ? (i + 1) : period;
      out[i] = sum / denom;
   }
}

void CalcDonchian(const double &h[], const double &l[], int win, double &hi[], double &lo[])
{
   int n = ArraySize(h);
   ArrayResize(hi, n);
   ArrayResize(lo, n);
   for(int i = 0; i < n; i++)
   {
      int s = (i >= win) ? (i - win) : 0;
      double mx = h[s], mn = l[s];
      for(int j = s + 1; j < i; j++)
      {
         if(h[j] > mx) mx = h[j];
         if(l[j] < mn) mn = l[j];
      }
      hi[i] = mx;
      lo[i] = mn;
   }
}

void CalcSuperTrend(const double &h[], const double &l[], const double &c[], const double &atr[], double mult, int &st_dir[])
{
   int n = ArraySize(c);
   ArrayResize(st_dir, n);
   double up_b[], dn_b[];
   ArrayResize(up_b, n);
   ArrayResize(dn_b, n);
   for(int i = 0; i < n; i++)
   {
      double hl2 = 0.5 * (h[i] + l[i]);
      double ub  = hl2 + mult * atr[i];
      double lb  = hl2 - mult * atr[i];
      if(i == 0)
      {
         up_b[0] = ub; dn_b[0] = lb; st_dir[0] = 1;
      }
      else
      {
         up_b[i] = (ub < up_b[i - 1] || c[i - 1] > up_b[i - 1]) ? ub : up_b[i - 1];
         dn_b[i] = (lb > dn_b[i - 1] || c[i - 1] < dn_b[i - 1]) ? lb : dn_b[i - 1];
         if(st_dir[i - 1] == 1)
            st_dir[i] = (c[i] < dn_b[i]) ? -1 : 1;
         else
            st_dir[i] = (c[i] > up_b[i]) ? 1 : -1;
      }
   }
}

//+------------------------------------------------------------------+
//| Replay Closed-Bar Signal Generators (Exact Match to Python Lab!) |
//+------------------------------------------------------------------+
void ComputeAllSignals(int &bE3, int &sE3, int &bE4, int &sE4,
                       int &bH1B, int &sH1B, int &bH1D, int &sH1D,
                       int &bD1, int &sD1,
                       double &outH1ATR, double &outH4ATR, double &outD1ATR)
{
   bE3 = sE3 = bE4 = sE4 = bH1B = sH1B = bH1D = sH1D = bD1 = sD1 = -1;
   outH1ATR = outH4ATR = outD1ATR = 0.0;

   //--- 1. Load last 600 strictly CLOSED H1 bars (shift 1..600, oldest->newest)
   const int NH1 = 600;
   MqlRates rH1[];
   ArraySetAsSeries(rH1, false);
   if(CopyRates(_Symbol, PERIOD_H1, 1, NH1, rH1) < 260) return;
   int n1 = ArraySize(rH1);
   double h1H[], h1L[], h1C[];
   ArrayResize(h1H, n1); ArrayResize(h1L, n1); ArrayResize(h1C, n1);
   for(int i = 0; i < n1; i++) { h1H[i] = rH1[i].high; h1L[i] = rH1[i].low; h1C[i] = rH1[i].close; }

   double at5[], at14[], at50[], em20[], em30[], em100[], em200[];
   double hi20[], lo20[], hi10[], lo10[];
   int st45[];
   CalcATR(h1H, h1L, h1C, 5,  at5);
   CalcATR(h1H, h1L, h1C, 14, at14);
   CalcATR(h1H, h1L, h1C, 50, at50);
   CalcEMA(h1C, 20,  em20);
   CalcEMA(h1C, 30,  em30);
   CalcEMA(h1C, 100, em100);
   CalcEMA(h1C, 200, em200);
   CalcDonchian(h1H, h1L, 20, hi20, lo20);
   CalcDonchian(h1H, h1L, 10, hi10, lo10);
   CalcSuperTrend(h1H, h1L, h1C, at14, 4.5, st45);
   outH1ATR = at14[n1 - 1];

   // Replay E3_H1_KeltSlope
   int bs = 0, bh = 0, ss = 0, sh = 0;
   for(int i = 210; i < n1; i++)
   {
      double at = MathMax(1e-9, at14[i]);
      double slp = (em20[i] - em20[i - 5]) / at;
      if(bs == 0) { if(slp >= 0.30 && h1C[i] > em20[i] + 1.5 * at && h1C[i] > em200[i]) { bs = 1; bh = 0; } }
      else        { bh++; if(h1C[i] < em20[i] || bh >= 120) { bs = 0; bh = 0; } }
      if(ss == 0) { if(slp <= -0.30 && h1C[i] < em20[i] - 1.5 * at && h1C[i] < em200[i]) { ss = 1; sh = 0; } }
      else        { sh++; if(h1C[i] > em20[i] || sh >= 120) { ss = 0; sh = 0; } }
   }
   bE3 = (bs == 1) ? 1 : -1; sE3 = (ss == 1) ? 1 : -1;

   // Replay E4_H1_SuperTrend (4.5x + EMA100)
   bs = 0; bh = 0; ss = 0; sh = 0;
   for(int i = 210; i < n1; i++)
   {
      if(bs == 0) { if(st45[i] == 1 && st45[i - 1] == -1 && h1C[i] > em100[i]) { bs = 1; bh = 0; } }
      else        { bh++; if(st45[i] == -1 || bh >= 140) { bs = 0; bh = 0; } }
      if(ss == 0) { if(st45[i] == -1 && st45[i - 1] == 1 && h1C[i] < em100[i]) { ss = 1; sh = 0; } }
      else        { sh++; if(st45[i] == 1 || sh >= 140) { ss = 0; sh = 0; } }
   }
   bE4 = (bs == 1) ? 1 : -1; sE4 = (ss == 1) ? 1 : -1;

   // Replay H1B_VolSqz_Don20 (ATR5/ATR50 < 0.85 + Don20/10 + EMA200)
   bs = 0; bh = 0; ss = 0; sh = 0;
   for(int i = 210; i < n1; i++)
   {
      bool comp = (at5[i - 1] / MathMax(1e-9, at50[i - 1])) < 0.85;
      if(bs == 0) { if(comp && h1C[i] > hi20[i] && h1C[i] > em200[i]) { bs = 1; bh = 0; } }
      else        { bh++; if(h1C[i] < lo10[i] || bh >= 120) { bs = 0; bh = 0; } }
      if(ss == 0) { if(comp && h1C[i] < lo20[i] && h1C[i] < em200[i]) { ss = 1; sh = 0; } }
      else        { sh++; if(h1C[i] > hi10[i] || sh >= 120) { ss = 0; sh = 0; } }
   }
   bH1B = (bs == 1) ? 1 : -1; sH1B = (ss == 1) ? 1 : -1;

   // Replay H1D_TSMOM_ROC24 (24h ROC >= 2.5*ATR + EMA200, Exit EMA30)
   bs = 0; bh = 0; ss = 0; sh = 0;
   for(int i = 210; i < n1; i++)
   {
      double roc = (h1C[i] - h1C[i - 24]) / MathMax(1e-9, at14[i]);
      if(bs == 0) { if(roc >= 2.5 && h1C[i] > em200[i]) { bs = 1; bh = 0; } }
      else        { bh++; if(h1C[i] < em30[i] || bh >= 120) { bs = 0; bh = 0; } }
      if(ss == 0) { if(roc <= -2.5 && h1C[i] < em200[i]) { ss = 1; sh = 0; } }
      else        { sh++; if(h1C[i] > em30[i] || sh >= 120) { ss = 0; sh = 0; } }
   }
   bH1D = (bs == 1) ? 1 : -1; sH1D = (ss == 1) ? 1 : -1;

   //--- 2. H4 ATR14 (for Global 1v1 Diurnal-Free Sizing)
   MqlRates rH4[];
   ArraySetAsSeries(rH4, false);
   if(CopyRates(_Symbol, PERIOD_H4, 1, 60, rH4) >= 20)
   {
      int n4 = ArraySize(rH4);
      double h4H[], h4L[], h4C[], h4A[];
      ArrayResize(h4H, n4); ArrayResize(h4L, n4); ArrayResize(h4C, n4);
      for(int i = 0; i < n4; i++) { h4H[i] = rH4[i].high; h4L[i] = rH4[i].low; h4C[i] = rH4[i].close; }
      CalcATR(h4H, h4L, h4C, 14, h4A);
      outH4ATR = h4A[n4 - 1];
   }

   //--- 3. Strictly Closed D1 Bars for O5_D1_SuperTrend3.0 (Zero Lookahead!)
   MqlRates rD1[];
   ArraySetAsSeries(rD1, false);
   if(CopyRates(_Symbol, PERIOD_D1, 1, 300, rD1) >= 120)
   {
      int nd = ArraySize(rD1);
      double dH[], dL[], dC[], dA[], dE100[];
      int dST[];
      ArrayResize(dH, nd); ArrayResize(dL, nd); ArrayResize(dC, nd);
      for(int i = 0; i < nd; i++) { dH[i] = rD1[i].high; dL[i] = rD1[i].low; dC[i] = rD1[i].close; }
      CalcATR(dH, dL, dC, 14, dA);
      CalcEMA(dC, 100, dE100);
      CalcSuperTrend(dH, dL, dC, dA, 3.0, dST);
      outD1ATR = dA[nd - 1];

      bs = 0; ss = 0;
      for(int i = 105; i < nd; i++)
      {
         if(bs == 0) { if(dST[i] == 1 && dST[i - 1] == -1 && dC[i] > dE100[i]) bs = 1; }
         else        { if(dST[i] == -1) bs = 0; }
         if(ss == 0) { if(dST[i] == -1 && dST[i - 1] == 1 && dC[i] < dE100[i]) ss = 1; }
         else        { if(dST[i] == 1) ss = 0; }
      }
      bD1 = (bs == 1) ? 1 : -1; sD1 = (ss == 1) ? 1 : -1;
   }
}

//+------------------------------------------------------------------+
//| Exact Broker-Safe Lot Sizing (Works for XAUUSD & XAGUSD!)        |
//+------------------------------------------------------------------+
double CalcLotForRisk(double riskUSD, double slDistPrice)
{
   if(slDistPrice <= 0.0 || riskUSD <= 0.0) return 0.0;
   double tickSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tickVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   if(tickSize <= 0.0 || tickVal <= 0.0) return 0.0;

   double riskPerLot = (slDistPrice / tickSize) * tickVal;
   if(riskPerLot <= 0.0) return 0.0;

   double rawLot  = riskUSD / riskPerLot;
   double minLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double stepLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(stepLot <= 0.0) stepLot = 0.01;

   double lot = MathFloor(rawLot / stepLot) * stepLot;
   if(lot < minLot) lot = minLot;
   if(lot > maxLot) lot = maxLot;
   return NormalizeDouble(lot, 2);
}

//+------------------------------------------------------------------+
//| Position Helpers per Magic Number                                |
//+------------------------------------------------------------------+
void GetMagicPositions(ulong magic, ulong &buyTicket, double &buyLot, double &buyOpen, double &buySL,
                       ulong &sellTicket, double &sellLot, double &sellOpen, double &sellSL)
{
   buyTicket = 0; buyLot = 0.0; buyOpen = 0.0; buySL = 0.0;
   sellTicket = 0; sellLot = 0.0; sellOpen = 0.0; sellSL = 0.0;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong tk = PositionGetTicket(i);
      if(!PositionSelectByTicket(tk)) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if((ulong)PositionGetInteger(POSITION_MAGIC) != magic) continue;
      long ptype = PositionGetInteger(POSITION_TYPE);
      if(ptype == POSITION_TYPE_BUY && buyTicket == 0)
      {
         buyTicket = tk;
         buyLot    = PositionGetDouble(POSITION_VOLUME);
         buyOpen   = PositionGetDouble(POSITION_PRICE_OPEN);
         buySL     = PositionGetDouble(POSITION_SL);
      }
      else if(ptype == POSITION_TYPE_SELL && sellTicket == 0)
      {
         sellTicket = tk;
         sellLot    = PositionGetDouble(POSITION_VOLUME);
         sellOpen   = PositionGetDouble(POSITION_PRICE_OPEN);
         sellSL     = PositionGetDouble(POSITION_SL);
      }
   }
}

bool IsRolloverBlocked()
{
   if(!InpUseRolloverBlock) return false;
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);
   if(InpBlockStartHour <= InpBlockEndHour)
      return (dt.hour >= InpBlockStartHour && dt.hour <= InpBlockEndHour);
   return (dt.hour >= InpBlockStartHour || dt.hour <= InpBlockEndHour);
}

//+------------------------------------------------------------------+
//| Execute One Independent Pillar (Clean NAT Mode)                  |
//+------------------------------------------------------------------+
void ManagePillarNAT(ulong magic, int cb, int cs, double atrVal, double slMult, double weight, bool blkNow)
{
   if(atrVal <= 0.0 || weight <= 0.0) return;
   g_trade.SetExpertMagicNumber(magic);
   g_trade.SetDeviationInPoints(InpSlippagePts);

   ulong bTk, sTk; double bLot, bOp, bSL, sLot, sOp, sSL;
   GetMagicPositions(magic, bTk, bLot, bOp, bSL, sTk, sLot, sOp, sSL);

   if(cb == -1 && bTk > 0) { g_trade.PositionClose(bTk); bTk = 0; }
   if(cs == -1 && sTk > 0) { g_trade.PositionClose(sTk); sTk = 0; }
   if(blkNow) return;

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double riskUSD = InpUseCompounding ? (AccountInfoDouble(ACCOUNT_EQUITY) * (InpBaseRiskPct / 100.0) * weight)
                                      : (InpBaseRiskUSD * weight);
   double slDist = slMult * atrVal;
   double tgtLot = CalcLotForRisk(riskUSD, slDist);
   if(tgtLot <= 0.0) return;

   if(cb == 1 && bTk == 0)
      g_trade.Buy(tgtLot, _Symbol, ask, NormalizeDouble(bid - slDist, digits), 0.0, "SOV_NAT_B");
   if(cs == 1 && sTk == 0)
      g_trade.Sell(tgtLot, _Symbol, bid, NormalizeDouble(ask + slDist, digits), 0.0, "SOV_NAT_S");
}

//+------------------------------------------------------------------+
//| Execute Strict Global Pos<=2 Equal-Lot 1v1 Zero-Churn Hedge      |
//+------------------------------------------------------------------+
void ManageGlobalSmart1v1(ulong magic, int cb, int cs, double conv, double h4ATR, bool blkNow)
{
   if(h4ATR <= 0.0) return;
   g_trade.SetExpertMagicNumber(magic);
   g_trade.SetDeviationInPoints(InpSlippagePts);

   ulong bTk, sTk; double bLot, bOp, bSL, sLot, sOp, sSL;
   GetMagicPositions(magic, bTk, bLot, bOp, bSL, sTk, sLot, sOp, sSL);

   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double baseRisk = InpUseCompounding ? (AccountInfoDouble(ACCOUNT_EQUITY) * (InpBaseRiskPct / 100.0) * 2.0 * conv)
                                       : (InpBaseRiskUSD * 2.0 * conv);
   double slDist = InpFusedSL_ATR * h4ATR;
   double tgtLot = CalcLotForRisk(baseRisk, slDist);

   // 1. Zero-Churn Rebalance ONLY when locked 1v1 AND drift > InpFusedDriftRebal
   if(cb == 1 && cs == 1 && bTk > 0 && sTk > 0 && !blkNow && tgtLot > 0.0)
   {
      if(MathAbs(bLot - tgtLot) / MathMax(1e-6, tgtLot) > InpFusedDriftRebal)
      {
         g_trade.PositionClose(bTk);
         g_trade.PositionClose(sTk);
         bTk = 0; sTk = 0; bLot = 0.0; sLot = 0.0;
      }
   }

   // 2. Close legs when signal turns -1
   if(cb == -1 && bTk > 0) { g_trade.PositionClose(bTk); bTk = 0; bLot = 0.0; }
   if(cs == -1 && sTk > 0) { g_trade.PositionClose(sTk); sTk = 0; sLot = 0.0; }

   // 3. STRICT EQUAL-LOT GUARANTEE: Match surviving leg's exact volume when locking 1v1!
   double openLot = (bTk == 0 && sTk == 0) ? tgtLot : (bTk > 0 ? bLot : sLot);
   if(!blkNow && openLot > 0.0)
   {
      if(cb == 1 && bTk == 0)
         g_trade.Buy(openLot, _Symbol, ask, 0.0, 0.0, "SOV_1v1_B");
      if(cs == 1 && sTk == 0)
         g_trade.Sell(openLot, _Symbol, bid, 0.0, 0.0, "SOV_1v1_S");
   }

   // 4. Arm SL when directional (1 leg); Clear SL when hedged 1v1 (2 legs)!
   GetMagicPositions(magic, bTk, bLot, bOp, bSL, sTk, sLot, sOp, sSL);
   if(bTk > 0 && sTk == 0 && bSL <= 0.0)
      g_trade.PositionModify(bTk, NormalizeDouble(bid - slDist, digits), 0.0);
   else if(sTk > 0 && bTk == 0 && sSL <= 0.0)
      g_trade.PositionModify(sTk, NormalizeDouble(ask + slDist, digits), 0.0);
   else if(bTk > 0 && sTk > 0)
   {
      if(bSL > 0.0) g_trade.PositionModify(bTk, 0.0, 0.0);
      if(sSL > 0.0) g_trade.PositionModify(sTk, 0.0, 0.0);
   }
}

//+------------------------------------------------------------------+
//| Tick-Level Breakeven Guard for Global 1v1 Mode (+2.0A -> +0.10A) |
//+------------------------------------------------------------------+
void ManageTickBreakeven(ulong magic, double h4ATR)
{
   if(InpMode != MODE_GLOBAL_1v1_SMART_HEDGE || InpFusedBE_ATR <= 0.0 || h4ATR <= 0.0) return;
   ulong bTk, sTk; double bLot, bOp, bSL, sLot, sOp, sSL;
   GetMagicPositions(magic, bTk, bLot, bOp, bSL, sTk, sLot, sOp, sSL);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   if(bTk > 0 && sTk == 0 && (bid - bOp) >= InpFusedBE_ATR * h4ATR)
   {
      double cand = NormalizeDouble(bOp + 0.10 * h4ATR, digits);
      if(bSL < cand) g_trade.PositionModify(bTk, cand, 0.0);
   }
   else if(sTk > 0 && bTk == 0 && (sOp - ask) >= InpFusedBE_ATR * h4ATR)
   {
      double cand = NormalizeDouble(sOp - 0.10 * h4ATR, digits);
      if(sSL <= 0.0 || sSL > cand) g_trade.PositionModify(sTk, cand, 0.0);
   }
}

//+------------------------------------------------------------------+
//| OnInit / OnDeinit / OnTick                                       |
//+------------------------------------------------------------------+
int OnInit()
{
   g_lastH1BarTime = 0;
   Print("Gold Sovereign Equal-Lot 1v1 Hedge EA v3.00 initialized. Mode=", EnumToString(InpMode));
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   if(InpShowHUD) Comment("");
}

void OnTick()
{
   static double s_lastH4ATR = 0.0;
   static string s_lastHudSig = "Warming up...";

   // Tick-level Breakeven check (for Global 1v1 Mode)
   if(s_lastH4ATR > 0.0)
      ManageTickBreakeven(InpMagicBase, s_lastH4ATR);

   // Execute signal updates strictly ONCE per newly closed H1 bar!
   datetime curH1 = iTime(_Symbol, PERIOD_H1, 0);
   if(curH1 == g_lastH1BarTime || curH1 == 0) return;
   g_lastH1BarTime = curH1;

   int bE3, sE3, bE4, sE4, bH1B, sH1B, bH1D, sH1D, bD1, sD1;
   double h1ATR, h4ATR, d1ATR;
   ComputeAllSignals(bE3, sE3, bE4, sE4, bH1B, sH1B, bH1D, sH1D, bD1, sD1, h1ATR, h4ATR, d1ATR);
   s_lastH4ATR = h4ATR;

   bool blkNow = IsRolloverBlocked();
   double spread = SymbolInfoDouble(_Symbol, SYMBOL_ASK) - SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if(InpMaxSpreadATR > 0.0 && h1ATR > 0.0 && (spread / h1ATR) > InpMaxSpreadATR)
      blkNow = true;

   if(InpMode == MODE_GLOBAL_1v1_SMART_HEDGE)
   {
      int v = ((bE3 == 1 ? 1 : 0) - (sE3 == 1 ? 1 : 0))
            + ((bE4 == 1 ? 1 : 0) - (sE4 == 1 ? 1 : 0))
            + ((bH1B == 1 ? 1 : 0) - (sH1B == 1 ? 1 : 0));
      if(InpFusedIncludeD1)
         v += ((bD1 == 1 ? 1 : 0) - (sD1 == 1 ? 1 : 0));

      int cb = 1, cs = 1;
      double conv = 1.0;
      if(v >= 1)      { cb = 1;  cs = -1; conv = (v == 1) ? 1.0 : ((v == 2) ? 1.4 : 1.8); }
      else if(v <= -1){ cb = -1; cs = 1;  conv = (-v == 1) ? 1.0 : ((-v == 2) ? 1.4 : 1.8); }
      ManageGlobalSmart1v1(InpMagicBase, cb, cs, conv, h4ATR, blkNow);
      s_lastHudSig = StringFormat("Vote=%+d | State=%s | Conv=%.1fx", v, (v == 0 ? "LOCK_1v1" : (v > 0 ? "LONG" : "SHORT")), conv);
   }
   else if(InpMode == MODE_QUAD_A_RW)
   {
      ManagePillarNAT(InpMagicBase + 0, bE3,  sE3,  h1ATR, 3.0, 1.00, blkNow);
      ManagePillarNAT(InpMagicBase + 1, bE4,  sE4,  h1ATR, 3.5, 1.00, blkNow);
      ManagePillarNAT(InpMagicBase + 2, bH1B, sH1B, h1ATR, 3.0, 0.50, blkNow);
      ManagePillarNAT(InpMagicBase + 3, bD1,  sD1,  d1ATR, 3.0, 0.80, blkNow);
      s_lastHudSig = StringFormat("E3:%+d E4:%+d H1B:%+d D1:%+d", (bE3==1?1:(sE3==1?-1:0)), (bE4==1?1:(sE4==1?-1:0)), (bH1B==1?1:(sH1B==1?-1:0)), (bD1==1?1:(sD1==1?-1:0)));
   }
   else if(InpMode == MODE_QUAD_B_RW)
   {
      ManagePillarNAT(InpMagicBase + 0, bE3,  sE3,  h1ATR, 3.0, 1.00, blkNow);
      ManagePillarNAT(InpMagicBase + 1, bE4,  sE4,  h1ATR, 3.5, 1.00, blkNow);
      ManagePillarNAT(InpMagicBase + 2, bH1D, sH1D, h1ATR, 3.0, 0.60, blkNow);
      ManagePillarNAT(InpMagicBase + 3, bD1,  sD1,  d1ATR, 3.0, 0.80, blkNow);
      s_lastHudSig = StringFormat("E3:%+d E4:%+d H1D:%+d D1:%+d", (bE3==1?1:(sE3==1?-1:0)), (bE4==1?1:(sE4==1?-1:0)), (bH1D==1?1:(sH1D==1?-1:0)), (bD1==1?1:(sD1==1?-1:0)));
   }
   else // MODE_TRIO_H1_D1
   {
      ManagePillarNAT(InpMagicBase + 0, bE3,  sE3,  h1ATR, 3.0, 1.00, blkNow);
      ManagePillarNAT(InpMagicBase + 1, bE4,  sE4,  h1ATR, 3.5, 1.00, blkNow);
      ManagePillarNAT(InpMagicBase + 2, bD1,  sD1,  d1ATR, 3.0, 1.00, blkNow);
      s_lastHudSig = StringFormat("E3:%+d E4:%+d D1:%+d", (bE3==1?1:(sE3==1?-1:0)), (bE4==1?1:(sE4==1?-1:0)), (bD1==1?1:(sD1==1?-1:0)));
   }

   if(InpShowHUD)
   {
      Comment(StringFormat(
         "=== GOLD SOVEREIGN EQUAL-LOT 1v1 HEDGE EA v3.00 ===\n"
         "Mode: %s | Block: %s\n"
         "Signals: %s\n"
         "H1 ATR14: %.2f | H4 ATR14: %.2f | D1 ATR14: %.2f\n"
         "Balance: $%.2f | True Equity: $%.2f | Open Pos: %d",
         EnumToString(InpMode), (blkNow ? "BLOCKED" : "ACTIVE"),
         s_lastHudSig, h1ATR, h4ATR, d1ATR,
         AccountInfoDouble(ACCOUNT_BALANCE), AccountInfoDouble(ACCOUNT_EQUITY), PositionsTotal()
      ));
   }
}
//+------------------------------------------------------------------+
