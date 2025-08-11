#!/usr/bin/env python3
"""
Auto FX Signal Daemon — runs 24/7 and prints ONLY when the signal changes.
===========================================================================
Output on change (per ticker):
    <TICKER>
    BUY/SELL/NO_TRADE
    STOP_LOSS=<number>         (omitted for NO_TRADE)
    TAKE_PROFIT=<number>       (omitted for NO_TRADE)
    SIZE_PCT=<percent>         (shown if RISK_PER_TRADE > 0)

CONFIG below controls watchlist, timeframe, risk and costs.
Runs forever until you press Ctrl+C.

Dependencies:
    pip install --upgrade yfinance pandas numpy

EDUCATIONAL USE ONLY. NOT FINANCIAL ADVICE.
"""

# ---------------------------- CONFIG ----------------------------
WATCHLIST = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
INTERVAL = "15m"      # "1m","2m","5m","15m","30m","60m","1h","1d"
FAST = 10
SLOW = 20
REGIME_SMA = 200
ATR_PERIOD = 14
SL_MULT = 1.5
RR = 2.0
RISK_PER_TRADE = 0.01   # 1% suggested size; set 0 to hide SIZE_PCT
SPREAD_PIPS = 0.8
SLIPPAGE_PIPS = 0.2
LOG_FILE = None         # e.g., "signals.csv" to log changes
# -------------------------- END CONFIG --------------------------

import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:
    print("Please install yfinance: pip install yfinance", file=sys.stderr)
    raise


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(1, window//2)).mean()


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h-l), (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def guess_pip(price: float) -> float:
    if price <= 0:
        return 0.0001
    if price >= 100:   # JPY-like
        return 0.01
    if price >= 10:
        return 0.001
    if price >= 1:
        return 0.0001
    return 0.00001


def fmt_price(x: float, ref: float) -> str:
    m = abs(ref) if ref != 0 else 1.0
    if m >= 1000:
        return f"{x:.2f}"
    elif m >= 100:
        return f"{x:.3f}"
    elif m >= 10:
        return f"{x:.4f}"
    elif m >= 1:
        return f"{x:.5f}"
    else:
        return f"{x:.6f}"


def pick_period(interval: str) -> str:
    iv = interval.lower()
    if iv in {"1m","2m"}:
        return "7d"
    if iv in {"5m","15m","30m"}:
        return "60d"
    if iv in {"60m","1h"}:
        return "730d"
    return "1y"  # daily and others


def poll_seconds(interval: str) -> int:
    iv = interval.lower()
    mapping = {
        "1m": 60, "2m": 120, "5m": 300, "15m": 900, "30m": 1800,
        "60m": 3600, "1h": 3600, "1d": 86400
    }
    return max(30, mapping.get(iv, 900) - 5)  # small buffer


def fetch(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise ValueError(f"No data for {ticker} ({period}, {interval})")
    return df.rename(columns=str.title).dropna(subset=["Close"])


def plan_signal(df: pd.DataFrame,
                fast: int, slow: int, regime_sma: int,
                atr_period: int, sl_mult: float, rr: float,
                spread_pips: float, slippage_pips: float,
                risk_per_trade: float):
    close = df["Close"]
    f = sma(close, fast).iloc[-1]
    s = sma(close, slow).iloc[-1]
    regime = sma(close, regime_sma).iloc[-1]
    if np.isnan(f) or np.isnan(s) or np.isnan(regime):
        return ("NO_TRADE", None, None, None)

    last_close = float(close.iloc[-1])
    pip = guess_pip(last_close)
    spread = spread_pips * pip
    slippage = slippage_pips * pip
    atr_val = float(atr(df, atr_period).iloc[-1])
    if np.isnan(atr_val):
        return ("NO_TRADE", None, None, None)

    # Direction with regime filter
    if f > s and last_close >= regime:
        action = "BUY"
        sl = last_close - sl_mult * atr_val - (spread + slippage)
        tp = last_close + rr * sl_mult * atr_val - (spread + slippage)
    elif f < s and last_close <= regime:
        action = "SELL"
        sl = last_close + sl_mult * atr_val + (spread + slippage)
        tp = last_close - rr * sl_mult * atr_val + (spread + slippage)
    else:
        return ("NO_TRADE", None, None, None)

    size_pct = risk_per_trade * 100.0 if risk_per_trade and risk_per_trade > 0 else None
    return (action, sl, tp, size_pct)


def log_change(path: str, ts_utc: str, ticker: str, action: str, sl: float, tp: float, size_pct):
    if not path:
        return
    import csv, os
    header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["timestamp_utc","ticker","action","stop_loss","take_profit","size_pct"])
        w.writerow([ts_utc, ticker, action,
                    f"{sl:.10f}" if sl is not None else "",
                    f"{tp:.10f}" if tp is not None else "",
                    f"{size_pct:.2f}%" if size_pct is not None else ""])


def different(prev, curr, tol: float = 1e-10) -> bool:
    if prev is None:
        return True
    pa, psl, ptp, psz = prev
    ca, csl, ctp, csz = curr
    if pa != ca:
        return True
    if (psl is None) != (csl is None): return True
    if (ptp is None) != (ctp is None): return True
    if csl is not None and abs(psl - csl) > tol: return True
    if ctp is not None and abs(ptp - ctp) > tol: return True
    if (psz is None) != (csz is None): return True
    if psz is not None and csz is not None and abs(psz - csz) > 1e-6: return True
    return False


def main():
    last_output = {}  # ticker -> (action, sl, tp, size_pct)
    period = pick_period(INTERVAL)
    sleep_s = poll_seconds(INTERVAL)
    try:
        while True:
            for ticker in WATCHLIST:
                try:
                    df = fetch(ticker, period, INTERVAL)
                    action, sl, tp, size_pct = plan_signal(
                        df,
                        FAST, SLOW, REGIME_SMA,
                        ATR_PERIOD, SL_MULT, RR,
                        SPREAD_PIPS, SLIPPAGE_PIPS,
                        RISK_PER_TRADE
                    )
                    curr = (action, sl, tp, size_pct)
                    if different(last_output.get(ticker), curr):
                        last_output[ticker] = curr
                        ref = float(df["Close"].iloc[-1]) if not df.empty else 1.0
                        print(ticker)
                        print(action)
                        if action != "NO_TRADE":
                            print(f"STOP_LOSS={fmt_price(sl, ref)}")
                            print(f"TAKE_PROFIT={fmt_price(tp, ref)}")
                            if size_pct is not None:
                                print(f"SIZE_PCT={size_pct:.2f}%")
                        # optional log
                        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        log_change(LOG_FILE, ts, ticker, action, sl, tp, size_pct)
                except Exception:
                    curr = ("NO_TRADE", None, None, None)
                    if different(last_output.get(ticker), curr):
                        last_output[ticker] = curr
                        print(ticker)
                        print("NO_TRADE")
            time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
