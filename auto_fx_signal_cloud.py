#!/usr/bin/env python3
"""
Auto FX Signal — Cloud-Ready (Flask + Daemon)
=============================================
- Runs the same signal logic in a background thread.
- Exposes endpoints:
    GET /        -> "OK" (health)
    GET /last    -> last 100 lines of output (plain text)
- Prints to stdout too (appears in logs on Render/Replit).

Deploy:
- requirements.txt:
    flask
    yfinance
    pandas
    numpy
- Procfile:
    web: python auto_fx_signal_cloud.py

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
RISK_PER_TRADE = 0.01
SPREAD_PIPS = 0.8
SLIPPAGE_PIPS = 0.2
# -------------------------- END CONFIG --------------------------

import sys
import time
from threading import Thread, Lock
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from flask import Flask

try:
    import yfinance as yf
except Exception:
    print("Please install yfinance: pip install yfinance", file=sys.stderr)
    raise

_last_lines = []
_lock = Lock()

def _append(line: str):
    with _lock:
        _last_lines.append(line)
        if len(_last_lines) > 100:
            del _last_lines[:-100]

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
    return "1y"

def poll_seconds(interval: str) -> int:
    iv = interval.lower()
    mapping = {
        "1m": 60, "2m": 120, "5m": 300, "15m": 900, "30m": 1800,
        "60m": 3600, "1h": 3600, "1d": 86400
    }
    return max(30, mapping.get(iv, 900) - 5)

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

def daemon_loop():
    last_out = {}
    period = pick_period(INTERVAL)
    sleep_s = poll_seconds(INTERVAL)
    while True:
        for ticker in WATCHLIST:
            try:
                df = fetch(ticker, period, INTERVAL)
                action, sl, tp, size_pct = plan_signal(
                    df, FAST, SLOW, REGIME_SMA, ATR_PERIOD, SL_MULT, RR,
                    SPREAD_PIPS, SLIPPAGE_PIPS, RISK_PER_TRADE
                )
                curr = (action, sl, tp, size_pct)
                if different(last_out.get(ticker), curr):
                    last_out[ticker] = curr
                    ref = float(df["Close"].iloc[-1]) if not df.empty else 1.0
                    lines = [ticker, action]
                    if action != "NO_TRADE":
                        lines.append(f"STOP_LOSS={fmt_price(sl, ref)}")
                        lines.append(f"TAKE_PROFIT={fmt_price(tp, ref)}")
                        if size_pct is not None:
                            lines.append(f"SIZE_PCT={size_pct:.2f}%")
                    msg = "\n".join(lines)
                    print(msg, flush=True)
                    _append(msg)
            except Exception as e:
                curr = ("NO_TRADE", None, None, None)
                if different(last_out.get(ticker), curr):
                    last_out[ticker] = curr
                    msg = f"{ticker}\nNO_TRADE"
                    print(msg, flush=True)
                    _append(msg)
        time.sleep(sleep_s)

# --- Flask app ---
app = Flask(__name__)

@app.get("/")
def health():
    return "OK"

@app.get("/last")
def last():
    with _lock:
        return "\n".join(_last_lines[-100:]) or "No output yet"

if __name__ == "__main__":
    Thread(target=daemon_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=8000)
