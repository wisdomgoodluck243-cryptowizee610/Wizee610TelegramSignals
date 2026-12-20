import os
import json
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# ── TELEGRAM CREDENTIALS ─────────────────────────────────────────────────────
BOT_TOKEN = "9299072653:AAHEtbzpJqRTZhl-V7AsMUHkK9kKKADr8Eg"
CHAT_ID = "6201509197"

# ── WATCHLIST: BTC, GOLD, AND ALL 7 MAJOR FOREX PAIRS ON 4H ──────────────────
WATCHLIST = [
    {"symbol": "BTC-USD",  "name": "BTCUSD", "tf": "4h", "htf": "1d", "digits": 2},
    {"symbol": "GC=F",     "name": "XAUUSD", "tf": "4h", "htf": "1d", "digits": 2},
    {"symbol": "EURUSD=X", "name": "EURUSD", "tf": "4h", "htf": "1d", "digits": 5},
    {"symbol": "GBPUSD=X", "name": "GBPUSD", "tf": "4h", "htf": "1d", "digits": 5},
    {"symbol": "USDJPY=X", "name": "USDJPY", "tf": "4h", "htf": "1d", "digits": 3},
    {"symbol": "USDCHF=X", "name": "USDCHF", "tf": "4h", "htf": "1d", "digits": 5},
    {"symbol": "AUDUSD=X", "name": "AUDUSD", "tf": "4h", "htf": "1d", "digits": 5},
    {"symbol": "USDCAD=X", "name": "USDCAD", "tf": "4h", "htf": "1d", "digits": 5},
    {"symbol": "NZDUSD=X", "name": "NZDUSD", "tf": "4h", "htf": "1d", "digits": 5},
]

# ── STRATEGY PARAMETERS ──────────────────────────────────────────────────────
MODE = "TrendFlip"
MIN_SCORE = 3
ONE_PER_TREND = True
TRAIL_ATR_LEN = 10
TRAIL_MULT = 4.0
SWEEP_LEN = 5
MS_LEN = 3
EMA_LEN = 50
DELTA_LEN = 5
VOL_LEN = 20
DBL_TOL = 0.3
DBL_LIFE = 30
USE_ADX = True
ADX_MIN = 19.0
USE_LATE = True
MAX_DIST = 3.0
USE_HUGE = True
HUGE_MULT = 2.0
USE_SR = True
SR_LEN = 10
SR_DIST = 1.0
USE_LOCK = True
SL_BUF = 0.15
MIN_RISK = 0.5
RR1, RR2, RR3 = 1.0, 2.0, 3.0
USE_BE = True
REV_EXIT = True
USE_TRAIL_SL = True
TRAIL_DIST = 2.0

STATE_FILE = "trade_state.json"

def send_telegram(msg):
    url = "https://telegram.org" + BOT_TOKEN + "/sendMessage"
    try:
        requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=15)
        print("Sent:", msg.replace("\n", " | "))
    except Exception as e:
        print("Telegram error:", e)

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def fetch_bars(symbol, interval):
    period = "60d" if interval in ["15m", "30m", "1h", "4h"] else "2y"
    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if "Volume" not in df.columns:
        df["Volume"] = 1.0
    df["Volume"] = df["Volume"].replace(0, 1.0)
    return df

def wilder_atr(df, length):
    high, low, close = df["High"].values, df["Low"].values, df["Close"].values
    tr = np.zeros(len(df))
    tr[0] = high[0] - low[0]
    for i in range(1, len(df)):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr = np.full(len(df), np.nan)
    if len(df) >= length:
        atr[length - 1] = np.mean(tr[:length])
        for i in range(length, len(df)):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return atr

def calc_adx(df, length=14):
    high, low, close = df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    plus_dm, minus_dm, tr = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        plus_dm[i] = up if (up > dn and up > 0) else 0.0
        minus_dm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr = pd.Series(tr).ewm(alpha=1/length, adjust=False).mean().values
    pdi = 100 * pd.Series(plus_dm).ewm(alpha=1/length, adjust=False).mean().values / np.where(atr == 0, 1, atr)
    mdi = 100 * pd.Series(minus_dm).ewm(alpha=1/length, adjust=False).mean().values / np.where(atr == 0, 1, atr)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, 1, (pdi + mdi))
    return pd.Series(dx).ewm(alpha=1/length, adjust=False).mean().values

def compute_trail(df, atr_len, mult):
    atr = wilder_atr(df, atr_len)
    high, low, close = df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    up, dn, line = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    direction, prev_dir = np.ones(n, dtype=int), np.ones(n, dtype=int)
    for i in range(1, n):
        if np.isnan(atr[i]):
            continue
        hl2 = (high[i] + low[i]) / 2.0
        u = hl2 - mult * atr[i]
        d = hl2 + mult * atr[i]
        if not np.isnan(up[i - 1]) and close[i - 1] > up[i - 1]:
            u = max(u, up[i - 1])
        if not np.isnan(dn[i - 1]) and close[i - 1] < dn[i - 1]:
            d = min(d, dn[i - 1])
        prev_dir[i] = direction[i - 1]
        direction[i] = direction[i - 1]
        if direction[i] == 1 and close[i] < u:
            direction[i] = -1
        elif direction[i] == -1 and close[i] > d:
            direction[i] = 1
        up[i], dn[i] = u, d
        line[i] = u if direction[i] == 1 else d
    return direction, prev_dir, line

def pivot_high(high, i, length):
    c = i - length
    if c < length:
        return np.nan
    v = high[c]
    for k in range(1, length + 1):
        if high[c - k] >= v or high[c + k] >= v:
            return np.nan
    return v

def pivot_low(low, i, length):
    c = i - length
    if c < length:
        return np.nan
    v = low[c]
    for k in range(1, length + 1):
        if low[c - k] <= v or low[c + k] <= v:
            return np.nan
    return v

def process_pair(cfg, state):
    key = f"{cfg['name']}_{cfg['tf']}"
    st = state.get(key, {
        "started": False, "last_bar_time": "", "pos": 0, "entry": 0.0,
        "sl": 0.0, "risk": 0.0, "tp1": 0.0, "tp2": 0.0, "tp3": 0.0,
        "hits": 0, "last_sig": 0
    })

    df = fetch_bars(cfg["symbol"], cfg["tf"])
    htf_df = fetch_bars(cfg["symbol"], cfg["htf"])
    if len(df) < 60 or len(htf_df) < 20:
        return

    if not st["started"]:
        send_telegram(f"✅ Wizee610 Active: {cfg['name']} ({cfg['tf'].upper()})\nTrigger: {MODE} | Min Score: {MIN_SCORE}/6")
        st["started"] = True

    live_price = float(df["Close"].iloc[-1])
    digits = cfg.get("digits", 5)
    px = lambda v: f"{v:.{digits}f}"

    if st["pos"] != 0:
        pos = st["pos"]
        stop_hit = (live_price <= st["sl"]) if pos == 1 else (live_price >= st["sl"])
        if stop_hit:
            if st["hits"] >= 2 and USE_TRAIL_SL:
                send_telegram(f"🏁 TRAILING STOP HIT: {cfg['name']} ({cfg['tf'].upper()}) | Price: {px(live_price)}")
            elif st["hits"] > 0 and USE_BE and abs(st["sl"] - st["entry"]) < 1e-8:
                send_telegram(f"🛡 STOPPED AT ENTRY: {cfg['name']} ({cfg['tf'].upper()}) | Price: {px(live_price)}")
            else:
                send_telegram(f"🛑 SL HIT: {cfg['name']} ({cfg['tf'].upper()}) | Price: {px(live_price)}")
            st["pos"] = 0
        else:
            if st["hits"] == 0 and pos * (live_price - st["tp1"]) >= 0:
                st["hits"] = 1
                if USE_BE:
                    st["sl"] = st["entry"]
                send_telegram(f"💰 TP1 HIT: {cfg['name']} ({cfg['tf'].upper()}) | Price: {px(live_price)}"
                              + (f"\nSL moved to entry {px(st['entry'])}" if USE_BE else ""))
            if st["hits"] == 1 and pos * (live_price - st["tp2"]) >= 0:
                st["hits"] = 2
                send_telegram(f"💰 TP2 HIT: {cfg['name']} ({cfg['tf'].upper()}) | Price: {px(live_price)}"
                              + ("\nTrailing stop active" if USE_TRAIL_SL else ""))
            if st["hits"] == 2 and pos * (live_price - st["tp3"]) >= 0:
                st["hits"] = 3
                send_telegram(f"💰 TP3 HIT: {cfg['name']} ({cfg['tf'].upper()}) | Price: {px(live_price)}\nTrade complete")
                st["pos"] = 0

    closed_idx = len(df) - 2
    bar_time = str(df.index[closed_idx])
    if bar_time == st["last_bar_time"]:
        state[key] = st
        return

    st["last_bar_time"] = bar_time
    atr14 = wilder_atr(df, 14)
    adx = calc_adx(df, 14)
    ema = df["Close"].ewm(span=EMA_LEN, adjust=False).mean().values
    direction, prev_dir, trail_line = compute_trail(df, TRAIL_ATR_LEN, TRAIL_MULT)
    htf_dir, _, _ = compute_trail(htf_df, TRAIL_ATR_LEN, TRAIL_MULT)
    h_dir = int(htf_dir[-2])

    open_p, high_p, low_p, close_p, vol_p = (
        df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values, df["Volume"].values
    )

    sweep_up, sweep_dn, sr_up, sr_dn = [], [], [], []
    ms, last_ph, last_pl = 0, np.nan, np.nan
    delta = np.nan
    prev_sph, prev_spl = np.nan, np.nan
    dbl_top_bar, dbl_bot_bar = -100000, -100000
    sweep_high = sweep_low = False
    room_up = room_dn = True

    for j in range(1, closed_idx + 1):
        sph = pivot_high(high_p, j, SWEEP_LEN)
        spl = pivot_low(low_p, j, SWEEP_LEN)

        sweep_high = False
        for k in range(len(sweep_up) - 1, -1, -1):
            lv = sweep_up[k]
            if high_p[j] > lv:
                sweep_up.pop(k)
                if open_p[j] <= lv and close_p[j] < lv:
                    sweep_high = True
        if not np.isnan(sph):
            sweep_up.append(sph)
            if len(sweep_up) > 50:
                sweep_up.pop(0)

        sweep_low = False
        for k in range(len(sweep_dn) - 1, -1, -1):
            lv = sweep_dn[k]
            if low_p[j] < lv:
                sweep_dn.pop(k)
                if open_p[j] >= lv and close_p[j] > lv:
                    sweep_low = True
        if not np.isnan(spl):
            sweep_dn.append(spl)
            if len(sweep_dn) > 50:
                sweep_dn.pop(0)

        mph = pivot_high(high_p, j, MS_LEN)
        mpl = pivot_low(low_p, j, MS_LEN)
        if not np.isnan(mph):
