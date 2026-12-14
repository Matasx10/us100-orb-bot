#!/usr/bin/env python3
"""
US100 ORB Retest bot -> Telegram

Same rules as the TradingView script "US100 ORB Retest Signals v1.2":
  - Opening range: 9:30-9:45 New York (16:30-16:45 Vilnius), 5-minute bars
  - Filter: range must be 15-50% of the previous days' daily ATR(14)
  - Breakout: a 5-min close outside the box sets the direction
  - Entry: retest of the broken edge + rejection candle, on the VWAP side
  - Stop: box middle. TP1 = edge + 0.5 x range (close half, stop to entry). TP2 = edge + 1 x range
  - No entry after 12:00 New York (19:00 Vilnius). Close everything by 22:45 Vilnius.

Data: Alpaca's free real-time IEX feed for QQQ (the Nasdaq-100 ETF): box, breakout, retest, VWAP.
Levels are converted to US100 points with the ^NDX/QQQ ratio from yesterday's closes,
plus "us100_offset" so they match XTB's US100.

Signals only. It does not place trades. Untested with real money: log the signals first.

Usage:
  python3 orb_bot.py                  run today's session (start any time before 16:30 Vilnius)
  python3 orb_bot.py --skip           send "skip today" and exit (news days, holidays)
  python3 orb_bot.py --test-telegram  send a test message
  python3 orb_bot.py --get-chat-id    print your Telegram chat id (message your bot first)
  python3 orb_bot.py --check-offset   show the current ^NDX price to compare with xStation
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
VILNIUS = ZoneInfo("Europe/Vilnius")
HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.json"
JOURNAL_PATH = HERE / "orb_journal.csv"

DEFAULTS = {
    "telegram_token": "",
    "telegram_chat_id": "",
    "us100_offset": 0.0,       # XTB US100 price minus ^NDX price (check once with --check-offset)
    "alpaca_key": "",
    "alpaca_secret": "",
    "symbol": "QQQ",           # real-time signals from Alpaca's free IEX feed
    "ndx_per_qqq": 0.0,        # US100 points per 1 QQQ dollar; 0 = work it out automatically
    "atr_len": 14,
    "min_pct": 15.0,
    "max_pct": 50.0,
    "tol_pct": 10.0,
    "use_vwap": True,
    "poll_seconds": 20,
    "bar_delay_seconds": 15,   # wait this long after a bar closes before trusting it
}

OR_START = dtime(9, 30)
OR_END = dtime(9, 45)
ENTRY_END = dtime(12, 0)
BAR = timedelta(minutes=5)


# ---------------------------------------------------------------- config
def load_config() -> dict:
    """config.json (on a computer) and/or environment variables (in the cloud)."""
    import os
    cfg = dict(DEFAULTS)
    cfg["skip_dates"] = ""
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    env = {"TELEGRAM_TOKEN": "telegram_token", "TELEGRAM_CHAT_ID": "telegram_chat_id",
           "US100_OFFSET": "us100_offset", "SKIP_DATES": "skip_dates",
           "ALPACA_KEY": "alpaca_key", "ALPACA_SECRET": "alpaca_secret"}
    for var, key in env.items():
        if os.environ.get(var):
            cfg[key] = os.environ[var]
    cfg["us100_offset"] = float(cfg["us100_offset"] or 0)
    return cfg


# ---------------------------------------------------------------- strategy (pure logic, testable)
@dataclass
class Event:
    bar_start: datetime       # New York time of the bar that produced the event
    kind: str                 # box, no_trade, breakout, failed, signal, expired
    text: str


def fmt(x: float) -> str:
    return f"{x:,.1f}"


def vilnius(t: datetime) -> str:
    return (t + BAR).astimezone(VILNIUS).strftime("%H:%M")   # time the bar closed


def run_day(bars: pd.DataFrame, vwap_above: pd.Series | None, daily_atr: float | None,
            cfg: dict) -> list[Event]:
    """Replay today's CLOSED 5-min bars and return every event in order.

    bars: index = bar start time (tz-aware, New York), columns Open High Low Close.
    vwap_above: same index, True if QQQ closed above its 9:30-anchored VWAP on that bar.
    """
    off = float(cfg.get("us100_offset", 0.0))
    sc = float(cfg.get("_scale", 1.0))                           # QQQ dollars -> US100 points
    p = lambda x: fmt(x * sc + off)                              # noqa: E731

    events: list[Event] = []
    or_high = or_low = None
    state = "building"        # building, wait, long, short, done
    brk = None

    for t, row in bars.iterrows():
        tt = t.timetz().replace(tzinfo=None)
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]

        # 1) build the box from the 9:30, 9:35, 9:40 bars
        if OR_START <= tt < OR_END:
            or_high = h if or_high is None else max(or_high, h)
            or_low = l if or_low is None else min(or_low, l)
            if (t + BAR).timetz().replace(tzinfo=None) == OR_END:   # last box bar just closed
                rng = or_high - or_low
                mid = (or_high + or_low) / 2
                pct = None if not daily_atr else rng / daily_atr * 100
                size_txt = (f"Range {rng * sc:,.0f} pts = {pct:.0f}% of daily ATR "
                            f"(allowed {cfg['min_pct']:.0f}-{cfg['max_pct']:.0f}%)"
                            if pct is not None else f"Range {rng * sc:,.0f} pts (ATR unavailable)")
                ok = pct is not None and cfg["min_pct"] <= pct <= cfg["max_pct"]
                if ok:
                    state = "wait"
                    events.append(Event(t, "box",
                        f"TRADE DAY (box set {vilnius(t)})\n{size_txt}\n"
                        f"High {p(or_high)} | Mid {p(mid)} | Low {p(or_low)}\n"
                        f"Waiting for a 5-min close outside the box."))
                else:
                    state = "done"
                    events.append(Event(t, "no_trade",
                        f"NO TRADE TODAY\n{size_txt}\nHigh {p(or_high)} | Low {p(or_low)}"))
            continue

        if or_high is None or tt < OR_END or state == "done":
            continue

        rng = or_high - or_low
        mid = (or_high + or_low) / 2
        tol = rng * cfg["tol_pct"] / 100
        in_entry = tt < ENTRY_END
        above_vwap = None
        if vwap_above is not None:
            v = vwap_above.get(t)
            above_vwap = None if v is None or pd.isna(v) else bool(v)

        # 2) window over
        if not in_entry:
            if state in ("wait", "long", "short"):
                events.append(Event(t, "expired",
                    "No valid retest by 19:00 Vilnius. No trade today."))
            state = "done"
            continue

        # 3) breakout
        if state == "wait":
            if c > or_high:
                state, brk = "long", t
                events.append(Event(t, "breakout",
                    f"Breakout UP ({vilnius(t)}). Long-only today.\n"
                    f"Waiting for a retest of {p(or_high)} (zone up to {p(or_high + tol)}).\n"
                    f"Cancelled if a candle closes below {p(mid)}."))
            elif c < or_low:
                state, brk = "short", t
                events.append(Event(t, "breakout",
                    f"Breakout DOWN ({vilnius(t)}). Short-only today.\n"
                    f"Waiting for a retest of {p(or_low)} (zone down to {p(or_low - tol)}).\n"
                    f"Cancelled if a candle closes above {p(mid)}."))
            continue

        if t == brk:
            continue

        # 4) failed breakout
        if state == "long" and c < mid:
            state = "done"
            events.append(Event(t, "failed", "Breakout failed (closed back below the middle). No trade today."))
            continue
        if state == "short" and c > mid:
            state = "done"
            events.append(Event(t, "failed", "Breakout failed (closed back above the middle). No trade today."))
            continue

        # 5) retest signal
        vwap_ok_long = (not cfg["use_vwap"]) or above_vwap is True
        vwap_ok_short = (not cfg["use_vwap"]) or above_vwap is False
        if state == "long":
            tp1, tp2 = or_high + 0.5 * rng, or_high + rng
            if l <= or_high + tol and c > or_high and c > o and c < tp1 and vwap_ok_long:
                state = "done"
                events.append(Event(t, "signal",
                    f"LONG US100 ({vilnius(t)})\nEntry {p(c)}\nStop {p(mid)}\n"
                    f"TP1 {p(tp1)}  (close half, move stop to entry)\nTP2 {p(tp2)}\n"
                    f"Risk {(c - mid) * sc:,.0f} pts. Close everything by 22:45 Vilnius."))
        elif state == "short":
            tp1, tp2 = or_low - 0.5 * rng, or_low - rng
            if h >= or_low - tol and c < or_low and c < o and c > tp1 and vwap_ok_short:
                state = "done"
                events.append(Event(t, "signal",
                    f"SHORT US100 ({vilnius(t)})\nEntry {p(c)}\nStop {p(mid)}\n"
                    f"TP1 {p(tp1)}  (close half, move stop to entry)\nTP2 {p(tp2)}\n"
                    f"Risk {(mid - c) * sc:,.0f} pts. Close everything by 22:45 Vilnius."))
    return events


def rows_where(df: pd.DataFrame, pred) -> pd.DataFrame:
    """Keep rows whose index timestamp passes pred (safe for empty frames)."""
    return df[pd.Series([bool(pred(t)) for t in df.index], index=df.index, dtype=bool)]


def vwap_above_series(qqq: pd.DataFrame) -> pd.Series:
    """True where QQQ's close is above its VWAP anchored at 9:30 (typical price x volume)."""
    q = rows_where(qqq, lambda t: t.timetz().replace(tzinfo=None) >= OR_START)
    tp = (q["High"] + q["Low"] + q["Close"]) / 3
    vol = q["Volume"].astype(float)
    cum_v = vol.cumsum()
    vwap = (tp * vol).cumsum() / cum_v.where(cum_v > 0)
    return (q["Close"] > vwap).where(vwap.notna())


def daily_atr_prev(daily: pd.DataFrame, length: int, today) -> float | None:
    d = rows_where(daily, lambda t: t.date() < today)
    if len(d) < length + 1:
        return None
    prev_close = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev_close).abs(),
                    (d["Low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / length, adjust=False).mean()      # Wilder's ATR, like TradingView
    return float(atr.iloc[-1])


# ---------------------------------------------------------------- data
ALPACA_BARS = "https://data.alpaca.markets/v2/stocks/{sym}/bars"
COLS = ["Open", "High", "Low", "Close", "Volume"]


def alpaca_bars(cfg: dict, symbol: str, timeframe: str, start: datetime,
                end: datetime | None = None, feed: str = "iex") -> pd.DataFrame:
    """Bars from Alpaca's Market Data API. Free plan: real-time 'iex' feed;
    full-market 'sip' feed only for data older than 15 minutes (fine for daily history)."""
    if not cfg["alpaca_key"] or not cfg["alpaca_secret"]:
        raise RuntimeError("Alpaca keys missing (ALPACA_KEY / ALPACA_SECRET)")
    params = {"timeframe": timeframe, "start": start.isoformat(), "feed": feed,
              "adjustment": "raw", "limit": 10000}
    if end is not None:
        params["end"] = end.isoformat()
    headers = {"APCA-API-KEY-ID": cfg["alpaca_key"], "APCA-API-SECRET-KEY": cfg["alpaca_secret"]}
    rows: list[dict] = []
    while True:
        r = requests.get(ALPACA_BARS.format(sym=symbol), params=params, headers=headers, timeout=15)
        if not r.ok:
            raise RuntimeError(f"Alpaca {r.status_code}: {r.text[:200]}")
        js = r.json()
        rows += js.get("bars") or []
        if not js.get("next_page_token"):
            break
        params["page_token"] = js["next_page_token"]
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows).rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    df.index = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).tz_convert(NY)
    return df[COLS].astype(float)


def fetch_today_5m(cfg: dict, today) -> pd.DataFrame:
    start = datetime.combine(today, OR_START, NY)
    return alpaca_bars(cfg, cfg["symbol"], "5Min", start, feed="iex")


def fetch_daily_history(cfg: dict, today) -> pd.DataFrame:
    end = datetime.combine(today, dtime(0, 0), NY)
    return alpaca_bars(cfg, cfg["symbol"], "1Day", end - timedelta(days=120), end, feed="sip")


def us100_scale(cfg: dict, daily_qqq: pd.DataFrame) -> tuple[float, str]:
    """US100 points per 1 QQQ dollar, from yesterday's closes (stable during the day)."""
    if float(cfg.get("ndx_per_qqq") or 0) > 0:
        return float(cfg["ndx_per_qqq"]), "from config"
    try:
        import yfinance as yf
        ndx = yf.Ticker("^NDX").history(period="10d", interval="1d")["Close"]
        ndx.index = ndx.index.tz_convert(NY).date
        q = daily_qqq["Close"].copy()
        q.index = [t.date() for t in q.index]
        common = sorted(set(ndx.index) & set(q.index))
        if common:
            d = common[-1]
            return float(ndx[d] / q[d]), f"auto ({d})"
    except Exception as e:                                       # noqa: BLE001
        print(f"Ratio lookup failed: {e}")
    return 0.0, "unavailable"


def closed_only(df: pd.DataFrame, now: datetime, delay_s: int) -> pd.DataFrame:
    return rows_where(df, lambda t: t + BAR + timedelta(seconds=delay_s) <= now)


# ---------------------------------------------------------------- telegram + journal
def send(cfg: dict, text: str) -> None:
    print(f"[{datetime.now(VILNIUS):%H:%M:%S}] {text}\n", flush=True)
    if not cfg["telegram_token"] or not cfg["telegram_chat_id"]:
        print("(Telegram not configured: message printed only)")
        return
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{cfg['telegram_token']}/sendMessage",
                              data={"chat_id": cfg["telegram_chat_id"], "text": text}, timeout=10)
            if r.ok:
                return
            print(f"Telegram error {r.status_code}: {r.text}")
        except requests.RequestException as e:
            print(f"Telegram request failed: {e}")
        time.sleep(3)


def journal(date_str: str, ev: Event) -> None:
    new = not JOURNAL_PATH.exists()
    with JOURNAL_PATH.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "bar_close_vilnius", "event", "message"])
        w.writerow([date_str, vilnius(ev.bar_start), ev.kind, ev.text.replace("\n", " | ")])


# ---------------------------------------------------------------- main loop
def session(cfg: dict) -> None:
    now = datetime.now(NY)
    today = now.date()
    if now.weekday() >= 5:
        print("Weekend: nothing to do.")
        return
    skip = {d.strip() for d in str(cfg.get("skip_dates", "")).split(",") if d.strip()}
    if f"{today}" in skip:
        send(cfg, f"Skipping today ({today}): marked as a news day / holiday. No ORB trade.")
        return

    start = datetime.combine(today, dtime(9, 25), NY)
    end = datetime.combine(today, ENTRY_END, NY) + BAR * 2
    if now > end:
        print("Today's entry window is already over.")
        return
    if now < start:
        wait = (start - now).total_seconds()
        print(f"Waiting {wait / 60:.0f} min until 9:25 New York ({start.astimezone(VILNIUS):%H:%M} Vilnius)...")
        time.sleep(wait)

    send(cfg, f"ORB bot running for {today:%a %d %b}. Box forms 16:30-16:45 Vilnius.")

    atr = None
    try:
        daily = fetch_daily_history(cfg, today)
        atr = daily_atr_prev(daily, int(cfg["atr_len"]), today)
        scale, how = us100_scale(cfg, daily)
    except Exception as e:                                   # noqa: BLE001
        daily, scale, how = None, 0.0, "unavailable"
        send(cfg, f"Warning: could not load daily history ({e}). Range filter will block trading.")
    if scale <= 0:
        scale = 1.0
        send(cfg, "Warning: no QQQ to US100 conversion today. Levels below are QQQ prices, not US100.")
    cfg = dict(cfg, _scale=scale)
    print(f"US100 per QQQ: {scale:.3f} ({how}); offset {cfg['us100_offset']}")

    sent: set[tuple] = set()
    warned_stale = False
    errors = 0
    while True:
        now = datetime.now(NY)
        try:
            bars_all = fetch_today_5m(cfg, today)
            errors = 0
        except Exception as e:                               # noqa: BLE001
            errors += 1
            print(f"Data error: {e}")
            if errors == 6:
                send(cfg, f"Warning: can't get market data from Alpaca for 2 minutes ({e}). Still retrying.")
            if now > end:
                send(cfg, "ORB bot stopping: entry window is over.")
                return
            time.sleep(cfg["poll_seconds"])
            continue

        bars_all = rows_where(bars_all, lambda t: t.date() == today)
        if bars_all.empty and now.timetz().replace(tzinfo=None) > dtime(9, 55):
            send(cfg, "No US market data today (holiday or data problem). No ORB trade.")
            return

        if not bars_all.empty:
            lag = now - (bars_all.index[-1] + BAR)
            if lag > timedelta(minutes=12) and now.timetz().replace(tzinfo=None) > dtime(9, 45) and not warned_stale:
                send(cfg, f"Warning: market data is {lag.seconds // 60} min behind. Signals may be late.")
                warned_stale = True

            bars = closed_only(bars_all, now, int(cfg["bar_delay_seconds"]))
            vw = vwap_above_series(bars) if not bars.empty else None

            for ev in run_day(bars, vw, atr, cfg):
                key = (ev.bar_start, ev.kind)
                if key not in sent:
                    sent.add(key)
                    send(cfg, ev.text)
                    journal(f"{today}", ev)
                    if ev.kind in ("no_trade", "failed", "signal", "expired"):
                        print("Day finished.")
                        return

        if now > end:
            send(cfg, "ORB bot stopping: entry window is over.")
            return
        time.sleep(cfg["poll_seconds"])


def main() -> None:
    ap = argparse.ArgumentParser(description="US100 ORB retest signals to Telegram")
    ap.add_argument("--skip", action="store_true", help="send 'skip today' and exit")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--get-chat-id", action="store_true")
    ap.add_argument("--check-offset", action="store_true")
    args = ap.parse_args()
    cfg = load_config()

    if args.get_chat_id:
        r = requests.get(f"https://api.telegram.org/bot{cfg['telegram_token']}/getUpdates", timeout=10)
        chats = {u["message"]["chat"]["id"] for u in r.json().get("result", []) if "message" in u}
        print(chats or "No messages yet: send any message to your bot in Telegram, then run this again.")
        return
    if args.test_telegram:
        send(cfg, "Test from ORB bot: notifications work.")
        return
    if args.check_offset:
        today = datetime.now(NY).date()
        daily = fetch_daily_history(cfg, today)
        scale, how = us100_scale(cfg, daily)
        df = fetch_today_5m(cfg, today)
        if df.empty or scale <= 0:
            print("No data right now (market closed?) or no conversion ratio available.")
        else:
            est = df["Close"].iloc[-1] * scale
            print(f"QQQ {df['Close'].iloc[-1]:.2f} x {scale:.3f} ({how}) = US100 estimate {est:,.1f} "
                  f"at {(df.index[-1] + BAR).astimezone(VILNIUS):%H:%M} Vilnius.\n"
                  f"Set US100_OFFSET = (xStation US100 price right now) - {est:,.1f}")
        return
    if args.skip:
        send(cfg, "Skipping today (news day / holiday). No ORB trade.")
        return
    session(cfg)


if __name__ == "__main__":
    main()
