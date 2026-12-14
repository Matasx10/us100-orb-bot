"""Offline tests for orb_bot.run_day using made-up 5-minute bars (no internet needed)."""
from datetime import datetime, timedelta
import pandas as pd
import orb_bot as ob

CFG = dict(ob.DEFAULTS)
DAY = datetime(2026, 12, 14, 9, 30, tzinfo=ob.NY)


def make(rows):
    idx = [DAY + timedelta(minutes=5 * i) for i in range(len(rows))]
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)


def kinds(evs):
    return [e.kind for e in evs]


# Box 100-130 (range 30). ATR 100 -> 30% -> trade day.
BOX = [(110, 125, 100, 120), (120, 130, 115, 128), (128, 129, 118, 125)]


def test_long_signal():
    bars = make(BOX + [
        (125, 136, 124, 135),   # 9:45 close above 130 -> breakout up
        (130, 137, 129, 133),   # 9:50 dips to 129 (<=133 zone), closes green above 130 -> LONG
    ])
    vw = pd.Series(True, index=bars.index)
    evs = ob.run_day(bars, vw, 100.0, CFG)
    assert kinds(evs) == ["box", "breakout", "signal"], kinds(evs)
    assert "LONG" in evs[-1].text and "Stop 115.0" in evs[-1].text
    assert "TP1 145.0" in evs[-1].text and "TP2 160.0" in evs[-1].text


def test_vwap_blocks_long():
    bars = make(BOX + [(125, 136, 124, 135), (135, 137, 129, 133)])
    vw = pd.Series(False, index=bars.index)   # price below VWAP -> no long
    assert kinds(ob.run_day(bars, vw, 100.0, CFG)) == ["box", "breakout"]


def test_failed_breakout():
    bars = make(BOX + [(125, 136, 124, 135), (133, 134, 110, 112)])   # closes below mid 115
    assert kinds(ob.run_day(bars, None, 100.0, {**CFG, "use_vwap": False})) == ["box", "breakout", "failed"]


def test_range_too_big():
    assert kinds(ob.run_day(make(BOX), None, 40.0, CFG)) == ["no_trade"]     # 75% of ATR


def test_short_signal_with_offset():
    bars = make(BOX + [
        (105, 106, 95, 96),     # close below 100 -> breakout down
        (101, 102, 95, 97),     # pokes up to 102 (>=97 zone), closes red below 100 -> SHORT
    ])
    vw = pd.Series(False, index=bars.index)
    evs = ob.run_day(bars, vw, 100.0, {**CFG, "us100_offset": 1000})
    assert kinds(evs) == ["box", "breakout", "signal"], kinds(evs)
    assert "SHORT" in evs[-1].text and "Entry 1,097.0" in evs[-1].text and "TP2 1,070.0" in evs[-1].text


def test_scale_to_us100():
    bars = make(BOX + [(125, 136, 124, 135), (130, 137, 129, 133)])
    vw = pd.Series(True, index=bars.index)
    evs = ob.run_day(bars, vw, 100.0, {**CFG, "_scale": 40.0, "us100_offset": 5})
    assert "Range 1,200 pts" in evs[0].text, evs[0].text            # 30 QQQ dollars x 40
    assert "Entry 5,325.0" in evs[-1].text and "Risk 720 pts" in evs[-1].text, evs[-1].text


def test_expired():
    rows = BOX + [(125, 128, 120, 126)] * 30     # stays inside the box until after 12:00
    assert kinds(ob.run_day(make(rows), None, 100.0, CFG)) == ["box", "expired"]


def test_vwap_series():
    idx = [DAY + timedelta(minutes=5 * i) for i in range(3)]
    q = pd.DataFrame({"High": [11, 12, 9], "Low": [9, 10, 7], "Close": [10, 11.5, 7.5],
                      "Volume": [100, 100, 100]}, index=idx)
    s = ob.vwap_above_series(q)
    assert list(s) == [False, True, False], list(s)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
