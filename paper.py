"""Paper account for gold and silver with real MetaTrader 5 lots. No broker, no real money, no orders sent.

The rule, the same for both metals: trade only in the direction of GOLD's daily trend (EMA20 against EMA50).
At every candle close, if price is within 1.5 ATR of the highest high of the last N candles, a buy stop waits at that
high until the next candle closes (mirrored for sells). No order when ADX14 is already above 35: a move that has run far
rarely has a good start left. Tight stop, target 5 times the risk, one trade per metal. Once the price is halfway to the
target, the stop moves to the entry price: hardly any profit is given up for it, and the trade can hardly lose any more.
  Gold    1-hour candles, N = 120, stop 1.5 x ATR14
  Silver  4-hour candles, N = 40,  stop 1.0 x ATR14
Size: the lots follow the balance, so that a stop costs 3% of equity on gold, 1.5% on silver and half of that on crash sells.
0.01 lot is 1 oz of gold or 50 oz of silver. With LOTS = 0.1, for example, every trade has that size instead, and no order goes in
if its stop would cost more than the daily loss limit.
Crash switch: the trend rule is too slow for a sudden fall. While gold's daily trend is still up, sells at the low are allowed
too once at least 4 of 5 metals AND 4 of 5 stock markets fall together (EMA5 under EMA20 at the daily close, 22:00 UTC). It stays
on for 10 daily closes (two weeks). Same entry and stop, no target: the stop trails 3 x ATR14 of the 4-hour candles.
When the day's loss reaches 6%, everything closes and nothing new opens until the next server day (17:00 New York).
"""
from collections import deque
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
SPEC = {"XAUUSD": dict(oz=100, digits=2, fee=.035), "XAGUSD": dict(oz=5000, digits=3, fee=.0007)}   # fee: per oz and side, $7 a lot in all
RULE = {"XAUUSD": dict(name="Gold breakout", hours=1, n=120, stop=1.5, risk=3.0),
        "XAGUSD": dict(name="Silver breakout", hours=4, n=40, stop=1.0, risk=1.5)}
CASH, LOTS = 3600.0, None                                            # opening balance; lots per trade (None: they follow the balance)
NEAR, REWARD, CAP, LEVERAGE, STEP, MOST = 1.5, 5.0, 6.0, 100, .01, 3.0
SLIP = .00005                                                        # slippage on stop orders and stops: 0.5 basis points
FAST, SLOW, ATR_N, MARKUP, ADX_MAX = 20, 50, 14, 2.5, 35
FALLING, STAY, TRAIL, PART = (4, 4), 10, 3.0, .5                     # crash switch: metals and stock markets that must fall, days, ATRs, share of the normal risk
POLICY = {2008: 1.92, 2009: .16, 2010: .18, 2011: .10, 2012: .14, 2013: .11, 2014: .09, 2015: .13, 2016: .40, 2017: 1.00, 2018: 1.83,
          2019: 2.16, 2020: .38, 2021: .08, 2022: 1.68, 2023: 5.02, 2024: 5.14, 2025: 4.21, 2026: 3.70, 2027: 3.88}   # US policy rate, %


@lru_cache(maxsize=None)
def ny_offset(day):
    t = datetime.fromtimestamp(day * 86400 + 21 * 3600, timezone.utc)
    return int(t.astimezone(NY).utcoffset().total_seconds() // 3600)


def session_of(hr):
    """Server day number. It changes at 17:00 New York, which is midnight on most MT5 servers."""
    return (hr + ny_offset(hr // 24) + 7) // 24


class Average:
    """EMA (or Wilder average) seeded with a plain mean."""

    def __init__(self, n, wilder=False):
        self.n, self.a, self.k, self.sum, self.value = n, 1 / n if wilder else 2 / (n + 1), 0, 0.0, None

    def push(self, x):
        self.k += 1
        if self.k <= self.n:
            self.sum += x
            self.value = self.sum / self.n if self.k == self.n else None
        else:
            self.value += self.a * (x - self.value)


class Candles:
    """Hourly midpoint candles of one metal turned into the candles the rule needs, closed on time even if hours are missing."""

    def __init__(self, sym):
        self.sym, self.r = sym, RULE[sym]
        self.high, self.low = deque(maxlen=self.r["n"]), deque(maxlen=self.r["n"])
        self.atr, self.last, self.now, self.block = Average(ATR_N, True), None, None, None
        self.up, self.down, self.adx, self.before = Average(ATR_N, True), Average(ATR_N, True), Average(ATR_N, True), None
        self.day, self.day_id, self.fast, self.slow, self.trend = None, None, Average(FAST), Average(SLOW), 0
        self.box, self.box_id, self.box_last, self.wide = None, None, None, Average(ATR_N, True)       # 4-hour candles, for the trailing stop
        self.close = self.hr = self.bid = self.ask = None

    def due(self):
        """What closes next: the day (22:00 UTC), then the 4-hour candle, then the rule's candle when they end together."""
        out = []
        if self.day is not None:
            out.append(((self.day_id + 1) * 24 - 2, 0))
        if self.box is not None:
            out.append(((self.box_id + 1) * 4, 1))
        if self.now is not None:
            out.append(((self.block + 1) * self.r["hours"], 2))
        return min(out) if out else None

    def close_day(self):
        self.fast.push(self.day)
        self.slow.push(self.day)
        self.day = None
        if self.slow.value is not None:
            self.trend = (self.fast.value > self.slow.value) - (self.fast.value < self.slow.value)

    def close_box(self):
        h, l, c = self.box
        prev = c if self.box_last is None else self.box_last
        self.wide.push(max(h, prev) - min(l, prev))
        self.box_last, self.box = c, None

    def close_candle(self):
        h, l, c = self.now
        prev = c if self.last is None else self.last
        self.atr.push(max(h, prev) - min(l, prev))
        h0, l0 = self.before or (h, l)                               # ADX with Wilder's smoothing (MT5: iADXWilder)
        u, d, ready = max(h - h0, 0.0), max(l0 - l, 0.0), self.atr.k > ATR_N
        self.up.push(u if u > d else 0.0)
        self.down.push(d if d > u else 0.0)
        self.before = (h, l)
        if ready:
            self.adx.push(100 * abs(self.up.value - self.down.value) / (self.up.value + self.down.value + 1e-12))
        self.high.append(h)
        self.low.append(l)
        self.last, self.now = c, None
        return c

    def add(self, hr, o, h, l, c, spread=0.0):
        self.block, self.box_id, self.day_id, self.day, self.close, self.hr = hr // self.r["hours"], hr // 4, (hr + 2) // 24, c, c, hr
        self.now = (h, l, c) if self.now is None else (max(self.now[0], h), min(self.now[1], l), c)
        self.box = (h, l, c) if self.box is None else (max(self.box[0], h), min(self.box[1], l), c)
        self.bid, self.ask = c - spread / 2, c + spread / 2

    def dump(self):
        """Everything the page needs to go on with these candles by itself."""
        out = {k: v for k, v in vars(self).items() if k not in ("r", "high", "low") and not isinstance(v, Average)}
        out.update({k: vars(v) for k, v in vars(self).items() if isinstance(v, Average)}, high=list(self.high), low=list(self.low))
        return out

    def setup(self, c, side):
        """The waiting order after a candle closed at c, or None."""
        if not side or len(self.high) < self.r["n"] or self.adx.value is None or self.adx.value >= ADX_MAX:
            return None
        level = max(self.high) if side > 0 else min(self.low)
        if abs(c - level) >= NEAR * self.atr.value:
            return None
        return dict(side=side, level=level, stop=level - side * self.r["stop"] * self.atr.value, away=abs(c - level))


class Account:
    def __init__(self, cash=CASH, start=None, exact=False):
        self.begin = self.balance = self.day_start = cash
        self.start, self.exact = start, exact
        self.c = {s: Candles(s) for s in SPEC}
        self.pos, self.orders, self.deals, self.log, self.events, self.curve = {}, {}, [], [], [], []
        self.session, self.halted, self.halts, self.ticket = None, False, 0, 1000
        self.breadth, self.on = {}, False                            # {day: (metals falling, stock markets falling)}, crash switch
        self.told = []                                               # metals whose "no order" note is already in the journal

    def money(self, x):
        return x if self.exact else round(x, 2)

    def px(self, s, x):
        return x if self.exact else round(x, SPEC[s]["digits"])

    def say(self, hr, text):
        self.log.append((hr, text))

    # ---- money
    def floating(self, p, bid=None, ask=None):
        c = self.c[p["symbol"]]
        out = (c.bid if bid is None else bid) if p["side"] > 0 else (c.ask if ask is None else ask)
        return p["side"] * (out - p["entry"]) * p["oz"] + p["swap"]

    def equity(self):
        return self.balance + sum(self.floating(p) for p in self.pos.values())

    def margin(self):
        return sum(p["oz"] * p["entry"] for p in self.pos.values()) / LEVERAGE

    # ---- crash switch
    def broad_fall(self, end):
        """Did metals and stock markets fall together at one of the last 10 daily closes?"""
        days = [d for d in range((end - 22) // 24, (end - 22) // 24 - 16, -1) if d in self.breadth][:STAY]
        return any(self.breadth[d][0] >= FALLING[0] and self.breadth[d][1] >= FALLING[1] for d in days)

    def flip(self, end):
        on = self.c["XAUUSD"].trend > 0 and self.broad_fall(end)
        if on != self.on:
            self.on = on
            self.events.append((end, "switch", dict(on=on)))
            self.say(end, "Crash switch ON: metals and stock markets fall together while gold's daily trend is still up. Sells are allowed now"
                     if on else "Crash switch OFF")

    # ---- candles and waiting orders
    def size(self, s, level, stop, trail=None):
        """Lots of an order at the present equity, or 0 and the reason why there is none."""
        r, x, eq = RULE[s], SPEC[s], self.equity()
        per_oz = abs(level - stop) + 2 * SLIP * level + 2 * x["fee"]
        lots = eq * r["risk"] * (PART if trail else 1) / 100 / per_oz / x["oz"]
        if self.exact:
            return lots, ""
        unit, most = LOTS or STEP, CAP if LOTS else MOST
        lots, least = LOTS or round(int(lots / STEP + 1e-9) * STEP, 2), per_oz * x["oz"] * unit
        if lots <= unit and lots * per_oz * x["oz"] < least + 1e-6 and least > eq * most / 100:
            return 0, f"{unit:.2f} lot would risk {least:,.0f} USD, more than {most:g}% of the account"
        lots = max(lots, STEP)                                       # MT5's smallest lot, as long as it stays under MOST
        if lots * x["oz"] * level / LEVERAGE > eq - self.margin():
            return 0, "not enough free margin"
        return lots, ""

    def advance(self, hr, act=True):
        """Close every candle that has ended by this hour; gold first, because silver needs gold's trend."""
        while True:
            todo = [(*d, i, s) for i, (s, c) in enumerate(self.c.items()) if (d := c.due()) and d[0] <= hr]
            if not todo:
                return
            end, kind, _, s = min(todo)
            c = self.c[s]
            if kind < 2:
                (c.close_box if kind else c.close_day)()
                if act and kind == 0 and s == "XAUUSD":
                    self.flip(end)
                continue
            x = c.close_candle()
            z = c.setup(x, self.c["XAUUSD"].trend)
            if self.on and c.wide.value:                             # the nearer level gets the order
                y = c.setup(x, -1)
                if y and (not z or y["away"] < z["away"]):
                    z = dict(y, trail=TRAIL * c.wide.value)
            if act:
                self.place(s, end, z)

    def place(self, s, end, z):
        """A new candle replaces the waiting order. No order while a trade is open or the daily limit is hit."""
        old, told = self.orders.pop(s, None), s in self.told
        self.told = [x for x in self.told if x != s]
        if s in self.pos or self.halted or not z or (self.start is not None and end < self.start):
            return
        name = title(dict(symbol=s, trail=z.get("trail")))
        r, x = RULE[s], SPEC[s]
        level, stop = self.px(s, z["level"]), self.px(s, z["stop"])
        per_oz = abs(level - stop) + 2 * SLIP * level + 2 * x["fee"]
        side, trail = z["side"], z.get("trail")
        lots, why = self.size(s, level, stop, trail)
        if why:
            if not told:
                self.say(end, f"{name}: no order, {why}")
            self.told.append(s)
            return
        self.orders[s] = dict(symbol=s, side=side, lots=lots, level=level, stop=stop, until=(end + r["hours"]) * 60, trail=trail,
                              target=None if trail else self.px(s, level * (1 + side * SLIP) + side * REWARD * per_oz))
        if not old or old["side"] != side or old["level"] != level:
            self.say(end, f"{name}: {'buy' if side > 0 else 'sell'} stop {lots:g} {s} waiting at {level:.{x['digits']}f}, S/L {stop:.{x['digits']}f}")

    # ---- trades
    def open_trade(self, s, t, o, entry):
        x, side = SPEC[s], o["side"]
        entry = self.px(s, entry)
        per_oz = side * (entry - o["stop"]) + SLIP * entry + 2 * x["fee"]
        oz = o["lots"] * x["oz"]
        fee = -self.money(oz * x["fee"])
        self.ticket += 1
        self.balance += fee
        self.pos[s] = p = dict(ticket=self.ticket, symbol=s, side=side, lots=o["lots"], oz=oz, opened=t, entry=entry, stop=o["stop"],
                               target=self.px(s, entry + side * REWARD * per_oz), risk_oz=per_oz, risk=self.money(oz * per_oz), swap=0.0, fee=fee)
        if o.get("trail"):
            p.update(target=None, trail=o["trail"], best=entry, mark=t, first=o["stop"])
        self.events.append((t // 60, "open", dict(self.pos[s])))
        d = x["digits"]
        goal = f"T/P {p['target']:.{d}f}" if p["target"] else "trailing stop"
        self.say(t // 60, f"{title(p)}: {'buy' if side > 0 else 'sell'} {o['lots']:g} {s} at {entry:.{d}f}, S/L {o['stop']:.{d}f}, {goal}, risk {oz * per_oz:.2f} USD")

    def close_trade(self, s, t, price, why):
        p, x = self.pos.pop(s), SPEC[s]
        price = self.px(s, price)
        fee, gross = -self.money(p["oz"] * x["fee"]), self.money(p["side"] * (price - p["entry"]) * p["oz"])
        self.balance += gross + p["swap"] + fee
        net = gross + p["swap"] + fee + p["fee"]
        self.deals.append(dict(p, closed=t, exit=price, why=why, gross=gross, fee=p["fee"] + fee, net=net, R=net / (p["oz"] * p["risk_oz"])))
        self.events.append((t // 60, "close", self.deals[-1]))
        self.say(t // 60, f"{title(p)}: closed at {price:.{x['digits']}f} ({why}), result {net:+.2f} USD")

    def protect(self, s, t, best):
        """Halfway to the target the stop goes to the entry price. It works from the next minute on."""
        p = self.pos[s]
        if not p.get("half") and p["side"] * (best - (p["entry"] + p["target"]) / 2) >= 0:
            p["half"], p["stop"] = t, p["entry"]
            self.events.append((t // 60, "half", dict(p)))
            self.say(t // 60, f"{title(p)}: halfway to the T/P, S/L moved to the entry price {p['entry']:.{SPEC[s]['digits']}f}")

    def minute(self, s, t, b):
        """One minute of quotes: bid open, high, low, close, ask open, high, low, close. The stop is always counted before the target."""
        bo, bh, bl, bc, ao, ah, al, ac = b
        p = self.pos.get(s)
        if p:
            slip = SLIP * p["entry"]
            if p["side"] > 0:
                if bl <= p["stop"]:
                    self.close_trade(s, t, min(bo, p["stop"]) - slip, "S/L at entry" if p.get("half") else "S/L")
                elif bh >= p["target"]:
                    self.close_trade(s, t, p["target"], "T/P")
                else:
                    self.protect(s, t, bh)
            elif ah >= p["stop"]:
                self.close_trade(s, t, max(ao, p["stop"]) + slip, "S/L at entry" if p.get("half") else "trailing S/L" if p.get("trail") and p["stop"] < p["first"] else "S/L")
            elif p.get("trail"):                                     # crash sell: once an hour the stop follows the lowest price
                p["best"] = min(p["best"], al)
                if t - p["mark"] >= 60:
                    p["mark"], p["stop"] = t, min(p["stop"], self.px(s, p["best"] + p["trail"]))
            elif al <= p["target"]:
                self.close_trade(s, t, p["target"], "T/P")
            else:
                self.protect(s, t, al)
            return
        o = self.orders.get(s)
        if not o or t > o["until"]:
            return
        if (ah >= o["level"]) if o["side"] > 0 else (bl <= o["level"]):
            del self.orders[s]
            entry = max(ao, o["level"]) * (1 + SLIP) if o["side"] > 0 else min(bo, o["level"]) * (1 - SLIP)
            self.open_trade(s, t, o, entry)
            if (bl <= o["stop"]) if o["side"] > 0 else (ah >= o["stop"]):       # stop reached in the same minute: a loss
                self.close_trade(s, t, o["stop"] - o["side"] * SLIP * entry, "S/L")

    # ---- one hour of the market: bars = {symbol: [(minute 0-59, 8 quotes), ...]}
    def hour(self, hr, bars):
        self.advance(hr)
        ses = session_of(hr)
        if ses != self.session:
            if self.session is not None:
                nights = {2: 3, 5: 0, 6: 0}.get((self.session + 3) % 7, 1)       # three nights on Wednesday
                year = datetime.fromtimestamp(hr * 3600, timezone.utc).year
                rate = (POLICY.get(year, POLICY[max(POLICY)]) + MARKUP) / 100
                for s, p in self.pos.items():
                    if p["side"] > 0:
                        p["swap"] -= self.money(nights * rate / 365 * self.c[s].close * p["oz"])
            self.session, self.halted = ses, False
            self.day_start = self.equity() if self.c["XAUUSD"].close else self.balance
        if self.pos or self.orders:
            by = {}
            for s, rows in bars.items():
                for m, *b in rows:
                    by.setdefault(m, {})[s] = b
            for m in sorted(by):
                for s, b in by[m].items():
                    self.minute(s, hr * 60 + m, b)
                if self.pos and not self.exact:
                    self.daily_cap(hr * 60 + m, by[m])
                for s, b in by[m].items():
                    self.c[s].bid, self.c[s].ask = b[3], b[7]
        for s, rows in bars.items():
            if rows:
                self.c[s].add(hr, *candle(rows))
                self.c[s].bid, self.c[s].ask = rows[-1][4], rows[-1][8]
        self.advance(hr + 1)
        self.curve.append((hr, self.equity()))

    def daily_cap(self, t, b):
        """Close everything once the day's loss reaches the limit, counting every trade at its worst price of the minute."""
        floor = self.day_start * (1 - CAP / 100)
        worst = {s: (b[s][2], b[s][5]) if s in b else (self.c[s].bid, self.c[s].ask) for s in self.pos}
        if self.halted or self.balance + sum(self.floating(p, *worst[s]) for s, p in self.pos.items()) > floor:
            return
        self.halted, self.halts, self.orders = True, self.halts + 1, {}
        self.events.append((t // 60, "cap", dict(loss=self.day_start - floor)))
        self.say(t // 60, f"Daily loss limit of {CAP:g}% reached: everything is closed until the next day")
        for s in list(self.pos):
            side = self.pos[s]["side"]
            self.close_trade(s, t, worst[s][0 if side > 0 else 1] - side * SLIP * self.pos[s]["entry"], "daily limit")


def title(q):
    """Strategy name of an order or a trade."""
    name = RULE[q["symbol"]]["name"]
    return name.split()[0] + " crash sell" if q.get("trail") else name


def candle(rows):
    """Midpoint open, high, low, close and the average spread of an hour of minutes."""
    mid = [[(r[1 + k] + r[5 + k]) / 2 for r in rows] for k in range(4)]
    return tuple(round(v, 4) for v in (mid[0][0], max(mid[1]), min(mid[2]), mid[3][-1], sum(r[8] - r[4] for r in rows) / len(rows)))


# ================================================================ live part: real quotes in, page data out
import csv
import http.client
import json
import lzma
import os
import ssl
import struct
import sys
import time
import urllib.parse
import urllib.request

START = "2026-12-27T22:00"                                           # server day of Monday 28 Dec 2026 (17:00 New York on Sunday)
RUNS, RUN_MINUTE = tuple(range(23)), 7                               # UTC hours of the scheduled runs, Monday to Friday
UA = {"User-Agent": "paper-trader/1.0"}


def hour_of(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()) // 3600


def utc(hr):
    return datetime.fromtimestamp(hr * 3600, timezone.utc)


def stamp(hr):
    return utc(hr).strftime("%Y-%m-%dT%H:%MZ")


def stamp_min(t):
    return datetime.fromtimestamp(t * 60, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def trading_hour(hr):
    """Spot metals: Sunday 18:00 to Friday 17:00 New York, with a break from 17:00 to 18:00."""
    t = datetime.fromtimestamp(hr * 3600, NY)
    return (t.weekday() < 4 and t.hour != 17) or (t.weekday() == 4 and t.hour < 17) or (t.weekday() == 6 and t.hour >= 18)


class Feed:
    """Dukascopy's public quotes: real bid and ask. One kept-open connection, one request at a time, patient when the server is busy."""
    host = "datafeed.dukascopy.com"

    def __init__(self, seconds=480):
        self.end, self.c = time.time() + seconds, None               # give up in time to still save what was read

    def connect(self):
        proxy, safe = urllib.parse.urlparse(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""), ssl.create_default_context()
        if not proxy.hostname:
            return http.client.HTTPSConnection(self.host, timeout=50, context=safe)
        c = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=50, context=safe)
        c.set_tunnel(self.host, 443)
        return c

    def get(self, path):
        why = "no time left"
        for k in range(1000):
            if time.time() > self.end:
                break
            try:
                self.c = self.c or self.connect()
                self.c.request("GET", "/datafeed/" + path, headers=UA)
                r = self.c.getresponse()
                data, why = r.read(), f"answer {r.status}"
                if (r.getheader("Connection") or "").lower() == "close":
                    self.c = self.c.close()
                if r.status in (200, 404):
                    return data if r.status == 200 else b""
            except (OSError, http.client.HTTPException) as err:
                self.c, why = None, f"{type(err).__name__} {err}"
            time.sleep(min(15, 1 + k))
        raise TimeoutError("the price feed did not answer: " + why)


def ticks(feed, sym, hr):
    """Every quote of one hour as minute rows (minute, bid open high low close, ask open high low close) and the second of the last quote."""
    t = utc(hr)
    raw = feed.get(f"{sym}/{t.year}/{t.month - 1:02d}/{t.day:02d}/{t.hour:02d}h_ticks.bi5")
    rows, last = {}, 0
    for ms, ask, bid, _, _ in struct.iter_unpack(">IIIff", lzma.decompress(raw)) if raw else ():
        a, b, m, last = ask / 1e3, bid / 1e3, ms // 60000, ms // 1000
        r = rows.get(m)
        if r is None:
            rows[m] = [m, b, b, b, b, a, a, a, a]
        else:
            r[2], r[3], r[4], r[6], r[7], r[8] = max(r[2], b), min(r[3], b), b, max(r[6], a), min(r[7], a), a
    return ([rows[m] for m in sorted(rows)], last) if rows else None


def minutes(feed, sym, day):
    """A finished UTC day from its minute candles: {hour: rows}. None if the feed has no file for it."""
    t, side = utc(day * 24), []
    for name in ("BID", "ASK"):
        raw = feed.get(f"{sym}/{t.year}/{t.month - 1:02d}/{t.day:02d}/{name}_candles_min_1.bi5")
        if not raw:
            return None
        side.append({s // 60: (o / 1e3, h / 1e3, l / 1e3, c / 1e3) for s, o, c, l, h, v in struct.iter_unpack(">IIIIIf", lzma.decompress(raw)) if v > 0})
    out = {}
    for m in sorted(side[0].keys() & side[1].keys()):
        out.setdefault(day * 24 + m // 60, []).append([m % 60, *side[0][m], *side[1][m]])
    return out


# ---- the price record: older hourly candles from a fixed file, newer ones are only ever added
def pack(rows):
    return ";".join(" ".join(f"{v:.4f}".rstrip("0").rstrip(".") if i else str(v) for i, v in enumerate(r)) for r in rows)


def unpack(text):
    return [(int(r.split(" ")[0]), *map(float, r.split(" ")[1:])) for r in text.split(";") if r]


def read_tape(path, tape=None):
    tape = {} if tape is None else tape
    if os.path.exists(path):
        with open(path, newline="") as f:
            for sym, hr, *v in csv.reader(f):
                tape.setdefault(int(hr), {})[sym] = tuple(map(float, v))
    return tape


def collect(first, now, wait=True, fetch=ticks, whole=minutes, keep=None):
    """Read every finished hour from `first` on, in order. It stops at the first hour that is not complete yet, so none is ever
    skipped by mistake. Returns {hour: {symbol: rows}}, the last settled hour and a status: ok, late or down."""
    feed, new, last, seen, done, i, empty = Feed(), {}, now // 3600 - 1, first - 1, {}, 0, False
    if keep and os.path.exists(keep):                                # hours read by an earlier try of the same run
        for line in open(keep):
            s, h, x = json.loads(line)
            done[s, h] = x

    def read(s, h):
        if (s, h) not in done:
            x = fetch(feed, s, h)
            if not x or x[1] < 3300:                                 # nothing there yet, or not the whole hour
                return x
            done[s, h] = x
            if keep:
                with open(keep, "a") as f:
                    f.write(json.dumps([s, h, x]) + "\n")
        return done[s, h]

    hours = [h for h in range(first, last + 1) if trading_hour(h)]
    try:
        while i < len(hours):
            h, day = hours[i], hours[i] // 24
            same = [q for q in hours[i:] if q // 24 == day]
            if day < now // 86400 and len(same) > 3:                 # a day that is over: four files instead of 46
                got = {s: whole(feed, s, day) for s in SPEC}
                if all(got.values()) or (not any(got.values()) and day < now // 86400 - 1):
                    for q in same:
                        x = {s: got[s][q] for s in SPEC if got[s] and q in got[s]}
                        if x:
                            new[q] = x
                    seen, i, empty = same[-1], i + len(same), not any(got.values())
                    continue
            while True:
                x = {s: read(s, h) for s in SPEC}
                if all(v and v[1] >= 3300 for v in x.values()) or now - (h + 1) * 3600 > 5400:
                    break                                            # complete, or an early close or a holiday
                if empty and not any(x.values()):
                    return new, seen, "ok"                           # the hour before was empty too: the market is closed
                if not wait or time.time() + 45 > feed.end:
                    return new, seen, "late"
                time.sleep(40)
            got = {s: v[0] for s, v in x.items() if v}
            if got:
                new[h] = got
            seen, i, empty = h, i + 1, not got
    except TimeoutError as err:
        print("FEED:", stamp(hours[i]), str(err)[:120])
        return new, seen, "down"
    return new, seen, "ok"


# ---- the crash switch looks at ten other markets once a day
MARKETS = ({m: "America/New_York" for m in ("GC=F", "SI=F", "PL=F", "PA=F", "HG=F")},                    # gold, silver, platinum, palladium, copper
           {"^GSPC": "America/New_York", "^NDX": "America/New_York", "^GDAXI": "Europe/Berlin", "^N225": "Asia/Tokyo", "^FTSE": "Europe/London"})


def closes():
    """Daily closes of the ten markets over the last year in one request (Yahoo): {market: [(day number, close), ...]}."""
    url = "https://query1.finance.yahoo.com/v8/finance/spark?range=1y&interval=1d&symbols=" + urllib.parse.quote(",".join(m for g in MARKETS for m in g))
    why = None
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                x = json.load(r)
            return {m: [((datetime.fromtimestamp(t, ZoneInfo(zone)) + timedelta(hours=6 * (g is MARKETS[0]))).toordinal() - 719163, c)
                        for t, c in zip(x[m]["timestamp"], x[m]["close"]) if c]
                    for g in MARKETS for m, zone in g.items()}       # the exchange's own day; for metals it starts at 18:00 New York the evening before
        except (OSError, ValueError, KeyError, TypeError) as err:
            why = f"{type(err).__name__} {err}"
            time.sleep(2 + 4 * k)
    raise TimeoutError(why)


def falling(rows, days):
    """For each day: is the 5-day EMA under the 20-day EMA?"""
    rows, fast, slow, i, out = sorted(dict(rows).items()), None, None, 0, {}
    for d in days:
        while i < len(rows) and rows[i][0] <= d:
            c = rows[i][1]
            fast, slow, i = (c, c, i + 1) if fast is None else (fast + (c - fast) / 3, slow + (c - slow) * 2 / 21, i + 1)
        out[d] = fast is not None and fast < slow
    return out


def breadth(now, known, fetch=closes):
    """{day: (metals falling, stock markets falling)} for each daily close (22:00 UTC) that is over and not known yet. A known day never changes."""
    last = (now // 3600 - 22) // 24
    days = [d for d in range(last - 20, last + 1) if (d + 3) % 7 < 5 and d > max(known, default=0)]
    if not days:
        return {}
    try:
        x = fetch()
        if min(max(d for d, _ in rows) for rows in x.values()) < last - 7:
            raise TimeoutError("old prices")
    except (TimeoutError, ValueError) as err:
        print("SWITCH: the other markets could not be read, next try with the next update.", str(err)[:120])
        return {}
    f = [[falling(x[m], days) for m in group] for group in MARKETS]
    return {d: tuple(sum(m[d] for m in group) for group in f) for d in days}


# ---- the account between two runs
KEYS = ("balance", "day_start", "session", "halted", "halts", "ticket", "on", "told")


def restore(tape, account, history):
    """Candles are rebuilt from the price record; money, trades and orders come from what was saved."""
    e = Account(start=hour_of(START))
    for hr in sorted(tape):
        e.advance(hr, act=False)
        for s, x in tape[hr].items():
            e.c[s].add(hr, *x)
    e.advance(max(tape) + 1, act=False)
    z = account.get("state")
    if not z:
        e.say(e.start, opening(e.begin))
    if z:
        for k in KEYS:
            setattr(e, k, z.get(k, getattr(e, k)))
        e.breadth = {int(d): tuple(v) for d, v in z.get("breadth", {}).items()}
        e.pos, e.orders, e.deals = z["pos"], z["orders"], history["deals"]
        e.log = [(q["h"], q["x"]) for q in history["journal"]]
        e.curve = unpack(history["equity"])
        for s, q in z["last"].items():
            e.c[s].bid, e.c[s].ask = q
        owed = e.begin + sum(d["net"] for d in e.deals) + sum(p["fee"] for p in e.pos.values())
        if abs(owed - e.balance) > .011:
            raise ValueError(f"the saved trades add up to {owed:.2f}, the saved balance is {e.balance:.2f}")
    return e


def opening(begin):
    return f"Paper account opened with {begin:,.0f} USD" + (f". Every trade is {LOTS:.2f} lot" if LOTS else "")


def changed(tape, account, history):
    """Was the opening balance changed? Before the first trade only the money changes. After it the account begins again on its first day
    and every quote since then is read again."""
    if not account or account["account"]["start"] == CASH:
        return ""
    z, notes = account.get("state"), history["journal"]
    if z and not history["deals"] and not z["pos"] and not any("no order" in q["x"] for q in notes):
        z["balance"] = z["day_start"] = CASH
        e, orders = Account(), {}
        for s, o in z["orders"].items():                             # a waiting order gets the size that fits the new balance
            o["lots"] = e.size(s, o["level"], o["stop"], o.get("trail"))[0]
            if o["lots"]:
                orders[s] = o
        z["orders"] = orders
        history["equity"] = pack([(h, CASH) for h, _ in unpack(history["equity"])])
        first = hour_of(START)
        history["journal"] = [dict(h=first, t=stamp(first), x=opening(CASH))]
        print(f"NEW BALANCE {CASH:,.0f} USD, no trade so far")
        return "money"
    for h in [h for h in tape if h >= hour_of(START)]:
        del tape[h]
    print(f"NEW START with {CASH:,.0f} USD on {START[:10]}")
    return "all"


def figures(deals, curve, begin):
    """Win rate and the rest, from closed trades only."""
    net, R = [q["net"] for q in deals], [q["R"] for q in deals]
    win, loss = [x for x in net if x > 0], [x for x in net if x <= 0]
    mean = lambda x: round(sum(x) / len(x), 2) if x else None
    top, fall = begin, 0.0
    for _, v in curve:
        top = max(top, v)
        fall = max(fall, 1 - v / top)
    return dict(trades=len(net), wins=len(win), losses=len(loss), win_rate=round(100 * len(win) / len(net), 1) if net else None,
                avg_win=mean(win), avg_loss=mean(loss), avg_win_R=mean([r for r in R if r > 0]), avg_loss_R=mean([r for r in R if r <= 0]),
                profit_factor=round(sum(win) / -sum(loss), 2) if win and loss and sum(loss) else None,
                best=round(max(net), 2) if net else None, worst=round(min(net), 2) if net else None, net=round(sum(net), 2), drawdown=round(100 * fall, 2))


def next_run(now, hourly):
    h = now // 3600
    while True:
        t = utc(h)
        if h * 3600 + RUN_MINUTE * 60 > now and (trading_hour(h - 1) if hourly else t.weekday() < 5 and t.hour in RUNS):
            return t.strftime("%Y-%m-%dT%H:") + f"{RUN_MINUTE:02d}Z"
        h += 1


def row(q):
    d = SPEC[q["symbol"]]["digits"]
    out = dict(ticket=q["ticket"], strategy=title(q), symbol=q["symbol"], type="buy" if q["side"] > 0 else "sell", volume=q["lots"],
               time=stamp_min(q["opened"]), open=q["entry"], sl=q["stop"], tp=q["target"], commission=round(q["fee"], 2), swap=round(q["swap"], 2),
               risk=round(q["risk"], 2))
    if q.get("half"):
        out["half"] = stamp_min(q["half"])
    if "closed" in q:
        out.update(closed=stamp_min(q["closed"]), close=round(q["exit"], d), reason=q["why"], profit=round(q["gross"], 2), net=round(q["net"], 2),
                   R=round(q["R"], 2))
    return out


def documents(e, tape, now, status, hourly):
    hours, last = sorted(tape), max(tape)
    quotes, chart, watch = {}, {}, []
    side = e.c["XAUUSD"].trend
    for s, c in e.c.items():
        d = SPEC[s]["digits"]
        have = [h for h in hours if s in tape[h]]
        day = [tape[h][s] for h in have[-60:] if session_of(h) == session_of(have[-1])]
        prev = next((tape[h][s][3] for h in reversed(have) if session_of(h) < session_of(have[-1])), c.close)
        quotes[s] = dict(bid=round(c.bid, d), ask=round(c.ask, d), high=round(max(b[1] for b in day), d), low=round(min(b[2] for b in day), d),
                         change=round(c.close - prev, d), change_pct=round(100 * (c.close / prev - 1), 2), spread=round((c.ask - c.bid) * 10 ** d),
                         digits=d, until=stamp(have[-1] + 1))
        chart[s] = {}
        for name, size, off, keep in (("H1", 1, 0, 480), ("H4", 4, 0, 360), ("D1", 24, 2, 240)):
            g = {}
            for h in have:
                o, a, b, x = tape[h][s][:4]
                q = g.get((h + off) // size)
                g[(h + off) // size] = (o, a, b, x) if not q else (q[0], max(q[1], a), min(q[2], b), x)
            chart[s][name] = pack([(k * size - off, *(round(v, d) for v in q)) for k, q in sorted(g.items())][-keep:])
        o = e.orders.get(s)
        for way, crash in ((side, False), (-1, True))[:1 + e.on]:
            if s in e.pos or not way or not c.atr.value or len(c.high) < RULE[s]["n"]:
                continue
            level = max(c.high) if way > 0 else min(c.low)
            live = bool(o and o["until"] >= now // 60 and bool(o.get("trail")) == crash)
            gap = RULE[s]["stop"] * c.atr.value
            watch.append(dict(symbol=s, strategy=title(dict(symbol=s, trail=crash)), type="buy" if way > 0 else "sell", level=round(o["level"] if live else level, d),
                              active=live, adx=round(c.adx.value, 1), volume=o["lots"] if live else None, sl=o["stop"] if live else round(level - way * gap, d),
                              tp=o["target"] if live else None if crash else round(level + way * REWARD * gap, d), risk_001=round(gap * SPEC[s]["oz"] * STEP, 2)))
    gold, equity, margin = e.c["XAUUSD"], e.equity(), e.margin()
    begun = e.start <= last
    base = e.day_start if begun else e.balance
    day = max(e.breadth, default=0)
    thin = [q for i, q in enumerate(e.curve) if q[0] >= e.start and (q[0] % 4 == 3 or i == len(e.curve) - 1)]
    e.curve = thin
    account = dict(updated=datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), until=stamp(last + 1), last=last,
                   next=next_run(now, hourly), status=status, started=stamp(e.start + 1),
                   account=dict(start=e.begin, balance=round(e.balance, 2), equity=round(equity, 2), floating=round(equity - e.balance, 2),
                                margin=round(margin, 2), free=round(equity - margin, 2), level=round(100 * equity / margin, 1) if margin else None,
                                leverage=LEVERAGE, cap=CAP, reward=REWARD, lots=LOTS, day_start=round(base, 2),
                                day_result=round(equity - base, 2), halted=e.halted and begun, trend="up" if side > 0 else "down" if side < 0 else "flat",
                                ema20=round(gold.fast.value, 2), ema50=round(gold.slow.value, 2)),
                   quotes=quotes, watch=watch,
                   crash=dict(on=e.on, need=FALLING, stay=STAY, part=PART, day=stamp(day * 24 + 22) if day else None, now=e.breadth.get(day)),
                   positions=[dict(row(p), price=round(e.c[s].bid if p["side"] > 0 else e.c[s].ask, SPEC[s]["digits"]),
                                   profit=round(e.floating(p) - p["swap"], 2)) for s, p in e.pos.items()],
                   state=dict({k: getattr(e, k) for k in KEYS}, pos=e.pos, orders=e.orders, last={s: [c.bid, c.ask] for s, c in e.c.items()},
                              breadth={d: e.breadth[d] for d in sorted(e.breadth)[-20:]}),
                   seed={s: c.dump() for s, c in e.c.items()})
    history = dict(trades=[row(q) for q in e.deals], deals=e.deals, stats=dict(figures(e.deals, e.curve, e.begin), caps=e.halts),
                   journal=[dict(h=h, t=stamp(h), x=x) for h, x in e.log if h >= e.start][-250:],
                   equity=pack([(h, round(v, 2)) for h, v in e.curve]))
    return account, history, chart


def tell(kind, q):
    """One line for the phone, under 200 characters."""
    if kind == "cap":
        return f"Paper account: daily loss limit hit, all trades closed. Down about ${q['loss']:.0f} today, no new entry until the next day."
    if kind == "switch":
        return ("Crash switch ON: metals and stock markets fall together. The paper account may sell gold and silver now, although the daily trend is still up."
                if q["on"] else "Crash switch OFF: the paper account is back to its normal rules.")
    s, side = q["symbol"], "BUY" if q["side"] > 0 else "SELL"
    d = SPEC[s]["digits"]
    if kind == "open":
        goal = f"T/P {q['target']:.{d}f}" if q["target"] else "trailing stop (crash sell)"
        return f"Paper trade opened: {s} {side} {q['lots']:g} lot @ {q['entry']:.{d}f}, S/L {q['stop']:.{d}f}, {goal}, risk ${q['risk']:.0f}"
    if kind == "half":
        return f"Paper trade halfway to its T/P: {s} {side} {q['lots']:g} lot. S/L moved to the entry price {q['entry']:.{d}f}, so it can hardly lose any more."
    return f"Paper trade closed: {s} {side} {q['lots']:g} lot, {q['entry']:.{d}f} → {q['exit']:.{d}f}, {q['net']:+.2f} USD ({q['why']})"


def advance_account(tape, account, history, now, hourly, wait=True, keep=None, others=closes):
    """One run: read the new hours, trade them, return the documents, the new hours and the lines for the phone."""
    if account and max(tape) != account["last"]:
        raise ValueError("the price record is not complete")
    e = restore(tape, account if account.get("state") else {}, history)
    first = max(max(tape), account.get("seen", 0)) + 1
    new, seen, status = collect(first, now, wait=wait, keep=keep)
    n, fresh = len(e.events), breadth(now, e.breadth, others)
    e.breadth.update(fresh)
    if fresh:                                                        # a day that could only be read later counts from now on
        e.flip(max(tape) + 1)
    for hr in sorted(new):
        e.hour(hr, new[hr])
        tape[hr] = {s: candle(rows) for s, rows in new[hr].items() if rows}
    behind = sum(trading_hour(h) for h in range(seen + 1, now // 3600))
    if status == "ok" and not behind:                                # weekend or holiday: candles that are over are closed now
        e.advance(now // 3600)
    a, h, c = documents(e, tape, now, status, hourly)
    a.update(seen=seen, behind=behind, alarm=behind >= 18)
    push = [tell(kind, q) for hr, kind, q in e.events[n:]]
    if a["alarm"] and not account.get("alarm"):
        push.append("Paper account: no new prices for almost a day. Trading picks up where it left off once the feed is back.")
    print(f"OK {status}. Prices until {a['until']}, {len(new)} new hours, {behind} still missing.")
    x = a["account"]
    print(f"Balance {x['balance']:.2f}, equity {x['equity']:.2f}, today {x['day_result']:+.2f}, open {len(a['positions'])}, closed {len(h['trades'])}.")
    q = a["crash"]
    print(f"Crash switch {'ON' if q['on'] else 'off'}" + (f", falling: {q['now'][0]} of 5 metals, {q['now'][1]} of 5 stock markets." if q["now"] else "."))
    for q in a["watch"]:
        if q["active"]:
            print(f"Waiting order: {q['type']} stop {q['volume']:g} {q['symbol']} at {q['level']}, S/L {q['sl']}, {'T/P ' + str(q['tp']) if q['tp'] else 'trailing stop'}")
    return a, h, c, new, push


def dump(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=False)


# ---- way 1: plain files beside index.html, for GitHub Pages:  python paper.py --folder .
def run_folder(folder, now=None, **kw):
    now = now or int(time.time())
    path = lambda n: os.path.join(folder, n)
    load = lambda n: json.load(open(path(n), encoding="utf-8")) if os.path.exists(path(n)) else {}
    tape = read_tape(path("candles.csv"))
    stored = max(tape, default=0)
    read_tape(path("tape.csv"), tape)
    account, history = load("account.json"), load("history.json")
    if not tape or (account and not history):
        raise ValueError("candles.csv or history.json is missing")
    again = changed(tape, account, history)
    if again == "all":
        account, history = {}, {}
    a, h, c, new, push = advance_account(tape, account, history, now, True, keep=path("hours.tmp"), **kw)
    if os.path.exists(path("hours.tmp")):
        os.remove(path("hours.tmp"))
    if not again and not new and a["seen"] == account.get("seen") and a["status"] == account.get("status") and "seed" in account:
        print("Nothing new, nothing written.")
        return
    with open(path("tape.csv"), "w" if again == "all" else "a", newline="") as f:
        for hr in sorted(h for h in tape if h > stored) if again == "all" else sorted(new):
            for s in tape[hr]:
                f.write(f"{s},{pack([(hr, *tape[hr][s])]).replace(' ', ',')}\n")
    for name, data in (("history.json", h), ("chart.json", c), ("account.json", a)):
        dump(path(name), data)
    for line in push:
        print("TRADE " + line)


# ---- way 2: the documents of the Claude page:  python paper.py history.csv saved.txt out_folder
def read_docs(path):
    docs = {}

    def take(x):
        if isinstance(x, dict):
            if x.get("id") and isinstance(x.get("data"), dict):
                docs[str(x["id"]).split("/")[-1]] = (x["data"], x.get("version"))
        elif isinstance(x, list):
            [take(v) for v in x]
    for name in path.split(","):
        for line in open(name, encoding="utf-8"):
            if line.strip().startswith(("{", "[")):
                try:
                    take(json.loads(line))
                except ValueError:
                    pass
    return docs


def run_documents(history_file, saved, out, now=None, **kw):
    now = now or int(time.time())
    os.makedirs(out, exist_ok=True)
    docs = read_docs(saved)
    if not {"account", "history", "chart"} <= docs.keys():
        raise ValueError("the saved documents could not be read")
    tape = read_tape(history_file)
    stored = max(tape)
    for name, (data, _) in docs.items():
        if name.startswith("tape-"):
            for s in SPEC:
                for hr, *v in unpack(data.get(s, "")):
                    tape.setdefault(hr, {})[s] = tuple(v)
    account, history = docs["account"][0], docs["history"][0]
    again = changed(tape, account, history)
    if again == "all":
        account, history = {}, {}
    if not account.get("state") and history.get("trades"):
        raise ValueError("the saved account has trades but no state")
    a, h, c, new, push = advance_account(tape, account, history, now, False, keep=os.path.join(out, "hours.tmp"), **kw)
    write = dict(account=a, history=h, chart=c) if new or again or not account.get("state") else dict(account=a)
    for month in sorted({stamp(x)[:7] for x in new} | {n[5:] for n in docs if again == "all" and n.startswith("tape-")}):
        hours = [x for x in sorted(tape) if x > stored and stamp(x)[:7] == month]
        write["tape-" + month] = dict({s: pack([(x, *tape[x][s]) for x in hours if s in tape[x]]) for s in SPEC}, month=month)
    files = []
    for name, data in write.items():
        path = os.path.abspath(os.path.join(out, name + ".json"))
        dump(path, data)
        files.append(dict({"op": "set", "path": "live/" + name, "file_path": path}, **({"ifVersion": docs[name][1]} if name in docs else {})))
    print("FILES " + json.dumps(files))
    for line in push:
        print("PUSH " + line)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--folder":
            run_folder(sys.argv[2])
        elif len(sys.argv) == 4:
            run_documents(*sys.argv[1:4])
        else:
            print("python paper.py --folder .")
    except ValueError as err:
        print(f"STOP: {err}. Nothing was written.")
        sys.exit(1)
