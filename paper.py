"""Paper account for gold, silver, oil and Bitcoin with real MetaTrader 5 lots. No broker, no real money, no orders sent. Version 14.

The rule, the same for all: trade only in the direction of the daily trend (EMA20 against EMA50). Gold and silver follow
GOLD's trend, oil follows its own.
At every candle close, if price is within 1.5 ATR of the highest high of the last N candles, a buy stop waits at that
high until the next candle closes (mirrored for sells). No order when ADX14 is already above 35: a move that has run far
rarely has a good start left. Tight stop, target 5 times the risk, one trade per market. Once the price is halfway to the
target, the stop moves to the entry price: hardly any profit is given up for it, and the trade can hardly lose any more.
  Gold    1-hour candles, N = 120, stop 1.5 x ATR14
  Silver  4-hour candles, N = 40,  stop 1.0 x ATR14
  Oil     1-hour candles, N = 120, stop 1.5 x ATR14 (WTI, added on 30 December 2026: it often moves when the metals sleep)
Three more strategies run next to these rules since 31 December 2026, each with its own orders and one trade at a time:
  Slow gold     4-hour candles: a stop order at the nearer end of the last 120 candles, both ways, no trend, no ADX. The stop is
                2 x ATR14 away and follows the best price, no target
  Slow Bitcoin  the same rule on Bitcoin
  Quiet oil     after a day with narrow Bollinger bands (20 days; narrower than 80% of the last 120 days) a stop order at that
                day's high or low, in the direction of oil's daily trend, for the next trading day. Stop half a day's range away,
                target 3 times the risk, closed after 10 days at the latest
Size: the lots follow the balance, so that a stop costs 3% of equity on gold, 1.5% on everything else and half of the normal risk on crash sells.
0.01 lot is 1 oz of gold, 50 oz of silver, 10 barrels of oil or 0.01 Bitcoin. With LOTS = 0.1, for example, every trade has that size instead, and no order goes in
if its stop would cost more than the daily loss limit.
Crash switch, for the metals only: the trend rule is too slow for a sudden fall. While gold's daily trend is still up, sells at the low are allowed
too once at least 4 of 5 metals AND 4 of 5 stock markets fall together (EMA5 under EMA20 at the daily close, 22:00 UTC). It stays
on for 10 daily closes (two weeks). Same entry and stop, no target: the stop trails 3 x ATR14 of the 4-hour candles.
Funding: every hour, weekends too, each open trade pays or gets the real funding of the Lighter exchange for its market. Without that
data, as in backtests of the years before Lighter, buyers pay a yearly rate instead.
When the day's loss reaches 6%, everything closes and nothing new opens until the next server day (17:00 New York).
"""
import math
from collections import deque
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
SPEC = {"XAUUSD": dict(oz=100, digits=2, fee=.035), "XAGUSD": dict(oz=5000, digits=3, fee=.0007),
        "WTIUSD": dict(oz=1000, digits=3, fee=.0035),                 # oz: ounces or barrels in a lot; fee: for each of them and side, $7 a lot in all
        "BTCUSD": dict(oz=1, digits=2, fee=0.0, swap=.105)}           # swap: what buyers pay a year, where it is not the usual rate
RULE = {"XAUUSD": dict(name="Gold breakout", hours=1, n=120, stop=1.5, risk=3.0),
        "XAGUSD": dict(name="Silver breakout", hours=4, n=40, stop=1.0, risk=1.5),
        "WTIUSD": dict(name="Oil breakout", hours=1, n=120, stop=1.5, risk=1.5, own=True, since=499630),   # own daily trend; first order on 30 December 2026, 22:00 UTC
        "XAUUSD.S": dict(name="Slow gold", kind="slow", hours=4, n=120, stop=2.0, risk=1.5, own=True, since=499630),
        "WTIUSD.Q": dict(name="Quiet oil", kind="quiet", hours=24, shift=2, n=1, stop=.5, reward=3.0, days=10, risk=1.5, own=True, since=499630),
        "BTCUSD.S": dict(name="Slow Bitcoin", kind="slow", hours=4, n=120, stop=2.0, risk=1.5, own=True, since=499630)}
CASH, LOTS = 3600.0, None                                            # opening balance; lots per trade (None: they follow the balance)
NEAR, REWARD, CAP, LEVERAGE, STEP, MOST = 1.5, 5.0, 6.0, 100, .01, 3.0
SLIP = .00005                                                        # slippage on stop orders and stops: 0.5 basis points
FAST, SLOW, ATR_N, MARKUP, ADX_MAX = 20, 50, 14, 2.5, 35
FALLING, STAY, TRAIL, PART = (4, 4), 10, 3.0, .5                     # crash switch: metals and stock markets that must fall, days, ATRs, share of the normal risk
POLICY = {2008: 1.92, 2009: .16, 2010: .18, 2011: .10, 2012: .14, 2013: .11, 2014: .09, 2015: .13, 2016: .40, 2017: 1.00, 2018: 1.83,
          2019: 2.16, 2020: .38, 2021: .08, 2022: 1.68, 2023: 5.02, 2024: 5.14, 2025: 4.21, 2026: 3.70, 2027: 3.88}   # US policy rate, %


def of(s):
    """Market of a rule: the three added strategies trade a market under a name of their own."""
    return s.split(".")[0]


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
    """Hourly midpoint candles of one market turned into the candles a rule needs, closed on time even if hours are missing."""

    def __init__(self, sym):
        self.sym, self.r = sym, RULE[sym]
        self.high, self.low = deque(maxlen=self.r["n"]), deque(maxlen=self.r["n"])
        self.atr, self.last, self.now, self.block = Average(ATR_N, True), None, None, None
        self.up, self.down, self.adx, self.before = Average(ATR_N, True), Average(ATR_N, True), Average(ATR_N, True), None
        self.day, self.day_id, self.fast, self.slow, self.trend = None, None, Average(FAST), Average(SLOW), 0
        self.box, self.box_id, self.box_last, self.wide = None, None, None, Average(ATR_N, True)       # 4-hour candles, for the trailing stop
        self.close = self.hr = self.bid = self.ask = None
        if self.r.get("kind") == "quiet":
            self.closes, self.widths = deque(maxlen=20), deque(maxlen=120)

    def due(self):
        """What closes next: the day (22:00 UTC), then the 4-hour candle, then the rule's candle when they end together."""
        out = []
        if self.day is not None:
            out.append(((self.day_id + 1) * 24 - 2, 0))
        if self.box is not None:
            out.append(((self.box_id + 1) * 4, 1))
        if self.now is not None:
            out.append(((self.block + 1) * self.r["hours"] - self.r.get("shift", 0), 2))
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
        if self.r.get("kind") == "quiet":                            # width of the Bollinger bands: spread of the last 20 closes against their mean
            self.closes.append(c)
            if len(self.closes) == 20:
                mean = spread = 0.0
                for x in self.closes:
                    mean += x
                mean /= 20
                for x in self.closes:
                    spread += (x - mean) * (x - mean)
                self.widths.append(math.sqrt(spread / 19) / mean)
        return c

    def add(self, hr, o, h, l, c, spread=0.0):
        self.block, self.box_id, self.day_id, self.day, self.close, self.hr = (hr + self.r.get("shift", 0)) // self.r["hours"], hr // 4, (hr + 2) // 24, c, c, hr
        self.now = (h, l, c) if self.now is None else (max(self.now[0], h), min(self.now[1], l), c)
        self.box = (h, l, c) if self.box is None else (max(self.box[0], h), min(self.box[1], l), c)
        self.bid, self.ask = c - spread / 2, c + spread / 2

    def dump(self):
        """Everything the page needs to go on with these candles by itself."""
        return {k: vars(v) if isinstance(v, Average) else list(v) if isinstance(v, deque) else v for k, v in vars(self).items() if k != "r"}

    def setup(self, c, side):
        """The waiting order after a candle closed at c, or None."""
        kind = self.r.get("kind")
        if kind == "slow":                                           # the nearer end of the last 120 candles, whatever the trend
            if len(self.high) < self.r["n"] or self.atr.value is None:
                return None
            up, down, gap = max(self.high), min(self.low), self.r["stop"] * self.atr.value
            side = 1 if up - c <= c - down else -1
            level = up if side > 0 else down
            return dict(side=side, level=level, stop=level - side * gap, away=abs(c - level), trail=gap)
        if kind == "quiet":                                          # only after a day with narrow bands
            if not side or len(self.widths) < 120:
                return None
            w = self.widths[-1]
            if (sum(x < w for x in self.widths) + (sum(x == w for x in self.widths) + 1) / 2) / 120 >= .2:
                return None
            high, low = self.high[-1], self.low[-1]
            level = high if side > 0 else low
            return dict(side=side, level=level, stop=level - side * self.r["stop"] * (high - low), away=abs(c - level))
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
        self.c = {s: Candles(s) for s in RULE}
        self.pos, self.orders, self.deals, self.log, self.events, self.curve = {}, {}, [], [], [], []
        self.session, self.halted, self.halts, self.ticket = None, False, 0, 1000
        self.breadth, self.on = {}, False                            # {day: (metals falling, stock markets falling)}, crash switch
        self.told = []                                               # metals whose "no order" note is already in the journal
        self.fund, self.known, self.paid = None, {}, {}              # real funding, see pay(); without it buyers pay a yearly rate

    def money(self, x):
        return x if self.exact else round(x, 2)

    def px(self, s, x):
        return x if self.exact else round(x, SPEC[of(s)]["digits"])

    def say(self, hr, text):
        self.log.append((hr, text))

    # ---- money
    def floating(self, p, bid=None, ask=None):
        c = self.c[p["symbol"]]
        out = (c.bid if bid is None else bid) if p["side"] > 0 else (c.ask if ask is None else ask)
        return p["side"] * (out - p["entry"]) * p["oz"] + p["swap"]

    def equity(self):
        return self.balance + sum(self.floating(p) for p in self.pos.values())

    def funding(self, fund):
        """Use real funding from now on: {market: {hour: dollars that a buyer pays the seller for each ounce, barrel or coin}}."""
        self.fund, self.known = fund, {m: max(f) for m, f in fund.items() if f}

    def pay(self, upto):
        """At the top of every hour, weekends too, whoever holds a trade pays or gets the funding. Hours that are not known yet are paid later."""
        for m, top in self.known.items():
            last, f = min(upto, top), self.fund[m]
            for h in range(self.paid.get(m, last) + 1, last + 1):
                for s, p in self.pos.items():
                    if of(s) == m and p["opened"] < h * 60:
                        p["swap"] -= p["side"] * p["oz"] * f.get(h, 0.0)
            self.paid[m] = max(self.paid.get(m, 0), last)

    def margin(self):
        return sum(p["oz"] * p["entry"] for p in self.pos.values()) / LEVERAGE

    def trend(self, s):
        return self.c[s if RULE[s].get("own") else "XAUUSD"].trend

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
        r, x, eq = RULE[s], SPEC[of(s)], self.equity()
        per_oz = abs(level - stop) + 2 * SLIP * level + 2 * x["fee"]
        lots = eq * r["risk"] * (PART if trail and not r.get("kind") else 1) / 100 / per_oz / x["oz"]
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
            if act:
                self.pay(end - 1)
            if kind < 2:
                (c.close_box if kind else c.close_day)()
                if act and kind == 0 and s == "XAUUSD":
                    self.flip(end)
                continue
            x = c.close_candle()
            z = c.setup(x, self.trend(s))
            if self.on and c.wide.value and not RULE[s].get("own"):                             # the nearer level gets the order
                y = c.setup(x, -1)
                if y and (not z or y["away"] < z["away"]):
                    z = dict(y, trail=TRAIL * c.wide.value)
            if act:
                self.place(s, end, z)

    def place(self, s, end, z):
        """A new candle replaces the waiting order. No order while a trade is open or the daily limit is hit."""
        old, told = self.orders.pop(s, None), s in self.told
        self.told = [x for x in self.told if x != s]
        if s in self.pos or self.halted or not z or (self.start is not None and end < max(self.start, RULE[s].get("since", 0))):
            return
        name = title(dict(symbol=s, trail=z.get("trail")))
        r, x = RULE[s], SPEC[of(s)]
        level, stop = self.px(s, z["level"]), self.px(s, z["stop"])
        per_oz = abs(level - stop) + 2 * SLIP * level + 2 * x["fee"]
        side, trail = z["side"], z.get("trail")
        lots, why = self.size(s, level, stop, trail)
        if why:
            if not told:
                self.say(end, f"{name}: no order, {why}")
            self.told.append(s)
            return
        hold = r["hours"] + (48 if r["hours"] == 24 and (end // 24 + 3) % 7 == 4 else 0)     # a day's order from Friday is good on Monday
        self.orders[s] = dict(symbol=s, side=side, lots=lots, level=level, stop=stop, until=(end + hold) * 60, trail=trail,
                              target=None if trail else self.px(s, level * (1 + side * SLIP) + side * r.get("reward", REWARD) * per_oz))
        if r.get("days"):
            self.orders[s]["expire"] = (end + 24 * r["days"]) * 60
        if r.get("kind") != "slow" and (not old or old["side"] != side or old["level"] != level):
            self.say(end, f"{name}: {'buy' if side > 0 else 'sell'} stop {lots:g} {of(s)} waiting at {level:.{x['digits']}f}, S/L {stop:.{x['digits']}f}")

    # ---- trades
    def open_trade(self, s, t, o, entry):
        x, side = SPEC[of(s)], o["side"]
        entry = self.px(s, entry)
        per_oz = side * (entry - o["stop"]) + SLIP * entry + 2 * x["fee"]
        oz = o["lots"] * x["oz"]
        fee = -self.money(oz * x["fee"])
        self.ticket += 1
        self.balance += fee
        self.pos[s] = p = dict(ticket=self.ticket, symbol=s, side=side, lots=o["lots"], oz=oz, opened=t, entry=entry, stop=o["stop"],
                               target=self.px(s, entry + side * RULE[s].get("reward", REWARD) * per_oz), risk_oz=per_oz, risk=self.money(oz * per_oz), swap=0.0, fee=fee)
        if o.get("trail"):
            p.update(target=None, trail=o["trail"], best=entry, mark=t, first=o["stop"])
        if o.get("expire"):
            p["expire"] = o["expire"]
        self.events.append((t // 60, "open", dict(self.pos[s])))
        d = x["digits"]
        goal = f"T/P {p['target']:.{d}f}" if p["target"] else "trailing stop"
        self.say(t // 60, f"{title(p)}: {'buy' if side > 0 else 'sell'} {o['lots']:g} {of(s)} at {entry:.{d}f}, S/L {o['stop']:.{d}f}, {goal}, risk {oz * per_oz:.2f} USD")

    def close_trade(self, s, t, price, why):
        p, x = self.pos.pop(s), SPEC[of(s)]
        price, p["swap"] = self.px(s, price), self.money(p["swap"])
        fee, gross = -self.money(p["oz"] * x["fee"]), self.money(p["side"] * (price - p["entry"]) * p["oz"])
        self.balance += gross + p["swap"] + fee
        net = gross + p["swap"] + fee + p["fee"]
        self.deals.append(dict(p, closed=t, exit=price, why=why, gross=gross, fee=p["fee"] + fee, net=net, R=net / (p["oz"] * p["risk_oz"])))
        self.events.append((t // 60, "close", self.deals[-1]))
        self.say(t // 60, f"{title(p)}: closed at {price:.{x['digits']}f} ({why}), result {net:+.2f} USD")

    def protect(self, s, t, best):
        """Halfway to the target the stop goes to the entry price. It works from the next minute on."""
        p = self.pos[s]
        if not RULE[s].get("kind") and not p.get("half") and p["side"] * (best - (p["entry"] + p["target"]) / 2) >= 0:
            p["half"], p["stop"] = t, p["entry"]
            self.events.append((t // 60, "half", dict(p)))
            self.say(t // 60, f"{title(p)}: halfway to the T/P, S/L moved to the entry price {p['entry']:.{SPEC[of(s)]['digits']}f}")

    def minute(self, s, t, b):
        """One minute of quotes: bid open, high, low, close, ask open, high, low, close. The stop is always counted before the target."""
        bo, bh, bl, bc, ao, ah, al, ac = b
        p = self.pos.get(s)
        if p:
            slip, late = SLIP * p["entry"], bool(p.get("expire")) and t >= p["expire"]
            if p["side"] > 0:
                if bl <= p["stop"]:
                    self.close_trade(s, t, min(bo, p["stop"]) - slip, "S/L at entry" if p.get("half") else "trailing S/L" if p.get("trail") and p["stop"] > p["first"] else "S/L")
                elif p.get("trail"):                                 # once an hour the stop follows the best price
                    p["best"] = max(p["best"], bh)
                    if t - p["mark"] >= 60:
                        p["mark"], p["stop"] = t, max(p["stop"], self.px(s, p["best"] - p["trail"]))
                elif bh >= p["target"]:
                    self.close_trade(s, t, p["target"], "T/P")
                elif late:
                    self.close_trade(s, t, bc - slip, "time limit")
                else:
                    self.protect(s, t, bh)
            elif ah >= p["stop"]:
                self.close_trade(s, t, max(ao, p["stop"]) + slip, "S/L at entry" if p.get("half") else "trailing S/L" if p.get("trail") and p["stop"] < p["first"] else "S/L")
            elif p.get("trail"):
                p["best"] = min(p["best"], al)
                if t - p["mark"] >= 60:
                    p["mark"], p["stop"] = t, min(p["stop"], self.px(s, p["best"] + p["trail"]))
            elif al <= p["target"]:
                self.close_trade(s, t, p["target"], "T/P")
            elif late:
                self.close_trade(s, t, ac + slip, "time limit")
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
        self.pay(hr)
        ses = session_of(hr)
        if ses != self.session:
            if self.session is not None:
                nights = {2: 3, 5: 0, 6: 0}.get((self.session + 3) % 7, 1)       # three nights on Wednesday
                year = datetime.fromtimestamp(hr * 3600, timezone.utc).year
                rate = (POLICY.get(year, POLICY[max(POLICY)]) + MARKUP) / 100
                for s, p in self.pos.items():
                    if p["side"] > 0 and self.fund is None:
                        p["swap"] -= self.money(nights * SPEC[of(s)].get("swap", rate) / 365 * self.c[s].close * p["oz"])
            self.session, self.halted = ses, False
            self.day_start = self.equity() if self.c["XAUUSD"].close else self.balance
        if self.pos or self.orders:
            by = {}
            for s, rows in bars.items():
                for m, *b in rows:
                    by.setdefault(m, {})[s] = b
            for m in sorted(by):
                b = by[m]
                here = [s for s in self.c if of(s) in b]
                for s in here:
                    self.minute(s, hr * 60 + m, b[of(s)])
                if self.pos and not self.exact:
                    self.daily_cap(hr * 60 + m, b)
                for s in here:
                    self.c[s].bid, self.c[s].ask = b[of(s)][3], b[of(s)][7]
        done = {s: candle(rows) for s, rows in bars.items() if rows}
        for s, c in self.c.items():
            if of(s) in done:
                rows = bars[of(s)]
                c.add(hr, *done[of(s)])
                c.bid, c.ask = rows[-1][4], rows[-1][8]
        self.advance(hr + 1)
        self.curve.append((hr, self.equity()))

    def daily_cap(self, t, b):
        """Close everything once the day's loss reaches the limit, counting every trade at its worst price of the minute."""
        floor = self.day_start * (1 - CAP / 100)
        worst = {s: (b[of(s)][2], b[of(s)][5]) if of(s) in b else (self.c[s].bid, self.c[s].ask) for s in self.pos}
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
    r = RULE[q["symbol"]]
    return r["name"].split()[0] + " crash sell" if q.get("trail") and not r.get("kind") else r["name"]


def candle(rows):
    """Midpoint open, high, low, close and the average spread of an hour of minutes."""
    mid = [[(r[1 + k] + r[5 + k]) / 2 for r in rows] for k in range(4)]
    return tuple(round(v, 4) for v in (mid[0][0], max(mid[1]), min(mid[2]), mid[3][-1], sum(r[8] - r[4] for r in rows) / len(rows)))


# ---- oil was added on 30 December 2026. These are its hourly candles from 01 March to 30 December 2026 (Lighter), packed
OIL = (
    "c-ri}4=Aqd+An%t*L^?F`;K=Qrq5^Fw(Z!qB*&J|aU@BSBsr3#kt9iyBx$6PB*~E^Ns=T<8cC8QNh4`A8cA{_jhvC=j5M}w%jdI9%QTJG>wV7ee#Tg9&9%Pu?YZ9izEivAoS9>I-{-miTz`Jo?|0w#"
    "^Gu?@?<3Fu`41!oFNy!^Kk{$*@&ES!f0voRb@^MDzjgUrm%nxSTbI9e`CFI2b@^MDzjgUrm%nxSTbKWHcKN^mX4v1l{H@FX`Mac${&7Y^xc1PQ3#skNP_BNq5z5sm=b>E95h0EHCX}mHdMH<WqCyyT"
    "YFtuCvkcAk9id$O*dCGvheEkJYVj9$9{<|a!KhH$ehMk7g0&%8ur8E~e+X?PYaz{YKBPDa(!at#&dy)^)Vd0(kvE}Se4h}KO$I~C;*X(R{a=<s@?~pCHt~hj_V;l+z4+O4u7Bn7N~(5d@uwG82Y#*X"
    "wB1lfqQk$B<l=9No`Zk8ybQbxrRM3ZkVdi^QjTDj&Xu$NH(q`BuQ|(Kw0lJK-`|Eb%jtjdtG`l_f?FZw<!mTd+XW$2lJ_Bbr#hs(3_AZ~+$`tKKm8(q9<lG8are*ue_<puXnrO5t@h>r+Cbzoq+#!e"
    "WRseIyDAm<6w1~AttBMy<b^cLoRHcc4XN$MkoaJt30q2X&YV1WzUB|!cZ!^nztVR7U-|6YfB$)nNs)ifWB-{=9seIVuRjidoRDEDv43O=|9lL8sH)we%<|udWI@p(Rql{#v4n&^(izItCo#XUYbX60"
    "{|E~yszPEj^fII@-U;REn2>Bj(;+d_kUUQzp*`h>6jlGS1^=ieow4t>7RT>w{;@h#ID4jWeXo?6f8a#UpBUzj^C$J1;(SB%qCc;$&XV(oTJeW^5c#)Z75Ii}@d$tJQ!!c!{(@gr{)N5ULb6~;3Wolu"
    "<ea~uUO6El1c$_^|E@WtObZVwcLwmE)W7)9`&Ziq_By!QNpce159-NwHYv?H{TE}iA(W9kKl#PVg*b=5GRv92$rfkd<F-7Mkyr~MVeGH1Ec_W;|9?Y@SeXh*col^d-$x-u)rJ!S5BtADs%ez==N|ht"
    "8um?RIDgwJfWg5J1RmhH3c~sPeKvPa+FzOFmr#Zs7818N3O59Vhz;rL=s)%npuZf|pBQn2v*s-0&#^xn*Z(luQ431Q=c?WKzhNMml!9FQn^!BH*CEA8YDiZPq5W^`y}n=9^v<6!w%oN~=`X(fvkZ4G"
    "z>V7J`&y1ONfp2NvdsDOHHUAl<~zI2ACyM9bL;-u`PWxWoGJ4E@mg|joqvfVl>GwjUDkoS<U0<>{KeeRp0jHH3@`k}$Hnw3OeokNQY8tAQ9D)0-?V?l%02Om@|F2Fw))D=okCQdoIkRmU(2+R^d<k&"
    "Cb7=RudEd$hO}N4(wZq{gyfx&7zee6lG9EIY~AU55z^X>i**Tq{4M*}yyNnXvcGXGAt|rm@i)A57ERs!wG}j9z7xV)rELBgD*VdI0XI-6tB)b=2C4jiiFJL`0Dlp&-}3#X^Wkr@w|raq`%~5a#drUV"
    "SvvpR3a<B^HfQCpG+zAu&*blSZ~s}v`^$ffs;T(4%HW(hzp``3A!%3kh7?sHt=>{*NI4(UIvc+VX(XX(?vU8J420CS9m>UDOG9dVJEW^a+B*tuW#K8LwgWK~!X5(0gcPx-A=xA}-4F=n;_%Sc3PRf7"
    "aYD)l=dZ0JyPy3v)f?JcZ*c7wEcsXOl)aELtvIBJ4T;T!_|M<G+T!@Zh8LX&XWsdO|N1G45}{@yfp&u5Pn>J~K;t-D&X9B9ym9uNc#3iY-&Z2U`RJUweA))L|3c}`19;pduDpb=Vkp&#b*|9b2#q;g"
    "6pn8K)aEQZSI)U}Ntw<uD#ip_yP|0D-Ee0E-btWHigE5K417Hq-(8@-_^1lKe#CgMoqi|iyrDQ(1IA-?U)+iliOQUWHe(#WGh=#3#ft$Ch{ZU{QE?;CMv6PDOQVd@?-g`U0DahKZ;P@pvqLE7IB=wJ"
    "3UiuV1uf1!uJdBH5g5w>evCRnzv$0K@Apt3m$1_=<{Il<V+@I;(W5qVgw@tj&D+sl3dR=r7Tai{1%2MaR<{^o5H?SxQuKa=-U4Xrz*S@il!F#(oNG4vKN2JI<J%R?{~F_Y50$lt{vTkI64>_;-|pjj"
    "D0DLijO*Unq$1}76zxZ6k;XB)Mk=H__%{od@R}7(^w)*f+Fj4w!aC<viIMG?U1qfZ37$x#HME!JtUAY-%@{`Srv{3~Z0=lk5Kr0Y<1^avlNZ)GL+h1P37<t#F}(a4_VMGcYxmqo25b<Ht4?vnxzS>7"
    "gl$1#i^~Q_V1qd0ZOp{RcO$Ul4aN{n9T-!h>%j|H+ULAOe-XH167#&K1Xw%*<Bft9*DzXqhMxVf1AJ{Pi93S0dJCUlLYsOqf-Llp_(J9Ng6;Gh{}_M67e0(20T#Lb9^<jFe=PpZLfg&A6O07bip9*Y"
    "NrJ~{7p*#XnCCf0eF<-zVYX55$rrSiik`1vvr^|R+T2Cl-(WOHi0&|4d5KY0IaBzo0r&f<9&`DKesXaC6>`AqyfaybxyK>`y%<+2zA+=KgKf6(Sr|SwIF^L_gRsA`QUnxlG<pq3%a@pAIpQbYjpZYZ"
    "eG?Xpa)uF60eFefOF6u70xN6e@I9_OhJQXGa&JwXkWtW0nB^^U<{EyF$6Rml`^~qta(p5Nu}yr#hRBcLA-=QW|5N1mJwDgy%|-@Cf@z0ieoe5-0ml1)5#w95c;i~|8d0~8@wZY3#&m-y-^YAoV8<xT"
    "tP*pGrb&!@_eHEXf#x~GuHaTm)d~3Y3~cUP#i=j`L+5&A;vAiGukVmIR1%f)2icZZE>+;cd_`UKK&8G-&$N{po@;l>p+4tkv|*MCyb__4tq93QduEQ4sz%~?Kn?{J(mvw@z2&N+NUG;|^ljhw6_4|&"
    "s-*WEu8ujIS813FX-bu=H&zvNKmdO)mR|n0_B6{aW~ClIlFX1<e{GQi8L<mo+@7R1YUO+m&%Ce;ei-+}{+Cqil_x;AFB0Y9hg#pQFA)CV&7sZzTxAcwsCs^=lGWh9d--BF>{7RJIafRjS|ezE6sQwR"
    "MZR;@{2Wo_NzviHbcz4_22X;u{TzPcmS^$y77yz|6=`M3d&yy7f_m_#QLAU24!p0dWUG<dxF@1KeBoJ!jt=YhCaX5e)l-;LrB!CNlHY1qpR~`{YWb}`j!+f6VCUPTG^x9}O*$o0Uea3`*6p%D(Y{Gf"
    "IQ4U(I<P;=*s~ARL+_q1d+Mo@dsU&8O-DRzYdxy^)fR2)kFuv8R67rOuBcfGeZ#aT<D4uv{DtE<9<7Jz1N5>+WQ9Rj1n8aeNf~$Yh@5jfr%0CE!S{2VLj#;BembY1jBzzDc;3(_^!Y{Rq){bUr7~_;"
    ";+rp43-59@9Z0kl1#2v*zKAH!@<zx9&#l!NHK;qdM7PMil%fZluXvI~A}N~Bc!DqKH9zQT^kpLg_xUBqDVxUVgfesjH%bx5a~UG0m)}aIt~Yc<*YkvR5Rqwrk}}`6r_64m2%Re(JgAe@815QViF%Xs"
    "xKj$P8@|zA6``{+qdXq9Htlxkt~}iV{0j06ZE`Vtc~RE6mQ%g8d|@?u%4nTaC{?<wB+gawT)@|?Wkt#my|rNErJTaostLZI0V9E))IJ{3QHbnr#AH8Z@n_niE7pALuAT*uVYzyPMugM`{8dcd_&3__"
    "_jK~IF6Lgk<rvQ$8KySQ-Kxf#;a#brMx|9UeW6KvK}Az1Ps#(WTCp-~od~jrzF4VzZ!N19T18)<?PDv90<hmSk5C_eI`uSVs!V=My^_kqbd8Y>(2P1!@3~&Wl~>*AR@<f+eMlXul?rH)>Qu3gBfnlJ"
    "uYRv0sa(~=C$;>_vtZroF{?nz^^inUH)o<I*Rna!dJWxCOPe%EU0gxcln3V7$P<*rX^5z4s#V+JDX>$so}eSUi|@s&U)ph2Hs@2Z3bWoni?lPX9@LOtI@dAsg+H0qIi6GlG-hY%YL&)2$oqgy(U~Rm"
    "Np?JU>Rd0YUa99hgD1Xjovh#TYwhLNoMOf5ZPfsew7w9}fi+=e$Ok)|i|j9S;cezB&a%2u%{C~J8+Ek!fMQi(=T&Nt=B+ecNyY3_b!<+9Zg4EG0fqKy3fH{B*mpUJY&nu^?v`}PM}FM%mGp1~C8z@X"
    "P%TP2M{zhcu~|`A;5kB%xc41xsW-r{24zbrmvIbt!Y|i!z|nGwiu8d$P>Bpn3J*#bW)B>-PpAf0O`s>Q6!47HNDD=B93rI}o*j^&6zdwU)YY)qoStW!*4XUt4A35`S{tstrVP5r&nR_hV#DKasZbK7"
    "M@Q1Ccqt6CufVvpVb{D3Z-sL=GVUX+`h^d;h_mces?&$+)LS5F$e3oZy?IF|Epb$)>Lp9<t5bcA=#NspYDDcK8$QXJD&ah;GEs_npQkM@b$5r7sLHOUa(KIg*2#>u8W|&=Qys5g!Lu1W`%RllIq*K6"
    "%c;@wN*HY`A5g1KqB$4s3@a}$U?!#H{m<Fl2QM{nq#W}pKX8K8gmzw8pVVu;$0vLm;ipSJSFOODKADkGMCUB^u-VzVvS;0O1Y4uZs8VYL+102bRk_t?6>x@$e^mZND(7M-m0C$M^^V5STPLMj6_o7_"
    ")2EopG9xPSGs1Nk`??NN3r2ECuMz2^l;@fBhI1_<=7cWLVk!9N3}v}qj>O%sDUI7W3;sx^&-$&jOBCkWtcR^I>yWN>7rjE}me~<%&>KVA(=R*RV82ymK%N-2h)g(_&xqMP%CPFBhWml&UG_BZ(iy+9"
    "dU%XitW3mQH0lcKyyws^lMku}aaO7`sQ^6&#LO>_rsas@QOjDwOQeqCe516fqSY$xd+rd!1!|r?OC+y-J3TH@_6@RcUA^W;yIVDJq<tbCsKuzvbOpQJ(o1zOe)h@)=X(a#sLcCPZ7*0rlND~a`ZBF4"
    "H4b|W8hqs-M<LI?pdM6H8CSp-FP~M&2x{jW-gthgQh+vVVV9mJdqX}VE(o|rs)*9920D@<-NUOG8(0e>u}|Lem|0)r6|lZxvwj8!GJ$Ashvkzo+Y;oEAV0bU2qwv@+VB>&&iQ(kv*Djy_VE&8BTix{"
    "NUwFYPULBsRpSzmY^+5eso&SDmfgLn3g90!74C{aEt`-}w19q2!3}N^KObDK-tF$d4FShz(DN#7O9Jk&RiS>PT4X>4dDogTSMv%RRd)gP0qj<*Y$|e??4be~CT7<B>yhh;e8Xq(cbQ6tje~lhH~HFg"
    "DJNXR33P^-&f@nnLG{*KYubvTOA#xB)_?;-bEwpHqSY7F;5k~CCfY+C&XrDU4t7d;7A38e!WZ(M4KEVlK{pNQR7nI!>!VoULIi<ZaX6xE5Rq|-Ip1N%cc==Je8CqUv(wX$yzjK?B~k|Xf#w96#(mFE"
    "c+movQhEFdy|06nHu4-8W3J(H@ZyFlu##mMtYsB-YFkCfrc?mw;;bQVM2$$m+&=;Zvtf@~UiHKvOFq-I&Y*rdrVg1_>#!a1t<*|6XV4u`2o;fL)rKloIjRIG8ID>J2X^aMCy4y_h=>)bK)YeUj&OHh"
    "FkgK92AOvbOwN^2HVmaeKB+2H(iYC)bYOk~AG<m_8`+YAst^XW%SNqzPsi$`giEzFNWMVVaR4Y+WmcnL&kbbSAjWqhDTuvPD@I*#gl7UhHgTGapq}=qUdllQ+QLZ3F#csVEw$<uP;ZOh^F87Mma$r-"
    "51jlKe;>m9;!trH!8gj#{yXr+QB;>AjQ9iMB?vnv0B^g#VXH3)+r&Z{4NEFiMj>7EGLUVPBIT0eREgBf68u?fa!lKZj4xotHHb1>6~JeQzyiOZx=DmwfR_|dJL-IbyDuJx|E2@E4>7|sWXK|TeiHKX"
    "&Whw*t^&TB96eDl!JIbrYh+JJ*s>mlC(_~Z6kbxtbYmGC?sJZ8=ysZ>6!eqGC+?Y$b>w6#@VgHFOasR%r*~2e{^?VN@{!h`Pm2$^G)hH4%{!|Sb2{K<%yolWRibsR8&R>|pn8_lj<w5MdK<H_&2E!K"
    "q4Km#74rQGHK`kMoUWGPP2aOLT`ke53rAo_Z=em$e)k!oJO}+hU@Tccumy~3N&9&iXlWwk2sV%8bX4O_I}16#Cua2}3>u|Js@cZ;QjIqdM~EOPphEW23BLbGjqX{)Y`R0c7i97aD2Avg<YdHI1AJA7"
    "I=786R-$rz1oJ9^CY?uBkLG^VlW92va!sM~kI={Pb}o^5y{<NC2kaC-KqByNpiBd}VwhaQ%3IJ2gYeuKKCi<#wt=;8F~%Ho#(@fu>oI&PIl4y{!Gnqva1!-9f~q+cC=vk<Ef}>q8To**dwCu?8jc8="
    ")e$T}c2qV^vP6v%jwp$6_x8@vUk}xb*?mZa8lR+gl>?^o5*4(Z30$WP*cOjyZe(-HA%_!q307`K1ng;3L)ySL@4=5?Eww`fs61ov>ZrRfslf@F$PXsk1#U1y$KXRfm|rIFL%1EjIEQtYfmWB4kKXez"
    "su;v=6D%4>IY5nms(_7?y!+r4X~^Gp@Wc1`>B8UZ;FB%HVkgBQ(%t|G=P~<qu#5#Tr+G;db80jSZPg$fCZTGYV4orQW|)iQgtFnuQt|6N;G>4dn@08ManGT8G5&Bc#cWea5WBZvav9)^QMe}-*KQ-`"
    "_LUcr-$O;<QhN~JNBH|oaQ8c~!(rH|8hmR5{Hy`}Mp2o}BNM;v(U)L^d9?5DQD-0rGN>K#uxx4**T4dqw1S=nfn)>}+@>@jSA?;T*$<I%%&H0XXay1601LcEJFPVA?m1jyeqO!=gROywQn`s=%028k"
    "0liT!ahU&SL`s-$0Y1LOCy|sP*+AP=)Q1$<c|}E07L>}a3IqD2qvGaJ04yj8`SY4`RUi22G$O%={3?d$_AsIhSSLZ&fQM1st$Tpnb#5#*z()<pn>ZlMXH>vjREjEE10s{R)Kne#F&&m0mT@}eVIILa"
    "t|%6sOa-$~giRiJKrc$3wFuqaOWAgm^y>leZNE;1<x^EU*!>N3)*{r}jtrq*w_tW}fh))G-8OGS8ybG}3BF4MzTP7m^XVmOQ#7x^gV(wY){ix788jyI+yxa}OC6}@#fSt{G4P=-L~8`atIuE^C$Q(V"
    ")e4T^4(_@L#7Thtf?()rm|+e-K+TtcwHzTg3c;t2k<DlHL9#IK3U!IOPa<YhP&YN@!KMNDI|@1}9=Ny+l$cN*^aWPGBeTXf>7G?t<595JR1(zOepqZ89IHqTOE#=tgx1RuujR<1bN8fBt-I#;0sO;@"
    "JIg6tjUb}@JgZxQDLaVsDc(TceJx9B6RP<$?jB+<@ZpN{6m*d;qz5VX)G%~0n<wQAHWq7hisekbrApW;0RDdfRdvMi`ofBZ1&q2dJ$C?ANT#_2*=N?8!-0zR_#_{B{8p_aA4jQKTIGOaWI^)a?__-c"
    "2B@`+&+Acps;n{g=>@ddjeZlP2lzJx=8%iZmaY4(*K{Tsuz`uN7%+i78KWEUq;tgXG|;~gncpvdSur|Fs%XHC#6v`PgxZHfYeO7Xv%6!-`+65R{~nQ-i>kJcI_92@<sMk4h~KC=@Sq%cr%$GVHy=@5"
    "&*TP`zX^VsqAAqUbV*WKbck#lwm!%MVkt#FOOezdy0^JkN}xR^5evDfdS}RjI{aDB>)-;FZbdq$ZT%UQyB^G89Agd8jq5)_1Q_mfL+?3TRZAib;l6hGcMf(Q69QA*gzsB`Q!9wLNz~+IAVLB7Qz_#A"
    "M4D+{X+DQ0IznYJ-fPqsVlX*b)uX<><^k~eDry4<xJ8!cN|^O+e{LRqiCImMY&8Sq-a>V|MW(m&Td7g8Y}$ALer_TDUxJw&Q#xiIjp!{!y(n>K+lolv1$!$){dtG$;yKdY|1)?N2HYONXYY{vL2#-a"
    "U~D?FB?gt=tSN3`CIM>TB;;ois#XiyjzqqV!((O0w=A@l2@SV~NGyS+Pr#02C?7GB%6~Wk6$L9z$R03r!riyM!I+B8dNC|w)&Z7~qeH+4s9r7=4Fwt{lh93qsB5EH#C;T^WEg7U4*$N!=;DE{^RVwE"
    "Vj&)EV}#7<vteFQt!QTrkva$qbSPlC%a8o@1^>Q>HOhbi`_#<Yn2DFi;man({{*~c))V%@4hmt*UDSm4=--BQ!YGq7phII^jj`Y=7F*>>nWTUT*CBcj-4nV8s5>=$gq9YOjaSgZUi4o8wmP7)c#jWI"
    "8%EuTBB-Qr*r&|he;)+eYT#QFw0%3i%hYMA9`P8>Ij(-Xh6iHFs0*X)%vy0O(4+*oRgFArhI(#L*TAhc{96X3IzxO+(%bJRk!)~=2yWL?`1~BBzcM*TyQ&tWjf5?2L~aQ<(;{k15hAbP`?CmHn1O)#"
    "l>;rixDp&GlY>wdHaI~Va;e$P&N{krwevDGdkURO48P$s%0nz%z}`nt9<fvj71>0qP{^Ob7QD#)D883uROKe%-ynRL;a2W^j4KCGd4wv`jyM|SbKqe<t~m!o_H!xXvPQOG;ZEdrHh#}SHG7A6@zE)e"
    "Fd3dSG1-Fq-<q=r@auzo&~0u#F>B<hZVg<;7)DUhu8rnLbPQ6t+Er1|xCt0%BKXZPIL{z0BEKJC_fcec29#|8{b|fAO>F_A%@Y~7V02N4&uNTy7k2uB+<1q3GT1zy19X5gTEP9WK%_(TZEC|7tUQG|"
    "zIN+F5M!T(hk8*9OTdepxrY-`Ik&-S@}VFSV3AvlXp|d~_xaR=tZxQyG~DQlcDNFeyTFSss(Lv?uc2q3N~9H6V~#`9_ak22vvAfVVt$fVWtZ|iF&uBs^TS&C?h4;N#+?h>)N?b~Y^kb%LMK^)ojTmp"
    "oyb}{6EW9rCD624V}OT}m0?!#e8-7aA$U%eG}0P=@(@|?VdHLC*l-vq3ZVHC5O)Z?a)D#4MAR#Ii&~L8iNJ~>mx-ADm}+-za2afASrU|uc_u(h`oIt{Ti7UtSHaz?$n1BwpuS{sK0Go4HIk{ptr3T9"
    ";3663Bo;gbMGVd`hN_pxS>PHs9E*8J%YZB(Mmo@DC-VBU<e_%uQP9oCeAVINRtK`a4ReiT0)lTM0$<_VYA~BB!xDf#FY#{<{E!c3obK}F4vYu5=<Sk9t4Sqt&@MrpGnFqB$YAhl6?G~BHGh>Vz#7BV"
    "sV+rTOhx84afFmgDPQVVy~r)n3;ZfUyQQ3m@oa$Kd_X(qyxj@7#-z*w%W9<r)v6ly`wXi`0~7ZU=VQ3@7L_y+mP>+i7?v9flQvaH)hbPf)r6`7X76)`Y}<wIDtrmFynCigNZ#<Ip2f^+=?!XYJ@6w2"
    "$YWD4SZFco$OjdTnbslC4UUD=oMb^$hXH|4+|z(9$p5$C+2^oUBWyUqCKkQQN2&5s4Oq}c(kY+#75p-W(bWQr7u++zepIDn-0@Cgxlo|uQQ0S@82Tt08M%m<$|G|+*qnKsfj_fcZJp0!a;ah{OOJY@"
    "Fp4~A!AV^Ld>y7fvwtV;sIK5ylnfrZtM_D;zsQ{uqu}f!An!TQG#Z>|4Yg(h9P$nP=tTr3^PSoNLqv5^A0!9$Gbqg}64%V5x?Q<z9WCU;eesC4Sw!VB(D_D}@~H((ltd_n721?W@nI~)JE-FYz~Bz|"
    "Ebah$>jwT*z;^?bFTiU~vdlTU6f$u)z`gFNj$+JJBa2Sq=~Eh0<L<Ly?*2cxFtiC6KnX9x>H)NTN}ci=>hE68O^s*hGbp<mpw1ysLAxh5hY*DXMjC;bx`)br3k<r!DDGjiSXze;i2`n=QY5r^EGn?("
    "PX6}H(Jc7)1utWKBe*&jtYAd0X%|*s1SUrT>B7wJH=_BJ-a(ISxs3AL*<T;DQ68f6#Gomx3#|`pdD-mZPrG|*F^Gvm*y0FvVae*|S}3X`8G*uIcF#;9j&weHZo_Dk$RM4`;Y+oHE6-FMS5pIOVJ0x`"
    "3!<tL8mQRay-k4Kmk<HV5|9<^PKHz`T>yES5PvTbtAmI$b3!cLo#7g)e<o(rOhwi@MQ|gqtDIs~5u4S#L}YG1#%T70N0D&}U~GQ$c!`*q2K#!ApF;@(!&A(95-MmUI2v)09_5cFqhZT9%;y6*&nvUv"
    "fmpv3v*ITbW>(y#1rgm0Jiee!m4RwtMwK9G$ox?;x;+o`>~MWwi&}5iaz8_f8~nL~J!=&hvbBe(o!}^WhwlQ2F=UMx6(0qQOmZ$zb%774U1w5)+5`WJ=44>(G^g<$?V*~iqcRPlqOBp4%F*gEYIwR)"
    "4m!%HRJWQGyY`+mD{;tkKcJ&e-$*0kIo<dXRXGm4ZA}_5vK^_wSPy6uoF&oJWn_domwMt>(MgF$btnV#N`(fylmXZ{RcgS>)4?<vsLy(>*T6U4A^Y37!rEXjSEzDufnw?O7Td+J=q}Honsjh0GN2zw"
    "cLw`;)i$+B6!3ft{+j^vis3q|RYj{K&k!uP2W}S)oj5_45+=)tiaw(&z<)2OPxd{@x<Y!bX&KTLY6IC{;O+%&OSgVd4M4!pU}GhSn0K(!gU&`REV72#oZFc)JE<7YE5zy;pSkOs_o%&}_!AUy0=23)"
    "K(7h3mWwO)kV`wjooN1`;%I}755q9#_qvXfWd~7L4!+ccIc<Sk6mcKowUFy&2$f?JULR*a6y_{vfxQr)qH1|{H^+mU-64u+P=|BDrTT$fyU1m;KKN3bv)h9hf3w#|y}E<UzG)v~rUB#X056<ZYfx8t"
    "sFm?xf97OnHN{I05Mi6{fMQ|z4BSqD#S$lCRyaAxS&{^v5XL0+$cJ3{0v*-ws-0wHYp?qZVGwG=Jd?N2aq<dm!K?zW01*#>+aEboUAfh@j%$Hm+HhX{z64Ltfl*AUPvAzz+e4~U8i0kZ7~c+<SDnlw"
    "mR@qTyV9z`oimWH52%|#^t=r|6UlqJ45~2&^~mhYMuUUB0}{eA_-O{(?xF@I${n~?ERf{^V`|_obp{(7>>K3`*s=wDp$ET3%PH=T!xg!-qQEFI=8wSZPH?q8)P%RN;v_hAB|dp$I05q9JQXkwK3Pkz"
    "bS&<kKxBl2owdOG2k`y^Ms=v(Ly^QvnrZ=p`e8wmBVL0Rxd7fI;@V{Ju2i5B^39$A7pYaozEJbvrLiiO8i9sI7<(x=><7e#7gkKe9BL6QxrhpqKI!L8WKs#{`2h%V4liXQw)~V0w8;Uw1W@5WNfdH#"
    "j%zT3YYK3rz7|uf&H14!i3G-)GY7Nyq!4!ar0!)!qjhxwj+zIgOA_0f$6Q|mXY)}X3@5ulES3X(-f$A~a)M)_pOU1LzJS$EfbkrnA|Y2XN>jJZIj&tY>+m-iZx7VR02N3be|sCzD6DL7qaVm)xcVz_"
    "*JO--3K_70iqcF2uue31)g;}kMgD?Hx`?_X$hL7#aN9MNX&qRU4U1LtH1F^XmxI&Hp!ZfF$}OUx(mknAW=_ALk6Pd-u0>^P$2WJbUNwreO@f%`DPnvNtN?1jeT!5NU2`iiau`>az%$3}<3XT%H(H2*"
    "XW9*GgPvJHu1+F;&B^;>G0(=l(<#V!A4lj2D9jsR=p?eT5LPS$UKu664K^8pxbs0{F2WyP^gWJQ8EwA|?}TCgVeo4|nd)@l?!~om4DKWD0c$rg=|@GGfnJ^iPZ&bJT%(@t!*?2OPm?)WkcRAy2m8tf"
    "cF*#zL_lX(!Kd}G<`{5p8m##ixE6~!jpN=Xl^}h<mDi{=g&0k(`?OFL@^H{q?1irPBcXm~;fW0KBEs8LF_5)Q*3s?`#*kx9*Z>ncfJFshpC4g|7{qV};&Bg5dK;JmR)UciP&(Lgkk7wAjWP;cOh=__"
    "Wb>q0HFrzCXtekN-1`(G??JoW7<Gob3Q@p4dLBF?4l}5d30_v=;J6R`68+}TJNMbHUEI@%I~z@=N;MrrsYS9`=c~hP!=Z#$5Vb*YwkcRB6|)Osei^8J5n#(FP#cx7mxkSAxmab&CVZFfp25q*3?kfT"
    "K)yZe7lx=d`m)x|mLkJr5pz-KB@@?`Awzn}ocEccaXSl^I;Se+S)>d=SyaI){ZfRvl;FNbve8d2Y(0mn<3*0O15=;@a7QkDnD0Kn6@^?YM$1uVFGH{M2f5-;@JFJ!&yMqi$EUk=7fsulDuG9>d0=m`"
    "yUOy;a-Woy0$N6__gJr?#z$#TnxB<e@701?LwWX+GriH_dHMvJf8J_Q8FY&5*;LCkA?4ck97=_%Rz-HNT&rGXgE0(oD!jZ8JE7W0mh8i_Wx%$0ihK465qP1-bQt2X1^G0pyJS+%WmaGFp7>R)oT(z!"
    "AqRRz5;<8-QN5@4`KVg;-0Cwu@k59AgDN%8n1^{i2iEG}&BSTndn@ZdM*Oh+V*Nk0$!JV4GC#b`%GXiPKdFw)sDH?gn&LZs7M7%dZ+xbjUJN`Nms_jM-XVX)xh|I)&(*U#j*R>)8{A@zQM4|8E@}Zt"
    ")Q%dqsN<Dw)$uZ)ONH)J>o3-2ojac|>jqTxTdRe}RjUuWTun)oZF}eS7u4P>V|&SzWT=$g=hfi01$LSKq|2$$inm)NQ$>L<ETSegairBK8T{_qv=yez?hUCem21>9mx0m0v;wLeilGTC>WUvEQnw@f"
    "j;&!;!?*gC_Q9HwGAh}UBCWKhr+9^1l~>1D&9cM0<^%!aqQTn^Hg;kifR8PKi#B*(^Nysbcx{^#f83&1%ziSIeLhgMN7d;lDbYEc;z<VkztP)vIE`C1Ivf~(r_XuMo8sB9mStLcJrP!v^jIfq#PX@l"
    "hykeN5>>C4bU(Orle8lz>m^^Us3SgvjyvTW+h^y<CspL_LM46U3kP?e;RY8alhq{{EmV~?=;{AI%I!h#iFfWlZmaiP?v0iS-Ake;5W8_wiaf5MabQHel+%VarMjSC16HKolm~0py3?CKEQ49qd%oB$"
    "e4&ewO{LHZ$DSMYiM#cdG<a^MnwzW+D?{$Ytcuq_k57ZSj)C3gLUkJ!za!bYmZ#J<#@5YUz}8MEr<ng`m=ib_+-k$q51#N!B2)yJ#UN%pBQH@k676ey9QXB5jA&Kt$>EI`ZG5O=p1oB`QmE>!c$t@N"
    "8S>rph}C12s54d1Q}#M-n#ykKrai#Rb_BF8I0!0_?G5M(elK%!s5-3U7aI|N->w?*R0D+)fGZE`BdXIL^5#NK=~6@rsRV0Domn$L>>=xni!IGn$b$<t!~O7c3H7Q2u7s}Wlu}^fiCjrr#2eM8!#xcW"
    "E)ni3OERATZAQ6DkAdG4H%c6;YXZ>BsNXw&0Q%Udl9fE6mhCJhG8OR|oYyC960gqHETXwtnt<WC`kDr<Gs7*wNc(_b@2p0Bs?3h=0j@fhPTBP(L49P|efp&}rj~rey42V3!y<P+EB;@vBirqFYRi-2"
    "4VP)}D6ld|b?RiEQ$D-aI+S&}mBO$Q$%5X?Ro!-wy40|0Mm^sL>mN~LV7c#fvuc4x5cSDkvzPcxk5azp99l9Ctf*6L@YQoL$ZY9TF)Cdpdfr>T_5(P@s9DF<hd{qfFa|-a<bzeUbG*bukDjRxidUDC"
    ";QM5!QJ%h#V{nT&u>Uy~1Ff72Yeb<ErtyjQ2z8`XPg<R*ZrPqzDbV?98T{Y`kr5WXYNC!>5#3-2Iu|&!2S2@2WwN8{!5B|bzwb?*M?LT4Gx4Lcud{hpvKL;6gjP>S-58NO#CcFR!(-J@@*hzvVqp1f"
    "RI@1{bAw^?@aud2pzpa?w?FrJdbw7%QP0=a5M5gl^qzM33Jhe2*1>bmtW7Y}F1wUAfE;&Z+b=P@eOU%)&)217R_6{e({>W|ihMv2KgX#<3dhU}F{gbgRyo$0b@KQ1s-9ZBv9g7zil(V&DX4dY++dlr"
    "0}tx0r@>CP7ogvVDG^s_{(zcyfl(BL{S*NSFC_qk5U9r?I|Fv;=WKOOUXKr|%kb7y`Y6e?ARG7*)ui*$dl3!VAAo6VO6)`xX}_l|cSW=rwSPkyo)`{B++x;u=q=)~T!+K%%d%$9HL6HSRc&;OPa2ef"
    "IV^)&BtV~bQ@^zZJ05ZVvl{IOE}3&l4VKsNYpCBh3Y@^+QXkCwEVvtJ{8qO>gP+Q4t47swiEic{%xQ_o?NRo5`hjhN8egdTs7CLodv(X#o>dxoF4my>0)E)epH)AZl{Dgc<mW2*STguomaoJ%EOCYl"
    "!}4V7c|bN1cMlRJ^Yj3gRSTw54Q0}*=ByjTnt)#Lf+Sj5%BRoOl06S5f3MoWu={96GI<g_eOS!7`MYNy*{oT@>bjqDb&@p7h^_>$o{`+}FFKi~)q8OJb*RElwM*p&oq5~aO&`Rp?<ZQVm|urn0==q%"
    "C)t#(>!b_3=8f8XE_7iP0tL41R&$absv#1ZrI9CIXm5%nbBB)5pMde59Pg=;2UTKS$++%TP2jv*N_8G510@rsOT4JX(a<1a?m5g|qk+JO#;sY&d_Ju*sa$nZJ0D7{v~ZCm7?v*Y$gEKgfmbF-A#x-O"
    "$TSZIld95yhE-Am?stJ4jDk``*76c8evBN+LzORg-%>IPwlxRTIQ9f+R(hyg62L^OfyCv=AM*sow)dP$IGks7J+0f|x3Iv0J}~Fezz`SIC})}{TA}Oe;mJG}WX&7oO8}TTt8ewX%+LXtSv(NM)bnih"
    "0d@7WS#?ER_vjwrel6YE8gbkJg&xjf)&j-oQF|ZC={2?T5{)4TE2t3py-BEJX2%e%C)tzWd99oW7FG$hQN;tCu3q7;X_?~pbSA~%GPin)s_Y3F_Y6dwOQEL}*qw+<*aWq(g}Pb|)*nwXsukS7NjAAj"
    "uHmg9aL3DS;7Kjg0gW2Ni^$?)sOu&8!i#alt5hpqAIq8Uvu-4x11jg)HPp|9gdy*TJS(V4F?x_T<%SM0t7v@MCzC3P`qT$2n?9>F=-Fg-EazZT(NKdgIiI?q5{{sTbE#PcFymZ4@C-ns@9-?DKp1S<"
    "4=rrY;db&KkPup3ylT?jMVa>2P>-yF-yX;WaxWT49l#v(5Zg=i8ceAWeN8}{>;Rw6=z=#RwK{=6E5z&#85Nme4MH=Jih%v<5R(h+)q7w=&2*$kB=*@1{sujSk&n}ubWpP_&=R=f8aQ7%Z9pmA^Gnp9"
    "Uh+T7@Ga22eh2^D$Rv7eg$5|)5%?z!QFkcgs#NX4;}0qo7=NsWfbSK$i^0xmm9x1FBgw&R6KGzgOD(sk0XgFV3A*_aM>F6YiE_XxK#o#+i`tL`<<mtGk}e6V7;VSUDL6up41oEIT*^G!jz{K~LZuf|"
    "F+4O$L!4v{JUg>jRV*U9i0-TfzK}WKrP;H2&373480sf-5vsUCUFlcgK3^o2{B)>ypnI<5Ksx!5lh~{;zLr`UgBFT|rhkcuDputxSz=MML=ox@Svi(D*%Co-l{ueyrejbmTFqJ(v_nu5M99yRh~N@="
    "YlFp75hAh@wR#Wg>a&9Fp_hWlx0fm(Onj6_B+r}$hgG(?1+3sk@9F^R+Y*%92vF0UnED{oJO-|NO<US1+aP+#LtlGPiWOi4^>nP3<vps;y}Q~!1x@otVmKRfLC&c>*eRAxZsA+7^f2Un1F-JSoFPZ;"
    "iDt7eoXx{J4a#{ATwimsyRLf5r-<ij)T$QL<TTYRMb<husC;ChK!NuHWz5e0XIh2#TImQrZ3d>af(`6S9Wbzk*4&KGM7x{d-iK)W5Wm;4S>Fp%C-n3OGW(Lrut1k|eP2m$=TFe7UGPW_TCSp6j3k`4"
    "q#Sy#ox;HbVlm$!BI!X6Fu#4&xNLXL%Iv`PL34MZrbl9yt*}Uw@~H%O1+9`7<qKjmA656;o1IM+YXN$hJyS9(jP8m<s-&w*RI7Z9;s6<w4a~Ym`(@_rA$Ztp{GP}+lnx(Xm}rL|3&2U=xcfgPRDwuo"
    "1m_Az&7MUCEQLi5-19UTBUEq+5Ii3hr$E(!rM%|}cyWsEB#o}s65_R*n%tS#?hcqa(b^6s9%Y`Hz~?(gvADiA>&XVw!qC27>b^Z|Ycw@y@SMAQi<kpG4p0X?@zUMF-~9fj8^77_#{BPS58jP{eOG|Q"
    "W^Hl{*gXO!QNbgye7buAuNXeAF#Abt?w(?EUMUZsnl}#RQ3m-a5q`^ZcZkA_50Lfg$h{ooRS^{k@wazXguCmjNw9hY?#^@fVH?m&DrQ{@_H@lPd<WiD14a?yZYYkU;=JU0bLIeel44fRz~FX~9aHX!"
    "ig&b+s`tTNZ>eK*iYg41^D|=0?D?bs)ok(0s*1LHmD#Oa!Mu8q2T5j?03MHJAL6JRI6h0+e4xx}w|Qt1vsSt!C5Y}fs4BVKsaEI}Q1TV(PBTUeWh-eaRt7M?Ie0A<h-=QTCc;PelrPiZrDzK=V9qhO"
    "&^%OOntUXInoGqDdf=;F@QogKFRn$-<X*+-ODLZ@^%m%S1g;Y!6K4NQid3t83kGgZjedIyd>-Q|MAg}+b5w@{Ab6JXEO0E22f()KfzG>NU|!g6$UF(?p4ndn*5;#5eW6j+Lg$!&p;_x>a~`A>t(dGy"
    "qDfu@ZmysTtxAlV#(n0Qp?+j#m^tsEY+za%D)lVbLc6=~&}!Dqk*B4=i#Uly>=Aed=@!|CF6&@u5O{FFJ#8AR8eywfs3`)w$EcwAJcuOar${NZsw52cWs%HItjWbw<i!oL;094Y4whZTXY8kYE5?p;"
    "p97h5PsdgQ|B2dFI!4lfIc2IE@XrkS!p0|YP_nVs32?%kvzZmMJ2eXy7^yxX170FNs;Nsf>Tw)hfRSu~No-h!(A(?kK;<BymuN({b0xgqAa7AGbLlNSU`}^_KxMz8A(gClfM7Y`aVct;@~udo1|E)4"
    "Dl##PE5E&a1s?0AIvqi+Xzd+Z+C`-rq#|JSIS`L<<-QC`gDioqzDCAWC@-qkfyw|IXaT2RLW_O&C0I!(Vo>AvRD9d7S5!4}ZPAJYH>p%t;4KYMM6by_U696odJoJvQ!V3D&F(u`ktdpOt!Z~(In_PQ"
    "8WYwCC0lD&eQ{?rc+)!Y=RIoND(XguuA?C_&vBAAkyMSGYN2F#4c~USxkpg*k(lkN8;8vl1nbQM3XB0)!Z5#l%bcP+0iO3rGx+BNG?EuBSM!vbRIB=m?v&B_s8w`HnJ(jOM|L)vKBW~Fc<G+se#xs~"
    "7AIT;Mlt{!jKD8Rh~6aN;FWpLp%n0#m{xMQ5E#^H_S#WfGLh#!u=gEwY_wWMOf2F~^PI>K<x00MR{gS~Zjj0E-DmIiVW~Q514?#)|3!i4WFRYSL=-qNFXHM}IW@{l>XG9$sB<~g=B^{Jx)>VIF^H!;"
    "X@sUaF{|dN{JFrte0qbHcY%Hz=43J~mIN&G0g2*dfirX?V)G7Jx}pZZy>|rcVa|QCslmz-cR%bBmFV7GLA`@@BjATL<hvhPQf;2WGtU#l*EZLht5D<1Fn_aST5tEbJ-X*5!D4ICathn-`z*{kl}yao"
    "Je6ZK*IUeCkY>R=E3FamytlZ*3+`Wrd75)g=54Ek81)pC@|7xtVymHDb%}_tH_vpld2Xcy+_(<7PzRM(NZ0fZV_SowF>Bq|W_=$hPzWzJ!>Z=2cseW?VNS$?Rm8eaCFHvA@Iv0&MQqkFK1%>vrxRC1"
    "etY{7Z>oU%By$_?D@W8Gf(!Hmo30QkbMh9op#|RzKm&BRrx$8awGUk!y#V)0G`mo!p%cLUfCessjg+CcC3v9<IXD5dE<iTKnX`1L=w0~91s5N~xcX2D^Wo7i&>@wm=GWifdgs1V2pD$eM)0jf<Jv^j"
    "$#c{Ib0Y8L`+MZ7aBl`YwhE@zs=B~3deEMUQZNi)O}4A^n(3ny@zM7;2M(E2kM;^TqwWmA0;@V1?5ZFBPr}&q+_wczxHUKec)1Si-_km@0)NY-1p1ET0eESiuk8iP>vnB>ggm!lQ}evVC9<On96lfI"
    "8J4gNzZIJGCK?3eOmRn1j}{D*p9jBQ@q91}$?6Aotxz`Z1j4FIF=uv;DIeT&3pp4EB$|X5ZlQIT-8g<_o^`WcsWnur5nO3bx<x@tXMcYiNsrk_*XG&hPIuqF26vceY(An!r6c|Zpp91DXD*si9eT`r"
    "ocR*fZ5`ie<hadgszJ`ER$XE)=IO3+#O;WA7Q@|5e=D2r39x2x*%HLR*@yP?lDtNXnTF4>;aLmN&-w65E^5QRx<($)aJqF2w7I5jbq`GF0k=t(D`@FS;Qf$JkONeLT8W4ES0xd#xnWI6j~bB?#D1Ck"
    "WRDn53Dz*m3E+|S>H(|*48tl$Wz6-)sn0a6CZrVEyYKGg#ql;!s0zAeOnSHl{4tDoR4@Ka(ecQM32@B?u-#fp)2JYHsKh;iZIG>o%i+m4s3%R7<SBNagb4CS%+U``hw7<vcneV#E)UQ~(Wq*X$oDpR"
    "1MIAHPtX|6xQSTIk$%+%v`*x4$)E#hv=!+FS6I<tQfNI3wKD;zHt)u2ESr6e0Y2vx_bHoWL`b6s|FRlrO)se~b9@S|kAa1h!*cl)3(b0gIGLs$sN7MC5%<lZo(%WdnV>o0YLA<>gl}iqp;XhLowI=;"
    "hV_3@rQoM;VC4=;qFXiW@?;ZRN1S7xsG@53yhyJ#059CKS*0nLW9ZayZ?rB_BksEnx`7b|!1)wJ=bDO9O<)%BU>vKGp@#6c1&qH!x@FB^k9r4Xx~<I$)d6t0<J&ukc@y?2Wb-TmFw(R4JVIwsx0tno"
    "MKIbs@Ygl7hamB&ek0;Xgq^DaeL-{Z?>zq7L(nFA#671r4Q8^&TE^tmGoa3S3_Nb0*W}w8Vmq1B6`z6OpAk>%P?YV+P>}@GwIfu_ZI^RzAznXGmg?3C+Uyc%Vq~9zS!O4@5jANEND7rFqjU=Gyye+{"
    "mdmZWga@G`?t$<1?)%rqfN){ZrOiMZAD^gdSf`E7Q8jlNoJZDS?R2whNBy{Gh9cN~v%0`${9Y|%Y`tLjk(`SvFa!Sk1$C<&qt2sUSGDv5t!pr{Bxu%1u*;ytN|C8cW*(@NRmjy>U|hL~s!Z_yGmN^7"
    "mei6QG4VR5X^e++^?+d>l%b1J?UK-TGA$um22sn*bEWa_35rTEu5)C234T9TMX++J`)0mG)nndR;GVM>R$yP|nL~H=As6bk91QIvs>%#7<bggTri}WUGfx2G`g8af5eU6qi*L&~PHDcuj4IK8iE9z!"
    "bL471qU=4gaZ${>I&zTfpZJ=Ma_{E`pw=DqL7J)2@RT`WyUcUoyz#(4FR!U$8U&h_ATyUSk3CfQLbO-nW;eOjZ5J#(61;x_n(l~RsRR{4MKUMmwA(yJUSOW@L>%V2?@7u4hl1wSh6Uat=EG27QsEhM"
    "4mlEcB%^*rsWMcwH84a}Mt<p@bja7+G;B4vwJgJ&?-uARRC%Kwn^0XFpkSwg^T&D#s5eIqDh4@F2FBk5hFXBgM3x|<&ye%WhTCAK2|S?YkdtP8FGbD`R)9TK!eY0;kYy9`?s@hVAkdPu07bjl4+dmT"
    "X}78#wdw98wn>$afw#M$)|+9aI^e}HZG)|vIzPZ8Qen0847A2FFN3`&nA1$)K_kfMWmHYzj^P|qrkiy)Pjed(s+jsw=~mSkU$Hs0Zdy7(HCiBZ_Rxo#CEz9tDqN)^KkqCrM@THidBjzc8uRQ1;x|ei"
    "=8~Z*b&k7-xMsZu_SvX6!|3A`Vx$5ZD;vF;=k31W`W_cK!(gcuSay=Ltq1o^#SpYZl6xBJ0i!LUd(16X6-zg7pqiXOEnY|w@O6`4+jWTZR`|Tly!SyaQ6J;kWMCPhxf?&nYSrtm(2!qc!TW8dT|3e|"
    "k%lUfsAr*&W;j{Bv-{Ky@Ux2c(9@KJ+n@QBm{Z?LP$AvWAMe5AlHAB0lq)vp5bA($WvIsso=8;ma9FOLuO$hnbV%k@X@R^)MCPeYSLvH`nnzYUzOUnb?L#eEp=Py=+?zlfX5FAf&8iJuCvV8_S>!<p"
    "=m+|!j8eR^-(u{0s7D7-BlV~jsC#k*E!3mxP|d>-rCU&@)8L`+z%sUh9Vdv3dEibFY~CVy?zyXB4nn^#L35s<hG(J20p14#h=B6g2NI-$Lwt03q+zG6&^sTI8CPmry;HBC7TZw;TM<cSMXeCNd4<?d"
    "MqP-MO!I~=HHN>ZNd+`;ym{j>ki7{podccV11>g#kL4gUtATKf>H@mF5lrT#6rvKo1w&eJt9m`6yB)LNbf2MFGwKBPYzBY51xt&kc(ebmvN0<tc(gFchH*`!-Dsc(tgDj2Cd^whTcOyRp!V`45z(9r"
    "X4&RGd0!3Ro0YJ0RJC||smu7x>I6!*Qv#|*hMwdE{mMn4BC1g-R0k`yb2;$pNJRsEa)4#UdRDeo5q#Al*RUV@;u}}nnU&f&%%ql^+-Kc~)C7O@mH^+13^Sz#4&ziH&p91KL+qPX9AzWZTdhc?;h9Rc"
    "2R&A7)>_!SHE$JqGaMDoV6Ba@_W>Ew5yf2+p<19KQ;;E_RWI!4Lx#LU#`gkYQ(*s3@Kp?NfzS5gJ94@3wfhWh6qQOm>QybOg7^EIC@1i35&rapqX)p)tMJ>pq(hChgN@tNhsr(+G)RR9>iEQcO2gFQ"
    "LR7R@{7OYa(WJo}Q*01>2~{lyqo~1WS!P8Hab{wwh#RbBYL{eq#7D3hFgF(%e}o>hpmCcp*Kzk$mhs;@jadDt-nE$3XYimbWlKLSlZI^QG$;MQt|!e?%xK#@Cs&X9y~!7pi7K^)%C#@%S)6L%Qxxp6"
    "?5<PBA);DLy@j$(W^-cB2Q;yD9BPXf7Fk2SbtAu{-S?Q^;L6Wz?!DGN_Zi1TmuZ>(Ve_WB7|bw}2EbWT;OiQUJBPNxd$+);Qjv|bJgpK?nQLi>-;jB3wE=UC1D1d01Z0be)GFBE0QkQObppF!7JjaU"
    "qAfz)nYE!pwTjuKL9x%E$}}VA4v~4^-sW70@tEhs$B+T3?y0#Bc+#AlY68~hQmwrps|v_~S?*D`%7UNXKtT$>Bh!+3R-qSY{0<y6h2v$C&GT(z__RVLqWZr<+>+5Um}MDaZWQfb;QI{dtB>Yw8mgF$"
    "N=!$q_56jyCFA=O2*d7k?31oyYeX&$(>VBOIIR2%cIyHI0_Ua;@wzLf{irr6WZw0a1s_Jhg3Ivk28F8vSKVX*W47RtbNI2*Tn9{<L1sW#(E+Mc5vsBVn|Xi_Du5x4$m||e;|enS&t0?)R=11%x521i"
    "fs3^ux>A9OAHacP<q$JHgibIlBZvxBYo5oWLaqRMbeT7^AWFi`o6*5vqLG_ZY*rP_3B7g9Z<2=*St-aI!z8-EPBxGem*5hwP`@Kw&31~BWVw2{!d-=bLz(dZkwgHATVa{Ev?N3D#;*JSXfRLmC%DhH"
    "nRg#1!<&Nd;@l^s$`H#@-<}vii;3Ugk(>!V^HIXYVDL+DqZy!6KhL2K&LBrl#k~KZ%GK9NuJT<(j;G`21RgnOXgtKjdn$*u+n^b8Vc!zTN2@93DI)aKK({x&G<JQWYt@2e>UtgieE8>cdU%W>TYsd8"
    "+i{r*%mzzTd$3oZ1}cI<PZB>MXT7NBo3v>ssVh7Fhmpt4uSxbx)b5st&A{d3;(f7|qv}2PkNZ!vuy_{q#{9E)fh;GPI)1+!ObzBeu5uuF!6}}Ez|E7_+Sa>HYOvsWE__zwtV`$5&HCi2FOUUxe8F+S"
    "3+qZZ>1aFJLssgKRbP(-z5aT86pAF>S(RQWj!Rzq56NHmBa5AtXO+*+13E1B#qQ%lF#oAab(WJV@SG(FCHL78r_Qf=H*fpo{-08Rxc&Jkc=nG~o>%`*?Nb;RI?<b{G#+s%H#fPr_5blGteKO39<zey"
    "`G0r!<9b+=n&<u7i;DqC{oV0x?|(}Bq0N~J-~Ffjf81riy?OtI8?EYKL3n{D@rR}VnjPN5{woRJ^lk^o^;lp?->R}7x?YT{bL#ZL^XmF$=dtaU!Zv@d4SsqNN3UMI)te7Psy(pzcagzFI)7M`<@+-_"
    ")rXH8PuGFKvmtNI?>BkrMxNGa$O?My^qd@e-#lgNfL-<9#{CmNFL+<73}j&H{Tu!Axi8Qkn7m$-rkmc|-S8f8my@58zur=`^?`?Y=2@7N#XTGyd>cOH%=(vg;_nw_*9!c;A-MXG?E4ZZwZVkAKiC!g"
    "M8iMN(dFamPvM*q7_w?ruhpi)olKPwb#0#n-+fJTqJEt5?R)2aZBGxVi*1369~;0v6P?{)vKpfK-;a2XWh5{Z45+^6TMtV=eR@py=kjd8Jh{I2^PT>T?4Aomd+WZAzF3vvz`*^aM|%>jcR}*3=vp29"
    "kf!>tD%Hop9QZ)DOh2^*i(f43FTX!~oP4T2nEUVZPLcEO*}=o@*Tt`$_9|3+HlKLsJ)=*1${(EOF#pZ(@4OFByU>m)o(5U>XL<5v-tTp0>Fn%CU(>|TZ-YT!t5Y19)T8v^AN30rKJIa>_nfC?+Ls^n"
    "(~O-H%$76f1Lbfzeb76>4jGjw=MAECJa`|B_bmj=?(*yi`!!T?`q#Q(_S58JJ89c~SWxlKu`D33BdoXHX=mG$8yMp*Pp#Yq2kh6uEZwW(pQSyLmC2(I`%h8MfD`_hg6v9se5*$3!=wFF687$?#S`gN"
    "t1hS6?y!%oEi2`BoB!0H-&j?_1&VUKk0UBC?AGe|-Hi%+%y<zk1D6lFAb1t*48+>2k7YW~F611iBJk<H=yTokT2G0!6}-5=c(MKaIV#r6a^RoRVNacpZ-bYPehB<S($l#omG8YfP62=Rw9A$4^L6}("
    "p5MLw-T2=JAKzQ{V};5E=UWSQ28sP@KbRX#bB4`xr%(6Jc5o_~BfHX~PMlc&$PIy3UU1&)0xRc7`zbQe6}+KR75=s7u7)1M3+|>+MaN!@KMcc13E@XSR`ZUest27Os1BP5?$~p|is05$qguT@aT3B#"
    "pHF^W^%kh}pL!|p{>V!glRuWP3|uFx?qJGOz<JB^wGb>h{O8@kg7p1<{A;x5_1_&o);^4Q`z1rg!iRC(Djoh_9tnQ33LjU3M|L`OJ$(pUe(aY*?}pv*k8?k*{G9h9-E(r6>Wl?;sQD?G<GzmQa8%M#"
    "JE+!vN(@{(jZVH~1S{;SuUAjkca_xjHR^dE?fB=Z6U@#I7C&`-4cBqjf>RcVliA1jH-~cMIseD2VEvEXR$6d2aQU$KSm)iQ1t%^jK<1>t>!(#!C}B^<UlSkp?vn!7oD$rBnxI<eEcofCC17Tmo%EDr"
    "^*!}HMbUuOtOL^dHJ3*o$P-Dmk1HzvA<apVxL~p~O5w8Wyn&MGd)nsaXH`y{Wcv%9WXorN;dZCbGc9pHH$UwLd`_#Xq>kXMv*-k#Hl26+Dwy&$|EE;02sZxTO^+Xcta~;_x9Y)n5q#r`zfIFSf!v?+"
    "RXv+`Aa6Mlvh+00O~|A<C+i{Q*$y>2C2|@}2~0k8I0wO1@StPV!1=%)P-HHcqqI}t%z9ov%>?p)Nb|h0VjkKbGyi@0@8`fGZU69-*ZJtwiudcCGiXKlE~(dF$WhO7q)v@`;&kjoiu64d%VMxjVz^$H"
    "huM!;s9tZi?`!+B8%lo2@%K}y_5R_`*Wo<8m{Sc;cUG9H2o|cUr!Rpyj(SXX)^r(tkp`>F@BOFr=VSgnr}OvSLcvpgtyAfX&f^&8L$LJGye%Q9W+}%Scp9gn`}JVVv)acPZ`)&=N^v&G7kn=@;1T9M"
    "Z}(KpCr*Ji%~iUdM(tE5Kg|2%A=ys5%6Z)N<OjEci@|wkCfMZ6c}ssja{|y%N0#4v7(VKhJ%vN1)p)!3EbLfDABQF0Q)3r8VS$#%KrsK=yp>~p4%k0`BK<Ui2rv6F%JOrQI{tCe%KdrtMQN~>?=7Em"
    ";A}k&a=r5|P)P@NVPM&La7v$gAJ(2aE=H`Pr&z1%slqOH_M|!N)S7+VQkhV_YrzVC)$>emUGQD7C93T%_NT4K>}Ovh26WQbdQ}uS3NAZ$R36-Pb{-qJIhaGAz#Tu{Z&}1cfu+a3pW6Zz>X65uKJkVQ"
    "b7Jp`@5{WMPo322bO)!LT%B`Ke;x6=$+PBvR}<~iOZO{kTbKE7oDtfvFP%xs<InzBiNQ$Xf<6ARpTYxE6zi=2{Ql=O)k)rn>xfdn&nmWxpEdln_0<1V^w{+@?2J*<Q~A>k1^xSK@u`bPCFUXC8>zOa"
    "(tknY{?=f%wW8m$|LLveC%?2jKKKhCYyGFH6d61ae03M;ZRD3e`)h2lkdB-cry)3`5BQ@~$l<{ye*J6#ntei|b;nbCVAx}$zh$S_X|c+J%YoLw4Sjwbrt8NyRP&VMgvq#EN%_;AeH{p6XaZXN8veBX"
    "SQMy`*1&wgJZ+Tk#Hu{!B}F^yfg8`fe<gStjPNILqE#Gdm2>i0*H5#$i6fmJYUUPQD4D@VXB|jVDG9z9*}84?bOcAKUJj9|h0cT2aJRE#r}L27k}jvs8FB`n0+i`r4BP^%_3ztmwT_G`)VE-#!LYP{"
    "+)?j2301NYSRCzS1((z(-TXL1D}gTkP8SEtoR5^I;)3hJs%I3O3CzpOrv;}o7_B8R#S_lt&u9Gkp-}3+)_Lu(DVF^B{=V?1Hr4Z#qzBb!j(57a^KnIQIPFh+`VCh;-F;2=7sbW}l62N%quu=2?JxYV"
    "5iiOf+ci|TbH$rMJD5OePO4}8X;jVe=ivF%vcLVO<>zC;{l`1U{#wsvK)>YcCH)XA(*^#0e-2oC7}U`i6$av-s-14V?W6*&o9}B?JA0{74xMuD(FyYDX@e%@EpWEbUf1W3<^Nwt=O0RG7xn$Me_ZFB"
    "IrrRN?=+7j>Ex9pNs=T@(j-ZeBuSDaNs=UKk|arzBu$beNs}aL(j-ZeG)a;qc_n$g@_IaObDVQsd$0AZbN}ZL$Jy83Ypw6+>)Ly5Z{2B!-C!=H*-P;W6Q~3a*|B`H`L>oC%%I(&FXXe+W-YQ~XXLi*"
    "d42Y;_<N!UlxxepWi?5~a!99%L3`<(e%PT$ug!E|iG8yv&bb_q9>}>rYqIU1etjcRgrX(vYDTfj6jP;IFvYUQyZLZNweP98EF$<xE{QdpANiqk)r<O!!_FH4<?E1rlWDjE%kov6sx(@pdE4QQ{hwsH"
    "8=Z|@hwJ@c{_RMfXA?EJ{qWNkV==qWLidnD>;@ZYR&)hsIm+_Ii?afyOv#(NUlw7S%Ao+HiYcc^tg^FQQm@fzJFOD`Np@VHw2$frheRI@;W-@QgN?&w3Gj<zeIA~@&*nk(J*|nbjdLdH%ss&e{{&^&"
    "U22Cr+o@P-P;<_Q?HwIK>};)u4sSJ*Ml;@yn@soYWs0cPd!c5t<r`BC6!i5$gUI4quuiv;<EM~w7M<6R)P<igj`^#SHgJR{?F}W_GczgraUP3Mn_M2@s(Leh;XWF9um4aY;}O|?Pf!mmTA#|XV|Etu"
    "yj+omXEs+9!%7@R)15CWU6o1JGq(_4g7JZ=XeG9J36v$ZdtoN9##{4JMT%X7H~+X>@8mecka%CD+W%Zqd-R$)BA=CS%@p7!ZPIz9>^)A5sw-J5rsGOqro9*TVo7F};$ivkOglvD5ONFTSNI}+VIl=7"
    "36E40HIbxtk;pn$3S)9p0WR=QZFp?%@tXEI28$v0z1&NXA59BnM2=Ox_Yl6rSjXok^#${|MzlhfX`^xz2aCGVeHHzzu4$@8*5j6Por3owOyz7oGZ(g2wlJq9c^B}-?wVVQy*(;2J2>o{7ui@H?t?Df"
    "CvU`SpbOS9mshRO*6SPUw#BMZxwHqr%o=8k8`0sGIkjR|_Cqs%Cl?1~<$q0!X?G)BZ!S5yfWAP6Y_f5%OqX`Tv_>Dqowq1T?1j@W(7uUf+=goA#WNcL*S*6A8S6gtB-dye)4fd5$j^TQ?Q(<$@iW$7"
    "5?tf8=ZZV=jI*rYAsD9~Jc{PPO1Kl6^d1aTx3>k4{JC7XrbqV$l9>mq$R{@ChTAE(@ln2FhVMk)Iu)=W*5wlQdo?jfE<@g-X=3j)pdQRmFWK8et+sTJ+W-N4z&r7s)^JyS^i{aKJl-AQqkg!g64Ru*"
    "?PuMi#@#aL0~fwB@Ary%xHH?3M;Z7^nPPy>*}p6y*DwgNTR+mQ2P(wl>@rneE8S3mOn?j8!&u)p$%=LbeN==`?50xQf2mH6j1v1<4n$Mw^51vw#dZe<sG63koYII1C$`hfj>~h}ur)Mfe@Y`RX@wr-"
    "o1CSKSeHARp;Y)KCz#g|61ZwznO>Q}6gG@G{A5q~%A*fKTCCrP%`~s<MV|E!dxRHaU93}6v`wbNfSiU>Tczq@khaX0i0!s`ratI~BsgcHY@;P;lPAoxEp$yAuxr9_;@4tA<ZxCW_%GDCcn}@L&QK)9"
    "-Xp=WYQQ<~`9FH0&@HA~9HzXF<!UhOi}tfdmN|3SKr?0sc2v+l!O@>3ap}E?Teat){Xxs&HuHpM*lDieMh1C}#$XZ3MVDxTE_O3T^wsppHX4_2YR)Y)&+;W2f|*!nDJG&>j__%Pq6=rBQe2A`uYiUl"
    "HSnr0pbRvfIEgCV*AZ9Gt6^mEhgur*<(R2||8Ill!aqmz`j^cRqknD#nQm_+%So~mHrZK+eVCUmxFR=sM!(w}yd|G()G6;__H3JWlYMyF`>NDB(Y!j1x`75^f#zeK0BPEE;Rv)tIefwIvD1xE%eA<`"
    "yT)?!hDqWll&T2b@;Y7c6P}AqNOnKPx<Be96+0t8F1DQ0NJPy$&vL|$G8x=DqgZ3_gtqHaQ@;EHEB}<Z-NseBe?EPj#wpos8dN~sIlWBhuKb7_P(npa4<TZYAmeP3tntUXvM&pcW0}ZR80d&Oy%$}M"
    "yYIN|@AB?t2-fV0fAeED_4x|J-J+R3+XKvSZ)A$P60hDSojE=DTWmuFu0*+=;H;c-GDU+kMX9<$B>H=x1v<6#`@-`k*?D9qK4Sy+MwW37N^Fl@q8m-{cKoeg2m98LJ^6D3GfuWFkSo6RKWSJcI@B{$"
    "-keRd&F^D@;eW2&P5%nqIISYZU8h`c3~Nj)c2YYHPz&UnrD(G=0F%1!PaO@Lj94!vT^zaBE@b@YsO<5T+C!S7)Bj!Ie$~Bl*wm_G_erEvDvjWVZ1A7DkN;~%_Ug};>6rE?s75fsZsHd??0&SBVoNm!"
    "wwNw9&8?kq^RdQX>n5vJuHGv&YLZ#iL!y$$QS{!2%aGxQ=|ZlHA9D3WAv@qL|Eyh-aj(nzoYgNu1mfF#c_xF}yek`o99)AJZ(cX)70fq<ri&}Pt8*bp@v2QOu@}yQNm1jxQZvta5Wd+VlPNpd!BxBu"
    "{NEE_{#%^?C_JR%(MLn{?4F2tyc9`J;Lk6d(tG#@DgF^TB*yI_7OMS7sclv1?h$=gQ@Bs9G=+6k;JdbG%x0gULao6LJAxAD0FQMJebq^UCDG}n!JW8QNZph{`Ty=}$`y#fS)D+?Oa<%K0KMo1XG*rx"
    "pk08v_Xef_c9l3OwrQ5y&4rgN3dMsz3)fYm=!E;gI+NE&CDkU4i9sd?$!u{dI_WDG#X7wC*L6tM+OV7T=ZDIO7=N5b92E_?Bz;&571StqXkQqqy<E<bEto**t;<tc>8{!*F(p$i=LFp1r0M1wdhNBt"
    "8x+YSS<AWHXX3f0fo&BHw!!<V>x1cD2~~O(te@vhNT2NsYwt%o0PO@sz$r2tCf^(6PaeUHzMyV#D$7JD=Ch#_(#*0xW_<zL<hlC_ztt}_hHExYH`pB0;mpAL--jk&-idSQz!_%QL{><^OS*v*NVS{1"
    "4t1RUd!nA!#e=tj5lH78t`xENJ!dkFX=#A@qMMlzWIPN}0+zU)`c&q~b$MXsqW8>74X}XYGN0MEom^(M8oB9=IM1q#I<)pKx$+F_&t_Ux%Tbgz2R_qRu_p^~o{sS=Rf!Pfm>0dH&hZHX<_+rPC)id="
    "cGo7*t!>9@95CIohEgcTOA%G)o{M~02wCDcj@e|aP_?lN6uT1|>R`o0oC0{{>fv);{4TTJawDg5-PDL<aR=R|o^xjjZo)34P$?wg5XNI0<;V$Ui)L?y+GU)`mW`0>Pm~egJ~M{#cIlFqa5i>t5&!<R"
    "N?|g4F(YzSEvr~(=6P5X7~NpUpZnnpHlv|sQA#QJjTM3&DDzn_c7ZF7@mMU{6x03h-khMir%mgMEy%JbcxE<z*BsiPM3Zc{Cot(BW<U5KCTs(BdO>l-iZjAW{v?mZO{{|)tMoL?$yBDXPBj+DqIv9u"
    "E|Duw&7lf>_${mTiYS4QT&MY<bQ`@TYQhUyjMb(Be#=^f_fO82TmDxM6v#R1rENOEHBpZ>BG-xImCrTfUKt$dIA<V`pyS~>+ydFMC7PxR?2(AwWwl6;Tt^z@9d3(WUWs<l?kP>n8+S(zy19|jxR3Bd"
    "Oxg(@p*Y-OKB-}HZ4$-Ied{XSBt>pGo66KCG}D57khd`EEen@PXPx721TS#`QWVc0pe|EKti;pNU2%vD?@t=M3UkLJ&I*o+G+Bn(s*7^DHlLD@SKvs#$TZRH)OfeLKn&qG)h3=IyYgP`vj+(<!!)`3"
    "kcm_L4F%p4Jm@-qn`koYLHH}xmGb=Wu<6x9bg3i$xX8UqdLJ~^B47C;SCMrd*Il?65~4kFMx@(C)dD4A)VApmRJlEWw{b)?dl9)LSG`w*dLK5_iaU&t`iPxVvRi2K{@Iev?yECHHFO{r)P^ve@nzx;"
    "V<*YRxfb<A1}MvZ38n-_VIcrA9QDBsmb1!lQ4rtE9`rI9?zvauTwL2>GiiRQO*8)PntYvT59K{a#RJu0oY(OoNDt)Ffy?z<O<II%FXENcPj%r;*;M}nxa`k;Om{6jhIzV!dY-{m`WacG6Y;}W>h|bE"
    "J>}1Er?EPk4Vk8bS0L}tE7rZIdKs|Cls&3z3_uOEc+X~vM>O(YWqoiEEp~p%Zd;1qxt`psJ@F!dQsgCs+2hIo7k2w`SyiY~;nQ(?+eZF-E8vS1ibETsHtpk_k#^3Er~tc;QWX?Ac;xGqqy9K=HSqNQ"
    "Q<Uf(IRMw@7j=2AjPp9_Mszx9`UN)rGG2>2Bd^qu82xL^xBp*jei^Ou^_d1cYBOxPL2MTqk})WjbXxdcchEGCxY4&L4<p~bERO4Wniq38f&pltN70~%pj6yNXMMFFUbt4=+v9&SZQ9=xUdu}ZQ*O1B"
    "BjRie#@=|ni9@l&b5u^%-l$uPC0@3BYp!5XO+*@Gx$(K@?6QwUIwnh>=z(ok_!L@_g}AO;V>iJ-0s7>w@50PspWR{4-iDL*nUd8w^+%u02F<97VDMv_STJYNH<^NoIODWAK9d)0^g30FtzjSC&wSNl"
    "3u%{r(y!>;+e>7avZaPQe&#yS8!XrR1om8>*;Tgyr%e$Kv)>+4)uvCBm}>tcjF?MIg9UT!+_8JA#Dw=G73;V?O|gEgA;Fbi1Wb$D!)~+6oItwu(UWsVRsIhB1B(AWy%DB6Q7OvUbG5)8){-lN-T_sr"
    "XU_0hu`Jr%X0ILxy(w{{_NbJGnXYrxmMCYM?NH55t-cUDkf87E8JybzeFn|1^ZGj#nq%n0RhXr0R>m%KMIT{TRoF+{D|^IGo5V!WE)U^38gU@{O`XE3KKRF&RP3M^@dD|pNcB_shioaC!Ut8Xr&1y<"
    "&@s$lzHP)d_=yix>}9flS%6dA#1b5b5C-X+X20pos#dYhbJq=3svK6CsGnqtsKZXoq$ixCQd|{zx>EV%3qG0|d%zVefjPPZQrQ!q;EU<-Uf9b?=;r7uCHSxyoz`n&7egxS`{JLHQ^>@N`xv`(Bn>l}"
    "GJfNXD8yQkM3a~-Q0&T|-YA_yV<7GCF`?P{HpA8Xjrqzvl}wM=46V3hXF)pi&c69Ax-6@ojMGW1&4Kq7k&K+-bR);vNp;~o=g!P~#6Rh~WLhYr)oA;l&HrEaF-PB95S{GxR%lwh!Mu*`vq-c99OI3V"
    "_`qtc&sq5By%DN)WhB#X%Fn@&iHA@04Km<C#zC^k5q0VU=5!exnhd)p64e*?)f7>g)9N&v2VTQ-_ONwyAJ{fu*=0`2Fl0~}d!#)2ZsXN>;E7tDLuSB!-OQ?A!YbZtdToJChcC2B2XbH5d$Y2~tcX$3"
    "uIt={xM{QR<;&mhH9OjUkz|%IhaF`qm5Bpiu@gs~rp}wAWUSVYe_qXl7>FqWD{GZ)i*>5=HPD>+2z7KOd$3%r7*Gjv9Y*j?7y2ITs_hf&?`KSTceD<N_-L0A*(1MloHazp#4C3B`rN7L7G}sNeWOps"
    "hDMPq8llLB;(8+8_=ItC+XMm<D`maxq$V4$%a}nooj30upWYEmDA8Wnr)V$N>?O<+kF@4Bn+2-k3f=$m=pD$-NRO!$gYw)xQ#tSnpT#CzL#C>dTRKSPay<Gb0{+8r<KxYTCp1#BkFRiAXj?4u>U4#t"
    "tgEiYr7V<B=8>NqqYp6W<^M?(Re!$UY172|mnmA^3lX$k-lqA@d9bR(nC&kR6<nwGd}CBj!zx}Sa_z0NC%R0eavnEfsn`_hGTrvbTl>YFMN*=_{|bpiZ$;%Y*J;k(H}zE)c`i1*7K$fZsl#wCO5OwZ"
    "QhdW<1<{hoZTP~p=?mw?eS#SZye<Utyc+r<kQt*D4|%RX*-qT_;%)PXJnNbibLIan()>RVIK~R;5@P=&I;7aGNriMq-*ExAaNjwAZ4ApMyWxzgZaeCBis{HG<a2%cX~!_1e$kpumCwFrwT>O$jTwb)"
    "%JMbAI6dh_XH)FzXQ;<)_A6s%9yVk50*X@gVvE$EyG6@#iaK?UxG`-}lpC-P^Uy(I``fNUi}|6pAz#+(D)w9V*iN%1#eRn}_YLc?!i;#|p^6qwHoKcPp2bV*V4ZJ-Jn>D%_B$tv3n+GKsm4Z_T$AB8"
    "k|z$Kjau;D=3pZ8e3)LnMb7*<IV%rU7tic3H;qc)R+(_`RHC`%yu3!=2Z$EYpv-^~UWrlJA#1oM9s5J{C~w_c`5A7^2>lX^FlAn#kv3%PM#C+0E8pzG`->arEa@5XmBQ|n>=obiw(Ou{|B*e3Hb91K"
    "!5Wz@#sqqY*l0)9wAYEJ)Zq5P!9Vlj+-Wd1-YS!6r;vm;4Q}m_4U02z20iu@dn>8>pi+(aKL7Wf)9?4`X#z}?LH0Wr=8R*Zg|0asb1?s}A{?a+5vS_qp8tl5?1B@Bb-a>m@Qn)LjFO>=y~Go}*h?(4"
    "F2?#ACdhfa2o3td{E&N)LmiyKQ{q<qP@ly(O+%A9x05o9eg2jGNvZb9do#)2zIREd;+miNm8tO!=hc!(QL)pz^H6ISZKJ+55pyk3-C;M3V$kNASyRmV^cAOMkh*n(FN40*pcu9}bitLPPX3lj{=>f}"
    "s0_#PS}x%$_@J0t;Y94hBkU5YQ4!mL*2+(^DiUbPROmi0XnOxWr{1KJ;j10tIUKb)BE%{amVNB$ZrnkbwCQ$+GkIMfI@4}>^fzZqsYszUI;48<6O(?dlWx!?*ebh$tu`6<MJ{Dyna-dPyWLu5%@u5u"
    "?M^m7a}Y*olYT?F>WDsg&vq5d)qrinEH7d^Xvp2CItWrf*UBcIjWMRkZ<H1&U}8B^CDbE|Dc_qneQ>K{nlK?=nWzS-KvZLs?13FSiM39->8Bp*<S6(iZ$yc!*#Z3!KWyw=?Gw-VzG<gj=7m)F4DH0U"
    "tH1H5K_r6_)!}CuyTvlmKH*2|vn|kQ<GgLW!6~m8uS_CtbC#FWxn9Qle*(T?d4*RpXzp3jnq;kBWYtKNAxL0fnrW|OI{VanIx|(A2RjflbzGTZZ)SEV#946g@BYhWSuaW`AIi*>9l@VuRHip4CcRbL"
    "2+zE>8P;Wo)dWTAt2kk@Nax=<6q>rYI``7P+K{if&K~?i?sLsv5pB#etu(5#)G>c+Aza}NlN<j95$`O;ZY~i?;$H4yA5O7vjXBXd_T2&TnfB3z5E-a3KAB~wMXcM|fvgqZyr<adRdXyFc-F$0A+}??"
    "M`7D$+j7pRV|Y_j^jqbrdJ5TI%A#AY2i2m2{c(hb%$;!UmY8SFpWys|Q@f%aN_}^MLU&mXFkv*JRI$BeKR8-)IKON06V>o+{qXY5s+YmOK3}xar|2!udnTp0OF95&7~=S-6nVIWi?~l|%)Yfu;mxug"
    "hOvm9ZdiV%F?-CMvo10yCDwBhy4d+A@to|y8Wd4I4M2$J>O`c{CXCV{$KEq^h+p)}o4_kwD4S`GtMVjNi9_0;E&C)w_62&qqG$_@iU>tSzxYjG+3B<?DPt!Le6)uH^idedGL^W=HLp-KA>a?YYi22r"
    "zw?o)InSQ|4~5bYkp")


# ---- Bitcoin was added on 30 December 2026. These are its hourly candles from 01 March to 30 December 2026 (Lighter), packed
BTC = (
    "c-ripWt0?W_wCPls(WS_26uNSxVyW%ySux)yK8W_V8I;{+ycQNXn+ucGt*slf7S2*e!CxTe|Ya&cdcaB3^UzTkDRm5-uqNncSPcik<hU@Mg7}F|BwHf|Kh{B|KCrU=ie#+o$}u)|DE#RDgT}F-zoo{"
    "^4}@{o$}u)|DE#RDgT}F|IaD&{u|hTr~G%y|Np0y;QlKZ%)zE%Fh@sC3Th>bgE{z1P(wTCf;rk3R7~V-P)ENE=3wueV2;+ZK^@&GsCBmtD&F0LIr{I=pvImV)Gp5lwaYv~t)y~LxvUq|y0Zqg5`R!*"
    "HwY>wF@oCVv|x_*j|=8#&&Hs3SuL2O?LUJ#`u*CVA{bOIwRTXM&l^;{cL#IypB;i4JE*#}Zw941LxPIQ^`H=2GpKd%{O@H)zXi3DB*7dVIwPofj}2-iLG4mr1vU1ypcta>e~&etpsLvaV^Cvn4(8~{"
    "9zmgMd{8Sn5ma`9Qb6Z!Q0p!k6smp+YTZFOrSETpT6a(@(RD#N)1Z8;b1^6${1_CzQwO!n%t0M}DyWz|3+m|6L9HYx?-O%mP#C-%R4#+^Z1$9(#*P^j$5st$?BH+`EvTa-g2MNmpz!_pzt>ASL3IM&"
    "(n0ZHvY>Q+SWqj;7gPj&L9P2(P!SBu$IASmYUg!OW8V*I?4USS+69%%azRBfs4F?n?Vzfmz<;mj_6FsBf^&~DG^lt7<&>OVL2>N+pmy2yzt?#M=XxDGD4YZp6MI!qD+%ffl>K*5IGG*P(XoSCcTm?M"
    "BzsV`QzEFb7Y0=gAA%aYQcz<Dcda0QP%Bv<%)!wP1T}V0j>C={6i(s?wUVIltwCv;Q$MJcB=|4Ze1@Qo4(htSKPXiBivAb*`*=`CuL)}1+k=W=tDsQTIjFHu2Xk~t#h`LIF{qUUg;-e>)Yw5?>y4f^"
    "sCd^1Y9-%;ieONva;gV&bZAgs(-&0lDt`pE?x3y@26v6xmo%t#2X}?_T~Ig)>iV}X3+CuAFM=97sGeK?3F_z+L9HaH4m~t_P%Akc6b6Hei51+{+n}yMeG01QHbK>;9n>{bU+<vCeiF>lFFOX6%b;F^"
    "F~0_t`P4ymjC+D=N&atZ-s^UBP786b%f%GSariBo^BHCgb-sw<r{jEe?n;PwBszb`<@i1PW%x@tI)>xpj3kWnQ9>m`!g%x($9VZYrUOqo(Kyo^*zZ?&8~h%|;~p`Nk6DzzmE*(tHcq7fi4(<hVXWa3"
    "|AuqySH|W)=5#eI#QEP0&oRFHJQv0HYo4_NUzCVDB5PrFjxX@HyUXv6-?V0iFU;c!oFD$5D{1_#t`Y>|@ZE_D=%nTNqptCr#j)ys@qCo?mK8?^)<UZJ$Bj`GXGL;E9f{+{&9y53p$v}wB563r1jhfz"
    "c@&tz9~k|xq+*qZvl9^|A773;QefX70%t$t?=VT|d~=+4y?H)LqC5BbsS=-<+me{y0{d{INUS29_r&TOv&V8i@Na~>7FPS(-J$ch8w=JQ7TAr4-`t%=XPiIXGswIW=TJua!t-useMB%m(f-D7i5Tr0"
    "&xqN>>fEy;_-2QUV%%ql%_Cy>7c)mOlN-^*RPk#@3J=7=8^D$gM%=rXOaNzwRfqF;GDZPwVFAYxSef!2{y*^mCG5-QjL)nzdLY_F`0F<I=sw2^|0m|2z;PP*D<qIb#tF>mu@42t^l+{xfLHH-n!N!2"
    "+$i~ZBnESSbFt`*=J(j{oPjYUPzT}c&t`XaAn*Udw8x#>4&nSSfe}2M=W*A-H){ysFob;==Y0S(B3Yc}#E!i)_gAXSMNgC)GtLR@Jg}nB0H&!HoyG580}(Us?19zC59}ncQgY!BJmT&rsrM*3b1T!$"
    "o;MH)k6R4^+&KZ{h5W|}GS*i);I4`9*qq@dQc;2DJpp_K^5j+|zkhOPwN`Sz<*qJ}xvxahtzxe`I%{yz6$Ju4ff3ct5vahB|6rdrgt%)B#8?6dlmG_BJ)fUbT%HLa@;?aBz@r+7s05CS`#<BjRh!dY"
    "m+4~)Sx;nzu9bW8RuaNM6|E7nOI}GS9VIQT&))2sTxQBH%aV`MT()Uj$u6B_wKYQ?%PUQ;Z8VR@@JyGA-Xd~8WTqT6^)yn;v9xY-+&V8+WWILOp4wS6YIVz)J6c(?Yqqe;a$4S4dnE^Ke@)VAMH9o*"
    "$m}*AlR@st6Y)tKQ${<<1T8E5b+N(=CYv0#YH3NcTz-)iQcjCYFR3A2O}KoPj8aTrb6#evu+;Y)H7#_7X=ZvdTWb<O*~(?sXm4wiRZojZIw>wMtfg{ZZs>UPlbI&JnAFU8*Aq{xP|GtkzJ{8`L}7$!"
    "t}EoTl}rDTLUKc@SgE9s8Eek#Qt7N8IpUJ!)^M31ZDp%wmTA&YRuReT@?I8M`9m{XWo3y;<*CmKpUQ0AtSL0BWR_;yM=#4t880<-jWtxBn^Qbe%-dRDYF}+C7g&uWb#;fQxg3)c@`<0vq^I;VYgxrz"
    "nIm5`(v!;SuRoi&rV+<}H#4jvx?XO|WA8)HZJ8uVbiWxS3qVXeZD(aRyRExgQvR@-SbHRomXNm0T!q{x*5kTS=judVrpKf>>&R!dlhT$?m&;b!tD)LT_R2-AqX{(wM>LlxlU>@d`oHBA=%}FE<g9d+"
    "1KP-nZ>5tfl2#&Rxh&Sg7ThOm<%1NImoiuivn$cj`rR6=J>`VVGm~@;vAQBJbcj5V<vNr{`^j$eBM2R#!*z?vZRORx`a&wodf5JF8LM8?L7&SpQvr5NBr!CtNhM9RZS;hiO0JttdP=8(PzU_3l+N-*"
    "H|dYe)>=16JZZ?9`!hop=^#ak`V}j+rkB=ciOH{POe)h-FKYogA{QltKF~}ir^zQ9G==#||1t5|>jtZ?EH=}0yA0MtVDK@KX(_W&t@1>C9kKbSaW$D#)%)xvw}k66`KsxyALW_c)|66NW6KX9^}fzA"
    "?d5<}lAW5H^WN)PYpS$0O+nv7foaTNAw{&dIiOjjx=xmT5@J$HRVmL|%S<vk4)XHSrCpK?>}(o2zF|Ekr*m-R=ZRG%jjidZ&lx6#e6@~y2AHFv`Q#5`l28_ldp)^?S~6FgnvNQ-OSA)zW|C^M%M_4p"
    "(nq$NyV8ZuVVXqK7&0)x84qNGOkq8#VU&(kRWTx%Quk_B9bm4?cJ)Foy;=QTHR{pSa#&YNV%@24iApZ1Z*GvUlk9mqk-8ye(fYb_()tb#e*)R7sPbBJMPqv^z%e3)RasR8^_E9QNj$o*buz;g)i7o*"
    "tFd4qFDvZ;cKXU^ou^O0*fYIm2FPkTp<5(l$WE};!+6E7G3AJE&~8#j%g8N|dxF?Dkajq*v2bQL`Aza^B3Q1nMw3CX!yTCc^8aDosbnKRM^Xc`O+wwr2z#V{=ukN%GxdaqaL!uIMfEq-(u`7AGodxV"
    "=vVVy=EF$ULB&bdnS`9QmdmnHn@LS}+C+L#!yRRsW*`R9WtpD0JW@p)$|iYZ;`3a8?JwQIS1ZY6g=k@r{FJO^loXy+^0zsu<7BipW|y}>!W&|9K*}-xIjKih*UButBfY5ThUOyKc}?wQHTk8EwGox-"
    "BWig}T)ir%WRVOf`e$UcB-77UD*Z*5nFL_E8=O5tCrT04{tIlF92O}U@TX5a^W-*2sRwpy%WZ1|s~jksbT`V9omix0&oNxTDN)}2Fh)zWUQU<`n!>t9j^nVl&N7}#>f-tg&C78qC6zYQYP!|R$*dvt"
    "pBuHCx4&jEXHlHNrk~cOZm(-a&TkLKCRmfH?k6b1C@BEO=CQ7G@(=8lMl(qxA~=_-OAI!n!%9_%WDIyTI@lWpQeu+LQl_z{K}q83Adq$z=3a~1Rg_`!jmmFGW-o)e9@Nh?_9eQIc}7!HZ={PgO5ezz"
    "<T!_p<gt{nRZTePDD2k^9^49(Czn-d!%{f@AJB7@_!VHb3^K_iVSUwMz%;U1DiDWWl9TnF0vqkof%vk8`s+z_H)%{Nrxv-)EcdmDF+7`@b>3uU?p>pMsof#+BiP%no8>!I&>4;NQ)4~!6UTIwmnOCj"
    ";Mk(Fh&sG4`_cEx?B}#hG}~kcm77z3;O`=uN{g9-I!3;jz8VE0cgkPV4QBO|nSLgP<}n>Xavo~$7_n)k3$%$zY}RXK%d!T_7?5xabjD=vMrh(OId7iAM=iidOtO7knwgK<fDE3}mekBCOv`*!<Tu$b"
    "akaa+8SJGwiN*p=VirkB@t6@P<aDa$4w;K2^Qok}#t*!H^MkBG(^gUk5g?^LwGo#(xI@jhW8G!+GkNTX5{_q8*LggN3?bu>aR5DF`ZBT_cI}Pc{;UUa%kR}PX>lemWEK@a1@ug!zV1pl{VLJ5sEG+*"
    "WHkHaFVrKg*y>(~8Y4@HdNtY3*HPm7MGZTMN6b2zIWYTuJlF}TPacwjj<G2DCK##;EEosAONIWW1)-;jdU9~_l}K$NPQ3$_{#JhC=M^|)h(>5aiIUw^Lvu-B>Y-RA*?D=>2>s247l?sNc?Ng2lA78`"
    "25B2f3bKYs3&t0m)(RqDSDq8KpIKdEoXcvt%HC>IIX%(7*OC>+i>4VR0ng3T_b^x**=Q_{D+f$D$!=D|jg`sLB97k&UWURi%_K_WX*DU0KHb6(Wn-?wXx~+4IU~)<LqeITePkSU-5WnyN<LVz<Q#fB"
    "l=^^usg&!w2)!#s^d8CxDPz(QvEfwV&#>Y*oY@0?C{uB9S7Ct&)<2v|s!2{~Pz~`w>||U-LO41fbHA0YS^&)(!D`lMRaH4;8MI|63bY=q=cVfRk+q-5$#gKa1!lM$(7&~;rXqSa55%v<b)=z2W6Ck="
    "c9Znf$03WT@mg}(EQAy01+to&JZBG7dkyfF0^XgWA)45VgMVtTy&1b1de%UVsRCMyve&*GZNW`RIX59px(po5lo6hWWGqA%;4l)v{!!pF895z~eq=!Di&0~}$!8+wjX@NLS!rZB+`S$5a)L~M*8M2S"
    "Exibbq@yB6;n!x6oAhv3QTBKXL{x!UR)VBa>fXDs8)WPZJl;n06TeD$%bc=DTZ7}3-UH^4Hb+06bL34EflDofBGjTD`@yO;jUk_#<v7)LRN9&1REfdw=3{j`a7-nvJh<^|5@OAf+9oTzOk!%V(#$5E"
    "wOy)dJyVruOQE>U$ZkG#uB5ni*cxt#V`U*GSFGFSz4^oBX8-TCpqA5=(c|DBZcvLo%^dPGfK|_9b%&(CRTZcG23PaaB$Nx9NCU4pfSQwmE4dd@yxyo{eqw$WPHl)n{L0Z~<c!Y1%O;VldXRZ?p;&(E"
    "Far)}7`;aye9bx;VAdG7+t?{dasT7c(G)t9Gb?K)6umUn8eh**4{Jfd5V(D-7D8t{#5N4>>Lq<O2VO2aeyIljqyqaKDwnkw^F9TK8Q4Q2E4E~$!p5U(FRAdhT3&uNX>rP7<no~|#PP(FE*w$Se1WCi"
    "t}Y()gre@Rq&DL(2Zb5<`#2T687@i(&nGeqIOhS3b5-gPmuSrOr%c7qWM%)cS@|VUazZ*$hx=qA^?DI+an;j_al*;T2>fqxU2a0bK)5soAMGS3k1d0V!r`(-dIkRXQGb6EozC<kt#F0&$VXwAJ3YKs"
    "m6i3SM*6}5v(e+}+L!8zg<GvGBgKRB`cAd1N5d{sV;xYWtE~1joRgka)dIa;slF0Ah&iiMTYpifG5GDaBm^%r;Hj0YwU_iZmn5x=Iyp!k&qe2^k<+{6?k`ki9OI0m)<Pt)>BG@US#x_6shjBID(O3|"
    "PDXY!Lu<Hii0)&=kwj`RJebak(vZ+ga)54i7=2qwQ=4A%Bz`@N-JaB8_{tpmJ1m_MW$xiwi#EU42_~gUqzTPYlf>F!vJjQ3V4x%G_vkG=)C|^iSrdeGv7*c0aMM#<`yaS+54BL1D!Wa-_ObR@WTX~r"
    ">jc&}k-fg29A-D@@WHd0P@}Rid6ZH3_#=H(FLvA%^}3ILI?H~ucuL|mU%`ks(XW{v_qD9(beM~&^iXh{mXWKOm_)1w9`2rTIp-d^ev0lCAj-|?yi4IYGNNeLLBlf;JRirjT}u=DH}Fh0R#^iFY2$#C"
    "(l<6?<<0OQmNdrk6p&2xv~480Nn_qKb5gyDM<@t~XTpWM*Vd*J^?g+8Vru4;Y=c*NSxK0ACG3!h3XB1ccgZ_##96iB*UzAL3A;@Wp5CIF7x3@d^gJ5W+LR!^$;fjq$sxr(1}}aUZml6%Omxm@Ex!}5"
    "UNGcacruX`Fd6xo64!NB%EOJLU_=X@X@*zG3%fm(fjGcDxWhWEAU_CkuZ}XFxh|pfl8IrDH>_nA{NRxmdYJw_0u~sE`s{}X(%?r+u)^P|#a-mT7%1*Syw9TAk5Pn#dIEF}qe?<~E*;hJf-wu=b`IbU"
    "9-*?!7(1h8rXI7%1M3G3gFEU`7e{d0Yhdtotl%zM@Ql2#NAE+?*hy$&UUd7Mp<kzhV&WfLa?D0hlmR9B&OY4NKfAHd-Y`ZkFy4s1@gyu`!}W1FqpqH!GxA&csl&k%m)ITzz58*J@9~w1aA{Rwx@L5f"
    "$D{$Z9uwzMmI$Ad`sArP^*IDIj>MlN;n4!1DH^*j&Atc1FqY)vnYygJ4_`@%OeGyprlz6;p;A&m;z!Hji~7M2lkw1{bq;))nZ4|VAxdyeY59VxCxS)Bo8HuEC<?uWksGkbnkd6*R#%2fTL~sQ64Ttw"
    "Rt%?73iZ53?2ExzdEnU-xXzM{yoNquC#+h75vtJH9T%ewtXH__!;G<n_}t)_P%TP6IuL>4Fk@}bO9$%~#=(Tbiv7XxF{1B531ZUgb%!<oLXpc8xg_*?{o$VEoat7QP#c{<{aE-aCFiHo+48HNB>w5;"
    "1vQjUI;e~NSuofUd89v}sWo`?FLr-PqiYv^r5<k`qP&#Vjz<-evw{rl{UkBlM4WrcoItD>z_#aLlRVVUPxyy8M4=sfDTlgOWfiZ8a&p{FJL-ND&NnG+6N_D}p%QBAj~v$$*SUZguIKC+I+twUk<@yD"
    "x_iXz`PIg$#%J9-=`!Yvd-d;6X5J^WskvBk%VdI!n~>w9xVQnVuP50U!!z;m;L%W!F<><_-Y7dUo6d~6$fWCrw~)V_ta&7u&PG1x5Rs>>#4lOUt@AR-#L!M?Y&MA`P7_T5FnnGI6NNcw_77lb1D+%V"
    "l}!R?Jb{}|f|O|>swXIE%&f(!)2iSk4H%!rK2xG^>A=Qgax;(B^d+WlmzV`6u;`2{QN<ZpZ>7K$++zHkEOAX<lxQnebCQ|5u~PxZ31G?f%u-5@P;nNBZ3_?dW=C1+UXtMhO4AKYf?1~#tyI)&PO|a@"
    "ms~(1z;Zvj<?k?J6ZBA7$p-j!H43^IB>qU8U3NMEpABS<u~=h!YU8R5CYte3<cxA9@LrXEoIjLRgiw#E@m{T|I=9!csMaxLeVJLp+N+U?A;cjul{ka7^a3rj`MN;dMuPkPJd+dkSR<Wc4z&i8iRm)f"
    ")6VT}%u8(!8hYSSyMyAI`p{&uo}#B+HH%g=AMtZxWaF8on#_uADtfcZIP;7+7m~xC<z(c9*)JVUgf&*iTSxGeFEzbxmvT6OHDskBF&t)w!BJz)6n5O+%BU4Ir+zY%tVbac%u!KW5!IYh$WuZ7^88`i"
    "Y9gzY{;f~Va5$_d3e{IXkc(ohIU75AL6jpIbvHVcf(YKE%l@S0b&1x;2aVFJ@&bq1h*{dwzh9GqCOh3o5*68iYn%wG1l90*@@Z|(e=Tivf^}aVs~~(3UkZ}BOBxnhg!+i5m2?6OZPD9`#H45Q;^VWM"
    "B4B)zRMA6H3+BkHewl23CA*o><N>(U#-=1WH2TEcKx-#z6xBXO-*a9MiHB-sLN(UwP&zq*m$KqJnu41#_>6EK8LzRVH(Fgr-0ROf@$eb+31{BH?-fK*SAqI0dch1gKg%mqo{k_FcyV6|>%i_8;sS^B"
    "m0OCM1Ns{^-2@kv9QPK1-o)qFjc93pYIT>6#ixk2*5g#<N9`a7iE><cI-!1Jy$RuwlvG0@>Z%*v=3%^(pXev0TUbZ!J%U|+24kh^`&tCtZB3Bc3mlK5FSNjHcaF=d>)_Am?$r~04M*hWw~?TGofb9|"
    "<tJG22#=*h&Ds;Q7GyCM6)+3_yh{!Cr;o^L)hDB=iE|w=Fa(5eHV5IXuB;&!P9c<<^0D&;@ZeYw7eP&)WQPNBuk&D#3NS=9&bk9r#loGXqf?IoAKZ}BUVN@r#gnC?+DhTXTj84e$QP5HT_>X_4<QGa"
    "@gZeQC(|7F8Ob`X!6a#|_ta`0YVC#G4!kPU90y*W%uJRKxZmDn&F%ANSRVZfvk#Tsrh?|9cR5OL+yb<R%Y5cbg947l*Lmo3TFVV>5;7a~*<f_84zluriu3H_mL|{xlARsKmRMFZEn;4y#LYm$C)rCk"
    "*@QkKA+wLvOXM>h5w0RR^oXq0Sen3Ui>mD)hS9;<auj3_9mqB70c*)3Kk93=G`6RVw<i5zeT``%O-XA3I#pUSTKVt}gW$_#R8ARC(}B*gwZ^523X+XdR8<anWNP9T*RtLSSp5Yx8)b#bX%j)ch2jP+"
    ")^i``8UjD=(gG%i8N<$xfRpBEN*r8sJxRm4Y0WFx@(TU>wm`qOUiNrfNEcQ=9!?oTS6x$Psz*nfTwrE0p7#MbI&Cs(2~RoZx(0jhG6QuZ`nn94yjezi%JJwvl%P7;`bdN)!QjVG!x3aMLfTmCJn=zZ"
    "X538#tnCMNm)X+;ls|#?Hh%XSy4KN@^h9T1^!50eVSIH21*6FL?{q-jiDkM#M^INsQ-6!}o$=wVa%g6DFqAxAmY;DPjkG)NrvSCN2(5T7$*H`*WQ*pJ{U)gvvfAq~^MYKuuUb^)%>Ag$ERDinqt6!Z"
    "8O6zO^)^47G%``U(A~LiZH4+_nwjR9e8b-jpgR0G^XK$FC)o?iW*UNi*C~cm;fKg#D*DmG?saX+49^LjQY|><E}pbK%3e*5Qz5yTeKqT7hvM`EPldqRV(Mi^;411Ely3*eOmcl8o%ToawT|B4A$71E"
    "EZTI6Rn1G;L-n|weJ_+Lxmg8ITVQZJ{(LrgXor`00<XOW8F%RrPV?_*F|rn}9;NwA6&a1^YJvMw)VdG3O)K;0(G32&q83;89;3~SogC#{Mtpam5Fw0R0Yon(!uRmv6X?ah=m%+{bIbtw1IPcjd@u*i"
    "3|$J>iB2Q)6~T6xY3y<ph)vI<m1UTxA50Q1RjoPZwk{6LwUN9HV4nQ2ehHI?>PX4amtexysCiX5u`E3QlXljPXv7K$(TQL*C3PKBr^D{|#A8wtxeEBDnkZ&1I)ZTPILAFSZ_E#LSffDJ8?-^;CHK{}"
    "1hT-)*J7q9TxH1tMP+cJ$MLvh-L6`%gZ{D7lUj^RR&&BOUEtkC<lzQ;D66h#7=|V#q0>l3tV9RX)6@hPKZ8!M+_rwyGeq{9Mu6~&`prB*vxmr^bUR9g<N?!bKw>+3sexdqVc?xCammd`vYHvJ_C$C4"
    "(%DTTh8s<5#-1UrGj*>S)Re{Gy$9^o5fqfuIB;M_5PRID12wyub-zADxl4h$PsFPpqsP?Z`0jL8F)5_?;axZLRZ)Zn+5m-lORjdI)hp>A%IE;?hxe*1eKavh?gy6AN-FfoeQ)YeT+TB0)p#-&W+sD?"
    "#ypxyCum}=isHXD9blZb^aM4?T}<takLts^x>7d_@H$)3i_7x2S))JbdN`~f$`_&UC5_1}4!YbN-Q3`6I1W2E&a%3?cb|{;SU8e&Xu<_hJycuJRh`p61J`Bh%58PK>v;5{Yt2DDWnyW4YV8Gmxfg#E"
    "s_}IuoH{_~NgQ@ooa!*_E4KV(O`~Iv4sK?e<mlm6`m#s(=>u@j5nXF_g>fF@x?M)SNB`T!tPSzg_th{h(d>(K<@roCjnwg=X9T<ILAE2n)?C(^kbY&7i02Df9HEQEz1OQeBaMZhHjv4ta!NySG<WC%"
    "Z|F_=$;2mv!!-%Y5(CCf74lLlYLuB4=y{{*0Q$@9{G4k|LdzDxkzL{Z5V>T233R*_VX+M;QyzF|jJPV&4y5%UJ8JTY*Xm*R;J|vyE!n1vaqs!9cDR<0bcyXjLM3?SC!)C$o_Q`?t*2Vvq^CA=a&!nP"
    "l3G%jq9As-#QM)`?;wg!jfkFs`$}7Dv;Yj38k}rJ1BMc<9C)cQrjd*?O;Ofl=-DeB>CH?YUVxopplc=-WT8*J!9^=ndJcYPJTZ+g^EH}Yk!+@+Cm%Sdq~~CRQn12z+)xi4sj=yE+JX&Kl<1ZxG8u_%"
    "E<8YC^VBpmS*WGcW~3R&cwwfLh8qhm8BP@o43QfYlw(h2$YflrRp9*!1Ig|)yyYdbxJ}!`5z**aU!uI<*=I&-v8Q=r3V8mqs)P7<u)$h6ZvBpnEkTcc4U8nveK^w^FjfiqZn~kQmEn(E;PIK24y+xc"
    "mfLv?=?ZY4hkj+gl^TBdgh$Eh-4zmtT8}R$t>n5}J!U>m={)K-(~KcUnb5)%sOB$3qB)NB4t+4*2oJuJnw*cCB$r?1f^lD8UP%r0g1Hmp4ZPAA#=LHc<uOOBxTx_v-22<G`SP2d(1z&zRdD!#u?8{5"
    "8m$PA9U!mI7~^-4v=T<k09U2;WH9aYjn1O?U5K-ZL7lV&U7_Ink<|xQs0T+1x;9cKnDW|J_se;Mio#6An4!H~fhQcR5}i#y>jQOqgL&fXX>d}UN*ag{IL6Pm^1C?+_pYEvj*CBC&U#zvUV7WYp!kd1"
    "g_?ELN@~<*nsoMz00E6;HC`nV3fj*4k^XH4PG|<|UL7ZP2#(vzD0@AT8fF^E<IsbqzN|A_LYK)=V^d3`^i1f1keu?X=act==Jb5g8YWw`a4l#ZkR#rNTG`Vnq=VH(UzzFb`k;5E_K>rvMh1}Um=<tr"
    "8?&FfJxp)cN*~c5pViLR8S9LE45_87wS=}XA2qv%dk%x$5jq*=nTE%^34Z=EwUn7ne%*$uZN)DRVYOBC0eicRx^$5D;I=1qeaPDv{&<R3O*PBRU@&$`qM2Lzi*9qTo|{o7Hr;Mp>Zlq1V<Nh~L05ZD"
    "dRl7{ZN?h*QJXb%8g8W{>XBTonxD|xCuHRw6?_j5nhA&V&J-YTzv2^)G5cwqX?oFF90En_C7Uk9xlCr{pNQ!I6RHuWr%8$XU(T3IajO||sXx%&K0$MC!8irUUmH+hnTBwF3_YVIwXyZxy-Nu8&1%xZ"
    "%MWpOz2LGQaA6@CZtBWIvy-mqM-=azNu_hZW~6S?+{E9l@Oik+`ScNg<C6B#Nt~soi|JMB%%)e}7`Ou@1myI>Q6@v9E=fOq$yvK#${*pDVNx+9k>s(up_em=aZ*^QK7O^crX#PVq`l5XGsDR=P7hC1"
    "4CS=RM==n*P|AYAQ1oym3||A)szPsC9SutAx;|5y=(J*v%eaXwbXcum#>TMV9nS5A8kM1*21^A^t&L?YZvQlnHA<Jk;@f4FHlljAfb39WQUZm`tG|Mid2$DzP+V$gGr8!A&}wdVqIQFDcIDtQ_Z5lj"
    "(uw+AMlaJ&dz#qr^(wsTSJpB_iZge2X^38;x%45;!AMf~3cLJ*f4%~n_@tBRF72(fID?)ra%S}F8(n#95Rw)>xDUJMA`Ug-{4$z>Oy|*0VAt(B4${4rL^noAZSa+rJ~^8e6Q4T?CzQonPj4O*Khj3r"
    "zN@pY)eTk|*szzC-hJ(bC?qi@spO?{jJ~aqJU0D6^LY_d)oP6M`|PP`cH%FW;WifQElq9Kn>py%eXXsz%^p}LmoD+dK__NPTJH^0!i=P|5RGqsqMOakitFG8@)+BcGOgf(g?RTPrkM4SFPo^eV85=D"
    "y(V`&+vp2+njI*4OZ;^Q;{`2wO*l^K4J$p1mq{#N&2nw$c}=fZg+A~Xn5HDS$U^^FjXt80$p)+CF?ltH-Ze`CcW5mo|8=CiIYX}M(!U?jvh)oN`MN-_eoxnU)#_=6nu{<=Rq*nGu4N3PZGp?i%3VBE"
    "MR2kfJxr~eQK!S6@$mCFSmilf?7jjvm};HH*h|o$r?{v;%p|hfTrQeAWa+C_Nt3{wL!`A9#Jwd&^?%b<npHC}?h{724{w$LF$YkZi{5thK$BtcW>#FYSx%ZT@VyPZJ(D+dLVpvjnYfIjvf49RPO-zc"
    "%>NJ1<?^UW$b3t5z7hJ}(m0Tx==aC6vW5828KA5`d&xoXkkY)NR;GZ%AMn~uaN3!f^9S%84fWYcgr=C?CL3K}P7U*n(Sz)&Gzc$FJlk``GVdtZDJ}}$P21=NE1Ktu{%N-BTgk>;f4~@PB%PT-w0bgH"
    "QBw-1Sl>LtnVhDFNvb|wXSFpk>7(1BB<1y2b+tSPne@WcFGQ?r@L8DELbI5eQWRgh6)h?t&rK|I50-rZGTNh#waES?)bj&gWDRIdYyOZk`Wv-0nSE^lBb{KMu2e=`c&ij1rkQ5bZ0x(Vrv=p*Zrs=I"
    "=Hdd{koWzXUn|K8)O8;0J6mg;D)419df*Lk(m}oGNdas6%|f{Emg%WejFC-n^hJ|`o@A`7G%a9^*2b#?HMg~$3h98O-Or3$LJmq|b+dRzv$K*OIMAhFq6NMoA#vYojnK;)jz9gu48u)cG|$L;O*(?{"
    "QW88gF<Icd1TaN3jYBu(zI#3q3J{y_+QK88x7=&lyU0!sb>HuslU^_akFrJ+p+nPA@9ji69o^<0;%3Wo{LC46`Wi8<g(9{_8()E|EoLx1%RD;Zyg2PAIR1AyuAQ33grI|Kangfe>g5uJR&_^h-73mR"
    "Rj!52nn-kZ=-va8jXGa|5_X{v$w~H-NH-it7ma5^VB~_PIc(jEjKsyabw(TDJiXyQ4`-GJ1+|HM5~}t%E8PYr&aoEvhUa-Gb14v?!|jKuo%wM54V>;=l<uT1=cwuOnmXEtCklZJTbWbx7uC~2j?(><"
    "md`{WE~CBGJ~-1!=1<8AujhoNQ|WA7NWauN(7C^sEaY=Ev#f+$edZdD_&92@R<Gzzoo-du-gGi4;kl`F-P=KDY~mCTzmrv~nV115F&)OfsmbB@gv6&ay>V;0>y~(5fw3>K(qwSoHS|lY@fy?0NWM;?"
    "2WMDkF_{8pP!pVC6>vQdK3*a2r-J^Wm#DGzu>C?QWj4^AuQglfc!u#?b(E(M4AGLPbmoXS)?xD;MgQBRmj|Yt9%lCHaAtjcX%>|8Ab%&3Bk21yj-IW(&0MoxW?QvnAI`X;$;rx>5{-B8x25gSpKnB_"
    "Jh@#GxQ95l*$9^UgSn!3h@Mnv7(IC6z;(mi@&{FxM^Azy$26m>=#L{wVXfAOdIA6S80^2-x^$8r@;C<-?iIL-(wENu3te_Nz1I~GwjQm^Ne5NNa~%KD&m>@f*+BhVdffdWww|`dX*|_gvMI#<#FR~_"
    "pwM?8v#!WQl)V{vcRR_AV0=0eoT9_bd22czZ-<En6Lm7@Oj-Tr$pdc7z;9ave!DZB*8+JDOB{jCE{OZNe@o4Ku#Vr<TvA7OGTwdsLYS#2uUP3HaL^)sWD2qGR&ZW#DkBy#CVpm<8qRwIPwk~vHZ#*C"
    "xvO=}5j5=-z9Fus6P{@eN35bI`s-2m9!^-N2tJ^$d)F6?od@>bsA;4SO45dLkCL(cIHp808y9dY@TzJl*(2^;)xemSXmw>Do9JwYz;Ir?W=c(H5}Ghpu-n+6?5T|RuB12Ej9#SoZnCmT1pdD^8PCdE"
    "X7Wr&c?ILoBlr10;Bp=tNWERK(tzxjay;-3^9%6vGZdkP=}W!zH@VbH9rVB<l*g&{l#Ny%GBuoCUw{qb%WHF%%rpTFg^6JTT`lgtJNr#C#;&V>t5?^{Z#e7Uh)qSftUJGjXcE(v{Uw(tc>K($+96^&"
    "oBlPnC!vgC#eypyAnw(!S$K%$dYsjdphgxDkCd#ljg&PltPe2eGhIRy4cu`_KFCUI7ganIwP*xybcgA}K*4M}*-f$z{w@JiU!k7dI~C`%;}+mzBNb7Sh}?jiW=OciGq=EFcXqp$x#Gf+wTakGwA8&4"
    "9!6%DFhgg0*nX%>1&%9@FUqNxthlJ&IqG>R$SNdtto(G>C1oOi7uBcg-tFYp*HpO-*A!$o_r$&G*4ul+bTLs>Mn&qbzFANIoFBh1iB2Le3{l1GLMxl23<c4Sw2aptW=;!gR>7*dS@ZJ1{rE>^k!i1g"
    "a^@ePa56d&4%759g-k4*(Mjqcgig2~kGb#4p2M16n`JnMe(Ws|E@Ko7@r|=a!2Ba{`G3%N-VMByqW~SyJ1Zl+vO_0GX^n}(4IyKv#eGjfA&$rccE^zaDa58VsHm$|aqAnXlTfRUPJy+u2i}+Be!5M3"
    "v}KEqqyJ1qEe{7*ONdHQ;$eeSye*koB|UTt_$sdp$U?Kg6@$_N<w#4{KTEslJ37uCa8qM&=6>#8Z8&za422tGGvX?gwHEPWM|zn34?^7s>o`#BzBblZZqeb_(&5$$ywgFM4BxM3jdST7zT#1S2QgV#"
    "Yg6)G)P2_+_;Nov_ZHeTot!5@8+vI*xv0<ZY-jPQ^Ry>wmr^%tZz{R8tDktIw%SR~)BAK`&c~*J8K*U*kLBKZ6<a<@WqQBCI!PLP%8=0$xY3&CGCMlL>ifX}t?8sMqZ4g(OQ_e%s&Ucr=N46EB?`R$"
    "TL9elHlJbje5RI3uPY@1j?vN|)xC!8qh_zlu8?#R3RiTY`#0t{Pj~vRHCod<QLB*6H=dDJQaNo+l<m0t>Ks*ydVeRQLZ-rD!|1ANqte?Yo|VOXpldItwux@;gUl(~$NHU_a!NUR_DZ-l*Eh_NyCLCL"
    "G93!mhUk5bPUpIv?)?pTPpvm}5bo$Jv6_w!#3nPlSxcxDAvev>E~D{GW;)PTrV_E-K<=K?BkUj#?z;y@X+7BYPqWV)GTqGxyzEB#$3$26lRp$LP0bwc>%*^boH@{tS=M>8Si(?}T>1>BHC?08v89xM"
    "+|SmgH@-#&^MI6SRPcLoJ+zC_X0n~*64SMHG3T_pCIiPcV5$^wcWr3^UiZ?|F9xYiH8(jLf+Oro#n-?+uO$MhsGN(iid!{vK|%{K_#KaR%`_#)qj9gz=yFd{ja^v96S~4YJbHp|F)uD>IUVU0&^Li>"
    "M6tFh-kxepBx=?iE{{&FRb<9VDCQK@Br*NZ7SM5mI$I@`&2m<@T0Ce@q&&nc{%N_drzfLgEU5`=#gWzc-}azxG-!T|OFIp-o~Po4b)|(7uE5AW0`b_*T#eDn#qi8--Js{#%M{tBUGNfv=!V}DzkE{L"
    "3Y8qzdZKoi{4F!xaLm>4F2xu-IkmqC2OI9*RjDn=V`CV-E4<N`j96&IUOh%HcFWX-XZFHD)6u70{Cgc<{4K!5GsJzrQ-m(plG;SXb3_ZHG)dUM-~mR^doKq;TXFa^^*New9Q-UoU$1y;=t8nF4rY0X"
    "M~)5`O!J)5Hy-yBBX?V4nEfz(IglLGG8ar7Yo!&Y-@w8n>OKNb*$!7ef!fR_gJ8R(#2^~{);{3N&|%!odlY&)Yu$nG8f4Oh7`dwNKy?*8rsd2J@)#YQp;IN4o;H`vq&v)nyD3BVJHrCiwFnH*0d%B*"
    "ZPPMql&053Qk#xrs<oNDq`-l>Ec=v<Wa9bzbdxE_SW_~;npn=qyEU`Qpmte_{}%9+i~eV-DT$BROSJaV^JM^O(@{eA?(lV1cifnJM?gk0+z~~*${F<XjMzlln9-~+Bl~F!b2WtF#+#Q^bqp{O%T%X2"
    "j)R#&8pj&J%x6JCLtJ-DlT}Nh)X`06?W^wf+tsl62Na<w{Ie3J+JS=%(Y?gA47+_N_i(H9$S_lHTu>#(T7Vu!*M`~$XEGPYI4r-rC>QtY4^EZXWTf)5<91_FcQv&+J$pZ@J_(hxm{DdkM`si^CC>|P"
    "xDXw6N7O4es?Y?zPe<j>lEwJ^$5I@R(i3gQuMzp5=m6rv-G9j=<K8j9(Y<d3H_#bPO^jN#B>t|ihyVqh>Fm<zQ<Nf!If^eU#7ZZzzwRjFoWN^?JES>&zNFrQxzbaEw_u0<dWRZ42!9+TqB-H9xnS}X"
    "Yp*WV=$uN>ca~%PZ<62Blj@vGk0qL0-S-8~l0WGzN06yejMRtjzXU$C7nv_5-En>yiCR@HN@w&G_cW3<-bD$9qOL8_*H7eq46|keJ-hW56_A<Q9LKQ(!PZ%JnOU=<;-w@t-1R#<^%AdIIF843DL+xQ"
    "$z-dRMo}Gn{f|U*z80fLugs3;!48F~%z-%hMmT`>+JjZ}Wjz%nBh}tZFM;oJ;$ESe#F)=u;dcCf1r4}o7SLZUhj04H&+ffUDC<mp!Ep(}X)<&*8<?C*RN}+!{q+%%EG-Y<?0M|S0@Ep(bFsMhPL{_D"
    "HzlW);EZ>&!MxRinhTAZMukiSf!SDx``(nk(t-1~<9yt!X)ceAB%UdlbHA=aTWpz%3y%rDkCUac%$FM{+J>X*!1u91V;udBe5{9o`+%o##$Ls08-ZQ-?z`<Esv^JV!(%>VRwYyJ-Fr#Jeb+@Pkk*-V"
    "?~{{O@P2yolbJogW92@VYc(bO-9cR5ywAv4=>Db==a}p!J8Lcko4WUHE`%`#$y?@fulaYSu9Cp3H&Ktw)LnhzVnB3KDTpGKp-byZ^%q9jKf!7yaF=#!_MVX1m;qiQIioJfd&>-i=ug_BQY}n$G$1Z)"
    "u$1pEl7J|?T2+k9*M_6F5}N_U#tQ}`z(E0e@T$b-A5iKAOHX-rx$MD*%mQ^q+*dZid|GnaiuJVSku$OrhF^grDT<;EK`}Ro`}qj&>x9q5&0BOv^rDeDsLiUxtphAmgq=3PAr7a`@-kLK=Kcp}&kF_{"
    "qnHIywzPq}5l6rQD;Q%2el-_IEM<>l@um;Ny^1=4Jf~so`0!;)GlEL2!d!J&%~8I#NerS_6CE##pK!IID{)PNo-E)Q_x{gz;=U@iLzYr?xdL~@#e(hX@N5+#lN&r_C4)c1VB<A4D|gqLhY_lP!0zns"
    "XLh@cYI{cP+wyocTu5wsr$TT|X6DX-z9fTrGV{~Dju)S~i;<h*WGEha`-S7GOH1=mYnx&Gn~I9hj}|sI1({=%tTnsI+HU55ZPoOYGAOx;jel+iuGiq^vXT8Z(hXG;O=R8>^VZ&!xc-g0A@rJeu57ZJ"
    ">j{r&2dyuQ%>qw7^4AoNeM;q>qeouB`GvHx^>c_vLQM*7VeT<n3tcDm)iQZuuO8?yU8uJ5)RIf4tIm+U=Bg(h{oZj@H#Z!zo46RwZX%?F`&tT>xdet8O@*J)nmWmo#3~9q{s3D=@OKX*@N8|E#eH9@"
    "+h2FpvoLKH*<#wDA;m2(Uh{+ety!$PWTP_Z`4cXfr~^Sv8*$(FcLA=c1zQ%B4`z618Oa)&Ph-+24V2fK*Bgg^=?WvSMi*a`i7EJ@1M0pm^8&_=WQPN&!jIJKJjtyyspc}e6Py(QWiF?Vr*rN>hgQ;a"
    "p4f~uZKRC%2H5_YDjX$qOnHtdVq)UD8=~I-m~>W6GY19<m5ydS-Q6xZ$<Cuo8ql(gb-bm+t>vwTzjQyH(7hkN8VWGkedngRDW~zAmt>t0sxq^#*7o4Fh{o1mB^j9fs2AwQ>sXmg1U-8n`Ol|2wKP3J"
    "({s+-%^ZEfVLbZ%xbRA-`|dv(tk2>4B0P5$oUNj}$$_h13Obic7)YJ138=>H@KG*x-}!tWU1}gHa2Q`<z3x<6s1^=feF~R5U@s}vIEJVVW95D2gr}0`!q24x2`!0l1fHm>_~D0Y8pEX0HE7CWw6(lm"
    ")Eat8^H?Qim&p&4j)I5pv&-9ZkP1%>7i@D~Homrr{u9>K>oe7f<#oDEx0;qvuY0YAsLxHRbOCEV!MJ<Txae{oXLbQzJb>Ev2OSmJb#pLX4?T6Luv(@tirASmzPr~QWrg+F>}8bSb!1q4ZEGgbAunT3"
    "<;c<yqBDYSqP`W4J&l&N+Klg$^!b0AC!Qfzn9KxsZ8-LW!Nbs>7vlHsFk&n%p+4E@?T9zO0%u+#-s5E@9aeKxX;GlpFO24#BBPacFj%OLB5a3WpGsfjz82p~+h|K3O9dlNz_~Y+>nL<Tcw&TUhMw;9"
    ")U}#PPcvOl!FZ?0OFme?m9El@tg8<7sMLN{PZmuoe%)bh3TdkO%>`8U7tk^cjc9}RZ^qev;Jl@Bjh<@1TDnXR)5~4<_LHHOV^*o_JoDm<+Tl98n?FHi4gA0;ZDzh1n{zL?`7&i-idb@AAJXHjHS@_}"
    "IK51F{9g%h_rO#pzk)wb=K0ym5Mr!3ut@B{y`VK<)zvWGE_$p&^1(U?nj4V!ZSE(7$UKwNx~pI0m9~<f$Xui*1S{dD1uK4nZ-0*G`HWWmC6nc)&etg@=Xm_hiNGsIx5d4F^psWpqUq3{a=6rUf&1M="
    "Pib9m3hN}ZWszre40muzSJ6~g_cp`!?)w50it8iO<BikG9#hH6OlS0w9OdK4l_>2kxrhVriFS^|3w+g0Qk?aDLoeRTTeA%86fya&bo4w|*-KYA^9O2u4V`I1iLLHyUQ?tbEI9=RS&SpBKwX_A-bWa{"
    "DQdNx9&Dt0|GK)~Cy7}Vcs=BhJ~SVw>FoHHgz^Xc*iU;=wF+`A;!+FzHiK8|nOEq+Dyx?Krpw`uD`3a{WR1l5{)coK<21I_((NAbpTE%8Ceu~smDPai+MxZ-9k8*0k*Wsjdj-*1DJ9t%y#-A8h8P@?"
    "TUw6(Xe{1&7PZxnia80-4Am{}d&T9Bo-)zEbv%6K7&QDhQyHEJ!<XD98!yql>9Wx(3{%#j#x|3e->Av-AnqY3Jjq(yz|UTFeM?4-N2W&7T~tI-V{-I5`2>c?)BhcV(f*d4CSKsG)J_mENmIeIBk5NP"
    "g{MV#&T{-g=|smhTN`k6E~}#45Ql0WXO>7^b$g}b_^2$>)|}Mg?CS>@`6Si92u*Ki7Q$h9=&;jMJ0Am|OudXTQ}f*v9G^hx8_^e)FmqUSMZD>4=Hdu?ngifFiDWkAJylIOb<>v^-Ig=jQeB7CNz0n%"
    "(%q_T8lznEv>?Y9!U^UCNr!M6-oSfAs=+*2=+|ONTO9Int%K(-DS2U))*Mlg>P)KfjF;YcAU%kMI-KF02<e9Vj$xwA89I^rFx)=3e=)6;iolf*6OUZPRksAMqv&&TX#(#wQ&ZhLFw3*AqEgTdGM0HD"
    "&xv3zS%eecU>*hTiTQ@NdIwJXT75x5O3>3rKAKW)tl-BH_)XUxyY4UvmHI~Jvf~Q;`w;}TmE=_0KG?o7@!5paS&f$D!hOUb(_LWDdZr&LGD~~YKbOGO?1jNxUt7~8z*A15+LmxsT=KQoy|+)@&wvp*"
    "s)tM=S?t+hzRFtbl&&y~<WJKCcb*bQBAUwl3gh1MWVdeM>w3#}bHa3@<BdaYRz(Z5Q89*YxE+;J5hT0;r3<u?Zf4wJ^3IH*PZ@$+C>H2(%faN!biW)1gW2U3Zty(y8>%VHbeOIbY?K%$SI>OGL5fu#"
    "Y`<d%?x&QWK#$U!a%gH%Tv1Y;j+S*nq1;z3iktf6J3ow{hpaA;L{xuGP!gYdi?sf*GDwvEp$81zl_yNf=^KzzK=Yby`qs42I3UD=lX93J^_w?`wc6yNa&BujuvW^Pv&N$Dc~FwtXw`4(rE|K(s@b)<"
    "r;cf$-%TD(uH&eYsqznN*vG%cIA@>aGC$A<e`l;`>@fqqS4#9^Cf#>)cs`p{(&5I3*Zz)wZ3Blkp+|JU`T*2mBA#syz0X-aM&)F+Hc`P(sO9q@XH4MJX-;t7F>QwbD`bvYiFBddMWuW=!SSZHRZIt%"
    "7gkLX&v5!O_cg{=_=KX=(ihDaQoxMRy7cj%rMDSuWrr{Fp{)0aVRY?os=-Wi-1pTOFTGnQ6Qy67dy%O}_Fki0y~M5OLey?bT$@To#%(ES;fN`EI3%GdrdwIzaWdW$yd7cWmLT{KT+9~6uZVwg-^KSv"
    "(tECn&$^D+sY7LVqfZI9N?0|}`lWdONpS5b<{AyoPl36mRN*Sk=dr-TViO4uoswoIrzvB0smLxp$zzYv!}#*m?AGsAb2;ukXfm01-oz%vq%!m9xhCj+Nu$GXjB8}9SrYg>oa`E<A5BdY!|G+Fm8sTa"
    "+<HOW@?&E1gIDpf6L6+RJL)f1e3M4snS_B?*Nz0<6_^LtzC<SDABLL}y41wcT3VeI<}jH!YcLM*NJutM9zCH&QSKU`Vib=ZWmnh9NfIijD=HifM>!A-|BdG>=A8qY-cjF)sT_mDzKM#spD4EvH`Ooj"
    "-oQGz!F4*EN{?&R)i_o!IA9aAmheW?il#W4o*M2QO^gO>Q@XPJQp5_8IaV#Jqt>MFkC5SdgZXag6ENA6T>9w|kAk~cavE;LsYoeLO3xH(KcAMP>l&@oiOM7V#T)pfF8(%DH)#qmI-m6{llA7I`J{7n"
    "E`4Q8+}A9s56ly($<$(e?>RG4;)V{V8diB`pbe=}hYpg_iiZmw;whtXOgddo%;L~7WYT5U0FN@#8|EG%x2?8TA+%+$OwzpJJ#~-!4m6lWtRH0sTvP&G^svV5aMxwsZjDBP%HsvYSo>&m2Vax`FO%Nn"
    "kUi+>6Ej?Y#}%Z)g_q;8(UOQvq?26wk>0!$jwTa+y|Rv#%P5*x5|{!+sGxj7M<ex>9s-AB<yJ_4Z*yxu9ZXWjo<I~nxbGU1{rH79?t2YopK<SAajzWor(X8Sew@pF?W5n=q5CRp2~7l(R8jZ;7}J}&"
    ">Hr4}H!e>uf%zxmc-(gkx?RU+xMC0r_!s=U4mH~<o5;m%$!!+Eio2<_vieeQ(doLcLC*lWmxxd_a}JHE9k@Gut#-C*=^-5%_zaG7_@i{7Jf?iZA%)<44q68#f#qJ2?n=}z!QewoE26iIcx+`)*|ZJ4"
    "U0?Y95Z>W4j$sbIwiZz@DMzdX)^xmBQZn8Emy^c~=D4k_^1iy)Mt)&8&)Mffd`d-n%nNjUGxRSqP(|lz3yxi_?x)TSq(Vx=!(H6_#ibMse?ya6xilIP?*```r3<aAqv(%!l8M@=_&O~M3gh61e!{sG"
    "pkmVC3f~d`W#Bj$40@AY=J!NH{~m(8I%wbGK-}H;JDxN9t^H_NUiyd9Fi=72b2pJoM1|Fo%wQsnSXG5D-8=RhSQS8hW|VC;(XXhk^4w-sMFQ_Lt1B7JI{l2^e$h8_-5dqai*U9fWb-5lO<=CzGNw{J"
    "Yvh`|Fxf%xHsaC&KhX|+uEis`*IFj9kAdtxKD&8^>l@_WBkz7L1$!<G3;Ye!B#>XsJ39PobTywO2k|R{-yUd1dFfsKZ#}i8f&C%shCSM(c2a<?*1pre@ED_Fl`~`Qw0^fI%4@1e<<al{u6BqMW*d7p"
    "oG|3e7k>ubrFG2jzUKZ6(Xv=QG@a>g53#q~F(rka%S>{LMKzKERs~Z(bZ_*})^mHRU7M~ho_b<jaMC&5ts73Cs7fZkGfy_#?VN)+>jA#&n%tMlWH1s^#8<`n#dl1reCz5j8CBBMcN&|q&JX^+a?<2-"
    "F52gO?d_Rb)!O90WaoAM@{jayiJbj?qMUUm`||2RXODA1yM6ch?^!YIZDxlzi?b-iM7}c_>5!ZF!!@0iGo+c;@!ydX{(N>SkK^p|@3(t;*U8n;$KTuYcWr05^^~=I@E@>uIqjp$L}aqxIvsr<zBdKo"
    "vz-b0$^ASpTWznWc~my5pZ~P;r#)Ze`IhPMkTzC?zby*1(%vUoop=8H_CzV{j}x_9i#pA5L$ypV*&$tEpYqNu-|xOR-p$g--sOAaIby4m+w2Y<r-PzC=~w5DR<Q@0v^ql@Su5@Go@AcCzm<*JC<VXw"
    "b6@q*>fR6;;=iE>?NnjejWKV0Iqekwwkn=*yO0@ZOw=s@E$f_icYc<ZFzIRaSffo--%pW^>{@m?oKGXCw;gKtH8uRloCMytz6NU3!{)bFNo>Ez_q(%6x0zV-!GFunDKVX1;MuYhe`^}m(JuAvs7Y!c"
    "Gx>a>&T-A@WRvxFN_pvw(+0lhV%hP0@9b_K^{2PjMV|0n^zCpaNE0iyv)dY}%k6spXQr&qlrR{wp8cbf&Ro<nz7A5%er<p9HMRdz%Q>K}?3z{vC&U`)t8I_b*H(Nxt2NhL`es=j<*id)e~c*Wx$3>+"
    "?EHMyYT^lX-uoWvU8k-ZyRN;-q5HSDI%P}@?<0R_bH&-~MA$vQH?ea&uUK1F9pp^&Zg$?7c>2}8Y~Rs-`d*9LQO+XM7R@e49aguW`5X9NTaSo&6@12DW~Fo7+3KwIXP5N$x5#9&!tpzue50Isb~1Qj"
    "n|;!E-@fJ>gSTjJt#Ix*Bb~`6mHo*6Z1<AEQqqYPmDaBGWxK9+D*Luc5@&$@r$3)=(3#F}-y3RHyhVI#iFCHQJ0bQ&vyyo1phN4f`}_$^V*9B7uc&+W8Yh-qb=>=fN_aO(Y&*NXR^!<Vow!l8qAa~*"
    "hB*5@-y$b#jL?4e4b#i{Xmxg)xt|;mwabZNebB_3(VN(J-1*&kLyTVgSNhLe$IJkyK-4*V8El=*P9(9cQ(sE?l2TzYjYaqT#8*vnI$!Lh_5wZYnd&^$557O?yTw@}Eu1P&BKx9K8kQ=C4{5HSoUu+0"
    "iO|IUlg=~~;S|+s_8#Y!Om>!pWb(F@p8hLVI;S13rmtN`lgJrQbg66q0)9H`Y17)?X_q$R?EA7ba;Y?M`upSJBz~3c_6Vnjv^Rrv$+sIgjPCYHe@xR}`dO>&1fGtjS43AUi9N&4>BM#hndm64<&@TX"
    "tgVu+u)Myik!R`FikrIM_vi%~?#m|W;Q*gzb4J*WbhcD-R+$7Qg&ouJYGPkrGd}c_v%sjYweB!I{p0Lo_|~!ZXr~UE6z(76A4})f8NcV=71P7B)z`_BUHr};INm5<JA0i~R`NSpojgum=e_2(8{2o~"
    "o3mM~YH`nE@ARlhv)q|(GKV~~&qr@;H?@r(cUH-LXNNr>UtL~T`W^cSjJ-XqgfEe47P&?4NB*r|Cx%^Eez%HBL;opB=X~>zvLo%s=Dm~CerT4;6uXuj@Q=rZPu0)x$xS_D|K{Ab&*^O(LNjo4-9Ozq"
    ">oo9R#<REiK23*vXGDF`y57#FlM~$;Z%W!V;N+7|Ev;Zbz)dIec5|Y9IZSu2H*Bb<0(HL6U)$eUe{)*+!|a6C9y7<DtB0MA{ypet4=1VF=$zI<%yh%f=q>6`@2O?^outkc$zk6yiR>-@CiJg|@HQpn"
    "n^nwyZ(jQM`Nlh0?J`=@>1mghAyL!3@#Vg^vD9>ihDSJ^oxiQM;=V^S%=xUvG?UZOvq^XB`KV`_UmSa$@49`#cgl#<+_w>BXbm$~vVXQm+5_xxSf-)BzQ@+Z{`>x%PHQ@sj#dO7q_JcBxBEUj?Mx~A"
    "p#4Ro*>QBKbye!aMx!K$|DMy(>55A_<Ww|kJqKC+Vdt8?{A*07rISHd$bM(F^U7X>`mg)?&fZE#@iYDZB$MCNlXU)Vc2DrV+4*j-hGVb!KS@Df6ji#^PKvwPjw|U$Z=2Y0-&5OM208Prbtbx$^}m-)"
    "&R5St=e%>mH^-mZ?j0Frf3xC8y03~}a2)%yHP?9*^-kCLw&PjySVf)e(#B~EUY^J)Cymx+-luX<X2DGF@OgLi7pJ)=vC~1`P`TOllH*=&u58r~S?BvIE9??xhZ6(cENJFOHFYjUTWucT^E3O`*>~(M"
    "#N7AogZ)Y7I5nc@um?Ne&2_)e8Ro>c$J;|p4Q--p%y|6tWC?c?I_K;P`dCNm7wO`B)#-Lh=bc`{akcQzw%cill@x6_<^SOLwUATDGo79+hhFw?iaKmR)4EO_`wZB+%P7O;gm0Cmb$0u&YC?H!Hp+be"
    "W&dF(KgwA;@{PZ}|0b;7Kz2DB{1<hCoQCDg`Cl;8HfNdBh<<gp^T4c^SoTPNR_l<&^;gzN{O8Zk=I|j}KC+OM^w023#UU4WjyjzrA?$m{gxkMKcE@Wyl9%SW(@1Wx?}ScadzL?){AhR58cr0uUhTYd"
    "KG_HHc@KSiWU<}C-^!Di-mtR$Ubfo%=uC>!xAk*g+ijc;xUm*;z?aXzgkA2Cf4*HYYURh>4X0l#>XgEXm$lRTM_8H64RmCP%(mw`1N^J47tZ`>`^|DsH@lZp%|0g?Wwbx9RnDJT3*gM!`YY1Y{bP@_"
    "kL!7-y`A!7AuE&fTr<P6bM2STHQ&RiU+u(BdH+3nz2BTv&Nt1@PIK9NJRWm4a$?jyN#%Ss`F$h3WzeXrPH*-2+Bs9{tz$Y5=sp(OBjC(){`z{uS?v2k{N^`jv$Ir+=`{aSM%*dI9QVrDD65qIXus2r"
    "?x%0qetqOS%$|za5A~J3QKJH%l+o78=VZk#eRnq59qpcEqPG9EZ;SI9?|0L_WimUHy~TYE;k*!Mnfrh6)nCw&7fup;y))RkY}<i%F5gAVlSjRmj5wk$cD~5#;`3%R^!s)dt>84WqC1Y{bFNEcP46tQ"
    "r-{coYd$!w<eI&cT1sc1_uING>X>uEDIp2TP%APtLQ*(Oyr1n%&NMmd@8f$f)uXaHW$8br;Rfny8@rkF-fr)d0fiqmfm2SZI8WfnMo|r%xu&jj(l?QAyo_#h=CJ?Ac3Efix0p^ldx)+zIqa*t3Pin>"
    "jJ`yU<CO5E1v97Z(wfKLl}_ZE{lcGL7V1RpFDGopukUyA+E;MOH=ViO#rnz_9hIB@HowgF|E_bQx>*mLvvx{Yt&P8<9CaQ!iTuxqqh-JIO~4IpxBrw|_OIrqWVAox0y?ptKcnv2r<{lWQ@&Sv*`Dc}"
    "Y*+YxA#$1Alw~}A!KD21!93AY&VB#k$TXh)A=~^7^sU{V-szxSRifJ~oXy|wvE!1mJZg}y%lG<`@xGt?;tTbMJ(lvmt+LQJSu*%*f3Kj)qfN1v`HwgY{T-cCCX2mZVp?M~t8a`mIWnWX4SE0hvp;$?"
    "PvjRXu76@wCyDl@t$g?G3SAu4>eH*xY~iEA23XTfYu`;LkEHhXmOXmJ<gxFWOa88AxY-XrciU6p(27nCr!H>vn!i}oLtP9?o||j(7-v`5U&{V0eVifAP=ChAO1_^>Ow&@<nl3WS*)OrQr`^N1L%-Xx"
    "(7=E6kZ-vhm2&>Zp46Vj(#Y!I`_&)iRFq-%SNTC>nATQ=)8CUxnmAeT>`U}9inhWz=ai9I{xXu!UJ%yV9!xFPb1u{ON3(0`U_4Goe*=Fud1S7eBGi6Y{|-AM#N$tEzBzH>jsMlrdB@jye{uYr@AKRw"
    "cI;VIo2pH$w6>^HHH#KiyQNg3R{Aqiqr~2|qSO||rj1dns8u6ks};41$i4UZp3m>3fB45Mx#N4z`JDIr=HBO)mNdF(7Qmn^mN+xCs#~>FU*S9^nW<)^iANY0@QsrfHWBS55kq8`GVTaE9PH?nu#0(@"
    "v50oVY#98wj3KtT4dpqg#9QSb*~{HDf$LBQK8z%+pgLGDpP)&w9UdV!<>sS&RFd5{bdm1`qtkbi)nrP*W}V7s9=wa{BuP$7G?O7pzh#|r-aoS8)n)U&&h2Zy&PCB#&3THZ;Zga}#+l+AX)~}}x^P80"
    "!3)eScvME`cE6I&K;D37UPCv|H`;z~cPm|0mx7#`%NHrT^TN5{^a!?-G`xe7_6g@!l5Rnt{&y{|PV&-QDdoJOnBl#xWV(=}^*0l#1RhbWQXRM^%|n0-ni}YA*HEhN@a(7shl?u{m30o;Rj)IokzbSD"
    "o6O72&d_VpgjeWBJ&7>d=FH_+9HxCRoeFqgQ8E1V@MV?`I`=`7qEok#9a{@)<f^pxSI#ybZ&4}7;R*JV7viPTCTShIBKVyzQ9UnBJ77M3w;@gj{Vc7`BoifdO<7#PY?;i5HHC8ErY(bF<`m6y^Xi7r"
    "Kp0%q^LA1y0(P+Yxf2%RTj@-(*dQ1E&&?wHkM>UpzT%f$3Qe$@>R|#8H#6xR=ac#BQ?<2T$7~W3Q8#okedQjI<|eP!;~AZ_pL<j7ai=Xm@sUljx1|UQnhU<NTHUoA>y(tY(2u@CfOgxz=(t$AY|opf"
    "l7iP%<i9J;M9U%y@O(O<#+6H{`fVOUTPYVZ+-RSRNO~$W@RnS_F4=)_x~)_d$#rbYKp!e=a%4Nj!{t2Pr!KTX%E^~p(KZQY=oV^0m35Dlp%ATGC3;PZyk8tKuc<T7_CnPcjo#7(;|q4jVrACqa+qrH"
    "Z~iE1NiXQS?WX&1k}`A{WuX~#UKZ(QS|!O+2YGma^9P5UtJDouX{f9xSN1s7aZN4jxRZHJns;d`#!(T3`6}`>JfNMrr?b!-_AA-sq`KnqnBXtWwB1g}LwbhhYIOBXy})1iGdNfGO&b2?X}k)Rq#E_o"
    "6J6mflO=Yz%|lQ48NQaYPJ7;hV^ogv@c>*xO^o5H=*P;dVY}6^lAQkPR@D)&k6n|Phsp<XMb?;_ILtq&--h!qsE_Nk!D)akrU*sZ<?4a+=r$fxQ<Ra_I&qzFgG!q!@-Vm!<&aEIsjWIwGp?=sucr5e"
    "8&fU0D6x`Ei)=GZn`!74^r=0B(P%o(-;hXmWsK5FBUXL;7j(sDlZATAa+<A`j<m7fE$L!@)9qQ9F8PMq7Ir25m?aVswBGhcRo)}%bkaoYuIkR!u!DDVTT_ZUXvbFOh8)iaDMogK><BtfFR>k6_$7^#"
    "X(+C2+}=yaRy5_TSfB~^tIc7CN-E#cdF}z$4F3mzP#oq+ZCqDt+)WGUu&u?D)dsi8TJMFuOqHp>^hal&j7z2s71h))K))*eCCMqu!Of_lbe9BKLqWSBSPNaWrZ@QvEx|sFaqGj{do&AwQVQkd&R8UK"
    "F<c+z5-E)5<OMIt72T50<Q84V{S2d%d`_}pKDVJll%&1<0)w%Smf|I?@>ZEnZgzTX+fZ}0mHaZE%TaMDrH<H$x6>ALnG4B9^RBd{4pPy)2`0)zIpHkhGa0FB8u8S{rno<%Blc_d7sWOzZlX*cywcP3"
    "QL61mz0?`LmY?VdQt3H{=$UM@FKCq3a{$8Z7L-H|o`N!%=QR%w*9>^iT$Y=fFE^C@s)(axH^8Q;XS9%LJVQ^@7_DT9Zjn&;kmlYp&WBBu9UZBe()AYS46b57Usn@-sb<`a%5VfnXbpNfgYjBcP$e@H"
    "(R798NfIiWMD4I2l;a~XLUVmFHAE9C$!Y2?qtVh-QiE$v?cnL{w7@wmz(cH1=j?;IdY?gSF^h~0C1VcBP0EmeWjNKq3+?+mda_5AIcsCPR_r{zWimhWJBBR3why6ON%!Mw9OQj^VtHjHE#_mWBOW#3"
    ">|9%)OJn;Fb<+%cY<EyU8)w6)rOsbvx~=}ck%m%5+@munsJwfbGCxbx2E(|#o-DjXIjTEyuT<qv^i%^F&+llT458(iL6fz^o~Zx#r6~2N_v}`05KW|h_zNFWTjlx9^fgUKwg0ZK(U?2aTJ+W1dRzRu"
    "dsk3R&hN!*Jx*|II<L9fPt&1?GV;61?*F53?>MGVq@1JowXg5u2mEL*=(*;^Ks}R{dWH|xhNqfO=p*_QN4S){k{kHmT*6FE?iYN-bVn!tS^G5`tw2}4B9A3rC-q0o+`@EJ0<=Z<RSorGO>^hC-trOI"
    "r)N+|pW8>YTHZyJ-peUH`ETf;R_7swQzIH_?z0KalP?+d?Ngpc?c7war+VXB)4@B93Z^x_aXR5~j?uiC7oa<RWY2R^Usj_vv_EpHGVLgH#P>nA&_E*1bqhFyxwCIt!EUc3QTfd!=O~rtg0h3JYlr@g"
    "+|GF^p$R_CpW${6KEO8PnqhL<9(J?R#E_xB#9&NlaW4tG>=w<pxjaIu@WYT}T;4ZJ2BMlXMn-0IGUUHQuVfY2c6X<kQnorJBSa<yI+<y<GVSE?rVjqLev?an*9qxspPKwqQPyy-z%ky9R3}zX+po!-"
    "Y!0dsZjkx(w>nQY^yLS>E}UY^%2D~2{l2P7$RlWmQl@aMCfIs29$yA0poAn*58fe>azIL$22@R^<1@aPJ|cLC9@utNLiR|FKo(Qj9+c&#zC3b@(OkM`-k~U-?j5&zG0e9}t$e&8dW5X{Y;!6(O%_AZ"
    "e27Lm6TA^<5y(xMe^s8Q)SW>4><c^7{(x|`k#Mz^_asWbGb8z^GEs^WSX!_sYT#QgD-muRHJ4=l$xX<>FBES*)5Bgg?VU|ZfQzUx6_9=0TdEK^&NrJU=cp4h%6p*OV25+fZt>Priakv%f@ge9NiadK"
    "J2z2Uw?nIczrdGXZztW1vgf!e_t(vS&U`H2N;Pb<yD~pHjONx)by1!MQ%@csg=MEL#nU<SukX!JKsxHYZKi8pcHEYVs4mPOV77^uk#MQ57vat|YvquXKs;V(B92CF^OJJQR($T(kqW$vUO9~d)v(LS"
    "Z<>08Wwx!#%dyASRFYdJbsSe-BGxcY(mW1FejBIcP+tG<UdB=rq29AY)ATt;>v<lxqx4i}Q-Yd8dtT3V=yUYv5Z!m`0-?WU`OcgE<`74FZ@gB#o<;>bYnA>mW1UON5Zg2b&zN44>@*jjrb{>Hpjo1I"
    "o1~OhOe#~F46?N(0za!UHb4a$Zr`_+C;=B}k&;e*+as{q9V9Q@1sMZ)lm&0cInHKpI9V`Ji6@zUvbS(mt?z*8WPi6Sl!=e%#Qu!#&Lm2-iEe4SLw%H9M$ifQh|Ay^J=C21k>;=;du5oZhP!BuLYmU2"
    ")NjK$Qc2;Q^ENNkJ#>tZIkB2?37P~qbKML%t-N(jH)EWh+83q@_By?T4a|3H=$p6^?V_J@oejAsU7hJpN2TomZJ-aZfSWnJoOF53-2<Q7BXkjm)OVL+8`46SQwtlR`=GO#h)CU#+0`kt=^l&2T>8lr"
    "P!j0M?VYiKOE_;kN^?x7;SwVIOsDksgMUyr^EUh(Yfp2O%tJ?sVe4&GX79@-ox=W4ylcu_SLrWb&0sIz-!$K5H5V`zD=?b#^B8)^dqSmf9A}jbikpAA3YU{Bs2V)0%-##*sSc0O<h9-hriyLvjn@s+"
    "gG<|axFDa=J9f9J&DorX^i{CAnQU%x1C9(F=186QpKS~(p&^}RAD?#rr<7ORSZQiTAq82zxWIMI(Gu<;-3x{PdnNkI%-7P<4~_W?`w?g8JoYhVD0kL%fpq^Mvy)fb;p%KnXfeLQ092+t>d6(&9~>+3"
    "fiX%{KP#zDSMr-fCzPeD`Qp)3Jj~*y+S6U>nR(Al2}=uHhM%76Oa^r?q&sg*d4En@S9aLYU?B6#(e6N+&p!N$u3mgFS*w1G@*zQra8YI5scvQeYnz4M=K_36*`zxz$}WzwR-S0j+(BJwZ(L^~u5e3A"
    "#45UFBK(EqrE*47-J?a&iOS<~`qiMA53!UFpqSQbqR!bo?Rdw|kYAne@Rc;+42ndWcF{g+X9G0XOVzDZK=;cl<Tts!r&2@bKD+buU!a%t^Ib93sT7ZuyYw{=;9RDoOruA<k=D>>Sc^)&80qY#8&8fS"
    "MExg4eSEz3uA?)Q#O<V(TM;3=PC9rMXfVD*!(bMk<7IHT^ijgt;xyvD-WEH@OAWp5taKviUp_$Fl{T*^*YD6d$&QaraV3$__O?z^DBZ(-+gW#3l=+^b^=GarFXdHs-^@pFKk$XO)z()3edz5~M>&aQ"
    "$Vrv7AMT?>u)D8FMg`Nw=gJwBl%iPaCEFS~jQfdQZ+dEPoKk8jC-vy67%0=w*E+%P=&7&Kbc}Xd1!J%q>w?88NoRDhGl7e_t<55yz|~DD8EgtFF)u`Z+K;KWGol&Z`y6LWD|t<$HuzY*COh)UF!~;^"
    "%nEF@IcdMr$W^RWmW-p9Zq=|Ifj3;0n%a{zfnRW8d`X4W=f-0gt<W^QZ_bn68<y+lD`Lj`uHsLmbGW^$`(dni!FHiz{_9>-C9*q+u-^;YQ0<8Xdq`)wq$d6l?-pXY9X*$(@`Qe%o+#j+#!$PCpHY9i"
    "jJu-MfA146WU@(1)K<%hkv?*kUh;H1lPY*g%6TQ+E*v7)(VD+kUs$EjYh=*%Eu(kTWKJq8H<g2E%lXt{?n++m>yf<GuHaJC7rprh40NX2v1SS{)s#!6>pUO3C@=2GRqmhp4Gi)Z%Ht`|bIPk5j+KqU"
    "iAuad<;CHg%1zyYk`*0jh7^4>L0vGLQw7hITJrD??TO#j2r6+}$QgICSK5}x0i1b09%tW3ppKW~jtgl(ElgKR^g7E$JD7`l|D!c_7OgkOEaYG?$+W{0w~910g_Iq-Nk`q<y>xy^mZ2FYqOtntP}?3C"
    "Y!7)wOKk#;MY!pT=iYVY%35~4QtC;W;S8Z(IAxaTqkCyaQY(Cl@2I94T?22AG?MQAd}d|{%w0q5GiOnc52=YvrAeX7Ll^Td6xQsC(6jqPdQw;QwNH?&9291Z?rmVJlF*I7VBC4#@acDEmbZ+{n8L_m"
    "edY=OD>3wqeIj@8Ed&i{oMREHeV9jX*d8X9^GhSjt<)+MVbYv(N~I5!cK6%XvejGTYiIAtb53@<%V*rl{l^=m6Z|=Mz+;Z2iS|_HtE+ZBucHQXQBAtAw6%Y791?=XeD%|}*&a>>o`F;|hQ`xIah2^m"
    "axSdn33i^7Y->{tzrk!&LuaYwlr!~oPn^QnCd{5w=ALD1QIe8%A9<uR@<4yCIo5f3^xr;zHJYTqTS)F{0#&3NO159i@<9CSfOWl%p&h(RbkixW31?B%{2E-WN!(9UtsTvjv%!0G*;{2hx(CqFp0VBd"
    "oGBfAi7-AbV((Ml(A9w@&P?3k3fiHTQ@kniHr<lKZc99rBAUegyfpPH4!J>@?|n$icw%ePN=(BehB=^YdDM%dBAS(d7$1h40uqDi_7TG5s@#@5!Nazp*-WwCZiL&bA>YtLTVL|KM~x^4<yO`RrMo&8"
    "t(0nNd7pSI?PwgQ^xzd~6&xuE+&DPSHx#*pj#FPJbuiAz5T%*Y5@JT6>eE~lZNmf1WzonT!V$F5Ya;Bchn3D((odag5QgD8<wD`S$Y=w9Fk5hu-Kj3RlP*&p-GCJ`3i3;JrRPfDD`kWB%phMF#ds~9"
    "p@AMY(brqD%6PTMC(3%ic#kz%`^prIqiJ4tUq{<V7TOfL9N571Grv6{G=<J_3nv@)m|Zl$9F%0uttrZtg56FCRrj`VJb^yeyr`vKnp+w86*Z?})K=}Lx%)HiAvOom8w)5NHFRFy=(An>G$AxZ{n^7V"
    "wZ9xlcUSR133V<}Ih2xyIN)VSn%(O3wLkC~Zy`oVH=V|P!E7>>H~FTRdO9~DAu(pTx^8WHLVxp2>S0c*9S4G&oL(4amq~AvONsXgn#*t8LNc$sIL<UuwmoJ(LkC+DGt6rQWub89H!H|gIpY+O(_Rgm"
    "VxqO$gJ?)#?u&l>xqqg8^k@R!^{%}c5!S*i%()|2GrexcQm=59Mp^p%i%~<X9z_+sH*yhc{GYlV1KWH-NeMZE`rhBRpBL-pO5Y_>lsC}E{Z&diO?+9EUk8|hrn+SDP4WtP@8eb=#@@xJVWT8NPIBhA"
    "Tveo8_O{m>osh(**yGnq^l$Mv`;_XNK2jLS*kZ?^mHWyUqZOZtc~XwrnqLDmoO1MBb6}vaxCys)O$HSY%Y|E^<H<+ow33w3g3sxWpA(4pH=%ElgsyUl``H5iFSrfCY@?j$AZ{RNc482EQH*S)`dH|E"
    "h6t~ST6YWd<Rih8yvOXrIZBnuvcX?3^f!v+V=_|?ASW-C67(Xt!Yya}V1`bBAj~Gn1Z8U%(KJ>f%w{=hm+LlIXLpF_G{Fgh?T4w}bh|fD!0F-)H@ls1igXKMbf6~E5leN<2D*v$GRmLMA96uHt5bT?"
    "uCrzMQ#-<2qwaT${;|onLGWX$EpvUNo$S<1`8UJF`Rds;vlMM<B^A{v9Y|xHL^DTDVXCv$tIx-s*Jx*F@m>_k2s$HhA~1s|qB;*%mpX+~b|cTlhtgi6e3jk(be{)ve%ym=jyQ4NX!_HefLWSb+i4@E"
    "1$I+UsYV~65go((beqQ6aIC@ul;_pxj}(e?3Yr)4u0KKj;i5ZQw(}+1P5D{-m?lb`oxy)|&g|1e7X(@bPuP1(OeZ-S4u8NO%VlM^%&UZ#v2WR<^b1YnsW{A^(PjCN3=)*`V(^4&xE)}4j>*AM_>&Is"
    "C`xcPnYm5_8IbYR4&u}5fn_+HSIR8B#7&d=4&&3BoKq+YJut+}ZI9p*ZIBFFf`gdvwA8IPQmJDbEl@X}hFjhh^~ZDa9ILpUX^W4kyl$Y~lFBYkQDf?Z-fH$=s#SNAR8;roa$lUW?XaI#tBJkFd*~tO"
    "@e#r)mAj+8T3y=z0m6U1=l")


# ================================================================ live part: real quotes in, page data out
import base64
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
import zlib

START = "2026-12-27T22:00"                                           # server day of Monday 28 Dec 2026 (17:00 New York on Sunday)
RUNS, RUN_MINUTE = tuple(range(23)), 7                               # UTC hours of the scheduled runs, Monday to Friday
UA = {"User-Agent": "paper-trader/1.0"}
LIGHTER = {"WTIUSD": 145, "BTCUSD": 1}                               # oil and Bitcoin come from the Lighter exchange: their numbers there
FUNDING = {"XAUUSD": 92, "XAGUSD": 93, **LIGHTER}                    # the real hourly funding of all four comes from there too
LATER = {"WTIUSD": (OIL, 2000), "BTCUSD": (BTC, 2)}                  # markets that were added later: their older candles, in parts of a dollar
NEWS = {"WTIUSD": "Oil (WTI) joins: gold's rule, oil's own daily trend, half the risk of a gold trade.",
        "XAUUSD.S": "Slow gold joins: breakout of the last 20 trading days, the S/L follows the price, risk 1.5%.",
        "WTIUSD.Q": "Quiet oil joins: breakout after a calm, narrow phase, T/P 3 times the risk, risk 1.5%.",
        "BTCUSD.S": "Slow Bitcoin joins: the rule of slow gold on Bitcoin, risk 1.5%."}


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


def half(sym, price):
    """Half a spread in dollars, more than Lighter's real one: 1 cent on oil, 0.01% on Bitcoin."""
    return .01 if sym == "WTIUSD" else round(price * 1e-4, 2)


def exchange(path, key):
    """One answer of Lighter's public server, with a little patience."""
    why = ""
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request("https://mainnet.zklighter.elliot.ai/api/v1/" + path, headers=UA), timeout=20) as r:
                return json.load(r)[key]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as err:
            why = f"{type(err).__name__} {err}"
            time.sleep(2 + 3 * k)
    raise TimeoutError("Lighter did not answer: " + why)


def rates(first, last, ask=None):
    """Lighter's real funding: {market: {hour: dollars that a buyer pays the seller at the top of it, for each ounce, barrel or coin}}.
    A market that does not answer is left out; its hours are booked at a later update."""
    out = {}
    for s, n in FUNDING.items() if first <= last else ():
        f = {}
        try:
            for a in range(first, last + 1, 400):
                b = min(a + 399, last)
                for x in (ask or exchange)(f"fundings?market_id={n}&resolution=1h&start_timestamp={a * 3600}&end_timestamp={b * 3600 + 3599}&count_back={b - a + 1}", "fundings") or ():      # to the end of the last hour, or it is left out
                    if first <= x["timestamp"] // 3600 <= last and x["timestamp"] % 3600 == 0:
                        f[x["timestamp"] // 3600] = float(x["value"]) * (1 if x["direction"] == "long" else -1)
        except (OSError, KeyError, TypeError, ValueError) as err:
            print("FEED: no funding of", s, str(err)[:100])
            continue
        if f:
            out[s] = f
    return out


def lighter(sym, first, last):
    """Oil or Bitcoin as it trades on Lighter: {hour: minute rows}. The candles hold the last price, so half a spread is put on both sides.
    The quotes of an oil futures contract would jump by up to 4% once a month, when the contract changes; Lighter's do not."""
    out = {}
    for h in range(first, last + 1, 8):
        a, b = h * 3600, min(h + 8, last + 1) * 3600
        for x in exchange(f"candles?market_id={LIGHTER[sym]}&resolution=1m&start_timestamp={a}&end_timestamp={b - 1}&count_back={(b - a) // 60}", "c") or ():
            t, p = x["t"] // 60000, [float(x[k]) for k in "ohlc"]
            if a <= t * 60 < b and p[2] > 0:
                w = half(sym, p[3])
                out.setdefault(t // 60, []).append([t % 60, *(round(v - w, 4) for v in p), *(round(v + w, 4) for v in p)])
    return out


def ticks(feed, sym, hr):
    """Every quote of one hour as minute rows (minute, bid open high low close, ask open high low close) and the second of the last quote."""
    if sym in LIGHTER:
        rows = lighter(sym, hr, hr).get(hr)
        return (rows, rows[-1][0] * 60 + 59) if rows else None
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
    if sym in LIGHTER:
        return lighter(sym, day * 24, day * 24 + 23) or None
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


def collect(first, now, wait=True, fetch=ticks, whole=minutes, keep=None, names=None, upto=None, away=()):
    """Read every finished hour from `first` on, in order. It stops at the first hour that is not complete yet, so none is ever
    skipped by mistake. Returns {hour: {symbol: rows}}, the last settled hour and a status: ok, late or down."""
    feed, new, last, seen, done, i, empty = Feed(), {}, upto or now // 3600 - 1, first - 1, {}, 0, False
    names, gone = names or list(SPEC), set()
    main = [s for s in names if s not in LIGHTER] or names           # these decide whether the market is closed
    if keep and os.path.exists(keep):                                # hours read by an earlier try of the same run
        for line in open(keep):
            s, h, x = json.loads(line)
            done[s, h] = x

    def ask(f, s, x, end):
        """Oil and Bitcoin come from another place. If that does not answer, everything waits for it, but only once and not longer than six hours."""
        if s not in gone:
            try:
                return f(feed, s, x)
            except TimeoutError as err:
                if s in main:
                    raise
                print("FEED:", s, str(err)[:120])
                gone.add(s)
        if s not in away and now - end < 6 * 3600:
            raise TimeoutError(f"waiting for {s}")
        return None

    def read(s, h):
        if (s, h) not in done:
            x = ask(fetch, s, h, (h + 1) * 3600)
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
                got = {s: ask(whole, s, day, (day + 1) * 86400) for s in names}
                if all(got[s] for s in names if s not in gone) or (not any(got[s] for s in main) and day < now // 86400 - 1):
                    for q in same:
                        x = {s: got[s][q] for s in names if got[s] and q in got[s]}
                        if x:
                            new[q] = x
                    seen, i, empty = same[-1], i + len(same), not any(got[s] for s in main)
                    continue
            while True:
                x = {s: read(s, h) for s in names}
                if all(v and v[1] >= 3300 for s, v in x.items() if s not in gone and (v or s not in away)) or now - (h + 1) * 3600 > 5400:
                    break                                            # complete, or an early close or a holiday
                if empty and not any(x[s] for s in main):
                    return new, seen, "ok"                           # the hour before was empty too: the market is closed
                if not wait or time.time() + 45 > feed.end:
                    return new, seen, "late"
                time.sleep(40)
            got = {s: v[0] for s, v in x.items() if v}
            if got:
                new[h] = got
            seen, i, empty = h, i + 1, not any(s in got for s in main)
    except TimeoutError as err:
        print("FEED:", stamp(hours[i]), str(err)[:120])
        return new, seen, "down"
    return new, seen, "ok"


def older(sym):
    """Hourly candles that travel packed inside this file: {hour: (open, high, low, close, spread)}."""
    text, unit = LATER[sym]
    raw = zlib.decompress(base64.b85decode(text))
    n, hr, c = struct.unpack(">III", raw[:12])
    out = {}
    for dh, o, up, down, body in zip(*[struct.unpack_from(f">{n}{k}", raw, 12 + n * p) for k, p in (("B", 0), ("h", 1), ("H", 3), ("H", 5), ("h", 7))]):
        hr, o = hr + dh, c + o
        c = o + body
        out[hr] = tuple(round(v / unit, 4) for v in (o, max(o, c) + up, min(o, c) - down, c)) + (round(2 * half(sym, c / unit), 4),)
    return out


def join(tape, last, known, now, keep, **kw):
    """Markets that were added later. Their older candles come with this file; the hours that are missing since then, because the market is
    new here or because its source was silent, are read now. A new market joins only when it is complete. Returns the hours read."""
    got = {}
    for s in [s for s in LATER if s in SPEC]:
        rows = {h: v for h, v in older(s).items() if h <= last}
        have = rows.keys() | {h for h in tape if s in tape[h]}
        first = max(min(have), last - 240) if s in known else min(have)
        gap = [h for h in range(first, last + 1) if trading_hour(h) and h not in have]
        if gap:
            new, _, status = collect(gap[0], now, wait=False, keep=keep, names=[s], upto=last, **kw)
            if status != "ok" and s not in known:
                print(f"LATER: {s} joins as soon as its last {len(gap)} hours can be read")
                del SPEC[s]
                for k in [k for k in RULE if of(k) == s]:
                    del RULE[k]
                continue
            for h in gap:
                if new.get(h, {}).get(s):
                    got[h], rows[h] = new[h], candle(new[h][s])
        for h, v in rows.items():
            tape.setdefault(h, {}).setdefault(s, v)
    return got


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
KEYS = ("balance", "day_start", "session", "halted", "halts", "ticket", "on", "told", "paid")


def restore(tape, account, history):
    """Candles are rebuilt from the price record; money, trades and orders come from what was saved."""
    e = Account(start=hour_of(START))
    for hr in sorted(tape):
        e.advance(hr, act=False)
        for s, c in e.c.items():
            if of(s) in tape[hr]:
                c.add(hr, *tape[hr][of(s)])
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
            if s in e.c:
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
    d = SPEC[of(q["symbol"])]["digits"]
    out = dict(ticket=q["ticket"], strategy=title(q), symbol=of(q["symbol"]), type="buy" if q["side"] > 0 else "sell", volume=q["lots"],
               time=stamp_min(q["opened"]), open=q["entry"], sl=q["stop"], tp=q["target"], commission=round(q["fee"], 2), swap=round(q["swap"], 2),
               risk=round(q["risk"], 2))
    if q.get("half"):
        out["half"] = stamp_min(q["half"])
    if "closed" in q:
        out.update(closed=stamp_min(q["closed"]), close=round(q["exit"], d), reason=q["why"], profit=round(q["gross"], 2), net=round(q["net"], 2),
                   R=round(q["R"], 2))
    return out


def way_of(trend):
    return "up" if trend > 0 else "down" if trend < 0 else "flat"


def levels(e, s, now):
    """Where the next order of a strategy waits, or would wait."""
    c, r, o, x, side = e.c[s], RULE[s], e.orders.get(s), SPEC[of(s)], e.trend(s)
    d, out = x["digits"], []
    if s in e.pos or not c.atr.value:
        return out
    if r.get("kind"):
        live = bool(o and o["until"] >= now // 60)
        z = o if live else c.setup(c.last, side)
        line = dict(key=s, symbol=of(s), strategy=r["name"], active=live)
        if not z:
            return [dict(line, type=None, level=None)]
        gap = abs(z["level"] - z["stop"])
        return [dict(line, type="buy" if z["side"] > 0 else "sell", level=round(z["level"], d), adx=None, volume=o["lots"] if live else None, sl=round(z["stop"], d),
                     tp=o["target"] if live else None if r["kind"] == "slow" else round(z["level"] + z["side"] * r["reward"] * gap, d), risk_001=round(gap * x["oz"] * STEP, 2))]
    for way, crash in ((side, False), (-1, True))[:1 + (e.on and not r.get("own"))]:
        if not way or len(c.high) < r["n"]:
            continue
        level = max(c.high) if way > 0 else min(c.low)
        live = bool(o and o["until"] >= now // 60 and bool(o.get("trail")) == crash)
        gap = r["stop"] * c.atr.value
        out.append(dict(key=s, symbol=s, strategy=title(dict(symbol=s, trail=crash)), type="buy" if way > 0 else "sell", level=round(o["level"] if live else level, d),
                        active=live, adx=round(c.adx.value, 1), volume=o["lots"] if live else None, sl=o["stop"] if live else round(level - way * gap, d),
                        tp=o["target"] if live else None if crash else round(level + way * REWARD * gap, d), risk_001=round(gap * x["oz"] * STEP, 2)))
    return out


def documents(e, tape, now, status, hourly):
    hours, last = sorted(tape), max(tape)
    quotes, chart, watch = {}, {}, []
    for s in SPEC:
        mine = [k for k in e.c if of(k) == s]
        c, d = e.c[mine[0]], SPEC[s]["digits"]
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
        for k in mine:
            watch += levels(e, k, now)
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
                                day_result=round(equity - base, 2), halted=e.halted and begun, trend=way_of(gold.trend),
                                ema20=round(gold.fast.value, 2), ema50=round(gold.slow.value, 2),
                                own={s: dict(trend=way_of(c.trend), ema20=round(c.fast.value, 2), ema50=round(c.slow.value, 2)) for s, c in e.c.items() if RULE[s].get("own") and not RULE[s].get("kind")}),
                   quotes=quotes, watch=watch, since={s: r["since"] for s, r in RULE.items() if r.get("since")},
                   crash=dict(on=e.on, need=FALLING, stay=STAY, part=PART, day=stamp(day * 24 + 22) if day else None, now=e.breadth.get(day)),
                   positions=[dict(row(p), price=round(e.c[s].bid if p["side"] > 0 else e.c[s].ask, SPEC[of(s)]["digits"]),
                                   profit=round(e.floating(p) - p["swap"], 2)) for s, p in e.pos.items()],
                   state=dict({k: getattr(e, k) for k in KEYS if k != "paid" or e.fund is not None}, pos=e.pos, orders=e.orders, last={s: [c.bid, c.ask] for s, c in e.c.items()},
                              breadth={d: e.breadth[d] for d in sorted(e.breadth)[-20:]}),
                   seed={s: c.dump() for s, c in e.c.items()})
    history = dict(trades=[row(q) for q in e.deals], deals=e.deals, stats=dict(figures(e.deals, e.curve, e.begin), caps=e.halts),
                   journal=[dict(h=h, t=stamp(h), x=x) for h, x in e.log if h >= e.start][-250:],
                   equity=pack([(h, round(v, 2)) for h, v in e.curve]))
    return account, history, chart


def real_funding(e, fund, upto):
    """The account began with a yearly rate for buyers. Now every trade since its first day gets Lighter's real funding instead, up to this hour."""
    if not all(max(fund.get(m, {0: 0})) >= upto for m in FUNDING):
        return False                                                 # Lighter does not answer now: the next update does it
    dawn = min((h for h in range(upto - 100, upto + 1) if session_of(h) == e.session and trading_hour(h)), default=upto)      # first hour of the present day
    cost = lambda q, end: -q["side"] * q["oz"] * sum(v for h, v in fund[of(q["symbol"])].items() if q["opened"] < h * 60 <= end)
    for d in e.deals:
        was, d["swap"] = d["swap"], e.money(cost(d, d["closed"]))
        d["net"] += d["swap"] - was
        d["R"] = d["net"] / (d["oz"] * d["risk_oz"])
        e.balance += d["swap"] - was
        e.day_start += cost(d, min(dawn * 60, d["closed"])) - was
    for p in e.pos.values():
        was, p["swap"] = p["swap"], cost(p, upto * 60)
        e.day_start += cost(p, dawn * 60) - was
    e.paid = {m: upto for m in FUNDING}
    e.say(upto + 1, "Real funding joins: every open trade pays or gets Lighter's hourly funding, for gold, silver, oil and Bitcoin. It is counted for all trades since the first day.")
    return True


def tell(kind, q):
    """One line for the phone, under 200 characters."""
    if kind == "cap":
        return f"Paper account: daily loss limit hit, all trades closed. Down about ${q['loss']:.0f} today, no new entry until the next day."
    if kind == "switch":
        return ("Crash switch ON: metals and stock markets fall together. The paper account may sell gold and silver now, although the daily trend is still up."
                if q["on"] else "Crash switch OFF: the paper account is back to its normal rules.")
    s, side, added = of(q["symbol"]), "BUY" if q["side"] > 0 else "SELL", RULE[q["symbol"]].get("kind")
    d, name = SPEC[s]["digits"], f"{title(q)}: " if added else ""
    if kind == "open":
        goal = f"T/P {q['target']:.{d}f}" if q["target"] else "the S/L follows the price" if added else "trailing stop (crash sell)"
        return f"Paper trade opened: {name}{s} {side} {q['lots']:g} lot @ {q['entry']:.{d}f}, S/L {q['stop']:.{d}f}, {goal}, risk ${q['risk']:.0f}"
    if kind == "half":
        return f"Paper trade halfway to its T/P: {s} {side} {q['lots']:g} lot. S/L moved to the entry price {q['entry']:.{d}f}, so it can hardly lose any more."
    return f"Paper trade closed: {name}{s} {side} {q['lots']:g} lot, {q['entry']:.{d}f} → {q['exit']:.{d}f}, {q['net']:+.2f} USD ({q['why']})"


def advance_account(tape, account, history, now, hourly, wait=True, keep=None, others=closes, fund=rates, **kw):
    """One run: read the new hours, trade them, return the documents, the new hours and the lines for the phone."""
    if account and max(tape) != account["last"]:
        raise ValueError("the price record is not complete")
    filled = join(tape, max(tape), account.get("quotes", {}), now, keep, **kw)
    e = restore(tape, account if account.get("state") else {}, history)
    for s, text in NEWS.items():
        if account.get("state") and s in RULE and s not in account["seed" if "seed" in account else "quotes"]:
            e.say(max(tape) + 1, text)
    first = max(max(tape), account.get("seen", 0)) + 1
    away = [s for s in LIGHTER if s in SPEC and s not in tape[max(tape)]]   # already missing in the last hour: no more waiting for it
    new, seen, status = collect(first, now, wait=wait, keep=keep, away=away, **kw)
    past, last = account.get("state") and "paid" not in account["state"], max(tape)
    if not past:
        e.paid = {m: e.paid.get(m, last) for m in FUNDING}
    real = fund(hour_of(START) if past else min(e.paid.values()) + 1, now // 3600)
    if not past or real_funding(e, real, last):
        e.funding(real)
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
    return a, h, c, new, push, filled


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
    a, h, c, new, push, filled = advance_account(tape, account, history, now, True, keep=path("hours.tmp"), **kw)
    if os.path.exists(path("hours.tmp")):
        os.remove(path("hours.tmp"))
    if not again and not new and a["seen"] == account.get("seen") and a["status"] == account.get("status") and "seed" in account and not filled and a["seed"].keys() == account["seed"].keys() and a["state"].keys() == account["state"].keys():
        print("Nothing new, nothing written.")
        return
    with open(path("tape.csv"), "w" if again == "all" else "a", newline="") as f:
        for hr in sorted(h for h in tape if h > stored) if again == "all" else sorted([*filled, *new]):
            for s in filled[hr] if hr in filled and again != "all" else tape[hr]:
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
    a, h, c, new, push, filled = advance_account(tape, account, history, now, False, keep=os.path.join(out, "hours.tmp"), **kw)
    joined = filled or a["seed"].keys() != account.get("seed", {}).keys() or a["state"].keys() != account.get("state", {}).keys()
    write = dict(account=a, history=h, chart=c) if new or again or joined or not account.get("state") else dict(account=a)
    for month in sorted({stamp(x)[:7] for x in [*new, *filled]} | {n[5:] for n in docs if again == "all" and n.startswith("tape-")}):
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
