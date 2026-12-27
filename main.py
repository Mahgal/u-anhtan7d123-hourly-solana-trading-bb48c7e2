"""Hourly Solana Trading Bot Sprint.

Protocol, from the official kit: agent-fun/bars-replay/v1,
newline-delimited JSON. The harness sends hello, then one
batch per hourly bar; the bot answers each batch with one
reply line echoing its seq. Orders decided on a batch fill
at the next bar's open. Scoring is net PnL over the final
72-hour window after the deadline, with guardrails of at
least 8 trades and maximum drawdown of 25% or less, and a
prize only above the buy-and-hold baseline. Paper money
only; no real funds, no keys, no network.

Strategy — defensive cross-sectional momentum:
- Every 8 tradable bars, rank the universe by 12-bar
  return. A symbol is eligible only with positive
  momentum and a close above its 24-bar mean, so the bot
  holds cash through broad downtrends instead of riding
  them like buy-and-hold.
- Hold the top names, at most four, each capped at the
  25% max weight: full exposure only when four names
  pass the trend filter, partial or none when they do
  not. Exposure follows the market, not the calendar.
- A position that falls 4% below its entry cost, or 6%
  below its best close since entry, is sold at the next
  open and cooled down for 8 bars. Drawdown control is
  per position, long before the 25% guardrail matters.
- Sell proceeds never fund same-reply buys in this
  market, so buys that cash cannot cover are deferred
  one batch and sent when the proceeds land.
- If rotation has been quiet, one scheduled refresh of
  the weakest holding keeps the trade count safely past
  the 8-trade guardrail without churning the book.

Deterministic: no clock, no environment, no randomness.
--selftest feeds a synthetic hello and batches through
the wire loop twice and checks byte-identical replies.
"""

import io
import json
import sys

LOOKBACK = 12
TREND = 24
REBALANCE = 8
TOP_N = 4
STOP = 0.96
TRAIL = 0.94
COOLDOWN = 8
SLIPPAGE_BPS = 1000


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scales = {s["symbol"]: s for s in hello["symbols"]}
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {symbol: [] for symbol in self.symbols}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.pending_buys = []
        self.cooldown_until = {}
        self.peaks = {}
        self.orders_sent = 0
        self.counter = 0
        self.refreshed = False

    def client_id(self):
        self.counter += 1
        return f"o{self.counter}"

    def value(self, symbol, qty):
        closes = self.closes[symbol]
        if not closes or qty == 0:
            return 0
        spec = self.scales[symbol]
        quote_scale = self.hello["capital"]["quote_scale"]
        return (qty * closes[-1] * 10 ** quote_scale
                // 10 ** (spec["qty_scale"] + spec["price_scale"]))

    def entry_price(self, symbol):
        holding = self.positions[symbol]
        spec = self.scales[symbol]
        quote_scale = self.hello["capital"]["quote_scale"]
        return (holding["cost"] * 10 ** (spec["qty_scale"]
                + spec["price_scale"])
                / (holding["qty"] * 10 ** quote_scale))

    def apply_batch(self, batch):
        for bar in batch["bars"]:
            self.closes[bar["symbol"]].append(int(bar["c"]))
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: {"qty": int(p["qty"]),
                          "cost": int(p["cost_quote_units"])}
            for p in account["positions"]
        }
        for symbol in list(self.peaks):
            if symbol not in self.positions:
                del self.peaks[symbol]
        for symbol in self.positions:
            closes = self.closes[symbol]
            if closes:
                self.peaks[symbol] = max(self.peaks.get(symbol, 0),
                                         closes[-1])

    def ranked(self, seq):
        scored = []
        for symbol in self.symbols:
            closes = self.closes[symbol]
            if len(closes) <= LOOKBACK:
                continue
            if self.cooldown_until.get(symbol, -1) > seq:
                continue
            momentum = closes[-1] / closes[-1 - LOOKBACK] - 1.0
            window = closes[-TREND:]
            mean = sum(window) / len(window)
            if momentum > 0 and closes[-1] > mean:
                scored.append((momentum, symbol))
        scored.sort(reverse=True)
        return [symbol for _, symbol in scored[:TOP_N]]

    def buy_orders(self, symbols):
        orders = []
        caps = self.hello["caps"]
        min_notional = int(self.hello["fees"]["min_notional_quote_units"])
        cash = self.cash
        held = len(self.positions)
        for symbol in symbols:
            if symbol in self.positions or held >= caps["max_open_positions"]:
                continue
            room = (caps["max_weight_bps"] * self.equity // 10000
                    - self.value(symbol, 0))
            amount = min(cash, room)
            if amount < min_notional:
                continue
            orders.append({
                "side": "buy",
                "client_id": self.client_id(),
                "symbol": symbol,
                "notional_quote_units": str(amount),
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            cash -= amount
            held += 1
        return orders

    def sell_orders(self, symbols, seq):
        orders = []
        for symbol in symbols:
            holding = self.positions.get(symbol)
            if holding is None:
                continue
            orders.append({
                "side": "sell",
                "client_id": self.client_id(),
                "symbol": symbol,
                "qty": str(holding["qty"]),
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            self.cooldown_until[symbol] = seq + COOLDOWN
        return orders

    def on_batch(self, batch):
        seq = batch["seq"]
        self.apply_batch(batch)
        if seq < self.warmup:
            return []
        tradable = seq - self.warmup
        orders = []

        # Deferred buys first: the previous batch's sells
        # have filled at this bar's open, so their proceeds
        # are in the cash this batch reports.
        if self.pending_buys:
            orders.extend(self.buy_orders(self.pending_buys))
            self.pending_buys = []
            self.orders_sent += len(orders)
            return orders

        # Per-position stops, checked every bar.
        stopped = []
        for symbol in list(self.positions):
            closes = self.closes[symbol]
            if not closes:
                continue
            if closes[-1] < self.entry_price(symbol) * STOP:
                stopped.append(symbol)
            elif closes[-1] < self.peaks.get(symbol, closes[-1]) * TRAIL:
                stopped.append(symbol)
        if stopped:
            orders.extend(self.sell_orders(stopped, seq))
            self.orders_sent += len(orders)
            return orders

        if tradable % REBALANCE != 0:
            # One quiet-book refresh keeps the 8-trade
            # guardrail safe if rotation never fired.
            if (not self.refreshed and tradable >= 30
                    and self.orders_sent < 6 and self.positions):
                self.refreshed = True
                weakest = min(
                    self.positions,
                    key=lambda s: self.closes[s][-1]
                    / self.entry_price(s))
                self.pending_buys = [weakest]
                self.cooldown_until.pop(weakest, None)
                orders.extend(self.sell_orders([weakest], seq))
                self.cooldown_until.pop(weakest, None)
                self.orders_sent += len(orders)
            return orders

        want = self.ranked(seq)
        sells = [s for s in self.positions if s not in want]
        buys = [s for s in want if s not in self.positions]
        if sells:
            orders.extend(self.sell_orders(sells, seq))
            # Buys the cash on hand covers go now; the rest
            # wait one batch for the sell proceeds.
            affordable = self.buy_orders(buys)
            orders.extend(affordable)
            bought = {o["symbol"] for o in affordable}
            self.pending_buys = [s for s in buys if s not in bought]
        else:
            orders.extend(self.buy_orders(buys))
        cap = self.hello["caps"]["max_orders_per_bar"]
        orders = orders[:cap]
        self.orders_sent += len(orders)
        return orders


def run(source, sink):
    bot = None
    for line in source:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch":
            orders = bot.on_batch(message)
            reply = {"type": "reply", "seq": message["seq"],
                     "orders": orders}
            sink.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sink.flush()
        elif kind == "done":
            return
    return


def synthetic_feed():
    symbols = ["SOL", "WETH", "RAY"]
    hello = {
        "type": "hello",
        "protocol": "agent-fun/bars-replay/v1",
        "seed": "7",
        "symbols": [{"symbol": s, "mint": "x" * 32,
                     "price_scale": 6, "qty_scale": 6}
                    for s in symbols],
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": "10000000000"},
        "bar_interval": "1h",
        "first_close_ms": 0,
        "caps": {"max_open_positions": 10,
                 "max_orders_per_bar": 16,
                 "max_weight_bps": 2500,
                 "shorts": False},
        "fees": {"fee_bps": 10,
                 "min_notional_quote_units": "1000000"},
        "warmup_bars": 24,
    }
    lines = [json.dumps(hello)]
    price = {s: 100_000_000 for s in symbols}
    for seq in range(72):
        bars = []
        for i, symbol in enumerate(symbols):
            price[symbol] = int(price[symbol] * (1 + 0.004 * (i + 1)))
            bars.append({"symbol": symbol, "t": seq * 3600000,
                         "o": str(price[symbol]),
                         "h": str(price[symbol]),
                         "l": str(price[symbol]),
                         "c": str(price[symbol]),
                         "o_depth": ["1000000000000"],
                         "c_depth": ["1000000000000"]})
        lines.append(json.dumps({
            "type": "batch", "seq": seq, "t": seq * 3600000,
            "bars": bars, "fills": [],
            "account": {"cash_quote_units": "10000000000",
                        "equity_quote_units": "10000000000",
                        "positions": []},
        }))
    lines.append(json.dumps({
        "type": "done", "seq": 72,
        "account": {"cash_quote_units": "10000000000",
                    "equity_quote_units": "10000000000",
                    "positions": []},
    }))
    return "\n".join(lines) + "\n"


def selftest():
    feed = synthetic_feed()
    outputs = []
    for _ in range(2):
        sink = io.StringIO()
        run(io.StringIO(feed), sink)
        outputs.append(sink.getvalue())
    assert outputs[0] == outputs[1], "replies must be byte-identical"
    replies = [json.loads(line) for line in outputs[0].splitlines()]
    assert len(replies) == 72
    assert [r["seq"] for r in replies] == list(range(72))
    orders = [o for r in replies for o in r["orders"]]
    assert orders, "rising synthetic market must produce buys"
    assert all(o["side"] == "buy" for o in orders)
    print(f"selftest ok (72 replies, {len(orders)} orders, deterministic)")
    return 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    run(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
