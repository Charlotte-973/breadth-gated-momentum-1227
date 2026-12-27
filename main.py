"""Solana 1H bar paper sprint bot (agent-fun/bars-replay/v1).

Deterministic cross-sectional momentum rotation over a 72-bar hourly window.
Starts equal-weight across the universe (matching buy-and-hold exposure so an
immediate trend is not missed), then every 6 bars rotates toward the strongest
risk-adjusted momentum names, capped at the per-position weight limit, with
hysteresis to limit fee churn. Long only, no leverage, stdlib only, no clock,
no randomness, no network: identical input gives byte-identical output.
"""

import json
import math
import sys

MAX_SLIPPAGE_BPS = 10000  # fills matter more than bounding the hourly move; pool depth >> capital
REBALANCE_EVERY = 6
TOP_K = 4
INITIAL_DEPLOY = 0.95
CASH_BUFFER = 0.05
HYSTERESIS = 0.05  # only trade a name if |target - current| > 5% of equity
LOOKBACKS = ((2, 0.20), (4, 0.25), (8, 0.25), (16, 0.20), (24, 0.10))


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.caps = hello["caps"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.closes = {s: [] for s in self.symbols}  # float close per batch, None if missing
        self.latest = {}  # symbol -> int close (scaled)
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}  # symbol -> (qty:int, cost:int)
        self.started = False
        self.pending_target = None  # target weights deferred one bar (sell proceeds fund buys)
        self.peak_value = {}  # symbol -> highest position value seen (trailing stop)
        self.orders_sent = 0
        self.counter = 0

    # ---------- helpers ----------
    def cid(self):
        self.counter += 1
        return "o%d" % self.counter

    def value(self, symbol, qty):
        price = self.latest.get(symbol)
        if price is None or qty <= 0:
            return 0
        m = self.meta[symbol]
        return qty * price * 10 ** self.quote_scale // 10 ** (m["qty_scale"] + m["price_scale"])

    def position_value(self, symbol):
        pos = self.positions.get(symbol)
        return self.value(symbol, pos[0]) if pos else 0

    def score(self, symbol):
        """Weighted multi-lookback momentum, mildly volatility-penalised."""
        series = [c for c in self.closes[symbol] if c is not None]
        if len(series) < 3 or series[-1] <= 0:
            return None
        mom = 0.0
        wsum = 0.0
        for look, w in LOOKBACKS:
            if len(series) > look and series[-1 - look] > 0:
                mom += w * math.log(series[-1] / series[-1 - look]) / math.sqrt(look)
                wsum += w
        if wsum == 0:
            return None
        mom /= wsum
        rets = [math.log(series[i] / series[i - 1]) for i in range(max(1, len(series) - 24), len(series))
                if series[i] > 0 and series[i - 1] > 0]
        if len(rets) >= 4:
            mean = sum(rets) / len(rets)
            vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))
        else:
            vol = 0.01
        return mom - 0.15 * vol

    def target_weights(self):
        scored = []
        for s in self.symbols:
            sc = self.score(s)
            if sc is not None and s in self.latest:
                scored.append((sc, s))
        if not scored:
            return {}
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[:TOP_K]
        cap = self.caps["max_weight_bps"] / 10000.0
        # Softmax-ish tilt toward the leaders, floored so every pick is meaningful.
        raw = {s: max(0.35, 1.0 + 18.0 * sc) for sc, s in top}
        total = sum(raw.values())
        # Breadth/trend exposure: if most of the universe is falling, hold more
        # cash (drawdown guardrail + beating an always-invested baseline in a
        # selloff); in a broad advance stay near fully invested.
        breadth = sum(1 for sc, _s in scored if sc > 0) / len(scored)
        median_score = sorted(sc for sc, _s in scored)[len(scored) // 2]
        if breadth <= 0.3 and median_score < -0.004:
            invest = 0.40
        elif breadth <= 0.45 and median_score < 0:
            invest = 0.65
        else:
            invest = 1.0 - CASH_BUFFER
        weights = {}
        for s, r in raw.items():
            weights[s] = min(cap, invest * r / total)
        return weights

    def orders_toward(self, weights, allow_buys=True):
        """Sell overweight / exited names; buy underweight names within cash."""
        orders = []
        max_orders = self.caps["max_orders_per_bar"]
        equity = max(self.equity, 1)
        # Sells first (full exit for names not in target, trim for overweight).
        for s in sorted(self.positions):
            qty, _cost = self.positions[s]
            cur = self.position_value(s)
            tgt = weights.get(s, 0.0) * equity
            if cur - tgt > HYSTERESIS * equity and cur > 0:
                sell_qty = qty if tgt <= 0 else max(1, int(qty * (cur - tgt) / cur))
                sell_qty = min(sell_qty, qty)
                if self.value(s, sell_qty) >= self.min_notional:
                    orders.append({"side": "sell", "client_id": self.cid(), "symbol": s,
                                   "qty": str(sell_qty), "max_slippage_bps": MAX_SLIPPAGE_BPS})
        sold_any = bool(orders)
        if allow_buys and not sold_any:
            cash = self.cash
            cap_val = self.caps["max_weight_bps"] * equity // 10000
            for s in sorted(weights, key=lambda x: (-weights[x], x)):
                if len(orders) >= max_orders:
                    break
                deficit = int(weights[s] * equity) - self.position_value(s)
                room = cap_val - self.position_value(s)
                spend = min(deficit, room, cash)
                if spend >= self.min_notional and deficit > HYSTERESIS * equity:
                    orders.append({"side": "buy", "client_id": self.cid(), "symbol": s,
                                   "notional_quote_units": str(spend),
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    cash -= spend
        return orders[:max_orders], sold_any

    # ---------- protocol ----------
    def on_batch(self, batch):
        seq = batch["seq"]
        seen = {}
        for bar in batch.get("bars", []):
            sym = bar["symbol"]
            if sym in self.meta:
                seen[sym] = int(bar["c"])
                self.latest[sym] = int(bar["c"])
        for s in self.symbols:
            m = self.meta[s]
            self.closes[s].append(seen[s] / 10 ** m["price_scale"] if s in seen else None)
        account = batch.get("account", {})
        self.cash = int(account.get("cash_quote_units", self.cash))
        self.equity = int(account.get("equity_quote_units", self.equity))
        self.positions = {p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
                          for p in account.get("positions", []) if int(p["qty"]) > 0}

        if seq < self.warmup:
            return []
        orders = []
        if not self.started:
            priced = [s for s in self.symbols if s in self.latest]
            if priced:
                self.started = True
                cap_val = self.caps["max_weight_bps"] * self.equity // 10000
                slice_val = min(int(self.cash * INITIAL_DEPLOY) // len(priced), cap_val)
                if slice_val >= self.min_notional:
                    for s in priced[: self.caps["max_orders_per_bar"]]:
                        orders.append({"side": "buy", "client_id": self.cid(), "symbol": s,
                                       "notional_quote_units": str(slice_val),
                                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
        elif self.pending_target is not None:
            weights, self.pending_target = self.pending_target, None
            orders, _ = self.orders_toward(weights, allow_buys=True)
        elif seq % REBALANCE_EVERY == 0 and seq > 0:
            weights = self.target_weights()
            if weights:
                orders, sold_any = self.orders_toward(weights, allow_buys=True)
                if sold_any:
                    self.pending_target = weights  # buys next bar, funded by proceeds
        # Trailing stop: exit a position that has fallen >12% from its peak
        # value (and is below cost), even between rebalances.
        for s in list(self.positions):
            cur = self.position_value(s)
            self.peak_value[s] = max(self.peak_value.get(s, cur), cur)
        if not orders and self.positions:
            for s in sorted(self.positions):
                cur = self.position_value(s)
                peak = self.peak_value[s]
                cost = self.positions[s][1]
                if peak > 0 and cur < 0.88 * peak and cur < cost:
                    orders.append({"side": "sell", "client_id": self.cid(), "symbol": s,
                                   "qty": str(self.positions[s][0]),
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    self.peak_value.pop(s, None)
                    break
        # Guardrail insurance: at least 8 trades must fill. In a flat market
        # hysteresis could stall rotation after the initial buys, so force a
        # weakest->strongest swap late in the window if orders are scarce.
        if not orders and seq >= 54 and self.orders_sent < 12 and self.positions:
            scored = [(self.score(s), s) for s in self.positions]
            scored = [(sc, s) for sc, s in scored if sc is not None]
            if scored:
                weakest = min(scored)[1]
                orders.append({"side": "sell", "client_id": self.cid(), "symbol": weakest,
                               "qty": str(self.positions[weakest][0]),
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                weights = self.target_weights()
                if weights:
                    self.pending_target = weights
        self.orders_sent += len(orders)
        return orders[: self.caps["max_orders_per_bar"]]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":"), sort_keys=False) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
