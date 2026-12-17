"""Polar Night SOL Hourly Sprint bot.

Regime-blend cross-sectional rotation over the seven hourly Solana bars.

Idea, in one paragraph: in a broad advance (most symbols up over the last
day) short-horizon momentum is the signal worth paying fees for; in a broad
decline the same hourly bars mean-revert, and yesterday's biggest losers are
tomorrow's bounce candidates. So the score blends a 12-bar momentum z-score
and a 24-bar mean-reversion z-score, with the weights sliding by market
breadth (the share of symbols positive over 24 bars). The top three names
are held at 75% total exposure, inverse-volatility weighted, capped at the
25% per-symbol limit, and rebalanced every 12 bars. Before 24 bars of
history exist only a 25% probe is risked, so an opening trend is not missed
entirely and an opening slide is not bought in full.

Execution notes: orders decided on one bar fill at the next bar's open, and
a sell's proceeds never fund a buy in the same reply, so a rotation is sent
in two steps -- sells on the rebalance bar, buys on the following bar --
which keeps buys inside the cash actually on hand. Everything is
deterministic: no clock, no environment, no randomness.
"""

import json
import math
import statistics
import sys

TOP_N = 3
EXPOSURE = 0.75
PROBE_EXPOSURE = 0.25
REBALANCE_EVERY = 12
MAX_WEIGHT = 0.25
MIN_TRADE_FRAC = 0.005
SLIPPAGE_BPS = 400


def zscores(values):
    """Cross-sectional z-scores of a {symbol: float} dict."""
    vals = list(values.values())
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    if sd <= 0:
        return {s: 0.0 for s in values}
    return {s: (v - mean) / sd for s, v in values.items()}


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.closes = {s: [] for s in self.symbols}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.scored = 0
        self.pending_target = None
        self.orders_sent = 0
        self.next_id = 1

    # -- account helpers -------------------------------------------------
    def value(self, symbol, qty):
        """Quote-unit value of qty at the latest close."""
        hist = self.closes[symbol]
        if not hist or qty <= 0:
            return 0
        meta = self.meta[symbol]
        return qty * hist[-1] * 10 ** self.quote_scale // 10 ** (
            meta["qty_scale"] + meta["price_scale"]
        )

    def held_value(self, symbol):
        pos = self.positions.get(symbol)
        return self.value(symbol, pos[0]) if pos else 0

    def order_id(self):
        cid = "o%d" % self.next_id
        self.next_id += 1
        return cid

    # -- signal ----------------------------------------------------------
    def target_weights(self):
        """Desired {symbol: weight} from the regime-blend score."""
        depth = min(len(self.closes[s]) for s in self.symbols)
        if depth <= 4:
            return {s: 0.0 for s in self.symbols}
        lb_day = min(24, depth - 1)
        lb_half = min(12, depth - 1)
        ret_day = {
            s: self.closes[s][-1] / self.closes[s][-1 - lb_day] - 1.0
            for s in self.symbols
        }
        breadth = sum(1 for v in ret_day.values() if v > 0) / len(self.symbols)
        momentum = zscores(
            {
                s: self.closes[s][-1] / self.closes[s][-1 - lb_half] - 1.0
                for s in self.symbols
            }
        )
        reversion = zscores({s: -ret_day[s] for s in self.symbols})
        w_mom = 0.3 + 1.4 * breadth
        w_rev = 1.7 - 1.4 * breadth
        score = {
            s: w_mom * momentum[s] + w_rev * reversion[s] for s in self.symbols
        }
        # Hysteresis: an incumbent keeps its seat unless a challenger beats
        # it clearly. Rotation fees (10 bps + slippage, each way) are the
        # silent PnL leak in hourly bars; churn on a near-tie never pays.
        for s in self.positions:
            if s in score:
                score[s] += 0.12
        ranked = sorted(self.symbols, key=lambda s: (-score[s], s))
        chosen = ranked[:TOP_N]
        exposure = EXPOSURE if depth > 24 else PROBE_EXPOSURE
        inv_vol = {}
        for s in chosen:
            window = self.closes[s][-25:]
            rets = [
                math.log(window[i] / window[i - 1]) for i in range(1, len(window))
            ]
            vol = statistics.pstdev(rets) if len(rets) > 1 else 0.01
            inv_vol[s] = 1.0 / max(vol, 0.002)
        total = sum(inv_vol.values())
        weights = {s: 0.0 for s in self.symbols}
        for s in chosen:
            weights[s] = min(MAX_WEIGHT, exposure * inv_vol[s] / total)
        return weights

    # -- order construction ----------------------------------------------
    def sell_orders(self, target):
        orders = []
        for s in self.symbols:
            pos = self.positions.get(s)
            if not pos:
                continue
            held = self.held_value(s)
            want = target[s] * self.equity
            excess = held - want
            if held > 0 and excess > MIN_TRADE_FRAC * self.equity:
                qty = pos[0] if want <= 0 else int(pos[0] * excess / held)
                if qty > 0:
                    orders.append(
                        {
                            "side": "sell",
                            "client_id": self.order_id(),
                            "symbol": s,
                            "qty": str(qty),
                            "max_slippage_bps": SLIPPAGE_BPS,
                        }
                    )
        return orders

    def buy_orders(self, target):
        orders = []
        budget = int(self.cash * 0.98)
        for s in sorted(self.symbols, key=lambda x: -target[x]):
            want = target[s] * self.equity
            deficit = want - self.held_value(s)
            room = MAX_WEIGHT * self.equity - self.held_value(s)
            spend = int(min(deficit, room, budget))
            if deficit > MIN_TRADE_FRAC * self.equity and spend >= 1_000_000:
                orders.append(
                    {
                        "side": "buy",
                        "client_id": self.order_id(),
                        "symbol": s,
                        "notional_quote_units": str(spend),
                        "max_slippage_bps": SLIPPAGE_BPS,
                    }
                )
                budget -= spend
        return orders

    # -- protocol ---------------------------------------------------------
    def on_batch(self, batch):
        for bar in batch["bars"]:
            if bar["symbol"] in self.closes:
                self.closes[bar["symbol"]].append(int(bar["c"]))
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"]
        }
        if batch["seq"] < self.warmup:
            return []
        self.scored += 1
        orders = []
        if self.pending_target is not None:
            orders = self.buy_orders(self.pending_target)
            self.pending_target = None
        else:
            depth = min(len(self.closes[s]) for s in self.symbols)
            first = 1 if depth > 24 else 6
            due = self.scored >= first and (self.scored - first) % REBALANCE_EVERY == 0
            # Guardrail insurance: never drift toward the 8-trade minimum.
            if self.scored >= 54 and self.orders_sent < 10:
                due = True
            if due:
                target = self.target_weights()
                orders = self.sell_orders(target)
                if orders:
                    self.pending_target = target
                else:
                    orders = self.buy_orders(target)
        self.orders_sent += len(orders)
        return orders[:16]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
