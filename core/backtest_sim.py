"""Pending-order grid simulator — v2.3.1 (fixed indentation)."""
from typing import List, Dict


class SimGridEngine:
    def __init__(self, config: dict, pip: float = 0.0001):
        self.config = config
        self.pip = pip
        self.pending: List[Dict] = []
        self.positions: List[Dict] = []
        self.last_bias = 0

    def _count_pending(self, side: str) -> int:
        return sum(1 for o in self.pending if o["type"] == side)

    def _cancel_all_pending(self):
        self.pending = []

    def _cancel_side(self, side: str):
        self.pending = [o for o in self.pending if o["type"] != side]

    def net_lots(self) -> float:
        buys = sum(p["volume"] for p in self.positions if p["type"] == "buy")
        sells = sum(p["volume"] for p in self.positions if p["type"] == "sell")
        return buys - sells

    def basket_pnl(self, close: float, contract: float = 100000.0) -> float:
        pnl = 0.0
        for p in self.positions:
            if p["type"] == "buy":
                pnl += (close - p["entry"]) * p["volume"] * contract
            else:
                pnl += (p["entry"] - close) * p["volume"] * contract
        return pnl

    def check_fills(self, high: float, low: float) -> int:
        still_pending = []
        fills = 0
        for o in self.pending:
            if o["type"] == "buy" and high >= o["price"]:
                self.positions.append({"type": "buy", "entry": o["price"], "volume": o["volume"]})
                fills += 1
            elif o["type"] == "sell" and low <= o["price"]:
                self.positions.append({"type": "sell", "entry": o["price"], "volume": o["volume"]})
                fills += 1
            else:
                still_pending.append(o)
        self.pending = still_pending
        return fills

    def get_bias(self, mf: dict) -> int:
        ema = float(mf.get("EMA_Fast_Diff", 0.0))
        if ema > 0.10:
            return 1
        if ema < -0.10:
            return -1
        return 0

    def maintain(self, bias: int, price: float):
        net = self.net_lots()
        if abs(net) > 1e-9:
            bias = 1 if net > 0 else -1
        if bias == 0:
            return
        if self.last_bias != 0 and self.last_bias != bias:
            self._cancel_all_pending()
        self.last_bias = bias

        max_per_side = int(self.config.get("grid_levels_per_side", 5))
        step = float(self.config.get("grid_step_pips", 1.5)) * self.pip
        lot = float(self.config["lot_size"])

        side = "buy" if bias > 0 else "sell"
        # Cancel opposite-side pending (one-way grid)
        self.pending = [o for o in self.pending if o["type"] == side]

        current = self._count_pending(side)
        deficit = max_per_side - current
        if deficit <= 0:
            return
        for i in range(deficit):
            if side == "buy":
                p = price + step * (i + 1)
            else:
                p = price - step * (i + 1)
            self.pending.append({"type": side, "price": p, "volume": lot})

    def close_all(self, price: float, contract: float = 100000.0) -> float:
        realized = self.basket_pnl(price, contract)
        self.positions = []
        self._cancel_all_pending()
        self.last_bias = 0
        return realized

    def equalize(self, price: float):
        net = self.net_lots()
        if abs(net) < 1e-9:
            return
        side = "sell" if net > 0 else "buy"
        self.positions.append({"type": side, "entry": price, "volume": abs(net)})
        self._cancel_all_pending()
        self.last_bias = 0