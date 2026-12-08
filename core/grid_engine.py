"""Pending-stop grid engine — v2.3.1 (reverted from v2.4)."""
import time
import MetaTrader5 as mt5
from loguru import logger
from config.settings import MAGIC


class GridEngine:
    def __init__(self, ticker: str, config: dict, filling_market: int):
        self.ticker = ticker
        self.config = config
        self.filling_market = filling_market
        self.last_bias: int = 0
        self.last_refill_ts: float = 0.0
        self.refill_interval: float = 5.0

    def _pip_size(self) -> float:
        si = mt5.symbol_info(self.ticker)
        if si is None:
            return 0.0001
        return si.point * (10 if si.digits in (3, 5) else 1)

    def _count_pending(self) -> dict:
        orders = mt5.orders_get(symbol=self.ticker) or []
        buys = sells = 0
        for o in orders:
            if o.magic != MAGIC:
                continue
            if o.type == mt5.ORDER_TYPE_BUY_STOP:
                buys += 1
            elif o.type == mt5.ORDER_TYPE_SELL_STOP:
                sells += 1
        return {"buy_stops": buys, "sell_stops": sells}

    def _cancel_all_pending(self):
        orders = mt5.orders_get(symbol=self.ticker) or []
        for o in orders:
            if o.magic != MAGIC:
                continue
            if o.type in (mt5.ORDER_TYPE_BUY_STOP, mt5.ORDER_TYPE_SELL_STOP):
                mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": o.ticket})

    def _place_stop(self, direction: str, price: float) -> bool:
        lot = float(self.config["lot_size"])
        order = {
            "action":       mt5.TRADE_ACTION_PENDING,
            "symbol":       self.ticker,
            "volume":       lot,
            "type":         mt5.ORDER_TYPE_BUY_STOP if direction == "buy" else mt5.ORDER_TYPE_SELL_STOP,
            "price":        price,
            "magic":        MAGIC,
            "comment":      "AGV_GRID",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": self.filling_market,
        }
        r = mt5.order_send(order)
        if r is None or r.retcode != mt5.TRADE_RETCODE_DONE:
            logger.debug(
                f"pending {direction}@{price:.5f} rejected: "
                f"ret={getattr(r,'retcode',None)} {getattr(r,'comment','')}"
            )
            return False
        logger.info(f"GRID pending {direction.upper()} @ {price:.5f} ({lot} lots)")
        return True

    def get_bias(self, market_features: dict) -> int:
        ema = market_features.get("EMA_Fast_Diff", 0.0)
        if ema > 0.10:
            return 1
        if ema < -0.10:
            return -1
        return 0

    def maintain(self, bias: int, net_lots: float):
        if abs(net_lots) > 1e-9:
            bias = 1 if net_lots > 0 else -1

        if bias == 0:
            return

        now = time.time()
        if now - self.last_refill_ts < self.refill_interval:
            return
        self.last_refill_ts = now

        if self.last_bias != 0 and self.last_bias != bias:
            logger.info(f"GRID bias flip {self.last_bias} → {bias}, clearing")
            self._cancel_all_pending()
        self.last_bias = bias

        max_per_side = int(self.config.get("grid_levels_per_side", 5))
        step_pips    = float(self.config.get("grid_step_pips", 1.5))

        si = mt5.symbol_info(self.ticker)
        tick = mt5.symbol_info_tick(self.ticker)
        if si is None or tick is None:
            return

        pip  = self._pip_size()
        step = step_pips * pip
        stops_level = si.trade_stops_level * si.point

        counts = self._count_pending()

        if bias > 0:
            side = "buy"
            if counts["sell_stops"] > 0:
                orders = mt5.orders_get(symbol=self.ticker) or []
                for o in orders:
                    if o.magic == MAGIC and o.type == mt5.ORDER_TYPE_SELL_STOP:
                        mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": o.ticket})
                counts = self._count_pending()
        else:
            side = "sell"
            if counts["buy_stops"] > 0:
                orders = mt5.orders_get(symbol=self.ticker) or []
                for o in orders:
                    if o.magic == MAGIC and o.type == mt5.ORDER_TYPE_BUY_STOP:
                        mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": o.ticket})
                counts = self._count_pending()

        current = counts["buy_stops"] if side == "buy" else counts["sell_stops"]
        deficit = max_per_side - current
        if deficit <= 0:
            return

        for i in range(deficit):
            if side == "buy":
                price = tick.ask + stops_level + step * (i + 1)
            else:
                price = tick.bid - stops_level - step * (i + 1)
            price = round(price, si.digits)
            if not self._place_stop(side, price):
                break