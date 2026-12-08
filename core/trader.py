"""Live trading engine — Phase 3 v2.3.2: symbol-aware model loading."""
import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from loguru import logger
import joblib
import numpy as np
import MetaTrader5 as mt5

from core.mt5_connector import MT5Connector, rate_latency
from core.feature_builder import compute_live_features
from core.grid_engine import GridEngine
from core.exits import exit_config_from_dict, evaluate_exit
from config.settings import (
    MT5_ACCOUNT, MT5_PASSWORD, MT5_SERVER, MT5_PATH,
    MAGIC, USD_ONLY_SYMBOLS, MAX_TOTAL_POSITIONS, KILL_SWITCH_FILE,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")

STATE_FILE  = Path("trader_state.json")
CONFIG_FILE = Path("trader_config.json")
EVENT_FILE  = Path("trader_events.jsonl")
MODEL_PATH  = Path("models/grid_classifier.pkl")

DEFAULT_CONFIG = {
    "lot_size":              0.01,
    "grid_levels_per_side":  3,
    "grid_step_pips":        500,
    "max_hold_bars":         48,
    "paused":                False,
    "floor_first_trigger":   10.0,
    "floor_first_floor":     5.0,
    "floor_step":            2.0,
    "floor_min_exit":        1.0,
    "equalize_exit_usd":     2.0,
    "equalize_min_net":      0.005,
    "soft_timer_bars":       4,
    "hard_timer_bars":       12,
    "timer_start_target":    10.0,
    "timer_min_target":      3.0,
    "min_hold_bars":         2,
    "emergency_basket_loss": 20.0,
    "emergency_dd":          -0.15,
    "emergency_positions":   6,
    "hedge_gate_pnl":        -999.0,
    "max_hedges_per_cycle":  3,
}


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return {**DEFAULT_CONFIG, **json.loads(CONFIG_FILE.read_text())}
        except Exception:
            pass
    CONFIG_FILE.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
    return DEFAULT_CONFIG.copy()


def log_event(event_type: str, **kw) -> None:
    entry = {"time": datetime.utcnow().isoformat() + "Z", "type": event_type, **kw}
    with open(EVENT_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    logger.info(f"[{event_type}] {kw}")


def pick_filling_mode(ticker: str) -> int:
    si = mt5.symbol_info(ticker)
    if si is None: return mt5.ORDER_FILLING_RETURN
    flags = si.filling_mode
    if flags & 1: return mt5.ORDER_FILLING_FOK
    if flags & 2: return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def send_order_with_fallback(order: dict):
    r = mt5.order_send(order)
    if r is None or r.retcode != 10030:
        return r
    tried = {order["type_filling"]}
    for alt in (mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN):
        if alt in tried: continue
        tried.add(alt)
        order["type_filling"] = alt
        r = mt5.order_send(order)
        if r is not None and r.retcode == mt5.TRADE_RETCODE_DONE:
            return r
    return r


class LiveTrader:
    def __init__(self):
        self.mt5 = MT5Connector(MT5_ACCOUNT, MT5_PASSWORD, MT5_SERVER, MT5_PATH)
        self.model = None
        self.features: list[str] = []
        self.base_symbol = "EURUSD"   # overwritten by load_model()
        self.ticker = "EURUSD"
        self.filling_market = mt5.ORDER_FILLING_FOK
        self.cycle_start = None
        self.usd_mult = 1.0
        self.config = load_config()
        self.grid_engine = None
        self.peak_pnl = 0.0
        self.hedges_this_cycle = 0
        self.best_price = 0.0
        self.last_heartbeat_ts = 0.0
        self.pip = 0.0001

    def load_model(self):
        """Load model + set base_symbol BEFORE discover_symbols is called."""
        bundle = joblib.load(MODEL_PATH)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.base_symbol = bundle["symbol"]
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        logger.info(f"Model: {MODEL_PATH} | symbol={self.base_symbol} | features={len(self.features)}")

    def load_cycle_start(self):
        if not STATE_FILE.exists(): return
        try:
            st = json.loads(STATE_FILE.read_text())
            cs = st.get("cycle_start")
            if cs:
                self.cycle_start = datetime.fromisoformat(cs.replace("Z", ""))
            self.peak_pnl = float(st.get("peak_pnl", 0.0))
            self.hedges_this_cycle = int(st.get("hedges_this_cycle", 0))
            self.best_price = float(st.get("best_price", 0.0))
        except Exception:
            pass

    def check_symbol_mismatch(self):
        """Refuse to start if there are open positions on a different symbol."""
        positions = mt5.positions_get() or []
        ours = [p for p in positions if p.magic == MAGIC]
        if not ours:
            return True
        wrong_symbols = set(p.symbol for p in ours if p.symbol != self.ticker)
        if wrong_symbols:
            logger.error(
                f"STALE POSITIONS on wrong symbol(s): {wrong_symbols}. "
                f"Model expects {self.ticker}. "
                f"Close those manually in MT5 before restarting."
            )
            return False
        return True

    def bootstrap_from_positions(self):
        positions = mt5.positions_get(symbol=self.ticker) or []
        ours = [p for p in positions if p.magic == MAGIC]
        if not ours: return
        if self.cycle_start is None:
            self.cycle_start = datetime.utcnow()
        if self.best_price == 0.0:
            self.best_price = max(p.price_open for p in ours)
        logger.info(f"Bootstrapped {len(ours)} positions on {self.ticker}, "
                    f"cycle_start={self.cycle_start}, peak_pnl={self.peak_pnl:.2f}")

    def basket(self) -> dict:
        positions = mt5.positions_get(symbol=self.ticker) or []
        ours = [p for p in positions if p.magic == MAGIC]
        buy_lots  = sum(p.volume for p in ours if p.type == mt5.POSITION_TYPE_BUY)
        sell_lots = sum(p.volume for p in ours if p.type == mt5.POSITION_TYPE_SELL)
        pnl       = sum(p.profit + p.swap for p in ours)
        return {"open_positions": len(ours), "basket_pnl": pnl,
                "net_lots": buy_lots - sell_lots,
                "buy_lots": buy_lots, "sell_lots": sell_lots}

    def peak_equity(self, current: float) -> float:
        peak = current
        if STATE_FILE.exists():
            try:
                peak = max(peak, float(json.loads(STATE_FILE.read_text()).get("peak_equity", current)))
            except Exception:
                pass
        return peak

    def save_state(self, updates: dict):
        st = {}
        if STATE_FILE.exists():
            try: st = json.loads(STATE_FILE.read_text())
            except Exception: pass
        st.update(updates)
        STATE_FILE.write_text(json.dumps(st, default=str))

    def bars_held(self) -> int:
        if self.cycle_start is None: return 0
        delta = int((datetime.utcnow() - self.cycle_start).total_seconds() / 300)
        return max(0, delta)

    def _equalize(self) -> str:
        b = self.basket()
        net = b["net_lots"]
        if abs(net) < 1e-9: return "ALREADY_BALANCED"
        direction = "sell" if net > 0 else "buy"
        tick = mt5.symbol_info_tick(self.ticker)
        if tick is None: return "NO_TICK"
        order = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": self.ticker,
            "volume": abs(net),
            "type": mt5.ORDER_TYPE_SELL if direction == "sell" else mt5.ORDER_TYPE_BUY,
            "price": tick.bid if direction == "sell" else tick.ask,
            "magic": MAGIC, "comment": "AGV_HEDGE",
            "type_time": mt5.ORDER_TIME_GTC, "type_filling": self.filling_market,
        }
        r = send_order_with_fallback(order)
        if r is None or r.retcode != mt5.TRADE_RETCODE_DONE:
            log_event("EQUALIZE_FAIL", direction=direction, volume=abs(net),
                      retcode=getattr(r, "retcode", None))
            return "EQUALIZE_FAIL"
        log_event("EQUALIZE", direction=direction, volume=abs(net))
        if self.grid_engine:
            self.grid_engine._cancel_all_pending()
            self.grid_engine.last_bias = 0
        return f"EQUALIZE_{direction.upper()}"

    def _close(self, label: str) -> str:
        if self.grid_engine:
            self.grid_engine._cancel_all_pending()
        positions = mt5.positions_get(symbol=self.ticker) or []
        ours = [p for p in positions if p.magic == MAGIC]
        if not ours: return "NO_POSITIONS"
        closed = 0
        for p in ours:
            tick = mt5.symbol_info_tick(self.ticker)
            if tick is None: continue
            close_type = mt5.ORDER_TYPE_SELL if p.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price = tick.bid if p.type == mt5.POSITION_TYPE_BUY else tick.ask
            order = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": self.ticker,
                "volume": p.volume, "type": close_type,
                "position": p.ticket, "price": price,
                "magic": MAGIC, "comment": f"AGV_{label}",
                "type_time": mt5.ORDER_TIME_GTC, "type_filling": self.filling_market,
            }
            r = send_order_with_fallback(order)
            if r and r.retcode == mt5.TRADE_RETCODE_DONE:
                closed += 1
        log_event(label, closed=closed, total=len(ours))
        if closed == len(ours):
            self.cycle_start = None
            self.peak_pnl = 0.0
            self.hedges_this_cycle = 0
            self.best_price = 0.0
            if self.grid_engine:
                self.grid_engine.last_bias = 0
        return f"{label}_{closed}/{len(ours)}"

    def run(self):
        logger.info("Starting live trader (Phase 3 v2.3.2 — symbol-aware)...")
        if not self.mt5.connect():
            logger.error("MT5 connect failed."); return
        self.mt5.resolve_account()
        self.usd_mult = self.mt5.usd_mult

        info = mt5.account_info()
        if info is None or info.margin_mode != mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING:
            logger.error("Account not HEDGING."); return

        # ─── CRITICAL FIX: load model FIRST so base_symbol is correct ───
        self.load_model()

        # Now discover the correct symbol (XAUUSD, not hardcoded EURUSD)
        resolved = self.mt5.discover_symbols([self.base_symbol], USD_ONLY_SYMBOLS)
        if self.base_symbol not in resolved:
            logger.error(f"{self.base_symbol} unavailable on this account."); return
        self.ticker = resolved[self.base_symbol]["ticker"]
        logger.info(f"Trading {self.ticker} (model expects {self.base_symbol})")

        si = mt5.symbol_info(self.ticker)
        self.pip = si.point * (10 if si.digits in (3, 5) else 1)
        logger.info(f"Pip size: {self.pip}")

        self.filling_market = pick_filling_mode(self.ticker)
        logger.info(f"Filling mode: {self.filling_market}")

        # Guard: refuse to start if there are stale positions on wrong symbol
        if not self.check_symbol_mismatch():
            return

        self.load_cycle_start()
        self.bootstrap_from_positions()

        self.grid_engine = GridEngine(self.ticker, self.config, self.filling_market)
        exit_cfg = exit_config_from_dict(self.config)
        logger.info(f"Exits v2.3.2: floor@{exit_cfg.floor_first_trigger}→{exit_cfg.floor_first_floor}+{exit_cfg.floor_step}/step | "
                    f"equalize@{exit_cfg.equalize_exit_usd} | "
                    f"timer {exit_cfg.soft_timer_bars}→{exit_cfg.hard_timer_bars}b | "
                    f"basket_loss_cap=-{exit_cfg.emergency_basket_loss}")

        while True:
            try:
                if KILL_SWITCH_FILE.exists():
                    logger.warning("KILL switch."); break

                self.config = load_config()
                if self.config.get("paused", False):
                    time.sleep(2); continue

                lat = self.mt5.latency_probe(self.ticker)
                if rate_latency(lat["roundtrip_ms"]) == "CRITICAL":
                    time.sleep(5); continue

                info = mt5.account_info()
                if info is None: time.sleep(1); continue

                mf = compute_live_features(self.ticker)
                if mf is None: time.sleep(1); continue

                b = self.basket()
                if b["open_positions"] >= MAX_TOTAL_POSITIONS:
                    time.sleep(2); continue

                if b["open_positions"] > 0 and self.cycle_start is None:
                    self.cycle_start = datetime.utcnow()
                    log_event("CYCLE_START", pos=b["open_positions"])

                peak_eq = self.peak_equity(info.equity)
                dd = (info.equity - peak_eq) / peak_eq if peak_eq > 0 else 0.0

                mid = mf["close"]
                if b["open_positions"] > 0:
                    if self.best_price == 0.0:
                        self.best_price = mid
                    if (b["net_lots"] > 0 and mid > self.best_price) or \
                       (b["net_lots"] < 0 and mid < self.best_price):
                        self.best_price = mid
                pullback_pips = (abs(self.best_price - mid) / self.pip
                                 if self.best_price > 0 and b["open_positions"] > 0 else 0.0)

                if b["open_positions"] > 0 and b["basket_pnl"] > self.peak_pnl:
                    self.peak_pnl = b["basket_pnl"]

                obs = np.array([[
                    mf["ATR_Ratio"], mf["ADX"], mf["RSI"], mf["EMA_Fast_Diff"],
                    mf["Spread_Ratio"], b["basket_pnl"], dd,
                    float(self.bars_held()), b["net_lots"],
                    float(b["open_positions"]), pullback_pips,
                ]], dtype=np.float32)
                action = int(self.model.predict(obs)[0])
                action = 0 if action == 1 else action

                exit_cfg = exit_config_from_dict(self.config)
                exit_reason = evaluate_exit(
                    basket_pnl=b["basket_pnl"], peak_pnl=self.peak_pnl,
                    net_lots=b["net_lots"], open_positions=b["open_positions"],
                    bars_in_trade=self.bars_held(), drawdown=dd,
                    model_action=action, cfg=exit_cfg,
                )

                hedge_gate = float(self.config.get("hedge_gate_pnl", -999.0))
                max_hedges = int(self.config.get("max_hedges_per_cycle", 3))
                can_hedge = (action == 2 and self.hedges_this_cycle < max_hedges
                             and b["open_positions"] > 0
                             and b["basket_pnl"] >= hedge_gate)

                if exit_reason in ("TIMEOUT", "EMERGENCY"):
                    result = self._close(exit_reason)
                elif can_hedge:
                    result = self._equalize()
                    self.hedges_this_cycle += 1
                    self.best_price = mid
                elif exit_reason is not None:
                    result = self._close(exit_reason)
                else:
                    result = "HOLD"

                self.grid_engine.config = self.config
                bias = self.grid_engine.get_bias(mf)
                self.grid_engine.maintain(bias, b["net_lots"])
                pend = self.grid_engine._count_pending()

                self.save_state({
                    "last_update": datetime.utcnow().isoformat() + "Z",
                    "equity": info.equity, "balance": info.balance,
                    "peak_equity": peak_eq,
                    "basket_pnl": b["basket_pnl"],
                    "open_positions": b["open_positions"],
                    "pending_buys": pend["buy_stops"],
                    "pending_sells": pend["sell_stops"],
                    "net_lots": b["net_lots"],
                    "action": action, "action_result": result,
                    "exit_reason": exit_reason,
                    "peak_pnl": self.peak_pnl,
                    "pullback_pips": pullback_pips,
                    "hedges_this_cycle": self.hedges_this_cycle,
                    "latency_ms": lat["roundtrip_ms"],
                    "latency_status": rate_latency(lat["roundtrip_ms"]),
                    "market_features": mf,
                    "ticker": self.ticker, "currency": info.currency,
                    "usd_mult": self.usd_mult,
                    "cycle_start": self.cycle_start.isoformat() if self.cycle_start else None,
                })

                now_ts = time.time()
                if now_ts - self.last_heartbeat_ts >= 10:
                    self.last_heartbeat_ts = now_ts
                    logger.info(
                        f"♥ bias={bias:+d} pos={b['open_positions']} net={b['net_lots']:+.2f} "
                        f"pnl={b['basket_pnl']:+.2f} peak={self.peak_pnl:+.2f} "
                        f"pb={pullback_pips:.1f}p hedges={self.hedges_this_cycle} "
                        f"hold={self.bars_held()}b act={action}({result}) lat={lat['roundtrip_ms']:.0f}ms"
                    )

                time.sleep(2)
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.exception(f"Loop error: {e}")
                time.sleep(5)

        self.mt5.disconnect()