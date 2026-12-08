"""MT5 connection manager for JustMarkets.

Handles:
  * Login with retry
  * Account-currency detection (USC vs USD) and multiplier setup
  * Account-aware symbol resolution (filters crypto on Cent accounts)
  * Per-symbol metadata (ticker, contract size, digits, lot limits)
  * Latency probe using a symbol that actually has a live tick
"""
import time
import MetaTrader5 as mt5
from loguru import logger

from config.settings import CENT_CURRENCIES


class MT5Connector:
    def __init__(self, account: int, password: str, server: str,
                 path: str | None = None):
        self.account = account
        self.password = password
        self.server = server
        self.path = path
        self.connected = False

        # Populated by resolve_account()
        self.account_currency: str = ""
        self.is_cent: bool = False
        self.usd_mult: float = 1.0

    # --------------------------------------------------------------
    # Connection
    # --------------------------------------------------------------
    def connect(self, retries: int = 3) -> bool:
        if self.account <= 0:
            logger.error("MT5_ACCOUNT is missing or 0 — check your .env file.")
            return False
        if not self.password:
            logger.error("MT5_PASSWORD is empty — check your .env file.")
            return False

        kwargs = {"path": self.path} if self.path else {}
        for attempt in range(1, retries + 1):
            if not mt5.initialize(**kwargs):
                logger.error(
                    f"mt5.initialize failed: {mt5.last_error()} "
                    f"(attempt {attempt}/{retries})"
                )
                time.sleep(2)
                continue

            if not mt5.login(self.account, password=self.password,
                             server=self.server):
                logger.error(
                    f"mt5.login failed: {mt5.last_error()} "
                    f"(attempt {attempt}/{retries})"
                )
                mt5.shutdown()
                time.sleep(2)
                continue

            info = mt5.account_info()
            if info is None:
                logger.error("account_info() is None after login")
                mt5.shutdown()
                continue

            logger.info(
                f"CONNECTED | account={info.login} | server={info.server} | "
                f"balance={info.balance:.2f} {info.currency} | "
                f"equity={info.equity:.2f} | margin_mode={info.margin_mode} | "
                f"leverage=1:{info.leverage}"
            )
            self.connected = True
            return True
        return False

    # --------------------------------------------------------------
    # Account currency
    # --------------------------------------------------------------
    def resolve_account(self) -> dict:
        """Detect account currency and set the USD <-> account multiplier.

        On a USC account, 1 USD = 100 USC. All USD config values must be
        multiplied by usd_mult before comparison to account-currency P&L.
        """
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("resolve_account() called before connect()")

        currency = info.currency.upper()
        is_cent = currency in CENT_CURRENCIES
        usd_mult = 100.0 if is_cent else 1.0

        self.account_currency = currency
        self.is_cent = is_cent
        self.usd_mult = usd_mult

        logger.info(
            f"ACCOUNT RESOLVED | currency={currency} | cent={is_cent} | "
            f"1 USD = {usd_mult:.0f} {currency}"
        )

        return {
            "currency":       currency,
            "is_cent":        is_cent,
            "usd_multiplier": usd_mult,
        }

    # --------------------------------------------------------------
    # Symbol discovery
    # --------------------------------------------------------------
    def discover_symbols(self, base_names: list[str],
                         usd_only: set[str] = frozenset()) -> dict:
        """Return {base: {ticker, contract, digits, vol_min, vol_step, ...}}.

        Skips USD-only symbols (crypto on JustMarkets) when the account is
        Cent. Picks the shortest matching ticker if multiple suffixes exist.
        """
        if not self.account_currency:
            self.resolve_account()

        filtered = list(base_names)
        if self.is_cent:
            filtered = [b for b in filtered if b not in usd_only]
            if len(filtered) != len(base_names):
                logger.info(
                    f"Cent account: USD-only symbols filtered out "
                    f"(trading: {filtered})"
                )

        all_syms = mt5.symbols_get()
        if all_syms is None:
            logger.error(f"symbols_get() returned None: {mt5.last_error()}")
            return {}

        resolved: dict[str, dict] = {}
        for base in filtered:
            candidates = [
                s.name for s in all_syms
                if s.name == base or s.name.startswith(base + ".")
            ]
            if not candidates:
                logger.warning(f"{base}: no ticker found on this account")
                continue

            candidates.sort(key=len)
            ticker = candidates[0]

            if not mt5.symbol_select(ticker, True):
                logger.warning(
                    f"{ticker}: symbol_select failed ({mt5.last_error()})"
                )
                continue

            si = mt5.symbol_info(ticker)
            if si is None:
                logger.warning(f"{ticker}: symbol_info returned None")
                continue

            resolved[base] = {
                "ticker":     ticker,
                "contract":   si.trade_contract_size,
                "digits":     si.digits,
                "point":      si.point,
                "vol_min":    si.volume_min,
                "vol_step":   si.volume_step,
                "spread_now": si.spread,
            }
            logger.info(
                f"SYMBOL OK | {base:8s} → {ticker:12s} | "
                f"contract={si.trade_contract_size:>8.1f} | "
                f"digits={si.digits} | vol_min={si.volume_min} | "
                f"spread_now={si.spread}"
            )

        return resolved

    # --------------------------------------------------------------
    # Latency probe
    # --------------------------------------------------------------
    def latency_probe(self, sample_symbol: str | None = None) -> dict:
        """Round-trip latency to the broker using a live tick."""
        sym = sample_symbol
        if sym is None:
            all_syms = mt5.symbols_get()
            if all_syms:
                for s in all_syms:
                    if s.visible and mt5.symbol_info_tick(s.name) is not None:
                        sym = s.name
                        break

        if sym is None:
            return {
                "roundtrip_ms": -1.0,
                "tick_time":    None,
                "symbol":       None,
                "ok":           False,
                "reason":       "no visible symbol with a live tick",
            }

        t0 = time.perf_counter()
        tick = mt5.symbol_info_tick(sym)
        t1 = time.perf_counter()

        return {
            "roundtrip_ms": (t1 - t0) * 1000.0,
            "tick_time":    tick.time if tick else None,
            "symbol":       sym,
            "ok":           tick is not None,
        }

    # --------------------------------------------------------------
    # Teardown
    # --------------------------------------------------------------
    def disconnect(self):
        mt5.shutdown()
        self.connected = False
        logger.info("MT5 disconnected")


def rate_latency(ms: float) -> str:
    if ms < 0:     return "UNKNOWN"
    if ms < 80:    return "FAST"
    if ms < 250:   return "OK"
    if ms < 600:   return "SLOW"
    return "CRITICAL"