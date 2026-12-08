"""Central configuration. Reads secrets from .env; everything else is here."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
ROOT        = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
LOGS_DIR    = ROOT / "logs"
for d in (DATA_DIR, MODELS_DIR, LOGS_DIR):
    d.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# MT5 / JustMarkets
# ------------------------------------------------------------------
MT5_ACCOUNT  = int(os.getenv("MT5_ACCOUNT", "0"))
MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
MT5_SERVER   = os.getenv("MT5_SERVER", "JustMarkets-Demo3")
MT5_PATH     = os.getenv("MT5_PATH", "") or None   # None → auto-detect

MAGIC = 20261201

# ------------------------------------------------------------------
# Symbols — account-aware resolution happens at runtime in mt5_connector.
# Base names only; the connector discovers the exact broker ticker
# (e.g. XAUUSD.c on a Cent account, XAUUSD.m on a Standard account).
# ------------------------------------------------------------------
SYMBOLS_BASE = [
    "XAUUSD",   # gold
    "BTCUSD",   # bitcoin
    "ETHUSD",   # ethereum
    "EURUSD",
    "GBPUSD",
    "USDJPY",
]

# Instruments that only exist on USD (Standard/Pro/Raw) accounts.
# Standard Cent accounts on JustMarkets do NOT offer crypto.
USD_ONLY_SYMBOLS = {"BTCUSD", "ETHUSD"}

# Per-symbol safety / sizing overrides. Applies to BOTH account types.
# Lot values are in the account's native lot system (cent lots on USC).
DEFAULT_SYMBOL_CFG = {
    "max_lot":          1.00,    # hard cap per order
    "start_lot":        0.01,    # base lot
    "max_positions":    20,      # per cycle per symbol
    "max_spread_atr":   0.18,    # reject if spread/ATR exceeds this
    "step_atr_mult":    0.22,    # grid step = ATR * this * tightness
    "floor_usd":        20.0,    # profit floor in USD (scaled to account currency at runtime)
}

SYMBOL_CFG: dict[str, dict] = {
    "XAUUSD": {"max_spread_atr": 0.15, "step_atr_mult": 0.20},
    "BTCUSD": {"max_spread_atr": 0.25, "step_atr_mult": 0.30,
               "max_lot": 0.05, "max_positions": 10},
    "ETHUSD": {"max_spread_atr": 0.25, "step_atr_mult": 0.30,
               "max_lot": 0.10, "max_positions": 10},
}


def symbol_cfg(symbol_base: str) -> dict:
    """Merged config for a symbol, falling back to defaults."""
    merged = dict(DEFAULT_SYMBOL_CFG)
    merged.update(SYMBOL_CFG.get(symbol_base, {}))
    return merged


# ------------------------------------------------------------------
# Account currency handling
# ------------------------------------------------------------------
# JustMarkets Cent accounts use currencies like USC (US cents). Everything
# else is USD. All USD amounts in config are multiplied by usd_multiplier
# before being compared against account-currency P&L, so the same $20 floor
# means 20 USD on a Standard account and 2,000 USC on a Cent account.
CENT_CURRENCIES = {"USC", "EUC", "GBC", "JPC", "AUC", "CAC", "CHC"}


# ------------------------------------------------------------------
# Timeframes / decision cadence
# ------------------------------------------------------------------
M5_SECONDS     = 300
M15_SECONDS    = 900
DECISION_SECS  = 5       # live AI decision interval (between M5 bars)
HISTORY_DAYS   = 180     # how much history to pull per symbol


# ------------------------------------------------------------------
# Account safety (global, across all symbols)
# ------------------------------------------------------------------
MAX_TOTAL_POSITIONS    = 60       # across every symbol combined
MAX_TOTAL_EQUITY_RISK  = 0.30     # never more than 30% of equity as margin
MAX_DAILY_LOSS_PCT     = 0.10     # stop trading for the day after -10% equity
KILL_SWITCH_FILE       = ROOT / "KILL"   # create this file to halt the AI instantly