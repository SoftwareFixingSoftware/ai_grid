"""Phase 2a — download 180 days of M1/M5/M15 for every resolved symbol."""
from config.settings import (
    MT5_ACCOUNT, MT5_PASSWORD, MT5_SERVER, MT5_PATH,
    SYMBOLS_BASE, USD_ONLY_SYMBOLS, HISTORY_DAYS,
)
from core.mt5_connector import MT5Connector
from core.data_collector import fetch_all, summarise
from loguru import logger


def main():
    conn = MT5Connector(MT5_ACCOUNT, MT5_PASSWORD, MT5_SERVER, MT5_PATH)
    if not conn.connect():
        logger.error("Aborting — could not connect.")
        return

    conn.resolve_account()
    resolved = conn.discover_symbols(SYMBOLS_BASE, USD_ONLY_SYMBOLS)
    if not resolved:
        logger.error("No symbols resolved — cannot download data.")
        conn.disconnect()
        return

    logger.info(f"Downloading {HISTORY_DAYS} days of M1/M5/M15 …")
    data = fetch_all(resolved, timeframes=("M1", "M5", "M15"),
                     days=HISTORY_DAYS)

    summarise(data)

    total_bars = sum(len(df) for df in data.values() if not df.empty)
    logger.info(f"TOTAL BARS: {total_bars:,}")

    conn.disconnect()


if __name__ == "__main__":
    main()