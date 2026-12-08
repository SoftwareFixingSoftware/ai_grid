from config.settings import (
    MT5_ACCOUNT, MT5_PASSWORD, MT5_SERVER, MT5_PATH,
    SYMBOLS_BASE, USD_ONLY_SYMBOLS, symbol_cfg,
)
from core.mt5_connector import MT5Connector, rate_latency
from core.money import to_account_currency, format_money
from loguru import logger


def main():
    conn = MT5Connector(MT5_ACCOUNT, MT5_PASSWORD, MT5_SERVER, MT5_PATH)
    if not conn.connect():
        logger.error("Aborting — could not connect.")
        return

    acct = conn.resolve_account()

    logger.info(f"Discovering {len(SYMBOLS_BASE)} base symbols …")
    resolved = conn.discover_symbols(SYMBOLS_BASE, USD_ONLY_SYMBOLS)
    logger.info(
        f"USABLE SYMBOLS ({len(resolved)}/{len(SYMBOLS_BASE)}): "
        f"{list(resolved.keys())}"
    )

    if resolved:
        sample_base = next(iter(resolved))
        sample_ticker = resolved[sample_base]["ticker"]
        probe = conn.latency_probe(sample_ticker)
        if probe["ok"]:
            logger.info(
                f"LATENCY: {probe['roundtrip_ms']:6.1f} ms → "
                f"{rate_latency(probe['roundtrip_ms'])} "
                f"| sample={probe['symbol']} "
                f"| last tick: {probe['tick_time']}"
            )
        else:
            logger.warning(
                f"Latency probe failed: {probe.get('reason', 'no tick')}. "
                "Is the MT5 terminal open and showing live prices?"
            )

    print("\n=== RESOLVED ===")
    print(f"currency   : {acct['currency']}")
    print(f"cent       : {acct['is_cent']}")
    print(f"usd_mult   : {acct['usd_multiplier']}")
    print()
    for base, meta in resolved.items():
        cfg = symbol_cfg(base)
        floor_usd = cfg["floor_usd"]
        floor_acct = to_account_currency(floor_usd, acct["usd_multiplier"])
        print(
            f"{base:8s} → {meta['ticker']:12s} "
            f"contract={meta['contract']:>8.1f}  "
            f"max_lot={cfg['max_lot']:<5}  "
            f"floor={format_money(floor_acct, acct['currency'], acct['usd_multiplier'])}"
        )

    print()
    print("Example: a $20.00 profit floor is realised as")
    print(
        f"  {format_money(to_account_currency(20.0, acct['usd_multiplier']), acct['currency'], acct['usd_multiplier'])}"
        f" on this {acct['currency']} account."
    )

    conn.disconnect()


if __name__ == "__main__":
    main()