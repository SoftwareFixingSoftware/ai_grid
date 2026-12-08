from config.settings import (
    SYMBOLS, symbol_cfg, DATA_DIR, MT5_ACCOUNT, MT5_SERVER, ROOT,
)
from loguru import logger

logger.info(f"root      = {ROOT}")
logger.info(f"data dir  = {DATA_DIR}")
logger.info(f"account   = {MT5_ACCOUNT} on {MT5_SERVER}")
logger.info(f"symbols   = {SYMBOLS}")
for s in SYMBOLS:
    logger.info(f"  {s}: {symbol_cfg(s)}")