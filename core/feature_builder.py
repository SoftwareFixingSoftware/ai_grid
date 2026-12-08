"""Live feature computation — must match train_classifier.py exactly."""
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
from loguru import logger


def compute_live_features(ticker: str, lookback: int = 200) -> dict | None:
    """Compute the same indicators the classifier was trained on, from live MT5 bars."""
    rates = mt5.copy_rates_from_pos(ticker, mt5.TIMEFRAME_M5, 0, lookback)
    if rates is None or len(rates) < 100:
        logger.warning(f"Not enough bars for {ticker}: {0 if rates is None else len(rates)}")
        return None

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    high, low, close = df["high"], df["low"], df["close"]

    # ATR(14) + ratio
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_ratio = (atr / atr.rolling(100).mean()).fillna(1.0).clip(0.3, 3.0)

    # ADX(14)
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0))
    tr_smooth = tr.rolling(14).sum()
    plus_di = 100 * plus_dm.rolling(14).sum() / tr_smooth
    minus_di = 100 * minus_dm.rolling(14).sum() / tr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(14).mean().fillna(20.0)

    # RSI(14)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(50.0)

    # ATR-normalized EMA diff
    ema_diff = close.ewm(span=8).mean() - close.ewm(span=21).mean()
    ema_norm = (ema_diff / atr.replace(0, np.nan)).fillna(0.0).clip(-5, 5)

    # Spread ratio
    spread_ratio = (df["spread"] / 1000.0).fillna(0.05).clip(0.001, 1.0)

    return {
        "ATR_Ratio":     float(atr_ratio.iloc[-1]),
        "ADX":           float(adx.iloc[-1]),
        "RSI":           float(rsi.iloc[-1]),
        "EMA_Fast_Diff": float(ema_norm.iloc[-1]),
        "Spread_Ratio":  float(spread_ratio.iloc[-1]),
        "close":         float(close.iloc[-1]),
    }

def compute_indicators_from_df(df: "pd.DataFrame") -> "pd.DataFrame":
    """Compute training-identical indicators from a parquet DataFrame.
    Must match train_classifier.py's compute_indicators() exactly.
    """
    import pandas as pd
    import numpy as np
    df = df.sort_values('time').reset_index(drop=True)
    high, low, close = df['high'], df['low'], df['close']

    # ATR(14)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    df['ATR_Ratio'] = (atr / atr.rolling(100).mean()).fillna(1.0).clip(0.3, 3.0)

    # ADX(14)
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0))
    tr_smooth = tr.rolling(14).sum()
    plus_di = 100 * plus_dm.rolling(14).sum() / tr_smooth
    minus_di = 100 * minus_dm.rolling(14).sum() / tr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df['ADX'] = dx.rolling(14).mean().fillna(20.0)

    # RSI(14)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI'] = (100 - 100 / (1 + rs)).fillna(50.0)

    # ATR-normalized EMA diff
    ema_diff = close.ewm(span=8).mean() - close.ewm(span=21).mean()
    df['EMA_Fast_Diff'] = (ema_diff / atr.replace(0, np.nan)).fillna(0.0).clip(-5, 5)

    # Spread ratio
    df['Spread_Ratio'] = (df['spread'] / 1000.0).fillna(0.05).clip(0.001, 1.0)

    return df.dropna(subset=['ADX', 'RSI', 'ATR_Ratio']).reset_index(drop=True)