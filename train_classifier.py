import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib, os
from pathlib import Path
from core.data_processor import generate_features_and_labels, get_contract_size


def compute_indicators(df):
    df = df.sort_values('time').reset_index(drop=True)
    high, low, close = df['high'], df['low'], df['close']
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
                   axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    df['ATR_Ratio'] = (atr / atr.rolling(100).mean()).fillna(1.0).clip(0.3, 3.0)

    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0))
    tr_smooth = tr.rolling(14).sum()
    plus_di = 100 * plus_dm.rolling(14).sum() / tr_smooth
    minus_di = 100 * minus_dm.rolling(14).sum() / tr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df['ADX'] = dx.rolling(14).mean().fillna(20.0)

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI'] = (100 - 100 / (1 + rs)).fillna(50.0)

    ema_diff = close.ewm(span=8).mean() - close.ewm(span=21).mean()
    df['EMA_Fast_Diff'] = (ema_diff / atr.replace(0, np.nan)).fillna(0.0).clip(-5, 5)
    df['Spread_Ratio'] = (df['spread'] / 1000.0).fillna(0.05).clip(0.001, 1.0)
    return df.dropna(subset=['ADX', 'RSI', 'ATR_Ratio']).reset_index(drop=True)

def load_real_data():
    files = list(Path("data").glob("XAUUSD_M5_*.parquet"))  # ← only this
    if not files:
        return None, None
    f = files[0]
    symbol = f.name.split('_')[0]
    df = pd.read_parquet(f)
    print(f"Loaded {len(df):,} bars from {f.name}  (symbol={symbol})")
    return compute_indicators(df), symbol


if __name__ == "__main__":
    df, symbol = load_real_data()
    if df is None:
        print("ERROR: No parquet data in /data."); exit(1)

    print(f"Indicator ranges: ADX=[{df['ADX'].min():.1f},{df['ADX'].max():.1f}]  "
          f"RSI=[{df['RSI'].min():.0f},{df['RSI'].max():.0f}]  "
          f"EMA_norm=[{df['EMA_Fast_Diff'].min():.2f},{df['EMA_Fast_Diff'].max():.2f}]")

    contract = get_contract_size(symbol)
    print(f"contract_size={contract} for {symbol}")

    print("Labeling data (v2.2)…")
    df = generate_features_and_labels(df, contract_size=contract,
                                       grid_step_pips=500, digits=2)

    dist = df['label'].value_counts().sort_index().to_dict()
    print(f"Label distribution: {dist}")

    if len(dist) < 2:
        print("ERROR: only one class detected."); exit(1)

    features = ['ATR_Ratio', 'ADX', 'RSI', 'EMA_Fast_Diff', 'Spread_Ratio',
                'basket_pnl', 'drawdown', 'time_in_trade', 'net_lots',
                'open_positions', 'pullback_pips']
    X, y = df[features], df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SPEED: 40 trees, depth 8, min_samples_leaf=3 → ~3× faster predict
    print("Training Random Forest v2.2 (40 trees, depth 8)…")
    model = RandomForestClassifier(
        n_estimators=40, max_depth=8, min_samples_leaf=3,
        random_state=42, class_weight='balanced'
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Feature importance:")
    for name, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:20s} {imp:.3f}")

    os.makedirs("models", exist_ok=True)
    old = Path("models/grid_classifier.pkl")
    if old.exists():
        backup2 = Path("models/grid_classifier_v2_backup.pkl")
        if not backup2.exists():
            old.rename(backup2)
            print(f"\nBacked up v2 → {backup2}")
        backup3 = Path("models/grid_classifier_v2.1_backup.pkl")
        if old.exists() and not backup3.exists():
            old.rename(backup3)
            print(f"Backed up v2.1 → {backup3}")

    joblib.dump({'model': model, 'features': features, 'symbol': symbol},
                "models/grid_classifier.pkl")
    print("\nModel saved: models/grid_classifier.pkl (v2.2)")