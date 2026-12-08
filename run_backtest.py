"""CLI: run backtest on the model's trained symbol only."""
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
from core.feature_builder import compute_indicators_from_df
from core.backtest import run_backtest
from core.data_processor import get_contract_size

MODEL_PATH  = Path("models/grid_classifier.pkl")
CONFIG_FILE = Path("trader_config.json")
DATA_DIR    = Path("data")

DEFAULT_CONFIG = {
    "lot_size":              0.01,
    "grid_levels_per_side":  5,
    "grid_step_pips":        1.5,
    "max_hold_bars":         48,
    "min_hold_bars":         2,
    "drawdown_hedge_pct":    -0.02,
    "paused":                False,
    "floor_first_trigger":   3.0,
    "floor_first_floor":     2.0,
    "floor_step":            1.0,
    "floor_min_exit":        0.50,
    "equalize_exit_usd":     0.50,
    "equalize_min_net":      0.005,
    "soft_timer_bars":       4,
    "hard_timer_bars":       12,
    "timer_start_target":    3.0,
    "timer_min_target":      1.0,
    "emergency_basket_loss": 2.50,
    "emergency_dd":          -0.15,
    "emergency_positions":   10,
    "hedge_gate_pnl":        -999.0,
    "max_hedges_per_cycle":  3,
}


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return {**DEFAULT_CONFIG, **json.loads(CONFIG_FILE.read_text())}
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()


def find_parquet(symbol: str) -> Path | None:
    files = list(DATA_DIR.glob(f"{symbol}_M5_*.parquet"))
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def fmt(v):
    if isinstance(v, float):
        if v == float("inf"): return "∞"
        if abs(v) < 0.001: return f"{v:.4f}"
        return f"{v:,.2f}"
    return str(v)


def main():
    print("Loading model first (to know which symbol it was trained on)…")
    if not MODEL_PATH.exists():
        print(f"ERROR: {MODEL_PATH} not found. Run train_classifier.py first.")
        sys.exit(1)
    bundle = joblib.load(MODEL_PATH)
    model    = bundle["model"]
    features = bundle["features"]
    symbol   = bundle["symbol"]
    print(f"  symbol={symbol}  features={len(features)}")

    parquet = find_parquet(symbol)
    if parquet is None:
        print(f"ERROR: no {symbol}_M5_*.parquet files in data/")
        sys.exit(1)

    print(f"Loading {parquet.name}")
    df = pd.read_parquet(parquet)
    print(f"  {len(df):,} bars  {df['time'].min()} → {df['time'].max()}")

    print("Computing indicators (identical to training)…")
    df = compute_indicators_from_df(df)
    print(f"  {len(df):,} usable bars after indicator warmup")

    contract = get_contract_size(symbol)
    print(f"Using contract_size={contract} for {symbol}")

    config = load_config()
    print(f"Running backtest on {symbol} with config: "
          f"levels={config['grid_levels_per_side']} "
          f"step={config['grid_step_pips']}p "
          f"hold={config['max_hold_bars']}bars "
          f"min_hold={config['min_hold_bars']}bars")

    result = run_backtest(df, model, features, config,
                          contract=contract, initial_balance=1000.0)

    print("\n" + "=" * 60)
    print(f" BACKTEST REPORT — {symbol}")
    print("=" * 60)
    if "error" in result:
        print(f"  ERROR: {result['error']}")
        return

    label = {
        "span_days":       "Span (days)",
        "total_cycles":    "Cycles closed",
        "winning_cycles":  "Winning cycles",
        "losing_cycles":   "Losing cycles",
        "win_rate":        "Win rate",
        "gross_profit":    "Gross profit",
        "gross_loss":      "Gross loss",
        "profit_factor":   "Profit factor",
        "avg_win":         "Avg win",
        "avg_loss":        "Avg loss",
        "net_profit":      "Net profit",
        "final_balance":   "Final balance",
        "max_drawdown":    "Max drawdown",
        "worst_basket":    "Worst basket",
        "best_basket":     "Best basket",
        "total_trades":    "Total trades",
        "trades_per_day":  "Trades / day",
        "cycles_per_day":  "Cycles / day",
        "avg_hold_bars":   "Avg hold (bars)",
        "max_hold_bars":   "Max hold (bars)",
        "sharpe":          "Sharpe (annualized)",
    }
    for key in label:
        print(f"  {label[key]:<22} {fmt(result[key])}")

    print(f"\nExits by reason:")
    for reason, count in sorted(result.get("exits_by_reason", {}).items(),
                                 key=lambda x: -x[1]):
        pct = 100 * count / result["total_cycles"]
        print(f"  {reason:<12} {count:>5}  ({pct:.1f}%)")

    print("=" * 60)
    print("Note: PnL in training-scale units (contract matches symbol).")
    print()


if __name__ == "__main__":
    main()