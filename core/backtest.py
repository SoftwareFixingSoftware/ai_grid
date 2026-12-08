"""Backtest Phase 3 v2.3.1 — symbol-agnostic (contract/pip auto-detected)."""
import time
import warnings
import numpy as np
import pandas as pd
from core.backtest_sim import SimGridEngine
from core.exits import exit_config_from_dict, evaluate_exit

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def run_backtest(df, model, features, config, contract=100000.0, initial_balance=1000.0):
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    # Dynamic pip size: 0.01 for gold / indices (>100 median price), 0.0001 for forex
    median_price = float(df['close'].median())
    pip = 0.01 if median_price > 100 else 0.0001
    print(f"  pip_size={pip}  (median_price={median_price:.2f})")

    sim = SimGridEngine(config, pip=pip)
    t_start = time.time()
    exit_cfg = exit_config_from_dict(config)

    close_np     = df['close'].values
    high_np      = df['high'].values
    low_np       = df['low'].values
    atr_ratio_np = df['ATR_Ratio'].values
    adx_np       = df['ADX'].values
    rsi_np       = df['RSI'].values
    ema_diff_np  = df['EMA_Fast_Diff'].values
    spread_np    = df['Spread_Ratio'].values
    time_np      = df['time'].values

    balance = initial_balance
    peak_equity = initial_balance
    equity_curve = []

    cycles = []
    current_cycle = None
    cycle_start_idx = None
    cycle_trades = 0
    total_trades = 0
    best_price = 0.0
    peak_pnl = 0.0
    hedges_this_cycle = 0
    max_seen_positions = 0

    MAX_HEDGES_PER_CYCLE = 3
    HEDGE_GATE_PNL       = -999.0
    MAX_POS_HARD_CAP     = 12
    n = len(df)

    feat_order = ['ATR_Ratio', 'ADX', 'RSI', 'EMA_Fast_Diff', 'Spread_Ratio',
                  'basket_pnl', 'drawdown', 'time_in_trade', 'net_lots',
                  'open_positions', 'pullback_pips']
    assert features == feat_order, f"Feature order: {features}"

    print(f"Backtest Phase 3 v2.3.1 (reverted): {n:,} bars | "
          f"floor@{exit_cfg.floor_first_trigger}→{exit_cfg.floor_first_floor}+{exit_cfg.floor_step}/step | "
          f"equalize@{exit_cfg.equalize_exit_usd} | "
          f"timer {exit_cfg.soft_timer_bars}→{exit_cfg.hard_timer_bars}b | "
          f"basket_loss_cap=-{exit_cfg.emergency_basket_loss}")

    for i in range(n):
        if i % 3000 == 0:
            elapsed = time.time() - t_start
            rate = i / elapsed if elapsed > 0 else 0
            eta = (n - i) / rate if rate > 0 else 0
            print(f"  [bar {i:>6}/{n}] {elapsed:>6.1f}s ({rate:.0f} bars/s, "
                  f"eta {eta:.0f}s)  pos={len(sim.positions):>3}  "
                  f"pend={len(sim.pending):>2}  cyc={len(cycles):>5}  "
                  f"maxpos={max_seen_positions}")

        price = float(close_np[i])

        fills = sim.check_fills(float(high_np[i]), float(low_np[i]))
        if fills > 0:
            total_trades += fills
            if current_cycle is None:
                current_cycle = {"start": time_np[i], "start_idx": i}
                cycle_start_idx = i
                cycle_trades = fills
                best_price = price
                peak_pnl = 0.0
            else:
                cycle_trades += fills

        net = sim.net_lots()
        if cycle_start_idx is not None and abs(net) > 1e-9:
            if (net > 0 and price > best_price) or (net < 0 and price < best_price):
                best_price = price
        pullback_pips = (abs(best_price - price) / pip
                         if best_price > 0 and cycle_start_idx is not None else 0.0)

        basket_pnl = sim.basket_pnl(price, contract)
        equity = balance + basket_pnl
        peak_equity = max(peak_equity, equity)
        dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
        bars_in_trade = (i - cycle_start_idx) if cycle_start_idx is not None else 0

        if len(sim.positions) > 0 and basket_pnl > peak_pnl:
            peak_pnl = basket_pnl

        action = 0
        if len(sim.positions) > 0 or len(sim.pending) > 0:
            obs = np.array([[
                float(atr_ratio_np[i]), float(adx_np[i]), float(rsi_np[i]),
                float(ema_diff_np[i]), float(spread_np[i]),
                basket_pnl, dd, float(bars_in_trade), net,
                float(len(sim.positions)), pullback_pips,
            ]], dtype=np.float32)
            raw = int(model.predict(obs)[0])
            action = 0 if raw == 1 else raw

        exit_reason = evaluate_exit(
            basket_pnl=basket_pnl, peak_pnl=peak_pnl, net_lots=net,
            open_positions=len(sim.positions), bars_in_trade=bars_in_trade,
            drawdown=dd, model_action=action, cfg=exit_cfg,
        )

        can_hedge = (action == 2
                     and hedges_this_cycle < MAX_HEDGES_PER_CYCLE
                     and len(sim.positions) > 0
                     and basket_pnl >= HEDGE_GATE_PNL)

        if len(sim.positions) > MAX_POS_HARD_CAP:
            exit_reason = "EMERGENCY"

        if (exit_reason in ("MODEL", "FLOOR", "EQUALIZE", "TIMER")
                and bars_in_trade < exit_cfg.min_hold_bars):
            exit_reason = None

        if exit_reason in ("TIMEOUT", "EMERGENCY"):
            realized = sim.close_all(price, contract)
            if current_cycle is not None:
                balance += realized
                cycles.append({
                    "start": current_cycle["start"], "end": time_np[i],
                    "bars": bars_in_trade, "pnl": realized,
                    "trades": cycle_trades, "exit_reason": exit_reason,
                })
            current_cycle = None; cycle_start_idx = None
            cycle_trades = 0; best_price = 0.0; peak_pnl = 0.0
            hedges_this_cycle = 0

        elif can_hedge:
            sim.equalize(price)
            best_price = price
            hedges_this_cycle += 1

        elif exit_reason is not None:
            realized = sim.close_all(price, contract)
            if current_cycle is not None:
                balance += realized
                cycles.append({
                    "start": current_cycle["start"], "end": time_np[i],
                    "bars": bars_in_trade, "pnl": realized,
                    "trades": cycle_trades, "exit_reason": exit_reason,
                })
            current_cycle = None; cycle_start_idx = None
            cycle_trades = 0; best_price = 0.0; peak_pnl = 0.0
            hedges_this_cycle = 0

        max_seen_positions = max(max_seen_positions, len(sim.positions))

        mf_dict = {
            "ADX":           float(adx_np[i]),
            "EMA_Fast_Diff": float(ema_diff_np[i]),
        }
        bias = sim.get_bias(mf_dict)
        sim.maintain(bias, price)

        equity_curve.append({"equity": balance + sim.basket_pnl(price, contract)})

    elapsed = time.time() - t_start
    print(f"  [DONE] {elapsed:.1f}s, {len(cycles)} cycles, maxpos={max_seen_positions}")

    return _metrics(cycles, equity_curve, total_trades, df, balance, initial_balance)


def _metrics(cycles, equity_curve, total_trades, df, final_balance, initial_balance):
    if not cycles:
        return {"error": "no cycles closed"}

    wins   = [c for c in cycles if c["pnl"] > 0]
    losses = [c for c in cycles if c["pnl"] < 0]
    gp = sum(c["pnl"] for c in wins)
    gl = abs(sum(c["pnl"] for c in losses))

    eq_vals = [e["equity"] for e in equity_curve]
    peak = eq_vals[0]
    max_dd = 0.0
    for v in eq_vals:
        peak = max(peak, v)
        dd = (v - peak) / peak if peak > 0 else 0.0
        max_dd = min(max_dd, dd)

    rets = np.diff(np.array(eq_vals)) / np.array(eq_vals[:-1])
    sharpe = (rets.mean() / rets.std() * np.sqrt(288 * 252)) if rets.std() > 0 else 0.0
    span_days = max((df.iloc[-1]["time"] - df.iloc[0]["time"]).total_seconds() / 86400, 1e-6)

    exits_by_reason = {}
    for c in cycles:
        r = c.get("exit_reason", "UNKNOWN")
        exits_by_reason[r] = exits_by_reason.get(r, 0) + 1

    return {
        "total_cycles":     len(cycles),
        "winning_cycles":   len(wins),
        "losing_cycles":    len(losses),
        "win_rate":         len(wins) / len(cycles),
        "gross_profit":     gp,
        "gross_loss":       gl,
        "profit_factor":    (gp / gl) if gl > 0 else float("inf"),
        "avg_win":          np.mean([c["pnl"] for c in wins]) if wins else 0.0,
        "avg_loss":         np.mean([c["pnl"] for c in losses]) if losses else 0.0,
        "net_profit":       final_balance - initial_balance,
        "final_balance":    final_balance,
        "max_drawdown":     max_dd,
        "worst_basket":     min(c["pnl"] for c in cycles),
        "best_basket":      max(c["pnl"] for c in cycles),
        "total_trades":     total_trades,
        "avg_hold_bars":    np.mean([c["bars"] for c in cycles]),
        "max_hold_bars":    max(c["bars"] for c in cycles),
        "trades_per_day":   total_trades / span_days,
        "cycles_per_day":   len(cycles) / span_days,
        "sharpe":           sharpe,
        "span_days":        span_days,
        "exits_by_reason":  exits_by_reason,
    }