import pandas as pd
import numpy as np


def get_contract_size(symbol: str) -> float:
    sym = symbol.upper()
    if 'XAU' in sym or 'GOLD' in sym: return 100.0
    if 'XAG' in sym or 'SILVER' in sym: return 5000.0
    if 'BTC' in sym or 'ETH' in sym:   return 1.0
    if 'XTI' in sym or 'OIL' in sym:   return 1000.0
    return 100000.0

def pip_size(digits: int) -> float:
    if digits == 2: return 0.01    # gold / 2-digit brokers
    if digits == 3: return 0.01    # JPY
    if digits in (4, 5): return 0.0001
    return 0.0001


def generate_features_and_labels(df, contract_size=100000.0, initial_balance=1000.0,
                                  grid_step_pips=1.5, digits=5,
                                  pullback_hedge_pips=6.0,
                                  max_hold_bars=48,
                                  min_hold_bars=2,
                                  max_hedges_per_cycle=3):
    """
    Simulates grid/hedge logic with pullback-based hedge (MQL5 InpReverseSteps).
    Hedges are capped per cycle to keep position count within model training range.
    Labels: 0=Hold, 1=AddGrid, 2=Hedge, 3=Close
    """
    required = ['close', 'ATR_Ratio', 'ADX', 'RSI', 'EMA_Fast_Diff', 'Spread_Ratio']
    for col in required:
        if col not in df:
            df[col] = 0.0

    for col in ['basket_pnl', 'drawdown', 'time_in_trade', 'net_lots',
                'open_positions', 'pullback_pips']:
        df[col] = 0.0

    labels = []
    basket_pnl, drawdown, time_in_trade = 0.0, 0.0, 0
    net_lots, open_positions = 0.0, 0
    peak_equity, balance, position_count = initial_balance, initial_balance, 0
    last_grid_price = 0.0
    best_price = 0.0
    hedges_this_cycle = 0

    pip = pip_size(digits)
    grid_step_price = grid_step_pips * pip

    PROFIT_CLOSE_PCT   = 0.002
    DRAWDOWN_HEDGE_PCT = -0.02
    MAX_GRID_LEVELS    = 8

    for i in range(len(df)):
        row = df.iloc[i]
        price = float(row['close'])

        # Track best_price for reversal detection
        if open_positions > 0 and best_price > 0:
            if (net_lots > 0 and price > best_price) or (net_lots < 0 and price < best_price):
                best_price = price
        pullback_pips = abs(best_price - price) / pip if best_price > 0 and open_positions > 0 else 0.0

        # Save PRE-action state
        df.at[i, 'basket_pnl']     = basket_pnl
        df.at[i, 'drawdown']       = drawdown
        df.at[i, 'time_in_trade']  = time_in_trade
        df.at[i, 'net_lots']       = net_lots
        df.at[i, 'open_positions'] = open_positions
        df.at[i, 'pullback_pips']  = pullback_pips

        # Decide action
        action = 0
        if open_positions == 0:
            if row['ADX'] > 22 and abs(row['EMA_Fast_Diff']) > 0.15:
                action = 1
        else:
            pnl_pct = basket_pnl / initial_balance

            # Priority 1: hard timeout
            if time_in_trade >= max_hold_bars:
                action = 3
            # Priority 2: profit close (respect min_hold)
            elif (time_in_trade >= min_hold_bars
                  and pnl_pct > PROFIT_CLOSE_PCT
                  and (row['RSI'] > 65 or row['RSI'] < 35)):
                action = 3
            # Priority 3: hedge on REVERSAL — capped per cycle
            elif (pullback_pips >= pullback_hedge_pips
                  and position_count >= 2
                  and hedges_this_cycle < max_hedges_per_cycle):
                action = 2
            # Priority 4: hedge on deep drawdown — capped per cycle
            elif (drawdown < DRAWDOWN_HEDGE_PCT
                  and position_count >= 2
                  and hedges_this_cycle < max_hedges_per_cycle):
                action = 2
            # Priority 5: add grid with spacing
            elif (row['ADX'] > 20
                  and time_in_trade < max_hold_bars
                  and position_count < MAX_GRID_LEVELS
                  and abs(price - last_grid_price) >= grid_step_price):
                action = 1

        labels.append(action)

        # Apply action
        if action == 1:
            if open_positions == 0:
                best_price = price
            last_grid_price = price
            net_lots += 0.01 if net_lots >= 0 else -0.01
            position_count += 1
            open_positions += 1
            time_in_trade += 1

        elif action == 2:
            hedges_this_cycle += 1
            best_price = price
            # Hedge equalizes exposure: net_lots → 0 but positions stay open
            net_lots = 0.0

        elif action == 3:
            balance += basket_pnl
            basket_pnl, net_lots, open_positions, time_in_trade = 0.0, 0.0, 0, 0
            drawdown, position_count = 0.0, 0
            last_grid_price, best_price = 0.0, 0.0
            hedges_this_cycle = 0

        else:  # Hold
            if open_positions > 0:
                price_change = price - df.iloc[max(0, i - 1)]['close']
                basket_pnl += price_change * net_lots * contract_size
                equity = balance + basket_pnl
                peak_equity = max(peak_equity, equity)
                drawdown = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0
                time_in_trade += 1

    df['label'] = labels
    return df