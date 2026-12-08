import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class GridHedgeEnv(gym.Env):
    def __init__(self, df, initial_balance=1000.0):
        super(GridHedgeEnv, self).__init__()

        self.df = df.reset_index(drop=True)
        self.current_step = 0
        self.initial_balance = initial_balance

        self.action_space = spaces.Discrete(4)  # 0:Hold, 1:Add Grid, 2:Hedge, 3:Close
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance

        self.positions = []
        self.hedged = False
        self.time_in_trade = 0
        self.basket_pnl = 0.0

        return self._get_observation(), {}

    def step(self, action):
        current_price = self.df.iloc[self.current_step]['close']
        old_equity = self.equity

        self._take_action(action, current_price)
        self.current_step += 1

        # Force close at end of data OR every 1000 steps (shorter episodes)
        done = self.current_step >= len(self.df) - 1 or self.current_step >= 1000
        if done:
            self.balance += self.basket_pnl
            self._close_basket()
            return self._get_observation(), 0, True, False, {}

        next_price = self.df.iloc[self.current_step]['close']
        self._update_pnl(next_price)

        # Dense reward: change in equity, normalized
        reward = (self.equity - old_equity) / self.initial_balance

        # Penalty for holding too long
        if self.time_in_trade > 100:
            reward -= 0.001

        # Blow-up penalty (30% drawdown = done)
        if self.equity <= self.initial_balance * 0.70:
            reward -= 5.0
            done = True

        return self._get_observation(), reward, done, False, {}

    def _take_action(self, action, price):
        if action == 1:  # Add Grid
            if not self.positions:
                direction = 'buy' if self.df.iloc[self.current_step]['EMA_Fast_Diff'] > 0 else 'sell'
            else:
                direction = self.positions[0]['type']

            if len(self.positions) < 10 and not self.hedged:
                self.positions.append({'type': direction, 'entry': price, 'lots': 0.01})
                self.time_in_trade = max(1, self.time_in_trade)

        elif action == 2:  # Hedge
            if self.positions and not self.hedged:
                buy_lots = sum(p['lots'] for p in self.positions if p['type'] == 'buy')
                sell_lots = sum(p['lots'] for p in self.positions if p['type'] == 'sell')
                net_lots = buy_lots - sell_lots

                if abs(net_lots) > 1e-9:
                    hedge_dir = 'sell' if net_lots > 0 else 'buy'
                    self.positions.append({'type': hedge_dir, 'entry': price, 'lots': abs(net_lots)})
                    self.hedged = True
                    self.time_in_trade = 0

        elif action == 3:  # Close
            if self.positions:
                self.balance += self.basket_pnl
                self._close_basket()

    def _close_basket(self):
        self.positions = []
        self.basket_pnl = 0.0
        self.hedged = False
        self.time_in_trade = 0

    def _update_pnl(self, price):
        if self.positions:
            self.time_in_trade += 1
            self.basket_pnl = 0.0
            for pos in self.positions:
                # XAUUSD contract: ~100 oz per lot. 0.01 lots = 1 oz, so $1 price move = $1 PnL
                if pos['type'] == 'buy':
                    self.basket_pnl += (price - pos['entry']) * (pos['lots'] / 0.01) * 100
                else:
                    self.basket_pnl += (pos['entry'] - price) * (pos['lots'] / 0.01) * 100

            self.equity = self.balance + self.basket_pnl
            self.peak_equity = max(self.peak_equity, self.equity)
        else:
            self.basket_pnl = 0.0

    def _get_observation(self):
        row = self.df.iloc[self.current_step]
        buy_lots = sum(p['lots'] for p in self.positions if p['type'] == 'buy')
        sell_lots = sum(p['lots'] for p in self.positions if p['type'] == 'sell')
        net_lots = buy_lots - sell_lots

        pnl_pct = self.basket_pnl / self.initial_balance if self.initial_balance > 0 else 0
        drawdown_pct = (self.equity - self.peak_equity) / self.peak_equity if self.peak_equity > 0 else 0
        margin_level = (self.equity / self.initial_balance) * 100 if self.initial_balance > 0 else 100

        return np.array([
            row.get('ATR_Ratio', 1.0),
            row.get('ADX', 20.0),
            row.get('RSI', 50.0),
            row.get('EMA_Fast_Diff', 0.0),
            pnl_pct,
            drawdown_pct,
            self.time_in_trade,
            net_lots,
            row.get('Spread_Ratio', 0.05),
            margin_level
        ], dtype=np.float32)