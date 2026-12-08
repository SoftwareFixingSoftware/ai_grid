"""Shared exit decision logic — v2.3.

Changes vs v2.2:
  * Absolute basket loss cap (emergency_basket_loss) — cuts tail at -$2.50
  * Wider profit floor — lets winners run to $3-5 instead of stopping at $1.50
  * Equity DD emergency loosened (backup only, not primary)
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExitConfig:
    # Profit floor ladder — WIDER in v2.3
    floor_first_trigger: float = 3.00
    floor_first_floor:   float = 2.00
    floor_step:          float = 1.00
    floor_min_exit:      float = 0.50

    # Equalize exit
    equalize_exit_usd:   float = 0.50
    equalize_min_net:    float = 0.005

    # Shrinking timer
    soft_timer_bars:     int   = 4
    hard_timer_bars:     int   = 12
    timer_start_target:  float = 3.00
    timer_min_target:    float = 1.00

    # Hard stops
    min_hold_bars:          int   = 2
    max_hold_bars:          int   = 48
    emergency_basket_loss:  float = 2.50   # NEW: absolute basket loss cap
    emergency_dd:           float = -0.15  # looser backup
    emergency_positions:    int   = 10     # higher backup


def exit_config_from_dict(cfg: dict) -> ExitConfig:
    return ExitConfig(
        floor_first_trigger=float(cfg.get("floor_first_trigger", 3.0)),
        floor_first_floor=float(cfg.get("floor_first_floor", 2.0)),
        floor_step=float(cfg.get("floor_step", 1.0)),
        floor_min_exit=float(cfg.get("floor_min_exit", 0.50)),
        equalize_exit_usd=float(cfg.get("equalize_exit_usd", 0.50)),
        equalize_min_net=float(cfg.get("equalize_min_net", 0.005)),
        soft_timer_bars=int(cfg.get("soft_timer_bars", 4)),
        hard_timer_bars=int(cfg.get("hard_timer_bars", 12)),
        timer_start_target=float(cfg.get("timer_start_target", 3.0)),
        timer_min_target=float(cfg.get("timer_min_target", 1.0)),
        min_hold_bars=int(cfg.get("min_hold_bars", 2)),
        max_hold_bars=int(cfg.get("max_hold_bars", 48)),
        emergency_basket_loss=float(cfg.get("emergency_basket_loss", 2.50)),
        emergency_dd=float(cfg.get("emergency_dd", -0.15)),
        emergency_positions=int(cfg.get("emergency_positions", 10)),
    )


def compute_profit_floor(peak_pnl: float, cfg: ExitConfig) -> float:
    if peak_pnl < cfg.floor_first_trigger:
        return 0.0
    steps = int((peak_pnl - cfg.floor_first_trigger) / cfg.floor_step)
    return cfg.floor_first_floor + steps * cfg.floor_step


def timer_target(age_bars: int, cfg: ExitConfig) -> float:
    if age_bars < cfg.soft_timer_bars:
        return -1.0
    if age_bars >= cfg.hard_timer_bars:
        return cfg.timer_min_target
    frac = (age_bars - cfg.soft_timer_bars) / (cfg.hard_timer_bars - cfg.soft_timer_bars)
    return cfg.timer_start_target + (cfg.timer_min_target - cfg.timer_start_target) * frac


def evaluate_exit(
    basket_pnl: float,
    peak_pnl: float,
    net_lots: float,
    open_positions: int,
    bars_in_trade: int,
    drawdown: float,
    model_action: int,
    cfg: ExitConfig,
) -> Optional[str]:
    """Priority: TIMEOUT > EMERGENCY(basket) > EMERGENCY(dd) > MODEL > EQUALIZE > FLOOR > TIMER"""

    # 1. Hard timeout
    if bars_in_trade >= cfg.max_hold_bars:
        return "TIMEOUT"

    # 2. NEW v2.3: absolute basket loss cap — this is the tail-cut
    if basket_pnl <= -cfg.emergency_basket_loss:
        return "EMERGENCY"

    # 3. Backup emergency: extreme equity DD with many positions
    if open_positions >= cfg.emergency_positions and drawdown < cfg.emergency_dd:
        return "EMERGENCY"

    # 4. Model wants close AND we're profitable
    if (model_action == 3
            and bars_in_trade >= cfg.min_hold_bars
            and basket_pnl >= cfg.floor_min_exit):
        return "MODEL"

    # 5. Equalize exit — balanced basket in profit
    if abs(net_lots) < cfg.equalize_min_net and basket_pnl >= cfg.equalize_exit_usd:
        return "EQUALIZE"

    # 6. Profit floor ladder
    floor = compute_profit_floor(peak_pnl, cfg)
    if floor > 0 and basket_pnl <= floor and basket_pnl >= cfg.floor_min_exit:
        return "FLOOR"

    # 7. Shrinking timer
    tgt = timer_target(bars_in_trade, cfg)
    if tgt > 0 and basket_pnl >= tgt:
        return "TIMER"

    return None