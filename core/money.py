"""USD <-> account-currency conversion helpers.

JustMarkets Cent accounts denominate balance/equity/P&L in cents (USC).
All dollar thresholds in the config are in USD. Use these helpers so the
same config value means the same economic amount on both account types.
"""


def to_account_currency(usd_amount: float, usd_multiplier: float) -> float:
    """Convert a USD-denominated threshold into account-currency units.
    On a Cent account (multiplier 100), $20 -> 2000 USC.
    """
    return usd_amount * usd_multiplier


def from_account_currency(account_amount: float, usd_multiplier: float) -> float:
    """Convert account-currency P&L back to USD for display/reporting.
    On a Cent account, 2000 USC -> $20.
    """
    return account_amount / usd_multiplier


def format_money(account_amount: float, currency: str,
                 usd_multiplier: float) -> str:
    """Pretty string: '2,000.00 USC (approx $20.00)' on Cent, '$20.00' on USD."""
    if usd_multiplier == 1.0:
        return f"{account_amount:,.2f} {currency}"
    usd = from_account_currency(account_amount, usd_multiplier)
    return f"{account_amount:,.2f} {currency} (approx ${usd:,.2f})"