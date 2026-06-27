import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


# ════════════════════════════════════════════════════════════
# BLACK-SCHOLES PRICER (copied here for self-containment)
# ════════════════════════════════════════════════════════════

def bs_price(S, K, T, r, sigma, option_type='call'):
    if T <= 0 or sigma <= 0:
        if option_type == 'call':
            return max(S - K, 0)
        else:
            return max(K - S, 0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option_type == 'call':
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)


# ════════════════════════════════════════════════════════════
# CORE CLASS: Option Leg
# ════════════════════════════════════════════════════════════

class OptionLeg:
    """
    Represents a single option position.

    quantity : +1 means bought, -1 means sold
    option_type : 'call' or 'put'
    """
    def __init__(self, S, K, T, r, sigma,
                 option_type='call', quantity=1):
        self.K           = K
        self.option_type = option_type
        self.quantity    = quantity
        self.premium     = bs_price(S, K, T, r, sigma, option_type)

    def payoff_at_expiry(self, S_T):
        """Raw payoff at expiry for a range of stock prices."""
        if self.option_type == 'call':
            intrinsic = np.maximum(S_T - self.K, 0)
        else:
            intrinsic = np.maximum(self.K - S_T, 0)
        return self.quantity * intrinsic

    def net_profit(self, S_T):
        """Payoff minus the premium paid/received."""
        return self.payoff_at_expiry(S_T) - self.quantity * self.premium


# ════════════════════════════════════════════════════════════
# CORE CLASS: Strategy — collection of legs
# ════════════════════════════════════════════════════════════

class OptionsStrategy:
    """
    A collection of option legs forming a strategy.
    Calculates combined payoff and plots P&L diagram.
    """
    def __init__(self, name):
        self.name = name
        self.legs = []

    def add_leg(self, leg):
        self.legs.append(leg)

    def total_premium(self):
        """Net premium: positive means you paid, negative means you received."""
        return sum(leg.quantity * leg.premium for leg in self.legs)

    def total_payoff(self, S_T):
        """Combined payoff across all legs at expiry."""
        return sum(leg.payoff_at_expiry(S_T) for leg in self.legs)

    def total_profit(self, S_T):
        """Combined profit = payoff minus net premium paid."""
        return self.total_payoff(S_T) - self.total_premium()

    def breakeven_points(self, S_range):
        """Find stock prices where profit = 0."""
        profits = self.total_profit(S_range)
        # Find where profit crosses zero
        breakevens = []
        for i in range(len(profits) - 1):
            if profits[i] * profits[i+1] < 0:   # sign change = zero crossing
                # Linear interpolation for precision
                be = S_range[i] - profits[i] * (
                    S_range[i+1] - S_range[i]
                ) / (profits[i+1] - profits[i])
                breakevens.append(round(be, 2))
        return breakevens

    def max_profit(self, S_range):
        profits = self.total_profit(S_range)
        return np.max(profits)

    def max_loss(self, S_range):
        profits = self.total_profit(S_range)
        return np.min(profits)

    def plot(self, S_current, S_range=None):
        if S_range is None:
            S_range = np.linspace(S_current * 0.6,
                                  S_current * 1.4, 500)

        profits = self.total_profit(S_range)
        breakevens = self.breakeven_points(S_range)

        fig, ax = plt.subplots(figsize=(12, 7))

        # Fill profit and loss zones
        ax.fill_between(S_range, profits, 0,
                        where=(profits >= 0),
                        alpha=0.2, color='green', label='Profit zone')
        ax.fill_between(S_range, profits, 0,
                        where=(profits < 0),
                        alpha=0.2, color='red', label='Loss zone')

        # Main P&L line
        ax.plot(S_range, profits, 'b-', linewidth=2.5)

        # Zero line
        ax.axhline(y=0, color='black', linewidth=1, linestyle='-')

        # Current stock price
        ax.axvline(x=S_current, color='gray', linewidth=1.5,
                   linestyle='--', label=f'Current price = {S_current}')

        # Breakeven points
        for be in breakevens:
            ax.axvline(x=be, color='orange', linewidth=1.5,
                       linestyle=':', label=f'Breakeven = {be}')

        # Max profit and loss annotations
        mp = self.max_profit(S_range)
        ml = self.max_loss(S_range)
        net_p = self.total_premium()

        ax.set_xlabel('Stock Price at Expiry', fontsize=12)
        ax.set_ylabel('Profit / Loss', fontsize=12)
        ax.set_title(f'{self.name} — P&L at Expiry', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # Summary box
        summary = (f"Net Premium: {net_p:.2f}\n"
                   f"Max Profit : {mp:.2f}\n"
                   f"Max Loss   : {ml:.2f}\n"
                   f"Breakevens : {breakevens}")
        ax.text(0.02, 0.97, summary,
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=10)

        plt.tight_layout()
        plt.savefig(f'{self.name.lower().replace(" ","_")}.png',
                    dpi=150, bbox_inches='tight')
        plt.show()


# ════════════════════════════════════════════════════════════
# STRATEGY BUILDERS
# ════════════════════════════════════════════════════════════

def covered_call(S, T, r, sigma, call_strike):
    """
    Long stock + Short call above current price.
    Earn premium, cap your upside.
    """
    strategy = OptionsStrategy("Covered Call")

    # Long stock: payoff is simply S_T - S (profit/loss on stock)
    # We model this as a synthetic: it's not an option but we handle it manually
    # We add a custom leg class below
    class StockLeg:
        def __init__(self, buy_price):
            self.buy_price = buy_price
            self.premium   = buy_price    # cost = purchase price
            self.quantity  = 1

        def payoff_at_expiry(self, S_T):
            return S_T   # stock is worth S_T at expiry

        def net_profit(self, S_T):
            return S_T - self.buy_price

    strategy.legs.append(StockLeg(S))

    # Short call (quantity = -1 means sold)
    call = OptionLeg(S, call_strike, T, r, sigma,
                     option_type='call', quantity=-1)
    strategy.add_leg(call)

    return strategy


def straddle(S, T, r, sigma):
    """
    Long call + Long put at same ATM strike.
    Profit from big move in either direction.
    """
    strategy = OptionsStrategy("Straddle")

    call = OptionLeg(S, S, T, r, sigma, option_type='call', quantity=1)
    put  = OptionLeg(S, S, T, r, sigma, option_type='put',  quantity=1)

    strategy.add_leg(call)
    strategy.add_leg(put)

    return strategy


def iron_condor(S, T, r, sigma,
                put_buy_strike, put_sell_strike,
                call_sell_strike, call_buy_strike):
    """
    Sell a put spread + Sell a call spread.
    Profit if stock stays in the middle range.

    Put side  : Buy lower put, Sell higher put
    Call side : Sell lower call, Buy higher call

    Example with S=100:
        put_buy_strike   = 85   ← buy this (protection)
        put_sell_strike  = 90   ← sell this (collect premium)
        call_sell_strike = 110  ← sell this (collect premium)
        call_buy_strike  = 115  ← buy this (protection)
    """
    strategy = OptionsStrategy("Iron Condor")

    strategy.add_leg(OptionLeg(S, put_buy_strike,   T, r, sigma,
                                'put',  quantity=1))    # buy put (protection)
    strategy.add_leg(OptionLeg(S, put_sell_strike,  T, r, sigma,
                                'put',  quantity=-1))   # sell put (premium)
    strategy.add_leg(OptionLeg(S, call_sell_strike, T, r, sigma,
                                'call', quantity=-1))   # sell call (premium)
    strategy.add_leg(OptionLeg(S, call_buy_strike,  T, r, sigma,
                                'call', quantity=1))    # buy call (protection)

    return strategy


def bull_call_spread(S, T, r, sigma,
                     lower_strike, upper_strike):
    """
    Buy call at lower strike, sell call at upper strike.
    Cheaper than naked call. Profit capped at upper strike.
    """
    strategy = OptionsStrategy("Bull Call Spread")

    strategy.add_leg(OptionLeg(S, lower_strike, T, r, sigma,
                                'call', quantity=1))    # buy call
    strategy.add_leg(OptionLeg(S, upper_strike, T, r, sigma,
                                'call', quantity=-1))   # sell call

    return strategy


# ════════════════════════════════════════════════════════════
# RUN EVERYTHING
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":

    S, T, r, sigma = 100, 1.0, 0.05, 0.2
    S_range = np.linspace(60, 140, 500)

    # ── Strategy 1: Covered Call ──────────────────────────
    print("=" * 55)
    print("COVERED CALL")
    print("=" * 55)
    cc = covered_call(S, T, r, sigma, call_strike=110)
    print(f"Net Premium Received : {-cc.total_premium():.2f}")
    print(f"Max Profit           : {cc.max_profit(S_range):.2f}")
    print(f"Max Loss             : {cc.max_loss(S_range):.2f}")
    print(f"Breakevens           : {cc.breakeven_points(S_range)}")
    cc.plot(S, S_range)

    # ── Strategy 2: Straddle ──────────────────────────────
    print("\n" + "=" * 55)
    print("STRADDLE")
    print("=" * 55)
    st = straddle(S, T, r, sigma)
    print(f"Net Premium Paid : {st.total_premium():.2f}")
    print(f"Max Profit       : unlimited (theoretically)")
    print(f"Max Loss         : {st.max_loss(S_range):.2f}")
    print(f"Breakevens       : {st.breakeven_points(S_range)}")
    st.plot(S, S_range)

    # ── Strategy 3: Iron Condor ───────────────────────────
    print("\n" + "=" * 55)
    print("IRON CONDOR")
    print("=" * 55)
    ic = iron_condor(S, T, r, sigma,
                     put_buy_strike=85,  put_sell_strike=90,
                     call_sell_strike=110, call_buy_strike=115)
    print(f"Net Premium Received : {-ic.total_premium():.2f}")
    print(f"Max Profit           : {ic.max_profit(S_range):.2f}")
    print(f"Max Loss             : {ic.max_loss(S_range):.2f}")
    print(f"Breakevens           : {ic.breakeven_points(S_range)}")
    ic.plot(S, S_range)

    # ── Strategy 4: Bull Call Spread ──────────────────────
    print("\n" + "=" * 55)
    print("BULL CALL SPREAD")
    print("=" * 55)
    bcs = bull_call_spread(S, T, r, sigma,
                           lower_strike=100, upper_strike=115)
    print(f"Net Premium Paid : {bcs.total_premium():.2f}")
    print(f"Max Profit       : {bcs.max_profit(S_range):.2f}")
    print(f"Max Loss         : {bcs.max_loss(S_range):.2f}")
    print(f"Breakevens       : {bcs.breakeven_points(S_range)}")
    bcs.plot(S, S_range)