import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


# ════════════════════════════════════════════════════════════
# BLACK-SCHOLES HELPERS
# ════════════════════════════════════════════════════════════

def bs_price(S, K, T, r, sigma, option_type='call'):
    if T <= 0:
        if option_type == 'call':
            return float(max(S - K, 0))
        else:
            return float(max(K - S, 0))
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option_type == 'call':
        return float(S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2))
    else:
        return float(K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1))


def bs_delta(S, K, T, r, sigma, option_type='call'):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    if option_type == 'call':
        return float(norm.cdf(d1))
    else:
        return float(norm.cdf(d1) - 1)


def bs_gamma(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))


def bs_theta(S, K, T, r, sigma, option_type='call'):
    """Daily theta — option value lost per day."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option_type == 'call':
        theta = (-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T))
                 - r*K*np.exp(-r*T)*norm.cdf(d2))
    else:
        theta = (-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T))
                 + r*K*np.exp(-r*T)*norm.cdf(-d2))
    return float(theta / 252)    # daily theta


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 1: Simulate GBM stock path
# ════════════════════════════════════════════════════════════

def simulate_stock_path(S0, T, r, sigma, n_steps, seed=42):
    """
    Simulate one stock price path.
    Returns array of prices, one per time step.
    """
    np.random.seed(seed)
    dt     = T / n_steps
    prices = np.zeros(n_steps + 1)
    prices[0] = S0

    for t in range(1, n_steps + 1):
        Z = np.random.standard_normal()
        prices[t] = prices[t-1] * np.exp(
            (r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z
        )

    return prices


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 2: Delta hedging simulation
# ════════════════════════════════════════════════════════════

def delta_hedge_simulation(S0, K, T, r, sigma,
                           option_type='call',
                           rebalance_frequency=1,
                           n_steps=252,
                           seed=42):
    """
    Simulate delta hedging a sold option over its lifetime.

    We SOLD the option so we received premium upfront.
    We hedge by buying/selling stock to stay delta neutral.
    At expiry we settle the option and close the stock position.

    rebalance_frequency : 1=daily, 5=weekly, 10=biweekly

    Returns a DataFrame with full simulation log.
    """

    dt     = T / n_steps
    prices = simulate_stock_path(S0, T, r, sigma, n_steps, seed=seed)

    # Initial option price received (we sold it)
    initial_option_price = bs_price(S0, K, T, r, sigma, option_type)

    # ── Initialize tracking variables ──
    cash_account  = initial_option_price   # start with premium received
    stock_holding = 0.0                    # shares held for hedging
    total_cost    = 0.0                    # cumulative hedging cost

    log = []

    for t in range(n_steps + 1):
        S       = prices[t]
        T_left  = T - t*dt
        T_left  = max(T_left, 1e-10)     # avoid exactly zero

        # Current option value and Greeks
        opt_val = bs_price(S, K, T_left, r, sigma, option_type)
        delta   = bs_delta(S, K, T_left, r, sigma, option_type)
        gamma   = bs_gamma(S, K, T_left, r, sigma)
        theta   = bs_theta(S, K, T_left, r, sigma, option_type)

        # ── Rebalance on schedule ──
        rebalance = (t % rebalance_frequency == 0)
        shares_traded = 0.0

        if rebalance:
            # We sold the option so our delta exposure is -delta
            # We need to hold +delta shares to neutralize
            target_holding = delta
            shares_traded  = target_holding - stock_holding
            cost_of_trade  = shares_traded * S

            cash_account  -= cost_of_trade     # pay for stock purchased
            stock_holding  = target_holding
            total_cost    += abs(cost_of_trade)

        # ── PnL attribution ──
        if t > 0:
            dS = S - prices[t-1]
            # Gamma PnL: gain from convexity of option
            # We are SHORT option so we LOSE when stock moves
            gamma_pnl = -0.5 * gamma * dS**2
            # Theta PnL: time decay works FOR us (sold option)
            theta_pnl = -theta    # negative theta = we gain from decay
            # Delta PnL: our stock hedge gains/loses
            delta_pnl = stock_holding * dS
        else:
            gamma_pnl = theta_pnl = delta_pnl = 0.0

        # Portfolio value = cash + stock value - option liability
        portfolio_value = cash_account + stock_holding*S - opt_val

        log.append({
            'step'            : t,
            'stock_price'     : round(S, 4),
            'option_value'    : round(opt_val, 4),
            'delta'           : round(delta, 4),
            'gamma'           : round(gamma, 6),
            'theta_daily'     : round(theta, 6),
            'stock_holding'   : round(stock_holding, 4),
            'cash_account'    : round(cash_account, 4),
            'portfolio_value' : round(portfolio_value, 4),
            'delta_pnl'       : round(delta_pnl, 4),
            'gamma_pnl'       : round(gamma_pnl, 4),
            'theta_pnl'       : round(theta_pnl, 4),
            'shares_traded'   : round(shares_traded, 4),
            'rebalanced'      : rebalance
        })

    df = pd.DataFrame(log)

    # Final hedging error: how far from zero is our portfolio
    # Perfect hedging would give exactly zero at expiry
    final_error = df['portfolio_value'].iloc[-1]

    return df, final_error, initial_option_price


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 3: Compare rebalancing frequencies
# ════════════════════════════════════════════════════════════

def compare_frequencies(S0, K, T, r, sigma,
                        option_type='call', n_simulations=200):
    """
    Run many simulations at each rebalancing frequency.
    Show how hedging error distribution widens with less frequent rebalancing.
    """

    frequencies = {
        'Daily (1)'    : 1,
        'Weekly (5)'   : 5,
        'Biweekly (10)': 10,
        'Monthly (21)' : 21
    }

    results = {}

    for name, freq in frequencies.items():
        errors = []
        for seed in range(n_simulations):
            _, error, _ = delta_hedge_simulation(
                S0, K, T, r, sigma,
                option_type=option_type,
                rebalance_frequency=freq,
                seed=seed
            )
            errors.append(error)
        results[name] = errors
        mean_err = np.mean(np.abs(errors))
        std_err  = np.std(errors)
        print(f"{name:20s}: Mean |error| = {mean_err:.4f}  "
              f"Std = {std_err:.4f}")

    return results


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 4: High vol vs low vol comparison
# This is your KEY INSIGHT for interviews
# ════════════════════════════════════════════════════════════

def vol_regime_comparison(S0, K, T, r, n_simulations=200):
    """
    Show that rebalancing frequency matters much more
    in high volatility regimes than low volatility regimes.

    This is the finding you present in interviews.
    """

    print("\n" + "="*55)
    print("HEDGING ERROR: LOW VOL vs HIGH VOL REGIMES")
    print("="*55)

    for vol_label, sigma in [("Low Vol (σ=10%)", 0.10),
                              ("High Vol (σ=40%)", 0.40)]:
        print(f"\n{vol_label}")
        print("-"*45)
        for freq_label, freq in [("Daily", 1), ("Weekly", 5)]:
            errors = []
            for seed in range(n_simulations):
                _, error, _ = delta_hedge_simulation(
                    S0, K, T, r, sigma,
                    rebalance_frequency=freq,
                    seed=seed
                )
                errors.append(error)
            mean_err = np.mean(np.abs(errors))
            print(f"  {freq_label:8s}: Mean |error| = {mean_err:.4f}")


# ════════════════════════════════════════════════════════════
# PLOTTING
# ════════════════════════════════════════════════════════════

def plot_single_simulation(df, S0, K):
    """Plot the full lifecycle of one hedging simulation."""

    fig, axes = plt.subplots(4, 1, figsize=(14, 16))

    # Plot 1: Stock price path
    axes[0].plot(df['step'], df['stock_price'],
                 'b-', linewidth=1.5)
    axes[0].axhline(y=K, color='red', linestyle='--',
                    linewidth=1, label=f'Strike K={K}')
    axes[0].set_title('Stock Price Path')
    axes[0].set_ylabel('Price')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Delta over time
    axes[1].plot(df['step'], df['delta'],
                 'g-', linewidth=1.5)
    axes[1].plot(df['step'], df['stock_holding'],
                 'r--', linewidth=1.5, label='Actual holding')
    axes[1].set_title('Delta vs Actual Stock Holding')
    axes[1].set_ylabel('Delta / Shares')
    axes[1].legend(['Target Delta', 'Actual Holding'])
    axes[1].grid(True, alpha=0.3)

    # Plot 3: PnL attribution
    axes[2].plot(df['step'], df['delta_pnl'].cumsum(),
                 label='Cumulative Delta PnL', linewidth=1.5)
    axes[2].plot(df['step'], df['gamma_pnl'].cumsum(),
                 label='Cumulative Gamma PnL', linewidth=1.5)
    axes[2].plot(df['step'], df['theta_pnl'].cumsum(),
                 label='Cumulative Theta PnL', linewidth=1.5)
    axes[2].axhline(y=0, color='black', linewidth=0.8)
    axes[2].set_title('PnL Attribution — Cumulative')
    axes[2].set_ylabel('PnL')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Plot 4: Portfolio value (hedging error over time)
    axes[3].plot(df['step'], df['portfolio_value'],
                 'purple', linewidth=1.5)
    axes[3].axhline(y=0, color='black', linestyle='--',
                    linewidth=1, label='Perfect hedge = 0')
    axes[3].set_title('Portfolio Value (Hedging Error) — Should Stay Near Zero')
    axes[3].set_ylabel('Portfolio Value')
    axes[3].set_xlabel('Trading Days')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('delta_hedge_simulation.png',
                dpi=150, bbox_inches='tight')
    plt.show()


def plot_frequency_comparison(results):
    """Distribution of hedging errors across frequencies."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    colors = ['green', 'blue', 'orange', 'red']

    for idx, (name, errors) in enumerate(results.items()):
        axes[idx].hist(errors, bins=40, color=colors[idx],
                       alpha=0.7, edgecolor='black')
        axes[idx].axvline(x=0, color='black',
                          linewidth=2, linestyle='--')
        axes[idx].axvline(x=np.mean(errors), color='red',
                          linewidth=1.5, linestyle='-',
                          label=f'Mean={np.mean(errors):.3f}')
        axes[idx].set_title(f'{name}\nStd = {np.std(errors):.4f}')
        axes[idx].set_xlabel('Hedging Error at Expiry')
        axes[idx].set_ylabel('Frequency')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.suptitle('Hedging Error Distribution by Rebalancing Frequency',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('frequency_comparison.png',
                dpi=150, bbox_inches='tight')
    plt.show()


# ════════════════════════════════════════════════════════════
# RUN EVERYTHING
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":

    S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

    # ── Single simulation — full detail ───────────────────
    print("="*55)
    print("SINGLE SIMULATION — DAILY REBALANCING")
    print("="*55)

    df, final_error, premium = delta_hedge_simulation(
        S0, K, T, r, sigma,
        option_type='call',
        rebalance_frequency=1,
        seed=42
    )

    print(f"Premium received    : {premium:.4f}")
    print(f"Final hedging error : {final_error:.4f}")
    print(f"Error as % of premium: {final_error/premium*100:.2f}%")
    print(f"\nPnL Attribution (cumulative):")
    print(f"  Delta PnL : {df['delta_pnl'].sum():.4f}")
    print(f"  Gamma PnL : {df['gamma_pnl'].sum():.4f}")
    print(f"  Theta PnL : {df['theta_pnl'].sum():.4f}")
    print(f"  Total     : {df[['delta_pnl','gamma_pnl','theta_pnl']].sum().sum():.4f}")

    plot_single_simulation(df, S0, K)

    # ── Frequency comparison ──────────────────────────────
    print("\n" + "="*55)
    print("REBALANCING FREQUENCY COMPARISON (200 simulations)")
    print("="*55)

    results = compare_frequencies(S0, K, T, r, sigma,
                                  n_simulations=200)
    plot_frequency_comparison(results)

    # ── The key interview insight ─────────────────────────
    vol_regime_comparison(S0, K, T, r, n_simulations=200)