import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ── Import your Black-Scholes from Module 1 for comparison ──
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 1: Simulate stock price paths
# ════════════════════════════════════════════════════════════

def simulate_gbm_paths(S, T, r, sigma, n_paths, n_steps):
    """
    Simulate stock price paths using Geometric Brownian Motion.
    
    Parameters:
        S        : Initial stock price
        T        : Time to expiry in years
        r        : Risk-free rate
        sigma    : Volatility
        n_paths  : Number of simulation paths
        n_steps  : Number of time steps per path
    
    Returns:
        paths : array of shape (n_steps+1, n_paths)
                Each column is one simulated price path
    """
    dt = T / n_steps
    
    # Start every path at S
    paths = np.zeros((n_steps + 1, n_paths))
    paths[0] = S
    
    # At each time step, apply the GBM formula
    for t in range(1, n_steps + 1):
        Z = np.random.standard_normal(n_paths)   # one random shock per path
        paths[t] = paths[t-1] * np.exp(
            (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )
    
    return paths


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 2: Price European option (standard MC)
# ════════════════════════════════════════════════════════════

def mc_european_option(S, K, T, r, sigma, n_paths=10000,
                       n_steps=252, option_type='call'):
    """
    Price a European option using standard Monte Carlo.
    
    The option payoff depends only on the FINAL stock price.
    call payoff = max(S_T - K, 0)
    put  payoff = max(K - S_T, 0)
    """
    paths = simulate_gbm_paths(S, T, r, sigma, n_paths, n_steps)
    
    # Take only the final price of each path
    S_T = paths[-1]
    
    # Calculate payoff at expiry
    if option_type == 'call':
        payoffs = np.maximum(S_T - K, 0)
    else:
        payoffs = np.maximum(K - S_T, 0)
    
    # Discount average payoff back to today
    price = np.exp(-r * T) * np.mean(payoffs)
    std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_paths)
    
    return price, std_error


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 3: Antithetic variates (variance reduction)
# ════════════════════════════════════════════════════════════

def mc_antithetic(S, K, T, r, sigma, n_paths=10000,
                  n_steps=252, option_type='call'):
    """
    Price European option using antithetic variates.
    
    For each set of random numbers Z, we also use -Z.
    This creates pairs of negatively correlated paths.
    The average of each pair has much lower variance.
    """
    dt = T / n_steps
    
    # We generate n_paths/2 random paths, then mirror them
    half = n_paths // 2
    
    paths_pos = np.zeros((n_steps + 1, half))
    paths_neg = np.zeros((n_steps + 1, half))
    paths_pos[0] = S
    paths_neg[0] = S
    
    for t in range(1, n_steps + 1):
        Z = np.random.standard_normal(half)     # generate ONCE
        shock = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        
        paths_pos[t] = paths_pos[t-1] * np.exp(shock)    # original
        paths_neg[t] = paths_neg[t-1] * np.exp(          # mirror
            (r - 0.5 * sigma**2) * dt - sigma * np.sqrt(dt) * Z
        )
    
    S_T_pos = paths_pos[-1]
    S_T_neg = paths_neg[-1]
    
    if option_type == 'call':
        payoffs_pos = np.maximum(S_T_pos - K, 0)
        payoffs_neg = np.maximum(S_T_neg - K, 0)
    else:
        payoffs_pos = np.maximum(K - S_T_pos, 0)
        payoffs_neg = np.maximum(K - S_T_neg, 0)
    
    # Average each pair before taking the overall mean
    paired_payoffs = (payoffs_pos + payoffs_neg) / 2
    
    price = np.exp(-r * T) * np.mean(paired_payoffs)
    std_error = np.exp(-r * T) * np.std(paired_payoffs) / np.sqrt(half)
    
    return price, std_error


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 4: Convergence analysis
# ════════════════════════════════════════════════════════════

def convergence_analysis(S, K, T, r, sigma):
    """
    Show how MC price converges to BS price as n_paths increases.
    This visually proves the Law of Large Numbers.
    """
    bs_price = black_scholes_call(S, K, T, r, sigma)
    
    path_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]
    
    mc_prices    = []
    anti_prices  = []
    mc_errors    = []
    anti_errors  = []
    
    for n in path_counts:
        mc_p, mc_se     = mc_european_option(S, K, T, r, sigma,
                                             n_paths=n, option_type='call')
        anti_p, anti_se = mc_antithetic(S, K, T, r, sigma,
                                        n_paths=n, option_type='call')
        mc_prices.append(mc_p)
        anti_prices.append(anti_p)
        mc_errors.append(mc_se)
        anti_errors.append(anti_se)
    
    # ── Plot ──────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Price convergence
    ax1.semilogx(path_counts, mc_prices,   'b-o', label='Standard MC')
    ax1.semilogx(path_counts, anti_prices, 'r-o', label='Antithetic MC')
    ax1.axhline(y=bs_price, color='green', linestyle='--',
                linewidth=2, label=f'Black-Scholes = {bs_price:.4f}')
    ax1.set_xlabel('Number of Paths')
    ax1.set_ylabel('Option Price')
    ax1.set_title('MC Convergence to Black-Scholes Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Standard error comparison
    ax2.loglog(path_counts, mc_errors,   'b-o', label='Standard MC error')
    ax2.loglog(path_counts, anti_errors, 'r-o', label='Antithetic MC error')
    ax2.set_xlabel('Number of Paths')
    ax2.set_ylabel('Standard Error')
    ax2.set_title('Standard Error vs Number of Paths')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mc_convergence.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return path_counts, mc_prices, anti_prices, bs_price


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 5: Visualize sample paths
# ════════════════════════════════════════════════════════════

def plot_paths(S, T, r, sigma, n_paths=200, n_steps=252):
    """
    Plot a sample of simulated stock paths.
    This makes GBM visual and intuitive.
    """
    paths = simulate_gbm_paths(S, T, r, sigma, n_paths, n_steps)
    time_axis = np.linspace(0, T, n_steps + 1)
    
    plt.figure(figsize=(12, 6))
    plt.plot(time_axis, paths[:, :50], alpha=0.3, linewidth=0.8)
    plt.plot(time_axis, np.mean(paths, axis=1), 'r-',
             linewidth=2, label='Mean path')
    plt.axhline(y=S, color='black', linestyle='--',
                linewidth=1, label=f'Start = {S}')
    plt.xlabel('Time (years)')
    plt.ylabel('Stock Price')
    plt.title(f'Simulated GBM Paths (σ={sigma}, r={r})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('gbm_paths.png', dpi=150, bbox_inches='tight')
    plt.show()


# ════════════════════════════════════════════════════════════
# RUN EVERYTHING
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    
    S, K, T, r, sigma = 100, 100, 0.01, 0.05, 0.2
    
    for vol in [0.1, 0.3, 0.5, 1.0, 2.0]:
        price, _ = mc_european_option(100, 100, 1.0, 0.05, vol, n_paths=20000)
        bs = black_scholes_call(100, 100, 1.0, 0.05, vol)
        print(f"sigma={vol:.1f}  MC={price:.4f}  BS={bs:.4f}")
    
    print("=" * 55)
    print("BLACK-SCHOLES PRICE (exact)")
    print("=" * 55)
    bs = black_scholes_call(S, K, T, r, sigma)
    print(f"Call price : {bs:.4f}")
    
    print("\n" + "=" * 55)
    print("STANDARD MONTE CARLO")
    print("=" * 55)
    for n in [1000, 10000, 50000, 100000,]:
        price, se = mc_european_option(S, K, T, r, sigma,
                                       n_paths=n, option_type='call')
        print(f"n={n:>7,}  price={price:.4f}  "
              f"std_error={se:.4f}  "
              f"error_from_BS={abs(price-bs):.4f}")
    
    print("\n" + "=" * 55)
    print("ANTITHETIC VARIATES MC")
    print("=" * 55)
    for n in [1000, 10000, 50000, 100000]:
        price, se = mc_antithetic(S, K, T, r, sigma,
                                  n_paths=n, option_type='call')
        print(f"n={n:>7,}  price={price:.4f}  "
              f"std_error={se:.4f}  "
              f"error_from_BS={abs(price-bs):.4f}")
    
    print("\n" + "=" * 55)
    print("CONVERGENCE ANALYSIS — generating plots...")
    print("=" * 55)
    convergence_analysis(S, K, T, r, sigma)
    
    print("\nGenerating path visualization...")
    plot_paths(S, T, r, sigma)