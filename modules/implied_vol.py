import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from mpl_toolkits.mplot3d import Axes3D

# ════════════════════════════════════════════════════════════
# BLACK-SCHOLES HELPERS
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


def bs_vega(S, K, T, r, sigma):
    """Vega is same for calls and puts."""
    if T <= 0 or sigma <= 0:
        return 0
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T)


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 1: Implied Vol via Newton-Raphson
# ════════════════════════════════════════════════════════════

def implied_vol_newton(market_price, S, K, T, r,
                       option_type='call',
                       max_iterations=100,
                       tolerance=1e-6):
    """
    Find implied volatility using Newton-Raphson method.

    We want to find sigma such that:
        BS_price(sigma) = market_price

    Newton-Raphson update:
        sigma_new = sigma_old - (BS_price - market_price) / Vega

    Parameters:
        market_price : observed option price in the market
        tolerance    : how close is close enough (1e-6 = very precise)

    Returns:
        implied_vol  : the volatility implied by the market price
        iterations   : how many iterations it took
    """

    # Start with a reasonable initial guess
    sigma = 0.2

    for i in range(max_iterations):
        price = bs_price(S, K, T, r, sigma, option_type)
        vega  = bs_vega(S, K, T, r, sigma)

        price_error = price - market_price

        # If we're already close enough, stop
        if abs(price_error) < tolerance:
            return sigma, i+1

        # Guard against near-zero vega (algorithm breaks here)
        if abs(vega) < 1e-10:
            return None, i+1

        # Newton-Raphson update
        sigma = sigma - price_error / vega

        # Vol must stay positive and reasonable
        sigma = max(0.001, min(sigma, 10.0))

    return sigma, max_iterations


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 2: Implied Vol via Bisection (for comparison)
# ════════════════════════════════════════════════════════════

def implied_vol_bisection(market_price, S, K, T, r,
                          option_type='call',
                          tolerance=1e-6):
    """
    Find implied vol by bracketing and halving the interval.
    Slower than Newton-Raphson but more robust.
    Good to have as a fallback.
    """
    low, high = 0.001, 10.0

    for i in range(1000):
        mid = (low + high) / 2
        mid_price = bs_price(S, K, T, r, mid, option_type)

        if abs(mid_price - market_price) < tolerance:
            return mid, i+1

        if mid_price < market_price:
            low = mid
        else:
            high = mid

    return (low + high) / 2, 1000


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 3: Build the volatility smile
# ════════════════════════════════════════════════════════════

def build_vol_smile(S, T, r, true_vol=0.2):
    """
    Simulate a realistic vol smile.

    In reality you'd pull market prices from an API.
    Here we simulate market prices using a skewed vol
    (higher vol for low strikes = crash fear) then back
    out implied vols to show the smile emerges naturally.

    Real market vol smile is typically:
    - Higher IV for low strikes (put skew / crash fear)
    - Slightly higher IV for very high strikes
    - Lowest IV near ATM
    """

    strikes = np.linspace(70, 130, 25)

    # Simulate "true" market vols with a smile shape
    # This represents what the market actually prices in
    atm_vol   = true_vol
    skew      = -0.3    # negative = left skew (crash fear)
    curvature = 0.5     # smile curvature

    moneyness      = np.log(strikes / S)   # log(K/S)
    market_vols    = atm_vol + skew*moneyness + curvature*moneyness**2

    # Generate market prices using these skewed vols
    market_prices = [bs_price(S, k, T, r, v, 'call')
                     for k, v in zip(strikes, market_vols)]

    # Now back out implied vols from these market prices
    implied_vols = []
    for k, mp in zip(strikes, market_prices):
        iv, _ = implied_vol_newton(mp, S, k, T, r, 'call')
        implied_vols.append(iv if iv is not None else np.nan)

    return strikes, np.array(implied_vols), market_vols


# ════════════════════════════════════════════════════════════
# CORE FUNCTION 4: Build the full volatility surface (3D)
# ════════════════════════════════════════════════════════════

def build_vol_surface(S, r):
    """
    Build implied vol surface across strikes AND expiries.
    This is what trading desks maintain in real time.
    """

    strikes = np.linspace(70, 130, 20)
    expiries = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]  # in years

    surface = np.zeros((len(expiries), len(strikes)))

    for i, T in enumerate(expiries):
        for j, K in enumerate(strikes):

            # Realistic vol surface:
            # - Short expiry has steeper skew (near-term crash fear)
            # - Long expiry smile flattens out (uncertainty averages out)
            moneyness = np.log(K / S)
            base_vol  = 0.2
            skew      = -0.3 * (1 / (T + 0.1))    # skew flattens with time
            curvature = 0.4

            vol = base_vol + skew*moneyness + curvature*moneyness**2
            vol = max(0.05, vol)   # vol cannot be negative

            surface[i, j] = vol

    return strikes, expiries, surface


# ════════════════════════════════════════════════════════════
# PLOTTING
# ════════════════════════════════════════════════════════════

def plot_vol_smile(S, T, r):
    strikes, implied_vols, true_vols = build_vol_smile(S, T, r)

    plt.figure(figsize=(10, 6))
    plt.plot(strikes, implied_vols * 100, 'b-o',
             linewidth=2, markersize=5, label='Implied Vol (backed out)')
    plt.plot(strikes, true_vols * 100, 'r--',
             linewidth=2, label='True Market Vol (input)')
    plt.axvline(x=S, color='gray', linestyle='--', label=f'ATM (S={S})')
    plt.xlabel('Strike Price')
    plt.ylabel('Implied Volatility (%)')
    plt.title('Volatility Smile — IV vs Strike')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('vol_smile.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_vol_surface(S, r):
    strikes, expiries, surface = build_vol_surface(S, r)

    K_grid, T_grid = np.meshgrid(strikes, expiries)

    fig = plt.figure(figsize=(14, 8))
    ax  = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(K_grid, T_grid, surface * 100,
                           cmap='RdYlGn_r', alpha=0.8)

    ax.set_xlabel('Strike Price')
    ax.set_ylabel('Time to Expiry (years)')
    ax.set_zlabel('Implied Volatility (%)')
    ax.set_title('Volatility Surface')
    fig.colorbar(surf, shrink=0.5, label='IV %')
    plt.savefig('vol_surface.png', dpi=150, bbox_inches='tight')
    plt.show()


# ════════════════════════════════════════════════════════════
# RUN EVERYTHING
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":

    S, K, T, r = 100, 100, 1.0, 0.05

    # ── Part 1: Newton-Raphson vs Bisection speed ──
    print("=" * 55)
    print("NEWTON-RAPHSON vs BISECTION")
    print("=" * 55)

    market_price = 10.45   # pretend this is what market shows

    iv_nr, itr_nr = implied_vol_newton(0.01, 100, 150, 1.0, 0.05)
    iv_bi, itr_bi = implied_vol_bisection(0.01, 100, 150, 1.0, 0.05)

    print(f"Newton-Raphson : IV = {iv_nr:.6f}  iterations = {itr_nr}")
    print(f"Bisection      : IV = {iv_bi:.6f}  iterations = {itr_bi}")

    # ── Part 2: IV across different strikes ──
    print("\n" + "=" * 55)
    print("IMPLIED VOL ACROSS STRIKES")
    print("=" * 55)
    print(f"{'Strike':>8} {'Market Price':>14} {'Implied Vol':>12}")
    print("-" * 36)

    test_strikes = [80, 85, 90, 95, 100, 105, 110, 115, 120]
    for k in test_strikes:
        mp = bs_price(S, k, T, r, 0.2, 'call')    # flat vol world
        iv, _ = implied_vol_newton(mp, S, k, T, r, 'call')
        print(f"{k:>8}  {mp:>13.4f}  {iv*100:>10.2f}%")

    print("\n(Flat vol input → flat IV output. "
          "Smile only appears when market prices deviate.)")

    # ── Part 3: Smile and Surface plots ──
    print("\nGenerating volatility smile plot...")
    plot_vol_smile(S, T, r)

    print("Generating 3D volatility surface plot...")
    plot_vol_surface(S, r)
    
    original_vol = 0.35
    price = bs_price(100, 100, 1.0, 0.05, original_vol)
    recovered_vol, _ = implied_vol_newton(price, 100, 100, 1.0, 0.05)
    print(f"Original vol : {original_vol:.6f}")
    print(f"Recovered vol: {recovered_vol:.6f}")
    print(f"Match: {np.isclose(original_vol, recovered_vol)}")