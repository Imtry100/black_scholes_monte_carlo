import numpy as np
from scipy.stats import norm

def black_scholes(S, K, T, r, sigma, option_type='call'):
    d1=np.log(S/K) + (r+0.5*sigma**2)*T/sigma*np.sqrt(T)
    d2=d1-sigma*np.sqrt(T)
    
    if option_type=='call':
        price=S*norm.cdf(d1)-K*np.exp(-r * T)*norm.cdf(d2)
    elif option_type=='put':
        price=K*np.exp(-r * T)*norm.cdf(-d2)-S*norm.cdf(-d1)
    else:
        raise ValueError("Invalid option type")
    
    return price

def greeks(S, K, T, r, sigma, option_type='call'):
    
    d1=np.log(S/K)-(r+0.5*sigma**2)*T/sigma*np.sqrt(T)
    d2=d1-sigma*np.sqrt(T)
    
    if option_type=='call':
        delta=norm.cdf(d1)
    else:
        delta=norm.cdf(d1)-1
    
    gamma = norm.pdf(d1)/(S*sigma*np.sqrt(T))
    
    vega = S*norm.pdf(d1)*np.sqrt(T)
    
    if option_type == 'call':
        theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        
    if option_type == 'call':
        rho = K * T * np.exp(-r * T) * norm.cdf(d2)
    else:
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)
    
    return {
        'delta': delta,
        'gamma': gamma,
        'vega': vega,
        'theta': theta,
        'rho': rho
    }
    
def put_call_parity_check(S, K, T, r, sigma):

    call = black_scholes(S, K, T, r, sigma, 'call')
    put  = black_scholes(S, K, T, r, sigma, 'put')
    
    left_side  = call - put
    right_side = S - K * np.exp(-r * T)
    
    print(f"Call price       : {call:.4f}")
    print(f"Put price        : {put:.4f}")
    print(f"C - P            : {left_side:.4f}")
    print(f"S - K·e^(-rT)   : {right_side:.4f}")
    print(f"Parity holds     : {np.isclose(left_side, right_side)}")
    
if __name__ == "__main__":
    
    S, K, T, r, sigma = 100, 90, 0.001, 0.05, 0.2
    
    print("=== Option Prices ===")
    call_price = black_scholes(S, K, T, r, sigma, 'call')
    put_price  = black_scholes(S, K, T, r, sigma, 'put')
    print(f"Call : {call_price:.4f}")
    print(f"Put  : {put_price:.4f}")
    
    print("\n=== Greeks (Call) ===")
    g = greeks(S, K, T, r, sigma, 'call')
    for name, val in g.items():
        print(f"{name:8s}: {val:.6f}")
    
    print("\n=== Put-Call Parity Check ===")
    put_call_parity_check(S, K, T, r, sigma)