import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════════════
# BLACK-SCHOLES PRICER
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
# DATA FETCHER
# ════════════════════════════════════════════════════════════

def fetch_data(ticker, start, end):
    print(f"Fetching {ticker} from {start} to {end}...")
    raw = yf.download(ticker, start=start, end=end, progress=False)

    # Handle both old and new yfinance column formats
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    df = raw[['Close']].dropna()
    df.columns = ['price']
    print(f"Got {len(df)} trading days of data")
    return df


def add_vix_features(df, start, end):
    """Add India VIX as an exogenous crash-risk feature."""
    vix_raw = yf.download('^INDIAVIX', start=start, end=end, progress=False)
    if vix_raw.empty:
        df['vix'] = np.nan
        df['vix_change'] = np.nan
        return df

    if isinstance(vix_raw.columns, pd.MultiIndex):
        vix_raw.columns = vix_raw.columns.droplevel(1)

    vix = vix_raw[['Close']].dropna().rename(columns={'Close': 'vix'})
    df = df.join(vix, how='left')
    df['vix'] = df['vix'].ffill()
    df['vix_change'] = df['vix'].pct_change(21)
    return df


# ════════════════════════════════════════════════════════════
# FEATURE ENGINEERING — zero lookahead
# ════════════════════════════════════════════════════════════

def engineer_features(df):
    log_returns = np.log(df['price'] / df['price'].shift(1))

    # Vol ratio: short vol / long vol
    # Rising above 1 = early warning of regime change
    vol_30 = log_returns.rolling(30).std() * np.sqrt(252)
    vol_90 = log_returns.rolling(90).std() * np.sqrt(252)
    df['vol_ratio'] = vol_30 / vol_90

    # Trend momentum: distance from 200-day MA
    ma_200 = df['price'].rolling(200).mean()
    df['trend_momentum'] = (df['price'] - ma_200) / ma_200

    # RSI: overbought/oversold signal
    delta_price = df['price'].diff()
    gain = delta_price.where(delta_price > 0, 0)
    loss = -delta_price.where(delta_price < 0, 0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Skewness: negative skew = fat left tail = crash risk
    df['skewness'] = log_returns.rolling(60).skew()

    # Kurtosis: fat tails in both directions
    df['kurtosis'] = log_returns.rolling(60).kurt()

    # Rolling vol for strategy use
    df['rolling_vol'] = vol_30

    return df


# ════════════════════════════════════════════════════════════
# TARGET LABELING
# ════════════════════════════════════════════════════════════

def create_monthly_dataset(df):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    monthly = df[feature_cols + ['price']].resample('ME').last()
    monthly['monthly_return'] = monthly['price'].pct_change()
    monthly['next_month_vol'] = monthly['rolling_vol'].shift(-1)

    # Crash regime = next month vol spikes 20% OR return below -5%
    vol_spike = (monthly['next_month_vol'] >
                 monthly['rolling_vol'] * 1.20)
    deep_loss = (monthly['monthly_return'].shift(-1) < -0.05)
    monthly['target'] = ((vol_spike | deep_loss).astype(int))

    monthly = monthly.dropna()
    return monthly


# ════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ════════════════════════════════════════════════════════════

def compare_models(monthly_df, min_train_months=24):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    X = monthly_df[feature_cols].values
    y = monthly_df['target'].values

    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=3,
            min_samples_leaf=5,
            class_weight='balanced', random_state=42
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, max_depth=2,
            learning_rate=0.05, random_state=42
        ),
        'Logistic Regression': LogisticRegression(
            class_weight='balanced',
            random_state=42, max_iter=1000
        )
    }

    print("\n" + "="*55)
    print("MODEL COMPARISON — Walk-Forward ROC-AUC")
    print("="*55)

    model_scores = {}

    for model_name, model in models.items():
        all_probs  = []
        all_actual = []

        for i in range(min_train_months, len(monthly_df)):
            X_train = X[:i]
            y_train = y[:i]
            X_pred  = X[i:i+1]

            if len(np.unique(y_train)) < 2:
                continue

            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train)
            X_pred_sc  = scaler.transform(X_pred)

            model.fit(X_train_sc, y_train)
            prob = model.predict_proba(X_pred_sc)[0][1]

            all_probs.append(prob)
            all_actual.append(y[i])

        if len(np.unique(all_actual)) < 2:
            print(f"{model_name:25s}: insufficient crash examples")
            continue

        auc = roc_auc_score(all_actual, all_probs)
        model_scores[model_name] = auc

        crash_detected = sum(
            1 for p, a in zip(all_probs, all_actual)
            if p > 0.5 and a == 1
        )
        total_crashes = sum(all_actual)

        print(f"{model_name:25s}: ROC-AUC = {auc:.3f}  "
              f"Crashes caught = {crash_detected}/{total_crashes}")

    best_model = max(model_scores, key=model_scores.get)
    print(f"\nBest model: {best_model} "
          f"(AUC = {model_scores[best_model]:.3f})")

    return best_model, model_scores


# ════════════════════════════════════════════════════════════
# HYPERPARAMETER TUNING
# ════════════════════════════════════════════════════════════

def tune_random_forest(monthly_df):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    train_data = monthly_df.iloc[:int(len(monthly_df)*0.7)]
    X = train_data[feature_cols].values
    y = train_data['target'].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    param_grid = {
        'n_estimators'    : [50, 100, 200],
        'max_depth'       : [2, 3, 4],
        'min_samples_leaf': [3, 5, 10]
    }

    tscv = TimeSeriesSplit(n_splits=5)

    grid_search = GridSearchCV(
        RandomForestClassifier(
            class_weight='balanced', random_state=42
        ),
        param_grid,
        cv=tscv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )

    print("\n" + "="*55)
    print("HYPERPARAMETER TUNING (TimeSeriesSplit CV)")
    print("="*55)
    print("Searching over parameter grid...")

    grid_search.fit(X_scaled, y)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.3f}")

    return grid_search.best_params_


# ════════════════════════════════════════════════════════════
# TRAIN AND SAVE FINAL MODEL
# ════════════════════════════════════════════════════════════

def train_and_save_final_model(monthly_df, best_params):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    X = monthly_df[feature_cols].values
    y = monthly_df['target'].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    final_model = RandomForestClassifier(
        **best_params,
        class_weight='balanced',
        random_state=42
    )
    final_model.fit(X_scaled, y)

    joblib.dump(
        {'model': final_model, 'scaler': scaler,
         'features': feature_cols},
        'options_regime_model.pkl'
    )

    print("\n" + "="*55)
    print("FINAL MODEL SAVED")
    print("="*55)
    print("File     : options_regime_model.pkl")
    print(f"Trained on {len(X)} months of data")
    print(f"Parameters: {best_params}")

    importances = pd.Series(
        final_model.feature_importances_,
        index=feature_cols
    ).sort_values(ascending=False)

    print("\nFeature Importance:")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 40)
        print(f"  {feat:20s}: {imp:.4f} {bar}")

    return final_model, scaler


# ════════════════════════════════════════════════════════════
# WALK-FORWARD ML PREDICTIONS
# ════════════════════════════════════════════════════════════

def walk_forward_predictions(monthly_df, min_train_months=24):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    X = monthly_df[feature_cols].values
    y = monthly_df['target'].values

    predictions   = np.full(len(monthly_df), np.nan)
    probabilities = np.full(len(monthly_df), np.nan)

    print("\nWalk-forward validation:")
    print(f"Total months        : {len(monthly_df)}")
    print(f"Warmup period       : {min_train_months} months")
    print(f"Months predicted    : {len(monthly_df) - min_train_months}")

    for i in range(min_train_months, len(monthly_df)):
        X_train = X[:i]
        y_train = y[:i]
        X_pred  = X[i:i+1]

        if len(np.unique(y_train)) < 2:
            predictions[i]   = 0
            probabilities[i] = 0.0
            continue

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_pred_sc  = scaler.transform(X_pred)

        model = RandomForestClassifier(
            n_estimators=100, max_depth=3,
            min_samples_leaf=5,
            class_weight='balanced', random_state=42
        )
        model.fit(X_train_sc, y_train)

        predictions[i]   = model.predict(X_pred_sc)[0]
        probabilities[i] = model.predict_proba(X_pred_sc)[0][1]

    return predictions, probabilities


# ════════════════════════════════════════════════════════════
# STRATEGY BACKTESTS
# ════════════════════════════════════════════════════════════

def backtest_ml_strategy(monthly_df, predictions,
                          probabilities,
                          otm_pct=0.05, r=0.05,
                          crash_threshold=0.40):
    """
    CORRECTED STRATEGY LOGIC:
    
    Calm regime  (prob < threshold) → sell OTM put
    Crash regime (prob >= threshold) → hold cash (0% return)
    
    Why cash instead of straddle:
    Straddles cost 3-4% monthly premium in implied vol.
    Realized vol rarely exceeds implied vol enough to profit.
    The variance risk premium means option buyers consistently
    lose money on average. The ML model's edge is AVOIDING
    losses, not generating active crash profits.
    
    This is how real volatility-targeting funds work —
    they reduce exposure in high-vol regimes, they do not
    try to profit from crashes by buying expensive options.
    """
    returns    = []
    dates      = []
    strategies = []

    for i in range(len(monthly_df) - 1):

        prob = probabilities[i]
        if np.isnan(prob):
            continue

        row      = monthly_df.iloc[i]
        row_next = monthly_df.iloc[i + 1]

        S      = float(row['price'])
        S_next = float(row_next['price'])
        sigma  = float(row['rolling_vol'])

        if pd.isna(sigma) or sigma <= 0:
            continue

        T = 1/12

        if prob < crash_threshold:
            # ── Calm: sell OTM put ────────────────────────
            K             = S * (1 - otm_pct)
            sigma_implied = min(sigma + 0.03, 2.0)
            premium       = bs_price(S, K, T, r,
                                     sigma_implied, 'put')
            put_payoff    = max(K - S_next, 0)
            dollar_pnl    = premium - put_payoff
            ret           = dollar_pnl / S
            strategies.append('PUT')

        else:
            # ── Crash: hold cash ──────────────────────────
            # Earn risk-free rate for the month
            ret = r / 12
            strategies.append('CASH')

        returns.append(ret)
        dates.append(monthly_df.index[i])

    return (pd.Series(returns, index=dates),
            pd.Series(strategies, index=dates))


def backtest_cash_secured_put(monthly_df,
                               otm_pct=0.05, r=0.05):
    """
    UNIFIED VERSION — returns as fraction of S.
    Consistent with ML strategy for valid comparison.
    """
    returns   = []
    trade_log = []

    for i in range(len(monthly_df) - 1):
        row      = monthly_df.iloc[i]
        row_next = monthly_df.iloc[i + 1]

        S      = float(row['price'])
        S_next = float(row_next['price'])
        sigma  = float(row['rolling_vol'])

        if pd.isna(sigma) or sigma <= 0:
            returns.append(0.0)
            continue

        K             = S * (1 - otm_pct)
        T             = 1/12
        sigma_implied = min(sigma + 0.03, 2.0)
        premium       = bs_price(S, K, T, r,
                                  sigma_implied, 'put')

        put_payoff = max(K - S_next, 0)
        dollar_pnl = premium - put_payoff

        # Return as fraction of S — consistent with ML
        ret = dollar_pnl / S

        returns.append(ret)
        trade_log.append({
            'date'      : monthly_df.index[i],
            'S'         : round(S, 2),
            'K'         : round(K, 2),
            'S_next'    : round(S_next, 2),
            'sigma'     : round(sigma, 4),
            'premium'   : round(premium, 4),
            'payoff'    : round(-put_payoff, 4),
            'return_pct': round(ret * 100, 3),
            'assigned'  : S_next < K
        })

    returns_series = pd.Series(returns,
                               index=monthly_df.index[:-1])
    cumulative     = (1 + returns_series).cumprod()
    trade_df       = pd.DataFrame(trade_log)

    return returns_series, cumulative, trade_df


def backtest_straddle(monthly_df, r=0.05):
    """
    UNIFIED VERSION — returns as fraction of S.
    """
    returns = []

    for i in range(len(monthly_df) - 1):
        row      = monthly_df.iloc[i]
        row_next = monthly_df.iloc[i + 1]

        S      = float(row['price'])
        S_next = float(row_next['price'])
        sigma  = float(row['rolling_vol'])

        if pd.isna(sigma) or sigma <= 0:
            returns.append(0.0)
            continue

        K          = S
        T          = 1/12
        call_prem  = bs_price(S, K, T, r, sigma, 'call')
        put_prem   = bs_price(S, K, T, r, sigma, 'put')
        total_cost = call_prem + put_prem

        call_pay     = max(S_next - K, 0)
        put_pay      = max(K - S_next, 0)
        total_payoff = call_pay + put_pay
        dollar_pnl   = total_payoff - total_cost

        ret = dollar_pnl / S

        returns.append(ret)

    returns_series = pd.Series(returns,
                               index=monthly_df.index[:-1])
    cumulative     = (1 + returns_series).cumprod()

    return returns_series, cumulative


# ════════════════════════════════════════════════════════════
# PERFORMANCE METRICS
# ════════════════════════════════════════════════════════════

def sharpe_ratio(returns, risk_free=0.05):
    excess = returns - risk_free/12
    if returns.std() == 0:
        return 0
    return np.sqrt(12) * excess.mean() / returns.std()


def sortino_ratio(returns, risk_free=0.05):
    excess   = returns - risk_free/12
    downside = returns[returns < 0].std()
    if downside == 0:
        return 0
    return np.sqrt(12) * excess.mean() / downside


def max_drawdown(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown    = (cum_returns - rolling_max) / rolling_max
    return drawdown.min()


def calmar_ratio(returns, cum_returns):
    annual_return = returns.mean() * 12
    mdd = abs(max_drawdown(cum_returns))
    if mdd == 0:
        return 0
    return annual_return / mdd


def print_metrics(returns, cum_returns, name):
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"Total Return    : {(cum_returns.iloc[-1]-1)*100:.2f}%")
    print(f"Ann. Return     : {returns.mean()*12*100:.2f}%")
    print(f"Ann. Volatility : {returns.std()*np.sqrt(12)*100:.2f}%")
    print(f"Sharpe Ratio    : {sharpe_ratio(returns):.3f}")
    print(f"Sortino Ratio   : {sortino_ratio(returns):.3f}")
    print(f"Max Drawdown    : {max_drawdown(cum_returns)*100:.2f}%")
    print(f"Calmar Ratio    : {calmar_ratio(returns,cum_returns):.3f}")
    print(f"Win Rate        : {(returns>0).mean()*100:.1f}%")
    print(f"Worst Month     : {returns.min()*100:.2f}%")
    print(f"Best Month      : {returns.max()*100:.2f}%")


# ════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════

def get_feature_importance(monthly_df):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    X = monthly_df[feature_cols].values
    y = monthly_df['target'].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=100, max_depth=3,
        min_samples_leaf=5,
        class_weight='balanced', random_state=42
    )
    model.fit(X_scaled, y)

    importances = pd.Series(
        model.feature_importances_,
        index=feature_cols
    ).sort_values(ascending=False)

    print("\n" + "="*55)
    print("FEATURE IMPORTANCE")
    print("="*55)
    for feat, imp in importances.items():
        bar = "█" * int(imp * 50)
        print(f"{feat:20s}: {imp:.4f} {bar}")

    return importances


# ════════════════════════════════════════════════════════════
# LEARNING CURVE
# ════════════════════════════════════════════════════════════

def plot_learning_curve(monthly_df, min_train_months=24):
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol',
                    'vix', 'vix_change']

    X = monthly_df[feature_cols].values
    y = monthly_df['target'].values

    training_sizes = []
    val_aucs       = []

    for train_end in range(min_train_months,
                           len(monthly_df) - 12, 6):
        X_train = X[:train_end]
        y_train = y[:train_end]
        X_val   = X[train_end:train_end + 12]
        y_val   = y[train_end:train_end + 12]

        if len(np.unique(y_train)) < 2:
            continue
        if len(np.unique(y_val)) < 2:
            continue

        scaler   = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_train)
        X_val_sc = scaler.transform(X_val)

        model = RandomForestClassifier(
            n_estimators=100, max_depth=3,
            min_samples_leaf=5,
            class_weight='balanced', random_state=42
        )
        model.fit(X_tr_sc, y_train)

        probs = model.predict_proba(X_val_sc)[:, 1]
        if len(np.unique(y_val)) > 1:
            auc = roc_auc_score(y_val, probs)
            training_sizes.append(train_end)
            val_aucs.append(auc)

    if not val_aucs:
        print("Not enough data for learning curve.")
        return

    plt.figure(figsize=(10, 5))
    plt.plot(training_sizes, val_aucs, 'b-o',
             linewidth=2, markersize=6)
    plt.axhline(y=0.5, color='red', linestyle='--',
                label='Random baseline (AUC=0.5)')
    plt.xlabel('Training Months')
    plt.ylabel('Validation ROC-AUC')
    plt.title('Learning Curve — Does More Data Help?')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('learning_curve.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: learning_curve.png")


# ════════════════════════════════════════════════════════════
# PLOTTING
# ════════════════════════════════════════════════════════════

def plot_comparison(cum_put, cum_straddle, cum_ml,
                    price_series, strategy_series):

    start_date  = cum_ml.index[0]
    price_norm  = price_series[price_series.index >= start_date]
    price_norm  = price_norm / price_norm.iloc[0]
    cum_put_al  = cum_put[cum_put.index >= start_date]
    cum_str_al  = cum_straddle[cum_straddle.index >= start_date]

    fig, axes = plt.subplots(3, 1, figsize=(16, 14))

    axes[0].plot(price_norm,  '--', color='gray',
                 label='Buy & Hold', linewidth=1.5)
    axes[0].plot(cum_put_al,  color='blue',
                 label='Put Selling', linewidth=2)
    axes[0].plot(cum_str_al,  color='orange',
                 label='Straddle', linewidth=2)
    axes[0].plot(cum_ml,      color='green',
                 label='ML Strategy', linewidth=2.5)
    axes[0].axhline(y=1, color='black', linewidth=0.8)
    axes[0].axvspan(pd.Timestamp('2020-02-01'),
                    pd.Timestamp('2020-04-01'),
                    alpha=0.15, color='red',
                    label='Mar 2020 crash')
    axes[0].set_title('Cumulative Returns — All Strategies')
    axes[0].set_ylabel('Portfolio Value (start=1)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    dd_put = ((cum_put_al - cum_put_al.cummax())
               / cum_put_al.cummax() * 100)
    dd_ml  = ((cum_ml - cum_ml.cummax())
               / cum_ml.cummax() * 100)

    axes[1].fill_between(cum_put_al.index, dd_put,
                         alpha=0.4, color='blue',
                         label='Put Selling DD')
    axes[1].fill_between(cum_ml.index, dd_ml,
                         alpha=0.4, color='green',
                         label='ML Strategy DD')
    axes[1].axvspan(pd.Timestamp('2020-02-01'),
                    pd.Timestamp('2020-04-01'),
                    alpha=0.15, color='red')
    axes[1].set_title('Drawdown Comparison')
    axes[1].set_ylabel('Drawdown %')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    colors_map  = {'PUT': 'blue', 'STRADDLE': 'orange',
                    'CASH': 'green'}
    bar_colors  = [colors_map.get(s, 'gray')
                   for s in strategy_series]
    axes[2].bar(strategy_series.index,
                [1]*len(strategy_series),
                color=bar_colors, alpha=0.7, width=20)
    axes[2].axvspan(pd.Timestamp('2020-02-01'),
                    pd.Timestamp('2020-04-01'),
                    alpha=0.15, color='red')
    axes[2].set_title('ML Strategy Per Month '
                      '(Blue=Sell Put, Orange=Buy Straddle)')
    axes[2].set_yticks([])
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('ml_backtest_results.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: ml_backtest_results.png")


def plot_feature_importance(importances):
    plt.figure(figsize=(10, 5))
    importances.sort_values().plot(
        kind='barh', color='steelblue', alpha=0.8
    )
    plt.xlabel('Feature Importance')
    plt.title('What Predicted Crash Regimes')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('feature_importance.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: feature_importance.png")


def plot_crash_probability(monthly_df):
    valid = monthly_df['crash_prob'].dropna()

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(valid.index, valid,
                    alpha=0.4, color='red')
    ax.axhline(y=0.5, color='black',
               linestyle='--', label='Decision threshold=0.5')
    ax.axvspan(pd.Timestamp('2020-02-01'),
               pd.Timestamp('2020-04-01'),
               alpha=0.2, color='red', label='Mar 2020')
    ax.set_ylabel('Crash Probability')
    ax.set_title('ML Predicted Crash Probability Each Month')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('crash_probability.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: crash_probability.png")


def plot_trade_log(trade_df):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

    colors = ['red' if x else 'green'
              for x in trade_df['assigned']]
    ax1.bar(trade_df['date'], trade_df['return_pct'],
            color=colors, alpha=0.7, width=20)
    ax1.axhline(y=0, color='black', linewidth=1)
    ax1.set_title('Monthly Returns — Put Strategy '
                  '(Green=kept premium, Red=assigned/loss)')
    ax1.set_ylabel('Return %')
    ax1.grid(True, alpha=0.3)

    ax2.plot(trade_df['date'],
             trade_df['sigma']*100, 'b-', linewidth=1.5)
    ax2.set_title('Historical Volatility Over Time')
    ax2.set_ylabel('Annualized Vol %')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('trade_log.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: trade_log.png")


# ════════════════════════════════════════════════════════════
# PREDICT NEXT MONTH (production use)
# ════════════════════════════════════════════════════════════

def predict_next_month(monthly_df):
    try:
        saved    = joblib.load('options_regime_model.pkl')
        model    = saved['model']
        scaler   = saved['scaler']
        features = saved['features']

        last_row = monthly_df.iloc[-1]
        X = np.array([[last_row[f] for f in features]])
        X_scaled = scaler.transform(X)

        prediction = model.predict(X_scaled)[0]
        crash_prob = model.predict_proba(X_scaled)[0][1]

        regime = ("CRASH — deploy straddle"
                  if prediction == 1 else "CALM  — sell put")

        print(f"\n{'='*55}")
        print("NEXT MONTH PREDICTION")
        print(f"{'='*55}")
        print(f"Regime        : {regime}")
        print(f"Crash probability: {crash_prob:.1%}")

    except FileNotFoundError:
        print("Model file not found. Run train_and_save first.")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── 1. Fetch data ─────────────────────────────────────
    start = '2015-01-01'
    end   = '2024-01-01'

    df = fetch_data('SPY',
                    start=start,
                    end=end)

    df = add_vix_features(df, start, end)

    # ── 2. Engineer features ──────────────────────────────
    df = engineer_features(df)

    print("\nSample features (last 3 rows):")
    print(df[['vol_ratio', 'trend_momentum', 'rsi',
               'skewness', 'kurtosis']].tail(3).round(4))

    # ── 3. Create monthly dataset with target ─────────────
    monthly_df = create_monthly_dataset(df)

    crash_n = monthly_df['target'].sum()
    total_n = len(monthly_df)
    print(f"\nMonthly dataset : {total_n} months")
    print(f"Crash regimes   : {crash_n} "
          f"({crash_n/total_n*100:.1f}%)")
    print(f"Calm regimes    : {total_n - crash_n} "
          f"({(total_n-crash_n)/total_n*100:.1f}%)")

    # ── 4. Compare models ─────────────────────────────────
    best_model_name, scores = compare_models(monthly_df)

    # ── 5. Tune hyperparameters ───────────────────────────
    best_params = tune_random_forest(monthly_df)

    # After tune_random_forest(), verify the tuned AUC
    # on HELD-OUT data, not the training data
    
    print("\n" + "="*55)
    print("TUNED MODEL VALIDATION")
    print("="*55)
    
    # Split: train on first 70%, validate on last 30%
    split_idx   = int(len(monthly_df) * 0.7)
    train_part  = monthly_df.iloc[:split_idx]
    val_part    = monthly_df.iloc[split_idx:]
    
    feature_cols = ['vol_ratio', 'trend_momentum', 'rsi',
                    'skewness', 'kurtosis', 'rolling_vol']
    
    X_train = train_part[feature_cols].values
    y_train = train_part['target'].values
    X_val   = val_part[feature_cols].values
    y_val   = val_part['target'].values
    
    scaler      = StandardScaler()
    X_tr_sc     = scaler.fit_transform(X_train)
    X_val_sc    = scaler.transform(X_val)
    
    # Untuned model on validation set
    rf_base = RandomForestClassifier(
        n_estimators=100, max_depth=3,
        min_samples_leaf=5, class_weight='balanced',
        random_state=42
    )
    rf_base.fit(X_tr_sc, y_train)
    probs_base = rf_base.predict_proba(X_val_sc)[:, 1]
    
    # Tuned model on same validation set
    rf_tuned = RandomForestClassifier(
        **best_params,
        class_weight='balanced', random_state=42
    )
    rf_tuned.fit(X_tr_sc, y_train)
    probs_tuned = rf_tuned.predict_proba(X_val_sc)[:, 1]
    
    if len(np.unique(y_val)) > 1:
        auc_base  = roc_auc_score(y_val, probs_base)
        auc_tuned = roc_auc_score(y_val, probs_tuned)
        print(f"Untuned AUC on holdout : {auc_base:.3f}")
        print(f"Tuned AUC on holdout   : {auc_tuned:.3f}")
        print(f"\nIf tuned AUC >> untuned AUC on holdout,")
        print(f"the tuning genuinely helped.")
        print(f"If they are similar, tuning had minimal effect.")
        print(f"If tuned < untuned, tuning overfit the training data.")
    else:
        print("Validation set has only one class — cannot compute AUC")
        print("This means crash months are concentrated in training period")

    # ── 6. Train and save final model ─────────────────────
    final_model, scaler = train_and_save_final_model(
        monthly_df, best_params
    )

    # ── 7. Walk-forward predictions ───────────────────────
    predictions, probabilities = walk_forward_predictions(
        monthly_df, min_train_months=24
    )

    monthly_df['prediction'] = predictions
    monthly_df['crash_prob'] = probabilities

    # ── 8. Run all three backtests ────────────────────────
    ret_put, cum_put, trade_df = backtest_cash_secured_put(
        monthly_df
    )
    ret_str, cum_str = backtest_straddle(monthly_df)
    ret_ml, strategy_series = backtest_ml_strategy(
        monthly_df, predictions, probabilities,
        crash_threshold=0.40
    )

    cum_ml = (1 + ret_ml).cumprod()

    # ── 9. Print metrics — WRITE THESE DOWN ──────────────
    print_metrics(ret_put, cum_put, "MECHANICAL PUT SELLING")
    print_metrics(ret_str, cum_str, "MECHANICAL STRADDLE")
    print_metrics(ret_ml,  cum_ml,  "ML DYNAMIC STRATEGY")

    # ── 10. Feature importance ────────────────────────────
    importances = get_feature_importance(monthly_df)

    # ── 11. Strategy counts ───────────────────────────────
    put_n      = (strategy_series == 'PUT').sum()
    straddle_n = (strategy_series == 'STRADDLE').sum()
    print("\nStrategy deployment:")
    print(f"  Put months     : {put_n} "
          f"({put_n/len(strategy_series)*100:.1f}%)")
    print(f"  Straddle months: {straddle_n} "
          f"({straddle_n/len(strategy_series)*100:.1f}%)")

    # ── 12. ML accuracy report ────────────────────────────
    valid_mask = ~np.isnan(predictions)
    actual     = monthly_df['target'].values[valid_mask]
    predicted  = predictions[valid_mask].astype(int)

    print(f"\n{'='*55}")
    print("ML CLASSIFICATION REPORT")
    print(f"{'='*55}")
    print(classification_report(
        actual, predicted,
        target_names=['Calm (0)', 'Crash (1)']
    ))

    # ── 13. Save all plots ────────────────────────────────
    monthly_price = df['price'].resample('ME').last()

    print("\nGenerating plots...")
    plot_comparison(cum_put, cum_str, cum_ml,
                    monthly_price, strategy_series)
    plot_feature_importance(importances)
    plot_crash_probability(monthly_df)
    plot_trade_log(trade_df)
    plot_learning_curve(monthly_df)

    # ── 14. Next month prediction ─────────────────────────
    predict_next_month(monthly_df)

    # ── 15. Deep diagnostic ────────────────────────────────
    print("\n" + "="*55)
    print("DEEP DIAGNOSTIC")
    print("="*55)

    print("\nPremium stats (monthly):")
    print(f"  Mean premium : {trade_df['premium'].mean():.4f}")
    print(f"  Mean premium%: {(trade_df['premium']/trade_df['S']).mean()*100:.3f}%")
    print(f"  Mean payoff  : {trade_df['payoff'].mean():.4f}")
    print(f"  Mean return  : {trade_df['return_pct'].mean():.3f}%")

    print("\nAll assigned months:")
    print(trade_df[trade_df['assigned']][
        ['date','S','K','S_next','premium',
         'payoff','return_pct']
    ].to_string(index=False))

    print("\nAll months with return < -1%:")
    print(trade_df[trade_df['return_pct'] < -1][
        ['date','S','K','S_next','premium',
         'payoff','return_pct']
    ].to_string(index=False))

    print("\nReturn distribution:")
    print(f"  Positive months: {(trade_df['return_pct']>0).sum()}")
    print(f"  Negative months: {(trade_df['return_pct']<0).sum()}")
    print(f"  Zero months    : {(trade_df['return_pct']==0).sum()}")

    print("\nML straddle months performance:")
    ml_returns_df = pd.DataFrame({
        'date': ret_ml.index,
        'return': ret_ml.values,
        'strategy': strategy_series.values
    })
    straddle_months = ml_returns_df[ml_returns_df['strategy']=='STRADDLE']
    put_months_ml   = ml_returns_df[ml_returns_df['strategy']=='PUT']
    print(f"  Straddle months avg return: "
          f"{straddle_months['return'].mean()*100:.3f}%")
    print(f"  Put months avg return     : "
          f"{put_months_ml['return'].mean()*100:.3f}%")
    print(f"  Straddle months count: {len(straddle_months)}")
    print(f"  Put months count     : {len(put_months_ml)}")

    print("\n" + "="*55)
    print("SANITY CHECK — RETURN SCALES")
    print("="*55)
    print(f"Put monthly returns range: "
          f"{ret_put.min()*100:.2f}% to "
          f"{ret_put.max()*100:.2f}%")
    print(f"Straddle monthly returns range: "
          f"{ret_str.min()*100:.2f}% to "
          f"{ret_str.max()*100:.2f}%")
    print(f"ML monthly returns range: "
          f"{ret_ml.min()*100:.2f}% to "
          f"{ret_ml.max()*100:.2f}%")
    print("\nAll three should be in the -10% to +10% range")
    print("If any shows > 20% or < -20%, capital base is wrong")

    print("\n" + "="*55)
    print("ALL DONE")
    print("="*55)
    print("Files saved in your folder:")
    print("  ml_backtest_results.png")
    print("  feature_importance.png")
    print("  crash_probability.png")
    print("  trade_log.png")
    print("  learning_curve.png")
    print("  options_regime_model.pkl")
    print("\nWrite down your Sharpe and ROC-AUC numbers above.")
    print("Those go on your CV.")