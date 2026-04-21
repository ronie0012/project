"""
Feature Engineering Module
Computes 15+ market microstructure features from raw OHLCV data.
"""

import os
import pandas as pd
import numpy as np
import ta
import warnings
warnings.filterwarnings('ignore')


def compute_features(df):
    """
    Compute all features for a single coin's OHLCV DataFrame.
    
    Args:
        df: DataFrame with columns [open, high, low, close, volume]
    
    Returns:
        DataFrame with original columns + engineered features
    """
    df = df.copy()
    
    # ─── Price-based Features ───────────────────────────────────
    
    # 1. Price change percentage (returns)
    df['price_change_pct'] = df['close'].pct_change() * 100
    
    # 2. Price velocity (rate of price change over 3 periods)
    df['price_velocity'] = df['close'].diff(3) / df['close'].shift(3) * 100
    
    # 3. Price acceleration (change of velocity)
    df['price_acceleration'] = df['price_velocity'].diff()
    
    # 4. Log returns
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # ─── Volume-based Features ──────────────────────────────────
    
    # 5. Volume ratio (current volume / rolling mean)
    rolling_vol_mean = df['volume'].rolling(window=24, min_periods=1).mean()
    df['volume_ratio'] = df['volume'] / rolling_vol_mean
    
    # 6. Volume Z-score
    rolling_vol_std = df['volume'].rolling(window=24, min_periods=1).std()
    df['volume_zscore'] = (df['volume'] - rolling_vol_mean) / (rolling_vol_std + 1e-8)
    
    # 7. Volume EWMA ratio
    ewma_vol = df['volume'].ewm(span=24, min_periods=1).mean()
    df['volume_ewma_ratio'] = df['volume'] / (ewma_vol + 1e-8)
    
    # 8. Volume change percentage
    df['volume_change_pct'] = df['volume'].pct_change() * 100
    
    # ─── Volatility Features ───────────────────────────────────
    
    # 9. Rolling volatility (std of returns over 24 periods)
    df['rolling_volatility'] = df['log_return'].rolling(window=24, min_periods=1).std()
    
    # 10-12. Bollinger Bands
    sma_20 = df['close'].rolling(window=20, min_periods=1).mean()
    std_20 = df['close'].rolling(window=20, min_periods=1).std()
    df['bollinger_upper'] = sma_20 + (2 * std_20)
    df['bollinger_lower'] = sma_20 - (2 * std_20)
    df['bb_width'] = (df['bollinger_upper'] - df['bollinger_lower']) / (sma_20 + 1e-8)
    
    # 13. Bollinger Band position (where price is relative to bands)
    df['bb_position'] = (df['close'] - df['bollinger_lower']) / (df['bollinger_upper'] - df['bollinger_lower'] + 1e-8)
    
    # ─── Technical Indicators ──────────────────────────────────
    
    # 14. RSI (Relative Strength Index)
    df['rsi'] = ta.momentum.RSIIndicator(close=df['close'], window=14).rsi()
    
    # 15. MACD
    macd_indicator = ta.trend.MACD(close=df['close'])
    df['macd'] = macd_indicator.macd()
    df['macd_signal'] = macd_indicator.macd_signal()
    df['macd_diff'] = macd_indicator.macd_diff()
    
    # 16. On-Balance Volume (OBV)
    df['obv'] = ta.volume.OnBalanceVolumeIndicator(
        close=df['close'], volume=df['volume']
    ).on_balance_volume()
    
    # ─── Spread / Range Features ────────────────────────────────
    
    # 17. High-Low spread
    df['high_low_spread'] = (df['high'] - df['low']) / (df['close'] + 1e-8)
    
    # 18. Open-Close spread
    df['open_close_spread'] = (df['close'] - df['open']) / (df['open'] + 1e-8) * 100
    
    return df


# Feature columns used for modeling (excludes raw OHLCV and datetime)
FEATURE_COLUMNS = [
    'price_change_pct', 'price_velocity', 'price_acceleration', 'log_return',
    'volume_ratio', 'volume_zscore', 'volume_ewma_ratio', 'volume_change_pct',
    'rolling_volatility', 'bb_width', 'bb_position',
    'rsi', 'macd', 'macd_signal', 'macd_diff',
    'high_low_spread', 'open_close_spread',
]


def engineer_features_all_coins(all_data, output_dir='data/processed'):
    """
    Apply feature engineering to all coins and save combined dataset.
    
    Args:
        all_data: Dict mapping coin_name -> raw OHLCV DataFrame
        output_dir: Directory to save processed data
    
    Returns:
        Combined DataFrame with features for all coins
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 60)
    
    all_featured = []
    
    for coin_name, df in all_data.items():
        print(f"  Engineering features for {coin_name}...", end=' ')
        
        featured_df = compute_features(df)
        featured_df['coin'] = coin_name
        
        # Drop rows with NaN from rolling calculations
        before_len = len(featured_df)
        featured_df = featured_df.dropna()
        after_len = len(featured_df)
        
        print(f"OK - {after_len} rows (dropped {before_len - after_len} NaN rows)")
        all_featured.append(featured_df)
    
    # Combine all coins into single DataFrame
    combined_df = pd.concat(all_featured, axis=0)
    combined_df = combined_df.sort_index()
    
    # Save processed dataset
    output_path = os.path.join(output_dir, 'featured_dataset.csv')
    combined_df.to_csv(output_path)
    
    print("-" * 60)
    print(f"Combined dataset: {len(combined_df)} rows, {len(combined_df.columns)} columns")
    print(f"Features: {len(FEATURE_COLUMNS)} engineered features")
    print(f"Saved to: {os.path.abspath(output_path)}")
    print("=" * 60)
    
    return combined_df


if __name__ == '__main__':
    from data_collection import load_all_coins
    all_data = load_all_coins()
    if all_data:
        engineer_features_all_coins(all_data)
