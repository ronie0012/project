"""
Labeling Module
Applies domain-heuristic labeling to identify potential pump-and-dump events.

Labeling Strategy (based on La Morgia et al., 2020):
- A data point is labeled as PUMP (1) if BOTH conditions are met simultaneously:
  1. Price spike: price_change_pct > 2 * rolling_volatility (abnormal price jump)
  2. Volume spike: volume_ratio > 3 (volume surges 3x above 24h average)
- Everything else is labeled NORMAL (0)
"""

import os
import pandas as pd
import numpy as np


def apply_pump_labels(df, price_threshold_multiplier=2.0, volume_threshold=3.0):
    """
    Apply pump-and-dump heuristic labels to the featured dataset.
    
    Args:
        df: DataFrame with engineered features
        price_threshold_multiplier: How many times rolling_volatility the price
                                     change must exceed to be flagged
        volume_threshold: Minimum volume_ratio to be flagged
    
    Returns:
        DataFrame with added 'label' column (0=Normal, 1=Pump)
    """
    df = df.copy()
    
    # Condition 1: Abnormal price spike
    # price_change_pct exceeds threshold * rolling std of returns
    price_std = df['price_change_pct'].rolling(window=24, min_periods=1).std()
    price_condition = df['price_change_pct'].abs() > (price_threshold_multiplier * price_std)
    
    # Condition 2: Abnormal volume surge
    volume_condition = df['volume_ratio'] > volume_threshold
    
    # Both conditions must be true simultaneously
    df['label'] = 0  # Default: Normal
    df.loc[price_condition & volume_condition, 'label'] = 1  # Pump
    
    return df


def label_dataset(featured_df, output_dir='data/processed'):
    """
    Apply labels to the full featured dataset and report statistics.
    
    Args:
        featured_df: Combined featured DataFrame from feature_engineering
        output_dir: Directory to save labeled data
    
    Returns:
        Labeled DataFrame
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("STEP 3: PUMP-AND-DUMP LABELING")
    print("=" * 60)
    
    # Apply labels per coin to ensure per-coin thresholds
    labeled_parts = []
    for coin in featured_df['coin'].unique():
        coin_df = featured_df[featured_df['coin'] == coin].copy()
        coin_labeled = apply_pump_labels(coin_df)
        labeled_parts.append(coin_labeled)
    
    labeled_df = pd.concat(labeled_parts, axis=0)
    
    # Report statistics
    total = len(labeled_df)
    n_pump = (labeled_df['label'] == 1).sum()
    n_normal = (labeled_df['label'] == 0).sum()
    pct_pump = (n_pump / total) * 100
    
    print(f"  Total data points:  {total:,}")
    print(f"  Normal (0):         {n_normal:,} ({100 - pct_pump:.2f}%)")
    print(f"  Pump (1):           {n_pump:,} ({pct_pump:.2f}%)")
    print("-" * 60)
    
    # Per-coin breakdown
    print("  Per-coin pump events:")
    for coin in sorted(labeled_df['coin'].unique()):
        coin_data = labeled_df[labeled_df['coin'] == coin]
        coin_pumps = (coin_data['label'] == 1).sum()
        print(f"    {coin:>10}: {coin_pumps:>4} pumps out of {len(coin_data):>5} rows")
    
    # Save labeled dataset
    output_path = os.path.join(output_dir, 'labeled_dataset.csv')
    labeled_df.to_csv(output_path)
    print("-" * 60)
    print(f"Labeled dataset saved to: {os.path.abspath(output_path)}")
    print("=" * 60)
    
    return labeled_df


if __name__ == '__main__':
    processed_path = 'data/processed/featured_dataset.csv'
    if os.path.exists(processed_path):
        df = pd.read_csv(processed_path, index_col='datetime', parse_dates=True)
        label_dataset(df)
    else:
        print("Run feature_engineering.py first!")
