"""
Data Collection Module
Downloads real historical OHLCV cryptocurrency data using yfinance.
"""

import os
import time
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


# Cryptocurrency tickers to download
CRYPTO_TICKERS = [
    # Known P&D-prone altcoins
    'DOGE-USD', 'SHIB-USD', 'XRP-USD', 'TRX-USD', 'ETC-USD',
    'BCH-USD', 'ALGO-USD', 'VET-USD', 'MANA-USD', 'SAND-USD',
    # Mid-cap (moderate risk)
    'ADA-USD', 'DOT-USD', 'AVAX-USD', 'MATIC-USD', 'LINK-USD',
    'ATOM-USD', 'FTM-USD',
    # Large-cap controls
    'BTC-USD', 'ETH-USD', 'BNB-USD',
]


def download_single_coin(ticker, output_dir, period='2y', interval='1d'):
    """
    Download OHLCV data for a single cryptocurrency.
    
    Args:
        ticker: Yahoo Finance ticker symbol (e.g., 'BTC-USD')
        output_dir: Directory to save the CSV file
        period: Data period ('1y', '2y', 'max')
        interval: Data interval ('1h', '1d')
    
    Returns:
        DataFrame with OHLCV data, or None if download fails
    """
    try:
        print(f"  Downloading {ticker}...", end=' ')
        coin = yf.Ticker(ticker)
        df = coin.history(period=period, interval=interval)
        
        if df.empty:
            print("EMPTY - No data available")
            return None
        
        # Clean up columns
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        df.columns = ['open', 'high', 'low', 'close', 'volume']
        df.index.name = 'datetime'
        
        # Remove rows with zero volume (non-trading periods)
        df = df[df['volume'] > 0]
        
        # Save to CSV
        coin_name = ticker.replace('-USD', '')
        filepath = os.path.join(output_dir, f"{coin_name}.csv")
        df.to_csv(filepath)
        
        print(f"OK - {len(df)} rows ({df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')})")
        return df
        
    except Exception as e:
        print(f"FAILED - {str(e)}")
        return None


def download_all_coins(output_dir='data/raw', period='2y', interval='1d'):
    """
    Download OHLCV data for all configured cryptocurrencies.
    
    Args:
        output_dir: Directory to save CSV files
        period: Data period
        interval: Data interval
    
    Returns:
        Dictionary mapping ticker -> DataFrame
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("STEP 1: DATA COLLECTION")
    print("=" * 60)
    print(f"Downloading {len(CRYPTO_TICKERS)} cryptocurrencies...")
    print(f"Period: {period} | Interval: {interval}")
    print("-" * 60)
    
    all_data = {}
    success_count = 0
    fail_count = 0
    
    for ticker in CRYPTO_TICKERS:
        df = download_single_coin(ticker, output_dir, period, interval)
        if df is not None:
            all_data[ticker] = df
            success_count += 1
        else:
            fail_count += 1
        # Small delay to avoid rate limiting
        time.sleep(0.5)
    
    print("-" * 60)
    print(f"Download complete: {success_count} succeeded, {fail_count} failed")
    print(f"Data saved to: {os.path.abspath(output_dir)}")
    print("=" * 60)
    
    return all_data


def load_all_coins(data_dir='data/raw'):
    """
    Load previously downloaded coin data from CSV files.
    
    Args:
        data_dir: Directory containing CSV files
    
    Returns:
        Dictionary mapping coin_name -> DataFrame
    """
    all_data = {}
    
    if not os.path.exists(data_dir):
        print(f"Data directory not found: {data_dir}")
        return all_data
    
    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith('.csv'):
            coin_name = filename.replace('.csv', '')
            filepath = os.path.join(data_dir, filename)
            df = pd.read_csv(filepath, index_col='datetime', parse_dates=True)
            all_data[coin_name] = df
    
    print(f"Loaded {len(all_data)} coins from {data_dir}")
    return all_data


if __name__ == '__main__':
    download_all_coins()
