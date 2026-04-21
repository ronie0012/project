"""
Live Pump-and-Dump Detection Monitor.

Usage:
    python live_monitor.py
    python live_monitor.py --loop
    python live_monitor.py --coins BTC ETH DOGE
"""

import argparse
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from ensemble import ensemble_predict
from feature_engineering import FEATURE_COLUMNS, compute_features
from model_autoencoder import load_model as load_ae_model, predict_autoencoder
from model_isolation_forest import load_model as load_if_model, predict_isolation_forest
from model_random_forest import load_model as load_rf_model, predict_random_forest


DEFAULT_COINS = [
    "DOGE-USD",
    "SHIB-USD",
    "XRP-USD",
    "TRX-USD",
    "ETC-USD",
    "BCH-USD",
    "ALGO-USD",
    "VET-USD",
    "MANA-USD",
    "SAND-USD",
    "ADA-USD",
    "DOT-USD",
    "AVAX-USD",
    "MATIC-USD",
    "LINK-USD",
    "ATOM-USD",
    "FTM-USD",
    "BTC-USD",
    "ETH-USD",
    "BNB-USD",
]

ENSEMBLE_ALERT_THRESHOLD = 0.5
HIGH_RISK_THRESHOLD = 0.7


def load_trained_models():
    """Load all trained models from disk."""
    print("  Loading trained models...", end=" ")

    if not os.path.exists("models"):
        raise FileNotFoundError("No trained models found. Run 'python main.py' first.")

    try:
        if_model, if_scaler = load_if_model()
        ae_model, ae_scaler = load_ae_model()
        rf_model, rf_scaler = load_rf_model()
        print("OK")
        return {
            "isolation_forest": (if_model, if_scaler),
            "autoencoder": (ae_model, ae_scaler),
            "random_forest": (rf_model, rf_scaler),
        }
    except Exception as exc:
        raise RuntimeError(
            f"Error loading models: {exc}. Run 'python main.py' first to train the models."
        ) from exc


def fetch_live_data(ticker, period="60d", interval="1d"):
    """Fetch recent market data for a single cryptocurrency ticker."""
    try:
        coin = yf.Ticker(ticker)
        df = coin.history(period=period, interval=interval)
        if df.empty:
            return None

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index.name = "datetime"
        df = df[df["volume"] > 0]
        return df
    except Exception:
        return None


def analyze_coin(ticker, models, n_latest=5):
    """Run all three models plus the ensemble on a single coin."""
    df = fetch_live_data(ticker)
    if df is None or len(df) < 30:
        return None

    featured_df = compute_features(df).dropna()
    if len(featured_df) < n_latest:
        return None

    available_features = [feature for feature in FEATURE_COLUMNS if feature in featured_df.columns]
    latest_data = featured_df.tail(n_latest)
    X = latest_data[available_features].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if_model, if_scaler = models["isolation_forest"]
    if_preds, if_scores = predict_isolation_forest(if_model, if_scaler, X)

    ae_model, ae_scaler = models["autoencoder"]
    ae_preds, ae_scores, _ = predict_autoencoder(ae_model, ae_scaler, X)

    rf_model, rf_scaler = models["random_forest"]
    rf_preds, rf_scores = predict_random_forest(rf_model, rf_scaler, X)

    scores_dict = {
        "isolation_forest": if_scores,
        "autoencoder": ae_scores,
        "random_forest": rf_scores,
    }
    ensemble_preds, ensemble_scores = ensemble_predict(scores_dict)

    return {
        "ticker": ticker,
        "coin": ticker.replace("-USD", ""),
        "current_price": latest_data["close"].iloc[-1],
        "price_change_24h": latest_data["price_change_pct"].iloc[-1],
        "volume_ratio": latest_data["volume_ratio"].iloc[-1],
        "rsi": latest_data["rsi"].iloc[-1] if "rsi" in latest_data.columns else None,
        "ensemble_score": ensemble_scores[-1],
        "ensemble_pred": ensemble_preds[-1],
        "if_score": if_scores[-1],
        "ae_score": ae_scores[-1],
        "rf_score": rf_scores[-1],
        "if_pred": if_preds[-1],
        "ae_pred": ae_preds[-1],
        "rf_pred": rf_preds[-1],
        "latest_date": latest_data.index[-1],
        "alerts_in_window": int(ensemble_preds.sum()),
    }


def get_risk_level(score):
    """Map an ensemble score to a human-readable risk level."""
    if score >= HIGH_RISK_THRESHOLD:
        return "HIGH RISK", "red"
    if score >= ENSEMBLE_ALERT_THRESHOLD:
        return "WARNING", "yellow"
    if score >= 0.3:
        return "ELEVATED", "orange"
    return "NORMAL", "green"


def print_scan_results(results_list):
    """Print scan results in a compact table."""
    alerts = [item for item in results_list if item["ensemble_score"] >= 0.3]
    normal = [item for item in results_list if item["ensemble_score"] < 0.3]

    alerts.sort(key=lambda item: item["ensemble_score"], reverse=True)
    normal.sort(key=lambda item: item["ensemble_score"], reverse=True)

    print("\n" + "=" * 90)
    if alerts:
        print("ALERTS DETECTED")
        print("-" * 90)
        for item in alerts:
            risk_label, _ = get_risk_level(item["ensemble_score"])
            print(
                f"  {risk_label:>10}  {item['coin']:>6}  "
                f"Price: ${item['current_price']:>12,.4f}  "
                f"Change: {item['price_change_24h']:>+7.2f}%  "
                f"Vol Ratio: {item['volume_ratio']:>6.2f}x  "
                f"Risk Score: {item['ensemble_score']:.4f}"
            )
            print(
                f"              IF: {item['if_pred']} ({item['if_score']:.3f})  "
                f"AE: {item['ae_pred']} ({item['ae_score']:.3f})  "
                f"RF: {item['rf_pred']} ({item['rf_score']:.3f})"
            )
            print()
        print("-" * 90)
    else:
        print("NO ALERTS - All coins appear to be trading normally")
        print("-" * 90)

    print(f"\n{'Coin':>8} {'Price':>14} {'24h Change':>12} {'Vol Ratio':>11} {'Risk Score':>12} {'Status':>15}")
    print("-" * 90)
    for item in alerts + normal:
        risk_label, _ = get_risk_level(item["ensemble_score"])
        print(
            f"  {item['coin']:>6} ${item['current_price']:>12,.4f} "
            f"{item['price_change_24h']:>+10.2f}% "
            f"{item['volume_ratio']:>9.2f}x "
            f"{item['ensemble_score']:>10.4f} "
            f"{risk_label:>15}"
        )
    print("=" * 90)


def run_scan(coins, models):
    """Run a single scan across all configured coins."""
    scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("\n")
    print("+" + "-" * 62 + "+")
    print("|     LIVE PUMP-AND-DUMP SCANNER                           |")
    print(f"|     Scan Time: {scan_time}                      |")
    print("+" + "-" * 62 + "+")
    print(f"\n  Scanning {len(coins)} cryptocurrencies...")

    results = []
    for index, ticker in enumerate(coins, start=1):
        coin_name = ticker.replace("-USD", "")
        print(f"  [{index}/{len(coins)}] Analyzing {coin_name}...", end="\r")
        result = analyze_coin(ticker, models)
        if result:
            results.append(result)
        time.sleep(0.3)

    print(f"  Scan complete: {len(results)}/{len(coins)} coins analyzed    ")

    if results:
        print_scan_results(results)

    n_alerts = sum(1 for item in results if item["ensemble_score"] >= ENSEMBLE_ALERT_THRESHOLD)
    n_elevated = sum(1 for item in results if 0.3 <= item["ensemble_score"] < ENSEMBLE_ALERT_THRESHOLD)
    n_normal = sum(1 for item in results if item["ensemble_score"] < 0.3)
    print(f"\n  Summary: {n_alerts} alerts | {n_elevated} elevated | {n_normal} normal")

    return results


def main():
    parser = argparse.ArgumentParser(description="Live Pump-and-Dump Detection Monitor")
    parser.add_argument("--coins", nargs="+", default=None, help="Specific coin symbols (e.g., BTC ETH DOGE)")
    parser.add_argument("--loop", action="store_true", help="Run continuously")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between scans in loop mode")
    args = parser.parse_args()

    if args.coins:
        coins = [f"{coin.upper()}-USD" if not coin.endswith("-USD") else coin.upper() for coin in args.coins]
    else:
        coins = DEFAULT_COINS

    print("\n  Initializing Live Monitor...")
    try:
        models = load_trained_models()
    except Exception as exc:
        print(f"\n  ERROR: {exc}")
        sys.exit(1)

    if args.loop:
        print(f"  Mode: CONTINUOUS (scanning every {args.interval}s)")
        print("  Press Ctrl+C to stop\n")
        scan_count = 0

        try:
            while True:
                scan_count += 1
                print(f"\n{'-' * 60}")
                print(f"  SCAN #{scan_count}")
                print(f"{'-' * 60}")
                run_scan(coins, models)
                print(f"\n  Next scan in {args.interval} seconds... (Ctrl+C to stop)")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print(f"\n\n  Monitor stopped after {scan_count} scans. Goodbye!")
    else:
        run_scan(coins, models)
        print("\n  Tip: Run with --loop for continuous monitoring")
        print("  Tip: Run with --coins BTC ETH DOGE to scan specific coins\n")


if __name__ == "__main__":
    main()
